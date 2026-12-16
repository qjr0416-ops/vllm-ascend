"""Summarize pairs from sweep.sh after both rank traces are available."""
import csv
import json
import sqlite3
import sys
from pathlib import Path

def load(path):
    return json.loads(path.read_text())

def measure(path, batch, mode):
    ranks = [path / f"rank{i}" for i in range(2)]
    reports = [load(r / "timing.json") for r in ranks]
    assert all(r["batch"] == batch and r["pack"] == mode and len(r["steps"]) == 60 for r in reports)
    elapsed = max(r["elapsed_ms"] for r in reports)
    tokens = sum(r["tokens"] for r in reports)
    pack = "_pack_selected" if mode == "triton" else "simt_pack_selected"
    times, waits, counts = [], [], []
    for rank in ranks:
        obs = load(rank / "ready.json")
        assert len(obs) == 36 and {(s,i) for s,i,*_ in obs} == {(s,i) for s in range(3) for i in range(12)}
        assert all(t == i%3+1 and 0 <= w <= n == 64 for s,i,t,w,n in obs)
        waits.extend(w for s,i,t,w,n in obs)
        trace, = rank.rglob("trace_view.json")
        db, = trace.parent.glob("ascend_pytorch_profiler_*.db")
        with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as conn:
            assert conn.execute("pragma quick_check").fetchone() == ("ok",)
        events = load(trace)
        if isinstance(events,dict):
            events = events["traceEvents"]
        kernels = [e for e in events if e.get("ph") == "X" and "Physic Stream Id" in e.get("args",{})]
        durations = [float(x["dur"]) for x in kernels if x["name"] == pack]
        assert durations and sum(x["name"] == "sparse_kv_scatter_flag_kernel" for x in kernels) == 36
        times.append(sum(durations)/3000)
        counts.append(len(durations))
    return dict(batch=batch, pack=mode, tokens=tokens, step_ms=elapsed/60,
                tpot_ms=elapsed*batch*2/tokens, throughput=tokens*1000/elapsed,
                pack_ms=sum(times)/2, calls=sum(counts)/6, ready=waits.count(0), waited_blocks=sum(waits))

if __name__ == "__main__":
    writer = None
    for b in map(int,sys.argv[1:] or [1,2,4,8]):
        paths = [Path(f"b{b}-{mode}") for mode in ("triton","simt")]
        for rank in ("rank0","rank1"):
            assert load(paths[0]/rank/"output.json") == load(paths[1]/rank/"output.json"), (b,rank)
        for path,mode in zip(paths,("triton","simt")):
            result = measure(path,b,mode)
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=result)
                writer.writeheader()
            writer.writerow(result)
