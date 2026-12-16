"""Validate direct decode traces and compare the two ranks with their baselines."""
from pathlib import Path
import csv
import sys
import json
import sqlite3


def read(path):
    return json.loads(path.read_text())


def summarize(root):
    batch = int(root.name.split("-")[0][1:])
    direct = root.name.endswith("-direct")
    kernels = {"simt_pack_selected": [], "_refresh": [], "_indices": [],
               "publish_miss_rows": [], "sparse_kv_scatter_flag_kernel": [],
               "SparseFlashAttentionVllm": []}
    tokens, elapsed, waits = 0, 0, []
    for rank in ("rank0","rank1"):
        p = root/rank
        timing = read(p/"timing.json")
        assert timing["batch"] == batch and len(timing["steps"]) == 60
        elapsed = max(elapsed,timing["elapsed_ms"])
        tokens += timing["tokens"]
        obs = read(p/"ready.json")
        assert len(obs)==36 and {(s,i) for s,i,*_ in obs} == {(s,i) for s in range(3) for i in range(12)}
        assert all(t==1+i%3 and 0<=w<=n==64 for s,i,t,w,n in obs)
        waits.extend(w for s,i,t,w,n in obs)
        trace, = p.rglob("trace_view.json")
        db, = trace.parent.glob("ascend_pytorch_profiler_*.db")
        with sqlite3.connect(f"file:{db}?mode=ro",uri=True) as conn:
            assert conn.execute("pragma quick_check").fetchone()==("ok",)
        events = read(trace)
        if isinstance(events,dict):
            events=events["traceEvents"]
        for x in events:
            if x.get("ph")=="X" and "Physic Stream Id" in x.get("args",{}) and x["name"] in kernels:
                kernels[x["name"]].append(float(x["dur"]))
    assert len(kernels["simt_pack_selected"]) == (0 if direct else 108)
    assert len(kernels["_refresh"]) == len(kernels["_indices"]) == (108 if direct else 0)
    assert len(kernels["publish_miss_rows"]) == (72 if direct else 0)
    return dict(run=root.name,tokens=tokens,tpot_ms=elapsed*2*batch/tokens,
                step_ms=elapsed/60,throughput=tokens*1000/elapsed,ready=waits.count(0),
                waiting_blocks=sum(waits),**{name:sum(vals)/6000 for name,vals in kernels.items()})


if __name__=="__main__":
    writer=None
    for b in sys.argv[1:] or ["1","2","4","8"]:
        dirs=[Path(f"b{b}-{mode}") for mode in ("base","direct")]
        for r in ("rank0","rank1"):
            assert read(dirs[0]/r/"output.json")==read(dirs[1]/r/"output.json"),(b,r)
        for d in dirs:
            result=summarize(d)
            if writer is None:
                writer=csv.DictWriter(sys.stdout,fieldnames=result)
                writer.writeheader()
            writer.writerow(result)
