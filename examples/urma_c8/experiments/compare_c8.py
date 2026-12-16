"""Check runtime evidence and the kernels executed during profiled graph replay."""
import csv
import json
from pathlib import Path
import sqlite3
import sys


def read(p):
    return json.loads(p.read_text())


def summarize(d):
    elapsed = tokens = 0
    waits = []
    total_mega = total_sfa = 0
    batch = int(d.name.split("-b")[-1])
    for rank in (0,1):
        p = d / f"rank{rank}"
        ev = read(p/"evidence.json")
        assert ev["mega"] and ev["c8"] and ev["hisparse"] and ev["row_bytes"]==656
        assert ev["query"]=="torch.bfloat16" and ev["kv"]=="torch.float8_e4m3fn"
        t = read(p/"timing.json")
        assert t["batch"]==batch and t["pack"]=="c8" and t["rank"]==rank
        assert len(t["steps"])==60 and sum(row[1] for row in t["steps"])==t["tokens"]
        elapsed = max(elapsed,t["elapsed_ms"])
        tokens += t["tokens"]
        rows = read(p/"ready.json")
        assert len(rows)==36 and {(s,i) for s,i,*_ in rows}=={(s,i) for s in range(3) for i in range(12)}
        assert all(i%3+1==tail and 0<=w<=n==64 for s,i,tail,w,n in rows)
        waits.extend(w for s,i,tail,w,n in rows)
        trace, = p.rglob("trace_view.json")
        db, = trace.parent.glob("ascend_pytorch_profiler_*.db")
        with sqlite3.connect(f"file:{db}?mode=ro",uri=True) as conn:
            assert conn.execute("pragma quick_check").fetchone()==("ok",)
        events = read(trace)
        if isinstance(events,dict):
            events = events["traceEvents"]
        names = [x["name"].lower().replace("_","") for x in events if x.get("ph")=="X"
                 and "Physic Stream Id" in x.get("args",{})]
        mega = sum("megamoe" in name for name in names)
        sfa = sum("kvquantsparseflashattention" in name for name in names)
        # 18 target + 3 draft calls per replay. Only the target refreshes history.
        assert names.count("storec8")==sfa==63 and names.count("refreshc8")==54
        assert names.count("dynamicblockquant")==63 and mega==54
        assert mega and sfa and names.count("sparsekvscatterflagkernel")==36,(mega,sfa)
        total_mega += mega
        total_sfa += sfa
    return dict(local_batch=batch,tokens=tokens,step_ms=elapsed/60,
                tpot_ms=elapsed*2*batch/tokens,throughput=tokens*1000/elapsed,
                ready=waits.count(0),waited_blocks=sum(waits),mega_events=total_mega,c8_events=total_sfa)


if __name__=="__main__":
    writer=None
    for name in sys.argv[1:]:
        result=summarize(Path(name))
        if writer is None:
            writer=csv.DictWriter(sys.stdout,fieldnames=result)
            writer.writeheader()
        writer.writerow(result)
