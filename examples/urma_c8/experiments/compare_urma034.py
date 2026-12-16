"""Summarize one fresh run directory per mode, with ranks aligned by step."""
import json
import sys
from pathlib import Path
import numpy as np

for path in map(Path,sys.argv[1:]):
    ranks=[path/f"rank{i}" for i in range(2)]
    runs=[json.loads((r/"timing.json").read_text()) for r in ranks]
    assert [r["rank"] for r in runs]==[0,1]
    assert len({r["mode"] for r in runs})==1
    batch=runs[0].get("batch",16)
    assert batch==runs[1].get("batch",16)
    duration=max(r["elapsed_ms"] for r in runs)
    steps=np.array([r["steps"] for r in runs])
    assert steps.shape==(2,60,2)
    tokens=sum(r["tokens"] for r in runs)
    assert tokens==steps[:,:,1].sum()
    print(path, "tokens",tokens, "ms/step",round(duration/60,3),
          "tokens/request/step",round(tokens/(60*batch*2),4),
          "TPOT(ms)",round(duration*batch*2/tokens,3),"tokens/s",round(tokens*1000/duration,1))
    for i,r in enumerate(runs):
        print(" rank",i,"CPUs",len(r["cpus"]),"step ms p50/p95/p99",
              np.percentile(steps[i,:,0],[50,95,99]).round(3),"tokens",r["tokens"])
    rows=[]
    for rank in ranks:
        ready=json.loads((rank/"ready.json").read_text())
        assert len(ready)==36 and {(s,i) for s,i,*_ in ready}=={(s,i) for s in range(3) for i in range(12)}
        assert all(t==1+i%3 and 0<=wait<=blocks==64 for s,i,t,wait,blocks in ready)
        rows.extend(ready)
    for tail in range(1,4):
        waits=[w for s,i,t,w,b in rows if t==tail]
        print(" L",tail,"ready",waits.count(0),"/",len(waits),"waiting blocks",sum(waits))
