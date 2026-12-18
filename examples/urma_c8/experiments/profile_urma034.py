import os
import json
import time
from pathlib import Path
dp=int(os.getenv("KV_DP_SIZE","4"))
assert dp in (4,8) and int(os.environ["WORLD_SIZE"])==dp
# Apply the rank mask before loading torch and its helper pools.
if masks := os.getenv("KV_RANK_CPUS"):
    groups=[set(map(int,part.split(","))) for part in masks.split(";")]
    assert len(groups)==dp and len(set.union(*groups))==sum(map(len,groups))
    mask=groups[int(os.environ["LOCAL_RANK"])]
    assert mask and mask <= os.sched_getaffinity(0)
    os.sched_setaffinity(0,mask)

import numpy as np
import torch
import torch_npu
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
from vllm.distributed.parallel_state import get_world_group

from vllm.distributed.parallel_state import GroupCoordinator
all_gather = GroupCoordinator.all_gather

def chunked_all_gather(group, input_, dim=-1):
    byte_limit = 2 * 1024 * 1024
    size = input_.numel() * input_.element_size()
    if size <= byte_limit or input_.ndim < 2 or group.world_size == 1:
        return all_gather(group, input_, dim)
    axis = input_.ndim - 1 if dim % input_.ndim == 0 else 0
    slice_bytes = size // input_.shape[axis]
    chunk = max(1, byte_limit // slice_bytes)
    parts = [all_gather(group, part.contiguous(), dim) for part in input_.split(chunk, dim=axis)]
    return torch.cat(parts, dim=axis)

def reduce_scatter(group, input_, dim=-1):
    if group.world_size == 1:
        return input_
    return group.all_reduce(input_).chunk(group.world_size, dim=dim)[group.rank_in_group].contiguous()

GroupCoordinator.all_gather = chunked_all_gather
GroupCoordinator.reduce_scatter = reduce_scatter

c8=os.getenv("KV_C8_125K")=="1"
if c8:
    from importlib.metadata import version
    import importlib.util
    assert version("vllm").split("+")[0]=="0.35.0"
    assert Path(importlib.util.find_spec("vllm_ascend").origin).resolve().parents[1] == Path(__file__).resolve().parents[3]
    assert importlib.util.find_spec("cann_ops_transformer") is not None
    assert os.environ["KV_PREFETCH_MODE"]=="pipeline"
    print("UPSTREAM",version("vllm-ascend"),importlib.util.find_spec("vllm_ascend").origin,flush=True)
rank=int(os.environ["RANK"])
batch=int(os.getenv("LOCAL_BATCH","16"))
assert batch in (1,2,4,8,16)
pack="c8" if c8 else os.getenv("KV_PACK","triton")
root=Path(os.environ["TEST_DIR"])
mode=os.getenv("KV_PREFETCH_MODE","legacy")
out=Path(os.environ["EXPERIMENT_DIR"])/os.getenv("KV_RUN_DIR","profiles-"+mode)/f"rank{rank}"
out.mkdir(parents=True, exist_ok=True)
import sys
drafts = 0 if "--no-mtp" in sys.argv else 3
llm=LLM(model=str(root/"model"), worker_cls="integration.worker034.RecentDecodeWorker",
    distributed_executor_backend="external_launcher", data_parallel_size=dp,
    tensor_parallel_size=1, enable_expert_parallel=True, quantization="ascend",
    speculative_config={"method":"mtp","num_speculative_tokens":drafts} if drafts else None,
    attention_config={"indexer_kv_dtype":"fp8","hisparse_config":{"eager_host_mirror":True,
        "device_buffer_size":8192,"reserve_hot_on_admission":True}},
    kv_transfer_config={"kv_connector":"HiSparseConnector","kv_role":"kv_both",
        "kv_connector_extra_config":{"host_pool_gib":32,"transfer_backend":"memfabric"}},
    kv_cache_memory_bytes=24<<30, max_model_len=(128512 if c8 else 200512), max_num_seqs=batch,max_num_batched_tokens=2048,block_size=128,
    enforce_eager=False,compilation_config=dict(cudagraph_mode='FULL_DECODE_ONLY',cudagraph_capture_sizes=[batch*(1+drafts)]),enable_prefix_caching=True,async_scheduling=False,
    additional_config={"enable_cpu_binding":False,**({"enable_fused_mc2":2} if c8 else {})},
    **({"kv_cache_dtype":"fp8","dtype":"bfloat16"} if c8 else {}),seed=0)
engine=llm.llm_engine
prompt=np.load(root/"data/prompt_swe_200k.npy").tolist()
suffix=np.load(root/"data"/os.getenv("KV_SUFFIX_FILE","swe_suffixes_32x16.npy")).tolist()
if dp==8 and len(suffix)<dp*batch:
    raise ValueError("Provide at least DP x batch independent suffixes via KV_SUFFIX_FILE")
assert len(prompt)==200000
if c8:
    prompt=prompt[:128000]
    assert batch in (1,2,4,8)
    assert len(prompt)==128000 and all(len(x)==16 for x in suffix)
    print("C8_INPUT",len(prompt),batch,flush=True)
params=SamplingParams(max_tokens=512,ignore_eos=True,temperature=0,detokenize=False)
for i in range(batch):
    engine.add_request(f"r{rank}-{i}",TokensPrompt(prompt_token_ids=prompt[:-16]+suffix[rank*(8 if dp==4 else batch)+i]),params)
group=get_world_group().cpu_group
while True:
    results=engine.step()
    if not engine.get_num_unfinished_requests():
        raise RuntimeError("Could not sustain local batch")
    full=torch.tensor([int(len(results)==batch and all(r.outputs[0].token_ids for r in results))])
    torch.distributed.all_reduce(full,op=torch.distributed.ReduceOp.MIN,group=group)
    if full.item():break
def lengths(results):
    counts={r.request_id:len(r.outputs[0].token_ids) for r in results}
    assert len(counts)==batch and not any(r.finished for r in results)
    return counts

for _ in range(5):
    previous=lengths(engine.step())
if c8:
    from integration.worker034 import evidence
    assert evidence["mega"] and evidence["c8"] and evidence["hisparse"], evidence
    (out/"evidence.json").write_text(json.dumps(evidence))
    print("CHECKS",evidence,flush=True)
torch.npu.synchronize()
torch.distributed.barrier(group=group)
samples=[]
start=last=time.perf_counter_ns()
for _ in range(60):
    results=engine.step()
    current=lengths(results)
    produced=[n-previous[key] for key,n in current.items()]
    assert min(produced)>0 and max(produced)<=4
    previous=current
    now=time.perf_counter_ns()
    samples.append([(now-last)/1e6,sum(produced)])
    last=now
torch.npu.synchronize()
elapsed=(time.perf_counter_ns()-start)/1e6
(out/"output.json").write_text(json.dumps({r.request_id:list(r.outputs[0].token_ids) for r in results}))
tokens=sum(row[1] for row in samples)
report=dict(dp=dp,drafts=drafts,layers=json.loads((root/"model/config.json").read_text())["num_hidden_layers"],batch=batch,pack=pack,mode=mode,rank=rank,elapsed_ms=elapsed,tokens=tokens,
            tpot_ms=elapsed*batch/tokens,steps=samples,cpus=sorted(os.sched_getaffinity(0)))
(out/"timing.json").write_text(json.dumps(report))
print("TIMING",rank,mode,elapsed,tokens,report["tpot_ms"],flush=True)
torch.distributed.barrier(group=group)
from integration.cpu_tail_prefetch import OBSERVATIONS
ready=[]

prof=torch_npu.profiler
cfg=prof._ExperimentalConfig(profiler_level=prof.ProfilerLevel.Level1,aic_metrics=prof.AiCMetrics.PipeUtilization,
    export_type=[prof.ExportType.Text,prof.ExportType.Db],mstx=True)
with prof.profile(activities=[prof.ProfilerActivity.CPU,prof.ProfilerActivity.NPU],experimental_config=cfg,
    on_trace_ready=prof.tensorboard_trace_handler(str(out),analyse_flag=True)) as p:
    for step in range(3):
        with torch.inference_mode():
            for _,box in OBSERVATIONS: box.obs.fill_(-1)
        results=engine.step()
        assert len(results)==batch
        torch.npu.synchronize()
        for index,(tail,box) in enumerate(OBSERVATIONS):
            values=box.obs.cpu().tolist()
            if values[0] != -1:
                ready.append([step,index,tail+1,sum(values),len(values)])
        p.step()
(out/"ready.json").write_text(json.dumps(ready))
print("PROFILE_COMPLETE",rank,flush=True)
