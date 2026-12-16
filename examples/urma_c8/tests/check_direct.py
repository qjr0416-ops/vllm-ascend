import torch, torch_npu
from integration.ascend034_slots import LayerRows
from integration.direct_sfa import DirectKV
from types import SimpleNamespace
import glob
torch.ops.load_library(glob.glob("/data/q00977746/direct034/runtime/vllm_ascend/vllm_ascend_C*.so")[0])
torch.npu.set_device(0)
torch.manual_seed(123)
for batch in (1,2,4,8):
    n=batch*4
    rows=LayerRows(batch,128,n,"npu")
    cache=DirectKV(rows,batch,8192)
    hot=torch.randn(batch*64,128,576,dtype=torch.bfloat16).npu()
    pages=torch.randperm(batch*64,dtype=torch.int32).view(batch,64).npu()
    slots=torch.arange(1,8193,dtype=torch.int32).repeat(batch,1).npu()
    counts=torch.full((batch,),8192,dtype=torch.int32).npu()
    plan=SimpleNamespace(buffers=dict(miss_count=counts,miss_slots=slots))
    cache.update(hot,pages,plan)
    assert torch.equal(cache.k[:batch*8192].cpu(),hot.cpu()[pages.cpu().long()].reshape(-1,576)[:,:512])
    rows.k.normal_()
    rows.v.normal_()
    owners=torch.arange(batch,dtype=torch.int32).repeat_interleave(4)
    s=torch.randint(0,8320,(n,2048),dtype=torch.int32)
    s[:,0]=8320
    s[:,1]=8192
    s[1,2::3]=-1
    s[2].fill_(-1)
    s[3,2:8]=0
    idx,live=cache.indices(s.npu(),owners.npu(),pages,hot.size(0))
    mapped=torch.where(s<8192,owners[:,None]*8192+s,batch*8192+torch.where(s<8320,owners[:,None]*128+s-8192,batch*128+s-8320))
    valid=s>=0
    ref=torch.where(valid,mapped,-1).gather(1,(~valid).int().argsort(stable=True,dim=-1))
    assert torch.equal(idx.cpu()[:,0],ref)
    q=torch.randn(n,64,512,dtype=torch.bfloat16).npu()
    rope=torch.randn(n,64,64,dtype=torch.bfloat16).npu()
    got=cache.attend(q,rope,idx,live,0.04)
    selected=ref.clamp_min(0).long().npu()
    k=cache.k[selected].view(-1,128,1,512)
    v=cache.v[selected].view(-1,128,1,64)
    base=torch.where(ref>=0,torch.arange(2048,dtype=torch.int32),-1)[:,None,:].npu()
    result=torch.ops._C_ascend.npu_sparse_flash_attention(query=q,key=k,value=k,
        sparse_indices=base,scale_value=0.04,sparse_block_size=1,
        block_table=torch.arange(n*16,dtype=torch.int32).view(n,16).npu(),
        actual_seq_lengths_query=cache.ends[:n],actual_seq_lengths_kv=valid.sum(1).int().clamp_min(1).npu(),
        query_rope=rope,key_rope=v,layout_query="TND",layout_kv="PA_BSND",sparse_mode=3,attention_mode=2)
    if isinstance(result,tuple): result=result[0]
    expected=result.masked_fill((live==0)[:,None,None],0)
    torch.testing.assert_close(got.cpu(),expected.cpu(),rtol=0,atol=0)
    print("PASS",batch,flush=True)
