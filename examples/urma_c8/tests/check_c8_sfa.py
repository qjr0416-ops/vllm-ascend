import glob
import torch
import torch_npu

torch.npu.set_device(0)
torch.ops.load_library(glob.glob("/data/q00977746/direct034/runtime/vllm_ascend/vllm_ascend_C*.so")[0])
torch.manual_seed(20)
n=4096
q=torch.randn(4,64,576,dtype=torch.bfloat16)
k=(torch.randn(n,512)*2).to(torch.float8_e4m3fn)
r=torch.randn(n,64,dtype=torch.bfloat16)
s=torch.rand(n,4)*0.1+0.05
cache=torch.cat([x.view(torch.uint8) for x in (k,r,s)],-1).view(torch.float8_e4m3fn).view(n,1,656).npu()
idx=torch.randint(n,(4,1,2048),dtype=torch.int32)
idx[1,:,1300:]=-1
idx[2].fill_(-1)
out=torch.ops._C_ascend.npu_kv_quant_sparse_flash_attention_vllm(
    query=q.npu(),key=cache,value=cache,sparse_indices=idx.npu(),scale_value=576**-0.5,
    sparse_block_size=1,actual_seq_lengths_query=torch.tensor([4],dtype=torch.int32).npu(),
    actual_seq_lengths_kv=torch.tensor([n],dtype=torch.int32).npu(),layout_query="TND",
    layout_kv="TND",sparse_mode=0,attention_mode=2,quant_scale_repo_mode=1,
    tile_size=128,key_quant_mode=2,value_quant_mode=2,rope_head_dim=64,return_softmax_lse=False)
if isinstance(out,tuple): out=out[0]
assert out.dtype==torch.bfloat16
v=(k.float()*s.repeat_interleave(128,-1)).bfloat16().float()
key=torch.cat([v,r.float()],-1)
for i in range(4):
    ids=idx[i,0].long()
    ids=ids[ids>=0]
    ref=(q[i].float()@key[ids].T*576**-0.5).softmax(-1)@v[ids]
    got=out[i].cpu().float()
    print(i,len(ids),(got-ref).abs().max().item())
    torch.testing.assert_close(got,ref,atol=1e-3,rtol=1e-2)
print("C8_BF16_PASS")
