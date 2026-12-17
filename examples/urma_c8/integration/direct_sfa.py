"""Persistent split KV for direct paged SFA. Only historical misses need conversion."""
import torch
import triton
import triton.language as tl


@triton.jit
def _refresh(hot, pages, slots, counts, k, v, CAP: tl.constexpr, WIDTH: tl.constexpr,
             STRIDE: tl.constexpr, PS: tl.constexpr, PX: tl.constexpr, NP: tl.constexpr,
             LANES: tl.constexpr):
    r = tl.program_id(0)
    count = tl.load(counts+r)
    x = tl.arange(0, 512)
    y = tl.arange(0, 64)
    for j in range(tl.program_id(1), count, LANES):
        slot = tl.load(slots+r*WIDTH+j)-1
        valid = (slot >= 0) & (slot < CAP)
        page = tl.load(pages+r*PS+(slot//128)*PX, mask=valid, other=-1)
        if valid & (page >= 0) & (page < NP):
            src = page.to(tl.int64)*STRIDE + (slot%128)*576
            dst = r*CAP+slot
            tl.store(k+dst*512+x, tl.load(hot+src+x))
            tl.store(v+dst*64+y, tl.load(hot+src+512+y))


@triton.jit
def _indices(slots, owners, pages, out, nonempty, B: tl.constexpr, CAP: tl.constexpr,
             LIMIT: tl.constexpr, NP: tl.constexpr, PS: tl.constexpr, PX: tl.constexpr,
             K: tl.constexpr, ACTIVE: tl.constexpr):
    i = tl.program_id(0)
    r = tl.load(owners+i)
    col = tl.arange(0,K)
    s = tl.load(slots+i*K+col)
    live = (r >= 0) & (r < ACTIVE) & (s >= 0)
    page = tl.load(pages+r*PS+(s//128)*PX, mask=live & (s<CAP), other=-1)
    addr = tl.where(s<CAP, r*CAP+s, B*CAP+tl.where(s<CAP+128,
                    r*128+s-CAP, B*128+s-CAP-128))
    valid = live & tl.where(s<CAP, (page>=0) & (page<NP), addr<LIMIT)
    mask = valid.to(tl.int32)
    prefix = tl.cumsum(mask,0)
    total = tl.sum(mask,0)
    pos = tl.where(valid, prefix-1, total+col-prefix)
    tl.store(out+i*K+pos, tl.where(valid,addr,-1))
    tl.store(nonempty+i,total)


class DirectKV:
    def __init__(self, rows, batch, capacity):
        self.b, self.cap = batch, capacity
        start = batch*capacity
        self.limit = start+rows.k.shape[0]
        opts = dict(device=rows.k.device, dtype=torch.int32)
        self.k = rows.k.new_empty((self.limit,512))
        self.v = rows.v.new_empty((self.limit,64))
        rows.k, rows.v = self.k[start:], self.v[start:]
        n = rows.k.shape[0]-rows.bank
        self.table = torch.arange(self.limit//128, **opts).repeat(n,1)
        self.ends = torch.arange(1,n+1, **opts)
        self.lengths = torch.full((n,),self.limit,**opts)

    def update(self, hot, pages, plan):
        slots = plan.buffers["miss_slots"]
        _refresh[(pages.size(0),128)](hot,pages,slots,plan.buffers["miss_count"],
            self.k,self.v,self.cap,slots.size(1),hot.stride(0),*pages.stride(),hot.size(0),128)

    def indices(self, slots, owners, pages, npages):
        n,k = slots.shape
        assert slots.is_contiguous() and k == 2048 and n <= self.ends.numel()
        out = torch.empty_like(slots)
        live = torch.empty(n,device=slots.device,dtype=torch.int32)
        _indices[(n,)](slots,owners,pages,out,live,self.b,self.cap,self.limit,
                       npages,*pages.stride(),k,pages.size(0))
        return out[:,None,:], live

    def attend(self, query, rope, indices, live, scale):
        n = query.size(0)
        key = self.k.view(-1,128,1,512)
        result = torch.ops._C_ascend.npu_sparse_flash_attention(
            query=query,key=key,value=key,sparse_indices=indices,scale_value=scale,
            sparse_block_size=1,block_table=self.table[:n],
            actual_seq_lengths_query=self.ends[:n],actual_seq_lengths_kv=live.clamp_min(1),
            query_rope=rope,key_rope=self.v.view(-1,128,1,64),layout_query="TND",
            layout_kv="PA_BSND",sparse_mode=3,attention_mode=2)
        if isinstance(result,tuple):
            result = result[0]
        return result.masked_fill((live==0)[:,None,None],0)
