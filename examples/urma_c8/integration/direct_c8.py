"""A5 native C8 cache. Keep FP8, RoPE and scale bytes intact through URMA."""
import torch
import triton
import triton.language as tl
from integration.direct_sfa import DirectKV


@triton.jit
def _refresh_c8(hot, pages, slots, counts, out, CAP: tl.constexpr, WIDTH: tl.constexpr,
                STRIDE: tl.constexpr, PS: tl.constexpr, PX: tl.constexpr, NP: tl.constexpr):
    r = tl.program_id(0)
    x = tl.arange(0,256)
    for j in range(tl.program_id(1),tl.load(counts+r),128):
        s = tl.load(slots+r*WIDTH+j)-1
        page = tl.load(pages+r*PS+(s//128)*PX,mask=(s>=0)&(s<CAP),other=-1)
        if (page>=0) & (page<NP):
            src = page.to(tl.int64)*STRIDE+(s%128)*164
            data = tl.load(hot+src+x,mask=x<164,other=0)
            tl.store(out+(r*CAP+s)*164+x,data,mask=x<164)


@triton.jit
def _store_c8(src, dest, owners, positions, ends, ids, B: tl.constexpr, START: tl.constexpr,
              CURRENT: tl.constexpr):
    i = tl.program_id(0)
    r = tl.load(owners+i)
    x = tl.arange(0,256)
    data = tl.load(src+i*164+x,mask=x<164,other=0)
    tl.store(dest+(CURRENT+i)*164+x,data,mask=x<164)
    valid = (r>=0)&(r<B)
    valid &= i < tl.load(ends+r,mask=valid,other=0)
    valid &= tl.load(ids+r,mask=valid,other=0)!=0
    pos = tl.load(positions+i)
    if valid & (pos>=0):
        tl.store(dest+(START+r*128+pos%128)*164+x,data,mask=x<164)


class DirectC8:
    indices = DirectKV.indices

    def __init__(self,batch,capacity,bank_rows,device):
        self.b,self.cap = batch,capacity
        self.start = batch*capacity
        self.current = self.start+128*batch
        self.limit = self.current+triton.cdiv(bank_rows,128)*128
        self.cache = torch.empty((self.limit//128,128,656),device=device,dtype=torch.float8_e4m3fn)
        # Only the first B*capacity rows are writable by history transfers.
        # Recent and current rows are private to the decode writer.
        self.history = self.cache[:self.start//128]
        self.pages = torch.arange(self.start//128, device=device, dtype=torch.int32).view(batch, -1)
        self.key_length = torch.full((1,), self.limit, device=device, dtype=torch.int32)
        self.ends = torch.arange(1,bank_rows+1,device=device,dtype=torch.int32)

    def record(self,packed,m,ids):
        n,b = m.num_decode_tokens,m.num_decodes
        assert packed.is_contiguous() and packed.size(1)==656 and n<=self.limit-self.current
        _store_c8[(n,)](packed.view(torch.int32),self.cache.view(torch.int32),
                         m.req_id_per_token,m.positions,m.query_start_loc[1:b+1],ids,b,self.start,self.current)

    def update(self,hot,pages,plan):
        assert hot.dtype==self.cache.dtype and hot.shape[1:]==(128,656)
        slots=plan.buffers["miss_slots"]
        _refresh_c8[(pages.size(0),128)](hot.view(torch.int32),pages,slots,plan.buffers["miss_count"],
            self.cache.view(torch.int32),self.cap,slots.size(1),hot.stride(0)//4,*pages.stride(),hot.size(0))
