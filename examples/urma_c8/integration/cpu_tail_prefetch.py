"""Fixed-address Host mailboxes, URMA packet delivery and captured wait/scatter."""
import atexit
import os
import ctypes as C
from pathlib import Path

import torch
from vllm_ascend.hisparse.cache_ops import _cache_layout
from integration.ascend034_slots import history_rows

LIB = Path(__file__).resolve().parents[1] / "native"
P, S = C.c_void_p, C.c_size_t
OBSERVATIONS = []


class Mailbox:
    def __init__(self, rt, tensors, tail, capacity):
        host, hot = rt.host_cache, rt.urma_bank.history if hasattr(rt, 'urma_bank') else rt.hot.cache
        row, page, _, stride = _cache_layout(host, hot)
        if row not in (656,1152):
            raise ValueError("Expected C8 or BF16 KV")
        self.ops = C.CDLL(str(LIB / "liburma_scatter.so"))
        self.cpu = C.CDLL(str(LIB / "libtail_prefetch_034.so"))
        self.ops.launch_signal_plan_ready.argtypes = [P, P]
        self.ops.launch_sparse_kv_scatter_flag.argtypes = [C.c_uint32,P,P,P,P,P]
        self.ops.host_register_mapped.argtypes = [P,S,C.POINTER(P)]
        self.cpu.start_urma_sender.argtypes = [P,P,P,P,S,S,P,S,S,S,S,P,P,P,P,C.c_int,S]
        self.cpu.start_urma_sender.restype = P
        self.cpu.stop_urma_sender.argtypes = [P]
        self.ops.host_unregister_mapped.argtypes = [P]
        batch,width = capacity,tensors[0].size(1)
        self.mapped = os.getenv("KV_MAPPED_DESC") == "1"
        self.capacity,self.width = batch,width
        if self.mapped:
            assert all(t.dtype == torch.int32 and t.is_contiguous() for t in tensors)
            span = batch*width
            self.buffer = torch.zeros(2*span+batch,dtype=torch.int32)
            self.addr = P()
            rc = self.ops.host_register_mapped(self.buffer.data_ptr(),self.buffer.numel()*4,C.byref(self.addr))
            if rc: raise RuntimeError(f"Descriptor mapping rc={rc}")
            self.copies = self.buffer.split([span,span,batch])
            self.ops.launch_publish_miss.argtypes = [P]*5+[C.c_uint32]*3
            self.ops.launch_publish_miss.restype = None
        else:
            self.copies = [torch.zeros((batch,*x.shape[1:]),dtype=x.dtype,device="cpu",pin_memory=True) for x in tensors]
        self.zeros = torch.zeros(batch,dtype=tensors[2].dtype,device=hot.device)
        size = 8 + batch*width*(24+row)
        self.packet = torch.empty(size,dtype=torch.uint8,pin_memory=True)
        self.staging = torch.empty(size,dtype=torch.uint8,device=hot.device)
        self.one = torch.ones(1,dtype=torch.int64,pin_memory=True)
        self.flag = torch.zeros(1,dtype=torch.int64,device=hot.device)
        self.obs = torch.zeros(64,dtype=torch.int32,device=hot.device)
        self.signal = torch.zeros(8,dtype=torch.int64)
        self.device_signal = P()
        rc = self.ops.host_register_mapped(self.signal.data_ptr(),64,C.byref(self.device_signal))
        if rc: raise RuntimeError(f"Host mapping rc={rc}")
        self.hot = hot
        self.host = host
        self.handle = self.cpu.start_urma_sender(self.signal.data_ptr(),*(x.data_ptr() for x in self.copies),
            batch,width,host.data_ptr(),host.size(0),hot.size(0),page,stride,self.packet.data_ptr(),
            self.staging.data_ptr(),self.flag.data_ptr(),self.one.data_ptr(),tail,row)
        OBSERVATIONS.append((tail,self))
        atexit.register(self.close)

    def close(self):
        self.cpu.stop_urma_sender(self.handle)
        self.ops.host_unregister_mapped(self.signal.data_ptr())
        if self.mapped: self.ops.host_unregister_mapped(self.buffer.data_ptr())

    def publish(self,tensors):
        batch = tensors[2].numel()
        if self.mapped:
            assert all(t.dtype==torch.int32 and t.is_contiguous() for t in tensors)
            assert batch<=self.capacity and all(t.numel()==batch*self.width for t in tensors[:2])
            self.ops.launch_publish_miss(torch.npu.current_stream().npu_stream,
                *(x.data_ptr() for x in tensors),self.addr,batch,self.capacity,self.width)
        else:
            for dst,src in zip(self.copies,tensors):
                dst[:batch].copy_(src,non_blocking=True)
            if batch < self.zeros.numel():
                self.copies[2][batch:].copy_(self.zeros[batch:],non_blocking=True)
        self.ops.launch_signal_plan_ready(torch.npu.current_stream().npu_stream,self.device_signal)

    def scatter(self):
        self.ops.launch_sparse_kv_scatter_flag(64,torch.npu.current_stream().npu_stream,
            self.flag.data_ptr(),self.staging.data_ptr(),self.hot.data_ptr(),self.obs.data_ptr())


class CpuTailPrefetch:
    def __init__(self):
        self.mailboxes = {}
        self.pending = {}

    def submit(self,cache,plan,batch,block):
        for member in cache.index_group_caches:
            rt = member.runtime
            if rt.is_group_leader: continue
            bank = getattr(rt, "urma_bank", None)
            host, hot = rt.host_cache, bank.history if bank is not None else rt.hot.cache
            table = bank.pages if bank is not None else rt.hot_block_table
            source = member.host_block_table if hasattr(member, "host_block_table") else member.source_block_table
            desc = history_rows(plan,batch,source[:batch],table[:batch],
                                block,host.size(0)//block,hot.size(0))
            tensors = desc.host_rows,desc.hot_rows,desc.counts
            key = id(rt)
            if key not in self.mailboxes:
                self.mailboxes[key] = Mailbox(rt,tensors,len(self.pending),plan.batch)
            box = self.mailboxes[key]
            box.publish(tensors)
            self.pending[id(rt)] = box

    def wait(self,runtime):
        self.pending.pop(id(runtime)).scatter()
