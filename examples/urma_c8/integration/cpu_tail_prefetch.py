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
    def __init__(self, rt, tensors, tail, capacity, owner=None):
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
        self.owner = owner
        if owner is not None:
            self.copies = owner.copies
        elif self.mapped:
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
        if owner is None:
            self.signal = torch.zeros(8,dtype=torch.int64)
            self.device_signal = P()
            rc = self.ops.host_register_mapped(self.signal.data_ptr(),64,C.byref(self.device_signal))
            if rc: raise RuntimeError(f"Host mapping rc={rc}")
        else:
            self.signal = owner.signal
        self.hot = hot
        self.host = host
        self.handle = self.cpu.start_urma_sender(self.signal.data_ptr(),*(x.data_ptr() for x in self.copies),
            batch,width,host.data_ptr(),host.size(0),hot.size(0),page,stride,self.packet.data_ptr(),
            self.staging.data_ptr(),self.flag.data_ptr(),self.one.data_ptr(),tail,row)
        OBSERVATIONS.append((tail,self))
        atexit.register(self.close)

    def close(self):
        self.cpu.stop_urma_sender(self.handle)
        if self.owner is not None: return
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

    def submit(self, cache, plan, batch, block, leader_desc):
        # Core binds all members to the same source table. Only DirectC8
        # banks have identical destination page numbering across layers.
        leader = cache.runtime
        leader_bank = getattr(leader, "urma_bank", None)
        shared_source = getattr(cache, "host_block_table", None)
        if shared_source is None:
            shared_source = cache.source_block_table
        owner = None
        publish = []
        for member in cache.index_group_caches:
            rt = member.runtime
            if rt.is_group_leader:
                continue
            bank = getattr(rt, "urma_bank", None)
            source = getattr(member, "host_block_table", None)
            if source is None:
                source = member.source_block_table
            shared = (leader_bank is not None and bank is not None
                      and source is shared_source and bank.history.shape == leader_bank.history.shape
                      and rt.host_cache.shape == leader.host_cache.shape)
            if shared:
                desc = leader_desc
            else:
                hot = bank.history if bank is not None else rt.hot.cache
                table = bank.pages if bank is not None else rt.hot_block_table
                desc = history_rows(plan, batch, source[:batch], table[:batch],
                                    block, rt.host_cache.size(0)//block, hot.size(0))
            tensors = desc.host_rows, desc.hot_rows, desc.counts
            key = id(rt)
            parent = owner if shared else None
            if key not in self.mailboxes:
                self.mailboxes[key] = Mailbox(rt, tensors, len(self.pending), plan.batch, parent)
            box = self.mailboxes[key]
            if box.owner is not parent:
                raise RuntimeError("IndexShare mailbox layout changed")
            if parent is None:
                publish.append((box, tensors))
                if shared:
                    owner = box
            self.pending[key] = box
        # Register every reader before advancing the common sequence.
        # Each tail retains its own packet, staging allocation and ready flag.
        for box, tensors in publish:
            box.publish(tensors)

    def wait(self,runtime):
        self.pending.pop(id(runtime)).scatter()
