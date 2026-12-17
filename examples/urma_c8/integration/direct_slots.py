"""Direct decode KV outputs and the recent portion of each request's resident cache."""
from pathlib import Path

import torch
import triton

from integration.direct_slots_kernels import advance_recent, writeback_rows


class RecentPositions:
    """One page of recent positions, shared by the plan owners and their successors."""

    def __init__(self, plan, page):
        self.page = page
        self.low = torch.zeros_like(plan.avail)
        self.end = torch.zeros_like(plan.avail)

    def advance(self, ids, ends, stable_by_row, previous_ids, plan):
        floor = self.low[:ids.numel()]
        advance_recent[(1,)](ids, ends, stable_by_row, previous_ids, self.low, self.end, plan.reset,
                             ids.numel(), stable_by_row.numel(), plan.width, self.page,
                             triton.next_power_of_2(ids.numel()))
        return floor


class DirectKV:
    def __init__(self, manager):
        self.manager = manager
        rows, stride = manager.topk_buffers_k[0].shape[:2]
        self.page = manager.block_size
        self.capacity = manager.topk_buffer_size
        if stride != self.capacity + self.page or manager.decode_width > self.page:
            raise ValueError("Apply the direct-decode-slots framework patch before allocating KV")
        self.pages = torch.arange(rows * stride // self.page, device=manager.topk_buffers_k[0].device,
                                  dtype=torch.int32).view(rows, stride // self.page)
        width = manager.decode_width
        self.bank_pages = triton.cdiv(rows * width, self.page)
        self.bank_start = rows * stride
        shared_pages = torch.arange(self.bank_start // self.page,
                                    self.bank_start // self.page + self.bank_pages,
                                    dtype=torch.int32, device=self.pages.device)
        self.pages = torch.cat((self.pages, shared_pages.expand(rows, -1)), dim=1)
        self.stride = stride
        torch.ops.load_library(str(Path(__file__).resolve().parents[1] / ".local/plan-load/libkv_decode_out.so"))

    def planes(self, layer):
        m = self.manager
        pages = self.bank_start // self.page + self.bank_pages
        planes = []
        for cache in (m.topk_buffers_k[layer], m.topk_buffers_v[layer]):
            heads, dim = cache.shape[-2:]
            planes.append(cache.as_strided((pages, self.page, heads, dim),
                                           (self.page * heads * dim, heads * dim, dim, 1)))
        return tuple(planes)

    def resident_views(self, layer, rows, requests):
        m = self.manager
        k, v = self.planes(layer)
        return (k, v, m.current_slots_npu[:rows], self.pages[:requests],
                m.resident_query_lens_npu[:rows], m.resident_seq_lens_npu[:rows])

    def produce(self, attention, kv, cos, sin, slots, metadata):
        m = self.manager
        layer = m._get_offload_layer_id(attention._offload_layer_name())
        k, v = self.planes(layer)
        rows = kv.size(0)
        if rows > self.bank_pages * self.page:
            raise ValueError("decode batch exceeds the reserved QKV output bank")
        k_rows = k.view(-1, k.size(-1))[self.bank_start:self.bank_start + rows]
        v_rows = v.view(-1, 1, 1, v.size(-1))[self.bank_start:self.bank_start + rows]
        rms, rope = kv.view(rows, 1, 1, -1).split((k.size(-1), v.size(-1)), dim=-1)
        torch.ops.kv_decode.kv_out(rms.reshape(rows, -1), attention.kv_a_layernorm.weight,
                                   attention.kv_a_layernorm.variance_epsilon, rope, cos, sin, k_rows, v_rows)
        count = min(rows, slots.numel(), metadata.token_to_req.numel())
        writeback_rows[(count,)](
            metadata.token_to_req, metadata.req_ids_tensor, slots, k_rows, v_rows, k, v,
            m.d2h_src_ptrs_npu, m.d2h_dst_ptrs_npu, m.d2h_lengths_npu, m.d2h_size_npu,
            m.dvas_k_bases[layer], m.dvas_v_bases[layer],
            k.size(-1), v.size(-1), self.stride, self.capacity, self.page,
            m.k_caches_cpu[layer].size(0) * self.page, metadata.req_ids_tensor.numel(), count)
        m._submit_kv_writeback(k.device)
        return v_rows, k_rows.view(rows, 1, 1, -1)
