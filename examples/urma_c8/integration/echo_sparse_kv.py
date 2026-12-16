"""Rank-local Echo planning and MTE transfers for paged, split K/V."""
from pathlib import Path
import ctypes
import os

import torch

from echo_plan import TOPK, EchoPlan

DEFAULT_LOAD = Path(__file__).resolve().parents[1] / ".local/plan-load/libkv_plan_load.so"


def pack_decode_rows(indices, request_ids, token_to_req, query_ends, visible, pages,
                     width, block_size, host_blocks, token_columns, path2=False, *, gather_pages=False, ordered_input=False):
    """Mask invalid pages and pack ragged causal query rows by request."""
    ends = query_ends.long()
    starts = torch.cat((ends.new_zeros(1), ends[:-1]))
    lengths = ends - starts
    n, k = indices.shape
    batch = request_ids.shape[0]
    request = token_to_req.long().clamp(0, batch - 1)
    row = torch.arange(n, device=indices.device)
    lane = torch.arange(width, device=indices.device)
    source = starts[:, None] + lane
    actual = source.clamp(0, n - 1).flatten()
    live = (source < ends[:, None]) & (source < n) & (request_ids[:, None] != 0)
    live = live.flatten() & (token_to_req[actual] == torch.arange(
        batch, device=indices.device).repeat_interleave(width))
    page = indices.long().div(block_size, rounding_mode="floor")
    column = page.clamp(0, pages.shape[1] - 1)
    if gather_pages:
        physical = pages.index_select(0, request).gather(1, column)
    else:
        physical = pages[request[:, None], column]
    valid = ((indices >= 0) & (indices < visible[:, None]) & (indices < token_columns - 1)
             & (page < pages.shape[1]) & (physical >= 0) & (physical < host_blocks)
             & (token_to_req[:, None] == request[:, None]) & (request_ids[request, None] != 0)
             & (row[:, None] >= starts[request, None]) & (row[:, None] < ends[request, None])
             & (lengths[request, None] <= width))
    padding = 0 if path2 else token_columns
    masked = torch.where(valid, indices + 1 if path2 else indices, padding)
    packed = torch.where(live[:, None], masked[actual], padding)
    if ordered_input:
        if path2:
            raise ValueError("Ordered QLI integration uses the road2 QLI ABI")
        # Move masked holes to the end without changing the ascending order
        # or the multiplicity of valid keys. Echo counts duplicate misses
        # when it sizes the eviction window.
        keep = packed != padding
        valid_prefix = keep.cumsum(-1, dtype=torch.int32)
        column = torch.arange(k, dtype=torch.int32, device=indices.device)
        output_index = torch.where(keep, valid_prefix - 1, valid_prefix[:, -1:] + column - valid_prefix).long()
        ordered = torch.empty_like(packed).scatter_(1, output_index, packed)
        permutation = None
    else:
        ordered, permutation = packed.sort(dim=-1)
        output_index = None
    row_index = (request * width + row - starts[request]).clamp(0, batch * width - 1)
    return ordered, permutation, output_index, row_index, valid, starts, lengths


class PagedPlanLoad:
    def __init__(self, *, block_size, host_blocks, k_bytes, v_bytes, library=None, blocks=32):
        if (min(block_size, host_blocks, blocks) < 1
                or any(not 32 <= size <= 1024 or size % 32 for size in (k_bytes, v_bytes))):
            raise ValueError("invalid block geometry or split K/V row size")
        self.block_size = block_size
        self.host_blocks = host_blocks
        self.k_bytes, self.v_bytes = k_bytes, v_bytes
        self.blocks = blocks
        custom_kernel = library or os.environ.get("KV_PAGED_LOAD_SO")
        if custom_kernel:
            ctypes.CDLL(str(custom_kernel), mode=ctypes.RTLD_GLOBAL)
        dispatcher = os.environ.get("KV_PAGED_DISPATCH_SO") or DEFAULT_LOAD.with_name("libkv_paged_dispatch.so")
        torch.ops.load_library(str(dispatcher))

    def __call__(self, plan, dvas, resident, pages, stable, lengths, source):
        if pages.stride(1) != 1:
            raise ValueError("paged load requires consecutive block indices")
        if min(dvas) <= 0:
            raise ValueError("paged load requires mapped Host K/V addresses")
        state = [plan.buffers["miss_count"], plan.buffers["miss_tokens"], plan.buffers["miss_slots"],
                 pages, stable, lengths, plan.htd, plan.dth]
        geometry = [stable.numel(), plan.width * TOPK, resident[0].size(1), self.block_size, pages.stride(0),
                    pages.size(1), self.host_blocks, self.k_bytes, self.v_bytes, plan.token_columns,
                    int(source), self.blocks]
        torch.ops.kv_decode.paged_load(*resident, state, *dvas, geometry)


class EchoGroup:
    """A Plan per IndexShare owner, with one set of request slots for its successors."""

    def __init__(self, plan: EchoPlan, *, gather_pages=False, ordered_input=False):
        self.plan = plan
        self.gather_pages = gather_pages
        self.ordered_input = ordered_input
        device = plan.htd.device
        self.last_ids = torch.zeros(plan.batch, dtype=torch.long, device=device)
        self.direct = None
        self.slots = None
        self.stable = None
        self.lengths = None

    def prepare(self, indices, req_ids, token_to_req, query_ends, stable_by_row, visible, pages, load, on_ready=None):
        batch = req_ids.numel()
        plan = self.plan
        if batch > plan.batch:
            raise ValueError("decode batch exceeds the allocated Echo state")
        indices = indices.reshape(-1, TOPK)
        if self.ordered_input:
            from integration.ordered_pack import pack_rows, restore_slots
            floor = None
            if self.direct is not None:
                floor = self.direct.advance(req_ids, query_ends, stable_by_row, self.last_ids, plan)
            ordered, inverse = pack_rows(indices, req_ids, token_to_req, query_ends, visible, pages,
                                         plan.width, load.block_size, load.host_blocks, plan.token_columns,
                                         recent_floor=floor, capacity=plan.capacity)
            starts = torch.cat((query_ends.new_zeros(1), query_ends[:-1])).long()
            lengths = query_ends - starts
        else:
            ordered, permutation, _, packed_row, valid, starts, lengths = pack_decode_rows(
                indices, req_ids, token_to_req, query_ends, visible, pages, plan.width,
                load.block_size, load.host_blocks, plan.token_columns, plan.path2, gather_pages=self.gather_pages)
        ids = self.last_ids[:batch]
        if self.direct is None:
            plan.reset[:batch].copy_(ids != req_ids)
            ids.copy_(req_ids)
        def set_lengths():
            self.lengths = torch.where(req_ids != 0, lengths.clamp(0, plan.width), 0).int()
            self.stable = stable_by_row[starts.clamp(0, indices.shape[0] - 1)].clamp_min(0).int()

        if self.direct is not None:
            # The descriptor-only kernel gets its batch from the shape; it never reads tail metadata.
            self.stable = self.lengths = self.direct.low[:batch]
        elif on_ready is not None:
            set_lengths()
        plan.run_ordered(ordered, batch, defer_bookkeeping=on_ready is not None)
        if on_ready is not None:
            on_ready(batch)
        slots = plan.current_slots[:batch * plan.width]
        if self.ordered_input:
            self.slots = restore_slots(slots, inverse, token_to_req, query_ends, plan.width)
        else:
            slots = torch.empty_like(ordered).scatter_(1, permutation, slots - 1)
            self.slots = torch.where(valid, slots.index_select(0, packed_row), -1)
        if on_ready is None and self.direct is None:
            set_lengths()
