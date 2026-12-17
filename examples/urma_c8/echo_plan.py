"""Rank-local Echo state for one fixed-batch GLM IndexShare group."""
import os
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parent
DEFAULT_LIBRARY = ROOT / "vendor/echo/build/libsimt_vs_echo_ops.so"
TOPK, CAPACITY = 2048, 8192


def workspace_elements(batch, width, capacity=CAPACITY):
    # Same int32 upper bound as the measured road2 harness, one block per request.
    topk = TOPK
    elements = batch * (capacity + 5 + width * 3 * topk)
    elements = (elements + 7) & ~7
    elements += batch * (3 * ((capacity + 31) // 32) + 8) + 2 * batch
    elements = (elements + 7) & ~7
    elements += batch * (2 * capacity + 1)
    shard = 4 * (1 << capacity.bit_length()) + 2 * 64 * 256 + 256 + 8192
    return ((elements + 1) & ~1) + batch * shard


def load_echo(library=None):
    path = Path(library or os.environ.get("KV_ROAD2_SO") or DEFAULT_LIBRARY).resolve(strict=True)
    if str(path) in torch.ops.loaded_libraries:
        return
    if hasattr(torch.ops.sparse_kv_plan_op, "echo_lru_qli") or hasattr(torch.ops.sparse_kv_plan_op, "echo_lru"):
        raise RuntimeError(f"another Echo library already registered in this worker; requested {path}")
    torch.ops.load_library(str(path))


class EchoPlan:
    """Persistent across steps. The worker owns one instance per independent group.

    Row r always identifies the same request until reset[r] is asserted for the
    next plan. Buffers, reset and positions must be on the worker's device.
    """
    def __init__(self, batch, width, token_columns, device, library=None, *, capacity=CAPACITY, path2_library=None,
                 bookkeeping_stream=None):
        if not (1 <= batch <= 32 and 1 <= width <= 4 and 2 <= token_columns <= 1 << 24):
            raise ValueError("Echo requires B=1..32, P=1..4 and at most 2^24 token columns")
        if not width * TOPK <= capacity <= CAPACITY:
            raise ValueError("Echo capacity must hold all MTP rows and be at most 8192")
        self.path2 = path2_library is not None
        if self.path2 and width not in (1, 2, 4):
            raise ValueError("Path2 supports verify widths 1, 2 and 4")
        load_echo(path2_library or library)
        if self.path2 and not hasattr(torch.ops.sparse_kv_plan_op, "echo_lru_join"):
            raise ValueError("Path2 requires the three-kernel Echo library")
        self.tiled = os.environ.get("KV_ECHO_TILED_BOOKKEEPING")
        if self.tiled is not None and (self.tiled not in ("main", "side") or self.path2
                or not hasattr(torch.ops.sparse_kv_plan_op, "echo_lru_qli_split")):
            raise ValueError("tiled bookkeeping requires main or side and the split QLI library")
        self.book_stream = bookkeeping_stream
        if self.tiled == "side" and self.book_stream is None:
            self.book_stream = torch.npu.Stream(device=device)
        if self.book_stream is not None:
            self.book_ready, self.book_done = torch.npu.Event(), torch.npu.Event()
        self.capacity = capacity
        self.batch, self.width, self.token_columns = batch, width, token_columns
        i32 = dict(device=device, dtype=torch.int32)
        self.htd = torch.full((batch, token_columns), torch.iinfo(torch.int32).max if self.path2 else -1,
                              device=device, dtype=torch.int32 if self.path2 else torch.int16)
        self.htd[:, 0] = 0
        self.dth = torch.full((batch, capacity+1), torch.iinfo(torch.int32).max, **i32)
        self.lru = torch.zeros((batch, capacity+8), **i32)
        self.free_slots = torch.zeros((batch, capacity+TOPK), **i32)
        self.free_slots[:, :capacity] = torch.arange(capacity, 0, -1, **i32)
        self.avail = torch.full((batch,), capacity, **i32)
        self.fifo = torch.ones((batch,), **i32)
        self.fresh = torch.ones((batch,), device=device, dtype=torch.uint8)
        self.spl = torch.full((batch,), token_columns, **i32)
        self.reset = torch.zeros_like(self.fresh)
        self.current_slots = torch.empty((batch*width, TOPK), **i32)
        self.buffers = dict(htd=self.htd, dth=self.dth,
                            miss_count=torch.empty((batch,), **i32),
                            miss_tokens=torch.empty((batch, width*TOPK), **i32),
                            miss_slots=torch.empty((batch, width*TOPK), **i32))
        self.workspace = torch.empty(workspace_elements(batch, width, capacity), **i32)

    def __call__(self, indices, *, padded=True):
        if (indices.dtype != torch.int32 or indices.device != self.htd.device
                or tuple(indices.shape) not in ((self.batch*self.width, TOPK), (self.batch*self.width, 1, TOPK))):
            raise ValueError("expected rank-local int32 QLI [B*P, K] or [B*P, 1, K]")
        raw = indices.reshape(self.batch*self.width, TOPK)
        if padded:
            # Echo merges ascending lists and encodes padding as the largest key.
            raw = torch.where(raw < 0, -1 if self.path2 else self.token_columns, raw)
        if self.path2:
            raw = raw + 1
        ordered, order = raw.sort(dim=-1)
        self.run_ordered(ordered, self.batch)
        slots = torch.empty_like(self.current_slots)
        slots.scatter_(1, order, self.current_slots - 1)
        self.join_bookkeeping()
        return slots.view_as(indices)

    def run_ordered(self, ordered, batch, *, defer_bookkeeping=False):
        """Plan a prefix of the allocated request rows in the same resident slots."""
        rows = slice(0, batch)
        out = self.buffers
        op = torch.ops.sparse_kv_plan_op.echo_lru if self.path2 else torch.ops.sparse_kv_plan_op.echo_lru_qli
        if self.tiled:
            op = torch.ops.sparse_kv_plan_op.echo_lru_qli_split
        op(
            ordered, self.spl[rows], self.reset[rows], self.htd[rows], self.dth[rows],
            self.lru[rows], self.free_slots[rows], self.avail[rows], self.fifo[rows],
            self.fresh[rows], self.current_slots[:batch * self.width], out["miss_count"][rows],
            out["miss_tokens"][rows], out["miss_slots"][rows], self.workspace, batch, False)
        if self.tiled and not defer_bookkeeping:
            self.finish_bookkeeping(batch)

    def finish_bookkeeping(self, batch):
        rows = slice(0, batch)
        args = (self.lru[rows], self.free_slots[rows], self.avail[rows], self.fifo[rows],
                self.fresh[rows], self.buffers["miss_slots"][rows], self.workspace)
        if self.book_stream is None:
            torch.ops.sparse_kv_plan_op.echo_tiled_bookkeeping(*args)
        else:
            self.book_ready.record(torch.npu.current_stream(self.htd.device))
            with torch.npu.stream(self.book_stream):
                self.book_stream.wait_event(self.book_ready)
                torch.ops.sparse_kv_plan_op.echo_tiled_bookkeeping(*args)
                self.book_done.record(self.book_stream)

    def join_bookkeeping(self):
        """Fence after slot consumers and before reuse or the end of graph capture."""
        if self.book_stream is not None:
            torch.npu.current_stream(self.htd.device).wait_event(self.book_done)
