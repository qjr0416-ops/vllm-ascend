"""Device metadata for direct QKV output, MemFabric D2H and ordered Echo."""
import triton
import triton.language as tl


@triton.jit
def writeback_rows(owners, ids, host_slots, k_rows, v_rows, k_cache, v_cache,
                   src, dst, sizes, count, host_k, host_v,
                   kd: tl.constexpr, vd: tl.constexpr, stride: tl.constexpr,
                   ordinary: tl.constexpr, page: tl.constexpr, host_rows: tl.constexpr,
                   requests: tl.constexpr, n: tl.constexpr):
    row = tl.program_id(0)
    owner = tl.load(owners + row)
    slot = tl.load(host_slots + row).to(tl.int64)
    owner_ok = (owner >= 0) & (owner < requests)
    valid = owner_ok & (tl.load(ids + owner, mask=owner_ok, other=0) != 0)
    valid &= (slot >= 0) & (slot < host_rows)
    if valid:
        # Retain accepted predecessors across the next QKV write. Replayed
        # speculative positions overwrite the same entries before consumption.
        recent = owner * stride + ordinary + slot % page
        kc = tl.arange(0, kd)
        vc = tl.arange(0, vd)
        tl.store(k_cache + recent * kd + kc, tl.load(k_rows + row * kd + kc))
        tl.store(v_cache + recent * vd + vc, tl.load(v_rows + row * vd + vc))
    slot = tl.where(valid, slot, 0)
    tl.store(src + row, (k_rows + row * kd).to(tl.int64))
    tl.store(src + n + row, (v_rows + row * vd).to(tl.int64))
    tl.store(dst + row, host_k + slot * (kd * 2))
    tl.store(dst + n + row, host_v + slot * (vd * 2))
    tl.store(sizes + row, tl.where(valid, kd * 2, 0))
    tl.store(sizes + n + row, tl.where(valid, vd * 2, 0))
    if row == 0:
        tl.store(count, 2 * n)


@triton.jit
def advance_recent(ids, ends, stable_by_row, last_ids, low, previous_end, reset,
                   batch: tl.constexpr, rows: tl.constexpr, width: tl.constexpr, page: tl.constexpr,
                   lanes: tl.constexpr):
    i = tl.arange(0, lanes)
    active = i < batch
    start = tl.load(ends + i - 1, mask=active & (i > 0), other=0)
    end = tl.load(ends + i, mask=active, other=0)
    id_now = tl.load(ids + i, mask=active, other=0)
    same = id_now == tl.load(last_ids + i, mask=active, other=0)
    stable = tl.load(stable_by_row + tl.minimum(tl.maximum(start, 0), rows - 1), mask=active, other=0)
    old_low = tl.load(low + i, mask=active, other=0)
    old_end = tl.load(previous_end + i, mask=active, other=0)
    contiguous = same & (stable >= old_low) & (stable <= old_end)
    length = tl.where(id_now != 0, tl.minimum(tl.maximum(end - start, 0), width), 0)
    high = stable + length
    floor = tl.maximum(tl.where(contiguous, old_low, stable), high - page)
    tl.store(low + i, floor, mask=active)
    tl.store(previous_end + i, high, mask=active)
    tl.store(reset + i, ~contiguous, mask=active)
    tl.store(last_ids + i, id_now, mask=active)
