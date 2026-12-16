"""Compare the split QLI plan and its deferred state against the v3.2 CPU reference."""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import torch
import torch_npu  # noqa: F401

from echo_plan import EchoPlan, TOPK


def check(ref, device, batch, width, capacity):
    columns = 262401
    plan = EchoPlan(batch, width, columns, device, capacity=capacity)
    state = {k: getattr(plan, k).cpu().numpy().copy() for k in ref.ECHO_STATE}
    invalid = np.iinfo(np.int32).max
    state["htd"] = np.where(state["htd"] < 0, invalid, state["htd"]).astype(np.int32)
    rng = np.random.default_rng(42)
    case = dict(rows=batch, positions=width, num_tokens=batch * width, capacity=capacity,
                topk=TOPK, max_token=columns)
    for step in range(10):
        queries = np.stack([np.sort(rng.choice(18000, TOPK, replace=False))
                            for _ in range(batch * width)]).astype(np.int32)
        if step == 0:
            queries[-width:] = 0
        if step == 3:
            queries[:2] = 0
        reset = np.array([step == 0 or step == (7 if i % 2 == 0 else 1)
                          for i in range(batch)], dtype=np.uint8)
        state = ref.reference_echo_mtp(dict(case, topk_indices=queries, reset_mask=reset), state)
        raw = np.where(queries == 0, columns, queries - 1)
        order = np.argsort(raw, axis=1, kind="stable")
        ordered = np.take_along_axis(raw, order, axis=1)
        plan.reset.copy_(torch.from_numpy(reset))
        plan.run_ordered(torch.from_numpy(ordered).to(device), batch)
        plan.join_bookkeeping()
        for name in (*ref.ECHO_STATE, "fresh", "current_slots", "miss_count", "miss_tokens", "miss_slots"):
            tensor = getattr(plan, name, None)
            if tensor is None:
                tensor = plan.buffers[name]
            got = tensor.cpu().numpy()
            want = np.zeros_like(got) if name == "fresh" else state[name]
            if name == "htd":
                hints = got.astype(np.int32)
                reverse = plan.dth.cpu().numpy()
                live = ((hints > 0) & (hints <= capacity)
                        & (np.take_along_axis(reverse, hints.clip(0, capacity), axis=1)
                           == np.arange(columns)[None, :]))
                got = np.where(live, hints, invalid)
                got[:, 0] = 0
            if name == "current_slots":
                want = np.take_along_axis(want, order, axis=1)
            np.testing.assert_array_equal(got, want, err_msg=f"step={step}, buffer={name}")
    print(f"golden.ok B={batch} P={width} C={capacity} steps=10", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="path to refs/road1_v32_compare.py")
    parser.add_argument("--device", default="npu:0")
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("echo_reference", args.reference)
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    for shape in ((2, 4, 8192), (1, 3, 6144), (2, 2, 4096), (1, 1, 2048)):
        check(ref, args.device, *shape)
