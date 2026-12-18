import os
import subprocess
from pathlib import Path


def expand(spec):
    for part in spec.split(","):
        ends = part.split("-")
        yield from range(int(ends[0]), int(ends[-1])+1)


def rank_masks():
    visible = os.getenv("ASCEND_RT_VISIBLE_DEVICES")
    if visible:
        devices = visible.split(",")
    elif os.getenv("NPU_POOL_LEASE"):
        # Mount-isolated containers expose only leased device nodes.
        devices = sorted((p.name[7:] for p in Path("/dev").glob("davinci[0-9]*")
                          if p.name[7:].isdigit() and p.is_char_device()), key=int)
    else:
        raise RuntimeError("Missing NPU lease or visible devices")
    size = int(os.getenv("KV_DP_SIZE", "4"))
    if size not in (4, 8) or len(devices) != size:
        raise RuntimeError(f"Expected {size} leased cards, found {devices}")
    topo = subprocess.check_output(["npu-smi","info","-t","topo"],text=True)
    nodes = {line.split()[0]:line.split()[-1] for line in topo.splitlines()
             if line.strip().startswith("NPU") and line.split()[0][3:].isdigit()}
    # In a mount namespace npu-smi can renumber the physical nodes to 0..3.
    if not visible and set(nodes) == {f"NPU{i}" for i in range(len(devices))}:
        devices = list(map(str, range(len(devices))))
    allowed = os.sched_getaffinity(0)
    # Allocate in rounds so a third or fourth rank on one NUMA node
    # still gets its own physical cores for the six pipeline threads.
    candidates = [list(expand(nodes["NPU"+card])) for card in devices]
    groups = [[] for _ in devices]
    order = sorted(range(len(devices)), key=lambda i: len(allowed.intersection(candidates[i])))
    for _ in range(24):
        for rank in order:
            cpu = next((c for c in candidates[rank] if c in allowed), None)
            if cpu is None:
                continue
            groups[rank].append(cpu)
            siblings = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
            allowed.difference_update(expand(siblings.read_text().strip()))
    if min(map(len, groups)) < 6:
        raise RuntimeError(f"Need six physical cores per rank, got {list(map(len, groups))}")
    return ";".join(",".join(map(str, cores)) for cores in groups)


if __name__ == "__main__":
    print(rank_masks())
