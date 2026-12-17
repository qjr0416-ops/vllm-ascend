import os
import subprocess
from pathlib import Path


def expand(spec):
    for part in spec.split(","):
        ends = part.split("-")
        yield from range(int(ends[0]), int(ends[-1])+1)


def rank_masks():
    devices = os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")
    if len(devices) != 4:
        raise RuntimeError("Expected four leased cards")
    topo = subprocess.check_output(["npu-smi","info","-t","topo"],text=True)
    nodes = {line.split()[0]:line.split()[-1] for line in topo.splitlines()
             if line.strip().startswith("NPU") and line.split()[0][3:].isdigit()}
    allowed = os.sched_getaffinity(0)
    result = []
    for card in devices:
        cores = []
        for cpu in expand(nodes["NPU"+card]):
            if cpu not in allowed:
                continue
            cores.append(cpu)
            siblings = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
            allowed.difference_update(expand(siblings.read_text().strip()))
            if len(cores)==24:
                break
        if len(cores)!=24:
            raise RuntimeError("Insufficient NUMA-local cores")
        result.append(",".join(map(str,cores)))
    return ";".join(result)


if __name__ == "__main__":
    print(rank_masks())
