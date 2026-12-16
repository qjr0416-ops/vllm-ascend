#!/bin/bash
set -eo pipefail
export KV_PREFETCH_MODE=pipeline KV_PACK=simt
masks=$(python3 experiments/numa_masks.py)
echo "$ASCEND_RT_VISIBLE_DEVICES $masks"
for job in "$@"; do
    export LOCAL_BATCH=${job%-*} KV_RUN_DIR="${RUN_PREFIX:-b}$job"
    test ! -e "$KV_RUN_DIR" || exit 2
    export KV_RANK_CPUS="$masks" KV_DIRECT_SFA=1 KV_MAPPED_DESC=1 KV_PREFETCH_BIND_CPU=1
    if [[ $job == *-base ]]; then
        export KV_DIRECT_SFA=0 KV_MAPPED_DESC=0 KV_PREFETCH_BIND_CPU=0
        export KV_RANK_CPUS="$(seq -s, 0 2 46);$(seq -s, 192 2 238)"
    fi
    npu-run status
    echo "$KV_RUN_DIR"
    bash run-profile.sh > "$KV_RUN_DIR.log" 2>&1
done
