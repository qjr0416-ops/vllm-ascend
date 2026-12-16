#!/bin/bash
set -eo pipefail
export KV_PREFETCH_MODE=pipeline KV_MAPPED_DESC=1 KV_PREFETCH_BIND_CPU=1 KV_C8_125K=1
masks=$(python3 experiments/numa_masks.py)
export KV_RANK_CPUS="$masks"
echo "$ASCEND_RT_VISIBLE_DEVICES $masks"
for b in "$@"; do
    case "$b" in 1|2|4|8) ;; *) exit 2 ;; esac
    export LOCAL_BATCH=$b KV_RUN_DIR="${RUN_PREFIX:-c8-b}$b"
    test ! -e "$KV_RUN_DIR" || exit 2
    npu-run status
    echo "$KV_RUN_DIR"
    bash run-profile.sh > "$KV_RUN_DIR.log" 2>&1
done
