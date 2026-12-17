#!/bin/bash
set -eo pipefail
export KV_PREFETCH_MODE=pipeline
export KV_RANK_CPUS="$(seq -s, 0 2 46);$(seq -s, 192 2 238)"
for job in "$@"; do
    export LOCAL_BATCH=${job%-*} KV_PACK=${job#*-}
    export KV_RUN_DIR="${RUN_PREFIX:-b}$job"
    test ! -e "$KV_RUN_DIR" || exit 2
    npu-run status
    echo "$KV_RUN_DIR"
    bash run-profile.sh > "$KV_RUN_DIR.log" 2>&1
done
