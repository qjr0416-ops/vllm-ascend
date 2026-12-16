#!/bin/bash
set -eo pipefail
export EXPERIMENT_DIR="$(cd "$(dirname "$0")" && pwd)"
export TEST_DIR="${TEST_DIR:-$(echo /home/q00977746/*/test-200k-bs16)}"
d="${URMA_RUNTIME_ROOT:-/data/q00977746/direct034}"
export MEGAMOE_ASCEND_RUNTIME=$d/runtime
source "$TEST_DIR/env.sh"
export PYTHONPATH="$EXPERIMENT_DIR:$d/ordered/python:$d/runtime:$PYTHONPATH"
source "$d/ordered/vendors/gptv2ordered_transformer/bin/set_env.bash"
export KV_BF_ORDERED_SO=$TEST_DIR/bf-s2/libdispatch.so KV_BF_S2_SO=$TEST_DIR/bf-s2/libdispatch.so KV_BF_ORDERED_S2=1
export TORCH_EXTENSIONS_DIR=$d/extensions TMPDIR=$d/tmp VLLM_CACHE_ROOT=$d/vllm-cache
mkdir -p "$TORCH_EXTENSIONS_DIR" "$TMPDIR" "$VLLM_CACHE_ROOT"
cd "$EXPERIMENT_DIR"
export ASCEND_CUSTOM_OPP_PATH="$d/resolver034:$ASCEND_CUSTOM_OPP_PATH"
if [[ "$KV_C8_125K" == 1 ]]; then
    source "$EXPERIMENT_DIR/qsfa/vendors/qsfa034_transformer/bin/set_env.bash"
fi
exec python3 -m torch.distributed.run --standalone --nproc-per-node=2 --max-restarts=0 experiments/profile_urma034.py
