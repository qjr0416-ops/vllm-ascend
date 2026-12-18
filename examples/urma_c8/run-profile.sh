#!/bin/bash
set -eo pipefail
export EXPERIMENT_DIR="$(cd "$(dirname "$0")" && pwd)"
export TEST_DIR="${TEST_DIR:-$HOME/bench}"
d="${URMA_RUNTIME_ROOT:-$HOME/urma-main}"
ordered="${KV_ORDERED_QLI_ROOT:-$HOME/kv-union-test/build/qli-ordered}"
export MEGAMOE_ASCEND_RUNTIME=$d/runtime
if [[ -f "$TEST_DIR/env.sh" ]]; then source "$TEST_DIR/env.sh"; fi
export PYTHONPATH="$EXPERIMENT_DIR/../..:$EXPERIMENT_DIR:$ordered/python:$d/runtime:${PYTHONPATH:-}"
source "$ordered/vendors/gptv2ordered_transformer/bin/set_env.bash"
source "$TEST_DIR/bf-s2/opp/vendors/bfs2_transformer/bin/set_env.bash"
export KV_BF_ORDERED_SO=$TEST_DIR/bf-s2/libdispatch.so KV_BF_S2_SO=$TEST_DIR/bf-s2/libdispatch.so KV_BF_ORDERED_S2=1
export TORCH_EXTENSIONS_DIR=$d/extensions TMPDIR=$d/tmp VLLM_CACHE_ROOT=$d/vllm-cache
mkdir -p "$TORCH_EXTENSIONS_DIR" "$TMPDIR" "$VLLM_CACHE_ROOT"
cd "$EXPERIMENT_DIR"
exec python3 -m torch.distributed.run --standalone --nproc-per-node="${KV_DP_SIZE:-4}" --max-restarts=0 experiments/profile_urma034.py "$@"
