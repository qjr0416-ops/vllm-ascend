# Source this in the worker/serve environment before launching vLLM or torchrun.
source "${KV_CANN_ENV:-/usr/local/Ascend/cann/set_env.sh}" || return 1
if [[ -z "${KV_VLLM_ASCEND_ENV:-}" ]]; then
    KV_VLLM_ASCEND_ENV=$(python3 - <<'PY'
from importlib.util import find_spec
from pathlib import Path
pkg = find_spec("vllm_ascend")
if pkg is None:
    raise SystemExit("install vllm-ascend, or supply KV_VLLM_ASCEND_ENV")
print(Path(pkg.origin).parent / "_cann_ops_custom/vendors/custom_transformer/bin/set_env.bash")
PY
    ) || return 1
fi
source "$KV_VLLM_ASCEND_ENV" || return 1
# The production paged loader submits through torch_npu on the calling stream.
export TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export TOKENIZERS_PARALLELISM=false
