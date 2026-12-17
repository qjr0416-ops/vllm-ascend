"""vLLM worker entry point selected only for the Echo decode service."""
import os

from vllm_ascend.worker.worker import NPUWorker

from integration.ordered_qli import configure_indexer
from integration.vllm_hooks import install_echo


class C8PrefillWorker(NPUWorker):
    def __init__(self, vllm_config, *args, **kwargs):
        configure_indexer(vllm_config)
        super().__init__(vllm_config, *args, **kwargs)


class EchoWorker(NPUWorker):
    def __init__(self, vllm_config, *args, **kwargs):
        spec = vllm_config.speculative_config
        if spec and spec.method == "mtp":
            from vllm.config import CUDAGraphMode
            from vllm_ascend.spec_decode.llm_base_proposer import AscendSpecDecodeBaseProposer
            if not hasattr(AscendSpecDecodeBaseProposer, "_stage_glm_rotary"):
                raise RuntimeError("Apply integration/patches/glm-mtp-aclgraph.patch to the active vllm-ascend tree")
            if (spec.enforce_eager or vllm_config.model_config.enforce_eager
                    or vllm_config.compilation_config.cudagraph_mode != CUDAGraphMode.FULL_DECODE_ONLY):
                raise ValueError("Echo MTP decode requires FULL_DECODE_ONLY for the target and draft")

        mode = os.environ.get("KV_ECHO_MODE", "serial")
        if mode not in ("serial", "overlap"):
            raise ValueError(f"unexpected Echo mode {mode!r}")
        configure_indexer(vllm_config)
        install_echo(mode)
        super().__init__(vllm_config, *args, **kwargs)
