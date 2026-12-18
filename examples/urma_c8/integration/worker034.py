"""vLLM 0.35 worker entry points for the GLM mixed-indexer P/D pair."""
from vllm_ascend.worker.worker import NPUWorker

from integration.ordered_qli import enable_glm_indexer_c8, install_ordered_qli


evidence = dict(mega=0,c8=0,hisparse=False)


class RecentPrefillWorker(NPUWorker):
    def __init__(self, vllm_config, *args, **kwargs):
        enable_glm_indexer_c8(vllm_config, ascend034=True)
        super().__init__(vllm_config, *args, **kwargs)


class RecentDecodeWorker(NPUWorker):
    def __init__(self, vllm_config, *args, **kwargs):
        import os
        from vllm_ascend.attention import sfa_hisparse

        if not hasattr(sfa_hisparse.AscendHiSparseImpl, "_decode_physical") or not vllm_config.attention_config.hisparse_config:
            raise ValueError("Use the patched 4ebf2a7f tree and enable HiSparse")
        if not getattr(vllm_config.attention_config.hisparse_config, "reserve_hot_on_admission", False):
            raise ValueError("Apply vllm035-hot-admission.patch and set reserve_hot_on_admission=true")
        if os.environ.get("KV_ECHO_TILED_BOOKKEEPING") == "side":
            raise ValueError("The serial worker requires main-stream Echo bookkeeping")
        from integration.ascend034 import RecentHiSparseImpl

        enable_glm_indexer_c8(vllm_config, ascend034=True)
        install_ordered_qli(vllm_config, ascend034=True)
        if os.getenv("KV_C8_125K")=="1":
            from vllm_ascend.ops.fused_moe.moe_comm_method import FusedMC2CommImpl
            assert vllm_config.cache_config.cache_dtype=="fp8"
            assert vllm_config.parallel_config.enable_expert_parallel
            assert vllm_config.parallel_config.data_parallel_size==int(os.getenv("KV_DP_SIZE","4"))
            evidence["hisparse"]=True
            original=FusedMC2CommImpl._apply_cann_mega_moe
            def checked(self,*args,**kwargs):
                result=original(self,*args,**kwargs)
                evidence["mega"]+=1
                return result
            FusedMC2CommImpl._apply_cann_mega_moe=checked
        sfa_hisparse.AscendHiSparseImpl = RecentHiSparseImpl
        super().__init__(vllm_config, *args, **kwargs)
