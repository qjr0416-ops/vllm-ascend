"""Use the C8 indexer cache with QLI V2 on the pinned A5 GLM decode path."""
import json
import logging
import os
import re
from pathlib import Path


_LAYER = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")


def checkpoint_c8_layers(description):
    """Read indexer activation/cache declarations, independently of projection weights."""
    result = set()
    for name, value in description.items():
        if name.endswith(".indexer.quant_type") and value == "FP8_DYNAMIC":
            match = _LAYER.search(name)
            if match is None:
                raise ValueError(f"Missing layer number in {name}")
            result.add(int(match[1]))
    return result


def enable_glm_indexer_c8(vllm_config, *, ascend034=False):
    from vllm_ascend.ascend_config import AscendConfig

    if vllm_config.model_config.hf_text_config.model_type != "glm_moe_dsa":
        raise ValueError("KV_GLM_INDEXER requires GLM IndexShare")
    desc_path = Path(vllm_config.model_config.model) / "quant_model_description.json"
    layers = checkpoint_c8_layers(json.loads(desc_path.read_text()))
    if not layers:
        raise ValueError(f"Missing GLM FP8_DYNAMIC indexer layer declarations in {desc_path}")

    def use_c8(config, layer_name):
        match = _LAYER.search(layer_name or "")
        return bool(config.enable_sparse_li_c8 and match and int(match[1]) in layers)

    AscendConfig.is_sparse_li_c8_layer = use_c8
    if not ascend034 and vllm_config.kv_transfer_config.is_kv_producer:
        # The installed CANN package lacks StoreKvBlockMetadata. The standard
        # scatter writer uses the same FP8 cache and FP32 scale planes.
        AscendConfig.c8_reshape_optim_enabled = property(lambda config: False)


def install_ordered_qli(vllm_config, *, ascend034=False):
    import torch
    from cann_ops_transformer_gptv2ordered.ops.attention.quant_lightning_indexer_v2_ordered import (
        quant_lightning_indexer_v2_ordered as compute,
        quant_lightning_indexer_v2_ordered_metadata as metadata,
    )
    from vllm_ascend.device.device_op import A5DeviceAdaptor, DeviceOperator

    from integration.ordered_rows import encode_native, native_columns, tag_cutoff, CUTOFF_BIT

    torch.ops.load_library(os.environ["KV_BF_ORDERED_SO"])
    use_bf_s2 = os.environ.get("KV_BF_ORDERED_S2") == "1"
    if use_bf_s2:
        torch.ops.load_library(os.environ["KV_BF_S2_SO"])
    parallel = vllm_config.parallel_config
    if (DeviceOperator is not A5DeviceAdaptor or parallel.tensor_parallel_size != 1
            or parallel.decode_context_parallel_size != 1 or parallel.prefill_context_parallel_size != 1):
        raise ValueError("QLI V2 decode requires A5, TP1 and no context parallelism")
    width = 1 + getattr(vllm_config.speculative_config, "num_speculative_tokens", 0)
    max_seq = vllm_config.model_config.max_model_len
    if max_seq >= CUTOFF_BIT:
        raise ValueError("GLM ordered decode requires positions below the cutoff tag bit")
    if ascend034:
        # The ordered vendor provides the 1024-word V2 metadata ABI. The
        # framework builder and the ordered decode must use its producer.
        DeviceOperator.get_indexer_metadata_op = staticmethod(lambda: metadata)
    original = DeviceOperator.indexer_select_post_process

    def select(q, q_scale, q_shape, weights, caches, key_slot, scale_slot, attn,
               q_ends, k_lengths, c8, *options, topk=2048):
        if ascend034 and (topk != 2048 or len(options) != 2 or options[0]):
            raise ValueError("GLM ordered decode expects BF16 or FP8 Top-2048")
        n = getattr(attn, "echo_decode_rows", 0) if ascend034 else attn.num_decode_tokens
        mixed_or_prefill = n < attn.num_actual_tokens or n == 0
        ordered_fp8 = ascend034 and c8 and q_scale is not None
        if mixed_or_prefill and not ordered_fp8:
            indices = original(q, q_scale, q_shape, weights, caches, key_slot, scale_slot,
                               attn, q_ends, k_lengths, c8, *options, **({"topk": topk} if ascend034 else {}))
            if n:
                return torch.cat((encode_native(indices[:n]), indices[n:]), dim=0)
            return indices
        if not c8 or q_scale is None:
            query = q.view(q_shape) if c8 else q
            if use_bf_s2:
                prefix = torch.cat((q_ends.new_zeros(1), q_ends))
                op = torch.ops.bf_ordered_s2
                state = op.metadata(prefix, k_lengths, query.size(1), width, max_seq)
                return op.ordered(query, caches[key_slot], weights.float(), prefix, k_lengths,
                                  attn.block_table[:k_lengths.numel()], state, width)
            return torch.ops.bf16_ordered_indexer.select_dual(
                query, caches[key_slot], weights, q_ends, k_lengths, attn.block_table[:k_lengths.numel()])
        if q_shape is None:
            raise RuntimeError("QLI V2 requires both FP8 key and FP32 scale cache planes")
        query = q.view(q_shape)
        key = caches[key_slot]
        if query.dtype != torch.float8_e4m3fn or key.dtype != query.dtype:
            raise TypeError("QLI V2 requires E4M3 query and key")
        prepared = getattr(attn, "qli_inputs", None) if ascend034 else None
        layout = dict(layout_q="TND", layout_k="PA_BBND", mask_mode=3, cmp_ratio=1,
                      max_seqlen_q=-1 if ascend034 else width)
        if prepared is not None:
            lengths = dict(cu_seqlens_q=prepared.query_start_loc, seqused_k=prepared.seq_lens)
            state = prepared.metadata
        else:
            lengths = dict(cu_seqlens_q=torch.cat((q_ends.new_zeros(1), q_ends)), seqused_k=k_lengths)
            state = metadata(query.size(1), key.size(2), query.size(2), 2048, 1,
                             batch_size=k_lengths.numel(), max_seqlen_k=max_seq, **lengths, **layout)
        indices, scores = compute(query, key, weights.float().contiguous(), q_scale.view(q_shape[:-1]),
                             caches[scale_slot].squeeze(2), 2048, 1, return_value=1, metadata=state,
                             block_table=attn.block_table[:k_lengths.numel()], **lengths, **layout)
        encoded = tag_cutoff(indices, scores)
        if ascend034 and mixed_or_prefill:
            prefill = native_columns(encoded[n:])
            return torch.cat((encoded[:n], prefill), dim=0) if n else prefill
        return encoded

    DeviceOperator.indexer_select_post_process = staticmethod(select)
    logging.getLogger(__name__).info("GLM ordered decode uses native BF16 and QLI V2 FP8 with native SFA column order")


def configure_indexer(vllm_config):
    mode = os.environ.get("KV_GLM_INDEXER", "bf16")
    if mode not in ("bf16", "c8", "ordered-v2"):
        raise ValueError(f"unexpected KV_GLM_INDEXER {mode!r}")
    if mode != "bf16":
        enable_glm_indexer_c8(vllm_config)
    if mode == "ordered-v2":
        install_ordered_qli(vllm_config)
