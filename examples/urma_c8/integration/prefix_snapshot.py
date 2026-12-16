"""Replay real GLM prefill KV on a separately started TP1 decode service."""
import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
import tempfile

import numpy as np
import torch
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorMetadata
from vllm.distributed.kv_transfer.kv_connector.v1.decode_bench_connector import DecodeBenchConnector
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.sparse_kv_offload_manager import (
    OFFLOAD_K_CACHE_CPU_INDEX, OFFLOAD_V_CACHE_CPU_INDEX, get_sparse_kv_offload_manager,
)


def prompt_digest(tokens):
    return hashlib.sha256(np.asarray(tokens, dtype="<i4").tobytes()).hexdigest()


@dataclass
class SnapshotMeta(KVConnectorMetadata):
    requests: dict


class PrefixSnapshotConnector(DecodeBenchConnector):
    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config, role, kv_cache_config)
        cfg = vllm_config.kv_transfer_config
        self.producer = cfg.kv_role == "kv_producer"
        self.tp = vllm_config.parallel_config.tensor_parallel_size
        if vllm_config.cache_config.enable_prefix_caching or (not self.producer and self.tp != 1):
            raise ValueError("Prefix snapshots require disabled prefix caching and TP1 on the consumer")
        if self.tp > 1:
            parallel = vllm_config.parallel_config
            if (vllm_config.model_config.hf_text_config.model_type != "glm_moe_dsa"
                    or parallel.decode_context_parallel_size != 1 or parallel.prefill_context_parallel_size != 1
                    or vllm_config.additional_config.get("enable_dsa_cp", False)):
                raise ValueError("Multi-TP dump requires replicated GLM MLA/indexer pages")
        self.root = Path(cfg.kv_connector_extra_config["snapshot_dir"])
        self.page = vllm_config.cache_config.block_size
        self.model = str(vllm_config.model_config.model)
        self.width = 1 + (vllm_config.speculative_config.num_speculative_tokens if vllm_config.speculative_config else 0)
        self.pending = {}
        self.ready = set()
        self.planes = {}

    def register_kv_caches(self, kv_caches):
        manager = None if self.producer else get_sparse_kv_offload_manager()
        for gid, group in enumerate(self._kv_cache_config.kv_cache_groups):
            if group.kv_cache_spec.block_size != self.page:
                raise ValueError("logical block sizes differ")
            for name in group.layer_names:
                tensors = kv_caches[name]
                planes = tensors if isinstance(tensors, (tuple, list)) else (tensors,)
                if manager is not None and name in manager.offload_layer_names:
                    planes = (planes[OFFLOAD_K_CACHE_CPU_INDEX], planes[OFFLOAD_V_CACHE_CPU_INDEX])
                for index, tensor in enumerate(planes):
                    if not isinstance(tensor, torch.Tensor) or tensor.shape[0] % self._kv_cache_config.num_blocks:
                        raise ValueError(f"invalid paged storage for {name}/{index}")
                    self.planes[f"{name}/{index}"] = (gid, tensor, tensor.shape[0] // self._kv_cache_config.num_blocks)

    def _snapshot_tokens(self, request):
        tokens = request.prompt_token_ids
        handoff = (getattr(request, "kv_transfer_params", None) or {}).get("snapshot_prefill_first", False)
        if self.producer or not handoff:
            return tokens
        if len(tokens) < 2:
            raise ValueError("Prefill handoff requires a prompt and one generated token")
        return tokens[:-1]

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        if self.producer or num_computed_tokens or request.num_tokens != len(request.prompt_token_ids):
            return 0, False
        tokens = self._snapshot_tokens(request)
        digest = prompt_digest(tokens)
        manifest = self.root / digest / "manifest.json"
        if not manifest.is_file():
            raise FileNotFoundError(f"Missing complete prefill snapshot {digest}")
        if len(tokens) < len(request.prompt_token_ids):
            if json.loads(manifest.read_text())["reference_ids"][0] != request.prompt_token_ids[-1]:
                raise ValueError("Handoff token differs from the producing prefill request")
        return len(tokens), True

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        if not self.producer and num_external_tokens:
            self._queue(request, blocks.get_block_ids())

    def _queue(self, request, blocks):
        tokens = self._snapshot_tokens(request)
        if not tokens:
            raise ValueError("Empty prefill snapshot")
        n = (len(tokens) + self.page - 1) // self.page
        if any(len(group) < n for group in blocks):
            raise ValueError("Allocated pages do not cover the prompt")
        self.pending[request.request_id] = (prompt_digest(tokens), len(tokens), [list(g[:n]) for g in blocks],
                                            list(request.output_token_ids)[:2])

    def request_finished_all_groups(self, request, block_ids):
        if self.producer and len(request.output_token_ids) >= 2:
            self._queue(request, block_ids)
            return True, None  # Hold source pages until the worker finishes writing.
        return False, None

    def request_finished(self, request, block_ids):
        return self.request_finished_all_groups(request, (block_ids,))

    def build_connector_meta(self, scheduler_output):
        meta = SnapshotMeta(self.pending)
        self.pending = {}
        return meta

    def start_load_kv(self, forward_context, **kwargs):
        for req_id, (key, length, blocks, output_ids) in self._connector_metadata.requests.items():
            if self.producer:
                self._save(key, length, blocks, output_ids)
            else:
                self._restore(key, length, blocks)
            self.ready.add(req_id)

    def get_finished(self, finished_req_ids):
        ready, self.ready = self.ready, set()
        return (ready, None) if self.producer else (None, ready)

    def _identity(self, key, length):
        identity = dict(version=1, model=self.model, width=self.width, page=self.page, digest=key, tokens=length)
        if os.environ.get("KV_GLM_INDEXER", "bf16") in ("c8", "ordered-v2"):
            identity["indexer_cache"] = "checkpoint-mixed-bf16-fp8-e4m3-fp32-scale"
        return identity

    def _chunks(self, blocks, tensor, scale):
        for offset in range(0, len(blocks), 32):
            ids = np.asarray(blocks[offset:offset + 32], dtype=np.int64)
            if np.any(ids <= 0) or np.any((ids + 1) * scale > tensor.shape[0]):
                raise ValueError("Invalid physical KV block")
            rows = (ids[:, None] * scale + np.arange(scale)).reshape(-1)
            yield torch.from_numpy(rows).to(tensor.device)

    def _save(self, key, length, blocks, output_ids):
        from shutil import rmtree
        if self.tp > 1:
            from vllm.distributed import get_tensor_model_parallel_rank
            if get_tensor_model_parallel_rank() != 0:
                return
        target = self.root / key
        if (target / "manifest.json").is_file():
            manifest = json.loads((target / "manifest.json").read_text())
            if any(manifest.get(k) != v for k, v in self._identity(key, length).items()):
                raise ValueError("Use a separate snapshot directory for the C8 indexer cache")
            if manifest["reference_ids"] != output_ids:
                raise ValueError("Resident output changed for the same saved prompt")
            return
        self.root.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix=".writing-", dir=self.root))
        try:
            torch.npu.synchronize()
            manifest = self._identity(key, length)
            manifest.update(reference_ids=output_ids, planes={})
            with (work / "kv.bin").open("wb") as stream:
                for name, (gid, tensor, scale) in sorted(self.planes.items()):
                    start = stream.tell()
                    digest = hashlib.sha256()
                    remainder = length % self.page
                    if remainder and (tensor.ndim < 2 or tensor.shape[1] * scale != self.page):
                        raise ValueError(f"Cannot identify token rows in partial page for {name}")
                    remaining = len(blocks[gid]) * scale
                    for idx in self._chunks(blocks[gid], tensor, scale):
                        remaining -= idx.numel()
                        data = tensor.view(torch.uint8).index_select(0, idx).cpu().contiguous().numpy()
                        if remainder and remaining == 0:
                            # The producer may already have written draft KV past this prompt.
                            last_page = data[-scale:].reshape(self.page, -1)
                            last_page[remainder:] = 0
                        payload = memoryview(data).cast("B")
                        stream.write(payload)
                        digest.update(payload)
                    manifest["planes"][name] = dict(offset=start, size=stream.tell()-start, dtype=str(tensor.dtype),
                                                     shape=list(tensor.shape[1:]), scale=scale, sha256=digest.hexdigest())
            (work / "manifest.json").write_text(json.dumps(manifest))
            work.rename(target)
        finally:
            if work.is_dir():
                rmtree(work)

    def _restore(self, key, length, blocks):
        path = self.root / key
        manifest = json.loads((path / "manifest.json").read_text())
        if any(manifest.get(k) != v for k, v in self._identity(key, length).items()):
            raise ValueError("Snapshot belongs to another configuration or prompt")
        if manifest["planes"].keys() != self.planes.keys():
            raise ValueError("Snapshot layer/plane names do not match decode storage")
        # Map once per request. Access pages in their original logical order.
        data = np.memmap(path / "kv.bin", mode="c", dtype=np.uint8)
        for name, entry in manifest["planes"].items():
            gid, tensor, scale = self.planes[name]
            byte_view = tensor.view(torch.uint8)
            nbytes = math.prod(byte_view.shape[1:])
            if (entry["dtype"] != str(tensor.dtype) or entry["shape"] != list(tensor.shape[1:])
                    or entry["scale"] != scale or entry["size"] != len(blocks[gid]) * scale * nbytes):
                raise ValueError(f"Incompatible plane geometry for {name}")
            pos = entry["offset"]
            digest = hashlib.sha256()
            for idx in self._chunks(blocks[gid], tensor, scale):
                raw = data[pos:pos + idx.numel() * nbytes]
                digest.update(raw)
                rows = torch.from_numpy(raw).reshape(idx.numel(), *byte_view.shape[1:])
                byte_view.index_copy_(0, idx, rows.to(tensor.device))
                pos += raw.size
            if digest.hexdigest() != entry["sha256"]:
                raise ValueError(f"KV checksum mismatch for {name}")
        torch.npu.synchronize()
