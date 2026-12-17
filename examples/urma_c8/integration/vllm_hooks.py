"""Worker-side hooks for the pinned vLLM-Ascend A5 SFA path."""
import logging
import os
import re

import torch

from echo_plan import EchoPlan
from integration.echo_sparse_kv import EchoGroup, PagedPlanLoad
from plan_load import Source

LOG = logging.getLogger(__name__)
LAYER_NUMBER = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")


class EchoDecode:
    def __init__(self, manager, device, mode):
        self.manager = manager
        self.device = device
        self.side = torch.npu.Stream(device=device) if mode == "overlap" else None
        m = manager
        self.load = PagedPlanLoad(
            block_size=m.block_size, host_blocks=m.k_caches_cpu[0].size(0),
            k_bytes=m.token_size_bytes_k, v_bytes=m.token_size_bytes_v,
            blocks=int(os.environ.get("KV_PREFETCH_AIVS", "32")),
        )
        host_blocks = self.load.host_blocks
        for k, v, hot_k, hot_v in zip(m.k_caches_cpu, m.v_caches_cpu, m.topk_buffers_k, m.topk_buffers_v, strict=True):
            for host, resident, size in ((k, hot_k, self.load.k_bytes), (v, hot_v, self.load.v_bytes)):
                if (not host.is_contiguous() or not resident.is_contiguous() or host.shape[:2] != (host_blocks, m.block_size)
                        or host.dtype != torch.bfloat16 or resident.dtype != host.dtype
                        or host.numel() * host.element_size() != host_blocks * m.block_size * size
                        or resident.numel() * resident.element_size() < min(m.max_num_reqs, m.max_num_topk_rows) * m.topk_buffer_size * size):
                    raise ValueError("Echo expects contiguous BF16 paged Host KV and rank-local resident rows")
        config = m.vllm_config.model_config.hf_text_config
        self.owner = {}
        self.successor = {}
        self.model_layers = {}
        groups = {}
        names = m.offload_layer_names
        target_layers = {}
        for layer, name in enumerate(names):
            if layer != m.mtp_layer_id:
                match = LAYER_NUMBER.search(name)
                if match is None:
                    raise ValueError(f"unexpected layer name {name!r}")
                target_layers[int(match[1])] = layer
        if (len(target_layers) != m.num_target_layers
                or set(target_layers) != set(range(m.num_target_layers))
                or len(config.indexer_types) != m.num_target_layers):
            raise ValueError("Echo requires the complete GLM target layer and IndexShare mapping")
        for number, kind in enumerate(config.indexer_types):
            layer = target_layers[number]
            self.model_layers[number] = layer
            if kind.lower() == "full":
                owner = layer
            elif kind.lower() == "shared" and number:
                self.successor[target_layers[number - 1]] = layer
            else:
                raise ValueError(f"unexpected GLM indexer type {kind!r} at layer {number}")
            self.owner[layer] = owner
        if m.mtp_layer_id >= 0:
            self.owner[m.mtp_layer_id] = m.mtp_layer_id
        path2_library = os.environ.get("KV_ECHO_PATH2_SO")
        self.path2_join_layers = set()
        if path2_library:
            self.path2_join_layers.add(target_layers[m.num_target_layers - 1])
            self.path2_join_layers.add(m.mtp_layer_id)
        book_stream = (torch.npu.Stream(device=device)
                       if os.environ.get("KV_ECHO_TILED_BOOKKEEPING") == "side" else None)
        page_lookup = os.environ.get("KV_ECHO_PAGE_LOOKUP", "index")
        if page_lookup not in ("index", "gather"):
            raise ValueError("KV_ECHO_PAGE_LOOKUP must be index or gather")
        self.o_proj_layers = set()
        if os.environ.get("KV_HISTORY_WINDOW") == "o_proj":
            # Compare the same predecessor/successor pairs as the routed MoE down hook.
            for n, kind in zip(range(m.num_target_layers), config.mlp_layer_types, strict=True):
                if kind == "sparse" and target_layers[n] in self.successor:
                    self.o_proj_layers.add(target_layers[n])
        ordered_v2 = os.environ.get("KV_GLM_INDEXER") == "ordered-v2"
        if ordered_v2 and path2_library:
            raise ValueError("GLM ordered integration requires the road2 QLI ABI")
        for layer in set(self.owner.values()):
            groups[layer] = EchoGroup(EchoPlan(
                min(m.max_num_reqs, m.max_num_topk_rows), m.decode_width,
                m.max_model_len + 1, device, capacity=m.topk_buffer_size, path2_library=path2_library,
                bookkeeping_stream=book_stream,
            ), gather_pages=page_lookup == "gather",
                ordered_input=ordered_v2)
        if path2_library:
            # Warm the upstream device tiling cache and fork stream before ACLGraph capture.
            plan = groups[self.owner[target_layers[0]]].plan
            positions = torch.zeros_like(plan.current_slots)
            for batch in range(1, plan.batch + 1):
                plan.run_ordered(positions[:batch * plan.width], batch)
            torch.ops.sparse_kv_plan_op.echo_lru_join()
        self.direct = None
        if os.environ.get("KV_DIRECT_DECODE_SLOTS") == "1":
            from integration.direct_slots import DirectKV, RecentPositions
            if not ordered_v2 or path2_library:
                raise ValueError("Direct decode slots require the ordered road2 integration")
            self.direct = DirectKV(m)
            for group in groups.values():
                group.direct = RecentPositions(group.plan, m.block_size)
        self.groups = groups
        self.book_window = os.environ.get("KV_ECHO_BOOK_WINDOW")
        self.serial_down_load = os.environ.get("KV_HISTORY_WINDOW") == "down_serial"
        if self.book_window not in (None, "load", "projection", "control"):
            raise ValueError("unknown KV_ECHO_BOOK_WINDOW")
        if self.book_window in ("load", "projection") and book_stream is None:
            raise ValueError("select tiled side bookkeeping for load or projection")
        if self.book_window == "control" and (path2_library or os.environ.get("KV_ECHO_TILED_BOOKKEEPING")):
            raise ValueError("early-load control requires the current road2 planner")
        self.owner_load_stream = (self.side if self.side is not None else torch.npu.Stream(device=device)
                                  ) if self.book_window else None
        self.owner_events = {owner: (torch.npu.Event(), torch.npu.Event()) for owner in groups} if self.book_window else {}
        self.pending_book = None
        self.events = {layer: (torch.npu.Event(), torch.npu.Event())
                       for layer in self.successor.values()} if self.side else {}
        self.pending = None
        self.prefetched = None
        LOG.info("Echo %s active with %s plan states and %s target successor edges; "
                 "page lookup=%s, history window=%s, O-projection edges=%s",
                 mode, len(groups), len(self.successor), page_lookup,
                 os.environ.get("KV_HISTORY_WINDOW", "down"), len(self.o_proj_layers))

    def copy(self, layer, group, pages, source):
        m = self.manager
        if self.direct is not None:
            source = Source.DESCRIPTORS
        self.load(group.plan, (m.dvas_k_bases[layer], m.dvas_v_bases[layer]),
                  (m.topk_buffers_k[layer], m.topk_buffers_v[layer]),
                  pages, group.stable, group.lengths, source)

    def onload(self, layer_name, num_tokens, num_reqs, block_table, topk_indices_npu,
               current_slots_npu, req_ids_npu, stable_prefix_lens_npu, visible_seq_lens_npu,
               token_to_req_npu=None, capturing=False, skip_topk=False, query_ends=None):
        layer = self.manager._get_offload_layer_id(layer_name)
        owner = self.owner[layer]
        group = self.groups[owner]
        early = self.book_window is not None and owner == layer
        if owner == layer:
            def ready(batch):
                # The load reads published HTD/DTH and descriptors. It can start
                # while the calling stream restores attention's original slot order.
                start, done = self.owner_events[layer]
                start.record(torch.npu.current_stream(self.device))
                with torch.npu.stream(self.owner_load_stream):
                    self.owner_load_stream.wait_event(start)
                    self.copy(layer, group, block_table, Source.ALL_READY)
                    done.record(self.owner_load_stream)
                if self.book_window == "load":
                    group.plan.finish_bookkeeping(batch)
                elif self.book_window == "projection":
                    if self.pending_book is not None:
                        raise RuntimeError("previous attention left bookkeeping pending")
                    self.pending_book = (layer_name, group.plan, batch)
            group.prepare(topk_indices_npu, req_ids_npu, token_to_req_npu, query_ends,
                          stable_prefix_lens_npu, visible_seq_lens_npu, block_table, self.load, ready if early else None)
        elif self.pending is None or self.pending[0] != layer:
            raise RuntimeError("Echo shared attention arrived without the preceding layer's plan")
        if self.prefetched == layer:
            torch.npu.current_stream(self.device).wait_event(self.events[layer][1])
            self.prefetched = None
            source = Source.DECODE_TAIL
        else:
            source = Source.ALL_READY
        current_slots_npu.copy_(group.slots)
        if early:
            torch.npu.current_stream(self.device).wait_event(self.owner_events[layer][1])
        elif self.direct is None or source != Source.DECODE_TAIL:
            self.copy(layer, group, block_table, source)
        if layer == owner and group.plan.book_stream is not None and (not early or self.book_window == "load"):
            group.plan.join_bookkeeping()
        if layer in self.path2_join_layers:
            torch.ops.sparse_kv_plan_op.echo_lru_join()
        following = self.successor.get(layer)
        self.pending = (following, group, block_table) if following is not None else None

    def before_down(self, prefix):
        number = LAYER_NUMBER.search(prefix or "")
        layer = self.model_layers.get(int(number[1])) if number else None
        self.prefetch_history(layer)

    def prefetch_history(self, layer):
        if self.side is None or self.pending is None or self.prefetched is not None:
            return
        following, group, pages = self.pending
        if self.successor.get(layer) != following:
            return
        start, done = self.events[following]
        current = torch.npu.current_stream(self.device)
        if self.serial_down_load:
            self.copy(following, group, pages, Source.HISTORY)
            done.record(current)
        else:
            start.record(current)
            with torch.npu.stream(self.side):
                self.side.wait_event(start)
                self.copy(following, group, pages, Source.HISTORY)
                done.record(self.side)
        self.prefetched = following


def install_echo(mode):
    from vllm_ascend.distributed.kv_transfer.sparse_kv_offload import sparse_kv_offload_manager as runtime
    from vllm_ascend.quantization.methods.w4a4.w4a4_mxfp4 import AscendW4A4MXFP4DynamicFusedMoEMethod

    manager_type = runtime.SparseKVOffloadManager
    active_mode = getattr(manager_type, "_echo_decode_mode", None)
    if active_mode == mode:
        return
    if active_mode is not None or mode not in ("overlap", "serial"):
        raise ValueError(f"incompatible Echo worker mode {mode!r} (installed {active_mode!r})")
    original_init = manager_type._initialize_simt_lru_backend
    original_down = AscendW4A4MXFP4DynamicFusedMoEMethod.apply_gmm2

    def initialize(manager, device):
        if manager.vllm_config.model_config.hf_text_config.model_type != "glm_moe_dsa":
            return original_init(manager, device)
        if (manager.tp_size != 1 or not manager.rank_local_host_pool or not manager.uses_joint_plan
                or manager.use_fused_overlap or manager.topk != 2048):
            raise ValueError("Echo requires A5 rank-local KV, TP1, TopK2048 and standalone SFA")
        manager.echo_decode = EchoDecode(manager, device, mode)
        manager._onload_topk_kv_impl = manager.echo_decode.onload

    def down(method, mlp_compute_input, hidden_states, act_out_scale):
        manager = runtime._SPARSE_KV_OFFLOAD_MANAGER
        echo = getattr(manager, "echo_decode", None)
        if echo is not None:
            layer = mlp_compute_input.layer
            echo.before_down(getattr(layer, "layer_name", None) or getattr(layer, "prefix", ""))
        return original_down(method, mlp_compute_input, hidden_states, act_out_scale)

    if os.environ.get("KV_ECHO_BOOK_WINDOW") == "projection":
        from vllm_ascend.attention.sfa_kv_offload import AscendSFAKVOffloadImpl
        original_up = AscendSFAKVOffloadImpl._v_up_proj
        original_forward = AscendSFAKVOffloadImpl.forward

        def take_pending(name):
            echo = getattr(runtime._SPARSE_KV_OFFLOAD_MANAGER, "echo_decode", None)
            if echo is None or echo.pending_book is None or echo.pending_book[0] != name:
                return None
            _, plan, batch = echo.pending_book
            echo.pending_book = None
            plan.finish_bookkeeping(batch)
            return plan

        def up(attention, x):
            plan = take_pending(attention._current_layer_name)
            result = original_up(attention, x)
            if plan is not None:
                plan.join_bookkeeping()
            return result

        def forward(attention, layer_name, *args, **kwargs):
            result = original_forward(attention, layer_name, *args, **kwargs)
            # A backend can skip the value up-projection. Close its fork in the
            # same graph, including each draft invocation and padded batches.
            plan = take_pending(layer_name)
            if plan is not None:
                plan.join_bookkeeping()
            return result

        AscendSFAKVOffloadImpl._v_up_proj = up
        AscendSFAKVOffloadImpl.forward = forward

    history_window = os.environ.get("KV_HISTORY_WINDOW", "down")
    if history_window not in ("o_proj", "down", "down_serial"):
        raise ValueError("KV_HISTORY_WINDOW must be down, down_serial or o_proj")
    manager_type._echo_decode_mode = mode
    manager_type._initialize_simt_lru_backend = initialize
    if mode == "overlap" and history_window in ("down", "down_serial"):
        AscendW4A4MXFP4DynamicFusedMoEMethod.apply_gmm2 = down
    elif mode == "overlap":
        from vllm_ascend.attention.sfa_kv_offload import AscendSFAKVOffloadImpl
        original_o_proj = AscendSFAKVOffloadImpl._finalize_o_proj

        def o_proj(attention, attn_output, output, gather_full_o_proj):
            manager = runtime._SPARSE_KV_OFFLOAD_MANAGER
            echo = getattr(manager, "echo_decode", None)
            if echo is not None and echo.pending is not None:
                layer = manager._get_offload_layer_id(attention._offload_layer_name())
                if layer in echo.o_proj_layers:
                    echo.prefetch_history(layer)
            return original_o_proj(attention, attn_output, output, gather_full_o_proj)

        AscendSFAKVOffloadImpl._finalize_o_proj = o_proj
