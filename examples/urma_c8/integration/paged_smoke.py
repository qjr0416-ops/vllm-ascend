"""Exercise the real Echo worker's attention/down hooks with paged MemFabric DDR."""
from types import SimpleNamespace
import argparse

import memfabric_hybrid as mf
import torch
import torch_npu

from integration.vllm_hooks import EchoDecode, install_echo
from echo_plan import TOPK


def run(mode, width, graph, framework):
    device = torch.device("npu", 0)
    torch.npu.set_device(device)
    cfg = mf.offload.OffloadConfig()
    cfg.device_id, cfg.world_size = 0, 1
    cfg.reserve_size = cfg.alloc_size = 1 << 30
    if mf.offload.initialize(cfg):
        raise RuntimeError(mf.get_last_err_msg())
    hosts = []
    try:
        batch, page, blocks = 2, 128, 6
        capacity = 4096 if width <= 2 else 8192
        names = ["model.layers.0.attn", "model.layers.1.attn"]
        m = SimpleNamespace(
            block_size=page, token_size_bytes_k=1024, token_size_bytes_v=128, max_num_reqs=batch,
            max_num_topk_rows=batch*width, max_model_len=384, decode_width=width, topk_buffer_size=capacity,
            num_target_layers=2, mtp_layer_id=-1, offload_layer_names=names, _get_offload_layer_id=names.index,
            vllm_config=SimpleNamespace(model_config=SimpleNamespace(hf_text_config=SimpleNamespace(
                indexer_types=["full", "shared"]))),
            topk_buffers_k=[], topk_buffers_v=[], k_caches_cpu=[], v_caches_cpu=[], dvas_k_bases=[], dvas_v_bases=[],
        )
        for layer in range(2):
            for plane, dim in enumerate((512, 64)):
                host = mf.offload.empty((blocks, page, 1, dim), torch.bfloat16)
                hosts.append(host)
                x = torch.arange(blocks * page)[:, None] + torch.arange(dim)[None, :]
                host.view(-1, dim).copy_(((x + 23 * layer + 43 * plane) % 211).to(host.dtype))
                dva = mf.offload.get_dva(host.data_ptr())
                hot = torch.zeros((batch, capacity, 1, dim), dtype=host.dtype, device=device)
                (m.dvas_k_bases if plane == 0 else m.dvas_v_bases).append(dva)
                (m.topk_buffers_k if plane == 0 else m.topk_buffers_v).append(hot)
                (m.k_caches_cpu if plane == 0 else m.v_caches_cpu).append(host)
        if framework:
            from vllm_ascend.distributed.kv_transfer.sparse_kv_offload import sparse_kv_offload_manager as runtime
            from vllm_ascend.quantization.methods.w4a4.w4a4_mxfp4 import AscendW4A4MXFP4DynamicFusedMoEMethod as MoE
            # Exercise the existing attention/manager dispatch and MoE method wrapper without loading weights.
            manager = object.__new__(runtime.SparseKVOffloadManager)
            manager.__dict__.update(vars(m))
            manager.tp_size, manager.topk = 1, TOPK
            manager.rank_local_host_pool = manager.uses_joint_plan = True
            manager.use_fused_overlap = manager.a5_tp_shared_host_pool = False
            manager.vllm_config.model_config.hf_text_config.model_type = "glm_moe_dsa"
            runtime._SPARSE_KV_OFFLOAD_MANAGER = manager
            install_echo(mode)
            manager._initialize_simt_lru_backend(device)
            worker = manager.echo_decode
            attention = manager.onload_topk_kv
            # FP4 E2M1 code 2 is +1, E8M0 code 127 scales by 1. Each output is 128.
            experts, tokens, hidden = 2, 8, 128
            def byte_tensor(shape, value):
                return torch.full(shape, value, dtype=torch.uint8, device=device)
            layer = SimpleNamespace(
                layer_name="model.layers.0.mlp.experts",
                w2_weight=byte_tensor((experts, hidden, hidden // 2), 0x22).transpose(1, 2),
                w2_weight_scale=byte_tensor((experts, hidden, hidden // 64, 2), 127).transpose(1, 2),
            )
            x = byte_tensor((tokens, hidden // 2), 0x22)
            scale = byte_tensor((tokens, hidden // 64, 2), 127)
            mlp = SimpleNamespace(layer=layer, hidden_states=x, group_list_type=0,
                                  group_list=torch.tensor([4, 8], dtype=torch.int64, device=device))
            result = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
            def down():
                result.copy_(MoE.apply_gmm2(None, mlp, x, scale))
        else:
            worker = EchoDecode(m, device, mode)
            attention = worker.onload
            def down():
                worker.before_down("model.layers.0.mlp.experts")
        pages = torch.tensor([[3, 1, 4], [2, 5, 0]], dtype=torch.int32)
        lens = [width, 1]
        stable = [126, 257]
        row = torch.repeat_interleave(torch.arange(batch), torch.tensor(lens))
        visible = torch.tensor([stable[i] + j + 1 for i in range(batch) for j in range(lens[i])])
        q = torch.full((len(row), TOPK), -1, dtype=torch.int32)
        for i, r in enumerate(row):
            q[i, :7] = torch.tensor([128, 0, 4, visible[i]-1, 125, 4, 500])
        ids = torch.tensor([100, 300], dtype=torch.long, device=device)
        indices, table, owner = q.to(device), pages.to(device), row.int().to(device)
        ends = torch.tensor(lens, device=device).cumsum(0).int()
        boundaries = torch.tensor(stable, dtype=torch.int32)[row].to(device)
        vis = visible.int().to(device)
        slots = torch.empty_like(indices)
        def step():
            for i in range(2):
                attention(names[i], len(row), batch, table, indices, slots, ids,
                              boundaries, vis, owner, skip_topk=bool(i), query_ends=ends)
                if i == 0:
                    down()
                    assert (worker.prefetched == 1) == (mode == "overlap")
        step()
        torch.npu.synchronize()
        replay = step
        if graph:
            capture = torch.npu.NPUGraph()
            with torch.npu.graph(capture):
                step()
            replay = capture.replay
        torch.npu.synchronize()
        for iteration in range(3):
            if iteration == 2:
                ids[1] = 992
            for r in range(batch):
                for token in range(stable[r], stable[r] + lens[r]):
                    phys = int(pages[r, token // page]) * page + token % page
                    for j, host in enumerate(hosts):
                        host.view(-1, host.size(-1))[phys].fill_(31*iteration + j)
            replay()
            torch.npu.synchronize()
            if framework:
                down_output = result.cpu()
                torch.testing.assert_close(down_output, torch.full_like(down_output, hidden), rtol=0, atol=0)
            got = slots.cpu().long()
            for i, r in enumerate(row.tolist()):
                keep = (q[i] >= 0) & (q[i] < visible[i])
                assert (got[i, ~keep] == -1).all()
                assert ((got[i, keep] >= 0) & (got[i, keep] < capacity)).all()
                tokens = q[i, keep].long()
                phys = pages[r, tokens // page].long() * page + tokens % page
                for j, host in enumerate(hosts):
                    buffer = (m.topk_buffers_k if j % 2 == 0 else m.topk_buffers_v)[j//2]
                    actual = buffer[r, got[i, keep].to(device), 0].cpu()
                    expected = host.view(-1, host.size(-1))[phys]
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        print(f"PASS mode={mode} MTP={width-1} graph={graph} framework={framework} split BF16 pages and rewritten hits", flush=True)
    finally:
        torch.npu.synchronize()
        for h in hosts:
            mf.offload.free(h.data_ptr())
        mf.offload.uninitialize()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--framework", action="store_true", help="use the pinned vLLM-Ascend manager and MoE hook")
    p.add_argument("--graph", action="store_true")
    p.add_argument("--width", type=int, choices=range(1, 5), default=4)
    p.add_argument("--mode", choices=("serial", "overlap"), default="overlap")
    a = p.parse_args()
    run(a.mode, a.width, a.graph, a.framework)
