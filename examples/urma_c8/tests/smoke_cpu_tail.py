"""One-device integration regression. Run from the repository root under a lease."""
import argparse
from types import SimpleNamespace as NS

import torch
import torch_npu

from vllm_ascend.attention.sfa_hisparse import AscendHiSparseImpl
from vllm_ascend.hisparse.cache_ops import HiSparseNPUOps
from vllm_ascend.hisparse.host_pool import allocate_mapped_host
from integration.ascend034 import RecentHiSparseImpl, update_request_ids
from integration.ascend034_slots import LayerRows
from integration.cpu_tail_prefetch import CpuTailPrefetch
from integration.direct_slots import RecentPositions
from integration.echo_sparse_kv import EchoGroup
from echo_plan import EchoPlan


def tensor(data):
    return torch.tensor(data, device="npu", dtype=torch.int32)


def run(width, host, *, kv_only):
    """Two request rows, permuted Host and Hot tables and two distinct layer payloads."""
    batch, page, cap = 2, 128, 4096 if width <= 2 else 8192
    plan = EchoPlan(batch, width, 2049, "npu", capacity=cap)
    echo = EchoGroup(plan, ordered_input=True)
    echo.tail_prefetch = CpuTailPrefetch()
    echo.direct = RecentPositions(plan, page)
    echo.request_ids = tensor([0, 0]).long()
    worker = NS(leader_runtimes=[NS(index_group=NS(echo=echo))])
    update_request_ids(worker, ["a", "b"], ("a", "b"))
    layers = []
    workspace = (
        torch.empty(batch*width, 2048, 1, 512, device="npu", dtype=torch.bfloat16),
        torch.empty(batch*width, 2048, 1, 64, device="npu", dtype=torch.bfloat16),
        torch.arange(batch*width*16, device="npu", dtype=torch.int32).view(-1, 16),
        torch.arange(2048, device="npu", dtype=torch.int32).view(1, 1, -1),
        tensor(list(range(1, batch*width + 1))),
    )
    for layer_id in range(2):
        layer = RecentHiSparseImpl.__new__(RecentHiSparseImpl)
        layer.echo = echo
        layer.rows = LayerRows(batch, page, batch * width, "npu")
        pages = cap // page
        hot_table = torch.arange(1, batch * pages + 1, device="npu", dtype=torch.int32).view(batch, pages)
        if layer_id:
            hot_table = hot_table.flip([1])
        layer.previous_hot_pages = torch.full_like(hot_table, -1)
        hot = torch.full((batch * pages + 1, page + 1, 576), -7, device="npu", dtype=torch.bfloat16)[:, :page]
        rt = NS(is_group_leader=layer_id == 0, hot=NS(cache=hot), hot_block_table=hot_table,
                echo_hot_pages=layer.previous_hot_pages, host_cache=host[layer_id],
                cache_ops=HiSparseNPUOps(host._hisparse_registration))
        cache = NS(runtime=rt, source_block_table=tensor([[4, 2, 1, 7], [5, 6, 3, 0]]))
        cache.draft_layer = False
        cache.dummy_batch = True
        native_resident = torch.empty_like(hot)
        cache.write_target = lambda n, s, resident=native_resident: (resident, torch.arange(n, device="npu"), n)
        cache.finish_kv_update = lambda: None
        layer.hisparse_cache = cache
        layer.kv_a_layernorm = NS(weight=torch.ones(512, device="npu", dtype=torch.bfloat16), variance_epsilon=1e-6)
        layer.kv_lora_rank, layer.qk_rope_head_dim, layer.num_kv_heads = 512, 64, 1
        layer.enable_sparse_sfa_c8 = layer.enable_sparse_sfa_turboquant = False
        layer._workspace = lambda dtype: workspace
        layer.scale = 576 ** -0.5

        def read_rows(q, r, h, physical, *, pack_rows, impl=layer):
            k = torch.empty((*physical.shape, 512), device="npu", dtype=torch.bfloat16)
            v = torch.empty((*physical.shape, 64), device="npu", dtype=torch.bfloat16)
            pack_rows(h, physical, k, v, 512)
            assert k[:, 3:].count_nonzero().item() == 0
            assert v[:, 3:].count_nonzero().item() == 0
            packed = torch.cat((k[:, :3], v[:, :3]), -1).cpu()
            if kv_only:
                return packed
            actual = AscendHiSparseImpl._attention_physical(impl, q, r, h, physical, pack_rows=pack_rows)
            q_full = torch.cat((q, r), -1).cpu().float()
            weights = (q_full @ packed.float().transpose(1, 2) * impl.scale).softmax(-1)
            torch.testing.assert_close(actual.cpu().float(), weights @ packed[..., :512].float(),
                                       atol=0.01, rtol=0.025)
            return packed
        layer._attention_physical = read_rows
        layers.append(layer)
    handles = [layer.hisparse_cache for layer in layers]
    for handle in handles:
        handle.index_group_caches = handles
    retained = [{}, {}]
    for step, start in enumerate((255, 256, 257, 386, 387, 388, 389)):
        # Re-admit the same external request ID without moving its row.
        request_ids = ["a", "b"]
        if step == 6:
            request_ids.reverse()
            for handle in handles:
                for table in (handle.source_block_table, handle.runtime.hot_block_table):
                    table.copy_(table.flip([0]))
        update_request_ids(worker, request_ids, ("b",) if step == 4 else ())
        if step == 5:
            # A follower acquired different Hot pages for request 0.
            table = layers[1].hisparse_cache.runtime.hot_block_table
            table[0].copy_(table[0].flip([0]))
        query_lens = [width, max(1, width - 1)]
        ends = tensor([0, query_lens[0], sum(query_lens)])
        owners = tensor([r for r, count in enumerate(query_lens) for _ in range(count)])
        pos = [start + lane for count in query_lens for lane in range(count)]
        rows = len(pos)
        selected = [[1, start - 1, p] for p in pos]
        indices = torch.full((rows, 2048), -1, device="npu", dtype=torch.int32)
        indices[:, :3] = tensor(selected)
        m = NS(num_decodes=2, num_decode_tokens=rows, num_prefills=0, req_id_per_token=owners,
               positions=tensor(pos), query_start_loc=ends, block_size=page)
        for lid, layer in enumerate(layers):
            kv = torch.randn(rows, 576, device="npu", dtype=torch.bfloat16)
            cos = torch.ones(rows, 1, 1, 64, device="npu", dtype=torch.bfloat16)
            rope, latent = layer._exec_kv_local(kv, cos, torch.zeros_like(cos), None, owners, m)
            current = torch.cat((latent, rope), -1).cpu()
            query = torch.randn(rows, 8, 576, device="npu", dtype=torch.bfloat16)
            q, qr = (x.contiguous() for x in query.split((512, 64), -1))
            result = layer._decode_physical(q, qr, indices, m)
            counts = plan.buffers["miss_count"].cpu().tolist()
            for r, count in enumerate(counts):
                misses = plan.buffers["miss_tokens"][r, :count].cpu().tolist()
                expected = [1, start - 1] if step in (0, 3, 6) or (step, r) in ((4, 1), (5, 0)) else []
                assert misses == [t + 1 for t in expected], (step, r, misses)
            row = 0
            for r, count in enumerate(query_lens):
                for i in range(count):
                    retained[lid][request_ids[r], pos[row+i]] = current[row+i]
                for i in range(count):
                    for col, t in enumerate(selected[row+i]):
                        block_id = layer.hisparse_cache.source_block_table[r, t // page].item()
                        baseline = retained[lid].get((request_ids[r], t), host[lid, block_id * page + t % page])
                        assert torch.equal(result[row+i, col], baseline), (width, step, lid, r, i, t)
                    block_id = layer.hisparse_cache.source_block_table[r, pos[row+i] // page].item()
                    host[lid, block_id * page + pos[row+i] % page].copy_(current[row+i])
                row += count
    checked = "selected KV" if kv_only else "selected KV and native SFA"
    print(f"MTP{width-1}: two requests, two layers, {checked} passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--kv-only", action="store_true", help="stop after byte-exact SFA input validation")
    args = parser.parse_args()
    from vllm_ascend.utils import bootstrap_custom_op_env
    bootstrap_custom_op_env()
    torch.npu.set_device(0)
    if not args.kv_only:
        import vllm_ascend.vllm_ascend_C  # register native SFA
    torch.manual_seed(29)
    host = allocate_mapped_host((2, 8*128, 576), torch.bfloat16, memfabric=True)
    try:
        host.copy_(torch.randn_like(host))
        for width in (1, 2, 3, 4):
            run(width, host, kv_only=args.kv_only)
        torch.npu.synchronize()
    finally:
        host._hisparse_registration.close()
