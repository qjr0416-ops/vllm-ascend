# GLM 近期页与串行 Load 在 vLLM-Ascend 0.34 的接入

分支 `feat/direct-decode-slots-ascend034` 从近期页实现 `f61d451` 及其交接文档 `664d364` 切出。目标为 vLLM `v0.34.0`、vLLM-Ascend `v0.34.0rc1`（`f76408ca`）的 950DT HiSparse 路径。MegaMoE 走框架原生的 MoE 配置。[Ascend 版本](https://github.com/vllm-project/vllm-ascend/tree/v0.34.0rc1) · [原版近期页的数据流](RECENT_PAGE_INTEGRATION.md)

## 0.34 的差异

| 环节 | 此分支使用的 0.34 接口 |
| --- | --- |
| 调度和存储 | Model Runner V2 的 HiSparseConnector 管理 Host 镜像、Resident 和按请求分配的 Hot 页。启用 `reserve_hot_on_admission` 后，调度器在首次 forward 前预算并分配 Hot 页，覆盖本地 prefill 后的首个 decode。|
| QKV | 纯 decode 直接把原生融合 RMSNorm/RoPE 的 BF16 结果写入本层当步缓冲区 T，向原生 Resident 写一份供 connector 归档，同时保留各请求最近 128 个位置。混合批复用 HiSparse 的融合预处理，复制 decode 前缀到 T。|
| IndexShare | 每组首层执行一次有序 TopK 的近期判定和 road2 Echo，组内各层复用逻辑槽。当前步从 T 取，近期命中从本层环形页取。请求换行、重新入场、时间线断开或 Hot 页重分配时重新规划。|
| 历史 Load 与 SFA | 逻辑槽经每层的 HMA 页表转成物理 Hot 行，再用当前流的 `hisparse_gather_compact` 从 Host 搬运。本层 SFA 按原 TopK 列序，从 Hot、近期页、T 打包原生算子使用的 K/V。|

## Load 开发者接口

交接点是 `RecentHiSparseImpl.load_history(runtime, descriptors)`。参数均属于当前层。调用方已在同一流完成本组 Plan 和本层地址翻译，紧接着消费这一层的行。[调用点](ascend034.py) · [地址翻译](ascend034_slots.py)

| 字段 | 含义 |
| --- | --- |
| `descriptors.counts[r]` | 本次请求 r 的历史 miss 数，int32 设备张量。|
| `descriptors.host_rows[r, j]` | 本层 Host pool 的 **0 基物理行号**。|
| `descriptors.hot_rows[r, j]` | 本层 Hot 的 **0 基物理行号**，已通过该层 Hot 页表。|

两个行号张量形状均为 `[本批 decode 请求数, (MTP+1)*2048]`。每行仅 `j < counts[r]` 有效，尾部填 -1。计数来自组首 Echo 的工作区，下次 Plan 会覆盖。对每项从 `runtime.host_cache[src]` 复制到 `runtime.hot.cache[dst // 128, dst % 128]`。每行连续存储 512 个 latent 和 64 个 RoPE BF16，共 1152 字节。相邻物理 Hot 页之间可能有 HMA 间隔，地址计算必须使用张量的页 stride。Host 和 Hot 都是本层的视图。

## 接入与运行

在目标框架的两个源码工作区应用补丁，并按框架的 950DT 构建流程安装。每个进程使用一份 road2 Echo 动态库。有序 QLI 与 BF16 dispatcher 的构建沿用近期页分支。[算子构建说明](RECENT_PAGE_INTEGRATION.md)

```bash
adapter=$PWD
git -C "$VLLM_CORE_SRC" apply "$adapter/integration/patches/vllm034-hot-admission.patch"
git -C "$VLLM_ASCEND_SRC" apply "$adapter/integration/patches/ascend034-recent.patch"
bash vendor/echo/build.sh
export PYTHONPATH="$adapter:$KV_ORDERED_QLI_ROOT/python${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_USE_V2_MODEL_RUNNER=1
source deploy/env.sh
source "$KV_ORDERED_QLI_ROOT/vendors/gptv2ordered_transformer/bin/set_env.bash"
source "$KV_BF_ORDERED_ROOT/opp/vendors/bfordered_transformer/bin/set_env.bash"
export KV_BF_ORDERED_SO="$KV_BF_ORDERED_ROOT/libbf16_ordered_dispatch.so"
```

单实例的最小配置如下。主 KV 使用 BF16，indexer 逐层读取 checkpoint 的 `FP8_DYNAMIC` 声明。Decode 适用 TP1、PCP1、DCP1、PP1，单 rank 最多 32 个请求。MTP0/1 使用 4096 个历史槽，MTP2/3 使用 8192 个历史槽。下例为 MTP0。

```bash
vllm serve "$MODEL" --worker-cls integration.worker034.RecentDecodeWorker \
  --quantization ascend --block-size 128 --kv-cache-dtype bfloat16 \
  --max-num-seqs 2 --enforce-eager \
  --attention-config '{"indexer_kv_dtype":"fp8","hisparse_config":{"eager_host_mirror":true,"device_buffer_size":4096,"reserve_hot_on_admission":true}}' \
  --kv-transfer-config '{"kv_connector":"HiSparseConnector","kv_role":"kv_both","kv_connector_extra_config":{"host_pool_gib":4,"transfer_backend":"memfabric"}}'
```

D 侧的 FP8 indexer 将 0.34 的 metadata builder 和计算算子同时绑定到有序 QLI 包。该包的批次描述为 1024 个 int32。混合批在 prefill 行上恢复原生 SFA 列序。P 侧单独使用框架与 CANN 自带的 QLI 环境。P/D 部署时，P 使用 `integration.worker034.RecentPrefillWorker` 和相同的 indexer dtype，P、D 按原生 HiSparse P/D 配置传输。原生 MegaMoE 部署沿用现有 EP/DP 拓扑和 `enable_fused_mc2` 配置。单卡回归在已分配的设备内执行 `python3 tests/smoke_ascend034.py`，使用逻辑设备 0。[上游 HiSparse 指南](https://github.com/vllm-project/vllm-ascend/blob/v0.34.0rc1/docs/source/user_guide/feature_guide/hisparse.md)

## 已验证的范围

- 950DT 单卡，MTP0、1、2、3。每种宽度使用两条请求、两层不同 KV，分别核对历史 miss、当步行、近期行和原生 SFA 的输出。覆盖跨页、MTP 回退、行交换、同一请求 ID 重新入场、组内后继层 Hot 页重分配。选出的 BF16 KV 逐元素相等，原生 SFA 对照 FP32 参考使用 `atol=0.01, rtol=0.025`。
- 长度 2100 和 2180 的两条 FP8 请求共 5 个 query 行。按 HMA 的跨页 stride 取 K 和 scale，独立进程运行原生 QLI 和有序 QLI。恢复列序后，5 × 2048 个索引逐项相同。
- 11 层 GLM 截取模型，TP1、eager、MTP0，使用标准 `LLM.generate` 入口和 memfabric Host 镜像，两条请求各生成 6 个 token，12 个 token ID 与同配置的原生 HiSparse 逐个相同。逐层检查也确认 decode 选中的 KV 与相应 Resident 行完全一致。两种 HiSparse 路径和普通 SFA 的贪心输出均有差异。完整模型的多卡 MegaMoE EP/DP、跨机 P/D 和图回放需要独立验证。
