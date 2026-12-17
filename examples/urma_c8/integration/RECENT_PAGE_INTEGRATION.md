# 近期页版 Echo 接入指南：从 QKV 到历史 KV Load

## 0.34.0rc1 / MegaMoE 的串行 Load 交接

当前分支为 `feat/direct-decode-slots-ascend034`，近期页适配提交为 `fce3da0`，MTP draft 适配提交为 `01db039`。框架为 vLLM 0.34.0、vLLM-Ascend 0.34.0rc1，注意力每个 DP rank 使用 TP1、PCP1、DCP1、PP1。专家由同一 EP 组的各卡分担。组首为本 rank 的请求整理一次 TopK 和 Echo Plan，组内各层各自完成地址翻译、串行 Load 和 SFA。[0.34 框架接入点](ASCEND034_RECENT_PAGE.md#034-的差异)

### 0.32 容器与 0.34 框架的版本适配

- **框架版本配套。** 在现有镜像内为目标进程同时切换到 vLLM `v0.34.0` 和 vLLM-Ascend `v0.34.0rc1`。仅切换 Ascend 插件会导致 NPU worker 导入失败，因为镜像自带的 0.32 core 缺少 `vllm.v1.core.kv_cache_config_builder`。[官方 A5 Dockerfile](https://github.com/vllm-project/vllm-ascend/blob/v0.34.0rc1/Dockerfile.a5#L478)
- **复用容器内的运行时。** 950DT 上实测可沿用容器里的 Python 3.12、PyTorch 2.10.0、torch_npu 2.10.0.post7、Triton Ascend 3.6.0.post2、CANN 9.2.1 和 MemFabric 1.3.0。A5 的 CANN MegaMoE 继续使用这个运行时。
- **Ascend 扩展与算子同步切换。** 用 0.34.0rc1 的源码和容器内的工具链为 A5 编译 `vllm_ascend_C`。本次在 0.34 OPP 中构建了 `sparse_flash_attention_vllm` 和 `hisparse_resolve_residency`，将该 OPP 目录放在 `ASCEND_CUSTOM_OPP_PATH` 的最前面。其余经验证的自定义算子沿用镜像的 vendor。
- **按进程核对实际版本。** 本次通过 `PYTHONPATH` 前置两棵 0.34 源码树，保留 CANN 的 Python 路径，让各 rank 继承相同环境。核对 `vllm`、`vllm_ascend` 和 `vllm_ascend_C` 的实际导入路径以及前两个包的版本。采用源码覆盖时，`pip show` 仍会显示镜像里的 0.32 安装记录。

### 历史 Load 接口

接入函数是 `RecentHiSparseImpl.load_history(runtime, descriptors)`。当前步 KV 位于该层的临时区 T，每个请求有一页 128 行的近期 KV。两类命中都已经由组首映射为直接可取的行。调用 Load 时，只有历史 miss 需要从 Host 复制到 Hot。[调用点](ascend034.py) · [描述符和物理行换算](ascend034_slots.py)

| 字段 | Load 需要使用的约定 |
| --- | --- |
| `counts[r]` | 当前 rank 本批第 `r` 个 decode 请求的有效历史 miss 数，设备端 int32。 |
| `host_rows[r,j]` | 当前层 Host pool 的 0 基物理行号，从 `runtime.host_cache[src]` 读取。 |
| `hot_rows[r,j]` | 当前层 Hot 的 0 基物理行号，写入 `runtime.hot.cache[dst // 128, dst % 128]`。 |

行号张量形状是 `[本批 decode 请求数, (MTP+1) × 2048]`。每请求只消费 `0 <= j < counts[r]`，尾部为 -1。每行含 512 个 latent 和 64 个 RoPE BF16，共 1152 字节。Hot 页间按本层张量的页 stride 寻址。计数缓冲由本组下次 Plan 复用。当前实现通过主流的 `hisparse_gather_compact` 完成本层所有历史 miss，然后 SFA 按原 TopK 列序取 KV。

### 多卡正确性验收（MTP0）

2026-12-14 的两卡和四卡实测均通过。两组的每个 rank 都运行了原生 CANN MegaMoE，实测 EP 组大小分别为 2 和 4。

| 拓扑 | 每 rank 路由专家数 | 请求数 | 与原生逐个一致的输出 token ID | 逐层 decode 检查数 | 逐元素一致的 KV 行数 | 串行 Load 的历史 miss 行数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 卡，DP2 + EP2，TP1 | 128 | 6 | 36 / 36 | 330 | 244,090 | 49,475 |
| 4 卡，DP4 + EP4，TP1 | 64 | 12 | 72 / 72 | 660 | 488,620 | 99,028 |

使用 950DT 单机、11 层 GLM 截取权重（3 层 dense、8 层 MoE，每个 MoE 层 256 个路由专家），通过 `LLM.generate` 运行。每个 DP rank 独立做 TP1 注意力，同一 EP 组跨卡调度专家。启用 `enable_expert_parallel=True`、`additional_config={"enable_fused_mc2": 2}` 和 `HCCL_OP_EXPANSION_MODE=CCU_MS`。两组分别用近期页 worker 和原生 HiSparse worker 启动独立进程，均按同一 checkpoint 设置各层 indexer 精度。近期页进程加载有序 QLI 的 OPP，原生进程使用框架自带的 QLI 及其 metadata。

**负载。** 使用 eager、MTP0、BF16 主 KV、128 行/页、4096 个历史槽、`eager_host_mirror=True`、`reserve_hot_on_admission=True` 和 MemFabric Host 镜像。每个 rank `r` 依次运行长度 `L = 19+r, 145+r, 2113+r` 的三条请求，输入行 `i` 从 0 开始，token ID 为 `1000 + (37*i + 73*r + L) % 5000`。三种长度分别覆盖页内、跨页、超过 TopK 2048。采样使用 `temperature=0, ignore_eos=True, max_tokens=6`。首个输出来自 prefill，余下 5 个来自 decode。

**判定。** 两组逐请求比较全部输出 token ID，并在每个 rank 记录 CANN `_apply_cann_mega_moe` 的实际返回及 EP 组大小。近期页组对每个真实 decode 步的 11 层分别检查原生列序的有效掩码及交给 SFA 的 KV。按逻辑 TopK 查 Resident 页表，已回收的页改查同层 Host 镜像。将期望行与从 Hot、近期页和 T 按实际物理行号打包的 576 个 BF16 元素逐一比较，`rtol=atol=0`。DP 空闲 rank 参与集合通信时执行的占位 forward 不计入真实请求步数。

输出按 rank、请求长度依次排列，序列化为无空白的 JSON 二维数组后计算 SHA-256。两卡为 `f97ff120b5c647747ff533f7ca9f980512d56282a10da795a484f2c2c3548acf`，四卡为 `4d62c27e12471bd783467ddac8f804ce77cabd6fdf42aba599880a45416d4903`。本机逐 rank 日志和输出位于本工作树的 `.local/multi034/run-2-063451` 和 `.local/multi034/run-4-063843`。

本次多卡验收范围为截取权重、单机 eager、MTP0、串行历史 Load。每个 rank 每次提交一条请求。

### 多卡正确性验收（MTP1–3）

测试继续使用相同的 11 层 target 截取权重，另加载 checkpoint 的一层 MTP draft。输入与 MTP0 相同，每条请求生成 16 个 token。两组显式设置 `speculative_config={"method": "mtp", "num_speculative_tokens": N, "quantization": "ascend", "enforce_eager": true}`（JSON）。MTP1 的 `device_buffer_size` 为 4096，MTP2/3 为 8192。以 target 每请求实际出现 2、3、4 行验证 query 以及各 rank 的草稿提交计数确认 MTP 生效。

首轮四卡 MTP2/3 在 draft 的后续 proposal forward 中触发 KV 校验差异。模型 runner 可在同一个调度步内多次重建 draft 的 query 与 KV 元数据。近期页的请求代次与区间按 target 调度步发布。现在由框架按其原有 draft 生命周期写入 KV、解析物理行并执行 SFA，draft 使用原生 TopK 列序。target 继续复用 Echo Plan，在本层完成历史 miss 串行 Load。两组均确认每个 rank 实际执行 CANN MegaMoE。[接入改动](ascend034.py)

| 拓扑 | MTP | 与原生逐个一致的输出 token ID | target 逐层 decode 检查数 | 逐元素一致的 KV 行数 | 串行 Load 的历史 miss 行数 | 提出 / 接受的草稿 token 数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DP2 + EP2 | 1 | 96 / 96 | 990 | 1,471,800 | 50,053 | 90 / 0 |
| DP2 + EP2 | 2 | 96 / 96 | 990 | 2,208,690 | 50,077 | 180 / 0 |
| DP2 + EP2 | 3 | 96 / 96 | 990 | 2,946,240 | 50,081 | 270 / 0 |
| DP4 + EP4 | 1 | 192 / 192 | 1,980 | 2,946,240 | 100,231 | 180 / 0 |
| DP4 + EP4 | 2 | 192 / 192 | 1,980 | 4,421,340 | 100,294 | 360 / 0 |
| DP4 + EP4 | 3 | 192 / 192 | 1,980 | 5,897,760 | 100,300 | 540 / 0 |

标准采样的草稿接受数均为 0，实际覆盖 target 多行验证和拒绝后的 KV 回退。输出 SHA-256 沿用 MTP0 的计算方法。MTP1–3 的两卡值均为 `efde3d7d643e4de4dcc53332198e200b9354297a9887654b5f6628256c89d3e3`，四卡值均为 `c7bac6302cef79b1a849a20b7e4e53a5e8dcb205997ab8b4829a89bb85e4f3c9`。本机逐 rank 日志位于 `.local/mtp034/run-2-070035`、`.local/mtp034/run-4-071642` 和四卡原生对照 `.local/mtp034/run-4-064648`。

四卡 MTP3 另用 `rejection_sample_method="synthetic"`、`synthetic_acceptance_rates=[1.0, 0.0, 0.0]`，覆盖同一步接受首个草稿并拒绝后两个的位置。两组均提出 288 个草稿 token，接受位置计数为 `[96, 0, 0]`。192 个输出 token ID 逐个一致，target 的 1,056 次逐层检查覆盖 3,145,472 行 KV，全部逐元素一致。串行 Load 搬运 100,235 行历史 miss。输出 SHA-256 为 `387ab84229606b2fdd0d373a4f9dd08fb10b6e155efb34e5118b1eab44798fa9`，逐 rank 日志位于 `.local/mtp034/run-4-synthetic-074131`。

## 0.28 的框架与 Load 接口

适用分支为 `feat/direct-decode-slots`，实现基线为 `f61d451`。目标环境为非 MegaMoE 的 GLM-5.2、vLLM 0.28、A5、TP1、每个 DP rank 独立管理 Host KV。参考框架为 [vLLM-Ascend 09e6be2](https://github.com/liser0019/vllmascend_sep_fif/tree/09e6be2682a2bd746dff6da9a0ab014b8c954ab1) 和 [MemFabric e750b01](https://github.com/liser0019/memfabric_sep_fif/tree/e750b01388a8832b8d1e6eafc78aa8472590f7a3)。

**给 Load 开发者的接口只有历史 miss。** 框架负责把当前步 KV 写入本层临时输出区 **T**，保留一份到近期页，并照常归档到 DDR。组首把 TopK 分流，Echo 只为普通历史 miss 分配槽位。接你方 Load 的位置是 `EchoDecode.copy`。它已经拿到本层的 Host 地址、HBM 缓冲区、请求页表和这组的 miss 描述符。接好后，Load 可以逐条搬运，无需识别新 token、处理 MTP 回退或补搬当步尾部。

## 1. 框架入口与算子改动

已经接入本仓 main 的团队可以复用混合精度保序 indexer、road2 Echo 和图回放。增量集中在下表第 3–6 项。从参考 vLLM-Ascend 起步则按整表接入。框架内的两个文件可直接对照[近期页补丁](patches/direct-decode-slots.patch)。

| 顺序 | 改哪里 | 要实现的行为 |
| --- | --- | --- |
| 1. 安装 worker | [worker.py](worker.py)、[vllm_hooks.py](vllm_hooks.py) | D 端以 `integration.worker.EchoWorker` 启动，在父类初始化前执行 `configure_indexer` 和 `install_echo`。后者接管 `SparseKVOffloadManager._initialize_simt_lru_backend`，把 `_onload_topk_kv_impl` 接到 `EchoDecode.onload`。沿用 `uses_joint_plan` 选取每请求一行的 resident 布局，规划调用改为 road2 的 `torch.ops.sparse_kv_plan_op.echo_lru_qli`。 |
| 2. 替换纯 Decode 的 TopK 选择 | [ordered_qli.py](ordered_qli.py)、[ordered_rows.py](ordered_rows.py) | 在 `DeviceOperator.indexer_select_post_process` 接入 BF16 跨核 S2 的 `bf_ordered_s2.metadata/ordered` 和 C8 的 `quant_lightning_indexer_v2_ordered_metadata/quant_lightning_indexer_v2_ordered`。P、D 两端根据 checkpoint 的 `quant_model_description.json` 选择精度，只有 `.indexer.quant_type == FP8_DYNAMIC` 的层使用 FP8 E4M3 indexer K 和 FP32 scale。已有快照也需满足同一精度布局。 |
| 3. 分配热缓存及页表 | 框架 `sparse_kv_offload_manager.py` 的分配和预算逻辑、[DirectKV](direct_slots.py) | 每层为 K、V 分别分配普通槽、近期页、T，预算计入底层完整 allocation。用 `DirectKV.resident_views` 接管 `sfa_kv_offload.py::_resident_views`，使 SFA 页表可以寻址三块空间。普通 LRU 的容量仍为原来的 `C`。 |
| 4. 改当前步 KV 的输出和归档 | 框架 `sfa_kv_offload.py::exec_kv`、[direct_slots.py](direct_slots.py)、[decode_kv_out.cpp](../native/decode_kv_out.cpp)、[direct_slots_kernels.py](direct_slots_kernels.py) | 纯 Decode 改走 `DirectKV.produce`。在现有 QKV 投影之后，`torch.ops.kv_decode.kv_out` 用原生 `aclnnRmsNorm` 和 `aclnnInterleaveRope` 把两路结果直接写本层 T，保持 `exec_kv` 的返回顺序 `(k_pe, k_nope)`。随后 `writeback_rows` 写近期页并生成从 T 出发的 D2H 描述符，管理器的 `_submit_kv_writeback` 提交 MemFabric `offload.sparse_copy`。 |
| 5. 整理 TopK 并发布 plan | [EchoGroup.prepare](echo_sparse_kv.py)、[ordered_pack.py](ordered_pack.py)、[echo_plan.py](../echo_plan.py) | 组首更新近期有效区间，把当前步和近期命中直接映射为 SFA 槽，只将普通历史位置送入 `EchoPlan.run_ordered`。启用提前发布时，`on_ready(batch)` 即可发出历史描述符。随后 `restore_slots` 还原 SFA 列序；共享后继复用结果。 |
| 6. 接你方 Load | [vllm_hooks.py](vllm_hooks.py) 的 `EchoDecode.__init__`、`copy`，原适配器见 [PagedPlanLoad](echo_sparse_kv.py) | 用你方适配器替换 `self.load` 并按第 3 节传参。初始化和 pack 仍读取 `block_size/host_blocks/k_bytes/v_bytes`，新适配器须提供这四个属性，或由管理器直接提供这些几何量。近期页模式统一使用 `Source.DESCRIPTORS`。 |

## 2. 从当前步写入到组首发布

每个 IndexShare 组首独立持有一套常驻设备内存的 Echo 状态。按 checkpoint 的 `indexer_types` 找到 `full` 和后继 `shared` 层，草稿层独立规划。照 `EchoPlan` 的构造函数初始化 `htd`（int16）、`dth`、LRU、空闲槽栈、计数、输出及 workspace，按 rank 内最大请求数预分配。组内共享的是位置和槽号；每一层的 KV 字节、T、近期页、DDR 基址和普通热槽均属于本层。

设 `stable` 为本请求第一条当前 query 的逻辑位置，`high = stable + 本步实际 query 行数`。每层按紧凑的实际 query 行号写 T。无论 TopK 是否选中，`writeback_rows` 都按真实 slot mapping 把有效新行写到近期页的 `host_slot % H`，同时归档到本层 Host 物理槽；padding 行的归档长度为 0。组首通过 `advance_recent` 维护请求身份与近期区间。若同一请求的 `stable` 落在上次的 `[low, end]` 内，则保留连续区间，下界取 `max(old_low, high-H)`；换请求或位置不连续时从当前 `stable` 重建区间并置对应 Echo reset。

| 当前 query 可见且页表有效的 TopK 位置 `t` | SFA 读哪里 | 历史 Load 收到什么 |
| --- | --- | --- |
| `stable <= t < high` | 当前层的 T。请求页表内的逻辑槽号为 `C + H + query_start + (t-stable)`，`query_start` 是本请求首行在当前紧凑 query 张量中的偏移。 | 无描述符。即使草稿位在上一步写过，也以本轮该层 QKV 新值为准。 |
| `low <= t < stable` | 当前层该请求的近期页，逻辑槽号 `C + t % H`。 | 无描述符。 |
| `0 <= t < low` | Echo 管理的普通槽 `0..C-1`。 | 只有普通 LRU 未命中时才输出一项。 |

例如在 MTP0 的第 5000 步，组首选中 5000，第 8 层 SFA 读第 8 层刚写好的 T。第 5001 步 T 被新 KV 复用，如果 5000 再次入选，则从第 8 层近期页读取。位置滑出有效近期页后再次入选，才交普通 LRU 处理。MTP3 每请求最多 4 个当前 query，按实际行数和逐行因果可见长度处理；回退后重新计算的位置用本轮 T，不能沿用上轮草稿数据。

保序 indexer 的输出给 Echo 按逻辑 token 递增，其中最低入选分数组使用 bit 30 标记以恢复 SFA 原生列序。`pack_rows` 结合请求 ID、`token_to_req`、`query_ends`、逐行可见长度及有效物理页，去标记、屏蔽无效项、压紧历史项并保存逆映射。`restore_slots` 将普通槽、T、近期槽放回每条 query 的原生列，无效列为 `-1`。这个交给 SFA 的槽数组与交给 Load 的 miss 描述符用途不同。

## 3. 给历史 Load 的接口

`R` 是本 rank 分配的请求容量，`B` 是本次调用的请求行数（含图 padding），只处理前 `B` 行。`P = MTP + 1`，TopK 固定 2048。服务脚本对 MTP0/1 取普通容量 `C=4096`，对 MTP2/3 取 `C=8192`，页长 `H=128`。每层每个 KV 面按以下顺序存放：先为每个请求连续放 `C` 个普通槽和 `H` 个近期槽，再集中放全部请求的 T，T 大小为 `ceil(R*P/H)*H` 行。

| 入参 | 格式与语义 |
| --- | --- |
| `plan.buffers["miss_count"]` | 设备 int32，分配形状 `[R]`。请求行 `r` 的有效项数，允许为 0。 |
| `plan.buffers["miss_tokens"]`、`["miss_slots"]` | 两者均为设备 int32，分配形状 `[R, P*2048]`。只读取 `i < miss_count[r]` 的项。前者为逻辑 token 的一基编号，后者为普通目的槽的一基编号。各自减 1 一次。 |
| `block_table`、Host K/V DVA | 使用本次请求的 **Host 物理页表**及目标层在本 rank 的 `dvas_k_bases[layer]`、`dvas_v_bases[layer]`。按页表实际行距索引；SFA 的 resident 页表单独传给 SFA。 |
| `topk_buffers_k[layer]`、`topk_buffers_v[layer]` | 本层两个 HBM 面的基址。GLM 此配置每行分别为 BF16 的 512、64 个元素，即 1024、128 字节。目的请求行距为 `C+H` 个 KV 行。 |

对每个有效项，双方可以用下面的计算核对首尾地址：

```text
t       = miss_tokens[r, i] - 1
slot0   = miss_slots[r, i] - 1
src_row = block_table[r, t // H] * H + t % H
dst_row = r * (C + H) + slot0
K: host_k_base + src_row * 1024  ->  hot_k_base + dst_row * 1024
V: host_v_base + src_row * 128   ->  hot_v_base + dst_row * 128
```

例如本卡第二条请求 `r=1`、`C=8192`、`H=128`、`miss_slots[1,i]=38`，应写本层物理行 **8357**（`8192+128+37`）。只用 `r*C+37` 会落入前一条请求的近期页，单请求测试发现不了。自有 Load 直接消费上述字段即可。若复用本分支的 `torch.ops.kv_decode.paged_load`，则须沿用其八张量 ABI：`counts, tokens, slots, pages, stable, lengths, htd, dth`。在描述符模式下适配器用同一个有效设备切片 `direct.low[:B]` 填 `stable`、`lengths`，设备侧按描述符搬运，调用方仍须提供有效指针。

跨流交接沿用已有事件：规划流发布描述符后 Load 流才可读取，消费层 SFA 前等待本层完成事件；同层当前步 KV 由该层主流上的 `produce` 写入。描述符、页表、DVA 和 resident 缓冲区须覆盖全部异步消费者的生命周期。共享层预取完成后，本分支跳过旧的 `DECODE_TAIL` 二次 Load。

## 4. 构建、启用与验收

在实际导入的 vLLM-Ascend 源树应用 [direct-decode-slots.patch](patches/direct-decode-slots.patch)。从参考框架起步且使用 MTP 时，还需先接入 [glm-mtp-aclgraph.patch](patches/glm-mtp-aclgraph.patch) 以启用 target 和 draft 的 `FULL_DECODE_ONLY`。已具备相应补丁的工作树可逐项核对上述入口。以下命令在本仓根目录运行，`ASCEND_SRC` 指向框架工作树。

```bash
patch_file="$PWD/integration/patches/direct-decode-slots.patch"
git -C "$ASCEND_SRC" apply --check "$patch_file" && git -C "$ASCEND_SRC" apply "$patch_file"
JOBS=2 bash vendor/echo/build.sh
BF_ORDERED_BUILD="$KV_BF_ORDERED_ROOT" bash native/build_decode_out.sh
```

`KV_BF_ORDERED_ROOT` 指向含 `src` 和 dispatcher 头文件的 BF16 构建目录；最后一条生成 `.local/plan-load/libkv_decode_out.so`，即 QKV 写 T 使用的库。每个 worker 只加载一份 road2 Echo 库。全新环境先构建 BF16 [基础核](../experiments/bf16-ordered-indexer/build.sh)、[dispatcher](../experiments/bf16-ordered-indexer/build_dispatch.sh)、[S2 核](../experiments/bf16-ordered-indexer/s2/build.sh)，再按[有序 QLI 配置](ORDERED_QLI.md)提供 C8 QLI V2 的 OPP 和 Python 包。如需用本仓原配 Load 作对照，另执行 `bash native/build.sh`。

Prefill 设 `KV_GLM_INDEXER=c8`，按 checkpoint 写混合精度快照。Decode 设 `KV_GLM_INDEXER=ordered-v2`、`KV_BF_ORDERED_S2=1`、`KV_DIRECT_DECODE_SLOTS=1`。复现实测还使用 `TASK_QUEUE_ENABLE=1`、`KV_ECHO_BOOK_WINDOW=control`、`KV_ECHO_MODE=overlap`、`KV_HISTORY_WINDOW=down`，以及 rank-local Host 池、`keep_device_kv_cache=false` 和独立 SFA。参数和库路径可直接对照[服务入口](../deploy/pd_server.sh)和[该分支的回放脚本](../profiles/direct-decode-slots/replay.sh)。

| 移植验收 | 通过条件 |
| --- | --- |
| 单步新 token、跨步近期命中、跨越 128 行 | 当前步入选读取本层 T，下一步近期命中读取本层近期页，两者的 token 均未进入 miss 列表。离开近期页后可以按普通历史 miss 从 DDR 恢复。 |
| MTP 回退、ragged query、换请求、padding | 重算行读取本轮 KV，换请求后旧槽失效；无效行没有非零 D2H 写入或有效 miss，SFA 无效列为 `-1`。 |
| 两个本地请求、同组两层、乱序 Host 页 | 对每个有效 miss 按上式核对源和目的；分别核对两层 K、V 的内容。相同槽号应读到各自层的数据。 |
| 端到端交接 | 从同一真实 Prefill 快照运行对照和候选，比较完整输出 token ID；MTP 打开时每个参与 rank 均看到目标图和 merged draft 图回放。已有少卡减层的命令、数据及验证范围见[直接写槽验证](../profiles/direct-decode-slots/REPORT.md)。 |
