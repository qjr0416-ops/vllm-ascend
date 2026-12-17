# GLM-5.2 的 PD 分离接入

Decode 使用 **DP8、TP1、EP8**。每个 DP rank 管自己的请求、页表、Host DDR 和 HBM 热槽。Prefill 通过 `SfaRemoteD2HConnector` 向 Decode 交付分层 KV，Decode 进程由 `--worker-cls integration.worker.EchoWorker` 装入本仓实现。默认 P 端也用 DP8、TP1 和 EP；可用 `PREFILL_TP`、`PREFILL_DP` 配置独立 P 端。完整的 D 实例占用八张卡，P 端需要自己的资源。

接入自有历史 KV Load 时，按[近期页版框架接入指南](RECENT_PAGE_INTEGRATION.md)接线。指南列出要替换的算子、当前步 KV 的写入路径及 Load 的描述符和地址约定。额外 HBM 和已有实测数据见[直接写槽验证](../profiles/direct-decode-slots/REPORT.md)。

## 框架接口与数据流

| 位置 | 在一次 decode 中的工作 |
| --- | --- |
| P 端及 D 端的 connector | 按现有框架协议建立请求、分配物理页并交付历史 KV。D 端沿用框架的 `exec_kv`、当前步 KV 写回、indexer 和 SFA。 |
| D 端注册 KV | 以每层 K、V 的 MemFabric DVA、块长和 resident 布局初始化加载器。GLM 此路径的两路 BF16 行分别为 1024 B 和 128 B。D 端 `keep_device_kv_cache=false`。 |
| IndexShare 组首 | 自有 Echo 先按请求整理可变宽度的 query 行和因果可见 TopK，再生成 miss、槽位及 SFA 需要的原顺序索引。每组一份常驻 GM 的 Echo 状态，每层有独立热 KV。请求换行或换 ID 在组首先重置对应元数据。组首同步加载。MTP 预测层独立算 plan。 |
| 路由专家 down | 当前层的 `apply_gmm2` 发射前，在当前流记录事件。侧流等到事件后，用本仓 `KvPagedPlanLoad` 按页表直接从 DDR 读取下一共享层的历史 miss；AIV 使用 MTE 经 UB 写入该层 HBM 热槽。实际未经过该 down 回调的边在消费层同步加载。 |
| 下一层 SFA 前 | 主流等待本层历史搬运完成，依据稳定前缀和实际 query 长度刷新当前验证窗口中的驻留 KV，覆盖已命中的重写 token。SFA 使用本层独立的 resident K、V 和热槽索引。 |

78 个目标层有 21 个组首和 57 个共享后继。第 3 层是 dense FFN，其到第 4 层的边使用同步加载。MTP0、1 使用每请求 4096 个热槽，MTP2、3 用 8192 个。框架的 `uses_joint_plan` 标志在这里选择每请求一行 resident 存储和对应的 SFA 元数据形状。实际执行的计划与搬运分别为 `echo_lru_qli` 和 `KvPagedPlanLoad`。检查 A5 trace 时可用这两个名字定位。

## 依赖与目录

- 我方改动集中在本仓的 `integration/`、`native/plan_load.cpp` 和 `echo_plan.py`。同事的框架提供 A5 SFA、Host 池、当前步 KV 写回与 P/D 通道。参考版本为 [vLLM-Ascend 09e6be2](https://github.com/liser0019/vllmascend_sep_fif/tree/09e6be2682a2bd746dff6da9a0ab014b8c954ab1) 和 [MemFabric e750b01](https://github.com/liser0019/memfabric_sep_fif/tree/e750b01388a8832b8d1e6eafc78aa8472590f7a3)。
- 服务端应使用彼此匹配的 vLLM、该 Ascend 分支的 Python 包及已编译扩展、MemFabric runtime 和本机 rootinfo。参考仓 `Dockerfile.a5` 指定的上游 vLLM 标签是 `v0.28.0`。本机已有四层实验镜像的 vLLM 是 `0.32.0+empty`，导入该分支的完整 NPU worker 会在 `vllm.v1.outputs.RoutedExpertsLists` 处失败。本机另取官方 v0.28.0 源码（2cf0a6915），已通过完整 EchoWorker 导入，并用该版本运行下述框架组件测试。
- `deploy/env.sh` 默认启用 Torch 任务队列。分页加载器通过 `OpCommand::RunOpApi` 在调用流入队。服务沿用框架异步调度设置。可用 `KV_PREFETCH_AIVS` 设置加载器的 AIV block 数，默认 32；两组对比固定相同值。

在已经配置好参考框架和 MemFabric 的目标环境，于仓库根目录执行：

```bash
source deploy/env.sh
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python3 -c 'from integration.worker import EchoWorker; print(EchoWorker)'
JOBS=2 bash vendor/echo/build.sh
bash native/build.sh
# 单卡分配内，使用框架的管理器和 MoE 方法入口
python3 -m integration.paged_smoke --framework --width 4 --graph
```

## GLM-5.2 MTP3 图回放

在 **D 端实际导入的** vLLM-Ascend 工作树应用补丁。若通过 wheel 安装，请从打过补丁的工作树重新安装。补丁基线是上面的 `09e6be2`。串行与预取服务使用同一份补丁。

```bash
patch_file="$PWD/integration/patches/glm-mtp-aclgraph.patch"
git -C "$ASCEND_SRC" apply --check "$patch_file" && git -C "$ASCEND_SRC" apply "$patch_file"
```

D 端启用 `FULL_DECODE_ONLY`，同一张 draft 图包含 MTP3 的三次 forward。每轮的旋转位置编码、位置索引保存在各自固定地址，后两轮按每请求一个 query 捕获。首步和非均匀 decode 仍按真实 query 边界和物理页表取数，根据 rank 的请求数选择图。服务对缺少相应图的真实 decode 报错。启动后检查主模型的 `Replaying aclgraph` 和草稿的 `Replaying merged draft ACLGraph`。逐轮提案及减层实测见 [MTP3 回放验证](../profiles/mtp-draft-graph/REPORT.md)。

## 启动真实 P、D 和代理

在各自分配内设置 `MODEL`、可达的 `VLLM_HOST_IP` 和该节点的 MemFabric 网络配置。P、D 采用同一 checkpoint、MTP 档和块长。本机统一由 npu-run 为服务父进程及其子进程分配设备。以下 P、D 命令分别在两端的服务环境执行，proxy 使用参考 Ascend 源码里的 layerwise 版本。

```bash
# P 节点
MTP=3 PORT=18100 bash deploy/pd_server.sh prefill

# D 节点。先启动 serial，验完一轮后在同一分配中改为 overlap 并重启 D
MTP=3 LOCAL_BS=2 HOST_GIB=16 KV_ECHO_MODE=serial bash deploy/pd_server.sh decode
# 第二轮 D
MTP=3 LOCAL_BS=2 HOST_GIB=16 KV_ECHO_MODE=overlap bash deploy/pd_server.sh decode

# proxy 节点。PROXY_IP 必须可供 D 回调 /v1/metaserver
python3 "$ASCEND_SRC/examples/disaggregated_prefill_v1/load_balance_proxy_layerwise_server_example.py" \
  --host "$PROXY_IP" --port 8000 --prefiller-hosts "$P_IP" --prefiller-ports 18100 \
  --decoder-hosts "$D_IP" --decoder-ports 18200
```

D 端 HTTP 默认为 18200，TP1 下 connector 控制端口为 `KV_PORT + DP rank`，默认 18300–18307。P、D 分别暴露自己的服务地址。D 端默认启用 V1 runner 与 `FULL_DECODE_ONLY`，GLM-5.2 的主模型和 MTP 草稿均按请求数选择 FULL 图。参考分支要求 Host 池实际能容纳所有 resident 请求的历史 KV。默认 `HOST_GIB=16` 按每个 DP rank 配置，示例为 40K；256 Ki token、rank 内 B=2、79 层、1152 B/行，主 KV 净载荷约 **44.44 GiB/rank**，另计页对齐、临时内存及框架预算。P 端另需能容纳预填充的权重和 KV。

## 同机先 prefill 后 decode

两次启动使用同一模型目录、MTP3 和快照目录。指定 `KV_SNAPSHOT_DIR` 时服务使用本仓的真实 KV 快照 connector。P 端生成两个 token 后按层保存 K、V、indexer 等数据面和 SHA-256。D 端按当次实际页表恢复并校验各数据面。八卡先运行 P，P 退出后再启动 D。同一节点上以 256 Ki token 和全局 B15 为例，每 rank 最多两条请求。

```bash
export MTP=3 LOCAL_BS=2 MAX_LEN=263300 HOST_GIB=56
export KV_SNAPSHOT_DIR="/data/p00977886/Open-SWE-Traces/glm52-256k-mtp3-kv"
# 在 P 端分配内启动服务
PREFILL_TP=8 PREFILL_DP=1 LOCAL_BS=1 MAX_BATCHED_TOKENS=8192 bash deploy/pd_server.sh prefill
# 独立客户端，可限制同时 prefill 的请求数
python3 deploy/snapshot_bench.py prefill "$IDS" "$KV_SNAPSHOT_DIR" prefill16.json --url http://127.0.0.1:18100 --batch 16 --dp-size 1 --concurrency 1
# P 退出后，在 D 端分配内运行
bash deploy/pd_server.sh decode
python3 deploy/snapshot_bench.py decode "$IDS" "$KV_SNAPSHOT_DIR" decode15.json --url http://127.0.0.1:18200 --batch 15 --output-tokens 1024
```

快照客户端将 P 实际生成的第一个 token 随原始提示词传给 D，并在请求中设置 `kv_transfer_params.snapshot_prefill_first=true`。D 只恢复原提示词的 KV，从交接的 token 计算第二个 token。结果文件保存完整输出 ID，并用 P 留下的第二个 ID 校验。历史提示词重算实验可用 `--recompute-first` 复现。非整页输入按实际长度恢复，最后一页超出提示词的存储在保存时清零。

客户端从各请求均收到至少 16 个 token 后开始计时，到最早结束的请求停止。输出包含每条请求的 token ID、到达时间、公共窗口 TPS 和平均 TPOT。每次使用新的结果文件。

## 验收

```bash
# 在两次 D 启动后分别通过同一个代理发请求
python3 deploy/compare_outputs.py "$IDS" serial.json --host "$PROXY_IP" --concurrency 16 --tokens 32
python3 deploy/compare_outputs.py "$IDS" overlap.json --host "$PROXY_IP" --concurrency 16 --tokens 32 --reference serial.json
```

这里使用已校验的 Open-SWE100 各条前 40K token，`--concurrency 16` 表示全局在途请求数。代理与 DP 调度决定各 rank 的实际 batch。先比较全部输出 ID、实际 MTP 接受数，再记录相同请求下的 TPOT、输出 token/s 和各 rank 内存。取各 rank 的 trace 对照 `KvPagedPlanLoad`、路由专家 down、共享专家和 EP collectives；分别统计同步回退、历史搬运与 down 实际重叠的次数和时长。验收 256K 时另用真实 256K 输入，当前 40K 输出对照工具固定截取 40K。

单卡组件测试使用两条请求、两层不同的数据、乱序物理页和真实 MemFabric DDR。MTP0–3 均通过串行 eager 和侧流 NPUGraph 回放，每次重写验证窗口并逐字节核对选中 K、V，另覆盖重复索引、越界索引、不等长 query、请求 ID 替换。`--framework` 通过参考框架的管理器和专家 down 方法进入，执行双专家 FP4 grouped matmul，并逐元素核对 down 输出。整网生成、P→D 实际传输和 EP8 通信争用需在真实 PD 部署验证。
