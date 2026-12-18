# A5 八卡全模型验证

基于四卡实测提交 `63e37c9`。八卡入口尚待上机验证。目标是检查完整模型对 MTP3 每步产出和 TPOT 的影响。默认仍为四卡，设置 `KV_DP_SIZE=8` 启用单机 DP8、EP8、TP1。

1. 按下方四卡说明编译本分支、安装自定义算子并给 vLLM 0.35.0 打补丁。四卡环境使用 CANN 9.3.0.P253。请检查 `run-profile.sh` 中的外部依赖路径，尤其是 `URMA_RUNTIME_ROOT`、`KV_ORDERED_QLI_ROOT` 和 `bf-s2`。仓库不包含权重、测试数据和上述外部运行环境。
2. 将 `TEST_DIR/model` 指向原始 GLM-5.2 W4A4C8 MXFP4 权重，确认配置为 78 层且含一个 MTP 预测层。不要使用 bench34 的截断权重。检查每卡 24 GiB KV 预算和每进程 32 GiB 主机池能否容纳全模型和输入。八卡可用显存仍需现场确认。
3. 按目标机器规则取得八卡租约并加载 CANN 和自定义算子环境。在 `examples/urma_c8` 中运行以下命令，替换数据路径。NUMA 绑定根据拓扑生成，每个 rank 至少需要 6 个独立物理核。核对日志中每组 CPU 与 NPU 的亲和性。

```bash
export TEST_DIR=/path/to/full-model-bench
export KV_DP_SIZE=8 KV_URMA_HOT_SEND=1 RUN_PREFIX=full78-dp8-b
export OMP_NUM_THREADS=1 HCCL_BUFFSIZE=200 TOKENIZERS_PARALLELISM=false
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_WORKER_MULTIPROC_METHOD=spawn
bash c8-sweep.sh 1 && python3 experiments/compare_c8.py full78-dp8-b1
```

先测 local batch=1，输入 128000 token。查看 8 个 rank 的 timing.json，确认 layers=78、drafts=3、dp=8。60 步计时内每请求每步产出为 CSV 的 tokens / 480，和精确草稿接受率有区别。另采 3 步 profiling，19 组共有 1368 次 tail 观测，ready 为无需等待的次数。重跑请换 RUN_PREFIX。八卡 local batch=8 需用 KV_SUFFIX_FILE 指定 data 下至少 64 行、每行 16 token 的后缀文件。若要验证减层影响，建议在相同八卡配置上另跑 34 层对照。

# A5 URMA C8 四卡实验

基线 4ebf2a7f，使用 Dockerfile.a5 和 requirements.txt 的环境，给 vLLM v0.35.0 应用 integration/patches/vllm035-hot-admission.patch。框架改动已集成。运行 bash vendor/echo/build.sh 和 bash native/build_urma034.sh。

[有序 QLI V2](https://gitcode.com/sparse/ops-transformer/tree/wzj_qli_v2_order) 使用 e1f34b63，按[构建说明](https://gitcode.com/pengshihao/kv-union-test/blob/main/docs/ordered_qli.md)安装。KV_ORDERED_QLI_ROOT 指向安装目录。TEST_DIR 默认 ~/bench，需要 model、bf-s2 的 dispatcher 和 vendor，以及 data 下的 prompt_swe_200k.npy 和 swe_suffixes_32x16.npy。

四卡租约内运行 bash c8-sweep.sh 1 2 4 8，然后运行 python3 experiments/compare_c8.py c8-b1 c8-b2 c8-b4 c8-b8。DP4 EP4 TP1 MTP3。127984 个共享 token 加 16 个独立 token。KV_C8_125K 是旧开关名。默认 78 层，截断保留 2+4n 层。下文仅为旧版历史记录。
# vLLM-Ascend 0.34 两卡 URMA tail 预取

此目录基于 pengshihao/kv-decode 的 feat/direct-decode-slots-ascend034（e418229），集成当前仓库的 Host gather 和有序 URMA 写协议。设备侧 Echo 负责 KV 管理。leader 直接搬运本层历史 miss。三个 tail 由 CPU 聚合 BF16 KV，通过 halMemcpyBatch 先写 staging 再写 ready，图内 scatter 检查 ready 并写入每层 hot cache。

A5 运行环境采用 vLLM 0.34.0、vLLM-Ascend v0.34.0rc1，框架补丁和依赖见 integration/ASCEND034_RECENT_PAGE.md。加载 CANN 环境后执行 bash vendor/echo/build.sh 和 bash native/build_urma034.sh。run-profile.sh 沿用本次 A5 的模型、数据、算子和运行时路径，迁移机器时需要调整。按服务器租约规则提交作业，在本目录执行 npu-run submit 2 --minutes 20 -- bash run-profile.sh。

## 调度与对照

在创建首个 Mailbox 前设置 KV_PREFETCH_MODE，各模式保留相同设备侧路径和整包协议。

| 模式 | 每进程预取线程 | 调度 |
| --- | --- | --- |
| legacy（默认） | Tail 层数 + 3 | 每层轮询，竞争四线程 Gather 池 |
| shared_tail | 6 | 每个 Tail 序号一个线程，跨组扫描、同步发送，共享加锁的 Gather 池 |
| pipeline | 6 | 一个调度线程优先选择已发布的 L1，再选 L2、L3，与三个助手 Gather，两个发送线程分别处理 L1 和 L2/L3 |

流水模式不抢占已开始的任务。每个 Mailbox 最多有一个在途包。只有调度线程调用 Gather 池，注册表和队列仍有短临界区。KV_URMA_SENDERS=1 可合并发送队列。

KV_RANK_CPUS 可指定两个不相交的逻辑 CPU 列表，用分号分隔，每个列表用逗号分隔。在导入 torch 前应用掩码，默认继承系统设置。KV_PREFETCH_BIND_CPU=1 可把共享或流水模式的六个线程固定在掩码前六个 CPU，先确认 rank 掩码和 SMT 关系。

## 测量

18 层、200k、local batch 16、EP2、DP2、MTP3。每次设置新的 KV_RUN_DIR，默认 profiles-模式名。满批预热 5 步，测量 60 步，随后单独采集 3 步 Timeline 和 PipeUtilization。各 rank 分别保存 timing.json 和 ready.json。后者每行记录采样步、Mailbox 序号、组内 Tail、等待 Ready 的 block 数、总 block 数。零等待表示首次查询已就绪，Scatter 本身仍有开销。

运行 python3 experiments/compare_urma034.py profiles-legacy profiles-shared_tail profiles-pipeline。TPOT 取两 rank 同步起跑后的最大耗时乘 32，除以实际新增 token 总数。各 rank 步耗时取 engine.step 返回间隔。Gather 标记从获得池后开始，不含锁等待，发送标记覆盖 HAL 调用。

无卡自测执行 g++ -O2 -std=c++17 -pthread tests/urma_scheduler.cpp -o /tmp/urma_scheduler_test，切换上述模式运行该程序。

## SIMT Pack 对照

KV_PACK=simt 使用 Ascend 950 上的 simt_pack_selected。默认 triton 保留原路径。两种模式沿用相同的逻辑索引稳定排序、分页 Hot Cache、Recent 和 T bank、SFA 工作区与计算接口。重新构建 native/build_urma034.sh 后再启用新模式。LOCAL_BATCH 可选 1、2、4、8、16，默认 16。MTP3 的图尺寸取 local batch 的四倍，TPOT 分子中并发数使用两倍 local batch。

在 A5 按租约执行下列脚本，运行前检查 sweep.sh 的 CPU 掩码。每个目录只能创建一次，重跑时用新的 RUN_PREFIX 或新目录。检查脚本默认按 b 前缀读取，要求同批次的两个模式生成 token 序列一致，核对每个 rank 的 Ready 和内核次数，并检查数据库。

~~~bash
bash sweep.sh 1-triton 1-simt 2-simt 2-triton 4-triton 4-simt 8-simt 8-triton
python3 experiments/compare_pack.py > summary.csv
~~~

已加载 CANN 环境、分配一张卡后执行 PYTHONPATH=. python3 tests/check_simt_pack.py，验证跨页和非连续页、重复及越界索引、全无效行、当前步与历史行逐位一致。

## A5-19 上的 125K FP8 KV 与 MegaMoE

对应脚本 c8-sweep.sh。使用基于 vLLM-Ascend 0.34.0rc1 的 HiSparse 补丁运行环境，保持 18 层、MTP3、TP1、EP2、DP2。Open-SWE 原始 200K 数据截取 124984 个前缀 token，拼接 16 个请求专属后缀，单请求 125000 token，模型上限另留 512 个生成位置。默认 BF16 测试入口保持不变。

- enable_fused_mc2=2 请求 CANN MegaMoE，共享专家单独计算。运行时记录实际调用，复查回放轨道的 MegaMoe。
- 主 KV 使用 FP8 E4M3FN，原生 C8 每行 512 字节 latent、128 字节 BF16 RoPE 和 16 字节 FP32 scales。查询为 BF16，Ascend 950 量化 SFA 在向量核反量化至 BF16 后交给矩阵计算。索引器缓存的 FP8 配置独立。
- DirectC8 维护连续 C8 镜像，历史仅更新 miss，Recent 和当前步也采用同一格式。镜像开销约为每请求每目标层 8192 × 656 字节，另有 Recent 和当前步。_indices 通过前缀和稳定整理索引，保留重复项。
- CPU 发送线程按实际行宽构建包，原生库 ABI 已变，务必重新编译。图内 publish_miss_rows 仅发布有效行的两个索引和各请求计数，Signal 通知、URMA 与 Ready 保留。NUMA 掩码按租约拓扑选择 24 个物理核，两个 rank 不重叠。

加载 CANN 9.2.1 环境后，构建 vendor/echo、native/build_urma034.sh 和 native/build_qsfa034.sh。第三个脚本需要传入同版本上游 csrc 绝对路径。安装在当前项目的 qsfa 子目录。按本机租约要求检查状态后在项目目录执行以下命令。结果目录前缀可用 RUN_PREFIX 调整，脚本拒绝覆盖已有目录。

~~~bash
npu-run submit 2 --minutes 30 -- bash c8-sweep.sh 1 2 4 8
python3 experiments/compare_c8.py c8-b1 c8-b2 c8-b4 c8-b8
~~~

测试先等两 rank 均满批，预热 5 步，计时 60 步，再独立采集 3 步。只有实际运行 MegaMoE、C8 并开启 HiSparse 才会计时。compare_c8.py 验证设备回放事件、数据库和就绪记录。tests/check_c8_sfa.py 在加载同一环境并获得单卡租约后可核对 BF16 参考结果。

