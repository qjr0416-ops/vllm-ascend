# GLM 整网 Decode 的保序 QLI V2 对照

本分支的 `KV_GLM_INDEXER=ordered-v2` 按 checkpoint 分别启用原生 BF16 保序核和 C8 保序 V2，并恢复 SFA 的原生列顺序。`c8` 是同精度原生对照。两组在单卡 200K 减层模型上逐 token 一致。八卡复测前先编译 BF16 核与 dispatcher。[当前结果与八卡命令](../profiles/ordered-qli-200k/native-sfa-order/README.md)

旧提交 `3d81a95` 的 V2 直接用升序槽号执行 SFA，单卡上曾出现分叉。

QLI V2 源码取自 `sparse/ops-transformer@e1f34b63`，安装方式见 [kv-union-test 构建文档](https://gitcode.com/pengshihao/kv-union-test/blob/main/docs/ordered_qli.md)。将 `KV_ORDERED_QLI_ROOT` 指向其 `build/qli-ordered` 目录。Python 包为 `cann_ops_transformer_gptv2ordered`。如果已有 Torch 扩展编译缓存，可用 `TORCH_EXTENSIONS_DIR` 指向对应版本的缓存。

这份 checkpoint 的 `GLM-5.2_best_practice.yaml` 排除了下标 0、1、2、70、74、78 的 indexer 量化，其中 78 是 MTP 层。`quant_model_description.json` 只为 6、10、14、18、22、26、30、34、38、42、46、50、54、58、62、66 层的 indexer 声明 `FP8_DYNAMIC`。接入代码按这些声明配置 Prefill、Decode 的 Q/K 类型和 Echo 的排序方式。C8 层使用 FP8 E4M3、FP32 scale，BF16 层使用单张 indexer K 缓存。需在新目录重新执行真实 Prefill，供原生和保序 Decode 共用。提交 `d647002` 的两组 C8 测试都把全部 22 个 indexer 强制量化，该结果仅用于复现旧实现。

```bash
# MODEL 和 INPUT_IDS 与 profiles/full-200k/run.sh 一致
export KV_SNAPSHOT_DIR=/dev/shm/kv-decode-open-swe-200k-mixed
KV_GLM_INDEXER=c8 RESULT_DIR="$PWD/.local/c8-prefill" bash profiles/full-200k/run.sh prefill
KV_GLM_INDEXER=ordered-v2 RESULT_DIR="$PWD/.local/ordered-decode" bash profiles/full-200k/run.sh decode
KV_GLM_INDEXER=c8 RESULT_DIR="$PWD/.local/c8-decode" bash profiles/full-200k/run.sh decode
```

每条命令均在单独的八卡租约内运行。TND 的请求级 query 前缀和带起始零，K 使用运行时的可见长度和物理页表。图内生成 QLI 元数据，覆盖 MTP 接受长度变化。纯 Decode 的有序 TopK 直接进入 road2。Echo 在屏蔽无效页后按有效项前缀计数将空洞搬到尾部，保留 token 的顺序和出现次数。SFA 使用逆向 gather 恢复原行列的槽位映射。基线的排序和逆置换仍用于原生无序 indexer。

## 同轮采集 MindStudio

保序版本运行 `profiles/full-200k/run.sh decode` 时，将 `KV_WARMUP_TIMELINE_DIR` 设为新的绝对目录。每档首次预热在八个 rank 上采第 12、13 个满批 decode 步，随后三轮稳态计时关闭 profiler。在相同 C8 快照、indexer 和图配置下，另用动态 msprof 采 rank 0 的 AIC、AIV、MTE2 和 MTE3。本机连续对同一 worker 启动动态 msprof 时，后两档首次记录缺少 BIU 指令数据。分核采集每档使用新服务，BS8 采一个步，BS16、32 采三个步。分核采样会暂停 worker，耗时只用于读设备流水。

```bash
KV_GLM_INDEXER=ordered-v2 KV_WARMUP_TIMELINE_DIR="$CAPTURE_BASE/timeline" \
    RESULT_DIR="$RESULT_BASE/ordered" bash profiles/full-200k/run.sh decode
for bs in 8 16 32; do
    steps=3
    if [[ $bs == 8 ]]; then steps=1; fi
    KV_GLM_INDEXER=ordered-v2 CAPTURE_DIR="$CAPTURE_BASE/pipes-$bs" \
        KV_CAPTURE_STYLE=pipes KV_PIPE_STEPS="$steps" bash profiles/full-200k/mindstudio/capture.sh "$bs"
    nice -n 10 python3 profiles/full-200k/mindstudio/export.py \
        "$CAPTURE_BASE/timeline/b$bs" "$RESULT_BASE/mindstudio" timeline --ordered-qli
    nice -n 10 python3 profiles/full-200k/mindstudio/export.py \
        "$CAPTURE_BASE/pipes-$bs/b$bs" "$RESULT_BASE/mindstudio" pipes --ordered-qli
done
```

`--ordered-qli` 要求在设备记录中找到 `QuantLightningIndexerV2Ordered`、`KvPagedPlanLoad`、routed down、EP combine 和 SFA。时间线逐 rank 核对，分核包另查 BIU 记录中的 AIC/CUBE 和 AIV/MTE2、MTE3。
