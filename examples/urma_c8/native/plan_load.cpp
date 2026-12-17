// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"

namespace {
constexpr unsigned RowBytes = 656;
constexpr unsigned UbStride = 672;  // 32-byte aligned
enum Source : unsigned { AllReady, HistoryOnly, TailOnly, DescriptorOnly };

class LoadRows {
public:
    template<bool Refresh = false>
    __aicore__ inline void Run(GM_ADDR ddr, GM_ADDR live, GM_ADDR hot, GM_ADDR counts,
                                GM_ADDR tokens, GM_ADDR slots, GM_ADDR tables,
                                unsigned batch, unsigned k, unsigned cap, unsigned cutoff,
                                unsigned pageSize, unsigned tableStride, unsigned mode,
                                GM_ADDR written = nullptr, GM_ADDR htd = nullptr, GM_ADDR dth = nullptr,
                                unsigned width = 0, unsigned htdCols = 0) {
        AscendC::TPipe pipe;
        pipe.InitBuffer(queue, 2, UbStride);
        auto n = reinterpret_cast<__gm__ int*>(counts);
        auto ids = reinterpret_cast<__gm__ int*>(tokens);
        auto dst = reinterpret_cast<__gm__ int*>(slots);
        auto pages = reinterpret_cast<__gm__ int*>(tables);
        unsigned block = AscendC::GetBlockIdx(), blocks = AscendC::GetBlockNum();
        // Stripe each request across lanes. No host readback of variable miss counts.
        for (unsigned req = block % batch; req < batch; req += blocks) {
            unsigned lanes = (blocks - 1 - req % blocks) / batch + 1;
            unsigned lane = block / batch;
            // vLLM supplies a contiguous verification window per request.
            unsigned start = 0;
            if constexpr (Refresh) start = reinterpret_cast<__gm__ int64_t*>(written)[req * width];
            for (unsigned j = lane; j < static_cast<unsigned>(n[req]); j += lanes) {
                unsigned i = req * k + j;
                unsigned token = ids[i] - 1, slot = dst[i] - 1;
                bool history = token < cutoff;
                if ((mode == HistoryOnly && !history) || (mode == TailOnly && history)) continue;
                // The refresh loop owns these destinations, including new admissions.
                if constexpr (Refresh) {
                    if (token - start < width) continue;
                }
                uint64_t row = history ? static_cast<uint64_t>(req) * cutoff + token
                    : PagedRow(pages, req, tableStride, pageSize, token);
                Copy((history ? ddr : live) + row * RowBytes, hot, static_cast<uint64_t>(req) * cap + slot);
            }
            if constexpr (Refresh) {
                for (unsigned j = lane; j < width; j += lanes) {
                    unsigned token = start + j, id = token + 1;
                    if (id >= htdCols) continue;
                    int slot = reinterpret_cast<__gm__ int16_t*>(htd)[req * htdCols + id];
                    if (slot <= 0 || static_cast<unsigned>(slot) > cap) continue;
                    if (reinterpret_cast<__gm__ int32_t*>(dth)[req * (cap + 1) + slot] != id) continue;
                    uint64_t row = PagedRow(pages, req, tableStride, pageSize, token);
                    Copy(live + row * RowBytes, hot, static_cast<uint64_t>(req) * cap + slot - 1);
                }
            }
        }
        if (pending) Write(hot, lastDst);
    }
private:
    bool pending = false;
    uint64_t lastDst = 0;
    __aicore__ inline uint64_t PagedRow(__gm__ int* pages, unsigned req, unsigned stride,
                                         unsigned pageSize, unsigned token) {
        return static_cast<uint64_t>(pages[req * stride + token / pageSize]) * pageSize + token % pageSize;
    }
    __aicore__ inline void Copy(GM_ADDR address, GM_ADDR hot, uint64_t dest) {
        AscendC::GlobalTensor<uint8_t> src;
        src.SetGlobalBuffer(address);
        auto local = queue.AllocTensor<uint8_t>();
        AscendC::DataCopyPadExtParams<uint8_t> padding{};
        AscendC::DataCopyPad(local, src, params, padding);
        queue.EnQue(local);
        if (pending) Write(hot, lastDst);
        lastDst = dest;
        pending = true;
    }
    __aicore__ inline void Write(GM_ADDR hot, uint64_t row) {
        auto local = queue.DeQue<uint8_t>();
        AscendC::GlobalTensor<uint8_t> target;
        target.SetGlobalBuffer(hot + row * RowBytes);
        AscendC::DataCopyPad(target, local, params);
        queue.FreeTensor(local);
    }
    AscendC::DataCopyExtParams params{1, RowBytes, 0, 0, 0};
    AscendC::TQueBind<AscendC::TPosition::VECIN, AscendC::TPosition::VECOUT, 2> queue;
};
}

extern "C" __global__ __aicore__ void KvPlanLoad(GM_ADDR ddr, GM_ADDR live, GM_ADDR hot,
    GM_ADDR counts, GM_ADDR tokens, GM_ADDR slots, GM_ADDR pages, unsigned batch, unsigned k,
    unsigned cap, unsigned cutoff, unsigned pageSize, unsigned tableStride, unsigned mode) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    LoadRows op;
    op.Run(ddr, live, hot, counts, tokens, slots, pages, batch, k, cap, cutoff, pageSize, tableStride, mode);
}

extern "C" void launch_kv_plan_load(uint8_t* ddr, uint8_t* live, uint8_t* hot, uint8_t* counts,
    uint8_t* tokens, uint8_t* slots, uint8_t* pages, unsigned batch, unsigned k, unsigned cap,
    unsigned cutoff, unsigned pageSize, unsigned tableStride, unsigned mode, unsigned blocks, void* stream) {
    KvPlanLoad<<<blocks, nullptr, stream>>>(ddr, live, hot, counts, tokens, slots, pages,
        batch, k, cap, cutoff, pageSize, tableStride, mode);
}

extern "C" __global__ __aicore__ void KvPlanLoadMtp(GM_ADDR ddr, GM_ADDR live, GM_ADDR hot,
    GM_ADDR counts, GM_ADDR tokens, GM_ADDR slots, GM_ADDR pages, GM_ADDR written, GM_ADDR htd,
    GM_ADDR dth, unsigned batch, unsigned k, unsigned cap, unsigned cutoff, unsigned pageSize,
    unsigned tableStride, unsigned mode, unsigned width, unsigned htdCols) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    LoadRows op;
    op.Run<true>(ddr, live, hot, counts, tokens, slots, pages, batch, k, cap, cutoff,
                 pageSize, tableStride, mode, written, htd, dth, width, htdCols);
}

extern "C" void launch_kv_plan_load_mtp(uint8_t* ddr, uint8_t* live, uint8_t* hot, uint8_t* counts,
    uint8_t* tokens, uint8_t* slots, uint8_t* pages, uint8_t* written, uint8_t* htd, uint8_t* dth,
    unsigned batch, unsigned k, unsigned cap, unsigned cutoff, unsigned pageSize, unsigned tableStride,
    unsigned mode, unsigned width, unsigned htdCols, unsigned blocks, void* stream) {
    KvPlanLoadMtp<<<blocks, nullptr, stream>>>(ddr, live, hot, counts, tokens, slots, pages, written,
        htd, dth, batch, k, cap, cutoff, pageSize, tableStride, mode, width, htdCols);
}

namespace {
// One request owns each resident row. DDR pages retain the scheduler's layout.
struct PagedCopy {
    __gm__ uint8_t* hostK;
    __gm__ uint8_t* hostV;
    __gm__ uint8_t* hotK;
    __gm__ uint8_t* hotV;
    __gm__ int32_t* counts;
    __gm__ int32_t* tokens;
    __gm__ int32_t* slots;
    __gm__ int32_t* pages;
    __gm__ int32_t* stable;
    __gm__ int32_t* lengths;
    GM_ADDR htd;
    __gm__ int32_t* dth;
    unsigned batch, pitch, capacity, pageSize, tableStride, pageColumns, hostBlocks;
    unsigned kBytes, vBytes, tokenColumns, mode;
    bool wideHtd;
};

class LoadPagedRows {
public:
    __aicore__ inline void Run(const PagedCopy& cfg) {
        // GLM split BF16 rows: at most 1024 B per plane.
        pipe.InitBuffer(queue, 2, 1024);
        unsigned prefix = 0;
        const unsigned blocks = AscendC::GetBlockNum();
        const unsigned block = AscendC::GetBlockIdx();
        for (unsigned req = 0; req < cfg.batch; ++req) {
            const unsigned stable = cfg.stable[req];
            const unsigned length = cfg.lengths[req];
            if (cfg.mode != TailOnly) {
                const unsigned count = cfg.counts[req];
                const unsigned first = (block + blocks - prefix) % blocks;
                for (unsigned i = first; i < count; i += blocks) {
                    unsigned token = cfg.tokens[req * cfg.pitch + i] - 1;
                    if (cfg.mode == DescriptorOnly || token < stable)
                        CopyRow(cfg, req, token, cfg.slots[req * cfg.pitch + i] - 1);
                }
                prefix = (prefix + count) % blocks;
            }
            if (cfg.mode == HistoryOnly || cfg.mode == DescriptorOnly) continue;
            const unsigned first = (block + blocks - prefix) % blocks;
            // Refresh every selected resident row in the verification window,
            // including hits. A new admission in this window is copied here once.
            for (unsigned i = first; i < length; i += blocks) {
                const unsigned token = stable + i;
                if (token >= cfg.tokenColumns - 1) continue;
                const unsigned idx = req * cfg.tokenColumns + token + 1;
                const int32_t slot = cfg.wideHtd ? reinterpret_cast<__gm__ int32_t*>(cfg.htd)[idx]
                                                 : reinterpret_cast<__gm__ int16_t*>(cfg.htd)[idx];
                if (slot <= 0 || static_cast<unsigned>(slot) > cfg.capacity) continue;
                // Path2 invalidates evicted HTD entries before publishing new admissions.
                // Its side stream may still be clearing unused DTH entries.
                if (!cfg.wideHtd && cfg.dth[req * (cfg.capacity + 1) + slot] != token + 1) continue;
                CopyRow(cfg, req, token, slot - 1);
            }
            prefix = (prefix + length) % blocks;
        }
        if (pending) Drain();
    }

private:
    __aicore__ inline void CopyRow(const PagedCopy& cfg, unsigned req, unsigned token, unsigned slot) {
        unsigned page = token / cfg.pageSize;
        if (page >= cfg.pageColumns || slot >= cfg.capacity) return;
        unsigned physical = cfg.pages[req * cfg.tableStride + page];
        if (physical >= cfg.hostBlocks) return;
        uint64_t src = static_cast<uint64_t>(physical) * cfg.pageSize + token % cfg.pageSize;
        uint64_t dst = static_cast<uint64_t>(req) * cfg.capacity + slot;
        Copy(cfg.hostK + src * cfg.kBytes, cfg.hotK + dst * cfg.kBytes, cfg.kBytes);
        Copy(cfg.hostV + src * cfg.vBytes, cfg.hotV + dst * cfg.vBytes, cfg.vBytes);
    }

    __aicore__ inline void Copy(GM_ADDR source, GM_ADDR dest, unsigned bytes) {
        AscendC::GlobalTensor<uint8_t> gm;
        gm.SetGlobalBuffer(source);
        auto local = queue.AllocTensor<uint8_t>();
        AscendC::DataCopyExtParams params{1, bytes, 0, 0, 0};
        AscendC::DataCopyPadExtParams<uint8_t> padding{};
        AscendC::DataCopyPad(local, gm, params, padding);
        queue.EnQue(local);
        if (pending) Drain();
        destination = dest;
        pendingBytes = bytes;
        pending = true;
    }

    __aicore__ inline void Drain() {
        auto local = queue.DeQue<uint8_t>();
        AscendC::GlobalTensor<uint8_t> gm;
        gm.SetGlobalBuffer(destination);
        AscendC::DataCopyExtParams params{1, pendingBytes, 0, 0, 0};
        AscendC::DataCopyPad(gm, local, params);
        queue.FreeTensor(local);
    }

    AscendC::TPipe pipe;
    AscendC::TQueBind<AscendC::TPosition::VECIN, AscendC::TPosition::VECOUT, 2> queue;
    GM_ADDR destination = nullptr;
    unsigned pendingBytes = 0;
    bool pending = false;
};
}

extern "C" __global__ __aicore__ void KvPagedPlanLoad(
    GM_ADDR hostK, GM_ADDR hostV, GM_ADDR hotK, GM_ADDR hotV, GM_ADDR counts, GM_ADDR tokens, GM_ADDR slots,
    GM_ADDR pages, GM_ADDR stable, GM_ADDR lengths, GM_ADDR htd, GM_ADDR dth, unsigned batch, unsigned pitch,
    unsigned capacity, unsigned pageSize, unsigned tableStride, unsigned pageColumns, unsigned hostBlocks,
    unsigned kBytes, unsigned vBytes, unsigned tokenColumns, unsigned mode) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    LoadPagedRows loader;
    loader.Run({
        hostK, hostV, hotK, hotV, reinterpret_cast<__gm__ int32_t*>(counts),
        reinterpret_cast<__gm__ int32_t*>(tokens), reinterpret_cast<__gm__ int32_t*>(slots),
        reinterpret_cast<__gm__ int32_t*>(pages), reinterpret_cast<__gm__ int32_t*>(stable),
        reinterpret_cast<__gm__ int32_t*>(lengths), htd,
        reinterpret_cast<__gm__ int32_t*>(dth), batch, pitch, capacity, pageSize, tableStride,
        pageColumns, hostBlocks, kBytes, vBytes, tokenColumns, mode & 0x7fffffffU, bool(mode >> 31),
    });
}

extern "C" void launch_kv_paged_plan_load(
    uint8_t* hostK, uint8_t* hostV, uint8_t* hotK, uint8_t* hotV, uint8_t* counts, uint8_t* tokens, uint8_t* slots,
    uint8_t* pages, uint8_t* stable, uint8_t* lengths, uint8_t* htd, uint8_t* dth, unsigned batch, unsigned pitch,
    unsigned capacity, unsigned pageSize, unsigned tableStride, unsigned pageColumns, unsigned hostBlocks,
    unsigned kBytes, unsigned vBytes, unsigned tokenColumns, unsigned mode, unsigned blocks, void* stream) {
    KvPagedPlanLoad<<<blocks, nullptr, stream>>>(hostK, hostV, hotK, hotV, counts, tokens, slots, pages, stable,
        lengths, htd, dth, batch, pitch, capacity, pageSize, tableStride, pageColumns, hostBlocks,
        kBytes, vBytes, tokenColumns, mode);
}
