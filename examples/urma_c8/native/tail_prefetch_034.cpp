// CPU gather pool adapted from jingruqiu/npu_cpu_load, ordered-first-pack/adapted.cpp.
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <functional>
#ifndef _WIN32
#include <pthread.h>
#include <sched.h>
#endif
#include <thread>
#include <vector>
#include <mutex>
constexpr int kGatherThreads = 4;

static inline void pin_current_thread(int core_id) {
    #ifndef _WIN32
    if (core_id < 0) return;
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(core_id, &mask);
    if (pthread_setaffinity_np(pthread_self(), sizeof(mask), &mask)) std::abort();
    #endif
}

// Lightweight persistent 4-thread pool (3 workers + caller thread) for low-latency parallel CPU Gather.
class GatherPool4 {
    struct alignas(128) Mailbox {
        std::atomic<uint64_t> issued{0};
        std::atomic<uint64_t> completed{0};
        const std::function<void(int)>* task=nullptr;
    };
    Mailbox mail[kGatherThreads-1];
    std::thread workers[kGatherThreads-1];
    uint64_t sequence=0;

    void serve(int i) {
        auto& m=mail[i];
        uint64_t seen=0;
        for (;;) {
            auto n=m.issued.load(std::memory_order_acquire);
            if(n==seen) {
                std::this_thread::yield();
                continue;
            }
            if(!m.task) return;
            (*m.task)(i+1);
            seen=n;
            m.completed.store(n,std::memory_order_release);
        }
    }
public:
    GatherPool4(const std::vector<int>& cores) {
        for(int i=0;i<kGatherThreads-1;++i) workers[i]=std::thread([this,i,core=cores[i+1]]{pin_current_thread(core); serve(i);});
    }
    ~GatherPool4() {
        ++sequence;
        for(auto& m:mail) {
            m.task=nullptr;
            m.issued.store(sequence,std::memory_order_release);
        }
        for(auto& t:workers)t.join();
    }
    void run(const std::function<void(int)>& fn,int active=kGatherThreads) {
        const auto n=++sequence;
        for(int i=0;i<active-1;++i) {
            mail[i].task=&fn;
            mail[i].issued.store(n,std::memory_order_release);
        }
        fn(0);
        for(int i=0;i<active-1;++i)
            while(mail[i].completed.load(std::memory_order_acquire)!=n) asm volatile("" ::: "memory");
    }
};


#include <cstdio>
#include <cstdlib>
#ifndef URMA_MOCK
#include <mstx/ms_tools_ext.h>
#endif
extern "C" int halMemcpyBatch(uint64_t*, uint64_t*, size_t*, size_t);


#include <algorithm>
#include <condition_variable>
#include <deque>
#include <string>

struct PacketSender {
    uint64_t* sequence;
    const int *src, *dst, *counts;
    size_t batch, width;
    const uint8_t* history;
    size_t host_rows, hot_pages, page, stride;
    uint8_t* packet;
    uint64_t staging, ready;
    uint64_t* one;
    int tail;
    size_t row_bytes;
    std::vector<size_t> offsets;
    size_t bytes=0;
    uint64_t seen=0;
    std::atomic<bool> busy{false}, stop{false};
    std::thread worker;

    bool claim() {
        if (busy.load(std::memory_order_acquire)) return false;
        auto n=__atomic_load_n(sequence,__ATOMIC_ACQUIRE);
        if (n==seen) return false;
        seen=n;
        busy.store(true,std::memory_order_release);
        return true;
    }

    void gather(GatherPool4& pool) {
        const char* labels[] = {"CPU URMA Gather L1","CPU URMA Gather L2","CPU URMA Gather L3"};
        auto mark = mstxRangeStartA(labels[tail], nullptr);
        for (size_t r = 0; r < batch; ++r) {
            if (counts[r] < 0 || size_t(counts[r]) > width) std::abort();
            offsets[r+1] = offsets[r] + counts[r];
        }
        size_t n = offsets.back(), header = 8 + n*24;
        auto* words = reinterpret_cast<uint64_t*>(packet);
        words[0] = n;

        // Split by live rows, including when every miss belongs to one request.
        // Tiny packets stay on the poller to avoid worker handoff latency.
        const int active = int(std::min<size_t>(kGatherThreads, 1 + n / 32));
        const bool dense = stride == page * row_bytes;
        auto copy_range = [&](int tid) {
            const size_t begin = n * tid / active;
            const size_t end = n * (tid + 1) / active;
            for (size_t r = 0; r < batch && offsets[r] < end; ++r) {
                const size_t stop_at = std::min(end, offsets[r+1]);
                for (size_t k = std::max(begin, offsets[r]); k < stop_at; ++k) {
                    const size_t i = r*width + k-offsets[r];
                    if (k+6 < stop_at && size_t(src[i+6]) < host_rows) {
                        const auto* next_row = history + size_t(src[i+6])*row_bytes;
                        __builtin_prefetch(next_row, 0, 1);
                        __builtin_prefetch(next_row+256, 0, 1);
                        __builtin_prefetch(next_row+512, 0, 1);
                    }
                    const size_t from = size_t(src[i]), to = size_t(dst[i]);
                    if (from >= host_rows || to >= hot_pages*page) std::abort();
                    const size_t off = header + k*row_bytes;
                    words[1+3*k] = off;
                    words[2+3*k] = dense ? to*row_bytes : (to/page)*stride + (to%page)*row_bytes;
                    words[3+3*k] = row_bytes;
                    if (row_bytes == 656)
                        std::memcpy(packet+off,history+from*656,656);
                    else
                        std::memcpy(packet+off,history+from*1152,1152);
                }
            }
        };
        if (active == 1) copy_range(0);
        else pool.run(copy_range, active);
        bytes = header+n*row_bytes;
        mstxRangeEnd(mark);
    }

    void send() {
        uint64_t destinations[] = {staging, ready};
        uint64_t sources[] = {reinterpret_cast<uint64_t>(packet), reinterpret_cast<uint64_t>(one)};
        size_t sizes[] = {bytes,8};
        auto send = mstxRangeStartA("CPU URMA packet + ready",nullptr);
        int rc = halMemcpyBatch(destinations,sources,sizes,2);
        mstxRangeEnd(send);
        if (rc) { std::fprintf(stderr,"URMA packet failed: tail=%d bytes=%zu rc=%d\n",tail+1,sizes[0],rc); std::abort(); }
        busy.store(false,std::memory_order_release);
    }
};

static std::string option(const char* name,const char* fallback) {
    auto value=std::getenv(name);
    return value ? value : fallback;
}

static std::vector<int> affinity() {
    std::vector<int> cores(6,-1);
#ifndef _WIN32
    if (option("KV_PREFETCH_BIND_CPU","0")=="1") {
        cpu_set_t allowed;
        if (sched_getaffinity(0,sizeof(allowed),&allowed)) std::abort();
        int n=0;
        for (int i=0;i<CPU_SETSIZE && n<6;++i)
            if (CPU_ISSET(i,&allowed)) cores[n++]=i;
        if(n<6) {
            std::fprintf(stderr,"URMA: insufficient CPU mask, leaving threads unbound\n");
            std::fill(cores.begin(),cores.end(),-1);
        }
    }
#endif
    return cores;
}

class SendQueue {
    // Keep the sender awake between IndexShare groups during decode.
    // The mutex still owns the FIFO and the shutdown predicate.
    const bool hot = option("KV_URMA_HOT_SEND","0") == "1";
    std::atomic<bool> available{false};
    std::mutex mutex;
    std::condition_variable wake;
    std::deque<PacketSender*> pending;
    std::thread worker;
    bool done=false;
public:
    void start(int core) {
        worker=std::thread([this,core]{
            pin_current_thread(core);
            using Clock = std::chrono::steady_clock;
            auto until = Clock::time_point::min();
            for (;;) {
                while (hot && !available.load(std::memory_order_acquire)
                       && Clock::now() < until) {
                    for (int i=0; i<128 && !available.load(std::memory_order_relaxed); ++i) {
#if defined(__aarch64__)
                        asm volatile("yield");
#endif
                    }
                }
                std::unique_lock<std::mutex> lock(mutex);
                wake.wait(lock,[&]{return done || !pending.empty();});
                if (pending.empty()) return;
                auto* box=pending.front();
                pending.pop_front();
                if (hot && pending.empty()) available.store(false, std::memory_order_release);
                lock.unlock();
                box->send();
                if (hot) until = Clock::now() + std::chrono::milliseconds(5);
            }
        });
    }
    // At most one outstanding packet per registered mailbox.
    void push(PacketSender* box) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            pending.push_back(box);
            if (hot) available.store(true, std::memory_order_release);
        }
        wake.notify_one();
    }
    ~SendQueue() {
        if (!worker.joinable()) return;
        {
            std::lock_guard<std::mutex> lock(mutex);
            done=true;
            if (hot) available.store(true, std::memory_order_release);
        }
        wake.notify_one();
        worker.join();
    }
};

class Scheduler {
    const std::string mode=option("KV_PREFETCH_MODE","legacy");
    const bool pipeline=mode=="pipeline";
    const auto static constexpr tails=3;
    const std::vector<int> cores=affinity();
    GatherPool4 pool{cores};
    std::mutex pool_mutex, registry;
    std::vector<PacketSender*> boxes[tails];
    SendQueue queues[2];
    int senders=2;
    std::vector<std::thread> pollers;
    std::atomic<bool> stop{false};
    size_t count=0;

    PacketSender* next(int lane) {
        std::lock_guard<std::mutex> lock(registry);
        for(int t=0;t<tails;++t) {
            if (lane>=0 && lane!=t) continue;
            for(auto* box:boxes[t]) if(box->claim()) return box;
        }
        return nullptr;
    }
    void synchronous(PacketSender* box) {
        {
            std::lock_guard<std::mutex> lock(pool_mutex);
            box->gather(pool);
        }
        box->send();
    }
    void poll(int lane) {
        pin_current_thread(cores[lane<0 ? 0 : (lane ? lane+3 : 0)]);
        unsigned idle=0;
        while(!stop.load(std::memory_order_acquire)) {
            auto* box=next(lane);
            if(!box) {
                if(!pipeline || ++idle>=64) std::this_thread::yield();
                continue;
            }
            idle=0;
            if(pipeline) {
                box->gather(pool);
                queues[senders==2 && box->tail!=0].push(box);
            } else synchronous(box);
        }
    }
public:
    Scheduler() {
        if(pipeline) {
            auto n=option("KV_URMA_SENDERS","2");
            if(n!="1" && n!="2") std::abort();
            senders=n=="1" ? 1 : 2;
            for(int i=0;i<senders;++i) queues[i].start(cores[4+i]);
            pollers.emplace_back([this]{poll(-1);});
        } else if(mode=="shared_tail") {
            for(int i=0;i<tails;++i) pollers.emplace_back([this,i]{poll(i);});
        } else if(mode!="legacy") {
            std::fprintf(stderr,"Invalid KV_PREFETCH_MODE: %s\n",mode.c_str());
            std::abort();
        }
    }
    void add(PacketSender* box) {
        if(box->tail<0 || box->tail>=tails) std::abort();
        ++count;
        if(mode=="legacy") {
            box->worker=std::thread([this,box]{
                while(!box->stop.load(std::memory_order_acquire)) {
                    if(box->claim()) synchronous(box);
                    else std::this_thread::yield();
                }
            });
        } else {
            std::lock_guard<std::mutex> lock(registry);
            boxes[box->tail].push_back(box);
        }
    }
    bool remove(PacketSender* box) {
        if(box->worker.joinable()) {
            box->stop.store(true,std::memory_order_release);
            box->worker.join();
        } else {
            {
                std::lock_guard<std::mutex> lock(registry);
                auto& list=boxes[box->tail];
                list.erase(std::find(list.begin(),list.end(),box));
            }
            while(box->busy.load(std::memory_order_acquire)) std::this_thread::yield();
        }
        return --count==0;
    }
    ~Scheduler() {
        stop.store(true,std::memory_order_release);
        for(auto& thread:pollers) thread.join();
    }
};

static std::mutex lifecycle;
static Scheduler* scheduler=nullptr;

extern "C" void* start_urma_sender(uint64_t* sequence, const int* src, const int* dst,
        const int* counts, size_t batch, size_t width, const uint8_t* history,
        size_t host_rows, size_t hot_pages, size_t page, size_t stride,
        uint8_t* packet, uint64_t staging, uint64_t ready, uint64_t* one, int tail, size_t row_bytes=1152) {
    if(row_bytes!=1152 && row_bytes!=656) std::abort();

    auto* box = new PacketSender{sequence,src,dst,counts,batch,width,history,host_rows,
        hot_pages,page,stride,packet,staging,ready,one,tail,row_bytes,std::vector<size_t>(batch+1)};
    std::lock_guard<std::mutex> lock(lifecycle);
    if (!scheduler) scheduler=new Scheduler;
    scheduler->add(box);
    return box;
}

extern "C" void stop_urma_sender(PacketSender* box) {
    std::lock_guard<std::mutex> lock(lifecycle);
    if (scheduler->remove(box)) {
        delete scheduler;
        scheduler=nullptr;
    }
    delete box;
}
