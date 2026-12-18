#define URMA_MOCK
#include <cassert>
#include <cstdlib>
static int mstxRangeStartA(const char*,void*) { return 0; }
static void mstxRangeEnd(int) {}
#include "../native/tail_prefetch_034.cpp"

extern "C" int halMemcpyBatch(uint64_t* dst,uint64_t* src,size_t* sizes,size_t n) {
    assert(n==2 && sizes[1]==8 && sizes[0]<=8+4*(24+1152));
    std::memcpy(reinterpret_cast<void*>(dst[0]),reinterpret_cast<void*>(src[0]),sizes[0]);
    __atomic_store_n(reinterpret_cast<uint64_t*>(dst[1]),*reinterpret_cast<uint64_t*>(src[1]),__ATOMIC_RELEASE);
    std::this_thread::yield();
    return 0;
}

struct TestBox {
    uint64_t seq=0, ready=0, one=1;
    int src[4]={3,2,1,0}, dst[4]={0,1,2,3}, counts[4]={};
    uint8_t history[4*1152];
    alignas(8) uint8_t packet[8+4*(24+1152)], stage[sizeof(packet)];
    PacketSender* handle;
};

void check(size_t bytes) {
    std::vector<TestBox> boxes(57);
    for(int i=0;i<57;++i) {
        auto& b=boxes[i];
        b.handle=static_cast<PacketSender*>(start_urma_sender(&b.seq,b.src,b.dst,b.counts,
            4,1,b.history,4,2,2,2560,b.packet,uint64_t(b.stage),uint64_t(&b.ready),&b.one,i%3,bytes));
    }
    for(int step=1;step<=30;++step) {
        for(int i=0;i<57;++i) {
            auto& b=boxes[i];
            for(int r=0;r<4;++r) {
                b.counts[r]=(i+step)%5>r;
                std::memset(b.history+r*bytes,i+r+step,bytes);
            }
            __atomic_store_n(&b.seq,step,__ATOMIC_RELEASE);
        }
        for(int i=0;i<57;++i) {
            auto& b=boxes[i];
            while(!__atomic_load_n(&b.ready,__ATOMIC_ACQUIRE)) std::this_thread::yield();
            auto* words=reinterpret_cast<uint64_t*>(b.stage);
            assert(words[0]==size_t((i+step)%5));
            for(size_t j=0;j<words[0];++j) {
                assert(words[1+3*j]==8+24*words[0]+bytes*j);
                assert(words[2+3*j]==j/2*2560+j%2*bytes && words[3+3*j]==bytes);
                assert(!std::memcmp(b.stage+words[1+3*j],b.history+(3-j)*bytes,bytes));
            }
            __atomic_store_n(&b.ready,0,__ATOMIC_RELEASE);
        }
    }
    for(auto& b:boxes) stop_urma_sender(b.handle);
    assert(!scheduler);
}

#ifndef GATHER_RANGE_TEST
int main() { check(656); check(1152); }
#endif
