#define GATHER_RANGE_TEST
#include "urma_scheduler.cpp"

int main() {
    GatherPool4 pool(std::vector<int>(6, -1));
    constexpr size_t W = 289, B = 8, N = W*B;
    for (size_t bytes : {656, 1152}) {
        std::vector<int> src(N), dst(N), counts(B);
        std::vector<uint8_t> history(N*bytes), packet(8+N*(24+bytes));
        for (size_t i=0; i<N; ++i) {
            src[i] = N-1-i;
            dst[i] = i;
            std::memset(&history[i*bytes], i%251, bytes);
        }
        for (size_t stride : {128*bytes, 128*bytes+2048}) {
            PacketSender box{nullptr,src.data(),dst.data(),counts.data(),B,W,history.data(),N,19,128,
                             stride,packet.data(),0,0,nullptr,0,bytes,std::vector<size_t>(B+1)};
            for (int t=0; t<100; ++t) {
                for (size_t r=0; r<B; ++r)
                    counts[r] = t<50 ? (r==0 ? t*5 : 0) : ((t+r)%3==0 ? 0 : (r*91+t*13)%(W+1));
                box.gather(pool);
                auto* words = reinterpret_cast<uint64_t*>(packet.data());
                size_t k=0;
                for (size_t r=0; r<B; ++r) {
                    for (int j=0; j<counts[r]; ++j,++k) {
                        size_t i=r*W+j;
                        assert(words[2+k*3]==i/128*stride+i%128*bytes);
                        assert(words[3+k*3]==bytes);
                        assert(!std::memcmp(packet.data()+words[1+k*3],history.data()+src[i]*bytes,bytes));
                    }
                }
                assert(k==words[0] && box.bytes==8+k*(24+bytes));
            }
        }
    }
}
