#include "dsv41_memory.h"
#include "../engine/src/models/deepseekv41_execution.h"
#include <cuda_runtime_api.h>
#include <cassert>
#include <cstdio>
#include <cstring>

// Regression: cudaMemcpyAsync spanning adjacent host registrations may
// reject the range. Exercise both directions at an unaligned offset.
int main() {
    // The prefill loan is per rank, not the full Q width. Reject incomplete
    // heads rather than reserving a loan that the forward cannot bind.
    using fastllm::V41TpPrefillLoanBytes;
    using fastllm::V41TpPrefillNeedsLoan;
    constexpr size_t hc = 4 * 5120;
    assert(!V41TpPrefillNeedsLoan(26214, hc) && V41TpPrefillNeedsLoan(26215, hc));
    assert(V41TpPrefillLoanBytes(65536, hc, 512, {{0, 16384}}) == (9ull << 30) + 1024);
    assert(V41TpPrefillLoanBytes(32768, hc, 512, {{0, 4096}, {8192, 20480}}) == (9ull << 29) + 1024);
    assert(!V41TpPrefillLoanBytes(65536, hc, 512, {}));
    assert(!V41TpPrefillLoanBytes(65536, hc, 512, {{1, 513}}));
    assert(!V41TpPrefillLoanBytes(65536, hc, 512, {{1024, 512}}));

    int count=0;
    assert(cudaGetDeviceCount(&count)==cudaSuccess && count);
    constexpr size_t bytes=(33u<<20)+19;
    constexpr size_t offset=(16u<<20)-7;
    dsv41::reserveTransfers(256u<<20,1);
    auto *src=static_cast<unsigned char*>(dsv41::moeStaging(offset+bytes));
    auto *dst=static_cast<unsigned char*>(dsv41::moeStaging(offset+bytes));
    // Both alternating layers keep their input and FP32 partial alive.
    // A fourth allocation must not fall back to cudaMallocHost.
    auto *otherInput=dsv41::moeStaging(offset+bytes);
    auto *otherOutput=dsv41::moeStaging(offset+bytes);
    void *slots[]={src,dst,otherInput,otherOutput};
    for(int i=0;i<4;++i) {
        assert(slots[i] && dsv41::isMoeStaging(slots[i]));
        for(int j=0;j<i;++j) assert(slots[i]!=slots[j]);
    }
    for (size_t i=0;i<bytes;++i) src[offset+i]=static_cast<unsigned char>(i*7+i/257);
    for(int rank=0;rank<count && rank<2;++rank) {
        assert(cudaSetDevice(rank)==cudaSuccess);
        void *gpu=nullptr;
        cudaStream_t stream=nullptr;
        assert(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking)==cudaSuccess);
        assert(cudaMalloc(&gpu,bytes)==cudaSuccess);
        memset(dst,0,offset+bytes);
        assert(dsv41::moeCopy(gpu,src+offset,bytes,stream,true));
        assert(dsv41::moeCopy(dst+offset,gpu,bytes,stream,false));
        assert(cudaStreamSynchronize(stream)==cudaSuccess);
        assert(dst[offset-1]==0 && memcmp(src+offset,dst+offset,bytes)==0);
        assert(cudaFree(gpu)==cudaSuccess);
        assert(cudaStreamDestroy(stream)==cudaSuccess);
    }
    puts("MoE staging upload and download passed");
}

