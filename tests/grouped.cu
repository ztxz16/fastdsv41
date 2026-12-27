#include "../engine/src/devices/cuda/moe/dsv41_grouped.h"
#include <cuda_runtime.h>
#include "../engine/include/devices/cuda/fastllm-cuda-shared-weight.cuh"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include "../engine/src/devices/cuda/moe/fastllm-moe-mxfp4-batch.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>
#include <cassert>
#include <random>
#include <numeric>
using BF=__nv_bfloat16;
#define OK(call) do{if((call)!=cudaSuccess){fprintf(stderr,"%s failed\n",#call);abort();}}while(0)
template<class T> T* alloc(size_t n){
    T*p=nullptr;
    OK(cudaMallocManaged(&p,n*sizeof(T)));
    return p;
}
static void check(int hidden,int inter,int k,int rows,bool portable,bool longRun=false) {
    const int n=rows*k, experts=4;
    const size_t down=2*inter*hidden/32*17, stride=down+inter*hidden/32*17+64;
    auto *slots=alloc<int>(n),*routes=alloc<int>(n);
    auto *scores=alloc<float>(n), *out=alloc<float>(n*hidden);
    auto *x=alloc<BF>(rows*hidden), *a=alloc<BF>(n*inter);
    auto *w=alloc<uint8_t>(experts*stride);
    std::mt19937 rng(101+k);
    for(int i=0;i<rows*hidden;++i) x[i]=float(int(rng()%17)-8)/16;
    for(int i=0;i<n;++i) {
        slots[i]=i==n-1?-1:i<11?0:i<15?2:i%experts;
        // Run starts off tile, repeats across the bounded search window
        // and ends just before a missing route. Keep shuffled route IDs.
        if (longRun) slots[i] = i < 5 ? 0 : (i == n-1 ? -1 : 1);
        scores[i]=float(i%4+1)/4;
        routes[i]=i;
    }
    // Single-row mailbox launches use the identity mapping without a route table.
    const bool direct = portable && rows == 1;
    if (!direct) std::shuffle(routes,routes+n,rng);
    std::fill_n(out,n*hidden,-1234.f);
    for(int i=0;i<experts;++i)for(int pass=0;pass<2;++pass){
        uint8_t*m=w+i*stride+(pass?down:0);
        int elements=inter*hidden*(pass?1:2);
        for(int p=0;p<elements/2;p++)m[p]=rng()&255;
        for(int p=0;p<elements/32;p++)m[elements/2+p]=122+rng()%5;
    }
    auto dot=[](const BF *v,const uint8_t *m,int col,int cols,int width) {
        float sum=0;
        for(int j=0;j<width;j++){
            const float lut[8]={0,.5f,1,1.5f,2,3,4,6};
            int b=(m[(col*width+j)/2]>>(j%2*4))&15;
            int e=m[cols*width/2+(col*width+j)/32]-127;
            sum+=float(v[j])*std::ldexp((b&8)?-lut[b&7]:lut[b&7],e);
        }
        return float(BF(sum));
    };
    auto *packed = portable ? nullptr : alloc<BF>(rows*hidden);
    if (portable) {
        // These inputs are exactly representable after block quantization.
        // Exercise mixed runs, a tile crossing, missing slots and the tail.
        using namespace fastllm::cuda::dsv41_cache;
        const auto *map = direct ? nullptr : routes;
        GateMmaBatch<<<dim3(inter/32,n),512>>>(x,slots,w,scores,a,hidden,inter,stride,10,k,map,n);
        DownMmaBatch<<<dim3(hidden/16,n),256>>>(a,slots,w,out,hidden,inter,stride,down,map,n);
    } else {
        assert(dsv41::packInput(x,packed,rows,hidden));
        assert(dsv41::launchGrouped(packed,a,w,slots,routes,scores,out,n,hidden,inter,k,stride,down,10,nullptr));
    }
    OK(cudaDeviceSynchronize());
    auto unpack=[portable](BF *p,int width,int row,int i) {
        if (portable) return float(p[row*width+i]);
        auto *raw=reinterpret_cast<uint8_t*>(p)+row*2*width;
        __nv_fp8_e4m3 q;
        q.__x=raw[i];
        return std::ldexp(float(q),int(raw[width+i/32])-127);
    };
    if (!portable) for(int i=0;i<rows*hidden;i++)assert(unpack(packed,hidden,i/hidden,i%hidden)==float(x[i]));
    for(int j=0;j<n;j++){
        int r=routes[j];
        if (slots[j] < 0) {
            for (int i = 0; i < hidden; ++i) assert(out[r*hidden+i] == -1234.f);
            continue;
        }
        auto *m=w+slots[j]*stride;
        auto *input=x+(r/k)*hidden;
        for(int block=0;block<inter;block+=32){
            float mx=1e-4f,act[32];
            for(int i=0;i<32;i++){
                float g=std::min(10.f,dot(input,m,block+i,2*inter,hidden));
                float u=std::clamp(dot(input,m,block+i+inter,2*inter,hidden),-10.f,10.f);
                act[i]=float(BF(g/(1.f+std::exp(-g))*u*scores[r]));
                mx=std::max(mx,std::abs(act[i]));
            }
            float s=std::exp2(std::ceil(std::log2(mx/448)));
            for(int i=0;i<32;i++)assert(unpack(a,inter,r,block+i)==float(BF(float(__nv_fp8_e4m3(act[i]/s))*s)));
        }
        std::vector<BF> ref(inter);
        for(int i=0;i<inter;i++)ref[i]=unpack(a,inter,r,i);
        for(int i=0;i<hidden;i++)assert(out[r*hidden+i]==dot(ref.data(),m+down,i,hidden,inter));
    }
    for(void *p:std::vector<void*>{slots,routes,scores,out,x,a,w,packed})OK(cudaFree(p));
}
// Exercise both directions against an independent scalar byte permutation.
// Deliberately cross row boundaries, shuffle slots, and leave a mirror tail.
static void checkExchange(unsigned shards) {
    using namespace fastllm::cuda;
    SharedExpertLayout layout;
    layout.shards = shards;
    layout.weights[0] = SharedWeightView::Rows(128, 160 * 17, shards, 2);
    layout.weights[1] = SharedWeightView::Rows(128, 80 * 17, shards);
    unsigned bytes = 0;
    for (auto &v : layout.weights) {
        v.block32Planar = true;
        v.destinationOffset = bytes;
        bytes += v.rowBytes * v.rows;
    }
    layout.recordBytes = bytes;
    assert(layout.Prepare() && shared_weight_detail::DensePlanarShards(layout));
    uint8_t *host, *mapped;
    OK(cudaHostAlloc(&host, 3 * bytes, cudaHostAllocMapped));
    OK(cudaHostGetDevicePointer(&mapped, host, 0));
    auto *gpu = alloc<uint8_t>(3 * bytes);
    auto **ptrs = alloc<void *>(6 * shards);
    auto *ids = alloc<int>(6);
    std::mt19937 rng(17);
    for (unsigned i = 0; i < 3 * bytes; ++i) { host[i] = rng(); gpu[i] = rng(); }
    std::vector<uint8_t> cpuRef(host, host + 3 * bytes), gpuRef(gpu, gpu + 3 * bytes);
    for (int key = 0; key < 3; ++key) {
        ids[key] = key;
        const int slot = ids[key + 3] = (key + 1) % 3;
        for (int part = 0; part < 2; ++part) {
            auto &v = layout.weights[part];
            unsigned base = key * bytes + v.destinationOffset;
            for (unsigned s = 0; s < shards; ++s)
                ptrs[(2 * key + part) * shards + s] = mapped + base + s * v.shardBytes;
            if (key == 2) continue;
            for (unsigned r = 0; r < v.rows; ++r) {
                const unsigned row = part ? r : r / 2 + (r % 2) * (v.rows / 2);
                for (unsigned j = 0; j < v.rowBytes / 17; ++j) {
                    const unsigned block = row * (v.rowBytes / 17) + j;
                    for (unsigned b = 0; b <= 16; ++b) {
                        unsigned off = b < 16 ? 16 * block + b : v.rows * (v.rowBytes / 17) * 16 + block;
                        std::swap(cpuRef[base + r * v.rowBytes + 17 * j + b],
                                  gpuRef[slot * bytes + v.destinationOffset + off]);
                    }
                }
            }
        }
    }
    shared_weight_detail::RestoreDensePlanarShards<true><<<7, shared_weight_detail::kPlanarTile>>>(
        layout, gpu, ptrs, ids, ids + 3, nullptr, 2);
    OK(cudaDeviceSynchronize());
    assert(std::equal(cpuRef.begin(), cpuRef.end(), host));
    assert(std::equal(gpuRef.begin(), gpuRef.end(), gpu));
    OK(cudaFree(ids)); OK(cudaFree(ptrs)); OK(cudaFree(gpu)); OK(cudaFreeHost(host));
}

int main(){
    for (unsigned n : {1u, 2u, 4u}) checkExchange(n);
    check(128,96,3,1,true);
    check(128,96,3,25,false,true);
    for (bool portable : {false, true}) {
        check(128,96,3,5,portable);
        check(320,256,6,6,portable);
        check(384,288,4,9,portable);
    }
    puts("OK CUDA grouped vs independent CPU unpack, SwiGLU, block quantization, down and route order");
}
