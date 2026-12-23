#include "dsv41_grouped.h"
#include "../fastllm-bfloat16-silu.cuh"
#include <cuda_fp8.h>
#include <deep_gemm/mma/sm120.cuh>

namespace dsv41 {
namespace {
using BF=__nv_bfloat16;
__device__ __forceinline__ float rounded(float f) { return __bfloat162float(__float2bfloat16_rn(f)); }
__global__ void pack(const BF* input,uint8_t* output,int width) {
    int col=blockIdx.x*256+threadIdx.x;
    if(col<width)storeMX(output+size_t(blockIdx.y)*2*width,width,col,
        __bfloat162float(input[size_t(blockIdx.y)*width+col]));
}
__device__ __forceinline__ unsigned unpack(uint16_t v) {
    return (__byte_perm(v,v>>4,0x5140)&0x0f0f0f0fu)<<2;
}
// Read adjacent K blocks on adjacent warps, to use every sector.
// The same K permutation on both operands avoids cross-lane shuffles.
__device__ __forceinline__ void fragment(const uint8_t *row,int b,int lane,unsigned &lo,unsigned &hi) {
    int part=lane&3;
    unsigned w=reinterpret_cast<const unsigned*>(row)[4*b+part];
    lo=unpack(w);
    hi=unpack(w>>16);
}
// The mailbox publishes resident and staged slots separately. Each pass
// touches only its own active routes, including for a partially filled tile.
template<bool Gate, int Splits, int Tiles = 4>
__global__ void project(const uint8_t *__restrict__ x, const uint8_t *__restrict__ records,
        const int32_t *__restrict__ slots,const int32_t *__restrict__ routes,
        const float *__restrict__ scores, void *__restrict__ y,int count,
        int k, int cols, int topk,size_t stride,size_t offset,float limit,const float *silu) {
#if __CUDA_ARCH__ >= 1200
    const int first=blockIdx.y, slot=slots[first];
    if(slot<0) return;
    // Start each eight-row MMA at a run boundary, not at a fixed route
    // index. Bound the search even for degenerate runs of one expert.
    constexpr int window = 64;
    const int begin = first / window * window;
    if (first > begin && slots[first-1] == slot) {
        int head = first-1;
        while (head > begin && slots[head-1] == slot) --head;
        if ((first-head) % 8) return;
    }
    const int end = min(count, begin+window);
    int len=1;
    while(len<8 && first+len<end && slots[first+len]==slot)++len;
    const int lane=threadIdx.x&31, warp=threadIdx.x>>5, g=lane>>2, part=lane&3;
    const int split=warp%Splits, tile=warp/Splits;
    const auto *matrix=records+size_t(slot)*stride+offset;
    const auto *scales=matrix+size_t(Gate?2*cols:cols)*(k/2);
    const int col=blockIdx.x*(Gate?8:16)*Tiles+tile*(Gate?8:16)+g;
    const int delta=Gate?cols:8;
    const int route=routes[first+(g<len?g:0)];
    const auto *row=x+size_t(Gate?route/topk:route)*2*k;
    const auto *w0=matrix+size_t(col)*(k/2);
    const auto *w1=w0+size_t(delta)*(k/2);
    const auto *scale=scales+size_t(col+(part&1)*delta)*(k/32);
    float acc[4]={};
#pragma unroll 2
    for(int b=split;b<k/32;b+=Splits) {
        uint2 ptr=reinterpret_cast<const uint2*>(row+b*32)[part];
        unsigned v[2]={ptr.x,ptr.y},w[4];
        fragment(w0,b,lane,w[0],w[2]);
        fragment(w1,b,lane,w[1],w[3]);
        deep_gemm::mma::sm120::fp4_fp8_mixed_mma_block_scaled(acc,w,v,scale[b],row[k+b]);
    }
    if constexpr(Gate) {
        __shared__ float2 block[Splits][8][36];
#pragma unroll
        for(int t=0;t<2;++t)block[split][part*2+t][tile*8+g]=make_float2(acc[t],acc[t+2]);
        __syncthreads();
        for(int r=warp;r<len;r+=4*Splits) {
            float a=0,u=0;
#pragma unroll
            for(int i=0;i<Splits;i++) {
                float2 v=block[i][r][lane];
                a+=v.x;u+=v.y;
            }
            a=rounded(a);u=rounded(u);
            if(limit>0){a=fminf(a,limit);u=fmaxf(-limit,fminf(u,limit));}
            int idx=routes[first+r];
            float y0=rounded(__fmul_rn(__fmul_rn(FastllmCudaBFloat16Silu(a,silu),u),scores[idx]));
            storeMX(static_cast<uint8_t*>(y)+size_t(idx)*cols*2,cols,32*blockIdx.x+lane,y0);
        }
    } else {
        // Two tiles cut CTA size in half. Keep eight K splits and the
        // original FP32 fold order; assign one warp per 32 output channels.
        constexpr int width = Tiles * 16;
        static_assert(width == 32 || width == 64);
        __shared__ float block[Splits][8][width+4];
#pragma unroll
        for(int t=0;t<2;t++) {
            block[split][part*2+t][tile*16+g]=acc[t];
            block[split][part*2+t][tile*16+g+8]=acc[t+2];
        }
        __syncthreads();
        for(int r=warp;r<(width/32)*len;r+=Tiles*Splits) {
            float a=0;
#pragma unroll
            for(int i=0;i<Splits;i++)a+=block[i][r/(width/32)][(r%(width/32))*32+lane];
            int idx=routes[first+r/(width/32)];
            static_cast<float*>(y)[size_t(idx)*cols+blockIdx.x*width+(r%(width/32))*32+lane]=rounded(a);
        }
    }
#endif
}
}
bool packInput(const void *input,void *out,int rows,int cols) {
    if(!input || !out || rows<1 || rows>65535 || cols<32 || cols%32)return false;
    pack<<<dim3((cols+255)/256,rows),256,0,cudaStreamPerThread>>>(
        static_cast<const BF*>(input),static_cast<uint8_t*>(out),cols);
    return cudaGetLastError()==cudaSuccess;
}
bool launchGrouped(const void *input,void *activation,const uint8_t *records,
        const int32_t *slots,const int32_t *routes,const float *scores,float *out,
        int count,int hidden,int inter,int topk,size_t stride,size_t down,
        float limit,const float *silu) {
    if(count<=0 || count>65535 || !topk || hidden%64 || inter%32)return false;
    project<true,8><<<dim3(inter/32,count),1024,0,cudaStreamPerThread>>>(
        static_cast<const uint8_t*>(input),records,slots,routes,scores,activation,count,
        hidden,inter,topk,stride,0,limit,silu);
    if(cudaGetLastError()!=cudaSuccess)return false;
    project<false,8,2><<<dim3(hidden/32,count),512,0,cudaStreamPerThread>>>(
        static_cast<const uint8_t*>(activation),records,slots,routes,nullptr,out,count,
        inter,hidden,topk,stride,down,0,nullptr);
    return cudaGetLastError()==cudaSuccess;
}
}
