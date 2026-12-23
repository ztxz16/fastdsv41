#pragma once
#include <cstddef>
#include <cstdint>
#if defined(__CUDACC__) && !defined(USE_ROCM)
#include <cuda_fp8.h>
#endif

namespace dsv41 {
#if defined(__CUDACC__) && !defined(USE_ROCM)
__device__ __forceinline__ void storeMX(uint8_t *row,int width,int col,float v) {
    float a=fmaxf(1.e-4f,fabsf(v));
#pragma unroll
    for(int d=16;d;d>>=1)a=fmaxf(a,__shfl_xor_sync(0xffffffff,a,d));
    const unsigned bits=__float_as_uint(a*(1.f/448.f));
    const unsigned e=(bits>>23)+((bits&0x7fffff)!=0);
    if(!(col&31))row[width+col/32]=uint8_t(e);
    const float code=e<254?v*__uint_as_float((254u-e)<<23):v/__uint_as_float(e<<23);
    row[col]=__nv_fp8_e4m3(code).__x;
}
#endif

// MXFP8 rows and the original planar E2M1/UE8M0 expert records.
bool packInput(const void *input, void *out, int rows, int cols);
bool launchGrouped(const void *input, void *activation, const uint8_t *records,
        const int32_t *slots, const int32_t *routes, const float *scores, float *out,
        int count, int hidden, int inter, int topk, size_t stride, size_t down,
        float limit, const float *silu);
}
