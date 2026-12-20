#pragma once

#include <cuda_bf16.h>
#include <cstdint>

namespace fastllm {
template <int HC>
__device__ __forceinline__ void V41MoeHcPostElement(float routed, const __nv_bfloat16 *shared,
        const __nv_bfloat16 *residual, const float *post, const float *comb, __nv_bfloat16 *output,
        uint64_t idx, uint64_t t, int d, int dim) {
    float r[4];
#pragma unroll
    for (int src = 0; src < HC; src++) r[src] = __bfloat162float(residual[(t * HC + src) * dim + d]);
    // Match the routed sum + BF16 shared output, then the explicit
    // BF16 rounding before the HC residual transform. Do not fuse this
    // rounding boundary into the following FP32 multiply-adds.
    const float sum = __fadd_rn(routed, __bfloat162float(shared[idx]));
    const float x = __bfloat162float(__float2bfloat16_rn(sum));
#pragma unroll
    for (int target = 0; target < HC; target++) {
        float sum = 0.0f;
#pragma unroll
        for (int src = 0; src < HC; src++) {
            float term = __fmul_rn(comb[(t * HC + src) * HC + target], r[src]);
            sum = __fadd_rn(sum, term);
        }
        float scaled = __fmul_rn(post[t * HC + target], x);
        output[(t * HC + target) * dim + d] = __float2bfloat16_rn(__fadd_rn(scaled, sum));
    }
}
} // namespace fastllm
