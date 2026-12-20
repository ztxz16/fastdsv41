#include "../engine/src/devices/cuda/models/deepseekv4-woa-small.cuh"

#include <cstdio>

// Cover both lane orders, subnormals, signed zero and both E4M3 NaNs.
// WeightValue is the scalar contract still used for the single-row path.
__global__ void checkPairs(unsigned *mismatches) {
    using namespace fastllm::cuda::woa_small;
    const auto pair = static_cast<uint16_t>(blockIdx.x * blockDim.x + threadIdx.x);
    for (int e = -31; e <= 31; ++e) {
        const float scale = ldexpf(1.f, e);
        const unsigned lo = __bfloat16_as_ushort(__float2bfloat16_rn(WeightValue<true>(pair & 255, scale)));
        const unsigned hi = __bfloat16_as_ushort(__float2bfloat16_rn(WeightValue<true>(pair >> 8, scale)));
        if (PackedBf16(reinterpret_cast<const uint8_t *>(&pair), scale) != (lo | (hi << 16))) {
            atomicAdd(mismatches, 1u);
            return;
        }
    }
}

int main() {
    unsigned *errors = nullptr;
    if (cudaMallocManaged(&errors, sizeof(unsigned)) != cudaSuccess) return 1;
    *errors = 0;
    checkPairs<<<256, 256>>>(errors);
    const auto status = cudaDeviceSynchronize();
    const unsigned count = status == cudaSuccess ? *errors : 0;
    cudaFree(errors);
    std::printf("WO-A: %s, %u mismatched E4M3 pairs\n", cudaGetErrorString(status), count);
    return status != cudaSuccess || count != 0;
}
