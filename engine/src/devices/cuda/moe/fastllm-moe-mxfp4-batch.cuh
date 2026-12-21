#pragma once
#include "fastllm-moe-deepseekv41-cache.cuh"

namespace fastllm { namespace cuda { namespace dsv41_cache {
namespace batch_mma {
// Each lane reads four adjacent packed pairs. Use the same permutation
// for the activation and weights: the two MMA instructions still cover
// all 32 columns with FP32 accumulation. Planar records only.
struct FourPairs {
    uint32_t codes;
    unsigned exponent;

    __device__ FourPairs(const uint8_t *matrix, int row, int block, int part, int inner, int outputs) {
        const size_t index = size_t(row) * (inner / 32) + block;
        codes = reinterpret_cast<const uint32_t *>(matrix)[index * 4 + part];
        exponent = matrix[size_t(outputs) * inner / 2 + index];
    }
    __device__ uint32_t get(int i) const {
        const auto v = FP4Pair((codes >> (i * 8)) & 255u, exponent);
        const auto bits = __floats2bfloat162_rn(v.x, v.y);
        return *reinterpret_cast<const uint32_t *>(&bits);
    }
};

// A sorted run can cross a tile boundary. Start a new group there so
// every live route belongs to exactly one CTA, including singletons.
constexpr int Tokens = 8;
__device__ inline int GroupSize(const int32_t *slots, int start, int routes) {
    const int slot = slots[start];
    if (slot < 0 || (start % Tokens && slots[start - 1] == slot)) return 0;
    int end = start + 1;
    while (end % Tokens && end < routes && slots[end] == slot) ++end;
    return end - start;
}

__device__ inline void Mma(uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1, float *d) {
#if __CUDA_ARCH__ >= 800 && !defined(CUDA_NO_TENSOR_CORE)
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

template<int Splits>
__device__ __forceinline__ void Project(const uint8_t *matrix, int row, const __nv_bfloat16 *x,
        int inner, int outputs, int split, int part, float *accum) {
    for (int block = split; block < inner / 32; block += Splits) {
        FourPairs lo(matrix, row, block, part, inner, outputs);
        FourPairs hi(matrix, row + 8, block, part, inner, outputs);
        const auto b = *reinterpret_cast<const uint4 *>(x + block * 32 + part * 8);
        Mma(lo.get(0), hi.get(0), lo.get(1), hi.get(1), b.x, b.y, accum);
        Mma(lo.get(2), hi.get(2), lo.get(3), hi.get(3), b.z, b.w, accum);
    }
}

__device__ inline int Route(const int32_t *map, int index) {
    return map ? map[index] : index;
}
} // namespace batch_mma

// Four output fragments cover 32 gate and 32 up channels. Four independent
// K slices keep a whole FP8 activation block inside one CTA for its epilogue.
__global__ void GateMmaBatch(const __nv_bfloat16 *input, const int32_t *slots,
        const uint8_t *records, const float *scores, __nv_bfloat16 *activation,
        int hidden, int inter, size_t stride, float limit, int topk,
        const int32_t *routeMap, int routes, const float *siluTable = nullptr) {
#if __CUDA_ARCH__ >= 800 && !defined(CUDA_NO_TENSOR_CORE)
    using namespace batch_mma;
    const int selected = blockIdx.y;
    const int count = GroupSize(slots, selected, routes);
    if (!count) return;
    const uint8_t *record = records + size_t(slots[selected]) * stride;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int group = lane / 4, part = lane % 4;
    const int split = warp / 4, fragment = warp % 4;
    const int c = (fragment % 2) * 16 + group;
    const int col = blockIdx.x * 32 + c;
    const int weightRow = col + (fragment / 2) * inter;
    float accum[4] = {};
    const int route = Route(routeMap, selected + (group < count ? group : 0));
    const auto *x = input + size_t(route / topk) * hidden;
    Project<4>(record, weightRow, x, hidden, 2 * inter, split, part, accum);

    __shared__ float partial[4][2][Tokens][32];
    partial[split][fragment / 2][part * 2][c] = accum[0];
    partial[split][fragment / 2][part * 2 + 1][c] = accum[1];
    partial[split][fragment / 2][part * 2][c + 8] = accum[2];
    partial[split][fragment / 2][part * 2 + 1][c + 8] = accum[3];
    __syncthreads();
    if (warp < count) {
        float gate = 0, up = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            gate += partial[k][0][warp][lane];
            up += partial[k][1][warp][lane];
        }
        const int dst = Route(routeMap, selected + warp);
        const float value = ScoredGate(make_float2(gate, up), scores[dst], limit, siluTable);
        StoreGateBlock(value, activation, dst, inter, lane);
    }
#endif
}

__global__ void DownMmaBatch(const __nv_bfloat16 *activation, const int32_t *slots,
        const uint8_t *records, float *output, int hidden, int inter, size_t stride,
        size_t downOffset, const int32_t *routeMap, int routes) {
#if __CUDA_ARCH__ >= 800 && !defined(CUDA_NO_TENSOR_CORE)
    using namespace batch_mma;
    const int selected = blockIdx.y;
    const int count = GroupSize(slots, selected, routes);
    if (!count) return;
    const auto *matrix = records + size_t(slots[selected]) * stride + downOffset;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int group = lane / 4, part = lane % 4;
    const int col = blockIdx.x * 16 + group;
    float accum[4] = {};
    const int route = Route(routeMap, selected + (group < count ? group : 0));
    const auto *x = activation + size_t(route) * inter;
    Project<8>(matrix, col, x, inter, hidden, warp, part, accum);

    __shared__ float partial[8][Tokens][16];
    partial[warp][part * 2][group] = accum[0];
    partial[warp][part * 2 + 1][group] = accum[1];
    partial[warp][part * 2][group + 8] = accum[2];
    partial[warp][part * 2 + 1][group + 8] = accum[3];
    __syncthreads();
    const int token = threadIdx.x / 16, channel = threadIdx.x % 16;
    if (token < count) {
        float value = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) value += partial[k][token][channel];
        const int dst = Route(routeMap, selected + token);
        output[size_t(dst) * hidden + blockIdx.x * 16 + channel] = BFloat(value);
    }
#endif
}
} } }
