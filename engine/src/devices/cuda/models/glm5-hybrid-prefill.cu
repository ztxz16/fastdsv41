#include <cuda_fp16.h>
#include <mma.h>
#include <cstdint>
#include "../fastllm-hybrid-prefill.cuh"
#include <algorithm>
#include <cmath>
#include <mutex>
#include <map>

namespace {
// SM7x sparse prefill. BF16 operands are packed losslessly, with FP32
// dot products and a three-component FP16 probability expansion plus residual.
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ != 700
__device__ __forceinline__ void GlmMma1688(float *d, uint32_t a0, uint32_t a1, uint32_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(b));
#endif
}
__device__ __forceinline__ uint32_t GlmHalfPair(const half *x) {
    return *reinterpret_cast<const uint32_t *>(x);
}
__device__ __forceinline__ uint32_t GlmHalfPair(half a, half b) {
    return uint32_t(__half_as_ushort(a)) | (uint32_t(__half_as_ushort(b)) << 16);
}
#endif
__global__ void GlmPackVectors(const __nv_bfloat16 *x, half *out, int *exponents, int *bad,
                              const float *sink = nullptr, int heads = 0, int *fallbackRows = nullptr) {
    const int v = blockIdx.x, tid = threadIdx.x;
    if (v == 0 && sink && tid < heads && !isfinite(sink[tid])) atomicExch(bad, 1);
    __shared__ float maxima[4];
    __shared__ int exponent;
    float m = 0;
    bool valid = true;
    for (int d = tid; d < 512; d += 128) {
        float f = __bfloat162float(x[size_t(v) * 512 + d]);
        m = fmaxf(m, fabsf(f));
        valid = valid && isfinite(f);
    }
    for (int step = 16; step; step >>= 1)
        m = fmaxf(m, __shfl_down_sync(0xffffffff, m, step));
    if ((tid & 31) == 0)
        maxima[tid / 32] = m;
    __syncthreads();
    if (tid == 0) {
        float peak = fmaxf(fmaxf(maxima[0], maxima[1]), fmaxf(maxima[2], maxima[3]));
        int e = 14 - (peak > 0 ? ilogbf(peak) : 0);
        exponent = max(0, min(32, e));
        exponents[v] = exponent;
    }
    __syncthreads();
    for (int d = tid; d < 512; d += 128) {
        float f = ldexpf(__bfloat162float(x[size_t(v) * 512 + d]), exponent);
        half h = __float2half_rn(f);
        out[size_t(v) * 512 + d] = h;
        valid = valid && isfinite(f) && __half2float(h) == f;
    }
    if (!valid)
        atomicExch(fallbackRows ? fallbackRows + v / heads : bad, 1);
}
constexpr int GlmPrefillSharedBytes(int splits) {
    return (32 * 520 + 16 * 520 + 3 * 32 * 24) * 2 + (splits * 32 * 16 + 32 * 24 + 32 * 3) * 4 + 16 * 2 * 4;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
// WMMA fragment layout is opaque on Volta. Publish each warp's 16x16 tile
// through aligned shared memory before applying per-head scales/rounding.
namespace wm = nvcuda::wmma;
using GlmAcc = wm::fragment<wm::accumulator, 16, 16, 16, float>;
using GlmA = wm::fragment<wm::matrix_a, 16, 16, 16, half, wm::row_major>;
__device__ __forceinline__ void GlmVoltaQK(const half *queries, const half *keys, float *score,
                                          int group, int split) {
    GlmAcc dots;
    wm::fill_fragment(dots, 0.f);
#pragma unroll
    for (int k = 0; k < 128; k += 16) {
        GlmA a;
        wm::fragment<wm::matrix_b, 16, 16, 16, half, wm::col_major> b;
        wm::load_matrix_sync(a, queries + group * 16 * 520 + split * 128 + k, 520);
        wm::load_matrix_sync(b, keys + split * 128 + k, 520);
        wm::mma_sync(dots, a, b, dots);
    }
    wm::store_matrix_sync(score + (split * 2 + group) * 256, dots, 16, wm::mem_row_major);
}

// The score planes are dead after softmax. Reuse them for one PV tile
// per warp; no output fragments or full-sized partials spill to global memory.
__device__ __forceinline__ void GlmVoltaPV(const half *prob, const half *keys, const float *residual,
                                          const float *alpha, float *tile, float *out,
                                          int group, int column, int lane) {
    GlmA a[3];
#pragma unroll
    for (int j = 0; j < 3; ++j)
        wm::load_matrix_sync(a[j], prob + (j * 32 + group * 16) * 24, 24);
    const int h = group * 16 + lane / 16;
    bool nonzero = false;
#pragma unroll
    for (int r = 0; r < 8; ++r)
        nonzero |= residual[(h + 2 * r) * 24 + lane % 16] != 0.f;
    const bool adjust = __any_sync(0xffffffff, nonzero);
#pragma unroll
    for (int n = 0; n < 8; ++n) {
        wm::fragment<wm::matrix_b, 16, 16, 16, half, wm::row_major> b;
        wm::load_matrix_sync(b, keys + column + n * 16, 520);
        GlmAcc v[3];
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            wm::fill_fragment(v[j], 0.f);
            wm::mma_sync(v[j], a[j], b, v[j]);
        }
#pragma unroll
        for (int j = 0; j < GlmAcc::num_elements; ++j)
            v[0].x[j] += (v[1].x[j] + v[2].x[j] * (1.f / 2048.f)) * (1.f / 2048.f);
        wm::store_matrix_sync(tile, v[0], 16, wm::mem_row_major);
        __syncwarp();
#pragma unroll
        for (int r = 0; r < 8; ++r)
            out[n * 8 + r] = out[n * 8 + r] * alpha[h + r * 2] + tile[lane + r * 32];
        __syncwarp();
        if (adjust) {
#pragma unroll 1
            for (int k = 0; k < 16; ++k) {
                const float x = __half2float(keys[k * 520 + column + n * 16 + lane % 16]);
#pragma unroll
                for (int r = 0; r < 8; ++r)
                    out[n * 8 + r] = fmaf(residual[(h + r * 2) * 24 + k], x, out[n * 8 + r]);
            }
        }
    }
}
#endif
__global__ void __launch_bounds__(256)
    GlmPrefillAttention(const half *q, const half *kv, const int *qexp, const int *kexp, const int *indices,
                        int count, int cap, int heads, float scale, __nv_bfloat16 *out,
                        const float *sink, const int *fallbackRows) {
    if (fallbackRows && fallbackRows[blockIdx.y]) return;
    extern __shared__ __align__(32) unsigned char bytes[];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    constexpr int splits = 4;
#else
    constexpr int splits = 2;
#endif
    half *queries = reinterpret_cast<half *>(bytes);
    half *keys = queries + 32 * 520;
    half *prob = keys + 16 * 520;
    float *score = reinterpret_cast<float *>(prob + 3 * 32 * 24);
    float *residual = score + splits * 32 * 16;
    float *state = residual + 32 * 24;
    int *ids = reinterpret_cast<int *>(state + 32 * 3);
    int *exps = ids + 16;
    const int token = blockIdx.y, head = blockIdx.x * 32, tid = threadIdx.x, warp = tid / 32, lane = tid % 32,
              hg = warp / 4, vg = warp % 4;
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ != 700
    const int g = lane / 4, t = lane % 4;
#endif
    indices += size_t(token) * count;
    q += size_t(token) * heads * 512;
    qexp += size_t(token) * heads;
    for (int i = tid; i < 32 * 64; i += 256)
        *reinterpret_cast<uint4 *>(queries + i / 64 * 520 + (i % 64) * 8) =
            *reinterpret_cast<const uint4 *>(q + size_t(head + i / 64) * 512 + (i % 64) * 8);
    const int queryExponent = qexp[head + tid / 8];
    if (tid < 32) {
        state[tid] = sink ? sink[head + tid] : -INFINITY;
        state[32 + tid] = sink ? 1.f : 0.f;
        state[64 + tid] = 0.f;
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    float acc[64] = {};
#else
    float acc[16][4] = {};
#endif
    uint4 staged[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
        int i = tid + j * 256, c = i / 64, id = c < count ? indices[c] : -1;
        staged[j] = id >= 0 && id < cap
                        ? *reinterpret_cast<const uint4 *>(kv + size_t(id) * 512 + (i % 64) * 8)
                        : make_uint4(0, 0, 0, 0);
    }
    __syncthreads();
    for (int base = 0; base < count; base += 16) {
        if (tid < 16) {
            int id = base + tid < count ? indices[base + tid] : -1;
            ids[tid] = id >= 0 && id < cap ? id : -1;
            exps[tid] = id >= 0 && id < cap ? kexp[id] : 0;
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 4; j++) {
            int i = tid + j * 256;
            *reinterpret_cast<uint4 *>(keys + i / 64 * 520 + (i % 64) * 8) = staged[j];
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 4; j++) {
            int i = tid + j * 256, c = base + 16 + i / 64, id = c < count ? indices[c] : -1;
            staged[j] = id >= 0 && id < cap
                            ? *reinterpret_cast<const uint4 *>(kv + size_t(id) * 512 + (i % 64) * 8)
                            : make_uint4(0, 0, 0, 0);
        }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
        GlmVoltaQK(queries, keys, score, hg, vg);
#else
        float dots[4] = {};
        const int split = warp % 2, cgroup = (warp / 2) % 2;
#pragma unroll
        for (int k = 0; k < 32; k++) {
            int d = split * 256 + k * 8 + t * 2;
            uint32_t a0 = GlmHalfPair(queries + (hg * 16 + g) * 520 + d),
                     a1 = GlmHalfPair(queries + (hg * 16 + g + 8) * 520 + d);
            uint32_t b = GlmHalfPair(keys + (cgroup * 8 + g) * 520 + d);
            GlmMma1688(dots, a0, a1, b);
        }
#pragma unroll
        for (int z = 0; z < 4; z++)
            score[split * 32 * 16 + (hg * 16 + g + (z / 2) * 8) * 16 + cgroup * 8 + t * 2 + z % 2] = dots[z];
#endif
        __syncthreads();
        // Eight threads per head maintain its online softmax state.
        int h = tid / 8, c0 = tid % 8;
        float m = -INFINITY;
        float values[2];
#pragma unroll
        for (int j = 0; j < 2; j++) {
            int c = c0 + j * 8;
            const int at = h * 16 + c;
            float dot = score[at] + score[32 * 16 + at];
            if constexpr (splits == 4) dot += score[64 * 16 + at] + score[96 * 16 + at];
            float v = ids[c] >= 0 ? ldexpf(dot, -queryExponent - exps[c]) * scale : -INFINITY;
            values[j] = v;
            m = fmaxf(m, v);
        }
        m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 4));
        m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 2));
        m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 1));
        float maximum = fmaxf(state[h], m), alpha = isfinite(state[h]) ? __expf(state[h] - maximum) : 0.f,
              sum = 0;
#pragma unroll
        for (int j = 0; j < 2; j++) {
            int c = c0 + j * 8;
            float p = isfinite(values[j]) ? __expf(values[j] - maximum) : 0.f;
            sum += p;
            float x = ldexpf(p, 10 - exps[c]);
            half a = __float2half_rn(x);
            float r = (x - __half2float(a)) * 2048.f;
            half b = __float2half_rn(r);
            float rr = (r - __half2float(b)) * 2048.f;
            half tail = __float2half_rn(rr);
            prob[h * 24 + c] = a;
            prob[32 * 24 + h * 24 + c] = b;
            prob[64 * 24 + h * 24 + c] = tail;
            residual[h * 24 + c] = (rr - __half2float(tail)) * (1.f / 4194304.f);
        }
        sum += __shfl_xor_sync(0xffffffff, sum, 4);
        sum += __shfl_xor_sync(0xffffffff, sum, 2);
        sum += __shfl_xor_sync(0xffffffff, sum, 1);
        if (c0 == 0) {
            state[h] = maximum;
            state[32 + h] = state[32 + h] * alpha + sum;
            state[64 + h] = alpha;
        }
        __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
        GlmVoltaPV(prob, keys, residual, state + 64, score + warp * 256, acc, hg, vg * 128, lane);
#else
#pragma unroll
        for (int n = 0; n < 16; n++)
            for (int z = 0; z < 4; z++)
                acc[n][z] *= state[64 + hg * 16 + g + (z / 2) * 8];
        uint32_t a0[2][3], a1[2][3];
#pragma unroll
        for (int k = 0; k < 2; k++)
            for (int p = 0; p < 3; p++) {
                a0[k][p] = GlmHalfPair(prob + p * 32 * 24 + (hg * 16 + g) * 24 + k * 8 + t * 2);
                a1[k][p] = GlmHalfPair(prob + p * 32 * 24 + (hg * 16 + g + 8) * 24 + k * 8 + t * 2);
            }
#pragma unroll
        for (int n = 0; n < 16; n++) {
            float correction[4] = {}, tail[4] = {};
#pragma unroll
            for (int k = 0; k < 2; k++) {
                int d = vg * 128 + n * 8 + g;
                uint32_t b =
                    GlmHalfPair(keys[(k * 8 + t * 2) * 520 + d], keys[(k * 8 + t * 2 + 1) * 520 + d]);
                GlmMma1688(acc[n], a0[k][0], a1[k][0], b);
                GlmMma1688(correction, a0[k][1], a1[k][1], b);
                GlmMma1688(tail, a0[k][2], a1[k][2], b);
            }
#pragma unroll
            for (int z = 0; z < 4; z++)
                acc[n][z] += (correction[z] + tail[z] * (1.f / 2048.f)) * (1.f / 2048.f);
        }
        // FP32 residuals also retain probabilities below the FP16 expansion range.
        for (int c = 0; c < 16; c++) {
            float r0 = residual[(hg * 16 + g) * 24 + c], r1 = residual[(hg * 16 + g + 8) * 24 + c];
            if (__any_sync(0xffffffff, r0 != 0.f || r1 != 0.f)) {
#pragma unroll
                for (int n = 0; n < 16; n++)
                    for (int z = 0; z < 4; z++)
                        acc[n][z] =
                            fmaf(z < 2 ? r0 : r1,
                                 __half2float(keys[c * 520 + vg * 128 + n * 8 + t * 2 + z % 2]), acc[n][z]);
            }
        }
#endif
        __syncthreads();
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
#pragma unroll
    for (int n = 0; n < 8; ++n)
        for (int r = 0; r < 8; ++r) {
            const int h = hg * 16 + lane / 16 + r * 2, d = vg * 128 + n * 16 + lane % 16;
            const float denominator = state[32 + h];
            out[(size_t(token) * heads + head + h) * 512 + d] =
                __float2bfloat16_rn(denominator > 0 ? acc[n * 8 + r] * (1.f / 1024.f) / denominator : 0.f);
        }
#else
#pragma unroll
    for (int n = 0; n < 16; n++)
        for (int z = 0; z < 4; z++) {
            int h = hg * 16 + g + (z / 2) * 8, d = vg * 128 + n * 8 + t * 2 + z % 2;
            float denominator = state[32 + h];
            out[(size_t(token) * heads + head + h) * 512 + d] =
                __float2bfloat16_rn(denominator > 0 ? acc[n][z] * (1.f / 1024.f) / denominator : 0.f);
        }
#endif
}

} // namespace

// Callers validate shapes, strides and devices. Input buffers must survive a
// late packing failure so the caller can recompute every row in fallback.
bool FastllmCudaSm7xPrefillAttention(const fastllm::Data &query, const fastllm::Data &latent,
                                    const fastllm::Data &indices, float scale, fastllm::Data &output,
                                    const fastllm::Data *sink, int *fallbackRows) {
    const int arch = FastllmCudaRuntimeArch();
    if ((arch != 70 && arch != 75) || query.dims[1] < 128 || !std::isfinite(scale) || scale <= 0 ||
        scale > 1)
        return false;
    if (output.cudaData) {
        const uintptr_t out = reinterpret_cast<uintptr_t>(output.cudaData);
        const size_t bytes = query.GetBytes();
        for (const fastllm::Data *input : {&query, &latent, &indices, sink}) {
            if (!input) continue;
            const uintptr_t src = reinterpret_cast<uintptr_t>(input->cudaData);
            if (src && (out <= src ? src - out < bytes : out - src < input->GetBytes()))
                return false;
        }
    }
    const auto stream = cudaStreamPerThread;
    cudaStreamCaptureStatus capture;
    if (cudaStreamIsCapturing(stream, &capture) != cudaSuccess || capture != cudaStreamCaptureStatusNone)
        return false;
    const int shared = GlmPrefillSharedBytes(arch == 70 ? 4 : 2);
    // The shared layout depends on the compiled image, not just the device.
    static std::mutex mutex;
    static std::map<int, bool> available;
    {
        std::lock_guard<std::mutex> guard(mutex);
        const int device = FastllmCudaGetDevice();
        auto it = available.find(device);
        if (it == available.end()) {
            cudaFuncAttributes attr{};
            const bool ready =
                cudaFuncGetAttributes(&attr, GlmPrefillAttention) == cudaSuccess &&
                (arch == 70 ? attr.ptxVersion == 70 : attr.ptxVersion >= 75) &&
                cudaFuncSetAttribute(GlmPrefillAttention, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     shared) == cudaSuccess;
            it = available.emplace(device, ready).first;
        }
        if (!it->second)
            return false;
    }
    const int rows = query.dims[1], heads = query.dims[2];
    const int capacity = latent.dims[1], count = indices.dims[2];
    // Amortize the host-side exactness check on long prompts without
    // increasing the scratch limit. Retry smaller tiles under pressure.
    int batch = 1024;
    void *allocation = nullptr;
    for (; batch >= 128; batch /= 2) {
        if (batch > rows) continue;
        const size_t bytes = (size_t(batch) * heads + capacity) * 1028 + sizeof(int);
        if (bytes <= 256ull * 1024 * 1024 &&
            FastllmCudaTryMalloc(&allocation, bytes) == FASTLLM_CUDA_TRY_MALLOC_SUCCESS)
            break;
    }
    if (batch < 128)
        return false;
    struct Scratch {
        void *ptr;
        ~Scratch() {
            if (!FastllmCudaFreeAfterCurrentThreadStream(ptr))
                FastllmCudaFree(ptr);
        }
    } scratch{allocation};
    auto *q = static_cast<half *>(allocation);
    auto *kv = q + size_t(batch) * heads * 512;
    auto *qe = reinterpret_cast<int *>(kv + size_t(capacity) * 512);
    auto *ke = qe + batch * heads, *unsafe = ke + capacity;
    FastllmCudaHybridCheck(cudaMemsetAsync(unsafe, 0, sizeof(int), stream));
    GlmPackVectors<<<capacity, 128, 0, stream>>>(static_cast<const __nv_bfloat16 *>(latent.cudaData), kv, ke,
                                                 unsafe,
                                                 sink ? static_cast<const float *>(sink->cudaData) : nullptr, heads);
    output.dataType = fastllm::BFLOAT16;
    output.UpdateUnitSize();
    output.Resize(query.dims);
    output.ToDevice(fastllm::DataDevice::CUDA, query.dataDeviceIds, false);
    output.Allocate(false);
    if (fallbackRows)
        FastllmCudaHybridCheck(cudaMemsetAsync(fallbackRows, 0, sizeof(int) * rows, stream));
    for (int first = 0; first < rows; first += batch) {
        int *mask = fallbackRows ? fallbackRows + first : nullptr;
        const int n = std::min(batch, rows - first);
        GlmPackVectors<<<n * heads, 128, 0, stream>>>(static_cast<const __nv_bfloat16 *>(query.cudaData) +
                                                          size_t(first) * heads * 512,
                                                      q, qe, unsafe, nullptr, heads, mask);
        // With a per-row fallback the shared KV and sink are the only
        // global checks. Later query tiles stay entirely on the stream.
        if (!mask || !first) {
            int invalid = 0;
            FastllmCudaHybridCheck(
                cudaMemcpyAsync(&invalid, unsafe, sizeof(int), cudaMemcpyDeviceToHost, stream));
            FastllmCudaHybridCheck(cudaStreamSynchronize(stream));
            if (invalid)
                return false;
        }
        GlmPrefillAttention<<<dim3(heads / 32, n), 256, shared, stream>>>(
            q, kv, qe, ke, static_cast<const int *>(indices.cudaData) + size_t(first) * count, count,
            capacity, heads, scale,
            static_cast<__nv_bfloat16 *>(output.cudaData) + size_t(first) * heads * 512,
            sink ? static_cast<const float *>(sink->cudaData) : nullptr, mask);
        FastllmCudaHybridCheck(cudaGetLastError());
    }
    return true;
}
