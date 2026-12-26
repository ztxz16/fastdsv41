#include "../fastllm-hybrid-prefill.cuh"
#include "devices/cuda/fastllm-cuda-hybrid-prefill.h"
#include <algorithm>
#include <cmath>
#include <cfloat>
#include <cstdint>
#include <climits>

namespace {
thread_local bool hybridPrefill = false;
// One stream-ordered panel per single-GPU forward. Retiring a panel on
// every GEMM can otherwise queue dozens of 128 MiB buffers behind the GPU.
thread_local void *prefillPanel = nullptr;
void ReleasePanel(void *ptr, cudaStream_t stream) {
    if (ptr && !FastllmCudaFreeAfterStream(ptr, stream))
        FastllmCudaFree(ptr);
}

// A conservative forward-error bound admits FP32 only when both BF16
// rounding boundaries are out of reach, including the final FP32 rounding.
// Cancellation, extreme exponents and boundary cases keep the FP64 path.
__global__ void HybridHcPostBounded(const __nv_bfloat16 *x, const __nv_bfloat16 *r, const float *p,
                                    const float *c, __nv_bfloat16 *out, int rows, int dim) {
    size_t at = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (at >= size_t(rows) * 4 * dim)
        return;
    int d = at % dim, target = (at / dim) % 4, row = at / (4 * dim);
    float xv = __bfloat162float(x[size_t(row) * dim + d]), pv = p[row * 4 + target];
    float rv[4], cv[4];
    float v = __fmul_rn(pv, xv), m = fabsf(v);
#pragma unroll
    for (int i = 0; i < 4; i++) {
        rv[i] = __bfloat162float(r[(size_t(row) * 4 + i) * dim + d]);
        cv[i] = c[row * 16 + i * 4 + target];
        v = __fmaf_rn(cv[i], rv[i], v);
        m = __fadd_rn(m, fabsf(__fmul_rn(cv[i], rv[i])));
    }
    auto rounded = __float2bfloat16_rn(v);
    unsigned bits = __bfloat16_as_ushort(rounded) & 0x7fff;
    float av = fabsf(v), bound = __fmaf_rn(m, 16.f * FLT_EPSILON, 16.f * FLT_MIN);
    bool safe = isfinite(m) && isfinite(v) && bits > 0 && bits < 0x7f7f;
    if (safe) {
        float center = __uint_as_float(bits << 16), prev = __uint_as_float((bits - 1) << 16),
              next = __uint_as_float((bits + 1) << 16);
        float low = center + (prev - center) * .5f, high = center + (next - center) * .5f;
        safe = av > low + bound && av < high - bound;
    }
    if (!safe) {
        double exact = double(pv) * xv;
#pragma unroll
        for (int i = 0; i < 4; i++)
            exact += double(cv[i]) * rv[i];
        rounded = __float2bfloat16_rn(float(exact));
    }
    out[at] = rounded;
}

union alignas(16) Bf16Vector {
    uint4 raw;
    __nv_bfloat16 values[8];
};
union alignas(16) HalfVector {
    uint4 raw;
    half values[8];
};

// A power-of-two scale preserves BF16 operands exactly when they fit FP16.
// Check every element, including subnormals, instead of assuming a safe range.
__global__ void PackHybridBf16(const __nv_bfloat16 *input, half *output, int *exponents, int *unsafe,
                               int columns, int inputStride) {
    const int row = blockIdx.x, tid = threadIdx.x;
    __shared__ float maxima[128];
    __shared__ int exponent;
    float maximum = 0;
    bool valid = true;
    for (int col = tid * 8; col < columns; col += 1024) {
        Bf16Vector value;
        value.raw = *reinterpret_cast<const uint4 *>(input + size_t(row) * inputStride + col);
        for (int j = 0; j < 8; ++j) {
            const float x = __bfloat162float(value.values[j]);
            maximum = fmaxf(maximum, fabsf(x));
            valid = valid && isfinite(x);
        }
    }
    maxima[tid] = maximum;
    __syncthreads();
    for (int step = 64; step; step >>= 1) {
        if (tid < step)
            maxima[tid] = fmaxf(maxima[tid], maxima[tid + step]);
        __syncthreads();
    }
    if (tid == 0) {
        exponent = max(-32, min(32, 14 - (maxima[0] > 0 ? ilogbf(maxima[0]) : 0)));
        exponents[row] = exponent;
    }
    __syncthreads();
    const float scale = ldexpf(1.f, exponent);
    for (int col = tid * 8; col < columns; col += 1024) {
        Bf16Vector value;
        HalfVector packed;
        value.raw = *reinterpret_cast<const uint4 *>(input + size_t(row) * inputStride + col);
        for (int j = 0; j < 8; ++j) {
            const float original = __bfloat162float(value.values[j]);
            const float x = original * scale;
            packed.values[j] = __float2half_rn(x);
            // Downscaling a wide-exponent BF16 row may already underflow in
            // FP32. Comparing only FP16 against that zero would miss the loss.
            valid = valid && isfinite(x) && __half2float(packed.values[j]) == x &&
                (original == 0.f || x != 0.f);
        }
        *reinterpret_cast<uint4 *>(output + size_t(row) * columns + col) = packed.raw;
    }
    if (!valid)
        atomicExch(unsafe ? unsafe : exponents + row, unsafe ? 1 : INT_MIN);
}

__global__ void FinishHybridBf16(const float *input, __nv_bfloat16 *output, const int *inputExponents,
                                 const int *weightExponents, int rows, int width, int stride,
                                 const __nv_bfloat16 *x, const __nv_bfloat16 *w, int columns, int inputStride) {
    const size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (i < size_t(rows) * width) {
        const int row = i / width, col = i % width;
        const int xe = inputExponents[row], we = weightExponents[col];
        float result;
        if (xe == INT_MIN || we == INT_MIN) {
            // A dot with an unrepresentable operand is recomputed from the
            // original BF16 vectors, in exactly the scalar fallback's order.
            result = 0.f;
            for (int k = 0; k < columns; ++k)
                result = __fmaf_rn(__bfloat162float(x[size_t(row) * inputStride + k]),
                                   __bfloat162float(w[size_t(col) * columns + k]), result);
        } else {
            result = ldexpf(input[i], -xe - we);
        }
        output[size_t(row) * stride + col] = __float2bfloat16_rn(result);
    }
}
// Volta and Turing have no native BF16 tensor cores. A full-range fallback must also
// work in capture, on strided output slices and when the FP16 packing
// check fails after some panels have already been written.
__global__ void Bf16FloatGemm(const __nv_bfloat16 *input, const __nv_bfloat16 *weight,
                              __nv_bfloat16 *output, int rows, int columns, int width,
                              int inputStride, int outputStride) {
    __shared__ float x[64][17], w[16][65];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int first = blockIdx.x * 64;
    for (int base = blockIdx.y * 64; base < rows; base += gridDim.y * 64) {
        float sum[4][4] = {};
        for (int start = 0; start < columns; start += 16) {
            const int k = start + tx;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = ty + i * 16;
                x[r][tx] = base + r < rows && k < columns
                    ? __bfloat162float(input[size_t(base + r) * inputStride + k]) : 0.f;
                w[tx][r] = first + r < width && k < columns
                    ? __bfloat162float(weight[size_t(first + r) * columns + k]) : 0.f;
            }
            __syncthreads();
#pragma unroll
            for (int d = 0; d < 16; ++d) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        sum[i][j] = __fmaf_rn(x[ty + i * 16][d], w[d][tx + j * 16], sum[i][j]);
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = base + ty + i * 16;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = first + tx + j * 16;
                if (r < rows && c < width)
                    output[size_t(r) * outputStride + c] = __float2bfloat16_rn(sum[i][j]);
            }
        }
    }
}

bool TryPackedGemm(const __nv_bfloat16 *input, const __nv_bfloat16 *weight, __nv_bfloat16 *output,
                   int rows, int columns, int width, int outputStride, int inputStride,
                   cublasHandle_t handle, cudaStream_t stream) {
    // On Volta grouped INT8 MMA is unavailable. Even short expert panels
    // benefit from exact packing; keep tiny decode rows on the scalar path.
    const bool volta = FastllmCudaRuntimeArch() == 70;
    const int minRows = volta ? 16 : 128;
    if (rows < minRows || columns < 128 || width < 128 || columns % 8 || width % 8 || inputStride % 8 ||
        (reinterpret_cast<uintptr_t>(input) % alignof(uint4)) ||
        (reinterpret_cast<uintptr_t>(weight) % alignof(uint4)))
        return false;
    cublasPointerMode_t pointerMode;
    if (cublasGetPointerMode(handle, &pointerMode) != CUBLAS_STATUS_SUCCESS ||
        pointerMode != CUBLAS_POINTER_MODE_HOST)
        return false;
    cudaStreamCaptureStatus capture;
    if (cudaStreamIsCapturing(stream, &capture) != cudaSuccess || capture != cudaStreamCaptureStatusNone)
        return false;

    constexpr size_t budget = 128ull * 1024 * 1024;
    // Tile M as well as N: a long prompt can exceed the entire arena before
    // even one output column fits. Keep K intact and reuse one allocation.
    const size_t packedRow = size_t(columns) * sizeof(half) + sizeof(int);
    int tileRows = std::min(rows, 4096);
    int chunk = 0;
    for (; tileRows >= minRows; tileRows /= 2) {
        const size_t inputBytes = tileRows * packedRow + sizeof(int);
        if (inputBytes >= budget) continue;
        const size_t panel = (budget - inputBytes) / (packedRow + tileRows * sizeof(float));
        chunk = std::min({volta ? 8192 : 4096, width, int(panel / 8 * 8)});
        if (chunk >= 128) break;
    }
    if (chunk < 128) return false;
    const size_t bytes =
        (tileRows + chunk) * packedRow + size_t(tileRows) * chunk * sizeof(float) + sizeof(int);
    const bool reuse = volta && hybridPrefill && stream == cudaStreamPerThread &&
        FastllmCudaGetDeviceCount() == 1;
    if (reuse && !prefillPanel &&
        FastllmCudaTryMalloc(&prefillPanel, budget) == FASTLLM_CUDA_TRY_MALLOC_ERROR)
        return false;
    struct Scratch {
        void *ptr;
        cudaStream_t stream;
        ~Scratch() { ReleasePanel(ptr, stream); }
    } scratch{nullptr, stream};
    void *allocation = reuse ? prefillPanel : nullptr;
    if (!allocation) {
        if (FastllmCudaTryMalloc(&scratch.ptr, bytes) != FASTLLM_CUDA_TRY_MALLOC_SUCCESS)
            return false;
        allocation = scratch.ptr;
    }
    auto *x = static_cast<half *>(allocation);
    auto *w = x + size_t(tileRows) * columns;
    auto *y = reinterpret_cast<float *>(w + size_t(chunk) * columns);
    auto *xe = reinterpret_cast<int *>(y + size_t(tileRows) * chunk);
    auto *we = xe + tileRows;
    // A host flag readback per expert serializes the weight-transfer stream.
    // Volta marks individual vectors in the exponent arrays instead.
    int *unsafe = volta ? nullptr : we + chunk;
    if (unsafe) FastllmCudaHybridCheck(cudaMemsetAsync(unsafe, 0, sizeof(int), stream));
    for (int row = 0; row < rows; row += tileRows) {
        const int m = std::min(tileRows, rows - row);
        PackHybridBf16<<<m, 128, 0, stream>>>(input + size_t(row) * inputStride, x, xe, unsafe, columns, inputStride);
        for (int first = 0; first < width; first += chunk) {
            const int count = std::min(chunk, width - first);
            if (!row || chunk < width)
                PackHybridBf16<<<count, 128, 0, stream>>>(weight + size_t(first) * columns, w, we, unsafe, columns, columns);
            if (unsafe) {
                int invalid = 0;
                FastllmCudaHybridCheck(cudaMemcpyAsync(&invalid, unsafe, sizeof(int), cudaMemcpyDeviceToHost, stream));
                FastllmCudaHybridCheck(cudaStreamSynchronize(stream));
                if (invalid) return false;
            }
            const float one = 1, zero = 0;
            const auto status = cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, count, m, columns, &one, w,
                                             CUDA_R_16F, columns, x, CUDA_R_16F, columns, &zero, y, CUDA_R_32F,
                                             count, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (status != CUBLAS_STATUS_SUCCESS) return false;
            FinishHybridBf16<<<(size_t(m) * count + 255) / 256, 256, 0, stream>>>(
                y, output + size_t(row) * outputStride + first, xe, we, m, count, outputStride,
                input + size_t(row) * inputStride, weight + size_t(first) * columns, columns, inputStride);
            FastllmCudaHybridCheck(cudaGetLastError());
        }
    }
    return true;
}

} // namespace

bool FastllmCudaSetHybridPrefill(bool enabled) {
    const bool previous = hybridPrefill;
    if (prefillPanel && previous && !enabled) {
        ReleasePanel(prefillPanel, cudaStreamPerThread);
        prefillPanel = nullptr;
    }
    hybridPrefill = enabled;
    return previous;
}

bool FastllmCudaHybridBf16Gemm(const __nv_bfloat16 *input, const __nv_bfloat16 *weight, __nv_bfloat16 *output,
                               int rows, int columns, int width, int outputStride, void *rawHandle,
                               int inputStride) {
    const auto handle = static_cast<cublasHandle_t>(rawHandle);
    if (!inputStride) inputStride = columns;
    if (!FastllmCudaHybridNeedsFp16() || !input || !weight || !output || !handle ||
        rows <= 0 || columns <= 0 || width <= 0 || outputStride < width || inputStride < columns)
        return false;
    cudaStream_t stream;
    if (cublasGetStream(handle, &stream) != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("Hybrid BF16 GEMM: invalid cuBLAS stream");
    if (!TryPackedGemm(input, weight, output, rows, columns, width, outputStride, inputStride, handle, stream)) {
        dim3 grid((width + 63) / 64, std::min(65535, (rows + 63) / 64));
        Bf16FloatGemm<<<grid, dim3(16, 16), 0, stream>>>(
            input, weight, output, rows, columns, width, inputStride, outputStride);
        FastllmCudaHybridCheck(cudaGetLastError());
    }
    return true;
}

bool FastllmCudaHybridHcPost(const fastllm::Data &input, const fastllm::Data &residual, const float *post,
                             const float *comb, fastllm::Data &output, int tokens, int hcMult, int dim) {
    if (!hybridPrefill || tokens < 1024 || hcMult != 4 || dim <= 0 || input.dataType != fastllm::BFLOAT16 ||
        residual.dataType != fastllm::BFLOAT16 || output.dataType != fastllm::BFLOAT16 ||
        !FastllmCudaHybridNeedsFp16())
        return false;
    HybridHcPostBounded<<<(size_t(tokens) * 4 * dim + 255) / 256, 256, 0, cudaStreamPerThread>>>(
        static_cast<const __nv_bfloat16 *>(input.cudaData),
        static_cast<const __nv_bfloat16 *>(residual.cudaData), post, comb,
        static_cast<__nv_bfloat16 *>(output.cudaData), tokens, dim);
    FastllmCudaHybridCheck(cudaGetLastError());
    return true;
}
