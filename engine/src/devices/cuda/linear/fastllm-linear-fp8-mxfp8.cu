/*
 * SM120 MXFP8 W8A8 linear.
 *
 * E4M3 weights retain exact UE8M0 scales per 1x32 or 32x32 block.
 * cuBLASLt and CUTLASS SM120 MXFP8 kernels consume row-major FP8 A,
 * column-major FP8 B, and the FlashInfer 128x4 swizzled E8M0 layout.  This
 * adapter keeps the checkpoint bytes untouched, expands the compact weight
 * scales once, and quantizes each BF16 activation block online.
 */

#include "fastllm-cuda.cuh"
#include "dsv41_io.h"
#include "devices/cuda/cudaworkspace.h"
#include "devices/cuda/fastllm-cuda-hybrid-output.h"
#include "devices/cuda/fastllm-cuda-graph-workspace.h"
#include "fastllm.h"
#include "devices/cuda/fastllm-draft-head.cuh"
#include "devices/cuda/fastllm-mxfp8-projection.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <climits>
#include <cstring>
#include <cstdlib>
#include <mutex>
#include <unordered_map>
#include <vector>

#if defined(FASTLLM_ENABLE_CUTLASS_FP8) && defined(FASTLLM_CUTLASS_FP8_ENABLE_SM120)

#include "fastllm-mxfp8-lt.cuh"
#include "deepseekv41-sm120-projection.cuh"
#include "fastllm-bf16-multirow.cuh"
#include "deepseekv41-sm120-pack.cuh"
#include "devices/cuda/fastllm-cuda-graph-api.cuh"
#include "fastllm-bf16-lt.cuh"

// FlashInfer uses this guard to expose the BF16 output specialization.
#ifndef ENABLE_BF16
#define ENABLE_BF16 1
#endif
#include "flashinfer/gemm/mxfp8_gemm_cutlass_template_sm120.h"

namespace flashinfer {
namespace gemm {

// Wide prefill and transposed-output narrow decode tiles.
INSTANTIATE_MXFP8_GEMM_KERNEL_LAUNCHER_SM120(__nv_bfloat16, 128, 128, 128, false)
INSTANTIATE_MXFP8_GEMM_KERNEL_LAUNCHER_SM120(__nv_bfloat16, 128, 32, 128, true)
INSTANTIATE_MXFP8_GEMM_KERNEL_LAUNCHER_SM120(float, 128, 128, 128, false)

}  // namespace gemm
}  // namespace flashinfer

namespace {

struct Mxfp8WeightCache {
    int device = -1;
    int rows = 0;
    int cols = 0;
    uint8_t *scales = nullptr;
    uint8_t *quant = nullptr;
    bool rejected = false;
};

struct Mxfp8WeightRegistry {
    std::mutex mutex;
    std::unordered_map<const fastllm::Data *, Mxfp8WeightCache> entries;
    std::atomic<size_t> count{0};
};

enum class WeightLayout { Exact, DraftHead, WoATiles, BlockPanels, Count };

// A lossless lookup must never reuse a lossy draft copy or a different MMA layout.
Mxfp8WeightRegistry &Mxfp8Registry(WeightLayout layout = WeightLayout::Exact) {
    static auto *registries = new Mxfp8WeightRegistry[static_cast<size_t>(WeightLayout::Count)];
    return registries[static_cast<size_t>(layout)];
}

bool Mxfp8EnvEnabled() {
    const char *value = std::getenv("FASTLLM_CUTLASS_MXFP8");
    if (value == nullptr || value[0] == '\0') return true;
    return value[0] != '0' && value[0] != 'n' && value[0] != 'N' &&
           value[0] != 'f' && value[0] != 'F';
}

bool Mxfp8Dense(const fastllm::Data &data) {
    if (data.strides.size() != data.dims.size()) return false;
    uint64_t stride = 1;
    for (int i = int(data.dims.size()) - 1; i >= 0; --i) {
        if (data.dims[i] <= 0 || data.strides[i] != stride) return false;
        stride *= data.dims[i];
    }
    return true;
}

bool Mxfp8Overlaps(const void *a, size_t aBytes, const void *b, size_t bBytes) {
    if (!a || !b || !aBytes || !bBytes) return false;
    const auto x = uintptr_t(a), y = uintptr_t(b);
    return x <= y ? y - x < aBytes : x - y < bBytes;
}

bool Mxfp8Overlaps(const fastllm::Data &a, const fastllm::Data &b) {
    return a.cudaData && b.cudaData && Mxfp8Overlaps(a.cudaData, a.GetBytes(), b.cudaData, b.GetBytes());
}

bool Mxfp8ScaleByte(float scale, uint8_t *encoded) {
    if (encoded == nullptr || !std::isfinite(scale) || scale <= 0.0f) return false;
    int exponent = 0;
    const float mantissa = std::frexp(scale, &exponent);
    // UE8M0 is an exact power of two.  Do not silently change a non-MXFP8
    // checkpoint into a different quantization scheme.
    if (mantissa != 0.5f || exponent < -126 || exponent > 128) return false;
    const int biased = exponent - 1 + 127;
    if (biased < 0 || biased > 254) return false;
    *encoded = static_cast<uint8_t>(biased);
    return true;
}

bool BuildMxfp8WeightScales(const fastllm::Data &weight, int rows, int cols,
                            std::vector<uint8_t> &swizzled) {
    if (rows <= 0 || cols <= 0 || rows % 32 != 0 || cols % 32 != 0 ||
        (weight.blockK != 1 && weight.blockK != 32) || weight.blockM != 32 ||
        weight.scales.size() != static_cast<size_t>(rows / weight.blockK) * (cols / 32)) {
        return false;
    }
    const int mTiles = (rows + 127) / 128;
    const int kTiles = (cols + 127) / 128;
    const size_t bytes = static_cast<size_t>(mTiles) * 128 * kTiles * 4;
    swizzled.assign(bytes, 0);
    std::vector<uint8_t> compact(weight.scales.size());
    for (size_t i = 0; i < compact.size(); ++i) {
        if (!Mxfp8ScaleByte(weight.scales[i], &compact[i])) return false;
    }

    const int scaleCols = cols / 32;
    for (int mt = 0; mt < mTiles; ++mt) {
        for (int kt = 0; kt < kTiles; ++kt) {
            for (int m4 = 0; m4 < 4; ++m4) {
                for (int m32 = 0; m32 < 32; ++m32) {
                    const int row = mt * 128 + m4 * 32 + m32;
                    for (int k4 = 0; k4 < 4; ++k4) {
                        const int scaleCol = kt * 4 + k4;
                        const size_t dst =
                            ((static_cast<size_t>(mt) * kTiles + kt) * 512 +
                             m32 * 16 + m4 * 4 + k4);
                        if (row < rows && scaleCol < scaleCols) {
                            swizzled[dst] = compact[(row / weight.blockK) * scaleCols + scaleCol];
                        }
                    }
                }
            }
        }
    }
    return true;
}

bool EnsureMxfp8WeightScales(const fastllm::Data &weight, int rows, int cols,
                             const uint8_t *&deviceScales) {
    const int device = FastllmCudaGetDevice();
    auto &registry = Mxfp8Registry();
    auto matches = [&](const Mxfp8WeightCache &entry) {
        return entry.device == device && entry.rows == rows && entry.cols == cols && entry.scales;
    };
    {
        std::lock_guard<std::mutex> lock(registry.mutex);
        auto cached = registry.entries.find(&weight);
        if (cached != registry.entries.end() && matches(cached->second)) {
            deviceScales = cached->second.scales;
            return true;
        }
    }

    // A capture may only consume an immutable scale layout prepared earlier.
    // Preparation itself is allowed to allocate and publish the cache entry.
    if (FastllmCudaGraphIsCapturingFast()) return false;
    std::vector<uint8_t> hostScales;
    if (!BuildMxfp8WeightScales(weight, rows, cols, hostScales)) return false;
    void *storage = nullptr;
    if (FastllmCudaTryDirectMalloc(&storage, hostScales.size()) != FASTLLM_CUDA_TRY_MALLOC_SUCCESS)
        return false;
    auto *allocated = static_cast<uint8_t *>(storage);
    FastllmCudaCopyFromHostToDevice(allocated, hostScales.data(), hostScales.size());
    if (FastllmCudaGetThreadError()) {
        FastllmCudaDirectFree(allocated);
        FastllmCudaClearThreadError();
        return false;
    }

    // CUDA allocation/copies can synchronize with peer collectives. Never hold
    // the cross-device registry lock while waiting for GPU work. If another
    // caller published first, keep its immutable buffer and discard our copy.
    Mxfp8WeightCache old;
    bool duplicate = false;
    {
        std::lock_guard<std::mutex> lock(registry.mutex);
        auto cached = registry.entries.find(&weight);
        if (cached != registry.entries.end() && matches(cached->second)) {
            deviceScales = cached->second.scales;
            duplicate = true;
        } else {
            if (cached != registry.entries.end()) old = cached->second;
            registry.entries[&weight] = {device, rows, cols, allocated};
            registry.count.store(registry.entries.size(), std::memory_order_release);
            deviceScales = allocated;
        }
    }
    if (duplicate) FastllmCudaDirectFree(allocated);
    if (old.scales != nullptr) {
        const int previous = FastllmCudaGetDevice();
        FastllmCudaSetDevice(old.device);
        FastllmCudaDirectFree(old.quant ? old.quant : old.scales);
        FastllmCudaSetDevice(previous);
    }
    return true;
}

// Four lanes cover a block-32 scale; each lane loads/stores eight values.
// This avoids millions of tiny CTAs for a 16K WoA input, and emits the
// CUTLASS scale swizzle directly. Interleaved groups become batched operands.
template <bool Interleaved = false>
__global__ void QuantizeToMxfp8Kernel(const __nv_bfloat16 *__restrict__ input,
        uint8_t *__restrict__ quant, uint8_t *__restrict__ scales,
        int rows, int cols, int groups, size_t scaleStride, int *inexact = nullptr) {
    const int lane = threadIdx.x & 3;
    const int task = blockIdx.x * 64 + threadIdx.x / 4;
    const int blocks = cols / 32, kTiles = (cols + 127) / 128;
    if (task >= rows * groups * blocks) return;
    const int block = task % blocks, row = (task / blocks) % rows;
    const int group = task / (blocks * rows);
    const size_t dst = ((size_t)group * rows + row) * cols + block * 32 + lane * 8;
    const size_t src = Interleaved ?
        ((size_t)row * groups + group) * cols + block * 32 + lane * 8 : dst;
    uint4 packed = *reinterpret_cast<const uint4 *>(input + src);
    const auto *values = reinterpret_cast<const __nv_bfloat16 *>(&packed);
    float value[8], maximum = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        value[i] = __bfloat162float(values[i]);
        maximum = fmaxf(maximum, fabsf(value[i]));
    }
    // Each four-lane subgroup is either entirely active or entirely out of range.
    const unsigned active = __activemask();
    maximum = fmaxf(maximum, __shfl_xor_sync(active, maximum, 2, 4));
    maximum = fmaxf(maximum, __shfl_xor_sync(active, maximum, 1, 4));
    int biased = int(ceilf(log2f(fmaxf(maximum, 1e-4f) / 448.f))) + 127;
    biased = max(0, min(254, biased));
    const float scale = ldexpf(1.f, biased - 127);
    __nv_fp8x4_e4m3 lo(make_float4(value[0]/scale,value[1]/scale,value[2]/scale,value[3]/scale));
    __nv_fp8x4_e4m3 hi(make_float4(value[4]/scale,value[5]/scale,value[6]/scale,value[7]/scale));
    *reinterpret_cast<uint2 *>(quant + dst) = make_uint2(lo.__x,hi.__x);
    if (inexact) {
        uint2 encoded = make_uint2(lo.__x,hi.__x);
        const uint8_t *codes = reinterpret_cast<const uint8_t *>(&encoded);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            __nv_fp8_e4m3 q; q.__x = codes[i];
            if (float(q) * scale != value[i]) atomicExch(inexact, 1);
        }
    }
    if (lane == 0) {
        const size_t sf = group * scaleStride + ((size_t)(row / 128) * kTiles + block / 4) * 512 +
                          (row % 32) * 16 + ((row % 128) / 32) * 4 + block % 4;
        scales[sf] = uint8_t(biased);
    }
}

bool EnsureMxfp8Weight(const fastllm::Data &weight, int rows, int cols,
                       const uint8_t *&quant, const uint8_t *&scales, WeightLayout layout = WeightLayout::Exact) {
    const int device = FastllmCudaGetDevice();
    const bool woaLayout = layout == WeightLayout::WoATiles, allowLossy = layout == WeightLayout::DraftHead;
    auto &registry = Mxfp8Registry(layout);
    auto ready = [&](const Mxfp8WeightCache &entry) {
        return entry.device == device && entry.rows == rows && entry.cols == cols && (entry.quant || entry.rejected);
    };
    {
        std::lock_guard<std::mutex> lock(registry.mutex);
        auto it = registry.entries.find(&weight);
        if (it != registry.entries.end() && ready(it->second)) {
            quant = it->second.quant;
            scales = it->second.scales;
            return !it->second.rejected;
        }
    }
    // Graphs may reuse a fully initialized immutable weight, never allocate
    // or synchronize a new conversion during capture.
    if (FastllmCudaGraphIsCapturingFast()) return false;
    const size_t quantBytes = (size_t)rows * cols;
    const size_t scaleBytes = woaLayout
        ? ((size_t(rows / 16) * (cols / 32) + 3) & ~size_t(3))
        : size_t((rows + 127) / 128) * ((cols + 127) / 128) * 512;
    const size_t total = quantBytes + scaleBytes + (allowLossy ? 0 : sizeof(int));
    size_t freeBytes = 0, deviceBytes = 0;
    if (cudaMemGetInfo(&freeBytes, &deviceBytes) != cudaSuccess || freeBytes < total + (512u << 20))
        return false;
    void *storage = nullptr;
    if (FastllmCudaTryDirectMalloc(&storage, total) != FASTLLM_CUDA_TRY_MALLOC_SUCCESS) return false;
    auto *allocation = static_cast<uint8_t *>(storage);
    auto *flag = allowLossy ? nullptr : reinterpret_cast<int *>(allocation + quantBytes + scaleBytes);
    cudaStream_t stream = cudaStreamPerThread;
    cudaMemsetAsync(allocation + quantBytes, 0, total - quantBytes, stream);
    if (woaLayout) {
        v41_mxfp8::PackWoA<<<dim3(cols / 32, rows / 16), 64, 0, stream>>>(
            static_cast<const __nv_bfloat16 *>(weight.cudaData), reinterpret_cast<uint2 *>(allocation),
            allocation + quantBytes, cols, flag);
    } else {
        QuantizeToMxfp8Kernel<<<(rows * (cols / 32) + 63) / 64, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16 *>(weight.cudaData), allocation, allocation + quantBytes,
            rows, cols, 1, scaleBytes, flag);
    }
    int inexact = allowLossy ? 0 : 1;
    cudaError_t status = cudaGetLastError();
    if (status == cudaSuccess && !allowLossy)
        status = cudaMemcpyAsync(&inexact, flag, sizeof(int), cudaMemcpyDeviceToHost, stream);
    if (status == cudaSuccess) status = cudaStreamSynchronize(stream);
    if (status != cudaSuccess) { FastllmCudaDirectFree(allocation); cudaGetLastError(); return false; }
    // Allocation and synchronization must not hold a lock shared with peer ranks.
    Mxfp8WeightCache old;
    {
        std::lock_guard<std::mutex> lock(registry.mutex);
        auto &entry = registry.entries[&weight];
        registry.count.store(registry.entries.size(), std::memory_order_release);
        if (!ready(entry)) {
            old = entry;
            entry = {device, rows, cols, nullptr, nullptr, inexact != 0};
            if (!inexact) {
                entry.quant = allocation;
                entry.scales = allocation + quantBytes;
                allocation = nullptr;
            }
        }
        quant = entry.quant;
        scales = entry.scales;
    }
    if (allocation) FastllmCudaDirectFree(allocation);
    if (old.scales) {
        FastllmCudaSetDevice(old.device);
        FastllmCudaDirectFree(old.quant ? old.quant : old.scales);
        FastllmCudaSetDevice(device);
    }
    return quant != nullptr;
}

using Mxfp8Config = flashinfer::gemm::CutlassGemmConfig;

Mxfp8Config MakeMxfp8Config() {
    return Mxfp8Config(flashinfer::gemm::CutlassTileConfigSM120::CtaShape128x128x128B,
                       flashinfer::gemm::MainloopScheduleType::AUTO,
                       flashinfer::gemm::EpilogueScheduleType::AUTO,
                       flashinfer::gemm::ClusterShape::ClusterShape_1x1x1,
                       /*swap_ab=*/false);
}

template <typename Output = __nv_bfloat16>
size_t Mxfp8DispatchWorkspace(const Mxfp8Config &config, int m, int n, int k, int batch = 1) {
    return flashinfer::gemm::genericMxfp8GemmKernelLauncherSm120<
            Output, cute::Int<128>, cute::Int<128>, cute::Int<128>, false>(
                nullptr, nullptr, nullptr, nullptr, nullptr, m, n, k, batch,
                config, nullptr, 0, cudaStreamPerThread, nullptr);
}

template <typename Output = __nv_bfloat16>
void Mxfp8DispatchGemm(const Mxfp8Config &config, void *output, const void *input,
                       const void *weight, const void *inputScales, const void *weightScales,
                       int m, int n, int k, char *workspace, size_t workspaceBytes,
                       cudaStream_t stream) {
    flashinfer::gemm::genericMxfp8GemmKernelLauncherSm120<
            Output, cute::Int<128>, cute::Int<128>, cute::Int<128>, false>(
                output, input, weight, inputScales, weightScales, m, n, k, 1,
                config, workspace, workspaceBytes, stream, nullptr);
}

}  // namespace

extern "C" bool FastllmCudaV41WoATiles(const fastllm::Data &weight, int rows, int cols,
        const uint8_t *&codes, const uint8_t *&scales) {
    if (!weight.isModelWeight || weight.isFake || weight.dataType != fastllm::BFLOAT16 ||
        !weight.cudaData || rows <= 0 || cols <= 0 || rows % 16 || cols % 32 ||
        weight.Count(0) != size_t(rows) * cols || weight.multiDeviceData ||
        !Mxfp8Dense(weight)) return false;
    return EnsureMxfp8Weight(weight, rows, cols, codes, scales, WeightLayout::WoATiles);
}

// One warp loads a contiguous 16x16 FP8 tile in the order MMA consumes it.
static __global__ void PackBlockFp8Panels(const uint8_t *source, uint2 *panels, int inner) {
    const int lane = threadIdx.x % 32;
    const int k = blockIdx.x * 16 + (lane % 4) * 2;
    const int row = blockIdx.y * 16 + lane / 4;
    const auto *lo = reinterpret_cast<const uint16_t *>(source + size_t(row) * inner + k);
    const auto *hi = lo + size_t(8) * inner / 2;
    const size_t tile = size_t(blockIdx.y) * (inner / 16) + blockIdx.x;
    panels[tile * 32 + lane] = make_uint2(lo[0] | (uint32_t(hi[0]) << 16),
                                          lo[4] | (uint32_t(hi[4]) << 16));
}

const uint8_t *FastllmCudaBlockFp8Panels(const fastllm::Data &weight, int channels, int inner) {
    if (!weight.isModelWeight || weight.isFake || weight.IsRepacked || weight.multiDeviceData ||
        weight.dataType != fastllm::FP8_E4M3 || weight.dataDevice != fastllm::CUDA ||
        !weight.cudaData || weight.dims.size() != 2 || weight.dims[0] != channels ||
        weight.dims[1] != inner || !Mxfp8Dense(weight)) return nullptr;
    const int device = FastllmCudaGetDevice();
    // Optional panel-major copy. Explicit Exchange prioritises record
    // capacity; use the same MMA arithmetic with row-major weights.
    if (dsv41::loadOptions().exchangeBudget) return nullptr;
    auto &registry = Mxfp8Registry(WeightLayout::BlockPanels);
    {
        std::lock_guard<std::mutex> lock(registry.mutex);
        auto it = registry.entries.find(&weight);
        if (it != registry.entries.end()) {
            const auto &entry = it->second;
            return entry.device == device && entry.rows == channels && entry.cols == inner ? entry.quant : nullptr;
        }
    }
    if (FastllmCudaGraphIsCapturingFast()) return nullptr;
    const size_t bytes = size_t(channels) * inner;
    size_t available, total;
    if (cudaMemGetInfo(&available, &total) != cudaSuccess || available < bytes + (512u << 20)) return nullptr;
    void *buffer = nullptr;
    if (FastllmCudaTryDirectMalloc(&buffer, bytes) != FASTLLM_CUDA_TRY_MALLOC_SUCCESS) return nullptr;
    PackBlockFp8Panels<<<dim3(inner / 16, channels / 16), 32, 0, cudaStreamPerThread>>>(
        static_cast<const uint8_t *>(weight.cudaData), static_cast<uint2 *>(buffer), inner);
    if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess) {
        FastllmCudaDirectFree(buffer);
        return nullptr;
    }
    Mxfp8WeightCache packed{device, channels, inner, nullptr, static_cast<uint8_t *>(buffer), false};
    std::unique_lock<std::mutex> lock(registry.mutex);
    auto result = registry.entries.emplace(&weight, packed);
    registry.count.store(registry.entries.size(), std::memory_order_release);
    const auto &entry = result.first->second;
    const uint8_t *panel = entry.device == device && entry.rows == channels && entry.cols == inner ? entry.quant : nullptr;
    const bool inserted = result.second;
    lock.unlock();
    if (!inserted) FastllmCudaDirectFree(buffer);
    return panel;
}

extern "C" void FastllmCudaReleaseMxfp8CutlassCache(const fastllm::Data *weight) {
    if (!weight) return;
    for (auto layout : {WeightLayout::Exact, WeightLayout::DraftHead, WeightLayout::WoATiles, WeightLayout::BlockPanels}) {
        auto &registry = Mxfp8Registry(layout);
        if (registry.count.load(std::memory_order_acquire) == 0) continue;
        Mxfp8WeightCache owned;
        {
            std::lock_guard<std::mutex> lock(registry.mutex);
            auto it = registry.entries.find(weight);
            if (it == registry.entries.end()) continue;
            owned = it->second;
            registry.entries.erase(it);
            registry.count.store(registry.entries.size(), std::memory_order_release);
        }
        if (owned.quant || owned.scales) {
            const int previous = FastllmCudaGetDevice();
            FastllmCudaSetDevice(owned.device);
            FastllmCudaDirectFree(owned.quant ? owned.quant : owned.scales);
            FastllmCudaSetDevice(previous);
        }
    }
}

const uint8_t *FastllmCudaSm120GemvScales(const fastllm::Data &weight, int channels, int inner) {
    if (!Mxfp8EnvEnabled() || weight.dataType != fastllm::FP8_E4M3 || weight.dataDevice != fastllm::CUDA ||
        weight.isFake || weight.IsRepacked || weight.multiDeviceData || !weight.cudaData ||
        weight.dims.size() != 2 || weight.dims[0] != channels || weight.dims[1] != inner ||
        !Mxfp8Dense(weight)) return nullptr;
    const uint8_t *scales = nullptr;
    return EnsureMxfp8WeightScales(weight, channels, inner, scales) ? scales : nullptr;
}

namespace {
bool Sm120ProjectionWeight(const fastllm::Data &weight) {
    return weight.dims.size() == 2 && weight.blockK == 1 && weight.blockM == 32 &&
        ((weight.dims[0] >= 4096 && weight.dims[0] % 128 == 0 &&
          (weight.dims[1] == 4096 || weight.dims[1] == 8192)) ||
         (weight.dims[0] == 1856 && weight.dims[1] == 4096) ||
         (weight.dims[0] == 4096 && weight.dims[1] == 1024)) &&
        FastllmCudaSm120GemvScales(weight, weight.dims[0], weight.dims[1]);
}
bool Sm120ProjectPacked(FastllmMxfp8Activation input, const fastllm::Data &weight, void *output) {
    if (input.swizzledRowOffset != 0 || input.rows < 2) return false;
    const int n = weight.dims[0], k = weight.dims[1], device = FastllmCudaGetDevice();
    const auto *scales = FastllmCudaSm120GemvScales(weight, n, k);
    if (!scales) return false;
    const bool capture = FastllmCudaGraphIsCapturingFast();
    auto *lt = fastllm_mxfp8_lt::GetState(device, capture);
    auto *plan = lt ? fastllm_mxfp8_lt::GetPlan(*lt, input.rows, n, k, scales, input.scales, capture) : nullptr;
    if (!plan || plan->workspaceBytes > fastllm_bf16_lt::workspaceBytes) return false;
    void *workspace = nullptr;
    if (plan->workspaceBytes) {
        auto *storage = fastllm_bf16_lt::GetState(device, capture);
        if (!storage || (!capture && !storage->eager)) return false;
        workspace = capture ? fastllm_bf16_lt::CaptureWorkspace(*storage) : storage->eager->data;
        if (!workspace) return false;
    }
    return fastllm_mxfp8_lt::Run(*lt, *plan, weight.cudaData, input.values, output,
        scales, input.scales, workspace, cudaStreamPerThread);
}
}
const FastllmMxfp8ProjectionBackend *FastllmCudaSm120PackedProjection() {
    static const FastllmMxfp8ProjectionBackend backend{
        [](fastllm::Data &w) { Sm120ProjectionWeight(w); },
        [](const fastllm::Data &w, bool verify) { return Sm120ProjectionWeight(w) ? (verify ? 16384 : 256) : 0; },
        Sm120ProjectPacked,
        [](const fastllm::Data &w, int rows) { return rows >= 32 && Sm120ProjectionWeight(w); }, true, false, 32};
    return Mxfp8EnvEnabled() ? &backend : nullptr;
}

// Draft only: block-32 W8A8 with FP32 accumulation and FP32 logits.
// The shared target BF16 weight remains intact. Warm the immutable conversion
// before capture; transient operands use the graph-owned allocation pool.
extern "C" bool FastllmCudaTryFp8DraftHead(const fastllm::Data &input,
        const fastllm::Data &weight, fastllm::Data &output) {
    using namespace fastllm;
    const char *flag = std::getenv("FASTLLM_DSPARK_FP8_HEAD");
    if ((flag && flag[0] && std::strcmp(flag, "1") != 0) || !Mxfp8EnvEnabled() ||
        FastllmCudaRuntimeArch() < 120 || FastllmCudaRuntimeArch() > 121 ||
        &input == &output || &weight == &output || input.multiDeviceData || weight.multiDeviceData || output.multiDeviceData ||
        input.dataType != BFLOAT16 || weight.dataType != BFLOAT16 || weight.isFake ||
        input.dataDevice != CUDA || weight.dataDevice != CUDA || !input.cudaData || !weight.cudaData ||
        input.dataDeviceIds != std::vector<int>{FastllmCudaGetDevice()} || weight.dataDeviceIds != input.dataDeviceIds ||
        input.dims.empty() || weight.dims.size() != 2 || input.dims.back() != weight.dims[1] ||
        weight.dims[0] <= 0 || weight.dims[1] <= 0 || weight.dims[0] % 32 || weight.dims[1] % 32 ||
        (reinterpret_cast<uintptr_t>(input.cudaData) & 15) || (reinterpret_cast<uintptr_t>(weight.cudaData) & 15)) return false;
    const int n = weight.dims[0], k = weight.dims[1];
    const uint64_t rows = input.Count(0) / k;
    if (rows < 1 || rows * uint64_t(k) > INT_MAX || rows * uint64_t(n) > INT_MAX ||
        weight.Count(0) > INT_MAX) return false;
    if (!Mxfp8Dense(input) || !Mxfp8Dense(weight) ||
        Mxfp8Overlaps(output, input) || Mxfp8Overlaps(output, weight)) return false;
    const uint8_t *w = nullptr, *sw = nullptr;
    if (!EnsureMxfp8Weight(weight, n, k, w, sw, WeightLayout::DraftHead)) return false;
    const auto config = MakeMxfp8Config();
    size_t workspaceBytes = 0;
    try { workspaceBytes = Mxfp8DispatchWorkspace<float>(config, int(rows), n, k); }
    catch (...) { FastllmCudaClearThreadError(); return false; }
    // Wide vocabulary shards with few token rows waste most of a CUTLASS M tile.
    // Reuse the block-scaled Lt planner with an independent FP32 logits layout.
    const bool capture = FastllmCudaGraphIsCapturingFast();
    auto *lt = rows <= 32 && n >= 4096 ? fastllm_mxfp8_lt::GetState(FastllmCudaGetDevice(), capture) : nullptr;
    auto *plan = lt ? fastllm_mxfp8_lt::GetPlan(*lt, int(rows), n, k, sw, sw, capture, CUDA_R_32F) : nullptr;
    if (plan) workspaceBytes = std::max(workspaceBytes, plan->workspaceBytes);
    const size_t quantBytes = (size_t(rows) * k + 255) & ~size_t(255);
    const size_t scaleBytes = size_t((rows + 127) / 128) * size_t((k + 127) / 128) * 512;
    const size_t totalBytes = quantBytes + scaleBytes + workspaceBytes;
    if (totalBytes > INT_MAX) return false;
    // A shared temporary buffer can grow after capture and invalidate replay
    // addresses. Pooled Data storage is instead retained by the graph owner.
    Data scratchData(INT8, {int(totalBytes)});
    scratchData.ToDevice(CUDA, input.dataDeviceIds, false);
    scratchData.Allocate(false);
    auto *scratch = static_cast<uint8_t *>(scratchData.cudaData);
    if (!scratch) return false;
    auto dims = input.dims; dims.back() = n;
    output.dataType = FLOAT32; output.UpdateUnitSize(); output.Resize(dims);
    output.ToDevice(CUDA, input.dataDeviceIds); output.Allocate();
    cudaStream_t stream = cudaStreamPerThread;
    cudaMemsetAsync(scratch + quantBytes, 0, scaleBytes, stream);
    QuantizeToMxfp8Kernel<<<(int(rows) * (k / 32) + 63) / 64, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16 *>(input.cudaData), scratch, scratch + quantBytes, int(rows), k, 1, scaleBytes);
    bool ok = output.cudaData && cudaGetLastError() == cudaSuccess;
    if (ok && plan && fastllm_mxfp8_lt::Run(*lt, *plan, w, scratch, output.cudaData,
            sw, scratch + quantBytes, scratch + quantBytes + scaleBytes, stream)) return true;
    if (ok) try {
        Mxfp8DispatchGemm<float>(config, output.cudaData, scratch, w, scratch + quantBytes, sw,
                                int(rows), n, k, reinterpret_cast<char *>(scratch + quantBytes + scaleBytes), workspaceBytes, stream);
        ok = cudaGetLastError() == cudaSuccess;
    } catch (...) { FastllmCudaClearThreadError(); ok = false; }
    return ok;
}

// Feature-specific kernels in this unit are compiled for SM120f. Reference math and
// explicit W8A8 boundaries remain the caller's responsibility.
extern "C" bool FastllmCudaV41FusedProjectionEnabled() {
    return Mxfp8EnvEnabled() && FastllmCudaRuntimeArch() == 120;
}
static int V41SmallProjectionWarps(const fastllm::Data &weight, uint64_t rows) {
    if (rows < 2 || rows > 64 || weight.dims.size() != 2 || weight.blockK != 32 || weight.blockM != 32)
        return 0;
    const int n = weight.dims[0], k = weight.dims[1];
    if (k == 5120 && n == 1792) return 16;
    return k >= 1024 && k <= 1280 && k % 128 == 0 && n >= 4096 && n % 32 == 0 ? 8 : 0;
}
extern "C" const uint8_t *FastllmCudaV41SmallProjectionScales(const fastllm::Data &weight, int rows) {
    if (!FastllmCudaV41FusedProjectionEnabled() || !V41SmallProjectionWarps(weight, rows)) return nullptr;
    return FastllmCudaSm120GemvScales(weight, weight.dims[0], weight.dims[1]);
}
extern "C" bool FastllmCudaV41SmallProjection(const void *input, const fastllm::Data &weight,
        const uint8_t *scales, void *output, int rows, bool fp32Partial) {
    const int warps = V41SmallProjectionWarps(weight, rows);
    if (!warps || !scales || !input || !output || !weight.cudaData ||
        reinterpret_cast<uintptr_t>(input) % 16 || reinterpret_cast<uintptr_t>(weight.cudaData) % 16) return false;
    const int n = weight.dims[0], k = weight.dims[1];
    const auto *x = static_cast<const __nv_bfloat16 *>(input);
    const auto *w = static_cast<const uint8_t *>(weight.cudaData);
    auto *out = static_cast<__nv_bfloat16 *>(output);
    const dim3 grid(n / 16, (rows + 7) / 8);
    if (fp32Partial) {
        if (warps != 8) return false;
        v41_mxfp8::FusedProjection<8><<<grid, 256, 0, cudaStreamPerThread>>>(
            x, w, scales, static_cast<float *>(output), rows, n, k);
    } else if (warps == 16)
        v41_mxfp8::FusedProjection<16><<<grid, 512, 0, cudaStreamPerThread>>>(x, w, scales, out, rows, n, k);
    else
        v41_mxfp8::FusedProjection<8><<<grid, 256, 0, cudaStreamPerThread>>>(x, w, scales, out, rows, n, k);
    return cudaGetLastError() == cudaSuccess;
}

// Only modify a recognized, unconsumed last producer on the capture stream.
// No memory node, fork, event or unrelated kernel may intervene. SetParams
// is the sole mutation; an unmatched capture keeps the original kernels.
static bool ProjectionTail(cudaStream_t stream, cudaGraphNode_t &node, cudaKernelNodeParams &p) {
    if (FastllmCudaRuntimeArch() != 120 || cudaPeekAtLastError() != cudaSuccess) return false;
    cudaStreamCaptureStatus status;
    const cudaGraphNode_t *deps = nullptr;
    size_t count = 0, consumers = 0;
    if (FastllmCudaStreamGetCaptureDependencies(stream, &status, nullptr, &deps, &count) != cudaSuccess ||
        status != cudaStreamCaptureStatusActive || count != 1) return false;
    node = deps[0];
    cudaGraphNodeType type;
    if (cudaGraphNodeGetType(node, &type) != cudaSuccess || type != cudaGraphNodeTypeKernel ||
        FastllmCudaGraphNodeGetDependentNodes(node, nullptr, &consumers) != cudaSuccess || consumers ||
        !FastllmCudaGraphInspectKernel(node, p) || p.extra || !p.kernelParams) return false;
    return true;
}

// Index Q and its head weights have independent inputs. Keep the exact
// MXFP8 projection and BF16 reduction/rounding trees in separate CTAs.
static __global__ void V41IndexProjection(const __nv_bfloat16 *q, const uint8_t *w, const uint8_t *ws,
        __nv_bfloat16 *iq, int rows, int n, int k, __nv_bfloat16 *x, __nv_bfloat16 *weight,
        float *out, int hidden, int heads, float scale) {
    const int index = int(blockIdx.x) - n / 16;
    if (index < 0) {
        v41_mxfp8::ProjectTile<8, 1>(q, w, ws, iq, rows, n, k);
    } else {
        const int row = index / heads;
        GemvBf16MultiRow<256, 1, false, false, true>(x + row * hidden, weight, out + row * heads,
                                                    nullptr, hidden, heads, scale, index % heads);
    }
}

bool V41FuseIndexProjection(void *x, void *weight, void *out, int rows, int hidden, int heads, float scale) {
    cudaGraphNode_t node;
    cudaKernelNodeParams p{};
    if (rows < 2 || rows > 8 || heads < 1 || heads > 128 || hidden < 1 || hidden > INT_MAX / 128 ||
        !ProjectionTail(cudaStreamPerThread, node, p) ||
        p.func != (void *)v41_mxfp8::FusedProjection<8, __nv_bfloat16>) return false;
    auto a = p.kernelParams;
    const int n = *static_cast<int *>(a[5]), k = *static_cast<int *>(a[6]);
    if (*static_cast<int *>(a[4]) != rows || n != heads * 128 || k <= 0 || k % 128 ||
        p.gridDim.x != n / 16 || p.gridDim.y != 1 || p.gridDim.z != 1 ||
        p.blockDim.x != 256 || p.blockDim.y != 1 || p.blockDim.z != 1) return false;

    // Neither write may overlap the other CTA group's reads or writes.
    const void *iq = *static_cast<void **>(a[3]);
    const size_t qBytes = size_t(rows) * n * 2, outBytes = size_t(rows) * heads * 4;
    if (Mxfp8Overlaps(iq, qBytes, x, size_t(rows) * hidden * 2) ||
        Mxfp8Overlaps(iq, qBytes, weight, size_t(heads) * hidden * 2) ||
        Mxfp8Overlaps(iq, qBytes, out, outBytes) ||
        Mxfp8Overlaps(out, outBytes, *static_cast<void **>(a[0]), size_t(rows) * k * 2) ||
        Mxfp8Overlaps(out, outBytes, *static_cast<void **>(a[1]), size_t(n) * k) ||
        Mxfp8Overlaps(out, outBytes, *static_cast<void **>(a[2]), size_t(n) * k / 32)) return false;
    int active = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, V41IndexProjection, 256, 0) != cudaSuccess ||
        !active) {
        cudaGetLastError();
        return false;
    }
    void *args[] = {a[0], a[1], a[2], a[3], a[4], a[5], a[6], &x, &weight, &out, &hidden, &heads, &scale};
    p.func = (void *)V41IndexProjection;
    p.kernelParams = args;
    p.gridDim.x += rows * heads;
    if (cudaGraphKernelNodeSetParams(node, &p) == cudaSuccess) return true;
    cudaGetLastError();
    return false;
}

static bool PackProjectionTail(cudaStream_t stream, const void *input, int rows, int cols,
                               V41Mxfp8Pack pack) {
    cudaGraphNode_t node;
    cudaKernelNodeParams p{};
    if (rows > 8 || cols % 128 || !ProjectionTail(stream, node, p)) return false;
    return V41PackWoATail(node, p, input, rows, cols, pack) ||
           V41PackSwigluTail(node, p, input, rows, cols, pack);
}

static bool RunMxfp8Projections(const fastllm::Data &input, fastllm::Data *const *weights,
        fastllm::Data *outputs, int count) {
    auto &weight = *weights[0], &output = outputs[0];
    using namespace fastllm;
    if (!Mxfp8EnvEnabled() || &input == &output || &weight == &output ||
        FastllmCudaRuntimeArch() < 120 || FastllmCudaRuntimeArch() > 121 ||
        input.multiDeviceData || weight.multiDeviceData || output.multiDeviceData ||
        input.dataType != BFLOAT16 || input.dims.empty() ||
        input.dataDevice != CUDA || !input.cudaData ||
        (reinterpret_cast<uintptr_t>(input.cudaData) & 15) ||
        weight.dataDevice != CUDA || !weight.cudaData ||
        (reinterpret_cast<uintptr_t>(weight.cudaData) & 15) ||
        weight.dataType != FP8_E4M3 || weight.dims.size() != 2 ||
        weight.isFake || weight.IsRepacked || weight.blockM != 32 ||
        (weight.blockK != 1 && weight.blockK != 32) ||
        input.dataDeviceIds != std::vector<int>{FastllmCudaGetDevice()} ||
        weight.dataDeviceIds != input.dataDeviceIds ||
        weight.dims[1] != input.dims.back() || input.dims.back() <= 0 ||
        input.dims.back() % 32 || weight.dims[0] <= 0 || weight.dims[0] % 32) return false;
    const int n = weight.dims[0], k = weight.dims[1];
    const uint64_t rows = input.Count(0) / k;
    // The pack kernel indexes input only. cuBLASLt describes the output
    // using 64-bit strides, so a wide output need not fit a signed int.
    if (rows < 1 || rows * uint64_t(k) > INT_MAX ||
        weight.Count(0) > INT_MAX) return false;
    if (!Mxfp8Dense(input) || !Mxfp8Dense(weight) ||
        Mxfp8Overlaps(output, input) || Mxfp8Overlaps(output, weight)) return false;

    const uint8_t *weightScales = nullptr;
    if (!EnsureMxfp8WeightScales(weight, n, k, weightScales)) return false;
    if (count == 1 && rows <= 8 && FastllmCudaV41FusedProjectionEnabled() && V41SmallProjectionWarps(weight, rows)) {
        auto dims = input.dims;
        dims.back() = n;
        output.dataType = BFLOAT16; output.UpdateUnitSize(); output.Resize(dims);
        output.ToDevice(CUDA, input.dataDeviceIds); output.Allocate();
        return FastllmCudaV41SmallProjection(input.cudaData, weight, weightScales, output.cudaData, int(rows));
    }
    const size_t quantBytes = (size_t(rows) * k + 255) & ~size_t(255);
    const size_t scaleBytes = size_t((rows + 127) / 128) * size_t((k + 127) / 128) * 512;
    const bool capturing = FastllmCudaGraphIsCapturingFast();
    auto *lt = fastllm_mxfp8_lt::GetState(FastllmCudaGetDevice(), capturing);
    // Heuristic lookup reads layouts/alignment, not scale contents. Use the
    // immutable aligned weight scales until Run binds the activation scales.
    auto *plan = lt ? fastllm_mxfp8_lt::GetPlan(*lt, int(rows), n, k,
        weightScales, weightScales, capturing) : nullptr;
    if (!plan && rows * uint64_t(n) > INT_MAX) return false;
    const uint8_t *scales[3] = {weightScales};
    for (int i = 1; i < count; ++i) {
        auto &w = *weights[i];
        if (!plan || w.dims != weight.dims || w.dataType != weight.dataType ||
            w.blockK != weight.blockK || w.blockM != weight.blockM || w.isFake || w.IsRepacked ||
            w.dataDevice != CUDA || w.dataDeviceIds != weight.dataDeviceIds || w.multiDeviceData || !w.cudaData ||
            !Mxfp8Dense(w) ||
            (reinterpret_cast<uintptr_t>(w.cudaData) & 15) || outputs[i].multiDeviceData ||
            Mxfp8Overlaps(outputs[i], input) || Mxfp8Overlaps(outputs[i], w) ||
            !EnsureMxfp8WeightScales(w, n, k, scales[i])) return false;
    }
    const auto config = MakeMxfp8Config();
    bool useNarrow = count == 1 && rows >= 16 && rows <= 64 &&
        k >= 1024 && k <= 1280 && k % 128 == 0 && n >= 4096 && n % 128 == 0;
    auto narrowGemm = flashinfer::gemm::genericMxfp8GemmKernelLauncherSm120<
        __nv_bfloat16, cute::Int<128>, cute::Int<32>, cute::Int<128>, true>;
    size_t workspaceBytes = plan ? plan->workspaceBytes : 0;
    if (useNarrow) {
        try {
            workspaceBytes = std::max(workspaceBytes, narrowGemm(nullptr, nullptr, nullptr, nullptr,
                nullptr, int(rows), n, k, 1, config, nullptr, 0, cudaStreamPerThread, nullptr));
        } catch (...) {
            FastllmCudaClearThreadError();
            useNarrow = false;
        }
    }
    if (!plan && !useNarrow) {
        if (rows < 128) return false;
        try { workspaceBytes = Mxfp8DispatchWorkspace(config, int(rows), n, k); }
        catch (...) { FastllmCudaClearThreadError(); return false; }
    }
    const size_t totalBytes = quantBytes + scaleBytes + workspaceBytes;
    if (totalBytes > INT_MAX) return false;
    auto dims = input.dims; dims.back() = n;
    for (int i = 0; i < count; ++i) {
        auto &out = outputs[i];
        out.dataType = BFLOAT16; out.UpdateUnitSize(); out.Resize(dims);
        out.ToDevice(CUDA, input.dataDeviceIds, false); out.Allocate(false);
        if (!out.cudaData || (reinterpret_cast<uintptr_t>(out.cudaData) & 15)) return false;
    }

    uint8_t *scratch = nullptr;
    // Reuse Linear's existing graph-retained lease. Eager temporaries can be
    // consumed by later persistent model allocations before capture begins;
    // the lease remains reserved and serial graph variants can share it.
    // Its capacity is a storage choice, not a batch limit: larger operations
    // retain the general graph-owned allocation path below.
    if (totalBytes <= fastllm_bf16_lt::workspaceBytes) {
        auto *storage = fastllm_bf16_lt::GetState(FastllmCudaGetDevice(), capturing);
        if (storage) scratch = static_cast<uint8_t *>(capturing ?
            fastllm_bf16_lt::CaptureWorkspace(*storage) : storage->eager->data);
    }
    Data scratchData(INT8, {int(totalBytes)});
    if (!scratch) {
        scratchData.ToDevice(CUDA, input.dataDeviceIds, false);
        scratchData.Allocate(false);
        scratch = static_cast<uint8_t *>(scratchData.cudaData);
    }
    if (!scratch) return false;
    void *workspace = scratch + quantBytes + scaleBytes;
    cudaStream_t stream = cudaStreamPerThread;
    if (!(capturing && count == 1 && PackProjectionTail(stream, input.cudaData, int(rows), k,
                                                       {scratch, scratch + quantBytes}))) {
        if (rows % 128 || k % 128) cudaMemsetAsync(scratch + quantBytes, 0, scaleBytes, stream);
        QuantizeToMxfp8Kernel<<<(int(rows) * (k / 32) + 63) / 64, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16 *>(input.cudaData), scratch, scratch + quantBytes,
            int(rows), k, 1, scaleBytes);
    }
    bool ok = cudaGetLastError() == cudaSuccess;
    if (ok && useNarrow) {
        try {
            narrowGemm(output.cudaData, scratch, weight.cudaData, scratch + quantBytes, weightScales,
                int(rows), n, k, 1, config, static_cast<char *>(workspace), workspaceBytes, stream, nullptr);
            return cudaGetLastError() == cudaSuccess;
        } catch (...) { FastllmCudaClearThreadError(); }
        if (!plan) return false;
    }
    if (ok && plan) {
        // Reuse quantization and the original GEMM geometry and split-K rounding for each head.
        for (int i = 0; ok && i < count; ++i)
            ok = fastllm_mxfp8_lt::Run(*lt, *plan, weights[i]->cudaData, scratch, outputs[i].cudaData,
                scales[i], scratch + quantBytes, workspace, stream);
    } else if (ok) try {
        Mxfp8DispatchGemm(config, output.cudaData, scratch, weight.cudaData,
            scratch + quantBytes, weightScales, int(rows), n, k,
            static_cast<char *>(workspace), workspaceBytes, stream);
        ok = cudaGetLastError() == cudaSuccess;
    } catch (...) { FastllmCudaClearThreadError(); ok = false; }
    return ok;
}

extern "C" bool FastllmCudaTryMxfp8QuantizedLinear(const fastllm::Data &input,
        fastllm::Data &weight, fastllm::Data &output) {
    auto *single = &weight;
    return RunMxfp8Projections(input, &single, &output, 1);
}

extern "C" bool FastllmCudaV41SharedQuantProjections(const fastllm::Data &input,
        fastllm::Data *const weights[3], fastllm::Data *outputs) {
    return RunMxfp8Projections(input, weights, outputs, 3);
}

static bool RunMxfp8WoA(const fastllm::Data &input, const fastllm::Data &weight,
        int groups, int rank, fastllm::Data &output, const fastllm::V41RopeParams *rope, int startPos) {
    const char *disable = std::getenv("FASTLLM_DSV4_DISABLE_CUDA_WOA_GEMM");
    if (!Mxfp8EnvEnabled() || &input == &output || &weight == &output ||
        (FastllmCudaGraphIsCapturingFast() || FastllmCudaGraphPreparationActive()) ||
        (disable && std::strcmp(disable, "0")) ||
        FastllmCudaRuntimeArch() < 120 || FastllmCudaRuntimeArch() > 121 ||
        input.dataType != fastllm::DataType::BFLOAT16 || input.dims.size() != 4 ||
        input.multiDeviceData || weight.multiDeviceData || output.multiDeviceData || weight.isFake ||
        input.dataDevice != fastllm::DataDevice::CUDA || !input.cudaData ||
        (reinterpret_cast<uintptr_t>(input.cudaData) & 15) ||
        weight.dataDevice != fastllm::DataDevice::CUDA || !weight.cudaData ||
        input.dataDeviceIds != std::vector<int>{FastllmCudaGetDevice()} ||
        weight.dataDeviceIds != input.dataDeviceIds ||
        (weight.dataType != fastllm::DataType::BFLOAT16 && weight.dataType != fastllm::DataType::FP8_E4M3) || weight.dims.size() != 2 ||
        groups <= 0 || rank <= 0 || rank % 128) return false;
    const int rows = input.dims[0] * input.dims[1], cols = weight.dims[1];
    if (rows < 128 || cols <= 0 || cols % 128 || weight.dims[0] != groups * rank ||
        input.Count(0) != (size_t)rows * groups * cols) return false;
    const uint8_t *weightScales = nullptr;
    const uint8_t *weightData = static_cast<const uint8_t *>(weight.cudaData);
    if (weight.dataType == fastllm::DataType::FP8_E4M3) {
        if (!EnsureMxfp8WeightScales(weight, groups * rank, cols, weightScales)) return false;
    } else if (!EnsureMxfp8Weight(weight, groups * rank, cols, weightData, weightScales)) return false;
    output.dataType = fastllm::DataType::BFLOAT16;
    output.UpdateUnitSize();
    output.Resize({input.dims[0], input.dims[1], groups * rank});
    output.ToDevice(fastllm::DataDevice::CUDA, input.dataDeviceIds, false);
    output.Allocate(false);
    const size_t quantBytes = (size_t)rows * groups * cols;
    const size_t scaleStride = (size_t)((rows + 127) / 128) * (cols / 128) * 512;
    const auto config = MakeMxfp8Config();
    const size_t workspaceBytes = Mxfp8DispatchWorkspace(config, rows, rank, cols, groups);
    const size_t total = quantBytes + groups * scaleStride + workspaceBytes;
    size_t borrowed = 0; bool owned = false;
    // The inverse-RoPE projection ends before the MoE phase. Reuse its
    // scratch space instead of growing the persistent device-wide buffer.
    auto *scratch = output.cudaWorkspace && output.cudaWorkspace->Borrowed() &&
        !FastllmCudaGraphIsCapturingFast() && output.cudaWorkspace->Device() == FastllmCudaGetDevice()
        ? static_cast<uint8_t *>(fastllm::AllocateCudaWorkspace(output.cudaWorkspace, total, false))
        : nullptr;
    if (scratch) {
        owned = true;
        borrowed = total;
    } else {
        scratch = static_cast<uint8_t *>(FastllmBorrowCudaTempBuffer(total, &borrowed, &owned));
    }
    if (!scratch || borrowed < total) { FastllmReleaseCudaTempBuffer(scratch, owned); return false; }
    auto *scales = scratch + quantBytes;
    auto *workspace = reinterpret_cast<char *>(scales + groups * scaleStride);
    cudaStream_t stream = cudaStreamPerThread;
    if (rows % 128) cudaMemsetAsync(scales, 0, groups * scaleStride, stream);
    bool ok;
    if (rope) {
        ok = FastllmCudaPackRotaryWoA(input, scratch, scales, groups, cols, scaleStride, *rope, startPos);
    } else {
        QuantizeToMxfp8Kernel<true><<<(rows * groups * (cols / 32) + 63) / 64, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16 *>(input.cudaData), scratch, scales,
            rows, cols, groups, scaleStride);
        ok = cudaGetLastError() == cudaSuccess;
    }
    using Gemm = flashinfer::gemm::DeviceGemmMxfp8GemmSm120___nv_bfloat16_128_128_128false::Gemm;
    if (ok) {
        Gemm gemm;
        auto args = flashinfer::gemm::prepareGemmArgsSm120___nv_bfloat16_128_128_128false<Gemm>(
            output.cudaData, scratch, weightData, scales, weightScales, rows, rank, cols, groups);
        // Batch all groups in one launch, including the short bounded-replay
        // tail. Keep the output interleaved, avoiding a separate transpose.
        args.epilogue.dC = cute::make_stride(int64_t(groups * rank), cute::_1{}, int64_t(rank));
        args.epilogue.dD = args.epilogue.dC;
        ok = gemm.can_implement(args) == cutlass::Status::kSuccess &&
             gemm.initialize(args, workspace, stream) == cutlass::Status::kSuccess &&
             gemm.run(args, workspace, stream, nullptr, true) == cutlass::Status::kSuccess;
    }
    FastllmReleaseCudaTempBuffer(scratch, owned);
    return ok && cudaGetLastError() == cudaSuccess;
}

extern "C" bool FastllmCudaTryMxfp8WoA(const fastllm::Data &input,
        const fastllm::Data &weight, int groups, int rank, fastllm::Data &output) {
    return RunMxfp8WoA(input, weight, groups, rank, output, nullptr, 0);
}

bool FastllmCudaHybridRotaryWoA(const fastllm::Data &input, const fastllm::Data &weight,
        int groups, int rank, fastllm::Data &output, const fastllm::V41RopeParams &rope, int startPos) {
    return RunMxfp8WoA(input, weight, groups, rank, output, &rope, startPos);
}

#else

extern "C" bool FastllmCudaV41FusedProjectionEnabled() { return false; }
extern "C" const uint8_t *FastllmCudaV41SmallProjectionScales(const fastllm::Data &, int) { return nullptr; }
extern "C" bool FastllmCudaV41SmallProjection(const void *, const fastllm::Data &,
        const uint8_t *, void *, int, bool) { return false; }
extern "C" void FastllmCudaReleaseMxfp8CutlassCache(const fastllm::Data *) {}
extern "C" bool FastllmCudaTryFp8DraftHead(const fastllm::Data &, const fastllm::Data &, fastllm::Data &) { return false; }

extern "C" bool FastllmCudaV41SharedQuantProjections(const fastllm::Data &,
        fastllm::Data *const [3], fastllm::Data *) { return false; }
extern "C" bool FastllmCudaTryMxfp8QuantizedLinear(const fastllm::Data &,
        fastllm::Data &, fastllm::Data &) { return false; }
extern "C" bool FastllmCudaTryMxfp8WoA(const fastllm::Data &, const fastllm::Data &,
        int, int, fastllm::Data &) { return false; }

#endif
