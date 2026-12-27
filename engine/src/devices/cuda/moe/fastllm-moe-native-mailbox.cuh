#include "utils/decode_graph.h"
#include "dsv41_capture.h"
#include "dsv41_memory.h"
#include "devices/verify_plan.h"
#pragma once

// Native, single-GPU decode handoff. A CPU dispatcher owns NUMA execution;
// the caller only submits graphs. Full replay uses an explicit one-thread
// acquire wait; the split-layer path retains stream memory waits. Every layer
// owns its activation/result/control buffers.
#include <deque>

namespace {
#if defined(USE_NUMAS) && !defined(USE_ROCM) && CUDART_VERSION >= 11070
struct NativeMoeControl {
    alignas(64) unsigned published = 0;
    alignas(64) unsigned computed = 0;
    alignas(64) unsigned planned = 0;
    int stagedCount = 0;
    int cpuHasWork = 0;
    alignas(64) int stagedByHits[kMaxTopK + 1];
    // Route storage follows the control header, sized for this graph's batch.
    // Derive addresses from the local host/device mapping, without assuming UVA
    // maps pinned storage to the same virtual address on both processors.
    int routes = 0;
    __host__ __device__ int32_t *ids() const { return reinterpret_cast<int32_t *>(const_cast<NativeMoeControl *>(this + 1)); }
    __host__ __device__ int32_t *resident() const { return ids() + routes; }
    __host__ __device__ int32_t *staged() const { return ids() + 2 * routes; }
    __host__ __device__ int32_t *gpu() const { return ids() + 3 * routes; }
    __host__ __device__ float *scores() const { return reinterpret_cast<float *>(ids() + 4 * routes); }
    __host__ __device__ int32_t *homes() const { return ids() + 5 * routes; }
    int32_t stagedExperts[kMaxTopK], stagedSlots[kMaxTopK];
};

__device__ __forceinline__ void NativePublishStoreV41Q8(float x, block_q8_1 &q, int lane) {
    float maximum = fabsf(x);
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1)
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, mask));
    maximum = fmaxf(maximum, 1e-4f);
    const unsigned bits = __float_as_uint(maximum * (1.0f / 448.0f));
    const int exponent = int((bits >> 23) & 255) - 127 + int((bits & 0x7fffff) != 0);
    const float fp8Scale = exp2f(float(exponent));
    const float rounded = __bfloat162float(__float2bfloat16_rn(
        float(__nv_fp8_e4m3(fminf(448.f, fmaxf(-448.f, x / fp8Scale)))) * fp8Scale));
    float qMax = fabsf(rounded);
    float qSum = rounded;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        qMax = fmaxf(qMax, __shfl_xor_sync(0xffffffffu, qMax, mask));
        qSum += __shfl_xor_sync(0xffffffffu, qSum, mask);
    }
    const float qScale = qMax / 127.f;
    q.qs[lane] = qMax == 0.f ? 0 : int8_t(roundf(rounded / qScale));
    if (lane == 0) *reinterpret_cast<__half2 *>(&q) = __floats2half2_rn(qScale, qSum);
}

__global__ void PublishNativeMoe(NativeMoeControl *box, float *hostInput,
        const __nv_bfloat16 *input, const int32_t *indices, const float *scores,
        const int32_t *keys, const int32_t *slotKeys, int32_t *slots,
        unsigned long long *hits, unsigned long long *misses,
        int base, int experts, int hidden, int topk, bool publish = false,
        block_q8_1 *q8Out = nullptr) {
    // CTA 0 publishes the host payload and route metadata; extra CTAs prepare
    // the GPU's FP8-rounded Q8_1 activation concurrently with PCIe writes.
    if (blockIdx.x) {
        const int c = int(blockIdx.x - 1) * blockDim.x + threadIdx.x;
        if (c < hidden) {
            const float x = __bfloat162float(input[c]);
            NativePublishStoreV41Q8(x, q8Out[c >> 5], c & 31);
        }
        return;
    }
    // Resolve route residency first so full-graph single-token layers with
    // zero CPU routes skip the 20 KB mapped-host PCIe activation write.
    __shared__ int needHostInput;
    if (threadIdx.x < 32) {
        const int r = threadIdx.x, e = r < topk ? indices[r] : -1;
        const bool valid = r < topk && e >= 0 && e < experts;
        const int key = base + e;
        const int slot = valid ?
            fastllm::cuda::moe_admission::LoadAdmission(keys + key) : -1;
        const bool resident = valid && slot >= 0 && slotKeys[slot] == key;
        const unsigned activeMask = __ballot_sync(0xffffffff, valid);
        const unsigned mask = __ballot_sync(0xffffffff, resident);
        const int numActive = __popc(activeMask);
        const int numHits = __popc(mask);
        if (!r) { *hits += numHits; *misses += topk - numHits; }
        int selected = 0;
        if (publish) {
            selected = box->stagedByHits[numHits];
        }
        if (!r) {
            needHostInput = (!publish || (numActive - numHits > selected)) ? 1 : 0;
        }
        if (r < topk) {
            box->ids()[r] = e; box->scores()[r] = scores[r];
            box->resident()[r] = slots[r] = resident ? slot : -1;
            if (publish) {
                const int at = fastllm::cuda::dsv41_cache::NativeStagedSlot(mask, r, selected);
                box->staged()[r] = slots[topk + r] = at;
                box->gpu()[r] = slots[2 * topk + r] = resident || at >= 0 ? e : -1;
                if (at >= 0) {
                    slots[3 * topk + at] = e;
                    slots[4 * topk + at] = at;
                }
                if (!r) box->stagedCount = slots[5 * topk] = selected;
            }
        }
    }
    __syncthreads();
    if (needHostInput) {
        // Publish adjacent values together to amortize mapped-host store traffic.
        // Keep the per-thread system fences and block-wide publication ordering.
        if ((reinterpret_cast<uintptr_t>(input) & 7u) == 0 &&
            (reinterpret_cast<uintptr_t>(hostInput) & 15u) == 0) {
            for (int c = threadIdx.x * 4; c < hidden; c += blockDim.x * 4) {
                if (c + 3 < hidden) {
                    const uint2 packed = *reinterpret_cast<const uint2 *>(input + c);
                    const auto *p = reinterpret_cast<const __nv_bfloat162 *>(&packed);
                    const float2 a = __bfloat1622float2(p[0]), b = __bfloat1622float2(p[1]);
                    *reinterpret_cast<float4 *>(hostInput + c) = make_float4(a.x, a.y, b.x, b.y);
                } else {
                    for (int j = c; j < hidden; ++j) hostInput[j] = __bfloat162float(input[j]);
                }
            }
        } else {
            for (int c = threadIdx.x; c < hidden; c += blockDim.x)
                hostInput[c] = __bfloat162float(input[c]);
        }
    }
    __threadfence_system();
    if (publish) {
        __syncthreads();
        if (!threadIdx.x) atomicExch_system(&box->published, 1u);
    }
}

// A single CTA underutilizes PCIe when publishing a batch of activations.
// The following control kernel signals the host only after this grid completes.
template <typename T>
__global__ void CopyStandardMoeInput(float *host, float *device, const T *input, int count) {
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < count; c += blockDim.x * gridDim.x)
        host[c] = device[c] = ActivationTraits<T>::ToFloat(input[c]);
    __threadfence_system();
}

// Standard MoE publishes FP32 activations and retains unweighted expert
// outputs. Scheduling/control ownership is shared with the V4.1 mailbox.
template <typename T>
__global__ void PublishStandardMoe(NativeMoeControl *box, float *hostInput, float *deviceInput,
        const T *input, const int32_t *indices, const float *scores,
        const int32_t *keys, const int32_t *slotKeys, int32_t *slots,
        unsigned long long *hits, unsigned long long *misses,
        int base, int experts, int hidden, int rows, int topk,
        const int32_t *exchangeHomes = nullptr) {
    if (input) {
        for (int c = threadIdx.x; c < rows * hidden; c += blockDim.x)
            hostInput[c] = deviceInput[c] = ActivationTraits<T>::ToFloat(input[c]);
    }
    if (rows == 1) {
        if (threadIdx.x < 32) {
            const int r = threadIdx.x, e = r < topk ? indices[r] : -1, key = base + e;
            const bool valid = r < topk && e >= 0 && e < experts;
            const int slot = valid ?
                fastllm::cuda::moe_admission::LoadAdmission(keys + key) : -1;
            const bool resident = valid && slot >= 0 && slotKeys[slot] == key;
            const unsigned validMask = __ballot_sync(0xffffffffu, valid);
            const unsigned resMask = __ballot_sync(0xffffffffu, resident);
            const unsigned missMask = validMask & ~resMask;
            const int numHits = __popc(resMask);
            const int numMisses = __popc(missMask);
            if (!r) { *hits += numHits; *misses += numMisses; }
            if (r < topk) {
                box->ids()[r] = e; box->scores()[r] = scores[r];
                box->resident()[r] = slots[r] = resident ? slot : -1;
                if (exchangeHomes) box->homes()[r] = valid ? exchangeHomes[key] : -1;
                const int maxSel = box->stagedByHits[max(0, topk - numMisses)];
                const int selected = min(numMisses, maxSel);
                const bool isMiss = ((missMask >> r) & 1u) != 0;
                const int missRank = __popc(missMask & ((1u << r) - 1u));
                const int at = isMiss && missRank < selected ? missRank : -1;
                box->staged()[r] = slots[topk + r] = at;
                box->gpu()[r] = slots[2 * topk + r] = (resident || at >= 0) ? e : -1;
                if (at >= 0) { slots[3 * topk + at] = e; slots[4 * topk + at] = at; }
                if (!r) box->stagedCount = slots[5 * topk] = selected;
            }
        }
    } else for (int route = threadIdx.x; route < rows * topk; route += blockDim.x) {
        const int e = indices[route], key = base + e;
        const bool valid = e >= 0 && e < experts;
        int slot = valid ?
            fastllm::cuda::moe_admission::LoadAdmission(keys + key) : -1;
        if (slot >= 0 && slotKeys[slot] != key) slot = -1;
        box->ids()[route] = e; box->scores()[route] = scores[route];
        box->resident()[route] = slots[route] = slot;
        if (exchangeHomes) box->homes()[route] = valid ? exchangeHomes[key] : -1;
        if (valid) atomicAdd(slot >= 0 ? hits : misses, 1ULL);
    }
    __threadfence_system(); __syncthreads();
    if (!threadIdx.x) atomicExch_system(&box->published, 1u);
}

__global__ void ReduceStandardMailbox(const float *cpu, const float *resident, const float *staged,
        const int32_t *ids, const int32_t *residentSlots, const int32_t *gpu, const float *scores,
        float *output, int hidden, int topk, bool fused,
        bool cpuRowSummed = false, const int *cpuHasWork = nullptr) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y;
    if (col >= hidden) return;
    float sum = (cpuRowSummed && (!cpuHasWork || *cpuHasWork)) ? cpu[size_t(row) * hidden + col] : 0.0f;
    for (int k = 0; k < topk; ++k) {
        const int route = row * topk + k;
        if (ids[route] < 0) continue;
        if (cpuRowSummed && residentSlots[route] < 0 && gpu[route] < 0) continue;
        const float *source = residentSlots[route] >= 0 ? resident : gpu[route] >= 0 ? staged : cpu;
        const float value = source[size_t(route) * hidden + col];
        sum = fused ? __fmaf_rn(value, scores[route], sum) : __fadd_rn(sum, __fmul_rn(value, scores[route]));
    }
    output[row * hidden + col] = sum;
}

// Scored formats keep independent resident/staged output buffers. Their
// kernels may clear inactive routes, and the mailbox chooses exactly one
// producer for each route before the model's BF16 boundary.
__global__ void ReduceNativeScoredMailbox(const float *cpu, const float *resident,
        const float *staged, const int32_t *residentSlots, const int32_t *gpu,
        const int32_t *indices, __nv_bfloat16 *output, int hidden, int topk) {
    const int row = blockIdx.y, base = row * topk;
    cpu += size_t(base) * hidden; resident += size_t(base) * hidden; staged += size_t(base) * hidden;
    residentSlots += base; gpu += base; indices += base; output += size_t(row) * hidden;
    // EXL3 keeps the original route order on device. Resolve the source
    // once per CTA, not once per warp via the host-mapped mailbox.
    __shared__ const float *ordered[16];
    if(threadIdx.x<topk) {
        const int r=threadIdx.x; int rank=0;
        for(int j=0;j<topk;++j) rank+=indices[j]<indices[r] || (indices[j]==indices[r] && j<r);
        const float *source=gpu[r]<0?cpu:residentSlots[r]>=0?resident:staged;
        ordered[rank]=source+size_t(r)*hidden;
    }
    __syncthreads();
    const int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c>=hidden) return;
    float sum=0;
    for(int at=0;at<topk;++at) sum=__fadd_rn(sum,ordered[at][c]);
    output[c]=__float2bfloat16_rn(sum);
}

// Route ordering follows the arithmetic backend's capacity, independently
// of request boundaries. Native block-FP4 kernels accept the complete batch;
// adapters with bounded scratch retain their existing compute tiles.
static int NativeBatchTileRows(const OffloadLayout &layout, int rows) {
    // The route grid uses CUDA's y dimension. Keep its limit independent of
    // the request count and of the number of rows in a speculative proposal.
    if (layout.weightType == fastllm::EXL3 || layout.weightType == fastllm::DATA_GGUF_FORMAT) return rows;
    return std::min(rows, layout.weightType == fastllm::NVFP4_BLOCK_32_E8M0 ? 65535 / kMaxTopK : 8);
}
static bool NativeBatchSortRoutes(const OffloadLayout &layout) {
    // Compressed backends that group record identities themselves consume
    // original route IDs; do not repeat a quadratic ranking at publication.
    return layout.weightType != fastllm::EXL3 && layout.weightType != fastllm::DATA_GGUF_FORMAT;
}
__device__ int NativeBatchRouteRank(const int32_t *indices, int r, int rows, int topk, int tileRows = 8) {
    const int first = r / (tileRows * topk) * (tileRows * topk);
    const int end = min(rows * topk, first + tileRows * topk);
    int rank = first;
    for (int j = first; j < end; ++j)
        rank += indices[j] < indices[r] || (indices[j] == indices[r] && j < r);
    return rank;
}
__global__ void PublishNativeBatchMoe(NativeMoeControl *box, uint16_t *hostInput,
        const uint16_t *input, const int32_t *indices, const float *scores,
        const int32_t *keys, const int32_t *slotKeys, int32_t *slots, int32_t *routeMap,
        unsigned long long *hits, unsigned long long *misses,
        int base, int experts, int hidden, int rows, int topk, int tileRows, bool sorted,
        uint8_t *packed, block_q8_1 *q8Out = nullptr) {
    // CTA 0 publishes only the BF16 host payload and the route metadata.
    // Independent CTAs pack the GPU operand while the host writes drain.
    // The CPU never reads packed/q8Out; GPU consumers wait for this whole node.
    if (blockIdx.x) {
        const size_t col = size_t(blockIdx.x - 1) * blockDim.x + threadIdx.x;
        if (col < size_t(rows) * hidden) {
            const float x = __bfloat162float(reinterpret_cast<const __nv_bfloat16 *>(input)[col]);
            if (q8Out) {
                NativePublishStoreV41Q8(x, q8Out[col >> 5], int(col & 31));
            } else {
                dsv41::storeMX(packed + size_t(col / hidden) * 2 * hidden, hidden, int(col % hidden), x);
            }
        }
        return;
    }
    // Resolve route residency first so verify rows whose routed experts are
    // all GPU-resident skip mapped-host PCIe activation copies.
    __shared__ unsigned rowMissMask;
    if (!threadIdx.x) rowMissMask = 0u;
    __syncthreads();
    for (int r = threadIdx.x; r < rows * topk; r += blockDim.x) {
        const int expert = indices[r], key = base + expert;
        const bool valid = expert >= 0 && expert < experts;
        int slot = valid ?
            fastllm::cuda::moe_admission::LoadAdmission(keys + key) : -1;
        if (slot >= 0 && slotKeys[slot] != key) slot = -1;
        const int at = sorted ? NativeBatchRouteRank(indices, r, rows, topk, tileRows) : r;
        slots[at] = slot;
        routeMap[at] = sorted ? r % (tileRows * topk) : r;
        box->ids()[r] = expert; box->resident()[r] = slot; box->scores()[r] = scores[r];
        if (valid && slot < 0 && rows <= 32) {
            atomicOr(&rowMissMask, 1u << (r / topk));
        }
        atomicAdd(slot >= 0 ? hits : misses, 1ULL);
    }
    __syncthreads();
    // Coalesce writes to the mapped BF16 input before the CTA publication barrier.
    const bool partialCopy = (rows <= 32 && packed == nullptr);
    const unsigned missMask = rowMissMask;
    if (!partialCopy) {
        const size_t elements = size_t(rows) * hidden;
        if (((reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(hostInput)) & 15u) == 0 &&
            elements % 8 == 0) {
            for (size_t i = threadIdx.x; i < elements / 8; i += blockDim.x)
                reinterpret_cast<uint4 *>(hostInput)[i] = reinterpret_cast<const uint4 *>(input)[i];
        } else {
            for (size_t i = threadIdx.x; i < elements; i += blockDim.x) hostInput[i] = input[i];
        }
    } else if (missMask != 0u) {
        const bool vec8 = (((reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(hostInput)) & 15u) == 0) &&
            ((hidden & 7) == 0);
        const size_t rowVecs = size_t(hidden) >> 3;
        for (int row = 0; row < rows; ++row) {
            if (((missMask >> row) & 1u) == 0u) continue;
            const uint16_t *srcRow = input + size_t(row) * hidden;
            uint16_t *dstRow = hostInput + size_t(row) * hidden;
            if (vec8) {
                const uint4 *s = reinterpret_cast<const uint4 *>(srcRow);
                uint4 *d = reinterpret_cast<uint4 *>(dstRow);
                for (size_t i = threadIdx.x; i < rowVecs; i += blockDim.x) d[i] = s[i];
            } else {
                for (int i = threadIdx.x; i < hidden; i += blockDim.x) dstRow[i] = srcRow[i];
            }
        }
    }
    __threadfence_system(); __syncthreads();
    if (!threadIdx.x) atomicExch_system(&box->published, 1u);
}
__global__ void ReadNativeBatchPlan(const NativeMoeControl *box, const int32_t *indices,
        int32_t *staged, int32_t *gpu, int rows, int topk, bool sorted, int tileRows, int *uploads) {
    // Read the mapped upload list once, not from every refill CTA.
    // Record slots are shared by all routes of the same missed expert.
    if (uploads) {
        const int count = box->stagedCount;
        if (!threadIdx.x) uploads[2 * kMaxTopK] = count;
        if (threadIdx.x < count) {
            uploads[threadIdx.x] = box->stagedExperts[threadIdx.x];
            uploads[kMaxTopK + threadIdx.x] = box->stagedSlots[threadIdx.x];
        }
    }
    for (int r = threadIdx.x; r < rows * topk; r += blockDim.x) {
        staged[sorted ? NativeBatchRouteRank(indices, r, rows, topk, tileRows) : r] = box->staged()[r];
        gpu[r] = box->gpu()[r];
    }
}

// EXL3 consumes unsorted slots. Publish the selected upload list to device
// memory once, instead of every refill CTA fetching it across PCIe. In the
// usual empty case only one host word (stagedCount) is needed.
__global__ void ReadExl3Plan(const NativeMoeControl *box, const int32_t *indices, int32_t *slots, int routes) {
    const int count = box->stagedCount;
    const int tid = threadIdx.x;
    int *uploads = slots + 3 * routes;
    if (!tid) uploads[2 * kMaxTopK] = count;
    if (tid < count) {
        uploads[tid] = box->stagedExperts[tid];
        uploads[kMaxTopK + tid] = box->stagedSlots[tid];
    }
    // Same layout as box->staged(), using the graph's route count to
    // avoid a dependent PCIe read of box->routes.
    const int32_t *stagedRoutes = box->ids() + 2 * routes;
    for (int r = tid; r < routes; r += blockDim.x) {
        const int staged = count ? stagedRoutes[r] : -1;
        slots[routes + r] = staged;
        slots[2 * routes + r] = slots[r] >= 0 || staged >= 0 ? indices[r] : -1;
    }
}

__global__ void ReadNativeMoePlan(const NativeMoeControl *box, int32_t *staged, int32_t *gpu, int topk) {
    if (threadIdx.x < topk) {
        staged[threadIdx.x] = box->staged()[threadIdx.x];
        gpu[threadIdx.x] = box->gpu()[threadIdx.x];
    }
}

// Full replay waits only for CPU arithmetic: its producer submits no CUDA.
// One thread avoids issuing the same host-memory acquire from every Reduce CTA.
// Keep this as an explicit graph node so profiling separates waiting from math.
__global__ void WaitNativeMoe(const unsigned *ready) {
    unsigned value;
    do {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(value) : "l"(ready) : "memory");
        if (!value) __nanosleep(64);
#else
        value = *reinterpret_cast<const volatile unsigned *>(ready);
        __threadfence_system();
#endif
    } while (!value);
}

struct NativeMoeMemOps {
    decltype(&cuCtxGetCurrent) context = nullptr;
    decltype(&cuGraphAddBatchMemOpNode) add = nullptr;
    bool ready = false;
    NativeMoeMemOps() {
        ready = fastllm::cuda::DriverEntry("cuCtxGetCurrent", 4000, context) &&
                fastllm::cuda::DriverEntry("cuGraphAddBatchMemOpNode", 11070, add);
        if (!ready) (void)cudaGetLastError();
    }
    bool Append(unsigned *address, bool wait, unsigned value) const {
        cudaStreamCaptureStatus status;
        cudaGraph_t graph = nullptr;
        const cudaGraphNode_t *deps = nullptr;
        size_t count = 0;
        CUcontext ctx = nullptr;
        if (!ready || context(&ctx) != CUDA_SUCCESS ||
            FastllmCudaStreamGetCaptureDependencies(cudaStreamPerThread, &status, &graph, &deps, &count) != cudaSuccess ||
            status != cudaStreamCaptureStatusActive) return false;
        CUstreamBatchMemOpParams op{};
        if (wait) {
            op.waitValue.operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
            op.waitValue.address = reinterpret_cast<CUdeviceptr>(address);
            op.waitValue.value = value; op.waitValue.flags = CU_STREAM_WAIT_VALUE_EQ;
        } else {
            op.writeValue.operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
            op.writeValue.address = reinterpret_cast<CUdeviceptr>(address);
            op.writeValue.value = value;
        }
        CUDA_BATCH_MEM_OP_NODE_PARAMS params{ctx, 1, &op, 0};
        CUgraphNode node = nullptr;
        if (add(&node, reinterpret_cast<CUgraph>(graph),
                reinterpret_cast<const CUgraphNode *>(deps), count, &params) != CUDA_SUCCESS) return false;
        auto next = reinterpret_cast<cudaGraphNode_t>(node);
        return FastllmCudaStreamUpdateCaptureDependencies(cudaStreamPerThread, &next, 1,
                    cudaStreamSetCaptureDependencies) == cudaSuccess;
    }
};

struct NativeMoeMailbox {
    // A full graph orders each routed reduction before the next layer's
    // publication. Arithmetic scratch can be shared by compatible layers;
    // control, routing and CPU result mailboxes remain private. Keep each
    // shape alive until its last graph handle is released.
    struct ComputeScratch {
        float *partial = nullptr;
        fastllm::Data quantized, gate;
        fastllm::Data ggufWorkspace[2];
        ~ComputeScratch() { cudaFree(partial); }
        bool Init(const OffloadLayout &layout, int topk, int device, int rows) {
            const bool standard = !layout.deepSeekV41 && !layout.glm5;
            const int hidden = layout.hidden, routes = rows * topk;
            if (cudaMalloc(&partial, routes * hidden * sizeof(float) * (standard || layout.weightType==fastllm::EXL3 ? 2 : 1)) != cudaSuccess)
                return false;
            quantized.dataType = standard ? fastllm::FLOAT32 : fastllm::BFLOAT16;
            quantized.Resize({rows, hidden});
            quantized.ToDevice(fastllm::CUDA, {device}, false); quantized.Allocate(false);
            // GGUF owns separate resident/staged projection scratch below.
            // Only native experts consume this Gate buffer.
            if (standard || layout.weightType != fastllm::DATA_GGUF_FORMAT) {
                gate.dataType = standard ? fastllm::FLOAT32 : fastllm::BFLOAT16;
                // Standard GGUF kernels clear inactive routes. Parallel
                // resident/staged branches must not share activation scratch.
                gate.Resize({routes * (standard ? 2 : 1), layout.inter});
                gate.ToDevice(fastllm::CUDA, {device}, false); gate.Allocate(false);
            }
            if (layout.weightType == fastllm::DATA_GGUF_FORMAT) {
                const size_t bytes = standard ? FastllmCudaMoeGGUFCacheBatchWorkspaceBytes(hidden, layout.inter, rows, topk) :
                    FastllmCudaV41CanonicalGGUFCacheWorkspaceBytes(hidden, layout.inter, rows, topk);
                if (!bytes || bytes>INT_MAX) return false;
                // Resident and staged branches execute concurrently. Neither
                // quantization scratch nor activation storage may alias.
                for (int branch = 0; branch < 2; ++branch) {
                    auto &scratch = ggufWorkspace[branch];
                    scratch.dataType = fastllm::INT8; scratch.Resize({int(bytes)});
                    scratch.ToDevice(fastllm::CUDA, {device}, false); scratch.Allocate(false);
                }
            }
            return true;
        }
    };
    struct Layer {
        bool mixedMma = false;
        bool batchBlock32 = false;
        NativeMoeControl *host = nullptr, *mapped = nullptr;
        float *hostData = nullptr, *mappedData = nullptr;
        std::shared_ptr<ComputeScratch> compute;
        std::shared_ptr<PureBatchWorkspace> pure;
        int32_t *slots = nullptr; // resident, staged, GPU route IDs
        int32_t *routeMap = nullptr;
        cudaGraphExec_t exec = nullptr, finishExec = nullptr;
        cudaGraph_t fullGraph = nullptr;
        NativeMoeMailbox *owner = nullptr;
        int table = -1, modelLayer = -1;
        std::vector<fastllm::Data *> weights;
        cudaEvent_t uploadBegin = nullptr, uploadDone = nullptr;
        cudaEvent_t begin = nullptr, residentDone = nullptr, stagedBegin = nullptr, done = nullptr, completed = nullptr;
        std::array<const void *, 4> pointers{};
        fastllm::MoeDecodeOverlapScheduler cost;
        fastllm::MoeDecodeOverlapScheduler::GraphProbe probe;
        int hidden = 0, topk = 0, rows = 1, routes = 0, hits = 0, staged = 0, stagedRoutes = 0;
        bool timed = true, standard = false, sharedQ8Input = false;
        std::atomic<bool> pending{false}, submitted{false};
        ~Layer() {
            if (pending && completed) cudaEventSynchronize(completed);
            if (fullGraph) cudaGraphDestroy(fullGraph);
            if (exec) cudaGraphExecDestroy(exec);
            if (finishExec) cudaGraphExecDestroy(finishExec);
            for (auto e : {begin, residentDone, stagedBegin, done, completed, uploadBegin, uploadDone}) if (e) cudaEventDestroy(e);
            FastllmCudaHostFreeSafe(host); FastllmCudaHostFreeSafe(hostData); cudaFree(slots); cudaFree(routeMap);
        }
        bool Init(const OffloadLayout &layout, int selected, int device, int inputRows = 1, std::shared_ptr<ComputeScratch> shared = {}) {
            standard = !layout.deepSeekV41 && !layout.glm5;
            hidden = layout.hidden; topk = selected; rows = inputRows; routes = rows * topk;
            const bool devicePlan = !standard && (layout.weightType == fastllm::EXL3 ||
                layout.weightType == fastllm::DATA_GGUF_FORMAT ||
                (layout.deepSeekV41 && layout.planarMxfp4 && layout.weightType == fastllm::NVFP4_BLOCK_32_E8M0));
            const int uploadWords = devicePlan ? 2 * kMaxTopK + 1 : 0;
            const int slotWords = rows > 1 ? 3 * routes + uploadWords : 5 * routes + 1;
            host = static_cast<NativeMoeControl *>(dsv41::mappedHost(sizeof(*host) + size_t(routes) * 6 * sizeof(int32_t)));
            hostData = static_cast<float *>(dsv41::mappedHost(size_t(routes + rows) * hidden * sizeof(float)));
            if (!host || !hostData || cudaHostGetDevicePointer(&mapped, host, 0) != cudaSuccess ||
                cudaHostGetDevicePointer(&mappedData, hostData, 0) != cudaSuccess ||
                cudaMalloc(&slots, slotWords * sizeof(int32_t)) != cudaSuccess ||
                (!standard && rows > 1 && cudaMalloc(&routeMap, routes * sizeof(int32_t)) != cudaSuccess)) return false;
            new (host) NativeMoeControl{};
            host->routes = routes;
            std::fill_n(host->ids(), size_t(routes) * 6, int32_t(0));
            std::fill_n(hostData, (routes + rows) * hidden, 0.0f);
            for (auto *e : {&begin, &residentDone, &stagedBegin, &done, &completed, &uploadBegin, &uploadDone})
                if (cudaEventCreate(e) != cudaSuccess) return false;
            compute = std::move(shared);
            if (!compute) {
                compute = std::make_shared<ComputeScratch>();
                if (!compute->Init(layout, topk, device, rows)) return false;
            }
            return true;
        }
    };
    struct Request {
        Layer *work;
        FastllmMoeRoutePhase phase;
    };
    OffloadGroup &group;
    DeviceCache &cache;
    NativeMoeMemOps memops;
    std::unique_ptr<DecodeOverlapWorkspace> copy, fullCopy;
    std::map<int, std::unique_ptr<Layer>> layers;
    // Graphs for different verifier lengths coexist; never replace buffers
    // still referenced by an older captured graph.
    std::vector<std::unique_ptr<Layer>> fullLayers;
    using ScratchKey = std::array<int, 7>;
    std::map<ScratchKey, std::weak_ptr<ComputeScratch>> fullScratch;
    std::map<ScratchKey, std::weak_ptr<PureBatchWorkspace>> pureFullScratch;
    Layer *CreatePureFull(int table, const fastllm::Data &input, const fastllm::Data &index,
        const fastllm::Data &score, fastllm::Data &output, int layer, cudaGraph_t sharedGraph);
    std::thread dispatcher;
    std::vector<int> dispatcherCpus;
    // Request cleanup may release a draft graph on a consumer thread while
    // the executor creates or replays another graph owned by this mailbox.
    // Serialize handle ownership and timing retirement, separately from the
    // dispatch queue lock. Finish() is also called by the owning operations.
    std::recursive_mutex lifecycleMutex;
    std::mutex mutex;
    std::condition_variable wake, drained;
    std::deque<Request> queue;
    bool busy = false, stopping = false;
    std::atomic<bool> launchCanceled{false};
    std::exception_ptr error;
    Layer *previous = nullptr, *fullLast = nullptr;
    bool failed = false;

    NativeMoeMailbox(OffloadGroup &g, DeviceCache &c) : group(g), cache(c) {
        fastllm::HostMoePlacementScope placement(g.tableKeys.empty() ? nullptr : g.tableKeys.front());
        const auto cpus = fastllm::GetNumasCudaWorkerCpuSets({c.device});
        if (cpus.size() == 1) dispatcherCpus = cpus.front();
    }
    void Finish(bool observe) {
        std::lock_guard<std::recursive_mutex> lifecycle(lifecycleMutex);
        std::unique_lock<std::mutex> lock(mutex);
        drained.wait(lock, [&] { return queue.empty() && !busy; });
        auto failure = std::exchange(error, nullptr);
        lock.unlock();
        if (observe && previous) { Observe(*previous); previous = nullptr; }
        if (observe && fullLast) {
            // The full graph orders all routed reductions before the last one.
            // One completion protects every CPU result and timing sample.
            checkCudaErrors("Native full completion", cudaEventSynchronize(fullLast->completed));
            for (auto &entry : fullLayers) Observe(*entry, false);
            fullLast = nullptr;
        }
        if (failure) std::rethrow_exception(failure);
        if (cache.pageableSource) cache.pageableSource->Check();
    }
    ~NativeMoeMailbox() {
        try { Finish(true); } catch (...) {}
        { std::lock_guard<std::mutex> lock(mutex); stopping = true; }
        wake.notify_one();
        if (dispatcher.joinable()) dispatcher.join();
        cudaSetDevice(cache.device);
        layers.clear(); fullLayers.clear(); fullCopy.reset(); copy.reset();
    }
    bool GroupedCosts(const Layer &w) const {
        // The exchange CPU branch still reports per-route work.
        return w.mixedMma && !group.exchange;
    }

    bool CompressedBatch(const Layer &w) const {
        if (group.exchange) return false;
        const auto &layout = group.LayerLayout(w.table);
        if (layout.weightType == fastllm::EXL3) return true;
        if (layout.deepSeekV41 && layout.weightType == fastllm::DATA_GGUF_FORMAT) {
            return FastllmCudaV41GGUFGroupedType(layout.gateGgmlType) &&
                   FastllmCudaV41GGUFGroupedType(layout.downGgmlType);
        }
        return false;
    }

    void Observe(Layer &w, bool synchronize = true) {
        if (!w.pending) return;
        if (synchronize) checkCudaErrors("Native mailbox completion", cudaEventSynchronize(w.completed));
        if (!w.timed) { w.pending = false; return; }
        float ms = 0;
        if (w.hits) {
            checkCudaErrors("Native resident timing", cudaEventElapsedTime(&ms, w.begin, w.residentDone));
            w.cost.residentExpert.Observe(ms * 1000 / w.hits);
        }
        if (w.staged) {
            checkCudaErrors("Native upload timing", cudaEventElapsedTime(&ms, w.fullGraph ? w.uploadBegin : copy->copyStart,
                w.fullGraph ? w.uploadDone : copy->copyDone));
            w.cost.copiedExpert.Observe(ms * 1000 / w.staged);
            checkCudaErrors("Native staged timing", cudaEventElapsedTime(&ms, w.fullGraph ? w.uploadDone : w.stagedBegin, w.done));
            const int units = w.rows == 1 || GroupedCosts(w) || CompressedBatch(w) ? w.staged : w.stagedRoutes;
            w.cost.stagedExpert.Observe(ms * 1000 / units);
        }
        w.pending = false;
    }
    void Run() {
        // Excludes expert worker cores and respects the caller's allowed mask.
        fastllm::BindNumasWorkerCpuSet(dispatcherCpus);
        cudaSetDevice(cache.device);
        for (;;) {
            Request r;
            {
                std::unique_lock<std::mutex> lock(mutex);
                wake.wait(lock, [&] { return stopping || !queue.empty(); });
                if (stopping && queue.empty()) return;
                r = std::move(queue.front()); queue.pop_front(); busy = true;
            }
            // Cancellation and normal/error completion release the dispatcher
            // through one path, so a rejected launch cannot strand Finish().
            struct CompleteRequest {
                NativeMoeMailbox &mailbox;
                ~CompleteRequest() {
                    { std::lock_guard<std::mutex> lock(mailbox.mutex); mailbox.busy = false; }
                    mailbox.drained.notify_all();
                }
            } completion{*this};
            auto &w = *r.work;
            auto &box = *w.host;
            const bool full = w.fullGraph != nullptr;
            // Publication is downstream of the preceding layer's reduction,
            // so its DMA scratch and timing events can now be reused.
            try {
                unsigned polls = 0;
                const double deadline = HybridNowUs() + 30000000;
                bool canceled = false;
                while (!__atomic_load_n(&box.published, __ATOMIC_ACQUIRE)) {
                    if (full && launchCanceled.load(std::memory_order_acquire)) {
                        canceled = true;
                        break;
                    }
                    if ((++polls & 65535) == 0 && HybridNowUs() > deadline)
                        throw std::runtime_error("Native mailbox GPU publication timed out.");
#if defined(__x86_64__)
                __builtin_ia32_pause();
#else
                std::this_thread::yield();
#endif
                }
                if (canceled) continue;
                if (!full) {
                    if (previous) Observe(*previous);
                    previous = &w;
                }
                const auto &layout = group.LayerLayout(w.table);
                if (w.rows > 1) {
                    RunBatch(w, r.phase, layout);
                    __atomic_store_n(&box.computed, 1u, __ATOMIC_RELEASE);
                    continue;
                }
                int hits = 0, activeRoutes = 0;
                std::array<int, kMaxTopK> order{};
                for (int i = 0; i < w.topk; ++i) {
                    const int e = box.ids()[i];
                    fastllm::AssertInFastLLM(e >= -1 && e < layout.experts,
                                           "Native mailbox invalid expert ID.");
                    if (e < 0) {
                        if (!full) { box.gpu()[i] = -1; box.staged()[i] = -1; }
                        continue;
                    }
                    ++activeRoutes;
                    if (box.resident()[i] >= 0) {
                        if (!full) order[hits] = i;
                        ++hits;
                    }
                    if (!full) {
                        box.gpu()[i] = box.resident()[i] >= 0 ? e : -1;
                        box.staged()[i] = -1;
                    }
                }
                int next = hits;
                for (int i = 0; !full && i < w.topk; ++i)
                    if (box.ids()[i] >= 0 && box.resident()[i] < 0) order[next++] = i;
                cache.frequency->Observe(w.table * layout.experts, box.ids(), w.topk);
                const int activeMisses = activeRoutes - hits;
                const int staged = full ? box.stagedCount : std::min(activeMisses, w.cost.SelectDecodeMisses(activeMisses, hits));
                for (int i = 0; !full && i < staged; ++i) {
                    const int route = order[hits + i];
                    box.staged()[route] = i; box.gpu()[route] = box.ids()[route];
                }
                w.hits = hits; w.staged = staged;
                double cpuUs = 0;
                auto upload = [&] {
                    if (full) return;
                    const double start = HybridNowUs();
                    for (int i = 0; i < staged; ++i)
                        copy->CopyExpert(group, w.table, box.ids()[order[hits + i]], i, staged);
                    w.cost.dispatch.Observe(HybridNowUs() - start);
                    // Record a CUDA-visible dependency before letting the
                    // caller enqueue its result graph. A graph memory wait
                    // must never be the only ordering edge to external DMA.
                    ReadNativeMoePlan<<<1, 32, 0, copy->copyStream>>>(w.mapped,
                        w.slots+w.topk, w.slots+2*w.topk, w.topk);
                    if (staged) {
                        checkCudaErrors("Native mailbox input", cudaStreamWaitEvent(copy->copyStream, w.begin, 0));
                        checkCudaErrors("Native staged begin", cudaEventRecord(w.stagedBegin, copy->copyStream));
                        Compute(w, layout, copy->records, w.slots+w.topk,
                            static_cast<const float *>(w.pointers[2]), copy->copyStream);
                    }
                    checkCudaErrors("Native staged done", cudaEventRecord(w.done, copy->copyStream));
                    w.submitted.store(true, std::memory_order_release);
                };
                upload();
                const int cpuRoutes = activeRoutes - hits - staged;
                if (group.exchange) {
                    cpuUs = RunExchangeCpu(w, layout, cpuRoutes);
                } else if (cpuRoutes > 0) {
                    std::lock_guard<std::mutex> cpuPoolLock(HostMoePoolMutex());
                    fastllm::NumasMoeDecodeExpertsWithOverlap(w.hostData, w.hostData + w.hidden,
                        w.weights.data(), box.ids(), box.gpu(), w.topk, w.modelLayer, {},
                        w.standard ? nullptr : box.scores(), layout.swigluLimit, 32, &cpuUs);
                }
                if (cpuRoutes > 0) w.cost.ObserveDecodeCpu(cpuRoutes, cpuUs);
                ++w.cost.calls;
                {
                    const uint64_t d[8] = {1, uint64_t(activeRoutes), uint64_t(hits), uint64_t(activeMisses),
                        uint64_t(hits+staged), uint64_t(cpuRoutes), uint64_t(hits), 0};
                    for (int i = 0; i < 8; ++i) {
                        cache.cooperativeStats[i] += d[i];
                        if (r.phase != FastllmMoeRoutePhase::Unspecified) cache.phaseStats[int(r.phase)][i] += d[i];
                    }
                }
            } catch (...) {
                std::lock_guard<std::mutex> lock(mutex);
                if (!error) error = std::current_exception();
                // Release the graph before reporting the failure on the main
                // thread. Invalid output is never returned as a successful step.
                box.cpuHasWork = 0;
                std::fill_n(w.hostData + w.rows * w.hidden, w.routes * w.hidden, 0.0f);
                if (w.rows > 1 && !__atomic_load_n(&box.planned, __ATOMIC_ACQUIRE)) {
                    std::fill_n(box.staged(), w.routes, -1); std::fill_n(box.gpu(), w.routes, -1);
                    box.stagedCount = 0;
                    __atomic_store_n(&box.planned, 1u, __ATOMIC_RELEASE);
                }
                if (!full) {
                    std::fill_n(box.gpu(), w.topk, -1); std::fill_n(box.staged(), w.topk, -1);
                    ReadNativeMoePlan<<<1, 32, 0, copy->copyStream>>>(w.mapped,
                        w.slots+w.topk, w.slots+2*w.topk, w.topk);
                    cudaEventRecord(w.done, copy->copyStream);
                    w.submitted.store(true, std::memory_order_release);
                }
            }
            __atomic_store_n(&box.computed, 1u, __ATOMIC_RELEASE);
        }
    }
    double RunExchangeCpu(Layer &w, const OffloadLayout &layout, int cpuRoutes) {
        auto &box = *w.host;
        if (cpuRoutes <= 0) {
            box.cpuHasWork = 0;
            return 0.0;
        }
        auto &x = *group.exchange;
#ifdef USE_NUMAS
        if (x.numa && x.prefillNumaWorkers.empty()) {
            x.prefillNumaWorkers = fastllm::GetNumasExpertWorkerIds();
            if (x.prefillNumaNodes <= 0) x.prefillNumaNodes = int(x.prefillNumaWorkers.size());
        }
#endif
        const int base = w.table * layout.experts;
        const int nodes = x.prefillNumaNodes > 0 ? x.prefillNumaNodes : 1;
        static thread_local std::vector<int> taskByExpert, cursors, routeOrder;
        static thread_local std::vector<fastllm::HostNVFP4PrefillTask> cpuTasks;
        // Bucket CPU routes in first-use order. The home is stable until the
        // graph completes, even when many verification rows share an expert.
        taskByExpert.assign(layout.experts, -1);
        cpuTasks.clear();
        for (int r = 0; r < w.routes; ++r) {
            const int e = box.ids()[r];
            if (e < 0 || box.gpu()[r] >= 0) continue;
            int &task = taskByExpert[e];
            if (task < 0) {
                const int home = box.homes()[r];
                fastllm::AssertInFastLLM(home >= 0 && size_t(home) < x.payloads.size() / 2,
                    "Native exchange mailbox missing host home for CPU route.");
                const size_t wi = 2 * (size_t(base) + e), pi = 2 * size_t(home);
                task = int(cpuTasks.size());
                cpuTasks.push_back({x.tensors[wi], x.tensors[wi + 1],
                    x.payloads[pi].get(), x.payloads[pi + 1].get(),
                    nullptr, 0, x.numa ? (home % nodes) : 0});
            }
            ++cpuTasks[task].count;
        }
        cursors.resize(cpuTasks.size());
        routeOrder.resize(w.routes);
        int offset = 0;
        for (size_t i = 0; i < cpuTasks.size(); ++i) {
            cursors[i] = offset;
            cpuTasks[i].order = routeOrder.data() + offset;
            offset += cpuTasks[i].count;
        }
        fastllm::AssertInFastLLM(offset == cpuRoutes, "Exchange CPU route count mismatch.");
        for (int r = 0; r < w.routes; ++r) {
            const int e = box.ids()[r];
            if (e >= 0 && box.gpu()[r] < 0) routeOrder[cursors[taskByExpert[e]]++] = r;
        }
        static const std::vector<std::vector<int>> emptyWorkers;
        double elapsed = 0.0;
        {
            std::lock_guard<std::mutex> cpuPoolLock(HostMoePoolMutex());
            const double begin = HybridNowUs();
            fastllm::HostNVFP4PrefillGrouped(
                cpuTasks, w.hostData, box.scores(),
                w.hostData + size_t(w.rows) * w.hidden,
                w.rows, w.topk, w.hidden, layout.inter,
                fastllm::FLOAT32,
                x.numa ? x.prefillNumaWorkers : emptyWorkers);
            elapsed = HybridNowUs() - begin;
        }
        box.cpuHasWork = 1;
        return elapsed;
    }
    void RunBatch(Layer &w, FastllmMoeRoutePhase phase, const OffloadLayout &layout) {
        auto &box = *w.host;
        const bool probe = w.fullGraph ? w.probe.Due(w.cost.calls, w.table, w.timed) : w.cost.PeriodicProbe();
        const bool grouped = GroupedCosts(w) || w.batchBlock32;
        fastllm::VerifyPlan plan{box.staged(), box.gpu(), box.stagedExperts, box.stagedSlots};
        using Upload = fastllm::VerifyPlan::Upload;
        if (CompressedBatch(w)) plan.upload = Upload::BatchExperts;
        else if (w.batchBlock32 || (layout.deepSeekV41 && layout.weightType == fastllm::DATA_GGUF_FORMAT && !group.exchange))
            plan.upload = Upload::BatchRoutes;
        if (!fastllm::PlanVerification(w.cost, grouped, probe, layout.experts, w.routes,
                                       box.ids(), box.resident(), plan))
            fastllm::ErrorInFastLLM("Native verifier mailbox invalid expert ID.");
        w.hits = plan.hits;
        w.staged = plan.count;
        w.stagedRoutes = plan.stagedRoutes;
        const int activeRoutes = plan.active;
        box.stagedCount = w.staged;
        // The CPU producer publishes a complete immutable plan and submits no
        // CUDA work. The graph can already execute shared and resident experts.
        __atomic_store_n(&box.planned, 1u, __ATOMIC_RELEASE);
        // Duplex target: count reuse across verifier tokens, but still
        // deduplicate routes within each token. Only admit at step end.
        const int stride = cache.mappedBlock32Swap ? w.topk : w.routes;
        for (int i = 0; i < w.routes; i += stride)
            cache.frequency->Observe(w.table * layout.experts, box.ids() + i, stride);
        const int cpuRoutes = activeRoutes - w.hits - w.stagedRoutes;
        if (group.exchange) {
            const double cpuUs = RunExchangeCpu(w, layout, cpuRoutes);
            if (cpuRoutes > 0) w.cost.cpuExpert.Observe(cpuUs / cpuRoutes);
        } else if (cpuRoutes > 0) {
            std::lock_guard<std::mutex> cpuPoolLock(HostMoePoolMutex());
            const double begin = HybridNowUs();
            // Cache preparation already validated every immutable weight.
            // Reuse that result, as the segmented verifier does, instead of
            // scanning every expert again on each layer's critical path.
            if (layout.standardFp8Graph && w.rows == 4)
                fastllm::NumasMoeGroupedExpertsBatch(w.hostData, w.hostData + w.rows * w.hidden,
                    w.rows, w.weights.data(), box.ids(), box.gpu(), w.topk, w.modelLayer);
            else if (w.standard) fastllm::NumasMoeDecodeExpertsBatch(w.hostData,
                w.hostData + w.rows * w.hidden, w.rows, w.weights.data(), w.weights.size(),
                box.ids(), box.gpu(), box.scores(), w.topk, w.modelLayer);
            else fastllm::NumasMoeVerifyExpertsWithOverlap(
                reinterpret_cast<const uint16_t *>(w.hostData),
                w.hostData + w.rows * w.hidden, w.rows, w.weights.data(), w.weights.size(),
                box.ids(), box.gpu(), box.scores(), w.topk, w.modelLayer, layout.swigluLimit,
                true, 32, {}, nullptr, group.cpuDecodeReady);
            const int units = grouped ? plan.misses - w.staged : cpuRoutes;
            const double elapsed = HybridNowUs() - begin;
            if (!w.batchBlock32 && plan.upload != Upload::Pipelined && cpuRoutes < int(w.cost.decodeCpu.size()))
                w.cost.ObserveDecodeCpu(cpuRoutes, elapsed);
            else w.cost.cpuExpert.Observe(elapsed / units);
        }
        ++w.cost.calls;
        const uint64_t d[8] = {1, uint64_t(activeRoutes), uint64_t(w.hits), uint64_t(activeRoutes-w.hits),
            uint64_t(w.hits+w.stagedRoutes), uint64_t(cpuRoutes), uint64_t(w.hits), 0};
        for (int i = 0; i < 8; ++i) {
            cache.cooperativeStats[i] += d[i];
            if (phase != FastllmMoeRoutePhase::Unspecified) cache.phaseStats[int(phase)][i] += d[i];
        }
    }
    bool ComputeStandard(Layer &w, const OffloadLayout &layout, const uint8_t *records,
            const int32_t *slots, const float *scores, bool resident) {
        const int branch = resident ? 0 : 1;
        const bool indexedRows = group.exchange || ((w.rows == 1 || w.rows == 4) && layout.swigluLimit > 0);
        if (layout.standardFp8Graph && layout.weightType == fastllm::FP8_E4M3 && indexedRows &&
            layout.gateBlockM == 128 && layout.gateBlockK == 128 &&
            layout.downBlockM == 128 && layout.downBlockK == 128 &&
            w.hidden % 256 == 0 && layout.inter % 256 == 0) {
            const auto view = resident ? FP8CacheView(layout, cache.fp8Pointers, cache.PointerStride())
                                       : FP8CacheView(layout, fullCopy->fp8Pointers, fullCopy->expertReady.size());
            const size_t offset = size_t(branch) * w.routes;
            return FastllmCudaMoeFP8IndexedProjections(
                static_cast<const float *>(w.compute->quantized.cudaData),
                static_cast<float *>(w.compute->gate.cudaData) + offset * layout.inter,
                w.compute->partial + offset * w.hidden, view, slots,
                w.rows, w.topk, w.hidden, layout.inter, layout.swigluLimit);
        }
        if (layout.weightType == fastllm::NVFP4_BLOCK_16_E4M3 && w.rows > 1 &&
                SupportsNVFP4WideDecode(layout)) {
            fastllm::Data gate;
            gate.FakeFrom(w.compute->gate, size_t(branch) * w.routes * layout.inter * sizeof(float));
            gate.Resize({w.routes, layout.inter});
            FastllmCudaMoeGGUFCacheView view{};
            view.records = records; view.routeSlots = slots;
            view.recordStride = layout.recordStride; view.downOffset = layout.downOffset;
            view.hidden = w.hidden; view.inter = layout.inter; view.routeCount = w.routes;
            view.slotOffsets = resident ? cache.slotOffsets : nullptr;
            return ComputeNVFP4Batch(w.compute->quantized, gate, layout, view, w.topk,
                w.compute->partial + size_t(branch) * w.routes * w.hidden);
        }
        if (layout.weightType == fastllm::DATA_GGUF_FORMAT && w.rows > 1) {
            // Keep verifier rows in the same projection launch. Splitting
            // them into single-row graphs repeats quantization and dispatch
            // work that the ordinary hybrid batch backend already shares.
            fastllm::Data gate, dummy;
            gate.FakeFrom(w.compute->gate, size_t(branch) * w.routes * layout.inter * sizeof(float));
            gate.Resize({w.routes, layout.inter});
            FastllmCudaMoeGGUFCacheView view{records, slots,
                layout.recordStride, layout.downOffset, layout.gateGgmlType, layout.downGgmlType,
                w.hidden, layout.inter, w.compute->ggufWorkspace[branch].cudaData,
                size_t(w.compute->ggufWorkspace[branch].GetBytes()), resident ? cache.slotOffsets : nullptr};
            SetStandardGGUFLayout(group, w.table, view);
            view.exactSubwarp = group.qwen38FlashNext && w.rows > 1;
            if (w.sharedQ8Input) view.preparedQ8Input = w.compute->ggufWorkspace[0].cudaData;
            return ComputeGGUFExperts(w.compute->quantized, gate, dummy, layout, view, scores,
                w.topk, w.compute->partial + size_t(branch) * w.routes * w.hidden);
        }
        for (int row = 0; row < w.rows; ++row) {
            fastllm::Data input, gate, dummy;
            input.FakeFrom(w.compute->quantized, size_t(row) * w.hidden * sizeof(float));
            input.Resize({1, w.hidden});
            gate.FakeFrom(w.compute->gate, (size_t(branch) * w.routes + row * w.topk) * layout.inter * sizeof(float));
            gate.Resize({w.topk, layout.inter});
            float *partial = w.compute->partial + (size_t(branch) * w.routes + row * w.topk) * w.hidden;
            if (layout.weightType == fastllm::DATA_GGUF_FORMAT) {
                FastllmCudaMoeGGUFCacheView view{records, slots + row * w.topk,
                    layout.recordStride, layout.downOffset, layout.gateGgmlType, layout.downGgmlType,
                    w.hidden, layout.inter, w.compute->ggufWorkspace[branch].cudaData,
                    size_t(w.compute->ggufWorkspace[branch].GetBytes()), resident ? cache.slotOffsets : nullptr};
                SetStandardGGUFLayout(group, w.table, view);
                // The mailbox reads this branch's partials only for staged routes.
                view.preserveMissing = !resident && w.rows == 1;
                view.exactSubwarp = group.qwen38FlashNext && w.rows > 1;
                if (w.sharedQ8Input) view.preparedQ8Input = w.compute->ggufWorkspace[0].cudaData;
                if (!ComputeGGUFExperts(input, gate, dummy, layout, view,
                        scores + row * w.topk, w.topk, partial)) return false;
            } else {
                DeviceCache view;
                view.records = const_cast<uint8_t *>(records); view.routeSlots = const_cast<int32_t *>(slots + row * w.topk);
                if (layout.standardFp8Graph) {
                    const auto *staging = resident ? nullptr : fullCopy.get();
                    view.slots = resident ? cache.slots : staging->expertReady.size();
                    view.metadataSlots = resident ? cache.metadataSlots : 0;
                    view.fp8Pointers = resident ? cache.fp8Pointers : staging->fp8Pointers;
                    fastllm::Data output(fastllm::FLOAT32, {1, w.hidden}, fastllm::CUDA, partial);
                    if (!ComputeFP8Cache(input, gate, output, layout, view, scores + row * w.topk, w.topk,
                                         partial))
                        return false;
                } else if (!ComputeNVFP4Cache(input, gate, dummy, layout, view, scores + row * w.topk, w.topk,
                                              partial))
                    return false;
            }
        }
        return true;
    }
    bool PublishStandard(Layer &w, const OffloadLayout &layout, const fastllm::Data &input,
            const fastllm::Data &index, const fastllm::Data &score) {
        auto launch = [&](auto *typed) {
            float *deviceInput = static_cast<float *>(w.compute->quantized.cudaData);
            const int count = w.rows * w.hidden;
            if (w.rows > 1 && count > 4096) {
                CopyStandardMoeInput<<<std::min(64, (count + 255) / 256), 256, 0, cudaStreamPerThread>>>(
                    w.mappedData, deviceInput, typed, count);
                typed = nullptr;
            }
            PublishStandardMoe<<<1, 256, 0, cudaStreamPerThread>>>(w.mapped, w.mappedData,
                deviceInput, typed,
                static_cast<const int32_t *>(index.cudaData), static_cast<const float *>(score.cudaData),
                cache.keyToSlot, cache.slotKeys, w.slots, cache.hitCount, cache.totalMissCount,
                w.table * layout.experts, layout.experts, w.hidden, w.rows, w.topk,
                group.exchange ? group.exchange->view.homes : nullptr);
        };
        switch (input.dataType) {
        case fastllm::FLOAT16: launch(static_cast<const half *>(input.cudaData)); break;
        case fastllm::BFLOAT16: launch(static_cast<const __nv_bfloat16 *>(input.cudaData)); break;
        case fastllm::FLOAT32: launch(static_cast<const float *>(input.cudaData)); break;
        default: return false;
        }
        return cudaGetLastError() == cudaSuccess;
    }
    static bool ComputeBatch(Layer &w, const OffloadLayout &layout, const uint8_t *records,
            const int32_t *slots, const float *scores) {
        if (w.mixedMma)
            return dsv41::launchGrouped(w.compute->quantized.cudaData, w.compute->gate.cudaData,
                records, slots, w.routeMap, scores, w.compute->partial, w.routes,
                w.hidden, layout.inter, w.topk, layout.recordStride, layout.downOffset,
                layout.swigluLimit, FastllmCudaBFloat16SiluTable());
        const int tileRows = NativeBatchTileRows(layout, w.rows);
        for (int first = 0; first < w.rows; first += tileRows) {
            const int rows = std::min(tileRows, w.rows - first), base = first * w.topk;
            fastllm::Data input, gate, dummy;
            input.FakeFrom(w.compute->quantized, size_t(first) * w.hidden * 2); input.Resize({rows, w.hidden});
            gate.FakeFrom(w.compute->gate, size_t(base) * layout.inter * 2); gate.Resize({rows*w.topk, layout.inter});
            FastllmCudaMoeGGUFCacheView view{};
            view.records = records; view.routeSlots = const_cast<int32_t *>(slots + base);
            view.routeMap = w.routeMap ? w.routeMap + base : nullptr; view.routeCount = rows * w.topk;
            if (!ComputeBatchExperts(input, gate, dummy, layout, view, scores + base,
                    w.topk, w.compute->partial + size_t(base) * w.hidden, true)) return false;
        }
        return true;
    }
    bool ComputeGGUF(Layer &w, const OffloadLayout &layout, const uint8_t *records,
                     const int32_t *slots, const float *scores, bool resident) {
        const int branch = resident ? 0 : 1;
        FastllmCudaMoeGGUFCacheView view{records, const_cast<int32_t *>(slots),
            layout.recordStride, layout.downOffset, layout.gateGgmlType, layout.downGgmlType,
            layout.hidden, layout.inter, w.compute->ggufWorkspace[branch].cudaData,
            size_t(w.compute->ggufWorkspace[branch].GetBytes()), resident ? cache.slotOffsets : nullptr};
        view.routeMap = w.routeMap; view.routeCount = w.routes;
        if (w.sharedQ8Input) view.preparedQ8Input = w.compute->ggufWorkspace[0].cudaData;
        // The resident, staged and CPU branches own disjoint routes.
        view.preserveMissing = true;
        if (!resident) view.maxGroups = std::min(w.routes, kMaxTopK);
        return FastllmCudaMoeV41CanonicalGGUFCacheCompute(w.compute->quantized,
            view, scores, w.topk, layout.swigluLimit, w.compute->partial);
    }
    static void Compute(Layer &w, const OffloadLayout &layout, const uint8_t *records,
            const int32_t *slots, const float *scores, cudaStream_t stream, bool resident = false) {
        if (layout.weightType==fastllm::EXL3) {
            // Resident, staged and shared experts have independent scratch;
            // their captured branches can execute concurrently.
            fastllm::AssertInFastLLM(stream==cudaStreamPerThread && w.owner,
                "EXL3 mailbox requires the full-graph compute stream");
            fastllm::AssertInFastLLM(FastllmCudaExl3Cache(w.compute->quantized, records, slots,
                resident ? w.owner->cache.slotOffsets : nullptr, layout.recordStride, layout.downOffset,
                layout.inter, layout.gateBlockK, layout.downBlockK, scores, w.topk, layout.swigluLimit,
                w.compute->partial + (resident ? 0 : size_t(w.routes) * w.hidden),
                resident ? 0 : 1, w.routeMap, w.routes, w.rows > 1), "EXL3 graph expert compute failed");
            return;
        }
        // The single-row mailbox has no route map. Keep native Blackwell
        // and non-planar dispatch intact; padded MMA also handles misses.
        if (FastllmCudaRuntimeArch() < 100 && CanUsePlanarMxfp4Mma(layout)) {
            LaunchPlanarMxfp4(w.compute->quantized, w.compute->gate, layout, records, slots,
                scores, w.topk, w.compute->partial, nullptr, w.topk, stream);
            return;
        }
        if (resident && w.hidden % 256 == 0 && layout.inter % 32 == 0 && FastllmCudaRuntimeArch() == 120) {
            if (layout.planarMxfp4)
                fastllm::cuda::dsv41_cache::LaunchPlanarGateResident(
                    static_cast<const __nv_bfloat16 *>(w.compute->quantized.cudaData), slots, records, scores,
                    static_cast<__nv_bfloat16 *>(w.compute->gate.cudaData), w.hidden, layout.inter, w.topk,
                    layout.recordStride, layout.swigluLimit, FastllmCudaBFloat16SiluTable(), stream);
            else
                fastllm::cuda::dsv41_cache::GateResident<false><<<dim3(layout.inter / 32, w.topk), 512, 0, stream>>>(
                    static_cast<const __nv_bfloat16 *>(w.compute->quantized.cudaData), slots, records, scores,
                    static_cast<__nv_bfloat16 *>(w.compute->gate.cudaData), w.hidden, layout.inter,
                    layout.recordStride, layout.swigluLimit, FastllmCudaBFloat16SiluTable());
        } else fastllm::cuda::dsv41_cache::Gate<<<dim3(layout.inter / 32, w.topk), 512, 0, stream>>>(
            static_cast<const __nv_bfloat16 *>(w.compute->quantized.cudaData), slots, records,
            scores, static_cast<__nv_bfloat16 *>(w.compute->gate.cudaData),
            w.hidden, layout.inter, layout.recordStride, layout.swigluLimit, 1, nullptr, layout.planarMxfp4, nullptr, FastllmCudaBFloat16SiluTable());
        fastllm::cuda::dsv41_cache::Down<<<dim3(w.hidden / 8, w.topk), 128, 0, stream>>>(
            static_cast<const __nv_bfloat16 *>(w.compute->gate.cudaData), slots, records, w.compute->partial,
            w.hidden, layout.inter, layout.recordStride, layout.downOffset, nullptr, layout.planarMxfp4);
    }
    bool Capture(Layer &w, int table, const fastllm::Data &input,
            const fastllm::Data &index, const fastllm::Data &score, fastllm::Data &output) {
        for (auto *e : {&w.exec, &w.finishExec}) {
            if (*e) cudaGraphExecDestroy(*e);
            *e = nullptr;
        }
        const auto &layout = group.LayerLayout(table);
        auto capture = [&](cudaGraphExec_t &exec, const std::function<bool()> &body) {
            if (!fastllm::GraphCaptureScope::Allowed() ||
            cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return false;
            const bool ok = body();
            cudaGraph_t graph = nullptr;
            const auto end = cudaStreamEndCapture(cudaStreamPerThread, &graph);
            const bool ready = ok && end == cudaSuccess && graph &&
                cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess;
            if (graph) cudaGraphDestroy(graph);
            if (!ready) (void)cudaGetLastError();
            return ready;
        };
        if (!capture(w.exec, [&] {
            PublishNativeMoe<<<1, w.hidden >= 4096 ? 512 : 256, 0, cudaStreamPerThread>>>(w.mapped, w.mappedData,
                static_cast<const __nv_bfloat16 *>(input.cudaData), static_cast<const int32_t *>(index.cudaData),
                static_cast<const float *>(score.cudaData), cache.keyToSlot, cache.slotKeys, w.slots,
                cache.hitCount, cache.totalMissCount, table * layout.experts, layout.experts, w.hidden, w.topk);
            if (!memops.Append(&w.mapped->published, false, 1)) return false;
            if (!FastllmCudaDeepSeekV41QuantizeActivation(input, w.compute->quantized)) return false;
            if (cudaEventRecordWithFlags(w.begin, cudaStreamPerThread, cudaEventRecordExternal) != cudaSuccess) return false;
            Compute(w, layout, cache.records, w.slots, static_cast<const float *>(score.cudaData), cudaStreamPerThread, true);
            return cudaGetLastError() == cudaSuccess &&
                cudaEventRecordWithFlags(w.residentDone, cudaStreamPerThread, cudaEventRecordExternal) == cudaSuccess;
        })) return false;
        if (!capture(w.finishExec, [&] {
            // External GPU work is joined by an event before this graph is
            // launched. Only CPU arithmetic can still be pending here.
            if (!memops.Append(&w.mapped->computed, true, 1)) return false;
            fastllm::cuda::dsv41_cache::Reduce<<<(w.hidden+255)/256, 256, 0, cudaStreamPerThread>>>(
                w.mappedData+w.hidden, w.compute->partial, w.slots+2*w.topk, static_cast<const int32_t *>(index.cudaData),
                static_cast<__nv_bfloat16 *>(output.cudaData), w.hidden, w.topk);
            const bool reset = memops.Append(&w.mapped->published, false, 0) &&
                memops.Append(&w.mapped->computed, false, 0) && cudaGetLastError() == cudaSuccess;
            return reset && cudaEventRecordWithFlags(w.completed, cudaStreamPerThread, cudaEventRecordExternal) == cudaSuccess;
        })) return false;
        w.pointers = {input.cudaData, index.cudaData, score.cudaData, output.cudaData};
        return true;
    }
    void WarmupGGUF(Layer &w,const OffloadLayout &layout) {
        if (!w.standard || layout.weightType!=fastllm::DATA_GGUF_FORMAT || w.rows<1) return;
        FastllmCudaMoeGGUFCacheView view{cache.records,w.slots,layout.recordStride,layout.downOffset,
            layout.gateGgmlType,layout.downGgmlType,w.hidden,layout.inter,
            w.compute->ggufWorkspace[0].cudaData,size_t(w.compute->ggufWorkspace[0].GetBytes()),cache.slotOffsets};
        SetStandardGGUFLayout(group,w.table,view);view.exactSubwarp=group.qwen38FlashNext && w.rows>1;
        auto &input=w.compute->quantized;
        if (!FastllmCudaMoeGGUFCacheNeedsPreparation(input,view,w.topk)) return;
        // Benchmark only committed records of this layer: mixed-format GGUF
        // layers can share a cache but not each other's byte interpretation.
        WaitCacheAdmission(cache);
        std::vector<int> keys(cache.slots),available;
        fastllm::kernels::CudaCheck(cudaMemcpyAsync(keys.data(),cache.slotKeys,keys.size()*sizeof(int),
            cudaMemcpyDeviceToHost,cudaStreamPerThread));
        fastllm::kernels::CudaCheck(cudaStreamSynchronize(cudaStreamPerThread));
        for (int i=0;i<cache.slots && available.size()<size_t(w.routes);++i)
            if (keys[i]>=w.table*layout.experts && keys[i]<(w.table+1)*layout.experts) available.push_back(i);
        if (available.empty()) return;
        std::vector<int> slots(w.routes);
        const int unique=std::min<int>(available.size(),std::max(w.topk,(w.routes+1)/2));
        for (int i=0;i<w.routes;++i) slots[i]=available[i%unique];
        std::vector<float> x(size_t(w.rows)*w.hidden),scores(w.routes,1.f/w.topk);
        for (size_t i=0;i<x.size();++i)x[i]=float(int((i*73)%257)-128)/64;
        fastllm::Data score(fastllm::FLOAT32,{w.rows,w.topk}),gate,dummy;
        score.ToDevice(fastllm::CUDA,{cache.device},false);score.Allocate(false);
        gate.FakeFrom(w.compute->gate,0);gate.Resize({w.routes,layout.inter});
        auto upload=[&](void *dst,const void *src,size_t bytes) {
            fastllm::kernels::CudaCheck(cudaMemcpyAsync(dst,src,bytes,cudaMemcpyHostToDevice,cudaStreamPerThread));
        };
        upload(input.cudaData,x.data(),x.size()*sizeof(float));
        upload(w.slots,slots.data(),slots.size()*sizeof(int));
        upload(score.cudaData,scores.data(),scores.size()*sizeof(float));
        if (!ComputeGGUFExperts(input,gate,dummy,layout,view,static_cast<float *>(score.cudaData),
                w.topk,w.compute->partial)) throw std::runtime_error("GGUF kernel warmup rejected");
        fastllm::kernels::CudaCheck(cudaStreamSynchronize(cudaStreamPerThread));
    }

    Layer *CreateFull(int table, const fastllm::Data &input, const fastllm::Data &index,
            const fastllm::Data &score, fastllm::Data &output, fastllm::Data **weights,
            int weightsBatch, int layer, cudaGraph_t sharedGraph) {
        std::lock_guard<std::recursive_mutex> lifecycle(lifecycleMutex);
        if (failed) return nullptr;
        Finish(true);
        const auto &layout = group.LayerLayout(table);
        const int topk = index.dims.back();
        if (!fullCopy) fullCopy = MakeDecodeOverlap(group, group.tableKeys.size(), kMaxTopK);
        if (!fullCopy) return nullptr;
        const ScratchKey scratchKey{layout.hidden, layout.inter, input.dims[0], topk,
            int(layout.weightType), int(layout.deepSeekV41), int(layout.glm5)};
        auto fresh = std::make_unique<Layer>();
        if (!fresh->Init(layout, topk, cache.device, input.dims[0], fullScratch[scratchKey].lock()))
            return nullptr;
        fullScratch[scratchKey] = fresh->compute;
        auto &w = *fresh;
        w.sharedQ8Input = layout.weightType == fastllm::DATA_GGUF_FORMAT &&
            (w.standard ? group.qwen38FlashNext &&
                FastllmCudaMoeGGUFCacheQ8Supported(layout.gateGgmlType, layout.downGgmlType, w.hidden, layout.inter) :
                FastllmCudaV41GGUFSupported(layout.gateGgmlType, layout.downGgmlType));
        w.owner = this; w.table = table; w.modelLayer = layer;
        w.weights.assign(weights, weights + weightsBatch);
        auto measured = layers.find(table);
        output.dataType = w.standard ? fastllm::FLOAT32 : input.dataType; output.Resize({w.rows, w.hidden});
        output.ToDevice(fastllm::CUDA, {cache.device}, false); output.Allocate(false);
        w.pointers = {input.cudaData, index.cudaData, score.cudaData, output.cudaData};
        cudaDeviceProp prop;
        if (cudaGetDeviceProperties(&prop, cache.device) != cudaSuccess) return nullptr;
        // Probe kernel attributes outside graph capture.
        (void)CanUsePlanarMxfp4Mma(layout);
        w.mixedMma = !w.standard && w.rows > 1 && w.routes <= 65535 && w.routeMap &&
            layout.deepSeekV41 && layout.planarMxfp4 && layout.weightType == fastllm::NVFP4_BLOCK_32_E8M0 &&
            w.hidden % 64 == 0 && layout.inter % 32 == 0 && input.dataType == fastllm::BFLOAT16 &&
            prop.major == 12 && prop.minor == 0;
        // Volta verifies grouped rows on the host, but the GPU still
        // pays per-route work after uploading all unique misses.
        w.batchBlock32 = w.rows > 1 && !group.exchange && prop.major == 7 && prop.minor == 0 &&
            layout.deepSeekV41 && layout.planarMxfp4 && layout.weightType == fastllm::NVFP4_BLOCK_32_E8M0;
        // Per-route measurements from the eager path have different units.
        if (measured != layers.end() && !GroupedCosts(w) && !w.batchBlock32) w.cost = measured->second->cost;
        WarmupGGUF(w,layout);
        const auto launch = fastllm::cuda::RecordCopyConfiguration(layout.recordStride, kMaxTopK, prop);
        if (layout.weightType==fastllm::EXL3) {
            if (!PrepareCacheInput(layout,input,w.compute->quantized)) return nullptr;
            // Allocate/load both adapter paths before any captured node can
            // wait on host publication. Inactive routes do not read records.
            if(cudaMemsetAsync(w.slots,255,(w.rows>1?3*w.routes:5*w.routes+1)*sizeof(int32_t),cudaStreamPerThread)!=cudaSuccess) return nullptr;
            if(w.routeMap && cudaMemsetAsync(w.routeMap,255,w.routes*sizeof(int32_t),cudaStreamPerThread)!=cudaSuccess) return nullptr;
            Compute(w,layout,cache.records,w.slots,static_cast<const float *>(score.cudaData),cudaStreamPerThread,true);
            Compute(w,layout,fullCopy->records,w.slots+w.routes,static_cast<const float *>(score.cudaData),cudaStreamPerThread,false);
            if(cudaStreamSynchronize(cudaStreamPerThread)!=cudaSuccess) return nullptr;
        }
        if (!fastllm::GraphCaptureScope::Allowed() || cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return nullptr;
        bool ok = [&] {
            const bool packOnPublish = w.mixedMma && w.rows <= 8 && w.hidden % 256 == 0;
            // Keep Publish as a single CTA for GGUF so CTA 0 wakes the CPU worker
            // immediately without competing against Q8_1 CTAs; still skip the
            // redundant V41QuantizeActivationKernel pass because V41CacheQuantize
            // applies the exact same FP8 block-32 boundary directly on input.
            const bool directGgufQ8 = !w.standard && !w.mixedMma && w.sharedQ8Input &&
                layout.weightType == fastllm::DATA_GGUF_FORMAT &&
                input.dataType == fastllm::BFLOAT16 &&
                w.hidden > 0 && (w.hidden % 32) == 0;
            const int singleThreads = w.hidden >= 4096 ? 512 : 256;
            const int batchBlocks = 1 + (packOnPublish ? w.rows * w.hidden / 256 : 0);
            if (w.standard) { if (!PublishStandard(w, layout, input, index, score)) return false; }
            else if (w.rows > 1) PublishNativeBatchMoe<<<batchBlocks, 256, 0, cudaStreamPerThread>>>(w.mapped,
                reinterpret_cast<uint16_t *>(w.mappedData), static_cast<const uint16_t *>(input.cudaData),
                static_cast<const int32_t *>(index.cudaData), static_cast<const float *>(score.cudaData),
                cache.keyToSlot, cache.slotKeys, w.slots, w.routeMap, cache.hitCount, cache.totalMissCount,
                table * layout.experts, layout.experts, w.hidden, w.rows, topk, NativeBatchTileRows(layout, w.rows), NativeBatchSortRoutes(layout),
                packOnPublish ? static_cast<uint8_t *>(w.compute->quantized.cudaData) : nullptr, nullptr);
            else PublishNativeMoe<<<1, singleThreads, 0, cudaStreamPerThread>>>(w.mapped, w.mappedData,
                static_cast<const __nv_bfloat16 *>(input.cudaData), static_cast<const int32_t *>(index.cudaData),
                static_cast<const float *>(score.cudaData), cache.keyToSlot, cache.slotKeys, w.slots,
                cache.hitCount, cache.totalMissCount, table * layout.experts, layout.experts, w.hidden, topk, true, nullptr);
            // Shared and routed experts read the same immutable activation.
            // Keep publication first in node order, but fork shared work from
            // the graph root. The child completion joins both branches.
            cudaStreamCaptureStatus status;
            cudaGraph_t graph = nullptr;
            const cudaGraphNode_t *deps = nullptr;
            size_t count = 0;
            cudaGraphNode_t shared = nullptr;
            if (sharedGraph &&
                (FastllmCudaStreamGetCaptureDependencies(cudaStreamPerThread, &status, &graph, &deps, &count) != cudaSuccess ||
                 cudaGraphAddChildGraphNode(&shared, graph, nullptr, 0, sharedGraph) != cudaSuccess)) return false;
            if (w.mixedMma) {
                if (!packOnPublish && !dsv41::packInput(input.cudaData, w.compute->quantized.cudaData, w.rows, w.hidden))
                    return false;
            } else if (!w.standard && !directGgufQ8 && !PrepareCacheInput(layout, input, w.compute->quantized)) return false;
            if (cudaEventRecordWithFlags(w.begin, cudaStreamPerThread, cudaEventRecordExternal) != cudaSuccess) return false;
            // Both graph branches consume one immutable quantized activation.
            // Record it before saving the fork dependencies so staged misses
            // cannot read a previous token while resident kernels are running.
            if (w.sharedQ8Input) {
                const auto prepare = w.standard ? FastllmCudaMoeGGUFPrepareQ8Input : FastllmCudaV41GGUFPrepareQ8Input;
                if (!prepare(directGgufQ8 ? input : w.compute->quantized, w.compute->ggufWorkspace[0].cudaData,
                        w.compute->ggufWorkspace[0].GetBytes())) return false;
            }
            if (FastllmCudaStreamGetCaptureDependencies(cudaStreamPerThread, &status, &graph, &deps, &count) != cudaSuccess) return false;
            std::vector<cudaGraphNode_t> fork(deps, deps + count);
            std::vector<cudaGraphNode_t> residentFork = fork;
            // EXL3 and GGUF use unsorted slots and separate workspaces. Their
            // resident branch can start as soon as the activation is ready. Keep
            // the plan ahead of resident CTA waves for the other layouts.
            const bool exlPlan = w.rows > 1 && !w.standard && !group.exchange &&
                (layout.weightType == fastllm::EXL3 || layout.weightType == fastllm::DATA_GGUF_FORMAT) &&
                !NativeBatchSortRoutes(layout);
            if (w.rows > 1) {
                WaitNativeMoe<<<1, 1, 0, cudaStreamPerThread>>>(&w.mapped->planned);
                if (exlPlan) {
                    ReadExl3Plan<<<1, 64, 0, cudaStreamPerThread>>>(w.mapped,
                        static_cast<const int32_t *>(index.cudaData), w.slots, w.routes);
                } else {
                    ReadNativeBatchPlan<<<1, 256, 0, cudaStreamPerThread>>>(w.mapped,
                        static_cast<const int32_t *>(index.cudaData), w.slots + w.routes,
                        w.slots + 2 * w.routes, w.rows, topk, !w.standard && NativeBatchSortRoutes(layout),
                        NativeBatchTileRows(layout, w.rows), (w.mixedMma || w.batchBlock32) ? w.slots + 3 * w.routes : nullptr);
                    if (FastllmCudaStreamGetCaptureDependencies(cudaStreamPerThread, &status, &graph, &deps, &count) != cudaSuccess) return false;
                    residentFork.assign(deps, deps + count);
                }
            }
            if (cudaEventRecordWithFlags(w.uploadBegin, cudaStreamPerThread, cudaEventRecordExternal) != cudaSuccess) return false;
            // GPU reads the selected pinned records using device-side IDs.
            // No CUDA work is submitted by the CPU dispatcher during replay.
            const int32_t *stagedExperts = w.rows > 1 ? w.mapped->stagedExperts : w.slots + 3 * topk;
            const int32_t *stagedSlots = w.rows > 1 ? w.mapped->stagedSlots : w.slots + 4 * topk;
            const int32_t *stagedCount = w.rows > 1 ? &w.mapped->stagedCount : w.slots + 5 * topk;
            if (exlPlan || w.mixedMma || w.batchBlock32) {
                stagedExperts = w.slots + 3 * w.routes;
                stagedSlots = stagedExperts + kMaxTopK;
                stagedCount = stagedSlots + kMaxTopK;
            }
            const int maxStaged = w.rows > 1 ? kMaxTopK : topk;
            if (cache.pageableSource) {
                if (!cache.pageableSource->Copy(table, fullCopy->records, stagedExperts, stagedSlots,
                        stagedCount, nullptr, maxStaged, launch, cudaStreamPerThread, true, true)) return false;
            } else if (!group.ggufSources.empty()) {
                const auto &source = group.ggufSources[table];
                auto *pointers = cache.numaPointers + size_t(table) * layout.experts * 2 * source.shards;
                // Device IDs select immutable mapped NUMA shards. Restore the
                // canonical record losslessly, including per-layer IQ/R4 types.
                // The launch budget covers both matrices, as it does for
                // shared NVFP4 records; it must not double via grid.z.
                const int matrixBlocks = std::max(1, launch.blocks / 2);
                const auto copied = NativeStandardGGUFRecords(group)
                    ? fastllm_gguf_restore::CopyNativeRecords(source, pointers, fullCopy->records,
                        cudaStreamPerThread, stagedExperts, stagedSlots, stagedCount,
                        nullptr, 0, nullptr, -1, matrixBlocks)
                    : fastllm_gguf_restore::CopyRecords(source, pointers, fullCopy->records,
                        cudaStreamPerThread, stagedExperts, stagedSlots, stagedCount,
                        nullptr, 0, nullptr, -1, nullptr, false, matrixBlocks);
                if (copied != cudaSuccess) return false;
            } else if (group.sharedLayout.shards) {
                const auto &shared = group.sharedLayout;
                auto *pointers = cache.numaPointers + size_t(table) * layout.experts * 2 * shared.shards;
                const auto *auxiliary = shared.auxiliaryBytes ? group.deviceHostRecords +
                    size_t(table) * layout.experts * shared.auxiliaryBytes : nullptr;
                if (!fastllm::cuda::CopySharedExpertRecords(shared, pointers, auxiliary, fullCopy->records,
                        stagedExperts, stagedSlots, stagedCount, maxStaged, launch, cudaStreamPerThread)) return false;
            } else {
                fastllm::cuda::RecordCopyView view{group.deviceHostRecords + group.layerHostOffsets[table],
                    fullCopy->records, layout.recordStride, layout.recordStride, layout.recordStride};
                if (!fastllm::cuda::CopyRecords(view, stagedExperts, stagedSlots, stagedCount,
                        maxStaged, launch, cudaStreamPerThread)) return false;
            }
            if (cudaEventRecordWithFlags(w.uploadDone, cudaStreamPerThread, cudaEventRecordExternal) != cudaSuccess) return false;
            if (w.standard) {
                if (!ComputeStandard(w, layout, fullCopy->records, w.slots + w.routes,
                        static_cast<const float *>(score.cudaData), false)) return false;
            } else if (layout.weightType == fastllm::DATA_GGUF_FORMAT) {
                if (!ComputeGGUF(w, layout, fullCopy->records, w.slots + w.routes,
                        static_cast<const float *>(score.cudaData), false)) return false;
            } else if (layout.weightType != fastllm::EXL3 && (w.rows > 1 || layout.weightType == fastllm::FP8_E4M3_BLOCK_128)) {
                if (!ComputeBatch(w, layout, fullCopy->records, w.slots + w.routes, static_cast<const float *>(score.cudaData))) return false;
            } else Compute(w, layout, fullCopy->records, w.slots + w.routes, static_cast<const float *>(score.cudaData), cudaStreamPerThread);
            if (cudaEventRecordWithFlags(w.done, cudaStreamPerThread, cudaEventRecordExternal) != cudaSuccess) return false;
            if (FastllmCudaStreamGetCaptureDependencies(cudaStreamPerThread, &status, &graph, &deps, &count) != cudaSuccess) return false;
            std::vector<cudaGraphNode_t> stagedTail(deps, deps + count);
            // The resident branch consumes the same immutable activation and
            // writes disjoint route rows. Join both branches before reducing.
            if (FastllmCudaStreamUpdateCaptureDependencies(cudaStreamPerThread, residentFork.data(), residentFork.size(),
                    cudaStreamSetCaptureDependencies) != cudaSuccess) return false;
            if (w.standard) {
                if (!ComputeStandard(w, layout, cache.records, w.slots,
                        static_cast<const float *>(score.cudaData), true)) return false;
            } else if (layout.weightType == fastllm::DATA_GGUF_FORMAT) {
                if (!ComputeGGUF(w, layout, cache.records, w.slots,
                        static_cast<const float *>(score.cudaData), true)) return false;
            } else if (layout.weightType != fastllm::EXL3 && (w.rows > 1 || layout.weightType == fastllm::FP8_E4M3_BLOCK_128)) {
                if (!ComputeBatch(w, layout, cache.records, w.slots, static_cast<const float *>(score.cudaData))) return false;
            } else Compute(w, layout, cache.records, w.slots, static_cast<const float *>(score.cudaData), cudaStreamPerThread, true);
            if (cudaEventRecordWithFlags(w.residentDone, cudaStreamPerThread, cudaEventRecordExternal) != cudaSuccess) return false;
            if (FastllmCudaStreamUpdateCaptureDependencies(cudaStreamPerThread, stagedTail.data(), stagedTail.size(),
                    cudaStreamAddCaptureDependencies) != cudaSuccess) return false;
            WaitNativeMoe<<<1, 1, 0, cudaStreamPerThread>>>(&w.mapped->computed);
            if (layout.weightType==fastllm::EXL3) ReduceNativeScoredMailbox<<<dim3((w.hidden+255)/256,w.rows),256,0,cudaStreamPerThread>>>(
                w.mappedData+w.rows*w.hidden,w.compute->partial,w.compute->partial+size_t(w.routes)*w.hidden,
                w.slots,w.slots+2*w.routes,static_cast<const int32_t *>(index.cudaData),
                static_cast<__nv_bfloat16 *>(output.cudaData),w.hidden,topk);
            else if (w.standard) ReduceStandardMailbox<<<dim3((w.hidden+255)/256, w.rows), 256, 0, cudaStreamPerThread>>>(
                w.mappedData + w.rows * w.hidden, w.compute->partial, w.compute->partial + w.routes * w.hidden,
                static_cast<const int32_t *>(index.cudaData), w.slots, w.slots + 2 * w.routes,
                static_cast<const float *>(score.cudaData),
                static_cast<float *>(output.cudaData), w.hidden, topk, w.rows > 1,
                group.exchange != nullptr, group.exchange ? &w.mapped->cpuHasWork : nullptr);
            else fastllm::cuda::dsv41_cache::Reduce<<<dim3((w.hidden+255)/256, w.rows), 256, 0, cudaStreamPerThread>>>(
                w.mappedData+w.rows*w.hidden, w.compute->partial, w.slots+2*w.routes, static_cast<const int32_t *>(index.cudaData),
                static_cast<__nv_bfloat16 *>(output.cudaData), w.hidden, topk);
            if (cudaGetLastError() != cudaSuccess) return false;
            return cudaEventRecordWithFlags(w.completed, cudaStreamPerThread, cudaEventRecordExternal) == cudaSuccess;
        }();
        const auto end = cudaStreamEndCapture(cudaStreamPerThread, &w.fullGraph);
        if (!ok || end != cudaSuccess || !w.fullGraph) { cudaGetLastError(); return nullptr; }
        auto *handle = fresh.get();
        fullLayers.push_back(std::move(fresh));
        return handle;
    }
    void ReleaseFull(Layer *handle) {
        std::lock_guard<std::recursive_mutex> lifecycle(lifecycleMutex);
        Finish(true);
        auto it = std::find_if(fullLayers.begin(), fullLayers.end(),
            [handle](const std::unique_ptr<Layer> &layer) { return layer.get() == handle; });
        if (it != fullLayers.end()) fullLayers.erase(it);
    }
    using FullGroups = std::map<NativeMoeMailbox *, std::vector<Layer *>>;
    bool CollectFull(void *const *handles, int count, FullGroups &groups) {
        for (int i = 0; i < count; ++i) {
            auto *w = static_cast<Layer *>(handles[i]);
            if (!w || !w->owner || !w->fullGraph || w->owner->cache.device != cache.device) return false;
            groups[w->owner].push_back(w);
        }
        return !groups.empty();
    }
    bool CreateReplay(cudaGraph_t source, void *const *handles, int count, void **result) {
        FullGroups groups;
        if (!CollectFull(handles, count, groups)) return false;
        std::vector<std::unique_lock<std::recursive_mutex>> locks;
        for (const auto &entry : groups) locks.emplace_back(entry.first->lifecycleMutex);
        std::vector<cudaEvent_t> events;
        for (const auto &entry : groups) for (auto *w : entry.second) {
            for (auto e : {w->begin, w->residentDone, w->uploadBegin, w->uploadDone, w->done})
                if (e) events.push_back(e);
            // Each backend retires its own CPU results and cache admissions.
            // Retain its last completion even when another backend ends the graph.
            if (w != entry.second.back()) events.push_back(w->completed);
        }
        auto exec = fastllm::cuda::UntimedMoeGraph(source, events);
        if (!exec) return false;
        *result = exec;
        return true;
    }
    bool LaunchFull(void *exec, void *const *handles, int count, bool timed) {
        FullGroups groups;
        if (!CollectFull(handles, count, groups)) return false;
        // One graph launch can contain several storage backends. Arm every
        // dispatcher first; otherwise the GPU could wait on an unstarted group.
        // Ordered lifecycle locks preserve graph cleanup/replay exclusion.
        std::vector<std::unique_lock<std::recursive_mutex>> locks;
        for (const auto &entry : groups) locks.emplace_back(entry.first->lifecycleMutex);
        for (const auto &entry : groups) {
            entry.first->Finish(true);
            if (!entry.first->cache.frequencyActive &&
                std::any_of(entry.second.begin(), entry.second.end(), [](Layer *w) { return !w->pure; })) return false;
        }
        // Complete allocations and thread creation before publishing any queue.
        // If preparation throws, no dispatcher is left waiting for an unlaunched graph.
        std::vector<std::deque<Request>> pending;
        pending.reserve(groups.size());
        for (const auto &entry : groups) {
            auto &owner = *entry.first;
            pending.emplace_back();
            for (auto *w : entry.second) if (!w->pure)
                pending.back().push_back({w, routePhase != FastllmMoeRoutePhase::Unspecified ? routePhase :
                    (w->rows > 1 ? FastllmMoeRoutePhase::Verify : FastllmMoeRoutePhase::Decode)});
            if (!pending.back().empty() && !owner.dispatcher.joinable()) owner.dispatcher = std::thread([p = &owner] { p->Run(); });
        }
        size_t groupIndex = 0;
        for (const auto &entry : groups) {
            auto &owner = *entry.first;
            std::lock_guard<std::mutex> lock(owner.mutex);
            if (std::any_of(entry.second.begin(), entry.second.end(), [](Layer *w) { return bool(w->pure); })) {
                owner.cache.frequencyResidencyDirty = true;
                ResetEpResidency(owner.cache);
                if (owner.cache.pureBatch && owner.cache.pureBatch->done)
                    checkCudaErrors("Pure full replay dependency",
                        cudaStreamWaitEvent(cudaStreamPerThread, owner.cache.pureBatch->done, 0));
            }
            for (auto *layer : entry.second) {
                auto &w = *layer;
                // Publish the timing flag before the verifier worker reads it.
                w.timed = timed && !w.pure;
                if (w.pure) continue;
                w.host->cpuHasWork = 0;
                __atomic_store_n(&w.host->published, 0u, __ATOMIC_RELEASE);
                __atomic_store_n(&w.host->computed, 0u, __ATOMIC_RELEASE);
                if (w.rows > 1) {
                    __atomic_store_n(&w.host->planned, 0u, __ATOMIC_RELEASE);
                } else {
                    const bool probe = w.probe.Due(w.cost.calls, w.table, timed);
                    for (int hits = 0; hits <= w.topk; ++hits)
                        w.host->stagedByHits[hits] = w.cost.SelectDecodeMisses(w.topk - hits, hits, probe);
                }
            }
            owner.launchCanceled.store(false, std::memory_order_release);
            owner.queue.swap(pending[groupIndex++]);
        }
        for (const auto &entry : groups) {
            auto &owner = *entry.first;
            if (owner.group.exchange && owner.cache.admissionDone)
                checkCudaErrors("Exchange admission wait", cudaStreamWaitEvent(cudaStreamPerThread, owner.cache.admissionDone, 0));
            if (std::any_of(entry.second.begin(), entry.second.end(), [](Layer *w) { return !w->pure; }))
                owner.wake.notify_one();
        }
        if (!FastllmCudaGraphLaunch(exec)) {
            // Cancel all waiters before draining any one backend.
            for (const auto &entry : groups)
                entry.first->launchCanceled.store(true, std::memory_order_release);
            for (const auto &entry : groups) {
                auto &owner = *entry.first;
                std::unique_lock<std::mutex> lock(owner.mutex);
                owner.queue.clear();
                owner.drained.wait(lock, [&] { return !owner.busy; });
            }
            cudaGetLastError();
            return false;
        }
        for (const auto &entry : groups) {
            for (auto *w : entry.second) w->pending = true;
            entry.first->fullLast = entry.second.back();
        }
        // Only the final layer still owns the shared activation, upload
        // scratch and partial output. Synchronize before any cache updates.
        if (dsv41::capturing() && groups.size() == 1) {
            auto &owner = *groups.begin()->first;
            auto &w = *owner.fullLast;
            if (w.rows > 1 && w.rows <= 8 && !w.pure && !owner.group.exchange &&
                owner.group.LayerLayout(w.table).weightType == fastllm::EXL3) {
                checkCudaErrors("EXL3 fixture completion", cudaStreamSynchronize(cudaStreamPerThread));
                const auto &layout = owner.group.LayerLayout(w.table);
                auto &box = *w.host;
                dsv41::captureExl3(w.rows, w.hidden, layout.inter, w.topk, layout.swigluLimit,
                    w.hostData, box.ids(), box.scores(), box.resident(), box.staged(),
                    w.compute->partial, w.weights.data(), w.weights.size());
            } else if (w.mixedMma && !w.pure && w.rows == NativeBatchTileRows(owner.group.LayerLayout(w.table), w.rows)) {
                checkCudaErrors("Grouped fixture completion", cudaStreamSynchronize(cudaStreamPerThread));
                auto &layout = owner.group.LayerLayout(w.table);
                auto &box = *w.host;
                dsv41::captureGrouped(w.rows, w.hidden, layout.inter, w.topk, layout.recordStride,
                    layout.downOffset, layout.swigluLimit, w.hostData, box.ids(), box.scores(),
                    box.resident(), box.staged(), owner.cache.records, owner.fullCopy->records, w.compute->partial);
            }
        }
        return true;
    }
    bool Submit(int table, const fastllm::Data &input, const fastllm::Data &index,
            const fastllm::Data &score, fastllm::Data &output, fastllm::Data **weights,
            int weightsBatch, int layer, const std::function<void()> &parallel) {
        std::lock_guard<std::recursive_mutex> lifecycle(lifecycleMutex);
        if (failed || !memops.ready) return false;
        const int topk = index.dims[1];
        if (!copy) {
            copy = MakeDecodeOverlap(group, group.tableKeys.size(), topk);
            if (!copy) { failed = true; return false; }
            // Load the DMA restore kernel before any graph can wait for it.
            // CUDA lazy module loading may synchronize the whole context.
            copy->CopyExpert(group, table, 0, 0, 1);
            checkCudaErrors("Native mailbox upload warmup", cudaEventSynchronize(copy->copyDone));
        }
        auto &owned = layers[table];
        if (!owned) {
            Finish(true);
            auto fresh = std::make_unique<Layer>();
            if (!fresh->Init(group.LayerLayout(table), topk, cache.device)) { failed = true; return false; }
            owned = std::move(fresh);
        }
        auto &w = *owned;
        if (w.pending) Finish(true);
        if (w.topk != topk) return false;
        w.table = table; w.modelLayer = layer;
        w.weights.assign(weights, weights + weightsBatch);
        output.dataType = input.dataType; output.Resize({1, w.hidden});
        output.ToDevice(fastllm::CUDA, {cache.device}, false); output.Allocate(false);
        const std::array<const void *, 4> pointers{input.cudaData,index.cudaData,score.cudaData,output.cudaData};
        if (!w.exec || pointers != w.pointers) {
            Finish(true);
            checkCudaErrors("Native mailbox recapture", cudaStreamSynchronize(cudaStreamPerThread));
            if (!Capture(w, table, input, index, score, output)) { failed = true; return false; }
        }
        if (!dispatcher.joinable()) {
            dispatcher = std::thread([this] { Run(); });
            std::fprintf(stderr, "[Fastllm] Native MoE graph mailbox active on cuda:%d.\n", cache.device);
        }
        if (parallel) { parallel(); checkCudaErrors("Native mailbox shared device", cudaSetDevice(cache.device)); }
        // Allocate the owned request before launch. Keep the queue locked
        // until launch succeeds so rejection cannot strand a CPU waiter.
        cudaError_t launched;
        {
            std::lock_guard<std::mutex> lock(mutex);
            queue.push_back({&w, routePhase});
            w.submitted.store(false, std::memory_order_release);
            launched = cudaGraphLaunch(w.exec, cudaStreamPerThread);
            if (launched == cudaSuccess) w.pending = true;
            else queue.pop_back();
        }
        checkCudaErrors("Native mailbox replay", launched);
        wake.notify_one();
        // Wait only for routing and CUDA submission, never the NUMA result.
        // Resident and shared GPU work are already running during this handoff.
        while (!w.submitted.load(std::memory_order_acquire)) {
#if defined(__x86_64__)
            __builtin_ia32_pause();
#else
            std::this_thread::yield();
#endif
        }
        checkCudaErrors("Native staged join", cudaStreamWaitEvent(cudaStreamPerThread, w.done, 0));
        checkCudaErrors("Native mailbox reduction", cudaGraphLaunch(w.finishExec, cudaStreamPerThread));
        return true;
    }
};

bool TryNativeMoeMailbox(OffloadGroup &group, DeviceCache &cache, int table,
        const fastllm::Data &input, const fastllm::Data &index, const fastllm::Data &score,
        fastllm::Data &output, fastllm::Data **weights, int weightsBatch, int layer,
        const std::function<void()> &parallel, const std::vector<int> *devices) {
    const auto &layout = group.LayerLayout(table);
    // Model capture can instantiate a shared-expert graph in parallel().
    // Keep its allocation/capture phase synchronous; asynchronous replay
    // starts only after that model graph and its workspace are established.
    if (!fastllm::GetFastllmEnv().cudaGraph || FastllmCudaGraphMemoryPoolActive() || !cache.frequencyActive ||
        (devices && devices->size() != 1) || !NativeMailboxOwnsLayer(group, cache, table) ||
        !layout.deepSeekV41 || layout.weightType != fastllm::NVFP4_BLOCK_32_E8M0 ||
        input.dataType != fastllm::BFLOAT16 || input.dims[0] != 1 ||
        (routePhase != FastllmMoeRoutePhase::Decode && routePhase != FastllmMoeRoutePhase::Unspecified)) return false;
    if (Dsv41GpuCacheRequested()) return false;
    if (!cache.nativeMailbox) cache.nativeMailbox = std::make_shared<NativeMoeMailbox>(group, cache);
    return cache.nativeMailbox->Submit(table, input, index, score, output, weights, weightsBatch, layer, parallel);
}
void FinishNativeMoeMailbox(DeviceCache &cache, bool observe) {
    if (cache.nativeMailbox) cache.nativeMailbox->Finish(observe);
}
#else
void FinishNativeMoeMailbox(DeviceCache &, bool) {}
#ifdef USE_NUMAS
bool TryNativeMoeMailbox(OffloadGroup &, DeviceCache &, int,
        const fastllm::Data &, const fastllm::Data &, const fastllm::Data &, fastllm::Data &,
        fastllm::Data **, int, int, const std::function<void()> &, const std::vector<int> *) { return false; }
#endif
#endif
} // namespace
