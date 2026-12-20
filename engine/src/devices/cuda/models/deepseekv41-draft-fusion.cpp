#include "devices/cuda/deepseekv41-fusion.h"
#include "deepseekv41-draft-workspace.h"
#include "fastllm-cuda.cuh"
#include "../../../models/deepseekv41_execution.h"
#include "utils.h"
#include "devices/cuda/fastllm-fp8-auxiliary.h"
#include "devices/cuda/fastllm-cuda-dspark.h"
#include "devices/cuda/fastllm-draft-head.cuh"
#include "devices/cuda/fastllm-v41-decode.cuh"
#include "devices/multicuda/fastllm-multicuda.cuh"
#include <algorithm>
#include <limits>

namespace fastllm {

    static bool DsAttentionProjection(const void *input, Data &weight, const uint8_t *scales,
                               void *output, int rows, int inner, int columns, bool fp32Partial = false) {
#ifdef FASTLLM_ENABLE_CUTLASS_MXFP8_SM120
        if (scales) return FastllmCudaV41SmallProjection(input, weight, scales, output, rows, fp32Partial);
#endif
        return FastllmCudaTryMarlinBFloat16MatMulFP8E4M3(input, weight, output, rows, inner, columns);
    }

    bool TryCudaV41DraftAttentionTP(const std::vector<int> &devices, Data &queryInput, Data &kv,
                             const Data &window, Data &indices, Data &position, Data &wq, Data &woA,
                             Data &woB, Data &sink, int heads, int groups, int oRank,
                             const V41RopeParams &rope, int startPos, float scale, bool quantizeOutput,
                             std::shared_ptr<void> &weightCache, std::shared_ptr<void> &cache,
                             Data &output) {
        const int count = (int)devices.size();
        if (queryInput.dims.size() != 3) return false;
        const int batch = queryInput.dims[0], tokens = queryInput.dims[1], inner = queryInput.dims[2];
        // Native Q-B and O-B tile the flattened request/token dimension.
        // Keep the bounded packet and rank-local workspaces in the decode regime.
        if (batch < 1 || tokens < 2 || tokens > 8 || batch > 64 / tokens) return false;
        const int rows = batch * tokens;
        const uint64_t positionBytes = uint64_t(batch) * sizeof(int32_t);
        if (count < 2 || groups <= 0 || groups % count || heads <= 0 || heads % groups || oRank <= 0 ||
            heads / count > 128 || rope.ropeDim < 2 || rope.ropeDim > 128 || rope.ropeDim % 2 ||
            queryInput.dataType != DataType::BFLOAT16 ||
            kv.dataType != DataType::BFLOAT16 || window.dataType != DataType::BFLOAT16 ||
            indices.dataType != DataType::INT32 || position.dataType != DataType::INT32 ||
            wq.dataType != DataType::FP8_E4M3 || woB.dataType != DataType::FP8_E4M3 ||
            woA.dataType != DataType::BFLOAT16 || sink.dataType != DataType::FLOAT32 ||
            wq.multiDeviceData || woA.multiDeviceData || woB.multiDeviceData || sink.multiDeviceData ||
            wq.dims.size() != 2 || woA.dims.size() != 2 || woB.dims.size() != 2 ||
            kv.dims != std::vector<int>({batch, tokens, 512}) || window.dims.size() != 3 ||
            window.dims[0] != batch || window.dims[1] < 1 || window.dims[1] > 1024 || window.dims[2] != 512 ||
            indices.dims.size() != 3 || indices.dims[0] != batch || indices.dims[1] != tokens ||
            wq.dims != std::vector<int>({heads * 512, queryInput.dims[2]}) ||
            woA.dims != std::vector<int>({groups * oRank, heads / groups * 512}) ||
            woB.dims[1] != groups * oRank || sink.Count(0) != (uint64_t)heads || position.Count(0) < size_t(batch) ||
            V41DraftEnvFlag("FASTLLM_DSV41_REFERENCE_MATH") || V41DraftEnvFlag("FASTLLM_DSV41_DISABLE_FAKE_QUANT") ||
            V41DraftEnvFlag("FASTLLM_DSV41_LEGACY_ROTARY") || V41DraftEnvFlag("FASTLLM_DISABLE_NCCL"))
            return false;
        // Warmup copies raw checkpoint storage; unsupported/lazy layouts
        // must fall back before any weight or activation is changed.
        for (const Data *x : {&wq, &woA, &woB, &sink}) {
            if (x->dataDevice == DataDevice::CPU ? !x->cpuData
                                                 : x->dataDevice != DataDevice::CUDA || !x->cudaData)
                return false;
        }
        const Data *sources[] = {&queryInput, &kv, &window, &indices, &position};
        for (const Data *x : sources) {
            if (x->dataDevice != DataDevice::CUDA || !x->cudaData || x->multiDeviceData ||
                x->dataDeviceIds != std::vector<int>{devices.front()} ||
                x->strides.size() != x->dims.size())
                return false;
            uint64_t stride = 1;
            for (int axis = (int)x->dims.size() - 1; axis >= 0; --axis) {
                if (x->strides[axis] != stride) return false;
                stride *= x->dims[axis];
            }
        }
        const int localHeads = heads / count, localGroups = groups / count;
        bool native = false;
#ifdef FASTLLM_ENABLE_CUTLASS_MXFP8_SM120
        native = quantizeOutput && FastllmCudaV41FusedProjectionEnabled() && count == 8 &&
            wq.blockK == 32 && wq.blockM == 32 && woB.blockK == 32 && woB.blockM == 32;
#endif
        if ((batch > 1 && !native) || (!native && (!FastllmCudaCanUseMarlinBFloat16FP8(wq, rows, inner, heads * 512) ||
                         !FastllmCudaCanUseMarlinBFloat16FP8(woB, rows, groups * oRank, woB.dims[0]))) ||
            (localGroups * oRank) % 64)
            return false;
        auto alloc = [](Data &x, DataType type, const std::vector<int> &dims, int device) {
            x.dataType = type;
            x.UpdateUnitSize();
            x.Resize(dims);
            x.ToDevice(DataDevice::CUDA, {device}, false);
            x.Allocate();
        };
        if (!cache) {
            if (FastllmCudaGraphIsCapturingFast()) return false;
            auto w = std::make_shared<V41DraftAttentionWorkspace>();
            w->native = native;
            w->heads = heads; w->groups = groups; w->rank = oRank;
            w->devices = devices;
            auto weights = std::static_pointer_cast<V41DraftAttentionWeights>(weightCache);
            if (weights && (weights->devices != devices || weights->sourceQ != &wq ||
                weights->sourceA != &woA || weights->sourceB != &woB)) weights.reset();
            if (!weights) {
                weights = std::make_shared<V41DraftAttentionWeights>();
                weights->devices = devices;
                weights->sourceQ = &wq; weights->sourceA = &woA; weights->sourceB = &woB;
                std::vector<int> mutableDevices = devices;
                auto split = [&](Data &source, Data &target, int axis) {
                    target.CopyFrom(source);
                    // Split owns its source buffer; stage the immutable clone before peer copies.
                    target.ToDevice(DataDevice::CPU);
                    target.blockM = source.blockM;
                    target.blockK = source.blockK;
                    target.scales = source.scales;
                    target.isModelWeight = true;
                    DivisionScheme ranges;
                    const int width = source.dims[axis] / count;
                    for (int i = 0; i < count; ++i)
                        ranges[devices[i]].push_back({i * width, (i + 1) * width});
                    Data bias;
                    return SplitMultiCudaWeight(target, bias, mutableDevices, ranges, axis, true);
                };
                if (!FastllmInitNccl(devices) || !split(wq, weights->wq, 0) ||
                    !split(woA, weights->woA, 0) || !split(woB, weights->woB, 1))
                    return false;
            }
            w->weights = std::move(weights);
            w->inputShapes = {queryInput.dims, kv.dims, window.dims, indices.dims, position.dims};
            w->residentWindow = count == 8 && tokens == 5 && window.dims[1] == 128 &&
                (native || getCudaInfos()->cudaArch == 1030) && FastllmCudaPeerAccessInit(devices);
            if (w->residentWindow) {
                alloc(w->windowShadow, DataType::BFLOAT16, window.dims, devices.front());
                alloc(w->windowValid, DataType::INT32, {batch, window.dims[1]}, devices.front());
                FastllmCudaMemset0(w->windowValid.cudaData, w->windowValid.GetBytes());
            }
            size_t bytes = 0;
            for (size_t size : {queryInput.GetBytes(), kv.GetBytes(), w->residentWindow ? w->windowValid.GetBytes() : window.GetBytes(),
                                indices.GetBytes(), positionBytes}) {
                w->offsets.push_back(bytes);
                bytes = (bytes + size + 255) & ~size_t(255);
            }
            if (bytes > size_t(std::numeric_limits<int>::max())) return false;
            w->bytes = (int)bytes;
            sink.ToDevice(DataDevice::CUDA, {devices.front()}, true);
            bool supported = true;
            for (int i = 0; i < count; ++i) {
                const int device = devices[i];
                FastllmCudaSetDevice(device);
                auto r = std::make_unique<V41DraftAttentionWorkspace::Rank>();
                alloc(r->packet, DataType::INT8, {w->bytes}, device);
                alloc(r->query, DataType::BFLOAT16, {batch, tokens, localHeads, 512}, device);
                alloc(r->partial, DataType::BFLOAT16, {batch, tokens, woB.dims[0]}, device);
                alloc(r->floatSum, DataType::FLOAT32, r->partial.dims, device);
                alloc(r->sink, DataType::FLOAT32, {localHeads}, device);
                FastllmCudaMemcpyBetweenDevices(device, r->sink.cudaData, devices.front(),
                                                (char *)sink.cudaData + i * localHeads * sizeof(float),
                                                localHeads * sizeof(float));
                auto &qWeight = *w->weights->wq.multiDeviceDatas.at(device);
                auto &oWeight = *w->weights->woB.multiDeviceDatas.at(device);
#ifdef FASTLLM_ENABLE_CUTLASS_MXFP8_SM120
                if (native) {
                    r->queryScales = FastllmCudaV41SmallProjectionScales(qWeight, rows);
                    r->outputScales = FastllmCudaV41SmallProjectionScales(oWeight, rows);
                    supported = supported && r->queryScales && r->outputScales;
                } else
#endif
                {
                    supported = supported && FastllmCudaCanUseMarlinBFloat16FP8(qWeight, rows, inner, localHeads * 512) &&
                        FastllmCudaCanUseMarlinBFloat16FP8(oWeight, rows, localGroups * oRank, woB.dims[0]);
                }
                w->ranks.push_back(std::move(r));
            }
            FastllmCudaSetDevice(devices.front());
            if (!supported) return false;
            weightCache = w->weights;
            cache = std::move(w);
        }
        auto &w = *std::static_pointer_cast<V41DraftAttentionWorkspace>(cache);
        if (w.native != native || w.devices != devices || w.heads != heads || w.groups != groups ||
            w.rank != oRank || w.weights->sourceQ != &wq || w.weights->sourceA != &woA || w.weights->sourceB != &woB ||
            w.inputShapes != std::vector<std::vector<int>>{queryInput.dims, kv.dims, window.dims,
                                                           indices.dims, position.dims})
            return false;
        FastllmCudaSetDevice(devices.front());
        if (w.residentWindow) {
            FastllmCudaDsparkPackAttention(queryInput, kv, window, indices, position, w.windowShadow,
                w.windowValid, w.offsets.data(), w.ranks[0]->packet);
        } else for (int i = 0; i < 5; ++i)
            FastllmCudaCopyFromDeviceToDevice((char *)w.ranks[0]->packet.cudaData + w.offsets[i],
                                              sources[i]->cudaData,
                                              i == 4 ? positionBytes : sources[i]->GetBytes());
        struct DispatchScope {
            bool async = MultiCudaSetPersistentAsyncDispatch(true);
            bool ordered = MultiCudaSetWorkerOrderedCapture(false);
            ~DispatchScope() {
                MultiCudaSetWorkerOrderedCapture(ordered);
                MultiCudaSetPersistentAsyncDispatch(async);
            }
        } scope;
        const bool dispatched = MultiCudaRunDeviceCallbacks(devices, [&](int rank, int device) {
            auto &r = *w.ranks[rank];
            if (!w.residentWindow || !native || !FastllmCudaDsparkBroadcastPacket(
                    w.ranks.front()->packet.cudaData, r.packet.cudaData, w.bytes, devices.front(), device))
                FastllmNcclBroadcast(r.packet.cudaData, w.bytes, DataType::INT8, devices.front(), device);
            // Non-owning stack views only describe the packed inputs. Wq_b
            // consumes its raw pointer directly; no temporary heap owners.
            auto data = [&](int i) { return (char *)r.packet.cudaData + w.offsets[i]; };
            Data localKv(DataType::BFLOAT16, kv.dims, DataDevice::CUDA, data(1));
            Data localWindow(DataType::BFLOAT16, window.dims, DataDevice::CUDA, data(2));
            Data localIndices(DataType::INT32, indices.dims, DataDevice::CUDA, data(3));
            for (Data *view : {&localKv, &localWindow, &localIndices})
                view->dataDeviceIds = {device};
            const int *pos = (const int *)((char *)r.packet.cudaData + w.offsets[4]);
            AssertInFastLLM(DsAttentionProjection(
                                data(0), *w.weights->wq.multiDeviceDatas.at(device), r.queryScales, r.query.cudaData,
                                rows, inner, localHeads * 512),
                            "Draft TP Wq_b failed.");
            AssertInFastLLM(FastllmCudaDsparkDraftRotaryTable(r.query, localKv,
                                w.residentWindow ? window : localWindow, rope.ropeDim, rope.base, startPos,
                                rope.originalSeqLen, rope.factor, rope.betaFast, rope.betaSlow, pos, r.table,
                                w.residentWindow ? reinterpret_cast<const int *>(data(2)) : nullptr),
                            "Draft TP rotary failed.");
            // The rank-local reduction scratch is idle until after O-B on this stream.
            AssertInFastLLM(FastllmCudaDsparkDraftSparseAttention(r.query, localKv, r.table,
                                localIndices, r.sink, scale, r.floatSum, r.attention),
                            "Draft TP attention failed.");
            AssertInFastLLM(
                batch > 1 ? FastllmCudaDsparkInverseRotaryBatch(r.attention, rope.ropeDim, rope.base,
                                rope.originalSeqLen, rope.factor, rope.betaFast, rope.betaSlow, pos) :
                FastllmCudaDeepSeekV41RotaryQuantPosition(r.attention, rope.ropeDim, rope.base, startPos,
                                                          1, true, rope.originalSeqLen, rope.factor,
                                                          rope.betaFast, rope.betaSlow, 0, 512, 32, pos),
                "Draft TP inverse rotary failed.");
            AssertInFastLLM(FastllmCudaDeepSeekV4WoA(r.attention,
                                                     *w.weights->woA.multiDeviceDatas.at(device),
                                                     localGroups, oRank, r.woA),
                            "Draft TP WoA failed.");
            const int elements = rows * woB.dims[0];
            if (r.outputScales) {
                // O-B is split along K. Preserve FP32 partials until the owner has the full dot.
                AssertInFastLLM(DsAttentionProjection(r.woA.cudaData, *w.weights->woB.multiDeviceDatas.at(device),
                    r.outputScales, r.floatSum.cudaData, rows, localGroups * oRank, woB.dims[0], true),
                    "Draft TP FP32 O-B failed.");
                if (w.residentWindow && FastllmCudaDsparkReduceToOwnerBf16(
                        static_cast<const float *>(r.floatSum.cudaData), w.ranks.front()->partial.cudaData,
                        elements, devices.front(), device)) return;
                if (!FastllmCudaCustomAllReduce(r.floatSum.cudaData, r.floatSum.cudaData, elements,
                                                 DataType::FLOAT32, device))
                    FastllmNcclAllReduceNoCustom(r.floatSum.cudaData, r.floatSum.cudaData, elements,
                                                DataType::FLOAT32, device);
                if (rank == 0)
                    AssertInFastLLM(FastllmFloatToBF16(r.floatSum.cudaData, r.partial.cudaData, elements),
                                    "Draft TP O-B cast failed.");
                return;
            }
            AssertInFastLLM(FastllmCudaTryMarlinBFloat16MatMulFP8E4M3(r.woA.cudaData,
                *w.weights->woB.multiDeviceDatas.at(device), r.partial.cudaData, rows,
                localGroups * oRank, woB.dims[0]), "Draft TP Wo_b failed.");
            // Match row-parallel BF16 output: local GEMM rounds once,
            // reduction accumulates in FP32, then rounds its final sum.
            const bool reduced = w.residentWindow && FastllmCudaCustomReduceOwnerBF16(
                r.partial.cudaData, elements, devices.front(), device);
            if (!reduced && !FastllmCudaCustomAllReduce(r.partial.cudaData, r.partial.cudaData, elements,
                                            DataType::BFLOAT16, device)) {
                AssertInFastLLM(FastllmBF16ToFloat(r.partial.cudaData, r.floatSum.cudaData, elements),
                                "Draft TP cast failed.");
                FastllmNcclAllReduceNoCustom(r.floatSum.cudaData, r.floatSum.cudaData, elements,
                                             DataType::FLOAT32, device);
                AssertInFastLLM(FastllmFloatToBF16(r.floatSum.cudaData, r.partial.cudaData, elements),
                                "Draft TP cast failed.");
            }
        });
        AssertInFastLLM(dispatched && !FastllmCudaGetThreadError(), "Draft TP dispatch failed.");
        FastllmCudaSetDevice(devices.front());
        output.CopyFrom(w.ranks[0]->partial);
        return true;
    }

    bool TryCudaV41DraftContextProjection(Data &main, Data *const weights[3], int tokens, int embed_dim,
            std::map<int, Data> &descriptors, Data &joined, Data *separate) {
        if (tokens < 2 || tokens > 8 || embed_dim != 5120) return false;
#ifdef FASTLLM_ENABLE_CUTLASS_MXFP8_SM120
        if (FastllmCudaV41FusedProjectionEnabled()) {
            const int device = FastllmCudaGetDevice();
            for (int i = 0; i < 3; ++i) {
                if (weights[i]->multiDeviceData || weights[i]->dataType != FP8_E4M3 ||
                    weights[i]->dims != std::vector<int>{512, embed_dim}) return false;
                if (!weights[i]->cudaData && FastllmCudaGraphIsCapturingFast()) return false;
                weights[i]->ToDevice(CUDA, {device}, true);
            }
            return FastllmCudaV41SharedQuantProjections(main, weights, separate);
        }
#endif
        if (getCudaInfos()->cudaArch != 1030) return false;
        for (int i = 0; i < 3; ++i)
            if (!FastllmCudaCanUseMarlinBFloat16FP8(*weights[i], tokens, embed_dim, 512)) return false;
        const int device = FastllmCudaGetDevice();
        Data &descriptor = descriptors[device];
        if (!descriptor.cudaData) {
            if (FastllmCudaGraphIsCapturingFast()) return false;
            const void *pointers[6];
            for (int i = 0; i < 3; ++i) {
                weights[i]->ToDevice(CUDA, {device}, true);
                if (!FastllmCudaPrepareMarlinBFloat16FP8(*weights[i], tokens, embed_dim, 512)) return false;
                pointers[2 * i] = weights[i]->extraCudaData[4];
                pointers[2 * i + 1] = weights[i]->extraCudaData[5];
            }
            descriptor.dataType = INT8; descriptor.UpdateUnitSize(); descriptor.Resize({int(sizeof(pointers))});
            descriptor.ToDevice(CUDA, {device}, false); descriptor.Allocate(false);
            FastllmCudaCopyFromHostToDevice(descriptor.cudaData, pointers, sizeof(pointers));
        }
        joined.dataType = BFLOAT16; joined.UpdateUnitSize(); joined.Resize({3, tokens, 512});
        joined.ToDevice(CUDA, {device}, false); joined.Allocate(false);
        if (!FastllmCudaDsparkContextProjection(main.cudaData, descriptor.cudaData, joined.cudaData, tokens)) return false;
        for (int i = 0; i < 3; ++i) {
            separate[i].FakeFrom(joined, size_t(i) * tokens * 512 * 2);
            separate[i].Resize({tokens, 512});
        }
        return true;
    }

    bool TryCudaV41DraftHead(Data &input, Data &weight, Data &output) {
#ifdef FASTLLM_ENABLE_CUTLASS_MXFP8_SM120
        return FastllmCudaTryFp8DraftHead(input, weight, output);
#else
        return false;
#endif
    }

    static bool UseSm103DraftAttention(int block) {
        return block == 5 && FastllmCudaRuntimeArch() == 103 &&
            !V41DraftEnvFlag("FASTLLM_DSV41_REFERENCE_MATH") && !V41DraftEnvFlag("FASTLLM_DSV41_LEGACY_ATTN");
    }

    bool CudaV41DraftPrefersOwnerAttention(int block, int width, int heads) {
        return width == 132 && heads == 64 && UseSm103DraftAttention(block);
    }

    bool CudaV41DraftPadsPartialHistory(int window, int block) {
        return window == 128 && UseSm103DraftAttention(block);
    }

    bool CudaV41DraftOverlapsHc(int dim, int rows) {
        const int arch = getCudaInfos()->cudaArch;
        return dim == 5120 && ((arch == 1030 && rows == 5) || (arch == 1200 && rows >= 2 && rows <= 8));
    }

    bool TryCudaV41DraftPositionPair(Data &position, int start, int anchor) {
        if (!position.cudaData || position.dims != std::vector<int>{2} || FastllmCudaRuntimeArch() != 120)
            return false;
        AssertInFastLLM(FastllmCudaDsparkSetPositionPair(position.cudaData, start, anchor),
                        "DSpark proposal metadata update failed");
        return true;
    }

    bool CudaV41DraftHcEnabled() {
        return !V41DraftEnvFlag("FASTLLM_DSV41_REFERENCE_MATH") &&
            !V41DraftEnvFlag("FASTLLM_DSV41_LEGACY_HCMIX") &&
            !V41DraftEnvFlag("FASTLLM_DSV41_LEGACY_HCMIX_DECODE") &&
            !V41DraftEnvFlag("FASTLLM_DSV41_DISABLE_HCPRENORM");
    }

    bool TryCudaV41DraftHcPostMixPreNorm(const Data &input, const Data &residual,
            const Data &previousPre, const Data &previousPost, const Data &previousComb,
            Data &fn, Data &scale, Data &base, Data &normWeight,
            int hcMult, int iters, float mixEps, float normEps,
            Data &hidden, Data &pre, Data &post, Data &comb, Data &output) {
        if (!CudaV41DraftHcEnabled() || hcMult != 4 || residual.dataDevice != DataDevice::CUDA ||
            residual.multiDeviceData || residual.dims.size() != 4 || residual.dims[0] <= 0 ||
            residual.dims[1] <= 0 || residual.dataType != DataType::BFLOAT16 ||
            residual.dataDeviceIds != std::vector<int>{FastllmCudaGetDevice()}) return false;
        const int64_t tokens = (int64_t)residual.dims[0] * residual.dims[1];
        const int d = residual.dims[3];
        if (tokens < 2 || tokens > 8 || d < 4096 || d > 8192 || d % 1024 ||
            (d > 6144 && tokens <= 6)) return false;
        for (Data *w : {&fn, &scale, &base, &normWeight}) {
            if (w->multiDeviceData || w->dataType != DataType::FLOAT32) return false;
            w->ToDevice(DataDevice::CUDA, residual.dataDeviceIds, true);
        }
        return FastllmCudaDeepSeekV41HcPostMixPreNorm(input, residual, previousPre,
            previousPost, previousComb, fn, scale, base, normWeight,
            iters, mixEps, normEps, hidden, pre, post, comb, output);
    }
}
