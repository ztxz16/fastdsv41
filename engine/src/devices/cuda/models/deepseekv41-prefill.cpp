#include "devices/cuda/deepseekv41-fusion.h"
#include "../../../models/deepseekv41_execution.h"
#include "devices/cuda/deepseekv41-graph-backend.h"
#include "baseblock.h"
#include "devices/cpu/cpudevice.h"
#include "devices/cuda/cudadevice.h"
#include "devices/cuda/fastllm-cuda-hybrid-output.h"
#include "devices/cuda/fastllm-cuda-v41-gguf.h"
#include "utils.h"
#include "fastllm-cuda.cuh"
#include "devices/cuda/fastllm-cuda-linear-output.h"
#include "devices/multicuda/fastllm-multicuda.cuh"
#include <algorithm>
#include <climits>
#include <cmath>

namespace fastllm {
    static bool PrefillPrefixLayout(const V41PrefillAttentionPrefix &p, int rows, int hidden,
                                    const std::vector<int> &devices) {
        if (!p.compressedKV || !p.indices || p.headsPerGroup < 1 || p.oRank < 1 || p.indices->dims.size() != 3 ||
            p.indices->dims[0] != 1 || p.indices->dims[1] != rows || p.indices->dataType != INT32)
            return false;
        for (int device : devices) {
            const Data *tensors[] = {&p.queryB, &p.queryNorm, &p.kvNorm,      &p.sink,  &p.woA,
                                     &p.woB,    p.windowKV,   p.compressedKV, p.indices};
            for (const Data *tensor : tensors) {
                if (!tensor) continue;
                auto it = tensor->multiDeviceDatas.find(device);
                if (it == tensor->multiDeviceDatas.end() || !it->second || !it->second->cudaData ||
                    it->second->dataDeviceIds != std::vector<int>{device})
                    return false;
            }
            auto local = [&](const Data &d) -> Data & { return *d.multiDeviceDatas.at(device); };
            const int heads = local(p.sink).Count(0), cols = (heads / p.headsPerGroup) * p.oRank;
            if (heads <= 0 || heads % p.headsPerGroup ||
                local(p.queryB).dims != std::vector<int>{heads * 512, int(p.queryNorm.Count(0))} ||
                local(p.kvNorm).Count(0) != 512 || p.queryNorm.dataType != FLOAT32 || p.kvNorm.dataType != FLOAT32 ||
                local(p.woB).dims != std::vector<int>{hidden, cols} ||
                local(p.woA).Count(0) != size_t(cols) * p.headsPerGroup * 512 ||
                local(*p.indices).dims != p.indices->dims || local(*p.compressedKV).dims != p.compressedKV->dims)
                return false;
        }
        return true;
    }

    static bool PrefillFirstProjection(V41PrefillAttentionPrefix &p, int device, Data &qr, Data &kv, int rows,
                                       float eps) {
        auto local = [&](const Data &d) -> Data & { return *d.multiDeviceDatas.at(device); };
        const int heads = local(p.sink).Count(0);
        auto alloc = [&](Data &d, const std::vector<int> &shape) {
            d.dataType = BFLOAT16;
            d.UpdateUnitSize();
            d.Resize(shape);
            d.ToDevice(CUDA, {device}, false);
            d.Allocate();
        };
        Data qn, kn, q, ids, attention, projected;
        alloc(qn, qr.dims);
        alloc(kn, kv.dims);
        alloc(q, {1, rows, heads * 512});
        if (!FastllmCudaRMSNorm(qr, local(p.queryNorm), qn, eps) || !FastllmCudaRMSNorm(kv, local(p.kvNorm), kn, eps) ||
            (p.quantizeQuery && !FastllmCudaDeepSeekV41QuantizeActivation(qn, qn)))
            return false;
        DoCudaLinear(qn, local(p.queryB), *GetEmptyData(), q);
        q.Reshape({1, rows, heads, 512});
        auto rotate = [&](Data &d, bool inverse, int mode) {
            return FastllmCudaDeepSeekV41RotaryQuant(d, p.rope.ropeDim, p.rope.base, p.start, 1, inverse,
                                                     p.rope.originalSeqLen, p.rope.factor, p.rope.betaFast,
                                                     p.rope.betaSlow, mode, 512, 32);
        };
        auto dims = p.indices->dims;
        dims[1] = rows;
        ids.FakeFrom(local(*p.indices), 0);
        ids.Resize(dims);
        ids.expansionSize = ids.Count(0);
        ids.expansionBytes = ids.GetBytes();
        if (!rotate(q, false, 0) || !rotate(kn, false, 1) ||
            !FastllmCudaDeepSeekV41SparseAttention(q, kn, p.windowKV ? &local(*p.windowKV) : nullptr,
                                                   &local(*p.compressedKV), &ids, local(p.sink), p.window, p.start,
                                                   p.scale, attention) ||
            !rotate(attention, true, 1) ||
            !FastllmCudaDeepSeekV4WoA(attention, local(p.woA), heads / p.headsPerGroup, p.oRank, projected) ||
            (p.quantizeB && !FastllmCudaDeepSeekV41QuantizeActivation(projected, projected)))
            return false;
        DoCudaLinear(projected, local(p.woB), *GetEmptyData(), local(p.output));
        return true;
    }

    bool CudaV41CanHandoffPrefill(int rows) {
#ifdef FASTLLM_ENABLE_DSV4_MOE_DEEPGEMM_SM120
        return rows >= 2048;
#else
        return false;
#endif
    }

    bool TryCudaV41PrefillExpertHandoff(DeepSeekV41DecodeWorkspace &ws, const std::vector<Data *> &weights,
                                        const std::vector<int> &devices, Data &residual, Data &hidden,
                                        Data &norm, float eps, float limit, int preparedRows,
                                        V41PrefillQkvConsumer *nextQkv,
                                        const std::function<void()> &prepareShared, int retainedRows) {
        const bool lastStripe = retainedRows > 0;
#ifndef FASTLLM_ENABLE_DSV4_MOE_DEEPGEMM_SM120
        return false;
#else
        auto &x = ws.ffnInput, &ids = ws.expertIndex, &scores = ws.expertScore;
        if (retainedRows < 0 || (lastStripe && nextQkv)) return false;
        if (preparedRows < 0 || devices.size() != 8 || x.dims.size() != 2 || x.dataType != BFLOAT16 || !CudaV41CanHandoffPrefill(x.dims[0]) ||
            retainedRows > x.dims[0] / 2 ||
            x.Count(0) > INT_MAX || x.dims[1] < 4096 || x.dims[1] > 8192 || x.dims[1] % 256 ||
            residual.dims != std::vector<int>({1, x.dims[0], 4, x.dims[1]}) || residual.dataType != BFLOAT16 ||
            ids.dims.size() != 2 || ids.dims[0] != x.dims[0] || ids.dims[1] < 1 || ids.dims[1] > 16 ||
            ids.dataType != INT32 || scores.dataType != FLOAT32 || scores.dims != ids.dims ||
            norm.dataType != FLOAT32 || norm.dims != std::vector<int>{x.dims[1]} ||
            ws.ffnPre.dataType != FLOAT32 || ws.ffnPost.dataType != FLOAT32 || ws.ffnComb.dataType != FLOAT32 ||
            ws.ffnPre.Count(0) != size_t(x.dims[0]) * 4 || ws.ffnPost.Count(0) != ws.ffnPre.Count(0) ||
            ws.ffnComb.Count(0) != ws.ffnPre.Count(0) * 4 || weights.size() < 4 || weights[0] || weights[1] ||
            !weights[2] || weights[2]->dataType != NVFP4 || weights[2]->tpAxis != 0 ||
            weights[2]->tpRanges.empty() || FastllmCudaGetNcclForceSync() || FastllmCudaGraphIsCapturingFast() ||
            V41EnvFlag("FASTLLM_DISABLE_NCCL") || V41EnvFlag("FASTLLM_DSV41_DISABLE_HCPRENORM") ||
            V41EnvFlag("FASTLLM_DSV41_REFERENCE_MATH"))
            return false;
        auto replicated = [&](Data &d) {
            if (!d.IsTensorParallelReplicated())
                return false;
            for (int device : devices) {
                auto i = d.multiDeviceDatas.find(device);
                if (i == d.multiDeviceDatas.end() || !i->second || !i->second->cudaData ||
                    i->second->dataDeviceIds != std::vector<int>{device} || i->second->Count(0) != d.Count(0))
                    return false;
            }
            return true;
        };
        for (Data *d : {&x, &ids, &scores, &residual, &ws.ffnPre, &ws.ffnPost, &ws.ffnComb, &norm})
            if (!replicated(*d))
                return false;
        // Reuse already prepared TP expert shards. Cold and other layouts
        // populate their normal backend caches through the existing dispatch.
        std::vector<std::vector<Data *>> shards(devices.size(), std::vector<Data *>(weights.size()));
        for (size_t j = 2; j < weights.size(); ++j) {
            if (!weights[j] || weights[j]->dataType != NVFP4)
                return false;
            for (size_t rank = 0; rank < devices.size(); ++rank) {
                auto it = weights[j]->multiDeviceDatas.find(devices[rank]);
                if (it == weights[j]->multiDeviceDatas.end() || !it->second || !it->second->cudaData ||
                    it->second->tpLinearType != (j % 2 ? TP_LINEAR_COLUMN : TP_LINEAR_ROW))
                    return false;
                shards[rank][j] = it->second;
            }
        }
        std::vector<int> ok(devices.size());
        if (!MultiCudaRunDeviceCallbacks(devices,
                                         [&](int rank, int) { ok[rank] = FastllmCudaRuntimeArch() == 120; }) ||
            std::find(ok.begin(), ok.end(), 0) != ok.end() || !FastllmInitNccl(devices))
            return false;
        prepareShared();
        auto &shared = ws.sharedExpertOut;
        if (shared.dataType != BFLOAT16 || shared.Count(0) != x.Count(0) || !replicated(shared) ||
            ws.sharedExpertPartition != V41SharedExpertPartition::Replicated)
            return false;
        const int rows = x.dims[0], dim = x.dims[1], cut = (rows + 1) / 2;
        const bool joinShards = !lastStripe && dim % devices.size() == 0 && !FastllmCudaGetNcclForceSync();
        auto &sum = ws.reductionBuffers["moe_routed_sum"];
        // Allocate before submitting either collective. Both halves borrow disjoint rows.
        V41AllocLike(sum, FLOAT32, x.dims, x, devices);
        V41AllocLike(hidden, BFLOAT16, residual.dims, x, devices);
        if (!lastStripe) V41AllocLike(ws.attnInput, BFLOAT16, {1, rows, dim}, x, devices);
        if (nextQkv) {
            for (auto *w : {&nextQkv->queryWeight, &nextQkv->keyWeight}) {
                if (w->dataType != FP8_E4M3 || w->dims.size() != 2 || w->dims[1] != dim || w->dims[0] <= 0 ||
                    !replicated(*w)) {
                    nextQkv = nullptr;
                    break;
                }
            }
            if (nextQkv) {
                V41AllocLike(ws.qr, BFLOAT16, {1, rows, nextQkv->queryWeight.dims[0]}, x, devices);
                V41AllocLike(ws.kv, BFLOAT16, {1, rows, nextQkv->keyWeight.dims[0]}, x, devices);
                V41AllocLike(ws.attnInputQuantized, BFLOAT16, {1, rows, dim}, x, devices);
            }
        }
        // Only read caches produced by an earlier layer. The original path still owns every cache update.
        auto *prefix = nextQkv ? nextQkv->prefix : nullptr;
        if (prefix && !PrefillPrefixLayout(*prefix, rows, dim, devices)) prefix = nullptr;
        if (prefix) V41AllocLike(prefix->output, BFLOAT16, {1, cut, dim}, x, devices);
        std::vector<int> prefixDone(devices.size());
        const bool submitted = MultiCudaRunDeviceCallbacks(devices, [&](int rank, int device) {
            auto &result = *sum.multiDeviceDatas.at(device);
            auto view = [&](Data &v, Data &d, int first, const std::vector<int> &shape) {
                auto &local = *d.multiDeviceDatas.at(device);
                v.FakeFrom(local, size_t(first) * (d.Count(0) / rows) * d.unitSize);
                v.Resize(shape);
                v.expansionDims = shape;
                v.expansionSize = v.Count(0);
                v.expansionBytes = v.GetBytes();
            };
            auto produce = [&](int first, int count) {
                Data inputRows, rowIds, rowScores, routed;
                view(inputRows, x, first, {count, dim});
                view(rowIds, ids, first, {count, ids.dims[1]});
                view(rowScores, scores, first, rowIds.dims);
                view(routed, sum, first, inputRows.dims);
                AssertInFastLLM(FastllmCudaMergeMOEV41NativeResident(inputRows, routed, shards[rank].data(),
                                                                     weights.size(), rowIds, rowScores, limit),
                                "Prefill TP expert dispatch failed.");
            };
            auto consume = [&](int first, int count) {
                Data routed, sharedRows, residualRows, post, comb, nextHidden, previousPre, nextInput;
                view(routed, sum, first, {count, dim});
                view(sharedRows, shared, first, routed.dims);
                view(residualRows, residual, first, {1, count, 4, dim});
                view(nextHidden, hidden, first, residualRows.dims);
                view(post, ws.ffnPost, first, {1, count, 4});
                view(comb, ws.ffnComb, first, {1, count, 4, 4});
                view(previousPre, ws.ffnPre, first, post.dims);
                if (!lastStripe) view(nextInput, ws.attnInput, first, {1, count, dim});
                AssertInFastLLM(
                    (joinShards ? FastllmCudaDeepSeekV41HcPost(sharedRows, residualRows, post, comb, nextHidden)
                                : FastllmCudaDeepSeekV41MoeHcPost(routed, sharedRows, residualRows, post, comb, nextHidden)) &&
                        (lastStripe || FastllmCudaDeepSeekV41HcPreNorm(nextHidden, previousPre, *norm.multiDeviceDatas.at(device),
                                                                       eps, nextInput)),
                    "Prefill TP expert post/next attention input failed.");
                if (nextQkv) {
                    Data quant, qr, kv;
                    auto &qw = *nextQkv->queryWeight.multiDeviceDatas.at(device);
                    auto &kw = *nextQkv->keyWeight.multiDeviceDatas.at(device);
                    view(quant, ws.attnInputQuantized, first, nextInput.dims);
                    view(qr, ws.qr, first, {1, count, qw.dims[0]});
                    view(kv, ws.kv, first, {1, count, kw.dims[0]});
                    AssertInFastLLM(FastllmCudaDeepSeekV41QuantizeActivation(nextInput, quant),
                                    "Next attention stripe quantization failed.");
                    DoCudaLinear(quant, qw, *GetEmptyData(), qr);
                    DoCudaLinear(quant, kw, *GetEmptyData(), kv);
                    if (prefix && first == 0)
                        prefixDone[rank] = PrefillFirstProjection(*prefix, device, qr, kv, count, eps);
                }
            };
            try {
                if (lastStripe) {
                    const int first = rows - retainedRows;
                    produce(first, rows - first);
                    float *live = static_cast<float *>(result.cudaData) + size_t(first) * dim;
                    FastllmNcclAllReduceNoCustom(live, live, (rows - first) * dim, FLOAT32, device);
                    AssertInFastLLM(!FastllmCudaGetThreadError(), "Prefill boundary expert reduction failed.");
                    consume(first, rows - first);
                    return;
                }
                if (preparedRows != cut) produce(0, cut);
                const auto produceSecond = [&] { produce(cut, rows - cut); };
                const auto consumeFirst = [&] { consume(0, cut); };
                if (joinShards) {
                    FastllmNcclJoinPrefillExperts(static_cast<float *>(result.cudaData),
                        static_cast<uint16_t *>(shared.multiDeviceDatas.at(device)->cudaData),
                        cut * dim, (rows - cut) * dim, devices.size(), device, produceSecond, consumeFirst);
                } else {
                    FastllmNcclPrefillProduceConsume(static_cast<float *>(result.cudaData), cut * dim,
                        (rows - cut) * dim, device, produceSecond, consumeFirst);
                }
                consume(cut, rows - cut);
            } catch (...) {
                FastllmNcclAbort("prefill expert dispatch");
                throw;
            }
        });
        AssertInFastLLM(submitted, "TP prefill expert handoff failed.");
        if (nextQkv) nextQkv->ready = true;
        if (prefix)
            prefix->ready = std::all_of(prefixDone.begin(), prefixDone.end(), [](int done) { return done != 0; });
        return true;
#endif
    }

    bool TryCudaV41PrefillAttentionStripes(const Data &q, const Data &kv, const Data *ring,
                                           const Data *compressed, const Data *indices, Data &sink, Data &woA,
                                           Data &woB, const V41RopeParams &rope, int window, int windowStart,
                                           int ropeStart, float scale, int groups, int oRank, bool quantizeB,
                                           const std::vector<int> &devices, Data &output,
                                           V41PrefillFfnConsumer *ffn, Data *scratch) {
        const int world = devices.size();
        const bool pair = world == 2 && !ffn && quantizeB && woB.dataType == FP8_E4M3 &&
            !V41EnvFlag("FASTLLM_DISABLE_NCCL") && q.dims.size() == 4 && q.dims[1] >= 16384;
        if ((!pair && world != 8) || q.dims.size() != 4 || q.dims[0] != 1 || q.dims[1] < 2048 || q.dims[3] != 512 ||
            !q.IsTensorParallelSharded() || q.tpAxis != 2 || q.dataType != BFLOAT16 ||
            !kv.IsTensorParallelReplicated() || kv.dataType != BFLOAT16 ||
            kv.dims != std::vector<int>({1, q.dims[1], 512}) || woB.dims.size() != 2 ||
            (woB.dataType != FP8_E4M3 && woB.dataType != BFLOAT16) ||
            (woA.dataType != FP8_E4M3 && woA.dataType != BFLOAT16) ||
            window <= 0 || groups < 1 || q.dims[2] % groups || oRank <= 0 ||
            FastllmCudaGraphIsCapturingFast() || V41EnvFlag("FASTLLM_DSV41_REFERENCE_MATH") ||
            V41EnvFlag("FASTLLM_DSV41_DISABLE_FAKE_QUANT")) return false;
        const int rows = q.dims[1], hidden = woB.dims[0];
        // Align the stripe boundary to ring slot zero. Stripe B can then borrow
        // the preceding window in natural order, even at a nonzero chunk origin.
        if (FastllmCudaGetNcclForceSync() || hidden <= 0 || int64_t(rows) * hidden < 8 * 1024 * 1024 ||
            int64_t(rows) + std::max(windowStart, ropeStart) > INT_MAX) return false;
        // With two ranks the second projection hides the first all-reduce.
        // Leave enough work for that overlap, but less exposed communication
        // at the end. Two thirds applies only to long compressed attention.
        const int boundary = pair && compressed && indices && rows >= 32768 && rows <= INT_MAX - 2
            ? rows - (rows + 2) / 3 : rows / 2;
        const int cut = boundary - (windowStart + boundary) % window;
        const int longest = std::max(cut, rows - cut);
        const bool skipFirstStripe = ffn && ffn->retainedRows > 0 && ffn->retainedRows <= rows - cut;
        if (cut < window || cut <= 0 || cut >= rows || int64_t(longest) * hidden > INT_MAX - 255 ||
            int64_t(cut) * hidden % world || int64_t(rows - cut) * hidden % world ||
            (windowStart && !ring) || bool(compressed) != bool(indices)) return false;
        if ((ring && (ring->dims.size() != 3 || ring->dims[1] != window)) ||
            (indices && (indices->dims.size() != 3 || indices->dims[0] != 1 ||
             indices->dims[1] != rows || indices->dataType != INT32))) return false;
        const int headsPerGroup = q.dims[2] / groups;
        for (int device : devices) {
            for (const Data *t : {&q, &kv, ring, compressed, indices, (const Data *)&sink,
                                  (const Data *)&woA, (const Data *)&woB}) {
                if (!t) continue;
                auto it = t->multiDeviceDatas.find(device);
                if (it == t->multiDeviceDatas.end() || !it->second || !it->second->cudaData ||
                    it->second->dataDeviceIds != std::vector<int>{device}) return false;
                if ((t == &kv || t == ring || t == indices || t == compressed) &&
                    it->second->dims != t->dims) return false;
            }
            auto &query = *q.multiDeviceDatas.at(device);
            if (query.dims.size() != 4 || query.dims[0] != 1 || query.dims[1] != rows ||
                query.dims[3] != 512 || query.dims[2] < 1 || query.dims[2] % headsPerGroup ||
                sink.multiDeviceDatas.at(device)->Count(0) != uint64_t(query.dims[2])) return false;
            int cols = query.dims[2] / headsPerGroup * oRank;
            if (woB.multiDeviceDatas.at(device)->dims != std::vector<int>({hidden, cols}) ||
                woA.multiDeviceDatas.at(device)->Count(0) != uint64_t(cols) * headsPerGroup * 512) return false;
        }
        if (!FastllmInitNccl(devices)) return false;
        const int maxCount = longest * hidden;
        std::vector<void *> staging(world, nullptr);
        std::vector<int> supported(world);
        if (!MultiCudaRunDeviceCallbacks(devices, [&](int rank, int) {
            supported[rank] = FastllmCudaRuntimeArch() == 120;
            if (!pair && supported[rank])
                FastllmCudaTryMalloc(&staging[rank], (size_t(maxCount) + maxCount / world) * sizeof(float));
        })) return false;
        if (pair && std::find(supported.begin(), supported.end(), 0) != supported.end()) return false;
        auto release = [&] {
            if (pair) return;
            MultiCudaRunDeviceCallbacks(devices, [&](int rank, int) {
                if (staging[rank] && !FastllmCudaFreeAfterCurrentThreadStream(staging[rank]))
                    FastllmCudaFree(staging[rank]);
            });
        };
        if (!pair && std::find(staging.begin(), staging.end(), nullptr) != staging.end()) {
            release();
            return false;
        }
        try {
            std::vector<std::vector<Data *>> expertShards;
            std::vector<int> produced;
            if (ffn) {
                auto replicas = [&](Data &d) {
                    if (!d.IsTensorParallelReplicated()) return false;
                    for (int device : devices) {
                        auto it = d.multiDeviceDatas.find(device);
                        if (it == d.multiDeviceDatas.end() || !it->second || !it->second->cudaData ||
                            it->second->dims != d.dims)
                            return false;
                    }
                    return true;
                };
                auto &ws = ffn->ws;
                if (int64_t(rows) * 4 * hidden > INT_MAX || ffn->residual.dataType != BFLOAT16 ||
                    ffn->norm.dataType != FLOAT32 ||
                    ffn->residual.dims != std::vector<int>({1, rows, 4, hidden}) ||
                    ffn->norm.dims != std::vector<int>({hidden}) || ffn->gate.dims.size() != 2 ||
                    int64_t(rows) * ffn->gate.dims[0] > INT_MAX ||
                    ffn->bias.Count(0) != size_t(ffn->gate.dims[0]) || ffn->gate.dims[0] < ffn->topK ||
                    ffn->gate.dims[1] != hidden || ffn->topK < 1 || ffn->topK > 16 ||
                    ffn->gate.dataType != FLOAT32 || ffn->bias.dataType != FLOAT32 ||
                    ws.attnPost.Count(0) != size_t(rows) * 4 || ws.attnComb.Count(0) != size_t(rows) * 16 ||
                    ws.attnPre.Count(0) != size_t(rows) * 4 || !replicas(ffn->residual) ||
                    !replicas(ws.attnPost) || !replicas(ws.attnPre) || !replicas(ws.attnComb))
                    ffn = nullptr;
                if (ffn) {
                    for (Data *w : {&ffn->gate, &ffn->bias, &ffn->norm}) {
                        if (!w->multiDeviceData) PrepareMultiCudaReplicatedData(*w, devices, true);
                        if (!replicas(*w)) {
                            ffn = nullptr;
                            break;
                        }
                    }
                }
                if (ffn) {
                    V41AllocLike(ffn->hidden, BFLOAT16, ffn->residual.dims, kv, devices);
                    V41AllocLike(ws.ffnInput, BFLOAT16, {1, rows, hidden}, kv, devices);
                    V41AllocLike(ws.gateInput, FLOAT32, {rows, hidden}, kv, devices);
                    V41AllocLike(ws.gateLogits, FLOAT32, {rows, ffn->gate.dims[0]}, kv, devices);
                    V41AllocLike(ws.expertIndex, INT32, {rows, ffn->topK}, kv, devices);
                    V41AllocLike(ws.expertScore, FLOAT32, {rows, ffn->topK}, kv, devices);
#ifdef FASTLLM_ENABLE_DSV4_MOE_DEEPGEMM_SM120
                    if (!skipFirstStripe && cut == (rows + 1) / 2 && hidden >= 4096 && hidden <= 8192 && hidden % 256 == 0 &&
                        ffn->weights.size() > 3) {
                        expertShards.resize(world, std::vector<Data *>(ffn->weights.size()));
                        bool ready = true;
                        for (size_t j = 2; ready && j < ffn->weights.size(); ++j) {
                            auto *w = ffn->weights[j];
                            if (!w || w->dataType != NVFP4) {
                                ready = false;
                                break;
                            }
                            for (int rank = 0; rank < world; ++rank) {
                                auto it = w->multiDeviceDatas.find(devices[rank]);
                                if (it == w->multiDeviceDatas.end() || !it->second || !it->second->cudaData ||
                                    it->second->tpLinearType != (j % 2 ? TP_LINEAR_COLUMN : TP_LINEAR_ROW)) {
                                    ready = false;
                                    break;
                                }
                                expertShards[rank][j] = it->second;
                            }
                        }
                        if (!ready)
                            expertShards.clear();
                        else {
                            produced.resize(world);
                            V41AllocLike(ws.reductionBuffers["moe_routed_sum"], FLOAT32, {rows, hidden}, kv,
                                         devices);
                        }
                    }
#endif
                }
            }
            V41AllocLike(output, BFLOAT16, {1, rows, hidden}, kv, devices);
            bool dispatched = MultiCudaRunDeviceCallbacks(devices, [&](int rank, int device) {
                auto slice = [](Data &v, const Data &base, int first, int n) {
                    auto dims = base.dims;
                    dims[1] = n;
                    v.FakeFrom(base, size_t(first) * base.strides[1] * base.unitSize);
                    v.Resize(dims);
                    v.expansionSize = v.Count(0);
                    v.expansionBytes = v.GetBytes();
                };
                Data &query = *q.multiDeviceDatas.at(device), &keys = *kv.multiDeviceDatas.at(device);
                Data &result = *output.multiDeviceDatas.at(device);
                Data attention, projected, previous;
                // This branch bypasses the ordinary attention output. Reuse
                // its rank-local lease for both sequential stripe computations
                // rather than claiming a second large block after pool seal.
                if (pair && scratch && scratch->IsTensorParallelSharded() && scratch->tpAxis == 2 &&
                    scratch->multiDeviceDatas.count(device)) {
                    auto *local = scratch->multiDeviceDatas.at(device);
                    if (local && local->cudaWorkspace && local->cudaData && local->dataType == BFLOAT16 &&
                        local->dims == query.dims && local->strides == query.strides &&
                        local->dataDeviceIds == query.dataDeviceIds && local->expansionSize >= query.Count(0) &&
                        local->cudaData != query.cudaData && local->expansionDims.empty()) {
                        slice(attention, *local, 0, rows);
                    }
                }
                slice(previous, keys, cut - window, window);
                auto compute = [&](int first, int count) {
                    Data x, k, ids, y;
                    slice(x, query, first, count);
                    slice(k, keys, first, count);
                    slice(y, result, first, count);
                    if (indices) slice(ids, *indices->multiDeviceDatas.at(device), first, count);
                    const Data *history = first ? &previous : (ring ? ring->multiDeviceDatas.at(device) : nullptr);
                    Data paddedAttention;
                    bool ok = FastllmCudaDeepSeekV41SparseAttention(x, k, history,
                        compressed ? compressed->multiDeviceDatas.at(device) : nullptr,
                        indices ? &ids : nullptr, *sink.multiDeviceDatas.at(device),
                        window, windowStart + first, scale, attention);
#if defined(FASTLLM_ENABLE_CUTLASS_MXFP8_SM120) && defined(FASTLLM_CUTLASS_FP8_ENABLE_SM120)
                    if (pair && ok && FastllmCudaHybridRotaryWoA(attention,
                            *woA.multiDeviceDatas.at(device), query.dims[2] / headsPerGroup,
                            oRank, projected, rope, ropeStart + first) &&
                        FastllmCudaTryMxfp8QuantizedLinear(projected, *woB.multiDeviceDatas.at(device), y)) return;
#endif
                    ok = ok && FastllmCudaDeepSeekV41RotaryQuant(attention, rope.ropeDim, rope.base, ropeStart + first,
                            1, true, rope.originalSeqLen, rope.factor, rope.betaFast, rope.betaSlow, 1, 512, 32);
                    Data *projection = &attention;
                    if (ok && first > cut) {
                        // Keep the O GEMM tile choice and TP summation order for the retained rows.
                        auto shape = attention.dims;
                        shape[1] += first - cut;
                        paddedAttention.dataType = BFLOAT16;
                        paddedAttention.UpdateUnitSize();
                        paddedAttention.Resize(shape);
                        paddedAttention.ToDevice(CUDA, {device}, false);
                        paddedAttention.Allocate();
                        const size_t pad = size_t(first - cut) * shape[2] * shape[3] * sizeof(uint16_t);
                        FastllmCudaMemset0(paddedAttention.cudaData, pad);
                        ok = FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(
                            static_cast<char *>(paddedAttention.cudaData) + pad, attention.cudaData, attention.GetBytes());
                        slice(y, result, cut, rows - cut);
                        projection = &paddedAttention;
                    }
                    ok = ok && FastllmCudaDeepSeekV4WoA(*projection, *woA.multiDeviceDatas.at(device),
                            query.dims[2] / headsPerGroup, oRank, projected) &&
                        (!quantizeB || FastllmCudaDeepSeekV41QuantizeActivation(projected, projected));
                    AssertInFastLLM(ok, "DeepSeek V4.1 prefill attention stripe failed.");
                    DoCudaLinear(projected, *woB.multiDeviceDatas.at(device),
                                 *GetEmptyData(), y);
                };
                auto consume = [&](int first, int count) {
                    auto &ws = ffn->ws;
                    auto local = [&](Data &d) -> Data & { return *d.multiDeviceDatas.at(device); };
                    auto rowsView = [&](Data &v, Data &d, int offset, const std::vector<int> &shape) {
                        v.FakeFrom(d, size_t(offset) * d.unitSize);
                        v.Resize(shape);
                        v.expansionDims = shape;
                        v.expansionSize = v.Count(0);
                        v.expansionBytes = v.GetBytes();
                    };
                    Data y, r, p, c, h, pre, norm, flt, logits, ix, scores;
                    const int experts = ffn->gate.dims[0], k = ffn->topK;
                    rowsView(y, result, first * hidden, {1, count, hidden});
                    rowsView(r, local(ffn->residual), first * 4 * hidden, {1, count, 4, hidden});
                    rowsView(h, local(ffn->hidden), first * 4 * hidden, r.dims);
                    rowsView(p, local(ws.attnPost), first * 4, {1, count, 4});
                    rowsView(c, local(ws.attnComb), first * 16, {1, count, 4, 4});
                    rowsView(pre, local(ws.attnPre), first * 4, p.dims);
                    rowsView(norm, local(ws.ffnInput), first * hidden, {1, count, hidden});
                    rowsView(flt, local(ws.gateInput), first * hidden, {count, hidden});
                    rowsView(logits, local(ws.gateLogits), first * experts, {count, experts});
                    rowsView(ix, local(ws.expertIndex), first * k, {count, k});
                    rowsView(scores, local(ws.expertScore), first * k, ix.dims);
                    AssertInFastLLM(
                        FastllmCudaDeepSeekV41HcPost(y, r, p, c, h) &&
                            FastllmCudaDeepSeekV41HcPreNorm(h, pre, local(ffn->norm), ffn->eps, norm),
                        "Attention stripe HC failed.");
                    auto &inputs = local(ws.gateInput);
                    auto &weights = local(ffn->gate);
                    auto &outputs = local(ws.gateLogits);
                    AssertInFastLLM(FastllmBF16ToFloat(norm.cudaData, flt.cudaData, count * hidden),
                                    "Prefill router input conversion failed.");
                    if (!FastllmCudaFp32LinearSlice(inputs, weights, outputs, first, count)) {
                        if (first == 0)
                            FastllmCudaMemset0(static_cast<float *>(inputs.cudaData) + size_t(count) * hidden,
                                               size_t(rows - count) * hidden * sizeof(float));
                        AssertInFastLLM(FastllmCudaMatMulFloat32(inputs, weights, *GetEmptyData(), outputs,
                                                                 rows, hidden, experts),
                                        "Prefill router projection failed.");
                    }
                    AssertInFastLLM(FastllmCudaDeepSeekV4RouteScoreTransform(logits, 2) &&
                                    FastllmCudaSelectExpert(logits, &local(ffn->bias), ix, scores, k, true, ffn->scale),
                                    "Prefill router selection failed.");
#ifdef FASTLLM_ENABLE_DSV4_MOE_DEEPGEMM_SM120
                    if (first == 0 && !expertShards.empty()) {
                        Data sum;
                        rowsView(sum, local(ws.reductionBuffers.at("moe_routed_sum")), 0, {count, hidden});
                        norm.Reshape({count, hidden});
                        produced[rank] = FastllmCudaMergeMOEV41NativeResident(
                            norm, sum, expertShards[rank].data(), expertShards[rank].size(), ix, scores,
                            ffn->swiglu);
                        AssertInFastLLM(!FastllmCudaGetThreadError(), "Attention stripe expert CUDA error.");
                    }
#endif
                };
                try {
                    if (ffn && skipFirstStripe) {
                        // Only the final stripe can supply rows to the decoder. Preserve
                        // its GEMM shape and reduce-scatter ownership for the live rows.
                        auto *values = static_cast<uint16_t *>(result.cudaData);
                        const int liveStart = rows - ffn->retainedRows;
                        // Anchor the previous window at the same physical ring slot as a full stripe.
                        const int first = std::max(cut, liveStart - (windowStart + liveStart) % window);
                        slice(previous, keys, first - window, window);
                        FastllmCudaMemset0(values, size_t(first) * hidden * sizeof(*values));
                        compute(first, rows - first);
                        const int n = (rows - cut) * hidden, part = n / world;
                        float *tmp = static_cast<float *>(staging[rank]);
                        uint16_t *live = values + size_t(cut) * hidden;
                        AssertInFastLLM(FastllmBF16ToFloat(live, tmp, n) &&
                            FastllmNcclReduceScatter(tmp, tmp + n, part, FLOAT32, device) &&
                            FastllmFloatToBF16(tmp + n, tmp, part) &&
                            FastllmNcclAllGather(tmp, live, part, BFLOAT16, device),
                            "DeepSeek boundary projection reduction failed.");
                        consume(0, cut);
                    } else {
                        if (ffn && ffn->firstProjection && ffn->firstProjection->dims == std::vector<int>{1, cut, hidden}) {
                            auto &part = *ffn->firstProjection->multiDeviceDatas.at(device);
                            AssertInFastLLM(FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(
                                result.cudaData, part.cudaData, part.GetBytes()), "Early attention projection copy failed.");
                        } else {
                            compute(0, cut);
                        }
                        FastllmNcclReduceBf16PrefillConsume(
                            static_cast<uint16_t *>(result.cudaData), cut * hidden, (rows - cut) * hidden, world,
                            device, static_cast<float *>(staging[rank]), [&] { compute(cut, rows - cut); },
                            ffn ? std::function<void()>([&] { consume(0, cut); }) : std::function<void()>{});
                    }
                    if (ffn) consume(cut, rows - cut);
                } catch (...) {
                    FastllmNcclAbort("Attention stripe dispatch failed");
                    throw;
                }
            });
            AssertInFastLLM(dispatched, "DeepSeek V4.1 prefill attention dispatch failed.");
            if (ffn) {
                ffn->ready = true;
                // If one rank rejected the fast path, redo experts on every rank through regular dispatch.
                if (!produced.empty())
                    ffn->producedRows = std::find(produced.begin(), produced.end(), 0) == produced.end() ? cut : -1;
            }
            V41SyncRootFromReplica(output, devices);
        } catch (...) {
            release();
            throw;
        }
        release();
        return true;
    }
}
