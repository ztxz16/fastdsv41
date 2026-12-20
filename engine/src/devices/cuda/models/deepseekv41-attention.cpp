#include "devices/cuda/deepseekv41-fusion.h"
#include "deepseekv41-indexer.cuh"
#include "../../../models/deepseekv41_execution.h"
#include "baseblock.h"
#include "devices/cpu/cpudevice.h"
#include "devices/cuda/cudadevice.h"
#include "utils.h"
#include "fastllm-cuda.cuh"
#include "devices/cuda/naive-n05-cuda.cuh"
#include "devices/cuda/fastllm-cuda-gguf-projections.h"
#include "devices/cuda/fastllm-cuda-linear-shared.h"
#include "devices/cuda/fastllm-fp8-auxiliary.h"
#include "devices/cuda/fastllm-cuda-linear-output.h"
#include "devices/multicuda/fastllm-multicuda.cuh"
#include <algorithm>
#include <climits>
#include <cmath>
#include <limits>

namespace fastllm {
    // Replicated projections keep separate weights/output precision while
    // the CUDA backend decides whether it can share their execution.
    bool TryCudaV41SharedInputProjections(const Data &input, const std::vector<Data *> &weights,
            const std::vector<Data *> &outputs, const std::vector<DataType> &types) {
        if (weights.size() < 2 || weights.size() != outputs.size() || outputs.size() != types.size() ||
            input.dims.empty() || input.dims.back() <= 0)
            return false;
        std::vector<int> devices;
        if (input.multiDeviceData) {
            if (!input.IsTensorParallelReplicated()) return false;
            for (const auto &entry : input.multiDeviceDatas) {
                if (!entry.second || !entry.second->cudaData) return false;
                devices.push_back(entry.first);
            }
            if (devices.empty()) return false;
        } else if (input.dataDevice != DataDevice::CUDA || !input.cudaData ||
            input.dataDeviceIds != std::vector<int>{FastllmCudaGetDevice()}) return false;
        for (size_t i = 0; i < weights.size(); ++i) {
            Data &w = *weights[i];
            if (w.dims.size() != 2 || w.dims[1] != input.dims.back()) return false;
            if (devices.empty()) {
                if (w.multiDeviceData) return false;
                w.ToDevice(DataDevice::CUDA, input.dataDeviceIds, true);
            } else {
                if (!w.multiDeviceData) PrepareMultiCudaReplicatedData(w, devices, true);
                if (!w.IsTensorParallelReplicated()) return false;
                for (int dev : devices) if (!w.multiDeviceDatas.count(dev) ||
                    !w.multiDeviceDatas.at(dev) || !w.multiDeviceDatas.at(dev)->cudaData) return false;
            }
            auto dims = input.dims; dims.back() = w.dims[0];
            V41AllocLike(*outputs[i], types[i], dims, input, devices);
        }
        if (devices.empty()) return FastllmCudaLinearShared(input, weights.data(), outputs.data(), weights.size());
        std::vector<int> ok(devices.size(), 0);
        const bool submitted = MultiCudaRunDeviceCallbacks(devices, [&](int rank, int dev) {
            std::vector<Data *> localWeights, localOutputs;
            for (size_t i = 0; i < weights.size(); ++i) {
                localWeights.push_back(weights[i]->multiDeviceDatas.at(dev));
                localOutputs.push_back(outputs[i]->multiDeviceDatas.at(dev));
            }
            ok[rank] = FastllmCudaLinearShared(*input.multiDeviceDatas.at(dev),
                localWeights.data(), localOutputs.data(), localWeights.size());
        });
        return submitted && std::all_of(ok.begin(), ok.end(), [](int value) { return value != 0; });
    }

    static bool V41PrepareQkvWeight(Data &merged, Data &qw, Data &kw,
                              const std::vector<int> &devices) {
        if (!merged.dims.empty()) {
            if (merged.dataType != DataType::FP8_E4M3 || merged.blockM != qw.blockM ||
                merged.blockK != qw.blockK ||
                merged.dims != std::vector<int>{qw.dims[0] + kw.dims[0], qw.dims[1]}) return false;
            if (devices.empty()) return !merged.multiDeviceData && merged.cudaData &&
                merged.dataDeviceIds == std::vector<int>{FastllmCudaGetDevice()};
            if (!merged.IsTensorParallelReplicated() || merged.multiDeviceDatas.size() != devices.size())
                return false;
            for (int device : devices) {
                auto local = merged.multiDeviceDatas.find(device);
                if (local == merged.multiDeviceDatas.end() || !local->second || !local->second->cudaData)
                    return false;
            }
            return true;
        }
        if (devices.empty()) return FastllmCudaConcatFp8Rows(qw, kw, merged);
        std::vector<std::unique_ptr<Data>> locals;
        for (size_t i = 0; i < devices.size(); ++i) locals.emplace_back(new Data());
        std::vector<int> ok(devices.size(), 0);
        const bool submitted = MultiCudaRunDeviceCallbacks(devices, [&](int rank, int device) {
            ok[rank] = FastllmCudaConcatFp8Rows(*qw.multiDeviceDatas.at(device),
                *kw.multiDeviceDatas.at(device), *locals[rank]);
        });
        if (!submitted || !std::all_of(ok.begin(), ok.end(), [](int x) { return x != 0; })) {
            for (int device : devices) FastllmCudaSyncDevice(device);
            return false;
        }
        merged.dataType = DataType::FP8_E4M3;
        merged.UpdateUnitSize();
        merged.Resize({qw.dims[0] + kw.dims[0], qw.dims[1]});
        merged.blockM = qw.blockM; merged.blockK = qw.blockK;
        merged.dataDevice = DataDevice::CUDA; merged.dataDeviceIds = devices;
        merged.multiDeviceData = true; merged.tpLayout = TP_LAYOUT_REPLICATED;
        merged.tpAxis = -1; merged.tpGlobalDims = merged.dims;
        for (size_t i = 0; i < devices.size(); ++i) merged.multiDeviceDatas[devices[i]] = locals[i].release();
        return true;
    }

    bool TryCudaV41CompressorProjection(const Data &input, Data &firstWeight, Data *secondWeight,
            V41CompressorWeights &cache, Data &first, Data &second, Data &scratch) {
        if (input.dataType != DataType::BFLOAT16 || input.dims.empty() || input.dims.back() <= 0 ||
            firstWeight.dims.size() != 2 || firstWeight.dims[1] != input.dims.back() ||
            firstWeight.dataType != DataType::FLOAT32 ||
            (secondWeight && (secondWeight->dims.size() != 2 ||
                secondWeight->dims[1] != input.dims.back() || secondWeight->dataType != DataType::FLOAT32)))
            return false;
        std::vector<int> devices;
        if (input.multiDeviceData) {
            if (!input.IsTensorParallelReplicated()) return false;
            for (const auto &entry : input.multiDeviceDatas) {
                if (!entry.second || !entry.second->cudaData) return false;
                devices.push_back(entry.first);
            }
            if (devices.empty()) return false;
            for (Data *w : {&firstWeight, secondWeight}) {
                if (!w) continue;
                if (!w->multiDeviceData) PrepareMultiCudaReplicatedData(*w, devices, true);
                if (!w->IsTensorParallelReplicated()) return false;
                for (int device : devices) {
                    auto it = w->multiDeviceDatas.find(device);
                    if (it == w->multiDeviceDatas.end() || !it->second || !it->second->cudaData) return false;
                }
            }
        } else {
            if (input.dataDevice != DataDevice::CUDA || !input.cudaData ||
                input.dataDeviceIds != std::vector<int>{FastllmCudaGetDevice()}) return false;
            for (Data *w : {&firstWeight, secondWeight}) {
                if (!w) continue;
                if (w->multiDeviceData) return false;
                w->ToDevice(DataDevice::CUDA, input.dataDeviceIds, true);
            }
        }
        const auto ranks = devices.empty() ? input.dataDeviceIds : devices;
        auto local = [&](Data &data, int device) -> Data & {
            return devices.empty() ? data : *data.multiDeviceDatas.at(device);
        };
        std::vector<const void *> sources;
        for (int device : ranks) {
            sources.push_back(local(firstWeight, device).cudaData);
            if (secondWeight) sources.push_back(local(*secondWeight, device).cudaData);
        }
        const auto secondDims = secondWeight ? secondWeight->dims : std::vector<int>{};
        if (cache.initialized) {
            // A captured graph can still reference these immutable weights.
            // Never replace its allocation when the source/layout changes.
            if (cache.devices != ranks || cache.sources != sources ||
                cache.firstDims != firstWeight.dims || cache.secondDims != secondDims) return false;
        } else {
            if (FastllmCudaGraphIsCapturingFast()) return false;
            cache.devices = ranks; cache.sources = sources;
            cache.firstDims = firstWeight.dims; cache.secondDims = secondDims;
            for (int device : ranks) cache.packed[device] = std::make_unique<Data>();
            std::vector<int> exact(ranks.size());
            auto pack = [&](int rank, int device) {
                exact[rank] = FastllmCudaTryPackBFloat16Weights(local(firstWeight, device),
                    secondWeight ? &local(*secondWeight, device) : nullptr, *cache.packed.at(device));
            };
            if (devices.empty()) pack(0, ranks[0]);
            else if (!MultiCudaRunDeviceCallbacks(devices, pack)) return false;
            cache.exact = std::all_of(exact.begin(), exact.end(), [](int value) { return value != 0; });
            cache.initialized = true;
            if (!cache.exact) cache.packed.clear();
        }
        if (!cache.exact) return false;
        auto dims = input.dims; dims.back() = firstWeight.dims[0];
        V41AllocLike(first, DataType::FLOAT32, dims, input, devices);
        if (secondWeight) {
            dims.back() = secondWeight->dims[0];
            V41AllocLike(second, DataType::FLOAT32, dims, input, devices);
            dims.back() += firstWeight.dims[0];
            V41AllocLike(scratch, DataType::FLOAT32, dims, input, devices);
        }
        auto run = [&](int, int device) {
            const Data &x = devices.empty() ? input : *input.multiDeviceDatas.at(device);
            const bool ok = secondWeight ? FastllmCudaBFloat16LinearPairFloat32(x,
                *cache.packed.at(device), firstWeight.dims[0], local(first, device),
                local(second, device), local(scratch, device)) :
                FastllmCudaBFloat16LinearFloat32(x, *cache.packed.at(device), local(first, device));
            AssertInFastLLM(ok, "DeepSeekV41 compressor projection failed");
        };
        if (devices.empty()) run(0, ranks[0]);
        else AssertInFastLLM(MultiCudaRunDeviceCallbacks(devices, run),
                            "DeepSeekV41 compressor dispatch failed");
        return true;
    }

    // W8A16 Marlin consumes BF16 activations directly. Only skip fake FP8
    // when every local weight supports the lossless block-32 representation.
    // Eligibility is independent of warmup; unsupported devices/layouts
    // and the reference-math path keep the existing quantized fallback.
    bool CudaV41UsesWeightOnlyInput(Data &weight, int rows) {
        if (rows < 2 || rows > 8 || V41EnvFlag("FASTLLM_DSV41_REFERENCE_MATH")) return false;
        auto eligible = [rows](Data &w) {
            return w.dims.size() == 2 &&
                FastllmCudaCanUseMarlinBFloat16FP8(w, rows, w.dims[1], w.dims[0]);
        };
        if (!weight.multiDeviceData) return eligible(weight);
        std::vector<int> devices;
        for (const auto &entry : weight.multiDeviceDatas) {
            if (!entry.second) return false;
            devices.push_back(entry.first);
        }
        if (devices.empty()) return false;
        std::vector<int> ready(devices.size(), 0);
        const bool submitted = MultiCudaRunDeviceCallbacks(devices, [&](int rank, int device) {
            ready[rank] = eligible(*weight.multiDeviceDatas.at(device));
        });
        return submitted && std::all_of(ready.begin(), ready.end(), [](int v) { return v != 0; });
    }

    bool CudaV41UsesWeightOnlyInput(const Data &input, Data &weight, int logicalRows) {
        if (input.dataType != DataType::BFLOAT16 || input.dims.empty() || input.dims.back() <= 0)
            return false;
        const bool cudaResident = input.multiDeviceData ?
            !input.multiDeviceDatas.empty() && std::all_of(input.multiDeviceDatas.begin(), input.multiDeviceDatas.end(),
                [](const auto &entry) {
                    const Data *local = entry.second;
                    return local && local->dataType == DataType::BFLOAT16 &&
                        local->dataDevice == DataDevice::CUDA && local->cudaData;
                }) : input.dataDevice == DataDevice::CUDA;
        return cudaResident && CudaV41UsesWeightOnlyInput(weight,
            logicalRows > 0 ? logicalRows : input.Count(0) / input.dims.back());
    }

    // Decode retains its activation boundaries; packed verification can
    // use W8A16 operands. Graph slots own the shared packed weight cache.
    bool TryCudaV41QkvPrepare(const Data &input, Data &qw, Data &kw, Data &qnw, Data &knw, float eps,
                       Data &inputQuant, Data &qr, Data &qNorm, Data &qQuant, Data &kv,
                       bool inputQuantized, Data *joinedWeight, bool separateBatch,
                       bool weightOnlyInput, bool weightOnlyQuery, Data *mxWorkspace) {
        if (input.dataType != DataType::BFLOAT16 || input.dims.empty() || input.dims.back() <= 0 ||
            input.dims.back() % 32 || !std::isfinite(eps) || eps < 0) return false;
        const uint64_t rows = input.Count(0) / input.dims.back();
        if (rows < 1 || rows > uint64_t(std::numeric_limits<int>::max()) ||
            (rows > 1 && !joinedWeight && !separateBatch)) return false;
        const bool gguf = qw.dataType == DATA_GGUF_FORMAT && kw.dataType == DATA_GGUF_FORMAT;
        bool packed = !gguf && (rows > 1 || mxWorkspace) && joinedWeight != nullptr;
        if (gguf && input.dims.back() % 256) return false;
        for (const Data *w : {&qw, &kw}) {
            if (w->IsRepacked || w->dims.size() != 2 ||
                w->dims[1] != input.dims.back() || w->dims[0] < 512 || w->dims[0] >= 4096 ||
                w->dims[0] % 32) return false;
            if (!gguf && (w->dataType != DataType::FP8_E4M3 ||
                w->blockM < 4 || (w->blockM & (w->blockM - 1)) ||
                w->blockK <= 1 || (w->blockK & (w->blockK - 1)))) return false;
        }
        if (qnw.dataType != DataType::FLOAT32 || knw.dataType != DataType::FLOAT32 ||
            qnw.Count(0) != (uint64_t)qw.dims[0] || knw.Count(0) != (uint64_t)kw.dims[0]) return false;
        std::vector<int> devices;
        if (input.multiDeviceData) {
            if (!input.IsTensorParallelReplicated()) return false;
            for (const auto &replica : input.multiDeviceDatas) devices.push_back(replica.first);
            if (devices.empty()) return false;
            for (Data *w : {&qw, &kw, &qnw, &knw}) {
                if (!w->multiDeviceData) PrepareMultiCudaReplicatedData(*w, devices, true);
                if (!w->IsTensorParallelReplicated()) return false;
                for (int device : devices) {
                    const auto it = w->multiDeviceDatas.find(device);
                    if (it == w->multiDeviceDatas.end() || !it->second || !it->second->cudaData ||
                        !input.multiDeviceDatas.at(device) || !input.multiDeviceDatas.at(device)->cudaData)
                        return false;
                }
            }
        } else {
            if (input.dataDevice != DataDevice::CUDA || !input.cudaData ||
                input.dataDeviceIds != std::vector<int>{FastllmCudaGetDevice()}) return false;
            for (Data *w : {&qw, &kw, &qnw, &knw}) {
                if (w->multiDeviceData) return false;
                if (w->dataDevice == DataDevice::CUDA && w->cudaData && w->dataDeviceIds != input.dataDeviceIds)
                    return false;
                w->ToDevice(DataDevice::CUDA, input.dataDeviceIds, true);
            }
        }
        if (packed && (qw.blockM != kw.blockM || qw.blockK != kw.blockK ||
            qw.dims[0] % qw.blockK || !V41PrepareQkvWeight(*joinedWeight, qw, kw, devices))) {
            if (rows > 1) return false;
            packed = false;
        }
        auto qdims = input.dims, kdims = input.dims;
        qdims.back() = qw.dims[0];
        kdims.back() = kw.dims[0];
        V41AllocLike(inputQuant, DataType::BFLOAT16, input.dims, input, devices);
        auto projectedDims = qdims;
        if (packed) projectedDims.back() += kw.dims[0];
        V41AllocLike(qr, DataType::BFLOAT16, projectedDims, input, devices);
        for (Data *out : {&qNorm, &qQuant}) V41AllocLike(*out, DataType::BFLOAT16, qdims, input, devices);
        V41AllocLike(kv, DataType::BFLOAT16, kdims, input, devices);
        auto run = [&](const Data &x, Data &wq, Data &wk, Data &nq, Data &nk,
                       Data &xq, Data &qraw, Data &qout, Data &qq, Data &kout, Data *joined) {
            if (gguf) {
                Data *weights[] = {&wq, &wk}, *outputs[] = {&qraw, &kout};
                return (inputQuantized || FastllmCudaDeepSeekV41QuantizeActivation(x, xq)) &&
                    FastllmCudaLinearShared(xq, weights, outputs, 2) &&
                    FastllmCudaV41QKVNormQuant(qraw, kout, nq, nk, eps, qout, qq, kout);
            }
            if (packed) {
#ifdef FASTLLM_ENABLE_CUTLASS_MXFP8_SM120
                const bool small = rows >= 2 && rows <= 8 && inputQuantized && (!devices.empty() || separateBatch);
                const bool batched = rows > 8 && rows <= 64;
                if ((small || batched) && !weightOnlyInput && x.dims.back() == 5120 &&
                    joined->dims[0] == 1792 && FastllmCudaV41FusedProjectionEnabled()) {
                    // Small multi-rank projections consume the replicated input directly.
                    const Data &source = inputQuantized && (batched || devices.empty()) ? xq : x;
                    if (small && !weightOnlyQuery && FastllmCudaV41ProjectNorm(
                            source, *joined, qraw, nq, nk, eps, qout, kout, qq)) return true;
                    if (FastllmCudaTryMxfp8QuantizedLinear(source, *joined, qraw))
                        return FastllmCudaV41QKVNormPacked(qraw, nq, nk, eps, qout, kout,
                            weightOnlyQuery ? nullptr : &qq);
                }
#endif
#ifdef FASTLLM_ENABLE_MXFP8_LINEAR_SM103
                if (mxWorkspace && devices.empty() && !weightOnlyInput &&
                    FastllmCudaTryBlock32Mxfp8Sm103(x, *joined, qraw, *mxWorkspace))
                    return FastllmCudaV41QKVNormPacked(qraw, nq, nk, eps, qout, kout,
                        weightOnlyQuery ? nullptr : &qq);
#endif
                Data bias;
                return (weightOnlyInput || inputQuantized || FastllmCudaDeepSeekV41QuantizeActivation(x, xq)) &&
                    FastllmCudaBFloat16MatMulFP8E4M3(weightOnlyInput ? x : xq, *joined, bias, qraw,
                        rows, input.dims.back(), qw.dims[0] + kw.dims[0]) &&
                    FastllmCudaV41QKVNormPacked(qraw, nq, nk, eps, qout, kout,
                        weightOnlyQuery ? nullptr : &qq);
            }
            return (inputQuantized || FastllmCudaDeepSeekV41QuantizeActivation(x, xq)) &&
                (rows == 1 ? FastllmCudaBFloat16FP8LinearPair(xq, wq, wk, qraw, kout) :
                    (FastllmCudaBFloat16MatMulFP8E4M3(xq, wq, Data(), qraw,
                        rows, input.dims.back(), qw.dims[0]) &&
                     FastllmCudaBFloat16MatMulFP8E4M3(xq, wk, Data(), kout,
                        rows, input.dims.back(), kw.dims[0]))) &&
                FastllmCudaV41QKVNormQuant(qraw, kout, nq, nk, eps, qout, qq, kout);
        };
        if (devices.empty()) return run(input, qw, kw, qnw, knw, inputQuant, qr, qNorm, qQuant, kv, joinedWeight);
        std::vector<int> ok(devices.size(), 0);
        const bool submitted = MultiCudaRunDeviceCallbacks(devices, [&](int rank, int device) {
            ok[rank] = run(*input.multiDeviceDatas.at(device), *qw.multiDeviceDatas.at(device),
                *kw.multiDeviceDatas.at(device), *qnw.multiDeviceDatas.at(device), *knw.multiDeviceDatas.at(device),
                *inputQuant.multiDeviceDatas.at(device), *qr.multiDeviceDatas.at(device),
                *qNorm.multiDeviceDatas.at(device), *qQuant.multiDeviceDatas.at(device), *kv.multiDeviceDatas.at(device),
                packed ? joinedWeight->multiDeviceDatas.at(device) : nullptr);
        });
        return submitted && std::all_of(ok.begin(), ok.end(), [](int value) { return value != 0; });
    }

    bool TryCudaV41IndexWeights(const Data &input, Data &weight, float scale, Data &output, Data &scratch) {
        if (input.dataType != BFLOAT16 || weight.dataType != BFLOAT16 || input.dims.empty() ||
            &input == &output || &weight == &output || weight.dims.size() != 2 || weight.isFake || weight.isDiskWeight || weight.IsRepacked ||
            weight.dims[1] != input.dims.back() || weight.dims[1] <= 256 || weight.dims[1] % 8 ||
            weight.dims[0] <= 0 || weight.dims[0] > 64 || FastllmCudaRuntimeArch() != 120) return false;
        const int hidden = weight.dims[1], heads = weight.dims[0];
        const auto rows = input.Count(0) / hidden;
        if (rows < 1 || rows > 16 || (rows > 8 && (hidden % 256 || heads % 8))) return false;
        auto dense = [](const Data &d, const std::vector<int> &dims, int device) {
            if (!d.cudaData || (reinterpret_cast<uintptr_t>(d.cudaData) & 15) || d.dataType != BFLOAT16 ||
                d.dataDevice != CUDA || d.dataDeviceIds != std::vector<int>{device} || d.dims != dims ||
                d.strides.size() != dims.size()) return false;
            uint64_t stride = 1;
            for (int i = int(dims.size()) - 1; i >= 0; --i) {
                if (dims[i] <= 0 || (dims[i] > 1 && d.strides[i] != stride)) return false;
                stride *= dims[i];
            }
            return true;
        };
        const int previous = FastllmCudaGetDevice();
        std::vector<int> devices;
        if (input.multiDeviceData) {
            if (!input.IsTensorParallelReplicated() || input.multiDeviceDatas.empty()) return false;
            for (const auto &entry : input.multiDeviceDatas) devices.push_back(entry.first);
            if (!weight.multiDeviceData) {
                if (FastllmCudaGraphIsCapturingFast()) return false;
                PrepareMultiCudaReplicatedData(weight, devices, true);
            }
            if (!weight.IsTensorParallelReplicated()) return false;
        } else {
            if (weight.multiDeviceData || !dense(input, input.dims, previous)) return false;
            if (weight.dataDevice != CUDA) {
                if (FastllmCudaGraphIsCapturingFast()) return false;
                weight.ToDevice(CUDA, {previous}, true);
            }
            if (!dense(weight, weight.dims, previous)) return false;
        }
        for (int dev : devices) {
            FastllmCudaSetDevice(dev);
            auto w = weight.multiDeviceDatas.find(dev);
            const Data *x = input.multiDeviceDatas.at(dev);
            if (FastllmCudaRuntimeArch() != 120 || w == weight.multiDeviceDatas.end() || !w->second ||
                !dense(*w->second, weight.dims, dev) || !x || !dense(*x, input.dims, dev)) {
                FastllmCudaSetDevice(previous);
                return false;
            }
        }
        FastllmCudaSetDevice(previous);
        auto dims = input.dims; dims.back() = heads;
        V41AllocLike(output, FLOAT32, dims, input, devices);
        if (rows > 8) V41AllocLike(scratch, BFLOAT16, dims, input, devices);
        auto run = [&](int, int dev) {
            auto &x = devices.empty() ? input : *input.multiDeviceDatas.at(dev);
            auto &w = devices.empty() ? weight : *weight.multiDeviceDatas.at(dev);
            auto &y = devices.empty() ? output : *output.multiDeviceDatas.at(dev);
            if (rows > 8) {
                auto &tmp = devices.empty() ? scratch : *scratch.multiDeviceDatas.at(dev);
                AssertInFastLLM(FastllmCudaV41BatchIndexWeights(x.cudaData, w.cudaData, tmp.cudaData, y.cudaData,
                    rows, hidden, heads, scale), "DeepSeek batch index weight projection failed.");
                return;
            }
            AssertInFastLLM(FastllmCudaV41ScaledIndexWeights(x.cudaData, w.cudaData, y.cudaData,
                rows, hidden, heads, scale), "DeepSeek index weight projection failed.");
        };
        if (devices.empty()) run(0, previous);
        else AssertInFastLLM(MultiCudaRunDeviceCallbacks(devices, run), "DeepSeek index weight dispatch failed.");
        return true;
    }

    // Partition independent output channels, keeping full K on each owner.
    // Weight replicas preserve the fallback for unsupported layouts.
    // Gather completed BF16 outputs rather than summing partial products.
    bool TryCudaV41ReplicatedRowLinear(Data &input, Data &weight, Data &output, bool gather,
                                Data *gatherScratch) {
        if (!input.multiDeviceData || !input.IsTensorParallelReplicated() ||
            input.dataType != DataType::BFLOAT16 || weight.dataType != DataType::FP8_E4M3 ||
            weight.dims.size() != 2 || input.dims.empty() ||
            weight.dims[1] <= 0 || input.dims.back() != weight.dims[1] ||
            input.Count(0) == 0 || weight.dims[0] <= 0 ||
            input.Count(0) / weight.dims[1] > INT_MAX / weight.dims[0] || weight.IsRepacked ||
            weight.blockK <= 0 || weight.blockM <= 0 ||
            weight.dims[1] % weight.blockM != 0) return false;
        std::vector<int> devices;
        for (const auto &local : input.multiDeviceDatas) devices.push_back(local.first);
        if (devices.size() < 2 || weight.dims[0] % (devices.size() * weight.blockK) != 0 ||
            V41EnvFlag("FASTLLM_DISABLE_NCCL") || !FastllmInitNccl(devices)) return false;
        if (!weight.multiDeviceData) PrepareMultiCudaReplicatedData(weight, devices, true);
        if (!weight.IsTensorParallelReplicated()) return false;
        for (int device : devices) {
            auto w = weight.multiDeviceDatas.find(device);
            if (w == weight.multiDeviceDatas.end() || !w->second || !w->second->cudaData ||
                !input.multiDeviceDatas.at(device) || !input.multiDeviceDatas.at(device)->cudaData)
                return false;
        }
        auto dims = input.dims;
        dims.back() = weight.dims[0];
        const int rows = input.Count(0) / weight.dims[1];
        Data localScratch;
        Data &packed = rows > 1 && gather ? (gatherScratch ? *gatherScratch : localScratch) : output;
        if (&packed == &localScratch && FastllmCudaGraphIsCapturingFast()) return false;
        V41AllocLike(packed, DataType::BFLOAT16, dims, input, devices);
        if (&packed != &output) V41AllocLike(output, DataType::BFLOAT16, dims, input, devices);
        const int width = weight.dims[0] / devices.size();
        const bool largeGather = gather && devices.size() == 8 &&
            size_t(rows) * weight.dims[0] * sizeof(uint16_t) >= 512 * 1024;
        enum GatherPath { Failed, Custom, Nccl };
        std::vector<GatherPath> paths(devices.size(), Failed);
        bool dispatched = MultiCudaRunDeviceCallbacks(devices, [&](int rank, int device) {
            if (FastllmCudaBFloat16FP8ReplicatedRowSlice(
                *input.multiDeviceDatas.at(device), *weight.multiDeviceDatas.at(device),
                *packed.multiDeviceDatas.at(device), rank * width, width))
                paths[rank] = largeGather && FastllmCudaRuntimeArch() == 120 ? Nccl : Custom;
        });
        if (!dispatched || std::find(paths.begin(), paths.end(), Failed) != paths.end())
            return false;
        if (!gather) return true;
        // All ranks choose the same collective. NCCL pipelines larger BF16 shards on eight SM120 peers.
        const bool useNccl = std::find(paths.begin(), paths.end(), Custom) == paths.end();
        dispatched = MultiCudaRunDeviceCallbacks(devices, [&](int rank, int device) {
            auto *dest = (uint16_t *)packed.multiDeviceDatas.at(device)->cudaData;
            const int count = rows * weight.dims[0];
            bool unpacked = false;
            void *rowMajor = rows > 1 ? output.multiDeviceDatas.at(device)->cudaData : nullptr;
#ifndef USE_ROCM
            // The packed projection can rotate every prefill. Pass its peer tuple by value.
            TransientAllReduceInputs transient(true);
#endif
            bool ok = !useNccl && FastllmCudaCustomAllGatherRowsTo(
                dest, count, weight.dims[0], DataType::BFLOAT16, device, rowMajor, unpacked);
            // Keep rounded projection values unchanged. Unsupported peer
            // topologies, policies and registrations retain NCCL; do not
            // retry a failed CUDA launch with a second collective.
            if (!ok && !FastllmCudaGetThreadError()) {
                ok = FastllmNcclAllGather(dest + (size_t)rank * rows * width, dest,
                    rows * width, DataType::BFLOAT16, device);
            }
            AssertInFastLLM(ok, "DeepSeekV41 replicated projection all-gather failed");
            if (rows > 1 && !unpacked) {
                Data view(DataType::BFLOAT16, {1, (int)devices.size(), rows, width},
                          DataDevice::CUDA, dest);
                AssertInFastLLM(FastllmCudaPermuteTo(view, *output.multiDeviceDatas.at(device),
                    {0, 2, 1, 3}), "DeepSeekV41 projection unpack failed");
            }
        });
        AssertInFastLLM(dispatched, "DeepSeekV41 replicated projection dispatch failed");
        return true;
    }

    bool V41PrepareDecodeTransforms(const std::vector<V41DecodeTransform> &items,
                             const V41RopeParams &rope, int windowSize,
                             const std::vector<int> &devices,
                             std::function<void(int, int)> &task) {
        if (devices.empty() || items.empty()) return false;
        for (const auto &item : items) {
            if (!item.input || !item.input->multiDeviceData) return false;
            for (int device : devices) {
                auto it = item.input->multiDeviceDatas.find(device);
                if (it == item.input->multiDeviceDatas.end() || !it->second) return false;
                const Data &x = *it->second;
                if (!x.cudaData || x.dataDevice != DataDevice::CUDA ||
                    (x.dims.size() != 3 && x.dims.size() != 4) || x.dims[1] != 1 ||
                    x.dims.back() > 1024 || x.dims.back() % 32 ||
                    rope.ropeDim <= 0 || rope.ropeDim > 128 || rope.ropeDim > x.dims.back() ||
                    (rope.ropeDim & 1) ||
                    (x.dataType != DataType::BFLOAT16 && x.dataType != DataType::FLOAT16 &&
                     x.dataType != DataType::FLOAT32)) return false;
                if (item.window) {
                    auto ring = item.window->multiDeviceDatas.find(device);
                    if (x.dims.size() != 3 || ring == item.window->multiDeviceDatas.end() ||
                        !ring->second ||
                        !ring->second->cudaData || ring->second->dims.size() != 3 ||
                        ring->second->dims[0] != x.dims[0] ||
                        ring->second->dims[1] != windowSize)
                        return false;
                    const auto &w = *ring->second;
                    if (w.dataType == DataType::INT8) {
                        if (x.dataType != DataType::BFLOAT16 || x.dims[2] != 512 || w.dims[2] != 528)
                            return false;
                    } else if (w.dataType != x.dataType || w.dims[2] != x.dims[2]) return false;
                }
            }
        }
        static const bool disableFakeQuant = V41EnvFlag("FASTLLM_DSV41_DISABLE_FAKE_QUANT");
        task = [&items, rope, windowSize](int, int device) {
            std::vector<FastllmCudaV41DecodeTransform> local;
            local.reserve(items.size());
            for (const auto &item : items) {
                local.push_back({item.input->multiDeviceDatas.at(device),
                    item.window ? item.window->multiDeviceDatas.at(device) : nullptr,
                    item.startPos, disableFakeQuant ? 0 : item.quantMode, item.inverse});
            }
            if (FastllmCudaV41DecodeTransformsBatch(local, rope.ropeDim, rope.base,
                    rope.originalSeqLen, rope.factor, rope.betaFast, rope.betaSlow, windowSize)) return;

            for (const auto &item : items) {
                Data &x = *item.input->multiDeviceDatas.at(device);
                bool ok;
                if (item.window) {
                    Data &ring = *item.window->multiDeviceDatas.at(device);
                    Data packed;
                    ok = ring.dataType != DataType::INT8 ||
                        FastllmCudaDeepSeekV41QuantizeKV(x, packed, 1, 32);
                    ok = ok && FastllmCudaDeepSeekV41WindowStore(
                        ring.dataType == DataType::INT8 ? packed : x, ring, item.startPos, windowSize);
                } else {
                    ok = FastllmCudaDeepSeekV41RotaryQuant(x, rope.ropeDim, rope.base, item.startPos, 1,
                        item.inverse, rope.originalSeqLen, rope.factor, rope.betaFast, rope.betaSlow,
                        disableFakeQuant ? 0 : item.quantMode, x.dims.back(), 32);
                }
                AssertInFastLLM(ok, "DeepSeekV41 batched decode transform failed.");
            }
        };
        return true;
    }

    bool TryCudaV41DecodeTransforms(const std::vector<V41DecodeTransform> &items,
                             const V41RopeParams &rope, int windowSize,
                             const std::vector<int> &devices, bool workerOrdered) {
        std::function<void(int, int)> task;
        if (!V41PrepareDecodeTransforms(items, rope, windowSize, devices, task)) return false;
        if (workerOrdered && MultiCudaRunDeviceCallbacksEnqueueOnly(devices, task)) return true;
        return MultiCudaRunDeviceCallbacks(devices, task);
    }

    bool V41PrepareDecodeIndexer(const std::vector<V41DecodeIndexTask> &items,
                               const V41RopeParams &rope, int ratio, int topK,
                               int blockSize, int candidateTopK,
                               const std::vector<int> &devices,
                               std::function<void(int, int)> &task) {
        if (items.empty() || devices.empty()) return false;
        // Validate before mutating queries. Unsupported layouts retain the
        // existing executor path, including its architecture fallbacks.
        for (const auto &r : items) {
            for (Data *data : {r.query, r.weights, r.keys}) {
                if (!data || !data->multiDeviceData || !data->IsTensorParallelReplicated()) return false;
                for (int device : devices) {
                    auto it = data->multiDeviceDatas.find(device);
                    if (it == data->multiDeviceDatas.end() || !it->second || !it->second->cudaData) return false;
                }
            }
            if (r.query->dataType != DataType::BFLOAT16 || r.weights->dataType != DataType::FLOAT32 ||
                (r.keys->dataType != DataType::BFLOAT16 && r.keys->dataType != DataType::INT8) ||
                r.query->dims.size() != 4 ||
                r.query->dims[0] != 1 || r.query->dims[1] != 1 || r.query->dims[3] != 128 ||
                r.keys->dims.size() != 3 || r.keys->dims[0] != 1 ||
                rope.ropeDim <= 0 || rope.ropeDim > 128 || (rope.ropeDim & 1)) return false;
            if (r.keys->dataType == DataType::INT8 ?
                (r.keys->dims[2] != 68 && r.keys->dims[2] != 132) : r.keys->dims[2] != 128) return false;
            if (r.useCandidates) {
                for (int device : devices) {
                    auto it = r.candidates->multiDeviceDatas.find(device);
                    if (it == r.candidates->multiDeviceDatas.end() || !it->second || !it->second->cudaData)
                        return false;
                }
            }
        }
        for (const auto &r : items) {
            V41AllocLike(*r.topk, DataType::INT32, {1, 1, std::min(topK, r.keys->dims[1])},
                         *r.query, devices);
            if (r.writeCandidates) {
                V41AllocLike(*r.candidates, DataType::INT8,
                    {1, 1, (r.keys->dims[1] + blockSize - 1) / blockSize}, *r.query, devices);
            }
        }
        static const bool disableFakeQuant = V41EnvFlag("FASTLLM_DSV41_DISABLE_FAKE_QUANT");
        task = [&items, rope, ratio, topK, blockSize, candidateTopK](int, int device) {
            std::vector<FastllmCudaV41DecodeIndexTask> local;
            local.reserve(items.size());
            for (const auto &r : items) local.push_back({r.query->multiDeviceDatas.at(device),
                r.weights->multiDeviceDatas.at(device), r.keys->multiDeviceDatas.at(device),
                (r.writeCandidates || r.useCandidates) ? r.candidates->multiDeviceDatas.at(device) : nullptr,
                r.topk->multiDeviceDatas.at(device), r.startPos, r.writeCandidates, r.useCandidates});
            if (FastllmCudaV41DecodeIndexerBatch(local, ratio, topK, blockSize, candidateTopK,
                    rope.ropeDim, rope.base, rope.originalSeqLen, rope.factor, rope.betaFast, rope.betaSlow,
                    !disableFakeQuant)) return;
            for (const auto &r : items) {
                Data &q = *r.query->multiDeviceDatas.at(device);
                Data &w = *r.weights->multiDeviceDatas.at(device);
                Data &k = *r.keys->multiDeviceDatas.at(device);
                Data &out = *r.topk->multiDeviceDatas.at(device);
                Data score;
                bool ok = FastllmCudaDeepSeekV41RotaryQuant(q, rope.ropeDim, rope.base, r.startPos, 1, false,
                    rope.originalSeqLen, rope.factor, rope.betaFast, rope.betaSlow,
                    disableFakeQuant ? 0 : 2, 128, 32);
                ok = ok && FastllmCudaDeepSeekV41IndexerScore(q, w, k, ratio, r.startPos, score);
                Data *candidate = nullptr;
                if (r.writeCandidates || r.useCandidates) candidate = r.candidates->multiDeviceDatas.at(device);
                if (r.writeCandidates)
                    ok = ok && FastllmCudaDeepSeekV41CandidateBlocks(score, blockSize, candidateTopK,
                                                                   ratio, r.startPos, *candidate);
                // The source layer publishes candidates for subsequent
                // layers, but does not apply its own new mask to top-k.
                ok = ok && FastllmCudaDeepSeekV41IndexerTopK(score, r.useCandidates ? candidate : nullptr,
                    topK, ratio, r.startPos, std::max(1, blockSize), out);
                AssertInFastLLM(ok, "DeepSeekV41 batched indexer failed.");
                if (score.cudaData && FastllmCudaFreeAfterCurrentThreadStream(score.cudaData))
                    score.cudaData = nullptr;
            }
        };
        return true;
    }

    bool TryCudaV41DecodeIndexerBatch(const std::vector<V41DecodeIndexTask> &items,
                               const V41RopeParams &rope, int ratio, int topK,
                               int blockSize, int candidateTopK,
                               const std::vector<int> &devices) {
        std::function<void(int, int)> task;
        return V41PrepareDecodeIndexer(items, rope, ratio, topK, blockSize,
                                      candidateTopK, devices, task) &&
               MultiCudaRunDeviceCallbacks(devices, task);
    }

    // Split independent prefill query rows across the TP group. Each rank
    // keeps the original score/top-k kernels and causal positions; only the
    // compact selected indices and candidate masks are exchanged.
    bool TryCudaV41PrefillIndexerTp(const Data &q, const Data &weights, const Data &keys,
                             Data &candidates, Data &topk, bool writeCandidates,
                             bool useCandidates, int ratio, int startPos, int topK,
                             int blockSize, int candidateTopK,
                             const std::vector<int> &devices, bool packedIndexOnly) {
        // A packed index paired with a quantized KV cache uses the same FP4
        // query scorer as the unsplit dispatcher. Partition query rows, not
        // keys: every row retains its full key range and causal position.
        const bool fp4Query = !packedIndexOnly && keys.dataType == INT8 && FastllmCudaRuntimeArch() == 120 &&
            V41QuantizedMathEnabled() &&
            !V41EnvFlag("FASTLLM_DSV41_LEGACY_INDEXER") && !V41EnvFlag("FASTLLM_DISABLE_NCCL");
        if (devices.size() < 2 || q.dims.size() != 4 || q.dims[0] != 1 ||
            q.dims[1] < 1024 || q.dataType != DataType::BFLOAT16 ||
            weights.dataType != DataType::FLOAT32 || weights.dims.size() != 3 ||
            weights.dims[0] != 1 || weights.dims[1] != q.dims[1] ||
            weights.dims[2] != q.dims[2] ||
            keys.dims.size() != 3 || keys.dims[0] != 1 || keys.dims[1] <= 0 ||
            !((keys.dataType == BFLOAT16 && keys.dims[2] == q.dims[3]) ||
              ((packedIndexOnly || (fp4Query && q.dims[2] == 32)) &&
               keys.dataType == INT8 && keys.dims[2] == 68 && q.dims[3] == 128)) || topK <= 0 || ratio <= 0 ||
            (writeCandidates && useCandidates) || FastllmCudaGraphIsCapturingFast()) return false;
        const int tokens = q.dims[1], width = std::min(topK, keys.dims[1]);
        const int ranks = (int)devices.size(), perRank = (tokens + ranks - 1) / ranks;
        const int paddedTokens = perRank * ranks;
        const int maskWidth = blockSize > 0 ? (keys.dims[1] + blockSize - 1) / blockSize : 0;
        if ((writeCandidates || useCandidates) && (maskWidth <= 0 || candidateTopK <= 0)) return false;
        if ((int64_t)perRank * std::max(width, maskWidth) > std::numeric_limits<int>::max()) return false;
        if (useCandidates && (candidates.dataType != DataType::INT8 ||
            candidates.dims != std::vector<int>({1, tokens, maskWidth}))) return false;
        std::vector<const Data *> inputs = {&q, &weights, &keys};
        if (useCandidates) inputs.push_back(&candidates);
        for (const Data *data : inputs) {
            if (!data->multiDeviceData || !data->IsTensorParallelReplicated()) return false;
            for (int device : devices) {
                auto it = data->multiDeviceDatas.find(device);
                if (it == data->multiDeviceDatas.end() || !it->second ||
                    !it->second->cudaData || it->second->dims != data->dims ||
                    it->second->dataType != data->dataType) return false;
            }
        }
        if (!FastllmInitNccl(devices)) return false;
        V41AllocLike(topk, DataType::INT32, {1, paddedTokens, width}, q, devices);
        if (writeCandidates)
            V41AllocLike(candidates, DataType::INT8, {1, paddedTokens, maskWidth}, q, devices);
        auto rowsView = [](Data &view, const Data &source, int first, int count) {
            view.FakeFrom(source, (size_t)first * source.strides[1] * source.unitSize);
            auto dims = source.dims; dims[1] = count;
            view.expansionDims.clear(); view.Resize(dims);
            view.expansionDims = dims; view.expansionSize = view.Count(0);
            view.expansionBytes = view.GetBytes();
        };
        std::vector<Data> scores(devices.size());
        const int chunkTokens = V41IndexScoreChunk(perRank, keys.dims[1]);
        const auto score = fp4Query ? FastllmCudaDeepSeekV41IndexerScoreFp4Query
                                    : FastllmCudaDeepSeekV41IndexerScore;
        // A communicator may be reused with a different device list order.
        for (int device : devices) {
            const int owner = FastllmNcclDeviceRank(device);
            if (owner < 0 || owner >= ranks) return false;
        }
        bool dispatched = MultiCudaRunDeviceCallbacks(devices, [&](int rank, int device) {
            const int begin = FastllmNcclDeviceRank(device) * perRank;
            const int end = std::min(tokens, begin + perRank);
            Data &output = *topk.multiDeviceDatas.at(device);
            Data *mask = (writeCandidates || useCandidates) ? candidates.multiDeviceDatas.at(device) : nullptr;
            // The last rank may have padding; initialise only the bytes
            // exchanged by the collective, never another rank's range.
            FastllmCudaMemset0((int32_t *)output.cudaData + (size_t)begin * width,
                              (size_t)perRank * width * sizeof(int32_t));
            if (writeCandidates)
                FastllmCudaMemset0((uint8_t *)mask->cudaData + (size_t)begin * maskWidth,
                                  (size_t)perRank * maskWidth);
            for (int first = begin; first < end; first += chunkTokens) {
                const int count = std::min(chunkTokens, end - first);
                Data query, weight, selected, candidate;
                rowsView(query, *q.multiDeviceDatas.at(device), first, count);
                rowsView(weight, *weights.multiDeviceDatas.at(device), first, count);
                rowsView(selected, output, first, count);
                if (mask) rowsView(candidate, *mask, first, count);
                bool ok = score(query, weight, *keys.multiDeviceDatas.at(device),
                                ratio, startPos + first, scores[rank]);
                if (writeCandidates)
                    ok = ok && FastllmCudaDeepSeekV41CandidateBlocks(scores[rank], blockSize,
                        candidateTopK, ratio, startPos + first, candidate);
                ok = ok && FastllmCudaDeepSeekV41IndexerTopK(scores[rank],
                    useCandidates ? &candidate : nullptr, topK, ratio, startPos + first,
                    std::max(1, blockSize), selected);
                AssertInFastLLM(ok, "DeepSeekV41 prefill indexer query partition failed.");
            }
        });
        AssertInFastLLM(dispatched, "DeepSeekV41 prefill indexer dispatch failed.");
        // Separate submission from allocation/destruction on every rank.
        // No worker can enter a new allocation while peers submit NCCL.
        dispatched = MultiCudaRunDeviceCallbacks(devices, [&](int, int device) {
            const int owner = FastllmNcclDeviceRank(device);
            void *out = topk.multiDeviceDatas.at(device)->cudaData;
            bool ok = FastllmNcclAllGather((int32_t *)out + (size_t)owner * perRank * width,
                out, perRank * width, (int)DataType::INT32, device);
            if (writeCandidates) {
                void *mask = candidates.multiDeviceDatas.at(device)->cudaData;
                ok = ok && FastllmNcclAllGather((uint8_t *)mask + (size_t)owner * perRank * maskWidth,
                    mask, perRank * maskWidth, (int)DataType::INT8, device);
            }
            AssertInFastLLM(ok, "DeepSeekV41 prefill indexer all-gather failed.");
        });
        AssertInFastLLM(dispatched, "DeepSeekV41 prefill indexer gather dispatch failed.");
        dispatched = MultiCudaRunDeviceCallbacks(devices, [&](int rank, int) {
            if (scores[rank].cudaData &&
                FastllmCudaFreeAfterCurrentThreadStream(scores[rank].cudaData))
                scores[rank].cudaData = nullptr;
            else if (scores[rank].cudaData)
                FastllmCudaSyncCurrentThreadStream();
        });
        AssertInFastLLM(dispatched, "DeepSeekV41 prefill indexer cleanup dispatch failed.");
        for (int device : devices) {
            topk.multiDeviceDatas.at(device)->Resize({1, tokens, width});
            if (writeCandidates) candidates.multiDeviceDatas.at(device)->Resize({1, tokens, maskWidth});
        }
        V41SyncRootFromReplica(topk, devices);
        if (writeCandidates) V41SyncRootFromReplica(candidates, devices);
        return true;
    }

    bool CudaV41PackedQkvNeedsWorkspace(int rows) {
#ifdef FASTLLM_ENABLE_MXFP8_LINEAR_SM103
        return (rows == 1 || rows > 8) && FastllmCudaRuntimeArch() == 103 &&
            !V41EnvFlag("FASTLLM_DSV41_DISABLE_MX_QKV");
#else
        return false;
#endif
    }

    bool TryCudaV41QuantizedProjection(Data &input, Data &weight, Data &output, Data *scratch,
                                       int logicalRows, bool decodeAttentionProjection) {
#ifdef FASTLLM_ENABLE_MXFP8_LINEAR_SM103
        if (decodeAttentionProjection && scratch && (logicalRows == 1 || logicalRows > 8) &&
            FastllmCudaTryBlock32Mxfp8Sm103(input, weight, output, *scratch)) return true;
#endif
#ifdef FASTLLM_ENABLE_CUTLASS_MXFP8_SM120
        if (decodeAttentionProjection && input.multiDeviceData && FastllmCudaV41FusedProjectionEnabled())
            return MultiCudaTryV41QuantizedProjection(input, weight, output);
        return FastllmCudaTryMxfp8QuantizedLinear(input, weight, output);
#else
        return false;
#endif
    }

    bool TryCudaV41AttentionOutputA(Data &input, Data &weight, int groups, int rank,
                                    bool inputQuantized, Data &output) {
#ifdef FASTLLM_ENABLE_CUTLASS_MXFP8_SM120
        if (inputQuantized && FastllmCudaTryMxfp8WoA(input, weight, groups, rank, output)) return true;
#endif
#ifndef USE_ROCM
        if (weight.dataType == FP8_E4M3)
            return FastllmCudaDeepSeekV41CompactWoA(input, weight, groups, rank, output);
#endif
        return false;
    }

    void CudaV41CompactCheckpointSupport(bool &matrix, bool &head) {
        const int arch = FastllmCudaRuntimeArch();
        matrix = arch >= 75;
        head = arch >= 80;
    }
}
