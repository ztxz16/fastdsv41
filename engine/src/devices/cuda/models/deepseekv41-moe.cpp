#include "devices/cuda/deepseekv41-fusion.h"
#include "../../../models/deepseekv41_execution.h"
#include "baseblock.h"
#include "devices/cpu/cpudevice.h"
#include "devices/cuda/cudadevice.h"
#include "executor.h"
#include "utils.h"
#include "fastllm-cuda.cuh"
#include "devices/cuda/fastllm-cuda-v41-gguf.h"
#include "devices/cuda/naive-n05-cuda.cuh"
#include "devices/cuda/fastllm-fp8-auxiliary.h"
#ifdef FASTLLM_ENABLE_DSV41_SM100_MEGA
#include "devices/cuda/fastllm-dsv41-mega.h"
#endif
#include "devices/multicuda/fastllm-multicuda.cuh"
#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace fastllm {
    bool PlaceCudaV41RoutedExpert(Data &weight, const std::string &type, std::vector<int> &devices,
                                 std::map<int, int> &ratios, int owner) {
        const char *ep = std::getenv("FASTLLM_EP");
        const bool gate = type == "linearSwiglu";
        constexpr int block = 32;
        if (devices.size() != 8 || !ep || std::strcmp(ep, "1") != 0 || weight.dims.size() != 2 ||
            weight.dataType != NVFP4 || weight.blockK != 1 || weight.blockM != block ||
            !weight.scales.empty() || (!gate && type != "linearColumn"))
            return PlaceMultiCudaWeightOnDevice(weight, devices, owner);

        // The gate, up and down weights must split at the same MXFP4 scale boundaries.
        const int mid = gate ? weight.dims[0] / 2 : weight.dims[1];
        if (mid % (block * devices.size()) != 0)
            return PlaceMultiCudaWeightOnDevice(weight, devices, owner);
        const auto points = FastllmMultiCudaGetSplitPoints(devices, ratios, mid, block);
        DivisionScheme scheme;
        for (size_t rank = 0; rank < devices.size(); ++rank) {
            const int first = points[rank], end = points[rank + 1];
            AssertInFastLLM(end > first, "Empty V4.1 expert TP shard.");
            scheme[devices[rank]].push_back({first, end});
            if (gate) scheme[devices[rank]].push_back({mid + first, mid + end});
        }
        weight.tpLinearType = gate ? TP_LINEAR_ROW : TP_LINEAR_COLUMN;
        if (gate) weight.tpPackType = TP_PACK_GATEUP;
        Data emptyBias;
        if (!SplitMultiCudaWeight(weight, emptyBias, devices, scheme, gate ? 0 : 1, true)) return false;
#ifdef FASTLLM_ENABLE_DSV4_MOE_DEEPGEMM_SM120
        // Only private routed TP shards use this layout. The checkpoint,
        // root tensor, EP weights and other architectures stay canonical.
        const int previous = FastllmCudaGetDevice();
        const std::vector<int> shape = gate ? std::vector<int>{576, 5120} : std::vector<int>{5120, 288};
        for (int device : devices) {
            auto *local = weight.multiDeviceDatas.at(device);
            if (local->tpPackType == TP_PACK_V41_MXFP4 || local->dataDevice != CUDA ||
                local->dims != shape) continue;
            FastllmCudaSetDevice(device);
            if (FastllmCudaRuntimeArch() != 120) continue;
            const size_t bytes = size_t(local->dims[0]) * (local->dims[1] / 32) * 17;
            const bool ok = local->cudaData && !local->cudaDataBorrowed && !local->isFake && !local->IsRepacked &&
                local->expansionBytes >= bytes && FastllmCudaV41PackTpShard(local->cudaData, gate);
            if (!ok) {
                FastllmCudaSetDevice(previous);
                ErrorInFastLLM("Failed to prepare V4.1 routed expert TP shard.");
                return false;
            }
            local->tpPackType = TP_PACK_V41_MXFP4;
        }
        FastllmCudaSetDevice(previous);
#endif
        return true;
    }

    void CudaV41FinishShardedExperts(DeepSeekV41DecodeWorkspace &ws, Data &routedOutput,
                                    const std::vector<int> &tpDevices, int seqlen) {
        const int ranks = static_cast<int>(tpDevices.size());
        Data &ffnOut = ws.ffnOut, &sharedExpertOut = ws.sharedExpertOut;
        if (ws.sharedExpertPartition == V41SharedExpertPartition::TokenRows) {
            const int count = ffnOut.Count(0) / ranks;
            AssertInFastLLM(MultiCudaRunDeviceCallbacks(tpDevices, [&](int rank, int device) {
                auto *routed = static_cast<float *>(routedOutput.multiDeviceDatas.at(device)->cudaData);
                auto *output = static_cast<uint16_t *>(ffnOut.multiDeviceDatas.at(device)->cudaData);
                const auto *shared = sharedExpertOut.multiDeviceDatas.at(device)->cudaData;
                const int start = rank * count;
                AssertInFastLLM(FastllmCudaDeepSeekV41JoinTokenRows(routed + start, shared, output + start, count) &&
                    (ws.ownerPrefill || FastllmNcclAllGather(output + start, output, count, BFLOAT16, device)),
                    "DeepSeek V4.1 FFN row gather failed");
            }), "DeepSeek V4.1 FFN row dispatch failed");
            return;
        }
        if (ws.sharedExpertPartition == V41SharedExpertPartition::Intermediate) {
            const Data &partial = ws.reductionBuffers.at("moe_shared_tp_partial");
            const int count = routedOutput.Count(0);
            AssertInFastLLM(routedOutput.dataType == DataType::FLOAT32 &&
                partial.dataType == DataType::FLOAT32 && count == partial.Count(0), "Shared TP partial shape mismatch.");
            AssertInFastLLM(MultiCudaRunDeviceCallbacks(tpDevices, [&](int, int device) {
                Data &joined = *ffnOut.multiDeviceDatas.at(device);
                AssertInFastLLM(joined.dataType == DataType::BFLOAT16 && joined.Count(0) == count,
                    "Shared TP BF16 output shape mismatch.");
                // The routed backend (or its fallback) already joined the
                // shared partial after the parallel-branch dependency point.
                bool ok = FastllmCudaCustomAllReduce(joined.cudaData, joined.cudaData,
                    count, DataType::BFLOAT16, device);
                if (!ok && !FastllmCudaGetThreadError()) {
                    FastllmNcclAllReduce(joined.cudaData, joined.cudaData,
                        count, DataType::BFLOAT16, device);
                    ok = !FastllmCudaGetThreadError();
                }
                AssertInFastLLM(ok, "Shared TP MoE reduction failed.");
            }), "Shared TP MoE reduction dispatch failed.");
        } else if (ws.sharedExpertPartition == V41SharedExpertPartition::OutputRows) {
            const int count = routedOutput.Count(0);
            Data &packedShared = seqlen == 1 ? sharedExpertOut : ws.reductionBuffers["moe_shared_packed"];
            AssertInFastLLM(routedOutput.dataType == DataType::FLOAT32 &&
                sharedExpertOut.dataType == DataType::BFLOAT16 &&
                count == sharedExpertOut.Count(0) && count % ranks == 0,
                "Joint MoE collective received incompatible tensors.\n");
            AssertInFastLLM(MultiCudaRunDeviceCallbacks(tpDevices, [&](int rank, int device) {
                void *routed = routedOutput.multiDeviceDatas.at(device)->cudaData;
                auto *shared = (uint16_t *)packedShared.multiDeviceDatas.at(device)->cudaData;
                bool rowsReady;
                void *rowMajor = seqlen > 1 ? sharedExpertOut.multiDeviceDatas.at(device)->cudaData : nullptr;
                bool ok = FastllmCudaCustomAllReduceAndGatherRows(
                    routed, routed, shared, count, device, rowMajor, seqlen, rowsReady);
                if (!ok && !FastllmCudaGetThreadError()) {
                    // Registration/topology rejection retains ordinary collectives.
                    FastllmNcclAllReduce(routed, routed, count, DataType::FLOAT32, device);
                    ok = FastllmNcclAllGather(shared + rank * (count / ranks),
                        shared, count / ranks, DataType::BFLOAT16, device);
                }
                AssertInFastLLM(ok, "DeepSeekV41 joint MoE collective failed.\n");
                if (seqlen > 1 && !rowsReady) {
                    Data view(DataType::BFLOAT16,
                        {1, ranks, seqlen, count / (seqlen * ranks)},
                        DataDevice::CUDA, shared);
                    AssertInFastLLM(FastllmCudaPermuteTo(view, *sharedExpertOut.multiDeviceDatas.at(device),
                        {0, 2, 1, 3}), "DeepSeekV41 shared expert unpack failed.\n");
                }
            }), "DeepSeekV41 joint MoE dispatch failed.\n");
        }
    }

    bool TryCudaV41RouterSelect(const Data &input, Data &weight, Data &bias, float temperature,
                         float scale, int topK, bool normalize, Data &logits, Data &indices, Data &scores,
                         Data *prefillFloat, const std::vector<int> *owners) {
        if (topK != 6 || !normalize || input.dims.empty() || input.dims.back() <= 0 || weight.dims.size() != 2 ||
            weight.dims[0] != 384 || weight.dims[1] != input.dims.back() ||
            weight.dataType != DataType::FLOAT32 || bias.dataType != DataType::FLOAT32 ||
            input.dataType != DataType::BFLOAT16) return false;
        const int rows = input.Count(0) / input.dims.back();
        // Kernel capability and crossover checks belong to the CUDA dispatcher.
        if (rows < 5) return false;
        if (owners && !input.multiDeviceData) return false;
        if (!input.multiDeviceData)
            return FastllmCudaV41RouterSelect(input, weight, bias, temperature, scale, logits, indices, scores);
        if (!input.IsTensorParallelReplicated()) return false;
        std::vector<int> devices;
        for (const auto &replica : input.multiDeviceDatas) devices.push_back(replica.first);
        if (devices.empty() || (owners && *owners != devices)) return false;
        for (Data *value : {&weight, &bias}) {
            if (!value->multiDeviceData) PrepareMultiCudaReplicatedData(*value, devices, true);
            if (!value->IsTensorParallelReplicated()) return false;
            for (int device : devices)
                if (!value->multiDeviceDatas.count(device) || !value->multiDeviceDatas.at(device) ||
                    !input.multiDeviceDatas.at(device)) return false;
        }
        // Keep FP32 router math on each row owner. Only six indices and
        // scores per token need to be made visible to the EP workers.
        const int ranks = int(devices.size());
        if (prefillFloat && rows >= 2048 && (ranks == 2 || ranks == 8) && rows % ranks == 0 &&
            input.dims.size() == 2 && int64_t(rows) * input.dims[1] <= INT_MAX &&
            temperature == 1.f && FastllmCudaRuntimeArch() == 120 && !FastllmCudaGraphIsCapturingFast() &&
            !V41EnvFlag("FASTLLM_DISABLE_NCCL") && FastllmInitNccl(devices)) {
            const int m = rows / ranks, hidden = input.dims[1];
            for (int rank = 0; rank < ranks; ++rank)
                if (FastllmNcclDeviceRank(devices[rank]) != rank) return false;
            V41AllocLike(*prefillFloat, FLOAT32, {m, hidden}, input, devices);
            V41AllocLike(logits, FLOAT32, {m, 384}, input, devices);
            V41AllocLike(indices, INT32, {rows, topK}, input, devices);
            V41AllocLike(scores, FLOAT32, {rows, topK}, input, devices);
            const bool ok = MultiCudaRunDeviceCallbacks(devices, [&](int rank, int device) {
                auto part = [device](Data &d) -> Data & { return *d.multiDeviceDatas.at(device); };
                auto &x = part(*prefillFloat), &out = part(logits);
                auto src = static_cast<uint16_t *>(input.multiDeviceDatas.at(device)->cudaData);
                const int count = m * topK;
                Data ix, values;
                ix.FakeFrom(part(indices), size_t(rank) * count * sizeof(int32_t));
                values.FakeFrom(part(scores), size_t(rank) * count * sizeof(float));
                ix.Resize({m, topK});
                values.Resize({m, topK});
                AssertInFastLLM(FastllmBF16ToFloat(src + rank * m * hidden, x.cudaData, m * hidden) &&
                    FastllmCudaMatMulFloat32(x, part(weight), *GetEmptyData(), out, m, hidden, 384) &&
                    FastllmCudaDeepSeekV4RouteScoreTransform(out, 2) &&
                    FastllmCudaSelectExpert(out, &part(bias), ix, values, topK, true, scale) &&
                    FastllmNcclAllGather(ix.cudaData, part(indices).cudaData, count, INT32, device) &&
                    FastllmNcclAllGather(values.cudaData, part(scores).cudaData, count, FLOAT32, device),
                    "Prefill router row computation failed.");
            });
            AssertInFastLLM(ok && !FastllmCudaGetThreadError(), "Prefill router row dispatch failed.");
            return true;
        }
        if (owners) return false;
        auto dims = input.dims; dims.back() = 384;
        V41AllocLike(logits, DataType::FLOAT32, dims, input, devices);
        V41AllocLike(indices, DataType::INT32, {rows,6}, input, devices);
        V41AllocLike(scores, DataType::FLOAT32, {rows,6}, input, devices);
        std::vector<int> ok(devices.size(), 0);
        const bool submitted = MultiCudaRunDeviceCallbacks(devices, [&](int rank, int device) {
            ok[rank] = FastllmCudaV41RouterSelect(*input.multiDeviceDatas.at(device),
                *weight.multiDeviceDatas.at(device), *bias.multiDeviceDatas.at(device), temperature,
                scale, *logits.multiDeviceDatas.at(device), *indices.multiDeviceDatas.at(device),
                *scores.multiDeviceDatas.at(device));
        });
        return submitted && std::all_of(ok.begin(), ok.end(), [](int v) { return v != 0; });
    }

    bool TryCudaV41RouterScores(const Data &input, Data &weight, float temperature, Data &output) {
        if (input.dataType != DataType::BFLOAT16 || input.dims.empty() ||
            input.dims.back() <= 0 || input.Count(0) / input.dims.back() > 8 ||
            weight.dataType != DataType::FLOAT32 || weight.dims.size() != 2 ||
            weight.dims[1] != input.dims.back() || weight.dims[0] > 1024) return false;
        if (!input.multiDeviceData) {
            const int current = FastllmCudaGetDevice();
            if (input.dataDevice != DataDevice::CUDA || input.dataDeviceIds.empty() ||
                input.dataDeviceIds[0] != current ||
                (weight.dataDevice == DataDevice::CUDA && !weight.dataDeviceIds.empty() &&
                 weight.dataDeviceIds[0] != current)) return false;
            return FastllmCudaV41RouterScores(input, weight, temperature, output);
        }
        if (!input.IsTensorParallelReplicated()) return false;
        std::vector<int> devices;
        for (const auto &replica : input.multiDeviceDatas) devices.push_back(replica.first);
        if (devices.empty()) return false;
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
        V41AllocLike(output, DataType::FLOAT32, dims, input, devices);
        std::vector<int> ok(devices.size(), 0);
        const bool submitted = MultiCudaRunDeviceCallbacks(devices, [&](int rank, int device) {
            ok[rank] = FastllmCudaV41RouterScores(*input.multiDeviceDatas.at(device),
                *weight.multiDeviceDatas.at(device), temperature, *output.multiDeviceDatas.at(device));
        });
        return submitted && std::all_of(ok.begin(), ok.end(), [](int v) { return v != 0; });
    }

    // Keep matching gate/up channels local through SwiGLU. Gather the smaller BF16
    // activation, then run Down with its original full K and rounding boundary.
    static bool TryCudaV41PrefillSharedExpert(Data &input, Data &gate, Data &down, float limit,
            const std::vector<int> &devices, DeepSeekV41DecodeWorkspace &ws, bool ownRows) {
        const int ranks = devices.size();
        if (ranks != 8 || input.dims.size() != 2 || input.dims[0] < 512 ||
            !input.IsTensorParallelReplicated() || input.dataType != BFLOAT16 ||
            FastllmCudaRuntimeArch() != 120 || FastllmCudaGraphIsCapturingFast() ||
            gate.dataType != FP8_E4M3 || down.dataType != FP8_E4M3 || down.dims.size() != 2 ||
            gate.dims != std::vector<int>{2 * down.dims[1], input.dims[1]} ||
            gate.blockK != 32 || gate.blockM != 32 || down.blockK != 32 || down.blockM != 32 ||
            down.dims[1] <= 0 || down.dims[1] % (32 * ranks) || V41EnvFlag("FASTLLM_DISABLE_NCCL"))
            return false;
        const int rows = input.dims[0], hidden = input.dims[1], width = down.dims[0];
        const int local = down.dims[1] / ranks, padded = (local + 63) / 64 * 64;
        if (hidden <= 0 || width <= 0 || hidden % 32 ||
            int64_t(rows) * std::max({hidden, width, ranks * padded}) > INT_MAX ||
            !FastllmInitNccl(devices)) return false;
        for (Data *weight : {&gate, &down}) {
            if (!weight->multiDeviceData) PrepareMultiCudaReplicatedData(*weight, devices, true);
            if (!weight->IsTensorParallelReplicated()) return false;
        }
        // In DP prefill every rank has full weights. Match the routed
        // reduce-scatter slices instead of gathering the wider intermediates.
        const bool byRow = ownRows && rows % ranks == 0 && width == hidden;
        if (ws.ownerFfnLocal && !byRow) return false;
        std::vector<Data *> shards(ranks);
        if (!MultiCudaRunDeviceCallbacks(devices, [&](int rank, int device) {
                if (FastllmCudaRuntimeArch() != 120) return;
                for (Data *tensor : {&input, &gate, &down}) {
                    auto it = tensor->multiDeviceDatas.find(device);
                    if (it == tensor->multiDeviceDatas.end() || !it->second || !it->second->cudaData ||
                        it->second->dims != tensor->dims) return;
                }
                if (byRow) {
                    if (FastllmNcclDeviceRank(device) == rank) shards[rank] = gate.multiDeviceDatas.at(device);
                    return;
                }
                shards[rank] = FastllmCudaFP8PrefillGateShard(*gate.multiDeviceDatas.at(device),
                    rank * local, local);
            }) || std::find(shards.begin(), shards.end(), nullptr) != shards.end()) return false;

        auto &gateUp = ws.sharedGateup, &activation = ws.sharedSwiglu, &out = ws.sharedExpertOut;
        if (byRow) {
            const int m = rows / ranks, mid = down.dims[1];
            auto &q = ws.ffnInputQuantized;
            V41AllocLike(q, BFLOAT16, {m, hidden}, input, devices);
            V41AllocLike(gateUp, BFLOAT16, {m, 2 * mid}, input, devices);
            V41AllocLike(activation, BFLOAT16, {m, mid}, input, devices);
            V41AllocLike(out, BFLOAT16, {m, width}, input, devices);
            V41AllocLike(ws.ffnOut, BFLOAT16, input.dims, input, devices);
            const bool ok = MultiCudaRunDeviceCallbacks(devices, [&](int rank, int device) {
                auto part = [device](Data &d) -> Data & { return *d.multiDeviceDatas.at(device); };
                Data slice, bias;
                slice.FakeFrom(part(input), size_t(rank) * m * hidden * sizeof(uint16_t));
                slice.Resize({m, hidden});
                AssertInFastLLM(FastllmCudaDeepSeekV41QuantizeActivation(slice, part(q)) &&
                    FastllmCudaBFloat16MatMulFP8E4M3(part(q), *shards[rank], bias, part(gateUp),
                        m, hidden, 2 * mid) &&
                    FastllmCudaDeepSeekV41SharedSwigluQuantized(part(gateUp), limit, part(activation)) &&
                    FastllmCudaBFloat16MatMulFP8E4M3(part(activation), part(down), bias,
                        part(out), m, mid, width), "Prefill shared expert row computation failed.");
            });
            AssertInFastLLM(ok && !FastllmCudaGetThreadError(), "Prefill shared row dispatch failed.");
            ws.sharedExpertPartition = V41SharedExpertPartition::TokenRows;
            return true;
        }
        Data quantized;
        static_cast<Executor *>(GetExecutor())->Run("DeepSeekV41QuantizeActivation",
            {{"input", &input}, {"output", &quantized}}, {}, {});
        auto &gathered = ws.reductionBuffers["prefill_shared_gathered"];
        auto &full = ws.reductionBuffers["prefill_shared_activation"];
        V41AllocLike(gateUp, BFLOAT16, {rows, 2 * padded}, input, devices);
        V41AllocLike(activation, BFLOAT16, {rows, padded}, input, devices);
        V41AllocLike(gathered, BFLOAT16, {ranks, rows, padded}, input, devices);
        V41AllocLike(full, BFLOAT16, {rows, ranks * local}, input, devices);
        V41AllocLike(out, BFLOAT16, {rows, width}, input, devices);
        const bool ok = MultiCudaRunDeviceCallbacks(devices, [&](int rank, int device) {
            auto part = [device](Data &d) -> Data & { return *d.multiDeviceDatas.at(device); };
            Data bias;
            AssertInFastLLM(FastllmCudaBFloat16MatMulFP8E4M3(part(quantized), *shards[rank], bias,
                    part(gateUp), rows, hidden, 2 * padded) &&
                FastllmCudaDeepSeekV41SharedSwigluQuantized(part(gateUp), limit, part(activation)) &&
                FastllmNcclAllGather(part(activation).cudaData, part(gathered).cudaData,
                    rows * padded, BFLOAT16, device) &&
                FastllmCudaV41GatheredSharedRows(part(gathered), part(full), rows, local, padded, ranks) &&
                FastllmCudaBFloat16MatMulFP8E4M3(part(full), part(down), bias, part(out), rows, ranks * local, width),
                "Prefill shared expert computation failed.");
        });
        AssertInFastLLM(ok && !FastllmCudaGetThreadError(), "Prefill shared expert dispatch failed.");
        return true;
    }

    static bool UseWideSharedExpert(int rows) {
        return rows > 8 && rows <= kV41Sm120SharedExpertRows && FastllmCudaRuntimeArch() == 120;
    }

    static bool TryCudaV41SharedExpertTP(Data &input, Data &gateWeight, Data &downWeight,
                          Data &gateUp, Data &activation, Data &output, Data &inputScratch, Data &projectionScratch,
                          const std::vector<int> &devices, float swigluLimit, bool inputQuantized) {
        if (devices.size() < 2 || !input.IsTensorParallelReplicated() ||
            input.dataType != DataType::BFLOAT16 || input.dims.empty() ||
            downWeight.dims.size() != 2 || gateWeight.dims.size() != 2 ||
            gateWeight.dataType != DataType::FP8_E4M3 || downWeight.dataType != DataType::FP8_E4M3 ||
            downWeight.dims[1] <= 0 || downWeight.dims[1] % (devices.size() * 32) ||
            gateWeight.dims != std::vector<int>{2 * downWeight.dims[1], input.dims.back()} ||
            V41EnvFlag("FASTLLM_DISABLE_NCCL") || !FastllmInitNccl(devices)) return false;
        std::vector<int> replicas;
        for (const auto &entry : input.multiDeviceDatas) replicas.push_back(entry.first);
        if (replicas != devices) return false;
        for (Data *weight : {&gateWeight, &downWeight}) {
            if (!weight->multiDeviceData) PrepareMultiCudaReplicatedData(*weight, devices, true);
            if (!weight->IsTensorParallelReplicated()) return false;
            for (int device : devices)
                if (!weight->multiDeviceDatas.count(device) ||
                    !weight->multiDeviceDatas.at(device) || !input.multiDeviceDatas.at(device)) return false;
        }
        const int local = downWeight.dims[1] / devices.size();
        const int padded = (local + 63) / 64 * 64;
        const int rows = input.Count(0) / input.dims.back();
        const auto prepare = rows > 8 ? FastllmCudaPrepareMarlinFP8SharedShard : FastllmCudaPrepareMarlinBFloat16FP8;
        const bool wide = UseWideSharedExpert(rows);
        const bool missingScratch = wide && projectionScratch.dims.empty();
        std::vector<int> ready(devices.size(), 0), eager(devices.size(), 0);
        // Reject unsupported scales/layouts before changing any graph-owned
        // output dtype or launching arithmetic. The ordinary path stays usable.
        if (!MultiCudaRunDeviceCallbacks(devices, [&](int rank, int device) {
                if (missingScratch) eager[rank] = !FastllmCudaGraphIsCapturing();
                Data *gate = FastllmCudaFP8PairedRowShard(*gateWeight.multiDeviceDatas.at(device), rank * local, local);
                Data *down = FastllmCudaFP8ColumnShard(*downWeight.multiDeviceDatas.at(device), rank * local, local);
                ready[rank] = gate && down &&
                    prepare(*gate, rows, input.dims.back(), 2 * padded) &&
                    prepare(*down, rows, padded, downWeight.dims[0]);
            }) || !std::all_of(ready.begin(), ready.end(), [](int v) { return v != 0; })) return false;
        Data *source = &input;
        if (!inputQuantized) {
            static_cast<Executor *>(GetExecutor())->Run("DeepSeekV41QuantizeActivation",
                {{"input", &input}, {"output", &inputScratch}}, {}, {});
            source = &inputScratch;
        }
        auto gdims = input.dims, adims = input.dims, odims = input.dims;
        gdims.back() = 2 * padded; adims.back() = padded; odims.back() = downWeight.dims[0];
        // These are per-rank scratch tensors. They never enter a collective.
        V41AllocLike(gateUp, DataType::BFLOAT16, gdims, input, devices);
        V41AllocLike(activation, DataType::BFLOAT16, adims, input, devices);
        V41AllocLike(output, DataType::FLOAT32, odims, input, devices);
        const bool initialize = missingScratch && std::all_of(eager.begin(), eager.end(), [](int v) { return v != 0; });
        if (initialize) {
            V41AllocLike(projectionScratch, DataType::FLOAT32,
                         {int(FastllmCudaMarlinScratchScope::bytes / sizeof(float))}, input, devices);
        }
        std::vector<int> ok(devices.size(), 0);
        const bool submitted = MultiCudaRunDeviceCallbacks(devices, [&](int rank, int device) {
            auto replica = projectionScratch.multiDeviceDatas.find(device);
            void *storage = wide && replica != projectionScratch.multiDeviceDatas.end() && replica->second &&
                replica->second->GetBytes() == FastllmCudaMarlinScratchScope::bytes ? replica->second->cudaData : nullptr;
            if (initialize && !FastllmCudaMarlinScratchScope::Initialize(storage)) return;
            FastllmCudaMarlinScratchScope scope(storage);
            ok[rank] = FastllmCudaV41SharedExpertTP(*source->multiDeviceDatas.at(device),
                *gateWeight.multiDeviceDatas.at(device), *downWeight.multiDeviceDatas.at(device),
                *gateUp.multiDeviceDatas.at(device), *activation.multiDeviceDatas.at(device),
                *output.multiDeviceDatas.at(device), rank, devices.size(), swigluLimit);
        });
        AssertInFastLLM(submitted && std::all_of(ok.begin(), ok.end(), [](int value) { return value != 0; }),
            "Shared TP arithmetic failed after successful preparation.");
        return true;
    }

    // Each EP rank computes the complete shared expert for its contiguous
    // token slice. Both matmuls retain the model's block-32 activation
    // quantization. The routed epilogue gathers only completed BF16 rows.
    static bool TryCudaV41SharedExpertTokenRows(Data &input, Data &gate, Data &down, float limit,
                                 const std::vector<int> &devices, DeepSeekV41DecodeWorkspace &ws) {
#ifdef FASTLLM_ENABLE_MXFP8_LINEAR_SM103
        if (!V41EnvFlag("FASTLLM_DSV41_SM100_MEGA") || FastllmCudaRuntimeArch() != 103) return false;
        const int ranks = devices.size();
        // RunAttentionPost flattens [batch, length, hidden] before routing.
        if (ranks != 8 || input.dims.size() != 2 || input.dims[1] != 5120 ||
            input.dataType != BFLOAT16 || !input.IsTensorParallelReplicated() ||
            input.dims[0] < 16 || input.dims[0] > 256 || input.dims[0] % ranks ||
            V41EnvFlag("FASTLLM_DISABLE_NCCL") || !FastllmInitNccl(devices) ||
            gate.dims != std::vector<int>{4608,5120} || down.dims != std::vector<int>{5120,2304})
            return false;
        for (Data *w : {&gate, &down}) {
            if (w->dataType != FP8_E4M3 || w->blockK != 32 || w->blockM != 32) return false;
            if (!w->multiDeviceData) PrepareMultiCudaReplicatedData(*w, devices, true);
            if (!w->IsTensorParallelReplicated()) return false;
            for (int device : devices)
                if (!w->multiDeviceDatas.count(device) || !w->multiDeviceDatas.at(device) ||
                    !input.multiDeviceDatas.count(device) || !input.multiDeviceDatas.at(device)) return false;
        }
        const int localRows = input.dims[0] / ranks;
        V41AllocLike(ws.sharedGateup, BFLOAT16, {1,localRows,4608}, input, devices);
        V41AllocLike(ws.sharedSwiglu, BFLOAT16, {1,localRows,2304}, input, devices);
        V41AllocLike(ws.sharedExpertOut, BFLOAT16, {1,localRows,5120}, input, devices);
        V41AllocLike(ws.ffnOut, BFLOAT16, input.dims, input, devices);
        // The scratch belongs to this graph slot. Both projections execute
        // on the same worker stream, and no two graph slots alias it.
        auto &tmp = ws.reductionBuffers["shared_token_operand"];
        const int padded = (localRows + 3) / 4 * 4;
        V41AllocLike(tmp, BFLOAT16, {padded * (5120 + 160) / 2}, input, devices);
        std::vector<int> ok(ranks, 0);
        const bool submitted = MultiCudaRunDeviceCallbacks(devices, [&](int rank, int device) {
            Data slice;
            slice.FakeFrom(*input.multiDeviceDatas.at(device), size_t(rank) * localRows * 5120 * 2);
            slice.Resize({1,localRows,5120});
            Data &gu = *ws.sharedGateup.multiDeviceDatas.at(device);
            Data &act = *ws.sharedSwiglu.multiDeviceDatas.at(device);
            Data &work = *tmp.multiDeviceDatas.at(device);
            ok[rank] = FastllmCudaTryBlock32Mxfp8Sm103(slice, *gate.multiDeviceDatas.at(device), gu, work) &&
                FastllmCudaDeepSeekV41SharedSwigluQuantized(gu, limit, act) &&
                FastllmCudaTryBlock32Mxfp8Sm103(act, *down.multiDeviceDatas.at(device),
                    *ws.sharedExpertOut.multiDeviceDatas.at(device), work);
        });
        return submitted && std::all_of(ok.begin(), ok.end(), [](int value) { return value != 0; });
#else
        return false;
#endif
    }

    static bool SharedExpertGroupMatches(const V41SharedExpertLayout &layout) {
        if (!layout.routedQuantized || !layout.routedOnMultiCuda || !layout.samePlacement) return false;
        std::vector<int> group;
        std::map<int, int> ratios;
        FastllmGetMulticudaDeviceAndRatio(group, ratios, false);
        return !group.empty() && group == layout.devices;
    }

    static bool CudaV41SupportsVerifySharedExpert(bool single, int rows) {
        return (single && rows >= 2 && rows <= 8) || UseWideSharedExpert(rows);
    }

    bool TryCudaV41SharedExpert(const V41SharedExpertLayout &layout, Data &gate, Data &down,
                                float limit, DeepSeekV41DecodeWorkspace &ws) {
        auto &input = ws.ffnInput;
        if (!layout.verifying) {
            if (!V41QuantizedMathEnabled()) return false;
            if (!layout.graphActive)
                return TryCudaV41PrefillSharedExpert(input, gate, down, limit, layout.devices, ws,
                    layout.attentionDP == 8 && SharedExpertGroupMatches(layout));
            if (layout.attentionDP != 8 || !layout.routedQuantized || !layout.routedOnMultiCuda ||
                !TryCudaV41SharedExpertTokenRows(input, gate, down, limit, layout.devices, ws)) return false;
            ws.sharedExpertPartition = V41SharedExpertPartition::TokenRows;
            return true;
        }

        // Each rank keeps its intermediate channels through SwiGLU. The routed epilogue
        // reduces the shared Down partials, including during eager verification.
        if (input.dims.size() != 2 || !CudaV41SupportsVerifySharedExpert(layout.single, input.dims[0]) ||
            V41EnvFlag("FASTLLM_DSV41_REFERENCE_MATH") || !SharedExpertGroupMatches(layout)) return false;
        auto &buffers = ws.reductionBuffers;
        if (!TryCudaV41SharedExpertTP(ws.ffnInputQuantizedReady ? ws.ffnInputQuantized : input, gate, down,
                buffers["moe_shared_tp_gateup"], buffers["moe_shared_tp_activation"],
                buffers["moe_shared_tp_partial"], buffers["moe_shared_tp_input"],
                buffers["moe_shared_tp_workspace"], layout.devices,
                limit, ws.ffnInputQuantizedReady)) return false;
        V41AllocLike(ws.ffnOut, BFLOAT16, input.dims, input, layout.devices);
        ws.sharedExpertPartition = V41SharedExpertPartition::Intermediate;
        return true;
    }

    bool TryCudaV41SharedExpertDown(const V41SharedExpertLayout &layout, Data &activation, Data &down,
                                    DeepSeekV41DecodeWorkspace &ws) {
        if (!layout.single || ws.ffnInput.dims.size() != 2 || down.dims.size() != 2) return false;
        const int rows = ws.ffnInput.dims[0], width = down.dims[0];
        if (rows <= 0 || (rows != 1 && (!layout.verifying || rows > 8)) || width <= 0 ||
            rows > (4 * 512 * 36) / width || !SharedExpertGroupMatches(layout) ||
            width % (layout.devices.size() * 8) || activation.multiDeviceDatas.size() != layout.devices.size())
            return false;
        auto replica = activation.multiDeviceDatas.begin();
        for (int device : layout.devices) {
            if ((replica++)->first != device ||
                !FastllmCudaCustomAllReduceCanRun(rows * width, FLOAT32, device) ||
                !FastllmCudaCustomAllReduceCanRun(rows * width, BFLOAT16, device)) return false;
        }
        Data &output = rows == 1 ? ws.sharedExpertOut : ws.reductionBuffers["moe_shared_packed"];
        if (!TryCudaV41ReplicatedRowLinear(activation, down, output, false)) return false;
        if (rows > 1) V41AllocLike(ws.sharedExpertOut, BFLOAT16, output.dims, activation, layout.devices);
        ws.sharedExpertPartition = V41SharedExpertPartition::OutputRows;
        return true;
    }

    bool TryCudaV41CombinedExperts(float limit, Data &input, Data &ids, Data &scores,
            std::vector<Data *> &routed, Data &gate, Data &down, Data &output,
            const std::vector<int> &devices, bool graphActive) {
#ifdef FASTLLM_ENABLE_DSV41_SM100_MEGA
        return limit == 10.f && V41EnvFlag("FASTLLM_DSV41_SM100_MEGA") && V41EnvFlag("FASTLLM_DSV41_MEGA_SHARED") &&
            MultiCudaDsv41CombinedExperts(input, ids, scores, routed, gate, down, output, devices, graphActive);
#else
        return false;
#endif
    }

    bool TryCudaV41DraftExperts(float limit, int topK, Data &input, Data &ids, Data &scores,
            Data &residual, Data &post, Data &comb, Data &output, std::vector<Data *> &weights,
            const std::vector<int> &devices) {
#ifdef FASTLLM_ENABLE_DSV41_SM100_MEGA
        return limit == 10.f && topK == 3 &&
            MultiCudaDsv41DraftExperts(input, ids, scores, residual, post, comb, output, weights, devices);
#else
        return false;
#endif
    }
}
