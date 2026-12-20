// GPU experts only. No NUMA dispatch, expert-cache admission or dynamic split.
// Small router outputs may still need host staging for existing CUDA operators.
#include "deepseekv41_execution.h"
#include "baseblock.h"
#include "executor.h"
#include "utils.h"
#ifdef USE_CUDA
#include "fastllm-cuda.cuh"
#include "devices/cuda/deepseekv41-graph-backend.h"
#include "devices/cuda/deepseekv41-fusion.h"
#include "devices/multicuda/fastllm-multicuda.cuh"
#endif

namespace fastllm {
    bool DeepSeekV41Model::RunGpuMoe(DeepSeekV41MoeContext &ctx) {
        auto *ws = &ctx.workspace;
        auto &moeWeights = ctx.moeWeights;
        const auto &tpDevices = ctx.tpDevices;
        const int layer = ctx.layer, seqlen = ctx.seqlen;
        const bool tp = ctx.tp, single = ctx.single, dsparkVerify = ctx.dsparkVerify;
        const bool graphActive = ctx.graphActive, dumpDebug = ctx.dumpDebug;
        const bool hasSharedExpertOut = ctx.hasSharedExpertOut;
        const auto &runSharedSegment = ctx.runSharedSegment;
        const std::string pre = "layers." + std::to_string(layer);
        Data &ffnInput = ws->ffnInput, &ffnOut = ws->ffnOut;
        Data &expertIndex = ws->expertIndex, &expertScore = ws->expertScore;
        Data &sharedExpertOut = ws->sharedExpertOut;
        Data &cpuMoeInput = ws->cpuMoeInput, &cpuMoeIndex = ws->cpuMoeIndex, &cpuMoeScore = ws->cpuMoeScore;
        Data &w1 = ws->w1, &w2 = ws->w2, &w3 = ws->w3;
        Data &tempInput = ws->tempInput, &tempOutput = ws->tempOutput;
        Data &moeInputTemp = ws->moeInputTemp, &moeOutputTemp = ws->moeOutputTemp;
#ifdef USE_CUDA
        if (!ws->ownerFfnLocal && tp && v41AttentionDP == 8 && hasSharedExpertOut && !dsparkVerify && !dumpDebug &&
            (!graphActive || ctx.capturesWholeGpuMoe) &&
            V41QuantizedMathEnabled() &&
            V41DeviceSpecUsesType(SelectMoeDeviceForLayer(layer), "multicuda") &&
            quantizedLinearNames.count(pre + ".ffn.experts.0.w1.weight") &&
            quantizedLinearNames.count(pre + ".ffn.shared_experts.gateup.weight") &&
            quantizedLinearNames.count(pre + ".ffn.shared_experts.w2.weight") &&
            TryCudaV41CombinedExperts(swiglu_limit, ffnInput, expertIndex, expertScore, moeWeights,
                weight[pre + ".ffn.shared_experts.gateup.weight"], weight[pre + ".ffn.shared_experts.w2.weight"],
                ffnOut, tpDevices, graphActive)) {
            ctx.releaseSharedScratch();
            return false;
        }
        // Both branches only read ffnInput. Shared GEMV scratch/output and the
        // resident routed buffers are distinct persistent allocations. Mark only
        // GPU decode/verification captures; eager and unsupported paths stay serial.
        auto markParallel = [&](int stage) {
            if (!ctx.parallelShared) return;
            AssertInFastLLM(MultiCudaRunDeviceCallbacks(
                tpDevices, [&](int, int) {
                    if (stage == 0) FastllmCudaGraphMarkParallelFork(layer);
                    if (stage == 1) {
                        FastllmCudaGraphMarkParallelFirstDone(layer);
                        FastllmCudaGraphMarkParallelSecondBegin(layer);
                    }
                    if (stage == 2) FastllmCudaGraphMarkParallelJoin(layer);
                }), "DeepSeekV41: MoE parallel marker dispatch failed.");
        };
        markParallel(0);
#endif
        runSharedSegment();
        ctx.releaseSharedScratch();
#ifdef USE_CUDA
        markParallel(1);
#endif
        const bool fp32ExpertSum = MoeHasNativeFp32Output(
            moeWeights.size() > 2 ? moeWeights[2] : nullptr, HybridMoeMath::DeepSeekV41) ||
            quantizedLinearNames.count(pre + ".ffn.experts.0.w1.weight") != 0;
        const bool sharedPartial = ws->sharedExpertPartition == V41SharedExpertPartition::Intermediate;
        const bool tokenRows = ws->sharedExpertPartition == V41SharedExpertPartition::TokenRows;
        bool combineFfnPostDispatch = false;
#ifdef USE_CUDA
        combineFfnPostDispatch = !tokenRows && !sharedPartial && (!fp32ExpertSum ||
            (ffnInput.dataType == DataType::BFLOAT16 && sharedExpertOut.dataType == DataType::BFLOAT16)) &&
            tp && hasSharedExpertOut && !dumpDebug &&
            ((single && (seqlen == 1 || dsparkVerify)) ||
             (graphActive && dsparkVerify && CudaV41DistributedVerify(tpDevices, v41AttentionDP)));
#endif
        // Keep local routed sums separate from the BF16 collective output.
        // Unsharded paths retain their existing rounding boundary.
        Data &routedOutput = fp32ExpertSum && !combineFfnPostDispatch ?
            ws->reductionBuffers["moe_routed_sum"] : ffnOut;
        ApplyMoeDeviceMapForLayer(layer);
        const bool routedExpertParallel = V41DeviceSpecUsesType(SelectMoeDeviceForLayer(layer), "multicuda");
        Data *input = &ffnInput, *index = &expertIndex, *score = &expertScore;
        // TP attention can feed a single-GPU MoE placement. Its replicated root
        // has no payload. Use the same transfer primitive as the shared path.
        if (tp && !routedExpertParallel) {
            V41ReplicaToCpu(cpuMoeInput, ffnInput, tpDevices);
            input = &cpuMoeInput;
        }
        // CUDA MoE bins routes on the host. Never let it migrate graph-owned
        // tensors; TP expert parallelism instead needs an independent replica.
        // The V4.1 native EP path and its generic fallback only read typed
        // routing tensors. They can consume the graph-owned replicas directly.
        if ((tp && !routedExpertParallel) ||
            (graphActive && !(fp32ExpertSum && routedExpertParallel))) {
            if (routedExpertParallel) {
                V41Assign(cpuMoeIndex, expertIndex, tpDevices);
                V41Assign(cpuMoeScore, expertScore, tpDevices);
            } else {
                V41ReplicaToCpu(cpuMoeIndex, expertIndex, tpDevices);
                V41ReplicaToCpu(cpuMoeScore, expertScore, tpDevices);
            }
            index = &cpuMoeIndex;
            score = &cpuMoeScore;
        }
        if (ws->sharedExpertPartition != V41SharedExpertPartition::Replicated) {
            AssertInFastLLM((combineFfnPostDispatch || sharedPartial || tokenRows) && fp32ExpertSum && routedExpertParallel,
                "Sharded shared output requires local FP32 routed sums and a joint reduction.\n");
            // Native BF16 graph inputs need neither dtype conversion nor a CPU
            // fallback. MultiCUDA keeps the replicated output metadata current.
            DataDict moeDatas = {
                {"input", input}, {"index", index}, {"score", score},
                {"weights", (Data *)moeWeights.data()}, {"biass", (Data *)biass[layer].data()},
                {"w1", &w1}, {"w2", &w2}, {"w3", &w3},
                {"curInput", &tempInput}, {"curOutput", &tempOutput}, {"output", &routedOutput}
            };
            if (ws->ffnInputQuantizedReady) moeDatas["prequantizedInput"] = &ws->ffnInputQuantized;
            if (ws->ownerFfnLocal) moeDatas["v41OwnerPacket"] = &ws->reductionBuffers.at("owner_ffn_packet");
            if (sharedPartial) {
                moeDatas["v41JoinSharedPartial"] = &ws->reductionBuffers["moe_shared_tp_partial"];
                moeDatas["v41JoinOutput"] = &ffnOut;
            }
            ((Executor *)GetExecutor())->Run("MergeMOE", moeDatas,
                {{"sharedScale", 1.0f}, {"swigluLimit", swiglu_limit}}, {
                {"weights___batch", (int)moeWeights.size()}, {"biass___batch", (int)biass[layer].size()},
                {"layer", layer}, {"gateType", (int)MoeGateSwiglu}, {"expertParallel", 1},
                {"deepSeekV4Mode", 1}, {"activationQuantBlock", 32},
                {"quantizeSharedExpert", 0}, {"deferRankReduction", 1}, {"v41OwnedTokenRows", int(tokenRows)},
                {"v41PeerReturn", int(tokenRows && ws->ownerPrefill && !graphActive)},
                {"v41ParallelJoinLayer", sharedPartial && ctx.parallelShared ? layer : -1}
            });
        } else {
            MergeMOEBlock(input, index, score, &moeWeights, &biass[layer],
                          &w1, &w2, &w3, &tempInput, &tempOutput, 1.0f, &routedOutput, layer,
                          ffnInput.dataType, ffnInput.dataType, &moeInputTemp, &moeOutputTemp,
                          MoeGateSwiglu, routedExpertParallel, swiglu_limit, true, nullptr,
                          quantizedLinearNames.count(pre + ".ffn.experts.0.w1.weight") ? 32 : 128,
                          quantizedLinearNames.count(pre + ".ffn.shared_experts.w1.weight") != 0);
        }
        ApplyDeviceMap(deviceMap, layer + 1, block_cnt);
#ifdef USE_CUDA
        if (!sharedPartial) markParallel(2);
        if (ws->sharedExpertPartition != V41SharedExpertPartition::Replicated) {
            CudaV41FinishShardedExperts(*ws, routedOutput, tpDevices, seqlen);
            if (tokenRows) return false;
        }
        // Preserve generic-operator fallback semantics for unsupported dtypes.
        if (tp && !combineFfnPostDispatch && routedOutput.dataDevice == DataDevice::CPU && routedOutput.cpuData) {
            V41ResetMultiDevice(routedOutput);
            PrepareMultiCudaReplicatedData(routedOutput, tpDevices, true);
        }
#endif
        if (hasSharedExpertOut && !combineFfnPostDispatch && !sharedPartial) {
            if (!(tp && routedOutput.multiDeviceData && sharedExpertOut.multiDeviceData)) {
                routedOutput.ToDevice(sharedExpertOut.dataDevice);
            }
            if (routedOutput.dataType == DataType::FLOAT32 &&
                sharedExpertOut.dataType != DataType::FLOAT32) {
                Data &sharedFloat = ws->reductionBuffers["moe_shared_sum"];
                ToDataType(sharedExpertOut, sharedFloat, DataType::FLOAT32);
                AddTo(routedOutput, sharedFloat);
            } else {
                AddTo(routedOutput, sharedExpertOut);
            }
        }
        if (!combineFfnPostDispatch && !sharedPartial && routedOutput.dataType != ffnInput.dataType) {
            ToDataType(routedOutput, ffnOut, ffnInput.dataType);
        } else if (!sharedPartial && &routedOutput != &ffnOut) {
            V41Assign(ffnOut, routedOutput, tpDevices);
        }
#ifdef USE_CUDA
        if (graphActive && !tp && ffnOut.dataDevice == DataDevice::CPU) ffnOut.ToDevice(DataDevice::CUDA);
#endif
        return combineFfnPostDispatch;
    }
} // namespace fastllm

namespace fastllm {
    std::vector<int> DeepSeekV41Model::ForwardGpu(const std::vector<DeepSeekV41Segment> &inputSegments,
                                                       const Data &inputIds,
                                                       const Data *inputEmbeds,
                                                       const std::vector<int> *imageMask,
                                                       const std::vector<GenerationConfig> &generationConfigsIn,
                                                       const LastTokensManager &lastTokens,
                                                       std::vector<std::vector<float>*> *retLogits,
                                                       std::vector<std::pair<Data*, Data*> > &samplingPastKeyValues) {
        ForwardState frame(*this, inputSegments, inputIds, inputEmbeds, imageMask, generationConfigsIn,
            lastTokens, retLogits, samplingPastKeyValues);
        // Full verification graphs own their input buffers after the first capture.
        if (frame.FullGraph(false)) return frame.Finish();
        frame.PrepareInputs();
        if (frame.FullGraph()) return frame.Finish();
        for (int layer=0; layer<frame.Layers(); ++layer) {
            frame.BeginLayer(layer);
            frame.GpuExperts(layer);
            frame.EndLayer(layer);
        }
        return frame.Finish();
    }
}
