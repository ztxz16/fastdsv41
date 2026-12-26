#ifndef FASTLLM_DEEPSEEKV41_EXECUTION_H
#define FASTLLM_DEEPSEEKV41_EXECUTION_H

#include "deepseekv41.h"
#include "utils/hybrid_moe.h"
#include <functional>

namespace fastllm {
    void V41AllocLike(Data &dst, DataType type, const std::vector<int> &dims,
                      const Data &reference, const std::vector<int> &tpDevices);
    int V41IndexScoreChunk(int segLen, int m);
    struct DeepSeekV41HybridWorkspace;
    enum class V41SharedExpertPartition : uint8_t { Replicated, OutputRows, Intermediate, TokenRows };
    struct DeepSeekV41DecodeWorkspace {
        // Reuse request-row views and overwritten indexer outputs across
        // decode calls. Per-forward validity flags still start empty: retained
        // storage must never imply that an earlier request's indices are valid.
        std::vector<Data> segTopK, segCandidate, segQ, segKV, segAttnOut;
        std::vector<Data> segIndexQ, segIndexWeight;
        Data compressJoined, compressScores, compressLatents, compressKeys;
        Data compressPackedLatents, compressPackedKeys;
        std::vector<Data> compressLatentViews, compressKeyViews;

        DeepSeekV41DecodeWorkspace();
        ~DeepSeekV41DecodeWorkspace();
        Data hiddenStates, hiddenTemp, preMix, dsparkPreMix;
        int preMixSeqlen = -1;      // preMix 只在长度变化时重建（内容是常量 one-hot）
        Data attnPre, attnPost, attnComb, ffnPre, ffnPost, ffnComb;
        Data x, attnInput, qr, qNorm, q, kv, attnOut, woAOut, attnProj;
        Data attnInputFloat, rawKVAll, rawScoreAll, qIdxAll, idxWeights, idxWeightsAll;
        // Resident FP32 and host BF16 outputs need distinct graph-stable storage.
        Data residentFfnOut;
        Data ffnInput, ffnOut, gateInput, gateLogits, expertIndex, expertScore;
        Data sharedGateup, sharedSwiglu, sharedExpertOut;
        bool deferSharedCopy = false;
        int sharedSource = -1;
        V41SharedExpertPartition sharedExpertPartition = V41SharedExpertPartition::Replicated;
        Data w1, w2, w3, tempInput, tempOutput, moeInputTemp, moeOutputTemp;
        Data cpuMoeInput, cpuMoeIndex, cpuMoeScore;
        std::unique_ptr<DeepSeekV41HybridWorkspace> hybrid;
        Data quantizedActivation;
        Data attnInputQuantized, qNormQuantized, ffnInputQuantized, mxQkvWorkspace;
        // Eager DP prefill packs FFN rows in attention-owner order. Only
        // the matching rank slice of ffnOut is consumed after reduce-scatter.
        bool ownerPrefill = false;
        bool ownerFfnLocal = false; // Only the owner's BF16 rows are valid until a fallback gathers them.
        bool ffnInputQuantizedReady = false;
        // TP and CUDA graphs retain one buffer per weight.
        std::map<std::string, Data> quantizedActivations;
        std::map<std::string, Data> reductionBuffers;
    };

    struct DeepSeekV41MoeContext {
        DeepSeekV41DecodeWorkspace &workspace;
        std::vector<Data *> &moeWeights;
        const std::vector<int> &tpDevices;
        int layer, seqlen;
        bool tp, single, dsparkVerify, graphActive, dumpDebug, hasSharedExpertOut;
        bool verifyAllTokens;
        std::function<void()> runSharedSegment;
        std::function<void()> releaseSharedScratch;
        std::mutex *pipelineHostExperts = nullptr;
        int pipelineFirstLayer = -1;
        bool residentGraph = false; // Validated resident routed backend; routes stay on CUDA.
        bool parallelShared = false;  // Set only after resident graph buffers pass validation.
        std::function<void()> joinSharedSegment;
        bool capturesWholeGpuMoe = false;
    };

    // Tensor-copy helpers shared with attention/KV code. They preserve graph
    // addresses and know when TP roots contain metadata rather than payloads.
    void V41Assign(Data &, const Data &, const std::vector<int> &);
    void V41ReplicaToCpu(Data &, const Data &, const std::vector<int> &);
#ifdef USE_CUDA
    // Mount and forward must agree on when to borrow the expert cache
    // and how much space each rank needs. Zero means an unusable shard.
    inline constexpr bool V41TpPrefillNeedsLoan(size_t rows, size_t hcWidth) {
        return rows * hcWidth * sizeof(uint16_t) >= (1ull << 30);
    }
    inline size_t V41TpPrefillLoanBytes(size_t rows, size_t hcWidth, int headDim,
                                       const std::vector<std::pair<int, int>> &channels) {
        if (headDim <= 0) return 0;
        size_t local = 0;
        for (const auto &[begin, end] : channels) {
            if (begin < 0 || end <= begin || begin % headDim || end % headDim) return 0;
            local += end - begin;
        }
        // Two BF16 HC buffers and the Q/attention pair, each aligned to 256 bytes.
        return local ? rows * 4 * (hcWidth + local) + 4 * 256 : 0;
    }

    void V41ResetMultiDevice(Data &);
    void V41SyncRootFromReplica(Data &, const std::vector<int> &);
#endif
    bool V41DraftEnvFlag(const char *);
    int V41EnvInt(const char *name, int fallback);
    bool V41EnvFlag(const char *name, bool defaultValue = false);
    inline bool V41QuantizedMathEnabled() {
        return !V41EnvFlag("FASTLLM_DSV41_REFERENCE_MATH") && !V41EnvFlag("FASTLLM_DSV41_DISABLE_FAKE_QUANT");
    }
    bool V41DeviceSpecUsesType(const std::string &, const std::string &);
    bool V41DeviceMapUsesCuda(const std::map<std::string, int> &);
    int V41DeviceMapCudaDeviceCount(const std::map<std::string, int> &);
} // namespace fastllm

namespace fastllm {
// Private to hybrid PP: layers have disjoint owners, while token history and
// logical positions are per stage. Payload stores BF16 hidden plus FP32 HC pre.
struct DeepSeekV41Model::HybridPrefillStage {
    int firstLayer = 0, endLayer = 0;
    DeepSeekV41RequestState *request = nullptr;
    Data *payload = nullptr;
    std::mutex *hostExperts = nullptr;
    bool sampleOutput = false;
};
// Decode stages share the request's KV/history, but never their CUDA scratch.
// Borrowed outputs live in the graph workspace until the next token.
struct DeepSeekV41Model::HybridDecodeStage {
    int firstLayer = 0, endLayer = 0, device = 0;
    HybridDecodeStage *previous = nullptr;
    Data hidden, pre;
    void *ready = nullptr;
    bool fullVerify = false;
    std::unique_ptr<HybridMoeDecodeStep> step;
};
struct DeepSeekV41Model::ForwardState {
    std::unique_ptr<ForwardWorkspace> work;
    ForwardState(DeepSeekV41Model &model, const std::vector<DeepSeekV41Segment> &inputSegments,
                                                       const Data &inputIds,
                                                       const Data *inputEmbeds,
                                                       const std::vector<int> *imageMask,
                                                       const std::vector<GenerationConfig> &generationConfigsIn,
                                                       const LastTokensManager &lastTokens,
                                                       std::vector<std::vector<float>*> *retLogits,
                                                       std::vector<std::pair<Data*, Data*> > &samplingPastKeyValues,
                                                       HybridPrefillStage *prefill = nullptr, HybridDecodeStage *pipeline = nullptr);
    ~ForwardState();
    int Layers() const;
    void BeginLayer(int layer);
    void EndLayer(int layer);
    void GpuExperts(int layer);
    void HybridExperts(int layer);
    void BeginHybridStep();
    void PrepareInputs();
    bool FullGraph(bool inputsPrepared = true);
    std::vector<int> Finish();
};
}

#endif // FASTLLM_DEEPSEEKV41_EXECUTION_H
