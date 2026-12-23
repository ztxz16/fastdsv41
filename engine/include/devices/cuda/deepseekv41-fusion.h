#pragma once

#include "fastllm.h"
#include <functional>
#include <memory>
#include <vector>

#ifdef USE_CUDA
#include "devices/cuda/fastllm-v41-decode.cuh"
#endif

namespace fastllm {
    struct V41RopeParams {
        int ropeDim;
        float base;
        int originalSeqLen;
        float factor;
        int betaFast;
        int betaSlow;
    };

#ifdef USE_CUDA
    struct DeepSeekV41DecodeWorkspace;

    bool PlaceCudaV41RoutedExpert(Data &weight, const std::string &type, std::vector<int> &devices,
                                 std::map<int, int> &ratios, int owner);
    void CudaV41FinishShardedExperts(DeepSeekV41DecodeWorkspace &ws, Data &routedOutput,
                                    const std::vector<int> &tpDevices, int seqlen);

    bool TryCudaV41DraftHcPostMixPreNorm(const Data &input, const Data &residual,
            const Data &previousPre, const Data &previousPost, const Data &previousComb,
            Data &fn, Data &scale, Data &base, Data &normWeight,
            int hcMult, int iters, float mixEps, float normEps,
            Data &hidden, Data &pre, Data &post, Data &comb, Data &output);

    bool CudaV41DraftHcEnabled();

    bool CudaV41PackedQkvNeedsWorkspace(int rows);

    bool TryCudaV41QuantizedProjection(Data &input, Data &weight, Data &output, Data *scratch,
                                       int logicalRows, bool decodeAttentionProjection);

    struct V41PrefillAttentionPrefix {
        Data &queryB, &queryNorm, &kvNorm, &sink, &woA, &woB, &output;
        const Data *windowKV, *compressedKV, *indices;
        V41RopeParams rope;
        int window, start, headsPerGroup, oRank;
        float scale;
        bool quantizeQuery, quantizeB, ready = false;
    };

    struct V41PrefillQkvConsumer {
        Data &queryWeight, &keyWeight;
        V41PrefillAttentionPrefix *prefix = nullptr;
        bool ready = false;
    };

    bool CudaV41CanHandoffPrefill(int rows);
    bool TryCudaV41PrefillExpertHandoff(DeepSeekV41DecodeWorkspace &ws, const std::vector<Data *> &weights,
                                        const std::vector<int> &devices, Data &residual, Data &hidden,
                                        Data &norm, float eps, float limit, int preparedRows,
                                        V41PrefillQkvConsumer *nextQkv,
                                        const std::function<void()> &prepareShared, int retainedRows = 0);

    struct V41PrefillFfnConsumer {
        DeepSeekV41DecodeWorkspace &ws;
        Data &residual, &hidden, &norm, &gate, &bias;
        const std::vector<Data *> &weights;
        float eps, scale;
        int topK;
        float swiglu;
        const Data *firstProjection = nullptr;
        int retainedRows = 0;
        int producedRows = 0;
        bool ready = false;
    };

    bool TryCudaV41PrefillAttentionStripes(const Data &q, const Data &kv, const Data *ring,
                                           const Data *compressed, const Data *indices, Data &sink, Data &woA,
                                           Data &woB, const V41RopeParams &rope, int window, int windowStart,
                                           int ropeStart, float scale, int groups, int oRank, bool quantizeB,
                                           const std::vector<int> &devices, Data &output,
                                           V41PrefillFfnConsumer *ffn, Data *scratch);

    bool TryCudaV41AttentionOutputA(Data &input, Data &weight, int groups, int rank,
                                    bool inputQuantized, Data &output);

    void CudaV41CompactCheckpointSupport(bool &matrix, bool &head);

    bool TryCudaV41CombinedExperts(float limit, Data &input, Data &ids, Data &scores,
            std::vector<Data *> &routed, Data &gate, Data &down, Data &output,
            const std::vector<int> &devices, bool graphActive);

    bool TryCudaV41DraftExperts(float limit, int topK, Data &input, Data &ids, Data &scores,
            Data &residual, Data &post, Data &comb, Data &output, std::vector<Data *> &weights,
            const std::vector<int> &devices);

    bool TryCudaV41DraftContextProjection(Data &main, Data *const weights[3], int tokens, int embed_dim,
            std::map<int, Data> &descriptors, Data &joined, Data *separate);

    bool TryCudaV41DraftHead(Data &input, Data &weight, Data &output);

    bool CudaV41DraftPrefersOwnerAttention(int block, int width, int heads);
    bool CudaV41DraftPadsPartialHistory(int window, int block);

    bool CudaV41DraftOverlapsHc(int dim, int rows);

    bool TryCudaV41DraftPositionPair(Data &position, int start, int anchor);

    bool TryCudaV41PrefillHcMixTp(const Data &input, Data &hcFn, Data &hcScale, Data &hcBase,
                          int hcMult, int sinkhornIters, float eps, float normEps,
                          Data &pre, Data &post, Data &comb);

    bool TryCudaV41HcApplyPreNorm(const Data &input, const Data &pre, Data &normWeight, float eps,
                               Data &output);

    bool TryCudaV41HcMixPreNorm(const Data &input, const Data &previousPre, Data &fn, Data &scale,
                             Data &base, Data &normWeight, int hcMult, int iters, float mixEps,
                             float normEps, Data &pre, Data &post, Data &comb, Data &output,
                             Data *quantizedOutput, bool decodeGraph);

    bool TryCudaV41HcPostMixPreNorm(Data &input, Data &residual, Data &previousPre,
            Data &previousPost, Data &previousComb, Data &fn, Data &scale, Data &base,
            Data &normWeight, int hcMult, int iters, float mixEps, float normEps,
            Data &hidden, Data &pre, Data &post, Data &comb, Data &output,
            Data *quantizedOutput, int sequenceLength);

    bool TryCudaV41SharedInputProjections(const Data &input, const std::vector<Data *> &weights,
            const std::vector<Data *> &outputs, const std::vector<DataType> &types);

    struct V41CompressorWeights {
        bool initialized = false, exact = false;
        std::vector<int> devices, firstDims, secondDims;
        std::vector<const void *> sources;
        std::map<int, std::unique_ptr<Data>> packed;
    };

    bool TryCudaV41CompressorProjection(const Data &input, Data &firstWeight, Data *secondWeight,
            V41CompressorWeights &cache, Data &first, Data &second, Data &scratch);

    bool CudaV41UsesWeightOnlyInput(Data &weight, int rows);

    bool CudaV41UsesWeightOnlyInput(const Data &input, Data &weight, int logicalRows = 0);

    bool TryCudaV41QkvPrepare(const Data &input, Data &qw, Data &kw, Data &qnw, Data &knw, float eps,
                       Data &inputQuant, Data &qr, Data &qNorm, Data &qQuant, Data &kv,
                       bool inputQuantized = false, Data *joinedWeight = nullptr, bool separateBatch = false,
                       bool weightOnlyInput = false, bool weightOnlyQuery = false, Data *mxWorkspace = nullptr);

    bool TryCudaV41RouterSelect(const Data &input, Data &weight, Data &bias, float temperature,
                         float scale, int topK, bool normalize, Data &logits, Data &indices, Data &scores,
                         Data *prefillFloat = nullptr, const std::vector<int> *owners = nullptr);

    bool TryCudaV41IndexWeights(const Data &input, Data &weight, float scale, Data &output, Data &scratch);
    bool TryCudaV41RouterScores(const Data &input, Data &weight, float temperature, Data &output);

    struct V41SharedExpertLayout {
        const std::vector<int> &devices;
        int attentionDP;
        bool single, verifying, graphActive;
        bool routedQuantized, routedOnMultiCuda, samePlacement;
    };

    bool TryCudaV41SharedExpert(const V41SharedExpertLayout &layout, Data &gate, Data &down,
                                float limit, DeepSeekV41DecodeWorkspace &ws);
    bool TryCudaV41SharedExpertDown(const V41SharedExpertLayout &layout, Data &activation, Data &down,
                                    DeepSeekV41DecodeWorkspace &ws);

    bool TryCudaV41ReplicatedRowLinear(Data &input, Data &weight, Data &output, bool gather = true,
                                Data *gatherScratch = nullptr);

    using V41DecodeTransform = FastllmCudaV41DecodeTransform;

    using V41DecodeIndexTask = FastllmCudaV41DecodeIndexTask;

    bool V41PrepareDecodeTransforms(const std::vector<V41DecodeTransform> &items,
                             const V41RopeParams &rope, int windowSize,
                             const std::vector<int> &devices,
                             std::function<void(int, int)> &task);

    bool TryCudaV41DecodeTransforms(const std::vector<V41DecodeTransform> &items,
                             const V41RopeParams &rope, int windowSize,
                             const std::vector<int> &devices, bool workerOrdered = false);

    bool V41PrepareDecodeIndexer(const std::vector<V41DecodeIndexTask> &items,
                               const V41RopeParams &rope, int ratio, int topK,
                               int blockSize, int candidateTopK,
                               const std::vector<int> &devices,
                               std::function<void(int, int)> &task);

    bool TryCudaV41DecodeIndexerBatch(const std::vector<V41DecodeIndexTask> &items,
                               const V41RopeParams &rope, int ratio, int topK,
                               int blockSize, int candidateTopK,
                               const std::vector<int> &devices);

    bool TryCudaV41PrefillIndexerTp(const Data &q, const Data &weights, const Data &keys,
                             Data &candidates, Data &topk, bool writeCandidates,
                             bool useCandidates, int ratio, int startPos, int topK,
                             int blockSize, int candidateTopK,
                             const std::vector<int> &devices, bool packedIndexOnly);

    bool TryCudaV41DraftAttentionTP(const std::vector<int> &devices, Data &queryInput, Data &kv,
                             const Data &window, Data &indices, Data &position, Data &wq, Data &woA,
                             Data &woB, Data &sink, int heads, int groups, int oRank,
                             const V41RopeParams &rope, int startPos, float scale, bool quantizeOutput,
                             std::shared_ptr<void> &weightCache, std::shared_ptr<void> &cache,
                             Data &output);
#endif
}
