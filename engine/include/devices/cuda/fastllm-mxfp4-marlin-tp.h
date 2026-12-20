#pragma once

#include "fastllm.h"
#include "devices/cuda/fastllm-mxfp8-projection.h"
#include <memory>

// One rank packet: n E4M3 codes, then n/32 power-of-two scale exponents.
extern "C" bool FastllmCudaV41PackExpertInput(const void *src, void *dst, int n);
extern "C" bool FastllmCudaV41UnpackExpertInput(const void *src, void *dst, int n, int ranks);

namespace fastllm {
struct V41PeerBalance;
// Call after all rank-local router scores/indices have been submitted.
std::shared_ptr<const V41PeerBalance> V41PreparePeerBalance(
    const Data *const keys[8], const std::vector<int> &devices, const Data &index, void *ready);
// EP8 prefill: each destination owns a disjoint six-slot BF16 mailbox.
struct V41PeerRows {
    void *data[8];
    const uint8_t *packedInput = nullptr;
    const V41PeerBalance *balance = nullptr;
};
bool V41MarlinReturnRows(const Data &input, Data &w1, Data &output,
        Data **weights, int weightsBatch, const Data &index, const Data &score,
        int rank, float limit, const V41PeerRows &peers);
bool V41CombinePeerRows(const Data &index, Data &output, const V41PeerRows &peers, int rank);

struct Mxfp4MarlinRank;
struct Mxfp4MarlinNorm {
    Data &hidden;
    const Data &gamma;
    Data &output;
    float eps;
    FastllmMxfp8Activation next;
    void *feature = nullptr;
    int featureStride = 0;
    bool ready = false;
    void BindOutputs(const Data &input, Data *featureTensor, int featureIndex, int featureCount);
};

// Check all resident shards and reserve rank-local workspace before changing any weights.
std::shared_ptr<Mxfp4MarlinRank> PrepareMxfp4MarlinRank(int device,
        const std::vector<std::vector<Data *>> &layers, int hidden, int experts, int topk);
void PackMxfp4MarlinRank(Mxfp4MarlinRank &rank, const std::vector<std::vector<Data *>> &layers);
struct Mxfp4MarlinRouter {
    Mxfp4MarlinRank *rank;
    Data &ids, &scores;
    const Data &bias;
    int topk;
    bool normalize;
    float scale;

    bool Project(const Data &input, const Data &weight, const Data *hidden,
                 const Data *gamma, float eps) const;
    bool Select(const Data &probabilities) const;
};
struct Mxfp4MarlinSiTU {
    float gateBeta, linearBeta;
};
bool RunMxfp4MarlinTP(Mxfp4MarlinRank &rank, int layer, const Data &input,
        const Data &ids, const Data &scores, Data &activation, Data &output, bool *tpReduced = nullptr,
        Mxfp4MarlinNorm *norm = nullptr, bool routesReady = false, const Mxfp4MarlinSiTU *situ = nullptr,
        bool independentRouteTiles = false);
}
