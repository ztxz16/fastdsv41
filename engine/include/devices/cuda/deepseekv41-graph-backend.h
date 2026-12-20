#pragma once

#include "devices/cuda/fastllm-dsv41-mega.h"
#include "devices/cuda/fastllm-fp8-auxiliary.h"
#include "devices/cuda/fastllm-v41-full-decode.h"

extern "C" bool FastllmCudaDeepSeekV41HcPost(const fastllm::Data &, const fastllm::Data &,
    const fastllm::Data &, const fastllm::Data &, fastllm::Data &);

bool FastllmCudaV41FuseTpFfnInput(const void *previous, void *attention, float *scratch, int rows,
                                 void **producer, void **consumer);

void *FastllmCudaV41ForkVerifyMix(void *source, void *parallelChild, int rows, float *scratch);

namespace fastllm {
    using V41OwnerPacket = FastllmDsv41InputPacket;

    // The driver retains ownership of the prepared expert weights on each rank.
    // Captured graph code shares only the input packet and dispatch contract.
    class V41OwnerExpertLayer {
    public:
        virtual ~V41OwnerExpertLayer() = default;
        virtual V41OwnerPacket InputPacket(int rank, int rows) const = 0;
        virtual void *PackInput(int rank, const void *input, int rows) const = 0;
        virtual void Run(int rank, const void *input, const int32_t *ids, const float *scores,
            const void *residual, const float *post, const float *comb, void *output, int rows,
            void *mixReady, void *packetReady, bool packed, bool routesReady) const = 0;
    };

    struct V41AttentionGraphSchedule {
        bool splitInputMix, projectOutput, shortIndex, overlapHc, forkCompressor, forkIndex;
        bool recordIndexNodes;
        decltype(&FastllmCudaV41FuseTpFfnInput) fuseFfnInput = nullptr;
        decltype(&FastllmCudaV41ForkVerifyMix) forkVerifyMix = nullptr;

        int MixScratchColumns() const;
        void AppendAttentionInput(std::vector<const void *> &children, std::vector<void *> &owned,
            void *input, float *scratch, int rows, bool followsLayer, bool captureDraftInput) const;
        void AppendFfnRouting(std::vector<const void *> &children, std::vector<void *> &owned,
            void *mix, void *router, float *scratch, int rows) const;
    };

    // Optional operations bound once, before capture. A plan stays on its original
    // kernels throughout replay. Register expert packets and output plans as groups.
    struct V41GraphBackend {
        bool CanUseOwnerExperts(int attentionTP, int ranks, int hidden, int topK, bool normalize) const;
        V41AttentionGraphSchedule PlanAttention(bool verifying, int rows, int indexHeads,
                bool tensorParallel, bool hybrid, bool attentionOnly, bool rankLocal) const;

        bool packRoundedIndexKeys = false, compactVerifyHead = false;
        // Global FFN and one local attention verifier per owner (not MegaMoE).
        bool distributedVerify = false;
        bool ParallelSharedExperts(bool single, bool verifying, int rows, int attentionDP) const;
        bool WideVerification(int rows) const {
            return minWideRows > 0 && rows >= minWideRows && rows <= maxWideRows;
        }
        int minWideRows = 0, maxWideRows = 0;
        int maxExpertRowsPerRank = 0;
        decltype(&FastllmCudaV41ForkVerifyMix) forkVerifyMix = nullptr;
        decltype(&FastllmCudaV41FuseTpFfnInput) fuseTpFfnInput = nullptr;
        std::unique_ptr<V41OwnerExpertLayer> (*prepareExperts)(const Data *, const std::vector<int> &) = nullptr;
        decltype(&FastllmCudaTryBlock32Mxfp8Sm103) engramProjection = nullptr;
        decltype(&FastllmCudaV41FuseExpertBoundary) fuseExpertBoundary = nullptr;
        decltype(&FastllmDsv41OwnerPostKernel) ownerPostKernel = nullptr;
        decltype(&FastllmCudaV41PublishDraftFeature) publishDraftFeature = nullptr;
        decltype(&FastllmDsv41PrepareKernel) prepareKernel = nullptr;
        decltype(&FastllmCudaV41PackOutputWeight) packOutputWeight = nullptr;
        decltype(&FastllmCudaV41PlanOutput) planOutput = nullptr;
        decltype(&FastllmCudaV41RunOutput) runOutput = nullptr;
        decltype(&FastllmCudaV41ForkIndexProjections) forkIndexProjections = nullptr;
        decltype(&FastllmCudaV41ComposeEngramForks) composeEngramForks = nullptr;
        decltype(&FastllmCudaV41FlatVerifyExec) flatVerifyExec = nullptr;
    };

    const V41GraphBackend &CudaV41GraphBackend(const std::vector<int> &devices);
    bool CudaV41OwnerVerifyEnabled();
    bool CudaV41DistributedVerify(const std::vector<int> &devices, int attentionDP);
}
