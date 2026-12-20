#include "devices/cuda/deepseekv41-graph-backend.h"
#include "../../../models/deepseekv41_execution.h"
#include "fastllm-cuda.cuh"
#include "fastllm-v41-decode.cuh"
#include "devices/multicuda/fastllm-multicuda.cuh"

bool FastllmCudaV41HasPackedIndexScorer();

namespace fastllm {
#if defined(FASTLLM_ENABLE_MXFP8_LINEAR_SM103) && defined(FASTLLM_ENABLE_DSV41_SM100_MEGA)
    namespace {
        class MegaOwnerExpertLayer final : public V41OwnerExpertLayer {
        public:
            explicit MegaOwnerExpertLayer(std::vector<FastllmDsv41MegaLayer *> layers)
                : layers(std::move(layers)) {}

            V41OwnerPacket InputPacket(int rank, int rows) const override {
                return FastllmDsv41OwnerInputPacket(layers[rank], rows);
            }
            void *PackInput(int rank, const void *input, int rows) const override {
                return FastllmDsv41PackLocalInput(layers[rank], input, rows);
            }
            void Run(int rank, const void *input, const int32_t *ids, const float *scores,
                    const void *residual, const float *post, const float *comb, void *output, int rows,
                    void *mixReady, void *packetReady, bool packed, bool routesReady) const override {
                FastllmDsv41MegaRunLocalPacket(layers[rank], input, ids, scores, residual, post,
                    comb, output, rows, nullptr, mixReady, packetReady, packed, routesReady);
            }
        private:
            std::vector<FastllmDsv41MegaLayer *> layers;
        };

        std::unique_ptr<V41OwnerExpertLayer> PrepareOwnerExperts(const Data *key, const std::vector<int> &devices) {
            auto layers = MultiCudaDsv41SharedLayers(key, devices);
            if (layers.size() != devices.size()) return nullptr;
            return std::make_unique<MegaOwnerExpertLayer>(std::move(layers));
        }
    }
#endif

    bool V41GraphBackend::CanUseOwnerExperts(int attentionTP, int ranks, int hidden, int topK, bool normalize) const {
        return prepareExperts && attentionTP == 1 && ranks == 8 && hidden == 5120 && topK == 6 && normalize &&
            V41EnvFlag("FASTLLM_DSV41_LOCAL_EP_GRAPH");
    }

    bool V41GraphBackend::ParallelSharedExperts(bool single, bool verifying, int rows, int attentionDP) const {
        if (!verifying) return single && rows == 1;
        return (single && rows >= 2 && rows <= 8) || WideVerification(rows) ||
            (distributedVerify && attentionDP == 8 && rows > 8 && rows <= maxWideRows);
    }

    int V41AttentionGraphSchedule::MixScratchColumns() const {
        if (splitInputMix || fuseFfnInput) return 8 * 25;
        return forkVerifyMix ? 25 : 0;
    }

    void V41AttentionGraphSchedule::AppendAttentionInput(std::vector<const void *> &children,
            std::vector<void *> &owned, void *input, float *scratch, int rows,
            bool followsLayer, bool captureDraftInput) const {
        void *replacement = nullptr;
        if (scratch) {
            if (forkVerifyMix && followsLayer) {
                replacement = forkVerifyMix(input, nullptr, rows, scratch);
            } else if (fuseFfnInput && followsLayer && !captureDraftInput) {
                void *producer = nullptr, *consumer = nullptr;
                if (fuseFfnInput(children.back(), input, scratch, rows, &producer, &consumer)) {
                    children.back() = producer;
                    owned.push_back(producer);
                    replacement = consumer;
                }
            }
            if (!replacement && splitInputMix)
                replacement = FastllmCudaV41CloneAttentionMix(input, scratch, rows);
        }
        if (replacement) owned.push_back(replacement);
        children.push_back(replacement ? replacement : input);
    }

    void V41AttentionGraphSchedule::AppendFfnRouting(std::vector<const void *> &children,
            std::vector<void *> &owned, void *mix, void *router, float *scratch, int rows) const {
        if (forkVerifyMix && scratch) {
            if (void *fork = forkVerifyMix(mix, router, rows, scratch)) {
                children.push_back(fork);
                owned.push_back(fork);
                return;
            }
        }
        children.push_back(mix);
        children.push_back(router);
    }

    V41AttentionGraphSchedule V41GraphBackend::PlanAttention(bool verifying, int rows, int indexHeads,
            bool tensorParallel, bool hybrid, bool attentionOnly, bool rankLocal) const {
        V41AttentionGraphSchedule plan{};
        const bool localExperts = rankLocal && forkIndexProjections && V41EnvFlag("FASTLLM_DSV41_LOCAL_EP_GRAPH");
        const bool sourceForkShape = !verifying || rows == 6;
        plan.splitInputMix = (verifying && tensorParallel && !hybrid && rows <= 8) ||
            (localExperts && rows == 1 && !V41EnvFlag("FASTLLM_DSV41_DISABLE_SPLIT_ATTENTION_MIX"));
        if (verifying && tensorParallel && !hybrid && !attentionOnly) {
            if (rows > 8 && rows <= 32) plan.fuseFfnInput = fuseTpFfnInput;
            if (WideVerification(rows)) plan.forkVerifyMix = forkVerifyMix;
        }
        plan.projectOutput = planOutput && sourceForkShape && V41EnvFlag("FASTLLM_DSV41_MLA_OUTPUT");
        plan.shortIndex = attentionOnly && sourceForkShape && V41EnvFlag("FASTLLM_DSV41_SHORT_INDEX");
        plan.overlapHc = localExperts && (!verifying || rows <= 8) &&
            FastllmV41HcEnabledAtRows("FASTLLM_DSV41_HC_OVERLAP", rows);
        // Record frontiers only when a registered graph rewrite can consume them.
        plan.forkCompressor = plan.overlapHc && plan.shortIndex && rows <= 16 &&
            V41EnvFlag("FASTLLM_DSV41_FORK_COMPRESSOR");
        plan.recordIndexNodes = plan.overlapHc && plan.shortIndex && (rows == 6 || rows >= 16) &&
            V41EnvFlag("FASTLLM_DSV41_INDEX_PROJECTIONS");
        plan.forkIndex = plan.recordIndexNodes && verifying && rows == 6 && indexHeads == 32;
        return plan;
    }

    const V41GraphBackend &CudaV41GraphBackend(const std::vector<int> &devices) {
        static const V41GraphBackend generic;
        if (devices.empty()) return generic;
        // Cache the common architecture. This query is also used to choose
        // the persistent index layout before writing a request's first rows.
        static thread_local std::vector<int> checked;
        static thread_local int arch;
        if (checked != devices) {
            const int previous = FastllmCudaGetDevice();
            FastllmCudaSetDevice(devices.front());
            arch = FastllmCudaRuntimeArch();
            for (size_t i = 1; i < devices.size(); ++i) {
                FastllmCudaSetDevice(devices[i]);
                if (FastllmCudaRuntimeArch() != arch) { arch = 0; break; }
            }
            FastllmCudaSetDevice(previous);
            checked = devices;
        }
        if (arch == 120) {
            static const V41GraphBackend sm120 = [] {
                V41GraphBackend ops;
                ops.packRoundedIndexKeys = FastllmCudaV41HasPackedIndexScorer();
                ops.compactVerifyHead = true;
                ops.distributedVerify = true;
                ops.minWideRows = 33;
                ops.maxWideRows = kV41Sm120SharedExpertRows;
                ops.fuseTpFfnInput = &FastllmCudaV41FuseTpFfnInput;
                ops.forkVerifyMix = &FastllmCudaV41ForkVerifyMix;
                return ops;
            }();
            return sm120;
        }
#ifdef FASTLLM_ENABLE_MXFP8_LINEAR_SM103
        if (arch != 103) return generic;
        static const V41GraphBackend sm103 = [] {
            V41GraphBackend ops;
#ifdef FASTLLM_ENABLE_DSV41_SM100_MEGA
            ops.maxExpertRowsPerRank = FastllmDsv41MegaMaxRows / 8;
            ops.prepareExperts = &PrepareOwnerExperts;
#endif
            ops.engramProjection = &FastllmCudaTryBlock32Mxfp8Sm103;
            ops.fuseExpertBoundary = &FastllmCudaV41FuseExpertBoundary;
            ops.publishDraftFeature = &FastllmCudaV41PublishDraftFeature;
            ops.packOutputWeight = &FastllmCudaV41PackOutputWeight;
            ops.planOutput = &FastllmCudaV41PlanOutput;
            ops.runOutput = &FastllmCudaV41RunOutput;
            ops.forkIndexProjections = &FastllmCudaV41ForkIndexProjections;
            ops.composeEngramForks = &FastllmCudaV41ComposeEngramForks;
            ops.flatVerifyExec = &FastllmCudaV41FlatVerifyExec;
#ifdef FASTLLM_ENABLE_DSV41_SM100_MEGA
            ops.ownerPostKernel = &FastllmDsv41OwnerPostKernel;
            ops.prepareKernel = &FastllmDsv41PrepareKernel;
#endif
            return ops;
        }();
        return sm103;
#else
        return generic;
#endif
    }

    bool CudaV41DistributedVerify(const std::vector<int> &devices, int attentionDP) {
        return attentionDP == 8 && devices.size() == 8 && CudaV41GraphBackend(devices).distributedVerify &&
            !V41EnvFlag("FASTLLM_DSV41_REFERENCE_MATH");
    }

    bool CudaV41OwnerVerifyEnabled() {
#if defined(FASTLLM_ENABLE_MXFP8_LINEAR_SM103) && defined(FASTLLM_ENABLE_DSV41_SM100_MEGA)
        return V41EnvFlag("FASTLLM_DSV41_LOCAL_EP_GRAPH") && !V41EnvFlag("FASTLLM_DSV41_REFERENCE_MATH") &&
            FastllmCudaRuntimeArch() == 103;
#else
        return false;
#endif
    }
}
