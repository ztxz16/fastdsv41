#include "dsv41_io.h"
// CPU/NUMA experts: overlap, GPU cache, dynamic routing and host staging.
// Pure GPU deployments never enter this backend.
#include "deepseekv41_execution.h"
#include "deepseekv41_hybrid.h"
#include "baseblock.h"
#include "utils.h"
#include "moe_cache_config.h"
#include "utils/hybrid_parallel.h"
#include "devices/cpu/deepseekv41-reference-math.h"
#include "devices/disk/diskdevice.h"
#include <chrono>
#include <exception>
#ifdef USE_CUDA
#include "fastllm-cuda.cuh"
#include "devices/cuda/fastllm-cuda-device-scope.h"
#include "devices/cuda/fastllm-cuda-graph-workspace.h"
#include "devices/cuda/fastllm-cuda-moe-policy.h"
#include "devices/cuda/fastllm-moe-exchange.h"
#include "devices/cuda/fastllm-cuda-hybrid-prefill.h"
#include "devices/cuda/fastllm-v41-full-decode.h"
#include "devices/multicuda/fastllm-multicuda.cuh"
#endif

namespace fastllm {
    static bool UsesHostMoe(const std::string &device) {
        return V41DeviceSpecUsesType(device, "numa") || device == "cpu";
    }

#ifdef USE_CUDA
    DeepSeekV41HybridWorkspace::RemoteMoeWorkspace::~RemoteMoeWorkspace() {
        const int original = FastllmCudaGetDevice();
        if (source >= 0) FastllmCudaSyncDevice(source);
        if (device >= 0) FastllmCudaSyncDevice(device);
        if (ready) FastllmCudaEventDestroy(ready);
        if (done) FastllmCudaEventDestroy(done);
        FastllmCudaSetDevice(original);
    }
#endif

    DeepSeekV41DecodeWorkspace::DeepSeekV41DecodeWorkspace() = default;
    DeepSeekV41DecodeWorkspace::~DeepSeekV41DecodeWorkspace() = default;

    size_t DeepSeekV41Model::PrefillLoanBytes(int tokens) const {
        const size_t width = size_t(num_attention_heads) * head_dim_full;
        return size_t(std::max(0, tokens)) * (4 * (size_t(hc_mult) * embed_dim + width) + 12ull * embed_dim);
    }

    void DeepSeekV41Model::Prepare() {
#if defined(USE_CUDA) && defined(USE_NUMAS) && !defined(USE_ROCM)
        const bool direct = PendingBlock32Load();
        const bool tp = PendingTp3HostLayers() || (!deferredEngram.empty() &&
            dsv41::loadOptions().exchangeBudget && v41DsparkTpDevices.size() == 2);
        if ((direct || tp) && CanMountHybridExchange() && FastllmCudaMoeCacheRequested()) {
            ApplyDeviceMap(deviceMap, 1, block_cnt);
            PrepareForwardWeights();
            WarmupNumaMoeWeights();
            // Register caches without starting a decode admission step.
            HybridMoeDecodeStep step;
            BeginHybridMoeStep(step, tp, true, tp ? 1 : 2, false);
            if (direct && !tp)
                FinishBlock32Load(weights, v41DsparkMoeWeights, PrefillLoanBytes(GetChunkedPrefillSize()));
            else MountHybridExchange();
        }
#endif
        if (deferredEngram.empty()) return;
        // Even if placement was unsupported, finish every read before
        // warmup. There is no file-backed lookup or lazy I/O during serving.
        for (const auto &read : deferredEngram) read();
        deferredEngram.clear();
        printf("[Fastllm] DeepSeek-V4.1: engram tables ready.\n");
    }

    bool DeepSeekV41Model::CanMountHybridExchange() const {
#if defined(USE_CUDA) && defined(USE_NUMAS) && !defined(USE_ROCM)
        const bool draftOnly = maxBatch > 1 && v41DsparkEnabled && draftPlacement == DraftPlacement::Resident &&
            dsv41::loadOptions().exchangeLimit < INT_MAX && v41DsparkTpDevices.empty() &&
            V41DeviceMapCudaDeviceCount(deviceMap) == 1;
        return executionMode == ExecutionMode::Hybrid && v41AttentionDP == 1 && (maxBatch == 1 || draftOnly) &&
            dsv41::loadOptions().exchangeLimit > 0 && V41DeviceMapUsesCuda(deviceMap) &&
            NumasMoeGpuPrefillEnabled() && GetCudaSharedExpert() && !V41ReferenceMathEnabled() &&
            !std::getenv("FASTLLM_DSV41_DUMP_DIR");
#else
        return false;
#endif
    }

    void DeepSeekV41Model::MountHybridExchange() {
#if defined(USE_CUDA) && defined(USE_NUMAS) && !defined(USE_ROCM)
        if (!moeExpertCacheAttempted || !CanMountHybridExchange()) return;
        // Never retire a mutable target home across concurrent requests.
        // MountBlock32Exchange also requires a complete, fixed draft cache.
        if (maxBatch > 1) {
            MountBlock32Exchange(v41DsparkMoeWeights, 0, true);
            return;
        }
        // Match the registration order in BeginHybridMoeStep. Layers already
        // resident on CUDA have no cache keys and no host homes to retire.
        std::vector<std::vector<Data *>> host;
        for (int layer = 0; layer < block_cnt; ++layer)
            if (UsesHostMoe(SelectMoeDeviceForLayer(layer))) host.push_back(weights.at(layer));
        const int tokens = GetChunkedPrefillSize();
        if (PendingTp3HostLayers()) {
            FinishBlock32Load(host, v41DsparkMoeWeights, PrefillLoanBytes(tokens));
            return;
        }
        auto loanBytes = [&]() -> size_t {
            const size_t fallback = PrefillLoanBytes(tokens);
            if (!dsv41::loadOptions().exchangeBudget) return fallback;
            const size_t hcWidth = size_t(embed_dim) * hc_mult;
            if (!V41TpPrefillNeedsLoan(tokens, hcWidth)) return 0; // Upload ring only.
            if (decoderSwaTailLayer <= 0 || decoderSwaTailLayer >= block_cnt ||
                deviceMap.size() != 1 || v41DsparkTpDevices.size() != 2)
                return fallback;

            // Early mount precedes the first multicuda op; use the configured split.
            std::map<int, int> ratios;
            auto devices = ParseDeviceIds(deviceMap.begin()->first, "multicuda", ratios);
            auto q = weight.weight.find("layers.0.attn.wq_b.weight");
            if (devices != v41DsparkTpDevices || q == weight.weight.end() ||
                q->second.dims.size() != 2 || q->second.dims[0] != num_attention_heads * head_dim_full)
                return fallback;
            for (int device : devices) ratios.try_emplace(device, 1);
            auto channels = BuildMultiCudaRowSplitScheme(q->second, devices, ratios);
            // Mount reserves the same number of slots on both ranks.
            size_t largest = 0;
            for (int device : devices) {
                const size_t need = V41TpPrefillLoanBytes(tokens, hcWidth, head_dim_full, channels[device]);
                if (!need) return fallback;
                largest = std::max(largest, need);
            }
            return largest;
        };
        MountBlock32Exchange(host, loanBytes(), false);
        if (v41DsparkEnabled) MountBlock32Exchange(v41DsparkMoeWeights, 0, true);
#endif
    }

    void DeepSeekV41Model::ReleaseReplicatedSources() {
#if defined(USE_CUDA) && defined(USE_NUMAS) && !defined(USE_ROCM)
        if (!dsv41::loadOptions().exchangeBudget || v41DsparkTpDevices.size() != 2 ||
            !CanMountHybridExchange()) return;
        // A sealed TP deployment has a fixed device map. Release the owned
        // host source only after every rank has finished its independent copy.
        CudaDeviceScope restore;
        for (int device : v41DsparkTpDevices) FastllmCudaSyncDevice(device);
        for (auto &entry : weight.weight) {
            auto &w = entry.second;
            if (!w.cpuData || w.cudaData || w.dims.size() != 2 || !w.multiDeviceData ||
                !w.IsTensorParallelReplicated() || w.cudaDataBorrowed || w.isDiskWeight ||
                entry.first.compare(0, 7, "layers.") || !w.isModelWeight || w.isFake ||
                w.lockInCPU || w.isPinned || w.mapFile || w.IsRepacked || !w.numasData.empty() ||
                (w.dataType != FP8_E4M3 && w.dataType != FLOAT32 && w.dataType != BFLOAT16) ||
                w.multiDeviceDatas.size() != v41DsparkTpDevices.size()) continue;
            bool complete = true;
            for (int device : v41DsparkTpDevices) {
                auto it = w.multiDeviceDatas.find(device);
                const auto *shard = it == w.multiDeviceDatas.end() ? nullptr : it->second;
                complete &= shard && shard->cudaData && !shard->isFake && !shard->cudaDataBorrowed &&
                    shard->dims == w.dims && shard->dataType == w.dataType &&
                    shard->expansionBytes >= w.GetBytes();
            }
            if (!complete) continue;
            delete[] w.cpuData;
            w.cpuData = nullptr;
        }
#endif
    }

    void DeepSeekV41Model::OnAutoWarmupFinished() {
        if (std::uncaught_exceptions()) return;
        PrepareServingMemory();
        MountHybridExchange();
        BindKvLoans();
        ReleaseReplicatedSources();
        if (executionMode != ExecutionMode::Hybrid || !GetMoeCpuCacheBytes()) return;
        // Wait until temporary warmup tensors have been released before
        // filling RAM. Preloading during weight conversion raises its peak.
        const auto started = std::chrono::steady_clock::now();
        const uint64_t bytes = PreloadDiskMoeCache(weights);
        if (bytes) {
            const double seconds = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - started).count();
            printf("[Fastllm] Disk MoE RAM preload: %.2f GiB in %.3f s (budget %.2f GiB).\n",
                bytes / double(1ULL << 30), seconds, GetMoeCpuCacheBytes() / double(1ULL << 30));
            fflush(stdout);
        }
    }

    void DeepSeekV41Model::BeginHybridMoeStep(
            HybridMoeDecodeStep &step, bool tp, bool single, int seqlen, bool verifying, int firstLayer, int endLayer) {
#if defined(USE_CUDA) && defined(USE_NUMAS) && !defined(USE_ROCM)
        const bool streamGGUF = !tp && weights[0][2]->dataType == DATA_GGUF_FORMAT;
        bool cpuHost = false;
        if (!moeExpertCacheAttempted) {
            for (int layer = 0; layer < block_cnt && !cpuHost; ++layer)
                cpuHost = SelectMoeDeviceForLayer(layer) == "cpu";
        }
        if ((FastllmCudaMoeCacheRequested() || streamGGUF || cpuHost) && !moeExpertCacheAttempted) {
            moeExpertCacheAttempted = true;
            std::vector<int> tpOwners;
            if (tp) {
                tpOwners = ((Executor *)GetExecutor())->GetDeviceIds("multicuda");
                if (tpOwners.size() < 2) {
                    std::map<int, int> ratios;
                    FastllmGetMulticudaDeviceAndRatio(tpOwners, ratios, true);
                }
            }
            std::vector<CudaPrefillStage> stages;
            if (!tp && BuildCudaPrefillStages(deviceMap, block_cnt, stages))
                for (const auto &stage : stages) hybridMoeDevices.push_back(stage.device);
            hybridMoeStageOwned = !tp && stages.size() > 1 && GetFastllmEnv().cudaGraph;
            bool supported = !V41ReferenceMathEnabled() && GetCudaSharedExpert();
            std::vector<std::vector<Data *>> routedWeights = weights;
            std::vector<std::vector<Data *>> draftWeights;
            if (v41DsparkEnabled) {
                DsparkBuildMoeWeights();
                draftWeights = v41DsparkMoeWeights;
                for (int stage = 0; stage < int(draftWeights.size()); ++stage) {
                    const int layer = std::max(0, block_cnt - v41DsparkLayers + stage);
                    const std::string pre = "mtp." + std::to_string(stage) + ".ffn";
                    const auto &table = draftWeights[stage];
                    if (table.size() < 4 || table.size() % 2 || !table[2] || !table[3] ||
                        !UsesHostMoe(SelectSpecialWeightDevice(pre + ".experts.0.gateup.weight", layer)) ||
                        (!MoeHasNativeFp32Output(table[2], HybridMoeMath::DeepSeekV41) &&
                         !quantizedLinearNames.count(pre + ".experts.0.w1.weight"))) {
                        draftWeights.clear(); break;
                    }
                }
            }
            auto payload = [](const std::vector<std::vector<Data *>> &tables) {
                uint64_t bytes = 0;
                for (const auto &table : tables) for (size_t i = 2; i < table.size(); ++i)
                    if (table[i]) bytes += table[i]->GetBytes();
                return bytes;
            };
            const uint64_t mainBytes = payload(routedWeights), draftBytes = payload(draftWeights);
            double draftFraction = draftBytes ? double(draftBytes) / (mainBytes + draftBytes) : 0;
            const bool preferResident = draftPlacement == DraftPlacement::PreferResident;
            const bool resident = draftPlacement == DraftPlacement::Resident || preferResident;
            if (resident && draftWeights.empty()) {
                for (int stage = 0; stage < int(v41DsparkMoeWeights.size()); ++stage)
                    AssertInFastLLM(!UsesHostMoe(SelectSpecialWeightDevice("mtp." + std::to_string(stage) +
                        ".ffn.experts.0.gateup.weight", std::max(0, block_cnt - v41DsparkLayers + stage))),
                        "resident draft requires all host draft stages to support the native expert cache");
            }
            const auto draftType = draftBytes ? draftWeights[0][2]->dataType : DATA_AUTO_SOURCE;
            const uint64_t record = draftBytes ? draftWeights[0][2]->GetBytes() + draftWeights[0][3]->GetBytes() : 0;
            // The draft has its own cache group. A mixed GGUF trunk does
            // not need to match its native block32 draft's storage.
            const bool external = weight.dicts.count("dspark_external_gguf");
            bool compatible = weights[0][2]->dataType == draftType;
            if (external) {
                compatible = supported && maxBatch == 1 && draftType == NVFP4_BLOCK_32_E8M0;
                for (const auto &table : draftWeights)
                    for (size_t i = 2; compatible && i < table.size(); ++i)
                        compatible = table[i] && table[i]->dataType == draftType;
            }
            // External block32 drafts can use the native expert cache without
            // SM120 projections. On SM7x use it only for single-GPU hybrid.
            const int arch = (preferResident || draftPlacement == DraftPlacement::Auto) && draftBytes &&
                (!tp || external) ? FastllmCudaRuntimeArch() : 0;
            // On single-GPU Volta, a fully resident draft can crowd out
            // nearly the entire verifier cache. Keep explicit reservations.
            const bool shareNative = preferResident && arch == 70 && !tp && !external && supported &&
                compatible && draftType == NVFP4_BLOCK_32_E8M0 && record && record % 128 == 0 &&
                FastllmCudaGetDeviceCount() == 1 && draftBytes > GetMoeCudaCacheDeviceBytes(0) / 2;
            const bool automaticDraft = draftPlacement == DraftPlacement::Auto || shareNative;
            const bool sm7x = arch == 70 || arch == 75;
            const bool legacyDraft = shareNative || (external && ((sm7x && !tp) || (arch >= 80 && arch < 90)));
            const bool nativeDraft = draftType == NVFP4_BLOCK_32_E8M0 &&
                (arch == 120 || legacyDraft);
            // An imported block32 draft is separate from the mixed GGUF
            // target. DSpark executes on the root, so charge only that rank.
            // Leave the proportional fallback for small or incompatible maps.
            bool fullDraft = resident && !shareNative && draftBytes;
            if (automaticDraft && external && compatible && nativeDraft && tp &&
                tpOwners.size() > 1 && tpOwners == v41DsparkTpDevices &&
                std::is_sorted(tpOwners.begin(), tpOwners.end())) {
                const uint64_t limit = GetMoeCudaCacheDeviceBytes(tpOwners.front()) / 3;
                fullDraft = record && draftBytes <= limit && record <= limit - draftBytes;
            }
            std::map<int, uint64_t> mainBudgets, draftBudgets;
            int draftDevice = -1;
            if (fullDraft) {
                AssertInFastLLM(!tp || std::is_sorted(v41DsparkTpDevices.begin(), v41DsparkTpDevices.end()),
                    "resident draft requires ascending TP CUDA ordinals; select physical GPU order with CUDA_VISIBLE_DEVICES");
                AssertInFastLLM(supported && (!tp || !v41DsparkTpDevices.empty()) &&
                    draftWeights[0][2]->dataType == NVFP4_BLOCK_32_E8M0,
                    "resident draft requires DeepSeek-V4.1 MXFP4 DSpark experts on CUDA");
                // DSpark runs its host-backed experts on the TP root, while
                // PP places the draft after the final target stage.
                draftDevice = tp ? v41DsparkTpDevices.front() :
                    stages.empty() ? FastllmCudaGetDevice() : stages.back().device;
            } else if (automaticDraft && supported && compatible && draftType == EXL3 &&
                       maxBatch == 1 && record && record % 128 == 0 &&
                       (tp ? tpOwners.size() == 2 && tpOwners == v41DsparkTpDevices :
                             stages.size() == 2 && hybridMoeStageOwned)) {
                // EXL3 keeps the draft local even with a TP head. Reserve only
                // complete, uniform records and leave at least 1/4 for target.
                // Under pressure the backend can still admit a partial table.
                const int owner = tp ? tpOwners.front() : stages.back().device;
                const uint64_t budget = GetMoeCudaCacheDeviceBytes(owner);
                const auto uniform = [record](const auto &table) {
                    for (size_t i = 2; i < table.size(); i += 2) {
                        auto *gu = table[i], *down = table[i + 1];
                        if (!gu || !down || gu->dataType != EXL3 || down->dataType != EXL3 ||
                            gu->GetBytes() + down->GetBytes() != record) return false;
                    }
                    return true;
                };
                if (draftBytes <= budget - budget / 4 &&
                    std::all_of(draftWeights.begin(), draftWeights.end(), uniform)) draftDevice = owner;
            }
            if (draftDevice >= 0) {
                const uint64_t reserve = fullDraft ? draftBytes + record : draftBytes;
                AssertInFastLLM(GetMoeCudaCacheDeviceBytes(draftDevice) >= reserve,
                    "resident draft: draft GPU cache budget is too small; increase --cache");
                for (int device = 0; device < FastllmCudaGetDeviceCount(); ++device) {
                    draftBudgets[device] = device == draftDevice ? reserve : 0;
                    mainBudgets[device] = GetMoeCudaCacheDeviceBytes(device) - draftBudgets[device];
                }
                // A resident TP draft takes slots only on the root. Divide
                // uniform host layers by the remaining target cache capacity.
                bool uniform = tpOwners.size() == 2 && block_cnt > 1 && tpOwners == v41DsparkTpDevices &&
                    weights.size() >= size_t(block_cnt);
                for (int i = 0; uniform && i < block_cnt; ++i) {
                    const auto &table = weights[i];
                    uniform = UsesHostMoe(SelectMoeDeviceForLayer(i)) && table.size() >= 4 && table[2] && table[3] &&
                        table[2]->dataType == draftType && table[3]->dataType == draftType &&
                        table[2]->dims == weights.front()[2]->dims && table[3]->dims == weights.front()[3]->dims;
                }
                if (uniform) {
                    const double left = mainBudgets.at(tpOwners[0]), right = mainBudgets.at(tpOwners[1]);
                    if (left > 0 && right > 0)
                        hybridMoeTpSplit = std::clamp(int(block_cnt * left / (left + right) + 0.5), 1, block_cnt - 1);
                }
            }
            if (fullDraft) {
                // Explicit byte reservations replace payload-proportional sharing.
                draftFraction = 1.0;
                printf("[Fastllm] DSpark full GPU residency: device %d, %.3f GiB reserved within the expert cache budget.\n",
                    draftDevice, draftBudgets.at(draftDevice) / double(1ULL << 30));
            }
            if (automaticDraft && !tp && FastllmCudaGetDeviceCount() == 1 && draftBytes && compatible &&
                (draftType == EXL3 || nativeDraft)) {
                const uint64_t budget = GetMoeCudaCacheDeviceBytes(0);
                // Avoid borrowing a full record just to round a fraction.
                // Aligned block32 records have no scale or padding overhead.
                if (legacyDraft && record && record % 128 == 0) {
                    // Keep two thirds for verification. Below the full-residency
                    // threshold, seed the hot set with up to two draft windows
                    // instead of splitting purely by total model size.
                    const uint64_t routes = uint64_t(v41DsparkBlockSize + 1) * v41DsparkTopk * draftWeights.size();
                    const uint64_t hot = std::min(2 * routes, budget / (shareNative ? 4 : 8) / record) * record;
                    // SM7x uses the fixed hybrid draft graph. Buying the
                    // entire draft at the expense of verifier hits costs more
                    // than the saved draft misses; keep its hot set instead.
                    const uint64_t reserve = !sm7x && draftBytes <= budget / 3 ? draftBytes :
                        std::min(draftBytes, std::max(uint64_t(budget * draftFraction), hot));
                    if (budget && reserve) {
                        draftBudgets[0] = reserve;
                        mainBudgets[0] = budget - reserve;
                        draftFraction = double(reserve) / budget;
                    }
                } else {
                    // Keep one record of slack when rounding fractional budgets.
                    const uint64_t limit = budget / (external ? 3 : 4);
                    if (budget && draftBytes <= limit && record <= limit - draftBytes)
                        draftFraction = double(draftBytes + record) / budget;
                }
            }
            HybridMoeCachePlan cache(HybridMoeMath::DeepSeekV41, swiglu_limit,
                fullDraft ? 1.0 : 1.0 - draftFraction);
            for (int layer = 0; layer < block_cnt; ++layer) {
                const auto device = SelectMoeDeviceForLayer(layer);
                // GPU-resident layers are not members of the host cache.
                if (!UsesHostMoe(device)) continue;
                supported &= MoeHasNativeFp32Output(weights[layer][2], HybridMoeMath::DeepSeekV41) ||
                    quantizedLinearNames.count("layers." + std::to_string(layer) + ".ffn.experts.0.w1.weight");
                routedWeights[layer][0] = routedWeights[layer][1] = nullptr;
                int owner = tpOwners.empty() ? -1 : tpOwners[HybridMoeOwner(layer, tpOwners.size())];
                if (hybridMoeStageOwned || (!tp && stages.size() > 1 &&
                        weights[layer][2]->dataType == NVFP4_BLOCK_32_E8M0))
                    for (const auto &stage : stages)
                        if (layer >= stage.firstLayer && layer < stage.endLayer) owner = stage.device;
                cache.Add(routedWeights[layer], device, owner);
            }
            if (supported && cpuHost) WarmupNumaMoeWeights(true);
            if (!supported || !cache.Prepare(
                    [this] { WarmupNumaMoeWeights(true); }, streamGGUF, mainBudgets, false)) {
                fprintf(stderr, "[Fastllm] V4.1 expert cache requires a supported host weight backend, "
                    "CUDA shared experts and ordinary math; using the configured backend.\n");
            }
            if (supported && !draftWeights.empty()) {
                HybridMoeCachePlan draftCache(HybridMoeMath::DeepSeekV41, swiglu_limit, draftFraction);
                const int owner = draftDevice < 0 && !tpOwners.empty() ? tpOwners.front() : draftDevice;
                for (size_t stage = 0; stage < draftWeights.size(); ++stage) {
                    auto &table = draftWeights[stage];
                    table[0] = table[1] = nullptr;
                    draftCache.Add(table, SelectSpecialWeightDevice("mtp." + std::to_string(stage) +
                        ".ffn.experts.0.gateup.weight", std::max(0, block_cnt - v41DsparkLayers + int(stage))), owner);
                }
                if (!draftCache.Prepare([this] { WarmupNumaMoeWeights(true); }, false, draftBudgets, fullDraft)) {
                    AssertInFastLLM(!fullDraft, "resident draft: complete draft expert cache preparation failed");
                    fprintf(stderr, "[Fastllm] DSpark expert cache unavailable; retaining host fallback.\n");
                }
            }
        }
        // A complete decode step spans every layer. Admission runs afterward,
        // outside graph capture, while the attention/shared segments retain
        // their stable graph-owned tensors. Unsupported layouts retain NUMA.
        // Native cache requests (including --auto) enable admission directly.
        // The cache adapter decides whether its registered layout supports a
        // policy scope. Decode/verification orchestration is format-independent.
        const bool cachedVerify = verifying;
        const bool cachedDecodeBatch = !single && seqlen > 1;
        if (!tp && ((single && seqlen == 1) || cachedVerify || cachedDecodeBatch) &&
            FastllmCudaMoeCacheRequested() &&
            !V41ReferenceMathEnabled() && GetCudaSharedExpert() &&
            std::getenv("FASTLLM_DSV41_DUMP_DIR") == nullptr &&
            (this->deviceMap.empty() || V41DeviceMapUsesCuda(this->deviceMap)) &&
            (firstLayer >= 0 || streamGGUF || V41DeviceMapCudaDeviceCount(this->deviceMap) <= 1)) {
            // A fixed cache budget may let auto keep initial layers fully
            // resident. Start the shared scope from its first host table;
            // a GPU-only first layer is not registered with the host cache.
            int first = std::max(0, firstLayer);
            const int end = endLayer < 0 ? block_cnt : endLayer;
            while (first < end && !UsesHostMoe(SelectMoeDeviceForLayer(first))) ++first;
            // Only one serialized, memory-backed target can use the idle arena.
            if (first < end && streamGGUF && single && maxBatch == 1 && v41AttentionDP == 1 &&
                firstLayer < 0 && hybridMoeDevices.size() <= 1 && !GetMoeCpuCacheBytes() &&
                V41DeviceMapCudaDeviceCount(this->deviceMap) <= 1) {
                FastllmCudaBorrowMoeReservation(weights[first][2]);
            }
            if (first < end)
                step.Begin(weights[first].data(), (int)weights[first].size(), num_experts_per_tok,
                    streamGGUF && !hybridMoeStageOwned ? &hybridMoeDevices : nullptr);
        }
#endif
    }

#if defined(USE_CUDA) && defined(USE_NUMAS) && !defined(USE_ROCM)
    // Only borrow a compact rank-local payload. TP roots can be metadata-only
    // and must never be moved by a host expert operator.
    static Data *V41PrefillReplica(Data &root, int device) {
        if (!root.multiDeviceData || !root.IsTensorParallelReplicated()) return nullptr;
        auto it = root.multiDeviceDatas.find(device);
        if (it == root.multiDeviceDatas.end()) return nullptr;
        Data *local = it->second;
        if (!local || local->multiDeviceData || local->dataDevice != DataDevice::CUDA ||
            !local->cudaData || local->dataType != root.dataType || local->dims != root.dims ||
            local->dims.size() != 2 || local->strides.size() != 2 || local->strides[1] != 1 ||
            local->strides[0] != local->dims[1] || GetPointerDeviceId(local->cudaData) != device)
            return nullptr;
        return local;
    }
#endif

    bool DeepSeekV41Model::RunHybridMoe(DeepSeekV41MoeContext &ctx, HybridMoeDecodeStep *step) {
        auto *ws = &ctx.workspace;
        auto &moeWeights = ctx.moeWeights;
#ifdef USE_NUMAS
        HostMoePlacementScope placement(moeWeights.size() > 2 ? moeWeights[2] : nullptr);
#endif
        const auto &tpDevices = ctx.tpDevices;
        const int layer = ctx.layer, seqlen = ctx.seqlen, dim = embed_dim;
        const bool tp = ctx.tp, single = ctx.single, dsparkVerify = ctx.dsparkVerify;
        const bool graphActive = ctx.graphActive, dumpDebug = ctx.dumpDebug;
        const bool hasSharedExpertOut = ctx.hasSharedExpertOut;
#if defined(USE_CUDA) && !defined(USE_ROCM)
        FastllmCudaMoeRouteScope routeScope(dsparkVerify ? FastllmMoeRoutePhase::Verify :
            seqlen > 1 ? FastllmMoeRoutePhase::SmallPrefill : FastllmMoeRoutePhase::Decode);
#endif
        const auto &runSharedSegment = ctx.runSharedSegment;
        const std::string pre = "layers." + std::to_string(layer);
        Data &ffnInput = ws->ffnInput;
        Data &ffnOut = tp && V41DeviceSpecUsesType(SelectMoeDeviceForLayer(layer), "multicuda")
            ? ws->residentFfnOut : ws->ffnOut;
        Data &expertIndex = ws->expertIndex, &expertScore = ws->expertScore;
        Data &sharedExpertOut = ws->sharedExpertOut;
        Data &cpuMoeInput = ws->cpuMoeInput, &cpuMoeIndex = ws->cpuMoeIndex, &cpuMoeScore = ws->cpuMoeScore;
        Data &w1 = ws->w1, &w2 = ws->w2, &w3 = ws->w3;
        Data &tempInput = ws->tempInput, &tempOutput = ws->tempOutput;
        Data &moeInputTemp = ws->moeInputTemp, &moeOutputTemp = ws->moeOutputTemp;
        std::unique_ptr<HybridMoePipelineGuard> pipelineGuard;
        if (ctx.pipelineHostExperts) {
            pipelineGuard.reset(new HybridMoePipelineGuard(ffnInput,
                SelectMoeDeviceForLayer(layer), ctx.pipelineHostExperts, ctx.pipelineFirstLayer));
        }
#if defined(USE_CUDA) && defined(USE_NUMAS) && !defined(USE_ROCM)
        const std::vector<int> stageDevice{FastllmCudaGetDevice()};
        std::optional<NumasMoeCudaAssistScope> stageAssist;
        if (ctx.pipelineHostExperts)
            stageAssist.emplace(&stageDevice);
#endif
        // Copy CPU expert inputs before launching the shared expert. A
        // device-to-host copy after that launch would wait for all shared
        // GPU work, serializing the two otherwise independent branches.
        bool overlapShared = false;
#ifdef USE_CUDA
        const std::string overlapMoeDevice = this->SelectMoeDeviceForLayer(layer);
        overlapShared = hasSharedExpertOut &&
            !V41EnvFlag("FASTLLM_DSV41_DISABLE_SHARED_OVERLAP") &&
            ((overlapMoeDevice == "cpu" && !moeWeights[2]->hostMoeUnbound) ||
             (!tp && single && seqlen <= 8 && V41DeviceSpecUsesType(overlapMoeDevice, "disk")) ||
             (UsesHostMoe(overlapMoeDevice) &&
              (tp || (single && seqlen == 1 && !FastllmCudaMoeCacheRequested()))));
#endif
        bool tpPrefill = false;
        Data *prefillInput = nullptr, *prefillIndex = nullptr, *prefillScore = nullptr;
        bool tpCacheHandled = false;
        bool singleCacheHandled = false;
#if defined(USE_CUDA) && defined(USE_NUMAS) && !defined(USE_ROCM)
        // Avoid copying the TP payload to the host before NUMA dispatch.
        // Stage the host copy once and let each worker use its own synchronized
        // replica. Reduce on the layer's decode cache owner.
        const bool tpEagerPrefill = tp && single && tpDevices.size() > 1 && !graphActive && !dsparkVerify &&
            !dumpDebug && !ctx.pipelineHostExperts && hasSharedExpertOut && moeWeights.size() >= 4 && moeWeights[2];
        if (tpEagerPrefill && seqlen >= kNumasMoeGpuPrefillMinRows && ffnInput.dataType == BFLOAT16 &&
            moeWeights[2]->dataType == NVFP4_BLOCK_32_E8M0 &&
            V41DeviceSpecUsesType(overlapMoeDevice, "numa") && !V41ReferenceMathEnabled() &&
            NumasMoeGpuPrefillEnabled() && !GetFastllmEnv().cudaSync) {
            const int owner = tpDevices[HybridMoeOwner(layer, tpDevices.size())];
            prefillInput = V41PrefillReplica(ffnInput, owner);
            prefillIndex = V41PrefillReplica(expertIndex, owner);
            prefillScore = V41PrefillReplica(expertScore, owner);
            tpPrefill = prefillInput && prefillIndex && prefillScore;
            if (tpPrefill) {
                overlapShared = false;
                stageAssist.emplace(nullptr, &ffnInput);
            }
        }
        // Ordinary cached decode and verification borrow the other PP devices
        // between graph segments. Keep DSpark scalar steps on their existing
        // path so scalar cache history does not bias verify's scheduler.
        // Concurrent prefill retains exclusive GPU ownership.
        const bool cooperativeMoe = !tp && single && !ctx.pipelineHostExperts &&
            !hybridMoeStageOwned && hybridMoeDevices.size() > 1 && moeWeights[2]->dataType == DATA_GGUF_FORMAT &&
            ((seqlen == 1 && !v41DsparkEnabled && FastllmCudaMoeCacheRequested()) ||
             (dsparkVerify && seqlen > 1 && seqlen <= 8)) && !dumpDebug &&
            !V41ReferenceMathEnabled() && UsesHostMoe(overlapMoeDevice);
        // Zero-budget decode retains its measured streaming scope. Cached
        // decode and verification use bounded layer-local admission.
        HybridMoeDecodeStep streamingStep;
        if (!tp && !graphActive && single && seqlen == 1 && !FastllmCudaMoeCacheRequested() &&
            !dumpDebug && !V41ReferenceMathEnabled() && hasSharedExpertOut &&
            moeWeights[0] == nullptr && moeWeights[1] == nullptr &&
            UsesHostMoe(overlapMoeDevice) &&
            FastllmCudaCanRunMoeHybrid(moeWeights.data(), (int)moeWeights.size())) {
            streamingStep.Begin(moeWeights.data(), (int)moeWeights.size(), num_experts_per_tok);
        }
        // Verification and independent decode rows both run between graph
        // segments. Borrow the stable input/route buffers; the hybrid backend
        // owns its scratch and writes the persistent output before post-MoE
        // replay. Neither path may migrate graph-owned tensors to the CPU.
        const bool graphStageCache = graphActive && !tp &&
            seqlen >= 1 && FastllmCudaMoeCacheRequested() &&
            !dumpDebug && !V41ReferenceMathEnabled() &&
            UsesHostMoe(overlapMoeDevice);
        // Concurrent requests arrive as one [rows, hidden] activation with
        // single == false. The CUDA hybrid backend already has the exact
        // multi-row expert-parallel/cache implementation, but the model
        // entry point used to bypass it and call the legacy MergeMOEBlock.
        // Keep this bounded to the verifier-sized batch so long prefill keeps
        // its established grouped path.
        const bool cachedPrefill = seqlen > 1 &&
            FastllmCudaCanRunMoeHybridPrefill(moeWeights.data(), (int)moeWeights.size());
        const bool batchCacheCandidate = !tp && !graphActive && !ctx.pipelineHostExperts &&
            ((!single && seqlen > 1) || cachedPrefill) && !dumpDebug &&
            !V41ReferenceMathEnabled() && UsesHostMoe(overlapMoeDevice);
        if (((step && *step) || graphStageCache || streamingStep || cooperativeMoe ||
             batchCacheCandidate) && hasSharedExpertOut &&
            moeWeights[0] == nullptr && moeWeights[1] == nullptr &&
            ffnInput.dataDevice == DataDevice::CUDA && ffnInput.cudaData &&
            FastllmCudaCanRunMoeHybrid(moeWeights.data(), (int)moeWeights.size())) {
            const int device = FastllmCudaGetDevice();
            if (!ws->hybrid) ws->hybrid.reset(new DeepSeekV41HybridWorkspace());
            auto &cache = ws->hybrid->moeCache[device];
            // The router may return CPU tensors. Stage only its small
            // result, never migrate the input/output of a captured segment.
            auto stageRoute = [&](Data &buffer, Data &source) -> Data & {
                // Graph segments and eager PP routing already own valid CUDA
                // tensors. Borrow them without changing ownership; the hybrid
                // backend batches its pinned readback on the producing stream.
                if (((step && *step) || graphStageCache || streamingStep || cooperativeMoe || batchCacheCandidate) &&
                    source.dataDevice == DataDevice::CUDA &&
                    source.cudaData && !source.multiDeviceData &&
                    GetPointerDeviceId(source.cudaData) == device) return source;
                V41ReplicaToCpu(buffer, source, tpDevices);
                buffer.ToDevice(DataDevice::CUDA, {device}, true);
                return buffer;
            };
            Data &routeIndex = stageRoute(cache.index, expertIndex);
            Data &routeScore = stageRoute(cache.score, expertScore);
            Data input;
            input.FakeFrom(ffnInput, 0);
            input.Resize({seqlen, dim});
            input.dataDeviceIds = {device};
            // Eager warmup must honor the same fixed PP cache ownership as replay.
            if ((streamingStep || cooperativeMoe || batchCacheCandidate) &&
                !ctx.pipelineHostExperts && !hybridMoeStageOwned && hybridMoeDevices.size() > 1)
                singleCacheHandled = fastllm::RunHybridMoeOnDevices(
                    input, routeIndex, routeScore, ffnOut, moeWeights.data(),
                    (int)moeWeights.size(), layer, hybridMoeDevices, runSharedSegment);
            else
                singleCacheHandled = fastllm::RunHybridMoe(
                    input, routeIndex, routeScore, ffnOut,
                    moeWeights.data(), (int)moeWeights.size(), layer, runSharedSegment);
        }
        // EXL3 prefill consumes one replicated input and the owning rank's
        // compressed expert cache. Do not route a long prompt through CPU GEMV.
        const bool tpCachedPrefill = tpEagerPrefill && tpDevices.size() == 2 &&
            moeWeights[2]->dataType == EXL3 && cachedPrefill;
        const bool tpBatchCache = tp && !single && !graphActive && seqlen > 1 && seqlen <= 8;
        if (tp && FastllmCudaMoeCacheRequested() &&
            ((single && (seqlen == 1 || (dsparkVerify && seqlen <= 8))) || tpBatchCache || tpCachedPrefill) &&
            !dumpDebug && hasSharedExpertOut &&
            !V41ReferenceMathEnabled() &&
            moeWeights[0] == nullptr && moeWeights[1] == nullptr &&
            UsesHostMoe(SelectMoeDeviceForLayer(layer)) &&
            ffnInput.multiDeviceData && ffnInput.IsTensorParallelReplicated()) {
            // Each layer has one cache owner. Run experts once, then
            // publish the result to every replica before the next HC step.
            const int cacheDevice = tpDevices[HybridMoeOwner(layer, tpDevices.size())];
            auto local = ffnInput.multiDeviceDatas.find(cacheDevice);
            CudaDeviceScope restoreDevice;
            FastllmCudaSetDevice(cacheDevice);
            if (local != ffnInput.multiDeviceDatas.end() && local->second && local->second->cudaData &&
                FastllmCudaCanRunMoeHybrid(moeWeights.data(), (int)moeWeights.size())) {
                if (!ws->hybrid) ws->hybrid.reset(new DeepSeekV41HybridWorkspace());
                auto &cache = ws->hybrid->moeCache[cacheDevice];
                // The EXL3 uploader accepts local routes and builds CPU bins.
                auto route = [&](Data &buffer, Data &src) -> Data & {
                    if (tpCachedPrefill) {
                        if (auto *replica = V41PrefillReplica(src, cacheDevice)) return *replica;
                    }
                    V41ReplicaToCpu(buffer, src, tpDevices);
                    if (!tpCachedPrefill) buffer.ToDevice(DataDevice::CUDA, {cacheDevice}, true);
                    return buffer;
                };
                auto &index = route(cache.index, expertIndex);
                auto &score = route(cache.score, expertScore);
                Data input;
                input.FakeFrom(*local->second, 0);
                input.Resize({seqlen, dim});
                input.dataDeviceIds = {cacheDevice};
                // The shared TP projection may leave a different device current.
                std::function<void()> shared;
                if (tpCachedPrefill && runSharedSegment) shared = [&] {
                    CudaDeviceScope restore;
                    runSharedSegment();
                };
                tpCacheHandled = fastllm::RunHybridMoe(input, index, score, cache.output,
                    moeWeights.data(), (int)moeWeights.size(), layer, shared ? shared : runSharedSegment);
                // Eager prefill has joined the previous layer. Publish the FP32
                // result on the producer's stream, not via a host round trip.
                // The synchronous handoff keeps both HC consumers and reuse of
                // the per-owner scratch ordered, even when P2P is unavailable.
                if (tpCacheHandled && tpCachedPrefill) {
                    V41AllocLike(ffnOut, cache.output.dataType, {seqlen, dim}, ffnInput, tpDevices);
                    const int peer = tpDevices.front() == cacheDevice ? tpDevices.back() : tpDevices.front();
                    FastllmCudaCopyFromDeviceToDevice(ffnOut.multiDeviceDatas.at(cacheDevice)->cudaData,
                        cache.output.cudaData, cache.output.GetBytes());
                    FastllmCudaCopyOrderedPeer(peer, ffnOut.multiDeviceDatas.at(peer)->cudaData,
                        cacheDevice, cache.output.cudaData, cache.output.GetBytes());
                } else if (tpCacheHandled) {
                    // Keep the CPU buffer and its GPU replicas reusable.
                    // This staging copy also completes the
                    // cache producer before the joint AddTo/HcPost dispatch.
                    if (ffnOut.dataDevice != DataDevice::CPU || ffnOut.dataType != cache.output.dataType ||
                        ffnOut.expansionBytes < cache.output.GetBytes()) {
                        V41ResetMultiDevice(ffnOut);
                        ffnOut.FreeSpace();
                        ffnOut.dataDevice = DataDevice::CPU;
                        ffnOut.dataDeviceIds.clear();
                        ffnOut.dataType = cache.output.dataType;
                        ffnOut.UpdateUnitSize();
                    }
                    ffnOut.Resize({seqlen, dim});
                    ffnOut.Allocate(false);
                    FastllmCudaCopyFromDeviceToHost(ffnOut.cpuData, cache.output.cudaData, cache.output.GetBytes());
                }
            }
        }
#endif
        if (!tpCacheHandled && !singleCacheHandled) {
            if (overlapShared) {
                bool diskStaged = false;
#if defined(USE_CUDA) && !defined(USE_ROCM)
                if (!tp && !graphActive && !dumpDebug && !V41ReferenceMathEnabled() && seqlen == 1 &&
                        V41DeviceSpecUsesType(overlapMoeDevice, "disk") &&
                        moeWeights[2]->isDiskWeight && moeWeights[2]->dataType == DATA_GGUF_FORMAT)
                    diskStaged = StageDiskMoeV41Inputs(ffnInput, expertIndex, expertScore,
                        cpuMoeInput, cpuMoeIndex, cpuMoeScore);
#endif
                if (!diskStaged) {
                    V41ReplicaToCpu(cpuMoeInput, ffnInput, tpDevices);
                    V41ReplicaToCpu(cpuMoeIndex, expertIndex, tpDevices);
                    V41ReplicaToCpu(cpuMoeScore, expertScore, tpDevices);
                }
            }
#ifdef USE_CUDA
#if defined(USE_NUMAS) && !defined(USE_ROCM)
            // Submit the routed input while it is still independent of
            // the shared FFN. MergeMOE validates all three pointers and
            // consumes the staging fence before reading the host buffers.
            if (!tp && single && !ctx.pipelineHostExperts && !graphActive && !dumpDebug &&
                !overlapShared && hasSharedExpertOut && seqlen >= kNumasMoeGpuPrefillMinRows &&
                !V41ReferenceMathEnabled() && V41DeviceSpecUsesType(overlapMoeDevice, "numa") &&
                NumasMoeGpuPrefillEnabled() && moeWeights.size() > 2 && moeWeights[2] &&
                moeWeights[2]->dataType == NVFP4_BLOCK_32_E8M0)
                PrefetchNumasMoePrefillInput(ffnInput, expertIndex, expertScore, layer);
            if (tpPrefill) {
                const int original = FastllmCudaGetDevice();
                PrefetchNumasMoePrefillInput(*prefillInput, *prefillIndex, *prefillScore, layer);
                FastllmCudaSetDevice(original);
            }
#endif
            // Ordinary replicated paths drain both branches before NUMA dispatch.
            ScopedTpDispatch sharedDispatch(tpPrefill, tpDevices);
            ws->deferSharedCopy = tpPrefill;
            ws->sharedSource = -1;
#endif
            runSharedSegment();
#if defined(USE_CUDA) && !defined(USE_ROCM)
            // The owner callback is ordered back onto its caller stream.
            // Its inputs are immutable until MergeMOE returns; both NUMA
            // workers use replicas drained at the end of the route segment.
            if (tpPrefill && ws->sharedSource >= 0) sharedDispatch.MarkDeviceWorkComplete();
#endif
        }
        if (ctx.joinSharedSegment) ctx.joinSharedSegment();
        ctx.releaseSharedScratch();
#if defined(USE_CUDA) && !defined(USE_ROCM)
        // Only the joint residual consumes the shared replica. Overlap
        // this copy with routed experts and join even on early returns.
        struct PendingShared {
            int source = -1;
            ~PendingShared() {
                if (source < 0) return;
                const int original = FastllmCudaGetDevice();
                FastllmCudaSetDevice(source);
                FastllmCudaWaitPeerCopyCurrentThread();
                FastllmCudaSyncCurrentThreadStream();
                FastllmCudaSetDevice(original);
            }
        } pending;
        ws->deferSharedCopy = false;
        if (tpPrefill && ws->sharedSource >= 0) {
            const int src = ws->sharedSource, dst = tpDevices.front() == src ? tpDevices.back() : tpDevices.front();
            const int original = FastllmCudaGetDevice();
            FastllmCudaSetDevice(src);
            Data &from = *sharedExpertOut.multiDeviceDatas.at(src);
            Data &to = *sharedExpertOut.multiDeviceDatas.at(dst);
            FastllmCudaBeginPeerCopyCurrentThread();
            const bool copied = FastllmCudaMemcpyPeerAsyncPeerStream(dst, to.cudaData, src,
                from.cudaData, from.GetBytes());
            FastllmCudaEndPeerCopyCurrentThread();
            FastllmCudaSetDevice(original);
            pending.source = src;
            AssertInFastLLM(copied, "TP shared result transfer failed.");
            ws->sharedSource = -1;
        }
#endif

        // Add in the routed result's precision, then round once at the MoE
        // boundary. Resident GGUF returns FP32 while shared experts may be 16-bit.
        auto addSharedExpert = [&] {
            Data *shared = &sharedExpertOut;
            if (shared->dataType != ffnOut.dataType) {
                shared = &ws->reductionBuffers["moe_shared_sum"];
                ToDataType(sharedExpertOut, *shared, ffnOut.dataType);
            }
            AddTo(ffnOut, *shared);
        };
        bool combineFfnPostDispatch = false;
#ifdef USE_CUDA
        combineFfnPostDispatch = tp && hasSharedExpertOut && !dumpDebug &&
            ((single && (seqlen == 1 || dsparkVerify)) || tpCacheHandled || tpPrefill);
#endif
        // Decide only after the routed producer has joined and its usual
        // upload has completed. CPU/GPU expert scheduling remains unchanged.
        auto deferLocalPost = [&] {
#ifdef USE_CUDA
            return !tp && !dumpDebug && !V41ReferenceMathEnabled() && hasSharedExpertOut &&
                ffnInput.dataType == DataType::BFLOAT16 &&
                sharedExpertOut.dataType == DataType::BFLOAT16 &&
                (ffnOut.dataType == DataType::BFLOAT16 || ffnOut.dataType == DataType::FLOAT32) &&
                !ffnOut.multiDeviceData && !sharedExpertOut.multiDeviceData &&
                ffnOut.dataDevice == DataDevice::CUDA && sharedExpertOut.dataDevice == DataDevice::CUDA;
#else
            return false;
#endif
        };
        if (!tpCacheHandled && !singleCacheHandled) {
            this->ApplyMoeDeviceMapForLayer(layer);
            // 路由专家在 multicuda 上按专家并行（每卡一部分专家 + all-reduce），
            // 在 cpu / numa 上仍然是单份计算，结果随后广播回两张卡。
            const std::string moeDeviceSpec = this->SelectMoeDeviceForLayer(layer);
            const bool routedExpertParallel = V41DeviceSpecUsesType(moeDeviceSpec, "multicuda");
            const bool routedExpertOnCuda = routedExpertParallel ||
                                            V41DeviceSpecUsesType(moeDeviceSpec, "cuda");
            Data *moeInputPtr = overlapShared ? &cpuMoeInput : &ffnInput;
            Data *moeIndexPtr = overlapShared ? &cpuMoeIndex : &expertIndex;
            Data *moeScorePtr = overlapShared ? &cpuMoeScore : &expertScore;
            // MoE 落在 cpu / numa 时，输入必须从某张卡的副本拷出来：直接交给 CPU 算子
            // 会让 Data::ToDevice 从复制布局已经失效的 root 上读，直接段错误。
            if (tpPrefill) {
                moeInputPtr = prefillInput;
                moeIndexPtr = prefillIndex;
                moeScorePtr = prefillScore;
#ifdef USE_CUDA
                // MergeMOE overwrites one payload. Replicas of the preceding
                // layer must not satisfy the subsequent HC post dispatch.
                V41ResetMultiDevice(ffnOut);
#endif
            }
            const bool tpStageMoe = tp && !routedExpertParallel && !tpPrefill;
            bool stageMoeInput = !overlapShared && tpStageMoe;
            bool stageMoeRoute = !overlapShared && tpStageMoe;
#ifdef USE_CUDA
            // 图模式下 ffnInput / expertIndex / expertScore 是 post 段的输出，地址被烤
            // 进图里；而 DoCudaMergeMOE 一定会把 index / score 搬到 CPU 上分桶
            // （cpu / numa 上的 MoE 还会连输入一起搬走），Data::ToDevice 顺手就把显存
            // 释放了，下一次回放于是写到别人的缓冲上。所以先拷到独立的暂存缓冲再交出去。
            stageMoeRoute = stageMoeRoute || (!overlapShared && graphActive && !ctx.residentGraph);
            stageMoeInput = stageMoeInput || (!overlapShared && graphActive && !routedExpertOnCuda);
#endif
            if (stageMoeInput) {
                V41ReplicaToCpu(cpuMoeInput, ffnInput, tpDevices);
                moeInputPtr = &cpuMoeInput;
            }
            if (stageMoeRoute) {
                if (routedExpertParallel) {
                    // 专家并行要的是每卡一份的复制布局，不能拉到 CPU
                    V41Assign(cpuMoeIndex, expertIndex, tpDevices);
                    V41Assign(cpuMoeScore, expertScore, tpDevices);
                } else {
                    V41ReplicaToCpu(cpuMoeIndex, expertIndex, tpDevices);
                    V41ReplicaToCpu(cpuMoeScore, expertScore, tpDevices);
                }
                moeIndexPtr = &cpuMoeIndex;
                moeScorePtr = &cpuMoeScore;
            }
            bool cacheHandled = false;
#if defined(USE_CUDA) && !defined(USE_ROCM)
            if (!tp && !graphActive && !dumpDebug && !V41ReferenceMathEnabled() &&
                hasSharedExpertOut && V41DeviceSpecUsesType(moeDeviceSpec, "disk") &&
                quantizedLinearNames.count(pre + ".ffn.experts.0.w1.weight")) {
                DiskMergeMOE disk;
                cacheHandled = disk.RunGpuPrefill(*moeInputPtr, *moeIndexPtr, *moeScorePtr,
                    ffnOut, moeWeights, swiglu_limit);
                if (!cacheHandled && seqlen == 1)
                    cacheHandled = disk.RunGpuDecode(*moeInputPtr, *moeIndexPtr, *moeScorePtr,
                        ffnOut, moeWeights, swiglu_limit);
            }
#endif
#if defined(USE_CUDA) && defined(USE_NUMAS) && !defined(USE_ROCM)
            if (!tp && !graphActive && !V41ReferenceMathEnabled() && hasSharedExpertOut &&
                moeWeights[0] == nullptr && moeWeights[1] == nullptr &&
                UsesHostMoe(moeDeviceSpec) &&
                moeInputPtr->dims.size() == 2 &&
                moeInputPtr->dims[0] >= 1 && moeInputPtr->dims[0] < 32 && single &&
                FastllmCudaCanRunMoeHybrid(moeWeights.data(), (int)moeWeights.size())) {
                // The 384-expert router can return CPU tensors. Upload its
                // small result before entering the device-cache adapter.
                moeIndexPtr->ToDevice(DataDevice::CUDA);
                moeScorePtr->ToDevice(DataDevice::CUDA);
                cacheHandled = fastllm::RunHybridMoe(*moeInputPtr, *moeIndexPtr, *moeScorePtr,
                    ffnOut, moeWeights.data(), (int)moeWeights.size(), layer);
            }
#endif
#ifdef USE_CUDA
            if (!cacheHandled && ctx.residentGraph &&
                    moeWeights[2]->dataDeviceIds.size() == 1 &&
                    moeWeights[2]->dataDeviceIds.front() != ffnInput.dataDeviceIds.front()) {
                const int source = ffnInput.dataDeviceIds.front();
                const int device = moeWeights[2]->dataDeviceIds.front();
                if (!ws->hybrid) ws->hybrid.reset(new DeepSeekV41HybridWorkspace());
                auto &remote = ws->hybrid->remoteMoe[device];
                FastllmCudaSetDevice(source);
                const bool capturing = FastllmCudaGraphIsCapturingFast();
                if (!remote.ready) {
                    AssertInFastLLM(!capturing, "remote MoE was not warmed before capture");
                    remote.source = source; remote.device = device;
                    FastllmCudaSetDevice(source);
                    remote.ready = FastllmCudaEventCreate();
                    FastllmCudaSetDevice(device);
                    remote.done = FastllmCudaEventCreate();
                    AssertInFastLLM(FastllmCudaGraphPrepareCaptureDevice(), "remote MoE capture preparation failed");
                }
                AssertInFastLLM(remote.source == source, "remote MoE stage owner changed");
                auto allocate = [](Data &dst, DataType type, const std::vector<int> &dims, int owner) {
                    if (dst.dataDevice != DataDevice::CUDA || dst.dataDeviceIds != std::vector<int>{owner} ||
                            dst.dataType != type) {
                        dst.FreeSpace(); dst.dataType = type; dst.UpdateUnitSize();
                        dst.dataDevice = DataDevice::CUDA; dst.dataDeviceIds = {owner};
                    }
                    dst.Resize(dims); dst.Allocate(false);
                };
                FastllmCudaSetDevice(device);
                allocate(remote.input, ffnInput.dataType, {seqlen, dim}, device);
                allocate(remote.index, expertIndex.dataType, expertIndex.dims, device);
                allocate(remote.score, expertScore.dataType, expertScore.dims, device);
                FastllmCudaSetDevice(source);
                auto copy = [](Data &dst, const Data &src) {
                    AssertInFastLLM(FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(
                        dst.cudaData, src.cudaData, src.GetBytes()), "remote MoE async transfer failed");
                };
                copy(remote.input, ffnInput); copy(remote.index, expertIndex); copy(remote.score, expertScore);
                // A cross-device event joins the remote per-thread stream to
                // the same capture, then joins it back before the residual.
                FastllmCudaEventRecordCurrentThread(remote.ready);
                FastllmCudaSetDevice(device);
                FastllmCudaCurrentThreadStreamWaitEvent(remote.ready);
                if (capturing) AssertInFastLLM(FastllmCudaGraphJoinCapture(), "remote MoE capture join failed");
                std::vector<size_t> allocations;
                {
                    FastllmCudaAllocationRecorder recorder(capturing ? nullptr : &allocations);
                    MergeMOEBlock(&remote.input, &remote.index, &remote.score, &moeWeights, &biass[layer],
                        &remote.w1, &remote.w2, &remote.w3, &remote.tempInput, &remote.tempOutput,
                        1.0f, &remote.output, layer, ffnInput.dataType, ffnInput.dataType,
                        &remote.inputTemp, &remote.outputTemp, MoeGateSwiglu, false, swiglu_limit, true, nullptr,
                        quantizedLinearNames.count(pre + ".ffn.experts.0.w1.weight") ? 32 : 128,
                        quantizedLinearNames.count(pre + ".ffn.shared_experts.w1.weight") != 0);
                }
                FastllmCudaEventRecordCurrentThread(remote.done);
                if (!capturing) {
                    FastllmCudaEventSynchronize(remote.done);
                    AssertInFastLLM(FastllmCudaReserveGraphWorkspace(allocations), "remote MoE scratch reservation failed");
                }
                FastllmCudaSetDevice(source);
                FastllmCudaCurrentThreadStreamWaitEvent(remote.done);
                allocate(ffnOut, remote.output.dataType, remote.output.dims, source);
                copy(ffnOut, remote.output);
                cacheHandled = true;
            }
#endif
            if (!cacheHandled) MergeMOEBlock(moeInputPtr, moeIndexPtr, moeScorePtr, &moeWeights, &biass[layer],
                          &w1, &w2, &w3, &tempInput, &tempOutput, 1.0f, &ffnOut, layer,
                          ffnInput.dataType, ffnInput.dataType, &moeInputTemp, &moeOutputTemp,
                          MoeGateSwiglu, routedExpertParallel, swiglu_limit, true, nullptr,
                          quantizedLinearNames.count(pre + ".ffn.experts.0.w1.weight") ? 32 : 128,
                          quantizedLinearNames.count(pre + ".ffn.shared_experts.w1.weight") != 0);
            ApplyDeviceMap(this->deviceMap, layer + 1, block_cnt);
#ifdef USE_CUDA
            if (tp && !combineFfnPostDispatch && ffnOut.dataDevice == DataDevice::CPU && ffnOut.cpuData != nullptr) {
                // CPU / NUMA 上算出的路由专家结果只有一份，广播到两张卡后才能
                // 与复制布局的共享专家输出、hc 残差相加。
                // A previous decode may have retained replicas; upload the new CPU payload.
                V41ResetMultiDevice(ffnOut);
                PrepareMultiCudaReplicatedData(ffnOut, tpDevices, true);
            }
#endif
            if (hasSharedExpertOut && !combineFfnPostDispatch) {
                if (!(tp && ffnOut.multiDeviceData && sharedExpertOut.multiDeviceData)) {
                    ffnOut.ToDevice(sharedExpertOut.dataDevice);
                }
                combineFfnPostDispatch = deferLocalPost();
                if (!combineFfnPostDispatch) addSharedExpert();
            }
            if (!combineFfnPostDispatch && ffnOut.dataType != ffnInput.dataType) {
                ToDataType(ffnOut, ffnInput.dataType);
            }
#ifdef USE_CUDA
            if (graphActive && !tp && ffnOut.dataDevice == DataDevice::CPU) {
                // 之后的 hc 残差还要读 curHidden（图的输出，必须留在卡上），
                // 否则 DeepSeekV4HcPost 会把整条残差流搬到 CPU 上。
                ffnOut.ToDevice(DataDevice::CUDA);
            }
#endif
        }
        if (singleCacheHandled) {
            ApplyDeviceMap(this->deviceMap, layer + 1, block_cnt);
            combineFfnPostDispatch = deferLocalPost();
            if (!combineFfnPostDispatch) {
                addSharedExpert();
                if (ffnOut.dataType != ffnInput.dataType) ToDataType(ffnOut, ffnInput.dataType);
            }
        }
        return combineFfnPostDispatch;
    }
} // namespace fastllm

namespace fastllm {
    std::vector<int> DeepSeekV41Model::ForwardHybrid(const std::vector<DeepSeekV41Segment> &inputSegments,
                                                       const Data &inputIds,
                                                       const Data *inputEmbeds,
                                                       const std::vector<int> *imageMask,
                                                       const std::vector<GenerationConfig> &generationConfigsIn,
                                                       const LastTokensManager &lastTokens,
                                                       std::vector<std::vector<float>*> *retLogits,
                                                       std::vector<std::pair<Data*, Data*> > &samplingPastKeyValues) {
#ifdef USE_CUDA
        FastllmCudaHybridPrefillScope prefillMath(inputSegments.size() == 1 &&
            inputSegments[0].seqlen >= 1024 && !V41ReferenceMathEnabled());
#endif
#if defined(USE_CUDA) && defined(USE_NUMAS) && !defined(USE_ROCM)
        // Stage-local graphs use the existing arithmetic, with explicit ownership
        // at the boundary. Unsupported splits retain ordinary serial PP.
        std::vector<CudaPrefillStage> stages;
        const bool verify = !inputSegments.empty() && std::all_of(inputSegments.begin(), inputSegments.end(),
            [](const DeepSeekV41Segment &s) { return s.spec && s.spec->wantAllTokens &&
                s.spec->deferWindow && s.seqlen > 0 && s.startPos > 0; });
        const bool decode = !inputSegments.empty() && std::all_of(inputSegments.begin(), inputSegments.end(),
            [](const DeepSeekV41Segment &s) { return !s.spec && s.seqlen == 1 && s.startPos > 0; });
        const int rows = inputIds.Count(0);
        bool pipeline = GetFastllmEnv().cudaGraph && v41MoeCudaGraphCompatible &&
            (decode || verify) && !inputEmbeds && !imageMask &&
            FastllmCudaMoeCacheRequested() && GetCudaSharedExpert() &&
            !V41ReferenceMathEnabled() && !GetFastllmEnv().cudaSync && !GetFastllmEnv().printProfile &&
            !std::getenv("FASTLLM_DSV41_DUMP_DIR") && BuildCudaPrefillStages(deviceMap, block_cnt, stages);
        std::unique_lock<std::mutex> pipelineLock;
        if (pipeline) {
            pipelineLock = std::unique_lock<std::mutex>(v41PpDecodeMutex);
            PrepareForwardWeights();
            for (const auto &stage : stages) {
                for (int l = stage.firstLayer; l < stage.endLayer; ++l) {
                    // Host and resident layers share the stage graph. Their
                    // backends validate formats and persistent operands below.
                    pipeline &= weights[l].size() > 2 && weights[l][2];
                    if (attentionLayout[l].ratio > 0)
                        pipeline &= attentionLayout[l].kvSource >= stage.firstLayer && attentionLayout[l].indexSource >= stage.firstLayer &&
                            !(candidate_source_layer_id >= 0 && l > candidate_source_layer_id &&
                              candidate_source_layer_id < stage.firstLayer);
                }
                // Ordinary requests require warm graph workspaces. Warmup is
                // the sole creator, and cannot expose partially built stages.
                const int64_t key = FastllmV41PipelineGraphKey(stage.firstLayer, rows, verify, inputSegments.size() > 1);
                pipeline &= v41CudaGraphWarmingUp || verify || v41CudaGraphSlots.count(key);
            }
        }
        if (pipeline) {
            std::vector<HybridDecodeStage> contexts(stages.size());
            std::vector<int> devices, result;
            for (const auto &stage : stages) devices.push_back(stage.device);
            if (v41CudaGraphWarmingUp) FastllmCudaPeerAccessInit(devices);
            for (size_t i = 0; i < stages.size(); ++i) {
                auto &ctx = contexts[i];
                ctx.firstLayer = stages[i].firstLayer; ctx.endLayer = stages[i].endLayer;
                ctx.device = stages[i].device;
                ctx.previous = i ? &contexts[i - 1] : nullptr;
                ForwardState stage(*this, inputSegments, inputIds, inputEmbeds, imageMask, generationConfigsIn,
                    lastTokens, retLogits, samplingPastKeyValues, nullptr, &ctx);
                stage.BeginHybridStep();
                stage.PrepareInputs();
                if (!stage.FullGraph()) {
                    for (int l = ctx.firstLayer; l < ctx.endLayer; ++l) {
                        stage.BeginLayer(l); stage.HybridExperts(l); stage.EndLayer(l);
                    }
                }
                result = stage.Finish();
            }
            // A partial capture must commit eager and full-graph scratch
            // together. Full stages expose the same borrowed KV views as eager.
            if (verify && !std::all_of(contexts.begin(), contexts.end(),
                    [](const HybridDecodeStage &stage) { return stage.fullVerify; }))
                for (const auto &s : inputSegments) {
                    s.spec->commitKV = {};
                    s.spec->commitBatchKV = {};
                    s.spec->commitGroup = nullptr;
                }
            // Last-stage sampling has joined the whole chain. Only now may
            // cache admissions or CPU result buffers be recycled.
            for (auto &ctx : contexts) if (ctx.step) ctx.step->Finish();
            return result;
        }
#endif
        ForwardState frame(*this, inputSegments, inputIds, inputEmbeds, imageMask, generationConfigsIn,
            lastTokens, retLogits, samplingPastKeyValues);
        frame.BeginHybridStep();
        if (frame.FullGraph(false)) return frame.Finish();
        frame.PrepareInputs();
        if (frame.FullGraph()) return frame.Finish();
        for (int layer=0; layer<frame.Layers(); ++layer) {
            frame.BeginLayer(layer);
            frame.HybridExperts(layer);
            frame.EndLayer(layer);
        }
        return frame.Finish();
    }
}

namespace fastllm {
bool DeepSeekV41Model::TryForwardHybridChunkedPrefill(
        const Data &inputIds, const Data &attentionMask, const Data &positionIds,
        std::vector<std::pair<Data, Data>> &pastKeyValues,
        const GenerationConfig &generationConfig, const LastTokensManager &lastTokens,
        std::vector<float> *logits, int &outputToken) {
#if defined(USE_CUDA) && defined(USE_NUMAS) && !defined(USE_ROCM)
    // Experimental opt-in. The ordinary GPU and TP forwards never enter here.
    const int chunkSize = GetChunkedPrefillSize();
    if (executionMode != ExecutionMode::Hybrid || !V41EnvFlag("FASTLLM_DSV41_HYBRID_PP") ||
        !generationConfig.IsSimpleGreedy() || saveHistoryChat || GetKVCacheInCPU() ||
        GetHistoryCacheInCPU() || GetLowMemMode() || GetFastllmEnv().printProfile ||
        FastllmCudaGraphIsCapturingFast() || FastllmCudaMoeCacheRequested() ||
        !GetCudaSharedExpert() || v41DsparkEnabled || V41ReferenceMathEnabled() ||
        V41EnvFlag("FASTLLM_DSV41_ENGRAM_PREFETCH") ||
        std::getenv("FASTLLM_DSV41_DUMP_DIR") ||
        decoderSwaTailLayer <= 0 || decoderSwaTailLayer >= block_cnt ||
        chunkSize <= window_size || pastKeyValues.empty() ||
        inputIds.dataDevice != CPU || inputIds.dataType != FLOAT32 || !inputIds.cpuData ||
        inputIds.dims.size() != 2 || inputIds.dims[0] != 1 || inputIds.dims[1] <= chunkSize ||
        !attentionMask.dims.empty() || positionIds.dataDevice != CPU ||
        positionIds.dataType != FLOAT32 || !positionIds.cpuData || positionIds.dims != inputIds.dims)
        return false;
    const int sequence = inputIds.dims[1];
    if ((sequence - 1) % chunkSize + 1 <= window_size) return false;
    const float *tokens = reinterpret_cast<const float*>(inputIds.cpuData);
    const float *positions = reinterpret_cast<const float*>(positionIds.cpuData);
    for (int i = 0; i < sequence; ++i)
        if (positions[i] != i || int(tokens[i]) == image_token_id) return false;
    for (int layer : engram_layer_ids) if (layer >= decoderSwaTailLayer) return false;
    for (const auto &kv : pastKeyValues)
        if (!kv.first.dims.empty() || !kv.second.dims.empty() ||
            !kv.first.pageIndex.empty() || !kv.second.pageIndex.empty()) return false;
    std::vector<CudaPrefillStage> stages;
    if (!BuildCudaPrefillStages(deviceMap, block_cnt, stages)) return false;
    // A stage must own every shared KV/index/candidate source it consumes.
    // In particular, arbitrary 10/11-layer splits cannot safely overlap.
    for (const auto &stage : stages) {
        if (stage.firstLayer >= decoderSwaTailLayer) return false;
        for (int layer = stage.firstLayer; layer < stage.endLayer; ++layer) {
            const auto moe = SelectMoeDeviceForLayer(layer);
            if (!UsesHostMoe(moe)) return false;
            if (attentionLayout[layer].ratio > 0 &&
                (attentionLayout[layer].kvSource < stage.firstLayer || attentionLayout[layer].indexSource < stage.firstLayer ||
                 (candidate_source_layer_id >= 0 && layer > candidate_source_layer_id &&
                  candidate_source_layer_id < stage.firstLayer))) return false;
        }
    }
    auto existing = GetStateByFirstKey(&pastKeyValues[0].first);
    if (existing && (existing->pendingMultimodal || existing->totalLen ||
                    existing->restoredLen || existing->dspark)) return false;
    const int callerDevice = FastllmCudaGetDevice();
    struct RestoreDevice { int device; ~RestoreDevice() { FastllmCudaSetDevice(device); } } restore{callerDevice};
    PrepareForwardWeights();
    auto request = GetOrCreateState(pastKeyValues, true);
    std::vector<std::shared_ptr<DeepSeekV41RequestState>> states(stages.size());
    std::vector<HybridPrefillStage> contexts(stages.size());
    std::vector<int> devices;
    std::mutex hostExperts;
    for (int rank = 0; rank < int(stages.size()); ++rank) {
        states[rank] = std::make_shared<DeepSeekV41RequestState>();
        contexts[rank].firstLayer = stages[rank].firstLayer;
        contexts[rank].endLayer = stages[rank].endLayer;
        contexts[rank].request = request.get();
        contexts[rank].hostExperts = &hostExperts;
        devices.push_back(stages[rank].device);
    }
    FastllmCudaPeerAccessInit(devices);
    HybridPrefillScope hybrid(devices, true);
    CudaChunkedPrefillPipeline pipeline;
    const int chunks = 1 + (sequence - 1) / chunkSize;
    if (verbose) {
        printf("[Prompt] DeepSeek hybrid pipelined prefill: %zu stages, %d chunks, %d tokens/chunk.\n",
            stages.size(), chunks, chunkSize);
        for (const auto &stage : stages)
            printf("[DSV41 PP] device=%d layers=[%d,%d)\n", stage.device, stage.firstLayer, stage.endLayer);
        fflush(stdout);
    }
    std::vector<std::pair<Data*, Data*>> sampling;
    for (auto &kv : pastKeyValues) sampling.emplace_back(&kv.first, &kv.second);
    pipeline.Run(devices, chunks, BFLOAT16, {1, chunkSize, hc_mult * (embed_dim + 2)},
        [&](int rank, int chunk, Data &payload) {
            if (chunk == 0) hybrid.BindWorker(rank);
            const int start = chunk * chunkSize, count = std::min(chunkSize, sequence - start);
            Data ids(FLOAT32, {1, count}, std::vector<float>(tokens + start, tokens + start + count));
            std::vector<DeepSeekV41Segment> segments(1);
            segments[0].state = states[rank];
            segments[0].startPos = start;
            segments[0].seqlen = count;
            segments[0].prefillCacheOnly = chunk + 1 < chunks;
            auto &context = contexts[rank];
            context.payload = &payload;
            context.sampleOutput = rank + 1 == int(stages.size()) && chunk + 1 == chunks;
            std::vector<GenerationConfig> configs{generationConfig};
            std::vector<std::vector<float>*> results{logits};
            ForwardState frame(*this, segments, ids, nullptr, nullptr, configs, lastTokens,
                context.sampleOutput ? &results : nullptr, sampling, &context);
            // Only the first stage embeds. CPU embedding uses the same pool as MoE.
            {
                std::lock_guard<std::mutex> lock(hostExperts);
                frame.PrepareInputs();
            }
            for (int layer = context.firstLayer; layer < frame.Layers(); ++layer) {
                frame.BeginLayer(layer);
                frame.HybridExperts(layer);
                frame.EndLayer(layer);
            }
            const auto output = frame.Finish();
            if (context.sampleOutput) outputToken = output.front();
        });
    // Run has joined all CUDA streams. Layer storage already belongs to request;
    // commit the identical token history and logical position exactly once.
    for (const auto &state : states)
        AssertInFastLLM(state->totalLen == sequence && state->engramHistory == states.front()->engramHistory,
            "DeepSeek hybrid PP stage history mismatch.");
    request->totalLen = sequence;
    request->engramHistory = std::move(states.front()->engramHistory);
    return true;
#else
    return false;
#endif
}
} // namespace fastllm
