// A graph leases resident records for its PP stage or TP cache owners. CPU
// misses may read/compute beside GPU hits, but submit CUDA only after retirement.
#include "devices/cuda/fastllm-cuda-disk-v41-graph.h"
#include "dsv41_graph_stats.h"
#ifdef USE_CUDA
#include "devices/multicuda/fastllm-multicuda.cuh"
#endif
namespace fastllm {
#if defined(USE_CUDA) && defined(USE_NUMAS) && !defined(USE_ROCM)
// Reuse disk's compact CPU kernel, including BF16 and block-32 FP8 boundaries.
static void DiskGraphNativeCpu(const std::vector<float> &input, std::vector<float> &output,
                               const std::vector<Data *> &table, const std::vector<int32_t> &indices,
                               const std::vector<float> &scores, int hidden, bool singleRow, float limit,
                               bool v41) {
    const int rows = indices.size();
    Data x(BFLOAT16, {rows, hidden}), y(BFLOAT16, {rows, hidden}), ids(INT32PARAM, {rows, 1}),
        scale(FLOAT32, {rows, 1}), a, b, c;
    x.Allocate(false);
    ids.Allocate(false);
    scale.Allocate(false);
    for (int row = 0; row < rows; ++row)
        for (int col = 0; col < hidden; ++col)
            reinterpret_cast<uint16_t *>(x.cpuData)[size_t(row) * hidden + col] =
                Float32ToBFloat16RNEBits(input[size_t(singleRow ? 0 : row) * hidden + col]);
    memcpy(ids.cpuData, indices.data(), rows * sizeof(int32_t));
    memcpy(scale.cpuData, scores.data(), rows * sizeof(float));
    std::vector<Data *> biases(table.size(), nullptr);
    DataDict data = {{"input", &x},
                     {"output", &y},
                     {"index", &ids},
                     {"score", &scale},
                     {"weights", (Data *)table.data()},
                     {"biass", (Data *)biases.data()},
                     {"w1", &a},
                     {"w2", &b},
                     {"w3", &c}};
    IntDict params = {{"weights___batch", int(table.size())},
                      {"biass___batch", int(table.size())},
                      {"diskMoeDecode", 1}};
    if (v41) {
        params["deepSeekV4Mode"] = 1;
        params["activationQuantBlock"] = 32;
    }
    struct Cpu : CpuMergeMOE {
        using CpuMergeMOE::Run;
    };
    Cpu op;
    op.Run("MergeMOE", data, {{"swigluLimit", limit}, {"sharedScale", 0.f}}, params);
    for (size_t i = 0; i < output.size(); ++i)
        output[i] = BFloat16BitsToFloat32(reinterpret_cast<uint16_t *>(y.cpuData)[i]);
}
static bool DiskGraphNativePair(const Data &gate, const Data &down) {
    const bool fp4 = gate.dataType == NVFP4 && down.dataType == NVFP4 && gate.scales.empty() &&
                     down.scales.empty() && gate.blockK == 1 && down.blockK == 1 && gate.blockM == 32 &&
                     down.blockM == 32;
    const bool fp8 = gate.dataType == FP8_E4M3 && down.dataType == FP8_E4M3 && gate.blockK > 0 &&
                     down.blockK > 0 && gate.blockM == 128 && down.blockM == 128 && gate.dims.size() == 2 &&
                     down.dims.size() == 2 && gate.dims[1] % 128 == 0 && down.dims[1] % 128 == 0;
    return (fp4 || fp8) && gate.dims.size() == 2 && down.dims.size() == 2 &&
           gate.dims[0] == 2 * down.dims[1] && gate.dims[1] == down.dims[0] && gate.dims[1] > 0 &&
           gate.dims[1] <= 24576 && down.dims[1] > 0 && down.dims[1] <= 24576 && gate.dims[1] % 32 == 0 &&
           down.dims[1] % 32 == 0;
}
struct DiskMoeV41Graph::Impl {
    struct Layer {
        std::vector<Data *> weights;
        std::vector<DiskExpertEntry *> entries;
        std::unique_ptr<FastllmCudaDiskV41Graph> gpu;
        int rows, hidden, topk, device;
        float limit;
        DiskExpertEntry *candidateEntry = nullptr;
        int candidateExpert = -1;
        bool candidateWasCold = false;
    };
    std::vector<Layer> layers;
    std::unordered_multimap<DiskExpertEntry *, std::pair<size_t, size_t>> recordSlots;
    uint64_t snapshotGeneration = std::numeric_limits<uint64_t>::max();
    uint64_t eraseGeneration = std::numeric_limits<uint64_t>::max();
    bool hasNvfp4Layer = false;
    std::shared_ptr<DiskReadWakeup> readWakeup = std::make_shared<DiskReadWakeup>();
    std::thread worker;
    std::mutex mutex;
    std::condition_variable wake, changed;
    enum class Preparation { Pending, Ready, Failed };
    Preparation preparation = Preparation::Pending;
    bool stopping = false, pending = false, finished = false, retired = false;
    std::atomic<bool> cancel{false};
    std::exception_ptr error;
    ~Impl() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stopping = true;
            wake.notify_all();
        }
        if (worker.joinable())
            worker.join();
    }
    void Compute(Layer &l, DiskExpertCache &cache) {
        auto request = l.gpu->Request();
        auto &steps = l.entries[0]->canonicalDecodeSteps;
        steps = l.rows == 1 ? std::min(32u, steps + 1) : 0;
        struct Work {
            int expert;
            DiskExpertEntry *entry;
            int first, end;
            std::unique_ptr<DiskCachedExpert> loaded;
            std::future<std::unique_ptr<DiskCachedExpert>> read;
            bool wasCold = false;
        };
        const int totalRoutes = l.rows * l.topk;
        const int numExperts = int(l.weights.size() / 2 - 1);
        std::vector<std::pair<int, int>> routePairs;
        routePairs.reserve(totalRoutes);
        for (int r = 0; r < totalRoutes; ++r) {
            AssertInFastLLM(request.ids[r] >= 0 && request.ids[r] < numExperts,
                            "Disk graph invalid route");
            routePairs.emplace_back(request.ids[r], r);
        }
        std::sort(routePairs.begin(), routePairs.end());
        auto *history = l.entries[0]->history.get();
        auto *profile = (history && history->current &&
                         history->current->hits.size() == size_t(numExperts) &&
                         history->current->steps < 65535)
                            ? history->current
                            : nullptr;
        std::vector<Work> todo;
        todo.reserve(totalRoutes);
        for (int i = 0; i < totalRoutes; ) {
            const int expert = routePairs[i].first;
            int j = i + 1;
            while (j < totalRoutes && routePairs[j].first == expert) ++j;
            const int count = j - i;
            if (profile) ++profile->hits[expert];
            auto &entry = *l.entries[expert];
            cache.Touch(entry, count, l.rows);
            if (request.resident[routePairs[i].second] >= 0) {
                cache.stats.cudaHits += count;
                i = j;
                continue;
            }
            if (entry.cpu)
                cache.stats.cpuHits += count;
            else {
                cache.stats.misses += count;
                for (int widx : {2 + 2 * expert, 3 + 2 * expert})
                    for (const auto &part : l.weights[widx]->diskWeightParts)
                        cache.stats.diskBytes += part.bytes;
            }
            todo.push_back({expert, &entry, i, j, {}, {}, !entry.cpu});
            i = j;
        }
        if (profile) ++profile->steps;
        // Futures are joined even if a later allocation or computation throws.
        struct Drain {
            std::vector<Work> &items;
            ~Drain() {
                for (auto &x : items)
                    if (x.read.valid())
                        x.read.wait();
            }
        } drain{todo};
        // Keep the original row stride in the GGUF verifier. A token routed to
        // several CPU experts needs only one BF16 round and Q8 pack per wave.
        const bool routed = l.rows > 1 && l.weights[2]->dataType == DATA_GGUF_FORMAT;
        const size_t routes = routed ? totalRoutes : 0;
        std::vector<int32_t> mapped(routes), owners(routes);
        // The mapped destination is indexed by original route. GGUF
        // workers write disjoint slots and the CUDA graph waits for
        // Complete() before consuming any of them.
        std::vector<float> output;
        bool inputPrepared = false;
        while (!todo.empty()) {
            uint64_t inflight = 0;
            int reads = 0;
            for (auto &w : todo)
                if (w.read.valid()) {
                    inflight +=
                        l.weights[2 + 2 * w.expert]->GetBytes() + l.weights[3 + 2 * w.expert]->GetBytes();
                    ++reads;
                }
            for (auto &w : todo) {
                auto &entry = *w.entry;
                const uint64_t bytes =
                    l.weights[2 + 2 * w.expert]->GetBytes() + l.weights[3 + 2 * w.expert]->GetBytes();
                if (entry.cpu || w.read.valid() || w.loaded)
                    continue;
                if (reads >= 8 || (reads && inflight + bytes > (128ULL << 20)))
                    break;
                w.read = cache.prefetch.Read(l.weights[2 + 2 * w.expert], l.weights[3 + 2 * w.expert],
                                             false, 12, true, readWakeup, true);
                inflight += bytes;
                ++reads;
            }
            const uint32_t seenCompleted = readWakeup->Snapshot();
            std::vector<Data *> table{nullptr, nullptr};
            std::vector<const uint8_t *> upPtrs;
            std::vector<int32_t> ids;
            std::vector<float> scores, input;
            std::vector<int> destinations, selected;
            std::fill(owners.begin(), owners.end(), 0);
            for (size_t i = 0; i < todo.size(); ++i) {
                auto &w = todo[i];
                auto &entry = *w.entry;
                auto *host = entry.cpu.get();
                if (!host) {
                    if (!w.loaded && w.read.valid() &&
                        w.read.wait_for(std::chrono::seconds(0)) == std::future_status::ready)
                        w.loaded = w.read.get();
                    host = w.loaded.get();
                }
                if (!host)
                    continue;
                const int local = table.size() / 2 - 1;
                table.push_back(host->gate.get());
                table.push_back(host->down.get());
                upPtrs.push_back(host->upData);
                selected.push_back(i);
                for (int k = w.first; k < w.end; ++k) {
                    const int r = routePairs[k].second;
                    if (routed) {
                        mapped[r] = local;
                        owners[r] = -1;
                        continue;
                    }
                    destinations.push_back(r);
                    ids.push_back(local);
                    scores.push_back(request.scores[r]);
                    const float *x = request.input + size_t(r / l.topk) * l.hidden;
                    if (l.rows > 1 || input.empty())
                        input.insert(input.end(), x, x + l.hidden);
                }
            }
            if (selected.empty()) {
                readWakeup->Wait(seenCompleted);
                continue;
            }
            if (!routed) output.resize(size_t(ids.size()) * l.hidden);
            const bool native = l.weights[2]->dataType == NVFP4 || l.weights[2]->dataType == FP8_E4M3;
            if (native)
                DiskGraphNativeCpu(input, output, table, ids, scores, l.hidden, l.rows == 1, l.limit,
                                   l.weights[2]->dataType == NVFP4);
            const bool ok =
                routed ? HostMoeCanonicalV41Batch(request.input, request.output, l.rows, table.data(),
                                                   table.size(), mapped.data(), request.scores,
                                                   l.limit, l.topk, owners.data(), inputPrepared,
                                                   upPtrs.data()) :
                native ||
                (l.rows == 1
                     ? HostMoeCanonicalV41Decode(input.data(), output.data(), table.data(), table.size(),
                                                 ids.data(), scores.data(), ids.size(), l.limit,
                                                 upPtrs.data())
                     : HostMoeCanonicalV41Batch(input.data(), output.data(), ids.size(), table.data(),
                                                table.size(), ids.data(), scores.data(), l.limit,
                                                1, nullptr, false, upPtrs.data()));
            AssertInFastLLM(ok, "Disk graph canonical V4.1 CPU computation rejected");
            if (routed) inputPrepared = true;
            for (size_t i = 0; i < destinations.size(); ++i)
                memcpy(request.output + size_t(destinations[i]) * l.hidden, output.data() + i * l.hidden,
                       l.hidden * 4);
            for (auto it = selected.rbegin(); it != selected.rend(); ++it) {
                auto &w = todo[*it];
                auto &entry = *w.entry;
                if (w.loaded && cache.MakeRoom(&entry, -1, w.loaded->Bytes(), GetMoeCpuCacheBytes()))
                    cache.AdmitCpu(entry, std::move(w.loaded));
                if (entry.cpu && entry.visits >= 2) {
                    const unsigned heat = entry.Heat(cache.Epoch());
                    const unsigned bestHeat = l.candidateEntry ? l.candidateEntry->Heat(cache.Epoch()) : 0;
                    if (!l.candidateEntry || heat > bestHeat ||
                        (heat == bestHeat &&
                         (w.wasCold != l.candidateWasCold ? !w.wasCold : w.expert > l.candidateExpert))) {
                        l.candidateEntry = &entry;
                        l.candidateExpert = w.expert;
                        l.candidateWasCold = w.wasCold;
                    }
                }
                if (w.loaded)
                    cache.retiredCpuBytes += w.loaded->Bytes() - w.loaded->RecycleCpuStorage();
                todo.erase(todo.begin() + *it);
            }
        }
    }
    void Run() {
        for (;;) {
            {
                std::unique_lock<std::mutex> lock(mutex);
                wake.wait(lock, [&] { return stopping || pending; });
                if (stopping)
                    return;
            }
            auto &cache = GetDiskExpertCache();
            // Keep record addresses leased through error handling too: an
            // already-launched graph may still be reading resident weights.
            std::unique_lock<std::mutex> lease;
            try {
                lease = cache.Lock();
                const auto before = cache.stats;
                auto writeSlot = [&](size_t li, size_t e) {
                    auto &l = layers[li];
                    auto *gpu = l.entries[e]->Cuda(l.device);
                    auto request = l.gpu->Request();
                    if (l.weights[2]->dataType == FP8_E4M3) {
                        const bool ready = gpu && gpu->restoreFp8 && gpu->interleavedGate;
                        request.records[e] =
                            ready ? static_cast<const uint8_t *>(gpu->gate->cudaData) : nullptr;
                        request.downRecords[e] =
                            ready ? static_cast<const uint8_t *>(gpu->down->cudaData) : nullptr;
                    } else
                        request.records[e] =
                            gpu ? static_cast<const uint8_t *>(gpu->cudaRecord) : nullptr;
                };
                if (eraseGeneration != cache.eraseGeneration ||
                    snapshotGeneration == std::numeric_limits<uint64_t>::max()) {
                    recordSlots.clear();
                    hasNvfp4Layer = false;
                    size_t totalSlots = 0;
                    for (const auto &l : layers) totalSlots += l.weights.size() / 2 - 1;
                    recordSlots.reserve(totalSlots);
                    for (size_t li = 0; li < layers.size(); ++li) {
                        auto &l = layers[li];
                        const size_t n = l.weights.size() / 2 - 1;
                        l.entries.resize(n);
                        hasNvfp4Layer |= l.weights[2]->dataType == NVFP4;
                        for (size_t e = 0; e < n; ++e) {
                            auto *entry = &cache.entries[l.weights[2 + 2 * e]];
                            l.entries[e] = entry;
                            recordSlots.emplace(entry, std::make_pair(li, e));
                        }
                    }
                    eraseGeneration = cache.eraseGeneration;
                    snapshotGeneration = std::numeric_limits<uint64_t>::max();
                }
                for (auto &l : layers) {
                    l.candidateEntry = nullptr;
                    l.candidateExpert = -1;
                    l.candidateWasCold = false;
                }
                if (hasNvfp4Layer) {
                    for (size_t li = 0; li < layers.size(); ++li) {
                        auto &l = layers[li];
                        if (l.weights[2]->dataType != NVFP4) continue;
                        FastllmCudaSetDevice(l.device);
                        for (size_t e = 0; e < l.entries.size(); ++e) {
                            auto *gpu = l.entries[e]->Cuda(l.device);
                            if (gpu) {
                                // Prefill may have repacked a resident record. Restore
                                // it before leasing addresses, never while GPU waits.
                                FastllmCudaSetDiskMxfp4MarlinLayout(*gpu->gate, false);
                                FastllmCudaSetDiskMxfp4MarlinLayout(*gpu->down, false);
                            }
                        }
                    }
                }
                if (snapshotGeneration != cache.cudaGeneration) {
                    if (snapshotGeneration == std::numeric_limits<uint64_t>::max() ||
                        cache.cudaGeneration - snapshotGeneration > cache.cudaChanges.size()) {
                        for (size_t li = 0; li < layers.size(); ++li)
                            for (size_t e = 0; e < layers[li].entries.size(); ++e)
                                writeSlot(li, e);
                    } else {
                        for (auto gen = snapshotGeneration + 1; gen <= cache.cudaGeneration; ++gen) {
                            auto *entry = cache.cudaChanges[gen % cache.cudaChanges.size()];
                            const auto range = recordSlots.equal_range(entry);
                            for (auto it = range.first; it != range.second; ++it)
                                writeSlot(it->second.first, it->second.second);
                        }
                    }
                    snapshotGeneration = cache.cudaGeneration;
                }
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    preparation = Preparation::Ready;
                    changed.notify_all();
                }
                for (auto &l : layers) {
                    if (!l.gpu->Published()) {
                        unsigned spins = 0;
                        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
                        while (!l.gpu->Published() && !cancel.load(std::memory_order_acquire)) {
                            if (++spins <= 32768u) {
#if defined(__x86_64__) || defined(__i386__)
                                asm volatile("pause" ::: "memory");
#elif defined(__aarch64__)
                                asm volatile("yield" ::: "memory");
#endif
                            } else {
                                if ((spins & 1023u) == 0 && std::chrono::steady_clock::now() > deadline)
                                    throw std::runtime_error("Disk graph publication timed out");
                                std::this_thread::yield();
                            }
                        }
                    }
                    try {
                        if (!error && !cancel)
                            Compute(l, cache);
                    } catch (...) {
                        if (!error)
                            error = std::current_exception();
                    }
                    // A callback may fail after submitting CUDA work. Release
                    // every remaining wait node so the caller can drain it.
                    if (error || cancel)
                        std::fill_n(l.gpu->Request().output, size_t(l.rows) * l.topk * l.hidden, 0.f);
                    l.gpu->Complete();
                }
                {
                    std::unique_lock<std::mutex> lock(mutex);
                    wake.wait(lock, [&] { return retired; });
                }
                // The caller has retired every graph reader. Cache promotion
                // may now issue CUDA and recycle records without stale pointers.
                if (!error && !cancel) {
                    int swaps = 0;
                    for (auto &l : layers)
                        if (l.candidateEntry) {
                            const int device = l.device;
                            FastllmCudaSetDevice(device);
                            auto &entry = *l.candidateEntry;
                            if (!entry.cpu || entry.Cuda(device))
                                continue;
                            const auto bytes = entry.cpu->gate->GetBytes() + entry.cpu->down->GetBytes();
                            const auto budget = GetMoeCudaCacheDeviceBytes(device);
                            if (bytes > budget) continue;
                            std::unique_ptr<DiskCachedExpert> recycled;
                            if (l.weights[2]->dataType == DATA_GGUF_FORMAT && GetMoeCpuCacheBytes() &&
                                !DiskCudaRecordAvailable(bytes, device, cache.clock)) {
                                // Fragmented capacity is not a free slot. Trade equal-sized
                                // packed records only after every graph reader has retired.
                                // Bound synchronization and PCIe traffic per replay.
                                if (swaps >= 1) continue;
                                DiskExpertEntry *cold = nullptr;
                                for (auto *other : cache.Heap(device)) {
                                    auto *slot = other->Cuda(device);
                                    if (slot && slot->packedCuda && slot->cudaRecord &&
                                        slot->gate->GetBytes() + slot->down->GetBytes() == bytes &&
                                        (!cold || cache.Colder(other, cold))) cold = other;
                                }
                                if (!cold || entry.Heat(cache.Epoch()) <= cold->Heat(cache.Epoch()) + 16 ||
                                    cache.clock - cold->cudaAdmissionClock < DiskMoeReplacementCost::residenceWindow)
                                    continue;
                                cache.DemoteExpert(*cold, device, &entry);
                                cache.Evict(*cold, device, &recycled);
                                ++swaps;
                            } else if (!cache.CanonicalReplacementPays(entry, device, bytes) ||
                                       !cache.MakeRoom(&entry, device, bytes, budget, &recycled)) {
                                continue;
                            }
                            const bool native =
                                l.weights[2]->dataType == NVFP4 || l.weights[2]->dataType == FP8_E4M3;
                            auto candidate = native ? DiskCudaExpert(*entry.cpu, MoeGateSwiglu, false,
                                                                     l.weights[2]->dataType == FP8_E4M3)
                                                    : cache.TakeCpu(entry);
                            AssertInFastLLM(bool(candidate), "Disk graph cache conversion rejected");
                            bool uploaded = false;
                            cache.retiredCpuBytes +=
                                UploadDiskExpert(*candidate, device, uploaded, std::move(recycled), &entry);
                            FastllmCudaSyncCurrentThreadStream();
                            if (uploaded || !native)
                                cache.FinishPromotion(entry, candidate, device, uploaded);
                        }
                }
                cache.ReclaimCpu();
                dsv41::graphCpuHits += cache.stats.cpuHits - before.cpuHits;
                dsv41::graphGpuHits += cache.stats.cudaHits - before.cudaHits;
                dsv41::graphMisses += cache.stats.misses - before.misses;
                dsv41::graphPromotions += cache.stats.uploads - before.uploads;
            } catch (...) {
                if (!error)
                    error = std::current_exception();
                for (auto &l : layers) {
                    std::fill_n(l.gpu->Request().output, size_t(l.rows) * l.topk * l.hidden, 0.f);
                    l.gpu->Complete();
                }
                std::unique_lock<std::mutex> lock(mutex);
                if (preparation == Preparation::Pending)
                    preparation = Preparation::Failed;
                changed.notify_all();
                wake.wait(lock, [&] { return retired; });
            }
            {
                std::lock_guard<std::mutex> lock(mutex);
                finished = true;
                pending = false;
                changed.notify_all();
            }
        }
    }
};
DiskMoeV41Graph::DiskMoeV41Graph() : impl(new Impl) {}
DiskMoeV41Graph::~DiskMoeV41Graph() = default;
static bool SupportsDiskMoeGraph(const std::vector<Data *> &w, bool standardFp8) {
    if (w.size() < 4 || w.size() % 2 || !w[2] || !w[3])
        return false;
    if ((w[2]->dataType == FP8_E4M3) != standardFp8)
        return false;
    for (size_t i = 2; i < w.size(); i += 2)
        if (!w[i] || !w[i + 1] || !w[i]->isDiskWeight || !w[i + 1]->isDiskWeight ||
            (!DiskV41GGUFPair(*w[i], *w[i + 1]) && !DiskGraphNativePair(*w[i], *w[i + 1])) ||
            w[i]->dataType != w[2]->dataType || w[i + 1]->dataType != w[3]->dataType ||
            w[i]->ggmlType != w[2]->ggmlType || w[i + 1]->ggmlType != w[3]->ggmlType ||
            w[i]->dims != w[2]->dims || w[i + 1]->dims != w[3]->dims)
            return false;
    return true;
}
bool DiskMoeV41Graph::Supports(const std::vector<Data *> &weights) {
    return SupportsDiskMoeGraph(weights, false);
}
bool DiskMoeV41Graph::RegisterStandardFp8(const std::vector<Data *> &weights) {
    if (!SupportsDiskMoeGraph(weights, true))
        return false;
    auto &cache = GetDiskExpertCache();
    auto guard = cache.Lock();
    for (size_t i = 2; i < weights.size(); i += 2)
        cache.entries[weights[i]].standardFp8 = true;
    return true;
}
void *DiskMoeV41Graph::Add(const Data &input, const Data &index, const Data &score, Data &output,
                           const std::vector<Data *> &weights, float limit, const void *sharedGraph) {
    if (!SupportsDiskMoeGraph(weights, input.dataType == FLOAT32) || weights[0] || weights[1] ||
        impl->worker.joinable())
        return nullptr;
    auto gpu = FastllmCudaDiskV41Graph::Create(
        input, index, score, output, weights[2]->dataType, weights[2]->ggmlType, weights[3]->ggmlType,
        weights[3]->dims[1], weights.size() / 2 - 1, weights[2]->GetBytes(),
        weights[2]->GetBytes() + weights[3]->GetBytes(), limit, sharedGraph);
    if (!gpu)
        return nullptr;
    void *graph = gpu->Graph();
    impl->layers.push_back({weights, {}, std::move(gpu), input.dims[0], input.dims[1], index.dims[1],
                            FastllmCudaGetDevice(), limit});
    return graph;
}
bool DiskMoeV41Graph::Launch(const std::function<bool()> &launch) {
    auto &s = *impl;
    if (s.layers.empty())
        return launch();
    if (!s.worker.joinable())
        s.worker = std::thread([&s] { s.Run(); });
    bool prepared = false;
    {
        std::unique_lock<std::mutex> lock(s.mutex);
        AssertInFastLLM(!s.pending, "Disk graph already in flight");
        for (auto &l : s.layers)
            l.gpu->Reset();
        s.error = nullptr;
        s.cancel = false;
        s.preparation = Impl::Preparation::Pending;
        s.finished = s.retired = false;
        s.pending = true;
        s.wake.notify_one();
        s.changed.wait(lock, [&] { return s.preparation != Impl::Preparation::Pending; });
        prepared = s.preparation == Impl::Preparation::Ready;
    }
    bool ok = false;
    std::exception_ptr failure;
    try {
        // A failed preparation has not leased a complete record table. Retire
        // the worker and propagate its exception without submitting CUDA.
        if (prepared)
            ok = launch();
    } catch (...) {
        failure = std::current_exception();
    }
    if (prepared) {
        s.cancel = !ok || bool(failure) || FastllmCudaGetThreadError();
        try {
            // Drain even a failed callback: it may already have launched the
            // graph. The worker keeps cache records leased until this returns.
            std::set<int> devices;
            for (const auto &layer : s.layers) devices.insert(layer.device);
            if (devices.size() == 1 && *devices.begin() == FastllmCudaGetDevice())
                FastllmCudaSyncCurrentThreadStream();
            else for (int device : devices) FastllmCudaSyncDevice(device);
        } catch (...) {
            if (!failure)
                failure = std::current_exception();
        }
    }
    {
        std::unique_lock<std::mutex> lock(s.mutex);
        s.cancel = !ok || bool(failure) || FastllmCudaGetThreadError();
        s.retired = true;
        s.wake.notify_all();
        s.changed.wait(lock, [&] { return s.finished; });
        if (!failure)
            failure = s.error;
    }
    if (failure)
        std::rethrow_exception(failure);
    return ok && !FastllmCudaGetThreadError();
}
#else
struct DiskMoeV41Graph::Impl {};
DiskMoeV41Graph::DiskMoeV41Graph() : impl(new Impl) {}
DiskMoeV41Graph::~DiskMoeV41Graph() = default;
bool DiskMoeV41Graph::RegisterStandardFp8(const std::vector<Data *> &) {
    return false;
}
bool DiskMoeV41Graph::Supports(const std::vector<Data *> &) {
    return false;
}
void *DiskMoeV41Graph::Add(const Data &, const Data &, const Data &, Data &, const std::vector<Data *> &,
                           float, const void *) {
    return nullptr;
}
bool DiskMoeV41Graph::Launch(const std::function<bool()> &launch) {
    return launch();
}
#endif
} // namespace fastllm
