// Fixed contiguous request slots preserve the existing attention kernels. The
// remaining serving allocations use a bounded, coalescing backing arena under
// the ordinary CUDA cache; graph pins and stream ordering remain unchanged.
#ifdef USE_CUDA
namespace {
struct V41RequestStorage : std::enable_shared_from_this<V41RequestStorage> {
    struct Entry { int layer, part, rows, width; DataType type; size_t offset; };
    int device;
    size_t slotBytes = 0;
    Data storage;
    std::vector<Entry> entries;
    // One placement per PP writer, or one replica on every dense TP rank.
    std::vector<int> devices, writers;
    bool replicated = false;
    std::vector<std::shared_ptr<void>> mappings;
    std::vector<cuda::TieredMapping> lenders;
    std::weak_ptr<cuda::ExpertLoan> loan;
    std::vector<bool> used;
    std::mutex mutex;
    struct Lease {
        std::shared_ptr<V41RequestStorage> owner;
        int slot;
        Lease(std::shared_ptr<V41RequestStorage> owner, int slot) : owner(std::move(owner)), slot(slot) {}
        ~Lease() {
            CudaDeviceScope restore;
            for (int rank : owner->devices) FastllmCudaSyncDevice(rank);
            std::lock_guard<std::mutex> guard(owner->mutex);
            owner->used[slot] = false;
        }
    };
    void ReserveTokens(const std::shared_ptr<void> &reservation, size_t tokens) {
        if (!reservation) return;
        if (auto current = loan.lock()) {
            const auto lease = std::static_pointer_cast<Lease>(reservation);
            if (lease->owner.get() != this) throw std::logic_error("KV loan owner mismatch");
            // The same margin as the compressed allocation covers speculative writes.
            current->reserve(lease->slot, tokens + 256);
        }
    }
    explicit V41RequestStorage(int device, int slots) : device(device), devices{device}, used(slots, false) {}
    void Add(int layer, int part, int rows, int width, DataType type) {
        entries.push_back({layer, part, rows, width, type, slotBytes});
        const size_t bytes = (size_t)rows * width * (type == BFLOAT16 ? 2 : type == FLOAT32 ? 4 : 1);
        slotBytes += (bytes + 255) / 256 * 256;
    }
    void Allocate() {
        AssertInFastLLM(slotBytes > 0 && slotBytes <= INT_MAX, "DeepSeekV41 KV slot is too large");
        storage.dataType = INT8; storage.UpdateUnitSize();
        storage.dataDevice = CUDA; storage.dataDeviceIds = {device};
        storage.directMemory = true;
        storage.Resize({(int)used.size(), (int)slotBytes});
        storage.Allocate(false);
    }
    bool HasFreeSlot() {
        std::lock_guard<std::mutex> guard(mutex);
        return std::find(used.begin(), used.end(), false) != used.end();
    }
    std::shared_ptr<void> Reserve() {
        std::lock_guard<std::mutex> guard(mutex);
        int slot = std::find(used.begin(), used.end(), false) - used.begin();
        if (slot == (int)used.size()) return {};
        auto lease = std::make_shared<Lease>(shared_from_this(), slot);
        used[slot] = true;
        return lease;
    }
    void Bind(const std::shared_ptr<DeepSeekV41RequestState> &state, std::shared_ptr<void> reservation) {
        if (state->storageLease) {
            if (mappings.empty()) return;
            const Data &first = state->layers.at(entries.front().layer).compressedKV;
            if (first.cudaData || first.multiDeviceData) return;
            reservation = state->storageLease; // reset of the same request
        }
        if (!reservation) reservation = Reserve();
        if (!reservation) throw std::runtime_error("DeepSeekV41 request storage was not admitted");
        auto lease = std::static_pointer_cast<Lease>(reservation);
        if (lease->owner.get() != this) throw std::logic_error("DeepSeekV41 request storage owner mismatch");
        const int slot = lease->slot;
        ReserveTokens(reservation, state->totalLen);
        ++state->storageRevision;
        state->storageLease = std::move(reservation);
        const size_t copies = replicated ? devices.size() : 1;
        size_t mapping = size_t(slot) * entries.size() * copies;
        for (const auto &entry : entries) {
            auto &layer = state->layers.at(entry.layer);
            Data *parts[] = {&layer.windowKV, &layer.compressedKV, &layer.indexK,
                             &layer.rawTailKV, &layer.rawTailScore};
            Data &data = *parts[entry.part];
            const int writer = writers.empty() ? device : writers[entry.layer];
            auto pointer = [&](size_t rank) -> void * {
                return mappings.empty() ? (uint8_t *)storage.cudaData + slot * slotBytes + entry.offset :
                    mappings.at(mapping + rank).get();
            };
            int live = 0;
            if (!mappings.empty() && data.cpuData) {
                // RestoreState runs before admission and leaves a CPU snapshot.
                // Only the admitted request can acquire a physical KV slot.
                live = layer.compressedBlocks;
                AssertInFastLLM(data.dataType == entry.type && data.dims.size() == 3 &&
                    data.dims[2] == entry.width && live <= entry.rows && live <= data.dims[1],
                    "DeepSeekV41 KVMem incompatible prefix");
                for (size_t i = 0; i < copies; ++i) {
                    CudaDeviceScope scope(std::vector<int>{replicated ? devices[i] : writer});
                    FastllmCudaCopyFromHostToDevice(pointer(i), data.cpuData, size_t(live) * entry.width * data.unitSize);
                }
                data.FreeSpace();
            }
            AssertInFastLLM(!data.cudaData && !data.cpuData, "DeepSeekV41 KV slot must bind before restore");
            data.dataType = entry.type; data.UpdateUnitSize();
            data.SetKVCache();
            auto bind = [&](Data &local, size_t rank) {
                local.cudaData = pointer(rank);
                // Expansion strides describe capacity even at zero live rows.
                local.Resize({1, entry.rows, entry.width});
                local.expansionDims = local.dims;
                local.expansionSize = size_t(entry.rows) * entry.width;
                local.expansionBytes = local.expansionSize * local.unitSize;
                if (entry.part != 0) local.Resize({1, live, entry.width});
            };
            if (replicated) {
                data.Resize({1, 0, entry.width});
                PrepareMultiCudaReplicatedData(data, devices, false);
                for (size_t i = 0; i < copies; ++i) {
                    auto &local = *data.multiDeviceDatas.at(devices[i]);
                    local.cudaDataBorrowed = true;
                    local.directMemory = true;
                    bind(local, i);
                }
                V41SyncRootFromReplica(data, devices);
            } else {
                data.dataDevice = CUDA; data.dataDeviceIds = {writer};
                data.isFake = true;
                bind(data, 0);
            }
            mapping += copies;
        }
    }
};
}

// All replicas remain contiguous for the attention and verifier kernels. One
// pooled block per rank holds the request's KV and index slices across layers.
struct DeepSeekV41TpCacheStorage {
    std::map<int, void *> blocks;
    size_t capacity = 0;

    // A request can end early. Wait for all readers, including peer ranks,
    // before returning its slot to the model.
    void Wait() const {
        const int original = FastllmCudaGetDevice();
        for (auto [device, block] : blocks)
            if (block) FastllmCudaSyncDevice(device);
        FastllmCudaSetDevice(original);
    }

    ~DeepSeekV41TpCacheStorage() {
        const int original = FastllmCudaGetDevice();
        for (auto [device, block] : blocks) {
            if (!block) continue;
            FastllmCudaSetDevice(device);
            FastllmCudaDirectFree(block);
        }
        FastllmCudaSetDevice(original);
    }

    bool Allocate(const std::vector<int> &devices, size_t bytes) {
        const int original = FastllmCudaGetDevice();
        auto status = FASTLLM_CUDA_TRY_MALLOC_SUCCESS;
        for (int device : devices) {
            FastllmCudaSetDevice(device);
            status = FastllmCudaTryDirectMalloc(&blocks[device], bytes);
            if (status != FASTLLM_CUDA_TRY_MALLOC_SUCCESS) break;
        }
        FastllmCudaSetDevice(original);
        AssertInFastLLM(status != FASTLLM_CUDA_TRY_MALLOC_ERROR, "DeepSeekV41 TP KV reserve failed");
        if (status != FASTLLM_CUDA_TRY_MALLOC_SUCCESS) return false;
        capacity = bytes;
        return true;
    }
};

void DeepSeekV41Model::ReserveTpPrefillCache(ForwardWorkspace &f) {
    for (size_t i = 0; i < f.inputSegments.size(); ++i) {
        const auto &seg = f.inputSegments[i];
        // DSpark also supplies scratch while collecting draft features on
        // ordinary prefill. Only verifier rows carry provisional KV writes.
        if (seg.startPos || seg.seqlen <= 1 || (seg.spec && seg.spec->deferWindow) ||
            seg.state->tpCacheStorage || seg.state->storageLease) continue;
        const auto &config = f.generationConfigsIn[i];
        const int64_t prompt = std::max<int64_t>(config.input_token_length,
            int64_t(seg.seqlen) + std::max(0, config.prefill_chunk_remaining));
        // A large generation limit is a ceiling. Bound optional headroom by
        // the ordinary cache growth policy and let longer generations grow.
        const int64_t extra = std::min<int64_t>(std::max(0, config.output_token_limit),
                                                std::max<int64_t>(256, prompt / 2));
        const int64_t tokens = std::min<int64_t>(max_positions > 0 ? max_positions : INT_MAX,
            prompt + extra + (v41DsparkEnabled ? v41DsparkBlockSize : 0));
        struct Slice { Data *cache; int rows, width; size_t offset; DataType type; };
        std::vector<Slice> slices;
        size_t bytes = 0;
        const int compressed = f.fp4KV ? head_dim_full / 2 + head_dim_full / 16 :
                               f.fp8KV ? head_dim_full + head_dim_full / 32 : head_dim_full;
        const int index = (f.fp4KV || f.preferPackedIndex ? index_head_dim / 2 : index_head_dim) +
                          (f.quantKV || f.preferPackedIndex ? index_head_dim / 32 : 0);
        for (int layer = 0; layer < block_cnt; ++layer) {
            if (!attentionLayout[layer].writesKV) continue;
            const int ratio = std::max(1, attentionLayout[layer].ratio);
            const int64_t rows = ((tokens + ratio - 1) / ratio + 255) / 256 * 256;
            if (rows > INT_MAX) { slices.clear(); break; }
            auto add = [&](Data &cache, int width, bool packed) {
                slices.push_back({&cache, int(rows), width, bytes, packed ? INT8 : BFLOAT16});
                bytes += size_t(rows) * width * (packed ? 1 : 2);
            };
            auto &cache = seg.state->layers.at(layer);
            add(cache.compressedKV, compressed, f.quantKV);
            if (attentionLayout[layer].computesIndex) add(cache.indexK, index, f.quantKV || f.preferPackedIndex);
        }
        if (slices.empty() || std::any_of(slices.begin(), slices.end(), [](const Slice &s) {
                return s.cache->multiDeviceData || !s.cache->dims.empty() || s.cache->cudaData ||
                       s.cache->cpuData || s.cache->isFake;
            })) continue;
        std::shared_ptr<DeepSeekV41TpCacheStorage> storage;
        {
            std::lock_guard<std::mutex> guard(v41StateMutex);
            // Slots belong to this model and never consume a temporary compute
            // buffer. Keep at most one per admitted sequence.
            auto best = v41TpCacheSlots.end(), idle = best;
            for (auto it = v41TpCacheSlots.begin(); it != v41TpCacheSlots.end(); ++it) {
                if (it->use_count() != 1) continue;
                if (idle == v41TpCacheSlots.end() || (*it)->capacity < (*idle)->capacity) idle = it;
                if ((*it)->capacity >= bytes && (*it)->blocks.size() == f.tpDevices.size() &&
                    std::all_of(f.tpDevices.begin(), f.tpDevices.end(), [&](int d) { return (*it)->blocks.count(d); }) &&
                    (best == v41TpCacheSlots.end() || (*it)->capacity < (*best)->capacity)) best = it;
            }
            if (best != v41TpCacheSlots.end()) {
                storage = *best;
            } else {
                if (idle != v41TpCacheSlots.end()) v41TpCacheSlots.erase(idle);
                if (v41TpCacheSlots.size() >= size_t(std::max(1, maxBatch))) continue;
                storage = std::make_shared<DeepSeekV41TpCacheStorage>();
                if (!storage->Allocate(f.tpDevices, bytes)) continue;
                v41TpCacheSlots.push_back(storage);
            }
        }
        seg.state->tpCacheStorage = std::shared_ptr<DeepSeekV41TpCacheStorage>(
            storage.get(), [storage](DeepSeekV41TpCacheStorage *) { storage->Wait(); });
        for (const auto &slice : slices) {
            Data &cache = *slice.cache;
            cache.dataType = slice.type;
            cache.UpdateUnitSize();
            cache.Resize({1, 0, slice.width});
            PrepareMultiCudaReplicatedData(cache, f.tpDevices, false);
            for (int device : f.tpDevices) {
                Data &local = *cache.multiDeviceDatas.at(device);
                local.cudaData = static_cast<uint8_t *>(storage->blocks.at(device)) + slice.offset;
                local.cudaDataBorrowed = true;
                // If generation exceeds the reserved range, Expansion owns
                // its new allocation and leaves this original slice borrowed.
                local.directMemory = true;
                local.Resize({1, slice.rows, slice.width});
                local.expansionDims = local.dims;
                local.expansionSize = size_t(slice.rows) * slice.width;
                local.expansionBytes = local.expansionSize * local.unitSize;
                local.Resize({1, 0, slice.width});
            }
            V41SyncRootFromReplica(cache, f.tpDevices);
        }
    }
}
#endif

bool DeepSeekV41Model::HasFreeRequestStorage() const {
#ifdef USE_CUDA
    return v41RequestStorage && std::static_pointer_cast<V41RequestStorage>(v41RequestStorage)->HasFreeSlot();
#else
    return false;
#endif
}

std::shared_ptr<void> DeepSeekV41Model::ReserveRequestStorage() {
#ifdef USE_CUDA
    if (v41RequestStorage) return std::static_pointer_cast<V41RequestStorage>(v41RequestStorage)->Reserve();
#endif
    return {};
}

void DeepSeekV41Model::ConfigureKvMem(const KvMemConfig &config) {
    if (mainLoop || autoWarmupRunning.load() || kvMemLocked || v41RequestStorage)
        throw std::invalid_argument("DeepSeekV41 KVMem must be configured once before warmup");
    if (!config.enabled) return;
#if defined(USE_CUDA) && !defined(USE_ROCM) && defined(__linux__)
    if (!V41DeviceMapUsesCuda(deviceMap) ||
        v41AttentionDP != 1 || GetKVCacheInCPU() || IsPDDecode() || GetFastllmEnv().skipWarmup ||
        V41ReferenceMathEnabled() || config.slidingHostTokens)
        throw std::invalid_argument("DeepSeekV41 KVMem requires CUDA, native attention without DP and warmup");
    if (maxBatch < 1 || config.maxTokens <= 0 || config.maxTokens > max_positions ||
        config.residentTokens <= 0 || config.residentTokens > config.maxTokens ||
        config.prefillTokens <= 0 || config.maxTokens > INT_MAX - 512)
        throw std::invalid_argument("DeepSeekV41 KVMem requires max_batch >= 1 and 0 < resident_tokens <= max_tokens <= context");

    // Configure runs before the executor has necessarily published the
    // multicuda rank set. Use the model's map, never a previous model's.
    const bool tp = V41DeviceMapUsesMultiCuda(deviceMap);
    std::vector<int> devices, writers;
    if (tp) {
        std::map<int, int> ratios;
        devices = ParseDeviceIds(deviceMap.begin()->first, "multicuda", ratios);
        const int visible = FastllmCudaGetDeviceCount();
        if (deviceMap.size() != 1 || devices.size() < 2 ||
            std::set<int>(devices.begin(), devices.end()).size() != devices.size() ||
            std::any_of(devices.begin(), devices.end(), [visible](int d) { return d < 0 || d >= visible; }))
            throw std::invalid_argument("DeepSeekV41 KVMem requires distinct CUDA TP ranks");
    } else if (deviceMap.size() == 1) {
        // BuildCudaPrefillStages deliberately rejects single-device maps.
        const auto &name = deviceMap.begin()->first;
        const bool ordinal = name.size() > 5 && name.rfind("cuda:", 0) == 0 &&
                             name.find_first_not_of("0123456789", 5) == std::string::npos;
        const int device = name == "cuda" ? 0 : ordinal ? std::stoi(name.substr(5)) : -1;
        if (device < 0 || device >= FastllmCudaGetDeviceCount())
            throw std::invalid_argument("DeepSeekV41 KVMem requires a CUDA ordinal");
        devices.push_back(device);
    } else {
        std::vector<CudaPrefillStage> stages;
        if (!BuildCudaPrefillStages(deviceMap, block_cnt, stages))
            throw std::invalid_argument("DeepSeekV41 KVMem requires CUDA stages");
        writers.resize(block_cnt);
        for (const auto &stage : stages) {
            devices.push_back(stage.device);
            for (int l = stage.firstLayer; l < stage.endLayer; ++l) {
                writers[l] = stage.device;
                if (attentionLayout[l].ratio && attentionLayout[l].kvSource < stage.firstLayer)
                    throw std::invalid_argument("DeepSeekV41 KVMem: split PP at a compressed KV writer or use TP");
            }
        }
    }
    CudaDeviceScope restore;
    auto pool = std::make_shared<V41RequestStorage>(devices.front(), maxBatch);
    pool->devices = devices;
    pool->replicated = tp;
    pool->writers = writers;
    const bool lend = !tp && devices.size() == 1 && maxBatch == 1 &&
        executionMode == ExecutionMode::Hybrid && FastllmCudaMoeCacheRequested() && !GetMoeCpuCacheBytes();
    const bool fp4 = kvCacheDataType == FP4_E2M1;
    const bool packed = fp4 || kvCacheDataType == FP8_E4M3;
    const int width = fp4 ? head_dim_full / 2 + head_dim_full / 16 :
                      packed ? head_dim_full + head_dim_full / 32 : head_dim_full;
    // Keep the sliding ring, index scores/keys, raw tails and draft on GPU.
    // Map only unique compressed writers. A live speculative transaction can
    // append candidates before committing the accepted prefix.
    uint64_t host = 0;
    struct Usage { uint64_t local = 0, remote = 0; int writers = 0; };
    std::map<int, Usage> usage;
    for (int slot = 0; slot < maxBatch; ++slot) {
        for (int l = 0; l < block_cnt; ++l) {
            if (!attentionLayout[l].writesKV) continue;
            const int ratio = std::max(1, attentionLayout[l].ratio);
            const int rows = 1 + (config.maxTokens + 255) / ratio;
            const int resident = 1 + (config.residentTokens - 1) / ratio;
            if (!slot) pool->Add(l, 1, rows, width, packed ? INT8 : BFLOAT16);
            const size_t stride = width * (packed ? 1 : 2);
            for (int device : devices) {
                if (!writers.empty() && writers[l] != device) continue;
                FastllmCudaSetDevice(device);
                size_t local = 0, remote = 0;
                cuda::TieredMapping lender;
                auto data = cuda::TieredBuffer(device, resident * stride, rows * stride, local, remote,
                                               lend ? &lender : nullptr);
                if (lender.owner) {
                    lender.stride = stride;
                    lender.ratio = ratio;
                    pool->lenders.emplace_back(std::move(lender));
                }
                if (!data) throw std::runtime_error("DeepSeekV41 KVMem: CUDA host NUMA VMM mapping failed on cuda:" +
                                                    std::to_string(device));
                auto &u = usage[device];
                u.local += local;
                u.remote += remote;
                u.writers += !slot;
                host += remote;
                if (host > config.hostBytes) throw std::invalid_argument("DeepSeekV41 KVMem: insufficient host_mib");
                pool->mappings.emplace_back(std::move(data));
            }
        }
    }
    if (pool->entries.empty()) throw std::invalid_argument("DeepSeekV41 KVMem: no compressed KV writers");
    // Reserve address space for aliases only. Do not grow the physical cache.
    if (!pool->lenders.empty()) SetMoeCudaCacheReserve(devices.front(), UINT64_MAX);
    kvMemConfig = config;
    kvMemConfig.hostBytes = host;
    v41RequestStorage = pool;
    tokensLimit = promptLimit = config.maxTokens;
    for (auto &[device, u] : usage)
        printf("[DeepSeekV41 KVMem] GPU %d: %d slots, %d writers, %d/%d tokens, compressed KV %.2f MiB device + %.2f MiB host.\n",
            device, maxBatch, u.writers, config.residentTokens, config.maxTokens, u.local / 1048576., u.remote / 1048576.);
#else
    throw std::invalid_argument("DeepSeekV41 KVMem requires Linux CUDA with host NUMA VMM support");
#endif
}

void DeepSeekV41Model::PrepareRequestStorage(const std::shared_ptr<DeepSeekV41RequestState> &state,
                                           std::shared_ptr<void> reservation) {
#ifdef USE_CUDA
    if (v41RequestStorage) std::static_pointer_cast<V41RequestStorage>(v41RequestStorage)->Bind(state, std::move(reservation));
#endif
}

bool DeepSeekV41Model::TryAdmitResponseContext(ResponseContext *context) {
#ifdef USE_CUDA
    if (kvMemConfig.enabled) {
        ReleaseRetiredStates();
        return HasFreeRequestStorage();
    }
    if (!v41ServingReservations.empty()) {
        // Cancellation can retire the last live request without another
        // finished context or forward to drain its deferred storage.
        ReleaseRetiredStates();
        auto state = GetOrCreateState(context->pastKeyValues, false);
        return v41AttentionParallel->Place(state, (maxBatch + v41AttentionDP - 1) / v41AttentionDP, true) >= 0;
    }
#endif
    return true;
}

void DeepSeekV41Model::BindKvLoans() {
#ifdef USE_CUDA
    if (!kvMemConfig.enabled || !v41RequestStorage) return;
    auto pool = std::static_pointer_cast<V41RequestStorage>(v41RequestStorage);
    if (!pool->lenders.empty())
        pool->loan = cuda::BindExpertLoan(weights, pool->device, pool->lenders, pool->used.size());
#endif
}

void DeepSeekV41Model::PrepareServingMemory() {
#ifdef USE_CUDA
    // Other execution modes retain their existing allocator. Start with the
    // independently owned DP attention caches; TP and speculative rollback can
    // adopt the same storage contract without changing the general allocator.
    if (executionMode != ExecutionMode::Gpu || !v41AttentionParallel ||
        v41DsparkEnabled || v41AttentionParallel->runtime.Layout().attentionTP != 1 ||
        !v41ServingReservations.empty() || maxBatch <= 0 || max_positions <= 0) return;
    auto &parallel = *v41AttentionParallel;
    const auto &layout = parallel.runtime.Layout();
    const int slots = (maxBatch + layout.attentionDP - 1) / layout.attentionDP;
    const bool packed = kvCacheDataType == FP8_E4M3 || kvCacheDataType == FP4_E2M1;
    const bool fp4 = kvCacheDataType == FP4_E2M1;
    const int windowWidth = head_dim_full + head_dim_full / 32;
    const int compressedWidth = fp4 ? head_dim_full / 2 + head_dim_full / 16 : windowWidth;
    const int indexWidth = (fp4 ? index_head_dim / 2 : index_head_dim) + index_head_dim / 32;
    std::vector<std::shared_ptr<V41RequestStorage>> pools;
    for (int device : layout.devices) {
        auto pool = std::make_shared<V41RequestStorage>(device, slots);
        for (int layer = 0; layer < block_cnt; ++layer) {
            pool->Add(layer, 0, window_size, packed ? windowWidth : head_dim_full, packed ? INT8 : BFLOAT16);
            if (!attentionLayout[layer].writesKV) continue;
            const int ratio = std::max(1, attentionLayout[layer].ratio);
            const int rows = (max_positions + ratio - 1) / ratio;
            pool->Add(layer, 1, rows, packed ? compressedWidth : head_dim_full, packed ? INT8 : BFLOAT16);
            if (attentionLayout[layer].computesIndex)
                pool->Add(layer, 2, rows, packed ? indexWidth : index_head_dim, packed ? INT8 : BFLOAT16);
            if (ratio > 1) {
                pool->Add(layer, 3, ratio, head_dim_full, FLOAT32);
                pool->Add(layer, 4, ratio, head_dim_full, FLOAT32);
            }
        }
        pools.push_back(std::move(pool));
    }
    for (int device : layout.devices) FastllmCudaSyncDevice(device);
    FastllmCudaClearBigBufferAll();
    auto free = FastllmCudaGetFreeSizes(), total = FastllmCudaGetTotalSizes();
    const double ratio = GetGpuMemRatio();
    AssertInFastLLM(ratio > 0 && ratio <= 1, "Invalid DeepSeekV41 GPU memory ratio");
    for (size_t rank = 0; rank < pools.size(); ++rank) {
        const int device = layout.devices[rank];
        const int64_t available = free.at(device) - (int64_t)(total.at(device) * (1 - ratio));
        const int64_t kv = pools[rank]->slotBytes * slots;
        AssertInFastLLM(available > kv + (1LL << 30),
            "DeepSeekV41 fixed KV/workspace budget does not fit; reduce max_batch or max_context_length");
    }
    const int original = FastllmCudaGetDevice();
    for (size_t rank = 0; rank < pools.size(); ++rank) {
        const int device = layout.devices[rank];
        FastllmCudaSetDevice(device);
        pools[rank]->Allocate();
        parallel.models[rank]->v41RequestStorage = pools[rank];
        const int64_t kv = pools[rank]->slotBytes * slots;
        const int64_t workspace = free.at(device) - (int64_t)(total.at(device) * (1 - ratio)) - kv;
        v41ServingReservations.push_back(std::make_shared<CudaMemoryReservation>(device, workspace));
        printf("[DeepSeekV41 memory] GPU %d: %d fixed KV slots x %d tokens, KV %.2f MiB, bounded workspace %.2f MiB.\n",
               device, slots, max_positions, kv / 1048576.0, workspace / 1048576.0);
    }
    FastllmCudaSetDevice(original);
#endif
}
