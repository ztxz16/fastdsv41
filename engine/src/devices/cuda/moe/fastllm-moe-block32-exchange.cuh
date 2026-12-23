#pragma once
// Included inside namespace fastllm. The host matrix is sharded, gate/up
// interleaved, and has a scale byte per 16 payload bytes. A GPU record is
// planar. Swap bytes and scales only; never decode/requantize the payload.

static void StoreBlock32Home(const OffloadGroup &group, DeviceCache &cache, int key,
                             const uint8_t *record, cudaStream_t stream) {
    auto &shared = group.sharedLayout;
    auto *scratch = static_cast<uint8_t *>(cache.frequencyUpload.cudaData);
    for (int part : {0, 1}) {
        const auto &view = shared.weights[part];
        fastllm_prefill::RestorePlanarBlock32<<<256, 256, 0, stream>>>(
            reinterpret_cast<const uint4 *>(record + view.destinationOffset), scratch,
            view.rows, view.rowBytes / 17, part == 0);
        checkCudaErrors("MoE exchange restore block32", cudaGetLastError());
        const auto &shards = group.block32Weights[2 * key + part]->numasData;
        for (unsigned i = 0; i < shared.shards; ++i)
            checkCudaErrors("MoE exchange to host", cudaMemcpyAsync(shards[i], scratch + size_t(i) * view.shardBytes,
                view.shardBytes, cudaMemcpyDeviceToHost, stream));
    }
}

// Run after all readers of the previous step. Both the CPU shard directory
// and the stable device pointer table follow the new owner, including for
// captured mailbox graphs. PublishCacheAdmissions commits the visible slots.
static void SwapBlock32Home(OffloadGroup &group, DeviceCache &cache, int key, int slot,
                            uint8_t *record, cudaStream_t stream) {
    const int old = cache.exclusiveOwners.at(slot);
    const auto &shared = group.sharedLayout;
    const int n = 2 * shared.shards;
    const size_t bytes = shared.recordBytes;
    auto *incoming = static_cast<uint8_t *>(cache.frequencyUpload.cudaData) + bytes;
    AssertInFastLLM(cache.layerSlots.at(key / group.layout.experts).count &&
        cache.layerSlots.at(old / group.layout.experts).count && old != key && cache.frequencyUpload.expansionBytes >= 2 * bytes &&
        group.numaPointers.at(n * key) && !group.numaPointers.at(n * old), "Invalid MoE block32 exchange home");
    size_t offset = 0;
    for (int i = 0; i < n; ++i) {
        const size_t size = shared.weights[i / shared.shards].shardBytes;
        checkCudaErrors("MoE exchange from host", cudaMemcpyAsync(incoming + offset, group.numaPointers[n * key + i],
            size, cudaMemcpyHostToDevice, stream));
        offset += size;
    }
    StoreBlock32Home(group, cache, key, record, stream);
    AssertInFastLLM(cuda::CopySharedExpertRecord(shared, nullptr, incoming, incoming + shared.sourceBytes[0],
        nullptr, record, stream), "MoE exchange admission failed");
    checkCudaErrors("MoE exchange shards", cudaMemcpyAsync(cache.numaPointers + n * old, cache.numaPointers + n * key,
        n * sizeof(void *), cudaMemcpyDeviceToDevice, stream));
    checkCudaErrors("MoE exchange clear", cudaMemsetAsync(cache.numaPointers + n * key, 0, n * sizeof(void *), stream));
    for (int part : {0, 1}) TransferNumasHome(*group.block32Weights[2 * key + part], *group.block32Weights[2 * old + part]);
    for (int i = 0; i < n; ++i) std::swap(group.numaPointers[n * old + i], group.numaPointers[n * key + i]);
    cache.exclusiveOwners[slot] = key;
    ++cache.swaps;
    cache.uploadedExpertBytes += bytes;
    if (cache.frequencyStepUs > 0 && cache.frequencyRuntime) cache.frequencyUploadBytes += bytes;
}

static void ReleaseBlock32Exchange(OffloadGroup &group) {
    for (auto &item : group.deviceCaches) {
        if (!item.second || !item.second->ready) continue;
        CudaDeviceScope scope(std::vector<int>{item.first});
        checkCudaErrors("MoE block32 exchange drain", cudaDeviceSynchronize());
    }
    for (auto &item : group.deviceCaches) {
        if (!item.second || item.second->exclusiveOwners.empty()) continue;
        auto &cache = *item.second;
        CudaDeviceScope scope(std::vector<int>{cache.device});
        if (!group.discardBlock32) {
            for (size_t slot = 0; slot < cache.exclusiveOwners.size(); ++slot) {
                const int key = cache.exclusiveOwners[slot];
                for (int part : {0, 1}) AssertInFastLLM(RebuildNumasHome(*group.block32Weights[2 * key + part]),
                    "MoE block32 exchange cannot restore NUMA memory");
                StoreBlock32Home(group, cache, key, cache.records + slot * group.layout.recordStride, cudaStreamPerThread);
            }
            checkCudaErrors("MoE block32 exchange unmount", cudaStreamSynchronize(cudaStreamPerThread));
        }
        fprintf(stderr, "[Fastllm] Block32 exchange cuda:%d: %zu exclusive slots, %llu replacements.\n",
            cache.device, cache.exclusiveOwners.size(), (unsigned long long)cache.swaps);
    }
}

void MountBlock32Exchange(const std::vector<std::vector<Data *>> &tables, size_t workspaceBytes, bool draft) {
    const int limit = ExchangeLimit();
    const char *prefill = std::getenv("FASTLLM_MOE_PREFILL_CACHE");
    if (limit <= 0 || tables.empty() || Dsv41GpuCacheRequested() ||
        (prefill && !std::strcmp(prefill, "0"))) return;
    // The cache planner partitions a mixed GGUF trunk by storage. Only
    // the native block32 group has a reversible planar exchange layout.
    // Its keys and slots are numbered locally, not by model layer.
    OffloadGroup *group = nullptr;
    std::vector<const std::vector<Data *> *> layers;
    for (const auto &table : tables) {
        int local = -1;
        auto *owner = FindGroup(table.data(), int(table.size()), &local);
        if (!owner || !owner->layout.planarMxfp4) continue;
        if (!group) group = owner;
        if (owner != group || local != int(layers.size())) return;
        layers.push_back(&table);
    }
    if (!group || group->tableKeys.size() != layers.size() || !group->layout.deepSeekV41 ||
        !group->mappedWeights || !group->cpuDecodeReady || !group->layerLayouts.empty() ||
        !group->expertDevices.empty() ||
        !cuda::shared_weight_detail::ContiguousBlock32Planar(group->sharedLayout)) return;
    if (layers.size() != tables.size()) {
        // Only a linked family advances all format partitions in the same
        // decode step. Incomplete plans retain every host copy.
        if (draft || !group->family) return;
        for (const auto &table : tables) {
            auto *owner = FindGroup(table.data(), int(table.size()));
            if (!owner || owner->family != group->family) return;
        }
    }
    auto &shared = group->sharedLayout;
    if (shared.weights[0].rowGroups != 2 || shared.weights[1].rowGroups != 1 || shared.auxiliaryBytes) return;
    for (const auto &view : shared.weights)
        if (view.rowBytes % (8 * 17) || view.sourceOffset || view.tileRows != 1 ||
            view.rowStride != view.rowBytes || view.tileStride != view.rowBytes) return;
    std::lock_guard<std::mutex> guard(group->mutex);
    if (!group->block32Weights.empty() || group->tensorParallelRequested || group->exchange) return;
    const size_t bytes = group->layout.recordStride;
    if (!bytes || bytes > INT_MAX / 2 || bytes != shared.recordBytes ||
        size_t(shared.sourceBytes[0]) + shared.sourceBytes[1] != bytes) return;
    if (!shared.shards || group->numaPointers.size() != group->totalRecords * 2 * shared.shards ||
        layers.size() * group->layout.experts != group->totalRecords) return;
    std::unordered_set<Data *> seen;
    std::vector<Data *> weights;
    weights.reserve(group->totalRecords * 2);
    for (size_t l = 0; l < layers.size(); ++l) {
        const auto &layer = *layers[l];
        if (layer.size() != size_t(group->layout.experts + 1) * 2 || layer[2] != group->tableKeys[l]) return;
        for (size_t i = 2; i < layer.size(); ++i) {
            Data *weight = layer[i];
            if (!weight || !seen.insert(weight).second || !HasExclusiveNumasArena(*weight) ||
                weight->GetBytes() != shared.sourceBytes[i % 2]) {
                fprintf(stderr, "[Fastllm] Block32 exchange skipped: NUMA home not independently owned.\n");
                return;
            }
            weights.push_back(weight);
        }
    }
    // TP splits dense operations, not the hybrid expert matrices. TP and
    // serial PP both assign an entire layer to one cache. Reject overlapping
    // ownership *before* modifying any directory or releasing CPU memory.
    struct Plan {
        DeviceCache *cache;
        size_t reserve;
        std::vector<int> owners;
        std::vector<void *> directory;
    };
    std::vector<Plan> plans;
    std::vector<int> home(layers.size(), -1);
    const int n = 2 * shared.shards;
    for (auto &item : group->deviceCaches) {
        if (!item.second || !item.second->ready) continue;
        auto &cache = *item.second;
        if (!cache.slots || !cache.numaPointers || !cache.hostKeyToSlot || cache.frequencyActive ||
            cache.prefillOwnerCount != 1 || !cache.prefillWorkspace.expired() ||
            cache.layerSlots.size() != layers.size() || (draft && !cache.completeNative)) return;
        for (size_t l = 0; l < layers.size(); ++l) {
            if (!cache.layerSlots[l].count) continue;
            if (home[l] >= 0 || !NativeMailboxOwnsLayer(*group, cache, int(l))) return;
            home[l] = cache.device;
        }
        CudaDeviceScope scope(std::vector<int>{cache.device});
        checkCudaErrors("MoE exchange warmup readers", cudaDeviceSynchronize());
        const size_t reserve = cache.completeNative ? 0 :
            std::max<size_t>(kMaxTopK, (workspaceBytes + bytes - 1) / bytes);
        if (reserve >= size_t(cache.slots)) return;
        // Preserve flexibility for changing decode routes on each rank.
        const int budget = limit == INT_MAX && !cache.completeNative ? std::max(1, cache.slots / 16) : limit;
        const int count = std::min(budget, cache.slots - int(reserve));
        plans.push_back({&cache, reserve, std::vector<int>(count), std::vector<void *>(group->numaPointers.size())});
        auto &plan = plans.back();
        checkCudaErrors("MoE exchange residency", cudaMemcpy(plan.owners.data(), cache.slotKeys,
            count * sizeof(int), cudaMemcpyDeviceToHost));
        for (int slot = 0; slot < count; ++slot) {
            const int key = plan.owners[slot];
            if (key < 0) { plan.owners.resize(slot); break; }
            if (key >= int(group->totalRecords) || home[key / group->layout.experts] != cache.device ||
                cache.hostKeyToSlot[key] != slot ||
                (!cache.hostSlotOffsets.empty() && cache.hostSlotOffsets[slot] != size_t(slot) * bytes)) return;
        }
        if (plan.owners.empty()) return;
        auto &scratch = cache.frequencyUpload;
        scratch.dataType = INT8;
        scratch.Resize({int(2 * bytes)});
        scratch.ToDevice(CUDA, {cache.device}, false);
        scratch.Allocate(false);
        checkCudaErrors("MoE exchange directory", cudaMemcpy(plan.directory.data(), cache.numaPointers,
            plan.directory.size() * sizeof(void *), cudaMemcpyDeviceToHost));
    }
    if (plans.empty() || std::find(home.begin(), home.end(), -1) != home.end()) return;
    // Device mailboxes and fills can address only owned layers. Remove all
    // foreign entries, not just today's exclusive keys: later swaps then
    // update one stable local directory and need no peer DMA or graph patch.
    for (auto &plan : plans) {
        auto &cache = *plan.cache;
        CudaDeviceScope scope(std::vector<int>{cache.device});
        const size_t span = group->layout.experts * n;
        for (size_t l = 0; l < home.size(); ++l)
            if (home[l] != cache.device) std::fill_n(plan.directory.data() + l * span, span, nullptr);
        for (int key : plan.owners) std::fill_n(plan.directory.data() + n * key, n, nullptr);
        checkCudaErrors("MoE exchange directory", cudaMemcpy(cache.numaPointers, plan.directory.data(),
            plan.directory.size() * sizeof(void *), cudaMemcpyHostToDevice));
        checkCudaErrors("MoE exchange ready", cudaDeviceSynchronize());
    }
    group->block32Weights.swap(weights);
    for (auto &plan : plans) {
        auto &cache = *plan.cache;
        CudaDeviceScope scope(std::vector<int>{cache.device});
        cache.exclusiveOwners.swap(plan.owners);
        if (cache.frequency) cache.frequency->SetExclusivePrefix(int(cache.exclusiveOwners.size()));
        ResetEpResidency(cache);
        for (int key : cache.exclusiveOwners) {
            for (int part : {0, 1}) RetireNumasHome(*group->block32Weights[2 * key + part]);
            std::fill_n(group->numaPointers.data() + n * key, n, nullptr);
        }
        fprintf(stderr, "[Fastllm] Block32 exchange %s cuda:%d: %zu/%d exclusive, %.3f GiB released, %zu slots reserved.\n",
            draft ? "draft" : "target", cache.device, cache.exclusiveOwners.size(), cache.slots,
            cache.exclusiveOwners.size() * bytes / double(1ULL << 30), plan.reserve);
    }
}
