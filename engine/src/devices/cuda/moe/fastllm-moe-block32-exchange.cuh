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
static void SwapBlock32Homes(OffloadGroup &group, DeviceCache &cache,
                             const std::vector<MoeFrequencyPolicy::Admission> &batch,
                             int count, cudaStream_t stream) {
    const auto &shared = group.sharedLayout;
    const int n = 2 * shared.shards;
    const size_t bytes = shared.recordBytes;
    const int experts = group.layout.experts;
    for (int i = 0; i < count; ++i) {
        const int key = batch[i].key, old = cache.exclusiveOwners.at(batch[i].slot);
        AssertInFastLLM(cache.layerSlots.at(key / experts).count && cache.layerSlots.at(old / experts).count &&
            old != key && group.numaPointers.at(n * key) && !group.numaPointers.at(n * old),
            "Invalid MoE block32 exchange home");
    }
    if (cache.mappedBlock32Swap) {
        // The policy issues disjoint pairs. Only the exclusive prefix is
        // exchanged; the slot array starts after *all* admission keys.
        namespace tiles = cuda::shared_weight_detail;
        auto *keys = cache.changes.device;
        tiles::RestoreDensePlanarShards<true><<<cache.copyLaunch.blocks, tiles::kPlanarTile, 0, stream>>>(
            shared, cache.records, cache.numaPointers, keys, keys + batch.size(), nullptr, count);
        checkCudaErrors("MoE mapped block32 swap", cudaGetLastError());
    } else {
        AssertInFastLLM(cache.frequencyUpload.expansionBytes >= 2 * bytes, "Block32 exchange scratch too small");
    }
    for (int i = 0; i < count; ++i) {
        const int slot = batch[i].slot, key = batch[i].key, old = cache.exclusiveOwners[slot];
        if (!cache.mappedBlock32Swap) {
            auto *incoming = static_cast<uint8_t *>(cache.frequencyUpload.cudaData) + bytes;
            auto *record = SlotRecordPtr(cache.records, cache.hostSlotOffsets, slot, bytes);
            size_t offset = 0;
            for (int j = 0; j < n; ++j) {
                const size_t size = shared.weights[j / shared.shards].shardBytes;
                checkCudaErrors("MoE exchange from host", cudaMemcpyAsync(incoming + offset, group.numaPointers[n * key + j],
                    size, cudaMemcpyHostToDevice, stream));
                offset += size;
            }
            StoreBlock32Home(group, cache, key, record, stream);
            AssertInFastLLM(cuda::CopySharedExpertRecord(shared, nullptr, incoming, incoming + shared.sourceBytes[0],
                nullptr, record, stream), "MoE exchange admission failed");
        }
        checkCudaErrors("MoE exchange shards", cudaMemcpyAsync(cache.numaPointers + n * old, cache.numaPointers + n * key,
            n * sizeof(void *), cudaMemcpyDeviceToDevice, stream));
        checkCudaErrors("MoE exchange clear", cudaMemsetAsync(cache.numaPointers + n * key, 0, n * sizeof(void *), stream));
        for (int part : {0, 1}) TransferNumasHome(*group.block32Weights[2 * key + part], *group.block32Weights[2 * old + part]);
        for (int j = 0; j < n; ++j) std::swap(group.numaPointers[n * old + j], group.numaPointers[n * key + j]);
        cache.exclusiveOwners[slot] = key;
    }
    cache.swaps += count;
    cache.uploadedExpertBytes += bytes * count;
    if (cache.frequencyStepUs > 0 && cache.frequencyRuntime) cache.frequencyUploadBytes += bytes * count;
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
    if (limit <= 0 || tables.empty() || Dsv41GpuCacheRequested() || !MoePrefillCacheEnabled()) return;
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
    // Explicit placements can run before the first forward. Construct
    // each owner's cache using the normal budget and layout checks. This
    // also handles a draft owned entirely by the first device.
    if (dsv41::loadOptions().exchangeBudget && group->deviceCaches.empty()) {
        std::set<int> devices(group->cacheDevices.begin(), group->cacheDevices.end());
        if (devices.empty() || *devices.begin() < 0) return;
        for (int device : devices) {
            CudaDeviceScope scope(std::vector<int>{device});
            if (!GetDeviceCache(*group)) return;
        }
    }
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
            const bool staged = group->stagedBlock32 && pendingLoad &&
                pendingLoad->owns(weights.size() / 2, i % 2, weight);
            if (!weight || !seen.insert(weight).second || (!staged && !HasExclusiveNumasArena(*weight)) ||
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
        int count;
        size_t reserve;
        std::vector<int> owners;
        std::vector<int> fill;
        std::vector<void *> directory;
    };
    std::vector<Plan> plans;
    const bool tpDirect = group->stagedBlock32 && PendingTp3HostLayers();
    std::vector<int> home(layers.size(), -1);
    const int n = 2 * shared.shards;
    for (auto &item : group->deviceCaches) {
        if (!item.second || !item.second->ready) continue;
        auto &cache = *item.second;
        if (tpDirect) {
            if (cache.device < 0 || cache.device >= 3) return;
            if (pendingLoad->ranks[cache.device].keys.empty()) continue;
        }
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
        const int count = tpDirect ? int(pendingLoad->ranks[cache.device].keys.size()) :
            std::min(budget, cache.slots - int(reserve));
        if (count > cache.slots - int(reserve)) return;
        plans.push_back({&cache, count, reserve, std::vector<int>(cache.slots), {},
                         std::vector<void *>(group->numaPointers.size())});
        auto &plan = plans.back();
        checkCudaErrors("MoE exchange residency", cudaMemcpy(plan.owners.data(), cache.slotKeys,
            plan.owners.size() * sizeof(int), cudaMemcpyDeviceToHost));
        const int experts = group->layout.experts;
        for (int slot = 0; slot < cache.slots; ++slot) {
            const int key = plan.owners[slot];
            if (!cache.hostSlotOffsets.empty() && cache.hostSlotOffsets[slot] != size_t(slot) * bytes) return;
            if (key < 0) {
                if (slot < plan.count) {
                    if (limit == INT_MAX) plan.count = slot; // auto keeps its warm prefix
                    else plan.fill.push_back(slot);
                }
                continue;
            }
            if (key >= int(group->totalRecords) || home[key / experts] != cache.device ||
                cache.hostKeyToSlot[key] != slot) return;
        }
        if (!plan.count) return;
        // Warmup can leave holes anywhere. Never evict a later resident,
        // duplicate a key, or admit a layer belonging to a different rank.
        if (!plan.fill.empty()) {
            if (cache.completeNative) return;
            std::vector<int> candidates;
            for (int e = 0; e < experts; ++e) {
                for (int l = 0; l < int(layers.size()); ++l) {
                    const int key = l * experts + e;
                    const auto span = cache.layerSlots[l];
                    if (home[l] != cache.device) continue;
                    if (span.begin != 0 || span.count != cache.slots) return;
                    if (cache.hostKeyToSlot[key] < 0) candidates.push_back(key);
                }
            }
            if (candidates.size() < plan.fill.size()) return;
            if (cache.frequency)
                std::stable_sort(candidates.begin(), candidates.end(), [&](int a, int b) {
                    return cache.frequency->Score(a) > cache.frequency->Score(b);
                });
            for (size_t i = 0; i < plan.fill.size(); ++i) plan.owners[plan.fill[i]] = candidates[i];
        }
        auto &scratch = cache.frequencyUpload;
        scratch.dataType = INT8;
        scratch.Resize({int(2 * bytes)});
        scratch.ToDevice(CUDA, {cache.device}, false);
        scratch.Allocate(false);
        checkCudaErrors("MoE exchange directory", cudaMemcpy(plan.directory.data(), cache.numaPointers,
            plan.directory.size() * sizeof(void *), cudaMemcpyDeviceToHost));
    }
    // A TP rank with no direct slots keeps its complete host directory.
    if (plans.empty() || (!tpDirect && std::find(home.begin(), home.end(), -1) != home.end())) return;
    // All ranks are validated. Publish only after the lossless planar upload;
    // host homes remain valid until every rank has finished reading them.
    for (auto &plan : plans) {
        auto &cache = *plan.cache;
        CudaDeviceScope scope(std::vector<int>{cache.device});
        const int count = int(plan.fill.size());
        if (count) {
            // The mapped NUMA shards can be restored directly into final
            // slots. Keep each refill inside the copy primitive's 32-bit
            // byte range; publication still covers the whole admission.
            const int batch = int(std::min<size_t>(32767, UINT32_MAX / bytes));
            const int batches = (count + batch - 1) / batch;
            std::vector<int32_t> changes(2 * count + batches);
            for (int i = 0; i < count; ++i) {
                changes[i] = plan.owners[plan.fill[i]];
                changes[count + i] = plan.fill[i];
            }
            for (int i = 0; i < batches; ++i)
                changes[2 * count + i] = std::min(batch, count - i * batch);
            auto &metadata = cache.prefillChanges;
            metadata.dataType = INT32;
            metadata.Resize({int(changes.size())});
            metadata.ToDevice(CUDA, {cache.device}, false);
            metadata.Allocate(false);
            auto *ids = static_cast<int32_t *>(metadata.cudaData);
            checkCudaErrors("MoE exchange metadata", cudaMemcpyAsync(ids, changes.data(),
                changes.size() * sizeof(int32_t), cudaMemcpyHostToDevice, cudaStreamPerThread));
            for (int i = 0; i < batches; ++i) {
                const int at = i * batch;
                AssertInFastLLM(cuda::CopySharedExpertRecords(shared, cache.numaPointers, nullptr,
                    cache.records, ids + at, ids + count + at, ids + 2 * count + i,
                    changes[2 * count + i], cache.copyLaunch, cudaStreamPerThread),
                    "MoE exchange initial upload failed");
            }
            PublishCacheAdmissions<<<(count + 255) / 256, 256, 0, cudaStreamPerThread>>>(
                cache.keyToSlot, cache.slotKeys, cache.mappedKeyToSlot, cache.lastUsed, cache.step,
                ids, count);
            checkCudaErrors("MoE exchange publication", cudaStreamSynchronize(cudaStreamPerThread));
            cache.uploadedExpertBytes += size_t(count) * bytes;
            if (cache.frequency) cache.frequency->SetResidents(plan.owners.data());
        }
        plan.owners.resize(plan.count);
    }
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
        // Only the single-reader direct-load target has a disjoint resident
        // draft. Its writable homes stay in this set across all later swaps.
        cache.mappedBlock32Swap = group->stagedBlock32 && !tpDirect && cuda::shared_weight_detail::DensePlanarShards(shared) &&
            !(reinterpret_cast<uintptr_t>(cache.records) & 15) &&
            std::all_of(plan.directory.begin(), plan.directory.end(),
                        [](void *p) { return !(reinterpret_cast<uintptr_t>(p) & 15); });
        cache.exclusiveOwners.swap(plan.owners);
        if (cache.frequency) cache.frequency->SetExclusivePrefix(int(cache.exclusiveOwners.size()));
        ResetEpResidency(cache);
        for (int key : cache.exclusiveOwners) {
            for (int part : {0, 1}) RetireNumasHome(*group->block32Weights[2 * key + part]);
            std::fill_n(group->numaPointers.data() + n * key, n, nullptr);
        }
        fprintf(stderr, "[Fastllm] Block32 exchange %s cuda:%d: %zu/%d exclusive, %.3f GiB %s, %zu slots reserved.\n",
            draft ? "draft" : "target", cache.device, cache.exclusiveOwners.size(), cache.slots,
            cache.exclusiveOwners.size() * bytes / double(1ULL << 30),
            group->stagedBlock32 ? "direct" : "released", plan.reserve);
    }
}
