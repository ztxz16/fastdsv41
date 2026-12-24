#if defined(USE_CUDA) && defined(USE_NUMAS) && !defined(USE_ROCM)
// Traverse the cache-building prefix by layer, keeping one chunk's workspace
// on the GPU. Only the final chunk executes the bounded SWA tail and DSpark.
bool DeepSeekV41Model::TryDiskLayerPrefill(const Data &inputIds, int chunk, int borrow,
        std::vector<std::pair<Data, Data>> &pastKeyValues,
        const GenerationConfig &config, const LastTokensManager &lastTokens,
        std::vector<float> *logits, int &outputToken) {
    // This arena must be charged to the sealed slab, not reserved a
    // second time by a multichunk graph warmup.
    if (!dsv41::sealed() || !GetCudaSharedExpert()) return false;
    const int length = inputIds.dims[1], last = (length - 1) % chunk + 1;
    if (!DiskLayerPrefillSupported(std::min(chunk - borrow, last + borrow))) return false;
    if (int(weights.size()) < block_cnt || pastKeyValues.empty() || v41AttentionDP != 1 ||
        (candidate_source_layer_id >= 0 && candidate_source_layer_id < decoderSwaTailLayer - 1))
        return false;
    size_t layerBytes = 0;
    for (int l = 0; l < decoderSwaTailLayer; ++l) {
        const auto &table = weights[l];
        if (!DiskMoeV41Graph::Supports(table) || !table[0] || !table[1] ||
            table[0]->isDiskWeight || table[1]->isDiskWeight || table[2]->dataType != DATA_GGUF_FORMAT ||
            !FastllmCudaV41GGUFStreamedSupported(table[2]->ggmlType, table[3]->ggmlType,
                chunk, embed_dim, table[3]->dims[1], num_experts, num_experts_per_tok))
            return false;
        size_t bytes = 0;
        for (size_t i = 2; i < table.size(); ++i) bytes += table[i]->GetBytes();
        layerBytes = std::max(layerBytes, bytes);
    }
    const size_t rowBytes = size_t(hc_mult) * (2 * embed_dim + sizeof(float)) +
                            size_t(std::max(0, index_topk)) * sizeof(int32_t);
    const size_t bytes = layerBytes + size_t(length) * rowBytes;
    // Size for the whole configured prompt on first use. Otherwise a series
    // of longer prompts could strand three increasingly large slab extents.
    const size_t slack = 768ull << 20;
    if (!diskPrefillArena) {
        const size_t limit = dsv41::capacity() - dsv41::committed();
        if (limit < bytes + slack) return false;
        const int rows = kvMemConfig.enabled ? std::max(length, kvMemConfig.maxTokens) : length;
        diskPrefillBytes = std::min(limit - slack, layerBytes + size_t(rows) * rowBytes);
        diskPrefillArena.reset(new uint8_t[diskPrefillBytes]);
    }
    if (bytes > diskPrefillBytes) return false;
    auto &arena = diskPrefillArena;
    struct Spill {
        std::vector<int> dims;
        DataType type;
        size_t size = 0;
        void save(const Data &d, uint8_t *&p, const uint8_t *end, bool staged = false) {
            type = d.dataType;
            dims = d.dims;
            size = d.GetBytes();
            AssertInFastLLM(d.cudaData && d.dataDevice == CUDA && size <= size_t(end - p),
                            "Invalid disk prefill checkpoint");
            if (!staged) FastllmCudaCopyFromDeviceToHost(p, d.cudaData, size);
            p += size;
        }
        void restore(Data &d, uint8_t *&p) const {
            if (!size) return;
            d.dataType = type;
            d.UpdateUnitSize();
            d.Resize(dims);
            d.ToDevice(CUDA, {FastllmCudaGetDevice()}, false);
            d.Allocate(false);
            FastllmCudaCopyFromHostToDevice(d.cudaData, p, size);
            p += size;
        }
    };
    struct Chunk {
        Data ids;
        std::vector<DeepSeekV41Segment> segments{1};
        Spill hidden, mix, top;
        std::unique_ptr<ForwardState> frame;
    };
    ReleaseRetiredStates();
    auto state = GetOrCreateState(pastKeyValues, true);
    if (kvMemConfig.enabled) PrepareRequestStorage(state);
    std::vector<std::pair<Data *,Data *>> sampling;
    for (auto &kv : pastKeyValues) sampling.emplace_back(&kv.first, &kv.second);
    std::vector<GenerationConfig> configs{config};
    std::vector<std::vector<float>*> finalLogits{logits};
    DeepSeekV41SpecScratch scratch;
    const bool draft = v41DsparkEnabled && DsparkSupportsRequest(config, *state) &&
                       !(state->dspark && state->dspark->disabled);
    DeepSeekV41DecodeWorkspace shared;
    std::vector<Chunk> chunks((length + chunk - 1) / chunk);
    const bool prefetchEngram = chunks.size() > 1 && V41EnvFlag("FASTLLM_DSV41_ENGRAM_PREFETCH", true);
    // Batch just the routed FFN. Attention, routing, shared FFN, K/V writes
    // and the order of the weighted sum remain chunk-local. Every expert's
    // two projections are uploaded only once per group of prompt chunks.
    struct Packed {
        Data input, index, score, sharedOut, post, comb, output, residual;
        int size = 0;
        void append(Data &dst, Data &src, int rows, int capacity) {
            const size_t stride = src.GetBytes() / rows;
            auto dims = src.dims;
            const int axis = dims.size() > 2 ? 1 : 0;
            AssertInFastLLM(dims[axis] == rows && src.GetBytes() == stride * rows, "Invalid MoE tile");
            if (!size) {
                dims[axis] = capacity;
                dst.dataType = src.dataType;
                dst.UpdateUnitSize();
                dst.Resize(dims);
                dst.ToDevice(CUDA, {FastllmCudaGetDevice()}, false);
                dst.Allocate(false);
            }
            uint8_t *p = static_cast<uint8_t *>(dst.cudaData) + size_t(size) * stride;
            if (src.dataDevice == CUDA) {
                AssertInFastLLM(FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(
                    p, src.cudaData, src.GetBytes()), "Disk prefill staging failed");
            } else FastllmCudaCopyFromHostToDevice(p, src.cpuData, src.GetBytes());
        }
    } packed;
    // Bound staging by the actual sealed reservation. In particular a
    // long KV index can need more space than a successful short warmup.
    // Reclaim completed tensors only once, not inside the per-layer loop.
    const int device = FastllmCudaGetDevice();
    int groupRows = chunk;
    bool stageResidual = false;
    if (chunk >= 1024 && length > chunk && HasCudaReservation(device)) {
        size_t free = CudaReservationAvailable(device);
        const size_t perRow = size_t(2) * embed_dim;
        const size_t staging = 3 * perRow + size_t(2 * num_experts_per_tok +
            hc_mult * (hc_mult + 1)) * sizeof(float);
        const size_t residual = size_t(hc_mult) * perRow;
        // Keep headroom for attention/Engram scratch at the configured KV
        // horizon, and for the live hidden state and the streaming ring.
        const size_t guard = (512ull << 20) + size_t(chunk) * perRow * (hc_mult * 3 + 4) +
            size_t(std::max(1, index_topk)) * chunk * sizeof(float) * 8 +
            size_t(chunk) * std::min(131072, length) * sizeof(float);
        const int cap = std::min(length, std::max(chunk, kDiskLayerGroupRows / chunk * chunk));
        if (free < guard + size_t(cap) * (staging + residual)) {
            FastllmCudaReleaseIdleCachedBuffers(device);
            free = CudaReservationAvailable(device);
        }
        const size_t budget = free - std::min(free, guard);
        stageResidual = size_t(cap) * (staging + residual) <= budget;
        const int fit = int(std::min<size_t>(cap, budget / staging));
        groupRows = fit == cap ? cap : std::max(chunk, fit / chunk * chunk);
    }
    for (int l = 0; l < decoderSwaTailLayer; ++l) {
        DiskLayerWindow window(arena.get(), layerBytes, weights[l].size());
        // Once layer zero has appended the entire input history, overlap
        // the next GGUF Engram lookup with this chunk's GPU work. Only the
        // existing disk workers read from storage. No thread per chunk.
        struct PendingEngram {
            std::shared_ptr<EngramPrefetch> job;
            DiskEmbeddingRowReader::Ticket ticket;
        } pending;
        int lookup = -1;
        std::shared_ptr<V41EngramTable> table;
        if (l && prefetchEngram) {
            for (size_t i = 0; i < engram_layer_ids.size() && i < engramTables.size(); ++i) {
                if (engram_layer_ids[i] != l) continue;
                auto target = std::static_pointer_cast<V41EngramTable>(engramTables[i]);
                if (!target->ggufWeight || !target->diskValueReader) continue;
                lookup = int(i);
                table = std::move(target);
                break;
            }
        }
        auto startRead = [&](Chunk &part) {
            auto &job = pending.job;
            job = std::make_shared<EngramPrefetch>(l + 1,
                V41SnapshotSegments(part.segments, engram_max_ngram_size));
            job->total = part.segments[0].seqlen;
            job->engramLayerIndex = lookup;
            V41BuildEngramInputs(engramMeta, lookup, engram_max_ngram_size, engram_n_heads,
                job->snapshots, job->total, job->rows, job->maskValues, job->hasDead);
            for (int64_t row : job->rows)
                AssertInFastLLM(row >= 0 && row < table->rows && row <= INT32_MAX,
                    "DeepSeekV41: GGUF Engram hash out of range.");
            pending.ticket = table->diskValueReader->ReadAsync(
                std::vector<int32_t>(job->rows.begin(), job->rows.end()));
        };
        if (table) startRead(chunks.front());
        int start = 0;
        size_t firstPacked = 0;
        for (size_t idx = 0; idx < chunks.size(); ++idx) {
            auto &part = chunks[idx];
            const int left = length - start;
            const int count = left == chunk + last ? chunk - borrow : std::min(chunk, left);
            const bool final = left == count;
            FastllmCudaHybridPrefillScope math(count >= 1024);
            if (!l) {
                Split(inputIds, 1, start, start + count, part.ids);
                auto &seg = part.segments[0];
                seg.state = state;
                seg.startPos = start;
                seg.seqlen = count;
                seg.offset = 0;
                seg.prefillCacheOnly = !final;
                if (draft && final) {
                    scratch.captureMain = true;
                    seg.spec = &scratch;
                }
                state->totalLen = start;
                part.frame = std::make_unique<ForwardState>(*this, part.segments, part.ids, nullptr, nullptr,
                    configs, lastTokens, final ? &finalLogits : nullptr, sampling);
                auto &f = *part.frame->work;
                f.ws = &shared;
                f.diskLayerMajor = true;
                part.frame->BeginHybridStep();
                shared.preMixSeqlen = 0;
                part.frame->PrepareInputs();
                // Repeat already materialized hiddenStates on this stream. Unlike TP,
                // disk prefill has no broadcast readers; do not retain an embedding
                // per chunk until the last layer.
                ReleaseForwardPrefill(f, {&f.inputEmbedding});
            }
            auto &frame = *part.frame;
            auto &f = *frame.work;
            if (table) {
                auto current = std::move(pending);
                if (idx + 1 < chunks.size()) startRead(chunks[idx + 1]);
                auto &job = current.job;
                const int width = int(job->rows.size() / count) * table->dim;
                job->gathered.reset(new Data(DataType::BFLOAT16, {1, count, width}));
                job->gathered->Allocate(false);
                V41GatherGgufEngramRows(*table, job->rows,
                    reinterpret_cast<uint16_t *>(job->gathered->cpuData), &current.ticket);
                f.engramPrefetch = std::move(job);
            }
            auto *base = arena.get() + layerBytes + start * rowBytes;
            auto *p = base;
            if (l) {
                f.curHidden = &shared.hiddenStates;
                f.nextHidden = &shared.hiddenTemp;
                f.preMixPtr = &shared.preMix;
                part.hidden.restore(*f.curHidden, p);
                part.mix.restore(*f.preMixPtr, p);
                part.top.restore(shared.segTopK[0], p);
            }
            auto run = [&](int layer) {
                frame.BeginLayer(layer);
                frame.HybridExperts(layer);
                frame.EndLayer(layer);
            };
            if (l + 1 < decoderSwaTailLayer && groupRows > chunk) {
                frame.BeginLayer(l);
                auto ctx = MakeForwardMoeContext(f, l);
                AssertInFastLLM(ctx.hasSharedExpertOut && !shared.ffnInputQuantizedReady,
                    "Disk MoE batching requires separate shared experts");
                ctx.runSharedSegment();
                ctx.releaseSharedScratch();
                if (!packed.size) firstPacked = idx;
                if (stageResidual) packed.append(packed.residual, *f.curHidden, count, groupRows);
                for (auto pair : {std::make_pair(&packed.input, &shared.ffnInput),
                                  {&packed.index, &shared.expertIndex}, {&packed.score, &shared.expertScore},
                                  {&packed.sharedOut, &shared.sharedExpertOut},
                                  {&packed.post, &shared.ffnPost}, {&packed.comb, &shared.ffnComb}})
                    packed.append(*pair.first, *pair.second, count, groupRows);
                packed.size += count;
                p = base;
                auto *end = base + count * rowBytes;
                part.hidden.save(*f.curHidden, p, end, stageResidual);
                part.mix.save(shared.ffnPre, p, end);
                part.top.size = 0;
                if (f.segHasTopK[0] && !attentionLayout[l + 1].computesIndex)
                    part.top.save(shared.segTopK[0], p, end);
                ReleaseForwardPrefill(f, {f.nextHidden, f.curHidden, &shared.ffnInput, &shared.sharedExpertOut});
                const int nextLeft = left - count;
                const int nextRows = nextLeft == chunk + last ? chunk - borrow : std::min(chunk, nextLeft);
                if (final || packed.size + nextRows > groupRows) {
                    for (auto *tensor : {&packed.input, &packed.index, &packed.score,
                                         &packed.sharedOut, &packed.post, &packed.comb, &packed.residual}) {
                        if (tensor == &packed.residual && !stageResidual) continue;
                        auto dims = tensor->dims;
                        dims[dims.size() > 2 ? 1 : 0] = packed.size;
                        tensor->Resize(dims);
                    }
                    DiskMergeMOE disk;
                    const bool joined = disk.RunGpuPrefill(packed.input, packed.index, packed.score,
                        packed.output, f.moeWeights, swiglu_limit);
                    const int first = start + count - packed.size;
                    for (int off = 0; off < packed.size; ) {
                        auto &prev = chunks[firstPacked++];
                        const int n = prev.segments[0].seqlen;
                        auto *dst = arena.get() + layerBytes + (first + off) * rowBytes;
                        auto view = [&](Data &slice, Data &full) {
                            slice.FakeFrom(full, off * (full.GetBytes() / packed.size));
                            auto dims = full.dims;
                            dims[dims.size() > 2 ? 1 : 0] = n;
                            slice.Resize(dims);
                        };
                        Data routed, skip, post, comb, residual;
                        if (stageResidual) view(residual, packed.residual);
                        else {
                            auto *src = dst;
                            prev.hidden.restore(*f.curHidden, src);
                        }
                        if (joined) view(routed, packed.output);
                        else {
                            Data input, ids, scores;
                            view(input, packed.input);
                            view(ids, packed.index);
                            view(scores, packed.score);
                            AssertInFastLLM(disk.RunGpuPrefill(input, ids, scores, routed,
                                f.moeWeights, swiglu_limit), "Disk prefill rejected a warmed chunk");
                        }
                        view(skip, packed.sharedOut);
                        view(post, packed.post);
                        view(comb, packed.comb);
                        AssertInFastLLM(FastllmCudaDeepSeekV41MoeHcPost(routed, skip, stageResidual ? residual : *f.curHidden,
                            post, comb, *f.nextHidden), "Disk grouped post failed");
                        FastllmCudaCopyFromDeviceToHost(dst, f.nextHidden->cudaData, prev.hidden.size);
                        off += n;
                    }
                    packed.size = 0;
                    ReleaseForwardPrefill(f, {f.nextHidden, f.curHidden});
                }
                if (table) f.engramPrefetch.reset();
                f.kvStage.reset();
                f.stagedSource = nullptr;
                start += count;
                continue;
            }
            run(l);
            if (l + 1 < decoderSwaTailLayer) {
                p = base;
                auto *end = base + count * rowBytes;
                part.hidden.save(*f.curHidden, p, end);
                part.mix.save(*f.preMixPtr, p, end);
                part.top.size = 0;
                if (f.segHasTopK[0] && !attentionLayout[l + 1].computesIndex)
                    part.top.save(shared.segTopK[0], p, end);
            } else if (final) {
                window.finish();
                for (int tail = decoderSwaTailLayer; tail < frame.Layers(); ++tail) run(tail);
                outputToken = frame.Finish().front();
                if (draft) DsparkAdvance(*state, scratch, start, length);
                V41UpdateStubKV(pastKeyValues[0].first, pastKeyValues[0].second, state->totalLen);
            }
            if (table) f.engramPrefetch.reset();
            f.kvStage.reset();
            f.stagedSource = nullptr;
            start += count;
        }
    }
    return true;
}
#endif
