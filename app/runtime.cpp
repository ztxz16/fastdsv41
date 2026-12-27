#include "dsv41_graph_stats.h"
#include "runtime.h"
#include "deepseekv41.h"
#include "kvmem.h"
#include "moe_cache_config.h"
#include "devices/cuda/fastllm-moe-exchange.h"
#include "dsv41_memory.h"
#include <cmath>
#include <fstream>
#include <thread>
#include <stdexcept>

namespace ds {
using namespace fastllm;
Runtime::Runtime(Options options): o(std::move(options)) {
    const auto start = Clock::now();
    const bool tightDisk = o.ssdCache && dsv41::deviceHeadroom() <= (12ull << 30);
    if (tightDisk && o.chunk > 1024) {
        // Mixed prompt sizes fragment a tight, sealed workspace. Bound the
        // attention tile before sizing KVMem; routed MoE still batches tiles.
        fprintf(stderr,"SSD: limiting attention chunk to 1024 for low VRAM\n");
        o.chunk=1024;
    }
    dsv41::configureLoad(o);
    if (setenv("FASTLLM_CUDA_TRITON", "0", 1)) throw std::runtime_error("FASTLLM_CUDA_TRITON");
    SetCudaGraph(o.graph);
    // Sharding every expert across TP ranks can exhaust CUDA allocation
    // resources long before VRAM is full. Pack small weights by layer.
    if (o.gpu && o.tp > 1 && o.ep == 1) SetCudaSlabMB(48);
    std::map<std::string,int> devices;
    if (o.tp>1) {
        std::string group = "multicuda:0";
        for (int i=1;i<o.tp;i++) group += "," + std::to_string(i);
        devices[group]=1;
    } else {
        for (int i=0;i<o.pp;i++) devices["cuda:"+std::to_string(i)]=1;
    }
    SetDeviceMap(devices);
    SetMoeDeviceMap(devices);
    if (!o.gpu) {
        SetLayeredMoeDeviceMap({{o.ssdCache ? "disk" : "host",1}});
        SetMoeCpuCacheBytes(uint64_t(o.ssdCache)<<30);
        SetMoeDeviceLayers(o.layers);
        // Reserve room for transient activations and the verification graphs.
        const uint64_t diskCache = tightDisk ? 192ull << 20 : 384ull << 20;
        SetMoeCudaCacheBytes(o.ssdCache && !o.cacheExplicit ? diskCache : uint64_t(o.cache) << 30);
        for(size_t i=0;i<o.perRank.size();++i)
            SetMoeCudaCacheDeviceBytes(int(i),uint64_t(o.perRank[i])<<30);
    }
    SetNgramDevice(o.engram);
    SetThreads(o.threads);
    SetCudaEmbedding(o.gpu);
    SetCudaSharedExpert(true);
    SetGpuMemRatio(0.99f);
    ContextOptions context;
    context.maxLength=o.context;
    const bool gguf = o.isGguf();
    auto direct = o.directExchange ? BeginBlock32Load(o.exchangeLimit, uint64_t(o.cache)<<30) : nullptr;
    if (gguf)
        model=CreateLLMModelFromGGUFFile(o.path,o.base,o.draft,o.projector,context);
    else
        model=CreateLLMModelFromHF(o.path,DATA_AUTO_SOURCE,-1,false,"","",false,false,FLOAT32,-1,"",context);
    auto* ds = dynamic_cast<DeepSeekV41Model*>(model.get());
    if (!ds) throw std::runtime_error("not a DeepSeek V4.1 checkpoint");
    const auto draft = model->weight.weight.find("mtp.0.ffn.experts.0.w2.weight");
    const auto type = draft == model->weight.weight.end() ? DATA_AUTO_SOURCE : draft->second.dataType;
    // GGUF imports MXFP4 as NVFP4 before host registration. Decide using
    // the registered storage and cache budget, not the import-time type.
    const bool ggufDraft = model->weight.dicts.count("dspark_external_gguf") && o.batch == 1;
    const bool planDraft = type == EXL3 || ggufDraft;
    const int ranks = std::max(o.tp, o.pp);
    const bool dualExl3 = type == EXL3 && ranks == 2;
    using Placement = DeepSeekV41Model::DraftPlacement;
    auto placement = Placement::Shared;
    if (!o.gpu && o.dspark) {
        if (planDraft) placement = Placement::Auto;
        else if (type == NVFP4_BLOCK_32_E8M0)
            placement = !gguf && ranks == 1 && o.batch == 1 && o.graph && !o.exchangeBudget
                ? Placement::PreferResident : Placement::Resident;
    }
    ds->SetDraftPlacement(placement);
    // At parse time a safetensors directory may still be EXL3. Now all
    // loader workers have joined; keep compact TP staging native-only.
    const bool deferred = o.exchangeBudget != 0;
    if (deferred && placement != Placement::Resident) {
        o.exchangeBudget = 0;
        dsv41::configureLoad(o);
    }
    if (o.exchangeBudget) {
        // Exclusive replacement pays for both directions of the transfer.
        MoeCacheConfig cache;
        cache.replacementMargin = 4;
        SetMoeCacheConfig(cache);
    } else if (!o.gpu && o.dspark > 0 && o.graph && (ggufDraft || !gguf) &&
               (ranks == 1 || (dualExl3 && o.batch == 1))) {
        // A verifier sees several consecutive tokens at once. Require a
        // margin before replacing a resident expert on a change of topic.
        MoeCacheConfig cache;
        if (planDraft) {
            // Seed from the prompt but let recent verifier traffic displace
            // stale experts. Limit the burst competing with the CPU lane.
            cache.prefillPrior = 1;
            cache.halfLife = 8;
            cache.replacementMargin = 1.5;
            cache.maxReplacements = 20;
        } else {
            cache.halfLife = 16;
            cache.replacementMargin = 2;
            // Each exclusive admission also writes a full expert back.
            if (direct) cache.maxReplacements = 16;
        }
        SetMoeCacheConfig(cache);
    }
    if (o.dp>1) ds->ConfigureAttentionParallel(o.dp);
    model->maxBatch=o.batch;
    model->SetSaveHistoryChat(o.history);
    model->SetChunkedPrefillSize(o.chunk);
    model->SetKVCacheDataType(o.kv=="fp4"?FP4_E2M1:o.kv=="fp8"?FP8_E4M3:BFLOAT16);
    if (o.resident) {
        KvMemConfig cfg;
        cfg.enabled=true;
        cfg.maxTokens=o.context;
        cfg.residentTokens=o.resident;
        cfg.prefillTokens=o.chunk;
        model->ConfigureKvMem(cfg);
    }
    // Finish deferred Engram reads even on fallback. Direct placement
    // cannot fall back: the selected experts have no CPU payload.
    if (deferred || direct) ds->Prepare();
    if (direct && PendingBlock32Load()) throw std::runtime_error("incomplete Block32 exchange mount");
    imageInput = !gguf && o.dp == 1 && model->weight.weight.count("image_start");
    const double load=std::chrono::duration<double>(Clock::now()-start).count();
    fprintf(stderr,"WEIGHTS %.3fs\n",load);
    if(!o.gpu)
        dsv41::reserveTransfers(size_t(std::min(o.chunk,o.context))*model->embed_dim*sizeof(float),
                                ranks, dualExl3);
    model->AutoWarmup();
    fprintf(stderr,"READY load=%.3f warm=%.3f total=%.3f\n",load,
        std::chrono::duration<double>(Clock::now()-start).count()-load,
        std::chrono::duration<double>(Clock::now()-start).count());
}
Ids Runtime::encode(const std::string& text) {
    std::lock_guard<std::mutex> g(tokenizer);
    Data data=model->weight.tokenizer.Encode(text);
    if (data.dims.empty() || !data.cpuData) throw std::runtime_error("empty tokenization");
    auto *p=reinterpret_cast<const float*>(data.cpuData);
    return Ids(p,p+data.Count(0));
}
std::string Runtime::decode(const Ids& ids) {
    std::lock_guard<std::mutex> g(tokenizer);
    return model->weight.tokenizer.DecodeTokens(ids);
}

// Tokens can split a UTF-8 code point. Retain only a possible trailing
// partial character between chunks; replace malformed bytes, never emit invalid JSON.
std::string takeUtf8(std::string& bytes, bool finish) {
    std::string s;
    size_t i=0;
    while (i<bytes.size()) {
        unsigned char c=bytes[i];
        size_t n=c<128?1:c<194?0:c<224?2:c<240?3:c<245?4:0;
        if (i+n>bytes.size() && !finish) break;
        bool ok=n && i+n<=bytes.size();
        for(size_t k=1;ok && k<n;k++) {
            unsigned char b=bytes[i+k];
            ok=b>=128 && b<192 && (k!=1 || !((c==224&&b<160)||(c==237&&b>=160)||
                                             (c==240&&b<144)||(c==244&&b>=144)));
        }
        if(ok){s.append(bytes,i,n);i+=n;}
        else {s+="�";++i;}
    }
    bytes.erase(0,i);
    return s;
}

static double param(const Json& obj,const std::string& key,double fallback,double lo,double hi,bool integer=false) {
    const auto& field=obj[key];
    double v=field.is_null()?fallback:field.number_value();
    if ((!field.is_null() && !field.is_number()) || !std::isfinite(v) || v<lo || v>hi || (integer && v!=std::floor(v)))
        throw std::invalid_argument("invalid "+key);
    return v;
}
Request Runtime::request(const Json& obj) {
    Request q;
    q.name=obj["name"].string_value();
    q.timings=!o.port && obj["timings"].bool_value();
    auto& c=q.gen;
    c.output_token_limit=param(obj,obj["max_tokens"].is_null()?"max_completion_tokens":"max_tokens",
                               o.limit,1,o.context,true);
    c.output_token_least=param(obj,"min_tokens",0,0,c.output_token_limit,true);
    q.stops=stopStrings(obj);
    if (!obj["presence_penalty"].is_null() && obj["presence_penalty"]!=0)
        throw std::invalid_argument("additive presence_penalty is unsupported");
    c.temperature=param(obj,"temperature",o.temp,0,5);
    c.top_p=param(obj,"top_p",o.topP,1e-6,1);
    c.repeat_penalty=param(obj,"repetition_penalty",o.penalty,1e-6,10);
    // Match ftllm's V4.1 alias. It is a repeat multiplier, not an additive logit penalty.
    if (!obj["frequency_penalty"].is_null() && obj["frequency_penalty"]!=0) {
        if(!obj["repetition_penalty"].is_null())throw std::invalid_argument("choose one repetition penalty");
        c.repeat_penalty=param(obj,"frequency_penalty",o.penalty,1e-6,10);
    }
    c.top_k=param(obj,"top_k",o.topK,0,o.vocab,true);
    c.last_n=param(obj,"last_n",64,1,o.context,true);
    if (!obj["stop_token_ids"].is_null()) {
        if (!obj["stop_token_ids"].is_array()) throw std::invalid_argument("expected stop_token_ids array");
        for(const auto &id:obj["stop_token_ids"].array_items()) {
            if(!id.is_number() || id.number_value()<0 || id.number_value()>=o.vocab ||
                    std::floor(id.number_value())!=id.number_value())
                throw std::invalid_argument("invalid stop token");
            c.stop_token_ids.insert(int(id.number_value()));
        }
    }
    c.do_sample=c.temperature>0 && c.top_k!=1;
    if (!c.do_sample) { c.top_k=1; c.temperature=1; }
    if (obj["ids"].is_array()) {
        for (const auto& j:obj["ids"].array_items()) {
            double x=j.number_value();
            if (!j.is_number() || x<0 || x>=o.vocab || x!=std::floor(x)) throw std::invalid_argument("invalid token id");
            q.ids.push_back(int(x));
        }
    } else {
        if (obj["raw"].is_string())q.ids=encode(obj["raw"].string_value());
        else {
            auto chat=formatChat(obj,o.think);
            q.thinking=chat.thinking;
            q.ids=encode(chat.prompt);
        }
    }
    if (!obj["images"].is_null()) {
        if (!imageInput)
            throw std::invalid_argument("images require a 1214 HF vision tower with DP=1");
        expandImages(q,obj["images"]);
    }
    if (q.ids.empty() || q.ids.size()+c.output_token_limit>size_t(o.context))
        throw std::invalid_argument("input empty or exceeds context budget");
    return q;
}
Result Runtime::generate(const Request& q, Stream stream) {
    Result r;
    r.ids.reserve(q.gen.output_token_limit);
    auto before=dsv41::snapshot();
    auto cpu0=dsv41::graphCpuHits.load(), gpu0=dsv41::graphGpuHits.load();
    auto misses0=dsv41::graphMisses.load(), promotions0=dsv41::graphPromotions.load();
    auto decode0=dsv41::decodeGraphs.load(), verify0=dsv41::verifyGraphs.load(), draft0=dsv41::draftGraphs.load();
    StopFilter filter{q.stops};
    const bool match=!filter.stops.empty();
    int buf[64], stats[3]{};
    const auto start=Clock::now();
    int h=q.images.empty()?model->LaunchResponseTokens(q.ids,q.gen):launchImageRequest(*model,q);
    if (h<0) throw std::runtime_error("launch failed");
    try {
        for (;;) {
            int n=model->FetchResponseTokensBatch(h,buf,64,stats);
            if (n<0) {
                h=-1;
                if(n!=-1) throw std::runtime_error(n==-2?"too many input tokens":"inference failed");
                break;
            }
            if (!n) { std::this_thread::sleep_for(std::chrono::microseconds(100)); continue; }
            r.elapsed=std::chrono::duration<double>(Clock::now()-start).count();
            if (r.ids.empty()) r.first=r.elapsed;
            r.ids.insert(r.ids.end(),buf,buf+n);
            if (match) {
                auto part=filter.push(decode(Ids(buf,buf+n)));
                r.text+=part;
                if(stream && !part.empty())stream(part);
                if(filter.stopped) {
                    r.stopped=true;
                    model->AbortResponse(h);
                    h=-1;
                    break;
                }
            } else if(stream)stream(decode(Ids(buf,buf+n)));
        }
    } catch (...) {
        if (h>=0) model->AbortResponse(h);
        throw;
    }
    r.cached=std::max(0,stats[0]);
    auto after=dsv41::snapshot();
    r.graphCpuHits=dsv41::graphCpuHits.load()-cpu0;
    r.graphGpuHits=dsv41::graphGpuHits.load()-gpu0;
    r.graphMisses=dsv41::graphMisses.load()-misses0;
    r.graphPromotions=dsv41::graphPromotions.load()-promotions0;
    r.decodeGraphs=dsv41::decodeGraphs.load()-decode0;
    r.verifyGraphs=dsv41::verifyGraphs.load()-verify0;
    r.draftGraphs=dsv41::draftGraphs.load()-draft0;
    r.stats={after.rounds-before.rounds,after.draft-before.draft,after.accepted-before.accepted,
             after.steps-before.steps,after.targetNs-before.targetNs,after.draftNs-before.draftNs};
    if(q.timings) {
        const auto count=std::min(r.stats.steps,dsv41::stepCapacity);
        r.timings.reserve(count);
        for(auto i=after.steps-count; i<after.steps; ++i)
            r.timings.push_back(dsv41::stepTime(i));
    }
    if(match) {
        auto tail=filter.push({},true);
        r.text+=tail;
        if(stream && !tail.empty())stream(tail);
    }
    auto raw=match?std::move(r.text):decode(r.ids);
    r.text=takeUtf8(raw,true);
    return r;
}
Json Result::report(const Request& q) const {
    const double seconds=elapsed-first, n=ids.size();
    // A final verifier can accept more tokens than the client requests.
    // Count target calls, not emitted tokens minus accepted proposals.
    const double scale=stats.steps ? 1e-6/stats.steps : 0;
    Json::object result{{"name",q.name},{"in",int(q.ids.size())},{"cached",cached},{"out",int(n)},
        {"ttft",first},{"prefill",first>0?(q.ids.size()-double(cached))/first:0},
        {"decode_s",seconds},{"tps",seconds>0?(n-1)/seconds:0},
        {"stopped",stopped},{"verify",double(stats.rounds)},{"accepted",double(stats.accepted)},{"draft",double(stats.draft)},
        {"graph_cpu_hits",double(graphCpuHits)},{"graph_gpu_hits",double(graphGpuHits)},
        {"graph_misses",double(graphMisses)},{"graph_promotions",double(graphPromotions)},
        {"decode_graphs",double(decodeGraphs)},{"verify_graphs",double(verifyGraphs)},{"draft_graphs",double(draftGraphs)},
        {"rounds",double(stats.steps)},{"round_ms",scale*(stats.targetNs+stats.draftNs)},
        {"wall_round_ms",stats.steps?1000*seconds/stats.steps:0},
        {"target_ms",scale*stats.targetNs},{"draft_ms",scale*stats.draftNs},{"text",text},{"ids",Json::array(ids.begin(),ids.end())}};
    if(q.timings) {
        Json::array trace;
        trace.reserve(timings.size());
        for(auto t:timings) trace.emplace_back(Json::array{1e-6*t.targetNs,1e-6*t.draftNs});
        result["steps_ms"]=std::move(trace);
        result["steps_offset"]=double(stats.steps-timings.size());
    }
    return result;
}
std::vector<Request> suite(Runtime& rt, const std::string& path) {
    std::ifstream f(path);
    std::vector<Request> work;
    std::string line,err;
    while (std::getline(f,line)) if(!line.empty()) {
        auto obj=Json::parse(line,err);
        if (!err.empty()) throw std::invalid_argument(err);
        work.push_back(rt.request(obj));
    }
    if (!f.eof() || work.empty()) throw std::runtime_error("invalid suite: "+path);
    return work;
}
}
