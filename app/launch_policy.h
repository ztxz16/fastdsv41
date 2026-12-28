#pragma once
#include <fastllm_runtime/hub/launch_v1.h>
#include "devices/moe_exchange.h"
#include <cstdlib>
namespace dsv41 {
void inspectGGUF(const std::string &,const std::string &,uint64_t &,uint64_t &,uint64_t &,int &);
}
namespace fhlaunch {
struct DeepSeek : LaunchDefaults {
    static constexpr const char *name="fastdsv41", *method="dspark", *port="--port";
    static constexpr bool modelId=false;
    static constexpr int sm=120;
    static constexpr int depth=5;
    using Layout=fastllm::Block32Layout;
    static constexpr const char *nativeLayout="mxfp4-1214";
    static constexpr const char *description=R"({"schema":1,"engine":"fastdsv41","family":"deepseek_v41","sm":120,"formats":["gguf","safetensors"],"kv":["fp4","fp8","bf16"],"memory":["strict"],"speculative":["dspark"],"precision":[],"parallel":["tp","pp"],"engram":["mmap","cpu"],"protocols":["chat/completions","completions"]})";
    static Weights inspect(const Path &model) {
        const bool gguf=model.extension()==".gguf" && std::filesystem::is_regular_file(model);
        Path dir=gguf?std::filesystem::absolute(model).parent_path():model;
        if(gguf && !std::filesystem::is_regular_file(dir/"config.json")) dir=dir.parent_path();
        auto config=metadata(dir/"config.json");
        require(text(config["model_type"])=="deepseek_v41","expected DeepSeek V4.1");
        auto &t=config["text_config"];
        Weights w;
        w.maxContext=integer(t,"max_position_embeddings",2048,1048576,98304);
        w.draftLimit=integer(t,"dspark_block_size",0,7);
        if(gguf) {
            require(std::filesystem::is_regular_file(dir/"tokenizer.json"),"missing DeepSeek tokenizer");
            const char *draft=std::getenv("FASTLLM_HUB_FASTDSV41_DSPARK_FILE");
            if(draft && *draft) {
                require(Path(draft).is_absolute() && std::filesystem::is_regular_file(draft) &&
                        Path(draft).extension()==".gguf","missing DSpark GGUF");
                w.draftDir=draft;
                w.draft=mib(std::filesystem::file_size(draft));
            }
            uint64_t fixed=0, experts=0, table=0;
            dsv41::inspectGGUF(model.string(),w.draftDir,fixed,experts,table,w.draftLimit);
            require(fixed && experts && table,"incomplete DeepSeek GGUF or Engram table");
            w.fixed=mib(fixed);
            w.experts=mib(experts);
            w.table=mib(table);
            w.quantMethod="gguf:"+dir.string();
            return w;
        }
        w.scan(dir,"model.safetensors.index.json");
        const auto &q=config["quantization_config"];
        if(q["expert_dtype"].string_value()=="fp4" && q["scale_fmt"].string_value()=="ue8m0" &&
           t["hidden_size"]==Layout::hidden && t["moe_intermediate_size"]==Layout::inter &&
           t["num_hidden_layers"]==Layout::layers && t["n_routed_experts"]==Layout::experts &&
           t["num_nextn_predict_layers"]==3 && t["dspark_n_routed_experts"]==128 &&
           w.experts==(Layout::layers+1)*Layout::layerMiB && w.draft)
            w.quantMethod=nativeLayout;
        return w;
    }
    static void check(const Request &r,const Weights &) {
        require(r.kv!="fp16" && r.memory!="pooled" && r.precision=="auto" &&
                r.spec!="mtp" && r.spec!="dflash2","unsupported DeepSeek option");
        require(r.chunk<=65536,"prefill chunk above 65536");
    }
    // Charge exclusive slots or whole CUDA layers against the same GPU
    // budget. Never credit a post-warmup release towards the load peak.
    static void fitHost(Plan &p,const Request &r,const Weights &w,Size &cache,Size &hostArena) {
        if(!p.hybrid || p.host<=r.host || r.cards!=1 || w.quantMethod!=nativeLayout ||
           p.batch>8 || p.chunk>4096 || p.context>32768 || r.engram=="cpu" || p.resident ||
           p.peak()>r.budget)
            return;
        constexpr Size layerMiB=Layout::layerMiB;
        const Size hostWeights=w.experts-(p.width?0:layerMiB);
        // The complete draft normally retires before the sealed arena
        // is faulted in. Without it, budget for both peaks overlapping.
        hostArena=4096;
        const Size overhead=hostArena+(p.width?7680:10240)+(p.batch-1)*128;
        if(p.batch==1 && p.width && r.sm==sm && p.dtype=="fp4") {
            // The full draft retires before warmup; do not count that
            // saving during HF import. Keep room for the prefill loan.
            constexpr Size record=Layout::stride;
            const Size peak=std::max(hostWeights+8704,hostWeights-layerMiB+overhead);
            const Size shortfall=std::max<Size>(0,peak-r.host);
            const Size slots=(shortfall*(1<<20)+record-1)/record;
            if(Layout::fits(slots,Layout::targetSlots(cache<<30))) {
                p.host=peak-slots*record/(1<<20);
                p.arg("--exchange","load:"+std::to_string(slots));
                return;
            }
        }
        const Size wanted=(std::max<Size>(0,hostWeights+overhead-r.host)+layerMiB-1)/layerMiB;
        // Keep the entire native draft plus at least one GiB for target
        // admissions. Allow for Marlin metadata and whole-GiB cache rounding.
        constexpr Size repackMargin=512;
        const Size minCache=p.width?8:2;
        const Size budget=std::min<Size>(48*1024,r.budget-p.peak()+p.experts);
        const Size available=std::max<Size>(0,budget-minCache*1024-repackMargin);
        const Size direct=std::min(wanted,available/layerMiB);
        p.host=hostWeights+overhead-direct*layerMiB;
        if(direct) {
            p.arg("--layers",Layout::layers-direct);
            cache=(budget-direct*layerMiB-repackMargin)/1024;
            p.experts=cache*1024+direct*layerMiB;
            p.extra+=repackMargin;
        }
        if(p.width) p.arg("--exchange",Layout::experts);
    }
    static void fit(Plan &p,const Request &r,const Weights &w) {
        if(w.quantMethod.compare(0,5,"gguf:")==0) {
            p.arg("--base",w.quantMethod.substr(5));
            if(p.width) p.arg("--draft",w.draftDir);
        }
        p.dtype=r.kv=="auto"?"fp4":r.kv;
        p.resident=r.resident;
        Size resident=r.resident?r.resident:p.context;
        Size row=p.dtype=="fp4"?12:p.dtype=="fp8"?20:36;
        p.kv=mib(resident*row*1024*p.batch);
        p.fixed=w.fixed+w.vision;
        // Arena sizes are additional workspace, not the VRAM budget.
        Size arena=6144+std::max(0,p.chunk-4096)/8;
        p.workspace=arena+2048+p.batch*256;
        p.graphs=1024+p.batch*128;
        p.draft=p.width?w.draft+512:0;
        p.extra=1536;
        Size full=(w.experts+r.cards-1)/r.cards;
        Size cache=std::clamp<Size>((r.budget-p.peak())/1024,8,48);
        p.hybrid=full>cache*1024 && r.offload!="deny";
        p.experts=p.hybrid?cache*1024:full;
        Size hostArena=8192;
        p.host=hostArena+4096+(p.hybrid?w.experts:0)+(r.engram=="cpu"?w.table:0)+mib(Size(p.context-resident)*row*1024*p.batch);
        fitHost(p,r,w,cache,hostArena);
        if(r.cards==2) p.arg("--"+p.parallel,2);
        if(p.hybrid) p.arg("--cache",cache);
        else p.args.push_back("--gpu");
        p.arg("--engram",r.engram=="cpu"?"cpu":"mmap");
        p.arg("--host-mb",hostArena);
        p.arg("--device-mb",arena);
        if(r.threads)p.arg("--threads",r.threads);
        p.arg("--kv",p.dtype);
        if(r.resident)p.arg("--kvmem",r.resident);
        p.arg("--chunk",p.chunk);
        if(p.prefix)p.args.push_back("--history");
        p.arg("--dspark",p.width);
        if(p.width)p.arg("--confidence",r.threshold);
    }
};
}
