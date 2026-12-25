#pragma once
#include <fastllm_runtime/hub/launch_v1.h>
namespace fhlaunch {
struct DeepSeek : LaunchDefaults {
    static constexpr const char *name="fastdsv41", *method="dspark", *port="--port";
    static constexpr bool modelId=false;
    static constexpr int sm=120;
    static constexpr int depth=5;
    static constexpr const char *description=R"({"schema":1,"engine":"fastdsv41","family":"deepseek_v41","sm":120,"kv":["fp4","fp8","bf16"],"memory":["strict"],"speculative":["dspark"],"precision":[],"parallel":["tp","pp"],"engram":["mmap","cpu"],"protocols":["chat/completions","completions"]})";
    static Weights inspect(const Path &dir) {
        auto config=metadata(dir/"config.json");
        require(text(config["model_type"])=="deepseek_v41","expected DeepSeek V4.1");
        auto &t=config["text_config"];
        Weights w;
        w.maxContext=integer(t,"max_position_embeddings",2048,1048576,98304);
        w.draftLimit=integer(t,"dspark_block_size",0,7);
        w.scan(dir,"model.safetensors.index.json");
        return w;
    }
    static void check(const Request &r,const Weights &) {
        require(r.kv!="fp16" && r.memory!="pooled" && r.precision=="auto" &&
                r.spec!="mtp" && r.spec!="dflash2","unsupported DeepSeek option");
        require(r.chunk<=65536,"prefill chunk above 65536");
    }
    static void fit(Plan &p,const Request &r,const Weights &w) {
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
        p.host=8192+4096+(p.hybrid?w.experts:0)+(r.engram=="cpu"?w.table:0)+mib(Size(p.context-resident)*row*1024*p.batch);
        if(r.cards==2) p.arg("--"+p.parallel,2);
        if(p.hybrid) p.arg("--cache",cache);
        else p.args.push_back("--gpu");
        p.arg("--engram",r.engram=="cpu"?"cpu":"mmap");
        p.arg("--host-mb",8192);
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
