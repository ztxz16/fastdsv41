#include "runtime.h"
#include "devices/moe_exchange.h"
#ifndef DSV41_LAB
#include <fastllm_runtime/paths.h>
#include "launch_policy.h"
#endif
#include "dsv41_capture.h"
#include <iostream>
#include <fstream>
#include <stdexcept>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <cstring>

namespace ds {
Options parse(int argc,char** argv) {
    Options o;
    if (argc<2 || std::string(argv[1])=="--help") {
        puts("fastdsv41 MODEL [--prompt TEXT | --suite FILE | --port N] [--tp N | --pp N [--pp-split L1,L2,...]] [--gpu --ep N --dp N]\n"
             "  --tp 3 --ep 3 --layers N: split resident experts across three ranks, keep the last N layers on host (1..39)\n"
             "  --threads N --cache GiB[,GiB...] --ssd-cache GiB --layers N --engram cpu|disk|cuda|mmap --exchange auto|off|N|load:N --kvmem N\n"
             "  --exchange load:N on TP3 GGUF: up to N MXFP4 experts per rank, --ep 3 --engram disk --dspark 0, batch 1, no SSD expert cache\n"
             "  --ssd-cache: host expert GiB for batch-1 GGUF on one GPU (40 offloaded layers) or TP3 EP3 (1-39 layers, --dspark 0)\n"
             "  --kv fp4|fp8|bf16 --chunk N --context N --batch N --dspark N --confidence auto|P --history\n"
             "  --think --raw --max-tokens N --temperature T --top-p P --top-k K --penalty P --repeat N\n"
             "  --load-threads N [--cache-weights] --warm FILE [--capture-moe NEW_FILE] --host-mb N --device-mb N --no-graph --no-fast-prefill --path-stats\n"
             "  --base DIR --draft GGUF --projector GGUF; without a task, read JSON Lines from stdin");
        exit(0);
    }
    std::string policy="auto", exchange="auto";
    bool hostSet=false, deviceSet=false, engramSet=false;
    o.path=argv[1];
    for(int i=2;i<argc;i++){
        std::string key=argv[i];
        auto arg=[&]() -> std::string {
            if (++i==argc) throw std::invalid_argument("missing "+key);
            return argv[i];
        };
        auto number=[&](int min=1,int max=1000000) {
            std::string x=arg();
            size_t used=0;
            int v=std::stoi(x,&used);
            if(used!=x.size() || v<min || v>max) throw std::invalid_argument(key);
            return v;
        };
        if(key=="--tp") o.tp=number(1,8);
        else if(key=="--pp") o.pp=number(1,8);
        else if(key=="--ep") o.ep=number(1,8);
        else if(key=="--dp") o.dp=number(1,8);
        else if(key=="--gpu") o.gpu=true;
        else if(key=="--batch") o.batch=number(1,256);
        else if(key=="--layers") o.layers=number(0,40);
        else if(key=="--threads") o.threads=number(1,1024);
        else if(key=="--load-threads") o.loadThreads=number(1,64);
        else if(key=="--cache-weights") o.cacheWeights=true;
        else if(key=="--ssd-cache") o.ssdCache=number(1,512);
        else if(key=="--cache" || key=="--pp-split") {
            const bool split = key=="--pp-split";
            auto &values = split ? o.ppSplit : o.perRank;
            const auto x=arg();
            size_t start=0;
            values.clear();
            for(;;) {
                size_t end=x.find(',',start);
                auto field=x.substr(start,end-start);
                size_t used=0;
                int n=std::stoi(field,&used);
                if(used!=field.size() || n<(split?1:0) || n>(split?40:512))
                    throw std::invalid_argument(key);
                values.push_back(n);
                if(end==std::string::npos)break;
                start=end+1;
            }
            if(!split) {
                o.cacheExplicit=true;
                o.cache=*std::max_element(values.begin(),values.end());
                if(values.size()==1)values.clear();
            }
        }
        else if(key=="--context") o.context=number(128,4194304);
        else if(key=="--kvmem") o.resident=number(0,4194304);
        else if(key=="--host-mb") { o.hostMB=number(64,262144); hostSet=true; }
        else if(key=="--device-mb") { o.deviceMB=number(64,131072); deviceSet=true; }
        else if(key=="--chunk") o.chunk=number();
        else if(key=="--dspark") o.dspark=number(0,7);
        else if(key=="--confidence") policy=arg();
        else if(key=="--max-tokens") o.limit=number();
        else if(key=="--temperature") o.temp=std::stod(arg());
        else if(key=="--top-p") o.topP=std::stod(arg());
        else if(key=="--top-k") o.topK=number(0);
        else if(key=="--penalty") o.penalty=std::stod(arg());
        else if(key=="--history") o.history=true;
        else if(key=="--repeat") o.repeat=number();
        else if(key=="--port") o.port=number(1,65535);
        else if(key=="--suite") o.suite=arg();
        else if(key=="--capture-moe") o.capture=arg();
        else if(key=="--warm") o.warm=arg();
        else if(key=="--prompt") o.prompt=arg();
        else if(key=="--think") o.think=true;
        else if(key=="--path-stats") o.pathStats=true;
        else if(key=="--raw") o.raw=true;
        else if(key=="--no-graph") o.graph=false;
        else if(key=="--no-fast-prefill") o.fast=false;
        else if(key=="--kv") o.kv=arg();
        else if(key=="--engram") { o.engram=arg(); engramSet=true; }
        else if(key=="--exchange") exchange=arg();
        else if(key=="--base") o.base=arg();
        else if(key=="--projector") o.projector=arg();
        else if(key=="--draft") o.draft=arg();
        else throw std::invalid_argument("unknown option "+key);
    }
    if (!o.ppSplit.empty() && (o.pp<2 || o.ppSplit.size()!=size_t(o.pp) ||
            std::accumulate(o.ppSplit.begin(),o.ppSplit.end(),0)!=40))
        throw std::invalid_argument("--pp-split requires one positive layer count per PP rank, totaling 40");
    if (o.cacheWeights && o.isGguf())
        throw std::invalid_argument("--cache-weights requires a safetensors checkpoint");
    const bool hybridEp = !o.gpu && o.tp==3 && o.ep==3 && o.layers>0 && o.layers<40;
    const bool tp3Decode = hybridEp && o.isGguf() && o.batch==1 && !o.dspark;
    if (o.ssdCache) {
        const bool single = !o.gpu && o.tp==1 && o.layers==40 && o.isGguf() && o.batch==1;
        if (o.pp!=1 || (!single && !tp3Decode))
            throw std::invalid_argument("--ssd-cache requires hybrid GGUF batch 1, single-card 40 layers or TP3 EP3 with --dspark 0");
        if (!hostSet) o.hostMB=8704;
        if (!deviceSet) o.deviceMB=640;
        if (!engramSet) o.engram="disk";
    }
    if(!o.perRank.empty() && (o.gpu || o.perRank.size()!=size_t(std::max(o.tp,o.pp))))
        throw std::invalid_argument("pass one --cache budget or one per hybrid CUDA device");
    if(!o.capture.empty() && (o.port || o.tp!=1 || o.pp!=1 || o.gpu || !o.graph ||
                              !o.dspark || o.warm.empty() || o.batch!=1))
        throw std::invalid_argument("--capture-moe requires single-GPU hybrid DSpark --warm, batch 1, no server");
    if(o.port && (!o.prompt.empty() || !o.suite.empty()))
        throw std::invalid_argument("choose either --port or --suite/--prompt; use --warm for HTTP warmup");
    if(o.dp>1 && (o.resident || o.ep!=o.tp))
        throw std::invalid_argument("DP requires world EP and cannot use KVMem");
    if(policy!="auto") {
        size_t used=0;
        double confidence=std::stod(policy,&used);
        if (used!=policy.size() || !(confidence>=0 && confidence<=1))
            throw std::invalid_argument("invalid --confidence");
        o.confidence=static_cast<float>(confidence);
    }
    if(exchange=="off") o.exchangeLimit=0;
    else if(exchange!="auto") {
        size_t used=0;
        if(exchange.compare(0,5,"load:")==0) {
            o.directExchange=true;
            exchange.erase(0,5);
        }
        int v=std::stoi(exchange,&used);
        if(used!=exchange.size() || v<0) throw std::invalid_argument("invalid --exchange");
        o.exchangeLimit=v;
    }
    if (o.directExchange && o.tp==3) {
        if (!tp3Decode || o.ssdCache || o.engram!="disk" || !o.cache || !o.exchangeLimit ||
            o.exchangeLimit >= fastllm::Block32Layout::layers * fastllm::Block32Layout::experts)
            throw std::invalid_argument("TP3 load exchange requires GGUF, --ep 3, 1-39 host layers, batch 1, "
                                        "--dspark 0, --engram disk, a positive GPU cache and no --ssd-cache");
    } else if(o.directExchange) {
        using Layout = fastllm::Block32Layout;
        if(o.isGguf() || o.gpu || o.tp!=1 || o.pp!=1 || o.layers!=Layout::layers ||
           !o.graph || !o.dspark || o.batch!=1 || o.engram!="mmap" || o.ssdCache || o.resident ||
           !o.fast || !o.capture.empty() || o.chunk>4096 || o.context>32768 || o.kv!="fp4" ||
           o.cache<8 || o.cache>48)
            throw std::invalid_argument("load exchange requires single-card native hybrid DSpark");
        if(!Layout::fits(o.exchangeLimit,Layout::targetSlots(uint64_t(o.cache)<<30)))
            throw std::invalid_argument("load exchange needs at least 384 slots plus room for draft and prefill");
    }
    // Mapped tables use the same CPU lookup and graph paths, without a
    // second 203 GB anonymous copy during repeated local development runs.
    o.mapEngram = o.engram == "mmap";
    if (o.mapEngram) o.engram = "cpu";
    if ((o.tp>1 && o.pp>1) || (o.ep!=1 && o.ep!=o.tp) || o.dp>o.tp || o.tp%o.dp ||
        (!o.gpu && ((o.ep>1 && !hybridEp) || o.dp>1)) || o.resident>o.context ||
        (o.engram!="cpu" && o.engram!="disk" && o.engram!="cuda") ||
        (o.kv!="fp4" && o.kv!="fp8" && o.kv!="bf16"))
        throw std::invalid_argument("incompatible layout or memory options");
    if (!o.isGguf() && !o.gpu && !o.mapEngram && o.engram == "cpu" && o.dspark &&
        o.tp == 2 && o.batch == 1 && o.layers > 0 && o.exchangeLimit > 0 && o.exchangeLimit < INT_MAX) {
        // Exchange is limited per rank. Defer no more than the requested
        // cache footprint, preserving parallel I/O for the rest of Engram.
        const int gib = o.perRank.empty() ? o.cache * o.tp : o.perRank[0] + o.perRank[1];
        o.exchangeBudget = uint64_t(gib) << 30;
    }
    if (o.tp==3) {
        if (o.dp!=1) throw std::invalid_argument("TP3 requires --dp 1");
        if (o.graph && !tp3Decode) {
            fprintf(stderr,"TP3: using eager execution outside single-request GGUF hybrid decode.\n");
            o.graph=false;
        }
    }
    // Hybrid workers also pack, place and register host experts. Extra
    // readers beyond saturation compete for the same memory-map lock.
    if (!o.loadThreads) o.loadThreads = o.gpu ? 24 : 12;
    return o;
}
}

#ifndef DSV41_LAB
namespace ds {
static void run(int argc,char** argv) {
    auto o=parse(argc,argv);
    if (o.pathStats && o.port) throw std::invalid_argument("--path-stats requires CLI inference");
    if (o.pathStats) flrt_paths_configure(flrt::paths::Verification | flrt::paths::Loan);
    Runtime rt(o);
    std::vector<Request> work;
    if(!o.suite.empty()) work=suite(rt,o.suite);
    if(!o.prompt.empty()) work.push_back(rt.request(Json::object{{o.raw?"raw":"prompt",o.prompt}}));
    if(!o.capture.empty()) dsv41::beginCapture(o.capture);
    if(!o.warm.empty()) for(const auto& q:suite(rt,o.warm))
        fprintf(stderr,"WARM %s\n",rt.generate(q).report(q).dump().c_str());
    if(!o.capture.empty()) dsv41::endCapture();
    if (!o.port) freeze(rt);
    auto execute=[&](const Request& q) {
        if (o.pathStats) flrt_paths_begin();
        auto r=rt.generate(q);
        if (o.pathStats) flrt_paths_end();
        printf("\nRESULT %s\n",r.report(q).dump().c_str());
        fflush(stdout);
        memoryReport();
    };
    for(int i=0;i<o.repeat;i++) for(const auto& q:work) execute(q);
    if(o.port) serve(rt);
    if(!o.port && work.empty()) {
        std::string line,err;
        while(std::getline(std::cin,line)) {
            try {
                auto json=Json::parse(line,err);
                if(!err.empty()) throw std::invalid_argument(err);
                execute(rt.request(json));
            }
            catch (const std::exception& e) { fprintf(stderr,"ERROR %s\n",e.what()); }
        }
    }
    memoryReport();
}
}
int main(int argc,char** argv){
    try {
        fhlaunch::Args launch;
        if (launch.prepare<fhlaunch::DeepSeek>(argc,argv)) return 0;
        ds::run(argc,argv);
    }
    catch(const std::exception& e){ fprintf(stderr,"ERROR %s\n",e.what()); return 1; }
    catch(const std::string& e){ fprintf(stderr,"ERROR %s\n",e.c_str()); return 1; }
    catch(const char* e){ fprintf(stderr,"ERROR %s\n",e); return 1; }
}
#endif
