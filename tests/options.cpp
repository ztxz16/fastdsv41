#include "runtime.h"
#include "launch_policy.h"
#include <cassert>
#include <stdexcept>

static ds::Options parse(std::vector<std::string> args) {
    std::vector<char *> argv;
    for (auto &s : args) argv.push_back(s.data());
    return ds::parse(int(argv.size()), argv.data());
}

static void hubPlacement() {
    using namespace fhlaunch;
    Weights w;
    w.fixed=9231; w.experts=282285; w.table=193666; w.vision=786; w.draft=681;
    w.draftLimit=5; w.maxContext=1048576; w.quantMethod=DeepSeek::nativeLayout;
    Request request(fhlaunch::parse(R"({"schema":1,"sm":120,"gpu_mib":66073,"host_mib":327680})"));
    Size gs=0,hs=0;
    auto plans=[&](int gib) {
        request.host=gib*1024;
        auto choices=search<DeepSeek>(request,w,gs,hs);
        for(const auto &p:choices) assert(p.host<=request.host && p.peak()<=request.budget);
        return choices;
    };
    auto launch=[&](int gib) {
        auto choices=plans(gib);
        assert(!choices.empty());
        auto args=choices.front().args;
        args.insert(args.begin(),{"run","model"});
        return ::parse(args);
    };
    auto normal=launch(320);
    assert(normal.layers==40 && normal.cache==42 && normal.hostMB==8192 && normal.exchangeLimit==INT_MAX);
    auto low=launch(254);
    assert(low.layers==40 && low.cache==42 && low.hostMB==4096 && low.mapEngram);
    assert(low.dspark==5 && low.directExchange && low.exchangeLimit==1724 && low.context==32768 && low.history);
    request.sm=89;
    auto legacy=launch(254);
    assert(legacy.layers==35 && legacy.cache==8 && !legacy.directExchange && legacy.exchangeLimit==384);
    request.sm=120;
    auto fallback=launch(248);
    assert(!fallback.dspark && fallback.layers==34 && fallback.cache==2);
    assert(plans(240).empty() && hs>0);
    request.batch=8;
    assert(launch(254).dspark==0);
    request.width=5;
    assert(plans(254).empty());
    auto multi=launch(262);
    assert(multi.batch==8 && multi.dspark==5 && multi.layers==36 && multi.exchangeLimit==384);
    request.batch=1;
    request.engram="cpu";
    assert(plans(254).empty());
    request.engram="auto";
    request.cards=2;
    assert(plans(254).empty());
    request.cards=1;
    request.context=65536;
    assert(plans(254).empty());
    request.context=0;
    request.budget=32768;
    assert(plans(254).empty());
    request.budget=66073;
    w.quantMethod.clear();
    assert(plans(254).empty());
}

int main() {
    hubPlacement();
    // 42 GiB holds 2013 target slots, of which 64 must remain loanable.
    auto atLimit = parse({"run","model","--context","32768","--engram","mmap",
                          "--cache","42","--exchange","load:1949"});
    assert(atLimit.directExchange && atLimit.exchangeLimit==1949);
    for (auto extra : std::vector<std::vector<std::string>>{
             {"--batch","2"}, {"--layers","35"}, {"--tp","2"}, {"--no-graph"}, {"--no-fast-prefill"},
             {"--dspark","0"}, {"--engram","cpu"}, {"--exchange","load:0"}, {"--exchange","load:1"},
             {"--cache","42","--exchange","load:1950"}, {"--cache","8"}, {"--exchange","load:383"},
             {"--cache","0"}, {"--kv","bf16"}, {"--context","65536"}}) {
        std::vector<std::string> args{"run","model","--context","32768","--engram","mmap","--cache","42","--exchange","load:1724"};
        args.insert(args.end(),extra.begin(),extra.end());
        try { parse(args); assert(false); }
        catch (const std::invalid_argument &) {}
    }
    auto tp3 = parse({"run", "model.gguf", "--tp", "3", "--ep", "3", "--layers", "7",
                      "--cache", "0,0,2", "--dspark", "0"});
    assert(tp3.tp==3 && tp3.ep==3 && tp3.graph && tp3.layers==7 && tp3.perRank.size()==3);
    for (const auto &extra : std::vector<std::vector<std::string>>{
             {"--no-graph"}, {"--batch","2"}, {"--dspark","1"}, {"--ep","1"}, {"--gpu"}}) {
        std::vector<std::string> args{"run","model.gguf","--tp","3","--ep","3","--layers","7","--dspark","0"};
        args.insert(args.end(), extra.begin(), extra.end());
        assert(!parse(args).graph);
    }
    assert(!parse({"run","model","--tp","3","--ep","3","--layers","7","--dspark","0"}).graph);
    auto direct3 = parse({"run","model.gguf","--tp","3","--ep","3","--layers","8","--cache","0,2,0",
                          "--engram","disk","--dspark","0","--exchange","load:92"});
    assert(direct3.directExchange && direct3.exchangeLimit==92 && !direct3.ssdCache && direct3.graph);
    assert((direct3.perRank==std::vector<int>{0,2,0}));
    for (auto extra : std::vector<std::vector<std::string>>{
             {"--dspark","1"}, {"--ssd-cache","24"}, {"--batch","2"}, {"--ep","1"},
             {"--cache","0"}, {"--cache","0,0,0"}, {"--cache","1,2"}, {"--engram","cpu"},
             {"--exchange","load:0"}, {"--exchange","load:15360"}, {"--gpu"}, {"--pp","3"}}) {
        std::vector<std::string> args{"run","model.gguf","--tp","3","--ep","3","--layers","8",
                                      "--cache","1","--engram","disk","--dspark","0","--exchange","load:20"};
        args.insert(args.end(), extra.begin(), extra.end());
        try { parse(args); assert(false); }
        catch (const std::invalid_argument &) {}
    }
    auto disk3=parse({"run","model.gguf","--tp","3","--ep","3","--layers","14","--ssd-cache","36","--dspark","0"});
    assert(disk3.graph && disk3.engram=="disk" && disk3.layers==14 && disk3.ssdCache==36);
    assert(!parse({"run","model.gguf","--tp","3","--ep","3","--layers","14","--ssd-cache","38",
                   "--dspark","0","--no-graph"}).graph);
    for (auto extra : std::vector<std::vector<std::string>>{
             {"--dspark","1"}, {"--batch","2"}, {"--ep","1"}}) {
        std::vector<std::string> args{"run","model.gguf","--tp","3","--ep","3","--layers","14",
                                      "--ssd-cache","38","--dspark","0"};
        args.insert(args.end(), extra.begin(), extra.end());
        try { parse(args); assert(false); }
        catch (const std::invalid_argument &) {}
    }
    for (auto bad : {"0", "40"}) {
        try { parse({"run","model.gguf","--tp","3","--ep","3","--layers",bad}); assert(false); }
        catch (const std::invalid_argument &) {}
    }
    try { parse({"run","model.gguf","--tp","3","--ep","3","--gpu","--dp","3"}); assert(false); }
    catch (const std::invalid_argument &) {}
    auto split = parse({"run", "model.gguf", "--pp-split", "12,11,17", "--pp", "3",
                        "--layers", "7", "--cache", "0,0,2"});
    assert(split.residentExperts(0)==12 && split.residentExperts(1)==11 && split.residentExperts(2)==10);
    assert(split.cache==2 && split.perRank[2]==2);
    split.layers=20;
    assert(split.residentExperts(1)==8 && split.residentExperts(2)==0);
    split.layers=39;
    assert(split.residentExperts(0)==1 && split.residentExperts(1)==0 && split.residentExperts(2)==0);
    try { parse({"run","model","--pp-split","40"}); assert(false); }
    catch (const std::invalid_argument &) {}
    for (auto bad : {"10,30", "0,20,20", "12,11,16", "12,11,18", "12,11,17,"}) {
        try { parse({"run","model","--pp","3","--pp-split",bad}); assert(false); }
        catch (const std::invalid_argument &) {}
    }
    auto defaults = parse({"run", "model"});
    assert(!defaults.cacheWeights && parse({"run", "model", "--cache-weights"}).cacheWeights);
    try { parse({"run", "model.gguf", "--cache-weights"}); assert(false); }
    catch (const std::invalid_argument &) {}
    assert(defaults.loadThreads == 12 && defaults.dspark == 5 && !defaults.confidence);
    assert(defaults.exchangeLimit == INT_MAX && defaults.fast && !defaults.mapEngram);
    auto disk = parse({"run", "model.gguf", "--ssd-cache", "30"});
    assert(disk.ssdCache == 30 && !disk.cacheExplicit);
    assert(disk.hostMB == 8704 && disk.deviceMB == 640 && disk.engram == "disk");
    auto tuned = parse({"run", "model.gguf", "--host-mb", "4608", "--ssd-cache", "12",
                        "--device-mb", "768", "--engram", "mmap"});
    assert(tuned.hostMB == 4608 && tuned.deviceMB == 768 && tuned.mapEngram);
    assert(parse({"run", "model.gguf", "--cache", "0", "--ssd-cache", "30"}).cacheExplicit);
    for (const auto &args : std::vector<std::vector<std::string>>{
             {"--gpu"}, {"--layers", "20"}, {"--batch", "2"}, {"--tp", "2"},
             {"--pp", "2"}, {"--ssd-cache", "0"}}) {
        std::vector<std::string> params{"run", "model.gguf", "--ssd-cache", "30"};
        params.insert(params.end(), args.begin(), args.end());
        try { parse(params); assert(false); }
        catch (const std::invalid_argument &) {}
    }
    try { parse({"run", "model", "--ssd-cache", "30"}); assert(false); }
    catch (const std::invalid_argument &) {}
    auto tp = parse({"run", "model", "--tp", "2", "--cache", "34,38", "--confidence", "0",
                     "--exchange", "32", "--engram", "mmap", "--load-threads", "48"});
    assert(tp.mapEngram && tp.engram == "cpu" && tp.perRank.size() == 2);
    assert(tp.confidence == 0.0f && tp.exchangeLimit == 32);
    assert(!tp.exchangeBudget && !defaults.exchangeBudget);
    auto resident = parse({"run", "model", "--tp", "2", "--cache", "52,55", "--exchange", "100000"});
    assert(resident.exchangeBudget == (107ull << 30));
    assert(parse({"run", "model", "--tp", "2", "--cache", "41", "--exchange", "128"}).exchangeBudget ==
           (82ull << 30));
    for (const auto &args : std::vector<std::vector<std::string>>{
             {"--batch", "2"}, {"--dspark", "0"}, {"--exchange", "auto"}, {"--exchange", "off"},
             {"--engram", "disk"}, {"--engram", "cuda"}, {"--layers", "0"}, {"--cache", "0"},
             {"--tp", "1"}, {"--tp", "4"}, {"--gpu"}}) {
        std::vector<std::string> params{"run", "model", "--tp", "2", "--exchange", "100000"};
        params.insert(params.end(), args.begin(), args.end());
        assert(!parse(params).exchangeBudget);
    }
    assert(!parse({"run", "model.gguf", "--tp", "2", "--exchange", "100000"}).exchangeBudget);
    dsv41::configureLoad(tp);
    auto gpu = parse({"run", "model", "--gpu", "--tp", "8", "--ep", "8", "--exchange", "off",
                      "--confidence", "auto", "--dspark", "0", "--no-fast-prefill"});
    assert(gpu.gpu && gpu.ep == 8 && gpu.loadThreads == 24 && !gpu.dspark);
    assert(!gpu.confidence && !gpu.exchangeLimit && !gpu.fast);
    assert(dsv41::loadOptions().loadThreads == 48 && dsv41::loadOptions().mapEngram);
    for (auto bad : {"-1", "1x", "nan", "1.1"}) {
        for (auto key : {"--confidence", "--exchange"}) {
            try { parse({"run", "model", key, bad}); assert(false); }
            catch (const std::invalid_argument &) {}
        }
    }
}
