#include "runtime.h"
#include <cassert>
#include <stdexcept>

static ds::Options parse(std::vector<std::string> args) {
    std::vector<char *> argv;
    for (auto &s : args) argv.push_back(s.data());
    return ds::parse(int(argv.size()), argv.data());
}

int main() {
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
