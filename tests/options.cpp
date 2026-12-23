#include "runtime.h"
#include <cassert>
#include <stdexcept>

static ds::Options parse(std::vector<std::string> args) {
    std::vector<char *> argv;
    for (auto &s : args) argv.push_back(s.data());
    return ds::parse(int(argv.size()), argv.data());
}

int main() {
    auto defaults = parse({"run", "model"});
    assert(defaults.loadThreads == 12 && defaults.dspark == 5 && !defaults.confidence);
    assert(defaults.exchangeLimit == INT_MAX && defaults.fast && !defaults.mapEngram);
    auto tp = parse({"run", "model", "--tp", "2", "--cache", "34,38", "--confidence", "0",
                     "--exchange", "32", "--engram", "mmap", "--load-threads", "48"});
    assert(tp.mapEngram && tp.engram == "cpu" && tp.perRank.size() == 2);
    assert(tp.confidence == 0.0f && tp.exchangeLimit == 32);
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
