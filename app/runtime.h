#pragma once
#include "model.h"
#include "dsv41_io.h"
#include "chat.h"
#include <algorithm>
#include <chrono>
#include <functional>
#include <memory>
#include <mutex>
#include <string>

namespace ds {
using Json = json11::Json;
using Ids = std::vector<int>;
using Clock = std::chrono::steady_clock;
using Stream = std::function<void(const std::string&)>;
struct Options : dsv41::LoadOptions {
    bool pathStats = false;
    std::string path, prompt, suite, warm, kv = "fp4", engram = "cpu";
    std::string capture, base, draft, projector;
    int tp=1, pp=1, dp=1, threads=96, cache=36, layers=40, batch=1, chunk=4096;
    int context=98304, resident=0, limit=256, repeat=1, port=0, vocab=129280;
    int ssdCache=0;
    bool cacheExplicit=false, directExchange=false;
    int hostMB=4096, deviceMB=3072;
    bool history=false, graph=true, think=false, raw=false;
    double temp=0, topP=1, penalty=1;
    int topK=0;
    std::vector<int> perRank, ppSplit;
    // Routed GPU layers form a prefix. Keep their boundaries aligned with
    // the full pipeline even when the last stages offload some experts.
    int residentExperts(int rank) const {
        int left = 40 - (gpu ? 0 : layers);
        for (int i = 0; i < rank; ++i) left -= ppSplit[i];
        return std::clamp(left, 0, ppSplit[rank]);
    }
    bool isGguf() const { return path.find(".gguf")!=std::string::npos; }
};
Options parse(int argc,char **argv);
struct Image { int h,w; std::vector<float> data; };
struct Request {
    std::string name;
    Ids ids;
    fastllm::GenerationConfig gen;
    std::vector<Image> images;
    Ids grid;
    bool thinking=false, timings=false;
    std::vector<std::string> stops;
};
void expandImages(Request&,const Json&);
int launchImageRequest(fastllm::basellm&,const Request&);
struct Result {
    Ids ids;
    std::string text;
    double first=0, elapsed=0;
    int cached=0;
    bool stopped=false;
    dsv41::Stats stats{};
    uint64_t graphCpuHits=0, graphGpuHits=0, graphMisses=0, graphPromotions=0;
    uint64_t decodeGraphs=0, verifyGraphs=0, draftGraphs=0;
    std::vector<dsv41::StepTime> timings;
    Json report(const Request &q) const;
};
struct Runtime {
    Options o;
    std::unique_ptr<fastllm::basellm> model;
    bool imageInput=false;
    std::mutex tokenizer;
    explicit Runtime(Options options);
    Request request(const Json& obj);
    Result generate(const Request& q, Stream stream={});
    Ids encode(const std::string& text);
    std::string decode(const Ids& ids);
};
std::vector<Request> suite(Runtime&, const std::string& path);
std::string takeUtf8(std::string&, bool finish);
void serve(Runtime&);
void freeze(Runtime&);
void memoryReport();
}
