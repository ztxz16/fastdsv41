#include "runtime.h"
#include "dsv41_graph_stats.h"
#include <fastllm_runtime/hub/fastllm_hub_v1.h>
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cctype>
#include <ctime>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <climits>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>
#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>

namespace ds {
namespace {
struct Socket {
    int fd;
    ~Socket(){ if(fd>=0) close(fd); }
    void sendAll(std::string_view s) const {
        for(size_t i=0;i<s.size();) {
            auto n=send(fd,s.data()+i,s.size()-i,MSG_NOSIGNAL);
            if(n<0 && errno==EINTR) continue;
            if(n<=0) throw std::runtime_error("client disconnected");
            i+=n;
        }
    }
    void reply(std::string status,const Json& j) const {
        auto body=j.dump();
        sendAll("HTTP/1.1 "+status+"\r\nContent-Type: application/json; charset=utf-8\r\nConnection: close\r\nContent-Length: "+
                std::to_string(body.size())+"\r\n\r\n"+body);
    }
};
using Obj=Json::object;
using List=Json::array;
const std::string model="fastdsv41";
std::atomic<uint64_t> nextId{1};
constexpr size_t maxInput=8<<20;
std::string readRequest(const Socket& s,std::string& target) {
    std::string data;
    auto receive=[&] {
        char buf[8192]; auto n=recv(s.fd,buf,sizeof(buf),0);
        if(n<=0) throw std::invalid_argument("missing request");
        data.append(buf,size_t(n));
    };
    size_t end;
    while((end=data.find("\r\n\r\n"))==std::string::npos) {
        if(data.size()>16384) throw std::invalid_argument("headers too large");
        receive();
    }
    std::string header=data.substr(0,end+2);
    size_t start=header.find("\r\n");
    target=header.substr(0,start);
    if(target.size()<10 || target.substr(target.size()-9)!=" HTTP/1.1")
        throw std::invalid_argument("requires HTTP/1.1");
    target.resize(target.size()-9);
    size_t length=0;
    bool seen=false;
    while((start+=2)<header.size()) {
        auto e=header.find("\r\n",start);
        if(e==std::string::npos) break;
        auto h=header.substr(start,e-start);
        start=e;
        auto colon=h.find(':');
        if(colon==std::string::npos) throw std::invalid_argument("invalid header");
        auto key=h.substr(0,colon);
        for(auto &c:key)c=char(std::tolower((unsigned char)c));
        if(key=="transfer-encoding") throw std::invalid_argument("use Content-Length");
        if(key!="content-length")continue;
        if(seen)throw std::invalid_argument("duplicate Content-Length");
        seen=true;
        size_t consumed=0;
        auto value=h.substr(colon+1);
        length=std::stoull(value,&consumed);
        if(consumed!=value.size() || length>maxInput)throw std::invalid_argument("invalid Content-Length");
    }
    end+=4;
    while(data.size()-end<length) receive();
    return data.substr(end,length);
}
struct Telemetry {
    fhv1::Meter meter;
    const dsv41::Stats baseline=dsv41::snapshot();
    // Only target full graphs, excluding synthetic warmup and draft launches.
    static uint64_t targetReplays() {
        return dsv41::decodeGraphs.load(std::memory_order_relaxed) +
               dsv41::verifyGraphs.load(std::memory_order_relaxed);
    }
    const uint64_t initialReplays=targetReplays();
};
void handle(Runtime& rt,Socket& s,Telemetry& telemetry) {
    bool stream=false;
    try {
        std::string target;
        auto body=readRequest(s,target);
        if(target=="GET /health") { s.reply("200 OK",Obj{{"status","ok"}}); return; }
        if(target=="GET /v1/models") {
            s.reply("200 OK",Obj{{"object","list"},{"data",List{Obj{{"id",model},{"object","model"},{"owned_by","local"}}}}});
            return;
        }
        bool caps=target=="GET /v1/capabilities";
        if(caps || target=="GET /metrics") {
            const auto& o=rt.o;
            fhv1::Profile profile{"fastdsv41",model,o.context,o.batch,o.history,true,false,false,
                                  o.dspark?"dspark":"none",rt.imageInput};
            fhv1::Sample sample;
            if(!caps) {
                const auto stats=dsv41::snapshot();
                sample.capacity=int64_t(o.context)*o.batch;
                // The scheduler publishes completed prefill chunks and emitted
                // tokens under dictLocker. The newest token is the next input.
                // Never touch a live KV tensor or wait for the forward lock.
                {
                    std::unique_lock<std::mutex> guard(rt.model->dictLocker,std::try_to_lock);
                    if(guard.owns_lock()) {
                        sample.active=0;
                        for(const auto& entry:rt.model->responseContextDict.dicts) {
                            const auto* c=entry.second;
                            if(!c || c->isEnding || c->isAbort) continue;
                            sample.active+=c->NeedsPrefill() ? c->cacheLen+c->prefillOffset
                                                            : c->inputTokens+c->curTokens-1;
                        }
                    }
                }
                sample.proposed=stats.draft-telemetry.baseline.draft;
                sample.accepted=stats.accepted-telemetry.baseline.accepted;
                sample.batchReplays=Telemetry::targetReplays()-telemetry.initialReplays;
            }
            fhv1::Json json;
            const auto payload=json.render(profile,telemetry.meter,caps,sample);
            if(payload.empty()) s.reply("500 Internal Server Error",Obj{});
            else {
                s.sendAll("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n");
                s.sendAll(payload);
            }
            return;
        }
        bool chat=target=="POST /v1/chat/completions";
        if(!chat && target!="POST /v1/completions" && target!="POST /tokenize") {
            s.reply("404 Not Found",Obj{{"error","unknown route"}}); return;
        }
        std::string err;
        auto json=Json::parse(body,err);
        if (!err.empty() || !json.is_object()) throw std::invalid_argument("invalid JSON object");
        auto obj=json.object_items();
        if(!chat && obj.count("prompt")) {
            auto& p=obj.at("prompt");
            obj[p.is_array()?"ids":"raw"]=p;
        }
        if((!chat && obj.count("tools")) || obj.count("response_format") ||
            (obj.count("n") && obj.at("n").number_value()!=1))
            throw std::invalid_argument("unsupported generation option");
        // The CLI suite retains its legacy alias. The HTTP contract never
        // interprets an additive penalty as a multiplicative one.
        if(target!="POST /tokenize" && !json["frequency_penalty"].is_null() && json["frequency_penalty"]!=0)
            throw std::invalid_argument("additive frequency_penalty unavailable, use repetition_penalty explicitly");
        auto q=rt.request(obj);
        if(target=="POST /tokenize") {
            s.reply("200 OK",Obj{{"ids",List(q.ids.begin(),q.ids.end())}});return;
        }
        fhv1::Run run(telemetry.meter,rt.o.batch);
        if(!run.pending) {
            s.reply("503 Service Unavailable",Obj{{"error",Obj{{"message","busy"}}}});
            return;
        }
        auto id="cmpl-"+std::to_string(nextId++);
        auto created=double(time(nullptr));
        const bool tools=chat && !json["tools"].array_items().empty() && json["tool_choice"]!="none";
        auto envelope=[&](const std::string& piece,const Json& finish,bool chunk,bool first,
                          const std::string& reasoning={}, List calls={}){

            Obj choice{{"index",0},{"finish_reason",finish}};
            if(chat) {
                Obj content{{"content",piece}};
                if(first || !chunk) content["role"]="assistant";
                if(!reasoning.empty())content["reasoning_content"]=reasoning;
                if(!calls.empty()) {
                    if(chunk)for(size_t i=0;i<calls.size();i++) {
                        auto item=calls[i].object_items();
                        item["index"]=int(i);
                        calls[i]=item;
                    }
                    content["tool_calls"]=calls;
                }
                choice[chunk?"delta":"message"]=content;
            } else choice["text"]=piece;
            return Obj{{"id",id},{"created",created},{"object",chat?(chunk?"chat.completion.chunk":"chat.completion"):"text_completion"},
                       {"model",model},{"choices",List{choice}}};
        };
        std::string pending;
        bool first=true;
        StopFilter reasoningEnd{{"</think>"}};
        bool reasoning=chat && q.thinking;
        Stream emit;
        if(json["stream"].bool_value()) {
            stream=true;
            s.sendAll("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n");
            // Tool responses are sent atomically: never emit half a DSML invocation as text.
            if(!tools)emit=[&](const std::string& bytes){
                pending+=bytes;
                std::string clean=takeUtf8(pending,false),thought;
                if(clean.empty())return;
                if(reasoning) {
                    thought=reasoningEnd.push(clean);
                    reasoning=!reasoningEnd.stopped;
                    clean=reasoning?"":std::move(reasoningEnd.pending);
                }
                if(clean.empty() && thought.empty())return;
                s.sendAll("data: "+Json(envelope(clean,Json(),true,first,thought)).dump()+"\n\n");
                first=false;
            };
        }
        auto result=rt.generate(q,emit);
        if(!result.ids.empty()) {
            auto first=std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(result.first));
            auto elapsed=std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(result.elapsed));
            run.timing.first=run.timing.start+first;
            run.timing.last=run.timing.start+elapsed;
        }
        std::string text=emit?takeUtf8(pending,true):std::move(result.text),thought;
        if(reasoning) {
            thought=reasoningEnd.push(text,true);
            text=reasoningEnd.stopped?std::move(reasoningEnd.pending):"";
        }
        auto calls=tools?parseCalls(text,id):List{};
        const char *finish=!calls.empty()?"tool_calls":
            !result.stopped && result.ids.size()==size_t(q.gen.output_token_limit)?"length":"stop";
        run.finish(q.ids.size(),result.cached,result.ids.size());
        auto reply=envelope(text,finish,stream,first,thought,std::move(calls));
        if(!stream || json["stream_options"]["include_usage"].bool_value())
            reply["usage"]=Obj{{"prompt_tokens",int(q.ids.size())},{"completion_tokens",int(result.ids.size())},
                {"total_tokens",int(q.ids.size()+result.ids.size())},{"prompt_tokens_details",Obj{{"cached_tokens",result.cached}}}};
        if(stream) s.sendAll("data: "+Json(reply).dump()+"\n\ndata: [DONE]\n\n");
        else s.reply("200 OK",reply);
    } catch(const std::exception& e) {
        if(!stream) s.reply("400 Bad Request",Obj{{"error",Obj{{"message",e.what()}}}});
        else s.sendAll("data: {\"error\":\"generation failed\"}\n\n");
    }
}
}
void serve(Runtime& rt) {
    Socket listener{socket(AF_INET,SOCK_STREAM|SOCK_CLOEXEC,0)};
    int flag=1;
    setsockopt(listener.fd,SOL_SOCKET,SO_REUSEADDR,&flag,sizeof(flag));
    sockaddr_in addr{};
    addr.sin_family=AF_INET;addr.sin_port=htons(rt.o.port);addr.sin_addr.s_addr=htonl(INADDR_LOOPBACK);
    if(listener.fd<0 || bind(listener.fd,reinterpret_cast<sockaddr*>(&addr),sizeof(addr)))
        throw std::runtime_error("cannot bind loopback");
    Telemetry telemetry;
    auto worker=[&]{
        for(;;){
            Socket conn{accept4(listener.fd,nullptr,nullptr,SOCK_CLOEXEC)};
            if(conn.fd<0){ if(errno!=EINTR) usleep(10000); continue; }
            timeval timeout{30,0};
            setsockopt(conn.fd,SOL_SOCKET,SO_RCVTIMEO,&timeout,sizeof(timeout));
            setsockopt(conn.fd,SOL_SOCKET,SO_SNDTIMEO,&timeout,sizeof(timeout));
            try { handle(rt,conn,telemetry); } catch(...) { /* client went away */ }
        }
    };
    // Start and park HTTP threads before sealing. Do not expose the listener
    // to requests during warmup. A failed reservation unwinds cleanly.
    std::mutex mutex;
    std::condition_variable gate;
    bool start=false,stop=false;
    std::vector<std::thread> workers;
    workers.reserve(rt.o.batch);
    try {
        for(int i=0;i<rt.o.batch;++i) workers.emplace_back([&]{
            std::unique_lock<std::mutex> lock(mutex);
            gate.wait(lock,[&]{return start || stop;});
            if(stop)return;
            lock.unlock();
            worker();
        });
        freeze(rt);
        if(listen(listener.fd,64))throw std::runtime_error("listen failed");
    } catch(...) {
        {std::lock_guard<std::mutex> lock(mutex);stop=true;}
        gate.notify_all();
        for(auto& thread:workers)thread.join();
        throw;
    }
    {std::lock_guard<std::mutex> lock(mutex);start=true;}
    gate.notify_all();
    fprintf(stderr,"API 127.0.0.1:%d\n",rt.o.port);
    worker();
}
}
