#include "chat.h"
#include <cassert>
#include <iostream>
#include <stdexcept>
using namespace ds;
using Obj=Json::object;
using List=Json::array;

int main() {
    Obj q{{"prompt","Hello"}};
    assert(formatChat(q,false).prompt=="<｜begin▁of▁sentence｜><｜User｜>Hello<｜Assistant｜></think>");
    q["reasoning_effort"]="max";
    auto chat=formatChat(q,false);
    assert(chat.thinking && chat.effort==100);
    assert(chat.prompt=="<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 100 (range 1-100, the higher the value, the more thorough the reasoning)\n\n<｜User｜>Hello<｜Assistant｜><think>");
    q["reasoning_effort"]="none";
    assert(!formatChat(q,true).thinking);
    q["messages"]=List{Obj{{"role","system"},{"content","A"}},Obj{{"role","user"},{"content","B"}},
        Obj{{"role","assistant"},{"content","C"}}, Obj{{"role","user"},{"content","D"}},
        Obj{{"role","user"},{"content","E"}}};
    assert(formatChat(q,false).prompt=="<｜begin▁of▁sentence｜><｜System｜>A<｜User｜>B<｜Assistant｜></think>C<｜end▁of▁sentence｜><｜User｜>D\n\nE<｜Assistant｜></think>");
    bool rejected=false;
    q["reasoning_effort"]=101;
    try {formatChat(q,false);} catch(const std::invalid_argument&) {rejected=true;}
    assert(rejected);
    const std::string sample="你好</think>结果";
    for(size_t i=0;i<sample.size();++i) {
        StopFilter f{{"</think>"}};
        auto a=f.push(sample.substr(0,i));
        bool match=f.stopped;
        auto b=f.push(sample.substr(i));
        assert(a+b=="你好" && f.stopped);
        assert(f.pending+(match?sample.substr(i):"")=="结果");
    }
    StopFilter f{{"\n\n","</end>"}};
    assert(f.push("X</en")=="X" && f.push("Y\n")=="</enY" && f.push("\nX")=="" && f.stopped);
    StopFilter g{{"ok"}};
    assert(g.push("no")=="n" && g.push({},true)=="o" && !g.stopped);
    Obj call{{"function",Obj{{"name","weather"},{"arguments","{\"x\":2,\"city\":\"南京\"}"}}}};
    Obj query{{"messages",List{Obj{{"role","user"},{"content","test"}},
        Obj{{"role","assistant"},{"tool_calls",List{call,call}}},Obj{{"role","tool"},{"content","done"}}}},
        {"tools",List{Obj{{"function",Obj{{"name","weather"}}}}}}};
    auto str=formatChat(query,false).prompt;
    auto start=str.rfind("<｜DSML｜ calls>");
    assert(start!=std::string::npos && str.find("<tool_result>done</tool_result>")!=std::string::npos);
    auto output="abc\n\n"+str.substr(start,str.find("<｜end▁of▁sentence｜>",start)-start);
    auto bad=output+"x";
    assert(parseCalls(bad,"1").empty() && bad==output+"x");
    auto calls=parseCalls(output,"1");
    assert(calls.size()==2 && output=="abc" && calls[0]["id"]!=calls[1]["id"]);
    std::string err;
    auto args=Json::parse(calls[1]["function"]["arguments"].string_value(),err);
    assert(err.empty() && args["x"]==2 && args["city"]=="南京");
    std::cout<<"OK chat, thinking, stop boundaries, DSML calls\n";
}
