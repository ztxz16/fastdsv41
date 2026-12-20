#include "chat.h"
#include <algorithm>
#include <cmath>
#include <string_view>
#include <stdexcept>

namespace ds {
namespace {
using Obj=Json::object;
using List=Json::array;
using Error=std::invalid_argument;
const std::string calls="<｜DSML｜ calls>", endCalls="</｜DSML｜ calls>";
const std::string invoke="<｜DSML｜ invoke name=\"", endInvoke="</｜DSML｜ invoke>";
const std::string param="<｜DSML｜ parameter name=\"", endParam="</｜DSML｜ parameter>";

std::string qualified(const std::string& name,const Json& ns=Json()) {
    auto prefix=ns.is_object()?ns["name"].string_value():ns.string_value();
    auto label=prefix.empty() || name.rfind(prefix+"::",0)==0 ? name : prefix+"::"+name;
    if(name.empty() || label.find_first_of("\"<>\r\n")!=std::string::npos)
        throw Error("invalid tool, namespace or argument name");
    return label;
}
std::string schemas(const Json& tools) {
    if(tools.is_null())return {};
    if(!tools.is_array())throw Error("tools must be an array");
    if(tools.array_items().empty())return {};
    std::string result="\n\n## Tools\n\nUse the following format to request a tool:\n\n"
        "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"$TOOL_NAME\">\n"
        "<｜DSML｜ parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</｜DSML｜ parameter>\n"
        "</｜DSML｜ invoke>\n</｜DSML｜ calls>\n\n"
        "Use string=\"true\" for raw strings and string=\"false\" for JSON. "
        "You may include multiple parameters and invocations. Finish thinking before invoking a tool."
        "\n\n### Available Tool Schemas\n\n";
    bool first=true;
    for(const auto& tool:tools.array_items()){
        const auto& fn=tool["function"].is_object()?tool["function"]:tool;
        const auto& ns=tool["namespace"].is_null()?fn["namespace"]:tool["namespace"];
        auto fields=fn.object_items();
        fields.erase("namespace");
        fields["name"]=qualified(fn["name"].string_value(),ns);
        if(!ns["description"].string_value().empty())
            fields["description"]=ns["description"].string_value()+"\n"+fn["description"].string_value();
        if(!first)result+='\n';
        first=false;
        result+=Json(fields).dump();
    }
    return result;
}
std::string encodeCalls(const Json& data) {
    if(data.array_items().empty())return {};
    std::string result="\n\n"+calls+"\n";
    for(const auto& item:data.array_items()) {
        const auto& f=item["function"];
        result+=invoke+qualified(f["name"].string_value(),item["namespace"])+"\">\n";
        auto a=f["arguments"];
        std::string error;
        if(a.is_string())a=Json::parse(a.string_value(),error);
        if(!a.is_object() || !error.empty())throw Error("tool arguments must be a JSON object");
        for(const auto& [key,val]:a.object_items()) {
            result+=param+qualified(key)+"\" string=\"";
            result+=(val.is_string()?"true\">"+val.string_value():"false\">"+val.dump());
            result+=endParam+"\n";
        }
        result+=endInvoke+"\n";
    }
    return result+endCalls;
}
std::string content(const Json& m) {
    const auto& c=m["content"];
    if(c.is_string())return c.string_value();
    if(c.is_null() && m["tool_calls"].is_array())return {};
    if(!c.is_array())throw Error("expected message text or content blocks");
    std::string text;
    for(const auto& b:c.array_items()) {
        if(!text.empty())text+="\n\n";
        if(b["type"]=="text" && b["text"].is_string())text+=b["text"].string_value();
        else if(b["type"]=="image")text+="<｜deepseek_image｜>";
        else throw Error("use text or image blocks and top-level RGB images");
    }
    return text;
}
int effort(const Json& e) {
    const auto& s=e.string_value();
    if(e.is_null()||s=="none"||s=="medium"||s=="high"||s=="xhigh")return 75;
    if(s=="low"||s=="minimal")return 50;
    if(s=="max")return 100;
    if(e.is_number()&&e.number_value()>=1&&e.number_value()<=100&&e.number_value()==std::floor(e.number_value()))
        return int(e.number_value());
    if(!s.empty() && s.size()<=3 && s.find_first_not_of("0123456789")==std::string::npos) {
        int n=std::stoi(s);
        if(n>=1 && n<=100)return n;
    }
    throw Error("reasoning_effort must be 1..100, none, minimal, low, medium, high, xhigh or max");
}
}

Chat formatChat(const Json& obj,bool defaultThinking) {
    const auto& kw=obj["chat_template_kwargs"];
    const auto& e=kw["reasoning_effort"].is_null()?obj["reasoning_effort"]:kw["reasoning_effort"];
    Chat chat{e.is_null()?defaultThinking:e!="none",effort(e),"<｜begin▁of▁sentence｜>"};
    for(auto flag:{&obj["thinking"],&obj["enable_thinking"],&kw["thinking"],&kw["enable_thinking"]}) {
        if(flag->is_null())continue;
        if(!flag->is_bool())throw Error("thinking must be boolean");
        chat.thinking=flag->bool_value();
    }
    const auto& mode=obj["thinking_mode"];
    if(!mode.is_null()) {
        if(mode!="thinking" && mode!="chat")throw Error("invalid thinking_mode");
        chat.thinking=mode=="thinking";
    }
    auto messages=obj["messages"].array_items();
    if(!obj["messages"].is_null() && messages.empty())throw Error("expected non-empty messages");
    if(messages.empty()) {
        if(!obj["prompt"].is_string())throw Error("expected prompt, messages, raw or ids");
        messages.emplace_back(Obj{{"role","user"},{"content",obj["prompt"]}});
    }
    const auto tools=obj["tool_choice"]=="none"?std::string():schemas(obj["tools"]);
    if(!obj["tool_choice"].is_null() && obj["tool_choice"]!="none" && obj["tool_choice"]!="auto")
        throw Error("only auto and none are supported for tool_choice");
    auto& text=chat.prompt;
    bool system=messages[0]["role"]=="system";
    if(chat.thinking || system || !tools.empty())text+="<｜System｜>";
    if(chat.thinking)text+="Reasoning Effort: "+std::to_string(chat.effort)+
            " (range 1-100, the higher the value, the more thorough the reasoning)\n\n";
    if(system)text+=content(messages[0]);
    text+=tools;
    std::string prev;
    const bool retain=chat.thinking && (!tools.empty() || kw["drop_thinking"]==false);
    for(size_t i=system?1:0;i<messages.size();++i){
        const auto& m=messages[i];
        auto role=m["role"].string_value();
        auto s=content(m);
        if(role=="assistant") {
            text+="<｜Assistant｜>";
            if(retain)text+="<think>"+m["reasoning_content"].string_value();
            text+="</think>"+s+encodeCalls(m["tool_calls"])+"<｜end▁of▁sentence｜>";
        } else if(role=="system")text+="<｜System｜>"+s;
        else if(role=="user" || role=="tool") {
            text+=(prev=="user" || prev=="tool")?"\n\n":"<｜User｜>";
            text+=role=="tool"?"<tool_result>"+s+"</tool_result>":s;
        } else throw Error("invalid chat role");
        prev=role;
    }
    if(prev.empty() || prev=="assistant")throw Error("expected a final user, tool or follow-up system message");
    text+=chat.thinking?"<｜Assistant｜><think>":"<｜Assistant｜></think>";
    return chat;
}

std::vector<std::string> stopStrings(const Json& obj) {
    const auto& stop=obj["stop"];
    std::vector<std::string> result;
    if(stop.is_null())return result;
    if(stop.is_string())result.push_back(stop.string_value());
    else if(stop.is_array() && stop.array_items().size()<=16)
        for(const auto& s:stop.array_items())result.push_back(s.string_value());
    else throw Error("expected stop string or array of up to 16 strings");
    for(const auto& s:result)if(s.empty()||s.size()>4096)throw Error("invalid stop string");
    return result;
}

std::string StopFilter::push(const std::string& chunk,bool finish) {
    if(stopped)return {};
    if(stops.empty())return chunk;
    pending+=chunk;
    size_t n=pending.size();
    for(const auto& s:stops)n=std::min(n,pending.find(s));
    if(n<pending.size())stopped=true;
    if(!stopped && !finish)for(const auto& s:stops) {
        size_t count=std::min(pending.size(),s.size()-1);
        while(count && pending.compare(pending.size()-count,count,s,0,count)!=0)--count;
        n=std::min(n,pending.size()-count);
    }
    auto result=pending.substr(0,n);
    if(stopped) {
        for(const auto& s:stops)if(pending.compare(n,s.size(),s)==0) {
            pending.erase(0,n+s.size());
            break;
        }
    } else pending.erase(0,n);
    return result;
}

Json::array parseCalls(std::string& text,const std::string& id) {
    auto pos=text.rfind(calls);
    if(pos==std::string::npos)return {};
    size_t i=pos+calls.size();
    auto space=[&]{while(i<text.size() && std::string_view(" \t\r\n").find(text[i])!=std::string_view::npos)++i;};
    auto eat=[&](const std::string& tag){
        if(text.compare(i,tag.size(),tag))return false;
        i+=tag.size();return true;
    };
    auto read=[&](const std::string& end){
        auto j=text.find(end,i);
        if(j==std::string::npos)throw Error("incomplete DSML");
        auto v=text.substr(i,j-i);
        i=j+end.size();return v;
    };
    List result;
    try {
        space();
        while(eat(invoke)) {
            auto name=qualified(read("\">"));
            Obj args;
            space();
            while(eat(param)) {
                auto key=qualified(read("\" string=\""));
                auto flag=read("\">");
                auto val=read(endParam);
                if(args.count(key))return {};
                if(flag=="true")args[key]=val;
                else if(flag=="false"){
                    std::string error;
                    args[key]=Json::parse(val,error);
                    if(!error.empty())return {};
                } else return {};
                space();
            }
            if(!eat(endInvoke))return {};
            int n=int(result.size());
            result.emplace_back(Obj{{"type","function"},{"id","call_"+id+"_"+std::to_string(n)},
                {"function",Obj{{"name",name},{"arguments",Json(args).dump()}}}});
            space();
        }
        if(!eat(endCalls) || result.empty())return {};
        space();
        if(i!=text.size())return {};
    } catch(const Error&){return {};}
    while(pos && text[pos-1]=='\n')--pos;
    text.resize(pos);
    return result;
}
}
