// Read RESULT lines from fastdsv41 or the previous 1214 panel JSONL.
// Do not emit prompts or generated content.
#include "json11.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <regex>
#include <stdexcept>
#include <string>
#include <vector>
namespace {
using json11::Json;
struct Summary {
    long long tokens=0,accepted=0,proposed=0;
    double seconds=0;
    int tasks=0;
    std::map<int,std::vector<double>> prefill;
    void add(const Json &item) {
        if (!item.is_object()) throw std::runtime_error("expected object");
        const auto &name=item["name"].string_value();
        static const std::regex p("^c[0-9]+_[0-9]+$"), d("^(zh|eng|py|code[0-9]+)_[0-9]+$");
        int n=(item["in"].is_number()?item["in"]:item["n"]).int_value();
        if(std::regex_match(name,p)) {
            if(n<=0 || item["cached"].int_value() || item["prefill"].number_value()<=0)
                throw std::runtime_error("invalid cold prefill");
            prefill[n].push_back(item["prefill"].number_value());
        } else if(std::regex_match(name,d)) {
            if(item["out"].int_value()!=256 || item["cached"].int_value() || item["decode_s"].number_value()<=0)
                throw std::runtime_error("decode panel requires uncached 256-token outputs");
            int h=item["accepted"].int_value(), k=(item["draft"].is_number()?item["draft"]:item["proposed"]).int_value();
            if(h<0||h>k||h>=255)throw std::runtime_error("unexpected acceptance counters");
            ++tasks;tokens+=255;accepted+=h;proposed+=k;seconds+=item["decode_s"].number_value();
        }
    }
    void print(){
        for(auto &entry:prefill) {
            auto &data=entry.second;
            std::sort(data.begin(),data.end());
            size_t n=data.size();
            printf("prefill %d: %.2f tok/s (median, n=%zu)\n",entry.first,
                .5*(data[(n-1)/2]+data[n/2]),n);
        }
        if(!tasks && prefill.empty())throw std::runtime_error("no panel samples");
        if(tasks) {
            if(tasks%12)throw std::runtime_error("incomplete decode panel");
            printf("decode: %.3f tok/s, %.3f ms/round (estimate), %lld tokens in %.6fs, accepted %lld/%lld\n",
                tokens/seconds,1000*seconds/(tokens-accepted),tokens,seconds,accepted,proposed);
        }
    }
};
}
int main(int argc,char** argv) {
    try {
        if(argc<2)throw std::runtime_error("usage: panel_report LOG...");
        for(int i=1;i<argc;++i) {
            std::cout<<argv[i]<<'\n';
            std::ifstream f(argv[i]);
            if(!f)throw std::runtime_error("cannot read input file");
            std::string l,error;
            Summary data;
            while(std::getline(f,l)) {
                if(l.rfind("RESULT ",0)==0)l.erase(0,7);
                else if(l.empty() || l[0]!='{')continue;
                auto item=Json::parse(l,error);
                if(!error.empty())throw std::runtime_error(error);
                data.add(item);
            }
            data.print();
        }
    } catch (const std::exception& e) {
        std::cerr<<e.what()<<'\n';
        return 1;
    }
}
