#pragma once
#include "json11.hpp"
#include <string>
#include <vector>

namespace ds {
using Json = json11::Json;
struct Chat {
    bool thinking=false;
    int effort=75;
    std::string prompt;
};
// DSV4.1 chat serialization is independent of the tensor engine.
Chat formatChat(const Json& obj,bool defaultThinking);
std::vector<std::string> stopStrings(const Json& obj);
struct StopFilter {
    std::vector<std::string> stops;
    std::string pending;
    bool stopped=false;
    std::string push(const std::string& chunk,bool finish=false);
};
// Parse only complete, well formed DSML at the end of an assistant message.
Json::array parseCalls(std::string& text, const std::string& id);
}
