// Run against a dedicated local 1214 HF server. Use one process for the entire
// sequence: an image prefill used to retire weights captured by text graphs.
#include "json11.hpp"
#include <arpa/inet.h>
#include <unistd.h>
#include <future>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace {
using J = json11::Json;
using Obj = J::object;
using List = J::array;
int port;

void check(bool ok, const std::string &what) {
    if (!ok) throw std::runtime_error(what);
}
J parse(const std::string &text) {
    std::string err;
    J value = J::parse(text, err);
    check(err.empty(), "invalid JSON: " + err);
    return value;
}
std::string request(const std::string &path, const std::string &body = {}) {
    struct Socket { int fd; ~Socket() { if (fd >= 0) close(fd); } } s{socket(AF_INET, SOCK_STREAM, 0)};
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(port);
    timeval timeout{120, 0};
    check(s.fd >= 0 && !setsockopt(s.fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)) &&
          !connect(s.fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)), "cannot connect to local server");
    std::string data = (body.empty() ? "GET " : "POST ") + path +
        " HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: " +
        std::to_string(body.size()) + "\r\n\r\n" + body;
    for (size_t i = 0; i < data.size();) {
        auto n = send(s.fd, data.data() + i, data.size() - i, MSG_NOSIGNAL);
        check(n > 0, "send failed");
        i += n;
    }
    data.clear();
    char buf[8192];
    for (;;) {
        auto n = recv(s.fd, buf, sizeof(buf), 0);
        check(n >= 0, "receive failed or timed out");
        if (!n) break;
        data.append(buf, n);
    }
    auto pos = data.find("\r\n\r\n");
    check(!data.compare(0, 13, "HTTP/1.1 200 ") && pos != std::string::npos, data.substr(0, 240));
    return data.substr(pos + 4);
}
J chat(const std::string &prompt, Obj options = {}) {
    options.emplace("messages", List{Obj{{"role","user"},{"content",prompt}}});
    options.emplace("temperature", 0);
    options.emplace("max_tokens", 128);
    std::string response = request("/v1/chat/completions", J(options).dump());
    if (!options["stream"].bool_value()) {
        auto choice = parse(response)["choices"][0];
        check(choice["finish_reason"] == "stop", "unexpected stop: " + choice.dump().substr(0, 160));
        return choice["message"];
    }
    // The server publishes a complete tool invocation in a single final delta.
    std::istringstream stream(response);
    std::string line;
    J call;
    while (std::getline(stream, line)) {
        if (line.empty()) continue;
        if (line == "data: [DONE]") {
            check(!call.is_null(), "missing tool call");
            return call;
        }
        check(!line.compare(0, 6, "data: "), "malformed SSE");
        auto choice = parse(line.substr(6))["choices"][0];
        check(call.is_null() && choice["finish_reason"] == "tool_calls", "tool returned as text: " + line.substr(0, 160));
        call = choice["delta"];
    }
    throw std::runtime_error("incomplete SSE");
}
void probe() {
    const J tool = parse(R"({"type":"function","function":{"name":"lookup_order","description":"Return the verified status of an order.","parameters":{"type":"object","properties":{"order_id":{"type":"string","description":"Order ID"}},"required":["order_id"]}}})");
    auto m = chat("Use lookup_order now for order AB3017. Do not guess. When the tool returns, respond with only the status code.",
                  {{"tools", List{tool}}, {"stream", true}});
    auto calls = m["tool_calls"];
    auto fn = calls[0]["function"];
    check(calls.array_items().size() == 1 && !calls[0]["id"].string_value().empty() &&
          fn["name"] == "lookup_order" && parse(fn["arguments"].string_value()) == J(Obj{{"order_id","AB3017"}}),
          "incorrect tool name or arguments");
    auto result = chat("Compute 13 + 25. Reply with only the result.", {{"reasoning_effort","low"}});
    const auto &s = result["content"].string_value();
    check(!result["reasoning_content"].string_value().empty() && (s == "38" || s == "38."), "bad thinking response");
}
double replays() {
    auto count = parse(request("/metrics"))["graph"]["batch_replays"];
    check(count.is_number(), "missing target graph replay counter");
    return count.number_value();
}
void batch(int n, bool mixed) {
    const auto before = replays();
    std::vector<std::future<void>> jobs;
    for (int i = 0; i < n; ++i) jobs.emplace_back(std::async(std::launch::async, [=] {
        if (mixed && i % 2 == 0) {
            std::string pixel = i ? "0000ff" : "ff0000";
            Obj im{{"width",2},{"height",2},{"rgb_hex",pixel+pixel+pixel+pixel}};
            auto m = chat("图中这块纯色的颜色是什么？只回答颜色。", {{"images", List{im}}});
            check(m["content"].string_value().find(i ? "蓝" : "红") != std::string::npos, "wrong image color");
        } else {
            auto id = "FLAG-" + std::to_string(41790 + 17*i);
            auto m = chat("Start with " + id + " and a newline, then write a Python function using heapq to sort an array. "
                          "Do not use markdown. The first line must be exactly " + id + ".");
            const auto &s = m["content"].string_value();
            check(s.find(id) == 0 && s.find("FLAG-", id.size()) == std::string::npos, "request marker mismatch");
        }
    }));
    for (auto &job : jobs) job.get();
    check(replays() > before, "no full graph replay in batch " + std::to_string(n));
    probe();
}
}
int main(int argc, char **argv) try {
    check(argc == 2 || argc == 3, "usage: api_mixed_test PORT [cycles]");
    port = std::stoi(argv[1]);
    int cycles = argc == 3 ? std::stoi(argv[2]) : 1;
    check(port > 0 && port <= 65535 && cycles > 0, "invalid port or cycles");
    auto caps = parse(request("/v1/capabilities"));
    check(caps["image_input"].bool_value() && caps["max_concurrent_requests"].int_value() >= 8,
          "requires vision and --batch 8 or higher");
    probe();
    for (int i = 1; i <= cycles; ++i) {
        batch(3, false);  // DSpark5: 18 live rows need a padded verifier.
        batch(4, true);
        batch(8, false);
        std::cout << "PASS cycle " << i << std::endl;
    }
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
