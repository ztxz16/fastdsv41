#include "devices/numas/host_placement.h"
#include <cstdlib>

namespace fastllm::host {
int defaultWorkers() {
    const auto &t = topology();
    const char *value = std::getenv("FT_THREADS");
    const int total = value ? std::atoi(value) : 0;
    if (total > 0) return total;
    int workers = 0;
    for (const auto &cpus : t.cpus)
        workers += std::max(1, int(cpus.size()) / 2 - 2);
    return std::max(1, workers);
}

std::map<std::string, int> moeDeviceMap(const std::map<std::string, int> &devices) {
    std::map<std::string, int> result;
    for (const auto &[name, weight] : devices) {
        // "numa" is the registered operator name, not a binding request.
        result[name == "cpu" || name == "host" || name == "numas" ? "numa" : name] += weight;
    }
    return result;
}
} // namespace fastllm::host
