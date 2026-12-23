#include "devices/numas/host_placement.h"
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <string>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif
#if defined(__linux__) && !defined(DSV41_PORTABLE_HOST)
#include <linux/mempolicy.h>
#include <sched.h>
#include <sys/syscall.h>
#include <dirent.h>
#define DSV41_LINUX_POLICY
#endif

namespace fastllm::host {
int Topology::shards(int workers) const {
    // Equal worker teams, and a power-of-two divisor of every 1214 matrix.
    int n = 1;
    while (n < 16 && 2*n <= int(nodes.size()) && 2*n <= workers)
        n *= 2;
    return n;
}
int defaultWorkers(int perNode) {
    const auto &t = topology();
    const char *value = std::getenv("FT_THREADS");
    const int total = value ? std::atoi(value) : 0;
    if (total > 0) return total;
    if (perNode > 0) return int(t.nodes.size()) * perNode;
    int workers = 0;
    for (const auto &cpus : t.cpus)
        workers += std::max(1, int(cpus.size()) / 2 - 2);
    return std::max(1, workers);
}

std::map<std::string, int> moeDeviceMap(const std::map<std::string, int> &devices) {
    std::map<std::string, int> result;
    for (const auto &[name, weight] : devices) {
        // "numa" is the registered operator name, not a binding request.
        result[name == "cpu" || name == "host" ? "numa" : name] += weight;
    }
    return result;
}

int Topology::nodeForCpu(int cpu) const {
    for (std::size_t i=0; i<cpus.size(); ++i)
        if (std::find(cpus[i].begin(), cpus[i].end(), cpu)!=cpus[i].end()) return nodes[i];
    return -1;
}

std::size_t pageSize() {
    static const std::size_t page = [] {
#if defined(_WIN32)
        SYSTEM_INFO info{};
        GetSystemInfo(&info);
        return std::size_t(info.dwPageSize);
#else
        const long value = sysconf(_SC_PAGESIZE);
        return value > 0 ? std::size_t(value) : std::size_t(0);
#endif
    }();
    return page;
}

bool NodeSet::add(int node) {
    if (node < 0 || unsigned(node) >= words.size()*bits) return false;
    words[node/bits] |= 1UL << (node%bits);
    return true;
}
bool NodeSet::has(int node) const {
    return node >= 0 && unsigned(node) < words.size()*bits && (words[node/bits] & (1UL << (node%bits)));
}
bool NodeSet::bind(void *data, std::size_t bytes, bool migrate, bool interleave) const {
#ifdef DSV41_LINUX_POLICY
    return syscall(SYS_mbind, data, bytes, interleave ? MPOL_INTERLEAVE : MPOL_BIND,
                   words.data(), words.size()*bits + 1, migrate ? MPOL_MF_MOVE|MPOL_MF_STRICT : 0) == 0;
#else
    return false;
#endif
}
#ifdef DSV41_LINUX_POLICY
static bool policy(int mode, const NodeSet *nodes) {
    return syscall(SYS_set_mempolicy,mode,nodes ? nodes->words.data() : nullptr,
                   nodes ? nodes->words.size()*NodeSet::bits + 1 : 0) == 0;
}
static bool query(int *mode, NodeSet &nodes, int flags = 0) {
    return syscall(SYS_get_mempolicy,mode,nodes.words.data(),nodes.words.size()*NodeSet::bits,
                   nullptr,flags) == 0;
}
#endif
ScopedPolicy::ScopedPolicy() {
#ifdef DSV41_LINUX_POLICY
    if (!query(&mode,saved) || (mode!=MPOL_DEFAULT && mode!=MPOL_BIND &&
        mode!=MPOL_PREFERRED && mode!=MPOL_LOCAL)) mode=-1;
#endif
}
bool ScopedPolicy::bind(const NodeSet &nodes) {
#ifdef DSV41_LINUX_POLICY
    if (mode>=0 && policy(MPOL_BIND,&nodes)) {
        changed=true;
        return true;
    }
#endif
    return false;
}
bool ScopedPolicy::restore() {
#ifdef DSV41_LINUX_POLICY
    if (changed && !policy(mode,mode==MPOL_DEFAULT || mode==MPOL_LOCAL ? nullptr : &saved)) return false;
    changed=false;
#endif
    return true;
}
ScopedPolicy::~ScopedPolicy() {
    if (!restore()) std::perror("cannot restore host loader memory policy");
}

void *allocate(std::size_t bytes,int node) {
    if (!bytes) return nullptr;
#if defined(_WIN32)
    return VirtualAlloc(nullptr,bytes,MEM_RESERVE|MEM_COMMIT,PAGE_READWRITE);
#else
    void *base=mmap(nullptr,bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
    if (base==MAP_FAILED) return nullptr;
    NodeSet one;
    if (node>=0 && (!one.add(node) || !one.bind(base,bytes))) {
        munmap(base,bytes);
        return nullptr;
    }
    return base;
#endif
}
void release(void *base,std::size_t bytes) {
    if (!base) return;
#if defined(_WIN32)
    VirtualFree(base,0,MEM_RELEASE);
#else
    munmap(base,bytes);
#endif
}

bool pinWorker(int cpu,int node) {
#ifdef DSV41_LINUX_POLICY
    if (cpu<0 || cpu>=CPU_SETSIZE) return false;
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(cpu,&mask);
    if (sched_setaffinity(0,sizeof(mask),&mask)) return false;
    NodeSet one;
    return one.add(node) && policy(MPOL_BIND,&one);
#else
    return false;
#endif
}

#ifdef DSV41_LINUX_POLICY
static int nodeOf(int cpu) {
    const auto path="/sys/devices/system/cpu/cpu"+std::to_string(cpu);
    DIR *dir=opendir(path.c_str());
    if (!dir) return -1;
    int node=-1;
    while (auto *e=readdir(dir)) {
        char extra;
        if (std::sscanf(e->d_name,"node%d%c",&node,&extra)==1) break;
        node=-1;
    }
    closedir(dir);
    return node;
}
static Topology detect() {
    // Respect both taskset and the allowed memory set. If a container
    // disallows memory policies, use ordinary first-touch allocation.
    cpu_set_t inherited;
    NodeSet allowed, current;
    int mode=-1;
    if (sched_getaffinity(0,sizeof(inherited),&inherited) ||
        !query(nullptr,allowed,MPOL_F_MEMS_ALLOWED) || !query(&mode,current) ||
        (mode!=MPOL_DEFAULT && mode!=MPOL_BIND && mode!=MPOL_LOCAL)) return {};
    std::vector<std::vector<int>> cpus(allowed.words.size()*NodeSet::bits);
    for (int cpu=0;cpu<CPU_SETSIZE;++cpu) if (CPU_ISSET(cpu,&inherited)) {
        const int node=nodeOf(cpu);
        if (node<0) return {};
        if (allowed.has(node) && (mode!=MPOL_BIND || current.has(node))) cpus[node].push_back(cpu);
    }
    Topology t;
    const char *cap=std::getenv("FT_NUMAS");
    const int limit=cap ? std::atoi(cap) : 0;
    for (int i=0;i<int(cpus.size());++i) if (!cpus[i].empty()) {
        t.nodes.push_back(i);
        t.cpus.push_back(std::move(cpus[i]));
        if (limit>0 && int(t.nodes.size())>=limit) break;
    }
    if (t.nodes.size()<2) return {};
    // Probe on a private, untouched page; never change the caller's policy.
    void *base=allocate(pageSize());
    if (!base) return {};
    bool ok=true;
    for (int node:t.nodes) {
        NodeSet one;
        if (!one.add(node) || !one.bind(base,pageSize())) { ok=false; break; }
    }
    release(base,pageSize());
    return ok ? t : Topology{};
}
#endif
const Topology &topology() {
    static const Topology t=[] {
#ifdef DSV41_LINUX_POLICY
        auto t=detect();
        if (t.nodes.size()>=2) return t;
#endif
        return Topology{{-1},{{}}};
    }();
    return t;
}
} // namespace fastllm::host
