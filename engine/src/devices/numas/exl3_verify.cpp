#include "exl3_verify.h"
#include "exl3.h"
#include "devices/cpu/alivethreadpool.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#if defined(__SSE2__)
#include <immintrin.h>
#endif

namespace fastllm {
namespace {
constexpr int block = 128;
// Size work from actual route pressure, not the number of draft tokens.
// A short tail needs more jobs; with several waves per core, keep a whole
// rotation block together and avoid a second queue handoff.
int TileWidth(int slots, int width, int threads) {
    const int work = slots * width;
    if (work < threads * 64) return 32;
    if (work >= threads * 256) return block;
    return 64;
}
struct alignas(64) Counter { std::atomic<int> next; };

struct Batch {
    Data **weights;
    const int *routes;
    const float *scores;
    int topk, hidden, mid, nodes, threads, slots, gateTile, downTile;
    float limit;
    const float *input;
    float *rotated, *gateUp, *activation, *downInput, *output;
    Counter *queues;
    std::atomic<int> *pending;
    Counter *ready;
    Counter *downReady;
    const int *expertIds;

    static void Wait(const Counter &state) {
        while (state.next.load(std::memory_order_acquire) != 0) {
#if defined(__SSE2__)
            _mm_pause();
#endif
        }
    }

    void Prepare(int t) const {
        const int blocks = hidden / block;
        const int tasks = slots * 2 * blocks;
        const int end = tasks * (t + 1) / threads;
        for (int i = tasks * t / threads; i < end;) {
            const int part = i / blocks, slot = part / 2;
            const int stop = std::min(end, (part + 1) * blocks);
            for (int j = i; j < stop; ++j)
                Exl3PrepareInputBlock(*weights[2 * expertIds[slot]], part % 2,
                    input + size_t(routes[slot] / topk) * hidden, rotated + size_t(part) * hidden,
                    j % blocks * block, true);
            ready[part].next.fetch_sub(stop - i, std::memory_order_acq_rel);
            i = stop;
        }
    }

    void Activate(int expert, int slot, int first) const {
        float *g = gateUp + size_t(slot) * 2 * mid, *u = g + mid;
        Exl3FinishOutputBlock(*weights[2 * expert], 0, g, first);
        Exl3FinishOutputBlock(*weights[2 * expert], 1, u, first);
        float *a = activation + size_t(slot) * mid;
        for (int j = first; j < first + block; ++j) {
            float x = g[j], y = u[j];
            if (limit > 0) {
                x = std::min(x, limit);
                y = std::max(-limit, std::min(y, limit));
            }
            a[j] = RoundFloat32ToBFloat16RNE(x / (1.0f + std::exp(-x)) * y);
        }
        Exl3PrepareInputBlock(*weights[2 * expert + 1], 0, a, downInput + size_t(slot) * mid, first, false);
    }

    // Jobs are claimed in dependency order. A task waits only for earlier
    // stages of its own slot, never for all workers to leave a phase.
    void Project(int node, bool down) const {
        const int tile = down ? downTile : gateTile;
        if (tile == block) ProjectTiles<block>(node, down);
        else if (tile == 64) ProjectTiles<64>(node, down);
        else ProjectTiles<32>(node, down);
    }
    template<int tile>
    void ProjectTiles(int node, bool down) const {
        const int parts = down ? 1 : 2, dim = down ? hidden : mid;
        const int perNode = dim / nodes, tiles = perNode / tile;
        auto &queue = queues[node + down * nodes].next;
        for (;;) {
            int i = queue.fetch_add(1, std::memory_order_relaxed);
            if (i >= slots * tiles * parts) break;
            const int slot = i / (parts * tiles);
            const int part = i / tiles % parts, local = i % tiles * tile;
            const int col = node * perNode + local;
            const int first = col / block * block;
            const auto &weight = *weights[2 * expertIds[slot] + down];
            const int route = routes[slot];
            const size_t p = size_t(slot) * 2 + part;
            const float *x = down ? downInput + size_t(slot) * mid : rotated + p * hidden;
            float *y = down ? output + size_t(route) * hidden : gateUp + p * mid;
            Wait(down ? downReady[slot] : ready[p]);
            Exl3DotRows(weight, part, node, nodes, x, y + col, local, tile);
            auto &counter = pending[(down ? slots * mid / block : 0) + (size_t(slot) * dim + first) / block];
            if ((!down || tile != block) && counter.fetch_sub(1, std::memory_order_acq_rel) != 1) continue;
            if (!down) {
                Activate(expertIds[slot], slot, first);
                downReady[slot].next.fetch_sub(1, std::memory_order_acq_rel);
            } else {
                Exl3FinishOutputBlock(weight, 0, y, first);
                for (int j = first; j < first + block; ++j) y[j] *= scores[route];
            }
        }
    }
};

struct Worker : MultiThreadBaseOp {
    const Batch *batch;
    int id, node;
    void Run() override {
        batch->Prepare(id);
        batch->Project(node, false);
        batch->Project(node, true);
    }
};
} // namespace

bool TryExl3Verify(AliveThreadPool &pool, const NumaConfig &config,
    Data **weights, const std::vector<NumasMoeGroupedGemmExpert> &groups,
    const std::vector<int> &routes, const float *scores, int topk, float limit,
    const float *input, float *rotated, float *gateUp, float *activation,
    float *downInput, float *output) {
    const int hidden = weights[2]->dims[1], mid = weights[3]->dims[1];
    const int nodes = config.numaCnt, threads = config.threads;
    const auto active = pool.curActivateThreadInterval;
    constexpr int maxWorkers = 256, maxNodes = 16, maxBlocks = 4096, maxSlots = 64;
    const int slots = int(routes.size());
    if (weights[2]->blockM != 2 || weights[3]->blockM != 1 ||
        groups.empty() || !slots || slots > maxSlots || topk < 1 || hidden <= 0 || mid <= 0 ||
        nodes <= 0 || nodes > maxNodes || threads <= 0 || threads > maxWorkers ||
        active.first || active.second < threads || int(config.threadIdToNumaDict.size()) < threads ||
        hidden % (block * nodes) || mid % (block * nodes) ||
        size_t(slots) * (size_t(hidden) + mid) > maxBlocks * block)
        return false;
    unsigned coverage = 0;
    for (int i = 0; i < threads; ++i) {
        const int node = config.threadIdToNumaDict[i];
        if (node < 0 || node >= nodes) return false;
        coverage |= 1u << node;
    }
    if (coverage != (1u << nodes) - 1) return false;
    // Fixed bounds cover the short decode windows without heap allocation.
    // Long prefill batches and partial thread teams retain the generic path.
    Counter queues[maxNodes * 2], ready[2 * maxSlots], downReady[maxSlots];
    int expertIds[maxSlots];
    std::atomic<int> pending[maxBlocks];
    Worker workers[maxWorkers];
    const int gateTile = TileWidth(slots, 2 * mid, threads);
    const int downTile = TileWidth(slots, hidden, threads);
    Batch batch{weights, routes.data(), scores, topk, hidden, mid,
                nodes, threads, slots, gateTile, downTile, limit, input, rotated,
                gateUp, activation, downInput, output, queues, pending, ready, downReady, expertIds};
    for (int i = 0; i < threads; ++i) {
        workers[i].batch = &batch;
        workers[i].id = i;
        workers[i].node = config.threadIdToNumaDict[i];
    }
    for (const auto &group : groups) {
        for (int i = 0; i < group.rows; ++i) expertIds[group.rowOffset + i] = group.expert;
    }
    for (int i = 0; i < slots * 2; ++i) ready[i].next.store(hidden / block, std::memory_order_relaxed);
    for (int i = 0; i < slots; ++i) downReady[i].next.store(mid / block, std::memory_order_relaxed);
    for (int i = 0; i < slots * (mid + hidden) / block; ++i)
        pending[i].store((i < slots * mid / block ? 2 * block / gateTile : block / downTile), std::memory_order_relaxed);
    for (int i = 0; i < nodes * 2; ++i) queues[i].next.store(0, std::memory_order_relaxed);
    for (int i = 0; i < threads; ++i) pool.PushOp(i, &workers[i]);
    for (int i = 0; i < threads; ++i) pool.Wait(i);
    return true;
}
}
