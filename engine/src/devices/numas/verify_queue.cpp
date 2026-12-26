#include "verify_queue.h"
#include "devices/numas/verify_pipeline.h"
#include "devices/numas/numas.h"
#include <climits>

namespace fastllm {
    bool FitsVerifyPipeline(int shards, size_t experts) {
        return VerifyPipeline::Fits(shards, experts);
    }

    int Block32ColumnsPerTask(int gateBlock) {
        constexpr int columns = 208;
        return columns - columns % gateBlock;
    }

    // Enumerate nearby chunk counts so the selected experts form complete
    // worker waves. Round the corresponding width up to a small column tile;
    // deriving it from the count avoids the nearly empty last task produced
    // by keeping the original width. If no nearby partition fits, retain it.
    int SelectNumasMoeBalancedColumnsPerTask(
        int columns, int experts, int workers, int preferredColumns
    ) {
        if (columns <= 0 || experts <= 0 || workers <= 0 || preferredColumns <= 0) {
            return preferredColumns;
        }
        constexpr int alignment = 8;
        const int minColumns = std::max(alignment, preferredColumns / 2);
        const int maxColumns = preferredColumns * 2;
        const int preferredChunks = (columns + preferredColumns - 1) / preferredColumns;
        const int maxChunks = (columns + minColumns - 1) / minColumns;
        int bestColumns = preferredColumns;
        int bestChunkDistance = INT_MAX;
        int bestWidthDistance = INT_MAX;
        for (int chunks = 1; chunks <= maxChunks; ++chunks) {
            if ((int64_t)experts * chunks % workers != 0) continue;
            const int width = ((columns + chunks - 1) / chunks + alignment - 1) /
                alignment * alignment;
            if (width < minColumns || width > maxColumns ||
                (columns + width - 1) / width != chunks) continue;
            const int chunkDistance = std::abs(chunks - preferredChunks);
            const int widthDistance = std::abs(width - preferredColumns);
            if (chunkDistance < bestChunkDistance ||
                (chunkDistance == bestChunkDistance && widthDistance < bestWidthDistance)) {
                bestColumns = width;
                bestChunkDistance = chunkDistance;
                bestWidthDistance = widthDistance;
            }
        }
        return bestColumns;
    }

    // Keep several tasks per worker for uneven expert groups. Column tiles
    // need not divide the matrix width; the queue handles the final tail.
    int SelectNumasMoeGroupedColumnsPerTask(
        int columns, int experts, int workers, int alignment
    ) {
        constexpr int minColumns = 64;
        constexpr int workerWaves = 8;
        if (columns <= minColumns || experts <= 0 || workers <= 0) {
            return minColumns;
        }
        const int64_t targetChunks = std::max<int64_t>(
            1, ((int64_t)workers * workerWaves + experts - 1) / experts);
        const int width = (columns + targetChunks - 1) / targetChunks;
        return std::max(minColumns, (width + alignment - 1) / alignment * alignment);
    }

    void MultiThreadNumasMoeGemmQueueOp::Run() {
        const int tasks = context->TaskCount();
        for (int id = firstTask; id < tasks; id = next->fetch_add(1, std::memory_order_relaxed)) {
            RunTask(id);
            if (pipeline) pipeline->Publish(id / context->chunksPerExpert);
        }
        if (!pipeline) return;
        // All local gate tasks have been claimed. Only wait for the
        // expert being consumed, never for work still in our own queue.
        context = down;
        pipeline->Consume(down->nid, down->TaskCount(), down->chunksPerExpert,
                          [this](int id) { RunTask(id); });
    }

    struct NumasMoeGemmSchedulerWorkspace {
        // Each shard repeatedly claims its own tasks. Keep the counters
        // on distinct cache lines even when the arena packs small objects.
        struct alignas(64) Cursor { std::atomic<int> next; };
        std::unique_ptr<Cursor[]> cursors;
        int capacity = 0;
        std::vector<MultiThreadNumasMoeGemmQueueOp> workers;
        std::vector<int> workerThreadIds;
    };

    void ScheduleNumasMoeGemmQueue(
        std::vector<NumasMoeGemmQueueContext> &contexts,
        const std::function<void()> *submitGpu,
        std::vector<NumasMoeGemmQueueContext> *down
    ) {
        auto *pool = GetHostMoePool();
        auto *numaConfig = GetNumaConfig();
        static thread_local NumasMoeGemmSchedulerWorkspace workspace;
        static thread_local VerifyPipeline pipeline;
        if (down)
            pipeline.Reset(numaConfig->numaCnt, contexts.front().groupedExperts->size(),
                           contexts.front().chunksPerExpert);
        if (workspace.capacity < numaConfig->numaCnt) {
            workspace.cursors = std::make_unique<NumasMoeGemmSchedulerWorkspace::Cursor[]>(numaConfig->numaCnt);
            workspace.capacity = numaConfig->numaCnt;
        }
        auto &workers = workspace.workers;
        auto &workerThreadIds = workspace.workerThreadIds;
        workers.clear();
        workerThreadIds.clear();
        workers.reserve(numaConfig->threads);
        workerThreadIds.reserve(numaConfig->threads);

        for (int nid = 0; nid < numaConfig->numaCnt; nid++) {
            auto &context = contexts[nid];
            const auto &nodeThreads =
                numaConfig->numaToCpuDict[nid];
            int workerCount = std::min(
                (int)nodeThreads.size(), context.TaskCount());
            auto &next = workspace.cursors[nid].next;
            next.store(workerCount, std::memory_order_relaxed);
            for (int i = 0; i < workerCount; i++) {
                workers.emplace_back(&context, &next, i);
                if (down) {
                    workers.back().pipeline = &pipeline;
                    workers.back().down = &(*down)[nid];
                }
                workerThreadIds.push_back(nodeThreads[i].first);
            }
        }

        for (int i = 0; i < (int)workers.size(); i++) {
            pool->PushOp(workerThreadIds[i], &workers[i]);
        }
        try {
            if (submitGpu) (*submitGpu)();
        } catch (...) {
            for (int id : workerThreadIds) pool->Wait(id);
            throw;
        }
        for (int i = 0; i < (int)workers.size(); i++) {
            pool->Wait(workerThreadIds[i]);
        }
    }
}
