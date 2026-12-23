#pragma once

// Only the in-memory row shards use panels. A worker reading a narrow
// strip of an expert streams adjacent 16-input tiles instead of skipping
// several pages per tile. Disk, cache, scales and GPU layouts are unchanged.
namespace exl3_layout {
#if defined(__CUDACC__)
__host__ __device__
#endif
inline constexpr int Panel(int outputsPerShard, int inputs) {
    return inputs >= 1024 && outputsPerShard % 64 == 0 ? 64 : outputsPerShard;
}
}
