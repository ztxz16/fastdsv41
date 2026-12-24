#pragma once
#include <fastllm_runtime/moe/config.h>

namespace fastllm {
using flrt::moe::MoeCacheConfig;

// Configure before loading; the scalar setter clears per-device overrides.
void SetMoeCudaCacheDeviceBytes(int device, uint64_t bytes);
uint64_t GetMoeCudaCacheDeviceBytes(int device);

// Only the automatic planner may grow a cache. Keep at least this many
// bytes free on the device, including any explicit GPU memory ceiling.
void SetMoeCudaCacheReserve(int device, uint64_t bytes);
bool GetMoeCudaCacheReserve(int device, uint64_t &bytes);

void SetMoeCacheConfig(const MoeCacheConfig &config);
MoeCacheConfig GetMoeCacheConfig();

} // namespace fastllm
