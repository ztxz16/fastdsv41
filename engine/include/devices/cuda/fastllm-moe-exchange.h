#pragma once

#include "fastllm.h"

namespace fastllm {
// One writer per final matrix. Join all loader workers before mounting.
struct Block32Load;
std::shared_ptr<Block32Load> BeginBlock32Load(int count, size_t budget, int hostLayers = 0, int chunk = 0);
int PendingTp3HostLayers();
void PlanTp3Block32Load(const std::vector<uint64_t> &bytes, const std::vector<bool> &native,
                        size_t prefillBytesPerToken);
bool StageBlock32Load(const Data &dest, const Data &first, const Data *up,
                      const uint8_t *scales, const uint8_t *upScales);
bool PendingBlock32Load();
void FinishBlock32Load(const std::vector<std::vector<Data *>> &tables,
                       const std::vector<std::vector<Data *>> &draft, size_t workspaceBytes);

// Optional load-time handoff. Stage only final, independently owned matrices
// from a serialized loader callback. Their Data objects must remain stable.
struct MoeExchangeLoad;
std::shared_ptr<MoeExchangeLoad> BeginMoeExchangeLoad(const std::vector<std::string> &placements,
                                                    int device, int experts, int topk);
bool StageMoeExchangeWeight(MoeExchangeLoad &load, int layer, int expert, bool down, Data &weight);
void CancelMoeExchangeLoad(MoeExchangeLoad &load);
// A single CUDA stream owns the cache, including its prefill passes. Opt-in
// is explicit: while mounted, no other backend may read the original payload.
// Failed preparation leaves every input tensor intact. ReleaseMoeCache restores
// the original weights. Discard is for model destruction only.
bool PrepareMoeExchange(const std::vector<std::vector<Data *>> &tables,
                        const std::vector<std::string> &placements, int device, int topk,
                        MoeExchangeLoad *load = nullptr);
bool IsMoeExchangeWeight(const Data *weight);
// Opt in only after all per-layer hybrid cache owners and graphs are warmed.
// The replaceable tail remains available for prefill workspace loans.
void MountBlock32Exchange(const std::vector<std::vector<Data *>> &tables,
                          size_t workspaceBytes, bool draft);
// An expert-parallel rank owns its cache and consumes only its local routes.
// When resuming after a grouped prefix, output already contains those rows.
bool RunCachedMoeRows(const Data &input, const Data &ids, const Data &scores, Data &output,
                      Data **weights, int count, int first = 0);
void DiscardMoeExchange(const std::vector<std::vector<Data *>> &tables);
// Eager decode and prefill use the same residency maps as captured decode.
bool RunMoeExchange(const Data &input, const Data &ids, const Data &scores, Data &output,
                    Data **weights, int count);
}
