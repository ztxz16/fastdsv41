#pragma once
#include "moe_fixture.h"
#include <cstddef>
namespace dsv41 {
// Only borrowed device pointers, valid for one synchronous replay job.
// No STL, model, allocator, stream, graph or CUDA object crosses this boundary.
struct GroupedArgs {
    Fixture shape;
    const void *input;
    void *packed, *activation;
    const uint8_t *weights;
    const int *resident, *staged, *order;
    const float *scores, *silu;
    float *out;
};
using Launch = bool (*)(const GroupedArgs *);
struct Module {
    uint32_t abi, bytes;
    Launch run;
};
constexpr uint32_t replayAbi = 1;
}
extern "C" const dsv41::Module *dsv41_grouped_v1();
