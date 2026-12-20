#include <initializer_list>
#include "moe_module.h"
#include "../engine/src/devices/cuda/moe/dsv41_grouped.h"

namespace {
bool run(const dsv41::GroupedArgs *p) {
    const auto &h = p->shape;
    if (!dsv41::packInput(p->input, p->packed, h.rows, h.hidden)) return false;
    // Replay each original branch separately, not as one larger expert batch.
    for (const int *slots : {p->resident, p->staged}) {
        if (!dsv41::launchGrouped(p->packed, p->activation, p->weights, slots, p->order,
                    p->scores, p->out, h.routes(), h.hidden, h.inter, h.topk,
                    h.stride, h.down, h.limit, p->silu)) return false;
    }
    return true;
}
}
extern "C" const dsv41::Module *dsv41_grouped_v1() {
    static const dsv41::Module module{dsv41::replayAbi, sizeof(dsv41::GroupedArgs), run};
    return &module;
}
