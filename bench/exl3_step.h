#pragma once
// Private to one build tree, compiler and checkout. Never load a foreign DSO.
#include "devices/verify_plan.h"
#include "devices/numas/exl3_verify.h"
#include "devices/cuda/linear/fastllm-exl3-direct.cuh"

namespace lab {
struct Step {
    unsigned version, bytes, dataBytes, windowBytes, jobBytes, schedulerBytes;
    decltype(&FastllmExl3DirectWindow) window;
    decltype(&FastllmExl3DirectLinear) linear;
    decltype(&fastllm::TryExl3Verify) cpu;
    decltype(&fastllm::PlanWithScratch) plan;
};
constexpr Step abi{1,sizeof(Step),sizeof(fastllm::Data),sizeof(strata::kernels::exl3::WinArgs),
                   sizeof(strata::kernels::exl3::MvJob),sizeof(fastllm::MoeDecodeOverlapScheduler)};
}
extern "C" const lab::Step *exl3_step_v1();
