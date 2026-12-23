#include "exl3_step.h"

extern "C" __attribute__((visibility("default"))) const lab::Step *exl3_step_v1() {
    static constexpr auto step = [] {
        lab::Step s=lab::abi;
        s.window=FastllmExl3DirectWindow;
        s.linear=FastllmExl3DirectLinear;
        s.cpu=fastllm::TryExl3Verify;
        s.plan=fastllm::PlanWithScratch;
        return s;
    }();
    return &step;
}
