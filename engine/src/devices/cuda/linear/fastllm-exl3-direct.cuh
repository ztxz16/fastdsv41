#pragma once
#include "strata/kernels/exl3.hpp"

bool FastllmExl3DirectWindow(const strata::kernels::exl3::WinArgs &args, int routes, void *scratch);
bool FastllmExl3DirectLinear(const strata::kernels::exl3::MvJob *jobs,
    int count, int splits, int splitWidth, void *scratch);
