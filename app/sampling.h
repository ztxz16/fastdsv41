#pragma once
#include "json11.hpp"
#include <cmath>
#include <stdexcept>
#include <string>

namespace ds {
inline double param(const json11::Json& obj,const std::string& key,double fallback,double lo,double hi,bool integer=false) {
    const auto& field=obj[key];
    double v=field.is_null()?fallback:field.number_value();
    if ((!field.is_null() && !field.is_number()) || !std::isfinite(v) || v<lo || v>hi || (integer && v!=std::floor(v)))
        throw std::invalid_argument("invalid "+key);
    return v;
}

// HTTP, stdin, suites and warmup use the same request semantics.
inline double repetitionPenalty(const json11::Json& obj,double fallback) {
    for (const auto key : {"frequency_penalty","presence_penalty"}) {
        const auto& v=obj[key];
        if (!v.is_null() && (!v.is_number() || v.number_value()!=0))
            throw std::invalid_argument(std::string("unsupported additive ")+key);
    }
    return param(obj,"repetition_penalty",fallback,1e-6,10);
}
}
