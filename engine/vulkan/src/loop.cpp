// loop.cpp - see loop.hpp.
#include "loop.hpp"

#include "gguf.hpp"

#include <stdexcept>

namespace strata::vk {

LoopPlan LoopPlan::make(uint32_t physical_layers, uint32_t loop_start, uint32_t loop_end, uint32_t passes,
                        const std::vector<bool>& window) {
    if (physical_layers == 0 || loop_start == 0 || loop_end <= loop_start || loop_end > physical_layers) {
        throw std::runtime_error("loop plan: bad physical layers or loop range");
    }
    if (passes < 2) {
        throw std::runtime_error("loop plan: a loop needs at least two passes");
    }
    if (window.size() != physical_layers) {
        throw std::runtime_error("loop plan: the window pattern does not cover every layer");
    }

    LoopPlan plan;
    plan.physical_layers_ = physical_layers;
    plan.loop_start_ = loop_start;
    plan.loop_end_ = loop_end;
    plan.passes_ = passes;
    plan.window_ = window;
    const auto add = [&plan](uint32_t layer, uint32_t pass) {
        Visit visit;
        visit.layer = layer;
        visit.pass = pass;
        visit.slot = static_cast<uint32_t>(plan.visits_.size());
        visit.window = plan.window_[layer];
        plan.visits_.push_back(visit);
        if (visit.window) {
            ++plan.window_visits_;
        }
    };
    for (uint32_t layer = 0; layer < loop_start; ++layer) {
        add(layer, 0);
    }
    for (uint32_t pass = 0; pass < passes; ++pass) {
        for (uint32_t layer = loop_start; layer < loop_end; ++layer) {
            add(layer, pass);
        }
    }
    for (uint32_t layer = loop_end; layer < physical_layers; ++layer) {
        add(layer, 0);
    }
    if (plan.visits_.size() != physical_layers + (passes - 1) * (loop_end - loop_start)) {
        throw std::runtime_error("loop plan: the visit count is not the loop's");
    }
    return plan;
}

LoopPlan LoopPlan::from_file(const gguf::File& file) {
    const std::string arch = file.architecture() + ".";
    const uint32_t layers = static_cast<uint32_t>(file.block_count());
    const uint32_t start = static_cast<uint32_t>(file.meta_u64(arch + "loop.start", 0));
    const uint32_t end = static_cast<uint32_t>(file.meta_u64(arch + "loop.end", 0));
    const uint32_t passes = static_cast<uint32_t>(file.meta_u64(arch + "loop.count", 0));
    if (layers == 0 || start == 0 || end == 0 || passes == 0) {
        throw std::runtime_error("this file has no Inkling loop metadata (loop.start/end/count)");
    }
    const auto& pattern = file.meta_array(arch + "attention.sliding_window_pattern");
    if (pattern.size() != layers) {
        throw std::runtime_error("this file has no attention.sliding_window_pattern for every layer");
    }
    std::vector<bool> window(layers);
    for (uint32_t i = 0; i < layers; ++i) {
        window[i] = pattern[i] != 0;
    }
    return make(layers, start, end, passes, window);
}

std::string describe(const LoopPlan& plan) {
    std::string out;
    for (uint32_t layer = 0; layer < plan.loop_start(); ++layer) {
        if (!out.empty()) {
            out += ' ';
        }
        out += std::to_string(layer);
    }
    if (!out.empty()) {
        out += ' ';
    }
    out += "[" + std::to_string(plan.loop_start()) + ".." + std::to_string(plan.loop_end() - 1) + "]x" +
           std::to_string(plan.passes());
    for (uint32_t layer = plan.loop_end(); layer < plan.physical_layers(); ++layer) {
        out += ' ';
        out += std::to_string(layer);
    }
    return out;
}

}  // namespace strata::vk
