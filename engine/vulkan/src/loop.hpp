// loop.hpp - the visit order of an Inkling 2 file's looped layers.
//
// The file has 24 layers of weights.  Layers [start, end) run `passes` times, so a forward pass visits 48 slots:
// the layers before the core once, the core's layers for each pass (the same weights, a different KV cache slot),
// then the layers after it once.  The engine's next_layer() does exactly this; this plan is what the Vulkan port's
// layer loop will walk, and what sizes its cache slots.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace strata::vk::gguf {
class File;
}

namespace strata::vk {

struct Visit {
    uint32_t layer = 0;    // the physical layer, 0..physical_layers-1
    uint32_t pass = 0;     // which run of the core this is, 0 for every layer outside it
    uint32_t slot = 0;     // the visit's index, 0..visits-1: its own KV cache slots
    bool window = false;   // true: reads the last sliding_window positions; false: the whole context
};

class LoopPlan {
public:
    static LoopPlan make(uint32_t physical_layers, uint32_t loop_start, uint32_t loop_end, uint32_t passes,
                         const std::vector<bool>& window);
    // Reads `block_count` (the physical layers), loop.start/end/count and attention.sliding_window_pattern.
    static LoopPlan from_file(const gguf::File& file);

    const std::vector<Visit>& visits() const { return visits_; }
    const std::vector<bool>& window_pattern() const { return window_; }
    uint32_t physical_layers() const { return physical_layers_; }
    uint32_t loop_start() const { return loop_start_; }
    uint32_t loop_end() const { return loop_end_; }
    uint32_t passes() const { return passes_; }
    uint32_t window_visits() const { return window_visits_; }
    uint32_t full_visits() const { return static_cast<uint32_t>(visits_.size()) - window_visits_; }

private:
    uint32_t physical_layers_ = 0;
    uint32_t loop_start_ = 0;
    uint32_t loop_end_ = 0;
    uint32_t passes_ = 0;
    uint32_t window_visits_ = 0;
    std::vector<bool> window_;
    std::vector<Visit> visits_;
};

// "0 1 2 3 4 5 [6..17]x3 18 19 20 21 22 23" for the plan above; a short line for logs and tests.
std::string describe(const LoopPlan& plan);

}  // namespace strata::vk
