// expert_profile.hpp - the per-(layer, expert) pick counts the CPU-miss tier's resident set is chosen from.
//
// The format is the reference engine's profile (engine/src/poly/engine.cpp:527-535, 4156-4178): one line
// "layer expert count" per expert with a nonzero count, all other whitespace free.  A run of the all-GPU path with
// --dump-expert-use writes it, and a later --cpu-experts --expert-profile run reads it and keeps each layer's most
// picked experts in the device cache.  The class is host-only and deliberately free of the model, so its ranking is
// tested without a card or a GGUF.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace strata::vk {

class ExpertProfile {
public:
    ExpertProfile() = default;
    ExpertProfile(uint32_t layers, uint32_t experts);

    uint32_t layers() const { return layers_; }
    uint32_t experts() const { return experts_; }
    uint64_t use(uint32_t layer, uint32_t expert) const;
    void add(uint32_t layer, uint32_t expert, uint64_t count = 1);

    // Reads the lines of a profile.  A missing or unreadable file throws with the path; a malformed line is skipped
    // the way the reference skips it, so a truncated write does not poison the rest of the file.
    void read(const std::string& path);
    // Writes every nonzero count, in (layer, expert) order.  Throws when the file cannot be opened.
    void write(const std::string& path) const;

    // The layer's `count` most used experts, most used first; ties go to the lower id.  Experts with no count fill the
    // remaining places in id order, so a caller that asks for `count` receives exactly min(count, experts) distinct ids
    // and a cache can be filled to its slot count.  The result is deterministic for a given table.
    std::vector<int32_t> top(uint32_t layer, uint32_t count) const;

private:
    uint32_t layers_ = 0;
    uint32_t experts_ = 0;
    std::vector<uint64_t> use_;   // layers_ * experts_
};

}  // namespace strata::vk
