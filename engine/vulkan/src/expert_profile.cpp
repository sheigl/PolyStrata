// expert_profile.cpp - see expert_profile.hpp.
#include "expert_profile.hpp"

#include <algorithm>
#include <cstdio>
#include <numeric>
#include <stdexcept>

namespace strata::vk {

ExpertProfile::ExpertProfile(uint32_t layers, uint32_t experts)
    : layers_(layers), experts_(experts), use_(static_cast<size_t>(layers) * experts, 0) {}

uint64_t ExpertProfile::use(uint32_t layer, uint32_t expert) const {
    if (layer >= layers_ || expert >= experts_) return 0;
    return use_[static_cast<size_t>(layer) * experts_ + expert];
}

void ExpertProfile::add(uint32_t layer, uint32_t expert, uint64_t count) {
    if (layer >= layers_ || expert >= experts_) return;
    use_[static_cast<size_t>(layer) * experts_ + expert] += count;
}

void ExpertProfile::read(const std::string& path) {
    std::FILE* file = std::fopen(path.c_str(), "r");
    if (file == nullptr) throw std::runtime_error("expert profile: cannot read " + path);
    std::fill(use_.begin(), use_.end(), 0);
    uint32_t layer = 0, expert = 0;
    unsigned long long count = 0;
    while (std::fscanf(file, "%u %u %llu", &layer, &expert, &count) == 3) {
        // The reference's rule: an id outside the model, or a zero count, is not an error and contributes nothing.
        if (layer < layers_ && expert < experts_ && count > 0) {
            use_[static_cast<size_t>(layer) * experts_ + expert] = count;
        }
    }
    std::fclose(file);
}

void ExpertProfile::write(const std::string& path) const {
    std::FILE* file = std::fopen(path.c_str(), "w");
    if (file == nullptr) throw std::runtime_error("expert profile: cannot write " + path);
    for (uint32_t layer = 0; layer < layers_; ++layer) {
        for (uint32_t expert = 0; expert < experts_; ++expert) {
            const uint64_t count = use_[static_cast<size_t>(layer) * experts_ + expert];
            if (count != 0) std::fprintf(file, "%u %u %llu\n", layer, expert, static_cast<unsigned long long>(count));
        }
    }
    const bool written = std::fclose(file) == 0;
    if (!written) throw std::runtime_error("expert profile: cannot finish writing " + path);
}

std::vector<int32_t> ExpertProfile::top(uint32_t layer, uint32_t count) const {
    if (layer >= layers_) return {};
    std::vector<int32_t> ids(experts_);
    std::iota(ids.begin(), ids.end(), 0);
    std::stable_sort(ids.begin(), ids.end(), [&](int32_t a, int32_t b) {
        const uint64_t ua = use_[static_cast<size_t>(layer) * experts_ + static_cast<uint32_t>(a)];
        const uint64_t ub = use_[static_cast<size_t>(layer) * experts_ + static_cast<uint32_t>(b)];
        if (ua != ub) return ua > ub;
        return a < b;
    });
    if (ids.size() > count) ids.resize(count);
    return ids;
}

}  // namespace strata::vk
