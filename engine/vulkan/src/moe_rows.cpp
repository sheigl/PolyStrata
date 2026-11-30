// moe_rows.cpp - see moe_rows.hpp.  Host-only; the model's grouped prompt path calls this once a layer, and the
// host-only test checks it directly.
#include "moe_rows.hpp"

#include <stdexcept>
#include <string>

namespace strata::vk {

MoeRows build_moe_rows(const int32_t* picked, uint32_t n, uint32_t n_used, uint32_t n_expert) {
    if (picked == nullptr) throw std::runtime_error("moe rows: the router's picks are missing");
    if (n_used == 0) throw std::runtime_error("moe rows: a token routes to no experts");
    if (n_expert == 0) throw std::runtime_error("moe rows: the layer has no experts");
    MoeRows out;
    out.n = n;
    out.n_used = n_used;
    out.rr = n * n_used;
    out.counts.assign(n_expert, 0);
    for (uint32_t p = 0; p < out.rr; ++p) {
        const int32_t id = picked[p];
        if (id < 0 || static_cast<uint32_t>(id) >= n_expert) {
            throw std::runtime_error("moe rows: expert " + std::to_string(id) + " is outside [0, " +
                                     std::to_string(n_expert) + ")");
        }
        ++out.counts[static_cast<size_t>(id)];
    }
    // bounds: the prefix sums of the counts, in expert order, so an expert's rows are one run.
    out.bounds.assign(static_cast<size_t>(n_expert) + 1, 0);
    uint32_t at = 0;
    for (uint32_t e = 0; e < n_expert; ++e) {
        out.bounds[e] = static_cast<int32_t>(at);
        at += static_cast<uint32_t>(out.counts[e]);
    }
    out.bounds[n_expert] = static_cast<int32_t>(at);
    out.experts.clear();
    for (uint32_t e = 0; e < n_expert; ++e) {
        if (out.counts[e] != 0) out.experts.push_back(e);
    }
    // Each row takes its expert's next free compact slot; tok and place are where it came from.
    out.tok.assign(out.rr, 0);
    out.place.assign(out.rr, 0);
    std::vector<int32_t> next(out.bounds.begin(), out.bounds.begin() + n_expert);
    for (uint32_t p = 0; p < out.rr; ++p) {
        const uint32_t id = static_cast<uint32_t>(picked[p]);
        const uint32_t row = static_cast<uint32_t>(next[id]++);
        out.tok[row] = static_cast<int32_t>(p / n_used);
        out.place[row] = static_cast<int32_t>(p);
    }
    return out;
}

}  // namespace strata::vk
