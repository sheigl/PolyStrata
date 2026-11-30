// moe_rows.hpp - W1 Milestone 2's compact-row plan for one layer's prompt batch, built on the host.
//
// A prompt batch routes n tokens to n_used experts each, so it has rr = n * n_used token-expert rows.  The grouped MoE
// wants them sorted by expert: one gate/up GEMM and one down GEMM a distinct expert, its weight row read once for all
// of its rows, instead of one matvec a token a pick.  This is the reference's representation
// (engine/src/poly/engine.cpp:6416-6433 and 6613-6633):
//
//     rr = n * n_used                       # token-expert rows
//     bounds[expert]                        # where each expert's compact rows start, and bounds[n_expert] = rr
//     tok[compact_row]                      # the row's token
//     place[compact_row]                    # the row's original route slot in [0, rr), i.e. token * n_used + slot
//
// `place` is what puts each down output back in its token's own top-k order before the weighted sum, which the
// reference's moe_sum_kernel then takes in that order (engine/src/poly/kernels.cu:1431-1439).  `experts` is the
// distinct set, ascending, which is what the staging rounds draw from: a round uploads at most n_used of them, each
// once.
//
// Host-only (no Vulkan), so tests/moe_rows_test.cpp checks the representation without a card.
#pragma once

#include <cstdint>
#include <vector>

namespace strata::vk {

struct MoeRows {
    uint32_t n = 0;                  // tokens in the call
    uint32_t n_used = 0;             // experts a token routes to
    uint32_t rr = 0;                 // n * n_used compact rows
    std::vector<int32_t> counts;     // n_expert: the rows each expert has (0 for an expert the batch did not pick)
    std::vector<int32_t> bounds;     // n_expert + 1: expert e's rows are [bounds[e], bounds[e + 1])
    std::vector<int32_t> tok;        // rr: a compact row's token
    std::vector<int32_t> place;      // rr: a compact row's original route slot in [0, rr)
    std::vector<uint32_t> experts;   // the distinct experts, ascending, each once
};

// Builds the plan from a router readback flattened as token 0's n_used picks, then token 1's, and so on (the layout
// of the batch's ids buffer).  Throws std::runtime_error on a null pointer, n_used == 0, or an expert id outside
// [0, n_expert).
MoeRows build_moe_rows(const int32_t* picked, uint32_t n, uint32_t n_used, uint32_t n_expert);

}  // namespace strata::vk
