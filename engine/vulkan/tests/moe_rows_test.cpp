// moe_rows_test.cpp - W1 Milestone 2's compact-row plan, on the CPU (no device): build_moe_rows (src/moe_rows.cpp).
//
//   strata_vulkan_moe_rows_test
//
// The plan is the reference's representation (engine/src/poly/engine.cpp:6416-6433,6613-6633) and the grouped MoE's
// index tables: rr = n * n_used rows sorted by expert, `bounds[expert]` where an expert's rows start, `tok[row]` the
// row's token, `place[row]` the row's original route slot in [0, rr), and the distinct experts the staging rounds draw
// from.  Every check is a property the model depends on, not a recorded trace:
//
//   * counts sum to rr and bounds are their prefix sums over every expert (bounds[n_expert] == rr);
//   * an expert's rows are one run, each of them from a pick of that expert, and the runs cover [0, rr) exactly;
//   * `place` is a permutation of [0, rr) and maps a row back to the pick it came from, which is what puts a down
//     output in its token's own top-k order again;
//   * `tok` is place / n_used, the token that made the pick;
//   * `experts` is the distinct set, ascending, each once (the rounds stage each of them once);
//   * duplicates (one expert picked by several slots and several tokens) and an all-distinct batch both hold;
//   * a bad expert id, a null readback and n_used == 0 are refused.
#include "moe_rows.hpp"

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {

using strata::vk::MoeRows;

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("  FAILED: %s\n", what);
        ++failures;
    }
}

// The properties every plan must have, whatever the picks were.  `picked` is the router readback the plan was built
// from, flattened as token 0's picks, then token 1's, and so on.
void check_plan(const MoeRows& rows, const std::vector<int32_t>& picked, uint32_t n, uint32_t n_used,
                uint32_t n_expert, const char* label) {
    std::printf("  %s: n %u, n_used %u, n_expert %u, rr %u, %zu experts\n", label, n, n_used, n_expert, rows.rr,
                rows.experts.size());
    check(rows.rr == n * n_used && rows.n == n && rows.n_used == n_used, "rr is n * n_used");
    check(picked.size() == rows.rr, "the readback has rr picks");
    check(rows.counts.size() == n_expert && rows.bounds.size() == n_expert + 1u && rows.tok.size() == rows.rr &&
              rows.place.size() == rows.rr,
          "the tables are sized n_expert and rr");

    // bounds / counts: prefix sums over every expert, ending at rr.
    int32_t sum = 0;
    bool bounds_ok = rows.bounds[0] == 0;
    for (uint32_t e = 0; e < n_expert; ++e) {
        bounds_ok = bounds_ok && rows.bounds[e] == sum && rows.counts[e] >= 0;
        sum += rows.counts[e];
        bounds_ok = bounds_ok && rows.bounds[e + 1u] == sum;
    }
    check(bounds_ok, "bounds is the prefix sum of counts");
    check(sum == static_cast<int32_t>(rows.rr), "the counts cover rr rows");

    // place is a permutation of [0, rr), each row's pick is that place's expert, and the runs are the experts' rows.
    std::vector<int> seen(rows.rr, 0);
    bool place_ok = true;
    bool tok_ok = true;
    bool run_ok = true;
    for (uint32_t row = 0; row < rows.rr; ++row) {
        const int32_t p = rows.place[row];
        if (p < 0 || static_cast<uint32_t>(p) >= rows.rr || seen[static_cast<size_t>(p)] != 0) {
            place_ok = false;
            continue;
        }
        seen[static_cast<size_t>(p)] = 1;
        tok_ok = tok_ok && rows.tok[row] == p / static_cast<int32_t>(n_used);
        const int32_t expert = picked[static_cast<size_t>(p)];
        bool in_run = false;
        for (uint32_t e = 0; e < n_expert; ++e) {
            if (expert == static_cast<int32_t>(e) && static_cast<int32_t>(row) >= rows.bounds[e] &&
                static_cast<int32_t>(row) < rows.bounds[e + 1u]) {
                in_run = true;
                break;
            }
        }
        run_ok = run_ok && in_run;
    }
    bool permutation = true;
    for (const int s : seen) permutation = permutation && s != 0;
    check(place_ok && permutation, "place is a permutation of [0, rr)");
    check(tok_ok, "tok is place / n_used");
    check(run_ok, "a row lies in the run of the expert its pick names");

    // The runs cover [0, rr) in expert order, and `experts` is the distinct set ascending.
    bool cover_ok = true;
    bool experts_ok = true;
    std::vector<uint32_t> distinct;
    for (uint32_t e = 0; e < n_expert; ++e) {
        if (rows.counts[e] == 0) continue;
        distinct.push_back(e);
        for (int32_t row = rows.bounds[e]; row < rows.bounds[e + 1u]; ++row) {
            cover_ok = cover_ok && picked[static_cast<size_t>(rows.place[static_cast<size_t>(row)])] ==
                                       static_cast<int32_t>(e);
        }
    }
    experts_ok = rows.experts == distinct;
    check(cover_ok, "each expert's run holds only that expert's picks");
    check(experts_ok, "experts is the distinct set, ascending");
}

void test_duplicates() {
    // Five tokens of eight picks over 16 experts, with one expert in every slot of a token and one expert picked by
    // several tokens: the duplicate case the grouped path has to collapse to one upload.
    const uint32_t n = 5, n_used = 8, n_expert = 16;
    std::vector<int32_t> picked;
    for (uint32_t t = 0; t < n; ++t) {
        for (uint32_t k = 0; k < n_used; ++k) {
            if (t == 0) {
                picked.push_back(3);                          // one expert in every slot
            } else if (k == 0) {
                picked.push_back(3);                          // and across tokens
            } else {
                picked.push_back(static_cast<int32_t>((t * 5 + k * 3) % n_expert));
            }
        }
    }
    const MoeRows rows = strata::vk::build_moe_rows(picked.data(), n, n_used, n_expert);
    check_plan(rows, picked, n, n_used, n_expert, "duplicates");
    // The generator also lands on expert 3 naturally, so this is a lower bound: the first token's eight picks and one
    // from each other token are certainly there.
    check(rows.counts[3] >= static_cast<int32_t>(n_used + (n - 1)), "expert 3 has the forced duplicate picks");
    check(rows.experts.size() < n * n_used, "duplicates collapse to fewer distinct experts");
    for (size_t i = 1; i < rows.experts.size(); ++i) check(rows.experts[i - 1] < rows.experts[i], "experts ascend");
}

void test_all_distinct() {
    // 32 tokens of eight picks, every pick a different expert (128 experts, 256 rows, two rows an expert): the
    // all-distinct case, which stages more experts than n_used and so needs several rounds.
    const uint32_t n = 32, n_used = 8, n_expert = 128;
    std::vector<int32_t> picked;
    for (uint32_t t = 0; t < n; ++t) {
        for (uint32_t k = 0; k < n_used; ++k) picked.push_back(static_cast<int32_t>((t * n_used + k) % n_expert));
    }
    const MoeRows rows = strata::vk::build_moe_rows(picked.data(), n, n_used, n_expert);
    check_plan(rows, picked, n, n_used, n_expert, "all distinct");
    check(rows.experts.size() == n_expert, "every expert is selected");
    bool two_each = true;
    for (uint32_t e = 0; e < n_expert; ++e) two_each = two_each && rows.counts[e] == 2;
    check(two_each, "256 rows over 128 experts is two rows an expert");
    check((rows.experts.size() + n_used - 1) / n_used == 16, "128 distinct experts take 16 rounds of 8");
}

void test_one_expert() {
    // Every pick the same expert: one distinct expert, rr rows, every token's slot order preserved by place.
    const uint32_t n = 3, n_used = 4, n_expert = 128;
    std::vector<int32_t> picked(n * n_used, 7);
    const MoeRows rows = strata::vk::build_moe_rows(picked.data(), n, n_used, n_expert);
    check_plan(rows, picked, n, n_used, n_expert, "one expert");
    check(rows.experts.size() == 1 && rows.experts[0] == 7, "one distinct expert");
    check(rows.counts[7] == static_cast<int32_t>(n * n_used), "all rows are its own");
}

void test_empty_and_refusals() {
    const uint32_t n_used = 8, n_expert = 16;
    std::vector<int32_t> picked(n_used, 0);
    const MoeRows empty = strata::vk::build_moe_rows(picked.data(), 0, n_used, n_expert);
    check(empty.rr == 0 && empty.tok.empty() && empty.place.empty() && empty.experts.empty(),
          "no tokens is an empty plan");

    bool refused_null = false;
    try {
        strata::vk::build_moe_rows(nullptr, 1, n_used, n_expert);
    } catch (const std::exception&) {
        refused_null = true;
    }
    check(refused_null, "a null readback is refused");

    bool refused_used = false;
    try {
        strata::vk::build_moe_rows(picked.data(), 1, 0, n_expert);
    } catch (const std::exception&) {
        refused_used = true;
    }
    check(refused_used, "n_used == 0 is refused");

    std::vector<int32_t> negative = picked;
    negative[3] = -1;
    bool refused_negative = false;
    try {
        strata::vk::build_moe_rows(negative.data(), 1, n_used, n_expert);
    } catch (const std::exception&) {
        refused_negative = true;
    }
    check(refused_negative, "a negative expert id is refused");

    std::vector<int32_t> outside = picked;
    outside[3] = static_cast<int32_t>(n_expert);
    bool refused_outside = false;
    try {
        strata::vk::build_moe_rows(outside.data(), 1, n_used, n_expert);
    } catch (const std::exception&) {
        refused_outside = true;
    }
    check(refused_outside, "an expert id at n_expert is refused");
}

}  // namespace

int main() {
    test_duplicates();
    test_all_distinct();
    test_one_expert();
    test_empty_and_refusals();
    if (failures != 0) {
        std::printf("%d MoE compact-row check(s) failed\n", failures);
        return 1;
    }
    std::printf("MoE compact-row checks passed\n");
    return 0;
}
