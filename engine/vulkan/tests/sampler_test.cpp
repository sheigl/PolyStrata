// sampler_test.cpp - the host sampler's contract, on the CPU (no device): Sampler (src/sampler.cpp).
//
//   strata_vulkan_sampler_test
//
// The cases the story asks for: temp 0 is the argmax; top-k 1 is the argmax at any temperature; the same seed gives
// the same sequence and a different seed a different one; top-p and min-p at their edges (0 and 1) keep and drop the
// candidates they should; and a top-k above the vocabulary clamps instead of running past it.  Every expectation is a
// property of the sampler's definition, not of a recorded output, so a changed implementation has to keep the
// behaviour rather than the bytes.  The distributional cases use probabilities far enough apart that the assertion
// holds for any seed.
#include "sampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

using strata::vk::Candidate;
using strata::vk::Sampler;
using strata::vk::SamplerConfig;

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("  FAILED: %s\n", what);
        ++failures;
    }
}

SamplerConfig config(float temp, uint32_t top_k, float top_p, float min_p, uint64_t seed) {
    SamplerConfig c;
    c.temp = temp;
    c.top_k = top_k;
    c.top_p = top_p;
    c.min_p = min_p;
    c.seed = seed;
    return c;
}

// Three ids: 1 is the clear maximum, 0 and 2 trail it.
const std::vector<float> kPeaked = {-2.0f, 3.0f, -1.0f};

// Two ids with probabilities 0.1 (id 0) and 0.9 (id 1, logit ln 9): a cut at min_p or top_p 0.5 must remove id 0 for
// any seed, and without a cut it must appear in a thousand draws with probability 1 - 0.9^1000.
const std::vector<float> kNinety = {0.0f, static_cast<float>(std::log(9.0))};

void test_greedy() {
    Sampler sampler(config(0.0f, 0, 1.0f, 0.0f, 7));
    bool all_best = true;
    for (int i = 0; i < 32; ++i) all_best = all_best && sampler.pick(kPeaked) == 1;
    check(all_best, "temp 0 picks the argmax every time");
    check(sampler.draws() == 0, "temp 0 draws no random number");

    // A negative temperature is the same greedy path, not a divide by a negative number.
    Sampler cold(config(-1.0f, 40, 0.9f, 0.1f, 7));
    check(cold.pick(kPeaked) == 1, "a negative temp is greedy too");

    // Ties go to the lower id, and a NaN never wins over a finite value.
    const std::vector<float> tie = {1.0f, 1.0f, 1.0f};
    check(Sampler(config(0.0f, 0, 1.0f, 0.0f, 1)).pick(tie) == 0, "a tie is the lowest id");
    const std::vector<float> with_nan = {1.0f, NAN, 2.0f};
    check(Sampler(config(0.0f, 0, 1.0f, 0.0f, 1)).pick(with_nan) == 2, "a NaN logit never wins");
}

void test_top_k() {
    bool all_best = true;
    for (uint64_t seed = 0; seed < 16; ++seed) {
        Sampler sampler(config(2.0f, 1, 1.0f, 0.0f, seed));
        for (int i = 0; i < 8; ++i) all_best = all_best && sampler.pick(kPeaked) == 1;
    }
    check(all_best, "top-k 1 is the argmax at a positive temperature");

    // A top-k of 2 never reaches the third id (0 of {-2, 3, -1}) whichever order the logits are in.
    Sampler two(config(1.0f, 2, 1.0f, 0.0f, 3));
    bool never_last = true;
    for (int i = 0; i < 200; ++i) never_last = never_last && two.pick(kPeaked) != 0;
    check(never_last, "top-k 2 never picks past the two best");
}

void test_seed() {
    const float temp = 1.0f;
    const auto sequence = [&](uint64_t seed) {
        Sampler sampler(config(temp, 0, 1.0f, 0.0f, seed));
        std::vector<int32_t> out;
        for (int i = 0; i < 64; ++i) out.push_back(sampler.pick(kPeaked));
        return out;
    };
    const auto a = sequence(12345);
    const auto b = sequence(12345);
    const auto c = sequence(999);
    check(a == b, "the same seed gives the same sequence");
    check(a != c, "a different seed gives a different sequence");
    bool in_range = true;
    for (int32_t id : a) in_range = in_range && id >= 0 && id < 3;
    check(in_range, "every draw is a candidate id");

    Sampler zero(config(temp, 0, 1.0f, 0.0f, 0));
    int zero_lagging = 0;
    for (int i = 0; i < 1000; ++i) zero_lagging += zero.pick(kNinety) == 0 ? 1 : 0;
    check(zero_lagging > 0, "seed 0 reaches the 0.1 candidate rather than repeating one id");
    check(zero_lagging < 1000, "seed 0 still favours the likely id");

    // The default seed, with only the temperature raised (SamplerConfig{}'s temp is greedy).  Before the splitmix
    // mapping this state was 0, xorshift stayed at 0, every draw was 0 and the first candidate always won.
    SamplerConfig defaults;
    defaults.temp = temp;
    Sampler by_default(defaults);
    double previous = by_default.next_random();
    bool varies = false;
    bool nonzero = previous != 0.0;
    for (int i = 0; i < 64; ++i) {
        const double value = by_default.next_random();
        varies = varies || value != previous;
        nonzero = nonzero || value != 0.0;
        previous = value;
    }
    check(varies, "the default seed draws varying values");
    check(nonzero, "the default seed's draws are not all zero");
    Sampler default_pick(defaults);
    int default_lagging = 0;
    for (int i = 0; i < 1000; ++i) default_lagging += default_pick.pick(kNinety) == 0 ? 1 : 0;
    check(default_lagging > 0, "the default seed reaches the 0.1 candidate");
}

void test_top_p() {
    // top_p = 0 keeps only the most likely candidate.
    Sampler narrow(config(1.0f, 0, 0.0f, 0.0f, 5));
    bool all_best = true;
    for (int i = 0; i < 64; ++i) all_best = all_best && narrow.pick(kPeaked) == 1;
    check(all_best, "top-p 0 keeps the most likely candidate alone");

    // top_p = 1 keeps every candidate: both ids of a 0.9/0.1 pair come up.
    Sampler wide(config(1.0f, 0, 1.0f, 0.0f, 11));
    int lagging = 0;
    int likely = 0;
    for (int i = 0; i < 1000; ++i) {
        const int32_t id = wide.pick(kNinety);
        lagging += id == 0 ? 1 : 0;
        likely += id == 1 ? 1 : 0;
    }
    check(lagging > 0, "top-p 1 keeps the whole distribution (the lagging id appears)");
    check(likely > lagging, "top-p 1 still favours the likely id");

    // top_p just above the top candidate's share keeps that one alone; just below keeps both.
    // kNinety: probs are 0.9 and 0.1, so a cut at 0.95 cannot be reached by the first alone.
    Sampler mid(config(1.0f, 0, 0.95f, 0.0f, 11));
    int mid_lagging = 0;
    for (int i = 0; i < 1000; ++i) mid_lagging += mid.pick(kNinety) == 0 ? 1 : 0;
    check(mid_lagging > 0, "top-p 0.95 reaches past the 0.9 candidate");
    Sampler tight(config(1.0f, 0, 0.5f, 0.0f, 11));
    int tight_lagging = 0;
    for (int i = 0; i < 1000; ++i) tight_lagging += tight.pick(kNinety) == 0 ? 1 : 0;
    check(tight_lagging == 0, "top-p 0.5 cuts the 0.1 candidate");
}

void test_min_p() {
    // min_p 0.5 drops a candidate that is a tenth of the most likely one; min_p 0 keeps it.
    Sampler floor(config(1.0f, 0, 1.0f, 0.5f, 13));
    int floor_lagging = 0;
    for (int i = 0; i < 1000; ++i) floor_lagging += floor.pick(kNinety) == 0 ? 1 : 0;
    check(floor_lagging == 0, "min-p 0.5 cuts the 0.1 candidate");

    Sampler open(config(1.0f, 0, 1.0f, 0.0f, 13));
    int open_lagging = 0;
    for (int i = 0; i < 1000; ++i) open_lagging += open.pick(kNinety) == 0 ? 1 : 0;
    check(open_lagging > 0, "min-p 0 keeps it");

    // min_p 1 keeps only candidates at least as likely as the most likely one: a clear maximum stands alone, and an
    // exact tie keeps both.
    Sampler strongest(config(1.0f, 0, 1.0f, 1.0f, 17));
    bool all_best = true;
    for (int i = 0; i < 200; ++i) all_best = all_best && strongest.pick(kPeaked) == 1;
    check(all_best, "min-p 1 keeps only the most likely candidate");
}

void test_clamp() {
    // A top-k above the vocabulary clamps to it: five ids and top-k 1000 must stay within them.
    const std::vector<float> five = {0.0f, 0.5f, -0.5f, 1.0f, 0.25f};
    Sampler sampler(config(1.5f, 1000, 1.0f, 0.0f, 23));
    bool in_range = true;
    for (int i = 0; i < 500; ++i) {
        const int32_t id = sampler.pick(five);
        in_range = in_range && id >= 0 && id < 5;
    }
    check(in_range, "top-k above the vocabulary clamps");

    const auto top = sampler.top(five, 1000);
    check(top.size() == five.size(), "top() clamps its count to the vocabulary too");
    check(top[0].id == 3 && top[1].id == 1 && top[2].id == 4 && top[3].id == 0 && top[4].id == 2,
          "top() orders the ids by logit");
}

void test_top_order() {
    const std::vector<float> logits = {-1.0f, 2.0f, 2.0f, 0.0f};
    Sampler sampler(config(1.0f, 0, 1.0f, 0.0f, 1));
    const auto top = sampler.top(logits, 2);
    check(top.size() == 2, "top(2) returns two candidates");
    check(top[0].id == 1 && top[1].id == 2, "a tie in top() goes to the lower id");
    check(top[0].prob > top[1].prob || top[0].prob == top[1].prob, "top() reports a softmax share");
    check(std::fabs(top[0].prob + top[1].prob - 1.0f) < 1e-6f, "top() normalises over the candidates it returns");
}

}  // namespace

int main() {
    test_greedy();
    test_top_k();
    test_seed();
    test_top_p();
    test_min_p();
    test_clamp();
    test_top_order();
    std::printf("\n%s\n", failures == 0 ? "PASSED" : "FAILED");
    return failures == 0 ? 0 : 1;
}
