// sampler.hpp - the host sampler: temperature, top-k, top-p, min-p and a seed, one draw at a time.
//
// run.cpp carries this inline in its `sample` lambda; the Gemma 4 runner needs the same behaviour with a real unit
// test around it, so it lives here as a small class.  `temp <= 0` is the greedy argmax, which is what the golden
// cases compare against llama.cpp.  The random stream is a xorshift64, so the same seed and the same logits give the
// same sequence of ids.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::vk {

struct SamplerConfig {
    float temp = 0.0f;      // <= 0: greedy
    uint32_t top_k = 0;     // 0: every id is a candidate; above the vocabulary it clamps
    float top_p = 1.0f;     // 1: keep every candidate; 0: only the most likely
    float min_p = 0.0f;     // 0: no floor; 1: only candidates as likely as the most likely
    uint64_t seed = 0x9E3779B97F4A7C15ull;
};

// A candidate as `--dump-top` and the tests see it.
struct Candidate {
    int32_t id = -1;
    float logit = 0.0f;   // the model's logit, as given
    float prob = 0.0f;    // its share of the returned candidates' softmax
};

class Sampler {
public:
    explicit Sampler(const SamplerConfig& config);

    // One draw from `logits`: the argmax at temp <= 0, otherwise the temperature-scaled, cut and renormalised
    // distribution walked with the next random number.
    int32_t pick(const float* logits, size_t n);
    int32_t pick(const std::vector<float>& logits) { return pick(logits.data(), logits.size()); }

    // The `k` most likely ids of `logits`, highest first (a tie goes to the lower id), before any cut.
    std::vector<Candidate> top(const float* logits, size_t n, uint32_t k) const;
    std::vector<Candidate> top(const std::vector<float>& logits, uint32_t k) const {
        return top(logits.data(), logits.size(), k);
    }

    // A uniform draw in [0, 1), and the count of draws made so far.
    double next_random();
    uint64_t draws() const { return draws_; }
    const SamplerConfig& config() const { return config_; }

private:
    SamplerConfig config_;
    uint64_t rng_ = 0;
    uint64_t draws_ = 0;
};

}  // namespace strata::vk
