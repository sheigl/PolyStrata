// sampler.cpp - see sampler.hpp.
#include "sampler.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace strata::vk {
namespace {

// Highest logit first, and the lower id on a tie, so a draw never depends on the order of equal values.
bool higher(const Candidate& a, const Candidate& b) {
    if (a.logit != b.logit) return a.logit > b.logit;
    return a.id < b.id;
}

// SplitMix64's finaliser.  It maps every seed, 0 and the default included, to a well-mixed xorshift state: a
// constant XOR would leave the default seed's state at 0, and xorshift never leaves zero (every draw would be 0,
// which always takes the first retained candidate).  The map is a bijection, so distinct seeds still give distinct
// streams, and an explicit seed stays deterministic.
uint64_t mix_seed(uint64_t seed) {
    uint64_t z = seed + 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

}  // namespace

Sampler::Sampler(const SamplerConfig& config) : config_(config) {
    rng_ = mix_seed(config_.seed);
    if (rng_ == 0) rng_ = 0x9E3779B97F4A7C15ull;   // the one seed whose mixed value is 0; zero is xorshift's sink
}

double Sampler::next_random() {
    rng_ ^= rng_ << 13;
    rng_ ^= rng_ >> 7;
    rng_ ^= rng_ << 17;
    ++draws_;
    return static_cast<double>(rng_ >> 11) * (1.0 / 9007199254740992.0);
}

int32_t Sampler::pick(const float* logits, size_t n) {
    if (logits == nullptr || n == 0) throw std::runtime_error("Sampler::pick: no logits");
    if (!(config_.temp > 0.0f)) {   // greedy: the first index of the largest value
        int32_t best = 0;
        float best_value = logits[0];
        for (size_t i = 1; i < n; ++i) {
            if (logits[i] > best_value) {
                best_value = logits[i];
                best = static_cast<int32_t>(i);
            }
        }
        return best;
    }

    const float inv_temp = 1.0f / config_.temp;
    std::vector<std::pair<float, int32_t>> picks;
    picks.reserve(n);
    for (size_t i = 0; i < n; ++i) picks.emplace_back(logits[i] * inv_temp, static_cast<int32_t>(i));
    size_t keep = config_.top_k == 0 ? n : std::min<size_t>(config_.top_k, n);
    if (keep < 1) keep = 1;
    std::partial_sort(picks.begin(), picks.begin() + static_cast<long>(keep), picks.end(),
                      [](const auto& a, const auto& b) {
                          if (a.first != b.first) return a.first > b.first;
                          return a.second < b.second;
                      });
    picks.resize(keep);

    // The softmax over the candidates.  Doubles for the sums so a long top-k does not drift from the ratios.
    std::vector<double> probs(keep, 0.0);
    const double top = picks[0].first;
    double sum = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        probs[i] = std::exp(picks[i].first - top);
        sum += probs[i];
    }
    if (!(sum > 0.0)) return picks[0].second;   // every exponential underflowed: the most likely stands
    for (double& p : probs) p /= sum;

    // min-p keeps the candidates whose probability is at least min_p of the most likely one's, always at least one.
    size_t n_keep = keep;
    if (config_.min_p > 0.0f) {
        const double floor = static_cast<double>(config_.min_p) * probs[0];
        for (size_t i = 1; i < keep; ++i) {
            if (probs[i] < floor) {
                n_keep = i;
                break;
            }
        }
    }
    // top-p keeps the shortest prefix whose probability reaches top_p, and never drops the most likely one.
    if (config_.top_p < 1.0f) {
        double kept = 0.0;
        size_t cut = n_keep;
        for (size_t i = 0; i < n_keep; ++i) {
            kept += probs[i];
            if (kept >= static_cast<double>(config_.top_p)) {
                cut = i + 1;
                break;
            }
        }
        n_keep = cut;
    }
    if (n_keep == 0) n_keep = 1;

    double total = 0.0;
    for (size_t i = 0; i < n_keep; ++i) total += probs[i];
    const double r = next_random() * total;
    double acc = 0.0;
    for (size_t i = 0; i < n_keep; ++i) {
        acc += probs[i];
        if (r < acc) return picks[i].second;
    }
    return picks[n_keep - 1].second;
}

std::vector<Candidate> Sampler::top(const float* logits, size_t n, uint32_t k) const {
    if (logits == nullptr || n == 0 || k == 0) return {};
    const size_t want = std::min<size_t>(k, n);
    std::vector<Candidate> out(n);
    for (size_t i = 0; i < n; ++i) {
        out[i].id = static_cast<int32_t>(i);
        out[i].logit = logits[i];
    }
    std::partial_sort(out.begin(), out.begin() + static_cast<long>(want), out.end(), higher);
    out.resize(want);
    const double top = out[0].logit;
    double sum = 0.0;
    std::vector<double> probs(want, 0.0);
    for (size_t i = 0; i < want; ++i) {
        probs[i] = std::exp(static_cast<double>(out[i].logit) - top);
        sum += probs[i];
    }
    for (size_t i = 0; i < want; ++i) {
        out[i].prob = sum > 0.0 ? static_cast<float>(probs[i] / sum) : 0.0f;
    }
    return out;
}

}  // namespace strata::vk
