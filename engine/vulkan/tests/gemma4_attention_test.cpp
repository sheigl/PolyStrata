// gemma4_attention_test.cpp - Gemma 4's RoPE/norm and attention kernels against CPU references, on the card.
//
//   strata_vulkan_gemma4_attention_test [--device N]
//
// qk_rope      the reference's head_norm_rope() (engine/src/poly/kernels.cu:1446-1496) as Gemma4::attn() calls it
//              (engine/src/poly/gemma4.cpp:677-737): the RMS over ALL of a head's dim values, Q and K multiplied by
//              their learned norm weight and turned by the NEOX pairs (j, j + n_rot/2) with
//              theta = pos * pow(pow(base, -2/n_rot), j), divided by factors[j] when the tensor exists, values at or
//              past n_rot normed only, V normed without a weight and without a turn, and K/V stored at row
//              `pos % ring` (a sliding-window layer) or `pos` (a full layer).  The cases are the model's two layer
//              shapes (dim 256 base 1e4 no factors; dim 512 base 1e6 with the real 64 x 1.0 / 192 x 1e30
//              rope_freqs), a NEOX-versus-interleaved case, both directions of the factor tensor, the full layer's
//              v_is_k path (V is a separate unweighted norm of the raw K projection, never the turned K), ring
//              writes at pos 0, ring-1, ring and several positions past the wrap, and non-zero cache bases.
// attn_gemma4  Gemma 4's attention over that cache: score = dot(q, k) with NO 1/sqrt(dim), a softmax over the
//              window's or the context's keys, no softcap, no sink, no output gate, GQA per = 2 and 8, over a full
//              cache, a partly filled one, an exactly full ring and a wrapped ring.
// chain        two and three successive tokens through both kernels, where a later token's attention reads the K/V
//              rows the earlier tokens wrote, including the wrap that overwrites row 0.
//
// The reference is double precision and follows the formulas above with the reference's own operation order; the
// shader is fp32 throughout, as this port keeps K/V and activations in fp32 on purpose (the CUDA reference uses
// fp16 for the cache and Q8_1 activations, so it is not the thing being matched byte for byte).
//
// Tolerance.  Every value is held to 1e-5 * max(1, |want|), as the other kernel tests do, and the worst relative
// error against that bound is printed for every case.
//
// Where the turn is checked, and why not at a large position.  A pair's angle is theta = pos * pow(theta_scale, j)
// and at the model's real bases it reaches ~950 rad by pos 1023.  An fp32 cos cannot resolve an argument that
// large: the range reduction loses the argument's low bits, so cos comes back with about one ulp of the argument
// as its absolute error.  Measured on this card against a double reference: with the angle exactly representable
// (rope_base 1.0, theta = pos at every pair) the turn still differed by 1.5e-5 worst relative at pos 1023 and
// 2.8e-4 at pos 3000, and at the model's real bases by 2.4e-4 and 7.6e-4 -- the fp32 trig, not the formula, and
// the CUDA reference has the same property because it calls powf/cosf.  So the turn, its pairing and its factors
// are checked at positions 0..9 (where one ulp of the angle is under 1e-6 and the formula is what is being
// measured), and the ring's addressing -- which is about the row a token lands in, not the angle -- is checked at
// pos 1023, 1024, 1025, 2048 and 3000 in the reference's n_rot = 0 mode: exact, strict, and independent of any
// large angle.
//
// Exit 0 passed, 1 failed, 77 no usable Vulkan compute device (the project's skip code).  Nothing is checked
// against the same shader twice: the reference decodes the formulas above itself.
#include "runtime.hpp"

#include "attn_gemma4.h"
#include "qk_rope.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {

using strata::vk::Buffer;
using strata::vk::Device;

constexpr float kEps = 1e-6f;          // Gemma 4's rms_eps
constexpr double kRel = 1e-5;          // the relative bound, denominator floored at 1
constexpr float kSentinel = 12345.0f;  // a value no test writes, past every output

float uni(std::mt19937& rng, float lo, float hi) {
    return std::uniform_real_distribution<float>(lo, hi)(rng);
}

bool sentinel_from(const std::vector<float>& v, size_t from, size_t to) {
    for (size_t i = from; i < to && i < v.size(); ++i) {
        if (v[i] != kSentinel) {
            return false;
        }
    }
    return true;
}

// ---- the push constants ---------------------------------------------------------------------------------------

struct PushRope {
    uint32_t n_head;
    uint32_t n_kv;
    uint32_t dim;
    uint32_t n_rot;
    uint32_t pos;
    uint32_t ring;
    uint32_t k_base;
    uint32_t v_base;
    uint32_t has_factors;
    uint32_t v_is_k;
    float eps;
    float rope_base;
};
static_assert(sizeof(PushRope) == 48, "the push constants match qk_rope.comp");

struct PushAttn {
    uint32_t n_kv;
    uint32_t dim;
    uint32_t pos;
    uint32_t window;
    uint32_t k_base;
    uint32_t v_base;
    uint32_t per;
};
static_assert(sizeof(PushAttn) == 28, "the push constants match attn_gemma4.comp: seven uint32 scalars");

// ---- the reference --------------------------------------------------------------------------------------------

struct RopeRef {
    std::vector<double> y;   // the head's dim values
};

// head_norm_rope() in double.  `w` is nullptr for V, `factors` nullptr when the layer has no factor tensor,
// `n_rot` 0 for V.  `interleaved` turns the pairs (2j, 2j+1) instead, for the case that must fail an interleaved
// implementation.
RopeRef reference_rope(const float* x, uint32_t dim, uint32_t n_rot, const float* w, const float* factors,
                       uint32_t pos, float base, bool interleaved = false) {
    RopeRef out;
    out.y.assign(dim, 0.0);
    double ss = 0.0;
    for (uint32_t i = 0; i < dim; ++i) {
        ss += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    }
    const double inv = 1.0 / std::sqrt(ss / static_cast<double>(dim) + static_cast<double>(kEps));
    std::vector<double> xr(dim);
    for (uint32_t i = 0; i < dim; ++i) {
        xr[i] = static_cast<double>(x[i]) * inv * (w != nullptr ? static_cast<double>(w[i]) : 1.0);
    }
    for (uint32_t i = n_rot; i < dim; ++i) {
        out.y[i] = xr[i];
    }
    if (n_rot >= 2) {
        const uint32_t pair = n_rot / 2;
        const double ts = std::pow(static_cast<double>(base), -2.0 / static_cast<double>(n_rot));
        for (uint32_t j = 0; j < pair; ++j) {
            const double turn = static_cast<double>(pos) * std::pow(ts, static_cast<double>(j));
            const double theta = factors != nullptr ? turn / static_cast<double>(factors[j]) : turn;
            const uint32_t a = interleaved ? 2 * j : j;
            const uint32_t b = interleaved ? 2 * j + 1 : j + pair;
            const double c = std::cos(theta);
            const double s = std::sin(theta);
            out.y[a] = xr[a] * c - xr[b] * s;
            out.y[b] = xr[a] * s + xr[b] * c;
        }
    }
    return out;
}

// A row per key position: kt[j] and vt[j] are the n_kv * dim values the cache holds for key j.
using Rows = std::vector<std::vector<double>>;

// Gemma4::attn()'s attention in double: the keys in [lo..pos], row j % window for a sliding-window layer, the score
// without a scale, the softmax over those keys, and the weighted values.
void reference_attention(const std::vector<double>& q, uint32_t n_head, uint32_t dim, uint32_t n_kv,
                         const Rows& kt, const Rows& vt, uint32_t window, uint32_t pos, std::vector<double>& out) {
    const uint32_t per = n_head / n_kv;
    const uint32_t lo = window > 0 && pos >= window ? pos - window + 1 : 0;
    const uint32_t nk = pos - lo + 1;
    out.assign(static_cast<size_t>(n_head) * dim, 0.0);
    std::vector<double> score(nk);
    for (uint32_t h = 0; h < n_head; ++h) {
        const uint32_t kv = h / per;
        double mx = -1.0e300;
        for (uint32_t i = 0; i < nk; ++i) {
            const uint32_t j = lo + i;
            double dot = 0.0;
            for (uint32_t c = 0; c < dim; ++c) {
                dot += q[static_cast<size_t>(h) * dim + c] * kt[j][static_cast<size_t>(kv) * dim + c];
            }
            score[i] = dot;
            mx = std::max(mx, dot);
        }
        double sum = 0.0;
        for (double& sc : score) {
            sc = std::exp(sc - mx);
            sum += sc;
        }
        for (uint32_t d = 0; d < dim; ++d) {
            double acc = 0.0;
            for (uint32_t i = 0; i < nk; ++i) {
                acc += score[i] / sum * vt[lo + i][static_cast<size_t>(kv) * dim + d];
            }
            out[static_cast<size_t>(h) * dim + d] = acc;
        }
    }
}

// ---- the comparison -------------------------------------------------------------------------------------------

struct Worst {
    double rel = 0.0;    // |diff| / max(1, |want|)
    double frac = 0.0;   // |diff| / the bound 1e-5 * max(1, |want|)
    size_t at = 0;
    double got = 0.0, want = 0.0;
    bool ok = true;

    void add(float g, double w, size_t index) {
        const double diff = std::fabs(static_cast<double>(g) - w);
        const double den = std::max(1.0, std::fabs(w));
        const double bound = kRel * den;
        const double rel = diff / den;
        if (rel > this->rel) {
            this->rel = rel;
            this->at = index;
            this->got = g;
            this->want = w;
        }
        this->frac = std::max(this->frac, diff / bound);
        if (diff > bound) {
            ok = false;
        }
    }
};

void compare_head(Worst& w, const std::vector<float>& got, size_t got_at, const RopeRef& want, uint32_t dim,
                  size_t index_base) {
    for (uint32_t i = 0; i < dim; ++i) {
        w.add(got[got_at + i], want.y[i], index_base + i);
    }
}

// ---- the model's two layer shapes and their factor tensor -----------------------------------------------------

struct Shape {
    uint32_t n_head;
    uint32_t n_kv;
    uint32_t dim;
    uint32_t n_rot;
    uint32_t ring;   // 0: a full layer, rows by position
    uint32_t rows;   // cache rows to allocate
    float base;
    bool factors;
};

const Shape kSwa{16, 8, 256, 256, 1024, 1024, 1.0e4f, false};
// The same width with n_rot 0, the reference's own "a norm, no turn" mode (flint and kolibri1 give their full
// layers n_rot 0, and Gemma4::attn() gives V exactly this call): Q and K are normed with their weights and stored,
// nothing turns.  The ring's addressing is checked at positions far past the wrap with it, so the row and the
// values are exact and no large fp32 angle is involved (see the tolerance note in the header).
const Shape kRing{16, 8, 256, 0, 1024, 1024, 1.0e4f, false};
// A width with more values than n_rot, which neither Gemma 4 layer uses (both turn the whole head) but §5's
// interface has: the first n_rot values are normed and turned, the rest normed only.
const Shape kHalf{16, 2, 512, 256, 0, 8, 1.0e4f, false};
const Shape kFull{16, 2, 512, 512, 0, 8, 1.0e6f, true};

// The file's rope_freqs.weight: 64 ones then 192 x 1e30, so only the first 64 pairs turn.  The "dummy" the
// shader gets when has_factors = 0 is a different pattern, so a shader that divided by it anyway would be caught.
std::vector<float> make_factors(uint32_t n_rot, bool real) {
    std::vector<float> f(std::max<uint32_t>(n_rot / 2, 2), real ? 1.0e30f : 7.0f);
    if (real) {
        for (uint32_t j = 0; j < std::min<uint32_t>(64, f.size()); ++j) {
            f[j] = 1.0f;
        }
    }
    return f;
}

// ---- qk_rope cases --------------------------------------------------------------------------------------------

bool rope_case(Device& device, const Shape& s, const std::string& name, uint32_t pos, bool v_is_k, uint32_t k_base,
               uint32_t v_base, uint32_t seed, bool neox_probe = false) {
    std::mt19937 rng(seed);
    const std::vector<float> q_in = [&] {
        std::vector<float> v(s.n_head * s.dim);
        for (float& x : v) x = uni(rng, -1.0f, 1.0f);
        return v;
    }();
    // One norm weight vector per tensor, dim long: head_norm_rope() gives every head the same `w` (a head's
    // values are weighted by their own position, not by the head's number).
    std::vector<float> kraw(s.n_kv * s.dim), vraw(s.n_kv * s.dim), qn(s.dim), kn(s.dim);
    for (float& x : kraw) x = uni(rng, -1.0f, 1.0f);
    for (float& x : vraw) x = uni(rng, -1.0f, 1.0f);
    for (float& x : qn) x = uni(rng, 0.5f, 1.5f);
    for (float& x : kn) x = uni(rng, 0.5f, 1.5f);
    const std::vector<float> fac = make_factors(s.n_rot, s.factors);

    const size_t kfloats = k_base + static_cast<size_t>(s.rows) * s.n_kv * s.dim + 8;
    const size_t vfloats = v_base + static_cast<size_t>(s.rows) * s.n_kv * s.dim + 8;
    std::vector<float> q(s.n_head * s.dim + 8, kSentinel);
    std::copy(q_in.begin(), q_in.end(), q.begin());
    std::vector<float> kc(kfloats, kSentinel), vc(vfloats, kSentinel);

    auto kernel = device.create_kernel(qk_rope_spv, sizeof(qk_rope_spv) / sizeof(uint32_t), 8, sizeof(PushRope));
    Buffer bq = device.create_buffer(sizeof(float) * q.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    Buffer bkraw = device.create_buffer(sizeof(float) * kraw.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    Buffer bvraw = device.create_buffer(sizeof(float) * vraw.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    Buffer bqn = device.create_buffer(sizeof(float) * qn.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    Buffer bkn = device.create_buffer(sizeof(float) * kn.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    Buffer bfac = device.create_buffer(sizeof(float) * fac.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    Buffer bkc = device.create_buffer(sizeof(float) * kc.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    Buffer bvc = device.create_buffer(sizeof(float) * vc.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    bq.upload(q.data(), sizeof(float) * q.size());
    bkraw.upload(kraw.data(), sizeof(float) * kraw.size());
    bvraw.upload(vraw.data(), sizeof(float) * vraw.size());
    bqn.upload(qn.data(), sizeof(float) * qn.size());
    bkn.upload(kn.data(), sizeof(float) * kn.size());
    bfac.upload(fac.data(), sizeof(float) * fac.size());
    bkc.upload(kc.data(), sizeof(float) * kc.size());
    bvc.upload(vc.data(), sizeof(float) * vc.size());

    const PushRope push{s.n_head, s.n_kv, s.dim, s.n_rot, pos, s.ring, k_base, v_base, s.factors ? 1u : 0u,
                        v_is_k ? 1u : 0u, kEps, s.base};
    device.dispatch(kernel, {&bq, &bkraw, v_is_k ? &bkraw : &bvraw, &bqn, &bkn, &bfac, &bkc, &bvc}, &push,
                    sizeof(push), s.n_head + 2 * s.n_kv);
    std::vector<float> got_q(q.size()), got_k(kc.size()), got_v(vc.size());
    bq.download(got_q.data(), sizeof(float) * got_q.size());
    bkc.download(got_k.data(), sizeof(float) * got_k.size());
    bvc.download(got_v.data(), sizeof(float) * got_v.size());

    const uint32_t row = s.ring > 0 ? pos % s.ring : pos;
    const size_t kat = k_base + static_cast<size_t>(row) * s.n_kv * s.dim;
    const size_t vat = v_base + static_cast<size_t>(row) * s.n_kv * s.dim;
    const uint32_t width = s.n_kv * s.dim;

    Worst wor;
    for (uint32_t h = 0; h < s.n_head; ++h) {
        const RopeRef want = reference_rope(&q_in[h * s.dim], s.dim, s.n_rot, qn.data(),
                                            s.factors ? fac.data() : nullptr, pos, s.base);
        compare_head(wor, got_q, h * s.dim, want, s.dim, h * s.dim);
    }
    const float* vsrc = v_is_k ? kraw.data() : vraw.data();
    double kv_distance = 0.0;
    for (uint32_t g = 0; g < s.n_kv; ++g) {
        const RopeRef wk = reference_rope(&kraw[g * s.dim], s.dim, s.n_rot, kn.data(),
                                          s.factors ? fac.data() : nullptr, pos, s.base);
        compare_head(wor, got_k, kat + g * s.dim, wk, s.dim, kat + g * s.dim);
        const RopeRef wv = reference_rope(&vsrc[g * s.dim], s.dim, 0, nullptr, nullptr, pos, s.base);
        compare_head(wor, got_v, vat + g * s.dim, wv, s.dim, vat + g * s.dim);
        for (uint32_t i = 0; i < s.dim; ++i) {
            kv_distance = std::max(kv_distance, std::fabs(wk.y[i] - wv.y[i]));
        }
    }

    bool guards = sentinel_from(got_q, q_in.size(), got_q.size()) &&
                  sentinel_from(got_k, 0, kat) && sentinel_from(got_k, kat + width, got_k.size()) &&
                  sentinel_from(got_v, 0, vat) && sentinel_from(got_v, vat + width, got_v.size());

    // A V taken from the turned K, or the factors ignored, must show up as a large distance.
    if (v_is_k && !(kv_distance > 1.0e-2)) {
        std::fprintf(stderr, "%s: the expected V and K references are only %.3g apart, so the case cannot tell "
                             "them apart\n",
                     name.c_str(), kv_distance);
        guards = false;
    }
    bool probe = true;
    double interleaved_gap = 0.0;
    if (neox_probe) {
        for (uint32_t h = 0; h < s.n_head; ++h) {
            const RopeRef wrong = reference_rope(&q_in[h * s.dim], s.dim, s.n_rot, qn.data(),
                                                 s.factors ? fac.data() : nullptr, pos, s.base, true);
            for (uint32_t i = 0; i < s.dim; ++i) {
                interleaved_gap = std::max(interleaved_gap, std::fabs(static_cast<double>(got_q[h * s.dim + i]) - wrong.y[i]));
            }
        }
        probe = interleaved_gap > 1.0e-2;
        if (!probe) {
            std::fprintf(stderr, "%s: an interleaved pairing is only %.3g from the measured Q, so the case cannot "
                                 "tell the pairings apart\n",
                         name.c_str(), interleaved_gap);
        }
    }

    const bool ok = wor.ok && guards && probe;
    std::printf("qk_rope %-34s worst rel %.3g  bound %.3f  row %-4u", name.c_str(), wor.rel, wor.frac, row);
    if (v_is_k) {
        std::printf("  (V vs the turned K: %.3g)", kv_distance);
    }
    if (neox_probe) {
        std::printf("  (an interleaved pairing: %.3g)", interleaved_gap);
    }
    std::printf("  %s\n", ok ? "ok" : "FAILED");
    if (!ok) {
        std::fprintf(stderr, "%s: at %zu  measured %.9g  reference %.9g (rel %.3g, bound %.3f)%s%s\n", name.c_str(),
                     wor.at, wor.got, wor.want, wor.rel, wor.frac, guards ? "" : ", a sentinel moved",
                     probe ? "" : ", the pairing probe failed");
    }
    return ok;
}

// The factor tensor on and off over the same inputs: the real 64 x 1.0 / 192 x 1e30 pattern must leave the
// trailing pairs standing still (they equal the norm alone) and ignoring it must turn them.
bool factors_case(Device& device, const Shape& s, uint32_t pos, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<float> q_in(s.n_head * s.dim), qn(s.dim);
    for (float& x : q_in) x = uni(rng, -1.0f, 1.0f);
    for (float& x : qn) x = uni(rng, 0.5f, 1.5f);
    const std::vector<float> fac = make_factors(s.n_rot, true);
    const uint32_t pair = s.n_rot / 2;

    // same Q head, run twice through the shader with has_factors = 0 and 1
    auto run = [&](uint32_t has_factors, std::vector<float>& out) {
        auto kernel = device.create_kernel(qk_rope_spv, sizeof(qk_rope_spv) / sizeof(uint32_t), 8, sizeof(PushRope));
        std::vector<float> q(s.n_head * s.dim + 8, kSentinel);
        std::copy(q_in.begin(), q_in.end(), q.begin());
        std::vector<float> kvraw(s.n_kv * s.dim, kSentinel);
        std::vector<float> cache(static_cast<size_t>(pos + 1) * s.n_kv * s.dim + 8, kSentinel);
        Buffer bq = device.create_buffer(sizeof(float) * q.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
        Buffer bkraw = device.create_buffer(sizeof(float) * kvraw.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
        Buffer bqn = device.create_buffer(sizeof(float) * qn.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
        Buffer bfac = device.create_buffer(sizeof(float) * fac.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
        Buffer bkc = device.create_buffer(sizeof(float) * cache.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
        Buffer bvc = device.create_buffer(sizeof(float) * cache.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
        bq.upload(q.data(), sizeof(float) * q.size());
        bkraw.upload(kvraw.data(), sizeof(float) * kvraw.size());
        bqn.upload(qn.data(), sizeof(float) * qn.size());
        bfac.upload(fac.data(), sizeof(float) * fac.size());
        bkc.upload(cache.data(), sizeof(float) * cache.size());
        bvc.upload(cache.data(), sizeof(float) * cache.size());
        const PushRope push{s.n_head, s.n_kv, s.dim, s.n_rot, pos, 0, 0, 0, has_factors, 0, kEps, s.base};
        device.dispatch(kernel, {&bq, &bkraw, &bkraw, &bqn, &bqn, &bfac, &bkc, &bvc}, &push, sizeof(push),
                        s.n_head + 2 * s.n_kv);
        out.assign(q.size(), 0.0f);
        bq.download(out.data(), sizeof(float) * out.size());
    };
    std::vector<float> on, off;
    run(1, on);
    run(0, off);

    Worst won, woff;
    double trailing_on = 0.0;     // the shader's trailing pairs against the norm alone, with the factors
    double trailing_gap = 0.0;    // the two references' trailing pairs, on against off
    double trailing_off_norm = 0.0;
    for (uint32_t h = 0; h < s.n_head; ++h) {
        const RopeRef want_on = reference_rope(&q_in[h * s.dim], s.dim, s.n_rot, qn.data(), fac.data(), pos, s.base);
        const RopeRef want_off = reference_rope(&q_in[h * s.dim], s.dim, s.n_rot, qn.data(), nullptr, pos, s.base);
        const RopeRef norm = reference_rope(&q_in[h * s.dim], s.dim, 0, qn.data(), nullptr, pos, s.base);
        compare_head(won, on, h * s.dim, want_on, s.dim, h * s.dim);
        compare_head(woff, off, h * s.dim, want_off, s.dim, h * s.dim);
        for (uint32_t j = 64; j < pair; ++j) {
            trailing_on = std::max(trailing_on, std::fabs(static_cast<double>(on[h * s.dim + j]) - norm.y[j]));
            trailing_on = std::max(trailing_on, std::fabs(static_cast<double>(on[h * s.dim + j + pair]) - norm.y[j + pair]));
            trailing_gap = std::max(trailing_gap, std::fabs(want_on.y[j] - want_off.y[j]));
            trailing_off_norm = std::max(trailing_off_norm, std::fabs(static_cast<double>(off[h * s.dim + j]) - norm.y[j]));
        }
        // the first 64 pairs must turn, or the case proves nothing
        double turned = 0.0;
        for (uint32_t j = 0; j < 64; ++j) {
            turned = std::max(turned, std::fabs(want_on.y[j] - norm.y[j]));
        }
        if (!(turned > 1.0e-2)) {
            std::fprintf(stderr, "factors: pairs below 64 barely turn (%.3g), the case proves nothing\n", turned);
            return false;
        }
    }
    // The factors make pairs 64.. stand still (they equal the norm alone) and ignoring them turns those pairs.
    const bool still = trailing_on < 1.0e-5;
    const bool matters = trailing_gap > 1.0e-2 && trailing_off_norm > 1.0e-2;
    const bool ok = won.ok && woff.ok && still && matters;
    std::printf("qk_rope %-34s Q  worst rel %.3g (factors) %.3g (none)  pairs>=64: |y-norm| %.3g, the two "
                "references %.3g apart  %s\n",
                "dim512 base1e6 factors 64x1 192x1e30", won.rel, woff.rel, trailing_on, trailing_gap,
                ok ? "ok" : "FAILED");
    if (!ok) {
        std::fprintf(stderr, "factors: still %d (%.3g), matters %d (%.3g / %.3g)\n", still ? 1 : 0, trailing_on,
                     matters ? 1 : 0, trailing_gap, trailing_off_norm);
    }
    return ok;
}

// ---- attn_gemma4 cases ----------------------------------------------------------------------------------------

bool attention_case(Device& device, const std::string& name, uint32_t n_head, uint32_t n_kv, uint32_t dim,
                    uint32_t window, uint32_t cap, uint32_t pos, uint32_t k_base, uint32_t v_base, uint32_t seed) {
    const uint32_t per = n_head / n_kv;
    std::mt19937 rng(seed);
    const float spread = 1.0f / std::sqrt(static_cast<float>(dim));   // scores of order 1, a broad softmax
    std::vector<float> q(n_head * dim);
    for (float& x : q) x = uni(rng, -spread, spread);
    const size_t kfloats = k_base + static_cast<size_t>(cap) * n_kv * dim + 8;
    const size_t vfloats = v_base + static_cast<size_t>(cap) * n_kv * dim + 8;
    std::vector<float> kc(kfloats, kSentinel), vc(vfloats, kSentinel);
    for (size_t i = 0; i < static_cast<size_t>(cap) * n_kv * dim; ++i) {
        kc[k_base + i] = uni(rng, -1.0f, 1.0f);
        vc[v_base + i] = uni(rng, -1.0f, 1.0f);
    }
    std::vector<float> out(n_head * dim + 8, kSentinel);

    auto kernel = device.create_kernel(attn_gemma4_spv, sizeof(attn_gemma4_spv) / sizeof(uint32_t), 4,
                                       sizeof(PushAttn), {cap});
    Buffer bq = device.create_buffer(sizeof(float) * (q.size() + 8), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    Buffer bkc = device.create_buffer(sizeof(float) * kc.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    Buffer bvc = device.create_buffer(sizeof(float) * vc.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    Buffer bo = device.create_buffer(sizeof(float) * out.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    std::vector<float> qbuf(q.size() + 8, kSentinel);
    std::copy(q.begin(), q.end(), qbuf.begin());
    bq.upload(qbuf.data(), sizeof(float) * qbuf.size());
    bkc.upload(kc.data(), sizeof(float) * kc.size());
    bvc.upload(vc.data(), sizeof(float) * vc.size());
    bo.upload(out.data(), sizeof(float) * out.size());

    const PushAttn push{n_kv, dim, pos, window, k_base, v_base, per};
    device.dispatch(kernel, {&bq, &bkc, &bvc, &bo}, &push, sizeof(push), n_head);
    std::vector<float> got(out.size());
    bo.download(got.data(), sizeof(float) * got.size());

    // the rows the reference keys read: row j % window for a sliding-window layer, row j for a full one
    const uint32_t lo = window > 0 && pos >= window ? pos - window + 1 : 0;
    Rows kt(pos + 1), vt(pos + 1);
    for (uint32_t j = lo; j <= pos; ++j) {
        const uint32_t row = window > 0 ? j % window : j;
        kt[j].assign(n_kv * dim, 0.0);
        vt[j].assign(n_kv * dim, 0.0);
        for (uint32_t i = 0; i < n_kv * dim; ++i) {
            kt[j][i] = kc[k_base + static_cast<size_t>(row) * n_kv * dim + i];
            vt[j][i] = vc[v_base + static_cast<size_t>(row) * n_kv * dim + i];
        }
    }
    std::vector<double> qd(q.begin(), q.end());
    std::vector<double> want;
    reference_attention(qd, n_head, dim, n_kv, kt, vt, window, pos, want);

    Worst wor;
    for (size_t i = 0; i < static_cast<size_t>(n_head) * dim; ++i) {
        wor.add(got[i], want[i], i);
    }
    std::vector<float> qback(qbuf.size());
    bq.download(qback.data(), sizeof(float) * qback.size());
    const bool guards = sentinel_from(got, static_cast<size_t>(n_head) * dim, got.size()) &&
                        std::memcmp(qback.data(), qbuf.data(), sizeof(float) * qbuf.size()) == 0;
    const bool ok = wor.ok && guards;
    std::printf("attn_gemma4 %-28s nk=%-4u worst rel %.3g  bound %.3f  %s\n", name.c_str(), pos - lo + 1, wor.rel,
                wor.frac, ok ? "ok" : "FAILED");
    if (!ok) {
        std::fprintf(stderr, "%s: at %zu  measured %.9g  reference %.9g (rel %.3g, bound %.3f)%s\n", name.c_str(),
                     wor.at, wor.got, wor.want, wor.rel, wor.frac, guards ? "" : ", a sentinel moved or q changed");
    }
    return ok;
}

// ---- successive tokens through both kernels -------------------------------------------------------------------

bool chain_case(Device& device, const Shape& in, const std::string& name, uint32_t window, uint32_t rows,
                const std::vector<uint32_t>& positions, const std::vector<uint32_t>& check_at, uint32_t seed,
                bool v_is_k) {
    Shape s = in;
    s.ring = window > 0 ? window : 0;   // a sliding-window layer's ring is its window
    const uint32_t width = s.n_kv * s.dim;
    std::mt19937 rng(seed);
    const std::vector<float> qn = [&] {
        std::vector<float> v(s.dim);
        for (float& x : v) x = uni(rng, 0.5f, 1.5f);
        return v;
    }();
    std::vector<float> kn(s.dim);
    for (float& x : kn) x = uni(rng, 0.5f, 1.5f);
    const std::vector<float> fac = make_factors(s.n_rot, s.factors);
    const float spread = 1.0f / std::sqrt(static_cast<float>(s.dim));

    std::vector<float> qbuf(s.n_head * s.dim + 8, kSentinel);
    std::vector<float> kc(static_cast<size_t>(rows) * width + 8, kSentinel);
    std::vector<float> vc(kc.size(), kSentinel);
    std::vector<float> out(s.n_head * s.dim + 8, kSentinel);

    Buffer bq = device.create_buffer(sizeof(float) * qbuf.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    Buffer bkn = device.create_buffer(sizeof(float) * kn.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    Buffer bqn = device.create_buffer(sizeof(float) * qn.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    Buffer bfac = device.create_buffer(sizeof(float) * fac.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    Buffer bkraw = device.create_buffer(sizeof(float) * width, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    Buffer bvraw = device.create_buffer(sizeof(float) * width, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    Buffer bkc = device.create_buffer(sizeof(float) * kc.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    Buffer bvc = device.create_buffer(sizeof(float) * vc.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    Buffer bo = device.create_buffer(sizeof(float) * out.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    bkn.upload(kn.data(), sizeof(float) * kn.size());
    bqn.upload(qn.data(), sizeof(float) * qn.size());
    bfac.upload(fac.data(), sizeof(float) * fac.size());
    bkc.upload(kc.data(), sizeof(float) * kc.size());
    bvc.upload(vc.data(), sizeof(float) * vc.size());
    bo.upload(out.data(), sizeof(float) * out.size());

    auto rope = device.create_kernel(qk_rope_spv, sizeof(qk_rope_spv) / sizeof(uint32_t), 8, sizeof(PushRope));
    auto attn = device.create_kernel(attn_gemma4_spv, sizeof(attn_gemma4_spv) / sizeof(uint32_t), 4,
                                     sizeof(PushAttn), {window > 0 ? window : rows});

    Rows kt(positions.back() + 1), vt(positions.back() + 1);
    Worst wor;
    bool saw = false;
    for (uint32_t p : positions) {
        std::mt19937 trng(seed * 1000u + p);
        std::vector<float> qraw(s.n_head * s.dim), kraw(width), vraw(width);
        for (float& x : qraw) x = uni(trng, -spread, spread);
        for (float& x : kraw) x = uni(trng, -spread, spread);
        for (float& x : vraw) x = uni(trng, -spread, spread);
        std::copy(qraw.begin(), qraw.end(), qbuf.begin());
        bq.upload(qbuf.data(), sizeof(float) * qbuf.size());
        bkraw.upload(kraw.data(), sizeof(float) * kraw.size());
        bvraw.upload(vraw.data(), sizeof(float) * vraw.size());

        const PushRope push{s.n_head, s.n_kv, s.dim, s.n_rot, p, s.ring, 0, 0, s.factors ? 1u : 0u,
                            v_is_k ? 1u : 0u, kEps, s.base};
        device.dispatch(rope, {&bq, &bkraw, v_is_k ? &bkraw : &bvraw, &bqn, &bkn, &bfac, &bkc, &bvc}, &push,
                        sizeof(push), s.n_head + 2 * s.n_kv);

        const float* vsrc = v_is_k ? kraw.data() : vraw.data();
        kt[p].assign(width, 0.0);
        vt[p].assign(width, 0.0);
        for (uint32_t g = 0; g < s.n_kv; ++g) {
            const RopeRef wk = reference_rope(&kraw[g * s.dim], s.dim, s.n_rot, kn.data(),
                                              s.factors ? fac.data() : nullptr, p, s.base);
            const RopeRef wv = reference_rope(&vsrc[g * s.dim], s.dim, 0, nullptr, nullptr, p, s.base);
            for (uint32_t i = 0; i < s.dim; ++i) {
                kt[p][g * s.dim + i] = wk.y[i];
                vt[p][g * s.dim + i] = wv.y[i];
            }
        }
        if (std::find(check_at.begin(), check_at.end(), p) == check_at.end()) {
            continue;
        }
        // the attention reads the q the rope kernel wrote, in the same buffer
        std::vector<double> qref(s.n_head * s.dim, 0.0);
        for (uint32_t h = 0; h < s.n_head; ++h) {
            const RopeRef wq = reference_rope(&qraw[h * s.dim], s.dim, s.n_rot, qn.data(),
                                              s.factors ? fac.data() : nullptr, p, s.base);
            std::copy(wq.y.begin(), wq.y.end(), qref.begin() + h * s.dim);
        }
        const PushAttn apush{s.n_kv, s.dim, p, window, 0, 0, s.n_head / s.n_kv};
        device.dispatch(attn, {&bq, &bkc, &bvc, &bo}, &apush, sizeof(apush), s.n_head);
        std::vector<float> got(out.size());
        bo.download(got.data(), sizeof(float) * got.size());
        std::vector<double> want;
        reference_attention(qref, s.n_head, s.dim, s.n_kv, kt, vt, window, p, want);
        for (size_t i = 0; i < static_cast<size_t>(s.n_head) * s.dim; ++i) {
            wor.add(got[i], want[i], i);
        }
        saw = saw || !sentinel_from(got, static_cast<size_t>(s.n_head) * s.dim, got.size());
    }
    const bool guards = !saw;
    const bool ok = wor.ok && guards;
    std::printf("chain %-36s tokens %u, checked %zu, nk<=%u  worst rel %.3g  %s\n", name.c_str(),
                positions.back() + 1, check_at.size(), window > 0 ? std::min(window, positions.back() + 1) : positions.back() + 1,
                wor.rel, ok ? "ok" : "FAILED");
    if (!ok) {
        std::fprintf(stderr, "%s: at %zu  measured %.9g  reference %.9g (rel %.3g)%s\n", name.c_str(), wor.at,
                     wor.got, wor.want, wor.rel, guards ? "" : ", a sentinel moved");
    }
    return ok;
}

void print_version(uint32_t version) {
    std::printf("%u.%u.%u", VK_VERSION_MAJOR(version), VK_VERSION_MINOR(version), VK_VERSION_PATCH(version));
}

}  // namespace

int main(int argc, char** argv) {
    int index = -1;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
            index = std::atoi(argv[++i]);
        } else {
            std::fprintf(stderr, "usage: %s [--device N]\n", argv[0]);
            return 2;
        }
    }

    std::unique_ptr<Device> device;
    try {
        device = Device::create(index);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "SKIPPED: no usable Vulkan compute device: %s\n", error.what());
        return 77;
    }
    std::printf("Vulkan device: %s, API ", device->name().c_str());
    print_version(device->api_version());
    std::printf(", driver 0x%08x, %llu MiB device-local\n", device->properties().driverVersion,
                static_cast<unsigned long long>(device->device_local_bytes() >> 20));

    bool ok = true;

    // The sliding-window layer's shape: dim 256, n_rot 256, base 1e4, a 1024-row ring, no factor tensor.
    ok = rope_case(*device, kSwa, "dim256 base1e4 pos=0", 0, false, 0, 0, 101) && ok;
    ok = rope_case(*device, kSwa, "dim256 base1e4 pos=1 NEOX", 1, false, 0, 0, 102, true) && ok;
    ok = rope_case(*device, kSwa, "dim256 base1e4 pos=7", 7, false, 0, 0, 103) && ok;
    ok = rope_case(*device, kSwa, "dim256 base1e4 pos=7 v_is_k", 7, true, 0, 0, 104) && ok;
    ok = rope_case(*device, kSwa, "dim256 base1e4 pos=7 bases", 7, false, 128, 96, 105) && ok;
    // The model's 1024-row ring, addressing only: row 1023, the wrap onto row 0, and past it.  The rotation is
    // checked at the small positions above; at these the angle is ~1000 rad and an fp32 cos cannot resolve it
    // better than its own ulp (2.4e-4 measured), on this card or in the CUDA reference.
    ok = rope_case(*device, kRing, "dim256 n_rot0 pos=1023 ring-1", 1023, false, 0, 0, 106) && ok;
    ok = rope_case(*device, kRing, "dim256 n_rot0 pos=1024 ring", 1024, false, 0, 0, 107) && ok;
    ok = rope_case(*device, kRing, "dim256 n_rot0 pos=1025 wrapped", 1025, false, 0, 0, 108) && ok;
    ok = rope_case(*device, kRing, "dim256 n_rot0 pos=2048 wrapped", 2048, false, 0, 0, 109) && ok;
    ok = rope_case(*device, kRing, "dim256 n_rot0 pos=3000 wrapped", 3000, false, 0, 0, 110) && ok;
    ok = rope_case(*device, kRing, "dim256 n_rot0 pos=1023 v_is_k bases", 1023, true, 64, 32, 111) && ok;

    // The full layer's shape: dim 512, n_rot 512, base 1e6, the file's rope_freqs, and no value projection.
    ok = rope_case(*device, kFull, "dim512 base1e6 pos=0 factors", 0, true, 0, 0, 201) && ok;
    ok = rope_case(*device, kFull, "dim512 base1e6 pos=1 factors NEOX", 1, true, 0, 0, 202, true) && ok;
    ok = rope_case(*device, kFull, "dim512 base1e6 pos=3 factors", 3, true, 0, 0, 203) && ok;
    ok = rope_case(*device, kFull, "dim512 base1e6 pos=3 v_is_k", 3, true, 16, 32, 204) && ok;
    ok = factors_case(*device, kFull, 3, 205) && ok;
    ok = rope_case(*device, kHalf, "dim512 n_rot256 pos=5 half turned", 5, false, 0, 0, 206) && ok;

    // The attention alone, over caches filled with values: a full cache, a partly filled one, an exactly full ring,
    // a wrapped ring, and the full layer's wider head (per = 8).
    ok = attention_case(*device, "dim256 per2 full cache", 16, 8, 256, 0, 128, 127, 64, 96, 301) && ok;
    ok = attention_case(*device, "dim256 per2 pos=0", 16, 8, 256, 0, 128, 0, 0, 0, 302) && ok;
    ok = attention_case(*device, "dim256 per2 pos=3", 16, 8, 256, 0, 128, 3, 0, 0, 303) && ok;
    ok = attention_case(*device, "dim256 per2 ring exactly full", 16, 8, 256, 64, 64, 63, 0, 0, 304) && ok;
    ok = attention_case(*device, "dim256 per2 ring wrapped", 16, 8, 256, 64, 64, 70, 8, 8, 305) && ok;
    ok = attention_case(*device, "dim512 per8 full cache", 16, 2, 512, 0, 32, 31, 0, 0, 306) && ok;
    ok = attention_case(*device, "dim512 per8 ring wrapped", 16, 2, 512, 32, 32, 40, 16, 48, 307) && ok;

    // Successive tokens: ten single-token steps fill an eight-row ring, and the attention at 7, 8 and 9 reads the
    // rows the earlier tokens wrote (at 8 the write has just wrapped onto row 0).  The window is small so the real
    // base's angle stays small (pos 9 turns the first pair by 8.4 rad) and the comparison stays exact.
    {
        std::vector<uint32_t> positions, check;
        for (uint32_t p = 0; p <= 9; ++p) positions.push_back(p);
        for (uint32_t p : {0u, 1u, 2u, 7u, 8u, 9u}) check.push_back(p);
        ok = chain_case(*device, kSwa, "dim256 base1e4 ring 8", 8, 8, positions, check, 401, false) && ok;
    }
    // A full layer, three tokens, V taken from the raw key projection.
    {
        const std::vector<uint32_t> positions{0, 1, 2};
        const std::vector<uint32_t> check{0, 1, 2};
        ok = chain_case(*device, kFull, "dim512 base1e6 factors v_is_k", 0, 4, positions, check, 402, true) && ok;
    }

    std::printf("\n%s\n", ok ? "PASSED" : "FAILED");
    return ok ? 0 : 1;
}
