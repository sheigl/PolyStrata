// gemma4_kernels_test.cpp - Gemma 4's elementwise, router and embedding kernels against CPU references, on the card.
//
//   strata_vulkan_gemma4_kernels_test [--device N]
//
// geglu_mul          the tanh approximation of GELU times the up projection, against a double-precision evaluation
//                    over zeros, small and large magnitudes, both tanh saturation points and denormals.
// router_softmax_topk a direct transcription of Gemma4::route() (engine/src/poly/gemma4.cpp:938-961): random logits
//                    at several scales, forced exact ties (the lowest index must win), a non-unit expert scale, the
//                    min_sum floor with one case pinned to the literal clamp value, and the degenerate inputs the
//                    reference's own arithmetic defines: all logits -inf (NaN probabilities, id 0 every round), equal
//                    logits with min_sum = FLT_MAX at unit and 1e38 expert scale (no min_sum * all product can
//                    reproduce those), equal and mixed +/-FLT_MAX logits, and n_expert = n_used = 1.  Ids are
//                    compared exactly; weights are NaN-aware (NaN on both sides matches, on one side fails) and
//                    otherwise to 1e-5 relative.  Where the reference's own w/denom before the expert scale is
//                    subnormal, the card may flush it to zero (as geglu_mul's subnormal products are), and that is
//                    reported and accepted; the measured and reference values are both printed.
// embed_q6k          the Q6_K row decode against a CPU decoder of the file format, on synthetic blocks and, when
//                    STRATA_VK_MODEL is set, on the file's own token_embd.weight rows 0, 1, 2, 1000 and 262143
//                    with the model's sqrt(2816) embedding scale.
//
// Exit 0 passed, 1 failed, 77 no usable Vulkan compute device (the project's skip code).  The references decode the
// format themselves, as tests/kernels_test.cpp does, so nothing is checked against the same shader twice.
#include "gguf.hpp"
#include "runtime.hpp"

#include "embed_q6k.h"
#include "geglu_mul.h"
#include "router_softmax_topk.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {

using strata::vk::Buffer;
using strata::vk::Device;

// ---- halves and the GGUF Q6_K block layout ----------------------------------------------------------------

uint16_t f2h(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t raw_exp = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x7FFFFFu;
    if (raw_exp == 0xFFu) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant != 0 ? 0x200u : 0u));
    }
    const int exp = static_cast<int>(raw_exp) - 127;
    if (exp > 15) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (exp < -14) {
        const int shift = -14 - exp;
        if (shift > 10) {
            return static_cast<uint16_t>(sign);
        }
        return static_cast<uint16_t>(sign | ((mant | 0x800000u) >> (shift + 13)));
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp + 15) << 10) | (mant >> 13));
}

float h2f(uint16_t half) {
    const uint32_t sign = (static_cast<uint32_t>(half) & 0x8000u) << 16;
    uint32_t exp = (half >> 10) & 0x1Fu;
    uint32_t mant = half & 0x3FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 127 - 15 + 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x3FFu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

// One Q6_K row decoded as ggml's dequantize_row_q6_K does it: two 128-value halves, each value's low nibble and two
// high bits from ql/qh, a signed byte scale for every 16 values and a half scale for the super-block.
void q6_k_decode_row(const uint8_t* row, uint32_t k, std::vector<double>& out) {
    out.assign(k, 0.0);
    for (uint32_t b = 0; b < k / 256; ++b) {
        const uint8_t* block = row + static_cast<size_t>(b) * 210;
        const uint8_t* ql = block;
        const uint8_t* qh = block + 128;
        const int8_t* sc = reinterpret_cast<const int8_t*>(block + 192);
        const double d = h2f(static_cast<uint16_t>(block[208] | (block[209] << 8)));
        for (int hf = 0; hf < 2; ++hf) {
            const uint32_t base = b * 256 + static_cast<uint32_t>(hf) * 128;
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int q1 = static_cast<int>((ql[l] & 0xFu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                const int q2 = static_cast<int>((ql[l + 32] & 0xFu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                const int q3 = static_cast<int>((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
                const int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
                out[base + l] = d * sc[is + 0] * q1;
                out[base + 32 + l] = d * sc[is + 2] * q2;
                out[base + 64 + l] = d * sc[is + 4] * q3;
                out[base + 96 + l] = d * sc[is + 6] * q4;
            }
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

void make_q6_row(uint8_t* row, uint32_t blocks, std::mt19937& rng) {
    std::uniform_real_distribution<float> mantissa(1.0f, 2.0f);
    for (uint32_t b = 0; b < blocks; ++b) {
        const size_t at = static_cast<size_t>(b) * 210;
        for (int i = 0; i < 128; ++i) {
            row[at + i] = static_cast<uint8_t>(rng() & 0xFFu);   // ql
        }
        for (int i = 0; i < 64; ++i) {
            row[at + 128 + i] = static_cast<uint8_t>(rng() & 0xFFu);   // qh
        }
        for (int i = 0; i < 16; ++i) {
            row[at + 192 + i] = static_cast<uint8_t>(static_cast<int8_t>(-20 + static_cast<int>(rng() % 41)));
        }
        const uint16_t d = f2h(std::ldexp(mantissa(rng), -12));
        std::memcpy(row + at + 208, &d, 2);   // d
    }
}

// ---- geglu -------------------------------------------------------------------------------------------------

struct PushN {
    uint32_t n;
};

bool test_geglu(Device& device) {
    // A sweep with both signs at every interesting magnitude: exact zero, denormals, the smallest normals, the
    // neighbourhood of the tanh saturation point (the argument crosses 5 around g = +-5.2), and far past it.
    const float denorm = std::numeric_limits<float>::denorm_min();
    const float tiny = std::numeric_limits<float>::min();
    std::vector<float> gates = {
        0.0f, -0.0f, denorm, -denorm, 1.0e-40f, -1.0e-40f, tiny, -tiny, 1.0e-30f, -1.0e-30f,
        1.0e-8f, -1.0e-8f, 1.0e-3f, -1.0e-3f, 0.5f, -0.5f, 1.0f, -1.0f, 1.5f, -1.5f, 2.0f, -2.0f,
        3.0f, -3.0f, 4.0f, -4.0f, 5.0f, -5.0f, 5.2f, -5.2f, 5.3f, -5.3f, 5.5f, -5.5f, 6.0f, -6.0f,
        8.0f, -8.0f, 9.0f, -9.0f, 10.0f, -10.0f, 20.0f, -20.0f, 100.0f, -100.0f, 1000.0f, -1000.0f,
        1.0e4f, -1.0e4f};
    std::mt19937 rng(5101);
    std::uniform_real_distribution<float> wide(-40.0f, 40.0f);
    std::uniform_real_distribution<float> narrow(-1.0f, 1.0f);
    for (int i = 0; i < 3000; ++i) {
        gates.push_back(wide(rng));
    }
    for (int i = 0; i < 500; ++i) {
        gates.push_back(narrow(rng));
    }

    // The up projection, and a tail of sentinels past n to prove the dispatch's bounds check leaves it alone.
    const uint32_t n = static_cast<uint32_t>(gates.size());
    const uint32_t tail = 32;
    std::vector<float> ups(n);
    std::uniform_real_distribution<float> up_dist(-2.0f, 2.0f);
    for (uint32_t i = 0; i < n; ++i) {
        ups[i] = up_dist(rng);
        if (ups[i] == 0.0f) {
            ups[i] = 1.0f;
        }
    }
    const float sentinel = 12345.0f;
    std::vector<float> out_init(n + tail, sentinel);

    auto kernel = device.create_kernel(geglu_mul_spv, sizeof(geglu_mul_spv) / sizeof(uint32_t), 3, sizeof(PushN));
    Buffer bg = device.create_buffer(sizeof(float) * n, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    Buffer bu = device.create_buffer(sizeof(float) * n, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    Buffer bo = device.create_buffer(sizeof(float) * (n + tail), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    bg.upload(gates.data(), sizeof(float) * n);
    bu.upload(ups.data(), sizeof(float) * n);
    bo.upload(out_init.data(), sizeof(float) * out_init.size());
    const PushN push{n};
    device.dispatch(kernel, {&bg, &bu, &bo}, &push, sizeof(push), (n + 255) / 256);
    std::vector<float> out(out_init.size());
    bo.download(out.data(), sizeof(float) * out.size());

    const double c = 0.7978845608028654;
    const double flt_min = std::numeric_limits<float>::min();
    bool ok = true;
    double worst_rel = 0.0;
    double worst_ratio = 0.0;
    double worst_abs = 0.0;
    double worst_denorm = 0.0;
    uint32_t denorm_count = 0;
    double peak = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        const double g = gates[i];
        const double want = 0.5 * g * (1.0 + std::tanh(c * (g + 0.044715 * g * g * g))) * static_cast<double>(ups[i]);
        peak = std::max(peak, std::fabs(want));
    }
    for (uint32_t i = 0; i < n; ++i) {
        const double g = gates[i];
        const double want = 0.5 * g * (1.0 + std::tanh(c * (g + 0.044715 * g * g * g))) * static_cast<double>(ups[i]);
        const double diff = std::fabs(static_cast<double>(out[i]) - want);
        worst_abs = std::max(worst_abs, diff);
        // In fp32 the 1 + tanh factor cancels catastrophically as the tanh saturates (tanh(|z|) rounds to 1 from
        // about |z| = 9, so the tail becomes 0 instead of a few ulps of itself).  The error bound any fp32 GELU can
        // keep is therefore one ulp of the value before that cancellation, 0.5*g*up, plus a relative term.  The
        // bare relative error is still reported, but only where the factor is not itself at the ulp scale.
        const double magnitude = 0.5 * std::fabs(g * static_cast<double>(ups[i]));
        // Products at the denormal scale are the card's to flush: AMD's fp32 units flush denormals to zero and
        // Vulkan does not let this shader ask for preservation, so there the result may be 0 or the rounded
        // subnormal.  Such elements are checked at the smallest normal instead of relatively.
        if (std::fabs(want) < flt_min) {
            ++denorm_count;
            worst_denorm = std::max(worst_denorm, diff);
            if (diff > flt_min) {
                std::fprintf(stderr, "geglu_mul: i=%u g=%.9g up=%.9g got=%.9g want=%.9g at the denormal scale\n", i,
                             gates[i], ups[i], out[i], want);
                ok = false;
            }
            continue;
        }
        const double tol = 1.0e-5 * std::fabs(want) + 1.0e-6 * magnitude;
        worst_ratio = std::max(worst_ratio, diff / std::max(tol, 1.0e-45));
        // The bare relative error is reported where 1 + tanh has lost no more than a decade of the value (from
        // |z| ~ 1.5); closer to saturation the factor's own ulp dominates and only the bound above is meaningful.
        if (std::fabs(want) >= 0.1 * magnitude) {
            worst_rel = std::max(worst_rel, diff / std::fabs(want));
        }
        if (diff > tol) {
            std::fprintf(stderr, "geglu_mul: i=%u g=%.9g up=%.9g got=%.9g want=%.9g (|diff| %.3g > %.3g)\n", i, gates[i],
                         ups[i], out[i], want, diff, tol);
            ok = false;
        }
    }
    ok = ok && worst_rel < 1.0e-5;
    for (uint32_t i = n; i < n + tail; ++i) {
        if (out[i] != sentinel) {
            std::fprintf(stderr, "geglu_mul: wrote past n at %u (%.9g)\n", i, out[i]);
            ok = false;
        }
    }
    std::printf("geglu_mul           n=%u   worst rel %.3g where 1+tanh keeps a tenth, worst |diff| %.3g "
                "(%.2f of tolerance) of peak %.3g, %u denormal-scale results (largest |diff| %.3g)   %s\n",
                n, worst_rel, worst_abs, worst_ratio, peak, denorm_count, worst_denorm, ok ? "ok" : "FAILED");
    return ok;
}

// ---- router ------------------------------------------------------------------------------------------------

struct PushRoute {
    uint32_t n_expert;
    uint32_t n_used;
    float scale;
    float min_sum;
};
static_assert(sizeof(PushRoute) == 16, "the push constants match router_softmax_topk.comp");

struct RouteOut {
    std::vector<int32_t> ids;
    std::vector<float> w;
    std::vector<float> pre;   // the reference's w[k] / denom before the expert scale (empty for the shader's)
};

// Gemma4::route(), engine/src/poly/gemma4.cpp:938-961, transcribed value for value: every picked probability is
// divided by the softmax's total *before* the picked weights are summed and the min_sum floor is applied.  Every
// router case, the clamped one included, is compared against this form; no case switches its reference.
RouteOut reference_route(const std::vector<float>& logits, const std::vector<float>& escale, float scale,
                         float min_sum, uint32_t n_used) {
    const size_t n_expert = logits.size();
    std::vector<float> probs(n_expert);
    float mx = logits[0] * scale;
    for (size_t e = 1; e < n_expert; ++e) {
        mx = std::max(mx, logits[e] * scale);
    }
    double all = 0.0;
    for (size_t e = 0; e < n_expert; ++e) {
        probs[e] = std::exp(logits[e] * scale - mx);
        all += probs[e];
    }
    const float inv = static_cast<float>(1.0 / all);
    RouteOut out;
    out.ids.assign(n_used, 0);
    out.w.assign(n_used, 0.0f);
    float sum = 0.0f;
    for (uint32_t k = 0; k < n_used; ++k) {
        uint32_t best = 0;
        for (size_t e = 1; e < n_expert; ++e) {
            if (probs[e] > probs[best]) {
                best = static_cast<uint32_t>(e);
            }
        }
        out.ids[k] = static_cast<int32_t>(best);
        out.w[k] = probs[best] * inv;
        sum += out.w[k];
        probs[best] = -1.0f;
    }
    const float denom = std::max(sum, min_sum);
    out.pre.assign(n_used, 0.0f);
    for (uint32_t k = 0; k < n_used; ++k) {
        out.pre[k] = out.w[k] / denom;
        out.w[k] = out.w[k] / denom * escale[static_cast<size_t>(out.ids[k])];
    }
    return out;
}

RouteOut run_route(Device& device, const strata::vk::Kernel& kernel, const std::vector<float>& logits,
                   const std::vector<float>& escale, float scale, float min_sum, uint32_t n_used) {
    const uint32_t n_expert = static_cast<uint32_t>(logits.size());
    Buffer bl = device.create_buffer(sizeof(float) * n_expert, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    Buffer be = device.create_buffer(sizeof(float) * n_expert, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    Buffer bi = device.create_buffer(sizeof(int32_t) * n_used, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    Buffer bw = device.create_buffer(sizeof(float) * n_used, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    bl.upload(logits.data(), sizeof(float) * n_expert);
    be.upload(escale.data(), sizeof(float) * n_expert);
    const PushRoute push{n_expert, n_used, scale, min_sum};
    device.dispatch(kernel, {&bl, &be, &bi, &bw}, &push, sizeof(push), 1);
    RouteOut out;
    out.ids.assign(n_used, -1);
    out.w.assign(n_used, 0.0f);
    bi.download(out.ids.data(), sizeof(int32_t) * n_used);
    bw.download(out.w.data(), sizeof(float) * n_used);
    return out;
}

struct RouteCase {
    const char* name;
    std::vector<float> logits;
    std::vector<float> escale;
    float scale;
    float min_sum;
    std::vector<int32_t> want_ids;       // an explicit expectation, when the case is about the tie rule
    float want_w_each;                   // a non-zero exact weight for every pick, when the case is about the clamp
    uint32_t n_used = 8;                 // the picks this case asks for
};

std::vector<RouteCase> route_cases() {
    std::mt19937 rng(7311);
    std::uniform_real_distribution<float> wide(-20.0f, 20.0f);
    std::uniform_real_distribution<float> normal(-4.0f, 4.0f);
    std::uniform_real_distribution<float> unit(-3.0f, 3.0f);
    std::uniform_real_distribution<float> esc(0.1f, 3.0f);
    const float model_scale = 1.0f / std::sqrt(2816.0f);
    const float model_min_sum = 6.103515625e-5f;
    constexpr uint32_t n_expert = 128;
    constexpr uint32_t n_used = 8;

    std::vector<RouteCase> cases;
    auto ones = [&]() { return std::vector<float>(n_expert, 1.0f); };
    auto scaled = [&]() {
        std::vector<float> v(n_expert);
        for (float& x : v) {
            x = esc(rng);
        }
        return v;
    };

    {
        RouteCase c{"model scale", {}, ones(), model_scale, model_min_sum, {}, 0.0f};
        for (uint32_t e = 0; e < n_expert; ++e) {
            c.logits.push_back(wide(rng));
        }
        cases.push_back(std::move(c));
    }
    {
        RouteCase c{"softmax scale 1", {}, scaled(), 1.0f, model_min_sum, {}, 0.0f};
        for (uint32_t e = 0; e < n_expert; ++e) {
            c.logits.push_back(normal(rng));
        }
        cases.push_back(std::move(c));
    }
    {
        RouteCase c{"wide logits", {}, scaled(), model_scale, model_min_sum, {}, 0.0f};
        for (uint32_t e = 0; e < n_expert; ++e) {
            c.logits.push_back(unit(rng) * 40.0f);
        }
        cases.push_back(std::move(c));
    }
    {
        RouteCase c{"zero scale", {}, scaled(), 0.0f, model_min_sum, {}, 0.0f};
        for (uint32_t e = 0; e < n_expert; ++e) {
            c.logits.push_back(wide(rng));
        }
        std::vector<int32_t> want(n_used);
        for (uint32_t k = 0; k < n_used; ++k) {
            want[k] = static_cast<int32_t>(k);
        }
        c.want_ids = want;   // every probability is 1: the lowest indices must win
        cases.push_back(std::move(c));
    }
    {
        RouteCase c{"all equal", {}, ones(), model_scale, model_min_sum, {}, 0.0f};
        c.logits.assign(n_expert, 0.25f);
        std::vector<int32_t> want(n_used);
        for (uint32_t k = 0; k < n_used; ++k) {
            want[k] = static_cast<int32_t>(k);
        }
        c.want_ids = want;
        cases.push_back(std::move(c));
    }
    {
        // Five exact maxima at 7, 50, 51, 120 and 121; the other three picks then come from the lowest indices.
        RouteCase c{"forced ties", {}, ones(), model_scale, model_min_sum, {}, 0.0f};
        c.logits.assign(n_expert, -0.5f);
        for (int id : {7, 50, 51, 120, 121}) {
            c.logits[static_cast<size_t>(id)] = 0.75f;
        }
        c.want_ids = {7, 50, 51, 120, 121, 0, 1, 2};
        cases.push_back(std::move(c));
    }
    {
        // 64 experts: the push constant bounds the scan, the shared array keeps its capacity.
        RouteCase c{"64 experts", {}, scaled(), model_scale, model_min_sum, {}, 0.0f};
        for (int e = 0; e < 64; ++e) {
            c.logits.push_back(normal(rng));
        }
        cases.push_back(std::move(c));
    }
    {
        // The clamp, driven with a min_sum far above any reachable sum so the branch is taken.  Compared against the
        // literal route(): each picked probability divided by the softmax total, the floor on that normalised sum.
        RouteCase c{"min_sum floor", {}, scaled(), model_scale, 100.0f, {}, 0.0f};
        for (uint32_t e = 0; e < n_expert; ++e) {
            c.logits.push_back(normal(rng));
        }
        cases.push_back(std::move(c));
    }
    {
        // The clamp's value where the answer is a single float both forms must produce: 128 equal logits give 128
        // probabilities of exactly 1, so the literal reference has all = 128, each w = 1/128, sum = 8/128 = 0.0625,
        // denom = max(0.0625, 100) = 100 and w = 1/128/100 * 1 = 1/12800 = 7.81249983e-05 (0x38A3D70A).  The form
        // this correction replaced, p / max(sum, min_sum) on unnormalised probabilities, gives 1/100 = 0.01 here.
        RouteCase c{"floor equal logits", {}, ones(), model_scale, 100.0f, {}, 7.81249983e-05f};
        c.logits.assign(n_expert, 0.25f);
        std::vector<int32_t> want(n_used);
        for (uint32_t k = 0; k < n_used; ++k) {
            want[k] = static_cast<int32_t>(k);
        }
        c.want_ids = want;
        cases.push_back(std::move(c));
    }
    {
        // All logits -inf.  The literal reference initialises mx from logits[0] * scale, i.e. -inf (it has no
        // neutral value), so every z_e - mx is NaN, all is NaN and so are the weights.  Its strict '>' serial argmax
        // starts each round at index 0 and NaN never beats the current best, so id 0 wins every round.
        RouteCase c{"all logits -inf", {}, ones(), model_scale, model_min_sum, {}, 0.0f};
        c.logits.assign(n_expert, -std::numeric_limits<float>::infinity());
        c.want_ids.assign(n_used, 0);
        cases.push_back(std::move(c));
    }
    {
        // 128 equal logits with min_sum = FLT_MAX and unit expert scale: all = 128, each w = 1/128 = 0.0078125,
        // sum = 0.0625, denom = max(0.0625, FLT_MAX) = FLT_MAX, w = 0.0078125 / 3.402823466e38 = 2.2958874e-41.
        // The floor is applied to the normalised sum; a min_sum * all product overflows to inf and gives 0 here.
        // The reference's w / denom is a subnormal, below the card's smallest normal (FLT_MIN): the card flushes
        // subnormal intermediates, so its answer is 0 and the reference's value is printed with the case.
        RouteCase c{"min_sum FLT_MAX", {}, ones(), model_scale, std::numeric_limits<float>::max(), {}, 0.0f};
        c.logits.assign(n_expert, 0.25f);
        cases.push_back(std::move(c));
    }
    {
        // The same with escale = 1e38: the reference gives 2.2958874e-41 * 1e38 = 0.00229588733.  Its own pre-scale
        // weight w / denom is still the subnormal 2.2958874e-41 (and the reciprocal of denom is subnormal too), so
        // the card's arithmetic gives 0 and the product stays 0: the card's 0 is its own subnormal flush, not the
        // literal order's answer.  A min_sum * all product also gives 0 (inf), so on this card the case cannot tell
        // the two forms apart; on a device that keeps subnormals it does (llvmpipe: 0.00229588733).
        RouteCase c{"min_sum FLT_MAX esc", {}, std::vector<float>(n_expert, 1.0e38f), model_scale,
                    std::numeric_limits<float>::max(), {}, 0.0f};
        c.logits.assign(n_expert, 0.25f);
        cases.push_back(std::move(c));
    }
    {
        // Equal FLT_MAX logits: every z_e is FLT_MAX * scale, a finite ~6.42e36, so all probabilities are 1 and the
        // lowest eight indices win, exactly as the reference computes it.
        RouteCase c{"equal FLT_MAX", {}, ones(), model_scale, model_min_sum, {}, 0.0f};
        c.logits.assign(n_expert, std::numeric_limits<float>::max());
        std::vector<int32_t> want(n_used);
        for (uint32_t k = 0; k < n_used; ++k) {
            want[k] = static_cast<int32_t>(k);
        }
        c.want_ids = want;
        cases.push_back(std::move(c));
    }
    {
        // Mixed +/-FLT_MAX logits: the eight positive experts at even indices have probability 1 and are picked in
        // index order; the negative ones underflow to 0.
        RouteCase c{"mixed +/-FLT_MAX", {}, ones(), model_scale, model_min_sum, {}, 0.0f};
        for (uint32_t e = 0; e < n_expert; ++e) {
            c.logits.push_back(e % 2u == 0u ? std::numeric_limits<float>::max()
                                            : -std::numeric_limits<float>::max());
        }
        std::vector<int32_t> want(n_used);
        for (uint32_t k = 0; k < n_used; ++k) {
            want[k] = static_cast<int32_t>(2u * k);
        }
        c.want_ids = want;
        cases.push_back(std::move(c));
    }
    {
        // One expert, one pick: all = 1, inv = 1, w = 1, sum = 1, denom = max(1, min_sum) = 1, w = escale exactly.
        RouteCase c{"one expert", {5.0f}, {2.0f}, model_scale, model_min_sum, {0}, 2.0f, 1u};
        cases.push_back(std::move(c));
    }
    return cases;
}

bool test_router(Device& device) {
    constexpr uint32_t n_expert_cap = 128;
    auto kernel = device.create_kernel(router_softmax_topk_spv, sizeof(router_softmax_topk_spv) / sizeof(uint32_t), 4,
                                       sizeof(PushRoute), {n_expert_cap});

    bool ok = true;
    double worst_w = 0.0;
    const auto cases = route_cases();
    for (const RouteCase& c : cases) {
        const uint32_t n_used = c.n_used;
        const RouteOut got = run_route(device, kernel, c.logits, c.escale, c.scale, c.min_sum, n_used);
        const RouteOut want = reference_route(c.logits, c.escale, c.scale, c.min_sum, n_used);
        bool ids_ok = true;
        bool w_ok = true;
        double case_worst = 0.0;
        double case_diff = 0.0;
        uint32_t case_subnormal = 0;
        for (uint32_t k = 0; k < n_used; ++k) {
            if (got.ids[k] != want.ids[k]) {
                std::fprintf(stderr, "router %s: id[%u] = %d, reference %d\n", c.name, k, got.ids[k], want.ids[k]);
                ids_ok = false;
            }
            if (!c.want_ids.empty() && got.ids[k] != c.want_ids[k]) {
                std::fprintf(stderr, "router %s: id[%u] = %d, expected %d (lowest index on a tie)\n", c.name, k,
                             got.ids[k], c.want_ids[k]);
                ids_ok = false;
            }
            // NaN-aware: NaN on both sides is the reference's own answer and matches; NaN on one side only is a
            // failure.  Equality first so equal infinities and equal zeros are matches too.
            const float gw = got.w[k];
            const float ww = want.w[k];
            const bool gw_nan = std::isnan(gw);
            const bool ww_nan = std::isnan(ww);
            if (gw == ww) {
                // exact, the common case for the clamp's pinned value
            } else if (gw_nan && ww_nan) {
                // the reference is NaN here too: the arithmetic reproduces it
            } else if (gw_nan || ww_nan) {
                std::fprintf(stderr, "router %s: w[%u] = %.9g, reference %.9g (NaN on one side only)\n", c.name, k,
                             static_cast<double>(gw), static_cast<double>(ww));
                w_ok = false;
            } else if (!want.pre.empty() && want.pre[k] != 0.0f &&
                       std::fabs(want.pre[k]) < std::numeric_limits<float>::min()) {
                // The reference's own w / denom before the expert scale is subnormal (below the card's smallest
                // normal).  As in geglu_mul, the card is free to flush subnormal intermediates (AMD's fp32 units do,
                // and Vulkan lets this shader ask for no preservation), so its answer may be 0 or the value the
                // reference keeps; the difference is still reported.  A wrong nonzero value fails.
                ++case_subnormal;
                case_diff = std::max(case_diff, std::fabs(static_cast<double>(gw) - static_cast<double>(ww)));
                const double rel = std::fabs(static_cast<double>(gw) - static_cast<double>(ww)) /
                                   std::max(std::fabs(static_cast<double>(ww)), 1.0e-45);
                if (gw != 0.0f && gw != ww && rel > 1.0e-5) {
                    std::fprintf(stderr,
                                 "router %s: w[%u] = %.9g, reference %.9g, whose subnormal w/denom (%.9g) the card "
                                 "may flush\n",
                                 c.name, k, gw, ww, static_cast<double>(want.pre[k]));
                    w_ok = false;
                }
            } else {
                const double diff = std::fabs(static_cast<double>(gw) - static_cast<double>(ww));
                const double rel = diff / std::max(1.0e-12, std::fabs(static_cast<double>(ww)));
                case_worst = std::max(case_worst, rel);
                case_diff = std::max(case_diff, diff);
                if (!(rel <= 1.0e-5 || diff <= 1.0e-9)) {
                    std::fprintf(stderr, "router %s: w[%u] = %.9g, reference %.9g (rel %.3g)\n", c.name, k, gw, ww,
                                 rel);
                    w_ok = false;
                }
            }
            // An explicit value, not a comparison with a recomputed reference: the clamp's literal answer.
            if (c.want_w_each != 0.0f && gw != c.want_w_each) {
                std::fprintf(stderr, "router %s: w[%u] = %.9g, expected exactly %.9g (the literal route() clamp)\n",
                             c.name, k, gw, c.want_w_each);
                w_ok = false;
            }
        }
        worst_w = std::max(worst_w, case_worst);
        const bool case_ok = ids_ok && w_ok;
        ok = ok && case_ok;
        std::printf("router_softmax_topk %-20s n_expert=%-3zu n_used=%u ids exact, weights rel %.3g |diff| %.3g%s   "
                    "%s\n",
                    c.name, c.logits.size(), n_used, case_worst, case_diff,
                    case_subnormal != 0 ? " (reference's w/denom is subnormal: the card may flush it)" : "",
                    case_ok ? "ok" : "FAILED");
    }
    std::printf("router_softmax_topk %zu cases   worst weight relative %.3g   %s\n", cases.size(), worst_w,
                ok ? "ok" : "FAILED");
    return ok;
}

// ---- embed_q6k ---------------------------------------------------------------------------------------------

struct PushEmbedQ6 {
    uint32_t id;
    uint32_t n;
    float scale;
};
static_assert(sizeof(PushEmbedQ6) == 12, "the push constants match embed_q6k.comp");

struct EmbedCheck {
    bool ok = true;
    double worst_rel = 0.0;
    double worst_abs = 0.0;
    double peak = 0.0;
};

// Elementwise relative error where the reference value is a meaningful fraction of the row's peak, and an absolute
// bound against the peak for the exact zeros (q = 32, or a zero scale).
EmbedCheck compare_embed(const std::vector<float>& got, const std::vector<double>& want, float scale) {
    EmbedCheck check;
    std::vector<double> ref(want.size());
    double peak = 0.0;
    for (size_t i = 0; i < want.size(); ++i) {
        ref[i] = want[i] * static_cast<double>(scale);
        peak = std::max(peak, std::fabs(ref[i]));
    }
    for (size_t i = 0; i < ref.size(); ++i) {
        const double diff = std::fabs(static_cast<double>(got[i]) - ref[i]);
        check.worst_abs = std::max(check.worst_abs, diff / std::max(peak, 1.0e-30));
        if (std::fabs(ref[i]) >= 1.0e-4 * peak) {
            check.worst_rel = std::max(check.worst_rel, diff / std::fabs(ref[i]));
        }
    }
    check.ok = check.worst_rel < 1.0e-5 && check.worst_abs < 1.0e-5;
    check.peak = peak;
    return check;
}

bool test_embed_q6k_synthetic(Device& device) {
    constexpr uint32_t k = 2816;
    constexpr uint32_t rows = 5;
    const uint32_t blocks = k / 256;
    const uint32_t row_bytes = blocks * 210;
    const float scale = std::sqrt(static_cast<float>(k));   // sqrt(2816), as Gemma4::embed_scale()

    std::mt19937 rng(6607);
    // A row's 210-byte blocks are not word aligned, so the shader stages the row a word at a time and the last
    // word can reach a couple of bytes past the row: the buffer keeps that padding, as the matvec tests do.
    std::vector<uint8_t> table(static_cast<size_t>(rows) * row_bytes + 8, 0);
    for (uint32_t r = 0; r < rows; ++r) {
        make_q6_row(table.data() + static_cast<size_t>(r) * row_bytes, blocks, rng);
    }

    auto kernel = device.create_kernel(embed_q6k_spv, sizeof(embed_q6k_spv) / sizeof(uint32_t), 2,
                                       sizeof(PushEmbedQ6), {(row_bytes + 3 + 3) / 4});
    Buffer bw = device.create_buffer(table.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    Buffer bo = device.create_buffer(sizeof(float) * k, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    bw.upload(table.data(), table.size());

    bool ok = true;
    double worst_rel = 0.0;
    double worst_abs = 0.0;
    std::vector<double> decoded;
    for (uint32_t id = 0; id < rows; ++id) {
        // Row 3 is decoded a second time with scale 1, so the embedding scale is not the only thing checked.
        const float row_scale = id == 3 ? 1.0f : scale;
        const PushEmbedQ6 push{id, k, row_scale};
        device.dispatch(kernel, {&bw, &bo}, &push, sizeof(push), 1);
        std::vector<float> out(k);
        bo.download(out.data(), sizeof(float) * out.size());
        q6_k_decode_row(table.data() + static_cast<size_t>(id) * row_bytes, k, decoded);
        const EmbedCheck check = compare_embed(out, decoded, row_scale);
        worst_rel = std::max(worst_rel, check.worst_rel);
        worst_abs = std::max(worst_abs, check.worst_abs);
        if (!check.ok) {
            std::fprintf(stderr, "embed_q6k synthetic row %u: worst rel %.3g, worst |diff|/peak %.3g\n", id,
                         check.worst_rel, check.worst_abs);
            ok = false;
        }
    }
    std::printf("embed_q6k synthetic rows=%u k=%u (id 3 at scale 1)   worst rel %.3g, |diff|/peak %.3g   %s\n", rows,
                k, worst_rel, worst_abs, ok ? "ok" : "FAILED");
    return ok;
}

bool test_embed_q6k_real(Device& device) {
    const char* path = std::getenv("STRATA_VK_MODEL");
    if (path == nullptr || path[0] == '\0') {
        std::printf("embed_q6k real      skipped: STRATA_VK_MODEL is unset (the synthetic rows above still ran)\n");
        return true;
    }
    constexpr uint32_t k = 2816;
    constexpr uint32_t vocab = 262144;
    const uint32_t row_bytes = (k / 256) * 210;
    const float scale = std::sqrt(static_cast<float>(k));

    std::unique_ptr<strata::vk::gguf::File> file;
    try {
        file = strata::vk::gguf::File::open(path);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "embed_q6k real: cannot open %s: %s\n", path, error.what());
        return false;
    }
    const strata::vk::gguf::Tensor* tensor = file->find("token_embd.weight");
    if (tensor == nullptr) {
        std::fprintf(stderr, "embed_q6k real: %s has no token_embd.weight\n", path);
        return false;
    }
    if (tensor->type != strata::vk::gguf::Type::Q6_K) {
        std::fprintf(stderr, "embed_q6k real: token_embd.weight is %s, not Q6_K\n",
                     strata::vk::gguf::type_name(tensor->type));
        return false;
    }
    if (tensor->dims.size() < 2 || tensor->dims[0] != k || tensor->dims[1] != vocab) {
        std::fprintf(stderr, "embed_q6k real: token_embd.weight is %llu x %llu, expected %u x %u\n",
                     static_cast<unsigned long long>(tensor->dims.size() > 0 ? tensor->dims[0] : 0),
                     static_cast<unsigned long long>(tensor->dims.size() > 1 ? tensor->dims[1] : 0), k, vocab);
        return false;
    }

    const std::vector<uint32_t> ids = {0, 1, 2, 1000, 262143};
    std::vector<uint8_t> rows(static_cast<size_t>(ids.size()) * row_bytes + 8, 0);
    for (size_t j = 0; j < ids.size(); ++j) {
        const std::vector<uint8_t> bytes =
            file->read(*tensor, static_cast<uint64_t>(ids[j]) * row_bytes, row_bytes);
        if (bytes.size() != row_bytes) {
            std::fprintf(stderr, "embed_q6k real: short read of token_embd row %u\n", ids[j]);
            return false;
        }
        std::memcpy(rows.data() + j * row_bytes, bytes.data(), row_bytes);
    }

    auto kernel = device.create_kernel(embed_q6k_spv, sizeof(embed_q6k_spv) / sizeof(uint32_t), 2,
                                       sizeof(PushEmbedQ6), {(row_bytes + 3 + 3) / 4});
    Buffer bw = device.create_buffer(rows.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    Buffer bo = device.create_buffer(sizeof(float) * k, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    bw.upload(rows.data(), rows.size());

    bool ok = true;
    double worst_rel = 0.0;
    double worst_abs = 0.0;
    double peak = 0.0;
    std::vector<double> decoded;
    for (size_t j = 0; j < ids.size(); ++j) {
        // The rows sit at j * 2310 bytes in the buffer, so j > 0 also exercises the unaligned staging shift.
        const PushEmbedQ6 push{static_cast<uint32_t>(j), k, scale};
        device.dispatch(kernel, {&bw, &bo}, &push, sizeof(push), 1);
        std::vector<float> out(k);
        bo.download(out.data(), sizeof(float) * out.size());
        q6_k_decode_row(rows.data() + j * row_bytes, k, decoded);
        const EmbedCheck check = compare_embed(out, decoded, scale);
        worst_rel = std::max(worst_rel, check.worst_rel);
        worst_abs = std::max(worst_abs, check.worst_abs);
        peak = std::max(peak, check.peak);
        if (!check.ok) {
            std::fprintf(stderr, "embed_q6k real id %u: worst rel %.3g, worst |diff|/peak %.3g\n", ids[j],
                         check.worst_rel, check.worst_abs);
            ok = false;
        }
    }
    std::printf("embed_q6k real      token_embd rows 0,1,2,1000,262143 x %.3f (largest value %.4g)   worst rel %.3g, "
                "|diff|/peak %.3g   %s\n",
                static_cast<double>(scale), peak, worst_rel, worst_abs, ok ? "ok" : "FAILED");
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
    ok = test_geglu(*device) && ok;
    ok = test_router(*device) && ok;
    ok = test_embed_q6k_synthetic(*device) && ok;
    ok = test_embed_q6k_real(*device) && ok;

    std::printf("\n%s\n", ok ? "PASSED" : "FAILED");
    return ok ? 0 : 1;
}
