// gemma4_batch_test.cpp - W1's batched prefill: the new kernels against CPU references, then the batched prompt path
// against the serial path on a real model file.
//
//   strata_vulkan_gemma4_batch_test [--device N]
//
// Part 1, no model file (needs only a Vulkan device):
//
// gemm_*        The grouped GEMM of every weight type the graph uses (F32, Q8_0, Q5_0, Q4_K, Q6_K) against a CPU
//               reference that decodes the file format from the formulas and dots in double, for a batch of five
//               tokens over rows with a non-zero row0, unequal input and output strides, a non-zero y_base and
//               sentinels past every written value.  This is the shader an entire batched prompt spends its time in.
// attn batch    attn_gemma4_batch.comp against a double reference of the reference's own row rule
//               (engine/src/poly/kernels.cu:1504-1517): keys [max(0, pos - window + 1) .. pos], cache row j % ring.
//               Four tokens whose rows are all in the cache before any of them is read (the order Milestone 3 will
//               use), across the ring's wrap; then the two causality checks the batch shape makes load-bearing: a full
//               layer's query at pos does not read rows written at pos+1 and later, and a sliding-window query does
//               not read a key outside its window.
// embed rows    embed_q6k_rows.comp at per-token output bases against a CPU Q6_K decode (and against embed_q6k.comp
//               at base 0), with sentinels in front of and past every row.
// router rows   router_softmax_topk_rows.comp for several tokens at once against router_softmax_topk.comp run a token
//               at a time: ids exactly, weights to 1e-6, with per-token bases.
// rope batch    qk_rope_batch.comp's per-token projection bases and cache rows against qk_rope.comp run per token at
//               base 0 (whose formulas and ring writes tests/gemma4_attention_test.cpp checks independently), for a
//               batch below the ring and for one whose positions 14..17 wrap it onto rows 14, 15, 0 and 1.
// MoE rows      W1 Milestone 2's four row shaders against CPU references: the compact row gather from a token table
//               with a duplicate, the place scatter, a GeGLU run at a base, and the weighted sum after the scatter in
//               each token's own top-k order.
// attn blocked  W1 Milestone 3's blocked attention against the per-token kernel on the same Q and cache: both layer
//               shapes, token blocks of 1..16, positions before/at/after the window, across the ring's wrap, and with
//               a block split at the wrap; then the two masks, checked by changing rows a query must not read.
// fp16 KV       W2's packed cache: the fp32->fp16 conversion over a magnitude sweep, qk_rope's packed write checked
//               against the fp32 writer's values (within one fp16 ulp - the driver's packHalf2x16 truncates on
//               RADV/Polaris, measured - with the untouched rows at their sentinel), and the serial, per-token batch
//               and blocked fp16 readers against the fp32 readers on a cache holding the host-unpacked values, which
//               must match exactly, plus one case a shape against the double reference.
// grouped MoE   (with the model) forced picks that make layer 1 stage eight distinct experts, layer 2 one expert in
//               all eight slots, and layer 3 at least sixteen experts over several rounds; the per-layer gather and
//               round counters and the cache view are checked, and the ids still match the serial path.
//
// Part 2, with STRATA_VK_MODEL (skipped with 77 otherwise):
//
//   One prompt, cut to 1, 31, 32, 33, 64 and 200 tokens, is prefilled twice: once by a model loaded with
//   --prompt-batch off (the serial graph, exactly the code the last release runs) and once by a model loaded with
//   --prompt-batch 32 (the batched graph, in 32-token chunks plus the final partial one).  Each run then greedily
//   generates four tokens, and the two runs' token ids must match.  A third load then runs the 200-token prompt as one
//   chunk at the model's whole capacity (256), the descriptor-pool regression: that layer's dense sequence records
//   785 sets, more than the 512 the pool held before the fix.  Judge by text (ids), not by raw logits -- the
//   golden rule, docs/VULKAN_NEXT.md section 0.3.  Three models are loaded in turn, so the test needs one model's
//   memory at a time; the 31-versus-32 pair is the threshold check, 33 and 200 the partial-batch ones (200 is six
//   chunks of 32 and a final eight).  On the capacity-256 model the grouped MoE's counters and its cache view are
//   checked on a fresh cache and again on a warm one (four one-token calls first, so the resident-in-place path runs
//   against a populated cache); layers without a device cache skip those checks with a printed line.
//
// Exit 0 passed, 1 failed, 77 no usable Vulkan compute device (or no STRATA_VK_MODEL, when the device tests passed).
#include "gemma4_model.hpp"
#include "gemma4_tokenizer.hpp"
#include "gguf.hpp"
#include "runtime.hpp"

#include "attn_batch.h"
#include "attn_batch_fp16.h"
#include "attn_gemma4.h"
#include "attn_gemma4_batch.h"
#include "attn_gemma4_batch_fp16.h"
#include "attn_gemma4_fp16.h"
#include "embed_q6k.h"
#include "embed_q6k_rows.h"
#include "gemm_f32.h"
#include "gemm_q4_k.h"
#include "gemm_q5_0.h"
#include "gemm_q6_k.h"
#include "gemm_q8_0.h"
#include "gather_rows.h"
#include "geglu_mul_rows.h"
#include "moe_sum_rows.h"
#include "qk_rope.h"
#include "qk_rope_batch.h"
#include "qk_rope_batch_fp16.h"
#include "qk_rope_fp16.h"
#include "router_softmax_topk.h"
#include "router_softmax_topk_rows.h"
#include "scatter_rows.h"

#include <algorithm>
#include <chrono>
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
using strata::vk::Gemma4CacheView;
using strata::vk::Gemma4Model;
using strata::vk::Gemma4Params;
using strata::vk::Gemma4Tokenizer;
using strata::vk::gguf::File;

constexpr double kRel = 1e-5;   // every value against 1e-5 * max(1, |want|), as the other kernel tests
constexpr float kSentinel = 12345.0f;

int failures = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL %s\n", what);
    }
}

bool close(double got, double want, double rel = kRel) {
    if (std::isnan(got) && std::isnan(want)) return true;
    const double scale = std::max(1.0, std::fabs(want));
    return std::fabs(got - want) <= rel * scale;
}

// ---- halves and the GGUF block layouts (the CPU side, from the formulas) --------------------------------------

uint16_t f2h(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t raw_exp = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x7FFFFFu;
    if (raw_exp == 0xFFu) return static_cast<uint16_t>(sign | 0x7C00u | (mant != 0 ? 0x200u : 0u));
    const int exp = static_cast<int>(raw_exp) - 127;
    if (exp > 15) return static_cast<uint16_t>(sign | 0x7C00u);
    if (exp < -14) {
        const int shift = -14 - exp;
        if (shift > 10) return static_cast<uint16_t>(sign);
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

int8_t s8(const uint8_t* p) { return static_cast<int8_t>(p[0]); }

// One row of Q8_0: 34 bytes a 32-value block (half scale, 32 signed bytes).
void q8_0_row(const uint8_t* row, uint32_t k, std::vector<double>& out) {
    out.assign(k, 0.0);
    for (uint32_t b = 0; b < k / 32; ++b) {
        const uint8_t* block = row + b * 34;
        const double d = h2f(static_cast<uint16_t>(block[0] | (block[1] << 8)));
        for (uint32_t i = 0; i < 32; ++i) out[b * 32 + i] = d * s8(block + 2 + i);
    }
}

// One row of Q5_0: 22 bytes a 32-value block (half scale, 4 bytes of high bits, 16 bytes of low nibbles).
void q5_0_row(const uint8_t* row, uint32_t k, std::vector<double>& out) {
    out.assign(k, 0.0);
    for (uint32_t b = 0; b < k / 32; ++b) {
        const uint8_t* block = row + b * 22;
        const double d = h2f(static_cast<uint16_t>(block[0] | (block[1] << 8)));
        uint32_t qh = 0;
        for (int i = 0; i < 4; ++i) qh |= static_cast<uint32_t>(block[2 + i]) << (8 * i);
        const uint8_t* qs = block + 6;
        for (uint32_t j = 0; j < 16; ++j) {
            const int lo = static_cast<int>((qs[j] & 0xFu) | (((qh >> j) & 1u) << 4)) - 16;
            const int hi = static_cast<int>((qs[j] >> 4) | (((qh >> (16 + j)) & 1u) << 4)) - 16;
            out[b * 32 + j] = d * lo;
            out[b * 32 + 16 + j] = d * hi;
        }
    }
}

// ggml's scale_min for one of a Q4_K block's eight sub-blocks.
void q4_k_scale_min(uint32_t j, const uint8_t* q, uint32_t& sc, uint32_t& mn) {
    if (j < 4) {
        sc = q[j] & 63u;
        mn = q[j + 4] & 63u;
    } else {
        sc = (q[j + 4] & 0xFu) | ((q[j - 4] >> 6) << 4);
        mn = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// One row of Q4_K: 144 bytes a 256-value super-block (d, dmin, 12 scale/min bytes, 128 nibble bytes).
void q4_k_row(const uint8_t* row, uint32_t k, std::vector<double>& out) {
    out.assign(k, 0.0);
    for (uint32_t b = 0; b < k / 256; ++b) {
        const uint8_t* block = row + b * 144;
        const double d = h2f(static_cast<uint16_t>(block[0] | (block[1] << 8)));
        const double dmin = h2f(static_cast<uint16_t>(block[2] | (block[3] << 8)));
        for (uint32_t j = 0; j < 8; ++j) {
            uint32_t sc = 0, mn = 0;
            q4_k_scale_min(j, block + 4, sc, mn);
            const uint8_t* qs = block + 16 + (j >> 1) * 32;
            for (uint32_t l = 0; l < 32; ++l) {
                const uint32_t q = (j & 1u) != 0u ? (qs[l] >> 4) : (qs[l] & 0xFu);
                out[b * 256 + j * 32 + l] = d * sc * static_cast<double>(q) - dmin * mn;
            }
        }
    }
}

// One row of Q6_K: 210 bytes a 256-value super-block, walked in two 128-value halves as ggml does.
void q6_k_row(const uint8_t* row, uint32_t k, std::vector<double>& out) {
    out.assign(k, 0.0);
    for (uint32_t b = 0; b < k / 256; ++b) {
        const uint8_t* block = row + b * 210;
        const double d = h2f(static_cast<uint16_t>(block[208] | (block[209] << 8)));
        const int8_t* sc = reinterpret_cast<const int8_t*>(block + 192);
        for (int hf = 0; hf < 2; ++hf) {
            const uint32_t base = b * 256 + static_cast<uint32_t>(hf) * 128;
            const uint8_t* ql = block + hf * 64;          // ggml advances ql by 64, qh by 32 and sc by 8 a half
            const uint8_t* qh = block + 128 + hf * 32;
            const int8_t* half_sc = sc + hf * 8;
            for (uint32_t l = 0; l < 32; ++l) {
                const uint32_t is = l / 16;
                const int q1 = static_cast<int>((ql[l] & 0xFu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                const int q2 = static_cast<int>((ql[l + 32] & 0xFu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                const int q3 = static_cast<int>((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
                const int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
                out[base + l] = d * half_sc[is + 0] * q1;
                out[base + 32 + l] = d * half_sc[is + 2] * q2;
                out[base + 64 + l] = d * half_sc[is + 4] * q3;
                out[base + 96 + l] = d * half_sc[is + 6] * q4;
            }
        }
    }
}

void f32_row(const uint8_t* row, uint32_t k, std::vector<double>& out) {
    out.assign(k, 0.0);
    for (uint32_t i = 0; i < k; ++i) {
        float v = 0.0f;
        std::memcpy(&v, row + i * 4, sizeof(v));
        out[i] = v;
    }
}

// ---- the buffer helpers ----------------------------------------------------------------------------------------

Buffer make_float_buffer(Device& device, size_t floats, const std::vector<float>& init = {}) {
    Buffer buffer = device.create_buffer(sizeof(float) * floats, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    std::vector<float> fill = init;
    fill.resize(floats, kSentinel);
    buffer.upload(fill.data(), sizeof(float) * floats);
    return buffer;
}

Buffer make_byte_buffer(Device& device, size_t bytes, const std::vector<uint8_t>& init) {
    Buffer buffer = device.create_buffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    buffer.upload(init.data(), bytes);
    return buffer;
}

// The compact-row tables (`tok`, `place`) the grouped MoE binds as ints; sentinel-filled past `init`.
Buffer make_int_buffer(Device& device, size_t count, const std::vector<int32_t>& init) {
    Buffer buffer = device.create_buffer(sizeof(int32_t) * count, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    std::vector<int32_t> fill = init;
    fill.resize(count, -1);
    buffer.upload(fill.data(), sizeof(int32_t) * count);
    return buffer;
}

float uni(std::mt19937& rng, float lo, float hi) {
    return std::uniform_real_distribution<float>(lo, hi)(rng);
}

// ---- 1. the grouped GEMM, every weight type, against a CPU decode ---------------------------------------------

enum TestKind { kF32, kQ8_0, kQ5_0, kQ4_K, kQ6_K };

struct GemmShape {
    TestKind kind;
    const char* name;
    uint32_t k;
    uint32_t row_bytes;
    const uint32_t* spv;
    size_t spv_words;
};

void encode_weight_row(TestKind kind, uint32_t k, std::mt19937& rng, std::vector<uint8_t>& bytes) {
    const auto random_byte = [&]() { return static_cast<uint8_t>(rng() & 0xFFu); };
    switch (kind) {
        case kF32:
            bytes.resize(k * 4);
            for (uint32_t i = 0; i < k; ++i) {
                const float v = uni(rng, -1.0f, 1.0f);
                std::memcpy(bytes.data() + i * 4, &v, sizeof(v));
            }
            break;
        case kQ8_0:
        case kQ5_0: {
            const uint32_t block_bytes = kind == kQ8_0 ? 34u : 22u;
            bytes.resize(k / 32 * block_bytes);
            for (uint32_t b = 0; b < k / 32; ++b) {
                uint8_t* block = bytes.data() + b * block_bytes;
                const uint16_t d = f2h(uni(rng, 0.001f, 0.02f));
                block[0] = static_cast<uint8_t>(d & 0xFFu);
                block[1] = static_cast<uint8_t>(d >> 8);
                for (uint32_t i = 2; i < block_bytes; ++i) block[i] = random_byte();
            }
            break;
        }
        case kQ4_K:
            bytes.resize(k / 256 * 144);
            for (uint32_t b = 0; b < k / 256; ++b) {
                uint8_t* block = bytes.data() + b * 144;
                const uint16_t d = f2h(uni(rng, 0.001f, 0.02f));
                const uint16_t dmin = f2h(uni(rng, 0.0005f, 0.01f));
                block[0] = static_cast<uint8_t>(d & 0xFFu);
                block[1] = static_cast<uint8_t>(d >> 8);
                block[2] = static_cast<uint8_t>(dmin & 0xFFu);
                block[3] = static_cast<uint8_t>(dmin >> 8);
                for (uint32_t i = 4; i < 144; ++i) block[i] = random_byte();
            }
            break;
        case kQ6_K:
            bytes.resize(k / 256 * 210);
            for (uint32_t b = 0; b < k / 256; ++b) {
                uint8_t* block = bytes.data() + b * 210;
                for (uint32_t i = 0; i < 192; ++i) block[i] = random_byte();
                for (uint32_t i = 0; i < 16; ++i) {
                    block[192 + i] = static_cast<uint8_t>(static_cast<int8_t>(-20 + static_cast<int>(rng() % 41)));
                }
                const uint16_t d = f2h(uni(rng, 0.001f, 0.02f));
                block[208] = static_cast<uint8_t>(d & 0xFFu);
                block[209] = static_cast<uint8_t>(d >> 8);
            }
            break;
    }
}

void decode_weight_row(TestKind kind, const uint8_t* row, uint32_t k, std::vector<double>& out) {
    switch (kind) {
        case kF32: f32_row(row, k, out); break;
        case kQ8_0: q8_0_row(row, k, out); break;
        case kQ5_0: q5_0_row(row, k, out); break;
        case kQ4_K: q4_k_row(row, k, out); break;
        case kQ6_K: q6_k_row(row, k, out); break;
    }
}

bool test_gemm(Device& device) {
    std::printf("gemm: the grouped GEMM of every weight type against a CPU decode\n");
    const GemmShape shapes[] = {
        {kF32, "f32", 512, 512 * 4, gemm_f32_spv, sizeof(gemm_f32_spv) / sizeof(uint32_t)},
        {kQ8_0, "q8_0", 512, 16 * 34, gemm_q8_0_spv, sizeof(gemm_q8_0_spv) / sizeof(uint32_t)},
        {kQ5_0, "q5_0", 512, 16 * 22, gemm_q5_0_spv, sizeof(gemm_q5_0_spv) / sizeof(uint32_t)},
        {kQ4_K, "q4_k", 512, 2 * 144, gemm_q4_k_spv, sizeof(gemm_q4_k_spv) / sizeof(uint32_t)},
        {kQ6_K, "q6_k", 512, 2 * 210, gemm_q6_k_spv, sizeof(gemm_q6_k_spv) / sizeof(uint32_t)},
    };
    std::mt19937 rng(1234);
    const uint32_t n_tokens = 5;
    const uint32_t x_base = 4;             // a non-zero input base (the shaders read X as vec4: a multiple of 4)
    const uint32_t y_base = 4;
    const uint32_t rows = 7;               // rows this dispatch computes
    const uint32_t row0 = 2;               // the weight buffer has two rows in front of them
    const uint32_t weight_rows = row0 + rows;
    bool ok = true;
    for (const GemmShape& shape : shapes) {
        const uint32_t k = shape.k;
        const uint32_t x_stride = k + 16;   // strides that are not the buffer's own row width either
        const uint32_t y_stride = rows + 3;
        const uint32_t x_floats = x_base + (n_tokens - 1) * x_stride + k;
        const uint32_t y_floats = y_base + n_tokens * y_stride + 2;   // every token's gap and two past the end

        std::vector<uint8_t> weights(static_cast<size_t>(shape.row_bytes) * weight_rows);
        for (uint32_t r = 0; r < weight_rows; ++r) {
            std::vector<uint8_t> row;
            encode_weight_row(shape.kind, k, rng, row);
            std::memcpy(weights.data() + static_cast<size_t>(r) * shape.row_bytes, row.data(), row.size());
        }
        std::vector<float> x(x_floats, 0.0f);
        for (float& v : x) v = uni(rng, -1.0f, 1.0f);

        std::vector<float> sentinels(y_floats, kSentinel);
        Buffer w_buffer = make_byte_buffer(device, weights.size(), weights);
        Buffer x_buffer = make_float_buffer(device, x_floats, x);
        Buffer y_buffer = make_float_buffer(device, y_floats, sentinels);

        const uint32_t push[8] = {rows, k, row0, x_base, x_stride, y_base, y_stride, n_tokens};
        std::vector<uint32_t> specs;
        switch (shape.kind) {
            case kQ8_0: specs.push_back((k / 32 * 34 + 6 + 3) / 4); break;
            case kQ5_0: specs.push_back((k / 32 * 22 + 6 + 3) / 4); break;
            case kQ4_K: specs.push_back((k / 256 * 144 + 6 + 3) / 4); break;
            case kQ6_K: specs.push_back((k / 256 * 210 + 6 + 3) / 4); break;
            default: break;
        }
        const strata::vk::Kernel kernel =
            device.create_kernel(shape.spv, shape.spv_words, 3, sizeof(push), specs);
        device.dispatch(kernel, {&w_buffer, &x_buffer, &y_buffer}, push, sizeof(push), rows);

        std::vector<float> got(y_floats, 0.0f);
        y_buffer.download(got.data(), sizeof(float) * got.size());

        double worst = 0.0;
        const char* worst_at = "";
        for (uint32_t t = 0; t < n_tokens; ++t) {
            for (uint32_t r = 0; r < rows; ++r) {
                std::vector<double> row;
                decode_weight_row(shape.kind, weights.data() + static_cast<size_t>(row0 + r) * shape.row_bytes,
                                  k, row);
                double want = 0.0;
                for (uint32_t i = 0; i < k; ++i) {
                    want += row[i] * static_cast<double>(x[x_base + t * x_stride + i]);
                }
                const double have = got[y_base + t * y_stride + r];
                if (!close(have, want, 2e-4)) {
                    std::printf("  %s: token %u row %u: %.9g, want %.9g\n", shape.name, t, r, have, want);
                    ok = false;
                }
                const double rel = std::fabs(have - want) / std::max(1.0, std::fabs(want));
                if (rel > worst) {
                    worst = rel;
                    worst_at = shape.name;
                }
            }
        }
        // Nothing outside the written rows and tokens may move: the rows in front of row0, the gaps the strides
        // leave, and the values past the last row.
        for (uint32_t t = 0; t < n_tokens; ++t) {
            for (uint32_t r = rows; r < y_stride; ++r) {
                expect(got[y_base + t * y_stride + r] == kSentinel, "gemm wrote into its output stride's gap");
            }
        }
        for (uint32_t i = 0; i < y_base; ++i) expect(got[i] == kSentinel, "gemm wrote in front of y_base");
        for (uint32_t i = y_base + n_tokens * y_stride; i < y_floats; ++i) {
            expect(got[i] == kSentinel, "gemm wrote past its last output");
        }
        std::printf("  %-5s rows %u x k %u, %u tokens: worst relative error %.2e (%s)\n", shape.name, rows, k,
                    n_tokens, worst, worst_at);
    }
    return ok;
}

// ---- 2. the ring-separated attention ---------------------------------------------------------------------------

// The reference's attn_rows() (engine/src/poly/kernels.cu:1504-1517) and attend()'s softmax/value sum, in double.
void attention_reference(const std::vector<float>& q, uint32_t q_base, const std::vector<float>& keys,
                         const std::vector<float>& vals, uint32_t k_base, uint32_t v_base, uint32_t n_kv,
                         uint32_t dim, uint32_t head, uint32_t per, uint32_t pos, uint32_t window, uint32_t ring,
                         std::vector<double>& out) {
    const uint32_t lo = window > 0u && pos >= window ? pos - window + 1u : 0u;
    const uint32_t nk = pos - lo + 1u;
    const uint32_t kv = head / per;
    std::vector<double> scores(nk, 0.0);
    double mx = -std::numeric_limits<double>::infinity();
    for (uint32_t i = 0; i < nk; ++i) {
        const uint32_t j = lo + i;
        const uint32_t row = ring > 0u ? j % ring : j;
        const uint32_t base = k_base + (row * n_kv + kv) * dim;
        double dot = 0.0;
        for (uint32_t c = 0; c < dim; ++c) {
            dot += static_cast<double>(q[q_base + head * dim + c]) * keys[base + c];
        }
        scores[i] = dot;
        mx = std::max(mx, dot);
    }
    double sum = 0.0;
    for (uint32_t i = 0; i < nk; ++i) {
        scores[i] = std::exp(scores[i] - mx);
        sum += scores[i];
    }
    const double inv = 1.0 / sum;
    out.assign(dim, 0.0);
    for (uint32_t d = 0; d < dim; ++d) {
        double acc = 0.0;
        for (uint32_t i = 0; i < nk; ++i) {
            const uint32_t j = lo + i;
            const uint32_t row = ring > 0u ? j % ring : j;
            acc += scores[i] * inv * vals[v_base + (row * n_kv + kv) * dim + d];
        }
        out[d] = acc;
    }
}

bool test_attention_batch(Device& device) {
    std::printf("attention batch: rows, ring and causality against a double reference\n");
    std::mt19937 rng(99);
    const uint32_t n_kv = 1, n_head = 2, per = 2, dim = 8, window = 4, ring = 8;
    const uint32_t cap = ring;
    const uint32_t cache_k = cap * n_kv * dim;
    const uint32_t n_tokens = 4;
    const uint32_t first = 12;   // positions 12..15 of a ring of 8: the wrap is inside the batch

    std::vector<float> keys(cache_k, 0.0f), vals(cache_k, 0.0f);
    for (float& v : keys) v = uni(rng, -1.0f, 1.0f);
    for (float& v : vals) v = uni(rng, -1.0f, 1.0f);
    std::vector<float> q(n_tokens * n_head * dim, 0.0f);
    for (float& v : q) v = uni(rng, -0.5f, 0.5f);

    Buffer k_buffer = make_float_buffer(device, cache_k, keys);
    Buffer v_buffer = make_float_buffer(device, cache_k, vals);
    Buffer q_buffer = make_float_buffer(device, q.size(), q);
    std::vector<float> sentinels(n_tokens * n_head * dim + 8, kSentinel);
    Buffer out_buffer = make_float_buffer(device, sentinels.size(), sentinels);

    const strata::vk::Kernel kernel =
        device.create_kernel(attn_gemma4_batch_spv, sizeof(attn_gemma4_batch_spv) / sizeof(uint32_t), 4,
                             sizeof(uint32_t) * 10, {ring});
    bool ok = true;
    const auto run_batch = [&]() {
        for (uint32_t t = 0; t < n_tokens; ++t) {
            const uint32_t push[10] = {n_kv, dim, first + t, window, 0, 0, per, ring, t * n_head * dim,
                                       t * n_head * dim};
            device.dispatch(kernel, {&q_buffer, &k_buffer, &v_buffer, &out_buffer}, push, sizeof(push), n_head);
        }
        std::vector<float> got(sentinels.size(), 0.0f);
        out_buffer.download(got.data(), sizeof(float) * got.size());
        return got;
    };
    const std::vector<float> batch_out = run_batch();
    for (uint32_t t = 0; t < n_tokens; ++t) {
        for (uint32_t h = 0; h < n_head; ++h) {
            std::vector<double> want;
            attention_reference(q, t * n_head * dim, keys, vals, 0, 0, n_kv, dim, h, per, first + t, window, ring,
                                want);
            for (uint32_t d = 0; d < dim; ++d) {
                const double have = batch_out[t * n_head * dim + h * dim + d];
                if (!close(have, want[d])) {
                    std::printf("  token %u head %u d %u: %.9g, want %.9g\n", t, h, d, have, want[d]);
                    ok = false;
                }
            }
        }
    }
    for (size_t i = n_tokens * n_head * dim; i < sentinels.size(); ++i) {
        expect(batch_out[i] == kSentinel, "attention batch wrote past its last row");
    }

    // Causality, full layers: a query at pos must not read rows written at pos+1 or later.  A first run of one token
    // over a linear cache, then the same run with genuine keys and values at every later position replaced by 1e30:
    // byte-identical output or the kernel is reading ahead.
    {
        const uint32_t fcap = 24;
        std::vector<float> fk(fcap * n_kv * dim), fv(fcap * n_kv * dim);
        for (float& v : fk) v = uni(rng, -1.0f, 1.0f);
        for (float& v : fv) v = uni(rng, -1.0f, 1.0f);
        std::vector<float> fq(n_head * dim, 0.0f);
        for (float& v : fq) v = uni(rng, -0.5f, 0.5f);
        Buffer fkb = make_float_buffer(device, fk.size(), fk);
        Buffer fvb = make_float_buffer(device, fv.size(), fv);
        Buffer fqb = make_float_buffer(device, fq.size(), fq);
        Buffer fob = make_float_buffer(device, fq.size(), std::vector<float>(fq.size(), kSentinel));
        const uint32_t pos = 10;
        const auto run_full = [&](Buffer& kb, Buffer& vb) {
            const uint32_t push[10] = {n_kv, dim, pos, 0, 0, 0, per, 0, 0, 0};
            device.dispatch(kernel, {&fqb, &kb, &vb, &fob}, push, sizeof(push), n_head);
            std::vector<float> got(fq.size(), 0.0f);
            fob.download(got.data(), sizeof(float) * got.size());
            return got;
        };
        const std::vector<float> before = run_full(fkb, fvb);
        std::vector<float> fk2 = fk, fv2 = fv;
        for (uint32_t p = pos + 1; p < fcap; ++p) {
            for (uint32_t i = 0; i < n_kv * dim; ++i) {
                fk2[p * n_kv * dim + i] = 1e30f;
                fv2[p * n_kv * dim + i] = 1e30f;
            }
        }
        Buffer fkb2 = make_float_buffer(device, fk2.size(), fk2);
        Buffer fvb2 = make_float_buffer(device, fv2.size(), fv2);
        const std::vector<float> after = run_full(fkb2, fvb2);
        for (size_t i = 0; i < before.size(); ++i) {
            if (before[i] != after[i]) {
                std::printf("  full-layer causality: output %zu changed when positions after %u did\n", i, pos);
                ok = false;
                break;
            }
        }
    }

    // Causality, sliding window: a query at pos must not read a key outside [pos - window + 1 .. pos].  One token at
    // pos 15 with ring 8 reads rows 12..15 (positions 12..15); change the rows of positions 9..11 (outside its
    // window, inside another token's) and the output must not move.
    {
        std::vector<float> k2 = keys, v2 = vals;
        for (uint32_t p = 9; p <= 11; ++p) {
            const uint32_t row = p % ring;
            for (uint32_t i = 0; i < n_kv * dim; ++i) {
                k2[(row * n_kv + 0) * dim + i] = 1e30f;
                v2[(row * n_kv + 0) * dim + i] = 1e30f;
            }
        }
        Buffer k2b = make_float_buffer(device, k2.size(), k2);
        Buffer v2b = make_float_buffer(device, v2.size(), v2);
        Buffer single = make_float_buffer(device, n_head * dim, std::vector<float>(n_head * dim, kSentinel));
        {
            const uint32_t push[10] = {n_kv, dim, 15, window, 0, 0, per, ring, 3 * n_head * dim, 0};
            device.dispatch(kernel, {&q_buffer, &k2b, &v2b, &single}, push, sizeof(push), n_head);
        }
        std::vector<float> got(n_head * dim, 0.0f);
        single.download(got.data(), sizeof(float) * got.size());
        for (uint32_t h = 0; h < n_head; ++h) {
            for (uint32_t d = 0; d < dim; ++d) {
                const float ref = batch_out[3 * n_head * dim + h * dim + d];   // token 3 is position 15
                if (got[h * dim + d] != ref) {
                    std::printf("  SWA causality: head %u d %u moved when keys outside the window did\n", h, d);
                    ok = false;
                }
            }
        }
    }
    std::printf("  window %u, ring %u, tokens at %u..%u: rows, wrap and both causality checks %s\n", window, ring,
                first, first + n_tokens - 1, ok ? "passed" : "FAILED");
    return ok;
}

// ---- 3. the embedding rows -------------------------------------------------------------------------------------

bool test_embed_rows(Device& device) {
    std::printf("embed rows: per-token Q6_K rows at their output bases against a CPU decode\n");
    std::mt19937 rng(7);
    const uint32_t k = 512;
    const uint32_t rows = 3;
    const uint32_t block = k / 256 * 210;
    const float scale = std::sqrt(2816.0f);
    std::vector<uint8_t> table(static_cast<size_t>(rows) * block);
    for (uint32_t r = 0; r < rows; ++r) {
        std::vector<uint8_t> row;
        encode_weight_row(kQ6_K, k, rng, row);
        std::memcpy(table.data() + static_cast<size_t>(r) * block, row.data(), row.size());
    }
    Buffer weights = make_byte_buffer(device, table.size(), table);
    const uint32_t n_tokens = 3;
    const uint32_t out_floats = n_tokens * k + 5;
    Buffer out = make_float_buffer(device, out_floats, std::vector<float>(out_floats, kSentinel));
    const uint32_t spec = (static_cast<uint64_t>(k) / 256 * 210 + 3 + 3) / 4;
    const strata::vk::Kernel kernel =
        device.create_kernel(embed_q6k_rows_spv, sizeof(embed_q6k_rows_spv) / sizeof(uint32_t), 2,
                             sizeof(uint32_t) * 3 + sizeof(float), {spec});
    bool ok = true;
    for (uint32_t t = 0; t < n_tokens; ++t) {
        struct {
            uint32_t id;
            uint32_t n;
            uint32_t out_base;
            float scale;
        } push{t % rows, k, t * k, scale};
        device.dispatch(kernel, {&weights, &out}, &push, sizeof(push), 1);
    }
    std::vector<float> got(out_floats, 0.0f);
    out.download(got.data(), sizeof(float) * got.size());
    for (uint32_t t = 0; t < n_tokens; ++t) {
        std::vector<double> want;
        q6_k_row(table.data() + static_cast<size_t>(t % rows) * block, k, want);
        for (uint32_t i = 0; i < k; ++i) {
            if (!close(got[t * k + i], want[i] * scale)) {
                std::printf("  token %u value %u: %.9g, want %.9g\n", t, i, got[t * k + i], want[i] * scale);
                ok = false;
                break;
            }
        }
    }
    for (size_t i = n_tokens * k; i < out_floats; ++i) {
        expect(got[i] == kSentinel, "embed rows wrote past the last token's row");
    }
    std::printf("  %u rows of %u values, output bases %u..%u: %s\n", n_tokens, k, 0u, (n_tokens - 1) * k,
                ok ? "passed" : "FAILED");
    return ok;
}

// ---- 4. the router rows ----------------------------------------------------------------------------------------

bool test_router_rows(Device& device) {
    std::printf("router rows: a batch's picks against the single-row kernel\n");
    std::mt19937 rng(21);
    const uint32_t n_expert = 8, n_used = 2, n_tokens = 4;
    const float scale = 1.0f / std::sqrt(2816.0f);
    const float min_sum = 6.103515625e-05f;
    std::vector<float> logits(n_tokens * n_expert, 0.0f);
    for (float& v : logits) v = uni(rng, -6.0f, 6.0f);
    std::vector<float> escale(n_expert, 0.0f);
    for (float& v : escale) v = uni(rng, 0.5f, 2.0f);
    Buffer logits_b = make_float_buffer(device, logits.size(), logits);
    Buffer escale_b = make_float_buffer(device, escale.size(), escale);
    Buffer ids_batch = make_float_buffer(device, n_tokens * n_used);
    Buffer wts_batch = make_float_buffer(device, n_tokens * n_used);
    Buffer ids_single = make_float_buffer(device, n_used);
    Buffer wts_single = make_float_buffer(device, n_used);
    const strata::vk::Kernel rows_kernel =
        device.create_kernel(router_softmax_topk_rows_spv, sizeof(router_softmax_topk_rows_spv) / sizeof(uint32_t),
                             4, sizeof(uint32_t) * 4 + sizeof(float) * 2, {n_expert});
    const strata::vk::Kernel single_kernel =
        device.create_kernel(router_softmax_topk_spv, sizeof(router_softmax_topk_spv) / sizeof(uint32_t), 4,
                             sizeof(uint32_t) * 2 + sizeof(float) * 2, {n_expert});
    struct RowsPush {
        uint32_t n_expert, n_used, in_base, out_base;
        float scale, min_sum;
    } rows_push{n_expert, n_used, 0, 0, scale, min_sum};
    device.dispatch(rows_kernel, {&logits_b, &escale_b, &ids_batch, &wts_batch}, &rows_push, sizeof(rows_push),
                    n_tokens);
    std::vector<int32_t> ids_f(n_tokens * n_used);
    std::vector<float> wts_f(n_tokens * n_used);
    ids_batch.download(ids_f.data(), sizeof(int32_t) * ids_f.size());
    wts_batch.download(wts_f.data(), sizeof(float) * wts_f.size());

    // The single-row kernel has no input base, so it runs once a token over a one-row copy of its logits.  Its own
    // arithmetic and tie rule are checked in tests/gemma4_kernels_test.cpp; what is checked here is that the rows
    // variant puts every token's row at the right place with the same values.
    bool ok = true;
    for (uint32_t t = 0; t < n_tokens; ++t) {
        Buffer row = make_float_buffer(device, n_expert,
                                       std::vector<float>(logits.begin() + t * n_expert, logits.begin() + (t + 1) * n_expert));
        struct {
            uint32_t n_expert, n_used;
            float scale, min_sum;
        } push{n_expert, n_used, scale, min_sum};
        device.dispatch(single_kernel, {&row, &escale_b, &ids_single, &wts_single}, &push, sizeof(push), 1);
        std::vector<int32_t> ids_s(n_used);
        std::vector<float> wts_s(n_used);
        ids_single.download(ids_s.data(), sizeof(int32_t) * n_used);
        wts_single.download(wts_s.data(), sizeof(float) * n_used);
        for (uint32_t e = 0; e < n_used; ++e) {
            if (ids_f[t * n_used + e] != ids_s[e]) {
                std::printf("  token %u pick %u: %d, want %d\n", t, e, ids_f[t * n_used + e], ids_s[e]);
                ok = false;
            }
            if (!close(wts_f[t * n_used + e], wts_s[e], 1e-6)) {
                std::printf("  token %u weight %u: %.9g, want %.9g\n", t, e, wts_f[t * n_used + e], wts_s[e]);
                ok = false;
            }
        }
    }
    std::printf("  %u tokens x %u experts: %s\n", n_tokens, n_expert, ok ? "passed" : "FAILED");
    return ok;
}

// ---- 5. the rope's per-token bases -----------------------------------------------------------------------------

bool test_rope_batch(Device& device) {
    std::printf("rope batch: per-token projection bases and cache rows against the per-token kernel\n");
    std::mt19937 rng(5);
    const uint32_t n_head = 2, n_kv = 1, dim = 8, n_rot = 8, ring = 16, n_tokens = 4;
    const uint32_t hq = n_head * dim, kvl = n_kv * dim;
    const float eps = 1e-6f, base = 10000.0f;
    std::vector<float> q(n_tokens * hq), kraw(n_tokens * kvl), vraw(n_tokens * kvl);
    for (float& v : q) v = uni(rng, -1.0f, 1.0f);
    for (float& v : kraw) v = uni(rng, -1.0f, 1.0f);
    for (float& v : vraw) v = uni(rng, -1.0f, 1.0f);
    std::vector<float> q_norm(dim), k_norm(dim);
    for (float& v : q_norm) v = uni(rng, 0.5f, 1.5f);
    for (float& v : k_norm) v = uni(rng, 0.5f, 1.5f);
    const std::vector<float> dummy(16, 0.0f);
    Buffer qn = make_float_buffer(device, dim, q_norm);
    Buffer kn = make_float_buffer(device, dim, k_norm);
    Buffer factors = make_float_buffer(device, dummy.size(), dummy);
    const strata::vk::Kernel batch_kernel =
        device.create_kernel(qk_rope_batch_spv, sizeof(qk_rope_batch_spv) / sizeof(uint32_t), 8,
                             sizeof(uint32_t) * 13 + sizeof(float) * 2);
    const strata::vk::Kernel single_kernel =
        device.create_kernel(qk_rope_spv, sizeof(qk_rope_spv) / sizeof(uint32_t), 8,
                             sizeof(uint32_t) * 10 + sizeof(float) * 2);

    bool ok = true;
    // One batch of `n_tokens` positions from `first`, and every token compared against qk_rope.comp run at base 0
    // (whose formulas and ring writes tests/gemma4_attention_test.cpp checks independently).  A token's row is
    // `pos % ring`; every row some token maps to must be written, every other row must still hold the sentinel.  The
    // second case starts at 14, so positions 14, 15, 16 and 17 land on rows 14, 15, 0 and 1: a batch that wraps.
    const auto run_case = [&](uint32_t first, const char* label) {
        Buffer q_b = make_float_buffer(device, q.size(), q);
        Buffer k_b = make_float_buffer(device, kraw.size(), kraw);
        Buffer v_b = make_float_buffer(device, vraw.size(), vraw);
        Buffer keys = make_float_buffer(device, ring * kvl, std::vector<float>(ring * kvl, kSentinel));
        Buffer vals = make_float_buffer(device, ring * kvl, std::vector<float>(ring * kvl, kSentinel));
        for (uint32_t t = 0; t < n_tokens; ++t) {
            struct {
                uint32_t n_head, n_kv, dim, n_rot, pos, ring, k_base, v_base, has_factors, v_is_k;
                uint32_t q_base, kraw_base, vraw_base;
                float eps, rope_base;
            } push{n_head, n_kv, dim, n_rot, first + t, ring, 0, 0, 0, 0, t * hq, t * kvl, t * kvl, eps, base};
            device.dispatch(batch_kernel, {&q_b, &k_b, &v_b, &qn, &kn, &factors, &keys, &vals}, &push, sizeof(push),
                            n_head + 2 * n_kv);
        }
        std::vector<float> q_batch(q.size()), keys_batch(ring * kvl), vals_batch(ring * kvl);
        q_b.download(q_batch.data(), sizeof(float) * q_batch.size());
        keys.download(keys_batch.data(), sizeof(float) * keys_batch.size());
        vals.download(vals_batch.data(), sizeof(float) * vals_batch.size());

        bool case_ok = true;
        std::vector<bool> expected(ring, false);
        for (uint32_t t = 0; t < n_tokens; ++t) {
            const uint32_t pos = first + t;
            const uint32_t row = pos % ring;
            expected[row] = true;
            Buffer qs = make_float_buffer(device, hq, std::vector<float>(q.begin() + t * hq, q.begin() + (t + 1) * hq));
            Buffer ks = make_float_buffer(device, kvl, std::vector<float>(kraw.begin() + t * kvl,
                                                                          kraw.begin() + (t + 1) * kvl));
            Buffer vs = make_float_buffer(device, kvl, std::vector<float>(vraw.begin() + t * kvl,
                                                                          vraw.begin() + (t + 1) * kvl));
            Buffer sk = make_float_buffer(device, ring * kvl, std::vector<float>(ring * kvl, kSentinel));
            Buffer sv = make_float_buffer(device, ring * kvl, std::vector<float>(ring * kvl, kSentinel));
            struct {
                uint32_t n_head, n_kv, dim, n_rot, pos, ring, k_base, v_base, has_factors, v_is_k;
                float eps, rope_base;
            } push{n_head, n_kv, dim, n_rot, pos, ring, 0, 0, 0, 0, eps, base};
            device.dispatch(single_kernel, {&qs, &ks, &vs, &qn, &kn, &factors, &sk, &sv}, &push, sizeof(push),
                            n_head + 2 * n_kv);
            std::vector<float> q_single(hq);
            qs.download(q_single.data(), sizeof(float) * hq);
            std::vector<float> skv(ring * kvl), svv(ring * kvl);
            sk.download(skv.data(), sizeof(float) * skv.size());
            sv.download(svv.data(), sizeof(float) * svv.size());
            for (uint32_t i = 0; i < hq; ++i) {
                if (!close(q_batch[t * hq + i], q_single[i], 1e-6)) {
                    std::printf("  %s: token %u (pos %u) Q %u: %.9g, want %.9g\n", label, t, pos, i,
                                q_batch[t * hq + i], q_single[i]);
                    case_ok = false;
                    break;
                }
            }
            for (uint32_t i = 0; i < kvl; ++i) {
                if (!close(keys_batch[row * kvl + i], skv[row * kvl + i], 1e-6) ||
                    !close(vals_batch[row * kvl + i], svv[row * kvl + i], 1e-6)) {
                    std::printf("  %s: token %u (pos %u) cache row %u differs at %u\n", label, t, pos, row, i);
                    case_ok = false;
                    break;
                }
            }
        }
        for (uint32_t row = 0; row < ring; ++row) {
            for (uint32_t i = 0; i < kvl; ++i) {
                const bool sentinel = keys_batch[row * kvl + i] == kSentinel && vals_batch[row * kvl + i] == kSentinel;
                if (expected[row] == sentinel) {
                    std::printf("  %s: row %u is %s\n", label, row,
                                expected[row] ? "still the sentinel, a token should have written it"
                                              : "written, no token's position maps to it");
                    case_ok = false;
                    break;
                }
            }
        }
        std::printf("  %s: positions %u..%u, rows", label, first, first + n_tokens - 1);
        for (uint32_t t = 0; t < n_tokens; ++t) std::printf(" %u", (first + t) % ring);
        std::printf(": %s\n", case_ok ? "passed" : "FAILED");
        return case_ok;
    };
    ok = run_case(5, "below the ring") && ok;
    ok = run_case(14, "across the ring's wrap") && ok;
    return ok;
}


// ---- 6. the grouped MoE's row shaders -------------------------------------------------------------------------

// gather_rows.comp, scatter_rows.comp, geglu_mul_rows.comp and moe_sum_rows.comp against CPU references of their
// formulas: a token table with duplicates, a place permutation, a GeGLU run at a base, and the weighted sum in each
// token's own top-k order after the scatter.
bool test_moe_row_shaders(Device& device) {
    std::printf("grouped MoE rows: gather, scatter, a GeGLU run and the weighted sum against CPU references\n");
    std::mt19937 rng(4321);
    bool ok = true;
    const uint32_t n = 7;      // values a row, odd on purpose
    const uint32_t rows = 5;

    // gather_rows.comp: out[out_base + row * n + i] = x[x_base + tok[row] * x_stride + i], tok with a duplicate.
    {
        const uint32_t stride = n + 2, x_base = 3, out_base = 2;
        const uint32_t x_floats = x_base + 4 * stride + n;
        std::vector<float> x(x_floats, 0.0f);
        for (float& v : x) v = uni(rng, -1.0f, 1.0f);
        const std::vector<int32_t> tok = {3, 0, 3, 1, 4};
        const uint32_t out_floats = out_base + rows * n + 3;
        Buffer xb = make_float_buffer(device, x_floats, x);
        Buffer tb = make_int_buffer(device, rows, tok);
        Buffer out = make_float_buffer(device, out_floats, std::vector<float>(out_floats, kSentinel));
        struct {
            uint32_t n, x_stride, rows, x_base, out_base;
        } push{n, stride, rows, x_base, out_base};
        const strata::vk::Kernel kernel =
            device.create_kernel(gather_rows_spv, sizeof(gather_rows_spv) / sizeof(uint32_t), 3, sizeof(push));
        device.dispatch(kernel, {&xb, &tb, &out}, &push, sizeof(push), rows);
        std::vector<float> got(out_floats, 0.0f);
        out.download(got.data(), sizeof(float) * got.size());
        bool case_ok = true;
        for (uint32_t row = 0; row < rows; ++row) {
            for (uint32_t i = 0; i < n; ++i) {
                const float want = x[x_base + static_cast<uint32_t>(tok[row]) * stride + i];
                if (got[out_base + row * n + i] != want) {
                    std::printf("  gather row %u value %u: %.9g, want %.9g\n", row, i, got[out_base + row * n + i],
                                want);
                    case_ok = false;
                }
            }
        }
        for (uint32_t i = 0; i < out_base; ++i) case_ok = case_ok && got[i] == kSentinel;
        for (uint32_t i = out_base + rows * n; i < out_floats; ++i) case_ok = case_ok && got[i] == kSentinel;
        ok = case_ok && ok;
        std::printf("  gather: %u rows from a token table with a duplicate: %s\n", rows,
                    case_ok ? "passed" : "FAILED");
    }

    // scatter_rows.comp: dst[dst_base + place[row] * n + i] = src[src_base + row * n + i], place a permutation.
    {
        const uint32_t src_base = 2, dst_base = 1;
        const uint32_t src_floats = src_base + rows * n + 2;
        const uint32_t dst_floats = dst_base + rows * n + 2;
        std::vector<float> src(src_floats, 0.0f);
        for (float& v : src) v = uni(rng, -1.0f, 1.0f);
        const std::vector<int32_t> place = {4, 0, 3, 1, 2};
        Buffer sb = make_float_buffer(device, src_floats, src);
        Buffer pb = make_int_buffer(device, rows, place);
        Buffer dst = make_float_buffer(device, dst_floats, std::vector<float>(dst_floats, kSentinel));
        struct {
            uint32_t n, rows, src_base, dst_base;
        } push{n, rows, src_base, dst_base};
        const strata::vk::Kernel kernel =
            device.create_kernel(scatter_rows_spv, sizeof(scatter_rows_spv) / sizeof(uint32_t), 3, sizeof(push));
        device.dispatch(kernel, {&sb, &pb, &dst}, &push, sizeof(push), rows);
        std::vector<float> got(dst_floats, 0.0f);
        dst.download(got.data(), sizeof(float) * got.size());
        bool case_ok = true;
        for (uint32_t row = 0; row < rows; ++row) {
            for (uint32_t i = 0; i < n; ++i) {
                const float want = src[src_base + row * n + i];
                if (got[dst_base + static_cast<uint32_t>(place[row]) * n + i] != want) {
                    std::printf("  scatter row %u (place %d) value %u: %.9g, want %.9g\n", row, place[row], i,
                                got[dst_base + static_cast<uint32_t>(place[row]) * n + i], want);
                    case_ok = false;
                }
            }
        }
        for (uint32_t i = 0; i < dst_base; ++i) case_ok = case_ok && got[i] == kSentinel;
        for (uint32_t i = dst_base + rows * n; i < dst_floats; ++i) case_ok = case_ok && got[i] == kSentinel;
        ok = case_ok && ok;
        std::printf("  scatter: %u rows to a place permutation: %s\n", rows, case_ok ? "passed" : "FAILED");
    }

    // geglu_mul_rows.comp over a run at a base: gelu_tanh(gate) * up, the sentinels outside untouched.
    {
        const uint32_t run = 1000, base = 7, total = base + run + 5;
        std::vector<float> gate(total, 0.0f), up(total, 0.0f);
        for (float& v : gate) v = uni(rng, -40.0f, 40.0f);
        for (float& v : up) v = uni(rng, -2.0f, 2.0f);
        Buffer gb = make_float_buffer(device, total, gate);
        Buffer ub = make_float_buffer(device, total, up);
        Buffer out = make_float_buffer(device, total, std::vector<float>(total, kSentinel));
        struct {
            uint32_t n, base;
        } push{run, base};
        const strata::vk::Kernel kernel =
            device.create_kernel(geglu_mul_rows_spv, sizeof(geglu_mul_rows_spv) / sizeof(uint32_t), 3, sizeof(push));
        device.dispatch(kernel, {&gb, &ub, &out}, &push, sizeof(push), (run + 255) / 256);
        std::vector<float> got(total, 0.0f);
        out.download(got.data(), sizeof(float) * got.size());
        bool case_ok = true;
        double worst = 0.0;
        for (uint32_t i = 0; i < run; ++i) {
            const double g = gate[base + i];
            const double want = 0.5 * g * (1.0 + std::tanh(0.7978845608028654 * (g + 0.044715 * g * g * g))) *
                                static_cast<double>(up[base + i]);
            const double have = got[base + i];
            worst = std::max(worst, std::fabs(have - want) / std::max(1.0, std::fabs(want)));
            if (!close(have, want)) case_ok = false;
        }
        for (uint32_t i = 0; i < base; ++i) case_ok = case_ok && got[i] == kSentinel;
        for (uint32_t i = base + run; i < total; ++i) case_ok = case_ok && got[i] == kSentinel;
        ok = case_ok && ok;
        std::printf("  GeGLU run: %u values at base %u, worst relative error %.2e: %s\n", run, base, worst,
                    case_ok ? "passed" : "FAILED");
    }

    // moe_sum_rows.comp, after a scatter of compact down outputs into each token's own slots: the weighted sum must
    // run in the token's original top-k order, i.e. over place order, not expert order.
    {
        const uint32_t tokens = 3, n_used = 4, n_embd = 9;
        const uint32_t rr = tokens * n_used;
        std::vector<float> compact(rr * n_embd, 0.0f), weights(tokens * n_used, 0.0f);
        for (float& v : compact) v = uni(rng, -1.0f, 1.0f);
        for (float& v : weights) v = uni(rng, -1.0f, 1.0f);
        // A permutation whose expert-sorted rows are not in top-k order: place = the original slot.
        std::vector<int32_t> place(rr, 0);
        for (uint32_t t = 0; t < tokens; ++t) {
            for (uint32_t k = 0; k < n_used; ++k) place[(t * n_used + (n_used - 1 - k)) % rr] = static_cast<int32_t>(t * n_used + k);
        }
        Buffer sb = make_float_buffer(device, compact.size(), compact);
        Buffer pb = make_int_buffer(device, rr, place);
        Buffer eyb = make_float_buffer(device, rr * n_embd, std::vector<float>(rr * n_embd, kSentinel));
        struct {
            uint32_t n, rows, src_base, dst_base;
        } scatter_push{n_embd, rr, 0, 0};
        const strata::vk::Kernel scatter_kernel =
            device.create_kernel(scatter_rows_spv, sizeof(scatter_rows_spv) / sizeof(uint32_t), 3, sizeof(scatter_push));
        device.dispatch(scatter_kernel, {&sb, &pb, &eyb}, &scatter_push, sizeof(scatter_push), rr);

        Buffer wb = make_float_buffer(device, weights.size(), weights);
        Buffer fob = make_float_buffer(device, tokens * n_embd, std::vector<float>(tokens * n_embd, kSentinel));
        struct {
            uint32_t n, n_used, rows;
        } sum_push{n_embd, n_used, tokens};
        const strata::vk::Kernel sum_kernel =
            device.create_kernel(moe_sum_rows_spv, sizeof(moe_sum_rows_spv) / sizeof(uint32_t), 3, sizeof(sum_push));
        device.dispatch(sum_kernel, {&eyb, &wb, &fob}, &sum_push, sizeof(sum_push), (n_embd + 255) / 256, tokens);
        std::vector<float> got(tokens * n_embd, 0.0f);
        fob.download(got.data(), sizeof(float) * got.size());
        std::vector<float> placed(rr * n_embd, 0.0f);
        for (uint32_t row = 0; row < rr; ++row) {
            for (uint32_t i = 0; i < n_embd; ++i) {
                placed[static_cast<size_t>(place[row]) * n_embd + i] = compact[row * n_embd + i];
            }
        }
        bool case_ok = true;
        for (uint32_t t = 0; t < tokens; ++t) {
            for (uint32_t i = 0; i < n_embd; ++i) {
                double want = 0.0;
                for (uint32_t k = 0; k < n_used; ++k) {
                    want += static_cast<double>(weights[t * n_used + k]) *
                            placed[static_cast<size_t>(t * n_used + k) * n_embd + i];
                }
                if (!close(got[t * n_embd + i], want)) {
                    std::printf("  weighted sum token %u value %u: %.9g, want %.9g\n", t, i, got[t * n_embd + i],
                                want);
                    case_ok = false;
                }
            }
        }
        ok = case_ok && ok;
        std::printf("  weighted sum: %u tokens x %u experts in top-k order: %s\n", tokens, n_used,
                    case_ok ? "passed" : "FAILED");
    }
    return ok;
}

// ---- 7. the blocked attention ---------------------------------------------------------------------------------

// attn_batch.comp against the per-token attn_gemma4_batch.comp on the same Q and the same cache, for both layer
// shapes, for token blocks of 1..16 (partial and full blocks), at positions before, at and after the window, across
// the ring's wrap, and with the block split at the wrap; then the mask: a full-layer query reads no row after its own,
// and a sliding-window query reads no row below its window, checked by changing such a row and watching the output.
bool test_attn_blocked(Device& device) {
    std::printf("blocked attention: the chunk kernel against the per-token kernel, masks and the ring's wrap\n");
    std::mt19937 rng(2025);
    bool ok = true;
    struct Shape {
        const char* name;
        uint32_t n_kv, dim, n_head, per, window, ring, cap;
    };
    const Shape shapes[] = {
        {"swa dim 256 window 12 ring 24", 8, 256, 16, 2, 12, 24, 24},
        {"full dim 512", 2, 512, 16, 8, 0, 0, 112},
    };
    const uint32_t block_tokens = 8;   // attn_batch.comp's T, the model's kAttnBlockTokens
    struct TokPush {
        uint32_t n_kv, dim, pos, window, k_base, v_base, per, ring, q_base, out_base;
    };
    struct BlkPush {
        uint32_t n_kv, dim, n_head, per, pos0, n_tokens, window, ring, block_tokens, whole = 0, whole_end = 0;
    };
    struct Case {
        uint32_t pos0, n;
    };
    const Case swa_cases[] = {{0, 1}, {0, 3}, {10, 5}, {10, 8}, {18, 8}, {20, 8}, {20, 9}, {12, 16}};
    const Case full_cases[] = {{0, 1}, {0, 3}, {0, 8}, {0, 9}, {60, 8}, {100, 8}, {104, 8}};

    for (const Shape& shape : shapes) {
        const bool swa = shape.window != 0;
        const Case* cases = swa ? swa_cases : full_cases;
        const size_t n_cases = swa ? sizeof(swa_cases) / sizeof(swa_cases[0])
                                   : sizeof(full_cases) / sizeof(full_cases[0]);
        const uint32_t n_max = 16;
        const uint32_t hq = shape.n_head * shape.dim;
        const uint32_t kvl = shape.n_kv * shape.dim;
        std::vector<float> q(static_cast<size_t>(n_max) * hq), keys(static_cast<size_t>(shape.cap) * kvl),
            vals(static_cast<size_t>(shape.cap) * kvl);
        for (float& v : q) v = uni(rng, -0.5f, 0.5f);
        for (float& v : keys) v = uni(rng, -1.0f, 1.0f);
        for (float& v : vals) v = uni(rng, -1.0f, 1.0f);
        Buffer qb = make_float_buffer(device, q.size(), q);
        Buffer kb = make_float_buffer(device, keys.size(), keys);
        Buffer vb = make_float_buffer(device, vals.size(), vals);
        const strata::vk::Kernel tok_kernel =
            device.create_kernel(attn_gemma4_batch_spv, sizeof(attn_gemma4_batch_spv) / sizeof(uint32_t), 4,
                                 sizeof(TokPush), {swa ? shape.ring : shape.cap});
        const strata::vk::Kernel blk_kernel =
            device.create_kernel(attn_batch_spv, sizeof(attn_batch_spv) / sizeof(uint32_t), 4, sizeof(BlkPush),
                                 {shape.dim});
        double worst = 0.0;
        const char* worst_case = "";
        for (size_t ci = 0; ci < n_cases; ++ci) {
            const uint32_t pos0 = cases[ci].pos0, n = cases[ci].n;
            Buffer out_tok = make_float_buffer(device, static_cast<size_t>(n) * hq,
                                               std::vector<float>(static_cast<size_t>(n) * hq, kSentinel));
            Buffer out_blk = make_float_buffer(device, static_cast<size_t>(n) * hq,
                                               std::vector<float>(static_cast<size_t>(n) * hq, kSentinel));
            for (uint32_t t = 0; t < n; ++t) {
                const TokPush push{shape.n_kv, shape.dim, pos0 + t, shape.window, 0, 0, shape.per, shape.ring,
                                   t * hq, t * hq};
                device.dispatch(tok_kernel, {&qb, &kb, &vb, &out_tok}, &push, sizeof(push), shape.n_head);
            }
            const BlkPush push{shape.n_kv, shape.dim, shape.n_head, shape.per, pos0, n, shape.window, shape.ring,
                               block_tokens};
            const uint32_t blocks = (n + block_tokens - 1) / block_tokens;
            device.dispatch(blk_kernel, {&qb, &kb, &vb, &out_blk}, &push, sizeof(push), shape.n_head, blocks);
            std::vector<float> tok(static_cast<size_t>(n) * hq), blk(static_cast<size_t>(n) * hq);
            out_tok.download(tok.data(), sizeof(float) * tok.size());
            out_blk.download(blk.data(), sizeof(float) * blk.size());
            for (uint32_t t = 0; t < n; ++t) {
                for (uint32_t i = 0; i < hq; ++i) {
                    const double want = tok[t * hq + i];
                    const double have = blk[t * hq + i];
                    const double rel = std::fabs(have - want) / std::max(1.0, std::fabs(want));
                    if (rel > worst) {
                        worst = rel;
                        worst_case = shape.name;
                    }
                    if (!close(have, want, 1e-4)) {
                        std::printf("  %s: case pos0 %u n %u, token %u value %u: %.9g, per-token %.9g\n", shape.name,
                                    pos0, n, t, i, have, want);
                        ok = false;
                        break;
                    }
                }
            }
        }
        std::printf("  %-30s %zu cases, %zu..%zu tokens: worst relative error vs the per-token kernel %.2e (%s)\n",
                    shape.name, n_cases, static_cast<size_t>(1), static_cast<size_t>(16), worst, worst_case);

        // Mask, full layers: a query reads no row written after its own position.  Token 0 of the batch sits at pos0
        // and the block's union runs to the batch's last position, so rows pos0+1 .. pos0+n-1 are inside the block the
        // kernel walks and outside token 0's own rows: setting them to 1e30 must leave token 0's output byte-identical.
        // Rows past the batch's last position would prove nothing - the union never reaches them - which is why this
        // uses the rows of the batch's later tokens.
        if (!swa) {
            const uint32_t pos0 = 60, n = 8;
            Buffer out_a = make_float_buffer(device, static_cast<size_t>(n) * hq,
                                             std::vector<float>(static_cast<size_t>(n) * hq, kSentinel));
            Buffer out_b = make_float_buffer(device, static_cast<size_t>(n) * hq,
                                             std::vector<float>(static_cast<size_t>(n) * hq, kSentinel));
            const BlkPush push{shape.n_kv, shape.dim, shape.n_head, shape.per, pos0, n, 0, 0, block_tokens};
            const uint32_t blocks = (n + block_tokens - 1) / block_tokens;
            device.dispatch(blk_kernel, {&qb, &kb, &vb, &out_a}, &push, sizeof(push), shape.n_head, blocks);
            std::vector<float> keys_junk = keys;
            for (uint32_t row = pos0 + 1; row < pos0 + n; ++row) {
                for (uint32_t i = 0; i < kvl; ++i) keys_junk[static_cast<size_t>(row) * kvl + i] = 1e30f;
            }
            Buffer kb2 = make_float_buffer(device, keys_junk.size(), keys_junk);
            device.dispatch(blk_kernel, {&qb, &kb2, &vb, &out_b}, &push, sizeof(push), shape.n_head, blocks);
            std::vector<float> a(static_cast<size_t>(n) * hq), b(static_cast<size_t>(n) * hq);
            out_a.download(a.data(), sizeof(float) * a.size());
            out_b.download(b.data(), sizeof(float) * b.size());
            bool same = true;
            for (uint32_t i = 0; i < hq; ++i) same = same && a[i] == b[i];   // token 0's own row only
            expect(same, "a full-layer blocked query read a row written after it");
            std::printf("  full-layer causality: token 0 (pos %u) unchanged when its block's later rows %u..%u are 1e30\n",
                        pos0, pos0 + 1, pos0 + n - 1);
        }

        // Mask, sliding window: a query reads no row below its window.  Token 27 has lo 16 with this window; the rows
        // of positions 9..15 are below it (and inside token 20's window), so changing them must leave token 27 alone.
        if (swa) {
            const uint32_t pos0 = 20, n = 8;
            Buffer out_a = make_float_buffer(device, static_cast<size_t>(n) * hq,
                                             std::vector<float>(static_cast<size_t>(n) * hq, kSentinel));
            Buffer out_b = make_float_buffer(device, static_cast<size_t>(n) * hq,
                                             std::vector<float>(static_cast<size_t>(n) * hq, kSentinel));
            const BlkPush push{shape.n_kv, shape.dim, shape.n_head, shape.per, pos0, n, shape.window, shape.ring,
                               block_tokens};
            const uint32_t blocks = (n + block_tokens - 1) / block_tokens;
            device.dispatch(blk_kernel, {&qb, &kb, &vb, &out_a}, &push, sizeof(push), shape.n_head, blocks);
            std::vector<float> keys_junk = keys;
            for (uint32_t pos = 9; pos <= 15; ++pos) {
                const uint32_t row = pos % shape.ring;
                for (uint32_t i = 0; i < kvl; ++i) keys_junk[static_cast<size_t>(row) * kvl + i] = 1e30f;
            }
            Buffer kb2 = make_float_buffer(device, keys_junk.size(), keys_junk);
            device.dispatch(blk_kernel, {&qb, &kb2, &vb, &out_b}, &push, sizeof(push), shape.n_head, blocks);
            std::vector<float> a(static_cast<size_t>(n) * hq), b(static_cast<size_t>(n) * hq);
            out_a.download(a.data(), sizeof(float) * a.size());
            out_b.download(b.data(), sizeof(float) * b.size());
            bool same = true;
            for (uint32_t i = 0; i < hq; ++i) same = same && a[7 * hq + i] == b[7 * hq + i];
            expect(same, "a sliding-window blocked query read a row below its window");
            std::printf("  SWA window: token 27 (lo 16) unchanged when rows 9..15 are 1e30\n");
        }
    }
    return ok;
}

// ---- 8. the fp16 KV cache --------------------------------------------------------------------------------------

// IEEE round-to-nearest-even fp32 -> fp16, the conversion packHalf2x16 performs, so the packed write can be compared
// bit for bit.  Validated against known patterns below before it is used.
uint16_t f2h_rn(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t abs = bits & 0x7FFFFFFFu;
    if (abs >= 0x7F800000u) {   // infinity or NaN
        return static_cast<uint16_t>(sign | 0x7C00u | (abs > 0x7F800000u ? 0x200u : 0u));
    }
    const int32_t exp = static_cast<int32_t>(abs >> 23) - 127;
    const uint32_t mant = abs & 0x7FFFFFu;
    if (exp > 15) {
        return static_cast<uint16_t>(sign | 0x7C00u);   // overflow
    }
    if (exp >= -14) {   // normal: ten mantissa bits, nearest even
        uint32_t half_exp = static_cast<uint32_t>(exp + 15);
        uint32_t half_mant = mant >> 13;
        const uint32_t rest = mant & 0x1FFFu;
        if (rest > 0x1000u || (rest == 0x1000u && (half_mant & 1u) != 0u)) {
            ++half_mant;
            if (half_mant == 0x400u) {
                half_mant = 0;
                ++half_exp;
                if (half_exp >= 31u) return static_cast<uint16_t>(sign | 0x7C00u);
            }
        }
        return static_cast<uint16_t>(sign | (half_exp << 10) | half_mant);
    }
    // Subnormal: the half's integer is the value over 2^-24, i.e. the 24-bit mantissa dropped by -exp-1 bits.
    const int drop = -exp - 1;
    if (drop > 24) {
        return static_cast<uint16_t>(sign);
    }
    const uint32_t full = mant | 0x800000u;
    uint32_t half = full >> drop;
    const uint32_t rest = full & ((1u << drop) - 1u);
    const uint32_t halfway = 1u << (drop - 1);
    if (rest > halfway || (rest == halfway && (half & 1u) != 0u)) ++half;
    return static_cast<uint16_t>(sign | half);
}

// The spacing of fp16 at |v|, and whether a stored half is within one of it.  packHalf2x16 rounds to nearest even on
// most drivers and truncates toward zero on RADV/Polaris (measured), so one ulp is the bound for a write; zero must
// stay zero; a wrong index would be a whole neighbor's value away.
double fp16_ulp(float value) {
    const double a = std::fabs(static_cast<double>(value));
    return a < 6.103515625e-05 ? 5.960464477539063e-08
                               : std::ldexp(1.0, static_cast<int>(std::floor(std::log2(a))) - 10);
}

bool stored_half_ok(float value, uint16_t half) {
    if (value == 0.0f) return (half & 0x7FFFu) == 0u;
    return std::fabs(static_cast<double>(h2f(half)) - static_cast<double>(value)) <= fp16_ulp(value);
}

// W2: the fp16 KV cache.  Three things: the conversion itself over a magnitude sweep, the packed writes (the serial
// and batch qk_rope fp16 writers against their fp32 twins over the same inputs, the halves unpacked and compared with
// the fp16 rounding of the fp32 cache), and every reader (serial, per-token batch and blocked) against the fp32 reader
// on a cache holding the fp16-rounded values, which must agree to fp32 reordering and not to an indexing bug.
bool test_kv_fp16(Device& device) {
    std::printf("fp16 KV: the conversion sweep, the packed write, and the serial/batch/blocked readers\n");
    std::mt19937 rng(90210);
    bool ok = true;

    // 1. The conversion.  Known patterns first (the helper itself), then a magnitude sweep whose worst error must be
    // at most half an fp16 ulp: the only error fp16 storage can introduce.
    struct Known {
        float value;
        uint16_t half;
    };
    const Known known[] = {
        {0.0f, 0x0000u},         {-0.0f, 0x8000u},           {1.0f, 0x3C00u},          {-2.0f, 0xC000u},
        {0.5f, 0x3800u},         {65504.0f, 0x7BFFu},        {6.103515625e-05f, 0x0400u},
        {5.960464477539063e-08f, 0x0001u},                  {2.9802322387695312e-08f, 0x0000u},
        {8.940696716308594e-08f, 0x0002u},
    };
    bool conv = true;
    for (const Known& k : known) conv = conv && f2h_rn(k.value) == k.half;
    expect(conv, "the fp16 conversion helper does not match the known bit patterns");
    const float sweep[] = {0.0f, -0.0f, 5.960464477539063e-08f, -5.960464477539063e-08f, 1.1920928955078125e-07f,
                           6.103515625e-05f, -6.103515625e-05f, 0.5f, -0.5f, 1.0f, -1.0f, 2048.0f, -2048.0f,
                           12345.0f, 65504.0f, -65504.0f, 3.0517578125e-05f, 0.3333333432674408f};
    double worst = 0.0;
    for (const float v : sweep) {
        const double q = h2f(f2h_rn(v));
        double half_ulp = 0.0;
        if (v != 0.0f) {
            const double a = std::fabs(static_cast<double>(v));
            half_ulp = a < 6.103515625e-05 ? 5.960464477539063e-08 / 2.0
                                           : std::ldexp(1.0, static_cast<int>(std::floor(std::log2(a))) - 11);
        }
        const double err = std::fabs(q - static_cast<double>(v));
        worst = std::max(worst, half_ulp > 0.0 ? err / half_ulp : err);
        if (err > half_ulp) {
            std::printf("  conversion: %.9g stored as %.9g, error %.3g above the half-ulp bound %.3g\n", v, q, err,
                        half_ulp);
            ok = false;
        }
    }
    std::printf("  conversion: %zu known patterns, %zu sweep values, worst error %.2f of a half ulp\n",
                sizeof(known) / sizeof(known[0]), sizeof(sweep) / sizeof(sweep[0]), worst);

    // 2. The packed write.  The same token rows through the fp32 and the fp16 writer; the fp16 cache's halves must be
    // the fp16 rounding of the fp32 cache's values, and rows neither wrote stay at their sentinel.
    const float fp32_sentinel = kSentinel;
    const uint32_t fp16_sentinel = 0x7E5A7E5Au;
    struct RopeShape {
        const char* name;
        uint32_t n_head, n_kv, dim, n_rot, ring, n_tokens, first;
    };
    const RopeShape ropes[] = {
        {"dim 8, ring 16, four tokens across the wrap", 2, 1, 8, 8, 16, 4, 14},
        {"dim 512, ring 8, two tokens", 1, 1, 512, 512, 8, 2, 5},
    };
    for (const RopeShape& shape : ropes) {
        const uint32_t hq = shape.n_head * shape.dim, kvl = shape.n_kv * shape.dim;
        const uint32_t cache = shape.ring * kvl;
        std::vector<float> q(static_cast<size_t>(shape.n_tokens) * hq), kraw(static_cast<size_t>(shape.n_tokens) * kvl),
            vraw(static_cast<size_t>(shape.n_tokens) * kvl), q_norm(shape.dim), k_norm(shape.dim);
        for (float& v : q) v = uni(rng, -1.0f, 1.0f);
        for (float& v : kraw) v = uni(rng, -1.0f, 1.0f);
        for (float& v : vraw) v = uni(rng, -1.0f, 1.0f);
        for (float& v : q_norm) v = uni(rng, 0.5f, 1.5f);
        for (float& v : k_norm) v = uni(rng, 0.5f, 1.5f);
        const std::vector<float> dummy(16, 0.0f);
        Buffer qf = make_float_buffer(device, q.size(), q), qh = make_float_buffer(device, q.size(), q);
        Buffer kf = make_float_buffer(device, kraw.size(), kraw), vf = make_float_buffer(device, vraw.size(), vraw);
        Buffer qn = make_float_buffer(device, shape.dim, q_norm), kn = make_float_buffer(device, shape.dim, k_norm);
        Buffer fac = make_float_buffer(device, dummy.size(), dummy);
        Buffer k32 = make_float_buffer(device, cache, std::vector<float>(cache, fp32_sentinel));
        Buffer v32 = make_float_buffer(device, cache, std::vector<float>(cache, fp32_sentinel));
        Buffer k16 = make_float_buffer(device, cache / 2, std::vector<float>(cache / 2, 0.0f));
        Buffer v16 = make_float_buffer(device, cache / 2, std::vector<float>(cache / 2, 0.0f));
        {
            std::vector<uint32_t> fill(cache / 2, fp16_sentinel);
            k16.upload(fill.data(), sizeof(uint32_t) * fill.size());
            v16.upload(fill.data(), sizeof(uint32_t) * fill.size());
        }
        const strata::vk::Kernel rope32 = device.create_kernel(qk_rope_batch_spv,
                                                               sizeof(qk_rope_batch_spv) / sizeof(uint32_t), 8,
                                                               sizeof(uint32_t) * 13 + sizeof(float) * 2);
        const strata::vk::Kernel rope16 = device.create_kernel(qk_rope_batch_fp16_spv,
                                                               sizeof(qk_rope_batch_fp16_spv) / sizeof(uint32_t), 8,
                                                               sizeof(uint32_t) * 13 + sizeof(float) * 2);
        struct RopePush {
            uint32_t n_head, n_kv, dim, n_rot, pos, ring, k_base, v_base, has_factors, v_is_k;
            uint32_t q_base, kraw_base, vraw_base;
            float eps, rope_base;
        };
        for (uint32_t t = 0; t < shape.n_tokens; ++t) {
            const RopePush push{shape.n_head, shape.n_kv, shape.dim, shape.n_rot, shape.first + t, shape.ring, 0, 0,
                                0, 0, t * hq, t * kvl, t * kvl, 1e-6f, 10000.0f};
            device.dispatch(rope32, {&qf, &kf, &vf, &qn, &kn, &fac, &k32, &v32}, &push, sizeof(push),
                            shape.n_head + 2 * shape.n_kv);
            device.dispatch(rope16, {&qh, &kf, &vf, &qn, &kn, &fac, &k16, &v16}, &push, sizeof(push),
                            shape.n_head + 2 * shape.n_kv);
        }
        std::vector<float> keys32(cache), vals32(cache);
        std::vector<uint32_t> keys16(cache / 2), vals16(cache / 2);
        k32.download(keys32.data(), sizeof(float) * cache);
        v32.download(vals32.data(), sizeof(float) * cache);
        k16.download(keys16.data(), sizeof(uint32_t) * (cache / 2));
        v16.download(vals16.data(), sizeof(uint32_t) * (cache / 2));
        bool case_ok = true;
        for (uint32_t t = 0; t < shape.n_tokens; ++t) {
            const uint32_t row = (shape.first + t) % shape.ring;
            for (uint32_t i = 0; i < kvl; ++i) {
                const uint32_t word = (row * kvl + i) >> 1u;
                const uint16_t have_k = static_cast<uint16_t>((i & 1u) != 0u ? (keys16[word] >> 16)
                                                                             : (keys16[word] & 0xFFFFu));
                const uint16_t have_v = static_cast<uint16_t>((i & 1u) != 0u ? (vals16[word] >> 16)
                                                                             : (vals16[word] & 0xFFFFu));
                const float k32_value = keys32[row * kvl + i];
                const float v32_value = vals32[row * kvl + i];
                if (!stored_half_ok(k32_value, have_k)) {
                    std::printf("  %s: token %u (row %u) value %u: K %04x from %.9g\n", shape.name, t, row, i, have_k,
                                k32_value);
                    case_ok = false;
                    break;
                }
                if (!stored_half_ok(v32_value, have_v)) {
                    std::printf("  %s: token %u (row %u) value %u: V %04x from %.9g\n", shape.name, t, row, i, have_v,
                                v32_value);
                    case_ok = false;
                    break;
                }
            }
        }
        for (uint32_t row = 0; row < shape.ring; ++row) {
            bool written = false;
            for (uint32_t t = 0; t < shape.n_tokens; ++t) written = written || (shape.first + t) % shape.ring == row;
            if (written) continue;
            for (uint32_t i = 0; i < kvl; ++i) {
                const uint32_t word = (row * kvl + i) >> 1u;
                if ((i & 1u) == 0u) {
                    case_ok = case_ok && keys16[word] == fp16_sentinel && vals16[word] == fp16_sentinel;
                }
                case_ok = case_ok && keys32[row * kvl + i] == fp32_sentinel && vals32[row * kvl + i] == fp32_sentinel;
            }
        }
        ok = case_ok && ok;
        std::printf("  packed write, %s: halves within one fp16 ulp of the fp32 cache, untouched rows sentinel: %s\n",
                    shape.name, case_ok ? "passed" : "FAILED");

        // The serial writer as well: one token's row through qk_rope.comp and qk_rope_fp16.comp at the last token's
        // position, into fresh caches with the same sentinels, checked the same way.  Separate Q buffers, because each
        // writer norms and turns its Q in place.
        {
            const uint32_t last = shape.n_tokens - 1u;
            const uint32_t pos = shape.first + last;
            const uint32_t row = pos % shape.ring;
            Buffer qs32 = make_float_buffer(device, hq, std::vector<float>(q.begin() + last * hq, q.begin() + (last + 1) * hq));
            Buffer qs16 = make_float_buffer(device, hq, std::vector<float>(q.begin() + last * hq, q.begin() + (last + 1) * hq));
            Buffer ks = make_float_buffer(device, kvl, std::vector<float>(kraw.begin() + last * kvl,
                                                                          kraw.begin() + (last + 1) * kvl));
            Buffer vs = make_float_buffer(device, kvl, std::vector<float>(vraw.begin() + last * kvl,
                                                                          vraw.begin() + (last + 1) * kvl));
            Buffer s32k = make_float_buffer(device, cache, std::vector<float>(cache, fp32_sentinel));
            Buffer s32v = make_float_buffer(device, cache, std::vector<float>(cache, fp32_sentinel));
            Buffer s16k = make_float_buffer(device, cache / 2, std::vector<float>(cache / 2, 0.0f));
            Buffer s16v = make_float_buffer(device, cache / 2, std::vector<float>(cache / 2, 0.0f));
            {
                std::vector<uint32_t> fill(cache / 2, fp16_sentinel);
                s16k.upload(fill.data(), sizeof(uint32_t) * fill.size());
                s16v.upload(fill.data(), sizeof(uint32_t) * fill.size());
            }
            const strata::vk::Kernel single32 = device.create_kernel(qk_rope_spv,
                                                                     sizeof(qk_rope_spv) / sizeof(uint32_t), 8,
                                                                     sizeof(uint32_t) * 10 + sizeof(float) * 2);
            const strata::vk::Kernel single16 = device.create_kernel(qk_rope_fp16_spv,
                                                                     sizeof(qk_rope_fp16_spv) / sizeof(uint32_t), 8,
                                                                     sizeof(uint32_t) * 10 + sizeof(float) * 2);
            struct SerPush {
                uint32_t n_head, n_kv, dim, n_rot, pos, ring, k_base, v_base, has_factors, v_is_k;
                float eps, rope_base;
            };
            const SerPush push{shape.n_head, shape.n_kv, shape.dim, shape.n_rot, pos, shape.ring, 0, 0, 0, 0, 1e-6f,
                               10000.0f};
            const uint32_t groups = shape.n_head + 2 * shape.n_kv;
            device.dispatch(single32, {&qs32, &ks, &vs, &qn, &kn, &fac, &s32k, &s32v}, &push, sizeof(push), groups);
            device.dispatch(single16, {&qs16, &ks, &vs, &qn, &kn, &fac, &s16k, &s16v}, &push, sizeof(push), groups);
            std::vector<float> k32s(cache), v32s(cache);
            std::vector<uint32_t> k16s(cache / 2), v16s(cache / 2);
            s32k.download(k32s.data(), sizeof(float) * cache);
            s32v.download(v32s.data(), sizeof(float) * cache);
            s16k.download(k16s.data(), sizeof(uint32_t) * (cache / 2));
            s16v.download(v16s.data(), sizeof(uint32_t) * (cache / 2));
            bool serial_ok = true;
            for (uint32_t i = 0; i < kvl; ++i) {
                const uint32_t word = (row * kvl + i) >> 1u;
                const uint16_t have_k = static_cast<uint16_t>((i & 1u) != 0u ? (k16s[word] >> 16)
                                                                             : (k16s[word] & 0xFFFFu));
                const uint16_t have_v = static_cast<uint16_t>((i & 1u) != 0u ? (v16s[word] >> 16)
                                                                             : (v16s[word] & 0xFFFFu));
                if (!stored_half_ok(k32s[row * kvl + i], have_k) || !stored_half_ok(v32s[row * kvl + i], have_v)) {
                    std::printf("  %s: serial writer, row %u value %u: K %04x V %04x\n", shape.name, row, i, have_k,
                                have_v);
                    serial_ok = false;
                    break;
                }
            }
            for (uint32_t r = 0; r < shape.ring; ++r) {
                if (r == row) continue;
                for (uint32_t i = 0; i < kvl; ++i) {
                    const uint32_t word = (r * kvl + i) >> 1u;
                    if ((i & 1u) == 0u) serial_ok = serial_ok && k16s[word] == fp16_sentinel && v16s[word] == fp16_sentinel;
                    serial_ok = serial_ok && k32s[r * kvl + i] == fp32_sentinel && v32s[r * kvl + i] == fp32_sentinel;
                }
            }
            ok = serial_ok && ok;
            std::printf("  serial write, %s: halves within one fp16 ulp of qk_rope.comp, untouched rows sentinel: %s\n",
                        shape.name, serial_ok ? "passed" : "FAILED");
        }
    }

    // 3. The readers.  A cache of fp16-rounded values written twice: as floats (the fp32 reader's) and as packed
    // halves (the fp16 reader's).  Each fp16 reader must match its fp32 twin to fp32 reordering, for both layer
    // shapes, at positions before, at and across the window, across the ring's wrap, and for the blocked kernel; one
    // case a shape is also checked against the double-precision reference over the same rounded values.
    struct ReadShape {
        const char* name;
        uint32_t n_kv, dim, n_head, per, window, ring, cap;
    };
    const ReadShape reads[] = {
        {"swa dim 256 window 12 ring 24", 8, 256, 16, 2, 12, 24, 24},
        {"full dim 512", 2, 512, 16, 8, 0, 0, 112},
    };
    struct ReadCase {
        uint32_t pos0, n;
        bool reference;   // also check the double reference
    };
    const ReadCase swa_reads[] = {{10, 5, false}, {20, 8, true}};
    const ReadCase full_reads[] = {{0, 3, false}, {60, 8, true}};
    struct TokPush {
        uint32_t n_kv, dim, pos, window, k_base, v_base, per, ring, q_base, out_base;
    };
    struct BlkPush {
        uint32_t n_kv, dim, n_head, per, pos0, n_tokens, window, ring, block_tokens, whole = 0, whole_end = 0;
    };
    const uint32_t block_tokens = 8;
    double worst_rel = 0.0;
    for (const ReadShape& shape : reads) {
        const bool swa = shape.window != 0;
        const ReadCase* cases = swa ? swa_reads : full_reads;
        const size_t n_cases = swa ? sizeof(swa_reads) / sizeof(swa_reads[0])
                                   : sizeof(full_reads) / sizeof(full_reads[0]);
        const uint32_t hq = shape.n_head * shape.dim, kvl = shape.n_kv * shape.dim;
        const uint32_t cache = shape.cap * kvl;
        std::vector<float> values(cache), quantized(cache), q(static_cast<size_t>(16) * hq);
        for (float& v : values) v = uni(rng, -1.0f, 1.0f);
        for (float& v : q) v = uni(rng, -0.5f, 0.5f);
        std::vector<uint32_t> packed(cache / 2, 0u);
        for (uint32_t i = 0; i < cache; ++i) {
            const uint16_t h = f2h_rn(values[i]);
            quantized[i] = h2f(h);
            packed[i >> 1u] |= (i & 1u) != 0u ? (static_cast<uint32_t>(h) << 16) : h;
        }
        Buffer qb = make_float_buffer(device, q.size(), q);
        Buffer k32 = make_float_buffer(device, cache, quantized);
        Buffer v32 = make_float_buffer(device, cache, quantized);
        Buffer k16 = make_float_buffer(device, cache / 2, std::vector<float>(cache / 2, 0.0f));
        Buffer v16 = make_float_buffer(device, cache / 2, std::vector<float>(cache / 2, 0.0f));
        {
            std::vector<uint32_t> kp = packed, vp = packed;
            k16.upload(kp.data(), sizeof(uint32_t) * kp.size());
            v16.upload(vp.data(), sizeof(uint32_t) * vp.size());
        }
        const uint32_t serial_cap = swa ? shape.ring : shape.cap;
        const strata::vk::Kernel ser32 = device.create_kernel(attn_gemma4_spv,
                                                              sizeof(attn_gemma4_spv) / sizeof(uint32_t), 4,
                                                              sizeof(TokPush), {serial_cap});
        const strata::vk::Kernel ser16 = device.create_kernel(attn_gemma4_fp16_spv,
                                                              sizeof(attn_gemma4_fp16_spv) / sizeof(uint32_t), 4,
                                                              sizeof(TokPush), {serial_cap});
        const strata::vk::Kernel bat32 = device.create_kernel(attn_gemma4_batch_spv,
                                                              sizeof(attn_gemma4_batch_spv) / sizeof(uint32_t), 4,
                                                              sizeof(TokPush), {serial_cap});
        const strata::vk::Kernel bat16 = device.create_kernel(attn_gemma4_batch_fp16_spv,
                                                              sizeof(attn_gemma4_batch_fp16_spv) / sizeof(uint32_t), 4,
                                                              sizeof(TokPush), {serial_cap});
        const strata::vk::Kernel blk32 = device.create_kernel(attn_batch_spv,
                                                              sizeof(attn_batch_spv) / sizeof(uint32_t), 4,
                                                              sizeof(BlkPush), {shape.dim});
        const strata::vk::Kernel blk16 = device.create_kernel(attn_batch_fp16_spv,
                                                              sizeof(attn_batch_fp16_spv) / sizeof(uint32_t), 4,
                                                              sizeof(BlkPush), {shape.dim});
        for (size_t ci = 0; ci < n_cases; ++ci) {
            const uint32_t pos0 = cases[ci].pos0, n = cases[ci].n;
            const uint32_t floats = n * hq;
            std::vector<float> out32(floats, kSentinel), out16(floats, kSentinel);
            Buffer a = make_float_buffer(device, floats, out32), b = make_float_buffer(device, floats, out32);
            // serial
            for (uint32_t t = 0; t < n; ++t) {
                const TokPush push{shape.n_kv, shape.dim, pos0 + t, shape.window, 0, 0, shape.per, shape.ring, t * hq,
                                   t * hq};
                device.dispatch(ser32, {&qb, &k32, &v32, &a}, &push, sizeof(push), shape.n_head);
                device.dispatch(ser16, {&qb, &k16, &v16, &b}, &push, sizeof(push), shape.n_head);
            }
            a.download(out32.data(), sizeof(float) * floats);
            b.download(out16.data(), sizeof(float) * floats);
            bool case_ok = true;
            for (uint32_t i = 0; i < floats; ++i) {
                const double rel = std::fabs(out16[i] - out32[i]) / std::max(1.0, static_cast<double>(std::fabs(out32[i])));
                worst_rel = std::max(worst_rel, rel);
                if (!close(out16[i], out32[i], 1e-6)) case_ok = false;
            }
            // per-token batch reader
            for (uint32_t t = 0; t < n; ++t) {
                const TokPush push{shape.n_kv, shape.dim, pos0 + t, shape.window, 0, 0, shape.per, shape.ring, t * hq,
                                   t * hq};
                device.dispatch(bat32, {&qb, &k32, &v32, &a}, &push, sizeof(push), shape.n_head);
                device.dispatch(bat16, {&qb, &k16, &v16, &b}, &push, sizeof(push), shape.n_head);
            }
            a.download(out32.data(), sizeof(float) * floats);
            b.download(out16.data(), sizeof(float) * floats);
            for (uint32_t i = 0; i < floats; ++i) {
                const double rel = std::fabs(out16[i] - out32[i]) / std::max(1.0, static_cast<double>(std::fabs(out32[i])));
                worst_rel = std::max(worst_rel, rel);
                if (!close(out16[i], out32[i], 1e-6)) case_ok = false;
            }
            // blocked reader
            const BlkPush push{shape.n_kv, shape.dim, shape.n_head, shape.per, pos0, n, shape.window, shape.ring,
                               block_tokens};
            const uint32_t blocks = (n + block_tokens - 1) / block_tokens;
            device.dispatch(blk32, {&qb, &k32, &v32, &a}, &push, sizeof(push), shape.n_head, blocks);
            device.dispatch(blk16, {&qb, &k16, &v16, &b}, &push, sizeof(push), shape.n_head, blocks);
            a.download(out32.data(), sizeof(float) * floats);
            b.download(out16.data(), sizeof(float) * floats);
            for (uint32_t i = 0; i < floats; ++i) {
                const double rel = std::fabs(out16[i] - out32[i]) / std::max(1.0, static_cast<double>(std::fabs(out32[i])));
                worst_rel = std::max(worst_rel, rel);
                if (!close(out16[i], out32[i], 1e-6)) case_ok = false;
            }
            if (cases[ci].reference) {
                for (uint32_t t = 0; t < n; ++t) {
                    for (uint32_t h = 0; h < shape.n_head; ++h) {
                        std::vector<double> want;
                        attention_reference(q, t * hq, quantized, quantized, 0, 0, shape.n_kv, shape.dim, h,
                                            shape.per, pos0 + t, shape.window, shape.ring, want);
                        for (uint32_t d = 0; d < shape.dim; ++d) {
                            if (!close(out16[t * hq + h * shape.dim + d], want[d], 1e-5)) case_ok = false;
                        }
                    }
                }
            }
            if (!case_ok) {
                std::printf("  %s: case pos0 %u n %u differs from the fp32 reader\n", shape.name, pos0, n);
                ok = false;
            }
        }
        std::printf("  readers, %s: serial, per-token batch and blocked match the fp32 reader (1e-6)\n", shape.name);
    }
    std::printf("  readers: worst relative difference fp16 against fp32 %.2e\n", worst_rel);
    return ok;
}

// ---- 9. the model: the batched prompt against the serial path ------------------------------------------------

int32_t argmax(const std::vector<float>& logits) {
    int32_t best = 0;
    for (int32_t i = 1; i < static_cast<int32_t>(logits.size()); ++i) {
        if (logits[static_cast<size_t>(i)] > logits[static_cast<size_t>(best)]) best = i;
    }
    return best;
}

// Prefills `prompt` through the model's own entry points and greedily generates `want` tokens.  `batch` is the
// model's --prompt-batch: 0 is the serial graph, 32 the batched one.  `logits` is the caller's scratch (vocab floats).
std::vector<int32_t> run_prompt(Gemma4Model& model, uint32_t batch, const std::vector<int32_t>& prompt, uint32_t want,
                                std::vector<float>& logits) {
    uint32_t pos = 0;
    if (batch == 0) {
        for (const int32_t id : prompt) model.forward(id, pos++);
    } else {
        size_t done = 0;
        while (done < prompt.size()) {
            uint32_t chunk = batch < model.batch_rows() ? batch : model.batch_rows();
            const size_t left = prompt.size() - done;
            if (chunk > left) chunk = static_cast<uint32_t>(left);
            model.forward_batch(prompt.data() + done, pos, chunk);
            pos += chunk;
            done += chunk;
        }
    }
    model.logits().download(logits.data(), sizeof(float) * logits.size());
    std::vector<int32_t> generated;
    for (uint32_t step = 0; step < want; ++step) {
        const int32_t id = argmax(logits);
        generated.push_back(id);
        if (step + 1 == want) break;
        model.forward(id, pos++);
        model.logits().download(logits.data(), sizeof(float) * logits.size());
    }
    return generated;
}

bool test_model(Device& device, const std::string& path) {
    const auto started = std::chrono::steady_clock::now();
    std::unique_ptr<File> file = File::open(path);
    const Gemma4Tokenizer tokenizer = Gemma4Tokenizer::load(*file);

    // One long, ordinary prompt; every case is a prefix of it, so the cases share the file's own text distribution
    // and the short ones are not a degenerate single token.
    const std::string text =
        "PolyStrata runs large mixture-of-experts models on a normal PC, with one graphics card and system memory. "
        "The Vulkan port brings the same graph to cards that other backends dropped, and this test prefills a prompt "
        "in batches instead of one token at a time. A batched call stores each token's keys and values just "
        "before that token's attention, and the mask keeps the read causal. The dense projections read "
        "each weight row once for the whole batch, and the routed experts still go through the per-token path. "
        "The model has thirty layers, one hundred and twenty-eight experts of which eight answer each token, "
        "sixteen query heads and a sliding window of one thousand and twenty-four positions. Every layer ends with "
        "its own output scale, the final logits pass through a soft cap of thirty, and the token embedding table is "
        "tied to the output head so the file carries no output weight of its own. "
        "A prompt of a few hundred tokens used to cost a decode step per token before the first answer appeared; "
        "that is the cost this milestone exists to remove, without changing a single number the serial path "
        "produces on its own. The tests compare generated text, not raw logits, because expert selection is "
        "chaotically sensitive and two correct implementations may resolve a near tie differently.";
    const std::vector<int32_t> ids = tokenizer.encode(text);
    std::printf("model: %s (%zu tokens encoded)\n", path.c_str(), ids.size());
    if (ids.size() < 200) {
        std::printf("  the encoded prompt is only %zu tokens; the 200-token case needs 200\n", ids.size());
        return false;
    }

    const uint32_t ctx = 256;   // the longest case leaves room for its four generated tokens
    const uint32_t lengths[] = {1, 31, 32, 33, 64, 200};
    const size_t n_cases = sizeof(lengths) / sizeof(lengths[0]);
    const uint32_t want = 4;
    std::vector<std::vector<int32_t>> serial(n_cases), batched(n_cases);
    std::vector<float> logits(0);

    // W1 Milestone 2: forced picks that make the batched MoE do the work the grouped path must get right, applied to
    // every model load so the serial comparison sees the same picks.
    //   layer 1: the eight slots are eight distinct experts at every position - one upload each, one round;
    //   layer 2: every slot is expert 5 - duplicates within a token and across tokens, one upload for all of them;
    //   layer 3: slot 0 is a different expert at each of positions 0..15 - more than n_used distinct experts, so at
    //            least two staging rounds.
    std::vector<strata::vk::Gemma4RouteForce> forces;
    for (uint32_t slot = 0; slot < 8; ++slot) forces.push_back({1, slot, 100 + slot, -1});
    for (uint32_t slot = 0; slot < 8; ++slot) forces.push_back({2, slot, 5, -1});
    for (uint32_t pos = 0; pos < 16; ++pos) forces.push_back({3, 0, 100 + pos, static_cast<int32_t>(pos)});

    // One load a configuration, all six prompts through it: the load is the same 16.8 GB read for each, and a
    // per-case load would hide what the prefill itself costs.  Each prompt starts at position 0 again and overwrites
    // the rows it reads (attention never reads past the current position), which is what the runner does between
    // prompts of a conversation.
    {
        Gemma4Params params;
        params.ctx = ctx;
        params.force_experts = forces;
        Gemma4Model model = Gemma4Model::load(*file, device, params);
        logits.assign(model.vocab(), 0.0f);
        for (size_t i = 0; i < n_cases; ++i) {
            const std::vector<int32_t> prompt(ids.begin(), ids.begin() + lengths[i]);
            const auto t0 = std::chrono::steady_clock::now();
            serial[i] = run_prompt(model, 0, prompt, want, logits);
            const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("  %3u tokens, serial: %.2f s (%.2f tokens/s incl. %u generated)\n", lengths[i], seconds,
                        static_cast<double>(lengths[i] + want - 1) / seconds, want);
        }
    }
    {
        Gemma4Params params;
        params.ctx = ctx;
        params.prompt_batch = 32;
        params.force_experts = forces;
        Gemma4Model model = Gemma4Model::load(*file, device, params);
        logits.assign(model.vocab(), 0.0f);
        for (size_t i = 0; i < n_cases; ++i) {
            const std::vector<int32_t> prompt(ids.begin(), ids.begin() + lengths[i]);
            const auto t0 = std::chrono::steady_clock::now();
            batched[i] = run_prompt(model, 32, prompt, want, logits);
            const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("  %3u tokens, batch 32: %.2f s (%.2f tokens/s incl. %u generated)\n", lengths[i], seconds,
                        static_cast<double>(lengths[i] + want - 1) / seconds, want);
        }

        // The refusals, while this model is loaded.  Both are memory safety in a graph that indexes a cache by
        // position, and each must be the check that fires: a bare "it threw" is not enough, because without the
        // capacity guard a capacity + 1 call still throws from the expert tail's copy bounds, and without the
        // position guard a call past the context throws from an embedding or a cache address.  So the message is
        // what is compared.  The capacity case is capacity + 1 rows at position 0, where the position guard cannot
        // be the one that fires.
        const auto refusal = [&](const char* what, size_t rows, uint32_t pos, const char* needle) {
            std::vector<int32_t> toks(rows, ids[0]);
            bool refused = false;
            std::string message;
            try {
                model.forward_batch(toks.data(), pos, static_cast<uint32_t>(toks.size()));
            } catch (const std::exception& error) {
                refused = true;
                message = error.what();
            }
            if (!refused) {
                expect(false, what);
            } else if (message.find(needle) == std::string::npos) {
                std::printf("  %s: the wrong guard fired: %s\n", what, message.c_str());
                expect(false, what);
            } else {
                expect(true, what);
            }
        };
        refusal("forward_batch accepted a call larger than the model's capacity",
                static_cast<size_t>(model.batch_rows()) + 1, 0, "above this model's batch");
        refusal("forward_batch accepted positions past --ctx", 8, ctx - 4, "reach past --ctx");
    }

    // W1-M1-BLOCK-1's regression: the model's whole capacity in one call.  A layer's dense sequence records up to
    // 3n+17 descriptor sets (measured: 785 at n=256, against the 512 the sequence pool held before the fix), so this
    // case failed with VK_ERROR_OUT_OF_POOL_MEMORY and now must produce the serial ids.  The prompt of `lengths[i]`
    // rows is one forward_batch call: run_prompt chunks by min(requested, capacity, remaining) and passes the length.
    std::vector<std::vector<int32_t>> single_chunk(n_cases);
    {
        Gemma4Params params;
        params.ctx = 1024;   // room for the 200-token prompt and its four generated tokens
        params.prompt_batch = strata::vk::kBatchRowsMax;
        params.force_experts = forces;
        Gemma4Model model = Gemma4Model::load(*file, device, params);
        logits.assign(model.vocab(), 0.0f);

        // W1 Milestone 2's cache-policy evidence.  The automatic budget normally gives every layer a device cache; a
        // card where layer 1 fell back to the S5 path cannot take the grouped path, so those checks are skipped with a
        // printed line rather than passing vacuously.  Each layer's counter check is guarded on its own cache too,
        // since one layer's share of the budget can be too small while another's is not.
        const auto layer_cached = [&](uint32_t layer) { return model.cache_view(layer).slots != 0; };
        if (!layer_cached(1)) {
            std::printf("  grouped MoE checks skipped: no device cache on layer 1 (the S5 path only)\n");
        } else {
            // A fresh cache: this model's first call.  A prompt batch reads the resident set and stages its misses
            // itself, so no slot, no LRU tick and no eviction may change ("a prompt batch neither counts nor moves
            // anything").  The counters then show one gather per distinct missing expert and one round per n_used of
            // them: layer 1's eight forced experts, layer 2's one, and layer 3's at least sixteen over two rounds.
            const std::vector<int32_t> prompt(ids.begin(), ids.begin() + 32);
            std::vector<Gemma4CacheView> before;
            for (uint32_t l = 0; l < model.layers(); ++l) before.push_back(model.cache_view(l));
            const uint64_t evictions_before = model.stats().cache_evictions;
            model.forward_batch(prompt.data(), 0, 32);
            const Gemma4Model::Stats& st = model.stats();
            bool unchanged = st.cache_evictions == evictions_before;
            for (uint32_t l = 0; l < model.layers(); ++l) {
                const Gemma4CacheView after = model.cache_view(l);
                unchanged = unchanged && after.slots == before[l].slots && after.occupants == before[l].occupants &&
                            after.slot_of == before[l].slot_of && after.hits == before[l].hits &&
                            after.misses == before[l].misses && after.evictions == before[l].evictions;
            }
            expect(unchanged, "a prompt batch moved or counted the expert cache");
            expect(st.gathered_experts_per_layer.size() == model.layers(), "the per-layer gather counters exist");
            if (layer_cached(1)) {
                expect(st.gathered_experts_per_layer[1] == 8, "layer 1 (8 distinct forced experts) gathered 8 slices");
                expect(st.moe_rounds_per_layer[1] == 1, "layer 1's 8 experts took one round");
            }
            if (layer_cached(2)) {
                expect(st.gathered_experts_per_layer[2] == 1, "layer 2 (one expert in all 8 slots) gathered it once");
                expect(st.moe_rounds_per_layer[2] == 1, "layer 2 took one round");
            }
            if (layer_cached(3)) {
                expect(st.gathered_experts_per_layer[3] >= 16, "layer 3 gathered its 16 distinct forced experts");
                expect(st.moe_rounds_per_layer[3] >= 2, "layer 3's experts took at least two rounds");
            }
            std::printf("  grouped MoE (fresh cache): gathered experts layer 1/2/3 = %u/%u/%u, rounds = %u/%u/%u, "
                        "evictions %llu\n",
                        st.gathered_experts_per_layer[1], st.gathered_experts_per_layer[2],
                        st.gathered_experts_per_layer[3], st.moe_rounds_per_layer[1], st.moe_rounds_per_layer[2],
                        st.moe_rounds_per_layer[3], static_cast<unsigned long long>(st.cache_evictions));

            // A warm cache: four one-token calls take the per-token path (which may fill or move slots), then a 32-row
            // chunk must leave the resident set and every cache counter alone, and layer 1's eight forced experts -
            // now resident - must be served in place, with nothing gathered.  Positions continue from the fresh
            // call's 0..31.
            for (uint32_t t = 0; t < 4; ++t) model.forward(ids[32 + t], 32 + t);
            std::vector<Gemma4CacheView> warm;
            for (uint32_t l = 0; l < model.layers(); ++l) warm.push_back(model.cache_view(l));
            uint32_t occupied = 0;
            for (const Gemma4CacheView& view : warm) {
                for (const int32_t slot : view.slot_of) {
                    if (slot >= 0) ++occupied;
                }
            }
            expect(occupied != 0, "the one-token path left the expert cache empty");
            const uint32_t gathered_before = model.stats().gathered_experts_per_layer[1];
            const uint64_t warm_evictions = model.stats().cache_evictions;
            model.forward_batch(ids.data() + 36, 36, 32);
            const Gemma4Model::Stats& warm_stats = model.stats();
            bool warm_unchanged = warm_stats.cache_evictions == warm_evictions;
            for (uint32_t l = 0; l < model.layers(); ++l) {
                const Gemma4CacheView after = model.cache_view(l);
                warm_unchanged = warm_unchanged && after.slots == warm[l].slots &&
                                 after.occupants == warm[l].occupants && after.slot_of == warm[l].slot_of &&
                                 after.hits == warm[l].hits && after.misses == warm[l].misses &&
                                 after.evictions == warm[l].evictions;
            }
            expect(warm_unchanged, "a prompt batch moved or counted a warm expert cache");
            if (layer_cached(1)) {
                expect(warm_stats.gathered_experts_per_layer[1] == gathered_before,
                       "layer 1's eight forced experts were resident but the batch gathered them again");
            }
            std::printf("  warm cache: %u resident experts, a 32-row chunk gathered %u more in layer 1, evictions %llu\n",
                        occupied, warm_stats.gathered_experts_per_layer[1] - gathered_before,
                        static_cast<unsigned long long>(warm_stats.cache_evictions));
        }

        for (size_t i = 0; i < n_cases; ++i) {
            if (lengths[i] != 200) continue;
            const std::vector<int32_t> prompt(ids.begin(), ids.begin() + lengths[i]);
            const auto t0 = std::chrono::steady_clock::now();
            single_chunk[i] = run_prompt(model, lengths[i], prompt, want, logits);
            const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("  %3u tokens, one chunk at capacity %u: %.2f s (%.2f tokens/s incl. %u generated)\n",
                        lengths[i], model.batch_rows(), seconds,
                        static_cast<double>(lengths[i] + want - 1) / seconds, want);
        }
    }

    // The CPU-miss tier's batched prompt: the same six prompts through a model whose resident experts stay on the
    // card and whose missing experts' compact rows are computed on the CPU from the host preload.  The generated ids
    // must be the serial path's, the cache must not move, and no expert bytes may be gathered.
    std::vector<std::vector<int32_t>> cpu_batch(n_cases);
    {
        Gemma4Params params;
        params.ctx = ctx;
        params.prompt_batch = 32;
        params.cpu_experts = true;
        params.force_experts = forces;
        Gemma4Model model = Gemma4Model::load(*file, device, params);
        logits.assign(model.vocab(), 0.0f);
        for (size_t i = 0; i < n_cases; ++i) {
            const std::vector<int32_t> prompt(ids.begin(), ids.begin() + lengths[i]);
            const auto t0 = std::chrono::steady_clock::now();
            cpu_batch[i] = run_prompt(model, 32, prompt, want, logits);
            const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("  %3u tokens, CPU batch 32: %.2f s (%.2f tokens/s incl. %u generated)\n", lengths[i],
                        seconds, static_cast<double>(lengths[i] + want - 1) / seconds, want);
        }
        const Gemma4Model::Stats& st = model.stats();
        expect(st.cpu_experts != 0, "the CPU batch path computed no expert row");
        expect(st.cpu_batch_x_bytes != 0 && st.cpu_batch_out_bytes != 0,
               "the CPU batch path reported no input/output traffic");
        expect(st.gathered_bytes == 0 && st.arena_fills == 0,
               "the CPU batch path gathered expert weights into the staging arena");
        expect(st.cache_evictions == 0, "the CPU batch path moved the expert cache");
        std::printf("  CPU batch: %llu rows on the CPU, %.1f MB x read back, %.1f MB outputs uploaded, "
                    "%.1f MB gathered (must be 0), %llu evictions\n",
                    static_cast<unsigned long long>(st.cpu_experts),
                    static_cast<double>(st.cpu_batch_x_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(st.cpu_batch_out_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(st.gathered_bytes) / (1024.0 * 1024.0),
                    static_cast<unsigned long long>(st.cache_evictions));
    }

    // Workstream A: the post-prompt hot set.  The 32-token prompt's forced picks make layer 1 use experts 100..107
    // and layer 2 expert 5; after the prompt, the adaptive preload must rank those first, place them in the cache, and
    // the four generated ids must still be the serial path's.
    std::vector<int32_t> adaptive;
    {
        Gemma4Params params;
        params.ctx = ctx;
        params.prompt_batch = 32;
        params.cpu_experts = true;
        params.cpu_adaptive = true;
        params.force_experts = forces;
        Gemma4Model model = Gemma4Model::load(*file, device, params);
        logits.assign(model.vocab(), 0.0f);
        const std::vector<int32_t> prompt(ids.begin(), ids.begin() + 32);
        model.begin_adaptive_prompt();
        model.forward_batch(prompt.data(), 0, 32);
        model.preload_prompt_hot_set();
        const Gemma4Model::Stats& st = model.stats();
        expect(st.cpu_adaptive_experts != 0 && st.cpu_adaptive_bytes != 0,
               "the adaptive preload copied no expert slot");
        expect(st.cache_evictions == 0, "adaptive mode moved the expert cache");
        expect(st.gathered_bytes == 0, "adaptive mode gathered expert weights during the prompt");
        const Gemma4CacheView layer1 = model.cache_view(1);
        bool forced1 = true;
        for (uint32_t i = 0; i < 8; ++i) {
            if (layer1.slot_of[100 + i] < 0) forced1 = false;
        }
        expect(forced1, "the adaptive set did not rank layer 1's forced experts into its slots");
        const Gemma4CacheView layer2 = model.cache_view(2);
        expect(layer2.slot_of[5] >= 0, "the adaptive set did not rank layer 2's forced expert into a slot");
        model.logits().download(logits.data(), sizeof(float) * logits.size());
        uint32_t pos = 32;
        for (uint32_t step = 0; step < want; ++step) {
            const int32_t id = argmax(logits);
            adaptive.push_back(id);
            if (step + 1 == want) break;
            model.forward(id, pos++);
            model.logits().download(logits.data(), sizeof(float) * logits.size());
        }
        std::printf("  adaptive: %llu slots (%.1f MB) in %.2f s, %u generated\n",
                    static_cast<unsigned long long>(st.cpu_adaptive_experts),
                    static_cast<double>(st.cpu_adaptive_bytes) / (1024.0 * 1024.0), st.phases.adaptive, want);
    }

    bool ok = true;
    for (size_t i = 0; i < n_cases; ++i) {
        bool same = serial[i].size() == batched[i].size();
        if (same) {
            for (size_t k = 0; k < serial[i].size(); ++k) {
                if (serial[i][k] != batched[i][k]) same = false;
            }
        }
        if (!same) {
            ok = false;
            std::printf("  %u tokens: generated ids differ\n    serial :", lengths[i]);
            for (const int32_t id : serial[i]) std::printf(" %d", id);
            std::printf("\n    batched:");
            for (const int32_t id : batched[i]) std::printf(" %d", id);
            std::printf("\n");
        } else {
            std::printf("  %u tokens: %zu generated ids match\n", lengths[i], batched[i].size());
        }
        if (lengths[i] == 32 && adaptive != serial[i]) {
            ok = false;
            std::printf("  32 tokens, adaptive: generated ids differ\n    serial :");
            for (const int32_t id : serial[i]) std::printf(" %d", id);
            std::printf("\n    adaptive:");
            for (const int32_t id : adaptive) std::printf(" %d", id);
            std::printf("\n");
        } else if (lengths[i] == 32) {
            std::printf("  32 tokens, adaptive: %zu generated ids match\n", adaptive.size());
        }
        if (cpu_batch[i] != serial[i]) {
            ok = false;
            std::printf("  %u tokens, CPU batch: generated ids differ\n    serial   :", lengths[i]);
            for (const int32_t id : serial[i]) std::printf(" %d", id);
            std::printf("\n    CPU batch:");
            for (const int32_t id : cpu_batch[i]) std::printf(" %d", id);
            std::printf("\n");
        } else {
            std::printf("  %u tokens, CPU batch: %zu generated ids match\n", lengths[i], cpu_batch[i].size());
        }
        if (!single_chunk[i].empty()) {
            if (single_chunk[i] != serial[i]) {
                ok = false;
                std::printf("  %u tokens, one chunk: generated ids differ\n    serial :", lengths[i]);
                for (const int32_t id : serial[i]) std::printf(" %d", id);
                std::printf("\n    one chunk:");
                for (const int32_t id : single_chunk[i]) std::printf(" %d", id);
                std::printf("\n");
            } else {
                std::printf("  %u tokens, one chunk: %zu generated ids match\n", lengths[i], single_chunk[i].size());
            }
        }
    }
    std::printf("model: %s in %.1f s\n", ok ? "batched ids match the serial path" : "MISMATCH",
                std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count());
    return ok;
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
    std::printf("Vulkan device: %s, %llu MiB device-local\n", device->name().c_str(),
                static_cast<unsigned long long>(device->device_local_bytes() >> 20));

    bool ok = true;
    ok = test_gemm(*device) && ok;
    ok = test_attention_batch(*device) && ok;
    ok = test_embed_rows(*device) && ok;
    ok = test_router_rows(*device) && ok;
    ok = test_rope_batch(*device) && ok;
    ok = test_moe_row_shaders(*device) && ok;
    ok = test_attn_blocked(*device) && ok;
    ok = test_kv_fp16(*device) && ok;
    ok = (failures == 0) && ok;   // every expect() in those tests counts, not only the returned flags

    const char* model = std::getenv("STRATA_VK_MODEL");
    if (model == nullptr || model[0] == '\0') {
        std::printf("\nSTRATA_VK_MODEL is not set: the batched-versus-serial prompt check is skipped\n");
        std::printf("\n%s\n", ok ? "PASSED (device kernels only)" : "FAILED");
        return ok ? 77 : 1;
    }
    if (!ok) {
        std::printf("\nthe device kernels failed; the model check is not run\n");
        return 1;
    }
    try {
        ok = test_model(*device, model);
    } catch (const std::exception& error) {
        std::printf("model check failed: %s\n", error.what());
        ok = false;
    }
    ok = (failures == 0) && ok;   // the model test's expect() calls too (its refusals)
    std::printf("\n%s\n", ok ? "PASSED" : "FAILED");
    return ok ? 0 : 1;
}
