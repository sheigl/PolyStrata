// gemma4_draft_test.cpp - W4a's Q4_0 matvec and the gemma4-assistant draft loader, against independent references.
//
//   STRATA_VK_DRAFT=/path/mtp-gemma-4-26B-A4B-it.gguf strata_vulkan_gemma4_draft_test
//
// The Q4_0 reference is a host dequantizer written from the format's formula (a half scale and 16 bytes of nibbles;
// value j is the low nibble minus 8, value j + 16 the high nibble minus 8), never from the shader under test.  It
// runs over a synthetic sweep with positive, negative, large and fp16-subnormal scales, and over slices of the real
// draft tensors (blk.0.attn_q, nextn.pre_projection and token_embd).  The loader is checked against the real file's
// 49 tensors and refuses a wrong architecture, a missing tensor, a wrong shape and a wrong type from copies of the
// real tensor list.  Without STRATA_VK_DRAFT or a Vulkan device the test skips with 77.
#include "gemma4_draft.hpp"
#include "gemma4_model.hpp"
#include "gguf.hpp"
#include "runtime.hpp"

#include "attn_gemma4.h"
#include "matvec_q4_0.h"
#include "q_rope.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using strata::vk::Device;
using strata::vk::DraftBlock;
using strata::vk::DraftStepResult;
using strata::vk::Gemma4Draft;
using strata::vk::Gemma4Model;
using strata::vk::gguf::File;
using strata::vk::gguf::Tensor;
using strata::vk::gguf::Type;

constexpr const char* kDraftArch = "gemma4-assistant";

int failures = 0;

bool check(bool ok, const char* what) {
    if (!ok) std::fprintf(stderr, "FAILED: %s\n", what);
    return ok;
}

// The matvec push block, the same five words every matvec shader takes.
struct Push {
    uint32_t rows;
    uint32_t k;
    uint32_t row0;
    uint32_t x_base;
    uint32_t y_base;
};

// IEEE half to float, from the bit fields (the shader's unpackHalf2x16 is the reference for the card; this is the
// independent host side).  Handles zero, subnormals, normals and infinity/NaN.
float half_to_float(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h >> 15) & 1u;
    uint32_t exp = static_cast<uint32_t>(h >> 10) & 0x1Fu;
    uint32_t mant = static_cast<uint32_t>(h) & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign << 31;
        } else {
            exp = 127 - 15 + 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x3FFu;
            bits = (sign << 31) | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = (sign << 31) | 0x7F800000u | (mant << 13);
    } else {
        bits = (sign << 31) | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof value);
    return value;
}

// The formula: one Q4_0 row to `k` floats.
std::vector<float> dequant_q4(const uint8_t* row, uint32_t k) {
    std::vector<float> out(k);
    const uint32_t blocks = k / 32;
    for (uint32_t b = 0; b < blocks; ++b) {
        const uint8_t* block = row + static_cast<size_t>(b) * 18;
        const uint16_t d_bits = static_cast<uint16_t>(block[0] | (block[1] << 8));
        const float d = half_to_float(d_bits);
        for (uint32_t j = 0; j < 16; ++j) {
            const uint8_t q = block[2 + j];
            out[b * 32 + j] = d * static_cast<float>(static_cast<int>(q & 0x0Fu) - 8);
            out[b * 32 + 16 + j] = d * static_cast<float>(static_cast<int>(q >> 4) - 8);
        }
    }
    return out;
}

double dot(const std::vector<float>& w, const std::vector<float>& x) {
    double sum = 0.0;
    for (size_t i = 0; i < w.size(); ++i) sum += static_cast<double>(w[i]) * static_cast<double>(x[i]);
    return sum;
}

// A deterministic xorshift for the synthetic rows and the activations; no library random.
struct Rng {
    uint64_t state = 0x9E3779B97F4A7C15ull;
    uint32_t next() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return static_cast<uint32_t>(state >> 32);
    }
    uint8_t byte() { return static_cast<uint8_t>(next() & 0xFFu); }
    float unit() { return static_cast<float>(next() & 0xFFFFFFu) / static_cast<float>(0xFFFFFF); }
};

void make_q4_row(uint8_t* row, uint32_t k, uint16_t d_bits, Rng& rng) {
    for (uint32_t b = 0; b < k / 32; ++b) {
        row[b * 18] = static_cast<uint8_t>(d_bits & 0xFFu);
        row[b * 18 + 1] = static_cast<uint8_t>(d_bits >> 8);
        for (uint32_t j = 0; j < 16; ++j) row[b * 18 + 2 + j] = rng.byte();
    }
}

std::vector<float> random_x(uint32_t k, Rng& rng) {
    std::vector<float> x(k);
    for (float& v : x) v = 2.0f * rng.unit() - 1.0f;
    return x;
}

std::vector<float> q4_matvec(Device& device, const std::vector<uint8_t>& bytes, uint32_t k, uint32_t rows,
                             const std::vector<float>& x) {
    const uint32_t words = (k / 32 * 18 + 3) / 4;
    strata::vk::Kernel kernel = device.create_kernel(matvec_q4_0_spv, sizeof(matvec_q4_0_spv) / sizeof(uint32_t), 3,
                                                     sizeof(Push), {words});
    strata::vk::Buffer w = device.create_buffer(bytes.size() + 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    w.upload(bytes.data(), bytes.size());
    strata::vk::Buffer xb = device.create_buffer(x.size() * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    xb.upload(x.data(), x.size() * sizeof(float));
    strata::vk::Buffer y = device.create_buffer(rows * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    const Push push{rows, k, 0, 0, 0};
    device.dispatch(kernel, {&w, &xb, &y}, &push, sizeof push, rows);
    std::vector<float> out(rows);
    y.download(out.data(), out.size() * sizeof(float));
    return out;
}

// One synthetic matrix: `rows` rows of `k` Q4_0 values with one scale, and a host dot against random activations.
bool synthetic_case(Device& device, uint32_t k, uint32_t rows, uint16_t d_bits, const char* name) {
    Rng rng;
    const uint32_t row_bytes = k / 32 * 18;
    std::vector<uint8_t> bytes(static_cast<size_t>(rows) * row_bytes);
    for (uint32_t r = 0; r < rows; ++r) make_q4_row(bytes.data() + static_cast<size_t>(r) * row_bytes, k, d_bits, rng);
    const std::vector<float> x = random_x(k, rng);
    const std::vector<float> got = q4_matvec(device, bytes, k, rows, x);

    double worst = 0.0;
    double worst_tol = 0.0;
    bool ok = true;
    for (uint32_t r = 0; r < rows; ++r) {
        const std::vector<float> w = dequant_q4(bytes.data() + static_cast<size_t>(r) * row_bytes, k);
        const double want = dot(w, x);
        double magnitude = 0.0;
        for (uint32_t i = 0; i < k; ++i) magnitude += std::fabs(static_cast<double>(w[i]) * x[i]);
        const double diff = std::fabs(static_cast<double>(got[r]) - want);
        const double tol = 1.0e-5 * std::fabs(want) + 1.0e-6 * std::max(1.0, magnitude);
        worst = std::max(worst, diff);
        worst_tol = std::max(worst_tol, tol);
        if (diff > tol) ok = false;
    }
    std::printf("Q4_0 %-22s k %4u rows %u: worst |diff| %.3g, tolerance %.3g  %s\n", name, k, rows, worst, worst_tol,
                ok ? "PASSED" : "FAILED");
    return ok;
}

// A row slice of a real draft tensor: the file's bytes, the host dequantizer, and the card's matvec.
bool real_tensor_case(Device& device, const File& file, const char* tensor_name, uint32_t first_row, uint32_t count,
                      const char* label) {
    const Tensor* t = file.find(tensor_name);
    if (t == nullptr || t->type != Type::Q4_0 || t->dims.size() != 2) {
        std::fprintf(stderr, "FAILED: the draft file has no Q4_0 %s\n", tensor_name);
        return false;
    }
    const uint32_t k = static_cast<uint32_t>(t->dims[0]);
    const uint32_t rows = static_cast<uint32_t>(t->dims[1]);
    const uint64_t row_bytes = static_cast<uint64_t>(k / 32) * 18;
    if (first_row + count > rows) {
        std::fprintf(stderr, "FAILED: %s slice past the tensor\n", tensor_name);
        return false;
    }
    const std::vector<uint8_t> bytes = file.read(*t, static_cast<uint64_t>(first_row) * row_bytes,
                                                 static_cast<uint64_t>(count) * row_bytes);
    Rng rng;
    const std::vector<float> x = random_x(k, rng);
    const std::vector<float> got = q4_matvec(device, bytes, k, count, x);
    double worst = 0.0;
    double worst_tol = 0.0;
    bool ok = true;
    for (uint32_t r = 0; r < count; ++r) {
        const std::vector<float> w = dequant_q4(bytes.data() + static_cast<size_t>(r) * row_bytes, k);
        const double want = dot(w, x);
        double magnitude = 0.0;
        for (uint32_t i = 0; i < k; ++i) magnitude += std::fabs(static_cast<double>(w[i]) * x[i]);
        const double diff = std::fabs(static_cast<double>(got[r]) - want);
        const double tol = 1.0e-5 * std::fabs(want) + 1.0e-6 * std::max(1.0, magnitude);
        worst = std::max(worst, diff);
        worst_tol = std::max(worst_tol, tol);
        if (diff > tol) ok = false;
    }
    std::printf("Q4_0 %-22s rows %u..%u of %u: worst |diff| %.3g, tolerance %.3g  %s\n", label, first_row,
                first_row + count - 1, rows, worst, worst_tol, ok ? "PASSED" : "FAILED");
    return ok;
}

// A minimal GGUF with one string key and no tensors, for the wrong-architecture refusal.
class Writer {
public:
    explicit Writer(const std::filesystem::path& path) : out_(path, std::ios::binary) {
        if (!out_) throw std::runtime_error("cannot write " + path.string());
    }
    void u32(uint32_t v) {
        const uint8_t b[4] = {static_cast<uint8_t>(v), static_cast<uint8_t>(v >> 8), static_cast<uint8_t>(v >> 16),
                              static_cast<uint8_t>(v >> 24)};
        out_.write(reinterpret_cast<const char*>(b), 4);
    }
    void u64(uint64_t v) {
        uint8_t b[8];
        for (int i = 0; i < 8; ++i) b[i] = static_cast<uint8_t>(v >> (8 * i));
        out_.write(reinterpret_cast<const char*>(b), 8);
    }
    void str(const std::string& s) {
        u64(s.size());
        out_.write(s.data(), static_cast<std::streamsize>(s.size()));
    }
    void bytes(const char* p, size_t n) { out_.write(p, static_cast<std::streamsize>(n)); }
    void pad_to(uint64_t alignment) {
        while (static_cast<uint64_t>(out_.tellp()) % alignment != 0) out_.put('\0');
    }

private:
    std::ofstream out_;
};

// Text of the first error a call throws, or "no exception".
template <typename Fn>
std::string refusal(Fn fn) {
    try {
        fn();
    } catch (const std::exception& error) {
        return error.what();
    }
    return "no exception";
}


// --- W4a-2a: the Q-only norm+RoPE, the attention's span/ring split, and the target view ---------------------------

struct QRopePush {
    uint32_t dim;
    uint32_t n_rot;
    uint32_t pos;
    uint32_t has_factors;
    float eps;
    float rope_base;
};

struct AttnPush {
    uint32_t n_kv;
    uint32_t dim;
    uint32_t pos;
    uint32_t window;
    uint32_t k_base;
    uint32_t v_base;
    uint32_t per;
    uint32_t ring;
};

// The target's qk_rope.comp Q half, in double, from the formula (not the shader).
std::vector<float> cpu_qrope(const std::vector<float>& q, const std::vector<float>& q_norm,
                             const std::vector<float>& factors, uint32_t n_head, uint32_t dim, uint32_t n_rot,
                             uint32_t pos, bool has_factors, float eps, float base) {
    std::vector<float> out(q.size(), 0.0f);
    const float theta_scale = static_cast<float>(std::pow(base, -2.0f / static_cast<float>(n_rot)));
    const uint32_t pair = n_rot / 2;
    for (uint32_t h = 0; h < n_head; ++h) {
        double ss = 0.0;
        for (uint32_t i = 0; i < dim; ++i) ss += static_cast<double>(q[h * dim + i]) * q[h * dim + i];
        const float inv = 1.0f / std::sqrt(static_cast<float>(ss / dim) + eps);
        for (uint32_t i = 0; i < dim; ++i) {
            if (i >= n_rot) {
                out[h * dim + i] = q[h * dim + i] * inv * q_norm[i];
            } else if (i < pair) {
                const float turn = static_cast<float>(pos) * std::pow(theta_scale, static_cast<float>(i));
                const float theta = has_factors ? turn / factors[i] : turn;
                const float x0 = q[h * dim + i] * inv * q_norm[i];
                const float x1 = q[h * dim + i + pair] * inv * q_norm[i + pair];
                const float c = std::cos(theta);
                const float s = std::sin(theta);
                out[h * dim + i] = x0 * c - x1 * s;
                out[h * dim + i + pair] = x0 * s + x1 * c;
            }
        }
    }
    return out;
}

bool q_rope_case(Device& device, const Gemma4Draft& draft, uint32_t block, uint32_t pos) {
    const auto& spec = draft.spec();
    const auto& b = draft.blocks()[block];
    const uint32_t dim = b.dim;
    const bool has_factors = !b.swa;
    std::vector<float> q_norm(b.attn_q_norm.n);
    std::vector<float> factors(draft.rope_freqs().n);
    b.attn_q_norm.device.download(q_norm.data(), q_norm.size() * sizeof(float));
    draft.rope_freqs().device.download(factors.data(), factors.size() * sizeof(float));

    Rng rng;
    std::vector<float> q(static_cast<size_t>(spec.n_head) * dim);
    for (float& v : q) v = 2.0f * rng.unit() - 1.0f;
    strata::vk::Buffer qd = device.create_buffer(q.size() * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    qd.upload(q.data(), q.size() * sizeof(float));
    strata::vk::Kernel kernel =
        device.create_kernel(q_rope_spv, sizeof(q_rope_spv) / sizeof(uint32_t), 3, sizeof(QRopePush));
    const QRopePush push{dim, b.n_rot, pos, has_factors ? 1u : 0u, spec.eps, spec.base[block]};
    device.dispatch(kernel, {&qd, &b.attn_q_norm.device, &draft.rope_freqs().device}, &push, sizeof push,
                    spec.n_head);
    std::vector<float> got(q.size());
    qd.download(got.data(), got.size() * sizeof(float));
    const std::vector<float> want =
        cpu_qrope(q, q_norm, factors, spec.n_head, dim, b.n_rot, pos, has_factors, spec.eps, spec.base[block]);

    double worst = 0.0;
    double peak = 1.0;
    bool ok = true;
    for (size_t i = 0; i < got.size(); ++i) {
        const double diff = std::fabs(static_cast<double>(got[i]) - want[i]);
        const double tol = 2.0e-4 * std::max(1.0, std::fabs(static_cast<double>(want[i])));
        worst = std::max(worst, diff);
        peak = std::max(peak, std::fabs(static_cast<double>(want[i])));
        if (diff > tol) ok = false;
    }
    std::printf("q_rope block %u (%s, %s, pos %u): worst |diff| %.3g of peak %.3g  %s\n", block,
                b.swa ? "swa" : "full", has_factors ? "factors" : "no factors", pos, worst, peak,
                ok ? "PASSED" : "FAILED");
    return ok;
}

// The target's serial attention, in double, from the formula: the rows max(0, pos+1-span)..pos at row % (ring or
// span), the softmax, the value sum.  No 1/sqrt(dim) and no softcap, as the model's attention has none.
std::vector<float> cpu_attention(const std::vector<float>& q, const std::vector<float>& keys,
                                 const std::vector<float>& vals, uint32_t n_head, uint32_t dim, uint32_t n_kv,
                                 uint32_t per, uint32_t pos, uint32_t span, uint32_t ring) {
    const uint32_t lo = span > 0u && pos + 1u > span ? pos + 1u - span : 0u;
    const uint32_t nk = pos - lo + 1u;
    std::vector<float> out(static_cast<size_t>(n_head) * dim, 0.0f);
    std::vector<double> scores(nk);
    for (uint32_t h = 0; h < n_head; ++h) {
        const uint32_t kv = h / per;
        double mx = -1.0e300;
        for (uint32_t i = 0; i < nk; ++i) {
            const uint32_t j = lo + i;
            const uint32_t row = span > 0u ? j % (ring > 0u ? ring : span) : j;
            const size_t base = (static_cast<size_t>(row) * n_kv + kv) * dim;
            double dot = 0.0;
            for (uint32_t c = 0; c < dim; ++c) dot += static_cast<double>(q[h * dim + c]) * keys[base + c];
            scores[i] = dot;
            mx = std::max(mx, dot);
        }
        double sum = 0.0;
        for (uint32_t i = 0; i < nk; ++i) {
            scores[i] = std::exp(scores[i] - mx);
            sum += scores[i];
        }
        for (uint32_t d = 0; d < dim; ++d) {
            double acc = 0.0;
            for (uint32_t i = 0; i < nk; ++i) {
                const uint32_t j = lo + i;
                const uint32_t row = span > 0u ? j % (ring > 0u ? ring : span) : j;
                acc += scores[i] / sum * vals[(static_cast<size_t>(row) * n_kv + kv) * dim + d];
            }
            out[static_cast<size_t>(h) * dim + d] = static_cast<float>(acc);
        }
    }
    return out;
}

bool attention_case(Device& device) {
    const uint32_t n_head = 16;
    const uint32_t n_kv = 8;
    const uint32_t dim = 256;
    const uint32_t per = 2;
    const uint32_t ring = 1024;   // the target's sliding-window cache
    const uint32_t span = 1023;   // the draft's span: window - 1
    const uint32_t pos = 1029;    // past the ring, so the row set wraps
    Rng rng;
    std::vector<float> q(static_cast<size_t>(n_head) * dim);
    std::vector<float> keys(static_cast<size_t>(ring) * n_kv * dim);
    std::vector<float> vals(keys.size());
    for (float& v : q) v = 2.0f * rng.unit() - 1.0f;
    for (float& v : keys) v = 2.0f * rng.unit() - 1.0f;
    for (float& v : vals) v = 2.0f * rng.unit() - 1.0f;
    const auto make = [&](const std::vector<float>& v) {
        strata::vk::Buffer b = device.create_buffer(v.size() * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
        b.upload(v.data(), v.size() * sizeof(float));
        return b;
    };
    strata::vk::Buffer qd = make(q);
    strata::vk::Buffer kd = make(keys);
    strata::vk::Buffer vd = make(vals);
    strata::vk::Buffer od = device.create_buffer(q.size() * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    strata::vk::Kernel kernel =
        device.create_kernel(attn_gemma4_spv, sizeof(attn_gemma4_spv) / sizeof(uint32_t), 4, sizeof(AttnPush),
                             {2048});
    const AttnPush push{n_kv, dim, pos, span, 0, 0, per, ring};
    device.dispatch(kernel, {&qd, &kd, &vd, &od}, &push, sizeof push, n_head);
    std::vector<float> got(q.size());
    od.download(got.data(), got.size() * sizeof(float));
    const std::vector<float> want = cpu_attention(q, keys, vals, n_head, dim, n_kv, per, pos, span, ring);

    double worst = 0.0;
    double peak = 1.0;
    bool ok = true;
    for (size_t i = 0; i < got.size(); ++i) {
        const double diff = std::fabs(static_cast<double>(got[i]) - want[i]);
        const double tol = 2.0e-4 * std::max(1.0, std::fabs(static_cast<double>(want[i])));
        worst = std::max(worst, diff);
        peak = std::max(peak, std::fabs(static_cast<double>(want[i])));
        if (diff > tol) ok = false;
    }
    std::printf("attention span 1023, ring 1024, pos %u (wrap): worst |diff| %.3g of peak %.3g  %s\n", pos, worst,
                peak, ok ? "PASSED" : "FAILED");
    return ok;
}


// W4b-2: the ring negative control at the attention boundary.  A verify window writes its T K/V rows before the
// earlier rows' attention (the reference's batched shape; this port's --prompt-batch blocked kernel writes a chunk the
// same way).  With ring == window the write of the window's second row lands on the first row's oldest live key;
// with ring == window + T it lands outside the span.  The shader runs on both post-write buffers and is compared with
// cpu_attention on the pre-write history: ring == window must differ (the negative control sees the bug), ring ==
// window + T must agree.
bool ring_write_case(Device& device) {
    const uint32_t n_head = 16;
    const uint32_t n_kv = 8;
    const uint32_t dim = 256;
    const uint32_t per = 2;
    const uint32_t window = 1024;
    const uint32_t T = 4;
    const uint32_t pos = 1030;   // the window's first row; it needs rows 7..1030
    Rng rng;
    std::vector<float> q(static_cast<size_t>(n_head) * dim);
    for (float& v : q) v = 2.0f * rng.unit() - 1.0f;

    const auto make = [&](const std::vector<float>& v) {
        strata::vk::Buffer b = device.create_buffer(v.size() * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
        b.upload(v.data(), v.size() * sizeof(float));
        return b;
    };
    const strata::vk::Kernel kernel =
        device.create_kernel(attn_gemma4_spv, sizeof(attn_gemma4_spv) / sizeof(uint32_t), 4, sizeof(AttnPush),
                             {2048});
    bool ok = true;
    for (const uint32_t ring : {window, window + T}) {
        std::vector<float> keys(static_cast<size_t>(ring) * n_kv * dim);
        std::vector<float> vals(keys.size());
        for (float& v : keys) v = 2.0f * rng.unit() - 1.0f;
        for (float& v : vals) v = 2.0f * rng.unit() - 1.0f;
        const std::vector<float> want = cpu_attention(q, keys, vals, n_head, dim, n_kv, per, pos, window, ring);
        // The window's writes after its first row.  Row pos's own K/V is already the history's row pos (the verify
        // writes it before the attention); the rows after it are new and must not touch a key row pos reads.
        for (uint32_t i = 1; i < T; ++i) {
            const uint32_t slot = (pos + i) % ring;
            for (uint32_t h = 0; h < n_kv; ++h) {
                for (uint32_t d = 0; d < dim; ++d) {
                    const size_t at = (static_cast<size_t>(slot) * n_kv + h) * dim + d;
                    keys[at] = 3.0f + static_cast<float>(i);
                    vals[at] = -3.0f - static_cast<float>(i);
                }
            }
        }
        strata::vk::Buffer qd = make(q);
        strata::vk::Buffer kd = make(keys);
        strata::vk::Buffer vd = make(vals);
        strata::vk::Buffer od =
            device.create_buffer(q.size() * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
        const AttnPush push{n_kv, dim, pos, window, 0, 0, per, ring};
        device.dispatch(kernel, {&qd, &kd, &vd, &od}, &push, sizeof push, n_head);
        std::vector<float> got(q.size());
        od.download(got.data(), got.size() * sizeof(float));
        double worst = 0.0;
        double peak = 1.0;
        bool within = true;
        for (size_t i = 0; i < got.size(); ++i) {
            const double diff = std::fabs(static_cast<double>(got[i]) - want[i]);
            const double tol = 2.0e-4 * std::max(1.0, std::fabs(static_cast<double>(want[i])));
            worst = std::max(worst, diff);
            peak = std::max(peak, std::fabs(static_cast<double>(want[i])));
            if (diff > tol) within = false;
        }
        if (ring == window) {
            ok = check(!within, "ring == window loses a live key row (the negative control sees the bug)") && ok;
            std::printf("ring negative control: ring %u == window, window rows %u..%u: worst |diff| %.3g of peak %.3g"
                        "  %s (the bug is visible)\n",
                        ring, pos, pos + T - 1, worst, peak, !within ? "PASSED" : "FAILED");
        } else {
            ok = check(within, "ring == window + T keeps every live key row") && ok;
            std::printf("ring enlargement: ring %u, window rows %u..%u: worst |diff| %.3g of peak %.3g  %s\n", ring,
                        pos, pos + T - 1, worst, peak, within ? "PASSED" : "FAILED");
        }
    }
    return ok;
}

// --- W4a-2b: the independent CPU reference for one composed draft step ------------------------------------------

// The target token table's Q6_K row, from the format's formula (the same decode as the shader, written from the
// block layout): 210 bytes a 256 values, a half d at 208, 16 int8 scales at 192, and the 6-bit values in ql/qh.
std::vector<float> dequant_q6k_row(const uint8_t* row, uint32_t n, float scale) {
    std::vector<float> out(n);
    for (uint32_t b = 0; b < n / 256; ++b) {
        const uint8_t* blk = row + static_cast<size_t>(b) * 210;
        const float d = half_to_float(static_cast<uint16_t>(blk[208] | (blk[209] << 8)));
        for (uint32_t v = 0; v < 256; ++v) {
            const uint32_t hf = (v >> 7) & 1u;
            const uint32_t g = (v >> 5) & 3u;
            const uint32_t l = v & 31u;
            const uint32_t ql = blk[hf * 64 + (g & 1u) * 32 + l];
            const uint32_t qh = blk[128 + hf * 32 + l];
            const uint32_t nib = (ql >> ((g >> 1u) * 4u)) & 0xFu;
            const int q = static_cast<int>(nib | (((qh >> (g * 2u)) & 3u) << 4)) - 32;
            const uint32_t sc = hf * 8 + l / 16 + g * 2;
            const int s = static_cast<int8_t>(blk[192 + sc]);
            out[static_cast<size_t>(b) * 256 + v] = d * static_cast<float>(s) * static_cast<float>(q) * scale;
        }
    }
    return out;
}

// The first `take_rows` rows of a Q4_0 matrix against x, all from the file bytes and the formula.
std::vector<float> q4_matvec_cpu(const std::vector<uint8_t>& matrix, uint32_t k, uint32_t take_rows,
                                 const std::vector<float>& x) {
    const uint64_t row_bytes = static_cast<uint64_t>(k / 32) * 18;
    if (static_cast<uint64_t>(take_rows) * row_bytes > matrix.size()) {
        throw std::runtime_error("the CPU reference: a short draft matrix");
    }
    std::vector<float> out(take_rows);
    for (uint32_t r = 0; r < take_rows; ++r) {
        const std::vector<float> w = dequant_q4(matrix.data() + static_cast<size_t>(r) * row_bytes, k);
        out[r] = static_cast<float>(dot(w, x));
    }
    return out;
}

std::vector<float> rms_cpu(const std::vector<float>& x, const std::vector<float>& w, uint32_t n, float eps) {
    double ss = 0.0;
    for (uint32_t i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * x[i];
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / n) + eps);
    std::vector<float> out(n);
    for (uint32_t i = 0; i < n; ++i) out[i] = x[i] * inv * w[i];
    return out;
}

float gelu_tanh_cpu(float g, float u) {
    return 0.5f * g * (1.0f + std::tanh(0.7978845608028654f * (g + 0.044715f * g * g * g))) * u;
}

struct CpuDraftStep {
    std::vector<float> logits;
    std::vector<float> h_next;
    int32_t argmax = -1;
};

CpuDraftStep cpu_draft_step(const File& draft_file, const File& target_file, const Gemma4Draft& draft,
                            const strata::vk::Gemma4DraftTarget& target, int32_t token, uint32_t pos,
                            uint32_t draft_rows) {
    const auto& spec = draft.spec();
    const uint32_t A = spec.A;
    const uint32_t E = spec.E;
    const uint32_t n_ff = spec.n_ff;
    const uint32_t n_head = spec.n_head;
    const auto bytes_of = [&](const File& f, const std::string& name) -> std::vector<uint8_t> {
        const Tensor* t = f.find(name);
        if (t == nullptr) throw std::runtime_error("the CPU reference: the file has no " + name);
        return f.read(*t);
    };
    const auto f32_of = [&](const File& f, const std::string& name) -> std::vector<float> {
        const std::vector<uint8_t> b = bytes_of(f, name);
        std::vector<float> v(b.size() / sizeof(float));
        std::memcpy(v.data(), b.data(), v.size() * sizeof(float));
        return v;
    };

    std::vector<float> h(target.n_embd);
    target.hidden->download(h.data(), h.size() * sizeof(float));
    const Tensor* emb_t = target_file.find("token_embd.weight");
    if (emb_t == nullptr) throw std::runtime_error("the CPU reference: the target has no token_embd.weight");
    const uint64_t emb_row_bytes = static_cast<uint64_t>(target.emb_k) / 256 * 210;
    const std::vector<uint8_t> emb_row =
        target_file.read(*emb_t, static_cast<uint64_t>(token) * emb_row_bytes, emb_row_bytes);
    const std::vector<float> emb =
        dequant_q6k_row(emb_row.data(), target.emb_k, std::sqrt(static_cast<float>(target.emb_k)));

    std::vector<float> z(2 * E);
    std::copy(emb.begin(), emb.end(), z.begin());
    std::copy(h.begin(), h.end(), z.begin() + E);
    std::vector<float> x =
        q4_matvec_cpu(bytes_of(draft_file, "nextn.pre_projection.weight"), 2 * E, A, z);

    const std::vector<float> factors = f32_of(draft_file, "rope_freqs.weight");
    for (uint32_t i = 0; i < spec.blocks; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        const DraftBlock& b = draft.blocks()[i];
        const strata::vk::Gemma4DraftTarget::Layer& L = target.layers[b.swa ? 0 : 1];
        std::vector<float> a = rms_cpu(x, f32_of(draft_file, p + "attn_norm.weight"), A, spec.eps);
        std::vector<float> q =
            q4_matvec_cpu(bytes_of(draft_file, p + "attn_q.weight"), A, n_head * b.dim, a);
        q = cpu_qrope(q, f32_of(draft_file, p + "attn_q_norm.weight"), factors, n_head, b.dim, b.n_rot, pos,
                      !b.swa, spec.eps, spec.base[i]);
        const size_t kv_count = static_cast<size_t>(pos) * L.n_kv * L.dim;
        std::vector<float> keys(kv_count), vals(kv_count);
        L.keys->download(keys.data(), kv_count * sizeof(float));
        L.vals->download(vals.data(), kv_count * sizeof(float));
        std::vector<float> att =
            cpu_attention(q, keys, vals, n_head, L.dim, L.n_kv, n_head / L.n_kv, pos - 1,
                          b.swa ? spec.window - 1 : 0u, b.swa ? L.cap : 0u);
        std::vector<float> ao =
            q4_matvec_cpu(bytes_of(draft_file, p + "attn_output.weight"), n_head * L.dim, A, att);
        std::vector<float> cur = rms_cpu(ao, f32_of(draft_file, p + "post_attention_norm.weight"), A, spec.eps);
        for (uint32_t j = 0; j < A; ++j) x[j] += cur[j];
        std::vector<float> u = rms_cpu(x, f32_of(draft_file, p + "ffn_norm.weight"), A, spec.eps);
        std::vector<float> gate = q4_matvec_cpu(bytes_of(draft_file, p + "ffn_gate.weight"), A, n_ff, u);
        std::vector<float> up = q4_matvec_cpu(bytes_of(draft_file, p + "ffn_up.weight"), A, n_ff, u);
        std::vector<float> hact(n_ff);
        for (uint32_t j = 0; j < n_ff; ++j) hact[j] = gelu_tanh_cpu(gate[j], up[j]);
        std::vector<float> f = q4_matvec_cpu(bytes_of(draft_file, p + "ffn_down.weight"), n_ff, A, hact);
        cur = rms_cpu(f, f32_of(draft_file, p + "post_ffw_norm.weight"), A, spec.eps);
        for (uint32_t j = 0; j < A; ++j) x[j] += cur[j];
        const float scale = f32_of(draft_file, p + "layer_output_scale.weight")[0];
        for (uint32_t j = 0; j < A; ++j) x[j] *= scale;
    }

    CpuDraftStep out;
    const std::vector<float> zn = rms_cpu(x, f32_of(draft_file, "output_norm.weight"), A, spec.eps);
    out.logits = q4_matvec_cpu(bytes_of(draft_file, "token_embd.weight"), A, draft_rows, zn);
    out.h_next = q4_matvec_cpu(bytes_of(draft_file, "nextn.post_projection.weight"), A, E, zn);
    out.argmax = 0;
    for (uint32_t i = 1; i < draft_rows; ++i) {
        if (out.logits[i] > out.logits[static_cast<size_t>(out.argmax)]) out.argmax = static_cast<int32_t>(i);
    }
    return out;
}

std::vector<int32_t> top_k(const std::vector<float>& v, size_t k) {
    std::vector<int32_t> idx(v.size());
    for (size_t i = 0; i < v.size(); ++i) idx[i] = static_cast<int32_t>(i);
    const size_t take = std::min(k, idx.size());
    std::partial_sort(idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(take), idx.end(),
                      [&](int32_t a, int32_t b) { return v[static_cast<size_t>(a)] > v[static_cast<size_t>(b)]; });
    idx.resize(take);
    return idx;
}

// W4b-2: the state a rejected window must leave behind.  A plain one-token baseline is snapshotted after rows
// p0..p0+2, then each corrupt-at-depth-N window is run from the prompt again and its state after the last accepted row
// is compared with the baseline's at that row: the normalized hidden, the logits (and so the next bonus), every
// committed full-layer K/V row and every live SWA ring row, downloaded from the target's own buffers.  The next draft
// step then runs from both states and must agree - the check that the next window's draft does not read a rejected
// guess.  The model is loaded once with spec_rows = 4; at ctx 64 the SWA ring is 64 rows, below the 1024-row window,
// so this case never wraps (the wrap is the ring case).
struct RejectionState {
    uint32_t pos = 0;
    std::vector<float> hidden;
    std::vector<float> logits;
    std::vector<float> swa_k, swa_v, full_k, full_v;
};

struct DraftStepSnapshot {
    int32_t argmax = -1;
    std::vector<float> logits;
    std::vector<float> h_next;
};

int32_t argmax_of(const std::vector<float>& v) {
    int32_t best = 0;
    for (size_t i = 1; i < v.size(); ++i) {
        if (v[i] > v[static_cast<size_t>(best)]) best = static_cast<int32_t>(i);
    }
    return best;
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return std::numeric_limits<double>::infinity();
    double worst = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        worst = std::max(worst, std::fabs(static_cast<double>(a[i]) - b[i]));
    }
    return worst;
}

void download_rejection_state(Gemma4Model& model, uint32_t pos, RejectionState& s) {
    const strata::vk::Gemma4DraftTarget t = model.draft_target();
    s.pos = pos;
    s.hidden.assign(t.n_embd, 0.0f);
    t.hidden->download(s.hidden.data(), s.hidden.size() * sizeof(float));
    s.logits.assign(model.vocab(), 0.0f);
    model.logits().download(s.logits.data(), s.logits.size() * sizeof(float));
    const auto rows = [&](const strata::vk::Gemma4DraftTarget::Layer& L, std::vector<float>& k,
                          std::vector<float>& v) {
        const size_t row = static_cast<size_t>(L.n_kv) * L.dim;
        k.assign(static_cast<size_t>(pos + 1) * row, 0.0f);
        v.assign(k.size(), 0.0f);
        L.keys->download(k.data(), k.size() * sizeof(float));
        L.vals->download(v.data(), v.size() * sizeof(float));
    };
    rows(t.layers[0], s.swa_k, s.swa_v);
    rows(t.layers[1], s.full_k, s.full_v);
}

bool rejection_state_case(Device& device, const char* path, const char* draft_path) {
    bool ok = true;
    const int32_t prompt[8] = {2, 818, 5279, 529, 7001, 563, 236761, 107};
    const uint32_t p0 = 8;
    const uint32_t max_depth = 2;   // corrupt the first, the second and the third draft
    try {
        const std::unique_ptr<File> file = File::open(path);
        const std::unique_ptr<File> draft_file = File::open(draft_path);
        strata::vk::Gemma4Params params;
        params.ctx = 64;
        params.spec_rows = 4;   // the window
        params.expert_vram_mib = 4000;
        strata::vk::Gemma4Model model = strata::vk::Gemma4Model::load(*file, device, params);
        Gemma4Draft draft = Gemma4Draft::load(*draft_file, device, 64);
        std::vector<float> logits(model.vocab());
        const auto forward = [&](int32_t id, uint32_t pos) {
            model.forward(id, pos);
            model.logits().download(logits.data(), logits.size() * sizeof(float));
        };
        const auto prefill = [&]() {
            for (uint32_t i = 0; i < 8; ++i) forward(prompt[i], i);
        };

        // The plain baseline: the prompt, then c0..c2 one token at a time, a state and a draft step after each.
        prefill();
        std::vector<int32_t> cont;             // c0..c3: the continuation tokens at p0..p0+3
        std::vector<RejectionState> base;      // the state after rows p0..p0+2
        std::vector<DraftStepSnapshot> base_step;   // the draft step at p0+j+1 with c(j+1)
        cont.push_back(argmax_of(logits));
        for (uint32_t j = 0; j <= max_depth; ++j) {
            forward(cont[j], p0 + j);
            base.emplace_back();
            download_rejection_state(model, p0 + j, base.back());
            const int32_t next = argmax_of(logits);
            cont.push_back(next);
            const DraftStepResult r = draft.step(model.draft_target(), next, p0 + j + 1);
            base_step.push_back({r.argmax, r.logits, r.h_next});
        }

        for (uint32_t depth = 0; depth <= max_depth; ++depth) {
            prefill();   // every forward writes its own row before it is read; the old rows above the prefix are
                         // never read and the same values go back in.
            std::vector<int32_t> window(cont.begin(), cont.begin() + 4);
            window[depth + 1] = (window[depth + 1] + 1) % static_cast<int32_t>(model.vocab());
            std::vector<int32_t> outv(4);
            uint32_t a = 0;
            for (uint32_t i = 0; i < 4; ++i) {
                forward(window[i], p0 + i);
                outv[i] = argmax_of(logits);
                a = i;
                if (i + 1 < 4 && window[i + 1] != outv[i]) break;
            }
            ok = check(a == depth, "rejection state: the corrupted depth is the first mismatch") && ok;
            bool emitted = true;
            for (uint32_t i = 0; i <= a; ++i) emitted = emitted && outv[i] == cont[i + 1];
            ok = check(emitted, "rejection state: the emitted tokens are the baseline's") && ok;
            RejectionState s;
            download_rejection_state(model, p0 + a, s);
            const RejectionState& b = base[depth];
            const double dh = max_abs_diff(s.hidden, b.hidden);
            const double dl = max_abs_diff(s.logits, b.logits);
            const double dswa = std::max(max_abs_diff(s.swa_k, b.swa_k), max_abs_diff(s.swa_v, b.swa_v));
            const double dfull = std::max(max_abs_diff(s.full_k, b.full_k), max_abs_diff(s.full_v, b.full_v));
            const bool state_ok = dh <= 1.0e-6 && dl <= 1.0e-6 && dswa <= 1.0e-6 && dfull <= 1.0e-6;
            ok = check(state_ok,
                       "rejection state: hidden, logits and every committed full/SWA row equal the baseline") && ok;
            const DraftStepResult r = draft.step(model.draft_target(), cont[depth + 1], p0 + a + 1);
            const DraftStepSnapshot& bs = base_step[depth];
            const double dlog = max_abs_diff(r.logits, bs.logits);
            const double dhn = max_abs_diff(r.h_next, bs.h_next);
            const bool draft_ok = r.argmax == bs.argmax && dlog <= 1.0e-6 && dhn <= 1.0e-6;
            ok = check(draft_ok, "rejection state: the next draft step agrees with the baseline state") && ok;
            std::printf("rejection depth %u: pos %u, emitted %u, |hidden| %.3g |logits| %.3g |swa| %.3g |full| %.3g, "
                        "next draft %d/%d |logits| %.3g |h| %.3g  %s\n",
                        depth, p0 + a, a + 1, dh, dl, dswa, dfull, r.argmax, bs.argmax, dlog, dhn,
                        (state_ok && draft_ok) ? "PASSED" : "FAILED");
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAILED: the rejection state case failed: %s\n", error.what());
        ok = false;
    }
    return ok;
}

// W4c: the batched verify's state at rejection.  The model is loaded with --prompt-batch 32 so the batch graph (and
// verify_batch) exists; the baseline is one token at a time through the same graph, and the verify is one
// graph_batch(4).  After a corrupt-at-depth-N window the test compares the accepted hidden row, the logits (and the
// next bonus), every committed full-layer row and every live SWA row, and the next draft step.  At ctx 64 the ring is
// 64 rows, so the verify's rows after the accepted prefix cannot overwrite the prefix (the wrap is the hand run).
bool batched_verify_case(Device& device, const char* path, const char* draft_path) {
    bool ok = true;
    const int32_t prompt[8] = {2, 818, 5279, 529, 7001, 563, 236761, 107};
    const uint32_t p0 = 8;
    const uint32_t max_depth = 2;
    try {
        const std::unique_ptr<File> file = File::open(path);
        const std::unique_ptr<File> draft_file = File::open(draft_path);
        strata::vk::Gemma4Params params;
        params.ctx = 64;
        params.spec_rows = 4;
        params.prompt_batch = 32;   // the batch buffers verify_batch needs
        params.expert_vram_mib = 4000;
        strata::vk::Gemma4Model model = strata::vk::Gemma4Model::load(*file, device, params);
        Gemma4Draft draft = Gemma4Draft::load(*draft_file, device, 64);
        std::vector<float> logits(model.vocab());
        const auto forward = [&](int32_t id, uint32_t pos) {
            model.forward(id, pos);
            model.logits().download(logits.data(), logits.size() * sizeof(float));
        };
        const auto prefill = [&]() {
            for (uint32_t i = 0; i < 8; ++i) forward(prompt[i], i);
        };

        // The plain baseline through the same batch graph: c0..c2 one token a time, a state and a draft step after each.
        prefill();
        std::vector<int32_t> cont;
        std::vector<RejectionState> base;
        std::vector<DraftStepSnapshot> base_step;
        cont.push_back(argmax_of(logits));
        for (uint32_t j = 0; j <= max_depth; ++j) {
            forward(cont[j], p0 + j);
            base.emplace_back();
            download_rejection_state(model, p0 + j, base.back());
            const int32_t next = argmax_of(logits);
            cont.push_back(next);
            const DraftStepResult r = draft.step(model.draft_target(), next, p0 + j + 1);
            base_step.push_back({r.argmax, r.logits, r.h_next});
        }

        for (uint32_t depth = 0; depth <= max_depth; ++depth) {
            prefill();
            std::vector<int32_t> window(cont.begin(), cont.begin() + 4);
            window[depth + 1] = (window[depth + 1] + 1) % static_cast<int32_t>(model.vocab());
            std::vector<int32_t> argmax;
            std::vector<float> vlogits, vhidden;
            model.verify_batch(window.data(), p0, 4, argmax, vlogits, vhidden);
            uint32_t a = 0;
            for (uint32_t i = 0; i < 4; ++i) {
                a = i;
                if (i + 1 < 4 && window[i + 1] != argmax[i]) break;
            }
            ok = check(a == depth, "batched verify: the corrupted depth is the first mismatch") && ok;
            bool emitted = true;
            for (uint32_t i = 0; i <= a; ++i) emitted = emitted && argmax[i] == cont[i + 1];
            ok = check(emitted, "batched verify: the per-row argmax is the baseline's continuation") && ok;

            RejectionState s;
            download_rejection_state(model, p0 + a, s);
            const size_t hbase = static_cast<size_t>(a) * model.n_embd();
            const size_t lbase = static_cast<size_t>(a) * model.vocab();
            s.hidden.assign(vhidden.begin() + hbase, vhidden.begin() + hbase + model.n_embd());
            s.logits.assign(vlogits.begin() + lbase, vlogits.begin() + lbase + model.vocab());
            const RejectionState& b = base[depth];
            const double dh = max_abs_diff(s.hidden, b.hidden);
            const double dl = max_abs_diff(s.logits, b.logits);
            const double dswa = std::max(max_abs_diff(s.swa_k, b.swa_k), max_abs_diff(s.swa_v, b.swa_v));
            const double dfull = std::max(max_abs_diff(s.full_k, b.full_k), max_abs_diff(s.full_v, b.full_v));
            const bool state_ok = dh <= 1.0e-5 && dl <= 1.0e-5 && dswa <= 1.0e-5 && dfull <= 1.0e-5;
            ok = check(state_ok,
                       "batched verify: the accepted hidden/logits and every committed full/SWA row equal the baseline")
                 && ok;

            const DraftStepResult r = draft.step(model.draft_target(), cont[depth + 1], p0 + a + 1,
                                                 vhidden.data() + hbase);
            const DraftStepSnapshot& bs = base_step[depth];
            const double dlog = max_abs_diff(r.logits, bs.logits);
            const double dhn = max_abs_diff(r.h_next, bs.h_next);
            const bool draft_ok = r.argmax == bs.argmax && dlog <= 1.0e-5 && dhn <= 1.0e-5;
            ok = check(draft_ok, "batched verify: the next draft step agrees with the baseline state") && ok;
            std::printf("batched verify depth %u: pos %u, emitted %u, |hidden| %.3g |logits| %.3g |swa| %.3g |full| "
                        "%.3g, next draft %d/%d |logits| %.3g |h| %.3g  %s\n",
                        depth, p0 + a, a + 1, dh, dl, dswa, dfull, r.argmax, bs.argmax, dlog, dhn,
                        (state_ok && draft_ok) ? "PASSED" : "FAILED");
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAILED: the batched verify case failed: %s\n", error.what());
        ok = false;
    }
    return ok;
}

bool target_accessor_case(Device& device, const char* path, const char* draft_path) {
    bool ok = true;
    const std::unique_ptr<File> file = File::open(path);
    strata::vk::Gemma4Params params;
    params.ctx = 64;
    params.expert_vram_mib = 4000;   // leave room for the draft's 225 MB on an 8 GiB card
    const int32_t ids[8] = {2, 818, 5279, 529, 7001, 563, 236761, 107};
    int32_t ids33[33];
    for (uint32_t i = 0; i < 33; ++i) ids33[i] = ids[i % 8];
    std::vector<float> serial_hidden;
    std::vector<float> serial_hidden33;
    try {
        strata::vk::Gemma4Model model = strata::vk::Gemma4Model::load(*file, device, params);
        uint32_t pos = 0;
        for (const int32_t id : ids) model.forward(id, pos++);
        const strata::vk::Gemma4DraftTarget t = model.draft_target();
        ok = check(t.token_embd != nullptr && t.emb_rows == 262144 && t.emb_k == 2816,
                   "draft_target: the Q6_K token table is 262144 x 2816") && ok;
        ok = check(t.hidden != nullptr && t.n_embd == 2816 && t.window == 1024 && t.ctx == 64,
                   "draft_target: the normalized hidden state and the 1024/64 window/ctx") && ok;
        ok = check(t.layers[0].swa && t.layers[0].n_kv == 8 && t.layers[0].dim == 256 && t.layers[0].cap == 1024,
                   "draft_target: layers[0] is the target's last SWA layer (28)") && ok;
        ok = check(!t.layers[1].swa && t.layers[1].n_kv == 2 && t.layers[1].dim == 512 && t.layers[1].cap == 64,
                   "draft_target: layers[1] is the target's last full layer (29)") && ok;
        serial_hidden.assign(t.n_embd, 0.0f);
        t.hidden->download(serial_hidden.data(), serial_hidden.size() * sizeof(float));
        double energy = 0.0;
        for (const float v : serial_hidden) energy += static_cast<double>(v) * v;
        ok = check(energy > 2.0e4 && energy < 3.5e4,
                   "draft_target: the serial hidden is the measured 8-token state (energy 2.6e4)") && ok;
        ok = check(std::fabs(serial_hidden[0] - 1.7026f) < 2.0e-3f &&
                       std::fabs(serial_hidden[1] + 0.7684f) < 2.0e-3f &&
                       std::fabs(serial_hidden[2] + 2.4567f) < 2.0e-3f,
                   "draft_target: the serial hidden's first three values are 1.7026/-0.7684/-2.4567") && ok;
        std::printf("draft_target serial: hidden[0..2] %.4f %.4f %.4f, energy %.6g\n", serial_hidden[0],
                    serial_hidden[1], serial_hidden[2], energy);

        // W4a-2b: one composed draft step at the target's next position, against the formula-based CPU reference.
        const std::unique_ptr<File> draft_file = File::open(draft_path);
        Gemma4Draft draft = Gemma4Draft::load(*draft_file, device, 64);
        const int32_t step_token = 818;
        const uint32_t step_pos = pos;   // the target's next position; its cache holds 0..pos-1
        for (uint32_t i = 0; i < draft.spec().blocks; ++i) {
            const DraftBlock& b = draft.blocks()[i];
            const uint32_t layer = b.swa ? 28u : 29u;
            const uint32_t span = b.swa ? draft.spec().window - 1 : step_pos - 1;
            std::printf("draft step block %u -> target layer %u (%s), span %u, ring %u\n", i, layer,
                        b.swa ? "swa" : "full", span, b.swa ? 1024u : 0u);
        }
        const DraftStepResult got = draft.step(t, step_token, step_pos);
        const CpuDraftStep want =
            cpu_draft_step(*draft_file, *file, draft, t, step_token, step_pos, draft.draft_rows());
        const std::vector<int32_t> got_top = top_k(got.logits, 5);
        const std::vector<int32_t> want_top = top_k(want.logits, 5);
        double logit_peak = 1.0;
        double logit_diff = 0.0;
        for (size_t i = 0; i < got.logits.size(); ++i) {
            logit_peak = std::max(logit_peak, std::fabs(static_cast<double>(want.logits[i])));
            logit_diff = std::max(logit_diff, std::fabs(static_cast<double>(got.logits[i]) - want.logits[i]));
        }
        double h_peak = 1.0;
        double h_diff = 0.0;
        for (size_t i = 0; i < got.h_next.size(); ++i) {
            h_peak = std::max(h_peak, std::fabs(static_cast<double>(want.h_next[i])));
            h_diff = std::max(h_diff, std::fabs(static_cast<double>(got.h_next[i]) - want.h_next[i]));
        }
        std::printf("draft step token %d pos %u: argmax %d/%d, top5 %d %d %d %d %d / %d %d %d %d %d, "
                    "logit |diff| %.3g of peak %.3g, h_next |diff| %.3g of peak %.3g\n",
                    step_token, step_pos, got.argmax, want.argmax, got_top[0], got_top[1], got_top[2], got_top[3],
                    got_top[4], want_top[0], want_top[1], want_top[2], want_top[3], want_top[4], logit_diff,
                    logit_peak, h_diff, h_peak);
        ok = check(got.argmax == want.argmax, "the draft step's argmax equals the CPU reference") && ok;
        ok = check(got_top == want_top, "the draft step's top-5 equals the CPU reference") && ok;
        ok = check(logit_diff <= 2.0e-3 * logit_peak, "the draft step's logits are within 2e-3 of peak") && ok;
        ok = check(h_diff <= 2.0e-3 * h_peak, "the draft step's h_next is within 2e-3 of peak") && ok;

        for (uint32_t i = 8; i < 33; ++i) model.forward(ids33[i], i);
        serial_hidden33.assign(t.n_embd, 0.0f);
        t.hidden->download(serial_hidden33.data(), serial_hidden33.size() * sizeof(float));
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAILED: the target accessor failed: %s\n", error.what());
        return false;
    }

    // The same tokens through --prompt-batch 32: the batched head writes hiddenb, so the accessor must expose the
    // same last-token hidden state (W4A2-1).  The grouped-GEMM arithmetic may differ in the last bits; the test
    // requires the state to be non-zero and within 1% of the serial one, which is the documented last-row equivalence.
    try {
        strata::vk::Gemma4Params batch = params;
        batch.prompt_batch = 64;   // room for the 33-token chunk below (the threshold is 32)
        strata::vk::Gemma4Model model = strata::vk::Gemma4Model::load(*file, device, batch);
        model.forward_batch(ids, 0, 8);
        const strata::vk::Gemma4DraftTarget t = model.draft_target();
        std::vector<float> hidden(t.n_embd);
        t.hidden->download(hidden.data(), hidden.size() * sizeof(float));
        double energy = 0.0;
        for (const float v : hidden) energy += static_cast<double>(v) * v;
        double peak = 1.0;
        double max_diff = 0.0;
        for (size_t i = 0; i < hidden.size(); ++i) {
            peak = std::max(peak, std::fabs(static_cast<double>(serial_hidden[i])));
            max_diff = std::max(max_diff, std::fabs(static_cast<double>(hidden[i]) - serial_hidden[i]));
        }
        ok = check(energy > 0.0, "draft_target: the batched hidden state is written") && ok;
        ok = check(max_diff <= 1.0e-3 * peak,
                   "draft_target: the batched hidden equals the serial last-token state within 1e-3 of peak") && ok;
        std::printf("draft_target batched: hidden[0..2] %.4f %.4f %.4f, energy %.6g; |serial-batched| %.3g of peak %.3g\n",
                    hidden[0], hidden[1], hidden[2], energy, max_diff, peak);

        // W4A2-5: a 33-token chunk (>= kBatchThreshold) writes 33 rows into hiddenb and the batched head copies row
        // 32, so the accessor must return the last token of the chunk, not row 0 or a zero buffer.
        model.forward_batch(ids33, 0, 33);
        const strata::vk::Gemma4DraftTarget t33 = model.draft_target();
        std::vector<float> hidden33(t33.n_embd);
        t33.hidden->download(hidden33.data(), hidden33.size() * sizeof(float));
        double energy33 = 0.0;
        for (const float v : hidden33) energy33 += static_cast<double>(v) * v;
        double peak33 = 1.0;
        double diff33 = 0.0;
        for (size_t i = 0; i < hidden33.size(); ++i) {
            peak33 = std::max(peak33, std::fabs(static_cast<double>(serial_hidden33[i])));
            diff33 = std::max(diff33, std::fabs(static_cast<double>(hidden33[i]) - serial_hidden33[i]));
        }
        ok = check(energy33 > 0.0, "draft_target: the 33-token chunk's last-row hidden is written") && ok;
        ok = check(diff33 <= 1.0e-2 * peak33,
                   "draft_target: the 33-token chunk's hidden is the serial 33-token state within 1e-2 of peak") && ok;
        std::printf("draft_target 33-token chunk: hidden[0..2] %.4f %.4f %.4f, energy %.6g; |serial-batched| %.3g of peak %.3g\n",
                    hidden33[0], hidden33[1], hidden33[2], energy33, diff33, peak33);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAILED: the --prompt-batch accessor failed: %s\n", error.what());
        ok = false;
    }

    // The fp16 cache: the draft step is fp32-only, and the view must say so rather than let a caller read halves as
    // floats.
    try {
        strata::vk::Gemma4Params fp = params;
        fp.kv_fp16 = true;
        strata::vk::Gemma4Model model = strata::vk::Gemma4Model::load(*file, device, fp);
        try {
            (void)model.draft_target();
            ok = check(false, "draft_target refuses a --kv fp16 model") && ok;
        } catch (const std::exception& error) {
            const std::string message = error.what();
            std::printf("draft_target fp16 refusal: %s\n", message.c_str());
            ok = check(message.find("fp16") != std::string::npos, "draft_target refuses a --kv fp16 model") && ok;
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAILED: the fp16 target did not load: %s\n", error.what());
        ok = false;
    }
    return ok;
}

}  // namespace

int main() {
    bool ok = true;

    // Wrong architecture, host-only: the file says "gemma4" and has no tensors.  The writer is closed before the
    // reader opens the file.
    {
        const auto path = std::filesystem::temp_directory_path() / "strata-vulkan-w4a-wrong-arch.gguf";
        {
            Writer w(path);
            w.bytes("GGUF", 4);
            w.u32(3);
            w.u64(0);   // tensors
            w.u64(1);   // metadata entries
            w.str("general.architecture");
            w.u32(8);   // string
            w.str("gemma4");
            w.pad_to(32);
        }
        try {
            const std::unique_ptr<File> file = File::open(path.string());
            const std::string message = refusal([&] { (void)Gemma4Draft::read_spec(*file); });
            std::printf("refusal wrong architecture: %s\n", message.c_str());
            ok = check(message.find("architecture") != std::string::npos, "a wrong architecture is refused") && ok;
        } catch (const std::exception& error) {
            std::fprintf(stderr, "FAILED: the synthetic wrong-architecture file did not open: %s\n", error.what());
            ok = false;
        }
        std::error_code ignored;
        std::filesystem::remove(path, ignored);
    }

    const char* draft_env = std::getenv("STRATA_VK_DRAFT");
    if (draft_env == nullptr || *draft_env == '\0') {
        std::fprintf(stderr, "STRATA_VK_DRAFT is not set: skipping the draft loader and Q4_0 card checks\n");
        return 77;
    }
    std::unique_ptr<Device> device;
    try {
        device = Device::create(-1);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "SKIPPED: no usable Vulkan compute device: %s\n", error.what());
        return 77;
    }
    std::printf("device: %s\n", device->name().c_str());

    std::unique_ptr<File> file;
    try {
        file = File::open(draft_env);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAILED: cannot open the draft file: %s\n", error.what());
        return 1;
    }

    strata::vk::DraftSpec spec;
    try {
        spec = Gemma4Draft::read_spec(*file);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAILED: the real draft file's metadata is refused: %s\n", error.what());
        return 1;
    }
    std::printf("draft: %u blocks, A %u, E %u, ff %u, heads %u, vocab %u, window %u, eps %.3g\n", spec.blocks,
                spec.A, spec.E, spec.n_ff, spec.n_head, spec.vocab, spec.window, spec.eps);
    for (uint32_t i = 0; i < spec.blocks; ++i) {
        std::printf("  block %u: %s, n_kv %u, dim %u, n_rot %u, base %.0f\n", i, spec.swa[i] ? "swa" : "full",
                    spec.n_kv[i], spec.dim[i], spec.n_rot[i], spec.base[i]);
    }
    ok = check(spec.blocks == 4 && spec.A == 1024 && spec.E == 2816 && spec.n_ff == 8192 && spec.n_head == 16,
               "the real draft metadata matches the contract") && ok;
    ok = check(spec.dim[0] == 256 && spec.dim[3] == 512 && spec.n_rot[0] == 256 && spec.n_rot[3] == 512,
               "the real draft head widths and rope dimensions match") && ok;

    try {
        Gemma4Draft::validate_tensors(file->tensors(), spec);
        std::printf("the real 49-tensor table matches the contract\n");
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAILED: the real draft tensor table is refused: %s\n", error.what());
        ok = false;
    }
    ok = check(file->tensor_count() == 49, "the draft file has 49 tensors") && ok;

    // Missing tensor: keep the file's list, drop one row; the count check names it.
    {
        std::vector<Tensor> tensors = file->tensors();
        for (size_t i = 0; i < tensors.size(); ++i) {
            if (tensors[i].name == "blk.2.attn_q.weight") {
                tensors.erase(tensors.begin() + static_cast<std::ptrdiff_t>(i));
                break;
            }
        }
        const std::string message = refusal([&] { Gemma4Draft::validate_tensors(tensors, spec); });
        std::printf("refusal missing tensor: %s\n", message.c_str());
        ok = check(message.find("48") != std::string::npos || message.find("blk.2.attn_q.weight") != std::string::npos,
                   "a missing tensor is refused") && ok;
    }

    // Wrong shape: blk.1.ffn_down.weight's first dimension is shortened.
    {
        std::vector<Tensor> tensors = file->tensors();
        for (Tensor& t : tensors) {
            if (t.name == "blk.1.ffn_down.weight") t.dims[0] = 512;
        }
        const std::string message = refusal([&] { Gemma4Draft::validate_tensors(tensors, spec); });
        std::printf("refusal wrong shape: %s\n", message.c_str());
        ok = check(message.find("blk.1.ffn_down.weight") != std::string::npos, "a wrong shape is refused") && ok;
    }

    // Wrong type: blk.3.attn_q.weight claims F32.
    {
        std::vector<Tensor> tensors = file->tensors();
        for (Tensor& t : tensors) {
            if (t.name == "blk.3.attn_q.weight") t.type = Type::F32;
        }
        const std::string message = refusal([&] { Gemma4Draft::validate_tensors(tensors, spec); });
        std::printf("refusal wrong type: %s\n", message.c_str());
        ok = check(message.find("blk.3.attn_q.weight") != std::string::npos && message.find("F32") != std::string::npos,
                   "a wrong type is refused") && ok;
    }

    // The real load: 49 uploads, the contract's shapes, the draft_vocab limit.
    try {
        Gemma4Draft draft = Gemma4Draft::load(*file, *device, 64);
        const auto& stats = draft.stats();
        std::printf("loaded %llu tensors, %.1f MB in %.2f s; draft_rows %u\n",
                    static_cast<unsigned long long>(stats.uploads),
                    static_cast<double>(stats.bytes) / (1024.0 * 1024.0), stats.load_seconds, draft.draft_rows());
        uint64_t tensor_bytes = 0;
        for (const Tensor& t : file->tensors()) tensor_bytes += t.bytes;
        ok = check(stats.uploads == 45, "the loader uploads the 45 device tensors") && ok;
        ok = check(stats.bytes == tensor_bytes, "the loader's byte count covers all 49 tensors") && ok;
        ok = check(draft.draft_rows() == 64, "--draft-vocab 64 keeps 64 rows") && ok;
        ok = check(draft.token_embd().rows == 262144 && draft.token_embd().k == 1024 &&
                       draft.token_embd().row_bytes == 576,
                   "token_embd is 262144 rows of 1024 Q4_0 values") && ok;
        ok = check(draft.blocks().size() == 4, "the draft has four blocks") && ok;
        ok = check(draft.blocks()[0].attn_q.rows == 4096 && draft.blocks()[0].attn_q.k == 1024,
                   "block 0's attn_q is 16 * 256 rows of 1024") && ok;
        ok = check(draft.blocks()[3].attn_q.rows == 8192 && draft.blocks()[3].attn_q.k == 1024,
                   "block 3's attn_q is 16 * 512 rows of 1024") && ok;
        ok = check(draft.blocks()[0].n_rot == 256 && draft.blocks()[3].n_rot == 512,
                   "the draft blocks' rope dimensions are 256/512") && ok;
        ok = check(draft.blocks()[0].swa && !draft.blocks()[3].swa, "the draft's last block is full, the others SWA") &&
             ok;
        ok = check(draft.pre_projection().k == 5632 && draft.pre_projection().rows == 1024,
                   "pre_projection is 1024 x 5632") && ok;
        ok = check(draft.post_projection().k == 1024 && draft.post_projection().rows == 2816,
                   "post_projection is 2816 x 1024") && ok;
        const std::array<float, 4> out_scales = {0.296875f, 0.515625f, 0.53515625f, 0.42578125f};
        for (uint32_t i = 0; i < 4; ++i) {
            ok = check(std::fabs(draft.blocks()[i].out_scale - out_scales[i]) < 1e-9f,
                       "the four layer_output_scale values are 0.296875/0.515625/0.53515625/0.42578125") && ok;
        }
        const Tensor* freqs = file->find("rope_freqs.weight");
        if (freqs == nullptr || freqs->bytes != 256 * sizeof(float)) {
            std::fprintf(stderr, "FAILED: the draft has no F32 rope_freqs.weight of 256 values\n");
            ok = false;
        } else {
            const std::vector<uint8_t> bytes = file->read(*freqs);
            std::array<float, 256> fv{};
            std::memcpy(fv.data(), bytes.data(), bytes.size());
            bool ones = true;
            bool big = true;
            for (size_t i = 0; i < 64; ++i) ones = ones && fv[i] == 1.0f;
            for (size_t i = 64; i < 256; ++i) big = big && fv[i] > 1.0e29f;
            ok = check(ones && big, "rope_freqs is 64 ones then 192 x 1e30") && ok;
            std::printf("rope_freqs: [0] %.1f, [63] %.1f, [64] %.3g, [255] %.3g\n", fv[0], fv[63], fv[64],
                        fv[255]);
        }
        // The whole assistant token table is uploaded (144 MiB); the step's proposal matvec will read draft_rows().
        std::printf("token_embd: %u rows uploaded; the proposal matvec reads the first %u\n", draft.token_embd().rows,
                    draft.draft_rows());
        ok = q_rope_case(*device, draft, 0, 5) && ok;
        ok = q_rope_case(*device, draft, 3, 5) && ok;
        ok = q_rope_case(*device, draft, 0, 1029) && ok;
        ok = q_rope_case(*device, draft, 3, 1029) && ok;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAILED: the real draft load failed: %s\n", error.what());
        ok = false;
    }

    // The Q4_0 matvec: synthetic scales first, then slices of the real tensors.
    ok = synthetic_case(*device, 64, 2, 0x3800, "d=+0.5") && ok;
    ok = synthetic_case(*device, 1024, 3, 0xB400, "d=-0.25") && ok;
    ok = synthetic_case(*device, 5632, 2, 0x7BFF, "d=65504") && ok;
    ok = synthetic_case(*device, 1024, 2, 0xFBFF, "d=-65504") && ok;
    ok = synthetic_case(*device, 1024, 2, 0x0001, "d=5.96e-8") && ok;
    ok = synthetic_case(*device, 1024, 2, 0x03FF, "d=6.10e-5") && ok;
    ok = synthetic_case(*device, 1024, 2, 0x0000, "d=0") && ok;
    ok = real_tensor_case(*device, *file, "blk.0.attn_q.weight", 0, 4, "blk.0.attn_q") && ok;
    ok = real_tensor_case(*device, *file, "nextn.pre_projection.weight", 0, 2, "nextn.pre") && ok;
    ok = real_tensor_case(*device, *file, "token_embd.weight", 1000, 2, "token_embd") && ok;

    ok = attention_case(*device) && ok;
    ok = ring_write_case(*device) && ok;

    const char* target_env = std::getenv("STRATA_VK_MODEL");
    if (target_env == nullptr || *target_env == '\0') {
        std::fprintf(stderr, "STRATA_VK_MODEL is not set: the target accessor is skipped\n");
    } else {
        ok = target_accessor_case(*device, target_env, draft_env) && ok;
        ok = rejection_state_case(*device, target_env, draft_env) && ok;
        ok = batched_verify_case(*device, target_env, draft_env) && ok;
    }

    std::printf("\n%s\n", ok ? "PASSED" : "FAILED");
    return ok ? 0 : 1;
}
