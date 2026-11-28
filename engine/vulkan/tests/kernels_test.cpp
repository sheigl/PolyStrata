// kernels_test.cpp - the Vulkan port's first kernels against a CPU reference, then a benchmark of the decode
// matvec on the card.
//
// The reference decodes the GGUF blocks exactly as ggml's dequantize_row_q4_K / dequantize_row_q8_0 do, so the
// numbers a future engine port reads from the card are checked against the file format, not against the same
// shader twice.  Build: see engine/vulkan/README.md.  Exit 0 passed, 1 failed, 77 no Vulkan device.
#include "runtime.hpp"

#include "add.h"
#include "embed_row.h"
#include "matvec_f32.h"
#include "matvec_nvfp4.h"
#include "matvec_q4_k.h"
#include "matvec_q5_0.h"
#include "matvec_q6_k.h"
#include "matvec_q8_0.h"
#include "rms_norm.h"
#include "router_topk.h"
#include "silu_mul.h"

#include <algorithm>
#include <chrono>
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

// ---- halves -------------------------------------------------------------------------------------------------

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

// ---- the file's block layouts -------------------------------------------------------------------------------

constexpr uint32_t kQkK = 256;
constexpr uint32_t kQk8 = 32;

struct Q4KBlock {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};
static_assert(sizeof(Q4KBlock) == 144, "Q4_K block is 144 bytes");

struct Q8Block {
    uint16_t d;
    int8_t qs[32];
};
static_assert(sizeof(Q8Block) == 34, "Q8_0 block is 34 bytes");

struct NvFp4Block {
    uint8_t d[4];
    uint8_t qs[32];
};
static_assert(sizeof(NvFp4Block) == 36, "NVFP4 block is 36 bytes");

void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = static_cast<uint8_t>((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

// Q6_K: two 128-value halves, each value 6 bits from a low nibble and two high bits, a byte scale a 16-value group.
double q6_k_row_dot(const uint8_t* row, const float* x, uint32_t k) {
    double sum = 0.0;
    for (uint32_t b = 0; b < k / 256; ++b) {
        const uint8_t* block = row + static_cast<size_t>(b) * 210;
        const uint8_t* ql = block;
        const uint8_t* qh = block + 128;
        const int8_t* sc = reinterpret_cast<const int8_t*>(block + 192);
        const double d = h2f(static_cast<uint16_t>(block[208] | (block[209] << 8)));
        for (int hf = 0; hf < 2; ++hf) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int q1 = static_cast<int>((ql[l] & 0xFu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                const int q2 = static_cast<int>((ql[l + 32] & 0xFu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                const int q3 = static_cast<int>((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
                const int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
                const uint32_t base = b * 256 + hf * 128;
                sum += d * sc[is + 0] * q1 * static_cast<double>(x[base + l]);
                sum += d * sc[is + 2] * q2 * static_cast<double>(x[base + 32 + l]);
                sum += d * sc[is + 4] * q3 * static_cast<double>(x[base + 64 + l]);
                sum += d * sc[is + 6] * q4 * static_cast<double>(x[base + 96 + l]);
            }
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
    return sum;
}

// Q5_0: a half scale, four bytes of high bits (little-endian), sixteen bytes of low nibbles; value minus sixteen.
double q5_0_row_dot(const uint8_t* row, const float* x, uint32_t k) {
    double sum = 0.0;
    for (uint32_t b = 0; b < k / 32; ++b) {
        const uint8_t* block = row + static_cast<size_t>(b) * 22;
        const double d = h2f(static_cast<uint16_t>(block[0] | (block[1] << 8)));
        uint32_t qh = 0;
        std::memcpy(&qh, block + 2, sizeof(qh));
        for (int j = 0; j < 16; ++j) {
            const int x0 = static_cast<int>((block[6 + j] & 0xFu) | (((qh >> j) & 1u) << 4)) - 16;
            const int x1 = static_cast<int>((block[6 + j] >> 4) | (((qh >> (j + 16)) & 1u) << 4)) - 16;
            sum += d * x0 * static_cast<double>(x[b * 32 + j]);
            sum += d * x1 * static_cast<double>(x[b * 32 + 16 + j]);
        }
    }
    return sum;
}

double q4k_row_dot(const uint8_t* row, const float* x, uint32_t k) {
    double dot = 0.0;
    const uint32_t blocks = k / kQkK;
    for (uint32_t b = 0; b < blocks; ++b) {
        Q4KBlock block;
        std::memcpy(&block, row + b * sizeof(Q4KBlock), sizeof(block));
        const double d = h2f(block.d);
        const double dmin = h2f(block.dmin);
        for (int j = 0; j < 8; ++j) {
            uint8_t sc = 0;
            uint8_t mn = 0;
            get_scale_min_k4(j, block.scales, &sc, &mn);
            for (int l = 0; l < 32; ++l) {
                const uint8_t byte = block.qs[(j / 2) * 32 + l];
                const int q = (j & 1) ? (byte >> 4) : (byte & 0xF);
                dot += (d * sc * q - dmin * mn) * static_cast<double>(x[b * kQkK + j * 32 + l]);
            }
        }
    }
    return dot;
}

double q8_row_dot(const uint8_t* row, const float* x, uint32_t k) {
    double dot = 0.0;
    const uint32_t blocks = k / kQk8;
    for (uint32_t b = 0; b < blocks; ++b) {
        Q8Block block;
        std::memcpy(&block, row + b * sizeof(Q8Block), sizeof(block));
        const double d = h2f(block.d);
        for (int i = 0; i < 32; ++i) {
            dot += d * static_cast<double>(block.qs[i]) * static_cast<double>(x[b * kQk8 + i]);
        }
    }
    return dot;
}

float ue4m3(uint8_t x) {
    if (x == 0 || x == 0x7F) {
        return 0.0f;
    }
    const int e = (x >> 3) & 0xF;
    const int m = x & 7;
    const float raw = e == 0 ? std::ldexp(static_cast<float>(m), -9)
                             : (1.0f + static_cast<float>(m) / 8.0f) * std::exp2(static_cast<float>(e - 7));
    return raw * 0.5f;
}

int e2m1(uint8_t q) {
    const uint8_t p = q & 7u;
    const int mag = p == 5 ? 6 : (p == 6 ? 8 : (p == 7 ? 12 : p));
    return (q & 8u) != 0 ? -mag : mag;
}

double nvfp4_row_dot(const uint8_t* row, const float* x, uint32_t k) {
    double dot = 0.0;
    const uint32_t blocks = k / 64;
    for (uint32_t b = 0; b < blocks; ++b) {
        NvFp4Block block;
        std::memcpy(&block, row + b * sizeof(NvFp4Block), sizeof(block));
        for (uint32_t s = 0; s < 4; ++s) {
            const float sc = ue4m3(block.d[s]);
            for (int j = 0; j < 8; ++j) {
                const uint8_t q = block.qs[s * 8 + j];
                dot += static_cast<double>(e2m1(q & 0xF)) * sc * x[b * 64 + s * 16 + j];
                dot += static_cast<double>(e2m1(q >> 4)) * sc * x[b * 64 + s * 16 + j + 8];
            }
        }
    }
    return dot;
}

// ---- helpers ------------------------------------------------------------------------------------------------

bool close(double got, double want, double abs_tol, double rel_tol) {
    const double scale = std::max(1.0, std::fabs(want));
    return std::fabs(got - want) <= abs_tol * scale + rel_tol * scale;
}

std::vector<float> random_floats(size_t n, std::mt19937& rng, float lo = -1.0f, float hi = 1.0f) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> out(n);
    for (float& v : out) {
        v = dist(rng);
    }
    return out;
}

struct PushRms {
    uint32_t n;
    float eps;
    float scale;
};
struct PushEmbed {
    uint32_t n;
    uint32_t index;
    uint32_t stride;
};
struct PushMatvec {
    uint32_t rows;
    uint32_t k;
    uint32_t row0 = 0;    // the first row of the weight buffer (an expert's slice)
    uint32_t x_base = 0;  // the first value of the input vector
    uint32_t y_base = 0;  // where this dispatch's rows start in the output
};
struct PushN {
    uint32_t n;
};

// Workgroups in the kernels: Q4_K and Q8_0 take one row each, NVFP4 stages 64/blocks rows (the shader's rpg).
uint32_t rows_per_group(uint32_t block_values, uint32_t k) {
    if (block_values == 64) {
        const uint32_t blocks = k / 64;
        return blocks <= 64 ? 64 / blocks : 1;
    }
    return 1;
}

bool test_rms(Device& device) {
    constexpr uint32_t rows = 3;
    constexpr uint32_t n = 4096;
    std::mt19937 rng(11);
    const auto x = random_floats(rows * n, rng);
    const auto w = random_floats(n, rng, 0.5f, 1.5f);
    const float eps = 1e-6f;
    const float scale = 1.0f;

    auto kernel = device.create_kernel(rms_norm_spv, sizeof(rms_norm_spv) / sizeof(uint32_t), 3, sizeof(PushRms));
    Buffer bx = device.create_buffer(sizeof(float) * x.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    Buffer bw = device.create_buffer(sizeof(float) * w.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    Buffer by = device.create_buffer(sizeof(float) * x.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    bx.upload(x.data(), sizeof(float) * x.size());
    bw.upload(w.data(), sizeof(float) * w.size());
    const PushRms push{n, eps, scale};
    device.dispatch(kernel, {&bx, &bw, &by}, &push, sizeof(push), rows);
    std::vector<float> out(x.size());
    by.download(out.data(), sizeof(float) * out.size());

    bool ok = true;
    double worst = 0.0;
    for (uint32_t r = 0; r < rows; ++r) {
        double sum = 0.0;
        for (uint32_t i = 0; i < n; ++i) {
            sum += static_cast<double>(x[r * n + i]) * x[r * n + i];
        }
        const double inv = 1.0 / std::sqrt(sum / n + eps);
        for (uint32_t i = 0; i < n; ++i) {
            const double want = static_cast<double>(x[r * n + i]) * inv * w[i] * scale;
            const double diff = std::fabs(out[r * n + i] - want);
            worst = std::max(worst, diff);
            if (!close(out[r * n + i], want, 2e-5, 2e-5)) {
                ok = false;
            }
        }
    }
    std::printf("rms_norm            rows=%u n=%u   worst |diff| %.3g   %s\n", rows, n, worst, ok ? "ok" : "FAILED");
    return ok;
}

bool test_embed(Device& device) {
    constexpr uint32_t table_rows = 16;
    constexpr uint32_t stride = 256;
    constexpr uint32_t index = 7;
    std::mt19937 rng(12);
    const auto table = random_floats(table_rows * stride, rng);
    auto kernel = device.create_kernel(embed_row_spv, sizeof(embed_row_spv) / sizeof(uint32_t), 2, sizeof(PushEmbed));
    Buffer bt = device.create_buffer(sizeof(float) * table.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    Buffer by = device.create_buffer(sizeof(float) * stride, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    bt.upload(table.data(), sizeof(float) * table.size());
    const PushEmbed push{stride, index, stride};
    device.dispatch(kernel, {&bt, &by}, &push, sizeof(push), (stride + 255) / 256);
    std::vector<float> out(stride);
    by.download(out.data(), sizeof(float) * out.size());
    bool ok = true;
    for (uint32_t i = 0; i < stride; ++i) {
        ok = ok && out[i] == table[index * stride + i];
    }
    std::printf("embed_row           stride=%u         exact copy            %s\n", stride, ok ? "ok" : "FAILED");
    return ok;
}

template <typename MakeRow>
bool test_matvec(Device& device, const char* name, uint32_t rows, uint32_t k, uint32_t block_bytes, uint32_t block_values,
                 const uint32_t* spirv, size_t words, MakeRow make_row, double (*reference)(const uint8_t*, const float*, uint32_t),
                 const std::vector<uint32_t>& spec = {}) {
    std::mt19937 rng(21 + rows + k);
    const uint32_t blocks = k / block_values;
    const uint32_t row_bytes = blocks * block_bytes;
    std::vector<uint8_t> weights(static_cast<size_t>(rows) * row_bytes + 16, 0);
    for (uint32_t r = 0; r < rows; ++r) {
        make_row(weights.data() + static_cast<size_t>(r) * row_bytes, blocks, rng);
    }
    const auto x = random_floats(k, rng);
    auto kernel = device.create_kernel(spirv, words, 3, sizeof(PushMatvec), spec);
    Buffer bw = device.create_buffer(weights.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    Buffer bx = device.create_buffer(sizeof(float) * k, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    Buffer by = device.create_buffer(sizeof(float) * rows, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    bw.upload(weights.data(), weights.size());
    bx.upload(x.data(), sizeof(float) * k);
    const PushMatvec push{rows, k};
    const uint32_t rpg = rows_per_group(block_values, k);
    device.dispatch(kernel, {&bw, &bx, &by}, &push, sizeof(push), (rows + rpg - 1) / rpg);
    std::vector<float> out(rows);
    by.download(out.data(), sizeof(float) * out.size());

    bool ok = true;
    double worst = 0.0;
    double worst_rel = 0.0;
    for (uint32_t r = 0; r < rows; ++r) {
        const double want = reference(weights.data() + static_cast<size_t>(r) * row_bytes, x.data(), k);
        const double diff = std::fabs(out[r] - want);
        worst = std::max(worst, diff);
        worst_rel = std::max(worst_rel, diff / std::max(1.0, std::fabs(want)));
        if (!close(out[r], want, 2e-4, 2e-4)) {
            ok = false;
        }
    }
    // A slice of the rows, read where the layer graph reads an expert's: row0, x_base and y_base in the push
    // constants.  The slice must reproduce the rows of the full dispatch.
    if (rows >= 8) {
        const uint32_t row0 = rows / 4, slice = rows / 2, ybase = row0, xbase = 32;
        std::vector<float> padded(static_cast<size_t>(k + xbase + 4), 0.0f);
        std::copy(x.begin(), x.end(), padded.begin() + xbase);
        Buffer bx2 = device.create_buffer(sizeof(float) * padded.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
        Buffer by2 = device.create_buffer(sizeof(float) * (ybase + slice + 8), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
        bx2.upload(padded.data(), sizeof(float) * padded.size());
        const PushMatvec push2{slice, k, row0, xbase, ybase};
        device.dispatch(kernel, {&bw, &bx2, &by2}, &push2, sizeof(push2), (slice + rpg - 1) / rpg);
        std::vector<float> out2(ybase + slice + 8, 12345.0f);
        by2.download(out2.data(), sizeof(float) * out2.size());
        double slice_worst = 0.0;
        for (uint32_t r = 0; r < slice; ++r) {
            slice_worst = std::max(slice_worst, std::fabs(out2[ybase + r] - out[row0 + r]) /
                                                    std::max(1.0, static_cast<double>(std::fabs(out[row0 + r]))));
        }
        const bool same = slice_worst < 1e-6;
        std::printf("%-19s slice row0=%u rows=%u x_base=%u y_base=%u   worst |diff| %.3g   %s\n", name, row0,
                    slice, xbase, ybase, slice_worst, same ? "ok" : "FAILED");
        ok = ok && same;
    }
    std::printf("%-19s rows=%u k=%u   worst |diff| %.3g (rel %.2g)   %s\n", name, rows, k, worst, worst_rel, ok ? "ok" : "FAILED");
    return ok;
}

void make_q4k_row(uint8_t* row, uint32_t blocks, std::mt19937& rng) {
    std::uniform_real_distribution<float> mantissa(1.0f, 2.0f);
    for (uint32_t b = 0; b < blocks; ++b) {
        Q4KBlock block{};
        const float d = std::ldexp(mantissa(rng), -12);
        const float dmin = d * 0.25f;
        block.d = f2h(d);
        block.dmin = f2h(dmin);
        for (int j = 0; j < 12; ++j) {
            block.scales[j] = static_cast<uint8_t>(rng() & 0xFFu);
        }
        for (int j = 0; j < 128; ++j) {
            block.qs[j] = static_cast<uint8_t>(rng() & 0xFFu);
        }
        std::memcpy(row + b * sizeof(Q4KBlock), &block, sizeof(block));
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

void make_q5_row(uint8_t* row, uint32_t blocks, std::mt19937& rng) {
    std::uniform_real_distribution<float> mantissa(1.0f, 2.0f);
    for (uint32_t b = 0; b < blocks; ++b) {
        const size_t at = static_cast<size_t>(b) * 22;
        const uint16_t d = f2h(std::ldexp(mantissa(rng), -10));
        std::memcpy(row + at, &d, 2);
        const uint32_t qh = rng();
        std::memcpy(row + at + 2, &qh, 4);
        for (int j = 0; j < 16; ++j) {
            row[at + 6 + j] = static_cast<uint8_t>(rng() & 0xFFu);
        }
    }
}

void make_q8_row(uint8_t* row, uint32_t blocks, std::mt19937& rng) {
    std::uniform_real_distribution<float> mantissa(1.0f, 2.0f);
    std::uniform_int_distribution<int> qdist(-127, 127);
    for (uint32_t b = 0; b < blocks; ++b) {
        Q8Block block{};
        block.d = f2h(std::ldexp(mantissa(rng), -10));
        for (int i = 0; i < 32; ++i) {
            block.qs[i] = static_cast<int8_t>(qdist(rng));
        }
        std::memcpy(row + b * sizeof(Q8Block), &block, sizeof(block));
    }
}

void make_nvfp4_row(uint8_t* row, uint32_t blocks, std::mt19937& rng) {
    std::uniform_int_distribution<int> scale(1, 126);   // any UE4M3 byte but 0x7F (0 also decodes to zero)
    for (uint32_t b = 0; b < blocks; ++b) {
        NvFp4Block block{};
        for (int s = 0; s < 4; ++s) {
            block.d[s] = static_cast<uint8_t>(scale(rng));
        }
        for (int i = 0; i < 32; ++i) {
            block.qs[i] = static_cast<uint8_t>(rng() & 0xFFu);
        }
        std::memcpy(row + b * sizeof(NvFp4Block), &block, sizeof(block));
    }
}

bool test_f32_matvec(Device& device) {
    constexpr uint32_t rows = 32;
    constexpr uint32_t k = 1024;
    std::mt19937 rng(17);
    const auto weights = random_floats(static_cast<size_t>(rows) * k, rng);
    const auto x = random_floats(k, rng);
    auto kernel = device.create_kernel(matvec_f32_spv, sizeof(matvec_f32_spv) / sizeof(uint32_t), 3, sizeof(PushMatvec));
    Buffer bw = device.create_buffer(sizeof(float) * weights.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    Buffer bx = device.create_buffer(sizeof(float) * k, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    Buffer by = device.create_buffer(sizeof(float) * rows, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    bw.upload(weights.data(), sizeof(float) * weights.size());
    bx.upload(x.data(), sizeof(float) * k);
    const PushMatvec push{rows, k};
    device.dispatch(kernel, {&bw, &bx, &by}, &push, sizeof(push), rows);
    std::vector<float> out(rows);
    by.download(out.data(), sizeof(float) * out.size());
    bool ok = true;
    double worst = 0.0;
    for (uint32_t r = 0; r < rows; ++r) {
        double want = 0.0;
        for (uint32_t i = 0; i < k; ++i) {
            want += static_cast<double>(weights[r * k + i]) * x[i];
        }
        worst = std::max(worst, std::fabs(out[r] - want) / std::max(1.0, std::fabs(want)));
        ok = ok && close(out[r], want, 2e-5, 2e-5);
    }
    std::printf("matvec_f32          rows=%u k=%u    worst relative %.3g      %s\n", rows, k, worst, ok ? "ok" : "FAILED");
    return ok;
}

struct PushRouter {
    uint32_t n_expert;
    uint32_t n_used;
    float scale;
    uint32_t has_bias;
};

bool test_router(Device& device) {
    constexpr uint32_t n_expert = 128;
    constexpr uint32_t n_used = 8;
    constexpr float scale = 8.0f;
    std::mt19937 rng(19);
    std::uniform_real_distribution<float> logit_dist(-2.0f, 2.0f);
    std::uniform_real_distribution<float> bias_dist(-0.5f, 0.5f);
    std::vector<float> logits(n_expert);
    std::vector<float> bias(n_expert);
    for (uint32_t e = 0; e < n_expert; ++e) {
        logits[e] = logit_dist(rng);
        bias[e] = bias_dist(rng);
    }

    std::vector<float> probs(n_expert);
    std::vector<float> pick(n_expert);
    for (uint32_t e = 0; e < n_expert; ++e) {
        probs[e] = 1.0f / (1.0f + std::exp(-logits[e]));
        pick[e] = probs[e] + bias[e];
    }
    std::vector<int32_t> want_ids(n_used);
    std::vector<float> want_w(n_used);
    float sum = 0.0f;
    for (uint32_t k = 0; k < n_used; ++k) {
        uint32_t best = 0;
        for (uint32_t e = 1; e < n_expert; ++e) {
            if (pick[e] > pick[best]) {
                best = e;
            }
        }
        pick[best] = -1e38f;
        want_ids[k] = static_cast<int32_t>(best);
        want_w[k] = probs[best];
        sum += want_w[k];
    }
    for (uint32_t k = 0; k < n_used; ++k) {
        want_w[k] = want_w[k] / (sum + 1e-20f) * scale;
    }

    auto kernel = device.create_kernel(router_topk_spv, sizeof(router_topk_spv) / sizeof(uint32_t), 4,
                                      sizeof(PushRouter));
    Buffer bl = device.create_buffer(sizeof(float) * n_expert, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    Buffer bb = device.create_buffer(sizeof(float) * n_expert, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    Buffer bi = device.create_buffer(sizeof(int32_t) * n_used, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    Buffer bw = device.create_buffer(sizeof(float) * n_used, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    bl.upload(logits.data(), sizeof(float) * n_expert);
    bb.upload(bias.data(), sizeof(float) * n_expert);
    const PushRouter push{n_expert, n_used, scale, 1};
    device.dispatch(kernel, {&bl, &bb, &bi, &bw}, &push, sizeof(push), 1);
    std::vector<int32_t> ids(n_used);
    std::vector<float> w(n_used);
    bi.download(ids.data(), sizeof(int32_t) * n_used);
    bw.download(w.data(), sizeof(float) * n_used);

    bool ok = true;
    double worst = 0.0;
    for (uint32_t k = 0; k < n_used; ++k) {
        ok = ok && ids[k] == want_ids[k];
        worst = std::max(worst, static_cast<double>(std::fabs(w[k] - want_w[k])) /
                                    std::max(1.0, static_cast<double>(std::fabs(want_w[k]))));
        ok = ok && close(w[k], want_w[k], 2e-6, 2e-6);
    }
    std::printf("router_topk         128 experts, top 8   worst weight relative %.3g   %s\n", worst, ok ? "ok" : "FAILED");
    return ok;
}

bool test_silu_add(Device& device) {    constexpr uint32_t n = 4096;
    std::mt19937 rng(31);
    const auto g = random_floats(n, rng, -4.0f, 4.0f);
    const auto u = random_floats(n, rng);
    const auto a = random_floats(n, rng);
    const auto b = random_floats(n, rng);
    auto k_silu = device.create_kernel(silu_mul_spv, sizeof(silu_mul_spv) / sizeof(uint32_t), 3, sizeof(PushN));
    auto k_add = device.create_kernel(add_spv, sizeof(add_spv) / sizeof(uint32_t), 3, sizeof(PushN));
    Buffer bg = device.create_buffer(sizeof(float) * n, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    Buffer bu = device.create_buffer(sizeof(float) * n, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    Buffer ba = device.create_buffer(sizeof(float) * n, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    Buffer bb = device.create_buffer(sizeof(float) * n, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    Buffer bo = device.create_buffer(sizeof(float) * n, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    bg.upload(g.data(), sizeof(float) * n);
    bu.upload(u.data(), sizeof(float) * n);
    ba.upload(a.data(), sizeof(float) * n);
    bb.upload(b.data(), sizeof(float) * n);
    const PushN push{n};
    const uint32_t groups = (n + 255) / 256;

    device.dispatch(k_silu, {&bg, &bu, &bo}, &push, sizeof(push), groups);
    std::vector<float> out(n);
    bo.download(out.data(), sizeof(float) * n);
    bool silu_ok = true;
    for (uint32_t i = 0; i < n; ++i) {
        const double want = (g[i] / (1.0 + std::exp(-static_cast<double>(g[i])))) * u[i];
        silu_ok = silu_ok && close(out[i], want, 2e-6, 2e-6);
    }

    device.dispatch(k_add, {&ba, &bb, &bo}, &push, sizeof(push), groups);
    bo.download(out.data(), sizeof(float) * n);
    bool add_ok = true;
    for (uint32_t i = 0; i < n; ++i) {
        add_ok = add_ok && out[i] == a[i] + b[i];
    }
    std::printf("silu_mul / add      n=%u           %s / %s\n", n, silu_ok ? "ok" : "FAILED", add_ok ? "ok" : "FAILED");
    return silu_ok && add_ok;
}

struct BenchResult {
    double ms = 0.0;
    double gbps = 0.0;
};

BenchResult bench_matvec(Device& device, const char* label, uint32_t rows, uint32_t k, uint32_t block_bytes,
                         uint32_t block_values, const uint32_t* spirv, size_t words, double (*reference)(const uint8_t*, const float*, uint32_t),
                         int format, const std::vector<uint32_t>& spec = {}) {
    std::mt19937 rng(41);
    const uint32_t blocks = k / block_values;
    const uint32_t row_bytes = blocks * block_bytes;
    std::vector<uint8_t> weights(static_cast<size_t>(rows) * row_bytes + 16, 0);
    for (uint32_t r = 0; r < rows; ++r) {
        if (format == 0) {
            make_q4k_row(weights.data() + static_cast<size_t>(r) * row_bytes, blocks, rng);
        } else if (format == 1) {
            make_q8_row(weights.data() + static_cast<size_t>(r) * row_bytes, blocks, rng);
        } else {
            make_nvfp4_row(weights.data() + static_cast<size_t>(r) * row_bytes, blocks, rng);
        }
    }
    const auto x = random_floats(k, rng);
    auto kernel = device.create_kernel(spirv, words, 3, sizeof(PushMatvec), spec);
    Buffer bw = device.create_buffer(weights.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    Buffer bx = device.create_buffer(sizeof(float) * k, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    Buffer by = device.create_buffer(sizeof(float) * rows, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    bw.upload(weights.data(), weights.size());
    bx.upload(x.data(), sizeof(float) * k);
    const PushMatvec push{rows, k};
    const uint32_t rpg = rows_per_group(block_values, k);
    const uint32_t groups = (rows + rpg - 1) / rpg;
    device.dispatch(kernel, {&bw, &bx, &by}, &push, sizeof(push), groups);
    // The card boosts its clocks under a sustained load; a 10 ms burst measures the idle clock, not the card.
    for (uint32_t i = 0; i < 50; ++i) {
        device.dispatch(kernel, {&bw, &bx, &by}, &push, sizeof(push), groups);
    }
    constexpr uint32_t repeat = 200;
    double ms = device.dispatch_repeat(kernel, {&bw, &bx, &by}, &push, sizeof(push), groups, 1, 1, repeat);
    if (ms < 0.0) {
        const auto t0 = std::chrono::steady_clock::now();
        for (uint32_t i = 0; i < repeat; ++i) {
            device.dispatch(kernel, {&bw, &bx, &by}, &push, sizeof(push), groups);
        }
        ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    const double per = ms / repeat;
    const double bytes = static_cast<double>(weights.size()) + sizeof(float) * (k + rows);
    BenchResult result;
    result.ms = per;
    result.gbps = bytes / (per * 1.0e6);
    std::printf("%-12s rows=%u k=%u  %8.3f ms/matvec  %7.1f GB/s  %7.0f matvec/s  (checksum %.4g)\n", label, rows, k, per,
                result.gbps, 1000.0 / per, reference(weights.data(), x.data(), k));
    return result;
}

void print_version(uint32_t version) {
    std::printf("%u.%u.%u", VK_VERSION_MAJOR(version), VK_VERSION_MINOR(version), VK_VERSION_PATCH(version));
}

}  // namespace

int main(int argc, char** argv) {
    int index = -1;
    bool run_bench = true;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
            index = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--no-bench") == 0) {
            run_bench = false;
        } else {
            std::fprintf(stderr, "usage: %s [--device N] [--no-bench]\n", argv[0]);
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

    const auto& props = device->properties();
    std::printf("Vulkan device: %s (type %d), API ", device->name().c_str(), static_cast<int>(props.deviceType));
    print_version(device->api_version());
    std::printf(", driver 0x%08x, %llu MiB device-local, compute timestamps %s\n",
                props.driverVersion, static_cast<unsigned long long>(device->device_local_bytes() >> 20),
                props.limits.timestampComputeAndGraphics != 0 ? "yes" : "no");
    std::printf("maxComputeWorkGroupInvocations %u, maxComputeWorkGroupCount %u/%u/%u\n",
                props.limits.maxComputeWorkGroupInvocations, props.limits.maxComputeWorkGroupCount[0],
                props.limits.maxComputeWorkGroupCount[1], props.limits.maxComputeWorkGroupCount[2]);

    bool ok = true;
    ok = test_rms(*device) && ok;
    ok = test_embed(*device) && ok;
    ok = test_matvec(*device, "matvec_q6_k", 64, 1024, 210, 256, matvec_q6_k_spv,
                     sizeof(matvec_q6_k_spv) / sizeof(uint32_t), make_q6_row, q6_k_row_dot,
                     {1024 / 256 * 210 / 4 + 1}) &&
         ok;
    ok = test_matvec(*device, "matvec_q5_0", 64, 1024, 22, 32, matvec_q5_0_spv,
                     sizeof(matvec_q5_0_spv) / sizeof(uint32_t), make_q5_row, q5_0_row_dot,
                     {1024 / 32 * 22 / 4 + 1}) &&
         ok;
    ok = test_matvec(*device, "matvec_q4_k", 64, 1024, 144, 256, matvec_q4_k_spv,
                     sizeof(matvec_q4_k_spv) / sizeof(uint32_t), make_q4k_row, q4k_row_dot, {144}) &&
         ok;
    ok = test_matvec(*device, "matvec_q8_0", 64, 1024, 34, 32, matvec_q8_0_spv,
                     sizeof(matvec_q8_0_spv) / sizeof(uint32_t), make_q8_row, q8_row_dot, {272}) &&
         ok;
    // Wider than the shaders' default shared size: the row must be sized by the specialization constant.
    ok = test_matvec(*device, "matvec_q4_k wide", 8, 8192, 144, 256, matvec_q4_k_spv,
                     sizeof(matvec_q4_k_spv) / sizeof(uint32_t), make_q4k_row, q4k_row_dot, {32 * 36}) &&
         ok;
    ok = test_matvec(*device, "matvec_q8_0 wide", 8, 8192, 34, 32, matvec_q8_0_spv,
                     sizeof(matvec_q8_0_spv) / sizeof(uint32_t), make_q8_row, q8_row_dot, {256 * 34 / 4}) &&
         ok;
    ok = test_matvec(*device, "matvec_nvfp4", 64, 1024, 36, 64, matvec_nvfp4_spv,
                     sizeof(matvec_nvfp4_spv) / sizeof(uint32_t), make_nvfp4_row, nvfp4_row_dot, {576}) &&
         ok;
    ok = test_matvec(*device, "matvec_nvfp4 wide", 8, 8192, 36, 64, matvec_nvfp4_spv,
                     sizeof(matvec_nvfp4_spv) / sizeof(uint32_t), make_nvfp4_row, nvfp4_row_dot,
                     {8192 / 64 * 9}) &&
         ok;
    ok = test_silu_add(*device) && ok;
    ok = test_f32_matvec(*device) && ok;
    ok = test_router(*device) && ok;

    if (run_bench) {
        std::printf("\nA decode matvec of a 4096-wide row, the shape of a dense weight of Qwen3.6/Gemma 4:\n");
        bench_matvec(*device, "q4_k", 4096, 4096, 144, 256, matvec_q4_k_spv,
                     sizeof(matvec_q4_k_spv) / sizeof(uint32_t), q4k_row_dot, 0, {576});
        bench_matvec(*device, "q8_0", 4096, 4096, 34, 32, matvec_q8_0_spv,
                     sizeof(matvec_q8_0_spv) / sizeof(uint32_t), q8_row_dot, 1, {1088});
        bench_matvec(*device, "nvfp4", 4096, 4096, 36, 64, matvec_nvfp4_spv,
                     sizeof(matvec_nvfp4_spv) / sizeof(uint32_t), nvfp4_row_dot, 2, {576});
    }

    std::printf("\n%s\n", ok ? "PASSED" : "FAILED");
    return ok ? 0 : 1;
}
