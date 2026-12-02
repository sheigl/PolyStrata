// expert_cpu_test.cpp - the CPU expert kernels against independent double decodes of the GGUF blocks.
//
// Every block decoder here is written from the format (ggml's dequantize_row_* layout) in double, and the synthetic
// part builds its own blocks, so the kernel is not checked against a second copy of itself.  The dispatched SIMD
// product is checked against the scalar product within an explicit relative/ulp tolerance (2e-5 for a dot, 3e-4 for
// the full expert), and the whole expert (gate/up, tanh-GELU, down) against the double decode, including the weighted
// top-k sum the model's moe_sum performs.  With STRATA_VK_MODEL set, the same
// checks run on real expert slices read from the file's preload bytes.
#include "expert_cpu.hpp"

#include "gguf.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using strata::vk::CpuExpertBatch;
using strata::vk::CpuExpertPool;
using strata::vk::CpuExpertRows;
using strata::vk::CpuExpertType;

namespace {

float h2f(uint16_t h) {
    uint32_t bits = 0;
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t e = 127 - 15 + 1;
            uint32_t m = mant;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                --e;
            }
            bits = sign | (e << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float v;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

uint16_t f2h(float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127 + 15;
    const uint32_t mant = bits & 0x7FFFFFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

void put16(std::vector<uint8_t>& v, size_t at, uint16_t x) {
    v[at] = static_cast<uint8_t>(x);
    v[at + 1] = static_cast<uint8_t>(x >> 8);
}

std::vector<double> dequant(CpuExpertType type, const uint8_t* row, uint32_t k) {
    std::vector<double> out(k);
    switch (type) {
        case CpuExpertType::F32: {
            const float* w = reinterpret_cast<const float*>(row);
            for (uint32_t i = 0; i < k; ++i) out[i] = w[i];
            break;
        }
        case CpuExpertType::Q8_0:
            for (uint32_t b = 0; b < k / 32; ++b) {
                const uint8_t* block = row + static_cast<size_t>(b) * 34;
                const double d = h2f(static_cast<uint16_t>(block[0] | (block[1] << 8)));
                const int8_t* q = reinterpret_cast<const int8_t*>(block + 2);
                for (int i = 0; i < 32; ++i) out[b * 32 + i] = d * static_cast<double>(q[i]);
            }
            break;
        case CpuExpertType::Q5_0:
            for (uint32_t b = 0; b < k / 32; ++b) {
                const uint8_t* block = row + static_cast<size_t>(b) * 22;
                const double d = h2f(static_cast<uint16_t>(block[0] | (block[1] << 8)));
                const uint32_t qh = static_cast<uint32_t>(block[2]) | (static_cast<uint32_t>(block[3]) << 8) |
                                    (static_cast<uint32_t>(block[4]) << 16) |
                                    (static_cast<uint32_t>(block[5]) << 24);
                for (int j = 0; j < 16; ++j) {
                    const int lo = static_cast<int>((block[6 + j] & 0xFu) | (((qh >> j) & 1u) << 4)) - 16;
                    const int hi = static_cast<int>((block[6 + j] >> 4) | (((qh >> (j + 16)) & 1u) << 4)) - 16;
                    out[b * 32 + j] = d * lo;
                    out[b * 32 + 16 + j] = d * hi;
                }
            }
            break;
        case CpuExpertType::Q4_K:
            for (uint32_t b = 0; b < k / 256; ++b) {
                const uint8_t* block = row + static_cast<size_t>(b) * 144;
                const double d = h2f(static_cast<uint16_t>(block[0] | (block[1] << 8)));
                const double dmin = h2f(static_cast<uint16_t>(block[2] | (block[3] << 8)));
                for (int j = 0; j < 8; ++j) {
                    const uint8_t* q = block + 4;
                    uint8_t sc, mn;
                    if (j < 4) {
                        sc = q[j] & 63;
                        mn = q[j + 4] & 63;
                    } else {
                        sc = static_cast<uint8_t>((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
                        mn = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
                    }
                    for (int l = 0; l < 32; ++l) {
                        const uint8_t byte = block[16 + (j / 2) * 32 + l];
                        const int v = (j & 1) != 0 ? (byte >> 4) : (byte & 0xF);
                        out[b * 256 + j * 32 + l] = d * sc * v - dmin * mn;
                    }
                }
            }
            break;
        case CpuExpertType::Q6_K:
            for (uint32_t b = 0; b < k / 256; ++b) {
                const uint8_t* block = row + static_cast<size_t>(b) * 210;
                const uint8_t* ql = block;
                const uint8_t* qh = block + 128;
                const int8_t* scales = reinterpret_cast<const int8_t*>(block + 192);
                const double d = h2f(static_cast<uint16_t>(block[208] | (block[209] << 8)));
                for (int half = 0; half < 2; ++half) {
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const int q1 = static_cast<int>((ql[l] & 0xFu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                        const int q2 = static_cast<int>((ql[l + 32] & 0xFu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                        const int q3 = static_cast<int>((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
                        const int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
                        const uint32_t base = b * 256 + half * 128;
                        out[base + l] = d * scales[is + 0] * q1;
                        out[base + 32 + l] = d * scales[is + 2] * q2;
                        out[base + 64 + l] = d * scales[is + 4] * q3;
                        out[base + 96 + l] = d * scales[is + 6] * q4;
                    }
                    ql += 64;
                    qh += 32;
                    scales += 8;
                }
            }
            break;
    }
    return out;
}

double ref_dot(CpuExpertType type, const uint8_t* row, const std::vector<float>& x) {
    const std::vector<double> w = dequant(type, row, static_cast<uint32_t>(x.size()));
    double sum = 0.0;
    for (size_t i = 0; i < x.size(); ++i) sum += w[i] * static_cast<double>(x[i]);
    return sum;
}

bool close(double got, double want, double tol = 3e-5) {
    return std::fabs(got - want) <= tol * std::max(1.0, std::fabs(want));
}

// The SIMD path's lane order is not the scalar order; these compare the two within an explicit relative tolerance and
// track the worst relative and ulp difference over the whole run.
double worst_simd_rel = 0.0;
long long worst_simd_ulp = 0;

long long ordered_bits(float v) {
    uint32_t u;
    std::memcpy(&u, &v, sizeof(u));
    return (u & 0x80000000u) != 0 ? -static_cast<long long>(u & 0x7FFFFFFFu) : static_cast<long long>(u);
}

bool simd_close(float got, float scalar, double tol = 2e-5) {
    const double rel = std::fabs(static_cast<double>(got) - static_cast<double>(scalar)) /
                       std::max(1.0, std::fabs(static_cast<double>(scalar)));
    const long long ulp = ordered_bits(got) - ordered_bits(scalar);
    worst_simd_rel = std::max(worst_simd_rel, rel);
    worst_simd_ulp = std::max(worst_simd_ulp, ulp < 0 ? -ulp : ulp);
    return rel <= tol;
}

double ref_gelu(double g) {
    return 0.5 * g * (1.0 + std::tanh(0.7978845608028654 * (g + 0.044715 * g * g * g)));
}

uint16_t finite_half(std::mt19937& rng) {
    // Finite and away from the subnormal/overflow ends: exp 8..15, any sign, random mantissa.
    return static_cast<uint16_t>(((rng() & 1u) << 15) | ((8u + rng() % 8u) << 10) | (rng() & 0x3FFu));
}

size_t block_bytes(CpuExpertType type) {
    switch (type) {
        case CpuExpertType::Q8_0: return 34;
        case CpuExpertType::Q5_0: return 22;
        case CpuExpertType::Q4_K: return 144;
        case CpuExpertType::Q6_K: return 210;
        case CpuExpertType::F32: return 4;
    }
    return 0;
}

uint32_t block_values(CpuExpertType type) {
    switch (type) {
        case CpuExpertType::Q8_0:
        case CpuExpertType::Q5_0: return 32;
        case CpuExpertType::Q4_K:
        case CpuExpertType::Q6_K: return 256;
        case CpuExpertType::F32: return 1;
    }
    return 1;
}

// Random bytes with every block's half scale(s) left finite, so both decoders produce numbers and not NaNs.
void fill_random(CpuExpertType type, std::vector<uint8_t>& bytes, std::mt19937& rng) {
    for (auto& b : bytes) b = static_cast<uint8_t>(rng());
    const size_t block = block_bytes(type);
    for (size_t at = 0; at < bytes.size(); at += block) {
        const uint16_t d = finite_half(rng);
        switch (type) {
            case CpuExpertType::Q8_0:
            case CpuExpertType::Q5_0: put16(bytes, at, d); break;
            case CpuExpertType::Q4_K: put16(bytes, at, d); put16(bytes, at + 2, finite_half(rng)); break;
            case CpuExpertType::Q6_K: put16(bytes, at + 208, d); break;
            case CpuExpertType::F32: {
                const float v = static_cast<float>(static_cast<int>(rng() % 2001) - 1000) / 500.0f;
                std::memcpy(bytes.data() + at, &v, sizeof(v));
                break;
            }
        }
    }
    if (type == CpuExpertType::F32) return;
}

CpuExpertType cpu_type(strata::vk::gguf::Type type) {
    using T = strata::vk::gguf::Type;
    switch (type) {
        case T::F32: return CpuExpertType::F32;
        case T::Q8_0: return CpuExpertType::Q8_0;
        case T::Q5_0: return CpuExpertType::Q5_0;
        case T::Q4_K: return CpuExpertType::Q4_K;
        case T::Q6_K: return CpuExpertType::Q6_K;
        default: throw std::runtime_error("the test has no CPU decoder for " + std::string(strata::vk::gguf::type_name(type)));
    }
}

bool check_synthetic_type(CpuExpertType type, uint32_t k, std::mt19937& rng) {
    const size_t row_bytes = static_cast<size_t>(strata::vk::cpu_expert_row_bytes(type, k));
    std::vector<uint8_t> rows(4 * row_bytes);
    fill_random(type, rows, rng);
    if (type == CpuExpertType::F32) {
        for (size_t i = 0; i < rows.size() / 4; ++i) {
            const float v = static_cast<float>(static_cast<int>(rng() % 2001) - 1000) / 500.0f;
            std::memcpy(rows.data() + i * 4, &v, 4);
        }
    }
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x(k);
    for (auto& v : x) v = nd(rng);

    float four[4];
    strata::vk::cpu_expert_dot4(type, rows.data(), row_bytes, x.data(), k, four);
    bool ok = true;
    for (int r = 0; r < 4; ++r) {
        const uint8_t* const row = rows.data() + static_cast<size_t>(r) * row_bytes;
        const float one = strata::vk::cpu_expert_dot(type, row, x.data(), k);
        const float one_scalar = strata::vk::cpu_expert_dot_scalar(type, row, x.data(), k);
        if (!simd_close(four[r], one_scalar) || !simd_close(one, one_scalar)) {
            std::printf("FAIL four-row product %d differs from the scalar one-row product\n", r);
            ok = false;
        }
        const double want = ref_dot(type, row, x);
        if (!close(one, want)) {
            std::printf("FAIL dot row %d: %.9g vs double %.9g\n", r, one, want);
            ok = false;
        }
    }
    // One weight row against one to four activation rows: each value is the one-row product's bits.
    {
        const uint32_t stride = k + 3;
        std::vector<float> x4(static_cast<size_t>(4) * stride);
        std::mt19937 xrng(0x51eeu + static_cast<uint32_t>(type) + k);
        std::normal_distribution<float> xnd(0.0f, 1.0f);
        for (auto& v : x4) v = xnd(xrng);
        for (uint32_t nr = 1; nr <= 4; ++nr) {
            float multi[4];
            strata::vk::cpu_expert_dot_row(type, rows.data(), x4.data(), stride, nr, k, multi);
            for (uint32_t r = 0; r < nr; ++r) {
                const float one_scalar =
                    strata::vk::cpu_expert_dot_scalar(type, rows.data(), x4.data() + r * stride, k);
                if (!simd_close(multi[r], one_scalar)) {
                    std::printf("FAIL dot row x%u row %u differs from the scalar one-row product\n", nr, r);
                    ok = false;
                }
            }
        }
    }
    return ok;
}

bool check_synthetic_expert(CpuExpertType gu_type, CpuExpertType down_type, uint32_t n_embd, uint32_t e_ff,
                            std::mt19937& rng) {
    const size_t gu_row = static_cast<size_t>(strata::vk::cpu_expert_row_bytes(gu_type, n_embd));
    const size_t down_row = static_cast<size_t>(strata::vk::cpu_expert_row_bytes(down_type, e_ff));
    std::vector<uint8_t> gu(2 * e_ff * gu_row), down(n_embd * down_row);
    fill_random(gu_type, gu, rng);
    fill_random(down_type, down, rng);
    if (gu_type == CpuExpertType::F32) {
        for (size_t i = 0; i < gu.size() / 4; ++i) {
            const float v = static_cast<float>(static_cast<int>(rng() % 2001) - 1000) / 500.0f;
            std::memcpy(gu.data() + i * 4, &v, 4);
        }
    }
    if (down_type == CpuExpertType::F32) {
        for (size_t i = 0; i < down.size() / 4; ++i) {
            const float v = static_cast<float>(static_cast<int>(rng() % 2001) - 1000) / 500.0f;
            std::memcpy(down.data() + i * 4, &v, 4);
        }
    }
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x(n_embd);
    for (auto& v : x) v = nd(rng);

    CpuExpertPool pool(4);
    std::vector<float> out;
    strata::vk::cpu_expert_misses(pool, gu_type, down_type, n_embd, e_ff, x.data(),
                                  {{gu.data(), down.data()}}, out);
    if (out.size() != n_embd) {
        std::printf("FAIL expert output has %zu values, expected %u\n", out.size(), n_embd);
        return false;
    }

    bool ok = true;
    // The scalar expert, for the SIMD-vs-scalar tolerance.  It is the same float formulas with the scalar dots.
    std::vector<float> act_scalar(e_ff), out_scalar(n_embd);
    for (uint32_t r = 0; r < e_ff; ++r) {
        const float g = strata::vk::cpu_expert_dot_scalar(gu_type, gu.data() + static_cast<size_t>(r) * gu_row,
                                                          x.data(), n_embd);
        const float u = strata::vk::cpu_expert_dot_scalar(
            gu_type, gu.data() + static_cast<size_t>(e_ff + r) * gu_row, x.data(), n_embd);
        const float gelu = 0.5f * g * (1.0f + std::tanh(0.7978845608028654f * (g + 0.044715f * g * g * g)));
        act_scalar[r] = gelu * u;
    }
    for (uint32_t r = 0; r < n_embd; ++r) {
        out_scalar[r] = strata::vk::cpu_expert_dot_scalar(down_type, down.data() + static_cast<size_t>(r) * down_row,
                                                          act_scalar.data(), e_ff);
        // The full expert amplifies a per-dot difference through the 128/256-term down sum; the dot-level tolerance is
        // 2e-5, and the full output's is 3e-4 (the same gate the double reference uses for the synthetic expert).
        if (!simd_close(out[r], out_scalar[r], 3e-4)) {
            std::printf("FAIL expert row %u differs from the scalar expert: %.9g vs %.9g\n", r, out[r],
                        out_scalar[r]);
            ok = false;
        }
    }

    // Independent straight reference: dequantize gate/up and down, tanh-GELU, then the row products.
    std::vector<double> act(e_ff);
    for (uint32_t r = 0; r < e_ff; ++r) {
        const double g = ref_dot(gu_type, gu.data() + static_cast<size_t>(r) * gu_row, x);
        const double u = ref_dot(gu_type, gu.data() + static_cast<size_t>(e_ff + r) * gu_row, x);
        const double gelu = 0.5 * g * (1.0 + std::tanh(0.7978845608028654 * (g + 0.044715 * g * g * g)));
        act[r] = gelu * u;
    }
    for (uint32_t r = 0; r < n_embd; ++r) {
        const std::vector<double> w = dequant(down_type, down.data() + static_cast<size_t>(r) * down_row, e_ff);
        double want = 0.0;
        for (uint32_t c = 0; c < e_ff; ++c) want += w[c] * act[c];
        if (!close(out[r], want, 3e-4)) {
            std::printf("FAIL expert row %u: %.9g vs double %.9g\n", r, out[r], want);
            ok = false;
        }
    }
    return ok;
}

bool check_real_model(const char* path, std::mt19937& rng) {
    std::unique_ptr<strata::vk::gguf::File> file;
    try {
        file = strata::vk::gguf::File::open(path);
    } catch (const std::exception& error) {
        std::printf("real: cannot open %s: %s\n", path, error.what());
        return false;
    }
    const strata::vk::gguf::Tensor* gu_t = file->find("blk.0.ffn_gate_up_exps.weight");
    const strata::vk::gguf::Tensor* down_t = file->find("blk.0.ffn_down_exps.weight");
    if (gu_t == nullptr || down_t == nullptr || gu_t->dims.size() != 3 || down_t->dims.size() != 3) {
        std::printf("real: %s has no 3-D blk.0 expert tensors\n", path);
        return false;
    }
    const uint32_t n_embd = static_cast<uint32_t>(gu_t->dims[0]);
    const uint32_t gu_rows = static_cast<uint32_t>(gu_t->dims[1]);
    const uint32_t e_ff = gu_rows / 2;
    const uint32_t n_expert = static_cast<uint32_t>(gu_t->dims[2]);
    if (down_t->dims[0] != e_ff || down_t->dims[1] != n_embd || down_t->dims[2] != n_expert) {
        std::printf("real: blk.0's expert shapes disagree (%llu x %llu against %u x %u)\n",
                    static_cast<unsigned long long>(down_t->dims[0]),
                    static_cast<unsigned long long>(down_t->dims[1]), n_embd, e_ff);
        return false;
    }
    const CpuExpertType gu_type = cpu_type(gu_t->type);
    const CpuExpertType down_type = cpu_type(down_t->type);
    const uint64_t gu_row = strata::vk::cpu_expert_row_bytes(gu_type, n_embd);
    const uint64_t down_row = strata::vk::cpu_expert_row_bytes(down_type, e_ff);
    if (gu_t->bytes != gu_row * gu_rows * n_expert || down_t->bytes != down_row * n_embd * n_expert) {
        std::printf("real: blk.0's tensor bytes disagree with the format's row sizes\n");
        return false;
    }

    // Two experts, one from each end of the table, so the slice offset is exercised.
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x(n_embd);
    for (auto& v : x) v = nd(rng);
    bool ok = true;
    for (const uint32_t expert : {0u, n_expert - 1u}) {
        const std::vector<uint8_t> gu = file->read(*gu_t, static_cast<uint64_t>(expert) * gu_row * gu_rows,
                                                   gu_row * gu_rows);
        const std::vector<uint8_t> down = file->read(*down_t, static_cast<uint64_t>(expert) * down_row * n_embd,
                                                     down_row * n_embd);
        if (gu.size() != gu_row * gu_rows || down.size() != down_row * n_embd) {
            std::printf("real: expert %u read back short\n", expert);
            return false;
        }

        // Four gate rows and the matching up rows, one-row and four-row products.
        for (uint32_t first = 0; first < 8; first += 4) {
            float four[4];
            strata::vk::cpu_expert_dot4(gu_type, gu.data() + static_cast<uint64_t>(first) * gu_row, gu_row, x.data(),
                                        n_embd, four);
            for (uint32_t j = 0; j < 4; ++j) {
                const uint8_t* row = gu.data() + static_cast<uint64_t>(first + j) * gu_row;
                const float one = strata::vk::cpu_expert_dot(gu_type, row, x.data(), n_embd);
                const float one_scalar = strata::vk::cpu_expert_dot_scalar(gu_type, row, x.data(), n_embd);
                if (!simd_close(one, one_scalar) || !simd_close(four[j], one_scalar)) {
                    std::printf("real: expert %u dot4 row %u differs from the scalar dot\n", expert, first + j);
                    ok = false;
                }
                const double want = ref_dot(gu_type, row, x);
                if (!close(one, want)) {
                    std::printf("real: expert %u gate row %u: %.9g vs double %.9g\n", expert, first + j, one, want);
                    ok = false;
                }
            }
        }

        CpuExpertPool pool(8);
        std::vector<float> out;
        strata::vk::cpu_expert_misses(pool, gu_type, down_type, n_embd, e_ff, x.data(),
                                      {{gu.data(), down.data()}}, out);
        std::vector<double> act(e_ff);
        for (uint32_t r = 0; r < e_ff; ++r) {
            const double g = ref_dot(gu_type, gu.data() + static_cast<uint64_t>(r) * gu_row, x);
            const double u = ref_dot(gu_type, gu.data() + static_cast<uint64_t>(e_ff + r) * gu_row, x);
            const double gelu = 0.5 * g * (1.0 + std::tanh(0.7978845608028654 * (g + 0.044715 * g * g * g)));
            act[r] = gelu * u;
        }
        double worst = 0.0;
        for (uint32_t r = 0; r < n_embd; ++r) {
            const std::vector<double> w = dequant(down_type, down.data() + static_cast<uint64_t>(r) * down_row, e_ff);
            double want = 0.0;
            for (uint32_t c = 0; c < e_ff; ++c) want += w[c] * act[c];
            const double scale = std::max(1.0, std::fabs(want));
            worst = std::max(worst, std::fabs(out[r] - want) / scale);
            if (!close(out[r], want, 3e-4)) {
                if (ok) std::printf("real: expert %u down row %u: %.9g vs double %.9g\n", expert, r, out[r], want);
                ok = false;
            }
        }
        std::printf("real: expert %u of %u (%s gate/up, %s down), worst relative error %.2e\n", expert, n_expert,
                    strata::vk::gguf::type_name(gu_t->type), strata::vk::gguf::type_name(down_t->type), worst);
    }
    return ok;
}

}  // namespace

// The SIMD-vs-scalar microbenchmark (`--bench`): four weight rows (the serial dot4 shape) and one weight row against
// four activation rows (the batch compact shape), on synthetic Q4_K gate/up and Q8_0 down blocks at the model's k.
bool bench() {
    std::mt19937 rng(0xb3c4u);
    struct Case {
        CpuExpertType type;
        uint32_t k;
        const char* name;
        int iters;
    };
    const Case cases[] = {{CpuExpertType::Q4_K, 2816, "Q4_K gate/up", 2000},
                          {CpuExpertType::Q8_0, 704, "Q8_0 down", 5000}};
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (const Case& c : cases) {
        const size_t row = static_cast<size_t>(strata::vk::cpu_expert_row_bytes(c.type, c.k));
        std::vector<uint8_t> w(4 * row);
        fill_random(c.type, w, rng);
        std::vector<float> x(static_cast<size_t>(4) * (c.k + 4));
        for (auto& v : x) v = nd(rng);
        float out[4];
        volatile float sink = 0.0f;
        const auto time_ns = [&](auto&& fn) -> double {
            fn();
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < c.iters; ++i) sink = sink + fn();
            const auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::nano>(t1 - t0).count() / c.iters;
        };
        const auto dot4_scalar = [&] {
            strata::vk::cpu_expert_dot4_scalar(c.type, w.data(), row, x.data(), c.k, out);
            return out[0] + out[1] + out[2] + out[3];
        };
        const auto dot4_simd = [&] {
            strata::vk::cpu_expert_dot4(c.type, w.data(), row, x.data(), c.k, out);
            return out[0] + out[1] + out[2] + out[3];
        };
        const auto row_scalar = [&] {
            strata::vk::cpu_expert_dot_row_scalar(c.type, w.data(), x.data(), c.k + 4, 4, c.k, out);
            return out[0] + out[1] + out[2] + out[3];
        };
        const auto row_simd = [&] {
            strata::vk::cpu_expert_dot_row(c.type, w.data(), x.data(), c.k + 4, 4, c.k, out);
            return out[0] + out[1] + out[2] + out[3];
        };
        const double s4 = time_ns(dot4_scalar), v4 = time_ns(dot4_simd);
        const double sr = time_ns(row_scalar), vr = time_ns(row_simd);
        std::printf("bench %-13s k=%u: dot4 scalar %8.0f ns (4 rows, %.1f ns/row), SIMD %8.0f ns (%.1f ns/row), "
                    "%.2fx\n",
                    c.name, c.k, s4, s4 / 4.0, v4, v4 / 4.0, s4 / std::max(1.0, v4));
        std::printf("bench %-13s k=%u: row4 scalar %8.0f ns (4 compact rows, %.1f ns/row), SIMD %8.0f ns (%.1f "
                    "ns/row), %.2fx\n",
                    c.name, c.k, sr, sr / 4.0, vr, vr / 4.0, sr / std::max(1.0, vr));
    }
    return true;
}

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) return bench() ? 0 : 1;
    bool ok = true;
    std::mt19937 rng(0x5eed1234u);
    const std::vector<float> ones(256, 1.0f);

    {   // Q8_0: one block, d = 1, q = -16..15
        std::vector<uint8_t> row(34, 0);
        put16(row, 0, f2h(1.0f));
        for (int i = 0; i < 32; ++i) row[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(i - 16));
        const float got = strata::vk::cpu_expert_dot(CpuExpertType::Q8_0, row.data(), ones.data(), 32);
        double want = 0.0;
        for (int i = 0; i < 32; ++i) want += i - 16;
        if (!close(got, want)) {
            std::printf("FAIL q8_0 one block\n");
            ok = false;
        }
    }
    {   // Q5_0: one block, d = 1, qh = 0, low/high nibbles 0..15
        std::vector<uint8_t> row(22, 0);
        put16(row, 0, f2h(1.0f));
        for (int j = 0; j < 16; ++j) row[6 + j] = static_cast<uint8_t>((j & 0xF) | (((15 - j) & 0xF) << 4));
        const float got = strata::vk::cpu_expert_dot(CpuExpertType::Q5_0, row.data(), ones.data(), 32);
        double want = 0.0;
        for (int j = 0; j < 16; ++j) want += (j - 16) + (15 - j - 16);
        if (!close(got, want)) {
            std::printf("FAIL q5_0 one block\n");
            ok = false;
        }
    }
    {   // Q4_K: one super-block, d = 1, dmin = 0, every scale 1, every nibble 1 -> 256
        std::vector<uint8_t> row(144, 0);
        put16(row, 0, f2h(1.0f));
        // scales q[0..3] = d for j<4 = 1; q[4..7] = m for j<4 = 0; q[8..11] = d for j>=4 = 1,
        // and their high nibbles are m for j>=4 = 0.
        row[4] = 1; row[5] = 1; row[6] = 1; row[7] = 1;
        row[12] = 1; row[13] = 1; row[14] = 1; row[15] = 1;
        std::memset(row.data() + 16, 0x11, 128);
        const float got = strata::vk::cpu_expert_dot(CpuExpertType::Q4_K, row.data(), ones.data(), 256);
        if (!close(got, 256.0)) {
            std::printf("FAIL q4_k one block: %.6g\n", got);
            ok = false;
        }
    }
    {   // Q6_K: one super-block, d = 1, scales 1, every 6-bit value 33 -> q = 1
        std::vector<uint8_t> row(210, 0);
        std::memset(row.data(), 0x11, 128);      // ql low and high nibbles 1
        std::memset(row.data() + 128, 0xAA, 64); // qh's two bits: 2 for each of q1..q4
        for (int j = 0; j < 16; ++j) row[192 + j] = 1;
        put16(row, 208, f2h(1.0f));
        const float got = strata::vk::cpu_expert_dot(CpuExpertType::Q6_K, row.data(), ones.data(), 256);
        if (!close(got, 256.0)) {
            std::printf("FAIL q6_k one block: %.6g\n", got);
            ok = false;
        }
    }

    // The batched form: several activation rows per expert, in compact row order, with strides wider than the rows.
    {
        std::mt19937 batch_rng(0xba7c4u);
        const uint32_t n_embd = 16, e_ff = 8;
        const uint32_t x_stride = n_embd + 4, out_stride = n_embd + 4;
        std::vector<float> gate0(e_ff * n_embd), up0(e_ff * n_embd), down0(n_embd * e_ff);
        std::vector<float> gate1(e_ff * n_embd), up1(e_ff * n_embd), down1(n_embd * e_ff);
        for (auto* m : {&gate0, &up0, &down0, &gate1, &up1, &down1}) {
            for (auto& v : *m) v = static_cast<float>(static_cast<int>(batch_rng() % 201) - 100) / 50.0f;
        }
        std::vector<uint8_t> gu0(gate0.size() * 4 + up0.size() * 4), dn0(down0.size() * 4);
        std::vector<uint8_t> gu1(gate1.size() * 4 + up1.size() * 4), dn1(down1.size() * 4);
        std::memcpy(gu0.data(), gate0.data(), gate0.size() * 4);
        std::memcpy(gu0.data() + gate0.size() * 4, up0.data(), up0.size() * 4);
        std::memcpy(dn0.data(), down0.data(), down0.size() * 4);
        std::memcpy(gu1.data(), gate1.data(), gate1.size() * 4);
        std::memcpy(gu1.data() + gate1.size() * 4, up1.data(), up1.size() * 4);
        std::memcpy(dn1.data(), down1.data(), down1.size() * 4);

        const uint32_t rows = 6;
        std::vector<float> x(rows * x_stride), out(rows * out_stride, 1234.5f);
        for (auto& v : x) v = static_cast<float>(static_cast<int>(batch_rng() % 201) - 100) / 50.0f;
        std::vector<CpuExpertBatch> tasks(2);
        tasks[0].weights = {gu0.data(), dn0.data()};
        tasks[0].x = x.data();
        tasks[0].out = out.data();
        tasks[0].rows = 2;
        tasks[0].x_stride = x_stride;
        tasks[0].out_stride = out_stride;
        tasks[1].weights = {gu1.data(), dn1.data()};
        tasks[1].x = x.data() + 2 * x_stride;
        tasks[1].out = out.data() + 2 * out_stride;
        tasks[1].rows = 4;
        tasks[1].x_stride = x_stride;
        tasks[1].out_stride = out_stride;

        CpuExpertPool pool(4);
        strata::vk::cpu_expert_batch(pool, CpuExpertType::F32, CpuExpertType::F32, n_embd, e_ff, tasks);
        bool batch_ok = true;
        for (uint32_t r = 0; r < rows; ++r) {
            const std::vector<float>& gate = r < 2 ? gate0 : gate1;
            const std::vector<float>& up = r < 2 ? up0 : up1;
            const std::vector<float>& down = r < 2 ? down0 : down1;
            const float* xr = x.data() + r * x_stride;
            std::vector<double> act(e_ff);
            for (uint32_t c = 0; c < e_ff; ++c) {
                double g = 0.0, u = 0.0;
                for (uint32_t k = 0; k < n_embd; ++k) {
                    g += static_cast<double>(gate[c * n_embd + k]) * xr[k];
                    u += static_cast<double>(up[c * n_embd + k]) * xr[k];
                }
                act[c] = ref_gelu(g) * u;
            }
            for (uint32_t c = 0; c < n_embd; ++c) {
                double want = 0.0;
                for (uint32_t k = 0; k < e_ff; ++k) want += static_cast<double>(down[c * e_ff + k]) * act[k];
                const float got = out[r * out_stride + c];
                if (!close(got, want, 3e-4)) {
                    std::printf("FAIL batch row %u value %u: %.9g vs double %.9g\n", r, c, got, want);
                    batch_ok = false;
                }
            }
            if (out[r * out_stride + n_embd] != 1234.5f) {
                std::printf("FAIL batch row %u wrote past its row\n", r);
                batch_ok = false;
            }
        }
        if (!batch_ok) {
            std::printf("FAIL the batched CPU expert product\n");
            ok = false;
        }
    }

    // The bounded pool: every task exactly once, from the workers and the calling thread, and a nested run from a task
    // does not lose the outer run's remaining tasks.
    {
        CpuExpertPool pool(4);
        std::vector<int> once(1000, 0);
        pool.run(1000, [&](int i) { once[static_cast<size_t>(i)] += 1; });
        int seen = 0;
        for (const int n : once) seen += n == 1 ? 1 : 0;
        if (pool.threads() != 4 || seen != 1000) {
            std::printf("FAIL the pool did not run every task exactly once (threads %d, seen %d)\n", pool.threads(),
                        seen);
            ok = false;
        }
        int nested = 0;
        pool.run(8, [&](int i) {
            if (i == 0) pool.run(10, [&](int j) { nested += j; });
        });
        if (nested != 45) {
            std::printf("FAIL a nested pool run returned %d, expected 45\n", nested);
            ok = false;
        }
    }

    // Random rows of every type against the double decode, and the four-row product against four one-row products.
    for (const CpuExpertType type : {CpuExpertType::Q8_0, CpuExpertType::Q5_0, CpuExpertType::Q4_K,
                                     CpuExpertType::Q6_K, CpuExpertType::F32}) {
        const uint32_t block = block_values(type);
        for (const uint32_t k : {block, 2 * block, 4 * block}) {
            if (!check_synthetic_type(type, k, rng)) {
                std::printf("FAIL synthetic %s with k=%u\n", type == CpuExpertType::F32 ? "F32"
                                                                                         : type == CpuExpertType::Q8_0
                                                                                               ? "Q8_0"
                                                                                               : type == CpuExpertType::Q5_0
                                                                                                     ? "Q5_0"
                                                                                                     : type == CpuExpertType::Q4_K
                                                                                                           ? "Q4_K"
                                                                                                           : "Q6_K",
                            k);
                ok = false;
            }
        }
    }

    // Whole experts with quantized gate/up and down, and the F32 one at the model's real widths.
    if (!check_synthetic_expert(CpuExpertType::Q4_K, CpuExpertType::Q8_0, 256, 256, rng)) {
        std::printf("FAIL synthetic expert Q4_K/Q8_0\n");
        ok = false;
    }
    if (!check_synthetic_expert(CpuExpertType::Q5_0, CpuExpertType::Q5_0, 256, 256, rng)) {
        std::printf("FAIL synthetic expert Q5_0/Q5_0\n");
        ok = false;
    }
    if (!check_synthetic_expert(CpuExpertType::Q6_K, CpuExpertType::Q6_K, 256, 256, rng)) {
        std::printf("FAIL synthetic expert Q6_K/Q6_K\n");
        ok = false;
    }
    if (!check_synthetic_expert(CpuExpertType::F32, CpuExpertType::F32, 256, 128, rng)) {
        std::printf("FAIL synthetic expert F32/F32\n");
        ok = false;
    }

    // The weighted sum the model's moe_sum performs: misses in top-k order, each output weighted by its pick.
    {
        const uint32_t n_embd = 16, e_ff = 8;
        std::vector<float> gate(e_ff * n_embd), up(e_ff * n_embd), down(n_embd * e_ff);
        for (auto& v : gate) v = static_cast<float>(static_cast<int>(rng() % 201) - 100) / 50.0f;
        for (auto& v : up) v = static_cast<float>(static_cast<int>(rng() % 201) - 100) / 50.0f;
        for (auto& v : down) v = static_cast<float>(static_cast<int>(rng() % 201) - 100) / 50.0f;
        std::vector<uint8_t> gu(gate.size() * 4 + up.size() * 4), dn(down.size() * 4);
        std::memcpy(gu.data(), gate.data(), gate.size() * 4);
        std::memcpy(gu.data() + gate.size() * 4, up.data(), up.size() * 4);
        std::memcpy(dn.data(), down.data(), down.size() * 4);
        std::vector<float> x(n_embd);
        for (auto& v : x) v = static_cast<float>(static_cast<int>(rng() % 201) - 100) / 50.0f;
        const float wts[2] = {0.75f, -0.125f};
        CpuExpertPool pool(4);
        std::vector<float> out;
        strata::vk::cpu_expert_misses(pool, CpuExpertType::F32, CpuExpertType::F32, n_embd, e_ff, x.data(),
                                      {{gu.data(), dn.data()}, {gu.data(), dn.data()}}, out);
        // The independent reference for the same two experts and the same pick order.
        std::vector<double> act(e_ff);
        for (uint32_t r = 0; r < e_ff; ++r) {
            double g = 0.0, u = 0.0;
            for (uint32_t c = 0; c < n_embd; ++c) {
                g += static_cast<double>(gate[r * n_embd + c]) * x[c];
                u += static_cast<double>(up[r * n_embd + c]) * x[c];
            }
            const double gelu = 0.5 * g * (1.0 + std::tanh(0.7978845608028654 * (g + 0.044715 * g * g * g)));
            act[r] = gelu * u;
        }
        bool sum_ok = true;
        for (uint32_t r = 0; r < n_embd; ++r) {
            double expected = 0.0;
            for (uint32_t e = 0; e < 2; ++e) {
                double d = 0.0;
                for (uint32_t c = 0; c < e_ff; ++c) d += static_cast<double>(down[r * e_ff + c]) * act[c];
                expected += static_cast<double>(wts[e]) * d;
            }
            double combined = 0.0;
            for (uint32_t e = 0; e < 2; ++e) combined += static_cast<double>(wts[e]) * out[e * n_embd + r];
            if (!close(combined, expected, 3e-4)) {
                std::printf("FAIL weighted top-k sum row %u: %.9g vs double %.9g\n", r, combined, expected);
                sum_ok = false;
            }
        }
        if (!sum_ok) ok = false;
    }

    // Real expert slices from the file's own bytes, when the model is set.
    if (const char* model = std::getenv("STRATA_VK_MODEL")) {
        if (!check_real_model(model, rng)) {
            std::printf("FAIL real expert slices\n");
            ok = false;
        }
    } else {
        std::printf("real: STRATA_VK_MODEL is unset; the synthetic checks above are the whole run\n");
    }

    if (worst_simd_rel > 5e-4) ok = false;
    std::printf("SIMD vs scalar: worst relative %.2e, worst %lld ulp (dot tolerance 2e-5, full expert 3e-4)\n",
                worst_simd_rel, worst_simd_ulp);
    std::printf("%s\n", ok ? "PASSED" : "FAILED");
    return ok ? 0 : 1;
}
