// expert_cpu.cpp - see expert_cpu.hpp.  The block decoders follow the GGUF format and the Vulkan matvec shaders:
// Q8_0 34 bytes/32 values, Q5_0 22 bytes/32, Q4_K 144 bytes/256, Q6_K 210 bytes/256, F32 4 bytes/value.
#include "expert_cpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#define STRATA_CPU_X86_SIMD 1
#include <immintrin.h>
#else
#define STRATA_CPU_X86_SIMD 0
#endif

namespace strata::vk {
namespace {

// True on a thread that is running the pool's tasks: a nested run() then does its work there instead of overwriting the
// active run's fn_, n_ and next_.
thread_local bool in_task = false;

// Each pool thread's activation scratch for the batched product.  It is a namespace thread_local, so a worker that
// runs a task reaches its own vector; a local thread_local captured by reference would be the caller's one.
thread_local std::vector<float> batch_act;

struct TaskScope {
    TaskScope() { in_task = true; }
    ~TaskScope() { in_task = false; }
};

float half_to_float(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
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

void q4_k_scale_min(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = static_cast<uint8_t>((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

// One, four or eight rows against x.  Every row accumulates its terms in the same order whatever R is, so a
// four-row call gives exactly the bits of four one-row calls; cpu_expert_dot is the R == 1 instance.
template <int R>
void scalar_dot_rows(CpuExpertType type, const uint8_t* row, uint64_t row_bytes, const float* x, uint32_t k, float* out) {
    float sum[R];
    for (int r = 0; r < R; ++r) sum[r] = 0.0f;
    switch (type) {
        case CpuExpertType::F32: {
            const float* w[R];
            for (int r = 0; r < R; ++r) w[r] = reinterpret_cast<const float*>(row + static_cast<uint64_t>(r) * row_bytes);
            for (uint32_t i = 0; i < k; ++i) {
                for (int r = 0; r < R; ++r) sum[r] += w[r][i] * x[i];
            }
            break;
        }
        case CpuExpertType::Q8_0: {
            if (k % 32 != 0) throw std::runtime_error("Q8_0 expert row k is not a multiple of 32");
            for (uint32_t b = 0; b < k / 32; ++b) {
                float acc[R];
                for (int r = 0; r < R; ++r) acc[r] = 0.0f;
                for (int r = 0; r < R; ++r) {
                    const uint8_t* block = row + static_cast<uint64_t>(r) * row_bytes + static_cast<size_t>(b) * 34;
                    const float d = half_to_float(static_cast<uint16_t>(block[0] | (block[1] << 8)));
                    const int8_t* q = reinterpret_cast<const int8_t*>(block + 2);
                    for (int i = 0; i < 32; ++i) acc[r] += static_cast<float>(q[i]) * x[b * 32 + i];
                    sum[r] += d * acc[r];
                }
            }
            break;
        }
        case CpuExpertType::Q5_0: {
            if (k % 32 != 0) throw std::runtime_error("Q5_0 expert row k is not a multiple of 32");
            for (uint32_t b = 0; b < k / 32; ++b) {
                for (int r = 0; r < R; ++r) {
                    const uint8_t* block = row + static_cast<uint64_t>(r) * row_bytes + static_cast<size_t>(b) * 22;
                    const float d = half_to_float(static_cast<uint16_t>(block[0] | (block[1] << 8)));
                    uint32_t qh = 0;
                    std::memcpy(&qh, block + 2, sizeof(qh));
                    float acc = 0.0f;
                    for (int j = 0; j < 16; ++j) {
                        const int lo = static_cast<int>((block[6 + j] & 0xFu) | (((qh >> j) & 1u) << 4)) - 16;
                        const int hi = static_cast<int>((block[6 + j] >> 4) | (((qh >> (j + 16)) & 1u) << 4)) - 16;
                        acc += static_cast<float>(lo) * x[b * 32 + j];
                        acc += static_cast<float>(hi) * x[b * 32 + 16 + j];
                    }
                    sum[r] += d * acc;
                }
            }
            break;
        }
        case CpuExpertType::Q4_K: {
            if (k % 256 != 0) throw std::runtime_error("Q4_K expert row k is not a multiple of 256");
            for (uint32_t b = 0; b < k / 256; ++b) {
                const uint8_t* block[R];
                float d[R], dmin[R];
                for (int r = 0; r < R; ++r) {
                    block[r] = row + static_cast<uint64_t>(r) * row_bytes + static_cast<size_t>(b) * 144;
                    d[r] = half_to_float(static_cast<uint16_t>(block[r][0] | (block[r][1] << 8)));
                    dmin[r] = half_to_float(static_cast<uint16_t>(block[r][2] | (block[r][3] << 8)));
                }
                for (int j = 0; j < 8; ++j) {
                    uint8_t sc[R], mn[R];
                    for (int r = 0; r < R; ++r) q4_k_scale_min(j, block[r] + 4, sc[r], mn[r]);
                    const bool high = (j & 1) != 0;
                    for (int l = 0; l < 32; ++l) {
                        const float xv = x[b * 256 + j * 32 + l];
                        for (int r = 0; r < R; ++r) {
                            const uint8_t byte = block[r][16 + (j / 2) * 32 + l];
                            const int q = high ? (byte >> 4) : (byte & 0xF);
                            sum[r] += (d[r] * static_cast<float>(sc[r]) * static_cast<float>(q) -
                                       dmin[r] * static_cast<float>(mn[r])) *
                                      xv;
                        }
                    }
                }
            }
            break;
        }
        case CpuExpertType::Q6_K: {
            if (k % 256 != 0) throw std::runtime_error("Q6_K expert row k is not a multiple of 256");
            for (uint32_t b = 0; b < k / 256; ++b) {
                const uint8_t* block[R];
                const uint8_t* ql[R];
                const uint8_t* qh[R];
                const int8_t* sc[R];
                float d[R];
                for (int r = 0; r < R; ++r) {
                    block[r] = row + static_cast<uint64_t>(r) * row_bytes + static_cast<size_t>(b) * 210;
                    ql[r] = block[r];
                    qh[r] = block[r] + 128;
                    sc[r] = reinterpret_cast<const int8_t*>(block[r] + 192);
                    d[r] = half_to_float(static_cast<uint16_t>(block[r][208] | (block[r][209] << 8)));
                }
                for (int hf = 0; hf < 2; ++hf) {
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const uint32_t base = b * 256 + hf * 128;
                        for (int r = 0; r < R; ++r) {
                            const int q1 = static_cast<int>((ql[r][l] & 0xFu) | (((qh[r][l] >> 0) & 3u) << 4)) - 32;
                            const int q2 =
                                static_cast<int>((ql[r][l + 32] & 0xFu) | (((qh[r][l] >> 2) & 3u) << 4)) - 32;
                            const int q3 = static_cast<int>((ql[r][l] >> 4) | (((qh[r][l] >> 4) & 3u) << 4)) - 32;
                            const int q4 =
                                static_cast<int>((ql[r][l + 32] >> 4) | (((qh[r][l] >> 6) & 3u) << 4)) - 32;
                            sum[r] += d[r] * static_cast<float>(sc[r][is + 0]) * static_cast<float>(q1) * x[base + l];
                            sum[r] += d[r] * static_cast<float>(sc[r][is + 2]) * static_cast<float>(q2) *
                                      x[base + 32 + l];
                            sum[r] += d[r] * static_cast<float>(sc[r][is + 4]) * static_cast<float>(q3) *
                                      x[base + 64 + l];
                            sum[r] += d[r] * static_cast<float>(sc[r][is + 6]) * static_cast<float>(q4) *
                                      x[base + 96 + l];
                        }
                    }
                    for (int r = 0; r < R; ++r) {
                        ql[r] += 64;
                        qh[r] += 32;
                        sc[r] += 8;
                    }
                }
            }
            break;
        }
    }
    for (int r = 0; r < R; ++r) out[r] = sum[r];
}

// One weight row against R activation rows.  The per-row accumulation order is dot_rows' own, so each out[r] is bit
// for bit the one-row product; only the weight decode is shared.
template <int R>
void scalar_dot_row_x(CpuExpertType type, const uint8_t* row, const float* x, uint32_t x_stride, uint32_t k, float* out) {
    float sum[R];
    for (int r = 0; r < R; ++r) sum[r] = 0.0f;
    switch (type) {
        case CpuExpertType::F32: {
            const float* w = reinterpret_cast<const float*>(row);
            for (uint32_t i = 0; i < k; ++i) {
                const float wv = w[i];
                for (int r = 0; r < R; ++r) sum[r] += wv * x[static_cast<uint64_t>(r) * x_stride + i];
            }
            break;
        }
        case CpuExpertType::Q8_0: {
            if (k % 32 != 0) throw std::runtime_error("Q8_0 expert row k is not a multiple of 32");
            for (uint32_t b = 0; b < k / 32; ++b) {
                const uint8_t* block = row + static_cast<size_t>(b) * 34;
                const float d = half_to_float(static_cast<uint16_t>(block[0] | (block[1] << 8)));
                const int8_t* q = reinterpret_cast<const int8_t*>(block + 2);
                float acc[R];
                for (int r = 0; r < R; ++r) acc[r] = 0.0f;
                for (int i = 0; i < 32; ++i) {
                    const float qv = static_cast<float>(q[i]);
                    for (int r = 0; r < R; ++r) acc[r] += qv * x[static_cast<uint64_t>(r) * x_stride + b * 32 + i];
                }
                for (int r = 0; r < R; ++r) sum[r] += d * acc[r];
            }
            break;
        }
        case CpuExpertType::Q5_0: {
            if (k % 32 != 0) throw std::runtime_error("Q5_0 expert row k is not a multiple of 32");
            for (uint32_t b = 0; b < k / 32; ++b) {
                const uint8_t* block = row + static_cast<size_t>(b) * 22;
                const float d = half_to_float(static_cast<uint16_t>(block[0] | (block[1] << 8)));
                uint32_t qh = 0;
                std::memcpy(&qh, block + 2, sizeof(qh));
                float acc[R];
                for (int r = 0; r < R; ++r) acc[r] = 0.0f;
                for (int j = 0; j < 16; ++j) {
                    const int lo = static_cast<int>((block[6 + j] & 0xFu) | (((qh >> j) & 1u) << 4)) - 16;
                    const int hi = static_cast<int>((block[6 + j] >> 4) | (((qh >> (j + 16)) & 1u) << 4)) - 16;
                    for (int r = 0; r < R; ++r) {
                        acc[r] += static_cast<float>(lo) * x[static_cast<uint64_t>(r) * x_stride + b * 32 + j];
                        acc[r] += static_cast<float>(hi) * x[static_cast<uint64_t>(r) * x_stride + b * 32 + 16 + j];
                    }
                }
                for (int r = 0; r < R; ++r) sum[r] += d * acc[r];
            }
            break;
        }
        case CpuExpertType::Q4_K: {
            if (k % 256 != 0) throw std::runtime_error("Q4_K expert row k is not a multiple of 256");
            for (uint32_t b = 0; b < k / 256; ++b) {
                const uint8_t* block = row + static_cast<size_t>(b) * 144;
                const float d = half_to_float(static_cast<uint16_t>(block[0] | (block[1] << 8)));
                const float dmin = half_to_float(static_cast<uint16_t>(block[2] | (block[3] << 8)));
                for (int j = 0; j < 8; ++j) {
                    uint8_t sc = 0, mn = 0;
                    q4_k_scale_min(j, block + 4, sc, mn);
                    const bool high = (j & 1) != 0;
                    for (int l = 0; l < 32; ++l) {
                        const uint8_t byte = block[16 + (j / 2) * 32 + l];
                        const int q = high ? (byte >> 4) : (byte & 0xF);
                        const float wv = d * static_cast<float>(sc) * static_cast<float>(q) -
                                         dmin * static_cast<float>(mn);
                        for (int r = 0; r < R; ++r) {
                            sum[r] += wv * x[static_cast<uint64_t>(r) * x_stride + b * 256 + j * 32 + l];
                        }
                    }
                }
            }
            break;
        }
        case CpuExpertType::Q6_K: {
            if (k % 256 != 0) throw std::runtime_error("Q6_K expert row k is not a multiple of 256");
            for (uint32_t b = 0; b < k / 256; ++b) {
                const uint8_t* block = row + static_cast<size_t>(b) * 210;
                const uint8_t* ql = block;
                const uint8_t* qh = block + 128;
                const int8_t* sc = reinterpret_cast<const int8_t*>(block + 192);
                const float d = half_to_float(static_cast<uint16_t>(block[208] | (block[209] << 8)));
                for (int hf = 0; hf < 2; ++hf) {
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const int q1 = static_cast<int>((ql[l] & 0xFu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                        const int q2 = static_cast<int>((ql[l + 32] & 0xFu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                        const int q3 = static_cast<int>((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
                        const int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
                        const uint32_t base = b * 256 + hf * 128;
                        const float w1 = d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1);
                        const float w2 = d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2);
                        const float w3 = d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3);
                        const float w4 = d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4);
                        for (int r = 0; r < R; ++r) {
                            const uint64_t xb = static_cast<uint64_t>(r) * x_stride + base;
                            sum[r] += w1 * x[xb + l];
                            sum[r] += w2 * x[xb + 32 + l];
                            sum[r] += w3 * x[xb + 64 + l];
                            sum[r] += w4 * x[xb + 96 + l];
                        }
                    }
                    ql += 64;
                    qh += 32;
                    sc += 8;
                }
            }
            break;
        }
    }
    for (int r = 0; r < R; ++r) out[r] = sum[r];
}

#if STRATA_CPU_X86_SIMD

// The GGUF block dequantizers, in the same formulas and order as the scalar dots.  They fill a small float block once;
// the AVX-512 dot then reads it for up to four activation rows.
void dequant_q8_block(const uint8_t* block, float* w) {
    const float d = half_to_float(static_cast<uint16_t>(block[0] | (block[1] << 8)));
    const int8_t* q = reinterpret_cast<const int8_t*>(block + 2);
    for (int i = 0; i < 32; ++i) w[i] = d * static_cast<float>(q[i]);
}

void dequant_q5_block(const uint8_t* block, float* w) {
    const float d = half_to_float(static_cast<uint16_t>(block[0] | (block[1] << 8)));
    uint32_t qh = 0;
    std::memcpy(&qh, block + 2, sizeof(qh));
    for (int j = 0; j < 16; ++j) {
        const int lo = static_cast<int>((block[6 + j] & 0xFu) | (((qh >> j) & 1u) << 4)) - 16;
        const int hi = static_cast<int>((block[6 + j] >> 4) | (((qh >> (j + 16)) & 1u) << 4)) - 16;
        w[j] = d * static_cast<float>(lo);
        w[16 + j] = d * static_cast<float>(hi);
    }
}

void dequant_q4k_block(const uint8_t* block, float* w) {
    const float d = half_to_float(static_cast<uint16_t>(block[0] | (block[1] << 8)));
    const float dmin = half_to_float(static_cast<uint16_t>(block[2] | (block[3] << 8)));
    for (int j = 0; j < 8; ++j) {
        uint8_t sc = 0, mn = 0;
        q4_k_scale_min(j, block + 4, sc, mn);
        const bool high = (j & 1) != 0;
        for (int l = 0; l < 32; ++l) {
            const uint8_t byte = block[16 + (j / 2) * 32 + l];
            const int q = high ? (byte >> 4) : (byte & 0xF);
            w[j * 32 + l] = d * static_cast<float>(sc) * static_cast<float>(q) - dmin * static_cast<float>(mn);
        }
    }
}

void dequant_q6k_block(const uint8_t* block, float* w) {
    const uint8_t* ql = block;
    const uint8_t* qh = block + 128;
    const int8_t* sc = reinterpret_cast<const int8_t*>(block + 192);
    const float d = half_to_float(static_cast<uint16_t>(block[208] | (block[209] << 8)));
    for (int hf = 0; hf < 2; ++hf) {
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int q1 = static_cast<int>((ql[l] & 0xFu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
            const int q2 = static_cast<int>((ql[l + 32] & 0xFu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
            const int q3 = static_cast<int>((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
            const int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
            const uint32_t base = hf * 128;
            w[base + l] = d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1);
            w[base + 32 + l] = d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2);
            w[base + 64 + l] = d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3);
            w[base + 96 + l] = d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4);
        }
        ql += 64;
        qh += 32;
        sc += 8;
    }
}

// The AVX-512 kernel: one weight row decoded once, up to four activation rows accumulated in 16 float lanes each.
// The lane order is not the scalar order, so its result is within rounding of the scalar dot, not bit-equal.
__attribute__((target("avx512f,avx512bw,avx512vl,avx2,fma")))
void avx512_dot_row_x(CpuExpertType type, const uint8_t* row, const float* x, uint32_t x_stride, uint32_t rows,
                      uint32_t k, float* out) {
    __m512 acc[4];
    for (int r = 0; r < 4; ++r) acc[r] = _mm512_setzero_ps();
    float tail[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    alignas(64) float w[256];

#define STRATA_DOT_CHUNKS(W, OFF, N)                                                                    \
    do {                                                                                               \
        for (uint32_t chunk = 0; chunk < (N); chunk += 16) {                                           \
            const __m512 wv = _mm512_loadu_ps((W) + chunk);                                            \
            for (uint32_t r = 0; r < rows; ++r) {                                                      \
                const __m512 xv =                                                                      \
                    _mm512_loadu_ps(x + static_cast<uint64_t>(r) * x_stride + (OFF) + chunk);           \
                acc[r] = _mm512_fmadd_ps(wv, xv, acc[r]);                                              \
            }                                                                                          \
        }                                                                                              \
    } while (0)

    switch (type) {
        case CpuExpertType::F32: {
            const float* wf = reinterpret_cast<const float*>(row);
            const uint32_t nv = k & ~15u;
            STRATA_DOT_CHUNKS(wf, 0, nv);
            for (uint32_t i = nv; i < k; ++i) {
                const float wv = wf[i];
                for (uint32_t r = 0; r < rows; ++r) tail[r] += wv * x[static_cast<uint64_t>(r) * x_stride + i];
            }
            break;
        }
        case CpuExpertType::Q8_0:
            for (uint32_t b = 0; b < k / 32; ++b) {
                dequant_q8_block(row + static_cast<size_t>(b) * 34, w);
                STRATA_DOT_CHUNKS(w, b * 32, 32);
            }
            break;
        case CpuExpertType::Q5_0:
            for (uint32_t b = 0; b < k / 32; ++b) {
                dequant_q5_block(row + static_cast<size_t>(b) * 22, w);
                STRATA_DOT_CHUNKS(w, b * 32, 32);
            }
            break;
        case CpuExpertType::Q4_K:
            for (uint32_t b = 0; b < k / 256; ++b) {
                dequant_q4k_block(row + static_cast<size_t>(b) * 144, w);
                STRATA_DOT_CHUNKS(w, b * 256, 256);
            }
            break;
        case CpuExpertType::Q6_K:
            for (uint32_t b = 0; b < k / 256; ++b) {
                dequant_q6k_block(row + static_cast<size_t>(b) * 210, w);
                STRATA_DOT_CHUNKS(w, b * 256, 256);
            }
            break;
    }
#undef STRATA_DOT_CHUNKS

    alignas(64) float lanes[16];
    for (uint32_t r = 0; r < rows; ++r) {
        _mm512_store_ps(lanes, acc[r]);
        float sum = tail[r];
        for (int i = 0; i < 16; ++i) sum += lanes[i];
        out[r] = sum;
    }
}

bool cpu_simd_avx512() {
    static const bool available = [] {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
               __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("fma");
    }();
    return available;
}

#endif  // STRATA_CPU_X86_SIMD

float gelu_tanh(float g) {
    return 0.5f * g * (1.0f + std::tanh(0.7978845608028654f * (g + 0.044715f * g * g * g)));
}

}  // namespace

CpuExpertPool::CpuExpertPool(int threads) {
    threads = std::max(1, threads);
    workers_.reserve(static_cast<size_t>(threads - 1));
    for (int i = 1; i < threads; ++i) workers_.emplace_back([this] { worker(); });
}

CpuExpertPool::~CpuExpertPool() {
    {
        const std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
        ++generation_;
    }
    wake_.notify_all();
    for (auto& thread : workers_) thread.join();
}

void CpuExpertPool::worker() {
    uint64_t seen = 0;
    for (;;) {
        std::function<void(int)> fn;
        int n = 0;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            wake_.wait(lock, [&] { return stop_ || generation_ != seen; });
            if (stop_) return;
            seen = generation_;
            fn = fn_;
            n = n_;
        }
        for (;;) {
            const int i = next_.fetch_add(1, std::memory_order_relaxed);
            if (i >= n) break;
            {
                const TaskScope scope;
                fn(i);
            }
        }
        {
            const std::lock_guard<std::mutex> lock(mutex_);
            if (--active_ == 0) wake_.notify_all();
        }
    }
}

void CpuExpertPool::run(int n, const std::function<void(int)>& fn) {
    if (n <= 0) return;
    if (in_task || n == 1 || workers_.empty()) {
        // A one-task call, a pool of one, or a call from inside a task: the calling thread runs it, so a nested call
        // never overwrites the active run's fn_ and n_ under its workers.
        for (int i = 0; i < n; ++i) fn(i);
        return;
    }
    {
        const std::lock_guard<std::mutex> lock(mutex_);
        fn_ = fn;
        n_ = n;
        next_.store(0, std::memory_order_relaxed);
        active_ = static_cast<int>(workers_.size());
        ++generation_;
    }
    wake_.notify_all();
    int i = next_.fetch_add(1, std::memory_order_relaxed);
    while (i < n) {
        {
            const TaskScope scope;
            fn(i);
        }
        i = next_.fetch_add(1, std::memory_order_relaxed);
    }
    std::unique_lock<std::mutex> lock(mutex_);
    wake_.wait(lock, [&] { return active_ == 0; });
}

uint64_t cpu_expert_row_bytes(CpuExpertType type, uint32_t k) {
    switch (type) {
        case CpuExpertType::F32: return static_cast<uint64_t>(k) * 4;
        case CpuExpertType::Q8_0: return (k / 32) * 34ull;
        case CpuExpertType::Q5_0: return (k / 32) * 22ull;
        case CpuExpertType::Q4_K: return (k / 256) * 144ull;
        case CpuExpertType::Q6_K: return (k / 256) * 210ull;
    }
    return 0;
}

float cpu_expert_dot_scalar(CpuExpertType type, const uint8_t* row, const float* x, uint32_t k) {
    if (row == nullptr || x == nullptr) throw std::runtime_error("CPU expert dot has a null pointer");
    float out = 0.0f;
    scalar_dot_rows<1>(type, row, 0, x, k, &out);
    return out;
}

void cpu_expert_dot4_scalar(CpuExpertType type, const uint8_t* row, uint64_t row_bytes, const float* x, uint32_t k,
                            float out[4]) {
    if (row == nullptr || x == nullptr) throw std::runtime_error("CPU expert dot4 has a null pointer");
    if (row_bytes == 0) throw std::runtime_error("CPU expert dot4 has no row stride");
    scalar_dot_rows<4>(type, row, row_bytes, x, k, out);
}

void cpu_expert_dot_row_scalar(CpuExpertType type, const uint8_t* row, const float* x, uint32_t x_stride,
                               uint32_t rows, uint32_t k, float out[4]) {
    if (row == nullptr || x == nullptr) throw std::runtime_error("CPU expert dot row has a null pointer");
    if (rows == 0 || rows > 4) throw std::runtime_error("CPU expert dot row needs 1..4 rows");
    if (x_stride < k) throw std::runtime_error("CPU expert dot row has a narrow stride");
    switch (rows) {
        case 1: scalar_dot_row_x<1>(type, row, x, x_stride, k, out); break;
        case 2: scalar_dot_row_x<2>(type, row, x, x_stride, k, out); break;
        case 3: scalar_dot_row_x<3>(type, row, x, x_stride, k, out); break;
        case 4: scalar_dot_row_x<4>(type, row, x, x_stride, k, out); break;
    }
}

float cpu_expert_dot(CpuExpertType type, const uint8_t* row, const float* x, uint32_t k) {
#if STRATA_CPU_X86_SIMD
    if (row != nullptr && x != nullptr && cpu_simd_avx512()) {
        float out = 0.0f;
        avx512_dot_row_x(type, row, x, 0, 1, k, &out);
        return out;
    }
#endif
    return cpu_expert_dot_scalar(type, row, x, k);
}

void cpu_expert_dot4(CpuExpertType type, const uint8_t* row, uint64_t row_bytes, const float* x, uint32_t k,
                     float out[4]) {
    if (row == nullptr || x == nullptr) throw std::runtime_error("CPU expert dot4 has a null pointer");
    if (row_bytes == 0) throw std::runtime_error("CPU expert dot4 has no row stride");
#if STRATA_CPU_X86_SIMD
    if (cpu_simd_avx512()) {
        for (uint32_t r = 0; r < 4; ++r) {
            avx512_dot_row_x(type, row + static_cast<uint64_t>(r) * row_bytes, x, 0, 1, k, &out[r]);
        }
        return;
    }
#endif
    cpu_expert_dot4_scalar(type, row, row_bytes, x, k, out);
}

void cpu_expert_dot_row(CpuExpertType type, const uint8_t* row, const float* x, uint32_t x_stride, uint32_t rows,
                        uint32_t k, float out[4]) {
    if (row == nullptr || x == nullptr) throw std::runtime_error("CPU expert dot row has a null pointer");
    if (rows == 0 || rows > 4) throw std::runtime_error("CPU expert dot row needs 1..4 rows");
    if (x_stride < k) throw std::runtime_error("CPU expert dot row has a narrow stride");
#if STRATA_CPU_X86_SIMD
    if (cpu_simd_avx512()) {
        avx512_dot_row_x(type, row, x, x_stride, rows, k, out);
        return;
    }
#endif
    cpu_expert_dot_row_scalar(type, row, x, x_stride, rows, k, out);
}

void cpu_expert_batch(CpuExpertPool& pool, CpuExpertType gu_type, CpuExpertType down_type, uint32_t n_embd,
                      uint32_t e_ff, const std::vector<CpuExpertBatch>& experts) {
    if (n_embd == 0 || e_ff == 0) throw std::runtime_error("CPU expert batch has an empty shape");
    if (n_embd % 4 != 0 || e_ff % 4 != 0) {
        throw std::runtime_error("CPU expert batch needs widths divisible by 4 for its four-row products");
    }
    const uint64_t gu_row = cpu_expert_row_bytes(gu_type, n_embd);
    const uint64_t down_row = cpu_expert_row_bytes(down_type, e_ff);
    for (size_t e = 0; e < experts.size(); ++e) {
        const CpuExpertBatch& b = experts[e];
        if (b.rows == 0) continue;
        if (b.weights.gate_up == nullptr || b.weights.down == nullptr || b.x == nullptr || b.out == nullptr) {
            throw std::runtime_error("CPU expert batch entry " + std::to_string(e) + " has a null pointer");
        }
        if (b.x_stride < n_embd || b.out_stride < n_embd) {
            throw std::runtime_error("CPU expert batch entry " + std::to_string(e) + " has a narrow stride");
        }
    }
    pool.run(static_cast<int>(experts.size()), [&](int task) {
        const CpuExpertBatch& b = experts[static_cast<size_t>(task)];
        if (b.rows == 0) return;
        if (batch_act.size() < static_cast<size_t>(4) * e_ff) batch_act.resize(static_cast<size_t>(4) * e_ff);
        // Four compact rows a pass: every weight row is decoded once for the four, the read that dominates.  The
        // activation is kept as four [e_ff] rows for the down projection's own four-row pass.
        for (uint32_t first = 0; first < b.rows; first += 4) {
            const uint32_t nr = std::min(4u, b.rows - first);
            const float* const x = b.x + static_cast<size_t>(first) * b.x_stride;
            float* const out = b.out + static_cast<size_t>(first) * b.out_stride;
            for (uint32_t row = 0; row < e_ff; ++row) {
                float g[4], u[4];
                cpu_expert_dot_row(gu_type, b.weights.gate_up + static_cast<uint64_t>(row) * gu_row, x, b.x_stride,
                                   nr, n_embd, g);
                cpu_expert_dot_row(gu_type, b.weights.gate_up + static_cast<uint64_t>(e_ff + row) * gu_row, x,
                                   b.x_stride, nr, n_embd, u);
                for (uint32_t r = 0; r < nr; ++r) {
                    batch_act[static_cast<size_t>(r) * e_ff + row] = gelu_tanh(g[r]) * u[r];
                }
            }
            for (uint32_t row = 0; row < n_embd; ++row) {
                float y[4];
                cpu_expert_dot_row(down_type, b.weights.down + static_cast<uint64_t>(row) * down_row,
                                   batch_act.data(), e_ff, nr, e_ff, y);
                for (uint32_t r = 0; r < nr; ++r) out[static_cast<size_t>(r) * b.out_stride + row] = y[r];
            }
        }
    });
}

void cpu_expert_misses(CpuExpertPool& pool, CpuExpertType gu_type, CpuExpertType down_type, uint32_t n_embd,
                       uint32_t e_ff, const float* x, const std::vector<CpuExpertRows>& misses,
                       std::vector<float>& out) {
    if (x == nullptr) throw std::runtime_error("CPU expert misses has no input");
    if (n_embd == 0 || e_ff == 0) throw std::runtime_error("CPU expert misses has an empty shape");
    if (n_embd % 4 != 0 || e_ff % 4 != 0) {
        throw std::runtime_error("CPU expert misses needs widths divisible by 4 for its four-row products");
    }
    for (size_t e = 0; e < misses.size(); ++e) {
        if (misses[e].gate_up == nullptr || misses[e].down == nullptr) {
            throw std::runtime_error("CPU expert miss " + std::to_string(e) + " has no host slice");
        }
    }
    const uint64_t gu_row = cpu_expert_row_bytes(gu_type, n_embd);
    const uint64_t down_row = cpu_expert_row_bytes(down_type, e_ff);
    const size_t count = misses.size();
    std::vector<float> act(count * static_cast<size_t>(e_ff));

    // Gate and up, four weight rows a task; the two products share one pass over x.  The activation is
    // tanh-GELU(gate) * up, the shader's geglu_mul.
    const uint32_t gu_tasks = (e_ff + 3) / 4;
    pool.run(static_cast<int>(count * gu_tasks), [&](int task) {
        const size_t e = static_cast<size_t>(task) / gu_tasks;
        const uint32_t row = 4u * (static_cast<uint32_t>(task) % gu_tasks);
        const uint32_t rows = std::min(4u, e_ff - row);
        const CpuExpertRows& slice = misses[e];
        const uint8_t* gate = slice.gate_up + static_cast<uint64_t>(row) * gu_row;
        const uint8_t* up = slice.gate_up + static_cast<uint64_t>(e_ff + row) * gu_row;
        float g[4], u[4];
        cpu_expert_dot4(gu_type, gate, gu_row, x, n_embd, g);
        cpu_expert_dot4(gu_type, up, gu_row, x, n_embd, u);
        for (uint32_t j = 0; j < rows; ++j) act[e * e_ff + row + j] = gelu_tanh(g[j]) * u[j];
    });

    // Down, four output rows a task, against its own expert's activation.
    out.assign(count * static_cast<size_t>(n_embd), 0.0f);
    const uint32_t down_tasks = n_embd / 4;
    pool.run(static_cast<int>(count * down_tasks), [&](int task) {
        const size_t e = static_cast<size_t>(task) / down_tasks;
        const uint32_t row = 4u * (static_cast<uint32_t>(task) % down_tasks);
        const uint8_t* down = misses[e].down + static_cast<uint64_t>(row) * down_row;
        float y[4];
        cpu_expert_dot4(down_type, down, down_row, act.data() + e * e_ff, e_ff, y);
        for (uint32_t j = 0; j < 4; ++j) out[e * n_embd + row + j] = y[j];
    });
}

}  // namespace strata::vk
