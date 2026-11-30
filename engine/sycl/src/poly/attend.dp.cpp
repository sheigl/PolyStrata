// sycl/src/poly/attend.dp.cpp - attend_batch() on SYCL: one pass over the keys a token reads.
//
// The arithmetic is attend_batch()'s: a token at position p reads the rows lo .. p of the caches, lo being 0 or
// p - window + 1 with a window; row j lives at (ring ? j % ring : j); a head h reads kv head h / (n_head / kv_heads);
// the scores are the queries' dot products with the keys times `scale`, and the softmax's max is taken over the scores
// and the head's sink together, with exp(sink - max) joining the denominator (attn_softmax_body in kernels.cu).
// ml_out gets the pair (max, sum) a head's softmax settled on, at ((first + row) * n_head + h) * 2.
//
// It is one work-item a (token, head) walking its keys, where the CUDA build splits the same work across a score, a
// softmax and a value kernel with cuBLAS in between.  So the sums are added in another order than that build's and the
// results agree to float rounding, not to the bit; the parity test compares this against the host's own arithmetic.
// The paths this does not take say so instead of computing something else: whole (the drafter's), the relative-position
// bias, and the shared-memory workspace that a split block of keys would need.
#include "strata/poly/kernels.hpp"

#include "poly/stream.hpp"
#include "strata/gpu/runtime.hpp"

#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace strata::poly {
namespace {

inline sycl::queue& q_of(void* stream) { return gpu::queue_for(stream); }

inline float half_to_float(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t expo = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    uint32_t bits;
    if (expo == 0) {
        bits = sign;   // subnormal halves are zero after the rounding an attention weight keeps
    } else if (expo == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((expo + 112) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

}  // namespace

void attend_batch(void* blas, const float* q, const uint16_t* kcache, const uint16_t* vcache, int64_t pos, int rows,
                  float* score, size_t score_floats, float* work, float* out, int dim, int n_head, int kv_heads,
                  float scale, void* stream, int window, int ring, bool whole, Kvq8 kq8, Kvq8 vq8, uint16_t* kwork,
                  uint16_t* vwork, size_t work_halves, const float* sinks, float* ml_out, const AttnBias* bias) {
    (void) blas;
    (void) score;
    (void) score_floats;
    (void) work;
    (void) kwork;
    (void) vwork;
    (void) work_halves;
    if (bias) throw std::invalid_argument("SYCL attend_batch: relative-position bias");
    if (whole) throw std::invalid_argument("SYCL attend_batch: whole (the drafter's cache)");
    if (dim > 64) throw std::invalid_argument("SYCL attend_batch: a head wider than 64 values");
    if (rows <= 0 || dim <= 0 || n_head <= 0 || kv_heads <= 0 || n_head % kv_heads != 0) return;

    const int per = n_head / kv_heads;
    const int width = kv_heads * dim;
    const bool kq = kq8.codes != nullptr;
    const bool vq = vq8.codes != nullptr;
    const size_t krs = kq8.rs ? kq8.rs : (size_t) width;          // codes a row
    const size_t kss = kq8.ss ? kq8.ss : krs / 32;                // scales a row
    const size_t vrs = vq8.rs ? vq8.rs : (size_t) width;
    const size_t vss = vq8.ss ? vq8.ss : vrs / 32;

    sycl::queue& qd = q_of(stream);
    qd.parallel_for(sycl::range<1>((size_t) rows * (size_t) n_head), [=](sycl::id<1> id) {
        const int row = (int) (id[0] / (size_t) n_head);
        const int h = (int) (id[0] % (size_t) n_head);
        const int kvh = h / per;
        const int64_t p = pos + row;
        const int64_t lo = window > 0 && p >= window ? p - window + 1 : 0;
        const float* qh = q + ((size_t) row * n_head + h) * (size_t) dim;

        // the head's sink joins the max and the denominator, never the numerator
        float mx = sinks ? sinks[h] : -INFINITY;
        for (int64_t j = lo; j <= p; ++j) {
            const int64_t r = ring > 0 ? j % ring : j;
            float dot = 0.0f;
            for (int i = 0; i < dim; ++i) {
                const size_t at = (size_t) kvh * (size_t) dim + (size_t) i;
                const float kv = kq ? (float) kq8.codes[(size_t) r * krs + at] *
                                          half_to_float(kq8.scales[(size_t) r * kss + at / 32])
                                    : half_to_float(kcache[(size_t) r * (size_t) width + at]);
                dot += qh[i] * kv;
            }
            mx = sycl::fmax(mx, dot * scale);
        }
        // second pass: the weights and the weighted values, in the same order of sums
        float sum = sinks ? sycl::exp(sinks[h] - mx) : 0.0f;
        float acc[64];
        for (int i = 0; i < dim; ++i) acc[i] = 0.0f;
        for (int64_t j = lo; j <= p; ++j) {
            const int64_t r = ring > 0 ? j % ring : j;
            float dot = 0.0f;
            for (int i = 0; i < dim; ++i) {
                const size_t at = (size_t) kvh * (size_t) dim + (size_t) i;
                const float kv = kq ? (float) kq8.codes[(size_t) r * krs + at] *
                                          half_to_float(kq8.scales[(size_t) r * kss + at / 32])
                                    : half_to_float(kcache[(size_t) r * (size_t) width + at]);
                dot += qh[i] * kv;
            }
            const float w = sycl::exp(dot * scale - mx);
            sum += w;
            for (int i = 0; i < dim; ++i) {
                const size_t at = (size_t) kvh * (size_t) dim + (size_t) i;
                const float vv = vq ? (float) vq8.codes[(size_t) r * vrs + at] *
                                          half_to_float(vq8.scales[(size_t) r * vss + at / 32])
                                    : half_to_float(vcache[(size_t) r * (size_t) width + at]);
                acc[i] += w * vv;
            }
        }
        const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
        float* oh = out + ((size_t) row * n_head + h) * (size_t) dim;
        for (int i = 0; i < dim; ++i) oh[i] = acc[i] * inv;
        if (ml_out) {
            const size_t idx = ((size_t) row * n_head + h) * 2;
            ml_out[idx + 0] = mx;
            ml_out[idx + 1] = sum;
        }
    });
}

}  // namespace strata::poly
