// sycl/src/poly/attend.dp.cpp - attend_batch() on SYCL: the keys a token reads, one pass over them.
//
// The arithmetic is attend_batch()'s: a token at position p reads the rows lo .. p of the caches, lo being 0 or
// p - window + 1 with a window; row j lives at (ring ? j % ring : j); a head h reads kv head h / (n_head / kv_heads);
// a score is the queries' dot products with the keys times `scale`, and the softmax's max is taken over the scores
// and the head's sink together, with exp(sink - max) joining the denominator (attn_softmax_body in kernels.cu).
// ml_out gets the pair (max, sum) a head's softmax settled on, at ((row * n_head + h) * 2).
//
// With a bias (AttnBias), attn_softmax_block_kernel's rule: a score gets its key's table column by distance, the dot
// of the query's n_rel values with table[dist], and loses the token's sink, where it lies.
//
// One work-group of 32 is a (token, head); a lane holds the dimensions lane, lane + 32, ... so a head of 64, 128 or
// 256 values needs 2, 4 or 8 of them.  The CUDA build splits the same work across a score, a softmax and a value
// kernel with cuBLAS between them, so the sums are added in another order and the results agree to float rounding,
// not to the bit; the parity test compares this against the host's own arithmetic.
//
// The paths this does not take say so instead of computing something else: `whole` (the drafter's cache).
#include "strata/poly/kernels.hpp"

#include "poly/stream.hpp"
#include "strata/gpu/runtime.hpp"

#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace strata::poly {
namespace {

constexpr int kMaxPerLane = 8;   // a lane's values: heads up to 256 wide

inline sycl::queue& q_of(void* stream) { return gpu::queue_for(stream); }

inline float half_to_float(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t expo = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    uint32_t bits;
    if (expo == 0) bits = sign;   // a subnormal half is zero at the weight an attention keeps
    else if (expo == 31) bits = sign | 0x7F800000u | (mant << 13);
    else bits = sign | ((expo + 112) << 23) | (mant << 13);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

/// attn_softmax_block_kernel's bias: table holds n_rel values a distance, r n_rel a (token, head).
inline float biased(const AttnBias* b, int row, int h, int64_t p, int64_t key, int n_head, float sc) {
    if (!b) return sc;
    const int64_t dist = p - key;
    float add = 0.0f;
    if (dist >= 0 && dist < b->extent) {
        const float* col = b->table + (size_t) dist * (size_t) b->n_rel;
        const float* rr = b->r + ((size_t) row * (size_t) n_head + h) * (size_t) b->n_rel;
        for (int i = 0; i < b->n_rel; ++i) add += col[i] * rr[i];
    }
    const float sink = b->sink[((size_t) row * (size_t) n_head + h)];
    return sc + add - sink;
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
    if (whole) throw std::invalid_argument("SYCL attend_batch: whole (the drafter's cache)");
    if (dim <= 0 || dim % 32 != 0 || dim > 32 * kMaxPerLane)
        throw std::invalid_argument("SYCL attend_batch: 32 to 256 values a head, a multiple of 32");
    if (rows <= 0 || n_head <= 0 || kv_heads <= 0 || n_head % kv_heads != 0) return;

    const int per = n_head / kv_heads;
    const int width = kv_heads * dim;
    const int lanes = 32;
    const int per_lane = dim / lanes;
    const bool kq = kq8.codes != nullptr;
    const bool vq = vq8.codes != nullptr;
    const size_t krs = kq8.rs ? kq8.rs : (size_t) width;   // codes a row
    const size_t kss = kq8.ss ? kq8.ss : krs / 32;         // scales a row
    const size_t vrs = vq8.rs ? vq8.rs : (size_t) width;
    const size_t vss = vq8.ss ? vq8.ss : vrs / 32;

    sycl::queue& qd = q_of(stream);
    qd.parallel_for(sycl::nd_range<1>((size_t) rows * (size_t) n_head * 32, 32), [=](sycl::nd_item<1> it) {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = (int) it.get_local_id(0);
        const int flat = (int) (it.get_global_id(0) / 32);
        const int row = flat / n_head, h = flat % n_head;
        const int kvh = h / per;
        const int64_t p = pos + row;
        const int64_t lo = window > 0 && p >= window ? p - window + 1 : 0;
        const float* qh = q + ((size_t) row * n_head + h) * (size_t) dim;

        float qv[kMaxPerLane];
        for (int k = 0; k < per_lane; ++k) qv[k] = qh[lane + k * 32];

        // the head's sink joins the max, never the numerator
        float mx = sinks ? sinks[h] : -INFINITY;
        for (int64_t j = lo; j <= p; ++j) {
            const int64_t r = ring > 0 ? j % ring : j;
            float part = 0.0f;
            for (int k = 0; k < per_lane; ++k) {
                const int i = lane + k * 32;
                const size_t at = (size_t) kvh * (size_t) dim + (size_t) i;
                const float kv = kq ? (float) kq8.codes[(size_t) r * krs + at] *
                                          half_to_float(kq8.scales[(size_t) r * kss + at / 32])
                                    : half_to_float(kcache[(size_t) r * (size_t) width + at]);
                part += qv[k] * kv;
            }
            const float dot = sycl::reduce_over_group(sg, part, sycl::plus<float>());
            mx = sycl::fmax(mx, biased(bias, row, h, p, j, n_head, dot * scale));
        }

        float sum = sinks ? sycl::exp(sinks[h] - mx) : 0.0f;
        float acc[kMaxPerLane];
        for (int k = 0; k < per_lane; ++k) acc[k] = 0.0f;
        for (int64_t j = lo; j <= p; ++j) {
            const int64_t r = ring > 0 ? j % ring : j;
            float part = 0.0f;
            for (int k = 0; k < per_lane; ++k) {
                const int i = lane + k * 32;
                const size_t at = (size_t) kvh * (size_t) dim + (size_t) i;
                const float kv = kq ? (float) kq8.codes[(size_t) r * krs + at] *
                                          half_to_float(kq8.scales[(size_t) r * kss + at / 32])
                                    : half_to_float(kcache[(size_t) r * (size_t) width + at]);
                part += qv[k] * kv;
            }
            const float dot = sycl::reduce_over_group(sg, part, sycl::plus<float>());
            const float w = sycl::exp(biased(bias, row, h, p, j, n_head, dot * scale) - mx);
            sum += w;
            for (int k = 0; k < per_lane; ++k) {
                const int i = lane + k * 32;
                const size_t at = (size_t) kvh * (size_t) dim + (size_t) i;
                const float vv = vq ? (float) vq8.codes[(size_t) r * vrs + at] *
                                          half_to_float(vq8.scales[(size_t) r * vss + at / 32])
                                    : half_to_float(vcache[(size_t) r * (size_t) width + at]);
                acc[k] += w * vv;
            }
        }
        const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
        float* oh = out + ((size_t) row * n_head + h) * (size_t) dim;
        for (int k = 0; k < per_lane; ++k) oh[lane + k * 32] = acc[k] * inv;
        if (ml_out && lane == 0) {
            const size_t idx = ((size_t) row * n_head + h) * 2;
            ml_out[idx + 0] = mx;
            ml_out[idx + 1] = sum;
        }
    });
    gpu::sync_check(stream, "attend_batch");
}

}  // namespace strata::poly
