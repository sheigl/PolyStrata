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
// 256 values needs 2, 4 or 8 of them.  The keys are read ONCE: the softmax runs online, so a new max rescales the
// running sum and the accumulator by exp(old_max - new_max) - the same exp()s the two-pass softmax of kernels.cu
// takes, added in another order.  The CUDA build splits the same work across a score, a softmax and a value kernel
// with cuBLAS between them, so the sums are added in another order and the results agree to float rounding, not to
// the bit; the parity test compares this against the host's own arithmetic.
//
// Everything the kernel needs is a launch argument: a struct the caller built on its own stack (AttnBias) is copied
// by value here, because the card runs after that frame is gone.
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

/// attn_softmax_block_kernel's bias, the part that comes from the key: the table's column for the key's distance
/// from the query, dotted with the query's n_rel values.  Every lane of the group asks for the same column, so the
/// table read is one broadcast; n_rel is at most 32 for every model that has relative positions, so the lanes take
/// one value each and shuffle the sum instead of all 32 of them working the same 16 products out.
inline float bias_term(const AttnBias& b, int n_head, int row, int h, int64_t dist, const sycl::sub_group& sg,
                       int lane) {
    if (!(dist >= 0 && dist < b.extent)) return 0.0f;
    const float* col = b.table + (size_t) dist * (size_t) b.n_rel;
    const float* rr = b.r + ((size_t) row * (size_t) n_head + h) * (size_t) b.n_rel;
    if (b.n_rel <= 32) {
        const float part = (lane < b.n_rel) ? col[lane] * rr[lane] : 0.0f;
        return sycl::reduce_over_group(sg, part, sycl::plus<float>());
    }
    float add = 0.0f;
    for (int i = 0; i < b.n_rel; ++i) add += col[i] * rr[i];
    return add;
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

    // The bias goes into the launch BY VALUE.  Every engine passes one that lives on the caller's stack
    // (inkling2.cpp's `AttnBias bias`, inkling.dp.cpp's `AttnBias b`), which is gone before the card runs; the
    // pointers inside it are USM device pointers, so the copy is all the kernel needs.
    const bool has_bias = (bias != nullptr);
    const AttnBias bval = has_bias ? *bias : AttnBias{};
    // The head's sink that joins the softmax denominator has score 0 for a model with a bias - Inkling 2 hands over
    // a buffer of zeros for it, and a model that needs no buffer for a constant says so by leaving `sinks` null.
    const bool zero_sink = !sinks && has_bias && bval.sink != nullptr;

    sycl::queue& qd = q_of(stream);
    // The work-group is 32 and the kernel treats it as ONE sub-group: the key's dot product and bias_term()'s n_rel
    // dot are reduce_over_group() over the group, and bias_term() hands lane i the i'th value.  On a 16-lane
    // sub-group the two halves would each sum half a dot and lanes 16..31 would get a bias of 0, so the scores of one
    // head would differ between the halves.  The build's -fsycl-default-sub-group-size=32 is not enough: say it on
    // the kernel too, so a build that drops that flag refuses to run this kernel instead of computing wrong scores.
    qd.parallel_for(sycl::nd_range<1>((size_t) rows * (size_t) n_head * 32, 32),
                    [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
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

        // One pass, online: a key's score arrives, the running max moves to take it, and what the accumulator has
        // so far is rescaled by the same factor, so the weights come out of the same exp()s the two-pass softmax
        // of kernels.cu takes - over the keys and the head's sink together, the sink's own term being
        // exp(sink - max) with no value to weigh.
        const float sink_score = sinks ? sinks[h] : 0.0f;
        const bool has_sink = (sinks != nullptr) || zero_sink;
        float mx = has_sink ? sink_score : -INFINITY;
        // exp(sink_score - sink_score), and no term at all for a sink of -INFINITY: it is not in the softmax
        float sum = (has_sink && sink_score != -INFINITY) ? 1.0f : 0.0f;
        float acc[kMaxPerLane];
        for (int k = 0; k < per_lane; ++k) acc[k] = 0.0f;

        for (int64_t j = lo; j <= p; ++j) {
            const int64_t r = ring > 0 ? j % ring : j;
            float part = 0.0f;
            for (int k = 0; k < per_lane; ++k) {
                const int i = lane + k * 32;
                const size_t at = (size_t) kvh * (size_t) dim + (size_t) i;
                const float kv = kq ? (float) kq8.codes[(size_t) r * krs + at] *
                                          (float) sycl::bit_cast<sycl::half>(kq8.scales[(size_t) r * kss + at / 32])
                                    : (float) sycl::bit_cast<sycl::half>(kcache[(size_t) r * (size_t) width + at]);
                part += qv[k] * kv;
            }
            const float dot = sycl::reduce_over_group(sg, part, sycl::plus<float>());
            float sc = dot * scale;
            if (has_bias)
                sc += bias_term(bval, n_head, row, h, p - j, sg, lane) - bval.sink[((size_t) row * n_head + h)];

            const float new_mx = sycl::fmax(mx, sc);
            const float rescale = (mx == -INFINITY) ? 0.0f : sycl::exp(mx - new_mx);
            // a score of -INFINITY (a masked key, a -INFINITY sink) is not in the softmax: exp(-inf - -inf) is NaN
            const float w = (sc == -INFINITY && new_mx == -INFINITY) ? 0.0f : sycl::exp(sc - new_mx);
            sum = sum * rescale + w;
            mx = new_mx;
            for (int k = 0; k < per_lane; ++k) {
                const int i = lane + k * 32;
                const size_t at = (size_t) kvh * (size_t) dim + (size_t) i;
                const float vv = vq ? (float) vq8.codes[(size_t) r * vrs + at] *
                                          (float) sycl::bit_cast<sycl::half>(vq8.scales[(size_t) r * vss + at / 32])
                                    : (float) sycl::bit_cast<sycl::half>(vcache[(size_t) r * (size_t) width + at]);
                acc[k] = acc[k] * rescale + w * vv;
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
