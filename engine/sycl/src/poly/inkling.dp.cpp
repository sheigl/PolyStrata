// sycl/src/poly/inkling.dp.cpp - Inkling 2's own kernels, as far as SYCL has them.
//
// The contract is src/poly/inkling2_kernels.hpp, and the numbers follow src/poly/inkling2.cu.  This first file carries
// the depth mix, whose arithmetic is mix_held()/mix_finish_held()'s:
//
//   ss[s]   = sum_i x[s][i]^2
//   sq[s][j]= sum_i x[s][i] * query[j][i]
//   inv[s]  = 1 / sqrt(ss[s] / n_embd + 1e-6)              (an RMS norm of the state, no weight)
//   v[s][j] = sq[s][j] * inv[s] / sqrt(n_embd)
//   coef[s][j] = softmax_s(v)[s] * inv[s]                   (the state's own scale folded in)
//   out[j][i]   = sum_s coef[s][j] * x[s][i]
//
// and then, with a norm output, rms_norm() of out[0].  The CUDA build keeps the whole row in registers and sums it in
// a warp/block tree; here one work-group of 32 holds a row and sums it with reduce_over_group, so the coefficients
// agree to float rounding, not always to the last bit.
#include "inkling2_kernels.hpp"   // InkStates and the mix declarations
#include "strata/poly/kernels.hpp"

#include "poly/stream.hpp"
#include "strata/gpu/runtime.hpp"

#include <sycl/sycl.hpp>

#include <cmath>
#include <stdexcept>

namespace strata::poly {
namespace {

inline sycl::queue& q_of(void* stream) { return gpu::queue_for(stream); }

constexpr int kMaxStates = 6;   // InkStates::kMax
constexpr int kMaxQueries = 4;  // kQueries

/// The outputs as kernel arguments: a host array of pointers cannot be read on the card, but its values can be
/// copied into the launch the way CUDA copies a kernel's parameter block.
struct MixOuts {
    float* p[kMaxQueries] = {};
};

}  // namespace

void ink_mix(const InkStates& states, const float* query, int n_query, float* const* out, int n_embd, int rows,
             void* stream) {
    if (states.n < 1 || states.n > kMaxStates || n_query < 1 || n_query > kMaxQueries)
        throw std::invalid_argument("ink_mix: 1 to 6 states and 1 to 4 queries");
    if (rows <= 0) return;
    MixOuts o;
    for (int j = 0; j < n_query; ++j) o.p[j] = out[j];

    sycl::queue& qd = q_of(stream);
    qd.parallel_for(sycl::nd_range<1>((size_t) rows * 32, 32), [=](sycl::nd_item<1> it) {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = (int) it.get_local_id(0);
        const int row = (int) (it.get_global_id(0) / 32);
        const size_t base = (size_t) row * (size_t) n_embd;

        float ss[kMaxStates] = {};
        float sq[kMaxStates][kMaxQueries] = {};
        for (int s = 0; s < states.n; ++s) {
            const float* xs = states.p[s] + base;
            for (int i = lane; i < n_embd; i += 32) {
                const float v = xs[i];
                ss[s] += v * v;
                for (int j = 0; j < n_query; ++j) sq[s][j] += v * query[(size_t) j * (size_t) n_embd + i];
            }
            ss[s] = sycl::reduce_over_group(sg, ss[s], sycl::plus<float>());
            for (int j = 0; j < n_query; ++j) {
                sq[s][j] = sycl::reduce_over_group(sg, sq[s][j], sycl::plus<float>());
            }
        }

        float coef[kMaxStates][kMaxQueries] = {};
        const float sc = 1.0f / sycl::sqrt((float) n_embd);
        for (int j = 0; j < n_query; ++j) {
            float v[kMaxStates], inv[kMaxStates];
            float mx = -INFINITY;
            for (int s = 0; s < states.n; ++s) {
                inv[s] = 1.0f / sycl::sqrt(ss[s] / (float) n_embd + 1e-6f);
                v[s] = sq[s][j] * inv[s] * sc;
                mx = sycl::fmax(mx, v[s]);
            }
            float total = 0.0f;
            for (int s = 0; s < states.n; ++s) {
                v[s] = sycl::exp(v[s] - mx);
                total += v[s];
            }
            for (int s = 0; s < states.n; ++s) coef[s][j] = v[s] / total * inv[s];
        }

        for (int j = 0; j < n_query; ++j) {
            float* oj = o.p[j] + base;
            for (int i = lane; i < n_embd; i += 32) {
                float acc = 0.0f;
                for (int s = 0; s < states.n; ++s) acc += coef[s][j] * states.p[s][base + i];
                oj[i] = acc;
            }
        }
    });
}

void ink_mix_many(const InkStates& states, const float* const* query, int n_query, float* const* out, int jobs,
                  int n_embd, void* stream, int rows) {
    if (states.n < 1 || states.n > kMaxStates || n_query < 1 || n_query > kMaxQueries || jobs < 1 || jobs > 12)
        throw std::invalid_argument("ink_mix_many: 1 to 6 states, 1 to 4 queries, 1 to 12 jobs");
    // one launch a job: each job's numbers do not depend on the ones beside it
    float* outs[kMaxQueries];
    for (int k = 0; k < jobs; ++k) {
        for (int j = 0; j < n_query; ++j) outs[j] = out[k * n_query + j];
        ink_mix(states, query[k], n_query, outs, n_embd, rows, stream);
    }
}

void ink_mix_norm(const InkStates& states, const float* query, int n_query, float* const* out, int n_embd, int rows,
                  const float* norm_w, float* norm_out, float eps, void* stream, void* q8, bool ffn) {
    if (q8 || ffn) throw std::invalid_argument("SYCL ink_mix_norm: the quantized norm (native_quantize_q8_1)");
    ink_mix(states, query, n_query, out, n_embd, rows, stream);
    if (!norm_out) return;
    if (!out[0]) throw std::invalid_argument("ink_mix_norm: a norm output needs out[0]");
    rms_norm(out[0], norm_w, norm_out, n_embd, rows, eps, stream);
}

}  // namespace strata::poly
