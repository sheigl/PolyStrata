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
#include "inkling2_kernels.hpp"   // InkStates, the mix and norm declarations
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"

#include "poly/q8_1_blocks.hpp"
#include "poly/stream.hpp"
#include "strata/gpu/runtime.hpp"

#include <sycl/sycl.hpp>

#include <cmath>
#include <cstring>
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

/// The 1-to-3 inputs a fused norm takes: pointers as launch arguments, for the same reason.
struct Ptrs3 {
    const float* x[3] = {};
    const float* w[3] = {};
    float* y[3] = {};
    void* q[3] = {};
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
    if (ffn) throw std::invalid_argument("SYCL ink_mix_norm: the ffn (add) norm");
    ink_mix(states, query, n_query, out, n_embd, rows, stream);
    if (!norm_out) {
        if (q8) throw std::invalid_argument("ink_mix_norm: a quantized norm needs a norm output");
        return;
    }
    if (!out[0]) throw std::invalid_argument("ink_mix_norm: a norm output needs out[0]");
    if (q8) {
        ink_norm_many_q8_rows(&out[0], &norm_w, &norm_out, &q8, 1, n_embd, rows, eps, stream);
    } else {
        rms_norm(out[0], norm_w, norm_out, n_embd, rows, eps, stream);
    }
}


// ---- the fused norms: rms_norm of 1 to 3 inputs, each also quantized into its q8_1 blocks
//
// ink_norm_many_q8_kernel's arithmetic: y = x * (1/sqrt(mean(x^2) + eps)) * w, and q8_put() of every 32 values of y -
// a block's amax and raw sum over the block, d, the codes, then ds.  One work-group of 32 holds a (row, input); a lane
// takes i = block * 32 + lane, so the group's 32 values are one q8_1 block, as a warp is in the CUDA kernel.
void ink_norm_many_q8_rows(const float* const* x, const float* const* w, float* const* y, void* const* q8, int count,
                           int n, int rows, float eps, void* stream) {
    if (count < 1 || count > 3 || n % 32 != 0) throw std::invalid_argument("ink_norm_many_q8: 1 to 3 rows of 32k");
    if (rows <= 0) return;
    Ptrs3 p;
    for (int j = 0; j < count; ++j) {
        p.x[j] = x[j];
        p.w[j] = w ? w[j] : nullptr;
        p.y[j] = y[j];
        p.q[j] = q8[j];
    }
    const int blocks = n / 32;
    sycl::queue& qd = q_of(stream);
    qd.parallel_for(sycl::nd_range<1>((size_t) rows * (size_t) count * 32, 32), [=](sycl::nd_item<1> it) {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = (int) it.get_local_id(0);
        const int flat = (int) (it.get_global_id(0) / 32);
        const int c = flat % count, row = flat / count;
        const float* xr = p.x[c] + (size_t) row * (size_t) n;
        const float* wr = p.w[c];
        float* yr = p.y[c] + (size_t) row * (size_t) n;
        uint8_t* qr = static_cast<uint8_t*>(p.q[c]) + (size_t) row * (size_t) blocks * 36;

        float ss = 0.0f;
        for (int i = lane; i < n; i += 32) ss += xr[i] * xr[i];
        ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
        const float scale = 1.0f / sycl::sqrt(ss / (float) n + eps);

        for (int b = 0; b < blocks; ++b) {
            const int i = b * 32 + lane;
            const float v = xr[i];
            const float yy = wr ? v * scale * wr[i] : v * scale;
            yr[i] = yy;
            const float amax = sycl::reduce_over_group(sg, sycl::fabs(yy), sycl::maximum<float>());
            const float sum = sycl::reduce_over_group(sg, yy, sycl::plus<float>());
            const float d = finite_half(amax / 127.0f);
            int8_t code = 0;
            if (amax != 0.0f) {
                const float t = sycl::round(yy / d);
                code = (int8_t) (t > 127.0f ? 127.0f : t < -127.0f ? -127.0f : t);
            }
            uint8_t* blk = qr + (size_t) b * kQ8BlockBytes;
            blk[4 + lane] = (uint8_t) code;
            if (lane == 0) put_ds(blk, d, sum);
        }
    });
}

void ink_norm_many_q8(const float* const* x, const float* const* w, float* const* y, void* const* q8, int count, int n,
                      float eps, void* stream) {
    ink_norm_many_q8_rows(x, w, y, q8, count, n, 1, eps, stream);
}


// ---- ink_cat_norm: two states side by side, each over its own RMS norm
//
// ink_cat_norm_kernel: out[0 .. n) = cur / sqrt(mean(cur^2) + 1e-6), out[n .. 2n) = msg / sqrt(mean(msg^2) + 1e-6).
// The output row is 2 * n_embd wide.
void ink_cat_norm_set(const float* const* cur, const float* const* msg, float* const* out, int count, int n_embd,
                      int rows, void* stream) {
    if (count < 1 || count > 3) throw std::invalid_argument("ink_cat_norm_set: 1 to 3 pairs");
    if (rows <= 0) return;
    Ptrs3 p;
    for (int j = 0; j < count; ++j) {
        p.x[j] = cur[j];
        p.w[j] = msg[j];
        p.y[j] = out[j];
    }
    sycl::queue& qd = q_of(stream);
    qd.parallel_for(sycl::nd_range<1>((size_t) rows * (size_t) count * 32, 32), [=](sycl::nd_item<1> it) {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = (int) it.get_local_id(0);
        const int flat = (int) (it.get_global_id(0) / 32);
        const int c = flat % count, row = flat / count;
        const float* cr = p.x[c] + (size_t) row * (size_t) n_embd;
        const float* mr = p.w[c] + (size_t) row * (size_t) n_embd;
        float* o = p.y[c] + 2 * (size_t) row * (size_t) n_embd;
        float a = 0.0f, b = 0.0f;
        for (int i = lane; i < n_embd; i += 32) {
            a += cr[i] * cr[i];
            b += mr[i] * mr[i];
        }
        a = sycl::reduce_over_group(sg, a, sycl::plus<float>());
        b = sycl::reduce_over_group(sg, b, sycl::plus<float>());
        const float ia = 1.0f / sycl::sqrt(a / (float) n_embd + 1e-6f);
        const float ib = 1.0f / sycl::sqrt(b / (float) n_embd + 1e-6f);
        for (int i = lane; i < n_embd; i += 32) {
            o[i] = cr[i] * ia;
            o[n_embd + i] = mr[i] * ib;
        }
    });
}

void ink_cat_norm(const float* cur, const float* msg, float* out, int n_embd, int rows, void* stream) {
    ink_cat_norm_set(&cur, &msg, &out, 1, n_embd, rows, stream);
}

// ---- ink_gate_norm_q8: the gated pair, then add_rms_norm_q8_1's norm of it
//
// ink_gate_norm_q8_kernel: out[i] = c - tanh(forget[i]) * c + tanh(gain[i]) * msg[i] with c = cur[i]; then the norm of
// out into y (weight w) and into q8_1 blocks, exactly as ink_norm_many_q8_rows does it.
void ink_gate_norm_q8_rows(const float* cur, const float* msg, const float* gain, const float* forget, float* out,
                           const float* w, float* y, void* q8, int n, int rows, float eps, void* stream) {
    if (n % 32 != 0) throw std::invalid_argument("ink_gate_norm_q8: n must be a multiple of 32");
    if (rows <= 0) return;
    const int blocks = n / 32;
    sycl::queue& qd = q_of(stream);
    qd.parallel_for(sycl::nd_range<1>((size_t) rows * 32, 32), [=](sycl::nd_item<1> it) {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = (int) it.get_local_id(0);
        const int row = (int) (it.get_global_id(0) / 32);
        const size_t roff = (size_t) row * (size_t) n;
        const float* cr = cur + roff;
        const float* mr = msg + roff;
        const float* gr = gain + roff;
        const float* fr = forget + roff;
        float* orow = out + roff;
        float* yr = y + roff;
        uint8_t* qr = static_cast<uint8_t*>(q8) + (size_t) row * (size_t) blocks * kQ8BlockBytes;

        float ss = 0.0f;
        for (int i = lane; i < n; i += 32) {
            const float c = cr[i];
            const float v = c - sycl::tanh(fr[i]) * c + sycl::tanh(gr[i]) * mr[i];
            orow[i] = v;
            ss += v * v;
        }
        ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
        const float scale = 1.0f / sycl::sqrt(ss / (float) n + eps);

        for (int b = 0; b < blocks; ++b) {
            const int i = b * 32 + lane;
            const float yy = w ? orow[i] * scale * w[i] : orow[i] * scale;
            yr[i] = yy;
            const float amax = sycl::reduce_over_group(sg, sycl::fabs(yy), sycl::maximum<float>());
            const float sum = sycl::reduce_over_group(sg, yy, sycl::plus<float>());
            const float d = finite_half(amax / 127.0f);
            int8_t code = 0;
            if (amax != 0.0f) {
                const float t = sycl::round(yy / d);
                code = (int8_t) (t > 127.0f ? 127.0f : t < -127.0f ? -127.0f : t);
            }
            uint8_t* blk = qr + (size_t) b * kQ8BlockBytes;
            blk[4 + lane] = (uint8_t) code;
            if (lane == 0) put_ds(blk, d, sum);
        }
    });
}

void ink_gate_norm_q8(const float* cur, const float* msg, const float* gain, const float* forget, float* out,
                      const float* w, float* y, void* q8, int n, float eps, void* stream) {
    ink_gate_norm_q8_rows(cur, msg, gain, forget, out, w, y, q8, n, 1, eps, stream);
}


// ---- ink_conv: the causal short convolution with its residual
//
// conv_value()'s arithmetic, read off inkling2.cu:
//   past[k] = x[t - k], or the state's row (taps - 1 + t - k) when that is before the call
//   acc     = sum_j past[taps - 1 - j] * w[c * taps + j]           (a channel's taps weights)
//   acc    += sum_lag past[lag] * dyn[(t * heads + head) * taps + lag]   (with a dynamic term, head = c * heads / channels)
//   out[t][c] = (past[0] + acc) * norm,  norm = 1 / sqrt((dyn ? 2 : 1) * taps + 1)
// and the state is left holding the call's last taps - 1 inputs, oldest first (conv_state_at).
namespace {
constexpr int kMaxTaps = 8;   // conv_value()'s past[8]
}

void ink_conv(const float* x, float* state, const float* w, const float* dyn, float* out, int channels, int heads,
              int taps, int rows, void* stream, float* snap, size_t snap_stride, unsigned snap_bits) {
    if (taps < 1 || taps > kMaxTaps) throw std::invalid_argument("ink_conv: 1 to 8 taps");
    if (rows <= 0 || channels <= 0) return;
    if (snap || snap_bits) throw std::invalid_argument("SYCL ink_conv: window snapshots");
    const float norm = 1.0f / sycl::sqrt((float) ((dyn ? 2 : 1) * taps + 1));
    sycl::queue& qd = q_of(stream);
    qd.parallel_for(sycl::range<1>((size_t) rows * (size_t) channels), [=](sycl::id<1> id) {
        const int t = (int) (id[0] / (size_t) channels);
        const int c = (int) (id[0] % (size_t) channels);
        float past[kMaxTaps];
        for (int k = 0; k < taps; ++k) {
            const int u = t - k;
            past[k] = u >= 0 ? x[(size_t) u * channels + c] : state[(size_t) (taps - 1 + u) * channels + c];
        }
        float acc = 0.0f;
        for (int j = 0; j < taps; ++j) acc += past[taps - 1 - j] * w[(size_t) c * taps + j];
        if (dyn) {
            const int head = c * heads / channels;
            const float* d = dyn + ((size_t) t * heads + head) * (size_t) taps;
            for (int lag = 0; lag < taps; ++lag) acc += past[lag] * d[lag];
        }
        out[(size_t) t * channels + c] = (past[0] + acc) * norm;
    });
    // the state after the call, in place: a channel's write at k never hides a read at rows - keep + k
    ink_conv_state_update(x, state, channels, taps, rows, nullptr, 0, 0, stream);
}

void ink_conv_state_update(const float* x, float* state, int channels, int taps, int rows, float* snap,
                           size_t snap_stride, unsigned snap_bits, void* stream) {
    if (rows <= 0 || channels <= 0) return;
    if (snap || snap_bits) throw std::invalid_argument("SYCL ink_conv_state_update: window snapshots");
    const int keep = taps - 1;
    if (keep <= 0) return;
    sycl::queue& qd = q_of(stream);
    qd.parallel_for(sycl::range<1>((size_t) channels), [=](sycl::id<1> id) {
        const int c = (int) id[0];
        for (int k = 0; k < keep; ++k) {
            const int u = rows - keep + k;
            state[(size_t) k * channels + c] =
                u >= 0 ? x[(size_t) u * channels + c] : state[(size_t) (keep + u) * channels + c];
        }
    });
}

}  // namespace strata::poly
