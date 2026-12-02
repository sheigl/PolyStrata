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
#include "strata/kernels/native_mmvq.hpp"
#include "poly/stream.hpp"
#include "strata/gpu/runtime.hpp"

#include <sycl/sycl.hpp>

#include <cmath>
#include <cstring>   // std::memcpy for the pointer arrays a fused launch takes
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
    gpu::sync_check(stream, "ink_conv");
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


// ---- ink_gate: out = cur - tanh(forget) * cur + tanh(gain) * msg  (out may be cur)
void ink_gate_set(const float* const* cur, const float* const* msg, const float* const* gain,
                  const float* const* forget, float* const* out, int count, size_t n, void* stream) {
    if (count < 1 || count > 3) throw std::invalid_argument("ink_gate_set: 1 to 3 gates");
    if (n == 0) return;
    Ptrs3 c{}, m{}, g{}, f{}, o{};
    for (int j = 0; j < count; ++j) {
        c.x[j] = cur[j];
        m.x[j] = msg[j];
        g.x[j] = gain[j];
        f.x[j] = forget[j];
        o.y[j] = out[j];
    }
    sycl::queue& qd = q_of(stream);
    qd.parallel_for(sycl::range<1>((size_t) count * n), [=](sycl::id<1> id) {
        const int j = (int) (id[0] / n);
        const size_t i = id[0] % n;
        const float cv = c.x[j][i];
        o.y[j][i] = cv - sycl::tanh(f.x[j][i]) * cv + sycl::tanh(g.x[j][i]) * m.x[j][i];
    });
}

void ink_gate(const float* cur, const float* msg, const float* gain, const float* forget, float* out, size_t n,
              void* stream) {
    ink_gate_set(&cur, &msg, &gain, &forget, &out, 1, n, stream);
}


// ---- ink_qkv_win: the K/V convolutions, then the per-head clips and the cache store
//
// inkling2.cu's HIP path does the same in two steps: ink_conv_few for K and V, then ink_clips_kernel, which for each
// (row, head) either clips a head (clip_head) or RMS-norms it (rms_head) and then stores a cache row.  The four sets:
//   Q: clip with q_scale, qk_thr, alpha, floor        K: clip with qk_thr (no scale, alpha 0, floor 1) into `keys`
//   V: head RMS with eps, into `vals`                 R: clip with r_scale, rel_thr, alpha, floor (n_rel values)
// clip_head: y = x * scale; f = min(thr / (sqrt(sum y^2) + 1e-6), 1); with alpha, f *= 1 + alpha * log(max(1, (p+1)/floor));
// x = y * f, with p = at ? at[2 * row] : pos + row.  rms_head: f = 1/sqrt(sum x^2 / dim + eps); x *= f.
// A cache row is (at ? at[0] : pos) + row, or that modulo `ring`, and the store is halves only.
namespace {

/// one clip set: a work-group of 32 a (row, head)
void clip_set_launch(float* x, const float* scale, float thr, float alpha, float floor_, bool rms, float eps, int dim,
                     int heads, int rows, const long long* at, int64_t pos, uint16_t* cache, int ring, void* stream) {
    if (dim <= 0 || heads <= 0 || rows <= 0 || !x) return;
    sycl::queue& qd = q_of(stream);
    qd.parallel_for(sycl::nd_range<1>((size_t) rows * (size_t) heads * 32, 32), [=](sycl::nd_item<1> it) {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = (int) it.get_local_id(0);
        const int flat = (int) (it.get_global_id(0) / 32);
        const int head = flat % heads, row = flat / heads;
        float* v = x + ((size_t) row * heads + head) * (size_t) dim;
        if (rms) {
            float ss = 0.0f;
            for (int i = lane; i < dim; i += 32) ss += v[i] * v[i];
            ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
            const float f = 1.0f / sycl::sqrt(ss / (float) dim + eps);
            for (int i = lane; i < dim; i += 32) v[i] *= f;
        } else {
            const float* sc = scale ? scale + (size_t) head * (size_t) dim : nullptr;
            float ss = 0.0f;
            for (int i = lane; i < dim; i += 32) {
                const float y = sc ? v[i] * sc[i] : v[i];
                ss += y * y;
            }
            ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
            float f = sycl::fmin(thr / (sycl::sqrt(ss) + 1e-6f), 1.0f);
            if (alpha > 0.0f) {
                const int64_t p = at ? at[2 * row] : pos + row;
                f *= 1.0f + alpha * sycl::log(sycl::fmax(1.0f, (float) (p + 1) / floor_));
            }
            for (int i = lane; i < dim; i += 32) v[i] = (sc ? v[i] * sc[i] : v[i]) * f;
        }
        if (!cache) return;
        int64_t cell = (at ? at[0] : pos) + row;
        if (ring > 0) cell %= ring;
        uint16_t* to = cache + (size_t) cell * (size_t) heads * (size_t) dim + (size_t) head * (size_t) dim;
        for (int i = lane; i < dim; i += 32) to[i] = to_half(v[i]);
    });
}

}  // namespace

void ink_qkv_win(const InkQkv& a, int rows, float* ksnap, float* vsnap, size_t snap_stride, unsigned snap_bits,
                 void* stream) {
    if (a.dim > 128 || a.n_rel > 128 || a.taps < 2 || a.taps > 8 || a.n_kv < 1 || rows < 1 || rows > 8)
        throw std::invalid_argument("ink_qkv_win: heads of up to 128 values, 2 to 8 taps, 1 to 8 rows");
    if (a.kv8 || a.kvq8) throw std::invalid_argument("SYCL ink_qkv_win: the FP8 or Q8_0 caches");
    if (ksnap || vsnap || snap_bits) throw std::invalid_argument("SYCL ink_qkv_win: window snapshots");
    const int channels = a.n_kv * a.dim;
    ink_conv(a.kraw, a.kstate, a.kw, a.kdyn, a.k, channels, a.n_kv, a.taps, rows, stream);
    ink_conv(a.vraw, a.vstate, a.vw, a.vdyn, a.v, channels, a.n_kv, a.taps, rows, stream);
    gpu::sync_check(stream, "ink_conv K");
    clip_set_launch(a.q, a.q_scale, a.qk_thr, a.alpha, a.floor, false, a.eps, a.dim, a.n_head, rows, a.at, a.pos,
                    nullptr, 0, stream);
    gpu::sync_check(stream, "ink_qkv_win Q clip");
    clip_set_launch(a.k, nullptr, a.qk_thr, 0.0f, 1.0f, false, a.eps, a.dim, a.n_kv, rows, a.at, a.pos, a.keys, a.ring,
                    stream);
    gpu::sync_check(stream, "ink_qkv_win K clip");
    clip_set_launch(a.v, nullptr, 0.0f, 0.0f, 1.0f, true, a.eps, a.dim, a.n_kv, rows, a.at, a.pos, a.vals, a.ring,
                    stream);
    gpu::sync_check(stream, "ink_qkv_win V clip");
    if (a.r && a.n_rel > 0) {
        clip_set_launch(a.r, a.r_scale, a.rel_thr, a.alpha, a.floor, false, a.eps, a.n_rel, a.n_head, rows, a.at, a.pos,
                        nullptr, 0, stream);
    }
}

void ink_qkv(const InkQkv& a, void* stream) {
    ink_qkv_win(a, 1, nullptr, nullptr, 0, 0, stream);
}


// ---- ink_attend: the model's attention, which is attend_batch() with a relative-position bias
//
// attend()'s tail: the attention output v = total * inv, then v *= sigmoid(gate) where a gate is given
// (ink_mul_sigmoid_kernel's), then the row quantized into a.q8 as q8_put does it - one flat image of
// rows * n_head * dim values, so a 32-value block never crosses a head when dim is a multiple of 32.
void ink_attend(const InkAttn& a, void* stream) {
    if (a.rows <= 0) return;
    if (a.at) throw std::invalid_argument("SYCL ink_attend: positions on the card");
    if (a.kv8) throw std::invalid_argument("SYCL ink_attend: the FP8 caches");
    if (a.kvq8) throw std::invalid_argument("SYCL ink_attend: the Q8_0 caches");
    AttnBias b;
    b.r = a.r;
    b.sink = a.sink;
    b.table = a.rel_bias;
    b.n_rel = a.n_rel;
    b.extent = a.extent;
    const bool use_bias = a.r && a.sink && a.rel_bias && a.n_rel > 0 && a.extent > 0;
    // The sink's own softmax term has score 0 (Engine passes zeros_ for it): a.sink is *subtracted* from every score
    // by the bias, so the denominator must carry exp(0 - max) as well.  Without it the weights are 1/(1+exp(sink-max))
    // of the right size too large - a factor of about 500 on layer 0's first head.  attend_batch() adds that term
    // itself when a bias carries a sink and no `sinks` buffer is given: a buffer for a constant of n_head zeros costs
    // a host allocation and two synchronisations on every layer, 48 times a token, and the free is a use-after-free
    // the moment the runtime's device_synchronize() stops ignoring the streams.
    attend_batch(nullptr, a.q, a.keys, a.vals, a.pos, a.rows, a.score, a.score_n, nullptr, a.out, a.dim, a.n_head,
                 a.n_kv, a.scale, stream, a.window, a.ring, false, {}, {}, nullptr, nullptr, 0, nullptr, nullptr,
                 use_bias ? &b : nullptr);
    if (a.gate) {
        const size_t n = (size_t) a.rows * (size_t) a.n_head * (size_t) a.dim;
        sycl::queue& qd = q_of(stream);
        qd.parallel_for(sycl::range<1>(n), [=](sycl::id<1> id) {
            a.out[id[0]] *= 1.0f / (1.0f + sycl::exp(-a.gate[id[0]]));
        });
    }
    if (a.q8) {
        const int n = a.rows * a.n_head * a.dim;
        if (n % 32 == 0) strata::kernels::native_quantize_q8_1(a.out, a.q8, n, 1, stream);
    }
}


// ---- ink_conv_few: ink_conv() of one or two jobs, then the stream's acc/keep update
//
// ink_conv_few_kernel: each job's rows through conv_value (ink_conv does that, states included), then per channel and
// token what the stream does with the result - mode 0 adds y * a to acc, mode 1 saves acc into keep and then sets it,
// any other mode sets it.  The rows of a channel are taken in order, as the kernel's thread does.
void ink_conv_few(const InkConv& a, const InkConv& b, int channels, int heads, int taps, int rows, void* stream,
                  size_t snap_stride, unsigned snap_bits) {
    if (snap_bits || a.snap || b.snap) throw std::invalid_argument("SYCL ink_conv_few: window snapshots");
    if (rows <= 0 || channels <= 0) return;
    const auto job = [&](const InkConv& j) {
        ink_conv(j.x, j.state, j.w, j.dyn, j.out, channels, heads, taps, rows, stream);
        if (!j.acc) return;
        sycl::queue& qd = q_of(stream);
        qd.parallel_for(sycl::range<1>((size_t) channels), [=](sycl::id<1> id) {
            const int c = (int) id[0];
            for (int t = 0; t < rows; ++t) {
                const size_t i = (size_t) t * channels + c;
                const float y = j.out[i];
                if (j.mode == 0) {
                    j.acc[i] = j.acc[i] + y * j.a;
                } else {
                    if (j.mode == 1 && j.keep) j.keep[i] = j.acc[i];
                    j.acc[i] = y;
                }
            }
        });
    };
    job(a);
    if (b.x) job(b);
}


// ---- ink_conv_add: one token's convolution, then the stream's acc/keep update
//
// conv_add_at(): conv_value() for the call's single row with no dynamic term and one head (ink_conv does it), the
// state after the token, then mode 0 adds y * a to acc, mode 1 saves acc into keep and sets it, any other sets it.
void ink_conv_add(const float* x, float* state, const float* w, float* out, float* acc, float* keep, float a, int mode,
                  int channels, int taps, void* stream) {
    if (channels <= 0) return;
    ink_conv(x, state, w, nullptr, out, channels, 1, taps, 1, stream);
    if (!acc) return;
    sycl::queue& qd = q_of(stream);
    qd.parallel_for(sycl::range<1>((size_t) channels), [=](sycl::id<1> id) {
        const size_t c = id[0];
        const float y = out[c];
        if (mode == 0) {
            acc[c] = acc[c] + y * a;
        } else {
            if (mode == 1 && keep) keep[c] = acc[c];
            acc[c] = y;
        }
    });
}


// ---- the small elementwise kernels the layer uses between products
//
// ink_softcap: a row's first n_keep logits become cap * tanh(x / cap), the rest -infinity, so the sampler cannot pick
// them.  ink_loopcd_extrap: dst += omega * (dst - ref).  ink_mul_sigmoid: x *= sigmoid(gate).  ink_store_ring: a
// token's row of n values into the fp16 cache at (pos + t) % ring.
void ink_softcap(float* logits, int n_keep, int n_all, int rows, float cap, void* stream) {
    if (rows <= 0 || n_all <= 0) return;
    sycl::queue& qd = q_of(stream);
    qd.parallel_for(sycl::range<1>((size_t) rows * (size_t) n_all), [=](sycl::id<1> id) {
        const int i = (int) (id[0] % (size_t) n_all);
        if (i < n_keep) logits[id[0]] = cap * sycl::tanh(logits[id[0]] / cap);
        else logits[id[0]] = -INFINITY;
    });
}

void ink_loopcd_extrap(float* dst, const float* ref, float omega, size_t n, void* stream) {
    if (n == 0 || omega == 0.0f) return;
    sycl::queue& qd = q_of(stream);
    qd.parallel_for(sycl::range<1>(n), [=](sycl::id<1> id) {
        dst[id[0]] += omega * (dst[id[0]] - ref[id[0]]);
    });
}

void ink_mul_sigmoid(float* x, const float* gate, size_t n, void* stream) {
    if (n == 0) return;
    sycl::queue& qd = q_of(stream);
    qd.parallel_for(sycl::range<1>(n), [=](sycl::id<1> id) {
        x[id[0]] *= 1.0f / (1.0f + sycl::exp(-gate[id[0]]));
    });
}

void ink_store_ring(const float* x, uint16_t* cache, int n, int64_t pos, int rows, int ring, void* stream) {
    if (rows <= 0 || n <= 0 || ring <= 0) return;
    sycl::queue& qd = q_of(stream);
    qd.parallel_for(sycl::range<1>((size_t) rows * (size_t) n), [=](sycl::id<1> id) {
        const int t = (int) (id[0] / (size_t) n);
        const int i = (int) (id[0] % (size_t) n);
        const int64_t cell = (pos + t) % ring;
        cache[(size_t) cell * (size_t) n + i] = to_half(x[id[0]]);
    });
}


// ---- situ_rows: Inkling 2's activation on the experts' gate/up pairs
//
// situ_rows_kernel: a row holds n gate values then n up values; each is scaled by its expert's factor (situ_scales),
// u = lb * tanh(u / lb) when lb > 0, and h = beta * tanh(g / beta) * sigmoid(g) * u.  With q8 the rows are also
// written back to back as one vector, a multiple of 32 wide so a block never crosses a row.
void situ_rows(const float* gate_up, float* out, int n, int rows, float beta, float lb, void* stream, void* q8,
               const ExpertScales* scales) {
    if (rows <= 0 || n <= 0) return;
    if (q8 && n % 32 != 0) throw std::invalid_argument("situ_rows: quantized rows of a multiple of 32");
    const ExpertScales sc = scales ? *scales : ExpertScales{};
    sycl::queue& qd = q_of(stream);
    qd.parallel_for(sycl::range<1>((size_t) rows * (size_t) n), [=](sycl::id<1> id) {
        const size_t row = id[0] / (size_t) n, i = id[0] % (size_t) n;
        float sg = 1.0f, su = 1.0f;
        if (sc.gate || sc.up) {
            const int e = sc.ids ? sc.ids[row] : sc.e[row];
            sg = sc.gate ? sc.gate[e] : 1.0f;
            su = sc.up ? sc.up[e] : 1.0f;
        }
        const float* r = gate_up + row * 2 * (size_t) n;
        const float g = r[i] * sg;
        float u = r[(size_t) n + i] * su;
        if (lb > 0.0f) u = lb * sycl::tanh(u / lb);
        out[row * (size_t) n + i] = beta * sycl::tanh(g / beta) / (1.0f + sycl::exp(-g)) * u;
    });
    if (q8) strata::kernels::native_quantize_q8_1(out, q8, n * rows, 1, stream);
}


// ---- ink_clips: the four clip / head-RMS jobs of a prompt batch, and their single-set forms
//
// InkClips is four of ink_clip() (rms false) or ink_head_rms() (rms true) on `rows` tokens, each job with its own
// scale, threshold, alpha, floor, head count and optional cache - exactly what ink_qkv_win() runs for a window, so
// each job is the same kernel call.
void ink_clips(const InkClips& c, void* stream) {
    if (c.kv8) throw std::invalid_argument("SYCL ink_clips: the FP8 caches");
    if (c.rows <= 0) return;
    for (int j = 0; j < 4; ++j) {
        if (!c.x[j] || c.dim[j] <= 0 || c.heads[j] <= 0) continue;
        clip_set_launch(c.x[j], c.scale[j], c.thr[j], c.alpha[j], c.floor[j], c.rms[j], c.eps, c.dim[j], c.heads[j],
                        c.rows, c.at, c.pos, c.cache[j], c.ring, stream);
    }
}

void ink_clip(float* x, const float* scale, float thr, int dim, int heads, int rows, int64_t pos, float alpha,
              float floor, void* stream, const long long* at) {
    clip_set_launch(x, scale, thr, alpha, floor, false, 0.0f, dim, heads, rows, at, pos, nullptr, 0, stream);
}

void ink_head_rms(float* x, int dim, int heads, int rows, float eps, void* stream) {
    clip_set_launch(x, nullptr, 0.0f, 0.0f, 1.0f, true, eps, dim, heads, rows, nullptr, 0, nullptr, 0, stream);
}

}  // namespace strata::poly
