// sycl/src/poly/kernels.dp.cpp - the strata::poly kernels the SYCL build has, so far.
//
// The contract is engine/include/strata/poly/kernels.hpp; the arithmetic follows engine/src/poly/kernels.cu, which is
// what the CUDA and HIP builds run and what the host's own tests compare against.  These are first versions: correct,
// not tuned.  A call this file does not define is in unported.dp.cpp and says so.
//
// gemv_*: kernels.cu's gemv_kernel gives an output o of token t the row
//   y[t * n_out + o] = sum_i w[o * n_in + i] * x[(t * (n_out / rows_per_x) + o / rows_per_x) * n_in + i]
// so the input row a token reads depends on the output group, and rows_per_x == n_out is the plain product.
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

inline float bf16_to_float(uint16_t h) {
    const uint32_t bits = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

template <typename W, bool BF16> void gemv_impl(const W* w, const float* x, float* y, int n_in, int n_out,
                                             int rows_per_x, int rows, void* stream) {
    if (n_in <= 0 || n_out <= 0 || rows <= 0) return;
    // kernels.cu divides with floor: n_out / rows_per_x input rows a token, whatever is left of n_out reads the last
    // one.  A ceil here read one row past the caller's buffer whenever rows_per_x did not divide n_out.
    const int groups = rows_per_x > 0 ? n_out / rows_per_x : n_out;
    const size_t g = (size_t) groups > 0 ? (size_t) groups : 1;
    sycl::queue& q = q_of(stream);
    auto wv_of = [](W v) { return BF16 ? bf16_to_float((uint16_t) v) : (float) v; };

    if (rows == 1) {
        // One work-group of 32 is the output row, a lane taking every 32nd value: the reads coalesce and the sum is
        // the sub-group's.  (A decode token is bandwidth-bound: 17 GB of weights a token.)
        q.parallel_for(sycl::nd_range<1>((size_t) n_out * 32, 32), [=](sycl::nd_item<1> it) {
            const sycl::sub_group sg = it.get_sub_group();
            const int lane = (int) it.get_local_id(0);
            const int o = (int) (it.get_global_id(0) / 32);
            const W* wr = w + (size_t) o * (size_t) n_in;
            const float* xr = x + (size_t) (o / rows_per_x) * (size_t) n_in;
            float acc = 0.0f;
            for (int i = lane; i < n_in; i += 32) acc += wv_of(wr[i]) * xr[i];
            acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
            if (lane == 0) y[o] = acc;
        });
        return;
    }

    // A prompt batch: the weight row is read once and multiplied against AT tokens at a time, which is what makes
    // prefill cheap - reading it once a token made a 256-token prompt read 4.4 TB.  One work-group of 32 is the
    // output row, a lane holds AT accumulators and walks the row every 32nd value, then the block's sums are the
    // sub-group's.
    constexpr int AT = 16;
    q.parallel_for(sycl::nd_range<1>((size_t) n_out * 32, 32), [=](sycl::nd_item<1> it) {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = (int) it.get_local_id(0);
        const int o = (int) (it.get_global_id(0) / 32);
        const W* wr = w + (size_t) o * (size_t) n_in;
        const size_t xo = (size_t) (o / rows_per_x) * (size_t) n_in;
        for (int t0 = 0; t0 < rows; t0 += AT) {
            const int nt = rows - t0 < AT ? rows - t0 : AT;
            float acc[AT];
            for (int a = 0; a < AT; ++a) acc[a] = 0.0f;
            for (int i = lane; i < n_in; i += 32) {
                const float wv = wv_of(wr[i]);
                for (int a = 0; a < nt; ++a) acc[a] += wv * x[(size_t) (t0 + a) * g * (size_t) n_in + xo + i];
            }
            for (int a = 0; a < nt; ++a) acc[a] = sycl::reduce_over_group(sg, acc[a], sycl::plus<float>());
            if (lane == 0) {
                for (int a = 0; a < nt; ++a) y[(size_t) (t0 + a) * (size_t) n_out + o] = acc[a];
            }
        }
    });
}

}  // namespace

// ---- blas handles (there is no cuBLAS here; gemm_f32 below runs on the handle's stream)

namespace {
struct BlasImpl {
    void* stream = nullptr;
};
}  // namespace

void* blas_create(void* stream) {
    auto* b = new BlasImpl();
    b->stream = stream;
    return b;
}

void blas_destroy(void* blas) { delete static_cast<BlasImpl*>(blas); }

// ---- gemv

void gemv_f32(const float* w, const float* x, float* y, int n_in, int n_out, int rows_per_x, int rows, void* stream) {
    gemv_impl<float, false>(w, x, y, n_in, n_out, rows_per_x, rows, stream);
    gpu::sync_check(stream, "gemv_f32");
}

void gemv_bf16(const uint16_t* w, const float* x, float* y, int n_in, int n_out, int rows_per_x, int rows,
               void* stream) {
    gemv_impl<uint16_t, true>(w, x, y, n_in, n_out, rows_per_x, rows, stream);
    gpu::sync_check(stream, "gemv_bf16");
}

void gemv_pair(int type, const void* w1, const void* w2, const float* x, float* y1, float* y2, int n_in, int n_out1,
               int n_out2, int rows, void* stream) {
    if (type == 1) {
        gemv_bf16((const uint16_t*) w1, x, y1, n_in, n_out1, n_out1, rows, stream);
        gemv_bf16((const uint16_t*) w2, x, y2, n_in, n_out2, n_out2, rows, stream);
    } else {
        gemv_f32((const float*) w1, x, y1, n_in, n_out1, n_out1, rows, stream);
        gemv_f32((const float*) w2, x, y2, n_in, n_out2, n_out2, rows, stream);
    }
}

void gemv_set(const float* const* w, const float* const* x, float* const* y, const int* n_out, int count, int n_in,
              int rows, void* stream) {
    for (int m = 0; m < count; ++m) {
        gemv_f32(w[m], x[m], y[m], n_in, n_out[m], n_out[m], rows, stream);
    }
}

// ---- gemm (a batch of gemv: the same arithmetic, and the same order of sums, as gemv_f32)
void gemm_f32(void* blas, const float* w, const float* x, float* y, int n_in, int n_out, int rows_per_x, int rows) {
    void* stream = blas ? static_cast<BlasImpl*>(blas)->stream : nullptr;
    gemv_f32(w, x, y, n_in, n_out, rows_per_x, rows, stream);
}

void bf16_to_f32(const uint16_t* w, float* out, size_t n, void* stream) {
    sycl::queue& q = q_of(stream);
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> id) { out[id] = bf16_to_float(w[id]); });
}

// ---- norms

int sum_threads(int n) {
    int t = 32;
    while (t < n && t < 256) t *= 2;
    return t;
}

namespace {

// one work-group of 32 lanes a row: the lanes sum a lane's own run, then a shuffle, as the CUDA blocks do
void rms_norm_impl(const float* x, const float* w, float* y, int n, int rows, float eps, void* stream, int y_stride) {
    if (n <= 0 || rows <= 0) return;
    sycl::queue& q = q_of(stream);
    const int stride = y_stride > 0 ? y_stride : n;
    // one work-group of 32 a row, as a 1-D range: a sub-group is the fastest-varying dimension, and a 2-D local
    // range of (32, 1) would make it one work-item wide, so the shuffle below would never complete
    q.parallel_for(sycl::nd_range<1>((size_t) rows * 32, 32), [=](sycl::nd_item<1> it) {
        const int lane = (int) it.get_local_id(0);
        const size_t row = it.get_global_id(0) / 32;
        const sycl::sub_group sg = it.get_sub_group();
        const float* xr = x + row * (size_t) n;
        float s = 0.0f;
        for (int i = lane; i < n; i += 32) s += xr[i] * xr[i];
        // reduce_over_group, not a hand-rolled butterfly: shift_group_left reads past the group for the upper lanes,
        // and every lane needs the whole sum here (the scale multiplies its own run of values)
        s = sycl::reduce_over_group(sg, s, sycl::plus<float>());
        const float scale = 1.0f / sycl::sqrt(s / (float) n + eps);
        float* yr = y + row * (size_t) stride;
        for (int i = lane; i < n; i += 32) {
            const float v = xr[i] * scale;
            yr[i] = w ? v * w[i] : v;
        }
    });
}

}  // namespace

void rms_norm(const float* x, const float* w, float* y, int n, int rows, float eps, void* stream, int y_stride) {
    rms_norm_impl(x, w, y, n, rows, eps, stream, y_stride);
    gpu::sync_check(stream, "rms_norm");
}

void rms_norm_many(const float* const* x, const float* const* w, float* const* y, int count, int n, int rows, float eps,
                   void* stream) {
    for (int c = 0; c < count; ++c) rms_norm_impl(x[c], w[c], y[c], n, rows, eps, stream, 0);
    gpu::sync_check(stream, "rms_norm_many");
}

void layer_norm(const float* x, const float* w, const float* b, float* y, int n, int rows, float eps, void* stream) {
    if (n <= 0 || rows <= 0) return;
    sycl::queue& q = q_of(stream);
    // one work-group of 32 a row, as a 1-D range: a sub-group is the fastest-varying dimension, and a 2-D local
    // range of (32, 1) would make it one work-item wide, so the shuffle below would never complete
    // The two sums are reduced over the work-group as ONE sub-group (the loops stride by 32), so a 16-lane sub-group
    // would give each half of the group the mean of half the row.  The size of the sub-group is part of the kernel,
    // not a build flag to lean on.
    q.parallel_for(sycl::nd_range<1>((size_t) rows * 32, 32),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const int lane = (int) it.get_local_id(0);
        const size_t row = it.get_global_id(0) / 32;
        const sycl::sub_group sg = it.get_sub_group();
        const float* xr = x + row * (size_t) n;
        float s = 0.0f, ss = 0.0f;
        for (int i = lane; i < n; i += 32) {
            s += xr[i];
            ss += xr[i] * xr[i];
        }
        s = sycl::reduce_over_group(sg, s, sycl::plus<float>());
        ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
        const float mean = s / (float) n;
        const float var = ss / (float) n - mean * mean;
        const float scale = 1.0f / sycl::sqrt(var + eps);
        float* yr = y + row * (size_t) n;
        for (int i = lane; i < n; i += 32) {
            float v = (xr[i] - mean) * scale;
            if (w) v *= w[i];
            if (b) v += b[i];
            yr[i] = v;
        }
    });
}

// ---- elementwise and copies

void axpy(const float* x, float a, float* acc, int n, bool add, void* stream) {
    if (n <= 0) return;
    sycl::queue& q = q_of(stream);
    q.parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) {
        acc[id] = add ? acc[id] + x[id] * a : x[id] * a;
    });
}

void copy2(const void* x0, void* y0, int n0, const void* x1, void* y1, int n1, void* stream) {
    // through the runtime, not queue.memcpy: the copy runs as a kernel in CUDA and its host side may be pageable
    // memory the caller registered, which a SYCL USM copy cannot take (and which faults the device if handed one)
    if (n0 > 0) gpu::memcpy_async(y0, x0, (size_t) n0 * 4, gpu::kCopyDefault, static_cast<gpu::Stream>(stream));
    if (n1 > 0) gpu::memcpy_async(y1, x1, (size_t) n1 * 4, gpu::kCopyDefault, static_cast<gpu::Stream>(stream));
}

void copy3(const void* x0, void* y0, int n0, const void* x1, void* y1, int n1, const void* x2, void* y2, int n2,
           void* stream) {
    if (n0 > 0) gpu::memcpy_async(y0, x0, (size_t) n0 * 4, gpu::kCopyDefault, static_cast<gpu::Stream>(stream));
    if (n1 > 0) gpu::memcpy_async(y1, x1, (size_t) n1 * 4, gpu::kCopyDefault, static_cast<gpu::Stream>(stream));
    if (n2 > 0) gpu::memcpy_async(y2, x2, (size_t) n2 * 4, gpu::kCopyDefault, static_cast<gpu::Stream>(stream));
}



void scale_rows(float* y, int64_t ld, int width, int rows, const int32_t* place, const float* factor, bool divide,
                void* stream) {
    if (width <= 0 || rows <= 0) return;
    sycl::queue& q = q_of(stream);
    q.parallel_for(sycl::range<1>((size_t) width * (size_t) rows), [=](sycl::id<1> id) {
        const size_t i = id % (size_t) width, r = id / (size_t) width;
        const float f = factor[r];
        if (f == 1.0f) return;
        const int64_t row = place ? place[r] : (int64_t) r;
        float& v = y[row * ld + (int64_t) i];
        v = divide ? v / f : v * f;
    });
}

void guard_half_sums(float* x, int64_t ld, int width, int rows, float* factor, void* stream) {
    if (width <= 0 || rows <= 0) return;
    sycl::queue& q = q_of(stream);
    q.parallel_for(sycl::range<1>((size_t) rows), [=](sycl::id<1> id) {
        const int r = (int) id;
        float* row = x + (int64_t) r * ld;
        float sum = 0.0f;
        for (int i = 0; i < width; ++i) sum += std::fabs(row[i]);
        float f = 1.0f;
        while (sum / f > 60000.0f) f *= 2.0f;
        if (f != 1.0f) {
            for (int i = 0; i < width; ++i) row[i] /= f;
        }
        factor[r] = f;
    });
}

// ---- activations and gates

void softcap(float* x, size_t n, float cap, void* stream) {
    sycl::queue& q = q_of(stream);
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> id) { x[id] = cap * sycl::tanh(x[id] / cap); });
}



// ---- mixture of experts

void moe_sum(const float* x, const float* w, float* acc, int n, int n_used, int rows, void* stream) {
    if (n <= 0 || rows <= 0) return;
    sycl::queue& q = q_of(stream);
    q.parallel_for(sycl::range<1>((size_t) n * (size_t) rows), [=](sycl::id<1> id) {
        const size_t i = id % (size_t) n, t = id / (size_t) n;
        float s = acc[t * (size_t) n + i];
        for (int k = 0; k < n_used; ++k) {
            s += w[t * (size_t) n_used + k] * x[(t * (size_t) n_used + k) * (size_t) n + i];
        }
        acc[t * (size_t) n + i] = s;
    });
}


// ---- routing: the top-n_used experts of a token and their weights
//
// kernels.cu's route_kernel: a lane holds the experts lane + k * 32, the reductions are its butterfly
// (__shfl_xor_sync over 16, 8, 4, 2, 1, in that order), and a tie between two equally likely experts goes to the
// smaller id.  Mirrored here with permute_group_by_xor so the sums come out in the same order, and the weights to
// the same bits.
void route_rows(const float* logits, int n_expert, int n_used, int rows, int gate, float in_scale, const float* bias,
                const float* escale, bool norm, float w_scale, int32_t* ids, float* w, void* stream) {
    if (rows <= 0) return;
    constexpr int kPer = 16;   // experts a lane: up to 512
    if (n_expert > kPer * 32 || n_used > 32) {
        throw std::invalid_argument("route_rows: more than 512 experts, or more than 32 a token");
    }
    sycl::queue& q = q_of(stream);
    q.parallel_for(sycl::nd_range<1>((size_t) rows * 32, 32), [=](sycl::nd_item<1> it) {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = (int) it.get_local_id(0);
        const int row = (int) (it.get_global_id(0) / 32);
        const float* lg = logits + (size_t) row * (size_t) n_expert;
        float p[kPer], pick[kPer];
        float mx = -INFINITY;
        for (int k = 0; k < kPer; ++k) {
            const int e = lane + k * 32;
            p[k] = e < n_expert ? lg[e] * in_scale : -INFINITY;
            mx = sycl::fmax(mx, p[k]);
        }
        if (gate == 0) {   // softmax
            for (int o = 16; o > 0; o >>= 1) mx = sycl::fmax(mx, sycl::permute_group_by_xor(sg, mx, o));
            float sum = 0.0f;
            for (int k = 0; k < kPer; ++k) {
                p[k] = lane + k * 32 < n_expert ? sycl::exp(p[k] - mx) : 0.0f;
                sum += p[k];
            }
            for (int o = 16; o > 0; o >>= 1) sum += sycl::permute_group_by_xor(sg, sum, o);
            const float inv = 1.0f / sum;
            for (int k = 0; k < kPer; ++k) p[k] *= inv;
        } else if (gate == 3) {   // sigmoid_logit_add: the weights are the sigmoid, the pick is on the scores + bias
            for (int k = 0; k < kPer; ++k) {
                const int e = lane + k * 32;
                pick[k] = e < n_expert ? p[k] + (bias ? bias[e] : 0.0f) : -INFINITY;
                p[k] = e < n_expert ? 1.0f / (1.0f + sycl::exp(-p[k])) : -INFINITY;
            }
        } else {
            for (int k = 0; k < kPer; ++k) {
                const float x = p[k];
                p[k] = gate == 1 ? 1.0f / (1.0f + sycl::exp(-x))
                                 : sycl::sqrt(x > 20.0f ? x : sycl::log(1.0f + sycl::exp(x)));
            }
        }
        if (gate != 3) {
            for (int k = 0; k < kPer; ++k) {
                const int e = lane + k * 32;
                pick[k] = e < n_expert ? p[k] + (bias ? bias[e] : 0.0f) : -INFINITY;
            }
        }
        float sum = 0.0f, mine = 0.0f;
        int my_id = 0;
        for (int j = 0; j < n_used; ++j) {
            float best = -INFINITY;
            int at = n_expert;
            for (int k = 0; k < kPer; ++k)
                if (pick[k] > best) {
                    best = pick[k];
                    at = lane + k * 32;
                }
            for (int o = 16; o > 0; o >>= 1) {
                const float b = sycl::permute_group_by_xor(sg, best, o);
                const int a = sycl::permute_group_by_xor(sg, at, o);
                if (b > best || (b == best && a < at)) {
                    best = b;
                    at = a;
                }
            }
            float pw = 0.0f;
            for (int k = 0; k < kPer; ++k)
                if (lane + k * 32 == at) {
                    pw = p[k];
                    pick[k] = -INFINITY;
                }
            pw = sycl::select_from_group(sg, pw, (uint32_t) (at % 32));
            sum += pw;
            if (lane == j) {
                mine = pw;
                my_id = at;
            }
        }
        if (lane < n_used) {
            float v = mine;
            if (norm) v /= sycl::fmax(sum, 6.103515625e-5f);   // ggml's floor under the gate sum
            if (escale) v *= escale[my_id];
            if (w_scale != 0.0f) v *= w_scale;
            ids[(size_t) row * n_used + lane] = my_id;
            w[(size_t) row * n_used + lane] = v;
        }
    });
}


// ---- sampling's two numbers: the likeliest token and the softmax's probability of it
//
// likeliest_kernel: the largest logit, the smallest index it has, and 1 / sum of exp(v - max) over the logits more
// than 20 below it (so a row of -infinities keeps a finite sum wherever it can).
void likeliest_rows(const float* logits, int n, int rows, Likeliest* out, void* stream) {
    if (n <= 0 || rows <= 0) return;
    sycl::queue& q = q_of(stream);
    q.parallel_for(sycl::nd_range<1>((size_t) rows * 32, 32), [=](sycl::nd_item<1> it) {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = (int) it.get_local_id(0);
        const int row = (int) (it.get_global_id(0) / 32);
        const float* x = logits + (size_t) row * (size_t) n;
        float mx = -INFINITY;
        int at = n;
        for (int i = lane; i < n; i += 32)
            if (x[i] > mx) {
                mx = x[i];
                at = i;
            }
        // the largest, and the smallest index that has it: the same tie-break as the kernel's min(at, ...)
        for (int o = 16; o > 0; o >>= 1) {
            const float m2 = sycl::permute_group_by_xor(sg, mx, o);
            const int a2 = sycl::permute_group_by_xor(sg, at, o);
            if (m2 > mx || (m2 == mx && a2 < at)) {
                mx = m2;
                at = a2;
            }
        }
        float sum = 0.0f;
        for (int i = lane; i < n; i += 32)
            if (x[i] > mx - 20.0f) sum += sycl::exp(x[i] - mx);
        sum = sycl::reduce_over_group(sg, sum, sycl::plus<float>());
        if (lane == 0) {
            out[row].token = at < n ? at : 0;
            out[row].prob = 1.0f / sum;
        }
    });
}

void likeliest(const float* logits, int n, Likeliest* out, void* stream) {
    likeliest_rows(logits, n, 1, out, stream);
}

// ---- the sampler's gates
void mul_sigmoid(float* acc, const float* g, int n, int rows, int g_stride, bool one_gate, void* stream) {
    if (n <= 0 || rows <= 0) return;
    sycl::queue& q = q_of(stream);
    q.parallel_for(sycl::range<1>((size_t) rows * (size_t) n), [=](sycl::id<1> id) {
        const size_t i = id[0] % (size_t) n, r = id[0] / (size_t) n;
        const float gv = g[r * (size_t) g_stride + (one_gate ? 0 : i)];
        acc[id[0]] *= 1.0f / (1.0f + sycl::exp(-gv));
    });
}

void mul_softplus(float* acc, const float* g, int n, int rows, int g_stride, bool one_gate, void* stream) {
    if (n <= 0 || rows <= 0) return;
    sycl::queue& q = q_of(stream);
    q.parallel_for(sycl::range<1>((size_t) rows * (size_t) n), [=](sycl::id<1> id) {
        const size_t i = id[0] % (size_t) n, r = id[0] / (size_t) n;
        const float gv = g[r * (size_t) g_stride + (one_gate ? 0 : i)];
        acc[id[0]] *= gv > 20.0f ? gv : sycl::log1p(sycl::exp(gv));
    });
}


// ---- the MoE's accumulations: acc[k] += x[k] * w[k] (up to 32 vectors), and acc[row] += b
void add_scaled(const ScaledRows& rows, int count, int n, void* stream) {
    if (count <= 0 || n <= 0) return;
    if (count > 32) throw std::invalid_argument("add_scaled: up to 32 vectors");
    sycl::queue& q = q_of(stream);
    // one work-item a value, the vectors one after the other: two of them may share a sum, and a parallel k would
    // race on it (the CUDA kernel's thread walks k in order for the same reason)
    q.parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) {
        const size_t i = id[0];
        for (int k = 0; k < count; ++k) rows.acc[k][i] += rows.x[k][i] * rows.w[k];
    });
}

void add_bias(const float* b, float* acc, int n, int rows, void* stream) {
    if (n <= 0 || rows <= 0) return;
    sycl::queue& q = q_of(stream);
    q.parallel_for(sycl::range<1>((size_t) rows * (size_t) n), [=](sycl::id<1> id) {
        acc[id[0]] += b[id[0] % (size_t) n];
    });
}

}  // namespace strata::poly
