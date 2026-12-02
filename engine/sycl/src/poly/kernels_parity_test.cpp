// sycl/src/poly/kernels_parity_test.cpp - the poly kernels against the host's own arithmetic.
//
// The same shape as the other parity tests in this tree: every buffer a kernel writes is USM device memory, copied
// back the way the engine copies its own (cudaMemcpy* through strata::gpu), and each result is compared with the
// definition in kernels.hpp computed in double on the host.
//
// A float sum in the kernel's own order is not the exact one, so a product's error is measured against the terms'
// magnitudes (sum |w*x|), not against the result: a relative test explodes where a sum nearly cancels, which is not a
// kernel's fault.  A norm is measured against its result, where the scale is what the test is about.
#include "strata/gpu/runtime.hpp"
#include "inkling2_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include <memory>
#include "strata/poly/kernels.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace strata::poly;

namespace {

int fails = 0;

void check(bool ok, const std::string& what, double worst = 0) {
    std::printf("%s %-40s worst=%.3g\n", ok ? "ok  " : "FAIL", what.c_str(), worst);
    std::fflush(stdout);
    if (!ok) ++fails;
}

/// A device buffer with the copy in and out the engine does, never a std::vector handed to a card.
template <class T> class Dev {
public:
    explicit Dev(size_t n) : n_(n) {
        if (strata::gpu::malloc_device(&p_, n_ * sizeof(T)) != strata::gpu::kSuccess) std::abort();
    }
    ~Dev() { strata::gpu::free_device(p_); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;

    void in(const std::vector<T>& v) {
        staging_ = v;
        strata::gpu::memcpy_sync(p_, staging_.data(), staging_.size() * sizeof(T), strata::gpu::kHostToDevice);
    }
    void out(std::vector<T>& v) {
        strata::gpu::device_synchronize();
        strata::gpu::memcpy_sync(v.data(), p_, v.size() * sizeof(T), strata::gpu::kDeviceToHost);
    }
    T* get() { return p_; }

private:
    T* p_ = nullptr;
    size_t n_ = 0;
    std::vector<T> staging_;
};

float bf16_round(float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, 4);
    bits = (bits + 0x8000u) & 0xFFFF0000u;
    float o;
    std::memcpy(&o, &bits, 4);
    return o;
}


namespace {

/// float -> half and back, so the test's caches hold exactly what the kernel reads
uint16_t f2h(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint16_t sign = (uint16_t) ((x >> 16) & 0x8000u);
    int exp = (int) ((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) return sign;
    if (exp >= 31) return (uint16_t) (sign | 0x7C00u);
    uint32_t m = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (m & 1))) {
        if (++m == 0x400u) {
            m = 0;
            if (++exp >= 31) return (uint16_t) (sign | 0x7C00u);
        }
    }
    return (uint16_t) (sign | (uint16_t) (exp << 10) | (uint16_t) m);
}

float h2f(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t expo = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    uint32_t bits;
    if (expo == 0) bits = sign;
    else if (expo == 31) bits = sign | 0x7F800000u | (mant << 13);
    else bits = sign | ((expo + 112) << 23) | (mant << 13);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

}  // namespace

/// attend_batch() launched with the bias on THIS function's own stack, which is gone the moment it returns.  The
/// launch is asynchronous (nothing here sets STRATA_SYCL_SYNC), so the card runs after the frame is dead: a kernel
/// that captured the pointer reads what scribble_stack() left there, and a kernel that took the struct by value
/// does not care.  Both are called from main, so they share a frame.
void launch_stack_bias(const float* q, const uint16_t* kc, const uint16_t* vc, int64_t pos, int rows, float* out,
                       int dim, int n_head, int kv_heads, float scale, int window, int ring, const float* r,
                       const float* sink, const float* table, int n_rel, int extent, float* ml_out) {
    AttnBias b;
    b.r = r;
    b.sink = sink;
    b.table = table;
    b.n_rel = n_rel;
    b.extent = extent;
    attend_batch(nullptr, q, kc, vc, pos, rows, nullptr, 0, nullptr, out, dim, n_head, kv_heads, scale, nullptr,
                 window, ring, false, {}, {}, nullptr, nullptr, 0, nullptr, ml_out, &b);
}

/// Fills the stack frame this function occupies with a pattern no pointer and no float looks like.
void scribble_stack() {
    volatile char junk[4096];
    for (auto& c : junk) c = 0x5A;
}

// ---- the MMVQ checks: the host's answer in double, and the block builders the shapes need ------------------------
//
// The reference never calls the kernel and never reuses its decode: it reads the block bytes the way GGUF writes
// them and does the arithmetic in double.  A product's error is measured against sum |w*x|, as everywhere in this
// file, so a row whose terms nearly cancel is not blamed for the cancellation.

namespace {

/// One weight block's bytes.  flavor 0: random.  1: d and dmin zero, so the block is all zeros whatever the codes
/// are.  2: every code at its maximum (0xFF: all nibbles 15, all Q8_0 codes at +127/-128).  3: every 6-bit scale and
/// min byte zero - a kernel that reads the scales from the wrong offset reads qs there and gets a nonzero answer.
void put_block(int type, uint8_t* blk, int flavor, std::mt19937& rng) {
    std::uniform_int_distribution<int> byte(0, 255);
    if (type == 12) {
        const uint16_t d = flavor == 1 ? f2h(0.0f) : f2h(0.02f + 0.001f * (float) (byte(rng) % 50));
        const uint16_t dm = flavor == 1 ? f2h(0.0f) : f2h(0.01f + 0.001f * (float) (byte(rng) % 50));
        std::memcpy(blk + 0, &d, 2);
        std::memcpy(blk + 2, &dm, 2);
        for (int i = 4; i < 16; ++i) blk[i] = flavor == 3 ? 0 : (uint8_t) byte(rng) & 0x3F;
        for (int i = 16; i < 144; ++i) blk[i] = flavor == 2 ? 0xFF : (uint8_t) byte(rng);
    } else {
        const uint16_t d = flavor == 1 ? f2h(0.0f) : f2h(0.02f + 0.001f * (float) (byte(rng) % 50));
        std::memcpy(blk + 0, &d, 2);
        for (int i = 2; i < 34; ++i) blk[i] = flavor == 2 ? (uint8_t) ((i & 1) ? 0x80 : 0x7F) : (uint8_t) byte(rng);
    }
}

/// The host's own answer for one (row, column): every weight element and every activation element dequantized from
/// its bytes in double, summed in double.  type 12 is Q4_K (256 values in 144 bytes), 8 is Q8_0 (32 in 34).
void mmvq_ref(int type, const uint8_t* w, const uint8_t* xq, int n_in, int row, int col, double& acc, double& mag) {
    const int bvals = type == 12 ? 256 : 32, bbytes = type == 12 ? 144 : 34;
    const size_t row_bytes = (size_t) (n_in / bvals) * (size_t) bbytes;
    const uint8_t* wr = w + (size_t) row * row_bytes;
    const uint8_t* xb = xq + (size_t) col * (size_t) (n_in / 32) * 36;
    acc = 0;
    mag = 0;
    for (int i = 0; i < n_in; ++i) {
        double wv = 0;
        if (type == 12) {
            const uint8_t* blk = wr + (size_t) (i / 256) * 144;
            const double d = h2f((uint16_t) (blk[0] | (blk[1] << 8)));
            const double dmin = h2f((uint16_t) (blk[2] | (blk[3] << 8)));
            const int t = i % 256, j = t / 64, l = t % 32;
            const int is = 2 * j + (t % 64 >= 32 ? 1 : 0);
            const uint8_t* q4 = blk + 4;
            uint8_t sc, m;
            if (is < 4) {
                sc = q4[is] & 63;
                m = q4[is + 4] & 63;
            } else {
                sc = (uint8_t) ((q4[is + 4] & 0xF) | ((q4[is - 4] >> 6) << 4));
                m = (uint8_t) ((q4[is + 4] >> 4) | ((q4[is] >> 6) << 4));
            }
            const uint8_t* qs = blk + 16 + (size_t) j * 32;
            const double code = (t % 64 < 32) ? (qs[l] & 0xF) : (qs[l] >> 4);
            wv = d * sc * code - dmin * m;
        } else {
            const uint8_t* blk = wr + (size_t) (i / 32) * 34;
            wv = (double) (int8_t) blk[2 + i % 32] * h2f((uint16_t) (blk[0] | (blk[1] << 8)));
        }
        const uint8_t* xblk = xb + (size_t) (i / 32) * 36;
        const double xv = (double) (int8_t) xblk[4 + i % 32] * h2f((uint16_t) (xblk[0] | (xblk[1] << 8)));
        acc += wv * xv;
        mag += std::fabs(wv * xv);
    }
}

/// Builds a weight matrix whose blocks cycle through the four flavors, so every row holds a d=0 block, an all-max
/// block and an all-zero-scale block next to the random ones.
std::vector<uint8_t> make_weights(int type, int n_in, int n_out, int woff) {
    const int bvals = type == 12 ? 256 : 32, bbytes = type == 12 ? 144 : 34;
    const size_t row_bytes = (size_t) (n_in / bvals) * (size_t) bbytes;
    std::vector<uint8_t> w((size_t) woff + (size_t) n_out * row_bytes, 0xA5);
    std::mt19937 wrng(1234 + 7 * n_out + n_in);
    for (int r = 0; r < n_out; ++r)
        for (int b = 0; b < n_in / bvals; ++b)
            put_block(type, w.data() + woff + ((size_t) r * (size_t) (n_in / bvals) + b) * bbytes, (r + b) % 4,
                      wrng);
    return w;
}

/// ncols columns of activations, quantized into q8_1 by native_quantize_q8_1 - the kernel this file checks by hand
/// above, so the activations here are the ones the engine really feeds the matvec.
std::vector<uint8_t> quantize_cols(int n_in, int ncols) {
    std::mt19937 xrng(555 + ncols);
    std::normal_distribution<float> nd(0.0f, 2.5f);
    std::vector<float> x((size_t) ncols * n_in);
    for (auto& v : x) v = nd(xrng);
    const size_t bytes = (size_t) ncols * (size_t) (n_in / 32) * 36;
    std::vector<uint8_t> xq(bytes, 0);
    Dev<float> dx(x.size());
    Dev<uint8_t> dq(bytes);
    dx.in(x);
    dq.in(xq);
    strata::kernels::native_quantize_q8_1(dx.get(), dq.get(), n_in, ncols, nullptr);
    dq.out(xq);
    return xq;
}

/// One native_mmvq case against mmvq_ref.  woff offsets the weight base: a Q4_K matrix at an offset that is not a
/// multiple of 16 has to fall back to the scalar kernel and still be right.
void mmvq_case(int type, int n_in, int n_out, int ncols, int woff, double tol, const char* what) {
    const int bvals = type == 12 ? 256 : 32, bbytes = type == 12 ? 144 : 34;
    const size_t row_bytes = (size_t) (n_in / bvals) * (size_t) bbytes;
    const std::vector<uint8_t> w = make_weights(type, n_in, n_out, woff);
    const std::vector<uint8_t> xq = quantize_cols(n_in, ncols);
    std::vector<float> y((size_t) ncols * n_out, -12345.0f);
    Dev<uint8_t> dw(w.size()), dxq(xq.size());
    Dev<float> dy(y.size());
    dw.in(w);
    dxq.in(xq);
    dy.in(y);
    strata::kernels::native_mmvq(type, dw.get() + woff, dxq.get(), dy.get(), n_in, n_out, ncols, nullptr);
    dy.out(y);
    double worst = 0;
    for (int c = 0; c < ncols; ++c)
        for (int r = 0; r < n_out; ++r) {
            double acc = 0, mag = 0;
            mmvq_ref(type, w.data() + woff, xq.data(), n_in, r, c, acc, mag);
            worst = std::max(worst, std::fabs(acc - y[(size_t) c * n_out + r]) / (mag + 1e-6));
        }
    check(worst < tol, what, worst);
}

}  // namespace

}  // namespace

int main() {
    int nd = 0;
    if (strata::gpu::device_count(&nd) != strata::gpu::kSuccess || nd < 1) {
        std::printf("no SYCL device\n");
        return 77;   // skip: no card on this machine
    }
    {
        strata::gpu::DeviceProp p;
        if (strata::gpu::get_device_properties(&p, 0) == strata::gpu::kSuccess)
            std::printf("device 0: %s\n", p.name);
    }

    std::mt19937 rng(7);
    std::normal_distribution<float> ndist(0.0f, 1.0f);

    // ---- gemv: an output group picks the input row (kernels.cu's geometry), rows_per_x = 4, rows = 3
    {
        const int n_in = 256, n_out = 128, rpx = 4, rows = 3;
        const size_t groups = (size_t) (n_out / rpx);
        std::vector<float> w((size_t) n_in * n_out), x((size_t) rows * groups * n_in), y((size_t) n_out * rows, -1);
        for (auto& v : w) v = ndist(rng) * 0.1f;
        for (auto& v : x) v = ndist(rng);
        Dev<float> dw(w.size()), dx(x.size()), dy(y.size());
        dw.in(w);
        dx.in(x);
        dy.in(y);
        gemv_f32(dw.get(), dx.get(), dy.get(), n_in, n_out, rpx, rows, nullptr);
        dy.out(y);
        double worst = 0;
        for (int t = 0; t < rows; ++t)
            for (int o = 0; o < n_out; ++o) {
                double ref = 0, mag = 0;
                for (int i = 0; i < n_in; ++i) {
                    const double wv = w[(size_t) o * n_in + i];
                    const double xv = x[((size_t) t * groups + (o / rpx)) * n_in + i];
                    ref += wv * xv;
                    mag += std::fabs(wv * xv);
                }
                worst = std::max(worst, std::fabs(ref - y[(size_t) t * n_out + o]) / (mag + 1e-6));
            }
        check(worst < 2e-6, "gemv_f32 (rows_per_x=4, rows=3)", worst);

        std::vector<uint16_t> wb(w.size());
        for (size_t i = 0; i < w.size(); ++i) {
            uint32_t bits;
            const float r = bf16_round(w[i]);
            std::memcpy(&bits, &r, 4);
            wb[i] = (uint16_t) (bits >> 16);
        }
        std::vector<float> yb(y.size(), -1);
        Dev<uint16_t> dwb(wb.size());
        Dev<float> dyb(yb.size());
        dwb.in(wb);
        dyb.in(yb);
        gemv_bf16(dwb.get(), dx.get(), dyb.get(), n_in, n_out, rpx, rows, nullptr);
        dyb.out(yb);
        worst = 0;
        for (int t = 0; t < rows; ++t)
            for (int o = 0; o < n_out; ++o) {
                double ref = 0, mag = 0;
                for (int i = 0; i < n_in; ++i) {
                    const double wv = bf16_round(w[(size_t) o * n_in + i]);
                    const double xv = x[((size_t) t * groups + (o / rpx)) * n_in + i];
                    ref += wv * xv;
                    mag += std::fabs(wv * xv);
                }
                worst = std::max(worst, std::fabs(ref - yb[(size_t) t * n_out + o]) / (mag + 1e-6));
            }
        check(worst < 2e-6, "gemv_bf16 (rows_per_x=4, rows=3)", worst);
    }

    // ---- rms_norm: y = x / sqrt(mean(x^2) + eps) * w, every lane needing the whole row's sum
    {
        const int n = 1024, rows = 5;
        std::vector<float> x((size_t) n * rows), w(n), y((size_t) n * rows, -1);
        for (auto& v : x) v = ndist(rng);
        for (auto& v : w) v = ndist(rng) * 0.5f + 1.0f;
        const float eps = 1e-6f;
        Dev<float> dx(x.size()), dw(w.size()), dy(y.size());
        dx.in(x);
        dw.in(w);
        dy.in(y);
        rms_norm(dx.get(), dw.get(), dy.get(), n, rows, eps, nullptr);
        dy.out(y);
        double worst = 0;
        for (int r = 0; r < rows; ++r) {
            double s = 0;
            for (int i = 0; i < n; ++i) s += (double) x[(size_t) r * n + i] * x[(size_t) r * n + i];
            const double scale = 1.0 / std::sqrt(s / n + eps);
            for (int i = 0; i < n; ++i) {
                const double ref = x[(size_t) r * n + i] * scale * w[i];
                worst = std::max(worst, std::fabs(ref - y[(size_t) r * n + i]) / (std::fabs(ref) + 1e-3));
            }
        }
        check(worst < 2e-4, "rms_norm (n=1024, rows=5)", worst);
    }

    // ---- layer_norm: y = (x - mean) / sqrt(var + eps) * w + b.  A row's two sums are reduced ONCE: a
    // reduce_over_group() added to a lane's own partial (s += reduce(s)) doubles the mean and squares nothing,
    // which is a norm of the wrong size and this catches on the first row.
    {
        const int n = 257, rows = 3;   // not a multiple of 32: the lanes' shares of a row differ by one
        std::vector<float> x((size_t) n * rows), w(n), b(n), y((size_t) n * rows, -1);
        for (auto& v : x) v = ndist(rng);
        for (auto& v : w) v = 0.5f + std::fabs(ndist(rng));
        for (auto& v : b) v = ndist(rng);
        const float eps = 1e-5f;
        Dev<float> dx(x.size()), dw(w.size()), db(b.size()), dy(y.size());
        dx.in(x);
        dw.in(w);
        db.in(b);
        dy.in(y);
        layer_norm(dx.get(), dw.get(), db.get(), dy.get(), n, rows, eps, nullptr);
        dy.out(y);
        double worst = 0;
        for (int r = 0; r < rows; ++r) {
            double s = 0, ss = 0;
            for (int i = 0; i < n; ++i) {
                const double v = x[(size_t) r * n + i];
                s += v;
                ss += v * v;
            }
            const double mean = s / n, var = ss / n - mean * mean;
            const double scale = 1.0 / std::sqrt(var + eps);
            for (int i = 0; i < n; ++i) {
                const double ref = ((double) x[(size_t) r * n + i] - mean) * scale * w[i] + b[i];
                worst = std::max(worst, std::fabs(ref - y[(size_t) r * n + i]) / (std::fabs(ref) + 1e-3));
            }
        }
        check(worst < 2e-4, "layer_norm (n=257, rows=3)", worst);
    }

    // ---- moe_sum: acc += sum_k w * x
    {
        const int n = 64, used = 8, rows = 4;
        std::vector<float> x((size_t) rows * used * n), w((size_t) rows * used), a((size_t) rows * n);
        for (auto& v : x) v = ndist(rng);
        for (auto& v : w) v = std::fabs(ndist(rng)) * 0.2f;
        for (auto& v : a) v = ndist(rng);
        const std::vector<float> before = a;
        Dev<float> dx(x.size()), dw(w.size()), da(a.size());
        dx.in(x);
        dw.in(w);
        da.in(a);
        moe_sum(dx.get(), dw.get(), da.get(), n, used, rows, nullptr);
        da.out(a);
        double worst = 0;
        for (int t = 0; t < rows; ++t)
            for (int i = 0; i < n; ++i) {
                double s = before[(size_t) t * n + i], mag = std::fabs(s);
                for (int k = 0; k < used; ++k) {
                    const double term = (double) w[(size_t) t * used + k] * x[((size_t) t * used + k) * n + i];
                    s += term;
                    mag += std::fabs(term);
                }
                worst = std::max(worst, std::fabs(s - a[(size_t) t * n + i]) / (mag + 1e-6));
            }
        check(worst < 2e-6, "moe_sum (n=64, used=8, rows=4)", worst);
    }

    // ---- axpy, both ways
    {
        const int n = 1000;
        std::vector<float> x(n), a0(n);
        for (auto& v : x) v = ndist(rng);
        for (auto& v : a0) v = ndist(rng);
        std::vector<float> a_set = a0, a_add = a0;
        Dev<float> dx(x.size()), dset(n), dadd(n);
        dx.in(x);
        dset.in(a_set);
        dadd.in(a_add);
        axpy(dx.get(), 2.5f, dset.get(), n, false, nullptr);
        axpy(dx.get(), 2.5f, dadd.get(), n, true, nullptr);
        dset.out(a_set);
        dadd.out(a_add);
        double worst = 0;
        for (int i = 0; i < n; ++i) {
            worst = std::max(worst, (double) std::fabs(a_set[i] - 2.5f * x[i]));
            worst = std::max(worst, (double) std::fabs(a_add[i] - (a0[i] + 2.5f * x[i])));
        }
        check(worst < 1e-4, "axpy (set and add)", worst);
    }


    // ---- route_rows: the top n_used experts, softmax weights, and the same tie-break as kernels.cu (smaller id)
    {
        const int n_expert = 128, n_used = 8, rows = 4;
        const float in_scale = 0.7f, w_scale = 0.5f;
        std::vector<float> logits((size_t) rows * n_expert), bias(n_expert), escale(n_expert);
        for (auto& v : logits) v = ndist(rng);
        for (auto& v : bias) v = ndist(rng) * 0.1f;
        for (auto& v : escale) v = 1.0f + std::fabs(ndist(rng)) * 0.05f;
        std::vector<int32_t> ids((size_t) rows * n_used, -1);
        std::vector<float> w((size_t) rows * n_used, -1);

        Dev<float> dl(logits.size()), db(bias.size()), de(escale.size());
        Dev<int32_t> did(ids.size());
        Dev<float> dw(w.size());
        dl.in(logits);
        db.in(bias);
        de.in(escale);
        did.in(ids);
        dw.in(w);
        route_rows(dl.get(), n_expert, n_used, rows, 0, in_scale, db.get(), de.get(), true, w_scale, did.get(),
                   dw.get(), nullptr);
        did.out(ids);
        dw.out(w);

        // the host's version of the same rule: softmax, then pick on the weights + bias, ties to the smaller id
        double worst_w = 0;
        bool ids_ok = true;
        for (int r = 0; r < rows; ++r) {
            const float* lg = logits.data() + (size_t) r * n_expert;
            std::vector<float> p(n_expert), pick(n_expert);
            float mx = -INFINITY;
            for (int e = 0; e < n_expert; ++e) mx = std::max(mx, lg[e] * in_scale);
            double sum_all = 0;
            for (int e = 0; e < n_expert; ++e) {
                p[e] = std::exp(lg[e] * in_scale - mx);
                sum_all += p[e];
            }
            for (int e = 0; e < n_expert; ++e) {
                p[e] = (float) (p[e] / sum_all);
                pick[e] = p[e] + bias[e];
            }
            // all the picks first, then one sum over them: the kernel accumulates `sum` across the loop and divides
            // every weight by the whole of it
            std::vector<int> sel;
            double sel_sum = 0;
            for (int j = 0; j < n_used; ++j) {
                float best = -INFINITY;
                int at = n_expert;
                for (int e = 0; e < n_expert; ++e)
                    if (pick[e] > best) {
                        best = pick[e];
                        at = e;
                    }
                pick[at] = -INFINITY;
                sel.push_back(at);
                sel_sum += p[at];
                if (ids[(size_t) r * n_used + j] != at) ids_ok = false;
            }
            for (int j = 0; j < n_used; ++j) {
                const int at = sel[(size_t) j];
                const double ref = (double) p[at] / std::max(sel_sum, 6.103515625e-5) * escale[at] * w_scale;
                worst_w = std::max(worst_w, std::fabs(ref - w[(size_t) r * n_used + j]) / (std::fabs(ref) + 1e-6));
            }
        }
        check(ids_ok, "route_rows ids (gate 0, softmax)");
        // the running sum makes each weight's reference move with j; the first j is exact, the last divides the most
        check(worst_w < 2e-5, "route_rows weights (gate 0, softmax)", worst_w);
    }


    // ---- attend_batch: causal, then a window with a ring, then q8 caches, then a sink and ml_out
    {
        const float scale = 0.35f;
        auto ref_attend = [&](const std::vector<float>& qv, const std::vector<uint16_t>& kc,
                              const std::vector<uint16_t>& vc, const std::vector<int8_t>* kcodes,
                              const std::vector<float>* kscales, const std::vector<int8_t>* vcodes,
                              const std::vector<float>* vscales, int64_t pos, int rows, int dim, int n_head,
                              int kv_heads, int window, int ring, const std::vector<float>* sinks,
                              std::vector<float>& outv, std::vector<float>* ml) {
            const int per = n_head / kv_heads, width = kv_heads * dim;
            for (int r = 0; r < rows; ++r) {
                const int64_t p = pos + r;
                const int64_t lo = window > 0 && p >= window ? p - window + 1 : 0;
                for (int h = 0; h < n_head; ++h) {
                    const int kvh = h / per;
                    double mx = sinks ? (*sinks)[(size_t) h] : -1e300;
                    std::vector<double> s_(64 * 1024);
                    for (int64_t j = lo; j <= p; ++j) {
                        const int64_t row = ring > 0 ? j % ring : j;
                        double dot = 0;
                        for (int i = 0; i < dim; ++i) {
                            const size_t at = (size_t) kvh * dim + i;
                            const float kv = kcodes ? (float) (*kcodes)[(size_t) row * width + at] *
                                                          (*kscales)[((size_t) row * width + at) / 32]
                                                    : h2f(kc[(size_t) row * width + at]);
                            dot += (double) qv[((size_t) r * n_head + h) * dim + i] * kv;
                        }
                        mx = std::max(mx, dot * scale);
                    }
                    double sum = sinks ? std::exp((*sinks)[(size_t) h] - mx) : 0.0;
                    double acc[64] = {0};
                    for (int64_t j = lo; j <= p; ++j) {
                        const int64_t row = ring > 0 ? j % ring : j;
                        double dot = 0;
                        for (int i = 0; i < dim; ++i) {
                            const size_t at = (size_t) kvh * dim + i;
                            const float kv = kcodes ? (float) (*kcodes)[(size_t) row * width + at] *
                                                          (*kscales)[((size_t) row * width + at) / 32]
                                                    : h2f(kc[(size_t) row * width + at]);
                            dot += (double) qv[((size_t) r * n_head + h) * dim + i] * kv;
                        }
                        const double w = std::exp(dot * scale - mx);
                        sum += w;
                        for (int i = 0; i < dim; ++i) {
                            const size_t at = (size_t) kvh * dim + i;
                            const float vv = vcodes ? (float) (*vcodes)[(size_t) row * width + at] *
                                                          (*vscales)[((size_t) row * width + at) / 32]
                                                    : h2f(vc[(size_t) row * width + at]);
                            acc[i] += w * (double) vv;
                        }
                    }
                    for (int i = 0; i < dim; ++i) outv[((size_t) r * n_head + h) * dim + i] = (float) (acc[i] / sum);
                    if (ml) {
                        (*ml)[((size_t) r * n_head + h) * 2 + 0] = (float) mx;
                        (*ml)[((size_t) r * n_head + h) * 2 + 1] = (float) sum;
                    }
                }
            }
        };

        // A: fp16 cache, causal from position 0
        {
            const int dim = 32, n_head = 4, kv_heads = 2, rows = 3, maxrow = 8;
            const int width = kv_heads * dim;
            std::vector<float> qv((size_t) rows * n_head * dim);
            for (auto& v : qv) v = ndist(rng);
            std::vector<uint16_t> kc((size_t) maxrow * width), vc((size_t) maxrow * width);
            for (auto& v : kc) v = f2h(ndist(rng));
            for (auto& v : vc) v = f2h(ndist(rng));
            std::vector<float> outv((size_t) rows * n_head * dim, -1), ref(outv.size());
            Dev<float> dq(qv.size()), dout(outv.size());
            Dev<uint16_t> dk(kc.size()), dv(vc.size());
            dq.in(qv);
            dk.in(kc);
            dv.in(vc);
            dout.in(outv);
            attend_batch(nullptr, dq.get(), dk.get(), dv.get(), 0, rows, nullptr, 0, nullptr, dout.get(), dim, n_head,
                         kv_heads, scale, nullptr, 0, 0, false, {}, {}, nullptr, nullptr, 0, nullptr, nullptr, nullptr);
            dout.out(outv);
            ref_attend(qv, kc, vc, nullptr, nullptr, nullptr, nullptr, 0, rows, dim, n_head, kv_heads, 0, 0, nullptr, ref, nullptr);
            double worst = 0;
            for (size_t i = 0; i < outv.size(); ++i)
                worst = std::max(worst, std::fabs(ref[i] - outv[i]) / (std::fabs(ref[i]) + 1e-3));
            check(worst < 5e-3, "attend_batch fp16 causal (rows=3)", worst);
        }

        // B: a window and a ring, from position 5
        {
            const int dim = 32, n_head = 4, kv_heads = 2, rows = 2, maxrow = 8;
            const int width = kv_heads * dim;
            std::vector<float> qv((size_t) rows * n_head * dim);
            for (auto& v : qv) v = ndist(rng);
            std::vector<uint16_t> kc((size_t) maxrow * width), vc((size_t) maxrow * width);
            for (auto& v : kc) v = f2h(ndist(rng));
            for (auto& v : vc) v = f2h(ndist(rng));
            std::vector<float> outv((size_t) rows * n_head * dim, -1), ref(outv.size());
            Dev<float> dq(qv.size()), dout(outv.size());
            Dev<uint16_t> dk(kc.size()), dv(vc.size());
            dq.in(qv);
            dk.in(kc);
            dv.in(vc);
            dout.in(outv);
            attend_batch(nullptr, dq.get(), dk.get(), dv.get(), 5, rows, nullptr, 0, nullptr, dout.get(), dim, n_head,
                         kv_heads, scale, nullptr, 3, 8, false, {}, {}, nullptr, nullptr, 0, nullptr, nullptr, nullptr);
            dout.out(outv);
            ref_attend(qv, kc, vc, nullptr, nullptr, nullptr, nullptr, 5, rows, dim, n_head, kv_heads, 3, 8, nullptr, ref, nullptr);
            double worst = 0;
            for (size_t i = 0; i < outv.size(); ++i)
                worst = std::max(worst, std::fabs(ref[i] - outv[i]) / (std::fabs(ref[i]) + 1e-3));
            check(worst < 5e-3, "attend_batch window=3 ring=8 (pos=5)", worst);
        }

        // C: a sink joins the denominator, and ml_out carries (max, sum)
        {
            const int dim = 32, n_head = 4, kv_heads = 2, rows = 2, maxrow = 4;
            const int width = kv_heads * dim;
            std::vector<float> qv((size_t) rows * n_head * dim), sinks(n_head);
            for (auto& v : qv) v = ndist(rng);
            for (auto& v : sinks) v = ndist(rng);
            std::vector<uint16_t> kc((size_t) maxrow * width), vc((size_t) maxrow * width);
            for (auto& v : kc) v = f2h(ndist(rng));
            for (auto& v : vc) v = f2h(ndist(rng));
            std::vector<float> outv((size_t) rows * n_head * dim, -1), mlo((size_t) rows * n_head * 2, -1);
            std::vector<float> ref(outv.size()), refml(mlo.size());
            Dev<float> dq(qv.size()), dsink(sinks.size()), dout(outv.size()), dml(mlo.size());
            Dev<uint16_t> dk(kc.size()), dv(vc.size());
            dq.in(qv);
            dsink.in(sinks);
            dk.in(kc);
            dv.in(vc);
            dout.in(outv);
            dml.in(mlo);
            attend_batch(nullptr, dq.get(), dk.get(), dv.get(), 0, rows, nullptr, 0, nullptr, dout.get(), dim, n_head,
                         kv_heads, scale, nullptr, 0, 0, false, {}, {}, nullptr, nullptr, 0, dsink.get(), dml.get(),
                         nullptr);
            dout.out(outv);
            dml.out(mlo);
            ref_attend(qv, kc, vc, nullptr, nullptr, nullptr, nullptr, 0, rows, dim, n_head, kv_heads, 0, 0, &sinks, ref, &refml);
            double worst = 0, worst_ml = 0;
            for (size_t i = 0; i < outv.size(); ++i)
                worst = std::max(worst, std::fabs(ref[i] - outv[i]) / (std::fabs(ref[i]) + 1e-3));
            for (size_t i = 0; i < mlo.size(); ++i)
                worst_ml = std::max(worst_ml, std::fabs(refml[i] - mlo[i]) / (std::fabs(refml[i]) + 1e-3));
            check(worst < 5e-3, "attend_batch sink (softmax denominator)", worst);
            check(worst_ml < 5e-3, "attend_batch ml_out (max, sum)", worst_ml);
        }

        // D: q8 caches: a code times its block's scale, as Q8_0 stores them
        {
            const int dim = 32, n_head = 2, kv_heads = 1, rows = 2, maxrow = 3;
            const int width = kv_heads * dim;
            std::vector<float> qv((size_t) rows * n_head * dim);
            for (auto& v : qv) v = ndist(rng);
            std::vector<int8_t> kcodes((size_t) maxrow * width), vcodes((size_t) maxrow * width);
            std::vector<float> kscales((size_t) maxrow * (width / 32)), vscales((size_t) maxrow * (width / 32));
            for (auto& v : kcodes) v = (int8_t) std::lround(ndist(rng) * 40.0f);
            for (auto& v : vcodes) v = (int8_t) std::lround(ndist(rng) * 40.0f);
            for (auto& v : kscales) v = 0.01f + std::fabs(ndist(rng)) * 0.01f;
            for (auto& v : vscales) v = 0.01f + std::fabs(ndist(rng)) * 0.01f;
            std::vector<uint16_t> dummy(1, 0), vdummy(1, 0);
            std::vector<float> outv((size_t) rows * n_head * dim, -1), ref(outv.size());
            Dev<float> dq(qv.size()), dks(kscales.size()), dvs(vscales.size()), dout(outv.size());
            Dev<int8_t> dkc(kcodes.size()), dvc(vcodes.size());
            Dev<uint16_t> dd(dummy.size()), dv2(vdummy.size());
            dq.in(qv);
            dkc.in(kcodes);
            dks.in(kscales);
            dvc.in(vcodes);
            dvs.in(vscales);
            dd.in(dummy);
            dv2.in(vdummy);
            dout.in(outv);
            Kvq8 kq8{dkc.get(), nullptr, (size_t) width, 0};
            Kvq8 vq8{dvc.get(), nullptr, (size_t) width, 0};
            std::vector<uint16_t> kh(kscales.size()), vh(vscales.size());
            for (size_t i = 0; i < kscales.size(); ++i) kh[i] = f2h(kscales[i]);
            for (size_t i = 0; i < vscales.size(); ++i) vh[i] = f2h(vscales[i]);
            Dev<uint16_t> dkh(kh.size()), dvh(vh.size());
            dkh.in(kh);
            dvh.in(vh);
            kq8.scales = dkh.get();
            vq8.scales = dvh.get();
            attend_batch(nullptr, dq.get(), dd.get(), dv2.get(), 0, rows, nullptr, 0, nullptr, dout.get(), dim, n_head,
                         kv_heads, scale, nullptr, 0, 0, false, kq8, vq8, nullptr, nullptr, 0, nullptr, nullptr, nullptr);
            dout.out(outv);
            std::vector<float> ksf(kscales.size()), vsf(vscales.size());
            for (size_t i = 0; i < kscales.size(); ++i) ksf[i] = h2f(kh[i]);
            for (size_t i = 0; i < vscales.size(); ++i) vsf[i] = h2f(vh[i]);
            ref_attend(qv, std::vector<uint16_t>(1, 0), std::vector<uint16_t>(1, 0), &kcodes, &ksf, &vcodes, &vsf, 0, rows, dim,
                       n_head, kv_heads, 0, 0, nullptr, ref, nullptr);
            double worst = 0;
            for (size_t i = 0; i < outv.size(); ++i)
                worst = std::max(worst, std::fabs(ref[i] - outv[i]) / (std::fabs(ref[i]) + 1e-3));
            check(worst < 5e-3, "attend_batch q8 caches", worst);
        }
    }


    // ---- ink_mix: an RMS norm of each state, the queries' scores, the softmax's weights, the states' sum
    {
        const int n_embd = 64, rows = 3, ns = 3, nq = 2;
        std::vector<float> st[ns], query((size_t) nq * n_embd);
        for (int s = 0; s < ns; ++s) {
            st[s].resize((size_t) rows * n_embd);
            for (auto& v : st[s]) v = ndist(rng);
        }
        for (auto& v : query) v = ndist(rng);

        InkStates states;
        states.n = ns;
        std::unique_ptr<Dev<float>> dst[ns];
        for (int s = 0; s < ns; ++s) {
            dst[s] = std::make_unique<Dev<float>>(st[s].size());
            dst[s]->in(st[s]);
            states.p[s] = dst[s]->get();
        }
        Dev<float> dq(query.size());
        dq.in(query);

        std::vector<float> outs[nq];
        std::unique_ptr<Dev<float>> dout[nq];
        float* outp[nq];
        for (int j = 0; j < nq; ++j) {
            outs[j].assign((size_t) rows * n_embd, -1);
            dout[j] = std::make_unique<Dev<float>>(outs[j].size());
            dout[j]->in(outs[j]);
            outp[j] = dout[j]->get();
        }
        ink_mix(states, dq.get(), nq, outp, n_embd, rows, nullptr);
        double worst = 0;
        for (int j = 0; j < nq; ++j) {
            dout[j]->out(outs[j]);
            for (int r = 0; r < rows; ++r) {
                std::vector<double> ss(ns, 0.0), sq(ns, 0.0), inv(ns), v(ns);
                for (int s = 0; s < ns; ++s) {
                    for (int i = 0; i < n_embd; ++i) {
                        const double x = st[s][(size_t) r * n_embd + i];
                        ss[s] += x * x;
                        sq[s] += x * query[(size_t) j * n_embd + i];
                    }
                    inv[s] = 1.0 / std::sqrt(ss[s] / n_embd + 1e-6);
                    v[s] = sq[s] * inv[s] / std::sqrt((double) n_embd);
                }
                const double mx = *std::max_element(v.begin(), v.end());
                double total = 0;
                for (int s = 0; s < ns; ++s) {
                    v[s] = std::exp(v[s] - mx);
                    total += v[s];
                }
                for (int i = 0; i < n_embd; ++i) {
                    double acc = 0, mag = 0;
                    for (int s = 0; s < ns; ++s) {
                        const double term = v[s] / total * inv[s] * st[s][(size_t) r * n_embd + i];
                        acc += term;
                        mag += std::fabs(term);
                    }
                    worst = std::max(worst, std::fabs(acc - outs[j][(size_t) r * n_embd + i]) / (mag + 1e-6));
                }
            }
        }
        check(worst < 1e-5, "ink_mix (3 states, 2 queries)", worst);
    }


    // ---- native_quantize_q8_1: 36-byte blocks, the same codes and the same scale as the rule says
    {
        const int blocks = 5, n_in = blocks * 32;   // the last block is all zeros (amax 0: every code 0, d 0)
        std::vector<float> x((size_t) n_in);
        for (int i = 0; i < n_in - 32; ++i) x[(size_t) i] = ndist(rng) * 3.0f;
        for (int i = n_in - 32; i < n_in; ++i) x[(size_t) i] = 0.0f;

        check(strata::kernels::native_q8_1_bytes(n_in, 1) == (size_t) blocks * 36, "native_q8_1_bytes is 36 a block");

        const size_t bytes = (size_t) blocks * 36;
        std::vector<uint8_t> got(bytes, 0xAA);
        Dev<float> dx(x.size());
        Dev<uint8_t> dy(bytes);
        dx.in(x);
        dy.in(got);
        strata::kernels::native_quantize_q8_1(dx.get(), dy.get(), n_in, 1, nullptr);
        dy.out(got);

        bool codes_ok = true, scale_ok = true;
        double worst_sum = 0;
        for (int b = 0; b < blocks; ++b) {
            const float* xs = x.data() + (size_t) b * 32;
            float amax = 0.0f, sum = 0.0f;
            for (int i = 0; i < 32; ++i) {
                amax = std::max(amax, std::fabs(xs[i]));
                sum += xs[i];
            }
            const float d = amax / 127.0f;
            const uint8_t* blk = got.data() + (size_t) b * 36;
            uint16_t dh, sh;
            std::memcpy(&dh, blk + 0, 2);
            std::memcpy(&sh, blk + 2, 2);
            if (dh != f2h(d)) scale_ok = false;
            const double ref_s = h2f(f2h(sum));
            worst_sum = std::max(worst_sum, std::fabs(ref_s - h2f(sh)) / (std::fabs(ref_s) + 1e-3));
            for (int i = 0; i < 32; ++i) {
                int want = 0;
                if (amax != 0.0f) {
                    const float v = std::round(xs[i] / d);
                    want = (int) (v > 127.0f ? 127.0f : v < -127.0f ? -127.0f : v);
                }
                if ((int) (int8_t) blk[4 + i] != want) codes_ok = false;
            }
        }
        check(codes_ok, "native_quantize_q8_1 codes");
        check(scale_ok, "native_quantize_q8_1 scale (d)");
        check(worst_sum < 2e-3, "native_quantize_q8_1 block sum (s)", worst_sum);
    }


    // ---- ink_norm_many_q8_rows: rms_norm of 2 inputs, each also quantized into q8_1 blocks
    {
        const int n = 128, rows = 2, count = 2;
        const float eps = 1e-6f;
        std::vector<float> x[count], w[count];
        for (int c = 0; c < count; ++c) {
            x[c].resize((size_t) rows * n);
            w[c].resize(n);
            for (auto& v : x[c]) v = ndist(rng);
            for (auto& v : w[c]) v = 0.5f + std::fabs(ndist(rng));
        }
        const size_t blocks = (size_t) rows * (n / 32);
        std::vector<float> y[count];
        std::vector<uint8_t> q[count];
        std::unique_ptr<Dev<float>> dx[count], dw[count], dy[count];
        std::unique_ptr<Dev<uint8_t>> dq[count];
        const float* xp[count];
        const float* wp[count];
        float* yp[count];
        void* qp[count];
        for (int c = 0; c < count; ++c) {
            y[c].assign((size_t) rows * n, -1);
            q[c].assign(blocks * 36, 0xAA);
            dx[c] = std::make_unique<Dev<float>>(x[c].size());
            dw[c] = std::make_unique<Dev<float>>(w[c].size());
            dy[c] = std::make_unique<Dev<float>>(y[c].size());
            dq[c] = std::make_unique<Dev<uint8_t>>(q[c].size());
            dx[c]->in(x[c]);
            dw[c]->in(w[c]);
            dy[c]->in(y[c]);
            dq[c]->in(q[c]);
            xp[c] = dx[c]->get();
            wp[c] = dw[c]->get();
            yp[c] = dy[c]->get();
            qp[c] = dq[c]->get();
        }
        ink_norm_many_q8_rows(xp, wp, yp, qp, count, n, rows, eps, nullptr);

        double worst_y = 0;
        bool q8_ok = true;
        for (int c = 0; c < count; ++c) {
            dy[c]->out(y[c]);
            dq[c]->out(q[c]);
            for (int r = 0; r < rows; ++r) {
                double ss = 0;
                for (int i = 0; i < n; ++i) {
                    const double v = x[c][(size_t) r * n + i];
                    ss += v * v;
                }
                const double scale = 1.0 / std::sqrt(ss / n + eps);
                for (int i = 0; i < n; ++i) {
                    const double ref = x[c][(size_t) r * n + i] * scale * w[c][i];
                    worst_y = std::max(worst_y, std::fabs(ref - y[c][(size_t) r * n + i]) / (std::fabs(ref) + 1e-3));
                }
                for (int b = 0; b < n / 32; ++b) {
                    float amax = 0.0f, sum = 0.0f;
                    for (int i = 0; i < 32; ++i) {
                        amax = std::max(amax, std::fabs(y[c][(size_t) r * n + b * 32 + i]));
                        sum += y[c][(size_t) r * n + b * 32 + i];
                    }
                    const float d = amax / 127.0f;
                    const uint8_t* blk = q[c].data() + ((size_t) r * (n / 32) + b) * 36;
                    uint16_t dh;
                    std::memcpy(&dh, blk + 0, 2);
                    if (dh != f2h(d)) q8_ok = false;
                    for (int i = 0; i < 32; ++i) {
                        int want = 0;
                        if (amax != 0.0f) {
                            const float v = std::round(y[c][(size_t) r * n + b * 32 + i] / d);
                            want = (int) (v > 127.0f ? 127.0f : v < -127.0f ? -127.0f : v);
                        }
                        if ((int) (int8_t) blk[4 + i] != want) q8_ok = false;
                    }
                }
            }
        }
        check(worst_y < 2e-6, "ink_norm_many_q8_rows norm (2 inputs, 2 rows)", worst_y);
        check(q8_ok, "ink_norm_many_q8_rows q8_1 blocks");
    }


    // ---- ink_cat_norm: two states side by side, each over its own RMS norm
    {
        const int n = 64, rows = 2;
        std::vector<float> a((size_t) rows * n), b((size_t) rows * n);
        for (auto& v : a) v = ndist(rng);
        for (auto& v : b) v = ndist(rng);
        std::vector<float> out((size_t) rows * 2 * n, -1);
        Dev<float> da(a.size()), db(b.size()), dout(out.size());
        da.in(a);
        db.in(b);
        dout.in(out);
        ink_cat_norm(da.get(), db.get(), dout.get(), n, rows, nullptr);
        dout.out(out);
        double worst = 0;
        for (int r = 0; r < rows; ++r) {
            double sa = 0, sb = 0;
            for (int i = 0; i < n; ++i) {
                sa += (double) a[(size_t) r * n + i] * a[(size_t) r * n + i];
                sb += (double) b[(size_t) r * n + i] * b[(size_t) r * n + i];
            }
            const double ia = 1.0 / std::sqrt(sa / n + 1e-6), ib = 1.0 / std::sqrt(sb / n + 1e-6);
            for (int i = 0; i < n; ++i) {
                const double ra = a[(size_t) r * n + i] * ia;
                const double rb = b[(size_t) r * n + i] * ib;
                worst = std::max(worst, std::fabs(ra - out[(size_t) r * 2 * n + i]) / (std::fabs(ra) + 1e-3));
                worst = std::max(worst, std::fabs(rb - out[(size_t) r * 2 * n + n + i]) / (std::fabs(rb) + 1e-3));
            }
        }
        check(worst < 2e-6, "ink_cat_norm (2 rows, n=64)", worst);
    }

    // ---- ink_gate_norm_q8_rows: the gated pair, its norm, and that norm's q8_1 blocks
    {
        const int n = 96, rows = 3;   // 96 = 3 blocks of 32
        const float eps = 1e-6f;
        std::vector<float> cur((size_t) rows * n), msg((size_t) rows * n), gain((size_t) rows * n),
            forget((size_t) rows * n), w(n);
        for (auto& v : cur) v = ndist(rng);
        for (auto& v : msg) v = ndist(rng);
        for (auto& v : gain) v = ndist(rng);
        for (auto& v : forget) v = ndist(rng);
        for (auto& v : w) v = 0.5f + std::fabs(ndist(rng));
        std::vector<float> out((size_t) rows * n, -1), y((size_t) rows * n, -1);
        std::vector<uint8_t> q((size_t) rows * (n / 32) * 36, 0xAA);
        Dev<float> dc(cur.size()), dm(msg.size()), dg(gain.size()), df(forget.size()), dw(w.size()),
            dout(out.size()), dy(y.size());
        Dev<uint8_t> dq(q.size());
        dc.in(cur); dm.in(msg); dg.in(gain); df.in(forget); dw.in(w);
        dout.in(out); dy.in(y); dq.in(q);
        ink_gate_norm_q8_rows(dc.get(), dm.get(), dg.get(), df.get(), dout.get(), dw.get(), dy.get(), dq.get(), n, rows,
                              eps, nullptr);
        dout.out(out); dy.out(y); dq.out(q);
        double worst_gate = 0, worst_norm = 0;
        bool q8_ok = true;
        for (int r = 0; r < rows; ++r) {
            std::vector<float> o(n);
            for (int i = 0; i < n; ++i) {
                const double c = cur[(size_t) r * n + i];
                const double tf = std::tanh((double) forget[(size_t) r * n + i]) * c;
                const double tg = std::tanh((double) gain[(size_t) r * n + i]) * msg[(size_t) r * n + i];
                const double ref = c - tf + tg;
                worst_gate = std::max(worst_gate,
                                      std::fabs(ref - out[(size_t) r * n + i]) /
                                          (std::fabs(c) + std::fabs(tf) + std::fabs(tg) + 1e-6));
            }
            double ss = 0;
            for (int i = 0; i < n; ++i) {
                const double v = out[(size_t) r * n + i];
                ss += v * v;
            }
            const double tg_scale = 1.0 / std::sqrt(ss / n + eps);
            double rowmax = 0;
            for (int i = 0; i < n; ++i) rowmax = std::max(rowmax, std::fabs(out[(size_t) r * n + i] * tg_scale * w[i]));
            for (int i = 0; i < n; ++i) {
                const double ref = out[(size_t) r * n + i] * tg_scale * w[i];
                worst_norm = std::max(worst_norm,
                                      std::fabs(ref - y[(size_t) r * n + i]) / (std::fabs(ref) + 1e-3 * rowmax));
            }
            // the blocks are quantized from the kernel's own float output: a reference recomputed in double
            // differs in the last bit and would flip a code that sits on a rounding boundary
            for (int b = 0; b < n / 32; ++b) {
                float amax = 0.0f;
                for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(y[(size_t) r * n + b * 32 + i]));
                const float d = amax / 127.0f;
                const uint8_t* blk = q.data() + ((size_t) r * (n / 32) + b) * 36;
                uint16_t dh;
                std::memcpy(&dh, blk + 0, 2);
                if (dh != f2h(d)) q8_ok = false;
                for (int i = 0; i < 32; ++i) {
                    int want = 0;
                    if (amax != 0.0f) {
                        const float v = std::round(y[(size_t) r * n + b * 32 + i] / d);
                        want = (int) (v > 127.0f ? 127.0f : v < -127.0f ? -127.0f : v);
                    }
                    if ((int) (int8_t) blk[4 + i] != want) q8_ok = false;
                }
            }
        }
        check(worst_gate < 2e-6, "ink_gate_norm_q8 gated pair", worst_gate);
        check(worst_norm < 2e-6, "ink_gate_norm_q8 norm", worst_norm);
        check(q8_ok, "ink_gate_norm_q8 q8_1 blocks");
    }


    // ---- ink_conv: the causal short convolution, its residual, and the state it leaves
    for (int with_dyn = 0; with_dyn < 2; ++with_dyn) {
        const int channels = 6, heads = 2, taps = 4, rows = 5, keep = taps - 1;
        std::vector<float> x((size_t) rows * channels), state((size_t) keep * channels), w((size_t) channels * taps);
        std::vector<float> dyn(with_dyn ? (size_t) rows * heads * taps : 0);
        for (auto& v : x) v = ndist(rng);
        for (auto& v : state) v = ndist(rng);
        for (auto& v : w) v = ndist(rng) * 0.3f;
        for (auto& v : dyn) v = ndist(rng) * 0.3f;
        std::vector<float> out((size_t) rows * channels, -1);
        std::vector<float> st_ref = state;
        Dev<float> dx(x.size()), dst(state.size()), dw(w.size()), dout(out.size());
        std::unique_ptr<Dev<float>> ddyn;
        dx.in(x);
        dst.in(state);
        dw.in(w);
        dout.in(out);
        if (with_dyn) {
            ddyn = std::make_unique<Dev<float>>(dyn.size());
            ddyn->in(dyn);
        }
        ink_conv(dx.get(), dst.get(), dw.get(), with_dyn ? ddyn->get() : nullptr, dout.get(), channels, heads, taps, rows,
                 nullptr);
        dout.out(out);
        std::vector<float> st_got(state.size());
        dst.out(st_got);

        // the concatenated sequence the convolution looks back through
        std::vector<double> seq((size_t) (keep + rows) * channels);
        for (int k = 0; k < keep; ++k)
            for (int c = 0; c < channels; ++c) seq[(size_t) k * channels + c] = st_ref[(size_t) k * channels + c];
        for (int t = 0; t < rows; ++t)
            for (int c = 0; c < channels; ++c) seq[(size_t) (keep + t) * channels + c] = x[(size_t) t * channels + c];

        const double norm = 1.0 / std::sqrt((with_dyn ? 2.0 : 1.0) * taps + 1.0);
        double worst = 0;
        for (int t = 0; t < rows; ++t)
            for (int c = 0; c < channels; ++c) {
                double past[8];
                for (int k = 0; k < taps; ++k) past[k] = seq[(size_t) (keep + t - k) * channels + c];
                double acc = 0, mag = 0;
                for (int j = 0; j < taps; ++j) {
                    const double term = past[taps - 1 - j] * w[(size_t) c * taps + j];
                    acc += term;
                    mag += std::fabs(term);
                }
                if (with_dyn) {
                    const int head = c * heads / channels;
                    for (int lag = 0; lag < taps; ++lag) {
                        const double term = past[lag] * dyn[((size_t) t * heads + head) * taps + lag];
                        acc += term;
                        mag += std::fabs(term);
                    }
                }
                const double ref = (past[0] + acc) * norm;
                worst = std::max(worst, std::fabs(ref - out[(size_t) t * channels + c]) /
                                           (std::fabs(past[0]) + mag + 1e-3));
            }
        check(worst < 2e-6, with_dyn ? "ink_conv with dyn (channels=6, taps=4)"
                                     : "ink_conv (channels=6, taps=4, rows=5)", worst);

        double worst_state = 0;
        for (int k = 0; k < keep; ++k)
            for (int c = 0; c < channels; ++c) {
                const double ref = seq[(size_t) (rows + k) * channels + c];   // the last keep rows of the sequence
                worst_state = std::max(worst_state, std::fabs(ref - st_got[(size_t) k * channels + c]) /
                                                       (std::fabs(ref) + 1e-3));
            }
        check(worst_state < 1e-6, with_dyn ? "ink_conv state with dyn" : "ink_conv state", worst_state);
    }


    // ---- ink_gate: out = cur - tanh(forget) * cur + tanh(gain) * msg, two sets at once
    {
        const int n = 100, count = 2;
        std::vector<float> c[count], m[count], g[count], f[count], o[count];
        std::unique_ptr<Dev<float>> dc[count], dm[count], dg[count], df[count], do_[count];
        const float* cp[count];
        const float* mp[count];
        const float* gp[count];
        const float* fp[count];
        float* op[count];
        for (int j = 0; j < count; ++j) {
            c[j].resize(n); m[j].resize(n); g[j].resize(n); f[j].resize(n);
            for (auto& v : c[j]) v = ndist(rng);
            for (auto& v : m[j]) v = ndist(rng);
            for (auto& v : g[j]) v = ndist(rng);
            for (auto& v : f[j]) v = ndist(rng);
            o[j].assign(n, -1);
            dc[j] = std::make_unique<Dev<float>>(n); dc[j]->in(c[j]);
            dm[j] = std::make_unique<Dev<float>>(n); dm[j]->in(m[j]);
            dg[j] = std::make_unique<Dev<float>>(n); dg[j]->in(g[j]);
            df[j] = std::make_unique<Dev<float>>(n); df[j]->in(f[j]);
            do_[j] = std::make_unique<Dev<float>>(n); do_[j]->in(o[j]);
            cp[j] = dc[j]->get(); mp[j] = dm[j]->get(); gp[j] = dg[j]->get(); fp[j] = df[j]->get(); op[j] = do_[j]->get();
        }
        ink_gate_set(cp, mp, gp, fp, op, count, n, nullptr);
        double worst = 0;
        for (int j = 0; j < count; ++j) {
            do_[j]->out(o[j]);
            for (int i = 0; i < n; ++i) {
                const double cc = c[j][i];
                const double tf = std::tanh((double) f[j][i]) * cc;
                const double tg = std::tanh((double) g[j][i]) * m[j][i];
                const double ref = cc - tf + tg;
                worst = std::max(worst, std::fabs(ref - o[j][i]) / (std::fabs(cc) + std::fabs(tf) + std::fabs(tg) + 1e-6));
            }
        }
        check(worst < 2e-6, "ink_gate_set (2 sets, n=100)", worst);
    }


        // E: a head of 128 values (Inkling's) with the relative-position bias, the sink the bias carries, and a window
        {
            const float scale2 = 0.35f;
            const int dim = 128, n_head = 2, kv_heads = 1, rows = 2, maxrow = 8, n_rel = 4, extent = 6;
            const int width = kv_heads * dim;
            std::vector<float> qv((size_t) rows * n_head * dim), rr((size_t) rows * n_head * n_rel),
                sink((size_t) rows * n_head), table((size_t) extent * n_rel);
            for (auto& v : qv) v = ndist(rng);
            for (auto& v : rr) v = ndist(rng);
            for (auto& v : sink) v = ndist(rng) * 0.5f;
            for (auto& v : table) v = ndist(rng) * 0.2f;
            std::vector<uint16_t> kc((size_t) maxrow * width), vc((size_t) maxrow * width);
            for (auto& v : kc) v = f2h(ndist(rng));
            for (auto& v : vc) v = f2h(ndist(rng));
            std::vector<float> outv((size_t) rows * n_head * dim, -1);
            Dev<float> dq(qv.size()), dr(rr.size()), dsink(sink.size()), dtab(table.size()), dout(outv.size());
            Dev<uint16_t> dk(kc.size()), dv(vc.size());
            dq.in(qv); dr.in(rr); dsink.in(sink); dtab.in(table); dk.in(kc); dv.in(vc); dout.in(outv);
            AttnBias b;
            b.r = dr.get();
            b.sink = dsink.get();
            b.table = dtab.get();
            b.n_rel = n_rel;
            b.extent = extent;
            attend_batch(nullptr, dq.get(), dk.get(), dv.get(), 3, rows, nullptr, 0, nullptr, dout.get(), dim, n_head,
                         kv_heads, scale2, nullptr, 2, 8, false, {}, {}, nullptr, nullptr, 0, nullptr, nullptr, &b);
            dout.out(outv);

            const int per = n_head / kv_heads;
            double worst = 0;
            for (int r = 0; r < rows; ++r) {
                const int64_t p = 3 + r;
                const int64_t lo = p >= 2 ? p - 2 + 1 : 0;
                for (int h = 0; h < n_head; ++h) {
                    const int kvh = h / per;
                    // attend_batch() gives a bias that carries a sink its zero-score softmax term, with no `sinks`
                    // buffer passed: the max is over the scores and that 0 together
                    double mx = 0.0;
                    std::vector<double> sc;
                    for (int64_t j = lo; j <= p; ++j) {
                        const int64_t row_ = j % 8;
                        double dot = 0;
                        for (int i = 0; i < dim; ++i)
                            dot += (double) qv[((size_t) r * n_head + h) * dim + i] *
                                   h2f(kc[(size_t) row_ * width + (size_t) kvh * dim + i]);
                        double add = 0;
                        const int64_t dist = p - j;
                        if (dist >= 0 && dist < extent)
                            for (int i = 0; i < n_rel; ++i)
                                add += (double) table[(size_t) dist * n_rel + i] *
                                       rr[((size_t) r * n_head + h) * n_rel + i];
                        const double sc_ = dot * scale2 + add - sink[(size_t) r * n_head + h];
                        sc.push_back(sc_);
                        mx = std::max(mx, sc_);
                    }
                    double sum = std::exp(0.0 - mx), acc[128] = {0};
                    size_t at = 0;
                    for (int64_t j = lo; j <= p; ++j, ++at) {
                        const int64_t row_ = j % 8;
                        const double w = std::exp(sc[at] - mx);
                        sum += w;
                        for (int i = 0; i < dim; ++i)
                            acc[i] += w * (double) h2f(vc[(size_t) row_ * width + (size_t) kvh * dim + i]);
                    }
                    for (int i = 0; i < dim; ++i) {
                        const double ref = acc[i] / sum;
                        worst = std::max(worst, std::fabs(ref - outv[((size_t) r * n_head + h) * dim + i]) /
                                                   (std::fabs(ref) + 1e-3));
                    }
                }
            }
            check(worst < 5e-3, "attend_batch 128-wide head with bias", worst);
        }

        // F: the bias on the caller's stack, whose frame is filled with junk between the launch and the card
        // finishing, and no `sinks` buffer at all.  Two things are under test: the kernel takes the AttnBias by
        // value (a captured pointer reads the scribbled frame and takes the device down), and a bias that carries
        // a sink gets its zero-score softmax term from attend_batch() itself - the term Inkling 2's ink_attend()
        // used to pay a host_alloc() and a free_host() a layer for, 48 times a token.
        {
            const float scale2 = 0.25f;
            const int dim = 128, n_head = 2, kv_heads = 1, rows = 2, maxrow = 8, n_rel = 16, extent = 8;
            const int width = kv_heads * dim;
            std::vector<float> qv((size_t) rows * n_head * dim), rr((size_t) rows * n_head * n_rel),
                sink((size_t) rows * n_head), table((size_t) extent * n_rel);
            for (auto& v : qv) v = ndist(rng);
            for (auto& v : rr) v = ndist(rng);
            for (auto& v : sink) v = ndist(rng) * 0.5f;
            for (auto& v : table) v = ndist(rng) * 0.2f;
            std::vector<uint16_t> kc((size_t) maxrow * width), vc((size_t) maxrow * width);
            for (auto& v : kc) v = f2h(ndist(rng));
            for (auto& v : vc) v = f2h(ndist(rng));
            std::vector<float> outv((size_t) rows * n_head * dim, -1), mlo((size_t) rows * n_head * 2, -1);
            Dev<float> dq(qv.size()), dr(rr.size()), dsink(sink.size()), dtab(table.size()), dout(outv.size()),
                dml(mlo.size());
            Dev<uint16_t> dk(kc.size()), dv(vc.size());
            dq.in(qv); dr.in(rr); dsink.in(sink); dtab.in(table); dk.in(kc); dv.in(vc); dout.in(outv); dml.in(mlo);

            launch_stack_bias(dq.get(), dk.get(), dv.get(), 4, rows, dout.get(), dim, n_head, kv_heads, scale2, 0, 0,
                              dr.get(), dsink.get(), dtab.get(), n_rel, extent, dml.get());
            scribble_stack();
            dout.out(outv);
            dml.out(mlo);

            const int per = n_head / kv_heads;
            double worst = 0, worst_ml = 0;
            for (int r = 0; r < rows; ++r) {
                const int64_t p = 4 + r;
                for (int h = 0; h < n_head; ++h) {
                    const int kvh = h / per;
                    std::vector<double> sc;
                    // the bias's sink has score 0, and that 0 joins the max the same way Inkling 2's zeros_ does
                    double mx = 0.0;
                    for (int64_t j = 0; j <= p; ++j) {
                        double dot = 0;
                        for (int i = 0; i < dim; ++i)
                            dot += (double) qv[((size_t) r * n_head + h) * dim + i] *
                                   h2f(kc[(size_t) j * width + (size_t) kvh * dim + i]);
                        double add = 0;
                        const int64_t dist = p - j;
                        if (dist >= 0 && dist < extent)
                            for (int i = 0; i < n_rel; ++i)
                                add += (double) table[(size_t) dist * n_rel + i] *
                                       rr[((size_t) r * n_head + h) * n_rel + i];
                        const double s_ = dot * scale2 + add - sink[(size_t) r * n_head + h];
                        sc.push_back(s_);
                        mx = std::max(mx, s_);
                    }
                    double sum = std::exp(0.0 - mx), acc[128] = {0};
                    for (size_t t = 0; t < sc.size(); ++t) {
                        const double w = std::exp(sc[t] - mx);
                        sum += w;
                        for (int i = 0; i < dim; ++i)
                            acc[i] += w * (double) h2f(vc[t * width + (size_t) kvh * dim + i]);
                    }
                    for (int i = 0; i < dim; ++i) {
                        const double ref = acc[i] / sum;
                        worst = std::max(worst, std::fabs(ref - outv[((size_t) r * n_head + h) * dim + i]) /
                                                   (std::fabs(ref) + 1e-3));
                    }
                    const size_t mi = ((size_t) r * n_head + h) * 2;
                    worst_ml = std::max(worst_ml, std::fabs(mx - mlo[mi]) / (std::fabs(mx) + 1e-3));
                    worst_ml = std::max(worst_ml, std::fabs(sum - mlo[mi + 1]) / (std::fabs(sum) + 1e-3));
                }
            }
            check(worst < 5e-3, "attend_batch stack AttnBias, implicit zero sink", worst);
            check(worst_ml < 5e-3, "attend_batch ml_out carries the sink term", worst_ml);
        }


    // ---- native_mmvq over Q4_K: dequantize the super-blocks, dot with the q8_1 activations
    {
        const int n_in = 512, n_out = 4, ncols = 2;   // 2 super-blocks of 256
        const int nsb = n_in / 256;
        std::vector<uint8_t> w((size_t) n_out * nsb * 144);
        std::mt19937 wl_rng(99);
        std::uniform_int_distribution<int> byte(0, 255);
        for (int r = 0; r < n_out; ++r)
            for (int b = 0; b < nsb; ++b) {
                uint8_t* blk = w.data() + ((size_t) r * nsb + b) * 144;
                const uint16_t d = f2h(0.02f + 0.001f * (float) (byte(wl_rng) % 50));
                const uint16_t dm = f2h(0.01f + 0.001f * (float) (byte(wl_rng) % 50));
                std::memcpy(blk + 0, &d, 2);
                std::memcpy(blk + 2, &dm, 2);
                for (int i = 4; i < 144; ++i) blk[i] = (uint8_t) byte(wl_rng);
                // keep the scale nibbles in range: scales[] are 6-bit, so clear the packing's high bits as a real
                // block keeps them (get_scale_min_k4 reads 6 bits each)
                for (int i = 4; i < 16; ++i) blk[i] &= 0x3F;
            }
        std::vector<float> x((size_t) ncols * n_in);
        for (auto& v : x) v = ndist(rng);

        std::vector<uint8_t> xq((size_t) ncols * (n_in / 32) * 36, 0);
        std::vector<float> y((size_t) ncols * n_out, -1);
        Dev<uint8_t> dw(w.size()), dxq(xq.size());
        Dev<float> dx(x.size()), dy(y.size());
        Dev<uint8_t> dqout(xq.size());
        dw.in(w);
        dx.in(x);
        dqout.in(xq);
        dy.in(y);
        strata::kernels::native_quantize_q8_1(dx.get(), dqout.get(), n_in, ncols, nullptr);
        dqout.out(xq);
        std::unique_ptr<Dev<uint8_t>> dxq2 = std::make_unique<Dev<uint8_t>>(xq.size());
        dxq2->in(xq);
        strata::kernels::native_mmvq(12, dw.get(), dxq2->get(), dy.get(), n_in, n_out, ncols, nullptr);
        dy.out(y);

        // the host's version: dequantize both sides in double and sum
        double worst = 0;
        for (int c = 0; c < ncols; ++c)
            for (int r = 0; r < n_out; ++r) {
                double acc = 0, mag = 0;
                mmvq_ref(12, w.data(), xq.data(), n_in, r, c, acc, mag);
                worst = std::max(worst, std::fabs(acc - y[(size_t) c * n_out + r]) / (mag + 1e-6));
            }
        check(worst < 2e-5, "native_mmvq Q4_K (2 columns, 4 rows)", worst);
    }

    // ---- the dp4a row-dots at the widths this model really uses, with the tail rows and the hard blocks.
    //
    // Inkling 2's Q4_K tensors are all n_in = 2304 (9 whole super-blocks); n_in = 1152 is the experts' down
    // projection, which is Q8_0 or Q5_0 because 1152 is not a whole number of 256-value super-blocks.  So Q4_K is
    // checked at 2304 and at a second whole-super-block width, and the 1152 width is checked for Q8_0.
    // n_out = 7 and 101 are not multiples of 4: the last work-group's spare rows must be skipped, not written.
    mmvq_case(12, 2304, 7, 1, 0, 2e-5, "native_mmvq Q4_K (n_in=2304, n_out=7 tail, 1 col)");
    mmvq_case(12, 2304, 101, 3, 0, 2e-5, "native_mmvq Q4_K (n_in=2304, n_out=101 tail, 3 cols)");
    mmvq_case(12, 1280, 5, 1, 0, 2e-5, "native_mmvq Q4_K (n_in=1280, n_out=5, 1 col)");
    mmvq_case(8, 2304, 7, 1, 0, 2e-5, "native_mmvq Q8_0 (n_in=2304, n_out=7 tail, 1 col)");
    mmvq_case(8, 1152, 101, 3, 0, 2e-5, "native_mmvq Q8_0 (n_in=1152, n_out=101 tail, 3 cols)");
    mmvq_case(8, 1152, 4, 1, 0, 2e-5, "native_mmvq Q8_0 (n_in=1152, n_out=4, 1 col)");

    // an unaligned Q4_K base: the wide kernel's 16-byte load of qs[] cannot take it, and the guard has to route it
    // to the scalar kernel with the same answer.  144 is a multiple of 16, so every row of the matrix is off by the
    // same 3 bytes.
    mmvq_case(12, 2304, 9, 2, 3, 2e-5, "native_mmvq Q4_K unaligned base (+3B, scalar path)");
    {
        // 1152 is not a whole number of 256-value super-blocks, so Q4_K has no answer for it: the contract throws
        // rather than reading a partial block's bytes.  The engine's down projections at 1152 are Q8_0/Q5_0.
        std::vector<uint8_t> w = make_weights(12, 256, 4, 0);
        std::vector<uint8_t> xq = quantize_cols(256, 1);
        std::vector<float> y(4, -1);
        Dev<uint8_t> dw(w.size()), dxq(xq.size());
        Dev<float> dy(y.size());
        dw.in(w);
        dxq.in(xq);
        dy.in(y);
        bool threw = false;
        try {
            strata::kernels::native_mmvq(12, dw.get(), dxq.get(), dy.get(), 1152, 4, 1, nullptr);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        strata::gpu::device_synchronize();
        check(threw, "native_mmvq Q4_K rejects n_in=1152 (throws)");
    }

    {
        // the same rejection through the slots entry point, which answers false instead of throwing
        const int n_in = 1152, n_out = 4;
        std::vector<uint8_t> w = make_weights(12, 256, n_out, 0);
        std::vector<uint8_t> xq = quantize_cols(256, 1);
        std::vector<float> y((size_t) n_out, -1);
        Dev<uint8_t> dw(w.size()), dxq(xq.size());
        Dev<float> dy(y.size());
        dw.in(w);
        dxq.in(xq);
        dy.in(y);
        strata::kernels::MmvqSlots s{};
        s.w[0] = dw.get();
        s.x[0] = dxq.get();
        s.y[0] = dy.get();
        check(!strata::kernels::native_mmvq_slots(12, s, 1, n_in, n_out, nullptr),
              "native_mmvq_slots Q4_K rejects n_in=1152");
        check(strata::kernels::native_mmvq_supported(12) && strata::kernels::native_mmvq_supported(8) &&
                  strata::kernels::native_mmvq_supported(6),
              "native_mmvq_supported: Q4_K, Q8_0, Q5_0");
        check(!strata::kernels::native_mmvq_supported(14) && !strata::kernels::native_mmvq_supported(13) &&
                  !strata::kernels::native_mmvq_supported(2) && !strata::kernels::native_mmvq_supported(20),
              "native_mmvq_supported: not Q6_K, Q5_K, Q4_0, IQ4_NL (STORY-2B)");
    }

    // ---- native_mmvq_slots: count matrices of one type and shape, one launch.  The slot list repeats a matrix and
    // leaves one out, so a kernel that derives the slot from the row - or the row from the slot - gets the wrong
    // bytes.  n_out is not a multiple of 4, so the launch's last work-group is partly spare.
    {
        const int n_in = 1152, n_out = 6;   // Q8_0: 36 blocks a row
        const int bbytes = 34;
        const size_t row_bytes = (size_t) (n_in / 32) * bbytes;
        const size_t mat_bytes = (size_t) n_out * row_bytes;
        std::vector<uint8_t> w(3 * mat_bytes, 0xA5);
        std::mt19937 wrng(4242);
        for (int m = 0; m < 3; ++m)
            for (int r = 0; r < n_out; ++r)
                for (int b = 0; b < n_in / 32; ++b)
                    put_block(8, w.data() + (size_t) m * mat_bytes + ((size_t) r * (size_t) (n_in / 32) + b) * bbytes,
                              (m + r + b) % 4, wrng);
        const int count = 4;                 // matrices 2, 0, 0, 1: one repeated, one never used
        const int pick[4] = {2, 0, 0, 1};
        const std::vector<uint8_t> xq = quantize_cols(n_in, count);
        std::vector<float> y((size_t) count * n_out, -12345.0f);
        Dev<uint8_t> dw(w.size()), dxq(xq.size());
        Dev<float> dy(y.size());
        dw.in(w);
        dxq.in(xq);
        dy.in(y);
        strata::kernels::MmvqSlots s{};
        for (int i = 0; i < count; ++i) {
            s.w[i] = dw.get() + (size_t) pick[i] * mat_bytes;
            s.x[i] = dxq.get() + (size_t) i * (size_t) (n_in / 32) * 36;
            s.y[i] = dy.get() + (size_t) i * (size_t) n_out;
        }
        check(strata::kernels::native_mmvq_slots(8, s, count, n_in, n_out, nullptr), "native_mmvq_slots Q8_0 launches");
        dy.out(y);
        double worst = 0;
        for (int i = 0; i < count; ++i)
            for (int r = 0; r < n_out; ++r) {
                double acc = 0, mag = 0;
                mmvq_ref(8, w.data() + (size_t) pick[i] * mat_bytes, xq.data(), n_in, r, i, acc, mag);
                worst = std::max(worst, std::fabs(acc - y[(size_t) i * n_out + r]) / (mag + 1e-6));
            }
        check(worst < 2e-5, "native_mmvq_slots Q8_0 (4 slots, row repeated)", worst);

        // the same for Q4_K, and a count of 1, which the engine never asks for but the entry point takes
        const int qn_in = 2304, qn_out = 5;
        const size_t qrow_bytes = (size_t) (qn_in / 256) * 144;
        const size_t qmat_bytes = (size_t) qn_out * qrow_bytes;
        std::vector<uint8_t> qw = make_weights(12, qn_in, qn_out, 0);
        const std::vector<uint8_t> qxq = quantize_cols(qn_in, 3);
        std::vector<float> qy((size_t) 3 * qn_out, -12345.0f);
        Dev<uint8_t> dqw(qw.size()), dqxq(qxq.size());
        Dev<float> dqy(qy.size());
        dqw.in(qw);
        dqxq.in(qxq);
        dqy.in(qy);
        strata::kernels::MmvqSlots qs{};
        const int qpick[3] = {0, 0, 0};
        for (int i = 0; i < 3; ++i) {
            qs.w[i] = dqw.get() + (size_t) qpick[i] * qmat_bytes;
            qs.x[i] = dqxq.get() + (size_t) i * (size_t) (qn_in / 32) * 36;
            qs.y[i] = dqy.get() + (size_t) i * (size_t) qn_out;
        }
        check(strata::kernels::native_mmvq_slots(12, qs, 3, qn_in, qn_out, nullptr),
              "native_mmvq_slots Q4_K launches (3 slots, same matrix)");
        dqy.out(qy);
        worst = 0;
        for (int i = 0; i < 3; ++i)
            for (int r = 0; r < qn_out; ++r) {
                double acc = 0, mag = 0;
                mmvq_ref(12, qw.data(), qxq.data(), qn_in, r, i, acc, mag);
                worst = std::max(worst, std::fabs(acc - qy[(size_t) i * qn_out + r]) / (mag + 1e-6));
            }
        check(worst < 2e-5, "native_mmvq_slots Q4_K (3 slots, same matrix, 3 columns)", worst);

        strata::kernels::MmvqSlots one{};
        one.w[0] = dqw.get();
        one.x[0] = dqxq.get();
        one.y[0] = dqy.get();
        check(strata::kernels::native_mmvq_slots(12, one, 1, qn_in, qn_out, nullptr),
              "native_mmvq_slots Q4_K count=1 launches");
        dqy.out(qy);
        worst = 0;
        for (int r = 0; r < qn_out; ++r) {
            double acc = 0, mag = 0;
            mmvq_ref(12, qw.data(), qxq.data(), qn_in, r, 0, acc, mag);
            worst = std::max(worst, std::fabs(acc - qy[r]) / (mag + 1e-6));
        }
        check(worst < 2e-5, "native_mmvq_slots Q4_K count=1", worst);
    }

    // ---- Q4_K bandwidth: the weight bytes the kernel reads divided by the time it takes.  The scalar row-dot the
    // unaligned guard falls back to is timed the same way for the same bytes in the same run, so the pair is a
    // same-run comparison rather than a number carried over from an older build.
    {
        const int n_in = 2304, n_out = 2048, ncols = 1;
        const std::vector<uint8_t> w = make_weights(12, n_in, n_out, 16);
        const std::vector<uint8_t> xq = quantize_cols(n_in, ncols);
        std::vector<float> y((size_t) n_out, 0);
        Dev<uint8_t> dw(w.size()), dxq(xq.size());
        Dev<float> dy(y.size());
        dw.in(w);
        dxq.in(xq);
        dy.in(y);
        const double bytes = (double) ((size_t) n_out * (size_t) (n_in / 256) * 144);
        auto bench = [&](int woff) {
            for (int i = 0; i < 5; ++i)
                strata::kernels::native_mmvq(12, dw.get() + woff, dxq.get(), dy.get(), n_in, n_out, ncols, nullptr);
            strata::gpu::device_synchronize();
            std::vector<double> runs;
            for (int r = 0; r < 5; ++r) {
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < 20; ++i)
                    strata::kernels::native_mmvq(12, dw.get() + woff, dxq.get(), dy.get(), n_in, n_out, ncols,
                                                 nullptr);
                strata::gpu::device_synchronize();
                const auto t1 = std::chrono::steady_clock::now();
                const double s = std::chrono::duration<double>(t1 - t0).count() / 20.0;
                runs.push_back(bytes / s / 1e9);
            }
            std::sort(runs.begin(), runs.end());
            return runs[runs.size() / 2];
        };
        const double wide = bench(16);   // a 16-byte aligned base: the dp4a row-dot
        const double slow = bench(19);   // 3 bytes off: the scalar row-dot, same bytes
        std::printf("q4k dp4a: %.1f GB/s  (n_in=%d n_out=%d ncols=1, %.2f MiB of weights, median of 5x20)\n", wide,
                    n_in, n_out, bytes / 1048576.0);
        std::printf("q4k scalar (unaligned base): %.1f GB/s\n", slow);
        std::fflush(stdout);
        check(wide > 2.0 * slow, "q4k dp4a beats the scalar row-dot", wide / slow);

        // The set above is 2.53 MiB and sits in the card's L2, so its number is not a memory-bandwidth figure.  The
        // same row at 16384 rows is 21 MiB, past a B580's 16 MiB of L2: that one reads the weights from VRAM, which
        // is what a decode step's cached experts do when they do not fit.
        {
            const int big_out = 16384;
            const std::vector<uint8_t> bw = make_weights(12, n_in, big_out, 16);
            std::vector<float> by((size_t) 8 * big_out, 0);   // room for the 8-column case timed below
            Dev<uint8_t> dbw(bw.size());
            Dev<float> dby(by.size());
            dbw.in(bw);
            dby.in(by);
            const double bbytes2 = (double) ((size_t) big_out * (size_t) (n_in / 256) * 144);
            auto bench2 = [&](int woff) {
                for (int i = 0; i < 3; ++i)
                    strata::kernels::native_mmvq(12, dbw.get() + woff, dxq.get(), dby.get(), n_in, big_out, ncols,
                                                 nullptr);
                strata::gpu::device_synchronize();
                std::vector<double> runs;
                for (int r = 0; r < 5; ++r) {
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int i = 0; i < 5; ++i)
                        strata::kernels::native_mmvq(12, dbw.get() + woff, dxq.get(), dby.get(), n_in, big_out,
                                                     ncols, nullptr);
                    strata::gpu::device_synchronize();
                    const auto t1 = std::chrono::steady_clock::now();
                    const double s = std::chrono::duration<double>(t1 - t0).count() / 5.0;
                    runs.push_back(bbytes2 / s / 1e9);
                }
                std::sort(runs.begin(), runs.end());
                return runs[runs.size() / 2];
            };
            std::printf("q4k dp4a (21 MiB, past L2): %.1f GB/s\n", bench2(16));
            std::fflush(stdout);

            // The same set read ONCE for several activation columns in one launch.  The Q4_K row-dot keeps the decoded
            // Q4KW (two int4 nibble sets, four scale products) plus one float accumulator per column in registers, so
            // a launch has a register ceiling: at 8 columns it spills and every column costs MORE than it does on its
            // own, which is why native_mmvq() chunks Q4_K at 4 columns and Q8_0 at 8.  What one column costs is the
            // weight bytes over the time that column took - the launch reads the weights once for all of its columns -
            // so a launch that keeps its registers lands at or above the one-column figure and one that spills lands
            // far below it.  Measured on a B580 at this shape: 8 columns in one launch cost 3.4x what one column
            // costs (0.29x the rate), chunked at 4 they cost 0.7x (1.4x the rate).  The factor is loose because
            // driver noise moves these medians by a few percent.
            const std::vector<uint8_t> bxq = quantize_cols(n_in, 8);
            Dev<uint8_t> dbxq(bxq.size());
            dbxq.in(bxq);
            auto bench_cols = [&](int cols) {
                for (int i = 0; i < 3; ++i)
                    strata::kernels::native_mmvq(12, dbw.get() + 16, dbxq.get(), dby.get(), n_in, big_out, cols,
                                                 nullptr);
                strata::gpu::device_synchronize();
                std::vector<double> runs;
                for (int r = 0; r < 5; ++r) {
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int i = 0; i < 5; ++i)
                        strata::kernels::native_mmvq(12, dbw.get() + 16, dbxq.get(), dby.get(), n_in, big_out, cols,
                                                     nullptr);
                    strata::gpu::device_synchronize();
                    const auto t1 = std::chrono::steady_clock::now();
                    const double s = std::chrono::duration<double>(t1 - t0).count() / 5.0;
                    runs.push_back(bbytes2 / s / 1e9);
                }
                std::sort(runs.begin(), runs.end());
                return runs[runs.size() / 2];   // weight bytes over the whole launch's time
            };
            const double c_one = bench_cols(1), c_four = bench_cols(4), c_eight = bench_cols(8);
            const double per_one = c_one, per_four = 4.0 * c_four, per_eight = 8.0 * c_eight;
            std::printf("q4k per-column: ncols=1 %.1f GB/s | ncols=4 %.1f GB/s (launch %.1f) | ncols=8 %.1f GB/s "
                        "(launch %.1f)\n", per_one, per_four, c_four, per_eight, c_eight);
            std::fflush(stdout);
            check(per_four >= 0.4 * per_one, "q4k ncols=4 per column holds against ncols=1", per_four / per_one);
            check(per_eight >= 0.4 * per_one, "q4k ncols=8 per column holds against ncols=1 (chunked at 4)",
                  per_eight / per_one);
        }
    }

    // ---- ink_attend: Inkling 2's attention, with the relative-position bias, the gate and the q8 tail, on a
    // stream of its own.  Nothing here sets STRATA_SYCL_SYNC, so the launch is still in flight when the stream is
    // destroyed and the buffers it reads are freed - which is only safe because the runtime's device_synchronize()
    // drains every stream.  This is the path ink_attend() used to pay a host_alloc()/free_host() pair a layer for.
    {
        const int dim = 128, n_head = 2, n_kv = 1, rows = 1, maxrow = 8, n_rel = 16, extent = 8;
        const int64_t pos = 4;
        const float scale = 0.25f;
        const int width = n_kv * dim;
        std::vector<float> qv((size_t) rows * n_head * dim), rr((size_t) rows * n_head * n_rel),
            sink((size_t) rows * n_head), table((size_t) extent * n_rel), gate((size_t) rows * n_head * dim);
        std::vector<uint16_t> keys((size_t) maxrow * width), vals((size_t) maxrow * width);
        for (auto& v : qv) v = ndist(rng);
        for (auto& v : rr) v = ndist(rng);
        for (auto& v : sink) v = ndist(rng) * 0.5f;
        for (auto& v : table) v = ndist(rng) * 0.2f;
        for (auto& v : gate) v = ndist(rng);
        for (auto& v : keys) v = f2h(ndist(rng));
        for (auto& v : vals) v = f2h(ndist(rng));

        const int n = rows * n_head * dim;
        const size_t q8bytes = (size_t) (n / 32) * 36;
        std::vector<float> outv((size_t) n, -1);
        std::vector<uint8_t> q8(q8bytes, 0xAA);
        Dev<float> dq(qv.size()), dr(rr.size()), dsink(sink.size()), dtab(table.size()), dgate(gate.size()),
            dout(outv.size());
        Dev<uint16_t> dkeys(keys.size()), dvals(vals.size());
        Dev<uint8_t> dq8(q8bytes);
        dq.in(qv); dr.in(rr); dsink.in(sink); dtab.in(table); dgate.in(gate); dout.in(outv);
        dkeys.in(keys); dvals.in(vals); dq8.in(q8);

        InkAttn a;
        a.q = dq.get();
        a.r = dr.get();
        a.sink = dsink.get();
        a.keys = dkeys.get();
        a.vals = dvals.get();
        a.rel_bias = dtab.get();
        a.gate = dgate.get();
        a.q8 = dq8.get();
        a.out = dout.get();
        a.pos = pos;
        a.rows = rows;
        a.n_head = n_head;
        a.n_kv = n_kv;
        a.dim = dim;
        a.n_rel = n_rel;
        a.extent = extent;
        a.scale = scale;

        strata::gpu::Stream st = nullptr;
        bool stream_ok = strata::gpu::stream_create(&st, 0) == strata::gpu::kSuccess && st;
        check(stream_ok, "ink_attend async: stream_create");
        if (stream_ok) {
            ink_attend(a, st);
            check(strata::gpu::stream_destroy(st) == strata::gpu::kSuccess,
                  "ink_attend async: stream_destroy with the launch in flight");
        }
        dout.out(outv);
        dq8.out(q8);

        const int per = n_head / n_kv;
        double worst = 0;
        for (int h = 0; h < n_head; ++h) {
            const int kvh = h / per;
            std::vector<double> sc;
            double mx = 0.0;   // the bias's zero-score sink
            for (int64_t j = 0; j <= pos; ++j) {
                double dot = 0;
                for (int i = 0; i < dim; ++i)
                    dot += (double) qv[(size_t) h * dim + i] * h2f(keys[(size_t) j * width + (size_t) kvh * dim + i]);
                double add = 0;
                const int64_t dist = pos - j;
                if (dist >= 0 && dist < extent)
                    for (int i = 0; i < n_rel; ++i)
                        add += (double) table[(size_t) dist * n_rel + i] * rr[(size_t) h * n_rel + i];
                const double s_ = dot * scale + add - sink[(size_t) h];
                sc.push_back(s_);
                mx = std::max(mx, s_);
            }
            double sum = std::exp(0.0 - mx), acc[128] = {0};
            for (size_t t = 0; t < sc.size(); ++t) {
                const double w = std::exp(sc[t] - mx);
                sum += w;
                for (int i = 0; i < dim; ++i)
                    acc[i] += w * (double) h2f(vals[t * width + (size_t) kvh * dim + i]);
            }
            for (int i = 0; i < dim; ++i) {
                const double gated = acc[i] / sum / (1.0 + std::exp(-(double) gate[(size_t) h * dim + i]));
                worst = std::max(worst, std::fabs(gated - outv[(size_t) h * dim + i]) / (std::fabs(gated) + 1e-3));
            }
        }
        check(worst < 5e-3, "ink_attend async: attention, bias, sink and gate", worst);

        // the q8_1 tail, from the kernel's own float output: a reference recomputed in double differs in the last
        // bit and would flip a code sitting on a rounding boundary
        bool q8_ok = true;
        for (int b = 0; b < n / 32; ++b) {
            float amax = 0.0f, sum = 0.0f;
            for (int i = 0; i < 32; ++i) {
                amax = std::max(amax, std::fabs(outv[(size_t) b * 32 + i]));
                sum += outv[(size_t) b * 32 + i];
            }
            const float d = amax / 127.0f;
            const uint8_t* blk = q8.data() + (size_t) b * 36;
            uint16_t dh, sh;
            std::memcpy(&dh, blk + 0, 2);
            std::memcpy(&sh, blk + 2, 2);
            if (dh != f2h(d)) q8_ok = false;
            if (sh != f2h(sum)) q8_ok = false;
            for (int i = 0; i < 32; ++i) {
                int want = 0;
                if (amax != 0.0f) {
                    const float v = std::round(outv[(size_t) b * 32 + i] / d);
                    want = (int) (v > 127.0f ? 127.0f : v < -127.0f ? -127.0f : v);
                }
                if ((int) (int8_t) blk[4 + i] != want) q8_ok = false;
            }
        }
        check(q8_ok, "ink_attend async: q8_1 tail");
    }

    // ---- the runtime: a stream's work is the device's work.  device_synchronize() has to drain the streams it
    // created, not only the default queues, because free_device() and free_host() call it before handing memory
    // back.  All of it with no STRATA_SYCL_SYNC, exactly as the engine runs.
    {
        strata::gpu::Stream st = nullptr;
        const bool have_stream = strata::gpu::stream_create(&st, 0) == strata::gpu::kSuccess && st;
        check(have_stream, "runtime: stream_create");

        // A 128 MiB zero fill on the stream: past the size Intel's xe blitter times out at, so it runs as a
        // compute kernel in 256 MiB chunks, and big enough that the read-back below cannot win a race by luck.
        const size_t big = (size_t) 128 << 20;
        float* dbig = nullptr;
        const bool got_big = strata::gpu::malloc_device(&dbig, big) == strata::gpu::kSuccess && dbig;
        check(got_big, "runtime: malloc 128 MiB");
        if (got_big && have_stream) {
            bool filled = true;
            for (size_t off = 0; off < big; off += (size_t) 4 << 20) {
                const size_t take = std::min(big - off, (size_t) 4 << 20);
                if (strata::gpu::memset_device((char*) dbig + off, 0xFF, take) != strata::gpu::kSuccess) filled = false;
            }
            filled = filled && strata::gpu::device_synchronize() == strata::gpu::kSuccess;
            check(filled, "runtime: fill 128 MiB with 0xFF in 4 MiB chunks");
            check(strata::gpu::memset_async(dbig, 0, big, st) == strata::gpu::kSuccess,
                  "runtime: 128 MiB zero fill on a stream");
            check(strata::gpu::device_synchronize() == strata::gpu::kSuccess,
                  "runtime: device_synchronize drains the stream");
            std::vector<uint8_t> head(64, 0xFF);
            const bool read_back =
                strata::gpu::memcpy_sync(head.data(), dbig, head.size(), strata::gpu::kDeviceToHost) ==
                strata::gpu::kSuccess;
            bool zeroed = read_back;
            for (auto v : head)
                if (v != 0) zeroed = false;
            check(zeroed, "runtime: the stream's zero fill landed before the read");
            // free_device() synchronises the device before it returns, and that now includes this stream
            check(strata::gpu::free_device(dbig) == strata::gpu::kSuccess,
                  "runtime: free_device after a stream wrote the buffer");
        }

        // kCopyDefault with plain host memory on one side: the direction follows the pointers.  Reversed, the
        // host-to-device copy asked the card to read a host address, which takes the device down.
        {
            const int n = 1023;   // not a whole number of cache lines, so a short copy is exercised too
            std::vector<float> src((size_t) n), back((size_t) n, -1.0f);
            for (int i = 0; i < n; ++i) src[(size_t) i] = ndist(rng);
            Dev<float> d((size_t) n);
            const bool h2d = strata::gpu::memcpy_async(d.get(), src.data(), (size_t) n * sizeof(float),
                                                       strata::gpu::kCopyDefault, nullptr) == strata::gpu::kSuccess;
            const bool d2h = strata::gpu::memcpy_async(back.data(), d.get(), (size_t) n * sizeof(float),
                                                       strata::gpu::kCopyDefault, nullptr) == strata::gpu::kSuccess;
            strata::gpu::device_synchronize();
            check(h2d && d2h, "runtime: kCopyDefault both ways return success");
            check(src == back, "runtime: kCopyDefault host -> device -> host round-trip");
        }

        // A peer copy that honours the Stream it is handed, which is what cudaMemcpyPeerAsync promises: the copy is
        // ordered after that stream's own work.  The test makes the SOURCE be written by the stream, behind a long
        // kernel on it, and puts the reader of the DESTINATION on a different queue of the destination device,
        // ordered after the stream by an event.  A copy that ignores its Stream - landing on the destination's
        // default queue, as it used to - goes out on the copy engine at once, reads the source before the stream has
        // written it, and the reader then sees 0, so dv ends at 0, not 9.  Nothing is timed: the order comes from
        // which queue each piece of work sits on, and the stream's long kernel is what makes a bypass observable on
        // a device whose queues the driver runs one at a time.
        if (have_stream) {
            const int n = 4;
            const int block = 1 << 24;   // 16 Mi floats: 128 MiB of traffic, so the stream is busy for a while
            float* dv = nullptr;         // the destination
            float* dx = nullptr;         // the source, written by the stream
            float* dthree = nullptr;     // 3.0, what the stream writes into the source
            float* dslow = nullptr;      // the stream's long kernel
            strata::gpu::Event ev = nullptr;
            strata::gpu::Stream join = nullptr;
            const bool got = strata::gpu::malloc_device(&dv, (size_t) n * sizeof(float)) == strata::gpu::kSuccess &&
                             strata::gpu::malloc_device(&dx, (size_t) n * sizeof(float)) == strata::gpu::kSuccess &&
                             strata::gpu::malloc_device(&dthree, (size_t) n * sizeof(float)) == strata::gpu::kSuccess &&
                             strata::gpu::malloc_device(&dslow, (size_t) block * sizeof(float)) == strata::gpu::kSuccess &&
                             strata::gpu::event_create(&ev, 0) == strata::gpu::kSuccess &&
                             strata::gpu::stream_create(&join, 0) == strata::gpu::kSuccess && join;
            check(got, "runtime: buffers, event and a second queue for the fork/join");
            if (got) {
                strata::gpu::memset_device(dv, 0, (size_t) n * sizeof(float));
                strata::gpu::memset_device(dx, 0, (size_t) n * sizeof(float));
                strata::gpu::memset_device(dslow, 0, (size_t) block * sizeof(float));
                std::vector<float> three((size_t) n, 3.0f);
                strata::gpu::memcpy_sync(dthree, three.data(), (size_t) n * sizeof(float), strata::gpu::kHostToDevice);
                // the stream's work: a long kernel, and behind it the write that fills the source with 3.  The source
                // holds 0 until that write runs, tens of microseconds before it a bypassing copy would read it.
                axpy(dslow, 1.0f, dslow, block, true, st);            // the stream's long kernel
                axpy(dthree, 1.0f, dx, n, false, st);                 // then dx = 3, on the same stream
                bool ordered = strata::gpu::memcpy_peer_async(dv, 0, dx, 0, (size_t) n * sizeof(float), st) ==
                               strata::gpu::kSuccess;
                ordered = ordered && strata::gpu::event_record(ev, st) == strata::gpu::kSuccess;
                ordered = ordered && strata::gpu::stream_wait_event(join, ev, 0) == strata::gpu::kSuccess;
                check(ordered, "runtime: stream writes the source, peer copy on it, event, barrier on another queue");
                axpy(dv, 2.0f, dv, n, true, join);   // dv += dv * 2, on the destination's second queue
                strata::gpu::device_synchronize();
                std::vector<float> gotv((size_t) n, -1.0f);
                strata::gpu::memcpy_sync(gotv.data(), dv, (size_t) n * sizeof(float), strata::gpu::kDeviceToHost);
                bool nine = true;
                for (auto v : gotv)
                    if (v != 9.0f) nine = false;
                check(nine, "runtime: the copy ran on its stream, after the stream wrote its source");
                strata::gpu::event_destroy(ev);
                strata::gpu::free_device(dthree);
                strata::gpu::free_device(dx);
                strata::gpu::free_device(dslow);
                strata::gpu::free_device(dv);
                check(strata::gpu::stream_destroy(join) == strata::gpu::kSuccess, "runtime: stream_destroy(join)");
            }
        }
        if (have_stream) check(strata::gpu::stream_destroy(st) == strata::gpu::kSuccess, "runtime: stream_destroy");
    }

    std::printf("%s\n", fails ? "FAILED" : "all passed");
    return fails ? 1 : 0;
}
