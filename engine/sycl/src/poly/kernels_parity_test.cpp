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
#include "strata/poly/kernels.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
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

    std::printf("%s\n", fails ? "FAILED" : "all passed");
    return fails ? 1 : 0;
}
