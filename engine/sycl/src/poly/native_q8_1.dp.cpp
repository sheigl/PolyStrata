// sycl/src/poly/native_q8_1.dp.cpp - the q8_1 activation block, which the MMQ path and Inkling's fused norms share.
//
// The rule is llama.cpp's quantize_q8_1 as this tree states it in strata/kernels/q8_1_finite.hpp:
//
//   amax = max |x| over the block's 32 values,  sum = the block's raw values added up
//   d    = q8_1_finite(amax / 127)                 (clamped to the largest finite half, #606)
//   q[i] = amax == 0 ? 0 : clamp(round(x[i] / d), -127, 127)
//   ds   = { half(q8_1_finite(d)), half(q8_1_finite(sum)) }
//
// A block is 36 bytes: two halves (d, s) then 32 int8 codes.  The CUDA build's native_q8_1_bytes() says the same; the
// stub that stood here answered 34, which would have under-allocated every caller's scratch by two bytes a block.
//
// One work-group of 32 is one block: the maximum and the sum are the warp's, in the same order (the CUDA kernel's
// warp_max and warp_sum), so the bytes match its output.
#include "poly/q8_1_blocks.hpp"   // finite_half(), to_half(), the block layout
#include "strata/kernels/native_mmvq.hpp"

#include "poly/stream.hpp"
#include "strata/gpu/runtime.hpp"

#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace strata::kernels {
namespace {

constexpr int kQ8K = poly::kQ8K;
constexpr size_t kBlockBytes = poly::kQ8BlockBytes;
using poly::finite_half;
using poly::put_ds;
using poly::q8_1_code;

inline sycl::queue& q_of(void* stream) { return gpu::queue_for(stream); }

}  // namespace

#ifndef STRATA_POLY_SYCL_MMVQ   // the strata kernel library provides both when it is linked (see CMakeLists)
std::size_t native_q8_1_bytes(int n_in, int ncols) {
    if (n_in <= 0 || n_in % kQ8K != 0) throw std::invalid_argument("native_q8_1_bytes: n_in must be a multiple of 32");
    if (ncols < 1) throw std::invalid_argument("native_q8_1_bytes: 1 or more columns");
    return (std::size_t) ncols * (std::size_t) (n_in / kQ8K) * kBlockBytes;
}

void native_quantize_q8_1(const float* x, void* x_q8_1, int n_in, int ncols, void* stream) {
    if (n_in <= 0 || n_in % kQ8K != 0) throw std::invalid_argument("native_quantize_q8_1: n_in must be a multiple of 32");
    if (ncols < 1 || ncols > 32) throw std::invalid_argument("native_quantize_q8_1 requires 1 <= ncols <= 32");
    // columns are contiguous and a block never crosses one: ncols columns quantize as one flat vector
    const int n_total = n_in * ncols;
    auto* y = static_cast<uint8_t*>(x_q8_1);
    sycl::queue& q = q_of(stream);
    q.parallel_for(sycl::nd_range<1>((size_t) n_total, 32), [=](sycl::nd_item<1> it) {
        const sycl::sub_group sg = it.get_sub_group();
        const int i = (int) it.get_global_id(0);
        const int lane = (int) it.get_local_id(0);
        const float xi = x[i];
        const float amax = sycl::reduce_over_group(sg, sycl::fabs(xi), sycl::maximum<float>());
        const float sum = sycl::reduce_over_group(sg, xi, sycl::plus<float>());
        const float d = finite_half(amax / 127.0f);
        // the rule with sycl::round (half away from zero) rather than std::round through the host header
        int8_t code = 0;
        if (amax != 0.0f) {
            const float v = sycl::round(xi / d);
            code = (int8_t) (v > 127.0f ? 127.0f : v < -127.0f ? -127.0f : v);
        }
        uint8_t* blk = y + (size_t) (i / kQ8K) * kBlockBytes;
        blk[4 + lane] = (uint8_t) code;
        if (lane == 0) put_ds(blk, d, sum);
    });
}

#endif

void native_quantize_q8_1_many(const float* const* x, void* const* x_q8_1, int count, int n_in, void* stream) {
    if (count < 1 || count > 3) throw std::invalid_argument("native_quantize_q8_1_many requires 1 to 3 vectors");
    for (int j = 0; j < count; ++j) native_quantize_q8_1(x[j], x_q8_1[j], n_in, 1, stream);
}


void native_add_rms_norm_q8_1(float* x, const float* add, const float* w, float* y, void* y_q8_1, int n, int rows,
                              float eps, int threads, void* stream) {
    (void) threads;   // CUDA picks the block from it; this port sums a row with one sub-group (see the note above)
    if (n <= 0 || n % kQ8K != 0) throw std::invalid_argument("native_add_rms_norm_q8_1: n must be a multiple of 32");
    if (rows < 1) return;
    const int blocks = n / kQ8K;
    auto* q8 = static_cast<uint8_t*>(y_q8_1);
    sycl::queue& q = q_of(stream);
    q.parallel_for(sycl::nd_range<1>((size_t) rows * 32, 32), [=](sycl::nd_item<1> it) {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = (int) it.get_local_id(0);
        const int row = (int) (it.get_global_id(0) / 32);
        float* xr = x + (size_t) row * (size_t) n;
        float* yr = y + (size_t) row * (size_t) n;
        uint8_t* qr = q8 + (size_t) row * (size_t) blocks * kBlockBytes;

        // x keeps the sum, as axpy() adds it
        if (add) {
            const float* ar = add + (size_t) row * (size_t) n;
            for (int i = lane; i < n; i += 32) xr[i] = xr[i] + ar[i];
        }
        float ss = 0.0f;
        for (int i = lane; i < n; i += 32) ss += xr[i] * xr[i];
        ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
        const float scale = 1.0f / sycl::sqrt(ss / (float) n + eps);

        for (int b = 0; b < blocks; ++b) {
            const int i = b * 32 + lane;
            const float yy = w ? xr[i] * scale * w[i] : xr[i] * scale;
            yr[i] = yy;
            const float amax = sycl::reduce_over_group(sg, sycl::fabs(yy), sycl::maximum<float>());
            const float sum = sycl::reduce_over_group(sg, yy, sycl::plus<float>());
            const float d = finite_half(amax / 127.0f);
            int8_t code = 0;
            if (amax != 0.0f) {
                const float t = sycl::round(yy / d);
                code = (int8_t) (t > 127.0f ? 127.0f : t < -127.0f ? -127.0f : t);
            }
            uint8_t* blk = qr + (size_t) b * kBlockBytes;
            blk[4 + lane] = (uint8_t) code;
            if (lane == 0) put_ds(blk, d, sum);
        }
    });
}

}  // namespace strata::kernels
