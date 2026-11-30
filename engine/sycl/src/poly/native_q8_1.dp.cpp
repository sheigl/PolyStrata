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

constexpr int kQ8K = 32;              // values a block
constexpr size_t kBlockBytes = 36;    // half2 ds + 32 int8 codes, as Q81Block
constexpr float kHalfMax = 65504.0f;

inline sycl::queue& q_of(void* stream) { return gpu::queue_for(stream); }

/// the largest finite half either way, as q8_1_finite() clamps it
inline float finite_half(float v) {
    return std::fabs(v) > kHalfMax ? std::copysign(kHalfMax, v) : v;
}

/// float to half, round to nearest even, as __float2half() does
inline uint16_t to_half(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint16_t sign = (uint16_t) ((x >> 16) & 0x8000u);
    int exp = (int) ((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return sign;                 // underflows to zero
        mant |= 0x800000u;                          // subnormal half
        const int shift = 14 - exp;
        uint32_t m = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t half_way = 1u << (shift - 1);
        if (rem > half_way || (rem == half_way && (m & 1u))) ++m;
        return (uint16_t) (sign | (uint16_t) m);
    }
    if (exp >= 31) return (uint16_t) (sign | 0x7C00u);
    uint32_t m = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) {
        if (++m == 0x400u) {
            m = 0;
            if (++exp >= 31) return (uint16_t) (sign | 0x7C00u);
        }
    }
    return (uint16_t) (sign | (uint16_t) (exp << 10) | (uint16_t) m);
}

}  // namespace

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
        int8_t code = 0;
        if (amax != 0.0f) {
            const float v = sycl::round(xi / d);
            code = (int8_t) (v > 127.0f ? 127.0f : v < -127.0f ? -127.0f : v);
        }
        uint8_t* blk = y + (size_t) (i / kQ8K) * kBlockBytes;
        blk[4 + lane] = (uint8_t) code;
        if (lane == 0) {
            const uint16_t dh = to_half(finite_half(d));
            const uint16_t sh = to_half(finite_half(sum));
            std::memcpy(blk + 0, &dh, 2);
            std::memcpy(blk + 2, &sh, 2);
        }
    });
}

void native_quantize_q8_1_many(const float* const* x, void* const* x_q8_1, int count, int n_in, void* stream) {
    if (count < 1 || count > 3) throw std::invalid_argument("native_quantize_q8_1_many requires 1 to 3 vectors");
    for (int j = 0; j < count; ++j) native_quantize_q8_1(x[j], x_q8_1[j], n_in, 1, stream);
}

}  // namespace strata::kernels
