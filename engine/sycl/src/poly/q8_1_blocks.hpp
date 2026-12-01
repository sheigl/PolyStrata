// sycl/src/poly/q8_1_blocks.hpp - the q8_1 block's pieces, shared by the quantizer and the fused norms.
//
// A block is 36 bytes, Q81Block: two halves (d, s) then 32 int8 codes.  The rule that fills them is
// strata/kernels/q8_1_finite.hpp's, and these are the two helpers both call sites need.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

namespace strata::poly {

inline constexpr int kQ8K = 32;            // values in a block
inline constexpr size_t kQ8BlockBytes = 36;  // half2 ds + 32 codes

/// The largest finite half either way, as q8_1_finite() clamps it.
inline float finite_half(float v) { return std::fabs(v) > 65504.0f ? std::copysign(65504.0f, v) : v; }

/// float to half, round to nearest even, as __float2half() does.
inline uint16_t to_half(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint16_t sign = (uint16_t) ((x >> 16) & 0x8000u);
    int exp = (int) ((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return sign;   // underflows to zero
        mant |= 0x800000u;            // a subnormal half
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

/// half to float, the inverse of to_half().
inline float from_half(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t expo = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    uint32_t bits;
    if (expo == 0) bits = sign;   // subnormal halves read as zero, as the attention path already treats them
    else if (expo == 31) bits = sign | 0x7F800000u | (mant << 13);
    else bits = sign | ((expo + 112) << 23) | (mant << 13);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

/// Writes a block's (d, s) pair where Q81Block has it: the first four bytes.
inline void put_ds(uint8_t* blk, float d, float sum) {
    const uint16_t dh = to_half(finite_half(d));
    const uint16_t sh = to_half(finite_half(sum));
    std::memcpy(blk + 0, &dh, 2);
    std::memcpy(blk + 2, &sh, 2);
}

/// A block's code for one value, by the rule: zero for an all-zero block, else round(x/d) clamped to int8.
inline int8_t q8_1_code(float xi, float d, float amax) {
    if (amax == 0.0f) return 0;
    const float v = std::round(xi / d);
    return (int8_t) (v > 127.0f ? 127.0f : v < -127.0f ? -127.0f : v);
}

}  // namespace strata::poly
