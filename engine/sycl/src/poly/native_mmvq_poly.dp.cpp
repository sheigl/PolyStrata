// sycl/src/poly/native_mmvq_poly.dp.cpp - strata-poly's SYCL MMVQ decode kernels: Q4_K and Q8_0 on hardware dp4a.
//
// This replaces the correctness kernel that stood in native_stubs.dp.cpp (one element per lane, dequantized byte by
// byte: ~20 GB/s of the weights).  Here a 32-lane sub-group owns one output row: a weight block is read in one vector
// load, decoded once, and multiplied into the row's running sum with DP4A - four signed byte products into an int32
// accumulator, which is what Xe2 has silicon for.
//
// The shapes come from strata/kernels/native_mmvq.hpp and the arithmetic from llama.cpp's dequantize kernels, pinned
// by that header.  The wide Q4_K decode - 8 lanes per 256-element super-block, one 16-byte load of qs per lane, the
// nibbles and the four scale products made once - follows the Battlemage-tuned CUDA reference in
// src/kernels/cuda/native_mmvq.dp.cpp (WideQ4K, line 1727), and the Q8_0 one follows its SmallTraits<Q80Block, 8>.
//
// Geometry, in every entry point: 4 sub-groups a work-group (128 work-items), one sub-group a row, so a launch is
// ceil(n_out / 4) work-groups.  A sub-group's lanes walk the row's blocks in strides of the sub-group's width, so
// consecutive lanes read consecutive blocks (a coalesced read of the row) and the row's sum closes in one
// reduce_over_group.  [[sycl::reqd_sub_group_size(32)]] is load-bearing: that reduce is over the whole 32-lane row,
// and a 16-lane sub-group would halve it (gotcha #5 of the plan).
//
// Q5_0 keeps the scalar kernel here: native_mmvq_supported() has always answered true for it and 12 of this model's
// layers put their down projections in it, so taking the answer away would take those experts off the card.
// STORY-2B gives it the same row-dot.

#include "poly/q8_1_blocks.hpp"   // the q8_1 block's pieces
#include "poly/stream.hpp"        // gpu::queue_for

#include "strata/kernels/native_mmvq.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace strata::kernels {
namespace {

constexpr int kQ8K = 32;      // values in a q8_1 block
constexpr int kSG = 32;       // lanes in a sub-group: one sub-group is one output row
constexpr int kWG = 4 * kSG;  // 4 rows a work-group

inline sycl::queue& q_of(void* stream) { return gpu::queue_for(stream); }

// ---- the blocks, byte for byte as GGUF writes them ---------------------------------------------------------------

struct Q81Block {
    sycl::half2 ds;
    int8_t qs[32];
};
struct Q4KBlock {
    sycl::half2 dm;
    uint8_t scales[12];
    uint8_t qs[128];
};
struct Q80Block {
    sycl::half d;
    int8_t qs[32];
};
static_assert(sizeof(Q81Block) == 36 && alignof(Q81Block) == 4 && offsetof(Q81Block, qs) == 4);
static_assert(sizeof(Q4KBlock) == 144 && alignof(Q4KBlock) == 4 && offsetof(Q4KBlock, scales) == 4 &&
              offsetof(Q4KBlock, qs) == 16);
static_assert(sizeof(Q80Block) == 34 && alignof(Q80Block) == 2 && offsetof(Q80Block, qs) == 2);

// ---- the two instructions the decode is built out of -----------------------------------------------------------

/// CUDA's __dp4a: four signed byte products summed into c.  The byte unpack + multiply-add form is what IGC
/// pattern-matches into the Xe2 DP4A instruction; sycl::ext::oneapi::dot_acc is the same emulation whose header
/// defines non-inline functions, which breaks the link across translation units (plan gotcha #4).
inline int32_t poly_dp4a(int32_t a, int32_t b, int32_t c) {
    const int8_t a0 = (int8_t) (a), a1 = (int8_t) (a >> 8), a2 = (int8_t) (a >> 16), a3 = (int8_t) (a >> 24);
    const int8_t b0 = (int8_t) (b), b1 = (int8_t) (b >> 8), b2 = (int8_t) (b >> 16), b3 = (int8_t) (b >> 24);
    return c + (int32_t) a0 * b0 + (int32_t) a1 * b1 + (int32_t) a2 * b2 + (int32_t) a3 * b3;
}

/// A 32-bit load from a 2-byte aligned address.  Q8_0 is 34 bytes a block, so its qs[] - and every 32-element
/// format's - is 2-byte aligned, NOT 4-byte: an int32_t* load there is misaligned access and undefined behaviour.
inline int32_t load_int_b2(const void* p, int i32) {
    const auto* h = static_cast<const uint16_t*>(p) + 2 * i32;
    return (int32_t) ((uint32_t) h[0] | ((uint32_t) h[1] << 16));
}

/// A 16-byte load from a 4-byte aligned address (the q8_1 block's qs starts at byte 4 of a 36-byte block).
inline sycl::int4 ld_i4_a4(const int* p) {
    sycl::int4 v;
    v.load(0, sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(p));
    return v;
}
inline sycl::int4 ld_q8_16(const Q81Block* b, int half) { return ld_i4_a4(reinterpret_cast<const int*>(b->qs) + 4 * half); }
inline int dp4a4(const sycl::int4 a, const sycl::int4 b, int acc) {
    acc = poly_dp4a(a.x(), b.x(), acc);
    acc = poly_dp4a(a.y(), b.y(), acc);
    acc = poly_dp4a(a.z(), b.z(), acc);
    return poly_dp4a(a.w(), b.w(), acc);
}

/// ggml's get_scale_min_k4: the 12 scale bytes hold 8 (scale, min) pairs, the last four split across two bytes.
inline void k4_scale_min(const uint8_t* sc, int j, float& s, float& m) {
    if (j < 4) {
        s = (float) (sc[j] & 63);
        m = (float) (sc[j + 4] & 63);
    } else {
        s = (float) ((sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4));
        m = (float) ((sc[j + 4] >> 4) | ((sc[j] >> 6) << 4));
    }
}

// ---- Q4_K: the WideQ4K shape, 8 lanes per 256-element super-block ------------------------------------------------
//
// Lane g of a super-block owns qs bytes [16g, 16g+16) - one 16-byte load, 144 = 9 x 16 keeps qs[] 16-byte aligned -
// which is q8_1 sub-blocks 2(g/2) (low nibbles) and 2(g/2)+1 (high nibbles) at positions 16(g%2)..+15.  The four
// sub-groups take four super-blocks at a time.  The nibbles, the two scales and the two mins are made once here and
// reused for every activation column, which is what makes ncols > 1 nearly free.

struct Q4KW {
    sycl::int4 lo, hi;      // the 32 nibbles of the lane's two sub-blocks, as int8 lanes
    float dl, dh, ml, mh;   // d * scale and dmin * min, of the two sub-blocks
    int sb, half;
};
inline Q4KW q4k_load(const Q4KBlock* b, int g) {
    Q4KW r;
    r.sb = 2 * (g >> 1);
    r.half = g & 1;
    const sycl::int4 q = reinterpret_cast<const sycl::int4*>(b->qs)[g];
    r.lo = sycl::int4(q.x() & 0x0f0f0f0f, q.y() & 0x0f0f0f0f, q.z() & 0x0f0f0f0f, q.w() & 0x0f0f0f0f);
    r.hi = sycl::int4((q.x() >> 4) & 0x0f0f0f0f, (q.y() >> 4) & 0x0f0f0f0f, (q.z() >> 4) & 0x0f0f0f0f,
                      (q.w() >> 4) & 0x0f0f0f0f);
    const sycl::float2 dm = b->dm.convert<float, sycl::rounding_mode::automatic>();
    float s0, m0, s1, m1;
    k4_scale_min(b->scales, r.sb, s0, m0);
    k4_scale_min(b->scales, r.sb + 1, s1, m1);
    r.dl = dm.x() * s0;
    r.ml = dm.y() * m0;
    r.dh = dm.x() * s1;
    r.mh = dm.y() * m1;
    return r;
}
struct Q4KA {
    sycl::int4 ua, uc;
    float da, dc;
};
inline Q4KA q4k_act(const Q81Block* xb, int g) {   // xb = this column's first q8_1 block of the super-block
    const int sb = 2 * (g >> 1), half = g & 1;
    const Q81Block* a = xb + sb;
    const Q81Block* c = xb + sb + 1;
    Q4KA v;
    v.ua = ld_q8_16(a, half);
    v.uc = ld_q8_16(c, half);
    v.da = (float) a->ds.s0();
    v.dc = (float) c->ds.s0();
    return v;
}
/// d*sc*(code . x) - dmin*m*(1 . x), per sub-block: the min term needs the activations' own sum, which dp4a against
/// 0x01 bytes gives in the same int32 accumulator as the code term.
inline float q4k_dot(const Q4KW& r, const Q4KA& v) {
    const sycl::int4 ones(0x01010101, 0x01010101, 0x01010101, 0x01010101);
    return v.da * (r.dl * (float) dp4a4(r.lo, v.ua, 0) - r.ml * (float) dp4a4(ones, v.ua, 0)) +
           v.dc * (r.dh * (float) dp4a4(r.hi, v.uc, 0) - r.mh * (float) dp4a4(ones, v.uc, 0));
}

template <int NCOLS>
inline void q4k_row(const Q4KBlock* w, const Q81Block* const* xb, int nsb, int lane, float* acc) {
    const int g = lane & 7, sub = lane >> 3;
    for (int b = sub; b < nsb; b += 4) {
        const Q4KW r = q4k_load(w + b, g);
        #pragma unroll
        for (int j = 0; j < NCOLS; ++j) acc[j] += q4k_dot(r, q4k_act(xb[j] + 8 * b, g));
    }
}

// ---- Q8_0: 4 lanes per 32-element block, SmallTraits<Q80Block, 8>'s arithmetic -----------------------------------
//
// A block is 34 bytes, so qs[] is 2-byte aligned and every weight read is a load_int_b2.  The eight sub-groups' lanes
// take eight blocks at a time (256 elements), and the row's block count need only be a multiple of 1: this works for
// any n_in % 32 == 0, which is what the 1152-wide down projections need (plan gotcha #6).

template <int NCOLS>
inline void q80_row(const Q80Block* w, const Q81Block* const* xb, int nb, int lane, float* acc) {
    const int g = lane & 3, sub = lane >> 2;
    for (int b = sub; b < nb; b += 8) {
        const Q80Block* blk = w + b;
        const int v0 = load_int_b2(blk->qs, 2 * g);
        const int v1 = load_int_b2(blk->qs, 2 * g + 1);
        const float d0 = (float) blk->d;
        #pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            const Q81Block* xj = xb[j] + b;
            const int* xq = reinterpret_cast<const int*>(xj->qs);
            const int sumi = poly_dp4a(v0, xq[2 * g], poly_dp4a(v1, xq[2 * g + 1], 0));
            acc[j] += d0 * (float) xj->ds.s0() * (float) sumi;
        }
    }
}

/// The row-dot every entry point goes through: one 32-lane sub-group, one output row, NCOLS activation columns read
/// against the same decoded weights.  acc[0..NCOLS-1] come back reduced over the sub-group.
template <int TYPE, int NCOLS>
inline void dot_row(const void* w, const void* xq, int n_in, int lane, const sycl::sub_group& sg, float* acc) {
    const Q81Block* xb[NCOLS];
    #pragma unroll
    for (int j = 0; j < NCOLS; ++j) xb[j] = static_cast<const Q81Block*>(xq) + (size_t) j * (size_t) (n_in / kQ8K);
    #pragma unroll
    for (int j = 0; j < NCOLS; ++j) acc[j] = 0.0f;
    if constexpr (TYPE == 12)
        q4k_row<NCOLS>(static_cast<const Q4KBlock*>(w), xb, n_in / 256, lane, acc);
    else
        q80_row<NCOLS>(static_cast<const Q80Block*>(w), xb, n_in / kQ8K, lane, acc);
    #pragma unroll
    for (int j = 0; j < NCOLS; ++j) acc[j] = sycl::reduce_over_group(sg, acc[j], sycl::plus<float>());
}

// ---- the scalar row-dot: Q5_0, and a Q4_K matrix whose pointer is not 16-byte aligned ----------------------------
//
// The correctness kernel that was native_mmvq: one 32-lane sub-group a (column, row), every element dequantized from
// its bytes.  It is the whole of the Q5_0 path until STORY-2B, and the safe path for a weight pointer the wide Q4_K
// kernel's 16-byte load of qs[] cannot take.  The arithmetic is the one STORY-1 verified token for token.

inline void scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (uint8_t) ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t) ((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

/// One weight element of a row, dequantized: Q5_0 (the format this leaves to the scalar path) and Q4_K (which takes
/// the scalar path only for a pointer that is not 16-byte aligned).
inline float wv_at(int ggml_type, const uint8_t* wr, int i) {
    if (ggml_type == 12) {
        const uint8_t* base = wr + (size_t) (i / 256) * 144;
        const float d = poly::from_half((uint16_t) (base[0] | (base[1] << 8)));
        const float dmin = poly::from_half((uint16_t) (base[2] | (base[3] << 8)));
        const int t = i % 256, j = t / 64, l = t % 32;
        const int is = 2 * j + ((t % 64) >= 32 ? 1 : 0);
        uint8_t sc, m;
        scale_min_k4(is, base + 4, &sc, &m);
        const uint8_t code = ((t % 64) < 32) ? (base[16 + j * 32 + l] & 0xF) : (base[16 + j * 32 + l] >> 4);
        return d * (float) sc * (float) code - dmin * (float) m;
    }
    const uint8_t* b = wr + (size_t) (i / 32) * 22;
    const float d = poly::from_half((uint16_t) (b[0] | (b[1] << 8)));
    uint32_t qh;
    std::memcpy(&qh, b + 2, 4);
    const int j = i % 16, hi = (i % 32) >= 16;
    const uint8_t xh = hi ? (uint8_t) ((qh >> (j + 12)) & 0x10) : (uint8_t) (((qh >> j) << 4) & 0x10);
    const int code = (hi ? (b[6 + j] >> 4) : (b[6 + j] & 0xF)) | xh;
    return (float) (code - 16) * d;
}

/// One row of the scalar path, the sub-group's sum.  Same element order as the kernel that was here.
inline float scalar_row(int ggml_type, const uint8_t* wr, const uint8_t* xq, int n_in, int lane,
                        const sycl::sub_group& sg) {
    float acc = 0.0f;
    for (int i = lane; i < n_in; i += kSG) {
        const uint8_t* xb = xq + (size_t) (i / 32) * 36;
        const float xv = (float) (int8_t) xb[4 + i % 32] * poly::from_half((uint16_t) (xb[0] | (xb[1] << 8)));
        acc += wv_at(ggml_type, wr, i) * xv;
    }
    return sycl::reduce_over_group(sg, acc, sycl::plus<float>());
}

// ---- launches -------------------------------------------------------------------------------------------------

/// One launch of the vectorized row-dot: n_out rows, NCOLS activation columns, 4 rows a work-group.
template <int TYPE, int NCOLS>
void launch_rows(sycl::queue& q, const uint8_t* w, const uint8_t* x, float* y, int n_in, int n_out,
                 size_t row_bytes) {
    const size_t wgs = ((size_t) n_out + 3) / 4;
    q.parallel_for(sycl::nd_range<1>(wgs * kWG, kWG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = (int) it.get_local_id(0) & (kSG - 1);
        const size_t row = (size_t) it.get_group(0) * 4 + (size_t) (it.get_local_id(0) >> 5);
        if (row >= (size_t) n_out) return;
        float acc[NCOLS];
        dot_row<TYPE, NCOLS>(w + row * row_bytes, x, n_in, lane, sg, acc);
        if (lane == 0) {
            #pragma unroll
            for (int j = 0; j < NCOLS; ++j) y[(size_t) j * n_out + row] = acc[j];
        }
    });
}

template <int TYPE>
void launch_cols(sycl::queue& q, const uint8_t* w, const uint8_t* x, float* y, int n_in, int n_out, int cols,
                 size_t row_bytes) {
    switch (cols) {
        case 1: launch_rows<TYPE, 1>(q, w, x, y, n_in, n_out, row_bytes); break;
        case 2: launch_rows<TYPE, 2>(q, w, x, y, n_in, n_out, row_bytes); break;
        case 3: launch_rows<TYPE, 3>(q, w, x, y, n_in, n_out, row_bytes); break;
        case 4: launch_rows<TYPE, 4>(q, w, x, y, n_in, n_out, row_bytes); break;
        case 5: launch_rows<TYPE, 5>(q, w, x, y, n_in, n_out, row_bytes); break;
        case 6: launch_rows<TYPE, 6>(q, w, x, y, n_in, n_out, row_bytes); break;
        case 7: launch_rows<TYPE, 7>(q, w, x, y, n_in, n_out, row_bytes); break;
        default: launch_rows<TYPE, 8>(q, w, x, y, n_in, n_out, row_bytes); break;
    }
}

/// One launch over count matrices of one format and shape, each on an activation column of its own into its own y.
/// The descriptor is copied into the kernel by value: a captured host pointer is gone when this frame is (gotcha #8).
template <int TYPE>
void launch_slots(sycl::queue& q, MmvqSlots slots, int count, int n_in, int n_out, size_t row_bytes) {
    const size_t total = (size_t) count * (size_t) n_out;
    const size_t wgs = (total + 3) / 4;
    q.parallel_for(sycl::nd_range<1>(wgs * kWG, kWG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = (int) it.get_local_id(0) & (kSG - 1);
        const size_t flat = (size_t) it.get_group(0) * 4 + (size_t) (it.get_local_id(0) >> 5);
        if (flat >= total) return;
        const int slot = (int) (flat / (size_t) n_out), row = (int) (flat % (size_t) n_out);
        float acc[1];
        dot_row<TYPE, 1>(static_cast<const uint8_t*>(slots.w[slot]) + (size_t) row * row_bytes, slots.x[slot], n_in,
                         lane, sg, acc);
        if (lane == 0) slots.y[slot][row] = acc[0];
    });
}

void launch_scalar(int ggml_type, sycl::queue& q, const uint8_t* w, const uint8_t* x, float* y, int n_in, int n_out,
                   int ncols, size_t row_bytes) {
    q.parallel_for(sycl::nd_range<1>((size_t) n_out * (size_t) ncols * kSG, kSG),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                       const sycl::sub_group sg = it.get_sub_group();
                       const int lane = (int) it.get_local_id(0);
                       const size_t flat = it.get_global_id(0) / kSG;
                       const int col = (int) (flat / (size_t) n_out), row = (int) (flat % (size_t) n_out);
                       const float acc = scalar_row(ggml_type, w + (size_t) row * row_bytes,
                                                    x + (size_t) col * (size_t) (n_in / kQ8K) * 36, n_in, lane, sg);
                       if (lane == 0) y[(size_t) col * n_out + row] = acc;
                   });
}

void launch_scalar_slots(int ggml_type, sycl::queue& q, MmvqSlots slots, int count, int n_in, int n_out,
                         size_t row_bytes) {
    q.parallel_for(sycl::nd_range<1>((size_t) count * (size_t) n_out * kSG, kSG),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                       const sycl::sub_group sg = it.get_sub_group();
                       const int lane = (int) it.get_local_id(0);
                       const size_t flat = it.get_global_id(0) / kSG;
                       const int slot = (int) (flat / (size_t) n_out), row = (int) (flat % (size_t) n_out);
                       const float acc = scalar_row(ggml_type,
                                                    static_cast<const uint8_t*>(slots.w[slot]) +
                                                        (size_t) row * row_bytes,
                                                    static_cast<const uint8_t*>(slots.x[slot]), n_in, lane, sg);
                       if (lane == 0) slots.y[slot][row] = acc;
                   });
}

/// The bytes a row of weights is, and the block width a format needs.  0 block_values: no kernel here for the type.
struct Shape {
    int block_values;
    int block_bytes;
};
Shape shape_of(int ggml_type) {
    switch (ggml_type) {
        case 12: return Shape{256, 144};   // Q4_K
        case 8: return Shape{32, 34};      // Q8_0
        case 6: return Shape{32, 22};      // Q5_0, the scalar kernel
        default: return Shape{0, 0};
    }
}

}  // namespace

// Q4_K and Q8_0 are the dp4a row-dots above; Q5_0 answers true with the scalar kernel, as it always has, because
// taking it away would take those experts off the card.  Q6_K, Q4_0, Q5_K and IQ4_NL come with STORY-2B.
bool native_mmvq_supported(int ggml_type) noexcept {
    return ggml_type == 12 || ggml_type == 8 || ggml_type == 6;
}

void native_mmvq(int ggml_type, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                 void* stream) {
    const Shape sh = shape_of(ggml_type);
    if (sh.block_values == 0)
        throw std::invalid_argument("SYCL native_mmvq: only Q4_K, Q8_0 and Q5_0 are ported");
    if (n_in <= 0 || n_in % sh.block_values != 0)
        throw std::invalid_argument("native_mmvq: n_in must be a whole number of blocks");
    if (n_out <= 0 || ncols < 1)
        throw std::invalid_argument("native_mmvq: n_out and ncols must be positive");
    const size_t row_bytes = (size_t) (n_in / sh.block_values) * (size_t) sh.block_bytes;
    const size_t col_bytes = (size_t) (n_in / kQ8K) * 36;
    auto* w8 = static_cast<const uint8_t*>(weights);
    auto* x8 = static_cast<const uint8_t*>(x_q8_1);
    sycl::queue& q = q_of(stream);
    // the wide Q4_K kernel reads qs[] in 16-byte loads: 144 is a multiple of 16, so a 16-byte aligned matrix keeps
    // every block aligned; anything else takes the scalar kernel, which reads bytes
    const bool wide = ggml_type != 12 || ((uintptr_t) weights % 16) == 0;
    // The wide Q4_K row-dot keeps the decoded Q4KW (two int4 nibble sets and four scale products) plus one float
    // accumulator per column in registers: at 8 columns it spills and each column costs more than it does on its own
    // (measured on a B580 through this entry point, 2304x16384: 8.8 GB/s at 8 columns against 239 GB/s at 1, so the
    // wide kernel was no faster than the scalar row-dot it replaced).  Q8_0's row-dot keeps two int32 and a float per
    // lane, so 8 columns fit and stay at 158-340 GB/s.  Chunk Q4_K at 4, Q8_0 at 8.
    const int chunk = ggml_type == 12 ? 4 : 8;
    for (int at = 0; at < ncols; at += chunk) {   // a launch takes up to `chunk` columns, each as it would alone
        const int cols = std::min(chunk, ncols - at);
        const uint8_t* x = x8 + (size_t) at * col_bytes;
        float* yy = y + (size_t) at * (size_t) n_out;
        if (ggml_type == 12 && wide) launch_cols<12>(q, w8, x, yy, n_in, n_out, cols, row_bytes);
        else if (ggml_type == 8) launch_cols<8>(q, w8, x, yy, n_in, n_out, cols, row_bytes);
        else launch_scalar(ggml_type, q, w8, x, yy, n_in, n_out, cols, row_bytes);
    }
}

bool native_mmvq_slots(int ggml_type, const MmvqSlots& slots, int count, int n_in, int n_out, void* stream) {
    const Shape sh = shape_of(ggml_type);
    if (sh.block_values == 0) return false;
    if (count < 1 || count > kMmvqSlotsMax || n_out <= 0 || n_in <= 0 || n_in % sh.block_values != 0) return false;
    const size_t row_bytes = (size_t) (n_in / sh.block_values) * (size_t) sh.block_bytes;
    sycl::queue& q = q_of(stream);
    bool wide = ggml_type != 12;
    for (int i = 0; i < count && wide; ++i) wide = ((uintptr_t) slots.w[i] % 16) == 0;
    if (ggml_type == 12 && wide) launch_slots<12>(q, slots, count, n_in, n_out, row_bytes);
    else if (ggml_type == 8) launch_slots<8>(q, slots, count, n_in, n_out, row_bytes);
    else launch_scalar_slots(ggml_type, q, slots, count, n_in, n_out, row_bytes);
    return true;
}

}  // namespace strata::kernels
