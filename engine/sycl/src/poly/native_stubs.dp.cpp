// sycl/src/poly/native_stubs.dp.cpp - the strata::kernels MMQ / q8_1 fast path, as far as SYCL has it.
//
// The poly host reaches these through Mmq and the expert-cache warm path.  None of them is ported yet, so the ones
// that answer a question answer "not supported" (the host then keeps to its own path, or says what is missing) and the
// ones that would compute throw, as metal/src/poly/unported.cpp does.  native_q8_1_bytes and native_quantize_q8_1 moved to native_q8_1.dp.cpp when that block was ported.
#include "poly/q8_1_blocks.hpp"   // from_half, put_ds
#include "poly/stream.hpp"           // gpu::queue_for
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/pdl.hpp"

#include <stdexcept>
#include <string>

namespace strata::kernels {
namespace {
inline void scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (uint8_t) ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t) ((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}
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
    if (ggml_type == 8) {
        const uint8_t* b = wr + (size_t) (i / 32) * 34;
        return (float) (int8_t) b[2 + i % 32] * poly::from_half((uint16_t) (b[0] | (b[1] << 8)));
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

[[noreturn]] void unported(const char* what) {
    throw std::runtime_error(std::string("SYCL has no ") + what + " yet");
}

}  // namespace

bool& pdl_scope() {
    static bool off = false;   // programmatic dependent launch is a CUDA 12.0 feature; nothing to scope here
    return off;
}
bool native_mmvq_ids(int ggml_type, const MmvqIds& ids, int count, int n_in, int n_out, void* stream) {
    return false;   // no fused/multi-slot launch here: the caller falls back to per-matrix native_mmvq
}
void native_mmvq_ids_group(const int32_t* ids, int count, void* group_buf, void* stream) { unported("native_mmvq_ids_group"); }
bool native_mmvq_ids_supported(int ggml_type) { return false; }
void native_mmvq_many(int ggml_type, const NativeMmvqMany& m, int n_in, void* stream) { unported("native_mmvq_many"); }
bool native_mmvq_many_fits(int ggml_type, const NativeMmvqMany& m, int n_in) { return false; }
bool native_mmvq_mixed(const int* types, const NativeMmvqMany& m, int n_in, void* stream) {
    return false;   // no fused/multi-slot launch here: the caller falls back to per-matrix native_mmvq
}
bool native_mmvq_mixed_rows(const int* types, const NativeMmvqMany& m, int n_in, int ncols, void* stream) {
    return false;   // no fused/multi-slot launch here: the caller falls back to per-matrix native_mmvq
}
bool native_mmvq_mixed_rows_fits(const int* types, const NativeMmvqMany& m, int n_in, int ncols) { return false; }
bool native_mmvq_slots(int ggml_type, const MmvqSlots& slots, int count, int n_in, int n_out, void* stream) {
    // count matrices of one format and shape, each on its own q8_1 column into its own y, in one launch: the dense
    // expert path issues 8 to 32 of these a layer, and a launch costs the calling thread more than a small product
    // costs the card.
    int block_values = 0, block_bytes = 0;
    switch (ggml_type) {
        case 12: block_values = 256; block_bytes = 144; break;   // Q4_K
        case 8:  block_values = 32;  block_bytes = 34;  break;   // Q8_0
        case 6:  block_values = 32;  block_bytes = 22;  break;   // Q5_0
        default: return false;
    }
    if (count < 1 || count > kMmvqSlotsMax || n_out <= 0 || n_in % block_values != 0) return false;
    const size_t row_bytes = (size_t) (n_in / block_values) * block_bytes;
    sycl::queue& q = gpu::queue_for(stream);
    q.parallel_for(sycl::nd_range<1>((size_t) count * (size_t) n_out * 32, 32), [=](sycl::nd_item<1> it) {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = (int) it.get_local_id(0);
        const int flat = (int) (it.get_global_id(0) / 32);
        const int slot = flat / n_out, row = flat % n_out;
        const uint8_t* wr = static_cast<const uint8_t*>(slots.w[slot]) + (size_t) row * row_bytes;
        const uint8_t* x8 = static_cast<const uint8_t*>(slots.x[slot]);
        float acc = 0.0f;
        for (int i = lane; i < n_in; i += 32) {
            const uint8_t* xb = x8 + (size_t) (i / 32) * 36;
            const float xv = (float) (int8_t) xb[4 + i % 32] * poly::from_half((uint16_t) (xb[0] | (xb[1] << 8)));
            acc += wv_at(ggml_type, wr, i) * xv;
        }
        acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
        if (lane == 0) slots.y[slot][row] = acc;
    });
    return true;
}
bool native_mmvq_slots_wide() { return false; }

// the int8 IQ prompt path is CUDA/HIP only: these only set a switch, so leaving it off is the honest answer
void gemm_iq_i8_turing(bool) {}
void gemm_iq_i8_allow(int, bool) {}

bool native_mmvq_mixed_fits(const int*, const NativeMmvqMany&, int) { return false; }




// ---- native_mmvq for Q4_K (ggml type 12), the type this model's routed experts are in
//
// llama.cpp's dequantize_row_q4_K, element by element: a super-block is 256 values in 144 bytes - (d, dmin) as
// halves, 12 scale/min bytes, 128 code bytes - and a value is d * sc * code - dmin * m, with sc and m from
// get_scale_min_k4()'s split-nibble packing.  A q8_1 activation block is 32 codes and its own scale.
//
// One work-group of 32 is one (column, row): the row's n_in weights against a column's activations, summed in the
// sub-group.  Not fast - this is the correctness kernel that lets the expert cache fill at all - but it is the piece
// fill_expert_cache() gates on.
namespace {



// One weight element of a row, dequantized: the three types this model's experts use.
}  // namespace

void native_mmvq(int ggml_type, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                 void* stream) {
    // the three types this model's routed experts use: gate/up in Q4_K, down in Q8_0 or Q5_0
    int block_values = 0, block_bytes = 0;
    switch (ggml_type) {
        case 12: block_values = 256; block_bytes = 144; break;   // Q4_K super-block
        case 8:  block_values = 32;  block_bytes = 34;  break;   // Q8_0
        case 6:  block_values = 32;  block_bytes = 22;  break;   // Q5_0
        default:
            throw std::invalid_argument("SYCL native_mmvq: only Q4_K, Q8_0 and Q5_0 are ported");
    }
    if (n_in % block_values != 0 || n_out <= 0 || ncols < 1)
        throw std::invalid_argument("native_mmvq: n_in must be a whole number of blocks");
    const int nblocks = n_in / block_values, qblocks = n_in / 32;
    const size_t row_bytes = (size_t) nblocks * block_bytes;
    auto* w8 = static_cast<const uint8_t*>(weights);
    auto* x8 = static_cast<const uint8_t*>(x_q8_1);
    sycl::queue& q = gpu::queue_for(stream);
    q.parallel_for(sycl::nd_range<1>((size_t) n_out * (size_t) ncols * 32, 32), [=](sycl::nd_item<1> it) {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = (int) it.get_local_id(0);
        const int flat = (int) (it.get_global_id(0) / 32);
        const int col = flat / n_out, row = flat % n_out;
        const uint8_t* xq = x8 + (size_t) col * (size_t) qblocks * 36;
        const uint8_t* wr = w8 + (size_t) row * row_bytes;
        float acc = 0.0f;
        for (int i = lane; i < n_in; i += 32) {
            float wv = 0.0f;
            if (ggml_type == 12) {
                const uint8_t* base = wr + (size_t) (i / 256) * 144;
                const float d = poly::from_half((uint16_t) (base[0] | (base[1] << 8)));
                const float dmin = poly::from_half((uint16_t) (base[2] | (base[3] << 8)));
                const int t = i % 256, j = t / 64, l = t % 32;
                const int is = 2 * j + ((t % 64) >= 32 ? 1 : 0);
                uint8_t sc, m;
                scale_min_k4(is, base + 4, &sc, &m);
                const uint8_t code = ((t % 64) < 32) ? (base[16 + j * 32 + l] & 0xF) : (base[16 + j * 32 + l] >> 4);
                wv = d * (float) sc * (float) code - dmin * (float) m;
            } else if (ggml_type == 8) {
                const uint8_t* b = wr + (size_t) (i / 32) * 34;
                wv = (float) (int8_t) b[2 + i % 32] * poly::from_half((uint16_t) (b[0] | (b[1] << 8)));
            } else {
                const uint8_t* b = wr + (size_t) (i / 32) * 22;
                const float d = poly::from_half((uint16_t) (b[0] | (b[1] << 8)));
                uint32_t qh;
                std::memcpy(&qh, b + 2, 4);
                const int j = i % 16, hi = (i % 32) >= 16;
                const uint8_t xh = hi ? (uint8_t) ((qh >> (j + 12)) & 0x10) : (uint8_t) (((qh >> j) << 4) & 0x10);
                const int code = (hi ? (b[6 + j] >> 4) : (b[6 + j] & 0xF)) | xh;
                wv = (float) (code - 16) * d;
            }
            const uint8_t* xb = xq + (size_t) (i / 32) * 36;
            const float xv = (float) (int8_t) xb[4 + i % 32] * poly::from_half((uint16_t) (xb[0] | (xb[1] << 8)));
            acc += wv * xv;
        }
        acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
        if (lane == 0) y[(size_t) col * n_out + row] = acc;
    });
}

bool native_mmvq_supported(int ggml_type) noexcept {
    return ggml_type == 12 || ggml_type == 8 || ggml_type == 6;   // Q4_K, Q8_0, Q5_0: this file's expert types
}
#ifndef STRATA_POLY_SYCL_MMVQ
void native_swiglu_quantize_q8_1(const float* gate, const float* up, void* x_q8_1, int n_in, int ncols, void* stream) {
    unported("native_swiglu_quantize_q8_1");
}
#endif

// native_mmvq_pair is defined to be bitwise the two separate calls in one launch; two launches give the same bits.  It
// is not in the strata kernel library (its declaration there has no n_out2), so the poly build carries it.
bool native_mmvq_pair(int ggml_type, const void* w1, const void* w2, const void* x_q8_1, float* y1, float* y2,
                      int n_in, int n_out, int ncols, void* stream, int n_out2) {
    if (ggml_type != 8 || ncols < 2 || ncols > 8) return false;   // Q8_0, 2 to 8 columns
    if (n_out2 <= 0) n_out2 = n_out;
    native_mmvq(ggml_type, w1, x_q8_1, y1, n_in, n_out, ncols, stream);
    native_mmvq(ggml_type, w2, x_q8_1, y2, n_in, n_out2, ncols, stream);
    return true;
}

}  // namespace strata::kernels
