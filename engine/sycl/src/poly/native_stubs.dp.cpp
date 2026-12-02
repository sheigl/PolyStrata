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

// The MMVQ kernels themselves are in native_mmvq_poly.dp.cpp (Q4_K and Q8_0 on dp4a, Q5_0 on the scalar row-dot),
// which is what native_mmvq, native_mmvq_slots and native_mmvq_supported are defined in.  What is left here is the
// answers for the launches this build has no kernel for, so the host falls back to launching them one by one.
namespace strata::kernels {
namespace {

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
bool native_mmvq_slots_wide() { return false; }

// the int8 IQ prompt path is CUDA/HIP only: these only set a switch, so leaving it off is the honest answer
void gemm_iq_i8_turing(bool) {}
void gemm_iq_i8_allow(int, bool) {}

bool native_mmvq_mixed_fits(const int*, const NativeMmvqMany&, int) { return false; }

// native_mmvq, native_mmvq_slots and native_mmvq_supported are in native_mmvq_poly.dp.cpp: Q4_K and Q8_0 read the
// weights in vector loads and dot them with dp4a, Q5_0 keeps the scalar row-dot that was here, byte for byte the
// same arithmetic.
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
