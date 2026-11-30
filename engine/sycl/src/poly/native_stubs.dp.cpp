// sycl/src/poly/native_stubs.dp.cpp - the strata::kernels MMQ / q8_1 fast path, as far as SYCL has it.
//
// The poly host reaches these through Mmq and the expert-cache warm path.  None of them is ported yet, so the ones
// that answer a question answer "not supported" (the host then keeps to its own path, or says what is missing) and the
// ones that would compute throw, as metal/src/poly/unported.cpp does.  native_q8_1_bytes is arithmetic, not a kernel:
// it is the size of a q8_1 block row, 32 values to a block of 2 halves (d, s) and 32 int8 codes.
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/pdl.hpp"

#include <stdexcept>
#include <string>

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
void native_add_rms_norm_q8_1(float* x, const float* add, const float* w, float* y, void* y_q8_1, int n, int rows, float eps, int threads, void* stream) { unported("native_add_rms_norm_q8_1"); }
void native_mmvq(int ggml_type, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) { unported("native_mmvq"); }
bool native_mmvq_ids(int ggml_type, const MmvqIds& ids, int count, int n_in, int n_out, void* stream) { unported("native_mmvq_ids"); }
void native_mmvq_ids_group(const int32_t* ids, int count, void* group_buf, void* stream) { unported("native_mmvq_ids_group"); }
bool native_mmvq_ids_supported(int ggml_type) { return false; }
void native_mmvq_many(int ggml_type, const NativeMmvqMany& m, int n_in, void* stream) { unported("native_mmvq_many"); }
bool native_mmvq_many_fits(int ggml_type, const NativeMmvqMany& m, int n_in) { return false; }
bool native_mmvq_mixed(const int* types, const NativeMmvqMany& m, int n_in, void* stream) { unported("native_mmvq_mixed"); }
bool native_mmvq_mixed_rows(const int* types, const NativeMmvqMany& m, int n_in, int ncols, void* stream) { unported("native_mmvq_mixed_rows"); }
bool native_mmvq_mixed_rows_fits(const int* types, const NativeMmvqMany& m, int n_in, int ncols) { return false; }
bool native_mmvq_pair(int ggml_type, const void* w1, const void* w2, const void* x_q8_1, float* y1, float* y2, int n_in, int n_out, int ncols, void* stream, int n_out2) { unported("native_mmvq_pair"); }
bool native_mmvq_slots(int ggml_type, const MmvqSlots& slots, int count, int n_in, int n_out, void* stream) { unported("native_mmvq_slots"); }
bool native_mmvq_slots_wide() { return false; }
bool native_mmvq_supported(int ggml_type) noexcept { (void) ggml_type; return false; }
void native_quantize_q8_1(const float* x, void* x_q8_1, int n_in, int ncols, void* stream) { unported("native_quantize_q8_1"); }
void native_quantize_q8_1_many(const float* const* x, void* const* x_q8_1, int count, int n_in, void* stream) { unported("native_quantize_q8_1_many"); }
void native_swiglu_quantize_q8_1(const float* gate, const float* up, void* x_q8_1, int n_in, int ncols, void* stream) { unported("native_swiglu_quantize_q8_1"); }

// the int8 IQ prompt path is CUDA/HIP only: these only set a switch, so leaving it off is the honest answer
void gemm_iq_i8_turing(bool) {}
void gemm_iq_i8_allow(int, bool) {}

bool native_mmvq_mixed_fits(const int*, const NativeMmvqMany&, int) { return false; }

std::size_t native_q8_1_bytes(int n_in, int ncols) {
    return (std::size_t) (n_in / 32) * 34 * (ncols > 0 ? ncols : 1);
}

}  // namespace strata::kernels
