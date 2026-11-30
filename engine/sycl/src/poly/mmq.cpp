// sycl/src/poly/mmq.cpp - strata::poly::Mmq on SYCL, as far as it is ported: the questions answer the way a backend
// without llama.cpp's MMQ tiles must (fits() no, int8() no, reads_by_index() no), and the calls that would multiply
// say what is missing.  The engine reads fits() before it plans a prompt through this path, so a SYCL run keeps to
// the kernels it has instead of computing a product another way.
//
// When the MMQ tiles are ported, mul()/quantize() move into a .dp.cpp beside the kernels and the questions answer
// from the types the tiles take.
#include "mmq.hpp"

#include <stdexcept>
#include <string>

namespace strata::poly {
namespace {

[[noreturn]] void unported(const char* what) {
    throw std::runtime_error(std::string("SYCL has no ") + what + " yet");
}

}  // namespace

Mmq::Mmq() = default;
Mmq::~Mmq() = default;

bool Mmq::fits(int, int64_t, int64_t) { return false; }

size_t Mmq::q8_bytes(int64_t rows, int64_t cols) {
    // a q8_1 row: 32 values to a block of 2 halves (d, s) and 32 int8 codes
    return (size_t) rows * (size_t) ((cols + 31) / 32) * 34;
}

bool Mmq::half_sums(int) { return false; }
bool Mmq::split_exact(int, int64_t) { return true; }
bool Mmq::reads_by_index(int, int64_t) { return false; }
bool Mmq::int8(int, int64_t) { return false; }

void Mmq::quantize(const float*, const int32_t*, void*, int, int64_t, int64_t, int64_t, void*) { unported("Mmq::quantize"); }

void Mmq::mul(const void*, int, int64_t, int64_t, size_t, int, const void*, const int32_t*, const int32_t*, int64_t,
              int64_t, float*, int64_t, void*, const int32_t*) {
    unported("Mmq::mul");
}

void Mmq::mul_at(const void*, const int64_t*, int, int64_t, int64_t, int, const void*, const int32_t*, const int32_t*,
                 int64_t, int64_t, float*, int64_t, void*, const int32_t*) {
    unported("Mmq::mul_at");
}

Mmq::Work Mmq::work(int, int64_t, int64_t, int64_t, bool, int64_t) { return Work{}; }

void Mmq::give(float*, size_t, void*, size_t, void*) {}

}  // namespace strata::poly
