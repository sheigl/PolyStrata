// expert_cpu.hpp - routed experts computed on the CPU from the host preload.
//
// This is the CPU half of the hot/cold expert tier: the resident experts stay in the layer's device cache, and the
// experts the router picks that are not resident are read from the host preload and computed here, so no expert
// weight crosses PCIe for the token that misses.  The kernels decode the GGUF blocks (Q4_K/Q5_0/Q8_0/Q6_K and F32)
// with the formulas of the Vulkan matvec shaders and ggml's dequantizers, apply tanh-GELU, and return each miss's
// n_embd output.  The model combines those outputs with the GPU hits inside moe_sum, in the pick list's original
// order, so the arithmetic order of the weighted sum is the one the all-GPU path uses.
//
// The CPU path never reads or writes the device: its rows come from Mat::row_ptr (the --expert-ram host preload), and
// a miss never fills, evicts or copies into a cache slot.  That is the host-preload/device-buffer invariant the model
// documents at its stage_experts_cpu().
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace strata::vk {

enum class CpuExpertType { F32, Q8_0, Q5_0, Q4_K, Q6_K };

// One expert's host slices: gate/up rows back to back (2 * e_ff rows), then the down rows (n_embd rows).
struct CpuExpertRows {
    const uint8_t* gate_up = nullptr;
    const uint8_t* down = nullptr;
};

// A bounded pool of std::thread workers: one call runs fn(0..n-1) on the workers and the calling thread, and returns
// when every task is done.  A call from inside a task runs its work on the calling thread.  The pool is the same shape
// as the reference engine's Workers (engine/src/poly/cpu_experts.hpp) but has none of that engine's state.
class CpuExpertPool {
public:
    explicit CpuExpertPool(int threads);
    ~CpuExpertPool();
    CpuExpertPool(const CpuExpertPool&) = delete;
    CpuExpertPool& operator=(const CpuExpertPool&) = delete;

    void run(int n, const std::function<void(int)>& fn);
    int threads() const { return static_cast<int>(workers_.size()) + 1; }

private:
    void worker();

    std::vector<std::thread> workers_;
    std::mutex mutex_;
    std::condition_variable wake_;
    std::function<void(int)> fn_;
    int n_ = 0;
    int active_ = 0;
    std::atomic<int> next_{0};
    uint64_t generation_ = 0;
    bool stop_ = false;
};

// The bytes of one row of `type` with k values: 4k for F32, 34 a 32-value block for Q8_0, 22 a block for Q5_0,
// 144 a 256-value super-block for Q4_K and 210 for Q6_K.
uint64_t cpu_expert_row_bytes(CpuExpertType type, uint32_t k);

// One weight row of GGUF blocks against one activation row: the product the Vulkan matvec computes, in float.
float cpu_expert_dot(CpuExpertType type, const uint8_t* row, const float* x, uint32_t k);

// Four weight rows (`row_bytes` apart) against one activation row.  The four rows share one pass over x.
void cpu_expert_dot4(CpuExpertType type, const uint8_t* row, uint64_t row_bytes, const float* x, uint32_t k,
                     float out[4]);

// One weight row against up to four activation rows, `x_stride` floats apart: out[r] is the one-row product for row r.
// The weight row is decoded once, so an expert's group of compact rows reads each of its weight rows once instead of
// once a row.  The AVX-512 path accumulates in 16 lanes, so its values are within a few ulp of the scalar path's, not
// bit-equal; the scalar functions below are the fallback and the test's comparison.
void cpu_expert_dot_row(CpuExpertType type, const uint8_t* row, const float* x, uint32_t x_stride, uint32_t rows,
                        uint32_t k, float out[4]);

// The scalar fallback, callable directly for the SIMD-vs-scalar tests and the microbenchmark.  The normal functions
// above dispatch to AVX-512 when the CPU has it and to these otherwise.
float cpu_expert_dot_scalar(CpuExpertType type, const uint8_t* row, const float* x, uint32_t k);
void cpu_expert_dot4_scalar(CpuExpertType type, const uint8_t* row, uint64_t row_bytes, const float* x, uint32_t k,
                            float out[4]);
void cpu_expert_dot_row_scalar(CpuExpertType type, const uint8_t* row, const float* x, uint32_t x_stride,
                               uint32_t rows, uint32_t k, float out[4]);

// One expert's several activation rows, for the batched prompt's compact rows: `rows` rows of x at `x_stride`
// (floats between rows) through the same gate/up, tanh-GELU and down, each row's n_embd values written at `out_stride`.
// A task is one expert, so its four-row products run while its weights are hot in cache; the pool's workers run the
// experts.  This is the batched counterpart of cpu_expert_misses(), which is one x row against several experts.
struct CpuExpertBatch {
    CpuExpertRows weights;
    const float* x = nullptr;    // the first activation row
    float* out = nullptr;        // the first output row
    uint32_t rows = 0;
    uint32_t x_stride = 0;       // floats between x rows
    uint32_t out_stride = 0;     // floats between output rows
};

// For each entry in `experts`, computes all of its rows.  Throws on a bad shape, a null pointer for a non-empty row
// set, or a stride narrower than the row.  The call waits for its workers.
void cpu_expert_batch(CpuExpertPool& pool, CpuExpertType gu_type, CpuExpertType down_type, uint32_t n_embd,
                      uint32_t e_ff, const std::vector<CpuExpertBatch>& experts);

// For each miss, in miss order: gate and up against x, tanh-GELU, then down against the activation, giving n_embd
// values a miss.  `out` is resized to misses.size() * n_embd.  The pool's workers run the rows and the call waits for
// them; the caller keeps the miss order, which is the top-k order moe_sum then uses.
void cpu_expert_misses(CpuExpertPool& pool, CpuExpertType gu_type, CpuExpertType down_type, uint32_t n_embd,
                       uint32_t e_ff, const float* x, const std::vector<CpuExpertRows>& misses,
                       std::vector<float>& out);

}  // namespace strata::vk
