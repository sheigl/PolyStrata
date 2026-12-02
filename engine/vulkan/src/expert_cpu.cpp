// expert_cpu.cpp - see expert_cpu.hpp.  The block decoders follow the GGUF format and the Vulkan matvec shaders:
// Q8_0 34 bytes/32 values, Q5_0 22 bytes/32, Q4_K 144 bytes/256, Q6_K 210 bytes/256, F32 4 bytes/value.
#include "expert_cpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

namespace strata::vk {
namespace {

// True on a thread that is running the pool's tasks: a nested run() then does its work there instead of overwriting the
// active run's fn_, n_ and next_.
thread_local bool in_task = false;

struct TaskScope {
    TaskScope() { in_task = true; }
    ~TaskScope() { in_task = false; }
};

float half_to_float(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 127 - 15 + 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x3FFu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

void q4_k_scale_min(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = static_cast<uint8_t>((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

// One, four or eight rows against x.  Every row accumulates its terms in the same order whatever R is, so a
// four-row call gives exactly the bits of four one-row calls; cpu_expert_dot is the R == 1 instance.
template <int R>
void dot_rows(CpuExpertType type, const uint8_t* row, uint64_t row_bytes, const float* x, uint32_t k, float* out) {
    float sum[R];
    for (int r = 0; r < R; ++r) sum[r] = 0.0f;
    switch (type) {
        case CpuExpertType::F32: {
            const float* w[R];
            for (int r = 0; r < R; ++r) w[r] = reinterpret_cast<const float*>(row + static_cast<uint64_t>(r) * row_bytes);
            for (uint32_t i = 0; i < k; ++i) {
                for (int r = 0; r < R; ++r) sum[r] += w[r][i] * x[i];
            }
            break;
        }
        case CpuExpertType::Q8_0: {
            if (k % 32 != 0) throw std::runtime_error("Q8_0 expert row k is not a multiple of 32");
            for (uint32_t b = 0; b < k / 32; ++b) {
                float acc[R];
                for (int r = 0; r < R; ++r) acc[r] = 0.0f;
                for (int r = 0; r < R; ++r) {
                    const uint8_t* block = row + static_cast<uint64_t>(r) * row_bytes + static_cast<size_t>(b) * 34;
                    const float d = half_to_float(static_cast<uint16_t>(block[0] | (block[1] << 8)));
                    const int8_t* q = reinterpret_cast<const int8_t*>(block + 2);
                    for (int i = 0; i < 32; ++i) acc[r] += static_cast<float>(q[i]) * x[b * 32 + i];
                    sum[r] += d * acc[r];
                }
            }
            break;
        }
        case CpuExpertType::Q5_0: {
            if (k % 32 != 0) throw std::runtime_error("Q5_0 expert row k is not a multiple of 32");
            for (uint32_t b = 0; b < k / 32; ++b) {
                for (int r = 0; r < R; ++r) {
                    const uint8_t* block = row + static_cast<uint64_t>(r) * row_bytes + static_cast<size_t>(b) * 22;
                    const float d = half_to_float(static_cast<uint16_t>(block[0] | (block[1] << 8)));
                    uint32_t qh = 0;
                    std::memcpy(&qh, block + 2, sizeof(qh));
                    float acc = 0.0f;
                    for (int j = 0; j < 16; ++j) {
                        const int lo = static_cast<int>((block[6 + j] & 0xFu) | (((qh >> j) & 1u) << 4)) - 16;
                        const int hi = static_cast<int>((block[6 + j] >> 4) | (((qh >> (j + 16)) & 1u) << 4)) - 16;
                        acc += static_cast<float>(lo) * x[b * 32 + j];
                        acc += static_cast<float>(hi) * x[b * 32 + 16 + j];
                    }
                    sum[r] += d * acc;
                }
            }
            break;
        }
        case CpuExpertType::Q4_K: {
            if (k % 256 != 0) throw std::runtime_error("Q4_K expert row k is not a multiple of 256");
            for (uint32_t b = 0; b < k / 256; ++b) {
                const uint8_t* block[R];
                float d[R], dmin[R];
                for (int r = 0; r < R; ++r) {
                    block[r] = row + static_cast<uint64_t>(r) * row_bytes + static_cast<size_t>(b) * 144;
                    d[r] = half_to_float(static_cast<uint16_t>(block[r][0] | (block[r][1] << 8)));
                    dmin[r] = half_to_float(static_cast<uint16_t>(block[r][2] | (block[r][3] << 8)));
                }
                for (int j = 0; j < 8; ++j) {
                    uint8_t sc[R], mn[R];
                    for (int r = 0; r < R; ++r) q4_k_scale_min(j, block[r] + 4, sc[r], mn[r]);
                    const bool high = (j & 1) != 0;
                    for (int l = 0; l < 32; ++l) {
                        const float xv = x[b * 256 + j * 32 + l];
                        for (int r = 0; r < R; ++r) {
                            const uint8_t byte = block[r][16 + (j / 2) * 32 + l];
                            const int q = high ? (byte >> 4) : (byte & 0xF);
                            sum[r] += (d[r] * static_cast<float>(sc[r]) * static_cast<float>(q) -
                                       dmin[r] * static_cast<float>(mn[r])) *
                                      xv;
                        }
                    }
                }
            }
            break;
        }
        case CpuExpertType::Q6_K: {
            if (k % 256 != 0) throw std::runtime_error("Q6_K expert row k is not a multiple of 256");
            for (uint32_t b = 0; b < k / 256; ++b) {
                const uint8_t* block[R];
                const uint8_t* ql[R];
                const uint8_t* qh[R];
                const int8_t* sc[R];
                float d[R];
                for (int r = 0; r < R; ++r) {
                    block[r] = row + static_cast<uint64_t>(r) * row_bytes + static_cast<size_t>(b) * 210;
                    ql[r] = block[r];
                    qh[r] = block[r] + 128;
                    sc[r] = reinterpret_cast<const int8_t*>(block[r] + 192);
                    d[r] = half_to_float(static_cast<uint16_t>(block[r][208] | (block[r][209] << 8)));
                }
                for (int hf = 0; hf < 2; ++hf) {
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const uint32_t base = b * 256 + hf * 128;
                        for (int r = 0; r < R; ++r) {
                            const int q1 = static_cast<int>((ql[r][l] & 0xFu) | (((qh[r][l] >> 0) & 3u) << 4)) - 32;
                            const int q2 =
                                static_cast<int>((ql[r][l + 32] & 0xFu) | (((qh[r][l] >> 2) & 3u) << 4)) - 32;
                            const int q3 = static_cast<int>((ql[r][l] >> 4) | (((qh[r][l] >> 4) & 3u) << 4)) - 32;
                            const int q4 =
                                static_cast<int>((ql[r][l + 32] >> 4) | (((qh[r][l] >> 6) & 3u) << 4)) - 32;
                            sum[r] += d[r] * static_cast<float>(sc[r][is + 0]) * static_cast<float>(q1) * x[base + l];
                            sum[r] += d[r] * static_cast<float>(sc[r][is + 2]) * static_cast<float>(q2) *
                                      x[base + 32 + l];
                            sum[r] += d[r] * static_cast<float>(sc[r][is + 4]) * static_cast<float>(q3) *
                                      x[base + 64 + l];
                            sum[r] += d[r] * static_cast<float>(sc[r][is + 6]) * static_cast<float>(q4) *
                                      x[base + 96 + l];
                        }
                    }
                    for (int r = 0; r < R; ++r) {
                        ql[r] += 64;
                        qh[r] += 32;
                        sc[r] += 8;
                    }
                }
            }
            break;
        }
    }
    for (int r = 0; r < R; ++r) out[r] = sum[r];
}

float gelu_tanh(float g) {
    return 0.5f * g * (1.0f + std::tanh(0.7978845608028654f * (g + 0.044715f * g * g * g)));
}

}  // namespace

CpuExpertPool::CpuExpertPool(int threads) {
    threads = std::max(1, threads);
    workers_.reserve(static_cast<size_t>(threads - 1));
    for (int i = 1; i < threads; ++i) workers_.emplace_back([this] { worker(); });
}

CpuExpertPool::~CpuExpertPool() {
    {
        const std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
        ++generation_;
    }
    wake_.notify_all();
    for (auto& thread : workers_) thread.join();
}

void CpuExpertPool::worker() {
    uint64_t seen = 0;
    for (;;) {
        std::function<void(int)> fn;
        int n = 0;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            wake_.wait(lock, [&] { return stop_ || generation_ != seen; });
            if (stop_) return;
            seen = generation_;
            fn = fn_;
            n = n_;
        }
        for (;;) {
            const int i = next_.fetch_add(1, std::memory_order_relaxed);
            if (i >= n) break;
            {
                const TaskScope scope;
                fn(i);
            }
        }
        {
            const std::lock_guard<std::mutex> lock(mutex_);
            if (--active_ == 0) wake_.notify_all();
        }
    }
}

void CpuExpertPool::run(int n, const std::function<void(int)>& fn) {
    if (n <= 0) return;
    if (in_task || n == 1 || workers_.empty()) {
        // A one-task call, a pool of one, or a call from inside a task: the calling thread runs it, so a nested call
        // never overwrites the active run's fn_ and n_ under its workers.
        for (int i = 0; i < n; ++i) fn(i);
        return;
    }
    {
        const std::lock_guard<std::mutex> lock(mutex_);
        fn_ = fn;
        n_ = n;
        next_.store(0, std::memory_order_relaxed);
        active_ = static_cast<int>(workers_.size());
        ++generation_;
    }
    wake_.notify_all();
    int i = next_.fetch_add(1, std::memory_order_relaxed);
    while (i < n) {
        {
            const TaskScope scope;
            fn(i);
        }
        i = next_.fetch_add(1, std::memory_order_relaxed);
    }
    std::unique_lock<std::mutex> lock(mutex_);
    wake_.wait(lock, [&] { return active_ == 0; });
}

uint64_t cpu_expert_row_bytes(CpuExpertType type, uint32_t k) {
    switch (type) {
        case CpuExpertType::F32: return static_cast<uint64_t>(k) * 4;
        case CpuExpertType::Q8_0: return (k / 32) * 34ull;
        case CpuExpertType::Q5_0: return (k / 32) * 22ull;
        case CpuExpertType::Q4_K: return (k / 256) * 144ull;
        case CpuExpertType::Q6_K: return (k / 256) * 210ull;
    }
    return 0;
}

float cpu_expert_dot(CpuExpertType type, const uint8_t* row, const float* x, uint32_t k) {
    if (row == nullptr || x == nullptr) throw std::runtime_error("CPU expert dot has a null pointer");
    float out = 0.0f;
    dot_rows<1>(type, row, 0, x, k, &out);
    return out;
}

void cpu_expert_dot4(CpuExpertType type, const uint8_t* row, uint64_t row_bytes, const float* x, uint32_t k,
                     float out[4]) {
    if (row == nullptr || x == nullptr) throw std::runtime_error("CPU expert dot4 has a null pointer");
    if (row_bytes == 0) throw std::runtime_error("CPU expert dot4 has no row stride");
    dot_rows<4>(type, row, row_bytes, x, k, out);
}

void cpu_expert_misses(CpuExpertPool& pool, CpuExpertType gu_type, CpuExpertType down_type, uint32_t n_embd,
                       uint32_t e_ff, const float* x, const std::vector<CpuExpertRows>& misses,
                       std::vector<float>& out) {
    if (x == nullptr) throw std::runtime_error("CPU expert misses has no input");
    if (n_embd == 0 || e_ff == 0) throw std::runtime_error("CPU expert misses has an empty shape");
    if (n_embd % 4 != 0 || e_ff % 4 != 0) {
        throw std::runtime_error("CPU expert misses needs widths divisible by 4 for its four-row products");
    }
    for (size_t e = 0; e < misses.size(); ++e) {
        if (misses[e].gate_up == nullptr || misses[e].down == nullptr) {
            throw std::runtime_error("CPU expert miss " + std::to_string(e) + " has no host slice");
        }
    }
    const uint64_t gu_row = cpu_expert_row_bytes(gu_type, n_embd);
    const uint64_t down_row = cpu_expert_row_bytes(down_type, e_ff);
    const size_t count = misses.size();
    std::vector<float> act(count * static_cast<size_t>(e_ff));

    // Gate and up, four weight rows a task; the two products share one pass over x.  The activation is
    // tanh-GELU(gate) * up, the shader's geglu_mul.
    const uint32_t gu_tasks = (e_ff + 3) / 4;
    pool.run(static_cast<int>(count * gu_tasks), [&](int task) {
        const size_t e = static_cast<size_t>(task) / gu_tasks;
        const uint32_t row = 4u * (static_cast<uint32_t>(task) % gu_tasks);
        const uint32_t rows = std::min(4u, e_ff - row);
        const CpuExpertRows& slice = misses[e];
        const uint8_t* gate = slice.gate_up + static_cast<uint64_t>(row) * gu_row;
        const uint8_t* up = slice.gate_up + static_cast<uint64_t>(e_ff + row) * gu_row;
        float g[4], u[4];
        cpu_expert_dot4(gu_type, gate, gu_row, x, n_embd, g);
        cpu_expert_dot4(gu_type, up, gu_row, x, n_embd, u);
        for (uint32_t j = 0; j < rows; ++j) act[e * e_ff + row + j] = gelu_tanh(g[j]) * u[j];
    });

    // Down, four output rows a task, against its own expert's activation.
    out.assign(count * static_cast<size_t>(n_embd), 0.0f);
    const uint32_t down_tasks = n_embd / 4;
    pool.run(static_cast<int>(count * down_tasks), [&](int task) {
        const size_t e = static_cast<size_t>(task) / down_tasks;
        const uint32_t row = 4u * (static_cast<uint32_t>(task) % down_tasks);
        const uint8_t* down = misses[e].down + static_cast<uint64_t>(row) * down_row;
        float y[4];
        cpu_expert_dot4(down_type, down, down_row, act.data() + e * e_ff, e_ff, y);
        for (uint32_t j = 0; j < 4; ++j) out[e * n_embd + row + j] = y[j];
    });
}

}  // namespace strata::vk
