// gguf_real_test.cpp - a real tensor from a GGUF, on the card, against the same arithmetic on the CPU.
//
//   strata_vulkan_real_test --model /path/to/model.gguf [--tensor blk.0.attn_q.weight] [--device N]
//
// The GGUF reader reads the file's metadata and the tensor's bytes; the Q8_0 or Q4_K shader computes every row;
// the CPU decodes the same blocks with ggml's rules and compares.  It also runs the RMS norm on the model's
// output norm, when the file has one.  A model file is needed, so this is run by hand, like the engine's own
// model tests; it is not part of ctest.
#include "gguf.hpp"
#include "runtime.hpp"

#include "matvec_nvfp4.h"
#include "matvec_q4_k.h"
#include "matvec_q6_k.h"
#include "matvec_q5_0.h"
#include "matvec_q8_0.h"
#include "rms_norm.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {

using strata::vk::Buffer;
using strata::vk::Device;
using strata::vk::gguf::File;
using strata::vk::gguf::Tensor;
using strata::vk::gguf::Type;

float h2f(uint16_t half) {
    const uint32_t sign = (static_cast<uint32_t>(half) & 0x8000u) << 16;
    uint32_t exp = (half >> 10) & 0x1Fu;
    uint32_t mant = half & 0x3FFu;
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

struct Q8Block {
    uint16_t d;
    int8_t qs[32];
};
static_assert(sizeof(Q8Block) == 34);

struct Q4KBlock {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};
static_assert(sizeof(Q4KBlock) == 144);

void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = static_cast<uint8_t>((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

double q8_row_dot(const uint8_t* row, const float* x, uint32_t k) {
    double dot = 0.0;
    for (uint32_t b = 0; b < k / 32; ++b) {
        Q8Block block;
        std::memcpy(&block, row + b * sizeof(Q8Block), sizeof(block));
        const double d = h2f(block.d);
        for (int i = 0; i < 32; ++i) {
            dot += d * static_cast<double>(block.qs[i]) * static_cast<double>(x[b * 32 + i]);
        }
    }
    return dot;
}

double q6_k_row_dot(const uint8_t* row, const float* x, uint32_t k) {
    double sum = 0.0;
    for (uint32_t b = 0; b < k / 256; ++b) {
        const uint8_t* block = row + static_cast<size_t>(b) * 210;
        const uint8_t* ql = block;
        const uint8_t* qh = block + 128;
        const int8_t* sc = reinterpret_cast<const int8_t*>(block + 192);
        const double d = h2f(static_cast<uint16_t>(block[208] | (block[209] << 8)));
        for (int hf = 0; hf < 2; ++hf) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int q1 = static_cast<int>((ql[l] & 0xFu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                const int q2 = static_cast<int>((ql[l + 32] & 0xFu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                const int q3 = static_cast<int>((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
                const int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
                const uint32_t base = b * 256 + hf * 128;
                sum += d * sc[is + 0] * q1 * static_cast<double>(x[base + l]);
                sum += d * sc[is + 2] * q2 * static_cast<double>(x[base + 32 + l]);
                sum += d * sc[is + 4] * q3 * static_cast<double>(x[base + 64 + l]);
                sum += d * sc[is + 6] * q4 * static_cast<double>(x[base + 96 + l]);
            }
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
    return sum;
}

double q5_0_row_dot(const uint8_t* row, const float* x, uint32_t k) {
    double sum = 0.0;
    for (uint32_t b = 0; b < k / 32; ++b) {
        const uint8_t* block = row + static_cast<size_t>(b) * 22;
        const double d = h2f(static_cast<uint16_t>(block[0] | (block[1] << 8)));
        uint32_t qh = 0;
        std::memcpy(&qh, block + 2, sizeof(qh));
        for (int j = 0; j < 16; ++j) {
            const int x0 = static_cast<int>((block[6 + j] & 0xFu) | (((qh >> j) & 1u) << 4)) - 16;
            const int x1 = static_cast<int>((block[6 + j] >> 4) | (((qh >> (j + 16)) & 1u) << 4)) - 16;
            sum += d * x0 * static_cast<double>(x[b * 32 + j]);
            sum += d * x1 * static_cast<double>(x[b * 32 + 16 + j]);
        }
    }
    return sum;
}

double q4k_row_dot(const uint8_t* row, const float* x, uint32_t k) {
    double dot = 0.0;
    for (uint32_t b = 0; b < k / 256; ++b) {
        Q4KBlock block;
        std::memcpy(&block, row + b * sizeof(Q4KBlock), sizeof(block));
        const double d = h2f(block.d);
        const double dmin = h2f(block.dmin);
        for (int j = 0; j < 8; ++j) {
            uint8_t sc = 0;
            uint8_t mn = 0;
            get_scale_min_k4(j, block.scales, &sc, &mn);
            for (int l = 0; l < 32; ++l) {
                const uint8_t byte = block.qs[(j / 2) * 32 + l];
                const int q = (j & 1) ? (byte >> 4) : (byte & 0xF);
                dot += (d * sc * q - dmin * mn) * static_cast<double>(x[b * 256 + j * 32 + l]);
            }
        }
    }
    return dot;
}

float ue4m3(uint8_t x) {
    if (x == 0 || x == 0x7F) {
        return 0.0f;
    }
    const int e = (x >> 3) & 0xF;
    const int m = x & 7;
    const float raw = e == 0 ? std::ldexp(static_cast<float>(m), -9)
                             : (1.0f + static_cast<float>(m) / 8.0f) * std::exp2(static_cast<float>(e - 7));
    return raw * 0.5f;
}

int e2m1(uint8_t q) {
    const uint8_t p = q & 7u;
    const int mag = p == 5 ? 6 : (p == 6 ? 8 : (p == 7 ? 12 : p));
    return (q & 8u) != 0 ? -mag : mag;
}

double nvfp4_row_dot(const uint8_t* row, const float* x, uint32_t k) {
    double dot = 0.0;
    for (uint32_t b = 0; b < k / 64; ++b) {
        struct {
            uint8_t d[4];
            uint8_t qs[32];
        } block;
        std::memcpy(&block, row + b * 36, sizeof(block));
        for (uint32_t s = 0; s < 4; ++s) {
            const float sc = ue4m3(block.d[s]);
            for (int j = 0; j < 8; ++j) {
                const uint8_t q = block.qs[s * 8 + j];
                dot += static_cast<double>(e2m1(q & 0xF)) * sc * x[b * 64 + s * 16 + j];
                dot += static_cast<double>(e2m1(q >> 4)) * sc * x[b * 64 + s * 16 + j + 8];
            }
        }
    }
    return dot;
}

// The shader's own order in fp32: a sub-block's products are summed first and scaled once.  It says whether a
// difference from the double sum is the shader's rounding or a wrong decode.
double nvfp4_row_dot_f32(const uint8_t* row, const float* x, uint32_t k) {
    float sum = 0.0f;
    for (uint32_t b = 0; b < k / 64; ++b) {
        struct {
            uint8_t d[4];
            uint8_t qs[32];
        } block;
        std::memcpy(&block, row + b * 36, sizeof(block));
        for (uint32_t s = 0; s < 4; ++s) {
            const float sc = ue4m3(block.d[s]);
            float qx = 0.0f;
            for (int j = 0; j < 8; ++j) {
                const uint8_t q = block.qs[s * 8 + j];
                qx += static_cast<float>(e2m1(q & 0xF)) * x[b * 64 + s * 16 + j];
                qx += static_cast<float>(e2m1(q >> 4)) * x[b * 64 + s * 16 + j + 8];
            }
            sum += sc * qx;
        }
    }
    return sum;
}

// One decoded value of an NVFP4 row: for a one-hot activation this is what the matvec must return, which checks
// the nibble and scale mapping without any summation.
float nvfp4_value(const uint8_t* row, uint32_t j) {
    const uint32_t b = j / 64;
    const uint32_t within = j % 64;
    const uint32_t s = within / 16;
    const uint32_t r = within % 16;
    struct {
        uint8_t d[4];
        uint8_t qs[32];
    } block;
    std::memcpy(&block, row + b * 36, sizeof(block));
    const uint8_t byte = block.qs[s * 8 + (r % 8)];
    const uint8_t q = r < 8 ? (byte & 0xF) : (byte >> 4);
    return static_cast<float>(e2m1(q)) * ue4m3(block.d[s]);
}

struct PushMatvec {
    uint32_t rows;
    uint32_t k;
    uint32_t row0 = 0;    // the first row of the weight buffer (an expert's slice)
    uint32_t x_base = 0;  // the first value of the input vector
    uint32_t y_base = 0;  // where this dispatch's rows start in the output
};
struct PushRms {
    uint32_t n;
    float eps;
    float scale;
};

bool close(double got, double want) {
    const double scale = std::max(1.0, std::fabs(want));
    return std::fabs(got - want) <= 3e-4 * scale;
}

void print_quant(const File& file) {
    uint64_t known = 0;
    uint64_t unknown = 0;
    for (const auto& t : file.tensors()) {
        (t.bytes == 0 ? unknown : known)++;
    }
    std::printf("GGUF: %s, %llu tensors (%llu read, %llu of a type not implemented), %llu metadata entries\n",
                file.architecture().c_str(), static_cast<unsigned long long>(file.tensor_count()),
                static_cast<unsigned long long>(known), static_cast<unsigned long long>(unknown),
                static_cast<unsigned long long>(file.kv_count()));
    std::printf("      block_count %llu, embedding_length %llu, context_length %llu, alignment %llu, data at %llu\n",
                static_cast<unsigned long long>(file.block_count()),
                static_cast<unsigned long long>(file.embedding_length()),
                static_cast<unsigned long long>(file.context_length()),
                static_cast<unsigned long long>(file.alignment()),
                static_cast<unsigned long long>(file.data_offset()));
}

}  // namespace

int main(int argc, char** argv) {
    std::string model;
    std::string tensor_name = "blk.0.attn_q.weight";
    std::string list_pattern;
    int device_index = -1;
    uint32_t expert = 0;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            model = argv[++i];
        } else if (std::strcmp(argv[i], "--tensor") == 0 && i + 1 < argc) {
            tensor_name = argv[++i];
        } else if (std::strcmp(argv[i], "--list") == 0 && i + 1 < argc) {
            list_pattern = argv[++i];
        } else if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
            device_index = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--expert") == 0 && i + 1 < argc) {
            expert = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else {
            std::fprintf(stderr,
                         "usage: %s --model MODEL.gguf [--tensor NAME] [--expert N] [--list SUBSTRING] [--device N]\n",
                         argv[0]);
            return 2;
        }
    }
    if (model.empty()) {
        std::fprintf(stderr, "usage: %s --model MODEL.gguf [--tensor NAME] [--expert N] [--device N]\n", argv[0]);
        return 2;
    }

    std::unique_ptr<File> file;
    try {
        file = File::open(model);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "cannot read the model: %s\n", error.what());
        return 1;
    }
    print_quant(*file);

    // --list: the tensors whose name contains a substring, with their shape and type, and nothing else.
    if (!list_pattern.empty()) {
        uint64_t shown = 0;
        for (const auto& t : file->tensors()) {
            if (t.name.find(list_pattern) == std::string::npos) {
                continue;
            }
            std::printf("%-46s [", t.name.c_str());
            for (size_t d = 0; d < t.dims.size(); ++d) {
                std::printf("%s%llu", d ? ", " : "", static_cast<unsigned long long>(t.dims[d]));
            }
            std::printf("] %s\n", strata::vk::gguf::type_name(t.type));
            ++shown;
        }
        std::printf("%llu tensors match %s\n", static_cast<unsigned long long>(shown), list_pattern.c_str());
        return shown == 0 ? 1 : 0;
    }

    const Tensor* tensor = file->find(tensor_name);
    if (tensor == nullptr) {
        std::fprintf(stderr, "tensor %s is not in the file\n", tensor_name.c_str());
        return 1;
    }
    if (tensor->dims.size() < 2 || tensor->dims.size() > 3) {
        std::fprintf(stderr, "tensor %s has %zu dimensions; this test needs a matrix or an expert stack\n",
                     tensor->name.c_str(), tensor->dims.size());
        return 1;
    }
    const uint64_t k = tensor->dims[0];
    const uint64_t rows = tensor->dims[1];
    const uint64_t experts = tensor->dims.size() == 3 ? tensor->dims[2] : 1;
    if (expert >= experts) {
        std::fprintf(stderr, "expert %u does not exist (%llu in the tensor)\n", expert,
                     static_cast<unsigned long long>(experts));
        return 1;
    }
    std::printf("tensor: %s, %s, %llu x %llu x %llu, %.2f MiB, expert %u\n", tensor->name.c_str(),
                strata::vk::gguf::type_name(tensor->type), static_cast<unsigned long long>(k),
                static_cast<unsigned long long>(rows), static_cast<unsigned long long>(experts),
                static_cast<double>(tensor->bytes) / (1024.0 * 1024.0), expert);

    std::unique_ptr<Device> device;
    try {
        device = Device::create(device_index);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "SKIPPED: no usable Vulkan compute device: %s\n", error.what());
        return 77;
    }
    std::printf("device: %s\n", device->name().c_str());

    bool ok = true;
    const bool q8 = tensor->type == Type::Q8_0;
    const bool q5 = tensor->type == Type::Q5_0;
    const bool q4 = tensor->type == Type::Q4_K;
    const bool q6 = tensor->type == Type::Q6_K;
    const bool nvfp4 = tensor->type == Type::NVFP4;
    if (q8 || q5 || q4 || q6 || nvfp4) {
        const uint64_t row_bytes = q8   ? k / 32 * 34
                                   : q5 ? k / 32 * 22
                                   : q4 ? k / 256 * 144
                                   : q6 ? k / 256 * 210
                                        : k / 64 * 36;
        if ((q8 && k % 64 != 0) || (q5 && k % 64 != 0) || (q4 && k % 256 != 0) || (q6 && k % 256 != 0) ||
            (nvfp4 && k % 64 != 0)) {
            std::fprintf(stderr, "FAILED: a row is not a whole block or not aligned for the shared staging\n");
            return 1;
        }
        const uint64_t row_words = row_bytes / 4;
        const uint32_t blocks = static_cast<uint32_t>(k / 64);
        const uint32_t rpg = !nvfp4 ? 1u : (blocks > 64u ? 1u : 64u / blocks);
        const uint32_t spec_words = nvfp4 ? rpg * static_cast<uint32_t>(row_words) : static_cast<uint32_t>(row_words);
        const uint32_t groups = static_cast<uint32_t>((rows + rpg - 1) / rpg);
        const uint64_t expert_bytes = rows * row_bytes;
        if (tensor->bytes != experts * expert_bytes) {
            std::fprintf(stderr, "FAILED: tensor is %llu bytes, expected %llu\n",
                         static_cast<unsigned long long>(tensor->bytes),
                         static_cast<unsigned long long>(experts * expert_bytes));
            return 1;
        }
        const auto weights = file->read(*tensor, expert * expert_bytes, expert_bytes);
        std::vector<float> x(static_cast<size_t>(k));
        std::mt19937 rng(77);
        for (float& v : x) {
            v = std::uniform_real_distribution<float>(-1.0f, 1.0f)(rng);
        }
        const uint32_t* spirv = q8 ? matvec_q8_0_spv
                                  : q5 ? matvec_q5_0_spv
                                  : q4 ? matvec_q4_k_spv
                                       : (q6 ? matvec_q6_k_spv : matvec_nvfp4_spv);
        const size_t words = q8 ? sizeof(matvec_q8_0_spv) / sizeof(uint32_t)
                                : q5 ? sizeof(matvec_q5_0_spv) / sizeof(uint32_t)
                                : q4 ? sizeof(matvec_q4_k_spv) / sizeof(uint32_t)
                                     : (q6 ? sizeof(matvec_q6_k_spv) / sizeof(uint32_t)
                                           : sizeof(matvec_nvfp4_spv) / sizeof(uint32_t));
        auto kernel = device->create_kernel(spirv, words, 3, sizeof(PushMatvec),
                                            {spec_words});
        std::vector<uint8_t> padded(weights.size() + 16, 0);
        std::memcpy(padded.data(), weights.data(), weights.size());
        Buffer bw = device->create_buffer(padded.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
        Buffer bx = device->create_buffer(sizeof(float) * k, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
        Buffer by = device->create_buffer(sizeof(float) * rows, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
        bw.upload(padded.data(), padded.size());
        bx.upload(x.data(), sizeof(float) * k);
        const PushMatvec push{static_cast<uint32_t>(rows), static_cast<uint32_t>(k)};
        device->dispatch(kernel, {&bw, &bx, &by}, &push, sizeof(push), groups);
        std::vector<float> out(static_cast<size_t>(rows));
        by.download(out.data(), sizeof(float) * out.size());

        double worst = 0.0;
        double worst_abs = 0.0;
        double worst_want = 0.0;
        double worst_got = 0.0;
        double worst_f32 = 0.0;
        uint64_t worst_row = 0;
        for (uint64_t r = 0; r < rows; ++r) {
            const uint8_t* row = weights.data() + r * row_bytes;
            const double want = q8 ? q8_row_dot(row, x.data(), static_cast<uint32_t>(k))
                                   : q5 ? q5_0_row_dot(row, x.data(), static_cast<uint32_t>(k))
                                   : q4 ? q4k_row_dot(row, x.data(), static_cast<uint32_t>(k))
                                        : (q6 ? q6_k_row_dot(row, x.data(), static_cast<uint32_t>(k))
                                              : nvfp4_row_dot(row, x.data(), static_cast<uint32_t>(k)));
            if (!close(out[r], want)) {
                std::fprintf(stderr, "row %llu: got %.9g, want %.9g\n", static_cast<unsigned long long>(r), out[r], want);
                ok = false;
                break;
            }
            const double rel = std::fabs(out[r] - want) / std::max(1.0, std::fabs(want));
            if (rel > worst) {
                worst = rel;
                worst_abs = std::fabs(out[r] - want);
                worst_want = want;
                worst_got = out[r];
                worst_row = r;
            }
            if (nvfp4) {
                const double f32 = nvfp4_row_dot_f32(row, x.data(), static_cast<uint32_t>(k));
                worst_f32 = std::max(worst_f32, std::fabs(out[r] - f32) / std::max(1.0, std::fabs(f32)));
            }
        }
        std::printf("matvec: %s, worst relative error %.3g (row %llu: got %.9g, want %.9g, |diff| %.3g), %s\n",
                    tensor->name.c_str(), worst, static_cast<unsigned long long>(worst_row), worst_got, worst_want,
                    worst_abs, ok ? "ok" : "FAILED");
        if (nvfp4) {
            std::printf("        against the shader's fp32 order: worst relative error %.3g\n", worst_f32);
        }

        for (uint32_t i = 0; i < 20; ++i) {
            device->dispatch(kernel, {&bw, &bx, &by}, &push, sizeof(push), groups);
        }
        constexpr uint32_t repeat = 200;
        double ms = device->dispatch_repeat(kernel, {&bw, &bx, &by}, &push, sizeof(push),
                                            groups, 1, 1, repeat);
        const bool timed = ms >= 0.0;
        if (!timed) {
            const auto t0 = std::chrono::steady_clock::now();
            for (uint32_t i = 0; i < repeat; ++i) {
                device->dispatch(kernel, {&bw, &bx, &by}, &push, sizeof(push), groups);
            }
            ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        const double per = ms / repeat;
        const double bytes = static_cast<double>(expert_bytes + sizeof(float) * (k + rows));
        std::printf("time: %.3f ms (%s), %.1f GB/s, %.0f matvec/s\n", per, timed ? "GPU timestamps" : "host clock",
                    bytes / (per * 1.0e6), 1000.0 / per);

        if (nvfp4) {
            // A one-hot activation makes every output exactly one decoded weight, with no sums to hide a wrong
            // nibble or scale.
            const uint32_t positions[] = {0u, 1u, 7u, 8u, 15u, 16u, 31u, 63u, 64u,
                                          static_cast<uint32_t>(k / 2), static_cast<uint32_t>(k - 1)};
            bool decode_ok = true;
            for (uint32_t j : positions) {
                std::vector<float> one_hot(static_cast<size_t>(k), 0.0f);
                one_hot[j] = 1.0f;
                bx.upload(one_hot.data(), sizeof(float) * k);
                device->dispatch(kernel, {&bw, &bx, &by}, &push, sizeof(push), groups);
                by.download(out.data(), sizeof(float) * out.size());
                for (uint64_t r : {uint64_t{0}, rows / 3, rows - 1}) {
                    const float want = nvfp4_value(weights.data() + r * row_bytes, j);
                    if (std::fabs(out[r] - want) > 1.0e-6f * std::max(1.0f, std::fabs(want))) {
                        std::fprintf(stderr, "one-hot j=%u row %llu: got %.9g, want %.9g\n", j,
                                     static_cast<unsigned long long>(r), out[r], want);
                        decode_ok = false;
                    }
                }
            }
            std::printf("decode: one-hot activations, %s\n", decode_ok ? "ok" : "FAILED");
            ok = decode_ok && ok;
        }
    } else {
        std::printf("matvec: skipped, %s has no shader yet\n", strata::vk::gguf::type_name(tensor->type));
    }

    const Tensor* norm = file->find("output_norm.weight");
    if (norm != nullptr && norm->type == Type::F32 && norm->dims.size() == 1 && norm->dims[0] == k) {
        const auto bytes = file->read(*norm);
        std::vector<float> weight(k);
        std::memcpy(weight.data(), bytes.data(), weight.size() * sizeof(float));
        std::vector<float> x(static_cast<size_t>(k));
        std::mt19937 rng(78);
        for (float& v : x) {
            v = std::uniform_real_distribution<float>(-1.0f, 1.0f)(rng);
        }
        auto kernel = device->create_kernel(rms_norm_spv, sizeof(rms_norm_spv) / sizeof(uint32_t), 3, sizeof(PushRms));
        Buffer bx = device->create_buffer(sizeof(float) * k, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
        Buffer bw = device->create_buffer(sizeof(float) * k, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
        Buffer by = device->create_buffer(sizeof(float) * k, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
        bx.upload(x.data(), sizeof(float) * k);
        bw.upload(weight.data(), sizeof(float) * k);
        const PushRms push{static_cast<uint32_t>(k), 1e-6f, 1.0f};
        device->dispatch(kernel, {&bx, &bw, &by}, &push, sizeof(push), 1);
        std::vector<float> out(k);
        by.download(out.data(), sizeof(float) * out.size());

        double sum = 0.0;
        for (uint64_t i = 0; i < k; ++i) {
            sum += static_cast<double>(x[i]) * x[i];
        }
        const double inv = 1.0 / std::sqrt(sum / static_cast<double>(k) + 1e-6);
        double worst = 0.0;
        bool norm_ok = true;
        for (uint64_t i = 0; i < k; ++i) {
            const double want = static_cast<double>(x[i]) * inv * weight[i];
            worst = std::max(worst, std::fabs(out[i] - want));
            if (std::fabs(out[i] - want) > 3e-5 * std::max(1.0, std::fabs(want))) {
                norm_ok = false;
            }
        }
        std::printf("rms_norm on output_norm.weight: worst |diff| %.3g, %s\n", worst, norm_ok ? "ok" : "FAILED");
        ok = norm_ok && ok;
    }

    std::printf("%s\n", ok ? "PASSED" : "FAILED");
    return ok ? 0 : 1;
}
