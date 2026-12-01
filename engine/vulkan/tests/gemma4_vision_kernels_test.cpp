// gemma4_vision_kernels_test.cpp - W8 milestone 2's kernel building blocks against independent double references.
//
// The patch im2col + F32 GEMM, the X-then-Y position add, the per-head weighted/unweighted RMS norms, the 2-D NEOX
// RoPE, full bidirectional attention, tanh-GELU, the 3x3 pool/standardisation and the final BF16 projection.  These
// are the pieces of the 27-block encoder; the graph itself and its SVE comparison are the next W8 story.  No model
// file is read (the shapes are synthetic); the test skips 77 without STRATA_VK_MMPROJ to match the other W8 tests,
// and without a Vulkan compute device.
#include "runtime.hpp"

#include "gemm_bf16.h"
#include "gemm_f32.h"
#include "vision_geglu_mul.h"
#include "vision_rms_norm.h"
#include "vision_attention.h"
#include "vision_pool.h"
#include "vision_position.h"
#include "vision_rope.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {

using strata::vk::Buffer;
using strata::vk::Device;
using strata::vk::Kernel;

struct PushGemm {
    uint32_t rows;
    uint32_t k;
    uint32_t row0;
    uint32_t x_base;
    uint32_t x_stride;
    uint32_t y_base;
    uint32_t y_stride;
    uint32_t n_tokens;
};
struct PushRms {
    uint32_t row0;
    uint32_t n;
    float eps;
    float scale;
};
struct PushGelu {
    uint32_t n;
    uint32_t offset;
};
struct PushPosition {
    uint32_t n;
    uint32_t d;
    uint32_t pw;
    uint32_t pos_grid;
};
struct PushRope {
    uint32_t token0;
    uint32_t n;
    uint32_t pw;
    uint32_t n_head;
    uint32_t head_dim;
    float theta;
};
struct PushAttention {
    uint32_t n_patches;
    uint32_t n_head;
    uint32_t n_embd;
};
struct PushPool {
    uint32_t pw;
    uint32_t d;
    uint32_t grid_x;
    uint32_t rows;
};

bool close(float got, double want, double tol = 3e-4) {
    const double scale = std::max(1.0, std::fabs(want));
    return std::fabs(static_cast<double>(got) - want) <= tol * scale;
}

std::vector<float> random_floats(std::mt19937& rng, size_t n, float lo = -1.0f, float hi = 1.0f) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> out(n);
    for (float& v : out) v = dist(rng);
    return out;
}

uint16_t bf16_bits(float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return static_cast<uint16_t>(bits >> 16);
}

float bf16_value(uint16_t bits) {
    const uint32_t word = static_cast<uint32_t>(bits) << 16;
    float v = 0.0f;
    std::memcpy(&v, &word, sizeof(v));
    return v;
}

// BF16 rows packed as the shaders' uvec4: eight values in four 32-bit words.
std::vector<uint32_t> pack_bf16(const std::vector<uint16_t>& values) {
    const size_t words = values.size() / 8 * 4;
    std::vector<uint32_t> out(words, 0);
    for (size_t i = 0; i < values.size(); i += 8) {
        const size_t w = i / 8 * 4;
        out[w + 0] = static_cast<uint32_t>(values[i + 0]) | (static_cast<uint32_t>(values[i + 1]) << 16);
        out[w + 1] = static_cast<uint32_t>(values[i + 2]) | (static_cast<uint32_t>(values[i + 3]) << 16);
        out[w + 2] = static_cast<uint32_t>(values[i + 4]) | (static_cast<uint32_t>(values[i + 5]) << 16);
        out[w + 3] = static_cast<uint32_t>(values[i + 6]) | (static_cast<uint32_t>(values[i + 7]) << 16);
    }
    return out;
}

Buffer upload(Device& device, const void* data, size_t bytes) {
    Buffer buffer = device.create_buffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    buffer.upload(data, bytes);
    return buffer;
}

std::vector<float> download(const Buffer& buffer, size_t floats) {
    std::vector<float> out(floats);
    buffer.download(out.data(), out.size() * sizeof(float));
    return out;
}

bool test_gemm_bf16(Device& device, std::mt19937& rng) {
    bool all = true;
    for (const uint32_t k : {16u, 4304u}) {
    const uint32_t rows = 5, tokens = 9;
    std::vector<uint16_t> weights(static_cast<size_t>(rows) * k);
    std::vector<float> wf(weights.size());
    for (size_t i = 0; i < weights.size(); ++i) {
        wf[i] = std::uniform_real_distribution<float>(-0.5f, 0.5f)(rng);
        weights[i] = bf16_bits(wf[i]);
        wf[i] = bf16_value(weights[i]);
    }
    const std::vector<uint32_t> packed = pack_bf16(weights);
    const uint32_t x_base = 4, y_base = 4, x_stride = k, y_stride = rows + 3;
    std::vector<float> x(x_base + tokens * x_stride);
    for (size_t i = x_base; i < x.size(); ++i) x[i] = random_floats(rng, 1)[0];
    std::vector<float> y(y_base + tokens * y_stride + 2, -999.0f);

    Kernel kernel = device.create_kernel(gemm_bf16_spv, sizeof(gemm_bf16_spv) / sizeof(uint32_t), 3,
                                         sizeof(PushGemm));
    Buffer bw = upload(device, packed.data(), packed.size() * sizeof(uint32_t));
    Buffer bx = upload(device, x.data(), x.size() * sizeof(float));
    Buffer by = upload(device, y.data(), y.size() * sizeof(float));
    const PushGemm push{rows, k, 0, x_base, x_stride, y_base, y_stride, tokens};
    device.dispatch(kernel, {&bw, &bx, &by}, &push, sizeof(push), rows);
    const std::vector<float> got = download(by, y.size());
    bool ok = true;
    for (uint32_t t = 0; t < tokens; ++t) {
        for (uint32_t r = 0; r < rows; ++r) {
            double want = 0.0;
            for (uint32_t c = 0; c < k; ++c) {
                want += static_cast<double>(wf[r * k + c]) * x[x_base + t * x_stride + c];
            }
            const float value = got[y_base + t * y_stride + r];
            if (!close(value, want)) {
                std::printf("FAIL gemm_bf16 token %u row %u: got %.9g want %.9g\n", t, r, value, want);
                ok = false;
            }
        }
    }
    std::printf("gemm_bf16: %u rows x %u k x %u tokens %s\n", rows, k, tokens, ok ? "ok" : "FAILED");
    all = all && ok;
    }
    return all;
}


bool test_gemm_bf16_large(Device& device, std::mt19937& rng) {
    const uint32_t rows = 1152, k = 4304, tokens = 3969;   // the big1024 encoder's ffn_down shape
    std::vector<uint16_t> bits(static_cast<size_t>(rows) * k);
    for (auto& b : bits) {
        const float v = std::uniform_real_distribution<float>(-0.1f, 0.1f)(rng);
        b = bf16_bits(v);
    }
    const std::vector<uint32_t> packed = pack_bf16(bits);
    std::vector<float> x(static_cast<size_t>(tokens) * k);
    for (float& v : x) v = std::uniform_real_distribution<float>(-1.0f, 1.0f)(rng);
    Kernel kernel = device.create_kernel(gemm_bf16_spv, sizeof(gemm_bf16_spv) / sizeof(uint32_t), 3,
                                         sizeof(PushGemm));
    Buffer bw = upload(device, packed.data(), packed.size() * sizeof(uint32_t));
    Buffer bx = upload(device, x.data(), x.size() * sizeof(float));
    Buffer by = device.create_buffer(static_cast<VkDeviceSize>(tokens) * rows * sizeof(float),
                                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    const PushGemm push{rows, k, 0, 0, k, 0, rows, tokens};
    device.dispatch(kernel, {&bw, &bx, &by}, &push, sizeof(push), rows);
    const std::vector<float> got = download(by, static_cast<size_t>(tokens) * rows);
    bool finite = true;
    for (const float v : got) finite = finite && std::isfinite(v);
    std::printf("large gemm_bf16: %u rows x %u k x %u tokens %s\n", rows, k, tokens, finite ? "ok" : "FAILED");
    return finite;
}

bool test_patch_conv(Device& device, std::mt19937& rng) {
    const uint32_t pw = 2, ph = 3, P = 16, D = 8, K0 = 3 * P * P;
    const uint32_t N = pw * ph, W = pw * P, H = ph * P;
    const std::vector<float> weight = random_floats(rng, static_cast<size_t>(D) * K0);
    const std::vector<float> chw = random_floats(rng, static_cast<size_t>(3) * W * H);
    std::vector<float> im2col(static_cast<size_t>(N) * K0);
    for (uint32_t t = 0; t < N; ++t) {
        const uint32_t px = t % pw, py = t / pw;
        for (uint32_t c = 0; c < 3; ++c) {
            for (uint32_t ky = 0; ky < P; ++ky) {
                for (uint32_t kx = 0; kx < P; ++kx) {
                    im2col[static_cast<size_t>(t) * K0 + c * P * P + ky * P + kx] =
                        chw[static_cast<size_t>(c) * W * H + (py * P + ky) * W + px * P + kx];
                }
            }
        }
    }
    Kernel kernel = device.create_kernel(gemm_f32_spv, sizeof(gemm_f32_spv) / sizeof(uint32_t), 3,
                                         sizeof(PushGemm));
    Buffer bw = upload(device, weight.data(), weight.size() * sizeof(float));
    Buffer bx = upload(device, im2col.data(), im2col.size() * sizeof(float));
    Buffer by = device.create_buffer(static_cast<VkDeviceSize>(N) * D * sizeof(float),
                                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    const PushGemm push{D, K0, 0, 0, K0, 0, D, N};
    device.dispatch(kernel, {&bw, &bx, &by}, &push, sizeof(push), D);
    const std::vector<float> got = download(by, static_cast<size_t>(N) * D);
    bool ok = true;
    for (uint32_t t = 0; t < N; ++t) {
        for (uint32_t r = 0; r < D; ++r) {
            double want = 0.0;
            for (uint32_t c = 0; c < K0; ++c) {
                want += static_cast<double>(weight[static_cast<size_t>(r) * K0 + c]) *
                        im2col[static_cast<size_t>(t) * K0 + c];
            }
            if (!close(got[static_cast<size_t>(t) * D + r], want, 2e-4)) {
                std::printf("FAIL patch conv token %u row %u\n", t, r);
                ok = false;
            }
        }
    }
    std::printf("patch im2col+gemm_f32: %ux%u patches, %u x %u %s\n", pw, ph, D, K0, ok ? "ok" : "FAILED");
    return ok;
}

bool test_positions(Device& device, std::mt19937& rng) {
    const uint32_t pw = 2, ph = 3, N = pw * ph, D = 8, T = 4;
    std::vector<float> x = random_floats(rng, static_cast<size_t>(N) * D);
    std::vector<float> pos = random_floats(rng, static_cast<size_t>(2) * T * D, -0.1f, 0.1f);
    Kernel kernel = device.create_kernel(vision_position_spv, sizeof(vision_position_spv) / sizeof(uint32_t), 3,
                                         sizeof(PushPosition));
    Buffer bx = upload(device, x.data(), x.size() * sizeof(float));
    Buffer bp = upload(device, pos.data(), pos.size() * sizeof(float));
    Buffer bo = device.create_buffer(static_cast<VkDeviceSize>(N) * D * sizeof(float),
                                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    const PushPosition push{N, D, pw, T};
    device.dispatch(kernel, {&bx, &bp, &bo}, &push, sizeof(push), (N * D + 255) / 256);
    const std::vector<float> got = download(bo, static_cast<size_t>(N) * D);
    bool ok = true;
    for (uint32_t t = 0; t < N; ++t) {
        for (uint32_t c = 0; c < D; ++c) {
            const double want = static_cast<double>(x[static_cast<size_t>(t) * D + c]) +
                                pos[static_cast<size_t>(t % pw) * D + c] +
                                pos[static_cast<size_t>(T + t / pw) * D + c];
            if (!close(got[static_cast<size_t>(t) * D + c], want, 1e-6)) {
                std::printf("FAIL position token %u c %u\n", t, c);
                ok = false;
            }
        }
    }
    std::printf("position X then Y: %ux%u grid %s\n", pw, ph, ok ? "ok" : "FAILED");
    return ok;
}

bool test_rms(Device& device, std::mt19937& rng) {
    const uint32_t n = 72, rows = 3;
    const float eps = 1e-6f;
    const std::vector<float> x = random_floats(rng, static_cast<size_t>(n) * rows);
    std::vector<float> w = random_floats(rng, n, 0.5f, 1.5f);
    Kernel kernel = device.create_kernel(vision_rms_norm_spv, sizeof(vision_rms_norm_spv) / sizeof(uint32_t), 3, sizeof(PushRms));
    Buffer bx = upload(device, x.data(), x.size() * sizeof(float));
    Buffer bw = upload(device, w.data(), w.size() * sizeof(float));
    Buffer bo = device.create_buffer(static_cast<VkDeviceSize>(n) * rows * sizeof(float),
                                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    const PushRms push{0, n, eps, 1.0f};
    device.dispatch(kernel, {&bx, &bw, &bo}, &push, sizeof(push), rows);
    const std::vector<float> got = download(bo, x.size());
    bool ok = true;
    for (uint32_t r = 0; r < rows; ++r) {
        double sums = 0.0;
        for (uint32_t i = 0; i < n; ++i) sums += static_cast<double>(x[r * n + i]) * x[r * n + i];
        const double inv = 1.0 / std::sqrt(sums / n + eps);
        for (uint32_t i = 0; i < n; ++i) {
            const double want = x[r * n + i] * inv * w[i];
            if (!close(got[r * n + i], want, 2e-5)) {
                std::printf("FAIL rms row %u i %u\n", r, i);
                ok = false;
            }
        }
    }

    std::vector<float> ones(n, 1.0f);
    Buffer bones = upload(device, ones.data(), ones.size() * sizeof(float));
    device.dispatch(kernel, {&bx, &bones, &bo}, &push, sizeof(push), rows);
    const std::vector<float> unweighted = download(bo, x.size());
    for (uint32_t r = 0; r < rows; ++r) {
        double sums = 0.0;
        for (uint32_t i = 0; i < n; ++i) sums += static_cast<double>(x[r * n + i]) * x[r * n + i];
        const double inv = 1.0 / std::sqrt(sums / n + eps);
        for (uint32_t i = 0; i < n; ++i) {
            if (!close(unweighted[r * n + i], x[r * n + i] * inv, 2e-5)) {
                std::printf("FAIL rms unweighted row %u i %u\n", r, i);
                ok = false;
            }
        }
    }
    std::printf("per-head RMS: weighted and unweighted %s\n", ok ? "ok" : "FAILED");
    return ok;
}


bool test_rms_large(Device& device, std::mt19937& rng) {
    const uint32_t n = 1152, rows = 3969;   // the big1024 encoder's post-FFN RMS shape
    const std::vector<float> x = random_floats(rng, static_cast<size_t>(n) * rows);
    const std::vector<float> w = random_floats(rng, n, 0.5f, 1.5f);
    Kernel kernel = device.create_kernel(vision_rms_norm_spv, sizeof(vision_rms_norm_spv) / sizeof(uint32_t), 3,
                                         sizeof(PushRms));
    Buffer bx = upload(device, x.data(), x.size() * sizeof(float));
    Buffer bw = upload(device, w.data(), w.size() * sizeof(float));
    Buffer bo = device.create_buffer(static_cast<VkDeviceSize>(n) * rows * sizeof(float),
                                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    const PushRms push{0, n, 1e-6f, 1.0f};
    device.dispatch(kernel, {&bx, &bw, &bo}, &push, sizeof(push), rows);
    const std::vector<float> got = download(bo, x.size());
    bool finite = true;
    for (const float v : got) finite = finite && std::isfinite(v);
    std::printf("large RMS: %u rows x %u %s\n", rows, n, finite ? "ok" : "FAILED");
    return finite;
}

bool test_rope(Device& device, std::mt19937& rng) {
    const uint32_t n = 6, pw = 2, n_head = 2, head_dim = 72;
    const uint32_t D = n_head * head_dim;
    const float theta = 100.0f;
    const std::vector<float> x = random_floats(rng, static_cast<size_t>(n) * D);
    Kernel kernel = device.create_kernel(vision_rope_spv, sizeof(vision_rope_spv) / sizeof(uint32_t), 1,
                                         sizeof(PushRope));
    Buffer bx = upload(device, x.data(), x.size() * sizeof(float));
    const PushRope push{0, n, pw, n_head, head_dim, theta};
    device.dispatch(kernel, {&bx}, &push, sizeof(push), n * n_head);
    const std::vector<float> got = download(bx, x.size());
    bool ok = true;
    const uint32_t half = head_dim / 2, pairs = half / 2;
    for (uint32_t t = 0; t < n; ++t) {
        for (uint32_t h = 0; h < n_head; ++h) {
            for (uint32_t part = 0; part < 2; ++part) {
                const double pos = part == 0 ? t % pw : t / pw;
                for (uint32_t i = 0; i < pairs; ++i) {
                    const double angle = pos * std::pow(static_cast<double>(theta),
                                                        -2.0 * static_cast<double>(i) / half);
                    const size_t at = static_cast<size_t>(t) * D + h * head_dim + part * half + i;
                    const double x0 = x[at], x1 = x[at + pairs];
                    const double c = std::cos(angle), s = std::sin(angle);
                    if (!close(got[at], x0 * c - x1 * s, 2e-5) ||
                        !close(got[at + pairs], x0 * s + x1 * c, 2e-5)) {
                        std::printf("FAIL rope token %u head %u part %u pair %u\n", t, h, part, i);
                        ok = false;
                    }
                }
            }
        }
    }
    std::printf("2-D NEOX RoPE: %ux%u grid, theta %.0f %s\n", pw, n / pw, theta, ok ? "ok" : "FAILED");
    return ok;
}

bool test_attention(Device& device, std::mt19937& rng) {
    const uint32_t n = 6, n_head = 2, HD = 72, D = n_head * HD;
    const std::vector<float> q = random_floats(rng, static_cast<size_t>(n) * D);
    const std::vector<float> k = random_floats(rng, static_cast<size_t>(n) * D);
    const std::vector<float> v = random_floats(rng, static_cast<size_t>(n) * D);
    Kernel kernel = device.create_kernel(vision_attention_spv, sizeof(vision_attention_spv) / sizeof(uint32_t), 4,
                                         sizeof(PushAttention), {n, HD});
    Buffer bq = upload(device, q.data(), q.size() * sizeof(float));
    Buffer bk = upload(device, k.data(), k.size() * sizeof(float));
    Buffer bv = upload(device, v.data(), v.size() * sizeof(float));
    Buffer bo = device.create_buffer(static_cast<VkDeviceSize>(n) * D * sizeof(float),
                                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    const PushAttention push{n, n_head, D};
    device.dispatch(kernel, {&bq, &bk, &bv, &bo}, &push, sizeof(push), (n + 7) / 8, n_head);
    const std::vector<float> got = download(bo, static_cast<size_t>(n) * D);
    bool ok = true;
    for (uint32_t t = 0; t < n; ++t) {
        for (uint32_t h = 0; h < n_head; ++h) {
            std::vector<double> scores(n);
            double mx = -std::numeric_limits<double>::infinity();
            for (uint32_t j = 0; j < n; ++j) {
                double dot = 0.0;
                for (uint32_t d = 0; d < HD; ++d) {
                    dot += static_cast<double>(q[t * D + h * HD + d]) * k[j * D + h * HD + d];
                }
                scores[j] = dot;
                mx = std::max(mx, dot);
            }
            double sum = 0.0;
            for (double& s : scores) {
                s = std::exp(s - mx);
                sum += s;
            }
            for (uint32_t d = 0; d < HD; ++d) {
                double want = 0.0;
                for (uint32_t j = 0; j < n; ++j) want += scores[j] / sum * v[j * D + h * HD + d];
                if (!close(got[t * D + h * HD + d], want, 2e-5)) {
                    std::printf("FAIL attention token %u head %u d %u\n", t, h, d);
                    ok = false;
                    break;
                }
            }
        }
    }
    std::printf("bidirectional attention: 2x3 grid, %u patches, no scale %s\n", n, ok ? "ok" : "FAILED");
    return ok;
}


bool test_attention_large(Device& device, std::mt19937& rng) {
    const uint32_t n = 3969, n_head = 16, HD = 72, D = n_head * HD;   // big1024's real attention shape
    const std::vector<float> q = random_floats(rng, static_cast<size_t>(n) * D);
    const std::vector<float> k = random_floats(rng, static_cast<size_t>(n) * D);
    const std::vector<float> v = random_floats(rng, static_cast<size_t>(n) * D);
    Kernel kernel = device.create_kernel(vision_attention_spv, sizeof(vision_attention_spv) / sizeof(uint32_t), 4,
                                         sizeof(PushAttention));
    Buffer bq = upload(device, q.data(), q.size() * sizeof(float));
    Buffer bk = upload(device, k.data(), k.size() * sizeof(float));
    Buffer bv = upload(device, v.data(), v.size() * sizeof(float));
    Buffer bo = device.create_buffer(static_cast<VkDeviceSize>(n) * D * sizeof(float),
                                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    const PushAttention push{n, n_head, D};
    device.dispatch(kernel, {&bq, &bk, &bv, &bo}, &push, sizeof(push), (n + 7) / 8, n_head);
    const std::vector<float> got = download(bo, static_cast<size_t>(n) * D);
    bool finite = true;
    for (const float x : got) finite = finite && std::isfinite(x);
    std::printf("large attention: %u patches x %u heads %s\n", n, n_head, finite ? "ok" : "FAILED");
    return finite;
}

bool test_activation(Device& device, std::mt19937& rng) {
    const uint32_t n = 17;
    const std::vector<float> gate = random_floats(rng, n), up = random_floats(rng, n);
    Kernel kernel = device.create_kernel(vision_geglu_mul_spv, sizeof(vision_geglu_mul_spv) / sizeof(uint32_t), 3,
                                         sizeof(PushGelu));
    Buffer bg = upload(device, gate.data(), gate.size() * sizeof(float));
    Buffer bu = upload(device, up.data(), up.size() * sizeof(float));
    Buffer bo = device.create_buffer(static_cast<VkDeviceSize>(n) * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                     false);
    const PushGelu push{n, 0};
    device.dispatch(kernel, {&bg, &bu, &bo}, &push, sizeof(push), (n + 255) / 256);
    const std::vector<float> got = download(bo, n);
    bool ok = true;
    for (uint32_t i = 0; i < n; ++i) {
        const double g = gate[i];
        const double want = 0.5 * g * (1.0 + std::tanh(0.7978845608028654 * (g + 0.044715 * g * g * g))) * up[i];
        if (!close(got[i], want, 2e-5)) {
            std::printf("FAIL gelu i %u\n", i);
            ok = false;
        }
    }
    std::printf("tanh-GELU activation %s\n", ok ? "ok" : "FAILED");
    return ok;
}

bool test_pool_projection(Device& device, std::mt19937& rng) {
    const uint32_t pw = 6, ph = 9, D = 8, K = 3, grid_x = pw / K, rows = (pw / K) * (ph / K);
    const uint32_t N = pw * ph, out_dim = 5;
    const std::vector<float> x = random_floats(rng, static_cast<size_t>(N) * D);
    std::vector<float> bias = random_floats(rng, D, -0.5f, 0.5f);
    std::vector<float> scale = random_floats(rng, D, 0.5f, 1.5f);
    Kernel pool = device.create_kernel(vision_pool_spv, sizeof(vision_pool_spv) / sizeof(uint32_t), 4,
                                       sizeof(PushPool));
    Buffer bx = upload(device, x.data(), x.size() * sizeof(float));
    Buffer bb = upload(device, bias.data(), bias.size() * sizeof(float));
    Buffer bs = upload(device, scale.data(), scale.size() * sizeof(float));
    Buffer bp = device.create_buffer(static_cast<VkDeviceSize>(rows) * D * sizeof(float),
                                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    const PushPool push{pw, D, grid_x, rows};
    device.dispatch(pool, {&bx, &bb, &bs, &bp}, &push, sizeof(push), (rows * D + 255) / 256);
    const std::vector<float> pooled = download(bp, static_cast<size_t>(rows) * D);
    bool ok = true;
    for (uint32_t m = 0; m < rows; ++m) {
        const uint32_t ox = m % grid_x, oy = m / grid_x;
        for (uint32_t c = 0; c < D; ++c) {
            double sum = 0.0;
            for (uint32_t ky = 0; ky < K; ++ky) {
                for (uint32_t kx = 0; kx < K; ++kx) {
                    sum += x[static_cast<size_t>((oy * K + ky) * pw + ox * K + kx) * D + c];
                }
            }
            const double want = (sum / 9.0 * std::sqrt(static_cast<double>(D)) - bias[c]) * scale[c];
            if (!close(pooled[static_cast<size_t>(m) * D + c], want, 2e-5)) {
                std::printf("FAIL pool row %u c %u\n", m, c);
                ok = false;
            }
        }
    }

    std::vector<float> ones(D, 1.0f);
    Buffer bones = upload(device, ones.data(), ones.size() * sizeof(float));
    Buffer bnorm = device.create_buffer(static_cast<VkDeviceSize>(rows) * D * sizeof(float),
                                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    Kernel rms = device.create_kernel(vision_rms_norm_spv, sizeof(vision_rms_norm_spv) / sizeof(uint32_t), 3, sizeof(PushRms));
    const PushRms rms_push{0, D, 1e-6f, 1.0f};
    device.dispatch(rms, {&bp, &bones, &bnorm}, &rms_push, sizeof(rms_push), rows);
    const std::vector<float> normed = download(bnorm, static_cast<size_t>(rows) * D);
    for (uint32_t m = 0; m < rows; ++m) {
        double sums = 0.0;
        for (uint32_t c = 0; c < D; ++c) sums += static_cast<double>(pooled[m * D + c]) * pooled[m * D + c];
        const double inv = 1.0 / std::sqrt(sums / D + 1e-6);
        for (uint32_t c = 0; c < D; ++c) {
            if (!close(normed[m * D + c], pooled[m * D + c] * inv, 2e-5)) {
                std::printf("FAIL final rms row %u c %u\n", m, c);
                ok = false;
            }
        }
    }

    std::vector<uint16_t> proj_bits(static_cast<size_t>(out_dim) * D);
    std::vector<float> proj(proj_bits.size());
    for (size_t i = 0; i < proj.size(); ++i) {
        proj[i] = std::uniform_real_distribution<float>(-0.5f, 0.5f)(rng);
        proj_bits[i] = bf16_bits(proj[i]);
        proj[i] = bf16_value(proj_bits[i]);
    }
    const std::vector<uint32_t> packed = pack_bf16(proj_bits);
    Kernel gemm = device.create_kernel(gemm_bf16_spv, sizeof(gemm_bf16_spv) / sizeof(uint32_t), 3,
                                       sizeof(PushGemm));
    Buffer bw = upload(device, packed.data(), packed.size() * sizeof(uint32_t));
    Buffer bo = device.create_buffer(static_cast<VkDeviceSize>(rows) * out_dim * sizeof(float),
                                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    const PushGemm gemm_push{out_dim, D, 0, 0, D, 0, out_dim, rows};
    device.dispatch(gemm, {&bw, &bnorm, &bo}, &gemm_push, sizeof(gemm_push), out_dim);
    const std::vector<float> projected = download(bo, static_cast<size_t>(rows) * out_dim);
    for (uint32_t m = 0; m < rows; ++m) {
        for (uint32_t r = 0; r < out_dim; ++r) {
            double want = 0.0;
            for (uint32_t c = 0; c < D; ++c) want += static_cast<double>(proj[r * D + c]) * normed[m * D + c];
            if (!close(projected[m * out_dim + r], want, 3e-4)) {
                std::printf("FAIL projection row %u out %u\n", m, r);
                ok = false;
            }
        }
    }
    std::printf("pool/standardise/final RMS/BF16 projection: %ux%u -> %u rows x %u %s\n", pw, ph, rows, out_dim,
                ok ? "ok" : "FAILED");
    return ok;
}

}  // namespace

int main() {
    if (const char* mmproj = std::getenv("STRATA_VK_MMPROJ"); mmproj == nullptr || *mmproj == '\0') {
        std::printf("SKIPPED: STRATA_VK_MMPROJ is not set\n");
        return 77;
    }
    std::unique_ptr<Device> device;
    try {
        device = Device::create(-1);
    } catch (const std::exception& e) {
        std::printf("SKIPPED: no usable Vulkan compute device: %s\n", e.what());
        return 77;
    }
    std::mt19937 rng(20261130);
    bool ok = true;
    ok = test_gemm_bf16(*device, rng) && ok;
    ok = test_gemm_bf16_large(*device, rng) && ok;
    ok = test_patch_conv(*device, rng) && ok;
    ok = test_positions(*device, rng) && ok;
    ok = test_rms(*device, rng) && ok;
    ok = test_rms_large(*device, rng) && ok;
    ok = test_rope(*device, rng) && ok;
    ok = test_attention(*device, rng) && ok;
    ok = test_attention_large(*device, rng) && ok;
    ok = test_activation(*device, rng) && ok;
    ok = test_pool_projection(*device, rng) && ok;
    std::printf("%s\n", ok ? "PASSED" : "FAILED");
    return ok ? 0 : 1;
}
