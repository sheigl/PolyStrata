// gemma4_vision_encoder.cpp - see gemma4_vision_encoder.hpp.
//
// The graph follows llama.cpp's tools/mtmd/models/gemma4v.cpp and the contract in docs/VULKAN_NEXT.md: patch im2col
// and the F32 patch matrix, X then Y positions, 27 blocks with RMS norms, BF16 projections, per-head Q/K/V norms,
// 2-D NEOX RoPE, full bidirectional attention, the pre-FFN residual and the tanh-GELU FFN, then the 3x3 pool,
// sqrt(1152), standardisation, unweighted RMS and the input projection.  The fixed version is tanh-GELU + PAD_NONE.
#include "gemma4_vision_encoder.hpp"

#include "add.h"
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
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace strata::vk {
namespace {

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
struct PushAdd {
    uint32_t n;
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

constexpr uint32_t kPosGrid = 10240;

struct BlockBuffers {
    const Buffer* ln1 = nullptr;
    const Buffer* ln2 = nullptr;
    const Buffer* attn_post_norm = nullptr;
    const Buffer* ffn_post_norm = nullptr;
    const Buffer* attn_q_norm = nullptr;
    const Buffer* attn_k_norm = nullptr;
    const Buffer* attn_q = nullptr;
    const Buffer* attn_k = nullptr;
    const Buffer* attn_v = nullptr;
    const Buffer* attn_out = nullptr;
    const Buffer* ffn_gate = nullptr;
    const Buffer* ffn_up = nullptr;
    const Buffer* ffn_down = nullptr;
};

}  // namespace

struct Gemma4VisionEncoder::Impl {
    Device* device = nullptr;
    VisionSpec spec;
    std::vector<Buffer> weights;
    const Buffer* patch = nullptr;
    const Buffer* position = nullptr;
    const Buffer* std_bias = nullptr;
    const Buffer* std_scale = nullptr;
    const Buffer* input_projection = nullptr;
    std::vector<BlockBuffers> blocks;
    Buffer ones_head;
    Buffer ones_embd;
    Kernel gemm_f32;
    Kernel gemm_bf16;
    Kernel vision_rms;
    Kernel add;
    Kernel vision_gelu;
    Kernel position_k;
    Kernel rope;
    Kernel pool;
    uint64_t weight_bytes = 0;
    uint64_t work_bytes = 0;

    const Buffer& upload(const gguf::File& file, const gguf::Tensor& tensor) {
        std::vector<uint8_t> bytes = file.read(tensor);
        if (bytes.size() != tensor.bytes) {
            throw std::runtime_error("short read of " + tensor.name);
        }
        Buffer buffer = device->create_buffer(tensor.bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
        buffer.upload(bytes.data(), bytes.size());
        weights.push_back(std::move(buffer));
        weight_bytes += tensor.bytes;
        return weights.back();
    }
};

Gemma4VisionEncoder::Gemma4VisionEncoder(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Gemma4VisionEncoder::~Gemma4VisionEncoder() = default;
Gemma4VisionEncoder::Gemma4VisionEncoder(Gemma4VisionEncoder&&) noexcept = default;
Gemma4VisionEncoder& Gemma4VisionEncoder::operator=(Gemma4VisionEncoder&&) noexcept = default;

Gemma4VisionEncoder Gemma4VisionEncoder::load(const gguf::File& file, const Gemma4Vision& vision, Device& device) {
    auto impl = std::make_unique<Impl>();
    impl->device = &device;
    impl->spec = vision.spec();
    impl->weights.reserve(file.tensor_count());
    impl->blocks.resize(vision.blocks().size());

    impl->patch = &impl->upload(file, vision.patch_embd());
    impl->position = &impl->upload(file, vision.position_embd());
    impl->std_bias = &impl->upload(file, vision.std_bias());
    impl->std_scale = &impl->upload(file, vision.std_scale());
    impl->input_projection = &impl->upload(file, vision.input_projection());
    for (size_t i = 0; i < vision.blocks().size(); ++i) {
        const VisionBlock& src = vision.blocks()[i];
        BlockBuffers& dst = impl->blocks[i];
        dst.ln1 = &impl->upload(file, *src.ln1);
        dst.ln2 = &impl->upload(file, *src.ln2);
        dst.attn_post_norm = &impl->upload(file, *src.attn_post_norm);
        dst.ffn_post_norm = &impl->upload(file, *src.ffn_post_norm);
        dst.attn_q_norm = &impl->upload(file, *src.attn_q_norm);
        dst.attn_k_norm = &impl->upload(file, *src.attn_k_norm);
        dst.attn_q = &impl->upload(file, *src.attn_q);
        dst.attn_k = &impl->upload(file, *src.attn_k);
        dst.attn_v = &impl->upload(file, *src.attn_v);
        dst.attn_out = &impl->upload(file, *src.attn_out);
        dst.ffn_gate = &impl->upload(file, *src.ffn_gate);
        dst.ffn_up = &impl->upload(file, *src.ffn_up);
        dst.ffn_down = &impl->upload(file, *src.ffn_down);
    }
    if (impl->weights.size() != file.tensor_count()) {
        throw std::runtime_error("the vision encoder uploaded " + std::to_string(impl->weights.size()) +
                                 " tensors, the mmproj has " + std::to_string(file.tensor_count()));
    }

    std::vector<float> ones_head(impl->spec.head_dim, 1.0f);
    std::vector<float> ones_embd(impl->spec.n_embd, 1.0f);
    impl->ones_head = device.create_buffer(ones_head.size() * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                           false);
    impl->ones_embd = device.create_buffer(ones_embd.size() * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                           false);
    impl->ones_head.upload(ones_head.data(), ones_head.size() * sizeof(float));
    impl->ones_embd.upload(ones_embd.data(), ones_embd.size() * sizeof(float));

    impl->gemm_f32 = device.create_kernel(gemm_f32_spv, sizeof(gemm_f32_spv) / sizeof(uint32_t), 3, sizeof(PushGemm));
    impl->gemm_bf16 = device.create_kernel(gemm_bf16_spv, sizeof(gemm_bf16_spv) / sizeof(uint32_t), 3,
                                           sizeof(PushGemm));
    impl->vision_rms = device.create_kernel(vision_rms_norm_spv, sizeof(vision_rms_norm_spv) / sizeof(uint32_t), 3,
                                            sizeof(PushRms));
    impl->add = device.create_kernel(add_spv, sizeof(add_spv) / sizeof(uint32_t), 3, sizeof(PushAdd));
    impl->vision_gelu = device.create_kernel(vision_geglu_mul_spv,
                                             sizeof(vision_geglu_mul_spv) / sizeof(uint32_t), 3, sizeof(PushGelu));
    impl->position_k = device.create_kernel(vision_position_spv, sizeof(vision_position_spv) / sizeof(uint32_t), 3,
                                            sizeof(PushPosition));
    impl->rope = device.create_kernel(vision_rope_spv, sizeof(vision_rope_spv) / sizeof(uint32_t), 1,
                                      sizeof(PushRope));
    impl->pool = device.create_kernel(vision_pool_spv, sizeof(vision_pool_spv) / sizeof(uint32_t), 4,
                                      sizeof(PushPool));
    return Gemma4VisionEncoder(std::move(impl));
}

uint64_t Gemma4VisionEncoder::weight_bytes() const { return impl_->weight_bytes; }
uint64_t Gemma4VisionEncoder::work_bytes() const { return impl_->work_bytes; }

bool Gemma4VisionEncoder::encode(const VisionPrepared& prepared, VisionEmbedding& out, std::string& err) {
    Impl& m = *impl_;
    const uint32_t D = m.spec.n_embd;
    const uint32_t F = m.spec.n_ff;
    const uint32_t H = m.spec.n_head;
    const uint32_t HD = m.spec.head_dim;
    const uint32_t P = m.spec.patch;
    const uint32_t align = P * m.spec.n_merge;
    if (prepared.width <= 0 || prepared.height <= 0 || prepared.width % align != 0 || prepared.height % align != 0 ||
        prepared.chw.size() != static_cast<size_t>(prepared.width) * prepared.height * 3) {
        err = "the prepared image is not a 48-aligned CHW picture";
        return false;
    }
    const uint32_t pw = prepared.width / P;
    const uint32_t ph = prepared.height / P;
    const uint32_t N = pw * ph;
    const uint32_t M = prepared.rows;
    const uint32_t grid_x = pw / m.spec.n_merge;
    if (N == 0 || M != grid_x * (ph / m.spec.n_merge) || M != static_cast<uint32_t>(prepared.nx) ||
        prepared.ny != 1) {
        err = "the prepared image's row count does not match its 48-pixel grid";
        return false;
    }
    if (N > 10080) {
        err = "the prepared image has " + std::to_string(N) + " patches; this encoder's attention cap is 10080";
        return false;
    }

    try {
        m.work_bytes = 0;
        auto make = [&](size_t floats) {
            const VkDeviceSize bytes = static_cast<VkDeviceSize>(floats) * sizeof(float);
            m.work_bytes += bytes;
            return m.device->create_buffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
        };
        auto groups = [](size_t n) { return static_cast<uint32_t>((n + 255) / 256); };

        Buffer im2col = make(static_cast<size_t>(N) * 3 * P * P);
        Buffer hidden = make(static_cast<size_t>(N) * D);
        Buffer hidden2 = make(static_cast<size_t>(N) * D);
        Buffer norm = make(static_cast<size_t>(N) * D);
        Buffer q = make(static_cast<size_t>(N) * D);
        Buffer k = make(static_cast<size_t>(N) * D);
        Buffer v = make(static_cast<size_t>(N) * D);
        Buffer qn = make(static_cast<size_t>(N) * D);
        Buffer kn = make(static_cast<size_t>(N) * D);
        Buffer vn = make(static_cast<size_t>(N) * D);
        Buffer ctx = make(static_cast<size_t>(N) * D);
        Buffer tmp = make(static_cast<size_t>(N) * D);
        Buffer tmp2 = make(static_cast<size_t>(N) * D);
        Buffer gate = make(static_cast<size_t>(N) * F);
        Buffer up = make(static_cast<size_t>(N) * F);
        Buffer act = make(static_cast<size_t>(N) * F);
        Buffer pooled = make(static_cast<size_t>(M) * D);
        Buffer pooled_norm = make(static_cast<size_t>(M) * D);
        Buffer projected = make(static_cast<size_t>(M) * m.spec.projection_dim);

        std::vector<float> im2col_host(static_cast<size_t>(N) * 3 * P * P);
        const size_t plane = static_cast<size_t>(prepared.width) * prepared.height;
        for (uint32_t t = 0; t < N; ++t) {
            const uint32_t px = t % pw, py = t / pw;
            for (uint32_t c = 0; c < 3; ++c) {
                for (uint32_t ky = 0; ky < P; ++ky) {
                    for (uint32_t kx = 0; kx < P; ++kx) {
                        im2col_host[static_cast<size_t>(t) * 3 * P * P + c * P * P + ky * P + kx] =
                            prepared.chw[static_cast<size_t>(c) * plane +
                                         static_cast<size_t>(py * P + ky) * prepared.width + px * P + kx];
                    }
                }
            }
        }
        im2col.upload(im2col_host.data(), im2col_host.size() * sizeof(float));

        const Kernel attention = m.device->create_kernel(
            vision_attention_spv, sizeof(vision_attention_spv) / sizeof(uint32_t), 4, sizeof(PushAttention),
            {N, HD});

        const auto gemm = [&](const Kernel& kernel, const Buffer& weight, const Buffer& x, Buffer& y, uint32_t rows,
                              uint32_t kdim, uint32_t x_stride, uint32_t y_stride, uint32_t tokens) {
            const PushGemm push{rows, kdim, 0, 0, x_stride, 0, y_stride, tokens};
            m.device->sequence_dispatch(kernel, {&weight, &x, &y}, &push, sizeof(push), rows);
        };
        const auto rms = [&](const Buffer& x, const Buffer& weight, Buffer& y, uint32_t rows, uint32_t n) {
            constexpr uint32_t kRmsChunk = 32768;
            for (uint32_t r0 = 0; r0 < rows; r0 += kRmsChunk) {
                const uint32_t count = std::min(kRmsChunk, rows - r0);
                const PushRms push{r0, n, m.spec.eps, 1.0f};
                m.device->sequence_dispatch(m.vision_rms, {&x, &weight, &y}, &push, sizeof(push), count);
            }
        };
        const auto add = [&](const Buffer& a, const Buffer& b, Buffer& result, size_t n) {
            const PushAdd push{static_cast<uint32_t>(n)};
            m.device->sequence_dispatch(m.add, {&a, &b, &result}, &push, sizeof(push), groups(n));
        };
        const auto rope = [&](Buffer& x) {
            constexpr uint32_t kRopeChunk = 512;
            for (uint32_t t0 = 0; t0 < N; t0 += kRopeChunk) {
                const uint32_t count = std::min(kRopeChunk, N - t0);
                const PushRope push{t0, N, pw, H, HD, m.spec.rope_theta};
                m.device->sequence_dispatch(m.rope, {&x}, &push, sizeof(push), count * H);
            }
        };

        try {
            m.device->sequence_begin();
            gemm(m.gemm_f32, *m.patch, im2col, hidden, D, 3 * P * P, 3 * P * P, D, N);
            {
                const PushPosition push{N, D, pw, kPosGrid};
                m.device->sequence_dispatch(m.position_k, {&hidden, m.position, &hidden2}, &push, sizeof(push),
                                            groups(static_cast<size_t>(N) * D));
                std::swap(hidden, hidden2);
            }
            m.device->sequence_end();

            for (uint32_t il = 0; il < m.spec.n_layers; ++il) {
                m.device->sequence_begin();
                const BlockBuffers& b = m.blocks[il];
                rms(hidden, *b.ln1, norm, N, D);
                gemm(m.gemm_bf16, *b.attn_q, norm, q, D, D, D, D, N);
                gemm(m.gemm_bf16, *b.attn_k, norm, k, D, D, D, D, N);
                gemm(m.gemm_bf16, *b.attn_v, norm, v, D, D, D, D, N);
                rms(q, *b.attn_q_norm, qn, N * H, HD);
                rms(k, *b.attn_k_norm, kn, N * H, HD);
                rms(v, m.ones_head, vn, N * H, HD);
                rope(qn);
                rope(kn);
                const PushAttention push{N, H, D};
                m.device->sequence_dispatch(attention, {&qn, &kn, &vn, &ctx}, &push, sizeof(push),
                                            (N + 7) / 8, H);
                gemm(m.gemm_bf16, *b.attn_out, ctx, tmp, D, D, D, D, N);
                rms(tmp, *b.attn_post_norm, tmp2, N, D);
                add(hidden, tmp2, hidden2, static_cast<size_t>(N) * D);
                std::swap(hidden, hidden2);
                rms(hidden, *b.ln2, norm, N, D);
                gemm(m.gemm_bf16, *b.ffn_gate, norm, gate, F, D, D, F, N);
                gemm(m.gemm_bf16, *b.ffn_up, norm, up, F, D, D, F, N);
                {
                    const uint32_t total = static_cast<uint32_t>(static_cast<size_t>(N) * F);
                    constexpr uint32_t kGeluChunk = 8u << 20;
                    for (uint32_t off = 0; off < total; off += kGeluChunk) {
                        const uint32_t count = std::min(kGeluChunk, total - off);
                        const PushGelu push{total, off};
                        m.device->sequence_dispatch(m.vision_gelu, {&gate, &up, &act}, &push, sizeof(push),
                                                    (count + 255) / 256);
                    }
                }
                gemm(m.gemm_bf16, *b.ffn_down, act, tmp, D, F, F, D, N);
                m.device->sequence_end();
                m.device->sequence_begin();
                rms(tmp, *b.ffn_post_norm, tmp2, N, D);
                m.device->sequence_end();
                m.device->sequence_begin();
                add(hidden, tmp2, hidden2, static_cast<size_t>(N) * D);
                std::swap(hidden, hidden2);
                m.device->sequence_end();
            }

            m.device->sequence_begin();
            {
                const PushPool push{pw, D, grid_x, M};
                m.device->sequence_dispatch(m.pool, {&hidden, m.std_bias, m.std_scale, &pooled}, &push, sizeof(push),
                                            groups(static_cast<size_t>(M) * D));
            }
            rms(pooled, m.ones_embd, pooled_norm, M, D);
            gemm(m.gemm_bf16, *m.input_projection, pooled_norm, projected, m.spec.projection_dim, D, D,
                 m.spec.projection_dim, M);
            m.device->sequence_end();
        } catch (...) {
            try {
                m.device->sequence_end();
            } catch (...) {
            }
            throw;
        }

        out.rows = static_cast<int>(M);
        out.nx = static_cast<int>(M);
        out.ny = 1;
        out.dim = static_cast<int>(m.spec.projection_dim);
        out.values.resize(static_cast<size_t>(M) * m.spec.projection_dim);
        projected.download(out.values.data(), out.values.size() * sizeof(float));
        return true;
    } catch (const std::exception& e) {
        err = std::string("vision encoder: ") + e.what();
        return false;
    }
}

bool write_sve(const std::string& path, const VisionEmbedding& embedding, std::string& err) {
    if (embedding.rows <= 0 || embedding.dim <= 0 ||
        embedding.values.size() != static_cast<size_t>(embedding.rows) * embedding.dim) {
        err = "the SVE embedding has an invalid shape";
        return false;
    }
    if (embedding.nx <= 0 || embedding.ny <= 0 || embedding.nx * embedding.ny != embedding.rows) {
        err = "the SVE embedding's nx * ny does not equal its rows";
        return false;
    }
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        err = "cannot write " + path;
        return false;
    }
    const int32_t header[5] = {0x31455653, embedding.rows, embedding.nx, embedding.ny, embedding.dim};
    out.write(reinterpret_cast<const char*>(header), sizeof(header));
    out.write(reinterpret_cast<const char*>(embedding.values.data()),
              static_cast<std::streamsize>(embedding.values.size() * sizeof(float)));
    if (!out) {
        err = "short write of " + path;
        return false;
    }
    return true;
}

}  // namespace strata::vk
