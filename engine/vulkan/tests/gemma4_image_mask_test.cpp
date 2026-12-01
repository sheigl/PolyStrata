// gemma4_image_mask_test.cpp - W8 milestone 3, raw-embedding/mask half.
//
// The text attention mask is tested directly: an SWA image row with whole=1 sees a later image key, a full layer
// (whole=0) does not, and a text row after the image sees the image.  With STRATA_VK_MODEL it also runs four raw
// 2816-wide rows through Gemma4Model::forward_embeddings (whole=true), the API the image rows will use; no token table
// and no sqrt(n_embd) scale are in that path.  The marker/CLI/memory half is the next split story.
#include "gemma4_model.hpp"
#include "runtime.hpp"

#include "attn_batch.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {

using strata::vk::Buffer;
using strata::vk::Device;
using strata::vk::Kernel;

struct PushAttnBlocked {
    uint32_t n_kv, dim, n_head, per, pos0, n_tokens, window, ring, block_tokens, whole, whole_end;
};

Buffer upload(Device& device, const void* data, size_t bytes) {
    Buffer buffer = device.create_buffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    buffer.upload(data, bytes);
    return buffer;
}

std::vector<float> run_attention(Device& device, const std::vector<float>& q, const std::vector<float>& k,
                                 const std::vector<float>& v, uint32_t pos0, uint32_t n_tokens, bool whole,
                                 uint32_t whole_end) {
    const uint32_t dim = 4, n_head = 1, n_kv = 1, per = 1, block = 8;
    Kernel kernel = device.create_kernel(attn_batch_spv, sizeof(attn_batch_spv) / sizeof(uint32_t), 4,
                                         sizeof(PushAttnBlocked), {dim});
    Buffer bq = upload(device, q.data(), q.size() * sizeof(float));
    Buffer bk = upload(device, k.data(), k.size() * sizeof(float));
    Buffer bv = upload(device, v.data(), v.size() * sizeof(float));
    Buffer bo = device.create_buffer(static_cast<VkDeviceSize>(n_tokens) * n_head * dim * sizeof(float),
                                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    const PushAttnBlocked push{n_kv, dim, n_head, per, pos0, n_tokens, 4, 0, block,
                               whole ? 1u : 0u, whole ? whole_end : 0u};
    device.dispatch(kernel, {&bq, &bk, &bv, &bo}, &push, sizeof(push), n_head, (n_tokens + block - 1) / block);
    std::vector<float> out(static_cast<size_t>(n_tokens) * n_head * dim);
    bo.download(out.data(), out.size() * sizeof(float));
    return out;
}

bool finite(const std::vector<float>& values) {
    for (const float v : values) if (!std::isfinite(v)) return false;
    return true;
}

bool same(const std::vector<float>& a, const std::vector<float>& b, float tol = 1e-6f) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::fabs(a[i] - b[i]) > tol) return false;
    }
    return true;
}

}  // namespace

int main() {
    std::unique_ptr<Device> device;
    try {
        device = Device::create(-1);
    } catch (const std::exception& e) {
        std::printf("SKIPPED: no usable Vulkan compute device: %s\n", e.what());
        return 77;
    }

    // K and V for positions 0..11; the image occupies positions 4..6, and the key at position 6 is changed.
    const uint32_t cache = 12, dim = 4;
    std::vector<float> q(4, 1.0f);
    std::vector<float> k(cache * dim, 1.0f);
    std::vector<float> v(cache * dim);
    for (uint32_t p = 0; p < cache; ++p)
        for (uint32_t d = 0; d < dim; ++d) v[p * dim + d] = static_cast<float>(p) + 0.01f * static_cast<float>(d);

    std::vector<float> v_changed = v;
    for (uint32_t d = 0; d < dim; ++d) v_changed[6 * dim + d] += 10.0f;

    const auto image_whole = run_attention(*device, q, k, v, 4, 1, true, 6);
    const auto image_whole_changed = run_attention(*device, q, k, v_changed, 4, 1, true, 6);
    const auto image_causal = run_attention(*device, q, k, v, 4, 1, false, 0);
    const auto image_causal_changed = run_attention(*device, q, k, v_changed, 4, 1, false, 0);
    const auto text_after = run_attention(*device, q, k, v, 8, 1, false, 0);
    const auto text_after_changed = run_attention(*device, q, k, v_changed, 8, 1, false, 0);

    bool ok = true;
    if (same(image_whole, image_whole_changed)) {
        std::printf("FAIL: SWA image row did not see the later image key\n");
        ok = false;
    }
    if (!same(image_causal, image_causal_changed)) {
        std::printf("FAIL: full-layer image row saw the later image key\n");
        ok = false;
    }
    if (same(image_whole, image_causal)) {
        std::printf("FAIL: whole and causal image outputs are identical\n");
        ok = false;
    }
    if (same(text_after, text_after_changed)) {
        std::printf("FAIL: text row after the image did not see it: %.6g vs %.6g\n", text_after[0],
                    text_after_changed[0]);
        ok = false;
    }
    if (!finite(image_whole) || !finite(image_causal)) ok = false;
    std::printf("mask: SWA whole %s, full causal %s, text-after %s\n",
                same(image_whole, image_whole_changed) ? "FAILED" : "sees later row",
                same(image_causal, image_causal_changed) ? "ok" : "FAILED",
                same(text_after, text_after_changed) ? "FAILED" : "sees image");

    // The raw-row API, with the real text model: four verbatim 2816-wide rows at positions 0..3, whole=true.
    const char* model = std::getenv("STRATA_VK_MODEL");
    if (model != nullptr && *model != '\0') {
        try {
            const std::unique_ptr<strata::vk::gguf::File> file = strata::vk::gguf::File::open(model);
            strata::vk::Gemma4Params params;
            params.ctx = 32;
            params.prompt_batch = 32;
            params.expert_ram = false;
            params.expert_vram_mib = 4000;
            strata::vk::Gemma4Model m = strata::vk::Gemma4Model::load(*file, *device, params);
            const uint32_t n = 4;
            std::vector<float> rows(static_cast<size_t>(n) * m.n_embd());
            for (uint32_t t = 0; t < n; ++t) {
                for (uint32_t d = 0; d < m.n_embd(); ++d) {
                    // Distinctive, non-token-table values; row 0 starts at 1.0 so sqrt(2816) would be visible.
                    rows[static_cast<size_t>(t) * m.n_embd() + d] =
                        1.0f + static_cast<float>(t) * 0.125f + static_cast<float>(d % 29) * 0.03125f;
                }
            }
            std::vector<float> hidden, layer0;
            m.forward_embeddings(rows.data(), 0, n, true, &hidden, &layer0);
            const bool hidden_ok = hidden.size() == static_cast<size_t>(n) * m.n_embd() && finite(hidden);
            const bool layer0_ok = layer0.size() == rows.size() &&
                                   std::memcmp(layer0.data(), rows.data(), rows.size() * sizeof(float)) == 0;
            bool scale_ok = layer0_ok;
            if (layer0_ok) {
                const float scaled = rows[0] * std::sqrt(static_cast<float>(m.n_embd()));
                scale_ok = layer0[0] == rows[0] && layer0[0] != scaled;
                if (!scale_ok) {
                    std::printf("FAIL raw layer0: got %.9g, raw %.9g, sqrt-scaled %.9g\n", layer0[0], rows[0],
                                scaled);
                }
            } else if (!layer0.empty()) {
                size_t at = 0;
                while (at < layer0.size() && at < rows.size() && layer0[at] == rows[at]) ++at;
                std::printf("FAIL raw layer0: first difference at %zu: got %.9g, raw %.9g, sqrt-scaled raw %.9g\n",
                            at, at < layer0.size() ? layer0[at] : 0.0f, at < rows.size() ? rows[at] : 0.0f,
                            at < rows.size() ? rows[at] * std::sqrt(static_cast<float>(m.n_embd())) : 0.0f);
            }
            const bool raw_ok = hidden_ok && layer0_ok && scale_ok;
            std::printf("raw rows: %u x %u, hidden %zu, layer-0 residual %s (row 0 %.9g, sqrt-scale would be %.9g)\n",
                        n, m.n_embd(), hidden.size(), layer0_ok ? "bit-equal" : "FAILED", layer0.empty() ? 0.0f : layer0[0],
                        rows.empty() ? 0.0f : rows[0] * std::sqrt(static_cast<float>(m.n_embd())));
            ok = raw_ok && ok;
        } catch (const std::exception& e) {
            std::printf("SKIPPED: raw-row model arm: %s\n", e.what());
        }
    } else {
        std::printf("raw rows: NOT RUN (STRATA_VK_MODEL is not set)\n");
    }

    std::printf("%s\n", ok ? "PASSED" : "FAILED");
    return ok ? 0 : 1;
}
