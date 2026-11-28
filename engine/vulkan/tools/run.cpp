// run.cpp - strata_vulkan_run: Inkling 2 Mini on the Vulkan port, a prompt in and text out.
//
//   strata_vulkan_run --model MODEL.gguf [--prompt "text"] [-n 32] [--temp 0.8] [--top-k 40] [--top-p 0.95]
//                     [--ctx 512] [--device N] [--tokens id,id,...]
//
// The model is loaded once: every layer's projections, the attention, FFN and loop tensors and the output head stay
// on the card; an expert's slice is read from the file when the router picks it, so the 17.8 GB of experts never
// need to fit in VRAM.  The 48 visits of the loop (layers 0 to 5, the core 6 to 17 three times, then 18 to 23) each
// keep their own KV rows and convolution states for the whole conversation, and each token's position walks them.
//
// A prompt is prefilled one token at a time (no batched GEMM yet), its last position's logits are sampled with the
// file's own sampling settings (or the flags), and every picked token is decoded and written out as it comes.
#include "gguf.hpp"
#include "runtime.hpp"
#include "tokenizer.hpp"

#include "attention_rel.h"
#include "cat_norm.h"
#include "conv_add.h"
#include "embed_q4k.h"
#include "gate.h"
#include "matvec_bf16.h"
#include "matvec_f32.h"
#include "matvec_q4_k.h"
#include "matvec_q5_0.h"
#include "matvec_q6_k.h"
#include "matvec_q8_0.h"
#include "mix.h"
#include "moe_sum.h"
#include "qkv_prep.h"
#include "rms_norm.h"
#include "router_topk.h"
#include "situ_mul.h"
#include "softcap.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

using strata::vk::Buffer;
using strata::vk::Device;
using strata::vk::Kernel;
using strata::vk::Tokenizer;
using strata::vk::gguf::File;
using strata::vk::gguf::Tensor;
using strata::vk::gguf::Type;
using strata::vk::gguf::type_name;

enum Kind { kF32, kBF16, kQ8_0, kQ5_0, kQ4_K, kQ6_K };

Kind kind_of(Type type) {
    switch (type) {
        case Type::F32: return kF32;
        case Type::BF16: return kBF16;
        case Type::Q8_0: return kQ8_0;
        case Type::Q5_0: return kQ5_0;
        case Type::Q4_K: return kQ4_K;
        case Type::Q6_K: return kQ6_K;
        default: throw std::runtime_error(std::string("no shader for ") + type_name(type));
    }
}

uint32_t spec_words(Kind kind, uint32_t k) {
    switch (kind) {
        case kQ8_0: return (k / 32 * 34 + 3) / 4;
        case kQ5_0: return (k / 32 * 22 + 3) / 4;
        case kQ4_K: return k / 256 * 36;
        case kQ6_K: return (k / 256 * 210 + 3) / 4;
        default: return 0;
    }
}

// One weight matrix: the file's blocks (kept on the host for the expert stacks, uploaded for the rest).
struct Mat {
    Kind kind = kF32;
    uint32_t rows = 0;
    uint32_t k = 0;
    size_t row_bytes = 0;
    std::vector<uint8_t> bytes;
    Buffer device;
    const File* file = nullptr;
    const Tensor* tensor = nullptr;

    std::vector<uint8_t> rows_at(uint32_t first, uint32_t count) const {
        return file->read(*tensor, static_cast<uint64_t>(first) * row_bytes, static_cast<uint64_t>(count) * row_bytes);
    }
};

struct PushMatvec {
    uint32_t rows;
    uint32_t k;
    uint32_t row0 = 0;
    uint32_t x_base = 0;
    uint32_t y_base = 0;
};
struct PushRms {
    uint32_t n;
    float eps;
    float scale;
};
struct PushPrep {
    uint32_t n_head;
    uint32_t n_kv;
    uint32_t dim;
    uint32_t n_rel;
    uint32_t taps;
    uint32_t pos;
    uint32_t ring;
    uint32_t k_base;
    uint32_t v_base;
    uint32_t has_dyn;
    float eps;
    float qk_thr;
    float rel_thr;
    float alpha;
    float log_floor;
    float k_norm;
    float v_norm;
};
struct PushAttn {
    uint32_t n_kv;
    uint32_t dim;
    uint32_t n_rel;
    uint32_t pos;
    uint32_t window;
    uint32_t cap;
    uint32_t rel_extent;
    uint32_t k_base;
    uint32_t v_base;
    uint32_t per;
    uint32_t use_gate;
    float scale;
};
struct PushMix {
    uint32_t n_states;
    uint32_t n_query;
    uint32_t n_embd;
    uint32_t flags;
    float eps;
};
struct PushConvAdd {
    uint32_t channels;
    uint32_t taps;
    uint32_t mode;
    float norm;
};
struct PushSitu {
    uint32_t n;
    float beta;
    float lb;
};
struct PushMoeSum {
    uint32_t n;
    uint32_t n_used;
};
struct PushRouter {
    uint32_t n_expert;
    uint32_t n_used;
    float scale;
    uint32_t has_bias;
};
struct PushSoftcap {
    uint32_t n;
    float cap;
};

struct Ctl {
    Mat gain, forget, down;
    Buffer b_gain, b_forget, b_down;
    uint32_t rank = 0;
};

struct Layer {
    bool swa = true;
    uint32_t n_head = 0, n_kv = 0;
    std::vector<float> norm[3];
    std::vector<float> attn_query[3];
    std::vector<float> ffn_query, ffn_norm;
    std::vector<float> q_clip, rel_clip, rel_bias, k_conv, v_conv, a_conv, f_conv;
    std::vector<float> gate_inp, probs_b;
    Mat q, k, v, rel, gate, wo, sink, gu, down, kdyn, vdyn, router;
    Buffer b_norm[3], b_attn_query[3], b_ffn_query, b_ffn_norm, b_q_clip, b_rel_clip, b_rel_bias, b_k_conv, b_v_conv,
        b_a_conv, b_f_conv, b_gate_inp, b_probs_b;
    Ctl ctl[4];
    Buffer b_msg_query;
    uint32_t n_msg_query = 1;
};

struct Slot {
    Buffer keys, vals, kstate, vstate, astate, fstate;
};

// The sampler's settings, the file's or the flags'.
struct Sampling {
    float temp = 0.8f;
    uint32_t top_k = 40;
    float top_p = 0.95f;
    float min_p = 0.0f;
    uint64_t seed = 0x9E3779B97F4A7C15ull;
};

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::string model_path;
    std::string prompt = "Hello";
    std::vector<int32_t> prompt_ids;
    int device_index = -1;
    uint32_t generate = 32;
    uint32_t ctx = 512;
    float temp = -1.0f, top_p = -1.0f, min_p = -1.0f;
    int32_t top_k = -1;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const auto value = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "%s needs a value\n", name);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--model") {
            model_path = value("--model");
        } else if (a == "--prompt") {
            prompt = value("--prompt");
        } else if (a == "-n" || a == "--tokens-out") {
            generate = static_cast<uint32_t>(std::strtoul(value("-n"), nullptr, 10));
        } else if (a == "--temp") {
            temp = std::strtof(value("--temp"), nullptr);
        } else if (a == "--top-k") {
            top_k = static_cast<int32_t>(std::strtol(value("--top-k"), nullptr, 10));
        } else if (a == "--top-p") {
            top_p = std::strtof(value("--top-p"), nullptr);
        } else if (a == "--min-p") {
            min_p = std::strtof(value("--min-p"), nullptr);
        } else if (a == "--ctx") {
            ctx = static_cast<uint32_t>(std::strtoul(value("--ctx"), nullptr, 10));
        } else if (a == "--device") {
            device_index = std::atoi(value("--device"));
        } else if (a == "--tokens") {
            const char* s = value("--tokens");
            char* end = nullptr;
            for (;;) {
                const long v = std::strtol(s, &end, 10);
                prompt_ids.push_back(static_cast<int32_t>(v));
                if (*end != ',') break;
                s = end + 1;
            }
        } else {
            std::fprintf(stderr,
                         "usage: %s --model MODEL.gguf [--prompt text] [-n N] [--temp T] [--top-k K] [--top-p P]\n"
                         "          [--ctx N] [--device N] [--tokens id,id,...]\n",
                         argv[0]);
            return 2;
        }
    }
    if (model_path.empty()) {
        std::fprintf(stderr, "usage: %s --model MODEL.gguf [--prompt text] ...\n", argv[0]);
        return 2;
    }

    std::unique_ptr<File> file;
    try {
        file = File::open(model_path);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "cannot read the model: %s\n", error.what());
        return 1;
    }
    const File& f = *file;
    const std::string arch = f.architecture() + ".";
    const uint32_t n_embd = static_cast<uint32_t>(f.meta_u64(arch + "embedding_length"));
    const uint32_t dim = static_cast<uint32_t>(f.meta_u64(arch + "attention.key_length"));
    const uint32_t n_rel = static_cast<uint32_t>(f.meta_u64(arch + "attention.relative_length"));
    const uint32_t taps = static_cast<uint32_t>(f.meta_u64(arch + "shortconv.l_cache"));
    const uint32_t window = static_cast<uint32_t>(f.meta_u64(arch + "attention.sliding_window"));
    const float qk_thr = f.meta_f32(arch + "attention.qk_clip");
    const float rel_thr = f.meta_f32(arch + "attention.relative_clip");
    const float log_floor = static_cast<float>(f.meta_u64(arch + "attention.log_scale_floor"));
    const float log_alpha = f.meta_f32(arch + "attention.log_scale_alpha");
    const float eps = f.meta_f32(arch + "attention.layer_norm_rms_epsilon");
    const float situ_beta = f.meta_f32(arch + "activation.situ_beta");
    const float situ_lb = f.meta_f32(arch + "activation.situ_linear_beta");
    const uint32_t n_expert = static_cast<uint32_t>(f.meta_u64(arch + "expert_count"));
    const uint32_t n_used = static_cast<uint32_t>(f.meta_u64(arch + "expert_used_count"));
    const uint32_t blk = static_cast<uint32_t>(f.meta_u64(arch + "attn_res.block_size"));
    const float w_scale = f.meta_f32(arch + "expert_weights_scale");
    const float softcap = f.meta_f32(arch + "final_logit_softcapping");
    const auto heads = f.meta_array(arch + "attention.head_count");
    const auto kv_heads = f.meta_array(arch + "attention.head_count_kv");
    const auto pattern = f.meta_array(arch + "attention.sliding_window_pattern");
    const Tensor* down0 = f.find("blk.0.ffn_down_exps.weight");
    const Tensor* relb0 = f.find("blk.0.attn_rel_bias.weight");
    const Tensor* ow = f.find("output.weight");
    const Tensor* ew = f.find("token_embd.weight");
    if (down0 == nullptr || relb0 == nullptr || ow == nullptr || ew == nullptr) {
        std::fprintf(stderr, "the file is not an Inkling 2 file this program knows\n");
        return 1;
    }
    const uint32_t n_layers = static_cast<uint32_t>(f.block_count());
    const uint32_t n_ff = static_cast<uint32_t>(down0->dims[0]);
    const uint32_t rel_extent = static_cast<uint32_t>(relb0->dims[1]);
    const uint32_t vocab = static_cast<uint32_t>(ow->dims[1]);
    if (ctx > window) {
        std::fprintf(stderr, "--ctx %u is above the %u-row window this build's attention covers\n", ctx, window);
        ctx = window;
    }
    if (heads.size() < n_layers || kv_heads.size() < n_layers || pattern.size() < n_layers) {
        std::fprintf(stderr, "the file's head counts are short\n");
        return 1;
    }
    if (temp < 0.0f) temp = f.meta_f32("general.sampling.temp", 0.8f);
    if (top_k < 0) top_k = static_cast<int32_t>(f.meta_u64("general.sampling.top_k", 40));
    if (top_p < 0.0f) top_p = f.meta_f32("general.sampling.top_p", 0.95f);
    if (min_p < 0.0f) min_p = f.meta_f32("general.sampling.min_p", 0.0f);
    Sampling sampling;
    sampling.temp = temp;
    sampling.top_k = static_cast<uint32_t>(std::max(0, top_k));
    sampling.top_p = top_p;
    sampling.min_p = min_p;

    std::unique_ptr<Device> dev;
    try {
        dev = Device::create(device_index);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "SKIPPED: no usable Vulkan compute device: %s\n", error.what());
        return 77;
    }
    if ((dev->subgroup_operations() & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) == 0) {
        std::fprintf(stderr, "SKIPPED: %s has no subgroup arithmetic\n", dev->name().c_str());
        return 77;
    }

    const VkBufferUsageFlags kAny = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                    VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    auto make = [&](size_t bytes) -> Buffer { return dev->create_buffer(bytes, kAny, false); };
    auto upload = [&](const void* data, size_t bytes) -> Buffer {
        Buffer b = dev->create_buffer(bytes, kAny, false);
        b.upload(data, bytes);
        return b;
    };
    auto f32_tensor = [&](const std::string& name, std::vector<float>& out) {
        const Tensor* t = f.find(name);
        if (t == nullptr || t->type != Type::F32) {
            throw std::runtime_error(name + " is missing or not F32");
        }
        const auto bytes = f.read(*t);
        out.assign(bytes.size() / sizeof(float), 0.0f);
        std::memcpy(out.data(), bytes.data(), out.size() * sizeof(float));
    };
    auto mat = [&](const std::string& name, uint32_t rows, uint32_t k) {
        const Tensor* t = f.find(name);
        if (t == nullptr) {
            throw std::runtime_error(name + " is missing");
        }
        Mat out;
        out.kind = kind_of(t->type);
        out.k = k;
        out.rows = rows;
        const uint32_t values =
            (out.kind == kQ4_K || out.kind == kQ6_K) ? 256u : (out.kind == kQ8_0 || out.kind == kQ5_0) ? 32u : 1u;
        const uint32_t bytes = out.kind == kQ4_K ? 144u
                              : out.kind == kQ6_K ? 210u
                              : out.kind == kQ8_0 ? 34u
                              : out.kind == kQ5_0 ? 22u
                              : out.kind == kBF16 ? 2u
                                                  : 4u;
        out.row_bytes = (k / values) * bytes;
        if (t->dims.size() >= 3) {
            out.file = &f;
            out.tensor = t;
            return out;
        }
        out.bytes = f.read(*t);
        out.bytes.resize(static_cast<size_t>(rows) * out.row_bytes);
        return out;
    };

    std::map<std::pair<int, uint32_t>, Kernel> matvec_cache;
    auto matvec_kernel = [&](Kind kind, uint32_t k) -> Kernel& {
        const auto key = std::make_pair(static_cast<int>(kind), k);
        auto it = matvec_cache.find(key);
        if (it != matvec_cache.end()) {
            return it->second;
        }
        const uint32_t* spirv = matvec_q8_0_spv;
        size_t words = sizeof(matvec_q8_0_spv) / sizeof(uint32_t);
        if (kind == kQ4_K) {
            spirv = matvec_q4_k_spv;
            words = sizeof(matvec_q4_k_spv) / sizeof(uint32_t);
        } else if (kind == kQ5_0) {
            spirv = matvec_q5_0_spv;
            words = sizeof(matvec_q5_0_spv) / sizeof(uint32_t);
        } else if (kind == kQ6_K) {
            spirv = matvec_q6_k_spv;
            words = sizeof(matvec_q6_k_spv) / sizeof(uint32_t);
        } else if (kind == kBF16) {
            spirv = matvec_bf16_spv;
            words = sizeof(matvec_bf16_spv) / sizeof(uint32_t);
        } else if (kind == kF32) {
            spirv = matvec_f32_spv;
            words = sizeof(matvec_f32_spv) / sizeof(uint32_t);
        }
        return matvec_cache
            .emplace(key, dev->create_kernel(spirv, words, 3, sizeof(PushMatvec), {spec_words(kind, k)}))
            .first->second;
    };

    Kernel kn_rms = dev->create_kernel(rms_norm_spv, sizeof(rms_norm_spv) / sizeof(uint32_t), 3, sizeof(PushRms));
    Kernel kn_prep = dev->create_kernel(qkv_prep_spv, sizeof(qkv_prep_spv) / sizeof(uint32_t), 14, sizeof(PushPrep));
    Kernel kn_attn = dev->create_kernel(attention_rel_spv, sizeof(attention_rel_spv) / sizeof(uint32_t), 8,
                                        sizeof(PushAttn), {window});
    Kernel kn_mix = dev->create_kernel(mix_spv, sizeof(mix_spv) / sizeof(uint32_t), 10, sizeof(PushMix));
    Kernel kn_conv = dev->create_kernel(conv_add_spv, sizeof(conv_add_spv) / sizeof(uint32_t), 6, sizeof(PushConvAdd));
    Kernel kn_situ = dev->create_kernel(situ_mul_spv, sizeof(situ_mul_spv) / sizeof(uint32_t), 3, sizeof(PushSitu));
    Kernel kn_sum = dev->create_kernel(moe_sum_spv, sizeof(moe_sum_spv) / sizeof(uint32_t), 3, sizeof(PushMoeSum));
    Kernel kn_route =
        dev->create_kernel(router_topk_spv, sizeof(router_topk_spv) / sizeof(uint32_t), 4, sizeof(PushRouter));
    Kernel kn_cat = dev->create_kernel(cat_norm_spv, sizeof(cat_norm_spv) / sizeof(uint32_t), 3, 2 * sizeof(uint32_t));
    Kernel kn_gate = dev->create_kernel(gate_spv, sizeof(gate_spv) / sizeof(uint32_t), 5, 2 * sizeof(uint32_t));
    Kernel kn_embed = dev->create_kernel(embed_q4k_spv, sizeof(embed_q4k_spv) / sizeof(uint32_t), 2,
                                         sizeof(PushMatvec), {spec_words(kQ4_K, n_embd)});
    Kernel kn_cap = dev->create_kernel(softcap_spv, sizeof(softcap_spv) / sizeof(uint32_t), 2, 8);

    // --- the layers
    std::vector<Layer> stack(n_layers);
    try {
        for (uint32_t il = 0; il < n_layers; ++il) {
            Layer& L = stack[il];
            L.swa = pattern[il] != 0;
            L.n_head = static_cast<uint32_t>(heads[il]);
            L.n_kv = static_cast<uint32_t>(kv_heads[il]);
            const std::string b = "blk." + std::to_string(il) + ".";
            if (L.swa) {
                f32_tensor(b + "attn_norm.weight", L.norm[0]);
            } else {
                f32_tensor(b + "attn_q_inp_norm.weight", L.norm[0]);
                f32_tensor(b + "attn_k_inp_norm.weight", L.norm[1]);
                f32_tensor(b + "attn_v_inp_norm.weight", L.norm[2]);
            }
            if (il > 0) {
                std::vector<float> query;
                f32_tensor(b + "attn_res_query.weight", query);
                L.n_msg_query = static_cast<uint32_t>(query.size() / n_embd);
                for (uint32_t j = 0; j < L.n_msg_query; ++j) {
                    L.attn_query[j].assign(query.begin() + j * n_embd, query.begin() + (j + 1) * n_embd);
                }
            }
            f32_tensor(b + "ffn_res_query.weight", L.ffn_query);
            f32_tensor(b + "ffn_norm.weight", L.ffn_norm);
            f32_tensor(b + "attn_q_clip.weight", L.q_clip);
            f32_tensor(b + "attn_rel_clip.weight", L.rel_clip);
            f32_tensor(b + "attn_rel_bias.weight", L.rel_bias);
            f32_tensor(b + "attn_k_conv.weight", L.k_conv);
            f32_tensor(b + "attn_v_conv.weight", L.v_conv);
            f32_tensor(b + "attn_post_conv.weight", L.a_conv);
            f32_tensor(b + "ffn_post_conv.weight", L.f_conv);
            f32_tensor(b + "ffn_gate_inp.weight", L.gate_inp);
            f32_tensor(b + "exp_probs_b.bias", L.probs_b);
            L.q = mat(b + "attn_q.weight", L.n_head * dim, n_embd);
            L.k = mat(b + "attn_k.weight", L.n_kv * dim, n_embd);
            L.v = mat(b + "attn_v.weight", L.n_kv * dim, n_embd);
            L.rel = mat(b + "attn_rel.weight", L.n_head * n_rel, n_embd);
            L.gate = mat(b + "attn_gate.weight", L.n_head * dim, n_embd);
            L.wo = mat(b + "attn_output.weight", n_embd, L.n_head * dim);
            L.sink = mat(b + "attn_sink_proj.weight", L.n_head, n_embd);
            L.gu = mat(b + "ffn_gate_up_exps.weight", 2 * n_ff, n_embd);
            L.down = mat(b + "ffn_down_exps.weight", n_embd, n_ff);
            if (!L.swa) {
                L.kdyn = mat(b + "attn_k_conv_proj.weight", L.n_kv * taps, n_embd);
                L.vdyn = mat(b + "attn_v_conv_proj.weight", L.n_kv * taps, n_embd);
            }
            L.router.kind = kF32;
            L.router.k = n_embd;
            L.router.rows = n_expert;
            L.router.row_bytes = sizeof(float) * n_embd;
            L.router.bytes.resize(sizeof(float) * L.gate_inp.size());
            std::memcpy(L.router.bytes.data(), L.gate_inp.data(), L.router.bytes.size());
            for (auto* m2 : {&L.q, &L.k, &L.v, &L.rel, &L.gate, &L.wo, &L.sink, &L.router}) {
                m2->device = upload(m2->bytes.data(), m2->bytes.size());
            }
            if (!L.swa) {
                for (auto* m2 : {&L.kdyn, &L.vdyn}) {
                    m2->device = upload(m2->bytes.data(), m2->bytes.size());
                }
            }
            L.b_norm[0] = upload(L.norm[0].data(), sizeof(float) * L.norm[0].size());
            if (!L.swa) {
                L.b_norm[1] = upload(L.norm[1].data(), sizeof(float) * L.norm[1].size());
                L.b_norm[2] = upload(L.norm[2].data(), sizeof(float) * L.norm[2].size());
            }
            for (uint32_t j = 0; j < L.n_msg_query; ++j) {
                if (!L.attn_query[j].empty()) {
                    L.b_attn_query[j] = upload(L.attn_query[j].data(), sizeof(float) * L.attn_query[j].size());
                }
            }
            L.b_ffn_query = upload(L.ffn_query.data(), sizeof(float) * L.ffn_query.size());
            L.b_ffn_norm = upload(L.ffn_norm.data(), sizeof(float) * L.ffn_norm.size());
            L.b_q_clip = upload(L.q_clip.data(), sizeof(float) * L.q_clip.size());
            L.b_rel_clip = upload(L.rel_clip.data(), sizeof(float) * L.rel_clip.size());
            L.b_rel_bias = upload(L.rel_bias.data(), sizeof(float) * L.rel_bias.size());
            L.b_k_conv = upload(L.k_conv.data(), sizeof(float) * L.k_conv.size());
            L.b_v_conv = upload(L.v_conv.data(), sizeof(float) * L.v_conv.size());
            L.b_a_conv = upload(L.a_conv.data(), sizeof(float) * L.a_conv.size());
            L.b_f_conv = upload(L.f_conv.data(), sizeof(float) * L.f_conv.size());
            L.b_gate_inp = upload(L.gate_inp.data(), sizeof(float) * L.gate_inp.size());
            L.b_probs_b = upload(L.probs_b.data(), sizeof(float) * L.probs_b.size());
            if (il >= 6 && il < 18) {
                const char* names[4] = {"loop_q_ctrl", "loop_k_ctrl", "loop_v_ctrl", "loop_ffn_ctrl"};
                for (int c = 0; c < 4; ++c) {
                    const std::string p2 = b + names[c] + "_";
                    L.ctl[c].gain = mat(p2 + "gain.weight", n_embd, 64);
                    L.ctl[c].forget = mat(p2 + "forget.weight", n_embd, 64);
                    L.ctl[c].down = mat(p2 + "down.weight", 64, 2 * n_embd);
                    L.ctl[c].rank = static_cast<uint32_t>(L.ctl[c].down.rows);
                    L.ctl[c].b_gain = upload(L.ctl[c].gain.bytes.data(), L.ctl[c].gain.bytes.size());
                    L.ctl[c].b_forget = upload(L.ctl[c].forget.bytes.data(), L.ctl[c].forget.bytes.size());
                    L.ctl[c].b_down = upload(L.ctl[c].down.bytes.data(), L.ctl[c].down.bytes.size());
                }
                Mat mq = mat(b + "loop_msg_query.weight", n_embd, 4);
                L.b_msg_query = upload(mq.bytes.data(), mq.bytes.size());
            }
        }
        Mat out_w = mat("output.weight", vocab, n_embd);
        Buffer b_out_w = upload(out_w.bytes.data(), out_w.bytes.size());
        std::vector<float> out_norm, out_query, tok_norm;
        f32_tensor("output_norm.weight", out_norm);
        f32_tensor("output_res_query.weight", out_query);
        f32_tensor("token_embd_norm.weight", tok_norm);
        Mat emb_w = mat("token_embd.weight", vocab, n_embd);
        Buffer b_emb_w = upload(emb_w.bytes.data(), emb_w.bytes.size());
        Buffer b_out_norm = upload(out_norm.data(), sizeof(float) * out_norm.size());
        Buffer b_out_query = upload(out_query.data(), sizeof(float) * out_query.size());
        Buffer b_tok_norm = upload(tok_norm.data(), sizeof(float) * tok_norm.size());

        Tokenizer tokenizer = Tokenizer::load(f);
        std::printf("model: %s, %u layers, %u experts top %u, vocabulary %zu, window %u\n", arch.c_str(), n_layers,
                    n_expert, n_used, tokenizer.size(), window);
        std::printf("device: %s, %s, %u slots of %u rows, sampling temp %.2f top-k %u top-p %.2f\n",
                    dev->name().c_str(), "Inkling 2 Mini", n_layers, ctx, sampling.temp, sampling.top_k, sampling.top_p);

        // --- the visits, their slots and the working buffers
        struct Visit {
            uint32_t il;
            uint32_t pass;
        };
        std::vector<Visit> visits;
        for (uint32_t il = 0; il < 6; ++il) visits.push_back({il, 0});
        for (uint32_t pass = 0; pass < 3; ++pass) {
            for (uint32_t il = 6; il < 18; ++il) visits.push_back({il, pass});
        }
        for (uint32_t il = 18; il < n_layers; ++il) visits.push_back({il, 0});
        std::vector<Slot> slots(visits.size());
        for (size_t vi = 0; vi < visits.size(); ++vi) {
            const Layer& L = stack[visits[vi].il];
            const uint32_t kvl = L.n_kv * dim;
            const uint32_t cap = L.swa ? window : ctx;
            Slot& S = slots[vi];
            S.keys = make(sizeof(float) * static_cast<size_t>(cap) * kvl);
            S.vals = make(sizeof(float) * static_cast<size_t>(cap) * kvl);
            S.kstate = make(sizeof(float) * (taps - 1) * kvl);
            S.vstate = make(sizeof(float) * (taps - 1) * kvl);
            S.astate = make(sizeof(float) * (taps - 1) * n_embd);
            S.fstate = make(sizeof(float) * (taps - 1) * n_embd);
            for (auto* b2 : {&S.keys, &S.vals, &S.kstate, &S.vstate, &S.astate, &S.fstate}) {
                std::vector<uint8_t> zero(b2->size(), 0);
                b2->upload(zero.data(), zero.size());
            }
        }
        const uint32_t hq = stack[0].n_head * dim;
        const uint32_t kv = stack[0].n_kv * dim;
        const uint32_t rel = stack[0].n_head * n_rel;
        Buffer b_r = make(sizeof(float) * n_embd);
        Buffer b_blk[4];
        Buffer b_xin[3], b_cin[3];
        for (auto& b2 : b_blk) b2 = make(sizeof(float) * n_embd);
        for (auto& b2 : b_xin) b2 = make(sizeof(float) * n_embd);
        for (auto& b2 : b_cin) b2 = make(sizeof(float) * n_embd);
        Buffer b_q = make(sizeof(float) * hq);
        Buffer b_kraw = make(sizeof(float) * kv);
        Buffer b_vraw = make(sizeof(float) * kv);
        Buffer b_rr = make(sizeof(float) * rel);
        Buffer b_gate = make(sizeof(float) * hq);
        Buffer b_sink = make(sizeof(float) * stack[0].n_head);
        Buffer b_kdyn = make(sizeof(float) * kv);
        Buffer b_vdyn = make(sizeof(float) * kv);
        Buffer b_att = make(sizeof(float) * hq);
        Buffer b_aoraw = make(sizeof(float) * n_embd);
        Buffer b_ao = make(sizeof(float) * n_embd);
        Buffer b_mixf = make(sizeof(float) * n_embd);
        Buffer b_ffnx = make(sizeof(float) * n_embd);
        Buffer b_logits = make(sizeof(float) * n_expert);
        Buffer b_ids = make(sizeof(int32_t) * n_used);
        Buffer b_wts = make(sizeof(float) * n_used);
        Buffer b_g = make(sizeof(float) * n_used * n_ff);
        Buffer b_u = make(sizeof(float) * n_used * n_ff);
        Buffer b_h = make(sizeof(float) * n_used * n_ff);
        Buffer b_y = make(sizeof(float) * n_used * n_embd);
        Buffer b_moe = make(sizeof(float) * n_embd);
        Buffer b_dummy = make(16);
        Buffer b_bank = make(sizeof(float) * n_embd);
        Buffer b_bank_out = make(sizeof(float) * n_embd);
        Buffer b_cat = make(sizeof(float) * 2 * n_embd);
        Buffer b_ch = make(sizeof(float) * 64);
        Buffer b_cg = make(sizeof(float) * n_embd);
        Buffer b_cf = make(sizeof(float) * n_embd);
        Buffer b_mixf2 = make(sizeof(float) * n_embd);
        Buffer b_head_h = make(sizeof(float) * n_embd);
        Buffer b_logits_full = make(sizeof(float) * vocab);
        Buffer b_capped = make(sizeof(float) * vocab);
        std::vector<Buffer> b_msg(n_layers);
        for (uint32_t il = 6; il < 18; ++il) b_msg[il] = make(sizeof(float) * 4 * n_embd);
        std::vector<Buffer> b_egate, b_eup, b_edown;
        size_t gu_row = 0, down_row = 0;   // the widest row any layer's experts have (their types differ)
        for (const Layer& L : stack) {
            gu_row = std::max(gu_row, L.gu.row_bytes);
            down_row = std::max(down_row, L.down.row_bytes);
        }
        for (uint32_t e = 0; e < n_used; ++e) {
            b_egate.push_back(make(static_cast<size_t>(n_ff) * gu_row));
            b_eup.push_back(make(static_cast<size_t>(n_ff) * gu_row));
            b_edown.push_back(make(static_cast<size_t>(n_embd) * down_row));
        }
        const float conv_norm = 1.0f / std::sqrt(static_cast<float>(taps) + 1.0f);
        const uint32_t step = n_embd / 64 * 64;
        std::vector<float> blk_cpu[4];
        for (auto& v : blk_cpu) v.assign(n_embd, 0.0f);
        std::vector<float> bank_cpu(n_embd, 0.0f), bank_out_cpu(n_embd, 0.0f);

        auto mv = [&](const Mat& m2, const Buffer& x, Buffer& y, uint32_t row0, uint32_t rows, uint32_t xb = 0,
                      uint32_t yb = 0) {
            const PushMatvec p{rows, m2.k, row0, xb, yb};
            dev->sequence_dispatch(matvec_kernel(m2.kind, m2.k), {&m2.device, &x, &y}, &p, sizeof(p), rows);
        };
        auto mv_buf = [&](const Buffer& w, Kind kind, uint32_t k, const Buffer& x, Buffer& y, uint32_t rows,
                          uint32_t xb = 0, uint32_t yb = 0) {
            const PushMatvec p{rows, k, 0, xb, yb};
            dev->sequence_dispatch(matvec_kernel(kind, k), {&w, &x, &y}, &p, sizeof(p), rows);
        };
        auto rms = [&](const Buffer& x, const Buffer& w, Buffer& y) {
            const PushRms p{n_embd, eps, 1.0f};
            dev->sequence_dispatch(kn_rms, {&x, &w, &y}, &p, sizeof(p), 1);
        };
        auto conv_add = [&](const Buffer& x, Buffer& state, const Buffer& w, Buffer& out, Buffer& acc, Buffer& keep,
                            uint32_t mode) {
            const PushConvAdd p{n_embd, taps, mode, conv_norm};
            dev->sequence_dispatch(kn_conv, {&x, &state, &w, &out, &acc, &keep}, &p, sizeof(p), step / 64);
        };
        auto mix_n = [&](const std::vector<const Buffer*>& states, const Buffer& query, Buffer& out, uint32_t nq) {
            std::vector<const Buffer*> bnds = states;
            while (bnds.size() < 6) bnds.push_back(&b_dummy);
            bnds.push_back(&query);
            bnds.push_back(&out);
            bnds.push_back(&b_dummy);
            bnds.push_back(&b_dummy);
            const PushMix p{static_cast<uint32_t>(states.size()), nq, n_embd, 0, eps};
            dev->sequence_dispatch(kn_mix, bnds, &p, sizeof(p), 1);
        };
        auto mix = [&](const std::vector<const Buffer*>& states, const Buffer& query, Buffer& out) {
            mix_n(states, query, out, 1);
        };
        auto control = [&](const Buffer& cur, const Buffer& message, uint32_t msg_base, const Ctl& c, Buffer& out) {
            const uint32_t push[2] = {n_embd, msg_base};
            dev->sequence_dispatch(kn_cat, {&cur, &message, &b_cat}, push, sizeof(push), 1);
            {
                const PushMatvec pm{c.rank, 2 * n_embd};
                dev->sequence_dispatch(matvec_kernel(kF32, 2 * n_embd), {&c.b_down, &b_cat, &b_ch}, &pm, sizeof(pm),
                                       c.rank);
            }
            {
                const PushMatvec pm{n_embd, c.rank};
                dev->sequence_dispatch(matvec_kernel(kF32, c.rank), {&c.b_gain, &b_ch, &b_cg}, &pm, sizeof(pm), n_embd);
                dev->sequence_dispatch(matvec_kernel(kF32, c.rank), {&c.b_forget, &b_ch, &b_cf}, &pm, sizeof(pm),
                                       n_embd);
            }
            dev->sequence_dispatch(kn_gate, {&cur, &message, &b_cg, &b_cf, &out}, push, sizeof(push),
                                   (n_embd + 255) / 256);
        };

        // One visit of the loop for the token at `pos`.
        auto run_visit = [&](size_t vi, uint32_t pos) {
            const auto& v = visits[vi];
            Layer& L = stack[v.il];
            Slot& S = slots[vi];
            const uint32_t il = v.il;
            const bool looped = v.pass > 0;
            const uint32_t block = il / blk;
            const uint32_t nq = L.attn_query[0].empty() ? 0u : (L.swa ? 1u : 3u);
            const uint32_t nkv = L.n_kv * dim;
            const uint32_t nhq = L.n_head * dim;
            const uint32_t nrel = L.n_head * n_rel;

            if (looped && il == 6) {   // the pass's banks, the stream restored, and the twelve layers' messages
                bank_cpu = blk_cpu[2];
                bank_out_cpu = blk_cpu[0];   // replaced below by the current stream
                b_bank.upload(bank_cpu.data(), sizeof(float) * n_embd);
                std::vector<float> r_cpu(n_embd);
                b_r.download(r_cpu.data(), sizeof(float) * n_embd);
                bank_out_cpu = r_cpu;
                b_bank_out.upload(bank_out_cpu.data(), sizeof(float) * n_embd);
                b_r.upload(blk_cpu[1].data(), sizeof(float) * n_embd);
                const std::vector<const Buffer*> banks = {&b_bank, &b_bank_out};
                dev->sequence_begin();
                for (uint32_t k = 0; k < 12; ++k) mix_n(banks, stack[6 + k].b_msg_query, b_msg[6 + k], 4);
                dev->sequence_end();
            }

            dev->sequence_begin();
            if (il == 0) {
                rms(b_r, L.b_norm[0], b_xin[0]);
            } else {
                std::vector<const Buffer*> states;
                for (uint32_t b2 = 0; b2 < block; ++b2) states.push_back(&b_blk[b2]);
                states.push_back(&b_r);
                for (uint32_t j = 0; j < nq; ++j) {
                    mix(states, L.b_attn_query[j], b_xin[j]);
                    if (looped) {
                        control(b_xin[j], b_msg[il], j * n_embd, L.ctl[j], b_cin[j]);
                        rms(b_cin[j], L.b_norm[j], b_xin[j]);
                    } else {
                        rms(b_xin[j], L.b_norm[j], b_xin[j]);
                    }
                }
            }
            mv(L.q, b_xin[0], b_q, 0, nhq);
            mv(L.rel, b_xin[0], b_rr, 0, nrel);
            mv(L.gate, b_xin[0], b_gate, 0, nhq);
            mv(L.k, b_xin[L.swa ? 0 : 1], b_kraw, 0, nkv);
            mv(L.v, b_xin[L.swa ? 0 : 2], b_vraw, 0, nkv);
            mv(L.sink, b_xin[0], b_sink, 0, L.n_head);
            if (!L.swa) {
                mv(L.kdyn, b_xin[1], b_kdyn, 0, nkv);
                mv(L.vdyn, b_xin[2], b_vdyn, 0, nkv);
            }
            const PushPrep pp{L.n_head, L.n_kv,  dim,   n_rel, taps, pos,     L.swa ? window : 0u, 0u, 0u,
                              L.swa ? 0u : 1u, eps, qk_thr, rel_thr, L.swa ? 0.0f : log_alpha, log_floor, conv_norm,
                              conv_norm};
            dev->sequence_dispatch(kn_prep,
                                   {&b_q, &b_rr, &b_kraw, &b_vraw, &L.b_k_conv, &L.b_v_conv, &S.kstate, &S.vstate,
                                    &L.b_q_clip, &L.b_rel_clip, &S.keys, &S.vals, &b_kdyn, &b_vdyn},
                                   &pp, sizeof(pp), L.n_head + 2 * L.n_kv + L.n_head);
            const PushAttn ap{L.n_kv, dim, n_rel, pos, L.swa ? window : 0u, L.swa ? window : ctx, rel_extent, 0u, 0u,
                              L.n_head / L.n_kv, 1u, 1.0f / std::sqrt(static_cast<float>(dim))};
            dev->sequence_dispatch(kn_attn, {&b_q, &b_rr, &b_sink, &S.keys, &S.vals, &L.b_rel_bias, &b_att, &b_gate},
                                   &ap, sizeof(ap), L.n_head);
            mv(L.wo, b_att, b_aoraw, 0, n_embd);
            const uint32_t mode = il % blk == 0 ? 1u : 0u;
            conv_add(b_aoraw, S.astate, L.b_a_conv, b_ao, b_r, mode == 1 ? b_blk[block] : b_dummy, mode);
            {
                std::vector<const Buffer*> states;
                for (uint32_t b2 = 0; b2 <= block; ++b2) states.push_back(&b_blk[b2]);
                states.push_back(&b_r);
                mix(states, L.b_ffn_query, b_mixf);
            }
            if (looped) {
                control(b_mixf, b_msg[il], 3 * n_embd, L.ctl[3], b_mixf2);
                rms(b_mixf2, L.b_ffn_norm, b_ffnx);
            } else {
                rms(b_mixf, L.b_ffn_norm, b_ffnx);
            }
            mv(L.router, b_ffnx, b_logits, 0, n_expert);
            const PushRouter rp{n_expert, n_used, w_scale, 1};
            dev->sequence_dispatch(kn_route, {&b_logits, &L.b_probs_b, &b_ids, &b_wts}, &rp, sizeof(rp), 1);
            dev->sequence_end();
            // the picked experts, read from the file: the one part of the model that does not stay on the card
            std::vector<int32_t> ids(n_used);
            std::vector<float> wts(n_used);
            b_ids.download(ids.data(), sizeof(int32_t) * n_used);
            b_wts.download(wts.data(), sizeof(float) * n_used);
            for (uint32_t e = 0; e < n_used; ++e) {
                const uint32_t id = static_cast<uint32_t>(ids[e]);
                const auto gu = L.gu.rows_at(id * 2 * n_ff, 2 * n_ff);
                const auto dn = L.down.rows_at(id * n_embd, n_embd);
                const size_t gb = static_cast<size_t>(n_ff) * L.gu.row_bytes;
                b_egate[e].upload(gu.data(), gb);
                b_eup[e].upload(gu.data() + gb, gb);
                b_edown[e].upload(dn.data(), static_cast<size_t>(n_embd) * L.down.row_bytes);
            }
            dev->sequence_begin();
            for (uint32_t e = 0; e < n_used; ++e) {
                mv_buf(b_egate[e], L.gu.kind, n_embd, b_ffnx, b_g, n_ff, 0, e * n_ff);
                mv_buf(b_eup[e], L.gu.kind, n_embd, b_ffnx, b_u, n_ff, 0, e * n_ff);
            }
            {
                const PushSitu ps{n_used * n_ff, situ_beta, situ_lb};
                dev->sequence_dispatch(kn_situ, {&b_g, &b_u, &b_h}, &ps, sizeof(ps), (n_used * n_ff + 255) / 256);
            }
            for (uint32_t e = 0; e < n_used; ++e) {
                mv_buf(b_edown[e], L.down.kind, n_ff, b_h, b_y, n_embd, e * n_ff, e * n_embd);
            }
            {
                const PushMoeSum ps{n_embd, n_used};
                dev->sequence_dispatch(kn_sum, {&b_y, &b_wts, &b_moe}, &ps, sizeof(ps), (n_embd + 255) / 256);
            }
            conv_add(b_moe, S.fstate, L.b_f_conv, b_ao, b_r, b_dummy, 0);
            dev->sequence_end();
            if (mode == 1) {   // the shader kept the old stream; the host keeps the same copy for a later pass
                b_blk[block].download(blk_cpu[block].data(), sizeof(float) * n_embd);
            }
        };

        // One token: its embedding row normed, the 48 visits, then the output head's logits.
        auto run_token = [&](int32_t id, uint32_t pos) {
            dev->sequence_begin();
            const PushMatvec pe{static_cast<uint32_t>(id), n_embd};
            dev->sequence_dispatch(kn_embed, {&b_emb_w, &b_r}, &pe, sizeof(pe), 1);
            rms(b_r, b_tok_norm, b_r);
            dev->sequence_end();
            for (size_t vi = 0; vi < visits.size(); ++vi) run_visit(vi, pos);
            const std::vector<const Buffer*> streams = {&b_blk[0], &b_blk[1], &b_blk[2], &b_blk[3], &b_r};
            dev->sequence_begin();
            mix(streams, b_out_query, b_head_h);
            rms(b_head_h, b_out_norm, b_head_h);
            {
                const PushMatvec pm{vocab, n_embd};
                dev->sequence_dispatch(matvec_kernel(kQ6_K, n_embd), {&b_out_w, &b_head_h, &b_logits_full}, &pm,
                                       sizeof(pm), vocab);
            }
            {
                const PushSoftcap pc{vocab, softcap};
                dev->sequence_dispatch(kn_cap, {&b_logits_full, &b_capped}, &pc, sizeof(pc), (vocab + 255) / 256);
            }
            dev->sequence_end();
        };

        // The sampler: temperature, the top-k, the top-p (or the argmax at temp 0), on the host.
        uint64_t rng = sampling.seed;
        auto next_random = [&]() {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            return static_cast<double>(rng >> 11) * (1.0 / 9007199254740992.0);
        };
        auto sample = [&](const std::vector<float>& logits) -> int32_t {
            if (sampling.temp <= 0.0f) {
                return static_cast<int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
            }
            std::vector<std::pair<float, int32_t>> picks;
            picks.reserve(logits.size());
            const float scale = 1.0f / sampling.temp;
            for (size_t i = 0; i < logits.size(); ++i) picks.emplace_back(logits[i] * scale, static_cast<int32_t>(i));
            const size_t k = sampling.top_k == 0 ? picks.size() : std::min<size_t>(sampling.top_k, picks.size());
            std::partial_sort(picks.begin(), picks.begin() + static_cast<long>(k), picks.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
            picks.resize(k);
            const float top = picks[0].first;
            double sum = 0.0;
            for (auto& p : picks) {
                p.first = std::exp(p.first - top);
                sum += p.first;
            }
            // min-p, then top-p, on the normalized picks
            float cut = 0.0f;
            if (sampling.min_p > 0.0f) cut = static_cast<float>(picks[0].first / sum) * sampling.min_p;
            double kept = 0.0;
            size_t n_keep = picks.size();
            for (size_t i = 0; i < picks.size(); ++i) {
                const double prob = picks[i].first / sum;
                if (picks[i].first / sum < cut) {
                    n_keep = i;
                    break;
                }
                kept += prob;
                n_keep = i + 1;
                if (kept >= sampling.top_p) break;
            }
            double total = 0.0;
            for (size_t i = 0; i < n_keep; ++i) total += picks[i].first;
            double r = next_random() * total;
            for (size_t i = 0; i < n_keep; ++i) {
                r -= picks[i].first;
                if (r <= 0.0) return picks[i].second;
            }
            return picks[n_keep - 1].second;
        };

        // --- the prompt and the generation
        if (prompt_ids.empty()) {
            prompt_ids = tokenizer.encode(prompt);
            if (prompt_ids.empty()) prompt_ids = {tokenizer.bos() >= 0 ? tokenizer.bos() : 0};
        }
        std::printf("prompt: %zu tokens", prompt_ids.size());
        for (size_t i = 0; i < prompt_ids.size() && i < 16; ++i) std::printf(" %d", prompt_ids[i]);
        if (prompt_ids.size() > 16) std::printf(" ...");
        std::printf("\n");
        std::printf("text:");
        std::vector<int32_t> all = prompt_ids;
        std::string printed = tokenizer.decode(prompt_ids);
        std::printf("%s", printed.c_str());
        std::vector<float> logits;
        uint32_t pos = 0;
        const uint32_t n_prompt = static_cast<uint32_t>(prompt_ids.size());
        for (uint32_t i = 0; i < n_prompt; ++i) {
            run_token(prompt_ids[i], pos++);
            logits.assign(vocab, 0.0f);
            b_capped.download(logits.data(), sizeof(float) * vocab);
        }
        uint32_t produced = 0;
        while (produced < generate && pos < ctx + n_prompt) {
            const int32_t picked = sample(logits);
            if (picked == tokenizer.eos()) {
                std::printf("\n[eos]\n");
                break;
            }
            all.push_back(picked);
            const std::string text = tokenizer.decode(all);
            if (text.size() > printed.size()) {
                std::fwrite(text.data() + printed.size(), 1, text.size() - printed.size(), stdout);
                printed = text;
            }
            run_token(picked, pos++);   // and the next step's logits
            logits.assign(vocab, 0.0f);
            b_capped.download(logits.data(), sizeof(float) * vocab);
            ++produced;
        }
        std::printf("\n%u tokens generated\n", produced);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
    return 0;
}
