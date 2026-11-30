// gemma4_draft.cpp - see gemma4_draft.hpp.  The loader checks the gemma4-assistant contract before it uploads.
#include "gemma4_draft.hpp"
#include "gemma4_model.hpp"

#include "add.h"
#include "attn_gemma4.h"
#include "embed_q6k.h"
#include "geglu_mul.h"
#include "matvec_q4_0.h"
#include "q_rope.h"
#include "rms_norm.h"
#include "scale.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::vk {
namespace {

using gguf::Tensor;
using gguf::Type;

constexpr uint64_t kDraftPad = 16;
constexpr const char* kArch = "gemma4-assistant";

// The shaders' push blocks, one struct each, in their declaration order.
struct StepPushEmbed {
    uint32_t id;
    uint32_t n;
    float scale;
};
struct StepPushRms {
    uint32_t n;
    float eps;
    float scale;
};
struct StepPushMatvec {
    uint32_t rows;
    uint32_t k;
    uint32_t row0;
    uint32_t x_base;
    uint32_t y_base;
};
struct StepPushQRope {
    uint32_t dim;
    uint32_t n_rot;
    uint32_t pos;
    uint32_t has_factors;
    float eps;
    float rope_base;
};
struct StepPushAttn {
    uint32_t n_kv;
    uint32_t dim;
    uint32_t pos;      // the query position (pos_ - 1 for a draft step)
    uint32_t window;   // the span; 0 for a full layer
    uint32_t k_base;
    uint32_t v_base;
    uint32_t per;
    uint32_t ring;     // the cache row modulus; 0 for a full layer
};
struct StepPushGeglu {
    uint32_t n;
};
struct StepPushAdd {
    uint32_t n;
};
struct StepPushScale {
    uint32_t n;
    float s;
};
static_assert(sizeof(StepPushEmbed) == 12, "id, n, scale");
static_assert(sizeof(StepPushRms) == 12, "n, eps, scale");
static_assert(sizeof(StepPushMatvec) == 20, "five uint32 scalars");
static_assert(sizeof(StepPushQRope) == 24, "four uint32 scalars and two floats");
static_assert(sizeof(StepPushAttn) == 32, "eight uint32 scalars");

std::string key(const char* name) { return std::string(kArch) + "." + name; }

bool near(float a, float b) {
    const double scale = std::max(1.0, std::fabs(static_cast<double>(b)));
    return std::fabs(static_cast<double>(a) - static_cast<double>(b)) <= 1.0e-6 * scale;
}

uint32_t need_u32(const gguf::File& file, const char* name, uint32_t expected) {
    const uint64_t v = file.meta_u64(key(name), 0);
    if (v != expected) {
        throw std::runtime_error("gemma4-assistant: " + key(name) + " is " + std::to_string(v) + ", expected " +
                                 std::to_string(expected));
    }
    return expected;
}

float need_f32(const gguf::File& file, const char* name, float expected) {
    const float v = file.meta_f32(key(name), -1.0f);
    if (!near(v, expected)) {
        throw std::runtime_error("gemma4-assistant: " + key(name) + " is " + std::to_string(v) + ", expected " +
                                 std::to_string(expected));
    }
    return v;
}

std::vector<uint64_t> need_array(const gguf::File& file, const char* name, size_t count) {
    const std::vector<uint64_t>& values = file.meta_array(key(name));
    if (values.size() != count) {
        throw std::runtime_error("gemma4-assistant: " + key(name) + " has " + std::to_string(values.size()) +
                                 " values, expected " + std::to_string(count));
    }
    return values;
}

uint64_t q4_row_bytes(uint32_t k) { return static_cast<uint64_t>(k / 32) * 18; }

const Tensor& tensor(const std::vector<Tensor>& tensors, const std::string& name) {
    for (const Tensor& t : tensors) {
        if (t.name == name) return t;
    }
    throw std::runtime_error("gemma4-assistant: the draft file has no " + name);
}

void check_q4(const std::vector<Tensor>& tensors, const std::string& name, uint32_t k, uint32_t rows) {
    const Tensor& t = tensor(tensors, name);
    const uint64_t bytes = q4_row_bytes(k) * rows;
    if (t.type != Type::Q4_0) {
        throw std::runtime_error("gemma4-assistant: " + name + " is " + gguf::type_name(t.type) + ", expected Q4_0");
    }
    if (t.dims.size() != 2 || t.dims[0] != k || t.dims[1] != rows || t.bytes != bytes) {
        std::string got = "[" + (t.dims.empty() ? std::string("?") : std::to_string(t.dims[0])) + ", " +
                          (t.dims.size() < 2 ? std::string("?") : std::to_string(t.dims[1])) + "]";
        throw std::runtime_error("gemma4-assistant: " + name + " is " + got + " (" + std::to_string(t.bytes) +
                                 " bytes), expected [" + std::to_string(k) + ", " + std::to_string(rows) + "] (" +
                                 std::to_string(bytes) + " bytes)");
    }
}

void check_f32(const std::vector<Tensor>& tensors, const std::string& name, uint32_t n) {
    const Tensor& t = tensor(tensors, name);
    if (t.type != Type::F32) {
        throw std::runtime_error("gemma4-assistant: " + name + " is " + gguf::type_name(t.type) + ", expected F32");
    }
    if (t.dims.size() != 1 || t.dims[0] != n || t.bytes != static_cast<uint64_t>(n) * 4) {
        throw std::runtime_error("gemma4-assistant: " + name + " is not an F32 vector of " + std::to_string(n) +
                                 " values (" + std::to_string(t.bytes) + " bytes)");
    }
}

void check_absent(const std::vector<Tensor>& tensors, const std::string& name) {
    for (const Tensor& t : tensors) {
        if (t.name == name) {
            throw std::runtime_error("gemma4-assistant: the draft file has an unexpected " + name +
                                     "; this draft has no K/V, K-norm or MoE tensors of its own");
        }
    }
}

DraftMatrix upload_q4(const gguf::File& file, const Tensor& t, Device& device, DraftStats& stats) {
    std::vector<uint8_t> bytes = file.read(t);
    if (bytes.size() != t.bytes) {
        throw std::runtime_error("gemma4-assistant: a short read of " + t.name);
    }
    Buffer buffer = device.create_buffer(t.bytes + kDraftPad, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    buffer.upload(bytes.data(), t.bytes);
    stats.uploads += 1;
    stats.bytes += t.bytes;
    DraftMatrix out;
    out.rows = static_cast<uint32_t>(t.dims[1]);
    out.k = static_cast<uint32_t>(t.dims[0]);
    out.row_bytes = q4_row_bytes(out.k);
    out.device = std::move(buffer);
    return out;
}

DraftVector upload_f32(const gguf::File& file, const Tensor& t, Device& device, DraftStats& stats) {
    std::vector<uint8_t> bytes = file.read(t);
    if (bytes.size() != t.bytes) {
        throw std::runtime_error("gemma4-assistant: a short read of " + t.name);
    }
    Buffer buffer = device.create_buffer(t.bytes + kDraftPad, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    buffer.upload(bytes.data(), t.bytes);
    stats.uploads += 1;
    stats.bytes += t.bytes;
    DraftVector out;
    out.n = static_cast<uint32_t>(t.bytes / 4);
    out.device = std::move(buffer);
    return out;
}

float read_scalar(const gguf::File& file, const Tensor& t, DraftStats& stats) {
    const std::vector<uint8_t> bytes = file.read(t);
    if (bytes.size() != 4) throw std::runtime_error("gemma4-assistant: " + t.name + " is not one F32 value");
    float value = 0.0f;
    std::memcpy(&value, bytes.data(), sizeof value);
    stats.bytes += t.bytes;   // read, but not uploaded: the scale is a host push constant
    return value;
}

}  // namespace

DraftSpec Gemma4Draft::read_spec(const gguf::File& file) {
    if (file.architecture() != kArch) {
        throw std::runtime_error("gemma4-assistant: general.architecture is \"" + file.architecture() +
                                 "\", expected \"" + kArch + "\"");
    }
    DraftSpec spec;
    spec.blocks = need_u32(file, "block_count", 4);
    spec.A = need_u32(file, "embedding_length", 1024);
    spec.E = need_u32(file, "embedding_length_out", 2816);
    spec.n_ff = need_u32(file, "feed_forward_length", 8192);
    spec.n_head = need_u32(file, "attention.head_count", 16);
    need_u32(file, "attention.key_length", 512);
    need_u32(file, "attention.key_length_swa", 256);
    need_u32(file, "attention.value_length", 512);
    need_u32(file, "attention.value_length_swa", 256);
    need_u32(file, "attention.sliding_window", 1024);
    need_u32(file, "attention.shared_kv_layers", 4);
    need_u32(file, "nextn_predict_layers", 4);
    need_u32(file, "embedding_length_per_layer_input", 0);
    need_f32(file, "attention.layer_norm_rms_epsilon", 1.0e-6f);
    spec.eps = file.meta_f32(key("attention.layer_norm_rms_epsilon"), 0.0f);
    spec.window = 1024;

    const std::vector<uint64_t> n_kv = need_array(file, "attention.head_count_kv", spec.blocks);
    const std::vector<uint64_t> pattern = need_array(file, "attention.sliding_window_pattern", spec.blocks);
    const uint64_t dim_full = 512;
    const uint64_t dim_swa = 256;
    const uint64_t rot_full = need_u32(file, "rope.dimension_count", 512);
    const uint64_t rot_swa = need_u32(file, "rope.dimension_count_swa", 256);
    const float base_full = need_f32(file, "rope.freq_base", 1.0e6f);
    const float base_swa = need_f32(file, "rope.freq_base_swa", 1.0e4f);

    const std::vector<uint32_t> want_kv = {8, 8, 8, 2};
    const std::vector<bool> want_swa = {true, true, true, false};
    for (uint32_t i = 0; i < spec.blocks; ++i) {
        const bool swa = pattern[i] != 0;
        if (swa != want_swa[i] || n_kv[i] != want_kv[i]) {
            throw std::runtime_error("gemma4-assistant: block " + std::to_string(i) +
                                     "'s head_count_kv/sliding_window_pattern is not the contract's [8,8,8,2] / "
                                     "[swa,swa,swa,full]");
        }
        spec.n_kv.push_back(static_cast<uint32_t>(n_kv[i]));
        spec.swa.push_back(swa);
        spec.dim.push_back(static_cast<uint32_t>(swa ? dim_swa : dim_full));
        spec.n_rot.push_back(static_cast<uint32_t>(swa ? rot_swa : rot_full));
        spec.base.push_back(swa ? base_swa : base_full);
    }

    const size_t tokens = file.meta_strings("tokenizer.ggml.tokens").size();
    spec.vocab = static_cast<uint32_t>(tokens);
    if (spec.vocab != 262144) {
        throw std::runtime_error("gemma4-assistant: the tokenizer has " + std::to_string(tokens) +
                                 " tokens, expected 262144");
    }
    return spec;
}

void Gemma4Draft::validate_tensors(const std::vector<Tensor>& tensors, const DraftSpec& spec) {
    // 49 = rope_freqs + token_embd + output_norm + nextn.pre + nextn.post + 4 blocks * 11 tensors.
    const size_t expected_count = 1 + 1 + 1 + 2 + static_cast<size_t>(spec.blocks) * 11;
    if (tensors.size() != expected_count) {
        throw std::runtime_error("gemma4-assistant: the draft file has " + std::to_string(tensors.size()) +
                                 " tensors, expected " + std::to_string(expected_count));
    }
    check_f32(tensors, "rope_freqs.weight", spec.n_rot.back() / 2);
    check_q4(tensors, "token_embd.weight", spec.A, spec.vocab);
    check_f32(tensors, "output_norm.weight", spec.A);
    check_q4(tensors, "nextn.pre_projection.weight", 2 * spec.E, spec.A);
    check_q4(tensors, "nextn.post_projection.weight", spec.A, spec.E);

    for (uint32_t i = 0; i < spec.blocks; ++i) {
        const std::string b = "blk." + std::to_string(i) + ".";
        const uint32_t heads = spec.dim[i] * spec.n_head;
        check_f32(tensors, b + "attn_norm.weight", spec.A);
        check_q4(tensors, b + "attn_q.weight", spec.A, heads);
        check_f32(tensors, b + "attn_q_norm.weight", spec.dim[i]);
        check_q4(tensors, b + "attn_output.weight", heads, spec.A);
        check_f32(tensors, b + "post_attention_norm.weight", spec.A);
        check_f32(tensors, b + "ffn_norm.weight", spec.A);
        check_q4(tensors, b + "ffn_gate.weight", spec.A, spec.n_ff);
        check_q4(tensors, b + "ffn_up.weight", spec.A, spec.n_ff);
        check_q4(tensors, b + "ffn_down.weight", spec.n_ff, spec.A);
        check_f32(tensors, b + "post_ffw_norm.weight", spec.A);
        check_f32(tensors, b + "layer_output_scale.weight", 1);

        check_absent(tensors, b + "attn_k.weight");
        check_absent(tensors, b + "attn_v.weight");
        check_absent(tensors, b + "attn_k_norm.weight");
        check_absent(tensors, b + "ffn_gate_inp.weight");
        check_absent(tensors, b + "ffn_gate_exps.weight");
        check_absent(tensors, b + "ffn_up_exps.weight");
        check_absent(tensors, b + "ffn_down_exps.weight");
        check_absent(tensors, b + "ffn_down_exps.scale");
    }
    check_absent(tensors, "output.weight");
}

Gemma4Draft Gemma4Draft::load(const gguf::File& file, Device& device, uint32_t draft_vocab) {
    const auto started = std::chrono::steady_clock::now();
    Gemma4Draft out;
    out.spec_ = read_spec(file);
    validate_tensors(file.tensors(), out.spec_);
    out.draft_rows_ =
        draft_vocab == 0 ? out.spec_.vocab : std::min(draft_vocab, out.spec_.vocab);

    const auto& tensors = file.tensors();
    const auto at = [&](const std::string& name) -> const Tensor& {
        const Tensor& t = tensor(tensors, name);
        return t;
    };
    out.token_embd_ = upload_q4(file, at("token_embd.weight"), device, out.stats_);
    out.output_norm_ = upload_f32(file, at("output_norm.weight"), device, out.stats_);
    out.pre_projection_ = upload_q4(file, at("nextn.pre_projection.weight"), device, out.stats_);
    out.post_projection_ = upload_q4(file, at("nextn.post_projection.weight"), device, out.stats_);
    out.rope_freqs_ = upload_f32(file, at("rope_freqs.weight"), device, out.stats_);

    out.blocks_.resize(out.spec_.blocks);
    for (uint32_t i = 0; i < out.spec_.blocks; ++i) {
        const std::string b = "blk." + std::to_string(i) + ".";
        DraftBlock& block = out.blocks_[i];
        block.attn_norm = upload_f32(file, at(b + "attn_norm.weight"), device, out.stats_);
        block.attn_q = upload_q4(file, at(b + "attn_q.weight"), device, out.stats_);
        block.attn_q_norm = upload_f32(file, at(b + "attn_q_norm.weight"), device, out.stats_);
        block.attn_output = upload_q4(file, at(b + "attn_output.weight"), device, out.stats_);
        block.post_attention_norm = upload_f32(file, at(b + "post_attention_norm.weight"), device, out.stats_);
        block.ffn_norm = upload_f32(file, at(b + "ffn_norm.weight"), device, out.stats_);
        block.ffn_gate = upload_q4(file, at(b + "ffn_gate.weight"), device, out.stats_);
        block.ffn_up = upload_q4(file, at(b + "ffn_up.weight"), device, out.stats_);
        block.ffn_down = upload_q4(file, at(b + "ffn_down.weight"), device, out.stats_);
        block.post_ffw_norm = upload_f32(file, at(b + "post_ffw_norm.weight"), device, out.stats_);
        block.out_scale = read_scalar(file, at(b + "layer_output_scale.weight"), out.stats_);
        block.n_kv = out.spec_.n_kv[i];
        block.dim = out.spec_.dim[i];
        block.n_rot = out.spec_.n_rot[i];
        block.swa = out.spec_.swa[i];
        block.theta_scale = std::pow(out.spec_.base[i], -2.0f / static_cast<float>(block.n_rot));
    }
    out.device_ = &device;
    out.stats_.load_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    return out;
}

DraftStepResult Gemma4Draft::step(const Gemma4DraftTarget& target, int32_t token, uint32_t pos, const float* h) {
    if (device_ == nullptr) throw std::logic_error("gemma4-assistant: step() on an unloaded draft");
    if (pos < 1) throw std::runtime_error("gemma4-assistant: a draft step needs pos >= 1");
    if (pos > target.ctx) {
        throw std::runtime_error("gemma4-assistant: draft pos " + std::to_string(pos) + " is past the target's ctx " +
                                 std::to_string(target.ctx));
    }
    if (token < 0 || static_cast<uint32_t>(token) >= target.emb_rows) {
        throw std::runtime_error("gemma4-assistant: draft token " + std::to_string(token) +
                                 " is outside the target's vocabulary");
    }
    if (target.token_embd == nullptr || target.hidden == nullptr || target.emb_k != spec_.E ||
        target.n_embd != spec_.E) {
        throw std::runtime_error(
            "gemma4-assistant: the target view does not have the draft's 2816-wide Q6_K token table and hidden");
    }

    const uint32_t A = spec_.A;
    const uint32_t E = spec_.E;
    const uint32_t n_ff = spec_.n_ff;
    const uint32_t n_head = spec_.n_head;
    uint32_t max_dim = 0;
    for (const uint32_t d : spec_.dim) max_dim = std::max(max_dim, d);
    const uint32_t max_q = n_head * max_dim;

    for (uint32_t i = 0; i < spec_.blocks; ++i) {
        const DraftBlock& b = blocks_[i];
        const Gemma4DraftTarget::Layer& L = target.layers[b.swa ? 0 : 1];
        if (L.keys == nullptr || L.vals == nullptr || L.swa != b.swa || L.dim != b.dim || L.n_kv != b.n_kv) {
            throw std::runtime_error(
                "gemma4-assistant: the target's last SWA/full layers do not match the draft blocks' heads");
        }
        if (b.attn_q.rows != n_head * b.dim || b.attn_q.k != A || b.attn_output.k != n_head * b.dim ||
            b.attn_output.rows != A || b.ffn_gate.k != A || b.ffn_up.k != A || b.ffn_down.k != n_ff ||
            b.ffn_down.rows != A || b.attn_q_norm.n != b.dim) {
            throw std::runtime_error("gemma4-assistant: the loader's draft block " + std::to_string(i) +
                                     " does not have the step's shapes");
        }
    }

    if (step_ == nullptr) {
        Device& device = *device_;
        step_ = std::make_unique<StepState>();
        StepState& st = *step_;
        const auto make_buffer = [&](uint64_t bytes) {
            return device.create_buffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
        };
        const auto make = [&](uint64_t bytes) { return make_buffer(bytes * sizeof(float)); };
        st.z = make(2 * E);
        st.x = make(A);
        st.a = make(A);
        st.u = make(A);
        st.ao = make(A);
        st.cur = make(A);
        st.f = make(A);
        st.zn = make(A);
        st.q = make(max_q);
        st.att = make(max_q);
        st.gate = make(n_ff);
        st.up = make(n_ff);
        st.hact = make(n_ff);
        st.logits = make(draft_rows_);
        st.hnext = make(E);
        st.h_in = device.create_buffer(static_cast<uint64_t>(E) * sizeof(float),
                                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);

        const auto kernel = [&](const uint32_t* spirv, size_t words, uint32_t bindings, uint32_t push_bytes,
                                std::vector<uint32_t> spec = {}) {
            return device.create_kernel(spirv, words, bindings, push_bytes, std::move(spec));
        };
        st.embed = kernel(embed_q6k_spv, sizeof(embed_q6k_spv) / sizeof(uint32_t), 2, sizeof(StepPushEmbed),
                          {static_cast<uint32_t>((static_cast<uint64_t>(target.emb_k) / 256 * 210 + 3 + 3) / 4)});
        st.rms = kernel(rms_norm_spv, sizeof(rms_norm_spv) / sizeof(uint32_t), 3, sizeof(StepPushRms));
        st.qrope = kernel(q_rope_spv, sizeof(q_rope_spv) / sizeof(uint32_t), 3, sizeof(StepPushQRope));
        const uint32_t cap = std::max(spec_.window, target.ctx);
        st.attn = kernel(attn_gemma4_spv, sizeof(attn_gemma4_spv) / sizeof(uint32_t), 4, sizeof(StepPushAttn), {cap});
        st.geglu = kernel(geglu_mul_spv, sizeof(geglu_mul_spv) / sizeof(uint32_t), 3, sizeof(StepPushGeglu));
        st.add = kernel(add_spv, sizeof(add_spv) / sizeof(uint32_t), 3, sizeof(StepPushAdd));
        st.scale = kernel(scale_spv, sizeof(scale_spv) / sizeof(uint32_t), 1, sizeof(StepPushScale));
    }
    StepState& st = *step_;
    Device& dev = *device_;

    const auto matvec_for = [&](uint32_t k) -> const Kernel& {
        const auto it = st.matvec.find(k);
        if (it != st.matvec.end()) return it->second;
        return st.matvec
            .emplace(k, dev.create_kernel(matvec_q4_0_spv, sizeof(matvec_q4_0_spv) / sizeof(uint32_t), 3,
                                          sizeof(StepPushMatvec), {static_cast<uint32_t>((k / 32 * 18 + 3) / 4)}))
            .first->second;
    };
    const auto mv = [&](const DraftMatrix& m, const Buffer& x, Buffer& y, uint32_t rows) {
        const StepPushMatvec push{rows, m.k, 0, 0, 0};
        dev.sequence_dispatch(matvec_for(m.k), {&m.device, &x, &y}, &push, sizeof push, rows);
    };
    const StepPushRms rms_push{A, spec_.eps, 1.0f};
    const auto rms = [&](const Buffer& x, const Buffer& w, Buffer& y) {
        dev.sequence_dispatch(st.rms, {&x, &w, &y}, &rms_push, sizeof rms_push, 1);
    };
    const StepPushAdd add_push{A};
    const auto add = [&](const Buffer& a, const Buffer& b) {
        dev.sequence_dispatch(st.add, {&a, &b, &st.x}, &add_push, sizeof add_push, (A + 255) / 256);
    };

    dev.sequence_begin();
    const StepPushEmbed embed{static_cast<uint32_t>(token), target.emb_k,
                              std::sqrt(static_cast<float>(target.emb_k))};
    dev.sequence_dispatch(st.embed, {target.token_embd, &st.z}, &embed, sizeof embed, 1);
    if (h == nullptr) {
        dev.sequence_copy(*target.hidden, 0, st.z, static_cast<VkDeviceSize>(E) * sizeof(float),
                          static_cast<VkDeviceSize>(E) * sizeof(float));
    } else {
        std::memcpy(st.h_in.mapped(), h, static_cast<size_t>(E) * sizeof(float));
        dev.sequence_copy(st.h_in, 0, st.z, static_cast<VkDeviceSize>(E) * sizeof(float),
                          static_cast<VkDeviceSize>(E) * sizeof(float));
    }
    mv(pre_projection_, st.z, st.x, A);

    for (uint32_t i = 0; i < spec_.blocks; ++i) {
        const DraftBlock& b = blocks_[i];
        const Gemma4DraftTarget::Layer& L = target.layers[b.swa ? 0 : 1];
        const uint32_t dim = b.dim;
        rms(st.x, b.attn_norm.device, st.a);
        mv(b.attn_q, st.a, st.q, b.attn_q.rows);
        const StepPushQRope qpush{dim, b.n_rot, pos, b.swa ? 0u : 1u, spec_.eps, spec_.base[i]};
        dev.sequence_dispatch(st.qrope, {&st.q, &b.attn_q_norm.device, &rope_freqs_.device}, &qpush, sizeof qpush,
                              n_head);
        const StepPushAttn apush{L.n_kv, L.dim, pos - 1, b.swa ? spec_.window - 1 : 0u, 0, 0, n_head / L.n_kv,
                                 b.swa ? L.cap : 0u};
        dev.sequence_dispatch(st.attn, {&st.q, L.keys, L.vals, &st.att}, &apush, sizeof apush, n_head);
        mv(b.attn_output, st.att, st.ao, A);
        rms(st.ao, b.post_attention_norm.device, st.cur);
        add(st.x, st.cur);
        rms(st.x, b.ffn_norm.device, st.u);
        mv(b.ffn_gate, st.u, st.gate, n_ff);
        mv(b.ffn_up, st.u, st.up, n_ff);
        const StepPushGeglu gpush{n_ff};
        dev.sequence_dispatch(st.geglu, {&st.gate, &st.up, &st.hact}, &gpush, sizeof gpush, (n_ff + 255) / 256);
        mv(b.ffn_down, st.hact, st.f, A);
        rms(st.f, b.post_ffw_norm.device, st.cur);
        add(st.x, st.cur);
        const StepPushScale spush{A, b.out_scale};
        dev.sequence_dispatch(st.scale, {&st.x}, &spush, sizeof spush, (A + 255) / 256);
    }

    rms(st.x, output_norm_.device, st.zn);
    mv(token_embd_, st.zn, st.logits, draft_rows_);
    mv(post_projection_, st.zn, st.hnext, E);
    dev.sequence_end();

    DraftStepResult out;
    out.logits.resize(draft_rows_);
    out.h_next.resize(E);
    st.logits.download(out.logits.data(), out.logits.size() * sizeof(float));
    st.hnext.download(out.h_next.data(), out.h_next.size() * sizeof(float));
    out.argmax = 0;
    for (uint32_t i = 1; i < draft_rows_; ++i) {
        if (out.logits[i] > out.logits[static_cast<size_t>(out.argmax)]) out.argmax = static_cast<int32_t>(i);
    }
    return out;
}

}  // namespace strata::vk
