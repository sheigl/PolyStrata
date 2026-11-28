// gemma4_model.cpp - see gemma4_model.hpp.
//
// The graph is .opencode/plan/vk4-gemma4-vulkan.md §3, in the buffer list and per-token order of §10.  A layer is
// two sequences, as the Inkling runner's visits are: the attention, the three FFN input norms, the router and the
// dense MLP; then a host readback of the router's ids and weights; then the picked experts' slices and the tail.
// Reading the router back is what ends the first sequence (the expert matvecs address slices the ids choose); the
// buffers are host-visible, so that readback is a memcpy and not a queue submission.  The experts' slices go through
// one persistent host-visible staging arena and are copied into their slots inside the second sequence, so a token's
// transfers cost no allocation and no submission of their own (S5).
#include "gemma4_model.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "add.h"
#include "attn_gemma4.h"
#include "embed_q6k.h"
#include "expert_cache.hpp"
#include "geglu_mul.h"
#include "matvec_f32.h"
#include "matvec_q4_k.h"
#include "matvec_q5_0.h"
#include "matvec_q6_k.h"
#include "matvec_q8_0.h"
#include "moe_sum.h"
#include "qk_rope.h"
#include "rms_norm.h"
#include "router_softmax_topk.h"
#include "scale.h"
#include "softcap.h"

namespace strata::vk {
namespace {

using gguf::File;
using gguf::Tensor;
using gguf::Type;

// 16 bytes past every weight buffer and every expert slice, per §6's padding note: a Q6_K row is 210-byte blocks, so
// a row's start is not always word aligned and the staged last word can reach past the row; the file's own last
// token_embd row starts at an offset that is 2 mod 4.
constexpr uint64_t kPad = 16;

enum Kind { kF32, kQ8_0, kQ5_0, kQ4_K, kQ6_K };

Kind kind_of(Type type, const std::string& name) {
    switch (type) {
        case Type::F32: return kF32;
        case Type::Q8_0: return kQ8_0;
        case Type::Q5_0: return kQ5_0;
        case Type::Q4_K: return kQ4_K;
        case Type::Q6_K: return kQ6_K;
        default:
            throw std::runtime_error("gemma4: " + name + " is " + gguf::type_name(type) +
                                     "; this port has no Vulkan matvec shader for that type");
    }
}

// The matvec shape rules §6/S4 checks while loading, so a wrong tensor names itself instead of running.
uint32_t kind_block(Kind kind) {
    if (kind == kQ4_K || kind == kQ6_K) return 256;
    if (kind == kQ8_0 || kind == kQ5_0) return 32;
    return 4;   // F32: the shader reads the input a vec4 at a time
}

// The bytes of one row of `k` values: the quantized block's bytes, or four a value for F32.
uint64_t row_bytes_of(Kind kind, uint32_t k) {
    switch (kind) {
        case kQ4_K: return static_cast<uint64_t>(k / 256) * 144;
        case kQ6_K: return static_cast<uint64_t>(k / 256) * 210;
        case kQ8_0: return static_cast<uint64_t>(k / 32) * 34;
        case kQ5_0: return static_cast<uint64_t>(k / 32) * 22;
        default: return static_cast<uint64_t>(k) * 4;
    }
}

// `run.cpp`'s formula: the shared staging words a matvec's workgroup needs for a row of `k` values.
uint32_t spec_words(Kind kind, uint32_t k) {
    switch (kind) {
        case kQ8_0: return (k / 32 * 34 + 3) / 4;
        case kQ5_0: return (k / 32 * 22 + 3) / 4;
        case kQ4_K: return k / 256 * 36;
        case kQ6_K: return (k / 256 * 210 + 3) / 4;
        default: return 0;
    }
}

const uint32_t* spirv_of(Kind kind, size_t& words) {
    switch (kind) {
        case kQ4_K: words = sizeof(matvec_q4_k_spv) / sizeof(uint32_t); return matvec_q4_k_spv;
        case kQ6_K: words = sizeof(matvec_q6_k_spv) / sizeof(uint32_t); return matvec_q6_k_spv;
        case kQ5_0: words = sizeof(matvec_q5_0_spv) / sizeof(uint32_t); return matvec_q5_0_spv;
        case kQ8_0: words = sizeof(matvec_q8_0_spv) / sizeof(uint32_t); return matvec_q8_0_spv;
        default: words = sizeof(matvec_f32_spv) / sizeof(uint32_t); return matvec_f32_spv;
    }
}

struct PushRms {
    uint32_t n;
    float eps;
    float scale;
};
struct PushMatvec {
    uint32_t rows;
    uint32_t k;
    uint32_t row0;
    uint32_t x_base;
    uint32_t y_base;
};
struct PushAdd {
    uint32_t n;
};
struct PushScale {
    uint32_t n;
    float s;
};
struct PushEmbed {
    uint32_t id;
    uint32_t n;
    float scale;
};
struct PushRope {
    uint32_t n_head;
    uint32_t n_kv;
    uint32_t dim;
    uint32_t n_rot;
    uint32_t pos;
    uint32_t ring;
    uint32_t k_base;
    uint32_t v_base;
    uint32_t has_factors;
    uint32_t v_is_k;
    float eps;
    float rope_base;
};
struct PushAttn {
    uint32_t n_kv;
    uint32_t dim;
    uint32_t pos;
    uint32_t window;
    uint32_t k_base;
    uint32_t v_base;
    uint32_t per;
};
struct PushRoute {
    uint32_t n_expert;
    uint32_t n_used;
    float scale;
    float min_sum;
};
struct PushGeglu {
    uint32_t n;
};
struct PushMoeSum {
    uint32_t n;
    uint32_t n_used;
};
struct PushSoftcap {
    uint32_t n;
    float cap;
};

// One weight matrix: the file's blocks, the shape the graph uses it with, and (once uploaded) the card's copy.
struct Mat {
    Kind kind = kF32;
    uint32_t rows = 0;   // rows in use (an expert tensor: rows per expert)
    uint32_t k = 0;      // values a row
    uint64_t row_bytes = 0;
    const File* file = nullptr;
    const Tensor* tensor = nullptr;
    Buffer device;

    // S6: an expert tensor that was preloaded into host memory (--expert-ram on), or null.  A slice is then a pointer
    // into that memory and costs no file read and no vector allocation per pick; `row_ptr` is the accessor the hot
    // path uses, and null tells it to fall back to the file.
    const uint8_t* host = nullptr;

    std::vector<uint8_t> rows_at(uint32_t first, uint32_t count) const {
        return file->read(*tensor, static_cast<uint64_t>(first) * row_bytes, static_cast<uint64_t>(count) * row_bytes);
    }
    const uint8_t* row_ptr(uint32_t first) const {
        return host == nullptr ? nullptr : host + static_cast<uint64_t>(first) * row_bytes;
    }
    uint64_t expert_bytes() const { return static_cast<uint64_t>(rows) * row_bytes; }
};

struct Layer {
    bool swa = true;
    uint32_t n_head = 0;
    uint32_t n_kv = 0;
    uint32_t dim = 0;
    uint32_t n_rot = 0;
    uint32_t hq = 0;
    uint32_t kvl = 0;
    uint32_t cap = 0;        // KV rows: the window of a sliding-window layer, the context of a full one
    float rope_base = 10000.0f;
    float out_scale = 1.0f;

    Buffer attn_norm, post_attention_norm, ffn_norm, pre_ffw_norm_2, post_ffw_norm_1, post_ffw_norm_2, post_ffw_norm;
    Buffer gate_inp_scale, down_exps_scale, q_norm, k_norm;
    Mat attn_q, attn_k, attn_v, attn_output, ffn_gate_inp, ffn_gate, ffn_up, ffn_down;
    Mat gu, down;   // ffn_gate_up_exps and ffn_down_exps: read per token, or preloaded into host memory (S6)
    uint32_t gu_slot = 0;     // which ExpertSlot layout this layer's gate/up tensor has (the S5 path only)
    uint32_t down_slot = 0;
    Buffer keys, vals;

    // S6: this layer's own device arena of resident experts and the LRU that decides its hits and misses.  A layer
    // whose budget does not stretch to `n_used` slots has a default cache (slots() == 0) and uses the S5 path.
    ExpertCache cache;
    Buffer cache_gu;     // cache.slots() * gu.expert_bytes() + kPad
    Buffer cache_down;   // cache.slots() * down.expert_bytes() + kPad
};

// One S5 fallback expert layout's device slots: `n_used` copies of one expert's rows, back to back, shared by every
// layer with the same (type, k, rows) whose cache could not be enabled.  The file's quant type varies between layers
// (this file has Q8_0 and Q5_0 down projections), so a layout is keyed by (type, k, rows).
struct ExpertSlot {
    Kind kind = kF32;
    uint32_t k = 0;            // values a row
    uint32_t rows = 0;         // rows one expert has
    uint64_t row_bytes = 0;
    size_t bytes = 0;          // one expert's bytes
    Buffer device;
};

}  // namespace

struct Gemma4Model::Impl {
    const File* file = nullptr;
    Device* dev = nullptr;
    Stats stats;

    uint32_t n_layers = 0;
    uint32_t n_embd = 0;
    uint32_t n_ff = 0;
    uint32_t e_ff = 0;       // an expert's feed-forward width (704)
    uint32_t n_expert = 0;
    uint32_t n_used = 0;
    uint32_t vocab = 0;
    uint32_t ctx = 0;
    uint32_t window = 0;
    float eps = 1e-6f;
    float softcap = 30.0f;

    std::vector<Layer> stack;

    // Globals: the tied embedding table (also the output head), the output norm and the full layers' factors.
    Mat emb;
    Buffer output_norm;
    Buffer rope_factors;   // 256 F32; bound only where has_factors is set
    Buffer dummy;          // a 16-byte stand-in for a binding a layer does not use

    // Working buffers, sized for the widest layer type.
    Buffer r, xn, xn2, rin, cur, mlp, mlpn, fo, hidden, ao;
    Buffer q, att, kraw, vraw;
    Buffer g, u, h;
    Buffer eg, eu, eh, ey;
    Buffer router_logits, ids, wts;
    Buffer logits_full, capped;

    // The picked experts' slices, one device buffer per expert layout (see ExpertSlot).  A slot keeps the file's row
    // order inside an expert (704 gate rows, then 704 up rows), so a matvec addresses it with the file's own row
    // numbering shifted by the slot.  These are the S5 path, used by a layer whose cache is disabled.
    std::vector<ExpertSlot> gu_slots, down_slots;

    // S6 part 1: each layer's two expert tensors, read into host memory once at load in file order (gate/up then
    // down).  The Mats point into these blobs; a slice costs a pointer and a memcpy, never a read and a vector.  A
    // deque never moves an element it already holds, so those pointers stay valid while later layers are loaded.
    std::deque<std::vector<uint8_t>> expert_ram;
    bool preload_experts = false;

    // S6 part 2: what the model has allocated on the device, so the cache's budget can be the card's memory less it.
    uint64_t dev_alloc_bytes = 0;

    // Per-pick scratch, sized once at load and reused by every layer and token: which device slot each of the layer's
    // picks is in, and whether that slot has to be filled first.
    std::vector<uint32_t> pick_slot;
    std::vector<uint8_t> pick_miss;

    // The one persistent host-visible staging arena the expert slices are gathered into: room for the largest layer's
    // gathered gate/up tensor at `staging_gu_off` and its gathered down tensor at `staging_down_off`, both 16-byte
    // aligned.  It is allocated once at load and refilled with memcpy through its mapping; the copies into the slots
    // are recorded inside the expert sequence (S5, plan §6).  With S6's cache only the misses are gathered.
    Buffer staging;
    uint64_t staging_gu_off = 0;
    uint64_t staging_down_off = 0;

    // Kernels: one each, plus one matvec pipeline per (type, k).
    Kernel kn_rms, kn_add, kn_scale, kn_embed, kn_rope, kn_attn_swa, kn_attn_full, kn_route, kn_geglu, kn_sum,
        kn_softcap;
    std::map<std::pair<int, uint32_t>, Kernel> matvecs;

    // Diagnostics (plan §9, VK4-S4-4): null unless Gemma4Params asked for them, so the default path writes nothing.
    std::FILE* router_out = nullptr;
    std::FILE* logits_out = nullptr;
    std::vector<Gemma4RouteForce> forces;

    ~Impl();
    void dump_router(uint32_t pos, uint32_t il, const std::vector<int32_t>& picked,
                     const std::vector<float>& weights, const std::vector<float>& scores) const;
    void dump_logits(uint32_t pos, uint32_t token);

    // --- loading helpers
    const Tensor& need(const std::string& name) const;
    std::vector<float> f32(const std::string& name, size_t expect) const;
    Buffer upload_bytes(const void* data, size_t bytes);
    Buffer upload_tensor(const Tensor& tensor);
    Buffer dev_buffer(uint64_t bytes, VkBufferUsageFlags usage, bool host_visible);
    void preload_expert_tensor(const Tensor& tensor, Mat& out);
    void check_shape(const std::string& name, const Tensor& tensor, uint32_t rows, uint32_t k,
                     uint64_t copies = 1) const;
    Mat mat(const std::string& name, uint32_t rows, uint32_t k);
    Mat expert_mat(const std::string& name, uint32_t rows, uint32_t k, uint32_t experts);
    Kernel& matvec(Kind kind, uint32_t k);

    // --- the forward pass
    void forward(int32_t token, uint32_t pos);
    void mv(const Mat& m, const Buffer& x, Buffer& y, uint32_t rows, uint32_t row0 = 0, uint32_t x_base = 0,
            uint32_t y_base = 0);
    void mv(const Buffer& w, Kind kind, uint32_t k, const Buffer& x, Buffer& y, uint32_t rows, uint32_t row0,
            uint32_t x_base, uint32_t y_base);
    void rms(const Buffer& x, const Buffer& w, Buffer& y);
    void add(const Buffer& a, const Buffer& b, Buffer& out);
    void scale_stream(const Buffer& x, float s);
    void layer_attention(Layer& L, uint32_t pos);
    void layer_ffn_head(Layer& L);
    void stage_experts(Layer& L, const std::vector<int32_t>& picked);
    void copy_experts(const Layer& L);
    void layer_tail(Layer& L);
};

const Tensor& Gemma4Model::Impl::need(const std::string& name) const {
    const Tensor* tensor = file->find(name);
    if (tensor == nullptr) throw std::runtime_error("gemma4: the file has no " + name);
    return *tensor;
}

std::vector<float> Gemma4Model::Impl::f32(const std::string& name, size_t expect) const {
    const Tensor& tensor = need(name);
    if (tensor.type != Type::F32) {
        throw std::runtime_error("gemma4: " + name + " is " + gguf::type_name(tensor.type) + ", expected F32");
    }
    std::vector<float> out(expect, 0.0f);
    const std::vector<uint8_t> bytes = file->read(tensor);
    if (bytes.size() < expect * sizeof(float)) {
        throw std::runtime_error("gemma4: " + name + " holds " + std::to_string(bytes.size() / sizeof(float)) +
                                 " values, expected " + std::to_string(expect));
    }
    std::memcpy(out.data(), bytes.data(), expect * sizeof(float));
    return out;
}

// The optional per-expert down scale, shared by the model's loader and the synthetic-GGUF test.
std::vector<float> load_optional_scale(const gguf::File& file, const std::string& name, size_t n) {
    const gguf::Tensor* tensor = file.find(name);
    if (tensor == nullptr) return std::vector<float>(n, 1.0f);
    if (tensor->type != gguf::Type::F32) {
        throw std::runtime_error("gemma4: " + name + " is " + gguf::type_name(tensor->type) + ", expected F32");
    }
    const std::vector<uint8_t> bytes = file.read(*tensor);
    if (bytes.size() < n * sizeof(float)) {
        throw std::runtime_error("gemma4: " + name + " holds " + std::to_string(bytes.size() / sizeof(float)) +
                                 " values, expected " + std::to_string(n));
    }
    std::vector<float> out(n, 1.0f);
    std::memcpy(out.data(), bytes.data(), n * sizeof(float));
    return out;
}

Buffer Gemma4Model::Impl::upload_bytes(const void* data, size_t bytes) {
    const VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                     VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    Buffer buffer = dev_buffer(bytes + (bytes == 0 ? 0 : kPad), usage, false);
    buffer.upload(data, bytes);
    stats.uploads += 1;
    stats.upload_bytes += bytes;
    stats.staging_allocations += 1;   // Buffer::upload's own host-visible staging buffer, freed again at once
    return buffer;
}

Buffer Gemma4Model::Impl::upload_tensor(const Tensor& tensor) {
    if (tensor.bytes == 0) throw std::runtime_error("gemma4: " + tensor.name + " has a type this port cannot size");
    const std::vector<uint8_t> bytes = file->read(tensor);
    if (bytes.size() != tensor.bytes) throw std::runtime_error("gemma4: short read of " + tensor.name);
    return upload_bytes(bytes.data(), bytes.size());
}

// Every device-local buffer the model allocates goes through here, so the expert cache's automatic budget can subtract
// what the model already holds (S6, plan §6: the card's memory less the model's allocations less a reserve).
Buffer Gemma4Model::Impl::dev_buffer(uint64_t bytes, VkBufferUsageFlags usage, bool host_visible) {
    Buffer buffer = dev->create_buffer(bytes, usage, host_visible);
    dev_alloc_bytes += buffer.size();
    return buffer;
}

// S6 part 1: read one whole expert tensor into host RAM and point the Mat at it.  The file stores a layer's experts
// as one contiguous tensor (n_embd x rows x experts), so this is one sequential read of e.g. 2.23 GB, and every later
// pick is a pointer plus a memcpy.  The blob lives in Impl::expert_ram for the model's lifetime.
void Gemma4Model::Impl::preload_expert_tensor(const Tensor& tensor, Mat& out) {
    const auto started = std::chrono::steady_clock::now();
    std::vector<uint8_t> blob = file->read(tensor);   // the whole tensor, not a slice
    if (blob.size() != tensor.bytes) throw std::runtime_error("gemma4: short read of " + tensor.name);
    expert_ram.push_back(std::move(blob));
    const std::vector<uint8_t>& stored = expert_ram.back();
    stats.expert_ram_bytes += stored.size();
    stats.expert_ram_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    out.host = stored.data();
}

void Gemma4Model::Impl::check_shape(const std::string& name, const Tensor& tensor, uint32_t rows, uint32_t k,
                                   uint64_t copies) const {
    const uint64_t file_k = tensor.dims.size() > 0 ? tensor.dims[0] : 0;
    const uint64_t file_rows = tensor.dims.size() > 1 ? tensor.dims[1] : 1;
    if (file_k != k || file_rows != rows) {
        throw std::runtime_error("gemma4: " + name + " is " + std::to_string(file_k) + " x " +
                                 std::to_string(file_rows) + ", the graph needs " + std::to_string(k) + " x " +
                                 std::to_string(rows));
    }
    const Kind kind = kind_of(tensor.type, name);
    const uint32_t block = kind_block(kind);
    if (k % block != 0 || k % 64 != 0) {
        throw std::runtime_error("gemma4: " + name + " has k = " + std::to_string(k) + ", which a " +
                                 gguf::type_name(tensor.type) + " matvec cannot take (it needs k % " +
                                 std::to_string(block) + " == 0 and k % 64 == 0)");
    }
    const uint64_t row_bytes = row_bytes_of(kind, k);
    if (tensor.bytes != row_bytes * rows * copies) {
        throw std::runtime_error("gemma4: " + name + " holds " + std::to_string(tensor.bytes) + " bytes, " +
                                 std::to_string(row_bytes) + " x " + std::to_string(rows) +
                                 (copies == 1 ? std::string() : " x " + std::to_string(copies)) + " expected");
    }
}

Mat Gemma4Model::Impl::mat(const std::string& name, uint32_t rows, uint32_t k) {
    const Tensor& tensor = need(name);
    check_shape(name, tensor, rows, k);
    Mat out;
    out.kind = kind_of(tensor.type, name);
    out.rows = rows;
    out.k = k;
    out.row_bytes = row_bytes_of(out.kind, k);
    out.device = upload_tensor(tensor);
    return out;
}

Mat Gemma4Model::Impl::expert_mat(const std::string& name, uint32_t rows, uint32_t k, uint32_t experts) {
    const Tensor& tensor = need(name);
    if (tensor.dims.size() != 3 || tensor.dims[2] != experts) {
        throw std::runtime_error("gemma4: " + name + " is not a three-dimensional tensor of " +
                                 std::to_string(experts) + " experts");
    }
    check_shape(name, tensor, rows, k, experts);   // dims[0] = k, dims[1] = rows per expert
    Mat out;
    out.kind = kind_of(tensor.type, name);
    out.rows = rows;
    out.k = k;
    out.row_bytes = row_bytes_of(out.kind, k);
    out.file = file;
    out.tensor = &tensor;
    if (preload_experts) preload_expert_tensor(tensor, out);
    return out;
}

Kernel& Gemma4Model::Impl::matvec(Kind kind, uint32_t k) {
    const auto key = std::make_pair(static_cast<int>(kind), k);
    const auto it = matvecs.find(key);
    if (it != matvecs.end()) return it->second;
    size_t words = 0;
    const uint32_t* spirv = spirv_of(kind, words);
    return matvecs.emplace(key, dev->create_kernel(spirv, words, 3, sizeof(PushMatvec), {spec_words(kind, k)}))
        .first->second;
}

void Gemma4Model::Impl::mv(const Buffer& w, Kind kind, uint32_t k, const Buffer& x, Buffer& y, uint32_t rows,
                           uint32_t row0, uint32_t x_base, uint32_t y_base) {
    const PushMatvec push{rows, k, row0, x_base, y_base};
    dev->sequence_dispatch(matvec(kind, k), {&w, &x, &y}, &push, sizeof(push), rows);
}

void Gemma4Model::Impl::mv(const Mat& m, const Buffer& x, Buffer& y, uint32_t rows, uint32_t row0, uint32_t x_base,
                           uint32_t y_base) {
    mv(m.device, m.kind, m.k, x, y, rows, row0, x_base, y_base);
}

void Gemma4Model::Impl::rms(const Buffer& x, const Buffer& w, Buffer& y) {
    const PushRms push{n_embd, eps, 1.0f};
    dev->sequence_dispatch(kn_rms, {&x, &w, &y}, &push, sizeof(push), 1);
}

void Gemma4Model::Impl::add(const Buffer& a, const Buffer& b, Buffer& out) {
    const PushAdd push{n_embd};
    dev->sequence_dispatch(kn_add, {&a, &b, &out}, &push, sizeof(push), (n_embd + 255) / 256);
}

void Gemma4Model::Impl::scale_stream(const Buffer& x, float s) {
    const PushScale push{n_embd, s};
    dev->sequence_dispatch(kn_scale, {&x}, &push, sizeof(push), (n_embd + 255) / 256);
}

// rms(r, attn_norm) -> q, k, (v); the per-head norms and the turn; the attention; the output projection; and the
// residual.  §10 step 2.
void Gemma4Model::Impl::layer_attention(Layer& L, uint32_t pos) {
    rms(r, L.attn_norm, xn);
    mv(L.attn_q, xn, q, L.hq);
    mv(L.attn_k, xn, kraw, L.kvl);
    if (L.swa) mv(L.attn_v, xn, vraw, L.kvl);

    PushRope rope{};
    rope.n_head = L.n_head;
    rope.n_kv = L.n_kv;
    rope.dim = L.dim;
    rope.n_rot = L.n_rot;
    rope.pos = pos;
    rope.ring = L.swa ? window : 0u;
    rope.has_factors = L.swa ? 0u : 1u;
    rope.v_is_k = L.swa ? 0u : 1u;
    rope.eps = eps;
    rope.rope_base = L.rope_base;
    const Buffer& vraw_in = L.swa ? vraw : kraw;   // a full layer's V is its raw key projection
    const Buffer& factors = L.swa ? dummy : rope_factors;
    dev->sequence_dispatch(kn_rope, {&q, &kraw, &vraw_in, &L.q_norm, &L.k_norm, &factors, &L.keys, &L.vals}, &rope,
                           sizeof(rope), L.n_head + 2 * L.n_kv);

    PushAttn attn{};
    attn.n_kv = L.n_kv;
    attn.dim = L.dim;
    attn.pos = pos;
    attn.window = L.swa ? window : 0u;
    attn.per = L.n_head / L.n_kv;
    dev->sequence_dispatch(L.swa ? kn_attn_swa : kn_attn_full, {&q, &L.keys, &L.vals, &att}, &attn, sizeof(attn),
                           L.n_head);

    mv(L.attn_output, att, ao, n_embd);
    rms(ao, L.post_attention_norm, cur);
    add(r, cur, r);
}

// The three input norms, the router, and the dense MLP beside the experts.  §10 step 3, up to the host readback.
void Gemma4Model::Impl::layer_ffn_head(Layer& L) {
    rms(r, L.gate_inp_scale, rin);
    mv(L.ffn_gate_inp, rin, router_logits, n_expert);

    PushRoute route{};
    route.n_expert = n_expert;
    route.n_used = n_used;
    route.scale = 1.0f / std::sqrt(static_cast<float>(n_embd));
    route.min_sum = 6.103515625e-05f;   // 2^-14, ggml's MoE graph floor under the picked weights' sum
    dev->sequence_dispatch(kn_route, {&router_logits, &L.down_exps_scale, &ids, &wts}, &route, sizeof(route), 1);

    rms(r, L.pre_ffw_norm_2, xn2);
    rms(r, L.ffn_norm, xn);
    mv(L.ffn_gate, xn, g, n_ff);
    mv(L.ffn_up, xn, u, n_ff);
    const PushGeglu geglu{n_ff};
    dev->sequence_dispatch(kn_geglu, {&g, &u, &h}, &geglu, sizeof(geglu), (n_ff + 255) / 256);
    mv(L.ffn_down, h, mlp, n_embd);
    rms(mlp, L.post_ffw_norm_1, mlpn);
}

// S6: place the layer's picks, and gather the ones that are not resident.
//
// With the cache on, the LRU decides each pick's slot and whether it is a hit.  A hit is an expert already in one of
// the layer's device slots: nothing is gathered and nothing is copied, and the matvecs read that slot.  A miss has its
// rows memcpy'd into the persistent staging arena at the pick's own index e (from the host preload when --expert-ram
// is on, else from the file), and copy_experts copies just those picks into their slots.  With the cache off this is
// exactly S5: all eight picks are gathered at e and copied into slots 0..7.
//
// The invariant that makes one arena safe: it is refilled only after the sequence that copied it has ended AND
// waited (`sequence_end`'s fence), and the refill happens before the next sequence begins, so the device is never
// still reading the previous contents while the host overwrites them.  The buffer is HOST_COHERENT, so the writes
// need no flush; a host write is available to the device at the vkQueueSubmit that follows.
void Gemma4Model::Impl::stage_experts(Layer& L, const std::vector<int32_t>& picked) {
    const uint64_t gu_bytes = L.gu.expert_bytes();
    const uint64_t down_bytes = L.down.expert_bytes();
    auto* base = static_cast<uint8_t*>(staging.mapped());

    uint32_t misses = 0;
    if (L.cache.slots() != 0) {
        const auto& choices = L.cache.plan(picked);
        for (uint32_t e = 0; e < n_used; ++e) {
            const uint32_t id = static_cast<uint32_t>(picked[e]);
            pick_slot[e] = choices[e].slot;
            pick_miss[e] = choices[e].hit ? 0 : 1;
            if (choices[e].hit) continue;
            ++misses;
            if (const uint8_t* gate_up = L.gu.row_ptr(id * L.gu.rows)) {
                std::memcpy(base + staging_gu_off + e * gu_bytes, gate_up, gu_bytes);
            } else {
                const std::vector<uint8_t> rows = L.gu.rows_at(id * L.gu.rows, L.gu.rows);
                std::memcpy(base + staging_gu_off + e * gu_bytes, rows.data(), gu_bytes);
            }
            if (const uint8_t* down = L.down.row_ptr(id * L.down.rows)) {
                std::memcpy(base + staging_down_off + e * down_bytes, down, down_bytes);
            } else {
                const std::vector<uint8_t> rows = L.down.rows_at(id * L.down.rows, L.down.rows);
                std::memcpy(base + staging_down_off + e * down_bytes, rows.data(), down_bytes);
            }
        }
        stats.cache_hits += n_used - misses;
        stats.cache_misses += misses;
        stats.cache_evictions += L.cache.plan_evictions();
        stats.gathered_bytes += static_cast<uint64_t>(misses) * (gu_bytes + down_bytes);
        if (misses != 0) stats.arena_fills += 1;
        return;
    }

    for (uint32_t e = 0; e < n_used; ++e) {
        const uint32_t id = static_cast<uint32_t>(picked[e]);
        if (id >= n_expert) throw std::runtime_error("gemma4: the router picked expert " + std::to_string(id));
        pick_slot[e] = e;   // S5: pick e has its own slot
        pick_miss[e] = 1;
        if (const uint8_t* gate_up = L.gu.row_ptr(id * L.gu.rows)) {
            std::memcpy(base + staging_gu_off + e * gu_bytes, gate_up, gu_bytes);
        } else {
            const std::vector<uint8_t> gate_up_rows = L.gu.rows_at(id * L.gu.rows, L.gu.rows);
            std::memcpy(base + staging_gu_off + e * gu_bytes, gate_up_rows.data(), gu_bytes);
        }
        if (const uint8_t* down = L.down.row_ptr(id * L.down.rows)) {
            std::memcpy(base + staging_down_off + e * down_bytes, down, down_bytes);
        } else {
            const std::vector<uint8_t> down_rows = L.down.rows_at(id * L.down.rows, L.down.rows);
            std::memcpy(base + staging_down_off + e * down_bytes, down_rows.data(), down_bytes);
        }
    }
    stats.gathered_bytes += static_cast<uint64_t>(n_used) * (gu_bytes + down_bytes);
    stats.arena_fills += 1;
}

// The gathered slices into their slots, inside the expert sequence: the copies' full barrier orders them before the
// matvecs that read the slots.  The cache path copies one expert's two slices per miss into that pick's slot; the S5
// path copies the whole arena into slots 0..7 in two copies.  A hit has nothing to copy.
void Gemma4Model::Impl::copy_experts(const Layer& L) {
    const uint64_t gu_bytes = L.gu.expert_bytes();
    const uint64_t down_bytes = L.down.expert_bytes();
    if (L.cache.slots() != 0) {
        for (uint32_t e = 0; e < n_used; ++e) {
            if (pick_miss[e] == 0) continue;
            const VkDeviceSize slot = pick_slot[e];
            dev->sequence_copy(staging, staging_gu_off + static_cast<VkDeviceSize>(e) * gu_bytes, L.cache_gu,
                               slot * gu_bytes, gu_bytes);
            dev->sequence_copy(staging, staging_down_off + static_cast<VkDeviceSize>(e) * down_bytes, L.cache_down,
                               slot * down_bytes, down_bytes);
            stats.copies += 2;
            stats.copy_bytes += gu_bytes + down_bytes;
        }
        return;
    }
    const ExpertSlot& gu = gu_slots[L.gu_slot];
    const ExpertSlot& down = down_slots[L.down_slot];
    const VkDeviceSize gu_slice = gu.bytes * n_used;
    const VkDeviceSize down_slice = down.bytes * n_used;
    dev->sequence_copy(staging, staging_gu_off, gu.device, 0, gu_slice);
    dev->sequence_copy(staging, staging_down_off, down.device, 0, down_slice);
    stats.copies += 2;
    stats.copy_bytes += gu_slice + down_slice;
}

// The experts' matvecs, their weighted sum, and the tail: two norms and an add, then the layer's scale.  §10 step 4.
// The rows a pick's matvecs read are its slot's: gate at slot*1408, up at slot*1408 + 704, down at slot*2816 (the
// layer's own row counts), while the per-pick output buffers stay indexed by the pick's position e.
void Gemma4Model::Impl::layer_tail(Layer& L) {
    const bool cached = L.cache.slots() != 0;
    const Buffer& gu_device = cached ? L.cache_gu : gu_slots[L.gu_slot].device;
    const Buffer& down_device = cached ? L.cache_down : down_slots[L.down_slot].device;
    for (uint32_t e = 0; e < n_used; ++e) {
        const uint32_t slot = pick_slot[e];
        mv(gu_device, L.gu.kind, L.gu.k, xn2, eg, e_ff, slot * L.gu.rows, 0, e * e_ff);
        mv(gu_device, L.gu.kind, L.gu.k, xn2, eu, e_ff, slot * L.gu.rows + e_ff, 0, e * e_ff);
    }
    const PushGeglu geglu{n_used * e_ff};
    dev->sequence_dispatch(kn_geglu, {&eg, &eu, &eh}, &geglu, sizeof(geglu), (n_used * e_ff + 255) / 256);
    for (uint32_t e = 0; e < n_used; ++e) {
        mv(down_device, L.down.kind, L.down.k, eh, ey, n_embd, pick_slot[e] * L.down.rows, e * e_ff, e * n_embd);
    }
    const PushMoeSum sum{n_embd, n_used};
    dev->sequence_dispatch(kn_sum, {&ey, &wts, &fo}, &sum, sizeof(sum), (n_embd + 255) / 256);

    rms(fo, L.post_ffw_norm_2, cur);
    add(cur, mlpn, cur);
    rms(cur, L.post_ffw_norm, fo);
    add(r, fo, r);
    scale_stream(r, L.out_scale);
}

Gemma4Model::Impl::~Impl() {
    if (router_out != nullptr) std::fclose(router_out);
    if (logits_out != nullptr) std::fclose(logits_out);
}

// One line per layer and position: the eight picked experts, their weights, and every router score after the model's
// 1/sqrt(n_embd) scale, which is the tensor llama.cpp calls `ffn_moe_logits` (it applies the same factor to the
// router's input, so the two agree up to fp32 rounding).
void Gemma4Model::Impl::dump_router(uint32_t pos, uint32_t il, const std::vector<int32_t>& picked,
                                    const std::vector<float>& weights, const std::vector<float>& scores) const {
    const float scale = 1.0f / std::sqrt(static_cast<float>(n_embd));
    std::fprintf(router_out, "pos %u layer %u ids", pos, il);
    for (uint32_t e = 0; e < n_used; ++e) std::fprintf(router_out, " %d", picked[e]);
    std::fprintf(router_out, " w");
    for (uint32_t e = 0; e < n_used; ++e) std::fprintf(router_out, " %.9g", weights[e]);
    std::fprintf(router_out, " scores");
    for (uint32_t e = 0; e < n_expert; ++e) std::fprintf(router_out, " %.9g", scores[e] * scale);
    std::fprintf(router_out, "\n");
}

void Gemma4Model::Impl::dump_logits(uint32_t pos, uint32_t token) {
    std::vector<float> row(vocab);
    capped.download(row.data(), sizeof(float) * row.size());
    const int32_t header[2] = {static_cast<int32_t>(pos), static_cast<int32_t>(token)};
    std::fwrite(header, sizeof(header), 1, logits_out);
    std::fwrite(row.data(), sizeof(float), row.size(), logits_out);
    std::fflush(logits_out);
}

Gemma4Model::Gemma4Model(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Gemma4Model::~Gemma4Model() = default;
Gemma4Model::Gemma4Model(Gemma4Model&&) noexcept = default;
Gemma4Model& Gemma4Model::operator=(Gemma4Model&&) noexcept = default;

Gemma4Model Gemma4Model::load(const File& file, Device& device, const Gemma4Params& params) {
    const auto started = std::chrono::steady_clock::now();
    if (file.architecture() != "gemma4") {
        throw std::runtime_error("gemma4: the file's architecture is '" + file.architecture() + "', not 'gemma4'");
    }
    auto model = std::unique_ptr<Impl>(new Impl());
    Impl& m = *model;
    m.file = &file;
    m.dev = &device;

    const std::string arch = "gemma4.";
    m.n_layers = static_cast<uint32_t>(file.meta_u64(arch + "block_count"));
    m.n_embd = static_cast<uint32_t>(file.meta_u64(arch + "embedding_length"));
    m.n_ff = static_cast<uint32_t>(file.meta_u64(arch + "feed_forward_length"));
    m.e_ff = static_cast<uint32_t>(file.meta_u64(arch + "expert_feed_forward_length"));
    m.n_expert = static_cast<uint32_t>(file.meta_u64(arch + "expert_count"));
    m.n_used = static_cast<uint32_t>(file.meta_u64(arch + "expert_used_count"));
    m.window = static_cast<uint32_t>(file.meta_u64(arch + "attention.sliding_window"));
    m.eps = file.meta_f32(arch + "attention.layer_norm_rms_epsilon", 1e-6f);
    m.softcap = file.meta_f32(arch + "final_logit_softcapping", 30.0f);   // llama.cpp's gemma4 default
    m.ctx = params.ctx;
    if (m.n_layers == 0 || m.n_embd == 0 || m.n_ff == 0 || m.e_ff == 0 || m.n_expert == 0 || m.n_used == 0 ||
        m.window == 0) {
        throw std::runtime_error("gemma4: the file's shape metadata is incomplete");
    }
    if (m.n_used > 64) throw std::runtime_error("gemma4: " + std::to_string(m.n_used) + " experts per token");
    if (m.softcap <= 0.0f) {
        throw std::runtime_error("gemma4: final_logit_softcapping is " + std::to_string(m.softcap) +
                                 "; this build's output head always applies the soft cap");
    }
    if (m.ctx == 0) throw std::runtime_error("gemma4: --ctx must be at least 1");
    // The full layers' attention keeps ctx scores in shared memory (4 bytes each) beside a 512-value q and the
    // reduction: past 8192 a two-pass softmax would be needed, which this milestone does not have.
    if (m.ctx > 8192) {
        throw std::runtime_error("gemma4: --ctx " + std::to_string(m.ctx) +
                                 " is above 8192, the largest context this build's attention covers (it keeps one "
                                 "score per position in shared memory)");
    }

    // Diagnostics (plan §9, VK4-S4-4): opened once here and null in every other run, so the default path writes
    // nothing and reads nothing extra.  Each force is checked now, so a typo names itself instead of running.
    if (!params.router_dump.empty()) {
        m.router_out = std::fopen(params.router_dump.c_str(), "wb");
        if (m.router_out == nullptr) throw std::runtime_error("gemma4: cannot write " + params.router_dump);
    }
    if (!params.logits_dump.empty()) {
        m.logits_out = std::fopen(params.logits_dump.c_str(), "wb");
        if (m.logits_out == nullptr) throw std::runtime_error("gemma4: cannot write " + params.logits_dump);
    }
    for (const Gemma4RouteForce& force : params.force_experts) {
        if (force.layer >= m.n_layers || force.slot >= m.n_used || force.expert >= m.n_expert) {
            throw std::runtime_error("gemma4: --force-expert " + std::to_string(force.layer) + ":" +
                                     std::to_string(force.slot) + ":" + std::to_string(force.expert) +
                                     " is outside this file's " + std::to_string(m.n_layers) + " layers, " +
                                     std::to_string(m.n_used) + " slots and " + std::to_string(m.n_expert) +
                                     " experts");
        }
    }
    m.forces = params.force_experts;

    // Variant guards, as the reference loader has them: Gemma 4 does not apply these, so a file that sets them is a
    // different model than the graph below implements.
    if (file.meta_u64(arch + "attention.shared_kv_layers", 0) != 0) {
        throw std::runtime_error("gemma4: attention.shared_kv_layers is not 0; this build implements only the "
                                 "unshared Gemma 4 attention");
    }
    if (file.meta_u64(arch + "embedding_length_per_layer_input", 0) != 0) {
        throw std::runtime_error("gemma4: embedding_length_per_layer_input is not 0; this build implements only the "
                                 "plain Gemma 4 embedding");
    }

    // --- S6 part 1: the host preload's size, checked before any of it is read
    //
    // The experts are 15.1 GB in this file, so preloading is the default on a machine with the RAM for it; the refusal
    // names the figure and the flag instead of failing halfway through as an allocation error.  --expert-ram off keeps
    // exactly S5's path: every pick is a file read into a fresh vector.
    m.preload_experts = params.expert_ram;
    if (params.expert_ram && params.expert_ram_gb < 0.0) {
        throw std::runtime_error("gemma4: --expert-ram-gb is negative; it is the host RAM the expert preload may use");
    }
    if (m.preload_experts) {
        uint64_t expert_bytes = 0;
        for (uint32_t il = 0; il < m.n_layers; ++il) {
            const std::string b = "blk." + std::to_string(il) + ".";
            expert_bytes += m.need(b + "ffn_gate_up_exps.weight").bytes;
            expert_bytes += m.need(b + "ffn_down_exps.weight").bytes;
        }
        const double budget = params.expert_ram_gb * 1024.0 * 1024.0 * 1024.0;
        if (static_cast<double>(expert_bytes) > budget) {
            char message[320];
            std::snprintf(message, sizeof(message),
                          "gemma4: the expert tensors are %llu bytes (%.1f GiB) but --expert-ram-gb is %.2f; raise "
                          "--expert-ram-gb, or pass --expert-ram off to read each pick from the file instead",
                          static_cast<unsigned long long>(expert_bytes),
                          static_cast<double>(expert_bytes) / (1024.0 * 1024.0 * 1024.0), params.expert_ram_gb);
            throw std::runtime_error(message);
        }
    }

    // The query head count is one number for every layer; the key/value count and the sliding-window pattern are
    // per layer, as llama.cpp reads them (n_head(), n_head_kv(i), is_swa(i)).
    const uint32_t n_head = static_cast<uint32_t>(file.meta_u64(arch + "attention.head_count"));
    const auto kv_heads = file.meta_array(arch + "attention.head_count_kv");
    const auto pattern = file.meta_array(arch + "attention.sliding_window_pattern");
    if (n_head == 0 || kv_heads.size() < m.n_layers || pattern.size() < m.n_layers) {
        throw std::runtime_error("gemma4: the file's per-layer head counts are short");
    }
    const uint32_t dim_full = static_cast<uint32_t>(file.meta_u64(arch + "attention.key_length"));
    const uint32_t dim_swa = static_cast<uint32_t>(file.meta_u64(arch + "attention.key_length_swa", dim_full));
    const uint32_t n_rot_full = static_cast<uint32_t>(file.meta_u64(arch + "rope.dimension_count", dim_full));
    const uint32_t n_rot_swa = static_cast<uint32_t>(file.meta_u64(arch + "rope.dimension_count_swa", dim_swa));
    const float base_full = file.meta_f32(arch + "rope.freq_base", 10000.0f);
    const float base_swa = file.meta_f32(arch + "rope.freq_base_swa", base_full);

    const Tensor& emb = m.need("token_embd.weight");
    if (emb.dims.size() != 2 || emb.dims[0] != m.n_embd) {
        throw std::runtime_error("gemma4: token_embd.weight is not " + std::to_string(m.n_embd) + " values a row");
    }
    m.vocab = static_cast<uint32_t>(emb.dims[1]);
    if (file.find("output.weight") != nullptr) {
        throw std::runtime_error("gemma4: the file has an output.weight; this build implements the tied head only");
    }

    // --- the kernels
    const auto kernel = [&](const uint32_t* spirv, size_t words, uint32_t bindings, uint32_t push_bytes,
                            std::vector<uint32_t> spec = {}) {
        return device.create_kernel(spirv, words, bindings, push_bytes, std::move(spec));
    };
    m.kn_rms = kernel(rms_norm_spv, sizeof(rms_norm_spv) / sizeof(uint32_t), 3, sizeof(PushRms));
    m.kn_add = kernel(add_spv, sizeof(add_spv) / sizeof(uint32_t), 3, sizeof(PushAdd));
    m.kn_scale = kernel(scale_spv, sizeof(scale_spv) / sizeof(uint32_t), 1, sizeof(PushScale));
    m.kn_embed = kernel(embed_q6k_spv, sizeof(embed_q6k_spv) / sizeof(uint32_t), 2, sizeof(PushEmbed),
                        {static_cast<uint32_t>((static_cast<uint64_t>(m.n_embd) / 256 * 210 + 3 + 3) / 4)});
    m.kn_rope = kernel(qk_rope_spv, sizeof(qk_rope_spv) / sizeof(uint32_t), 8, sizeof(PushRope));
    m.kn_attn_swa = kernel(attn_gemma4_spv, sizeof(attn_gemma4_spv) / sizeof(uint32_t), 4, sizeof(PushAttn),
                           {m.window});
    m.kn_attn_full =
        kernel(attn_gemma4_spv, sizeof(attn_gemma4_spv) / sizeof(uint32_t), 4, sizeof(PushAttn), {m.ctx});
    m.kn_route = kernel(router_softmax_topk_spv, sizeof(router_softmax_topk_spv) / sizeof(uint32_t), 4,
                        sizeof(PushRoute), {m.n_expert});
    m.kn_geglu = kernel(geglu_mul_spv, sizeof(geglu_mul_spv) / sizeof(uint32_t), 3, sizeof(PushGeglu));
    m.kn_sum = kernel(moe_sum_spv, sizeof(moe_sum_spv) / sizeof(uint32_t), 3, sizeof(PushMoeSum));
    m.kn_softcap = kernel(softcap_spv, sizeof(softcap_spv) / sizeof(uint32_t), 2, sizeof(PushSoftcap));

    // --- the globals
    m.emb.kind = kind_of(emb.type, emb.name);
    if (m.emb.kind != kQ6_K) {
        throw std::runtime_error(std::string("gemma4: token_embd.weight is ") + gguf::type_name(emb.type) +
                                 "; embed_q6k decodes only Q6_K");
    }
    m.emb.rows = m.vocab;
    m.emb.k = m.n_embd;
    m.emb.row_bytes = row_bytes_of(m.emb.kind, m.n_embd);
    if (emb.bytes != m.emb.row_bytes * m.vocab) {
        throw std::runtime_error("gemma4: token_embd.weight holds " + std::to_string(emb.bytes) + " bytes, " +
                                 std::to_string(m.emb.row_bytes) + " x " + std::to_string(m.vocab) + " expected");
    }
    m.emb.device = m.upload_tensor(emb);
    {
        const std::vector<float> norm = m.f32("output_norm.weight", m.n_embd);
        m.output_norm = m.upload_bytes(norm.data(), sizeof(float) * norm.size());
        const std::vector<float> factors = m.f32("rope_freqs.weight", n_rot_full / 2);
        m.rope_factors = m.upload_bytes(factors.data(), sizeof(float) * factors.size());
        const uint8_t zeros[16] = {};
        m.dummy = m.upload_bytes(zeros, sizeof(zeros));
    }

    // --- the layers
    m.stack.resize(m.n_layers);
    for (uint32_t il = 0; il < m.n_layers; ++il) {
        const std::string b = "blk." + std::to_string(il) + ".";
        for (const char* scale : {"ffn_gate_exps.scale", "ffn_up_exps.scale", "ffn_gate_up_exps.scale"}) {
            if (file.find(b + scale) != nullptr) {
                throw std::runtime_error("gemma4: " + b + scale +
                                         " is present; Gemma 4 does not scale the experts' gate/up weights, so this "
                                         "file is not the variant this build implements");
            }
        }
        Layer& L = m.stack[il];
        L.swa = pattern[il] != 0;
        L.n_head = n_head;
        L.n_kv = static_cast<uint32_t>(kv_heads[il]);
        L.dim = L.swa ? dim_swa : dim_full;
        L.n_rot = L.swa ? n_rot_swa : n_rot_full;
        L.rope_base = L.swa ? base_swa : base_full;
        L.hq = L.n_head * L.dim;
        L.kvl = L.n_kv * L.dim;
        L.cap = L.swa ? m.window : m.ctx;
        if (L.n_kv == 0 || L.n_head % L.n_kv != 0) {
            throw std::runtime_error("gemma4: layer " + std::to_string(il) + " has " + std::to_string(L.n_head) +
                                     " query heads and " + std::to_string(L.n_kv) + " key heads");
        }
        if (L.n_rot > L.dim) {
            throw std::runtime_error("gemma4: layer " + std::to_string(il) + " turns " + std::to_string(L.n_rot) +
                                     " of " + std::to_string(L.dim) + " values");
        }

        const auto vec = [&](const char* name, size_t n) {
            const std::vector<float> values = m.f32(b + name, n);
            return m.upload_bytes(values.data(), sizeof(float) * values.size());
        };
        L.attn_norm = vec("attn_norm.weight", m.n_embd);
        L.post_attention_norm = vec("post_attention_norm.weight", m.n_embd);
        L.ffn_norm = vec("ffn_norm.weight", m.n_embd);
        L.pre_ffw_norm_2 = vec("pre_ffw_norm_2.weight", m.n_embd);
        L.post_ffw_norm_1 = vec("post_ffw_norm_1.weight", m.n_embd);
        L.post_ffw_norm_2 = vec("post_ffw_norm_2.weight", m.n_embd);
        L.post_ffw_norm = vec("post_ffw_norm.weight", m.n_embd);
        L.gate_inp_scale = vec("ffn_gate_inp.scale", m.n_embd);
        L.q_norm = vec("attn_q_norm.weight", L.dim);   // one head_dim-long vector, shared by every head
        L.k_norm = vec("attn_k_norm.weight", L.dim);
        {
            // Optional in Gemma 4: an absent tensor means ones, never a zero weight (plan §3; reference loader).
            const std::vector<float> scale = load_optional_scale(*m.file, b + "ffn_down_exps.scale", m.n_expert);
            L.down_exps_scale = m.upload_bytes(scale.data(), sizeof(float) * scale.size());
        }
        L.out_scale = m.f32(b + "layer_output_scale.weight", 1)[0];

        L.attn_q = m.mat(b + "attn_q.weight", L.hq, m.n_embd);
        L.attn_k = m.mat(b + "attn_k.weight", L.kvl, m.n_embd);
        if (L.swa) L.attn_v = m.mat(b + "attn_v.weight", L.kvl, m.n_embd);
        L.attn_output = m.mat(b + "attn_output.weight", m.n_embd, L.hq);
        L.ffn_gate_inp = m.mat(b + "ffn_gate_inp.weight", m.n_expert, m.n_embd);
        L.ffn_gate = m.mat(b + "ffn_gate.weight", m.n_ff, m.n_embd);
        L.ffn_up = m.mat(b + "ffn_up.weight", m.n_ff, m.n_embd);
        L.ffn_down = m.mat(b + "ffn_down.weight", m.n_embd, m.n_ff);
        L.gu = m.expert_mat(b + "ffn_gate_up_exps.weight", 2 * m.e_ff, m.n_embd, m.n_expert);
        L.down = m.expert_mat(b + "ffn_down_exps.weight", m.n_embd, m.e_ff, m.n_expert);

        const VkBufferUsageFlags kv_usage =
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        const uint64_t kv_bytes = sizeof(float) * static_cast<uint64_t>(L.cap) * L.kvl;
        L.keys = m.dev_buffer(kv_bytes, kv_usage, false);
        L.vals = m.dev_buffer(kv_bytes, kv_usage, false);
        // The caches are not zeroed: qk_rope writes row `pos` (or pos % window) before any attention reads it, and
        // every row the attention reads at `pos` was written by an earlier position of the same sequence.
    }

    // --- the working buffers, sized for the widest layer type
    const VkBufferUsageFlags any = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                   VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    const auto make = [&](size_t floats) { return m.dev_buffer(sizeof(float) * floats, any, false); };
    uint32_t hq_max = 0;
    uint32_t kvl_max = 0;
    for (const Layer& L : m.stack) {
        hq_max = std::max(hq_max, L.hq);
        kvl_max = std::max(kvl_max, L.kvl);
    }
    m.r = make(m.n_embd);
    m.xn = make(m.n_embd);
    m.xn2 = make(m.n_embd);
    m.rin = make(m.n_embd);
    m.cur = make(m.n_embd);
    m.mlp = make(m.n_embd);
    m.mlpn = make(m.n_embd);
    m.fo = make(m.n_embd);
    m.hidden = make(m.n_embd);
    m.ao = make(m.n_embd);
    m.q = make(hq_max);
    m.att = make(hq_max);
    m.kraw = make(kvl_max);
    m.vraw = make(kvl_max);
    m.g = make(m.n_ff);
    m.u = make(m.n_ff);
    m.h = make(m.n_ff);
    m.eg = make(static_cast<size_t>(m.n_used) * m.e_ff);
    m.eu = make(static_cast<size_t>(m.n_used) * m.e_ff);
    m.eh = make(static_cast<size_t>(m.n_used) * m.e_ff);
    m.ey = make(static_cast<size_t>(m.n_used) * m.n_embd);
    m.router_logits = make(m.n_expert);
    // The router's readback, host-visible: the host read is then a memcpy of 32 + 32 bytes with no staging buffer and
    // no submission, where S4 downloaded from device-local memory through a staging buffer and a queue submit twice a
    // layer.  The kernel writes them through a storage binding; the sequence's trailing barrier plus sequence_end's
    // fence make those writes visible to the host, and the memory is HOST_COHERENT so nothing needs invalidating.
    m.ids = m.dev_buffer(sizeof(int32_t) * m.n_used, any, true);
    m.wts = m.dev_buffer(sizeof(float) * m.n_used, any, true);
    m.stats.staging_allocations += 2;
    m.logits_full = make(m.vocab);
    m.capped = make(m.vocab);

    // --- S6 part 2: the per-layer device expert arenas
    //
    // Budget: what the card has device-local, less everything this model has allocated on it so far (weights, KV
    // caches, working buffers), less a 768 MiB reserve for the driver, the window system and whatever else shares the
    // card.  --expert-vram-mib N overrides that with a fixed figure.  Each layer's share is budget / layers, and its
    // slots are that share divided by the layer's own expert bytes: the down projection is Q8_0 in some layers here
    // and Q5_0 in others, so two layers can differ.  A budget that comes out at <= 0 disables the cache entirely; a
    // layer whose share cannot hold a whole token's picks (n_used experts) falls back to S5's path.
    constexpr uint64_t kReserveBytes = 768ull << 20;
    constexpr double kMib = 1024.0 * 1024.0;
    m.stats.vram_device_bytes = device.device_local_bytes();
    m.stats.vram_model_bytes = m.dev_alloc_bytes;
    uint64_t vram_budget = 0;
    if (params.expert_vram_mib != 0) {
        vram_budget = static_cast<uint64_t>(static_cast<double>(params.expert_vram_mib) * kMib);
    } else if (device.device_local_bytes() > m.dev_alloc_bytes + kReserveBytes) {
        vram_budget = device.device_local_bytes() - m.dev_alloc_bytes - kReserveBytes;
    }
    m.stats.vram_budget_bytes = vram_budget;
    if (vram_budget == 0) {
        std::fprintf(stderr,
                     "gemma4: the expert cache is off (budget 0: %.0f MiB device-local, %.0f MiB already used by the "
                     "model, %.0f MiB reserve); every pick uses S5's gather-and-copy path\n",
                     static_cast<double>(device.device_local_bytes()) / kMib,
                     static_cast<double>(m.dev_alloc_bytes) / kMib, static_cast<double>(kReserveBytes) / kMib);
    }

    // A diagnostic for the degradation below: with STRATA_VK_EXPERT_ALLOC_FAIL_MIB set, any single expert-arena
    // allocation larger than that many MiB fails as if vkAllocateMemory had returned VK_ERROR_OUT_OF_DEVICE_MEMORY.
    // It stands in for a card with less free VRAM than the budget assumed, without taking memory from the other
    // processes sharing this one; the S5 fallback's own (much smaller) buffers are still allocated.  Unset in normal
    // use, where a real VK_ERROR_OUT_OF_DEVICE_MEMORY takes the same path.
    uint64_t inject_limit = 0;
    if (const char* inject = std::getenv("STRATA_VK_EXPERT_ALLOC_FAIL_MIB")) {
        const double mib = std::strtod(inject, nullptr);
        if (mib > 0.0) inject_limit = static_cast<uint64_t>(mib * kMib);
        std::fprintf(stderr,
                     "gemma4: diagnostic: STRATA_VK_EXPERT_ALLOC_FAIL_MIB=%s, an expert arena above %.0f MiB fails "
                     "as if the device were out of memory\n",
                     inject, mib);
    }

    // Every arena this section allocated, freed before a retry so a smaller budget starts from what the card
    // actually has.  dev_alloc_bytes is the model's own running total, so it shrinks with them.
    const auto release_expert_arenas = [&]() {
        for (Layer& L : m.stack) {
            if (L.cache_gu.size() != 0) m.dev_alloc_bytes -= L.cache_gu.size();
            if (L.cache_down.size() != 0) m.dev_alloc_bytes -= L.cache_down.size();
            L.cache_gu = Buffer();
            L.cache_down = Buffer();
            L.cache = ExpertCache();
            L.gu_slot = 0;
            L.down_slot = 0;
        }
        for (const ExpertSlot& slot : m.gu_slots) m.dev_alloc_bytes -= slot.device.size();
        for (const ExpertSlot& slot : m.down_slots) m.dev_alloc_bytes -= slot.device.size();
        m.gu_slots.clear();
        m.down_slots.clear();
        m.stats.slots_per_layer.assign(m.n_layers, 0);
        m.stats.cache_layers = 0;
    };

    // The per-layer caches for `budget`, plus the shared S5 layouts for layers whose share is too small for n_used
    // slots.  A layer's cache is two allocations; a DeviceMemoryError from either leaves the caller to free what this
    // call built and try half the budget.  It never puts a layer below n_used slots: such a layer falls back whole.
    const auto allocate_expert_arenas = [&](uint64_t budget, uint32_t* fallback_layers, uint64_t* largest_need) {
        const uint64_t layer_share = m.n_layers == 0 ? 0 : budget / m.n_layers;
        *fallback_layers = 0;
        *largest_need = 0;
        // A layer without a cache needs the S5 layout buffer for its expert type: one device buffer per distinct
        // (type, k, rows), shared by every such layer.
        const auto slot_for = [&](std::vector<ExpertSlot>& slots, const Mat& weights) -> uint32_t {
            for (uint32_t i = 0; i < slots.size(); ++i) {
                if (slots[i].kind == weights.kind && slots[i].k == weights.k && slots[i].rows == weights.rows) {
                    return i;
                }
            }
            ExpertSlot slot;
            slot.kind = weights.kind;
            slot.k = weights.k;
            slot.rows = weights.rows;
            slot.row_bytes = weights.row_bytes;
            slot.bytes = static_cast<size_t>(weights.rows) * weights.row_bytes;
            slot.device = m.dev_buffer(slot.bytes * m.n_used + kPad, any, false);
            slots.push_back(std::move(slot));
            return static_cast<uint32_t>(slots.size() - 1);
        };
        for (Layer& L : m.stack) {
            const uint64_t expert_bytes = L.gu.expert_bytes() + L.down.expert_bytes();
            *largest_need = std::max(*largest_need, expert_bytes * m.n_used);
            uint64_t slots = expert_bytes == 0 ? 0 : layer_share / expert_bytes;
            slots = std::min<uint64_t>(slots, m.n_expert);
            if (slots < m.n_used) {
                // Fewer slots than picks cannot hold a whole token's picks: S5's path for this layer, with a warning.
                if (expert_bytes != 0) ++*fallback_layers;
                slots = 0;
            }
            if (slots == 0) {
                L.gu_slot = slot_for(m.gu_slots, L.gu);
                L.down_slot = slot_for(m.down_slots, L.down);
                continue;
            }
            const uint64_t cache_gu = slots * L.gu.expert_bytes() + kPad;
            const uint64_t cache_down = slots * L.down.expert_bytes() + kPad;
            if (inject_limit != 0 && (cache_gu > inject_limit || cache_down > inject_limit)) {
                throw DeviceMemoryError("simulated VK_ERROR_OUT_OF_DEVICE_MEMORY: an expert arena wants " +
                                        std::to_string(cache_gu > cache_down ? cache_gu : cache_down) +
                                        " bytes, above the " + std::to_string(inject_limit / (1024ull * 1024ull)) +
                                        " MiB diagnostic limit");
            }
            L.cache = ExpertCache(static_cast<uint32_t>(slots), m.n_expert);
            L.cache_gu = m.dev_buffer(cache_gu, any, false);
            L.cache_down = m.dev_buffer(cache_down, any, false);
            m.stats.slots_per_layer[&L - m.stack.data()] = static_cast<uint32_t>(slots);
            m.stats.cache_layers += 1;
        }
    };

    // The automatic budget assumes an otherwise idle card (it cannot know what other processes hold) and the
    // --expert-vram-mib one may still be too large for what is left.  Rather than abort on vkAllocateMemory's
    // VK_ERROR_OUT_OF_DEVICE_MEMORY, halve and retry: at 0 the cache is off and every layer uses the S5 path, which
    // needs only a few tens of MiB.  The successful path allocates exactly once, as before.
    uint32_t cache_fallback_layers = 0;
    uint64_t largest_layer_need = 0;
    uint32_t reductions = 0;
    const uint64_t wanted_budget = vram_budget;
    for (;;) {
        try {
            release_expert_arenas();
            allocate_expert_arenas(vram_budget, &cache_fallback_layers, &largest_layer_need);
            break;
        } catch (const DeviceMemoryError& error) {
            release_expert_arenas();
            if (vram_budget == 0) {
                throw;   // S5's own buffers do not fit either: there is nothing left to degrade to
            }
            const uint64_t next = vram_budget / 2;
            ++reductions;
            std::fprintf(stderr,
                         "gemma4: expert cache: the device is out of memory on a %.0f MiB budget (%s); retrying with "
                         "%.0f MiB\n",
                         static_cast<double>(vram_budget) / kMib, error.what(), static_cast<double>(next) / kMib);
            vram_budget = next;
            m.stats.vram_budget_bytes = vram_budget;
            if (vram_budget == 0) {
                std::fprintf(stderr, "gemma4: expert cache: the budget reached 0; every layer uses S5's path\n");
            }
        }
    }
    const uint64_t layer_share = m.n_layers == 0 ? 0 : vram_budget / m.n_layers;
    if (reductions != 0) {
        std::fprintf(stderr, "gemma4: expert cache: final budget %.0f MiB (requested %.0f MiB, reduced %u time%s), ",
                     static_cast<double>(vram_budget) / kMib, static_cast<double>(wanted_budget) / kMib, reductions,
                     reductions == 1 ? "" : "s");
        if (m.stats.cache_layers == 0) {
            std::fprintf(stderr, "every layer uses S5's path\n");
        } else {
            std::fprintf(stderr, "%u of %u layers cached, slots/layer", m.stats.cache_layers, m.n_layers);
            for (const uint32_t slots : m.stats.slots_per_layer) std::fprintf(stderr, " %u", slots);
            std::fprintf(stderr, "\n");
        }
    }
    if (cache_fallback_layers != 0) {
        std::fprintf(stderr,
                     "gemma4: expert cache: %u of %u layers use S5's path (a layer's share of the budget is %.1f MiB, "
                     "but its %u expert slots need up to %.1f MiB)\n",
                     cache_fallback_layers, m.n_layers, static_cast<double>(layer_share) / kMib, m.n_used,
                     static_cast<double>(largest_layer_need) / kMib);
    }

    // --- the one staging arena for the expert uploads
    //
    // Two regions, room for the largest layer's two gathered tensors (this file: 8 x 2.230 MB gate/up, 8 x 2.106 MB
    // down, so about 35 MB).  Only one layer's slices are ever in flight, so a down layout that is smaller than the
    // largest reuses the same region.  The copies into the slots are 4-byte multiples (Vulkan's VkBufferCopy rule), so
    // each region starts 16-byte aligned and every per-expert slice size is a whole number of rows.  With the cache on,
    // the arena holds only the picks that missed; its size is unchanged, since every pick may miss.
    const auto align16 = [](uint64_t v) { return (v + 15) & ~static_cast<uint64_t>(15); };
    uint64_t gu_gather = 0;
    uint64_t down_gather = 0;
    for (const Layer& L : m.stack) {
        gu_gather = std::max(gu_gather, L.gu.expert_bytes() * m.n_used);
        down_gather = std::max(down_gather, L.down.expert_bytes() * m.n_used);
    }
    m.staging_gu_off = 0;
    m.staging_down_off = align16(gu_gather);
    const uint64_t arena_bytes = align16(m.staging_down_off + down_gather) + kPad;
    m.staging = m.dev_buffer(arena_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true);
    m.stats.arena_bytes = arena_bytes;
    m.stats.staging_allocations += 1;

    // The per-pick scratch every layer and token reuses: the device slot of each pick and whether it must be filled.
    m.pick_slot.assign(m.n_used, 0);
    m.pick_miss.assign(m.n_used, 0);

    // Every matvec pipeline now, not on the first token that needs it: a pipeline is built once per (type, k) and
    // there is no reason to create one inside a token's graph.
    m.matvec(m.emb.kind, m.emb.k);
    for (const Layer& L : m.stack) {
        for (const Mat* w : {&L.attn_q, &L.attn_k, &L.attn_v, &L.attn_output, &L.ffn_gate_inp, &L.ffn_gate,
                             &L.ffn_up, &L.ffn_down, &L.gu, &L.down}) {
            if (w->k != 0) m.matvec(w->kind, w->k);
        }
    }

    m.stats.load_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    m.stats.load_uploads = m.stats.uploads;   // the rest of the count is the run's own transfers
    return Gemma4Model(std::move(model));
}

void Gemma4Model::Impl::forward(int32_t token, uint32_t pos) {
    if (token < 0 || static_cast<uint32_t>(token) >= vocab) {
        throw std::runtime_error("gemma4: token " + std::to_string(token) + " is outside the vocabulary");
    }
    if (pos >= ctx) {
        throw std::runtime_error("gemma4: position " + std::to_string(pos) + " is at or past --ctx " +
                                 std::to_string(ctx) + "; a full layer's cache holds exactly --ctx rows");
    }

    for (uint32_t il = 0; il < n_layers; ++il) {
        Layer& L = stack[il];
        dev->sequence_begin();
        if (il == 0) {
            const PushEmbed push{static_cast<uint32_t>(token), n_embd, std::sqrt(static_cast<float>(n_embd))};
            dev->sequence_dispatch(kn_embed, {&emb.device, &r}, &push, sizeof(push), 1);
        }
        layer_attention(L, pos);
        layer_ffn_head(L);
        dev->sequence_end();
        stats.sequences += 1;

        std::vector<int32_t> picked(n_used);
        std::vector<float> weights(n_used);
        ids.download(picked.data(), sizeof(int32_t) * n_used);
        wts.download(weights.data(), sizeof(float) * n_used);

        for (const Gemma4RouteForce& force : forces) {
            if (force.layer != il) continue;
            if (force.pos >= 0 && static_cast<uint32_t>(force.pos) != pos) continue;
            std::fprintf(stderr, "route force: pos %u layer %u slot %u: %d -> %u\n", pos, il, force.slot,
                         picked[force.slot], force.expert);
            picked[force.slot] = static_cast<int32_t>(force.expert);
        }
        if (router_out != nullptr) {
            std::vector<float> scores(n_expert);
            router_logits.download(scores.data(), sizeof(float) * n_expert);
            dump_router(pos, il, picked, weights, scores);
        }

        stage_experts(L, picked);
        dev->sequence_begin();
        copy_experts(L);   // the arena -> the slots, ordered before the matvecs that read them
        layer_tail(L);
        dev->sequence_end();
        stats.sequences += 1;
    }

    dev->sequence_begin();
    rms(r, output_norm, hidden);
    mv(emb, hidden, logits_full, vocab);
    const PushSoftcap cap{vocab, softcap};
    dev->sequence_dispatch(kn_softcap, {&logits_full, &capped}, &cap, sizeof(cap), (vocab + 255) / 256);
    dev->sequence_end();
    stats.sequences += 1;

    if (logits_out != nullptr) dump_logits(pos, token);
}

void Gemma4Model::forward(int32_t token, uint32_t pos) { impl_->forward(token, pos); }

const Buffer& Gemma4Model::logits() const { return impl_->capped; }
Buffer& Gemma4Model::logits() { return impl_->capped; }
uint32_t Gemma4Model::vocab() const { return impl_->vocab; }
uint32_t Gemma4Model::n_embd() const { return impl_->n_embd; }
uint32_t Gemma4Model::context() const { return impl_->ctx; }
uint32_t Gemma4Model::layers() const { return impl_->n_layers; }
uint32_t Gemma4Model::experts() const { return impl_->n_expert; }
const Gemma4Model::Stats& Gemma4Model::stats() const { return impl_->stats; }

}  // namespace strata::vk
