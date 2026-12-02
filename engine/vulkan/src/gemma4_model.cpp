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
#include <tuple>
#include <utility>
#include <vector>

#include "add.h"
#include "attn_batch.h"
#include "attn_batch_fp16.h"
#include "attn_gemma4.h"
#include "attn_gemma4_batch.h"
#include "attn_gemma4_batch_fp16.h"
#include "attn_gemma4_fp16.h"
#include "embed_q6k.h"
#include "embed_q6k_rows.h"
#include "expert_cache.hpp"
#include "expert_cpu.hpp"
#include "expert_profile.hpp"
#include "gemm_f32.h"
#include "gemm_q4_k.h"
#include "gemm_q5_0.h"
#include "gemm_q6_k.h"
#include "gemm_q8_0.h"
#include "gather_rows.h"
#include "geglu_mul.h"
#include "geglu_mul_rows.h"
#include "matvec_f32.h"
#include "matvec_q4_0.h"
#include "matvec_q4_k.h"
#include "matvec_q5_0.h"
#include "matvec_q6_k.h"
#include "matvec_q8_0.h"
#include "moe_sum.h"
#include "moe_sum_rows.h"
#include "moe_rows.hpp"
#include "qk_rope.h"
#include "qk_rope_batch.h"
#include "qk_rope_batch_fp16.h"
#include "qk_rope_fp16.h"
#include "rms_norm.h"
#include "router_softmax_topk.h"
#include "router_softmax_topk_rows.h"
#include "scale.h"
#include "scatter_rows.h"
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

// W1: a prompt batch's per-token rope and attention are submitted in segments of this many tokens.  One dispatch is
// one query head's serial scan of its keys, so a batch of 256 of them back to back in one submission, at a position
// past the sliding window, is the longest a layer's sequence gets; on the RX 580 with 1839 tokens that submission
// reset the device (found while testing Milestone 2's larger chunks; the same chunk shape failed with Milestone 1's
// per-token MoE, so it is the attention volume, not the MoE).  32 is the reference's kStageRows and the chunk size the
// batched path was measured at before anything larger existed.
constexpr uint32_t kAttentionSegment = 32;

// W1 Milestone 3: the blocked attention's token block, one warp a token in the shader's value phase.  It must equal
// attn_batch.comp's T and divides the grid's y axis.
constexpr uint32_t kAttnBlockTokens = 8;

// W3 step 1: seconds since a steady-clock reading, for the phase table.  Only called when the timing is on.
double elapsed_since(std::chrono::steady_clock::time_point started) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
}

enum Kind { kF32, kQ8_0, kQ5_0, kQ4_0, kQ4_K, kQ6_K };

Kind kind_of(Type type, const std::string& name) {
    switch (type) {
        case Type::F32: return kF32;
        case Type::Q8_0: return kQ8_0;
        case Type::Q5_0: return kQ5_0;
        case Type::Q4_0: return kQ4_0;
        case Type::Q4_K: return kQ4_K;
        case Type::Q6_K: return kQ6_K;
        default:
            throw std::runtime_error("gemma4: " + name + " is " + gguf::type_name(type) +
                                     "; this port has no Vulkan matvec shader for that type");
    }
}

// The CPU-miss tier's decoder for a weight type.  It has the kernels the story's formats need: the file's experts are
// Q4_K gate/up and Q8_0 or Q5_0 down, and the tests add Q6_K and F32.
CpuExpertType cpu_expert_type(Kind kind, const std::string& name) {
    switch (kind) {
        case kF32: return CpuExpertType::F32;
        case kQ8_0: return CpuExpertType::Q8_0;
        case kQ5_0: return CpuExpertType::Q5_0;
        case kQ4_K: return CpuExpertType::Q4_K;
        case kQ6_K: return CpuExpertType::Q6_K;
        default:
            throw std::runtime_error("gemma4: " + name + " has no CPU expert kernel (Q4_0 is not one of its formats)");
    }
}

const char* kind_name(Kind kind) {
    switch (kind) {
        case kF32: return "F32";
        case kQ8_0: return "Q8_0";
        case kQ5_0: return "Q5_0";
        case kQ4_0: return "Q4_0";
        case kQ4_K: return "Q4_K";
        case kQ6_K: return "Q6_K";
    }
    return "?";
}

// The matvec shape rules §6/S4 checks while loading, so a wrong tensor names itself instead of running.
uint32_t kind_block(Kind kind) {
    if (kind == kQ4_K || kind == kQ6_K) return 256;
    if (kind == kQ8_0 || kind == kQ5_0 || kind == kQ4_0) return 32;
    return 4;   // F32: the shader reads the input a vec4 at a time
}

// The bytes of one row of `k` values: the quantized block's bytes, or four a value for F32.
uint64_t row_bytes_of(Kind kind, uint32_t k) {
    switch (kind) {
        case kQ4_K: return static_cast<uint64_t>(k / 256) * 144;
        case kQ6_K: return static_cast<uint64_t>(k / 256) * 210;
        case kQ8_0: return static_cast<uint64_t>(k / 32) * 34;
        case kQ5_0: return static_cast<uint64_t>(k / 32) * 22;
        case kQ4_0: return static_cast<uint64_t>(k / 32) * 18;
        default: return static_cast<uint64_t>(k) * 4;
    }
}

// `run.cpp`'s formula: the shared staging words a matvec's workgroup needs for a row of `k` values.
uint32_t spec_words(Kind kind, uint32_t k) {
    switch (kind) {
        case kQ8_0: return (k / 32 * 34 + 3) / 4;
        case kQ5_0: return (k / 32 * 22 + 3) / 4;
        case kQ4_0: return (k / 32 * 18 + 3) / 4;
        case kQ4_K: return k / 256 * 36;
        case kQ6_K: return (k / 256 * 210 + 3) / 4;
        default: return 0;
    }
}

// The grouped GEMMs stage a row exactly as the matvecs do, with one extra word: a Q6_K row's 210-byte blocks leave
// the row start 0 or 2 bytes off word alignment in this file, and a row staged from an arbitrary expert slice must
// never read or write past the shared array.  The matvec's own constant is left as it is, for the serial path.
uint32_t gemm_spec_words(Kind kind, uint32_t k) {
    switch (kind) {
        case kQ8_0: return (k / 32 * 34 + 6 + 3) / 4;
        case kQ5_0: return (k / 32 * 22 + 6 + 3) / 4;
        case kQ4_K: return (k / 256 * 144 + 6 + 3) / 4;
        case kQ6_K: return (k / 256 * 210 + 6 + 3) / 4;
        default: return 0;
    }
}

const uint32_t* spirv_of(Kind kind, size_t& words) {
    switch (kind) {
        case kQ4_K: words = sizeof(matvec_q4_k_spv) / sizeof(uint32_t); return matvec_q4_k_spv;
        case kQ6_K: words = sizeof(matvec_q6_k_spv) / sizeof(uint32_t); return matvec_q6_k_spv;
        case kQ5_0: words = sizeof(matvec_q5_0_spv) / sizeof(uint32_t); return matvec_q5_0_spv;
        case kQ8_0: words = sizeof(matvec_q8_0_spv) / sizeof(uint32_t); return matvec_q8_0_spv;
        case kQ4_0: words = sizeof(matvec_q4_0_spv) / sizeof(uint32_t); return matvec_q4_0_spv;
        default: words = sizeof(matvec_f32_spv) / sizeof(uint32_t); return matvec_f32_spv;
    }
}

// The grouped GEMM's pipeline for a weight type: the matvec's row decode and staging, looped over a batch's tokens.
const uint32_t* gemm_spirv_of(Kind kind, size_t& words) {
    switch (kind) {
        // W4a adds Q4_0 for the draft's matvec only.  A guest Q4_0 target tensor must not silently take the F32
        // grouped GEMM (which would read its 18-byte blocks as floats); the batched Q4_0 GEMM is W4b's work.
        case kQ4_0: throw std::runtime_error("gemma4: no grouped GEMM for Q4_0 yet (its matvec is the W4a path)");
        case kQ4_K: words = sizeof(gemm_q4_k_spv) / sizeof(uint32_t); return gemm_q4_k_spv;
        case kQ6_K: words = sizeof(gemm_q6_k_spv) / sizeof(uint32_t); return gemm_q6_k_spv;
        case kQ5_0: words = sizeof(gemm_q5_0_spv) / sizeof(uint32_t); return gemm_q5_0_spv;
        case kQ8_0: words = sizeof(gemm_q8_0_spv) / sizeof(uint32_t); return gemm_q8_0_spv;
        default: words = sizeof(gemm_f32_spv) / sizeof(uint32_t); return gemm_f32_spv;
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
// W1's grouped GEMM: one weight row for every token of the batch, with token t's input at x_base + t*x_stride and
// its output at y_base + t*y_stride.  The same eight words are in every gemm_*.comp.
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
// W1: embed_q6k_rows.comp writes token t's row at out_base (floats) instead of at 0.
struct PushEmbedRows {
    uint32_t id;
    uint32_t n;
    uint32_t out_base;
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
// W1: qk_rope_batch.comp, qk_rope.comp plus the token's three projection rows in a token-major batch.
struct PushRopeBatch {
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
    uint32_t q_base;
    uint32_t kraw_base;
    uint32_t vraw_base;
    float eps;
    float rope_base;
};
struct PushAttn {
    uint32_t n_kv;
    uint32_t dim;
    uint32_t pos;
    uint32_t window;   // the attention span
    uint32_t k_base;
    uint32_t v_base;
    uint32_t per;
    uint32_t ring;     // the cache's row modulus; 0: use window
};
// W1: attn_gemma4_batch.comp, attn_gemma4.comp plus the ring as its own modulus and the token's Q/output rows.
struct PushAttnBatch {
    uint32_t n_kv;
    uint32_t dim;
    uint32_t pos;
    uint32_t window;
    uint32_t k_base;
    uint32_t v_base;
    uint32_t per;
    uint32_t ring;
    uint32_t q_base;
    uint32_t out_base;
};
// W1 Milestone 3: the blocked attention, a workgroup a query head and a token block.
struct PushAttnBlocked {
    uint32_t n_kv;
    uint32_t dim;
    uint32_t n_head;
    uint32_t per;
    uint32_t pos0;
    uint32_t n_tokens;
    uint32_t window;
    uint32_t ring;
    uint32_t block_tokens;
    uint32_t whole;       // SWA image rows see every key up to whole_end
    uint32_t whole_end;
};
struct PushRoute {
    uint32_t n_expert;
    uint32_t n_used;
    float scale;
    float min_sum;
};
// W1: router_softmax_topk_rows.comp, one workgroup a token, with the token's input and output bases.
struct PushRouteRows {
    uint32_t n_expert;
    uint32_t n_used;
    uint32_t in_base;
    uint32_t out_base;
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
// W1 Milestone 2's grouped prompt MoE: gather each compact row's token into a contiguous compact buffer, put the
// down outputs back in each token's own top-k order, GeGLU a run of the compact buffers, and the weighted sum in that
// order.
struct PushGatherRows {
    uint32_t n;
    uint32_t x_stride;
    uint32_t rows;
    uint32_t x_base;
    uint32_t out_base;
};
struct PushScatterRows {
    uint32_t n;
    uint32_t rows;
    uint32_t src_base;
    uint32_t dst_base;
};
struct PushGegluRows {
    uint32_t n;
    uint32_t base;
};
struct PushMoeSumRows {
    uint32_t n;
    uint32_t n_used;
    uint32_t rows;
};
struct PushSoftcap {
    uint32_t n;
    float cap;
};

// W1's push blocks against their shaders' declarations: a mismatch is a compile error here, not a wrong value at run
// time (the push block's bytes are copied verbatim, and the shader reads them by offset).
static_assert(sizeof(PushGemm) == 32, "the grouped GEMMs' eight uint32 scalars");
static_assert(sizeof(PushEmbedRows) == 16, "id, n, out_base, scale");
static_assert(sizeof(PushRopeBatch) == 60, "thirteen uint32 scalars and two floats");
static_assert(sizeof(PushAttn) == 32, "eight uint32 scalars");
static_assert(sizeof(PushAttnBatch) == 40, "ten uint32 scalars");
static_assert(sizeof(PushRouteRows) == 24, "four uint32 scalars and two floats");
static_assert(sizeof(PushAttnBlocked) == 44, "eleven uint32 scalars");
static_assert(sizeof(PushGatherRows) == 20, "five uint32 scalars");
static_assert(sizeof(PushScatterRows) == 16, "four uint32 scalars");
static_assert(sizeof(PushGegluRows) == 8, "n and base");
static_assert(sizeof(PushMoeSumRows) == 12, "n, n_used and rows");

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

    // W1: the batch capacity and the sliding-window ring.  Both 0 when --prompt-batch is off, which keeps every
    // buffer, kernel and code path of the serial graph exactly as they were.
    //
    // `ring_` is the reference's ring_ (engine/src/poly/gemma4.cpp:254-260), min(context, window + rows), and rows is
    // this model's capacity: the reference's ring holds the window plus one call's rows (gemma4.cpp:254-260), so a
    // row one token writes cannot land on a slot another token of the same call still reads, whatever order the
    // caller writes and reads them in.  This milestone writes each token's row just before its own attention; the
    // larger ring keeps the cache layout independent of that, and W1's Milestone 3 will store a whole batch first.
    uint32_t rows_ = 0;
    uint32_t ring_ = 0;
    bool batching() const { return rows_ != 0; }

    // W2: the KV cache's element format, fixed at load.  The pipelines below are built for it, so the dispatch sites
    // need no branch and a run cannot mix formats.
    bool kv_fp16_ = false;

    // W3 step 1: Stats::phases is filled only when Gemma4Params::phase_timing is on, so the default path reads no clock.
    bool timing_ = false;

    // W4b: the largest verify window (0 = no speculation).  It enlarges `ring_`/the SWA `L.cap`, nothing else.
    uint32_t spec_rows_ = 0;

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
    Buffer verify_logits, verify_capped;   // W4c: [kVerifyRowsMax * vocab] raw and softcapped

    // W1's token-major batch buffers: every row buffer is [token][row width], the layout the reference's
    // assign_scratch() gives its scratch (engine/src/poly/gemma4.cpp:412-441).  The projections are the widest layer's
    // widths (q and att n_head*dim, kraw/vraw n_kv*dim), so one buffer holds either layer type's row.  Allocated only
    // when --prompt-batch is on; `ids_b` and `wts_b` are host-visible for the batch's one router readback a layer.
    Buffer rb, xnb, xn2b, rinb, curb, mlpb, mlpnb, fob, hiddenb, aob;
    Buffer qb, attb, krawb, vrawb;
    Buffer gb, ub, hb;
    Buffer router_logitsb, idsb, wtsb;

    // W1 Milestone 2's grouped prompt MoE.  The compact buffers hold one row a token-expert pair in expert-sorted
    // order ([rr][width], rr = n * n_used): the gathered input rows, the gate/up projections and their GeGLU output,
    // and the down outputs before the place scatter.  `eyb` is those down outputs in [token][slot][n_embd] order;
    // `tokb` and `placeb` are the host-built compact-row tables; `stage_gu`/`stage_down` hold one staging round's
    // expert slices (at most n_used experts) for the grouped GEMMs.  Allocated only when --prompt-batch is on.
    Buffer xc, yc, eyb, gc, uc, hc;
    Buffer tokb, placeb;
    Buffer stage_gu, stage_down;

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
    // picks is in, and whether that slot has to be filled first.  W3 step 2 adds `pick_arena`: the arena position the
    // pick's slices are at, which is the pick's own e for a fallback gather and n_used + k for a prefetched expert.
    std::vector<uint32_t> pick_slot;
    std::vector<uint8_t> pick_miss;
    std::vector<uint32_t> pick_arena;

    // W3 step 2: the speculative prefetch.  `prefetch_experts_` is the flag's value (0 = off).  `expert_use_` counts
    // every pick per layer over the run, the ranking the prefetch uses (the reference's prior_, engine/src/poly/
    // engine.cpp:2977-2987, 6413-6421); `prefetch_pos_` maps each layer's expert id to the arena position it was
    // gathered at for the next visit (-1 when not prefetched); `last_picks_` is the previous token's pick list, kept
    // only for the statistic that tests the doc's previous-picks predictor.  All empty when the flag is off.
    uint32_t prefetch_experts_ = 0;
    std::vector<std::vector<uint32_t>> expert_use_;
    std::vector<std::vector<int32_t>> prefetch_pos_;
    std::vector<std::vector<int32_t>> last_picks_;

    // The CPU-miss tier (opt-in; all defaults off).  `cpu_pool_` is the bounded worker pool, `cpu_x` the one layer's
    // downloaded MoE input, `cpu_out` the misses' outputs in miss order, and `cpu_positions` the pick positions those
    // misses occupy, so the copy back into `ey` is in the model's top-k order.  `cpu_out_buf` is the host-visible
    // source of those copies; it is the only PCIe traffic the tier adds, and it is the outputs (11 KiB a miss), never
    // the expert weights.  `cpu_threads_` is the pool's size (0 when off).
    bool cpu_experts_ = false;
    int cpu_threads_ = 0;
    std::unique_ptr<CpuExpertPool> cpu_pool_;
    std::vector<float> cpu_x;
    std::vector<float> cpu_out;
    std::vector<CpuExpertRows> cpu_misses;
    std::vector<uint32_t> cpu_positions;
    Buffer cpu_out_buf;
    // The batched prompt's CPU half: the batch's xn2b rows read back once a layer (rows_ * n_embd), the compact rows
    // gathered on the host from them in the expert-sorted order (rows_ * n_used * n_embd), and the per-expert tasks
    // the pool runs.  These are host vectors; the misses' outputs are staged in the model's existing host-visible
    // staging arena, which is free in this mode because no expert slice is gathered into it.
    std::vector<float> cpu_batch_in;
    std::vector<float> cpu_batch_x;
    std::vector<CpuExpertBatch> cpu_batch_tasks;
    ExpertProfile profile_;     // the resident set's ranking when --expert-profile was given
    ExpertProfile run_use_;     // this run's counts when --dump-expert-use was given (layers() == 0 otherwise)
    uint32_t dense_tokens_ = 8;   // workstream D: the grouped GEMM's TOKENS specialization constant (batch path only)
    bool cpu_adaptive_ = false; // workstream A: replace the resident set with the prompt's own top slots before decode
    bool adaptive_collecting_ = false;   // true between begin_adaptive_prompt() and preload_prompt_hot_set()
    ExpertProfile prompt_use_;  // the current prompt's per-layer picks (adaptive mode only)

    // The one persistent host-visible staging arena the expert slices are gathered into: room for the largest layer's
    // gathered gate/up tensor at `staging_gu_off` and its gathered down tensor at `staging_down_off`, both 16-byte
    // aligned.  It is allocated once at load and refilled with memcpy through its mapping; the copies into the slots
    // are recorded inside the expert sequence (S5, plan §6).  With S6's cache only the misses are gathered.
    Buffer staging;
    Buffer staging_alt;   // W3 step 2: the second arena, so a prefetch never overwrites the one in use (empty when off)
    uint64_t staging_gu_off = 0;
    uint64_t staging_down_off = 0;

    // Kernels: one each, plus one matvec pipeline per (type, k).
    Kernel kn_rms, kn_add, kn_scale, kn_embed, kn_rope, kn_attn_swa, kn_attn_full, kn_route, kn_geglu, kn_sum,
        kn_softcap;
    std::map<std::pair<int, uint32_t>, Kernel> matvecs;

    // W1's batch kernels: the embedding with an output base, qk_rope and the attention with the token's row bases and
    // the ring as its own modulus, the router one workgroup a token, and one grouped GEMM pipeline per (type, k).  All
    // empty when --prompt-batch is off.
    Kernel kn_embed_rows, kn_rope_batch, kn_attn_batch_swa, kn_attn_batch_full, kn_route_batch;
    Kernel kn_gather_rows, kn_scatter_rows, kn_geglu_rows, kn_sum_rows;
    // W1 Milestone 3's blocked attention, one pipeline per head width (its specialization constant sizes the Q rows'
    // shared array, 16.5 KiB at 512 and 8.3 at 256).
    Kernel kn_attn_block_256, kn_attn_block_512;
    std::map<std::tuple<int, uint32_t, uint32_t>, Kernel> gemms;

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
    uint32_t gemm_tokens(Kind kind) const;
    Kernel& gemm(Kind kind, uint32_t k, uint32_t tokens = 0);   // 0: the dense default (Q6_K capped at 8)

    // --- the forward pass
    void forward(int32_t token, uint32_t pos);
    void forward_batch(const int32_t* tokens, uint32_t pos0, uint32_t n);
    Gemma4DraftTarget draft_target();
    void graph_serial(int32_t token, uint32_t pos);
    void graph_batch(const int32_t* tokens, uint32_t pos0, uint32_t n, bool verify = false,
                     const float* raw_embeddings = nullptr, bool whole = false,
                     std::vector<float>* hidden_out = nullptr,
                     std::vector<float>* layer0_out = nullptr);
    void forward_embeddings(const float* rows, uint32_t pos0, uint32_t n, bool whole,
                            std::vector<float>* hidden_out, std::vector<float>* layer0_out);
    void verify_batch(const int32_t* tokens, uint32_t pos0, uint32_t n, std::vector<int32_t>& argmax,
                      std::vector<float>& logits, std::vector<float>& hidden);
    void mv(const Mat& m, const Buffer& x, Buffer& y, uint32_t rows, uint32_t row0 = 0, uint32_t x_base = 0,
            uint32_t y_base = 0);
    void mv(const Buffer& w, Kind kind, uint32_t k, const Buffer& x, Buffer& y, uint32_t rows, uint32_t row0,
            uint32_t x_base, uint32_t y_base);
    // W1: one weight row for every token of a batch; token t reads x at x_base + t*x_stride and writes y at
    // y_base + t*y_stride.  W1 Milestone 2 adds `row0`: the first weight row, which is an expert's slice of the
    // staging round buffer or of its cache slot.
    void mv_rows(const Mat& m, const Buffer& x, Buffer& y, uint32_t rows, uint32_t x_base, uint32_t x_stride,
                 uint32_t y_base, uint32_t y_stride, uint32_t n_tokens, uint32_t row0 = 0, uint32_t tokens = 0);
    void mv_rows(const Buffer& w, Kind kind, uint32_t k, const Buffer& x, Buffer& y, uint32_t rows, uint32_t x_base,
                 uint32_t x_stride, uint32_t y_base, uint32_t y_stride, uint32_t n_tokens, uint32_t row0 = 0,
                 uint32_t tokens = 0);
    void rms(const Buffer& x, const Buffer& w, Buffer& y);
    void rms_rows(const Buffer& x, const Buffer& w, Buffer& y, uint32_t rows);
    void add(const Buffer& a, const Buffer& b, Buffer& out);
    void add_rows(const Buffer& a, const Buffer& b, Buffer& out, uint32_t rows);
    void scale_stream(const Buffer& x, float s);
    void scale_rows(const Buffer& x, uint32_t rows, float s);
    void layer_attention(Layer& L, uint32_t pos);
    void layer_attention_batch_front(Layer& L, uint32_t n);
    void layer_attention_batch_tokens(Layer& L, uint32_t pos0, uint32_t n);
    void layer_attention_batch_back(Layer& L, uint32_t n);
    // W1 Milestone 3: all of the chunk's K/V rows, then one blocked attention over the whole chunk.
    void layer_attention_batch_blocked(Layer& L, uint32_t pos0, uint32_t n, bool whole = false);
    // One token's qk_rope_batch (its Q row and its K/V cache row), shared by the per-token and the blocked path.
    void rope_batch_token(Layer& L, uint32_t pos, uint32_t t);
    void layer_ffn_head(Layer& L);
    void layer_ffn_head_batch(Layer& L, uint32_t n);
    // W3 step 2: `arena` is the one this layer's expert sequence reads; `use_prefetch` is true only in the serial
    // graph, where the other arena was filled with the layer's predicted experts while the previous sequence ran.
    void stage_experts(Layer& L, const std::vector<int32_t>& picked, const Buffer& arena, bool use_prefetch);
    void copy_experts(const Layer& L, const Buffer& arena);
    // The host gather of layer il's predicted experts into `arena`, ranked by expert_use_[il]; runs while the
    // previous layer's expert sequence is in flight.  A no-op when the flag is off, the layer has no cache, or no
    // expert has been picked yet.
    void prefetch_experts_for(uint32_t il, Layer& L, const Buffer& arena);
    // The CPU-miss tier's half of the expert path: place this token's picks (resident or CPU), compute nothing but the
    // resident ones on the card, and mix the CPU outputs into ey before moe_sum.  All three are no-ops off the tier.
    void stage_experts_cpu(Layer& L, const std::vector<int32_t>& picked);
    void layer_experts_cpu_hits(Layer& L, const Buffer& xbuf, uint32_t x_base);
    void preload_cpu_residents();
    // The per-layer resident fill shared by the load-time preload and the adaptive one: `profile` ranks each layer's
    // experts (null: 0..slots-1), and `skip_unchanged` leaves a slot alone when it already holds the ranked expert.
    // Adds the slots actually written to *experts and their expert bytes to *bytes.
    void preload_resident_profile(const ExpertProfile* profile, uint64_t* experts, uint64_t* bytes,
                                  bool skip_unchanged);
    // The batched prompt's CPU misses: the grouped (>= kBatchThreshold rows) and the per-token (a shorter call, or a
    // layer without a device cache) forms.  Both read the miss's x from the host and leave the cache untouched.
    void layer_experts_grouped_cpu(Layer& L, const MoeRows& rows, const std::vector<uint32_t>& missing, uint32_t n);
    void layer_experts_batch_cpu(Layer& L, uint32_t t, const std::vector<int32_t>& picked,
                                 const std::vector<float>& weights, const float* x);
    void layer_tail(Layer& L);
    void layer_moe_sum(Layer& L);
    void layer_tail_batch(Layer& L, uint32_t n);
    void layer_experts_batch(Layer& L, uint32_t t, const std::vector<int32_t>& picked,
                             const std::vector<float>& weights);

    // W1 Milestone 2: the grouped MoE of one layer's prompt batch.  The distinct experts are taken from the compact-row
    // plan; a resident expert is read in place from its cache slot, and the missing ones are staged in rounds of at
    // most n_used experts through the host arena and the stage_* buffers.  The cache is only read: slot_of() and no
    // plan().  Layers without a device cache keep the per-token S5 path (see graph_batch).
    void layer_experts_grouped(Layer& L, const int32_t* picked, uint32_t n);
    // One expert's compact rows through gate, up, GeGLU and down.  Its weights are `gu`'s rows from `gu_row0` (gate)
    // and `gu_row0 + e_ff` (up), and `down`'s from `down_row0`; its rows are [first_row, first_row + count).
    void expert_group(const Layer& L, const Buffer& gu, uint32_t gu_row0, const Buffer& down, uint32_t down_row0,
                      uint32_t first_row, uint32_t count);
    // The host half of a staging round: one expert's gate/up and down slices, copied into the arena at `gu_dst` and
    // `down_dst` (from the host preload when --expert-ram is on, else read from the file).
    void gather_expert(const Layer& L, uint32_t expert, uint8_t* gu_dst, uint8_t* down_dst) const;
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

// A grouped GEMM's pipeline per (type, k), created at load when the batched path is on (see matvec's note).
uint32_t Gemma4Model::Impl::gemm_tokens(Kind kind) const {
    // Q6_K's shader spills at 16/32 accumulators: V measured 8.61/11.57/22.07 ms at n=256 and 1.32/1.37/2.37 at
    // n=32, while Q4_K/Q8_0/F32 gain from 16/32.  Keep Q6_K at 8; the other types use the requested group.
    return kind == kQ6_K ? std::min(dense_tokens_, 8u) : dense_tokens_;
}

Kernel& Gemma4Model::Impl::gemm(Kind kind, uint32_t k, uint32_t tokens) {
    tokens = tokens == 0 ? gemm_tokens(kind) : tokens;
    const auto key = std::make_tuple(static_cast<int>(kind), k, tokens);
    const auto it = gemms.find(key);
    if (it != gemms.end()) return it->second;
    size_t words = 0;
    const uint32_t* spirv = gemm_spirv_of(kind, words);
    return gemms.emplace(key, dev->create_kernel(spirv, words, 3, sizeof(PushGemm),
                                                 {gemm_spec_words(kind, k), tokens}))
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

void Gemma4Model::Impl::mv_rows(const Buffer& w, Kind kind, uint32_t k, const Buffer& x, Buffer& y, uint32_t rows,
                                uint32_t x_base, uint32_t x_stride, uint32_t y_base, uint32_t y_stride,
                                uint32_t n_tokens, uint32_t row0, uint32_t tokens) {
    const PushGemm push{rows, k, row0, x_base, x_stride, y_base, y_stride, n_tokens};
    dev->sequence_dispatch(gemm(kind, k, tokens), {&w, &x, &y}, &push, sizeof(push), rows);
}

void Gemma4Model::Impl::mv_rows(const Mat& m, const Buffer& x, Buffer& y, uint32_t rows, uint32_t x_base,
                                uint32_t x_stride, uint32_t y_base, uint32_t y_stride, uint32_t n_tokens,
                                uint32_t row0, uint32_t tokens) {
    mv_rows(m.device, m.kind, m.k, x, y, rows, x_base, x_stride, y_base, y_stride, n_tokens, row0, tokens);
}

void Gemma4Model::Impl::rms(const Buffer& x, const Buffer& w, Buffer& y) {
    const PushRms push{n_embd, eps, 1.0f};
    dev->sequence_dispatch(kn_rms, {&x, &w, &y}, &push, sizeof(push), 1);
}

// W1: `rows` normalizations in one dispatch.  rms_norm.comp already runs one workgroup per row and indexes the row
// at `row * n`, so a token-major buffer is n workgroups and nothing else changes.
void Gemma4Model::Impl::rms_rows(const Buffer& x, const Buffer& w, Buffer& y, uint32_t rows) {
    const PushRms push{n_embd, eps, 1.0f};
    dev->sequence_dispatch(kn_rms, {&x, &w, &y}, &push, sizeof(push), rows);
}

void Gemma4Model::Impl::add(const Buffer& a, const Buffer& b, Buffer& out) {
    const PushAdd push{n_embd};
    dev->sequence_dispatch(kn_add, {&a, &b, &out}, &push, sizeof(push), (n_embd + 255) / 256);
}

// W1: the same add over `rows` contiguous token rows (each thread still touches only its own index, so an in-place
// result on `a` is safe).
void Gemma4Model::Impl::add_rows(const Buffer& a, const Buffer& b, Buffer& out, uint32_t rows) {
    const PushAdd push{rows * n_embd};
    dev->sequence_dispatch(kn_add, {&a, &b, &out}, &push, sizeof(push), (rows * n_embd + 255) / 256);
}

void Gemma4Model::Impl::scale_stream(const Buffer& x, float s) {
    const PushScale push{n_embd, s};
    dev->sequence_dispatch(kn_scale, {&x}, &push, sizeof(push), (n_embd + 255) / 256);
}

void Gemma4Model::Impl::scale_rows(const Buffer& x, uint32_t rows, float s) {
    const PushScale push{rows * n_embd, s};
    dev->sequence_dispatch(kn_scale, {&x}, &push, sizeof(push), (rows * n_embd + 255) / 256);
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
    rope.ring = L.swa ? L.cap : 0u;   // the cache's rows, which W4b enlarges to window + the verify window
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
    attn.ring = L.swa ? L.cap : 0u;   // the target's sliding-window ring equals its span; the draft's does not
    dev->sequence_dispatch(L.swa ? kn_attn_swa : kn_attn_full, {&q, &L.keys, &L.vals, &att}, &attn, sizeof(attn),
                           L.n_head);

    mv(L.attn_output, att, ao, n_embd);
    rms(ao, L.post_attention_norm, cur);
    add(r, cur, r);
}

// W1: the attention block for a whole batch, in three parts.  The norms and the three projections are one dispatch
// each over the batch's rows (the grouped GEMMs read every weight row once); the middle part is the blocked attention
// of Milestone 3 for the threshold's rows and up (one dispatch over the chunk, after every K/V row is stored), and the
// per-token attention of Milestone 1 for a call below the threshold (decode, and a final partial chunk), where one
// token's rope row is written immediately before its own attention.
//
// front runs inside the caller's open sequence; the middle part owns its submissions; back runs inside a sequence the
// caller opens again afterwards.
void Gemma4Model::Impl::layer_attention_batch_front(Layer& L, uint32_t n) {
    rms_rows(rb, L.attn_norm, xnb, n);
    mv_rows(L.attn_q, xnb, qb, L.hq, 0, n_embd, 0, L.hq, n);
    mv_rows(L.attn_k, xnb, krawb, L.kvl, 0, n_embd, 0, L.kvl, n);
    if (L.swa) mv_rows(L.attn_v, xnb, vrawb, L.kvl, 0, n_embd, 0, L.kvl, n);
}

// One token's qk_rope_batch: its Q row normed and turned in place, and its K/V row written to the cache at pos % ring
// (a sliding-window layer) or pos (a full one).  Both the per-token path and the blocked path use it, so the cache row
// a token reads is always the one this wrote.
void Gemma4Model::Impl::rope_batch_token(Layer& L, uint32_t pos, uint32_t t) {
    PushRopeBatch rope{};
    rope.n_head = L.n_head;
    rope.n_kv = L.n_kv;
    rope.dim = L.dim;
    rope.n_rot = L.n_rot;
    rope.pos = pos;
    rope.ring = L.swa ? ring_ : 0u;
    rope.has_factors = L.swa ? 0u : 1u;
    rope.v_is_k = L.swa ? 0u : 1u;
    rope.q_base = t * L.hq;
    rope.kraw_base = t * L.kvl;
    rope.vraw_base = t * L.kvl;
    rope.eps = eps;
    rope.rope_base = L.rope_base;
    const Buffer& vraw_in = L.swa ? vrawb : krawb;   // a full layer's V is its raw key projection
    const Buffer& factors = L.swa ? dummy : rope_factors;
    dev->sequence_dispatch(kn_rope_batch,
                           {&qb, &krawb, &vraw_in, &L.q_norm, &L.k_norm, &factors, &L.keys, &L.vals}, &rope,
                           sizeof(rope), L.n_head + 2 * L.n_kv);
}

// A call below the 32-row threshold: the per-token attention, one token a time, interleaved rope then attention, in
// segments of kAttentionSegment tokens so one submission never holds a whole chunk of them (a very long submission
// reset the device at 1839 tokens before the segmentation).  This is decode's shape too; the serial graph has its own.
void Gemma4Model::Impl::layer_attention_batch_tokens(Layer& L, uint32_t pos0, uint32_t n) {
    const auto started = std::chrono::steady_clock::now();
    for (uint32_t first = 0; first < n; first += kAttentionSegment) {
        const uint32_t count = std::min(kAttentionSegment, n - first);
        dev->sequence_begin();
        for (uint32_t t = first; t < first + count; ++t) {
            rope_batch_token(L, pos0 + t, t);

            PushAttnBatch attn{};
            attn.n_kv = L.n_kv;
            attn.dim = L.dim;
            attn.pos = pos0 + t;
            attn.window = L.swa ? window : 0u;
            attn.k_base = 0;
            attn.v_base = 0;
            attn.per = L.n_head / L.n_kv;
            attn.ring = L.swa ? ring_ : 0u;
            attn.q_base = t * L.hq;
            attn.out_base = t * L.hq;
            dev->sequence_dispatch(L.swa ? kn_attn_batch_swa : kn_attn_batch_full, {&qb, &L.keys, &L.vals, &attb},
                                   &attn, sizeof(attn), L.n_head);
        }
        dev->sequence_end();
        stats.sequences += 1;
    }
    stats.attention_seconds +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
}

// W1 Milestone 3: the whole chunk's attention, blocked.  Every token's K/V row is written first (one qk_rope_batch a
// token, in one submission), then one dispatch runs the blocked kernel over the chunk: one workgroup a (query head,
// token block of kAttnBlockTokens), key blocks of 32, the online softmax and the per-token mask of attn_batch.comp.
// Causality is the mask, not the order of the writes: the chunk's rows are all in the cache before any query reads one.
void Gemma4Model::Impl::layer_attention_batch_blocked(Layer& L, uint32_t pos0, uint32_t n, bool whole) {
    const auto started = std::chrono::steady_clock::now();
    dev->sequence_begin();
    for (uint32_t t = 0; t < n; ++t) {
        rope_batch_token(L, pos0 + t, t);
    }
    PushAttnBlocked attn{};
    attn.n_kv = L.n_kv;
    attn.dim = L.dim;
    attn.n_head = L.n_head;
    attn.per = L.n_head / L.n_kv;
    attn.pos0 = pos0;
    attn.n_tokens = n;
    attn.window = L.swa ? window : 0u;
    attn.ring = L.swa ? ring_ : 0u;
    attn.block_tokens = kAttnBlockTokens;
    attn.whole = (whole && L.swa) ? 1u : 0u;
    attn.whole_end = pos0 + n - 1u;
    const Kernel& kernel = L.dim <= 256 ? kn_attn_block_256 : kn_attn_block_512;
    const uint32_t blocks = (n + kAttnBlockTokens - 1) / kAttnBlockTokens;
    dev->sequence_dispatch(kernel, {&qb, &L.keys, &L.vals, &attb}, &attn, sizeof(attn), L.n_head, blocks);
    dev->sequence_end();
    stats.sequences += 1;
    stats.attention_seconds +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
}

void Gemma4Model::Impl::layer_attention_batch_back(Layer& L, uint32_t n) {
    mv_rows(L.attn_output, attb, aob, n_embd, 0, L.hq, 0, n_embd, n);
    rms_rows(aob, L.post_attention_norm, curb, n);
    add_rows(rb, curb, rb, n);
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

// W1: the FFN's front half for a batch.  The three norms cover every token's row in one dispatch; each projection is a
// grouped GEMM; the router is one dispatch with a workgroup a token, so the host reads the whole batch's picks with
// one download a layer.  The dense MLP's order is the serial graph's (gate, up, GeGLU, down, post-norm).
void Gemma4Model::Impl::layer_ffn_head_batch(Layer& L, uint32_t n) {
    rms_rows(rb, L.gate_inp_scale, rinb, n);
    mv_rows(L.ffn_gate_inp, rinb, router_logitsb, n_expert, 0, n_embd, 0, n_expert, n);

    PushRouteRows route{};
    route.n_expert = n_expert;
    route.n_used = n_used;
    route.in_base = 0;
    route.out_base = 0;
    route.scale = 1.0f / std::sqrt(static_cast<float>(n_embd));
    route.min_sum = 6.103515625e-05f;   // 2^-14, ggml's MoE graph floor under the picked weights' sum
    dev->sequence_dispatch(kn_route_batch, {&router_logitsb, &L.down_exps_scale, &idsb, &wtsb}, &route, sizeof(route),
                           n);

    rms_rows(rb, L.pre_ffw_norm_2, xn2b, n);
    rms_rows(rb, L.ffn_norm, xnb, n);
    mv_rows(L.ffn_gate, xnb, gb, n_ff, 0, n_embd, 0, n_ff, n);
    mv_rows(L.ffn_up, xnb, ub, n_ff, 0, n_embd, 0, n_ff, n);
    const PushGeglu geglu{n * n_ff};
    dev->sequence_dispatch(kn_geglu, {&gb, &ub, &hb}, &geglu, sizeof(geglu), (n * n_ff + 255) / 256);
    mv_rows(L.ffn_down, hb, mlpb, n_embd, 0, n_ff, 0, n_embd, n);
    rms_rows(mlpb, L.post_ffw_norm_1, mlpnb, n);
}

// S6: place the layer's picks, and gather the ones that are not resident.
//
// With the cache on, the LRU decides each pick's slot and whether it is a hit.  A hit is an expert already in one of
// the layer's device slots: nothing is gathered and nothing is copied, and the matvecs read that slot.  A miss has its
// rows memcpy'd into the staging arena at the pick's own index e (from the host preload when --expert-ram is on, else
// from the file), and copy_experts copies just those picks into their slots.  With the cache off this is exactly S5:
// all eight picks are gathered at e and copied into slots 0..7.
//
// W3 step 2: a miss whose expert the previous layer's prefetch already gathered into `arena` copies from there (at
// position n_used + k) and is not gathered again; `pick_arena[e]` records which.  The prefetch's prediction is only a
// hint - the plan still decides hit or miss from the cache, and a wrong prediction changes nothing but the host time.
//
// The arena invariant: an arena is refilled by the host only while no sequence that reads it is in flight.  With the
// flag off that is guaranteed by sequence_end's fence.  With it on, the graph has two arenas: layer L's expert
// sequence reads arena L%2 asynchronously, the host fills the other arena for layer L+1 during that sequence, and
// sequence_wait before the next layer's work ends the read.  The other arena's previous reader was layer L-1's
// sequence, whose wait happened before layer L's stage, so the two never overlap.  The buffer is HOST_COHERENT, so the
// writes need no flush; a host write is available to the device at the vkQueueSubmit that follows.
void Gemma4Model::Impl::stage_experts(Layer& L, const std::vector<int32_t>& picked, const Buffer& arena,
                                      bool use_prefetch) {
    const uint32_t il = static_cast<uint32_t>(&L - stack.data());
    const uint64_t gu_bytes = L.gu.expert_bytes();
    const uint64_t down_bytes = L.down.expert_bytes();
    auto* base = static_cast<uint8_t*>(arena.mapped());

    uint32_t misses = 0;
    if (L.cache.slots() != 0) {
        const auto& choices = L.cache.plan(picked);
        for (uint32_t e = 0; e < n_used; ++e) {
            const uint32_t id = static_cast<uint32_t>(picked[e]);
            pick_slot[e] = choices[e].slot;
            pick_miss[e] = choices[e].hit ? 0 : 1;
            if (choices[e].hit) continue;
            ++misses;
            const int32_t ahead = use_prefetch ? prefetch_pos_[il][id] : -1;
            if (ahead >= 0) {
                pick_arena[e] = static_cast<uint32_t>(ahead);
                stats.prefetch_used += 1;
                continue;
            }
            pick_arena[e] = e;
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
        pick_arena[e] = e;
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
// matvecs that read the slots.  The cache path copies one expert's two slices per miss into that pick's slot, from the
// pick's arena position (e for a fallback gather, n_used + k for a prefetched one); the S5 path copies the whole arena
// into slots 0..7 in two copies.  A hit has nothing to copy.
void Gemma4Model::Impl::copy_experts(const Layer& L, const Buffer& arena) {
    const uint64_t gu_bytes = L.gu.expert_bytes();
    const uint64_t down_bytes = L.down.expert_bytes();
    if (L.cache.slots() != 0) {
        for (uint32_t e = 0; e < n_used; ++e) {
            if (pick_miss[e] == 0) continue;
            const VkDeviceSize slot = pick_slot[e];
            const VkDeviceSize from = pick_arena[e];
            dev->sequence_copy(arena, staging_gu_off + from * gu_bytes, L.cache_gu, slot * gu_bytes, gu_bytes);
            dev->sequence_copy(arena, staging_down_off + from * down_bytes, L.cache_down, slot * down_bytes, down_bytes);
            stats.copies += 2;
            stats.copy_bytes += gu_bytes + down_bytes;
        }
        return;
    }
    const ExpertSlot& gu = gu_slots[L.gu_slot];
    const ExpertSlot& down = down_slots[L.down_slot];
    const VkDeviceSize gu_slice = gu.bytes * n_used;
    const VkDeviceSize down_slice = down.bytes * n_used;
    dev->sequence_copy(arena, staging_gu_off, gu.device, 0, gu_slice);
    dev->sequence_copy(arena, staging_down_off, down.device, 0, down_slice);
    stats.copies += 2;
    stats.copy_bytes += gu_slice + down_slice;
}

// W3 step 2: gather layer il's predicted experts into `arena`, to be consumed by this token's visit to il.
//
// The prediction is the reference's plan_ahead (engine/src/poly/engine.cpp:2977-2987): of the experts not resident in
// the layer's cache, the most often picked so far go first.  A previous token's picks are not a predictor here: they
// are exactly what the LRU keeps, so they are resident and have nothing to prefetch.  The statistic below measures
// that claim (previous_picks_nonresident stays at 0 when it holds).
//
// Nothing here touches a cache slot or the LRU: the gather only pre-fills an arena the layer's own stage will read if
// the router agrees.
void Gemma4Model::Impl::prefetch_experts_for(uint32_t il, Layer& L, const Buffer& arena) {
    if (prefetch_experts_ == 0) return;
    std::fill(prefetch_pos_[il].begin(), prefetch_pos_[il].end(), -1);
    if (L.cache.slots() == 0) return;

    for (const int32_t id : last_picks_[il]) {
        if (id < 0 || static_cast<uint32_t>(id) >= n_expert) continue;
        stats.previous_picks_seen += 1;
        if (L.cache.slot_of(static_cast<uint32_t>(id)) < 0) stats.previous_picks_nonresident += 1;
    }

    std::vector<std::pair<uint32_t, uint32_t>> ranked;   // (times picked, expert)
    ranked.reserve(n_expert);
    for (uint32_t e = 0; e < n_expert; ++e) {
        if (expert_use_[il][e] != 0 && L.cache.slot_of(e) < 0) ranked.emplace_back(expert_use_[il][e], e);
    }
    if (ranked.empty()) return;
    const size_t take = std::min<size_t>(prefetch_experts_, ranked.size());
    std::stable_sort(ranked.begin(), ranked.end(),
                     [](const std::pair<uint32_t, uint32_t>& a, const std::pair<uint32_t, uint32_t>& b) {
                         return a.first > b.first;
                     });

    const uint64_t gu_bytes = L.gu.expert_bytes();
    const uint64_t down_bytes = L.down.expert_bytes();
    auto* base = static_cast<uint8_t*>(arena.mapped());
    for (size_t k = 0; k < take; ++k) {
        const uint32_t e = ranked[k].second;
        gather_expert(L, e, base + staging_gu_off + (n_used + k) * gu_bytes,
                      base + staging_down_off + (n_used + k) * down_bytes);
        prefetch_pos_[il][e] = static_cast<int32_t>(n_used + k);
        stats.prefetched_experts += 1;
        stats.prefetched_bytes += gu_bytes + down_bytes;
    }
    stats.arena_fills += 1;
}

// The weighted sum of the picks in the router's order, then the tail: two norms and an add, the residual and the
// layer's scale.  §10 step 4.  It is its own method because the CPU-miss tier fills the misses' ey rows between the
// resident experts' matvecs and this sum (see graph_serial).
void Gemma4Model::Impl::layer_moe_sum(Layer& L) {
    const PushMoeSum sum{n_embd, n_used};
    dev->sequence_dispatch(kn_sum, {&ey, &wts, &fo}, &sum, sizeof(sum), (n_embd + 255) / 256);

    rms(fo, L.post_ffw_norm_2, cur);
    add(cur, mlpn, cur);
    rms(cur, L.post_ffw_norm, fo);
    add(r, fo, r);
    scale_stream(r, L.out_scale);
}

// The experts' matvecs, their weighted sum, and the tail.  The rows a pick's matvecs read are its slot's: gate at
// slot*1408, up at slot*1408 + 704, down at slot*2816 (the layer's own row counts), while the per-pick output buffers
// stay indexed by the pick's position e.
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
    layer_moe_sum(L);
}

// The CPU-miss tier's hot set, loaded once: each layer's `slots` resident experts (the profile's most used ones, or
// experts 0..slots-1 without a profile) are copied from the host preload into that layer's device slots, and
// ExpertCache::preload records them as resident.  The set is frozen for the run.  The
// picks outside it are the tier's CPU misses; they are never gathered, copied, promoted or evicted, so the only expert
// bytes that cross PCIe are these load-time residents.  A layer without a device cache keeps its (unused) S5 layout
// and has no residents: every pick is a CPU miss.
void Gemma4Model::Impl::preload_cpu_residents() {
    const auto started = std::chrono::steady_clock::now();
    cpu_out_buf = dev_buffer(sizeof(float) * n_used * n_embd + kPad, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true);
    stats.staging_allocations += 1;
    if (rows_ != 0) {
        // The batched prompt's host half.  The staging arena is free in this mode (no expert slice is gathered), so
        // the misses' compact outputs use it instead of a new device buffer; refuse a batch capacity whose outputs
        // would not fit rather than run off the end.
        cpu_batch_in.assign(static_cast<size_t>(rows_) * n_embd, 0.0f);
        cpu_batch_x.assign(static_cast<size_t>(rows_) * n_used * n_embd, 0.0f);
        cpu_batch_tasks.reserve(n_expert);
        const uint64_t need = static_cast<uint64_t>(rows_) * n_used * n_embd * sizeof(float);
        if (need > staging.size()) {
            throw std::runtime_error("gemma4: the CPU tier's batch outputs need " + std::to_string(need) +
                                     " bytes but the staging arena holds " + std::to_string(staging.size()) +
                                     "; lower --prompt-batch");
        }
    }
    preload_resident_profile(profile_.layers() != 0 ? &profile_ : nullptr, &stats.cpu_resident_experts,
                             &stats.cpu_resident_bytes, false);
    stats.cpu_resident_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    std::fprintf(stderr,
                 "gemma4: CPU experts: %llu resident experts (%.1f GiB) copied into the device caches in %.1f s; the "
                 "set is frozen, and every other pick is computed here\n",
                 static_cast<unsigned long long>(stats.cpu_resident_experts),
                 static_cast<double>(stats.cpu_resident_bytes) / (1024.0 * 1024.0 * 1024.0),
                 stats.cpu_resident_seconds);
}

// The shared resident fill.  `profile` ranks each layer's experts (null means experts 0..slots-1); `skip_unchanged`
// is the adaptive preload's: a slot that already holds the ranked expert keeps its bytes and no copy is recorded (the
// prompt's set and the initial static set overlap, and the device copy is the cost that must be measured).  The cache
// is only read for its old occupants and then preloaded, so this never evicts a pick or touches the LRU's plan; it
// must run between sequences.
void Gemma4Model::Impl::preload_resident_profile(const ExpertProfile* profile, uint64_t* experts, uint64_t* bytes,
                                                 bool skip_unchanged) {
    for (Layer& L : stack) {
        const uint32_t slots = L.cache.slots();
        if (slots == 0) continue;
        const uint32_t resident = std::min<uint32_t>(slots, n_expert);
        const uint32_t il = static_cast<uint32_t>(&L - stack.data());
        std::vector<int32_t> ids = profile != nullptr ? profile->top(il, resident) : std::vector<int32_t>();
        if (ids.empty()) {
            ids.resize(resident);
            for (uint32_t s = 0; s < resident; ++s) ids[s] = static_cast<int32_t>(s);
        }
        std::vector<int32_t> old(resident, -1);
        if (skip_unchanged) {
            for (uint32_t s = 0; s < resident; ++s) old[s] = L.cache.occupant(s);
        }
        L.cache.preload(ids);
        const uint64_t gu_bytes = L.gu.expert_bytes();
        const uint64_t down_bytes = L.down.expert_bytes();
        auto* base = static_cast<uint8_t*>(staging.mapped());
        for (uint32_t first = 0; first < resident; first += n_used) {
            const uint32_t count = std::min(n_used, resident - first);
            uint32_t packed = 0;
            for (uint32_t k = 0; k < count; ++k) {
                const uint32_t slot = first + k;
                if (skip_unchanged && old[slot] == ids[slot]) continue;
                gather_expert(L, static_cast<uint32_t>(ids[slot]),
                              base + staging_gu_off + static_cast<uint64_t>(packed) * gu_bytes,
                              base + staging_down_off + static_cast<uint64_t>(packed) * down_bytes);
                ++packed;
            }
            if (packed == 0) continue;
            dev->sequence_begin();
            uint32_t copied = 0;
            for (uint32_t k = 0; k < count; ++k) {
                const uint32_t slot = first + k;
                if (skip_unchanged && old[slot] == ids[slot]) continue;
                dev->sequence_copy(staging, staging_gu_off + static_cast<uint64_t>(copied) * gu_bytes, L.cache_gu,
                                   static_cast<uint64_t>(slot) * gu_bytes, gu_bytes);
                dev->sequence_copy(staging, staging_down_off + static_cast<uint64_t>(copied) * down_bytes,
                                   L.cache_down, static_cast<uint64_t>(slot) * down_bytes, down_bytes);
                ++copied;
            }
            dev->sequence_end();
            *experts += copied;
            *bytes += static_cast<uint64_t>(copied) * (gu_bytes + down_bytes);
        }
    }
}

// One token's picks for the CPU-miss tier.  The cache is read, never planned: slot_of() says which picks are
// resident (a GPU matvec in that slot, exactly the all-GPU path's hit), and every other pick is appended to
// cpu_misses as pointers into the host preload.  Nothing is gathered into the arena, no slot is chosen, filled or
// evicted, and no expert byte moves over PCIe.  The host-preload/device-buffer invariant: a CPU miss reads
// L.gu.row_ptr / L.down.row_ptr (--expert-ram's host copy) and never a device buffer, the mapped staging arena or the
// file; a null pointer is a loader bug and throws here rather than reading somewhere else.
void Gemma4Model::Impl::stage_experts_cpu(Layer& L, const std::vector<int32_t>& picked) {
    cpu_misses.clear();
    const uint32_t slots = L.cache.slots();
    uint32_t misses = 0;
    for (uint32_t e = 0; e < n_used; ++e) {
        const uint32_t id = static_cast<uint32_t>(picked[e]);
        if (id >= n_expert) {
            throw std::runtime_error("gemma4: the router picked expert " + std::to_string(id));
        }
        const int32_t slot = slots == 0 ? -1 : L.cache.slot_of(id);
        if (slot >= 0) {
            pick_slot[e] = static_cast<uint32_t>(slot);
            pick_miss[e] = 0;
            continue;
        }
        pick_slot[e] = 0;   // a miss has no slot; layer_experts_cpu_hits never reads it
        pick_miss[e] = 1;
        const uint8_t* gate_up = L.gu.row_ptr(id * L.gu.rows);
        const uint8_t* down = L.down.row_ptr(id * L.down.rows);
        if (gate_up == nullptr || down == nullptr) {
            throw std::runtime_error("gemma4: CPU experts need the host preload, and layer " +
                                     std::to_string(&L - stack.data()) + " has no host copy of its experts");
        }
        cpu_misses.push_back({gate_up, down});
        cpu_positions[misses] = e;
        ++misses;
    }
    stats.cache_hits += n_used - misses;
    stats.cache_misses += misses;
    // Deliberately no gathered_bytes and no arena_fills: the misses sent no expert weights anywhere.
}

// The resident picks' gate/up and down matvecs and the GeGLU that joins them; a CPU miss has no dispatch here, and
// layer_moe_sum() later reads its output from the host.  The dispatch order and the slot arithmetic are layer_tail's,
// so a resident expert computes exactly the value the all-GPU path computes.
void Gemma4Model::Impl::layer_experts_cpu_hits(Layer& L, const Buffer& xbuf, uint32_t x_base) {
    uint32_t hits = 0;
    for (uint32_t e = 0; e < n_used; ++e) hits += pick_miss[e] == 0 ? 1u : 0u;
    if (hits == 0) return;   // only misses: the first submission has no work at all
    const Buffer& gu_device = L.cache_gu;
    const Buffer& down_device = L.cache_down;
    for (uint32_t e = 0; e < n_used; ++e) {
        if (pick_miss[e] != 0) continue;
        const uint32_t slot = pick_slot[e];
        mv(gu_device, L.gu.kind, L.gu.k, xbuf, eg, e_ff, slot * L.gu.rows, x_base, e * e_ff);
        mv(gu_device, L.gu.kind, L.gu.k, xbuf, eu, e_ff, slot * L.gu.rows + e_ff, x_base, e * e_ff);
    }
    const PushGeglu geglu{n_used * e_ff};
    dev->sequence_dispatch(kn_geglu, {&eg, &eu, &eh}, &geglu, sizeof(geglu), (n_used * e_ff + 255) / 256);
    for (uint32_t e = 0; e < n_used; ++e) {
        if (pick_miss[e] != 0) continue;
        mv(down_device, L.down.kind, L.down.k, eh, ey, n_embd, pick_slot[e] * L.down.rows, e * e_ff, e * n_embd);
    }
}

// W1: one token's routed experts inside a batch call.  The staging, the slot copies, the eight picks' matvecs, GeGLU,
// the down projections and their weighted sum are the serial graph's, run for this token alone (Milestone 1 does not
// group the MoE; that is Milestone 2).  Two things differ, both because the token's rows are in the batch buffers:
// the experts' input is read at token t's row of xn2b (the matvec's x_base), and moe_sum's output is copied to token
// t's row of fob for the batched tail.  The router's weights arrive in the host-visible wts_b; moe_sum reads the
// single-token wts buffer, which is host-visible too, so the token's eight weights are a memcpy before the sequence.
//
// The arena invariant of stage_experts is unchanged: this call is made between sequences (the previous one has ended
// and waited), and the copies into the slots are recorded inside this token's own sequence.
void Gemma4Model::Impl::layer_experts_batch(Layer& L, uint32_t t, const std::vector<int32_t>& picked,
                                            const std::vector<float>& weights) {
    if (weights.size() != n_used || picked.size() != n_used) {
        throw std::logic_error("gemma4: a batch token's router readback is not n_used values");
    }
    const auto t_gather = timing_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    stage_experts(L, picked, staging, false);
    if (timing_) stats.phases.gather += elapsed_since(t_gather);
    std::memcpy(wts.mapped(), weights.data(), sizeof(float) * n_used);

    const bool cached = L.cache.slots() != 0;
    const Buffer& gu_device = cached ? L.cache_gu : gu_slots[L.gu_slot].device;
    const Buffer& down_device = cached ? L.cache_down : down_slots[L.down_slot].device;

    const auto t_experts = timing_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    dev->sequence_begin();
    copy_experts(L, staging);   // the arena -> the slots, ordered before the matvecs that read them
    const uint32_t x_base = t * n_embd;
    for (uint32_t e = 0; e < n_used; ++e) {
        const uint32_t slot = pick_slot[e];
        mv(gu_device, L.gu.kind, L.gu.k, xn2b, eg, e_ff, slot * L.gu.rows, x_base, e * e_ff);
        mv(gu_device, L.gu.kind, L.gu.k, xn2b, eu, e_ff, slot * L.gu.rows + e_ff, x_base, e * e_ff);
    }
    const PushGeglu geglu{n_used * e_ff};
    dev->sequence_dispatch(kn_geglu, {&eg, &eu, &eh}, &geglu, sizeof(geglu), (n_used * e_ff + 255) / 256);
    for (uint32_t e = 0; e < n_used; ++e) {
        mv(down_device, L.down.kind, L.down.k, eh, ey, n_embd, pick_slot[e] * L.down.rows, e * e_ff, e * n_embd);
    }
    const PushMoeSum sum{n_embd, n_used};
    dev->sequence_dispatch(kn_sum, {&ey, &wts, &fo}, &sum, sizeof(sum), (n_embd + 255) / 256);
    dev->sequence_copy(fo, 0, fob, static_cast<VkDeviceSize>(t) * n_embd * sizeof(float),
                       static_cast<VkDeviceSize>(n_embd) * sizeof(float));
    dev->sequence_end();
    stats.sequences += 1;
    if (timing_) stats.phases.experts += elapsed_since(t_experts);
}

// W1: the layer's tail over the batch: the MoE output's norm, the dense/MoE sum, the post-FFN norm, the residual and
// the layer's scale, one dispatch per step over every token's row.
void Gemma4Model::Impl::layer_tail_batch(Layer& L, uint32_t n) {
    const auto t_tail = timing_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    dev->sequence_begin();
    rms_rows(fob, L.post_ffw_norm_2, curb, n);
    add_rows(curb, mlpnb, curb, n);
    rms_rows(curb, L.post_ffw_norm, fob, n);
    add_rows(rb, fob, rb, n);
    scale_rows(rb, n, L.out_scale);
    dev->sequence_end();
    stats.sequences += 1;
    if (timing_) stats.phases.tail += elapsed_since(t_tail);
}

// W1 Milestone 2: one expert's compact rows through gate, up, GeGLU and down.  `gu` is the buffer holding the expert's
// gate/up rows (a cache slot's copy or a staging round's slice), with the gate at `gu_row0` and the up at
// `gu_row0 + e_ff`; `down` holds the expert's down rows from `down_row0`.  The rows are the expert's run in the
// compact buffers, [first_row, first_row + count), and each GEMM reads the expert's weight row once for all of them.
void Gemma4Model::Impl::expert_group(const Layer& L, const Buffer& gu, uint32_t gu_row0, const Buffer& down,
                                     uint32_t down_row0, uint32_t first_row, uint32_t count) {
    const uint32_t x_base = first_row * n_embd;
    const uint32_t y_base = first_row * e_ff;
    // The experts' compact rows keep the W1 group of 8: their row count per expert is small and Q5_0's shader is
    // not part of the dense token-group experiment.
    mv_rows(gu, L.gu.kind, L.gu.k, xc, gc, e_ff, x_base, n_embd, y_base, e_ff, count, gu_row0, 8);
    mv_rows(gu, L.gu.kind, L.gu.k, xc, uc, e_ff, x_base, n_embd, y_base, e_ff, count, gu_row0 + e_ff, 8);
    const PushGegluRows geglu{count * e_ff, y_base};
    dev->sequence_dispatch(kn_geglu_rows, {&gc, &uc, &hc}, &geglu, sizeof(geglu), (count * e_ff + 255) / 256);
    mv_rows(down, L.down.kind, L.down.k, hc, yc, n_embd, y_base, e_ff, first_row * n_embd, n_embd, count, down_row0,
            8);
}

// The host half of a staging round: one expert's gate/up and down slices into the persistent arena, from the host
// preload when --expert-ram is on and from the file otherwise.  The same accessors the per-token S5 path uses.
void Gemma4Model::Impl::gather_expert(const Layer& L, uint32_t expert, uint8_t* gu_dst, uint8_t* down_dst) const {
    const uint64_t gu_bytes = L.gu.expert_bytes();
    const uint64_t down_bytes = L.down.expert_bytes();
    if (const uint8_t* gate_up = L.gu.row_ptr(expert * L.gu.rows)) {
        std::memcpy(gu_dst, gate_up, gu_bytes);
    } else {
        const std::vector<uint8_t> rows = L.gu.rows_at(expert * L.gu.rows, L.gu.rows);
        std::memcpy(gu_dst, rows.data(), gu_bytes);
    }
    if (const uint8_t* down = L.down.row_ptr(expert * L.down.rows)) {
        std::memcpy(down_dst, down, down_bytes);
    } else {
        const std::vector<uint8_t> rows = L.down.rows_at(expert * L.down.rows, L.down.rows);
        std::memcpy(down_dst, rows.data(), down_bytes);
    }
}

// W1 Milestone 2: the grouped MoE of one layer's prompt batch, the reference's moe_rows()
// (engine/src/poly/engine.cpp:6416-6433,6613-6633) in this port's terms.
//
// The batch's rr = n * n_used picks become compact rows sorted by expert (moe_rows.hpp), and each distinct expert runs
// once: its gate and up projections are one grouped GEMM over its rows (the weight row read once for all of them),
// then GeGLU, then its down projection, whose output goes to yc in the same compact order.
//
// Cache policy: a prompt batch neither counts nor moves anything (engine/src/poly/engine.cpp:3071-3077).  A resident
// expert is read in place from its slot - no copy, no eviction - and a missing one is staged in a round of at most
// n_used experts through the host arena and the stage_* round buffers; it is never copied into a cache slot and never
// promoted.  Only slot_of() is called, never plan(), so the resident set and the LRU's order are untouched.
//
// The arena invariant is the S5 path's: it is refilled between sequences only, and each round's copies are recorded
// inside that round's own sequence.
void Gemma4Model::Impl::layer_experts_grouped(Layer& L, const int32_t* picked, uint32_t n) {
    const uint32_t il = static_cast<uint32_t>(&L - stack.data());
    const MoeRows rows = build_moe_rows(picked, n, n_used, n_expert);
    const uint64_t gu_bytes = L.gu.expert_bytes();
    const uint64_t down_bytes = L.down.expert_bytes();

    // Hits and misses stay counted per pick, as the per-token path counts them, so the runner's per-position figures
    // mean the same thing in both paths.  What was gathered is counted per expert below.
    uint32_t missing_picks = 0;
    for (uint32_t p = 0; p < rows.rr; ++p) {
        if (L.cache.slot_of(static_cast<uint32_t>(picked[p])) < 0) ++missing_picks;
    }
    stats.cache_hits += rows.rr - missing_picks;
    stats.cache_misses += missing_picks;

    std::vector<uint32_t> missing;
    missing.reserve(rows.experts.size());
    for (const uint32_t e : rows.experts) {
        if (L.cache.slot_of(e) < 0) missing.push_back(e);
    }

    // The CPU-miss tier's grouped half: the resident experts run in place as above; the missing experts' compact rows
    // are computed on the CPU from the host preload, and the two run concurrently.  A call with no misses keeps the
    // all-GPU grouped path byte for byte (the branch is skipped).
    if (cpu_experts_ && !missing.empty()) {
        layer_experts_grouped_cpu(L, rows, missing, n);
        return;
    }

    // The compact input: each row's token row, gathered in expert-sorted order.  The host tables are written first;
    // both are host-visible, so the submit that follows sees them.
    std::memcpy(tokb.mapped(), rows.tok.data(), sizeof(int32_t) * rows.rr);
    std::memcpy(placeb.mapped(), rows.place.data(), sizeof(int32_t) * rows.rr);
    const auto t_input = timing_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    dev->sequence_begin();
    const PushGatherRows gather{n_embd, n_embd, rows.rr, 0, 0};
    dev->sequence_dispatch(kn_gather_rows, {&xn2b, &tokb, &xc}, &gather, sizeof(gather), rows.rr);
    dev->sequence_end();
    stats.sequences += 1;
    if (timing_) stats.phases.experts += elapsed_since(t_input);

    // The resident experts, in place: their slices are the cache's slots, and nothing is copied or moved.
    bool any_resident = false;
    for (const uint32_t e : rows.experts) {
        if (L.cache.slot_of(e) >= 0) {
            any_resident = true;
            break;
        }
    }
    if (any_resident) {
        const auto t_resident = timing_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        dev->sequence_begin();
        for (const uint32_t e : rows.experts) {
            const int32_t slot = L.cache.slot_of(e);
            if (slot < 0) continue;
            expert_group(L, L.cache_gu, static_cast<uint32_t>(slot) * L.gu.rows, L.cache_down,
                         static_cast<uint32_t>(slot) * L.down.rows, static_cast<uint32_t>(rows.bounds[e]),
                         static_cast<uint32_t>(rows.counts[e]));
        }
        dev->sequence_end();
        stats.sequences += 1;
        if (timing_) stats.phases.experts += elapsed_since(t_resident);
    }

    // The missing experts, a round of at most n_used at a time: gathered into the arena once each, copied to the
    // round buffers, and computed from there.  They never touch a cache slot.
    for (size_t first = 0; first < missing.size(); first += n_used) {
        const uint32_t count = static_cast<uint32_t>(std::min<size_t>(n_used, missing.size() - first));
        auto* base = static_cast<uint8_t*>(staging.mapped());
        const auto t_gather = timing_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        for (uint32_t j = 0; j < count; ++j) {
            const uint32_t e = missing[first + j];
            gather_expert(L, e, base + staging_gu_off + static_cast<uint64_t>(j) * gu_bytes,
                          base + staging_down_off + static_cast<uint64_t>(j) * down_bytes);
        }
        if (timing_) stats.phases.gather += elapsed_since(t_gather);
        const auto t_round = timing_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        dev->sequence_begin();
        dev->sequence_copy(staging, staging_gu_off, stage_gu, 0, static_cast<VkDeviceSize>(count) * gu_bytes);
        dev->sequence_copy(staging, staging_down_off, stage_down, 0, static_cast<VkDeviceSize>(count) * down_bytes);
        for (uint32_t j = 0; j < count; ++j) {
            const uint32_t e = missing[first + j];
            expert_group(L, stage_gu, j * L.gu.rows, stage_down, j * L.down.rows,
                         static_cast<uint32_t>(rows.bounds[e]), static_cast<uint32_t>(rows.counts[e]));
        }
        dev->sequence_end();
        stats.sequences += 1;
        stats.copies += 2;
        stats.copy_bytes += static_cast<uint64_t>(count) * (gu_bytes + down_bytes);
        stats.gathered_bytes += static_cast<uint64_t>(count) * (gu_bytes + down_bytes);
        stats.arena_fills += 1;
        stats.gathered_experts_per_layer[il] += count;
        stats.moe_rounds_per_layer[il] += 1;
        if (timing_) stats.phases.experts += elapsed_since(t_round);
    }

    // Each down output to its token's own slot, then the weighted sum in each token's original top-k order, straight
    // into the batched tail's input row.
    const auto t_finish = timing_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    dev->sequence_begin();
    const PushScatterRows scatter{n_embd, rows.rr, 0, 0};
    dev->sequence_dispatch(kn_scatter_rows, {&yc, &placeb, &eyb}, &scatter, sizeof(scatter), rows.rr);
    const PushMoeSumRows sum{n_embd, n_used, n};
    dev->sequence_dispatch(kn_sum_rows, {&eyb, &wtsb, &fob}, &sum, sizeof(sum), (n_embd + 255) / 256, n);
    dev->sequence_end();
    stats.sequences += 1;
    if (timing_) stats.phases.experts += elapsed_since(t_finish);

    layer_tail_batch(L, n);
}

// The batched prompt's CPU misses, >= kBatchThreshold rows: the resident experts' compact rows run through the
// existing grouped GEMMs in the device slots, exactly as the all-GPU grouped path runs them; the missing experts'
// compact rows are computed on the host from the host preload.  The GPU sequence is submitted asynchronously and the
// CPU products run while it is in flight; after the wait, the misses' compact outputs are copied into yc, and the
// existing scatter + moe_sum put every token's experts back in top-k order.
//
// Traffic: the batch's xn2b rows are read back once a layer (n * n_embd floats) and the misses' compact outputs are
// uploaded (rr_missing * n_embd floats).  The 8x larger compact x buffer never crosses PCIe: the host builds it from
// the n rows with the same tok table the GPU gather uses.  No expert weight is gathered, copied or written to a cache
// slot; the resident set is the frozen one ExpertCache::preload established at load.
void Gemma4Model::Impl::layer_experts_grouped_cpu(Layer& L, const MoeRows& rows,
                                                  const std::vector<uint32_t>& missing, uint32_t n) {
    const CpuExpertType gu_type = cpu_expert_type(L.gu.kind, "ffn_gate_up_exps.weight");
    const CpuExpertType down_type = cpu_expert_type(L.down.kind, "ffn_down_exps.weight");
    const auto t_experts = timing_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    // The compact tables the GPU gather and the scatter read, and the CPU's compact x rows.  The host readback is the
    // n batch rows, not the rr compact rows (a host gather from them costs a memcpy and saves 7/8 of the readback).
    std::memcpy(tokb.mapped(), rows.tok.data(), sizeof(int32_t) * rows.rr);
    std::memcpy(placeb.mapped(), rows.place.data(), sizeof(int32_t) * rows.rr);
    const auto t_input = timing_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    xn2b.download(cpu_batch_in.data(), sizeof(float) * static_cast<size_t>(n) * n_embd);
    stats.cpu_batch_x_bytes += static_cast<uint64_t>(n) * n_embd * sizeof(float);
    for (uint32_t p = 0; p < rows.rr; ++p) {
        std::memcpy(cpu_batch_x.data() + static_cast<size_t>(p) * n_embd,
                    cpu_batch_in.data() + static_cast<size_t>(rows.tok[p]) * n_embd, sizeof(float) * n_embd);
    }
    if (timing_) stats.phases.gather += elapsed_since(t_input);

    // The resident experts: one submission, submitted without waiting.  The compact x gather is inside it because only
    // the resident grouped GEMMs read xc; the CPU uses its own host compact rows.
    bool any_resident = false;
    for (const uint32_t e : rows.experts) {
        if (L.cache.slot_of(e) >= 0) {
            any_resident = true;
            break;
        }
    }
    if (any_resident) {
        dev->sequence_begin();
        const PushGatherRows gather{n_embd, n_embd, rows.rr, 0, 0};
        dev->sequence_dispatch(kn_gather_rows, {&xn2b, &tokb, &xc}, &gather, sizeof(gather), rows.rr);
        for (const uint32_t e : rows.experts) {
            const int32_t slot = L.cache.slot_of(e);
            if (slot < 0) continue;
            expert_group(L, L.cache_gu, static_cast<uint32_t>(slot) * L.gu.rows, L.cache_down,
                         static_cast<uint32_t>(slot) * L.down.rows, static_cast<uint32_t>(rows.bounds[e]),
                         static_cast<uint32_t>(rows.counts[e]));
        }
        dev->sequence_end_async();
    }

    // The misses, one pool task per expert so its weights stay hot while its compact rows run.  Their compact outputs
    // are written into the staging arena's free space; the next submission copies them to yc.
    auto* const cpu_out = static_cast<float*>(staging.mapped());
    cpu_batch_tasks.clear();
    uint32_t cpu_rows = 0;
    for (const uint32_t e : missing) {
        const uint8_t* gate_up = L.gu.row_ptr(e * L.gu.rows);
        const uint8_t* down = L.down.row_ptr(e * L.down.rows);
        if (gate_up == nullptr || down == nullptr) {
            throw std::runtime_error("gemma4: CPU experts need the host preload, and layer " +
                                     std::to_string(&L - stack.data()) + " has no host copy of its experts");
        }
        const uint32_t first = static_cast<uint32_t>(rows.bounds[e]);
        CpuExpertBatch batch;
        batch.weights = {gate_up, down};
        batch.x = cpu_batch_x.data() + static_cast<size_t>(first) * n_embd;
        batch.out = cpu_out + static_cast<size_t>(first) * n_embd;
        batch.rows = static_cast<uint32_t>(rows.counts[e]);
        batch.x_stride = n_embd;
        batch.out_stride = n_embd;
        cpu_batch_tasks.push_back(batch);
        cpu_rows += batch.rows;
    }
    const auto t_cpu = timing_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    try {
        cpu_expert_batch(*cpu_pool_, gu_type, down_type, n_embd, e_ff, cpu_batch_tasks);
    } catch (...) {
        if (any_resident) dev->sequence_wait();
        throw;
    }
    stats.cpu_experts += cpu_rows;
    if (timing_) stats.phases.cpu += elapsed_since(t_cpu);
    if (any_resident) dev->sequence_wait();

    // The misses' outputs into yc, then the scatter and weighted sum in each token's original top-k order.
    dev->sequence_begin();
    uint64_t out_bytes = 0;
    for (const uint32_t e : missing) {
        const uint32_t first = static_cast<uint32_t>(rows.bounds[e]);
        const uint32_t count = static_cast<uint32_t>(rows.counts[e]);
        const VkDeviceSize bytes = static_cast<VkDeviceSize>(count) * n_embd * sizeof(float);
        dev->sequence_copy(staging, static_cast<VkDeviceSize>(first) * n_embd * sizeof(float), yc,
                           static_cast<VkDeviceSize>(first) * n_embd * sizeof(float), bytes);
        stats.copies += 1;
        out_bytes += bytes;
    }
    stats.copy_bytes += out_bytes;
    stats.cpu_batch_out_bytes += out_bytes;
    const PushScatterRows scatter{n_embd, rows.rr, 0, 0};
    dev->sequence_dispatch(kn_scatter_rows, {&yc, &placeb, &eyb}, &scatter, sizeof(scatter), rows.rr);
    const PushMoeSumRows sum{n_embd, n_used, n};
    dev->sequence_dispatch(kn_sum_rows, {&eyb, &wtsb, &fob}, &sum, sizeof(sum), (n_embd + 255) / 256, n);
    dev->sequence_end();
    stats.sequences += any_resident ? 2 : 1;
    if (timing_) stats.phases.experts += elapsed_since(t_experts);
    layer_tail_batch(L, n);
}

// A batched call below the grouped threshold, or a layer without a device cache: one token's CPU misses inside the
// batch buffers.  The resident picks read xn2b at token t's row; the misses read `x`, the host copy of that row the
// caller read back once for the layer's tokens.  The output goes to fob at t, the shape the batched tail reads.
void Gemma4Model::Impl::layer_experts_batch_cpu(Layer& L, uint32_t t, const std::vector<int32_t>& picked,
                                                const std::vector<float>& weights, const float* x) {
    if (weights.size() != n_used || picked.size() != n_used) {
        throw std::logic_error("gemma4: a batch token's router readback is not n_used values");
    }
    stage_experts_cpu(L, picked);
    std::memcpy(wts.mapped(), weights.data(), sizeof(float) * n_used);
    const auto t_experts = timing_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (cpu_misses.empty()) {
        dev->sequence_begin();
        layer_experts_cpu_hits(L, xn2b, t * n_embd);
        const PushMoeSum sum{n_embd, n_used};
        dev->sequence_dispatch(kn_sum, {&ey, &wts, &fo}, &sum, sizeof(sum), (n_embd + 255) / 256);
        dev->sequence_copy(fo, 0, fob, static_cast<VkDeviceSize>(t) * n_embd * sizeof(float),
                           static_cast<VkDeviceSize>(n_embd) * sizeof(float));
        dev->sequence_end();
        stats.sequences += 1;
    } else {
        dev->sequence_begin();
        layer_experts_cpu_hits(L, xn2b, t * n_embd);
        dev->sequence_end_async();
        const auto t_cpu = timing_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        try {
            cpu_expert_misses(*cpu_pool_, cpu_expert_type(L.gu.kind, "ffn_gate_up_exps.weight"),
                              cpu_expert_type(L.down.kind, "ffn_down_exps.weight"), n_embd, e_ff, x, cpu_misses,
                              cpu_out);
        } catch (...) {
            dev->sequence_wait();
            throw;
        }
        const size_t misses = cpu_misses.size();
        stats.cpu_experts += misses;
        stats.cpu_batch_out_bytes += static_cast<uint64_t>(misses) * n_embd * sizeof(float);
        if (timing_) stats.phases.cpu += elapsed_since(t_cpu);
        dev->sequence_wait();
        float* const dst = static_cast<float*>(cpu_out_buf.mapped());
        std::memcpy(dst, cpu_out.data(), cpu_out.size() * sizeof(float));
        dev->sequence_begin();
        for (size_t m = 0; m < misses; ++m) {
            dev->sequence_copy(cpu_out_buf, m * n_embd * sizeof(float), ey,
                               static_cast<VkDeviceSize>(cpu_positions[m]) * n_embd * sizeof(float),
                               n_embd * sizeof(float));
            stats.copies += 1;
            stats.copy_bytes += n_embd * sizeof(float);
        }
        const PushMoeSum sum{n_embd, n_used};
        dev->sequence_dispatch(kn_sum, {&ey, &wts, &fo}, &sum, sizeof(sum), (n_embd + 255) / 256);
        dev->sequence_copy(fo, 0, fob, static_cast<VkDeviceSize>(t) * n_embd * sizeof(float),
                           static_cast<VkDeviceSize>(n_embd) * sizeof(float));
        dev->sequence_end();
        stats.sequences += 2;
    }
    if (timing_) stats.phases.experts += elapsed_since(t_experts);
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

void Gemma4Model::begin_adaptive_prompt() {
    Impl& m = *impl_;
    if (!m.cpu_adaptive_) {
        throw std::logic_error("gemma4: begin_adaptive_prompt needs the adaptive CPU tier (Gemma4Params::cpu_adaptive)");
    }
    m.prompt_use_ = ExpertProfile(m.n_layers, m.n_expert);
    m.adaptive_collecting_ = true;
}

void Gemma4Model::preload_prompt_hot_set() {
    Impl& m = *impl_;
    if (!m.cpu_adaptive_) {
        throw std::logic_error("gemma4: preload_prompt_hot_set needs the adaptive CPU tier (Gemma4Params::cpu_adaptive)");
    }
    // A second call without a new prompt would rank the same counts; the runner calls it once after the prompt.
    m.adaptive_collecting_ = false;
    m.stats.cpu_adaptive_experts = 0;
    m.stats.cpu_adaptive_bytes = 0;
    const auto started = std::chrono::steady_clock::now();
    m.preload_resident_profile(&m.prompt_use_, &m.stats.cpu_adaptive_experts, &m.stats.cpu_adaptive_bytes, true);
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    m.stats.phases.adaptive += seconds;
    std::fprintf(stderr,
                 "gemma4: CPU adaptive: %llu expert slots (%.1f GiB copied) from the prompt's own picks preloaded in "
                 "%.1f s; the decode uses this set\n",
                 static_cast<unsigned long long>(m.stats.cpu_adaptive_experts),
                 static_cast<double>(m.stats.cpu_adaptive_bytes) / (1024.0 * 1024.0 * 1024.0), seconds);
}

void Gemma4Model::write_expert_use(const std::string& path) const {
    if (impl_->run_use_.layers() == 0) {
        throw std::runtime_error("gemma4: expert use was not counted in this run (set --dump-expert-use at load)");
    }
    impl_->run_use_.write(path);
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
    m.kv_fp16_ = params.kv_fp16;
    m.timing_ = params.phase_timing;
    m.spec_rows_ = params.spec_rows;
    if (m.spec_rows_ > 16) {
        throw std::runtime_error("gemma4: the verify window is " + std::to_string(m.spec_rows_) +
                                 "; at most 16 rows are supported");
    }
    m.prefetch_experts_ = params.prefetch_experts;
    if (m.prefetch_experts_ > 16) {
        throw std::runtime_error("gemma4: --prefetch-experts " + std::to_string(m.prefetch_experts_) +
                                 " is above 16, the most a layer's two arenas hold besides its picks");
    }
    m.cpu_experts_ = params.cpu_experts;
    if (m.cpu_experts_) {
        // The tier is a serial-decode shape: the batched prompt path stages misses on the card as before, and the
        // prefetch and speculation paths have their own all-GPU assumptions.  Refuse the combinations rather than run
        // a path whose numbers the tier did not change.
        if (m.prefetch_experts_ != 0) {
            throw std::runtime_error("gemma4: --cpu-experts does not use --prefetch-experts; the CPU misses need no "
                                     "expert prefetch");
        }
        const int requested = static_cast<int>(params.cpu_threads);
        if (requested < 0 || requested > 128) {
            throw std::runtime_error("gemma4: --cpu-threads " + std::to_string(requested) +
                                     " is outside 0..128 (0 uses the hardware's thread count)");
        }
        const int hardware = static_cast<int>(std::thread::hardware_concurrency());
        m.cpu_threads_ = requested != 0 ? requested : std::max(1, hardware);
        m.stats.cpu_threads = static_cast<uint32_t>(m.cpu_threads_);
        m.cpu_pool_ = std::make_unique<CpuExpertPool>(m.cpu_threads_);
        m.cpu_x.assign(m.n_embd, 0.0f);
        m.cpu_positions.assign(m.n_used, 0);
    }
    m.cpu_adaptive_ = params.cpu_adaptive;
    if (m.cpu_adaptive_ && !m.cpu_experts_) {
        throw std::runtime_error("gemma4: --cpu-adaptive is the CPU tier's prompt hot set; add --cpu-experts");
    }
    if (m.cpu_adaptive_) {
        m.prompt_use_ = ExpertProfile(m.n_layers, m.n_expert);
        m.adaptive_collecting_ = true;   // a one-shot run that skips begin_adaptive_prompt still counts from load
    }
    if (!params.expert_use_out.empty()) m.run_use_ = ExpertProfile(m.n_layers, m.n_expert);
    if (!params.expert_profile.empty()) {
        if (!m.cpu_experts_) {
            throw std::runtime_error("gemma4: --expert-profile chooses the CPU-miss tier's resident set; add "
                                     "--cpu-experts");
        }
        m.profile_ = ExpertProfile(m.n_layers, m.n_expert);
        try {
            m.profile_.read(params.expert_profile);
        } catch (const std::exception& error) {
            throw std::runtime_error(std::string("gemma4: --expert-profile: ") + error.what());
        }
    }
    if (m.n_layers == 0 || m.n_embd == 0 || m.n_ff == 0 || m.e_ff == 0 || m.n_expert == 0 || m.n_used == 0 ||
        m.window == 0) {
        throw std::runtime_error("gemma4: the file's shape metadata is incomplete");
    }
    if (m.n_used > 64) throw std::runtime_error("gemma4: " + std::to_string(m.n_used) + " experts per token");
    if (m.prefetch_experts_ != 0) {
        m.expert_use_.assign(m.n_layers, std::vector<uint32_t>(m.n_expert, 0));
        m.prefetch_pos_.assign(m.n_layers, std::vector<int32_t>(m.n_expert, -1));
        m.last_picks_.assign(m.n_layers, std::vector<int32_t>());
    }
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

    // W1: the prompt batch.  Off is the default and allocates nothing.  A capacity below the threshold would pay for
    // the enlarged ring without ever taking the batched path, so it is a mistake rather than a preference; above
    // kBatchRowsMax it is clamped, because the ring is window + capacity and every batched call's own rows must fit
    // in it.
    m.rows_ = params.prompt_batch;
    m.dense_tokens_ = params.dense_tokens;
    if (m.dense_tokens_ < 1 || m.dense_tokens_ > 32) {
        throw std::runtime_error("gemma4: --dense-tokens " + std::to_string(m.dense_tokens_) +
                                 " is outside 1..32 (the grouped GEMM's token accumulator group)");
    }
    if (m.rows_ != 0 && m.rows_ < kBatchThreshold) {
        throw std::runtime_error("gemma4: --prompt-batch " + std::to_string(m.rows_) + " is below the " +
                                 std::to_string(kBatchThreshold) +
                                 "-token threshold, where this build runs the serial path; pass 0 (off) or at least " +
                                 std::to_string(kBatchThreshold));
    }
    if (m.rows_ > kBatchRowsMax) {
        std::fprintf(stderr, "gemma4: --prompt-batch %u is capped at %u: a batched call's own K/V rows must fit in the\n"
                             "sliding-window ring (window + capacity), and 256 keeps it at window + 256\n",
                     m.rows_, kBatchRowsMax);
        m.rows_ = kBatchRowsMax;
    }
    // The reference's ring (engine/src/poly/gemma4.cpp:254-260): the window plus one call's rows, never more than the
    // context, whose positions bound every row the ring can hold.
    // W4b: the ring is window + the largest window that can be written at once, the prompt batch's rows or the
    // speculative verify window.  With neither, ring_ stays 0 and every layer's SWA cache is exactly `window`.
    const uint32_t ring_extra = std::max(m.rows_, m.spec_rows_);
    m.ring_ = params.ring_window ? std::min(m.ctx, m.window)
                                 : ((m.rows_ == 0 && m.spec_rows_ == 0)
                                        ? 0
                                        : std::min(m.ctx, m.window + ring_extra));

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
    if (m.cpu_experts_ && !m.preload_experts) {
        throw std::runtime_error("gemma4: --cpu-experts reads the misses from the host preload; leave --expert-ram on");
    }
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
    // W2: the serial KV shaders for the run's format.  An fp16 cache uses qk_rope_fp16/attn_gemma4_fp16, which differ
    // from the fp32 pair only in how a cache element is stored and fetched; --kv fp32 builds exactly the pipelines it
    // always did.
    if (m.kv_fp16_) {
        m.kn_rope = kernel(qk_rope_fp16_spv, sizeof(qk_rope_fp16_spv) / sizeof(uint32_t), 8, sizeof(PushRope));
        m.kn_attn_swa = kernel(attn_gemma4_fp16_spv, sizeof(attn_gemma4_fp16_spv) / sizeof(uint32_t), 4,
                               sizeof(PushAttn), {m.window});
        m.kn_attn_full = kernel(attn_gemma4_fp16_spv, sizeof(attn_gemma4_fp16_spv) / sizeof(uint32_t), 4,
                                sizeof(PushAttn), {m.ctx});
    } else {
        m.kn_rope = kernel(qk_rope_spv, sizeof(qk_rope_spv) / sizeof(uint32_t), 8, sizeof(PushRope));
        m.kn_attn_swa = kernel(attn_gemma4_spv, sizeof(attn_gemma4_spv) / sizeof(uint32_t), 4, sizeof(PushAttn),
                               {m.window});
        m.kn_attn_full =
            kernel(attn_gemma4_spv, sizeof(attn_gemma4_spv) / sizeof(uint32_t), 4, sizeof(PushAttn), {m.ctx});
    }
    m.kn_route = kernel(router_softmax_topk_spv, sizeof(router_softmax_topk_spv) / sizeof(uint32_t), 4,
                        sizeof(PushRoute), {m.n_expert});
    m.kn_geglu = kernel(geglu_mul_spv, sizeof(geglu_mul_spv) / sizeof(uint32_t), 3, sizeof(PushGeglu));
    m.kn_sum = kernel(moe_sum_spv, sizeof(moe_sum_spv) / sizeof(uint32_t), 3, sizeof(PushMoeSum));
    m.kn_softcap = kernel(softcap_spv, sizeof(softcap_spv) / sizeof(uint32_t), 2, sizeof(PushSoftcap));

    // W1's batch kernels, built only when --prompt-batch is on so a serial run creates no extra pipeline.  The
    // attention's specialization constant is the ring of a sliding-window layer (its row modulus; the span stays the
    // window) or the context of a full one.
    if (m.rows_ != 0) {
        m.kn_embed_rows = kernel(embed_q6k_rows_spv, sizeof(embed_q6k_rows_spv) / sizeof(uint32_t), 2,
                                 sizeof(PushEmbedRows),
                                 {static_cast<uint32_t>((static_cast<uint64_t>(m.n_embd) / 256 * 210 + 3 + 3) / 4)});
        if (m.kv_fp16_) {
            m.kn_rope_batch = kernel(qk_rope_batch_fp16_spv, sizeof(qk_rope_batch_fp16_spv) / sizeof(uint32_t), 8,
                                     sizeof(PushRopeBatch));
            m.kn_attn_batch_swa = kernel(attn_gemma4_batch_fp16_spv,
                                         sizeof(attn_gemma4_batch_fp16_spv) / sizeof(uint32_t), 4,
                                         sizeof(PushAttnBatch), {m.ring_});
            m.kn_attn_batch_full = kernel(attn_gemma4_batch_fp16_spv,
                                          sizeof(attn_gemma4_batch_fp16_spv) / sizeof(uint32_t), 4,
                                          sizeof(PushAttnBatch), {m.ctx});
            m.kn_attn_block_256 = kernel(attn_batch_fp16_spv, sizeof(attn_batch_fp16_spv) / sizeof(uint32_t), 4,
                                         sizeof(PushAttnBlocked), {256});
            m.kn_attn_block_512 = kernel(attn_batch_fp16_spv, sizeof(attn_batch_fp16_spv) / sizeof(uint32_t), 4,
                                         sizeof(PushAttnBlocked), {512});
        } else {
            m.kn_rope_batch = kernel(qk_rope_batch_spv, sizeof(qk_rope_batch_spv) / sizeof(uint32_t), 8,
                                     sizeof(PushRopeBatch));
            m.kn_attn_batch_swa = kernel(attn_gemma4_batch_spv, sizeof(attn_gemma4_batch_spv) / sizeof(uint32_t), 4,
                                         sizeof(PushAttnBatch), {m.ring_});
            m.kn_attn_batch_full = kernel(attn_gemma4_batch_spv, sizeof(attn_gemma4_batch_spv) / sizeof(uint32_t), 4,
                                          sizeof(PushAttnBatch), {m.ctx});
            m.kn_attn_block_256 = kernel(attn_batch_spv, sizeof(attn_batch_spv) / sizeof(uint32_t), 4,
                                         sizeof(PushAttnBlocked), {256});
            m.kn_attn_block_512 = kernel(attn_batch_spv, sizeof(attn_batch_spv) / sizeof(uint32_t), 4,
                                         sizeof(PushAttnBlocked), {512});
        }
        m.kn_route_batch = kernel(router_softmax_topk_rows_spv, sizeof(router_softmax_topk_rows_spv) / sizeof(uint32_t),
                                  4, sizeof(PushRouteRows), {m.n_expert});
        m.kn_gather_rows = kernel(gather_rows_spv, sizeof(gather_rows_spv) / sizeof(uint32_t), 3,
                                  sizeof(PushGatherRows));
        m.kn_scatter_rows = kernel(scatter_rows_spv, sizeof(scatter_rows_spv) / sizeof(uint32_t), 3,
                                   sizeof(PushScatterRows));
        m.kn_geglu_rows = kernel(geglu_mul_rows_spv, sizeof(geglu_mul_rows_spv) / sizeof(uint32_t), 3,
                                 sizeof(PushGegluRows));
        m.kn_sum_rows = kernel(moe_sum_rows_spv, sizeof(moe_sum_rows_spv) / sizeof(uint32_t), 3,
                               sizeof(PushMoeSumRows));
    }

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
        // W1: a batched call enlarges the sliding-window ring so its whole batch of K/V rows can be stored before
        // attention reads any of them (window + capacity); with --prompt-batch off this is exactly `window`, as before.
        L.cap = L.swa ? (m.ring_ != 0 ? m.ring_ : m.window) : m.ctx;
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
        // W2: fp32 is four bytes a value; fp16 is two, packed two halves to a uint word (cap * kvl / 2 words).  An fp16
        // pair must never straddle a word, which holds because dim and every row stride are even; a model with an odd
        // head width is refused rather than silently mis-stored.
        if (m.kv_fp16_ && (L.dim % 2 != 0)) {
            throw std::runtime_error("gemma4: --kv fp16 needs an even head width, layer " + std::to_string(il) +
                                     " has " + std::to_string(L.dim));
        }
        const uint64_t kv_bytes = (m.kv_fp16_ ? sizeof(uint16_t) : sizeof(float)) *
                                  static_cast<uint64_t>(L.cap) * L.kvl;
        L.keys = m.dev_buffer(kv_bytes, kv_usage, false);
        L.vals = m.dev_buffer(kv_bytes, kv_usage, false);
        m.stats.kv_bytes += 2 * kv_bytes;
        // The caches are not zeroed: qk_rope writes row `pos` (or pos % window) before any attention reads it, and
        // every row the attention reads at `pos` was written by an earlier position of the same sequence.
    }

    // The CPU-miss tier can only serve a file whose expert types and row sizes it decodes; name a mismatch here
    // rather than on the first token that misses.
    if (m.cpu_experts_) {
        for (const Layer& L : m.stack) {
            const CpuExpertType gu_type = cpu_expert_type(L.gu.kind, "ffn_gate_up_exps.weight");
            const CpuExpertType down_type = cpu_expert_type(L.down.kind, "ffn_down_exps.weight");
            if (cpu_expert_row_bytes(gu_type, m.n_embd) != L.gu.row_bytes ||
                cpu_expert_row_bytes(down_type, m.e_ff) != L.down.row_bytes) {
                throw std::runtime_error("gemma4: the CPU expert row sizes disagree with the file's expert tensors");
            }
        }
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

    // W1's token-major batch buffers, [token][row width], allocated only when --prompt-batch is on.  Ten n_embd rows,
    // the widest layer's Q and attention rows, its K/V rows, the dense MLP's rows and the router's [token][n_expert]:
    // 220,480 bytes a token, so about 6.7 MiB at 32 tokens and 53.8 MiB at 256 beside the 1.65 GB of weights, plus
    // W4c's two 4 MiB verify buffers (8 MiB at either capacity).
    if (m.rows_ != 0) {
        const auto make_rows = [&](size_t floats) {
            return m.dev_buffer(sizeof(float) * floats * m.rows_, any, false);
        };
        const auto make_rows_host = [&](size_t floats) {
            Buffer buffer = m.dev_buffer(sizeof(float) * floats * m.rows_, any, true);
            m.stats.staging_allocations += 1;
            return buffer;
        };
        m.rb = make_rows(m.n_embd);
        m.xnb = make_rows(m.n_embd);
        m.xn2b = make_rows(m.n_embd);
        m.rinb = make_rows(m.n_embd);
        m.curb = make_rows(m.n_embd);
        m.mlpb = make_rows(m.n_embd);
        m.mlpnb = make_rows(m.n_embd);
        m.fob = make_rows(m.n_embd);
        m.hiddenb = make_rows(m.n_embd);
        m.aob = make_rows(m.n_embd);
        m.qb = make_rows(hq_max);
        m.attb = make_rows(hq_max);
        m.krawb = make_rows(kvl_max);
        m.vrawb = make_rows(kvl_max);
        m.gb = make_rows(m.n_ff);
        m.ub = make_rows(m.n_ff);
        m.hb = make_rows(m.n_ff);
        m.router_logitsb = make_rows(m.n_expert);
        m.idsb = make_rows_host(m.n_used);
        m.wtsb = make_rows_host(m.n_used);
        // W4c: the all-rows head's logits, [kVerifyRowsMax][vocab] raw then softcapped (4.0 MB each; the 8 MiB is
        // paid by every --prompt-batch run, whether or not --spec-batched is on).
        m.verify_logits = make(static_cast<size_t>(kVerifyRowsMax) * m.vocab);
        m.verify_capped = make(static_cast<size_t>(kVerifyRowsMax) * m.vocab);

        // W1 Milestone 2: rr = n * n_used compact rows per layer (2048 at --prompt-batch 256), the compact buffers, the
        // host-built tables, and one staging round's n_used expert slices.  337,984 bytes a token for the compact
        // buffers (10.3 MiB at 32 rows, 82.5 at 256) plus 33.1 MiB of round staging at either size, so about 43 MiB
        // at 32 rows and 116 MiB at 256; the round buffers are the size the S5 fallback's own slots would take.
        const uint64_t rr_max = static_cast<uint64_t>(m.rows_) * m.n_used;
        const auto make_rr = [&](size_t width) {
            return m.dev_buffer(sizeof(float) * rr_max * width, any, false);
        };
        m.xc = make_rr(m.n_embd);
        m.yc = make_rr(m.n_embd);
        m.eyb = make_rr(m.n_embd);
        m.gc = make_rr(m.e_ff);
        m.uc = make_rr(m.e_ff);
        m.hc = make_rr(m.e_ff);
        m.tokb = m.dev_buffer(sizeof(int32_t) * rr_max, any, true);
        m.placeb = m.dev_buffer(sizeof(int32_t) * rr_max, any, true);
        m.stats.staging_allocations += 2;
        uint64_t gu_max = 0;
        uint64_t down_max = 0;
        for (const Layer& L : m.stack) {
            gu_max = std::max(gu_max, L.gu.expert_bytes());
            down_max = std::max(down_max, L.down.expert_bytes());
        }
        m.stage_gu = m.dev_buffer(gu_max * m.n_used + kPad, any, false);
        m.stage_down = m.dev_buffer(down_max * m.n_used + kPad, any, false);

        m.stats.gathered_experts_per_layer.assign(m.n_layers, 0);
        m.stats.moe_rounds_per_layer.assign(m.n_layers, 0);
    }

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
    m.stats.vram_reserved_bytes = params.reserved_vram_bytes;
    uint64_t vram_budget = 0;
    if (params.expert_vram_mib != 0) {
        vram_budget = static_cast<uint64_t>(static_cast<double>(params.expert_vram_mib) * kMib);
    } else if (device.device_local_bytes() > m.dev_alloc_bytes + kReserveBytes + params.reserved_vram_bytes) {
        vram_budget = device.device_local_bytes() - m.dev_alloc_bytes - kReserveBytes - params.reserved_vram_bytes;
    }
    m.stats.vram_budget_bytes = vram_budget;
    if (vram_budget == 0) {
        char reserved_note[64] = "";
        if (params.reserved_vram_bytes != 0) {
            std::snprintf(reserved_note, sizeof reserved_note, ", %.0f MiB reserved by the caller",
                          static_cast<double>(params.reserved_vram_bytes) / kMib);
        }
        std::fprintf(stderr,
                     "gemma4: the expert cache is off (budget 0: %.0f MiB device-local, %.0f MiB already used by the "
                     "model, %.0f MiB reserve%s); every pick uses S5's gather-and-copy path\n",
                     static_cast<double>(device.device_local_bytes()) / kMib,
                     static_cast<double>(m.dev_alloc_bytes) / kMib, static_cast<double>(kReserveBytes) / kMib,
                     reserved_note);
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
    // W3 step 2: the prefetch needs an empty layer above its picks for the predicted experts (positions n_used..),
    // and it is only useful when at least one layer has a cache.  With no cached layer the second arena and the
    // predictor would be pure memory, so the flag is turned off rather than honoured.
    if (m.prefetch_experts_ != 0 && m.stats.cache_layers == 0) {
        std::fprintf(stderr,
                     "gemma4: --prefetch-experts %u has no cached layer to prefetch from; the prefetch is off\n",
                     m.prefetch_experts_);
        m.prefetch_experts_ = 0;
    }
    const uint32_t arena_positions = m.n_used + m.prefetch_experts_;
    const auto align16 = [](uint64_t v) { return (v + 15) & ~static_cast<uint64_t>(15); };
    uint64_t gu_gather = 0;
    uint64_t down_gather = 0;
    for (const Layer& L : m.stack) {
        gu_gather = std::max(gu_gather, L.gu.expert_bytes() * arena_positions);
        down_gather = std::max(down_gather, L.down.expert_bytes() * arena_positions);
    }
    m.staging_gu_off = 0;
    m.staging_down_off = align16(gu_gather);
    const uint64_t arena_bytes = align16(m.staging_down_off + down_gather) + kPad;
    m.staging = m.dev_buffer(arena_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true);
    m.stats.arena_bytes = arena_bytes;
    m.stats.staging_allocations += 1;
    if (m.prefetch_experts_ != 0) {
        m.staging_alt = m.dev_buffer(arena_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true);
        m.stats.staging_allocations += 1;
    }

    // The per-pick scratch every layer and token reuses: the device slot of each pick, whether it must be filled, and
    // the arena position its slices are at.
    m.pick_slot.assign(m.n_used, 0);
    m.pick_miss.assign(m.n_used, 0);
    m.pick_arena.assign(m.n_used, 0);

    // The CPU-miss tier's hot set: fill each layer's slots once from the host preload and freeze the set.  This is
    // load time and one transfer per resident expert; a token's misses never send expert weights.
    if (m.cpu_experts_) m.preload_cpu_residents();

    // Every matvec pipeline now, not on the first token that needs it: a pipeline is built once per (type, k) and
    // there is no reason to create one inside a token's graph.
    m.matvec(m.emb.kind, m.emb.k);
    for (const Layer& L : m.stack) {
        for (const Mat* w : {&L.attn_q, &L.attn_k, &L.attn_v, &L.attn_output, &L.ffn_gate_inp, &L.ffn_gate,
                             &L.ffn_up, &L.ffn_down, &L.gu, &L.down}) {
            if (w->k != 0) m.matvec(w->kind, w->k);
        }
    }
    // W1: the grouped GEMM's pipelines for the dense projections and the tied head; W1 Milestone 2 adds the experts'
    // weight types, which the grouped prompt MoE runs through the same shaders.
    if (m.rows_ != 0) {
        m.gemm(m.emb.kind, m.emb.k);
        for (const Layer& L : m.stack) {
            for (const Mat* w : {&L.attn_q, &L.attn_k, &L.attn_v, &L.attn_output, &L.ffn_gate_inp, &L.ffn_gate,
                                 &L.ffn_up, &L.ffn_down, &L.gu, &L.down}) {
                if (w->k != 0) m.gemm(w->kind, w->k);
            }
        }
    }

    m.stats.load_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    m.stats.load_uploads = m.stats.uploads;   // the rest of the count is the run's own transfers
    return Gemma4Model(std::move(model));
}

// The serial graph: one token, thirty layers, then the tied output head and the soft cap.  §10's order, unchanged;
// this is the whole of the default path.
void Gemma4Model::Impl::graph_serial(int32_t token, uint32_t pos) {
    if (token < 0 || static_cast<uint32_t>(token) >= vocab) {
        throw std::runtime_error("gemma4: token " + std::to_string(token) + " is outside the vocabulary");
    }
    if (pos >= ctx) {
        throw std::runtime_error("gemma4: position " + std::to_string(pos) + " is at or past --ctx " +
                                 std::to_string(ctx) + "; a full layer's cache holds exactly --ctx rows");
    }
    const bool timing = timing_;
    const auto none = std::chrono::steady_clock::time_point{};
    for (uint32_t il = 0; il < n_layers; ++il) {
        Layer& L = stack[il];
        const auto t_layer = timing ? std::chrono::steady_clock::now() : none;
        dev->sequence_begin();
        if (il == 0) {
            const PushEmbed push{static_cast<uint32_t>(token), n_embd, std::sqrt(static_cast<float>(n_embd))};
            dev->sequence_dispatch(kn_embed, {&emb.device, &r}, &push, sizeof(push), 1);
        }
        layer_attention(L, pos);
        layer_ffn_head(L);
        dev->sequence_end();
        stats.sequences += 1;
        if (timing) {
            const double seconds = elapsed_since(t_layer);
            stats.phases.layer_seq += seconds;
            if (il == 0) stats.phases.layer0_seq += seconds;
        }

        std::vector<int32_t> picked(n_used);
        std::vector<float> weights(n_used);
        const auto t_router = timing ? std::chrono::steady_clock::now() : none;
        ids.download(picked.data(), sizeof(int32_t) * n_used);
        wts.download(weights.data(), sizeof(float) * n_used);
        if (timing) stats.phases.router += elapsed_since(t_router);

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
        if (run_use_.layers() != 0) {
            for (uint32_t e = 0; e < n_used; ++e) {
                const uint32_t id = static_cast<uint32_t>(picked[e]);
                if (id < n_expert) run_use_.add(il, id);
            }
        }
        if (adaptive_collecting_) {
            for (uint32_t e = 0; e < n_used; ++e) {
                const uint32_t id = static_cast<uint32_t>(picked[e]);
                if (id < n_expert) prompt_use_.add(il, id);
            }
        }

        // W3 step 2's predictor inputs (only when the flag is on, so the default path allocates and writes nothing):
        // every pick counts towards the layer's frequency profile, and the list is kept so the prefetch can report
        // whether a previous-picks predictor would have had anything to do.
        if (prefetch_experts_ != 0) {
            for (uint32_t e = 0; e < n_used; ++e) {
                const uint32_t id = static_cast<uint32_t>(picked[e]);
                if (id < n_expert) expert_use_[il][id] += 1;
            }
            last_picks_[il] = picked;
        }

        // The CPU-miss tier's one token.  The resident picks stay the all-GPU path's matvecs; each miss is a CPU
        // product from the host preload, submitted against the resident work through the asynchronous pair.  There is
        // no gather and no slot copy: stage_experts_cpu() only reads the cache's residency and the host pointers.
        if (cpu_experts_) {
            const auto t_gather = timing ? std::chrono::steady_clock::now() : none;
            stage_experts_cpu(L, picked);
            if (!cpu_misses.empty()) xn2.download(cpu_x.data(), sizeof(float) * n_embd);
            if (timing) stats.phases.gather += elapsed_since(t_gather);
            const auto t_experts = timing ? std::chrono::steady_clock::now() : none;
            if (cpu_misses.empty()) {
                // Every pick is resident: one submission with the all-GPU dispatches and no copy at all.
                dev->sequence_begin();
                layer_experts_cpu_hits(L, xn2, 0);
                layer_moe_sum(L);
                dev->sequence_end();
                stats.sequences += 1;
            } else {
                // The resident experts' submission first, then the CPU products while it runs, then the misses'
                // outputs into ey and one submission that sums all eight in top-k order and runs the tail.
                dev->sequence_begin();
                layer_experts_cpu_hits(L, xn2, 0);
                dev->sequence_end_async();
                const auto t_cpu = timing ? std::chrono::steady_clock::now() : none;
                try {
                    cpu_expert_misses(*cpu_pool_, cpu_expert_type(L.gu.kind, "ffn_gate_up_exps.weight"),
                                      cpu_expert_type(L.down.kind, "ffn_down_exps.weight"), n_embd, e_ff,
                                      cpu_x.data(), cpu_misses, cpu_out);
                } catch (...) {
                    dev->sequence_wait();
                    throw;
                }
                const size_t misses = cpu_misses.size();
                if (timing) stats.phases.cpu += elapsed_since(t_cpu);
                stats.cpu_experts += misses;
                dev->sequence_wait();
                float* const dst = static_cast<float*>(cpu_out_buf.mapped());
                std::memcpy(dst, cpu_out.data(), cpu_out.size() * sizeof(float));
                dev->sequence_begin();
                for (size_t m = 0; m < misses; ++m) {
                    const uint32_t at = cpu_positions[m];
                    dev->sequence_copy(cpu_out_buf, m * n_embd * sizeof(float), ey, at * n_embd * sizeof(float),
                                       n_embd * sizeof(float));
                    stats.copies += 1;
                    stats.copy_bytes += n_embd * sizeof(float);
                }
                layer_moe_sum(L);
                dev->sequence_end();
                stats.sequences += 2;
            }
            if (timing) stats.phases.experts += elapsed_since(t_experts);
            continue;
        }

        // Layer il reads arena il%2 when the prefetch is on; the other one was filled for il+1 while il-1 ran.
        const Buffer& arena = (prefetch_experts_ != 0 && (il % 2) != 0) ? staging_alt : staging;
        const auto t_gather = timing ? std::chrono::steady_clock::now() : none;
        stage_experts(L, picked, arena, prefetch_experts_ != 0);
        if (timing) stats.phases.gather += elapsed_since(t_gather);

        const auto t_experts = timing ? std::chrono::steady_clock::now() : none;
        dev->sequence_begin();
        copy_experts(L, arena);   // the arena -> the slots, ordered before the matvecs that read them
        layer_tail(L);
        if (prefetch_experts_ == 0) {
            dev->sequence_end();
            stats.sequences += 1;
            if (timing) stats.phases.experts += elapsed_since(t_experts);
            continue;
        }
        // Submit, then gather the next layer's predicted experts in the other arena while this one's copies and
        // matvecs run; sequence_wait ends the read of `arena` before the next layer's stage can refill it.
        dev->sequence_end_async();
        if (il + 1 < n_layers) {
            const auto t_prefetch = timing ? std::chrono::steady_clock::now() : none;
            Buffer& next_arena = (il % 2) == 0 ? staging_alt : staging;
            prefetch_experts_for(il + 1, stack[il + 1], next_arena);
            if (timing) stats.phases.prefetch += elapsed_since(t_prefetch);
        }
        dev->sequence_wait();
        stats.sequences += 1;
        if (timing) stats.phases.experts += elapsed_since(t_experts);
    }

    const auto t_head = timing ? std::chrono::steady_clock::now() : none;
    dev->sequence_begin();
    rms(r, output_norm, hidden);
    mv(emb, hidden, logits_full, vocab);
    const PushSoftcap cap{vocab, softcap};
    dev->sequence_dispatch(kn_softcap, {&logits_full, &capped}, &cap, sizeof(cap), (vocab + 255) / 256);
    dev->sequence_end();
    stats.sequences += 1;
    if (timing) stats.phases.head += elapsed_since(t_head);

    if (logits_out != nullptr) dump_logits(pos, token);
}

// W1: one call's dense graph.  Everything a token's row shares with the other rows of the call — the embedding, the
// norms, every dense projection, the router and the dense MLP — is one dispatch over the whole batch (the grouped
// GEMMs read each weight row from the card once), and everything that is inherently per token — qk_rope's cache
// write, the attention, the routed experts, the expert cache's picks — still runs once a token, exactly as the serial
// graph runs it.  The layer's tail (the MoE output's norm, the dense/MoE sum, the post-FFN norm, the residual and the
// layer's scale) is batched again, because after the MoE outputs are gathered per token it is per-row arithmetic.
void Gemma4Model::Impl::graph_batch(const int32_t* tokens, uint32_t pos0, uint32_t n, bool verify,
                                    const float* raw_embeddings, bool whole, std::vector<float>* hidden_out,
                                    std::vector<float>* layer0_out) {
    if ((tokens == nullptr && raw_embeddings == nullptr) || n == 0) throw std::runtime_error("gemma4: forward_batch was given no tokens");
    if (n > rows_) {
        throw std::runtime_error("gemma4: a call of " + std::to_string(n) + " tokens is above this model's batch " +
                                 std::to_string(rows_) + " (kBatchRowsMax is " + std::to_string(kBatchRowsMax) + ")");
    }
    if (pos0 >= ctx || static_cast<uint64_t>(pos0) + n > ctx) {
        throw std::runtime_error("gemma4: the batch's positions " + std::to_string(pos0) + ".." +
                                 std::to_string(static_cast<uint64_t>(pos0) + n - 1) + " reach past --ctx " +
                                 std::to_string(ctx) + "; a full layer's cache holds exactly --ctx rows");
    }
    if (raw_embeddings == nullptr) {
        for (uint32_t t = 0; t < n; ++t) {
            if (tokens[t] < 0 || static_cast<uint32_t>(tokens[t]) >= vocab) {
                throw std::runtime_error("gemma4: token " + std::to_string(tokens[t]) + " is outside the vocabulary");
            }
        }
    }

    const bool timing = timing_;
    const auto none = std::chrono::steady_clock::time_point{};
    if (raw_embeddings != nullptr) {
        rb.upload(raw_embeddings, static_cast<VkDeviceSize>(n) * n_embd * sizeof(float));
        if (layer0_out != nullptr) {
            layer0_out->resize(static_cast<size_t>(n) * n_embd);
            rb.download(layer0_out->data(), layer0_out->size() * sizeof(float));
        }
    }
    for (uint32_t il = 0; il < n_layers; ++il) {
        Layer& L = stack[il];
        const auto t_front = timing ? std::chrono::steady_clock::now() : none;
        dev->sequence_begin();
        if (il == 0 && raw_embeddings == nullptr) {
            for (uint32_t t = 0; t < n; ++t) {
                const PushEmbedRows push{static_cast<uint32_t>(tokens[t]), n_embd, t * n_embd,
                                         std::sqrt(static_cast<float>(n_embd))};
                dev->sequence_dispatch(kn_embed_rows, {&emb.device, &rb}, &push, sizeof(push), 1);
            }
        }
        layer_attention_batch_front(L, n);
        dev->sequence_end();
        stats.sequences += 1;
        if (timing) stats.phases.front += elapsed_since(t_front);
        // W1 Milestone 3: the threshold's rows and up run the blocked attention over the whole chunk; below it (decode,
        // and a final partial chunk) the per-token path stays.
        if (whole || n >= kBatchThreshold) {
            layer_attention_batch_blocked(L, pos0, n, whole);
        } else {
            layer_attention_batch_tokens(L, pos0, n);
        }
        const auto t_ffn = timing ? std::chrono::steady_clock::now() : none;
        dev->sequence_begin();
        layer_attention_batch_back(L, n);
        layer_ffn_head_batch(L, n);
        dev->sequence_end();
        stats.sequences += 1;
        if (timing) stats.phases.ffn += elapsed_since(t_ffn);

        // The batch's picks, one readback a layer.  The per-token MoE below reuses the serial staging and slot path, so
        // these are the same arrays a serial token would have read back.
        std::vector<int32_t> picked(n * n_used);
        std::vector<float> weights(n * n_used);
        const auto t_router = timing ? std::chrono::steady_clock::now() : none;
        idsb.download(picked.data(), sizeof(int32_t) * picked.size());
        wtsb.download(weights.data(), sizeof(float) * weights.size());
        if (timing) stats.phases.router += elapsed_since(t_router);

        for (const Gemma4RouteForce& force : forces) {
            if (force.layer != il) continue;
            for (uint32_t t = 0; t < n; ++t) {
                const uint32_t pos = pos0 + t;
                if (force.pos >= 0 && static_cast<uint32_t>(force.pos) != pos) continue;
                int32_t& id = picked[t * n_used + force.slot];
                std::fprintf(stderr, "route force: pos %u layer %u slot %u: %d -> %u\n", pos, il, force.slot, id,
                             force.expert);
                id = static_cast<int32_t>(force.expert);
            }
        }
        if (adaptive_collecting_) {
            for (uint32_t t = 0; t < n; ++t) {
                for (uint32_t e = 0; e < n_used; ++e) {
                    const uint32_t id = static_cast<uint32_t>(picked[t * n_used + e]);
                    if (id < n_expert) prompt_use_.add(il, id);
                }
            }
        }
        if (run_use_.layers() != 0) {
            for (uint32_t t = 0; t < n; ++t) {
                for (uint32_t e = 0; e < n_used; ++e) {
                    const uint32_t id = static_cast<uint32_t>(picked[t * n_used + e]);
                    if (id < n_expert) run_use_.add(il, id);
                }
            }
        }
        if (prefetch_experts_ != 0) {
            for (uint32_t t = 0; t < n; ++t) {
                for (uint32_t e = 0; e < n_used; ++e) {
                    const uint32_t id = static_cast<uint32_t>(picked[t * n_used + e]);
                    if (id < n_expert) expert_use_[il][id] += 1;
                }
            }
            last_picks_[il].assign(picked.end() - n_used, picked.end());
        }
        if (router_out != nullptr) {
            std::vector<float> scores(n_expert);
            for (uint32_t t = 0; t < n; ++t) {
                router_logitsb.download(scores.data(), sizeof(float) * n_expert,
                                        static_cast<VkDeviceSize>(t) * n_expert * sizeof(float));
                const std::vector<int32_t> p(picked.begin() + t * n_used, picked.begin() + (t + 1) * n_used);
                const std::vector<float> w(weights.begin() + t * n_used, weights.begin() + (t + 1) * n_used);
                dump_router(pos0 + t, il, p, w, scores);
            }
        }

        // W1 Milestone 2: the threshold's rows and up group their MoE by expert and leave the cache alone.  A smaller
        // call is the reference's below-threshold shape - one token at a time, where the cache may move - and a layer
        // without a device cache keeps the per-token S5 path either way.
        if (n >= kBatchThreshold && L.cache.slots() != 0) {
            layer_experts_grouped(L, picked.data(), n);
        } else {
            // A short call, or a layer without a device cache.  The CPU tier's per-token form reads xn2b's n rows back
            // once for the whole layer, then every token's misses take their row from that host copy.
            if (cpu_experts_) {
                const auto t_x = timing ? std::chrono::steady_clock::now() : none;
                xn2b.download(cpu_batch_in.data(), sizeof(float) * static_cast<size_t>(n) * n_embd);
                stats.cpu_batch_x_bytes += static_cast<uint64_t>(n) * n_embd * sizeof(float);
                if (timing) stats.phases.gather += elapsed_since(t_x);
            }
            for (uint32_t t = 0; t < n; ++t) {
                const std::vector<int32_t> p(picked.begin() + t * n_used, picked.begin() + (t + 1) * n_used);
                const std::vector<float> w(weights.begin() + t * n_used, weights.begin() + (t + 1) * n_used);
                if (cpu_experts_) {
                    layer_experts_batch_cpu(L, t, p, w, cpu_batch_in.data() + static_cast<size_t>(t) * n_embd);
                } else {
                    layer_experts_batch(L, t, p, w);
                }
            }
            layer_tail_batch(L, n);
        }
    }

    // The logits are the call's last token's, which is the only row the runner downloads.  The head's grouped GEMM
    // reads the tied table once, where a serial prefill of n positions reads it n times.
    const auto t_head = timing ? std::chrono::steady_clock::now() : none;
    dev->sequence_begin();
    rms_rows(rb, output_norm, hiddenb, n);
    if (verify) {
        // W4c: the head over all n rows, one GEMM over the tied table, then the softcap.  No copy into `hidden`: the
        // caller takes the accepted row from the returned hidden rows (and passes it to the next draft explicitly).
        mv_rows(emb, hiddenb, verify_logits, vocab, 0, n_embd, 0, vocab, n);
        const uint32_t count = n * vocab;
        const PushSoftcap cap{count, softcap};
        dev->sequence_dispatch(kn_softcap, {&verify_logits, &verify_capped}, &cap, sizeof(cap),
                               (count + 255) / 256);
    } else {
        // W4A2-1: draft_target().hidden is the serial `hidden` buffer, and a --prompt-batch run writes its rows into
        // hiddenb.  Copy this call's last token row into `hidden` so the accessor exposes the same normalized hidden
        // state in both graphs.  The logits keep reading hiddenb's last row directly; this copy changes no value.
        dev->sequence_copy(hiddenb, static_cast<VkDeviceSize>(n - 1) * n_embd * sizeof(float), hidden, 0,
                           static_cast<VkDeviceSize>(n_embd) * sizeof(float));
        stats.copies += 1;
        stats.copy_bytes += static_cast<uint64_t>(n_embd) * sizeof(float);
        mv_rows(emb, hiddenb, logits_full, vocab, (n - 1) * n_embd, n_embd, 0, vocab, 1);
        const PushSoftcap cap{vocab, softcap};
        dev->sequence_dispatch(kn_softcap, {&logits_full, &capped}, &cap, sizeof(cap), (vocab + 255) / 256);
    }
    dev->sequence_end();
    stats.sequences += 1;
    if (timing) stats.phases.head += elapsed_since(t_head);

    if (hidden_out != nullptr) {
        hidden_out->resize(static_cast<size_t>(n) * n_embd);
        hiddenb.download(hidden_out->data(), hidden_out->size() * sizeof(float));
    }
    if (logits_out != nullptr && !verify && tokens != nullptr) dump_logits(pos0 + n - 1, tokens[n - 1]);
}

void Gemma4Model::Impl::forward_embeddings(const float* rows, uint32_t pos0, uint32_t n, bool whole,
                                           std::vector<float>* hidden_out,
                                           std::vector<float>* layer0_out) {
    if (rows == nullptr || n == 0) throw std::runtime_error("gemma4: forward_embeddings was given no rows");
    if (!batching()) {
        throw std::runtime_error("gemma4: forward_embeddings needs --prompt-batch (the batch graph)");
    }
    if (n > rows_) {
        throw std::runtime_error("gemma4: a raw-embedding call of " + std::to_string(n) +
                                 " rows is above this model's batch " + std::to_string(rows_));
    }
    if (pos0 >= ctx || static_cast<uint64_t>(pos0) + n > ctx) {
        throw std::runtime_error("gemma4: the raw rows' positions reach past --ctx " + std::to_string(ctx));
    }
    graph_batch(nullptr, pos0, n, false, rows, whole, hidden_out, layer0_out);
}

// forward: the serial graph when --prompt-batch is off (the default, unchanged), and one token through the batch graph
// when it is on, because the enlarged ring's slot layout is the one every token of a run must use.
void Gemma4Model::Impl::forward(int32_t token, uint32_t pos) {
    if (!batching()) {
        graph_serial(token, pos);
        return;
    }
    graph_batch(&token, pos, 1);
}

// A prompt in chunks.  With the batched path off this is exactly the serial graph per token, which is what the runner
// did before W1; below the threshold it is the same even with the path on.
void Gemma4Model::Impl::forward_batch(const int32_t* tokens, uint32_t pos0, uint32_t n) {
    if (tokens == nullptr || n == 0) throw std::runtime_error("gemma4: forward_batch was given no tokens");
    if (pos0 >= ctx || static_cast<uint64_t>(pos0) + n > ctx) {
        throw std::runtime_error("gemma4: the batch's positions " + std::to_string(pos0) + ".." +
                                 std::to_string(static_cast<uint64_t>(pos0) + n - 1) + " reach past --ctx " +
                                 std::to_string(ctx) + "; a full layer's cache holds exactly --ctx rows");
    }
    if (!batching()) {
        for (uint32_t t = 0; t < n; ++t) graph_serial(tokens[t], pos0 + t);
        return;
    }
    if (n < kBatchThreshold) {
        for (uint32_t t = 0; t < n; ++t) graph_batch(tokens + t, pos0 + t, 1);
        return;
    }
    graph_batch(tokens, pos0, n);
}

// W4c: run the batch graph once with the full n and read back every row.  The graph's top already checked the
// positions, the tokens and n <= rows_; this adds the verify window's own bound and the batch prerequisite.
void Gemma4Model::Impl::verify_batch(const int32_t* tokens, uint32_t pos0, uint32_t n, std::vector<int32_t>& argmax,
                                     std::vector<float>& logits, std::vector<float>& hidden) {
    if (!batching()) {
        throw std::runtime_error("gemma4: verify_batch needs --prompt-batch (the batched graph's buffers)");
    }
    if (n == 0 || n > kVerifyRowsMax) {
        throw std::runtime_error("gemma4: verify_batch takes 1.." + std::to_string(kVerifyRowsMax) + " rows, not " +
                                 std::to_string(n));
    }
    graph_batch(tokens, pos0, n, true);
    logits.resize(static_cast<size_t>(n) * vocab);
    hidden.resize(static_cast<size_t>(n) * n_embd);
    argmax.resize(n);
    verify_capped.download(logits.data(), logits.size() * sizeof(float));
    hiddenb.download(hidden.data(), hidden.size() * sizeof(float));
    for (uint32_t t = 0; t < n; ++t) {
        const float* row = logits.data() + static_cast<size_t>(t) * vocab;
        int32_t best = 0;
        for (uint32_t i = 1; i < vocab; ++i) {
            if (row[i] > row[best]) best = static_cast<int32_t>(i);
        }
        argmax[t] = best;
    }
}

Gemma4DraftTarget Gemma4Model::Impl::draft_target() {
    if (kv_fp16_) {
        throw std::runtime_error(
            "gemma4: the MTP draft step reads the fp32 K/V cache; --kv fp16 is not supported with --draft-model yet");
    }
    if (n_layers < 2) {
        throw std::runtime_error("gemma4: the MTP draft needs a target with at least two layers");
    }
    const Layer& swa = stack[n_layers - 2];
    const Layer& full = stack[n_layers - 1];
    if (!swa.swa || full.swa) {
        throw std::runtime_error(
            "gemma4: the MTP draft needs the target to end on a sliding-window layer and a full layer");
    }
    if (emb.kind != kQ6_K) {
        throw std::runtime_error("gemma4: the MTP draft step needs the target's token table in Q6_K");
    }
    Gemma4DraftTarget target;
    target.token_embd = &emb.device;
    target.emb_rows = emb.rows;
    target.emb_k = emb.k;
    target.hidden = &hidden;
    target.n_embd = n_embd;
    target.window = window;
    target.ctx = ctx;
    target.layers[0] = {&swa.keys, &swa.vals, swa.n_kv, swa.dim, swa.cap, swa.swa};
    target.layers[1] = {&full.keys, &full.vals, full.n_kv, full.dim, full.cap, full.swa};
    return target;
}

Gemma4DraftTarget Gemma4Model::draft_target() const { return impl_->draft_target(); }

void Gemma4Model::dense_bench(uint32_t n) {
    Impl& m = *impl_;
    if (m.rows_ == 0) {
        throw std::logic_error("gemma4: dense_bench needs --prompt-batch (the grouped GEMM's buffers)");
    }
    if (n == 0 || n > m.rows_) {
        throw std::logic_error("gemma4: dense_bench takes 1.." + std::to_string(m.rows_) + " rows, not " +
                               std::to_string(n));
    }
    const Layer& L = m.stack.front();
    struct Item {
        const char* name;
        const Mat* w;
        const Buffer* x;
        Buffer* y;
        uint32_t x_stride;
        uint32_t y_stride;
    };
    const Item items[] = {
        {"Q", &L.attn_q, &m.xnb, &m.qb, m.n_embd, L.hq},
        {"K", &L.attn_k, &m.xnb, &m.krawb, m.n_embd, L.kvl},
        {"V", L.swa ? &L.attn_v : nullptr, &m.xnb, &m.vrawb, m.n_embd, L.kvl},
        {"O", &L.attn_output, &m.attb, &m.aob, L.hq, m.n_embd},
        {"FFN gate", &L.ffn_gate, &m.xnb, &m.gb, m.n_embd, m.n_ff},
        {"FFN up", &L.ffn_up, &m.xnb, &m.ub, m.n_embd, m.n_ff},
        {"FFN down", &L.ffn_down, &m.hb, &m.mlpb, m.n_ff, m.n_embd},
        {"router", &L.ffn_gate_inp, &m.rinb, &m.router_logitsb, m.n_embd, m.n_expert},
    };
    std::fprintf(stderr, "dense bench: n=%u, dense_tokens=%u (Q6_K capped at 8), layer 0\n", n, m.dense_tokens_);
    for (const Item& it : items) {
        if (it.w == nullptr || it.w->rows == 0) continue;
        const auto run = [&] {
            m.dev->sequence_begin();
            m.mv_rows(*it.w, *it.x, *it.y, it.w->rows, 0, it.x_stride, 0, it.y_stride, n);
            m.dev->sequence_end();
        };
        run();   // warm the pipeline and the row's caches
        double best = 1e30;
        for (int rep = 0; rep < 3; ++rep) {
            const auto t0 = std::chrono::steady_clock::now();
            run();
            const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            best = std::min(best, seconds);
        }
        const double weight_bytes = static_cast<double>(it.w->rows) * it.w->row_bytes;
        const double total_bytes =
            weight_bytes + static_cast<double>(n) * it.w->k * sizeof(float) + static_cast<double>(n) * it.w->rows * sizeof(float);
        std::fprintf(stderr,
                     "dense bench: %-8s %4u x %4u %-5s g=%-2u: %7.2f ms, weight %7.2f MB (%6.1f GB/s), total %7.2f "
                     "MB (%6.1f GB/s), %u WGs\n",
                     it.name, it.w->rows, it.w->k, kind_name(it.w->kind), m.gemm_tokens(it.w->kind), best * 1000.0,
                     weight_bytes / (1024.0 * 1024.0), weight_bytes / best / 1e9,
                     total_bytes / (1024.0 * 1024.0), total_bytes / best / 1e9, it.w->rows);
    }
}

void Gemma4Model::forward(int32_t token, uint32_t pos) { impl_->forward(token, pos); }

void Gemma4Model::forward_batch(const int32_t* tokens, uint32_t pos0, uint32_t n) {
    impl_->forward_batch(tokens, pos0, n);
}

void Gemma4Model::forward_embeddings(const float* rows, uint32_t pos0, uint32_t n, bool whole,
                                     std::vector<float>* hidden_out,
                                     std::vector<float>* layer0_out) {
    impl_->forward_embeddings(rows, pos0, n, whole, hidden_out, layer0_out);
}

void Gemma4Model::verify_batch(const int32_t* tokens, uint32_t pos0, uint32_t n, std::vector<int32_t>& argmax,
                               std::vector<float>& logits, std::vector<float>& hidden) {
    impl_->verify_batch(tokens, pos0, n, argmax, logits, hidden);
}

uint32_t Gemma4Model::batch_rows() const { return impl_->rows_; }

const Buffer& Gemma4Model::logits() const { return impl_->capped; }
Buffer& Gemma4Model::logits() { return impl_->capped; }
uint32_t Gemma4Model::vocab() const { return impl_->vocab; }
uint32_t Gemma4Model::n_embd() const { return impl_->n_embd; }
uint32_t Gemma4Model::context() const { return impl_->ctx; }
uint32_t Gemma4Model::layers() const { return impl_->n_layers; }
uint32_t Gemma4Model::experts() const { return impl_->n_expert; }
const Gemma4Model::Stats& Gemma4Model::stats() const { return impl_->stats; }

Gemma4CacheView Gemma4Model::cache_view(uint32_t layer) const {
    const Impl& m = *impl_;
    if (layer >= m.n_layers) {
        throw std::runtime_error("gemma4: cache_view of layer " + std::to_string(layer) + ", the model has " +
                                 std::to_string(m.n_layers));
    }
    const Layer& L = m.stack[layer];
    Gemma4CacheView view;
    view.slots = L.cache.slots();
    view.hits = L.cache.hits();
    view.misses = L.cache.misses();
    view.evictions = L.cache.evictions();
    if (view.slots != 0) {
        view.occupants.resize(view.slots);
        for (uint32_t slot = 0; slot < view.slots; ++slot) view.occupants[slot] = L.cache.occupant(slot);
        view.slot_of.resize(m.n_expert);
        for (uint32_t e = 0; e < m.n_expert; ++e) view.slot_of[e] = L.cache.slot_of(e);
    }
    return view;
}

}  // namespace strata::vk
