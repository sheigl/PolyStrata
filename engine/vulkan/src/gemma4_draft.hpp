// gemma4_draft.hpp - W4a's loader for the gemma4-assistant draft file (the MTP head of Gemma 4).
//
// The draft file is a 252 MB GGUF with `general.architecture = gemma4-assistant`: four blocks of a 1024-wide model
// whose queries attend the target's committed K/V, no K/V, K-norm or MoE tensors of its own, and Q4_0 projections.
// This loader validates that contract (the architecture, the metadata, all 49 tensors, their types and shapes, and
// the tensors that must be absent), and uploads the tensors to the card.  It does not run the draft: the one-step
// math, the target's layers 28/29 and the Q-only RoPE are the next milestone (W4a-2).
//
// The tensors are exposed as `DraftMatrix` (a Q4_0 row-major matrix) and `DraftVector` (an F32 vector), so the step
// can create its own matvec/rms/geglu pipelines over them.  `draft_vocab` restricts the assistant's output table to
// the first N ids, as the reference's --draft-vocab does; the target always verifies over its whole vocabulary.
#pragma once

#include "gguf.hpp"
#include "runtime.hpp"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace strata::vk {

struct Gemma4DraftTarget;   // gemma4_model.hpp: the target's token table, hidden state and last two layers

// The file's metadata contract, read before any tensor is touched.
struct DraftSpec {
    uint32_t blocks = 0;       // 4
    uint32_t A = 0;            // embedding_length: the draft's width, 1024
    uint32_t E = 0;            // embedding_length_out: the target's width, 2816
    uint32_t n_ff = 0;         // feed_forward_length, 8192
    uint32_t n_head = 0;       // 16
    std::vector<uint32_t> n_kv;    // per block: [8, 8, 8, 2]
    std::vector<bool> swa;         // per block: [swa, swa, swa, full]
    std::vector<uint32_t> dim;     // per block: head width, [256, 256, 256, 512]
    std::vector<uint32_t> n_rot;   // per block: rotated dimensions, [256, 256, 256, 512]
    std::vector<float> base;       // per block: RoPE base, [1e4, 1e4, 1e4, 1e6]
    float eps = 0.0f;              // attention.layer_norm_rms_epsilon, 1e-6
    uint32_t window = 0;           // attention.sliding_window, 1024
    uint32_t vocab = 0;            // the assistant's tied output table rows, 262144
};

// One Q4_0 matrix: `rows` output rows of `k` values, 18 bytes a 32 values.  The device buffer is the tensor's bytes
// plus the model's 16-byte pad; nothing reads past the row bytes.
struct DraftMatrix {
    uint32_t rows = 0;
    uint32_t k = 0;
    uint64_t row_bytes = 0;
    Buffer device;
};

// One F32 vector of `n` values (a norm, the rope factors).
struct DraftVector {
    uint32_t n = 0;
    Buffer device;
};

// One of the four draft blocks.  The tensors are this block's own; `of` is the target layer it reads (the target's
// last SWA layer for the first three blocks, its last full layer for block 3) and is set by the step, which knows the
// target's layer count; the loader only records `swa`.
struct DraftBlock {
    DraftVector attn_norm;
    DraftMatrix attn_q;
    DraftVector attn_q_norm;   // one value a rotated head dimension
    DraftMatrix attn_output;
    DraftVector post_attention_norm;
    DraftVector ffn_norm;
    DraftMatrix ffn_gate;
    DraftMatrix ffn_up;
    DraftMatrix ffn_down;
    DraftVector post_ffw_norm;
    float out_scale = 1.0f;    // layer_output_scale, a host scalar
    uint32_t n_kv = 0;
    uint32_t dim = 0;
    uint32_t n_rot = 0;
    bool swa = false;
    float theta_scale = 0.0f;  // pow(base, -2 / n_rot), the reference's order
};

// One draft step's result: the assistant's logits over the proposal rows (no softcap on this path) and the hidden
// state that feeds the next chained guess.
struct DraftStepResult {
    std::vector<float> logits;   // draft_rows() values
    std::vector<float> h_next;   // E values (the target's width)
    int32_t argmax = -1;         // over the draft_rows() logits
};

struct DraftStats {
    double load_seconds = 0.0;
    uint64_t uploads = 0;   // one per uploaded tensor (45; the four layer_output_scale values are host scalars)
    uint64_t bytes = 0;
};

class Gemma4Draft {
public:
    // Host-only: the metadata contract.  Throws std::runtime_error with the file's value and the expected one.
    static DraftSpec read_spec(const gguf::File& file);
    // Host-only: the tensor table against the contract (types, dims, bytes, the absent tensors, the count).  Exposed
    // so a refusal test can mutate the real file's tensor list instead of writing a synthetic 252 MB GGUF.
    static void validate_tensors(const std::vector<gguf::Tensor>& tensors, const DraftSpec& spec);

    // Validates and uploads.  `draft_vocab` 0 keeps the whole assistant table; N > 0 keeps its first N rows.
    static Gemma4Draft load(const gguf::File& file, Device& device, uint32_t draft_vocab = 0);

    // W4a-2b: one draft step over the target's committed state.  `token` is the known token at position `pos` (the
    // target's next position, so its cache holds rows 0..pos-1 and `target.hidden` is the last accepted row's
    // normalized hidden); the attention is invoked at pos-1, the SWA span is target.window-1 and the full span is
    // pos-1, and every guess's Q is rotated at `pos` (the draft has no KV of its own).  The returned logits are the
    // assistant table's first draft_rows() rows against the final normalized x, with no softcap; `h_next` is the
    // post-projection.  Not thread-safe: the scratch is reused.
    // `h` is the 2816-float hidden state the first guess concatenates with the embedding; nullptr uses the target's
    // normalized hidden (the first guess of a window), and a chained guess passes the previous step's h_next.
    DraftStepResult step(const Gemma4DraftTarget& target, int32_t token, uint32_t pos, const float* h = nullptr);

    // The step's reusable pipelines and scratch (created on the first step).
    struct StepState {
        std::map<uint32_t, Kernel> matvec;   // one matvec_q4_0 pipeline a k
        Kernel embed;
        Kernel rms;
        Kernel qrope;
        Kernel attn;
        Kernel geglu;
        Kernel add;
        Kernel scale;
        Buffer z;      // 2E: the target embedding then h
        Buffer x;      // A: the draft residual stream
        Buffer a;      // A: a layer's attention input
        Buffer u;      // A: the FFN input
        Buffer ao;     // A: the attention output projection
        Buffer cur;    // A: a norm's output
        Buffer f;      // A: the FFN output projection
        Buffer zn;     // A: the final normalized x
        Buffer q;      // n_head * max dim
        Buffer att;    // n_head * max dim
        Buffer gate;   // n_ff
        Buffer up;     // n_ff
        Buffer hact;   // n_ff
        Buffer logits; // draft_rows()
        Buffer hnext;  // E
        Buffer h_in;   // E, host-visible: a chained guess's h
    };

    const DraftSpec& spec() const { return spec_; }
    const std::vector<DraftBlock>& blocks() const { return blocks_; }
    const DraftMatrix& token_embd() const { return token_embd_; }
    const DraftMatrix& pre_projection() const { return pre_projection_; }
    const DraftMatrix& post_projection() const { return post_projection_; }
    const DraftVector& output_norm() const { return output_norm_; }
    const DraftVector& rope_freqs() const { return rope_freqs_; }
    uint32_t draft_rows() const { return draft_rows_; }
    const DraftStats& stats() const { return stats_; }

private:
    DraftSpec spec_;
    std::vector<DraftBlock> blocks_;
    DraftMatrix token_embd_;
    DraftMatrix pre_projection_;
    DraftMatrix post_projection_;
    DraftVector output_norm_;
    DraftVector rope_freqs_;
    uint32_t draft_rows_ = 0;
    DraftStats stats_;
    Device* device_ = nullptr;
    std::unique_ptr<StepState> step_;
};

}  // namespace strata::vk
