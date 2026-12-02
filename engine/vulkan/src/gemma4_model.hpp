// gemma4_model.hpp - Gemma 4 (26B-A4B) on the Vulkan port: the weights, the buffers and the one-token forward pass.
//
// The model is loaded once from the GGUF and stays on the card, except the routed experts: their 15.1 GB cannot fit
// in an 8 GB card, so the router's eight picks are served from a small per-layer device arena.  S5 gave that path one
// persistent staging arena and copies recorded inside the layer's expert sequence; S6 reads each layer's expert tensor
// into host memory once (the slices are pointer offsets, not file reads) and keeps as many experts per layer on the card
// as the budget allows, so a pick that is already resident costs no gather and no copy at all.
//
// The forward pass is the reference's graph, engine/src/poly/gemma4.cpp (layer_head / attn / mlp / moe_shared /
// layer_tail) and llama.cpp's src/models/gemma4.cpp, in the order .opencode/plan/vk4-gemma4-vulkan.md §3 and §10
// give it: embed once, thirty layers, then the tied output head and the soft cap.  Everything is fp32 here where the
// two references quantize activations to Q8_1 and store KV in fp16; that is a deliberate difference (ours is the
// more accurate side), and it is why the golden harness can meet a near-tie argmax flip.
//
// The context rule: `forward(token, pos)` refuses `pos >= ctx`, and the caller must have run every earlier position
// of this sequence.  A full layer's cache holds `ctx` rows and its attention reads rows [0..pos], so keeping
// prompt + generated within `ctx` is what keeps the full layers' rows inside their buffer.
#pragma once

#include "gguf.hpp"
#include "runtime.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::vk {

// W1's two shapes.  A prompt call below 32 rows runs the serial graph one token at a time (the reference's
// kStageRows, engine/src/poly/runtime.hpp:28-30); from 32 rows it runs the batched dense path.  At most 256 rows go
// in one call: its sliding-window ring is window + rows (the reference's ring, gemma4.cpp:254-260), so a row one
// token writes cannot land on a slot another token of the same call still reads.  This milestone writes each token's
// row just before its own attention, and the larger ring keeps the cache layout independent of that ordering.  256
// keeps the ring at window + 256 for this model.
inline constexpr uint32_t kBatchThreshold = 32;
inline constexpr uint32_t kBatchRowsMax = 256;

// W4c: the largest window verify_batch accepts (the reference's kBlockWindow, three drafts plus the known token).
inline constexpr uint32_t kVerifyRowsMax = 4;

// One debug-only override of the router's pick: the expert in `slot` of layer `layer` becomes `expert`.  It exists to
// measure how far one alternative expert selection moves the logits (plan §9, VK4-S4-4), and is empty by default, so
// the default path never reads it.
struct Gemma4RouteForce {
    uint32_t layer = 0;
    uint32_t slot = 0;     // 0 .. expert_used_count - 1
    uint32_t expert = 0;
    int32_t pos = -1;      // -1 = every position; otherwise only that position, which is what isolates one step
};

struct Gemma4Params {
    uint32_t ctx = 2048;               // positions the KV caches hold, prompt and generated together
    int device = -1;                   // the device the caller created (Device::create(device)); for S6's budget
    uint64_t expert_vram_mib = 0;      // S6: the device cache's budget in MiB; 0 = work it out from the card
    bool expert_ram = true;            // S6: preload the experts into host memory (the S5 path when off)
    double expert_ram_gb = 32.0;       // S6: nothing is preloaded that would take the host copy past this

    // W3 step 1: time each phase of a call (the submissions and the host gathers) with the host clock, into Stats::phases.
    // Off is the default; the runner turns it on with --stats.  The timing only reads the clock - it changes no buffer,
    // no dispatch and no ordering - and with it off no clock is read at all.
    bool phase_timing = false;

    // W2: the KV cache's element format.  false is fp32, the default and the last approved state byte for byte; true
    // stores keys and values as packed fp16 pairs (packHalf2x16/unpackHalf2x16, no fp16 arithmetic) and halves the
    // cache.  The format is chosen at load: every pipeline that touches a cache is built for it, so a run is all
    // fp32 or all fp16 and the two can never mix.  Both references store fp16 KV, so this can agree with llama.cpp
    // better, not worse.
    bool kv_fp16 = false;

    // W4b: the largest verify window the speculative loop can feed (T = the known token + T-1 drafts).  0, the
    // default, keeps the sliding-window cache at exactly `window` and the default path byte-identical.  With T > 0 the
    // SWA cache is `min(ctx, window + max(prompt_batch, T))` rows, so a T-row window that wraps the ring cannot
    // overwrite live history; the full layers keep `ctx` rows.
    uint32_t spec_rows = 0;

    // W4b-2: the ring negative control.  false, the default, is the one behaviour above.  true forces the
    // sliding-window cache to exactly `window` rows even under --prompt-batch or a verify window, so a write-all
    // batch can overwrite a live row at the wrap and the ring-wrap test can show the failure; the runner exposes it
    // as --spec-no-ring, and it must not be used outside that test.
    bool ring_window = false;

    // W4b: device bytes a caller has already put on the card (the MTP draft's tensors) that the automatic expert
    // budget must leave alone.  0, the default, keeps the budget exactly as it was.  It is subtracted only when
    // --expert-vram-mib is 0; an explicit cache budget is used as given.
    uint64_t reserved_vram_bytes = 0;

    // W3 step 2: how many experts a layer prefetches for the next layer into the second staging arena while the
    // current layer's expert sequence runs (0 = off, the default).  The prediction ranks the layer's non-resident
    // experts by how often the router has picked them so far (the reference's plan_ahead, engine/src/poly/engine.cpp:
    // 2977-2987); a wrong pick is discarded and the layer gathers the right expert as it does today, so the choice can
    // cost host time but never changes a value.  At most 16: the arenas hold n_used + this many experts a layer.  The
    // measured range is 1..3, and none of them pays on the RX 580 (VULKAN.md, "The prefetch overlap, measured"), so
    // the default stays 0.
    uint32_t prefetch_experts = 0;

    // W1: the prompt batch capacity, and 0 for off.  Off is the default and keeps every buffer and every kernel of
    // the serial graph exactly as they were.  A value of 32 or more allocates the batch buffers, enlarges the
    // sliding-window ring to window + capacity (the reference's ring_, gemma4.cpp:254-260) and builds the grouped-GEMM
    // and offset-aware rope/attention pipelines; 1..31 are refused (that would pay for the ring without ever
    // batching).  The capacity is capped at kBatchRowsMax, and forward_batch refuses a call larger than it.
    uint32_t prompt_batch = 0;

    // Workstream D: the grouped GEMM's token group size (the shaders' TOKENS specialization constant).  The
    // W1 kernel was 8; 16/32 decode each staged weight row once for more tokens and halve/quarter the per-group scale
    // decodes, at the cost of more accumulator registers.  Batch path only; the serial path never uses the grouped
    // GEMM, so its output is unchanged.  The chosen default is 32 for Q4_K/Q8_0/F32; Q6_K is capped at 8 inside the
    // model because its shader spills at 16/32 (measured).  --dense-tokens overrides.
    uint32_t dense_tokens = 32;

    // The CPU-miss expert tier (opt-in; off by default, and the default path stays byte for byte the all-GPU one).
    // The resident experts stay in the layer's device cache; a pick that is not resident is computed on the CPU from
    // the --expert-ram host preload, read-only, instead of being gathered and copied.  The device caches are filled
    // once at load (with `expert_profile`'s most used experts, or the first `slots` experts when there is no profile)
    // and frozen: the tier never fills, evicts or copies an expert during a run.  It runs serial decode, the batched
    // prompt graph, and --spec (the target's verify rows use the same tier; the draft's step is unchanged).  It needs
    // the host preload; --prefetch-experts is refused rather than run through an all-GPU assumption.
    bool cpu_experts = false;
    uint32_t cpu_threads = 0;   // the CPU product pool's threads; 0 uses the hardware's count
    std::string expert_profile;   // a profile (--dump-expert-use's format) for the resident set; empty: experts 0..slots-1
    std::string expert_use_out;   // write this run's per-(layer, expert) pick counts here; empty: do not count

    // Workstream A (opt-in; needs `cpu_experts`): after the prompt's prefill, rank the prompt's own per-layer router
    // picks and replace the resident set before the first decode token, so the decode sees the prompt's hot set
    // without a second prefill.  The post-prompt preload is a device copy of the changed slots, measured; the prompt's
    // own output and time are unchanged.  If `expert_profile` is also set it fills the cache at load, so the prompt
    // runs with the same set as the static path; the adaptive set replaces it before decode (the adaptive set wins).
    bool cpu_adaptive = false;

    // Diagnostics, all off when empty (plan §9, VK4-S4-4).  `router_dump` writes one line per layer and position with
    // the router's 128 scaled scores, the eight ids the graph then used (after any force) and their weights;
    // `logits_dump` writes one record per forward with the position, the token and the softcapped logits as f32;
    // `force_experts` replaces a router pick before the expert slices are read.  None of them is read by the forward
    // pass otherwise.
    std::string router_dump;
    std::string logits_dump;
    std::vector<Gemma4RouteForce> force_experts;
};

// W4a-2: the target state one draft step reads, exposed by Gemma4Model::draft_target() after a forward.  The four
// draft blocks use the last sliding-window layer (layers[0]) and the last full layer (layers[1]); the token table is
// the target's Q6_K table (the draft's embedding is the target's, not the assistant's), `hidden` is the head's
// rms(r, output_norm) for the last token, and each layer's keys/vals are the committed fp32 cache rows.  The pointers
// are into the live model; it must outlive the view, and a forward after the call may overwrite the hidden state.  A
// model loaded with --kv fp16 refuses this view: the draft step reads the fp32 cache.
struct Gemma4DraftTarget {
    const Buffer* token_embd = nullptr;   // Q6_K [emb_k values, emb_rows rows]
    uint32_t emb_rows = 0;                // the target's vocabulary, 262144
    uint32_t emb_k = 0;                   // 2816
    const Buffer* hidden = nullptr;       // the head's normalized hidden state, n_embd floats
    uint32_t n_embd = 0;                  // 2816
    uint32_t window = 0;                  // the target's sliding window, 1024
    uint32_t ctx = 0;                     // the target's full-layer capacity
    struct Layer {
        const Buffer* keys = nullptr;
        const Buffer* vals = nullptr;
        uint32_t n_kv = 0;
        uint32_t dim = 0;
        uint32_t cap = 0;
        bool swa = false;
    };
    Layer layers[2];   // the target's last SWA layer (28) then its last full layer (29)
};

// The optional per-expert down-projection scale (`blk.N.ffn_down_exps.scale`): `n` ones when the file has no such
// tensor, as engine/src/poly/gemma4.cpp:236-244 and the plan's §3 default it, and the file's F32 values when it does.
// A present tensor of another type or with fewer than `n` values throws std::runtime_error with the reason.
std::vector<float> load_optional_scale(const gguf::File& file, const std::string& name, size_t n);

// W1 Milestone 2: a read-only copy of one layer's device expert cache, for the tests and a diagnostic dump.  A prompt
// batch's grouped MoE must leave every field of it unchanged: it reads the resident set with ExpertCache::slot_of()
// and never calls plan(), so it evicts nothing, promotes nothing and moves nothing ("a prompt batch neither counts
// nor moves anything").  A layer without a device cache reports slots == 0 and empty vectors.
struct Gemma4CacheView {
    uint32_t slots = 0;
    std::vector<int32_t> occupants;   // slots: the expert each slot holds, -1 when free
    std::vector<int32_t> slot_of;     // n_expert: the slot holding each expert, -1 when not resident
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t evictions = 0;
};

class Gemma4Model {
public:
    // What loading and running cost, and how much has been sent to the card since (S5 counts the transfer path so a
    // before/after comparison is measured rather than asserted; S6 extends the list again).
    struct Stats {
        double load_seconds = 0.0;
        uint64_t uploads = 0;        // Buffer::upload calls: each allocates a staging buffer and submits its own copy
        uint64_t upload_bytes = 0;
        uint64_t load_uploads = 0;   // the ones that belong to loading; the run's share is uploads - load_uploads
        uint64_t sequences = 0;      // Device::sequence_end calls: one queue submission each
        uint64_t copies = 0;         // Device::sequence_copy calls, recorded inside those submissions
        uint64_t copy_bytes = 0;
        uint64_t staging_allocations = 0;   // host-visible buffers the model created for transfers: one per upload,
                                            // the arena and the two router readbacks (not counted: the transient
                                            // staging Buffer::download still allocates for the logits readback)
        uint64_t arena_bytes = 0;           // the expert staging arena's size
        uint64_t arena_fills = 0;           // times it was refilled from the host (memcpy, no submission)

        // S6: the host preload of the expert tensors, and the per-layer device arenas with their LRU.
        uint64_t expert_ram_bytes = 0;      // expert bytes read into host memory at load (0 with --expert-ram off)
        double expert_ram_seconds = 0.0;    // the part of load_seconds that preloading took
        uint64_t vram_device_bytes = 0;     // the card's device-local size
        uint64_t vram_model_bytes = 0;      // what the model had allocated when the cache's budget was computed
        uint64_t vram_budget_bytes = 0;     // the cache's budget: the two above less the reserve and the reservation,
                                            // or --expert-vram-mib
        uint64_t vram_reserved_bytes = 0;   // W4b: Gemma4Params::reserved_vram_bytes (the draft), 0 when none
        uint32_t cache_layers = 0;          // layers with a device cache; the rest use the S5 path
        std::vector<uint32_t> slots_per_layer;   // the device slots each layer's cache holds (0 = the S5 path)
        uint64_t cache_hits = 0;            // picks that needed no gather and no copy
        uint64_t cache_misses = 0;          // picks gathered and copied into a slot
        uint64_t cache_evictions = 0;       // slots a miss took from a resident expert not in that token's picks
        uint64_t gathered_bytes = 0;        // expert bytes memcpy'd into the staging arena (misses only)

        // W3 step 2: the speculative prefetch (off unless --prefetch-experts is set).  `prefetched_experts` and
        // `prefetched_bytes` are what was gathered ahead, right or wrong; `prefetch_used` is the picks that found their
        // expert already in the arena, i.e. the misses the prefetch removed from the token's critical path.
        // `previous_picks_seen`/`previous_picks_nonresident` test the doc's "use the previous token's picks" idea: a
        // previous pick that is still resident is one a previous-picks predictor could not have helped with.
        uint64_t prefetched_experts = 0;
        uint64_t prefetched_bytes = 0;
        uint64_t prefetch_used = 0;
        uint64_t previous_picks_seen = 0;
        uint64_t previous_picks_nonresident = 0;

        // The CPU-miss tier: the experts loaded into the device caches at load (the frozen resident set), the picks
        // computed on the CPU over the run, and the host time they took when phase_timing is on.  `cache_misses` keeps
        // its meaning (a pick that was not resident); in this tier those misses are CPU products, not gathered bytes,
        // so `gathered_bytes` and `copies` do not grow with them.
        uint32_t cpu_threads = 0;
        uint64_t cpu_resident_experts = 0;
        uint64_t cpu_resident_bytes = 0;
        double cpu_resident_seconds = 0.0;
        uint64_t cpu_experts = 0;
        uint64_t cpu_batch_x_bytes = 0;    // batched prompt: the xn2b rows read back to the host
        uint64_t cpu_batch_out_bytes = 0;  // batched prompt: the misses' compact outputs written back to yc
        uint64_t cpu_adaptive_experts = 0; // workstream A: slots rewritten from the prompt's own ranking
        uint64_t cpu_adaptive_bytes = 0;   // the expert bytes those slots copied (changed slots only)

        // W2: every layer's K and V buffers as allocated, in the run's format (fp32: 4 bytes a value, fp16: 2).
        uint64_t kv_bytes = 0;

        // W3 step 1: where a call's wall time goes, when Gemma4Params::phase_timing is on (the runner sets it with
        // --stats).  Each field is the host clock around a synchronous submission - sequence_begin..sequence_end, whose
        // end submits and waits - or around the host call named, and the fields are disjoint.  The attention is already
        // timed separately (`attention_seconds`, the same host clock around its submissions), so it is not repeated
        // here.  All zero when the timing is off.
        struct Phases {
            double layer_seq = 0.0;    // serial graph: a layer's one submission (attention, router matvec, dense MLP)
            double layer0_seq = 0.0;   // the layer-0 part of layer_seq: the one that also carries the token embedding
            double front = 0.0;        // batch graph: the norms and the Q/K/V projections (layer 0's also the embeddings)
            double ffn = 0.0;          // batch graph: attn_output + its norm + residual, then the FFN head (router matvec,
                                       // three norms, the dense MLP)
            double router = 0.0;       // the host readback of the router's ids and weights
            double gather = 0.0;       // stage_experts: the LRU plan, the hit/miss bookkeeping and the misses' host memcpy
            double experts = 0.0;      // the expert submissions: slot copies + matvecs + moe_sum (the serial graph's tail
                                       // is inside them; the grouped path's rounds and scatter/sum finish are too)
            double prefetch = 0.0;     // W3 step 2: the host gather of the next layer's predicted experts, overlapped with
                                       // the expert submission - a sub-interval of `experts`, so it is not added again
            double cpu = 0.0;          // the CPU-miss tier's host products, overlapped with the resident experts'
                                       // submission - also a sub-interval of `experts`
            double adaptive = 0.0;     // workstream A: the post-prompt hot-set preload, before the first decode token
            double tail = 0.0;         // batch graph: the tail submission (MoE norm, dense/MoE sum, post-FFN norm,
                                       // residual, layer scale)
            double head = 0.0;         // the final norm, the tied output matvec and the soft cap
        } phases;

        // W1 Milestone 3: the wall time of the batched prompt's attention sequences (the per-token rope and attention of
        // Milestone 1, or the blocked attention of Milestone 3), summed over the run.  A sequence is one submission that
        // waits, so this is the GPU's attention work plus its two fences, measured with the host clock.
        double attention_seconds = 0.0;

        // W1 Milestone 2: the grouped prompt MoE's staging, per layer and cumulative.  `gathered_experts_per_layer`
        // counts the expert slices the prompt path gathered (one per distinct missing expert a call, per round) and
        // `moe_rounds_per_layer` the staging rounds they took (a round holds at most n_used experts).  The serial
        // path and the S5 fallback do not touch them.  The prompt path never changes `cache_evictions`: it reads the
        // resident set and stages the misses in its own round buffers instead ("a prompt batch neither counts nor
        // moves anything", engine/src/poly/engine.cpp:3071-3077).
        std::vector<uint32_t> gathered_experts_per_layer;
        std::vector<uint32_t> moe_rounds_per_layer;
    };

    // Throws std::runtime_error with the reason when the file is not the Gemma 4 variant this port implements.
    // `device` must outlive the model.
    static Gemma4Model load(const gguf::File& file, Device& device, const Gemma4Params& params);

    ~Gemma4Model();
    Gemma4Model(Gemma4Model&&) noexcept;
    Gemma4Model& operator=(Gemma4Model&&) noexcept;
    Gemma4Model(const Gemma4Model&) = delete;
    Gemma4Model& operator=(const Gemma4Model&) = delete;

    // Writes the per-(layer, expert) pick counts this run recorded when Gemma4Params::expert_use_out was set, in the
    // profile format ExpertProfile reads.  Throws when the run was not counting.  The runner calls it once after
    // generation; the counts include every forwarded position's picks.
    void write_expert_use(const std::string& path) const;

    // Workstream A.  `begin_adaptive_prompt` clears the prompt's pick counts and starts collecting; call it before
    // the prompt of a one-shot run, or before each request in --serve.  `preload_prompt_hot_set` ranks the prompt's
    // picks, copies each layer's top `slots` experts into the cache (skipping slots whose expert is unchanged), stops
    // collecting, and records the cost in Stats::cpu_adaptive_* and Stats::Phases::adaptive.  It must be called after
    // the prompt's last forward has ended and before the first decode token; both throw when `cpu_adaptive` is off.
    void begin_adaptive_prompt();
    void preload_prompt_hot_set();

    // Workstream D: a dense-projection microbenchmark (Q/K/V/O, FFN gate/up/down) over `n` batch rows, printing each
    // shape's time, weight bytes and bandwidth.  It needs a model loaded with prompt_batch >= n; it only times the
    // existing grouped GEMM and changes no buffer's meaning.  Not used by a normal run.
    void dense_bench(uint32_t n);

    // Runs one token at `pos`, leaving the vocabulary's logits (after the soft cap) in `logits()`.
    void forward(int32_t token, uint32_t pos);

    // W1: runs `n` prompt tokens from position `pos0` in one pass.  The dense work (the embedding, the norms, the
    // projections, the router and the dense MLP) is one grouped GEMM a layer, where a weight row is read from the card
    // once for the whole batch; the attention and the routed experts stay per token, exactly as `forward` runs them,
    // and the logits are computed for the last token of the call only (the batch's earlier positions do not need them).
    //
    // With --prompt-batch off this is `forward` per token.  With it on, a call of fewer than kBatchThreshold rows runs
    // one token at a time through the batched graph (a smaller batch buys nothing, and the enlarged ring's layout must
    // stay the one every token of the run uses), and a call of n rows requires n <= batch_rows().
    void forward_batch(const int32_t* tokens, uint32_t pos0, uint32_t n);

    // W4c: one batched verify over n rows (n <= kVerifyRowsMax, n <= batch_rows(), and --prompt-batch must be on: it
    // owns the batch buffers).  It runs the batch graph once with the full n, bypassing forward_batch's n < 32
    // per-token fallback: the dense front/back are grouped GEMMs over the n rows and the head is one GEMM over all n
    // rows, while the attention and the routed experts stay per token (n < kBatchThreshold) exactly as graph_batch
    // runs them.  `argmax` gets the raw per-row argmax (the caller applies its own EOG ban/sampler), `logits` the
    // n*vocab softcapped logits and `hidden` the n*n_embd normalized hidden rows.  The caller takes the accepted
    // prefix a, passes hidden[a*n_embd] as the next window's first draft h, and advances pos by a+1; the K/V rows the
    // verify wrote after a are beyond the committed position and the next window overwrites them.  The n=4 path's
    // per-token attention writes each row immediately before its own attention, so this verify is safe at
    // ring = window; the enlarged ring is what the blocked path (n >= kBatchThreshold) needs.  The default forward and
    // forward_batch are unchanged.
    void verify_batch(const int32_t* tokens, uint32_t pos0, uint32_t n, std::vector<int32_t>& argmax,
                      std::vector<float>& logits, std::vector<float>& hidden);

    // W8: raw 2816-wide rows (the vision encoder's output), copied verbatim into the residual stream at pos0..pos0+n-1.
    // No token table and no sqrt(n_embd) scale.  With whole=true the SWA layers see every key through pos0+n-1 (image
    // rows are bidirectional there); full layers stay causal.  It uses the batch graph, so --prompt-batch must be on and
    // n <= batch_rows().  Logits are the last row's; hidden_out (optional) receives all n normalized hidden rows;
    // layer0_out (optional, test/diagnostic) receives the residual immediately after the verbatim upload, before layer 0.
    void forward_embeddings(const float* rows, uint32_t pos0, uint32_t n, bool whole,
                            std::vector<float>* hidden_out = nullptr,
                            std::vector<float>* layer0_out = nullptr);

    // W1's capacity: 0 when the batched path is off.  A caller batches in chunks no larger than this.
    uint32_t batch_rows() const;

    const Buffer& logits() const;   // vocab floats, softcapped
    Buffer& logits();               // the same buffer, for the per-token download the runner does
    uint32_t vocab() const;
    uint32_t n_embd() const;
    uint32_t context() const;
    uint32_t layers() const;
    uint32_t experts() const;
    const Stats& stats() const;

    // W1 Milestone 2: see Gemma4CacheView.  Throws std::runtime_error when `layer` is out of range.
    Gemma4CacheView cache_view(uint32_t layer) const;

    // W4a-2: the target's token table, normalized hidden state and last two layers' K/V, for one draft step.  Call
    // after the forward whose row the draft should read.  Throws on a file that does not end on the reference's
    // SWA/full pair, on a non-Q6_K token table, or on a --kv fp16 cache (the draft step is fp32-only for now).
    Gemma4DraftTarget draft_target() const;

private:
    struct Impl;
    explicit Gemma4Model(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata::vk
