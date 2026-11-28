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

    // Diagnostics, all off when empty (plan §9, VK4-S4-4).  `router_dump` writes one line per layer and position with
    // the router's 128 scaled scores, the eight ids the graph then used (after any force) and their weights;
    // `logits_dump` writes one record per forward with the position, the token and the softcapped logits as f32;
    // `force_experts` replaces a router pick before the expert slices are read.  None of them is read by the forward
    // pass otherwise.
    std::string router_dump;
    std::string logits_dump;
    std::vector<Gemma4RouteForce> force_experts;
};

// The optional per-expert down-projection scale (`blk.N.ffn_down_exps.scale`): `n` ones when the file has no such
// tensor, as engine/src/poly/gemma4.cpp:236-244 and the plan's §3 default it, and the file's F32 values when it does.
// A present tensor of another type or with fewer than `n` values throws std::runtime_error with the reason.
std::vector<float> load_optional_scale(const gguf::File& file, const std::string& name, size_t n);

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
        uint64_t vram_budget_bytes = 0;     // the cache's budget: the two above less the reserve, or --expert-vram-mib
        uint32_t cache_layers = 0;          // layers with a device cache; the rest use the S5 path
        std::vector<uint32_t> slots_per_layer;   // the device slots each layer's cache holds (0 = the S5 path)
        uint64_t cache_hits = 0;            // picks that needed no gather and no copy
        uint64_t cache_misses = 0;          // picks gathered and copied into a slot
        uint64_t cache_evictions = 0;       // slots a miss took from a resident expert not in that token's picks
        uint64_t gathered_bytes = 0;        // expert bytes memcpy'd into the staging arena (misses only)
    };

    // Throws std::runtime_error with the reason when the file is not the Gemma 4 variant this port implements.
    // `device` must outlive the model.
    static Gemma4Model load(const gguf::File& file, Device& device, const Gemma4Params& params);

    ~Gemma4Model();
    Gemma4Model(Gemma4Model&&) noexcept;
    Gemma4Model& operator=(Gemma4Model&&) noexcept;
    Gemma4Model(const Gemma4Model&) = delete;
    Gemma4Model& operator=(const Gemma4Model&) = delete;

    // Runs one token at `pos`, leaving the vocabulary's logits (after the soft cap) in `logits()`.
    void forward(int32_t token, uint32_t pos);

    const Buffer& logits() const;   // vocab floats, softcapped
    Buffer& logits();               // the same buffer, for the per-token download the runner does
    uint32_t vocab() const;
    uint32_t n_embd() const;
    uint32_t context() const;
    uint32_t layers() const;
    uint32_t experts() const;
    const Stats& stats() const;

private:
    struct Impl;
    explicit Gemma4Model(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata::vk
