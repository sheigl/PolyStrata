// expert_cache.hpp - the host-side bookkeeping for a layer's resident expert slots (VK4-S6).
//
// The card cannot hold Gemma 4's 15.1 GB of routed experts, so each layer keeps a small device arena of `slots`
// experts and this class decides, for one token's pick list, which picks are already resident (a hit: no gather and no
// copy) and which slot a new expert takes (a miss: the caller gathers its rows and copies them into that slot).
//
// Two rules make it a cache rather than a source of wrong answers:
//   * an eviction only ever takes a slot whose expert is NOT in the current pick list, because every pick from this
//     layer stays read by the matvecs that follow the copies.  With `slots >= picks` such a slot always exists: the
//     resident picks each hold a distinct slot, so at most `picks` slots are excluded and the misses number at most
//     `picks` minus the hits; and
//   * victims are the least recently used by a monotonically increasing tick, so the expert the router reused on the
//     previous token is the last thing evicted.
//
// When `slots >= n_expert` every expert of the layer is resident from the second token on: the expert's own id is its
// slot and no victim is ever looked for.  That mode is the test's small-case check of "no eviction logic runs"; the
// real model's 128 experts never fit this way.
//
// This is deliberately free of Vulkan: it is the part of the cache a host-only test can check (eviction order, the
// no-eviction-of-current-picks rule, hit accounting), while gemma4_model.cpp owns the buffers and the copies.
#pragma once

#include <cstdint>
#include <vector>

namespace strata::vk {

class ExpertCache {
public:
    // One pick's placement for this token, in pick order.
    struct Choice {
        uint32_t slot = 0;   // the device slot the pick's rows are (or are about to be) in
        bool hit = false;    // true: already resident, so there is nothing to gather or copy
    };

    // `slots` device slots per layer, over `n_expert` experts.  A cache with `slots == 0` is what a layer that fell
    // back to the S5 path holds; plan() is never called on it.
    ExpertCache() = default;
    ExpertCache(uint32_t slots, uint32_t n_expert);

    uint32_t slots() const { return slots_; }
    uint32_t n_expert() const { return n_expert_; }
    bool full() const { return slots_ != 0 && slots_ >= n_expert_; }   // every expert resident: no eviction needed

    // Places one layer's picks.  Throws std::logic_error when `picks.size() > slots()` (that layout cannot hold a
    // whole token's picks) or when a pick is not an expert id.  The returned vector is owned by the cache and is
    // overwritten by the next plan().
    const std::vector<Choice>& plan(const std::vector<int32_t>& picks);

    // Places `experts[i]` in slot i as an already resident set, the way the CPU-miss tier's load fills its hot
    // experts from the host preload: no hits, misses or evictions are counted, and plan() has not been called.  The
    // list must be distinct expert ids, at most slots().  Throws std::logic_error on any other input and changes
    // nothing then.  The CPU-miss path never calls plan() afterwards: its resident set is this one for the run.
    void preload(const std::vector<int32_t>& experts);

    // Counters, cumulative since construction.  `plan_evictions` counts the last plan() only.
    uint64_t hits() const { return hits_; }
    uint64_t misses() const { return misses_; }
    uint64_t evictions() const { return evictions_; }
    uint32_t plan_evictions() const { return plan_evictions_; }

    // What the last plan left resident: the expert in `slot` (-1 for empty), and the slot holding `expert` (-1 when it
    // is not resident).  For the tests and for a startup dump of where the picks landed.
    int32_t occupant(uint32_t slot) const;
    int32_t slot_of(uint32_t expert) const;

private:
    uint32_t slots_ = 0;
    uint32_t n_expert_ = 0;
    std::vector<int32_t> occupant_;    // slots_: the expert each slot holds, -1 when free
    std::vector<int32_t> slot_of_;     // n_expert_: each expert's slot, -1 when not resident
    std::vector<uint64_t> last_used_;  // slots_: the tick a slot was last read or filled
    std::vector<uint8_t> in_picks_;    // n_expert_: 1 while an expert is in the current pick list
    std::vector<Choice> choices_;
    uint64_t tick_ = 0;
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
    uint64_t evictions_ = 0;
    uint32_t plan_evictions_ = 0;
};

}  // namespace strata::vk
