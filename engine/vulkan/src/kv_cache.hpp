// kv_cache.hpp - the 48-slot KV cache of a looped Inkling model.
//
// A visit owns one slot.  A window slot keeps its layer's last `sliding_window` positions (a ring), a full slot the
// whole context.  Keys and values are one buffer each; a slot's base is in floats and its capacity in positions.
// The attention kernel takes those three numbers, so a looped layer's later pass reads its own slot and never sees
// the pass before it.
#pragma once

#include "loop.hpp"
#include "runtime.hpp"

#include <cstdint>
#include <vector>

namespace strata::vk {

class KvCache {
public:
    // Throws if the two buffers would not fit the device's device-local memory.
    static KvCache create(Device& device, const LoopPlan& plan, uint32_t n_kv_heads, uint32_t head_dim,
                          uint32_t window_capacity, uint32_t full_capacity);
    KvCache(KvCache&&) = default;
    KvCache& operator=(KvCache&&) = default;
    KvCache(const KvCache&) = delete;
    KvCache& operator=(const KvCache&) = delete;

    Buffer& keys() { return keys_; }
    Buffer& vals() { return vals_; }
    const Buffer& keys() const { return keys_; }
    const Buffer& vals() const { return vals_; }

    uint32_t slots() const { return static_cast<uint32_t>(base_.size()); }
    uint32_t base(uint32_t slot) const { return base_[slot]; }          // floats, in keys or vals
    uint32_t capacity(uint32_t slot) const { return capacity_[slot]; }  // positions
    uint32_t n_kv_heads() const { return n_kv_heads_; }
    uint32_t head_dim() const { return head_dim_; }
    uint64_t floats() const { return floats_; }                        // one buffer's floats
    uint64_t bytes() const { return floats_ * sizeof(float) * 2; }     // keys and values

private:
    KvCache() = default;
    Buffer keys_;
    Buffer vals_;
    std::vector<uint32_t> base_;
    std::vector<uint32_t> capacity_;
    uint32_t n_kv_heads_ = 0;
    uint32_t head_dim_ = 0;
    uint64_t floats_ = 0;
};

}  // namespace strata::vk
