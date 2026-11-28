// kv_cache.cpp - see kv_cache.hpp.
#include "kv_cache.hpp"

#include <stdexcept>

namespace strata::vk {

KvCache KvCache::create(Device& device, const LoopPlan& plan, uint32_t n_kv_heads, uint32_t head_dim,
                        uint32_t window_capacity, uint32_t full_capacity) {
    if (n_kv_heads == 0 || head_dim == 0 || window_capacity == 0 || full_capacity == 0) {
        throw std::runtime_error("kv cache: a zero head count, head size or capacity");
    }
    KvCache cache;
    cache.n_kv_heads_ = n_kv_heads;
    cache.head_dim_ = head_dim;
    const uint64_t per_position = static_cast<uint64_t>(n_kv_heads) * head_dim;
    uint64_t at = 0;
    for (const Visit& visit : plan.visits()) {
        const uint32_t cap = visit.window ? window_capacity : full_capacity;
        cache.base_.push_back(static_cast<uint32_t>(at));
        cache.capacity_.push_back(cap);
        at += static_cast<uint64_t>(cap) * per_position;
        if (at > 0xFFFFFFFFull) {
            throw std::runtime_error("kv cache: a slot base no longer fits 32 bits");
        }
    }
    cache.floats_ = at;
    const uint64_t bytes = at * sizeof(float);
    if (bytes > device.device_local_bytes()) {
        throw std::runtime_error("kv cache: " + std::to_string(bytes / (1024 * 1024)) +
                                 " MiB a buffer does not fit this device");
    }
    cache.keys_ = device.create_buffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    cache.vals_ = device.create_buffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    return cache;
}

}  // namespace strata::vk
