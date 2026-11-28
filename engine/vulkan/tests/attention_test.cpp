// attention_test.cpp - the relative attention kernel over a KV cache, against a CPU reference.
//
// The shapes are Inkling 2 Mini's: 24 query heads, 8 key heads, 128 values a head, 16 relative values, a 1,024
// sliding window.  The test covers a full-context read, an exactly full ring and a wrapped ring, with the cache's
// slot at a non-zero offset (as it sits in the 48-slot KV buffer).  No model file is needed.  Exit 77 without a
// Vulkan device or without subgroup arithmetic.
#include "runtime.hpp"

#include "attention_rel.h"
#include "kv_cache.hpp"
#include "loop.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

namespace {

using strata::vk::Buffer;
using strata::vk::Device;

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
static_assert(sizeof(PushAttn) == 48, "the push constants match attention_rel.comp");

struct Case {
    const char* name;
    uint32_t pos;
    uint32_t window;
    uint32_t cap;
    bool gate = false;   // the attention's output gate, as the model applies it
};

bool run_case(Device& device, const Case& test, uint32_t n_head, uint32_t n_kv, uint32_t dim, uint32_t n_rel,
              uint32_t rel_extent, uint32_t k_base, uint32_t v_base) {
    const uint32_t per = n_head / n_kv;
    const uint32_t rows = std::max(k_base, v_base) + test.cap * n_kv * dim + 16;
    std::mt19937 rng(100 + test.pos + test.window);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> q(n_head * dim);
    std::vector<float> r(n_head * n_rel);
    std::vector<float> sink(n_head);
    std::vector<float> k(rows, 0.0f);
    std::vector<float> v(rows, 0.0f);
    std::vector<float> rel(rel_extent * n_rel);
    std::vector<float> gate(n_head * dim);
    for (float& x : q) x = dist(rng);
    for (float& x : r) x = dist(rng);
    for (float& x : sink) x = dist(rng);
    for (float& x : rel) x = dist(rng);
    for (float& x : gate) x = dist(rng);
    for (uint32_t i = 0; i < test.cap * n_kv * dim; ++i) {
        k[k_base + i] = dist(rng);
        v[v_base + i] = dist(rng);
    }

    auto kernel = device.create_kernel(attention_rel_spv, sizeof(attention_rel_spv) / sizeof(uint32_t), 8,
                                       sizeof(PushAttn), {test.cap});
    Buffer bq = device.create_buffer(sizeof(float) * q.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    Buffer br = device.create_buffer(sizeof(float) * r.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    Buffer bs = device.create_buffer(sizeof(float) * sink.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    Buffer bk = device.create_buffer(sizeof(float) * k.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    Buffer bv = device.create_buffer(sizeof(float) * v.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    Buffer brel = device.create_buffer(sizeof(float) * rel.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    Buffer bo = device.create_buffer(sizeof(float) * q.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    Buffer bgate = device.create_buffer(sizeof(float) * gate.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    bq.upload(q.data(), sizeof(float) * q.size());
    br.upload(r.data(), sizeof(float) * r.size());
    bs.upload(sink.data(), sizeof(float) * sink.size());
    bk.upload(k.data(), sizeof(float) * k.size());
    bv.upload(v.data(), sizeof(float) * v.size());
    brel.upload(rel.data(), sizeof(float) * rel.size());
    bgate.upload(gate.data(), sizeof(float) * gate.size());
    const PushAttn push{n_kv,
                        dim,
                        n_rel,
                        test.pos,
                        test.window,
                        test.cap,
                        rel_extent,
                        k_base,
                        v_base,
                        per,
                        test.gate ? 1u : 0u,
                        1.0f / std::sqrt(static_cast<float>(dim))};
    device.dispatch(kernel, {&bq, &br, &bs, &bk, &bv, &brel, &bo, &bgate}, &push, sizeof(push), n_head);
    std::vector<float> out(q.size());
    bo.download(out.data(), sizeof(float) * out.size());

    const uint32_t lo = test.window > 0 ? (test.pos + 1 > test.window ? test.pos + 1 - test.window : 0) : 0;
    const uint32_t nk = test.pos - lo + 1;
    std::vector<float> want(q.size(), 0.0f);
    std::vector<double> score(nk);
    double worst = 0.0;
    bool ok = true;
    for (uint32_t h = 0; h < n_head; ++h) {
        const uint32_t kv = h / per;
        double mx = -1e300;
        for (uint32_t i = 0; i < nk; ++i) {
            const uint32_t j = lo + i;
            const uint32_t row = test.window > 0 ? j % test.cap : j;
            double dot = 0.0;
            for (uint32_t c = 0; c < dim; ++c) {
                dot += static_cast<double>(q[h * dim + c]) * k[k_base + (row * n_kv + kv) * dim + c];
            }
            double bias = 0.0;
            const uint32_t dd = test.pos - j;
            if (dd < rel_extent) {
                for (uint32_t e = 0; e < n_rel; ++e) {
                    bias += static_cast<double>(r[h * n_rel + e]) * rel[dd * n_rel + e];
                }
            }
            const double s = dot / std::sqrt(static_cast<double>(dim)) + bias - sink[h];
            score[i] = s;
            mx = std::max(mx, s);
        }
        double sum = 0.0;
        for (uint32_t i = 0; i < nk; ++i) {
            score[i] = std::exp(score[i] - mx);
            sum += score[i];
        }
        for (uint32_t c = 0; c < dim; ++c) {
            double acc = 0.0;
            for (uint32_t i = 0; i < nk; ++i) {
                const uint32_t row = test.window > 0 ? (lo + i) % test.cap : lo + i;
                acc += score[i] / sum * v[v_base + (row * n_kv + kv) * dim + c];
            }
            if (test.gate) {
                acc *= 1.0 / (1.0 + std::exp(-static_cast<double>(gate[h * dim + c])));
            }
            want[h * dim + c] = static_cast<float>(acc);
        }
    }
    for (size_t i = 0; i < out.size(); ++i) {
        const double diff = std::fabs(out[i] - want[i]);
        worst = std::max(worst, diff / std::max(1.0, static_cast<double>(std::fabs(want[i]))));
        ok = ok && diff <= 5e-5 * std::max(1.0, static_cast<double>(std::fabs(want[i])));
    }
    std::printf("attention %-9s pos=%u window=%u cap=%u nk=%u  worst relative %.3g  %s\n", test.name, test.pos,
                test.window, test.cap, nk, worst, ok ? "ok" : "FAILED");

    if (test.window > 0) {
        for (int i = 0; i < 20; ++i) {
            device.dispatch(kernel, {&bq, &br, &bs, &bk, &bv, &brel, &bo, &bgate}, &push, sizeof(push), n_head);
        }
        constexpr uint32_t repeat = 100;
        const double ms = device.dispatch_repeat(kernel, {&bq, &br, &bs, &bk, &bv, &brel, &bo, &bgate}, &push,
                                                 sizeof(push), n_head, 1, 1, repeat);
        if (ms >= 0.0) {
            std::printf("           one layer's 24 heads over %u keys: %.3f ms\n", nk, ms / repeat);
        }
    }
    return ok;
}

}  // namespace

int main() {
    std::unique_ptr<Device> device;
    try {
        device = Device::create();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "SKIPPED: no usable Vulkan compute device: %s\n", error.what());
        return 77;
    }
    if ((device->subgroup_operations() & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) == 0) {
        std::fprintf(stderr, "SKIPPED: %s has no subgroup arithmetic\n", device->name().c_str());
        return 77;
    }
    std::printf("device: %s, subgroup %u, operations 0x%x\n", device->name().c_str(), device->subgroup_size(),
                device->subgroup_operations());

    constexpr uint32_t n_head = 24;
    constexpr uint32_t n_kv = 8;
    constexpr uint32_t dim = 128;
    constexpr uint32_t n_rel = 16;
    constexpr uint32_t rel_extent = 1024;
    bool ok = true;
    ok = run_case(*device, {"full", 127, 0, 128}, n_head, n_kv, dim, n_rel, rel_extent, 128, 192) && ok;
    ok = run_case(*device, {"ring", 63, 64, 64}, n_head, n_kv, dim, n_rel, rel_extent, 128, 192) && ok;
    ok = run_case(*device, {"wrapped", 70, 20, 64}, n_head, n_kv, dim, n_rel, rel_extent, 128, 192) && ok;
    ok = run_case(*device, {"gated", 63, 64, 64, true}, n_head, n_kv, dim, n_rel, rel_extent, 128, 192) && ok;

    // The 48 slots of the loop: 40 window slots of 64 positions and 8 full slots of 128 here (a real context is
    // longer); every base is its predecessor's plus its capacity.
    std::vector<bool> pattern(24, true);
    for (int il : {5, 11, 17, 23}) {
        pattern[il] = false;
    }
    const auto plan = strata::vk::LoopPlan::make(24, 6, 18, 3, pattern);
    auto cache = strata::vk::KvCache::create(*device, plan, n_kv, dim, 64, 128);
    bool cache_ok = cache.slots() == 48 && cache.base(0) == 0;
    for (uint32_t slot = 1; slot < cache.slots(); ++slot) {
        cache_ok = cache_ok && cache.base(slot) ==
                                    cache.base(slot - 1) + cache.capacity(slot - 1) * n_kv * dim;
    }
    cache_ok = cache_ok && cache.capacity(5) == 128 && cache.capacity(6) == 64;
    cache_ok = cache_ok && cache.floats() == (40ull * 64 + 8ull * 128) * n_kv * dim;
    std::printf("kv cache: 48 slots, %.1f MiB (fp32 keys and values), window %u, full %u  %s\n",
                static_cast<double>(cache.bytes()) / (1024.0 * 1024.0), cache.capacity(6), cache.capacity(5),
                cache_ok ? "ok" : "FAILED");
    ok = cache_ok && ok;

    std::printf("%s\n", ok ? "PASSED" : "FAILED");
    return ok ? 0 : 1;
}
