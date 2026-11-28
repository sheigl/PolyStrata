// scale_test.cpp - scale.comp on the card: x[i] *= s, in place, over exactly n values.
//
//   strata_vulkan_scale_test [--device N]
//
// Three cases, the ones .opencode/plan/vk4-gemma4-vulkan.md §10 asks for: s = 1 leaves every value bit-identical, a
// negative s multiplies every value (and is checked against the product computed here), and a buffer longer than n
// keeps every byte past n - both the floats that belong to the tail and the sentinel bytes after them - unchanged.
//
// Exit 0 passed, 1 failed, 77 no usable Vulkan compute device (the project's skip code).
#include "runtime.hpp"

#include "scale.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <string>
#include <vector>

namespace {

using strata::vk::Buffer;
using strata::vk::Device;

struct PushScale {
    uint32_t n;
    float s;
};

constexpr uint32_t kSlots = 96;   // floats in the buffer: the dispatch covers n of them, the rest is a sentinel
constexpr uint32_t kSentinel = 0x5A5AA5A5u;

bool test_case(Device& device, const char* name, uint32_t n, float scale, bool expect_identity) {
    std::vector<float> host(kSlots);
    for (uint32_t i = 0; i < kSlots; ++i) host[i] = static_cast<float>(i) * 0.25f - 7.0f;
    // Beyond n the values are not a continuation of the array: they are a different pattern, so a shader that ran
    // past n would show it.
    for (uint32_t i = n; i < kSlots; ++i) host[i] = static_cast<float>(kSentinel) + static_cast<float>(i);
    const std::vector<uint32_t> before(reinterpret_cast<const uint32_t*>(host.data()),
                                       reinterpret_cast<const uint32_t*>(host.data()) + kSlots);

    const VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                     VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    Buffer buffer = device.create_buffer(sizeof(float) * kSlots, usage, false);
    buffer.upload(host.data(), sizeof(float) * kSlots);

    const strata::vk::Kernel kernel =
        device.create_kernel(scale_spv, sizeof(scale_spv) / sizeof(uint32_t), 1, sizeof(PushScale));
    const PushScale push{n, scale};
    device.dispatch(kernel, {&buffer}, &push, sizeof(push), (n + 255) / 256);

    std::vector<float> got(kSlots, 0.0f);
    buffer.download(got.data(), sizeof(float) * kSlots);
    const auto got_bits = [&](uint32_t i) {
        uint32_t bits = 0;
        std::memcpy(&bits, &got[i], sizeof(bits));
        return bits;
    };
    const auto want_bits = [&](uint32_t i) {
        uint32_t bits = 0;
        std::memcpy(&bits, &host[i], sizeof(bits));
        return bits;
    };

    bool ok = true;
    uint32_t bad = 0;
    for (uint32_t i = 0; i < n; ++i) {
        const float want = expect_identity ? host[i] : host[i] * scale;
        if (got[i] != want || (expect_identity && got_bits(i) != want_bits(i))) {
            if (bad < 4) {
                std::printf("  %s: x[%u] %g * %g -> %.9g, expected %.9g\n", name, i, host[i], scale, got[i], want);
            }
            ok = false;
            ++bad;
        }
    }
    for (uint32_t i = n; i < kSlots; ++i) {
        if (got_bits(i) != before[i]) {
            if (bad < 4) std::printf("  %s: x[%u] past n changed (0x%08x -> 0x%08x)\n", name, i, before[i], got_bits(i));
            ok = false;
            ++bad;
        }
    }
    std::printf("scale %-14s n = %2u s = %-8g %s (%u values, %u past n untouched)\n", name, n, scale,
                ok ? "PASSED" : "FAILED", n, kSlots - n);
    return ok;
}

void print_version(uint32_t version) {
    std::printf("%u.%u.%u", VK_VERSION_MAJOR(version), VK_VERSION_MINOR(version), VK_VERSION_PATCH(version));
}

}  // namespace

int main(int argc, char** argv) {
    int index = -1;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
            index = std::atoi(argv[++i]);
        } else {
            std::fprintf(stderr, "usage: %s [--device N]\n", argv[0]);
            return 2;
        }
    }

    std::unique_ptr<Device> device;
    try {
        device = Device::create(index);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "SKIPPED: no usable Vulkan compute device: %s\n", error.what());
        return 77;
    }

    std::printf("Vulkan device: %s, API ", device->name().c_str());
    print_version(device->api_version());
    std::printf(", driver 0x%08x, %llu MiB device-local\n", device->properties().driverVersion,
                static_cast<unsigned long long>(device->device_local_bytes() >> 20));

    bool ok = true;
    ok = test_case(*device, "identity", 37, 1.0f, true) && ok;
    ok = test_case(*device, "negative", 64, -0.5f, false) && ok;
    ok = test_case(*device, "tail", 1, 3.0f, false) && ok;

    std::printf("\n%s\n", ok ? "PASSED" : "FAILED");
    return ok ? 0 : 1;
}
