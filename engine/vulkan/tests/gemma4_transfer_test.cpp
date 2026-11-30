// gemma4_transfer_test.cpp - Device::sequence_copy on the card: the copy path the Gemma 4 runner's expert uploads use.
//
//   strata_vulkan_gemma4_transfer_test [--device N]
//
// host -> device        a host-visible staging buffer into a device-local one, at offsets that are multiples of 4 but
//                       not of 16, with every destination byte outside the copy (a sentinel pattern, not the source's)
//                       unchanged.
// device -> device      three copies in one sequence where each later copy's source is an earlier copy's destination
//                       (a chain), with both buffers' bytes outside the copies unchanged.
// device -> host        device-local back into a host-visible buffer, in one sequence with the copy that fills it.
// copy -> dispatch      a copy followed immediately, in the same sequence, by a scale.comp dispatch that reads exactly
//                       the bytes the copy wrote: the barrier sequence_copy records between them is what makes that
//                       read the new values, and the dispatch's own writes are checked against a host multiply.
// async end + wait      W3 step 2's sequence_end_async/sequence_wait: the host does unrelated work while the copy is in
//                       flight, the destination is checked after the wait, and sequence_begin during the flight and
//                       sequence_wait with nothing in flight are both refused.
// errors                a copy outside a sequence throws, as sequence_dispatch does; so do a length and an offset that
//                       are not multiples of 4 (VkBufferCopy's own rule) and a copy that runs past a buffer's end.
//
// "Odd" sizes and offsets here means multiples of 4 that are neither powers of two nor 16-byte aligned (4100, 2052,
// 2044, 1020 bytes; 12, 40, 8, 1024, 100, 512, 3000, 32 and 16 bytes): VkBufferCopy itself forbids a byte count that
// is not a multiple of 4, and sequence_copy refuses one with that reason instead of recording an invalid command.
//
// Every case compares the whole of each destination buffer against what the case says it must hold, so a copy that
// wrote one byte too many is a failure, not a silent pass.  Exit 0 passed, 1 failed, 77 no usable Vulkan compute
// device (the project's skip code).
#include "runtime.hpp"

#include "scale.h"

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
using strata::vk::Kernel;

constexpr uint32_t kBytes = 8704;       // the byte buffers: the copies are 1-2 KiB, so 8 KiB leaves sentinel regions
constexpr uint32_t kFloatWords = 256;   // the dispatch case's buffer

constexpr VkBufferUsageFlags kAny = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                    VK_BUFFER_USAGE_TRANSFER_DST_BIT;

struct PushScale {
    uint32_t n;
    float s;
};

// Two patterns: the one the source bytes repeat and the one the sentinel bytes repeat.  They differ in every byte that
// matters, so a copy that wrote past its destination cannot match the sentinel by accident.
uint8_t source_byte(size_t i) { return static_cast<uint8_t>((i * 37 + 11) & 0xFFu); }
uint8_t sentinel_byte(size_t i) { return static_cast<uint8_t>((i * 91 + 7) & 0xFFu); }

Buffer source_host(Device& device, uint32_t bytes) {
    std::vector<uint8_t> pattern(bytes);
    for (uint32_t i = 0; i < bytes; ++i) pattern[i] = source_byte(i);
    Buffer buffer = device.create_buffer(bytes, kAny, true);
    buffer.upload(pattern.data(), bytes);
    return buffer;
}

Buffer sentinel_device(Device& device, uint32_t bytes) {
    std::vector<uint8_t> pattern(bytes);
    for (uint32_t i = 0; i < bytes; ++i) pattern[i] = sentinel_byte(i);
    Buffer buffer = device.create_buffer(bytes, kAny, false);
    buffer.upload(pattern.data(), bytes);
    return buffer;
}

Buffer sentinel_host(Device& device, uint32_t bytes) {
    std::vector<uint8_t> pattern(bytes);
    for (uint32_t i = 0; i < bytes; ++i) pattern[i] = sentinel_byte(i);
    Buffer buffer = device.create_buffer(bytes, kAny, true);
    buffer.upload(pattern.data(), bytes);
    return buffer;
}

// Every byte of `got` against `expect(i)`, printing the first few mismatches.
template <typename Expect>
bool check_bytes(const char* name, const std::vector<uint8_t>& got, Expect expect) {
    bool ok = true;
    uint32_t bad = 0;
    for (uint32_t i = 0; i < got.size(); ++i) {
        const uint8_t want = expect(i);
        if (got[i] != want) {
            if (bad < 4) std::printf("  %s: byte %u is 0x%02x, expected 0x%02x\n", name, i, got[i], want);
            ok = false;
            ++bad;
        }
    }
    return ok;
}

template <typename Fn>
bool expect_throw(const char* name, Fn fn) {
    try {
        fn();
    } catch (const std::exception& error) {
        std::printf("sequence_copy %-22s refused: %s\n", name, error.what());
        return true;
    }
    std::printf("sequence_copy %-22s NOT refused\n", name);
    return false;
}

// host-visible -> device-local, at offsets that are multiples of 4 but not of 16.
bool test_host_to_device(Device& device) {
    const uint32_t src_off = 12, dst_off = 40, bytes = 4100;
    Buffer hs = source_host(device, kBytes);
    Buffer dd = sentinel_device(device, kBytes);

    device.sequence_begin();
    device.sequence_copy(hs, src_off, dd, dst_off, bytes);
    device.sequence_end();

    std::vector<uint8_t> got(kBytes);
    dd.download(got.data(), kBytes);
    const bool ok = check_bytes("host->device", got, [&](uint32_t i) {
        return (i >= dst_off && i < dst_off + bytes) ? source_byte(src_off + (i - dst_off)) : sentinel_byte(i);
    });
    std::printf("sequence_copy host->device          %u bytes, %u -> %u %s\n", bytes, src_off, dst_off,
                ok ? "PASSED" : "FAILED");
    return ok;
}

// Three copies in one sequence: the second reads the first's destination, the third reads the second's destination.
bool test_device_chain(Device& device) {
    const uint32_t first = 2052, second = 2044;
    Buffer hs = source_host(device, kBytes);
    Buffer a = sentinel_device(device, kBytes);
    Buffer b = sentinel_device(device, kBytes);

    device.sequence_begin();
    device.sequence_copy(hs, 0, a, 0, first);
    device.sequence_copy(a, 8, b, 1024, second);       // source = the first copy's destination, at an offset
    device.sequence_copy(b, 1024, a, 4096, second);    // source = the second copy's destination
    device.sequence_end();

    std::vector<uint8_t> got_a(kBytes), got_b(kBytes);
    a.download(got_a.data(), kBytes);
    b.download(got_b.data(), kBytes);
    const bool ok_a = check_bytes("device->device a", got_a, [&](uint32_t i) {
        if (i < first) return source_byte(i);
        if (i >= 4096 && i < 4096 + second) return source_byte(8 + (i - 4096));
        return sentinel_byte(i);
    });
    const bool ok_b = check_bytes("device->device b", got_b, [&](uint32_t i) {
        if (i >= 1024 && i < 1024 + second) return source_byte(8 + (i - 1024));
        return sentinel_byte(i);
    });
    const bool ok = ok_a && ok_b;
    std::printf("sequence_copy device->device chain  %u + %u + %u bytes, each source an earlier destination %s\n", first,
                second, second, ok ? "PASSED" : "FAILED");
    return ok;
}

// device-local -> host-visible, in the same sequence as the copy that fills the device-local source.
bool test_device_to_host(Device& device) {
    const uint32_t src_off = 100, mid_off = 512, dst_off = 3000, bytes = 1020;
    Buffer hs = source_host(device, kBytes);
    Buffer dd = sentinel_device(device, kBytes);
    Buffer hd = sentinel_host(device, kBytes);

    device.sequence_begin();
    device.sequence_copy(hs, src_off, dd, mid_off, bytes);
    device.sequence_copy(dd, mid_off, hd, dst_off, bytes);
    device.sequence_end();

    std::vector<uint8_t> got(kBytes);
    hd.download(got.data(), kBytes);
    const bool ok = check_bytes("device->host", got, [&](uint32_t i) {
        return (i >= dst_off && i < dst_off + bytes) ? source_byte(src_off + (i - dst_off)) : sentinel_byte(i);
    });
    std::printf("sequence_copy device->host          %u bytes, %u -> %u %s\n", bytes, mid_off, dst_off,
                ok ? "PASSED" : "FAILED");
    return ok;
}

// W3 step 2: the asynchronous pair.  The copy is submitted without a wait, the host spins through work that touches
// neither buffer, the fence is waited, and the destination holds exactly the source bytes (the rest its sentinel).
bool test_async_sequence(Device& device) {
    const uint32_t src_off = 16, dst_off = 64, bytes = 2056;
    Buffer hs = source_host(device, kBytes);
    Buffer dd = sentinel_device(device, kBytes);

    device.sequence_begin();
    device.sequence_copy(hs, src_off, dd, dst_off, bytes);
    device.sequence_end_async();

    volatile uint64_t host_work = 0;
    for (uint32_t i = 0; i < 100000; ++i) host_work += i;

    bool begin_refused = false;
    try {
        device.sequence_begin();
    } catch (const std::exception& error) {
        std::printf("sequence_begin during the flight refused: %s\n", error.what());
        begin_refused = true;
    }
    device.sequence_wait();

    bool wait_refused = false;
    try {
        device.sequence_wait();
    } catch (const std::exception& error) {
        std::printf("sequence_wait with nothing in flight refused: %s\n", error.what());
        wait_refused = true;
    }

    std::vector<uint8_t> got(kBytes);
    dd.download(got.data(), kBytes);
    const bool copied = check_bytes("async sequence", got, [&](uint32_t i) {
        return (i >= dst_off && i < dst_off + bytes) ? source_byte(src_off + (i - dst_off)) : sentinel_byte(i);
    });
    const bool ok = copied && begin_refused && wait_refused;
    std::printf("sequence async end/wait             %u bytes with host work in between %s\n", bytes,
                ok ? "PASSED" : "FAILED");
    return ok;
}

// A copy, then immediately in the same sequence a dispatch that reads the copied bytes.  scale.comp reads `n` floats
// from the binding's start, so the copy lands at byte 16 (word 4) and the dispatch covers words 0..67: the copy's own
// 64 floats are words 4..67, and words 0..3 are four zeros the same dispatch scales.
bool test_copy_then_dispatch(Device& device) {
    const Kernel kernel =
        device.create_kernel(scale_spv, sizeof(scale_spv) / sizeof(uint32_t), 1, sizeof(PushScale));

    std::vector<float> staging(128, -1.0f);   // the 64 source floats sit at word 8 = byte 32
    for (uint32_t i = 8; i < 72; ++i) staging[i] = 1.0f + 0.125f * static_cast<float>(i - 8);
    Buffer hs = device.create_buffer(sizeof(float) * staging.size(), kAny, true);
    hs.upload(staging.data(), sizeof(float) * staging.size());

    std::vector<float> words(kFloatWords, -7.0f);   // the sentinel tail, in floats
    for (uint32_t i = 0; i < 4; ++i) words[i] = 0.0f;
    Buffer fd = device.create_buffer(sizeof(float) * kFloatWords, kAny, false);
    fd.upload(words.data(), sizeof(float) * kFloatWords);

    const uint32_t n = 4 + 64;
    const PushScale push{n, 0.5f};
    device.sequence_begin();
    device.sequence_copy(hs, 32, fd, 16, sizeof(float) * 64);
    device.sequence_dispatch(kernel, {&fd}, &push, sizeof(push), (n + 255) / 256);
    device.sequence_end();

    std::vector<float> got(kFloatWords, 0.0f);
    fd.download(got.data(), sizeof(float) * kFloatWords);
    bool ok = true;
    uint32_t bad = 0;
    for (uint32_t i = 0; i < kFloatWords; ++i) {
        // Words 4..67 are the copy's floats times the dispatch's 0.5, words 0..3 are four zeros times 0.5, and the
        // rest are the sentinel the dispatch never covered.  Every one of those products is exact in binary, so the
        // comparison is bit equality.
        const float want = i < 4 ? 0.0f : (i < n ? staging[8 + (i - 4)] * 0.5f : -7.0f);
        if (got[i] != want) {
            if (bad < 4) std::printf("  copy->dispatch: x[%u] is %.9g, expected %.9g\n", i, got[i], want);
            ok = false;
            ++bad;
        }
    }
    std::printf("sequence_copy then a dispatch       %u floats copied, %u scaled by the kernel %s\n", 64, n,
                ok ? "PASSED" : "FAILED");
    return ok;
}

bool test_errors(Device& device) {
    Buffer hs = source_host(device, kBytes);
    Buffer dd = sentinel_device(device, kBytes);
    bool ok = true;
    ok = expect_throw("no sequence open", [&] { device.sequence_copy(hs, 0, dd, 0, 4); }) && ok;
    device.sequence_begin();
    ok = expect_throw("length not x4", [&] { device.sequence_copy(hs, 0, dd, 0, 6); }) && ok;
    ok = expect_throw("source offset not x4", [&] { device.sequence_copy(hs, 2, dd, 0, 8); }) && ok;
    ok = expect_throw("past the destination's end", [&] { device.sequence_copy(hs, 0, dd, kBytes - 4, 8); }) && ok;
    device.sequence_end();
    // The refusals recorded nothing, so the sequence that follows is still usable.
    device.sequence_begin();
    device.sequence_copy(hs, 0, dd, 0, 16);
    device.sequence_end();
    std::vector<uint8_t> got(kBytes);
    dd.download(got.data(), kBytes);
    const bool usable = check_bytes("after refusals", got, [](uint32_t i) {
        return i < 16 ? source_byte(i) : sentinel_byte(i);
    });
    std::printf("sequence_copy after a refusal       a 16-byte copy still lands %s\n", usable ? "PASSED" : "FAILED");
    return ok && usable;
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
    ok = test_host_to_device(*device) && ok;
    ok = test_device_chain(*device) && ok;
    ok = test_device_to_host(*device) && ok;
    ok = test_async_sequence(*device) && ok;
    ok = test_copy_then_dispatch(*device) && ok;
    ok = test_errors(*device) && ok;

    std::printf("\n%s\n", ok ? "PASSED" : "FAILED");
    return ok ? 0 : 1;
}
