// sycl/src/poly/stream.hpp - the queue behind the `void* stream` the poly kernel API passes around.
//
// The poly host treats a stream as an opaque handle (kernels.hpp says "void* stream"), and gpu::Stream is exactly
// that: StreamImpl*, whose queue only gpu_runtime.dp.cpp can see.  The kernel layer is the one other place that needs
// it, so this header asks for it by name instead of reaching into the runtime's types.
#pragma once

#include <sycl/sycl.hpp>

#include <cstdio>
#include <cstring>
#include <cstdlib>

namespace strata::gpu {

/// The queue of `stream`, or the current device's default queue for nullptr.  Never null.
sycl::queue& queue_for(void* stream);

/// With STRATA_SYCL_SYNC=1, waits for the stream and names the kernel if the wait fails: a device lost under a later
/// barrier otherwise says nothing about which launch faulted.
inline void sync_check(void* stream, const char* who) {
    // STRATA_SYCL_SYNC: unset or 0 = never; "1" or "all" = after every kernel; a number N >= 2 = every Nth launch (so
    // work still overlaps inside each window of N); anything else = only for the kernel it names.
    const char* v = std::getenv("STRATA_SYCL_SYNC");
    if (!v || v[0] == '0' || v[0] == '\0') return;
    static thread_local long calls = 0;
    if (v[0] >= '1' && v[0] <= '9') {
        const long n = std::atol(v);
        if (n >= 2) {
            if ((++calls % n) != 0) return;
        }
    } else if (!(std::strcmp(v, "all") == 0) && std::strcmp(v, who) != 0) {
        return;
    }
    try {
        queue_for(stream).wait();
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "strata-sycl: %s failed: %s\n", who, e.what());
        throw;
    }
}

}  // namespace strata::gpu
