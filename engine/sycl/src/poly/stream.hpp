// sycl/src/poly/stream.hpp - the queue behind the `void* stream` the poly kernel API passes around.
//
// The poly host treats a stream as an opaque handle (kernels.hpp says "void* stream"), and gpu::Stream is exactly
// that: StreamImpl*, whose queue only gpu_runtime.dp.cpp can see.  The kernel layer is the one other place that needs
// it, so this header asks for it by name instead of reaching into the runtime's types.
#pragma once

#include <sycl/sycl.hpp>

#include <cstdio>
#include <cstdlib>

namespace strata::gpu {

/// The queue of `stream`, or the current device's default queue for nullptr.  Never null.
sycl::queue& queue_for(void* stream);

/// With STRATA_SYCL_SYNC=1, waits for the stream and names the kernel if the wait fails: a device lost under a later
/// barrier otherwise says nothing about which launch faulted.
inline void sync_check(void* stream, const char* who) {
    if (const char* v = std::getenv("STRATA_SYCL_SYNC"); !(v && v[0] == '1')) return;
    try {
        queue_for(stream).wait();
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "strata-sycl: %s failed: %s\n", who, e.what());
        throw;
    }
}

}  // namespace strata::gpu
