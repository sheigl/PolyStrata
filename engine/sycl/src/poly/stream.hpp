// sycl/src/poly/stream.hpp - the queue behind the `void* stream` the poly kernel API passes around.
//
// The poly host treats a stream as an opaque handle (kernels.hpp says "void* stream"), and gpu::Stream is exactly
// that: StreamImpl*, whose queue only gpu_runtime.dp.cpp can see.  The kernel layer is the one other place that needs
// it, so this header asks for it by name instead of reaching into the runtime's types.
#pragma once

#include <sycl/sycl.hpp>

namespace strata::gpu {

/// The queue of `stream`, or the current device's default queue for nullptr.  Never null.
sycl::queue& queue_for(void* stream);

}  // namespace strata::gpu
