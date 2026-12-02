// sycl/src/platform/gpu_runtime.dp.cpp - the device runtime of the SYCL build, behind strata/gpu/runtime.hpp.
//
// The shared host files keep calling the CUDA runtime names (sycl/include/sycl_compat/cuda_runtime.h forwards them
// here).  The meaning of every call is the CUDA one, as on Metal:
//   - a device pointer is a USM device allocation, and host_view() answers null for it: a discrete Intel card does not
//     let the CPU read its own VRAM, so the host keeps to explicit copies (platform/memory.cpp already asks);
//   - a Stream is its own in-order queue in one context that holds every selected device, so a stream orders its own
//     work the way CUDA's does, and a copy between two devices is a memcpy on the destination's queue;
//   - an Event wraps a sycl::event and the host time it was recorded at, which is what event_elapsed_ms() reads;
//   - graph capture answers kErrorUnsupported: SYCL has no capture, and Inkling 2 Mini without a draft model returns
//     from guess_block() before the capture, so the host keeps the eager path it already has elsewhere.
//
// Copies take plain malloc'd host pointers as well as USM ones, as CUDA does: a side that is not USM goes through a USM
// host staging buffer.
#include "strata/gpu/runtime.hpp"
#include "poly/stream.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::gpu {

// A stream is its own in-order queue.  It is held by shared_ptr so device_synchronize() can drain a queue that is
// alive at that moment even if another thread destroys the stream while the drain is running.
struct StreamImpl {
    std::shared_ptr<sycl::queue> q;
    int device = 0;
};

struct EventImpl {
    sycl::event ev;
    std::chrono::steady_clock::time_point at;
    int device = 0;   // the device the queue it was recorded on belongs to
    bool recorded = false;
};

struct GraphImpl {
    int unused = 0;
};
struct GraphExecImpl {
    int unused = 0;
};

namespace {

struct Alloc {
    size_t bytes = 0;
    int device = 0;
    sycl::usm::alloc kind = sycl::usm::alloc::unknown;
};

thread_local Error t_last = kSuccess;
void note_failure(Error e);   // defined below, where rt() and error_string() are in scope
Error fail(Error e) {
    t_last = e;
    note_failure(e);
    return e;
}

struct Runtime {
    std::vector<sycl::device> devices;
    std::unique_ptr<sycl::context> context;
    std::vector<std::unique_ptr<sycl::queue>> queues;   // one per device, in order, for the default stream
    std::mutex mu;
    std::mutex streams_mu;                     // the queues streams created, so device_synchronize() drains them too
    std::vector<StreamImpl*> streams;
    std::unordered_map<void*, Alloc> allocs;
    void* staging = nullptr;                              // USM host scratch for non-USM copies
    size_t staging_bytes = 0;
    bool ready = false;
    std::string last_error;
};

Runtime& rt() {
    static Runtime r;
    return r;
}

// The current device is per thread, as cudaSetDevice() is: the engine's worker threads (Engine::workers_, the
// follow loop, and a multi-card read() thread per card) each pick the card their own work belongs to, and a global
// here would send one thread's launches to another thread's card.
thread_local int t_current = 0;

/// t_current, kept inside the devices the runtime found (a thread that never called set_device() gets device 0)
int current_device() {
    const Runtime& r = rt();
    if (t_current < 0 || (size_t) t_current >= r.devices.size()) return 0;
    return t_current;
}

Error ensure() {
    Runtime& r = rt();
    if (r.ready) return kSuccess;
    try {
        r.devices = sycl::device::get_devices(sycl::info::device_type::gpu);
        if (r.devices.empty()) return fail(kErrorUnsupported);
        r.context = std::make_unique<sycl::context>(r.devices);
        for (const sycl::device& d : r.devices) {
            r.queues.emplace_back(std::make_unique<sycl::queue>(*r.context, d, sycl::property::queue::in_order{}));
        }
        r.ready = true;
    } catch (const sycl::exception& e) {
        r.last_error = e.what();
        return fail(kErrorMemoryAllocation);
    }
    return kSuccess;
}

/// the driver's own words, when STRATA_SYCL_VERBOSE=1: a launch that fails says nothing otherwise
void note_failure(Error e) {
    if (const char* v = std::getenv("STRATA_SYCL_VERBOSE"); v && v[0] == '1' && !rt().last_error.empty()) {
        std::fprintf(stderr, "strata-sycl: error %d: %s\n", (int) e, rt().last_error.c_str());
        rt().last_error.clear();
    }
}

sycl::queue& default_queue() {
    Runtime& r = rt();
    return *r.queues[(size_t) current_device() % r.queues.size()];
}

sycl::queue& queue_of(Stream s) {
    ensure();
    return s ? *s->q : default_queue();
}

bool is_usm(const void* p) {
    if (!p) return false;
    Runtime& r = rt();
    return sycl::get_pointer_type(p, *r.context) != sycl::usm::alloc::unknown;
}

// A USM host buffer of at least n bytes, grown as needed.  Caller holds rt().mu.
void* staging_for(size_t n) {
    Runtime& r = rt();
    if (r.staging_bytes >= n) return r.staging;
    if (r.staging) sycl::free(r.staging, *r.context);
    r.staging = sycl::aligned_alloc_host(64, n, *r.context);
    r.staging_bytes = n;
    return r.staging;
}

Error do_copy(void* dst, const void* src, size_t bytes, CopyKind kind, Stream s) {
    (void) kind;   // the direction follows from which side of the copy is on the card; see below
    if (bytes == 0) return kSuccess;
    // a failed allocation upstream leaves a null here; saying so beats a memset/memcpy that faults
    if (!dst || !src) return fail(kErrorInvalidValue);
    if (ensure() != kSuccess) return kErrorUnsupported;
    Runtime& r = rt();
    sycl::queue& q = queue_of(s);
    const bool su = is_usm(src), du = is_usm(dst);
    try {
        if (su && du) {
            q.memcpy(dst, src, bytes);
            return kSuccess;
        }
        if (!su && !du) {
            // neither side is on the card: the CPU can do this itself, and no queue's order matters for it
            std::memcpy(dst, src, bytes);
            return kSuccess;
        }
        // Exactly one side is on the card, so the direction follows from which side that is: kCopyDefault means
        // "whatever the pointers say", which is what cudaMemcpyAsync's callers mean by it.
        std::lock_guard<std::mutex> lock(r.mu);
        void* buf = staging_for(bytes);
        if (!buf) return fail(kErrorMemoryAllocation);
        if (su && !du) {
            q.memcpy(buf, src, bytes);
            q.wait();
            std::memcpy(dst, buf, bytes);
        } else {
            std::memcpy(buf, src, bytes);
            q.memcpy(dst, buf, bytes);
            // the staging buffer is shared: it must not be reused or freed while this copy still reads it, and a
            // caller that returns at once (cudaMemcpyAsync's contract) would do exactly that under the next call
            q.wait();
        }
        return kSuccess;
    } catch (const sycl::exception& e) {
        r.last_error = e.what();
        return fail(kErrorLaunchFailure);
    }
}

// Intel's xe driver blitter times out (a "CAT error", and the device is lost) on a memset of many hundreds of
// megabytes.  A compute kernel that writes eight zeros a work-item, in 256 MiB chunks, does the same job and never
// reaches that limit; the odd tail of a chunk stays on the blitter, where it is a few bytes.
constexpr size_t kMemsetChunk = 256ull << 20;
constexpr size_t kMemsetChunkMin = 64ull << 20;

Error do_memset(void* p, int value, size_t bytes, Stream s) {
    if (bytes == 0) return kSuccess;
    if (!p) return fail(kErrorInvalidValue);
    if (ensure() != kSuccess) return kErrorUnsupported;
    Runtime& r = rt();
    try {
        if (is_usm(p)) {
            sycl::queue& q = queue_of(s);
            if (value == 0 && bytes >= kMemsetChunkMin && ((uintptr_t) p & 7u) == 0) {
                for (size_t off = 0; off < bytes;) {
                    const size_t take = std::min(bytes - off, kMemsetChunk);
                    const size_t words = take / 8;
                    if (words) {
                        uint64_t* w = (uint64_t*) ((char*) p + off);
                        q.parallel_for(sycl::range<1>(words), [w](sycl::id<1> id) { w[id[0]] = 0; });
                    }
                    const size_t tail = take - words * 8;
                    if (tail) q.memset((char*) p + off + words * 8, 0, tail);
                    off += take;
                }
            } else {
                q.memset(p, value, bytes);
            }
        } else {
            std::memset(p, value, bytes);
        }
        return kSuccess;
    } catch (const sycl::exception& e) {
        r.last_error = e.what();
        return fail(kErrorLaunchFailure);
    }
}

}  // namespace

/// the queue behind a stream handle (poly/stream.hpp): the kernel layer launches on it
sycl::queue& queue_for(void* stream) {
    ensure();
    return queue_of(static_cast<Stream>(stream));
}

// ---- caps

void* host_view(const void* p) {
    if (!p) return nullptr;
    if (ensure() != kSuccess) return nullptr;
    Runtime& r = rt();
    std::lock_guard<std::mutex> lock(r.mu);
    auto it = r.allocs.find(const_cast<void*>(p));
    if (it == r.allocs.end()) {
        // not ours: a plain host pointer is already a CPU address
        return is_usm(p) ? nullptr : const_cast<void*>(p);
    }
    return it->second.kind == sycl::usm::alloc::device ? nullptr : const_cast<void*>(p);
}

// ---- errors, devices



Error get_last_error() {
    Error e = t_last;
    t_last = kSuccess;
    return e;
}
Error peek_last_error() { return t_last; }

const char* error_string(Error e) {
    switch (e) {
        case kSuccess: return "success";
        case kNotReady: return "not ready";
        case kErrorInvalidValue: return "invalid value";
        case kErrorMemoryAllocation: return "out of memory";
        case kErrorUnsupported: return "unsupported";
        case kErrorLaunchFailure: return "launch failure";
        case kErrorPeerAccessAlreadyEnabled: return "peer access already enabled";
    }
    return "unknown error";
}

Error get_device(int* dev) {
    if (!dev) return fail(kErrorInvalidValue);
    if (ensure() != kSuccess) return kErrorUnsupported;
    *dev = current_device();
    return kSuccess;
}

Error set_device(int dev) {
    if (ensure() != kSuccess) return kErrorUnsupported;
    Runtime& r = rt();
    if (dev < 0 || (size_t) dev >= r.devices.size()) return fail(kErrorInvalidValue);
    t_current = dev;
    return kSuccess;
}

Error device_count(int* n) {
    if (!n) return fail(kErrorInvalidValue);
    if (ensure() != kSuccess) { *n = 0; return kSuccess; }
    *n = (int) rt().devices.size();
    return kSuccess;
}

Error device_synchronize() {
    if (ensure() != kSuccess) return kErrorUnsupported;
    Runtime& r = rt();
    // cudaDeviceSynchronize drains every stream, and the host leans on that: free_device() and free_host() call it
    // before handing memory back, and a queue left out of it means memory freed under a kernel that still reads it.
    // The streams are copied out under the lock and waited on after it: a queue's wait() can take a long time, and
    // stream_create() on another thread must not be kept out of the runtime for it.
    std::vector<std::shared_ptr<sycl::queue>> streams;
    {
        std::lock_guard<std::mutex> lock(r.streams_mu);
        streams.reserve(r.streams.size());
        for (StreamImpl* s : r.streams)
            if (s && s->q) streams.push_back(s->q);
    }
    try {
        for (auto& q : r.queues) q->wait();
        for (auto& q : streams) q->wait();
        return kSuccess;
    } catch (const sycl::exception& exc) { rt().last_error = exc.what(); return fail(kErrorLaunchFailure); }
}

Error mem_get_info(size_t* free_b, size_t* total_b) {
    if (ensure() != kSuccess) return kErrorUnsupported;
    const sycl::device& d = rt().devices[(size_t) current_device()];
    const size_t total = d.get_info<sycl::info::device::global_mem_size>();
    if (total_b) *total_b = total;
    if (free_b) {
        size_t free_mem = total;
#ifdef SYCL_EXT_INTEL_DEVICE_INFO
        try {
            free_mem = d.get_info<sycl::ext::intel::info::device::free_memory>();
        } catch (const sycl::exception& exc) { rt().last_error = exc.what();
            free_mem = total;
        }
#endif
        *free_b = free_mem;
    }
    return kSuccess;
}

Error get_device_properties(DeviceProp* p, int dev) {
    if (!p) return fail(kErrorInvalidValue);
    if (ensure() != kSuccess) return kErrorUnsupported;
    Runtime& r = rt();
    if (dev < 0 || (size_t) dev >= r.devices.size()) return fail(kErrorInvalidValue);
    const sycl::device& d = r.devices[(size_t) dev];
    std::snprintf(p->name, sizeof(p->name), "%s", d.get_info<sycl::info::device::name>().c_str());
    p->totalGlobalMem = d.get_info<sycl::info::device::global_mem_size>();
    p->multiProcessorCount = (int) d.get_info<sycl::info::device::max_compute_units>();
    const auto sg = d.get_info<sycl::info::device::sub_group_sizes>();
    p->warpSize = sg.empty() ? 16 : (int) *std::max_element(sg.begin(), sg.end());
    p->integrated = d.get_info<sycl::info::device::host_unified_memory>() ? 1 : 0;
    // Intel's driver reports one "compute capability"; the number itself is not a CUDA one and nothing in poly reads it
    p->major = 1;
    p->minor = 0;
    return kSuccess;
}

Error device_integrated(int* v, int dev) {
    DeviceProp p;
    if (get_device_properties(&p, dev) != kSuccess) return kErrorUnsupported;
    if (v) *v = p.integrated;
    return kSuccess;
}

Error device_sm_count(int* v, int dev) {
    DeviceProp p;
    if (get_device_properties(&p, dev) != kSuccess) return kErrorUnsupported;
    if (v) *v = p.multiProcessorCount;
    return kSuccess;
}

Error device_clock_khz(int* v, int dev) {
    if (ensure() != kSuccess) return kErrorUnsupported;
    Runtime& r = rt();
    if (dev < 0 || (size_t) dev >= r.devices.size()) return fail(kErrorInvalidValue);
    if (v) *v = (int) r.devices[(size_t) dev].get_info<sycl::info::device::max_clock_frequency>();
    return kSuccess;
}

Error runtime_version(int* v) {
    // oneAPI's runtime has no CUDA-style version; answer 0, as an unknown one
    if (v) *v = 0;
    return kSuccess;
}

Error device_can_access_peer(int* v, int dev, int peer) {
    if (ensure() != kSuccess) return kErrorUnsupported;
    const int n = (int) rt().devices.size();
    if (v) *v = (dev >= 0 && peer >= 0 && dev < n && peer < n && dev != peer) ? 1 : 0;
    return kSuccess;
}

Error device_enable_peer_access(int peer, unsigned) {
    if (ensure() != kSuccess) return kErrorUnsupported;
    const int n = (int) rt().devices.size();
    if (peer < 0 || peer >= n) return fail(kErrorInvalidValue);
    return kSuccess;   // every device is already in one context: the copies work
}

// ---- memory

Error malloc_device_raw(void** p, size_t bytes) {
    if (!p) return fail(kErrorInvalidValue);
    *p = nullptr;
    if (ensure() != kSuccess) return kErrorUnsupported;
    Runtime& r = rt();
    try {
        const int dev = current_device();
        void* ptr = sycl::aligned_alloc_device(64, bytes ? bytes : 1, *r.queues[(size_t) dev]);
        std::lock_guard<std::mutex> lock(r.mu);
        r.allocs[ptr] = Alloc{bytes, dev, sycl::usm::alloc::device};
        *p = ptr;
        return kSuccess;
    } catch (const sycl::exception& e) {
        r.last_error = e.what();
        return fail(kErrorMemoryAllocation);
    }
}

Error free_device(void* p) {
    if (!p) return kSuccess;
    if (ensure() != kSuccess) return kErrorUnsupported;
    Runtime& r = rt();
    // cudaFree synchronises the device before it returns, and the host relies on that: it frees buffers right after
    // launching the kernels that read them.  sycl::free does not wait, so the memory would be reused while a queued
    // kernel still reads it - which is what lost the device at the router.
    device_synchronize();
    std::lock_guard<std::mutex> lock(r.mu);
    auto it = r.allocs.find(p);
    if (it == r.allocs.end()) return fail(kErrorInvalidValue);
    r.allocs.erase(it);
    sycl::free(p, *r.context);
    return kSuccess;
}

Error host_alloc_raw(void** p, size_t bytes, unsigned) {
    if (!p) return fail(kErrorInvalidValue);
    *p = nullptr;
    if (ensure() != kSuccess) return kErrorUnsupported;
    Runtime& r = rt();
    try {
        void* ptr = sycl::aligned_alloc_host(64, bytes ? bytes : 1, *r.context);
        std::lock_guard<std::mutex> lock(r.mu);
        r.allocs[ptr] = Alloc{bytes, current_device(), sycl::usm::alloc::host};
        *p = ptr;
        return kSuccess;
    } catch (const sycl::exception& e) {
        r.last_error = e.what();
        return fail(kErrorMemoryAllocation);
    }
}

Error free_host(void* p) {
    if (!p) return kSuccess;
    if (ensure() != kSuccess) return kErrorUnsupported;
    Runtime& r = rt();
    device_synchronize();
    std::lock_guard<std::mutex> lock(r.mu);
    auto it = r.allocs.find(p);
    if (it == r.allocs.end()) return fail(kErrorInvalidValue);
    r.allocs.erase(it);
    sycl::free(p, *r.context);
    return kSuccess;
}

Error host_device_pointer_raw(void** dev, void* host) {
    if (!dev || !host) return fail(kErrorInvalidValue);
    if (ensure() != kSuccess) return kErrorUnsupported;
    Runtime& r = rt();
    {
        std::lock_guard<std::mutex> lock(r.mu);
        auto it = r.allocs.find(host);
        if (it == r.allocs.end() || it->second.kind != sycl::usm::alloc::host) {
            *dev = nullptr;
            return fail(kErrorUnsupported);
        }
    }
    *dev = host;   // USM host memory has one address on both sides
    return kSuccess;
}

Error host_register(void*, size_t, unsigned) { return kSuccess; }
Error host_unregister(void*) { return kSuccess; }

Error memset_device(void* p, int value, size_t bytes) { return do_memset(p, value, bytes, nullptr); }
Error memset_async(void* p, int value, size_t bytes, Stream s) { return do_memset(p, value, bytes, s); }

Error memcpy_sync(void* dst, const void* src, size_t bytes, CopyKind k) {
    // A synchronous copy waits for the card, and in CUDA it gets that for free: the legacy default stream it runs on
    // is ordered against the device's other work.  SYCL queues carry no such relation to each other, so a copy on the
    // default queue reads a buffer a user stream has queued writes to and has not run yet.  Draining first is what
    // cudaMemcpy means; cudaMemcpy2D() in sycl_compat/cuda_runtime.h pre-drains for the same reason.
    const Error pre = device_synchronize();
    if (pre != kSuccess) return pre;
    const Error e = do_copy(dst, src, bytes, k, nullptr);
    if (e != kSuccess) return e;
    return device_synchronize();
}

Error memcpy_async(void* dst, const void* src, size_t bytes, CopyKind k, Stream s) {
    return do_copy(dst, src, bytes, k, s);
}

Error memcpy_2d_async(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height, CopyKind,
                      Stream s) {
    if (ensure() != kSuccess) return kErrorUnsupported;
    if (!is_usm(src) || !is_usm(dst)) {
        // row by row through the same path memcpy_async uses
        for (size_t y = 0; y < height; ++y) {
            const Error e = do_copy((char*) dst + y * dpitch, (const char*) src + y * spitch, width, kDeviceToDevice, s);
            if (e != kSuccess) return e;
        }
        return kSuccess;
    }
    for (size_t y = 0; y < height; ++y) {
        const Error e = do_copy((char*) dst + y * dpitch, (const char*) src + y * spitch, width, kDeviceToDevice, s);
        if (e != kSuccess) return e;
    }
    return kSuccess;
}

Error memcpy_peer_async(void* dst, int dst_dev, const void* src, int src_dev, size_t bytes, Stream s) {
    if (bytes == 0) return kSuccess;
    if (!dst || !src) return fail(kErrorInvalidValue);
    if (ensure() != kSuccess) return kErrorUnsupported;
    Runtime& r = rt();
    const int n = (int) r.devices.size();
    if (dst_dev < 0 || src_dev < 0 || dst_dev >= n || src_dev >= n) return fail(kErrorInvalidValue);
    try {
        // every device shares one context, so the destination's queue can read the source pointer.  With a stream
        // the copy goes on it, as cudaMemcpyPeerAsync does: on the default queue it would jump the stream's own
        // work, and a caller that writes the source on that stream has not finished writing it.
        if (s) queue_of(s).memcpy(dst, src, bytes);
        else r.queues[(size_t) dst_dev]->memcpy(dst, src, bytes);
        return kSuccess;
    } catch (const sycl::exception& exc) { r.last_error = exc.what(); return fail(kErrorLaunchFailure); }
}

// ---- streams, events

Error stream_create(Stream* s, unsigned) {
    if (!s) return fail(kErrorInvalidValue);
    *s = nullptr;
    if (ensure() != kSuccess) return kErrorUnsupported;
    Runtime& r = rt();
    try {
        const int dev = current_device();
        auto q = std::make_shared<sycl::queue>(*r.context, r.devices[(size_t) dev], sycl::property::queue::in_order{});
        auto* impl = new StreamImpl{q, dev};
        {
            std::lock_guard<std::mutex> lock(r.streams_mu);
            r.streams.push_back(impl);
        }
        *s = impl;
        return kSuccess;
    } catch (const sycl::exception& exc) { rt().last_error = exc.what(); return fail(kErrorMemoryAllocation); }
}

Error stream_destroy(Stream s) {
    if (!s) return kSuccess;
    try {
        s->q->wait();
    } catch (const sycl::exception& exc) { rt().last_error = exc.what();
    }
    {
        std::lock_guard<std::mutex> lock(rt().streams_mu);
        auto& v = rt().streams;
        v.erase(std::remove(v.begin(), v.end(), s), v.end());
    }
    delete s;
    return kSuccess;
}

Error stream_synchronize(Stream s) {
    if (ensure() != kSuccess) return kErrorUnsupported;
    try {
        queue_of(s).wait();
        return kSuccess;
    } catch (const sycl::exception& exc) { rt().last_error = exc.what(); return fail(kErrorLaunchFailure); }
}

Error stream_query(Stream s) {
    if (ensure() != kSuccess) return kErrorUnsupported;
    try {
        queue_of(s).wait();   // no portable "is it done" without an event to ask
        return kSuccess;
    } catch (const sycl::exception& exc) { rt().last_error = exc.what(); return fail(kErrorLaunchFailure); }
}

Error stream_wait_event(Stream s, Event e, unsigned) {
    if (ensure() != kSuccess) return kErrorUnsupported;
    if (!e || !e->recorded) return kSuccess;
    Runtime& r = rt();
    try {
        // cudaStreamWaitEvent orders the stream's next work after the event and leaves the host alone.  A barrier
        // with the event as its dependency is exactly that, so a fork/join on one card costs no host time.  Where
        // the driver will not take one - a dependency across two devices is the case - fall back to the host wait,
        // which is the same order at the cost of the overlap.
        queue_of(s).ext_oneapi_submit_barrier({e->ev});
        return kSuccess;
    } catch (const sycl::exception& exc) {
        char note[256];
        std::snprintf(note, sizeof(note), "barrier on the event of device %d refused on device %d: %s", e->device,
                      s ? s->device : current_device(), exc.what());
        r.last_error = note;
    }
    try {
        e->ev.wait();
        return kSuccess;
    } catch (const sycl::exception& exc) { r.last_error = exc.what(); return fail(kErrorLaunchFailure); }
}

Error launch_host_func(Stream s, HostFn fn, void* arg) {
    if (!fn) return fail(kErrorInvalidValue);
    if (ensure() != kSuccess) return kErrorUnsupported;
    try {
        queue_of(s).submit([&](sycl::handler& h) { h.host_task([fn, arg] { fn(arg); }); });
        return kSuccess;
    } catch (const sycl::exception& exc) { rt().last_error = exc.what(); return fail(kErrorLaunchFailure); }
}

Error event_create(Event* e, unsigned) {
    if (!e) return fail(kErrorInvalidValue);
    *e = new EventImpl{};
    return kSuccess;
}

Error event_destroy(Event e) {
    delete e;
    return kSuccess;
}

Error event_record(Event e, Stream s) {
    if (!e) return fail(kErrorInvalidValue);
    if (ensure() != kSuccess) return kErrorUnsupported;
    try {
        sycl::queue& q = queue_of(s);
        // a barrier is complete once the work submitted before it on this queue is
        e->at = std::chrono::steady_clock::now();
        e->device = s ? s->device : current_device();
        e->ev = q.ext_oneapi_submit_barrier();
        e->recorded = true;
        return kSuccess;
    } catch (const sycl::exception& exc) { rt().last_error = exc.what(); return fail(kErrorLaunchFailure); }
}

Error event_query(Event e) {
    if (!e || !e->recorded) return kNotReady;
    try {
        const auto st = e->ev.get_info<sycl::info::event::command_execution_status>();
        return st == sycl::info::event_command_status::complete ? kSuccess : kNotReady;
    } catch (const sycl::exception& exc) { rt().last_error = exc.what(); return fail(kErrorLaunchFailure); }
}

Error event_synchronize(Event e) {
    if (!e || !e->recorded) return kSuccess;
    try {
        e->ev.wait();
        return kSuccess;
    } catch (const sycl::exception& exc) { rt().last_error = exc.what(); return fail(kErrorLaunchFailure); }
}

Error event_elapsed_ms(float* ms, Event a, Event b) {
    if (!ms) return fail(kErrorInvalidValue);
    if (!a || !b || !a->recorded || !b->recorded) return fail(kErrorInvalidValue);
    const std::chrono::duration<float, std::milli> d = b->at - a->at;
    *ms = d.count();
    return kSuccess;
}

// ---- graphs (no SYCL capture; see the header)

Error begin_capture(Stream) { return fail(kErrorUnsupported); }

Error end_capture(Stream s, Graph* g) {
    if (g) *g = nullptr;
    if (s) {
        // the caller may have submitted work between begin_capture() failing and this call
        try {
            s->q->wait();
        } catch (const sycl::exception& exc) { rt().last_error = exc.what();
        }
    }
    return fail(kErrorUnsupported);
}

Error graph_node_count(Graph, size_t* n) {
    if (n) *n = 0;
    return fail(kErrorUnsupported);
}
Error graph_instantiate(GraphExec* x, Graph) {
    if (x) *x = nullptr;
    return fail(kErrorUnsupported);
}
Error graph_launch(GraphExec, Stream) { return fail(kErrorUnsupported); }
Error graph_upload(GraphExec, Stream) { return fail(kErrorUnsupported); }
Error graph_destroy(Graph g) {
    delete g;
    return kSuccess;
}
Error graph_exec_destroy(GraphExec x) {
    delete x;
    return kSuccess;
}

}  // namespace strata::gpu
