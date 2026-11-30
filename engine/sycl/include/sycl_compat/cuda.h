// sycl/include/sycl_compat/cuda.h - the CUDA driver names the shared host files use, on SYCL.
//
// engine.cpp and inkling2.cpp include <cuda.h> for the driver's virtual-memory calls: engine.cpp asks
// CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED first and keeps to its own reservations when the answer is
// no.  Level Zero has no VMM, so this header answers no and every reservation call reports itself unsupported; the
// engine then takes the path it already has for a card without VMM (core/vmm.cpp is the port's stub for the same
// reason).
//
// Without this file the include resolved to the system CUDA driver header, whose declarations made the link ask for
// libcuda.  This one comes first on the SYCL build's include path; the CUDA and HIP builds never see it.
#pragma once

#include <cstddef>
#include <cstdint>

using CUresult = int;
using CUdevice = int;
using CUdeviceptr = unsigned long long;
using CUmemGenericAllocationHandle = unsigned long long;

inline constexpr CUresult CUDA_SUCCESS = 0;
inline constexpr CUresult CUDA_ERROR_INVALID_VALUE = 1;
inline constexpr CUresult CUDA_ERROR_OUT_OF_MEMORY = 2;
inline constexpr CUresult CUDA_ERROR_NOT_SUPPORTED = 801;

enum CUmemLocationType { CU_MEM_LOCATION_TYPE_INVALID = 0, CU_MEM_LOCATION_TYPE_DEVICE = 1 };
enum CUmemAllocationType { CU_MEM_ALLOCATION_TYPE_INVALID = 0, CU_MEM_ALLOCATION_TYPE_PINNED = 1 };
enum CUmemAllocationHandleType {
    CU_MEM_HANDLE_TYPE_NONE = 0,
    CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR = 1,
    CU_MEM_HANDLE_TYPE_WIN32 = 2,
};
enum CUmemAccess_flags {
    CU_MEM_ACCESS_FLAGS_PROT_NONE = 0,
    CU_MEM_ACCESS_FLAGS_PROT_READ = 1,
    CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 3,
};
enum CUmemAllocationGranularity_flags {
    CU_MEM_ALLOC_GRANULARITY_MINIMUM = 0,
    CU_MEM_ALLOC_GRANULARITY_RECOMMENDED = 1,
};
enum CUdevice_attribute {
    CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED = 102,
    CU_DEVICE_ATTRIBUTE_VIRTUAL_ADDRESS_MANAGEMENT_SUPPORTED = 102,
};

struct CUmemLocation {
    CUmemLocationType type;
    int id;
};
struct CUmemAllocationProp {
    CUmemAllocationType type;
    CUmemLocation location;
    CUmemAllocationHandleType requestedHandleTypes;
    void* win32HandleMetaData;
    struct {
        unsigned char compressionType;
        unsigned char gpuDirectRDMACapable;
        unsigned short usage;
        unsigned char reserved[4];
    } allocFlags;
};
struct CUmemAccessDesc {
    CUmemLocation location;
    CUmemAccess_flags flags;
};

// No VMM on Level Zero: the engine reads this as "keep to your own reservations".
inline CUresult cuDeviceGetAttribute(int* value, CUdevice_attribute attr, CUdevice dev) {
    (void) attr;
    (void) dev;
    if (value) *value = 0;
    return CUDA_SUCCESS;
}

inline CUresult cuDeviceGet(CUdevice* dev, int ordinal) {
    if (dev) *dev = ordinal;
    return CUDA_SUCCESS;
}

inline CUresult cuGetErrorString(CUresult err, const char** out) {
    if (out) *out = err == CUDA_SUCCESS ? "no error" : "unsupported on Level Zero";
    return CUDA_SUCCESS;
}

inline CUresult cuMemGetAllocationGranularity(size_t* granularity, const CUmemAllocationProp* prop,
                                             CUmemAllocationGranularity_flags option) {
    (void) prop;
    (void) option;
    if (granularity) *granularity = 2u << 20;   // 2 MiB: a page of the card, so a caller that keeps to it stays aligned
    return CUDA_SUCCESS;
}

inline CUresult cuMemAddressReserve(CUdeviceptr* ptr, size_t size, size_t alignment, CUdeviceptr addr, unsigned long long) {
    (void) size;
    (void) alignment;
    (void) addr;
    if (ptr) *ptr = 0;
    return CUDA_ERROR_NOT_SUPPORTED;
}
inline CUresult cuMemAddressFree(CUdeviceptr ptr, size_t size) {
    (void) ptr;
    (void) size;
    return CUDA_ERROR_NOT_SUPPORTED;
}
inline CUresult cuMemCreate(CUmemGenericAllocationHandle* handle, size_t size, const CUmemAllocationProp* prop,
                            unsigned long long flags) {
    (void) size;
    (void) prop;
    (void) flags;
    if (handle) *handle = 0;
    return CUDA_ERROR_NOT_SUPPORTED;
}
inline CUresult cuMemRelease(CUmemGenericAllocationHandle handle) {
    (void) handle;
    return CUDA_ERROR_NOT_SUPPORTED;
}
inline CUresult cuMemMap(CUdeviceptr ptr, size_t size, size_t offset, CUmemGenericAllocationHandle handle,
                         unsigned long long flags) {
    (void) ptr;
    (void) size;
    (void) offset;
    (void) handle;
    (void) flags;
    return CUDA_ERROR_NOT_SUPPORTED;
}
inline CUresult cuMemUnmap(CUdeviceptr ptr, size_t size) {
    (void) ptr;
    (void) size;
    return CUDA_ERROR_NOT_SUPPORTED;
}
inline CUresult cuMemSetAccess(CUdeviceptr ptr, size_t size, const CUmemAccessDesc* desc, size_t count) {
    (void) ptr;
    (void) size;
    (void) desc;
    (void) count;
    return CUDA_ERROR_NOT_SUPPORTED;
}
