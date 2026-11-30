// runtime.hpp - the small Vulkan compute layer of PolyStrata's Vulkan engine port.
//
// This is the foundation of engine/vulkan/: one compute queue, buffers with device-local or host-visible
// memory, compute pipelines built from SPIR-V, and a dispatch that waits for its result.  It is deliberately
// free of VMA, shaderc and any other dependency: the Vulkan loader and glslc at build time are enough, so the
// port can be built on a PC that has only the driver and the Vulkan development files.
//
// Every call is synchronous: a dispatch submits its command buffer and waits.  That is the shape the engine's
// decode path needs (one token's work is a short chain of launches), and it keeps the error handling in one
// place.  A later milestone adds streams and CUDA-graph-like replay without changing this interface.
#pragma once

#include <vulkan/vulkan.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::vk {

// A Vulkan result as its name ("VK_ERROR_OUT_OF_DEVICE_MEMORY") for error messages.
const char* result_name(VkResult result);

// vkAllocateMemory returned VK_ERROR_OUT_OF_DEVICE_MEMORY.  Its own type, still a runtime_error, so a caller that can
// do with less memory (the expert cache) can tell it apart from every other Vulkan failure and retry smaller.
class DeviceMemoryError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class Device;

// A Vulkan buffer.  It owns its VkBuffer and its memory; the Device must outlive it.
class Buffer {
public:
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    Buffer(Buffer&& other) noexcept;
    Buffer& operator=(Buffer&& other) noexcept;
    ~Buffer();

    VkBuffer handle() const { return buffer_; }
    VkDeviceSize size() const { return size_; }
    bool host_visible() const { return host_visible_; }

    // Copy bytes in.  A host-visible buffer is written directly; a device-local one goes through a staging
    // buffer and a transfer command that is waited for.
    void upload(const void* data, VkDeviceSize bytes, VkDeviceSize offset = 0);
    void download(void* dst, VkDeviceSize bytes, VkDeviceSize offset = 0) const;

    // The persistent mapping of a host-visible buffer, nullptr otherwise.
    void* mapped() const { return mapped_; }

private:
    friend class Device;
    void destroy();

    Device* device_ = nullptr;
    VkBuffer buffer_ = VK_NULL_HANDLE;
    VkDeviceMemory memory_ = VK_NULL_HANDLE;
    VkDeviceSize size_ = 0;
    bool host_visible_ = false;
    void* mapped_ = nullptr;
};

// A compute pipeline and its descriptor set.  All bindings are storage buffers, in declaration order.
class Kernel {
public:
    Kernel() = default;
    Kernel(const Kernel&) = delete;
    Kernel& operator=(const Kernel&) = delete;
    Kernel(Kernel&& other) noexcept;
    Kernel& operator=(Kernel&& other) noexcept;
    ~Kernel();

    VkPipeline handle() const { return pipeline_; }
    uint32_t bindings() const { return bindings_; }

private:
    friend class Device;
    void destroy();

    Device* device_ = nullptr;
    VkShaderModule module_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout set_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout layout_ = VK_NULL_HANDLE;
    VkPipeline pipeline_ = VK_NULL_HANDLE;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    VkDescriptorSet set_ = VK_NULL_HANDLE;
    uint32_t bindings_ = 0;
};

// One Vulkan device: instance, physical device, compute queue, command buffer and query pool.
class Device {
public:
    // Create the device for physical device `index`, or pick one when index < 0 (a discrete GPU first, then the
    // one with the most device-local memory).  Throws std::runtime_error with the reason on failure.
    static std::unique_ptr<Device> create(int index = -1);
    ~Device();

    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;

    VkDevice handle() const { return device_; }
    VkPhysicalDevice physical() const { return physical_; }
    VkQueue queue() const { return queue_; }
    uint32_t queue_family() const { return queue_family_; }
    const VkPhysicalDeviceProperties& properties() const { return properties_; }
    const std::string& name() const { return name_; }
    uint32_t api_version() const { return properties_.apiVersion; }
    VkDeviceSize device_local_bytes() const { return device_local_bytes_; }
    // The device's subgroup operations (VK_SUBGROUP_FEATURE_*_BIT); the attention kernel needs arithmetic.
    VkSubgroupFeatureFlags subgroup_operations() const { return subgroup_operations_; }
    uint32_t subgroup_size() const { return subgroup_size_; }

    // `usage` gets VK_BUFFER_USAGE_TRANSFER_SRC_BIT and VK_BUFFER_USAGE_TRANSFER_DST_BIT added, so every buffer
    // can be filled and read back.
    Buffer create_buffer(VkDeviceSize bytes, VkBufferUsageFlags usage, bool host_visible);
    // `spec_values[i]` becomes SPIR-V specialization constant i (see the shaders' constant_id declarations).
    Kernel create_kernel(const uint32_t* spirv, size_t words, uint32_t bindings, uint32_t push_bytes,
                         const std::vector<uint32_t>& spec_values = {});

    // Run one dispatch and wait.  `groups` is the number of workgroups on each axis.
    void dispatch(const Kernel& kernel, const std::vector<const Buffer*>& buffers, const void* push, uint32_t push_bytes,
                  uint32_t groups_x, uint32_t groups_y = 1, uint32_t groups_z = 1);

    // Record `repeat` dispatches, separated by a barrier, and wait once.  Returns the GPU time between the first
    // and the last dispatch in milliseconds, or -1 when the device has no compute timestamps.
    double dispatch_repeat(const Kernel& kernel, const std::vector<const Buffer*>& buffers, const void* push,
                           uint32_t push_bytes, uint32_t groups_x, uint32_t groups_y, uint32_t groups_z,
                           uint32_t repeat);

    // Many dispatches in one submission: begin, record as many as belong together, end and wait.  A layer's graph
    // is one sequence: `dispatch` submits and waits every call, which costs about as much as a small kernel.
    //
    // `sequence_end_async` ends and submits without waiting, so the host can do work while the device runs the
    // sequence; `sequence_wait` waits for that submission's fence and releases the sequence's descriptor sets.  The
    // pair is the same submission `sequence_end` makes, with the wait left to the caller; it is still one submission
    // in flight at a time (the command buffer, its fence and its sets are reused), so a caller must not begin another
    // sequence, dispatch or download before `sequence_wait`.  The default path is unchanged: `sequence_end` is
    // `sequence_end_async` followed by `sequence_wait`, with no extra Vulkan call.
    void sequence_begin();
    void sequence_dispatch(const Kernel& kernel, const std::vector<const Buffer*>& buffers, const void* push,
                           uint32_t push_bytes, uint32_t groups_x, uint32_t groups_y = 1, uint32_t groups_z = 1);
    // One buffer-to-buffer copy recorded inside an open sequence (throws when none is open, as sequence_dispatch
    // does), followed by the same full barrier the dispatches use.  That barrier's source mask covers a transfer's
    // write and its destination mask covers a later copy's read and a later dispatch's read, so a copy is ordered
    // against the copies and dispatches after it in the sequence: a later copy may use an earlier copy's destination
    // as its source, and a dispatch may read what a copy just wrote.  Works for host-visible -> device-local,
    // device-local -> host-visible and device-local -> device-local, and allocates and submits nothing: the caller
    // fills the source (a host-visible staging buffer's mapping) before sequence_begin, and the whole sequence is one
    // submission at sequence_end.  Offsets and the length are in bytes and, as Vulkan requires of VkBufferCopy, must
    // each be a multiple of 4.
    void sequence_copy(const Buffer& src, VkDeviceSize src_offset, const Buffer& dst, VkDeviceSize dst_offset,
                       VkDeviceSize bytes);
    void sequence_end();
    void sequence_end_async();
    void sequence_wait();

private:
    friend class Buffer;
    Device() = default;
    void init(int index);
    void destroy();

    VkCommandBuffer begin_once();
    void submit_and_wait(VkCommandBuffer cmd);
    uint32_t find_memory_type(uint32_t type_bits, VkMemoryPropertyFlags wanted) const;
    void create_buffer(Buffer& out, VkDeviceSize bytes, VkBufferUsageFlags usage, bool host_visible);
    void record_dispatch(VkCommandBuffer cmd, const Kernel& kernel, const std::vector<const Buffer*>& buffers,
                         const void* push, uint32_t push_bytes, uint32_t groups_x, uint32_t groups_y,
                         uint32_t groups_z, VkDescriptorSet set = VK_NULL_HANDLE);

    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice physical_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    uint32_t queue_family_ = 0;
    VkPhysicalDeviceProperties properties_{};
    VkPhysicalDeviceMemoryProperties memory_properties_{};
    VkCommandPool command_pool_ = VK_NULL_HANDLE;
    VkCommandBuffer command_buffer_ = VK_NULL_HANDLE;
    bool sequence_open_ = false;
    // True between `sequence_end_async` and `sequence_wait`: the command buffer, its fence and the sequence's
    // descriptor sets are in use by the device, so nothing may reset or reuse them until the fence has been waited.
    bool sequence_in_flight_ = false;
    // A kernel has one descriptor set, so a sequence that runs the same kernel twice over different buffers needs a
    // fresh set per dispatch; these are allocated from this pool and freed when the sequence's work is done.
    VkDescriptorPool sequence_pool_ = VK_NULL_HANDLE;
    std::vector<VkDescriptorSet> sequence_sets_;
    VkFence fence_ = VK_NULL_HANDLE;
    VkQueryPool timestamps_ = VK_NULL_HANDLE;
    VkDeviceSize device_local_bytes_ = 0;
    VkSubgroupFeatureFlags subgroup_operations_ = 0;
    uint32_t subgroup_size_ = 0;
    std::string name_;
};

}  // namespace strata::vk
