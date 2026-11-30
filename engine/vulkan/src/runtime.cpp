// runtime.cpp - see runtime.hpp.
#include "runtime.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace strata::vk {
namespace {

void check(VkResult result, const char* what) {
    if (result == VK_ERROR_OUT_OF_DEVICE_MEMORY) {
        throw DeviceMemoryError(std::string(what) + ": " + result_name(result));
    }
    if (result != VK_SUCCESS) {
        throw std::runtime_error(std::string(what) + ": " + result_name(result));
    }
}

// A sequence records its dispatches with one fresh descriptor set each (a kernel's own set would be overwritten by
// the next dispatch recorded with it) and frees them all at sequence_end.  Gemma 4's batched prefill records 3n+17
// sets in layer 0's dense sequence - n embedding rows, qk_rope and attention for each of the n tokens, and the
// layer's fixed projections - so a 256-row chunk, the declared capacity (kBatchRowsMax), records 785 sets (measured
// on the RX 580) and 3,636 storage buffers; every other layer's sequence records about 2n+17.  The pool used to hold
// 512 sets, which is n <= 165 for that layer (3*165+17 = 512), so a chunk of 166 rows or more failed with
// VK_ERROR_OUT_OF_POOL_MEMORY.  2048 sets hold two such layers (785 + 529) if a later graph records one sequence
// across more than a layer, and the descriptors are the second ceiling: 3,636 of 8,192 at 256 rows, about 6,760 for
// two layers, and the rope dispatch's eight bindings a token are what makes 8,192 the tighter of the two limits.
constexpr uint32_t kSequenceSets = 2048;
constexpr uint32_t kSequenceDescriptors = 8192;

void full_barrier(VkCommandBuffer cmd) {
    VkMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT |
                            VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &barrier,
                         0, nullptr, 0, nullptr);
}

bool has_compute(VkPhysicalDevice device, uint32_t* family) {
    uint32_t count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(device, &count, nullptr);
    std::vector<VkQueueFamilyProperties> families(count);
    vkGetPhysicalDeviceQueueFamilyProperties(device, &count, families.data());
    for (uint32_t i = 0; i < count; ++i) {
        if (families[i].queueCount > 0 && (families[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0) {
            *family = i;
            return true;
        }
    }
    return false;
}

}  // namespace

const char* result_name(VkResult result) {
    switch (result) {
        case VK_SUCCESS: return "VK_SUCCESS";
        case VK_NOT_READY: return "VK_NOT_READY";
        case VK_TIMEOUT: return "VK_TIMEOUT";
        case VK_EVENT_SET: return "VK_EVENT_SET";
        case VK_EVENT_RESET: return "VK_EVENT_RESET";
        case VK_INCOMPLETE: return "VK_INCOMPLETE";
        case VK_ERROR_OUT_OF_HOST_MEMORY: return "VK_ERROR_OUT_OF_HOST_MEMORY";
        case VK_ERROR_OUT_OF_DEVICE_MEMORY: return "VK_ERROR_OUT_OF_DEVICE_MEMORY";
        case VK_ERROR_INITIALIZATION_FAILED: return "VK_ERROR_INITIALIZATION_FAILED";
        case VK_ERROR_DEVICE_LOST: return "VK_ERROR_DEVICE_LOST";
        case VK_ERROR_MEMORY_MAP_FAILED: return "VK_ERROR_MEMORY_MAP_FAILED";
        case VK_ERROR_LAYER_NOT_PRESENT: return "VK_ERROR_LAYER_NOT_PRESENT";
        case VK_ERROR_EXTENSION_NOT_PRESENT: return "VK_ERROR_EXTENSION_NOT_PRESENT";
        case VK_ERROR_FEATURE_NOT_PRESENT: return "VK_ERROR_FEATURE_NOT_PRESENT";
        case VK_ERROR_INCOMPATIBLE_DRIVER: return "VK_ERROR_INCOMPATIBLE_DRIVER";
        case VK_ERROR_TOO_MANY_OBJECTS: return "VK_ERROR_TOO_MANY_OBJECTS";
        case VK_ERROR_FORMAT_NOT_SUPPORTED: return "VK_ERROR_FORMAT_NOT_SUPPORTED";
        case VK_ERROR_FRAGMENTED_POOL: return "VK_ERROR_FRAGMENTED_POOL";
        case VK_ERROR_UNKNOWN: return "VK_ERROR_UNKNOWN";
        case VK_ERROR_OUT_OF_POOL_MEMORY: return "VK_ERROR_OUT_OF_POOL_MEMORY";
        case VK_ERROR_INVALID_EXTERNAL_HANDLE: return "VK_ERROR_INVALID_EXTERNAL_HANDLE";
        case VK_ERROR_FRAGMENTATION: return "VK_ERROR_FRAGMENTATION";
        case VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS: return "VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS";
        case VK_ERROR_SURFACE_LOST_KHR: return "VK_ERROR_SURFACE_LOST_KHR";
        case VK_ERROR_NATIVE_WINDOW_IN_USE_KHR: return "VK_ERROR_NATIVE_WINDOW_IN_USE_KHR";
        case VK_SUBOPTIMAL_KHR: return "VK_SUBOPTIMAL_KHR";
        case VK_ERROR_OUT_OF_DATE_KHR: return "VK_ERROR_OUT_OF_DATE_KHR";
        case VK_ERROR_INCOMPATIBLE_DISPLAY_KHR: return "VK_ERROR_INCOMPATIBLE_DISPLAY_KHR";
        case VK_ERROR_VALIDATION_FAILED_EXT: return "VK_ERROR_VALIDATION_FAILED_EXT";
        default: return "VK_ERROR_<unknown>";
    }
}

// ---- Buffer -------------------------------------------------------------------------------------------------

Buffer::Buffer(Buffer&& other) noexcept { *this = std::move(other); }

Buffer& Buffer::operator=(Buffer&& other) noexcept {
    if (this != &other) {
        destroy();
        device_ = other.device_;
        buffer_ = other.buffer_;
        memory_ = other.memory_;
        size_ = other.size_;
        host_visible_ = other.host_visible_;
        mapped_ = other.mapped_;
        other.device_ = nullptr;
        other.buffer_ = VK_NULL_HANDLE;
        other.memory_ = VK_NULL_HANDLE;
        other.size_ = 0;
        other.host_visible_ = false;
        other.mapped_ = nullptr;
    }
    return *this;
}

Buffer::~Buffer() { destroy(); }

void Buffer::destroy() {
    if (device_ == nullptr) {
        return;
    }
    if (mapped_ != nullptr) {
        vkUnmapMemory(device_->handle(), memory_);
        mapped_ = nullptr;
    }
    if (buffer_ != VK_NULL_HANDLE) {
        vkDestroyBuffer(device_->handle(), buffer_, nullptr);
        buffer_ = VK_NULL_HANDLE;
    }
    if (memory_ != VK_NULL_HANDLE) {
        vkFreeMemory(device_->handle(), memory_, nullptr);
        memory_ = VK_NULL_HANDLE;
    }
    device_ = nullptr;
}

void Buffer::upload(const void* data, VkDeviceSize bytes, VkDeviceSize offset) {
    if (bytes == 0) {
        return;
    }
    if (offset + bytes > size_) {
        throw std::runtime_error("vk::Buffer::upload: past the end of the buffer");
    }
    if (host_visible_) {
        std::memcpy(static_cast<char*>(mapped_) + offset, data, static_cast<size_t>(bytes));
        return;
    }
    Buffer staging = device_->create_buffer(bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true);
    std::memcpy(staging.mapped(), data, static_cast<size_t>(bytes));

    VkCommandBuffer cmd = device_->begin_once();
    VkBufferCopy copy{};
    copy.srcOffset = 0;
    copy.dstOffset = offset;
    copy.size = bytes;
    vkCmdCopyBuffer(cmd, staging.handle(), buffer_, 1, &copy);
    VkMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier, 0,
                         nullptr, 0, nullptr);
    device_->submit_and_wait(cmd);
}

void Buffer::download(void* dst, VkDeviceSize bytes, VkDeviceSize offset) const {
    if (bytes == 0) {
        return;
    }
    if (offset + bytes > size_) {
        throw std::runtime_error("vk::Buffer::download: past the end of the buffer");
    }
    if (host_visible_) {
        std::memcpy(dst, static_cast<const char*>(mapped_) + offset, static_cast<size_t>(bytes));
        return;
    }
    Buffer staging = device_->create_buffer(bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
    VkCommandBuffer cmd = device_->begin_once();
    VkMemoryBarrier before{};
    before.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    before.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    before.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &before, 0,
                         nullptr, 0, nullptr);
    VkBufferCopy copy{};
    copy.srcOffset = offset;
    copy.dstOffset = 0;
    copy.size = bytes;
    vkCmdCopyBuffer(cmd, buffer_, staging.handle(), 1, &copy);
    VkMemoryBarrier after{};
    after.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    after.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    after.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &after, 0, nullptr, 0,
                         nullptr);
    device_->submit_and_wait(cmd);
    std::memcpy(dst, staging.mapped(), static_cast<size_t>(bytes));
}

// ---- Kernel -------------------------------------------------------------------------------------------------

Kernel::Kernel(Kernel&& other) noexcept { *this = std::move(other); }

Kernel& Kernel::operator=(Kernel&& other) noexcept {
    if (this != &other) {
        destroy();
        device_ = other.device_;
        module_ = other.module_;
        set_layout_ = other.set_layout_;
        layout_ = other.layout_;
        pipeline_ = other.pipeline_;
        pool_ = other.pool_;
        set_ = other.set_;
        bindings_ = other.bindings_;
        other.device_ = nullptr;
        other.module_ = VK_NULL_HANDLE;
        other.set_layout_ = VK_NULL_HANDLE;
        other.layout_ = VK_NULL_HANDLE;
        other.pipeline_ = VK_NULL_HANDLE;
        other.pool_ = VK_NULL_HANDLE;
        other.set_ = VK_NULL_HANDLE;
        other.bindings_ = 0;
    }
    return *this;
}

Kernel::~Kernel() { destroy(); }

void Kernel::destroy() {
    if (device_ == nullptr) {
        return;
    }
    VkDevice dev = device_->handle();
    if (pipeline_ != VK_NULL_HANDLE) {
        vkDestroyPipeline(dev, pipeline_, nullptr);
    }
    if (layout_ != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(dev, layout_, nullptr);
    }
    if (pool_ != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(dev, pool_, nullptr);
    }
    if (set_layout_ != VK_NULL_HANDLE) {
        vkDestroyDescriptorSetLayout(dev, set_layout_, nullptr);
    }
    if (module_ != VK_NULL_HANDLE) {
        vkDestroyShaderModule(dev, module_, nullptr);
    }
    pipeline_ = VK_NULL_HANDLE;
    layout_ = VK_NULL_HANDLE;
    pool_ = VK_NULL_HANDLE;
    set_layout_ = VK_NULL_HANDLE;
    module_ = VK_NULL_HANDLE;
    device_ = nullptr;
}

// ---- Device -------------------------------------------------------------------------------------------------

std::unique_ptr<Device> Device::create(int index) {
    auto device = std::unique_ptr<Device>(new Device());
    try {
        device->init(index);
    } catch (...) {
        device->destroy();
        throw;
    }
    return device;
}

Device::~Device() { destroy(); }

void Device::destroy() {
    if (device_ != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(device_);
    }
    sequence_in_flight_ = false;   // vkDeviceWaitIdle covered any asynchronously submitted sequence
    if (timestamps_ != VK_NULL_HANDLE) {
        vkDestroyQueryPool(device_, timestamps_, nullptr);
        timestamps_ = VK_NULL_HANDLE;
    }
    if (fence_ != VK_NULL_HANDLE) {
        vkDestroyFence(device_, fence_, nullptr);
        fence_ = VK_NULL_HANDLE;
    }
    if (command_pool_ != VK_NULL_HANDLE) {
        vkDestroyCommandPool(device_, command_pool_, nullptr);
        command_pool_ = VK_NULL_HANDLE;
    }
    if (sequence_pool_ != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(device_, sequence_pool_, nullptr);
        sequence_pool_ = VK_NULL_HANDLE;
    }
    sequence_sets_.clear();
    if (device_ != VK_NULL_HANDLE) {
        vkDestroyDevice(device_, nullptr);
        device_ = VK_NULL_HANDLE;
    }
    if (instance_ != VK_NULL_HANDLE) {
        vkDestroyInstance(instance_, nullptr);
        instance_ = VK_NULL_HANDLE;
    }
}

void Device::init(int index) {
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "strata-vulkan";
    app.pEngineName = "strata";
    app.apiVersion = VK_API_VERSION_1_1;

    std::vector<const char*> layers;
    bool validate = false;
    if (const char* env = std::getenv("STRATA_VK_VALIDATE"); env != nullptr && env[0] != '\0' && env[0] != '0') {
        uint32_t count = 0;
        vkEnumerateInstanceLayerProperties(&count, nullptr);
        std::vector<VkLayerProperties> available(count);
        vkEnumerateInstanceLayerProperties(&count, available.data());
        if (std::any_of(available.begin(), available.end(), [](const VkLayerProperties& l) {
                return std::strcmp(l.layerName, "VK_LAYER_KHRONOS_validation") == 0;
            })) {
            layers.push_back("VK_LAYER_KHRONOS_validation");
            validate = true;
        }
    }

    VkInstanceCreateInfo instance_info{};
    instance_info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    instance_info.pApplicationInfo = &app;
    instance_info.enabledLayerCount = static_cast<uint32_t>(layers.size());
    instance_info.ppEnabledLayerNames = layers.data();
    check(vkCreateInstance(&instance_info, nullptr, &instance_), "vkCreateInstance");
    (void)validate;

    uint32_t count = 0;
    check(vkEnumeratePhysicalDevices(instance_, &count, nullptr), "vkEnumeratePhysicalDevices");
    if (count == 0) {
        throw std::runtime_error("no Vulkan device: the loader found none (is a driver installed?)");
    }
    std::vector<VkPhysicalDevice> devices(count);
    check(vkEnumeratePhysicalDevices(instance_, &count, devices.data()), "vkEnumeratePhysicalDevices");

    int pick = -1;
    if (index >= 0) {
        if (static_cast<uint32_t>(index) >= count) {
            throw std::runtime_error("Vulkan device " + std::to_string(index) + " does not exist (" +
                                     std::to_string(count) + " present)");
        }
        uint32_t family = 0;
        if (!has_compute(devices[static_cast<size_t>(index)], &family)) {
            throw std::runtime_error("Vulkan device " + std::to_string(index) + " has no compute queue");
        }
        pick = index;
    } else {
        // A discrete GPU first, then the one with the most device-local memory; an integrated one only when it is
        // the only candidate.  Stable among equals by enumeration order.
        int best_score = -1;
        long long best_memory = -1;
        for (uint32_t i = 0; i < count; ++i) {
            uint32_t family = 0;
            if (!has_compute(devices[i], &family)) {
                continue;
            }
            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(devices[i], &props);
            VkPhysicalDeviceMemoryProperties mem{};
            vkGetPhysicalDeviceMemoryProperties(devices[i], &mem);
            VkDeviceSize local = 0;
            for (uint32_t t = 0; t < mem.memoryTypeCount; ++t) {
                if ((mem.memoryTypes[t].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0) {
                    local = std::max(local, mem.memoryHeaps[mem.memoryTypes[t].heapIndex].size);
                }
            }
            int type = props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 2
                       : props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 1
                                                                                    : 0;
            if (type > best_score || (type == best_score && static_cast<long long>(local) > best_memory)) {
                best_score = type;
                best_memory = static_cast<long long>(local);
                pick = static_cast<int>(i);
            }
        }
        if (pick < 0) {
            throw std::runtime_error("no Vulkan device with a compute queue");
        }
    }

    physical_ = devices[static_cast<size_t>(pick)];
    if (!has_compute(physical_, &queue_family_)) {
        throw std::runtime_error("the chosen Vulkan device has no compute queue");
    }
    vkGetPhysicalDeviceProperties(physical_, &properties_);
    vkGetPhysicalDeviceMemoryProperties(physical_, &memory_properties_);
    name_ = properties_.deviceName;

    VkPhysicalDeviceSubgroupProperties subgroup{};
    subgroup.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    VkPhysicalDeviceProperties2 properties2{};
    properties2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    properties2.pNext = &subgroup;
    vkGetPhysicalDeviceProperties2(physical_, &properties2);
    subgroup_operations_ = subgroup.supportedOperations;
    subgroup_size_ = subgroup.subgroupSize;
    for (uint32_t t = 0; t < memory_properties_.memoryTypeCount; ++t) {
        if ((memory_properties_.memoryTypes[t].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0) {
            device_local_bytes_ =
                std::max(device_local_bytes_, memory_properties_.memoryHeaps[memory_properties_.memoryTypes[t].heapIndex].size);
        }
    }

    float priority = 1.0f;
    VkDeviceQueueCreateInfo queue_info{};
    queue_info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queue_info.queueFamilyIndex = queue_family_;
    queue_info.queueCount = 1;
    queue_info.pQueuePriorities = &priority;

    VkDeviceCreateInfo device_info{};
    device_info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    device_info.queueCreateInfoCount = 1;
    device_info.pQueueCreateInfos = &queue_info;
    check(vkCreateDevice(physical_, &device_info, nullptr, &device_), "vkCreateDevice");
    vkGetDeviceQueue(device_, queue_family_, 0, &queue_);

    VkCommandPoolCreateInfo pool_info{};
    pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pool_info.queueFamilyIndex = queue_family_;
    check(vkCreateCommandPool(device_, &pool_info, nullptr, &command_pool_), "vkCreateCommandPool");

    VkCommandBufferAllocateInfo buffer_info{};
    buffer_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    buffer_info.commandPool = command_pool_;
    buffer_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    buffer_info.commandBufferCount = 1;
    check(vkAllocateCommandBuffers(device_, &buffer_info, &command_buffer_), "vkAllocateCommandBuffers");

    VkFenceCreateInfo fence_info{};
    fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    check(vkCreateFence(device_, &fence_info, nullptr, &fence_), "vkCreateFence");

    uint32_t valid_bits = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physical_, &count, nullptr);
    std::vector<VkQueueFamilyProperties> families(count);
    vkGetPhysicalDeviceQueueFamilyProperties(physical_, &count, families.data());
    valid_bits = families[queue_family_].timestampValidBits;
    if (properties_.limits.timestampComputeAndGraphics != 0 && valid_bits > 0) {
        VkQueryPoolCreateInfo query_info{};
        query_info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        query_info.queryType = VK_QUERY_TYPE_TIMESTAMP;
        query_info.queryCount = 2;
        if (vkCreateQueryPool(device_, &query_info, nullptr, &timestamps_) != VK_SUCCESS) {
            timestamps_ = VK_NULL_HANDLE;
        }
    }
}

uint32_t Device::find_memory_type(uint32_t type_bits, VkMemoryPropertyFlags wanted) const {
    for (uint32_t i = 0; i < memory_properties_.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) != 0 &&
            (memory_properties_.memoryTypes[i].propertyFlags & wanted) == wanted) {
            return i;
        }
    }
    throw std::runtime_error(std::string("no Vulkan memory type with the wanted properties"));
}

void Device::create_buffer(Buffer& out, VkDeviceSize bytes, VkBufferUsageFlags usage, bool host_visible) {
    if (bytes == 0) {
        bytes = 4;
    }
    VkBufferCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    info.size = bytes;
    info.usage = usage | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkBuffer buffer = VK_NULL_HANDLE;
    check(vkCreateBuffer(device_, &info, nullptr, &buffer), "vkCreateBuffer");

    VkMemoryRequirements requirements{};
    vkGetBufferMemoryRequirements(device_, buffer, &requirements);
    VkMemoryPropertyFlags flags = host_visible
                                      ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
                                      : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    VkMemoryAllocateInfo allocate{};
    allocate.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocate.allocationSize = requirements.size;
    allocate.memoryTypeIndex = find_memory_type(requirements.memoryTypeBits, flags);
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkResult result = vkAllocateMemory(device_, &allocate, nullptr, &memory);
    if (result != VK_SUCCESS) {
        vkDestroyBuffer(device_, buffer, nullptr);
        check(result, "vkAllocateMemory");
    }
    vkBindBufferMemory(device_, buffer, memory, 0);

    out.device_ = this;
    out.buffer_ = buffer;
    out.memory_ = memory;
    out.size_ = bytes;
    out.host_visible_ = host_visible;
    if (host_visible) {
        check(vkMapMemory(device_, memory, 0, VK_WHOLE_SIZE, 0, &out.mapped_), "vkMapMemory");
    }
}

Buffer Device::create_buffer(VkDeviceSize bytes, VkBufferUsageFlags usage, bool host_visible) {
    Buffer buffer;
    create_buffer(buffer, bytes, usage, host_visible);
    return buffer;
}

Kernel Device::create_kernel(const uint32_t* spirv, size_t words, uint32_t bindings, uint32_t push_bytes,
                             const std::vector<uint32_t>& spec_values) {
    if (words == 0 || spirv == nullptr) {
        throw std::runtime_error("vk::Device::create_kernel: empty SPIR-V");
    }
    if (bindings > properties_.limits.maxPerStageDescriptorStorageBuffers) {
        throw std::runtime_error("vk::Device::create_kernel: " + std::to_string(bindings) +
                                 " bindings, this device gives " +
                                 std::to_string(properties_.limits.maxPerStageDescriptorStorageBuffers) +
                                 " storage buffers per stage");
    }
    if (push_bytes > properties_.limits.maxPushConstantsSize) {
        throw std::runtime_error("vk::Device::create_kernel: push constants larger than the device allows");
    }

    Kernel kernel;
    kernel.device_ = this;
    kernel.bindings_ = bindings;

    VkShaderModuleCreateInfo module_info{};
    module_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    module_info.codeSize = words * sizeof(uint32_t);
    module_info.pCode = spirv;
    check(vkCreateShaderModule(device_, &module_info, nullptr, &kernel.module_), "vkCreateShaderModule");

    std::vector<VkDescriptorSetLayoutBinding> layout_bindings(bindings);
    for (uint32_t i = 0; i < bindings; ++i) {
        layout_bindings[i].binding = i;
        layout_bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        layout_bindings[i].descriptorCount = 1;
        layout_bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo set_info{};
    set_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    set_info.bindingCount = bindings;
    set_info.pBindings = layout_bindings.data();
    check(vkCreateDescriptorSetLayout(device_, &set_info, nullptr, &kernel.set_layout_),
          "vkCreateDescriptorSetLayout");

    VkDescriptorPoolSize pool_size{};
    pool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    pool_size.descriptorCount = bindings;
    VkDescriptorPoolCreateInfo pool_info{};
    pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pool_info.maxSets = 1;
    pool_info.poolSizeCount = 1;
    pool_info.pPoolSizes = &pool_size;
    check(vkCreateDescriptorPool(device_, &pool_info, nullptr, &kernel.pool_), "vkCreateDescriptorPool");
    VkDescriptorSetAllocateInfo allocate_info{};
    allocate_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    allocate_info.descriptorPool = kernel.pool_;
    allocate_info.descriptorSetCount = 1;
    allocate_info.pSetLayouts = &kernel.set_layout_;
    check(vkAllocateDescriptorSets(device_, &allocate_info, &kernel.set_), "vkAllocateDescriptorSets");

    VkPushConstantRange range{};
    range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    range.offset = 0;
    range.size = push_bytes;
    VkPipelineLayoutCreateInfo pipeline_layout_info{};
    pipeline_layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pipeline_layout_info.setLayoutCount = 1;
    pipeline_layout_info.pSetLayouts = &kernel.set_layout_;
    pipeline_layout_info.pushConstantRangeCount = push_bytes > 0 ? 1u : 0u;
    pipeline_layout_info.pPushConstantRanges = push_bytes > 0 ? &range : nullptr;
    check(vkCreatePipelineLayout(device_, &pipeline_layout_info, nullptr, &kernel.layout_),
          "vkCreatePipelineLayout");

    VkComputePipelineCreateInfo pipeline_info{};
    pipeline_info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipeline_info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pipeline_info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pipeline_info.stage.module = kernel.module_;
    pipeline_info.stage.pName = "main";
    pipeline_info.layout = kernel.layout_;
    std::vector<VkSpecializationMapEntry> spec_entries;
    VkSpecializationInfo spec_info{};
    if (!spec_values.empty()) {
        spec_entries.resize(spec_values.size());
        for (size_t i = 0; i < spec_values.size(); ++i) {
            spec_entries[i].constantID = static_cast<uint32_t>(i);
            spec_entries[i].offset = static_cast<uint32_t>(i * sizeof(uint32_t));
            spec_entries[i].size = sizeof(uint32_t);
        }
        spec_info.mapEntryCount = static_cast<uint32_t>(spec_entries.size());
        spec_info.pMapEntries = spec_entries.data();
        spec_info.dataSize = spec_values.size() * sizeof(uint32_t);
        spec_info.pData = spec_values.data();
        pipeline_info.stage.pSpecializationInfo = &spec_info;
    }
    check(vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &pipeline_info, nullptr, &kernel.pipeline_),
          "vkCreateComputePipelines");
    return kernel;
}

VkCommandBuffer Device::begin_once() {
    if (sequence_in_flight_) {
        throw std::runtime_error(
            "vk::Device::begin_once: the previous sequence was submitted asynchronously and has not been waited; "
            "call sequence_wait first");
    }
    check(vkResetCommandBuffer(command_buffer_, 0), "vkResetCommandBuffer");
    VkCommandBufferBeginInfo info{};
    info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    check(vkBeginCommandBuffer(command_buffer_, &info), "vkBeginCommandBuffer");
    return command_buffer_;
}

void Device::submit_and_wait(VkCommandBuffer cmd) {
    check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer");
    VkSubmitInfo submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &cmd;
    check(vkResetFences(device_, 1, &fence_), "vkResetFences");
    check(vkQueueSubmit(queue_, 1, &submit, fence_), "vkQueueSubmit");
    check(vkWaitForFences(device_, 1, &fence_, VK_TRUE, UINT64_MAX), "vkWaitForFences");
}

void Device::record_dispatch(VkCommandBuffer cmd, const Kernel& kernel, const std::vector<const Buffer*>& buffers,
                             const void* push, uint32_t push_bytes, uint32_t groups_x, uint32_t groups_y,
                             uint32_t groups_z, VkDescriptorSet set) {
    if (set == VK_NULL_HANDLE) {
        set = kernel.set_;   // the kernel's own set, for a single dispatch
    }
    if (buffers.size() != kernel.bindings_) {
        throw std::runtime_error("vk::Device::dispatch: the dispatch binds " + std::to_string(buffers.size()) +
                                 " buffers for a kernel of " + std::to_string(kernel.bindings_) + " bindings");
    }
    std::vector<VkDescriptorBufferInfo> infos(buffers.size());
    std::vector<VkWriteDescriptorSet> writes(buffers.size());
    for (size_t i = 0; i < buffers.size(); ++i) {
        if (buffers[i] == nullptr) {
            throw std::runtime_error("vk::Device::dispatch: a null buffer");
        }
        infos[i].buffer = buffers[i]->handle();
        infos[i].offset = 0;
        infos[i].range = VK_WHOLE_SIZE;
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = set;
        writes[i].dstBinding = static_cast<uint32_t>(i);
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &infos[i];
    }
    vkUpdateDescriptorSets(device_, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, kernel.pipeline_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, kernel.layout_, 0, 1, &set, 0, nullptr);
    if (push_bytes > 0) {
        vkCmdPushConstants(cmd, kernel.layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes, push);
    }
    vkCmdDispatch(cmd, groups_x, groups_y, groups_z);
}

void Device::dispatch(const Kernel& kernel, const std::vector<const Buffer*>& buffers, const void* push,
                      uint32_t push_bytes, uint32_t groups_x, uint32_t groups_y, uint32_t groups_z) {
    VkCommandBuffer cmd = begin_once();
    full_barrier(cmd);
    record_dispatch(cmd, kernel, buffers, push, push_bytes, groups_x, groups_y, groups_z);
    full_barrier(cmd);
    submit_and_wait(cmd);
}

void Device::sequence_begin() {
    if (sequence_open_) {
        throw std::runtime_error("vk::Device::sequence_begin: a sequence is already open");
    }
    if (sequence_in_flight_) {
        throw std::runtime_error(
            "vk::Device::sequence_begin: the previous sequence was submitted asynchronously and has not been waited; "
            "call sequence_wait first");
    }
    if (sequence_pool_ == VK_NULL_HANDLE) {
        VkDescriptorPoolSize pool_size{};
        pool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        pool_size.descriptorCount = kSequenceDescriptors;
        VkDescriptorPoolCreateInfo pool_info{};
        pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        pool_info.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
        pool_info.maxSets = kSequenceSets;
        pool_info.poolSizeCount = 1;
        pool_info.pPoolSizes = &pool_size;
        check(vkCreateDescriptorPool(device_, &pool_info, nullptr, &sequence_pool_), "vkCreateDescriptorPool");
    }
    sequence_sets_.clear();
    begin_once();
    full_barrier(command_buffer_);
    sequence_open_ = true;
}

void Device::sequence_dispatch(const Kernel& kernel, const std::vector<const Buffer*>& buffers, const void* push,
                               uint32_t push_bytes, uint32_t groups_x, uint32_t groups_y, uint32_t groups_z) {
    if (!sequence_open_) {
        throw std::runtime_error("vk::Device::sequence_dispatch: no sequence is open");
    }
    // A fresh set: the sequence can run the same kernel over different buffers, and a kernel's own set would be
    // overwritten by the next dispatch recorded with it.  The pool's limit is reported as itself rather than as
    // VK_ERROR_OUT_OF_POOL_MEMORY, which says nothing about which sequence or how far over it went.
    if (sequence_sets_.size() >= kSequenceSets) {
        throw std::runtime_error("vk::Device::sequence_dispatch: this sequence already holds " +
                                 std::to_string(sequence_sets_.size()) +
                                 " descriptor sets, the pool's limit (kSequenceSets); end the sequence or raise it");
    }
    VkDescriptorSetAllocateInfo allocate_info{};
    allocate_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    allocate_info.descriptorPool = sequence_pool_;
    allocate_info.descriptorSetCount = 1;
    allocate_info.pSetLayouts = &kernel.set_layout_;
    VkDescriptorSet set = VK_NULL_HANDLE;
    check(vkAllocateDescriptorSets(device_, &allocate_info, &set), "vkAllocateDescriptorSets");
    sequence_sets_.push_back(set);
    record_dispatch(command_buffer_, kernel, buffers, push, push_bytes, groups_x, groups_y, groups_z, set);
    full_barrier(command_buffer_);
}

void Device::sequence_copy(const Buffer& src, VkDeviceSize src_offset, const Buffer& dst, VkDeviceSize dst_offset,
                           VkDeviceSize bytes) {
    if (!sequence_open_) {
        throw std::runtime_error("vk::Device::sequence_copy: no sequence is open");
    }
    if (bytes == 0) {
        return;
    }
    if (src_offset + bytes > src.size() || dst_offset + bytes > dst.size()) {
        throw std::runtime_error("vk::Device::sequence_copy: a copy past the end of its buffer");
    }
    // VkBufferCopy's own rule: these three are byte counts and each must be a multiple of 4.
    if (src_offset % 4 != 0 || dst_offset % 4 != 0 || bytes % 4 != 0) {
        throw std::runtime_error("vk::Device::sequence_copy: offsets and length must be multiples of 4");
    }
    VkBufferCopy copy{};
    copy.srcOffset = src_offset;
    copy.dstOffset = dst_offset;
    copy.size = bytes;
    vkCmdCopyBuffer(command_buffer_, src.handle(), dst.handle(), 1, &copy);
    full_barrier(command_buffer_);   // a transfer's write -> a later copy's read and a later dispatch's read
}

void Device::sequence_end() {
    if (!sequence_open_) {
        throw std::runtime_error("vk::Device::sequence_end: no sequence is open");
    }
    sequence_end_async();   // the same end and submit the asynchronous pair makes...
    sequence_wait();        // ...with the fence waited at once, so the sets are freed here
}

void Device::sequence_end_async() {
    if (!sequence_open_) {
        throw std::runtime_error("vk::Device::sequence_end_async: no sequence is open");
    }
    if (sequence_in_flight_) {
        throw std::runtime_error("vk::Device::sequence_end_async: a sequence is already in flight");
    }
    sequence_open_ = false;
    check(vkEndCommandBuffer(command_buffer_), "vkEndCommandBuffer");
    VkSubmitInfo submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &command_buffer_;
    check(vkResetFences(device_, 1, &fence_), "vkResetFences");
    check(vkQueueSubmit(queue_, 1, &submit, fence_), "vkQueueSubmit");
    sequence_in_flight_ = true;
}

void Device::sequence_wait() {
    if (!sequence_in_flight_) {
        throw std::runtime_error("vk::Device::sequence_wait: no asynchronously submitted sequence is in flight");
    }
    check(vkWaitForFences(device_, 1, &fence_, VK_TRUE, UINT64_MAX), "vkWaitForFences");
    sequence_in_flight_ = false;
    if (!sequence_sets_.empty()) {
        check(vkFreeDescriptorSets(device_, sequence_pool_, static_cast<uint32_t>(sequence_sets_.size()),
                                   sequence_sets_.data()),
              "vkFreeDescriptorSets");
        sequence_sets_.clear();
    }
}

double Device::dispatch_repeat(const Kernel& kernel, const std::vector<const Buffer*>& buffers, const void* push,
                               uint32_t push_bytes, uint32_t groups_x, uint32_t groups_y, uint32_t groups_z,
                               uint32_t repeat) {
    if (repeat == 0) {
        return 0.0;
    }
    VkCommandBuffer cmd = begin_once();
    if (timestamps_ != VK_NULL_HANDLE) {
        vkCmdResetQueryPool(cmd, timestamps_, 0, 2);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, timestamps_, 0);
    }
    full_barrier(cmd);
    for (uint32_t i = 0; i < repeat; ++i) {
        record_dispatch(cmd, kernel, buffers, push, push_bytes, groups_x, groups_y, groups_z);
        full_barrier(cmd);
    }
    if (timestamps_ != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, timestamps_, 1);
    }
    submit_and_wait(cmd);
    if (timestamps_ == VK_NULL_HANDLE) {
        return -1.0;
    }
    uint64_t values[2] = {0, 0};
    VkResult result =
        vkGetQueryPoolResults(device_, timestamps_, 0, 2, sizeof(values), values, sizeof(uint64_t),
                              VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    if (result != VK_SUCCESS) {
        return -1.0;
    }
    return static_cast<double>(values[1] - values[0]) * static_cast<double>(properties_.limits.timestampPeriod) /
           1.0e6;
}

}  // namespace strata::vk
