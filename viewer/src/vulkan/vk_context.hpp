#pragma once

#include <cstdint>
#include <functional>
#include <vector>

#include <vulkan/vulkan.h>
#include <vma/vk_mem_alloc.h>

struct GLFWwindow;

namespace memorysplat {

struct AllocatedBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    VmaAllocationInfo info{};
    VkDeviceSize size = 0;
};

class VkContext {
public:
    explicit VkContext(GLFWwindow* window, bool enable_validation);
    ~VkContext();

    VkContext(const VkContext&) = delete;
    VkContext& operator=(const VkContext&) = delete;

    void recreate_swapchain(uint32_t width, uint32_t height);
    void wait_idle() const;

    AllocatedBuffer create_buffer(VkDeviceSize size,
                                  VkBufferUsageFlags usage,
                                  VmaMemoryUsage memory_usage,
                                  VmaAllocationCreateFlags alloc_flags = 0) const;
    void destroy_buffer(AllocatedBuffer& buf) const;

    void immediate_submit(const std::function<void(VkCommandBuffer)>& fn) const;

    VkInstance instance() const { return instance_; }
    VkPhysicalDevice physical_device() const { return physical_device_; }
    VkDevice device() const { return device_; }
    VkQueue graphics_queue() const { return graphics_queue_; }
    uint32_t graphics_queue_family() const { return graphics_queue_family_; }
    VmaAllocator allocator() const { return allocator_; }
    VkCommandPool command_pool() const { return command_pool_; }
    VkSwapchainKHR swapchain() const { return swapchain_; }
    VkFormat swapchain_format() const { return swapchain_format_; }
    VkExtent2D swapchain_extent() const { return swapchain_extent_; }
    const std::vector<VkImage>& swapchain_images() const { return swapchain_images_; }
    const std::vector<VkImageView>& swapchain_image_views() const { return swapchain_image_views_; }
    VkDeviceSize min_ubo_alignment() const { return min_ubo_alignment_; }

private:
    void create_instance(bool enable_validation);
    void pick_physical_device();
    void create_logical_device();
    void create_allocator();
    void create_command_pool();
    void create_swapchain(uint32_t width, uint32_t height);
    void destroy_swapchain();

    GLFWwindow* window_ = nullptr;
    bool validation_enabled_ = false;
    VkInstance instance_ = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT debug_messenger_ = VK_NULL_HANDLE;
    VkSurfaceKHR surface_ = VK_NULL_HANDLE;
    VkPhysicalDevice physical_device_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    uint32_t graphics_queue_family_ = 0;
    VkQueue graphics_queue_ = VK_NULL_HANDLE;
    VmaAllocator allocator_ = VK_NULL_HANDLE;
    VkCommandPool command_pool_ = VK_NULL_HANDLE;
    VkSwapchainKHR swapchain_ = VK_NULL_HANDLE;
    VkFormat swapchain_format_ = VK_FORMAT_B8G8R8A8_UNORM;
    VkExtent2D swapchain_extent_{};
    std::vector<VkImage> swapchain_images_;
    std::vector<VkImageView> swapchain_image_views_;
    VkDeviceSize min_ubo_alignment_ = 256;
};

void vk_check(VkResult result, const char* context);

}
