#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

#include <vulkan/vulkan.h>

#include "rhi/renderer.hpp"
#include "vulkan/vk_context.hpp"

struct GLFWwindow;

namespace memorysplat {

struct ThumbnailView {
    void* texture_id = nullptr;
    uint32_t width = 0;
    uint32_t height = 0;
};

class VkSplatRenderer final : public ISplatRenderer {
public:
    VkSplatRenderer(GLFWwindow* window,
                    const std::filesystem::path& shader_dir,
                    bool enable_validation);
    ~VkSplatRenderer() override;

    void upload_scene(const MemoryScene& scene) override;
    void resize(uint32_t width, uint32_t height) override;
    FrameStats render_frame(const Camera& camera,
                            const RenderSettings& settings,
                            const std::function<void()>& draw_ui) override;
    ThumbnailView get_or_load_thumbnail(const std::filesystem::path& path);

private:
    static constexpr uint32_t kMaxFramesInFlight = 2;
    static constexpr uint32_t kRadixPasses = 8;
    static constexpr uint32_t kRadixBlockSize = 256;
    static constexpr uint32_t kRadixBins = 16;

    struct FrameSync {
        VkCommandBuffer command_buffer = VK_NULL_HANDLE;
        VkSemaphore image_available = VK_NULL_HANDLE;
        VkFence in_flight = VK_NULL_HANDLE;
        AllocatedBuffer frame_ubo;
        AllocatedBuffer counter_readback;
    };

    struct ThumbnailResource {
        VkImage image = VK_NULL_HANDLE;
        VmaAllocation allocation = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
        uint32_t width = 0;
        uint32_t height = 0;
    };

    void init_imgui(GLFWwindow* window);
    void shutdown_imgui();
    void destroy_thumbnails();
    void create_sync_objects();
    void recreate_present_semaphores();
    void create_descriptor_layouts_and_pool();
    void create_pipelines(const std::filesystem::path& shader_dir);
    void allocate_scene_buffers(uint32_t splat_count);
    void destroy_scene_buffers();
    void update_descriptor_sets();

    VkShaderModule load_shader_module(const std::filesystem::path& path) const;

    VkContext ctx_;
    VkDescriptorPool imgui_pool_ = VK_NULL_HANDLE;
    VkDescriptorPool compute_pool_ = VK_NULL_HANDLE;

    VkDescriptorSetLayout preprocess_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout sort_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout draw_set_layout_ = VK_NULL_HANDLE;

    VkPipelineLayout preprocess_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout sort_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout draw_layout_ = VK_NULL_HANDLE;

    VkPipeline preprocess_pipeline_ = VK_NULL_HANDLE;
    VkPipeline histogram_pipeline_ = VK_NULL_HANDLE;
    VkPipeline prefix_sum_pipeline_ = VK_NULL_HANDLE;
    VkPipeline scatter_pipeline_ = VK_NULL_HANDLE;
    VkPipeline indirect_pipeline_ = VK_NULL_HANDLE;
    VkPipeline draw_pipeline_ = VK_NULL_HANDLE;

    std::array<FrameSync, kMaxFramesInFlight> frames_{};
    std::vector<VkSemaphore> render_finished_semaphores_;
    std::array<VkDescriptorSet, kMaxFramesInFlight> preprocess_sets_{};
    std::array<VkDescriptorSet, kMaxFramesInFlight> draw_sets_{};
    std::array<VkDescriptorSet, kRadixPasses> sort_sets_{};

    AllocatedBuffer splat_buffer_;
    AllocatedBuffer projected_buffer_;
    AllocatedBuffer sort_keys_a_;
    AllocatedBuffer sort_keys_b_;
    AllocatedBuffer sort_vals_a_;
    AllocatedBuffer sort_vals_b_;
    AllocatedBuffer histogram_buffer_;
    AllocatedBuffer counter_buffer_;
    AllocatedBuffer indirect_buffer_;
    AllocatedBuffer sort_params_ubo_;

    uint32_t splat_count_ = 0;
    uint32_t num_sort_blocks_ = 1;
    uint32_t frame_index_ = 0;
    uint32_t last_visible_splats_ = 0;
    bool framebuffer_resized_ = false;
    uint32_t pending_width_ = 0;
    uint32_t pending_height_ = 0;
    VkSampler thumbnail_sampler_ = VK_NULL_HANDLE;
    std::unordered_map<std::string, ThumbnailResource> thumbnails_;
};

}
