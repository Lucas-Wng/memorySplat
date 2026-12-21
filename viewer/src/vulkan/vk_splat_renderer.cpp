#include "vulkan/vk_splat_renderer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>

#include <GLFW/glfw3.h>
#include <glm/gtc/type_ptr.hpp>
#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_vulkan.h>

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

namespace memorysplat {
namespace {

struct alignas(16) FrameUniformsGpu {
    glm::vec4 view_cols[4];
    glm::vec4 proj_cols[4];
    glm::vec4 camera_pos_splat_scale;
    glm::vec4 viewport_focal;
    glm::vec4 tan_fov_opacity_sh;
    glm::uvec4 counts_pad;
};

struct alignas(16) SortParamsGpu {
    uint32_t bit_shift;
    uint32_t num_blocks;
    uint32_t max_splats;
    uint32_t pad;
};

struct alignas(16) ProjectedSplatGpu {
    glm::vec4 ndc_center_radius;
    glm::vec4 conic_opacity;
    glm::vec4 color_pad;
};

void cmd_memory_barrier(VkCommandBuffer cmd,
                        VkPipelineStageFlags2 src_stage,
                        VkAccessFlags2 src_access,
                        VkPipelineStageFlags2 dst_stage,
                        VkAccessFlags2 dst_access) {
    VkMemoryBarrier2 barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    barrier.srcStageMask = src_stage;
    barrier.srcAccessMask = src_access;
    barrier.dstStageMask = dst_stage;
    barrier.dstAccessMask = dst_access;

    VkDependencyInfo dep{};
    dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(cmd, &dep);
}

void cmd_transition_image(VkCommandBuffer cmd,
                          VkImage image,
                          VkImageLayout old_layout,
                          VkImageLayout new_layout,
                          VkPipelineStageFlags2 src_stage,
                          VkAccessFlags2 src_access,
                          VkPipelineStageFlags2 dst_stage,
                          VkAccessFlags2 dst_access) {
    VkImageMemoryBarrier2 barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    barrier.srcStageMask = src_stage;
    barrier.srcAccessMask = src_access;
    barrier.dstStageMask = dst_stage;
    barrier.dstAccessMask = dst_access;
    barrier.oldLayout = old_layout;
    barrier.newLayout = new_layout;
    barrier.image = image;
    barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    barrier.subresourceRange.levelCount = 1;
    barrier.subresourceRange.layerCount = 1;

    VkDependencyInfo dep{};
    dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(cmd, &dep);
}

VkDescriptorSetLayoutBinding make_binding(uint32_t binding,
                                          VkDescriptorType type,
                                          VkShaderStageFlags stages) {
    VkDescriptorSetLayoutBinding b{};
    b.binding = binding;
    b.descriptorType = type;
    b.descriptorCount = 1;
    b.stageFlags = stages;
    return b;
}

}

VkSplatRenderer::VkSplatRenderer(GLFWwindow* window,
                                 const std::filesystem::path& shader_dir,
                                 bool enable_validation)
    : ctx_(window, enable_validation) {
    create_sync_objects();
    create_descriptor_layouts_and_pool();
    create_pipelines(shader_dir);
    allocate_scene_buffers(1);
    init_imgui(window);
}

VkSplatRenderer::~VkSplatRenderer() {
    ctx_.wait_idle();
    destroy_thumbnails();
    shutdown_imgui();
    destroy_scene_buffers();

    VkDevice dev = ctx_.device();
    vkDestroyPipeline(dev, draw_pipeline_, nullptr);
    vkDestroyPipeline(dev, indirect_pipeline_, nullptr);
    vkDestroyPipeline(dev, scatter_pipeline_, nullptr);
    vkDestroyPipeline(dev, prefix_sum_pipeline_, nullptr);
    vkDestroyPipeline(dev, histogram_pipeline_, nullptr);
    vkDestroyPipeline(dev, preprocess_pipeline_, nullptr);

    vkDestroyPipelineLayout(dev, draw_layout_, nullptr);
    vkDestroyPipelineLayout(dev, sort_layout_, nullptr);
    vkDestroyPipelineLayout(dev, preprocess_layout_, nullptr);

    vkDestroyDescriptorSetLayout(dev, draw_set_layout_, nullptr);
    vkDestroyDescriptorSetLayout(dev, sort_set_layout_, nullptr);
    vkDestroyDescriptorSetLayout(dev, preprocess_set_layout_, nullptr);
    vkDestroyDescriptorPool(dev, compute_pool_, nullptr);

    for (auto& f : frames_) {
        vkDestroySemaphore(dev, f.image_available, nullptr);
        vkDestroyFence(dev, f.in_flight, nullptr);
        ctx_.destroy_buffer(f.frame_ubo);
        ctx_.destroy_buffer(f.counter_readback);
    }
    for (VkSemaphore sem : render_finished_semaphores_) {
        vkDestroySemaphore(dev, sem, nullptr);
    }
}

void VkSplatRenderer::init_imgui(GLFWwindow* window) {
    const std::array<VkDescriptorPoolSize, 1> pool_sizes = {{
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 512},
    }};
    VkDescriptorPoolCreateInfo pool_ci{};
    pool_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pool_ci.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    pool_ci.maxSets = 512;
    pool_ci.poolSizeCount = static_cast<uint32_t>(pool_sizes.size());
    pool_ci.pPoolSizes = pool_sizes.data();
    vk_check(vkCreateDescriptorPool(ctx_.device(), &pool_ci, nullptr, &imgui_pool_), "create imgui pool");

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGui::StyleColorsDark();

    ImGui_ImplGlfw_InitForVulkan(window, true);

    VkFormat color_fmt = ctx_.swapchain_format();
    VkPipelineRenderingCreateInfo rendering_ci{};
    rendering_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    rendering_ci.colorAttachmentCount = 1;
    rendering_ci.pColorAttachmentFormats = &color_fmt;

    ImGui_ImplVulkan_InitInfo init_info{};
    init_info.Instance = ctx_.instance();
    init_info.PhysicalDevice = ctx_.physical_device();
    init_info.Device = ctx_.device();
    init_info.QueueFamily = ctx_.graphics_queue_family();
    init_info.Queue = ctx_.graphics_queue();
    init_info.DescriptorPool = imgui_pool_;
    init_info.MinImageCount = 2;
    init_info.ImageCount = static_cast<uint32_t>(ctx_.swapchain_images().size());
    init_info.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
    init_info.UseDynamicRendering = true;
    init_info.PipelineRenderingCreateInfo = rendering_ci;

    ImGui_ImplVulkan_Init(&init_info);
    ImGui_ImplVulkan_CreateFontsTexture();

    VkSamplerCreateInfo sampler_ci{};
    sampler_ci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sampler_ci.magFilter = VK_FILTER_LINEAR;
    sampler_ci.minFilter = VK_FILTER_LINEAR;
    sampler_ci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    sampler_ci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sampler_ci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sampler_ci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    vk_check(vkCreateSampler(ctx_.device(), &sampler_ci, nullptr, &thumbnail_sampler_),
             "create thumbnail sampler");
}

void VkSplatRenderer::destroy_thumbnails() {
    VkDevice dev = ctx_.device();
    for (auto& [key, res] : thumbnails_) {
        if (res.descriptor_set != VK_NULL_HANDLE) {
            ImGui_ImplVulkan_RemoveTexture(res.descriptor_set);
        }
        if (res.view != VK_NULL_HANDLE) {
            vkDestroyImageView(dev, res.view, nullptr);
        }
        if (res.image != VK_NULL_HANDLE) {
            vmaDestroyImage(ctx_.allocator(), res.image, res.allocation);
        }
    }
    thumbnails_.clear();
    if (thumbnail_sampler_ != VK_NULL_HANDLE) {
        vkDestroySampler(dev, thumbnail_sampler_, nullptr);
        thumbnail_sampler_ = VK_NULL_HANDLE;
    }
}

ThumbnailView VkSplatRenderer::get_or_load_thumbnail(const std::filesystem::path& path) {
    if (path.empty() || !std::filesystem::exists(path)) {
        return {};
    }
    const std::string key = path.string();
    if (const auto it = thumbnails_.find(key); it != thumbnails_.end()) {
        return {reinterpret_cast<void*>(it->second.descriptor_set), it->second.width, it->second.height};
    }

    int w = 0;
    int h = 0;
    int channels = 0;
    stbi_uc* pixels = stbi_load(key.c_str(), &w, &h, &channels, STBI_rgb_alpha);
    if (!pixels || w <= 0 || h <= 0) {
        if (pixels) stbi_image_free(pixels);
        return {};
    }

    const VkDeviceSize byte_size = static_cast<VkDeviceSize>(w) * static_cast<VkDeviceSize>(h) * 4u;
    AllocatedBuffer staging = ctx_.create_buffer(
        byte_size,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VMA_MEMORY_USAGE_AUTO,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT);
    std::memcpy(staging.info.pMappedData, pixels, static_cast<size_t>(byte_size));
    stbi_image_free(pixels);

    ThumbnailResource res{};
    res.width = static_cast<uint32_t>(w);
    res.height = static_cast<uint32_t>(h);

    VkImageCreateInfo img_ci{};
    img_ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    img_ci.imageType = VK_IMAGE_TYPE_2D;
    img_ci.format = VK_FORMAT_R8G8B8A8_UNORM;
    img_ci.extent = {res.width, res.height, 1};
    img_ci.mipLevels = 1;
    img_ci.arrayLayers = 1;
    img_ci.samples = VK_SAMPLE_COUNT_1_BIT;
    img_ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    img_ci.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    img_ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VmaAllocationCreateInfo alloc_ci{};
    alloc_ci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    vk_check(vmaCreateImage(ctx_.allocator(), &img_ci, &alloc_ci, &res.image, &res.allocation, nullptr),
             "vmaCreateImage thumbnail");

    ctx_.immediate_submit([&](VkCommandBuffer cmd) {
        cmd_transition_image(
            cmd, res.image,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
            VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);

        VkBufferImageCopy region{};
        region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        region.imageSubresource.layerCount = 1;
        region.imageExtent = {res.width, res.height, 1};
        vkCmdCopyBufferToImage(cmd, staging.buffer, res.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

        cmd_transition_image(
            cmd, res.image,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT);
    });
    ctx_.destroy_buffer(staging);

    VkImageViewCreateInfo view_ci{};
    view_ci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    view_ci.image = res.image;
    view_ci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view_ci.format = VK_FORMAT_R8G8B8A8_UNORM;
    view_ci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    view_ci.subresourceRange.levelCount = 1;
    view_ci.subresourceRange.layerCount = 1;
    vk_check(vkCreateImageView(ctx_.device(), &view_ci, nullptr, &res.view), "vkCreateImageView thumbnail");

    res.descriptor_set = ImGui_ImplVulkan_AddTexture(
        thumbnail_sampler_, res.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

    thumbnails_.emplace(key, res);
    return {reinterpret_cast<void*>(res.descriptor_set), res.width, res.height};
}

void VkSplatRenderer::shutdown_imgui() {
    ImGui_ImplVulkan_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
    if (imgui_pool_ != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(ctx_.device(), imgui_pool_, nullptr);
        imgui_pool_ = VK_NULL_HANDLE;
    }
}

void VkSplatRenderer::create_sync_objects() {
    VkCommandBufferAllocateInfo alloc_ci{};
    alloc_ci.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    alloc_ci.commandPool = ctx_.command_pool();
    alloc_ci.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    alloc_ci.commandBufferCount = kMaxFramesInFlight;

    std::array<VkCommandBuffer, kMaxFramesInFlight> cmds{};
    vk_check(vkAllocateCommandBuffers(ctx_.device(), &alloc_ci, cmds.data()), "vkAllocateCommandBuffers");

    VkSemaphoreCreateInfo sem_ci{};
    sem_ci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;

    VkFenceCreateInfo fence_ci{};
    fence_ci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    fence_ci.flags = VK_FENCE_CREATE_SIGNALED_BIT;

    for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
        frames_[i].command_buffer = cmds[i];
        vk_check(vkCreateSemaphore(ctx_.device(), &sem_ci, nullptr, &frames_[i].image_available), "vkCreateSemaphore");
        vk_check(vkCreateFence(ctx_.device(), &fence_ci, nullptr, &frames_[i].in_flight), "vkCreateFence");
        frames_[i].frame_ubo = ctx_.create_buffer(
            sizeof(FrameUniformsGpu),
            VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            VMA_MEMORY_USAGE_AUTO,
            VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT);
        frames_[i].counter_readback = ctx_.create_buffer(
            sizeof(uint32_t),
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VMA_MEMORY_USAGE_AUTO,
            VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT);
        std::memset(frames_[i].counter_readback.info.pMappedData, 0, sizeof(uint32_t));
    }

    recreate_present_semaphores();
}

void VkSplatRenderer::recreate_present_semaphores() {
    for (VkSemaphore sem : render_finished_semaphores_) {
        vkDestroySemaphore(ctx_.device(), sem, nullptr);
    }
    render_finished_semaphores_.resize(ctx_.swapchain_images().size());

    VkSemaphoreCreateInfo sem_ci{};
    sem_ci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    for (auto& sem : render_finished_semaphores_) {
        vk_check(vkCreateSemaphore(ctx_.device(), &sem_ci, nullptr, &sem), "create present semaphore");
    }
}

void VkSplatRenderer::create_descriptor_layouts_and_pool() {
    const std::array<VkDescriptorSetLayoutBinding, 6> preprocess_bindings = {{
        make_binding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT),
        make_binding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT),
        make_binding(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT),
        make_binding(3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT),
        make_binding(4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT),
        make_binding(5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT),
    }};
    VkDescriptorSetLayoutCreateInfo pre_ci{};
    pre_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    pre_ci.bindingCount = static_cast<uint32_t>(preprocess_bindings.size());
    pre_ci.pBindings = preprocess_bindings.data();
    vk_check(vkCreateDescriptorSetLayout(ctx_.device(), &pre_ci, nullptr, &preprocess_set_layout_),
             "preprocess_set_layout");

    const std::array<VkDescriptorSetLayoutBinding, 8> sort_bindings = {{
        make_binding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT),
        make_binding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT),
        make_binding(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT),
        make_binding(3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT),
        make_binding(4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT),
        make_binding(5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT),
        make_binding(6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT),
        make_binding(7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT),
    }};
    VkDescriptorSetLayoutCreateInfo sort_ci{};
    sort_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    sort_ci.bindingCount = static_cast<uint32_t>(sort_bindings.size());
    sort_ci.pBindings = sort_bindings.data();
    vk_check(vkCreateDescriptorSetLayout(ctx_.device(), &sort_ci, nullptr, &sort_set_layout_),
             "sort_set_layout");

    const std::array<VkDescriptorSetLayoutBinding, 3> draw_bindings = {{
        make_binding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_SHADER_STAGE_VERTEX_BIT),
        make_binding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_VERTEX_BIT),
        make_binding(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_VERTEX_BIT),
    }};
    VkDescriptorSetLayoutCreateInfo draw_ci{};
    draw_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    draw_ci.bindingCount = static_cast<uint32_t>(draw_bindings.size());
    draw_ci.pBindings = draw_bindings.data();
    vk_check(vkCreateDescriptorSetLayout(ctx_.device(), &draw_ci, nullptr, &draw_set_layout_),
             "draw_set_layout");

    const std::array<VkDescriptorPoolSize, 2> pool_sizes = {{
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 32},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 128},
    }};
    VkDescriptorPoolCreateInfo pool_ci{};
    pool_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pool_ci.maxSets = 32;
    pool_ci.poolSizeCount = static_cast<uint32_t>(pool_sizes.size());
    pool_ci.pPoolSizes = pool_sizes.data();
    vk_check(vkCreateDescriptorPool(ctx_.device(), &pool_ci, nullptr, &compute_pool_), "compute_pool");

    auto alloc_sets = [&](VkDescriptorSetLayout layout, VkDescriptorSet* dst, uint32_t count) {
        std::vector<VkDescriptorSetLayout> layouts(count, layout);
        VkDescriptorSetAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool = compute_pool_;
        ai.descriptorSetCount = count;
        ai.pSetLayouts = layouts.data();
        vk_check(vkAllocateDescriptorSets(ctx_.device(), &ai, dst), "vkAllocateDescriptorSets");
    };

    alloc_sets(preprocess_set_layout_, preprocess_sets_.data(), kMaxFramesInFlight);
    alloc_sets(draw_set_layout_, draw_sets_.data(), kMaxFramesInFlight);
    alloc_sets(sort_set_layout_, sort_sets_.data(), kRadixPasses);
}

VkShaderModule VkSplatRenderer::load_shader_module(const std::filesystem::path& path) const {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        throw std::runtime_error("Failed to open SPIR-V shader: " + path.string());
    }
    const std::streamsize size = file.tellg();
    file.seekg(0, std::ios::beg);
    std::vector<uint32_t> code(static_cast<size_t>(size) / sizeof(uint32_t));
    if (!file.read(reinterpret_cast<char*>(code.data()), size)) {
        throw std::runtime_error("Failed to read SPIR-V shader: " + path.string());
    }

    VkShaderModuleCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    ci.codeSize = code.size() * sizeof(uint32_t);
    ci.pCode = code.data();

    VkShaderModule mod = VK_NULL_HANDLE;
    vk_check(vkCreateShaderModule(ctx_.device(), &ci, nullptr, &mod), "vkCreateShaderModule");
    return mod;
}

void VkSplatRenderer::create_pipelines(const std::filesystem::path& shader_dir) {
    auto make_layout = [&](VkDescriptorSetLayout set_layout) {
        VkPipelineLayoutCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        ci.setLayoutCount = 1;
        ci.pSetLayouts = &set_layout;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        vk_check(vkCreatePipelineLayout(ctx_.device(), &ci, nullptr, &layout), "vkCreatePipelineLayout");
        return layout;
    };

    preprocess_layout_ = make_layout(preprocess_set_layout_);
    sort_layout_ = make_layout(sort_set_layout_);
    draw_layout_ = make_layout(draw_set_layout_);

    auto make_compute = [&](const char* file, const char* entry, VkPipelineLayout layout) {
        VkShaderModule mod = load_shader_module(shader_dir / file);
        VkComputePipelineCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        ci.layout = layout;
        ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module = mod;
        ci.stage.pName = entry;

        VkPipeline pipeline = VK_NULL_HANDLE;
        vk_check(vkCreateComputePipelines(ctx_.device(), VK_NULL_HANDLE, 1, &ci, nullptr, &pipeline),
                 "vkCreateComputePipelines");
        vkDestroyShaderModule(ctx_.device(), mod, nullptr);
        return pipeline;
    };

    preprocess_pipeline_ = make_compute("preprocess.spv", "preprocess_main", preprocess_layout_);
    histogram_pipeline_ = make_compute("radix_histogram.spv", "radix_histogram", sort_layout_);
    prefix_sum_pipeline_ = make_compute("radix_prefix_sum.spv", "radix_prefix_sum", sort_layout_);
    scatter_pipeline_ = make_compute("radix_scatter.spv", "radix_scatter", sort_layout_);
    indirect_pipeline_ = make_compute("write_indirect.spv", "write_indirect", sort_layout_);

    VkShaderModule vs_mod = load_shader_module(shader_dir / "splat_vs.spv");
    VkShaderModule fs_mod = load_shader_module(shader_dir / "splat_fs.spv");

    std::array<VkPipelineShaderStageCreateInfo, 2> stages{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vs_mod;
    stages[0].pName = "vs_main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fs_mod;
    stages[1].pName = "fs_main";

    VkPipelineVertexInputStateCreateInfo vertex_input{};
    vertex_input.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;

    VkPipelineInputAssemblyStateCreateInfo input_asm{};
    input_asm.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    input_asm.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineViewportStateCreateInfo viewport_state{};
    viewport_state.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    viewport_state.viewportCount = 1;
    viewport_state.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo raster{};
    raster.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    raster.polygonMode = VK_POLYGON_MODE_FILL;
    raster.cullMode = VK_CULL_MODE_NONE;
    raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    raster.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo msaa{};
    msaa.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    msaa.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineColorBlendAttachmentState blend_att{};
    blend_att.blendEnable = VK_TRUE;
    blend_att.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
    blend_att.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    blend_att.colorBlendOp = VK_BLEND_OP_ADD;
    blend_att.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    blend_att.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    blend_att.alphaBlendOp = VK_BLEND_OP_ADD;
    blend_att.colorWriteMask =
        VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
        VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;

    VkPipelineColorBlendStateCreateInfo blend{};
    blend.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    blend.attachmentCount = 1;
    blend.pAttachments = &blend_att;

    const std::array<VkDynamicState, 2> dyn_states = {
        VK_DYNAMIC_STATE_VIEWPORT,
        VK_DYNAMIC_STATE_SCISSOR,
    };
    VkPipelineDynamicStateCreateInfo dyn_ci{};
    dyn_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dyn_ci.dynamicStateCount = static_cast<uint32_t>(dyn_states.size());
    dyn_ci.pDynamicStates = dyn_states.data();

    VkFormat color_fmt = ctx_.swapchain_format();
    VkPipelineRenderingCreateInfo rendering_ci{};
    rendering_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    rendering_ci.colorAttachmentCount = 1;
    rendering_ci.pColorAttachmentFormats = &color_fmt;

    VkGraphicsPipelineCreateInfo gfx_ci{};
    gfx_ci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gfx_ci.pNext = &rendering_ci;
    gfx_ci.stageCount = static_cast<uint32_t>(stages.size());
    gfx_ci.pStages = stages.data();
    gfx_ci.pVertexInputState = &vertex_input;
    gfx_ci.pInputAssemblyState = &input_asm;
    gfx_ci.pViewportState = &viewport_state;
    gfx_ci.pRasterizationState = &raster;
    gfx_ci.pMultisampleState = &msaa;
    gfx_ci.pColorBlendState = &blend;
    gfx_ci.pDynamicState = &dyn_ci;
    gfx_ci.layout = draw_layout_;

    vk_check(vkCreateGraphicsPipelines(ctx_.device(), VK_NULL_HANDLE, 1, &gfx_ci, nullptr, &draw_pipeline_),
             "vkCreateGraphicsPipelines");

    vkDestroyShaderModule(ctx_.device(), vs_mod, nullptr);
    vkDestroyShaderModule(ctx_.device(), fs_mod, nullptr);
}

void VkSplatRenderer::destroy_scene_buffers() {
    ctx_.destroy_buffer(splat_buffer_);
    ctx_.destroy_buffer(projected_buffer_);
    ctx_.destroy_buffer(sort_keys_a_);
    ctx_.destroy_buffer(sort_keys_b_);
    ctx_.destroy_buffer(sort_vals_a_);
    ctx_.destroy_buffer(sort_vals_b_);
    ctx_.destroy_buffer(histogram_buffer_);
    ctx_.destroy_buffer(counter_buffer_);
    ctx_.destroy_buffer(indirect_buffer_);
    ctx_.destroy_buffer(sort_params_ubo_);
}

void VkSplatRenderer::allocate_scene_buffers(uint32_t splat_count) {
    ctx_.wait_idle();
    destroy_scene_buffers();

    const uint32_t capacity = std::max(splat_count, 1u);
    num_sort_blocks_ = (capacity + kRadixBlockSize - 1u) / kRadixBlockSize;

    splat_buffer_ = ctx_.create_buffer(
        static_cast<VkDeviceSize>(capacity) * sizeof(Splat),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);

    projected_buffer_ = ctx_.create_buffer(
        static_cast<VkDeviceSize>(capacity) * sizeof(ProjectedSplatGpu),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);

    const VkDeviceSize sort_bytes = static_cast<VkDeviceSize>(capacity) * sizeof(uint32_t);
    sort_keys_a_ = ctx_.create_buffer(sort_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    sort_keys_b_ = ctx_.create_buffer(sort_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    sort_vals_a_ = ctx_.create_buffer(sort_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    sort_vals_b_ = ctx_.create_buffer(sort_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);

    histogram_buffer_ = ctx_.create_buffer(
        static_cast<VkDeviceSize>(num_sort_blocks_) * kRadixBins * sizeof(uint32_t),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);

    counter_buffer_ = ctx_.create_buffer(
        sizeof(uint32_t),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);

    indirect_buffer_ = ctx_.create_buffer(
        sizeof(VkDrawIndirectCommand),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);

    const VkDeviceSize stride = ctx_.min_ubo_alignment();
    sort_params_ubo_ = ctx_.create_buffer(
        stride * kRadixPasses,
        VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
        VMA_MEMORY_USAGE_AUTO,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT);

    auto* base = static_cast<uint8_t*>(sort_params_ubo_.info.pMappedData);
    for (uint32_t pass = 0; pass < kRadixPasses; ++pass) {
        SortParamsGpu params{};
        params.bit_shift = pass * 4u;
        params.num_blocks = num_sort_blocks_;
        params.max_splats = capacity;
        std::memcpy(base + pass * stride, &params, sizeof(params));
    }

    update_descriptor_sets();
}

void VkSplatRenderer::update_descriptor_sets() {
    std::vector<VkWriteDescriptorSet> writes;
    std::vector<VkDescriptorBufferInfo> infos;
    infos.reserve(128);

    auto add_write = [&](VkDescriptorSet set, uint32_t binding, VkDescriptorType type,
                         VkBuffer buf, VkDeviceSize offset, VkDeviceSize range) {
        infos.push_back(VkDescriptorBufferInfo{buf, offset, range});
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = set;
        w.dstBinding = binding;
        w.descriptorCount = 1;
        w.descriptorType = type;
        w.pBufferInfo = &infos.back();
        writes.push_back(w);
    };

    for (uint32_t f = 0; f < kMaxFramesInFlight; ++f) {
        add_write(preprocess_sets_[f], 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, frames_[f].frame_ubo.buffer, 0, sizeof(FrameUniformsGpu));
        add_write(preprocess_sets_[f], 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, splat_buffer_.buffer, 0, VK_WHOLE_SIZE);
        add_write(preprocess_sets_[f], 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, projected_buffer_.buffer, 0, VK_WHOLE_SIZE);
        add_write(preprocess_sets_[f], 3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, sort_keys_a_.buffer, 0, VK_WHOLE_SIZE);
        add_write(preprocess_sets_[f], 4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, sort_vals_a_.buffer, 0, VK_WHOLE_SIZE);
        add_write(preprocess_sets_[f], 5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, counter_buffer_.buffer, 0, VK_WHOLE_SIZE);

        add_write(draw_sets_[f], 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, frames_[f].frame_ubo.buffer, 0, sizeof(FrameUniformsGpu));
        add_write(draw_sets_[f], 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, projected_buffer_.buffer, 0, VK_WHOLE_SIZE);
        add_write(draw_sets_[f], 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, sort_vals_a_.buffer, 0, VK_WHOLE_SIZE);
    }

    const VkDeviceSize stride = ctx_.min_ubo_alignment();
    for (uint32_t pass = 0; pass < kRadixPasses; ++pass) {
        const bool even = (pass % 2u) == 0u;
        VkBuffer keys_in = even ? sort_keys_a_.buffer : sort_keys_b_.buffer;
        VkBuffer vals_in = even ? sort_vals_a_.buffer : sort_vals_b_.buffer;
        VkBuffer keys_out = even ? sort_keys_b_.buffer : sort_keys_a_.buffer;
        VkBuffer vals_out = even ? sort_vals_b_.buffer : sort_vals_a_.buffer;

        add_write(sort_sets_[pass], 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, sort_params_ubo_.buffer, pass * stride, sizeof(SortParamsGpu));
        add_write(sort_sets_[pass], 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, keys_in, 0, VK_WHOLE_SIZE);
        add_write(sort_sets_[pass], 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, vals_in, 0, VK_WHOLE_SIZE);
        add_write(sort_sets_[pass], 3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, keys_out, 0, VK_WHOLE_SIZE);
        add_write(sort_sets_[pass], 4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, vals_out, 0, VK_WHOLE_SIZE);
        add_write(sort_sets_[pass], 5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, histogram_buffer_.buffer, 0, VK_WHOLE_SIZE);
        add_write(sort_sets_[pass], 6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, counter_buffer_.buffer, 0, VK_WHOLE_SIZE);
        add_write(sort_sets_[pass], 7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, indirect_buffer_.buffer, 0, VK_WHOLE_SIZE);
    }

    vkUpdateDescriptorSets(ctx_.device(), static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
}

void VkSplatRenderer::upload_scene(const MemoryScene& scene) {
    splat_count_ = static_cast<uint32_t>(scene.splats.size());
    allocate_scene_buffers(splat_count_);
    if (splat_count_ == 0) {
        return;
    }

    const VkDeviceSize bytes = static_cast<VkDeviceSize>(splat_count_) * sizeof(Splat);
    AllocatedBuffer staging = ctx_.create_buffer(
        bytes,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VMA_MEMORY_USAGE_AUTO,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT);
    std::memcpy(staging.info.pMappedData, scene.splats.data(), static_cast<size_t>(bytes));

    ctx_.immediate_submit([&](VkCommandBuffer cmd) {
        VkBufferCopy copy{};
        copy.size = bytes;
        vkCmdCopyBuffer(cmd, staging.buffer, splat_buffer_.buffer, 1, &copy);
    });

    ctx_.destroy_buffer(staging);
}

void VkSplatRenderer::resize(uint32_t width, uint32_t height) {
    pending_width_ = width;
    pending_height_ = height;
    framebuffer_resized_ = true;
}

FrameStats VkSplatRenderer::render_frame(const Camera& camera,
                                         const RenderSettings& settings,
                                         const std::function<void()>& draw_ui) {
    const auto t_start = std::chrono::steady_clock::now();

    if (framebuffer_resized_ && pending_width_ > 0 && pending_height_ > 0) {
        ctx_.recreate_swapchain(pending_width_, pending_height_);
        recreate_present_semaphores();
        framebuffer_resized_ = false;
    }

    FrameSync& frame = frames_[frame_index_];
    vk_check(vkWaitForFences(ctx_.device(), 1, &frame.in_flight, VK_TRUE, UINT64_MAX), "vkWaitForFences");
    std::memcpy(&last_visible_splats_, frame.counter_readback.info.pMappedData, sizeof(uint32_t));

    uint32_t image_index = 0;
    const VkResult acquire_res = vkAcquireNextImageKHR(
        ctx_.device(), ctx_.swapchain(), UINT64_MAX, frame.image_available, VK_NULL_HANDLE, &image_index);
    if (acquire_res == VK_ERROR_OUT_OF_DATE_KHR) {
        framebuffer_resized_ = true;
        return FrameStats{splat_count_, last_visible_splats_, 0.0f};
    }
    if (acquire_res != VK_SUCCESS && acquire_res != VK_SUBOPTIMAL_KHR) {
        vk_check(acquire_res, "vkAcquireNextImageKHR");
    }

    vk_check(vkResetFences(ctx_.device(), 1, &frame.in_flight), "vkResetFences");

    const VkExtent2D ext = ctx_.swapchain_extent();
    const float w = static_cast<float>(std::max(ext.width, 1u));
    const float h = static_cast<float>(std::max(ext.height, 1u));
    const float aspect = w / h;

    const glm::mat4 view = camera.view_matrix();
    const glm::mat4 proj = camera.projection_matrix(aspect);
    const float tan_half_fov_y = std::tan(glm::radians(camera.fov_y_deg()) * 0.5f);
    const float tan_half_fov_x = tan_half_fov_y * aspect;
    const float fy = 0.5f * h / tan_half_fov_y;
    const float fx = 0.5f * w / tan_half_fov_x;

    FrameUniformsGpu ubo{};
    for (int c = 0; c < 4; ++c) {
        ubo.view_cols[c] = view[c];
        ubo.proj_cols[c] = proj[c];
    }
    ubo.camera_pos_splat_scale = glm::vec4(camera.position(), settings.splat_scale);
    ubo.viewport_focal = glm::vec4(w, h, fx, fy);
    ubo.tan_fov_opacity_sh = glm::vec4(
        tan_half_fov_x,
        tan_half_fov_y,
        settings.opacity_multiplier,
        static_cast<float>(std::clamp(settings.max_sh_degree, 0, 3)));
    ubo.counts_pad = glm::uvec4(splat_count_, 0u, 0u, 0u);
    std::memcpy(frame.frame_ubo.info.pMappedData, &ubo, sizeof(ubo));

    ImGui_ImplVulkan_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();
    if (draw_ui) {
        draw_ui();
    }
    ImGui::Render();

    VkCommandBuffer cmd = frame.command_buffer;
    vk_check(vkResetCommandBuffer(cmd, 0), "vkResetCommandBuffer");
    VkCommandBufferBeginInfo begin_ci{};
    begin_ci.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin_ci.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vk_check(vkBeginCommandBuffer(cmd, &begin_ci), "vkBeginCommandBuffer");

    vkCmdFillBuffer(cmd, counter_buffer_.buffer, 0, sizeof(uint32_t), 0);
    cmd_memory_barrier(
        cmd,
        VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);

    if (splat_count_ > 0) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, preprocess_pipeline_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, preprocess_layout_,
                                0, 1, &preprocess_sets_[frame_index_], 0, nullptr);
        vkCmdDispatch(cmd, (splat_count_ + 255u) / 256u, 1, 1);

        cmd_memory_barrier(
            cmd,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT);

        VkBufferCopy count_copy{};
        count_copy.size = sizeof(uint32_t);
        vkCmdCopyBuffer(cmd, counter_buffer_.buffer, frame.counter_readback.buffer, 1, &count_copy);

        for (uint32_t pass = 0; pass < kRadixPasses; ++pass) {
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sort_layout_,
                                    0, 1, &sort_sets_[pass], 0, nullptr);

            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, histogram_pipeline_);
            vkCmdDispatch(cmd, num_sort_blocks_, 1, 1);
            cmd_memory_barrier(
                cmd,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);

            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, prefix_sum_pipeline_);
            vkCmdDispatch(cmd, 1, 1, 1);
            cmd_memory_barrier(
                cmd,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);

            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, scatter_pipeline_);
            vkCmdDispatch(cmd, num_sort_blocks_, 1, 1);
            cmd_memory_barrier(
                cmd,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
        }
    }

    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sort_layout_,
                            0, 1, &sort_sets_[0], 0, nullptr);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, indirect_pipeline_);
    vkCmdDispatch(cmd, 1, 1, 1);

    cmd_memory_barrier(
        cmd,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
        VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
        VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_SHADER_READ_BIT);

    VkImage swap_img = ctx_.swapchain_images()[image_index];
    cmd_transition_image(
        cmd, swap_img,
        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

    VkRenderingAttachmentInfo color_att{};
    color_att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    color_att.imageView = ctx_.swapchain_image_views()[image_index];
    color_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    color_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    color_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    color_att.clearValue.color.float32[0] = settings.background_color.r;
    color_att.clearValue.color.float32[1] = settings.background_color.g;
    color_att.clearValue.color.float32[2] = settings.background_color.b;
    color_att.clearValue.color.float32[3] = 1.0f;

    VkRenderingInfo render_info{};
    render_info.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    render_info.renderArea.extent = ext;
    render_info.layerCount = 1;
    render_info.colorAttachmentCount = 1;
    render_info.pColorAttachments = &color_att;

    vkCmdBeginRendering(cmd, &render_info);

    // Negative viewport height keeps NDC +Y pointing up, matching WebGPU coordinates.
    VkViewport viewport{};
    viewport.x = 0.0f;
    viewport.y = h;
    viewport.width = w;
    viewport.height = -h;
    viewport.minDepth = 0.0f;
    viewport.maxDepth = 1.0f;
    vkCmdSetViewport(cmd, 0, 1, &viewport);

    VkRect2D scissor{};
    scissor.extent = ext;
    vkCmdSetScissor(cmd, 0, 1, &scissor);

    if (splat_count_ > 0) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, draw_pipeline_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, draw_layout_,
                                0, 1, &draw_sets_[frame_index_], 0, nullptr);
        vkCmdDrawIndirect(cmd, indirect_buffer_.buffer, 0, 1, sizeof(VkDrawIndirectCommand));
    }

    ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), cmd);

    vkCmdEndRendering(cmd);

    cmd_transition_image(
        cmd, swap_img,
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
        VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, 0);

    vk_check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer");

    const VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    VkSemaphore render_finished = render_finished_semaphores_[image_index];

    VkSubmitInfo submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.waitSemaphoreCount = 1;
    submit.pWaitSemaphores = &frame.image_available;
    submit.pWaitDstStageMask = &wait_stage;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &cmd;
    submit.signalSemaphoreCount = 1;
    submit.pSignalSemaphores = &render_finished;
    vk_check(vkQueueSubmit(ctx_.graphics_queue(), 1, &submit, frame.in_flight), "vkQueueSubmit");

    VkSwapchainKHR swapchain = ctx_.swapchain();
    VkPresentInfoKHR present{};
    present.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
    present.waitSemaphoreCount = 1;
    present.pWaitSemaphores = &render_finished;
    present.swapchainCount = 1;
    present.pSwapchains = &swapchain;
    present.pImageIndices = &image_index;

    const VkResult present_res = vkQueuePresentKHR(ctx_.graphics_queue(), &present);
    if (present_res == VK_ERROR_OUT_OF_DATE_KHR || present_res == VK_SUBOPTIMAL_KHR) {
        framebuffer_resized_ = true;
    } else {
        vk_check(present_res, "vkQueuePresentKHR");
    }

    frame_index_ = (frame_index_ + 1u) % kMaxFramesInFlight;

    const auto t_end = std::chrono::steady_clock::now();
    const float ms = std::chrono::duration<float, std::milli>(t_end - t_start).count();
    return FrameStats{splat_count_, last_visible_splats_, ms};
}

}
