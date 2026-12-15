#pragma once

#include <cstdint>
#include <functional>

#include <glm/vec3.hpp>

#include "core/camera.hpp"
#include "core/splat_data.hpp"

namespace memorysplat {

struct RenderSettings {
    float splat_scale = 1.0f;
    float opacity_multiplier = 1.0f;
    int max_sh_degree = 3;
    glm::vec3 background_color{0.02f, 0.02f, 0.03f};
};

struct FrameStats {
    uint32_t total_splats = 0;
    uint32_t visible_splats = 0;
    float frame_time_ms = 0.0f;
};

class ISplatRenderer {
public:
    virtual ~ISplatRenderer() = default;
    virtual void upload_scene(const MemoryScene& scene) = 0;
    virtual void resize(uint32_t width, uint32_t height) = 0;
    virtual FrameStats render_frame(const Camera& camera,
                                    const RenderSettings& settings,
                                    const std::function<void()>& draw_ui) = 0;
};

}
