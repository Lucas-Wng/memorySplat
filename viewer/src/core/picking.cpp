#include "core/picking.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include <glm/geometric.hpp>

namespace memorysplat {

std::optional<uint32_t> pick_splat_at_ndc(const MemoryScene& scene,
                                          const Camera& camera,
                                          glm::vec2 ndc,
                                          float aspect_ratio,
                                          float splat_scale,
                                          float opacity_multiplier) {
    if (scene.splats.empty()) {
        return std::nullopt;
    }

    const float tan_half_fov_y = std::tan(glm::radians(camera.fov_y_deg()) * 0.5f);
    const float tan_half_fov_x = tan_half_fov_y * std::max(aspect_ratio, 1e-4f);

    const glm::vec3 origin = camera.position();
    const glm::vec3 ray_dir = glm::normalize(
        camera.forward() +
        camera.right() * (ndc.x * tan_half_fov_x) +
        camera.up() * (ndc.y * tan_half_fov_y));

    const float min_t = std::max(camera.near_plane(), 0.05f);
    float best_t = std::numeric_limits<float>::max();
    std::optional<uint32_t> best_idx;

    for (uint32_t i = 0; i < static_cast<uint32_t>(scene.splats.size()); ++i) {
        const Splat& s = scene.splats[i];
        if (s.position_opacity.w * opacity_multiplier < 0.08f) {
            continue;
        }

        const glm::vec3 to_splat = glm::vec3(s.position_opacity) - origin;
        const float t = glm::dot(to_splat, ray_dir);
        if (t <= min_t || t >= best_t) {
            continue;
        }

        const float max_scale = std::max({s.scale_pad.x, s.scale_pad.y, s.scale_pad.z});
        const float radius = std::max(max_scale * splat_scale * 2.5f, 0.015f);
        const float perp_sq = glm::dot(to_splat, to_splat) - t * t;
        if (perp_sq <= radius * radius) {
            best_t = t;
            best_idx = i;
        }
    }

    return best_idx;
}

}
