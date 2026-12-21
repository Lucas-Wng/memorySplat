#pragma once

#include <cstdint>
#include <optional>

#include <glm/vec2.hpp>

#include "core/camera.hpp"
#include "core/splat_data.hpp"

namespace memorysplat {

std::optional<uint32_t> pick_splat_at_ndc(const MemoryScene& scene,
                                          const Camera& camera,
                                          glm::vec2 ndc,
                                          float aspect_ratio,
                                          float splat_scale = 1.0f,
                                          float opacity_multiplier = 1.0f);

}
