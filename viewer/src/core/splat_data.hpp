#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include <glm/gtc/quaternion.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>

namespace memorysplat {

inline constexpr uint16_t kInvalidVantageId = 0xFFFF;

struct alignas(16) Splat {
    glm::vec4 position_opacity{0.0f, 0.0f, 0.0f, 1.0f};
    glm::vec4 scale_pad{0.01f, 0.01f, 0.01f, 0.0f};
    glm::vec4 rotation_xyzw{0.0f, 0.0f, 0.0f, 1.0f};
    glm::vec4 sh[16]{};
};

static_assert(sizeof(Splat) == 304);
static_assert(alignof(Splat) == 16);

struct SplatSource {
    std::array<uint16_t, 3> image_ids{kInvalidVantageId, kInvalidVantageId, kInvalidVantageId};
    uint16_t pad0 = 0;
    std::array<uint8_t, 3> weights{0, 0, 0};
    uint8_t pad1 = 0;
};

static_assert(sizeof(SplatSource) == 12);

struct VantagePoint {
    uint32_t id = 0;
    std::string filename;
    std::string captured_at;
    std::filesystem::path thumbnail_path;
    glm::vec3 position{0.0f};
    glm::quat rotation{1.0f, 0.0f, 0.0f, 0.0f};
    float fov_y_deg = 60.0f;
};

struct SceneBounds {
    glm::vec3 min_corner{0.0f};
    glm::vec3 max_corner{0.0f};
    glm::vec3 centroid{0.0f};
};

struct MemoryScene {
    std::string name;
    std::filesystem::path source_dir;
    std::vector<Splat> splats;
    std::vector<SplatSource> splat_sources;
    std::vector<VantagePoint> vantage_points;
    uint32_t sh_degree = 0;
    SceneBounds bounds{};
};

SceneBounds compute_scene_bounds(const std::vector<Splat>& splats);

}
