#include "core/memory_scene.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>

#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <nlohmann/json.hpp>

namespace memorysplat {
namespace {

constexpr float kShC0 = 0.28209479177387814f;

glm::vec4 rgb_to_sh_dc(const glm::vec3& rgb) {
    return glm::vec4((rgb - glm::vec3(0.5f)) / kShC0, 0.0f);
}

glm::quat look_at_rotation(const glm::vec3& eye, const glm::vec3& target) {
    const glm::mat4 view = glm::lookAt(eye, target, glm::vec3(0.0f, 1.0f, 0.0f));
    return glm::normalize(glm::quat_cast(glm::inverse(view)));
}

std::filesystem::path write_procedural_thumbnail(const std::string& name,
                                                 const glm::vec3& c_top,
                                                 const glm::vec3& c_bot,
                                                 const glm::vec3& c_accent) {
    const auto dir = std::filesystem::temp_directory_path() / "memorysplat_procedural_thumbs";
    std::filesystem::create_directories(dir);
    const auto path = dir / (name + ".ppm");
    if (std::filesystem::exists(path)) {
        return path;
    }

    constexpr int kW = 240;
    constexpr int kH = 150;
    std::ofstream out(path, std::ios::binary);
    out << "P6\n" << kW << " " << kH << "\n255\n";
    std::vector<uint8_t> pixels(static_cast<size_t>(kW * kH * 3));
    for (int y = 0; y < kH; ++y) {
        const float v = static_cast<float>(y) / static_cast<float>(kH - 1);
        for (int x = 0; x < kW; ++x) {
            const float u = static_cast<float>(x) / static_cast<float>(kW - 1);
            const float dx = u - 0.5f;
            const float dy = v - 0.5f;
            const float glow = std::exp(-(dx * dx + dy * dy) * 14.0f);
            const glm::vec3 base = glm::mix(c_top, c_bot, v);
            const glm::vec3 col = glm::clamp(base + c_accent * glow, glm::vec3(0.0f), glm::vec3(1.0f));
            const size_t idx = static_cast<size_t>((y * kW + x) * 3);
            pixels[idx + 0] = static_cast<uint8_t>(col.r * 255.0f);
            pixels[idx + 1] = static_cast<uint8_t>(col.g * 255.0f);
            pixels[idx + 2] = static_cast<uint8_t>(col.b * 255.0f);
        }
    }
    out.write(reinterpret_cast<const char*>(pixels.data()), static_cast<std::streamsize>(pixels.size()));
    return path;
}

}

VantagePointsManifest load_vantage_points_json(const std::filesystem::path& path) {
    std::ifstream file(path);
    if (!file) {
        throw std::runtime_error("Failed to open vantage_points.json: " + path.string());
    }

    const nlohmann::json j = nlohmann::json::parse(file);

    VantagePointsManifest manifest;
    manifest.schema_version = j.value("schema_version", 1);
    manifest.coordinate_frame = j.value("coordinate_frame", "y_up_right_handed");
    manifest.source_ply = j.value("source_ply", "scene.ply");
    manifest.splat_sources = j.value("splat_sources", "");

    const auto base_dir = path.parent_path();
    if (j.contains("vantage_points") && j["vantage_points"].is_array()) {
        for (const auto& entry : j["vantage_points"]) {
            VantagePoint vp;
            vp.id = entry.value("id", static_cast<uint32_t>(manifest.vantage_points.size()));
            vp.filename = entry.value("filename", "");
            vp.captured_at = entry.value("captured_at", "");
            const std::string thumb = entry.value("thumbnail", "");
            if (!thumb.empty()) {
                vp.thumbnail_path = base_dir / thumb;
            }
            vp.fov_y_deg = entry.value("fov_y_deg", 60.0f);

            const auto& pos = entry.at("position");
            vp.position = glm::vec3(pos.at(0).get<float>(),
                                    pos.at(1).get<float>(),
                                    pos.at(2).get<float>());

            const auto& rot = entry.at("rotation_xyzw");
            vp.rotation = glm::normalize(glm::quat(
                rot.at(3).get<float>(),
                rot.at(0).get<float>(),
                rot.at(1).get<float>(),
                rot.at(2).get<float>()));

            manifest.vantage_points.push_back(std::move(vp));
        }
    }

    return manifest;
}

std::vector<SplatSource> load_splat_sources_binary(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("Failed to open splat_sources.bin: " + path.string());
    }

    char magic[4]{};
    uint32_t version = 0;
    uint32_t num_splats = 0;
    uint32_t top_k = 0;
    file.read(magic, 4);
    file.read(reinterpret_cast<char*>(&version), sizeof(version));
    file.read(reinterpret_cast<char*>(&num_splats), sizeof(num_splats));
    file.read(reinterpret_cast<char*>(&top_k), sizeof(top_k));
    if (!file || std::memcmp(magic, "MSRC", 4) != 0 || version != 1 || top_k != 3) {
        throw std::runtime_error("Invalid splat_sources.bin header: " + path.string());
    }

    std::vector<SplatSource> sources(num_splats);
    if (num_splats > 0) {
        file.read(reinterpret_cast<char*>(sources.data()),
                  static_cast<std::streamsize>(sources.size() * sizeof(SplatSource)));
        if (static_cast<size_t>(file.gcount()) != sources.size() * sizeof(SplatSource)) {
            throw std::runtime_error("Truncated splat_sources.bin payload: " + path.string());
        }
    }
    return sources;
}

MemoryScene load_memory_scene(const std::filesystem::path& path,
                              const PlyLoadOptions& options) {
    if (std::filesystem::is_directory(path)) {
        const auto manifest_path = path / "vantage_points.json";
        VantagePointsManifest manifest;
        bool has_manifest = false;
        if (std::filesystem::exists(manifest_path)) {
            manifest = load_vantage_points_json(manifest_path);
            has_manifest = true;
        }

        const auto ply_path = path / manifest.source_ply;
        PlyLoadOptions effective_options = options;
        if (has_manifest && !effective_options.convert_z_up_to_y_up) {
            if (manifest.coordinate_frame == "z_up") {
                effective_options.convert_z_up_to_y_up = true;
            } else if (manifest.coordinate_frame == "opencv_y_down") {
                effective_options.flip_opencv_to_y_up = true;
            }
        }

        MemoryScene scene = load_splats_from_ply(ply_path, effective_options);
        scene.name = path.filename().string();
        scene.source_dir = path;
        scene.vantage_points = std::move(manifest.vantage_points);

        if (has_manifest && !manifest.splat_sources.empty()) {
            const auto sources_path = path / manifest.splat_sources;
            if (std::filesystem::exists(sources_path)) {
                auto loaded_sources = load_splat_sources_binary(sources_path);
                if (loaded_sources.size() == scene.splats.size()) {
                    scene.splat_sources = std::move(loaded_sources);
                }
            }
        }
        return scene;
    }

    return load_splats_from_ply(path, options);
}

MemoryScene make_procedural_test_scene() {
    MemoryScene scene;
    scene.name = "procedural_memory_room";
    scene.sh_degree = 1;

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> jitter(-0.04f, 0.04f);
    std::uniform_real_distribution<float> unit(0.0f, 1.0f);

    auto add_splat = [&](const glm::vec3& pos,
                         const glm::vec3& scale,
                         const glm::quat& rot,
                         float opacity,
                         const glm::vec3& rgb,
                         const glm::vec3& sh1_y = glm::vec3(0.0f)) {
        Splat s{};
        s.position_opacity = glm::vec4(pos, opacity);
        s.scale_pad = glm::vec4(scale, 0.0f);
        const glm::quat nrot = glm::normalize(rot);
        s.rotation_xyzw = glm::vec4(nrot.x, nrot.y, nrot.z, nrot.w);
        s.sh[0] = rgb_to_sh_dc(rgb);
        s.sh[1] = glm::vec4(sh1_y, 0.0f);
        scene.splats.push_back(s);
    };

    constexpr float kHalfW = 3.0f;
    constexpr float kHalfD = 3.0f;
    constexpr float kHeight = 2.8f;
    constexpr int kGrid = 26;

    for (int i = 0; i < kGrid; ++i) {
        for (int j = 0; j < kGrid; ++j) {
            const float u = (static_cast<float>(i) + 0.5f) / kGrid;
            const float v = (static_cast<float>(j) + 0.5f) / kGrid;
            const float x = (u * 2.0f - 1.0f) * kHalfW;
            const float z = (v * 2.0f - 1.0f) * kHalfD;
            const float y = v * kHeight;

            const float checker = ((i / 3 + j / 3) % 2 == 0) ? 0.16f : 0.22f;
            add_splat(
                glm::vec3(x + jitter(rng), 0.0f, z + jitter(rng)),
                glm::vec3(0.14f, 0.02f, 0.14f),
                glm::quat(1.0f, 0.0f, 0.0f, 0.0f),
                0.92f,
                glm::vec3(checker * 1.15f, checker * 0.95f, checker * 0.85f));

            add_splat(
                glm::vec3(x + jitter(rng), kHeight, z + jitter(rng)),
                glm::vec3(0.15f, 0.02f, 0.15f),
                glm::quat(1.0f, 0.0f, 0.0f, 0.0f),
                0.85f,
                glm::vec3(0.12f, 0.13f, 0.18f));

            add_splat(
                glm::vec3(x + jitter(rng), y, -kHalfD),
                glm::vec3(0.14f, 0.13f, 0.02f),
                glm::quat(1.0f, 0.0f, 0.0f, 0.0f),
                0.88f,
                glm::vec3(0.35f + 0.25f * u, 0.22f, 0.30f + 0.20f * (1.0f - v)),
                glm::vec3(0.08f, -0.04f, 0.10f));

            add_splat(
                glm::vec3(x + jitter(rng), y, kHalfD),
                glm::vec3(0.14f, 0.13f, 0.02f),
                glm::quat(1.0f, 0.0f, 0.0f, 0.0f),
                0.88f,
                glm::vec3(0.18f, 0.28f + 0.20f * u, 0.42f));

            add_splat(
                glm::vec3(-kHalfW, y, z + jitter(rng)),
                glm::vec3(0.02f, 0.13f, 0.14f),
                glm::quat(1.0f, 0.0f, 0.0f, 0.0f),
                0.88f,
                glm::vec3(0.55f * (1.0f - 0.3f * v), 0.24f, 0.18f));

            add_splat(
                glm::vec3(kHalfW, y, z + jitter(rng)),
                glm::vec3(0.02f, 0.13f, 0.14f),
                glm::quat(1.0f, 0.0f, 0.0f, 0.0f),
                0.88f,
                glm::vec3(0.18f, 0.42f * (1.0f - 0.25f * v), 0.38f));
        }
    }

    for (int i = 0; i < 1800; ++i) {
        const float theta = unit(rng) * 6.2831853f;
        const float cos_phi = unit(rng) * 2.0f - 1.0f;
        const float sin_phi = std::sqrt(std::max(0.0f, 1.0f - cos_phi * cos_phi));
        const float r = 0.25f + 0.65f * std::cbrt(unit(rng));

        const glm::vec3 pos(
            r * sin_phi * std::cos(theta),
            1.35f + r * cos_phi * 0.85f,
            r * sin_phi * std::sin(theta));
        const glm::vec3 warm = glm::mix(
            glm::vec3(1.0f, 0.78f, 0.38f),
            glm::vec3(0.95f, 0.35f, 0.58f),
            unit(rng));
        const glm::quat q = glm::quat(glm::vec3(unit(rng) * 3.14f, unit(rng) * 3.14f, 0.0f));
        add_splat(pos,
                  glm::vec3(0.03f + 0.05f * unit(rng), 0.02f + 0.04f * unit(rng), 0.03f + 0.05f * unit(rng)),
                  q,
                  0.32f + 0.45f * unit(rng),
                  warm,
                  glm::vec3(0.15f, 0.08f, -0.12f));
    }

    for (int i = 0; i < 900; ++i) {
        const float angle = unit(rng) * 6.2831853f;
        const float radius = 1.4f + 0.7f * unit(rng);
        const float h = 0.4f + 1.8f * unit(rng);
        const glm::vec3 pos(radius * std::cos(angle), h, radius * std::sin(angle));
        const glm::vec3 cool = glm::mix(
            glm::vec3(0.35f, 0.72f, 0.98f),
            glm::vec3(0.75f, 0.48f, 0.95f),
            unit(rng));
        add_splat(pos,
                  glm::vec3(0.05f, 0.14f, 0.05f),
                  glm::quat(1.0f, 0.0f, 0.0f, 0.0f),
                  0.22f + 0.25f * unit(rng),
                  cool);
    }

    const glm::vec3 center(0.0f, 1.35f, 0.0f);
    scene.vantage_points = {
        {0, "corner_sw.jpg", "2026-12-14T22:05:00-08:00",
         write_procedural_thumbnail("corner_sw", {0.20f, 0.16f, 0.28f}, {0.42f, 0.22f, 0.20f}, {0.95f, 0.65f, 0.35f}),
         glm::vec3(-2.1f, 1.55f, 2.1f), look_at_rotation(glm::vec3(-2.1f, 1.55f, 2.1f), center), 62.0f},
        {1, "corner_se.jpg", "2026-12-14T23:12:00-08:00",
         write_procedural_thumbnail("corner_se", {0.14f, 0.22f, 0.34f}, {0.18f, 0.38f, 0.36f}, {0.95f, 0.45f, 0.55f}),
         glm::vec3(2.1f, 1.45f, 2.0f), look_at_rotation(glm::vec3(2.1f, 1.45f, 2.0f), center), 60.0f},
        {2, "corner_ne.jpg", "2026-12-15T00:28:00-08:00",
         write_procedural_thumbnail("corner_ne", {0.18f, 0.26f, 0.42f}, {0.28f, 0.20f, 0.34f}, {0.45f, 0.78f, 0.98f}),
         glm::vec3(2.0f, 1.65f, -2.1f), look_at_rotation(glm::vec3(2.0f, 1.65f, -2.1f), center), 58.0f},
        {3, "corner_nw.jpg", "2026-12-15T01:44:00-08:00",
         write_procedural_thumbnail("corner_nw", {0.34f, 0.18f, 0.24f}, {0.22f, 0.18f, 0.32f}, {0.98f, 0.78f, 0.42f}),
         glm::vec3(-2.0f, 1.25f, -2.0f), look_at_rotation(glm::vec3(-2.0f, 1.25f, -2.0f), center), 64.0f},
    };

    scene.splat_sources.resize(scene.splats.size());
    for (size_t i = 0; i < scene.splats.size(); ++i) {
        const glm::vec3 p(scene.splats[i].position_opacity);
        std::array<std::pair<float, uint16_t>, 4> scores{};
        for (size_t v = 0; v < 4; ++v) {
            const float dist = std::max(glm::length(p - scene.vantage_points[v].position), 0.1f);
            scores[v] = {1.0f / (dist * dist), static_cast<uint16_t>(v)};
        }
        std::sort(scores.begin(), scores.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
        const float sum = scores[0].first + scores[1].first + scores[2].first;
        SplatSource src{};
        for (size_t k = 0; k < 3; ++k) {
            src.image_ids[k] = scores[k].second;
            src.weights[k] = static_cast<uint8_t>(std::round((scores[k].first / sum) * 255.0f));
        }
        scene.splat_sources[i] = src;
    }

    scene.bounds = compute_scene_bounds(scene.splats);
    return scene;
}

}
