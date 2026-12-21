#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include "core/ply_loader.hpp"
#include "core/splat_data.hpp"

namespace memorysplat {

struct VantagePointsManifest {
    int schema_version = 1;
    std::string coordinate_frame = "y_up_right_handed";
    std::string source_ply = "scene.ply";
    std::string splat_sources;
    std::vector<VantagePoint> vantage_points;
};

VantagePointsManifest load_vantage_points_json(const std::filesystem::path& path);

std::vector<SplatSource> load_splat_sources_binary(const std::filesystem::path& path);

MemoryScene load_memory_scene(const std::filesystem::path& path,
                              const PlyLoadOptions& options = {});

MemoryScene make_procedural_test_scene();

}
