#pragma once

#include <cstdint>
#include <filesystem>
#include <vector>

#include "core/splat_data.hpp"

namespace memorysplat {

struct PlyLoadOptions {
    bool flip_opencv_to_y_up = false;
    bool convert_z_up_to_y_up = false;
};

MemoryScene load_splats_from_ply(const std::filesystem::path& path,
                                 const PlyLoadOptions& options = {});

void write_splats_to_ply(const std::filesystem::path& path,
                         const std::vector<Splat>& splats,
                         uint32_t sh_degree = 3);

}
