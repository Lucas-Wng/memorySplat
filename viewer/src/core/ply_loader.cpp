#include "core/ply_loader.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include <glm/gtc/quaternion.hpp>

namespace memorysplat {
namespace {

enum class PlyScalarType {
    Float32,
    Float64,
    UInt8,
    Int8,
    UInt16,
    Int16,
    UInt32,
    Int32,
};

struct PlyProperty {
    std::string name;
    PlyScalarType type;
    size_t byte_offset;
    size_t byte_size;
};

PlyScalarType parse_scalar_type(const std::string& token) {
    if (token == "float" || token == "float32") return PlyScalarType::Float32;
    if (token == "double" || token == "float64") return PlyScalarType::Float64;
    if (token == "uchar" || token == "uint8") return PlyScalarType::UInt8;
    if (token == "char" || token == "int8") return PlyScalarType::Int8;
    if (token == "ushort" || token == "uint16") return PlyScalarType::UInt16;
    if (token == "short" || token == "int16") return PlyScalarType::Int16;
    if (token == "uint" || token == "uint32") return PlyScalarType::UInt32;
    if (token == "int" || token == "int32") return PlyScalarType::Int32;
    throw std::runtime_error("Unsupported PLY scalar type: " + token);
}

size_t scalar_type_size(PlyScalarType type) {
    switch (type) {
        case PlyScalarType::Float32: return 4;
        case PlyScalarType::Float64: return 8;
        case PlyScalarType::UInt8: return 1;
        case PlyScalarType::Int8: return 1;
        case PlyScalarType::UInt16: return 2;
        case PlyScalarType::Int16: return 2;
        case PlyScalarType::UInt32: return 4;
        case PlyScalarType::Int32: return 4;
    }
    return 0;
}

float read_scalar_as_float(const char* ptr, PlyScalarType type) {
    switch (type) {
        case PlyScalarType::Float32: {
            float v;
            std::memcpy(&v, ptr, sizeof(v));
            return v;
        }
        case PlyScalarType::Float64: {
            double v;
            std::memcpy(&v, ptr, sizeof(v));
            return static_cast<float>(v);
        }
        case PlyScalarType::UInt8: {
            uint8_t v;
            std::memcpy(&v, ptr, sizeof(v));
            return static_cast<float>(v);
        }
        case PlyScalarType::Int8: {
            int8_t v;
            std::memcpy(&v, ptr, sizeof(v));
            return static_cast<float>(v);
        }
        case PlyScalarType::UInt16: {
            uint16_t v;
            std::memcpy(&v, ptr, sizeof(v));
            return static_cast<float>(v);
        }
        case PlyScalarType::Int16: {
            int16_t v;
            std::memcpy(&v, ptr, sizeof(v));
            return static_cast<float>(v);
        }
        case PlyScalarType::UInt32: {
            uint32_t v;
            std::memcpy(&v, ptr, sizeof(v));
            return static_cast<float>(v);
        }
        case PlyScalarType::Int32: {
            int32_t v;
            std::memcpy(&v, ptr, sizeof(v));
            return static_cast<float>(v);
        }
    }
    return 0.0f;
}

float sigmoid(float x) {
    if (x >= 0.0f) {
        const float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = std::exp(x);
    return z / (1.0f + z);
}

float logit(float p) {
    const float clamped = std::clamp(p, 1e-6f, 1.0f - 1e-6f);
    return std::log(clamped / (1.0f - clamped));
}

constexpr std::array<float, 16> kShFlipX180Signs = {
    1.0f,
    -1.0f, -1.0f,  1.0f,
    -1.0f,  1.0f,  1.0f, -1.0f,  1.0f,
    -1.0f,  1.0f, -1.0f, -1.0f,  1.0f, -1.0f,  1.0f
};

void apply_opencv_to_y_up(Splat& splat) {
    splat.position_opacity.y = -splat.position_opacity.y;
    splat.position_opacity.z = -splat.position_opacity.z;

    const glm::quat q_orig(
        splat.rotation_xyzw.w,
        splat.rotation_xyzw.x,
        splat.rotation_xyzw.y,
        splat.rotation_xyzw.z);
    const glm::quat q_flip(0.0f, 1.0f, 0.0f, 0.0f);
    const glm::quat q_new = glm::normalize(q_flip * q_orig);
    splat.rotation_xyzw = glm::vec4(q_new.x, q_new.y, q_new.z, q_new.w);

    for (size_t i = 0; i < 16; ++i) {
        splat.sh[i] *= kShFlipX180Signs[i];
        splat.sh[i].w = 0.0f;
    }
}

void apply_z_up_to_y_up(Splat& splat) {
    const float y = splat.position_opacity.y;
    const float z = splat.position_opacity.z;
    splat.position_opacity.y = z;
    splat.position_opacity.z = -y;

    const glm::quat q_orig(
        splat.rotation_xyzw.w,
        splat.rotation_xyzw.x,
        splat.rotation_xyzw.y,
        splat.rotation_xyzw.z);
    constexpr float kInvSqrt2 = 0.7071067811865476f;
    const glm::quat q_rot(kInvSqrt2, -kInvSqrt2, 0.0f, 0.0f);
    const glm::quat q_new = glm::normalize(q_rot * q_orig);
    splat.rotation_xyzw = glm::vec4(q_new.x, q_new.y, q_new.z, q_new.w);

    const glm::vec4 sh1 = splat.sh[1];
    const glm::vec4 sh2 = splat.sh[2];
    splat.sh[1] = -sh2;
    splat.sh[2] = sh1;
    splat.sh[1].w = 0.0f;
    splat.sh[2].w = 0.0f;
}

uint32_t sh_degree_from_rest_count(size_t rest_count) {
    if (rest_count >= 45) return 3;
    if (rest_count >= 24) return 2;
    if (rest_count >= 9) return 1;
    return 0;
}

size_t sh_rest_count_for_degree(uint32_t degree) {
    switch (degree) {
        case 0: return 0;
        case 1: return 9;
        case 2: return 24;
        default: return 45;
    }
}

}

SceneBounds compute_scene_bounds(const std::vector<Splat>& splats) {
    SceneBounds bounds{};
    if (splats.empty()) {
        return bounds;
    }

    glm::vec3 min_c(std::numeric_limits<float>::max());
    glm::vec3 max_c(std::numeric_limits<float>::lowest());
    glm::dvec3 sum(0.0);

    for (const auto& s : splats) {
        const glm::vec3 p(s.position_opacity);
        min_c = glm::min(min_c, p);
        max_c = glm::max(max_c, p);
        sum += glm::dvec3(p);
    }

    bounds.min_corner = min_c;
    bounds.max_corner = max_c;
    bounds.centroid = glm::vec3(sum / static_cast<double>(splats.size()));
    return bounds;
}

MemoryScene load_splats_from_ply(const std::filesystem::path& path,
                                 const PlyLoadOptions& options) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("Failed to open PLY file: " + path.string());
    }

    std::string line;
    if (!std::getline(file, line)) {
        throw std::runtime_error("Empty PLY file: " + path.string());
    }
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line != "ply") {
        throw std::runtime_error("Invalid PLY magic header in: " + path.string());
    }

    bool is_binary_le = false;
    bool is_ascii = false;
    bool in_vertex_element = false;
    size_t vertex_count = 0;
    size_t vertex_stride = 0;
    std::vector<PlyProperty> properties;

    while (std::getline(file, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line == "end_header") {
            break;
        }
        std::istringstream iss(line);
        std::string keyword;
        iss >> keyword;

        if (keyword == "format") {
            std::string fmt;
            iss >> fmt;
            if (fmt == "binary_little_endian") {
                is_binary_le = true;
            } else if (fmt == "ascii") {
                is_ascii = true;
            } else {
                throw std::runtime_error("Unsupported PLY format: " + fmt);
            }
        } else if (keyword == "element") {
            std::string elem_name;
            size_t count = 0;
            iss >> elem_name >> count;
            in_vertex_element = (elem_name == "vertex");
            if (in_vertex_element) {
                vertex_count = count;
            }
        } else if (keyword == "property" && in_vertex_element) {
            std::string type_tok;
            std::string prop_name;
            iss >> type_tok;
            if (type_tok == "list") {
                throw std::runtime_error("List properties in vertex element are unsupported");
            }
            iss >> prop_name;
            const PlyScalarType st = parse_scalar_type(type_tok);
            const size_t sz = scalar_type_size(st);
            properties.push_back(PlyProperty{prop_name, st, vertex_stride, sz});
            vertex_stride += sz;
        }
    }

    if (!is_binary_le && !is_ascii) {
        throw std::runtime_error("PLY header missing format directive");
    }

    std::unordered_map<std::string, size_t> prop_index;
    prop_index.reserve(properties.size());
    for (size_t i = 0; i < properties.size(); ++i) {
        prop_index[properties[i].name] = i;
    }

    auto find_prop = [&](const std::string& name) -> int {
        const auto it = prop_index.find(name);
        return it == prop_index.end() ? -1 : static_cast<int>(it->second);
    };

    const int idx_x = find_prop("x");
    const int idx_y = find_prop("y");
    const int idx_z = find_prop("z");
    if (idx_x < 0 || idx_y < 0 || idx_z < 0) {
        throw std::runtime_error("PLY missing required x/y/z vertex properties");
    }

    const int idx_opacity = find_prop("opacity");
    const std::array<int, 3> idx_scale = {
        find_prop("scale_0"), find_prop("scale_1"), find_prop("scale_2")
    };
    const std::array<int, 4> idx_rot = {
        find_prop("rot_0"), find_prop("rot_1"), find_prop("rot_2"), find_prop("rot_3")
    };
    const std::array<int, 3> idx_dc = {
        find_prop("f_dc_0"), find_prop("f_dc_1"), find_prop("f_dc_2")
    };
    const std::array<int, 3> idx_rgb = {
        find_prop("red"), find_prop("green"), find_prop("blue")
    };

    std::array<int, 45> idx_rest;
    idx_rest.fill(-1);
    size_t rest_present = 0;
    for (size_t i = 0; i < 45; ++i) {
        const int idx = find_prop("f_rest_" + std::to_string(i));
        if (idx >= 0) {
            idx_rest[i] = idx;
            rest_present = i + 1;
        }
    }

    const uint32_t sh_degree = sh_degree_from_rest_count(rest_present);
    const size_t rest_per_channel = sh_rest_count_for_degree(sh_degree) / 3;

    MemoryScene scene;
    scene.name = path.stem().string();
    scene.sh_degree = sh_degree;
    scene.splats.resize(vertex_count);

    constexpr float kShC0 = 0.28209479177387814f;

    auto populate_splat = [&](size_t i, auto&& get_value) {
        Splat& s = scene.splats[i];
        const float px = get_value(idx_x);
        const float py = get_value(idx_y);
        const float pz = get_value(idx_z);
        const float opacity = idx_opacity >= 0 ? sigmoid(get_value(idx_opacity)) : 1.0f;
        s.position_opacity = glm::vec4(px, py, pz, opacity);

        if (idx_scale[0] >= 0 && idx_scale[1] >= 0 && idx_scale[2] >= 0) {
            s.scale_pad = glm::vec4(
                std::exp(get_value(idx_scale[0])),
                std::exp(get_value(idx_scale[1])),
                std::exp(get_value(idx_scale[2])),
                0.0f);
        } else {
            s.scale_pad = glm::vec4(0.01f, 0.01f, 0.01f, 0.0f);
        }

        if (idx_rot[0] >= 0 && idx_rot[1] >= 0 && idx_rot[2] >= 0 && idx_rot[3] >= 0) {
            const glm::quat q = glm::normalize(glm::quat(
                get_value(idx_rot[0]),
                get_value(idx_rot[1]),
                get_value(idx_rot[2]),
                get_value(idx_rot[3])));
            s.rotation_xyzw = glm::vec4(q.x, q.y, q.z, q.w);
        } else {
            s.rotation_xyzw = glm::vec4(0.0f, 0.0f, 0.0f, 1.0f);
        }

        if (idx_dc[0] >= 0 && idx_dc[1] >= 0 && idx_dc[2] >= 0) {
            s.sh[0] = glm::vec4(
                get_value(idx_dc[0]),
                get_value(idx_dc[1]),
                get_value(idx_dc[2]),
                0.0f);
        } else if (idx_rgb[0] >= 0 && idx_rgb[1] >= 0 && idx_rgb[2] >= 0) {
            s.sh[0] = glm::vec4(
                (get_value(idx_rgb[0]) / 255.0f - 0.5f) / kShC0,
                (get_value(idx_rgb[1]) / 255.0f - 0.5f) / kShC0,
                (get_value(idx_rgb[2]) / 255.0f - 0.5f) / kShC0,
                0.0f);
        }

        // Standard 3DGS PLY stores f_rest channel-major: [R0..Rk-1, G0..Gk-1, B0..Bk-1].
        for (size_t c = 0; c < rest_per_channel; ++c) {
            const int ir = idx_rest[c];
            const int ig = idx_rest[rest_per_channel + c];
            const int ib = idx_rest[2 * rest_per_channel + c];
            s.sh[c + 1] = glm::vec4(
                ir >= 0 ? get_value(ir) : 0.0f,
                ig >= 0 ? get_value(ig) : 0.0f,
                ib >= 0 ? get_value(ib) : 0.0f,
                0.0f);
        }

        if (options.convert_z_up_to_y_up) {
            apply_z_up_to_y_up(s);
        } else if (options.flip_opencv_to_y_up) {
            apply_opencv_to_y_up(s);
        }
    };

    if (is_binary_le) {
        std::vector<char> buffer(vertex_count * vertex_stride);
        file.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
        if (static_cast<size_t>(file.gcount()) != buffer.size()) {
            throw std::runtime_error("Truncated binary PLY vertex payload in: " + path.string());
        }

        for (size_t i = 0; i < vertex_count; ++i) {
            const char* row = buffer.data() + i * vertex_stride;
            populate_splat(i, [&](int p_idx) -> float {
                const auto& prop = properties[static_cast<size_t>(p_idx)];
                return read_scalar_as_float(row + prop.byte_offset, prop.type);
            });
        }
    } else {
        std::vector<float> row_vals(properties.size());
        for (size_t i = 0; i < vertex_count; ++i) {
            if (!std::getline(file, line)) {
                throw std::runtime_error("Truncated ASCII PLY vertex payload in: " + path.string());
            }
            std::istringstream iss(line);
            for (size_t p = 0; p < properties.size(); ++p) {
                iss >> row_vals[p];
            }
            populate_splat(i, [&](int p_idx) -> float {
                return row_vals[static_cast<size_t>(p_idx)];
            });
        }
    }

    scene.bounds = compute_scene_bounds(scene.splats);
    return scene;
}

void write_splats_to_ply(const std::filesystem::path& path,
                         const std::vector<Splat>& splats,
                         uint32_t sh_degree) {
    const uint32_t clamped_degree = std::min(sh_degree, 3u);
    const size_t rest_count = sh_rest_count_for_degree(clamped_degree);
    const size_t rest_per_channel = rest_count / 3;

    std::ofstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("Failed to open PLY for writing: " + path.string());
    }

    std::ostringstream header;
    header << "ply\n"
           << "format binary_little_endian 1.0\n"
           << "element vertex " << splats.size() << "\n"
           << "property float x\n"
           << "property float y\n"
           << "property float z\n"
           << "property float f_dc_0\n"
           << "property float f_dc_1\n"
           << "property float f_dc_2\n";
    for (size_t i = 0; i < rest_count; ++i) {
        header << "property float f_rest_" << i << "\n";
    }
    header << "property float opacity\n"
           << "property float scale_0\n"
           << "property float scale_1\n"
           << "property float scale_2\n"
           << "property float rot_0\n"
           << "property float rot_1\n"
           << "property float rot_2\n"
           << "property float rot_3\n"
           << "end_header\n";

    const std::string header_str = header.str();
    file.write(header_str.data(), static_cast<std::streamsize>(header_str.size()));

    std::vector<float> row(14 + rest_count);
    for (const auto& s : splats) {
        size_t offset = 0;
        row[offset++] = s.position_opacity.x;
        row[offset++] = s.position_opacity.y;
        row[offset++] = s.position_opacity.z;
        row[offset++] = s.sh[0].x;
        row[offset++] = s.sh[0].y;
        row[offset++] = s.sh[0].z;

        for (size_t c = 0; c < rest_per_channel; ++c) {
            row[offset + c] = s.sh[c + 1].x;
            row[offset + rest_per_channel + c] = s.sh[c + 1].y;
            row[offset + 2 * rest_per_channel + c] = s.sh[c + 1].z;
        }
        offset += rest_count;

        row[offset++] = logit(s.position_opacity.w);
        row[offset++] = std::log(std::max(s.scale_pad.x, 1e-6f));
        row[offset++] = std::log(std::max(s.scale_pad.y, 1e-6f));
        row[offset++] = std::log(std::max(s.scale_pad.z, 1e-6f));
        row[offset++] = s.rotation_xyzw.w;
        row[offset++] = s.rotation_xyzw.x;
        row[offset++] = s.rotation_xyzw.y;
        row[offset++] = s.rotation_xyzw.z;

        file.write(reinterpret_cast<const char*>(row.data()),
                   static_cast<std::streamsize>(row.size() * sizeof(float)));
    }
}

}
