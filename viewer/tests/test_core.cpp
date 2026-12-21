#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <filesystem>
#include <fstream>

#include "core/camera.hpp"
#include "core/memory_scene.hpp"
#include "core/picking.hpp"
#include "core/ply_loader.hpp"

using namespace memorysplat;
using Catch::Approx;

TEST_CASE("PLY round-trip preserves splat attributes and SH channel layout", "[ply]") {
    std::vector<Splat> input(2);

    input[0].position_opacity = glm::vec4(1.25f, -2.5f, 3.75f, 0.8f);
    input[0].scale_pad = glm::vec4(0.05f, 0.12f, 0.25f, 0.0f);
    const glm::quat q0 = glm::normalize(glm::quat(0.7f, 0.3f, -0.4f, 0.5f));
    input[0].rotation_xyzw = glm::vec4(q0.x, q0.y, q0.z, q0.w);
    for (int i = 0; i < 16; ++i) {
        input[0].sh[i] = glm::vec4(0.1f * i, -0.05f * i, 0.02f * i, 0.0f);
    }

    input[1].position_opacity = glm::vec4(-4.0f, 0.5f, -1.5f, 0.15f);
    input[1].scale_pad = glm::vec4(0.4f, 0.02f, 0.08f, 0.0f);
    const glm::quat q1 = glm::normalize(glm::quat(0.2f, -0.8f, 0.1f, 0.5f));
    input[1].rotation_xyzw = glm::vec4(q1.x, q1.y, q1.z, q1.w);
    for (int i = 0; i < 16; ++i) {
        input[1].sh[i] = glm::vec4(-0.03f * i, 0.07f * i, -0.09f * i, 0.0f);
    }

    const auto tmp_path = std::filesystem::temp_directory_path() / "memorysplat_roundtrip_test.ply";
    write_splats_to_ply(tmp_path, input, 3);

    const MemoryScene loaded = load_splats_from_ply(tmp_path);
    std::filesystem::remove(tmp_path);

    REQUIRE(loaded.sh_degree == 3);
    REQUIRE(loaded.splats.size() == 2);

    for (size_t s = 0; s < 2; ++s) {
        CHECK(loaded.splats[s].position_opacity.x == Approx(input[s].position_opacity.x).margin(1e-5f));
        CHECK(loaded.splats[s].position_opacity.y == Approx(input[s].position_opacity.y).margin(1e-5f));
        CHECK(loaded.splats[s].position_opacity.z == Approx(input[s].position_opacity.z).margin(1e-5f));
        CHECK(loaded.splats[s].position_opacity.w == Approx(input[s].position_opacity.w).margin(1e-4f));

        CHECK(loaded.splats[s].scale_pad.x == Approx(input[s].scale_pad.x).margin(1e-5f));
        CHECK(loaded.splats[s].scale_pad.y == Approx(input[s].scale_pad.y).margin(1e-5f));
        CHECK(loaded.splats[s].scale_pad.z == Approx(input[s].scale_pad.z).margin(1e-5f));

        const float qdot = std::abs(glm::dot(loaded.splats[s].rotation_xyzw, input[s].rotation_xyzw));
        CHECK(qdot == Approx(1.0f).margin(1e-5f));

        for (int i = 0; i < 16; ++i) {
            CHECK(loaded.splats[s].sh[i].x == Approx(input[s].sh[i].x).margin(1e-5f));
            CHECK(loaded.splats[s].sh[i].y == Approx(input[s].sh[i].y).margin(1e-5f));
            CHECK(loaded.splats[s].sh[i].z == Approx(input[s].sh[i].z).margin(1e-5f));
        }
    }
}

TEST_CASE("OpenCV to Y-up flip transforms position, covariance, and SH identically", "[ply]") {
    Splat orig{};
    orig.position_opacity = glm::vec4(1.0f, 2.0f, 3.0f, 0.9f);
    orig.scale_pad = glm::vec4(0.1f, 0.2f, 0.3f, 0.0f);
    orig.rotation_xyzw = glm::vec4(0.0f, 0.0f, 0.0f, 1.0f);
    orig.sh[0] = glm::vec4(0.5f, 0.2f, 0.1f, 0.0f);
    orig.sh[1] = glm::vec4(0.3f, -0.1f, 0.2f, 0.0f);
    orig.sh[2] = glm::vec4(-0.4f, 0.2f, 0.1f, 0.0f);
    orig.sh[3] = glm::vec4(0.15f, 0.25f, -0.35f, 0.0f);

    const auto tmp_path = std::filesystem::temp_directory_path() / "memorysplat_flip_test.ply";
    write_splats_to_ply(tmp_path, {orig}, 1);

    PlyLoadOptions opts;
    opts.flip_opencv_to_y_up = true;
    const MemoryScene flipped = load_splats_from_ply(tmp_path, opts);
    std::filesystem::remove(tmp_path);

    REQUIRE(flipped.splats.size() == 1);
    const Splat& f = flipped.splats[0];
    CHECK(f.position_opacity.x == Approx(1.0f));
    CHECK(f.position_opacity.y == Approx(-2.0f));
    CHECK(f.position_opacity.z == Approx(-3.0f));
    CHECK(f.sh[1].x == Approx(-orig.sh[1].x));
    CHECK(f.sh[2].x == Approx(-orig.sh[2].x));
    CHECK(f.sh[3].x == Approx(orig.sh[3].x));
}

TEST_CASE("MemoryScene directory loads scene.ply and vantage_points.json", "[scene]") {
    const auto dir = std::filesystem::temp_directory_path() / "memorysplat_bundle_test";
    std::filesystem::create_directories(dir);

    const MemoryScene proc = make_procedural_test_scene();
    write_splats_to_ply(dir / "scene.ply", std::vector<Splat>(proc.splats.begin(), proc.splats.begin() + 10), 1);

    std::ofstream json_out(dir / "vantage_points.json");
    json_out << R"({
        "schema_version": 1,
        "coordinate_frame": "y_up_right_handed",
        "source_ply": "scene.ply",
        "vantage_points": [
            {
                "id": 7,
                "filename": "IMG_0042.jpg",
                "captured_at": "2026-12-14T23:45:00-08:00",
                "position": [1.0, 1.6, -2.0],
                "rotation_xyzw": [0.0, 0.0, 0.0, 1.0],
                "fov_y_deg": 65.0
            }
        ]
    })";
    json_out.close();

    const MemoryScene loaded = load_memory_scene(dir);
    std::filesystem::remove_all(dir);

    REQUIRE(loaded.splats.size() == 10);
    REQUIRE(loaded.vantage_points.size() == 1);
    CHECK(loaded.vantage_points[0].id == 7);
    CHECK(loaded.vantage_points[0].filename == "IMG_0042.jpg");
    CHECK(loaded.vantage_points[0].position.y == Approx(1.6f));
    CHECK(loaded.vantage_points[0].fov_y_deg == Approx(65.0f));
}

TEST_CASE("Camera free-roam and smooth fly-to vantage point", "[camera]") {
    Camera cam;
    cam.look_at(glm::vec3(0.0f, 1.0f, 5.0f), glm::vec3(0.0f, 1.0f, 0.0f), 60.0f);
    CHECK(cam.forward().z == Approx(-1.0f).margin(1e-4f));

    cam.apply_move(CameraMoveInput{1.0f, 0.0f, 0.0f, false}, 1.0f);
    CHECK(cam.position().z == Approx(5.0f - cam.move_speed()).margin(1e-4f));

    VantagePoint vp;
    vp.position = glm::vec3(2.0f, 2.0f, -1.0f);
    vp.rotation = glm::angleAxis(glm::radians(90.0f), glm::vec3(0.0f, 1.0f, 0.0f));
    vp.fov_y_deg = 72.0f;

    cam.fly_to(vp, 1.0f);
    CHECK(cam.is_flying());
    cam.update(0.5f);
    CHECK(cam.is_flying());
    cam.update(0.6f);
    CHECK_FALSE(cam.is_flying());
    CHECK(cam.position().x == Approx(2.0f).margin(1e-4f));
    CHECK(cam.position().y == Approx(2.0f).margin(1e-4f));
    CHECK(cam.position().z == Approx(-1.0f).margin(1e-4f));
    CHECK(cam.fov_y_deg() == Approx(72.0f).margin(1e-4f));
}

TEST_CASE("Ray picking selects closest visible splat along camera ray", "[picking]") {
    MemoryScene scene;
    Splat far_splat{};
    far_splat.position_opacity = glm::vec4(0.0f, 0.0f, -5.0f, 0.9f);
    far_splat.scale_pad = glm::vec4(0.2f, 0.2f, 0.2f, 0.0f);

    Splat near_splat{};
    near_splat.position_opacity = glm::vec4(0.0f, 0.0f, -2.0f, 0.9f);
    near_splat.scale_pad = glm::vec4(0.15f, 0.15f, 0.15f, 0.0f);

    Splat transparent_splat{};
    transparent_splat.position_opacity = glm::vec4(0.0f, 0.0f, -1.0f, 0.01f);
    transparent_splat.scale_pad = glm::vec4(0.5f, 0.5f, 0.5f, 0.0f);

    scene.splats = {far_splat, near_splat, transparent_splat};

    Camera cam;
    cam.look_at(glm::vec3(0.0f, 0.0f, 0.0f), glm::vec3(0.0f, 0.0f, -1.0f), 60.0f);

    const auto hit = pick_splat_at_ndc(scene, cam, glm::vec2(0.0f, 0.0f), 16.0f / 9.0f);
    REQUIRE(hit.has_value());
    CHECK(*hit == 1u);

    const auto miss = pick_splat_at_ndc(scene, cam, glm::vec2(0.95f, 0.95f), 16.0f / 9.0f);
    CHECK_FALSE(miss.has_value());
}

TEST_CASE("load_splat_sources_binary parses MSRC v1 records", "[scene]") {
    const auto tmp_path = std::filesystem::temp_directory_path() / "memorysplat_sources_test.bin";
    {
        std::ofstream out(tmp_path, std::ios::binary);
        const char magic[4] = {'M', 'S', 'R', 'C'};
        const uint32_t version = 1;
        const uint32_t count = 2;
        const uint32_t top_k = 3;
        out.write(magic, 4);
        out.write(reinterpret_cast<const char*>(&version), 4);
        out.write(reinterpret_cast<const char*>(&count), 4);
        out.write(reinterpret_cast<const char*>(&top_k), 4);

        SplatSource s0{};
        s0.image_ids = {3, 1, 2};
        s0.weights = {150, 75, 30};
        SplatSource s1{};
        s1.image_ids = {0, kInvalidVantageId, kInvalidVantageId};
        s1.weights = {255, 0, 0};
        out.write(reinterpret_cast<const char*>(&s0), sizeof(s0));
        out.write(reinterpret_cast<const char*>(&s1), sizeof(s1));
    }

    const auto loaded = load_splat_sources_binary(tmp_path);
    std::filesystem::remove(tmp_path);

    REQUIRE(loaded.size() == 2);
    CHECK(loaded[0].image_ids == std::array<uint16_t, 3>{3, 1, 2});
    CHECK(loaded[0].weights == std::array<uint8_t, 3>{150, 75, 30});
    CHECK(loaded[1].image_ids[0] == 0);
    CHECK(loaded[1].image_ids[1] == kInvalidVantageId);
}
