#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <optional>
#include <string>

#include <GLFW/glfw3.h>
#include <imgui.h>
#include <imgui_impl_glfw.h>

#include "core/camera.hpp"
#include "core/memory_scene.hpp"
#include "core/picking.hpp"
#include "core/ply_loader.hpp"
#include "rhi/renderer.hpp"
#include "vulkan/vk_splat_renderer.hpp"

namespace {

struct AppState {
    memorysplat::Camera camera;
    memorysplat::VkSplatRenderer* renderer = nullptr;
    bool cursor_captured = false;
    bool first_mouse = true;
    double last_mouse_x = 0.0;
    double last_mouse_y = 0.0;
    bool show_hud = true;
    int active_vp_index = -1;
    std::optional<uint32_t> inspected_splat;
    bool show_inspector = false;
};

void set_cursor_captured(GLFWwindow* window, AppState& state, bool captured) {
    state.cursor_captured = captured;
    state.first_mouse = true;
    glfwSetInputMode(window, GLFW_CURSOR, captured ? GLFW_CURSOR_DISABLED : GLFW_CURSOR_NORMAL);
    if (glfwRawMouseMotionSupported()) {
        glfwSetInputMode(window, GLFW_RAW_MOUSE_MOTION, captured ? GLFW_TRUE : GLFW_FALSE);
    }
    ImGuiIO& io = ImGui::GetIO();
    if (captured) {
        io.ConfigFlags |= ImGuiConfigFlags_NoMouse;
    } else {
        io.ConfigFlags &= ~ImGuiConfigFlags_NoMouse;
    }
}

struct CliOptions {
    std::filesystem::path scene_path;
    std::filesystem::path export_ply_path;
    bool procedural = false;
    bool flip_y_down = false;
    bool z_up = false;
    int benchmark_frames = 0;
};

CliOptions parse_cli(int argc, char** argv) {
    CliOptions opts;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--procedural") {
            opts.procedural = true;
        } else if (arg == "--flip-y-down") {
            opts.flip_y_down = true;
        } else if (arg == "--z-up") {
            opts.z_up = true;
        } else if (arg == "--benchmark-frames" && i + 1 < argc) {
            opts.benchmark_frames = std::stoi(argv[++i]);
        } else if (arg == "--export-ply" && i + 1 < argc) {
            opts.export_ply_path = argv[++i];
        } else if (!arg.empty() && arg[0] != '-') {
            opts.scene_path = arg;
        }
    }
    if (opts.scene_path.empty()) {
        opts.procedural = true;
    }
    return opts;
}

void reset_camera_for_scene(memorysplat::Camera& cam, const memorysplat::MemoryScene& scene) {
    if (!scene.vantage_points.empty()) {
        const auto& vp = scene.vantage_points[0];
        cam.set_pose(vp.position, vp.rotation, vp.fov_y_deg);
        return;
    }
    const glm::vec3 extent = scene.bounds.max_corner - scene.bounds.min_corner;
    const float radius = std::max(glm::length(extent) * 0.5f, 1.0f);
    cam.look_at(scene.bounds.centroid + glm::vec3(0.0f, radius * 0.25f, radius * 1.1f),
                scene.bounds.centroid,
                60.0f);
}

}

int main(int argc, char** argv) {
    try {
        const CliOptions opts = parse_cli(argc, argv);

        memorysplat::MemoryScene scene;
        if (opts.procedural) {
            scene = memorysplat::make_procedural_test_scene();
        } else {
            memorysplat::PlyLoadOptions ply_opts;
            ply_opts.flip_opencv_to_y_up = opts.flip_y_down;
            ply_opts.convert_z_up_to_y_up = opts.z_up;
            scene = memorysplat::load_memory_scene(opts.scene_path, ply_opts);
        }

        if (!opts.export_ply_path.empty()) {
            if (opts.export_ply_path.has_parent_path()) {
                std::filesystem::create_directories(opts.export_ply_path.parent_path());
            }
            memorysplat::write_splats_to_ply(opts.export_ply_path, scene.splats, scene.sh_degree);
            std::cout << "Exported " << scene.splats.size() << " splats to " << opts.export_ply_path << "\n";
            return EXIT_SUCCESS;
        }

        if (!glfwInit()) {
            std::cerr << "Failed to initialize GLFW\n";
            return EXIT_FAILURE;
        }

        glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
        GLFWwindow* window = glfwCreateWindow(1280, 720, "MemorySplat Viewer", nullptr, nullptr);
        if (!window) {
            glfwTerminate();
            std::cerr << "Failed to create GLFW window\n";
            return EXIT_FAILURE;
        }

#ifdef NDEBUG
        constexpr bool kEnableValidation = false;
#else
        constexpr bool kEnableValidation = true;
#endif

        auto renderer = std::make_unique<memorysplat::VkSplatRenderer>(
            window,
            std::filesystem::path(MEMORYSPLAT_SHADER_DIR),
            kEnableValidation);
        renderer->upload_scene(scene);

        AppState state;
        state.renderer = renderer.get();
        reset_camera_for_scene(state.camera, scene);
        if (!scene.vantage_points.empty()) {
            state.active_vp_index = 0;
        }

        glfwSetWindowUserPointer(window, &state);
        if (opts.benchmark_frames == 0) {
            set_cursor_captured(window, state, true);
        }
        glfwSetFramebufferSizeCallback(window, [](GLFWwindow* win, int w, int h) {
            auto* st = static_cast<AppState*>(glfwGetWindowUserPointer(win));
            if (st && st->renderer && w > 0 && h > 0) {
                st->renderer->resize(static_cast<uint32_t>(w), static_cast<uint32_t>(h));
            }
        });
        glfwSetScrollCallback(window, [](GLFWwindow* win, double xoff, double yoff) {
            ImGui_ImplGlfw_ScrollCallback(win, xoff, yoff);
            auto* st = static_cast<AppState*>(glfwGetWindowUserPointer(win));
            if (!st) return;
            if (!st->cursor_captured && ImGui::GetIO().WantCaptureMouse) return;
            st->camera.adjust_speed(static_cast<float>(yoff));
        });
        glfwSetMouseButtonCallback(window, [](GLFWwindow* win, int button, int action, int mods) {
            ImGui_ImplGlfw_MouseButtonCallback(win, button, action, mods);
            auto* st = static_cast<AppState*>(glfwGetWindowUserPointer(win));
            if (!st || action != GLFW_PRESS) return;
            if (!st->cursor_captured && !ImGui::GetIO().WantCaptureMouse &&
                (button == GLFW_MOUSE_BUTTON_LEFT || button == GLFW_MOUSE_BUTTON_RIGHT)) {
                set_cursor_captured(win, *st, true);
            }
        });
        glfwSetCursorPosCallback(window, [](GLFWwindow* win, double xpos, double ypos) {
            ImGui_ImplGlfw_CursorPosCallback(win, xpos, ypos);
            auto* st = static_cast<AppState*>(glfwGetWindowUserPointer(win));
            if (!st || !st->cursor_captured) return;
            if (st->first_mouse) {
                st->last_mouse_x = xpos;
                st->last_mouse_y = ypos;
                st->first_mouse = false;
                return;
            }
            const double dx = xpos - st->last_mouse_x;
            const double dy = ypos - st->last_mouse_y;
            st->last_mouse_x = xpos;
            st->last_mouse_y = ypos;
            constexpr float kSensitivity = 0.0025f;
            st->camera.apply_look_delta(static_cast<float>(-dx) * kSensitivity,
                                        static_cast<float>(-dy) * kSensitivity);
        });

        memorysplat::RenderSettings settings;
        settings.max_sh_degree = static_cast<int>(scene.sh_degree);

        bool tab_was_down = false;
        bool esc_was_down = false;
        bool prev_vp_down = false;
        bool next_vp_down = false;
        bool inspect_was_down = false;
        bool num_was_down[3] = {false, false, false};
        auto last_time = std::chrono::steady_clock::now();
        memorysplat::FrameStats latest_stats{};
        int rendered_frames = 0;
        double total_ms = 0.0;

        while (!glfwWindowShouldClose(window)) {
            glfwPollEvents();

            const auto now = std::chrono::steady_clock::now();
            const float dt = std::min(std::chrono::duration<float>(now - last_time).count(), 0.1f);
            last_time = now;

            const bool tab_down = glfwGetKey(window, GLFW_KEY_TAB) == GLFW_PRESS ||
                                  glfwGetKey(window, GLFW_KEY_H) == GLFW_PRESS;
            if (tab_down && !tab_was_down && !ImGui::GetIO().WantCaptureKeyboard) {
                state.show_hud = !state.show_hud;
            }
            tab_was_down = tab_down;

            const bool esc_down = glfwGetKey(window, GLFW_KEY_ESCAPE) == GLFW_PRESS;
            if (esc_down && !esc_was_down) {
                if (state.cursor_captured) {
                    set_cursor_captured(window, state, false);
                } else {
                    glfwSetWindowShouldClose(window, GLFW_TRUE);
                }
            }
            esc_was_down = esc_down;

            if (!ImGui::GetIO().WantCaptureKeyboard) {
                memorysplat::CameraMoveInput move{};
                if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS) move.forward += 1.0f;
                if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS) move.forward -= 1.0f;
                if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS) move.right += 1.0f;
                if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS) move.right -= 1.0f;
                if (glfwGetKey(window, GLFW_KEY_E) == GLFW_PRESS || glfwGetKey(window, GLFW_KEY_SPACE) == GLFW_PRESS) move.up += 1.0f;
                if (glfwGetKey(window, GLFW_KEY_Q) == GLFW_PRESS) move.up -= 1.0f;
                move.boost = glfwGetKey(window, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS;
                state.camera.apply_move(move, dt);

                if (!scene.vantage_points.empty()) {
                    const bool prev_down = glfwGetKey(window, GLFW_KEY_LEFT_BRACKET) == GLFW_PRESS;
                    const bool next_down = glfwGetKey(window, GLFW_KEY_RIGHT_BRACKET) == GLFW_PRESS;
                    const int vp_count = static_cast<int>(scene.vantage_points.size());
                    if (prev_down && !prev_vp_down) {
                        state.active_vp_index = (state.active_vp_index <= 0) ? (vp_count - 1) : (state.active_vp_index - 1);
                        state.camera.fly_to(scene.vantage_points[static_cast<size_t>(state.active_vp_index)]);
                    }
                    if (next_down && !next_vp_down) {
                        state.active_vp_index = (state.active_vp_index + 1) % vp_count;
                        state.camera.fly_to(scene.vantage_points[static_cast<size_t>(state.active_vp_index)]);
                    }
                    prev_vp_down = prev_down;
                    next_vp_down = next_down;
                }

                const bool inspect_down = glfwGetKey(window, GLFW_KEY_F) == GLFW_PRESS;
                if (inspect_down && !inspect_was_down) {
                    int win_w = 1;
                    int win_h = 1;
                    glfwGetWindowSize(window, &win_w, &win_h);
                    const float aspect = static_cast<float>(std::max(win_w, 1)) /
                                         static_cast<float>(std::max(win_h, 1));
                    glm::vec2 ndc(0.0f, 0.0f);
                    if (!state.cursor_captured) {
                        double cx = 0.0;
                        double cy = 0.0;
                        glfwGetCursorPos(window, &cx, &cy);
                        ndc.x = static_cast<float>(2.0 * cx / std::max(win_w, 1) - 1.0);
                        ndc.y = static_cast<float>(1.0 - 2.0 * cy / std::max(win_h, 1));
                    }
                    state.inspected_splat = memorysplat::pick_splat_at_ndc(
                        scene,
                        state.camera,
                        ndc,
                        aspect,
                        settings.splat_scale,
                        settings.opacity_multiplier);
                    state.show_inspector = state.inspected_splat.has_value();
                }
                inspect_was_down = inspect_down;

                if (state.show_inspector && state.inspected_splat.has_value() &&
                    *state.inspected_splat < scene.splat_sources.size()) {
                    const auto& src = scene.splat_sources[*state.inspected_splat];
                    const int num_keys[3] = {GLFW_KEY_1, GLFW_KEY_2, GLFW_KEY_3};
                    for (int k = 0; k < 3; ++k) {
                        const bool down = glfwGetKey(window, num_keys[k]) == GLFW_PRESS;
                        if (down && !num_was_down[k]) {
                            const uint16_t vp_id = src.image_ids[static_cast<size_t>(k)];
                            if (vp_id != memorysplat::kInvalidVantageId && vp_id < scene.vantage_points.size()) {
                                state.active_vp_index = static_cast<int>(vp_id);
                                state.camera.fly_to(scene.vantage_points[vp_id]);
                            }
                        }
                        num_was_down[k] = down;
                    }
                }
            }

            state.camera.update(dt);

            latest_stats = renderer->render_frame(state.camera, settings, [&]() {
                if (state.cursor_captured) {
                    const ImVec2 center = ImGui::GetMainViewport()->GetCenter();
                    ImDrawList* draw = ImGui::GetForegroundDrawList();
                    const ImU32 color = IM_COL32(255, 255, 255, 180);
                    draw->AddLine(ImVec2(center.x - 7.0f, center.y), ImVec2(center.x + 7.0f, center.y), color, 1.5f);
                    draw->AddLine(ImVec2(center.x, center.y - 7.0f), ImVec2(center.x, center.y + 7.0f), color, 1.5f);
                }

                if (state.show_inspector && state.inspected_splat.has_value()) {
                    const uint32_t splat_idx = *state.inspected_splat;
                    ImGui::SetNextWindowBgAlpha(0.85f);
                    ImGui::SetNextWindowPos(ImVec2(ImGui::GetIO().DisplaySize.x - 16.0f, 16.0f),
                                            ImGuiCond_FirstUseEver, ImVec2(1.0f, 0.0f));
                    if (ImGui::Begin("Source Photos (Top 3)", &state.show_inspector, ImGuiWindowFlags_AlwaysAutoResize)) {
                        ImGui::Text("Splat #%u", splat_idx);
                        ImGui::TextDisabled("Press F to inspect | 1/2/3 to fly to photo");
                        ImGui::Separator();

                        if (splat_idx < scene.splat_sources.size()) {
                            const auto& src = scene.splat_sources[splat_idx];
                            bool any_shown = false;
                            for (size_t k = 0; k < 3; ++k) {
                                const uint16_t vp_id = src.image_ids[k];
                                if (vp_id == memorysplat::kInvalidVantageId || vp_id >= scene.vantage_points.size()) {
                                    continue;
                                }
                                any_shown = true;
                                const auto& vp = scene.vantage_points[vp_id];
                                const float pct = (static_cast<float>(src.weights[k]) / 255.0f) * 100.0f;

                                ImGui::PushID(static_cast<int>(k));
                                ImGui::Text("[%zu] %s (%.0f%%)", k + 1, vp.filename.c_str(), pct);
                                if (!vp.captured_at.empty()) {
                                    ImGui::TextDisabled("%s", vp.captured_at.c_str());
                                }
                                if (!vp.thumbnail_path.empty()) {
                                    const auto thumb = state.renderer->get_or_load_thumbnail(vp.thumbnail_path);
                                    if (thumb.texture_id && thumb.width > 0 && thumb.height > 0) {
                                        const float max_w = 240.0f;
                                        const float scale = std::min(1.0f, max_w / static_cast<float>(thumb.width));
                                        ImGui::Image(
                                            reinterpret_cast<ImTextureID>(thumb.texture_id),
                                            ImVec2(thumb.width * scale, thumb.height * scale));
                                    }
                                }
                                if (ImGui::Button("Fly Here")) {
                                    state.active_vp_index = static_cast<int>(vp_id);
                                    state.camera.fly_to(vp);
                                }
                                ImGui::Separator();
                                ImGui::PopID();
                            }
                            if (!any_shown) {
                                ImGui::TextDisabled("No source photos recorded for this splat.");
                            }
                        } else {
                            ImGui::TextDisabled("No splat_sources.bin loaded for this scene.");
                        }
                    }
                    ImGui::End();
                }

                if (!state.show_hud) return;
                ImGui::SetNextWindowBgAlpha(0.75f);
                ImGui::Begin("MemorySplat HUD", &state.show_hud, ImGuiWindowFlags_AlwaysAutoResize);
                ImGui::Text("Scene: %s", scene.name.c_str());
                ImGui::Text("Splats: %u visible / %u total", latest_stats.visible_splats, latest_stats.total_splats);
                ImGui::Text("Frame: %.2f ms (%.1f FPS)",
                            latest_stats.frame_time_ms,
                            latest_stats.frame_time_ms > 0.0f ? 1000.0f / latest_stats.frame_time_ms : 0.0f);

                const glm::vec3 p = state.camera.position();
                ImGui::Text("Camera: (%.2f, %.2f, %.2f)", p.x, p.y, p.z);
                ImGui::TextDisabled("%s", state.cursor_captured ? "Esc: release cursor" : "Click viewport: capture cursor | Esc: quit");

                ImGui::Separator();
                ImGui::SliderFloat("Splat Scale", &settings.splat_scale, 0.1f, 3.0f);
                ImGui::SliderFloat("Opacity", &settings.opacity_multiplier, 0.05f, 2.0f);
                ImGui::SliderInt("SH Degree", &settings.max_sh_degree, 0, static_cast<int>(scene.sh_degree));
                ImGui::ColorEdit3("Background", &settings.background_color.x);

                float speed = state.camera.move_speed();
                if (ImGui::SliderFloat("Move Speed", &speed, 0.1f, 20.0f)) {
                    state.camera.set_move_speed(speed);
                }
                if (ImGui::Button("Reset View")) {
                    reset_camera_for_scene(state.camera, scene);
                }

                if (!scene.vantage_points.empty()) {
                    ImGui::Separator();
                    ImGui::Text("Vantage Points ([ / ] to cycle):");
                    for (size_t i = 0; i < scene.vantage_points.size(); ++i) {
                        const auto& vp = scene.vantage_points[i];
                        const std::string label = vp.filename.empty()
                            ? ("Vantage #" + std::to_string(vp.id))
                            : vp.filename;
                        const bool selected = (state.active_vp_index == static_cast<int>(i));
                        if (ImGui::Selectable(label.c_str(), selected)) {
                            state.active_vp_index = static_cast<int>(i);
                            state.camera.fly_to(vp);
                        }
                    }
                }
                ImGui::End();
            });

            ++rendered_frames;
            total_ms += latest_stats.frame_time_ms;
            if (opts.benchmark_frames > 0 && rendered_frames >= opts.benchmark_frames) {
                std::cout << "Benchmark complete: " << rendered_frames << " frames, avg "
                          << (total_ms / rendered_frames) << " ms/frame, visible splats="
                          << latest_stats.visible_splats << "/" << latest_stats.total_splats << "\n";
                break;
            }
        }

        renderer.reset();
        glfwDestroyWindow(window);
        glfwTerminate();
        return EXIT_SUCCESS;
    } catch (const std::exception& ex) {
        std::cerr << "Fatal error: " << ex.what() << "\n";
        return EXIT_FAILURE;
    }
}
