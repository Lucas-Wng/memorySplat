#pragma once

#include <glm/gtc/quaternion.hpp>
#include <glm/mat4x4.hpp>
#include <glm/vec3.hpp>

#include "core/splat_data.hpp"

namespace memorysplat {

struct CameraMoveInput {
    float forward = 0.0f;
    float right = 0.0f;
    float up = 0.0f;
    bool boost = false;
};

class Camera {
public:
    Camera() = default;

    void set_pose(const glm::vec3& position, const glm::quat& rotation, float fov_y_deg = 60.0f);
    void look_at(const glm::vec3& position, const glm::vec3& target, float fov_y_deg = 60.0f);

    void apply_look_delta(float delta_yaw_rad, float delta_pitch_rad);
    void apply_move(const CameraMoveInput& input, float dt_sec);
    void adjust_speed(float scroll_delta);

    void fly_to(const VantagePoint& target, float duration_sec = 0.85f);
    void update(float dt_sec);

    glm::vec3 position() const { return position_; }
    glm::quat rotation() const { return rotation_; }
    glm::vec3 forward() const { return rotation_ * glm::vec3(0.0f, 0.0f, -1.0f); }
    glm::vec3 right() const { return rotation_ * glm::vec3(1.0f, 0.0f, 0.0f); }
    glm::vec3 up() const { return rotation_ * glm::vec3(0.0f, 1.0f, 0.0f); }

    float fov_y_deg() const { return fov_y_deg_; }
    float near_plane() const { return near_plane_; }
    float far_plane() const { return far_plane_; }
    float move_speed() const { return move_speed_; }
    bool is_flying() const { return flying_; }

    void set_move_speed(float speed);
    void set_fov_y_deg(float fov_deg);

    glm::mat4 view_matrix() const;
    glm::mat4 projection_matrix(float aspect_ratio) const;

private:
    void sync_euler_from_rotation();
    void sync_rotation_from_euler();

    glm::vec3 position_{0.0f, 1.5f, 3.0f};
    glm::quat rotation_{1.0f, 0.0f, 0.0f, 0.0f};
    float yaw_rad_ = 0.0f;
    float pitch_rad_ = 0.0f;

    float fov_y_deg_ = 60.0f;
    float near_plane_ = 0.05f;
    float far_plane_ = 250.0f;
    float move_speed_ = 2.5f;

    bool flying_ = false;
    float fly_elapsed_ = 0.0f;
    float fly_duration_ = 0.85f;
    glm::vec3 fly_start_pos_{0.0f};
    glm::quat fly_start_rot_{1.0f, 0.0f, 0.0f, 0.0f};
    float fly_start_fov_ = 60.0f;
    glm::vec3 fly_end_pos_{0.0f};
    glm::quat fly_end_rot_{1.0f, 0.0f, 0.0f, 0.0f};
    float fly_end_fov_ = 60.0f;
};

}
