#include "core/camera.hpp"

#include <algorithm>
#include <cmath>

#include <glm/gtc/matrix_transform.hpp>

namespace memorysplat {
namespace {

constexpr float kMaxPitchRad = 1.53589f;

float smoothstep(float t) {
    const float c = std::clamp(t, 0.0f, 1.0f);
    return c * c * (3.0f - 2.0f * c);
}

}

void Camera::set_pose(const glm::vec3& position, const glm::quat& rotation, float fov_y_deg) {
    flying_ = false;
    position_ = position;
    rotation_ = glm::normalize(rotation);
    fov_y_deg_ = std::clamp(fov_y_deg, 20.0f, 120.0f);
    sync_euler_from_rotation();
}

void Camera::look_at(const glm::vec3& position, const glm::vec3& target, float fov_y_deg) {
    const glm::mat4 view = glm::lookAt(position, target, glm::vec3(0.0f, 1.0f, 0.0f));
    set_pose(position, glm::quat_cast(glm::inverse(view)), fov_y_deg);
}

void Camera::apply_look_delta(float delta_yaw_rad, float delta_pitch_rad) {
    if (delta_yaw_rad == 0.0f && delta_pitch_rad == 0.0f) {
        return;
    }
    flying_ = false;
    yaw_rad_ += delta_yaw_rad;
    pitch_rad_ = std::clamp(pitch_rad_ + delta_pitch_rad, -kMaxPitchRad, kMaxPitchRad);
    sync_rotation_from_euler();
}

void Camera::apply_move(const CameraMoveInput& input, float dt_sec) {
    if (input.forward == 0.0f && input.right == 0.0f && input.up == 0.0f) {
        return;
    }
    flying_ = false;
    const float speed = move_speed_ * (input.boost ? 3.0f : 1.0f);
    glm::vec3 delta = forward() * input.forward + right() * input.right + glm::vec3(0.0f, 1.0f, 0.0f) * input.up;
    const float len = glm::length(delta);
    if (len > 1e-6f) {
        delta = (delta / len) * (speed * dt_sec);
        position_ += delta;
    }
}

void Camera::adjust_speed(float scroll_delta) {
    set_move_speed(move_speed_ * std::pow(1.15f, scroll_delta));
}

void Camera::set_move_speed(float speed) {
    move_speed_ = std::clamp(speed, 0.1f, 50.0f);
}

void Camera::set_fov_y_deg(float fov_deg) {
    fov_y_deg_ = std::clamp(fov_deg, 20.0f, 120.0f);
}

void Camera::fly_to(const VantagePoint& target, float duration_sec) {
    fly_start_pos_ = position_;
    fly_start_rot_ = rotation_;
    fly_start_fov_ = fov_y_deg_;
    fly_end_pos_ = target.position;
    fly_end_rot_ = glm::normalize(target.rotation);
    fly_end_fov_ = std::clamp(target.fov_y_deg, 20.0f, 120.0f);
    fly_elapsed_ = 0.0f;
    fly_duration_ = std::max(duration_sec, 0.01f);
    flying_ = true;
}

void Camera::update(float dt_sec) {
    if (!flying_) {
        return;
    }
    fly_elapsed_ += dt_sec;
    const float raw_t = fly_elapsed_ / fly_duration_;
    const float t = smoothstep(raw_t);

    position_ = glm::mix(fly_start_pos_, fly_end_pos_, t);
    rotation_ = glm::normalize(glm::slerp(fly_start_rot_, fly_end_rot_, t));
    fov_y_deg_ = glm::mix(fly_start_fov_, fly_end_fov_, t);

    if (raw_t >= 1.0f) {
        flying_ = false;
        sync_euler_from_rotation();
    }
}

glm::mat4 Camera::view_matrix() const {
    const glm::mat4 rot_mat = glm::mat4_cast(glm::conjugate(rotation_));
    return glm::translate(rot_mat, -position_);
}

glm::mat4 Camera::projection_matrix(float aspect_ratio) const {
    return glm::perspectiveRH_ZO(glm::radians(fov_y_deg_),
                                 std::max(aspect_ratio, 1e-4f),
                                 near_plane_,
                                 far_plane_);
}

void Camera::sync_euler_from_rotation() {
    const glm::vec3 fwd = forward();
    yaw_rad_ = std::atan2(-fwd.x, -fwd.z);
    pitch_rad_ = std::clamp(std::asin(std::clamp(fwd.y, -1.0f, 1.0f)), -kMaxPitchRad, kMaxPitchRad);
}

void Camera::sync_rotation_from_euler() {
    const glm::quat q_yaw = glm::angleAxis(yaw_rad_, glm::vec3(0.0f, 1.0f, 0.0f));
    const glm::quat q_pitch = glm::angleAxis(pitch_rad_, glm::vec3(1.0f, 0.0f, 0.0f));
    rotation_ = glm::normalize(q_yaw * q_pitch);
}

}
