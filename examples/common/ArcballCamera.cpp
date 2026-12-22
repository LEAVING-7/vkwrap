#include "common/ArcballCamera.hpp"

#include <algorithm>
#include <cmath>

#include "vkw/Assert.hpp"

#include <glm/gtc/matrix_transform.hpp>

namespace vkw::example {

namespace {

constexpr float kMaxPitch = 1.553343034F;  // ~89 degrees

}  // namespace

void ArcballCamera::Init(const glm::vec3 &target, float distance, float yaw, float pitch,
                         float yfov, float znear, float zfar) {
  VKW_ASSERT(distance > 0.0F);
  VKW_ASSERT(yfov > 0.0F && yfov < 3.141592654F);
  VKW_ASSERT(znear > 0.0F && zfar > znear);
  target_ = target;
  distance_ = distance;
  yaw_ = yaw;
  pitch_ = std::clamp(pitch, -kMaxPitch, kMaxPitch);
  yfov_ = yfov;
  znear_ = znear;
  zfar_ = zfar;
  min_distance_ = 0.0001F;
  max_distance_ = 1000000.0F;
  distance_ = std::clamp(distance_, min_distance_, max_distance_);
}

void ArcballCamera::SetDistanceLimits(float min_distance, float max_distance) {
  VKW_ASSERT(min_distance > 0.0F && max_distance >= min_distance);
  min_distance_ = min_distance;
  max_distance_ = max_distance;
  distance_ = std::clamp(distance_, min_distance_, max_distance_);
}

void ArcballCamera::Orbit(float dx, float dy, float radians_per_pixel) {
  yaw_ -= dx * radians_per_pixel;
  pitch_ = std::clamp(pitch_ + dy * radians_per_pixel, -kMaxPitch, kMaxPitch);
}

void ArcballCamera::Pan(float dx, float dy, float viewport_width, float viewport_height) {
  VKW_ASSERT(viewport_width > 0.0F && viewport_height > 0.0F);
  const float world_per_pixel = 2.0F * distance_ * std::tan(yfov_ * 0.5F) / viewport_height;
  target_ += Up() * (dy * world_per_pixel) - Right() * (dx * world_per_pixel);
}

void ArcballCamera::Zoom(float wheel_steps, float speed) {
  distance_ = std::clamp(distance_ * std::exp(-wheel_steps * speed), min_distance_, max_distance_);
}

auto ArcballCamera::OffsetDirection() const -> glm::vec3 {
  const float cos_pitch = std::cos(pitch_);
  return glm::vec3(cos_pitch * std::sin(yaw_), std::sin(pitch_), cos_pitch * std::cos(yaw_));
}

auto ArcballCamera::Position() const -> glm::vec3 {
  return target_ + OffsetDirection() * distance_;
}

auto ArcballCamera::Forward() const -> glm::vec3 { return -OffsetDirection(); }

auto ArcballCamera::Right() const -> glm::vec3 {
  return glm::normalize(glm::cross(Forward(), glm::vec3(0.0F, 1.0F, 0.0F)));
}

auto ArcballCamera::Up() const -> glm::vec3 {
  return glm::normalize(glm::cross(Right(), Forward()));
}

auto ArcballCamera::ViewMatrix() const -> glm::mat4 {
  return glm::lookAtRH(Position(), target_, Up());
}

auto ArcballCamera::ProjectionMatrix(float aspect) const -> glm::mat4 {
  VKW_ASSERT(aspect > 0.0F);
  glm::mat4 projection = glm::perspectiveRH_ZO(yfov_, aspect, znear_, zfar_);
  // GLM assumes OpenGL NDC (Y up); Vulkan's Y axis points down.
  projection[1][1] *= -1.0F;
  return projection;
}

auto ArcballCamera::ViewProjection(float aspect) const -> glm::mat4 {
  return ProjectionMatrix(aspect) * ViewMatrix();
}

}  // namespace vkw::example
