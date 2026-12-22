#include "common/FpsCamera.hpp"

#include <algorithm>
#include <cmath>

#include "vkw/Assert.hpp"

#include <glm/gtc/matrix_transform.hpp>

namespace vkw::example {

namespace {

constexpr float kMaxPitch = 1.553343034F;  // ~89 degrees

}  // namespace

void FpsCamera::Init(const glm::vec3 &position, float yaw, float pitch, float yfov, float znear,
                     float zfar) {
  VKW_ASSERT(yfov > 0.0F && yfov < 3.141592654F);
  VKW_ASSERT(znear > 0.0F && zfar > znear);
  position_ = position;
  yaw_ = yaw;
  pitch_ = std::clamp(pitch, -kMaxPitch, kMaxPitch);
  yfov_ = yfov;
  znear_ = znear;
  zfar_ = zfar;
}

void FpsCamera::Look(float dx, float dy, float radians_per_pixel) {
  yaw_ -= dx * radians_per_pixel;
  pitch_ = std::clamp(pitch_ - dy * radians_per_pixel, -kMaxPitch, kMaxPitch);
}

auto FpsCamera::Forward() const -> glm::vec3 {
  const float cos_pitch = std::cos(pitch_);
  return glm::vec3(-cos_pitch * std::sin(yaw_), std::sin(pitch_), -cos_pitch * std::cos(yaw_));
}

auto FpsCamera::Right() const -> glm::vec3 {
  return glm::normalize(glm::cross(Forward(), glm::vec3(0.0F, 1.0F, 0.0F)));
}

auto FpsCamera::Up() const -> glm::vec3 { return glm::normalize(glm::cross(Right(), Forward())); }

auto FpsCamera::ViewMatrix() const -> glm::mat4 {
  return glm::lookAtRH(position_, position_ + Forward(), Up());
}

auto FpsCamera::ProjectionMatrix(float aspect) const -> glm::mat4 {
  VKW_ASSERT(aspect > 0.0F);
  auto projection = glm::perspectiveRH_ZO(yfov_, aspect, znear_, zfar_);
  // GLM assumes OpenGL NDC (Y up); Vulkan's Y axis points down.
  projection[1][1] *= -1.0F;
  return projection;
}

auto FpsCamera::ViewProjection(float aspect) const -> glm::mat4 {
  return ProjectionMatrix(aspect) * ViewMatrix();
}

}  // namespace vkw::example
