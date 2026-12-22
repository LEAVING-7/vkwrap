#pragma once

#include <glm/glm.hpp>

namespace vkw::example {

// Orbit camera for interactive example viewers. It keeps a world-space target
// point and a spherical offset (yaw around +Y, pitch from the XZ plane). Drag
// deltas are expressed in mouse pixels; panning scales with distance and
// vertical field of view so the scene follows the cursor.
class ArcballCamera final {
 public:
  void Init(const glm::vec3 &target, float distance, float yaw, float pitch, float yfov = 0.8F,
            float znear = 0.01F, float zfar = 1000.0F);
  void SetDistanceLimits(float min_distance, float max_distance);

  // Left-button orbit: positive dx rotates the view left, positive dy raises
  // the camera above the target.
  void Orbit(float dx, float dy, float radians_per_pixel = 0.006F);
  // Pan in the camera plane (typically right/middle-button drag).
  void Pan(float dx, float dy, float viewport_width, float viewport_height);
  // Scroll-wheel zoom: positive wheel steps move toward the target.
  void Zoom(float wheel_steps, float speed = 0.15F);

  [[nodiscard]]
  auto Position() const -> glm::vec3;

  [[nodiscard]]
  auto Target() const -> const glm::vec3 & {
    return target_;
  }

  [[nodiscard]]
  auto Forward() const -> glm::vec3;
  [[nodiscard]]
  auto Right() const -> glm::vec3;
  [[nodiscard]]
  auto Up() const -> glm::vec3;

  [[nodiscard]]
  auto ViewMatrix() const -> glm::mat4;
  // Right-handed perspective projection adapted to Vulkan clip space
  // (Y flipped, depth in [0, 1]).
  [[nodiscard]]
  auto ProjectionMatrix(float aspect) const -> glm::mat4;
  [[nodiscard]]
  auto ViewProjection(float aspect) const -> glm::mat4;

  [[nodiscard]]
  auto Distance() const -> float {
    return distance_;
  }

  [[nodiscard]]
  auto Yaw() const -> float {
    return yaw_;
  }

  [[nodiscard]]
  auto Pitch() const -> float {
    return pitch_;
  }

  [[nodiscard]]
  auto YFov() const -> float {
    return yfov_;
  }

  [[nodiscard]]
  auto ZNear() const -> float {
    return znear_;
  }

  [[nodiscard]]
  auto ZFar() const -> float {
    return zfar_;
  }

 private:
  [[nodiscard]]
  auto OffsetDirection() const -> glm::vec3;

  glm::vec3 target_{0.0F, 0.0F, 0.0F};
  float distance_ = 1.0F;
  float yaw_ = 0.0F;
  float pitch_ = 0.0F;
  float yfov_ = 0.8F;
  float znear_ = 0.01F;
  float zfar_ = 1000.0F;
  float min_distance_ = 0.0001F;
  float max_distance_ = 1000000.0F;
};

}  // namespace vkw::example
