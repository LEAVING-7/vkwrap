#pragma once

#include <glm/glm.hpp>

namespace vkw::example {

// Free-fly camera for example viewers: a world-space position plus yaw/pitch
// orientation (same convention as ArcballCamera: yaw around +Y, pitch from
// the XZ plane, forward = -offset direction). Mouse deltas turn the view;
// callers translate the camera with Translate() (e.g. from WASD keys).
class FpsCamera final {
 public:
  void Init(const glm::vec3 &position, float yaw, float pitch, float yfov = 0.8F,
            float znear = 0.01F, float zfar = 1000.0F);

  // Mouse look: positive dx turns right, positive dy (mouse down) looks down.
  void Look(float dx, float dy, float radians_per_pixel = 0.0035F);

  void Translate(const glm::vec3 &offset) { position_ += offset; }

  [[nodiscard]]
  auto Position() const -> const glm::vec3 & {
    return position_;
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
  glm::vec3 position_{0.0F};
  float yaw_ = 0.0F;
  float pitch_ = 0.0F;
  float yfov_ = 0.8F;
  float znear_ = 0.01F;
  float zfar_ = 1000.0F;
};

}  // namespace vkw::example
