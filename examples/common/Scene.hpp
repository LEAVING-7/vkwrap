#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

#include "vkw/Allocator.hpp"
#include "vkw/Context.hpp"

#include <volk.h>

#include <glm/glm.hpp>

namespace vkw::example {

// Interleaved vertex layout shared by the example scenes and the example
// PBR shaders (locations 0/1/2, stride 32 bytes).
struct SceneVertex {
  glm::vec3 position{0.0F, 0.0F, 0.0F};
  glm::vec3 normal{0.0F, 0.0F, 0.0F};
  glm::vec2 uv{0.0F, 0.0F};
};

static_assert(sizeof(SceneVertex) == 32);

struct SceneBounds {
  glm::vec3 min{0.0F, 0.0F, 0.0F};
  glm::vec3 max{0.0F, 0.0F, 0.0F};

  [[nodiscard]]
  auto Center() const -> glm::vec3 {
    return (min + max) * 0.5F;
  }

  [[nodiscard]]
  auto Extent() const -> glm::vec3 {
    return max - min;
  }

  [[nodiscard]]
  auto Radius() const -> float;
};

enum class SceneAlphaMode : std::uint8_t {
  Opaque = 0,
  Mask = 1,
  Blend = 2,
};

// Material fields follow glTF 2.0 PBR metallic-roughness plus the commonly
// used KHR_materials_clearcoat / transmission / ior / specular extensions.
// Texture indices point into Scene::Textures(); -1 means no texture.
struct SceneMaterial {
  std::string name;
  glm::vec4 base_color{1.0F, 1.0F, 1.0F, 1.0F};
  float metallic = 1.0F;
  float roughness = 1.0F;
  float clearcoat = 0.0F;
  float clearcoat_roughness = 0.0F;
  float transmission = 0.0F;
  float ior = 1.5F;
  float specular = 1.0F;
  glm::vec3 emissive{0.0F, 0.0F, 0.0F};
  bool double_sided = false;
  SceneAlphaMode alpha_mode = SceneAlphaMode::Opaque;
  std::int32_t base_color_texture = -1;
  std::int32_t metallic_roughness_texture = -1;
};

struct SceneTexture {
  std::uint32_t width = 0;
  std::uint32_t height = 0;
  // Tightly packed RGBA8 (row-major) decoded by stb_image.
  std::vector<std::uint8_t> rgba8;
  bool srgb = false;
  VkFilter mag_filter = VK_FILTER_LINEAR;
  VkFilter min_filter = VK_FILTER_LINEAR;
  VkSamplerAddressMode address_u = VK_SAMPLER_ADDRESS_MODE_REPEAT;
  VkSamplerAddressMode address_v = VK_SAMPLER_ADDRESS_MODE_REPEAT;
};

// One indexed triangle range in the scene's shared vertex/index buffers.
// Indices are local to the primitive's vertex block; draw with
// (first_index, index_count, base_vertex).
struct ScenePrimitive {
  std::uint32_t first_index = 0;
  std::uint32_t index_count = 0;
  std::int32_t base_vertex = 0;
  std::uint32_t material = 0;
};

// One node-mesh instance; primitives form one contiguous range.
struct SceneInstance {
  std::string name;
  glm::mat4 world_matrix{1.0F};
  std::uint32_t first_primitive = 0;
  std::uint32_t primitive_count = 0;
};

// First glTF camera node (perspective), in world space. Camera looks down -Z.
struct SceneCamera {
  bool valid = false;
  glm::mat4 world_matrix{1.0F};
  float yfov = 0.8F;
  float znear = 0.01F;
  float zfar = 1000.0F;
};

// CPU-side glTF scene loaded through cgltf; image data is decoded through
// stb_image into RGBA8. Node transforms stay on SceneInstance so the same
// loaded vertex/index memory can be drawn with per-instance model matrices.
class Scene final {
 public:
  Scene() = default;
  Scene(const Scene &) = delete;
  auto operator=(const Scene &) -> Scene & = delete;

  // Parses `.gltf`/`.glb`, loads external buffers relative to `path`, decodes
  // textures and flattens the active scene's node/mesh hierarchy. On failure
  // the scene is left empty and the error is reported.
  auto Load(const std::filesystem::path &path) -> bool;
  void Clear();

  [[nodiscard]]
  auto Empty() const -> bool {
    return vertices_.empty() || indices_.empty();
  }

  [[nodiscard]]
  auto Vertices() const -> std::span<const SceneVertex> {
    return vertices_;
  }

  [[nodiscard]]
  auto Indices() const -> std::span<const std::uint32_t> {
    return indices_;
  }

  [[nodiscard]]
  auto Primitives() const -> std::span<const ScenePrimitive> {
    return primitives_;
  }

  [[nodiscard]]
  auto Instances() const -> std::span<const SceneInstance> {
    return instances_;
  }

  [[nodiscard]]
  auto Materials() const -> std::span<const SceneMaterial> {
    return materials_;
  }

  [[nodiscard]]
  auto Textures() const -> std::span<const SceneTexture> {
    return textures_;
  }

  [[nodiscard]]
  auto Bounds() const -> const SceneBounds & {
    return bounds_;
  }

  [[nodiscard]]
  auto Camera() const -> const SceneCamera & {
    return camera_;
  }

  // Equirectangular environment map from the glTF extras
  // (`extras.pbrt.light_sources[0].environment_map.uri`, as produced by
  // pbrt_to_gltf), decoded to float RGBA. Empty when the scene declares none
  // or the file cannot be loaded (the loader only reports a warning then).
  [[nodiscard]]
  auto EnvironmentWidth() const -> std::uint32_t {
    return environment_width_;
  }

  [[nodiscard]]
  auto EnvironmentHeight() const -> std::uint32_t {
    return environment_height_;
  }

  [[nodiscard]]
  auto EnvironmentRgba() const -> std::span<const float> {
    return environment_rgba_;
  }

  // Optional `intensity_scale` from the same extras object (1.0 when absent).
  [[nodiscard]]
  auto EnvironmentIntensity() const -> float {
    return environment_intensity_;
  }

  [[nodiscard]]
  auto TriangleCount() const -> std::uint64_t {
    return indices_.size() / 3;
  }

 private:
  std::vector<SceneVertex> vertices_;
  std::vector<std::uint32_t> indices_;
  std::vector<ScenePrimitive> primitives_;
  std::vector<SceneInstance> instances_;
  std::vector<SceneMaterial> materials_;
  std::vector<SceneTexture> textures_;
  SceneBounds bounds_{};
  SceneCamera camera_{};
  std::uint32_t environment_width_ = 0;
  std::uint32_t environment_height_ = 0;
  float environment_intensity_ = 1.0F;
  std::vector<float> environment_rgba_;
};

// GPU-side scene resources: one vertex buffer, one index buffer and one
// sampled texture per Scene texture (plus a 1x1 white default texture used
// when a material has no texture). Texture views live in GENERAL layout.
class GpuScene final {
 public:
  GpuScene() = default;
  GpuScene(const GpuScene &) = delete;
  auto operator=(const GpuScene &) -> GpuScene & = delete;

  ~GpuScene() { Shutdown(); }

  auto Init(const Context &context, Allocator &allocator, const Scene &scene) -> VkResult;
  void Shutdown();

  [[nodiscard]]
  auto VertexBuffer() const -> VkBuffer {
    return vertex_buffer_.Handle();
  }

  [[nodiscard]]
  auto IndexBuffer() const -> VkBuffer {
    return index_buffer_.Handle();
  }

  // Returns the default white texture for out-of-range / -1 indices.
  [[nodiscard]]
  auto TextureView(std::int32_t texture_index) const -> VkImageView;
  [[nodiscard]]
  auto TextureSampler(std::int32_t texture_index) const -> VkSampler;

  // Equirectangular environment texture (always created; a 1x1 dummy when
  // the scene has no environment map). HasEnvironment() distinguishes them.
  [[nodiscard]]
  auto HasEnvironment() const -> bool {
    return has_environment_;
  }

  [[nodiscard]]
  auto EnvironmentView() const -> VkImageView {
    return environment_view_.Handle();
  }

  [[nodiscard]]
  auto EnvironmentSampler() const -> VkSampler {
    return environment_sampler_.Handle();
  }

 private:
  struct TextureResource {
    Image image;
    ImageView view;
    Sampler sampler;
  };

  Buffer vertex_buffer_;
  Buffer index_buffer_;
  TextureResource default_texture_;
  std::vector<TextureResource> textures_;
  Image environment_image_;
  ImageView environment_view_;
  Sampler environment_sampler_;
  bool has_environment_ = false;
};

}  // namespace vkw::example
