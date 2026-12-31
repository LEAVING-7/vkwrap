#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <span>
#include <string>
#include <vector>

#include "common/ArcballCamera.hpp"
#include "common/FpsCamera.hpp"
#include "common/Scene.hpp"
#include "common/Screenshot.hpp"
#include "common/Win32Surface.hpp"
#include "common/Win32Window.hpp"
#include "draw_cull_comp_spv.h"
#include "forward_frag_spv.h"
#include "forward_vert_spv.h"
#include "light_cull_comp_spv.h"
#include "shadow_frag_spv.h"
#include "shadow_vert_spv.h"
#include "sky_frag_spv.h"
#include "sky_vert_spv.h"
#include "vkw/Allocator.hpp"
#include "vkw/Assert.hpp"
#include "vkw/Commands.hpp"
#include "vkw/Common.hpp"
#include "vkw/Descriptors.hpp"
#include "vkw/Device.hpp"
#include "vkw/FrameSync.hpp"
#include "vkw/Instance.hpp"
#include "vkw/Pipeline.hpp"
#include "vkw/Reflection.hpp"
#include "vkw/RenderGraph.hpp"
#include "vkw/Swapchain.hpp"

#include <volk.h>

#include <glm/ext/matrix_clip_space.hpp>
#include <glm/ext/matrix_transform.hpp>
#include <glm/glm.hpp>

// Scene model paths (VKW_GLTF_MODEL_<SCENE>) are defined by CMake for the
// scenes selected in VKW_GLTF_SCENES and downloaded at configure time; a
// scene without its macro was not downloaded. --model overrides either way.

namespace {

namespace stage = ::vkw::stage;
namespace access = ::vkw::access;

constexpr VkFormat kDepthFormat = VK_FORMAT_D32_SFLOAT;
constexpr std::uint32_t kShadowMapSize = 2048;
constexpr std::uint32_t kBindlessCapacity = 1024;
// Forward+ tile geometry: screen tiles of kTileSize x kTileSize pixels, each
// owning a fixed-size slab of kMaxLightsPerTile light indices. Must match
// forward.frag and light_cull.comp.
constexpr std::uint32_t kTileSize = 16;
constexpr std::uint32_t kMaxLightsPerTile = 64;

// Descriptor set 0 bindings.
struct CameraData {
  glm::mat4 view_proj{1.0F};
  glm::mat4 inv_view_proj{1.0F};
  glm::vec4 camera_pos{0.0F};
};

struct FrameData {
  std::uint32_t frame_index = 0;
  float time = 0.0F;
  glm::vec2 viewport_size{0.0F};
  std::uint32_t light_count = 0;
  std::uint32_t pad1 = 0;
};

struct LightingData {
  glm::vec4 light_dir{0.0F};  // xyz: direction towards the key light
  glm::vec4 light_color{0.0F};
  glm::mat4 light_view_proj{1.0F};
  glm::vec4 shadow_params{0.0F};  // x: depth bias, y: normal offset (world units)
};

static_assert(sizeof(CameraData) == 144);
static_assert(sizeof(FrameData) == 24);
static_assert(sizeof(LightingData) == 112);
static_assert(offsetof(LightingData, light_view_proj) == 32);

// Punctual light culled per screen tile by the Forward+ compute pass.
// Directional lights and ambient/environment terms stay global and are not
// stored here.
struct PointLightData {
  glm::vec4 position{};   // xyz: world position, w: range (cutoff distance)
  glm::vec4 color{};      // rgb: radiance, w: 0 = point, 1 = spot
  glm::vec4 direction{};  // xyz: spot direction (point lights: unused)
  glm::vec4 params{};     // x: spot inner cosine, y: spot outer cosine
};

static_assert(sizeof(PointLightData) == 64);
static_assert(offsetof(PointLightData, direction) == 32);

// Per-tile record in the tile info SSBO written by light_cull.comp:
// `offset` is tile_index * kMaxLightsPerTile, `count` the valid entries.
struct TileInfo {
  std::uint32_t offset = 0;
  std::uint32_t count = 0;
};

static_assert(sizeof(TileInfo) == 8);

// Descriptor set 3: one entry per SceneMaterial.
struct MaterialData {
  glm::vec4 base_color{1.0F};
  glm::vec4 params0{0.0F};  // metallic, roughness, clearcoat, clearcoat_roughness
  glm::vec4 params1{0.0F};  // transmission, ior, specular, unused
  glm::vec4 emissive{0.0F};
  glm::uvec2 texture_indices{0};  // bindless indices into set 2 (0 = dummy)
  glm::uvec2 reserved{0};
};

static_assert(sizeof(MaterialData) == 80);
static_assert(offsetof(MaterialData, texture_indices) == 64);

// Per-draw GPU data (static for the whole scene): geometry, world transform,
// material and world-space AABB used by the compute cull pass. The vertex
// shaders fetch the entry through a device address indexed by
// gl_InstanceIndex (indirect commands store the draw index in firstInstance).
struct DrawData {
  glm::mat4 model{1.0F};
  glm::vec4 aabb_center{0.0F};
  glm::vec4 aabb_extent{0.0F};
  std::uint32_t first_index = 0;
  std::uint32_t index_count = 0;
  std::int32_t base_vertex = 0;
  std::uint32_t material_index = 0;
};

static_assert(sizeof(DrawData) == 112);
static_assert(offsetof(DrawData, aabb_center) == 64);
static_assert(offsetof(DrawData, aabb_extent) == 80);
static_assert(offsetof(DrawData, first_index) == 96);
static_assert(offsetof(DrawData, material_index) == 108);

// Push constants: the draw data address is pushed once per pass; the shadow
// vertex stage also receives the light matrix, and the cull compute shader
// receives the frustum matrix plus BDA pointers to its input/output buffers.
struct DrawPush {
  std::uint64_t draw_data_address = 0;
};

static_assert(sizeof(DrawPush) == 8);

struct ShadowPush {
  glm::mat4 light_view_proj{1.0F};
  std::uint64_t draw_data_address = 0;
};

static_assert(sizeof(ShadowPush) == 72);
static_assert(offsetof(ShadowPush, draw_data_address) == 64);

struct CullPush {
  glm::mat4 view_proj{1.0F};
  std::uint64_t draw_data_address = 0;
  std::uint64_t indirect_address = 0;
  std::uint64_t count_address = 0;
  std::uint32_t first_draw = 0;
  std::uint32_t draw_count = 0;
};

static_assert(sizeof(CullPush) == 96);
static_assert(offsetof(CullPush, draw_data_address) == 64);
static_assert(offsetof(CullPush, indirect_address) == 72);
static_assert(offsetof(CullPush, count_address) == 80);
static_assert(offsetof(CullPush, first_draw) == 88);
static_assert(offsetof(CullPush, draw_count) == 92);

// CPU-side entry for transparent draws (still sorted back-to-front on the
// CPU and issued directly, using the shared DrawData buffer in the shaders).
struct DrawItem {
  std::uint32_t draw_index = 0;
  std::uint32_t first_index = 0;
  std::uint32_t index_count = 0;
  std::int32_t base_vertex = 0;
  glm::vec3 sort_position{0.0F};
  float distance_sq = 0.0F;
};

static_assert(sizeof(VkDrawIndexedIndirectCommand) == 20);

struct SurfaceHolder {
  const vkw::Instance *inst = nullptr;
  VkSurfaceKHR surface = VK_NULL_HANDLE;

  ~SurfaceHolder() {
    if (inst != nullptr && surface != VK_NULL_HANDLE) {
      inst->InstTable().vkDestroySurfaceKHR(inst->Handle(), surface, nullptr);
    }
  }
};

auto MakeArcballCamera(const vkw::example::Scene &scene) -> vkw::example::ArcballCamera {
  const auto center = scene.Bounds().Center();
  const auto radius = std::max(scene.Bounds().Radius(), 0.001F);
  const auto default_direction = glm::normalize(glm::vec3(0.55F, 0.35F, 0.75F));

  auto position = center + default_direction * radius * 2.4F;
  float yfov = 0.8F;
  float znear = std::max(radius * 0.01F, 0.001F);
  float zfar = radius * 30.0F;
  if (scene.Camera().valid) {
    const auto &world = scene.Camera().world_matrix;
    position = glm::vec3(world[3]);
    yfov = scene.Camera().yfov;
    znear = scene.Camera().znear;
    zfar = scene.Camera().zfar;
  }

  auto offset = position - center;
  auto distance = glm::length(offset);
  if (distance <= 1.0e-4F) {
    offset = default_direction;
    distance = radius * 2.4F;
  } else {
    offset /= distance;
  }
  const auto yaw = std::atan2(offset.x, offset.z);
  const auto pitch = std::asin(std::clamp(offset.y, -1.0F, 1.0F));

  vkw::example::ArcballCamera camera;
  camera.Init(center, distance, yaw, pitch, yfov, znear, zfar);
  camera.SetDistanceLimits(std::max(radius * 0.1F, 0.01F), std::max(radius * 20.0F, 1.0F));
  return camera;
}

auto MakeFpsCamera(const vkw::example::Scene &scene) -> vkw::example::FpsCamera {
  const auto center = scene.Bounds().Center();
  const auto radius = std::max(scene.Bounds().Radius(), 0.001F);
  const auto default_direction = glm::normalize(glm::vec3(0.55F, 0.35F, 0.75F));

  auto position = center + default_direction * radius * 2.4F;
  auto forward = glm::normalize(center - position);
  float yfov = 0.8F;
  float znear = std::max(radius * 0.01F, 0.001F);
  float zfar = radius * 30.0F;
  if (scene.Camera().valid) {
    const auto &world = scene.Camera().world_matrix;
    position = glm::vec3(world[3]);
    // glTF cameras look down their local -Z axis.
    forward = -glm::vec3(world[2]);
    if (glm::length(forward) > 1.0e-6F) {
      forward = glm::normalize(forward);
    } else {
      forward = glm::normalize(center - position);
    }
    yfov = scene.Camera().yfov;
    znear = scene.Camera().znear;
    zfar = scene.Camera().zfar;
  }

  const float yaw = std::atan2(-forward.x, -forward.z);
  const float pitch = std::asin(std::clamp(forward.y, -1.0F, 1.0F));

  vkw::example::FpsCamera camera;
  camera.Init(position, yaw, pitch, yfov, znear, zfar);
  return camera;
}

auto MakeLightViewProj(const vkw::example::SceneBounds &bounds, const glm::vec3 &light_dir,
                       float &out_radius) -> glm::mat4 {
  const auto center = bounds.Center();
  const float radius = std::max(bounds.Radius(), 0.001F);
  out_radius = radius;
  const float distance = radius * 3.0F;
  const glm::vec3 light_pos = center + light_dir * distance;
  const glm::vec3 up =
      std::abs(light_dir.y) > 0.99F ? glm::vec3(0.0F, 0.0F, 1.0F) : glm::vec3(0.0F, 1.0F, 0.0F);
  const float half_extent = radius * 1.5F;
  return glm::orthoRH_ZO(-half_extent, half_extent, -half_extent, half_extent,
                         distance - radius * 1.8F, distance + radius * 1.8F)
         * glm::lookAtRH(light_pos, center, up);
}

auto MakeUBOBuffer(vkw::Allocator &allocator, VkDeviceSize size) -> vkw::Buffer {
  return allocator.CreateBuffer(vkw::BufferDesc{
      .size = size,
      .usage = VK_BUFFER_USAGE_2_UNIFORM_BUFFER_BIT,
      .memory_usage = VMA_MEMORY_USAGE_AUTO,
      .flags = static_cast<VmaAllocationCreateFlags>(
                   VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT)
               | static_cast<VmaAllocationCreateFlags>(VMA_ALLOCATION_CREATE_MAPPED_BIT),
  });
}

// Device-local SSBO for GPU-written data (Forward+ tile tables); never
// touched from the CPU after creation.
auto MakeSSBOBuffer(vkw::Allocator &allocator, VkDeviceSize size) -> vkw::Buffer {
  return allocator.CreateBuffer(vkw::BufferDesc{
      .size = size,
      .usage = VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT,
  });
}

// Compute-written indirect draw list / count buffer (accessed through BDA by
// the cull shader, filled/read by the transfer and draw-indirect stages).
auto MakeIndirectBuffer(vkw::Allocator &allocator, VkDeviceSize size) -> vkw::Buffer {
  return allocator.CreateBuffer(vkw::BufferDesc{
      .size = size,
      .usage = VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_2_INDIRECT_BUFFER_BIT
               | VK_BUFFER_USAGE_2_TRANSFER_DST_BIT
               | VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT,
  });
}

auto Run(vkw::Device &dev, VkSurfaceKHR surface, vkw::example::Win32Window &window,
         vkw::Allocator &allocator, const vkw::example::Scene &scene,
         const vkw::example::GpuScene &gpu_scene, vkw::example::ArcballCamera &camera,
         vkw::example::FpsCamera &fps_camera, bool use_fps_camera, int max_frames) -> bool {
  if (!dev.DescriptorIndexingSupported()) {
    std::fprintf(stderr, "gltf_renderer: device lacks descriptor indexing support for bindless\n");
    return false;
  }

  const auto initial_size = window.ClientSize();
  const VkExtent2D initial_extent{
      .width = initial_size.width,
      .height = initial_size.height,
  };
  const auto queue_family = dev.GraphicsQueue().family_index;

  vkw::Swapchain swapchain;
  if (swapchain.Init(dev, dev.GraphicsQueue(), surface, initial_extent, true) != VK_SUCCESS) {
    return false;
  }

  // --- Bindless texture registry (set 2): slot 0 is the default white texture.
  vkw::BindlessTextures bindless;
  if (bindless.Init(dev, kBindlessCapacity, gpu_scene.TextureView(-1), gpu_scene.TextureSampler(-1),
                    VK_SHADER_STAGE_FRAGMENT_BIT)
      != VK_SUCCESS) {
    return false;
  }
  std::vector<std::uint32_t> bindless_texture_indices;
  bindless_texture_indices.reserve(scene.Textures().size());
  for (std::uint32_t i = 0; i < scene.Textures().size(); ++i) {
    const auto index = bindless.Register(gpu_scene.TextureView(static_cast<std::int32_t>(i)),
                                         gpu_scene.TextureSampler(static_cast<std::int32_t>(i)));
    if (index == vkw::BindlessTextures::kInvalidIndex) {
      return false;
    }
    bindless_texture_indices.push_back(index);
  }
  const auto bindless_index = [&](std::int32_t texture_index) -> std::uint32_t {
    return texture_index >= 0
                   && static_cast<std::size_t>(texture_index) < bindless_texture_indices.size()
               ? bindless_texture_indices[static_cast<std::size_t>(texture_index)]
               : 0;
  };

  // Materials rendered in the transparent pass: BLEND alpha mode, any
  // transmission (KHR_materials_transmission is a see-through pass in the
  // glTF spec, whatever the alpha mode), or a translucent base factor.
  const auto is_transparent_primitive = [&](const vkw::example::ScenePrimitive &primitive) -> bool {
    const vkw::example::SceneMaterial &material = scene.Materials()[primitive.material];
    return material.alpha_mode == vkw::example::SceneAlphaMode::Blend
           || material.transmission > 0.0F || material.base_color.a < 1.0F;
  };

  // --- Lighting state (static light).
  const glm::vec3 light_dir = glm::normalize(glm::vec3(0.45F, 0.8F, 0.55F));
  float scene_radius = 0.0F;
  const glm::mat4 light_view_proj = MakeLightViewProj(scene.Bounds(), light_dir, scene_radius);
  const LightingData lighting_data{
      .light_dir = glm::vec4(light_dir, 0.0F),
      .light_color = glm::vec4(2.4F, 2.3F, 2.2F, 1.0F),
      .light_view_proj = light_view_proj,
      // z: use the environment map (1) or procedural environment (0);
      // w: environment intensity scale from the glTF extras.
      .shadow_params = glm::vec4(0.002F, 0.5F, gpu_scene.HasEnvironment() ? 1.0F : 0.0F,
                                 scene.EnvironmentIntensity()),
  };

  // Synthetic punctual lights exercised by the Forward+ tile culling pass.
  // Positions and ranges scale with the scene bounds so every scene gets
  // lights near its subjects; the shading falloff in forward.frag is a
  // windowed (non-physical) curve over `position.w`, keeping the result
  // scale-invariant. Directional key/fill/rim and environment IBL remain
  // global and are shaded for every fragment.
  const glm::vec3 bounds_center = scene.Bounds().Center();
  const float bounds_radius = std::max(scene.Bounds().Radius(), 0.001F);
  const glm::vec3 spot_position = bounds_center + glm::vec3(0.0F, 0.35F, 0.20F) * bounds_radius;
  const glm::vec3 spot_direction = glm::normalize(bounds_center - spot_position);
  const std::array<PointLightData, 4> point_lights = {{
      {.position = glm::vec4(bounds_center + glm::vec3(0.20F, 0.15F, 0.25F) * bounds_radius,
                             bounds_radius * 1.2F),
       .color = glm::vec4(3.0F, 1.86F, 0.90F, 0.0F),
       .direction = glm::vec4(0.0F, -1.0F, 0.0F, 0.0F),
       .params = glm::vec4(0.0F)},
      {.position = glm::vec4(bounds_center + glm::vec3(-0.25F, 0.10F, -0.10F) * bounds_radius,
                             bounds_radius * 1.0F),
       .color = glm::vec4(0.77F, 1.10F, 2.20F, 0.0F),
       .direction = glm::vec4(0.0F, -1.0F, 0.0F, 0.0F),
       .params = glm::vec4(0.0F)},
      {.position = glm::vec4(spot_position, bounds_radius * 1.6F),
       .color = glm::vec4(4.0F, 3.80F, 3.60F, 1.0F),
       .direction = glm::vec4(spot_direction, 0.0F),
       .params = glm::vec4(0.86F, 0.64F, 0.0F, 0.0F)},
      {.position = glm::vec4(bounds_center + glm::vec3(0.05F, -0.05F, 0.30F) * bounds_radius,
                             bounds_radius * 0.9F),
       .color = glm::vec4(1.62F, 1.35F, 0.90F, 0.0F),
       .direction = glm::vec4(0.0F, -1.0F, 0.0F, 0.0F),
       .params = glm::vec4(0.0F)},
  }};

  // --- Material SSBO (set 3) uploaded through the Uploader.
  vkw::Uploader uploader;
  if (uploader.Init(dev, dev.GraphicsQueue()) != VK_SUCCESS) {
    return false;
  }
  std::vector<MaterialData> materials;
  materials.reserve(scene.Materials().size());
  for (const vkw::example::SceneMaterial &material : scene.Materials()) {
    materials.push_back(MaterialData{
        .base_color = material.base_color,
        .params0 = glm::vec4(material.metallic, material.roughness, material.clearcoat,
                             material.clearcoat_roughness),
        .params1 = glm::vec4(material.transmission, material.ior, material.specular, 0.0F),
        .emissive = glm::vec4(material.emissive, 0.0F),
        .texture_indices = glm::uvec2(bindless_index(material.base_color_texture),
                                      bindless_index(material.metallic_roughness_texture)),
        .reserved = glm::uvec2(0),
    });
  }
  vkw::Buffer material_buffer = uploader.UploadBuffer(
      allocator, VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT, std::as_bytes(std::span(materials)));
  if (material_buffer.Handle() == VK_NULL_HANDLE) {
    return false;
  }
  vkw::Buffer point_light_buffer = uploader.UploadBuffer(
      allocator, VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT, std::as_bytes(std::span(point_lights)));
  if (point_light_buffer.Handle() == VK_NULL_HANDLE) {
    return false;
  }

  // --- Static draw data for compute culling and GPU-driven draws: one entry
  // per (instance, primitive), opaque entries first so the cull dispatch can
  // process the opaque range contiguously (used by depth prepass, forward
  // opaque and shadow); transparent entries follow and keep CPU-sorted draws.
  std::vector<DrawData> opaque_draw_data;
  std::vector<DrawData> transparent_draw_data;
  std::vector<glm::vec3> transparent_positions;
  for (const vkw::example::SceneInstance &inst : scene.Instances()) {
    for (std::uint32_t primitive_index = 0; primitive_index < inst.primitive_count;
         ++primitive_index) {
      const vkw::example::ScenePrimitive &primitive =
          scene.Primitives()[inst.first_primitive + primitive_index];
      glm::vec3 local_min(0.0F);
      glm::vec3 local_max(0.0F);
      if (primitive.index_count > 0) {
        const auto base = static_cast<std::size_t>(primitive.base_vertex);
        const std::uint32_t first_local = scene.Indices()[primitive.first_index];
        local_min = local_max = scene.Vertices()[base + first_local].position;
        for (std::uint32_t i = 1; i < primitive.index_count; ++i) {
          const std::uint32_t local_index = scene.Indices()[primitive.first_index + i];
          const glm::vec3 &position = scene.Vertices()[base + local_index].position;
          local_min = glm::min(local_min, position);
          local_max = glm::max(local_max, position);
        }
      }
      const glm::vec3 local_center = (local_min + local_max) * 0.5F;
      const glm::vec3 local_extent = (local_max - local_min) * 0.5F;
      const glm::vec3 world_center =
          glm::vec3(inst.world_matrix * glm::vec4(local_center, 1.0F));
      const glm::mat3 linear(inst.world_matrix);
      const glm::vec3 world_extent = glm::abs(linear[0]) * local_extent.x
                                     + glm::abs(linear[1]) * local_extent.y
                                     + glm::abs(linear[2]) * local_extent.z;
      const DrawData draw_data{
          .model = inst.world_matrix,
          .aabb_center = glm::vec4(world_center, 0.0F),
          .aabb_extent = glm::vec4(world_extent, 0.0F),
          .first_index = primitive.first_index,
          .index_count = primitive.index_count,
          .base_vertex = primitive.base_vertex,
          .material_index = primitive.material,
      };
      if (is_transparent_primitive(primitive)) {
        transparent_draw_data.push_back(draw_data);
        transparent_positions.push_back(glm::vec3(inst.world_matrix[3]));
      } else {
        opaque_draw_data.push_back(draw_data);
      }
    }
  }
  const std::uint32_t opaque_draw_count = static_cast<std::uint32_t>(opaque_draw_data.size());
  std::vector<DrawData> draw_data;
  draw_data.reserve(opaque_draw_data.size() + transparent_draw_data.size());
  for (const DrawData &draw : opaque_draw_data) {
    draw_data.push_back(draw);
  }
  std::vector<DrawItem> transparent_draw_items;
  transparent_draw_items.reserve(transparent_draw_data.size());
  for (std::size_t i = 0; i < transparent_draw_data.size(); ++i) {
    const DrawData &draw = transparent_draw_data[i];
    const std::uint32_t draw_index = static_cast<std::uint32_t>(draw_data.size());
    draw_data.push_back(draw);
    transparent_draw_items.push_back(DrawItem{
        .draw_index = draw_index,
        .first_index = draw.first_index,
        .index_count = draw.index_count,
        .base_vertex = draw.base_vertex,
        .sort_position = transparent_positions[i],
    });
  }
  if (draw_data.empty()) {
    return false;
  }
  vkw::Buffer draw_data_buffer = uploader.UploadBuffer(
      allocator,
      VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT,
      std::as_bytes(std::span(draw_data)));
  if (draw_data_buffer.Handle() == VK_NULL_HANDLE) {
    return false;
  }
  {
    std::uint64_t upload_value = 0;
    if (uploader.Flush(upload_value) != VK_SUCCESS || uploader.Wait(upload_value) != VK_SUCCESS) {
      return false;
    }
  }

  // --- Descriptor set layouts: 0 frame, 1 pass, 2 bindless, 3 material.
  const auto make_ubo_binding = [](std::uint32_t binding) {
    return VkDescriptorSetLayoutBinding{
        .binding = binding,
        .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
        .descriptorCount = 1,
        .stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_COMPUTE_BIT,
    };
  };
  const auto make_ssbo_binding = [](std::uint32_t binding) {
    return VkDescriptorSetLayoutBinding{
        .binding = binding,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = 1,
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
    };
  };
  vkw::DescriptorSetLayout frame_layout;
  {
    const std::array<VkDescriptorSetLayoutBinding, 6> bindings = {{
        make_ubo_binding(0),
        make_ubo_binding(1),
        make_ubo_binding(2),
        make_ssbo_binding(3),  // Forward+ tile info (per frame in flight)
        make_ssbo_binding(4),  // Forward+ tile light indices (per frame in flight)
        make_ssbo_binding(5),  // punctual lights (shared, read-only)
    }};
    if (frame_layout.Init(dev, bindings) != VK_SUCCESS) {
      return false;
    }
  }
  vkw::DescriptorSetLayout pass_layout;
  {
    const auto make_sampled = [](std::uint32_t binding, VkShaderStageFlags stages) {
      return VkDescriptorSetLayoutBinding{
          .binding = binding,
          .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
          .descriptorCount = 1,
          .stageFlags = stages,
      };
    };
    const std::array<VkDescriptorSetLayoutBinding, 3> bindings = {{
        make_sampled(0, VK_SHADER_STAGE_FRAGMENT_BIT),  // shadow map (comparison sampler)
        make_sampled(1, VK_SHADER_STAGE_FRAGMENT_BIT),  // environment map (equirectangular)
        make_sampled(2, VK_SHADER_STAGE_COMPUTE_BIT),   // resolved depth for tile culling
    }};
    if (pass_layout.Init(dev, bindings) != VK_SUCCESS) {
      return false;
    }
  }
  vkw::DescriptorSetLayout material_layout;
  {
    const std::array<VkDescriptorSetLayoutBinding, 1> bindings = {{
        VkDescriptorSetLayoutBinding{
            .binding = 0,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
        },
    }};
    if (material_layout.Init(dev, bindings) != VK_SUCCESS) {
      return false;
    }
  }

  const std::array<VkDescriptorSetLayout, 4> descriptor_layouts = {
      frame_layout.Handle(),
      pass_layout.Handle(),
      bindless.Layout().Handle(),
      material_layout.Handle(),
  };

  vkw::PipelineLayout pipeline_layout;
  {
    const std::array<VkPushConstantRange, 1> push_ranges = {{
        VkPushConstantRange{
            .stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_COMPUTE_BIT,
            .offset = 0,
            .size = 128,
        },
    }};
    if (pipeline_layout.Init(dev, descriptor_layouts, push_ranges) != VK_SUCCESS) {
      return false;
    }
  }

  // --- Descriptor pools and sets.
  vkw::DescriptorPool frame_pool;
  vkw::DescriptorPool pass_pool;
  vkw::DescriptorPool material_pool;
  vkw::DescriptorSet pass_set;
  vkw::DescriptorSet material_set;
  {
    const std::array<VkDescriptorPoolSize, 2> frame_sizes = {{
        VkDescriptorPoolSize{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 3 * swapchain.FramesInFlight()},
        VkDescriptorPoolSize{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3 * swapchain.FramesInFlight()},
    }};
    if (frame_pool.Init(dev, frame_sizes, swapchain.FramesInFlight()) != VK_SUCCESS) {
      return false;
    }
    const std::array<VkDescriptorPoolSize, 1> pass_sizes = {{
        VkDescriptorPoolSize{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 3},
    }};
    if (pass_pool.Init(dev, pass_sizes, 1) != VK_SUCCESS) {
      return false;
    }
    pass_set = pass_pool.Allocate(pass_layout);
    if (pass_set.Handle() == VK_NULL_HANDLE) {
      return false;
    }
    const std::array<VkDescriptorPoolSize, 1> material_sizes = {{
        VkDescriptorPoolSize{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
    }};
    if (material_pool.Init(dev, material_sizes, 1) != VK_SUCCESS) {
      return false;
    }
    material_set = material_pool.Allocate(material_layout);
    if (material_set.Handle() == VK_NULL_HANDLE) {
      return false;
    }
    const VkDescriptorBufferInfo material_info{
        .buffer = material_buffer.Handle(),
        .offset = 0,
        .range = VK_WHOLE_SIZE,
    };
    const std::array<VkWriteDescriptorSet, 1> material_writes = {{
        VkWriteDescriptorSet{
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = material_set.Handle(),
            .dstBinding = 0,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .pBufferInfo = &material_info,
        },
    }};
    material_set.Update(material_writes);
  }

  // --- Pipelines.
  vkw::SpirvReflection forward_reflection;
  if (!forward_reflection.AddStage(VK_SHADER_STAGE_VERTEX_BIT, std::span(forward_vert_spv))
      || !forward_reflection.AddStage(VK_SHADER_STAGE_FRAGMENT_BIT, std::span(forward_frag_spv))
      || !forward_reflection.ValidateVertexInput(forward_reflection.VertexInputBindings(),
                                                 forward_reflection.VertexInputAttributes())) {
    return false;
  }

  vkw::GraphicsPipeline shadow_pipeline;
  {
    const std::array<VkVertexInputBindingDescription, 1> bindings = {{
        VkVertexInputBindingDescription{
            .binding = 0,
            .stride = sizeof(vkw::example::SceneVertex),
            .inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
        },
    }};
    const std::array<VkVertexInputAttributeDescription, 1> attributes = {{
        VkVertexInputAttributeDescription{
            .location = 0,
            .binding = 0,
            .format = VK_FORMAT_R32G32B32_SFLOAT,
            .offset = 0,
        },
    }};
    if (vkw::GraphicsPipelineBuilder(pipeline_layout.Handle(), std::span(shadow_vert_spv),
                                     std::span(shadow_frag_spv))
            .DepthFormat(kDepthFormat)
            .DepthTest(true)
            .DepthWrite(true)
            .DepthCompareOp(VK_COMPARE_OP_LESS)
            .CullMode(VK_CULL_MODE_NONE)
            .VertexInput(bindings, attributes)
            .Build(dev, shadow_pipeline)
        != VK_SUCCESS) {
      return false;
    }
  }

  // Forward+ depth prepass: MSAA depth only (empty fragment shader), later
  // resolved to the single-sampled depth image the culling pass reads.
  vkw::GraphicsPipeline depth_pipeline;
  if (vkw::GraphicsPipelineBuilder(pipeline_layout.Handle(), std::span(forward_vert_spv),
                                   std::span(shadow_frag_spv))
          .DepthFormat(kDepthFormat)
          .DepthTest(true)
          .DepthWrite(true)
          .DepthCompareOp(VK_COMPARE_OP_LESS)
          .CullMode(VK_CULL_MODE_NONE)
          .Samples(VK_SAMPLE_COUNT_4_BIT)
          .VertexInput(forward_reflection.VertexInputBindings(),
                       forward_reflection.VertexInputAttributes())
          .Build(dev, depth_pipeline)
      != VK_SUCCESS) {
    return false;
  }

  // Forward+ shading pass: renders the scene directly into a 4x MSAA color
  // attachment, resolved to the swapchain image. Depth comes from the
  // prepass (LOAD_OP_LOAD at record time), so depth writes are disabled and
  // the comparison is LESS_OR_EQUAL against the stored prepass depth.
  // (The former fullscreen lighting pass is replaced by the compute
  // culling pipeline below plus per-fragment tile-light evaluation.)
  vkw::GraphicsPipeline forward_pipeline;
  if (vkw::GraphicsPipelineBuilder(pipeline_layout.Handle(), std::span(forward_vert_spv),
                                   std::span(forward_frag_spv))
          .ColorFormats(std::array<VkFormat, 1>{swapchain.Format()})
          .DepthFormat(kDepthFormat)
          .DepthTest(true)
          .DepthWrite(false)
          .DepthCompareOp(VK_COMPARE_OP_LESS_OR_EQUAL)
          .CullMode(VK_CULL_MODE_NONE)
          .Samples(VK_SAMPLE_COUNT_4_BIT)
          .VertexInput(forward_reflection.VertexInputBindings(),
                       forward_reflection.VertexInputAttributes())
          .Build(dev, forward_pipeline)
      != VK_SUCCESS) {
    return false;
  }

  // Transparent pass pipeline: same forward shading, but alpha-blended and
  // without depth writes. Drawn back-to-front after the opaque pass.
  vkw::GraphicsPipeline transparent_pipeline;
  if (vkw::GraphicsPipelineBuilder(pipeline_layout.Handle(), std::span(forward_vert_spv),
                                   std::span(forward_frag_spv))
          .ColorFormats(std::array<VkFormat, 1>{swapchain.Format()})
          .DepthFormat(kDepthFormat)
          .DepthTest(true)
          .DepthWrite(false)
          .DepthCompareOp(VK_COMPARE_OP_LESS_OR_EQUAL)
          .CullMode(VK_CULL_MODE_NONE)
          .Samples(VK_SAMPLE_COUNT_4_BIT)
          .AlphaBlend(true)
          .VertexInput(forward_reflection.VertexInputBindings(),
                       forward_reflection.VertexInputAttributes())
          .Build(dev, transparent_pipeline)
      != VK_SUCCESS) {
    return false;
  }

  // Default sky: fullscreen triangle into the MSAA color buffer before the
  // opaque pass (environment image when the scene has one, procedural
  // gradient otherwise; see sky.frag). No depth state and no depth
  // attachment in its rendering instance.
  vkw::GraphicsPipeline sky_pipeline;
  if (vkw::GraphicsPipelineBuilder(pipeline_layout.Handle(), std::span(sky_vert_spv),
                                   std::span(sky_frag_spv))
          .ColorFormats(std::array<VkFormat, 1>{swapchain.Format()})
          .CullMode(VK_CULL_MODE_NONE)
          .Samples(VK_SAMPLE_COUNT_4_BIT)
          .Build(dev, sky_pipeline)
      != VK_SUCCESS) {
    return false;
  }

  vkw::ComputePipeline light_cull_pipeline;
  if (light_cull_pipeline.Init(dev, pipeline_layout.Handle(), std::span(light_cull_comp_spv))
      != VK_SUCCESS) {
    return false;
  }

  vkw::ComputePipeline draw_cull_pipeline;
  if (draw_cull_pipeline.Init(dev, pipeline_layout.Handle(), std::span(draw_cull_comp_spv))
      != VK_SUCCESS) {
    return false;
  }

  vkw::RenderGraph graph;

  vkw::FrameSync frame_sync;
  if (frame_sync.Init(dev, swapchain.FramesInFlight()) != VK_SUCCESS) {
    return false;
  }

  // Shadow map (fixed size, depth asymptote sampled with a compare sampler).
  vkw::Image shadow_image;
  vkw::ImageView shadow_view;
  vkw::Sampler shadow_sampler;
  {
    const VkImageCreateInfo shadow_info{
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = kDepthFormat,
        .extent = {.width = kShadowMapSize, .height = kShadowMapSize, .depth = 1},
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT
                                                | VK_IMAGE_USAGE_SAMPLED_BIT),
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    shadow_image = allocator.CreateImage(shadow_info);
    if (shadow_image.Handle() == VK_NULL_HANDLE) {
      return false;
    }
    const VkImageViewCreateInfo shadow_view_info{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = shadow_image.Handle(),
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = kDepthFormat,
        .subresourceRange = {.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
                             .baseMipLevel = 0,
                             .levelCount = 1,
                             .baseArrayLayer = 0,
                             .layerCount = 1},
    };
    shadow_view = allocator.CreateImageView(shadow_view_info);
    if (shadow_view.Handle() == VK_NULL_HANDLE) {
      return false;
    }
    const VkSamplerCreateInfo shadow_sampler_info{
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_LINEAR,
        .minFilter = VK_FILTER_LINEAR,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
        .mipLodBias = 0.0F,
        .anisotropyEnable = VK_FALSE,
        .maxAnisotropy = 1.0F,
        .compareEnable = VK_TRUE,
        .compareOp = VK_COMPARE_OP_LESS_OR_EQUAL,
        .minLod = 0.0F,
        .maxLod = 0.0F,
        .borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE,
        .unnormalizedCoordinates = VK_FALSE,
    };
    shadow_sampler = allocator.CreateSampler(shadow_sampler_info);
    if (shadow_sampler.Handle() == VK_NULL_HANDLE) {
      return false;
    }
  }

  // Persistent graph resource: the shadow map survives across frames and its
  // layout state is tracked by the render graph.
  const vkw::ImageHandle shadow_handle = graph.ImportImage(
      vkw::RenderImageDesc{
          .name = "shadow",
          .format = kDepthFormat,
          .extent = {kShadowMapSize, kShadowMapSize},
          .aspect = VK_IMAGE_ASPECT_DEPTH_BIT,
          .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
      },
      shadow_image.Handle(), shadow_view.Handle(), VK_IMAGE_LAYOUT_UNDEFINED);
  const vkw::BufferHandle draw_data_handle = graph.ImportBuffer(
      vkw::RenderBufferDesc{
          .name = "draw_data",
          .size = draw_data_buffer.Size(),
          .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
      },
      draw_data_buffer.Handle(), draw_data_buffer.Address());

  // Nearest sampler for the depth combined descriptor read by tile culling.
  vkw::Sampler nearest_sampler;
  {
    const VkSamplerCreateInfo sampler_info{
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_NEAREST,
        .minFilter = VK_FILTER_NEAREST,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .mipLodBias = 0.0F,
        .anisotropyEnable = VK_FALSE,
        .maxAnisotropy = 1.0F,
        .compareEnable = VK_FALSE,
        .minLod = 0.0F,
        .maxLod = 0.0F,
        .borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK,
        .unnormalizedCoordinates = VK_FALSE,
    };
    nearest_sampler = allocator.CreateSampler(sampler_info);
    if (nearest_sampler.Handle() == VK_NULL_HANDLE) {
      return false;
    }
  }

  std::vector<vkw::CommandPool> pools;
  std::vector<VkCommandBuffer> command_buffers;
  std::vector<vkw::Buffer> camera_buffers;
  std::vector<vkw::Buffer> frame_buffers;
  std::vector<vkw::Buffer> lighting_buffers;
  std::vector<vkw::Buffer> tile_info_buffers;
  std::vector<vkw::Buffer> tile_light_buffers;
  std::vector<vkw::Buffer> opaque_indirect_buffers;
  std::vector<vkw::Buffer> opaque_count_buffers;
  std::vector<vkw::Buffer> shadow_indirect_buffers;
  std::vector<vkw::Buffer> shadow_count_buffers;
  std::vector<vkw::DescriptorSet> frame_sets;

  // Pass-sized resources recreated with the swapchain extent: the
  // single-sampled depth resolved from the MSAA depth prepass (read by the
  // tile culling pass), plus the 4x MSAA depth and color attachments.
  vkw::Image depth_image;
  vkw::ImageView depth_view;
  vkw::Image msaa_depth_image;
  vkw::ImageView msaa_depth_view;
  vkw::Image msaa_color_image;
  vkw::ImageView msaa_color_view;

  const auto create_pass_resources = [&](VkExtent2D extent) -> bool {
    const auto make_image_view = [&](VkFormat format, VkSampleCountFlagBits samples,
                                     VkImageUsageFlags usage, VkImageAspectFlags aspect,
                                     vkw::Image &image, vkw::ImageView &view) -> bool {
      const VkImageCreateInfo image_info{
          .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
          .imageType = VK_IMAGE_TYPE_2D,
          .format = format,
          .extent = {.width = extent.width, .height = extent.height, .depth = 1},
          .mipLevels = 1,
          .arrayLayers = 1,
          .samples = samples,
          .tiling = VK_IMAGE_TILING_OPTIMAL,
          .usage = usage,
          .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
          .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      };
      image = allocator.CreateImage(image_info);
      if (image.Handle() == VK_NULL_HANDLE) {
        return false;
      }
      const VkImageViewCreateInfo view_info{
          .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
          .image = image.Handle(),
          .viewType = VK_IMAGE_VIEW_TYPE_2D,
          .format = format,
          .subresourceRange = {.aspectMask = aspect,
                               .baseMipLevel = 0,
                               .levelCount = 1,
                               .baseArrayLayer = 0,
                               .layerCount = 1},
      };
      view = allocator.CreateImageView(view_info);
      return view.Handle() != VK_NULL_HANDLE;
    };

    const VkImageUsageFlags depth_usage = static_cast<VkImageUsageFlags>(
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
    if (!make_image_view(kDepthFormat, VK_SAMPLE_COUNT_1_BIT, depth_usage,
                         VK_IMAGE_ASPECT_DEPTH_BIT, depth_image, depth_view)
        || !make_image_view(kDepthFormat, VK_SAMPLE_COUNT_4_BIT,
                            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_ASPECT_DEPTH_BIT,
                            msaa_depth_image, msaa_depth_view)
        || !make_image_view(swapchain.Format(), VK_SAMPLE_COUNT_4_BIT,
                            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_IMAGE_ASPECT_COLOR_BIT,
                            msaa_color_image, msaa_color_view)) {
      return false;
    }
    const VkDescriptorImageInfo shadow_info{
        .sampler = shadow_sampler.Handle(),
        .imageView = shadow_view.Handle(),
        .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
    };
    const VkDescriptorImageInfo environment_info{
        .sampler = gpu_scene.EnvironmentSampler(),
        .imageView = gpu_scene.EnvironmentView(),
        .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
    };
    const VkDescriptorImageInfo depth_info{
        .sampler = nearest_sampler.Handle(),
        .imageView = depth_view.Handle(),
        .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
    };
    const std::array<VkWriteDescriptorSet, 3> writes = {{
        VkWriteDescriptorSet{
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = pass_set.Handle(),
            .dstBinding = 0,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .pImageInfo = &shadow_info,
        },
        VkWriteDescriptorSet{
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = pass_set.Handle(),
            .dstBinding = 1,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .pImageInfo = &environment_info,
        },
        VkWriteDescriptorSet{
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = pass_set.Handle(),
            .dstBinding = 2,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .pImageInfo = &depth_info,
        },
    }};
    pass_set.Update(writes);
    return true;
  };

  const auto create_frame_resources = [&](std::uint32_t count, VkExtent2D extent) -> bool {
    pools.clear();
    command_buffers.clear();
    camera_buffers.clear();
    frame_buffers.clear();
    lighting_buffers.clear();
    tile_info_buffers.clear();
    tile_light_buffers.clear();
    opaque_indirect_buffers.clear();
    opaque_count_buffers.clear();
    shadow_indirect_buffers.clear();
    shadow_count_buffers.clear();
    frame_sets.clear();
    frame_pool.Reset();
    {
      const std::array<VkDescriptorPoolSize, 2> frame_sizes = {{
          VkDescriptorPoolSize{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 3 * count},
          VkDescriptorPoolSize{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3 * count},
      }};
      if (frame_pool.Init(dev, frame_sizes, count) != VK_SUCCESS) {
        return false;
      }
    }
    const VkDeviceSize indirect_size =
        static_cast<VkDeviceSize>(std::max<std::uint32_t>(opaque_draw_count, 1U))
        * sizeof(VkDrawIndexedIndirectCommand);
    for (std::uint32_t i = 0; i < count; ++i) {
      pools.emplace_back();
      if (pools.back().Init(dev, queue_family) != VK_SUCCESS) {
        return false;
      }
      const VkCommandBuffer cmd = pools.back().Allocate();
      if (cmd == VK_NULL_HANDLE) {
        return false;
      }
      command_buffers.push_back(cmd);

      camera_buffers.push_back(MakeUBOBuffer(allocator, sizeof(CameraData)));
      frame_buffers.push_back(MakeUBOBuffer(allocator, sizeof(FrameData)));
      lighting_buffers.push_back(MakeUBOBuffer(allocator, sizeof(LightingData)));
      const std::uint32_t tile_count = ((extent.width + kTileSize - 1) / kTileSize)
                                       * ((extent.height + kTileSize - 1) / kTileSize);
      tile_info_buffers.push_back(
          MakeSSBOBuffer(allocator, static_cast<VkDeviceSize>(tile_count) * sizeof(TileInfo)));
      tile_light_buffers.push_back(MakeSSBOBuffer(
          allocator,
          static_cast<VkDeviceSize>(tile_count) * kMaxLightsPerTile * sizeof(std::uint32_t)));
      opaque_indirect_buffers.push_back(MakeIndirectBuffer(allocator, indirect_size));
      opaque_count_buffers.push_back(MakeIndirectBuffer(allocator, sizeof(std::uint32_t)));
      shadow_indirect_buffers.push_back(MakeIndirectBuffer(allocator, indirect_size));
      shadow_count_buffers.push_back(MakeIndirectBuffer(allocator, sizeof(std::uint32_t)));
      if (camera_buffers.back().Handle() == VK_NULL_HANDLE
          || frame_buffers.back().Handle() == VK_NULL_HANDLE
          || lighting_buffers.back().Handle() == VK_NULL_HANDLE
          || tile_info_buffers.back().Handle() == VK_NULL_HANDLE
          || tile_light_buffers.back().Handle() == VK_NULL_HANDLE
          || opaque_indirect_buffers.back().Handle() == VK_NULL_HANDLE
          || opaque_count_buffers.back().Handle() == VK_NULL_HANDLE
          || shadow_indirect_buffers.back().Handle() == VK_NULL_HANDLE
          || shadow_count_buffers.back().Handle() == VK_NULL_HANDLE) {
        return false;
      }
      VKW_ASSERT(lighting_buffers.back().Write(std::span(&lighting_data, 1)));

      frame_sets.push_back(frame_pool.Allocate(frame_layout));
      if (frame_sets.back().Handle() == VK_NULL_HANDLE) {
        return false;
      }
      const VkDescriptorBufferInfo camera_info{
          .buffer = camera_buffers.back().Handle(),
          .offset = 0,
          .range = sizeof(CameraData),
      };
      const VkDescriptorBufferInfo frame_info{
          .buffer = frame_buffers.back().Handle(),
          .offset = 0,
          .range = sizeof(FrameData),
      };
      const VkDescriptorBufferInfo lighting_info{
          .buffer = lighting_buffers.back().Handle(),
          .offset = 0,
          .range = sizeof(LightingData),
      };
      const VkDescriptorBufferInfo tile_info_info{
          .buffer = tile_info_buffers.back().Handle(),
          .offset = 0,
          .range = VK_WHOLE_SIZE,
      };
      const VkDescriptorBufferInfo tile_lights_info{
          .buffer = tile_light_buffers.back().Handle(),
          .offset = 0,
          .range = VK_WHOLE_SIZE,
      };
      const VkDescriptorBufferInfo point_lights_info{
          .buffer = point_light_buffer.Handle(),
          .offset = 0,
          .range = VK_WHOLE_SIZE,
      };
      const VkDescriptorSet set_handle = frame_sets.back().Handle();
      const std::array<VkWriteDescriptorSet, 6> writes = {{
          VkWriteDescriptorSet{
              .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
              .dstSet = set_handle,
              .dstBinding = 0,
              .descriptorCount = 1,
              .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
              .pBufferInfo = &camera_info,
          },
          VkWriteDescriptorSet{
              .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
              .dstSet = set_handle,
              .dstBinding = 1,
              .descriptorCount = 1,
              .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
              .pBufferInfo = &frame_info,
          },
          VkWriteDescriptorSet{
              .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
              .dstSet = set_handle,
              .dstBinding = 2,
              .descriptorCount = 1,
              .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
              .pBufferInfo = &lighting_info,
          },
          VkWriteDescriptorSet{
              .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
              .dstSet = set_handle,
              .dstBinding = 3,
              .descriptorCount = 1,
              .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
              .pBufferInfo = &tile_info_info,
          },
          VkWriteDescriptorSet{
              .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
              .dstSet = set_handle,
              .dstBinding = 4,
              .descriptorCount = 1,
              .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
              .pBufferInfo = &tile_lights_info,
          },
          VkWriteDescriptorSet{
              .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
              .dstSet = set_handle,
              .dstBinding = 5,
              .descriptorCount = 1,
              .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
              .pBufferInfo = &point_lights_info,
          },
      }};
      frame_sets.back().Update(writes);
    }
    return true;
  };

  if (!create_frame_resources(swapchain.FramesInFlight(), swapchain.Extent())
      || !create_pass_resources(swapchain.Extent())) {
    return false;
  }

  const auto bind_all_sets = [&](VkCommandBuffer cmd, VkPipelineLayout layout,
                                 const vkw::DescriptorSet &frame_set) {
    vkw::CmdBindDescriptorSet(dev, cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, frame_set);
    vkw::CmdBindDescriptorSet(dev, cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 1, pass_set);
    vkw::CmdBindDescriptorSet(dev, cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 2, bindless.Set());
    vkw::CmdBindDescriptorSet(dev, cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 3, material_set);
  };

  bool ok = true;
  bool printed_graph = false;
  std::uint64_t frames_presented = 0;
  auto last_frame_time = std::chrono::steady_clock::now();

  while (ok && window.ProcessMessages()) {
    const auto client_size = window.ClientSize();
    const auto mouse = window.TakeMouseInput();
    const auto width = client_size.width;
    const auto height = client_size.height;
    if (width == 0 || height == 0) {
      Sleep(10);
      continue;
    }

    if (swapchain.NeedRebuild() || width != swapchain.Extent().width
        || height != swapchain.Extent().height) {
      dev->vkDeviceWaitIdle(dev.Handle());
      if (swapchain.Recreate({.width = width, .height = height}, true) != VK_SUCCESS) {
        ok = false;
        break;
      }
      frame_sync.Shutdown();
      if (frame_sync.Init(dev, swapchain.FramesInFlight()) != VK_SUCCESS) {
        ok = false;
        break;
      }
      if (!create_frame_resources(swapchain.FramesInFlight(), swapchain.Extent())
          || !create_pass_resources(swapchain.Extent())) {
        ok = false;
        break;
      }
      printed_graph = false;
    }

    const auto extent = swapchain.Extent();
    const float aspect = static_cast<float>(extent.width) / static_cast<float>(extent.height);
    glm::mat4 view_proj;
    glm::vec3 camera_position;
    if (use_fps_camera) {
      const auto now = std::chrono::steady_clock::now();
      const float delta_time =
          std::clamp(std::chrono::duration<float>(now - last_frame_time).count(), 0.0F, 0.1F);
      last_frame_time = now;
      if (mouse.left || mouse.middle || mouse.right) {
        fps_camera.Look(static_cast<float>(mouse.delta_x), static_cast<float>(mouse.delta_y));
      }
      float speed = std::max(scene.Bounds().Radius() * 0.15F, 0.05F);
      if (window.IsKeyDown(VK_SHIFT)) {
        speed *= 4.0F;
      }
      glm::vec3 move{0.0F};
      if (window.IsKeyDown('W')) {
        move += fps_camera.Forward();
      }
      if (window.IsKeyDown('S')) {
        move -= fps_camera.Forward();
      }
      if (window.IsKeyDown('D')) {
        move += fps_camera.Right();
      }
      if (window.IsKeyDown('A')) {
        move -= fps_camera.Right();
      }
      if (window.IsKeyDown('E') || window.IsKeyDown(VK_SPACE)) {
        move += fps_camera.Up();
      }
      if (window.IsKeyDown('Q')) {
        move -= fps_camera.Up();
      }
      if (const float move_length = glm::length(move); move_length > 0.0F) {
        fps_camera.Translate(move / move_length * speed * delta_time);
      }
      if (mouse.wheel_steps != 0.0F) {
        fps_camera.Translate(fps_camera.Forward() * mouse.wheel_steps * speed * 0.25F);
      }
      view_proj = fps_camera.ViewProjection(aspect);
      camera_position = fps_camera.Position();
    } else {
      if (mouse.left) {
        camera.Orbit(static_cast<float>(mouse.delta_x), static_cast<float>(mouse.delta_y));
      }
      if (mouse.right || mouse.middle) {
        camera.Pan(static_cast<float>(mouse.delta_x), static_cast<float>(mouse.delta_y),
                   static_cast<float>(extent.width), static_cast<float>(extent.height));
      }
      if (mouse.wheel_steps != 0.0F) {
        camera.Zoom(mouse.wheel_steps);
      }
      view_proj = camera.ViewProjection(aspect);
      camera_position = camera.Position();
    }

    const auto slot = swapchain.FrameResourceIndex();
    const auto signal_value = frame_sync.BeginFrame(slot);
    if (signal_value == 0) {
      ok = false;
      break;
    }

    const auto acquire_result = swapchain.AcquireNextImage();
    if (acquire_result == VK_ERROR_OUT_OF_DATE_KHR) {
      continue;
    }
    if (acquire_result != VK_SUCCESS && acquire_result != VK_SUBOPTIMAL_KHR) {
      std::fprintf(stderr, "acquire next image failed (%s)\n", vkw::VkResultName(acquire_result));
      ok = false;
      break;
    }

    const CameraData camera_data{
        .view_proj = view_proj,
        .inv_view_proj = glm::inverse(view_proj),
        .camera_pos = glm::vec4(camera_position, 1.0F),
    };
    VKW_ASSERT(camera_buffers[slot].Write(std::span(&camera_data, 1)));
    const FrameData frame_data{
        .frame_index = static_cast<std::uint32_t>(frames_presented),
        .time = static_cast<float>(frames_presented) / 60.0F,
        .viewport_size =
            glm::vec2(static_cast<float>(extent.width), static_cast<float>(extent.height)),
        .light_count = static_cast<std::uint32_t>(point_lights.size()),
    };
    VKW_ASSERT(frame_buffers[slot].Write(std::span(&frame_data, 1)));

    const VkCommandBuffer cmd = command_buffers[slot];
    VKW_ASSERT(dev->vkResetCommandBuffer(cmd, 0) == VK_SUCCESS);
    const VkCommandBufferBeginInfo begin_info{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    VKW_ASSERT(dev->vkBeginCommandBuffer(cmd, &begin_info) == VK_SUCCESS);

    // --- Build and record this frame's render graph.
    graph.BeginFrame();

    const vkw::ImageHandle swapchain_handle = graph.ImportFrameImage(
        vkw::RenderImageDesc{
            .name = "swapchain",
            .format = swapchain.Format(),
            .extent = extent,
            .aspect = VK_IMAGE_ASPECT_COLOR_BIT,
            .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
        },
        swapchain.Image(), swapchain.ImageView(), VK_IMAGE_LAYOUT_UNDEFINED);
    const vkw::ImageHandle msaa_color_handle = graph.ImportFrameImage(
        vkw::RenderImageDesc{
            .name = "msaa_color",
            .format = swapchain.Format(),
            .extent = extent,
            .aspect = VK_IMAGE_ASPECT_COLOR_BIT,
            .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
            .samples = VK_SAMPLE_COUNT_4_BIT,
        },
        msaa_color_image.Handle(), msaa_color_view.Handle(), VK_IMAGE_LAYOUT_UNDEFINED);
    const vkw::ImageHandle msaa_depth_handle = graph.ImportFrameImage(
        vkw::RenderImageDesc{
            .name = "msaa_depth",
            .format = kDepthFormat,
            .extent = extent,
            .aspect = VK_IMAGE_ASPECT_DEPTH_BIT,
            .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
            .samples = VK_SAMPLE_COUNT_4_BIT,
        },
        msaa_depth_image.Handle(), msaa_depth_view.Handle(), VK_IMAGE_LAYOUT_UNDEFINED);
    const vkw::ImageHandle depth_handle = graph.ImportFrameImage(
        vkw::RenderImageDesc{
            .name = "depth",
            .format = kDepthFormat,
            .extent = extent,
            .aspect = VK_IMAGE_ASPECT_DEPTH_BIT,
            .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        },
        depth_image.Handle(), depth_view.Handle(), VK_IMAGE_LAYOUT_UNDEFINED);
    const vkw::BufferHandle tile_info_handle = graph.ImportFrameBuffer(
        vkw::RenderBufferDesc{
            .name = "tile_info",
            .size = tile_info_buffers[slot].Size(),
            .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        },
        tile_info_buffers[slot].Handle());
    const vkw::BufferHandle tile_light_handle = graph.ImportFrameBuffer(
        vkw::RenderBufferDesc{
            .name = "tile_lights",
            .size = tile_light_buffers[slot].Size(),
            .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        },
        tile_light_buffers[slot].Handle());
    const auto import_indirect_buffer = [&](const vkw::Buffer &buffer,
                                            const char *name) -> vkw::BufferHandle {
      return graph.ImportFrameBuffer(
          vkw::RenderBufferDesc{
              .name = name,
              .size = buffer.Size(),
              .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT
                       | VK_BUFFER_USAGE_TRANSFER_DST_BIT
                       | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
          },
          buffer.Handle(), buffer.Address());
    };
    const vkw::BufferHandle opaque_indirect_handle =
        import_indirect_buffer(opaque_indirect_buffers[slot], "opaque_indirect");
    const vkw::BufferHandle opaque_count_handle =
        import_indirect_buffer(opaque_count_buffers[slot], "opaque_count");
    const vkw::BufferHandle shadow_indirect_handle =
        import_indirect_buffer(shadow_indirect_buffers[slot], "shadow_indirect");
    const vkw::BufferHandle shadow_count_handle =
        import_indirect_buffer(shadow_count_buffers[slot], "shadow_count");

    graph.AddPass("cull reset", [&](vkw::PassBuilder &pass) {
      const vkw::BufferAccess transfer_write{
          .stage = vkw::stage::kTransfer,
          .access = vkw::access::kTransferWrite,
      };
      pass.Write(opaque_count_handle, transfer_write);
      pass.Write(shadow_count_handle, transfer_write);
      pass.Record([&](vkw::PassContext &ctx) {
        const VkCommandBuffer pass_cmd = ctx.Cmd();
        vkw::CmdFillBuffer(dev, pass_cmd, ctx.Buffer(opaque_count_handle), 0,
                           sizeof(std::uint32_t), 0);
        vkw::CmdFillBuffer(dev, pass_cmd, ctx.Buffer(shadow_count_handle), 0,
                           sizeof(std::uint32_t), 0);
      });
    });

    graph.AddPass("cull opaque", [&](vkw::PassBuilder &pass) {
      pass.Read(draw_data_handle, vkw::BufferAccess{
                                      .stage = vkw::stage::kComputeShader,
                                      .access = vkw::access::kShaderStorageRead,
                                  });
      pass.Write(opaque_indirect_handle, vkw::BufferAccess{
                                             .stage = vkw::stage::kComputeShader,
                                             .access = vkw::access::kShaderStorageWrite,
                                         });
      pass.ReadWrite(opaque_count_handle,
                     vkw::BufferAccess{
                         .stage = vkw::stage::kComputeShader,
                         .access = vkw::access::kShaderStorageRead
                                   | vkw::access::kShaderStorageWrite,
                     });
      pass.Record([&](vkw::PassContext &ctx) {
        if (opaque_draw_count == 0) {
          return;
        }
        const VkCommandBuffer pass_cmd = ctx.Cmd();
        const CullPush push{
            .view_proj = view_proj,
            .draw_data_address = draw_data_buffer.Address(),
            .indirect_address = opaque_indirect_buffers[slot].Address(),
            .count_address = opaque_count_buffers[slot].Address(),
            .first_draw = 0,
            .draw_count = opaque_draw_count,
        };
        vkw::CmdBindPipeline(dev, pass_cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                             draw_cull_pipeline.Handle());
        vkw::CmdPushConstants(dev, pass_cmd, pipeline_layout.Handle(),
                              VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_COMPUTE_BIT, push);
        vkw::CmdDispatch(dev, pass_cmd, (opaque_draw_count + 63U) / 64U);
      });
    });

    graph.AddPass("cull shadow", [&](vkw::PassBuilder &pass) {
      pass.Read(draw_data_handle, vkw::BufferAccess{
                                      .stage = vkw::stage::kComputeShader,
                                      .access = vkw::access::kShaderStorageRead,
                                  });
      pass.Write(shadow_indirect_handle, vkw::BufferAccess{
                                             .stage = vkw::stage::kComputeShader,
                                             .access = vkw::access::kShaderStorageWrite,
                                         });
      pass.ReadWrite(shadow_count_handle,
                     vkw::BufferAccess{
                         .stage = vkw::stage::kComputeShader,
                         .access = vkw::access::kShaderStorageRead
                                   | vkw::access::kShaderStorageWrite,
                     });
      pass.Record([&](vkw::PassContext &ctx) {
        if (opaque_draw_count == 0) {
          return;
        }
        const VkCommandBuffer pass_cmd = ctx.Cmd();
        const CullPush push{
            .view_proj = light_view_proj,
            .draw_data_address = draw_data_buffer.Address(),
            .indirect_address = shadow_indirect_buffers[slot].Address(),
            .count_address = shadow_count_buffers[slot].Address(),
            .first_draw = 0,
            .draw_count = opaque_draw_count,
        };
        vkw::CmdBindPipeline(dev, pass_cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                             draw_cull_pipeline.Handle());
        vkw::CmdPushConstants(dev, pass_cmd, pipeline_layout.Handle(),
                              VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_COMPUTE_BIT, push);
        vkw::CmdDispatch(dev, pass_cmd, (opaque_draw_count + 63U) / 64U);
      });
    });

    graph.AddPass("shadow", [&](vkw::PassBuilder &pass) {
      pass.Read(draw_data_handle, vkw::BufferAccess{
                                      .stage = vkw::stage::kVertexShader,
                                      .access = vkw::access::kShaderStorageRead,
                                  });
      pass.Read(shadow_indirect_handle, vkw::buffer_access::IndirectRead());
      pass.Read(shadow_count_handle, vkw::buffer_access::IndirectRead());
      pass.DepthStencilTarget(shadow_handle, vkw::DepthStencilTargetDesc{
                                                 .load_op = VK_ATTACHMENT_LOAD_OP_CLEAR,
                                                 .store_op = VK_ATTACHMENT_STORE_OP_STORE,
                                                 .clear_value = vkw::ClearDepth(1.0F),
                                                 .layout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                                             });
      pass.Record([&](vkw::PassContext &ctx) {
        const VkCommandBuffer pass_cmd = ctx.Cmd();
        vkw::CmdBindPipeline(dev, pass_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                             shadow_pipeline.Handle());
        bind_all_sets(pass_cmd, pipeline_layout.Handle(), frame_sets[slot]);
        const ShadowPush push{
            .light_view_proj = light_view_proj,
            .draw_data_address = draw_data_buffer.Address(),
        };
        vkw::CmdPushConstants(dev, pass_cmd, pipeline_layout.Handle(),
                              VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_COMPUTE_BIT, push);
        vkw::CmdBindVertexBuffer(dev, pass_cmd, 0, gpu_scene.VertexBuffer());
        vkw::CmdBindIndexBuffer(dev, pass_cmd, gpu_scene.IndexBuffer(), 0,
                                scene.Indices().size() * sizeof(std::uint32_t),
                                VK_INDEX_TYPE_UINT32);
        if (opaque_draw_count > 0) {
          vkw::CmdDrawIndexedIndirectCount(
              dev, pass_cmd, ctx.Buffer(shadow_indirect_handle), 0,
              ctx.Buffer(shadow_count_handle), 0, opaque_draw_count,
              static_cast<std::uint32_t>(sizeof(VkDrawIndexedIndirectCommand)));
        }
      });
    });

    graph.AddPass("depth prepass", [&](vkw::PassBuilder &pass) {
      pass.Read(draw_data_handle, vkw::BufferAccess{
                                      .stage = vkw::stage::kVertexShader,
                                      .access = vkw::access::kShaderStorageRead,
                                  });
      pass.Read(opaque_indirect_handle, vkw::buffer_access::IndirectRead());
      pass.Read(opaque_count_handle, vkw::buffer_access::IndirectRead());
      pass.DepthStencilTarget(msaa_depth_handle,
                              vkw::DepthStencilTargetDesc{
                                  .load_op = VK_ATTACHMENT_LOAD_OP_CLEAR,
                                  .store_op = VK_ATTACHMENT_STORE_OP_STORE,
                                  .clear_value = vkw::ClearDepth(1.0F),
                                  .layout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                                  .resolve =
                                      vkw::ResolveTarget{
                                          .image = depth_handle,
                                          .mode = VK_RESOLVE_MODE_AVERAGE_BIT,
                                          .layout = VK_IMAGE_LAYOUT_GENERAL,
                                          .stage = vkw::stage::kLateFragmentTests,
                                          .access = vkw::access::kDepthStencilAttachmentWrite,
                                      },
                              });
      pass.Record([&](vkw::PassContext &ctx) {
        const VkCommandBuffer pass_cmd = ctx.Cmd();
        vkw::CmdBindPipeline(dev, pass_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                             depth_pipeline.Handle());
        bind_all_sets(pass_cmd, pipeline_layout.Handle(), frame_sets[slot]);
        const DrawPush push{.draw_data_address = draw_data_buffer.Address()};
        vkw::CmdPushConstants(dev, pass_cmd, pipeline_layout.Handle(),
                              VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_COMPUTE_BIT, push);
        vkw::CmdBindVertexBuffer(dev, pass_cmd, 0, gpu_scene.VertexBuffer());
        vkw::CmdBindIndexBuffer(dev, pass_cmd, gpu_scene.IndexBuffer(), 0,
                                scene.Indices().size() * sizeof(std::uint32_t),
                                VK_INDEX_TYPE_UINT32);
        if (opaque_draw_count > 0) {
          vkw::CmdDrawIndexedIndirectCount(
              dev, pass_cmd, ctx.Buffer(opaque_indirect_handle), 0,
              ctx.Buffer(opaque_count_handle), 0, opaque_draw_count,
              static_cast<std::uint32_t>(sizeof(VkDrawIndexedIndirectCommand)));
        }
      });
    });

    graph.AddPass("light cull", [&](vkw::PassBuilder &pass) {
      pass.Read(depth_handle, vkw::ImageAccess{
                                  .stage = vkw::stage::kComputeShader,
                                  .access = vkw::access::kShaderSampledRead,
                                  .layout = VK_IMAGE_LAYOUT_GENERAL,
                              });
      pass.Write(tile_info_handle, vkw::BufferAccess{
                                       .stage = vkw::stage::kComputeShader,
                                       .access = vkw::access::kShaderStorageWrite,
                                   });
      pass.Write(tile_light_handle, vkw::BufferAccess{
                                        .stage = vkw::stage::kComputeShader,
                                        .access = vkw::access::kShaderStorageWrite,
                                    });
      pass.Record([&](vkw::PassContext &ctx) {
        const VkCommandBuffer pass_cmd = ctx.Cmd();
        const std::uint32_t tiles_x = (extent.width + kTileSize - 1) / kTileSize;
        const std::uint32_t tiles_y = (extent.height + kTileSize - 1) / kTileSize;
        vkw::CmdBindPipeline(dev, pass_cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                             light_cull_pipeline.Handle());
        vkw::CmdBindDescriptorSet(dev, pass_cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                  pipeline_layout.Handle(), 0, frame_sets[slot]);
        vkw::CmdBindDescriptorSet(dev, pass_cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                  pipeline_layout.Handle(), 1, pass_set);
        vkw::CmdDispatch(dev, pass_cmd, tiles_x, tiles_y);
      });
    });

    graph.AddPass("sky", [&](vkw::PassBuilder &pass) {
      pass.ColorTarget(msaa_color_handle, vkw::ColorTargetDesc{
                                              .load_op = VK_ATTACHMENT_LOAD_OP_CLEAR,
                                              .store_op = VK_ATTACHMENT_STORE_OP_STORE,
                                              .clear_value = vkw::ClearColor(0.11F, 0.13F, 0.17F),
                                              .layout = VK_IMAGE_LAYOUT_GENERAL,
                                          });
      pass.Read(shadow_handle, vkw::ImageAccess{
                                   .stage = vkw::stage::kFragmentShader,
                                   .access = vkw::access::kShaderSampledRead,
                                   .layout = VK_IMAGE_LAYOUT_GENERAL,
                               });
      pass.Record([&](vkw::PassContext &ctx) {
        const VkCommandBuffer pass_cmd = ctx.Cmd();
        vkw::CmdBindPipeline(dev, pass_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, sky_pipeline.Handle());
        bind_all_sets(pass_cmd, pipeline_layout.Handle(), frame_sets[slot]);
        vkw::CmdDraw(dev, pass_cmd, 3);
      });
    });

    const auto add_forward_resources = [&](vkw::PassBuilder &pass) {
      pass.Read(shadow_handle, vkw::ImageAccess{
                                   .stage = vkw::stage::kFragmentShader,
                                   .access = vkw::access::kShaderSampledRead,
                                   .layout = VK_IMAGE_LAYOUT_GENERAL,
                               });
      pass.Read(tile_info_handle, vkw::BufferAccess{
                                      .stage = vkw::stage::kFragmentShader,
                                      .access = vkw::access::kShaderStorageRead,
                                  });
      pass.Read(tile_light_handle, vkw::BufferAccess{
                                       .stage = vkw::stage::kFragmentShader,
                                       .access = vkw::access::kShaderStorageRead,
                                   });
      pass.Read(draw_data_handle, vkw::BufferAccess{
                                      .stage = vkw::stage::kVertexShader,
                                      .access = vkw::access::kShaderStorageRead,
                                  });
    };

    graph.AddPass("forward opaque", [&](vkw::PassBuilder &pass) {
      add_forward_resources(pass);
      pass.Read(opaque_indirect_handle, vkw::buffer_access::IndirectRead());
      pass.Read(opaque_count_handle, vkw::buffer_access::IndirectRead());
      pass.ColorTarget(msaa_color_handle, vkw::ColorTargetDesc{
                                              .load_op = VK_ATTACHMENT_LOAD_OP_LOAD,
                                              .store_op = VK_ATTACHMENT_STORE_OP_STORE,
                                              .layout = VK_IMAGE_LAYOUT_GENERAL,
                                          });
      pass.DepthStencilTarget(msaa_depth_handle,
                              vkw::DepthStencilTargetDesc{
                                  .load_op = VK_ATTACHMENT_LOAD_OP_LOAD,
                                  .store_op = VK_ATTACHMENT_STORE_OP_STORE,
                                  .layout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                              });
      pass.Record([&](vkw::PassContext &ctx) {
        const VkCommandBuffer pass_cmd = ctx.Cmd();
        vkw::CmdBindPipeline(dev, pass_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                             forward_pipeline.Handle());
        bind_all_sets(pass_cmd, pipeline_layout.Handle(), frame_sets[slot]);
        const DrawPush push{.draw_data_address = draw_data_buffer.Address()};
        vkw::CmdPushConstants(dev, pass_cmd, pipeline_layout.Handle(),
                              VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_COMPUTE_BIT, push);
        vkw::CmdBindVertexBuffer(dev, pass_cmd, 0, gpu_scene.VertexBuffer());
        vkw::CmdBindIndexBuffer(dev, pass_cmd, gpu_scene.IndexBuffer(), 0,
                                scene.Indices().size() * sizeof(std::uint32_t),
                                VK_INDEX_TYPE_UINT32);
        if (opaque_draw_count > 0) {
          vkw::CmdDrawIndexedIndirectCount(
              dev, pass_cmd, ctx.Buffer(opaque_indirect_handle), 0,
              ctx.Buffer(opaque_count_handle), 0, opaque_draw_count,
              static_cast<std::uint32_t>(sizeof(VkDrawIndexedIndirectCommand)));
        }
      });
    });

    graph.AddPass("forward transparent", [&](vkw::PassBuilder &pass) {
      add_forward_resources(pass);
      pass.ColorTarget(msaa_color_handle, vkw::ColorTargetDesc{
                                              .load_op = VK_ATTACHMENT_LOAD_OP_LOAD,
                                              .store_op = VK_ATTACHMENT_STORE_OP_STORE,
                                              .layout = VK_IMAGE_LAYOUT_GENERAL,
                                              .resolve =
                                                  vkw::ResolveTarget{
                                                      .image = swapchain_handle,
                                                      .mode = VK_RESOLVE_MODE_AVERAGE_BIT,
                                                      .layout = VK_IMAGE_LAYOUT_GENERAL,
                                                  },
                                          });
      pass.DepthStencilTarget(msaa_depth_handle,
                              vkw::DepthStencilTargetDesc{
                                  .load_op = VK_ATTACHMENT_LOAD_OP_LOAD,
                                  .store_op = VK_ATTACHMENT_STORE_OP_STORE,
                                  .layout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                              });
      pass.Record([&](vkw::PassContext &ctx) {
        const VkCommandBuffer pass_cmd = ctx.Cmd();
        vkw::CmdBindPipeline(dev, pass_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                             transparent_pipeline.Handle());
        bind_all_sets(pass_cmd, pipeline_layout.Handle(), frame_sets[slot]);
        const DrawPush push{.draw_data_address = draw_data_buffer.Address()};
        vkw::CmdPushConstants(dev, pass_cmd, pipeline_layout.Handle(),
                              VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_COMPUTE_BIT, push);
        vkw::CmdBindVertexBuffer(dev, pass_cmd, 0, gpu_scene.VertexBuffer());
        vkw::CmdBindIndexBuffer(dev, pass_cmd, gpu_scene.IndexBuffer(), 0,
                                scene.Indices().size() * sizeof(std::uint32_t),
                                VK_INDEX_TYPE_UINT32);
        // Blending is order-dependent: draw far instances first.
        for (DrawItem &item : transparent_draw_items) {
          const glm::vec3 delta = item.sort_position - camera_position;
          item.distance_sq = glm::dot(delta, delta);
        }
        std::sort(transparent_draw_items.begin(), transparent_draw_items.end(),
                  [](const DrawItem &a, const DrawItem &b) {
                    return a.distance_sq > b.distance_sq;
                  });
        for (const DrawItem &item : transparent_draw_items) {
          vkw::CmdDrawIndexed(dev, pass_cmd, item.index_count, 1, item.first_index,
                              item.base_vertex, item.draw_index);
        }
      });
    });

    graph.ReleaseImage(swapchain_handle, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);

    if (!graph.Compile()) {
      std::fprintf(stderr, "render graph compile failed: %.*s\n",
                   static_cast<int>(graph.LastError().size()), graph.LastError().data());
      ok = false;
      break;
    }
    if (!printed_graph) {
      std::printf("%s", graph.DumpDot().c_str());
      printed_graph = true;
    }
    if (!graph.Record(cmd, dev, &allocator)) {
      std::fprintf(stderr, "render graph record failed: %.*s\n",
                   static_cast<int>(graph.LastError().size()), graph.LastError().data());
      ok = false;
      break;
    }

    VKW_ASSERT(dev->vkEndCommandBuffer(cmd) == VK_SUCCESS);

    const VkSemaphoreSubmitInfo wait_info{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
        .semaphore = swapchain.AcquireSemaphore(),
        .stageMask = vkw::stage::kColorAttachmentOutput,
    };
    const VkSemaphoreSubmitInfo render_done_info{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
        .semaphore = swapchain.PresentSemaphore(),
        .stageMask = vkw::stage::kAllCommands,
    };
    const VkCommandBufferSubmitInfo cmd_info{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
        .commandBuffer = cmd,
    };
    if (frame_sync.Submit(slot, signal_value, dev.GraphicsQueue(), std::span(&wait_info, 1),
                          std::span(&cmd_info, 1), std::span(&render_done_info, 1))
        != VK_SUCCESS) {
      ok = false;
      break;
    }

    const auto present_result = swapchain.Present();
    if (present_result == VK_ERROR_OUT_OF_DATE_KHR) {
      continue;
    }
    if (present_result != VK_SUCCESS && present_result != VK_SUBOPTIMAL_KHR) {
      ok = false;
      break;
    }

    ++frames_presented;
    if (max_frames > 0 && frames_presented >= static_cast<std::uint64_t>(max_frames)) {
      break;
    }
  }

  if (ok) {
    std::printf("rendered %llu frames\n", static_cast<unsigned long long>(frames_presented));
  }
  dev->vkDeviceWaitIdle(dev.Handle());
  return ok;
}

}  // namespace

auto main(int argc, char **argv) -> int {
  int max_frames = 0;
  const char *model_arg = nullptr;
  enum class SceneKind { VintageCar, Classroom, CoffeeMaker };
  SceneKind scene_kind = SceneKind::VintageCar;
  bool use_fps_camera = true;
  vkw::example::ScreenshotConfig screenshot;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--frames") == 0 && i + 1 < argc) {
      max_frames = std::atoi(argv[++i]);
    } else if (std::strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
      model_arg = argv[++i];
    } else if (std::strcmp(argv[i], "--scene") == 0 && i + 1 < argc) {
      const char *scene_name = argv[++i];
      if (std::strcmp(scene_name, "classroom") == 0) {
        scene_kind = SceneKind::Classroom;
      } else if (std::strcmp(scene_name, "vintage-car") == 0
                 || std::strcmp(scene_name, "vintage_car") == 0
                 || std::strcmp(scene_name, "vintage") == 0
                 || std::strcmp(scene_name, "car") == 0) {
        scene_kind = SceneKind::VintageCar;
      } else if (std::strcmp(scene_name, "coffee-maker") == 0
                 || std::strcmp(scene_name, "coffee_maker") == 0
                 || std::strcmp(scene_name, "coffee") == 0) {
        scene_kind = SceneKind::CoffeeMaker;
      } else {
        std::fprintf(stderr,
                     "unknown scene '%s' (expected 'vintage-car', 'classroom' or 'coffee-maker')\n",
                     scene_name);
        return 1;
      }
    } else if (std::strcmp(argv[i], "--camera") == 0 && i + 1 < argc) {
      const char *camera_name = argv[++i];
      if (std::strcmp(camera_name, "fps") == 0) {
        use_fps_camera = true;
      } else if (std::strcmp(camera_name, "orbit") == 0
                 || std::strcmp(camera_name, "arcball") == 0) {
        use_fps_camera = false;
      } else {
        std::fprintf(stderr, "unknown camera '%s' (expected 'fps' or 'orbit')\n", camera_name);
        return 1;
      }
    } else if (std::strcmp(argv[i], "--screenshot") == 0 && i + 1 < argc) {
      screenshot.frames = argv[++i];
    } else if (std::strcmp(argv[i], "--screenshot-dir") == 0 && i + 1 < argc) {
      screenshot.directory = argv[++i];
    } else if (std::strcmp(argv[i], "--screenshot-format") == 0 && i + 1 < argc) {
      screenshot.format = argv[++i];
    }
  }

  const char *model_path = model_arg;
  if (model_path == nullptr) {
    switch (scene_kind) {
      case SceneKind::VintageCar:
#ifdef VKW_GLTF_MODEL_VINTAGE_CAR
        model_path = VKW_GLTF_MODEL_VINTAGE_CAR;
#else
        std::fprintf(stderr,
                     "scene 'vintage-car' was not downloaded at configure time; re-run CMake "
                     "with -DVKW_GLTF_SCENES or pass --model <path>\n");
        return 1;
#endif
        break;
      case SceneKind::Classroom:
#ifdef VKW_GLTF_MODEL_CLASSROOM
        model_path = VKW_GLTF_MODEL_CLASSROOM;
#else
        std::fprintf(stderr,
                     "scene 'classroom' was not downloaded at configure time; re-run CMake "
                     "with -DVKW_GLTF_SCENES=\"vintage-car;classroom\" or pass --model <path>\n");
        return 1;
#endif
        break;
      case SceneKind::CoffeeMaker:
#ifdef VKW_GLTF_MODEL_COFFEE_MAKER
        model_path = VKW_GLTF_MODEL_COFFEE_MAKER;
#else
        std::fprintf(stderr,
                     "scene 'coffee-maker' was not downloaded at configure time; re-run CMake "
                     "with -DVKW_GLTF_SCENES=\"vintage-car;coffee-maker\" or pass --model "
                     "<path>\n");
        return 1;
#endif
        break;
    }
  }

  vkw::example::Win32Window window;
  if (!window.Init("vkwrap glTF renderer", 1280, 720)) {
    return 1;
  }

  vkw::example::Scene scene;
  if (!scene.Load(model_path)) {
    return 1;
  }
  const vkw::example::SceneBounds &bounds = scene.Bounds();
  std::printf("scene: %llu vertices, %llu triangles, %zu instances, %zu materials, %zu textures\n",
              static_cast<unsigned long long>(scene.Vertices().size()),
              static_cast<unsigned long long>(scene.TriangleCount()), scene.Instances().size(),
              scene.Materials().size(), scene.Textures().size());
  std::printf("bounds: min=(%.2f, %.2f, %.2f) max=(%.2f, %.2f, %.2f)\n", bounds.min.x, bounds.min.y,
              bounds.min.z, bounds.max.x, bounds.max.y, bounds.max.z);
  vkw::example::ArcballCamera camera = MakeArcballCamera(scene);
  vkw::example::FpsCamera fps_camera = MakeFpsCamera(scene);
  const auto camera_position = use_fps_camera ? fps_camera.Position() : camera.Position();
  const auto camera_forward = use_fps_camera ? fps_camera.Forward() : camera.Forward();
  std::printf("camera (%s): %s pos=(%.2f, %.2f, %.2f) forward=(%.2f, %.2f, %.2f) yfov=%.3f\n",
              use_fps_camera ? "fps" : "orbit", scene.Camera().valid ? "gltf" : "auto",
              camera_position.x, camera_position.y, camera_position.z, camera_forward.x,
              camera_forward.y, camera_forward.z, camera.YFov());
  std::printf("controls: %s\n",
              use_fps_camera ? "hold mouse button drag to look, WASD move, Q/E down/up, Shift "
                               "fast, wheel forward/back"
                             : "left drag orbit, right/middle drag pan, wheel zoom");

  constexpr std::array<const char *, 2> kInstanceExtensions = {
      VK_KHR_SURFACE_EXTENSION_NAME,
      VK_KHR_WIN32_SURFACE_EXTENSION_NAME,
  };
  constexpr std::array<const char *, 1> kDeviceExtensions = {
      VK_KHR_SWAPCHAIN_EXTENSION_NAME,
  };

  vkw::InstanceCreateInfo inst_info{
      .app_name = "vkw_gltf_renderer",
      .instance_extensions = kInstanceExtensions,
  };
  if (!screenshot.Configure(inst_info)) {
    return 1;
  }
  vkw::Instance inst;
  if (inst.Init(inst_info) != VK_SUCCESS) {
    return 1;
  }
  vkw::Device dev;
  if (dev.Init(inst, vkw::DeviceCreateInfo{.device_extensions = kDeviceExtensions}) != VK_SUCCESS) {
    return 1;
  }
  std::printf("device: %s\n", dev.Properties().deviceName);

  const VkSurfaceKHR surface = vkw::example::CreateWin32Surface(inst, window);
  if (surface == VK_NULL_HANDLE) {
    return 1;
  }
  SurfaceHolder surface_holder{.inst = &inst, .surface = surface};

  vkw::Allocator allocator;
  if (allocator.Init(dev) != VK_SUCCESS) {
    return 1;
  }

  vkw::example::GpuScene gpu_scene;
  if (gpu_scene.Init(dev, allocator, scene) != VK_SUCCESS) {
    return 1;
  }

  const bool ok = Run(dev, surface, window, allocator, scene, gpu_scene, camera, fps_camera,
                      use_fps_camera, max_frames);
  return ok ? 0 : 1;
}
