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
#include "vkw/DebugUtils.hpp"
#include "vkw/Descriptors.hpp"
#include "vkw/Device.hpp"
#include "vkw/FrameSync.hpp"
#include "vkw/Instance.hpp"
#include "vkw/Pipeline.hpp"
#include "vkw/Reflection.hpp"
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

struct ForwardPush {
  glm::mat4 model{1.0F};
  std::uint32_t material_index = 0;
  std::uint32_t pad0 = 0;
  std::uint32_t pad1 = 0;
  std::uint32_t pad2 = 0;
};

static_assert(sizeof(ForwardPush) == 80);

struct ShadowPush {
  glm::mat4 model{1.0F};
  glm::mat4 light_view_proj{1.0F};
};

static_assert(sizeof(ShadowPush) == 128);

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

auto Run(vkw::Device &dev, VkSurfaceKHR surface, vkw::example::Win32Window &window,
         vkw::Allocator &allocator, const vkw::example::Scene &scene,
         const vkw::example::GpuScene &gpu_scene, vkw::example::ArcballCamera &camera,
         vkw::example::FpsCamera &fps_camera, bool use_fps_camera, int max_frames) -> bool {
  if (!dev.DescriptorIndexingSupported()) {
    vkw::ReportError("gltf_renderer: device lacks descriptor indexing support for bindless");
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
  vkw::Buffer material_buffer =
      uploader.UploadBuffer(allocator, VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT,
                            std::as_bytes(std::span<const MaterialData>(materials)));
  if (material_buffer.Handle() == VK_NULL_HANDLE) {
    return false;
  }
  vkw::Buffer point_light_buffer =
      uploader.UploadBuffer(allocator, VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT,
                            std::as_bytes(std::span<const PointLightData>(point_lights)));
  if (point_light_buffer.Handle() == VK_NULL_HANDLE) {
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
  if (!forward_reflection.AddStage(VK_SHADER_STAGE_VERTEX_BIT,
                                   std::span<const std::uint32_t>(forward_vert_spv))
      || !forward_reflection.AddStage(VK_SHADER_STAGE_FRAGMENT_BIT,
                                      std::span<const std::uint32_t>(forward_frag_spv))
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
    if (vkw::GraphicsPipelineBuilder(pipeline_layout.Handle(),
                                     std::span<const std::uint32_t>(shadow_vert_spv),
                                     std::span<const std::uint32_t>(shadow_frag_spv))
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
  if (vkw::GraphicsPipelineBuilder(pipeline_layout.Handle(),
                                   std::span<const std::uint32_t>(forward_vert_spv),
                                   std::span<const std::uint32_t>(shadow_frag_spv))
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
  if (vkw::GraphicsPipelineBuilder(pipeline_layout.Handle(),
                                   std::span<const std::uint32_t>(forward_vert_spv),
                                   std::span<const std::uint32_t>(forward_frag_spv))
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
  if (vkw::GraphicsPipelineBuilder(pipeline_layout.Handle(),
                                   std::span<const std::uint32_t>(forward_vert_spv),
                                   std::span<const std::uint32_t>(forward_frag_spv))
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
  if (vkw::GraphicsPipelineBuilder(pipeline_layout.Handle(),
                                   std::span<const std::uint32_t>(sky_vert_spv),
                                   std::span<const std::uint32_t>(sky_frag_spv))
          .ColorFormats(std::array<VkFormat, 1>{swapchain.Format()})
          .CullMode(VK_CULL_MODE_NONE)
          .Samples(VK_SAMPLE_COUNT_4_BIT)
          .Build(dev, sky_pipeline)
      != VK_SUCCESS) {
    return false;
  }

  vkw::ComputePipeline cull_pipeline;
  if (cull_pipeline.Init(dev, pipeline_layout.Handle(),
                         std::span<const std::uint32_t>(light_cull_comp_spv))
      != VK_SUCCESS) {
    return false;
  }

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
  bool forward_initialized = false;
  bool shadow_initialized = false;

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
    forward_initialized = false;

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
      if (camera_buffers.back().Handle() == VK_NULL_HANDLE
          || frame_buffers.back().Handle() == VK_NULL_HANDLE
          || lighting_buffers.back().Handle() == VK_NULL_HANDLE
          || tile_info_buffers.back().Handle() == VK_NULL_HANDLE
          || tile_light_buffers.back().Handle() == VK_NULL_HANDLE) {
        return false;
      }
      VKW_ASSERT(lighting_buffers.back().Write(&lighting_data, sizeof(LightingData)));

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

  // Materials rendered in the transparent pass: BLEND alpha mode, any
  // transmission (KHR_materials_transmission is a see-through pass in the
  // glTF spec, whatever the alpha mode), or a translucent base factor.
  const auto is_transparent_primitive = [&](const vkw::example::ScenePrimitive &primitive) -> bool {
    const vkw::example::SceneMaterial &material = scene.Materials()[primitive.material];
    return material.alpha_mode == vkw::example::SceneAlphaMode::Blend
           || material.transmission > 0.0F || material.base_color.a < 1.0F;
  };

  const auto draw_scene = [&](VkCommandBuffer cmd, bool shadow_pass, bool transparent_pass,
                              const glm::vec3 &sort_camera_pos) {
    struct DrawItem {
      const vkw::example::SceneInstance *inst;
      const vkw::example::ScenePrimitive *primitive;
      float distance_sq;
    };
    std::vector<DrawItem> draws;
    draws.reserve(scene.Instances().size());
    for (const vkw::example::SceneInstance &inst : scene.Instances()) {
      for (std::uint32_t primitive_index = 0; primitive_index < inst.primitive_count;
           ++primitive_index) {
        const vkw::example::ScenePrimitive &primitive =
            scene.Primitives()[inst.first_primitive + primitive_index];
        if (is_transparent_primitive(primitive) != transparent_pass) {
          continue;
        }
        const glm::vec3 delta = glm::vec3(inst.world_matrix[3]) - sort_camera_pos;
        draws.push_back(DrawItem{
            .inst = &inst,
            .primitive = &primitive,
            .distance_sq = glm::dot(delta, delta),
        });
      }
    }
    if (transparent_pass) {
      // Blending is order-dependent: draw far instances first.
      std::sort(draws.begin(), draws.end(),
                [](const DrawItem &a, const DrawItem &b) { return a.distance_sq > b.distance_sq; });
    }
    for (const DrawItem &draw : draws) {
      const vkw::example::SceneInstance &inst = *draw.inst;
      const vkw::example::ScenePrimitive &primitive = *draw.primitive;
      if (shadow_pass) {
        const ShadowPush push{
            .model = inst.world_matrix,
            .light_view_proj = light_view_proj,
        };
        vkw::CmdPushConstants(dev, cmd, pipeline_layout.Handle(),
                              VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_COMPUTE_BIT, push);
      } else {
        const ForwardPush push{
            .model = inst.world_matrix,
            .material_index = primitive.material,
        };
        vkw::CmdPushConstants(dev, cmd, pipeline_layout.Handle(),
                              VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_COMPUTE_BIT, push);
      }
      vkw::CmdDrawIndexed(dev, cmd, primitive.index_count, 1, primitive.first_index,
                          primitive.base_vertex, 0);
    }
  };

  bool ok = true;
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
      vkw::ReportError("acquire next image failed ({})", vkw::VkResultName(acquire_result));
      ok = false;
      break;
    }

    const CameraData camera_data{
        .view_proj = view_proj,
        .inv_view_proj = glm::inverse(view_proj),
        .camera_pos = glm::vec4(camera_position, 1.0F),
    };
    VKW_ASSERT(camera_buffers[slot].Write(&camera_data, sizeof(CameraData)));
    const FrameData frame_data{
        .frame_index = static_cast<std::uint32_t>(frames_presented),
        .time = static_cast<float>(frames_presented) / 60.0F,
        .viewport_size =
            glm::vec2(static_cast<float>(extent.width), static_cast<float>(extent.height)),
        .light_count = static_cast<std::uint32_t>(point_lights.size()),
    };
    VKW_ASSERT(frame_buffers[slot].Write(&frame_data, sizeof(FrameData)));

    const VkCommandBuffer cmd = command_buffers[slot];
    VKW_ASSERT(dev->vkResetCommandBuffer(cmd, 0) == VK_SUCCESS);
    const VkCommandBufferBeginInfo begin_info{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    VKW_ASSERT(dev->vkBeginCommandBuffer(cmd, &begin_info) == VK_SUCCESS);

    // --- Shadow pass (depth only) into the shadow map.
    vkw::CmdImageBarrier(dev, cmd, shadow_image.Handle(), VK_IMAGE_ASPECT_DEPTH_BIT,
                         shadow_initialized ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED,
                         VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, stage::kTopOfPipe, access::kNone,
                         stage::kEarlyFragmentTests | stage::kLateFragmentTests,
                         access::kDepthStencilAttachmentRead | access::kDepthStencilAttachmentWrite,
                         0, 1, 0, 1);
    {
      const VkRenderingAttachmentInfo depth_attachment = vkw::MakeDepthAttachment(
          shadow_view.Handle(), 1.0F, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE);
      const VkExtent2D shadow_extent{.width = kShadowMapSize, .height = kShadowMapSize};
      vkw::CmdBeginRendering(dev, cmd, shadow_extent, {}, &depth_attachment);
      vkw::CmdBindPipeline(dev, cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadow_pipeline.Handle());
      vkw::CmdSetViewportScissor(dev, cmd, shadow_extent);
      bind_all_sets(cmd, pipeline_layout.Handle(), frame_sets[slot]);
      vkw::CmdBindVertexBuffer(dev, cmd, 0, gpu_scene.VertexBuffer());
      vkw::CmdBindIndexBuffer(dev, cmd, gpu_scene.IndexBuffer(), 0,
                              scene.Indices().size() * sizeof(std::uint32_t), VK_INDEX_TYPE_UINT32);
      draw_scene(cmd, true, false, camera_position);
      vkw::CmdEndRendering(dev, cmd);
    }
    vkw::CmdImageBarrier(dev, cmd, shadow_image.Handle(), VK_IMAGE_ASPECT_DEPTH_BIT,
                         VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                         stage::kLateFragmentTests, access::kDepthStencilAttachmentWrite,
                         stage::kFragmentShader, access::kShaderSampledRead, 0, 1, 0, 1);
    shadow_initialized = true;

    // --- Forward+: depth prepass, tile light culling, forward shading.
    if (!forward_initialized) {
      vkw::CmdInitImageGeneral(dev, cmd, msaa_color_image.Handle());
      vkw::CmdInitImageGeneral(dev, cmd, depth_image.Handle(), VK_IMAGE_ASPECT_DEPTH_BIT);
      vkw::CmdImageBarrier(
          dev, cmd, msaa_depth_image.Handle(), VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
          VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, stage::kTopOfPipe, access::kNone,
          stage::kEarlyFragmentTests | stage::kLateFragmentTests,
          access::kDepthStencilAttachmentRead | access::kDepthStencilAttachmentWrite, 0, 1, 0, 1);
    } else {
      vkw::CmdImageBarrier(
          dev, cmd, msaa_color_image.Handle(), VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL,
          VK_IMAGE_LAYOUT_GENERAL, stage::kFragmentShader | stage::kColorAttachmentOutput,
          access::kShaderSampledRead | access::kColorAttachmentWrite, stage::kColorAttachmentOutput,
          access::kColorAttachmentWrite, 0, 1, 0, 1);
      vkw::CmdImageBarrier(
          dev, cmd, msaa_depth_image.Handle(), VK_IMAGE_ASPECT_DEPTH_BIT,
          VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
          stage::kEarlyFragmentTests | stage::kLateFragmentTests,
          access::kDepthStencilAttachmentRead | access::kDepthStencilAttachmentWrite,
          stage::kEarlyFragmentTests | stage::kLateFragmentTests,
          access::kDepthStencilAttachmentRead | access::kDepthStencilAttachmentWrite, 0, 1, 0, 1);
      vkw::CmdImageBarrier(
          dev, cmd, depth_image.Handle(), VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_GENERAL,
          VK_IMAGE_LAYOUT_GENERAL, stage::kComputeShader, access::kShaderRead,
          stage::kColorAttachmentOutput | stage::kLateFragmentTests,
          access::kColorAttachmentWrite | access::kDepthStencilAttachmentWrite, 0, 1, 0, 1);
    }

    // Depth prepass into the MSAA depth attachment, resolved (average) to
    // the single-sampled depth image sampled by the culling pass.
    {
      VkRenderingAttachmentInfo depth_attachment =
          vkw::MakeDepthAttachment(msaa_depth_view.Handle(), 1.0F, VK_ATTACHMENT_LOAD_OP_CLEAR,
                                   VK_ATTACHMENT_STORE_OP_STORE);
      depth_attachment.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
      depth_attachment.resolveImageView = depth_view.Handle();
      depth_attachment.resolveImageLayout = VK_IMAGE_LAYOUT_GENERAL;
      vkw::CmdBeginRendering(dev, cmd, extent, {}, &depth_attachment);
      vkw::CmdBindPipeline(dev, cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, depth_pipeline.Handle());
      vkw::CmdSetViewportScissor(dev, cmd, extent);
      bind_all_sets(cmd, pipeline_layout.Handle(), frame_sets[slot]);
      vkw::CmdBindVertexBuffer(dev, cmd, 0, gpu_scene.VertexBuffer());
      vkw::CmdBindIndexBuffer(dev, cmd, gpu_scene.IndexBuffer(), 0,
                              scene.Indices().size() * sizeof(std::uint32_t), VK_INDEX_TYPE_UINT32);
      draw_scene(cmd, false, false, camera_position);
      vkw::CmdEndRendering(dev, cmd);
    }

    // The resolved depth is readable by the culling compute pass.
    vkw::CmdImageBarrier(dev, cmd, depth_image.Handle(), VK_IMAGE_ASPECT_DEPTH_BIT,
                         VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                         stage::kColorAttachmentOutput | stage::kLateFragmentTests,
                         access::kColorAttachmentWrite | access::kDepthStencilAttachmentWrite,
                         stage::kComputeShader, access::kShaderRead, 0, 1, 0, 1);

    // Forward+ tile culling: one workgroup per kTileSize x kTileSize tile.
    {
      const std::uint32_t tiles_x = (extent.width + kTileSize - 1) / kTileSize;
      const std::uint32_t tiles_y = (extent.height + kTileSize - 1) / kTileSize;
      vkw::CmdBindPipeline(dev, cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cull_pipeline.Handle());
      vkw::CmdBindDescriptorSet(dev, cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout.Handle(),
                                0, frame_sets[slot]);
      vkw::CmdBindDescriptorSet(dev, cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout.Handle(),
                                1, pass_set);
      vkw::CmdDispatch(dev, cmd, tiles_x, tiles_y);
    }
    vkw::CmdBufferBarrier(dev, cmd, tile_info_buffers[slot].Handle(), stage::kComputeShader,
                          access::kShaderWrite, stage::kFragmentShader, access::kShaderRead);
    vkw::CmdBufferBarrier(dev, cmd, tile_light_buffers[slot].Handle(), stage::kComputeShader,
                          access::kShaderWrite, stage::kFragmentShader, access::kShaderRead);

    // Forward shading of opaque geometry directly into the MSAA color
    // attachment, testing against the prepass depth loaded from the same
    // MSAA depth image. No resolve here: the transparent pass below blends
    // into the same multisampled buffer and resolves to the swapchain.
    vkw::CmdImageBarrier(dev, cmd, msaa_depth_image.Handle(), VK_IMAGE_ASPECT_DEPTH_BIT,
                         VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                         VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, stage::kLateFragmentTests,
                         access::kDepthStencilAttachmentWrite,
                         stage::kEarlyFragmentTests | stage::kLateFragmentTests,
                         access::kDepthStencilAttachmentRead, 0, 1, 0, 1);
    vkw::CmdTransitionSwapchainToGeneral(dev, cmd, swapchain.Image());
    // Default sky into the MSAA color buffer; the opaque pass below loads
    // it (only pixels not covered by geometry keep the sky).
    {
      const VkRenderingAttachmentInfo color_attachment =
          vkw::MakeColorAttachment(msaa_color_view.Handle(), vkw::ClearColor(0.11F, 0.13F, 0.17F));
      const std::array<VkRenderingAttachmentInfo, 1> color_attachments = {color_attachment};
      vkw::CmdBeginRendering(dev, cmd, extent, color_attachments);
      vkw::CmdBindPipeline(dev, cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, sky_pipeline.Handle());
      vkw::CmdSetViewportScissor(dev, cmd, extent);
      bind_all_sets(cmd, pipeline_layout.Handle(), frame_sets[slot]);
      vkw::CmdDraw(dev, cmd, 3);
      vkw::CmdEndRendering(dev, cmd);
    }
    vkw::CmdImageBarrier(dev, cmd, msaa_color_image.Handle(), VK_IMAGE_ASPECT_COLOR_BIT,
                         VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                         stage::kColorAttachmentOutput, access::kColorAttachmentWrite,
                         stage::kColorAttachmentOutput, access::kColorAttachmentWrite, 0, 1, 0, 1);
    {
      const VkRenderingAttachmentInfo color_attachment =
          vkw::MakeColorAttachment(msaa_color_view.Handle(), vkw::ClearColor(0.11F, 0.13F, 0.17F),
                                   VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE);
      const VkRenderingAttachmentInfo depth_attachment = vkw::MakeDepthAttachment(
          msaa_depth_view.Handle(), 1.0F, VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE);
      const std::array<VkRenderingAttachmentInfo, 1> color_attachments = {color_attachment};
      vkw::CmdBeginRendering(dev, cmd, extent, color_attachments, &depth_attachment);
      vkw::CmdBindPipeline(dev, cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, forward_pipeline.Handle());
      vkw::CmdSetViewportScissor(dev, cmd, extent);
      bind_all_sets(cmd, pipeline_layout.Handle(), frame_sets[slot]);
      vkw::CmdBindVertexBuffer(dev, cmd, 0, gpu_scene.VertexBuffer());
      vkw::CmdBindIndexBuffer(dev, cmd, gpu_scene.IndexBuffer(), 0,
                              scene.Indices().size() * sizeof(std::uint32_t), VK_INDEX_TYPE_UINT32);
      draw_scene(cmd, false, false, camera_position);
      vkw::CmdEndRendering(dev, cmd);
    }

    // Transparent pass: BLEND / transmission materials blended back-to-front
    // over the opaque result in the same MSAA buffers (depth is loaded from
    // the prepass and never written, so transparents sort against opaque
    // geometry by test and against each other by draw order).
    vkw::CmdImageBarrier(dev, cmd, msaa_color_image.Handle(), VK_IMAGE_ASPECT_COLOR_BIT,
                         VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                         stage::kColorAttachmentOutput, access::kColorAttachmentWrite,
                         stage::kColorAttachmentOutput, access::kColorAttachmentWrite, 0, 1, 0, 1);
    vkw::CmdImageBarrier(dev, cmd, msaa_depth_image.Handle(), VK_IMAGE_ASPECT_DEPTH_BIT,
                         VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                         VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, stage::kLateFragmentTests,
                         access::kDepthStencilAttachmentWrite,
                         stage::kEarlyFragmentTests | stage::kLateFragmentTests,
                         access::kDepthStencilAttachmentRead, 0, 1, 0, 1);
    {
      VkRenderingAttachmentInfo color_attachment = vkw::MakeColorAttachment(
          msaa_color_view.Handle(), vkw::ClearColor(0.0F, 0.0F, 0.0F, 0.0F),
          VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE);
      color_attachment.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
      color_attachment.resolveImageView = swapchain.ImageView();
      color_attachment.resolveImageLayout = VK_IMAGE_LAYOUT_GENERAL;
      const VkRenderingAttachmentInfo depth_attachment = vkw::MakeDepthAttachment(
          msaa_depth_view.Handle(), 1.0F, VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE);
      const std::array<VkRenderingAttachmentInfo, 1> color_attachments = {color_attachment};
      vkw::CmdBeginRendering(dev, cmd, extent, color_attachments, &depth_attachment);
      vkw::CmdBindPipeline(dev, cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                           transparent_pipeline.Handle());
      vkw::CmdSetViewportScissor(dev, cmd, extent);
      bind_all_sets(cmd, pipeline_layout.Handle(), frame_sets[slot]);
      vkw::CmdBindVertexBuffer(dev, cmd, 0, gpu_scene.VertexBuffer());
      vkw::CmdBindIndexBuffer(dev, cmd, gpu_scene.IndexBuffer(), 0,
                              scene.Indices().size() * sizeof(std::uint32_t), VK_INDEX_TYPE_UINT32);
      draw_scene(cmd, false, true, camera_position);
      vkw::CmdEndRendering(dev, cmd);
    }
    vkw::CmdTransitionSwapchainToPresent(dev, cmd, swapchain.Image());
    forward_initialized = true;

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
    const VkSubmitInfo2 submit_info{
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
        .waitSemaphoreInfoCount = 1,
        .pWaitSemaphoreInfos = &wait_info,
        .commandBufferInfoCount = 1,
        .pCommandBufferInfos = &cmd_info,
        .signalSemaphoreInfoCount = 1,
        .pSignalSemaphoreInfos = &render_done_info,
    };
    if (frame_sync.Submit(slot, signal_value, dev.GraphicsQueue(), submit_info) != VK_SUCCESS) {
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
