#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <span>
#include <string>
#include <vector>

#include "common/Scene.hpp"
#include "common/Screenshot.hpp"
#include "common/Win32Surface.hpp"
#include "common/Win32Window.hpp"
#include "pbr_frag_spv.h"
#include "pbr_vert_spv.h"
#include "vkw/Allocator.hpp"
#include "vkw/Commands.hpp"
#include "vkw/Common.hpp"
#include "vkw/Context.hpp"
#include "vkw/DebugUtils.hpp"
#include "vkw/Descriptors.hpp"
#include "vkw/FrameSync.hpp"
#include "vkw/Pipeline.hpp"
#include "vkw/Swapchain.hpp"

#include <volk.h>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#ifndef VKW_VINTAGE_CAR_MODEL
#define VKW_VINTAGE_CAR_MODEL "examples/vintage_car/models/vintage_car_extended.gltf"
#endif

namespace {

constexpr VkFormat kDepthFormat = VK_FORMAT_D32_SFLOAT;

struct MaterialPush {
  glm::mat4 model{1.0F};
  glm::vec4 base_color{1.0F};
  glm::vec4 params0{0.0F};  // metallic, roughness, clearcoat, clearcoat_roughness
  glm::vec4 params1{0.0F};  // transmission, ior, specular, unused
};

static_assert(sizeof(MaterialPush) == 112);

struct FrameUniforms {
  glm::mat4 view_proj{1.0F};
  glm::vec4 camera_pos{0.0F};
};

static_assert(sizeof(FrameUniforms) == 80);

struct CameraView {
  glm::vec3 position{0.0F, 0.0F, 0.0F};
  glm::vec3 forward{0.0F, 0.0F, -1.0F};
  glm::vec3 up{0.0F, 1.0F, 0.0F};
  float yfov = 0.8F;
  float znear = 0.01F;
  float zfar = 1000.0F;
};

struct SurfaceHolder {
  VkInstance instance = VK_NULL_HANDLE;
  VkSurfaceKHR surface = VK_NULL_HANDLE;

  ~SurfaceHolder() {
    if (instance != VK_NULL_HANDLE && surface != VK_NULL_HANDLE) {
      vkDestroySurfaceKHR(instance, surface, nullptr);
    }
  }
};

auto MakeCameraView(const vkw::example::Scene &scene) -> CameraView {
  CameraView camera;
  if (scene.Camera().valid) {
    const glm::mat4 &world = scene.Camera().world_matrix;
    camera.position = glm::vec3(world[3]);
    const glm::vec3 forward = -glm::vec3(world[2]);
    const glm::vec3 up = glm::vec3(world[1]);
    const auto normalize_or = [](const glm::vec3 &value, const glm::vec3 &fallback) {
      const float length = glm::length(value);
      return length > 0.0F ? value / length : fallback;
    };
    camera.forward = normalize_or(forward, glm::vec3(0.0F, 0.0F, -1.0F));
    camera.up = normalize_or(up, glm::vec3(0.0F, 1.0F, 0.0F));
    camera.yfov = scene.Camera().yfov;
    camera.znear = scene.Camera().znear;
    camera.zfar = scene.Camera().zfar;
    return camera;
  }

  const glm::vec3 center = scene.Bounds().Center();
  const float radius = std::max(scene.Bounds().Radius(), 0.001F);
  const glm::vec3 direction = glm::normalize(glm::vec3(0.55F, 0.35F, 0.75F));
  camera.position = center + direction * radius * 2.4F;
  camera.forward = -direction;
  camera.up = glm::vec3(0.0F, 1.0F, 0.0F);
  camera.yfov = 0.8F;
  camera.znear = std::max(radius * 0.01F, 0.001F);
  camera.zfar = radius * 30.0F;
  return camera;
}

auto IsTransparent(const vkw::example::SceneMaterial &material) -> bool {
  return material.transmission > 0.001F || material.base_color[3] < 0.999F
         || material.alpha_mode == vkw::example::SceneAlphaMode::Blend;
}

auto Run(vkw::Context &context, VkSurfaceKHR surface, vkw::example::Win32Window &window,
         vkw::Allocator &allocator, const vkw::example::Scene &scene,
         const vkw::example::GpuScene &gpu_scene, const CameraView &camera, int max_frames)
    -> bool {
  const vkw::example::WindowSize initial_size = window.ClientSize();
  const VkExtent2D initial_extent{
      .width = initial_size.width,
      .height = initial_size.height,
  };

  vkw::Swapchain swapchain;
  if (swapchain.Init(context.PhysicalDevice(), context.Device(), context.GraphicsQueue(), surface,
                     initial_extent, true)
      != VK_SUCCESS) {
    return false;
  }

  const std::array<VkDescriptorSetLayoutBinding, 3> descriptor_bindings = {{
      {.binding = 0,
       .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
       .descriptorCount = 1,
       .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT},
      {.binding = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
       .descriptorCount = 1,
       .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT},
      {.binding = 2,
       .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
       .descriptorCount = 1,
       .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT},
  }};
  vkw::DescriptorSetLayout set_layout;
  if (set_layout.Init(context.Device(), descriptor_bindings,
                      VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT)
      != VK_SUCCESS) {
    return false;
  }
  const std::array<VkDescriptorSetLayout, 1> set_layouts = {set_layout.Handle()};
  vkw::PipelineLayout pipeline_layout;
  if (pipeline_layout.Init(context.Device(), set_layouts,
                           VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                           sizeof(MaterialPush))
      != VK_SUCCESS) {
    return false;
  }

  const VkVertexInputBindingDescription vertex_binding{
      .binding = 0,
      .stride = sizeof(vkw::example::SceneVertex),
      .inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
  };
  const std::array<VkVertexInputAttributeDescription, 3> vertex_attributes = {{
      {.location = 0,
       .binding = 0,
       .format = VK_FORMAT_R32G32B32_SFLOAT,
       .offset = static_cast<std::uint32_t>(offsetof(vkw::example::SceneVertex, position))},
      {.location = 1,
       .binding = 0,
       .format = VK_FORMAT_R32G32B32_SFLOAT,
       .offset = static_cast<std::uint32_t>(offsetof(vkw::example::SceneVertex, normal))},
      {.location = 2,
       .binding = 0,
       .format = VK_FORMAT_R32G32_SFLOAT,
       .offset = static_cast<std::uint32_t>(offsetof(vkw::example::SceneVertex, uv))},
  }};

  const std::array<VkFormat, 1> color_formats = {swapchain.Format()};
  vkw::GraphicsPipeline pipeline;
  if (vkw::GraphicsPipelineBuilder(pipeline_layout.Handle(),
                                   std::span<const std::uint32_t>(pbr_vert_spv),
                                   std::span<const std::uint32_t>(pbr_frag_spv))
          .ColorFormats(color_formats)
          .DepthFormat(kDepthFormat)
          .DepthTest(true)
          .DepthWrite(true)
          .DepthCompareOp(VK_COMPARE_OP_LESS)
          .CullMode(VK_CULL_MODE_NONE)
          .AlphaBlend(true)
          .VertexInput(std::span<const VkVertexInputBindingDescription>(&vertex_binding, 1),
                       std::span<const VkVertexInputAttributeDescription>(vertex_attributes))
          .DynamicState(VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE)
          .Build(context, pipeline)
      != VK_SUCCESS) {
    return false;
  }
  vkw::SetObjectName(context.Device(), pipeline.Handle(), "vintage_car.pipeline");

  vkw::FrameSync frame_sync;
  if (frame_sync.Init(context.Device(), swapchain.FramesInFlight()) != VK_SUCCESS) {
    return false;
  }

  const VkDevice device = context.Device();
  const std::uint32_t queue_family = context.GraphicsQueue().family_index;
  std::vector<vkw::CommandPool> pools;
  std::vector<VkCommandBuffer> command_buffers;
  std::vector<vkw::Image> depth_images;
  std::vector<vkw::ImageView> depth_views;
  std::vector<vkw::Buffer> frame_uniform_buffers;

  const auto create_frame_resources = [&](std::uint32_t count, VkExtent2D extent) -> bool {
    pools.clear();
    command_buffers.clear();
    depth_images.clear();
    depth_views.clear();
    frame_uniform_buffers.clear();
    for (std::uint32_t i = 0; i < count; ++i) {
      pools.emplace_back();
      if (pools.back().Init(device, queue_family) != VK_SUCCESS) {
        return false;
      }
      const VkCommandBuffer cmd = pools.back().Allocate();
      if (cmd == VK_NULL_HANDLE) {
        return false;
      }
      command_buffers.push_back(cmd);

      const VkImageCreateInfo depth_info{
          .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
          .imageType = VK_IMAGE_TYPE_2D,
          .format = kDepthFormat,
          .extent = {.width = extent.width, .height = extent.height, .depth = 1},
          .mipLevels = 1,
          .arrayLayers = 1,
          .samples = VK_SAMPLE_COUNT_1_BIT,
          .tiling = VK_IMAGE_TILING_OPTIMAL,
          .usage = static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT),
          .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
          .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      };
      depth_images.push_back(allocator.CreateImage(depth_info));
      if (depth_images.back().Handle() == VK_NULL_HANDLE) {
        return false;
      }
      const VkImageViewCreateInfo depth_view_info{
          .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
          .image = depth_images.back().Handle(),
          .viewType = VK_IMAGE_VIEW_TYPE_2D,
          .format = kDepthFormat,
          .subresourceRange = {.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
                               .baseMipLevel = 0,
                               .levelCount = 1,
                               .baseArrayLayer = 0,
                               .layerCount = 1},
      };
      depth_views.push_back(allocator.CreateImageView(depth_view_info));
      if (depth_views.back().Handle() == VK_NULL_HANDLE) {
        return false;
      }
      frame_uniform_buffers.push_back(allocator.CreateBuffer(vkw::BufferDesc{
          .size = sizeof(FrameUniforms),
          .usage = VK_BUFFER_USAGE_2_UNIFORM_BUFFER_BIT,
          .memory_usage = VMA_MEMORY_USAGE_AUTO,
          .flags = static_cast<VmaAllocationCreateFlags>(
                       VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT)
                   | static_cast<VmaAllocationCreateFlags>(VMA_ALLOCATION_CREATE_MAPPED_BIT),
      }));
      if (frame_uniform_buffers.back().Handle() == VK_NULL_HANDLE) {
        return false;
      }
    }
    return true;
  };

  bool ok = create_frame_resources(swapchain.FramesInFlight(), swapchain.Extent());
  std::uint64_t frames_presented = 0;

  while (ok && window.ProcessMessages()) {
    const vkw::example::WindowSize client_size = window.ClientSize();
    const std::uint32_t width = client_size.width;
    const std::uint32_t height = client_size.height;
    if (width == 0 || height == 0) {
      Sleep(10);
      continue;
    }

    if (swapchain.NeedRebuild() || width != swapchain.Extent().width
        || height != swapchain.Extent().height) {
      vkDeviceWaitIdle(device);
      if (swapchain.Recreate({.width = width, .height = height}, true) != VK_SUCCESS) {
        ok = false;
        break;
      }
      frame_sync.Shutdown();
      if (frame_sync.Init(device, swapchain.FramesInFlight()) != VK_SUCCESS) {
        ok = false;
        break;
      }
      if (!create_frame_resources(swapchain.FramesInFlight(), swapchain.Extent())) {
        ok = false;
        break;
      }
    }

    const std::uint32_t slot = swapchain.FrameResourceIndex();
    const std::uint64_t signal_value = frame_sync.BeginFrame(slot);
    if (signal_value == 0) {
      ok = false;
      break;
    }

    const VkResult acquire_result = swapchain.AcquireNextImage();
    if (acquire_result == VK_ERROR_OUT_OF_DATE_KHR) {
      continue;
    }
    if (acquire_result != VK_SUCCESS && acquire_result != VK_SUBOPTIMAL_KHR) {
      vkw::ReportError("acquire next image failed ({})", vkw::VkResultName(acquire_result));
      ok = false;
      break;
    }

    const VkExtent2D extent = swapchain.Extent();
    const float aspect = static_cast<float>(extent.width) / static_cast<float>(extent.height);
    FrameUniforms uniforms;
    // GLM uses OpenGL NDC Y-up; flip Y for Vulkan's Y-down framebuffer
    // coordinates. GLM_FORCE_DEPTH_ZERO_TO_ONE gives the Vulkan [0, 1] depth
    // range for perspectiveRH_ZO.
    glm::mat4 projection = glm::perspectiveRH_ZO(camera.yfov, aspect, camera.znear, camera.zfar);
    projection[1][1] *= -1.0F;
    uniforms.view_proj =
        projection * glm::lookAtRH(camera.position, camera.position + camera.forward, camera.up);
    uniforms.camera_pos = glm::vec4(camera.position, 1.0F);
    if (!frame_uniform_buffers[slot].Write(&uniforms, sizeof(FrameUniforms))) {
      vkw::ReportError("failed to update frame uniform buffer");
      ok = false;
      break;
    }

    const VkCommandBuffer cmd = command_buffers[slot];
    if (const VkResult result = vkResetCommandBuffer(cmd, 0); result != VK_SUCCESS) {
      vkw::ReportError("vkResetCommandBuffer failed ({})", vkw::VkResultName(result));
      ok = false;
      break;
    }
    const VkCommandBufferBeginInfo begin_info{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    if (const VkResult result = vkBeginCommandBuffer(cmd, &begin_info); result != VK_SUCCESS) {
      vkw::ReportError("vkBeginCommandBuffer failed ({})", vkw::VkResultName(result));
      ok = false;
      break;
    }

    // Depth uses DEPTH_ATTACHMENT_OPTIMAL instead of the GENERAL convention
    // used for color images: clearing/testing depth in GENERAL was unreliable
    // on some drivers (observed on Intel UHD 730).
    vkw::CmdImageBarrier(
        cmd, depth_images[slot].Handle(), VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
        VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
        VK_ACCESS_2_NONE,
        VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
        VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT
            | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
        0, 1, 0, 1);
    vkw::CmdTransitionSwapchainToGeneral(cmd, swapchain.Image());
    const std::array<VkRenderingAttachmentInfo, 1> color_attachments = {
        vkw::MakeColorAttachment(swapchain.ImageView(), vkw::ClearColor(0.11F, 0.13F, 0.17F)),
    };
    const VkRenderingAttachmentInfo depth_attachment = vkw::MakeDepthAttachment(
        depth_views[slot].Handle(), 1.0F, VK_ATTACHMENT_LOAD_OP_CLEAR,
        VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL);
    vkw::CmdBeginRendering(cmd, extent, color_attachments, &depth_attachment);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline.Handle());
    vkw::CmdSetViewportScissor(cmd, extent);
    vkw::CmdBindVertexBuffer(cmd, 0, gpu_scene.VertexBuffer());
    vkCmdBindIndexBuffer2(cmd, gpu_scene.IndexBuffer(), 0,
                          static_cast<VkDeviceSize>(scene.Indices().size()) * sizeof(std::uint32_t),
                          VK_INDEX_TYPE_UINT32);

    const auto draw_pass = [&](bool transparent_pass) {
      vkCmdSetDepthWriteEnable(cmd, transparent_pass ? VK_FALSE : VK_TRUE);
      const VkDescriptorBufferInfo buffer_info{
          .buffer = frame_uniform_buffers[slot].Handle(),
          .offset = 0,
          .range = sizeof(FrameUniforms),
      };
      for (const vkw::example::SceneInstance &instance : scene.Instances()) {
        for (std::uint32_t primitive_index = 0; primitive_index < instance.primitive_count;
             ++primitive_index) {
          const vkw::example::ScenePrimitive &primitive =
              scene.Primitives()[instance.first_primitive + primitive_index];
          const vkw::example::SceneMaterial &material = scene.Materials()[primitive.material];
          if (IsTransparent(material) != transparent_pass) {
            continue;
          }
          const MaterialPush push{
              .model = instance.world_matrix,
              .base_color = material.base_color,
              .params0 = glm::vec4(material.metallic, material.roughness, material.clearcoat,
                                   material.clearcoat_roughness),
              .params1 = glm::vec4(material.transmission, material.ior, material.specular, 0.0F),
          };
          vkw::CmdPushConstants(cmd, pipeline_layout.Handle(),
                                VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, push);

          const VkDescriptorImageInfo base_color_info{
              .sampler = gpu_scene.TextureSampler(material.base_color_texture),
              .imageView = gpu_scene.TextureView(material.base_color_texture),
              .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
          };
          const VkDescriptorImageInfo metallic_roughness_info{
              .sampler = gpu_scene.TextureSampler(material.metallic_roughness_texture),
              .imageView = gpu_scene.TextureView(material.metallic_roughness_texture),
              .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
          };
          const std::array<VkWriteDescriptorSet, 3> writes = {{
              {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
               .dstBinding = 0,
               .descriptorCount = 1,
               .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
               .pBufferInfo = &buffer_info},
              {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
               .dstBinding = 1,
               .descriptorCount = 1,
               .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
               .pImageInfo = &base_color_info},
              {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
               .dstBinding = 2,
               .descriptorCount = 1,
               .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
               .pImageInfo = &metallic_roughness_info},
          }};
          vkw::CmdPushDescriptors(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout.Handle(), 0,
                                  writes);
          vkCmdDrawIndexed(cmd, primitive.index_count, 1, primitive.first_index,
                           primitive.base_vertex, 0);
        }
      }
    };
    draw_pass(false);
    draw_pass(true);

    vkCmdEndRendering(cmd);
    vkw::CmdTransitionSwapchainToPresent(cmd, swapchain.Image());
    if (const VkResult result = vkEndCommandBuffer(cmd); result != VK_SUCCESS) {
      vkw::ReportError("vkEndCommandBuffer failed ({})", vkw::VkResultName(result));
      ok = false;
      break;
    }

    const VkSemaphoreSubmitInfo wait_info{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
        .semaphore = swapchain.AcquireSemaphore(),
        .stageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
    };
    const VkSemaphoreSubmitInfo render_done_info{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
        .semaphore = swapchain.PresentSemaphore(),
        .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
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
    if (frame_sync.Submit(slot, signal_value, context.GraphicsQueue(), submit_info) != VK_SUCCESS) {
      ok = false;
      break;
    }

    const VkResult present_result = swapchain.Present();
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
  vkDeviceWaitIdle(device);
  return ok;
}

}  // namespace

auto main(int argc, char **argv) -> int {
  int max_frames = 0;
  std::string model_path = VKW_VINTAGE_CAR_MODEL;
  vkw::example::ScreenshotConfig screenshot;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--frames") == 0 && i + 1 < argc) {
      max_frames = std::atoi(argv[++i]);
    } else if (std::strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
      model_path = argv[++i];
    } else if (std::strcmp(argv[i], "--screenshot") == 0 && i + 1 < argc) {
      screenshot.frames = argv[++i];
    } else if (std::strcmp(argv[i], "--screenshot-dir") == 0 && i + 1 < argc) {
      screenshot.directory = argv[++i];
    } else if (std::strcmp(argv[i], "--screenshot-format") == 0 && i + 1 < argc) {
      screenshot.format = argv[++i];
    }
  }

  vkw::example::Win32Window window;
  if (!window.Init("vkwrap vintage car", 1280, 720)) {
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
  const CameraView camera = MakeCameraView(scene);
  std::printf("camera: %s pos=(%.2f, %.2f, %.2f) forward=(%.2f, %.2f, %.2f) yfov=%.3f\n",
              scene.Camera().valid ? "gltf" : "auto", camera.position.x, camera.position.y,
              camera.position.z, camera.forward.x, camera.forward.y, camera.forward.z, camera.yfov);

  constexpr std::array<const char *, 2> kInstanceExtensions = {
      VK_KHR_SURFACE_EXTENSION_NAME,
      VK_KHR_WIN32_SURFACE_EXTENSION_NAME,
  };
  constexpr std::array<const char *, 1> kDeviceExtensions = {
      VK_KHR_SWAPCHAIN_EXTENSION_NAME,
  };

  vkw::ContextCreateInfo context_info{
      .app_name = "vkw_vintage_car",
      .instance_extensions = kInstanceExtensions,
      .device_extensions = kDeviceExtensions,
  };
  if (!screenshot.Configure(context_info)) {
    return 1;
  }
  vkw::Context context;
  if (context.Init(context_info) != VK_SUCCESS) {
    return 1;
  }
  std::printf("device: %s\n", context.Properties().deviceName);

  const VkSurfaceKHR surface = vkw::example::CreateWin32Surface(context.Instance(), window);
  if (surface == VK_NULL_HANDLE) {
    return 1;
  }
  SurfaceHolder surface_holder{.instance = context.Instance(), .surface = surface};

  vkw::Allocator allocator;
  if (allocator.Init(context) != VK_SUCCESS) {
    return 1;
  }

  vkw::example::GpuScene gpu_scene;
  if (gpu_scene.Init(context, allocator, scene) != VK_SUCCESS) {
    return 1;
  }

  const bool ok = Run(context, surface, window, allocator, scene, gpu_scene, camera, max_frames);
  return ok ? 0 : 1;
}
