#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <format>
#include <source_location>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "vkw/Allocator.hpp"
#include "vkw/Commands.hpp"
#include "vkw/DebugUtils.hpp"
#include "vkw/Descriptors.hpp"
#include "vkw/Device.hpp"
#include "vkw/Enumerate.hpp"
#include "vkw/FrameSync.hpp"
#include "vkw/Instance.hpp"
#include "vkw/Pipeline.hpp"
#include "vkw/Reflection.hpp"

namespace {

int g_failures = 0;

template <typename... Args>
void PrintLine(std::format_string<Args...> fmt, Args &&...args) {
  const auto line = std::format(fmt, std::forward<Args>(args)...);
  std::fwrite(line.data(), 1, line.size(), stdout);
  std::fputc('\n', stdout);
}

template <typename... Args>
void PrintError(std::format_string<Args...> fmt, Args &&...args) {
  const auto line = std::format(fmt, std::forward<Args>(args)...);
  std::fwrite(line.data(), 1, line.size(), stderr);
  std::fputc('\n', stderr);
}

auto ReadSpirvFile(const std::filesystem::path &path) -> std::vector<std::uint32_t> {
  std::FILE *file = std::fopen(path.string().c_str(), "rb");
  if (file == nullptr) {
    PrintError("cannot open shader {}", path.string());
    return {};
  }
  std::fseek(file, 0, SEEK_END);
  const long raw_size = std::ftell(file);
  std::fseek(file, 0, SEEK_SET);
  if (raw_size <= 0 || raw_size % static_cast<long>(sizeof(std::uint32_t)) != 0) {
    std::fclose(file);
    PrintError("invalid SPIR-V size {} in {}", raw_size, path.string());
    return {};
  }
  const auto size = static_cast<std::size_t>(raw_size);
  std::vector<std::uint32_t> words(size / sizeof(std::uint32_t));
  const std::size_t read_size = std::fread(words.data(), 1, size, file);
  std::fclose(file);
  if (read_size != size) {
    PrintError("failed to read shader {}", path.string());
    return {};
  }
  if (words[0] != 0x07230203U) {
    PrintError("{} is not a SPIR-V binary", path.string());
    return {};
  }
  return words;
}

auto CheckBool(bool condition, const char *expression,
               const std::source_location &location = std::source_location::current()) -> bool {
  if (condition) {
    return true;
  }
  PrintError("{}:{}: check failed: {}", location.file_name(), location.line(), expression);
  ++g_failures;
  return false;
}

auto CheckVk(VkResult result, const char *expression,
             const std::source_location &location = std::source_location::current()) -> bool {
  if (result == VK_SUCCESS) {
    return true;
  }
  PrintError("{}:{}: {} returned {}", location.file_name(), location.line(), expression,
             vkw::VkResultName(result));
  ++g_failures;
  return false;
}

#define REQUIRE_OK(expression)                 \
  do {                                         \
    if (!CheckVk((expression), #expression)) { \
      return;                                  \
    }                                          \
  } while (false)

#define REQUIRE_TRUE(expression)                 \
  do {                                           \
    if (!CheckBool((expression), #expression)) { \
      return;                                    \
    }                                            \
  } while (false)

auto SubmitAndWait(vkw::Device &dev, VkCommandBuffer cmd) -> VkResult {
  const VkDevice vk_device = dev.Handle();
  const VkFence fence = vkw::CreateVkFence(dev);
  const VkCommandBufferSubmitInfo cmd_info{
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
      .commandBuffer = cmd,
  };
  VkResult result =
      vkw::QueueSubmit2(dev, dev.GraphicsQueue(), {}, std::span(&cmd_info, 1), {}, fence);
  if (result == VK_SUCCESS) {
    result = dev->vkWaitForFences(vk_device, 1, &fence, VK_TRUE, UINT64_MAX);
  }
  dev->vkDestroyFence(vk_device, fence, nullptr);
  if (result != VK_SUCCESS) {
    PrintError("queue submit/wait failed ({})", vkw::VkResultName(result));
  }
  return result;
}

struct ComputePush {
  std::uint64_t in_address = 0;
  std::uint64_t out_address = 0;
  std::uint32_t count = 0;
};

static_assert(sizeof(ComputePush) == 24);
static_assert(offsetof(ComputePush, in_address) == 0);
static_assert(offsetof(ComputePush, out_address) == 8);
static_assert(offsetof(ComputePush, count) == 16);

struct TintPush {
  float red = 1.0F;
  float green = 1.0F;
  float blue = 1.0F;
  float alpha = 1.0F;
};

static_assert(sizeof(TintPush) == 16);

auto TestComputeBda() -> void {
  PrintLine("test: compute + BDA + push constants");
  vkw::Instance inst;
  vkw::Device dev;
  REQUIRE_OK(inst.Init(vkw::InstanceCreateInfo{.app_name = "vkw_tests"}));
  REQUIRE_OK(dev.Init(inst, vkw::DeviceCreateInfo{}));

  vkw::Allocator allocator;
  REQUIRE_OK(allocator.Init(dev));

  constexpr std::uint32_t kCount = 128;
  std::vector<float> input(kCount);
  for (std::uint32_t i = 0; i < kCount; ++i) {
    input[i] = static_cast<float>(i) * 0.5F;
  }
  vkw::Uploader uploader;
  REQUIRE_OK(uploader.Init(dev, dev.GraphicsQueue()));
  vkw::Buffer input_buffer = uploader.UploadBuffer(
      allocator, VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT,
      std::as_bytes(std::span(input)));
  REQUIRE_TRUE(input_buffer.Handle() != VK_NULL_HANDLE);
  std::uint64_t upload_value = 0;
  REQUIRE_OK(uploader.Flush(upload_value));
  REQUIRE_OK(uploader.Wait(upload_value));
  vkw::Buffer output_buffer = allocator.CreateBuffer(vkw::BufferDesc{
      .size = kCount * sizeof(float),
      .usage = VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT,
      .memory_usage = VMA_MEMORY_USAGE_AUTO,
      .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
  });
  REQUIRE_TRUE(output_buffer.Handle() != VK_NULL_HANDLE);
  REQUIRE_TRUE(input_buffer.Address() != 0);
  REQUIRE_TRUE(output_buffer.Address() != 0);

  const auto spirv =
      ReadSpirvFile(std::filesystem::path(VKW_TEST_SHADER_DIR) / "compute_bda.comp.spv");
  REQUIRE_TRUE(!spirv.empty());

  vkw::PipelineLayout layout;
  REQUIRE_OK(layout.Init(dev, {}, VK_SHADER_STAGE_COMPUTE_BIT, sizeof(ComputePush)));
  vkw::SpirvReflection reflection;
  REQUIRE_TRUE(reflection.AddStage(VK_SHADER_STAGE_COMPUTE_BIT, spirv));
  REQUIRE_TRUE(reflection.Bindings().empty());
  REQUIRE_TRUE(reflection.DescriptorSetCount() == 0);
  REQUIRE_TRUE(reflection.PushConstantRanges().size() == 1);
  REQUIRE_TRUE(reflection.Validate(std::span<const vkw::DescriptorSetLayout>{}, layout));
  vkw::PipelineLayout reflected_layout;
  REQUIRE_OK(reflection.InitPipelineLayout(dev, std::span<const vkw::DescriptorSetLayout>{},
                                           reflected_layout));
  REQUIRE_TRUE(reflection.Validate(std::span<const vkw::DescriptorSetLayout>{}, reflected_layout));
  vkw::ComputePipeline pipeline;
  REQUIRE_OK(pipeline.Init(dev, layout.Handle(), spirv));
  vkw::SetObjectName(dev, pipeline.Handle(), "vkw_tests.compute_bda");

  const auto compute_identifier = vkw::GetShaderModuleIdentifier(dev, spirv);
  if (dev.ShaderModuleIdentifierSupported()) {
    REQUIRE_TRUE(!compute_identifier.Empty());
    REQUIRE_TRUE(compute_identifier.size <= VK_MAX_SHADER_MODULE_IDENTIFIER_SIZE_EXT);
    REQUIRE_TRUE(compute_identifier == vkw::GetShaderModuleIdentifier(dev, spirv));
    REQUIRE_TRUE(dev.ShaderModuleIdentifierAlgorithmUUID().size() == VK_UUID_SIZE);
    vkw::ComputePipeline identifier_pipeline;
    REQUIRE_OK(identifier_pipeline.Init(dev, layout.Handle(), spirv, compute_identifier));

    vkw::ShaderModuleIdentifier unknown_identifier = compute_identifier;
    unknown_identifier.bytes[0] ^= 0xFFU;
    vkw::ComputePipeline fallback_pipeline;
    REQUIRE_OK(fallback_pipeline.Init(dev, layout.Handle(), spirv, unknown_identifier));
  } else {
    REQUIRE_TRUE(compute_identifier.Empty());
    REQUIRE_TRUE(dev.ShaderModuleIdentifierAlgorithmUUID().empty());
    PrintLine("shader module identifier: unsupported");
  }

  vkw::CommandPool pool;
  REQUIRE_OK(pool.Init(dev, dev.GraphicsQueue().family_index));
  const VkCommandBuffer cmd = pool.Allocate();
  REQUIRE_TRUE(cmd != VK_NULL_HANDLE);
  const VkCommandBufferBeginInfo begin_info{
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
  };
  REQUIRE_TRUE(dev->vkBeginCommandBuffer(cmd, &begin_info) == VK_SUCCESS);
  vkw::CmdBindPipeline(dev, cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.Handle());
  const ComputePush push{
      .in_address = input_buffer.Address(),
      .out_address = output_buffer.Address(),
      .count = kCount,
  };
  vkw::CmdPushConstants(dev, cmd, layout.Handle(), VK_SHADER_STAGE_COMPUTE_BIT, push);
  vkw::CmdDispatch(dev, cmd, (kCount + 63) / 64);
  REQUIRE_TRUE(dev->vkEndCommandBuffer(cmd) == VK_SUCCESS);
  REQUIRE_OK(SubmitAndWait(dev, cmd));

  REQUIRE_TRUE(output_buffer.Invalidate());
  const auto *out = static_cast<const float *>(output_buffer.Mapped());
  REQUIRE_TRUE(out != nullptr);
  for (std::uint32_t i = 0; i < kCount; ++i) {
    const float expected = input[i] * 2.0F + 1.0F;
    if (out[i] != expected) {
      CheckBool(false, "compute output value mismatch");
      PrintError("index {}: got {}, expected {}", i, out[i], expected);
      return;
    }
  }
}

auto TestOffscreenGraphics() -> void {
  PrintLine("test: offscreen dynamic rendering + push descriptors + static vertex input");
  vkw::Instance inst;
  vkw::Device dev;
  REQUIRE_OK(inst.Init(vkw::InstanceCreateInfo{.app_name = "vkw_tests"}));
  REQUIRE_OK(dev.Init(inst, vkw::DeviceCreateInfo{}));
  PrintLine("host image copy: {}", dev.HostImageCopySupported() ? "ON" : "OFF");

  vkw::Allocator allocator;
  REQUIRE_OK(allocator.Init(dev));

  constexpr std::uint32_t kExtent = 32;
  constexpr VkFormat kColorFormat = VK_FORMAT_R8G8B8A8_UNORM;

  const VkImageCreateInfo color_image_info{
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = kColorFormat,
      .extent = {.width = kExtent, .height = kExtent, .depth = 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
      .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
  };
  vkw::Image color_image = allocator.CreateImage(color_image_info);
  REQUIRE_TRUE(color_image.Handle() != VK_NULL_HANDLE);

  const auto make_view = [&](VkImage image, VkFormat format) -> vkw::ImageView {
    const VkImageViewCreateInfo view_info{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = format,
        .subresourceRange = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                             .baseMipLevel = 0,
                             .levelCount = 1,
                             .baseArrayLayer = 0,
                             .layerCount = 1},
    };
    return allocator.CreateImageView(view_info);
  };
  vkw::ImageView color_view = make_view(color_image.Handle(), kColorFormat);
  REQUIRE_TRUE(color_view.Handle() != VK_NULL_HANDLE);

  constexpr std::uint32_t kTextureExtent = 2;
  const VkImageCreateInfo texture_info{
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = kColorFormat,
      .extent = {.width = kTextureExtent, .height = kTextureExtent, .depth = 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
      .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
  };
  vkw::Image texture_image = allocator.CreateImage(texture_info);
  REQUIRE_TRUE(texture_image.Handle() != VK_NULL_HANDLE);
  vkw::ImageView texture_view = make_view(texture_image.Handle(), kColorFormat);
  REQUIRE_TRUE(texture_view.Handle() != VK_NULL_HANDLE);

  const VkSamplerCreateInfo sampler_info{
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .magFilter = VK_FILTER_NEAREST,
      .minFilter = VK_FILTER_NEAREST,
      .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
      .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .maxLod = VK_LOD_CLAMP_NONE,
  };
  vkw::Sampler sampler = allocator.CreateSampler(sampler_info);
  REQUIRE_TRUE(sampler.Handle() != VK_NULL_HANDLE);

  // Row-major 2x2 RGBA8 texture: red, green / blue, white.
  constexpr std::array<std::uint8_t, 16> kTexels = {
      255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255,
  };
  // Fresh sampled image: exercise the host-copy upload explicitly, falling
  // back to the synchronized staging upload when host copy is unavailable.
  VkResult upload_result = vkw::UploadImageDataHostCopy(
      dev, allocator, texture_image, {.width = kTextureExtent, .height = kTextureExtent},
      std::as_bytes(std::span(kTexels)));
  if (upload_result == VK_ERROR_FEATURE_NOT_PRESENT) {
    vkw::Uploader uploader;
    upload_result = uploader.Init(dev, dev.GraphicsQueue());
    if (upload_result == VK_SUCCESS) {
      upload_result = uploader.UploadImageData(allocator, texture_image,
                                               {.width = kTextureExtent, .height = kTextureExtent},
                                               std::as_bytes(std::span(kTexels)));
    }
    std::uint64_t staging_value = 0;
    if (upload_result == VK_SUCCESS) {
      upload_result = uploader.Flush(staging_value);
    }
    if (upload_result == VK_SUCCESS) {
      upload_result = uploader.Wait(staging_value);
    }
  }
  REQUIRE_OK(upload_result);
  if (dev.HostImageCopySupported()) {
    REQUIRE_TRUE(
        (texture_image.Usage() & static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_HOST_TRANSFER_BIT))
        != 0);
  }

  // Storage images are excluded from the automatic HOST_TRANSFER usage, so this
  // upload exercises the synchronized staging path.
  const VkImageCreateInfo fallback_info{
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = kColorFormat,
      .extent = {.width = kTextureExtent, .height = kTextureExtent, .depth = 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_STORAGE_BIT,
      .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
  };
  vkw::Image fallback_image = allocator.CreateImage(fallback_info);
  REQUIRE_TRUE(fallback_image.Handle() != VK_NULL_HANDLE);
  REQUIRE_TRUE(
      (fallback_image.Usage() & static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_HOST_TRANSFER_BIT))
      == 0);
  vkw::Uploader staging_uploader;
  REQUIRE_OK(staging_uploader.Init(dev, dev.GraphicsQueue()));
  REQUIRE_OK(staging_uploader.UploadImageData(allocator, fallback_image,
                                              {.width = kTextureExtent, .height = kTextureExtent},
                                              std::as_bytes(std::span(kTexels))));
  std::uint64_t staging_value = 0;
  REQUIRE_OK(staging_uploader.Flush(staging_value));
  REQUIRE_OK(staging_uploader.Wait(staging_value));

  vkw::Buffer readback = allocator.CreateBuffer(vkw::BufferDesc{
      .size = kExtent * kExtent * 4,
      .usage = VK_BUFFER_USAGE_2_TRANSFER_DST_BIT,
      .memory_usage = VMA_MEMORY_USAGE_AUTO,
      .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
  });
  REQUIRE_TRUE(readback.Handle() != VK_NULL_HANDLE);

  const auto vert_spirv =
      ReadSpirvFile(std::filesystem::path(VKW_TEST_SHADER_DIR) / "fullscreen.vert.spv");
  REQUIRE_TRUE(!vert_spirv.empty());
  const auto frag_spirv =
      ReadSpirvFile(std::filesystem::path(VKW_TEST_SHADER_DIR) / "textured.frag.spv");
  REQUIRE_TRUE(!frag_spirv.empty());

  vkw::SpirvReflection reflection;
  REQUIRE_TRUE(reflection.AddStage(VK_SHADER_STAGE_VERTEX_BIT, vert_spirv));
  REQUIRE_TRUE(reflection.AddStage(VK_SHADER_STAGE_FRAGMENT_BIT, frag_spirv));
  REQUIRE_TRUE(reflection.Bindings().size() == 1);
  REQUIRE_TRUE(reflection.Bindings()[0].set == 0);
  REQUIRE_TRUE(reflection.Bindings()[0].binding == 0);
  REQUIRE_TRUE(reflection.Bindings()[0].descriptor_type
               == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
  REQUIRE_TRUE(reflection.Bindings()[0].stage_flags == VK_SHADER_STAGE_FRAGMENT_BIT);
  REQUIRE_TRUE(reflection.PushConstantRanges().size() == 1);
  REQUIRE_TRUE(reflection.PushConstantRanges()[0].offset == 0);
  REQUIRE_TRUE(reflection.PushConstantRanges()[0].size == sizeof(TintPush));
  REQUIRE_TRUE(reflection.PushConstantRanges()[0].stageFlags == VK_SHADER_STAGE_FRAGMENT_BIT);

  std::vector<vkw::DescriptorSetLayout> set_layouts;
  REQUIRE_OK(reflection.InitDescriptorSetLayouts(
      dev, set_layouts, VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT));
  REQUIRE_TRUE(set_layouts.size() == 1);
  vkw::PipelineLayout layout;
  REQUIRE_OK(reflection.InitPipelineLayout(dev, set_layouts, layout));
  REQUIRE_TRUE(reflection.Validate(set_layouts, layout));

  const VkDescriptorSetLayoutBinding wrong_binding{
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
  };
  REQUIRE_TRUE(!reflection.ValidateDescriptorSetBindings(0, std::span(&wrong_binding, 1)));

  const std::array<VkFormat, 1> color_formats = {kColorFormat};
  vkw::GraphicsPipeline pipeline;
  REQUIRE_OK((vkw::GraphicsPipelineBuilder(layout.Handle(), vert_spirv, frag_spirv)
                  .ColorFormats(color_formats)
                  .Build(dev, pipeline)));
  REQUIRE_TRUE(!pipeline.UsesDynamicVertexInput());
  vkw::SetObjectName(dev, pipeline.Handle(), "vkw_tests.textured_pipeline");

  const auto vert_identifier = vkw::GetShaderModuleIdentifier(dev, vert_spirv);
  const auto frag_identifier = vkw::GetShaderModuleIdentifier(dev, frag_spirv);
  if (dev.ShaderModuleIdentifierSupported()) {
    REQUIRE_TRUE(!vert_identifier.Empty());
    REQUIRE_TRUE(!frag_identifier.Empty());
    REQUIRE_TRUE(!(vert_identifier == frag_identifier));
    const std::array<vkw::ShaderStage, 2> identifier_stages = {
        vkw::ShaderStage{
            .stage = VK_SHADER_STAGE_VERTEX_BIT,
            .spirv = vert_spirv,
            .identifier = vert_identifier,
        },
        vkw::ShaderStage{
            .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
            .spirv = frag_spirv,
            .identifier = frag_identifier,
        },
    };
    vkw::GraphicsPipeline identifier_pipeline;
    REQUIRE_OK((vkw::GraphicsPipelineBuilder(layout.Handle(), identifier_stages)
                    .ColorFormats(color_formats)
                    .Build(dev, identifier_pipeline)));
  } else {
    REQUIRE_TRUE(vert_identifier.Empty());
    REQUIRE_TRUE(frag_identifier.Empty());
  }

  vkw::CommandPool pool;
  REQUIRE_OK(pool.Init(dev, dev.GraphicsQueue().family_index));
  const VkCommandBuffer cmd = pool.Allocate();
  REQUIRE_TRUE(cmd != VK_NULL_HANDLE);
  const VkCommandBufferBeginInfo begin_info{
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
  };
  REQUIRE_TRUE(dev->vkBeginCommandBuffer(cmd, &begin_info) == VK_SUCCESS);
  vkw::CmdInitImageGeneral(dev, cmd, color_image.Handle());

  const std::array<VkRenderingAttachmentInfo, 1> attachments = {
      vkw::MakeColorAttachment(color_view.Handle(), vkw::ClearColor(0.1F, 0.2F, 0.3F, 1.0F)),
  };
  vkw::CmdBeginRendering(dev, cmd, {.width = kExtent, .height = kExtent}, attachments);
  {
    vkw::ScopedCmdLabel label(dev, cmd, "textured quad");
    vkw::CmdBindPipeline(dev, cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline.Handle());
    vkw::CmdSetViewportScissor(dev, cmd, {.width = kExtent, .height = kExtent});

    const VkDescriptorImageInfo image_info{
        .sampler = sampler.Handle(),
        .imageView = texture_view.Handle(),
        .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
    };
    const VkWriteDescriptorSet write{
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstBinding = 0,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        .pImageInfo = &image_info,
    };
    vkw::CmdPushDescriptors(dev, cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout.Handle(), 0,
                            std::span(&write, 1));
    vkw::CmdPushConstants(dev, cmd, layout.Handle(), VK_SHADER_STAGE_FRAGMENT_BIT, TintPush{});
    vkw::CmdDraw(dev, cmd, 3, 1, 0, 0);
  }
  vkw::CmdEndRendering(dev, cmd);

  vkw::CmdImageBarrier(dev, cmd, color_image.Handle(), VK_IMAGE_ASPECT_COLOR_BIT,
                       VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                       vkw::stage::kColorAttachmentOutput, vkw::access::kColorAttachmentWrite,
                       vkw::stage::kTransfer, vkw::access::kTransferRead, 0, 1, 0, 1);
  const VkBufferImageCopy copy_region{
      .imageSubresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                           .mipLevel = 0,
                           .baseArrayLayer = 0,
                           .layerCount = 1},
      .imageExtent = {.width = kExtent, .height = kExtent, .depth = 1},
  };
  vkw::CmdCopyImageToBuffer(dev, cmd, color_image.Handle(), VK_IMAGE_LAYOUT_GENERAL,
                            readback.Handle(), copy_region);
  vkw::CmdBufferBarrier(dev, cmd, readback.Handle(), vkw::stage::kTransfer,
                        vkw::access::kTransferWrite, vkw::stage::kHost, vkw::access::kHostRead);
  REQUIRE_TRUE(dev->vkEndCommandBuffer(cmd) == VK_SUCCESS);
  REQUIRE_OK(SubmitAndWait(dev, cmd));

  REQUIRE_TRUE(readback.Invalidate());
  const auto *pixels = static_cast<const std::uint8_t *>(readback.Mapped());
  REQUIRE_TRUE(pixels != nullptr);
  const auto pixel_at = [&](std::uint32_t x, std::uint32_t y) -> std::array<std::uint8_t, 4> {
    const std::size_t index = (static_cast<std::size_t>(y) * kExtent + x) * 4;
    return {pixels[index], pixels[index + 1], pixels[index + 2], pixels[index + 3]};
  };
  const auto expect_pixel = [&](std::uint32_t x, std::uint32_t y,
                                std::array<std::uint8_t, 4> expected) -> void {
    const auto actual = pixel_at(x, y);
    if (actual != expected) {
      CheckBool(false, "offscreen pixel mismatch");
      PrintError("pixel ({}, {}): got ({}, {}, {}, {}), expected ({}, {}, {}, {})", x, y, actual[0],
                 actual[1], actual[2], actual[3], expected[0], expected[1], expected[2],
                 expected[3]);
    }
  };
  expect_pixel(0, 0, {255, 0, 0, 255});
  expect_pixel(kExtent - 1, 0, {0, 255, 0, 255});
  expect_pixel(0, kExtent - 1, {0, 0, 255, 255});
  expect_pixel(kExtent - 1, kExtent - 1, {255, 255, 255, 255});
}

struct VertexColor {
  float x;
  float y;
  float r;
  float g;
  float b;
};

static_assert(sizeof(VertexColor) == 20);

auto TestVertexInputModes() -> void {
  PrintLine("test: static and dynamic vertex input pipelines");
  vkw::Instance inst;
  vkw::Device dev;
  REQUIRE_OK(inst.Init(vkw::InstanceCreateInfo{.app_name = "vkw_tests"}));
  REQUIRE_OK(dev.Init(inst, vkw::DeviceCreateInfo{}));
  PrintLine("vertex input dynamic state: {}",
            dev.VertexInputDynamicStateSupported() ? "ON" : "OFF");

  vkw::Allocator allocator;
  REQUIRE_OK(allocator.Init(dev));

  constexpr std::uint32_t kExtent = 16;
  constexpr VkFormat kColorFormat = VK_FORMAT_R8G8B8A8_UNORM;
  const VkImageCreateInfo color_image_info{
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = kColorFormat,
      .extent = {.width = kExtent, .height = kExtent, .depth = 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
      .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
  };
  vkw::Image color_image = allocator.CreateImage(color_image_info);
  REQUIRE_TRUE(color_image.Handle() != VK_NULL_HANDLE);

  const VkImageViewCreateInfo view_info{
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = color_image.Handle(),
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = kColorFormat,
      .subresourceRange = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                           .baseMipLevel = 0,
                           .levelCount = 1,
                           .baseArrayLayer = 0,
                           .layerCount = 1},
  };
  vkw::ImageView color_view = allocator.CreateImageView(view_info);
  REQUIRE_TRUE(color_view.Handle() != VK_NULL_HANDLE);

  const std::array<VertexColor, 3> vertices = {{
      {-1.0F, -1.0F, 1.0F, 0.0F, 0.0F},
      {3.0F, -1.0F, 1.0F, 0.0F, 0.0F},
      {-1.0F, 3.0F, 1.0F, 0.0F, 0.0F},
  }};
  vkw::Uploader uploader;
  REQUIRE_OK(uploader.Init(dev, dev.GraphicsQueue()));
  vkw::Buffer vertex_buffer = uploader.UploadBuffer(allocator, VK_BUFFER_USAGE_2_VERTEX_BUFFER_BIT,
                                                    std::as_bytes(std::span(vertices)));
  REQUIRE_TRUE(vertex_buffer.Handle() != VK_NULL_HANDLE);
  std::uint64_t upload_value = 0;
  REQUIRE_OK(uploader.Flush(upload_value));
  REQUIRE_OK(uploader.Wait(upload_value));

  vkw::Buffer readback = allocator.CreateBuffer(vkw::BufferDesc{
      .size = kExtent * kExtent * 4,
      .usage = VK_BUFFER_USAGE_2_TRANSFER_DST_BIT,
      .memory_usage = VMA_MEMORY_USAGE_AUTO,
      .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
  });
  REQUIRE_TRUE(readback.Handle() != VK_NULL_HANDLE);

  const auto vert_spirv =
      ReadSpirvFile(std::filesystem::path(VKW_TEST_SHADER_DIR) / "vertex_color.vert.spv");
  REQUIRE_TRUE(!vert_spirv.empty());
  const auto frag_spirv =
      ReadSpirvFile(std::filesystem::path(VKW_TEST_SHADER_DIR) / "vertex_color.frag.spv");
  REQUIRE_TRUE(!frag_spirv.empty());

  vkw::PipelineLayout layout;
  REQUIRE_OK(layout.Init(dev));
  const std::array<VkFormat, 1> color_formats = {kColorFormat};

  vkw::SpirvReflection vert_reflection;
  REQUIRE_TRUE(vert_reflection.AddStage(VK_SHADER_STAGE_VERTEX_BIT, vert_spirv));
  REQUIRE_TRUE(vert_reflection.VertexInputs().size() == 2);
  REQUIRE_TRUE(vert_reflection.VertexInputs()[0].location == 0);
  REQUIRE_TRUE(vert_reflection.VertexInputs()[0].format == VK_FORMAT_R32G32_SFLOAT);
  REQUIRE_TRUE(vert_reflection.VertexInputs()[0].byte_size == 8);
  REQUIRE_TRUE(vert_reflection.VertexInputs()[1].location == 1);
  REQUIRE_TRUE(vert_reflection.VertexInputs()[1].format == VK_FORMAT_R32G32B32_SFLOAT);
  REQUIRE_TRUE(vert_reflection.VertexInputs()[1].byte_size == 12);
  REQUIRE_TRUE(vert_reflection.VertexInputBindings().size() == 1);
  REQUIRE_TRUE(vert_reflection.VertexInputBindings()[0].binding == 0);
  REQUIRE_TRUE(vert_reflection.VertexInputBindings()[0].stride == sizeof(VertexColor));
  REQUIRE_TRUE(vert_reflection.VertexInputBindings()[0].inputRate == VK_VERTEX_INPUT_RATE_VERTEX);
  REQUIRE_TRUE(vert_reflection.VertexInputAttributes().size() == 2);
  REQUIRE_TRUE(vert_reflection.VertexInputAttributes()[0].location == 0);
  REQUIRE_TRUE(vert_reflection.VertexInputAttributes()[0].binding == 0);
  REQUIRE_TRUE(vert_reflection.VertexInputAttributes()[0].format == VK_FORMAT_R32G32_SFLOAT);
  REQUIRE_TRUE(vert_reflection.VertexInputAttributes()[0].offset == 0);
  REQUIRE_TRUE(vert_reflection.VertexInputAttributes()[1].location == 1);
  REQUIRE_TRUE(vert_reflection.VertexInputAttributes()[1].binding == 0);
  REQUIRE_TRUE(vert_reflection.VertexInputAttributes()[1].format == VK_FORMAT_R32G32B32_SFLOAT);
  REQUIRE_TRUE(vert_reflection.VertexInputAttributes()[1].offset == 8);
  REQUIRE_TRUE(vert_reflection.ValidateVertexInput(vert_reflection.VertexInputBindings(),
                                                   vert_reflection.VertexInputAttributes()));

  const VkVertexInputAttributeDescription wrong_format_attribute{
      .location = 0,
      .binding = 0,
      .format = VK_FORMAT_R32_SFLOAT,
      .offset = 0,
  };
  REQUIRE_TRUE(!vert_reflection.ValidateVertexInput(vert_reflection.VertexInputBindings(),
                                                    std::span(&wrong_format_attribute, 1)));

  vkw::GraphicsPipeline static_pipeline;
  REQUIRE_OK((vkw::GraphicsPipelineBuilder(layout.Handle(), vert_spirv, frag_spirv)
                  .ColorFormats(color_formats)
                  .VertexInput(vert_reflection.VertexInputBindings(),
                               vert_reflection.VertexInputAttributes())
                  .DynamicState(VK_DYNAMIC_STATE_CULL_MODE)
                  .Build(dev, static_pipeline)));
  REQUIRE_TRUE(!static_pipeline.UsesDynamicVertexInput());

  vkw::GraphicsPipeline dynamic_pipeline;
  if (dev.VertexInputDynamicStateSupported()) {
    REQUIRE_OK((vkw::GraphicsPipelineBuilder(layout.Handle(), vert_spirv, frag_spirv)
                    .ColorFormats(color_formats)
                    .DynamicVertexInput()
                    .DynamicState(VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT)
                    .DynamicState(VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT)
                    .Build(dev, dynamic_pipeline)));
    REQUIRE_TRUE(dynamic_pipeline.UsesDynamicVertexInput());
  }

  vkw::CommandPool pool;
  REQUIRE_OK(pool.Init(dev, dev.GraphicsQueue().family_index));

  const auto run = [&](VkPipeline pipeline, bool dynamic) -> bool {
    const VkCommandBuffer cmd = pool.Allocate();
    if (cmd == VK_NULL_HANDLE) {
      return false;
    }
    const VkCommandBufferBeginInfo begin_info{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    if (dev->vkBeginCommandBuffer(cmd, &begin_info) != VK_SUCCESS) {
      return false;
    }
    vkw::CmdInitImageGeneral(dev, cmd, color_image.Handle());

    const std::array<VkRenderingAttachmentInfo, 1> attachments = {
        vkw::MakeColorAttachment(color_view.Handle(), vkw::ClearColor(0.0F, 0.0F, 0.0F, 1.0F)),
    };
    vkw::CmdBeginRendering(dev, cmd, {.width = kExtent, .height = kExtent}, attachments);
    vkw::CmdBindPipeline(dev, cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    if (dynamic) {
      const VkViewport viewport{
          .x = 0.0F,
          .y = 0.0F,
          .width = static_cast<float>(kExtent),
          .height = static_cast<float>(kExtent),
          .minDepth = 0.0F,
          .maxDepth = 1.0F,
      };
      const VkRect2D scissor{.offset = {0, 0}, .extent = {kExtent, kExtent}};
      vkw::CmdSetViewportWithCount(dev, cmd, std::span(&viewport, 1));
      vkw::CmdSetScissorWithCount(dev, cmd, std::span(&scissor, 1));

      const VkVertexInputBindingDescription2EXT binding2{
          .sType = VK_STRUCTURE_TYPE_VERTEX_INPUT_BINDING_DESCRIPTION_2_EXT,
          .binding = 0,
          .stride = sizeof(VertexColor),
          .inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
          .divisor = 1,
      };
      const std::array<VkVertexInputAttributeDescription2EXT, 2> attributes2 = {{
          {.sType = VK_STRUCTURE_TYPE_VERTEX_INPUT_ATTRIBUTE_DESCRIPTION_2_EXT,
           .location = 0,
           .binding = 0,
           .format = VK_FORMAT_R32G32_SFLOAT,
           .offset = 0},
          {.sType = VK_STRUCTURE_TYPE_VERTEX_INPUT_ATTRIBUTE_DESCRIPTION_2_EXT,
           .location = 1,
           .binding = 0,
           .format = VK_FORMAT_R32G32B32_SFLOAT,
           .offset = 8},
      }};
      vkw::CmdSetVertexInput(dev, cmd, std::span(&binding2, 1), std::span(attributes2));
    } else {
      vkw::CmdSetViewportScissor(dev, cmd, {.width = kExtent, .height = kExtent});
      vkw::CmdSetCullMode(dev, cmd, VK_CULL_MODE_NONE);
    }
    vkw::CmdBindVertexBuffer(dev, cmd, 0, vertex_buffer.Handle());
    vkw::CmdDraw(dev, cmd, 3, 1, 0, 0);
    vkw::CmdEndRendering(dev, cmd);

    vkw::CmdImageBarrier(dev, cmd, color_image.Handle(), VK_IMAGE_ASPECT_COLOR_BIT,
                         VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                         vkw::stage::kColorAttachmentOutput, vkw::access::kColorAttachmentWrite,
                         vkw::stage::kTransfer, vkw::access::kTransferRead, 0, 1, 0, 1);
    const VkBufferImageCopy copy_region{
        .imageSubresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                             .mipLevel = 0,
                             .baseArrayLayer = 0,
                             .layerCount = 1},
        .imageExtent = {.width = kExtent, .height = kExtent, .depth = 1},
    };
    vkw::CmdCopyImageToBuffer(dev, cmd, color_image.Handle(), VK_IMAGE_LAYOUT_GENERAL,
                              readback.Handle(), copy_region);
    vkw::CmdBufferBarrier(dev, cmd, readback.Handle(), vkw::stage::kTransfer,
                          vkw::access::kTransferWrite, vkw::stage::kHost, vkw::access::kHostRead);
    if (dev->vkEndCommandBuffer(cmd) != VK_SUCCESS) {
      return false;
    }
    if (SubmitAndWait(dev, cmd) != VK_SUCCESS) {
      return false;
    }
    if (!readback.Invalidate()) {
      return false;
    }
    const auto *pixels = static_cast<const std::uint8_t *>(readback.Mapped());
    if (pixels == nullptr) {
      return false;
    }
    const std::size_t center = ((kExtent / 2) * kExtent + (kExtent / 2)) * 4;
    if (pixels[center] != 255 || pixels[center + 1] != 0 || pixels[center + 2] != 0
        || pixels[center + 3] != 255) {
      PrintError("vertex input pixel mismatch: got ({}, {}, {}, {})", pixels[center],
                 pixels[center + 1], pixels[center + 2], pixels[center + 3]);
      return false;
    }
    return true;
  };

  REQUIRE_TRUE(run(static_pipeline.Handle(), false));
  if (dynamic_pipeline.Handle() != VK_NULL_HANDLE) {
    REQUIRE_TRUE(run(dynamic_pipeline.Handle(), true));
  } else {
    PrintLine("dynamic vertex input not supported; skipped dynamic pipeline test");
  }
}

auto TestQueueSubmit() -> void {
  PrintLine("test: queue submit helper");
  vkw::Instance inst;
  vkw::Device dev;
  REQUIRE_OK(inst.Init(vkw::InstanceCreateInfo{.app_name = "vkw_tests"}));
  REQUIRE_OK(dev.Init(inst, vkw::DeviceCreateInfo{}));
  const vkw::QueueInfo queue = dev.GraphicsQueue();
  REQUIRE_TRUE(queue.queue != VK_NULL_HANDLE);

  vkw::CommandPool pool;
  REQUIRE_OK(pool.Init(dev, queue.family_index));

  const VkCommandBuffer cmd_a = pool.Allocate();
  const VkCommandBuffer cmd_b = pool.Allocate();
  REQUIRE_TRUE(cmd_a != VK_NULL_HANDLE);
  REQUIRE_TRUE(cmd_b != VK_NULL_HANDLE);
  const VkCommandBufferBeginInfo begin_info{
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
  };
  REQUIRE_TRUE(dev->vkBeginCommandBuffer(cmd_a, &begin_info) == VK_SUCCESS);
  REQUIRE_TRUE(dev->vkEndCommandBuffer(cmd_a) == VK_SUCCESS);
  REQUIRE_TRUE(dev->vkBeginCommandBuffer(cmd_b, &begin_info) == VK_SUCCESS);
  REQUIRE_TRUE(dev->vkEndCommandBuffer(cmd_b) == VK_SUCCESS);

  const VkSemaphore ready = vkw::CreateVkSemaphore(dev);
  const VkSemaphore done = vkw::CreateVkSemaphore(dev);
  REQUIRE_TRUE(ready != VK_NULL_HANDLE);
  REQUIRE_TRUE(done != VK_NULL_HANDLE);
  const VkFence fence = vkw::CreateVkFence(dev);
  REQUIRE_TRUE(fence != VK_NULL_HANDLE);

  const std::vector<VkCommandBufferSubmitInfo> commands_a = {
      VkCommandBufferSubmitInfo{
          .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
          .commandBuffer = cmd_a,
      },
  };
  const std::vector<VkSemaphoreSubmitInfo> signals_a = {
      VkSemaphoreSubmitInfo{
          .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
          .semaphore = ready,
          .stageMask = vkw::stage::kAllCommands,
      },
  };
  REQUIRE_OK(vkw::QueueSubmit2(dev, queue, {}, commands_a, signals_a, fence));
  REQUIRE_OK(dev->vkWaitForFences(dev.Handle(), 1, &fence, VK_TRUE, UINT64_MAX));
  REQUIRE_OK(dev->vkResetFences(dev.Handle(), 1, &fence));

  // Wait `ready`, run cmd_b, signal `done`.
  const std::vector<VkSemaphoreSubmitInfo> waits = {
      VkSemaphoreSubmitInfo{
          .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
          .semaphore = ready,
          .stageMask = vkw::stage::kAllCommands,
      },
  };
  const std::vector<VkCommandBufferSubmitInfo> commands = {
      VkCommandBufferSubmitInfo{
          .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
          .commandBuffer = cmd_b,
      },
  };
  const std::vector<VkSemaphoreSubmitInfo> signals = {
      VkSemaphoreSubmitInfo{
          .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
          .semaphore = done,
          .stageMask = vkw::stage::kAllCommands,
      },
  };
  REQUIRE_OK(vkw::QueueSubmit2(dev, queue, waits, commands, signals, fence));
  REQUIRE_OK(dev->vkWaitForFences(dev.Handle(), 1, &fence, VK_TRUE, UINT64_MAX));

  dev->vkDestroyFence(dev.Handle(), fence, nullptr);
  dev->vkDestroySemaphore(dev.Handle(), done, nullptr);
  dev->vkDestroySemaphore(dev.Handle(), ready, nullptr);
  REQUIRE_TRUE(dev->vkDeviceWaitIdle(dev.Handle()) == VK_SUCCESS);
}

auto TestFrameSync() -> void {
  PrintLine("test: timeline semaphore frame sync");
  vkw::Instance inst;
  vkw::Device dev;
  REQUIRE_OK(inst.Init(vkw::InstanceCreateInfo{.app_name = "vkw_tests"}));
  REQUIRE_OK(dev.Init(inst, vkw::DeviceCreateInfo{}));
  const vkw::QueueInfo queue = dev.GraphicsQueue();

  vkw::FrameSync sync;
  REQUIRE_OK(sync.Init(dev, 2));
  REQUIRE_TRUE(sync.FramesInFlight() == 2);
  REQUIRE_TRUE(sync.Timeline() != VK_NULL_HANDLE);

  vkw::CommandPool pool;
  REQUIRE_OK(pool.Init(dev, queue.family_index));

  const auto submit_empty = [&](std::uint32_t slot, std::uint64_t value) -> VkResult {
    const VkCommandBuffer cmd = pool.Allocate();
    if (cmd == VK_NULL_HANDLE) {
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    const VkCommandBufferBeginInfo begin_info{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    VkResult result = dev->vkBeginCommandBuffer(cmd, &begin_info);
    if (result != VK_SUCCESS) {
      return result;
    }
    result = dev->vkEndCommandBuffer(cmd);
    if (result != VK_SUCCESS) {
      return result;
    }
    const VkCommandBufferSubmitInfo cmd_info{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
        .commandBuffer = cmd,
    };
    return sync.Submit(slot, value, queue, {}, std::span(&cmd_info, 1));
  };

  const std::uint64_t first = sync.BeginFrame(0);
  REQUIRE_TRUE(first == 1);
  REQUIRE_OK(submit_empty(0, first));
  REQUIRE_TRUE(sync.SlotValue(0) == 1);

  const std::uint64_t second = sync.BeginFrame(1);
  REQUIRE_TRUE(second == 2);
  REQUIRE_OK(submit_empty(1, second));
  REQUIRE_TRUE(sync.SlotValue(1) == 2);

  const std::uint64_t third = sync.BeginFrame(0);
  REQUIRE_TRUE(third == 3);
  REQUIRE_OK(submit_empty(0, third));
  REQUIRE_TRUE(sync.SlotValue(0) == 3);
  REQUIRE_OK(sync.Wait(3));
  REQUIRE_OK(sync.Wait(2));
}

auto TestDeviceQueueSelection() -> void {
  PrintLine("test: two-phase device queue selection");
  vkw::Instance inst;
  vkw::Device dev;
  REQUIRE_OK(inst.Init(vkw::InstanceCreateInfo{.app_name = "vkw_tests"}));
  REQUIRE_OK(dev.SelectPhysicalDevice(inst, vkw::DeviceCreateInfo{}));
  const auto families = dev.QueueFamilies();
  REQUIRE_TRUE(!families.empty());
  std::uint32_t chosen_family = UINT32_MAX;
  for (const vkw::QueueFamilyInfo &family : families) {
    if ((family.flags & static_cast<VkQueueFlags>(VK_QUEUE_TRANSFER_BIT)) != 0
        && family.queue_count >= 1) {
      chosen_family = family.family_index;
      break;
    }
  }
  REQUIRE_TRUE(chosen_family != UINT32_MAX);
  const std::array<vkw::QueueSelection, 1> selections = {
      vkw::QueueSelection{.family_index = chosen_family, .queue_count = 1},
  };
  REQUIRE_OK(dev.InitDevice(selections));
  const vkw::QueueInfo queue = dev.Queue(0);
  REQUIRE_TRUE(queue.queue != VK_NULL_HANDLE);
  REQUIRE_TRUE(queue.family_index == chosen_family);
  REQUIRE_TRUE(dev.Queue(1).queue == VK_NULL_HANDLE);

  vkw::Allocator allocator;
  REQUIRE_OK(allocator.Init(dev));
  if (families.size() >= 2) {
    const std::array<std::uint32_t, 2> shared_families = {families[0].family_index,
                                                          families[1].family_index};
    vkw::Buffer shared = allocator.CreateBuffer(vkw::BufferDesc{
        .size = 256,
        .usage = VK_BUFFER_USAGE_2_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_2_TRANSFER_DST_BIT,
        .sharing_mode = VK_SHARING_MODE_CONCURRENT,
        .queue_families = shared_families,
    });
    REQUIRE_TRUE(shared.Handle() != VK_NULL_HANDLE);
  }
}

auto TestEnumerateVector() -> void {
  PrintLine("test: two-phase vector enumeration");
  vkw::Instance inst;
  vkw::Device dev;
  REQUIRE_OK(inst.Init(vkw::InstanceCreateInfo{.app_name = "vkw_tests"}));
  REQUIRE_OK(dev.SelectPhysicalDevice(inst, vkw::DeviceCreateInfo{}));

  std::vector<VkExtensionProperties> instance_extensions;
  REQUIRE_OK(
      vkw::EnumerateVector(instance_extensions, vkEnumerateInstanceExtensionProperties, nullptr));
  REQUIRE_TRUE(!instance_extensions.empty());

  std::vector<VkExtensionProperties> device_extensions;
  REQUIRE_OK(vkw::EnumerateVector(device_extensions,
                                  inst.InstTable().vkEnumerateDeviceExtensionProperties,
                                  dev.PhysicalDevice(), nullptr));
  REQUIRE_TRUE(!device_extensions.empty());

  std::vector<VkQueueFamilyProperties> queue_families;
  REQUIRE_OK(vkw::EnumerateVector(queue_families,
                                  inst.InstTable().vkGetPhysicalDeviceQueueFamilyProperties,
                                  dev.PhysicalDevice()));
  REQUIRE_TRUE(queue_families.size() == dev.QueueFamilies().size());
}

auto TestGenerateMipmaps() -> void {
  PrintLine("test: mipmap generation");
  REQUIRE_TRUE(vkw::MipLevelCount(1, 1) == 1);
  REQUIRE_TRUE(vkw::MipLevelCount(4, 4) == 3);
  REQUIRE_TRUE(vkw::MipLevelCount(5, 3) == 3);

  vkw::Instance inst;
  vkw::Device dev;
  REQUIRE_OK(inst.Init(vkw::InstanceCreateInfo{.app_name = "vkw_tests"}));
  REQUIRE_OK(dev.Init(inst, vkw::DeviceCreateInfo{}));
  vkw::Allocator allocator;
  REQUIRE_OK(allocator.Init(dev));

  constexpr std::uint32_t kWidth = 4;
  constexpr std::uint32_t kHeight = 4;
  constexpr VkFormat kFormat = VK_FORMAT_R8G8B8A8_UNORM;
  const auto mip_levels = vkw::MipLevelCount(kWidth, kHeight);
  REQUIRE_TRUE(mip_levels == 3);

  const VkImageCreateInfo image_info{
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = kFormat,
      .extent = {.width = kWidth, .height = kHeight, .depth = 1},
      .mipLevels = mip_levels,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_SAMPLED_BIT)
               | static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_TRANSFER_SRC_BIT)
               | static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_TRANSFER_DST_BIT),
      .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
  };
  vkw::Image image = allocator.CreateImage(image_info);
  REQUIRE_TRUE(image.Handle() != VK_NULL_HANDLE);
  REQUIRE_TRUE(image.MipLevels() == mip_levels);
  REQUIRE_TRUE(image.ImageType() == VK_IMAGE_TYPE_2D);
  REQUIRE_TRUE(image.Tiling() == VK_IMAGE_TILING_OPTIMAL);
  REQUIRE_TRUE(image.Samples() == VK_SAMPLE_COUNT_1_BIT);

  std::array<std::uint8_t, kWidth * kHeight * 4> pixels{};
  for (std::size_t i = 0; i < pixels.size(); i += 4) {
    pixels[i + 0] = 80;
    pixels[i + 1] = 120;
    pixels[i + 2] = 200;
    pixels[i + 3] = 255;
  }
  vkw::Uploader uploader;
  REQUIRE_OK(uploader.Init(dev, dev.GraphicsQueue()));
  REQUIRE_OK(uploader.UploadImageData(allocator, image, {.width = kWidth, .height = kHeight},
                                      std::as_bytes(std::span(pixels)), VK_IMAGE_LAYOUT_GENERAL));
  REQUIRE_OK(
      vkw::GenerateMipmaps(dev, uploader, image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL));

  vkw::Buffer readback = allocator.CreateBuffer(vkw::BufferDesc{
      .size = 4,
      .usage = VK_BUFFER_USAGE_2_TRANSFER_DST_BIT,
      .memory_usage = VMA_MEMORY_USAGE_AUTO,
      .flags = static_cast<VmaAllocationCreateFlags>(VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT)
               | static_cast<VmaAllocationCreateFlags>(VMA_ALLOCATION_CREATE_MAPPED_BIT),
  });
  REQUIRE_TRUE(readback.Handle() != VK_NULL_HANDLE);
  REQUIRE_OK(uploader.Record([&](VkCommandBuffer cmd) -> void {
    vkw::CmdImageBarrier(dev, cmd, image.Handle(), VK_IMAGE_ASPECT_COLOR_BIT,
                         VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                         vkw::stage::kAllCommands,
                         vkw::access::kMemoryRead | vkw::access::kMemoryWrite,
                         vkw::stage::kTransfer, vkw::access::kTransferRead, 2, 1, 0, 1);
    const VkBufferImageCopy region{
        .bufferOffset = 0,
        .bufferRowLength = 0,
        .bufferImageHeight = 0,
        .imageSubresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                             .mipLevel = 2,
                             .baseArrayLayer = 0,
                             .layerCount = 1},
        .imageOffset = {0, 0, 0},
        .imageExtent = {.width = 1, .height = 1, .depth = 1},
    };
    vkw::CmdCopyImageToBuffer(dev, cmd, image.Handle(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                              readback.Handle(), region);
  }));
  std::uint64_t upload_value = 0;
  REQUIRE_OK(uploader.Flush(upload_value));
  REQUIRE_TRUE(upload_value > 0);
  REQUIRE_OK(uploader.Wait(upload_value));
  REQUIRE_TRUE(readback.Invalidate());
  const auto *rgba = static_cast<const std::uint8_t *>(readback.Mapped());
  REQUIRE_TRUE(rgba != nullptr);
  REQUIRE_TRUE(rgba[0] >= 79 && rgba[0] <= 81);
  REQUIRE_TRUE(rgba[1] >= 119 && rgba[1] <= 121);
  REQUIRE_TRUE(rgba[2] >= 199 && rgba[2] <= 201);
  REQUIRE_TRUE(rgba[3] >= 254);
}

auto TestSpecializationConstants() -> void {
  PrintLine("test: specialization constants reflection");
  const auto spirv =
      ReadSpirvFile(std::filesystem::path(VKW_TEST_SHADER_DIR) / "spec_constants.vert.spv");
  REQUIRE_TRUE(!spirv.empty());
  vkw::SpirvReflection reflection;
  REQUIRE_TRUE(reflection.AddStage(VK_SHADER_STAGE_VERTEX_BIT, spirv));
  const auto constants = reflection.SpecializationConstants();
  REQUIRE_TRUE(constants.size() == 4);
  REQUIRE_TRUE(constants[0].constant_id == 0);
  REQUIRE_TRUE(constants[1].constant_id == 5);
  REQUIRE_TRUE(constants[2].constant_id == 7);
  REQUIRE_TRUE(constants[3].constant_id == 9);
  REQUIRE_TRUE(reflection.SpecializationConstants(VK_SHADER_STAGE_VERTEX_BIT).size() == 4);
  REQUIRE_TRUE(reflection.SpecializationConstants(VK_SHADER_STAGE_FRAGMENT_BIT).empty());

  const auto find = [&](std::uint32_t constant_id) -> const vkw::ReflectedSpecializationConstant * {
    for (const vkw::ReflectedSpecializationConstant &constant : constants) {
      if (constant.constant_id == constant_id) {
        return &constant;
      }
    }
    return nullptr;
  };

  const auto *enabled = find(0);
  REQUIRE_TRUE(enabled != nullptr);
  REQUIRE_TRUE(enabled->type == vkw::SpecializationConstantType::kBool);
  REQUIRE_TRUE(enabled->data_size == 4);
  REQUIRE_TRUE(enabled->stage_flags == VK_SHADER_STAGE_VERTEX_BIT);
  REQUIRE_TRUE(enabled->default_value != nullptr);
  REQUIRE_TRUE(enabled->name != nullptr && std::strcmp(enabled->name, "kEnabled") == 0);
  std::uint32_t enabled_value = 0;
  std::memcpy(&enabled_value, enabled->default_value, sizeof(enabled_value));
  REQUIRE_TRUE(enabled_value != 0);

  const auto *flags = find(5);
  REQUIRE_TRUE(flags != nullptr);
  REQUIRE_TRUE(flags->type == vkw::SpecializationConstantType::kUint);
  REQUIRE_TRUE(flags->data_size == 4);
  std::uint32_t flags_value = 0;
  std::memcpy(&flags_value, flags->default_value, sizeof(flags_value));
  REQUIRE_TRUE(flags_value == 3);

  const auto *scale = find(7);
  REQUIRE_TRUE(scale != nullptr);
  REQUIRE_TRUE(scale->type == vkw::SpecializationConstantType::kInt);
  REQUIRE_TRUE(scale->data_size == 4);
  std::int32_t scale_value = 0;
  std::memcpy(&scale_value, scale->default_value, sizeof(scale_value));
  REQUIRE_TRUE(scale_value == 2);

  const auto *offset = find(9);
  REQUIRE_TRUE(offset != nullptr);
  REQUIRE_TRUE(offset->type == vkw::SpecializationConstantType::kFloat);
  REQUIRE_TRUE(offset->data_size == 4);
  float offset_value = 0.0F;
  std::memcpy(&offset_value, offset->default_value, sizeof(offset_value));
  REQUIRE_TRUE(offset_value == 0.25F);

  REQUIRE_TRUE(reflection.ValidateSpecialization(VK_SHADER_STAGE_VERTEX_BIT, nullptr));

  const float override_offset = 0.75F;
  const std::array<VkSpecializationMapEntry, 1> entries = {{
      {.constantID = 9, .offset = 0, .size = sizeof(float)},
  }};
  const VkSpecializationInfo info{
      .mapEntryCount = static_cast<std::uint32_t>(entries.size()),
      .pMapEntries = entries.data(),
      .dataSize = sizeof(override_offset),
      .pData = &override_offset,
  };
  REQUIRE_TRUE(reflection.ValidateSpecialization(VK_SHADER_STAGE_VERTEX_BIT, &info));

  const VkSpecializationMapEntry wrong_size{
      .constantID = 9,
      .offset = 0,
      .size = 2,
  };
  REQUIRE_TRUE(!reflection.ValidateSpecialization(VK_SHADER_STAGE_VERTEX_BIT,
                                                  std::span(&wrong_size, 1),
                                                  std::as_bytes(std::span(&override_offset, 1))));

  const std::uint32_t unknown_value = 1;
  const VkSpecializationMapEntry unknown_constant{
      .constantID = 42,
      .offset = 0,
      .size = 4,
  };
  REQUIRE_TRUE(!reflection.ValidateSpecialization(VK_SHADER_STAGE_VERTEX_BIT,
                                                  std::span(&unknown_constant, 1),
                                                  std::as_bytes(std::span(&unknown_value, 1))));
}

auto TestMultipleDevices() -> void {
  PrintLine("test: multiple independent devices");

  vkw::Instance inst_a;
  vkw::Instance inst_b;
  REQUIRE_OK(inst_a.Init(vkw::InstanceCreateInfo{.app_name = "vkw_tests_a"}));
  REQUIRE_OK(inst_b.Init(vkw::InstanceCreateInfo{.app_name = "vkw_tests_b"}));

  vkw::Device dev_a;
  vkw::Device dev_b;
  REQUIRE_OK(dev_a.Init(inst_a, vkw::DeviceCreateInfo{}));
  REQUIRE_OK(dev_b.Init(inst_b, vkw::DeviceCreateInfo{}));
  REQUIRE_TRUE(dev_a.Handle() != VK_NULL_HANDLE);
  REQUIRE_TRUE(dev_b.Handle() != VK_NULL_HANDLE);
  REQUIRE_TRUE(dev_a.Handle() != dev_b.Handle());

  vkw::Allocator allocator_a;
  vkw::Allocator allocator_b;
  REQUIRE_OK(allocator_a.Init(dev_a));
  REQUIRE_OK(allocator_b.Init(dev_b));

  const auto make_buffer = [](vkw::Allocator &allocator) -> vkw::Buffer {
    return allocator.CreateBuffer(vkw::BufferDesc{
        .size = 64,
        .usage = VK_BUFFER_USAGE_2_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_2_TRANSFER_DST_BIT,
        .memory_usage = VMA_MEMORY_USAGE_AUTO,
    });
  };
  vkw::Buffer buffer_a = make_buffer(allocator_a);
  vkw::Buffer buffer_b = make_buffer(allocator_b);
  REQUIRE_TRUE(buffer_a.Handle() != VK_NULL_HANDLE);
  REQUIRE_TRUE(buffer_b.Handle() != VK_NULL_HANDLE);

  vkw::CommandPool pool_a;
  vkw::CommandPool pool_b;
  REQUIRE_OK(pool_a.Init(dev_a, dev_a.GraphicsQueue().family_index));
  REQUIRE_OK(pool_b.Init(dev_b, dev_b.GraphicsQueue().family_index));

  const VkCommandBuffer cmd_a = pool_a.Allocate();
  const VkCommandBuffer cmd_b = pool_b.Allocate();
  REQUIRE_TRUE(cmd_a != VK_NULL_HANDLE);
  REQUIRE_TRUE(cmd_b != VK_NULL_HANDLE);

  const VkCommandBufferBeginInfo begin_info{
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
  };
  REQUIRE_TRUE(dev_a->vkBeginCommandBuffer(cmd_a, &begin_info) == VK_SUCCESS);
  REQUIRE_TRUE(dev_b->vkBeginCommandBuffer(cmd_b, &begin_info) == VK_SUCCESS);
  vkw::CmdMemoryBarrier(dev_a, cmd_a, vkw::stage::kTransfer, vkw::access::kTransferWrite,
                        vkw::stage::kHost, vkw::access::kHostRead);
  vkw::CmdMemoryBarrier(dev_b, cmd_b, vkw::stage::kTransfer, vkw::access::kTransferWrite,
                        vkw::stage::kHost, vkw::access::kHostRead);
  REQUIRE_TRUE(dev_a->vkEndCommandBuffer(cmd_a) == VK_SUCCESS);
  REQUIRE_TRUE(dev_b->vkEndCommandBuffer(cmd_b) == VK_SUCCESS);
  REQUIRE_OK(SubmitAndWait(dev_a, cmd_a));
  REQUIRE_OK(SubmitAndWait(dev_b, cmd_b));

  // Shut down device A and its resources while device B stays usable.
  buffer_a = vkw::Buffer{};
  pool_a.Shutdown();
  allocator_a.Shutdown();
  dev_a.Shutdown();
  REQUIRE_TRUE(dev_a.Handle() == VK_NULL_HANDLE);

  const VkCommandBuffer cmd_b2 = pool_b.Allocate();
  REQUIRE_TRUE(cmd_b2 != VK_NULL_HANDLE);
  REQUIRE_TRUE(dev_b->vkBeginCommandBuffer(cmd_b2, &begin_info) == VK_SUCCESS);
  vkw::CmdMemoryBarrier(dev_b, cmd_b2, vkw::stage::kTransfer, vkw::access::kTransferWrite,
                        vkw::stage::kHost, vkw::access::kHostRead);
  REQUIRE_TRUE(dev_b->vkEndCommandBuffer(cmd_b2) == VK_SUCCESS);
  REQUIRE_OK(SubmitAndWait(dev_b, cmd_b2));
  dev_b->vkDeviceWaitIdle(dev_b.Handle());
}

}  // namespace

auto main() -> int {
  PrintLine("vkwrap tests (shaders: {})", VKW_TEST_SHADER_DIR);
  TestComputeBda();
  TestOffscreenGraphics();
  TestVertexInputModes();
  TestQueueSubmit();
  TestFrameSync();
  TestDeviceQueueSelection();
  TestMultipleDevices();
  TestEnumerateVector();
  TestGenerateMipmaps();
  TestSpecializationConstants();
  if (g_failures != 0) {
    PrintError("{} check(s) failed", g_failures);
    return 1;
  }
  PrintLine("all vkwrap tests passed");
  return 0;
}
