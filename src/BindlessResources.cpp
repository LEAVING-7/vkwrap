#include "vkw/BindlessResources.hpp"

#include <array>
#include <span>

#include "Internal/DebugUtils.hpp"
#include "vkw/Commands.hpp"
#include "vkw/Common.hpp"

namespace vkw {
using detail::ReportError;
using detail::ReportWarning;

namespace {

constexpr VkDescriptorBindingFlags kBindingFlags =
    VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT | VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT
    | VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT;

}  // namespace

BindlessResources::~BindlessResources() { Shutdown(); }

auto BindlessResources::Init(const Device &device, Allocator &allocator, Uploader &uploader)
    -> bool {
  Shutdown();
  device_ = &device;
  sampled_.Init(kMaxSampledImages);
  samplers_.Init(kMaxSamplers);
  storage_images_.Init(kMaxStorageImages);
  storage_buffers_.Init(kMaxStorageBuffers);
  sampled_cubes_.Init(kMaxSampledCubes);

  // Slot-0 dummy sampled image: 1x1 opaque white, uploaded through the
  // uploader (records are flushed/waited below together with parking).
  dummy_image_ = allocator.CreateImage(
      MakeImageCreateInfo2D(VK_FORMAT_R8G8B8A8_UNORM, {1, 1},
                            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT));
  dummy_image_view_ = allocator.CreateImageView(MakeImageViewCreateInfo2D(
      dummy_image_.Handle(), VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT));
  const VkSamplerCreateInfo dummy_sampler_info{
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .magFilter = VK_FILTER_LINEAR,
      .minFilter = VK_FILTER_LINEAR,
      .mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR,
      .addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
      .addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
      .addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT,
  };
  dummy_sampler_ = allocator.CreateSampler(dummy_sampler_info);
  const VkSamplerCreateInfo dummy_nearest_info{
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .magFilter = VK_FILTER_NEAREST,
      .minFilter = VK_FILTER_NEAREST,
      .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
      .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
  };
  dummy_nearest_sampler_ = allocator.CreateSampler(dummy_nearest_info);

  // Slot-0 dummy storage image (contents never read by current shaders).
  dummy_storage_image_ = allocator.CreateImage(
      MakeImageCreateInfo2D(VK_FORMAT_R16G16B16A16_SFLOAT, {1, 1},
                            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT));
  dummy_storage_view_ = allocator.CreateImageView(MakeImageViewCreateInfo2D(
      dummy_storage_image_.Handle(), VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT));

  // Slot-0 dummy cubemap (6 layers of 1x1) for cube sampled image arrays.
  const VkImageCreateInfo cube_info{
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R16G16B16A16_SFLOAT,
      .extent = {1, 1, 1},
      .mipLevels = 1,
      .arrayLayers = 6,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_SAMPLED_BIT,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
  };
  dummy_cube_image_ = allocator.CreateImage(cube_info);
  const VkImageViewCreateInfo cube_view_info{
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = dummy_cube_image_.Handle(),
      .viewType = VK_IMAGE_VIEW_TYPE_CUBE,
      .format = VK_FORMAT_R16G16B16A16_SFLOAT,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 6},
  };
  dummy_cube_view_ = allocator.CreateImageView(cube_view_info);

  // Slot-0 dummy storage buffer (zeroed).
  dummy_storage_buffer_ =
      allocator.CreateBuffer(HostBufferDesc(16, VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT));
  if (!dummy_image_ || !dummy_image_view_ || !dummy_sampler_ || !dummy_nearest_sampler_
      || !dummy_storage_image_ || !dummy_storage_view_ || !dummy_cube_image_ || !dummy_cube_view_
      || !dummy_storage_buffer_) {
    ReportError(device, "failed to create bindless dummy resources");
    Shutdown();
    return false;
  }
  const std::array<std::byte, 16> zeros{};
  if (!dummy_storage_buffer_.Write(std::span<const std::byte>(zeros.data(), zeros.size()))) {
    ReportError(device, "failed to initialize bindless dummy storage buffer");
    Shutdown();
    return false;
  }
  const std::array<std::byte, 4> white{std::byte{255}, std::byte{255}, std::byte{255},
                                       std::byte{255}};
  std::uint64_t value = 0;
  if (uploader.UploadImageData(allocator, dummy_image_, {1, 1}, white, VK_IMAGE_LAYOUT_GENERAL)
          != VK_SUCCESS
      || uploader.Record([this](VkCommandBuffer cmd) {
           CmdInitImageGeneral(*device_, cmd, dummy_storage_image_.Handle());
           CmdInitImageGeneral(*device_, cmd, dummy_cube_image_.Handle(),
                               VK_IMAGE_ASPECT_COLOR_BIT);
         }) != VK_SUCCESS
      || uploader.Flush(value) != VK_SUCCESS || uploader.Wait(value) != VK_SUCCESS) {
    ReportError(device, "failed to upload bindless dummy resources");
    Shutdown();
    return false;
  }

  const std::array<VkDescriptorSetLayoutBinding, 5> bindings = {{
      VkDescriptorSetLayoutBinding{
          .binding = 0,
          .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
          .descriptorCount = kMaxSampledImages,
          .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
      },
      VkDescriptorSetLayoutBinding{
          .binding = 1,
          .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
          .descriptorCount = kMaxStorageImages,
          .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT,
      },
      VkDescriptorSetLayoutBinding{
          .binding = 2,
          .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
          .descriptorCount = kMaxStorageBuffers,
          .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT,
      },
      VkDescriptorSetLayoutBinding{
          .binding = 3,
          .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,
          .descriptorCount = kMaxSamplers,
          .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
      },
      VkDescriptorSetLayoutBinding{
          .binding = 4,
          .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
          .descriptorCount = kMaxSampledCubes,
          .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
      },
  }};
  const std::array<VkDescriptorBindingFlags, 5> binding_flags = {
      {kBindingFlags, kBindingFlags, kBindingFlags, kBindingFlags, kBindingFlags}};
  if (layout_.Init(device, bindings, VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
                   binding_flags)
      != VK_SUCCESS) {
    Shutdown();
    return false;
  }
  const std::array<VkDescriptorPoolSize, 5> pool_sizes = {{
      VkDescriptorPoolSize{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, kMaxSampledImages},
      VkDescriptorPoolSize{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, kMaxStorageImages},
      VkDescriptorPoolSize{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kMaxStorageBuffers},
      VkDescriptorPoolSize{VK_DESCRIPTOR_TYPE_SAMPLER, kMaxSamplers},
      VkDescriptorPoolSize{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, kMaxSampledCubes},
  }};
  if (pool_.Init(device, pool_sizes, 1, VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT)
      != VK_SUCCESS) {
    Shutdown();
    return false;
  }
  set_ = pool_.Allocate(layout_);
  if (!set_ || !WriteSampled(0, dummy_image_view_.Handle())
      || !WriteSampler(0, dummy_sampler_.Handle())
      || !WriteStorageImage(0, dummy_storage_view_.Handle())
      || !WriteSampledCube(0, dummy_cube_view_.Handle())
      || !WriteStorageBuffer(0, dummy_storage_buffer_.Handle(), 0, VK_WHOLE_SIZE)) {
    ReportError(device, "failed to allocate bindless descriptor set");
    Shutdown();
    return false;
  }
  return true;
}

void BindlessResources::Shutdown() {
  set_.Reset();
  pool_.Reset();
  layout_.Reset();
  dummy_storage_buffer_.Reset();
  dummy_cube_view_.Reset();
  dummy_cube_image_.Reset();
  dummy_storage_view_.Reset();
  dummy_storage_image_.Reset();
  dummy_sampler_.Reset();
  dummy_nearest_sampler_.Reset();
  dummy_image_view_.Reset();
  dummy_image_.Reset();
  device_ = nullptr;
  sampled_.Reset();
  samplers_.Reset();
  storage_images_.Reset();
  storage_buffers_.Reset();
  sampled_cubes_.Reset();
}

void BindlessResources::Clear() {
  if (!set_) {
    return;
  }
  // Restore the dummy descriptor on every previously issued slot, then let
  // each pool invalidate its generations (whole-table destruction).
  for (std::uint32_t index = 1; index < sampled_.HighWaterMark(); ++index) {
    WriteSampled(index, dummy_image_view_.Handle());
  }
  for (std::uint32_t index = 1; index < samplers_.HighWaterMark(); ++index) {
    WriteSampler(index, dummy_sampler_.Handle());
  }
  for (std::uint32_t index = 1; index < storage_images_.HighWaterMark(); ++index) {
    WriteStorageImage(index, dummy_storage_view_.Handle());
  }
  for (std::uint32_t index = 1; index < storage_buffers_.HighWaterMark(); ++index) {
    WriteStorageBuffer(index, dummy_storage_buffer_.Handle(), 0, VK_WHOLE_SIZE);
  }
  for (std::uint32_t index = 1; index < sampled_cubes_.HighWaterMark(); ++index) {
    WriteSampledCube(index, dummy_cube_view_.Handle());
  }
  sampled_.Clear();
  samplers_.Clear();
  storage_images_.Clear();
  storage_buffers_.Clear();
  sampled_cubes_.Clear();
}

auto BindlessResources::RegisterSampled(VkImageView view) -> SampledHandle {
  if (!set_ || view == VK_NULL_HANDLE) {
    return {};
  }
  const SampledHandle handle = sampled_.Acquire();
  if (!handle || !WriteSampled(handle.index, view)) {
    if (handle) {
      static_cast<void>(sampled_.Release(handle));
    }
    return {};
  }
  return handle;
}

auto BindlessResources::RegisterSampledCube(VkImageView view) -> SampledCubeHandle {
  if (!set_ || view == VK_NULL_HANDLE) {
    return {};
  }
  const SampledCubeHandle handle = sampled_cubes_.Acquire();
  if (!handle || !WriteSampledCube(handle.index, view)) {
    if (handle) {
      static_cast<void>(sampled_cubes_.Release(handle));
    }
    return {};
  }
  return handle;
}

auto BindlessResources::RegisterSampler(VkSampler sampler) -> SamplerHandle {
  if (!set_ || sampler == VK_NULL_HANDLE) {
    return {};
  }
  const SamplerHandle handle = samplers_.Acquire();
  if (!handle || !WriteSampler(handle.index, sampler)) {
    if (handle) {
      static_cast<void>(samplers_.Release(handle));
    }
    return {};
  }
  return handle;
}

auto BindlessResources::RegisterStorageImage(VkImageView view) -> StorageImageHandle {
  if (!set_ || view == VK_NULL_HANDLE) {
    return {};
  }
  const StorageImageHandle handle = storage_images_.Acquire();
  if (!handle || !WriteStorageImage(handle.index, view)) {
    if (handle) {
      static_cast<void>(storage_images_.Release(handle));
    }
    return {};
  }
  return handle;
}

auto BindlessResources::RegisterStorageBuffer(VkBuffer buffer, VkDeviceSize offset,
                                              VkDeviceSize size) -> StorageBufferHandle {
  if (!set_ || buffer == VK_NULL_HANDLE) {
    return {};
  }
  const StorageBufferHandle handle = storage_buffers_.Acquire();
  if (!handle || !WriteStorageBuffer(handle.index, buffer, offset, size)) {
    if (handle) {
      static_cast<void>(storage_buffers_.Release(handle));
    }
    return {};
  }
  return handle;
}

auto BindlessResources::UnregisterSampled(SampledHandle handle) -> bool {
  if (!sampled_.Release(handle)) {
    return false;
  }
  WriteSampled(handle.index, dummy_image_view_.Handle());
  return true;
}

auto BindlessResources::UnregisterSampledCube(SampledCubeHandle handle) -> bool {
  if (!sampled_cubes_.Release(handle)) {
    return false;
  }
  WriteSampledCube(handle.index, dummy_cube_view_.Handle());
  return true;
}

auto BindlessResources::UnregisterSampler(SamplerHandle handle) -> bool {
  if (!samplers_.Release(handle)) {
    return false;
  }
  WriteSampler(handle.index, dummy_sampler_.Handle());
  return true;
}

auto BindlessResources::UnregisterStorageImage(StorageImageHandle handle) -> bool {
  if (!storage_images_.Release(handle)) {
    return false;
  }
  WriteStorageImage(handle.index, dummy_storage_view_.Handle());
  return true;
}

auto BindlessResources::UnregisterStorageBuffer(StorageBufferHandle handle) -> bool {
  if (!storage_buffers_.Release(handle)) {
    return false;
  }
  WriteStorageBuffer(handle.index, dummy_storage_buffer_.Handle(), 0, VK_WHOLE_SIZE);
  return true;
}

auto BindlessResources::ValidateSampled(SampledHandle handle) const -> bool {
  return sampled_.Validate(handle);
}

auto BindlessResources::ValidateSampledCube(SampledCubeHandle handle) const -> bool {
  return sampled_cubes_.Validate(handle);
}

auto BindlessResources::ValidateSampler(SamplerHandle handle) const -> bool {
  return samplers_.Validate(handle);
}

auto BindlessResources::ValidateStorageImage(StorageImageHandle handle) const -> bool {
  return storage_images_.Validate(handle);
}

auto BindlessResources::ValidateStorageBuffer(StorageBufferHandle handle) const -> bool {
  return storage_buffers_.Validate(handle);
}

auto BindlessResources::WriteSampled(std::uint32_t index, VkImageView view) -> bool {
  if (!set_ || index >= kMaxSampledImages || view == VK_NULL_HANDLE) {
    return false;
  }
  const VkDescriptorImageInfo info{.imageView = view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL};
  const VkWriteDescriptorSet write{
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = set_.Handle(),
      .dstBinding = 0,
      .dstArrayElement = index,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      .pImageInfo = &info,
  };
  set_.Update(std::span(&write, 1));
  return true;
}

auto BindlessResources::WriteSampledCube(std::uint32_t index, VkImageView view) -> bool {
  if (!set_ || index >= kMaxSampledCubes || view == VK_NULL_HANDLE) {
    return false;
  }
  const VkDescriptorImageInfo info{.imageView = view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL};
  const VkWriteDescriptorSet write{
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = set_.Handle(),
      .dstBinding = 4,
      .dstArrayElement = index,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      .pImageInfo = &info,
  };
  set_.Update(std::span(&write, 1));
  return true;
}

auto BindlessResources::WriteSampler(std::uint32_t index, VkSampler sampler) -> bool {
  if (!set_ || index >= kMaxSamplers || sampler == VK_NULL_HANDLE) {
    return false;
  }
  const VkDescriptorImageInfo info{.sampler = sampler};
  const VkWriteDescriptorSet write{
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = set_.Handle(),
      .dstBinding = 3,
      .dstArrayElement = index,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,
      .pImageInfo = &info,
  };
  set_.Update(std::span(&write, 1));
  return true;
}

auto BindlessResources::WriteStorageImage(std::uint32_t index, VkImageView view) -> bool {
  if (!set_ || index >= kMaxStorageImages || view == VK_NULL_HANDLE) {
    return false;
  }
  const VkDescriptorImageInfo info{.imageView = view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL};
  const VkWriteDescriptorSet write{
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = set_.Handle(),
      .dstBinding = 1,
      .dstArrayElement = index,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      .pImageInfo = &info,
  };
  set_.Update(std::span(&write, 1));
  return true;
}

auto BindlessResources::WriteStorageBuffer(std::uint32_t index, VkBuffer buffer,
                                           VkDeviceSize offset, VkDeviceSize size) -> bool {
  if (!set_ || index >= kMaxStorageBuffers || buffer == VK_NULL_HANDLE) {
    return false;
  }
  const VkDescriptorBufferInfo info{buffer, offset, size};
  const VkWriteDescriptorSet write{
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = set_.Handle(),
      .dstBinding = 2,
      .dstArrayElement = index,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .pBufferInfo = &info,
  };
  set_.Update(std::span(&write, 1));
  return true;
}

}  // namespace vkw
