#include "vkw/Allocator.hpp"

#include <algorithm>
#include <bit>
#include <format>
#include <utility>
#include <vector>

#include "vkw/Assert.hpp"
#include "vkw/Commands.hpp"
#include "vkw/Context.hpp"
#include "vkw/DebugUtils.hpp"

namespace vkw {

Allocator::~Allocator() { Shutdown(); }

auto Allocator::Init(const Context &context) -> VkResult {
  VKW_ASSERT(allocator_ == nullptr);
  VmaAllocatorCreateInfo info{};
  info.flags = static_cast<VmaAllocatorCreateFlags>(VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT)
               | static_cast<VmaAllocatorCreateFlags>(VMA_ALLOCATOR_CREATE_KHR_MAINTENANCE4_BIT)
               | static_cast<VmaAllocatorCreateFlags>(VMA_ALLOCATOR_CREATE_KHR_MAINTENANCE5_BIT);
  info.physicalDevice = context.PhysicalDevice();
  info.device = context.Device();
  info.instance = context.Instance();
  info.vulkanApiVersion = context.ApiVersion();
  const VmaVulkanFunctions functions{
      .vkGetInstanceProcAddr = vkGetInstanceProcAddr,
      .vkGetDeviceProcAddr = vkGetDeviceProcAddr,
  };
  info.pVulkanFunctions = &functions;
  const VkResult result = vmaCreateAllocator(&info, &allocator_);
  if (result != VK_SUCCESS) {
    allocator_ = nullptr;
    ReportError("vmaCreateAllocator failed ({})", VkResultName(result));
    return result;
  }
  device_ = context.Device();
  physical_device_ = context.PhysicalDevice();
  host_image_copy_ = context.HostImageCopySupported();
  host_copy_dst_layouts_.clear();
  host_copy_identical_memory_types_ = false;
  memory_properties_ = {};
  vkGetPhysicalDeviceMemoryProperties(physical_device_, &memory_properties_);

  if (host_image_copy_) {
    // Query the layouts that vkCopyMemoryToImage accepts as a destination.
    VkPhysicalDeviceHostImageCopyProperties host_properties{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_IMAGE_COPY_PROPERTIES,
    };
    VkPhysicalDeviceProperties2 properties2{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
        .pNext = &host_properties,
    };
    vkGetPhysicalDeviceProperties2(physical_device_, &properties2);
    std::vector<VkImageLayout> layouts(host_properties.copyDstLayoutCount);
    if (host_properties.copyDstLayoutCount > 0) {
      host_properties.copySrcLayoutCount = 0;
      host_properties.pCopySrcLayouts = nullptr;
      host_properties.pCopyDstLayouts = layouts.data();
      vkGetPhysicalDeviceProperties2(physical_device_, &properties2);
    }
    host_copy_dst_layouts_ = std::move(layouts);
    host_copy_identical_memory_types_ = host_properties.identicalMemoryTypeRequirements == VK_TRUE;
  }
  return VK_SUCCESS;
}

void Allocator::Shutdown() {
  if (allocator_ != nullptr) {
    vmaDestroyAllocator(allocator_);
    allocator_ = nullptr;
  }
  device_ = VK_NULL_HANDLE;
  physical_device_ = VK_NULL_HANDLE;
  memory_properties_ = {};
  host_copy_dst_layouts_.clear();
  host_image_copy_ = false;
  host_copy_identical_memory_types_ = false;
}

auto Allocator::SupportsHostImageCopyLayout(VkImageLayout layout) const -> bool {
  return std::find(host_copy_dst_layouts_.begin(), host_copy_dst_layouts_.end(), layout)
         != host_copy_dst_layouts_.end();
}

auto Allocator::ShouldEnableHostImageCopy(const VkImageCreateInfo &info) const -> bool {
  if (!host_image_copy_) {
    return false;
  }
  if ((info.usage & static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_HOST_TRANSFER_BIT)) != 0) {
    return true;
  }
  if ((info.flags & VK_IMAGE_CREATE_EXTENDED_USAGE_BIT) != 0) {
    return false;
  }
  // Only sampled / transfer images: host-copying device-written
  // (storage/attachment) images is avoided (some drivers stall on it).
  const VkImageUsageFlags excluded =
      static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_STORAGE_BIT)
      | static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)
      | static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)
      | static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT);
  if ((info.usage & excluded) != 0) {
    return false;
  }

  VkFormatProperties3 format_properties3{.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3};
  VkFormatProperties2 format_properties2{
      .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
      .pNext = &format_properties3,
  };
  vkGetPhysicalDeviceFormatProperties2(physical_device_, info.format, &format_properties2);
  const VkFormatFeatureFlags2 features = info.tiling == VK_IMAGE_TILING_LINEAR
                                             ? format_properties3.linearTilingFeatures
                                             : format_properties3.optimalTilingFeatures;
  if ((features & VK_FORMAT_FEATURE_2_HOST_IMAGE_TRANSFER_BIT) == 0) {
    return false;
  }
  if (host_copy_identical_memory_types_) {
    return true;
  }

  // Adding HOST_TRANSFER must not drop any device-local heap the plain image
  // could have used (on e.g. NVIDIA without Resizable BAR host-visible memory
  // may only cover a small BAR window).
  const auto count_device_local_heaps =
      [this](const VkImageCreateInfo &candidate) -> std::uint32_t {
    const VkDeviceImageMemoryRequirements requirement_info{
        .sType = VK_STRUCTURE_TYPE_DEVICE_IMAGE_MEMORY_REQUIREMENTS,
        .pCreateInfo = &candidate,
    };
    VkMemoryRequirements2 requirements{.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2};
    vkGetDeviceImageMemoryRequirements(device_, &requirement_info, &requirements);
    std::uint32_t heaps = 0;
    for (std::uint32_t i = 0; i < memory_properties_.memoryTypeCount; ++i) {
      const std::uint32_t heap_index = memory_properties_.memoryTypes[i].heapIndex;
      const bool allowed = (requirements.memoryRequirements.memoryTypeBits & (1U << i)) != 0;
      const bool device_local =
          (memory_properties_.memoryHeaps[heap_index].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0;
      if (allowed && device_local) {
        heaps |= 1U << heap_index;
      }
    }
    return heaps;
  };
  VkImageCreateInfo with_host_transfer = info;
  with_host_transfer.usage |= static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_HOST_TRANSFER_BIT);
  const std::uint32_t plain_heaps = count_device_local_heaps(info);
  const std::uint32_t host_heaps = count_device_local_heaps(with_host_transfer);
  return (plain_heaps & ~host_heaps) == 0;
}

auto Allocator::CreateBuffer(const BufferDesc &desc) -> Buffer {
  VKW_ASSERT(allocator_ != nullptr);
  VKW_ASSERT(desc.size > 0);
  VKW_ASSERT(desc.sharing_mode != VK_SHARING_MODE_CONCURRENT || !desc.queue_families.empty());
  const bool wants_address =
      (desc.usage & static_cast<VkBufferUsageFlags2>(VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT))
      != 0;
  const VkBufferUsageFlags2CreateInfo usage_info{
      .sType = VK_STRUCTURE_TYPE_BUFFER_USAGE_FLAGS_2_CREATE_INFO,
      .usage = desc.usage,
  };
  const bool concurrent = desc.sharing_mode == VK_SHARING_MODE_CONCURRENT;
  const VkBufferCreateInfo info{
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .pNext = &usage_info,
      .size = desc.size,
      .sharingMode = desc.sharing_mode,
      .queueFamilyIndexCount =
          concurrent ? static_cast<std::uint32_t>(desc.queue_families.size()) : 0,
      .pQueueFamilyIndices = concurrent ? desc.queue_families.data() : nullptr,
  };
  VmaAllocationCreateInfo alloc_info{};
  alloc_info.flags = desc.flags;
  alloc_info.usage = desc.memory_usage;
  VkBuffer buffer = VK_NULL_HANDLE;
  VmaAllocation allocation = nullptr;
  VmaAllocationInfo out{};
  const VkResult result =
      desc.alignment > 1
          ? vmaCreateBufferWithAlignment(allocator_, &info, &alloc_info, desc.alignment, &buffer,
                                         &allocation, &out)
          : vmaCreateBuffer(allocator_, &info, &alloc_info, &buffer, &allocation, &out);
  if (result != VK_SUCCESS) {
    ReportError("vmaCreateBuffer failed ({})", VkResultName(result));
    return Buffer{};
  }
  VkDeviceAddress address = 0;
  if (wants_address) {
    const VkBufferDeviceAddressInfo address_info{
        .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
        .buffer = buffer,
    };
    address = vkGetBufferDeviceAddress(device_, &address_info);
  }
  return Buffer(allocator_, buffer, allocation, desc.size, address, out.pMappedData);
}

auto Allocator::CreateImage(const VkImageCreateInfo &info) -> Image {
  VKW_ASSERT(allocator_ != nullptr);
  VkImageCreateInfo create_info = info;
  if (ShouldEnableHostImageCopy(info)) {
    create_info.usage |= static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_HOST_TRANSFER_BIT);
  }
  const VmaAllocationCreateInfo alloc_info{.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
  VkImage image = VK_NULL_HANDLE;
  VmaAllocation allocation = nullptr;
  if (const VkResult result =
          vmaCreateImage(allocator_, &create_info, &alloc_info, &image, &allocation, nullptr);
      result != VK_SUCCESS) {
    ReportError("vmaCreateImage failed ({})", VkResultName(result));
    return Image{};
  }
  return Image(allocator_, image, allocation, create_info.format, create_info.extent,
               create_info.imageType, create_info.tiling, create_info.samples,
               create_info.mipLevels, create_info.arrayLayers, create_info.usage);
}

auto Allocator::CreateImageView(const VkImageViewCreateInfo &info) -> ImageView {
  VKW_ASSERT(device_ != VK_NULL_HANDLE);
  VkImageView view = VK_NULL_HANDLE;
  VKW_ASSERT(vkCreateImageView(device_, &info, nullptr, &view) == VK_SUCCESS);
  return ImageView(device_, view);
}

auto Allocator::CreateSampler(const VkSamplerCreateInfo &info) -> Sampler {
  VKW_ASSERT(device_ != VK_NULL_HANDLE);
  VkSampler sampler = VK_NULL_HANDLE;
  VKW_ASSERT(vkCreateSampler(device_, &info, nullptr, &sampler) == VK_SUCCESS);
  return Sampler(device_, sampler);
}

auto UploadBuffer(const Context &context, Allocator &allocator, VkBufferUsageFlags2 usage,
                  std::span<const std::byte> data) -> Buffer {
  VKW_ASSERT(!data.empty());
  Buffer staging = allocator.CreateBuffer(BufferDesc{
      .size = data.size(),
      .usage = VK_BUFFER_USAGE_2_TRANSFER_SRC_BIT,
      .memory_usage = VMA_MEMORY_USAGE_AUTO,
      .flags = static_cast<VmaAllocationCreateFlags>(
                   VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT)
               | static_cast<VmaAllocationCreateFlags>(VMA_ALLOCATION_CREATE_MAPPED_BIT),
  });
  if (staging.Handle() == VK_NULL_HANDLE) {
    return Buffer{};
  }
  VKW_ASSERT(staging.Write(data.data(), data.size()));
  Buffer buffer = allocator.CreateBuffer(BufferDesc{
      .size = data.size(),
      .usage = usage | static_cast<VkBufferUsageFlags2>(VK_BUFFER_USAGE_2_TRANSFER_DST_BIT),
  });
  if (buffer.Handle() == VK_NULL_HANDLE) {
    return Buffer{};
  }
  const VkResult result = ImmediateSubmit(context, [&](VkCommandBuffer cmd) -> void {
    CmdCopyBuffer(cmd, staging.Handle(), buffer.Handle(), data.size());
  });
  if (result != VK_SUCCESS) {
    return Buffer{};
  }
  return buffer;
}

auto UploadImageData(const Context &context, Allocator &allocator, VkImage image, VkExtent2D extent,
                     std::span<const std::byte> data, VkImageLayout final_layout) -> VkResult {
  VKW_ASSERT(image != VK_NULL_HANDLE);
  VKW_ASSERT(!data.empty());

  // Staging buffer + copy command through ImmediateSubmit (synchronized).
  Buffer staging = allocator.CreateBuffer(BufferDesc{
      .size = data.size(),
      .usage = VK_BUFFER_USAGE_2_TRANSFER_SRC_BIT,
      .memory_usage = VMA_MEMORY_USAGE_AUTO,
      .flags = static_cast<VmaAllocationCreateFlags>(
                   VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT)
               | static_cast<VmaAllocationCreateFlags>(VMA_ALLOCATION_CREATE_MAPPED_BIT),
  });
  if (staging.Handle() == VK_NULL_HANDLE) {
    return VK_ERROR_OUT_OF_DEVICE_MEMORY;
  }
  VKW_ASSERT(staging.Write(data.data(), data.size()));
  return ImmediateSubmit(context, [&](VkCommandBuffer cmd) -> void {
    CmdImageBarrier(cmd, image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, stage::kTopOfPipe, access::kNone,
                    stage::kTransfer, access::kTransferWrite, 0, 1, 0, 1);
    const VkBufferImageCopy region{
        .bufferOffset = 0,
        .bufferRowLength = 0,
        .bufferImageHeight = 0,
        .imageSubresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                             .mipLevel = 0,
                             .baseArrayLayer = 0,
                             .layerCount = 1},
        .imageOffset = {0, 0, 0},
        .imageExtent = {.width = extent.width, .height = extent.height, .depth = 1},
    };
    CmdCopyBufferToImage(cmd, staging.Handle(), image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                         region);
    CmdImageBarrier(cmd, image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    final_layout, stage::kTransfer, access::kTransferWrite,
                    stage::kAllGraphics | stage::kComputeShader | stage::kTransfer,
                    access::kMemoryRead | access::kMemoryWrite, 0, 1, 0, 1);
  });
}

auto UploadImageData(const Context &context, Allocator &allocator, const Image &image,
                     VkExtent2D extent, std::span<const std::byte> data, VkImageLayout final_layout)
    -> VkResult {
  return UploadImageData(context, allocator, image.Handle(), extent, data, final_layout);
}

auto UploadImageDataHostCopy(const Context &context, Allocator &allocator, VkImage image,
                             VkExtent2D extent, std::span<const std::byte> data,
                             VkImageLayout final_layout) -> VkResult {
  VKW_ASSERT(image != VK_NULL_HANDLE);
  VKW_ASSERT(!data.empty());
  const VkDevice device = context.Device();

  const bool supported = context.HostImageCopySupported() && allocator.HostImageCopyEnabled()
                         && allocator.SupportsHostImageCopyLayout(final_layout)
                         && vkTransitionImageLayout != nullptr && vkCopyMemoryToImage != nullptr;
  if (!supported) {
    ReportError("host image copy is not available for this image/layout");
    return VK_ERROR_FEATURE_NOT_PRESENT;
  }

  const VkHostImageLayoutTransitionInfo transition{
      .sType = VK_STRUCTURE_TYPE_HOST_IMAGE_LAYOUT_TRANSITION_INFO,
      .image = image,
      .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .newLayout = final_layout,
      .subresourceRange = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                           .baseMipLevel = 0,
                           .levelCount = 1,
                           .baseArrayLayer = 0,
                           .layerCount = 1},
  };
  if (const VkResult result = vkTransitionImageLayout(device, 1, &transition);
      result != VK_SUCCESS) {
    ReportError("vkTransitionImageLayout failed ({})", VkResultName(result));
    return result;
  }
  const VkMemoryToImageCopy region{
      .sType = VK_STRUCTURE_TYPE_MEMORY_TO_IMAGE_COPY,
      .pHostPointer = data.data(),
      .memoryRowLength = 0,
      .memoryImageHeight = 0,
      .imageSubresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                           .mipLevel = 0,
                           .baseArrayLayer = 0,
                           .layerCount = 1},
      .imageOffset = {0, 0, 0},
      .imageExtent = {.width = extent.width, .height = extent.height, .depth = 1},
  };
  const VkCopyMemoryToImageInfo copy_info{
      .sType = VK_STRUCTURE_TYPE_COPY_MEMORY_TO_IMAGE_INFO,
      .dstImage = image,
      .dstImageLayout = final_layout,
      .regionCount = 1,
      .pRegions = &region,
  };
  const VkResult result = vkCopyMemoryToImage(device, &copy_info);
  if (result != VK_SUCCESS) {
    ReportError("vkCopyMemoryToImage failed ({})", VkResultName(result));
  }
  return result;
}

auto UploadImageDataHostCopy(const Context &context, Allocator &allocator, const Image &image,
                             VkExtent2D extent, std::span<const std::byte> data,
                             VkImageLayout final_layout) -> VkResult {
  if ((image.Usage() & static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_HOST_TRANSFER_BIT)) == 0) {
    ReportError("UploadImageDataHostCopy: image lacks VK_IMAGE_USAGE_HOST_TRANSFER_BIT");
    return VK_ERROR_FEATURE_NOT_PRESENT;
  }
  return UploadImageDataHostCopy(context, allocator, image.Handle(), extent, data, final_layout);
}

auto MipLevelCount(std::uint32_t width, std::uint32_t height, std::uint32_t depth)
    -> std::uint32_t {
  VKW_ASSERT(width > 0 && height > 0 && depth > 0);
  return static_cast<std::uint32_t>(std::bit_width(std::max({width, height, depth})));
}

auto GenerateMipmaps(const Context &context, const Image &image, VkImageLayout initial_layout,
                     VkImageLayout final_layout, VkFilter filter) -> VkResult {
  VKW_ASSERT(context.Device() != VK_NULL_HANDLE);
  VKW_ASSERT(image.Handle() != VK_NULL_HANDLE);
  VKW_ASSERT(image.MipLevels() > 0);
  VKW_ASSERT(image.ArrayLayers() > 0);
  VKW_ASSERT(filter == VK_FILTER_NEAREST || filter == VK_FILTER_LINEAR);

  const auto mip_levels = image.MipLevels();
  const auto array_layers = image.ArrayLayers();
  if (mip_levels == 1) {
    if (initial_layout == final_layout) {
      return VK_SUCCESS;
    }
    return ImmediateSubmit(context, [&](VkCommandBuffer cmd) -> void {
      CmdImageBarrier(cmd, image.Handle(), VK_IMAGE_ASPECT_COLOR_BIT, initial_layout, final_layout,
                      stage::kAllCommands, access::kMemoryRead | access::kMemoryWrite,
                      stage::kAllGraphics | stage::kComputeShader | stage::kTransfer,
                      access::kMemoryRead | access::kMemoryWrite, 0, 1, 0, array_layers);
    });
  }

  VKW_ASSERT(initial_layout != VK_IMAGE_LAYOUT_UNDEFINED);
  const auto required_usage = static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_TRANSFER_SRC_BIT)
                              | static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_TRANSFER_DST_BIT);
  VKW_ASSERT((image.Usage() & required_usage) == required_usage);
  VKW_ASSERT(image.Samples() == VK_SAMPLE_COUNT_1_BIT);

  VkFormatProperties properties{};
  vkGetPhysicalDeviceFormatProperties(context.PhysicalDevice(), image.Format(), &properties);
  const auto features = image.Tiling() == VK_IMAGE_TILING_LINEAR ? properties.linearTilingFeatures
                                                                 : properties.optimalTilingFeatures;
  auto required_features = static_cast<VkFormatFeatureFlags>(VK_FORMAT_FEATURE_BLIT_SRC_BIT)
                           | static_cast<VkFormatFeatureFlags>(VK_FORMAT_FEATURE_BLIT_DST_BIT);
  if (filter == VK_FILTER_LINEAR) {
    required_features |=
        static_cast<VkFormatFeatureFlags>(VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT);
  }
  if ((features & required_features) != required_features) {
    ReportError("GenerateMipmaps: image format {} does not support required blit features",
                static_cast<std::uint32_t>(image.Format()));
    return VK_ERROR_FORMAT_NOT_SUPPORTED;
  }

  return ImmediateSubmit(context, [&](VkCommandBuffer cmd) -> void {
    CmdImageBarrier(cmd, image.Handle(), VK_IMAGE_ASPECT_COLOR_BIT, initial_layout,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, stage::kAllCommands,
                    access::kMemoryRead | access::kMemoryWrite, stage::kTransfer,
                    access::kTransferRead, 0, 1, 0, array_layers);
    CmdImageBarrier(cmd, image.Handle(), VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, stage::kTopOfPipe, access::kNone,
                    stage::kTransfer, access::kTransferWrite, 1, mip_levels - 1, 0, array_layers);

    auto src_extent = image.Extent();
    for (std::uint32_t level = 1; level < mip_levels; ++level) {
      const VkExtent3D dst_extent{
          .width = std::max(1U, src_extent.width / 2U),
          .height = std::max(1U, src_extent.height / 2U),
          .depth = std::max(1U, src_extent.depth / 2U),
      };
      for (std::uint32_t layer = 0; layer < array_layers; ++layer) {
        const VkImageBlit region{
            .srcSubresource =
                {
                    .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                    .mipLevel = level - 1,
                    .baseArrayLayer = layer,
                    .layerCount = 1,
                },
            .srcOffsets = {{0, 0, 0},
                           {static_cast<std::int32_t>(src_extent.width),
                            static_cast<std::int32_t>(src_extent.height),
                            static_cast<std::int32_t>(src_extent.depth)}},
            .dstSubresource =
                {
                    .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                    .mipLevel = level,
                    .baseArrayLayer = layer,
                    .layerCount = 1,
                },
            .dstOffsets = {{0, 0, 0},
                           {static_cast<std::int32_t>(dst_extent.width),
                            static_cast<std::int32_t>(dst_extent.height),
                            static_cast<std::int32_t>(dst_extent.depth)}},
        };
        CmdBlitImage(cmd, image.Handle(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, image.Handle(),
                     VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, region, filter);
      }
      CmdImageBarrier(cmd, image.Handle(), VK_IMAGE_ASPECT_COLOR_BIT,
                      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                      stage::kTransfer, access::kTransferWrite, stage::kTransfer,
                      access::kTransferRead, level, 1, 0, array_layers);
      src_extent = dst_extent;
    }
    if (final_layout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
      CmdImageBarrier(cmd, image.Handle(), VK_IMAGE_ASPECT_COLOR_BIT,
                      VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, final_layout, stage::kTransfer,
                      access::kTransferRead | access::kTransferWrite,
                      stage::kAllGraphics | stage::kComputeShader | stage::kTransfer,
                      access::kMemoryRead | access::kMemoryWrite, 0, mip_levels, 0, array_layers);
    }
  });
}

}  // namespace vkw
