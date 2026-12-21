#include "vkw/Allocator.hpp"

#include <algorithm>
#include <format>
#include <utility>
#include <vector>

#include "vkw/Commands.hpp"
#include "vkw/Context.hpp"
#include "vkw/DebugUtils.hpp"

namespace vkw {

Allocator::~Allocator() { Shutdown(); }

auto Allocator::Init(const Context &context) -> VkResult {
  if (allocator_ != nullptr) {
    ReportError("Allocator already initialized");
    return VK_ERROR_INITIALIZATION_FAILED;
  }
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
  if (allocator_ == nullptr) {
    ReportError("Allocator not initialized");
    return Buffer{};
  }
  if (desc.size == 0) {
    ReportError("CreateBuffer with zero size");
    return Buffer{};
  }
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
  if (allocator_ == nullptr) {
    ReportError("Allocator not initialized");
    return Image{};
  }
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
               create_info.mipLevels, create_info.arrayLayers, create_info.usage);
}

auto Allocator::CreateImageView(const VkImageViewCreateInfo &info) -> ImageView {
  if (device_ == VK_NULL_HANDLE) {
    ReportError("Allocator not initialized");
    return ImageView{};
  }
  VkImageView view = VK_NULL_HANDLE;
  if (const VkResult result = vkCreateImageView(device_, &info, nullptr, &view);
      result != VK_SUCCESS) {
    ReportError("vkCreateImageView failed ({})", VkResultName(result));
    return ImageView{};
  }
  return ImageView(device_, view);
}

auto Allocator::CreateSampler(const VkSamplerCreateInfo &info) -> Sampler {
  if (device_ == VK_NULL_HANDLE) {
    ReportError("Allocator not initialized");
    return Sampler{};
  }
  VkSampler sampler = VK_NULL_HANDLE;
  if (const VkResult result = vkCreateSampler(device_, &info, nullptr, &sampler);
      result != VK_SUCCESS) {
    ReportError("vkCreateSampler failed ({})", VkResultName(result));
    return Sampler{};
  }
  return Sampler(device_, sampler);
}

auto UploadBuffer(const Context &context, Allocator &allocator, VkBufferUsageFlags2 usage,
                  std::span<const std::byte> data) -> Buffer {
  if (data.empty()) {
    ReportError("UploadBuffer with empty data");
    return Buffer{};
  }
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
  if (!staging.Write(data.data(), data.size())) {
    ReportError("UploadBuffer: staging write failed");
    return Buffer{};
  }
  Buffer buffer = allocator.CreateBuffer(BufferDesc{
      .size = data.size(),
      .usage = usage | static_cast<VkBufferUsageFlags2>(VK_BUFFER_USAGE_2_TRANSFER_DST_BIT),
  });
  if (buffer.Handle() == VK_NULL_HANDLE) {
    return Buffer{};
  }
  const VkResult result = ImmediateSubmit(context, [&](VkCommandBuffer cmd) -> void {
    const VkBufferCopy region{.size = data.size()};
    vkCmdCopyBuffer(cmd, staging.Handle(), buffer.Handle(), 1, &region);
  });
  if (result != VK_SUCCESS) {
    return Buffer{};
  }
  return buffer;
}

auto UploadImageData(const Context &context, Allocator &allocator, VkImage image, VkExtent2D extent,
                     std::span<const std::byte> data, VkImageLayout final_layout,
                     bool allow_host_copy) -> VkResult {
  if (image == VK_NULL_HANDLE) {
    ReportError("UploadImageData: null image");
    return VK_ERROR_INITIALIZATION_FAILED;
  }
  if (data.empty()) {
    ReportError("UploadImageData with empty data");
    return VK_ERROR_INITIALIZATION_FAILED;
  }
  const VkDevice device = context.Device();

  // Fast path: host image copy (core Vulkan 1.4 / vkCopyMemoryToImage) goes
  // straight from host memory into the image without a staging buffer or queue
  // submit. Only valid for the first upload of a fresh image (see header).
  const bool use_host_copy =
      allow_host_copy && context.HostImageCopySupported() && allocator.HostImageCopyEnabled()
      && allocator.SupportsHostImageCopyLayout(final_layout) && vkTransitionImageLayout != nullptr
      && vkCopyMemoryToImage != nullptr;
  if (use_host_copy) {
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

  // Fallback: staging buffer + copy command through ImmediateSubmit.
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
  if (!staging.Write(data.data(), data.size())) {
    ReportError("UploadImageData: staging write failed");
    return VK_ERROR_UNKNOWN;
  }
  return ImmediateSubmit(context, [&](VkCommandBuffer cmd) -> void {
    CmdImageBarrier(cmd, image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                    VK_ACCESS_2_NONE, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                    VK_ACCESS_2_TRANSFER_WRITE_BIT, 0, 1, 0, 1);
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
    vkCmdCopyBufferToImage(cmd, staging.Handle(), image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                           &region);
    CmdImageBarrier(cmd, image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    final_layout, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
                        | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                    VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT, 0, 1, 0, 1);
  });
}

auto UploadImageData(const Context &context, Allocator &allocator, const Image &image,
                     VkExtent2D extent, std::span<const std::byte> data, VkImageLayout final_layout,
                     bool allow_host_copy) -> VkResult {
  const bool has_host_transfer =
      (image.Usage() & static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_HOST_TRANSFER_BIT)) != 0;
  return UploadImageData(context, allocator, image.Handle(), extent, data, final_layout,
                         allow_host_copy && has_host_transfer);
}

}  // namespace vkw
