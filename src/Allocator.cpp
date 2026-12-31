#include "vkw/Allocator.hpp"

#include <algorithm>
#include <bit>
#include <format>
#include <limits>
#include <utility>
#include <vector>

#include "Internal/DebugUtils.hpp"
#include "vkw/Assert.hpp"
#include "vkw/Commands.hpp"
#include "vkw/Device.hpp"

namespace vkw {
using detail::ReportError;
using detail::ReportWarning;

namespace {

auto FillVmaVulkanFunctions(const ::vkw::Device &dev, VmaVulkanFunctions &functions) -> void {
  functions = {};
  const VolkInstanceTable &inst_table = dev.InstTable();
  const VolkDeviceTable &dev_table = dev.DevTable();
  functions.vkGetInstanceProcAddr = ::vkGetInstanceProcAddr;
  functions.vkGetDeviceProcAddr = inst_table.vkGetDeviceProcAddr;
  functions.vkGetPhysicalDeviceProperties = inst_table.vkGetPhysicalDeviceProperties;
  functions.vkGetPhysicalDeviceMemoryProperties = inst_table.vkGetPhysicalDeviceMemoryProperties;
  functions.vkAllocateMemory = dev_table.vkAllocateMemory;
  functions.vkFreeMemory = dev_table.vkFreeMemory;
  functions.vkMapMemory = dev_table.vkMapMemory;
  functions.vkUnmapMemory = dev_table.vkUnmapMemory;
  functions.vkFlushMappedMemoryRanges = dev_table.vkFlushMappedMemoryRanges;
  functions.vkInvalidateMappedMemoryRanges = dev_table.vkInvalidateMappedMemoryRanges;
  functions.vkBindBufferMemory = dev_table.vkBindBufferMemory;
  functions.vkBindImageMemory = dev_table.vkBindImageMemory;
  functions.vkGetBufferMemoryRequirements = dev_table.vkGetBufferMemoryRequirements;
  functions.vkGetImageMemoryRequirements = dev_table.vkGetImageMemoryRequirements;
  functions.vkCreateBuffer = dev_table.vkCreateBuffer;
  functions.vkDestroyBuffer = dev_table.vkDestroyBuffer;
  functions.vkCreateImage = dev_table.vkCreateImage;
  functions.vkDestroyImage = dev_table.vkDestroyImage;
  functions.vkCmdCopyBuffer = dev_table.vkCmdCopyBuffer;
#if VMA_VULKAN_VERSION >= 1001000
  functions.vkGetPhysicalDeviceMemoryProperties2KHR =
      inst_table.vkGetPhysicalDeviceMemoryProperties2;
  functions.vkGetBufferMemoryRequirements2KHR = dev_table.vkGetBufferMemoryRequirements2;
  functions.vkGetImageMemoryRequirements2KHR = dev_table.vkGetImageMemoryRequirements2;
  functions.vkBindBufferMemory2KHR = dev_table.vkBindBufferMemory2;
  functions.vkBindImageMemory2KHR = dev_table.vkBindImageMemory2;
#endif
#if VMA_VULKAN_VERSION >= 1003000
  functions.vkGetDeviceBufferMemoryRequirements = dev_table.vkGetDeviceBufferMemoryRequirements;
  functions.vkGetDeviceImageMemoryRequirements = dev_table.vkGetDeviceImageMemoryRequirements;
#endif
}

}  // namespace

Allocator::~Allocator() { Shutdown(); }

auto Allocator::Init(const ::vkw::Device &dev) -> VkResult {
  VKW_ASSERT(allocator_ == nullptr);
  VKW_ASSERT(static_cast<bool>(dev));
  VmaAllocatorCreateInfo info{};
  info.flags = static_cast<VmaAllocatorCreateFlags>(VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT)
               | static_cast<VmaAllocatorCreateFlags>(VMA_ALLOCATOR_CREATE_KHR_MAINTENANCE4_BIT)
               | static_cast<VmaAllocatorCreateFlags>(VMA_ALLOCATOR_CREATE_KHR_MAINTENANCE5_BIT);
  info.physicalDevice = dev.PhysicalDevice();
  info.device = dev.Handle();
  info.instance = dev.Inst().Handle();
  info.vulkanApiVersion = dev.Inst().ApiVersion();
  VmaVulkanFunctions functions{};
  FillVmaVulkanFunctions(dev, functions);
  info.pVulkanFunctions = &functions;
  const VkResult result = vmaCreateAllocator(&info, &allocator_);
  if (result != VK_SUCCESS) {
    allocator_ = nullptr;
    ReportError(dev, "vmaCreateAllocator failed ({})", VkResultName(result));
    return result;
  }
  dev_ = &dev;
  host_image_copy_ = dev.HostImageCopySupported();
  host_copy_dst_layouts_.clear();
  host_copy_identical_memory_types_ = false;
  memory_properties_ = {};
  dev.InstTable().vkGetPhysicalDeviceMemoryProperties(dev.PhysicalDevice(), &memory_properties_);

  if (host_image_copy_) {
    // Query the layouts that vkCopyMemoryToImage accepts as a destination.
    VkPhysicalDeviceHostImageCopyProperties host_properties{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_IMAGE_COPY_PROPERTIES,
    };
    VkPhysicalDeviceProperties2 properties2{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
        .pNext = &host_properties,
    };
    dev.InstTable().vkGetPhysicalDeviceProperties2(dev.PhysicalDevice(), &properties2);
    std::vector<VkImageLayout> layouts(host_properties.copyDstLayoutCount);
    if (host_properties.copyDstLayoutCount > 0) {
      host_properties.copySrcLayoutCount = 0;
      host_properties.pCopySrcLayouts = nullptr;
      host_properties.pCopyDstLayouts = layouts.data();
      dev.InstTable().vkGetPhysicalDeviceProperties2(dev.PhysicalDevice(), &properties2);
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
  dev_ = nullptr;
  memory_properties_ = {};
  host_copy_dst_layouts_.clear();
  host_image_copy_ = false;
  host_copy_identical_memory_types_ = false;
}

auto Allocator::SupportsHostImageCopyLayout(VkImageLayout layout) const -> bool {
  return std::find(host_copy_dst_layouts_.begin(), host_copy_dst_layouts_.end(), layout)
         != host_copy_dst_layouts_.end();
}

auto Allocator::CanUploadHostCopy(const Image &image, VkImageLayout final_layout) const -> bool {
  VKW_ASSERT(dev_ != nullptr);
  VKW_ASSERT(static_cast<bool>(image));
  if (!host_image_copy_) {
    return false;
  }
  if ((image.Usage() & VK_IMAGE_USAGE_HOST_TRANSFER_BIT) == 0) {
    return false;
  }
  return SupportsHostImageCopyLayout(final_layout)
         && dev_->DevTable().vkTransitionImageLayout != nullptr
         && dev_->DevTable().vkCopyMemoryToImage != nullptr;
}

auto Allocator::ShouldEnableHostImageCopy(const VkImageCreateInfo &info) const -> bool {
  if (!host_image_copy_) {
    return false;
  }
  if ((info.usage & VK_IMAGE_USAGE_HOST_TRANSFER_BIT) != 0) {
    return true;
  }
  if ((info.flags & VK_IMAGE_CREATE_EXTENDED_USAGE_BIT) != 0) {
    return false;
  }
  // Only sampled / transfer images: host-copying device-written
  // (storage/attachment) images is avoided (some drivers stall on it).
  const VkImageUsageFlags excluded =
      VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
      | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT;
  if ((info.usage & excluded) != 0) {
    return false;
  }

  VkFormatProperties3 format_properties3{.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3};
  VkFormatProperties2 format_properties2{
      .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
      .pNext = &format_properties3,
  };
  dev_->InstTable().vkGetPhysicalDeviceFormatProperties2(dev_->PhysicalDevice(), info.format,
                                                         &format_properties2);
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
    dev_->DevTable().vkGetDeviceImageMemoryRequirements(dev_->Handle(), &requirement_info,
                                                        &requirements);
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
  with_host_transfer.usage |= VK_IMAGE_USAGE_HOST_TRANSFER_BIT;
  const std::uint32_t plain_heaps = count_device_local_heaps(info);
  const std::uint32_t host_heaps = count_device_local_heaps(with_host_transfer);
  return (plain_heaps & ~host_heaps) == 0;
}

auto Allocator::CreateBuffer(const BufferDesc &desc) -> Buffer {
  VKW_ASSERT(allocator_ != nullptr);
  VKW_ASSERT(dev_ != nullptr);
  VKW_ASSERT(desc.size > 0);
  VKW_ASSERT(desc.sharing_mode != VK_SHARING_MODE_CONCURRENT || !desc.queue_families.empty());
  const bool wants_address = (desc.usage & VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT) != 0;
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
    return Buffer{};
  }
  VkDeviceAddress address = 0;
  if (wants_address) {
    const VkBufferDeviceAddressInfo address_info{
        .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
        .buffer = buffer,
    };
    address = dev_->DevTable().vkGetBufferDeviceAddress(dev_->Handle(), &address_info);
  }
  return Buffer(allocator_, buffer, allocation, desc.size, address, out.pMappedData);
}

auto Allocator::CreateImage(const VkImageCreateInfo &info) -> Image {
  VKW_ASSERT(allocator_ != nullptr);
  VkImageCreateInfo create_info = info;
  if (ShouldEnableHostImageCopy(info)) {
    create_info.usage |= VK_IMAGE_USAGE_HOST_TRANSFER_BIT;
  }
  const VmaAllocationCreateInfo alloc_info{.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
  VkImage image = VK_NULL_HANDLE;
  VmaAllocation allocation = nullptr;
  if (vmaCreateImage(allocator_, &create_info, &alloc_info, &image, &allocation, nullptr)
      != VK_SUCCESS) {
    return Image{};
  }
  return Image(allocator_, image, allocation, create_info.format, create_info.extent,
               create_info.imageType, create_info.tiling, create_info.samples,
               create_info.mipLevels, create_info.arrayLayers, create_info.usage);
}

auto Allocator::CreateImageView(const VkImageViewCreateInfo &info) -> ImageView {
  VKW_ASSERT(dev_ != nullptr);
  VkImageView view = VK_NULL_HANDLE;
  VKW_ASSERT(dev_->DevTable().vkCreateImageView(dev_->Handle(), &info, nullptr, &view)
             == VK_SUCCESS);
  return ImageView(*dev_, view);
}

auto Allocator::CreateBufferView(const VkBufferViewCreateInfo &info) -> BufferView {
  VKW_ASSERT(dev_ != nullptr);
  VkBufferView view = VK_NULL_HANDLE;
  VKW_ASSERT(dev_->DevTable().vkCreateBufferView(dev_->Handle(), &info, nullptr, &view)
             == VK_SUCCESS);
  return BufferView(*dev_, view);
}

auto Allocator::CreateSampler(const VkSamplerCreateInfo &info) -> Sampler {
  VKW_ASSERT(dev_ != nullptr);
  VkSampler sampler = VK_NULL_HANDLE;
  VKW_ASSERT(dev_->DevTable().vkCreateSampler(dev_->Handle(), &info, nullptr, &sampler)
             == VK_SUCCESS);
  return Sampler(*dev_, sampler);
}

auto Allocator::QueryImageMemoryRequirements(const VkImageCreateInfo &info)
    -> VkMemoryRequirements {
  if (dev_ == nullptr) {
    return {};
  }
  const VkDeviceImageMemoryRequirements requirement_info{
      .sType = VK_STRUCTURE_TYPE_DEVICE_IMAGE_MEMORY_REQUIREMENTS,
      .pCreateInfo = &info,
  };
  VkMemoryRequirements2 requirements{.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2};
  dev_->DevTable().vkGetDeviceImageMemoryRequirements(dev_->Handle(), &requirement_info,
                                                      &requirements);
  return requirements.memoryRequirements;
}

auto Allocator::QueryBufferMemoryRequirements(const BufferDesc &desc) -> VkMemoryRequirements {
  if (dev_ == nullptr) {
    return {};
  }
  const VkBufferUsageFlags2CreateInfo usage_info{
      .sType = VK_STRUCTURE_TYPE_BUFFER_USAGE_FLAGS_2_CREATE_INFO,
      .usage = desc.usage,
  };
  const VkBufferCreateInfo info{
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .pNext = &usage_info,
      .size = desc.size,
  };
  const VkDeviceBufferMemoryRequirements requirement_info{
      .sType = VK_STRUCTURE_TYPE_DEVICE_BUFFER_MEMORY_REQUIREMENTS,
      .pCreateInfo = &info,
  };
  VkMemoryRequirements2 requirements{.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2};
  dev_->DevTable().vkGetDeviceBufferMemoryRequirements(dev_->Handle(), &requirement_info,
                                                       &requirements);
  return requirements.memoryRequirements;
}

auto Allocator::AllocateMemoryBlock(const VkMemoryRequirements &requirements) -> MemoryBlock {
  VKW_ASSERT(allocator_ != nullptr);
  if (requirements.size == 0 || requirements.memoryTypeBits == 0) {
    return {};
  }
  VmaAllocationCreateInfo create_info{};
  create_info.usage = VMA_MEMORY_USAGE_GPU_ONLY;
  create_info.flags = VMA_ALLOCATION_CREATE_CAN_ALIAS_BIT;
  VmaAllocation allocation = nullptr;
  if (vmaAllocateMemory(allocator_, &requirements, &create_info, &allocation, nullptr)
      != VK_SUCCESS) {
    return {};
  }
  return MemoryBlock(allocator_, allocation, requirements.size);
}

auto Allocator::CreateImageOnMemory(MemoryBlock &block, VkDeviceSize offset,
                                    const VkImageCreateInfo &info) -> Image {
  if (dev_ == nullptr || allocator_ == nullptr || !block || block.allocator_ != allocator_) {
    return {};
  }
  VkImage image = VK_NULL_HANDLE;
  if (dev_->DevTable().vkCreateImage(dev_->Handle(), &info, nullptr, &image) != VK_SUCCESS) {
    return {};
  }
  if (vmaBindImageMemory2(allocator_, block.allocation_, offset, image, nullptr) != VK_SUCCESS) {
    dev_->DevTable().vkDestroyImage(dev_->Handle(), image, nullptr);
    return {};
  }
  return Image(allocator_, image, nullptr, info.format, info.extent, info.imageType, info.tiling,
               info.samples, info.mipLevels, info.arrayLayers, info.usage);
}

auto Allocator::CreateBufferOnMemory(MemoryBlock &block, VkDeviceSize offset,
                                     const BufferDesc &desc) -> Buffer {
  if (dev_ == nullptr || allocator_ == nullptr || !block || block.allocator_ != allocator_
      || desc.size == 0) {
    return {};
  }
  const bool wants_address = (desc.usage & VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT) != 0;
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
  VkBuffer buffer = VK_NULL_HANDLE;
  if (dev_->DevTable().vkCreateBuffer(dev_->Handle(), &info, nullptr, &buffer) != VK_SUCCESS) {
    return {};
  }
  if (vmaBindBufferMemory2(allocator_, block.allocation_, offset, buffer, nullptr) != VK_SUCCESS) {
    dev_->DevTable().vkDestroyBuffer(dev_->Handle(), buffer, nullptr);
    return {};
  }
  VkDeviceAddress address = 0;
  if (wants_address) {
    const VkBufferDeviceAddressInfo address_info{
        .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
        .buffer = buffer,
    };
    address = dev_->DevTable().vkGetBufferDeviceAddress(dev_->Handle(), &address_info);
  }
  return Buffer(allocator_, buffer, nullptr, desc.size, address, nullptr);
}

namespace {

// Staging buffer for the upload recording helpers below. The caller owns the
// returned buffer and must keep it alive until the recorded copy completes.
auto CreateStagingBuffer(Allocator &allocator, VkDeviceSize size) -> Buffer {
  return allocator.CreateBuffer(BufferDesc{
      .size = size,
      .usage = VK_BUFFER_USAGE_2_TRANSFER_SRC_BIT,
      .memory_usage = VMA_MEMORY_USAGE_AUTO,
      .flags = static_cast<VmaAllocationCreateFlags>(
                   VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT)
               | static_cast<VmaAllocationCreateFlags>(VMA_ALLOCATION_CREATE_MAPPED_BIT),
  });
}

void RecordBufferUpload(const ::vkw::Device &dev, VkCommandBuffer cmd, const Buffer &staging,
                        const Buffer &dst, VkDeviceSize size) {
  CmdCopyBuffer(dev, cmd, staging.Handle(), dst.Handle(), size);
}

void RecordImageUpload(const ::vkw::Device &dev, VkCommandBuffer cmd, VkImage image,
                       const Buffer &staging, VkExtent2D extent, VkImageLayout final_layout) {
  CmdImageBarrier(dev, cmd, image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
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
  CmdCopyBufferToImage(dev, cmd, staging.Handle(), image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                       region);
  CmdImageBarrier(dev, cmd, image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                  final_layout, stage::kTransfer, access::kTransferWrite,
                  stage::kAllGraphics | stage::kComputeShader | stage::kTransfer,
                  access::kMemoryRead | access::kMemoryWrite, 0, 1, 0, 1);
}

}  // namespace

auto UploadImageDataHostCopy(const ::vkw::Device &dev, Allocator &allocator, VkImage image,
                             VkExtent2D extent, std::span<const std::byte> data,
                             VkImageLayout final_layout) -> VkResult {
  VKW_ASSERT(static_cast<bool>(dev));
  VKW_ASSERT(image != VK_NULL_HANDLE);
  VKW_ASSERT(!data.empty());
  const VkDevice vk_device = dev.Handle();

  const bool supported = dev.HostImageCopySupported() && allocator.HostImageCopyEnabled()
                         && allocator.SupportsHostImageCopyLayout(final_layout)
                         && dev->vkTransitionImageLayout != nullptr
                         && dev->vkCopyMemoryToImage != nullptr;
  if (!supported) {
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
  if (const VkResult result = dev->vkTransitionImageLayout(vk_device, 1, &transition);
      result != VK_SUCCESS) {
    ReportError(dev, "vkTransitionImageLayout failed ({})", VkResultName(result));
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
  const VkResult result = dev->vkCopyMemoryToImage(vk_device, &copy_info);
  if (result != VK_SUCCESS) {
    ReportError(dev, "vkCopyMemoryToImage failed ({})", VkResultName(result));
  }
  return result;
}

auto UploadImageDataHostCopy(const ::vkw::Device &dev, Allocator &allocator, const Image &image,
                             VkExtent2D extent, std::span<const std::byte> data,
                             VkImageLayout final_layout) -> VkResult {
  if ((image.Usage() & VK_IMAGE_USAGE_HOST_TRANSFER_BIT) == 0) {
    return VK_ERROR_FEATURE_NOT_PRESENT;
  }
  return UploadImageDataHostCopy(dev, allocator, image.Handle(), extent, data, final_layout);
}

Uploader::~Uploader() { Shutdown(); }

auto Uploader::Init(const ::vkw::Device &dev, const QueueInfo &queue) -> VkResult {
  VKW_ASSERT(static_cast<bool>(dev));
  VKW_ASSERT(queue.queue != VK_NULL_HANDLE);
  Shutdown();
  dev_ = &dev;
  queue_ = queue;
  if (const VkResult result =
          pool_.Init(dev, queue.family_index, VK_COMMAND_POOL_CREATE_TRANSIENT_BIT);
      result != VK_SUCCESS) {
    dev_ = nullptr;
    return result;
  }
  timeline_ = CreateVkTimelineSemaphore(dev);
  next_value_ = 1;
  last_value_ = 0;
  recording_ = false;
  return VK_SUCCESS;
}

void Uploader::Shutdown() {
  if (dev_ != nullptr && timeline_ != VK_NULL_HANDLE && last_value_ > 0) {
    static_cast<void>(Wait(last_value_));
  }
  current_.staging_buffers.clear();
  if (dev_ != nullptr && cmd_ != VK_NULL_HANDLE) {
    dev_->DevTable().vkFreeCommandBuffers(dev_->Handle(), pool_.Handle(), 1, &cmd_);
    cmd_ = VK_NULL_HANDLE;
  }
  if (dev_ != nullptr) {
    for (PendingBatch &batch : pending_) {
      if (batch.cmd != VK_NULL_HANDLE) {
        dev_->DevTable().vkFreeCommandBuffers(dev_->Handle(), pool_.Handle(), 1, &batch.cmd);
        batch.cmd = VK_NULL_HANDLE;
      }
    }
  }
  pending_.clear();
  pool_.Shutdown();
  if (dev_ != nullptr && timeline_ != VK_NULL_HANDLE) {
    dev_->DevTable().vkDestroySemaphore(dev_->Handle(), timeline_, nullptr);
  }
  dev_ = nullptr;
  queue_ = {};
  cmd_ = VK_NULL_HANDLE;
  timeline_ = VK_NULL_HANDLE;
  next_value_ = 1;
  last_value_ = 0;
  recording_ = false;
}

auto Uploader::BeginRecording() -> VkResult {
  if (recording_) {
    return VK_SUCCESS;
  }
  // One command buffer per batch: a submitted buffer stays pending until its
  // batch is waited on, so it cannot be reset and reused right after Flush.
  cmd_ = pool_.Allocate();
  if (cmd_ == VK_NULL_HANDLE) {
    return VK_ERROR_OUT_OF_DEVICE_MEMORY;
  }
  const VkCommandBufferBeginInfo begin_info{
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
  };
  VKW_ASSERT(dev_->DevTable().vkBeginCommandBuffer(cmd_, &begin_info) == VK_SUCCESS);
  recording_ = true;
  return VK_SUCCESS;
}

auto Uploader::UploadBuffer(Allocator &allocator, VkBufferUsageFlags2 usage,
                            std::span<const std::byte> data) -> Buffer {
  VKW_ASSERT(!data.empty());
  Buffer staging = CreateStagingBuffer(allocator, data.size());
  if (staging.Handle() == VK_NULL_HANDLE) {
    return Buffer{};
  }
  VKW_ASSERT(staging.Write(data));
  Buffer buffer = allocator.CreateBuffer(BufferDesc{
      .size = data.size(),
      .usage = usage | VK_BUFFER_USAGE_2_TRANSFER_DST_BIT,
  });
  if (buffer.Handle() == VK_NULL_HANDLE) {
    return Buffer{};
  }
  if (const VkResult result = BeginRecording(); result != VK_SUCCESS) {
    return Buffer{};
  }
  RecordBufferUpload(*dev_, cmd_, staging, buffer, data.size());
  current_.staging_buffers.push_back(std::move(staging));
  return buffer;
}

auto Uploader::UploadImageData(Allocator &allocator, const Image &image, VkExtent2D extent,
                               std::span<const std::byte> data, VkImageLayout final_layout)
    -> VkResult {
  VKW_ASSERT(image.Handle() != VK_NULL_HANDLE);
  VKW_ASSERT(!data.empty());
  Buffer staging = CreateStagingBuffer(allocator, data.size());
  if (staging.Handle() == VK_NULL_HANDLE) {
    return VK_ERROR_OUT_OF_DEVICE_MEMORY;
  }
  VKW_ASSERT(staging.Write(data));
  if (const VkResult result = BeginRecording(); result != VK_SUCCESS) {
    return result;
  }
  RecordImageUpload(*dev_, cmd_, image.Handle(), staging, extent, final_layout);
  current_.staging_buffers.push_back(std::move(staging));
  return VK_SUCCESS;
}

auto Uploader::Flush(std::uint64_t &timeline_value) -> VkResult {
  VKW_ASSERT(dev_ != nullptr);
  VKW_ASSERT(timeline_ != VK_NULL_HANDLE);
  timeline_value = last_value_;
  if (!recording_) {
    return VK_SUCCESS;
  }
  VKW_ASSERT(dev_->DevTable().vkEndCommandBuffer(cmd_) == VK_SUCCESS);
  recording_ = false;
  const std::uint64_t value = next_value_++;
  const VkSemaphoreSubmitInfo signal_info{
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = timeline_,
      .value = value,
      .stageMask = stage::kAllCommands,
      .deviceIndex = 0,
  };
  const VkCommandBufferSubmitInfo cmd_info{
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
      .commandBuffer = cmd_,
  };
  const VkResult result =
      QueueSubmit2(*dev_, queue_, {}, std::span(&cmd_info, 1), std::span(&signal_info, 1));
  if (result != VK_SUCCESS) {
    current_.staging_buffers.clear();
    dev_->DevTable().vkFreeCommandBuffers(dev_->Handle(), pool_.Handle(), 1, &cmd_);
    cmd_ = VK_NULL_HANDLE;
    return result;
  }
  timeline_value = value;
  last_value_ = value;
  current_.value = value;
  current_.cmd = cmd_;
  cmd_ = VK_NULL_HANDLE;
  pending_.push_back(std::move(current_));
  current_ = PendingBatch{};
  return VK_SUCCESS;
}

auto Uploader::CompletedValue() const -> std::uint64_t {
  if (dev_ == nullptr || timeline_ == VK_NULL_HANDLE) {
    return 0;
  }
  std::uint64_t value = 0;
  if (dev_->DevTable().vkGetSemaphoreCounterValue(dev_->Handle(), timeline_, &value)
      != VK_SUCCESS) {
    return 0;
  }
  return value;
}

auto Uploader::Wait(std::uint64_t value) -> VkResult {
  if (value == 0) {
    return VK_SUCCESS;
  }
  VKW_ASSERT(dev_ != nullptr);
  VKW_ASSERT(timeline_ != VK_NULL_HANDLE);
  VKW_ASSERT(value <= last_value_);
  const VkSemaphoreWaitInfo wait_info{
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
      .flags = 0,
      .semaphoreCount = 1,
      .pSemaphores = &timeline_,
      .pValues = &value,
  };
  const VkResult result = dev_->DevTable().vkWaitSemaphores(
      dev_->Handle(), &wait_info, std::numeric_limits<std::uint64_t>::max());
  if (result != VK_SUCCESS) {
    return result;
  }
  while (!pending_.empty() && pending_.front().value <= value) {
    if (pending_.front().cmd != VK_NULL_HANDLE) {
      dev_->DevTable().vkFreeCommandBuffers(dev_->Handle(), pool_.Handle(), 1,
                                            &pending_.front().cmd);
    }
    pending_.erase(pending_.begin());
  }
  return VK_SUCCESS;
}

auto MipLevelCount(std::uint32_t width, std::uint32_t height, std::uint32_t depth)
    -> std::uint32_t {
  VKW_ASSERT(width > 0 && height > 0 && depth > 0);
  return static_cast<std::uint32_t>(std::bit_width(std::max({width, height, depth})));
}

auto GenerateMipmaps(const ::vkw::Device &dev, Uploader &uploader, const Image &image,
                     VkImageLayout initial_layout, VkImageLayout final_layout, VkFilter filter)
    -> VkResult {
  VKW_ASSERT(static_cast<bool>(dev));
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
    return uploader.Record([&](VkCommandBuffer cmd) -> void {
      CmdImageBarrier(dev, cmd, image.Handle(), VK_IMAGE_ASPECT_COLOR_BIT, initial_layout,
                      final_layout, stage::kAllCommands, access::kMemoryRead | access::kMemoryWrite,
                      stage::kAllGraphics | stage::kComputeShader | stage::kTransfer,
                      access::kMemoryRead | access::kMemoryWrite, 0, 1, 0, array_layers);
    });
  }

  VKW_ASSERT(initial_layout != VK_IMAGE_LAYOUT_UNDEFINED);
  const VkImageUsageFlags required_usage =
      VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
  VKW_ASSERT((image.Usage() & required_usage) == required_usage);
  VKW_ASSERT(image.Samples() == VK_SAMPLE_COUNT_1_BIT);

  VkFormatProperties properties{};
  dev.InstTable().vkGetPhysicalDeviceFormatProperties(dev.PhysicalDevice(), image.Format(),
                                                      &properties);
  const auto features = image.Tiling() == VK_IMAGE_TILING_LINEAR ? properties.linearTilingFeatures
                                                                 : properties.optimalTilingFeatures;
  VkFormatFeatureFlags required_features =
      VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT;
  if (filter == VK_FILTER_LINEAR) {
    required_features |= VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
  }
  if ((features & required_features) != required_features) {
    return VK_ERROR_FORMAT_NOT_SUPPORTED;
  }

  return uploader.Record([&](VkCommandBuffer cmd) -> void {
    CmdImageBarrier(dev, cmd, image.Handle(), VK_IMAGE_ASPECT_COLOR_BIT, initial_layout,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, stage::kAllCommands,
                    access::kMemoryRead | access::kMemoryWrite, stage::kTransfer,
                    access::kTransferRead, 0, 1, 0, array_layers);
    CmdImageBarrier(dev, cmd, image.Handle(), VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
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
        CmdBlitImage(dev, cmd, image.Handle(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, image.Handle(),
                     VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, region, filter);
      }
      CmdImageBarrier(dev, cmd, image.Handle(), VK_IMAGE_ASPECT_COLOR_BIT,
                      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                      stage::kTransfer, access::kTransferWrite, stage::kTransfer,
                      access::kTransferRead, level, 1, 0, array_layers);
      src_extent = dst_extent;
    }
    if (final_layout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
      CmdImageBarrier(dev, cmd, image.Handle(), VK_IMAGE_ASPECT_COLOR_BIT,
                      VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, final_layout, stage::kTransfer,
                      access::kTransferRead | access::kTransferWrite,
                      stage::kAllGraphics | stage::kComputeShader | stage::kTransfer,
                      access::kMemoryRead | access::kMemoryWrite, 0, mip_levels, 0, array_layers);
    }
  });
}

}  // namespace vkw
