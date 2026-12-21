#include "vkw/Swapchain.hpp"

#include <algorithm>
#include <array>
#include <format>
#include <limits>
#include <vector>

#include "vkw/DebugUtils.hpp"

namespace vkw {
namespace {

constexpr std::uint32_t kPreferredImageCount = 3;

auto SelectSurfaceFormat(const std::vector<VkSurfaceFormatKHR> &formats) -> VkSurfaceFormatKHR {
  if (formats.size() == 1 && formats[0].format == VK_FORMAT_UNDEFINED) {
    return {.format = VK_FORMAT_B8G8R8A8_UNORM, .colorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR};
  }
  constexpr std::array<VkFormat, 2> kPreferredFormats = {VK_FORMAT_B8G8R8A8_UNORM,
                                                         VK_FORMAT_R8G8B8A8_UNORM};
  for (const VkFormat preferred : kPreferredFormats) {
    for (const VkSurfaceFormatKHR &available : formats) {
      if (available.format == preferred
          && available.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
        return available;
      }
    }
  }
  return formats[0];
}

auto SelectPresentMode(const std::vector<VkPresentModeKHR> &modes, bool vsync) -> VkPresentModeKHR {
  if (vsync) {
    // FIFO_RELAXED presents late frames immediately instead of holding them to
    // the next refresh interval, avoiding 2x-interval frame quantization when
    // frame work slightly exceeds the refresh period.
    for (const VkPresentModeKHR mode : modes) {
      if (mode == VK_PRESENT_MODE_FIFO_RELAXED_KHR) {
        return VK_PRESENT_MODE_FIFO_RELAXED_KHR;
      }
    }
    return VK_PRESENT_MODE_FIFO_KHR;
  }
  for (const VkPresentModeKHR mode : modes) {
    if (mode == VK_PRESENT_MODE_MAILBOX_KHR) {
      return VK_PRESENT_MODE_MAILBOX_KHR;
    }
  }
  for (const VkPresentModeKHR mode : modes) {
    if (mode == VK_PRESENT_MODE_IMMEDIATE_KHR) {
      return VK_PRESENT_MODE_IMMEDIATE_KHR;
    }
  }
  return VK_PRESENT_MODE_FIFO_KHR;
}

}  // namespace

Swapchain::~Swapchain() { Shutdown(); }

auto Swapchain::Init(VkPhysicalDevice physical_device, VkDevice device, const QueueInfo &queue,
                     VkSurfaceKHR surface, VkExtent2D window_extent, bool vsync,
                     std::uint32_t preferred_frames_in_flight) -> VkResult {
  if (device == VK_NULL_HANDLE || surface == VK_NULL_HANDLE || queue.queue == VK_NULL_HANDLE) {
    ReportError("Swapchain::Init: invalid device, surface or queue");
    return VK_ERROR_INITIALIZATION_FAILED;
  }
  if (preferred_frames_in_flight == 0) {
    ReportError("Swapchain::Init: preferred_frames_in_flight is zero");
    return VK_ERROR_INITIALIZATION_FAILED;
  }
  Shutdown();
  physical_device_ = physical_device;
  device_ = device;
  queue_ = queue;
  surface_ = surface;
  preferred_frames_in_flight_ = preferred_frames_in_flight;
  const VkResult result = InitResources(window_extent, vsync);
  if (result != VK_SUCCESS) {
    DestroyResources();
  }
  return result;
}

auto Swapchain::Recreate(VkExtent2D window_extent, bool vsync) -> VkResult {
  if (device_ == VK_NULL_HANDLE) {
    ReportError("Swapchain not initialized");
    return VK_ERROR_INITIALIZATION_FAILED;
  }
  vkQueueWaitIdle(queue_.queue);
  DestroyResources();
  const VkResult result = InitResources(window_extent, vsync);
  if (result != VK_SUCCESS) {
    DestroyResources();
  }
  return result;
}

auto Swapchain::InitResources(VkExtent2D window_extent, bool vsync) -> VkResult {
  VkSurfaceCapabilitiesKHR capabilities{
      .currentTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
  };
  if (const VkResult result =
          vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physical_device_, surface_, &capabilities);
      result != VK_SUCCESS) {
    ReportError("vkGetPhysicalDeviceSurfaceCapabilitiesKHR failed ({})", VkResultName(result));
    return result;
  }

  std::uint32_t format_count = 0;
  (void)vkGetPhysicalDeviceSurfaceFormatsKHR(physical_device_, surface_, &format_count, nullptr);
  std::vector<VkSurfaceFormatKHR> formats(format_count);
  if (format_count > 0) {
    (void)vkGetPhysicalDeviceSurfaceFormatsKHR(physical_device_, surface_, &format_count,
                                               formats.data());
  }

  std::uint32_t mode_count = 0;
  (void)vkGetPhysicalDeviceSurfacePresentModesKHR(physical_device_, surface_, &mode_count, nullptr);
  std::vector<VkPresentModeKHR> modes(mode_count);
  if (mode_count > 0) {
    (void)vkGetPhysicalDeviceSurfacePresentModesKHR(physical_device_, surface_, &mode_count,
                                                    modes.data());
  }
  if (formats.empty() || modes.empty()) {
    ReportError("surface reports no formats or present modes");
    return VK_ERROR_INITIALIZATION_FAILED;
  }

  const VkSurfaceFormatKHR surface_format = SelectSurfaceFormat(formats);
  const VkPresentModeKHR present_mode = SelectPresentMode(modes, vsync);

  VkExtent2D extent = capabilities.currentExtent;
  if (extent.width == 0xFFFFFFFFU || extent.height == 0xFFFFFFFFU) {
    extent = window_extent;
    extent.width = std::clamp(extent.width, capabilities.minImageExtent.width,
                              capabilities.maxImageExtent.width);
    extent.height = std::clamp(extent.height, capabilities.minImageExtent.height,
                               capabilities.maxImageExtent.height);
  }
  extent.width = std::max(extent.width, 1U);
  extent.height = std::max(extent.height, 1U);

  const std::uint32_t preferred_images = std::max(kPreferredImageCount, capabilities.minImageCount);
  const std::uint32_t max_images =
      capabilities.maxImageCount == 0 ? preferred_images : capabilities.maxImageCount;
  const std::uint32_t min_image_count = std::min(preferred_images, max_images);

  const VkSwapchainCreateInfoKHR create_info{
      .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
      .surface = surface_,
      .minImageCount = min_image_count,
      .imageFormat = surface_format.format,
      .imageColorSpace = surface_format.colorSpace,
      .imageExtent = extent,
      .imageArrayLayers = 1,
      .imageUsage = static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)
                    | static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_TRANSFER_DST_BIT)
                    | static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_TRANSFER_SRC_BIT),
      .imageSharingMode = VK_SHARING_MODE_EXCLUSIVE,
      .preTransform = capabilities.currentTransform,
      .compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
      .presentMode = present_mode,
      .clipped = VK_TRUE,
  };
  if (const VkResult result = vkCreateSwapchainKHR(device_, &create_info, nullptr, &swapchain_);
      result != VK_SUCCESS) {
    swapchain_ = VK_NULL_HANDLE;
    ReportError("vkCreateSwapchainKHR failed ({})", VkResultName(result));
    return result;
  }

  std::uint32_t image_count = 0;
  (void)vkGetSwapchainImagesKHR(device_, swapchain_, &image_count, nullptr);
  if (image_count == 0) {
    ReportError("swapchain reports zero images");
    return VK_ERROR_INITIALIZATION_FAILED;
  }
  std::vector<VkImage> swap_images(image_count);
  (void)vkGetSwapchainImagesKHR(device_, swapchain_, &image_count, swap_images.data());

  image_count_ = image_count;
  frames_in_flight_ = std::min(preferred_frames_in_flight_, image_count_);
  format_ = surface_format.format;
  extent_ = extent;
  vsync_ = vsync;
  frame_resource_index_ = 0;
  current_image_index_ = 0;
  need_rebuild_ = false;

  const VkImageViewCreateInfo view_info{
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = format_,
      .components = {.r = VK_COMPONENT_SWIZZLE_IDENTITY,
                     .g = VK_COMPONENT_SWIZZLE_IDENTITY,
                     .b = VK_COMPONENT_SWIZZLE_IDENTITY,
                     .a = VK_COMPONENT_SWIZZLE_IDENTITY},
      .subresourceRange = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                           .baseMipLevel = 0,
                           .levelCount = 1,
                           .baseArrayLayer = 0,
                           .layerCount = 1},
  };
  const VkSemaphoreCreateInfo semaphore_info{.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};

  images_.resize(image_count_);
  for (std::uint32_t i = 0; i < image_count_; ++i) {
    SwapchainImage &image = images_[i];
    image.image = swap_images[i];
    VkImageViewCreateInfo image_view_info = view_info;
    image_view_info.image = image.image;
    if (const VkResult result =
            vkCreateImageView(device_, &image_view_info, nullptr, &image.image_view);
        result != VK_SUCCESS) {
      ReportError("vkCreateImageView failed ({})", VkResultName(result));
      return result;
    }
    if (const VkResult result =
            vkCreateSemaphore(device_, &semaphore_info, nullptr, &image.present_semaphore);
        result != VK_SUCCESS) {
      ReportError("vkCreateSemaphore failed ({})", VkResultName(result));
      return result;
    }
  }

  slots_.resize(frames_in_flight_);
  for (InFlightSlot &slot : slots_) {
    if (const VkResult result =
            vkCreateSemaphore(device_, &semaphore_info, nullptr, &slot.acquire_semaphore);
        result != VK_SUCCESS) {
      ReportError("vkCreateSemaphore failed ({})", VkResultName(result));
      return result;
    }
  }
  return VK_SUCCESS;
}

void Swapchain::DestroyResources() {
  for (SwapchainImage &image : images_) {
    if (image.image_view != VK_NULL_HANDLE) {
      vkDestroyImageView(device_, image.image_view, nullptr);
      image.image_view = VK_NULL_HANDLE;
    }
    if (image.present_semaphore != VK_NULL_HANDLE) {
      vkDestroySemaphore(device_, image.present_semaphore, nullptr);
      image.present_semaphore = VK_NULL_HANDLE;
    }
  }
  images_.clear();
  for (InFlightSlot &slot : slots_) {
    if (slot.acquire_semaphore != VK_NULL_HANDLE) {
      vkDestroySemaphore(device_, slot.acquire_semaphore, nullptr);
      slot.acquire_semaphore = VK_NULL_HANDLE;
    }
  }
  slots_.clear();
  if (swapchain_ != VK_NULL_HANDLE) {
    vkDestroySwapchainKHR(device_, swapchain_, nullptr);
    swapchain_ = VK_NULL_HANDLE;
  }
  image_count_ = 0;
  frames_in_flight_ = 0;
  frame_resource_index_ = 0;
  current_image_index_ = 0;
  need_rebuild_ = false;
}

void Swapchain::Shutdown() {
  if (device_ != VK_NULL_HANDLE) {
    DestroyResources();
  }
  physical_device_ = VK_NULL_HANDLE;
  device_ = VK_NULL_HANDLE;
  surface_ = VK_NULL_HANDLE;
  queue_ = {};
}

auto Swapchain::AcquireNextImage() -> VkResult {
  if (swapchain_ == VK_NULL_HANDLE || slots_.empty()) {
    return VK_ERROR_OUT_OF_DATE_KHR;
  }
  const VkSemaphore acquire_semaphore = slots_[frame_resource_index_].acquire_semaphore;
  const VkResult result =
      vkAcquireNextImageKHR(device_, swapchain_, std::numeric_limits<std::uint64_t>::max(),
                            acquire_semaphore, VK_NULL_HANDLE, &current_image_index_);
  if (result == VK_ERROR_OUT_OF_DATE_KHR) {
    need_rebuild_ = true;
  }
  return result;
}

auto Swapchain::Present() -> VkResult {
  if (swapchain_ == VK_NULL_HANDLE || images_.empty()) {
    return VK_ERROR_OUT_OF_DATE_KHR;
  }
  const VkSemaphore wait_semaphore = images_[current_image_index_].present_semaphore;
  const VkPresentInfoKHR present_info{
      .sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
      .waitSemaphoreCount = 1,
      .pWaitSemaphores = &wait_semaphore,
      .swapchainCount = 1,
      .pSwapchains = &swapchain_,
      .pImageIndices = &current_image_index_,
  };
  const VkResult result = vkQueuePresentKHR(queue_.queue, &present_info);
  if (result == VK_ERROR_OUT_OF_DATE_KHR) {
    need_rebuild_ = true;
  } else if (result != VK_SUCCESS && result != VK_SUBOPTIMAL_KHR) {
    ReportError("vkQueuePresentKHR failed ({})", VkResultName(result));
  }
  if (frames_in_flight_ > 0) {
    frame_resource_index_ = (frame_resource_index_ + 1) % frames_in_flight_;
  }
  return result;
}

}  // namespace vkw
