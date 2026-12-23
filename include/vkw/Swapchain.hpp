#pragma once

#include <cstdint>
#include <vector>

#include "vkw/Common.hpp"
#include "vkw/Context.hpp"

#include <volk.h>

namespace vkw {

// Owns the VkSwapchainKHR and the two independent synchronization counts:
//   - swapchain images (presentation parallelism, preferably 3), each with its
//     own binary present semaphore because acquire can return images out of
//     order and present consumes a semaphore per specific image;
//   - in-flight CPU slots (frames in flight, default 2), each with its own
//     binary acquire semaphore signaled by vkAcquireNextImageKHR.
// Timeline semaphore state for frame pacing lives in FrameSync.
class Swapchain final {
 public:
  Swapchain() = default;
  Swapchain(const Swapchain &) = delete;
  auto operator=(const Swapchain &) -> Swapchain & = delete;
  ~Swapchain();

  auto Init(VkPhysicalDevice physical_device, VkDevice device, const QueueInfo &queue,
            VkSurfaceKHR surface, VkExtent2D window_extent, bool vsync = true,
            std::uint32_t preferred_frames_in_flight = 2) -> VkResult;
  // Waits for the queue to go idle, destroys the old swapchain resources and
  // creates a new one with the requested extent / vsync setting.
  auto Recreate(VkExtent2D window_extent, bool vsync = true) -> VkResult;
  void Shutdown();

  // Acquires the next image. On VK_ERROR_OUT_OF_DATE_KHR NeedRebuild() is set
  // and the caller should skip rendering this frame.
  auto AcquireNextImage() -> VkResult;
  // Presents the last acquired image and advances the frame-resource index.
  auto Present() -> VkResult;

  void RequestRebuild() { need_rebuild_ = true; }

  [[nodiscard]]
  auto NeedRebuild() const -> bool {
    return need_rebuild_;
  }

  [[nodiscard]]
  explicit operator bool() const noexcept {
    return swapchain_ != VK_NULL_HANDLE;
  }

  [[nodiscard]]
  auto Image() const -> VkImage {
    return images_.empty() ? VK_NULL_HANDLE : images_[current_image_index_].image;
  }

  [[nodiscard]]
  auto ImageView() const -> VkImageView {
    return images_.empty() ? VK_NULL_HANDLE : images_[current_image_index_].image_view;
  }

  [[nodiscard]]
  auto Format() const -> VkFormat {
    return format_;
  }

  [[nodiscard]]
  auto Extent() const -> VkExtent2D {
    return extent_;
  }

  [[nodiscard]]
  auto ImageCount() const -> std::uint32_t {
    return image_count_;
  }

  [[nodiscard]]
  auto FramesInFlight() const -> std::uint32_t {
    return frames_in_flight_;
  }

  [[nodiscard]]
  auto FrameResourceIndex() const -> std::uint32_t {
    return frame_resource_index_;
  }

  [[nodiscard]]
  auto CurrentImageIndex() const -> std::uint32_t {
    return current_image_index_;
  }

  [[nodiscard]]
  auto AcquireSemaphore() const -> VkSemaphore {
    return slots_.empty() ? VK_NULL_HANDLE : slots_[frame_resource_index_].acquire_semaphore;
  }

  [[nodiscard]]
  auto PresentSemaphore() const -> VkSemaphore {
    return images_.empty() ? VK_NULL_HANDLE : images_[current_image_index_].present_semaphore;
  }

  [[nodiscard]]
  auto VSync() const -> bool {
    return vsync_;
  }

 private:
  struct SwapchainImage {
    VkImage image = VK_NULL_HANDLE;
    VkImageView image_view = VK_NULL_HANDLE;
    VkSemaphore present_semaphore = VK_NULL_HANDLE;
  };

  struct InFlightSlot {
    VkSemaphore acquire_semaphore = VK_NULL_HANDLE;
  };

  auto InitResources(VkExtent2D window_extent, bool vsync) -> VkResult;
  void DestroyResources();

  VkPhysicalDevice physical_device_ = VK_NULL_HANDLE;
  VkDevice device_ = VK_NULL_HANDLE;
  QueueInfo queue_{};
  VkSurfaceKHR surface_ = VK_NULL_HANDLE;
  VkSwapchainKHR swapchain_ = VK_NULL_HANDLE;
  VkFormat format_ = VK_FORMAT_UNDEFINED;
  VkExtent2D extent_{};
  std::vector<SwapchainImage> images_;
  std::vector<InFlightSlot> slots_;
  std::uint32_t image_count_ = 0;
  std::uint32_t frames_in_flight_ = 0;
  std::uint32_t preferred_frames_in_flight_ = 2;
  std::uint32_t frame_resource_index_ = 0;
  std::uint32_t current_image_index_ = 0;
  bool need_rebuild_ = false;
  bool vsync_ = true;
};

}  // namespace vkw
