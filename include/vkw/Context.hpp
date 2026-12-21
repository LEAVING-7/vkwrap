#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "vkw/Common.hpp"

#include <volk.h>

namespace vkw {

struct QueueInfo {
  std::uint32_t family_index = 0;
  std::uint32_t queue_index = 0;
  VkQueue queue = VK_NULL_HANDLE;
};

struct QueueRequest {
  VkQueueFlags flags = VK_QUEUE_GRAPHICS_BIT;
  std::uint32_t count = 1;
};

struct ContextCreateInfo {
  const char *app_name = "vkwrap";
  std::uint32_t app_version = 1;
  // Platform surface extensions needed to create a window surface
  // (e.g. VK_KHR_surface + VK_KHR_win32_surface).
  std::span<const char *const> instance_extensions;
  // Required device extensions. VK_EXT_vertex_input_dynamic_state is always
  // required by the wrapper and appended automatically.
  std::span<const char *const> device_extensions;
  // Requested queues. Empty selects one graphics + compute queue.
  std::span<const QueueRequest> queues;
  // Optional pNext chain of feature structs (e.g. extension features such as
  // VkPhysicalDeviceMeshShaderFeaturesEXT). The chain is appended after the
  // core 1.1-1.4 feature structs, queried, and enabled when supported.
  void *extra_features = nullptr;
#ifndef NDEBUG
  bool enable_validation = true;
#else
  bool enable_validation = false;
#endif
};

// Owns the Vulkan 1.4 instance, physical device, logical device and queues.
// The wrapper is fixed on Vulkan 1.4 and requires its modern core feature set:
// dynamic rendering, synchronization2, timeline semaphores, descriptor
// indexing, buffer device address, scalar block layout, maintenance 4/5/6 and
// push descriptors, plus VK_EXT_vertex_input_dynamic_state.
class Context final {
 public:
  Context() = default;
  Context(const Context &) = delete;
  auto operator=(const Context &) -> Context & = delete;
  ~Context();

  auto Init(const ContextCreateInfo &create_info) -> VkResult;
  void Shutdown();

  [[nodiscard]]
  auto Instance() const -> VkInstance {
    return instance_;
  }

  [[nodiscard]]
  auto PhysicalDevice() const -> VkPhysicalDevice {
    return physical_device_;
  }

  [[nodiscard]]
  auto Device() const -> VkDevice {
    return device_;
  }

  // Version requested for the instance (always Vulkan 1.4).
  [[nodiscard]]
  auto ApiVersion() const -> std::uint32_t {
    return api_version_;
  }

  // Vulkan version reported by the selected physical device.
  [[nodiscard]]
  auto DeviceApiVersion() const -> std::uint32_t {
    return device_api_version_;
  }

  [[nodiscard]]
  auto ValidationEnabled() const -> bool {
    return validation_enabled_;
  }

  [[nodiscard]]
  auto Properties() const -> const VkPhysicalDeviceProperties & {
    return properties_;
  }

  [[nodiscard]]
  auto Queues() const -> std::span<const QueueInfo> {
    return queues_;
  }

  // First resolved queue whose family supports all bits in `flags`.
  // Returns an empty QueueInfo (queue == VK_NULL_HANDLE) when none matches.
  [[nodiscard]]
  auto QueueFor(VkQueueFlags flags) const -> QueueInfo;

  [[nodiscard]]
  auto GraphicsQueue() const -> QueueInfo {
    return QueueFor(VK_QUEUE_GRAPHICS_BIT);
  }

  [[nodiscard]]
  auto ComputeQueue() const -> QueueInfo {
    return QueueFor(VK_QUEUE_COMPUTE_BIT);
  }

  [[nodiscard]]
  auto HasDeviceExtension(const char *name) const -> bool;

  // True when the device supports and enabled VK_EXT_host_image_copy
  // (core Vulkan 1.4 feature `hostImageCopy`).
  [[nodiscard]]
  auto HostImageCopySupported() const -> bool {
    return host_image_copy_;
  }

 private:
  auto InitInternal(const ContextCreateInfo &create_info) -> VkResult;
  auto CreateInstance(const ContextCreateInfo &create_info) -> VkResult;
  auto SelectPhysicalDevice(const ContextCreateInfo &create_info) -> VkResult;
  auto CreateDevice(const ContextCreateInfo &create_info) -> VkResult;

  VkInstance instance_ = VK_NULL_HANDLE;
  VkDebugUtilsMessengerEXT debug_messenger_ = VK_NULL_HANDLE;
  VkPhysicalDevice physical_device_ = VK_NULL_HANDLE;
  VkDevice device_ = VK_NULL_HANDLE;
  std::uint32_t api_version_ = 0;
  std::uint32_t device_api_version_ = 0;
  bool validation_enabled_ = false;
  bool host_image_copy_ = false;
  VkPhysicalDeviceProperties properties_{};
  std::vector<std::string> enabled_extensions_;
  std::vector<VkQueueFlags> queue_family_flags_;
  std::vector<QueueInfo> queues_;
};

}  // namespace vkw
