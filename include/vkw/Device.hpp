#pragma once

#include <array>
#include <cstdint>
#include <format>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "vkw/Instance.hpp"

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

// Queue family properties reported by the selected physical device.
struct QueueFamilyInfo {
  std::uint32_t family_index = 0;
  VkQueueFlags flags = 0;
  std::uint32_t queue_count = 0;
  std::uint32_t timestamp_valid_bits = 0;
  VkExtent3D min_image_transfer_granularity{};
};

// Explicit queue selection passed to Device::InitDevice(). Multiple selections
// may target the same family; their queue counts are aggregated.
struct QueueSelection {
  std::uint32_t family_index = 0;
  std::uint32_t queue_count = 1;
};

struct DeviceCreateInfo {
  // Required device extensions. VK_EXT_vertex_input_dynamic_state and
  // VK_EXT_shader_module_identifier are optional: the wrapper enables them
  // automatically when the selected device supports them.
  std::span<const char *const> device_extensions;
  // Requested queues used by the one-shot Init(). Empty selects one graphics +
  // compute queue. Ignored by the explicit SelectPhysicalDevice()/InitDevice()
  // flow.
  std::span<const QueueRequest> queues;
  // Optional pNext chain of feature structs (e.g. extension features such as
  // VkPhysicalDeviceMeshShaderFeaturesEXT). The chain is appended after the
  // core 1.1-1.4 feature structs, queried, and enabled when supported. The
  // pointed-to chain must stay alive from SelectPhysicalDevice() or
  // InitDevice() until InitDevice() returns.
  void *extra_features = nullptr;
};

// Owns one logical VkDevice, its per-device dispatcher table (VolkDeviceTable),
// queues, and device capability flags. Must be created from an Instance that
// outlives it; all device resources must be destroyed before the Device.
class Device final {
 public:
  Device() = default;
  Device(const Device &) = delete;
  auto operator=(const Device &) -> Device & = delete;
  ~Device();

  // One-shot initialization: select a physical device using create_info,
  // choose queues from create_info.queues, and create the logical device. Any
  // failure leaves the Device shut down.
  auto Init(const ::vkw::Instance &inst, const DeviceCreateInfo &create_info) -> VkResult;

  // One-shot initialization on an explicitly chosen physical device.
  auto Init(const ::vkw::Instance &inst, VkPhysicalDevice physical_dev,
            const DeviceCreateInfo &create_info) -> VkResult;

  // Two-phase initialization:
  //   1. SelectPhysicalDevice(): pick the physical device and inspect its
  //      extensions/features/queue families; no logical device yet.
  //   2. QueueFamilies(): inspect the selected physical device's queue families.
  //   3. InitDevice(selections): create the logical device with the chosen
  //      queues.
  auto SelectPhysicalDevice(const ::vkw::Instance &inst, const DeviceCreateInfo &create_info)
      -> VkResult;

  auto InitDevice(std::span<const QueueSelection> selections) -> VkResult;

  void Shutdown();

  // Calls vkDeviceWaitIdle when the device is valid.
  void WaitIdle() const;

  // Queries VkFormatProperties on the selected physical device.
  [[nodiscard]]
  auto FormatProperties(VkFormat format) const -> VkFormatProperties;

  // True when every feature bit in `features` is reported for `format`.
  [[nodiscard]]
  auto SupportsFormatFeatures(VkFormat format, VkFormatFeatureFlags features) const -> bool;

  // Queries the physical device's core features (available capabilities).
  [[nodiscard]]
  auto Features() const -> VkPhysicalDeviceFeatures;

  [[nodiscard]]
  auto Handle() const -> VkDevice {
    return dev_;
  }

  [[nodiscard]]
  auto DevTable() const -> const VolkDeviceTable & {
    return dev_table_;
  }

  // Convenience for raw calls: dev->vkDeviceWaitIdle(dev.Handle()).
  [[nodiscard]]
  auto operator->() const -> const VolkDeviceTable * {
    return &dev_table_;
  }

  [[nodiscard]]
  auto Inst() const -> const ::vkw::Instance & {
    return *inst_;
  }

  [[nodiscard]]
  auto InstTable() const -> const VolkInstanceTable & {
    return inst_->InstTable();
  }

  // True once the logical VkDevice exists; cleared by Shutdown().
  [[nodiscard]]
  explicit operator bool() const noexcept {
    return dev_ != VK_NULL_HANDLE;
  }

  [[nodiscard]]
  auto PhysicalDevice() const -> VkPhysicalDevice {
    return physical_dev_;
  }

  // Vulkan version reported by the selected physical device.
  [[nodiscard]]
  auto ApiVersion() const -> std::uint32_t {
    return api_version_;
  }

  [[nodiscard]]
  auto ValidationEnabled() const -> bool;

  [[nodiscard]]
  auto Properties() const -> const VkPhysicalDeviceProperties & {
    return properties_;
  }

  [[nodiscard]]
  auto QueueFamilies() const -> std::span<const QueueFamilyInfo> {
    return queue_families_;
  }

  // Resolved queue for `selection_index` passed to InitDevice() (or to Init()'s
  // automatic selection, ordered by family index). Returns an empty QueueInfo
  // when the index is out of range.
  [[nodiscard]]
  auto Queue(std::size_t selection_index, std::uint32_t queue_index = 0) const -> QueueInfo;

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
  auto HasDevExtension(const char *name) const -> bool;

  // True when the device supports and enabled VK_EXT_host_image_copy
  // (core Vulkan 1.4 feature `hostImageCopy`).
  [[nodiscard]]
  auto HostImageCopySupported() const -> bool {
    return host_image_copy_;
  }

  // True when the device supports and enabled VK_EXT_vertex_input_dynamic_state
  // (required only by GraphicsPipelineBuilder::DynamicVertexInput()).
  [[nodiscard]]
  auto VertexInputDynamicStateSupported() const -> bool {
    return vertex_input_dynamic_state_;
  }

  // True when the device supports and enabled VK_EXT_shader_module_identifier.
  [[nodiscard]]
  auto ShaderModuleIdentifierSupported() const -> bool {
    return shader_module_identifier_;
  }

  // True when the device supports and enabled the core descriptor indexing
  // bits needed for bindless descriptor arrays (descriptorIndexing,
  // runtimeDescriptorArray, descriptorBindingPartiallyBound,
  // shaderSampledImageArrayNonUniformIndexing and
  // descriptorBindingSampledImageUpdateAfterBind). These are queried from
  // VkPhysicalDeviceVulkan12Features and are not mandatory for Vulkan 1.4.
  [[nodiscard]]
  auto DescriptorIndexingSupported() const -> bool {
    return descriptor_indexing_;
  }

  // Algorithm UUID reported by VK_EXT_shader_module_identifier. Empty when
  // ShaderModuleIdentifierSupported() is false. Identifiers are only portable
  // between devices with the same algorithm UUID.
  [[nodiscard]]
  auto ShaderModuleIdentifierAlgorithmUUID() const -> std::span<const std::uint8_t> {
    return shader_module_identifier_ ? std::span(shader_module_identifier_algorithm_uuid_)
                                     : std::span<const std::uint8_t>{};
  }

 private:
  struct SelectionRange {
    std::size_t offset = 0;
    std::size_t queue_count = 0;
  };

  void SetupDeviceExtensions(const DeviceCreateInfo &create_info);

  const ::vkw::Instance *inst_ = nullptr;
  VkPhysicalDevice physical_dev_ = VK_NULL_HANDLE;
  VkDevice dev_ = VK_NULL_HANDLE;
  VolkDeviceTable dev_table_{};
  std::uint32_t api_version_ = 0;
  bool host_image_copy_ = false;
  bool vertex_input_dynamic_state_available_ = false;
  bool vertex_input_dynamic_state_ = false;
  bool shader_module_identifier_available_ = false;
  bool shader_module_identifier_ = false;
  bool descriptor_indexing_available_ = false;
  bool descriptor_indexing_ = false;
  std::array<std::uint8_t, VK_UUID_SIZE> shader_module_identifier_algorithm_uuid_{};
  VkPhysicalDeviceProperties properties_{};
  void *extra_features_ = nullptr;
  std::vector<std::string> enabled_extensions_;
  std::vector<QueueFamilyInfo> queue_families_;
  std::vector<SelectionRange> selection_ranges_;
  std::vector<QueueInfo> queues_;
};

// Formats an error / warning and submits it directly to the owning instance's
// diagnostic sink. Invalid devices are ignored.
template <typename... Args>
void ReportError(const Device &dev, std::format_string<Args...> fmt, Args &&...args) {
  const auto message = std::format(fmt, std::forward<Args>(args)...);
  detail::SubmitDebugMessage(static_cast<bool>(dev) ? &dev.Inst() : nullptr,
                             VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT,
                             VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT, message.c_str());
}

template <typename... Args>
void ReportWarning(const Device &dev, std::format_string<Args...> fmt, Args &&...args) {
  const auto message = std::format(fmt, std::forward<Args>(args)...);
  detail::SubmitDebugMessage(static_cast<bool>(dev) ? &dev.Inst() : nullptr,
                             VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT,
                             VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT, message.c_str());
}

}  // namespace vkw
