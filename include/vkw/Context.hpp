#pragma once

#include <array>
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

// Queue family properties reported by the selected physical device.
struct QueueFamilyInfo {
  std::uint32_t family_index = 0;
  VkQueueFlags flags = 0;
  std::uint32_t queue_count = 0;
  std::uint32_t timestamp_valid_bits = 0;
  VkExtent3D min_image_transfer_granularity{};
};

// Explicit queue selection passed to Context::InitDevice(). Multiple
// selections may target the same family; their queue counts are aggregated.
struct QueueSelection {
  std::uint32_t family_index = 0;
  std::uint32_t queue_count = 1;
};

// Entry for VK_EXT_layer_settings chained into vkCreateInstance(). `values`
// points to an array of `value_count` values of `type` and must stay alive
// until Context::Init()/InitInstance() returns.
struct LayerSetting {
  const char *layer_name = nullptr;
  const char *setting_name = nullptr;
  VkLayerSettingTypeEXT type = VK_LAYER_SETTING_TYPE_STRING_EXT;
  std::uint32_t value_count = 0;
  const void *values = nullptr;
};

struct ContextCreateInfo {
  const char *app_name = "vkwrap";
  std::uint32_t app_version = 1;
  // Platform surface extensions needed to create a window surface
  // (e.g. VK_KHR_surface + VK_KHR_win32_surface).
  std::span<const char *const> instance_extensions;
  // Required device extensions. VK_EXT_vertex_input_dynamic_state is optional:
  // the wrapper enables it automatically when the selected device supports it
  // (query VertexInputDynamicStateSupported()).
  std::span<const char *const> device_extensions;
  // Requested queues used by the one-shot Init(). Empty selects one graphics +
  // compute queue. Ignored by the explicit InitInstance()/InitDevice() flow.
  std::span<const QueueRequest> queues;
  // Optional pNext chain of feature structs (e.g. extension features such as
  // VkPhysicalDeviceMeshShaderFeaturesEXT). The chain is appended after the
  // core 1.1-1.4 feature structs, queried, and enabled when supported.
  // In the two-phase flow the pointed-to chain must stay alive from
  // InitInstance() until InitDevice() returns.
  void *extra_features = nullptr;
#ifndef NDEBUG
  bool enable_validation = true;
#else
  bool enable_validation = false;
#endif
  // Extra instance layers to enable on top of the validation layer (e.g.
  // "VK_LAYER_LUNARG_screenshot"). Missing requested layers fail Init().
  std::span<const char *const> instance_layers;
  // Extra VK_EXT_layer_settings entries. Context provisions the extension and
  // chains them together with its validation layer settings.
  std::span<const LayerSetting> layer_settings;
};

// Owns the Vulkan 1.4 instance, physical device, logical device and queues.
// The wrapper is fixed on Vulkan 1.4 and requires its mandatory core feature
// set: dynamic rendering, synchronization2, timeline semaphores, buffer device
// address, scalar block layout, maintenance 4/5/6 and push descriptors.
// Optional capabilities (descriptor indexing, shader draw parameters,
// VK_EXT_host_image_copy and VK_EXT_vertex_input_dynamic_state) are queried
// and enabled when supported.
class Context final {
 public:
  Context() = default;
  Context(const Context &) = delete;
  auto operator=(const Context &) -> Context & = delete;
  ~Context();

  // One-shot initialization: instance + physical device + automatic queue
  // selection from ContextCreateInfo::queues + logical device. Any failure
  // leaves the Context shut down.
  auto Init(const ContextCreateInfo &create_info) -> VkResult;

  // Two-phase explicit initialization:
  //   1. InitInstance(): create the VkInstance (and debug messenger) and select
  //      the physical device; no logical device or queues are created yet.
  //   2. QueueFamilies(): inspect the physical device's queue families.
  //   3. InitDevice(selections): create the logical device with the user's
  //      chosen queues. On failure the instance/physical-device state stays
  //      intact so the caller can retry with different selections or call
  //      Shutdown().
  auto InitInstance(const ContextCreateInfo &create_info) -> VkResult;

  [[nodiscard]]
  auto QueueFamilies() const -> std::span<const QueueFamilyInfo> {
    return queue_families_;
  }

  auto InitDevice(std::span<const QueueSelection> selections) -> VkResult;

  // Resolved queue for `selection_index` passed to InitDevice() (or to Init()'s
  // automatic selection, ordered by family index). Returns an empty QueueInfo
  // when the index is out of range.
  [[nodiscard]]
  auto Queue(std::size_t selection_index, std::uint32_t queue_index = 0) const -> QueueInfo;

  void Shutdown();

  [[nodiscard]]
  auto Instance() const -> VkInstance {
    return instance_;
  }

  // True once the instance exists (after Init()/InitInstance()); cleared by
  // Shutdown(). A failed InitDevice() in two-phase init leaves this true.
  [[nodiscard]]
  explicit operator bool() const noexcept {
    return instance_ != VK_NULL_HANDLE;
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
    return shader_module_identifier_
               ? std::span<const std::uint8_t>(shader_module_identifier_algorithm_uuid_)
               : std::span<const std::uint8_t>{};
  }

 private:
  struct SelectionRange {
    std::size_t offset = 0;
    std::size_t queue_count = 0;
  };

  auto SetupDeviceExtensions(const ContextCreateInfo &create_info) -> VkResult;
  auto CreateInstance(const ContextCreateInfo &create_info) -> VkResult;
  auto SelectPhysicalDevice(std::span<const QueueRequest> queue_requests) -> VkResult;

  VkInstance instance_ = VK_NULL_HANDLE;
  VkDebugUtilsMessengerEXT debug_messenger_ = VK_NULL_HANDLE;
  VkPhysicalDevice physical_device_ = VK_NULL_HANDLE;
  VkDevice device_ = VK_NULL_HANDLE;
  std::uint32_t api_version_ = 0;
  std::uint32_t device_api_version_ = 0;
  bool validation_enabled_ = false;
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

}  // namespace vkw
