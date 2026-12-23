#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "vkw/Common.hpp"
#include "vkw/DebugUtils.hpp"

#include <volk.h>

namespace vkw {

// Entry for VK_EXT_layer_settings chained into vkCreateInstance(). `values`
// points to an array of `value_count` values of `type` and must stay alive
// until Instance::Init() returns.
struct LayerSetting {
  const char *layer_name = nullptr;
  const char *setting_name = nullptr;
  VkLayerSettingTypeEXT type = VK_LAYER_SETTING_TYPE_STRING_EXT;
  std::uint32_t value_count = 0;
  const void *values = nullptr;
};

struct InstanceCreateInfo {
  const char *app_name = "vkwrap";
  std::uint32_t app_version = 1;
  // Platform surface extensions needed to create a window surface
  // (e.g. VK_KHR_surface + VK_KHR_win32_surface).
  std::span<const char *const> instance_extensions;
#ifndef NDEBUG
  bool enable_validation = true;
#else
  bool enable_validation = false;
#endif
  // Extra instance layers to enable on top of the validation layer (e.g.
  // "VK_LAYER_LUNARG_screenshot"). Missing requested layers fail Init().
  std::span<const char *const> instance_layers;
  // Extra VK_EXT_layer_settings entries. Instance provisions the extension and
  // chains them together with its validation layer settings.
  std::span<const LayerSetting> layer_settings;
  // Optional application diagnostics outlet (framework errors/warnings with
  // an instance/device context, plus forwarded debug-messenger messages).
  // Null callback keeps the default debug-utils/stderr routing.
  DiagnosticSink diagnostic_sink;
};

namespace detail {

// Process-wide volk initialization (only global loader functions are loaded
// once; instance/device tables are loaded per object).
auto EnsureVolkInitialized() -> VkResult;

// Loads a per-instance function table. Serialized with device-table loading
// because volkLoadInstanceTable updates a volk-internal global.
void LoadInstanceTable(VolkInstanceTable *table, VkInstance inst);

// Loads a per-device function table using the owning instance's
// vkGetDeviceProcAddr, serialized against LoadInstanceTable().
void LoadDeviceTable(const VolkInstanceTable &inst_table, VolkDeviceTable *table, VkDevice dev);

}  // namespace detail

// Owns the Vulkan 1.4 instance, optional debug messenger, and the
// instance-level dispatcher table (VolkInstanceTable). Physical devices are
// enumerated through it; logical devices are represented by Device and must
// not outlive this Instance.
class Instance final {
 public:
  Instance() = default;
  Instance(const Instance &) = delete;
  auto operator=(const Instance &) -> Instance & = delete;
  ~Instance();

  // Creates the VkInstance (and debug messenger) and loads the instance table.
  // Any failure leaves the Instance shut down.
  auto Init(const InstanceCreateInfo &create_info) -> VkResult;
  void Shutdown();

  [[nodiscard]]
  auto Handle() const -> VkInstance {
    return inst_;
  }

  [[nodiscard]]
  auto InstTable() const -> const VolkInstanceTable & {
    return inst_table_;
  }

  // Convenience for raw calls: inst->vk... routed through this instance's table.
  [[nodiscard]]
  auto operator->() const -> const VolkInstanceTable * {
    return &inst_table_;
  }

  // True once the VkInstance exists; cleared by Shutdown().
  [[nodiscard]]
  explicit operator bool() const noexcept {
    return inst_ != VK_NULL_HANDLE;
  }

  // Version requested for the instance (always Vulkan 1.4).
  [[nodiscard]]
  auto ApiVersion() const -> std::uint32_t {
    return api_version_;
  }

  [[nodiscard]]
  auto ValidationEnabled() const -> bool {
    return validation_enabled_;
  }

  // Diagnostics outlet supplied at Init() (empty when none was given).
  [[nodiscard]]
  auto Diagnostics() const -> const DiagnosticSink & {
    return diagnostic_sink_;
  }

  [[nodiscard]]
  auto HasInstExtension(const char *name) const -> bool;

  // Enumerates physical devices visible to this instance. Returns an empty
  // vector on failure.
  [[nodiscard]]
  auto PhysicalDevices() const -> std::vector<VkPhysicalDevice>;

 private:
  VkInstance inst_ = VK_NULL_HANDLE;
  VkDebugUtilsMessengerEXT debug_messenger_ = VK_NULL_HANDLE;
  DiagnosticSink diagnostic_sink_;
  VolkInstanceTable inst_table_{};
  std::uint32_t api_version_ = 0;
  bool validation_enabled_ = false;
  std::vector<std::string> enabled_extensions_;
};

}  // namespace vkw
