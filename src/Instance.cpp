#include "vkw/Instance.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <format>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "vkw/Assert.hpp"
#include "vkw/DebugUtils.hpp"
#include "vkw/Enumerate.hpp"

namespace vkw {
namespace {

constexpr const char *kValidationLayerName = "VK_LAYER_KHRONOS_validation";

std::once_flag g_volk_once;
VkResult g_volk_result = VK_ERROR_INITIALIZATION_FAILED;
std::mutex g_volk_table_mutex;

auto HasExtension(const std::vector<VkExtensionProperties> &available, const char *name) -> bool {
  return std::any_of(available.begin(), available.end(),
                     [name](const VkExtensionProperties &ext) -> bool {
                       return std::strcmp(ext.extensionName, name) == 0;
                     });
}

auto EnumerateInstanceExtensions() -> std::vector<VkExtensionProperties> {
  std::vector<VkExtensionProperties> extensions;
  VKW_ASSERT(EnumerateVector(extensions, vkEnumerateInstanceExtensionProperties, nullptr)
             == VK_SUCCESS);
  return extensions;
}

auto HasLayer(const char *name) -> bool {
  std::vector<VkLayerProperties> layers;
  VKW_ASSERT(EnumerateVector(layers, vkEnumerateInstanceLayerProperties) == VK_SUCCESS);
  return std::any_of(layers.begin(), layers.end(), [name](const VkLayerProperties &layer) -> bool {
    return std::strcmp(layer.layerName, name) == 0;
  });
}

auto HasLayerExtension(const char *layer_name, const char *extension_name) -> bool {
  std::vector<VkExtensionProperties> extensions;
  VKW_ASSERT(EnumerateVector(extensions, vkEnumerateInstanceExtensionProperties, layer_name)
             == VK_SUCCESS);
  return HasExtension(extensions, extension_name);
}

VKAPI_ATTR auto VKAPI_CALL DebugCallback(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                                         VkDebugUtilsMessageTypeFlagsEXT /*type*/,
                                         const VkDebugUtilsMessengerCallbackDataEXT *data,
                                         void * /*user_data*/) -> VkBool32 {
  const char *message = data != nullptr && data->pMessage != nullptr ? data->pMessage : "(null)";
  const char *id =
      data != nullptr && data->pMessageIdName != nullptr ? data->pMessageIdName : "debug";
  if ((static_cast<std::uint32_t>(severity)
       & static_cast<std::uint32_t>(VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT))
      != 0) {
    std::fprintf(stderr, "VK[%s] %s\n", id, message);
  } else if ((static_cast<std::uint32_t>(severity)
              & static_cast<std::uint32_t>(VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT))
             != 0) {
    std::fprintf(stderr, "VK[%s] %s\n", id, message);
  }
  return VK_FALSE;
}

// Validation layer settings chained through VK_EXT_layer_settings when the
// extension is available.
struct ValidationSettings {
  VkBool32 fine_grained_locking{VK_TRUE};
  VkBool32 validate_core{VK_TRUE};
  VkBool32 check_image_layout{VK_TRUE};
  VkBool32 check_command_buffer{VK_TRUE};
  VkBool32 check_object_in_use{VK_TRUE};
  VkBool32 check_query{VK_TRUE};
  VkBool32 check_shaders{VK_TRUE};
  VkBool32 check_shaders_caching{VK_TRUE};
  VkBool32 unique_handles{VK_TRUE};
  VkBool32 object_lifetime{VK_TRUE};
  VkBool32 stateless_param{VK_TRUE};
  std::vector<const char *> debug_action{"VK_DBG_LAYER_ACTION_LOG_MSG"};
  std::vector<const char *> report_flags{"error", "warn"};
  std::vector<const char *> message_id_filter{"WARNING-legacy-gpdp2"};
  std::vector<VkLayerSettingEXT> layer_settings;
  VkLayerSettingsCreateInfoEXT create_info{
      .sType = VK_STRUCTURE_TYPE_LAYER_SETTINGS_CREATE_INFO_EXT,
  };

  auto BuildPNextChain() -> void * {
    layer_settings = {
        {.pLayerName = kValidationLayerName,
         .pSettingName = "fine_grained_locking",
         .type = VK_LAYER_SETTING_TYPE_BOOL32_EXT,
         .valueCount = 1,
         .pValues = &fine_grained_locking},
        {.pLayerName = kValidationLayerName,
         .pSettingName = "validate_core",
         .type = VK_LAYER_SETTING_TYPE_BOOL32_EXT,
         .valueCount = 1,
         .pValues = &validate_core},
        {.pLayerName = kValidationLayerName,
         .pSettingName = "check_image_layout",
         .type = VK_LAYER_SETTING_TYPE_BOOL32_EXT,
         .valueCount = 1,
         .pValues = &check_image_layout},
        {.pLayerName = kValidationLayerName,
         .pSettingName = "check_command_buffer",
         .type = VK_LAYER_SETTING_TYPE_BOOL32_EXT,
         .valueCount = 1,
         .pValues = &check_command_buffer},
        {.pLayerName = kValidationLayerName,
         .pSettingName = "check_object_in_use",
         .type = VK_LAYER_SETTING_TYPE_BOOL32_EXT,
         .valueCount = 1,
         .pValues = &check_object_in_use},
        {.pLayerName = kValidationLayerName,
         .pSettingName = "check_query",
         .type = VK_LAYER_SETTING_TYPE_BOOL32_EXT,
         .valueCount = 1,
         .pValues = &check_query},
        {.pLayerName = kValidationLayerName,
         .pSettingName = "check_shaders",
         .type = VK_LAYER_SETTING_TYPE_BOOL32_EXT,
         .valueCount = 1,
         .pValues = &check_shaders},
        {.pLayerName = kValidationLayerName,
         .pSettingName = "check_shaders_caching",
         .type = VK_LAYER_SETTING_TYPE_BOOL32_EXT,
         .valueCount = 1,
         .pValues = &check_shaders_caching},
        {.pLayerName = kValidationLayerName,
         .pSettingName = "unique_handles",
         .type = VK_LAYER_SETTING_TYPE_BOOL32_EXT,
         .valueCount = 1,
         .pValues = &unique_handles},
        {.pLayerName = kValidationLayerName,
         .pSettingName = "object_lifetime",
         .type = VK_LAYER_SETTING_TYPE_BOOL32_EXT,
         .valueCount = 1,
         .pValues = &object_lifetime},
        {.pLayerName = kValidationLayerName,
         .pSettingName = "stateless_param",
         .type = VK_LAYER_SETTING_TYPE_BOOL32_EXT,
         .valueCount = 1,
         .pValues = &stateless_param},
        {.pLayerName = kValidationLayerName,
         .pSettingName = "debug_action",
         .type = VK_LAYER_SETTING_TYPE_STRING_EXT,
         .valueCount = static_cast<std::uint32_t>(debug_action.size()),
         .pValues = reinterpret_cast<const void *>(debug_action.data())},
        {.pLayerName = kValidationLayerName,
         .pSettingName = "report_flags",
         .type = VK_LAYER_SETTING_TYPE_STRING_EXT,
         .valueCount = static_cast<std::uint32_t>(report_flags.size()),
         .pValues = reinterpret_cast<const void *>(report_flags.data())},
        {.pLayerName = kValidationLayerName,
         .pSettingName = "message_id_filter",
         .type = VK_LAYER_SETTING_TYPE_STRING_EXT,
         .valueCount = static_cast<std::uint32_t>(message_id_filter.size()),
         .pValues = reinterpret_cast<const void *>(message_id_filter.data())},
    };
    create_info.settingCount = static_cast<std::uint32_t>(layer_settings.size());
    create_info.pSettings = layer_settings.data();
    return &create_info;
  }
};

}  // namespace

namespace detail {

auto EnsureVolkInitialized() -> VkResult {
  std::call_once(g_volk_once, [] { g_volk_result = volkInitialize(); });
  return g_volk_result;
}

void LoadInstanceTable(VolkInstanceTable *table, VkInstance inst) {
  std::lock_guard lock(g_volk_table_mutex);
  volkLoadInstanceTable(table, inst);
}

void LoadDeviceTable(const VolkInstanceTable &inst_table, VolkDeviceTable *table, VkDevice dev) {
  std::lock_guard lock(g_volk_table_mutex);
  if (inst_table.vkGetDeviceProcAddr != nullptr) {
    // volkLoadDeviceTable reads the volk-global vkGetDeviceProcAddr, which
    // another instance could have overwritten. Restore this instance's pointer.
    ::vkGetDeviceProcAddr = inst_table.vkGetDeviceProcAddr;
  }
  volkLoadDeviceTable(table, dev);
}

}  // namespace detail

Instance::~Instance() { Shutdown(); }

auto Instance::Init(const InstanceCreateInfo &create_info) -> VkResult {
  Shutdown();
  VkResult result = detail::EnsureVolkInitialized();
  if (result != VK_SUCCESS) {
    ReportError("volkInitialize failed ({})", VkResultName(result));
    return result;
  }

  std::uint32_t loader_version = VK_API_VERSION_1_0;
  if (vkEnumerateInstanceVersion != nullptr) {
    VKW_ASSERT(vkEnumerateInstanceVersion(&loader_version) == VK_SUCCESS);
  }
  if (loader_version < VK_API_VERSION_1_4) {
    ReportError("Vulkan 1.4 loader required, found {}.{}.{}", VK_VERSION_MAJOR(loader_version),
                VK_VERSION_MINOR(loader_version), VK_VERSION_PATCH(loader_version));
    return VK_ERROR_INCOMPATIBLE_DRIVER;
  }
  api_version_ = VK_API_VERSION_1_4;

  const auto available_extensions = EnumerateInstanceExtensions();
  std::vector<const char *> instance_extensions;
  instance_extensions.reserve(create_info.instance_extensions.size() + 2);
  for (const char *name : create_info.instance_extensions) {
    VKW_ASSERT(name != nullptr);
    if (!HasExtension(available_extensions, name)) {
      ReportError("instance extension {} is not available", name);
      return VK_ERROR_EXTENSION_NOT_PRESENT;
    }
    instance_extensions.push_back(name);
  }

  const bool debug_utils_available =
      HasExtension(available_extensions, VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
  if (debug_utils_available) {
    const bool already_enabled = std::any_of(
        instance_extensions.begin(), instance_extensions.end(), [](const char *name) -> bool {
          return std::strcmp(name, VK_EXT_DEBUG_UTILS_EXTENSION_NAME) == 0;
        });
    if (!already_enabled) {
      instance_extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    }
  }

  bool validation_requested = create_info.enable_validation;
  std::vector<const char *> instance_layers;
  if (validation_requested) {
    if (HasLayer(kValidationLayerName)) {
      instance_layers.push_back(kValidationLayerName);
    } else {
      ReportWarning("validation layer {} not installed; running without validation",
                    kValidationLayerName);
      validation_requested = false;
    }
  }
  for (const char *name : create_info.instance_layers) {
    VKW_ASSERT(name != nullptr);
    if (!HasLayer(name)) {
      ReportError("instance layer {} is not installed", name);
      return VK_ERROR_LAYER_NOT_PRESENT;
    }
    const bool already_enabled = std::any_of(
        instance_layers.begin(), instance_layers.end(),
        [name](const char *enabled) -> bool { return std::strcmp(enabled, name) == 0; });
    if (!already_enabled) {
      instance_layers.push_back(name);
    }
  }

  bool layer_settings_available =
      HasExtension(available_extensions, VK_EXT_LAYER_SETTINGS_EXTENSION_NAME);
  if (!layer_settings_available) {
    for (const char *layer : instance_layers) {
      if (HasLayerExtension(layer, VK_EXT_LAYER_SETTINGS_EXTENSION_NAME)) {
        layer_settings_available = true;
        break;
      }
    }
  }
  if (!create_info.layer_settings.empty() && !layer_settings_available) {
    ReportError("VK_EXT_layer_settings is not available for the requested instance layers");
    return VK_ERROR_EXTENSION_NOT_PRESENT;
  }
  const bool use_layer_settings =
      layer_settings_available && (validation_requested || !create_info.layer_settings.empty());
  ValidationSettings validation_settings;
  void *instance_pnext = nullptr;
  if (use_layer_settings) {
    const bool already_enabled = std::any_of(
        instance_extensions.begin(), instance_extensions.end(), [](const char *name) -> bool {
          return std::strcmp(name, VK_EXT_LAYER_SETTINGS_EXTENSION_NAME) == 0;
        });
    if (!already_enabled) {
      instance_extensions.push_back(VK_EXT_LAYER_SETTINGS_EXTENSION_NAME);
    }
    if (validation_requested) {
      (void)validation_settings.BuildPNextChain();
    }
    for (const LayerSetting &setting : create_info.layer_settings) {
      VKW_ASSERT(setting.layer_name != nullptr);
      VKW_ASSERT(setting.setting_name != nullptr);
      VKW_ASSERT(setting.value_count > 0);
      VKW_ASSERT(setting.values != nullptr);
      validation_settings.layer_settings.push_back(VkLayerSettingEXT{
          .pLayerName = setting.layer_name,
          .pSettingName = setting.setting_name,
          .type = setting.type,
          .valueCount = setting.value_count,
          .pValues = setting.values,
      });
    }
    if (!validation_settings.layer_settings.empty()) {
      validation_settings.create_info.settingCount =
          static_cast<std::uint32_t>(validation_settings.layer_settings.size());
      validation_settings.create_info.pSettings = validation_settings.layer_settings.data();
      instance_pnext = &validation_settings.create_info;
    }
  }

  const VkApplicationInfo application_info{
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .pApplicationName = create_info.app_name != nullptr ? create_info.app_name : "vkwrap",
      .applicationVersion = create_info.app_version,
      .pEngineName = "vkwrap",
      .engineVersion = 1,
      .apiVersion = api_version_,
  };
  const VkInstanceCreateInfo inst_info{
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pNext = instance_pnext,
      .pApplicationInfo = &application_info,
      .enabledLayerCount = static_cast<std::uint32_t>(instance_layers.size()),
      .ppEnabledLayerNames = instance_layers.data(),
      .enabledExtensionCount = static_cast<std::uint32_t>(instance_extensions.size()),
      .ppEnabledExtensionNames = instance_extensions.data(),
  };
  if (const VkResult create_result = vkCreateInstance(&inst_info, nullptr, &inst_);
      create_result != VK_SUCCESS) {
    inst_ = VK_NULL_HANDLE;
    ReportError("vkCreateInstance failed ({})", VkResultName(create_result));
    return create_result;
  }
  detail::LoadInstanceTable(&inst_table_, inst_);

  enabled_extensions_.clear();
  enabled_extensions_.reserve(instance_extensions.size());
  for (const char *name : instance_extensions) {
    enabled_extensions_.emplace_back(name);
  }

  validation_enabled_ = validation_requested;
  if (debug_utils_available && inst_table_.vkCreateDebugUtilsMessengerEXT != nullptr) {
    const VkDebugUtilsMessengerCreateInfoEXT messenger_info{
        .sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT,
        .messageSeverity = static_cast<VkDebugUtilsMessageSeverityFlagsEXT>(
                               VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT)
                           | static_cast<VkDebugUtilsMessageSeverityFlagsEXT>(
                               VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT),
        .messageType = static_cast<VkDebugUtilsMessageTypeFlagsEXT>(
                           VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT)
                       | static_cast<VkDebugUtilsMessageTypeFlagsEXT>(
                           VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT)
                       | static_cast<VkDebugUtilsMessageTypeFlagsEXT>(
                           VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT),
        .pfnUserCallback = DebugCallback,
    };
    if (const VkResult messenger_result = inst_table_.vkCreateDebugUtilsMessengerEXT(
            inst_, &messenger_info, nullptr, &debug_messenger_);
        messenger_result != VK_SUCCESS) {
      debug_messenger_ = VK_NULL_HANDLE;
      std::fprintf(stderr, "[vkw][warn] vkCreateDebugUtilsMessengerEXT failed (%s)\n",
                   VkResultName(messenger_result));
    }
  }
  return VK_SUCCESS;
}

void Instance::Shutdown() {
  if (debug_messenger_ != VK_NULL_HANDLE && inst_ != VK_NULL_HANDLE
      && inst_table_.vkDestroyDebugUtilsMessengerEXT != nullptr) {
    inst_table_.vkDestroyDebugUtilsMessengerEXT(inst_, debug_messenger_, nullptr);
  }
  debug_messenger_ = VK_NULL_HANDLE;
  if (inst_ != VK_NULL_HANDLE) {
    if (inst_table_.vkDestroyInstance != nullptr) {
      inst_table_.vkDestroyInstance(inst_, nullptr);
    }
    inst_ = VK_NULL_HANDLE;
  }
  inst_table_ = {};
  enabled_extensions_.clear();
  api_version_ = 0;
  validation_enabled_ = false;
}

auto Instance::HasInstExtension(const char *name) const -> bool {
  if (name == nullptr) {
    return false;
  }
  return std::any_of(enabled_extensions_.begin(), enabled_extensions_.end(),
                     [name](const std::string &extension) -> bool { return extension == name; });
}

auto Instance::PhysicalDevices() const -> std::vector<VkPhysicalDevice> {
  std::vector<VkPhysicalDevice> devices;
  if (inst_ == VK_NULL_HANDLE) {
    return devices;
  }
  if (const VkResult result =
          EnumerateVector(devices, inst_table_.vkEnumeratePhysicalDevices, inst_);
      result != VK_SUCCESS) {
    ReportError(*this, "vkEnumeratePhysicalDevices failed ({})", VkResultName(result));
    return {};
  }
  return devices;
}

}  // namespace vkw
