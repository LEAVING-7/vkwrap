#include "vkw/Context.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <format>
#include <string>
#include <utility>
#include <vector>

#include "vkw/Assert.hpp"
#include "vkw/DebugUtils.hpp"
#include "vkw/Enumerate.hpp"

namespace vkw {
namespace {

constexpr const char *kValidationLayerName = "VK_LAYER_KHRONOS_validation";
constexpr const char *kVertexInputDynamicStateExtension =
    VK_EXT_VERTEX_INPUT_DYNAMIC_STATE_EXTENSION_NAME;
constexpr const char *kShaderModuleIdentifierExtension =
    VK_EXT_SHADER_MODULE_IDENTIFIER_EXTENSION_NAME;

auto HasExtension(const std::vector<VkExtensionProperties> &available, const char *name) -> bool {
  return std::any_of(available.begin(), available.end(),
                     [name](const VkExtensionProperties &ext) -> bool {
                       return std::strcmp(ext.extensionName, name) == 0;
                     });
}

auto EnumerateInstanceExtensions() -> std::vector<VkExtensionProperties> {
  std::vector<VkExtensionProperties> extensions;
  VKW_ASSERT(EnumerateVector<vkEnumerateInstanceExtensionProperties>(extensions, nullptr)
             == VK_SUCCESS);
  return extensions;
}

auto EnumerateDeviceExtensions(VkPhysicalDevice device) -> std::vector<VkExtensionProperties> {
  std::vector<VkExtensionProperties> extensions;
  VKW_ASSERT(EnumerateVector<vkEnumerateDeviceExtensionProperties>(extensions, device, nullptr)
             == VK_SUCCESS);
  return extensions;
}

auto HasLayer(const char *name) -> bool {
  std::vector<VkLayerProperties> layers;
  VKW_ASSERT(EnumerateVector<vkEnumerateInstanceLayerProperties>(layers) == VK_SUCCESS);
  return std::any_of(layers.begin(), layers.end(), [name](const VkLayerProperties &layer) -> bool {
    return std::strcmp(layer.layerName, name) == 0;
  });
}

auto HasLayerExtension(const char *layer_name, const char *extension_name) -> bool {
  std::vector<VkExtensionProperties> extensions;
  VKW_ASSERT(EnumerateVector<vkEnumerateInstanceExtensionProperties>(extensions, layer_name)
             == VK_SUCCESS);
  return HasExtension(extensions, extension_name);
}

auto EnumerateQueueFamilies(VkPhysicalDevice device) -> std::vector<QueueFamilyInfo> {
  std::vector<VkQueueFamilyProperties> properties;
  VKW_ASSERT(EnumerateVector<vkGetPhysicalDeviceQueueFamilyProperties>(properties, device)
             == VK_SUCCESS);
  std::vector<QueueFamilyInfo> families;
  families.reserve(properties.size());
  for (std::uint32_t i = 0; i < properties.size(); ++i) {
    families.push_back(QueueFamilyInfo{
        .family_index = i,
        .flags = properties[i].queueFlags,
        .queue_count = properties[i].queueCount,
        .timestamp_valid_bits = properties[i].timestampValidBits,
        .min_image_transfer_granularity = properties[i].minImageTransferGranularity,
    });
  }
  return families;
}

auto NormalizeQueueRequests(std::span<const QueueRequest> requests) -> std::vector<QueueRequest> {
  if (requests.empty()) {
    return {QueueRequest{
        .flags = static_cast<VkQueueFlags>(VK_QUEUE_GRAPHICS_BIT)
                 | static_cast<VkQueueFlags>(VK_QUEUE_COMPUTE_BIT),
        .count = 1,
    }};
  }
  return {requests.begin(), requests.end()};
}

struct QueuePlan {
  std::vector<std::uint32_t> family_queue_counts;
};

auto BuildQueuePlan(std::span<const QueueFamilyInfo> families,
                    std::span<const QueueRequest> requests, QueuePlan &plan, std::string &error)
    -> bool {
  plan.family_queue_counts.assign(families.size(), 0);
  for (std::size_t request_index = 0; request_index < requests.size(); ++request_index) {
    const QueueRequest &request = requests[request_index];
    if (request.flags == 0 || request.count == 0) {
      error = std::format("queue request {} is invalid (flags={}, count={})", request_index,
                          request.flags, request.count);
      return false;
    }
    std::uint32_t best_family = UINT32_MAX;
    int best_score = -1;
    for (std::uint32_t family_index = 0; family_index < families.size(); ++family_index) {
      const QueueFamilyInfo &family = families[family_index];
      if ((family.flags & request.flags) != request.flags) {
        continue;
      }
      const std::uint32_t already = plan.family_queue_counts[family_index];
      if (already + request.count > family.queue_count) {
        continue;
      }
      int score = 0;
      if ((family.flags & ~request.flags) == 0) {
        score += 100;  // Dedicated family.
      }
      if (already > 0) {
        score += 10;  // Keep requests packed into an already used family.
      }
      if (score > best_score) {
        best_score = score;
        best_family = family_index;
      }
    }
    if (best_family == UINT32_MAX) {
      error = std::format("no queue family satisfies request {} (flags={}, count={})",
                          request_index, request.flags, request.count);
      return false;
    }
    plan.family_queue_counts[best_family] += request.count;
  }
  return true;
}

struct FeatureChain {
  VkPhysicalDeviceFeatures2 base{};
  VkPhysicalDeviceVulkan11Features v11{};
  VkPhysicalDeviceVulkan12Features v12{};
  VkPhysicalDeviceVulkan13Features v13{};
  VkPhysicalDeviceVulkan14Features v14{};
  VkPhysicalDeviceVertexInputDynamicStateFeaturesEXT vertex_input_dynamic_state{};
  VkPhysicalDeviceShaderModuleIdentifierFeaturesEXT shader_module_identifier{};
};

void InitFeatureChain(FeatureChain &chain, bool enable_vertex_input,
                      bool enable_shader_module_identifier, void *extra_features) {
  chain = {};
  chain.base.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
  chain.v11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
  chain.v12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
  chain.v13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
  chain.v14.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES;
  chain.base.pNext = &chain.v11;
  chain.v11.pNext = &chain.v12;
  chain.v12.pNext = &chain.v13;
  chain.v13.pNext = &chain.v14;
  void *pnext = extra_features;
  if (enable_shader_module_identifier) {
    chain.shader_module_identifier.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MODULE_IDENTIFIER_FEATURES_EXT;
    chain.shader_module_identifier.pNext = pnext;
    pnext = &chain.shader_module_identifier;
  }
  if (enable_vertex_input) {
    chain.vertex_input_dynamic_state.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_INPUT_DYNAMIC_STATE_FEATURES_EXT;
    chain.vertex_input_dynamic_state.pNext = pnext;
    pnext = &chain.vertex_input_dynamic_state;
  }
  chain.v14.pNext = pnext;
}

// Returns the name of the first missing mandatory Vulkan 1.4 core feature, or
// nullptr. Optional capabilities (descriptor indexing, shader draw parameters,
// VK_EXT_vertex_input_dynamic_state, ...) are enabled when supported instead of
// being required for device selection.
auto FindMissingRequiredFeature(const FeatureChain &chain) -> const char * {
  if (chain.base.features.shaderSampledImageArrayDynamicIndexing == VK_FALSE) {
    return "shaderSampledImageArrayDynamicIndexing";
  }
  if (chain.v12.timelineSemaphore == VK_FALSE) {
    return "timelineSemaphore";
  }
  if (chain.v12.bufferDeviceAddress == VK_FALSE) {
    return "bufferDeviceAddress";
  }
  if (chain.v12.scalarBlockLayout == VK_FALSE) {
    return "scalarBlockLayout";
  }
  if (chain.v13.dynamicRendering == VK_FALSE) {
    return "dynamicRendering";
  }
  if (chain.v13.synchronization2 == VK_FALSE) {
    return "synchronization2";
  }
  if (chain.v13.maintenance4 == VK_FALSE) {
    return "maintenance4";
  }
  if (chain.v14.maintenance5 == VK_FALSE) {
    return "maintenance5";
  }
  if (chain.v14.maintenance6 == VK_FALSE) {
    return "maintenance6";
  }
  if (chain.v14.pushDescriptor == VK_FALSE) {
    return "pushDescriptor";
  }
  return nullptr;
}

auto DeviceTypeScore(VkPhysicalDeviceType type) -> int {
  switch (type) {
    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:
      return 1000;
    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU:
      return 500;
    case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:
      return 300;
    case VK_PHYSICAL_DEVICE_TYPE_CPU:
      return 100;
    default:
      return 0;
  }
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

Context::~Context() { Shutdown(); }

auto Context::Init(const ContextCreateInfo &create_info) -> VkResult {
  Shutdown();
  VkResult result = SetupDeviceExtensions(create_info);
  if (result != VK_SUCCESS) {
    Shutdown();
    return result;
  }
  extra_features_ = create_info.extra_features;
  result = CreateInstance(create_info);
  if (result != VK_SUCCESS) {
    Shutdown();
    return result;
  }
  const auto requests = NormalizeQueueRequests(create_info.queues);
  result = SelectPhysicalDevice(requests);
  if (result != VK_SUCCESS) {
    Shutdown();
    return result;
  }
  QueuePlan plan;
  std::string plan_error;
  VKW_ASSERT(BuildQueuePlan(queue_families_, requests, plan, plan_error));
  std::vector<QueueSelection> selections;
  selections.reserve(queue_families_.size());
  for (std::uint32_t family_index = 0; family_index < plan.family_queue_counts.size();
       ++family_index) {
    if (plan.family_queue_counts[family_index] > 0) {
      selections.push_back(QueueSelection{
          .family_index = family_index,
          .queue_count = plan.family_queue_counts[family_index],
      });
    }
  }
  result = InitDevice(selections);
  if (result != VK_SUCCESS) {
    Shutdown();
  }
  return result;
}

auto Context::InitInstance(const ContextCreateInfo &create_info) -> VkResult {
  Shutdown();
  VkResult result = SetupDeviceExtensions(create_info);
  if (result != VK_SUCCESS) {
    Shutdown();
    return result;
  }
  extra_features_ = create_info.extra_features;
  result = CreateInstance(create_info);
  if (result != VK_SUCCESS) {
    Shutdown();
    return result;
  }
  result = SelectPhysicalDevice({});
  if (result != VK_SUCCESS) {
    Shutdown();
    return result;
  }
  return VK_SUCCESS;
}

auto Context::SetupDeviceExtensions(const ContextCreateInfo &create_info) -> VkResult {
  enabled_extensions_.clear();
  for (const char *name : create_info.device_extensions) {
    VKW_ASSERT(name != nullptr);
    const bool duplicate =
        std::any_of(enabled_extensions_.begin(), enabled_extensions_.end(),
                    [name](const std::string &existing) -> bool { return existing == name; });
    if (!duplicate) {
      enabled_extensions_.emplace_back(name);
    }
  }
  return VK_SUCCESS;
}

auto Context::InitDevice(std::span<const QueueSelection> selections) -> VkResult {
  VKW_ASSERT(instance_ != VK_NULL_HANDLE && physical_device_ != VK_NULL_HANDLE);
  VKW_ASSERT(device_ == VK_NULL_HANDLE);
  VKW_ASSERT(!selections.empty());

  std::vector<std::uint32_t> family_counts(queue_families_.size(), 0);
  for (const QueueSelection &selection : selections) {
    VKW_ASSERT(selection.family_index < queue_families_.size());
    VKW_ASSERT(selection.queue_count > 0);
    const QueueFamilyInfo &family = queue_families_[selection.family_index];
    const std::uint32_t already = family_counts[selection.family_index];
    VKW_ASSERT(selection.queue_count <= family.queue_count - already);
    family_counts[selection.family_index] = already + selection.queue_count;
  }

  const bool enable_vertex_input = vertex_input_dynamic_state_available_;
  const bool enable_shader_module_identifier = shader_module_identifier_available_;
  FeatureChain features;
  InitFeatureChain(features, enable_vertex_input, enable_shader_module_identifier, extra_features_);
  vkGetPhysicalDeviceFeatures2(physical_device_, &features.base);
  if (const char *missing_feature = FindMissingRequiredFeature(features);
      missing_feature != nullptr) {
    ReportError("device lacks required feature {}", missing_feature);
    return VK_ERROR_FEATURE_NOT_PRESENT;
  }
  if (enable_vertex_input && !HasDeviceExtension(kVertexInputDynamicStateExtension)) {
    enabled_extensions_.emplace_back(kVertexInputDynamicStateExtension);
  }
  if (enable_shader_module_identifier && !HasDeviceExtension(kShaderModuleIdentifierExtension)) {
    enabled_extensions_.emplace_back(kShaderModuleIdentifierExtension);
  }

  std::vector<VkDeviceQueueCreateInfo> queue_infos;
  std::vector<std::vector<float>> queue_priorities;
  queue_infos.reserve(queue_families_.size());
  queue_priorities.reserve(queue_families_.size());
  for (std::uint32_t family_index = 0; family_index < family_counts.size(); ++family_index) {
    const std::uint32_t count = family_counts[family_index];
    if (count == 0) {
      continue;
    }
    queue_priorities.emplace_back(count, 1.0F);
    queue_infos.push_back(VkDeviceQueueCreateInfo{
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = family_index,
        .queueCount = count,
        .pQueuePriorities = queue_priorities.back().data(),
    });
  }

  std::vector<const char *> extension_names;
  extension_names.reserve(enabled_extensions_.size());
  for (const std::string &extension : enabled_extensions_) {
    extension_names.push_back(extension.c_str());
  }
  const VkDeviceCreateInfo device_info{
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &features.base,
      .queueCreateInfoCount = static_cast<std::uint32_t>(queue_infos.size()),
      .pQueueCreateInfos = queue_infos.data(),
      .enabledExtensionCount = static_cast<std::uint32_t>(extension_names.size()),
      .ppEnabledExtensionNames = extension_names.data(),
  };
  if (const VkResult result = vkCreateDevice(physical_device_, &device_info, nullptr, &device_);
      result != VK_SUCCESS) {
    device_ = VK_NULL_HANDLE;
    ReportError("vkCreateDevice failed ({})", VkResultName(result));
    return result;
  }
  volkLoadDevice(device_);
  SetObjectName(device_, device_, "vkwrap.device");
  host_image_copy_ = features.v14.hostImageCopy == VK_TRUE;
  vertex_input_dynamic_state_ = enable_vertex_input;
  shader_module_identifier_ = enable_shader_module_identifier;
  descriptor_indexing_ = descriptor_indexing_available_;

  std::vector<std::uint32_t> family_next_queue(queue_families_.size(), 0);
  queues_.clear();
  selection_ranges_.clear();
  for (const QueueSelection &selection : selections) {
    const SelectionRange range{.offset = queues_.size(), .queue_count = selection.queue_count};
    for (std::uint32_t i = 0; i < selection.queue_count; ++i) {
      const std::uint32_t queue_index = family_next_queue[selection.family_index]++;
      QueueInfo info{.family_index = selection.family_index, .queue_index = queue_index};
      vkGetDeviceQueue(device_, info.family_index, info.queue_index, &info.queue);
      queues_.push_back(info);
    }
    selection_ranges_.push_back(range);
  }
  for (std::size_t i = 0; i < queues_.size(); ++i) {
    std::array<char, 32> queue_name{};
    const auto formatted =
        std::format_to_n(queue_name.data(), queue_name.size() - 1, "vkwrap.queue[{}]", i);
    *formatted.out = '\0';
    SetObjectName(device_, queues_[i].queue, queue_name.data());
  }
  return VK_SUCCESS;
}

auto Context::Queue(std::size_t selection_index, std::uint32_t queue_index) const -> QueueInfo {
  if (selection_index >= selection_ranges_.size()) {
    return QueueInfo{};
  }
  const SelectionRange &range = selection_ranges_[selection_index];
  if (queue_index >= range.queue_count) {
    return QueueInfo{};
  }
  return queues_[range.offset + queue_index];
}

auto Context::CreateInstance(const ContextCreateInfo &create_info) -> VkResult {
  if (const VkResult result = volkInitialize(); result != VK_SUCCESS) {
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
  const VkInstanceCreateInfo instance_info{
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pNext = instance_pnext,
      .pApplicationInfo = &application_info,
      .enabledLayerCount = static_cast<std::uint32_t>(instance_layers.size()),
      .ppEnabledLayerNames = instance_layers.data(),
      .enabledExtensionCount = static_cast<std::uint32_t>(instance_extensions.size()),
      .ppEnabledExtensionNames = instance_extensions.data(),
  };
  if (const VkResult result = vkCreateInstance(&instance_info, nullptr, &instance_);
      result != VK_SUCCESS) {
    instance_ = VK_NULL_HANDLE;
    ReportError("vkCreateInstance failed ({})", VkResultName(result));
    return result;
  }
  volkLoadInstance(instance_);
  detail::SetDebugInstance(instance_);

  validation_enabled_ = validation_requested;
  if (debug_utils_available && vkCreateDebugUtilsMessengerEXT != nullptr) {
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
    if (const VkResult result =
            vkCreateDebugUtilsMessengerEXT(instance_, &messenger_info, nullptr, &debug_messenger_);
        result != VK_SUCCESS) {
      debug_messenger_ = VK_NULL_HANDLE;
      std::fprintf(stderr, "[vkw][warn] vkCreateDebugUtilsMessengerEXT failed (%s)\n",
                   VkResultName(result));
    }
  }
  return VK_SUCCESS;
}

auto Context::SelectPhysicalDevice(std::span<const QueueRequest> queue_requests) -> VkResult {
  std::vector<VkPhysicalDevice> devices;
  VKW_ASSERT(EnumerateVector<vkEnumeratePhysicalDevices>(devices, instance_) == VK_SUCCESS);
  if (devices.empty()) {
    ReportError("no Vulkan physical device found");
    return VK_ERROR_INCOMPATIBLE_DRIVER;
  }

  VkPhysicalDevice chosen = VK_NULL_HANDLE;
  int best_score = -1;
  VkPhysicalDeviceProperties chosen_properties{};
  std::vector<QueueFamilyInfo> chosen_families;
  bool chosen_vertex_input_dynamic_state = false;
  bool chosen_shader_module_identifier = false;
  bool chosen_descriptor_indexing = false;
  std::string last_reason = "no suitable physical device";

  for (const VkPhysicalDevice device : devices) {
    VkPhysicalDeviceProperties2 properties2{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
    };
    vkGetPhysicalDeviceProperties2(device, &properties2);
    const VkPhysicalDeviceProperties &properties = properties2.properties;
    if (properties.apiVersion < VK_API_VERSION_1_4) {
      last_reason = std::format("{} reports Vulkan {}.{}.{}", properties.deviceName,
                                VK_VERSION_MAJOR(properties.apiVersion),
                                VK_VERSION_MINOR(properties.apiVersion),
                                VK_VERSION_PATCH(properties.apiVersion));
      continue;
    }

    const auto extensions = EnumerateDeviceExtensions(device);
    const char *missing_extension = nullptr;
    for (const std::string &extension : enabled_extensions_) {
      if (!HasExtension(extensions, extension.c_str())) {
        missing_extension = extension.c_str();
        break;
      }
    }
    if (missing_extension != nullptr) {
      last_reason =
          std::format("{} lacks device extension {}", properties.deviceName, missing_extension);
      continue;
    }

    const auto families = EnumerateQueueFamilies(device);
    if (!queue_requests.empty()) {
      QueuePlan queue_plan;
      std::string plan_error;
      if (!BuildQueuePlan(families, queue_requests, queue_plan, plan_error)) {
        last_reason = std::format("{}: {}", properties.deviceName, plan_error);
        continue;
      }
    }

    const bool has_vertex_input_extension =
        HasExtension(extensions, kVertexInputDynamicStateExtension);
    const bool has_shader_module_identifier_extension =
        HasExtension(extensions, kShaderModuleIdentifierExtension);
    FeatureChain features;
    InitFeatureChain(features, has_vertex_input_extension, has_shader_module_identifier_extension,
                     extra_features_);
    vkGetPhysicalDeviceFeatures2(device, &features.base);
    if (const char *missing_feature = FindMissingRequiredFeature(features);
        missing_feature != nullptr) {
      last_reason =
          std::format("{} lacks required feature {}", properties.deviceName, missing_feature);
      continue;
    }

    const int score = DeviceTypeScore(properties.deviceType);
    if (chosen == VK_NULL_HANDLE || score > best_score) {
      chosen = device;
      best_score = score;
      chosen_properties = properties;
      chosen_families = families;
      chosen_vertex_input_dynamic_state =
          has_vertex_input_extension
          && features.vertex_input_dynamic_state.vertexInputDynamicState == VK_TRUE;
      chosen_shader_module_identifier =
          has_shader_module_identifier_extension
          && features.shader_module_identifier.shaderModuleIdentifier == VK_TRUE;
      chosen_descriptor_indexing =
          features.v12.descriptorIndexing == VK_TRUE
          && features.v12.runtimeDescriptorArray == VK_TRUE
          && features.v12.descriptorBindingPartiallyBound == VK_TRUE
          && features.v12.shaderSampledImageArrayNonUniformIndexing == VK_TRUE
          && features.v12.descriptorBindingSampledImageUpdateAfterBind == VK_TRUE;
    }
  }

  if (chosen == VK_NULL_HANDLE) {
    ReportError("no suitable Vulkan 1.4 device: {}", last_reason);
    return VK_ERROR_INCOMPATIBLE_DRIVER;
  }
  std::array<std::uint8_t, VK_UUID_SIZE> chosen_identifier_algorithm_uuid{};
  if (chosen_shader_module_identifier) {
    VkPhysicalDeviceShaderModuleIdentifierPropertiesEXT identifier_properties{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MODULE_IDENTIFIER_PROPERTIES_EXT,
    };
    VkPhysicalDeviceProperties2 identifier_properties2{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
        .pNext = &identifier_properties,
    };
    vkGetPhysicalDeviceProperties2(chosen, &identifier_properties2);
    std::memcpy(chosen_identifier_algorithm_uuid.data(),
                identifier_properties.shaderModuleIdentifierAlgorithmUUID, VK_UUID_SIZE);
  }
  physical_device_ = chosen;
  properties_ = chosen_properties;
  device_api_version_ = properties_.apiVersion;
  queue_families_ = std::move(chosen_families);
  vertex_input_dynamic_state_available_ = chosen_vertex_input_dynamic_state;
  shader_module_identifier_available_ = chosen_shader_module_identifier;
  descriptor_indexing_available_ = chosen_descriptor_indexing;
  shader_module_identifier_algorithm_uuid_ = chosen_identifier_algorithm_uuid;
  return VK_SUCCESS;
}

void Context::Shutdown() {
  queues_.clear();
  selection_ranges_.clear();
  queue_families_.clear();
  enabled_extensions_.clear();
  extra_features_ = nullptr;
  if (device_ != VK_NULL_HANDLE) {
    vkDeviceWaitIdle(device_);
    vkDestroyDevice(device_, nullptr);
    device_ = VK_NULL_HANDLE;
  }
  if (debug_messenger_ != VK_NULL_HANDLE && vkDestroyDebugUtilsMessengerEXT != nullptr) {
    vkDestroyDebugUtilsMessengerEXT(instance_, debug_messenger_, nullptr);
    debug_messenger_ = VK_NULL_HANDLE;
  }
  if (instance_ != VK_NULL_HANDLE) {
    detail::SetDebugInstance(VK_NULL_HANDLE);
    vkDestroyInstance(instance_, nullptr);
    instance_ = VK_NULL_HANDLE;
  }
  physical_device_ = VK_NULL_HANDLE;
  api_version_ = 0;
  device_api_version_ = 0;
  validation_enabled_ = false;
  host_image_copy_ = false;
  vertex_input_dynamic_state_available_ = false;
  vertex_input_dynamic_state_ = false;
  shader_module_identifier_available_ = false;
  shader_module_identifier_ = false;
  descriptor_indexing_available_ = false;
  descriptor_indexing_ = false;
  shader_module_identifier_algorithm_uuid_ = {};
  properties_ = {};
}

auto Context::QueueFor(VkQueueFlags flags) const -> QueueInfo {
  for (const QueueInfo &queue : queues_) {
    if (queue.family_index < queue_families_.size()
        && (queue_families_[queue.family_index].flags & flags) == flags) {
      return queue;
    }
  }
  return QueueInfo{};
}

auto Context::HasDeviceExtension(const char *name) const -> bool {
  if (name == nullptr) {
    return false;
  }
  return std::any_of(enabled_extensions_.begin(), enabled_extensions_.end(),
                     [name](const std::string &extension) -> bool { return extension == name; });
}

}  // namespace vkw
