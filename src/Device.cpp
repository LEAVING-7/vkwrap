#include "vkw/Device.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <format>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "Internal/DebugUtils.hpp"
#include "vkw/Assert.hpp"
#include "vkw/Enumerate.hpp"

namespace vkw {
using detail::ReportError;
using detail::ReportWarning;

namespace {

constexpr const char *kVertexInputDynamicStateExtension =
    VK_EXT_VERTEX_INPUT_DYNAMIC_STATE_EXTENSION_NAME;
constexpr const char *kShaderModuleIdentifierExtension =
    VK_EXT_SHADER_MODULE_IDENTIFIER_EXTENSION_NAME;
// Mandatory across vkwrap: render graph load/store ops (including
// VK_ATTACHMENT_STORE_OP_NONE for transient attachments) rely on it.
constexpr const char *kLoadStoreOpNoneExtension = VK_EXT_LOAD_STORE_OP_NONE_EXTENSION_NAME;

auto HasExtension(const std::vector<VkExtensionProperties> &available, const char *name) -> bool {
  return std::any_of(available.begin(), available.end(),
                     [name](const VkExtensionProperties &ext) -> bool {
                       return std::strcmp(ext.extensionName, name) == 0;
                     });
}

auto EnumerateDeviceExtensions(const ::vkw::Instance &inst, VkPhysicalDevice dev)
    -> std::vector<VkExtensionProperties> {
  std::vector<VkExtensionProperties> extensions;
  VKW_ASSERT(EnumerateVector(extensions, inst->vkEnumerateDeviceExtensionProperties, dev, nullptr)
             == VK_SUCCESS);
  return extensions;
}

auto EnumerateQueueFamilies(const ::vkw::Instance &inst, VkPhysicalDevice dev)
    -> std::vector<QueueFamilyInfo> {
  std::vector<VkQueueFamilyProperties> properties;
  VKW_ASSERT(EnumerateVector(properties, inst->vkGetPhysicalDeviceQueueFamilyProperties, dev)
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
        .flags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT,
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

struct DeviceCandidate {
  VkPhysicalDevice dev = VK_NULL_HANDLE;
  VkPhysicalDeviceProperties properties{};
  std::vector<QueueFamilyInfo> families;
  bool vertex_input_dynamic_state_available = false;
  bool shader_module_identifier_available = false;
  bool descriptor_indexing_available = false;
  std::array<std::uint8_t, VK_UUID_SIZE> shader_module_identifier_algorithm_uuid{};
};

auto EvaluatePhysicalDevice(const ::vkw::Instance &inst, VkPhysicalDevice dev,
                            std::span<const std::string> required_extensions, void *extra_features,
                            std::span<const QueueRequest> queue_requests, VkResult &out_error,
                            std::string &reason) -> std::optional<DeviceCandidate> {
  VkPhysicalDeviceProperties2 properties2{
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
  };
  inst->vkGetPhysicalDeviceProperties2(dev, &properties2);
  const VkPhysicalDeviceProperties &properties = properties2.properties;
  if (properties.apiVersion < VK_API_VERSION_1_4) {
    reason = std::format("{} reports Vulkan {}.{}.{}", properties.deviceName,
                         VK_VERSION_MAJOR(properties.apiVersion),
                         VK_VERSION_MINOR(properties.apiVersion),
                         VK_VERSION_PATCH(properties.apiVersion));
    out_error = VK_ERROR_INCOMPATIBLE_DRIVER;
    return std::nullopt;
  }

  const auto extensions = EnumerateDeviceExtensions(inst, dev);
  for (const std::string &extension : required_extensions) {
    if (!HasExtension(extensions, extension.c_str())) {
      reason = std::format("{} lacks device extension {}", properties.deviceName, extension);
      out_error = VK_ERROR_EXTENSION_NOT_PRESENT;
      return std::nullopt;
    }
  }

  const auto families = EnumerateQueueFamilies(inst, dev);
  if (!queue_requests.empty()) {
    QueuePlan queue_plan;
    std::string plan_error;
    if (!BuildQueuePlan(families, queue_requests, queue_plan, plan_error)) {
      reason = std::format("{}: {}", properties.deviceName, plan_error);
      out_error = VK_ERROR_INITIALIZATION_FAILED;
      return std::nullopt;
    }
  }

  const bool has_vertex_input_extension =
      HasExtension(extensions, kVertexInputDynamicStateExtension);
  const bool has_shader_module_identifier_extension =
      HasExtension(extensions, kShaderModuleIdentifierExtension);
  FeatureChain features;
  InitFeatureChain(features, has_vertex_input_extension, has_shader_module_identifier_extension,
                   extra_features);
  inst->vkGetPhysicalDeviceFeatures2(dev, &features.base);
  if (const char *missing_feature = FindMissingRequiredFeature(features);
      missing_feature != nullptr) {
    reason = std::format("{} lacks required feature {}", properties.deviceName, missing_feature);
    out_error = VK_ERROR_FEATURE_NOT_PRESENT;
    return std::nullopt;
  }

  DeviceCandidate candidate;
  candidate.dev = dev;
  candidate.properties = properties;
  candidate.families = families;
  candidate.vertex_input_dynamic_state_available =
      has_vertex_input_extension
      && features.vertex_input_dynamic_state.vertexInputDynamicState == VK_TRUE;
  candidate.shader_module_identifier_available =
      has_shader_module_identifier_extension
      && features.shader_module_identifier.shaderModuleIdentifier == VK_TRUE;
  candidate.descriptor_indexing_available =
      features.v12.descriptorIndexing == VK_TRUE && features.v12.runtimeDescriptorArray == VK_TRUE
      && features.v12.descriptorBindingPartiallyBound == VK_TRUE
      && features.v12.shaderSampledImageArrayNonUniformIndexing == VK_TRUE
      && features.v12.descriptorBindingSampledImageUpdateAfterBind == VK_TRUE;
  if (candidate.shader_module_identifier_available) {
    VkPhysicalDeviceShaderModuleIdentifierPropertiesEXT identifier_properties{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MODULE_IDENTIFIER_PROPERTIES_EXT,
    };
    VkPhysicalDeviceProperties2 identifier_properties2{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
        .pNext = &identifier_properties,
    };
    inst->vkGetPhysicalDeviceProperties2(dev, &identifier_properties2);
    std::memcpy(candidate.shader_module_identifier_algorithm_uuid.data(),
                identifier_properties.shaderModuleIdentifierAlgorithmUUID, VK_UUID_SIZE);
  }
  out_error = VK_SUCCESS;
  return candidate;
}

}  // namespace

Device::~Device() { Shutdown(); }

void Device::SetupDeviceExtensions(const DeviceCreateInfo &create_info) {
  enabled_extensions_.clear();
  // VK_EXT_load_store_op_none is required for every vkwrap device.
  enabled_extensions_.emplace_back(kLoadStoreOpNoneExtension);
  for (const char *name : create_info.device_extensions) {
    VKW_ASSERT(name != nullptr);
    const bool duplicate =
        std::any_of(enabled_extensions_.begin(), enabled_extensions_.end(),
                    [name](const std::string &existing) -> bool { return existing == name; });
    if (!duplicate) {
      enabled_extensions_.emplace_back(name);
    }
  }
}

auto Device::SelectPhysicalDevice(const ::vkw::Instance &inst, const DeviceCreateInfo &create_info)
    -> VkResult {
  Shutdown();
  inst_ = &inst;
  extra_features_ = create_info.extra_features;
  SetupDeviceExtensions(create_info);

  const auto devices = inst.PhysicalDevices();
  if (devices.empty()) {
    ReportError(inst, "no Vulkan physical device found");
    Shutdown();
    return VK_ERROR_INCOMPATIBLE_DRIVER;
  }

  std::optional<DeviceCandidate> chosen;
  int best_score = -1;
  std::string last_reason = "no suitable physical device";
  for (const VkPhysicalDevice candidate_device : devices) {
    VkResult candidate_error = VK_SUCCESS;
    std::string reason;
    auto candidate =
        EvaluatePhysicalDevice(inst, candidate_device, enabled_extensions_, extra_features_,
                               create_info.queues, candidate_error, reason);
    if (!candidate) {
      last_reason = reason;
      continue;
    }
    const int score = DeviceTypeScore(candidate->properties.deviceType);
    if (!chosen || score > best_score) {
      chosen = std::move(candidate);
      best_score = score;
    }
  }
  if (!chosen) {
    ReportError(inst, "no suitable Vulkan 1.4 device: {}", last_reason);
    Shutdown();
    return VK_ERROR_INCOMPATIBLE_DRIVER;
  }
  physical_dev_ = chosen->dev;
  properties_ = chosen->properties;
  api_version_ = properties_.apiVersion;
  queue_families_ = std::move(chosen->families);
  vertex_input_dynamic_state_available_ = chosen->vertex_input_dynamic_state_available;
  shader_module_identifier_available_ = chosen->shader_module_identifier_available;
  descriptor_indexing_available_ = chosen->descriptor_indexing_available;
  shader_module_identifier_algorithm_uuid_ = chosen->shader_module_identifier_algorithm_uuid;
  return VK_SUCCESS;
}

auto Device::Init(const ::vkw::Instance &inst, const DeviceCreateInfo &create_info) -> VkResult {
  Shutdown();
  const auto requests = NormalizeQueueRequests(create_info.queues);
  DeviceCreateInfo selection_info = create_info;
  selection_info.queues = requests;
  VkResult result = SelectPhysicalDevice(inst, selection_info);
  if (result != VK_SUCCESS) {
    return result;
  }
  QueuePlan plan;
  std::string plan_error;
  if (!BuildQueuePlan(queue_families_, requests, plan, plan_error)) {
    ReportError(inst, "{}", plan_error);
    Shutdown();
    return VK_ERROR_INITIALIZATION_FAILED;
  }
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

auto Device::Init(const ::vkw::Instance &inst, VkPhysicalDevice physical_dev,
                  const DeviceCreateInfo &create_info) -> VkResult {
  Shutdown();
  inst_ = &inst;
  extra_features_ = create_info.extra_features;
  SetupDeviceExtensions(create_info);
  const auto requests = NormalizeQueueRequests(create_info.queues);
  {
    VkResult error = VK_SUCCESS;
    std::string reason;
    auto candidate = EvaluatePhysicalDevice(inst, physical_dev, enabled_extensions_,
                                            extra_features_, requests, error, reason);
    if (!candidate) {
      ReportError(inst, "physical device is not suitable: {}", reason);
      Shutdown();
      return error;
    }
    physical_dev_ = candidate->dev;
    properties_ = candidate->properties;
    api_version_ = properties_.apiVersion;
    queue_families_ = std::move(candidate->families);
    vertex_input_dynamic_state_available_ = candidate->vertex_input_dynamic_state_available;
    shader_module_identifier_available_ = candidate->shader_module_identifier_available;
    descriptor_indexing_available_ = candidate->descriptor_indexing_available;
    shader_module_identifier_algorithm_uuid_ = candidate->shader_module_identifier_algorithm_uuid;
  }
  QueuePlan plan;
  std::string plan_error;
  if (!BuildQueuePlan(queue_families_, requests, plan, plan_error)) {
    ReportError(inst, "{}", plan_error);
    Shutdown();
    return VK_ERROR_INITIALIZATION_FAILED;
  }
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
  const VkResult result = InitDevice(selections);
  if (result != VK_SUCCESS) {
    Shutdown();
  }
  return result;
}

auto Device::InitDevice(std::span<const QueueSelection> selections) -> VkResult {
  VKW_ASSERT(inst_ != nullptr);
  VKW_ASSERT(physical_dev_ != VK_NULL_HANDLE);
  VKW_ASSERT(dev_ == VK_NULL_HANDLE);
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
  inst_->InstTable().vkGetPhysicalDeviceFeatures2(physical_dev_, &features.base);
  if (const char *missing_feature = FindMissingRequiredFeature(features);
      missing_feature != nullptr) {
    ReportError(*inst_, "device lacks required feature {}", missing_feature);
    return VK_ERROR_FEATURE_NOT_PRESENT;
  }
  if (enable_vertex_input && !HasDevExtension(kVertexInputDynamicStateExtension)) {
    enabled_extensions_.emplace_back(kVertexInputDynamicStateExtension);
  }
  if (enable_shader_module_identifier && !HasDevExtension(kShaderModuleIdentifierExtension)) {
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
  const VkDeviceCreateInfo dev_info{
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &features.base,
      .queueCreateInfoCount = static_cast<std::uint32_t>(queue_infos.size()),
      .pQueueCreateInfos = queue_infos.data(),
      .enabledExtensionCount = static_cast<std::uint32_t>(extension_names.size()),
      .ppEnabledExtensionNames = extension_names.data(),
  };
  if (const VkResult result =
          inst_->InstTable().vkCreateDevice(physical_dev_, &dev_info, nullptr, &dev_);
      result != VK_SUCCESS) {
    dev_ = VK_NULL_HANDLE;
    ReportError(*inst_, "vkCreateDevice failed ({})", VkResultName(result));
    return result;
  }
  detail::LoadDeviceTable(inst_->InstTable(), &dev_table_, dev_);
  SetObjectName(*this, dev_, "vkwrap.device");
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
      dev_table_.vkGetDeviceQueue(dev_, info.family_index, info.queue_index, &info.queue);
      queues_.push_back(info);
    }
    selection_ranges_.push_back(range);
  }
  for (std::size_t i = 0; i < queues_.size(); ++i) {
    std::array<char, 32> queue_name{};
    const auto formatted =
        std::format_to_n(queue_name.data(), queue_name.size() - 1, "vkwrap.queue[{}]", i);
    *formatted.out = '\0';
    SetObjectName(*this, queues_[i].queue, queue_name.data());
  }
  return VK_SUCCESS;
}

auto Device::Queue(std::size_t selection_index, std::uint32_t queue_index) const -> QueueInfo {
  if (selection_index >= selection_ranges_.size()) {
    return QueueInfo{};
  }
  const SelectionRange &range = selection_ranges_[selection_index];
  if (queue_index >= range.queue_count) {
    return QueueInfo{};
  }
  return queues_[range.offset + queue_index];
}

void Device::Shutdown() {
  queues_.clear();
  selection_ranges_.clear();
  queue_families_.clear();
  enabled_extensions_.clear();
  extra_features_ = nullptr;
  if (dev_ != VK_NULL_HANDLE) {
    if (dev_table_.vkDeviceWaitIdle != nullptr) {
      dev_table_.vkDeviceWaitIdle(dev_);
    }
    if (dev_table_.vkDestroyDevice != nullptr) {
      dev_table_.vkDestroyDevice(dev_, nullptr);
    }
    dev_ = VK_NULL_HANDLE;
  }
  dev_table_ = {};
  inst_ = nullptr;
  physical_dev_ = VK_NULL_HANDLE;
  api_version_ = 0;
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

void Device::WaitIdle() const {
  VKW_ASSERT(dev_ != VK_NULL_HANDLE);
  VKW_ASSERT(dev_table_.vkDeviceWaitIdle(dev_) == VK_SUCCESS);
}

auto Device::FormatProperties(VkFormat format) const -> VkFormatProperties {
  VKW_ASSERT(inst_ != nullptr);
  VKW_ASSERT(physical_dev_ != VK_NULL_HANDLE);
  VkFormatProperties properties{};
  inst_->InstTable().vkGetPhysicalDeviceFormatProperties(physical_dev_, format, &properties);
  return properties;
}

auto Device::SupportsFormatFeatures(VkFormat format, VkFormatFeatureFlags features) const -> bool {
  return (FormatProperties(format).optimalTilingFeatures & features) == features;
}

auto Device::Features() const -> VkPhysicalDeviceFeatures {
  VKW_ASSERT(inst_ != nullptr);
  VKW_ASSERT(physical_dev_ != VK_NULL_HANDLE);
  VkPhysicalDeviceFeatures features{};
  inst_->InstTable().vkGetPhysicalDeviceFeatures(physical_dev_, &features);
  return features;
}

auto Device::ValidationEnabled() const -> bool {
  VKW_ASSERT(inst_ != nullptr);
  return inst_->ValidationEnabled();
}

auto Device::QueueFor(VkQueueFlags flags) const -> QueueInfo {
  for (const QueueInfo &queue : queues_) {
    if (queue.family_index < queue_families_.size()
        && (queue_families_[queue.family_index].flags & flags) == flags) {
      return queue;
    }
  }
  return QueueInfo{};
}

auto Device::HasDevExtension(const char *name) const -> bool {
  VKW_ASSERT(inst_ != nullptr);
  VKW_ASSERT(name != nullptr);
  return std::any_of(enabled_extensions_.begin(), enabled_extensions_.end(),
                     [name](const std::string &extension) -> bool { return extension == name; });
}

}  // namespace vkw
