#pragma once

#include <array>
#include <cstdint>
#include <format>
#include <string>
#include <type_traits>
#include <utility>

#include <volk.h>

namespace vkw {

// Maps a Vulkan handle type to its VkObjectType for debug naming.
template <typename T>
constexpr auto GetObjectType() -> VkObjectType {
  using Handle = std::remove_cv_t<T>;
  if constexpr (std::is_same_v<Handle, VkInstance>) {
    return VK_OBJECT_TYPE_INSTANCE;
  } else if constexpr (std::is_same_v<Handle, VkPhysicalDevice>) {
    return VK_OBJECT_TYPE_PHYSICAL_DEVICE;
  } else if constexpr (std::is_same_v<Handle, VkDevice>) {
    return VK_OBJECT_TYPE_DEVICE;
  } else if constexpr (std::is_same_v<Handle, VkQueue>) {
    return VK_OBJECT_TYPE_QUEUE;
  } else if constexpr (std::is_same_v<Handle, VkCommandBuffer>) {
    return VK_OBJECT_TYPE_COMMAND_BUFFER;
  } else if constexpr (std::is_same_v<Handle, VkCommandPool>) {
    return VK_OBJECT_TYPE_COMMAND_POOL;
  } else if constexpr (std::is_same_v<Handle, VkBuffer>) {
    return VK_OBJECT_TYPE_BUFFER;
  } else if constexpr (std::is_same_v<Handle, VkBufferView>) {
    return VK_OBJECT_TYPE_BUFFER_VIEW;
  } else if constexpr (std::is_same_v<Handle, VkImage>) {
    return VK_OBJECT_TYPE_IMAGE;
  } else if constexpr (std::is_same_v<Handle, VkImageView>) {
    return VK_OBJECT_TYPE_IMAGE_VIEW;
  } else if constexpr (std::is_same_v<Handle, VkSampler>) {
    return VK_OBJECT_TYPE_SAMPLER;
  } else if constexpr (std::is_same_v<Handle, VkSamplerYcbcrConversion>) {
    return VK_OBJECT_TYPE_SAMPLER_YCBCR_CONVERSION;
  } else if constexpr (std::is_same_v<Handle, VkDescriptorSetLayout>) {
    return VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT;
  } else if constexpr (std::is_same_v<Handle, VkDescriptorPool>) {
    return VK_OBJECT_TYPE_DESCRIPTOR_POOL;
  } else if constexpr (std::is_same_v<Handle, VkDescriptorSet>) {
    return VK_OBJECT_TYPE_DESCRIPTOR_SET;
  } else if constexpr (std::is_same_v<Handle, VkPipelineLayout>) {
    return VK_OBJECT_TYPE_PIPELINE_LAYOUT;
  } else if constexpr (std::is_same_v<Handle, VkPipeline>) {
    return VK_OBJECT_TYPE_PIPELINE;
  } else if constexpr (std::is_same_v<Handle, VkPipelineCache>) {
    return VK_OBJECT_TYPE_PIPELINE_CACHE;
  } else if constexpr (std::is_same_v<Handle, VkShaderModule>) {
    return VK_OBJECT_TYPE_SHADER_MODULE;
  } else if constexpr (std::is_same_v<Handle, VkSemaphore>) {
    return VK_OBJECT_TYPE_SEMAPHORE;
  } else if constexpr (std::is_same_v<Handle, VkFence>) {
    return VK_OBJECT_TYPE_FENCE;
  } else if constexpr (std::is_same_v<Handle, VkEvent>) {
    return VK_OBJECT_TYPE_EVENT;
  } else if constexpr (std::is_same_v<Handle, VkQueryPool>) {
    return VK_OBJECT_TYPE_QUERY_POOL;
  } else if constexpr (std::is_same_v<Handle, VkRenderPass>) {
    return VK_OBJECT_TYPE_RENDER_PASS;
  } else if constexpr (std::is_same_v<Handle, VkFramebuffer>) {
    return VK_OBJECT_TYPE_FRAMEBUFFER;
  } else if constexpr (std::is_same_v<Handle, VkSurfaceKHR>) {
    return VK_OBJECT_TYPE_SURFACE_KHR;
  } else if constexpr (std::is_same_v<Handle, VkSwapchainKHR>) {
    return VK_OBJECT_TYPE_SWAPCHAIN_KHR;
  } else if constexpr (std::is_same_v<Handle, VkDescriptorUpdateTemplate>) {
    return VK_OBJECT_TYPE_DESCRIPTOR_UPDATE_TEMPLATE;
  } else {
    return VK_OBJECT_TYPE_UNKNOWN;
  }
}

namespace detail {

template <typename T>
auto HandleToUint64(T handle) -> std::uint64_t {
  if constexpr (std::is_pointer_v<T>) {
    return reinterpret_cast<std::uint64_t>(handle);
  } else {
    return static_cast<std::uint64_t>(handle);
  }
}

// Registers the VkInstance used by SubmitDebugMessage()/ReportError().
// Called by Context on init/shutdown.
void SetDebugInstance(VkInstance instance);

}  // namespace detail

// Submits a debug message to Vulkan through vkSubmitDebugUtilsMessageEXT
// (needs the VK_EXT_debug_utils instance extension and an active VkInstance).
// Falls back to stderr when no debug instance is registered. `message` must be
// null-terminated.
void SubmitDebugMessage(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                        VkDebugUtilsMessageTypeFlagsEXT type, const char *message);

// Formats an error / warning and submits it through vkSubmitDebugUtilsMessageEXT.
template <typename... Args>
void ReportError(std::format_string<Args...> fmt, Args &&...args) {
  const auto message = std::format(fmt, std::forward<Args>(args)...);
  SubmitDebugMessage(VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT,
                     VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT, message.c_str());
}

template <typename... Args>
void ReportWarning(std::format_string<Args...> fmt, Args &&...args) {
  const auto message = std::format(fmt, std::forward<Args>(args)...);
  SubmitDebugMessage(VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT,
                     VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT, message.c_str());
}

// Names a Vulkan object for debuggers / validation messages. No-op when the
// VK_EXT_debug_utils functions are unavailable. `name` must be null-terminated
// and stay alive for the duration of this call.
template <typename T>
void SetObjectName(VkDevice device, T object, const char *name) {
  constexpr VkObjectType kObjectType = GetObjectType<T>();
  static_assert(kObjectType != VK_OBJECT_TYPE_UNKNOWN, "Unsupported handle type for naming");
  if (device == VK_NULL_HANDLE || object == VK_NULL_HANDLE || name == nullptr
      || vkSetDebugUtilsObjectNameEXT == nullptr) {
    return;
  }
  const VkDebugUtilsObjectNameInfoEXT info{
      .sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT,
      .objectType = kObjectType,
      .objectHandle = detail::HandleToUint64(object),
      .pObjectName = name,
  };
  (void)vkSetDebugUtilsObjectNameEXT(device, &info);
}

inline void CmdBeginLabel(VkCommandBuffer cmd, const char *name,
                          std::array<float, 4> color = {1.0F, 1.0F, 1.0F, 1.0F}) {
  if (vkCmdBeginDebugUtilsLabelEXT == nullptr) {
    return;
  }
  const VkDebugUtilsLabelEXT label{
      .sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT,
      .pLabelName = name,
      .color = {color[0], color[1], color[2], color[3]},
  };
  vkCmdBeginDebugUtilsLabelEXT(cmd, &label);
}

inline void CmdEndLabel(VkCommandBuffer cmd) {
  if (vkCmdEndDebugUtilsLabelEXT != nullptr) {
    vkCmdEndDebugUtilsLabelEXT(cmd);
  }
}

inline void CmdInsertLabel(VkCommandBuffer cmd, const char *name,
                           std::array<float, 4> color = {1.0F, 1.0F, 1.0F, 1.0F}) {
  if (vkCmdInsertDebugUtilsLabelEXT == nullptr) {
    return;
  }
  const VkDebugUtilsLabelEXT label{
      .sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT,
      .pLabelName = name,
      .color = {color[0], color[1], color[2], color[3]},
  };
  vkCmdInsertDebugUtilsLabelEXT(cmd, &label);
}

// RAII command-buffer debug label.
class ScopedCmdLabel final {
 public:
  ScopedCmdLabel(VkCommandBuffer cmd, const char *name,
                 std::array<float, 4> color = {1.0F, 1.0F, 1.0F, 1.0F})
      : cmd_(cmd) {
    CmdBeginLabel(cmd_, name, color);
  }

  ScopedCmdLabel(const ScopedCmdLabel &) = delete;
  auto operator=(const ScopedCmdLabel &) -> ScopedCmdLabel & = delete;

  ~ScopedCmdLabel() { CmdEndLabel(cmd_); }

  [[nodiscard]]
  explicit operator bool() const noexcept {
    return cmd_ != VK_NULL_HANDLE;
  }

 private:
  VkCommandBuffer cmd_ = VK_NULL_HANDLE;
};

}  // namespace vkw
