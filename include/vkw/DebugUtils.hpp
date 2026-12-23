#pragma once

#include <array>
#include <cstdint>
#include <format>
#include <string>
#include <type_traits>
#include <utility>

#include <volk.h>

namespace vkw {

class Device;
class Instance;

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

}  // namespace detail

// Submits a debug message through vkSubmitDebugUtilsMessageEXT when a
// instance/device is supplied; the contextless overload writes to stderr.
// `message` must be null-terminated.
void SubmitDebugMessage(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                        VkDebugUtilsMessageTypeFlagsEXT type, const char *message);
void SubmitDebugMessage(const Instance &inst, VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                        VkDebugUtilsMessageTypeFlagsEXT type, const char *message);
void SubmitDebugMessage(const Device &dev, VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                        VkDebugUtilsMessageTypeFlagsEXT type, const char *message);

// Formats an error / warning and submits it through vkSubmitDebugUtilsMessageEXT
// (or stderr without an instance/device).
template <typename... Args>
void ReportError(std::format_string<Args...> fmt, Args &&...args) {
  const auto message = std::format(fmt, std::forward<Args>(args)...);
  SubmitDebugMessage(VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT,
                     VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT, message.c_str());
}

template <typename... Args>
void ReportError(const Instance &inst, std::format_string<Args...> fmt, Args &&...args) {
  const auto message = std::format(fmt, std::forward<Args>(args)...);
  SubmitDebugMessage(inst, VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT,
                     VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT, message.c_str());
}

template <typename... Args>
void ReportError(const Device &dev, std::format_string<Args...> fmt, Args &&...args) {
  const auto message = std::format(fmt, std::forward<Args>(args)...);
  SubmitDebugMessage(dev, VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT,
                     VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT, message.c_str());
}

template <typename... Args>
void ReportWarning(std::format_string<Args...> fmt, Args &&...args) {
  const auto message = std::format(fmt, std::forward<Args>(args)...);
  SubmitDebugMessage(VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT,
                     VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT, message.c_str());
}

template <typename... Args>
void ReportWarning(const Instance &inst, std::format_string<Args...> fmt, Args &&...args) {
  const auto message = std::format(fmt, std::forward<Args>(args)...);
  SubmitDebugMessage(inst, VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT,
                     VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT, message.c_str());
}

template <typename... Args>
void ReportWarning(const Device &dev, std::format_string<Args...> fmt, Args &&...args) {
  const auto message = std::format(fmt, std::forward<Args>(args)...);
  SubmitDebugMessage(dev, VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT,
                     VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT, message.c_str());
}

// Names a Vulkan object for debuggers / validation messages. No-op when the
// VK_EXT_debug_utils functions are unavailable. `name` must be null-terminated
// and stay alive for the duration of this call.
void SetObjectName(const Device &dev, VkObjectType object_type, std::uint64_t object_handle,
                   const char *name);

template <typename T>
void SetObjectName(const Device &dev, T object, const char *name) {
  constexpr VkObjectType kObjectType = GetObjectType<T>();
  static_assert(kObjectType != VK_OBJECT_TYPE_UNKNOWN, "Unsupported handle type for naming");
  SetObjectName(dev, kObjectType, detail::HandleToUint64(object), name);
}

void CmdBeginLabel(const Device &dev, VkCommandBuffer cmd, const char *name,
                   std::array<float, 4> color = {1.0F, 1.0F, 1.0F, 1.0F});
void CmdEndLabel(const Device &dev, VkCommandBuffer cmd);
void CmdInsertLabel(const Device &dev, VkCommandBuffer cmd, const char *name,
                    std::array<float, 4> color = {1.0F, 1.0F, 1.0F, 1.0F});

// RAII command-buffer debug label.
class ScopedCmdLabel final {
 public:
  ScopedCmdLabel(const Device &dev, VkCommandBuffer cmd, const char *name,
                 std::array<float, 4> color = {1.0F, 1.0F, 1.0F, 1.0F});
  ScopedCmdLabel(const ScopedCmdLabel &) = delete;
  auto operator=(const ScopedCmdLabel &) -> ScopedCmdLabel & = delete;
  ~ScopedCmdLabel();

  [[nodiscard]]
  explicit operator bool() const noexcept {
    return cmd_ != VK_NULL_HANDLE;
  }

 private:
  const Device *dev_ = nullptr;
  VkCommandBuffer cmd_ = VK_NULL_HANDLE;
};

}  // namespace vkw
