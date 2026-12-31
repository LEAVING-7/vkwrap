#pragma once

#include <format>
#include <utility>

#include "vkw/Assert.hpp"
#include "vkw/DebugUtils.hpp"
#include "vkw/Device.hpp"
#include "vkw/Instance.hpp"

namespace vkw::detail {

// Framework-internal diagnostics routing. Messages go only to the instance's
// DiagnosticSink callback; no callback means the message is dropped. `inst`
// and `message` must be non-null and `message` must be null-terminated.
void SubmitDebugMessage(const Instance *inst, VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                        VkDebugUtilsMessageTypeFlagsEXT type, const char *message);

template <typename... Args>
void ReportError(const Instance &inst, std::format_string<Args...> fmt, Args &&...args) {
  const auto message = std::format(fmt, std::forward<Args>(args)...);
  SubmitDebugMessage(&inst, VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT,
                     VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT, message.c_str());
}

template <typename... Args>
void ReportError(const Device &dev, std::format_string<Args...> fmt, Args &&...args) {
  VKW_ASSERT(static_cast<bool>(dev));
  const auto message = std::format(fmt, std::forward<Args>(args)...);
  SubmitDebugMessage(&dev.Inst(), VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT,
                     VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT, message.c_str());
}

template <typename... Args>
void ReportWarning(const Instance &inst, std::format_string<Args...> fmt, Args &&...args) {
  const auto message = std::format(fmt, std::forward<Args>(args)...);
  SubmitDebugMessage(&inst, VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT,
                     VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT, message.c_str());
}

template <typename... Args>
void ReportWarning(const Device &dev, std::format_string<Args...> fmt, Args &&...args) {
  VKW_ASSERT(static_cast<bool>(dev));
  const auto message = std::format(fmt, std::forward<Args>(args)...);
  SubmitDebugMessage(&dev.Inst(), VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT,
                     VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT, message.c_str());
}

}  // namespace vkw::detail
