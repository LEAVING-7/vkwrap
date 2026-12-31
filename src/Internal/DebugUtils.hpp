#pragma once

#include <format>
#include <utility>

#include "vkw/DebugUtils.hpp"
#include "vkw/Device.hpp"
#include "vkw/Instance.hpp"

namespace vkw::detail {

// Framework-internal diagnostics routing. Messages go only to the instance's
// DiagnosticSink callback; no context or no callback means the message is
// dropped. `message` must be null-terminated.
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
  const auto message = std::format(fmt, std::forward<Args>(args)...);
  SubmitDebugMessage(static_cast<bool>(dev) ? &dev.Inst() : nullptr,
                     VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT,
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
  const auto message = std::format(fmt, std::forward<Args>(args)...);
  SubmitDebugMessage(static_cast<bool>(dev) ? &dev.Inst() : nullptr,
                     VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT,
                     VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT, message.c_str());
}

}  // namespace vkw::detail
