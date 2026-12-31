#pragma once

#include <format>
#include <utility>

#include "vkw/DebugUtils.hpp"

#include <volk.h>

namespace vkw::internal {

// Framework-internal diagnostics routing. No instance/device context means
// there is no diagnostic sink to reach, so these messages are dropped.
// Contextless reporting is intentionally not part of the public headers.
void SubmitDebugMessage(const Instance *inst, VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                        VkDebugUtilsMessageTypeFlagsEXT type, const char *message);

template <typename... Args>
void ReportError(std::format_string<Args...> fmt, Args &&...args) {
  const auto message = std::format(fmt, std::forward<Args>(args)...);
  SubmitDebugMessage(nullptr, VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT,
                     VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT, message.c_str());
}

template <typename... Args>
void ReportWarning(std::format_string<Args...> fmt, Args &&...args) {
  const auto message = std::format(fmt, std::forward<Args>(args)...);
  SubmitDebugMessage(nullptr, VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT,
                     VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT, message.c_str());
}

}  // namespace vkw::internal
