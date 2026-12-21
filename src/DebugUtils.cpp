#include "vkw/DebugUtils.hpp"

#include <cstdio>

namespace vkw {
namespace {

VkInstance g_debug_instance = VK_NULL_HANDLE;

}  // namespace

namespace detail {

void SetDebugInstance(VkInstance instance) { g_debug_instance = instance; }

}  // namespace detail

void SubmitDebugMessage(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                        VkDebugUtilsMessageTypeFlagsEXT type, std::string_view message) {
  if (g_debug_instance != VK_NULL_HANDLE && vkSubmitDebugUtilsMessageEXT != nullptr) {
    const std::string terminated(message);
    const VkDebugUtilsMessengerCallbackDataEXT data{
        .sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CALLBACK_DATA_EXT,
        .pMessageIdName = "vkwrap",
        .messageIdNumber = 0,
        .pMessage = terminated.c_str(),
        .queueLabelCount = 0,
        .pQueueLabels = nullptr,
        .cmdBufLabelCount = 0,
        .pCmdBufLabels = nullptr,
        .objectCount = 0,
        .pObjects = nullptr,
    };
    vkSubmitDebugUtilsMessageEXT(g_debug_instance, severity, type, &data);
    return;
  }
  const bool is_error =
      (static_cast<std::uint32_t>(severity)
       & static_cast<std::uint32_t>(VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT))
      != 0;
  std::fprintf(stderr, "[vkw][%s] %.*s\n", is_error ? "error" : "warn",
               static_cast<int>(message.size()), message.data());
}

}  // namespace vkw