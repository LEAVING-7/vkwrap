#include "vkw/DebugUtils.hpp"

#include <cstdio>

#include "vkw/Device.hpp"
#include "vkw/Instance.hpp"

namespace vkw {

namespace {

void SubmitMessage(VkInstance inst, const VolkInstanceTable &table,
                   VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                   VkDebugUtilsMessageTypeFlagsEXT type, const char *message) {
  if (inst != VK_NULL_HANDLE && table.vkSubmitDebugUtilsMessageEXT != nullptr) {
    const VkDebugUtilsMessengerCallbackDataEXT data{
        .sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CALLBACK_DATA_EXT,
        .pMessageIdName = "vkwrap",
        .messageIdNumber = 0,
        .pMessage = message,
        .queueLabelCount = 0,
        .pQueueLabels = nullptr,
        .cmdBufLabelCount = 0,
        .pCmdBufLabels = nullptr,
        .objectCount = 0,
        .pObjects = nullptr,
    };
    table.vkSubmitDebugUtilsMessageEXT(inst, severity, type, &data);
    return;
  }
  const bool is_error =
      (static_cast<std::uint32_t>(severity)
       & static_cast<std::uint32_t>(VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT))
      != 0;
  std::fprintf(stderr, "[vkw][%s] %s\n", is_error ? "error" : "warn", message);
}

}  // namespace

void SubmitDebugMessage(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                        VkDebugUtilsMessageTypeFlagsEXT type, const char *message) {
  if (message == nullptr) {
    message = "";
  }
  SubmitMessage(VK_NULL_HANDLE, {}, severity, type, message);
}

void SubmitDebugMessage(const Instance &inst, VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                        VkDebugUtilsMessageTypeFlagsEXT type, const char *message) {
  if (message == nullptr) {
    message = "";
  }
  SubmitMessage(inst.Handle(), inst.InstTable(), severity, type, message);
}

void SubmitDebugMessage(const Device &dev, VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                        VkDebugUtilsMessageTypeFlagsEXT type, const char *message) {
  if (message == nullptr) {
    message = "";
  }
  if (!static_cast<bool>(dev)) {
    SubmitMessage(VK_NULL_HANDLE, {}, severity, type, message);
    return;
  }
  SubmitMessage(dev.Inst().Handle(), dev.InstTable(), severity, type, message);
}

void SetObjectName(const Device &dev, VkObjectType object_type, std::uint64_t object_handle,
                   const char *name) {
  if (!static_cast<bool>(dev) || name == nullptr || object_handle == 0
      || dev.InstTable().vkSetDebugUtilsObjectNameEXT == nullptr) {
    return;
  }
  const VkDebugUtilsObjectNameInfoEXT info{
      .sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT,
      .objectType = object_type,
      .objectHandle = object_handle,
      .pObjectName = name,
  };
  (void)dev.InstTable().vkSetDebugUtilsObjectNameEXT(dev.Handle(), &info);
}

void CmdBeginLabel(const Device &dev, VkCommandBuffer cmd, const char *name,
                   std::array<float, 4> color) {
  if (cmd == VK_NULL_HANDLE || name == nullptr
      || dev.InstTable().vkCmdBeginDebugUtilsLabelEXT == nullptr) {
    return;
  }
  const VkDebugUtilsLabelEXT label{
      .sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT,
      .pLabelName = name,
      .color = {color[0], color[1], color[2], color[3]},
  };
  dev.InstTable().vkCmdBeginDebugUtilsLabelEXT(cmd, &label);
}

void CmdEndLabel(const Device &dev, VkCommandBuffer cmd) {
  if (cmd == VK_NULL_HANDLE || dev.InstTable().vkCmdEndDebugUtilsLabelEXT == nullptr) {
    return;
  }
  dev.InstTable().vkCmdEndDebugUtilsLabelEXT(cmd);
}

void CmdInsertLabel(const Device &dev, VkCommandBuffer cmd, const char *name,
                    std::array<float, 4> color) {
  if (cmd == VK_NULL_HANDLE || name == nullptr
      || dev.InstTable().vkCmdInsertDebugUtilsLabelEXT == nullptr) {
    return;
  }
  const VkDebugUtilsLabelEXT label{
      .sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT,
      .pLabelName = name,
      .color = {color[0], color[1], color[2], color[3]},
  };
  dev.InstTable().vkCmdInsertDebugUtilsLabelEXT(cmd, &label);
}

ScopedCmdLabel::ScopedCmdLabel(const Device &dev, VkCommandBuffer cmd, const char *name,
                               std::array<float, 4> color)
    : dev_(&dev), cmd_(cmd) {
  CmdBeginLabel(*dev_, cmd_, name, color);
}

ScopedCmdLabel::~ScopedCmdLabel() {
  if (dev_ != nullptr) {
    CmdEndLabel(*dev_, cmd_);
  }
}

}  // namespace vkw
