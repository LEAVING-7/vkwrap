#include "vkw/DebugUtils.hpp"

#include "Internal/DebugUtils.hpp"
#include "vkw/Device.hpp"
#include "vkw/Instance.hpp"

namespace vkw {

namespace {

// Framework diagnostics go only to the application callback registered on
// the instance (never vkSubmitDebugUtilsMessageEXT, never stderr). With no
// instance/sink there is nowhere to route the message, so it is dropped.
void SubmitMessage(const DiagnosticSink *sink, VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                   VkDebugUtilsMessageTypeFlagsEXT type, const char *message) {
  if (sink != nullptr && sink->callback != nullptr) {
    sink->callback(sink->user_data, severity, type, message);
  }
}

}  // namespace

namespace internal {

void SubmitDebugMessage(const Instance *inst, VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                        VkDebugUtilsMessageTypeFlagsEXT type, const char *message) {
  if (inst == nullptr || message == nullptr) {
    return;
  }
  SubmitMessage(&inst->Diagnostics(), severity, type, message);
}

}  // namespace internal

void SubmitDebugMessage(const Instance &inst, VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                        VkDebugUtilsMessageTypeFlagsEXT type, const char *message) {
  internal::SubmitDebugMessage(&inst, severity, type, message);
}

void SubmitDebugMessage(const Device &dev, VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                        VkDebugUtilsMessageTypeFlagsEXT type, const char *message) {
  internal::SubmitDebugMessage(static_cast<bool>(dev) ? &dev.Inst() : nullptr, severity, type,
                               message);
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
