#include "common/Screenshot.hpp"

#include <filesystem>
#include <span>
#include <system_error>

#include "vkw/DebugUtils.hpp"

namespace vkw::example {

namespace {

constexpr const char *kScreenshotLayerName = "VK_LAYER_LUNARG_screenshot";
constexpr const char *kFramesSettingName = "frames";
constexpr const char *kDirectorySettingName = "dir";
constexpr const char *kFormatSettingName = "format";

}  // namespace

auto ScreenshotConfig::Configure(vkw::InstanceCreateInfo &create_info) -> bool {
  setting_count_ = 0;
  if (!Enabled()) {
    return true;
  }

  if (!directory.empty()) {
    std::error_code error;
    std::filesystem::create_directories(directory, error);
    if (error) {
      ReportError("screenshot: failed to create directory '{}': {}", directory, error.message());
      return false;
    }
  }

  frames_value_ = frames.c_str();
  directory_value_ = directory.c_str();
  format_value_ = format.c_str();

  const auto add_setting = [&](const char *name, const char *const *value) {
    settings_[setting_count_++] = vkw::LayerSetting{
        .layer_name = kScreenshotLayerName,
        .setting_name = name,
        .type = VK_LAYER_SETTING_TYPE_STRING_EXT,
        .value_count = 1,
        .values = value,
    };
  };
  add_setting(kFramesSettingName, &frames_value_);
  if (!directory.empty()) {
    add_setting(kDirectorySettingName, &directory_value_);
  }
  if (!format.empty()) {
    add_setting(kFormatSettingName, &format_value_);
  }

  create_info.instance_layers = layers_;
  create_info.layer_settings = std::span<const vkw::LayerSetting>(settings_.data(), setting_count_);
  return true;
}

}  // namespace vkw::example
