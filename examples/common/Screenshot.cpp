#include "common/Screenshot.hpp"

#include <cstdio>
#include <filesystem>
#include <span>
#include <system_error>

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
      std::fprintf(stderr, "screenshot: failed to create directory '%s': %s\n", directory.c_str(),
                   error.message().c_str());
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
  create_info.layer_settings = std::span(settings_).first(setting_count_);
  return true;
}

}  // namespace vkw::example
