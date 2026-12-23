#pragma once

#include <array>
#include <cstdint>
#include <string>

#include "vkw/Instance.hpp"

namespace vkw::example {

// Configures the LunarG VK_LAYER_LUNARG_screenshot layer for examples.
// Selected presented frames are written by the layer as
// <directory>/<frame>.ppm (frame numbers are 0-based).
struct ScreenshotConfig {
  // Layer frame list: comma-separated frames/ranges, e.g. "0", "1,3",
  // "0-4-2", or "all". Empty disables the screenshot layer.
  std::string frames;
  // Empty keeps the layer default (current working directory).
  std::string directory;
  // Empty keeps the layer default (USE_SWAPCHAIN_COLORSPACE).
  std::string format;

  [[nodiscard]]
  auto Enabled() const -> bool {
    return !frames.empty();
  }

  // Adds the screenshot layer and its layer settings to `create_info`. Call
  // before Instance::Init(); this object must stay alive until it returns.
  auto Configure(vkw::InstanceCreateInfo &create_info) -> bool;

 private:
  std::array<const char *, 1> layers_{"VK_LAYER_LUNARG_screenshot"};
  const char *frames_value_ = nullptr;
  const char *directory_value_ = nullptr;
  const char *format_value_ = nullptr;
  std::array<vkw::LayerSetting, 3> settings_{};
  std::uint32_t setting_count_ = 0;
};

}  // namespace vkw::example
