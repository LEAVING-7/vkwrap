#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <array>
#include <cstdint>
#include <string_view>

#include <windows.h>

namespace vkw::example {

struct WindowSize {
  std::uint32_t width = 0;
  std::uint32_t height = 0;
};

// Mouse state snapshot. Deltas and wheel steps accumulate while messages are
// pumped and are reset when TakeMouseInput() is called.
struct MouseInput {
  std::int32_t x = 0;
  std::int32_t y = 0;
  std::int32_t delta_x = 0;
  std::int32_t delta_y = 0;
  float wheel_steps = 0.0F;
  bool left = false;
  bool middle = false;
  bool right = false;
};

// Minimal Win32 top-level window wrapper for the examples: registers the
// shared window class, creates/shows the window, pumps messages and treats
// WM_CLOSE / WM_DESTROY / VK_ESCAPE as a request to stop. Rendering state
// (Vulkan surface, swapchain, ...) stays outside. Mouse drags are tracked while
// a button is held (with mouse capture) and can be polled through
// TakeMouseInput().
class Win32Window final {
 public:
  Win32Window() = default;
  Win32Window(const Win32Window &) = delete;
  auto operator=(const Win32Window &) -> Win32Window & = delete;
  ~Win32Window();

  auto Init(std::string_view title, std::uint32_t width, std::uint32_t height) -> bool;
  void Shutdown();

  // Dispatches all pending messages for this thread. Returns false once the
  // window has been closed (or WM_QUIT was received).
  auto ProcessMessages() -> bool;

  // Returns the current button state and accumulated mouse motion / wheel
  // delta since the previous call, then resets the accumulated deltas.
  auto TakeMouseInput() -> MouseInput;

  // True while the given virtual key (e.g. 'W', VK_SHIFT) is held down.
  [[nodiscard]]
  auto IsKeyDown(int virtual_key) const -> bool {
    return virtual_key >= 0 && virtual_key < 256
           && keys_down_[static_cast<std::size_t>(virtual_key)];
  }

  [[nodiscard]]
  auto Handle() const -> HWND {
    return hwnd_;
  }

  [[nodiscard]]
  auto Instance() const -> HINSTANCE {
    return hinstance_;
  }

  [[nodiscard]]
  auto ClientSize() const -> WindowSize;

  [[nodiscard]]
  auto Closed() const -> bool {
    return closed_;
  }

 private:
  static auto CALLBACK WindowProc(HWND hwnd, UINT message, WPARAM wparam, LPARAM lparam) -> LRESULT;

  HINSTANCE hinstance_ = nullptr;
  HWND hwnd_ = nullptr;
  bool closed_ = false;
  std::int32_t mouse_x_ = 0;
  std::int32_t mouse_y_ = 0;
  std::int32_t mouse_delta_x_ = 0;
  std::int32_t mouse_delta_y_ = 0;
  float wheel_delta_ = 0.0F;
  bool mouse_left_ = false;
  bool mouse_middle_ = false;
  bool mouse_right_ = false;
  bool mouse_position_valid_ = false;
  std::array<bool, 256> keys_down_{};
};

}  // namespace vkw::example
