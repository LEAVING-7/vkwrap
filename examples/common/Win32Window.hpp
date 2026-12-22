#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <cstdint>
#include <string_view>

#include <windows.h>

namespace vkw::example {

struct WindowSize {
  std::uint32_t width = 0;
  std::uint32_t height = 0;
};

// Minimal Win32 top-level window wrapper for the examples: registers the
// shared window class, creates/shows the window, pumps messages and treats
// WM_CLOSE / WM_DESTROY / VK_ESCAPE as a request to stop. Rendering state
// (Vulkan surface, swapchain, ...) stays outside and can poll ClientSize()
// every frame.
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
};

}  // namespace vkw::example
