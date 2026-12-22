#include "common/Win32Window.hpp"

#include <cstdio>
#include <string>
#include <string_view>

namespace vkw::example {

namespace {

constexpr wchar_t kWindowClassName[] = L"VkwExampleWindow";

auto MouseX(LPARAM lparam) -> std::int32_t { return static_cast<std::int16_t>(LOWORD(lparam)); }

auto MouseY(LPARAM lparam) -> std::int32_t { return static_cast<std::int16_t>(HIWORD(lparam)); }

auto WheelDelta(WPARAM wparam) -> float {
  return static_cast<float>(static_cast<std::int16_t>(HIWORD(wparam)))
         / static_cast<float>(WHEEL_DELTA);
}

auto Utf8ToWide(std::string_view text) -> std::wstring {
  if (text.empty()) {
    return {};
  }
  const auto size = static_cast<int>(text.size());
  const int required = MultiByteToWideChar(CP_UTF8, 0, text.data(), size, nullptr, 0);
  if (required <= 0) {
    return {};
  }
  std::wstring wide(static_cast<std::size_t>(required), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, text.data(), size, wide.data(), required);
  return wide;
}

}  // namespace

Win32Window::~Win32Window() { Shutdown(); }

auto Win32Window::Init(std::string_view title, std::uint32_t width, std::uint32_t height) -> bool {
  if (hwnd_ != nullptr) {
    std::fprintf(stderr, "Win32Window: already initialized\n");
    return false;
  }
  hinstance_ = GetModuleHandleW(nullptr);
  if (hinstance_ == nullptr) {
    std::fprintf(stderr, "Win32Window: GetModuleHandleW failed (error %lu)\n",
                 static_cast<unsigned long>(GetLastError()));
    return false;
  }

  static bool class_registered = false;
  if (!class_registered) {
    WNDCLASSEXW window_class{};
    window_class.cbSize = sizeof(WNDCLASSEXW);
    window_class.style = CS_HREDRAW | CS_VREDRAW;
    window_class.lpfnWndProc = &Win32Window::WindowProc;
    window_class.hInstance = hinstance_;
    window_class.lpszClassName = kWindowClassName;
    if (RegisterClassExW(&window_class) == 0) {
      std::fprintf(stderr, "Win32Window: RegisterClassExW failed (error %lu)\n",
                   static_cast<unsigned long>(GetLastError()));
      return false;
    }
    class_registered = true;
  }

  RECT window_rect{0, 0, static_cast<LONG>(width), static_cast<LONG>(height)};
  if (AdjustWindowRect(&window_rect, WS_OVERLAPPEDWINDOW, FALSE) == 0) {
    std::fprintf(stderr, "Win32Window: AdjustWindowRect failed (error %lu)\n",
                 static_cast<unsigned long>(GetLastError()));
    return false;
  }
  const std::wstring wide_title = Utf8ToWide(title);
  hwnd_ = CreateWindowExW(0, kWindowClassName, wide_title.c_str(), WS_OVERLAPPEDWINDOW,
                          CW_USEDEFAULT, CW_USEDEFAULT, window_rect.right - window_rect.left,
                          window_rect.bottom - window_rect.top, nullptr, nullptr, hinstance_, this);
  if (hwnd_ == nullptr) {
    std::fprintf(stderr, "Win32Window: CreateWindowExW failed (error %lu)\n",
                 static_cast<unsigned long>(GetLastError()));
    return false;
  }
  closed_ = false;
  mouse_delta_x_ = 0;
  mouse_delta_y_ = 0;
  wheel_delta_ = 0.0F;
  mouse_left_ = false;
  mouse_middle_ = false;
  mouse_right_ = false;
  mouse_position_valid_ = false;
  // Show without activating and send to the back of the z-order so running
  // an example does not steal focus from the user's foreground work; the
  // window becomes active normally once clicked.
  ShowWindow(hwnd_, SW_SHOWNOACTIVATE);
  SetWindowPos(hwnd_, HWND_BOTTOM, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE);
  UpdateWindow(hwnd_);
  return true;
}

void Win32Window::Shutdown() {
  if (hwnd_ != nullptr) {
    if (GetCapture() == hwnd_) {
      ReleaseCapture();
    }
    DestroyWindow(hwnd_);
    hwnd_ = nullptr;
  }
  keys_down_.fill(false);
  closed_ = true;
  mouse_left_ = false;
  mouse_middle_ = false;
  mouse_right_ = false;
  mouse_delta_x_ = 0;
  mouse_delta_y_ = 0;
  wheel_delta_ = 0.0F;
  mouse_position_valid_ = false;
}

auto Win32Window::ProcessMessages() -> bool {
  MSG message{};
  while (PeekMessageW(&message, nullptr, 0, 0, PM_REMOVE) != 0) {
    if (message.message == WM_QUIT) {
      closed_ = true;
      return false;
    }
    TranslateMessage(&message);
    DispatchMessageW(&message);
    if (closed_) {
      return false;
    }
  }
  return !closed_;
}

auto Win32Window::TakeMouseInput() -> MouseInput {
  const MouseInput input{
      .x = mouse_x_,
      .y = mouse_y_,
      .delta_x = mouse_delta_x_,
      .delta_y = mouse_delta_y_,
      .wheel_steps = wheel_delta_,
      .left = mouse_left_,
      .middle = mouse_middle_,
      .right = mouse_right_,
  };
  mouse_delta_x_ = 0;
  mouse_delta_y_ = 0;
  wheel_delta_ = 0.0F;
  return input;
}

auto Win32Window::ClientSize() const -> WindowSize {
  RECT rect{};
  if (hwnd_ == nullptr || GetClientRect(hwnd_, &rect) == 0) {
    return {};
  }
  return WindowSize{
      .width = static_cast<std::uint32_t>(rect.right - rect.left),
      .height = static_cast<std::uint32_t>(rect.bottom - rect.top),
  };
}

auto CALLBACK Win32Window::WindowProc(HWND hwnd, UINT message, WPARAM wparam, LPARAM lparam)
    -> LRESULT {
  auto *window = reinterpret_cast<Win32Window *>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
  switch (message) {
    case WM_NCCREATE: {
      const auto *create = reinterpret_cast<const CREATESTRUCTW *>(lparam);
      window = static_cast<Win32Window *>(create->lpCreateParams);
      SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(window));
      break;
    }
    case WM_CLOSE:
      DestroyWindow(hwnd);
      return 0;
    case WM_DESTROY:
      if (window != nullptr) {
        window->hwnd_ = nullptr;
        window->closed_ = true;
        window->mouse_left_ = false;
        window->mouse_middle_ = false;
        window->mouse_right_ = false;
      }
      PostQuitMessage(0);
      return 0;
    case WM_KEYDOWN:
      if (window != nullptr) {
        window->keys_down_[static_cast<std::size_t>(wparam & 0xFFU)] = true;
      }
      if (wparam == VK_ESCAPE) {
        DestroyWindow(hwnd);
        return 0;
      }
      break;
    case WM_KEYUP:
      if (window != nullptr) {
        window->keys_down_[static_cast<std::size_t>(wparam & 0xFFU)] = false;
      }
      break;
    case WM_MOUSEMOVE:
      if (window != nullptr) {
        const auto x = MouseX(lparam);
        const auto y = MouseY(lparam);
        if (window->mouse_position_valid_) {
          window->mouse_delta_x_ += x - window->mouse_x_;
          window->mouse_delta_y_ += y - window->mouse_y_;
        }
        window->mouse_x_ = x;
        window->mouse_y_ = y;
        window->mouse_position_valid_ = true;
      }
      return 0;
    case WM_LBUTTONDOWN:
    case WM_RBUTTONDOWN:
    case WM_MBUTTONDOWN:
      if (window != nullptr) {
        const auto x = MouseX(lparam);
        const auto y = MouseY(lparam);
        window->mouse_x_ = x;
        window->mouse_y_ = y;
        window->mouse_position_valid_ = true;
        if (message == WM_LBUTTONDOWN) {
          window->mouse_left_ = true;
        } else if (message == WM_RBUTTONDOWN) {
          window->mouse_right_ = true;
        } else {
          window->mouse_middle_ = true;
        }
        if (GetCapture() != hwnd) {
          SetCapture(hwnd);
        }
      }
      return 0;
    case WM_LBUTTONUP:
    case WM_RBUTTONUP:
    case WM_MBUTTONUP:
      if (window != nullptr) {
        if (message == WM_LBUTTONUP) {
          window->mouse_left_ = false;
        } else if (message == WM_RBUTTONUP) {
          window->mouse_right_ = false;
        } else {
          window->mouse_middle_ = false;
        }
        if (!window->mouse_left_ && !window->mouse_middle_ && !window->mouse_right_) {
          ReleaseCapture();
        }
      }
      return 0;
    case WM_MOUSEWHEEL:
      if (window != nullptr) {
        window->wheel_delta_ += WheelDelta(wparam);
      }
      return 0;
    case WM_CAPTURECHANGED:
      if (window != nullptr) {
        window->mouse_left_ = false;
        window->mouse_middle_ = false;
        window->mouse_right_ = false;
      }
      return 0;
    case WM_KILLFOCUS:
      if (window != nullptr) {
        window->keys_down_.fill(false);
        window->mouse_left_ = false;
        window->mouse_middle_ = false;
        window->mouse_right_ = false;
        if (GetCapture() == hwnd) {
          ReleaseCapture();
        }
      }
      break;
    case WM_ERASEBKGND:
      return 1;
    default:
      break;
  }
  return DefWindowProcW(hwnd, message, wparam, lparam);
}

}  // namespace vkw::example
