#include "common/Win32Window.hpp"

#include <cstdio>
#include <string>
#include <string_view>

namespace vkw::example {

namespace {

constexpr wchar_t kWindowClassName[] = L"VkwExampleWindow";

auto Utf8ToWide(std::string_view text) -> std::wstring {
  if (text.empty()) {
    return {};
  }
  const std::string narrow(text);
  const auto size = static_cast<int>(narrow.size());
  const int required = MultiByteToWideChar(CP_UTF8, 0, narrow.c_str(), size, nullptr, 0);
  if (required <= 0) {
    return {};
  }
  std::wstring wide(static_cast<std::size_t>(required), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, narrow.c_str(), size, wide.data(), required);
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
  ShowWindow(hwnd_, SW_SHOW);
  UpdateWindow(hwnd_);
  return true;
}

void Win32Window::Shutdown() {
  if (hwnd_ != nullptr) {
    DestroyWindow(hwnd_);
    hwnd_ = nullptr;
  }
  closed_ = true;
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
      }
      PostQuitMessage(0);
      return 0;
    case WM_KEYDOWN:
      if (wparam == VK_ESCAPE) {
        DestroyWindow(hwnd);
        return 0;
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
