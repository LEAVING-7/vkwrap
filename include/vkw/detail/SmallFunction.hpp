#pragma once

#include <cstddef>
#include <new>
#include <type_traits>
#include <utility>

namespace vkw::detail {

// Move-only callable wrapper with inline storage (small-buffer optimization).
// Callables that fit inline and are nothrow-move-constructible are stored in
// place; larger or throwing-move callables fall back to a heap allocation.
// Intended for detail/internal callback storage where avoiding per-frame
// allocations matters.
template <typename Signature, std::size_t InlineSize = 192>
class SmallFunction;

template <typename R, typename... Args, std::size_t InlineSize>
class SmallFunction<R(Args...), InlineSize> final {
 public:
  static constexpr std::size_t kInlineSize = InlineSize;

  SmallFunction() = default;
  SmallFunction(const SmallFunction &) = delete;
  auto operator=(const SmallFunction &) -> SmallFunction & = delete;

  SmallFunction(SmallFunction &&other) noexcept { *this = std::move(other); }

  auto operator=(SmallFunction &&other) noexcept -> SmallFunction & {
    if (this != &other) {
      Reset();
      if (other.ops_ != nullptr) {
        other.ops_->move(*this, other);
        ops_ = other.ops_;
        other.ops_ = nullptr;
      }
    }
    return *this;
  }

  template <typename F,
            typename = std::enable_if_t<!std::is_same_v<std::decay_t<F>, SmallFunction>>>
  explicit SmallFunction(F &&callable) {
    Assign(std::forward<F>(callable));
  }

  ~SmallFunction() { Reset(); }

  [[nodiscard]]
  explicit operator bool() const noexcept {
    return ops_ != nullptr;
  }

  R operator()(Args... args) const {
    if (ops_ == nullptr) {
      if constexpr (!std::is_void_v<R>) {
        return R{};
      }
      return;
    }
    if constexpr (std::is_void_v<R>) {
      ops_->invoke(const_cast<SmallFunction &>(*this), std::forward<Args>(args)...);
      return;
    } else {
      return ops_->invoke(const_cast<SmallFunction &>(*this), std::forward<Args>(args)...);
    }
  }

 private:
  struct Ops {
    R (*invoke)(SmallFunction &, Args...);
    void (*destroy)(SmallFunction &) noexcept;
    void (*move)(SmallFunction &, SmallFunction &) noexcept;
  };

  template <typename F>
  static R InvokeInline(SmallFunction &self, Args... args) {
    return (*static_cast<F *>(static_cast<void *>(self.storage_)))(std::forward<Args>(args)...);
  }

  template <typename F>
  static void DestroyInline(SmallFunction &self) noexcept {
    static_cast<F *>(static_cast<void *>(self.storage_))->~F();
  }

  template <typename F>
  static void MoveInline(SmallFunction &dst, SmallFunction &src) noexcept {
    auto *src_object = static_cast<F *>(static_cast<void *>(src.storage_));
    ::new (static_cast<void *>(dst.storage_)) F(std::move(*src_object));
    src_object->~F();
  }

  template <typename F>
  static R InvokeHeap(SmallFunction &self, Args... args) {
    return (*static_cast<F *>(self.heap_))(std::forward<Args>(args)...);
  }

  template <typename F>
  static void DestroyHeap(SmallFunction &self) noexcept {
    delete static_cast<F *>(self.heap_);
    self.heap_ = nullptr;
  }

  template <typename F>
  static void MoveHeap(SmallFunction &dst, SmallFunction &src) noexcept {
    dst.heap_ = src.heap_;
    src.heap_ = nullptr;
  }

  template <typename F>
  static constexpr Ops kInlineOps = {&InvokeInline<F>, &DestroyInline<F>, &MoveInline<F>};

  template <typename F>
  static constexpr Ops kHeapOps = {&InvokeHeap<F>, &DestroyHeap<F>, &MoveHeap<F>};

  template <typename F>
  void Assign(F &&callable) {
    using Callable = std::decay_t<F>;
    static_assert(std::is_invocable_r_v<R, Callable &, Args...>,
                  "SmallFunction callable must be invocable with the given signature");
    Reset();
    constexpr bool kInline = sizeof(Callable) <= kInlineSize
                             && alignof(Callable) <= alignof(std::max_align_t)
                             && std::is_nothrow_move_constructible_v<Callable>;
    if constexpr (kInline) {
      ::new (static_cast<void *>(storage_)) Callable(std::forward<F>(callable));
      ops_ = &kInlineOps<Callable>;
    } else {
      heap_ = new Callable(std::forward<F>(callable));
      ops_ = &kHeapOps<Callable>;
    }
  }

  void Reset() noexcept {
    if (ops_ != nullptr) {
      ops_->destroy(*this);
      ops_ = nullptr;
    }
  }

  alignas(std::max_align_t) std::byte storage_[kInlineSize]{};
  void *heap_ = nullptr;
  const Ops *ops_ = nullptr;
};

}  // namespace vkw::detail
