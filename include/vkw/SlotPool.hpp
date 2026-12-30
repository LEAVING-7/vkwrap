#pragma once

#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

namespace vkw {

// Fixed-capacity generational slot pool: allocates integer slot indices
// from an intrusive free list (the next pointer lives in per-slot metadata,
// LIFO reuse) and hands out typed handles carrying a generation counter.
//
// Semantics (modelled on a generational object pool):
//  - Index 0 is a permanently reserved sentinel slot (never issued), so a
//    default/invalid Handle can never alias a real slot.
//  - Release() bumps the slot generation (skipping 0 on wraparound, since
//    generation 0 marks invalid handles) and pushes the slot back onto the
//    free list; any handle copied before the release then fails Validate().
//  - Clear() invalidates every outstanding handle the same way (all
//    generations bump, generation storage persists) and resets allocation
//    to a clean state; Init()/Reset() are the only operations that restart
//    generations from 1.
//  - Validate() is a real runtime check (range + alive + generation), not
//    assert-only, and Release() on a stale handle is a no-op returning
//    false. The Tag spelling makes handles of different pools statically
//    incompatible.
//
// The pool manages indices only; whatever a slot refers to (here:
// descriptor array elements) is owned and written by the caller.
template <typename Tag, typename IndexType = std::uint32_t>
class SlotPool final {
  static_assert(std::is_same_v<IndexType, std::uint16_t>
                    || std::is_same_v<IndexType, std::uint32_t>,
                "SlotPool index type must be uint16_t or uint32_t");

 public:
  static constexpr IndexType kInvalidIndex = std::numeric_limits<IndexType>::max();
  static constexpr IndexType kListEndSentinel = kInvalidIndex;

  struct Handle {
    IndexType index;
    IndexType generation;

    constexpr Handle() : index(kInvalidIndex), generation(0) {}

    constexpr Handle(IndexType handle_index, IndexType handle_generation)
        : index(handle_index), generation(handle_generation) {}

    [[nodiscard]]
    explicit operator bool() const noexcept {
      return generation != 0 && index != kInvalidIndex;
    }
  };

  SlotPool() = default;
  SlotPool(const SlotPool &) = delete;
  auto operator=(const SlotPool &) -> SlotPool & = delete;
  SlotPool(SlotPool &&) = default;
  auto operator=(SlotPool &&) -> SlotPool & = default;
  ~SlotPool() = default;

  // (Re)initializes the pool for `capacity` slots (including the reserved
  // slot 0). Generations restart at 1; use Clear() instead to invalidate
  // outstanding handles while preserving their generation history.
  void Init(IndexType capacity) {
    meta_.assign(capacity, Metadata{});
    free_head_ = kListEndSentinel;
    next_fresh_ = 1;
    live_count_ = 0;
  }

  // Destroys all bookkeeping; the pool is unusable until the next Init().
  void Reset() {
    meta_.clear();
    free_head_ = kListEndSentinel;
    next_fresh_ = 1;
    live_count_ = 0;
  }

  // Invalidates every outstanding handle (bumps each issued slot's
  // generation and clears its alive flag) and resets allocation, keeping
  // the generation tables. Indices below HighWaterMark() are exactly the
  // slots that were ever issued.
  void Clear() {
    for (IndexType index = 1; index < next_fresh_; ++index) {
      Metadata &slot = meta_[index];
      BumpGeneration(slot.generation);
      slot.alive = false;
      slot.next_free = kListEndSentinel;
    }
    free_head_ = kListEndSentinel;
    next_fresh_ = 1;
    live_count_ = 0;
  }

  // Takes a slot (LIFO reuse first, then the high-water cursor) and returns
  // its handle; an invalid handle when the pool is full/uninitialized.
  [[nodiscard]]
  auto Acquire() -> Handle {
    IndexType index = kListEndSentinel;
    if (free_head_ != kListEndSentinel) {
      index = free_head_;
      free_head_ = meta_[index].next_free;
      meta_[index].next_free = kListEndSentinel;
    } else if (next_fresh_ < Capacity()) {
      index = next_fresh_++;
    } else {
      return Handle{};
    }
    meta_[index].alive = true;
    ++live_count_;
    return Handle{index, meta_[index].generation};
  }

  // Returns a slot to the free list and invalidates `handle`. Returns
  // false (no-op) for an invalid, stale, already-released or slot-0 handle.
  auto Release(Handle handle) -> bool {
    if (!Validate(handle) || handle.index == 0) {
      return false;
    }
    Metadata &slot = meta_[handle.index];
    slot.alive = false;
    BumpGeneration(slot.generation);
    slot.next_free = free_head_;
    free_head_ = handle.index;
    --live_count_;
    return true;
  }

  // True while `handle` still refers to the current occupancy of its slot.
  [[nodiscard]]
  auto Validate(Handle handle) const -> bool {
    return static_cast<bool>(handle) && handle.index < Capacity() && meta_[handle.index].alive
           && meta_[handle.index].generation == handle.generation;
  }

  [[nodiscard]]
  auto Capacity() const -> IndexType {
    return static_cast<IndexType>(meta_.size());
  }

  [[nodiscard]]
  auto LiveCount() const -> IndexType {
    return live_count_;
  }

  // One past the highest index ever issued since Init()/Clear().
  [[nodiscard]]
  auto HighWaterMark() const -> IndexType {
    return next_fresh_;
  }

 private:
  struct Metadata {
    IndexType next_free = kListEndSentinel;
    IndexType generation = 1;
    bool alive = false;
  };

  static void BumpGeneration(IndexType &generation) {
    if (++generation == 0) {
      generation = 1;
    }
  }

  std::vector<Metadata> meta_;
  IndexType free_head_ = kListEndSentinel;
  IndexType next_fresh_ = 1;
  IndexType live_count_ = 0;
};

}  // namespace vkw
