#pragma once

#include <cstdint>

#include "vkw/Allocator.hpp"
#include "vkw/Descriptors.hpp"
#include "vkw/Device.hpp"
#include "vkw/SlotPool.hpp"

#include <volk.h>

namespace vkw {

// Global bindless resources (descriptor set): fixed-capacity runtime arrays of
// sampled images, storage images, storage buffers and samplers, allocated from
// a dedicated update-after-bind pool. Shaders address entries with indices
// stored in material/frame buffers; slot 0 of every array holds a
// registry-owned dummy so a missing resource can never sample an unwritten
// descriptor. Bindings are partially bound, so unused slots may stay unwritten.
// Registration writes the descriptor in place and must not be called for slots
// a submitted draw may still read (callers wait for the device to go idle
// around scene reloads or retire slots through a deletion queue).
//
// All slot bookkeeping (free list, generations, liveness) lives in five
// SlotPool instances - one per array, distinguished by tag so handles of
// different resource kinds are statically incompatible. This class only adds
// the Vulkan side: the set layout/pool and the descriptor writes per
// registration/release.
class BindlessResources final {
 private:
  // Pool tags: distinct types make handles of different arrays statically
  // incompatible. Declared before the public aliases that reference them.
  struct SampledTag {};

  struct StorageImageTag {};

  struct StorageBufferTag {};

  struct SamplerTag {};

  struct SampledCubeTag {};

 public:
  static constexpr std::uint32_t kInvalidIndex = UINT32_MAX;
  static constexpr std::uint32_t kMaxSampledImages = 1024;
  static constexpr std::uint32_t kMaxSamplers = 1024;
  static constexpr std::uint32_t kMaxStorageImages = 64;
  static constexpr std::uint32_t kMaxStorageBuffers = 64;
  static constexpr std::uint32_t kMaxSampledCubes = 64;

  // Generational slot handles, one distinct type per array. `index` is the
  // descriptor array element shaders use; `generation` identifies this
  // occupancy of the slot (see SlotPool).
  using SampledHandle = SlotPool<SampledTag>::Handle;
  using StorageImageHandle = SlotPool<StorageImageTag>::Handle;
  using StorageBufferHandle = SlotPool<StorageBufferTag>::Handle;
  using SamplerHandle = SlotPool<SamplerTag>::Handle;
  using SampledCubeHandle = SlotPool<SampledCubeTag>::Handle;

  BindlessResources() = default;
  BindlessResources(const BindlessResources &) = delete;
  auto operator=(const BindlessResources &) -> BindlessResources & = delete;
  ~BindlessResources();

  // Creates the set layout/pool/set and the slot-0 dummy resources (a 1x1
  // white sampled image + sampler, a 1x1 storage image and a small storage
  // buffer). The dummy upload is flushed and waited on before returning.
  auto Init(const Device &device, Allocator &allocator, Uploader &uploader) -> bool;
  void Shutdown();

  // Whole-table destruction: every previously issued slot returns to its
  // dummy and gets a fresh generation (invalidating every outstanding
  // handle), so a new scene re-registers from a clean state. Requires an
  // idle device.
  void Clear();

  [[nodiscard]]
  auto Layout() const -> const DescriptorSetLayout & {
    return layout_;
  }

  [[nodiscard]]
  auto Set() const -> const DescriptorSet & {
    return set_;
  }

  // Slot-0 dummy sampler; usable wherever a combined-sampler descriptor is
  // needed but its state is irrelevant (e.g. texelFetch-only textures).
  [[nodiscard]]
  auto DummySampler() const -> VkSampler {
    return dummy_sampler_.Handle();
  }

  // Nearest-filter dummy sampler for texelFetch-only combined descriptors
  // over integer textures (linear filtering is illegal on those formats).
  [[nodiscard]]
  auto DummyNearestSampler() const -> VkSampler {
    return dummy_nearest_sampler_.Handle();
  }

  // Registers one array element and returns its generational handle (an
  // invalid handle when the array is full / the registry is not
  // initialized). The handle's `index` is what shaders address.
  auto RegisterSampled(VkImageView view) -> SampledHandle;
  auto RegisterSampledCube(VkImageView view) -> SampledCubeHandle;
  auto RegisterSampler(VkSampler sampler) -> SamplerHandle;
  auto RegisterStorageImage(VkImageView view) -> StorageImageHandle;
  auto RegisterStorageBuffer(VkBuffer buffer, VkDeviceSize offset = 0,
                             VkDeviceSize size = VK_WHOLE_SIZE) -> StorageBufferHandle;

  // Retires one registration: restores the slot-0 dummy descriptor, bumps
  // the slot generation (invalidating `handle` and any copies), and returns
  // the index to the pool's free list for LIFO reuse. Returns false (no-op)
  // for an invalid, stale or already-unregistered handle. Slot 0 cannot be
  // unregistered. Requires an idle device (no submitted draw may still
  // sample the slot).
  auto UnregisterSampled(SampledHandle handle) -> bool;
  auto UnregisterSampledCube(SampledCubeHandle handle) -> bool;
  auto UnregisterSampler(SamplerHandle handle) -> bool;
  auto UnregisterStorageImage(StorageImageHandle handle) -> bool;
  auto UnregisterStorageBuffer(StorageBufferHandle handle) -> bool;

  // True while `handle` still refers to the current occupancy of its slot.
  [[nodiscard]]
  auto ValidateSampled(SampledHandle handle) const -> bool;
  [[nodiscard]]
  auto ValidateSampledCube(SampledCubeHandle handle) const -> bool;
  [[nodiscard]]
  auto ValidateSampler(SamplerHandle handle) const -> bool;
  [[nodiscard]]
  auto ValidateStorageImage(StorageImageHandle handle) const -> bool;
  [[nodiscard]]
  auto ValidateStorageBuffer(StorageBufferHandle handle) const -> bool;

 private:
  auto WriteSampled(std::uint32_t index, VkImageView view) -> bool;
  auto WriteSampledCube(std::uint32_t index, VkImageView view) -> bool;
  auto WriteSampler(std::uint32_t index, VkSampler sampler) -> bool;
  auto WriteStorageImage(std::uint32_t index, VkImageView view) -> bool;
  auto WriteStorageBuffer(std::uint32_t index, VkBuffer buffer, VkDeviceSize offset,
                          VkDeviceSize size) -> bool;

  const Device *device_ = nullptr;
  DescriptorSetLayout layout_;
  DescriptorPool pool_;
  DescriptorSet set_;

  // Slot-0 dummy resources (owned; destroyed by Shutdown()).
  Image dummy_image_;
  ImageView dummy_image_view_;
  Sampler dummy_sampler_;
  Sampler dummy_nearest_sampler_;
  Image dummy_storage_image_;
  ImageView dummy_storage_view_;
  Image dummy_cube_image_;
  ImageView dummy_cube_view_;
  Buffer dummy_storage_buffer_;

  // Per-array slot pools (free list + generations + liveness).
  SlotPool<SampledTag> sampled_;
  SlotPool<StorageImageTag> storage_images_;
  SlotPool<StorageBufferTag> storage_buffers_;
  SlotPool<SamplerTag> samplers_;
  SlotPool<SampledCubeTag> sampled_cubes_;
};

}  // namespace vkw
