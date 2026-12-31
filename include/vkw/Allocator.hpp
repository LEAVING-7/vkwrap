#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include "vkw/Commands.hpp"

#include <volk.h>

#define VMA_STATIC_VULKAN_FUNCTIONS 0
#define VMA_DYNAMIC_VULKAN_FUNCTIONS 1

#include <vk_mem_alloc.h>

namespace vkw {

class Device;

// Move-only RAII wrapper over a VMA-allocated buffer. When created with
// VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT the device address is queried
// once at creation and exposed through Address().
class Buffer final {
 public:
  Buffer() = default;
  Buffer(const Buffer &) = delete;
  auto operator=(const Buffer &) -> Buffer & = delete;

  Buffer(Buffer &&other) noexcept { *this = std::move(other); }

  auto operator=(Buffer &&other) noexcept -> Buffer & {
    if (this != &other) {
      Reset();
      allocator_ = std::exchange(other.allocator_, nullptr);
      buffer_ = std::exchange(other.buffer_, VK_NULL_HANDLE);
      allocation_ = std::exchange(other.allocation_, nullptr);
      size_ = std::exchange(other.size_, 0);
      address_ = std::exchange(other.address_, 0);
      mapped_ = std::exchange(other.mapped_, nullptr);
    }
    return *this;
  }

  ~Buffer() { Reset(); }

  void Reset() {
    if (allocator_ != nullptr) {
      vmaDestroyBuffer(allocator_, buffer_, allocation_);
    }
    allocator_ = nullptr;
    buffer_ = VK_NULL_HANDLE;
    allocation_ = nullptr;
    size_ = 0;
    address_ = 0;
    mapped_ = nullptr;
  }

  [[nodiscard]]
  auto Handle() const -> VkBuffer {
    return buffer_;
  }

  [[nodiscard]]
  explicit operator bool() const noexcept {
    return buffer_ != VK_NULL_HANDLE;
  }

  [[nodiscard]]
  auto Size() const -> VkDeviceSize {
    return size_;
  }

  [[nodiscard]]
  auto Address() const -> VkDeviceAddress {
    return address_;
  }

  [[nodiscard]]
  auto Mapped() const -> void * {
    return mapped_;
  }

  // Copies `data` into a persistently mapped allocation and flushes the written
  // range for non-coherent memory. Returns false when the buffer is not mapped
  // or the write would overflow.
  template <typename T>
  auto Write(std::span<T> data, std::size_t offset = 0) -> bool {
    static_assert(std::is_trivially_copyable_v<std::remove_cv_t<T>>,
                  "Buffer::Write requires trivially copyable elements");
    const std::size_t size = data.size_bytes();
    if (mapped_ == nullptr || static_cast<VkDeviceSize>(offset) > size_
        || static_cast<VkDeviceSize>(size) > size_ - static_cast<VkDeviceSize>(offset)) {
      return false;
    }
    if (size > 0) {
      std::memcpy(static_cast<std::uint8_t *>(mapped_) + offset, data.data(), size);
    }
    return Flush(static_cast<VkDeviceSize>(offset), static_cast<VkDeviceSize>(size));
  }

  auto Flush(VkDeviceSize offset = 0, VkDeviceSize size = VK_WHOLE_SIZE) -> bool {
    return allocator_ != nullptr
           && vmaFlushAllocation(allocator_, allocation_, offset, size) == VK_SUCCESS;
  }

  auto Invalidate(VkDeviceSize offset = 0, VkDeviceSize size = VK_WHOLE_SIZE) -> bool {
    return allocator_ != nullptr
           && vmaInvalidateAllocation(allocator_, allocation_, offset, size) == VK_SUCCESS;
  }

 private:
  friend class Allocator;

  Buffer(VmaAllocator allocator, VkBuffer buffer, VmaAllocation allocation, VkDeviceSize size,
         VkDeviceAddress address, void *mapped) noexcept
      : allocator_(allocator),
        buffer_(buffer),
        allocation_(allocation),
        size_(size),
        address_(address),
        mapped_(mapped) {}

  VmaAllocator allocator_ = nullptr;
  VkBuffer buffer_ = VK_NULL_HANDLE;
  VmaAllocation allocation_ = nullptr;
  VkDeviceSize size_ = 0;
  VkDeviceAddress address_ = 0;
  void *mapped_ = nullptr;
};

// Move-only RAII wrapper over a VMA-allocated image.
class Image final {
 public:
  Image() = default;
  Image(const Image &) = delete;
  auto operator=(const Image &) -> Image & = delete;

  Image(Image &&other) noexcept { *this = std::move(other); }

  auto operator=(Image &&other) noexcept -> Image & {
    if (this != &other) {
      Reset();
      allocator_ = std::exchange(other.allocator_, nullptr);
      image_ = std::exchange(other.image_, VK_NULL_HANDLE);
      allocation_ = std::exchange(other.allocation_, nullptr);
      format_ = std::exchange(other.format_, VK_FORMAT_UNDEFINED);
      extent_ = std::exchange(other.extent_, VkExtent3D{});
      image_type_ = std::exchange(other.image_type_, VK_IMAGE_TYPE_2D);
      tiling_ = std::exchange(other.tiling_, VK_IMAGE_TILING_OPTIMAL);
      samples_ = std::exchange(other.samples_, VK_SAMPLE_COUNT_1_BIT);
      mip_levels_ = std::exchange(other.mip_levels_, 0);
      array_layers_ = std::exchange(other.array_layers_, 0);
      usage_ = std::exchange(other.usage_, 0);
    }
    return *this;
  }

  ~Image() { Reset(); }

  void Reset() {
    if (allocator_ != nullptr) {
      vmaDestroyImage(allocator_, image_, allocation_);
    }
    allocator_ = nullptr;
    image_ = VK_NULL_HANDLE;
    allocation_ = nullptr;
    format_ = VK_FORMAT_UNDEFINED;
    extent_ = {};
    image_type_ = VK_IMAGE_TYPE_2D;
    tiling_ = VK_IMAGE_TILING_OPTIMAL;
    samples_ = VK_SAMPLE_COUNT_1_BIT;
    mip_levels_ = 0;
    array_layers_ = 0;
    usage_ = 0;
  }

  [[nodiscard]]
  auto Handle() const -> VkImage {
    return image_;
  }

  [[nodiscard]]
  explicit operator bool() const noexcept {
    return image_ != VK_NULL_HANDLE;
  }

  [[nodiscard]]
  auto Format() const -> VkFormat {
    return format_;
  }

  [[nodiscard]]
  auto Extent() const -> VkExtent3D {
    return extent_;
  }

  [[nodiscard]]
  auto ImageType() const -> VkImageType {
    return image_type_;
  }

  [[nodiscard]]
  auto Tiling() const -> VkImageTiling {
    return tiling_;
  }

  [[nodiscard]]
  auto Samples() const -> VkSampleCountFlagBits {
    return samples_;
  }

  [[nodiscard]]
  auto MipLevels() const -> std::uint32_t {
    return mip_levels_;
  }

  [[nodiscard]]
  auto ArrayLayers() const -> std::uint32_t {
    return array_layers_;
  }

  // Effective usage flags the image was created with. May include
  // VK_IMAGE_USAGE_HOST_TRANSFER_BIT added automatically by CreateImage() when
  // host image copy is supported and eligible.
  [[nodiscard]]
  auto Usage() const -> VkImageUsageFlags {
    return usage_;
  }

 private:
  friend class Allocator;

  Image(VmaAllocator allocator, VkImage image, VmaAllocation allocation, VkFormat format,
        VkExtent3D extent, VkImageType image_type, VkImageTiling tiling,
        VkSampleCountFlagBits samples, std::uint32_t mip_levels, std::uint32_t array_layers,
        VkImageUsageFlags usage) noexcept
      : allocator_(allocator),
        image_(image),
        allocation_(allocation),
        format_(format),
        extent_(extent),
        image_type_(image_type),
        tiling_(tiling),
        samples_(samples),
        mip_levels_(mip_levels),
        array_layers_(array_layers),
        usage_(usage) {}

  VmaAllocator allocator_ = nullptr;
  VkImage image_ = VK_NULL_HANDLE;
  VmaAllocation allocation_ = nullptr;
  VkFormat format_ = VK_FORMAT_UNDEFINED;
  VkExtent3D extent_{};
  VkImageType image_type_ = VK_IMAGE_TYPE_2D;
  VkImageTiling tiling_ = VK_IMAGE_TILING_OPTIMAL;
  VkSampleCountFlagBits samples_ = VK_SAMPLE_COUNT_1_BIT;
  std::uint32_t mip_levels_ = 0;
  std::uint32_t array_layers_ = 0;
  VkImageUsageFlags usage_ = 0;
};

// Move-only RAII wrapper over a VkImageView.
class ImageView final {
 public:
  ImageView() = default;
  ImageView(const ImageView &) = delete;
  auto operator=(const ImageView &) -> ImageView & = delete;

  ImageView(ImageView &&other) noexcept { *this = std::move(other); }

  auto operator=(ImageView &&other) noexcept -> ImageView & {
    if (this != &other) {
      Reset();
      dev_ = std::exchange(other.dev_, nullptr);
      view_ = std::exchange(other.view_, VK_NULL_HANDLE);
    }
    return *this;
  }

  ~ImageView() { Reset(); }

  void Reset() {
    if (dev_ != nullptr && view_ != VK_NULL_HANDLE) {
      dev_->DevTable().vkDestroyImageView(dev_->Handle(), view_, nullptr);
    }
    dev_ = nullptr;
    view_ = VK_NULL_HANDLE;
  }

  [[nodiscard]]
  auto Handle() const -> VkImageView {
    return view_;
  }

  [[nodiscard]]
  explicit operator bool() const noexcept {
    return view_ != VK_NULL_HANDLE;
  }

 private:
  friend class Allocator;

  ImageView(const Device &dev, VkImageView view) noexcept : dev_(&dev), view_(view) {}

  const Device *dev_ = nullptr;
  VkImageView view_ = VK_NULL_HANDLE;
};

// Move-only RAII wrapper over a VkBufferView.
class BufferView final {
 public:
  BufferView() = default;
  BufferView(const BufferView &) = delete;
  auto operator=(const BufferView &) -> BufferView & = delete;

  BufferView(BufferView &&other) noexcept { *this = std::move(other); }

  auto operator=(BufferView &&other) noexcept -> BufferView & {
    if (this != &other) {
      Reset();
      dev_ = std::exchange(other.dev_, nullptr);
      view_ = std::exchange(other.view_, VK_NULL_HANDLE);
    }
    return *this;
  }

  ~BufferView() { Reset(); }

  void Reset() {
    if (dev_ != nullptr && view_ != VK_NULL_HANDLE) {
      dev_->DevTable().vkDestroyBufferView(dev_->Handle(), view_, nullptr);
    }
    dev_ = nullptr;
    view_ = VK_NULL_HANDLE;
  }

  [[nodiscard]]
  auto Handle() const -> VkBufferView {
    return view_;
  }

  [[nodiscard]]
  explicit operator bool() const noexcept {
    return view_ != VK_NULL_HANDLE;
  }

 private:
  friend class Allocator;

  BufferView(const Device &dev, VkBufferView view) noexcept : dev_(&dev), view_(view) {}

  const Device *dev_ = nullptr;
  VkBufferView view_ = VK_NULL_HANDLE;
};

// Move-only RAII wrapper over a VMA memory allocation used as a heap for
// aliased resources. Images/buffers bound to the block with
// Allocator::CreateImageOnMemory / CreateBufferOnMemory must be destroyed
// before the block.
class MemoryBlock final {
 public:
  MemoryBlock() = default;
  MemoryBlock(const MemoryBlock &) = delete;
  auto operator=(const MemoryBlock &) -> MemoryBlock & = delete;

  MemoryBlock(MemoryBlock &&other) noexcept { *this = std::move(other); }

  auto operator=(MemoryBlock &&other) noexcept -> MemoryBlock & {
    if (this != &other) {
      Reset();
      allocator_ = std::exchange(other.allocator_, nullptr);
      allocation_ = std::exchange(other.allocation_, nullptr);
      size_ = std::exchange(other.size_, 0);
    }
    return *this;
  }

  ~MemoryBlock() { Reset(); }

  void Reset() {
    if (allocator_ != nullptr && allocation_ != nullptr) {
      vmaFreeMemory(allocator_, allocation_);
    }
    allocator_ = nullptr;
    allocation_ = nullptr;
    size_ = 0;
  }

  [[nodiscard]]
  auto Size() const -> VkDeviceSize {
    return size_;
  }

  [[nodiscard]]
  explicit operator bool() const noexcept {
    return allocation_ != nullptr;
  }

 private:
  friend class Allocator;

  MemoryBlock(VmaAllocator allocator, VmaAllocation allocation, VkDeviceSize size) noexcept
      : allocator_(allocator), allocation_(allocation), size_(size) {}

  VmaAllocator allocator_ = nullptr;
  VmaAllocation allocation_ = nullptr;
  VkDeviceSize size_ = 0;
};

// Move-only RAII wrapper over a VkSampler.
class Sampler final {
 public:
  Sampler() = default;
  Sampler(const Sampler &) = delete;
  auto operator=(const Sampler &) -> Sampler & = delete;

  Sampler(Sampler &&other) noexcept { *this = std::move(other); }

  auto operator=(Sampler &&other) noexcept -> Sampler & {
    if (this != &other) {
      Reset();
      dev_ = std::exchange(other.dev_, nullptr);
      sampler_ = std::exchange(other.sampler_, VK_NULL_HANDLE);
    }
    return *this;
  }

  ~Sampler() { Reset(); }

  void Reset() {
    if (dev_ != nullptr && sampler_ != VK_NULL_HANDLE) {
      dev_->DevTable().vkDestroySampler(dev_->Handle(), sampler_, nullptr);
    }
    dev_ = nullptr;
    sampler_ = VK_NULL_HANDLE;
  }

  [[nodiscard]]
  auto Handle() const -> VkSampler {
    return sampler_;
  }

  [[nodiscard]]
  explicit operator bool() const noexcept {
    return sampler_ != VK_NULL_HANDLE;
  }

 private:
  friend class Allocator;

  Sampler(const Device &dev, VkSampler sampler) noexcept : dev_(&dev), sampler_(sampler) {}

  const Device *dev_ = nullptr;
  VkSampler sampler_ = VK_NULL_HANDLE;
};

struct BufferDesc {
  VkDeviceSize size = 0;
  // 64-bit usage flags carried through VkBufferUsageFlags2CreateInfo
  // (maintenance5): every usage bit, including extension bits, is expressible.
  VkBufferUsageFlags2 usage = 0;
  VmaMemoryUsage memory_usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
  VmaAllocationCreateFlags flags = 0;
  VkDeviceSize alignment = 0;
  // Sharing across queue families. For VK_SHARING_MODE_CONCURRENT,
  // `queue_families` lists every family index that accesses the buffer.
  VkSharingMode sharing_mode = VK_SHARING_MODE_EXCLUSIVE;
  std::span<const std::uint32_t> queue_families;
};

// Host-visible persistently mapped buffer description for staging and uniform
// data (sequential host writes).
inline auto HostBufferDesc(VkDeviceSize size, VkBufferUsageFlags2 usage) -> BufferDesc {
  return BufferDesc{
      .size = size,
      .usage = usage,
      .memory_usage = VMA_MEMORY_USAGE_CPU_ONLY,
      .flags =
          VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
  };
}

// Convenience constructors for common single-layer 2D images and views.
// The returned descriptions can be passed directly to Allocator::CreateImage /
// CreateImageView: optimal tiling, one array layer, explicit initial layout.
inline auto MakeImageCreateInfo2D(VkFormat format, VkExtent2D extent, VkImageUsageFlags usage,
                                  std::uint32_t mip_levels = 1,
                                  VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT,
                                  VkImageLayout initial_layout = VK_IMAGE_LAYOUT_UNDEFINED)
    -> VkImageCreateInfo {
  return VkImageCreateInfo{
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = format,
      .extent = {.width = extent.width, .height = extent.height, .depth = 1},
      .mipLevels = mip_levels,
      .arrayLayers = 1,
      .samples = samples,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = usage,
      .initialLayout = initial_layout,
  };
}

inline auto MakeImageViewCreateInfo2D(VkImage image, VkFormat format, VkImageAspectFlags aspect,
                                      std::uint32_t mip_levels = 1,
                                      std::uint32_t base_mip_level = 0) -> VkImageViewCreateInfo {
  return VkImageViewCreateInfo{
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = image,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = format,
      .subresourceRange =
          {
              .aspectMask = aspect,
              .baseMipLevel = base_mip_level,
              .levelCount = mip_levels,
              .baseArrayLayer = 0,
              .layerCount = 1,
          },
  };
}

// Owns the VmaAllocator created against the Device and provides the
// resource factories so Buffer/Image/ImageView/Sampler never need to know how
// they were created.
class Allocator final {
 public:
  Allocator() = default;
  Allocator(const Allocator &) = delete;
  auto operator=(const Allocator &) -> Allocator & = delete;
  ~Allocator();

  auto Init(const ::vkw::Device &dev) -> VkResult;
  void Shutdown();

  auto CreateBuffer(const BufferDesc &desc) -> Buffer;
  auto CreateImage(const VkImageCreateInfo &info) -> Image;
  auto CreateImageView(const VkImageViewCreateInfo &info) -> ImageView;
  auto CreateBufferView(const VkBufferViewCreateInfo &info) -> BufferView;
  auto CreateSampler(const VkSamplerCreateInfo &info) -> Sampler;

  // Memory aliasing helpers. Query*MemoryRequirements use maintenance4
  // (vkGetDevice*MemoryRequirements) without creating a resource.
  // AllocateMemoryBlock reserves a VMA allocation usable as an aliasing heap;
  // CreateImageOnMemory / CreateBufferOnMemory create a resource and bind it
  // at `offset` inside `block` (the wrapper does NOT own the allocation, so it
  // must be destroyed before the block).
  auto QueryImageMemoryRequirements(const VkImageCreateInfo &info) -> VkMemoryRequirements;
  auto QueryBufferMemoryRequirements(const BufferDesc &desc) -> VkMemoryRequirements;
  auto AllocateMemoryBlock(const VkMemoryRequirements &requirements) -> MemoryBlock;
  auto CreateImageOnMemory(MemoryBlock &block, VkDeviceSize offset, const VkImageCreateInfo &info)
      -> Image;
  auto CreateBufferOnMemory(MemoryBlock &block, VkDeviceSize offset, const BufferDesc &desc)
      -> Buffer;

  [[nodiscard]]
  auto Raw() const -> VmaAllocator {
    return allocator_;
  }

  [[nodiscard]]
  explicit operator bool() const noexcept {
    return allocator_ != nullptr;
  }

  [[nodiscard]]
  auto Device() const -> VkDevice {
    return dev_ != nullptr ? dev_->Handle() : VK_NULL_HANDLE;
  }

  // True when VK_EXT_host_image_copy (core Vulkan 1.4 feature `hostImageCopy`)
  // is enabled for this allocator's device.
  [[nodiscard]]
  auto HostImageCopyEnabled() const -> bool {
    return host_image_copy_;
  }

  // True when `layout` is a valid destination layout for vkCopyMemoryToImage.
  [[nodiscard]]
  auto SupportsHostImageCopyLayout(VkImageLayout layout) const -> bool;

  // True when `image` can be uploaded directly through the host image copy
  // path into `final_layout` (hostTransfer usage bit, supported layout and
  // available device command pointers).
  [[nodiscard]]
  auto CanUploadHostCopy(const Image &image,
                         VkImageLayout final_layout = VK_IMAGE_LAYOUT_GENERAL) const -> bool;

 private:
  auto ShouldEnableHostImageCopy(const VkImageCreateInfo &info) const -> bool;

  VmaAllocator allocator_ = nullptr;
  const ::vkw::Device *dev_ = nullptr;
  VkPhysicalDeviceMemoryProperties memory_properties_{};
  std::vector<VkImageLayout> host_copy_dst_layouts_;
  bool host_image_copy_ = false;
  bool host_copy_identical_memory_types_ = false;
};

// Uploads tightly packed texel data into mip 0 of a freshly created 2D color
// image directly from host memory via vkTransitionImageLayout +
// vkCopyMemoryToImage, without a staging buffer or queue submit. Unlike
// UploadImageData this path is NOT synchronized with the GPU: only use it
// for the first upload of a fresh image that is not in use by the GPU.
// Requires host image copy support for the device/format/layout and
// VK_IMAGE_USAGE_HOST_TRANSFER_BIT (CreateImage adds that usage automatically
// when eligible; the Image overload checks it). Returns
// VK_ERROR_FEATURE_NOT_PRESENT when host copy is unavailable for this
// image/layout; there is no staging fallback.
auto UploadImageDataHostCopy(const Device &dev, Allocator &allocator, const Image &image,
                             VkExtent2D extent, std::span<const std::byte> data,
                             VkImageLayout final_layout = VK_IMAGE_LAYOUT_GENERAL) -> VkResult;
auto UploadImageDataHostCopy(const Device &dev, Allocator &allocator, VkImage image,
                             VkExtent2D extent, std::span<const std::byte> data,
                             VkImageLayout final_layout = VK_IMAGE_LAYOUT_GENERAL) -> VkResult;

// Batches staging uploads into a single submission. Upload calls only record
// copy commands into the pending batch (staging buffers are retained by the
// Uploader); Flush() submits the batch once and signals the Uploader's own
// timeline semaphore, returning the signalled value. The uploaded data is
// ready for use after Wait(value). One command pool and timeline semaphore
// are created in Init() and reused across batches, instead of a fresh
// pool/fence and a blocking wait per upload. Each batch gets its own command
// buffer from the pool, freed once its value is waited on. All queued
// resource uploads go through Uploader; Allocator itself owns no command
// pool and performs no immediate submits.
//
// The queue is supplied by the caller in Init() and is never selected
// internally; `dev` must be the device the queue and the Allocator uploads
// belong to. Staging buffers for a batch stay alive until that batch's value
// has been waited on (or Shutdown()), so flush large loads in several batches
// rather than recording everything into one batch.
class Uploader final {
 public:
  Uploader() = default;
  Uploader(const Uploader &) = delete;
  auto operator=(const Uploader &) -> Uploader & = delete;
  ~Uploader();

  auto Init(const ::vkw::Device &dev, const QueueInfo &queue) -> VkResult;
  void Shutdown();

  // Records a staging-buffer copy. Returns an empty Buffer only when a buffer
  // allocation fails; the copy itself is submitted by Flush().
  auto UploadBuffer(Allocator &allocator, VkBufferUsageFlags2 usage,
                    std::span<const std::byte> data) -> Buffer;

  // Records a fresh-image staging upload into the pending batch: UNDEFINED
  // -> TRANSFER_DST_OPTIMAL, vkCmdCopyBufferToImage, -> final_layout. The
  // image must still be in VK_IMAGE_LAYOUT_UNDEFINED with TRANSFER_DST
  // usage.
  auto UploadImageData(Allocator &allocator, const Image &image, VkExtent2D extent,
                       std::span<const std::byte> data,
                       VkImageLayout final_layout = VK_IMAGE_LAYOUT_GENERAL) -> VkResult;

  // Records arbitrary commands into the pending batch (allocating and
  // beginning its command buffer on first use), e.g. GenerateMipmaps or a
  // readback copy that must be ordered after the uploads in the same batch.
  template <typename F>
  auto Record(F &&record) -> VkResult {
    if (const VkResult result = BeginRecording(); result != VK_SUCCESS) {
      return result;
    }
    record(cmd_);
    return VK_SUCCESS;
  }

  // Submits the pending batch (if any) and sets `timeline_value` to the signalled
  // timeline value (the last submitted value when the batch is empty).
  auto Flush(std::uint64_t &timeline_value) -> VkResult;

  // Waits until the timeline reaches `value` and releases the staging buffers
  // of all batches up to it. `value` must not exceed the last flushed value.
  auto Wait(std::uint64_t value) -> VkResult;

  // Current uploader timeline counter value (0 when uninitialized/unavailable).
  [[nodiscard]]
  auto CompletedValue() const -> std::uint64_t;

  [[nodiscard]]
  auto Timeline() const -> VkSemaphore {
    return timeline_;
  }

  [[nodiscard]]
  explicit operator bool() const noexcept {
    return timeline_ != VK_NULL_HANDLE;
  }

 private:
  struct PendingBatch {
    std::uint64_t value = 0;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    std::vector<Buffer> staging_buffers;
  };

  auto BeginRecording() -> VkResult;

  const Device *dev_ = nullptr;
  QueueInfo queue_{};
  CommandPool pool_;
  VkCommandBuffer cmd_ = VK_NULL_HANDLE;
  VkSemaphore timeline_ = VK_NULL_HANDLE;
  std::uint64_t next_value_ = 1;
  std::uint64_t last_value_ = 0;
  bool recording_ = false;
  PendingBatch current_;
  std::vector<PendingBatch> pending_;
};

// Full mip chain level count: floor(log2(max(width, height, depth))) + 1.
[[nodiscard]]
auto MipLevelCount(std::uint32_t width, std::uint32_t height, std::uint32_t depth = 1)
    -> std::uint32_t;

// Records mip generation (blitting each level from the previous one) into
// the Uploader's pending batch; the work is submitted by Flush() and ready
// after Wait(). The image must be single-sampled and created with
// VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT.
// `initial_layout` is the current layout of mip 0; remaining mip levels are
// treated as UNDEFINED. On completion all levels are left in `final_layout`.
// For VK_FILTER_LINEAR the format must support linear filtering; unsupported
// formats return VK_ERROR_FORMAT_NOT_SUPPORTED. Single-level images only
// record the layout transition (if any).
auto GenerateMipmaps(const Device &dev, Uploader &uploader, const Image &image,
                     VkImageLayout initial_layout = VK_IMAGE_LAYOUT_GENERAL,
                     VkImageLayout final_layout = VK_IMAGE_LAYOUT_GENERAL,
                     VkFilter filter = VK_FILTER_LINEAR) -> VkResult;

}  // namespace vkw
