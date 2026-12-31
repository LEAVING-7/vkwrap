#include "common/Scene.hpp"

#define CGLTF_IMPLEMENTATION
#define STB_IMAGE_IMPLEMENTATION
#include <array>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>

#include "vkw/Common.hpp"
#include "vkw/DebugUtils.hpp"

#include <cgltf.h>
#include <stb_image.h>

#include <glm/gtc/type_ptr.hpp>

namespace vkw::example {

namespace {

// The glTF loader runs before any Vulkan instance/device exists, so it logs
// through C stdio instead of the framework's context-bound diagnostics.
template <typename... Args>
void ReportSceneError(std::format_string<Args...> fmt, Args &&...args) {
  const auto message = std::format(fmt, std::forward<Args>(args)...);
  std::fprintf(stderr, "%s\n", message.c_str());
}

template <typename... Args>
void ReportSceneWarning(std::format_string<Args...> fmt, Args &&...args) {
  const auto message = std::format(fmt, std::forward<Args>(args)...);
  std::fprintf(stderr, "%s\n", message.c_str());
}

struct CgltfDeleter {
  void operator()(cgltf_data *data) const {
    if (data != nullptr) {
      cgltf_free(data);
    }
  }
};

auto IsNearestFilter(cgltf_filter_type filter) -> bool {
  switch (filter) {
    case cgltf_filter_type_nearest:
    case cgltf_filter_type_nearest_mipmap_nearest:
    case cgltf_filter_type_nearest_mipmap_linear:
      return true;
    default:
      return false;
  }
}

auto ToVkFilter(cgltf_filter_type filter, VkFilter fallback) -> VkFilter {
  if (filter == cgltf_filter_type_undefined) {
    return fallback;
  }
  return IsNearestFilter(filter) ? VK_FILTER_NEAREST : VK_FILTER_LINEAR;
}

auto ToVkAddressMode(cgltf_wrap_mode mode) -> VkSamplerAddressMode {
  switch (mode) {
    case cgltf_wrap_mode_clamp_to_edge:
      return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    case cgltf_wrap_mode_mirrored_repeat:
      return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
    case cgltf_wrap_mode_repeat:
    default:
      return VK_SAMPLER_ADDRESS_MODE_REPEAT;
  }
}

auto ReadAccessorFloats(const cgltf_accessor *accessor, std::size_t components,
                        std::vector<float> &out) -> bool {
  if (accessor == nullptr) {
    return false;
  }
  const std::size_t count = static_cast<std::size_t>(accessor->count) * components;
  out.resize(count);
  return cgltf_accessor_unpack_floats(accessor, out.data(), count) == count;
}

auto DecodeImage(const cgltf_options &options, const std::filesystem::path &base_dir,
                 const cgltf_image &image, SceneTexture &out) -> bool {
  if (image.buffer_view == nullptr && image.uri == nullptr) {
    ReportSceneError("Scene: image '{}' has neither uri nor bufferView",
                     image.name != nullptr ? image.name : "<unnamed>");
    return false;
  }

  int width = 0;
  int height = 0;
  int channels = 0;
  stbi_uc *pixels = nullptr;
  if (image.buffer_view != nullptr) {
    const auto *bytes = static_cast<const stbi_uc *>(cgltf_buffer_view_data(image.buffer_view));
    if (bytes == nullptr) {
      ReportSceneError("Scene: image '{}' buffer view has no data",
                       image.name != nullptr ? image.name : "<unnamed>");
      return false;
    }
    pixels = stbi_load_from_memory(bytes, static_cast<int>(image.buffer_view->size), &width,
                                   &height, &channels, 4);
  } else if (std::strncmp(image.uri, "data:", 5) == 0) {
    const char *comma = std::strchr(image.uri, ',');
    if (comma == nullptr) {
      ReportSceneError("Scene: malformed data URI in image '{}'",
                       image.name != nullptr ? image.name : "<unnamed>");
      return false;
    }
    const char *payload = comma + 1;
    const std::size_t payload_size = std::strlen(payload);
    const std::size_t decoded_capacity = (payload_size / 4) * 3 + 3;
    void *decoded = nullptr;
    if (cgltf_load_buffer_base64(&options, decoded_capacity, payload, &decoded)
        != cgltf_result_success) {
      ReportSceneError("Scene: failed to decode base64 image '{}'",
                       image.name != nullptr ? image.name : "<unnamed>");
      return false;
    }
    pixels =
        stbi_load_from_memory(static_cast<const stbi_uc *>(decoded),
                              static_cast<int>(decoded_capacity), &width, &height, &channels, 4);
    std::free(decoded);
  } else {
    std::string uri(image.uri);
    cgltf_decode_uri(uri.data());
    const auto image_path = base_dir / std::filesystem::path(uri);
    const auto image_path_string = image_path.string();
    pixels = stbi_load(image_path_string.c_str(), &width, &height, &channels, 4);
  }

  if (pixels == nullptr) {
    ReportSceneError("Scene: failed to decode image '{}': {}",
                     image.name != nullptr ? image.name : "<unnamed>",
                     stbi_failure_reason() != nullptr ? stbi_failure_reason() : "unknown error");
    return false;
  }

  out.width = static_cast<std::uint32_t>(width);
  out.height = static_cast<std::uint32_t>(height);
  const std::size_t byte_count =
      static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 4U;
  out.rgba8.resize(byte_count);
  std::memcpy(out.rgba8.data(), pixels, byte_count);
  stbi_image_free(pixels);
  return true;
}

auto CopyTextureSampler(const cgltf_texture &texture, SceneTexture &out) -> void {
  if (texture.sampler == nullptr) {
    return;
  }
  out.mag_filter = ToVkFilter(texture.sampler->mag_filter, VK_FILTER_LINEAR);
  out.min_filter = ToVkFilter(texture.sampler->min_filter, VK_FILTER_LINEAR);
  out.address_u = ToVkAddressMode(texture.sampler->wrap_s);
  out.address_v = ToVkAddressMode(texture.sampler->wrap_t);
}

auto FloatToHalfBits(float value) -> std::uint16_t {
  const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
  const std::uint32_t sign = (bits >> 16) & 0x8000U;
  const std::uint32_t exponent = (bits >> 23) & 0xFFU;
  const std::uint32_t mantissa = bits & 0x7FFFFFU;
  if (exponent == 0xFFU) {
    return static_cast<std::uint16_t>(sign | 0x7C00U | (mantissa != 0 ? 0x0200U : 0U));
  }
  const std::int32_t half_exponent = static_cast<std::int32_t>(exponent) - 127 + 15;
  if (half_exponent >= 31) {
    // Finite overflow (e.g. an HDR sun texel above the half-float maximum):
    // clamp to the largest finite half instead of producing Inf, which would
    // poison every mip level built from it.
    return static_cast<std::uint16_t>(sign | 0x7BFFU);
  }
  if (half_exponent <= 0) {
    if (half_exponent < -10) {
      return static_cast<std::uint16_t>(sign);
    }
    const std::uint32_t with_implicit = mantissa | 0x800000U;
    const std::uint32_t shift = static_cast<std::uint32_t>(14 - half_exponent);
    std::uint32_t half = with_implicit >> shift;
    const std::uint32_t remainder = with_implicit & ((1U << shift) - 1U);
    const std::uint32_t halfway = 1U << (shift - 1U);
    if (remainder > halfway || (remainder == halfway && (half & 1U) != 0U)) {
      ++half;
    }
    return static_cast<std::uint16_t>(sign | half);
  }
  std::uint32_t half = sign | (static_cast<std::uint32_t>(half_exponent) << 10) | (mantissa >> 13);
  const std::uint32_t remainder = mantissa & 0x1FFFU;
  if (remainder > 0x1000U || (remainder == 0x1000U && (half & 1U) != 0U)) {
    ++half;
  }
  return static_cast<std::uint16_t>(half);
}

}  // namespace

auto SceneBounds::Radius() const -> float { return 0.5F * glm::length(Extent()); }

void Scene::Clear() {
  vertices_.clear();
  indices_.clear();
  primitives_.clear();
  instances_.clear();
  materials_.clear();
  textures_.clear();
  bounds_ = {};
  camera_ = {};
  environment_width_ = 0;
  environment_height_ = 0;
  environment_intensity_ = 1.0F;
  environment_rgba_.clear();
}

auto Scene::Load(const std::filesystem::path &path) -> bool {
  Clear();
  if (path.empty()) {
    ReportSceneError("Scene: empty model path");
    return false;
  }

  const auto path_string = path.string();
  const cgltf_options options{};
  cgltf_data *raw_data = nullptr;
  const cgltf_result parse_result = cgltf_parse_file(&options, path_string.c_str(), &raw_data);
  if (parse_result != cgltf_result_success) {
    ReportSceneError("Scene: failed to parse '{}' (cgltf error {})", path_string,
                     static_cast<int>(parse_result));
    return false;
  }
  const std::unique_ptr<cgltf_data, CgltfDeleter> data(raw_data);

  if (const cgltf_result buffer_result =
          cgltf_load_buffers(&options, data.get(), path_string.c_str());
      buffer_result != cgltf_result_success) {
    ReportSceneError("Scene: failed to load buffers for '{}' (cgltf error {})", path_string,
                     static_cast<int>(buffer_result));
    return false;
  }

  const auto fail = [this]() -> bool {
    Clear();
    return false;
  };

  const auto base_dir = path.parent_path();

  // Textures (decoded to RGBA8 through stb_image). glTF texture indices map to
  // compact Scene texture indices; failed/skipped textures map to -1.
  std::vector<std::int32_t> texture_map(static_cast<std::size_t>(data->textures_count), -1);
  for (cgltf_size i = 0; i < data->textures_count; ++i) {
    const cgltf_texture &gltf_texture = data->textures[i];
    if (gltf_texture.image == nullptr) {
      continue;
    }
    SceneTexture texture;
    if (!DecodeImage(options, base_dir, *gltf_texture.image, texture)) {
      return fail();
    }
    CopyTextureSampler(gltf_texture, texture);
    texture_map[static_cast<std::size_t>(i)] = static_cast<std::int32_t>(textures_.size());
    textures_.push_back(std::move(texture));
  }

  const auto map_texture = [&](const cgltf_texture_view &view) -> std::int32_t {
    if (view.texture == nullptr) {
      return -1;
    }
    const cgltf_size index = cgltf_texture_index(data.get(), view.texture);
    if (index >= texture_map.size()) {
      return -1;
    }
    return texture_map[static_cast<std::size_t>(index)];
  };

  // Materials.
  materials_.reserve(static_cast<std::size_t>(data->materials_count));
  for (cgltf_size i = 0; i < data->materials_count; ++i) {
    const cgltf_material &source = data->materials[i];
    SceneMaterial material;
    material.name = source.name != nullptr ? source.name : "";
    const cgltf_pbr_metallic_roughness &pbr = source.pbr_metallic_roughness;
    material.base_color = glm::vec4(pbr.base_color_factor[0], pbr.base_color_factor[1],
                                    pbr.base_color_factor[2], pbr.base_color_factor[3]);
    material.metallic = pbr.metallic_factor;
    material.roughness = pbr.roughness_factor;
    material.base_color_texture = map_texture(pbr.base_color_texture);
    material.metallic_roughness_texture = map_texture(pbr.metallic_roughness_texture);
    material.double_sided = source.double_sided != 0;
    material.emissive =
        glm::vec3(source.emissive_factor[0], source.emissive_factor[1], source.emissive_factor[2]);
    switch (source.alpha_mode) {
      case cgltf_alpha_mode_mask:
        material.alpha_mode = SceneAlphaMode::Mask;
        break;
      case cgltf_alpha_mode_blend:
        material.alpha_mode = SceneAlphaMode::Blend;
        break;
      case cgltf_alpha_mode_opaque:
      default:
        material.alpha_mode = SceneAlphaMode::Opaque;
        break;
    }
    if (source.has_clearcoat) {
      material.clearcoat = source.clearcoat.clearcoat_factor;
      material.clearcoat_roughness = source.clearcoat.clearcoat_roughness_factor;
    }
    if (source.has_transmission) {
      material.transmission = source.transmission.transmission_factor;
    }
    if (source.has_ior) {
      material.ior = source.ior.ior;
    }
    if (source.has_specular) {
      material.specular = source.specular.specular_factor;
    }
    if (material.base_color_texture >= 0) {
      textures_[static_cast<std::size_t>(material.base_color_texture)].srgb = true;
    }
    materials_.push_back(std::move(material));
  }

  std::int32_t default_material = -1;
  const auto default_material_index = [&]() -> std::uint32_t {
    if (default_material < 0) {
      default_material = static_cast<std::int32_t>(materials_.size());
      SceneMaterial material;
      material.name = "default";
      materials_.push_back(std::move(material));
    }
    return static_cast<std::uint32_t>(default_material);
  };

  bool has_bounds = false;
  const auto expand_bounds = [&](const glm::vec3 &point, const glm::mat4 &m) {
    const auto transformed = glm::vec3(m * glm::vec4(point, 1.0F));
    if (!has_bounds) {
      bounds_.min = transformed;
      bounds_.max = transformed;
      has_bounds = true;
      return;
    }
    bounds_.min = glm::min(bounds_.min, transformed);
    bounds_.max = glm::max(bounds_.max, transformed);
  };

  const auto append_mesh = [&](const cgltf_node &node, const cgltf_mesh &mesh) {
    glm::mat4 world{1.0F};
    cgltf_node_transform_world(&node, glm::value_ptr(world));
    const std::uint32_t first_primitive = static_cast<std::uint32_t>(primitives_.size());

    for (cgltf_size primitive_index = 0; primitive_index < mesh.primitives_count;
         ++primitive_index) {
      const cgltf_primitive &primitive = mesh.primitives[primitive_index];
      if (primitive.type != cgltf_primitive_type_triangles) {
        ReportSceneWarning("Scene: skipping non-triangle primitive in mesh '{}'",
                           mesh.name != nullptr ? mesh.name : "<unnamed>");
        continue;
      }
      const cgltf_accessor *position_accessor =
          cgltf_find_accessor(&primitive, cgltf_attribute_type_position, 0);
      if (position_accessor == nullptr || position_accessor->count == 0) {
        ReportSceneWarning("Scene: skipping primitive without positions in mesh '{}'",
                           mesh.name != nullptr ? mesh.name : "<unnamed>");
        continue;
      }

      std::vector<float> positions;
      if (!ReadAccessorFloats(position_accessor, 3, positions)) {
        ReportSceneWarning("Scene: failed to read positions in mesh '{}'",
                           mesh.name != nullptr ? mesh.name : "<unnamed>");
        continue;
      }
      const std::size_t vertex_count = static_cast<std::size_t>(position_accessor->count);

      std::vector<float> normals;
      const cgltf_accessor *normal_accessor =
          cgltf_find_accessor(&primitive, cgltf_attribute_type_normal, 0);
      const bool has_normals = normal_accessor != nullptr
                               && normal_accessor->count == position_accessor->count
                               && ReadAccessorFloats(normal_accessor, 3, normals);

      std::vector<float> uvs;
      const cgltf_accessor *uv_accessor =
          cgltf_find_accessor(&primitive, cgltf_attribute_type_texcoord, 0);
      const bool has_uvs = uv_accessor != nullptr && uv_accessor->count == position_accessor->count
                           && ReadAccessorFloats(uv_accessor, 2, uvs);

      std::vector<std::uint32_t> indices;
      if (primitive.indices != nullptr) {
        indices.resize(static_cast<std::size_t>(primitive.indices->count));
        const cgltf_size unpacked =
            cgltf_accessor_unpack_indices(primitive.indices, indices.data(), sizeof(std::uint32_t),
                                          static_cast<cgltf_size>(indices.size()));
        if (unpacked != indices.size()) {
          ReportSceneWarning("Scene: failed to read indices in mesh '{}'",
                             mesh.name != nullptr ? mesh.name : "<unnamed>");
          continue;
        }
      } else {
        indices.resize(vertex_count);
        for (std::size_t i = 0; i < vertex_count; ++i) {
          indices[i] = static_cast<std::uint32_t>(i);
        }
      }
      if (indices.empty() || indices.size() % 3 != 0) {
        ReportSceneWarning("Scene: skipping malformed triangle primitive in mesh '{}'",
                           mesh.name != nullptr ? mesh.name : "<unnamed>");
        continue;
      }

      const auto base_vertex = static_cast<std::uint32_t>(vertices_.size());
      vertices_.resize(vertices_.size() + vertex_count);
      for (std::size_t v = 0; v < vertex_count; ++v) {
        SceneVertex &vertex = vertices_[base_vertex + v];
        vertex.position =
            glm::vec3(positions[v * 3 + 0], positions[v * 3 + 1], positions[v * 3 + 2]);
        if (has_normals) {
          vertex.normal = glm::vec3(normals[v * 3 + 0], normals[v * 3 + 1], normals[v * 3 + 2]);
        } else {
          vertex.normal = glm::vec3(0.0F, 1.0F, 0.0F);
        }
        if (has_uvs) {
          vertex.uv = glm::vec2(uvs[v * 2 + 0], uvs[v * 2 + 1]);
        }
        expand_bounds(vertex.position, world);
      }

      const auto first_index = static_cast<std::uint32_t>(indices_.size());
      indices_.insert(indices_.end(), indices.begin(), indices.end());
      std::uint32_t material_index = 0;
      if (primitive.material != nullptr) {
        const cgltf_size index = cgltf_material_index(data.get(), primitive.material);
        if (index < materials_.size()) {
          material_index = static_cast<std::uint32_t>(index);
        } else {
          material_index = default_material_index();
        }
      } else {
        material_index = default_material_index();
      }
      primitives_.push_back(ScenePrimitive{
          .first_index = first_index,
          .index_count = static_cast<std::uint32_t>(indices.size()),
          .base_vertex = static_cast<std::int32_t>(base_vertex),
          .material = material_index,
      });
    }

    const std::uint32_t primitive_count =
        static_cast<std::uint32_t>(primitives_.size()) - first_primitive;
    if (primitive_count > 0) {
      instances_.push_back(SceneInstance{
          .name = node.name != nullptr ? node.name : "",
          .world_matrix = world,
          .first_primitive = first_primitive,
          .primitive_count = primitive_count,
      });
    }
  };

  const cgltf_scene *active_scene = data->scene;
  if (active_scene == nullptr && data->scenes_count > 0) {
    active_scene = &data->scenes[0];
  }
  const auto visit_node = [&](auto &&self, const cgltf_node *node) -> void {
    if (node->mesh != nullptr) {
      append_mesh(*node, *node->mesh);
    }
    if (node->camera != nullptr && !camera_.valid
        && node->camera->type == cgltf_camera_type_perspective) {
      camera_.valid = true;
      camera_.world_matrix = glm::mat4{1.0F};
      cgltf_node_transform_world(node, glm::value_ptr(camera_.world_matrix));
      camera_.yfov = node->camera->data.perspective.yfov;
      camera_.znear = node->camera->data.perspective.znear;
      camera_.zfar = node->camera->data.perspective.zfar;
    }
    for (cgltf_size i = 0; i < node->children_count; ++i) {
      self(self, node->children[i]);
    }
  };
  if (active_scene != nullptr) {
    for (cgltf_size i = 0; i < active_scene->nodes_count; ++i) {
      visit_node(visit_node, active_scene->nodes[i]);
    }
  } else {
    for (cgltf_size i = 0; i < data->nodes_count; ++i) {
      if (data->nodes[i].parent == nullptr) {
        visit_node(visit_node, &data->nodes[i]);
      }
    }
  }

  // Optional equirectangular environment map from the root extras
  // (`extras.pbrt.light_sources[0].environment_map`, pbrt_to_gltf layout).
  // cgltf exposes extras only as raw JSON, so extract the uri/intensity with
  // a minimal scan; a missing or unreadable file only warns (the renderer
  // falls back to procedural environment lighting).
  {
    std::ifstream stream(path, std::ios::binary);
    std::string content;
    if (stream) {
      content.assign(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
    }
    const std::size_t env_pos = content.find("\"environment_map\"");
    if (env_pos != std::string::npos) {
      const auto find_string_value = [&](std::string_view key,
                                         std::size_t from) -> std::optional<std::string> {
        const std::string quoted_key = std::format("\"{}\"", key);
        const std::size_t key_pos = content.find(quoted_key, from);
        if (key_pos == std::string::npos) {
          return std::nullopt;
        }
        const std::size_t colon = content.find(':', key_pos + quoted_key.size());
        if (colon == std::string::npos) {
          return std::nullopt;
        }
        const std::size_t quote = content.find('"', colon + 1);
        if (quote == std::string::npos) {
          return std::nullopt;
        }
        std::string value;
        for (std::size_t i = quote + 1; i < content.size(); ++i) {
          const char c = content[i];
          if (c == '\\' && i + 1 < content.size()) {
            value.push_back(content[++i]);
          } else if (c == '"') {
            return value;
          } else {
            value.push_back(c);
          }
        }
        return std::nullopt;
      };

      if (const auto uri = find_string_value("uri", env_pos); uri.has_value()) {
        std::string uri_string = *uri;
        cgltf_decode_uri(uri_string.data());
        const auto env_path = base_dir / std::filesystem::path(uri_string);
        const std::string env_path_string = env_path.string();
        int env_width = 0;
        int env_height = 0;
        int env_channels = 0;
        float *pixels =
            stbi_loadf(env_path_string.c_str(), &env_width, &env_height, &env_channels, 4);
        if (pixels == nullptr) {
          ReportSceneWarning(
              "Scene: failed to load environment map '{}': {}", env_path_string,
              stbi_failure_reason() != nullptr ? stbi_failure_reason() : "unknown error");
        } else {
          environment_width_ = static_cast<std::uint32_t>(env_width);
          environment_height_ = static_cast<std::uint32_t>(env_height);
          const std::size_t env_count =
              static_cast<std::size_t>(env_width) * static_cast<std::size_t>(env_height) * 4U;
          environment_rgba_.assign(pixels, pixels + env_count);
          stbi_image_free(pixels);
          const std::string intensity_key = "\"intensity_scale\"";
          if (const std::size_t key_pos = content.find(intensity_key, env_pos);
              key_pos != std::string::npos) {
            if (const std::size_t colon = content.find(':', key_pos + intensity_key.size());
                colon != std::string::npos) {
              environment_intensity_ = std::strtof(content.c_str() + colon + 1, nullptr);
            }
          }
        }
      }
    }
  }

  if (vertices_.empty() || indices_.empty()) {
    ReportSceneError("Scene: '{}' contains no renderable triangle geometry", path_string);
    return fail();
  }
  if (!has_bounds) {
    bounds_ = {};
  }
  return true;
}

auto GpuScene::Init(const Device &dev, Allocator &allocator, const Scene &scene) -> VkResult {
  Shutdown();
  if (scene.Empty()) {
    ReportError(dev, "GpuScene: scene has no geometry");
    return VK_ERROR_INITIALIZATION_FAILED;
  }

  Uploader uploader;
  if (const VkResult init_result = uploader.Init(dev, dev.GraphicsQueue());
      init_result != VK_SUCCESS) {
    Shutdown();
    return init_result;
  }

  vertex_buffer_ = uploader.UploadBuffer(allocator, VK_BUFFER_USAGE_2_VERTEX_BUFFER_BIT,
                                         std::as_bytes(scene.Vertices()));
  if (vertex_buffer_.Handle() == VK_NULL_HANDLE) {
    Shutdown();
    return VK_ERROR_OUT_OF_DEVICE_MEMORY;
  }
  index_buffer_ = uploader.UploadBuffer(allocator, VK_BUFFER_USAGE_2_INDEX_BUFFER_BIT,
                                        std::as_bytes(scene.Indices()));
  if (index_buffer_.Handle() == VK_NULL_HANDLE) {
    Shutdown();
    return VK_ERROR_OUT_OF_DEVICE_MEMORY;
  }

  const auto create_texture =
      [&](std::uint32_t width, std::uint32_t height, std::span<const std::uint8_t> rgba8, bool srgb,
          VkFilter mag_filter, VkFilter min_filter, VkSamplerAddressMode address_u,
          VkSamplerAddressMode address_v, TextureResource &out) -> VkResult {
    const auto format = srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM;
    const VkImageCreateInfo image_info{
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = format,
        .extent = {.width = width, .height = height, .depth = 1},
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_SAMPLED_BIT)
                 | static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_TRANSFER_DST_BIT),
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    Image image = allocator.CreateImage(image_info);
    if (image.Handle() == VK_NULL_HANDLE) {
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    const VkImageViewCreateInfo view_info{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = image.Handle(),
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = format,
        .subresourceRange = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                             .baseMipLevel = 0,
                             .levelCount = 1,
                             .baseArrayLayer = 0,
                             .layerCount = 1},
    };
    ImageView view = allocator.CreateImageView(view_info);
    if (view.Handle() == VK_NULL_HANDLE) {
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    const VkResult upload_result = uploader.UploadImageData(
        allocator, image, {.width = width, .height = height}, std::as_bytes(rgba8));
    if (upload_result != VK_SUCCESS) {
      return upload_result;
    }
    const VkSamplerCreateInfo sampler_info{
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = mag_filter,
        .minFilter = min_filter,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .addressModeU = address_u,
        .addressModeV = address_v,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .anisotropyEnable = VK_FALSE,
        .maxAnisotropy = 1.0F,
        .compareEnable = VK_FALSE,
        .minLod = 0.0F,
        .maxLod = VK_LOD_CLAMP_NONE,
    };
    Sampler sampler = allocator.CreateSampler(sampler_info);
    if (sampler.Handle() == VK_NULL_HANDLE) {
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    out.image = std::move(image);
    out.view = std::move(view);
    out.sampler = std::move(sampler);
    return VK_SUCCESS;
  };

  constexpr std::array<std::uint8_t, 4> kWhitePixel = {255, 255, 255, 255};
  VkResult result = create_texture(1, 1, std::span(kWhitePixel), false, VK_FILTER_NEAREST,
                                   VK_FILTER_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                                   VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, default_texture_);
  if (result != VK_SUCCESS) {
    Shutdown();
    return result;
  }

  const auto scene_textures = scene.Textures();
  textures_.reserve(scene_textures.size());
  for (const SceneTexture &texture : scene_textures) {
    textures_.emplace_back();
    result = create_texture(texture.width, texture.height, std::span(texture.rgba8), texture.srgb,
                            texture.mag_filter, texture.min_filter, texture.address_u,
                            texture.address_v, textures_.back());
    if (result != VK_SUCCESS) {
      Shutdown();
      return result;
    }
  }

  // Environment texture: scene equirect HDR converted to half float (with
  // mipmaps when the format supports blitting/filtering), or a 1x1 dummy
  // when the scene has no environment map. Recorded into the same batch.
  {
    has_environment_ = scene.EnvironmentWidth() > 0 && scene.EnvironmentHeight() > 0
                       && !scene.EnvironmentRgba().empty();
    const std::uint32_t env_width = has_environment_ ? scene.EnvironmentWidth() : 1;
    const std::uint32_t env_height = has_environment_ ? scene.EnvironmentHeight() : 1;
    std::uint32_t env_mips = 1;
    if (has_environment_) {
      VkFormatProperties3 format_properties{
          .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3,
      };
      VkFormatProperties2 format_properties2{
          .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
          .pNext = &format_properties,
      };
      dev.InstTable().vkGetPhysicalDeviceFormatProperties2(
          dev.PhysicalDevice(), VK_FORMAT_R16G16B16A16_SFLOAT, &format_properties2);
      const VkFormatFeatureFlags2 features = format_properties.optimalTilingFeatures;
      const VkFormatFeatureFlags2 required =
          VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT
          | VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_LINEAR_BIT | VK_FORMAT_FEATURE_2_BLIT_SRC_BIT
          | VK_FORMAT_FEATURE_2_BLIT_DST_BIT | VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT
          | VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT;
      if ((features & required) == required) {
        env_mips = MipLevelCount(env_width, env_height);
      }
    }

    const VkImageCreateInfo env_image_info{
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = VK_FORMAT_R16G16B16A16_SFLOAT,
        .extent = {.width = env_width, .height = env_height, .depth = 1},
        .mipLevels = env_mips,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_SAMPLED_BIT
                                                | VK_IMAGE_USAGE_TRANSFER_DST_BIT
                                                | VK_IMAGE_USAGE_TRANSFER_SRC_BIT),
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    environment_image_ = allocator.CreateImage(env_image_info);
    if (environment_image_.Handle() == VK_NULL_HANDLE) {
      Shutdown();
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    const VkImageViewCreateInfo env_view_info{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = environment_image_.Handle(),
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = VK_FORMAT_R16G16B16A16_SFLOAT,
        .subresourceRange = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                             .baseMipLevel = 0,
                             .levelCount = env_mips,
                             .baseArrayLayer = 0,
                             .layerCount = 1},
    };
    environment_view_ = allocator.CreateImageView(env_view_info);
    if (environment_view_.Handle() == VK_NULL_HANDLE) {
      Shutdown();
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    const VkSamplerCreateInfo env_sampler_info{
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_LINEAR,
        .minFilter = VK_FILTER_LINEAR,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .mipLodBias = 0.0F,
        .anisotropyEnable = VK_FALSE,
        .maxAnisotropy = 1.0F,
        .compareEnable = VK_FALSE,
        .minLod = 0.0F,
        .maxLod = env_mips > 0 ? static_cast<float>(env_mips - 1) : 0.0F,
        .borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK,
        .unnormalizedCoordinates = VK_FALSE,
    };
    environment_sampler_ = allocator.CreateSampler(env_sampler_info);
    if (environment_sampler_.Handle() == VK_NULL_HANDLE) {
      Shutdown();
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }

    std::vector<std::uint16_t> env_half;
    if (has_environment_) {
      env_half.reserve(scene.EnvironmentRgba().size());
      for (const float channel : scene.EnvironmentRgba()) {
        env_half.push_back(FloatToHalfBits(channel));
      }
    } else {
      env_half = {0x3C00U, 0x3C00U, 0x3C00U, 0x3C00U};
    }
    result = uploader.UploadImageData(allocator, environment_image_,
                                      {.width = env_width, .height = env_height},
                                      std::as_bytes(std::span(env_half)));
    if (result != VK_SUCCESS) {
      Shutdown();
      return result;
    }
    if (env_mips > 1) {
      result = GenerateMipmaps(dev, uploader, environment_image_, VK_IMAGE_LAYOUT_GENERAL,
                               VK_IMAGE_LAYOUT_GENERAL, VK_FILTER_LINEAR);
      if (result != VK_SUCCESS) {
        Shutdown();
        return result;
      }
    }
  }

  std::uint64_t upload_value = 0;
  if (const VkResult flush_result = uploader.Flush(upload_value); flush_result != VK_SUCCESS) {
    Shutdown();
    return flush_result;
  }
  if (const VkResult wait_result = uploader.Wait(upload_value); wait_result != VK_SUCCESS) {
    Shutdown();
    return wait_result;
  }

  SetObjectName(dev, vertex_buffer_.Handle(), "scene.vertex_buffer");
  SetObjectName(dev, index_buffer_.Handle(), "scene.index_buffer");
  return VK_SUCCESS;
}

void GpuScene::Shutdown() {
  vertex_buffer_.Reset();
  index_buffer_.Reset();
  textures_.clear();
  default_texture_ = TextureResource{};
  environment_image_.Reset();
  environment_view_.Reset();
  environment_sampler_.Reset();
  has_environment_ = false;
}

auto GpuScene::TextureView(std::int32_t texture_index) const -> VkImageView {
  if (texture_index >= 0 && static_cast<std::size_t>(texture_index) < textures_.size()
      && textures_[static_cast<std::size_t>(texture_index)].view.Handle() != VK_NULL_HANDLE) {
    return textures_[static_cast<std::size_t>(texture_index)].view.Handle();
  }
  return default_texture_.view.Handle();
}

auto GpuScene::TextureSampler(std::int32_t texture_index) const -> VkSampler {
  if (texture_index >= 0 && static_cast<std::size_t>(texture_index) < textures_.size()
      && textures_[static_cast<std::size_t>(texture_index)].sampler.Handle() != VK_NULL_HANDLE) {
    return textures_[static_cast<std::size_t>(texture_index)].sampler.Handle();
  }
  return default_texture_.sampler.Handle();
}

}  // namespace vkw::example
