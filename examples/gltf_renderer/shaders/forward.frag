#version 450
#extension GL_EXT_nonuniform_qualifier : require

layout(set = 0, binding = 0) uniform CameraData {
    mat4 view_proj;
    mat4 inv_view_proj;
    vec4 camera_pos;
} camera;

layout(set = 0, binding = 1) uniform FrameData {
    uint frame_index;
    float time;
    vec2 viewport_size;
    uint light_count;
    uint pad1;
} frame_data;

layout(set = 0, binding = 2) uniform LightingData {
    vec4 light_dir; // xyz: direction towards the key light
    vec4 light_color;
    mat4 light_view_proj;
    vec4 shadow_params; // x: depth bias, y: normal offset (world units)
} lighting;

struct TileInfo {
    uint offset;
    uint count;
};

struct PointLightData {
    vec4 position;  // xyz: world position, w: range (cutoff distance)
    vec4 color;     // rgb: radiance, w: 0 = point, 1 = spot
    vec4 direction; // xyz: spot direction (point lights: unused)
    vec4 params;    // x: spot inner cosine, y: spot outer cosine
};

layout(set = 0, binding = 3, std430) readonly buffer TileInfoBuffer {
    TileInfo tiles[];
} tile_info;

layout(set = 0, binding = 4, std430) readonly buffer TileLightBuffer {
    uint light_indices[];
} tile_lights;

layout(set = 0, binding = 5, std430) readonly buffer PointLightBuffer {
    PointLightData point_lights[];
} point_light_ssbo;

layout(set = 1, binding = 0) uniform sampler2DShadow gShadow;
layout(set = 1, binding = 1) uniform sampler2D gEnvironment;

struct MaterialData {
    vec4 base_color;
    vec4 params0; // metallic, roughness, clearcoat, clearcoat_roughness
    vec4 params1; // transmission, ior, specular, unused
    vec4 emissive;
    uvec2 texture_indices; // bindless indices into set 2 (0 = dummy white)
    uvec2 reserved;
};

layout(set = 2, binding = 0) uniform texture2D bindlessTextures[];
layout(set = 2, binding = 1) uniform sampler bindlessSamplers[];
layout(set = 3, binding = 0, std430) readonly buffer MaterialBuffer {
    MaterialData materials[];
} material_ssbo;

layout(push_constant) uniform PushData {
    mat4 model;
    uint material_index;
    uint pad0;
    uint pad1;
    uint pad2;
} pc;

layout(location = 0) in vec3 v_world_pos;
layout(location = 1) in vec3 v_normal;
layout(location = 2) in vec2 v_uv;

layout(location = 0) out vec4 out_color;

// Must match light_cull.comp and the tile buffer allocation in main.cpp.
const uint kTileSize = 16u;
const uint kMaxLightsPerTile = 64u;

const float kPi = 3.14159265;

float DistributionGGX(float NoH, float roughness) {
    const float a = roughness * roughness;
    const float a2 = a * a;
    const float denom = NoH * NoH * (a2 - 1.0) + 1.0;
    return a2 / max(kPi * denom * denom, 1e-6);
}

float GeometrySchlickGGX(float NoV, float roughness) {
    const float r = roughness + 1.0;
    const float k = (r * r) / 8.0;
    return NoV / max(NoV * (1.0 - k) + k, 1e-6);
}

float GeometrySmith(float NoV, float NoL, float roughness) {
    return GeometrySchlickGGX(NoV, roughness) * GeometrySchlickGGX(NoL, roughness);
}

vec3 FresnelSchlick(float cos_theta, vec3 f0) {
    return f0 + (1.0 - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

vec3 FresnelSchlickRoughness(float cos_theta, vec3 f0, float roughness) {
    return f0 + (max(vec3(1.0 - roughness), f0) - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

vec3 ShadeLight(vec3 normal, vec3 view, vec3 light_dir, vec3 radiance, vec3 base_color,
                float metallic, float roughness, vec3 f0) {
    const float NoL = max(dot(normal, light_dir), 0.0);
    if (NoL <= 0.0) {
        return vec3(0.0);
    }
    const vec3 half_dir = normalize(view + light_dir);
    const float NoV = max(dot(normal, view), 1e-4);
    const float NoH = max(dot(normal, half_dir), 0.0);
    const float VoH = max(dot(view, half_dir), 0.0);
    const float D = DistributionGGX(NoH, roughness);
    const float G = GeometrySmith(NoV, NoL, roughness);
    const vec3 F = FresnelSchlick(VoH, f0);
    const vec3 spec = (D * G * F) / max(4.0 * NoV * NoL, 1e-4);
    const vec3 kd = (vec3(1.0) - F) * (1.0 - metallic);
    return (kd * base_color / kPi + spec) * radiance * NoL;
}

// Equirectangular orientation from the glTF extras: top row +Y, center
// column +X, three-quarter column +Z.
vec3 EnvSample(vec3 dir, float lod) {
    const vec2 uv = vec2(atan(dir.z, dir.x) / 6.2831853 + 0.5,
                         acos(clamp(dir.y, -1.0, 1.0)) / 3.14159265);
    return textureLod(gEnvironment, uv, lod).rgb;
}

vec3 EnvironmentColor(vec3 dir, float roughness) {
    const float t = clamp(dir.y * 0.5 + 0.5, 0.0, 1.0);
    const vec3 sky = mix(vec3(0.58, 0.63, 0.72), vec3(0.22, 0.27, 0.34), roughness);
    const vec3 ground = vec3(0.09, 0.085, 0.08);
    vec3 color = mix(ground, sky, smoothstep(0.32, 0.72, t));
    const vec3 softbox_dir = normalize(vec3(0.4, 0.85, 0.35));
    const float softbox = pow(max(dot(dir, softbox_dir), 0.0), mix(48.0, 4.0, roughness));
    color += vec3(1.0, 0.98, 0.95) * softbox * mix(2.5, 0.35, roughness);
    return color;
}

float ShadowFactor(vec3 world_pos, vec3 normal) {
    const vec4 light_space = lighting.light_view_proj * vec4(world_pos + normal * lighting.shadow_params.y, 1.0);
    const vec3 coords = light_space.xyz / light_space.w;
    const vec2 shadow_uv = coords.xy * 0.5 + 0.5;
    if (shadow_uv.x < 0.0 || shadow_uv.x > 1.0 || shadow_uv.y < 0.0 || shadow_uv.y > 1.0
        || coords.z < 0.0 || coords.z > 1.0) {
        return 1.0;
    }
    const vec2 texel_size = 1.0 / vec2(textureSize(gShadow, 0));
    float shadow = 0.0;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            shadow += texture(gShadow,
                              vec3(shadow_uv + vec2(float(x), float(y)) * texel_size,
                                   coords.z - lighting.shadow_params.x));
        }
    }
    return shadow / 9.0;
}

vec4 SampleBindless(uint index, vec2 uv) {
    return texture(nonuniformEXT(sampler2D(bindlessTextures[index], bindlessSamplers[index])), uv);
}

void main() {
    const MaterialData material = material_ssbo.materials[pc.material_index];
    const vec4 base_sample = SampleBindless(material.texture_indices.x, v_uv);
    const vec3 base_color = base_sample.rgb * material.base_color.rgb;
    // Transmission materials have no diffuse response: suppress the diffuse
    // term so the surface is shaded mainly by specular/environment
    // reflection and reads as a tinted panel over bright interiors instead
    // of blending into them at the same brightness.
    const vec3 diffuse_base_color = base_color * (1.0 - 0.85 * material.params1.x);
    const vec4 mr_sample = SampleBindless(material.texture_indices.y, v_uv);
    const float metallic = clamp(material.params0.x * mr_sample.b, 0.0, 1.0);
    const float roughness = clamp(material.params0.y * mr_sample.g, 0.04, 1.0);

    const vec3 world_pos = v_world_pos;
    vec3 normal = normalize(v_normal);
    const vec3 view = normalize(camera.camera_pos.xyz - world_pos);
    // Two-sided shading: some panels (e.g. the vintage car's rear side
    // windows) store inward normals, so without this the same glass reads
    // opaque-with-environment-reflection from one side and see-through
    // from the other. Always shade with the viewer-facing hemisphere.
    if (dot(normal, view) < 0.0) {
        normal = -normal;
    }
    const vec3 f0 = mix(vec3(0.08), base_color, metallic);

    const vec3 key_dir = normalize(lighting.light_dir.xyz);
    const float shadow = ShadowFactor(world_pos, normal);
    const vec3 fill_dir = normalize(vec3(-0.60, 0.25, -0.50));
    const vec3 rim_dir = normalize(vec3(0.10, 0.35, -0.90));

    vec3 color = vec3(0.0);
    color += ShadeLight(normal, view, key_dir, lighting.light_color.rgb * shadow,
                        diffuse_base_color, metallic, roughness, f0);
    color += ShadeLight(normal, view, fill_dir, vec3(0.65, 0.75, 0.95), diffuse_base_color, metallic,
                        roughness, f0);
    color += ShadeLight(normal, view, rim_dir, vec3(0.45, 0.50, 0.58), diffuse_base_color, metallic,
                        roughness, f0);

    // Forward+ tile lights: only the punctual lights culled into this
    // fragment's 16x16 tile by light_cull.comp are evaluated.
    {
        const ivec2 tile_coord = ivec2(gl_FragCoord.xy) / int(kTileSize);
        const uint tiles_x = (uint(frame_data.viewport_size.x) + kTileSize - 1u) / kTileSize;
        const uint tile_index = uint(tile_coord.y) * tiles_x + uint(tile_coord.x);
        const TileInfo tile = tile_info.tiles[tile_index];
        for (uint i = 0u; i < tile.count; ++i) {
            const PointLightData point_light =
                point_light_ssbo.point_lights[tile_lights.light_indices[tile.offset + i]];
            const vec3 to_light = point_light.position.xyz - world_pos;
            const float distance = length(to_light);
            const vec3 light_dir = to_light / max(distance, 1e-4);
            float window = clamp(1.0 - distance / max(point_light.position.w, 1e-4), 0.0, 1.0);
            window *= window;
            vec3 radiance = point_light.color.rgb * window;
            if (point_light.color.w > 0.5) {
                const float cos_theta =
                    dot(-light_dir, normalize(point_light.direction.xyz));
                radiance *= smoothstep(point_light.params.y, point_light.params.x, cos_theta);
            }
            color += ShadeLight(normal, view, light_dir, radiance, diffuse_base_color, metallic,
                                roughness, f0);
        }
    }

    const vec3 reflection = reflect(-view, normal);
    const float NoV = max(dot(normal, view), 1e-4);
    const vec3 f_env = FresnelSchlickRoughness(NoV, f0, roughness);
    const vec3 diffuse_color = diffuse_base_color * (1.0 - metallic);
    vec3 ambient_diffuse;
    vec3 ambient_spec;
    if (lighting.shadow_params.z > 0.5) {
        const float env_max_lod = floor(log2(float(textureSize(gEnvironment, 0).y)));
        const vec3 irradiance = EnvSample(normal, 6.0);
        ambient_diffuse = diffuse_color * irradiance * lighting.shadow_params.w;
        const vec3 env_spec = EnvSample(reflection, roughness * env_max_lod);
        ambient_spec = env_spec * f_env * (1.0 - 0.55 * roughness) * lighting.shadow_params.w;
    } else {
        const vec3 environment = EnvironmentColor(reflection, roughness);
        const float hemisphere = clamp(normal.y * 0.5 + 0.5, 0.0, 1.0);
        ambient_diffuse =
            diffuse_color * mix(vec3(0.10, 0.12, 0.15), vec3(0.32, 0.36, 0.42), hemisphere);
        ambient_spec = environment * f_env * (1.0 - 0.55 * roughness);
    }
    color += ambient_diffuse + ambient_spec;

    color = color / (color + vec3(1.0));
    color = pow(color, vec3(1.0 / 2.2));

    // Output alpha, consumed only by the transparent pass (blending is
    // disabled in the opaque/depth pipelines). Transmission materials use
    // a reflectance approximation: the transmitted fraction shows whatever
    // the opaque pass already shaded behind the surface, while the
    // reflected fraction (Schlick F0 from the IOR, e.g. ~0.04 for glass at
    // ior 1.5) rises to opaque at grazing angles. A 0.15 floor keeps the
    // surface present at face-on angles, where the pure Fresnel term
    // (~0.04) would blend the glass away almost entirely.
    float opacity = base_sample.a * material.base_color.a;
    if (material.params1.x > 0.0) {
        const float ior = max(material.params1.y, 1.0);
        const float f0 = pow((ior - 1.0) / (ior + 1.0), 2.0);
        const float fresnel = f0 + (1.0 - f0) * pow(1.0 - NoV, 5.0);
        const float glass_opacity = clamp(0.25 + 0.75 * fresnel, 0.0, 1.0);
        opacity = mix(opacity, glass_opacity, material.params1.x);
    }
    out_color = vec4(color, opacity);
}
