#version 450

layout(set = 0, binding = 0) uniform CameraData {
    mat4 view_proj;
    mat4 inv_view_proj;
    vec4 camera_pos;
} camera;

layout(set = 0, binding = 1) uniform FrameData {
    uint frame_index;
    float time;
    vec2 viewport_size;
    float pad0;
    float pad1;
} frame_data;

layout(set = 0, binding = 2) uniform LightingData {
    vec4 light_dir; // xyz: direction towards the key light
    vec4 light_color;
    mat4 light_view_proj;
    vec4 shadow_params; // x: depth bias, y: normal offset (world units)
} lighting;

layout(set = 1, binding = 0) uniform sampler2D gAlbedo;
layout(set = 1, binding = 1) uniform sampler2D gNormal;
layout(set = 1, binding = 2) uniform sampler2D gDepth;
layout(set = 1, binding = 3) uniform sampler2DShadow gShadow;
layout(set = 1, binding = 4) uniform sampler2D gEnvironment;

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_color;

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

void main() {
    const float depth = texture(gDepth, v_uv).r;
    if (depth >= 1.0) {
        const vec3 sky = mix(vec3(0.58, 0.63, 0.72), vec3(0.32, 0.36, 0.42), smoothstep(0.0, 1.0, v_uv.y));
        out_color = vec4(sky, 1.0);
        return;
    }

    const vec4 albedo_roughness = texture(gAlbedo, v_uv);
    const vec4 normal_metallic = texture(gNormal, v_uv);
    const vec3 base_color = albedo_roughness.rgb;
    const float roughness = albedo_roughness.a;
    const float metallic = normal_metallic.a;
    const vec3 normal = normalize(normal_metallic.rgb * 2.0 - 1.0);

    const vec4 ndc = vec4(v_uv.x * 2.0 - 1.0, v_uv.y * 2.0 - 1.0, depth, 1.0);
    const vec4 world_clip = camera.inv_view_proj * ndc;
    const vec3 world_pos = world_clip.xyz / world_clip.w;

    const vec3 view = normalize(camera.camera_pos.xyz - world_pos);
    const vec3 f0 = mix(vec3(0.08), base_color, metallic);

    const vec3 key_dir = normalize(lighting.light_dir.xyz);
    const float shadow = ShadowFactor(world_pos, normal);
    const vec3 fill_dir = normalize(vec3(-0.60, 0.25, -0.50));
    const vec3 rim_dir = normalize(vec3(0.10, 0.35, -0.90));

    vec3 color = vec3(0.0);
    color += ShadeLight(normal, view, key_dir, lighting.light_color.rgb * shadow, base_color,
                        metallic, roughness, f0);
    color += ShadeLight(normal, view, fill_dir, vec3(0.65, 0.75, 0.95), base_color, metallic,
                        roughness, f0);
    color += ShadeLight(normal, view, rim_dir, vec3(0.45, 0.50, 0.58), base_color, metallic,
                        roughness, f0);

    const vec3 reflection = reflect(-view, normal);
    const float NoV = max(dot(normal, view), 1e-4);
    const vec3 f_env = FresnelSchlickRoughness(NoV, f0, roughness);
    const vec3 diffuse_color = base_color * (1.0 - metallic);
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
    out_color = vec4(color, 1.0);
}
