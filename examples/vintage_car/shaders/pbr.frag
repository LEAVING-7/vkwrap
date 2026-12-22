#version 450

layout(set = 0, binding = 0) uniform FrameData {
    mat4 view_proj;
    vec4 camera_pos;
} frame;

layout(set = 0, binding = 1) uniform sampler2D base_color_texture;
layout(set = 0, binding = 2) uniform sampler2D metallic_roughness_texture;

layout(push_constant) uniform PushData {
    mat4 model;
    vec4 base_color;
    vec4 params0; // metallic, roughness, clearcoat, clearcoatRoughness
    vec4 params1; // transmission, ior, specular, unused
} pc;

layout(location = 0) in vec3 v_world_pos;
layout(location = 1) in vec3 v_normal;
layout(location = 2) in vec2 v_uv;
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

void main() {
    const vec4 base_sample = texture(base_color_texture, v_uv);
    const vec3 base_color = base_sample.rgb * pc.base_color.rgb;
    float alpha = base_sample.a * pc.base_color.a;
    const vec3 mr_sample = texture(metallic_roughness_texture, v_uv).rgb;
    const float metallic = clamp(pc.params0.x * mr_sample.b, 0.0, 1.0);
    const float roughness = clamp(pc.params0.y * mr_sample.g, 0.04, 1.0);
    const float clearcoat = clamp(pc.params0.z, 0.0, 1.0);
    const float clearcoat_roughness = clamp(pc.params0.w, 0.04, 1.0);
    const float transmission = clamp(pc.params1.x, 0.0, 1.0);
    const float specular = pc.params1.z;

    const vec3 normal = normalize(v_normal);
    const vec3 view = normalize(frame.camera_pos.xyz - v_world_pos);
    const float NoV = max(dot(normal, view), 1e-4);
    const vec3 f0 = mix(vec3(0.08 * specular), base_color, metallic);

    const vec3 key_dir = normalize(vec3(0.45, 0.80, 0.55));
    const vec3 fill_dir = normalize(vec3(-0.60, 0.25, -0.50));
    const vec3 rim_dir = normalize(vec3(0.10, 0.35, -0.90));

    vec3 color = vec3(0.0);
    color += ShadeLight(normal, view, key_dir, vec3(2.4, 2.3, 2.2), base_color, metallic, roughness, f0);
    color += ShadeLight(normal, view, fill_dir, vec3(0.65, 0.75, 0.95), base_color, metallic, roughness, f0);
    color += ShadeLight(normal, view, rim_dir, vec3(0.45, 0.50, 0.58), base_color, metallic, roughness, f0);

    const vec3 reflection = reflect(-view, normal);

    if (clearcoat > 0.001) {
        const vec3 half_dir = normalize(view + key_dir);
        const float NoL = max(dot(normal, key_dir), 0.0);
        const float NoH = max(dot(normal, half_dir), 0.0);
        const float VoH = max(dot(view, half_dir), 0.0);
        const float Dc = DistributionGGX(NoH, clearcoat_roughness);
        const vec3 Fc = FresnelSchlick(VoH, vec3(0.04));
        const vec3 coat_spec = Dc * Fc / max(4.0 * NoV * max(NoL, 1e-4), 1e-4);
        color += coat_spec * vec3(2.4, 2.3, 2.2) * NoL * clearcoat * 0.65;
        const vec3 coat_env = EnvironmentColor(reflection, clearcoat_roughness);
        color += coat_env * FresnelSchlick(NoV, vec3(0.04)).x * clearcoat * 0.5;
    }

    const vec3 f_env = FresnelSchlickRoughness(NoV, f0, roughness);
    const vec3 environment = EnvironmentColor(reflection, roughness);
    const vec3 diffuse_color = base_color * (1.0 - metallic);
    const float hemisphere = clamp(normal.y * 0.5 + 0.5, 0.0, 1.0);
    const vec3 ambient_diffuse =
        diffuse_color * mix(vec3(0.10, 0.12, 0.15), vec3(0.32, 0.36, 0.42), hemisphere);
    const vec3 ambient_spec = environment * f_env * (1.0 - 0.55 * roughness);
    color += ambient_diffuse + ambient_spec;

    if (transmission > 0.001) {
        const vec3 glass = mix(color, environment * 1.1, 0.35 * transmission);
        color = mix(color, glass, transmission);
        alpha = mix(alpha, clamp(0.18 + 0.35 * (1.0 - NoV), 0.0, 1.0), transmission);
    }

    color = color / (color + vec3(1.0));
    color = pow(color, vec3(1.0 / 2.2));
    out_color = vec4(color, clamp(alpha, 0.0, 1.0));
}
