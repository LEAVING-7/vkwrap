#version 450
#extension GL_EXT_nonuniform_qualifier : require

layout(set = 0, binding = 0) uniform CameraData {
    mat4 view_proj;
    mat4 inv_view_proj;
    vec4 camera_pos;
} camera;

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

layout(location = 0) out vec4 out_albedo; // rgb: albedo, a: roughness
layout(location = 1) out vec4 out_normal; // rgb: encoded normal, a: metallic

vec4 SampleBindless(uint index, vec2 uv) {
    return texture(nonuniformEXT(sampler2D(bindlessTextures[index], bindlessSamplers[index])), uv);
}

void main() {
    const MaterialData material = material_ssbo.materials[pc.material_index];
    const vec4 base_sample = SampleBindless(material.texture_indices.x, v_uv);
    const vec3 base_color = base_sample.rgb * material.base_color.rgb;
    const vec4 mr_sample = SampleBindless(material.texture_indices.y, v_uv);
    const float metallic = clamp(material.params0.x * mr_sample.b, 0.0, 1.0);
    const float roughness = clamp(material.params0.y * mr_sample.g, 0.04, 1.0);

    const vec3 normal = normalize(v_normal);
    out_albedo = vec4(base_color, roughness);
    out_normal = vec4(normal * 0.5 + 0.5, metallic);
}
