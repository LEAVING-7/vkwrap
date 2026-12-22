#version 450

layout(set = 0, binding = 0) uniform FrameData {
    mat4 view_proj;
    vec4 camera_pos;
} frame;

layout(push_constant) uniform PushData {
    mat4 model;
    vec4 base_color;
    vec4 params0; // metallic, roughness, clearcoat, clearcoatRoughness
    vec4 params1; // transmission, ior, specular, unused
} pc;

layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec2 in_uv;

layout(location = 0) out vec3 v_world_pos;
layout(location = 1) out vec3 v_normal;
layout(location = 2) out vec2 v_uv;

void main() {
    const vec4 world_position = pc.model * vec4(in_position, 1.0);
    v_world_pos = world_position.xyz;
    v_normal = mat3(pc.model) * in_normal;
    v_uv = in_uv;
    gl_Position = frame.view_proj * world_position;
}
