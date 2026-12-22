#version 450

layout(set = 0, binding = 0) uniform CameraData {
    mat4 view_proj;
    mat4 inv_view_proj;
    vec4 camera_pos;
} camera;

layout(push_constant) uniform PushData {
    mat4 model;
    uint material_index;
    uint pad0;
    uint pad1;
    uint pad2;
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
    gl_Position = camera.view_proj * world_position;
}
