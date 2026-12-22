#version 450

layout(push_constant) uniform PushData {
    mat4 model;
    mat4 light_view_proj;
} pc;

layout(location = 0) in vec3 in_position;

void main() {
    gl_Position = pc.light_view_proj * pc.model * vec4(in_position, 1.0);
}
