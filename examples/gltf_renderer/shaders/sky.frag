#version 450

// Default sky background, drawn fullscreen into the MSAA color buffer
// before the opaque forward pass. With an HDR environment map the sky is
// that equirectangular image (same orientation convention as
// forward.frag); otherwise a procedural gradient with a sun glow towards
// the key light. Output is tone mapped/gamma encoded exactly like the
// forward pass so sky and lit geometry agree.

layout(set = 0, binding = 0) uniform CameraData {
    mat4 view_proj;
    mat4 inv_view_proj;
    vec4 camera_pos;
} camera;

layout(set = 0, binding = 2) uniform LightingData {
    vec4 light_dir; // xyz: direction towards the key light
    vec4 light_color;
    mat4 light_view_proj;
    vec4 shadow_params; // z: use the environment map (1) or procedural sky (0); w: env intensity
} lighting;

layout(set = 1, binding = 1) uniform sampler2D gEnvironment;

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_color;

// Equirectangular orientation from the glTF extras: top row +Y, center
// column +X, three-quarter column +Z. Mirrors EnvSample in forward.frag,
// except the caller supplies an explicit mip level (see main) and this
// uses textureLod instead of implicit-derivative texture().
vec3 EnvSample(vec2 uv, float lod) {
    return textureLod(gEnvironment, uv, lod).rgb;
}

vec3 ProceduralSky(vec3 dir) {
    const float h = clamp(dir.y, -1.0, 1.0);
    const vec3 zenith = vec3(0.18, 0.38, 0.75);
    const vec3 horizon = vec3(0.75, 0.82, 0.90);
    const vec3 ground = vec3(0.16, 0.15, 0.13);
    vec3 color = h >= 0.0 ? mix(horizon, zenith, pow(h, 0.65))
                          : mix(horizon, ground, pow(-h, 0.7));
    const float sun_amount = max(dot(dir, normalize(lighting.light_dir.xyz)), 0.0);
    color += vec3(1.0, 0.95, 0.85) * (pow(sun_amount, 350.0) * 8.0
                                       + pow(sun_amount, 8.0) * 0.18);
    return color;
}

void main() {
    const vec2 ndc = v_uv * 2.0 - 1.0;
    const vec4 far_clip = camera.inv_view_proj * vec4(ndc, 1.0, 1.0);
    const vec3 dir = normalize(far_clip.xyz / far_clip.w - camera.camera_pos.xyz);

    vec3 color;
    if (lighting.shadow_params.z > 0.5) {
        // Seam-safe mip level: across the u=0/1 wrap the raw u derivative
        // jumps by 1.0 between neighbouring pixels, which sends the
        // implicit texture() lod to the blurriest mip along one screen
        // column (a dashed seam). Fold the u derivatives back into
        // [-0.5, 0.5] before deriving lod from them. Derivatives are taken
        // here on the uv expression, not on a function parameter.
        const vec2 uv = vec2(atan(dir.z, dir.x) / 6.2831853 + 0.5,
                             acos(clamp(dir.y, -1.0, 1.0)) / 3.14159265);
        vec2 duv_dx = vec2(dFdx(uv.x), dFdx(uv.y));
        vec2 duv_dy = vec2(dFdy(uv.x), dFdy(uv.y));
        if (duv_dx.x > 0.5) {
            duv_dx.x -= 1.0;
        } else if (duv_dx.x < -0.5) {
            duv_dx.x += 1.0;
        }
        if (duv_dy.x > 0.5) {
            duv_dy.x -= 1.0;
        } else if (duv_dy.x < -0.5) {
            duv_dy.x += 1.0;
        }
        const vec2 tex_size = vec2(textureSize(gEnvironment, 0));
        const float lod = clamp(0.5 * log2(max(dot(duv_dx * tex_size, duv_dx * tex_size),
                                               dot(duv_dy * tex_size, duv_dy * tex_size))),
                                0.0, floor(log2(tex_size.y)));
        color = EnvSample(uv, lod) * lighting.shadow_params.w;
    } else {
        color = ProceduralSky(dir);
    }

    color = color / (color + vec3(1.0));
    color = pow(color, vec3(1.0 / 2.2));
    out_color = vec4(color, 1.0);
}
