#pragma once

namespace wt {

// Metal Shading Language (MSL) shaders for SDL3_gpu on macOS.
// Resource bindings follow SDL_gpu's MSL convention:
//   - [[buffer(0)]] : Uniform buffer
//   - [[texture(0)]], [[sampler(0)]] : Fragment textures & samplers
//   - [[stage_in]] : Vertex attributes from SDL_GPUGraphicsPipelineCreateInfo

inline constexpr const char* kSceneShaderMSL = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct SceneUniforms {
    float4x4 mvp;
    float4x4 model;
    float4   cam_pos;      // xyz, w=alpha_cutout (>0.5 discards tex_c.a < 0.25)
    float4   params;       // x=render_mode (0=PBR,1=Wire,2=VelHeat,3=CpHeat), y=reflect_pass, z=min_val, w=max_val
    float4   tint_color;   // rgb tint, a=opacity override
};

struct VertexIn {
    float3 pos       [[attribute(0)]];
    float3 normal    [[attribute(1)]];
    float4 color     [[attribute(2)]];
    float4 mat       [[attribute(3)]]; // x=metallic, y=roughness, z=emissive, w=metric_val
    float2 uv        [[attribute(4)]];
};

struct VertexOut {
    float4 clip_pos  [[position]];
    float3 world_pos;
    float3 world_nrm;
    float4 color;
    float4 mat;
    float2 uv;
};

float3 jet_colormap(float t) {
    t = clamp(t, 0.0f, 1.0f);
    float3 c;
    c.r = clamp(1.5f - abs(4.0f * t - 3.0f), 0.0f, 1.0f);
    c.g = clamp(1.5f - abs(4.0f * t - 2.0f), 0.0f, 1.0f);
    c.b = clamp(1.5f - abs(4.0f * t - 1.0f), 0.0f, 1.0f);
    return c;
}

vertex VertexOut scene_vert(VertexIn in [[stage_in]], constant SceneUniforms& u [[buffer(0)]]) {
    VertexOut out;
    float4 wp = u.model * float4(in.pos, 1.0f);
    out.world_pos = wp.xyz;
    out.world_nrm = normalize((u.model * float4(in.normal, 0.0f)).xyz);
    out.clip_pos = u.mvp * float4(in.pos, 1.0f);
    out.color = in.color;
    out.mat = in.mat;
    out.uv = in.uv;
    return out;
}

fragment float4 scene_frag(
    VertexOut in [[stage_in]],
    constant SceneUniforms& u [[buffer(0)]],
    texture2d<float> base_tex [[texture(0)]],
    sampler base_smp [[sampler(0)]])
{
    float4 tex_c = base_tex.sample(base_smp, in.uv);
    int mode = int(u.params.x + 0.5f);
    bool is_reflect = (u.params.y > 0.5f);

    if (is_reflect && in.world_pos.y > 0.001f) {
        // Reflected geometry was mirrored across Y=0 into y<=0; clip anything above floor
        discard_fragment();
    }
    if (!is_reflect && in.world_pos.y < -0.05f) {
        discard_fragment();
    }
    if (u.cam_pos.w > 0.5f && tex_c.a < 0.25f) {
        discard_fragment();
    }

    if (mode == 1) {
        // Crisp CAD wireframe overlay
        return float4(u.tint_color.rgb, 0.65f);
    }

    float3 tex_lin = pow(max(tex_c.rgb, float3(0.0f)), float3(2.2f));
    float3 albedo = in.color.rgb * tex_lin;
    float metallic = clamp(in.mat.x, 0.0f, 1.0f);
    float roughness = clamp(in.mat.y, 0.05f, 1.0f);
    float emissive = in.mat.z;

    if (mode == 2 || mode == 3) {
        float t = (in.mat.w - u.params.z) / max(u.params.w - u.params.z, 1e-4f);
        albedo = jet_colormap(t);
        metallic = 0.15f;
        roughness = 0.42f;
    }

    if (emissive > 0.01f) {
        return float4(albedo * emissive, in.color.a);
    }

    float3 N = normalize(in.world_nrm);
    float3 V = normalize(u.cam_pos.xyz - in.world_pos);
    if (dot(N, V) < 0.0f) N = -N;

    // Industrial wind tunnel overhead area lights + intake glow
    const float3 lights[4] = {
        float3(-3.2f, 4.5f, -1.45f),
        float3( 0.0f, 4.5f,  1.45f),
        float3( 2.6f, 4.5f, -1.45f),
        float3(-0.2f, 4.5f,  0.0f)
    };

    float3 F0 = mix(float3(0.04f), albedo, metallic);
    float3 Lo = float3(0.0f);

    for (int i = 0; i < 4; ++i) {
        float3 Lvec = lights[i] - in.world_pos;
        float dist = length(Lvec);
        float3 L = Lvec / max(dist, 0.01f);
        float atten = 18.0f / (1.0f + 0.14f * dist * dist);

        float3 H = normalize(V + L);
        float NdotL = max(dot(N, L), 0.0f);
        float NdotH = max(dot(N, H), 0.0f);
        float VdotH = max(dot(V, H), 0.0f);

        // GGX microfacet specular
        float a = roughness * roughness;
        float a2 = a * a;
        float denom = (NdotH * NdotH * (a2 - 1.0f) + 1.0f);
        float D = a2 / (3.14159265f * denom * denom + 1e-5f);
        float3 F = F0 + (1.0f - F0) * pow(1.0f - VdotH, 5.0f);
        float k = (roughness + 1.0f) * (roughness + 1.0f) * 0.125f;
        float Gv = max(dot(N, V), 0.001f) / (max(dot(N, V), 0.001f) * (1.0f - k) + k);
        float Gl = NdotL / (NdotL * (1.0f - k) + k + 1e-5f);

        float3 spec = (D * F * Gv * Gl) / max(4.0f * max(dot(N, V), 0.05f) * NdotL, 0.01f);
        float3 kd = (1.0f - F) * (1.0f - metallic);
        Lo += (kd * albedo / 3.14159265f + spec) * float3(0.95f, 0.97f, 1.0f) * atten * NdotL;
    }

    // Subtle cool intake fill + warm ground bounce + contact AO near floor
    float3 sky_amb = mix(float3(0.11f, 0.12f, 0.14f), float3(0.24f, 0.26f, 0.30f), 0.5f + 0.5f * N.y);
    float ao = mix(0.58f, 1.0f, clamp(abs(in.world_pos.y) / 0.55f, 0.0f, 1.0f));
    float fres = pow(1.0f - max(dot(N, V), 0.0f), 4.0f);
    float3 env_spec = mix(F0, float3(0.75f, 0.80f, 0.86f), 0.35f) * (1.0f - roughness) * fres * 0.45f;

    float3 col = (sky_amb * albedo * (1.0f - 0.55f * metallic) + Lo + env_spec) * ao;

    // Gentle distance fog down the intake/exhaust throats for monumental scale
    float dist_x = max(0.0f, abs(in.world_pos.x) - 5.2f);
    float tunnel_fog = 1.0f - exp(-dist_x * 0.28f);
    col = mix(col, float3(0.05f, 0.055f, 0.065f), clamp(tunnel_fog, 0.0f, 0.85f));

    // Tone map (ACES approx) + gamma
    col = (col * (2.51f * col + 0.03f)) / (col * (2.43f * col + 0.59f) + 0.14f);
    col = pow(clamp(col, 0.0f, 1.0f), float3(1.0f / 2.2f));
    return float4(col, in.color.a * u.tint_color.a);
}
)MSL";

inline constexpr const char* kSmokeShaderMSL = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct SmokeUniforms {
    float4x4 view_proj;
    float4   cam_right;    // xyz
    float4   cam_up;       // xyz
    float4   proj_params;  // x=near_z, y=far_z, z=velocity_color_mix, w=viewport_u0 (sidebar_px / screen_w)
};

struct SmokeVertIn {
    float2 corner      [[attribute(0)]]; // (-1,-1)..(+1,+1), vertex buffer slot 0
    float4 pos_rad     [[attribute(1)]]; // px, py, pz, radius, instance buffer slot 1
    float4 props       [[attribute(2)]]; // alpha, spin, speed_norm, light_atten
    float4 vel_dir     [[attribute(3)]]; // seed, stretch, dir_x, dir_y
};

struct SmokeOut {
    float4 clip_pos    [[position]];
    float2 uv;
    float4 props;      // alpha, speed_norm, light_atten, seed
    float2 screen_uv;
    float  view_depth;
};

float3 smoke_vel_color(float t) {
    t = clamp(t, 0.0f, 1.0f);
    float3 c;
    c.r = clamp(1.5f - abs(4.0f * t - 3.0f), 0.0f, 1.0f);
    c.g = clamp(1.5f - abs(4.0f * t - 2.0f), 0.0f, 1.0f);
    c.b = clamp(1.5f - abs(4.0f * t - 1.0f), 0.0f, 1.0f);
    return c;
}

float hash21(float2 p) {
    p = fract(p * float2(123.34f, 456.21f));
    p += dot(p, p + 45.32f);
    return fract(p.x * p.y);
}

float noise2(float2 p) {
    float2 i = floor(p);
    float2 f = fract(p);
    float2 u = f * f * (3.0f - 2.0f * f);
    return mix(mix(hash21(i), hash21(i + float2(1, 0)), u.x),
               mix(hash21(i + float2(0, 1)), hash21(i + float2(1, 1)), u.x), u.y);
}

float fbm2(float2 p) {
    float v = 0.0f;
    float a = 0.5f;
    for (int i = 0; i < 3; ++i) {
        v += a * noise2(p);
        p = p * 2.07f + float2(13.1f, 7.7f);
        a *= 0.5f;
    }
    return v;
}

vertex SmokeOut smoke_vert(
    SmokeVertIn in [[stage_in]],
    constant SmokeUniforms& u [[buffer(0)]])
{
    SmokeOut out;
    float rad = in.pos_rad.w;
    float spin = in.props.y;
    float cs = cos(spin), sn = sin(spin);
    float2 c = in.corner;

    // Velocity-aligned seamless flow ribbon stretch (spin subtly breaks aliasing without turning streaks into blobs)
    float stretch = in.vel_dir.y;
    float2 dir = in.vel_dir.zw;
    float2 perp = float2(-dir.y, dir.x);
    float ribbon_wobble = 0.12f * sn;
    float2 rot_c = float2(c.x + c.y * ribbon_wobble, c.y);
    float2 stretched = dir * (rot_c.x * stretch) + perp * rot_c.y;

    float3 world_p = in.pos_rad.xyz
                   + u.cam_right.xyz * (stretched.x * rad)
                   + u.cam_up.xyz    * (stretched.y * rad);

    float4 cp = u.view_proj * float4(world_p, 1.0f);
    out.clip_pos = cp;
    out.uv = in.corner;
    out.props = float4(in.props.x, in.props.z, in.props.w, in.vel_dir.x);
    float ndc_x = cp.x / max(cp.w, 1e-4f);
    float ndc_y = cp.y / max(cp.w, 1e-4f);
    float u0 = u.proj_params.w;
    out.screen_uv = float2(u0 + (0.5f + 0.5f * ndc_x) * (1.0f - u0),
                           0.5f - 0.5f * ndc_y);
    out.view_depth = cp.w;
    return out;
}

fragment float4 smoke_frag(
    SmokeOut in [[stage_in]],
    constant SmokeUniforms& u [[buffer(0)]],
    depth2d<float> scene_depth_tex [[texture(0)]],
    sampler depth_smp [[sampler(0)]])
{
    float r2 = dot(in.uv, in.uv);
    if (r2 >= 1.0f) discard_fragment();

    // Smooth Gaussian-like radial envelope + gentle low-contrast wisp so overlapping streaks merge into continuous fog
    float base_falloff = exp(-2.9f * r2) * (1.0f - r2);
    float f = fbm2(in.uv * 1.15f + float2(in.props.w * 29.0f, in.props.w * 17.0f));
    float density = base_falloff * (0.84f + 0.28f * f);
    float alpha = clamp(density * in.props.x, 0.0f, 0.65f);
    if (alpha < 0.002f) discard_fragment();

    // Soft particle intersection against scene depth buffer (Metal perspective depth [0,1])
    float d_scene = scene_depth_tex.sample(depth_smp, clamp(in.screen_uv, 0.0f, 1.0f));
    float near_z = u.proj_params.x;
    float far_z  = u.proj_params.y;
    // Linearize Metal perspective depth (d = (near*far)/(far - near) / z_lin + ... -> z_lin = near*far / (far - d*(far-near))? Wait:
    // Our Mat4::perspective has m[10]=far/(near-far), m[14]=near*far/(near-far). So z_ndc = (m10*(-z) + m14)/z = (far*z - near*far)/((far-near)*z)
    // Wait: clip.z = m[10]*(-z) + m[14] = (far*(z - near))/(far - near), clip.w = z. So d = far*(z-near)/((far-near)*z) => z = near*far / (far - d*(far-near))!
    float scene_z = (near_z * far_z) / max(far_z - d_scene * (far_z - near_z), 1e-4f);
    float soft_fade = clamp((scene_z - in.view_depth) * 3.8f, 0.0f, 1.0f);
    alpha *= soft_fade;
    if (alpha < 0.002f) discard_fragment();

    // Macroscopic overhead lighting without dark per-blob bottom rims
    float puff_top = clamp(0.84f + 0.14f * in.uv.y + 0.10f * (f - 0.5f), 0.55f, 1.0f);
    float lit = in.props.z * puff_top;
    float3 shadow_col = float3(0.68f, 0.71f, 0.76f);
    float3 bright_col = float3(1.00f, 1.00f, 1.00f);
    float3 fog_col = mix(shadow_col, bright_col, lit);

    float vel_mix = u.proj_params.z;
    if (vel_mix > 0.01f) {
        float3 vcol = smoke_vel_color(in.props.y * 0.68f);
        fog_col = mix(fog_col, vcol * (0.65f + 0.35f * lit), vel_mix);
    }

    return float4(fog_col, alpha);
}
)MSL";

inline constexpr const char* kUIShaderMSL = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct UIUniforms {
    float2 screen_size;
    float2 pad;
};

struct UIVertIn {
    float2 pos       [[attribute(0)]];
    float2 uv        [[attribute(1)]];
    float4 color     [[attribute(2)]];
    float4 rect_info [[attribute(3)]]; // center_x, center_y, half_w, half_h (if half_w>0 => SDF rounded rect)
    float2 extra     [[attribute(4)]]; // x=corner_radius, y=border_thickness
};

struct UIVertOut {
    float4 clip_pos  [[position]];
    float2 pixel_pos;
    float2 uv;
    float4 color;
    float4 rect_info;
    float2 extra;
};

vertex UIVertOut ui_vert(UIVertIn in [[stage_in]], constant UIUniforms& u [[buffer(0)]]) {
    UIVertOut out;
    float2 ndc = float2((in.pos.x / u.screen_size.x) * 2.0f - 1.0f,
                        1.0f - (in.pos.y / u.screen_size.y) * 2.0f);
    out.clip_pos = float4(ndc, 0.0f, 1.0f);
    out.pixel_pos = in.pos;
    out.uv = in.uv;
    out.color = in.color;
    out.rect_info = in.rect_info;
    out.extra = in.extra;
    return out;
}

fragment float4 ui_frag(
    UIVertOut in [[stage_in]],
    texture2d<float> atlas_tex [[texture(0)]],
    sampler atlas_smp [[sampler(0)]])
{
    float4 tex_c = atlas_tex.sample(atlas_smp, in.uv);
    float4 col = in.color * tex_c;

    if (in.rect_info.z > 0.5f) {
        float2 p = in.pixel_pos - in.rect_info.xy;
        float2 b = in.rect_info.zw - float2(in.extra.x);
        float2 d = abs(p) - b;
        float dist = length(max(d, float2(0.0f))) + min(max(d.x, d.y), 0.0f) - in.extra.x;
        float edge_aa = clamp(0.75f - dist, 0.0f, 1.0f);
        if (in.extra.y > 0.01f) {
            // Outline border mode
            float inner_aa = clamp(0.75f - (dist + in.extra.y), 0.0f, 1.0f);
            edge_aa = max(0.0f, edge_aa - inner_aa);
        }
        col.a *= edge_aa;
    }

    if (col.a < 0.002f) discard_fragment();
    return col;
}
)MSL";

} // namespace wt
