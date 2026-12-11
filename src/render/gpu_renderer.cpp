#include "render/gpu_renderer.hpp"
#include "render/shaders_msl.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>

namespace wt {

namespace {

struct alignas(16) SceneUniformsGPU {
    Mat4 mvp;
    Mat4 model;
    Float4 cam_pos;
    Float4 params;
    Float4 tint_color;
};

struct alignas(16) SmokeUniformsGPU {
    Mat4 view_proj;
    Float4 cam_right;
    Float4 cam_up;
    Float4 proj_params;
};

struct alignas(16) UIUniformsGPU {
    float screen_w;
    float screen_h;
    float pad0, pad1;
};

SDL_GPUShader* compile_msl_shader(
    SDL_GPUDevice* dev,
    const char* src,
    const char* entry,
    SDL_GPUShaderStage stage,
    Uint32 num_samplers,
    Uint32 num_uniforms)
{
    SDL_GPUShaderCreateInfo info{};
    info.code = reinterpret_cast<const Uint8*>(src);
    info.code_size = std::strlen(src);
    info.entrypoint = entry;
    info.format = SDL_GPU_SHADERFORMAT_MSL;
    info.stage = stage;
    info.num_samplers = num_samplers;
    info.num_uniform_buffers = num_uniforms;
    SDL_GPUShader* sh = SDL_CreateGPUShader(dev, &info);
    if (!sh) {
        std::cerr << "Shader compile failed (" << entry << "): " << SDL_GetError() << "\n";
    }
    return sh;
}

} // namespace

GPURenderer::~GPURenderer() {
    shutdown();
}

bool GPURenderer::init(SDL_Window* window) {
    device_ = SDL_CreateGPUDevice(SDL_GPU_SHADERFORMAT_MSL | SDL_GPU_SHADERFORMAT_SPIRV, false, nullptr);
    if (!device_) {
        std::cerr << "SDL_CreateGPUDevice failed: " << SDL_GetError() << "\n";
        return false;
    }
    if (!SDL_ClaimWindowForGPUDevice(device_, window)) {
        std::cerr << "SDL_ClaimWindowForGPUDevice failed: " << SDL_GetError() << "\n";
        return false;
    }
    swap_fmt_ = SDL_GetGPUSwapchainTextureFormat(device_, window);
    SDL_SetGPUSwapchainParameters(device_, window, SDL_GPU_SWAPCHAINCOMPOSITION_SDR, SDL_GPU_PRESENTMODE_VSYNC);

    depth_sampling_supported_ = SDL_GPUTextureSupportsFormat(
        device_, SDL_GPU_TEXTUREFORMAT_D32_FLOAT, SDL_GPU_TEXTURETYPE_2D,
        SDL_GPU_TEXTUREUSAGE_DEPTH_STENCIL_TARGET | SDL_GPU_TEXTUREUSAGE_SAMPLER);

    if (!font_.build(28)) {
        std::cerr << "Warning: FreeType font load failed; UI text may be degraded.\n";
    }

    // Create samplers
    SDL_GPUSamplerCreateInfo sci{};
    sci.min_filter = SDL_GPU_FILTER_LINEAR;
    sci.mag_filter = SDL_GPU_FILTER_LINEAR;
    sci.mipmap_mode = SDL_GPU_SAMPLERMIPMAPMODE_LINEAR;
    sci.address_mode_u = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
    sci.address_mode_v = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
    sci.address_mode_w = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
    linear_sampler_ = SDL_CreateGPUSampler(device_, &sci);

    sci.address_mode_u = SDL_GPU_SAMPLERADDRESSMODE_REPEAT;
    sci.address_mode_v = SDL_GPU_SAMPLERADDRESSMODE_REPEAT;
    sci.address_mode_w = SDL_GPU_SAMPLERADDRESSMODE_REPEAT;
    repeat_sampler_ = SDL_CreateGPUSampler(device_, &sci);

    sci.address_mode_u = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
    sci.address_mode_v = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
    sci.address_mode_w = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
    sci.min_filter = SDL_GPU_FILTER_NEAREST;
    sci.mag_filter = SDL_GPU_FILTER_NEAREST;
    point_sampler_ = SDL_CreateGPUSampler(device_, &sci);

    // 1x1 white fallback texture for untextured geometry
    {
        SDL_GPUTextureCreateInfo wtci{};
        wtci.type = SDL_GPU_TEXTURETYPE_2D;
        wtci.format = SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM;
        wtci.usage = SDL_GPU_TEXTUREUSAGE_SAMPLER;
        wtci.width = 1;
        wtci.height = 1;
        wtci.layer_count_or_depth = 1;
        wtci.num_levels = 1;
        white_tex_ = SDL_CreateGPUTexture(device_, &wtci);
        const std::uint8_t white_px[4] = {255, 255, 255, 255};
        SDL_GPUTransferBufferCreateInfo tbci{SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD, 4, 0};
        SDL_GPUTransferBuffer* tb = SDL_CreateGPUTransferBuffer(device_, &tbci);
        if (tb && white_tex_) {
            if (void* mp = SDL_MapGPUTransferBuffer(device_, tb, false)) {
                std::memcpy(mp, white_px, 4);
                SDL_UnmapGPUTransferBuffer(device_, tb);
                SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(device_);
                SDL_GPUCopyPass* cp = SDL_BeginGPUCopyPass(cmd);
                SDL_GPUTextureTransferInfo src{tb, 0, 1, 1};
                SDL_GPUTextureRegion dst{white_tex_, 0, 0, 0, 0, 0, 1, 1, 1};
                SDL_UploadToGPUTexture(cp, &src, &dst, false);
                SDL_EndGPUCopyPass(cp);
                SDL_SubmitGPUCommandBuffer(cmd);
            }
            SDL_ReleaseGPUTransferBuffer(device_, tb);
        }
    }

    // Upload font atlas RGBA texture
    {
        SDL_GPUTextureCreateInfo tci{};
        tci.type = SDL_GPU_TEXTURETYPE_2D;
        tci.format = SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM;
        tci.usage = SDL_GPU_TEXTUREUSAGE_SAMPLER;
        tci.width = static_cast<Uint32>(font_.width());
        tci.height = static_cast<Uint32>(font_.height());
        tci.layer_count_or_depth = 1;
        tci.num_levels = 1;
        font_tex_ = SDL_CreateGPUTexture(device_, &tci);

        Uint32 bytes = static_cast<Uint32>(font_.rgba_pixels().size());
        SDL_GPUTransferBufferCreateInfo tbci{SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD, bytes, 0};
        SDL_GPUTransferBuffer* tb = SDL_CreateGPUTransferBuffer(device_, &tbci);
        void* mapped = SDL_MapGPUTransferBuffer(device_, tb, false);
        std::memcpy(mapped, font_.rgba_pixels().data(), bytes);
        SDL_UnmapGPUTransferBuffer(device_, tb);

        SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(device_);
        SDL_GPUCopyPass* cp = SDL_BeginGPUCopyPass(cmd);
        SDL_GPUTextureTransferInfo src{tb, 0, static_cast<Uint32>(font_.width()), static_cast<Uint32>(font_.height())};
        SDL_GPUTextureRegion dst{font_tex_, 0, 0, 0, 0, 0, static_cast<Uint32>(font_.width()), static_cast<Uint32>(font_.height()), 1};
        SDL_UploadToGPUTexture(cp, &src, &dst, false);
        SDL_EndGPUCopyPass(cp);
        SDL_SubmitGPUCommandBuffer(cmd);
        SDL_ReleaseGPUTransferBuffer(device_, tb);
    }

    // Upload static 6-vertex billboard quad for smoke
    {
        const float corners[12] = {
            -1.0f, -1.0f,  1.0f, -1.0f,  1.0f,  1.0f,
            -1.0f, -1.0f,  1.0f,  1.0f, -1.0f,  1.0f
        };
        Uint32 cap = 0;
        upload_dynamic_buffer(quad_vbuf_, cap, SDL_GPU_BUFFERUSAGE_VERTEX, corners, sizeof(corners));
    }

    return create_pipelines();
}

void GPURenderer::shutdown() {
    if (!device_) return;
    SDL_WaitForGPUIdle(device_);

    auto rel_mesh = [&](GPUMesh& m) {
        if (m.vbuf) SDL_ReleaseGPUBuffer(device_, m.vbuf);
        if (m.ibuf) SDL_ReleaseGPUBuffer(device_, m.ibuf);
        m = {};
    };
    rel_mesh(floor_mesh_);
    rel_mesh(chamber_mesh_);
    rel_mesh(rake_mesh_);
    rel_mesh(car_mesh_);

    for (SDL_GPUTexture* t : car_textures_) {
        if (t) SDL_ReleaseGPUTexture(device_, t);
    }
    car_textures_.clear();
    car_submeshes_.clear();

    if (quad_vbuf_) SDL_ReleaseGPUBuffer(device_, quad_vbuf_);
    if (smoke_ibuf_) SDL_ReleaseGPUBuffer(device_, smoke_ibuf_);
    if (ui_vbuf_) SDL_ReleaseGPUBuffer(device_, ui_vbuf_);
    if (depth_tex_) SDL_ReleaseGPUTexture(device_, depth_tex_);
    if (depth_copy_tex_) SDL_ReleaseGPUTexture(device_, depth_copy_tex_);
    if (font_tex_) SDL_ReleaseGPUTexture(device_, font_tex_);
    if (white_tex_) SDL_ReleaseGPUTexture(device_, white_tex_);
    if (linear_sampler_) SDL_ReleaseGPUSampler(device_, linear_sampler_);
    if (repeat_sampler_) SDL_ReleaseGPUSampler(device_, repeat_sampler_);
    if (point_sampler_) SDL_ReleaseGPUSampler(device_, point_sampler_);

    if (pso_scene_opaque_) SDL_ReleaseGPUGraphicsPipeline(device_, pso_scene_opaque_);
    if (pso_scene_blend_) SDL_ReleaseGPUGraphicsPipeline(device_, pso_scene_blend_);
    if (pso_scene_reflect_) SDL_ReleaseGPUGraphicsPipeline(device_, pso_scene_reflect_);
    if (pso_scene_wire_) SDL_ReleaseGPUGraphicsPipeline(device_, pso_scene_wire_);
    if (pso_smoke_) SDL_ReleaseGPUGraphicsPipeline(device_, pso_smoke_);
    if (pso_ui_) SDL_ReleaseGPUGraphicsPipeline(device_, pso_ui_);

    SDL_DestroyGPUDevice(device_);
    device_ = nullptr;
}

bool GPURenderer::create_pipelines() {
    SDL_GPUShader* vs_scene = compile_msl_shader(device_, kSceneShaderMSL, "scene_vert", SDL_GPU_SHADERSTAGE_VERTEX, 0, 1);
    SDL_GPUShader* fs_scene = compile_msl_shader(device_, kSceneShaderMSL, "scene_frag", SDL_GPU_SHADERSTAGE_FRAGMENT, 1, 1);
    SDL_GPUShader* vs_smoke = compile_msl_shader(device_, kSmokeShaderMSL, "smoke_vert", SDL_GPU_SHADERSTAGE_VERTEX, 0, 1);
    SDL_GPUShader* fs_smoke = compile_msl_shader(device_, kSmokeShaderMSL, "smoke_frag", SDL_GPU_SHADERSTAGE_FRAGMENT, 1, 1);
    SDL_GPUShader* vs_ui    = compile_msl_shader(device_, kUIShaderMSL,    "ui_vert",    SDL_GPU_SHADERSTAGE_VERTEX, 0, 1);
    SDL_GPUShader* fs_ui    = compile_msl_shader(device_, kUIShaderMSL,    "ui_frag",    SDL_GPU_SHADERSTAGE_FRAGMENT, 1, 0);

    if (!vs_scene || !fs_scene || !vs_smoke || !fs_smoke || !vs_ui || !fs_ui) return false;

    // 1. Scene vertex layout
    SDL_GPUVertexBufferDescription scene_vb_desc{0, sizeof(SceneVertex), SDL_GPU_VERTEXINPUTRATE_VERTEX, 0};
    SDL_GPUVertexAttribute scene_attrs[5] = {
        {0, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3, offsetof(SceneVertex, px)},
        {1, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3, offsetof(SceneVertex, nx)},
        {2, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT4, offsetof(SceneVertex, r)},
        {3, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT4, offsetof(SceneVertex, metallic)},
        {4, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT2, offsetof(SceneVertex, u)}
    };

    SDL_GPUColorTargetBlendState alpha_blend{};
    alpha_blend.enable_blend = true;
    alpha_blend.src_color_blendfactor = SDL_GPU_BLENDFACTOR_SRC_ALPHA;
    alpha_blend.dst_color_blendfactor = SDL_GPU_BLENDFACTOR_ONE_MINUS_SRC_ALPHA;
    alpha_blend.color_blend_op = SDL_GPU_BLENDOP_ADD;
    alpha_blend.src_alpha_blendfactor = SDL_GPU_BLENDFACTOR_ONE;
    alpha_blend.dst_alpha_blendfactor = SDL_GPU_BLENDFACTOR_ONE_MINUS_SRC_ALPHA;
    alpha_blend.alpha_blend_op = SDL_GPU_BLENDOP_ADD;

    SDL_GPUColorTargetDescription ct_opaque{swap_fmt_, {}};
    SDL_GPUColorTargetDescription ct_blend{swap_fmt_, alpha_blend};

    SDL_GPUGraphicsPipelineCreateInfo pci{};
    pci.vertex_shader = vs_scene;
    pci.fragment_shader = fs_scene;
    pci.vertex_input_state = {&scene_vb_desc, 1, scene_attrs, 5};
    pci.primitive_type = SDL_GPU_PRIMITIVETYPE_TRIANGLELIST;
    pci.rasterizer_state.fill_mode = SDL_GPU_FILLMODE_FILL;
    pci.rasterizer_state.cull_mode = SDL_GPU_CULLMODE_NONE; // Clean interior + thin planes
    pci.depth_stencil_state.compare_op = SDL_GPU_COMPAREOP_LESS_OR_EQUAL;
    pci.depth_stencil_state.enable_depth_test = true;
    pci.depth_stencil_state.enable_depth_write = true;
    pci.target_info.num_color_targets = 1;
    pci.target_info.color_target_descriptions = &ct_opaque;
    pci.target_info.has_depth_stencil_target = true;
    pci.target_info.depth_stencil_format = SDL_GPU_TEXTUREFORMAT_D32_FLOAT;
    pso_scene_opaque_ = SDL_CreateGPUGraphicsPipeline(device_, &pci);

    // Reflection pass (same opaque pipeline, cull_mode NONE, rendered prior to floor)
    pso_scene_reflect_ = SDL_CreateGPUGraphicsPipeline(device_, &pci);

    // Floor & turntable pass (blends semi-transparently over planar reflection)
    pci.target_info.color_target_descriptions = &ct_blend;
    pso_scene_blend_ = SDL_CreateGPUGraphicsPipeline(device_, &pci);

    // Wireframe CAD overlay
    pci.rasterizer_state.fill_mode = SDL_GPU_FILLMODE_LINE;
    pci.rasterizer_state.enable_depth_bias = true;
    pci.rasterizer_state.depth_bias_constant_factor = -2.0f;
    pci.rasterizer_state.depth_bias_slope_factor = -1.5f;
    pci.depth_stencil_state.enable_depth_write = false;
    pso_scene_wire_ = SDL_CreateGPUGraphicsPipeline(device_, &pci);

    // 2. Smoke Instanced Volumetric Pipeline
    SDL_GPUVertexBufferDescription smoke_vbs[2] = {
        {0, sizeof(float) * 2, SDL_GPU_VERTEXINPUTRATE_VERTEX, 0},
        {1, sizeof(SmokeInstanceGPU), SDL_GPU_VERTEXINPUTRATE_INSTANCE, 0}
    };
    SDL_GPUVertexAttribute smoke_attrs[4] = {
        {0, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT2, 0},
        {1, 1, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT4, offsetof(SmokeInstanceGPU, px)},
        {2, 1, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT4, offsetof(SmokeInstanceGPU, alpha)},
        {3, 1, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT4, offsetof(SmokeInstanceGPU, seed)}
    };
    SDL_GPUGraphicsPipelineCreateInfo spci{};
    spci.vertex_shader = vs_smoke;
    spci.fragment_shader = fs_smoke;
    spci.vertex_input_state = {smoke_vbs, 2, smoke_attrs, 4};
    spci.primitive_type = SDL_GPU_PRIMITIVETYPE_TRIANGLELIST;
    spci.rasterizer_state.fill_mode = SDL_GPU_FILLMODE_FILL;
    spci.rasterizer_state.cull_mode = SDL_GPU_CULLMODE_NONE;
    spci.depth_stencil_state.compare_op = SDL_GPU_COMPAREOP_LESS_OR_EQUAL;
    spci.depth_stencil_state.enable_depth_test = true;
    spci.depth_stencil_state.enable_depth_write = false;
    spci.target_info.num_color_targets = 1;
    spci.target_info.color_target_descriptions = &ct_blend;
    spci.target_info.has_depth_stencil_target = true;
    spci.target_info.depth_stencil_format = SDL_GPU_TEXTUREFORMAT_D32_FLOAT;
    pso_smoke_ = SDL_CreateGPUGraphicsPipeline(device_, &spci);

    // 3. UI 2D Pipeline
    SDL_GPUVertexBufferDescription ui_vb{0, sizeof(UIVertex), SDL_GPU_VERTEXINPUTRATE_VERTEX, 0};
    SDL_GPUVertexAttribute ui_attrs[5] = {
        {0, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT2, offsetof(UIVertex, x)},
        {1, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT2, offsetof(UIVertex, u)},
        {2, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT4, offsetof(UIVertex, r)},
        {3, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT4, offsetof(UIVertex, rc_x)},
        {4, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT2, offsetof(UIVertex, radius)}
    };
    SDL_GPUGraphicsPipelineCreateInfo upci{};
    upci.vertex_shader = vs_ui;
    upci.fragment_shader = fs_ui;
    upci.vertex_input_state = {&ui_vb, 1, ui_attrs, 5};
    upci.primitive_type = SDL_GPU_PRIMITIVETYPE_TRIANGLELIST;
    upci.rasterizer_state.fill_mode = SDL_GPU_FILLMODE_FILL;
    upci.rasterizer_state.cull_mode = SDL_GPU_CULLMODE_NONE;
    upci.depth_stencil_state.enable_depth_test = false;
    upci.depth_stencil_state.enable_depth_write = false;
    upci.target_info.num_color_targets = 1;
    upci.target_info.color_target_descriptions = &ct_blend;
    upci.target_info.has_depth_stencil_target = false;
    pso_ui_ = SDL_CreateGPUGraphicsPipeline(device_, &upci);

    SDL_ReleaseGPUShader(device_, vs_scene);
    SDL_ReleaseGPUShader(device_, fs_scene);
    SDL_ReleaseGPUShader(device_, vs_smoke);
    SDL_ReleaseGPUShader(device_, fs_smoke);
    SDL_ReleaseGPUShader(device_, vs_ui);
    SDL_ReleaseGPUShader(device_, fs_ui);

    return pso_scene_opaque_ && pso_scene_blend_ && pso_scene_wire_ && pso_smoke_ && pso_ui_;
}

void GPURenderer::ensure_depth_textures(Uint32 w, Uint32 h) {
    if (depth_tex_ && depth_w_ == w && depth_h_ == h) return;
    if (depth_tex_) SDL_ReleaseGPUTexture(device_, depth_tex_);
    if (depth_copy_tex_) SDL_ReleaseGPUTexture(device_, depth_copy_tex_);

    SDL_GPUTextureCreateInfo dci{};
    dci.type = SDL_GPU_TEXTURETYPE_2D;
    dci.format = SDL_GPU_TEXTUREFORMAT_D32_FLOAT;
    dci.usage = SDL_GPU_TEXTUREUSAGE_DEPTH_STENCIL_TARGET;
    dci.width = w;
    dci.height = h;
    dci.layer_count_or_depth = 1;
    dci.num_levels = 1;
    depth_tex_ = SDL_CreateGPUTexture(device_, &dci);

    if (depth_sampling_supported_) {
        dci.usage = SDL_GPU_TEXTUREUSAGE_SAMPLER;
        depth_copy_tex_ = SDL_CreateGPUTexture(device_, &dci);
    } else {
        depth_copy_tex_ = nullptr;
    }
    depth_w_ = w;
    depth_h_ = h;
}

void GPURenderer::upload_dynamic_buffer(
    SDL_GPUBuffer*& buf, std::uint32_t& cap_bytes, SDL_GPUBufferUsageFlags usage, const void* data, std::uint32_t bytes)
{
    if (!device_ || !data || bytes == 0) return;
    if (!buf || bytes > cap_bytes) {
        if (buf) SDL_ReleaseGPUBuffer(device_, buf);
        cap_bytes = std::max(bytes, static_cast<std::uint32_t>(bytes * 1.5f));
        SDL_GPUBufferCreateInfo bci{usage, cap_bytes, 0};
        buf = SDL_CreateGPUBuffer(device_, &bci);
        if (!buf) {
            cap_bytes = 0;
            return;
        }
    }

    SDL_GPUTransferBufferCreateInfo tbci{SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD, bytes, 0};
    SDL_GPUTransferBuffer* tb = SDL_CreateGPUTransferBuffer(device_, &tbci);
    if (!tb) return;
    void* ptr = SDL_MapGPUTransferBuffer(device_, tb, false);
    if (!ptr) {
        SDL_ReleaseGPUTransferBuffer(device_, tb);
        return;
    }
    std::memcpy(ptr, data, bytes);
    SDL_UnmapGPUTransferBuffer(device_, tb);

    SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(device_);
    if (!cmd) {
        SDL_ReleaseGPUTransferBuffer(device_, tb);
        return;
    }
    SDL_GPUCopyPass* cp = SDL_BeginGPUCopyPass(cmd);
    if (cp) {
        SDL_GPUTransferBufferLocation src{tb, 0};
        SDL_GPUBufferRegion dst{buf, 0, bytes};
        SDL_UploadToGPUBuffer(cp, &src, &dst, true);
        SDL_EndGPUCopyPass(cp);
    }
    SDL_SubmitGPUCommandBuffer(cmd);
    SDL_ReleaseGPUTransferBuffer(device_, tb);
}

void GPURenderer::upload_mesh_data(
    GPUMesh& target, const std::vector<SceneVertex>& verts, const std::vector<std::uint32_t>& inds)
{
    target.vertex_count = static_cast<std::uint32_t>(verts.size());
    target.index_count = static_cast<std::uint32_t>(inds.size());
    if (verts.empty() || inds.empty()) return;
    upload_dynamic_buffer(target.vbuf, target.vcap, SDL_GPU_BUFFERUSAGE_VERTEX,
                          verts.data(), static_cast<Uint32>(verts.size() * sizeof(SceneVertex)));
    upload_dynamic_buffer(target.ibuf, target.icap, SDL_GPU_BUFFERUSAGE_INDEX,
                          inds.data(), static_cast<Uint32>(inds.size() * sizeof(std::uint32_t)));
}

void GPURenderer::set_tunnel_geometry(const TunnelGeometry& geom) {
    upload_mesh_data(floor_mesh_, geom.floor_and_turntable_verts, geom.floor_and_turntable_indices);
    upload_mesh_data(chamber_mesh_, geom.chamber_verts, geom.chamber_indices);
    upload_mesh_data(rake_mesh_, geom.rake_verts, geom.rake_indices);
}

void GPURenderer::set_car_mesh(
    const MeshData& mesh, const FlowFieldSnapshot* flow,
    MeshDisplayMode mode, float mesh_scale, float yaw_rad)
{
    if (device_ && !car_textures_.empty()) {
        SDL_WaitForGPUIdle(device_);
        for (SDL_GPUTexture* t : car_textures_) {
            if (t) SDL_ReleaseGPUTexture(device_, t);
        }
        car_textures_.clear();
    }
    car_submeshes_ = mesh.submeshes;

    if (device_ && !mesh.textures.empty()) {
        car_textures_.resize(mesh.textures.size(), nullptr);
        SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(device_);
        std::vector<SDL_GPUTransferBuffer*> temp_tbs;
        SDL_GPUCopyPass* cp = cmd ? SDL_BeginGPUCopyPass(cmd) : nullptr;
        for (std::size_t ti = 0; ti < mesh.textures.size(); ++ti) {
            const TextureImage& img = mesh.textures[ti];
            if (img.width <= 0 || img.height <= 0 || img.rgba.empty() || !cp) continue;
            SDL_GPUTextureCreateInfo tci{};
            tci.type = SDL_GPU_TEXTURETYPE_2D;
            tci.format = SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM;
            tci.usage = SDL_GPU_TEXTUREUSAGE_SAMPLER;
            tci.width = static_cast<Uint32>(img.width);
            tci.height = static_cast<Uint32>(img.height);
            tci.layer_count_or_depth = 1;
            tci.num_levels = 1;
            SDL_GPUTexture* gtex = SDL_CreateGPUTexture(device_, &tci);
            if (!gtex) continue;

            Uint32 bytes = static_cast<Uint32>(img.rgba.size());
            SDL_GPUTransferBufferCreateInfo tbci{SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD, bytes, 0};
            SDL_GPUTransferBuffer* tb = SDL_CreateGPUTransferBuffer(device_, &tbci);
            if (!tb) {
                SDL_ReleaseGPUTexture(device_, gtex);
                continue;
            }
            void* mapped = SDL_MapGPUTransferBuffer(device_, tb, false);
            if (!mapped) {
                SDL_ReleaseGPUTransferBuffer(device_, tb);
                SDL_ReleaseGPUTexture(device_, gtex);
                continue;
            }
            std::memcpy(mapped, img.rgba.data(), bytes);
            SDL_UnmapGPUTransferBuffer(device_, tb);

            SDL_GPUTextureTransferInfo src{tb, 0, static_cast<Uint32>(img.width), static_cast<Uint32>(img.height)};
            SDL_GPUTextureRegion dst{gtex, 0, 0, 0, 0, 0, static_cast<Uint32>(img.width), static_cast<Uint32>(img.height), 1};
            SDL_UploadToGPUTexture(cp, &src, &dst, false);
            car_textures_[ti] = gtex;
            temp_tbs.push_back(tb);
        }
        if (cp) SDL_EndGPUCopyPass(cp);
        if (cmd) SDL_SubmitGPUCommandBuffer(cmd);
        for (SDL_GPUTransferBuffer* tb : temp_tbs) {
            if (tb) SDL_ReleaseGPUTransferBuffer(device_, tb);
        }
    }

    car_cpu_verts_.resize(mesh.positions.size());
    bool has_colors = (mesh.colors.size() == mesh.positions.size());
    bool has_mats = (mesh.mat_params.size() == mesh.positions.size());
    bool has_uvs = (mesh.uvs.size() == mesh.positions.size());
    for (std::size_t i = 0; i < mesh.positions.size(); ++i) {
        Float3 p = mesh.positions[i];
        Float3 n = (i < mesh.normals.size()) ? mesh.normals[i] : Float3{0, 1, 0};
        Float4 col = has_colors ? mesh.colors[i] : Float4{0.52f, 0.55f, 0.59f, 1.0f};
        float metal = has_mats ? mesh.mat_params[i].x : 0.55f;
        float rough = has_mats ? mesh.mat_params[i].y : 0.28f;
        Float2 uv = has_uvs ? mesh.uvs[i] : Float2{0.0f, 0.0f};
        car_cpu_verts_[i] = {
            p.x, p.y, p.z, n.x, n.y, n.z,
            col.x, col.y, col.z, col.w,
            metal, rough, 0.0f, 0.0f, uv.x, uv.y
        };
    }
    if (flow && !flow->ux.empty()) {
        update_car_heatmaps(mesh, *flow, mode, mesh_scale, yaw_rad);
    } else {
        upload_mesh_data(car_mesh_, car_cpu_verts_, mesh.indices);
    }
}

void GPURenderer::update_car_heatmaps(
    const MeshData& mesh, const FlowFieldSnapshot& flow,
    MeshDisplayMode mode, float mesh_scale, float yaw_rad)
{
    if (car_cpu_verts_.size() != mesh.positions.size()) return;
    float cy = std::cos(yaw_rad), sy = std::sin(yaw_rad);

    for (std::size_t i = 0; i < mesh.positions.size(); ++i) {
        Float3 p = mesh.positions[i] * mesh_scale;
        Float3 wp{p.x * cy + p.z * sy, p.y, -p.x * sy + p.z * cy};
        Float3 n = (i < mesh.normals.size()) ? mesh.normals[i] : Float3{0, 1, 0};
        Float3 wn{n.x * cy + n.z * sy, n.y, -n.x * sy + n.z * cy};

        // Offset slightly outward along normal so we sample boundary-layer flow right outside solid cells
        Float3 sample_p = wp + wn * std::max(flow.dx_m * 1.15f, 0.14f);
        Float3 vel;
        float cp = 0.0f, q = 0.0f;
        flow.sample_trilinear(sample_p, vel, cp, q);
        car_cpu_verts_[i].metric_val = (mode == MeshDisplayMode::PressureHeatmap) ? cp : vel.length();
    }
    upload_mesh_data(car_mesh_, car_cpu_verts_, mesh.indices);
}

void GPURenderer::begin_ui(float logical_w, float logical_h, float dpi_scale) {
    ui_verts_.clear();
    ui_logical_w_ = logical_w;
    ui_logical_h_ = logical_h;
    ui_dpi_ = dpi_scale;
}

void GPURenderer::ui_rect(float x, float y, float w, float h, Float4 col, float radius, float border) {
    // Solid white pixel in atlas is at (2/512, 2/512)
    float u = 2.0f / font_.width();
    float v = 2.0f / font_.height();
    float cx = x + 0.5f * w;
    float cy = y + 0.5f * h;
    float hw = 0.5f * w;
    float hh = 0.5f * h;
    float rc_x = (radius > 0.0f || border > 0.0f) ? cx : 0.0f;
    float rc_y = (radius > 0.0f || border > 0.0f) ? cy : 0.0f;
    float rh_w = (radius > 0.0f || border > 0.0f) ? hw : 0.0f;
    float rh_h = (radius > 0.0f || border > 0.0f) ? hh : 0.0f;

    UIVertex v0{x,     y,     u, v, col.x, col.y, col.z, col.w, rc_x, rc_y, rh_w, rh_h, radius, border};
    UIVertex v1{x + w, y,     u, v, col.x, col.y, col.z, col.w, rc_x, rc_y, rh_w, rh_h, radius, border};
    UIVertex v2{x + w, y + h, u, v, col.x, col.y, col.z, col.w, rc_x, rc_y, rh_w, rh_h, radius, border};
    UIVertex v3{x,     y + h, u, v, col.x, col.y, col.z, col.w, rc_x, rc_y, rh_w, rh_h, radius, border};
    ui_verts_.push_back(v0); ui_verts_.push_back(v1); ui_verts_.push_back(v2);
    ui_verts_.push_back(v0); ui_verts_.push_back(v2); ui_verts_.push_back(v3);
}

void GPURenderer::ui_gradient_v(float x, float y, float w, float h, Float4 top_col, Float4 bot_col) {
    float u = 2.0f / font_.width();
    float v = 2.0f / font_.height();
    UIVertex v0{x,     y,     u, v, top_col.x, top_col.y, top_col.z, top_col.w, 0, 0, 0, 0, 0, 0};
    UIVertex v1{x + w, y,     u, v, top_col.x, top_col.y, top_col.z, top_col.w, 0, 0, 0, 0, 0, 0};
    UIVertex v2{x + w, y + h, u, v, bot_col.x, bot_col.y, bot_col.z, bot_col.w, 0, 0, 0, 0, 0, 0};
    UIVertex v3{x,     y + h, u, v, bot_col.x, bot_col.y, bot_col.z, bot_col.w, 0, 0, 0, 0, 0, 0};
    ui_verts_.push_back(v0); ui_verts_.push_back(v1); ui_verts_.push_back(v2);
    ui_verts_.push_back(v0); ui_verts_.push_back(v2); ui_verts_.push_back(v3);
}

float GPURenderer::measure_text(const std::string& text, float pt_size) const {
    float s = pt_size / font_.base_pixel_height();
    return font_.measure_width(text, s);
}

void GPURenderer::ui_text(float x, float y, const std::string& text, float pt_size, Float4 col) {
    float s = pt_size / font_.base_pixel_height();
    float pen_x = x;
    float baseline = y + pt_size * 0.82f;
    for (char c : text) {
        const GlyphInfo& g = font_.glyph(c);
        if (g.w > 0.0f && g.h > 0.0f) {
            float gx = pen_x + g.bearing_x * s;
            float gy = baseline - g.bearing_y * s;
            float gw = g.w * s;
            float gh = g.h * s;
            UIVertex v0{gx,      gy,      g.u0, g.v0, col.x, col.y, col.z, col.w, 0, 0, 0, 0, 0, 0};
            UIVertex v1{gx + gw, gy,      g.u1, g.v0, col.x, col.y, col.z, col.w, 0, 0, 0, 0, 0, 0};
            UIVertex v2{gx + gw, gy + gh, g.u1, g.v1, col.x, col.y, col.z, col.w, 0, 0, 0, 0, 0, 0};
            UIVertex v3{gx,      gy + gh, g.u0, g.v1, col.x, col.y, col.z, col.w, 0, 0, 0, 0, 0, 0};
            ui_verts_.push_back(v0); ui_verts_.push_back(v1); ui_verts_.push_back(v2);
            ui_verts_.push_back(v0); ui_verts_.push_back(v2); ui_verts_.push_back(v3);
        }
        pen_x += g.advance * s;
    }
}

void GPURenderer::render_frame(
    SDL_Window* window,
    const OrbitCamera& cam,
    const RenderOptions& opts,
    const std::vector<SmokeInstanceGPU>& smoke_instances,
    const std::string& capture_png_path)
{
    if (!device_) return;

    // Upload dynamic per-frame buffers before beginning render passes
    if (opts.show_smoke && !smoke_instances.empty()) {
        upload_dynamic_buffer(smoke_ibuf_, smoke_ibuf_cap_, SDL_GPU_BUFFERUSAGE_VERTEX,
                              smoke_instances.data(), static_cast<Uint32>(smoke_instances.size() * sizeof(SmokeInstanceGPU)));
    }
    if (!ui_verts_.empty()) {
        upload_dynamic_buffer(ui_vbuf_, ui_vbuf_cap_, SDL_GPU_BUFFERUSAGE_VERTEX,
                              ui_verts_.data(), static_cast<Uint32>(ui_verts_.size() * sizeof(UIVertex)));
    }

    SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(device_);
    SDL_GPUTexture* swap_tex = nullptr;
    Uint32 sw = 0, sh = 0;
    bool offscreen_capture = !capture_png_path.empty();
    SDL_GPUTexture* target_tex = nullptr;
    SDL_GPUTexture* offscreen_tex = nullptr;

    if (offscreen_capture) {
        sw = static_cast<Uint32>(std::max(1.0f, ui_logical_w_ * ui_dpi_));
        sh = static_cast<Uint32>(std::max(1.0f, ui_logical_h_ * ui_dpi_));
        SDL_GPUTextureCreateInfo otci{};
        otci.type = SDL_GPU_TEXTURETYPE_2D;
        otci.format = swap_fmt_;
        otci.usage = SDL_GPU_TEXTUREUSAGE_COLOR_TARGET | SDL_GPU_TEXTUREUSAGE_SAMPLER;
        otci.width = sw;
        otci.height = sh;
        otci.layer_count_or_depth = 1;
        otci.num_levels = 1;
        offscreen_tex = SDL_CreateGPUTexture(device_, &otci);
        target_tex = offscreen_tex;
    } else {
        if (!SDL_WaitAndAcquireGPUSwapchainTexture(cmd, window, &swap_tex, &sw, &sh) || !swap_tex) {
            SDL_SubmitGPUCommandBuffer(cmd);
            return;
        }
        target_tex = swap_tex;
    }

    ensure_depth_textures(sw, sh);

    // Viewport offset so 3D scene centers nicely to the right of the 265px left sidebar!
    float sidebar_px = 265.0f * ui_dpi_;
    float vp_x = std::min(sidebar_px, static_cast<float>(sw) * 0.35f);
    float vp_w = std::max(100.0f, static_cast<float>(sw) - vp_x);
    float vp_h = static_cast<float>(sh);
    float aspect = vp_w / std::max(vp_h, 1.0f);

    Mat4 view = cam.view_matrix();
    Mat4 proj = cam.proj_matrix(aspect);
    Mat4 vp = proj * view;
    Float3 eye = cam.eye();

    Mat4 car_model = Mat4::rotation_y(opts.turntable_yaw_rad)
                   * Mat4::scale(opts.mesh_scale, opts.mesh_scale, opts.mesh_scale);
    Mat4 reflect_mat = Mat4::scale(1.0f, -1.0f, 1.0f);

    auto draw_mesh = [&](SDL_GPURenderPass* rp, const GPUMesh& m, const Mat4& model_mat, int mode, bool reflect_pass,
                       Float4 tint = {1,1,1,1}, const std::vector<SubMesh>* submeshes = nullptr) {
        if (!m.vbuf || !m.ibuf || m.index_count == 0) return;
        SceneUniformsGPU u{};
        u.mvp = vp * model_mat;
        u.model = model_mat;
        u.cam_pos = {eye.x, eye.y, eye.z, 0.0f};
        float mn_v = (mode == 3) ? -1.5f : 0.0f;
        float mx_v = (mode == 3) ? 1.0f : std::max(opts.wind_speed_ms * 1.45f, 10.0f);
        u.params = {static_cast<float>(mode), reflect_pass ? 1.0f : 0.0f, mn_v, mx_v};
        u.tint_color = tint;

        SDL_GPUBufferBinding vb{m.vbuf, 0};
        SDL_GPUBufferBinding ib{m.ibuf, 0};
        SDL_BindGPUVertexBuffers(rp, 0, &vb, 1);
        SDL_BindGPUIndexBuffer(rp, &ib, SDL_GPU_INDEXELEMENTSIZE_32BIT);

        if (!submeshes || submeshes->empty() || mode == 1 || mode == 2 || mode == 3) {
            SDL_PushGPUVertexUniformData(cmd, 0, &u, sizeof(u));
            SDL_PushGPUFragmentUniformData(cmd, 0, &u, sizeof(u));
            SDL_GPUTextureSamplerBinding tsb{white_tex_ ? white_tex_ : font_tex_, repeat_sampler_ ? repeat_sampler_ : linear_sampler_};
            SDL_BindGPUFragmentSamplers(rp, 0, &tsb, 1);
            SDL_DrawGPUIndexedPrimitives(rp, m.index_count, 1, 0, 0, 0);
        } else {
            SDL_PushGPUVertexUniformData(cmd, 0, &u, sizeof(u));
            for (const auto& sm : *submeshes) {
                if (sm.index_count == 0) continue;
                SDL_GPUTexture* tex = white_tex_;
                if (sm.texture_index >= 0 && static_cast<std::size_t>(sm.texture_index) < car_textures_.size() &&
                    car_textures_[sm.texture_index] != nullptr) {
                    tex = car_textures_[sm.texture_index];
                }
                u.cam_pos.w = sm.alpha_cutout ? 1.0f : 0.0f;
                SDL_PushGPUFragmentUniformData(cmd, 0, &u, sizeof(u));
                SDL_GPUTextureSamplerBinding tsb{tex ? tex : font_tex_, repeat_sampler_ ? repeat_sampler_ : linear_sampler_};
                SDL_BindGPUFragmentSamplers(rp, 0, &tsb, 1);
                SDL_DrawGPUIndexedPrimitives(rp, sm.index_count, 1, sm.index_offset, 0, 0);
            }
        }
    };

    SDL_GPUViewport viewport3d{vp_x, 0.0f, vp_w, vp_h, 0.0f, 1.0f};

    // -------------------------------------------------------------------------
    // Pass 1A: Planar Mirror Reflection across Y = 0 (car, rake, tunnel walls)
    // -------------------------------------------------------------------------
    {
        SDL_GPUColorTargetInfo cti{};
        cti.texture = target_tex;
        cti.clear_color = {0.06f, 0.065f, 0.075f, 1.0f};
        cti.load_op = SDL_GPU_LOADOP_CLEAR;
        cti.store_op = SDL_GPU_STOREOP_STORE;

        SDL_GPUDepthStencilTargetInfo dti{};
        dti.texture = depth_tex_;
        dti.clear_depth = 1.0f;
        dti.load_op = SDL_GPU_LOADOP_CLEAR;
        dti.store_op = SDL_GPU_STOREOP_STORE;

        SDL_GPURenderPass* rp = SDL_BeginGPURenderPass(cmd, &cti, 1, &dti);
        SDL_SetGPUViewport(rp, &viewport3d);
        if (opts.show_floor_reflection) {
            SDL_BindGPUGraphicsPipeline(rp, pso_scene_reflect_);
            draw_mesh(rp, chamber_mesh_, reflect_mat, 0, true, {1, 1, 1, 0.85f});
            if (opts.show_smoke_rake) draw_mesh(rp, rake_mesh_, reflect_mat, 0, true, {1, 1, 1, 0.85f});
            int car_mode = (opts.display_mode == MeshDisplayMode::VelocityHeatmap) ? 2 :
                           (opts.display_mode == MeshDisplayMode::PressureHeatmap ? 3 : 0);
            draw_mesh(rp, car_mesh_, reflect_mat * car_model, car_mode, true, {1, 1, 1, 0.9f}, &car_submeshes_);
        }
        SDL_EndGPURenderPass(rp);
    }

    // -------------------------------------------------------------------------
    // Pass 1B: Floor/Turntable (blended over reflection) + Upright 3D Scene
    // -------------------------------------------------------------------------
    {
        SDL_GPUColorTargetInfo cti{};
        cti.texture = target_tex;
        cti.load_op = SDL_GPU_LOADOP_LOAD;
        cti.store_op = SDL_GPU_STOREOP_STORE;

        SDL_GPUDepthStencilTargetInfo dti{};
        dti.texture = depth_tex_;
        dti.clear_depth = 1.0f;
        dti.load_op = SDL_GPU_LOADOP_CLEAR;
        dti.store_op = SDL_GPU_STOREOP_STORE;

        SDL_GPURenderPass* rp = SDL_BeginGPURenderPass(cmd, &cti, 1, &dti);
        SDL_SetGPUViewport(rp, &viewport3d);

        // Glossy metallic floor & rotating turntable
        SDL_BindGPUGraphicsPipeline(rp, opts.show_floor_reflection ? pso_scene_blend_ : pso_scene_opaque_);
        draw_mesh(rp, floor_mesh_, Mat4::identity(), 0, false, {1, 1, 1, 1});

        // Tunnel chamber, smoke rake, and user .OBJ car mesh
        SDL_BindGPUGraphicsPipeline(rp, pso_scene_opaque_);
        draw_mesh(rp, chamber_mesh_, Mat4::identity(), 0, false, {1, 1, 1, 1});
        if (opts.show_smoke_rake) draw_mesh(rp, rake_mesh_, Mat4::identity(), 0, false, {1, 1, 1, 1});

        int car_mode = (opts.display_mode == MeshDisplayMode::VelocityHeatmap) ? 2 :
                       (opts.display_mode == MeshDisplayMode::PressureHeatmap ? 3 : 0);
        Float4 car_tint = (opts.display_mode == MeshDisplayMode::CADWireframe)
                        ? Float4{0.78f, 0.80f, 0.84f, 1.0f} : Float4{1.0f, 1.0f, 1.0f, 1.0f};
        draw_mesh(rp, car_mesh_, car_model, car_mode, false, car_tint, &car_submeshes_);

        // Optional crisp CAD wireframe overlay
        if (opts.show_wireframe || opts.display_mode == MeshDisplayMode::CADWireframe) {
            SDL_BindGPUGraphicsPipeline(rp, pso_scene_wire_);
            draw_mesh(rp, car_mesh_, car_model, 1, false, {0.10f, 0.12f, 0.15f, 0.72f});
        }

        SDL_EndGPURenderPass(rp);
    }

    // -------------------------------------------------------------------------
    // Copy Depth Buffer -> Smoke Depth Sample Texture (for soft curve wrapping)
    // -------------------------------------------------------------------------
    if (opts.show_smoke && !smoke_instances.empty() && depth_copy_tex_) {
        SDL_GPUCopyPass* cp = SDL_BeginGPUCopyPass(cmd);
        SDL_GPUTextureLocation src{depth_tex_, 0, 0, 0, 0, 0};
        SDL_GPUTextureLocation dst{depth_copy_tex_, 0, 0, 0, 0, 0};
        SDL_CopyGPUTextureToTexture(cp, &src, &dst, sw, sh, 1, false);
        SDL_EndGPUCopyPass(cp);
    }

    // -------------------------------------------------------------------------
    // Pass 2: Volumetric Sorted Smoke Puffs
    // -------------------------------------------------------------------------
    if (opts.show_smoke && !smoke_instances.empty() && smoke_ibuf_ && quad_vbuf_) {
        SDL_GPUColorTargetInfo cti{};
        cti.texture = target_tex;
        cti.load_op = SDL_GPU_LOADOP_LOAD;
        cti.store_op = SDL_GPU_STOREOP_STORE;

        SDL_GPUDepthStencilTargetInfo dti{};
        dti.texture = depth_tex_;
        dti.load_op = SDL_GPU_LOADOP_LOAD;
        dti.store_op = SDL_GPU_STOREOP_DONT_CARE;

        SDL_GPURenderPass* rp = SDL_BeginGPURenderPass(cmd, &cti, 1, &dti);
        SDL_SetGPUViewport(rp, &viewport3d);
        SDL_BindGPUGraphicsPipeline(rp, pso_smoke_);

        Float3 cr = cam.right();
        Float3 cu = cam.up();
        SmokeUniformsGPU su{};
        su.view_proj = vp;
        su.cam_right = {cr.x, cr.y, cr.z, 0.0f};
        su.cam_up = {cu.x, cu.y, cu.z, 0.0f};
        float vp_u0 = vp_x / std::max(static_cast<float>(sw), 1.0f);
        su.proj_params = {0.05f, 80.0f, opts.color_smoke_by_velocity ? 0.65f : 0.0f, vp_u0};

        SDL_PushGPUVertexUniformData(cmd, 0, &su, sizeof(su));
        SDL_PushGPUFragmentUniformData(cmd, 0, &su, sizeof(su));

        SDL_GPUTextureSamplerBinding tsb{depth_copy_tex_ ? depth_copy_tex_ : font_tex_, point_sampler_};
        SDL_BindGPUFragmentSamplers(rp, 0, &tsb, 1);

        SDL_GPUBufferBinding vbs[2] = {{quad_vbuf_, 0}, {smoke_ibuf_, 0}};
        SDL_BindGPUVertexBuffers(rp, 0, vbs, 2);
        SDL_DrawGPUPrimitives(rp, 6, static_cast<Uint32>(smoke_instances.size()), 0, 0);
        SDL_EndGPURenderPass(rp);
    }

    // -------------------------------------------------------------------------
    // Pass 3: High-DPI 2D Sidebar, Colorbars, Telemetry HUD, and Playback Bar
    // -------------------------------------------------------------------------
    if (!ui_verts_.empty() && ui_vbuf_) {
        SDL_GPUColorTargetInfo cti{};
        cti.texture = target_tex;
        cti.load_op = SDL_GPU_LOADOP_LOAD;
        cti.store_op = SDL_GPU_STOREOP_STORE;

        SDL_GPURenderPass* rp = SDL_BeginGPURenderPass(cmd, &cti, 1, nullptr);
        SDL_GPUViewport full_vp{0, 0, static_cast<float>(sw), static_cast<float>(sh), 0.0f, 1.0f};
        SDL_SetGPUViewport(rp, &full_vp);
        SDL_BindGPUGraphicsPipeline(rp, pso_ui_);

        UIUniformsGPU uu{ui_logical_w_, ui_logical_h_, 0, 0};
        SDL_PushGPUVertexUniformData(cmd, 0, &uu, sizeof(uu));

        SDL_GPUTextureSamplerBinding tsb{font_tex_, linear_sampler_};
        SDL_BindGPUFragmentSamplers(rp, 0, &tsb, 1);

        SDL_GPUBufferBinding uvb{ui_vbuf_, 0};
        SDL_BindGPUVertexBuffers(rp, 0, &uvb, 1);
        SDL_DrawGPUPrimitives(rp, static_cast<Uint32>(ui_verts_.size()), 1, 0, 0);
        SDL_EndGPURenderPass(rp);
    }

    if (offscreen_capture && offscreen_tex) {
        Uint32 buf_bytes = sw * sh * 4;
        SDL_GPUTransferBufferCreateInfo tbci{SDL_GPU_TRANSFERBUFFERUSAGE_DOWNLOAD, buf_bytes, 0};
        SDL_GPUTransferBuffer* dl_buf = SDL_CreateGPUTransferBuffer(device_, &tbci);
        SDL_GPUCopyPass* cp = SDL_BeginGPUCopyPass(cmd);
        SDL_GPUTextureRegion src_reg{offscreen_tex, 0, 0, 0, 0, 0, sw, sh, 1};
        SDL_GPUTextureTransferInfo dst_info{dl_buf, 0, sw, sh};
        SDL_DownloadFromGPUTexture(cp, &src_reg, &dst_info);
        SDL_EndGPUCopyPass(cp);

        SDL_GPUFence* fence = SDL_SubmitGPUCommandBufferAndAcquireFence(cmd);
        SDL_WaitForGPUFences(device_, true, &fence, 1);
        SDL_ReleaseGPUFence(device_, fence);

        void* pixels = SDL_MapGPUTransferBuffer(device_, dl_buf, false);
        SDL_PixelFormat pfmt = (swap_fmt_ == SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM)
                             ? SDL_PIXELFORMAT_RGBA32 : SDL_PIXELFORMAT_BGRA32;
        SDL_Surface* surf = SDL_CreateSurfaceFrom(static_cast<int>(sw), static_cast<int>(sh), pfmt, pixels, static_cast<int>(sw * 4));
        if (surf) {
            SDL_SavePNG(surf, capture_png_path.c_str());
            SDL_DestroySurface(surf);
        }
        SDL_UnmapGPUTransferBuffer(device_, dl_buf);
        SDL_ReleaseGPUTransferBuffer(device_, dl_buf);
        SDL_ReleaseGPUTexture(device_, offscreen_tex);
    } else {
        SDL_SubmitGPUCommandBuffer(cmd);
    }
}

} // namespace wt
