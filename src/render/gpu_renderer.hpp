#pragma once

#include "core/math_3d.hpp"
#include "render/font_atlas.hpp"
#include "render/tunnel_scene.hpp"
#include "solver/boundary_rep.hpp"
#include "solver/smoke_sim.hpp"
#include "solver/wind_solver_interface.hpp"
#include <SDL3/SDL.h>
#include <SDL3/SDL_gpu.h>
#include <cstdint>
#include <string>
#include <vector>

namespace wt {

enum class MeshDisplayMode : int {
    CADWireframe = 0,     // Dark clay/metallic body + crisp wireframe edges (reference style)
    ShadedMetallic = 1,   // Clean metallic engineering finish
    VelocityHeatmap = 2,  // Local air speed mapped onto mesh surface
    PressureHeatmap = 3   // Surface pressure Cp mapped onto mesh surface
};

struct UIVertex {
    float x, y;
    float u, v;
    float r, g, b, a;
    float rc_x, rc_y, rh_w, rh_h; // rounded rect center & half-size (rh_w <= 0 => plain quad/glyph)
    float radius, border_thick;
};

struct RenderOptions {
    MeshDisplayMode display_mode = MeshDisplayMode::CADWireframe;
    float mesh_scale = 1.0f;
    float turntable_yaw_rad = 0.0f;
    bool show_wireframe = true;
    bool show_smoke = true;
    bool show_smoke_rake = true;
    bool show_floor_reflection = true;
    bool color_smoke_by_velocity = false;
    float wind_speed_ms = 33.33f;
    float sim_time_s = 0.0f;
};

class GPURenderer {
public:
    ~GPURenderer();

    bool init(SDL_Window* window);
    void shutdown();

    void set_tunnel_geometry(const TunnelGeometry& geom);
    void set_car_mesh(const MeshData& mesh, const FlowFieldSnapshot* flow = nullptr,
                      MeshDisplayMode mode = MeshDisplayMode::CADWireframe,
                      float mesh_scale = 1.0f, float yaw_rad = 0.0f);
    void update_car_heatmaps(const MeshData& mesh, const FlowFieldSnapshot& flow,
                             MeshDisplayMode mode, float mesh_scale, float yaw_rad);

    // UI drawing helpers (logical coordinates in window points; scaled internally to Retina pixels)
    void begin_ui(float logical_w, float logical_h, float dpi_scale);
    void ui_rect(float x, float y, float w, float h, Float4 col, float radius = 0.0f, float border = 0.0f);
    void ui_gradient_v(float x, float y, float w, float h, Float4 top_col, Float4 bot_col);
    void ui_text(float x, float y, const std::string& text, float pt_size, Float4 col);
    float measure_text(const std::string& text, float pt_size) const;

    void render_frame(
        SDL_Window* window,
        const OrbitCamera& cam,
        const RenderOptions& opts,
        const std::vector<SmokeInstanceGPU>& smoke_instances,
        const std::string& capture_png_path = "");

    const FontAtlas& font() const { return font_; }

private:
    struct GPUMesh {
        SDL_GPUBuffer* vbuf = nullptr;
        SDL_GPUBuffer* ibuf = nullptr;
        std::uint32_t vcap = 0;
        std::uint32_t icap = 0;
        std::uint32_t index_count = 0;
        std::uint32_t vertex_count = 0;
    };

    bool create_pipelines();
    void ensure_depth_textures(Uint32 w, Uint32 h);
    void upload_mesh_data(GPUMesh& target, const std::vector<SceneVertex>& verts, const std::vector<std::uint32_t>& inds);
    void upload_dynamic_buffer(SDL_GPUBuffer*& buf, std::uint32_t& cap_bytes, SDL_GPUBufferUsageFlags usage, const void* data, std::uint32_t bytes);

    SDL_GPUDevice* device_ = nullptr;
    SDL_GPUTextureFormat swap_fmt_ = SDL_GPU_TEXTUREFORMAT_B8G8R8A8_UNORM;

    SDL_GPUGraphicsPipeline* pso_scene_opaque_ = nullptr;
    SDL_GPUGraphicsPipeline* pso_scene_blend_ = nullptr;
    SDL_GPUGraphicsPipeline* pso_scene_reflect_ = nullptr;
    SDL_GPUGraphicsPipeline* pso_scene_wire_ = nullptr;
    SDL_GPUGraphicsPipeline* pso_smoke_ = nullptr;
    SDL_GPUGraphicsPipeline* pso_ui_ = nullptr;

    SDL_GPUTexture* depth_tex_ = nullptr;
    SDL_GPUTexture* depth_copy_tex_ = nullptr;
    Uint32 depth_w_ = 0, depth_h_ = 0;
    bool depth_sampling_supported_ = false;

    SDL_GPUTexture* font_tex_ = nullptr;
    SDL_GPUTexture* white_tex_ = nullptr;
    SDL_GPUSampler* linear_sampler_ = nullptr;
    SDL_GPUSampler* repeat_sampler_ = nullptr;
    SDL_GPUSampler* point_sampler_ = nullptr;

    GPUMesh floor_mesh_;
    GPUMesh chamber_mesh_;
    GPUMesh rake_mesh_;
    GPUMesh car_mesh_;
    std::vector<SceneVertex> car_cpu_verts_;
    std::vector<SDL_GPUTexture*> car_textures_;
    std::vector<SubMesh> car_submeshes_;

    SDL_GPUBuffer* quad_vbuf_ = nullptr;
    SDL_GPUBuffer* smoke_ibuf_ = nullptr;
    std::uint32_t smoke_ibuf_cap_ = 0;

    SDL_GPUBuffer* ui_vbuf_ = nullptr;
    std::uint32_t ui_vbuf_cap_ = 0;

    FontAtlas font_;
    std::vector<UIVertex> ui_verts_;
    float ui_logical_w_ = 1280.0f;
    float ui_logical_h_ = 800.0f;
    float ui_dpi_ = 1.0f;
};

} // namespace wt
