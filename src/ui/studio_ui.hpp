#pragma once

#include "render/gpu_renderer.hpp"
#include "solver/smoke_sim.hpp"
#include "solver/wind_solver_interface.hpp"
#include <string>

namespace wt {

struct AppState {
    // Simulation & Playback
    bool sim_running = true;
    bool request_reset = false;
    bool request_step = false;
    bool request_bake = false;
    bool request_import_obj = false;
    bool request_export_data = false;
    int  request_sample_idx = -1; // >=0 triggers preset model load
    int  request_cam_preset = -1;

    // Physics / Wind / Solver Parameters
    float wind_speed_ms = 33.33f;     // 120 km/h
    int   quality_idx = 2;            // 0=Draft, 1=Standard, 2=High, 3=Ultra
    int   grid_preset_idx = 1;        // 0=88x30x36, 1=112x36x44, 2=140x44x52, 3=168x52x60
    int   steps_per_tick = 2;         // 1..6

    // Smoke / Fog Parameters
    SmokeSettings smoke{};

    // Model & Visual Parameters
    MeshDisplayMode display_mode = MeshDisplayMode::CADWireframe;
    float mesh_scale = 1.0f;
    float turntable_yaw_deg = 0.0f;
    bool show_wireframe = true;
    bool show_smoke = true;
    bool show_smoke_rake = true;
    bool show_floor_reflection = true;
    bool color_smoke_by_velocity = false;
    bool show_velocity_legend = true;
    bool show_pressure_legend = true;

    // Live Metrics
    float fps = 60.0f;
    std::string model_name = "Built-in Sports Coupe";
    std::string status_banner;
    float status_timer = 0.0f;
};

struct UIActionFlags {
    bool boundary_dirty = false;
    bool model_dirty = false;
    bool solver_config_dirty = false;
    bool rake_dirty = false;
    bool heatmap_dirty = false;
};

class StudioUI {
public:
    // Handles mouse events; returns true if UI captured the mouse (so 3D camera should ignore it)
    bool handle_mouse_down(float mx, float my, int button, float win_w, float win_h, AppState& st, UIActionFlags& flags);
    bool handle_mouse_move(float mx, float my, float win_w, float win_h, AppState& st, UIActionFlags& flags);
    void handle_mouse_up(UIActionFlags& flags);

    // Emits all sidebar, telemetry HUD, colorbars, and playback bar geometry to GPURenderer
    void draw(GPURenderer& gfx, float win_w, float win_h, const AppState& st, const WindSolverTelemetry& tel, std::size_t active_smoke);

    bool is_capturing_mouse() const { return active_slider_ != -1 || open_dropdown_ != -1; }
    static constexpr float kSidebarWidth = 265.0f;

private:
    struct SliderDef {
        int id;
        const char* label;
        float x, y, w;
        float min_v, max_v;
        float* ptr;
        bool is_int = false;
    };

    void update_slider_from_mouse(float mx, AppState& st, UIActionFlags& flags);

    int active_slider_ = -1;
    int open_dropdown_ = -1; // 0=quality, 1=grid, 2=display
    float hover_x_ = -1.0f, hover_y_ = -1.0f;
    int sample_cycle_ = 0;
    bool pending_boundary_dirty_ = false;
};

} // namespace wt
