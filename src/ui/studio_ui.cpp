#include "ui/studio_ui.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>

namespace wt {

namespace {

inline bool pt_in(float mx, float my, float x, float y, float w, float h) {
    return mx >= x && mx <= (x + w) && my >= y && my <= (y + h);
}

const char* kQualityNames[4] = {"Draft", "Standard", "High Quality", "Ultra"};
const char* kGridNames[4]    = {"88 x 30 x 36", "112 x 36 x 44", "140 x 44 x 52", "168 x 52 x 60"};
const char* kDisplayNames[4] = {"CAD Wireframe", "Shaded Metal", "Velocity Map", "Pressure Map"};

struct LayoutRects {
    // Sliders y positions inside 265px sidebar
    float sx = 18.0f, sw = 229.0f;
    float y_wind = 52.0f;
    float y_fog = 96.0f;
    float y_flow = 140.0f;
    float y_parts = 184.0f;
    float y_rake_h = 228.0f;
    float y_rake_w = 272.0f;
    float y_rake_x = 316.0f;
    float y_qual = 362.0f;
    float y_grid = 410.0f;
    float y_steps = 460.0f;
    float y_disp = 506.0f;
    float y_scale = 556.0f;
    float y_yaw = 600.0f;
    float y_btn_import = 650.0f;
    float y_btn_sample = 684.0f;
    float y_btn_export = 718.0f;
};

} // namespace

void StudioUI::update_slider_from_mouse(float mx, AppState& st, UIActionFlags& flags) {
    LayoutRects L;
    float t = std::clamp((mx - L.sx) / L.sw, 0.0f, 1.0f);
    switch (active_slider_) {
        case 0:
            st.wind_speed_ms = 5.0f + t * 75.0f;
            flags.solver_config_dirty = true;
            break;
        case 1:
            st.smoke.fog_density = 0.2f + t * 2.2f;
            break;
        case 2:
            st.smoke.flow_rate = 0.2f + t * 2.3f;
            break;
        case 3:
            st.smoke.target_particle_count = static_cast<int>(std::round(4000.0f + t * 72000.0f));
            break;
        case 4:
            st.smoke.rake_height_m = 0.20f + t * 2.60f;
            flags.rake_dirty = true;
            break;
        case 9:
            st.smoke.lateral_spread_m = 0.08f + t * 1.12f;
            flags.rake_dirty = true;
            break;
        case 5:
            st.smoke.rake_x_m = -6.2f + t * 3.3f;
            flags.rake_dirty = true;
            break;
        case 6:
            st.steps_per_tick = 1 + static_cast<int>(std::round(t * 5.0f));
            break;
        case 7:
            st.mesh_scale = 0.55f + t * 0.90f;
            pending_boundary_dirty_ = true;
            break;
        case 8:
            st.turntable_yaw_deg = -180.0f + t * 360.0f;
            pending_boundary_dirty_ = true;
            flags.rake_dirty = true;
            break;
        default: break;
    }
}

bool StudioUI::handle_mouse_down(
    float mx, float my, int button, float win_w, float win_h, AppState& st, UIActionFlags& flags)
{
    if (button != 1) return mx < kSidebarWidth;
    LayoutRects L;

    // 1. Check open dropdown popup first
    if (open_dropdown_ >= 0) {
        float dy = (open_dropdown_ == 0) ? (L.y_qual + 28) : (open_dropdown_ == 1 ? (L.y_grid + 28) : (L.y_disp + 28));
        if (pt_in(mx, my, L.sx, dy, L.sw, 4 * 26.0f)) {
            int item = static_cast<int>((my - dy) / 26.0f);
            item = std::clamp(item, 0, 3);
            if (open_dropdown_ == 0) {
                st.quality_idx = item;
                flags.solver_config_dirty = true;
            } else if (open_dropdown_ == 1) {
                st.grid_preset_idx = item;
                flags.boundary_dirty = true;
                flags.solver_config_dirty = true;
            } else {
                st.display_mode = static_cast<MeshDisplayMode>(item);
                st.show_wireframe = (item == 0);
                flags.heatmap_dirty = true;
            }
            open_dropdown_ = -1;
            return true;
        }
        open_dropdown_ = -1;
        return true;
    }

    // 2. Sidebar interactions
    if (mx < kSidebarWidth) {
        struct SCheck { int id; float y; } sliders[] = {
            {0, L.y_wind}, {1, L.y_fog}, {2, L.y_flow}, {3, L.y_parts},
            {4, L.y_rake_h}, {9, L.y_rake_w}, {5, L.y_rake_x}, {6, L.y_steps}, {7, L.y_scale}, {8, L.y_yaw}
        };
        for (const auto& s : sliders) {
            if (pt_in(mx, my, L.sx - 6, s.y + 12, L.sw + 12, 24)) {
                active_slider_ = s.id;
                update_slider_from_mouse(mx, st, flags);
                return true;
            }
        }
        if (pt_in(mx, my, L.sx, L.y_qual + 14, L.sw, 26)) { open_dropdown_ = 0; return true; }
        if (pt_in(mx, my, L.sx, L.y_grid + 14, L.sw, 26)) { open_dropdown_ = 1; return true; }
        if (pt_in(mx, my, L.sx, L.y_disp + 14, L.sw, 26)) { open_dropdown_ = 2; return true; }

        if (pt_in(mx, my, L.sx, L.y_btn_import, L.sw, 28)) { st.request_import_obj = true; return true; }
        if (pt_in(mx, my, L.sx, L.y_btn_sample, L.sw, 28)) {
            sample_cycle_ = (sample_cycle_ + 1) % 3;
            st.request_sample_idx = sample_cycle_;
            return true;
        }
        if (pt_in(mx, my, L.sx, L.y_btn_export, L.sw, 28)) { st.request_export_data = true; return true; }
        return true;
    }

    // 3. Right colorbar toggle buttons
    float vp_right = win_w - 18.0f;
    if (pt_in(mx, my, vp_right - 64.0f, 16.0f, 64.0f, 22.0f)) {
        st.color_smoke_by_velocity = !st.color_smoke_by_velocity;
        if (st.display_mode != MeshDisplayMode::VelocityHeatmap) {
            st.display_mode = MeshDisplayMode::VelocityHeatmap;
        } else {
            st.display_mode = st.show_wireframe ? MeshDisplayMode::CADWireframe : MeshDisplayMode::ShadedMetallic;
        }
        flags.heatmap_dirty = true;
        return true;
    }
    if (pt_in(mx, my, vp_right - 64.0f, win_h - 244.0f, 64.0f, 22.0f)) {
        if (st.display_mode != MeshDisplayMode::PressureHeatmap) {
            st.display_mode = MeshDisplayMode::PressureHeatmap;
        } else {
            st.display_mode = st.show_wireframe ? MeshDisplayMode::CADWireframe : MeshDisplayMode::ShadedMetallic;
        }
        flags.heatmap_dirty = true;
        return true;
    }

    // 4. Bottom playback & camera bar
    float vp_cx = kSidebarWidth + 0.5f * (win_w - kSidebarWidth);
    float bar_y = win_h - 52.0f;

    // Camera presets (left side of viewport bottom)
    float cam_x = kSidebarWidth + 16.0f;
    for (int i = 0; i < 4; ++i) {
        if (pt_in(mx, my, cam_x + i * 52.0f, bar_y, 46.0f, 32.0f)) {
            st.request_cam_preset = i;
            return true;
        }
    }

    // Center playback pill (344px wide)
    float pb_x = vp_cx - 172.0f;
    if (pt_in(mx, my, pb_x, bar_y - 2.0f, 344.0f, 36.0f)) {
        if (pt_in(mx, my, pb_x + 6, bar_y + 2, 118, 28))   { st.sim_running = !st.sim_running; return true; }
        if (pt_in(mx, my, pb_x + 130, bar_y + 2, 62, 28))  { st.request_reset = true; return true; }
        if (pt_in(mx, my, pb_x + 198, bar_y + 2, 58, 28))  { st.request_step = true; return true; }
        if (pt_in(mx, my, pb_x + 262, bar_y + 2, 76, 28))  { st.request_bake = true; return true; }
        return true;
    }

    // Bottom right quick toggles
    float rt_x = win_w - 282.0f;
    if (pt_in(mx, my, rt_x, bar_y, 266.0f, 32.0f)) {
        if (pt_in(mx, my, rt_x, bar_y, 62, 32))       { st.show_wireframe = !st.show_wireframe; return true; }
        if (pt_in(mx, my, rt_x + 68, bar_y, 62, 32))  { st.show_smoke = !st.show_smoke; return true; }
        if (pt_in(mx, my, rt_x + 136, bar_y, 62, 32)) { st.show_smoke_rake = !st.show_smoke_rake; return true; }
        if (pt_in(mx, my, rt_x + 204, bar_y, 62, 32)) { st.show_floor_reflection = !st.show_floor_reflection; return true; }
        return true;
    }

    return false;
}

bool StudioUI::handle_mouse_move(float mx, float my, float win_w, float win_h, AppState& st, UIActionFlags& flags) {
    hover_x_ = mx;
    hover_y_ = my;
    (void)win_w;
    (void)win_h;
    if (active_slider_ != -1) {
        update_slider_from_mouse(mx, st, flags);
        return true;
    }
    return false;
}

void StudioUI::handle_mouse_up(UIActionFlags& flags) {
    active_slider_ = -1;
    if (pending_boundary_dirty_) {
        pending_boundary_dirty_ = false;
        flags.boundary_dirty = true;
    }
}

void StudioUI::draw(
    GPURenderer& gfx, float win_w, float win_h, const AppState& st,
    const WindSolverTelemetry& tel, std::size_t active_smoke)
{
    LayoutRects L;
    const Float4 panel_bg{0.11f, 0.12f, 0.14f, 0.96f};
    const Float4 panel_border{0.22f, 0.24f, 0.28f, 1.0f};
    const Float4 text_hi{0.94f, 0.95f, 0.97f, 1.0f};
    const Float4 text_dim{0.65f, 0.68f, 0.74f, 1.0f};
    const Float4 accent{0.22f, 0.52f, 0.96f, 1.0f};
    const Float4 track_bg{0.20f, 0.22f, 0.26f, 1.0f};
    const Float4 btn_bg{0.19f, 0.21f, 0.24f, 1.0f};
    const Float4 btn_hover{0.25f, 0.28f, 0.32f, 1.0f};

    // =========================================================================
    // 1. Left Control Sidebar (265px)
    // =========================================================================
    gfx.ui_rect(0.0f, 0.0f, kSidebarWidth, win_h, panel_bg);
    gfx.ui_rect(kSidebarWidth - 1.0f, 0.0f, 1.0f, win_h, panel_border);
    gfx.ui_text(L.sx, 16.0f, "Controls", 16.0f, text_hi);
    gfx.ui_rect(L.sx, 40.0f, L.sw, 1.0f, panel_border);

    auto draw_slider = [&](float y, const char* label, const std::string& val_str, float norm_t) {
        norm_t = std::clamp(norm_t, 0.0f, 1.0f);
        gfx.ui_text(L.sx, y, label, 12.0f, text_dim);
        float vw = gfx.measure_text(val_str, 12.0f);
        gfx.ui_text(L.sx + L.sw - vw, y, val_str, 12.0f, text_hi);

        float ty = y + 20.0f;
        gfx.ui_rect(L.sx, ty, L.sw, 5.0f, track_bg, 2.5f);
        gfx.ui_rect(L.sx, ty, std::max(5.0f, L.sw * norm_t), 5.0f, accent, 2.5f);
        float kx = L.sx + L.sw * norm_t - 7.0f;
        gfx.ui_rect(kx, ty - 4.5f, 14.0f, 14.0f, {0.95f, 0.96f, 0.98f, 1.0f}, 7.0f);
    };

    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.1f m/s", st.wind_speed_ms);
    draw_slider(L.y_wind, "Wind Speed (m/s)", buf, (st.wind_speed_ms - 5.0f) / 75.0f);

    std::snprintf(buf, sizeof(buf), "%.2f", st.smoke.fog_density);
    draw_slider(L.y_fog, "Fog Density", buf, (st.smoke.fog_density - 0.2f) / 2.2f);

    std::snprintf(buf, sizeof(buf), "%.2f", st.smoke.flow_rate);
    draw_slider(L.y_flow, "Flow Rate", buf, (st.smoke.flow_rate - 0.2f) / 2.3f);

    std::snprintf(buf, sizeof(buf), "%dk", st.smoke.target_particle_count / 1000);
    draw_slider(L.y_parts, "Particle Count", buf, (st.smoke.target_particle_count - 4000.0f) / 72000.0f);

    std::snprintf(buf, sizeof(buf), "%.2f m", st.smoke.rake_height_m);
    draw_slider(L.y_rake_h, "Rake Height", buf, (st.smoke.rake_height_m - 0.20f) / 2.60f);

    std::snprintf(buf, sizeof(buf), "%.2f m", st.smoke.lateral_spread_m * 2.0f);
    draw_slider(L.y_rake_w, "Emitter Width", buf, (st.smoke.lateral_spread_m - 0.08f) / 1.12f);

    std::snprintf(buf, sizeof(buf), "%.2f m", st.smoke.rake_x_m);
    draw_slider(L.y_rake_x, "Emitter Position", buf, (st.smoke.rake_x_m + 6.2f) / 3.3f);

    auto draw_dropdown = [&](float y, const char* label, const char* val) {
        gfx.ui_text(L.sx, y - 2.0f, label, 11.5f, text_dim);
        bool hov = pt_in(hover_x_, hover_y_, L.sx, y + 14.0f, L.sw, 26.0f);
        gfx.ui_rect(L.sx, y + 14.0f, L.sw, 26.0f, hov ? btn_hover : btn_bg, 6.0f);
        gfx.ui_rect(L.sx, y + 14.0f, L.sw, 26.0f, panel_border, 6.0f, 1.0f);
        gfx.ui_text(L.sx + 10.0f, y + 20.0f, val, 12.0f, text_hi);
        gfx.ui_text(L.sx + L.sw - 18.0f, y + 20.0f, "v", 11.0f, text_dim);
    };

    draw_dropdown(L.y_qual, "Solver Quality", kQualityNames[std::clamp(st.quality_idx, 0, 3)]);
    draw_dropdown(L.y_grid, "Grid Resolution", kGridNames[std::clamp(st.grid_preset_idx, 0, 3)]);

    std::snprintf(buf, sizeof(buf), "%d / tick", st.steps_per_tick);
    draw_slider(L.y_steps, "Time Steps", buf, static_cast<float>(st.steps_per_tick - 1) / 5.0f);

    draw_dropdown(L.y_disp, "Model Display", kDisplayNames[static_cast<int>(st.display_mode)]);

    std::snprintf(buf, sizeof(buf), "%.2fx", st.mesh_scale);
    draw_slider(L.y_scale, "Mesh Scale", buf, (st.mesh_scale - 0.55f) / 0.90f);

    std::snprintf(buf, sizeof(buf), "%.0f deg", st.turntable_yaw_deg);
    draw_slider(L.y_yaw, "Turntable Angle", buf, (st.turntable_yaw_deg + 180.0f) / 360.0f);

    auto draw_button = [&](float y, const char* title, bool primary = false) {
        bool hov = pt_in(hover_x_, hover_y_, L.sx, y, L.sw, 28.0f);
        Float4 bg = primary ? (hov ? Float4{0.28f, 0.58f, 1.0f, 1.0f} : accent) : (hov ? btn_hover : btn_bg);
        gfx.ui_rect(L.sx, y, L.sw, 28.0f, bg, 6.0f);
        if (!primary) gfx.ui_rect(L.sx, y, L.sw, 28.0f, panel_border, 6.0f, 1.0f);
        float tw = gfx.measure_text(title, 12.5f);
        gfx.ui_text(L.sx + 0.5f * (L.sw - tw), y + 7.5f, title, 12.5f, text_hi);
    };

    draw_button(L.y_btn_import, "Import .OBJ / .GLB", true);
    draw_button(L.y_btn_sample, "Cycle Sample Car");
    draw_button(L.y_btn_export, "Export Simulation Data");

    // =========================================================================
    // 2. Top-Left Frosted Telemetry HUD Overlay
    // =========================================================================
    float hud_x = kSidebarWidth + 16.0f;
    float hud_y = 14.0f;
    float hud_w = 282.0f;
    float hud_h = 126.0f;
    gfx.ui_rect(hud_x, hud_y, hud_w, hud_h, {0.07f, 0.08f, 0.10f, 0.72f}, 8.0f);
    gfx.ui_rect(hud_x, hud_y, hud_w, hud_h, {0.32f, 0.35f, 0.40f, 0.65f}, 8.0f, 1.0f);

    std::snprintf(buf, sizeof(buf), "FPS: %.0f  |  Puffs: %zu", st.fps, active_smoke);
    gfx.ui_text(hud_x + 12.0f, hud_y + 10.0f, buf, 12.5f, text_hi);

    std::snprintf(buf, sizeof(buf), "Drag Coeff (Cd): %.3f  (%.0f N)", tel.cd, tel.drag_n);
    gfx.ui_text(hud_x + 12.0f, hud_y + 32.0f, buf, 12.5f, text_hi);

    std::snprintf(buf, sizeof(buf), "Lift Coeff (Cl): %.3f  (%.0f N)", tel.cl, tel.lift_n);
    gfx.ui_text(hud_x + 12.0f, hud_y + 52.0f, buf, 12.5f, text_hi);

    std::snprintf(buf, sizeof(buf), "Air Velocity: %.0f km/h (%.1f m/s)", st.wind_speed_ms * 3.6f, st.wind_speed_ms);
    gfx.ui_text(hud_x + 12.0f, hud_y + 72.0f, buf, 12.5f, text_hi);

    std::snprintf(buf, sizeof(buf), "Re: %.2e  |  Steps: %llu", tel.reynolds_number, static_cast<unsigned long long>(tel.total_steps));
    gfx.ui_text(hud_x + 12.0f, hud_y + 94.0f, buf, 11.0f, text_dim);

    // =========================================================================
    // 3. Right-Side Velocity & Pressure Color Scale Legends
    // =========================================================================
    auto draw_colorbar = [&](float top_y, const char* title, float v_max, float v_min, bool active_toggle) {
        float card_x = win_w - 88.0f;
        float card_w = 74.0f;
        float card_h = 186.0f;
        gfx.ui_rect(card_x, top_y, card_w, card_h, {0.07f, 0.08f, 0.10f, 0.72f}, 8.0f);
        gfx.ui_rect(card_x, top_y, card_w, card_h, {0.32f, 0.35f, 0.40f, 0.65f}, 8.0f, 1.0f);
        gfx.ui_text(card_x + 8.0f, top_y + 6.0f, title, 11.0f, text_hi);

        // Toggle pill
        gfx.ui_rect(card_x + 8.0f, top_y + 24.0f, 58.0f, 16.0f, active_toggle ? accent : btn_bg, 4.0f);
        gfx.ui_text(card_x + 17.0f, top_y + 26.5f, active_toggle ? "Active" : "Toggle", 10.0f, text_hi);

        float bar_x = card_x + 10.0f;
        float bar_y = top_y + 46.0f;
        float bar_w = 14.0f;
        float bar_h = 128.0f;

        // 4-band Turbo gradient (red -> yellow -> green -> cyan -> blue)
        Float4 c_top{0.96f, 0.18f, 0.10f, 1.0f};
        Float4 c_hi {0.98f, 0.82f, 0.12f, 1.0f};
        Float4 c_mid{0.18f, 0.88f, 0.36f, 1.0f};
        Float4 c_lo {0.10f, 0.62f, 0.96f, 1.0f};
        Float4 c_bot{0.08f, 0.16f, 0.78f, 1.0f};
        float seg_h = bar_h * 0.25f;
        gfx.ui_gradient_v(bar_x, bar_y + 0 * seg_h, bar_w, seg_h, c_top, c_hi);
        gfx.ui_gradient_v(bar_x, bar_y + 1 * seg_h, bar_w, seg_h, c_hi,  c_mid);
        gfx.ui_gradient_v(bar_x, bar_y + 2 * seg_h, bar_w, seg_h, c_mid, c_lo);
        gfx.ui_gradient_v(bar_x, bar_y + 3 * seg_h, bar_w, seg_h, c_lo,  c_bot);

        for (int k = 0; k <= 4; ++k) {
            float frac = static_cast<float>(k) / 4.0f;
            float val = v_max + (v_min - v_max) * frac;
            std::snprintf(buf, sizeof(buf), "%.1f", val);
            gfx.ui_text(bar_x + 19.0f, bar_y + frac * (bar_h - 10.0f), buf, 10.0f, text_hi);
        }
    };

    draw_colorbar(14.0f, "Vel (m/s)", st.wind_speed_ms * 1.45f, 0.0f,
                  st.display_mode == MeshDisplayMode::VelocityHeatmap || st.color_smoke_by_velocity);
    draw_colorbar(win_h - 246.0f, "Press Cp", 1.0f, -1.5f,
                  st.display_mode == MeshDisplayMode::PressureHeatmap);

    // =========================================================================
    // 4. Bottom Camera, Playback & Toggle Bar
    // =========================================================================
    float bar_y = win_h - 52.0f;
    float vp_cx = kSidebarWidth + 0.5f * (win_w - kSidebarWidth);

    auto draw_pill_btn = [&](float x, float y, float w, float h, const char* lbl, bool active) {
        bool hov = pt_in(hover_x_, hover_y_, x, y, w, h);
        Float4 bg = active ? accent : (hov ? btn_hover : Float4{0.10f, 0.11f, 0.14f, 0.82f});
        gfx.ui_rect(x, y, w, h, bg, 6.0f);
        gfx.ui_rect(x, y, w, h, {0.32f, 0.35f, 0.40f, 0.65f}, 6.0f, 1.0f);
        float tw = gfx.measure_text(lbl, 11.5f);
        gfx.ui_text(x + 0.5f * (w - tw), y + 0.5f * (h - 11.5f), lbl, 11.5f, text_hi);
    };

    // Camera presets
    const char* cam_labels[4] = {"3/4", "Side", "Top", "Front"};
    float cam_x = kSidebarWidth + 16.0f;
    for (int i = 0; i < 4; ++i) {
        draw_pill_btn(cam_x + i * 52.0f, bar_y, 46.0f, 32.0f, cam_labels[i], false);
    }

    // Center playback pill
    float pb_x = vp_cx - 172.0f;
    gfx.ui_rect(pb_x, bar_y - 2.0f, 344.0f, 36.0f, {0.08f, 0.09f, 0.11f, 0.85f}, 8.0f);
    gfx.ui_rect(pb_x, bar_y - 2.0f, 344.0f, 36.0f, {0.32f, 0.35f, 0.40f, 0.70f}, 8.0f, 1.0f);
    draw_pill_btn(pb_x + 6.0f,   bar_y + 2.0f, 118.0f, 28.0f, st.sim_running ? "Simulate: ON" : "Paused", st.sim_running);
    draw_pill_btn(pb_x + 130.0f, bar_y + 2.0f, 62.0f,  28.0f, "Reset", false);
    draw_pill_btn(pb_x + 198.0f, bar_y + 2.0f, 58.0f,  28.0f, "Step", false);
    draw_pill_btn(pb_x + 262.0f, bar_y + 2.0f, 76.0f,  28.0f, "Bake Flow", false);

    // Bottom right quick display toggles
    float rt_x = win_w - 282.0f;
    draw_pill_btn(rt_x,        bar_y, 62.0f, 32.0f, "Wire", st.show_wireframe);
    draw_pill_btn(rt_x + 68.0f,  bar_y, 62.0f, 32.0f, "Fog", st.show_smoke);
    draw_pill_btn(rt_x + 136.0f, bar_y, 62.0f, 32.0f, "Rake", st.show_smoke_rake);
    draw_pill_btn(rt_x + 204.0f, bar_y, 62.0f, 32.0f, "Reflect", st.show_floor_reflection);

    // =========================================================================
    // 5. Open Dropdown Popup (drawn on top of sidebar)
    // =========================================================================
    if (open_dropdown_ >= 0) {
        float dy = (open_dropdown_ == 0) ? (L.y_qual + 28.0f)
                 : (open_dropdown_ == 1 ? (L.y_grid + 28.0f) : (L.y_disp + 28.0f));
        const char** names = (open_dropdown_ == 0) ? kQualityNames
                           : (open_dropdown_ == 1 ? kGridNames : kDisplayNames);
        int cur_sel = (open_dropdown_ == 0) ? st.quality_idx
                    : (open_dropdown_ == 1 ? st.grid_preset_idx : static_cast<int>(st.display_mode));
        gfx.ui_rect(L.sx, dy, L.sw, 4 * 26.0f, {0.15f, 0.16f, 0.19f, 0.99f}, 6.0f);
        gfx.ui_rect(L.sx, dy, L.sw, 4 * 26.0f, panel_border, 6.0f, 1.0f);
        for (int i = 0; i < 4; ++i) {
            float iy = dy + i * 26.0f;
            bool hov = pt_in(hover_x_, hover_y_, L.sx, iy, L.sw, 26.0f);
            if (i == cur_sel || hov) {
                gfx.ui_rect(L.sx + 2.0f, iy + 2.0f, L.sw - 4.0f, 22.0f,
                            (i == cur_sel) ? accent : btn_hover, 4.0f);
            }
            gfx.ui_text(L.sx + 10.0f, iy + 6.0f, names[i], 12.0f, text_hi);
        }
    }

    // Status Toast Banner
    if (st.status_timer > 0.0f && !st.status_banner.empty()) {
        float tw = gfx.measure_text(st.status_banner, 12.5f) + 28.0f;
        float tx = vp_cx - 0.5f * tw;
        gfx.ui_rect(tx, 16.0f, tw, 30.0f, {0.10f, 0.12f, 0.16f, 0.88f}, 7.0f);
        gfx.ui_rect(tx, 16.0f, tw, 30.0f, accent, 7.0f, 1.0f);
        gfx.ui_text(tx + 14.0f, 23.0f, st.status_banner, 12.5f, text_hi);
    }
}

} // namespace wt
