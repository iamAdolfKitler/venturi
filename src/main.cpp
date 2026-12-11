#include "core/math_3d.hpp"
#include "core/obj_loader.hpp"
#include "render/gpu_renderer.hpp"
#include "render/tunnel_scene.hpp"
#include "solver/nogravity_solver_adapter.hpp"
#include "solver/boundary_rep.hpp"
#include "solver/smoke_sim.hpp"
#include "ui/studio_ui.hpp"

#include <SDL3/SDL.h>
#include <SDL3/SDL_dialog.h>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace wt;

namespace {

struct GridPreset {
    int nx, ny, nz;
};
constexpr GridPreset kGridPresets[4] = {
    {88, 30, 36},
    {112, 36, 44},
    {140, 44, 52},
    {168, 52, 60}
};

struct DialogPending {
    std::mutex mtx;
    std::string import_path;
    std::string export_path;
};

void SDLCALL on_open_file_dialog(void* userdata, const char* const* filelist, int filter) {
    (void)filter;
    if (!userdata || !filelist || !filelist[0]) return;
    auto* dp = static_cast<DialogPending*>(userdata);
    std::lock_guard<std::mutex> lock(dp->mtx);
    dp->import_path = filelist[0];
}

void SDLCALL on_save_file_dialog(void* userdata, const char* const* filelist, int filter) {
    (void)filter;
    if (!userdata || !filelist || !filelist[0]) return;
    auto* dp = static_cast<DialogPending*>(userdata);
    std::lock_guard<std::mutex> lock(dp->mtx);
    dp->export_path = filelist[0];
}

} // namespace

int main(int argc, char** argv) {
    int smoke_test_frames = 0;
    int cli_cam = 0;
    int cli_mode = -1;
    bool cli_smoke_vel = false;
    float cli_rake_h = -1.0f;
    bool test_reset = false;
    bool test_sliders = false;
    bool trace = false;
    bool no_reflect = false;
    bool no_smoke = false;
    std::string initial_obj_path;
    std::string screenshot_path;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--smoke-test") == 0 && i + 1 < argc) {
            smoke_test_frames = std::stoi(argv[++i]);
        } else if ((std::strcmp(argv[i], "--obj") == 0 || std::strcmp(argv[i], "--model") == 0) && i + 1 < argc) {
            initial_obj_path = argv[++i];
        } else if (std::strcmp(argv[i], "--screenshot") == 0 && i + 1 < argc) {
            screenshot_path = argv[++i];
        } else if (std::strcmp(argv[i], "--cam") == 0 && i + 1 < argc) {
            cli_cam = std::clamp(std::stoi(argv[++i]), 0, 3);
        } else if (std::strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
            cli_mode = std::clamp(std::stoi(argv[++i]), 0, 3);
        } else if (std::strcmp(argv[i], "--smoke-vel") == 0) {
            cli_smoke_vel = true;
        } else if (std::strcmp(argv[i], "--rake-h") == 0 && i + 1 < argc) {
            cli_rake_h = std::clamp(std::stof(argv[++i]), 0.20f, 2.80f);
        } else if (std::strcmp(argv[i], "--test-reset") == 0) {
            test_reset = true;
        } else if (std::strcmp(argv[i], "--test-sliders") == 0) {
            test_sliders = true;
        } else if (std::strcmp(argv[i], "--trace") == 0) {
            trace = true;
        } else if (std::strcmp(argv[i], "--no-reflect") == 0) {
            no_reflect = true;
        } else if (std::strcmp(argv[i], "--no-smoke") == 0) {
            no_smoke = true;
        }
    }

    if (!SDL_Init(SDL_INIT_VIDEO)) {
        std::cerr << "SDL_Init failed: " << SDL_GetError() << "\n";
        return 1;
    }

    SDL_WindowFlags win_flags = SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIGH_PIXEL_DENSITY;
    if (smoke_test_frames > 0) win_flags |= SDL_WINDOW_HIDDEN;

    SDL_Window* window = SDL_CreateWindow("Venturi - 3D Wind Tunnel Simulator", 1440, 860, win_flags);
    if (!window) {
        std::cerr << "SDL_CreateWindow failed: " << SDL_GetError() << "\n";
        SDL_Quit();
        return 1;
    }

    GPURenderer renderer;
    if (!renderer.init(window)) {
        std::cerr << "GPURenderer::init failed\n";
        SDL_DestroyWindow(window);
        SDL_Quit();
        return 1;
    }

    AppState state;
    if (no_reflect) state.show_floor_reflection = false;
    if (no_smoke) state.show_smoke = false;
    if (cli_smoke_vel) state.color_smoke_by_velocity = true;
    if (cli_rake_h > 0.0f) state.smoke.rake_height_m = cli_rake_h;
    StudioUI ui;
    OrbitCamera camera;
    camera.set_preset(cli_cam);

    // Load initial model (.obj / .glb CLI arg or built-in Sports Coupe)
    if (trace) std::cerr << "[trace] loading model...\n" << std::flush;
    MeshData current_mesh;
    if (!initial_obj_path.empty() && load_mesh_file(initial_obj_path, current_mesh)) {
        state.model_name = std::filesystem::path(initial_obj_path).filename().string();
        if (!current_mesh.textures.empty() || !current_mesh.colors.empty()) {
            state.display_mode = MeshDisplayMode::ShadedMetallic;
            state.show_wireframe = false;
        }
    } else {
        current_mesh = create_builtin_sports_coupe();
        state.model_name = "Built-in Sports Coupe";
    }
    if (cli_mode >= 0) {
        state.display_mode = static_cast<MeshDisplayMode>(cli_mode);
        state.show_wireframe = (cli_mode == 0);
    }
    if (trace) std::cerr << "[trace] model loaded: verts=" << current_mesh.positions.size() << " tex=" << current_mesh.textures.size() << " sub=" << current_mesh.submeshes.size() << "\n" << std::flush;

    const Float3 domain_origin{-6.5f, 0.0f, -2.5f};
    const Float3 domain_size{13.0f, 4.2f, 5.0f};

    auto make_solver_cfg = [&]() -> WindSolverConfig {
        WindSolverConfig cfg;
        const auto& gp = kGridPresets[std::clamp(state.grid_preset_idx, 0, 3)];
        cfg.nx = gp.nx;
        cfg.ny = gp.ny;
        cfg.nz = gp.nz;
        cfg.domain_origin = domain_origin;
        cfg.domain_size = domain_size;
        cfg.wind_speed_ms = state.wind_speed_ms;
        cfg.quality = static_cast<SolverQuality>(std::clamp(state.quality_idx, 0, 3));
        cfg.steps_per_tick = state.steps_per_tick;
        cfg.moving_ground = true;
        return cfg;
    };

    // Build initial boundary SDF + voxel grid & feed decoupled IWindTunnelSolver
    std::unique_ptr<IWindTunnelSolver> solver = std::make_unique<NoGravitySolverAdapter>(make_solver_cfg());
    BoundaryVolume boundary = build_boundary_volume(
        current_mesh, state.mesh_scale, state.turntable_yaw_deg * (3.14159265f / 180.0f),
        kGridPresets[state.grid_preset_idx].nx,
        kGridPresets[state.grid_preset_idx].ny,
        kGridPresets[state.grid_preset_idx].nz,
        domain_origin, domain_size);
    solver->set_boundary(boundary);
    // Warm up CFD so frame 1 already shows established pressure & wake flow around the car
    solver->step(180);

    FlowFieldSnapshot front_flow, back_flow;
    solver->copy_snapshot(front_flow);
    WindSolverTelemetry front_tel = solver->telemetry();

    SmokeSimulation smoke_sim;
    smoke_sim.prewarm(front_flow, boundary, state.smoke, 220);

    if (trace) std::cerr << "[trace] uploading tunnel & car to GPU...\n" << std::flush;
    renderer.set_tunnel_geometry(build_industrial_tunnel(
        state.smoke.rake_x_m, state.smoke.rake_height_m, state.smoke.lateral_spread_m,
        state.turntable_yaw_deg * (3.14159265f / 180.0f)));
    renderer.set_car_mesh(current_mesh, &front_flow, state.display_mode,
                          state.mesh_scale, state.turntable_yaw_deg * (3.14159265f / 180.0f));
    if (trace) std::cerr << "[trace] GPU upload done, starting loop\n" << std::flush;

    // Shared synchronization with background CFD solver thread
    std::mutex solver_swap_mtx;
    std::mutex pause_mtx;
    std::condition_variable pause_cv;
    bool solver_pause_req = false;
    bool solver_is_paused = false;

    std::atomic<bool> stop_solver{false};
    std::atomic<bool> solver_running{true};
    std::atomic<int> solver_substeps{state.steps_per_tick};
    std::atomic<int> burst_steps{0};
    std::atomic<std::uint64_t> snapshot_version{0};
    std::uint64_t seen_version = 0;

    // Safely pause the background CFD worker via condition variable before mutating solver state
    auto pause_solver_guard = [&](auto&& fn) {
        {
            std::unique_lock<std::mutex> lk(pause_mtx);
            solver_pause_req = true;
            pause_cv.notify_all();
            pause_cv.wait(lk, [&]() { return solver_is_paused || stop_solver.load(std::memory_order_acquire); });
        }
        fn();
        {
            std::lock_guard<std::mutex> lk(pause_mtx);
            solver_pause_req = false;
        }
        pause_cv.notify_all();
    };

    std::thread solver_thread([&]() {
        while (!stop_solver.load(std::memory_order_acquire)) {
            {
                std::unique_lock<std::mutex> lk(pause_mtx);
                if (solver_pause_req) {
                    solver_is_paused = true;
                    pause_cv.notify_all();
                    pause_cv.wait(lk, [&]() { return !solver_pause_req || stop_solver.load(std::memory_order_acquire); });
                    solver_is_paused = false;
                    if (stop_solver.load(std::memory_order_acquire)) break;
                }
            }

            int burst = burst_steps.exchange(0, std::memory_order_acq_rel);
            bool active = solver_running.load(std::memory_order_acquire);
            if (burst > 0 || active) {
                int steps = (burst > 0) ? burst : solver_substeps.load(std::memory_order_acquire);
                solver->step(steps);
                solver->copy_snapshot(back_flow);
                WindSolverTelemetry tel = solver->telemetry();
                {
                    std::lock_guard<std::mutex> lock(solver_swap_mtx);
                    std::swap(front_flow, back_flow);
                    front_tel = tel;
                }
                snapshot_version.fetch_add(1, std::memory_order_release);
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            } else {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
        }
        {
            std::lock_guard<std::mutex> lk(pause_mtx);
            solver_is_paused = true;
        }
        pause_cv.notify_all();
    });

    DialogPending dialog_pending;
    std::vector<SmokeInstanceGPU> smoke_instances;
    bool mouse_orbiting = false;
    bool mouse_panning = false;
    float last_mx = 0.0f, last_my = 0.0f;

    auto t_prev = std::chrono::steady_clock::now();
    float fps_smooth = 60.0f;
    bool running = true;
    int frame_count = 0;

    while (running) {
        auto t_now = std::chrono::steady_clock::now();
        float frame_dt = std::chrono::duration<float>(t_now - t_prev).count();
        t_prev = t_now;
        frame_dt = std::clamp(frame_dt, 0.001f, 0.05f);
        fps_smooth = 0.92f * fps_smooth + 0.08f * (1.0f / std::max(frame_dt, 1e-4f));
        state.fps = fps_smooth;
        if (state.status_timer > 0.0f) state.status_timer = std::max(0.0f, state.status_timer - frame_dt);

        int win_w_i = 1440, win_h_i = 860;
        SDL_GetWindowSize(window, &win_w_i, &win_h_i);
        int pix_w_i = win_w_i, pix_h_i = win_h_i;
        SDL_GetWindowSizeInPixels(window, &pix_w_i, &pix_h_i);
        float win_w = static_cast<float>(win_w_i);
        float win_h = static_cast<float>(win_h_i);
        float dpi_scale = static_cast<float>(pix_w_i) / std::max(win_w, 1.0f);

        UIActionFlags ui_flags{};
        SDL_Event ev;
        while (SDL_PollEvent(&ev)) {
            if (ev.type == SDL_EVENT_QUIT) {
                running = false;
            } else if (ev.type == SDL_EVENT_MOUSE_BUTTON_DOWN) {
                float mx = ev.button.x, my = ev.button.y;
                last_mx = mx; last_my = my;
                if (!ui.handle_mouse_down(mx, my, ev.button.button, win_w, win_h, state, ui_flags)) {
                    if (mx >= StudioUI::kSidebarWidth) {
                        bool shift = (SDL_GetModState() & SDL_KMOD_SHIFT) != 0;
                        if (ev.button.button == SDL_BUTTON_LEFT && !shift) mouse_orbiting = true;
                        else if (ev.button.button == SDL_BUTTON_RIGHT || ev.button.button == SDL_BUTTON_MIDDLE ||
                                 (ev.button.button == SDL_BUTTON_LEFT && shift)) mouse_panning = true;
                    }
                }
            } else if (ev.type == SDL_EVENT_MOUSE_BUTTON_UP) {
                ui.handle_mouse_up(ui_flags);
                mouse_orbiting = false;
                mouse_panning = false;
            } else if (ev.type == SDL_EVENT_MOUSE_MOTION) {
                float mx = ev.motion.x, my = ev.motion.y;
                float dx = mx - last_mx, dy = my - last_my;
                last_mx = mx; last_my = my;
                if (!ui.handle_mouse_move(mx, my, win_w, win_h, state, ui_flags)) {
                    if (mouse_orbiting) camera.orbit(-dx * 0.0075f, dy * 0.0065f);
                    else if (mouse_panning) camera.pan(dx, dy);
                }
            } else if (ev.type == SDL_EVENT_MOUSE_WHEEL) {
                if (last_mx >= StudioUI::kSidebarWidth) {
                    camera.zoom(ev.wheel.y);
                }
            } else if (ev.type == SDL_EVENT_KEY_DOWN) {
                switch (ev.key.key) {
                    case SDLK_SPACE: state.sim_running = !state.sim_running; break;
                    case SDLK_R: state.request_reset = true; break;
                    case SDLK_W: state.show_wireframe = !state.show_wireframe; break;
                    case SDLK_F: state.show_smoke = !state.show_smoke; break;
                    case SDLK_1: camera.set_preset(0); break;
                    case SDLK_2: camera.set_preset(1); break;
                    case SDLK_3: camera.set_preset(2); break;
                    case SDLK_4: camera.set_preset(3); break;
                    default: break;
                }
            }
        }

        // Process pending native file dialogs
        {
            std::string imp, exp;
            {
                std::lock_guard<std::mutex> lock(dialog_pending.mtx);
                imp.swap(dialog_pending.import_path);
                exp.swap(dialog_pending.export_path);
            }
            if (!imp.empty()) {
                MeshData loaded;
                if (load_mesh_file(imp, loaded)) {
                    current_mesh = std::move(loaded);
                    state.model_name = std::filesystem::path(imp).filename().string();
                    if (!current_mesh.textures.empty() || !current_mesh.colors.empty()) {
                        state.display_mode = MeshDisplayMode::ShadedMetallic;
                        state.show_wireframe = false;
                    }
                    ui_flags.model_dirty = true;
                    ui_flags.boundary_dirty = true;
                    state.status_banner = "Loaded Model: " + state.model_name;
                    state.status_timer = 3.5f;
                } else {
                    state.status_banner = "Failed to parse .OBJ / .GLB file";
                    state.status_timer = 3.5f;
                }
            }
            if (!exp.empty()) {
                std::string vtk_path = exp;
                if (vtk_path.size() < 4 || vtk_path.substr(vtk_path.size() - 4) != ".vtk") vtk_path += ".vtk";
                std::string csv_path = vtk_path.substr(0, vtk_path.size() - 4) + "_telemetry.csv";
                bool ok1 = false, ok2 = false;
                pause_solver_guard([&]() {
                    ok1 = solver->export_vtk(vtk_path);
                    ok2 = solver->export_csv_summary(csv_path);
                });
                state.status_banner = (ok1 && ok2)
                    ? ("Exported VTK & CSV: " + std::filesystem::path(vtk_path).filename().string())
                    : "Export failed";
                state.status_timer = 4.0f;
            }
        }

        // Handle UI actions
        if (state.request_import_obj) {
            state.request_import_obj = false;
            static const SDL_DialogFileFilter filters[3] = {
                {"3D Models (OBJ, GLB)", "obj;glb"},
                {"Wavefront OBJ", "obj"},
                {"glTF Binary", "glb"}
            };
            SDL_ShowOpenFileDialog(on_open_file_dialog, &dialog_pending, window, filters, 3, nullptr, false);
        }
        if (state.request_export_data) {
            state.request_export_data = false;
            static const SDL_DialogFileFilter filters[1] = {{"VTK Flow Field", "vtk"}};
            SDL_ShowSaveFileDialog(on_save_file_dialog, &dialog_pending, window, filters, 1, "wind_tunnel_flow.vtk");
        }
        if (state.request_sample_idx >= 0) {
            int idx = state.request_sample_idx;
            state.request_sample_idx = -1;
            if (idx == 0) {
                current_mesh = create_builtin_sports_coupe();
                state.model_name = "Built-in Sports Coupe";
            } else if (idx == 1) {
                current_mesh = create_builtin_gt_race_car();
                state.model_name = "Built-in GT Wing Car";
            } else {
                MeshData ahmed;
                if (load_obj_mesh("assets/ahmed_body.obj", ahmed) ||
                    load_obj_mesh("wind_tunnel_sim/assets/ahmed_body.obj", ahmed)) {
                    current_mesh = std::move(ahmed);
                    state.model_name = "Ahmed Body (.OBJ)";
                } else {
                    current_mesh = create_builtin_sports_coupe();
                    state.model_name = "Built-in Sports Coupe";
                }
            }
            ui_flags.model_dirty = true;
            ui_flags.boundary_dirty = true;
            state.status_banner = "Model: " + state.model_name;
            state.status_timer = 2.5f;
        }
        if (state.request_cam_preset >= 0) {
            camera.set_preset(state.request_cam_preset);
            state.request_cam_preset = -1;
        }
        if (test_sliders) {
            // Exercise all 10 sliders across [0.15, 0.85, 0.50] with sim_running=true (0..9) and sim_running=false (10..19)
            const float slider_ys[10] = {72.0f, 116.0f, 160.0f, 204.0f, 248.0f, 292.0f, 336.0f, 480.0f, 576.0f, 620.0f};
            if (frame_count < 20) {
                int sidx = frame_count % 10;
                bool sim_on = (frame_count < 10);
                state.sim_running = sim_on;
                float sy = slider_ys[sidx];
                ui.handle_mouse_down(18.0f + 0.15f * 229.0f, sy, 1, win_w, win_h, state, ui_flags);
                ui.handle_mouse_move(18.0f + 0.85f * 229.0f, sy, win_w, win_h, state, ui_flags);
                ui.handle_mouse_move(18.0f + 0.50f * 229.0f, sy, win_w, win_h, state, ui_flags);
                ui.handle_mouse_up(ui_flags);
            } else if (frame_count == 20) {
                // Restore clean defaults after stress sweep
                state.sim_running = true;
                state.wind_speed_ms = 33.33f;
                state.smoke = SmokeSettings{};
                state.steps_per_tick = 2;
                state.mesh_scale = 1.0f;
                state.turntable_yaw_deg = 0.0f;
                ui_flags.solver_config_dirty = true;
                ui_flags.rake_dirty = true;
                ui_flags.boundary_dirty = true;
            }
        }
        if (test_reset && frame_count == 4) {
            state.request_reset = true;
        }
        if (state.request_reset) {
            state.request_reset = false;
            FlowFieldSnapshot reset_flow;
            pause_solver_guard([&]() {
                solver->reset();
                solver->step(40);
                std::lock_guard<std::mutex> lock(solver_swap_mtx);
                solver->copy_snapshot(front_flow);
                front_tel = solver->telemetry();
                reset_flow = front_flow;
            });
            smoke_sim.prewarm(reset_flow, boundary, state.smoke, 45);
            state.status_banner = "Simulation Reset";
            state.status_timer = 2.0f;
        }
        if (state.request_step) {
            state.request_step = false;
            burst_steps.store(state.steps_per_tick, std::memory_order_release);
        }
        if (state.request_bake) {
            state.request_bake = false;
            burst_steps.store(160, std::memory_order_release);
            state.status_banner = "Baking 160 CFD steps...";
            state.status_timer = 2.5f;
        }

        if (ui_flags.rake_dirty) {
            renderer.set_tunnel_geometry(build_industrial_tunnel(
                state.smoke.rake_x_m, state.smoke.rake_height_m, state.smoke.lateral_spread_m,
                state.turntable_yaw_deg * (3.14159265f / 180.0f)));
        }
        if (ui_flags.solver_config_dirty) {
            pause_solver_guard([&]() {
                solver->configure(make_solver_cfg());
            });
        }
        if (ui_flags.boundary_dirty) {
            if (trace) std::cerr << "[trace] frame " << frame_count << " boundary_dirty: build_boundary\n" << std::flush;
            const auto& gp = kGridPresets[std::clamp(state.grid_preset_idx, 0, 3)];
            float yaw_rad = state.turntable_yaw_deg * (3.14159265f / 180.0f);
            FlowFieldSnapshot bnd_flow;
            pause_solver_guard([&]() {
                boundary = build_boundary_volume(current_mesh, state.mesh_scale, yaw_rad,
                                                 gp.nx, gp.ny, gp.nz, domain_origin, domain_size);
                solver->set_boundary(boundary);
                solver->step(45);
                std::lock_guard<std::mutex> lock(solver_swap_mtx);
                solver->copy_snapshot(front_flow);
                front_tel = solver->telemetry();
                bnd_flow = front_flow;
            });
            if (ui_flags.model_dirty) {
                renderer.set_car_mesh(current_mesh, &bnd_flow, state.display_mode, state.mesh_scale, yaw_rad);
            } else if (state.display_mode == MeshDisplayMode::VelocityHeatmap ||
                       state.display_mode == MeshDisplayMode::PressureHeatmap) {
                renderer.update_car_heatmaps(current_mesh, bnd_flow, state.display_mode, state.mesh_scale, yaw_rad);
            }
            if (trace) std::cerr << "[trace] frame " << frame_count << " boundary_dirty: prewarm\n" << std::flush;
            smoke_sim.prewarm(bnd_flow, boundary, state.smoke, 60);
            if (trace) std::cerr << "[trace] frame " << frame_count << " boundary_dirty: done\n" << std::flush;
        } else if (ui_flags.model_dirty) {
            float yaw_rad = state.turntable_yaw_deg * (3.14159265f / 180.0f);
            FlowFieldSnapshot flow_tmp;
            {
                std::lock_guard<std::mutex> lock(solver_swap_mtx);
                flow_tmp = front_flow;
            }
            renderer.set_car_mesh(current_mesh, &flow_tmp, state.display_mode, state.mesh_scale, yaw_rad);
        }

        solver_running.store(state.sim_running, std::memory_order_release);
        solver_substeps.store(state.steps_per_tick, std::memory_order_release);

        // Grab latest CFD flow snapshot + telemetry
        FlowFieldSnapshot flow_copy;
        WindSolverTelemetry tel_copy;
        bool new_snap = false;
        {
            std::uint64_t cur_ver = snapshot_version.load(std::memory_order_acquire);
            std::lock_guard<std::mutex> lock(solver_swap_mtx);
            flow_copy = front_flow;
            tel_copy = front_tel;
            if (cur_ver != seen_version) {
                seen_version = cur_ver;
                new_snap = true;
            }
        }

        if ((new_snap || ui_flags.heatmap_dirty) &&
            (state.display_mode == MeshDisplayMode::VelocityHeatmap || state.display_mode == MeshDisplayMode::PressureHeatmap)) {
            renderer.update_car_heatmaps(
                current_mesh, flow_copy, state.display_mode,
                state.mesh_scale, state.turntable_yaw_deg * (3.14159265f / 180.0f));
        }

        // Advance smoke simulation when active (or on single step)
        if (state.sim_running) {
            smoke_sim.step(frame_dt, flow_copy, boundary, state.smoke);
        }
        if (state.show_smoke) {
            smoke_sim.build_sorted_instances(camera, state.smoke, smoke_instances);
        } else {
            smoke_instances.clear();
        }

        // Build UI & render GPU frame
        renderer.begin_ui(win_w, win_h, dpi_scale);
        ui.draw(renderer, win_w, win_h, state, tel_copy, smoke_sim.active_count());

        RenderOptions ropts;
        ropts.display_mode = state.display_mode;
        ropts.mesh_scale = state.mesh_scale;
        ropts.turntable_yaw_rad = state.turntable_yaw_deg * (3.14159265f / 180.0f);
        ropts.show_wireframe = state.show_wireframe;
        ropts.show_smoke = state.show_smoke;
        ropts.show_smoke_rake = state.show_smoke_rake;
        ropts.show_floor_reflection = state.show_floor_reflection;
        ropts.color_smoke_by_velocity = state.color_smoke_by_velocity;
        ropts.wind_speed_ms = state.wind_speed_ms;
        ropts.sim_time_s = static_cast<float>(tel_copy.sim_time_s);

        std::string cap_now;
        if (!screenshot_path.empty() && ((smoke_test_frames > 0 && frame_count + 1 == smoke_test_frames) || (smoke_test_frames == 0 && frame_count == 2))) {
            cap_now = screenshot_path;
        }
        if (trace) std::cerr << "[trace] frame " << frame_count << " render_frame (" << smoke_instances.size() << " smoke)\n" << std::flush;
        renderer.render_frame(window, camera, ropts, smoke_instances, cap_now);

        ++frame_count;
        if (smoke_test_frames > 0 && frame_count >= smoke_test_frames) {
            std::cout << "Smoke test completed " << frame_count << " GPU frames"
                      << " | Cd=" << tel_copy.cd
                      << " | Cl=" << tel_copy.cl
                      << " | ActiveSmoke=" << smoke_sim.active_count()
                      << " | SolverSteps=" << tel_copy.total_steps << "\n";
            running = false;
        }
    }

    stop_solver.store(true, std::memory_order_release);
    pause_cv.notify_all();
    if (solver_thread.joinable()) solver_thread.join();

    renderer.shutdown();
    SDL_DestroyWindow(window);
    SDL_Quit();
    return 0;
}
