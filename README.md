# Venturi — 3D Wind Tunnel Simulator

An interactive, GPU-accelerated **3D Wind Tunnel Simulator** built on top of the **[NoGravity](https://github.com/iamAdolfKitler/nogravity) (`libnogravity`)** physics engine, targeting **macOS (Apple Silicon / Metal)** first with a portable **SDL3 (`SDL_gpu`)** architecture ready for **Windows (Vulkan / Direct3D 12)**.

## Screenshots

| Model / Angle | Preview |
|---|---|
| **Ferrari SF90 Stradale — 3/4 Shaded + Volumetric Fog** | ![Ferrari SF90 3/4 View](docs/screenshots/sf90_hero.png) |
| **Ferrari SF90 Stradale — Side Velocity Field & Streamlines** | ![Ferrari SF90 Side Velocity](docs/screenshots/sf90_side_vel.png) |
| **McLaren F1 — 3/4 Shaded + Volumetric Fog** | ![McLaren F1 3/4 View](docs/screenshots/f1_hero.png) |
| **McLaren F1 — Side Profile Aerodynamics** | ![McLaren F1 Side View](docs/screenshots/f1_side.png) |
| **McLaren F1 — Top View Surface Pressure ($C_p$)** | ![McLaren F1 Top Pressure](docs/screenshots/f1_top_pressure.png) |

---

## Tech Stack Recommendation & Rationale

| Layer | Choice | Why it fits macOS (Apple Silicon) & Windows |
|---|---|---|
| **GPU / Rendering RHI** | **SDL3 GPU (`SDL_gpu`)** with **MSL** (macOS) / **SPIR-V Vulkan or DXIL** (Windows) | Native **Metal** execution on Apple Silicon with zero MoltenVK overhead, while the exact same C++ render passes (`SDL_BeginGPURenderPass`, instanced volumetric puffs, depth copies) compile straight onto **Vulkan / D3D12** on Windows. *(Alternative: WebGPU / `wgpu-native` + Dear ImGui).* |
| **Windowing & Native OS Dialogs** | **SDL3 (`SDL_Window`, `SDL_dialog.h`)** | High-DPI Retina scaling + native macOS `NSOpenPanel` / `NSSavePanel` and Windows `IFileOpenDialog` / `IFileSaveDialog` without writing platform-specific Objective-C/Win32 boilerplate. |
| **UI & Typography** | **Custom GPU-retained SDF UI + FreeType2 (`SFNS.ttf` / `segoeui.ttf`)** *(or Dear ImGui docking)* | Zero external UI framework lock-in; crisp Retina-scaled macOS dark sliders, dropdowns, frosted telemetry HUD, colorbars, and playback bar rendered directly inside the unified GPU pass. |
| **CFD / Multiphysics Core** | **NoGravity (`LBM3D` D3Q19 + Smagorinsky LES)** via **`IWindTunnelSolver`** | Decoupled background solver thread with double-buffered `FlowFieldSnapshot`, keeping the 3D viewport and smoke visualization locked at 60+ FPS even at High/Ultra voxel resolutions. |

---

## Decoupled Solver Data Pipeline (Plugging In Your Own Solver)

```
[.OBJ File] ─▶ load_obj_mesh() ─▶ build_boundary_volume() ─▶ BoundaryVolume (Voxel Mask + 3D SDF)
                                                                       │
                                                                       ▼
[GPU Renderer + Smoke] ◀─ FlowFieldSnapshot (ux, uy, uz, Cp, Q) ◀─ IWindTunnelSolver
```

To integrate your own multiphysics fluid solver instead of `NoGravitySolverAdapter`:
1. Implement [`IWindTunnelSolver`](src/solver/wind_solver_interface.hpp):
   - `set_boundary(const BoundaryVolume&)` receives the centered 3D `solid_mask` (`Grid3D<uint8_t>`) and exact Euclidean `sdf_m` (`Grid3D<float>`).
   - `step(int substeps)` advances your solver on the background worker thread.
   - `copy_snapshot(FlowFieldSnapshot& dst)` writes `ux`, `uy`, `uz` (m/s), `pressure_cp`, and `q_criterion` for the volumetric smoke advection and surface heatmaps.
   - `telemetry()` returns `cd`, `cl`, `drag_n`, `lift_n`, `reynolds_number`, and `max_speed_ms`.
2. Swap `std::make_unique<NoGravitySolverAdapter>(...)` in [`src/main.cpp`](src/main.cpp) with your solver class.

---

## Build & Run (macOS)

Requires **[NoGravity](https://github.com/iamAdolfKitler/nogravity)** cloned beside this repo (`../nogravity`) or as parent directory, plus `SDL3`, `freetype`, and `jpeg-turbo` (`brew install sdl3 freetype jpeg-turbo`):

```bash
git clone https://github.com/iamAdolfKitler/nogravity.git
git clone https://github.com/iamAdolfKitler/venturi.git
cd venturi
make -j8
make run
```

Or launch directly with a custom `.obj` or `.glb` file (with full PBR textures & decals):
```bash
./build/Venturi --model assets/ahmed_body.obj
./build/Venturi --model path/to/car.glb
```

Run an automated headless GPU + solver verification test:
```bash
make smoke-test
```

---

## Controls & Features

- **3D Viewport Camera**: Left-drag to **Orbit**, Right-drag (or `Shift` + Left-drag) to **Pan**, Scroll wheel / trackpad to **Zoom**, keys `1`–`4` for camera presets (`3/4`, `Side`, `Top`, `Front`).
- **Keyboard Shortcuts**: `Space` = Simulate/Pause, `R` = Reset Flow & Smoke, `W` = Toggle CAD Wireframe, `F` = Toggle Volumetric Fog.
- **Left Sidebar**: Wind Speed (m/s), Fog Density, Flow Rate, Particle Count, Rake Height (`0.20 m – 2.80 m`), Emitter Width (`0.16 m – 2.40 m`), Emitter Position, Solver Quality, Grid Resolution, Time Steps, Model Display Mode (`CAD Wireframe`, `Shaded Metal`, `Velocity Map`, `Pressure Map`), Mesh Scale, Turntable Angle, `Import .OBJ / .GLB`, `Cycle Sample Car`, and `Export Simulation Data` (`.vtk` + `_telemetry.csv`).
