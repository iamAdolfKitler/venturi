#pragma once

#include "core/math_3d.hpp"
#include <cstdint>
#include <vector>

namespace wt {

// Standard PBR-ready vertex shared by environment, turntable, smoke rake, and user .OBJ
struct SceneVertex {
    float px, py, pz;
    float nx, ny, nz;
    float r, g, b, a;      // base albedo / tint
    float metallic;        // 0..1
    float roughness;       // 0.04..1.0
    float emissive;        // >0 for overhead tunnel light fixtures
    float metric_val;      // vertex velocity or Cp for heatmap modes
    float u = 0.0f;        // base color texture U
    float v = 0.0f;        // base color texture V
};

struct TunnelGeometry {
    std::vector<SceneVertex> floor_and_turntable_verts;
    std::vector<std::uint32_t> floor_and_turntable_indices;

    std::vector<SceneVertex> chamber_verts;
    std::vector<std::uint32_t> chamber_indices;

    std::vector<SceneVertex> rake_verts;
    std::vector<std::uint32_t> rake_indices;
};

// Builds the industrial wind tunnel interior (walls, ribbed seams, louver grates,
// overhead ventilation ducts & trusses, ceiling lights, intake honeycomb, turntable)
// and the movable vertical smoke rake.
TunnelGeometry build_industrial_tunnel(
    float rake_x_m, float rake_height_m, float rake_half_width_m, float turntable_yaw_rad);

} // namespace wt
