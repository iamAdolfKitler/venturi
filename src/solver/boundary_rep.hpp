#pragma once

#include "nogravity/core/field.hpp"
#include "core/math_3d.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace wt {

struct TextureImage {
    int width = 0;
    int height = 0;
    std::vector<std::uint8_t> rgba;
};

struct SubMesh {
    std::uint32_t index_offset = 0;
    std::uint32_t index_count = 0;
    int texture_index = -1;
    bool alpha_cutout = false;
};

struct MeshData {
    std::vector<Float3> positions;
    std::vector<Float3> normals;
    std::vector<Float4> colors;         // optional per-vertex RGBA from .glb materials
    std::vector<Float2> mat_params;     // optional (metallic, roughness) per vertex
    std::vector<Float2> uvs;            // optional per-vertex TEXCOORD_0
    std::vector<std::uint32_t> indices; // triangles
    std::vector<TextureImage> textures;
    std::vector<SubMesh> submeshes;
    Float3 bounds_min{0, 0, 0};
    Float3 bounds_max{0, 0, 0};
    std::string source_name;
};

// Decoupled Boundary Representation passed into any IWindTunnelSolver:
// - World-space AABB of the CFD domain (origin_m to origin_m + size_m)
// - 3D solid voxel mask (1 = solid, 0 = fluid)
// - 3D Signed Distance Field in meters (< 0 inside solid, > 0 outside)
struct BoundaryVolume {
    int nx = 112;
    int ny = 36;
    int nz = 44;
    Float3 origin_m{-6.5f, 0.0f, -2.5f};
    Float3 size_m{13.0f, 4.2f, 5.0f};
    float dx_m = 0.116f;

    nogravity::Grid3D<std::uint8_t> solid_mask;
    nogravity::Grid3D<float> sdf_m; // positive outside, negative inside

    float sample_sdf(const Float3& world_p) const;
    Float3 sample_sdf_gradient(const Float3& world_p) const;
};

// Converts an arbitrary triangle mesh (with scale and turntable yaw) into a
// centered BoundaryVolume (voxel mask + fast multi-pass chamfer/swept SDF).
BoundaryVolume build_boundary_volume(
    const MeshData& mesh,
    float mesh_scale,
    float yaw_rad,
    int nx, int ny, int nz,
    const Float3& domain_origin,
    const Float3& domain_size);

} // namespace wt
