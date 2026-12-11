#pragma once

#include "solver/boundary_rep.hpp"
#include <string>

namespace wt {

// Unified 3D model loader dispatching .obj and .glb files
bool load_mesh_file(const std::string& path, MeshData& out_mesh, bool auto_normalize = true);

// Loads a Wavefront .OBJ file, triangulates faces, normalizes center onto turntable
// (X/Z centered at 0, bottom resting at Y = 0.0 m, scaled to realistic ~4.4m if oversized/undersized),
// and computes crisp vertex normals when absent.
bool load_obj_mesh(const std::string& path, MeshData& out_mesh, bool auto_normalize = true);

// Loads a Binary glTF 2.0 (.glb) file, baking scene node TRS/matrix hierarchy and PBR materials.
bool load_glb_mesh(const std::string& path, MeshData& out_mesh, bool auto_normalize = true);

// Shared post-processing: centers onto turntable, aligns longest axis along X, computes missing normals.
void finalize_mesh_bounds_and_normals(MeshData& mesh, bool auto_normalize);

// Procedural fallback / built-in sample engineering car meshes
MeshData create_builtin_sports_coupe();
MeshData create_builtin_gt_race_car();

} // namespace wt
