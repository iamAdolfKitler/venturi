#include "core/obj_loader.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <vector>

namespace wt {

void finalize_mesh_bounds_and_normals(MeshData& mesh, bool auto_normalize) {
    if (mesh.positions.empty() || mesh.indices.size() < 3) return;

    Float3 mn = mesh.positions[0], mx = mesh.positions[0];
    for (const auto& p : mesh.positions) {
        mn.x = std::min(mn.x, p.x); mn.y = std::min(mn.y, p.y); mn.z = std::min(mn.z, p.z);
        mx.x = std::max(mx.x, p.x); mx.y = std::max(mx.y, p.y); mx.z = std::max(mx.z, p.z);
    }

    Float3 ext = mx - mn;
    float max_dim = std::max({ext.x, ext.y, ext.z, 1e-5f});
    float scale_f = 1.0f;
    if (auto_normalize) {
        // Normalize unusually large (mm/cm) or tiny CAD models to ~4.4m car scale
        if (max_dim > 15.0f || max_dim < 0.8f) {
            scale_f = 4.4f / max_dim;
        }
    }

    // Rotate +Z-forward models -> -X (facing upstream into the wind & smoke rake)
    bool swap_xz = (ext.z > ext.x * 1.15f);
    Float3 center = (mn + mx) * 0.5f;
    for (auto& p : mesh.positions) {
        float px = (p.x - center.x) * scale_f;
        float py = (p.y - mn.y) * scale_f; // rest cleanly on turntable deck y=0
        float pz = (p.z - center.z) * scale_f;
        if (swap_xz) {
            p = {-pz, py, px};
        } else {
            p = {px, py, pz};
        }
    }

    // Recompute bounds
    mn = mesh.positions[0]; mx = mesh.positions[0];
    for (const auto& p : mesh.positions) {
        mn.x = std::min(mn.x, p.x); mn.y = std::min(mn.y, p.y); mn.z = std::min(mn.z, p.z);
        mx.x = std::max(mx.x, p.x); mx.y = std::max(mx.y, p.y); mx.z = std::max(mx.z, p.z);
    }
    mesh.bounds_min = mn;
    mesh.bounds_max = mx;

    // Recompute vertex normals if missing or mismatched
    if (mesh.normals.size() != mesh.positions.size()) {
        mesh.normals.assign(mesh.positions.size(), Float3{0, 0, 0});
        for (std::size_t i = 0; i + 2 < mesh.indices.size(); i += 3) {
            std::uint32_t i0 = mesh.indices[i];
            std::uint32_t i1 = mesh.indices[i + 1];
            std::uint32_t i2 = mesh.indices[i + 2];
            Float3 e1 = mesh.positions[i1] - mesh.positions[i0];
            Float3 e2 = mesh.positions[i2] - mesh.positions[i0];
            Float3 n = e1.cross(e2);
            mesh.normals[i0] += n;
            mesh.normals[i1] += n;
            mesh.normals[i2] += n;
        }
        for (auto& n : mesh.normals) n = n.normalized();
    } else if (swap_xz) {
        for (auto& n : mesh.normals) {
            n = Float3{-n.z, n.y, n.x}.normalized();
        }
    }
}

bool load_mesh_file(const std::string& path, MeshData& out_mesh, bool auto_normalize) {
    auto dot = path.find_last_of('.');
    if (dot != std::string::npos) {
        std::string ext = path.substr(dot);
        for (char& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (ext == ".glb") {
            return load_glb_mesh(path, out_mesh, auto_normalize);
        }
    }
    return load_obj_mesh(path, out_mesh, auto_normalize);
}

bool load_obj_mesh(const std::string& path, MeshData& out_mesh, bool auto_normalize) {
    std::ifstream in(path);
    if (!in) return false;

    std::vector<Float3> raw_pos;
    std::vector<Float3> raw_nrm;
    out_mesh = MeshData{};
    out_mesh.source_name = path;

    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line);
        std::string tok;
        iss >> tok;
        if (tok == "v") {
            float x = 0, y = 0, z = 0;
            if (iss >> x >> y >> z) raw_pos.push_back({x, y, z});
        } else if (tok == "vn") {
            float x = 0, y = 0, z = 0;
            if (iss >> x >> y >> z) raw_nrm.push_back(Float3{x, y, z}.normalized());
        } else if (tok == "f") {
            std::vector<std::uint32_t> face_verts;
            std::string vert_tok;
            while (iss >> vert_tok) {
                int vi = 0, vti = 0, vni = 0;
                std::size_t s1 = vert_tok.find('/');
                if (s1 == std::string::npos) {
                    vi = std::stoi(vert_tok);
                } else {
                    vi = std::stoi(vert_tok.substr(0, s1));
                    std::size_t s2 = vert_tok.find('/', s1 + 1);
                    if (s2 == std::string::npos) {
                        std::string sub = vert_tok.substr(s1 + 1);
                        if (!sub.empty()) vti = std::stoi(sub);
                    } else {
                        std::string sub_t = vert_tok.substr(s1 + 1, s2 - s1 - 1);
                        std::string sub_n = vert_tok.substr(s2 + 1);
                        if (!sub_t.empty()) vti = std::stoi(sub_t);
                        if (!sub_n.empty()) vni = std::stoi(sub_n);
                    }
                }
                (void)vti;
                int n_pos = static_cast<int>(raw_pos.size());
                int idx_p = (vi < 0) ? (n_pos + vi) : (vi - 1);
                if (idx_p < 0 || idx_p >= n_pos) continue;

                Float3 nrm{0, 1, 0};
                if (vni != 0 && !raw_nrm.empty()) {
                    int n_nrm = static_cast<int>(raw_nrm.size());
                    int idx_n = (vni < 0) ? (n_nrm + vni) : (vni - 1);
                    if (idx_n >= 0 && idx_n < n_nrm) nrm = raw_nrm[idx_n];
                }

                // Append vertex directly if vn differs or preserve crisp faceted edges
                std::uint32_t new_idx = static_cast<std::uint32_t>(out_mesh.positions.size());
                out_mesh.positions.push_back(raw_pos[idx_p]);
                if (!raw_nrm.empty()) out_mesh.normals.push_back(nrm);
                face_verts.push_back(new_idx);
            }
            // Triangulate polygon fan
            for (std::size_t k = 1; k + 1 < face_verts.size(); ++k) {
                out_mesh.indices.push_back(face_verts[0]);
                out_mesh.indices.push_back(face_verts[k]);
                out_mesh.indices.push_back(face_verts[k + 1]);
            }
        }
    }

    if (out_mesh.positions.empty() || out_mesh.indices.size() < 3) return false;
    // If file had normals on some vertices, ensure consistent count
    if (out_mesh.normals.size() != out_mesh.positions.size()) out_mesh.normals.clear();
    finalize_mesh_bounds_and_normals(out_mesh, auto_normalize);
    return true;
}

namespace {

void append_wheel(MeshData& m, float cx, float cy, float cz, float radius, float width, int segs = 28) {
    std::uint32_t base = static_cast<std::uint32_t>(m.positions.size());
    float z0 = cz - 0.5f * width;
    float z1 = cz + 0.5f * width;
    const float kPi = 3.14159265f;
    for (int i = 0; i < segs; ++i) {
        float a = (2.0f * kPi * i) / segs;
        float x = cx + radius * std::cos(a);
        float y = cy + radius * std::sin(a);
        m.positions.push_back({x, y, z0});
        m.positions.push_back({x, y, z1});
    }
    std::uint32_t c0 = static_cast<std::uint32_t>(m.positions.size());
    m.positions.push_back({cx, cy, z0});
    std::uint32_t c1 = static_cast<std::uint32_t>(m.positions.size());
    m.positions.push_back({cx, cy, z1});

    for (int i = 0; i < segs; ++i) {
        int ni = (i + 1) % segs;
        std::uint32_t a0 = base + 2 * i, a1 = base + 2 * i + 1;
        std::uint32_t b0 = base + 2 * ni, b1 = base + 2 * ni + 1;
        // Tread
        m.indices.push_back(a0); m.indices.push_back(b0); m.indices.push_back(b1);
        m.indices.push_back(a0); m.indices.push_back(b1); m.indices.push_back(a1);
        // Sidewalls
        m.indices.push_back(c0); m.indices.push_back(b0); m.indices.push_back(a0);
        m.indices.push_back(c1); m.indices.push_back(a1); m.indices.push_back(b1);
    }
}

void append_box(MeshData& m, Float3 mn, Float3 mx) {
    std::uint32_t b = static_cast<std::uint32_t>(m.positions.size());
    Float3 p[8] = {
        {mn.x, mn.y, mn.z}, {mx.x, mn.y, mn.z}, {mx.x, mx.y, mn.z}, {mn.x, mx.y, mn.z},
        {mn.x, mn.y, mx.z}, {mx.x, mn.y, mx.z}, {mx.x, mx.y, mx.z}, {mn.x, mx.y, mx.z}
    };
    for (int i = 0; i < 8; ++i) m.positions.push_back(p[i]);
    const std::uint32_t tris[36] = {
        0,2,1, 0,3,2, 4,5,6, 4,6,7,
        0,1,5, 0,5,4, 2,3,7, 2,7,6,
        0,4,7, 0,7,3, 1,2,6, 1,6,5
    };
    for (int i = 0; i < 36; ++i) m.indices.push_back(b + tris[i]);
}

// Smooth lofted automotive body mesh (nose facing -X, tail toward +X)
MeshData build_coupe_base(bool add_gt_wing) {
    MeshData m;
    m.source_name = add_gt_wing ? "Built-in GT Wing Car" : "Built-in Sports Coupe";

    const int nx = 64;
    const int n_prof = 26; // cross-section points from bottom center -> right side -> roof -> left side -> bottom
    const float L = 4.55f;
    const float half_L = 0.5f * L;
    const float kPi = 3.14159265f;

    auto body_section = [&](float u, float t_ang) -> Float3 {
        // u in [0, 1] from front nose (-X) to rear tail (+X)
        float x = -half_L + u * L;

        // Planform half-width W(u)
        float W = 0.94f;
        if (u < 0.14f) W = 0.62f + 0.32f * std::sin((u / 0.14f) * 0.5f * kPi);
        else if (u > 0.86f) W = 0.80f + 0.14f * std::cos(((u - 0.86f) / 0.14f) * 0.5f * kPi);
        // Subtle haunch flare around front & rear wheels
        float d_fw = std::exp(-std::pow((u - 0.23f) / 0.09f, 2.0f));
        float d_rw = std::exp(-std::pow((u - 0.77f) / 0.09f, 2.0f));
        W += 0.045f * (d_fw + d_rw);

        // Beltline & Roof height profile
        float y_bot = 0.14f;
        if (u < 0.05f) y_bot += 0.04f * (1.0f - u / 0.05f);
        if (u > 0.84f) y_bot += 0.14f * ((u - 0.84f) / 0.16f); // rear diffuser kick

        float y_belt = 0.68f + 0.10f * std::sin(u * kPi);
        if (u < 0.08f) y_belt = 0.34f + 0.34f * std::sin((u / 0.08f) * 0.5f * kPi);
        if (u > 0.88f) y_belt = 0.78f - 0.06f * ((u - 0.88f) / 0.12f);

        float y_roof = y_belt;
        float cabin_w_ratio = 0.92f;
        if (u > 0.27f && u < 0.92f) {
            float cu = (u - 0.27f) / 0.65f;
            float arch = 0.0f;
            if (cu < 0.28f) arch = std::sin((cu / 0.28f) * 0.5f * kPi);
            else if (cu < 0.48f) arch = 1.0f;
            else arch = std::cos(((cu - 0.48f) / 0.52f) * 0.5f * kPi);
            y_roof = y_belt + 0.50f * std::max(0.0f, arch);
            cabin_w_ratio = 0.90f - 0.22f * std::max(0.0f, arch);
        }

        // Cross-section parameter s in [0, 1] around perimeter (symmetric left/right)
        // Map t_ang in [-1, 1] -> angle from bottom-center up right side to roof top, or left side
        float abs_s = std::abs(t_ang);
        float sign_z = (t_ang >= 0.0f) ? 1.0f : -1.0f;
        float y = y_bot;
        float z = 0.0f;

        if (abs_s < 0.28f) {
            // Flat underbody + rounded rocker
            float f = abs_s / 0.28f;
            z = sign_z * W * f * 0.96f;
            y = y_bot + 0.02f * f * f;
        } else if (abs_s < 0.62f) {
            // Lower fender / door side
            float f = (abs_s - 0.28f) / 0.34f;
            z = sign_z * W * (0.96f + 0.04f * std::sin(f * kPi));
            y = y_bot + 0.02f + (y_belt - (y_bot + 0.02f)) * f;
        } else {
            // Tumblehome greenhouse + roof crown
            float f = (abs_s - 0.62f) / 0.38f; // 0 = beltline, 1 = roof center
            z = sign_z * W * ((1.0f - f) * 0.96f + f * 0.0f) * (1.0f - 0.08f * std::sin(f * kPi));
            if (cabin_w_ratio < 0.9f) z *= (1.0f - (1.0f - cabin_w_ratio) * std::sin(f * 0.5f * kPi));
            y = y_belt + (y_roof - y_belt) * std::sin(f * 0.5f * kPi);
        }
        return {x, y, z};
    };

    std::vector<float> t_vals(n_prof);
    for (int j = 0; j < n_prof; ++j) {
        t_vals[j] = -1.0f + 2.0f * (static_cast<float>(j) / (n_prof - 1));
    }

    for (int i = 0; i < nx; ++i) {
        float u = static_cast<float>(i) / (nx - 1);
        for (int j = 0; j < n_prof; ++j) {
            m.positions.push_back(body_section(u, t_vals[j]));
        }
    }

    for (int i = 0; i < nx - 1; ++i) {
        for (int j = 0; j < n_prof - 1; ++j) {
            std::uint32_t a = i * n_prof + j;
            std::uint32_t b = (i + 1) * n_prof + j;
            std::uint32_t c = (i + 1) * n_prof + (j + 1);
            std::uint32_t d = i * n_prof + (j + 1);
            m.indices.push_back(a); m.indices.push_back(b); m.indices.push_back(c);
            m.indices.push_back(a); m.indices.push_back(c); m.indices.push_back(d);
        }
    }

    // 4 wheels
    float r_w = 0.34f, w_w = 0.25f;
    float x_fw = -half_L + 0.23f * L;
    float x_rw = -half_L + 0.77f * L;
    append_wheel(m, x_fw, r_w, -0.84f, r_w, w_w);
    append_wheel(m, x_fw, r_w, +0.84f, r_w, w_w);
    append_wheel(m, x_rw, r_w, -0.85f, r_w, w_w);
    append_wheel(m, x_rw, r_w, +0.85f, r_w, w_w);

    if (add_gt_wing) {
        // Front splitter lip
        append_box(m, {-half_L - 0.14f, 0.10f, -0.96f}, {-half_L + 0.22f, 0.135f, 0.96f});
        // Rear GT wing & pylons
        append_box(m, {half_L - 0.22f, 0.76f, -0.42f}, {half_L - 0.04f, 1.14f, -0.39f});
        append_box(m, {half_L - 0.22f, 0.76f, +0.39f}, {half_L - 0.04f, 1.14f, +0.42f});
        append_box(m, {half_L - 0.28f, 1.12f, -0.92f}, {half_L + 0.06f, 1.17f, +0.92f});
        // Wing endplates
        append_box(m, {half_L - 0.30f, 1.05f, -0.94f}, {half_L + 0.09f, 1.24f, -0.91f});
        append_box(m, {half_L - 0.30f, 1.05f, +0.91f}, {half_L + 0.09f, 1.24f, +0.94f});
    }

    finalize_mesh_bounds_and_normals(m, false);
    return m;
}

} // namespace

MeshData create_builtin_sports_coupe() {
    return build_coupe_base(false);
}

MeshData create_builtin_gt_race_car() {
    return build_coupe_base(true);
}

} // namespace wt
