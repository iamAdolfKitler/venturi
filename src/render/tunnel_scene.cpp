#include "render/tunnel_scene.hpp"
#include <cmath>

namespace wt {

namespace {

void push_quad(
    std::vector<SceneVertex>& verts,
    std::vector<std::uint32_t>& inds,
    Float3 p0, Float3 p1, Float3 p2, Float3 p3,
    Float3 n, Float4 col, float metal, float rough, float emissive = 0.0f)
{
    std::uint32_t base = static_cast<std::uint32_t>(verts.size());
    Float3 pts[4] = {p0, p1, p2, p3};
    for (int i = 0; i < 4; ++i) {
        verts.push_back({pts[i].x, pts[i].y, pts[i].z, n.x, n.y, n.z,
                         col.x, col.y, col.z, col.w, metal, rough, emissive, 0.0f});
    }
    inds.push_back(base + 0); inds.push_back(base + 1); inds.push_back(base + 2);
    inds.push_back(base + 0); inds.push_back(base + 2); inds.push_back(base + 3);
}

void push_box(
    std::vector<SceneVertex>& verts,
    std::vector<std::uint32_t>& inds,
    Float3 mn, Float3 mx,
    Float4 col, float metal, float rough, float emissive = 0.0f)
{
    Float3 p000{mn.x, mn.y, mn.z}, p100{mx.x, mn.y, mn.z}, p110{mx.x, mx.y, mn.z}, p010{mn.x, mx.y, mn.z};
    Float3 p001{mn.x, mn.y, mx.z}, p101{mx.x, mn.y, mx.z}, p111{mx.x, mx.y, mx.z}, p011{mn.x, mx.y, mx.z};

    push_quad(verts, inds, p000, p010, p110, p100, {0, 0, -1}, col, metal, rough, emissive); // -Z
    push_quad(verts, inds, p001, p101, p111, p011, {0, 0, 1},  col, metal, rough, emissive); // +Z
    push_quad(verts, inds, p000, p001, p011, p010, {-1, 0, 0}, col, metal, rough, emissive); // -X
    push_quad(verts, inds, p100, p110, p111, p101, {1, 0, 0},  col, metal, rough, emissive); // +X
    push_quad(verts, inds, p000, p100, p101, p001, {0, -1, 0}, col, metal, rough, emissive); // -Y
    push_quad(verts, inds, p010, p011, p111, p110, {0, 1, 0},  col, metal, rough, emissive); // +Y
}

void push_cylinder_x(
    std::vector<SceneVertex>& verts,
    std::vector<std::uint32_t>& inds,
    float x0, float x1, float cy, float cz, float r, int segs,
    Float4 col, float metal, float rough)
{
    const float kPi = 3.14159265f;
    std::uint32_t base = static_cast<std::uint32_t>(verts.size());
    for (int i = 0; i <= segs; ++i) {
        float a = (2.0f * kPi * i) / segs;
        float ny = std::cos(a), nz = std::sin(a);
        float y = cy + r * ny, z = cz + r * nz;
        verts.push_back({x0, y, z, 0, ny, nz, col.x, col.y, col.z, col.w, metal, rough, 0.0f, 0.0f});
        verts.push_back({x1, y, z, 0, ny, nz, col.x, col.y, col.z, col.w, metal, rough, 0.0f, 0.0f});
    }
    for (int i = 0; i < segs; ++i) {
        std::uint32_t a0 = base + 2 * i, a1 = a0 + 1, b0 = a0 + 2, b1 = a0 + 3;
        inds.push_back(a0); inds.push_back(b0); inds.push_back(b1);
        inds.push_back(a0); inds.push_back(b1); inds.push_back(a1);
    }
}

void push_ring_y(
    std::vector<SceneVertex>& verts,
    std::vector<std::uint32_t>& inds,
    float y, float r_inner, float r_outer, int segs,
    Float4 col, float metal, float rough)
{
    const float kPi = 3.14159265f;
    std::uint32_t base = static_cast<std::uint32_t>(verts.size());
    for (int i = 0; i <= segs; ++i) {
        float a = (2.0f * kPi * i) / segs;
        float ca = std::cos(a), sa = std::sin(a);
        verts.push_back({r_inner * ca, y, r_inner * sa, 0, 1, 0, col.x, col.y, col.z, col.w, metal, rough, 0.0f, 0.0f});
        verts.push_back({r_outer * ca, y, r_outer * sa, 0, 1, 0, col.x, col.y, col.z, col.w, metal, rough, 0.0f, 0.0f});
    }
    for (int i = 0; i < segs; ++i) {
        std::uint32_t i0 = base + 2 * i, i1 = i0 + 1, n0 = i0 + 2, n1 = i0 + 3;
        inds.push_back(i0); inds.push_back(n0); inds.push_back(n1);
        inds.push_back(i0); inds.push_back(n1); inds.push_back(i1);
    }
}

} // namespace

TunnelGeometry build_industrial_tunnel(
    float rake_x_m, float rake_height_m, float rake_half_width_m, float turntable_yaw_rad) {
    TunnelGeometry g;

    const float X0 = -8.2f, X1 = 8.6f;
    const float H = 5.0f;
    const float W = 4.6f; // Z in [-4.6, +4.6] (9.2m wide industrial test section)

    // -------------------------------------------------------------------------
    // 1. Floor & Circular Turntable (glossy reflective industrial deck)
    // -------------------------------------------------------------------------
    // Main floor panels outside turntable (tiled metallic-slate concrete)
    const int fx_tiles = 8, fz_tiles = 4;
    for (int ix = 0; ix < fx_tiles; ++ix) {
        float x0 = X0 + (X1 - X0) * (static_cast<float>(ix) / fx_tiles);
        float x1 = X0 + (X1 - X0) * (static_cast<float>(ix + 1) / fx_tiles);
        for (int iz = 0; iz < fz_tiles; ++iz) {
            float z0 = -W + (2.0f * W) * (static_cast<float>(iz) / fz_tiles);
            float z1 = -W + (2.0f * W) * (static_cast<float>(iz + 1) / fz_tiles);
            float shade = ((ix + iz) & 1) ? 0.25f : 0.23f;
            push_quad(g.floor_and_turntable_verts, g.floor_and_turntable_indices,
                      {x0, 0.0f, z0}, {x0, 0.0f, z1}, {x1, 0.0f, z1}, {x1, 0.0f, z0},
                      {0, 1, 0}, {shade, shade + 0.01f, shade + 0.02f, 0.78f}, 0.55f, 0.22f);
        }
    }

    // Circular rotating turntable deck (radius = 2.65m) with machined concentric rings
    push_ring_y(g.floor_and_turntable_verts, g.floor_and_turntable_indices,
                0.002f, 0.0f, 1.35f, 64, {0.34f, 0.36f, 0.39f, 0.84f}, 0.78f, 0.18f);
    push_ring_y(g.floor_and_turntable_verts, g.floor_and_turntable_indices,
                0.0025f, 1.35f, 1.40f, 64, {0.14f, 0.15f, 0.17f, 0.94f}, 0.85f, 0.35f);
    push_ring_y(g.floor_and_turntable_verts, g.floor_and_turntable_indices,
                0.002f, 1.40f, 2.55f, 64, {0.31f, 0.33f, 0.36f, 0.84f}, 0.75f, 0.20f);
    push_ring_y(g.floor_and_turntable_verts, g.floor_and_turntable_indices,
                0.003f, 2.55f, 2.70f, 64, {0.16f, 0.17f, 0.19f, 0.95f}, 0.88f, 0.32f);
    // Outer safety ring / bevel rim
    push_ring_y(g.floor_and_turntable_verts, g.floor_and_turntable_indices,
                0.004f, 2.70f, 2.78f, 64, {0.42f, 0.44f, 0.48f, 0.88f}, 0.85f, 0.28f);

    // Turntable alignment tick plates (rotate with turntable_yaw_rad)
    float cy = std::cos(turntable_yaw_rad), sy = std::sin(turntable_yaw_rad);
    auto rot_y = [&](float x, float z) -> Float2 {
        return {x * cy + z * sy, -x * sy + z * cy};
    };
    for (int k = 0; k < 24; ++k) {
        float ang = (2.0f * 3.14159265f * k) / 24.0f;
        float r0 = 2.56f, r1 = 2.68f;
        Float2 a = rot_y(r0 * std::cos(ang - 0.015f), r0 * std::sin(ang - 0.015f));
        Float2 b = rot_y(r1 * std::cos(ang - 0.015f), r1 * std::sin(ang - 0.015f));
        Float2 c = rot_y(r1 * std::cos(ang + 0.015f), r1 * std::sin(ang + 0.015f));
        Float2 d = rot_y(r0 * std::cos(ang + 0.015f), r0 * std::sin(ang + 0.015f));
        Float4 tick_col = (k % 6 == 0) ? Float4{0.82f, 0.60f, 0.18f, 0.95f} : Float4{0.55f, 0.57f, 0.60f, 0.95f};
        push_quad(g.floor_and_turntable_verts, g.floor_and_turntable_indices,
                  {a.x, 0.005f, a.y}, {b.x, 0.005f, b.y}, {c.x, 0.005f, c.y}, {d.x, 0.005f, d.y},
                  {0, 1, 0}, tick_col, 0.6f, 0.35f);
    }

    // -------------------------------------------------------------------------
    // 2. Industrial Metallic Walls, Seams, Louver Grates, Overhead Ducts & Lights
    // -------------------------------------------------------------------------
    // Side walls (base brushed metallic panels with alternating subtle tone)
    const int wx_segs = 10;
    const int wy_segs = 3;
    for (int side : {-1, 1}) {
        float zw = side * W;
        Float3 wn{0, 0, static_cast<float>(-side)};
        for (int ix = 0; ix < wx_segs; ++ix) {
            float x0 = X0 + (X1 - X0) * (static_cast<float>(ix) / wx_segs);
            float x1 = X0 + (X1 - X0) * (static_cast<float>(ix + 1) / wx_segs);
            for (int iy = 0; iy < wy_segs; ++iy) {
                float y0 = H * (static_cast<float>(iy) / wy_segs);
                float y1 = H * (static_cast<float>(iy + 1) / wy_segs);
                float v = (iy == 0) ? 0.34f : ((iy == 1) ? 0.38f : 0.31f);
                if (ix % 2 == 1) v += 0.025f;
                Float4 panel_col{v + 0.03f, v + 0.01f, v - 0.02f, 1.0f}; // warm steel-tan industrial acoustic tint
                if (side < 0) {
                    push_quad(g.chamber_verts, g.chamber_indices,
                              {x0, y0, zw}, {x1, y0, zw}, {x1, y1, zw}, {x0, y1, zw},
                              wn, panel_col, 0.45f, 0.48f);
                } else {
                    push_quad(g.chamber_verts, g.chamber_indices,
                              {x0, y0, zw}, {x0, y1, zw}, {x1, y1, zw}, {x1, y0, zw},
                              wn, panel_col, 0.45f, 0.48f);
                }
            }
            // Vertical structural I-beam column ribs along walls
            float col_z0 = (side < 0) ? (-W) : (W - 0.14f);
            float col_z1 = (side < 0) ? (-W + 0.14f) : W;
            push_box(g.chamber_verts, g.chamber_indices,
                     {x0 - 0.05f, 0.0f, col_z0}, {x0 + 0.05f, H, col_z1},
                     {0.20f, 0.22f, 0.25f, 1.0f}, 0.85f, 0.38f);
        }

        // Horizontal mid-wall structural catwalk / duct ledge
        float ledge_z0 = (side < 0) ? (-W) : (W - 0.30f);
        float ledge_z1 = (side < 0) ? (-W + 0.30f) : W;
        push_box(g.chamber_verts, g.chamber_indices,
                 {X0, 2.85f, ledge_z0}, {X1, 3.00f, ledge_z1},
                 {0.24f, 0.26f, 0.29f, 1.0f}, 0.80f, 0.35f);

        // Recessed ventilation louver grates on upper wall bays
        for (int gidx = 0; gidx < 4; ++gidx) {
            float gx0 = -4.6f + gidx * 3.1f;
            float gx1 = gx0 + 1.35f;
            float gy0 = 3.25f, gy1 = 4.05f;
            float gz0 = (side < 0) ? (-W + 0.01f) : (W - 0.10f);
            float gz1 = (side < 0) ? (-W + 0.10f) : (W - 0.01f);
            // Dark recessed frame
            push_box(g.chamber_verts, g.chamber_indices,
                     {gx0 - 0.04f, gy0 - 0.04f, gz0}, {gx1 + 0.04f, gy1 + 0.04f, gz1},
                     {0.10f, 0.11f, 0.12f, 1.0f}, 0.70f, 0.50f);
            // Louver slats
            for (int sl = 0; sl < 6; ++sl) {
                float sy_pos = gy0 + 0.08f + sl * 0.12f;
                push_box(g.chamber_verts, g.chamber_indices,
                         {gx0 + 0.03f, sy_pos, gz0}, {gx1 - 0.03f, sy_pos + 0.03f, gz1},
                         {0.32f, 0.34f, 0.38f, 1.0f}, 0.85f, 0.35f);
            }
        }
    }

    // Ceiling & Overhead Trusses
    push_quad(g.chamber_verts, g.chamber_indices,
              {X0, H, -W}, {X1, H, -W}, {X1, H, W}, {X0, H, W},
              {0, -1, 0}, {0.17f, 0.18f, 0.21f, 1.0f}, 0.65f, 0.45f);

    for (int ix = 0; ix <= wx_segs; ++ix) {
        float xt = X0 + (X1 - X0) * (static_cast<float>(ix) / wx_segs);
        push_box(g.chamber_verts, g.chamber_indices,
                 {xt - 0.07f, H - 0.28f, -W}, {xt + 0.07f, H, W},
                 {0.20f, 0.22f, 0.25f, 1.0f}, 0.85f, 0.35f);
    }

    // Large cylindrical metallic overhead ventilation ducts (left & right upper corners)
    push_cylinder_x(g.chamber_verts, g.chamber_indices, X0, X1, H - 0.45f, -W + 0.55f, 0.36f, 20,
                    {0.46f, 0.48f, 0.52f, 1.0f}, 0.88f, 0.28f);
    push_cylinder_x(g.chamber_verts, g.chamber_indices, X0, X1, H - 0.45f, +W - 0.55f, 0.36f, 20,
                    {0.46f, 0.48f, 0.52f, 1.0f}, 0.88f, 0.28f);
    // Duct collar rings
    for (int ix = 0; ix < 6; ++ix) {
        float xc = X0 + 1.2f + ix * 2.5f;
        push_cylinder_x(g.chamber_verts, g.chamber_indices, xc, xc + 0.12f, H - 0.45f, -W + 0.55f, 0.39f, 20,
                        {0.26f, 0.28f, 0.31f, 1.0f}, 0.90f, 0.30f);
        push_cylinder_x(g.chamber_verts, g.chamber_indices, xc, xc + 0.12f, H - 0.45f, +W - 0.55f, 0.39f, 20,
                        {0.26f, 0.28f, 0.31f, 1.0f}, 0.90f, 0.30f);
    }

    // Emissive overhead industrial rectangular light fixtures (two longitudinal rows)
    for (int row_z : {-1, 1}) {
        float lz = row_z * 1.45f;
        for (int li = 0; li < 4; ++li) {
            float lx0 = -4.2f + li * 2.8f;
            float lx1 = lx0 + 1.35f;
            // Fixture housing
            push_box(g.chamber_verts, g.chamber_indices,
                     {lx0 - 0.06f, H - 0.14f, lz - 0.34f}, {lx1 + 0.06f, H - 0.02f, lz + 0.34f},
                     {0.15f, 0.16f, 0.18f, 1.0f}, 0.80f, 0.40f, 0.0f);
            // Bright emissive diffuser face
            push_quad(g.chamber_verts, g.chamber_indices,
                      {lx0, H - 0.145f, lz - 0.28f}, {lx1, H - 0.145f, lz - 0.28f},
                      {lx1, H - 0.145f, lz + 0.28f}, {lx0, H - 0.145f, lz + 0.28f},
                      {0, -1, 0}, {0.98f, 0.99f, 1.0f, 1.0f}, 0.0f, 0.1f, 2.8f);
        }
    }

    // Intake nozzle contraction portal (upstream at X0) & honeycomb flow straightener
    // Frame around intake opening [-2.9..+2.9 in Z, 0..3.4 in Y]
    push_box(g.chamber_verts, g.chamber_indices, {X0, 0.0f, -W}, {X0 + 0.85f, H, -2.85f}, {0.26f, 0.28f, 0.31f, 1.0f}, 0.78f, 0.36f);
    push_box(g.chamber_verts, g.chamber_indices, {X0, 0.0f, +2.85f}, {X0 + 0.85f, H, +W}, {0.26f, 0.28f, 0.31f, 1.0f}, 0.78f, 0.36f);
    push_box(g.chamber_verts, g.chamber_indices, {X0, 3.40f, -2.85f}, {X0 + 0.85f, H, +2.85f}, {0.26f, 0.28f, 0.31f, 1.0f}, 0.78f, 0.36f);
    // Dark intake plenum backplate & vertical flow-straightener vanes
    push_quad(g.chamber_verts, g.chamber_indices,
              {X0 + 0.02f, 0, -2.85f}, {X0 + 0.02f, 3.40f, -2.85f}, {X0 + 0.02f, 3.40f, 2.85f}, {X0 + 0.02f, 0, 2.85f},
              {1, 0, 0}, {0.04f, 0.045f, 0.055f, 1.0f}, 0.2f, 0.85f);
    for (int v = -5; v <= 5; ++v) {
        float vz = v * 0.48f;
        push_box(g.chamber_verts, g.chamber_indices,
                 {X0 + 0.05f, 0.0f, vz - 0.018f}, {X0 + 0.65f, 3.40f, vz + 0.018f},
                 {0.18f, 0.20f, 0.23f, 1.0f}, 0.80f, 0.40f);
    }

    // Downstream exhaust collector portal at X1
    push_box(g.chamber_verts, g.chamber_indices, {X1 - 0.75f, 0.0f, -W}, {X1, H, -3.05f}, {0.22f, 0.24f, 0.27f, 1.0f}, 0.75f, 0.40f);
    push_box(g.chamber_verts, g.chamber_indices, {X1 - 0.75f, 0.0f, +3.05f}, {X1, H, +W}, {0.22f, 0.24f, 0.27f, 1.0f}, 0.75f, 0.40f);
    push_box(g.chamber_verts, g.chamber_indices, {X1 - 0.75f, 3.55f, -3.05f}, {X1, H, +3.05f}, {0.22f, 0.24f, 0.27f, 1.0f}, 0.75f, 0.40f);
    push_quad(g.chamber_verts, g.chamber_indices,
              {X1 - 0.02f, 0, -3.05f}, {X1 - 0.02f, 0, 3.05f}, {X1 - 0.02f, 3.55f, 3.05f}, {X1 - 0.02f, 3.55f, -3.05f},
              {-1, 0, 0}, {0.03f, 0.035f, 0.045f, 1.0f}, 0.2f, 0.90f);

    // -------------------------------------------------------------------------
    // 3. Movable Vertical Smoke Rake (airfoil mast + base carriage + spray bars)
    // -------------------------------------------------------------------------
    float rx = rake_x_m;
    float rh = std::max(0.20f, std::min(3.2f, rake_height_m));
    float rw = std::max(0.08f, std::min(1.25f, rake_half_width_m));
    // Floor sliding track rail & base plate (ends cleanly outside turntable outer bezel at x = -2.84m)
    push_box(g.rake_verts, g.rake_indices, {-6.8f, 0.0f, -0.14f}, {-2.84f, 0.018f, 0.14f},
             {0.16f, 0.18f, 0.20f, 1.0f}, 0.85f, 0.35f);
    push_box(g.rake_verts, g.rake_indices, {rx - 0.20f, 0.015f, -0.22f}, {rx + 0.18f, 0.075f, 0.22f},
             {0.25f, 0.27f, 0.30f, 1.0f}, 0.90f, 0.28f);
    // Vertical mast (streamlined rectangular/airfoil pylon)
    push_box(g.rake_verts, g.rake_indices, {rx - 0.06f, 0.06f, -0.022f}, {rx + 0.04f, rh + 0.08f, 0.022f},
             {0.42f, 0.45f, 0.50f, 1.0f}, 0.92f, 0.25f);
    // Low horizontal ground-effect & sidepod spray bar matching Emitter Width
    push_box(g.rake_verts, g.rake_indices, {rx - 0.02f, 0.036f, -rw}, {rx + 0.05f, 0.066f, rw},
             {0.38f, 0.41f, 0.46f, 1.0f}, 0.92f, 0.25f);
    for (int zi = -3; zi <= 3; ++zi) {
        if (zi == 0) continue;
        float nz = (static_cast<float>(zi) / 3.0f) * rw * 0.92f;
        push_cylinder_x(g.rake_verts, g.rake_indices, rx + 0.04f, rx + 0.18f, 0.051f, nz, 0.014f, 8,
                        {0.72f, 0.74f, 0.78f, 1.0f}, 0.95f, 0.20f);
    }
    // Horizontal smoke injection nozzles along vertical mast (down to 0.04m floor boundary)
    const int n_nozzles = (rh < 0.45f) ? 6 : 12;
    for (int i = 0; i < n_nozzles; ++i) {
        float ny = 0.04f + std::max(0.05f, rh - 0.05f) * (static_cast<float>(i) / (n_nozzles - 1));
        push_cylinder_x(g.rake_verts, g.rake_indices, rx + 0.02f, rx + 0.22f, ny, 0.0f, 0.016f, 10,
                        {0.72f, 0.74f, 0.78f, 1.0f}, 0.95f, 0.20f);
    }

    return g;
}

} // namespace wt
