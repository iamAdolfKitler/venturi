#include "core/obj_loader.hpp"
#include <SDL3/SDL.h>
#ifdef HAVE_LIBJPEG
#include <cstdio>
#include <jpeglib.h>
#endif
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace wt {

namespace {

// =============================================================================
// Minimal Zero-Dependency JSON Parser for glTF 2.0
// =============================================================================
struct JsonVal {
    enum Type { Null, Bool, Number, String, Array, Object };
    Type type = Null;
    bool bval = false;
    double nval = 0.0;
    std::string sval;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;

    bool has(const std::string& k) const {
        return type == Object && obj.find(k) != obj.end();
    }
    const JsonVal& get(const std::string& k) const {
        static const JsonVal kNull{};
        if (type != Object) return kNull;
        auto it = obj.find(k);
        return (it != obj.end()) ? it->second : kNull;
    }
    double num(double def = 0.0) const { return (type == Number) ? nval : def; }
    int as_int(int def = 0) const { return (type == Number) ? static_cast<int>(nval) : def; }
    std::string str(const std::string& def = "") const { return (type == String) ? sval : def; }
};

class JsonParser {
public:
    explicit JsonParser(const char* data, std::size_t len) : p_(data), end_(data + len) {}

    bool parse(JsonVal& out) {
        skip_ws();
        return parse_val(out);
    }

private:
    const char* p_;
    const char* end_;

    void skip_ws() {
        while (p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\r' || *p_ == '\n')) ++p_;
    }

    bool parse_str(std::string& out) {
        if (p_ >= end_ || *p_ != '"') return false;
        ++p_;
        out.clear();
        while (p_ < end_) {
            char c = *p_++;
            if (c == '"') return true;
            if (c == '\\') {
                if (p_ >= end_) return false;
                char e = *p_++;
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u':
                        if (p_ + 4 <= end_) { p_ += 4; out.push_back('?'); }
                        break;
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_val(JsonVal& out) {
        skip_ws();
        if (p_ >= end_) return false;
        char c = *p_;
        if (c == '"') {
            out = JsonVal{};
            out.type = JsonVal::String;
            return parse_str(out.sval);
        }
        if (c == '{') {
            ++p_;
            out = JsonVal{};
            out.type = JsonVal::Object;
            skip_ws();
            if (p_ < end_ && *p_ == '}') { ++p_; return true; }
            while (p_ < end_) {
                skip_ws();
                std::string key;
                if (!parse_str(key)) return false;
                skip_ws();
                if (p_ >= end_ || *p_ != ':') return false;
                ++p_;
                JsonVal val;
                if (!parse_val(val)) return false;
                out.obj.emplace(std::move(key), std::move(val));
                skip_ws();
                if (p_ < end_ && *p_ == ',') { ++p_; continue; }
                if (p_ < end_ && *p_ == '}') { ++p_; return true; }
                return false;
            }
            return false;
        }
        if (c == '[') {
            ++p_;
            out = JsonVal{};
            out.type = JsonVal::Array;
            skip_ws();
            if (p_ < end_ && *p_ == ']') { ++p_; return true; }
            while (p_ < end_) {
                JsonVal elem;
                if (!parse_val(elem)) return false;
                out.arr.push_back(std::move(elem));
                skip_ws();
                if (p_ < end_ && *p_ == ',') { ++p_; continue; }
                if (p_ < end_ && *p_ == ']') { ++p_; return true; }
                return false;
            }
            return false;
        }
        if (c == 't' && p_ + 4 <= end_ && std::strncmp(p_, "true", 4) == 0) {
            p_ += 4; out = JsonVal{}; out.type = JsonVal::Bool; out.bval = true; return true;
        }
        if (c == 'f' && p_ + 5 <= end_ && std::strncmp(p_, "false", 5) == 0) {
            p_ += 5; out = JsonVal{}; out.type = JsonVal::Bool; out.bval = false; return true;
        }
        if (c == 'n' && p_ + 4 <= end_ && std::strncmp(p_, "null", 4) == 0) {
            p_ += 4; out = JsonVal{}; out.type = JsonVal::Null; return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            char* next_p = nullptr;
            double v = std::strtod(p_, &next_p);
            if (next_p == p_) return false;
            p_ = next_p;
            out = JsonVal{};
            out.type = JsonVal::Number;
            out.nval = v;
            return true;
        }
        return false;
    }
};

// =============================================================================
// glTF 2.0 Transform & Accessor Helpers
// =============================================================================
Mat4 mat4_from_quat(float x, float y, float z, float w) {
    float n = std::sqrt(x * x + y * y + z * z + w * w);
    if (n > 1e-8f) { x /= n; y /= n; z /= n; w /= n; }
    float xx = x * x, yy = y * y, zz = z * z;
    float xy = x * y, xz = x * z, yz = y * z;
    float wx = w * x, wy = w * y, wz = w * z;

    Mat4 r;
    r.m[0] = 1.0f - 2.0f * (yy + zz);
    r.m[1] = 2.0f * (xy + wz);
    r.m[2] = 2.0f * (xz - wy);
    r.m[4] = 2.0f * (xy - wz);
    r.m[5] = 1.0f - 2.0f * (xx + zz);
    r.m[6] = 2.0f * (yz + wx);
    r.m[8] = 2.0f * (xz + wy);
    r.m[9] = 2.0f * (yz - wx);
    r.m[10] = 1.0f - 2.0f * (xx + yy);
    return r;
}

Float3 transform_point(const Mat4& m, const Float3& p) {
    return {
        m.m[0] * p.x + m.m[4] * p.y + m.m[8]  * p.z + m.m[12],
        m.m[1] * p.x + m.m[5] * p.y + m.m[9]  * p.z + m.m[13],
        m.m[2] * p.x + m.m[6] * p.y + m.m[10] * p.z + m.m[14]
    };
}

// Compute cofactor matrix of upper 3x3 for proper normal transformation under non-uniform scale
Mat4 normal_matrix_3x3(const Mat4& m) {
    float a00 = m.m[0], a01 = m.m[4], a02 = m.m[8];
    float a10 = m.m[1], a11 = m.m[5], a12 = m.m[9];
    float a20 = m.m[2], a21 = m.m[6], a22 = m.m[10];
    Mat4 n;
    n.m[0] = a11 * a22 - a12 * a21;
    n.m[4] = a12 * a20 - a10 * a22;
    n.m[8] = a10 * a21 - a11 * a20;
    n.m[1] = a02 * a21 - a01 * a22;
    n.m[5] = a00 * a22 - a02 * a20;
    n.m[9] = a01 * a20 - a00 * a21;
    n.m[2] = a01 * a12 - a02 * a11;
    n.m[6] = a02 * a10 - a00 * a12;
    n.m[10] = a00 * a11 - a01 * a10;
    return n;
}

Float3 transform_normal(const Mat4& nmat, const Float3& n) {
    return Float3{
        nmat.m[0] * n.x + nmat.m[4] * n.y + nmat.m[8]  * n.z,
        nmat.m[1] * n.x + nmat.m[5] * n.y + nmat.m[9]  * n.z,
        nmat.m[2] * n.x + nmat.m[6] * n.y + nmat.m[10] * n.z
    }.normalized();
}

int type_num_comps(const std::string& t) {
    if (t == "SCALAR") return 1;
    if (t == "VEC2") return 2;
    if (t == "VEC3") return 3;
    if (t == "VEC4") return 4;
    if (t == "MAT4") return 16;
    return 0;
}

int comp_byte_size(int comp_type) {
    switch (comp_type) {
        case 5120: case 5121: return 1; // BYTE / UBYTE
        case 5122: case 5123: return 2; // SHORT / USHORT
        case 5125: case 5126: return 4; // UINT / FLOAT
        default: return 0;
    }
}

struct AccessorView {
    const std::uint8_t* ptr = nullptr;
    std::size_t count = 0;
    std::size_t stride = 0;
    int comp_type = 0;
    int num_comps = 0;
    bool normalized = false;

    bool valid() const { return ptr != nullptr && count > 0; }

    float read_float(std::size_t i, int c) const {
        const std::uint8_t* p = ptr + i * stride + c * comp_byte_size(comp_type);
        if (comp_type == 5126) {
            float f = 0.0f;
            std::memcpy(&f, p, 4);
            return f;
        }
        if (comp_type == 5121) { // UBYTE
            std::uint8_t v = *p;
            return normalized ? (static_cast<float>(v) / 255.0f) : static_cast<float>(v);
        }
        if (comp_type == 5123) { // USHORT
            std::uint16_t v = 0;
            std::memcpy(&v, p, 2);
            return normalized ? (static_cast<float>(v) / 65535.0f) : static_cast<float>(v);
        }
        if (comp_type == 5122) { // SHORT
            std::int16_t v = 0;
            std::memcpy(&v, p, 2);
            return normalized ? std::max(-1.0f, static_cast<float>(v) / 32767.0f) : static_cast<float>(v);
        }
        return 0.0f;
    }

    std::uint32_t read_uint(std::size_t i) const {
        const std::uint8_t* p = ptr + i * stride;
        if (comp_type == 5125) {
            std::uint32_t v = 0;
            std::memcpy(&v, p, 4);
            return v;
        }
        if (comp_type == 5123) {
            std::uint16_t v = 0;
            std::memcpy(&v, p, 2);
            return v;
        }
        if (comp_type == 5121) {
            return *p;
        }
        return 0;
    }
};

AccessorView resolve_accessor(
    const JsonVal& root,
    const std::vector<std::uint8_t>& bin,
    int acc_idx)
{
    AccessorView out;
    const auto& accessors = root.get("accessors");
    const auto& buffer_views = root.get("bufferViews");
    if (acc_idx < 0 || accessors.type != JsonVal::Array || static_cast<std::size_t>(acc_idx) >= accessors.arr.size())
        return out;

    const auto& acc = accessors.arr[acc_idx];
    int bv_idx = acc.get("bufferView").as_int(-1);
    if (bv_idx < 0 || buffer_views.type != JsonVal::Array || static_cast<std::size_t>(bv_idx) >= buffer_views.arr.size())
        return out;

    const auto& bv = buffer_views.arr[bv_idx];
    if (bv.get("buffer").as_int(0) != 0) return out; // GLB internal BIN buffer is buffer 0

    std::size_t bv_offset = static_cast<std::size_t>(std::max(0, bv.get("byteOffset").as_int(0)));
    std::size_t acc_offset = static_cast<std::size_t>(std::max(0, acc.get("byteOffset").as_int(0)));
    std::size_t total_off = bv_offset + acc_offset;

    out.count = static_cast<std::size_t>(std::max(0, acc.get("count").as_int(0)));
    out.comp_type = acc.get("componentType").as_int(0);
    out.num_comps = type_num_comps(acc.get("type").str(""));
    out.normalized = acc.get("normalized").bval;
    int elem_bytes = out.num_comps * comp_byte_size(out.comp_type);
    if (elem_bytes <= 0 || out.count == 0) return AccessorView{};

    int bv_stride = bv.get("byteStride").as_int(0);
    out.stride = (bv_stride > 0) ? static_cast<std::size_t>(bv_stride) : static_cast<std::size_t>(elem_bytes);

    std::size_t needed = total_off + (out.count - 1) * out.stride + static_cast<std::size_t>(elem_bytes);
    if (needed > bin.size()) return AccessorView{};

    out.ptr = bin.data() + total_off;
    return out;
}

Mat4 node_local_matrix(const JsonVal& node) {
    if (node.has("matrix") && node.get("matrix").arr.size() == 16) {
        Mat4 m;
        for (int i = 0; i < 16; ++i) m.m[i] = static_cast<float>(node.get("matrix").arr[i].num(0.0));
        return m;
    }
    Mat4 T = Mat4::identity();
    if (node.has("translation") && node.get("translation").arr.size() == 3) {
        const auto& t = node.get("translation").arr;
        T = Mat4::translation(static_cast<float>(t[0].num()), static_cast<float>(t[1].num()), static_cast<float>(t[2].num()));
    }
    Mat4 R = Mat4::identity();
    if (node.has("rotation") && node.get("rotation").arr.size() == 4) {
        const auto& r = node.get("rotation").arr;
        R = mat4_from_quat(static_cast<float>(r[0].num()), static_cast<float>(r[1].num()),
                           static_cast<float>(r[2].num()), static_cast<float>(r[3].num(1.0)));
    }
    Mat4 S = Mat4::identity();
    if (node.has("scale") && node.get("scale").arr.size() == 3) {
        const auto& s = node.get("scale").arr;
        S = Mat4::scale(static_cast<float>(s[0].num(1.0)), static_cast<float>(s[1].num(1.0)), static_cast<float>(s[2].num(1.0)));
    }
    return T * R * S;
}

void downsample_2x(TextureImage& img) {
    int nw = std::max(1, img.width / 2);
    int nh = std::max(1, img.height / 2);
    std::vector<std::uint8_t> dst(static_cast<std::size_t>(nw) * nh * 4, 0);
    for (int y = 0; y < nh; ++y) {
        int sy0 = std::min(y * 2, img.height - 1);
        int sy1 = std::min(y * 2 + 1, img.height - 1);
        for (int x = 0; x < nw; ++x) {
            int sx0 = std::min(x * 2, img.width - 1);
            int sx1 = std::min(x * 2 + 1, img.width - 1);
            const std::uint8_t* p00 = &img.rgba[(sy0 * img.width + sx0) * 4];
            const std::uint8_t* p10 = &img.rgba[(sy0 * img.width + sx1) * 4];
            const std::uint8_t* p01 = &img.rgba[(sy1 * img.width + sx0) * 4];
            const std::uint8_t* p11 = &img.rgba[(sy1 * img.width + sx1) * 4];
            std::uint8_t* d = &dst[(y * nw + x) * 4];
            for (int c = 0; c < 4; ++c) {
                d[c] = static_cast<std::uint8_t>((p00[c] + p10[c] + p01[c] + p11[c] + 2) >> 2);
            }
        }
    }
    img.width = nw;
    img.height = nh;
    img.rgba.swap(dst);
}

bool decode_gltf_image(
    const JsonVal& root,
    const std::vector<std::uint8_t>& bin,
    int img_idx,
    TextureImage& out_img)
{
    const auto& images = root.get("images");
    const auto& buffer_views = root.get("bufferViews");
    if (img_idx < 0 || images.type != JsonVal::Array || static_cast<std::size_t>(img_idx) >= images.arr.size())
        return false;

    const auto& img_obj = images.arr[img_idx];
    int bv_idx = img_obj.get("bufferView").as_int(-1);
    if (bv_idx < 0 || buffer_views.type != JsonVal::Array || static_cast<std::size_t>(bv_idx) >= buffer_views.arr.size())
        return false;

    const auto& bv = buffer_views.arr[bv_idx];
    if (bv.get("buffer").as_int(0) != 0) return false;
    std::size_t off = static_cast<std::size_t>(std::max(0, bv.get("byteOffset").as_int(0)));
    std::size_t len = static_cast<std::size_t>(std::max(0, bv.get("byteLength").as_int(0)));
    if (len < 8 || off + len > bin.size()) return false;

    const std::uint8_t* data = bin.data() + off;
    std::string mime = img_obj.get("mimeType").str("");
    bool is_png = (mime == "image/png") || (len >= 4 && data[0] == 0x89 && data[1] == 'P' && data[2] == 'N' && data[3] == 'G');
    bool is_jpg = (mime == "image/jpeg" || mime == "image/jpg") || (len >= 2 && data[0] == 0xFF && data[1] == 0xD8);

    if (is_png) {
        SDL_IOStream* io = SDL_IOFromConstMem(data, len);
        if (!io) return false;
        SDL_Surface* surf = SDL_LoadPNG_IO(io, true);
        if (!surf) return false;
        SDL_Surface* rgba = (surf->format == SDL_PIXELFORMAT_RGBA32)
                          ? surf : SDL_ConvertSurface(surf, SDL_PIXELFORMAT_RGBA32);
        if (rgba) {
            out_img.width = rgba->w;
            out_img.height = rgba->h;
            out_img.rgba.resize(static_cast<std::size_t>(rgba->w) * rgba->h * 4);
            for (int y = 0; y < rgba->h; ++y) {
                const std::uint8_t* src_row = static_cast<const std::uint8_t*>(rgba->pixels) + y * rgba->pitch;
                std::memcpy(&out_img.rgba[static_cast<std::size_t>(y) * rgba->w * 4], src_row, static_cast<std::size_t>(rgba->w) * 4);
            }
            if (rgba != surf) SDL_DestroySurface(rgba);
        }
        SDL_DestroySurface(surf);
    } else if (is_jpg) {
#ifdef HAVE_LIBJPEG
        jpeg_decompress_struct cinfo{};
        jpeg_error_mgr jerr{};
        cinfo.err = jpeg_std_error(&jerr);
        jpeg_create_decompress(&cinfo);
        jpeg_mem_src(&cinfo, const_cast<unsigned char*>(data), static_cast<unsigned long>(len));
        if (jpeg_read_header(&cinfo, TRUE) == JPEG_HEADER_OK) {
            cinfo.out_color_space = JCS_RGB;
            jpeg_start_decompress(&cinfo);
            out_img.width = static_cast<int>(cinfo.output_width);
            out_img.height = static_cast<int>(cinfo.output_height);
            int comps = static_cast<int>(cinfo.output_components);
            out_img.rgba.assign(static_cast<std::size_t>(out_img.width) * out_img.height * 4, 255);
            std::vector<std::uint8_t> row(static_cast<std::size_t>(out_img.width) * comps);
            while (cinfo.output_scanline < cinfo.output_height) {
                int y = static_cast<int>(cinfo.output_scanline);
                JSAMPROW rp[1] = {row.data()};
                jpeg_read_scanlines(&cinfo, rp, 1);
                std::uint8_t* dst = &out_img.rgba[static_cast<std::size_t>(y) * out_img.width * 4];
                for (int x = 0; x < out_img.width; ++x) {
                    dst[x * 4 + 0] = row[x * comps + 0];
                    dst[x * 4 + 1] = (comps >= 3) ? row[x * comps + 1] : row[x * comps + 0];
                    dst[x * 4 + 2] = (comps >= 3) ? row[x * comps + 2] : row[x * comps + 0];
                    dst[x * 4 + 3] = 255;
                }
            }
            jpeg_finish_decompress(&cinfo);
        }
        jpeg_destroy_decompress(&cinfo);
#endif
    }

    if (out_img.width <= 0 || out_img.height <= 0 || out_img.rgba.empty()) return false;
    while (out_img.width > 1024 || out_img.height > 1024) {
        downsample_2x(out_img);
    }
    return true;
}

using BucketKey = std::pair<int, int>; // {alpha_cutout (0/1), mesh_texture_index (-1 if none)}
using BucketMap = std::map<BucketKey, std::vector<std::uint32_t>>;

struct TextureCache {
    std::map<int, int> gltf_img_to_mesh_tex; // -1 on failure, else index in out_mesh.textures

    int resolve_base_color_tex(
        const JsonVal& root,
        const std::vector<std::uint8_t>& bin,
        int gltf_tex_idx,
        MeshData& out_mesh)
    {
        const auto& textures = root.get("textures");
        if (gltf_tex_idx < 0 || textures.type != JsonVal::Array ||
            static_cast<std::size_t>(gltf_tex_idx) >= textures.arr.size())
            return -1;
        int img_idx = textures.arr[gltf_tex_idx].get("source").as_int(-1);
        if (img_idx < 0) return -1;

        auto it = gltf_img_to_mesh_tex.find(img_idx);
        if (it != gltf_img_to_mesh_tex.end()) return it->second;

        TextureImage decoded;
        int res = -1;
        if (decode_gltf_image(root, bin, img_idx, decoded)) {
            res = static_cast<int>(out_mesh.textures.size());
            out_mesh.textures.push_back(std::move(decoded));
        }
        gltf_img_to_mesh_tex[img_idx] = res;
        return res;
    }
};

void append_mesh_node(
    const JsonVal& root,
    const std::vector<std::uint8_t>& bin,
    int mesh_idx,
    const Mat4& world_mat,
    MeshData& out_mesh,
    TextureCache& tex_cache,
    BucketMap& buckets)
{
    const auto& meshes = root.get("meshes");
    if (mesh_idx < 0 || meshes.type != JsonVal::Array || static_cast<std::size_t>(mesh_idx) >= meshes.arr.size())
        return;

    const auto& primitives = meshes.arr[mesh_idx].get("primitives");
    if (primitives.type != JsonVal::Array) return;

    const auto& materials = root.get("materials");
    Mat4 nmat = normal_matrix_3x3(world_mat);
    // Check negative determinant (mirrored scale flips winding)
    float det3 = world_mat.m[0] * (world_mat.m[5] * world_mat.m[10] - world_mat.m[9] * world_mat.m[6])
               - world_mat.m[4] * (world_mat.m[1] * world_mat.m[10] - world_mat.m[9] * world_mat.m[2])
               + world_mat.m[8] * (world_mat.m[1] * world_mat.m[6]  - world_mat.m[5] * world_mat.m[2]);
    bool flip_winding = (det3 < 0.0f);

    for (const auto& prim : primitives.arr) {
        int mode = prim.get("mode").as_int(4); // 4 = TRIANGLES, 5 = TRIANGLE_STRIP, 6 = TRIANGLE_FAN
        if (mode != 4 && mode != 5 && mode != 6) continue;

        const auto& attrs = prim.get("attributes");
        if (!attrs.has("POSITION")) continue;

        AccessorView pos_v = resolve_accessor(root, bin, attrs.get("POSITION").as_int(-1));
        if (!pos_v.valid() || pos_v.num_comps < 3) continue;

        AccessorView nrm_v;
        bool has_nrm = false;
        if (attrs.has("NORMAL")) {
            nrm_v = resolve_accessor(root, bin, attrs.get("NORMAL").as_int(-1));
            has_nrm = nrm_v.valid() && nrm_v.count == pos_v.count && nrm_v.num_comps >= 3;
        }

        AccessorView col_v;
        bool has_vcol = false;
        if (attrs.has("COLOR_0")) {
            col_v = resolve_accessor(root, bin, attrs.get("COLOR_0").as_int(-1));
            has_vcol = col_v.valid() && col_v.count == pos_v.count && col_v.num_comps >= 3;
        }

        AccessorView uv_v;
        bool has_uv = false;
        if (attrs.has("TEXCOORD_0")) {
            uv_v = resolve_accessor(root, bin, attrs.get("TEXCOORD_0").as_int(-1));
            has_uv = uv_v.valid() && uv_v.count == pos_v.count && uv_v.num_comps >= 2;
        }

        // Material PBR baseColorTexture, baseColorFactor, alphaMode & metallic/roughness
        int mesh_tex_idx = -1;
        bool alpha_cutout = false;
        Float4 mat_col{0.58f, 0.61f, 0.65f, 1.0f};
        float metallic = 0.55f, roughness = 0.28f;
        int mat_idx = prim.get("material").as_int(-1);
        if (mat_idx >= 0 && materials.type == JsonVal::Array && static_cast<std::size_t>(mat_idx) < materials.arr.size()) {
            const auto& mat_obj = materials.arr[mat_idx];
            const auto& pbr = mat_obj.get("pbrMetallicRoughness");
            if (pbr.has("baseColorTexture")) {
                int g_tex = pbr.get("baseColorTexture").get("index").as_int(-1);
                mesh_tex_idx = tex_cache.resolve_base_color_tex(root, bin, g_tex, out_mesh);
                if (mesh_tex_idx >= 0) {
                    // glTF spec: baseColorFactor defaults to [1,1,1,1] when baseColorTexture is bound
                    mat_col = {1.0f, 1.0f, 1.0f, 1.0f};
                }
            }
            if (pbr.has("baseColorFactor") && pbr.get("baseColorFactor").arr.size() >= 3) {
                const auto& bcf = pbr.get("baseColorFactor").arr;
                mat_col.x = static_cast<float>(bcf[0].num(1.0));
                mat_col.y = static_cast<float>(bcf[1].num(1.0));
                mat_col.z = static_cast<float>(bcf[2].num(1.0));
                mat_col.w = (bcf.size() >= 4) ? static_cast<float>(bcf[3].num(1.0)) : 1.0f;
            }
            if (pbr.has("metallicFactor")) metallic = static_cast<float>(pbr.get("metallicFactor").num(0.5));
            if (pbr.has("roughnessFactor")) roughness = static_cast<float>(pbr.get("roughnessFactor").num(0.35));
            std::string amode = mat_obj.get("alphaMode").str("OPAQUE");
            if ((amode == "BLEND" || amode == "MASK") && mesh_tex_idx >= 0) {
                alpha_cutout = true;
            }
        }

        std::uint32_t base_vert = static_cast<std::uint32_t>(out_mesh.positions.size());
        out_mesh.positions.reserve(base_vert + pos_v.count);
        out_mesh.normals.reserve(base_vert + pos_v.count);
        out_mesh.colors.reserve(base_vert + pos_v.count);
        out_mesh.mat_params.reserve(base_vert + pos_v.count);
        out_mesh.uvs.reserve(base_vert + pos_v.count);

        for (std::size_t i = 0; i < pos_v.count; ++i) {
            Float3 p{pos_v.read_float(i, 0), pos_v.read_float(i, 1), pos_v.read_float(i, 2)};
            out_mesh.positions.push_back(transform_point(world_mat, p));
            if (has_nrm) {
                Float3 n{nrm_v.read_float(i, 0), nrm_v.read_float(i, 1), nrm_v.read_float(i, 2)};
                out_mesh.normals.push_back(transform_normal(nmat, n));
            } else {
                out_mesh.normals.push_back({0, 1, 0});
            }
            if (has_vcol) {
                float a = (col_v.num_comps >= 4) ? col_v.read_float(i, 3) : 1.0f;
                out_mesh.colors.push_back({
                    col_v.read_float(i, 0) * mat_col.x,
                    col_v.read_float(i, 1) * mat_col.y,
                    col_v.read_float(i, 2) * mat_col.z,
                    a * mat_col.w
                });
            } else {
                out_mesh.colors.push_back(mat_col);
            }
            out_mesh.mat_params.push_back({metallic, roughness});
            if (has_uv) {
                out_mesh.uvs.push_back({uv_v.read_float(i, 0), uv_v.read_float(i, 1)});
            } else {
                out_mesh.uvs.push_back({0.0f, 0.0f});
            }
        }

        auto& bucket_inds = buckets[{alpha_cutout ? 1 : 0, mesh_tex_idx}];
        auto push_tri = [&](std::uint32_t i0, std::uint32_t i1, std::uint32_t i2) {
            if (i0 >= pos_v.count || i1 >= pos_v.count || i2 >= pos_v.count) return;
            if (flip_winding) std::swap(i1, i2);
            bucket_inds.push_back(base_vert + i0);
            bucket_inds.push_back(base_vert + i1);
            bucket_inds.push_back(base_vert + i2);
        };

        std::vector<std::uint32_t> raw_inds;
        if (prim.has("indices")) {
            AccessorView ind_v = resolve_accessor(root, bin, prim.get("indices").as_int(-1));
            if (!ind_v.valid()) continue;
            raw_inds.resize(ind_v.count);
            for (std::size_t i = 0; i < ind_v.count; ++i) raw_inds[i] = ind_v.read_uint(i);
        } else {
            raw_inds.resize(pos_v.count);
            for (std::size_t i = 0; i < pos_v.count; ++i) raw_inds[i] = static_cast<std::uint32_t>(i);
        }

        if (mode == 4) {
            for (std::size_t i = 0; i + 2 < raw_inds.size(); i += 3) {
                push_tri(raw_inds[i], raw_inds[i + 1], raw_inds[i + 2]);
            }
        } else if (mode == 5) { // TRIANGLE_STRIP
            for (std::size_t i = 0; i + 2 < raw_inds.size(); ++i) {
                if (i & 1) push_tri(raw_inds[i + 1], raw_inds[i], raw_inds[i + 2]);
                else       push_tri(raw_inds[i], raw_inds[i + 1], raw_inds[i + 2]);
            }
        } else if (mode == 6) { // TRIANGLE_FAN
            for (std::size_t i = 1; i + 1 < raw_inds.size(); ++i) {
                push_tri(raw_inds[0], raw_inds[i], raw_inds[i + 1]);
            }
        }
    }
}

void traverse_node(
    const JsonVal& root,
    const std::vector<std::uint8_t>& bin,
    int node_idx,
    const Mat4& parent_mat,
    MeshData& out_mesh,
    TextureCache& tex_cache,
    BucketMap& buckets,
    int depth = 0)
{
    if (depth > 64) return;
    const auto& nodes = root.get("nodes");
    if (node_idx < 0 || nodes.type != JsonVal::Array || static_cast<std::size_t>(node_idx) >= nodes.arr.size())
        return;

    const auto& node = nodes.arr[node_idx];
    Mat4 world = parent_mat * node_local_matrix(node);

    if (node.has("mesh")) {
        append_mesh_node(root, bin, node.get("mesh").as_int(-1), world, out_mesh, tex_cache, buckets);
    }
    const auto& children = node.get("children");
    if (children.type == JsonVal::Array) {
        for (const auto& ch : children.arr) {
            traverse_node(root, bin, ch.as_int(-1), world, out_mesh, tex_cache, buckets, depth + 1);
        }
    }
}

} // namespace

bool load_glb_mesh(const std::string& path, MeshData& out_mesh, bool auto_normalize) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;

    in.seekg(0, std::ios::end);
    std::streamsize fsize = in.tellg();
    in.seekg(0, std::ios::beg);
    if (fsize < 12) return false;

    std::vector<std::uint8_t> raw(static_cast<std::size_t>(fsize));
    if (!in.read(reinterpret_cast<char*>(raw.data()), fsize)) return false;

    auto read_u32 = [&](std::size_t off) -> std::uint32_t {
        std::uint32_t v = 0;
        std::memcpy(&v, raw.data() + off, 4);
        return v;
    };

    std::uint32_t magic = read_u32(0);
    std::uint32_t version = read_u32(4);
    std::uint32_t total_len = read_u32(8);
    if (magic != 0x46546C67u || version != 2 || total_len > raw.size()) return false;

    std::string json_str;
    std::vector<std::uint8_t> bin_chunk;

    std::size_t offset = 12;
    while (offset + 8 <= total_len) {
        std::uint32_t chunk_len = read_u32(offset);
        std::uint32_t chunk_type = read_u32(offset + 4);
        offset += 8;
        if (offset + chunk_len > total_len) break;

        if (chunk_type == 0x4E4F534Au) { // "JSON"
            json_str.assign(reinterpret_cast<const char*>(raw.data() + offset), chunk_len);
        } else if (chunk_type == 0x004E4942u) { // "BIN\0"
            bin_chunk.assign(raw.data() + offset, raw.data() + offset + chunk_len);
        }
        offset += chunk_len;
    }

    if (json_str.empty() || bin_chunk.empty()) return false;

    JsonVal root;
    JsonParser parser(json_str.data(), json_str.size());
    if (!parser.parse(root) || root.type != JsonVal::Object) return false;

    out_mesh = MeshData{};
    out_mesh.source_name = path;

    TextureCache tex_cache;
    BucketMap buckets;

    bool traversed_scene = false;
    if (root.has("scenes") && root.get("scenes").type == JsonVal::Array && !root.get("scenes").arr.empty()) {
        int scene_idx = std::clamp(root.get("scene").as_int(0), 0, static_cast<int>(root.get("scenes").arr.size()) - 1);
        const auto& scene_nodes = root.get("scenes").arr[scene_idx].get("nodes");
        if (scene_nodes.type == JsonVal::Array) {
            traversed_scene = true;
            for (const auto& rn : scene_nodes.arr) {
                traverse_node(root, bin_chunk, rn.as_int(-1), Mat4::identity(), out_mesh, tex_cache, buckets);
            }
        }
    }

    if (!traversed_scene && root.has("meshes") && root.get("meshes").type == JsonVal::Array) {
        for (std::size_t i = 0; i < root.get("meshes").arr.size(); ++i) {
            append_mesh_node(root, bin_chunk, static_cast<int>(i), Mat4::identity(), out_mesh, tex_cache, buckets);
        }
    }

    for (auto& [key, b_inds] : buckets) {
        if (b_inds.empty()) continue;
        SubMesh sm;
        sm.index_offset = static_cast<std::uint32_t>(out_mesh.indices.size());
        sm.index_count = static_cast<std::uint32_t>(b_inds.size());
        sm.alpha_cutout = (key.first != 0);
        sm.texture_index = key.second;
        out_mesh.submeshes.push_back(sm);
        out_mesh.indices.insert(out_mesh.indices.end(), b_inds.begin(), b_inds.end());
    }

    if (out_mesh.positions.empty() || out_mesh.indices.size() < 3) return false;

    // Check if normals were mostly missing (all zero) -> trigger auto normal recomputation
    bool any_non_zero_nrm = false;
    for (const auto& n : out_mesh.normals) {
        if (n.length_sq() > 0.1f) { any_non_zero_nrm = true; break; }
    }
    if (!any_non_zero_nrm) out_mesh.normals.clear();

    finalize_mesh_bounds_and_normals(out_mesh, auto_normalize);
    return true;
}

} // namespace wt
