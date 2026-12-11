#include "render/font_atlas.hpp"
#include <ft2build.h>
#include FT_FREETYPE_H
#include <algorithm>
#include <filesystem>

namespace wt {

bool FontAtlas::build(int pixel_height) {
    pixel_height_ = pixel_height;
    width_ = 512;
    height_ = 512;
    rgba_.assign(static_cast<std::size_t>(width_) * height_ * 4, 0);

    // Top-left 4x4 white opaque block for solid / rounded UI shapes
    for (int y = 0; y < 4; ++y) {
        for (int x = 0; x < 4; ++x) {
            std::size_t p = (static_cast<std::size_t>(y) * width_ + x) * 4;
            rgba_[p] = rgba_[p + 1] = rgba_[p + 2] = rgba_[p + 3] = 255;
        }
    }

    FT_Library ft = nullptr;
    if (FT_Init_FreeType(&ft) != 0) return false;

    const char* candidates[] = {
        "/System/Library/Fonts/SFNS.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "C:/Windows/Fonts/segoeui.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    };

    FT_Face face = nullptr;
    for (const char* path : candidates) {
        if (std::filesystem::exists(path)) {
            if (FT_New_Face(ft, path, 0, &face) == 0) break;
        }
    }
    if (!face) {
        FT_Done_FreeType(ft);
        return false;
    }

    FT_Set_Pixel_Sizes(face, 0, static_cast<FT_UInt>(pixel_height_));
    line_height_ = static_cast<float>(face->size->metrics.height >> 6);

    int pen_x = 8;
    int pen_y = 6;
    int row_h = 0;

    for (int c = 32; c < 127; ++c) {
        if (FT_Load_Char(face, static_cast<FT_ULong>(c), FT_LOAD_RENDER) != 0) continue;
        FT_GlyphSlot g = face->glyph;
        int gw = static_cast<int>(g->bitmap.width);
        int gh = static_cast<int>(g->bitmap.rows);

        if (pen_x + gw + 3 >= width_) {
            pen_x = 4;
            pen_y += row_h + 3;
            row_h = 0;
        }
        if (pen_y + gh + 3 >= height_) break;

        for (int y = 0; y < gh; ++y) {
            for (int x = 0; x < gw; ++x) {
                std::uint8_t a = g->bitmap.buffer[y * g->bitmap.pitch + x];
                std::size_t p = (static_cast<std::size_t>(pen_y + y) * width_ + (pen_x + x)) * 4;
                rgba_[p + 0] = 255;
                rgba_[p + 1] = 255;
                rgba_[p + 2] = 255;
                rgba_[p + 3] = a;
            }
        }

        GlyphInfo& info = glyphs_[c];
        info.u0 = static_cast<float>(pen_x) / width_;
        info.v0 = static_cast<float>(pen_y) / height_;
        info.u1 = static_cast<float>(pen_x + gw) / width_;
        info.v1 = static_cast<float>(pen_y + gh) / height_;
        info.w = static_cast<float>(gw);
        info.h = static_cast<float>(gh);
        info.bearing_x = static_cast<float>(g->bitmap_left);
        info.bearing_y = static_cast<float>(g->bitmap_top);
        info.advance = static_cast<float>(g->advance.x >> 6);

        pen_x += gw + 3;
        row_h = std::max(row_h, gh);
    }

    FT_Done_Face(face);
    FT_Done_FreeType(ft);
    return true;
}

const GlyphInfo& FontAtlas::glyph(char c) const {
    unsigned char uc = static_cast<unsigned char>(c);
    if (uc < 32 || uc >= 127) uc = ' ';
    return glyphs_[uc];
}

float FontAtlas::measure_width(const std::string& text, float scale) const {
    float w = 0.0f;
    for (char c : text) w += glyph(c).advance * scale;
    return w;
}

} // namespace wt
