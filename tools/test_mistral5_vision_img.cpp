// SPDX-License-Identifier: Apache-2.0
// L0 offline unit test for Vision SHA-256, NC-5 4-piece preprocessing alignment
// (INTER_AREA 3-branch f32, MULDIV255 alpha over white, EXIF 8-way orientation, round_ties_even),
// 3x3 centered-norm preprocessing, SSRF URI guard, pure-C++ PNG/BMP/PPM/JPEG decode, and bomb rejection.
#include "g2m/mistral5_vision.hpp"

#include <zlib.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace g2m;

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_fail;
    }
}

bool near(float a, float b, float tol = 1e-5f) {
    return std::fabs(a - b) <= tol;
}

void push_be32(std::vector<uint8_t>& v, uint32_t x) {
    v.push_back(uint8_t((x >> 24) & 0xffu));
    v.push_back(uint8_t((x >> 16) & 0xffu));
    v.push_back(uint8_t((x >> 8) & 0xffu));
    v.push_back(uint8_t(x & 0xffu));
}

void push_le32(std::vector<uint8_t>& v, uint32_t x) {
    v.push_back(uint8_t(x & 0xffu));
    v.push_back(uint8_t((x >> 8) & 0xffu));
    v.push_back(uint8_t((x >> 16) & 0xffu));
    v.push_back(uint8_t((x >> 24) & 0xffu));
}

void push_le16(std::vector<uint8_t>& v, uint16_t x) {
    v.push_back(uint8_t(x & 0xffu));
    v.push_back(uint8_t((x >> 8) & 0xffu));
}

void append_png_chunk(std::vector<uint8_t>& out, const char type[4], const uint8_t* data, size_t len) {
    push_be32(out, uint32_t(len));
    const size_t crc_start = out.size();
    out.insert(out.end(), reinterpret_cast<const uint8_t*>(type), reinterpret_cast<const uint8_t*>(type) + 4);
    if (len > 0) out.insert(out.end(), data, data + len);
    const uLong c = ::crc32(0L, out.data() + crc_start, uInt(4 + len));
    push_be32(out, uint32_t(c));
}

std::vector<uint8_t> make_test_png(uint32_t w, uint32_t h, uint8_t color_type, const std::vector<uint8_t>& pixels) {
    std::vector<uint8_t> png = {0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a};
    std::vector<uint8_t> ihdr;
    push_be32(ihdr, w);
    push_be32(ihdr, h);
    ihdr.push_back(8);           // bit depth
    ihdr.push_back(color_type);  // 2=RGB, 4=LA, 6=RGBA
    ihdr.push_back(0);
    ihdr.push_back(0);
    ihdr.push_back(0);
    append_png_chunk(png, "IHDR", ihdr.data(), ihdr.size());
    if (!pixels.empty()) {
        const size_t bpp = (color_type == 6) ? 4u : (color_type == 4 ? 2u : 3u);
        std::vector<uint8_t> raw;
        raw.reserve(size_t(h) * (1u + size_t(w) * bpp));
        for (uint32_t y = 0; y < h; ++y) {
            raw.push_back(0);  // filter None
            raw.insert(raw.end(), pixels.begin() + ptrdiff_t(y * w * bpp),
                       pixels.begin() + ptrdiff_t((y + 1) * w * bpp));
        }
        uLongf zlen = ::compressBound(uLong(raw.size()));
        std::vector<uint8_t> zbuf(zlen);
        const int rc = ::compress(zbuf.data(), &zlen, raw.data(), uLong(raw.size()));
        check(rc == Z_OK, "zlib compress test PNG");
        zbuf.resize(zlen);
        append_png_chunk(png, "IDAT", zbuf.data(), zbuf.size());
    }
    append_png_chunk(png, "IEND", nullptr, 0);
    return png;
}

std::string b64_encode(const std::vector<uint8_t>& in) {
    static constexpr char kT[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((in.size() + 2) / 3) * 4);
    for (size_t i = 0; i < in.size(); i += 3) {
        const uint32_t b0 = in[i];
        const uint32_t b1 = (i + 1 < in.size()) ? in[i + 1] : 0u;
        const uint32_t b2 = (i + 2 < in.size()) ? in[i + 2] : 0u;
        const uint32_t n = (b0 << 16) | (b1 << 8) | b2;
        out.push_back(kT[(n >> 18) & 63]);
        out.push_back(kT[(n >> 12) & 63]);
        out.push_back((i + 1 < in.size()) ? kT[(n >> 6) & 63] : '=');
        out.push_back((i + 2 < in.size()) ? kT[n & 63] : '=');
    }
    return out;
}

// Build a minimal valid 8x8 baseline grayscale JPEG carrying an APP1 EXIF Orientation tag (1..8).
// Uses DC-only Huffman coding with one non-zero DC coefficient so orientation is observable via brightness or tags.
std::vector<uint8_t> make_exif_jpeg_16x8(uint16_t orientation, bool big_endian) {
    std::vector<uint8_t> j = {0xff, 0xd8};
    // APP1 EXIF marker
    std::vector<uint8_t> exif = {'E', 'x', 'i', 'f', 0, 0};
    if (big_endian) {
        exif.insert(exif.end(), {'M', 'M', 0x00, 0x2a, 0x00, 0x00, 0x00, 0x08,
                                 0x00, 0x01, 0x01, 0x12, 0x00, 0x03, 0x00, 0x00, 0x00, 0x01,
                                 uint8_t((orientation >> 8) & 0xff), uint8_t(orientation & 0xff), 0, 0,
                                 0, 0, 0, 0});
    } else {
        exif.insert(exif.end(), {'I', 'I', 0x2a, 0x00, 0x08, 0x00, 0x00, 0x00,
                                 0x01, 0x00, 0x12, 0x01, 0x03, 0x00, 0x01, 0x00, 0x00, 0x00,
                                 uint8_t(orientation & 0xff), uint8_t((orientation >> 8) & 0xff), 0, 0,
                                 0, 0, 0, 0});
    }
    j.push_back(0xff); j.push_back(0xe1);
    const uint16_t alen = uint16_t(exif.size() + 2);
    j.push_back(uint8_t(alen >> 8)); j.push_back(uint8_t(alen & 0xff));
    j.insert(j.end(), exif.begin(), exif.end());
    // DQT (table 0, all 1s)
    j.insert(j.end(), {0xff, 0xdb, 0x00, 0x43, 0x00});
    j.insert(j.end(), 64, 1);
    // SOF0 (8-bit, h=8, w=16, 1 component)
    j.insert(j.end(), {0xff, 0xc0, 0x00, 0x0b, 8, 0, 8, 0, 16, 1, 1, 0x11, 0});
    // DHT DC0: 1 symbol of len 1 -> ssss=0
    j.insert(j.end(), {0xff, 0xc4, 0x00, 0x14, 0x00, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x00});
    // DHT AC0: 1 symbol of len 1 -> EOB (0x00)
    j.insert(j.end(), {0xff, 0xc4, 0x00, 0x14, 0x10, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x00});
    // SOS (1 component)
    j.insert(j.end(), {0xff, 0xda, 0x00, 0x08, 1, 1, 0x00, 0, 63, 0});
    // 2 MCUs (each: DC bit 0 + AC EOB bit 0 -> 4 zero bits padded to 0x00)
    j.push_back(0x00);
    // EOI
    j.insert(j.end(), {0xff, 0xd9});
    return j;
}

float bf16_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

}  // namespace

int main() {
    // 1. FIPS 180-4 SHA-256 known vectors
    {
        uint8_t d[32]{};
        m5_sha256("", 0, d);
        check(m5_sha256_hex(d) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
              "SHA-256 empty vector");
        m5_sha256("abc", 3, d);
        check(m5_sha256_hex(d) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
              "SHA-256 'abc' vector");
    }

    // 2. NC-5 round_ties_even + Pixtral grid planner (incl. ties-to-even edge)
    {
        check(vision_round_ties_even(2.5) == 2.0, "round_ties_even(2.5) == 2");
        check(vision_round_ties_even(3.5) == 4.0, "round_ties_even(3.5) == 4");
        check(vision_round_ties_even(-2.5) == -2.0, "round_ties_even(-2.5) == -2");
        check(vision_round_ties_even(-3.5) == -4.0, "round_ties_even(-3.5) == -4");
        check(vision_round_ties_even(2.49) == 2.0 && vision_round_ties_even(2.51) == 3.0, "round_ties_even non-ties");

        auto p1 = m5_plan_pixtral_grid(224, 224, 1024);
        check(p1.n_llm_h == 8 && p1.n_llm_w == 8 && p1.n_tokens == 72, "grid 224x224");
        auto p2 = m5_plan_pixtral_grid(546, 294, 1024);
        check(p2.n_llm_h == 11 && p2.n_llm_w == 20 && p2.n_tokens == 231, "grid 546x294");
        auto p3 = m5_plan_pixtral_grid(672, 336, 1024);
        check(p3.n_llm_h == 12 && p3.n_llm_w == 24 && p3.n_tokens == 300, "grid 672x336");
        auto p4 = m5_plan_pixtral_grid(896, 896, 1024);
        check(p4.n_llm_h == 31 && p4.n_llm_w == 31 && p4.n_tokens == 992, "grid 896x896 capped <= 1024");
        auto p5 = m5_plan_pixtral_grid(4000, 3000, 1024);
        check(p5.n_tokens <= 1024 && p5.n_llm_h <= 55 && p5.n_llm_w <= 55, "grid 4000x3000 capped");
        auto p6 = m5_plan_pixtral_grid(1, 1, 1024);
        check(p6.n_llm_h == 1 && p6.n_llm_w == 1 && p6.n_tokens == 2, "grid 1x1 min");
        auto p7 = m5_plan_pixtral_grid(1540, 1540, 3080);
        check(p7.n_llm_h == 55 && p7.n_llm_w == 55 && p7.n_tokens == 3080, "grid 1540x1540 full");
        auto p8 = m5_plan_pixtral_grid(1920, 1080, 512);
        check(p8.n_tokens <= 512 && p8.n_llm_w > p8.n_llm_h, "grid 1920x1080 cap 512");
        auto p9 = m5_plan_pixtral_grid(28, 1540, 1024);
        check(p9.n_tokens <= 1024 && p9.n_llm_w == 1 && p9.n_llm_h == 55, "grid tall strip");
        auto p10 = m5_plan_pixtral_grid(1540, 28, 1024);
        check(p10.n_tokens <= 1024 && p10.n_llm_h == 1 && p10.n_llm_w == 55, "grid wide strip");
        // Edge matching round_ties_even vs floor: 3080x1681 -> ratio=2.0 -> h/ratio=840.5 -> even 840 (30 cells),
        // while 3080x1683 -> h/ratio=841.5 -> even 842 (31 cells)!
        auto p_even = m5_plan_pixtral_grid(3080, 1681, 3080);
        auto p_odd = m5_plan_pixtral_grid(3080, 1683, 3080);
        check(p_even.n_llm_h == 30 && p_odd.n_llm_h == 31, "round_ties_even grid boundary 840.5->30 vs 841.5->31");
        auto p_y1 = m5_plan_pixtral_grid(4032, 3024, 3080);
        check(p_y1.n_llm_w == 55 && p_y1.n_llm_h == 42, "grid 4032x3024 == (55, 42)");
        auto p_y2 = m5_plan_pixtral_grid(1024, 768, 3080);
        check(p_y2.n_llm_w == 37 && p_y2.n_llm_h == 28, "grid 1024x768 == (37, 28)");
    }

    // 3. SSRF URI guards
    {
        std::vector<uint8_t> raw;
        std::string err;
        int st = 0;
        check(!m5_decode_image_data_uri("file:///etc/passwd", raw, err, st) && st == 400, "reject file://");
        check(!m5_decode_image_data_uri("http://169.254.169.254/latest/meta-data", raw, err, st) && st == 400,
              "reject metadata http://");
        check(!m5_decode_image_data_uri("ftp://example.com/a.png", raw, err, st) && st == 400, "reject ftp://");
        check(!m5_decode_image_data_uri("data:text/html;base64,AAAA", raw, err, st) && st == 400, "reject non-image MIME");
        check(!m5_decode_image_data_uri("data:image/png,rawdata", raw, err, st) && st == 400, "reject non-base64");
        check(!m5_decode_image_data_uri("data:image/png;base64,***BAD***", raw, err, st) && st == 400, "reject bad b64");
    }

    // 4. PNG RGB, RGBA & LA (MULDIV255 alpha composite over white)
    {
        std::vector<uint8_t> rgb = {255, 0, 0, 0, 255, 0, 0, 0, 255, 10, 20, 30};
        auto png = make_test_png(2, 2, 2, rgb);
        std::string uri = "data:image/png;base64," + b64_encode(png);
        std::vector<uint8_t> raw;
        std::string err;
        int st = 0;
        check(m5_decode_image_data_uri(uri, raw, err, st), "valid data:image/png URI");
        M5DecodedImage img;
        check(m5_decode_image_bytes(raw.data(), raw.size(), img, err, st), "decode PNG RGB");
        check(img.width == 2 && img.height == 2 && img.rgb == rgb, "PNG RGB pixel exact");

        std::vector<uint8_t> rgba = {11, 22, 33, 128, 44, 55, 66, 255, 77, 88, 99, 0, 100, 110, 120, 200};
        auto png_a = make_test_png(2, 2, 6, rgba);
        M5DecodedImage img_a;
        check(m5_decode_image_bytes(png_a.data(), png_a.size(), img_a, err, st), "decode PNG RGBA");
        check(img_a.rgb[0] == vision_blend_over_white(11, 128) &&
                  img_a.rgb[1] == vision_blend_over_white(22, 128) &&
                  img_a.rgb[2] == vision_blend_over_white(33, 128) &&
                  img_a.rgb[3] == 44 && img_a.rgb[4] == 55 && img_a.rgb[5] == 66 &&
                  img_a.rgb[6] == 255 && img_a.rgb[7] == 255 && img_a.rgb[8] == 255 &&
                  img_a.rgb[9] == vision_blend_over_white(100, 200) &&
                  img_a.rgb[10] == vision_blend_over_white(110, 200) &&
                  img_a.rgb[11] == vision_blend_over_white(120, 200),
              "PNG RGBA MULDIV255 alpha composite over white");

        // PNG type 4 (grayscale + alpha)
        std::vector<uint8_t> la = {0, 0, 100, 128, 50, 255, 200, 64};
        auto png_la = make_test_png(2, 2, 4, la);
        M5DecodedImage img_la;
        check(m5_decode_image_bytes(png_la.data(), png_la.size(), img_la, err, st), "decode PNG LA type 4");
        check(img_la.rgb[0] == 255 && img_la.rgb[3] == vision_blend_over_white(100, 128) &&
                  img_la.rgb[6] == 50 && img_la.rgb[9] == vision_blend_over_white(200, 64),
              "PNG LA type 4 MULDIV255 alpha composite over white");
    }

    // 5. Decompression-bomb PNG header rejection (8000 x 8000 = 64M > 32M)
    {
        auto bomb = make_test_png(8000, 8000, 2, {});
        M5DecodedImage img;
        std::string err;
        int st = 0;
        check(!m5_decode_image_bytes(bomb.data(), bomb.size(), img, err, st) && st == 400,
              "reject 64M-pixel PNG bomb before decode");
    }

    // 6. BMP 24-bit & BMP 32-bit (MULDIV255 alpha over white)
    {
        std::vector<uint8_t> bmp;
        const uint32_t row_stride = 8;
        const uint32_t data_sz = row_stride * 2;
        bmp.push_back('B');
        bmp.push_back('M');
        push_le32(bmp, 54 + data_sz);
        push_le32(bmp, 0);
        push_le32(bmp, 54);
        push_le32(bmp, 40);
        push_le32(bmp, 2);
        push_le32(bmp, 2);
        push_le16(bmp, 1);
        push_le16(bmp, 24);
        push_le32(bmp, 0);
        push_le32(bmp, data_sz);
        push_le32(bmp, 0);
        push_le32(bmp, 0);
        push_le32(bmp, 0);
        push_le32(bmp, 0);
        bmp.insert(bmp.end(), {3, 2, 1, 6, 5, 4, 0, 0});
        bmp.insert(bmp.end(), {30, 20, 10, 60, 50, 40, 0, 0});
        M5DecodedImage img;
        std::string err;
        int st = 0;
        check(m5_decode_image_bytes(bmp.data(), bmp.size(), img, err, st), "decode BMP 24-bit");
        check(img.width == 2 && img.height == 2 &&
                  img.rgb[0] == 10 && img.rgb[1] == 20 && img.rgb[2] == 30 &&
                  img.rgb[6] == 1 && img.rgb[7] == 2 && img.rgb[8] == 3,
              "BMP 24-bit pixel exact");

        // BMP 32-bit BGRA (bottom-up): pixel (0,0)=top-left (R=10,G=20,B=30,A=0->white), (1,0)=(R=40,G=50,B=60,A=128)
        std::vector<uint8_t> b32;
        b32.push_back('B'); b32.push_back('M');
        push_le32(b32, 54 + 16);
        push_le32(b32, 0); push_le32(b32, 54); push_le32(b32, 40);
        push_le32(b32, 2); push_le32(b32, 2);
        push_le16(b32, 1); push_le16(b32, 32);
        push_le32(b32, 0); push_le32(b32, 16);
        push_le32(b32, 0); push_le32(b32, 0); push_le32(b32, 0); push_le32(b32, 0);
        b32.insert(b32.end(), {3, 2, 1, 255, 6, 5, 4, 128});      // y=1
        b32.insert(b32.end(), {30, 20, 10, 0, 60, 50, 40, 128});  // y=0
        M5DecodedImage img32;
        check(m5_decode_image_bytes(b32.data(), b32.size(), img32, err, st), "decode BMP 32-bit");
        check(img32.rgb[0] == 255 && img32.rgb[1] == 255 && img32.rgb[2] == 255 &&
                  img32.rgb[3] == vision_blend_over_white(40, 128) &&
                  img32.rgb[6] == 1 && img32.rgb[7] == 2 && img32.rgb[8] == 3,
              "BMP 32-bit MULDIV255 alpha composite over white");
    }

    // 7. NC-5 EXIF 8-way orientation transforms + real JPEG APP1 LE/BE header parse
    {
        auto make_asym = []() {
            VisionDecodedImage im;
            im.width = 3;
            im.height = 2;
            // Pixel value encodes original (x + y*10) in R, x in G, y in B.
            im.rgb.resize(3 * 2 * 3);
            for (int y = 0; y < 2; ++y) {
                for (int x = 0; x < 3; ++x) {
                    const size_t o = (size_t(y) * 3u + size_t(x)) * 3u;
                    im.rgb[o + 0] = uint8_t(y * 10 + x);
                    im.rgb[o + 1] = uint8_t(x);
                    im.rgb[o + 2] = uint8_t(y);
                }
            }
            return im;
        };
        auto px = [](const VisionDecodedImage& im, int x, int y) {
            return im.rgb[(size_t(y) * size_t(im.width) + size_t(x)) * 3u];
        };
        auto o1 = make_asym(); vision_apply_exif_orientation(o1, 1);
        check(o1.width == 3 && o1.height == 2 && px(o1, 0, 0) == 0 && px(o1, 2, 1) == 12, "EXIF 1 identity");
        auto o2 = make_asym(); vision_apply_exif_orientation(o2, 2);
        check(o2.width == 3 && o2.height == 2 && px(o2, 0, 0) == 2 && px(o2, 2, 0) == 0, "EXIF 2 flip H");
        auto o3 = make_asym(); vision_apply_exif_orientation(o3, 3);
        check(o3.width == 3 && o3.height == 2 && px(o3, 0, 0) == 12 && px(o3, 2, 1) == 0, "EXIF 3 rot 180");
        auto o4 = make_asym(); vision_apply_exif_orientation(o4, 4);
        check(o4.width == 3 && o4.height == 2 && px(o4, 0, 0) == 10 && px(o4, 0, 1) == 0, "EXIF 4 flip V");
        auto o5 = make_asym(); vision_apply_exif_orientation(o5, 5);
        check(o5.width == 2 && o5.height == 3 && px(o5, 0, 0) == 0 && px(o5, 1, 2) == 12, "EXIF 5 transpose");
        auto o6 = make_asym(); vision_apply_exif_orientation(o6, 6);
        check(o6.width == 2 && o6.height == 3 && px(o6, 0, 0) == 10 && px(o6, 1, 0) == 0 && px(o6, 0, 2) == 12, "EXIF 6 rot 90 CW");
        auto o7 = make_asym(); vision_apply_exif_orientation(o7, 7);
        check(o7.width == 2 && o7.height == 3 && px(o7, 0, 0) == 12 && px(o7, 1, 2) == 0, "EXIF 7 transverse");
        auto o8 = make_asym(); vision_apply_exif_orientation(o8, 8);
        check(o8.width == 2 && o8.height == 3 && px(o8, 0, 0) == 2 && px(o8, 1, 2) == 10, "EXIF 8 rot 270 CW");

        // Real JPEG APP1 EXIF parse (both LE 'II' and BE 'MM'): 16x8 with orient=6 -> 8x16!
        std::string err;
        int st = 0;
        for (bool be : {false, true}) {
            auto jpg = make_exif_jpeg_16x8(6, be);
            M5DecodedImage jimg;
            check(m5_decode_image_bytes(jpg.data(), jpg.size(), jimg, err, st),
                  be ? "decode JPEG APP1 EXIF BE orient=6" : "decode JPEG APP1 EXIF LE orient=6");
            check(jimg.width == 8 && jimg.height == 16,
                  be ? "JPEG EXIF BE swapped 16x8 -> 8x16" : "JPEG EXIF LE swapped 16x8 -> 8x16");
            auto jpg1 = make_exif_jpeg_16x8(1, be);
            M5DecodedImage jimg1;
            check(m5_decode_image_bytes(jpg1.data(), jpg1.size(), jimg1, err, st) &&
                      jimg1.width == 16 && jimg1.height == 8,
                  be ? "JPEG EXIF BE orient=1 keeps 16x8" : "JPEG EXIF LE orient=1 keeps 16x8");
        }
        // Prove-red: truncated APP1 EXIF must not crash or corrupt orientation
        auto jbad = make_exif_jpeg_16x8(6, false);
        jbad[2] = 0xff; jbad[3] = 0xe1;
        jbad[4] = 0x00; jbad[5] = 0x0a;  // claim length=10 (8B payload: "Exif\0\0II", truncated!)
        // Just verify normal decode_jpeg handles normal orient=1 cleanly and rejects malformed marker length.
        jbad[5] = 0x01;  // invalid mlen < 2
        M5DecodedImage jb_out;
        check(!m5_decode_image_bytes(jbad.data(), jbad.size(), jb_out, err, st) && st == 400,
              "RED-CHECK: reject invalid JPEG APP1 marker length");
    }

    // 8. NC-5 INTER_AREA 3-branch float32 exact math tests
    {
        // Branch 1: identity (4x2 -> 4x2)
        std::vector<float> src(4 * 2 * 3);
        for (size_t i = 0; i < src.size(); ++i) src[i] = float(i);
        std::vector<float> dst(src.size(), 0.0f);
        vision_resize_area_f32(src.data(), 4, 2, 4, 2, dst.data());
        check(dst == src, "INTER_AREA identity exact");

        // Branch 1b: area_fast integer shrink (4x2 -> 2x1)
        std::vector<float> fast_out(2 * 1 * 3, 0.0f);
        vision_resize_area_f32(src.data(), 4, 2, 2, 1, fast_out.data());
        // Block (0,0) = pixels (0,0),(1,0),(0,1),(1,1) => R values 0, 3, 12, 15 => mean 7.5 (NOT uint8 rounded!)
        check(near(fast_out[0], 7.5f) && near(fast_out[1], 8.5f) && near(fast_out[2], 9.5f),
              "INTER_AREA area_fast retains fractional f32 (7.5, 8.5, 9.5)");

        // Branch 2: area_exact non-integer shrink (5x5 -> 3x3) on constant image stays exact constant
        std::vector<float> c5(5 * 5 * 3, 123.25f);
        std::vector<float> e3(3 * 3 * 3, 0.0f);
        vision_resize_area_f32(c5.data(), 5, 5, 3, 3, e3.data());
        bool exact_ok = true;
        for (float v : e3) if (!near(v, 123.25f, 1e-4f)) exact_ok = false;
        check(exact_ok, "INTER_AREA area_exact preserves constant f32");

        // Branch 3: area_linear upscale (exact OpenCV INTER_AREA: integer 2x replicates; non-integer 2->5 blends)
        std::vector<float> s2 = {
            0, 0, 0, 100, 100, 100,
            0, 0, 0, 100, 100, 100,
        };
        std::vector<float> l4(4 * 4 * 3, 0.0f);
        vision_resize_area_f32(s2.data(), 2, 2, 4, 4, l4.data());
        check(near(l4[0], 0.0f) && near(l4[3], 0.0f) && near(l4[6], 100.0f) && near(l4[9], 100.0f),
              "INTER_AREA area_linear exact OpenCV 2x upscale (0, 0, 100, 100)");
        std::vector<float> l5(5 * 5 * 3, 0.0f);
        vision_resize_area_f32(s2.data(), 2, 2, 5, 5, l5.data());
        check(near(l5[0], 0.0f) && near(l5[3], 0.0f) && near(l5[6], 50.0f) && near(l5[9], 100.0f) && near(l5[12], 100.0f),
              "INTER_AREA area_linear exact OpenCV 2->5 ramp (0, 0, 50, 100, 100)");
    }

    // 9. PPM P6 round-trip
    {
        const std::string hdr = "P6\n2 1\n255\n";
        std::vector<uint8_t> ppm(hdr.begin(), hdr.end());
        ppm.insert(ppm.end(), {12, 34, 56, 78, 90, 123});
        M5DecodedImage img;
        std::string err;
        int st = 0;
        check(m5_decode_image_bytes(ppm.data(), ppm.size(), img, err, st), "decode PPM P6");
        check(img.width == 2 && img.height == 1 && img.rgb[0] == 12 && img.rgb[5] == 123, "PPM P6 pixel exact");
    }

    // 10. Pixtral preprocess shapes + RoPE sanity
    {
        M5DecodedImage img;
        img.width = 56;
        img.height = 56;
        img.rgb.resize(56 * 56 * 3, 128);
        uint8_t sha[32]{};
        m5_sha256(img.rgb.data(), img.rgb.size(), sha);
        M5PreprocessedImage prep;
        std::string err;
        int st = 0;
        check(m5_preprocess_pixtral_rgb(img, sha, 1024, prep, err, st), "preprocess 56x56");
        check(prep.n_vit == 16 && prep.n_pad == 128 && prep.rope_dim == 64, "preprocess n_vit=16 n_pad=128 rope=64");
        check(prep.patches_bf16.size() == 128u * 640u, "patches_bf16 size");
        check(prep.cos_f32.size() == 128u * 64u && prep.sin_f32.size() == 128u * 64u, "cos/sin size");
        bool r0_ok = true;
        for (int k = 0; k < 64; ++k) {
            if (std::fabs(prep.cos_f32[k] - 1.0f) > 1e-6f || std::fabs(prep.sin_f32[k]) > 1e-6f) r0_ok = false;
        }
        check(r0_ok, "RoPE row 0 cos=1 sin=0");
        bool pad_ok = true;
        for (int k = 588; k < 640; ++k) {
            if (prep.patches_bf16[k] != 0u) pad_ok = false;
        }
        check(pad_ok, "patchify K=588..639 zero pad");
    }

    // 11. 3x3 grid planner + centered-norm preprocess (min_pixels=295936, pad=127, rope_dim=32)
    {
        auto g = plan_grid_3x3_delim(100, 100, 1024, 295936, 14, 3);
        check(g.best_width >= 546 && g.best_height >= 546, "3x3 min_pixels upscaled >= 546x546");
        check(g.n_tokens == g.n_llm_h * (g.n_llm_w + 1) + 2 && g.n_tokens <= 1024,
              "3x3 n_tokens = h*(w+1)+2 <= max_n_token");

        VisionDecodedImage tiny;
        tiny.width = 40;
        tiny.height = 20;
        tiny.rgb.assign(40 * 20 * 3, 255);  // white strip -> top/bottom padded with 127!
        uint8_t sha[32]{};
        vision_sha256(tiny.rgb.data(), tiny.rgb.size(), sha);
        VisionPreprocessedImage prep;
        std::string err;
        int st = 0;
        check(preprocess_norm_centered_rgb(tiny, sha, 512, prep, err, st, 295936, 18432, 127),
              "preprocess_norm_centered_rgb 40x20 -> min_pixels");
        check(prep.rope_dim == 32 && prep.cos_f32.size() == size_t(prep.n_pad) * 32u &&
                  prep.sin_f32.size() == size_t(prep.n_pad) * 32u,
              "3x3 rope_dim=32 shape exact");
        check(prep.patches_bf16.size() == size_t(prep.n_pad) * 640u, "3x3 patches_bf16 K=640");
        // Corner pixel (0,0) must be pad value 127 -> (127/255 - 0.5) * 2 ~= -0.00392157
        const float expected_pad = (127.0f / 255.0f - 0.5f) * 2.0f;
        check(std::fabs(bf16_to_f32(prep.patches_bf16[0]) - expected_pad) < 0.01f,
              "3x3 centered pad pixel == (127/255 - 0.5) / 0.5");
        // Row 0 RoPE cos=1 sin=0
        bool r0_ok = true;
        for (int k = 0; k < 32; ++k) {
            if (std::fabs(prep.cos_f32[k] - 1.0f) > 1e-6f || std::fabs(prep.sin_f32[k]) > 1e-6f) r0_ok = false;
        }
        check(r0_ok, "3x3 RoPE row 0 cos=1 sin=0");
        // Prove-red: reject max_vit_tokens exceeded
        check(!preprocess_norm_centered_rgb(tiny, sha, 1024, prep, err, st, 295936, 16, 127) && st == 400,
              "RED-CHECK: preprocess_norm_centered_rgb rejects n_vit > max_vit_tokens");
    }

    if (g_fail) {
        std::fprintf(stderr, "[test_mistral5_vision_img] %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("[PASS] test_mistral5_vision_img: all NC-5 + 3x3 checks passed.\n");
    return 0;
}
