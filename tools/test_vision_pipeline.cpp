// SPDX-License-Identifier: Apache-2.0
// L0 Pure-CPU Unit Test for Layer-2 g2m_vision (zero g2m_dsv41 / g2m_mistral5 dependencies).
// Covers VisionTowerSpec, Stream borrowed-scratch fail-closed assertions, tail-row NaN zero guard,
// Schmitt hysteresis microbatch interleave control law, and zero-header dlopen libavcodec GPL rejection.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "g2m/vision_encoder.hpp"
#include "g2m/vision_video_decoder.hpp"

#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#ifdef __linux__
#include <unistd.h>
#endif

using namespace g2m;

namespace {

std::string b64_encode(const std::vector<uint8_t>& in) {
    static const char kTbl[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((in.size() + 2) / 3) * 4);
    for (size_t i = 0; i < in.size(); i += 3) {
        const uint32_t a = in[i];
        const uint32_t b = (i + 1 < in.size()) ? in[i + 1] : 0u;
        const uint32_t c = (i + 2 < in.size()) ? in[i + 2] : 0u;
        const uint32_t t = (a << 16) | (b << 8) | c;
        out.push_back(kTbl[(t >> 18) & 63]);
        out.push_back(kTbl[(t >> 12) & 63]);
        out.push_back((i + 1 < in.size()) ? kTbl[(t >> 6) & 63] : '=');
        out.push_back((i + 2 < in.size()) ? kTbl[t & 63] : '=');
    }
    return out;
}

std::vector<uint8_t> make_ppm(int w, int h) {
    const std::string hdr = "P6\n" + std::to_string(w) + " " + std::to_string(h) + "\n255\n";
    std::vector<uint8_t> buf(hdr.begin(), hdr.end());
    buf.resize(hdr.size() + size_t(w) * size_t(h) * 3u);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t o = hdr.size() + (size_t(y) * size_t(w) + size_t(x)) * 3u;
            buf[o + 0] = uint8_t((x * 7) & 255);
            buf[o + 1] = uint8_t((y * 11) & 255);
            buf[o + 2] = uint8_t((x + y) & 255);
        }
    }
    return buf;
}

void test_sha256_and_url_helpers() {
    uint8_t dig[32]{};
    vision_sha256("abc", 3, dig);
    assert(vision_sha256_hex(dig) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

    std::string bundle;
    assert(parse_hpu_vision_arg("hpu", "/m/vision.bin", bundle) && bundle == "/m/vision.bin");
    assert(parse_hpu_vision_arg("HPU:///custom/v.bin", "/m/vision.bin", bundle) && bundle == "/custom/v.bin");
    assert(parse_hpu_vision_arg("hpu://", "/m/vision.bin", bundle) && bundle == "/m/vision.bin");
    assert(!parse_hpu_vision_arg("http://127.0.0.1:8090", "/m/vision.bin", bundle));
    assert(is_http_vision_url("http://example.com/a.png"));
    assert(is_http_vision_url("HTTPS://example.com/a.png"));
    assert(!is_http_vision_url("data:image/png;base64,AAAA"));
    std::printf("[PASS] vision_sha256 + parse_hpu_vision_arg + is_http_vision_url\n");
}

void test_grid_decode_and_preprocess() {
    const VisionImageGridPlan g = plan_pixtral_grid(224, 224, 1024);
    assert(g.n_vit_h > 0 && g.n_vit_w > 0 && g.n_tokens == g.n_llm_h * (g.n_llm_w + 1));

    std::vector<uint8_t> raw;
    std::string err;
    int st = 0;
    assert(!decode_image_data_uri("file:///etc/passwd", raw, err, st) && st == 400);
    assert(!decode_image_data_uri("http://127.0.0.1/x.png", raw, err, st) && st == 400);

    const auto ppm = make_ppm(64, 64);
    const std::string uri = "data:image/x-portable-pixmap;base64," + b64_encode(ppm);
    assert(decode_image_data_uri(uri, raw, err, st) && raw == ppm);

    VisionDecodedImage dec;
    bool unsup = false;
    assert(decode_image_bytes(raw.data(), raw.size(), dec, err, st, &unsup));
    assert(dec.width == 64 && dec.height == 64 && dec.rgb.size() == 64u * 64u * 3u);

    uint8_t sha[32]{};
    vision_sha256(raw.data(), raw.size(), sha);
    VisionPreprocessedImage prep;
    assert(preprocess_pixtral_rgb(dec, sha, 1024, prep, err, st));
    assert(prep.n_vit > 0 && prep.n_pad >= prep.n_vit && (prep.n_pad % 128) == 0);
    assert(prep.patches_bf16.size() == size_t(prep.n_pad) * 640u);
    assert(prep.cos_f32.size() == size_t(prep.n_pad) * 64u);
    assert(prep.sin_f32.size() == size_t(prep.n_pad) * 64u);

    const std::string bomb = "P6\n10000 10000\n255\n";
    VisionDecodedImage bomb_dec;
    assert(!decode_image_bytes(reinterpret_cast<const uint8_t*>(bomb.data()), bomb.size(), bomb_dec, err, st));
    assert(st == 400);
    std::printf("[PASS] grid + SSRF reject + PPM decode + preprocess + decomp-bomb guard\n");
}

void test_tower_spec_and_borrowed_scratch_and_nan_zero() {
    std::string err;
    const auto s30 = VisionTowerSpec::make_vit_30l_2x2_tanh();
    const auto s32 = VisionTowerSpec::make_vit_32l_3x3_exact();
    assert(validate_vision_tower_spec(s30, err));
    assert(validate_vision_tower_spec(s32, err));

    // Prove-red: invalid specs must fail validation
    auto bad = s32;
    bad.head_dim = 32;
    assert(!validate_vision_tower_spec(bad, err));
    bad = s32;
    bad.downsample_ratio = 4;
    assert(!validate_vision_tower_spec(bad, err));

    // Exact RFC §1.2 byte accounting for 32L/3x3/bias/exact-GELU tower
    const auto wl = plan_vision_tower_weights(s32);
    assert(wl.raw_payload_bytes == 970536960ull);
    assert(wl.total_aligned_bytes == 970612736ull);
    assert(wl.per_layer_bytes == 25702400ull);
    assert(wl.delimiter_bytes == 30720ull);

    const auto sc_stream = plan_vision_tower_scratch(s32, 8960u, 8u, 256u, /*stream_mode=*/true);
    assert(sc_stream.encoder_peak_bytes <= (310ull << 20));
    assert(sc_stream.aligner_peak_bytes <= (200ull << 20));
    assert(sc_stream.total_bytes <= (760ull << 20));

    // VisionHpuMode CLI parsing & auto resolution
    VisionHpuMode hm = VisionHpuMode::Auto;
    assert(parse_vision_hpu_mode("auto", hm) && hm == VisionHpuMode::Auto);
    assert(parse_vision_hpu_mode("RESIDENT", hm) && hm == VisionHpuMode::Resident);
    assert(parse_vision_hpu_mode("stream", hm) && hm == VisionHpuMode::Stream);
    assert(!parse_vision_hpu_mode("invalid", hm));
    assert(resolve_vision_hpu_mode(VisionHpuMode::Auto, 4096ull << 20) == VisionHpuMode::Resident);
    assert(resolve_vision_hpu_mode(VisionHpuMode::Auto, 1644550176ull) == VisionHpuMode::Stream);
    assert(resolve_vision_hpu_mode(VisionHpuMode::Stream, 12ull << 30) == VisionHpuMode::Stream);

    // BorrowedScratchView fail-closed assertions (prove-red then prove-green)
    std::atomic<bool> in_step{true};
    BorrowedScratchView v{0x10000000ull, 760ull << 20, &in_step};
    assert(!validate_borrowed_scratch_view(v, 300ull << 20, err));  // RED: in_llm_step == true
    in_step.store(false);
    v.base_addr = 0x10000001ull;
    assert(!validate_borrowed_scratch_view(v, 300ull << 20, err));  // RED: unaligned
    v.base_addr = 0x10000000ull;
    assert(!validate_borrowed_scratch_view(v, 761ull << 20, err));  // RED: borrow > union_len
    assert(!validate_borrowed_scratch_view(v, 0ull, err));          // RED: borrow == 0
    v.in_llm_step = nullptr;
    assert(!validate_borrowed_scratch_view(v, 300ull << 20, err));  // RED: missing guard ptr
    v.in_llm_step = &in_step;
    assert(validate_borrowed_scratch_view(v, 300ull << 20, err));   // GREEN

    // Tail-row NaN poison zeroing guard
    constexpr uint32_t kH = 16, kStride = 256, kHd = 64, kPad = 128, kBucket = 256;
    std::vector<uint16_t> v_all(kH * kStride * kHd, 0x3F80u);
    for (uint32_t h = 0; h < kH; ++h) {
        for (uint32_t n = kPad; n < kBucket; ++n) {
            for (uint32_t d = 0; d < kHd; ++d) {
                v_all[(h * kStride + n) * kHd + d] = 0x7FC0u;  // inject BF16 NaN
            }
        }
    }
    assert(needs_v_tail_zero(kPad, kBucket));
    zero_tail_rows_bf16(v_all.data(), kH, kStride, kHd, kPad, kBucket);
    for (uint32_t h = 0; h < kH; ++h) {
        for (uint32_t n = 0; n < kPad; ++n) {
            assert(v_all[(h * kStride + n) * kHd] == 0x3F80u);
        }
        for (uint32_t n = kPad; n < kBucket; ++n) {
            for (uint32_t d = 0; d < kHd; ++d) {
                assert(v_all[(h * kStride + n) * kHd + d] == 0u);
            }
        }
    }
    std::printf("[PASS] VisionTowerSpec (30L+32L exact bytes) + Stream borrow fail-closed + NaN tail zero\n");
}

void test_schmitt_interleave_control_law() {
    VisionInterleaveConfig cfg;
    VisionInterleaveState st;
    assert(st.cur_b_frame == 4u);

    // No active decode -> always max_b_frame (4)
    update_vision_interleave_state(st, cfg, false, 250.0);
    assert(st.cur_b_frame == 4u);

    // 1 high-ITL step does not flap prematurely
    update_vision_interleave_state(st, cfg, true, 195.0);
    assert(st.cur_b_frame == 4u);
    // 2nd consecutive high-ITL step drops 4 -> 2 with cooldown=4
    update_vision_interleave_state(st, cfg, true, 195.0);
    assert(st.cur_b_frame == 2u && st.cooldown_remaining == 4u);
    // Next 2 high-ITL steps drop 2 -> 1
    update_vision_interleave_state(st, cfg, true, 210.0);
    update_vision_interleave_state(st, cfg, true, 210.0);
    assert(st.cur_b_frame == 1u);

    // Cannot climb back during cooldown (ticks 1..3 stay at 1); tick 4 finishes cooldown & hits streak=4 -> 2
    for (int i = 0; i < 3; ++i) update_vision_interleave_state(st, cfg, true, 90.0);
    assert(st.cur_b_frame == 1u);
    update_vision_interleave_state(st, cfg, true, 90.0);
    assert(st.cur_b_frame == 2u);
    for (int i = 0; i < 4; ++i) update_vision_interleave_state(st, cfg, true, 90.0);
    assert(st.cur_b_frame == 4u);

    // Token-budget & high-res frame capping
    assert(select_vision_microbatch_count({1500, 1500, 1500, 1500}, st, cfg, true) == 4u);
    assert(select_vision_microbatch_count({3000, 3000, 3000, 3000}, st, cfg, true) == 2u);  // 4*3000 > 8960
    assert(select_vision_microbatch_count({4096, 1000}, st, cfg, true) == 1u);             // > 3600 forces B=1
    assert(select_vision_microbatch_count({4096, 1000}, st, cfg, false) == 2u);            // idle decode allows B=2

    // 1:1 prefill turn alternation
    assert(!should_yield_to_prefill(st, true));
    assert(should_yield_to_prefill(st, true));
    assert(!should_yield_to_prefill(st, false));
    std::printf("[PASS] Schmitt hysteresis microbatch interleave control law + prefill alternation\n");
}

void test_libav_dlopen_lgpl_guard() {
    std::string reason;
    assert(!is_lgpl_safe_ffmpeg_config(nullptr, reason));
    assert(!is_lgpl_safe_ffmpeg_config("", reason));
    assert(!is_lgpl_safe_ffmpeg_config("--enable-shared --enable-gpl", reason));
    assert(!is_lgpl_safe_ffmpeg_config("--enable-shared --enable-nonfree --disable-doc", reason));
    assert(is_lgpl_safe_ffmpeg_config("--enable-shared --disable-static --disable-doc --arch=x86_64", reason));

    // Label rollover & token budget & two-stage selection
    assert(format_video_frame_label(2, 59.96) == "[Frame 02 | t=01:00.0]");
    auto b1 = compute_video_per_frame_token_budget(10, 0);
    assert(b1.second >= 4096 && b1.second <= 16384 && b1.first >= 128 && b1.first <= 768);
    auto sel = select_video_two_stage_indices({0, 1, 2, 3, 4, 5, 6, 7},
                                              {std::vector<float>(2304, 0.0f), std::vector<float>(2304, 0.0f),
                                               std::vector<float>(2304, 0.9f), std::vector<float>(2304, 0.9f),
                                               std::vector<float>(2304, 0.9f), std::vector<float>(2304, 0.9f),
                                               std::vector<float>(2304, 0.9f), std::vector<float>(2304, 0.9f)},
                                              4);
    assert(sel.size() == 4u && sel.front().candidate_idx == 0 && sel.back().candidate_idx == 7);

#ifdef __linux__
    // Real runtime dlopen PROVE-RED: build a tiny temporary libavutil.so.58 returning --enable-gpl
    const std::string tdir = "/tmp/g2m_fake_gpl_av_" + std::to_string(long(::getpid()));
    std::filesystem::create_directories(tdir);
    const std::string cpath = tdir + "/fake_avutil.c";
    const std::string sopath = tdir + "/libavutil.so.58";
    {
        std::ofstream ofs(cpath);
        ofs << "const char* avutil_configuration(void) { return \"--enable-shared --enable-gpl\"; }\n";
    }
    const std::string cmd = "cc -shared -fPIC " + cpath + " -o " + sopath;
    if (std::system(cmd.c_str()) == 0) {
        LibavVideoDecoder dec;
        assert(!dec.try_load({tdir}));
        assert(!dec.is_available());
        assert(dec.fallback_reason().find("--enable-gpl") != std::string::npos);
        std::printf("[PASS] RED-CHECK: runtime dlopen rejected synthetic --enable-gpl libavutil.so.58\n");
    }
    std::error_code ec;
    std::filesystem::remove_all(tdir, ec);

    // Probe host system LGPL libav (loads cleanly if FFmpeg 6.0 LGPL is present, else fails closed to PyAV).
    LibavVideoDecoder host_dec;
    if (host_dec.try_load()) {
        const auto [u, c, f, s] = host_dec.major_versions();
        assert(u == 58 && c == 60 && f == 60 && s == 7);
        std::string safe_reason;
        assert(is_lgpl_safe_ffmpeg_config(host_dec.detected_config().c_str(), safe_reason));
        std::printf("[PASS] Host LGPL libav loaded cleanly (%d/%d/%d/%d, license=%s)\n",
                    u, c, f, s, host_dec.detected_license().c_str());
    } else {
        std::printf("[PASS] Host libav cleanly fell back to PyAV: %s\n", host_dec.fallback_reason().c_str());
    }
#endif
}

void test_vision_pipeline_lifecycle() {
    VisionPipeline vp;
    vp.init_sidecar("", "", 5000, 3072u);
    vp.set_tower_spec(VisionTowerSpec::make_vit_32l_3x3_exact());
    vp.set_hpu_mode(VisionHpuMode::Stream);
    assert(vp.tower_spec().num_layers == 32u && vp.hpu_mode() == VisionHpuMode::Stream);
    assert(vp.backend_name() == "none" && !vp.hpu_enabled());
    assert(vp.client() != nullptr && !vp.client()->enabled());
    assert(vp.queued_job_count() == 0u);
    assert(vp.encode_count() == 0u && vp.cache_hits() == 0u && vp.cache_misses() == 0u);

    std::vector<VisionEncodedSpan> out_spans;
    std::string err, used_ep;
    int st = 0;
    bool allow_fb = false;
    assert(!vp.encode_images({VisionImageReqSpec{"data:image/png;base64,AA==", 256}},
                             out_spans, err, st, used_ep, allow_fb));
    assert(st == 500 && !allow_fb);

    vp.init_local_hook("", 5000, 3072u,
                       [&](const std::vector<VisionImageReqSpec>&, std::vector<VisionEncodedSpan>&,
                           std::string& e, int& code, std::string& ep, bool& fb) {
                           ep = "mock-hook";
                           e.clear();
                           code = 200;
                           fb = false;
                           return true;
                       },
                       "mock", "mock-hook");
    assert(vp.backend_name() == "mock" && vp.client()->enabled());
    assert(vp.drain_one_microbatch(4u) == 0u);
    vp.drain_hpu_jobs();
    vp.begin_shutdown();
    std::printf("[PASS] VisionPipeline dual-backend lifecycle + tower spec + microbatch drain + shutdown\n");
}

}  // namespace

int main() {
    test_sha256_and_url_helpers();
    test_grid_decode_and_preprocess();
    test_tower_spec_and_borrowed_scratch_and_nan_zero();
    test_schmitt_interleave_control_law();
    test_libav_dlopen_lgpl_guard();
    test_vision_pipeline_lifecycle();
    std::printf("[PASS] ALL test_vision_pipeline checks succeeded.\n");
    return 0;
}
