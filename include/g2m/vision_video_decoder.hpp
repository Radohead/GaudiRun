// SPDX-License-Identifier: Apache-2.0
// Layer 2: Zero-header dlopen LGPL-safe libavcodec/libavformat/libswscale/libavutil video frame extractor.
// Fails closed to PyAV sidecar if libraries are absent, ABI major mismatches FFmpeg 6.0,
// or avutil_configuration() contains --enable-gpl / --enable-nonfree.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <tuple>
#include <vector>

namespace g2m {

constexpr size_t kMaxVideoBytes = 128ull << 20;     // 128 MiB hard cap
constexpr double kMaxVideoDurationSec = 600.0;      // 10 min hard cap
constexpr int kMaxVideoFrames = 32;                 // absolute frame ceiling
constexpr int kMaxScanCandidates = 144;             // bounded candidate scan
constexpr int kMaxFrameDim = 4096;                  // resolution bomb guard
constexpr int kMaxVideoDecodedFrames = 6000;        // Pass 1/2 CPU DoS decoded-frame ceiling
constexpr int kMaxVideoDecodeWallMs = 30000;        // Pass 1/2 wall-clock decode deadline (ms)
constexpr int kVideoTargetTokensMin = 4096;
constexpr int kVideoTargetTokensMax = 16384;

enum class VideoDecoderBackend : uint8_t {
    Auto = 0,
    Libav = 1,
    PyAv = 2,
};

bool parse_video_decoder_backend(const std::string& s, VideoDecoderBackend& out);

// Fail-closed license guard: rejects empty/null configs and any --enable-gpl / --enable-nonfree flags.
bool is_lgpl_safe_ffmpeg_config(const char* config, std::string& out_reason);

// Verifies all four FFmpeg libraries (avutil, avcodec, avformat, swscale) pass the LGPL firewall.
[[nodiscard]] bool check_all_libav_configs_lgpl_safe(const char* avutil_cfg,
                                                     const char* avcodec_cfg,
                                                     const char* avformat_cfg,
                                                     const char* swscale_cfg,
                                                     std::string& out_reason);

// Overflow-safe in-memory AVIO seek target computation (uses checked signed addition; rejects UB/OOB).
[[nodiscard]] bool video_mem_seek_compute(size_t cur_pos, size_t total_size,
                                          int64_t offset, int whence,
                                          int64_t& out_target) noexcept;

// Matches sidecar format_frame_label(): "[Frame XX | t=MM:SS.s]" (avoids 60.0 rollover).
std::string format_video_frame_label(int index_1based, double timestamp_sec);

// Dynamic per-frame token budget keeping total video tokens within [4096, 16384].
std::pair<int, int> compute_video_per_frame_token_budget(int n_frames, int target_total_tokens = 0);

// Default frame count scaling smoothly with video duration (4..max_frames<=32).
int default_video_frame_count(double duration_sec, int max_frames);

struct VideoSelectedIndex {
    int candidate_idx = 0;
    bool is_scene_cut = false;
    float diff_score = 0.0f;
};

// Two-stage selection: ~60% uniform temporal anchors + ~40% L1 thumbnail scene-cut bonus with NMS.
std::vector<VideoSelectedIndex> select_video_two_stage_indices(
    const std::vector<double>& timestamps,
    const std::vector<std::vector<float>>& thumbs_64x36,
    int k);

struct DecodedVideoFrame {
    int index = 0;            // 1-based chronological index
    double timestamp_sec = 0.0;
    std::string label;        // "[Frame 01 | t=00:00.0]"
    int width = 0;
    int height = 0;
    bool is_scene_cut = false;
    float diff_score = 0.0f;
    std::vector<uint8_t> rgb24;  // height * width * 3
};

struct DecodedVideoPlan {
    double duration_sec = 0.0;
    double source_fps = 0.0;
    int candidates_scanned = 0;
    int per_frame_max_tokens = 0;
    int target_total_tokens = 0;
    std::string backend_used;  // "libav-lgpl"
    std::vector<DecodedVideoFrame> frames;
};

class LibavVideoDecoder {
public:
    LibavVideoDecoder();
    ~LibavVideoDecoder();
    LibavVideoDecoder(const LibavVideoDecoder&) = delete;
    LibavVideoDecoder& operator=(const LibavVideoDecoder&) = delete;

    // Dynamically loads libavutil/libavcodec/libavformat/libswscale via dlopen.
    // Checks avutil_configuration() BEFORE loading codec/format/swscale libraries.
    // If search_dirs is empty, searches standard linker names and system media FFmpeg lib directory.
    bool try_load(const std::vector<std::string>& search_dirs = {});
    void unload() noexcept;

    bool is_available() const noexcept { return loaded_; }
    const std::string& fallback_reason() const noexcept { return fallback_reason_; }
    const std::string& detected_config() const noexcept { return detected_config_; }
    const std::string& detected_license() const noexcept { return detected_license_; }
    std::tuple<int, int, int, int> major_versions() const noexcept {
        return {ver_avutil_maj_, ver_avcodec_maj_, ver_avfmt_maj_, ver_sws_maj_};
    }

    // Pure in-memory demux + decode via custom AVIOContext (0 temp files on disk).
    // On missing/GPL library or ABI mismatch, sets out_fallback_to_pyav = true and returns false.
    bool extract_frames(const uint8_t* data, size_t len,
                        int max_frames, int target_total_tokens,
                        DecodedVideoPlan& out, std::string& err,
                        bool& out_fallback_to_pyav,
                        double max_duration_sec = kMaxVideoDurationSec,
                        int max_side = 1280,
                        int max_decoded_frames = kMaxVideoDecodedFrames,
                        int max_decode_wall_ms = kMaxVideoDecodeWallMs);

private:
    struct DynApi;
    DynApi* api_ = nullptr;
    bool loaded_ = false;
    std::string fallback_reason_;
    std::string detected_config_;
    std::string detected_license_;
    int ver_avutil_maj_ = 0;
    int ver_avcodec_maj_ = 0;
    int ver_avfmt_maj_ = 0;
    int ver_sws_maj_ = 0;
};

}  // namespace g2m
