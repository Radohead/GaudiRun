// SPDX-License-Identifier: Apache-2.0
// Layer 2: Zero-header dlopen LGPL-safe libavcodec/libavformat/libswscale/libavutil video frame extractor.
// Uses runtime avutil_configuration() license firewall BEFORE resolving codec/format/swscale libraries.
#include "g2m/vision_video_decoder.hpp"

#include <dlfcn.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>

namespace g2m {
namespace {

constexpr int kAvMediaTypeVideo = 0;
constexpr int kAvPixFmtRgb24 = 2;
constexpr int kAvPixFmtGray8 = 8;
constexpr int kAvErrorEof = -('E' | ('O' << 8) | ('F' << 16) | (' ' << 24));
constexpr int kAvErrorEagain = -EAGAIN;
constexpr int kAvSeekSize = 0x10000;
constexpr int kAvSeekForce = 0x20000;
constexpr int kAvSeekFlagBackward = 1;
constexpr int kSwsBilinear = 2;
constexpr int64_t kAvNoptsValue = std::numeric_limits<int64_t>::min();

// Verified FFmpeg 6.0 (libavutil 58 / libavcodec 60 / libavformat 60 / libswscale 7) x86_64 LP64 offsets.
// Gated strictly on major version check (58, 60, 60, 7); any other version fails closed to PyAV.
constexpr size_t kOffFmtPb = 32;
constexpr size_t kOffFmtNbStreams = 44;
constexpr size_t kOffFmtStreams = 48;

constexpr size_t kOffStCodecPar = 16;
constexpr size_t kOffStTimeBaseNum = 32;
constexpr size_t kOffStTimeBaseDen = 36;
constexpr size_t kOffStDuration = 48;
constexpr size_t kOffStNbFrames = 56;

constexpr size_t kOffCpCodecType = 0;
constexpr size_t kOffCpCodecId = 4;
constexpr size_t kOffCpWidth = 56;
constexpr size_t kOffCpHeight = 60;

constexpr size_t kOffPktStreamIdx = 36;

constexpr size_t kOffFrData = 0;
constexpr size_t kOffFrLinesize = 64;
constexpr size_t kOffFrWidth = 104;
constexpr size_t kOffFrHeight = 108;
constexpr size_t kOffFrFormat = 116;
constexpr size_t kOffFrPts = 136;

template <typename T>
inline T read_at(const void* base, size_t off) noexcept {
    T v{};
    std::memcpy(&v, static_cast<const uint8_t*>(base) + off, sizeof(T));
    return v;
}

template <typename T>
inline void write_at(void* base, size_t off, T v) noexcept {
    std::memcpy(static_cast<uint8_t*>(base) + off, &v, sizeof(T));
}

bool contains_flag_token(const std::string& lower_cfg, const char* flag) {
    const size_t flen = std::strlen(flag);
    size_t pos = 0;
    while ((pos = lower_cfg.find(flag, pos)) != std::string::npos) {
        const bool left_ok = (pos == 0) || std::isspace(static_cast<unsigned char>(lower_cfg[pos - 1])) ||
                             lower_cfg[pos - 1] == '\'' || lower_cfg[pos - 1] == '"';
        const size_t end = pos + flen;
        const bool right_ok = (end == lower_cfg.size()) ||
                              std::isspace(static_cast<unsigned char>(lower_cfg[end])) ||
                              lower_cfg[end] == '=' || lower_cfg[end] == '\'' || lower_cfg[end] == '"';
        if (left_ok && right_ok) return true;
        pos = end;
    }
    return false;
}

struct MemBio {
    const uint8_t* data = nullptr;
    size_t size = 0;
    size_t pos = 0;
};

int mem_read_cb(void* opaque, uint8_t* buf, int buf_size) {
    auto* m = static_cast<MemBio*>(opaque);
    if (!m || buf_size <= 0 || m->pos >= m->size) return kAvErrorEof;
    const size_t rem = m->size - m->pos;
    const size_t take = std::min(rem, size_t(buf_size));
    std::memcpy(buf, m->data + m->pos, take);
    m->pos += take;
    return int(take);
}

int64_t mem_seek_cb(void* opaque, int64_t offset, int whence) {
    auto* m = static_cast<MemBio*>(opaque);
    if (!m) return -1;
    int64_t target = 0;
    if (!video_mem_seek_compute(m->pos, m->size, offset, whence, target)) return -1;
    if ((whence & kAvSeekSize) == 0) m->pos = size_t(target);
    return target;
}

template <typename Fn>
bool load_sym(void* lib, const char* name, Fn& out) {
    ::dlerror();
    void* p = ::dlsym(lib, name);
    if (!p) return false;
    out = reinterpret_cast<Fn>(p);
    return true;
}

void* try_dlopen_one(const std::vector<std::string>& search_dirs, const char* soname) {
    for (const auto& dir : search_dirs) {
        std::string full = dir;
        if (!full.empty() && full.back() != '/') full.push_back('/');
        full += soname;
        void* h = ::dlopen(full.c_str(), RTLD_LAZY | RTLD_LOCAL);
        if (h) return h;
    }
    if (!search_dirs.empty()) return nullptr;
    return ::dlopen(soname, RTLD_LAZY | RTLD_LOCAL);
}

}  // namespace

bool parse_video_decoder_backend(const std::string& s, VideoDecoderBackend& out) {
    std::string lo = s;
    for (char& c : lo) c = char(std::tolower(static_cast<unsigned char>(c)));
    if (lo == "auto") { out = VideoDecoderBackend::Auto; return true; }
    if (lo == "libav") { out = VideoDecoderBackend::Libav; return true; }
    if (lo == "pyav") { out = VideoDecoderBackend::PyAv; return true; }
    return false;
}

bool is_lgpl_safe_ffmpeg_config(const char* config, std::string& out_reason) {
    if (!config || config[0] == '\0') {
        out_reason = "avutil_configuration() returned null/empty (fail-closed)";
        return false;
    }
    std::string lo(config);
    for (char& c : lo) c = char(std::tolower(static_cast<unsigned char>(c)));
    if (contains_flag_token(lo, "--enable-gpl")) {
        out_reason = "rejected libav build containing --enable-gpl (LGPL-only policy)";
        return false;
    }
    if (contains_flag_token(lo, "--enable-nonfree")) {
        out_reason = "rejected libav build containing --enable-nonfree (LGPL-only policy)";
        return false;
    }
    out_reason.clear();
    return true;
}

bool check_all_libav_configs_lgpl_safe(const char* avutil_cfg,
                                       const char* avcodec_cfg,
                                       const char* avformat_cfg,
                                       const char* swscale_cfg,
                                       std::string& out_reason) {
    const struct {
        const char* name;
        const char* cfg;
    } libs[4] = {
        {"libavutil", avutil_cfg},
        {"libavcodec", avcodec_cfg},
        {"libavformat", avformat_cfg},
        {"libswscale", swscale_cfg},
    };
    for (const auto& lib : libs) {
        std::string sub_reason;
        if (!is_lgpl_safe_ffmpeg_config(lib.cfg, sub_reason)) {
            out_reason = std::string(lib.name) + ": " + sub_reason;
            return false;
        }
    }
    out_reason.clear();
    return true;
}

bool video_mem_seek_compute(size_t cur_pos, size_t total_size,
                            int64_t offset, int whence,
                            int64_t& out_target) noexcept {
    if (total_size > uint64_t(std::numeric_limits<int64_t>::max()) || cur_pos > total_size) return false;
    if ((whence & kAvSeekSize) != 0) {
        out_target = int64_t(total_size);
        return true;
    }
    const int w = whence & ~kAvSeekForce;
    int64_t base = 0;
    if (w == SEEK_SET) base = 0;
    else if (w == SEEK_CUR) base = int64_t(cur_pos);
    else if (w == SEEK_END) base = int64_t(total_size);
    else return false;
    int64_t target = 0;
    if (__builtin_add_overflow(base, offset, &target)) return false;
    if (target < 0 || uint64_t(target) > uint64_t(total_size)) return false;
    out_target = target;
    return true;
}

std::string format_video_frame_label(int index_1based, double timestamp_sec) {
    const double t = std::max(0.0, timestamp_sec);
    int mins = int(std::floor(t / 60.0));
    double secs = t - double(mins) * 60.0;
    double secs_r = std::round(secs * 10.0) / 10.0;
    if (secs_r >= 60.0) {
        ++mins;
        secs_r = 0.0;
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "[Frame %02d | t=%02d:%04.1f]", index_1based, mins, secs_r);
    return std::string(buf);
}

std::pair<int, int> compute_video_per_frame_token_budget(int n_frames, int target_total_tokens) {
    const int nf = std::max(1, n_frames);
    const int target = (target_total_tokens <= 0)
        ? std::max(kVideoTargetTokensMin, std::min(12288, nf * 448))
        : std::max(kVideoTargetTokensMin, std::min(kVideoTargetTokensMax, target_total_tokens));
    const int per_frame = std::max(128, std::min(768, target / nf));
    return {per_frame, target};
}

int default_video_frame_count(double duration_sec, int max_frames) {
    const int cap = std::max(1, std::min(kMaxVideoFrames, max_frames));
    if (duration_sec <= 2.0) return std::min(cap, 4);
    const int est = int(std::llround(6.0 + 2.3 * std::log2(std::max(1.0, duration_sec / 4.0))));
    return std::max(4, std::min(cap, est));
}

std::vector<VideoSelectedIndex> select_video_two_stage_indices(
    const std::vector<double>& timestamps,
    const std::vector<std::vector<float>>& thumbs_64x36,
    int k) {
    const int n = int(timestamps.size());
    std::vector<VideoSelectedIndex> out;
    if (n <= 0 || k <= 0) return out;
    auto thumb_diff = [&](int i) -> float {
        if (i <= 0 || size_t(i) >= thumbs_64x36.size()) return 0.0f;
        const auto& a = thumbs_64x36[size_t(i)];
        const auto& b = thumbs_64x36[size_t(i - 1)];
        const size_t m = std::min(a.size(), b.size());
        if (m == 0) return 0.0f;
        double acc = 0.0;
        for (size_t j = 0; j < m; ++j) acc += std::fabs(double(a[j]) - double(b[j]));
        return float(acc / double(m));
    };

    std::vector<float> diffs(size_t(n), 0.0f);
    for (int i = 1; i < n; ++i) diffs[size_t(i)] = thumb_diff(i);

    if (n <= k) {
        out.reserve(size_t(n));
        for (int i = 0; i < n; ++i) {
            out.push_back({i, diffs[size_t(i)] > 0.08f, diffs[size_t(i)]});
        }
        return out;
    }

    const int n_uniform = std::max(2, std::min(k, int(std::llround(double(k) * 0.60))));
    const double t0 = timestamps.front();
    const double t1 = timestamps.back();
    const double span = std::max(1e-6, t1 - t0);

    std::vector<bool> picked(size_t(n), false);
    std::vector<VideoSelectedIndex> chosen;
    chosen.reserve(size_t(k));
    for (int u = 0; u < n_uniform; ++u) {
        const double target_t = t0 + span * (double(u) / double(std::max(1, n_uniform - 1)));
        int best_i = 0;
        double best_d = std::fabs(timestamps[0] - target_t);
        for (int i = 1; i < n; ++i) {
            const double d = std::fabs(timestamps[size_t(i)] - target_t);
            if (d < best_d) { best_d = d; best_i = i; }
        }
        if (!picked[size_t(best_i)]) {
            picked[size_t(best_i)] = true;
            chosen.push_back({best_i, false, diffs[size_t(best_i)]});
        }
    }

    if (int(chosen.size()) < k) {
        const double min_gap = std::max(0.35, span / (double(k) * 2.2));
        std::vector<int> ranked(size_t(n - 1));
        std::iota(ranked.begin(), ranked.end(), 1);
        std::sort(ranked.begin(), ranked.end(), [&](int a, int b) {
            return diffs[size_t(a)] > diffs[size_t(b)];
        });
        for (int idx : ranked) {
            if (int(chosen.size()) >= k) break;
            if (picked[size_t(idx)]) continue;
            bool ok_gap = true;
            for (const auto& c : chosen) {
                if (std::fabs(timestamps[size_t(idx)] - timestamps[size_t(c.candidate_idx)]) < min_gap) {
                    ok_gap = false;
                    break;
                }
            }
            if (ok_gap) {
                picked[size_t(idx)] = true;
                chosen.push_back({idx, diffs[size_t(idx)] >= 0.06f, diffs[size_t(idx)]});
            }
        }
        for (int idx : ranked) {
            if (int(chosen.size()) >= k) break;
            if (picked[size_t(idx)]) continue;
            picked[size_t(idx)] = true;
            chosen.push_back({idx, diffs[size_t(idx)] >= 0.06f, diffs[size_t(idx)]});
        }
    }

    std::sort(chosen.begin(), chosen.end(), [](const VideoSelectedIndex& a, const VideoSelectedIndex& b) {
        return a.candidate_idx < b.candidate_idx;
    });
    return chosen;
}

struct LibavVideoDecoder::DynApi {
    void* h_avutil = nullptr;
    void* h_avcodec = nullptr;
    void* h_avfmt = nullptr;
    void* h_sws = nullptr;

    unsigned (*avutil_version)() = nullptr;
    const char* (*avutil_configuration)() = nullptr;
    const char* (*avutil_license)() = nullptr;
    void* (*av_malloc)(size_t) = nullptr;
    void (*av_free)(void*) = nullptr;
    void* (*av_frame_alloc)() = nullptr;
    void (*av_frame_free)(void**) = nullptr;
    void (*av_frame_unref)(void*) = nullptr;
    int (*av_opt_set_int)(void*, const char*, int64_t, int) = nullptr;

    unsigned (*avcodec_version)() = nullptr;
    const char* (*avcodec_configuration)() = nullptr;
    const void* (*avcodec_find_decoder)(int) = nullptr;
    void* (*avcodec_alloc_context3)(const void*) = nullptr;
    void (*avcodec_free_context)(void**) = nullptr;
    int (*avcodec_parameters_to_context)(void*, const void*) = nullptr;
    int (*avcodec_open2)(void*, const void*, void**) = nullptr;
    int (*avcodec_send_packet)(void*, const void*) = nullptr;
    int (*avcodec_receive_frame)(void*, void*) = nullptr;
    void (*avcodec_flush_buffers)(void*) = nullptr;
    void* (*av_packet_alloc)() = nullptr;
    void (*av_packet_free)(void**) = nullptr;
    void (*av_packet_unref)(void*) = nullptr;

    unsigned (*avformat_version)() = nullptr;
    const char* (*avformat_configuration)() = nullptr;
    void* (*avformat_alloc_context)() = nullptr;
    void (*avformat_free_context)(void*) = nullptr;
    const void* (*av_find_input_format)(const char*) = nullptr;
    int (*avformat_open_input)(void**, const char*, const void*, void**) = nullptr;
    void (*avformat_close_input)(void**) = nullptr;
    int (*avformat_find_stream_info)(void*, void**) = nullptr;
    int (*av_read_frame)(void*, void*) = nullptr;
    int (*av_seek_frame)(void*, int, int64_t, int) = nullptr;
    void* (*avio_alloc_context)(uint8_t*, int, int, void*,
                                int (*)(void*, uint8_t*, int),
                                int (*)(void*, const uint8_t*, int),
                                int64_t (*)(void*, int64_t, int)) = nullptr;
    void (*avio_context_free)(void**) = nullptr;

    unsigned (*swscale_version)() = nullptr;
    const char* (*swscale_configuration)() = nullptr;
    void* (*sws_getContext)(int, int, int, int, int, int, int, void*, void*, const double*) = nullptr;
    int (*sws_scale)(void*, const uint8_t* const*, const int*, int, int, uint8_t* const*, const int*) = nullptr;
    void (*sws_freeContext)(void*) = nullptr;
};

LibavVideoDecoder::LibavVideoDecoder() : api_(new DynApi()) {}

LibavVideoDecoder::~LibavVideoDecoder() {
    unload();
    delete api_;
    api_ = nullptr;
}

void LibavVideoDecoder::unload() noexcept {
    loaded_ = false;
    if (!api_) return;
    if (api_->h_sws) { ::dlclose(api_->h_sws); api_->h_sws = nullptr; }
    if (api_->h_avfmt) { ::dlclose(api_->h_avfmt); api_->h_avfmt = nullptr; }
    if (api_->h_avcodec) { ::dlclose(api_->h_avcodec); api_->h_avcodec = nullptr; }
    if (api_->h_avutil) { ::dlclose(api_->h_avutil); api_->h_avutil = nullptr; }
    *api_ = DynApi{};
    ver_avutil_maj_ = ver_avcodec_maj_ = ver_avfmt_maj_ = ver_sws_maj_ = 0;
}

bool LibavVideoDecoder::try_load(const std::vector<std::string>& search_dirs) {
    unload();
    detected_config_.clear();
    detected_license_.clear();
    fallback_reason_.clear();

    std::vector<std::string> dirs = search_dirs;
    if (dirs.empty()) {
        // Default probe: standard system linker paths first, then Habana media runtime dir.
        dirs = {"", "/opt/habanalabs/media/ffmpeg/lib"};
    }

    auto open_lib = [&](const char* soname) -> void* {
        for (const auto& d : dirs) {
            if (d.empty()) {
                if (void* h = ::dlopen(soname, RTLD_LAZY | RTLD_LOCAL)) return h;
            } else {
                std::string p = d;
                if (p.back() != '/') p.push_back('/');
                p += soname;
                if (void* h = ::dlopen(p.c_str(), RTLD_LAZY | RTLD_LOCAL)) return h;
            }
        }
        return nullptr;
    };

    // Step 1: Load ONLY libavutil first and enforce the LGPL-only license guard BEFORE opening codec/format.
    api_->h_avutil = !search_dirs.empty()
        ? try_dlopen_one(search_dirs, "libavutil.so.58")
        : open_lib("libavutil.so.58");
    if (!api_->h_avutil) {
        api_->h_avutil = !search_dirs.empty()
            ? try_dlopen_one(search_dirs, "libavutil.so")
            : open_lib("libavutil.so");
    }
    if (!api_->h_avutil) {
        fallback_reason_ = "libavutil shared library not found; falling back to PyAV";
        return false;
    }

    if (!load_sym(api_->h_avutil, "avutil_configuration", api_->avutil_configuration)) {
        fallback_reason_ = "libavutil missing avutil_configuration symbol (fail-closed)";
        unload();
        return false;
    }
    const char* cfg = api_->avutil_configuration();
    detected_config_ = cfg ? cfg : "";
    if (!is_lgpl_safe_ffmpeg_config(cfg, fallback_reason_)) {
        unload();
        return false;
    }

    if (load_sym(api_->h_avutil, "avutil_license", api_->avutil_license)) {
        const char* lic = api_->avutil_license();
        detected_license_ = lic ? lic : "";
    }

    bool ok = true;
    ok = ok && load_sym(api_->h_avutil, "avutil_version", api_->avutil_version);
    ok = ok && load_sym(api_->h_avutil, "av_malloc", api_->av_malloc);
    ok = ok && load_sym(api_->h_avutil, "av_free", api_->av_free);
    ok = ok && load_sym(api_->h_avutil, "av_frame_alloc", api_->av_frame_alloc);
    ok = ok && load_sym(api_->h_avutil, "av_frame_free", api_->av_frame_free);
    ok = ok && load_sym(api_->h_avutil, "av_frame_unref", api_->av_frame_unref);
    ok = ok && load_sym(api_->h_avutil, "av_opt_set_int", api_->av_opt_set_int);
    if (!ok) {
        fallback_reason_ = "libavutil missing required symbols";
        unload();
        return false;
    }
    ver_avutil_maj_ = int(api_->avutil_version() >> 16);

    api_->h_avcodec = open_lib("libavcodec.so.60");
    api_->h_avfmt = open_lib("libavformat.so.60");
    api_->h_sws = open_lib("libswscale.so.7");
    if (!api_->h_avcodec || !api_->h_avfmt || !api_->h_sws) {
        fallback_reason_ = "libavcodec.so.60 / libavformat.so.60 / libswscale.so.7 unavailable; falling back to PyAV";
        unload();
        return false;
    }

    ok = ok && load_sym(api_->h_avcodec, "avcodec_version", api_->avcodec_version);
    ok = ok && load_sym(api_->h_avcodec, "avcodec_configuration", api_->avcodec_configuration);
    ok = ok && load_sym(api_->h_avcodec, "avcodec_find_decoder", api_->avcodec_find_decoder);
    ok = ok && load_sym(api_->h_avcodec, "avcodec_alloc_context3", api_->avcodec_alloc_context3);
    ok = ok && load_sym(api_->h_avcodec, "avcodec_free_context", api_->avcodec_free_context);
    ok = ok && load_sym(api_->h_avcodec, "avcodec_parameters_to_context", api_->avcodec_parameters_to_context);
    ok = ok && load_sym(api_->h_avcodec, "avcodec_open2", api_->avcodec_open2);
    ok = ok && load_sym(api_->h_avcodec, "avcodec_send_packet", api_->avcodec_send_packet);
    ok = ok && load_sym(api_->h_avcodec, "avcodec_receive_frame", api_->avcodec_receive_frame);
    ok = ok && load_sym(api_->h_avcodec, "avcodec_flush_buffers", api_->avcodec_flush_buffers);
    ok = ok && load_sym(api_->h_avcodec, "av_packet_alloc", api_->av_packet_alloc);
    ok = ok && load_sym(api_->h_avcodec, "av_packet_free", api_->av_packet_free);
    ok = ok && load_sym(api_->h_avcodec, "av_packet_unref", api_->av_packet_unref);

    ok = ok && load_sym(api_->h_avfmt, "avformat_version", api_->avformat_version);
    ok = ok && load_sym(api_->h_avfmt, "avformat_configuration", api_->avformat_configuration);
    ok = ok && load_sym(api_->h_avfmt, "avformat_alloc_context", api_->avformat_alloc_context);
    ok = ok && load_sym(api_->h_avfmt, "avformat_free_context", api_->avformat_free_context);
    ok = ok && load_sym(api_->h_avfmt, "av_find_input_format", api_->av_find_input_format);
    ok = ok && load_sym(api_->h_avfmt, "avformat_open_input", api_->avformat_open_input);
    ok = ok && load_sym(api_->h_avfmt, "avformat_close_input", api_->avformat_close_input);
    ok = ok && load_sym(api_->h_avfmt, "avformat_find_stream_info", api_->avformat_find_stream_info);
    ok = ok && load_sym(api_->h_avfmt, "av_read_frame", api_->av_read_frame);
    ok = ok && load_sym(api_->h_avfmt, "av_seek_frame", api_->av_seek_frame);
    ok = ok && load_sym(api_->h_avfmt, "avio_alloc_context", api_->avio_alloc_context);
    ok = ok && load_sym(api_->h_avfmt, "avio_context_free", api_->avio_context_free);

    ok = ok && load_sym(api_->h_sws, "swscale_version", api_->swscale_version);
    ok = ok && load_sym(api_->h_sws, "swscale_configuration", api_->swscale_configuration);
    ok = ok && load_sym(api_->h_sws, "sws_getContext", api_->sws_getContext);
    ok = ok && load_sym(api_->h_sws, "sws_scale", api_->sws_scale);
    ok = ok && load_sym(api_->h_sws, "sws_freeContext", api_->sws_freeContext);
    if (!ok) {
        fallback_reason_ = "libav libraries missing required FFmpeg 6.0 symbols";
        unload();
        return false;
    }

    // P1-10: enforce LGPL-only firewall across ALL FOUR libraries (avutil/avcodec/avformat/swscale).
    if (!check_all_libav_configs_lgpl_safe(
            cfg,
            api_->avcodec_configuration(),
            api_->avformat_configuration(),
            api_->swscale_configuration(),
            fallback_reason_)) {
        unload();
        return false;
    }

    ver_avcodec_maj_ = int(api_->avcodec_version() >> 16);
    ver_avfmt_maj_ = int(api_->avformat_version() >> 16);
    ver_sws_maj_ = int(api_->swscale_version() >> 16);
    if (ver_avutil_maj_ != 58 || ver_avcodec_maj_ != 60 || ver_avfmt_maj_ != 60 || ver_sws_maj_ != 7) {
        fallback_reason_ = "libav ABI major mismatch (expected 58/60/60/7); failing closed to PyAV";
        unload();
        return false;
    }

    loaded_ = true;
    return true;
}

bool LibavVideoDecoder::extract_frames(const uint8_t* data, size_t len,
                                       int max_frames, int target_total_tokens,
                                       DecodedVideoPlan& out, std::string& err,
                                       bool& out_fallback_to_pyav,
                                       double max_duration_sec,
                                       int max_side,
                                       int max_decoded_frames,
                                       int max_decode_wall_ms) {
    out = DecodedVideoPlan{};
    out_fallback_to_pyav = false;
    if (!loaded_) {
        out_fallback_to_pyav = true;
        err = fallback_reason_.empty() ? "libav decoder not loaded" : fallback_reason_;
        return false;
    }
    if (!data || len == 0) {
        err = "Empty video payload";
        return false;
    }
    if (len > kMaxVideoBytes) {
        err = "Video payload exceeds 128 MiB cap";
        return false;
    }
    const int eff_max_decoded = (max_decoded_frames > 0) ? max_decoded_frames : kMaxVideoDecodedFrames;
    const int eff_max_wall_ms = (max_decode_wall_ms > 0) ? max_decode_wall_ms : kMaxVideoDecodeWallMs;
    const int64_t max_packets = std::max<int64_t>(int64_t(eff_max_decoded) * 8ll, 48000ll);
    const auto decode_deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(eff_max_wall_ms);

    MemBio bio{data, len, 0};
    constexpr int kAvioBufSize = 32768;
    uint8_t* avio_buf = static_cast<uint8_t*>(api_->av_malloc(size_t(kAvioBufSize)));
    if (!avio_buf) {
        err = "av_malloc failed for AVIO buffer";
        return false;
    }
    void* avio_ctx = api_->avio_alloc_context(avio_buf, kAvioBufSize, 0, &bio, mem_read_cb, nullptr, mem_seek_cb);
    if (!avio_ctx) {
        api_->av_free(avio_buf);
        err = "avio_alloc_context failed";
        return false;
    }
    void* fmt_ctx = api_->avformat_alloc_context();
    if (!fmt_ctx) {
        void* cur_buf = read_at<void*>(avio_ctx, 8);
        if (cur_buf) {
            api_->av_free(cur_buf);
            write_at<void*>(avio_ctx, 8, nullptr);
        }
        api_->avio_context_free(&avio_ctx);
        err = "avformat_alloc_context failed";
        return false;
    }
    write_at<void*>(fmt_ctx, kOffFmtPb, avio_ctx);

    void* codec_ctx = nullptr;
    void* pkt = nullptr;
    void* frame = nullptr;
    void* sws_thumb = nullptr;
    void* sws_rgb = nullptr;
    int sws_rgb_sw = 0, sws_rgb_sh = 0, sws_rgb_fmt = -1, sws_rgb_dw = 0, sws_rgb_dh = 0;

    auto cleanup = [&]() {
        if (sws_rgb) { api_->sws_freeContext(sws_rgb); sws_rgb = nullptr; }
        if (sws_thumb) { api_->sws_freeContext(sws_thumb); sws_thumb = nullptr; }
        if (frame) { api_->av_frame_free(&frame); }
        if (pkt) { api_->av_packet_free(&pkt); }
        if (codec_ctx) { api_->avcodec_free_context(&codec_ctx); }
        if (fmt_ctx) { api_->avformat_close_input(&fmt_ctx); }
        if (avio_ctx) {
            // avio_ctx->buffer is at offset 8 on x86_64 FFmpeg 6.0; free it before freeing AVIOContext.
            void* cur_buf = read_at<void*>(avio_ctx, 8);
            if (cur_buf) {
                api_->av_free(cur_buf);
                write_at<void*>(avio_ctx, 8, nullptr);
            }
            api_->avio_context_free(&avio_ctx);
        }
    };

    const char* sniff_fmt = nullptr;
    if (len >= 12 && std::memcmp(data + 4, "ftyp", 4) == 0) {
        sniff_fmt = "mov";
    } else if (len >= 4 && data[0] == 0x1au && data[1] == 0x45u && data[2] == 0xdfu && data[3] == 0xa3u) {
        sniff_fmt = "matroska";
    } else if (len >= 12 && std::memcmp(data, "RIFF", 4) == 0 && std::memcmp(data + 8, "AVI ", 4) == 0) {
        sniff_fmt = "avi";
    } else if (len >= 4 && std::memcmp(data, "FLV", 3) == 0 && data[3] == 1u) {
        sniff_fmt = "flv";
    } else if (len >= 4 && std::memcmp(data, "OggS", 4) == 0) {
        sniff_fmt = "ogg";
    }
    const void* input_fmt = (sniff_fmt && api_->av_find_input_format)
        ? api_->av_find_input_format(sniff_fmt)
        : nullptr;
    if (api_->avformat_open_input(&fmt_ctx, nullptr, input_fmt, nullptr) < 0) {
        cleanup();
        err = "Failed to open in-memory video container";
        return false;
    }
    if (api_->avformat_find_stream_info(fmt_ctx, nullptr) < 0) {
        cleanup();
        err = "Failed to inspect video stream info";
        return false;
    }

    const uint32_t nb_streams = read_at<uint32_t>(fmt_ctx, kOffFmtNbStreams);
    void** streams = read_at<void**>(fmt_ctx, kOffFmtStreams);
    int vidx = -1;
    void* vstream = nullptr;
    void* codecpar = nullptr;
    for (uint32_t i = 0; i < nb_streams; ++i) {
        void* st = streams[i];
        void* cp = read_at<void*>(st, kOffStCodecPar);
        if (cp && read_at<int32_t>(cp, kOffCpCodecType) == kAvMediaTypeVideo) {
            vidx = int(i);
            vstream = st;
            codecpar = cp;
            break;
        }
    }
    if (vidx < 0 || !codecpar) {
        cleanup();
        err = "Video container has no video stream";
        return false;
    }

    const int src_w = read_at<int32_t>(codecpar, kOffCpWidth);
    const int src_h = read_at<int32_t>(codecpar, kOffCpHeight);
    if (src_w <= 0 || src_h <= 0 || src_w > kMaxFrameDim || src_h > kMaxFrameDim) {
        cleanup();
        err = "Invalid or oversized video frame dimensions";
        return false;
    }

    const int codec_id = read_at<int32_t>(codecpar, kOffCpCodecId);
    const void* decoder = api_->avcodec_find_decoder(codec_id);
    if (!decoder) {
        cleanup();
        out_fallback_to_pyav = true;
        err = "No LGPL libav decoder found for video codec; falling back to PyAV";
        return false;
    }

    codec_ctx = api_->avcodec_alloc_context3(decoder);
    if (!codec_ctx || api_->avcodec_parameters_to_context(codec_ctx, codecpar) < 0) {
        cleanup();
        err = "Failed to initialize video decoder context";
        return false;
    }
    (void)api_->av_opt_set_int(codec_ctx, "thread_count", 2, 0);
    if (api_->avcodec_open2(codec_ctx, decoder, nullptr) < 0) {
        cleanup();
        out_fallback_to_pyav = true;
        err = "avcodec_open2 failed; falling back to PyAV";
        return false;
    }

    const int tb_num = read_at<int32_t>(vstream, kOffStTimeBaseNum);
    const int tb_den = read_at<int32_t>(vstream, kOffStTimeBaseDen);
    const double time_base = (tb_num > 0 && tb_den > 0) ? (double(tb_num) / double(tb_den)) : 0.001;
    const int64_t raw_dur = read_at<int64_t>(vstream, kOffStDuration);
    const int64_t nb_frames = read_at<int64_t>(vstream, kOffStNbFrames);
    double est_dur = (raw_dur != kAvNoptsValue && raw_dur > 0) ? (double(raw_dur) * time_base) : 0.0;
    const double fps = (est_dur > 0.0 && nb_frames > 0) ? (double(nb_frames) / est_dur) : 25.0;
    if (est_dur > max_duration_sec + 1.0) {
        cleanup();
        err = "Video duration exceeds cap";
        return false;
    }

    pkt = api_->av_packet_alloc();
    frame = api_->av_frame_alloc();
    if (!pkt || !frame) {
        cleanup();
        err = "Failed to allocate AVPacket/AVFrame";
        return false;
    }

    auto make_thumb = [&](void* fr, std::vector<float>& thumb_out) -> bool {
        const int w = read_at<int32_t>(fr, kOffFrWidth);
        const int h = read_at<int32_t>(fr, kOffFrHeight);
        const int fmt = read_at<int32_t>(fr, kOffFrFormat);
        if (w <= 0 || h <= 0 || w > kMaxFrameDim || h > kMaxFrameDim) return false;
        sws_thumb = api_->sws_getContext(w, h, fmt, 64, 36, kAvPixFmtGray8, kSwsBilinear, nullptr, nullptr, nullptr);
        if (!sws_thumb) return false;
        uint8_t gray[64 * 36];
        uint8_t* dst_p[4] = {gray, nullptr, nullptr, nullptr};
        int dst_ls[4] = {64, 0, 0, 0};
        const uint8_t* src_p[4] = {
            read_at<const uint8_t*>(fr, kOffFrData + 0),
            read_at<const uint8_t*>(fr, kOffFrData + 8),
            read_at<const uint8_t*>(fr, kOffFrData + 16),
            read_at<const uint8_t*>(fr, kOffFrData + 24),
        };
        const int src_ls[4] = {
            read_at<int32_t>(fr, kOffFrLinesize + 0),
            read_at<int32_t>(fr, kOffFrLinesize + 4),
            read_at<int32_t>(fr, kOffFrLinesize + 8),
            read_at<int32_t>(fr, kOffFrLinesize + 12),
        };
        api_->sws_scale(sws_thumb, src_p, src_ls, 0, h, dst_p, dst_ls);
        api_->sws_freeContext(sws_thumb);
        sws_thumb = nullptr;
        thumb_out.resize(64u * 36u);
        for (size_t i = 0; i < thumb_out.size(); ++i) thumb_out[i] = float(gray[i]) * (1.0f / 255.0f);
        return true;
    };

    auto to_rgb24 = [&](void* fr, int& out_w, int& out_h, std::vector<uint8_t>& rgb_out) -> bool {
        const int w = read_at<int32_t>(fr, kOffFrWidth);
        const int h = read_at<int32_t>(fr, kOffFrHeight);
        const int fmt = read_at<int32_t>(fr, kOffFrFormat);
        if (w <= 0 || h <= 0 || w > kMaxFrameDim || h > kMaxFrameDim) return false;
        int dw = w, dh = h;
        if (std::max(w, h) > max_side) {
            const double scale = double(max_side) / double(std::max(w, h));
            dw = std::max(16, int(std::llround(double(w) * scale)) & ~1);
            dh = std::max(16, int(std::llround(double(h) * scale)) & ~1);
        }
        if (!sws_rgb || sws_rgb_sw != w || sws_rgb_sh != h || sws_rgb_fmt != fmt ||
            sws_rgb_dw != dw || sws_rgb_dh != dh) {
            if (sws_rgb) api_->sws_freeContext(sws_rgb);
            sws_rgb = api_->sws_getContext(w, h, fmt, dw, dh, kAvPixFmtRgb24, kSwsBilinear, nullptr, nullptr, nullptr);
            sws_rgb_sw = w; sws_rgb_sh = h; sws_rgb_fmt = fmt; sws_rgb_dw = dw; sws_rgb_dh = dh;
        }
        if (!sws_rgb) return false;
        rgb_out.resize(size_t(dw) * size_t(dh) * 3u);
        uint8_t* dst_p[4] = {rgb_out.data(), nullptr, nullptr, nullptr};
        int dst_ls[4] = {dw * 3, 0, 0, 0};
        const uint8_t* src_p[4] = {
            read_at<const uint8_t*>(fr, kOffFrData + 0),
            read_at<const uint8_t*>(fr, kOffFrData + 8),
            read_at<const uint8_t*>(fr, kOffFrData + 16),
            read_at<const uint8_t*>(fr, kOffFrData + 24),
        };
        const int src_ls[4] = {
            read_at<int32_t>(fr, kOffFrLinesize + 0),
            read_at<int32_t>(fr, kOffFrLinesize + 4),
            read_at<int32_t>(fr, kOffFrLinesize + 8),
            read_at<int32_t>(fr, kOffFrLinesize + 12),
        };
        api_->sws_scale(sws_rgb, src_p, src_ls, 0, h, dst_p, dst_ls);
        out_w = dw;
        out_h = dh;
        return true;
    };

    // Single bounded sequential scan collecting up to 144 candidate thumbnails (and caching RGB for <= 64 candidates).
    const double min_step = std::max(0.25, (est_dur > 0.0) ? (est_dur / double(kMaxScanCandidates)) : 0.25);
    double next_accept_t = -1.0;
    int frame_counter = 0;
    std::vector<double> cand_times;
    std::vector<std::vector<float>> cand_thumbs;
    struct CachedRgb { int w = 0, h = 0; std::vector<uint8_t> rgb; };
    std::vector<CachedRgb> cand_rgb;
    bool hit_cap = false;

    auto handle_frame = [&](void* fr) -> bool {
        const int64_t pts = read_at<int64_t>(fr, kOffFrPts);
        const double t_cur = (pts != kAvNoptsValue) ? (double(pts) * time_base) : (double(frame_counter) / fps);
        ++frame_counter;
        if (frame_counter > eff_max_decoded) {
            err = "Video decoded frame count exceeded Pass-1 cap (" + std::to_string(eff_max_decoded) + ")";
            hit_cap = true;
            return false;
        }
        if (std::chrono::steady_clock::now() >= decode_deadline) {
            err = "Video decode wall-clock timeout exceeded during Pass-1 scan";
            hit_cap = true;
            return false;
        }
        if (t_cur > max_duration_sec + 1.0) {
            err = "Video stream duration exceeded cap during scan";
            hit_cap = true;
            return false;
        }
        if (next_accept_t < 0.0 || t_cur >= next_accept_t - 1e-3) {
            std::vector<float> th;
            if (make_thumb(fr, th)) {
                cand_times.push_back(t_cur);
                cand_thumbs.push_back(std::move(th));
                if (est_dur <= 35.0 && cand_times.size() <= 64u) {
                    CachedRgb cr;
                    if (to_rgb24(fr, cr.w, cr.h, cr.rgb)) cand_rgb.push_back(std::move(cr));
                    else cand_rgb.emplace_back();
                } else {
                    cand_rgb.emplace_back();
                }
                next_accept_t = t_cur + min_step;
            }
        }
        return int(cand_times.size()) < kMaxScanCandidates;
    };

    bool stop = false;
    int64_t pass1_pkts = 0;
    while (!stop && api_->av_read_frame(fmt_ctx, pkt) >= 0) {
        if (++pass1_pkts > max_packets ||
            ((pass1_pkts & 15) == 0 && std::chrono::steady_clock::now() >= decode_deadline)) {
            api_->av_packet_unref(pkt);
            err = "Video packet/timeout cap exceeded during Pass-1 scan";
            hit_cap = true;
            break;
        }
        if (read_at<int32_t>(pkt, kOffPktStreamIdx) == vidx) {
            if (api_->avcodec_send_packet(codec_ctx, pkt) >= 0) {
                while (api_->avcodec_receive_frame(codec_ctx, frame) >= 0) {
                    const bool keep = handle_frame(frame);
                    api_->av_frame_unref(frame);
                    if (!keep) { stop = true; break; }
                }
            }
        }
        api_->av_packet_unref(pkt);
    }
    if (!stop && !hit_cap) {
        (void)api_->avcodec_send_packet(codec_ctx, nullptr);
        while (api_->avcodec_receive_frame(codec_ctx, frame) >= 0) {
            const bool keep = handle_frame(frame);
            api_->av_frame_unref(frame);
            if (!keep) break;
        }
    }

    if (hit_cap) {
        cleanup();
        return false;
    }
    if (cand_times.empty()) {
        cleanup();
        err = "No decodable video frames found";
        return false;
    }
    if (est_dur <= 0.0) est_dur = cand_times.back();
    const double actual_dur = std::max(est_dur, cand_times.back());
    const int target_k = default_video_frame_count(actual_dur, max_frames);
    const auto selected = select_video_two_stage_indices(cand_times, cand_thumbs, target_k);

    bool all_cached = !selected.empty();
    for (const auto& s : selected) {
        if (cand_rgb[size_t(s.candidate_idx)].rgb.empty()) { all_cached = false; break; }
    }

    out.frames.reserve(selected.size());
    if (all_cached) {
        for (size_t i = 0; i < selected.size(); ++i) {
            const auto& s = selected[i];
            auto& cr = cand_rgb[size_t(s.candidate_idx)];
            DecodedVideoFrame df;
            df.index = int(i) + 1;
            df.timestamp_sec = cand_times[size_t(s.candidate_idx)];
            df.label = format_video_frame_label(df.index, df.timestamp_sec);
            df.width = cr.w;
            df.height = cr.h;
            df.is_scene_cut = s.is_scene_cut;
            df.diff_score = s.diff_score;
            df.rgb24 = std::move(cr.rgb);
            out.frames.push_back(std::move(df));
        }
    } else {
        // Re-decode selected timestamps cleanly via seek-to-start + single sequential pass.
        if (api_->av_seek_frame(fmt_ctx, vidx, 0, kAvSeekFlagBackward) < 0) {
            cleanup();
            out_fallback_to_pyav = true;
            err = "av_seek_frame(0) failed during second pass; falling back to PyAV";
            return false;
        }
        api_->avcodec_flush_buffers(codec_ctx);
        size_t want_pos = 0;
        frame_counter = 0;
        bool pass2_hit_cap = false;
        auto pick_frame = [&](void* fr) -> bool {
            const int64_t pts = read_at<int64_t>(fr, kOffFrPts);
            const double t_cur = (pts != kAvNoptsValue) ? (double(pts) * time_base) : (double(frame_counter) / fps);
            ++frame_counter;
            if (frame_counter > eff_max_decoded) {
                err = "Video decoded frame count exceeded Pass-2 cap (" + std::to_string(eff_max_decoded) + ")";
                pass2_hit_cap = true;
                return false;
            }
            if (std::chrono::steady_clock::now() >= decode_deadline) {
                err = "Video decode wall-clock timeout exceeded during Pass-2";
                pass2_hit_cap = true;
                return false;
            }
            if (want_pos < selected.size()) {
                const auto& sel = selected[want_pos];
                if (t_cur >= cand_times[size_t(sel.candidate_idx)] - 0.04) {
                    DecodedVideoFrame df;
                    if (to_rgb24(fr, df.width, df.height, df.rgb24)) {
                        df.index = int(want_pos) + 1;
                        df.timestamp_sec = t_cur;
                        df.label = format_video_frame_label(df.index, t_cur);
                        df.is_scene_cut = sel.is_scene_cut;
                        df.diff_score = sel.diff_score;
                        out.frames.push_back(std::move(df));
                        ++want_pos;
                    }
                }
            }
            return true;
        };
        int64_t pass2_pkts = 0;
        while (want_pos < selected.size() && !pass2_hit_cap && api_->av_read_frame(fmt_ctx, pkt) >= 0) {
            if (++pass2_pkts > max_packets ||
                ((pass2_pkts & 15) == 0 && std::chrono::steady_clock::now() >= decode_deadline)) {
                api_->av_packet_unref(pkt);
                err = "Video packet/timeout cap exceeded during Pass-2";
                pass2_hit_cap = true;
                break;
            }
            if (read_at<int32_t>(pkt, kOffPktStreamIdx) == vidx) {
                if (api_->avcodec_send_packet(codec_ctx, pkt) >= 0) {
                    while (want_pos < selected.size() && !pass2_hit_cap &&
                           api_->avcodec_receive_frame(codec_ctx, frame) >= 0) {
                        const bool keep = pick_frame(frame);
                        api_->av_frame_unref(frame);
                        if (!keep) break;
                    }
                }
            }
            api_->av_packet_unref(pkt);
        }
        if (want_pos < selected.size() && !pass2_hit_cap) {
            (void)api_->avcodec_send_packet(codec_ctx, nullptr);
            while (want_pos < selected.size() && !pass2_hit_cap &&
                   api_->avcodec_receive_frame(codec_ctx, frame) >= 0) {
                const bool keep = pick_frame(frame);
                api_->av_frame_unref(frame);
                if (!keep) break;
            }
        }
        if (pass2_hit_cap) {
            cleanup();
            return false;
        }
    }

    cleanup();
    if (out.frames.empty()) {
        err = "Failed to materialize video frames";
        return false;
    }
    const auto budget = compute_video_per_frame_token_budget(int(out.frames.size()), target_total_tokens);
    out.duration_sec = actual_dur;
    out.source_fps = fps;
    out.candidates_scanned = int(cand_times.size());
    out.per_frame_max_tokens = budget.first;
    out.target_total_tokens = budget.second;
    out.backend_used = "libav-lgpl";
    return true;
}

}  // namespace g2m
