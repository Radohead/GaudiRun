#pragma once

// Phase 9A: Multi-Backend Vision & Video Sidecar Client (Unix Socket + HTTP + Automatic Failover)
//   - Supports `unix:///path/to.sock` and `http://host:port` (including IPv6 `[::1]:port`) configured via CLI (0 new G2M_* env vars).
//   - Local endpoints (`unix://`, `http://127.0.0.1`, `http://localhost`, `http://[::1]`) use zero-copy `/dev/shm` transfer.
//   - Remote endpoints (`remote-gpu`, e.g. `http://<vision-host>:8091`) automatically request `"transport":"inline"`
//     (`bf16_b64`), materialize BF16 spans atomically into local `/dev/shm/g2m_vis_cli_<pid>_<seq>.bin` for zero-copy
//     multi-rank worker `mmap`, and unlink them cleanly on `release_spans()` / destruction (with dead-PID orphan sweep).
//   - Enforces strict monotonic wall-clock deadlines across connect/send/recv (slowloris defense) and decodes
//     HTTP/1.1 `Transfer-Encoding: chunked` responses.

#include "g2m/prefix_radix_cache.hpp"
#include "g2m/vision_meta_cache.hpp"

#include <nlohmann/json.hpp>

#include <arpa/inet.h>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <functional>
#include <memory>
#include <mutex>
#include <netdb.h>
#ifdef h_addr
#undef h_addr
#endif
#include <poll.h>
#include <signal.h>
#include <string>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>
#include <unordered_set>
#include <vector>

namespace g2m {

struct VisionEncodedSpan {
    int32_t n_tokens = 0;
    uint64_t n_bytes = 0;
    uint8_t sha256[32]{};
    std::string sha256_hex;
    std::string shm_path;
    bool cache_hit = false;
};

struct VisionEncodedVideoFrame {
    int index = 0;
    double timestamp_sec = 0.0;
    std::string label;
    bool is_scene_cut = false;
    VisionEncodedSpan span;
};

struct VisionEncodedVideo {
    double duration_sec = 0.0;
    int per_frame_max_tokens = 0;
    int total_vision_tokens = 0;
    std::vector<VisionEncodedVideoFrame> frames;
};

struct VisionImageReqSpec {
    std::string url;
    int max_n_token = 1024;
};

struct VisionVideoReqSpec {
    std::string url;
    int max_frames = 20;
    int target_total_tokens = 0;
};

inline bool parse_hex_sha256(const std::string& hex, uint8_t out[32]) noexcept {
    if (hex.size() != 64u) return false;
    auto nib = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
        if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
        return -1;
    };
    for (size_t i = 0; i < 32u; ++i) {
        const int hi = nib(hex[2u * i]);
        const int lo = nib(hex[2u * i + 1u]);
        if (hi < 0 || lo < 0) return false;
        out[i] = uint8_t((hi << 4) | lo);
    }
    return true;
}

inline bool is_safe_vision_shm_path(const char* p) noexcept {
    if (!p || !*p) return false;
    constexpr const char* kPrefix = "/dev/shm/g2m_vis_";
    const size_t plen = std::strlen(kPrefix);
    if (std::strncmp(p, kPrefix, plen) != 0) return false;
    if (std::strstr(p, "..") != nullptr) return false;
    for (const char* q = p + plen; *q; ++q) {
        if (*q == '/') return false;
    }
    return true;
}

inline bool is_client_local_vision_shm_path(const std::string& p) noexcept {
    constexpr const char* kCliPrefix = "/dev/shm/g2m_vis_cli_";
    return is_safe_vision_shm_path(p.c_str()) && p.rfind(kCliPrefix, 0) == 0;
}

inline bool parse_http_endpoint_host_port(const std::string& endpoint,
                                          std::string& host,
                                          std::string& port_s,
                                          std::string& host_hdr) {
    if (endpoint.rfind("http://", 0) != 0) return false;
    std::string rest = endpoint.substr(7);
    const size_t slash = rest.find('/');
    if (slash != std::string::npos) rest = rest.substr(0, slash);
    if (rest.empty() || rest.find('@') != std::string::npos) return false;
    host_hdr = rest;
    port_s = "80";
    if (rest.front() == '[') {
        const size_t rb = rest.find(']');
        if (rb == std::string::npos || rb <= 1) return false;
        host = rest.substr(1, rb - 1);
        if (rb + 1 < rest.size()) {
            if (rest[rb + 1] != ':') return false;
            port_s = rest.substr(rb + 2);
            if (port_s.empty()) return false;
        }
    } else {
        const size_t colon = rest.rfind(':');
        if (colon != std::string::npos) {
            host = rest.substr(0, colon);
            port_s = rest.substr(colon + 1);
            if (port_s.empty() || host.find(':') != std::string::npos) return false;
        } else {
            host = rest;
        }
    }
    if (host.empty() || port_s.size() > 5u) return false;
    uint32_t port_num = 0;
    for (char c : port_s) {
        if (c < '0' || c > '9') return false;
        port_num = port_num * 10u + uint32_t(c - '0');
    }
    return port_num >= 1u && port_num <= 65535u;
}

inline bool is_remote_http_endpoint(const std::string& endpoint) {
    if (endpoint.rfind("http://", 0) != 0) return false;
    std::string host, port_s, host_hdr;
    if (!parse_http_endpoint_host_port(endpoint, host, port_s, host_hdr)) return false;
    std::string hl = host;
    for (char& c : hl) c = char(std::tolower(static_cast<unsigned char>(c)));
    if (hl == "127.0.0.1" || hl == "localhost" || hl == "::1") return false;
    return true;
}

inline bool decode_base64_exact(const std::string& b64, size_t expected_bytes, std::vector<uint8_t>& out) {
    static const int8_t kDec[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    };
    out.clear();
    out.reserve(expected_bytes);
    uint32_t acc = 0;
    int bits = 0;
    int pad_seen = 0;
    for (unsigned char ch : b64) {
        if (ch == '\r' || ch == '\n' || ch == ' ' || ch == '\t') continue;
        if (ch == '=') {
            ++pad_seen;
            if (pad_seen > 2) return false;
            continue;
        }
        if (pad_seen > 0) return false;
        const int8_t v = kDec[ch];
        if (v < 0) return false;
        acc = (acc << 6) | uint32_t(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            if (out.size() >= expected_bytes) return false;
            out.push_back(uint8_t((acc >> bits) & 0xffu));
        }
    }
    if (bits >= 6) return false;
    if (bits > 0 && ((acc & ((1u << bits) - 1u)) != 0u)) return false;
    return out.size() == expected_bytes;
}

inline bool decode_http_chunked_body(const std::string& raw, std::string& out) {
    out.clear();
    size_t pos = 0;
    while (pos < raw.size()) {
        const size_t eol = raw.find("\r\n", pos);
        if (eol == std::string::npos) return false;
        std::string sz_s = raw.substr(pos, eol - pos);
        const size_t semi = sz_s.find(';');
        if (semi != std::string::npos) sz_s.resize(semi);
        while (!sz_s.empty() && (sz_s.back() == ' ' || sz_s.back() == '\t')) sz_s.pop_back();
        if (sz_s.empty()) return false;
        size_t chunk_len = 0;
        for (char c : sz_s) {
            int d = -1;
            if (c >= '0' && c <= '9') d = c - '0';
            else if (c >= 'a' && c <= 'f') d = 10 + (c - 'a');
            else if (c >= 'A' && c <= 'F') d = 10 + (c - 'A');
            else return false;
            if (chunk_len > (size_t(256u) * 1024u * 1024u) / 16u) return false;
            chunk_len = (chunk_len << 4) | size_t(d);
        }
        pos = eol + 2;
        if (chunk_len == 0) {
            return true;
        }
        if (pos + chunk_len + 2 > raw.size()) return false;
        out.append(raw, pos, chunk_len);
        pos += chunk_len;
        if (raw[pos] != '\r' || raw[pos + 1] != '\n') return false;
        pos += 2;
    }
    return false;
}

class VisionSidecarClient {
public:
    VisionSidecarClient(std::string primary_url, std::string fallback_url, int timeout_ms = 180000,
                        uint64_t hidden_dim = 5120u)
        : primary_(std::move(primary_url)),
          fallback_(std::move(fallback_url)),
          timeout_ms_(timeout_ms >= 100 ? timeout_ms : 180000),
          hidden_dim_(hidden_dim != 0u ? hidden_dim : 5120u) {
        reclaim_dead_client_shm();
    }

    ~VisionSidecarClient() {
        std::lock_guard<std::mutex> lk(cli_shm_mu_);
        for (const auto& p : cli_shm_files_) {
            (void)::unlink(p.c_str());
        }
        cli_shm_files_.clear();
    }

    // Wave P4.1: optional in-process image encoder (e.g. an HPU Direct-SCAL vision tower).
    // Invoked on the HTTP worker thread; the callback itself must serialize any device work
    // onto the engine thread. `allow_sidecar_fallback` requests a remote sidecar retry.
    using LocalImageEncoderFn = std::function<bool(
        const std::vector<VisionImageReqSpec>& specs,
        std::vector<VisionEncodedSpan>& out_spans,
        std::string& err, int& out_http_status, std::string& used_endpoint,
        bool& allow_sidecar_fallback)>;

    using LocalVideoEncoderFn = std::function<bool(
        const VisionVideoReqSpec& spec,
        VisionEncodedVideo& out_vid,
        std::string& err, int& out_http_status, std::string& used_endpoint,
        bool& allow_sidecar_fallback)>;

    // Registered once at startup (before the HTTP listener starts).
    void set_local_image_encoder(LocalImageEncoderFn fn, std::string label) {
        std::lock_guard<std::mutex> lk(local_mu_);
        local_image_encoder_ = fn;
        local_label_ = label;
        has_local_encoder_.store(bool(local_image_encoder_), std::memory_order_release);
    }

    // Optional owner-thread inline encoder (avoids self-deadlock when scheduler thread materializes tail spans).
    void set_local_image_encoder_inline(LocalImageEncoderFn fn) {
        std::lock_guard<std::mutex> lk(local_mu_);
        local_image_encoder_inline_ = std::move(fn);
    }

    void set_local_video_encoder(LocalVideoEncoderFn fn) {
        std::lock_guard<std::mutex> lk(local_mu_);
        local_video_encoder_ = std::move(fn);
        has_local_video_encoder_.store(bool(local_video_encoder_), std::memory_order_release);
    }

    // Optional raw-bytes inline image encoder for deferred materialization (skips base64 re-encode).
    using LocalRawImageEncoderFn = std::function<bool(
        const uint8_t* raw_data, size_t raw_len, int max_n_token,
        VisionEncodedSpan& out_span, std::string& err, int& out_http_status,
        std::string& used_endpoint, bool& allow_sidecar_fallback)>;

    void set_local_raw_image_encoder_inline(LocalRawImageEncoderFn fn) {
        std::lock_guard<std::mutex> lk(local_mu_);
        local_raw_img_inline_ = std::move(fn);
    }

    void set_meta_cache(std::shared_ptr<VisionMetaCache> cache) {
        std::lock_guard<std::mutex> lk(local_mu_);
        meta_cache_ = std::move(cache);
    }
    std::shared_ptr<VisionMetaCache> meta_cache() const {
        std::lock_guard<std::mutex> lk(local_mu_);
        return meta_cache_;
    }
    VisionDeferredRawBudget& deferred_raw_budget() noexcept { return deferred_raw_budget_; }
    const VisionDeferredRawBudget& deferred_raw_budget() const noexcept { return deferred_raw_budget_; }

    void note_deferred_skip() noexcept { deferred_skips_.fetch_add(1u, std::memory_order_relaxed); }
    void note_deferred_materialize() noexcept { deferred_materializes_.fetch_add(1u, std::memory_order_relaxed); }
    void note_encoder_call() noexcept { encoder_invocations_.fetch_add(1u, std::memory_order_relaxed); }
    void set_backend_info(std::string hpu_mode, std::string video_backend) {
        std::lock_guard<std::mutex> lk(local_mu_);
        hpu_mode_label_ = std::move(hpu_mode);
        video_backend_label_ = std::move(video_backend);
    }
    std::string hpu_mode_label() const {
        std::lock_guard<std::mutex> lk(local_mu_);
        return hpu_mode_label_;
    }
    std::string video_backend_label() const {
        std::lock_guard<std::mutex> lk(local_mu_);
        return video_backend_label_;
    }
    uint64_t deferred_skips() const noexcept { return deferred_skips_.load(std::memory_order_relaxed); }
    uint64_t deferred_materializes() const noexcept { return deferred_materializes_.load(std::memory_order_relaxed); }
    uint64_t encoder_invocations() const noexcept { return encoder_invocations_.load(std::memory_order_relaxed); }

    bool encode_raw_image_inline(const uint8_t* raw_data, size_t raw_len, int max_n_token,
                                 VisionEncodedSpan& out_span, std::string& err,
                                 int& out_http_status, std::string& used_endpoint) {
        LocalRawImageEncoderFn fn;
        {
            std::lock_guard<std::mutex> lk(local_mu_);
            fn = local_raw_img_inline_;
        }
        if (fn) {
            encoder_invocations_.fetch_add(1u, std::memory_order_relaxed);
            bool allow_fb = false;
            if (fn(raw_data, raw_len, max_n_token, out_span, err, out_http_status, used_endpoint, allow_fb)) {
                return true;
            }
            if (!(allow_fb && has_remote_endpoint())) return false;
            failovers_.fetch_add(1, std::memory_order_relaxed);
        }
        // Fallback: base64-encode raw bytes and call standard remote/sidecar encode_images.
        static constexpr char kB64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        std::string uri = "data:application/octet-stream;base64,";
        uri.reserve(uri.size() + ((raw_len + 2u) / 3u) * 4u);
        for (size_t i = 0; i < raw_len; i += 3u) {
            const uint32_t b0 = raw_data[i];
            const uint32_t b1 = (i + 1u < raw_len) ? raw_data[i + 1u] : 0u;
            const uint32_t b2 = (i + 2u < raw_len) ? raw_data[i + 2u] : 0u;
            const uint32_t v = (b0 << 16) | (b1 << 8) | b2;
            uri.push_back(kB64[(v >> 18) & 63u]);
            uri.push_back(kB64[(v >> 12) & 63u]);
            uri.push_back((i + 1u < raw_len) ? kB64[(v >> 6) & 63u] : '=');
            uri.push_back((i + 2u < raw_len) ? kB64[v & 63u] : '=');
        }
        std::vector<VisionEncodedSpan> spans;
        if (!encode_images({VisionImageReqSpec{std::move(uri), max_n_token}}, spans, err, out_http_status, used_endpoint) ||
            spans.empty()) {
            return false;
        }
        out_span = std::move(spans[0]);
        return true;
    }

    bool enabled() const noexcept {
        return has_local_encoder_.load(std::memory_order_acquire) || !primary_.empty() || !fallback_.empty();
    }
    const std::string& primary_endpoint() const noexcept {
        if (!primary_.empty()) return primary_;
        if (has_local_encoder_.load(std::memory_order_acquire)) return local_label_;
        return primary_;
    }
    const std::string& fallback_endpoint() const noexcept { return fallback_; }
    bool has_remote_endpoint() const noexcept { return !primary_.empty() || !fallback_.empty(); }
    uint64_t failover_count() const noexcept { return failovers_.load(std::memory_order_relaxed); }
    uint64_t request_count() const noexcept { return requests_.load(std::memory_order_relaxed); }
    uint64_t hidden_dim() const noexcept { return hidden_dim_; }

    bool encode_images(const std::vector<VisionImageReqSpec>& specs,
                       std::vector<VisionEncodedSpan>& out_spans,
                       std::string& err, int& out_http_status, std::string& used_endpoint) {
        out_spans.clear();
        if (!enabled()) {
            err = "vision sidecar is not configured (--vision-endpoint is empty)";
            out_http_status = 400;
            return false;
        }
        if (has_local_encoder_.load(std::memory_order_acquire)) {
            requests_.fetch_add(1, std::memory_order_relaxed);
            encoder_invocations_.fetch_add(1, std::memory_order_relaxed);
            bool allow_fb = false;
            if (local_image_encoder_(specs, out_spans, err, out_http_status, used_endpoint, allow_fb)) {
                return true;
            }
            if (!(allow_fb && has_remote_endpoint())) {
                if (err.empty()) err = "local vision encoder failed";
                if (out_http_status < 400 || out_http_status >= 600) out_http_status = 500;
                return false;
            }
            failovers_.fetch_add(1, std::memory_order_relaxed);
            std::fprintf(stderr, "[vision_client] local encoder '%s' failed (%s); failing over to remote vision sidecar\n",
                         local_label_.c_str(), err.c_str());
            std::fflush(stderr);
            out_spans.clear();
            err.clear();
            used_endpoint.clear();
        }
        auto make_payload = [&](const std::string& ep) {
            nlohmann::json body;
            body["images"] = nlohmann::json::array();
            for (const auto& s : specs) {
                body["images"].push_back({{"url", s.url}, {"max_n_token", s.max_n_token}});
            }
            if (is_remote_http_endpoint(ep)) body["transport"] = "inline";
            return body.dump();
        };
        nlohmann::json resp;
        if (!post_with_failover("/encode_images", make_payload, resp, err, out_http_status, used_endpoint)) {
            return false;
        }
        std::vector<std::string> created_cli_paths;
        auto cleanup_partial = [&]() {
            std::vector<std::string> all_paths = created_cli_paths;
            for (const auto& s : out_spans) {
                if (!s.shm_path.empty() && !is_client_local_vision_shm_path(s.shm_path)) {
                    all_paths.push_back(s.shm_path);
                }
            }
            if (!all_paths.empty()) release_spans(used_endpoint, all_paths);
            out_spans.clear();
        };
        try {
            const auto& arr = resp.at("spans");
            if (!arr.is_array() || arr.size() != specs.size()) {
                err = "vision sidecar returned mismatched span count";
                out_http_status = 502;
                return false;
            }
            out_spans.reserve(arr.size());
            for (const auto& it : arr) {
                VisionEncodedSpan sp;
                if (!parse_span_json(it, sp, err, created_cli_paths, hidden_dim_)) {
                    cleanup_partial();
                    out_http_status = 502;
                    return false;
                }
                out_spans.push_back(std::move(sp));
            }
        } catch (const std::exception& e) {
            cleanup_partial();
            err = std::string("malformed vision sidecar response: ") + e.what();
            out_http_status = 502;
            return false;
        }
        return true;
    }

    bool encode_video(const VisionVideoReqSpec& spec,
                      VisionEncodedVideo& out_vid,
                      std::string& err, int& out_http_status, std::string& used_endpoint) {
        out_vid = VisionEncodedVideo{};
        if (has_local_video_encoder_.load(std::memory_order_acquire)) {
            requests_.fetch_add(1, std::memory_order_relaxed);
            encoder_invocations_.fetch_add(1, std::memory_order_relaxed);
            bool allow_fb = false;
            LocalVideoEncoderFn fn;
            {
                std::lock_guard<std::mutex> lk(local_mu_);
                fn = local_video_encoder_;
            }
            if (fn && fn(spec, out_vid, err, out_http_status, used_endpoint, allow_fb)) {
                return true;
            }
            if (!(allow_fb && has_remote_endpoint())) {
                if (err.empty()) err = "local video encoder failed";
                if (out_http_status < 400 || out_http_status >= 600) out_http_status = 500;
                return false;
            }
            failovers_.fetch_add(1, std::memory_order_relaxed);
            std::fprintf(stderr, "[vision_client] local video encoder failed (%s); failing over to remote sidecar\n",
                         err.c_str());
            std::fflush(stderr);
            out_vid = VisionEncodedVideo{};
            err.clear();
            used_endpoint.clear();
        }
        if (has_local_encoder_.load(std::memory_order_acquire)) {
            if (primary_.empty() && fallback_.empty()) {
                err = "video_url requires a vision sidecar endpoint";
                out_http_status = 400;
                return false;
            }
        } else if (!enabled()) {
            err = "vision sidecar is not configured (--vision-endpoint is empty)";
            out_http_status = 400;
            return false;
        }
        auto make_payload = [&](const std::string& ep) {
            nlohmann::json body;
            body["url"] = spec.url;
            body["max_frames"] = spec.max_frames;
            if (spec.target_total_tokens > 0) body["target_total_tokens"] = spec.target_total_tokens;
            if (is_remote_http_endpoint(ep)) body["transport"] = "inline";
            return body.dump();
        };
        nlohmann::json resp;
        if (!post_with_failover("/encode_video", make_payload, resp, err, out_http_status, used_endpoint)) {
            return false;
        }
        std::vector<std::string> created_cli_paths;
        auto cleanup_partial = [&]() {
            std::vector<std::string> all_paths = created_cli_paths;
            for (const auto& f : out_vid.frames) {
                if (!f.span.shm_path.empty() && !is_client_local_vision_shm_path(f.span.shm_path)) {
                    all_paths.push_back(f.span.shm_path);
                }
            }
            if (!all_paths.empty()) release_spans(used_endpoint, all_paths);
            out_vid = VisionEncodedVideo{};
        };
        try {
            out_vid.duration_sec = resp.value("duration_sec", 0.0);
            out_vid.per_frame_max_tokens = resp.value("per_frame_max_tokens", 0);
            out_vid.total_vision_tokens = resp.value("total_vision_tokens", 0);
            const auto& arr = resp.at("frames");
            if (!arr.is_array() || arr.empty()) {
                err = "vision sidecar returned empty video frames";
                out_http_status = 502;
                return false;
            }
            out_vid.frames.reserve(arr.size());
            for (const auto& it : arr) {
                VisionEncodedVideoFrame vf;
                vf.index = it.value("index", 0);
                vf.timestamp_sec = it.value("timestamp_sec", 0.0);
                vf.label = it.value("label", std::string{});
                vf.is_scene_cut = it.value("is_scene_cut", false);
                if (!parse_span_json(it, vf.span, err, created_cli_paths, hidden_dim_)) {
                    cleanup_partial();
                    out_http_status = 502;
                    return false;
                }
                out_vid.frames.push_back(std::move(vf));
            }
        } catch (const std::exception& e) {
            cleanup_partial();
            err = std::string("malformed vision sidecar video response: ") + e.what();
            out_http_status = 502;
            return false;
        }
        return true;
    }

    // Wave P4.1: atomically publish an in-process encoded BF16 span into
    // /dev/shm/g2m_vis_cli_<pid>_<seq>.bin so worker ranks can zero-copy mmap it.
    // Tracked in cli_shm_files_ and unlinked on release_spans() / destruction.
    bool materialize_raw_span(const void* raw_data, size_t n_bytes, std::string& out_shm_path, std::string& err) {
        if (raw_data == nullptr || n_bytes == 0) {
            err = "materialize_raw_span: empty span payload";
            return false;
        }
        const uint64_t seq = cli_shm_seq().fetch_add(1, std::memory_order_relaxed) + 1;
        const std::string final_path = "/dev/shm/g2m_vis_cli_" + std::to_string(long(::getpid())) + "_" +
                                       std::to_string(seq) + ".bin";
        const std::string tmp_path = final_path + ".tmp";
        const int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
        if (fd < 0) {
            err = std::string("failed to create local shm span ") + tmp_path + ": " + std::strerror(errno);
            return false;
        }
        const uint8_t* src = static_cast<const uint8_t*>(raw_data);
        size_t off = 0;
        while (off < n_bytes) {
            const ssize_t w = ::write(fd, src + off, n_bytes - off);
            if (w < 0) {
                if (errno == EINTR) continue;
                ::close(fd);
                (void)::unlink(tmp_path.c_str());
                err = std::string("failed to write local shm span: ") + std::strerror(errno);
                return false;
            }
            if (w == 0) {
                ::close(fd);
                (void)::unlink(tmp_path.c_str());
                err = "failed to write local shm span: short write";
                return false;
            }
            off += size_t(w);
        }
        ::close(fd);
        if (::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
            (void)::unlink(tmp_path.c_str());
            err = std::string("failed to publish local shm span: ") + std::strerror(errno);
            return false;
        }
        {
            std::lock_guard<std::mutex> lk(cli_shm_mu_);
            cli_shm_files_.insert(final_path);
        }
        out_shm_path = final_path;
        return true;
    }

    void release_spans(const std::string& endpoint, const std::vector<std::string>& shm_paths) {
        if (shm_paths.empty()) return;
        std::vector<std::string> remote_paths;
        std::vector<std::string> local_paths;
        for (const auto& p : shm_paths) {
            if (is_client_local_vision_shm_path(p)) {
                local_paths.push_back(p);
            } else if (!p.empty()) {
                remote_paths.push_back(p);
            }
        }
        if (!local_paths.empty()) {
            unlink_client_paths(local_paths);
        }
        if (endpoint.empty() || remote_paths.empty()) return;
        nlohmann::json body;
        body["shm_paths"] = remote_paths;
        std::string resp_body, err;
        int code = 0;
        (void)http_post_raw(endpoint, "/release", body.dump(), /*timeout_ms=*/5000, code, resp_body, err);
    }

private:
    // Shared monotonic sequence so inline + raw materialization never collide in one PID.
    static std::atomic<uint64_t>& cli_shm_seq() noexcept {
        static std::atomic<uint64_t> s_cli_shm_seq{0};
        return s_cli_shm_seq;
    }

    static bool pid_alive(pid_t pid) noexcept {
        if (pid <= 0) return false;
        if (::kill(pid, 0) == 0) return true;
        return (errno == EPERM);
    }

    static void reclaim_dead_client_shm() noexcept {
        DIR* dir = ::opendir("/dev/shm");
        if (!dir) return;
        constexpr const char* kPrefix = "g2m_vis_cli_";
        const size_t plen = std::strlen(kPrefix);
        while (struct dirent* ent = ::readdir(dir)) {
            if (std::strncmp(ent->d_name, kPrefix, plen) != 0) continue;
            const char* p = ent->d_name + plen;
            char* endp = nullptr;
            const long owner_pid = std::strtol(p, &endp, 10);
            if (!endp || *endp != '_' || owner_pid <= 0) continue;
            if (!pid_alive(pid_t(owner_pid))) {
                const std::string full = std::string("/dev/shm/") + ent->d_name;
                (void)::unlink(full.c_str());
            }
        }
        ::closedir(dir);
    }

    void unlink_client_paths(const std::vector<std::string>& paths) noexcept {
        std::lock_guard<std::mutex> lk(cli_shm_mu_);
        for (const auto& p : paths) {
            if (cli_shm_files_.erase(p) > 0 || is_client_local_vision_shm_path(p)) {
                (void)::unlink(p.c_str());
            }
        }
    }

    bool materialize_inline_span(const std::string& b64, uint64_t n_bytes, std::string& out_shm_path,
                                 std::string& err, std::vector<std::string>& created_cli_paths) {
        std::vector<uint8_t> raw;
        if (!decode_base64_exact(b64, size_t(n_bytes), raw)) {
            err = "vision inline bf16_b64 decode failed or size mismatch";
            return false;
        }
        const uint64_t seq = cli_shm_seq().fetch_add(1, std::memory_order_relaxed) + 1;
        const std::string final_path = "/dev/shm/g2m_vis_cli_" + std::to_string(long(::getpid())) + "_" +
                                       std::to_string(seq) + ".bin";
        const std::string tmp_path = final_path + ".tmp";
        const int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
        if (fd < 0) {
            err = std::string("failed to create local shm span ") + tmp_path + ": " + std::strerror(errno);
            return false;
        }
        size_t off = 0;
        while (off < raw.size()) {
            const ssize_t w = ::write(fd, raw.data() + off, raw.size() - off);
            if (w < 0) {
                if (errno == EINTR) continue;
                ::close(fd);
                (void)::unlink(tmp_path.c_str());
                err = std::string("failed to write local shm span: ") + std::strerror(errno);
                return false;
            }
            off += size_t(w);
        }
        ::close(fd);
        if (::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
            (void)::unlink(tmp_path.c_str());
            err = std::string("failed to publish local shm span: ") + std::strerror(errno);
            return false;
        }
        {
            std::lock_guard<std::mutex> lk(cli_shm_mu_);
            cli_shm_files_.insert(final_path);
        }
        created_cli_paths.push_back(final_path);
        out_shm_path = final_path;
        return true;
    }

    bool parse_span_json(const nlohmann::json& it, VisionEncodedSpan& sp, std::string& err,
                         std::vector<std::string>& created_cli_paths, uint64_t hidden_dim = 5120u) {
        sp.n_tokens = it.at("n_tokens").get<int32_t>();
        sp.n_bytes = it.at("n_bytes").get<uint64_t>();
        sp.sha256_hex = it.at("sha256").get<std::string>();
        sp.shm_path = it.value("shm_path", std::string{});
        sp.cache_hit = it.value("cache_hit", false);
        if (hidden_dim == 0 || sp.n_tokens <= 0 || sp.n_bytes != uint64_t(sp.n_tokens) * hidden_dim * 2ull) {
            err = "vision span byte size mismatch";
            return false;
        }
        if (!parse_hex_sha256(sp.sha256_hex, sp.sha256)) {
            err = "vision span invalid sha256 hex";
            return false;
        }
        if (it.contains("bf16_b64") && it["bf16_b64"].is_string() && !it["bf16_b64"].get<std::string>().empty()) {
            return materialize_inline_span(it["bf16_b64"].get<std::string>(), sp.n_bytes, sp.shm_path, err,
                                           created_cli_paths);
        }
        if (!is_safe_vision_shm_path(sp.shm_path.c_str())) {
            err = "vision span unsafe shm_path rejected";
            return false;
        }
        return true;
    }

    template <typename MakePayloadFn>
    bool post_with_failover(const std::string& route, MakePayloadFn&& make_payload,
                            nlohmann::json& out_json, std::string& err,
                            int& out_http_status, std::string& used_endpoint) {
        requests_.fetch_add(1, std::memory_order_relaxed);
        auto attempt = [&](const std::string& ep, bool& transport_or_5xx) -> bool {
            transport_or_5xx = false;
            std::string raw_resp, perr;
            int status = 0;
            const std::string payload = make_payload(ep);
            if (!http_post_raw(ep, route, payload, timeout_ms_, status, raw_resp, perr)) {
                transport_or_5xx = true;
                err = perr;
                out_http_status = 502;
                return false;
            }
            if (status >= 500) {
                transport_or_5xx = true;
                err = "vision sidecar HTTP " + std::to_string(status) + ": " + raw_resp.substr(0, 256);
                out_http_status = status;
                return false;
            }
            try {
                out_json = nlohmann::json::parse(raw_resp);
            } catch (const std::exception& e) {
                transport_or_5xx = (status == 200);
                err = std::string("invalid JSON from vision sidecar: ") + e.what();
                out_http_status = (status >= 400 && status < 500) ? status : 502;
                return false;
            }
            if (status != 200 || !out_json.value("ok", false)) {
                err = out_json.value("error", std::string("vision sidecar error HTTP ") + std::to_string(status));
                out_http_status = (status >= 400 && status < 500) ? status : 502;
                return false;
            }
            used_endpoint = ep;
            out_http_status = 200;
            return true;
        };

        if (primary_.empty()) {
            // No primary configured (e.g. the local in-process encoder fell back): go straight to fallback.
            if (fallback_.empty()) {
                err = "vision sidecar is not configured (--vision-endpoint is empty)";
                out_http_status = 400;
                return false;
            }
            bool dummy_fb = false;
            return attempt(fallback_, dummy_fb);
        }
        bool can_failover = false;
        if (attempt(primary_, can_failover)) return true;
        if (can_failover && !fallback_.empty() && fallback_ != primary_) {
            const std::string primary_err = err;
            failovers_.fetch_add(1, std::memory_order_relaxed);
            std::fprintf(stderr, "[vision_client] primary %s failed (%s); failing over to %s\n",
                         primary_.c_str(), primary_err.c_str(), fallback_.c_str());
            std::fflush(stderr);
            bool dummy_fb = false;
            if (attempt(fallback_, dummy_fb)) return true;
            err = "primary failed (" + primary_err + "); fallback failed (" + err + ")";
        }
        return false;
    }

    static int remaining_ms(std::chrono::steady_clock::time_point deadline) noexcept {
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) return 0;
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
        return (ms > 0) ? int(std::min<int64_t>(ms, 600000)) : 1;
    }

    static bool write_all_fd(int fd, const char* data, size_t len,
                             std::chrono::steady_clock::time_point deadline) {
        size_t sent = 0;
        while (sent < len) {
            const int rem = remaining_ms(deadline);
            if (rem <= 0) { errno = ETIMEDOUT; return false; }
            struct pollfd pfd{fd, POLLOUT, 0};
            const int pr = ::poll(&pfd, 1, rem);
            if (pr < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (pr == 0) { errno = ETIMEDOUT; return false; }
            const ssize_t w = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL | MSG_DONTWAIT);
            if (w < 0) {
                if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
                return false;
            }
            if (w == 0) return false;
            sent += size_t(w);
        }
        return true;
    }

    static bool connect_with_timeout(int fd, const struct sockaddr* sa, socklen_t salen, int timeout_ms) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(1, timeout_ms));
        const int flags = ::fcntl(fd, F_GETFL, 0);
        if (flags >= 0) ::fcntl(fd, F_SETFL, flags | O_NONBLOCK);
        const int rc = ::connect(fd, sa, salen);
        if (rc == 0) {
            if (flags >= 0) ::fcntl(fd, F_SETFL, flags);
            return true;
        }
        if (errno != EINPROGRESS) return false;
        while (true) {
            const int rem = remaining_ms(deadline);
            if (rem <= 0) { errno = ETIMEDOUT; return false; }
            struct pollfd pfd{fd, POLLOUT, 0};
            const int pr = ::poll(&pfd, 1, rem);
            if (pr < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (pr == 0) { errno = ETIMEDOUT; return false; }
            break;
        }
        int so_err = 0;
        socklen_t slen = sizeof(so_err);
        if (::getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &slen) < 0 || so_err != 0) {
            errno = so_err ? so_err : ECONNREFUSED;
            return false;
        }
        if (flags >= 0) ::fcntl(fd, F_SETFL, flags);
        return true;
    }

    static bool headers_indicate_chunked(const std::string& hdr_block) {
        size_t pos = 0;
        while (pos < hdr_block.size()) {
            size_t eol = hdr_block.find("\r\n", pos);
            if (eol == std::string::npos) eol = hdr_block.size();
            const size_t colon = hdr_block.find(':', pos);
            if (colon != std::string::npos && colon < eol) {
                std::string k = hdr_block.substr(pos, colon - pos);
                for (char& c : k) c = char(std::tolower(static_cast<unsigned char>(c)));
                if (k == "transfer-encoding") {
                    std::string v = hdr_block.substr(colon + 1, eol - (colon + 1));
                    for (char& c : v) c = char(std::tolower(static_cast<unsigned char>(c)));
                    if (v.find("chunked") != std::string::npos) return true;
                }
            }
            if (eol >= hdr_block.size()) break;
            pos = eol + 2;
        }
        return false;
    }

    struct UniqueFd {
        int fd = -1;
        explicit UniqueFd(int f = -1) noexcept : fd(f) {}
        UniqueFd(const UniqueFd&) = delete;
        UniqueFd& operator=(const UniqueFd&) = delete;
        UniqueFd(UniqueFd&& o) noexcept : fd(o.fd) { o.fd = -1; }
        UniqueFd& operator=(UniqueFd&& o) noexcept {
            if (this != &o) {
                reset(o.fd);
                o.fd = -1;
            }
            return *this;
        }
        ~UniqueFd() noexcept { reset(); }
        void reset(int f = -1) noexcept {
            if (fd >= 0) ::close(fd);
            fd = f;
        }
        int get() const noexcept { return fd; }
        explicit operator bool() const noexcept { return fd >= 0; }
    };

    struct AddrInfoDeleter {
        void operator()(addrinfo* p) const noexcept {
            if (p) ::freeaddrinfo(p);
        }
    };
    using UniqueAddrInfo = std::unique_ptr<addrinfo, AddrInfoDeleter>;

    static bool http_post_raw(const std::string& endpoint, const std::string& route,
                              const std::string& body, int timeout_ms,
                              int& out_status, std::string& out_body, std::string& err) {
        UniqueFd fd;
        std::string host_hdr = "localhost";
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(100, timeout_ms));
        const int conn_to = std::min(timeout_ms, 5000);

        if (endpoint.rfind("unix://", 0) == 0) {
            const std::string sock_path = endpoint.substr(7);
            if (sock_path.empty() || sock_path.size() >= sizeof(sockaddr_un::sun_path)) {
                err = "invalid unix socket path: " + endpoint;
                return false;
            }
            fd.reset(::socket(AF_UNIX, SOCK_STREAM, 0));
            if (!fd) { err = "socket(AF_UNIX) failed"; return false; }
            sockaddr_un un{};
            un.sun_family = AF_UNIX;
            std::memcpy(un.sun_path, sock_path.data(), sock_path.size() + 1u);
            if (!connect_with_timeout(fd.get(), reinterpret_cast<const sockaddr*>(&un), sizeof(un), conn_to)) {
                err = std::string("connect ") + endpoint + " failed: " + std::strerror(errno);
                return false;
            }
        } else if (endpoint.rfind("http://", 0) == 0) {
            std::string host, port_s;
            if (!parse_http_endpoint_host_port(endpoint, host, port_s, host_hdr)) {
                err = "malformed http vision endpoint: " + endpoint;
                return false;
            }
            struct addrinfo hints{}, *raw_res = nullptr;
            hints.ai_family = AF_UNSPEC;
            hints.ai_socktype = SOCK_STREAM;
            const int gai = ::getaddrinfo(host.c_str(), port_s.c_str(), &hints, &raw_res);
            if (gai != 0 || !raw_res) {
                err = std::string("DNS failed for ") + host + ": " + ::gai_strerror(gai);
                return false;
            }
            UniqueAddrInfo res(raw_res);
            int last_errno = ECONNREFUSED;
            for (auto* p = res.get(); p; p = p->ai_next) {
                fd.reset(::socket(p->ai_family, p->ai_socktype, p->ai_protocol));
                if (!fd) continue;
                const int cto = std::min(conn_to, std::max(1, remaining_ms(deadline)));
                if (connect_with_timeout(fd.get(), p->ai_addr, p->ai_addrlen, cto)) break;
                last_errno = errno;
                fd.reset();
            }
            res.reset();
            if (!fd) {
                err = std::string("connect ") + endpoint + " failed: " + std::strerror(last_errno);
                return false;
            }
        } else {
            err = "unsupported vision endpoint scheme (expected unix:// or http://): " + endpoint;
            return false;
        }

        struct timeval tv{};
        tv.tv_sec = timeout_ms / 1000;
        tv.tv_usec = (timeout_ms % 1000) * 1000;
        ::setsockopt(fd.get(), SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        ::setsockopt(fd.get(), SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

        std::string req;
        req.reserve(body.size() + 256);
        req += "POST " + route + " HTTP/1.1\r\n";
        req += "Host: " + host_hdr + "\r\n";
        req += "Content-Type: application/json\r\n";
        req += "Content-Length: " + std::to_string(body.size()) + "\r\n";
        req += "Connection: close\r\n\r\n";
        req += body;

        if (!write_all_fd(fd.get(), req.data(), req.size(), deadline)) {
            err = std::string("send failed to ") + endpoint + ": " + std::strerror(errno);
            return false;
        }

        std::string raw;
        raw.reserve(4096);
        char buf[16384];
        while (true) {
            const int rem = remaining_ms(deadline);
            if (rem <= 0) {
                err = std::string("total timeout waiting for response from ") + endpoint;
                return false;
            }
            struct pollfd pfd{fd.get(), POLLIN, 0};
            const int pr = ::poll(&pfd, 1, rem);
            if (pr < 0) {
                if (errno == EINTR) continue;
                err = std::string("poll failed on ") + endpoint;
                return false;
            }
            if (pr == 0) {
                err = std::string("timeout waiting for response from ") + endpoint;
                return false;
            }
            const ssize_t r = ::recv(fd.get(), buf, sizeof(buf), MSG_DONTWAIT);
            if (r < 0) {
                if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
                err = std::string("recv failed from ") + endpoint + ": " + std::strerror(errno);
                return false;
            }
            if (r == 0) break;
            raw.append(buf, size_t(r));
            if (raw.size() > 256u * 1024u * 1024u) {
                err = "vision sidecar response exceeded 256 MiB safety cap";
                return false;
            }
        }
        fd.reset();

        const size_t sep = raw.find("\r\n\r\n");
        if (sep == std::string::npos) {
            err = "malformed HTTP response from vision sidecar";
            return false;
        }
        const std::string hdr_block = raw.substr(0, sep);
        const std::string status_line = hdr_block.substr(0, hdr_block.find("\r\n"));
        const size_t sp1 = status_line.find(' ');
        if (sp1 == std::string::npos) {
            err = "missing HTTP status code from vision sidecar";
            return false;
        }
        size_t code_pos = sp1 + 1u;
        while (code_pos < status_line.size() && status_line[code_pos] == ' ') ++code_pos;
        int code = 0;
        const char* cbegin = status_line.data() + code_pos;
        const char* cend = status_line.data() + status_line.size();
        const auto [cptr, cec] = std::from_chars(cbegin, cend, code, 10);
        if (cec != std::errc{} || cptr == cbegin ||
            (cptr != cend && *cptr != ' ' && *cptr != '\t' && *cptr != '\r') ||
            code < 100 || code > 599) {
            err = "invalid HTTP status code from vision sidecar";
            return false;
        }
        out_status = code;
        const std::string raw_body = raw.substr(sep + 4);
        if (headers_indicate_chunked(hdr_block)) {
            if (!decode_http_chunked_body(raw_body, out_body)) {
                err = "malformed chunked HTTP body from vision sidecar";
                return false;
            }
        } else {
            out_body = raw_body;
        }
        return true;
    }

    std::string primary_;
    std::string fallback_;
    int timeout_ms_ = 180000;
    uint64_t hidden_dim_ = 5120u;
    std::atomic<uint64_t> failovers_{0};
    std::atomic<uint64_t> requests_{0};
    std::atomic<uint64_t> encoder_invocations_{0};
    std::atomic<uint64_t> deferred_skips_{0};
    std::atomic<uint64_t> deferred_materializes_{0};
    VisionDeferredRawBudget deferred_raw_budget_{kVisionMaxDeferredRawBytes};
    std::mutex cli_shm_mu_;
    std::unordered_set<std::string> cli_shm_files_;
    mutable std::mutex local_mu_;
    LocalImageEncoderFn local_image_encoder_;
    LocalImageEncoderFn local_image_encoder_inline_;
    LocalVideoEncoderFn local_video_encoder_;
    LocalRawImageEncoderFn local_raw_img_inline_;
    std::shared_ptr<VisionMetaCache> meta_cache_;
    std::string local_label_;
    std::string hpu_mode_label_ = "none";
    std::string video_backend_label_ = "none";
    std::atomic<bool> has_local_encoder_{false};
    std::atomic<bool> has_local_video_encoder_{false};
};

// RAII zero-copy /dev/shm mapper for worker ranks during CMD_PREFILL_SINGLE / CMD_PREFILL_SLICE
struct MmappedVlSpans {
    struct Entry {
        void* ptr = MAP_FAILED;
        size_t len = 0;
        int fd = -1;
    };
    std::vector<Entry> maps;
    std::vector<VlSpan> spans;

    MmappedVlSpans() = default;
    MmappedVlSpans(const MmappedVlSpans&) = delete;
    MmappedVlSpans& operator=(const MmappedVlSpans&) = delete;

    ~MmappedVlSpans() { clear(); }

    void clear() noexcept {
        spans.clear();
        for (auto& e : maps) {
            if (e.ptr != MAP_FAILED && e.len > 0) ::munmap(e.ptr, e.len);
            if (e.fd >= 0) ::close(e.fd);
        }
        maps.clear();
    }

    void map_span(int32_t start_pos, int32_t n_tokens, uint64_t n_bytes,
                  const uint8_t sha256[32], const char* shm_path, uint64_t hidden_dim = 5120u) {
        if (!is_safe_vision_shm_path(shm_path)) {
            throw std::runtime_error(std::string("vl_shm: unsafe path rejected: ") + (shm_path ? shm_path : ""));
        }
        const uint64_t expect_bytes = uint64_t(n_tokens) * hidden_dim * 2ull;
        if (hidden_dim == 0 || n_tokens <= 0 || n_bytes != expect_bytes) {
            throw std::runtime_error("vl_shm: invalid n_tokens/n_bytes");
        }
        const int fd = ::open(shm_path, O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            throw std::runtime_error(std::string("vl_shm: open failed for ") + shm_path + ": " + std::strerror(errno));
        }
        struct stat st{};
        if (::fstat(fd, &st) != 0 || uint64_t(st.st_size) != n_bytes) {
            ::close(fd);
            throw std::runtime_error(std::string("vl_shm: size mismatch for ") + shm_path);
        }
        void* p = ::mmap(nullptr, size_t(n_bytes), PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) {
            ::close(fd);
            throw std::runtime_error(std::string("vl_shm: mmap failed for ") + shm_path);
        }
        maps.push_back(Entry{p, size_t(n_bytes), fd});
        VlSpan s;
        s.start_pos = start_pos;
        s.n_tokens = n_tokens;
        s.bf16_data = static_cast<const uint16_t*>(p);
        std::memcpy(s.sha256.data(), sha256, 32u);
        spans.push_back(s);
    }
};

}  // namespace g2m
