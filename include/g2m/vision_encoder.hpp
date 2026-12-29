// SPDX-License-Identifier: Apache-2.0
// Layer 2: Model-agnostic dual-backend Vision Encoder & Pipeline (Direct-SCAL HPU ViT + CPU Sidecar fallback + SHA-256 LRU).
#pragma once

#include "g2m/vision_client.hpp"
#include "g2m/vision_meta_cache.hpp"
#include "g2m/vision_spec_clamp.hpp"
#include "g2m/vision_video_decoder.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace g2m {

class Device;
class Stream;
class DirectRuntime;

struct VisionImageGridPlan {
    int n_llm_h = 0;
    int n_llm_w = 0;
    int best_height = 0;
    int best_width = 0;
    int n_vit_h = 0;
    int n_vit_w = 0;
    int n_tokens = 0;  // n_llm_h * (n_llm_w + 1)
};

struct VisionDecodedImage {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgb;  // width * height * 3
};

struct VisionPreprocessedImage {
    VisionImageGridPlan plan{};
    int n_vit = 0;        // n_vit_h * n_vit_w
    int n_pad = 0;        // 128 if n_vit<=128 else ceil(n_vit/256)*256
    int rope_dim = 64;    // 64 for 2x2-merge head_dim=128 tower; 32 for 3x3-unfold head_dim=64 tower
    std::vector<uint16_t> patches_bf16;  // [n_pad, 640] BF16 (cols 588..639 & rows >= n_vit zero-padded)
    std::vector<float> cos_f32;          // [n_pad, rope_dim] F32
    std::vector<float> sin_f32;          // [n_pad, rope_dim] F32
    uint8_t input_sha256[32]{};
};

// ---------------------------------------------------------------------------
// Parameterized Layer-2 Vision Tower Spec & Control Laws (model-agnostic)
// ---------------------------------------------------------------------------

enum class VisionMergeKind : uint8_t {
    Unfold2x2 = 0,
    Unfold3x3 = 1,
};

enum class VisionGeluKind : uint8_t {
    TanhApprox = 0,
    ExactErf = 1,
};

enum class VisionDelimKind : uint8_t {
    BreakEnd = 0,
    StartNewlineEnd = 1,
};

enum class VisionHpuMode : uint8_t {
    Auto = 0,
    Resident = 1,
    Stream = 2,
};

struct VisionTowerSpec {
    uint32_t num_layers = 0;
    uint32_t dim = 0;
    uint32_t num_heads = 0;
    uint32_t head_dim = 0;
    uint32_t rope_dim = 0;
    uint32_t inter_dim = 0;
    uint32_t llm_dim = 0;
    uint32_t aligner_hidden_dim = 0;
    uint32_t patch_size = 14;
    uint32_t patch_k_raw = 588;
    uint32_t patch_k_pad = 640;
    uint32_t downsample_ratio = 2;
    uint32_t max_vit_tokens = 4096;
    uint32_t max_llm_tokens = 1024;
    uint32_t min_pixels = 0;
    float rope_theta = 10000.0f;
    float rms_eps = 1e-5f;
    float attn_scale = 0.0f;
    bool has_patch_bias = false;
    bool has_qkv_bias = false;
    bool has_wo_bias = false;
    bool has_aligner_bias = false;
    bool has_pre_norm = true;
    VisionMergeKind merge_kind = VisionMergeKind::Unfold2x2;
    VisionGeluKind gelu_kind = VisionGeluKind::TanhApprox;
    VisionDelimKind delim_kind = VisionDelimKind::BreakEnd;
    uint64_t expected_weight_bytes = 0;

    static VisionTowerSpec make_vit_30l_2x2_tanh();
    static VisionTowerSpec make_vit_32l_3x3_exact();
};

struct VisionWeightLayout {
    uint64_t total_aligned_bytes = 0;
    uint64_t raw_payload_bytes = 0;
    uint64_t delimiter_bytes = 0;
    uint64_t per_layer_bytes = 0;
    uint64_t patch_bytes = 0;
    uint64_t blocks_bytes = 0;
    uint64_t aligner_bytes = 0;
};

struct VisionScratchLayout {
    uint64_t total_bytes = 0;
    uint64_t encoder_peak_bytes = 0;
    uint64_t aligner_peak_bytes = 0;
    uint64_t v_all_offset = 0;
    uint64_t v_all_bytes = 0;
    uint64_t ping_pong_weight_bytes = 0;
};

struct BorrowedScratchView {
    uint64_t base_addr = 0;
    uint64_t union_len = 0;
    const std::atomic<bool>* in_llm_step = nullptr;
};

struct VisionInterleaveConfig {
    uint32_t max_batch_tokens = 8960;
    uint32_t high_res_vit_threshold = 3600;
    double itl_down_ms = 180.0;
    double itl_up_ms = 120.0;
    uint32_t down_confirm_steps = 2;
    uint32_t up_cooldown_steps = 4;
    uint32_t max_b_frame = 4;
};

struct VisionInterleaveState {
    uint32_t cur_b_frame = 4;
    uint32_t hi_itl_streak = 0;
    uint32_t lo_itl_streak = 0;
    uint32_t cooldown_remaining = 0;
    bool prefill_turn_next = false;
};

bool validate_vision_tower_spec(const VisionTowerSpec& spec, std::string& err);
VisionWeightLayout plan_vision_tower_weights(const VisionTowerSpec& spec) noexcept;
VisionScratchLayout plan_vision_tower_scratch(const VisionTowerSpec& spec, uint32_t max_vit,
                                              uint32_t head_blk = 8, uint32_t m_tile = 256,
                                              bool stream_mode = false) noexcept;

bool parse_vision_hpu_mode(const std::string& s, VisionHpuMode& out);
VisionHpuMode resolve_vision_hpu_mode(VisionHpuMode requested, uint64_t free_bytes_post_init,
                                      uint64_t min_resident_free_bytes = (3584ull << 20)) noexcept;

// Fail-closed check for borrowed ephemeral scratch during LLM step gaps.
bool validate_borrowed_scratch_view(const BorrowedScratchView& view, uint64_t borrow_bytes, std::string& err);

// Clears tail rows [n_pad..s_bucket-1] of [heads, stride_n, head_dim] BF16 V buffer to prevent 0.0*NaN poisoning.
inline bool needs_v_tail_zero(uint32_t n_pad, uint32_t s_bucket) noexcept { return n_pad < s_bucket; }
void zero_tail_rows_bf16(uint16_t* v_all, uint32_t heads, uint32_t stride_n,
                         uint32_t head_dim, uint32_t n_pad, uint32_t s_bucket) noexcept;

// Schmitt asymmetric hysteresis control law for video microbatching & decode/prefill interleaving.
void update_vision_interleave_state(VisionInterleaveState& st, const VisionInterleaveConfig& cfg,
                                    bool has_active_decode, double last_itl_ms) noexcept;
uint32_t select_vision_microbatch_count(const std::vector<uint32_t>& pending_n_vit,
                                        const VisionInterleaveState& st,
                                        const VisionInterleaveConfig& cfg,
                                        bool has_active_decode) noexcept;
bool should_yield_to_prefill(VisionInterleaveState& st, bool has_active_prefill) noexcept;

struct VisionEncodeOutput {
    VisionImageGridPlan plan{};
    std::vector<uint16_t> span_bf16;  // [plan.n_tokens * 3072] BF16
    uint8_t span_sha256[32]{};
    std::string span_sha256_hex;
    bool cache_hit = false;
    double hpu_ms = 0.0;
};

// Pure-C++ FIPS 180-4 SHA-256 + lowercase hex formatting.
void vision_sha256(const void* data, size_t len, uint8_t out[32]) noexcept;
std::string vision_sha256_hex(const uint8_t digest[32]);

// NC-5 pure-C++ exact preprocessing primitives (Python/OpenCV/Pillow aligned).
double vision_round_ties_even(double x) noexcept;
uint8_t vision_muldiv255(uint32_t a, uint32_t b) noexcept;
uint8_t vision_blend_over_white(uint8_t c, uint8_t a) noexcept;
void vision_apply_exif_orientation(VisionDecodedImage& img, int orientation);
void vision_resize_area_f32(const float* src, int w, int h, int dw, int dh, float* dst);

// Exact Pixtral grid planner (round_ties_even on longest-edge downscale).
VisionImageGridPlan plan_pixtral_grid(int width, int height, int max_n_token = 1024);

// Model-agnostic 3x3 unfold grid planner with start/end delimiters: n_tokens = n_llm_h * (n_llm_w + 1) + 2.
VisionImageGridPlan plan_grid_3x3_delim(int width, int height, int max_n_token = 1024,
                                        int min_pixels = 295936, int patch_size = 14,
                                        int downsample_ratio = 3, int max_wh_ratio = 0);

// Decode data:image/...;base64,... URI (rejects file://, ftp://, http(s):// SSRF with http_status=400).
bool decode_image_data_uri(const std::string& url, std::vector<uint8_t>& raw_bytes,
                           std::string& err, int& out_http_status, size_t max_bytes = 32u << 20);

// Pure-C++ image decoder: PNG (zlib + MULDIV255 alpha over white), baseline JPEG (SOF0 + APP1 EXIF 8-way),
// uncompressed 24/32-bit BMP (MULDIV255 alpha over white on 32-bit), PPM/PGM (P6/P5).
// Enforces 32,000,000-pixel decompression-bomb guard from header BEFORE pixel decode.
bool decode_image_bytes(const uint8_t* data, size_t len, VisionDecodedImage& out,
                        std::string& err, int& out_http_status, bool* out_unsupported_format = nullptr);

// OpenCV INTER_AREA 3-branch float32 resize (no uint8 clamp) + CLIP normalize + 14x14 patchify (K=640) + 2D RoPE.
// Rejects n_vit > 4096 (out_http_status=400).
bool preprocess_pixtral_rgb(const VisionDecodedImage& img, const uint8_t input_sha256[32],
                            int max_n_token, VisionPreprocessedImage& out,
                            std::string& err, int& out_http_status);

// Centered RGB pad (pad_value=127) + (x/255 - 0.5)/0.5 normalize + 14x14 patchify (K=640) + axial 2D RoPE (rope_dim=32).
bool preprocess_norm_centered_rgb(const VisionDecodedImage& img, const uint8_t input_sha256[32],
                                  int max_n_token, VisionPreprocessedImage& out,
                                  std::string& err, int& out_http_status,
                                  int min_pixels = 295936, int max_vit_tokens = 18432,
                                  int pad_value = 127);

// Parse "hpu" or "hpu:///path/to/bundle.bin" vision endpoint syntax.
bool parse_hpu_vision_arg(const std::string& ep, const std::string& default_bundle_path, std::string& out_bundle);

// Check if URL starts with http:// or https:// (case-insensitive).
bool is_http_vision_url(const std::string& url);

class HpuVisionEncoder {
public:
    static constexpr uint32_t kNumLayers = 30;
    static constexpr uint32_t kDim = 2048;
    static constexpr uint32_t kHeads = 16;
    static constexpr uint32_t kHeadDim = 128;
    static constexpr uint32_t kInterDim = 6144;
    static constexpr uint32_t kLlmDim = 3072;
    static constexpr uint32_t kMaxVitTokens = 4096;
    static constexpr uint32_t kMaxLlmTokens = 1024;

    HpuVisionEncoder(Device& dev, Stream& stream, DirectRuntime& rt,
                     const std::string& bundle_path,
                     const std::string& mme_desc_dir,
                     const std::string& tpc_obj_dir = "",
                     size_t lru_cache_bytes = 256ull << 20);
    ~HpuVisionEncoder();
    HpuVisionEncoder(const HpuVisionEncoder&) = delete;
    HpuVisionEncoder& operator=(const HpuVisionEncoder&) = delete;

    // Thread-safe host SHA-256 LRU cache lookup/insert (safe on HTTP worker threads).
    bool lookup_cache(const uint8_t input_sha256[32], int max_n_token, VisionEncodeOutput& out);
    void insert_cache(const uint8_t input_sha256[32], int max_n_token, const VisionEncodeOutput& val);

    // MUST be called ONLY on the single owner thread of DirectRuntime.
    void encode_preprocessed_hpu(const VisionPreprocessedImage& prep, VisionEncodeOutput& out);

    // Single-threaded convenience helper (decode + preprocess + cache + HPU).
    bool encode_image_bytes(const uint8_t* data, size_t len, int max_n_token,
                            VisionEncodeOutput& out, std::string& err, int& out_http_status);

    uint64_t weights_bytes() const noexcept;
    uint64_t scratch_bytes() const noexcept;
    uint64_t encode_count() const noexcept;
    uint64_t cache_hits() const noexcept;
    uint64_t cache_misses() const noexcept;
    double last_encode_ms() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Generic Layer-2 parameterized ViT Tower Runner (e.g., 32L/3x3/Exact-GELU with optional biases).
// Supports Resident HBM mode and zero-HBM Stream mode (2 MiB THP host slab + double-buffered
// PDMA Host->HBM streaming + borrowed ephemeral arena scratch checked via in_llm_step_).
class VisionTowerRunner {
public:
    VisionTowerRunner(const Device& dev, const Stream& stream, DirectRuntime& rt,
                      const VisionTowerSpec& spec,
                      const std::string& bundle_path,
                      VisionHpuMode requested_mode = VisionHpuMode::Auto,
                      BorrowedScratchView borrowed_scratch = {},
                      const std::string& tpc_obj_dir = "");
    ~VisionTowerRunner();
    VisionTowerRunner(const VisionTowerRunner&) = delete;
    VisionTowerRunner& operator=(const VisionTowerRunner&) = delete;

    // MUST be called ONLY on the single owner thread of DirectRuntime (and while in_llm_step_ == false in Stream mode).
    void encode_preprocessed_hpu(const VisionPreprocessedImage& prep, VisionEncodeOutput& out);
    // Weight-amortized multi-frame execution: streams each layer over PCIe once per packed chunk (sum(n_pad) <= max_vit).
    void encode_batch_preprocessed_hpu(const std::vector<VisionPreprocessedImage>& preps,
                                       std::vector<VisionEncodeOutput>& outs);

    // Convenience single-threaded entrypoint (decode + preprocess + HPU).
    bool encode_image_bytes(const uint8_t* data, size_t len, int max_n_token,
                            VisionEncodeOutput& out, std::string& err, int& out_http_status);

    VisionHpuMode active_mode() const noexcept;
    const VisionTowerSpec& spec() const noexcept;
    const std::array<uint8_t, 16>& bundle_sha256_prefix() const noexcept;
    uint64_t weights_bytes() const noexcept;
    uint64_t scratch_bytes() const noexcept;
    uint64_t borrowed_scratch_bytes() const noexcept;
    uint64_t host_slab_bytes() const noexcept;
    bool host_slab_is_hugepage() const noexcept;
    uint64_t encode_count() const noexcept;
    uint64_t batch_calls() const noexcept;
    uint64_t stream_pdma_layers() const noexcept;
    double last_encode_ms() const noexcept;
    double last_stream_pdma_ms() const noexcept;
    uint64_t total_encode_us() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Layer-2 dual-backend VisionService/Pipeline unifying Direct-SCAL HPU ViT (primary)
// with optional remote VisionSidecarClient fallback + thread-safe SHA-256 LRU cache.
// Lock discipline: vis_mu_ ONLY guards vis_q_ and shutting_down_; on_job_enqueued_() is
// invoked strictly AFTER releasing vis_mu_.
class VisionPipeline {
public:
    VisionPipeline() = default;
    ~VisionPipeline();
    VisionPipeline(const VisionPipeline&) = delete;
    VisionPipeline& operator=(const VisionPipeline&) = delete;

    void init_hpu(Device& dev, Stream& stream, DirectRuntime& rt,
                  const std::string& bundle_path,
                  const std::string& mme_desc_dir,
                  const std::string& tpc_obj_dir,
                  const std::string& fallback_endpoint,
                  int timeout_ms,
                  uint64_t hidden_dim,
                  std::function<void()> on_job_enqueued,
                  size_t lru_cache_bytes = 256ull << 20);

    // Unified parameterized HPU tower (e.g. 32L/3x3/Exact-GELU Resident or zero-HBM Stream)
    // with optional LGPL libav dlopen video decoder & Issue #9 VisionMetaCache.
    void init_tower_hpu(const Device& dev, const Stream& stream, DirectRuntime& rt,
                        const VisionTowerSpec& spec,
                        const std::string& bundle_path,
                        VisionHpuMode requested_mode,
                        BorrowedScratchView borrowed_scratch,
                        const std::string& tpc_obj_dir,
                        const std::string& fallback_endpoint,
                        int timeout_ms,
                        VideoDecoderBackend video_backend,
                        size_t meta_cache_bytes,
                        std::function<void()> on_job_enqueued);

    void init_sidecar(const std::string& primary_endpoint,
                      const std::string& fallback_endpoint,
                      int timeout_ms,
                      uint64_t hidden_dim);

    // Install a custom local encoder callback (used e.g. by DP router delegating over Unix socket).
    void init_local_hook(const std::string& fallback_endpoint,
                         int timeout_ms,
                         uint64_t hidden_dim,
                         VisionSidecarClient::LocalImageEncoderFn fn,
                         const std::string& backend_label,
                         const std::string& endpoint_label = "hpu-direct-scal");

    // Thread-safe image/video encoding entrypoints (decode/preprocess on HTTP thread,
    // HPU forward dispatched to owner thread via vis_q_ + promise/future).
    bool encode_images(const std::vector<VisionImageReqSpec>& specs,
                       std::vector<VisionEncodedSpan>& out_spans,
                       std::string& err, int& out_http_status,
                       std::string& used_endpoint, bool& allow_sidecar_fallback);
    bool encode_tower_images(const std::vector<VisionImageReqSpec>& specs,
                             std::vector<VisionEncodedSpan>& out_spans,
                             std::string& err, int& out_http_status,
                             std::string& used_endpoint, bool& allow_sidecar_fallback);
    bool encode_tower_raw_image_inline(const uint8_t* raw_data, size_t raw_len, int max_n_token,
                                       VisionEncodedSpan& out_span, std::string& err,
                                       int& out_http_status, std::string& used_endpoint,
                                       bool& allow_sidecar_fallback);
    bool encode_tower_video(const VisionVideoReqSpec& spec,
                            VisionEncodedVideo& out_vid,
                            std::string& err, int& out_http_status,
                            std::string& used_endpoint, bool& allow_sidecar_fallback);

    // MUST be called ONLY on the single owner thread of DirectRuntime.
    void drain_hpu_jobs();
    // Interleaved microbatch drain: processes at most max_frames jobs per owner-thread turn.
    size_t drain_one_microbatch(uint32_t max_frames = 4);
    // Schmitt-hysteresis interleaved drain (yields cleanly to active prefill/decode when needed).
    size_t drain_interleaved(bool has_active_decode, bool has_active_prefill, double last_itl_ms);

    // Abort all queued HPU vision jobs and prevent new enqueues (safe on shutdown).
    void begin_shutdown();

    void set_tower_spec(const VisionTowerSpec& spec) { tower_spec_ = spec; }
    const VisionTowerSpec& tower_spec() const noexcept { return tower_spec_; }
    void set_hpu_mode(VisionHpuMode mode) noexcept { hpu_mode_ = mode; }
    VisionHpuMode hpu_mode() const noexcept { return hpu_mode_; }
    size_t queued_job_count() const;

    std::shared_ptr<VisionSidecarClient> client() const noexcept { return client_; }
    const std::string& backend_name() const noexcept { return backend_name_; }
    bool hpu_enabled() const noexcept { return hpu_ != nullptr || tower_ != nullptr; }
    bool tower_enabled() const noexcept { return tower_ != nullptr; }
    VisionHpuMode tower_active_mode() const noexcept {
        return tower_ ? tower_->active_mode() : hpu_mode_;
    }
    bool tower_host_slab_is_hugepage() const noexcept {
        return tower_ ? tower_->host_slab_is_hugepage() : false;
    }
    uint64_t tower_borrowed_scratch_bytes() const noexcept {
        return tower_ ? tower_->borrowed_scratch_bytes() : 0ull;
    }
    std::string video_backend_active() const noexcept { return video_backend_active_; }
    uint64_t weights_bytes() const noexcept {
        return hpu_ ? hpu_->weights_bytes() : (tower_ ? tower_->weights_bytes() : 0ull);
    }
    uint64_t scratch_bytes() const noexcept {
        return hpu_ ? hpu_->scratch_bytes() : (tower_ ? tower_->scratch_bytes() : 0ull);
    }
    uint64_t encode_count() const noexcept {
        return hpu_ ? hpu_->encode_count() : (tower_ ? tower_->encode_count() : 0ull);
    }
    uint64_t cache_hits() const noexcept { return hpu_ ? hpu_->cache_hits() : 0ull; }
    uint64_t cache_misses() const noexcept { return hpu_ ? hpu_->cache_misses() : 0ull; }
    double last_encode_ms() const noexcept {
        return hpu_ ? hpu_->last_encode_ms() : (tower_ ? tower_->last_encode_ms() : 0.0);
    }

private:
    struct HpuJob {
        VisionPreprocessedImage prep;
        std::promise<VisionEncodeOutput> prom;
        std::atomic<bool> cancelled{false};
    };
    struct HpuBatchJob {
        std::vector<VisionPreprocessedImage> preps;
        std::promise<std::vector<VisionEncodeOutput>> prom;
        std::atomic<bool> cancelled{false};
    };

    std::unique_ptr<HpuVisionEncoder> hpu_;
    std::unique_ptr<VisionTowerRunner> tower_;
    std::unique_ptr<LibavVideoDecoder> libav_;
    VideoDecoderBackend video_backend_req_ = VideoDecoderBackend::Auto;
    std::string video_backend_active_ = "none";
    VisionInterleaveConfig interleave_cfg_{};
    VisionInterleaveState interleave_st_{};
    std::shared_ptr<VisionSidecarClient> client_;
    std::string backend_name_ = "none";
    std::string fallback_endpoint_;
    int timeout_ms_ = 180000;
    std::function<void()> on_job_enqueued_;
    VisionTowerSpec tower_spec_ = VisionTowerSpec::make_vit_30l_2x2_tanh();
    VisionHpuMode hpu_mode_ = VisionHpuMode::Auto;

    mutable std::mutex vis_mu_;
    std::deque<std::shared_ptr<HpuJob>> vis_q_;
    std::deque<std::shared_ptr<HpuBatchJob>> vis_batch_q_;
    bool shutting_down_ = false;
};

}  // namespace g2m
