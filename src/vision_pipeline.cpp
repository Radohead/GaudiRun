// SPDX-License-Identifier: Apache-2.0
// Layer 2: Model-agnostic dual-backend VisionPipeline + VisionTowerSpec planners + interleave control laws.
#include "g2m/vision_encoder.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <utility>

namespace g2m {
namespace {

constexpr uint64_t al256(uint64_t x) noexcept { return (x + 255ull) & ~255ull; }
constexpr uint64_t bump_al256(uint64_t& cur, uint64_t bytes) noexcept {
    const uint64_t off = cur;
    cur += al256(bytes);
    return off;
}

#if !defined(G2M_CPU_ONLY)
bool decode_video_data_uri(const std::string& url, std::vector<uint8_t>& raw_bytes,
                           std::string& err, int& out_http_status, size_t max_bytes = kMaxVideoBytes) {
    raw_bytes.clear();
    if (url.rfind("data:", 0) != 0) {
        err = "non-data video URL";
        out_http_status = 400;
        return false;
    }
    const size_t comma = url.find(',');
    if (comma == std::string::npos) {
        err = "malformed video data URI";
        out_http_status = 400;
        return false;
    }
    std::string hdr = url.substr(0, comma);
    for (char& c : hdr) c = char(std::tolower(static_cast<unsigned char>(c)));
    if (hdr.find(";base64") == std::string::npos ||
        (hdr.rfind("data:video/", 0) != 0 && hdr.rfind("data:application/octet-stream", 0) != 0)) {
        err = "video data URI must be base64 data:video/...";
        out_http_status = 400;
        return false;
    }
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
    raw_bytes.reserve(std::min<size_t>(max_bytes, ((url.size() - comma) * 3u) / 4u + 4u));
    uint32_t acc = 0;
    int bits = 0;
    for (size_t i = comma + 1u; i < url.size(); ++i) {
        const unsigned char ch = static_cast<unsigned char>(url[i]);
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') continue;
        if (ch == '=') break;
        const int8_t v = kDec[ch];
        if (v < 0) {
            raw_bytes.clear();
            err = "invalid base64 character in video data URI";
            out_http_status = 400;
            return false;
        }
        acc = (acc << 6) | uint32_t(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            if (raw_bytes.size() >= max_bytes) {
                raw_bytes.clear();
                err = "video payload exceeds 128 MiB cap";
                out_http_status = 413;
                return false;
            }
            raw_bytes.push_back(uint8_t((acc >> bits) & 0xffu));
        }
    }
    if (raw_bytes.empty()) {
        err = "empty video payload";
        out_http_status = 400;
        return false;
    }
    return true;
}
#endif

}  // namespace

VisionTowerSpec VisionTowerSpec::make_vit_30l_2x2_tanh() {
    VisionTowerSpec s;
    s.num_layers = 30u;
    s.dim = 2048u;
    s.num_heads = 16u;
    s.head_dim = 128u;
    s.rope_dim = 64u;
    s.inter_dim = 6144u;
    s.llm_dim = 3072u;
    s.aligner_hidden_dim = 2048u;
    s.patch_size = 14u;
    s.patch_k_raw = 588u;
    s.patch_k_pad = 640u;
    s.downsample_ratio = 2u;
    s.max_vit_tokens = 4096u;
    s.max_llm_tokens = 1024u;
    s.min_pixels = 0u;
    s.rope_theta = 10000.0f;
    s.rms_eps = 1e-5f;
    s.attn_scale = 1.0f / std::sqrt(128.0f);
    s.has_patch_bias = false;
    s.has_qkv_bias = false;
    s.has_wo_bias = false;
    s.has_aligner_bias = false;
    s.has_pre_norm = true;
    s.merge_kind = VisionMergeKind::Unfold2x2;
    s.gelu_kind = VisionGeluKind::TanhApprox;
    s.delim_kind = VisionDelimKind::BreakEnd;
    s.expected_weight_bytes = 0ull;
    return s;
}

VisionTowerSpec VisionTowerSpec::make_vit_32l_3x3_exact() {
    VisionTowerSpec s;
    s.num_layers = 32u;
    s.dim = 1024u;
    s.num_heads = 16u;
    s.head_dim = 64u;
    s.rope_dim = 32u;
    s.inter_dim = 2816u;
    s.llm_dim = 5120u;
    s.aligner_hidden_dim = 5120u;
    s.patch_size = 14u;
    s.patch_k_raw = 588u;
    s.patch_k_pad = 640u;
    s.downsample_ratio = 3u;
    s.max_vit_tokens = 8960u;
    s.max_llm_tokens = 1024u;
    s.min_pixels = 295936u;
    s.rope_theta = 10000.0f;
    s.rms_eps = 1e-6f;
    s.attn_scale = 1.0f / std::sqrt(64.0f);
    s.has_patch_bias = true;
    s.has_qkv_bias = true;
    s.has_wo_bias = true;
    s.has_aligner_bias = true;
    s.has_pre_norm = false;
    s.merge_kind = VisionMergeKind::Unfold3x3;
    s.gelu_kind = VisionGeluKind::ExactErf;
    s.delim_kind = VisionDelimKind::StartNewlineEnd;
    s.expected_weight_bytes = 970536960ull;
    return s;
}

bool validate_vision_tower_spec(const VisionTowerSpec& spec, std::string& err) {
    if (spec.num_layers == 0 || spec.dim == 0 || spec.num_heads == 0 || spec.head_dim == 0) {
        err = "vision tower spec has zero core dimension";
        return false;
    }
    if (spec.dim != spec.num_heads * spec.head_dim) {
        err = "vision tower spec invariant violated: dim != num_heads * head_dim";
        return false;
    }
    if (spec.rope_dim == 0 || spec.rope_dim > spec.head_dim / 2u || (spec.rope_dim % 2u) != 0u) {
        err = "vision tower spec invalid rope_dim";
        return false;
    }
    if (spec.inter_dim == 0 || spec.llm_dim == 0 || spec.aligner_hidden_dim == 0) {
        err = "vision tower spec has zero MLP/aligner dimension";
        return false;
    }
    if (spec.patch_size == 0 || spec.patch_k_raw != 3u * spec.patch_size * spec.patch_size) {
        err = "vision tower spec patch_k_raw != 3 * patch_size^2";
        return false;
    }
    if (spec.patch_k_pad < spec.patch_k_raw || (spec.patch_k_pad % 64u) != 0u) {
        err = "vision tower spec patch_k_pad must be >= patch_k_raw and 64-aligned";
        return false;
    }
    if (spec.downsample_ratio != 2u && spec.downsample_ratio != 3u) {
        err = "vision tower spec downsample_ratio must be 2 or 3";
        return false;
    }
    if (spec.max_vit_tokens == 0 || spec.max_llm_tokens == 0) {
        err = "vision tower spec token cap must be positive";
        return false;
    }
    if (!(spec.rms_eps > 0.0f) || !(spec.attn_scale > 0.0f) || !(spec.rope_theta > 0.0f)) {
        err = "vision tower spec numeric hyperparameter must be positive";
        return false;
    }
    return true;
}

VisionWeightLayout plan_vision_tower_weights(const VisionTowerSpec& spec) noexcept {
    VisionWeightLayout w;
    uint64_t raw = 0;
    uint64_t al = 0;

    // Patch projection (+ optional bias) + optional pre/post norm
    const uint64_t p_raw = uint64_t(spec.dim) * spec.patch_k_raw * 2ull + (spec.has_patch_bias ? uint64_t(spec.dim) * 2ull : 0ull);
    const uint64_t p_al = al256(uint64_t(spec.dim) * spec.patch_k_pad * 2ull) +
                          (spec.has_patch_bias ? al256(uint64_t(spec.dim) * 2ull) : 0ull);
    const uint64_t norm_b = uint64_t(spec.dim) * 2ull;
    raw += p_raw + norm_b;
    al += p_al + al256(norm_b);
    w.patch_bytes = p_al;

    // Per-layer block (n1, wqkv[+b], wo[+b], n2, w13, w2)
    uint64_t l_raw = 0;
    uint64_t l_al = 0;
    auto add_l = [&](uint64_t b) { l_raw += b; l_al += al256(b); };
    add_l(uint64_t(spec.dim) * 2ull);  // n1
    add_l(uint64_t(3u * spec.dim) * spec.dim * 2ull);  // wqkv
    if (spec.has_qkv_bias) add_l(uint64_t(3u * spec.dim) * 2ull);
    add_l(uint64_t(spec.dim) * spec.dim * 2ull);  // wo
    if (spec.has_wo_bias) add_l(uint64_t(spec.dim) * 2ull);
    add_l(uint64_t(spec.dim) * 2ull);  // n2
    add_l(uint64_t(2u * spec.inter_dim) * spec.dim * 2ull);  // w13
    add_l(uint64_t(spec.dim) * spec.inter_dim * 2ull);  // w2
    w.per_layer_bytes = l_al;
    w.blocks_bytes = l_al * uint64_t(spec.num_layers);
    raw += l_raw * uint64_t(spec.num_layers);
    al += w.blocks_bytes;

    // Merge / Aligner
    const uint64_t unfold_k = uint64_t(spec.downsample_ratio) * uint64_t(spec.downsample_ratio) * uint64_t(spec.dim);
    uint64_t a_raw = 0;
    uint64_t a_al = 0;
    auto add_a = [&](uint64_t b) { a_raw += b; a_al += al256(b); };
    if (spec.merge_kind == VisionMergeKind::Unfold2x2) {
        add_a(uint64_t(spec.aligner_hidden_dim) * unfold_k * 2ull);
        add_a(uint64_t(spec.llm_dim) * spec.aligner_hidden_dim * 2ull);
        add_a(uint64_t(spec.llm_dim) * spec.llm_dim * 2ull);
    } else {
        add_a(uint64_t(spec.aligner_hidden_dim) * unfold_k * 2ull);
        if (spec.has_aligner_bias) add_a(uint64_t(spec.aligner_hidden_dim) * 2ull);
        add_a(uint64_t(spec.llm_dim) * spec.aligner_hidden_dim * 2ull);
        if (spec.has_aligner_bias) add_a(uint64_t(spec.llm_dim) * 2ull);
    }
    w.aligner_bytes = a_al;
    raw += a_raw;
    al += a_al;

    // CPU-resident delimiter embeddings
    const uint64_t n_delims = (spec.delim_kind == VisionDelimKind::StartNewlineEnd) ? 3ull : 2ull;
    w.delimiter_bytes = n_delims * uint64_t(spec.llm_dim) * 2ull;
    w.raw_payload_bytes = raw + w.delimiter_bytes;
    w.total_aligned_bytes = al;
    return w;
}

VisionScratchLayout plan_vision_tower_scratch(const VisionTowerSpec& spec, uint32_t max_vit,
                                              uint32_t head_blk, uint32_t m_tile,
                                              bool stream_mode) noexcept {
    VisionScratchLayout sc;
    const uint64_t mv = max_vit;
    const uint64_t mt = m_tile;
    const uint64_t hb = head_blk;
    const uint64_t dim = spec.dim;
    const uint64_t hds = spec.num_heads;
    const uint64_t hd = spec.head_dim;
    const uint64_t unfold_k = uint64_t(spec.downsample_ratio) * uint64_t(spec.downsample_ratio) * dim;

    uint64_t enc = 0;
    bump_al256(enc, mv * spec.patch_k_pad * 2ull);  // patches
    bump_al256(enc, mv * spec.rope_dim * 4ull);     // cos
    bump_al256(enc, mv * spec.rope_dim * 4ull);     // sin
    bump_al256(enc, mv * dim * 2ull);               // x
    bump_al256(enc, mv * dim * 2ull);               // h
    bump_al256(enc, mv * dim * 2ull);               // o_flat
    bump_al256(enc, mt * (3ull * dim) * 2ull);      // qkv tile
    bump_al256(enc, hds * mv * hd * 2ull);          // q_all
    bump_al256(enc, hds * mv * hd * 2ull);          // k_all
    sc.v_all_bytes = hds * mv * hd * 2ull;
    sc.v_all_offset = bump_al256(enc, sc.v_all_bytes);  // v_all
    bump_al256(enc, hds * mv * hd * 2ull);          // o_all
    bump_al256(enc, hb * mt * mv * 4ull);           // scores f32
    bump_al256(enc, hb * mt * mv * 2ull);           // probs bf16
    bump_al256(enc, mt * (2ull * spec.inter_dim) * 2ull);  // gu
    bump_al256(enc, mt * spec.inter_dim * 2ull);           // sw

    const VisionWeightLayout wl = plan_vision_tower_weights(spec);
    if (stream_mode) {
        sc.ping_pong_weight_bytes = 2ull * al256(wl.per_layer_bytes);
    }
    sc.encoder_peak_bytes = enc + sc.ping_pong_weight_bytes;

    // Aligner stage: x + merged_in + ad_h + proj_out (+ streamed w1/w2 in stream mode)
    uint64_t ali = 0;
    bump_al256(ali, mv * dim * 2ull);
    bump_al256(ali, uint64_t(spec.max_llm_tokens) * unfold_k * 2ull);
    bump_al256(ali, mt * spec.aligner_hidden_dim * 2ull);
    bump_al256(ali, uint64_t(spec.max_llm_tokens) * spec.llm_dim * 2ull);
    if (stream_mode) {
        bump_al256(ali, wl.aligner_bytes);
    }
    sc.aligner_peak_bytes = ali;
    sc.total_bytes = std::max(sc.encoder_peak_bytes, sc.aligner_peak_bytes);
    return sc;
}

bool parse_vision_hpu_mode(const std::string& s, VisionHpuMode& out) {
    std::string lo = s;
    for (char& c : lo) c = char(std::tolower(static_cast<unsigned char>(c)));
    if (lo == "auto") { out = VisionHpuMode::Auto; return true; }
    if (lo == "resident") { out = VisionHpuMode::Resident; return true; }
    if (lo == "stream") { out = VisionHpuMode::Stream; return true; }
    return false;
}

VisionHpuMode resolve_vision_hpu_mode(VisionHpuMode requested, uint64_t free_bytes_post_init,
                                      uint64_t min_resident_free_bytes) noexcept {
    if (requested == VisionHpuMode::Resident || requested == VisionHpuMode::Stream) {
        return requested;
    }
    return (free_bytes_post_init >= min_resident_free_bytes) ? VisionHpuMode::Resident : VisionHpuMode::Stream;
}

bool validate_borrowed_scratch_view(const BorrowedScratchView& view, uint64_t borrow_bytes, std::string& err) {
    if (!view.in_llm_step) {
        err = "borrowed scratch rejected: missing in_llm_step ownership guard";
        return false;
    }
    if (view.in_llm_step->load(std::memory_order_acquire)) {
        err = "borrowed scratch rejected: cannot borrow ephemeral arena while in_llm_step_ == true";
        return false;
    }
    if (view.base_addr == 0 || (view.base_addr & 255ull) != 0ull) {
        err = "borrowed scratch rejected: base_addr must be non-null and 256B-aligned";
        return false;
    }
    if (borrow_bytes == 0 || borrow_bytes > view.union_len) {
        err = "borrowed scratch rejected: borrow_bytes out of [1, union_len] bounds";
        return false;
    }
    return true;
}

void zero_tail_rows_bf16(uint16_t* v_all, uint32_t heads, uint32_t stride_n,
                         uint32_t head_dim, uint32_t n_pad, uint32_t s_bucket) noexcept {
    if (!v_all || !needs_v_tail_zero(n_pad, s_bucket)) return;
    const uint32_t end_n = (s_bucket < stride_n) ? s_bucket : stride_n;
    if (n_pad >= end_n) return;
    const size_t tail_bytes = size_t(end_n - n_pad) * size_t(head_dim) * sizeof(uint16_t);
    for (uint32_t h = 0; h < heads; ++h) {
        uint16_t* row = v_all + (size_t(h) * size_t(stride_n) + size_t(n_pad)) * size_t(head_dim);
        std::memset(row, 0, tail_bytes);
    }
}

void update_vision_interleave_state(VisionInterleaveState& st, const VisionInterleaveConfig& cfg,
                                    bool has_active_decode, double last_itl_ms) noexcept {
    const uint32_t max_b = (cfg.max_b_frame >= 4u) ? 4u : ((cfg.max_b_frame >= 2u) ? 2u : 1u);
    if (!has_active_decode) {
        st.cur_b_frame = max_b;
        st.hi_itl_streak = 0;
        st.lo_itl_streak = 0;
        st.cooldown_remaining = 0;
        return;
    }
    if (st.cooldown_remaining > 0) --st.cooldown_remaining;

    if (last_itl_ms > cfg.itl_down_ms) {
        st.lo_itl_streak = 0;
        ++st.hi_itl_streak;
        if (st.hi_itl_streak >= cfg.down_confirm_steps) {
            if (st.cur_b_frame >= 4u) st.cur_b_frame = 2u;
            else st.cur_b_frame = 1u;
            st.hi_itl_streak = 0;
            st.cooldown_remaining = cfg.up_cooldown_steps;
        }
    } else if (last_itl_ms < cfg.itl_up_ms) {
        st.hi_itl_streak = 0;
        ++st.lo_itl_streak;
        if (st.cooldown_remaining == 0 && st.lo_itl_streak >= cfg.up_cooldown_steps) {
            if (st.cur_b_frame < 2u && max_b >= 2u) st.cur_b_frame = 2u;
            else if (st.cur_b_frame < 4u && max_b >= 4u) st.cur_b_frame = 4u;
            st.lo_itl_streak = 0;
        }
    } else {
        st.hi_itl_streak = 0;
        st.lo_itl_streak = 0;
    }
}

uint32_t select_vision_microbatch_count(const std::vector<uint32_t>& pending_n_vit,
                                        const VisionInterleaveState& st,
                                        const VisionInterleaveConfig& cfg,
                                        bool has_active_decode) noexcept {
    if (pending_n_vit.empty()) return 0u;
    const uint32_t first_n = pending_n_vit[0];
    if (has_active_decode && first_n > cfg.high_res_vit_threshold) {
        return 1u;
    }
    uint32_t cand = has_active_decode ? std::min(st.cur_b_frame, cfg.max_b_frame) : cfg.max_b_frame;
    cand = (cand >= 4u) ? 4u : ((cand >= 2u) ? 2u : 1u);
    cand = std::min<uint32_t>(cand, uint32_t(pending_n_vit.size()));
    while (cand > 1u) {
        uint64_t sum = 0;
        bool has_hi = false;
        for (uint32_t i = 0; i < cand; ++i) {
            sum += pending_n_vit[i];
            if (has_active_decode && pending_n_vit[i] > cfg.high_res_vit_threshold) has_hi = true;
        }
        if (!has_hi && sum <= cfg.max_batch_tokens) {
            return cand;
        }
        cand = (cand == 4u) ? 2u : 1u;
    }
    return 1u;
}

bool should_yield_to_prefill(VisionInterleaveState& st, bool has_active_prefill) noexcept {
    if (!has_active_prefill) {
        st.prefill_turn_next = false;
        return false;
    }
    const bool yield_now = st.prefill_turn_next;
    st.prefill_turn_next = !st.prefill_turn_next;
    return yield_now;
}

bool parse_hpu_vision_arg(const std::string& ep, const std::string& default_bundle_path, std::string& out_bundle) {
    std::string lo = ep;
    for (char& c : lo) c = char(std::tolower(static_cast<unsigned char>(c)));
    if (lo == "hpu") {
        out_bundle = default_bundle_path;
        return true;
    }
    if (lo.rfind("hpu://", 0) == 0) {
        out_bundle = ep.substr(6);
        if (out_bundle.empty()) {
            out_bundle = default_bundle_path;
        }
        return true;
    }
    return false;
}

bool is_http_vision_url(const std::string& url) {
    std::string lo;
    lo.reserve(8);
    for (size_t i = 0; i < url.size() && i < 8; ++i) {
        lo.push_back(char(std::tolower(static_cast<unsigned char>(url[i]))));
    }
    return lo.rfind("http://", 0) == 0 || lo.rfind("https://", 0) == 0;
}

VisionPipeline::~VisionPipeline() {
    begin_shutdown();
}

#if defined(G2M_CPU_ONLY)
// Zero-SynapseAI CPU-only build: HPU vision encoders are unavailable (fail-closed at init_hpu / init_tower_hpu).
struct HpuVisionEncoder::Impl {};
HpuVisionEncoder::~HpuVisionEncoder() = default;
uint64_t HpuVisionEncoder::cache_hits() const noexcept { return 0ull; }
uint64_t HpuVisionEncoder::cache_misses() const noexcept { return 0ull; }
uint64_t HpuVisionEncoder::encode_count() const noexcept { return 0ull; }

struct VisionTowerRunner::Impl {};
VisionTowerRunner::~VisionTowerRunner() = default;
VisionHpuMode VisionTowerRunner::active_mode() const noexcept { return VisionHpuMode::Auto; }
bool VisionTowerRunner::host_slab_is_hugepage() const noexcept { return false; }
uint64_t VisionTowerRunner::borrowed_scratch_bytes() const noexcept { return 0ull; }
uint64_t VisionTowerRunner::weights_bytes() const noexcept { return 0ull; }
uint64_t VisionTowerRunner::scratch_bytes() const noexcept { return 0ull; }
uint64_t VisionTowerRunner::encode_count() const noexcept { return 0ull; }
double VisionTowerRunner::last_encode_ms() const noexcept { return 0.0; }
#endif

void VisionPipeline::init_hpu(Device& dev, Stream& stream, DirectRuntime& rt,
                              const std::string& bundle_path,
                              const std::string& mme_desc_dir,
                              const std::string& tpc_obj_dir,
                              const std::string& fallback_endpoint,
                              int timeout_ms,
                              uint64_t hidden_dim,
                              std::function<void()> on_job_enqueued,
                              size_t lru_cache_bytes) {
#if defined(G2M_CPU_ONLY)
    (void)dev;
    (void)stream;
    (void)rt;
    (void)bundle_path;
    (void)mme_desc_dir;
    (void)tpc_obj_dir;
    (void)fallback_endpoint;
    (void)timeout_ms;
    (void)hidden_dim;
    (void)on_job_enqueued;
    (void)lru_cache_bytes;
    throw std::runtime_error("g2m_vision: HPU vision encoder is unavailable in G2M_CPU_ONLY build");
#else
    std::error_code ec;
    if (!std::filesystem::is_regular_file(bundle_path, ec)) {
        throw std::runtime_error("g2m_vision: HPU vision bundle not found: '" + bundle_path + "'");
    }
    hpu_ = std::make_unique<HpuVisionEncoder>(dev, stream, rt, bundle_path, mme_desc_dir, tpc_obj_dir, lru_cache_bytes);
    fallback_endpoint_ = fallback_endpoint;
    timeout_ms_ = (timeout_ms > 0) ? timeout_ms : 180000;
    on_job_enqueued_ = std::move(on_job_enqueued);
    client_ = std::make_shared<VisionSidecarClient>(std::string{}, fallback_endpoint, timeout_ms, hidden_dim);
    client_->set_local_image_encoder(
        [this](const std::vector<VisionImageReqSpec>& specs,
               std::vector<VisionEncodedSpan>& out_spans,
               std::string& err, int& out_http_status,
               std::string& used_endpoint, bool& allow_sidecar_fallback) {
            return encode_images(specs, out_spans, err, out_http_status, used_endpoint, allow_sidecar_fallback);
        },
        "hpu-direct-scal");
    backend_name_ = "hpu";
#endif
}

void VisionPipeline::init_tower_hpu(const Device& dev, const Stream& stream, DirectRuntime& rt,
                                    const VisionTowerSpec& spec,
                                    const std::string& bundle_path,
                                    VisionHpuMode requested_mode,
                                    BorrowedScratchView borrowed_scratch,
                                    const std::string& tpc_obj_dir,
                                    const std::string& fallback_endpoint,
                                    int timeout_ms,
                                    VideoDecoderBackend video_backend,
                                    size_t meta_cache_bytes,
                                    std::function<void()> on_job_enqueued) {
#if defined(G2M_CPU_ONLY)
    (void)dev; (void)stream; (void)rt; (void)spec; (void)bundle_path; (void)requested_mode;
    (void)borrowed_scratch; (void)tpc_obj_dir; (void)fallback_endpoint; (void)timeout_ms;
    (void)video_backend; (void)meta_cache_bytes; (void)on_job_enqueued;
    throw std::runtime_error("g2m_vision: VisionTowerRunner unavailable in G2M_CPU_ONLY build");
#else
    std::error_code ec;
    if (!std::filesystem::is_regular_file(bundle_path, ec)) {
        throw std::runtime_error("g2m_vision: HPU vision bundle not found: '" + bundle_path + "'");
    }
    hpu_.reset();
    tower_spec_ = spec;
    tower_ = std::make_unique<VisionTowerRunner>(dev, stream, rt, spec, bundle_path,
                                                 requested_mode, borrowed_scratch, tpc_obj_dir);
    hpu_mode_ = tower_->active_mode();
    fallback_endpoint_ = fallback_endpoint;
    timeout_ms_ = (timeout_ms > 0) ? timeout_ms : 180000;
    on_job_enqueued_ = std::move(on_job_enqueued);
    video_backend_req_ = video_backend;
    if (video_backend != VideoDecoderBackend::PyAv) {
        libav_ = std::make_unique<LibavVideoDecoder>();
        if (libav_->try_load()) {
            const auto [vu, vc, vf, vs] = libav_->major_versions();
            video_backend_active_ = "libav-lgpl";
            std::fprintf(stderr,
                         "[g2m_vision] loaded LGPL libav (avutil=%d avcodec=%d avformat=%d swscale=%d)\n",
                         vu, vc, vf, vs);
        } else {
            video_backend_active_ = fallback_endpoint_.empty() ? "unavailable" : "pyav-fallback";
            std::fprintf(stderr, "[g2m_vision] libav disabled (%s); video backend=%s\n",
                         libav_->fallback_reason().c_str(), video_backend_active_.c_str());
        }
    } else {
        video_backend_active_ = "pyav";
    }

    const std::string mode_lbl = (hpu_mode_ == VisionHpuMode::Stream) ? "stream" : "resident";
    client_ = std::make_shared<VisionSidecarClient>(std::string{}, fallback_endpoint, timeout_ms,
                                                    uint64_t(spec.llm_dim));
    client_->set_backend_info(mode_lbl, video_backend_active_);
    if (meta_cache_bytes > 0) {
        auto mc = std::make_shared<VisionMetaCache>(meta_cache_bytes);
        (void)mc->set_epoch("hpu-tower-" + mode_lbl, tower_->bundle_sha256_prefix(), "bf16");
        client_->set_meta_cache(std::move(mc));
    }
    client_->set_local_image_encoder(
        [this](const std::vector<VisionImageReqSpec>& specs,
               std::vector<VisionEncodedSpan>& out_spans,
               std::string& err, int& out_http_status,
               std::string& used_endpoint, bool& allow_sidecar_fallback) {
            return encode_tower_images(specs, out_spans, err, out_http_status, used_endpoint, allow_sidecar_fallback);
        },
        "hpu-tower-" + mode_lbl);
    client_->set_local_raw_image_encoder_inline(
        [this](const uint8_t* raw_data, size_t raw_len, int max_n_token,
               VisionEncodedSpan& out_span, std::string& err,
               int& out_http_status, std::string& used_endpoint, bool& allow_sidecar_fallback) {
            return encode_tower_raw_image_inline(raw_data, raw_len, max_n_token,
                                                 out_span, err, out_http_status, used_endpoint, allow_sidecar_fallback);
        });
    client_->set_local_video_encoder(
        [this](const VisionVideoReqSpec& vspec,
               VisionEncodedVideo& out_vid,
               std::string& err, int& out_http_status,
               std::string& used_endpoint, bool& allow_sidecar_fallback) {
            return encode_tower_video(vspec, out_vid, err, out_http_status, used_endpoint, allow_sidecar_fallback);
        });
    backend_name_ = "hpu-tower-" + mode_lbl;
#endif
}

void VisionPipeline::init_sidecar(const std::string& primary_endpoint,
                                  const std::string& fallback_endpoint,
                                  int timeout_ms,
                                  uint64_t hidden_dim) {
    hpu_.reset();
    fallback_endpoint_ = fallback_endpoint;
    on_job_enqueued_ = nullptr;
    client_ = std::make_shared<VisionSidecarClient>(primary_endpoint, fallback_endpoint, timeout_ms, hidden_dim);
    backend_name_ = client_->enabled() ? "sidecar" : "none";
}

void VisionPipeline::init_local_hook(const std::string& fallback_endpoint,
                                     int timeout_ms,
                                     uint64_t hidden_dim,
                                     VisionSidecarClient::LocalImageEncoderFn fn,
                                     const std::string& backend_label,
                                     const std::string& endpoint_label) {
    hpu_.reset();
    fallback_endpoint_ = fallback_endpoint;
    on_job_enqueued_ = nullptr;
    client_ = std::make_shared<VisionSidecarClient>(std::string{}, fallback_endpoint, timeout_ms, hidden_dim);
    client_->set_local_image_encoder(std::move(fn), endpoint_label);
    backend_name_ = backend_label;
}

bool VisionPipeline::encode_images(const std::vector<VisionImageReqSpec>& specs,
                                   std::vector<VisionEncodedSpan>& out_spans,
                                   std::string& err, int& out_http_status,
                                   std::string& used_endpoint, bool& allow_sidecar_fallback) {
    out_spans.clear();
    allow_sidecar_fallback = false;
    used_endpoint = "hpu-direct-scal";
#if defined(G2M_CPU_ONLY)
    (void)specs;
    err = "HPU vision encoder is unavailable in G2M_CPU_ONLY build";
    out_http_status = 500;
    return false;
#else
    if (!hpu_ || !client_) {
        err = "HPU vision encoder is not initialized";
        out_http_status = 500;
        return false;
    }
    const bool has_fb = !fallback_endpoint_.empty();
    std::vector<std::string> created_paths;
    auto cleanup_partial = [&]() {
        if (!created_paths.empty()) client_->release_spans("", created_paths);
        out_spans.clear();
    };
    out_spans.reserve(specs.size());
    for (const auto& spec : specs) {
        if (is_http_vision_url(spec.url)) {
            cleanup_partial();
            if (has_fb) {
                allow_sidecar_fallback = true;
                err = "remote URL routed to fallback vision sidecar";
                out_http_status = 502;
            } else {
                err = "SSRF/URL policy: HPU vision accepts base64 data:image/ URIs; configure --vision-fallback-endpoint for remote URLs";
                out_http_status = 400;
            }
            return false;
        }
        std::vector<uint8_t> raw_bytes;
        if (!decode_image_data_uri(spec.url, raw_bytes, err, out_http_status)) {
            cleanup_partial();
            return false;
        }
        uint8_t in_sha[32]{};
        vision_sha256(raw_bytes.data(), raw_bytes.size(), in_sha);
        const int max_tok = clamp_vision_max_tokens(spec.max_n_token, HpuVisionEncoder::kMaxLlmTokens);
        VisionEncodeOutput out;
        if (!hpu_->lookup_cache(in_sha, max_tok, out)) {
            VisionDecodedImage dec;
            bool unsupported_fmt = false;
            if (!decode_image_bytes(raw_bytes.data(), raw_bytes.size(), dec, err, out_http_status, &unsupported_fmt)) {
                cleanup_partial();
                if (unsupported_fmt && has_fb) allow_sidecar_fallback = true;
                return false;
            }
            VisionPreprocessedImage prep;
            if (!preprocess_pixtral_rgb(dec, in_sha, max_tok, prep, err, out_http_status)) {
                cleanup_partial();
                if (has_fb && err.find("4096") != std::string::npos) allow_sidecar_fallback = true;
                return false;
            }
            auto job = std::make_shared<HpuJob>();
            job->prep = std::move(prep);
            std::future<VisionEncodeOutput> fut = job->prom.get_future();
            {
                std::lock_guard<std::mutex> lk(vis_mu_);
                if (shutting_down_) {
                    cleanup_partial();
                    err = "Server is shutting down";
                    out_http_status = 503;
                    return false;
                }
                vis_q_.push_back(job);
            }
            // Invoke wakeup callback strictly outside vis_mu_ (acyclic lock order).
            if (on_job_enqueued_) on_job_enqueued_();
            if (fut.wait_for(std::chrono::milliseconds(timeout_ms_)) != std::future_status::ready) {
                job->cancelled.store(true, std::memory_order_release);
                cleanup_partial();
                err = "HPU vision encode timed out after " + std::to_string(timeout_ms_) + " ms";
                out_http_status = 504;
                if (has_fb) allow_sidecar_fallback = true;
                return false;
            }
            try {
                out = fut.get();
            } catch (const std::exception& e) {
                cleanup_partial();
                err = std::string("HPU vision encode failed: ") + e.what();
                out_http_status = 500;
                return false;
            }
            hpu_->insert_cache(in_sha, max_tok, out);
        }
        const size_t n_bytes = out.span_bf16.size() * 2u;
        std::string shm_path;
        if (!client_->materialize_raw_span(out.span_bf16.data(), n_bytes, shm_path, err)) {
            cleanup_partial();
            out_http_status = 500;
            return false;
        }
        created_paths.push_back(shm_path);
        VisionEncodedSpan sp;
        sp.n_tokens = int32_t(out.plan.n_tokens);
        sp.n_bytes = uint64_t(n_bytes);
        std::memcpy(sp.sha256, out.span_sha256, 32u);
        sp.sha256_hex = out.span_sha256_hex;
        sp.shm_path = std::move(shm_path);
        sp.cache_hit = out.cache_hit;
        out_spans.push_back(std::move(sp));
    }
    return true;
#endif
}

bool VisionPipeline::encode_tower_raw_image_inline(const uint8_t* raw_data, size_t raw_len, int max_n_token,
                                                   VisionEncodedSpan& out_span, std::string& err,
                                                   int& out_http_status, std::string& used_endpoint,
                                                   bool& allow_sidecar_fallback) {
    out_span = VisionEncodedSpan{};
    allow_sidecar_fallback = false;
    used_endpoint = backend_name_;
#if defined(G2M_CPU_ONLY)
    (void)raw_data; (void)raw_len; (void)max_n_token;
    err = "VisionTowerRunner unavailable in G2M_CPU_ONLY build";
    out_http_status = 500;
    return false;
#else
    if (!tower_ || !client_) {
        err = "HPU vision tower is not initialized";
        out_http_status = 500;
        return false;
    }
    const bool has_fb = !fallback_endpoint_.empty();
    uint8_t in_sha[32]{};
    vision_sha256(raw_data, raw_len, in_sha);
    VisionDecodedImage dec;
    bool unsupported_fmt = false;
    if (!decode_image_bytes(raw_data, raw_len, dec, err, out_http_status, &unsupported_fmt)) {
        if (unsupported_fmt && has_fb) allow_sidecar_fallback = true;
        return false;
    }
    VisionPreprocessedImage prep;
    const int eff_max = clamp_vision_max_tokens(max_n_token, tower_spec_.max_llm_tokens);
    if (!preprocess_norm_centered_rgb(dec, in_sha, eff_max, prep, err, out_http_status,
                                      int(tower_spec_.min_pixels), int(tower_spec_.max_vit_tokens))) {
        if (has_fb && err.find("limit") != std::string::npos) allow_sidecar_fallback = true;
        return false;
    }
    VisionEncodeOutput vout;
    try {
        tower_->encode_preprocessed_hpu(prep, vout);
    } catch (const std::exception& e) {
        err = std::string("HPU inline vision encode failed: ") + e.what();
        out_http_status = 500;
        return false;
    }
    const size_t n_bytes = vout.span_bf16.size() * 2u;
    std::string shm_path;
    if (!client_->materialize_raw_span(vout.span_bf16.data(), n_bytes, shm_path, err)) {
        out_http_status = 500;
        return false;
    }
    out_span.n_tokens = int32_t(vout.plan.n_tokens);
    out_span.n_bytes = uint64_t(n_bytes);
    std::memcpy(out_span.sha256, vout.span_sha256, 32u);
    out_span.sha256_hex = vout.span_sha256_hex;
    out_span.shm_path = std::move(shm_path);
    out_span.cache_hit = false;
    return true;
#endif
}

bool VisionPipeline::encode_tower_images(const std::vector<VisionImageReqSpec>& specs,
                                         std::vector<VisionEncodedSpan>& out_spans,
                                         std::string& err, int& out_http_status,
                                         std::string& used_endpoint, bool& allow_sidecar_fallback) {
    out_spans.clear();
    allow_sidecar_fallback = false;
    used_endpoint = backend_name_;
#if defined(G2M_CPU_ONLY)
    (void)specs;
    err = "VisionTowerRunner unavailable in G2M_CPU_ONLY build";
    out_http_status = 500;
    return false;
#else
    if (!tower_ || !client_) {
        err = "HPU vision tower is not initialized";
        out_http_status = 500;
        return false;
    }
    const bool has_fb = !fallback_endpoint_.empty();
    std::vector<VisionPreprocessedImage> preps;
    preps.reserve(specs.size());
    for (const auto& spec : specs) {
        if (is_http_vision_url(spec.url)) {
            if (has_fb) {
                allow_sidecar_fallback = true;
                err = "remote URL routed to fallback vision sidecar";
                out_http_status = 502;
            } else {
                err = "SSRF/URL policy: HPU vision accepts base64 data:image/ URIs";
                out_http_status = 400;
            }
            return false;
        }
        std::vector<uint8_t> raw_bytes;
        if (!decode_image_data_uri(spec.url, raw_bytes, err, out_http_status)) return false;
        uint8_t in_sha[32]{};
        vision_sha256(raw_bytes.data(), raw_bytes.size(), in_sha);
        VisionDecodedImage dec;
        bool unsupported_fmt = false;
        if (!decode_image_bytes(raw_bytes.data(), raw_bytes.size(), dec, err, out_http_status, &unsupported_fmt)) {
            if (unsupported_fmt && has_fb) allow_sidecar_fallback = true;
            return false;
        }
        VisionPreprocessedImage prep;
        const int eff_max = clamp_vision_max_tokens(spec.max_n_token, tower_spec_.max_llm_tokens);
        if (!preprocess_norm_centered_rgb(dec, in_sha, eff_max, prep, err, out_http_status,
                                          int(tower_spec_.min_pixels), int(tower_spec_.max_vit_tokens))) {
            if (has_fb && err.find("limit") != std::string::npos) allow_sidecar_fallback = true;
            return false;
        }
        preps.push_back(std::move(prep));
    }

    std::vector<VisionEncodeOutput> outs;
    if (preps.size() == 1u) {
        auto job = std::make_shared<HpuJob>();
        job->prep = std::move(preps[0]);
        auto fut = job->prom.get_future();
        {
            std::lock_guard<std::mutex> lk(vis_mu_);
            if (shutting_down_) {
                err = "Server is shutting down";
                out_http_status = 503;
                return false;
            }
            vis_q_.push_back(job);
        }
        if (on_job_enqueued_) on_job_enqueued_();
        if (fut.wait_for(std::chrono::milliseconds(timeout_ms_)) != std::future_status::ready) {
            job->cancelled.store(true, std::memory_order_release);
            err = "HPU vision tower encode timed out";
            out_http_status = 504;
            if (has_fb) allow_sidecar_fallback = true;
            return false;
        }
        try {
            outs.push_back(fut.get());
        } catch (const std::exception& e) {
            err = std::string("HPU vision tower encode failed: ") + e.what();
            out_http_status = 500;
            return false;
        }
    } else {
        auto bjob = std::make_shared<HpuBatchJob>();
        bjob->preps = std::move(preps);
        auto fut = bjob->prom.get_future();
        {
            std::lock_guard<std::mutex> lk(vis_mu_);
            if (shutting_down_) {
                err = "Server is shutting down";
                out_http_status = 503;
                return false;
            }
            vis_batch_q_.push_back(bjob);
        }
        if (on_job_enqueued_) on_job_enqueued_();
        if (fut.wait_for(std::chrono::milliseconds(timeout_ms_)) != std::future_status::ready) {
            bjob->cancelled.store(true, std::memory_order_release);
            err = "HPU vision tower batch encode timed out";
            out_http_status = 504;
            if (has_fb) allow_sidecar_fallback = true;
            return false;
        }
        try {
            outs = fut.get();
        } catch (const std::exception& e) {
            err = std::string("HPU vision tower batch encode failed: ") + e.what();
            out_http_status = 500;
            return false;
        }
    }

    std::vector<std::string> created_paths;
    out_spans.reserve(outs.size());
    for (const auto& vout : outs) {
        const size_t n_bytes = vout.span_bf16.size() * 2u;
        std::string shm_path;
        if (!client_->materialize_raw_span(vout.span_bf16.data(), n_bytes, shm_path, err)) {
            if (!created_paths.empty()) client_->release_spans("", created_paths);
            out_spans.clear();
            out_http_status = 500;
            return false;
        }
        created_paths.push_back(shm_path);
        VisionEncodedSpan sp;
        sp.n_tokens = int32_t(vout.plan.n_tokens);
        sp.n_bytes = uint64_t(n_bytes);
        std::memcpy(sp.sha256, vout.span_sha256, 32u);
        sp.sha256_hex = vout.span_sha256_hex;
        sp.shm_path = std::move(shm_path);
        sp.cache_hit = false;
        out_spans.push_back(std::move(sp));
    }
    return true;
#endif
}

bool VisionPipeline::encode_tower_video(const VisionVideoReqSpec& spec,
                                        VisionEncodedVideo& out_vid,
                                        std::string& err, int& out_http_status,
                                        std::string& used_endpoint, bool& allow_sidecar_fallback) {
    out_vid = VisionEncodedVideo{};
    allow_sidecar_fallback = false;
    used_endpoint = backend_name_;
#if defined(G2M_CPU_ONLY)
    (void)spec;
    err = "VisionTowerRunner unavailable in G2M_CPU_ONLY build";
    out_http_status = 500;
    return false;
#else
    if (!tower_ || !client_) {
        err = "HPU vision tower is not initialized";
        out_http_status = 500;
        return false;
    }
    const bool has_fb = !fallback_endpoint_.empty();
    if (video_backend_req_ == VideoDecoderBackend::PyAv || !libav_ || !libav_->is_available()) {
        if (has_fb) {
            allow_sidecar_fallback = true;
            err = libav_ ? libav_->fallback_reason() : "video decoder set to pyav";
            out_http_status = 502;
        } else {
            err = "LGPL libav unavailable and no --vision-fallback-endpoint configured";
            out_http_status = 400;
        }
        return false;
    }
    if (is_http_vision_url(spec.url)) {
        if (has_fb) {
            allow_sidecar_fallback = true;
            err = "remote video URL routed to fallback vision sidecar";
            out_http_status = 502;
        } else {
            err = "HPU video accepts base64 data:video/ URIs; configure --vision-fallback-endpoint for remote URLs";
            out_http_status = 400;
        }
        return false;
    }
    std::vector<uint8_t> raw_bytes;
    if (!decode_video_data_uri(spec.url, raw_bytes, err, out_http_status)) return false;

    DecodedVideoPlan plan;
    bool fb_pyav = false;
    if (!libav_->extract_frames(raw_bytes.data(), raw_bytes.size(),
                                spec.max_frames, spec.target_total_tokens,
                                plan, err, fb_pyav)) {
        if (fb_pyav && has_fb) {
            allow_sidecar_fallback = true;
            out_http_status = 502;
        } else {
            out_http_status = 400;
        }
        return false;
    }

    std::vector<VisionPreprocessedImage> preps;
    preps.reserve(plan.frames.size());
    for (const auto& df : plan.frames) {
        VisionDecodedImage dec;
        dec.width = df.width;
        dec.height = df.height;
        dec.rgb = df.rgb24;
        uint8_t fsha[32]{};
        vision_sha256(df.rgb24.data(), df.rgb24.size(), fsha);
        VisionPreprocessedImage prep;
        const int eff_vf_max = clamp_vision_max_tokens(plan.per_frame_max_tokens, tower_spec_.max_llm_tokens);
        if (!preprocess_norm_centered_rgb(dec, fsha, eff_vf_max, prep, err, out_http_status,
                                          int(tower_spec_.min_pixels), int(tower_spec_.max_vit_tokens))) {
            return false;
        }
        preps.push_back(std::move(prep));
    }

    auto bjob = std::make_shared<HpuBatchJob>();
    bjob->preps = std::move(preps);
    auto fut = bjob->prom.get_future();
    {
        std::lock_guard<std::mutex> lk(vis_mu_);
        if (shutting_down_) {
            err = "Server is shutting down";
            out_http_status = 503;
            return false;
        }
        vis_batch_q_.push_back(bjob);
    }
    if (on_job_enqueued_) on_job_enqueued_();
    if (fut.wait_for(std::chrono::milliseconds(timeout_ms_)) != std::future_status::ready) {
        bjob->cancelled.store(true, std::memory_order_release);
        err = "HPU video encode timed out";
        out_http_status = 504;
        if (has_fb) allow_sidecar_fallback = true;
        return false;
    }
    std::vector<VisionEncodeOutput> outs;
    try {
        outs = fut.get();
    } catch (const std::exception& e) {
        err = std::string("HPU video encode failed: ") + e.what();
        out_http_status = 500;
        return false;
    }
    if (outs.size() != plan.frames.size()) {
        err = "HPU video encode returned mismatched frame count";
        out_http_status = 500;
        return false;
    }

    std::vector<std::string> created_paths;
    out_vid.duration_sec = plan.duration_sec;
    out_vid.per_frame_max_tokens = plan.per_frame_max_tokens;
    out_vid.frames.reserve(outs.size());
    int total_toks = 0;
    for (size_t i = 0; i < outs.size(); ++i) {
        const auto& vout = outs[i];
        const auto& df = plan.frames[i];
        const size_t n_bytes = vout.span_bf16.size() * 2u;
        std::string shm_path;
        if (!client_->materialize_raw_span(vout.span_bf16.data(), n_bytes, shm_path, err)) {
            if (!created_paths.empty()) client_->release_spans("", created_paths);
            out_vid = VisionEncodedVideo{};
            out_http_status = 500;
            return false;
        }
        created_paths.push_back(shm_path);
        VisionEncodedVideoFrame vf;
        vf.index = df.index;
        vf.timestamp_sec = df.timestamp_sec;
        vf.label = df.label;
        vf.is_scene_cut = df.is_scene_cut;
        vf.span.n_tokens = int32_t(vout.plan.n_tokens);
        vf.span.n_bytes = uint64_t(n_bytes);
        std::memcpy(vf.span.sha256, vout.span_sha256, 32u);
        vf.span.sha256_hex = vout.span_sha256_hex;
        vf.span.shm_path = std::move(shm_path);
        total_toks += vout.plan.n_tokens;
        out_vid.frames.push_back(std::move(vf));
    }
    out_vid.total_vision_tokens = total_toks;
    used_endpoint = backend_name_ + "+" + plan.backend_used;
    return true;
#endif
}

size_t VisionPipeline::drain_interleaved(bool has_active_decode, bool has_active_prefill, double last_itl_ms) {
    update_vision_interleave_state(interleave_st_, interleave_cfg_, has_active_decode, last_itl_ms);
    if (queued_job_count() == 0) return 0u;
    if (should_yield_to_prefill(interleave_st_, has_active_prefill)) return 0u;
    const uint32_t budget = has_active_decode ? std::max(1u, interleave_st_.cur_b_frame) : 4u;
    return drain_one_microbatch(budget);
}

size_t VisionPipeline::drain_one_microbatch(uint32_t max_frames) {
#if defined(G2M_CPU_ONLY)
    (void)max_frames;
    return 0u;
#else
    if ((!hpu_ && !tower_) || max_frames == 0) return 0u;
    size_t processed = 0;

    // 1. Drain any pending packed batch jobs first (preserves multi-frame weight amortization).
    if (tower_) {
        std::shared_ptr<HpuBatchJob> bj;
        {
            std::lock_guard<std::mutex> lk(vis_mu_);
            if (!vis_batch_q_.empty()) {
                bj = std::move(vis_batch_q_.front());
                vis_batch_q_.pop_front();
            }
        }
        if (bj) {
            if (bj->cancelled.load(std::memory_order_acquire)) {
                bj->prom.set_exception(std::make_exception_ptr(std::runtime_error("vision batch cancelled")));
            } else {
                try {
                    std::vector<VisionEncodeOutput> bouts;
                    tower_->encode_batch_preprocessed_hpu(bj->preps, bouts);
                    bj->prom.set_value(std::move(bouts));
                } catch (...) {
                    bj->prom.set_exception(std::current_exception());
                }
            }
            return 1u;
        }
    }

    // 2. Drain up to max_frames single-image jobs (using tower_ batch packing when >1 queued).
    if (tower_) {
        std::vector<std::shared_ptr<HpuJob>> jobs;
        {
            std::lock_guard<std::mutex> lk(vis_mu_);
            std::vector<uint32_t> lens;
            for (const auto& j : vis_q_) lens.push_back(uint32_t(j->prep.n_pad));
            const uint32_t take = std::min<uint32_t>(
                max_frames,
                select_vision_microbatch_count(lens, interleave_st_, interleave_cfg_, /*has_active_decode=*/false));
            for (uint32_t i = 0; i < take && !vis_q_.empty(); ++i) {
                jobs.push_back(std::move(vis_q_.front()));
                vis_q_.pop_front();
            }
        }
        if (!jobs.empty()) {
            std::vector<std::shared_ptr<HpuJob>> live;
            std::vector<VisionPreprocessedImage> preps;
            for (auto& j : jobs) {
                if (j->cancelled.load(std::memory_order_acquire)) {
                    j->prom.set_exception(std::make_exception_ptr(std::runtime_error("vision job cancelled")));
                } else {
                    live.push_back(j);
                    preps.push_back(j->prep);
                }
            }
            if (!live.empty()) {
                try {
                    std::vector<VisionEncodeOutput> outs;
                    tower_->encode_batch_preprocessed_hpu(preps, outs);
                    for (size_t i = 0; i < live.size(); ++i) {
                        live[i]->prom.set_value(std::move(outs[i]));
                    }
                } catch (...) {
                    auto ep = std::current_exception();
                    for (auto& j : live) {
                        try { j->prom.set_exception(ep); } catch (...) {}
                    }
                }
            }
            processed += jobs.size();
        }
        return processed;
    }

    while (processed < size_t(max_frames)) {
        std::shared_ptr<HpuJob> vj;
        {
            std::lock_guard<std::mutex> lk(vis_mu_);
            if (vis_q_.empty()) break;
            vj = std::move(vis_q_.front());
            vis_q_.pop_front();
        }
        if (vj->cancelled.load(std::memory_order_acquire)) {
            vj->prom.set_exception(std::make_exception_ptr(std::runtime_error("vision job cancelled")));
            ++processed;
            continue;
        }
        try {
            VisionEncodeOutput vout;
            hpu_->encode_preprocessed_hpu(vj->prep, vout);
            vj->prom.set_value(std::move(vout));
        } catch (...) {
            vj->prom.set_exception(std::current_exception());
        }
        ++processed;
    }
    return processed;
#endif
}

void VisionPipeline::drain_hpu_jobs() {
    while (drain_one_microbatch(4u) > 0u) {
    }
}

size_t VisionPipeline::queued_job_count() const {
    std::lock_guard<std::mutex> lk(vis_mu_);
    return vis_q_.size() + vis_batch_q_.size();
}

void VisionPipeline::begin_shutdown() {
    std::deque<std::shared_ptr<HpuJob>> local_vis;
    std::deque<std::shared_ptr<HpuBatchJob>> local_batch;
    {
        std::lock_guard<std::mutex> lk(vis_mu_);
        shutting_down_ = true;
        local_vis.swap(vis_q_);
        local_batch.swap(vis_batch_q_);
    }
    for (auto& vj : local_vis) {
        vj->cancelled.store(true, std::memory_order_release);
        try {
            vj->prom.set_exception(std::make_exception_ptr(std::runtime_error("Server is shutting down")));
        } catch (...) {
        }
    }
    for (auto& bj : local_batch) {
        bj->cancelled.store(true, std::memory_order_release);
        try {
            bj->prom.set_exception(std::make_exception_ptr(std::runtime_error("Server is shutting down")));
        } catch (...) {
        }
    }
}

}  // namespace g2m
