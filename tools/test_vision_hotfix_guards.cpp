// SPDX-License-Identifier: Apache-2.0
// Pure-CPU L0 prove-red / prove-green regression suite for Lane B10-Prod-VL-P0:
//   P0-1  : ClusterScheduler VL launch failure (concurrent SIGSEGV, slot/KV/lease leak, active_count=-1, zombie AP)
//   P0-2  : Vision max_n_token=2048 clamp SSOT + 2702x644 / 84000x14 arena bounds guard
//   P1-5  : PrefillDpWave deferred VL materialization gate
//   P1-6  : Unified 64-span HTTP cap + mixed salt_mismatch without re-encoding materialized items + stale radix_hit invalidation
//   P1-7  : OOM EvictAndRequeue preserves vl_shm_leases & shm_path across recompute, releases on terminal free_slot
//   P1-8  : SSE resource_releaser on pre-header disconnect & ignore_eos empty-delta write failure cancel
//   P1-9  : Single ETag header on /v1/radix_digest (200 & 304) + Seqlock concurrent stress
//   P1-10 : LibavVideoDecoder seek overflow UB guard, 4-lib LGPL firewall, frame cap
#ifdef NDEBUG
#undef NDEBUG
#endif

#include "g2m/bounded_w8a8.hpp"
#include "g2m/dsv41_chat_codec.hpp"
#include "g2m/mistral_chat_codec.hpp"
#include "g2m/model_backend.hpp"
#include "g2m/prefix_radix_cache.hpp"
#include "g2m/serving_engine.hpp"
#include "g2m/serving_frontend.hpp"
#include "g2m/step_frame.hpp"
#include "g2m/tokenizer.hpp"
#include "g2m/vision_client.hpp"
#include "g2m/vision_encoder.hpp"
#include "g2m/vision_meta_cache.hpp"
#include "g2m/vision_video_decoder.hpp"
#include "httplib/httplib.h"

#include <nlohmann/json.hpp>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace g2m;

namespace {

constexpr int32_t kEosId = 2;
constexpr int32_t kThinkCloseId = 6;
constexpr int32_t kImgTokId = 10;
constexpr int32_t kByteBase = 16;
constexpr int32_t kVocabSize = 272;

std::string write_mock_tekken(const char* tag) {
    const std::string path = "/tmp/g2m_test_vl_p0_tok_" + std::string(tag) + "_" +
                             std::to_string(long(::getpid())) + ".json";
    static const char kB64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    auto b64_1 = [&](uint8_t b) {
        std::string s;
        s.push_back(kB64[b >> 2]);
        s.push_back(kB64[(b & 3) << 4]);
        s.append("==");
        return s;
    };
    ojson j;
    j["config"] = {
        {"pattern", "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+|\\s+|."},
        {"default_vocab_size", kVocabSize},
        {"default_num_special_tokens", kByteBase},
    };
    ojson vocab = ojson::array();
    for (int b = 0; b < 256; ++b) vocab.push_back({{"rank", b}, {"token_bytes", b64_1(uint8_t(b))}});
    j["vocab"] = std::move(vocab);
    j["special_tokens"] = ojson::array({
        {{"rank", 0}, {"token_str", "<unk>"}, {"is_control", true}},
        {{"rank", 1}, {"token_str", "<s>"}, {"is_control", true}},
        {{"rank", 2}, {"token_str", "</s>"}, {"is_control", true}},
        {{"rank", 6}, {"token_str", "</think>"}, {"is_control", true}},
        {{"rank", kImgTokId}, {"token_str", "[IMG]"}, {"is_control", true}},
    });
    std::FILE* f = std::fopen(path.c_str(), "wb");
    assert(f != nullptr);
    const std::string d = j.dump();
    assert(std::fwrite(d.data(), 1, d.size(), f) == d.size());
    std::fclose(f);
    return path;
}

std::string b64_encode(const std::vector<uint8_t>& in) {
    static const char kTbl[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((in.size() + 2u) / 3u) * 4u);
    for (size_t i = 0; i < in.size(); i += 3u) {
        const uint32_t a = in[i];
        const uint32_t b = (i + 1u < in.size()) ? in[i + 1u] : 0u;
        const uint32_t c = (i + 2u < in.size()) ? in[i + 2u] : 0u;
        const uint32_t t = (a << 16) | (b << 8) | c;
        out.push_back(kTbl[(t >> 18) & 63u]);
        out.push_back(kTbl[(t >> 12) & 63u]);
        out.push_back((i + 1u < in.size()) ? kTbl[(t >> 6) & 63u] : '=');
        out.push_back((i + 2u < in.size()) ? kTbl[t & 63u] : '=');
    }
    return out;
}

std::vector<uint8_t> make_ppm_bytes(int w, int h, uint8_t seed) {
    const std::string hdr = "P6\n" + std::to_string(w) + " " + std::to_string(h) + "\n255\n";
    std::vector<uint8_t> buf(hdr.begin(), hdr.end());
    buf.resize(hdr.size() + size_t(w) * size_t(h) * 3u);
    for (size_t i = hdr.size(); i < buf.size(); ++i) buf[i] = uint8_t((i + seed) & 255u);
    return buf;
}

class MiniStreamParser final : public ChatStreamParser {
public:
    explicit MiniStreamParser(ChatStreamCallbacks cb) : cb_(std::move(cb)) {}
    void push(std::string_view chunk) override {
        if (alive_ && cb_.on_content) alive_ = cb_.on_content(std::string(chunk));
    }
    void finish() override {}
    bool alive() const noexcept override { return alive_; }
    bool calls_closed() const noexcept override { return false; }
    bool saw_tool_calls() const noexcept override { return false; }
private:
    ChatStreamCallbacks cb_;
    bool alive_ = true;
};

class MiniChatCodec final : public ChatCodec {
public:
    std::string format_chat(const ojson& messages, const ojson*, const ojson*, const Tokenizer&,
                            bool, int, const std::string&, const std::string&, bool) const override {
        std::string s;
        for (const auto& m : messages) {
            if (m.contains("content") && m["content"].is_string()) s += m["content"].get<std::string>();
        }
        return s;
    }
    FrontendVlEncodedChat format_chat_vl(const ojson& messages, const ojson*, const ojson*, const Tokenizer&,
                                         bool, int, const std::string&, const std::string&, bool) const override {
        FrontendVlEncodedChat out;
        std::string cur;
        for (const auto& m : messages) {
            if (!m.contains("content")) continue;
            if (m["content"].is_string()) {
                cur += m["content"].get<std::string>();
            } else if (m["content"].is_array()) {
                for (const auto& part : m["content"]) {
                    if (!part.is_object()) continue;
                    const std::string t = part.value("type", "");
                    if (t == "text") {
                        cur += part.value("text", "");
                    } else if (t == "image_url" && part.contains("image_url") && part["image_url"].is_object()) {
                        out.text_parts.push_back(std::move(cur));
                        cur.clear();
                        FrontendVlMediaItem mi;
                        mi.kind = FrontendVlMediaItem::Kind::Image;
                        mi.url = part["image_url"].value("url", "");
                        mi.max_n_token = part["image_url"].value("max_n_token", 1024);
                        out.media_items.push_back(std::move(mi));
                    }
                }
            }
        }
        out.text_parts.push_back(std::move(cur));
        return out;
    }
    bool messages_have_tool_history(const ojson&) const override { return false; }
    bool has_calls_close_marker(std::string_view) const override { return false; }
    int32_t image_token_id() const noexcept override { return kImgTokId; }
    std::string_view think_end_marker() const noexcept override { return "</think>"; }
    int32_t think_end_token_id() const noexcept override { return kThinkCloseId; }
    ParsedChatCompletion parse_completion(std::string_view text, bool, bool, uint64_t, size_t) const override {
        ParsedChatCompletion p;
        p.content = std::string(text);
        return p;
    }
    std::unique_ptr<ChatStreamParser> make_stream_parser(bool, bool, uint64_t, ChatStreamCallbacks cb,
                                                         size_t) const override {
        return std::make_unique<MiniStreamParser>(std::move(cb));
    }
};

// Configurable mock cluster backend tracking exact paged KV frames, slot states, VL spans, and StepFrames.
class VlMockClusterBackend final : public ModelBackend {
public:
    VlMockClusterBackend(int dp_groups, int slots_per_rank, int total_kv_frames, bool host_offload = false)
        : dp_groups_(dp_groups), slots_per_rank_(slots_per_rank), total_frames_(total_kv_frames),
          arena_(std::make_unique<StepFrameDataArena>()) {
        caps_.model_family = "mock-vl-cluster";
        caps_.architecture_tag = (dp_groups > 1) ? "Mock-DP2" : "Mock-TP1";
        caps_.world_size = dp_groups;
        caps_.tp_size = 1;
        caps_.dp_groups = dp_groups;
        caps_.ep_size = dp_groups;
        caps_.max_seq_len = 8192;
        caps_.max_slots_per_rank = slots_per_rank;
        caps_.vocab_size = kVocabSize;
        caps_.supports_paged_kv = true;
        caps_.supports_vision = true;

        ccaps_.kv_paged = true;
        ccaps_.host_kv_offload = host_offload;
        ccaps_.tp4_dense = false;
        ccaps_.is_dp2_tp4 = false;
        ccaps_.decode_linear_token_cap = 4096;
        ccaps_.verify_block_k = 1;

        for (size_t r = 0; r < kStepFrameMaxRanks; ++r) {
            for (size_t s = 0; s < kStepFrameMaxSlotsPerRank; ++s) {
                slot_pages_[r][s] = 0;
            }
        }
    }

    const ModelCapabilities& capabilities() const noexcept override { return caps_; }
    const char* comm_backend_name() const noexcept override { return "native"; }
    HbmBudgetSnapshot hbm_budget_snapshot() const override {
        std::lock_guard<std::mutex> lk(mu_);
        HbmBudgetSnapshot hb{};
        hb.kv_pages_total = uint64_t(total_frames_);
        hb.kv_pages_used = uint64_t(used_frames_rank0_locked());
        return hb;
    }
    void release_slot(int) override {}
    void shutdown() override {}
    DecodeStepResult decode_step(const DecodeStepRequest&) override { return {}; }
    bool supports_cluster_frames() const noexcept override { return true; }
    const ClusterCapabilities& cluster_capabilities() const noexcept override { return ccaps_; }
    StepFrameDataArena* cluster_data_arena() noexcept override { return arena_.get(); }

    ClusterTelemetrySnapshot cluster_telemetry() const override {
        std::lock_guard<std::mutex> lk(mu_);
        ClusterTelemetrySnapshot tm{};
        tm.kv_budget.paged_idx = true;
        tm.kv_budget.total_frames = total_frames_;
        const int u0 = used_frames_rank0_locked();
        tm.kv_budget.used_idx_frames = u0;
        tm.kv_budget.free_frames = std::max(0, total_frames_ - u0);
        tm.kv_budget.admission_free_pages = tm.kv_budget.free_frames;
        tm.per_rank_hbm.resize(size_t(dp_groups_));
        for (int r = 0; r < dp_groups_; ++r) {
            const int ur = used_frames_rank_locked(r);
            const int fr = std::max(0, total_frames_ - ur);
            tm.rank_admit_free[r] = fr;
            tm.per_rank_hbm[size_t(r)].valid = true;
            tm.per_rank_hbm[size_t(r)].kv_pool_total_frames = uint64_t(total_frames_);
            tm.per_rank_hbm[size_t(r)].kv_pool_used_frames = uint64_t(ur);
        }
        return tm;
    }

    void execute_cluster_frame(const StepFrameControl& ctrl, StepFrameResult* res) override {
        std::lock_guard<std::mutex> lk(mu_);
        if (res) res->reset();
        const auto kind = ctrl.hdr.kind;
        if (kind == StepFrameKind::KvReserve) {
            const int tr = ctrl.body.slot_op.target_rank;
            const int s = ctrl.body.slot_op.slot_a;
            const int req_pg = KvGeometry::pages_for_tokens(ctrl.body.slot_op.reserve_tokens);
            const int r0 = (tr < 0) ? 0 : tr;
            const int r1 = (tr < 0) ? dp_groups_ : (tr + 1);
            bool ok = true;
            if (fail_next_grow_kv_reserve && req_pg > slot_pages_[r0][s] && slot_pages_[r0][s] > 0) {
                fail_next_grow_kv_reserve = false;
                ok = false;
            } else {
                for (int r = r0; r < r1; ++r) {
                    const int delta = req_pg - slot_pages_[r][s];
                    if (used_frames_rank_locked(r) + delta > total_frames_) ok = false;
                }
            }
            if (ok) {
                for (int r = r0; r < r1; ++r) slot_pages_[r][s] = req_pg;
            }
            if (res) {
                for (int r = 0; r < dp_groups_; ++r) res->res_ok[r] = ok ? 1u : 0u;
            }
            return;
        }
        if (kind == StepFrameKind::SlotRelease) {
            ++slot_release_calls;
            const int tr = ctrl.body.slot_op.target_rank;
            const int s = ctrl.body.slot_op.slot_a;
            const int r0 = (tr < 0) ? 0 : tr;
            const int r1 = (tr < 0) ? dp_groups_ : (tr + 1);
            for (int r = r0; r < r1; ++r) {
                if (s >= 0 && size_t(s) < kStepFrameMaxSlotsPerRank) slot_pages_[r][s] = 0;
            }
            return;
        }
        if (kind == StepFrameKind::MoveSlot) {
            const int tr = ctrl.body.slot_op.target_rank;
            const int sa = ctrl.body.slot_op.slot_a;
            const int sb = ctrl.body.slot_op.slot_b;
            const int r0 = (tr < 0) ? 0 : tr;
            const int r1 = (tr < 0) ? dp_groups_ : (tr + 1);
            for (int r = r0; r < r1; ++r) {
                if (sa >= 0 && size_t(sa) < kStepFrameMaxSlotsPerRank && sb >= 0 && size_t(sb) < kStepFrameMaxSlotsPerRank) {
                    std::swap(slot_pages_[r][sa], slot_pages_[r][sb]);
                    if (ctrl.body.slot_op.release_a) slot_pages_[r][sa] = 0;
                }
            }
            return;
        }
        if (kind == StepFrameKind::SlotPrepare) {
            if (ctrl.body.pf_slice.reset_slot != 0) {
                ++slot_prepare_reset_calls;
                frame_events.push_back("SlotPrepareReset");
            }
            return;
        }
        if (kind == StepFrameKind::PrefixEvict) {
            ++prefix_evict_calls;
            frame_events.push_back("PrefixEvict");
            return;
        }
        if (kind == StepFrameKind::PrefixLoad) {
            ++prefix_load_calls;
            if (res) {
                const uint8_t ok = fail_prefix_load ? 0u : 1u;
                res->pfx_load_ok = ok;
                for (int r = 0; r < dp_groups_; ++r) res->pfx_load_rank_ok[r] = ok;
            }
            return;
        }
        if (kind == StepFrameKind::PrefixSave) {
            ++prefix_save_calls;
            return;
        }
        if (kind == StepFrameKind::PrefillDpWave) {
            ++dp_wave_calls;
            if (res) {
                for (int r = 0; r < dp_groups_; ++r) {
                    const int s = ctrl.body.pf_dp.slot[r];
                    if (s >= 0 && size_t(s) < kStepFrameMaxSlotsPerRank) {
                        dp_wave_vl_cnts.push_back(ctrl.body.pf_dp.vl_cnt[r]);
                        res->out_tokens[r][s] = emit_tok_first;
                        res->out_rmin[r][s] = 0;
                    }
                }
            }
            return;
        }
        if (kind == StepFrameKind::PrefillSingle || kind == StepFrameKind::PrefillSlice) {
            if (kind == StepFrameKind::PrefillSingle) ++pf_single_calls;
            else {
                ++pf_slice_calls;
                recorded_pf_slice_ntok.push_back(ctrl.body.pf_slice.n_tokens);
            }
            const int r = ctrl.body.pf_slice.target_rank;
            const int s = ctrl.body.pf_slice.target_slot;
            const int vc = ctrl.body.pf_slice.vl_span_cnt;
            recorded_pf_vl_cnts.push_back(vc);
            std::vector<int32_t> starts;
            starts.reserve(size_t(std::max(0, vc)));
            for (int vi = 0; vi < vc; ++vi) starts.push_back(arena_->pf_vl_spans[vi].start_pos);
            recorded_pf_vl_starts.push_back(std::move(starts));
            if (vc > 0) {
                const std::string p = arena_->pf_vl_spans[0].shm_path;
                recorded_pf_vl_shm_paths.push_back(p);
                recorded_pf_vl_shm_exists.push_back(!p.empty() && (::access(p.c_str(), F_OK) == 0));
            }
            if (res && r >= 0 && size_t(r) < kStepFrameMaxRanks && s >= 0 && size_t(s) < kStepFrameMaxSlotsPerRank) {
                res->out_tokens[r][s] = emit_tok_first;
                res->out_rmin[r][s] = 0;
                res->pf_stage_used = 0;
            }
            return;
        }
        if (kind == StepFrameKind::DecodeC1 || kind == StepFrameKind::DecodeDp ||
            kind == StepFrameKind::SpecDecodeC1 || kind == StepFrameKind::SpecDecodeDp) {
            ++decode_calls;
            const bool is_spec = (kind == StepFrameKind::SpecDecodeC1 || kind == StepFrameKind::SpecDecodeDp);
            const int n_tok = (is_spec && decode_calls <= decode_non_eos_steps) ? spec_burst_len : 1;
            const int32_t t = (decode_calls <= decode_non_eos_steps) ? (kByteBase + 'A') : kEosId;
            if (res) {
                for (int r = 0; r < dp_groups_; ++r) {
                    for (int s = 0; s < slots_per_rank_; ++s) {
                        res->out_tokens[r][s] = t;
                        res->out_count[r][s] = n_tok;
                        for (int k = 0; k < n_tok; ++k) res->out_multi[r][s][k] = t;
                    }
                }
            }
            return;
        }
    }

    int used_frames_rank0() const {
        std::lock_guard<std::mutex> lk(mu_);
        return used_frames_rank0_locked();
    }

    mutable std::mutex mu_;
    int dp_groups_ = 1;
    int slots_per_rank_ = 4;
    int total_frames_ = 64;
    int slot_pages_[kStepFrameMaxRanks][kStepFrameMaxSlotsPerRank]{};
    bool fail_prefix_load = false;
    bool fail_next_grow_kv_reserve = false;
    int32_t emit_tok_first = kByteBase + 'O';
    int decode_non_eos_steps = 0;
    int spec_burst_len = 1;

    int slot_release_calls = 0;
    int slot_prepare_reset_calls = 0;
    int prefix_evict_calls = 0;
    int prefix_load_calls = 0;
    int prefix_save_calls = 0;
    int dp_wave_calls = 0;
    int pf_single_calls = 0;
    int pf_slice_calls = 0;
    int decode_calls = 0;
    std::vector<std::string> frame_events;
    std::vector<int> dp_wave_vl_cnts;
    std::vector<int> recorded_pf_slice_ntok;
    std::vector<int> recorded_pf_vl_cnts;
    std::vector<std::vector<int32_t>> recorded_pf_vl_starts;
    std::vector<std::string> recorded_pf_vl_shm_paths;
    std::vector<bool> recorded_pf_vl_shm_exists;

private:
    int used_frames_rank_locked(int r) const {
        int sum = 0;
        for (int s = 0; s < slots_per_rank_; ++s) sum += slot_pages_[r][s];
        return sum;
    }
    int used_frames_rank0_locked() const { return used_frames_rank_locked(0); }

    ModelCapabilities caps_{};
    ClusterCapabilities ccaps_{};
    std::unique_ptr<StepFrameDataArena> arena_;
};

bool wait_req_done(const std::shared_ptr<FrontendRequest>& req, int timeout_ms = 5000) {
    std::unique_lock<std::mutex> lk(req->mu);
    return req->cv.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&]() { return req->finished; });
}

void wait_engine_idle(ServingEngine& eng, int timeout_ms = 5000) {
    const auto dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (std::chrono::steady_clock::now() < dl) {
        ojson hj;
        eng.populate_health(hj);
        const int act = hj.value("active_requests", -99);
        const int pend = hj.value("pending_requests", -99);
        const int pf = hj.value("prefilling_requests", -99);
        if (act == 0 && pend == 0 && pf == 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
            return;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
}

std::vector<int32_t> make_tokens(int n, int32_t seed) {
    std::vector<int32_t> v(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) v[size_t(i)] = kByteBase + int32_t((i * 17 + seed * 31) % 200);
    return v;
}

// ---------------------------------------------------------------------------
// Test P0-1A: Concurrent 2 requests in same tick (Req 1 chunked + failing deferred VL, Req 2 normal text).
// On unfixed 25c5a38: 100% deterministic SIGSEGV null-deref in serving_cluster_pf_wave.cpp:371!
// ---------------------------------------------------------------------------
void test_p0_1_concurrent_vl_fail() {
    const std::string tok_path = write_mock_tekken("p01a");
    Tokenizer tok(tok_path);
    MiniChatCodec codec;

    PrefixRadixDir rdir;
    PrefixKvLayout rlay = PrefixKvLayout::make(true, true, false, true, false);
    rdir.init(rlay, 64ull << 20, 128, 32, nullptr, nullptr);

    auto vcli = std::make_shared<VisionSidecarClient>("", "", 5000, 64);
    vcli->set_local_image_encoder(
        [](const std::vector<VisionImageReqSpec>&, std::vector<VisionEncodedSpan>&,
           std::string& err, int& st, std::string&, bool&) {
            err = "injected encode failure";
            st = 500;
            return false;
        },
        "mock-hpu");
    vcli->set_local_raw_image_encoder_inline(
        [](const uint8_t*, size_t, int, VisionEncodedSpan&, std::string& err,
           int& st, std::string&, bool&) {
            err = "injected deferred inline encode failure";
            st = 500;
            return false;
        });

    VlMockClusterBackend mb(/*dp_groups=*/1, /*slots_per_rank=*/4, /*total_kv_frames=*/128);
    ServingEngineConfig cfg;
    cfg.arch_name = "mock-vl";
    cfg.topology_label = "TP1";
    cfg.profile_name = "interactive";
    cfg.roce_sysfs_dir = "off";
    cfg.max_slots = 4;
    cfg.kv_cap = 8192;
    cfg.frontend.max_conc = 4;
    cfg.frontend.max_queue = 16;
    cfg.frontend.log_requests = false;
    cfg.cluster.enable_cluster_scheduler = true;
    cfg.cluster.world_size = 1;
    cfg.cluster.slots_per_rank = 4;
    cfg.cluster.dummy_slot = 4;
    cfg.cluster.gen_seq_cap = 8192;
    cfg.cluster.eos_id = kEosId;
    cfg.cluster.eot_id = kEosId;
    cfg.cluster.bos_id = 1;
    cfg.cluster.use_spec_drafter = false;
    cfg.cluster.http_batch_prefill = false;  // force both into launch_single_placed loop
    cfg.cluster.eff_coalesce_ms = 60;        // guarantee both requests enter same `placed` tick!
    cfg.cluster.radix_dir = &rdir;
    cfg.cluster.vision_client = vcli;

    ServingEngine eng(mb, tok, codec, nullptr, nullptr, cfg);

    // Req 1: >= 1024 tokens so use_chunked == true (takes chunked branch -> push_back_trailing!)
    auto r1 = eng.create_request();
    r1->prompt_ids = make_tokens(1200, 1);
    r1->max_tokens = 4;
    r1->t_enqueued = std::chrono::steady_clock::now();
    r1->vl_client = vcli;
    FrontendRequest::DeferredVlItem di;
    di.start_pos = 16;
    di.n_tokens = 64;
    di.max_n_token = 1024;
    di.raw_bytes = {1, 2, 3, 4};
    di.materialized = false;
    assert(vcli->deferred_raw_budget().try_acquire(di.raw_bytes.size()));
    r1->vl_deferred_raw_bytes = di.raw_bytes.size();
    r1->vl_deferred_items.push_back(std::move(di));
    r1->vl_prefix_spans.push_back({16, 64, {}});

    // Req 2: normal text request longer than Req 1 so SRPT places Req 1 at placed[0]
    // and Req 2 at placed[1] -> push_back_trailing() moves placed[1].req to nullptr!
    auto r2 = eng.create_request();
    r2->prompt_ids = make_tokens(1500, 2);
    r2->max_tokens = 4;
    r2->t_enqueued = std::chrono::steady_clock::now();

    std::string err;
    int st = 0;
    assert(eng.submit_request(r1, err, st) && st == 200);
    assert(eng.submit_request(r2, err, st) && st == 200);

    assert(wait_req_done(r1, 5000));
    assert(wait_req_done(r2, 5000));
    assert(r1->error_http_status.load() >= 400);
    assert(r2->error_http_status.load() == 0);

    wait_engine_idle(eng, 5000);
    ojson hj;
    eng.populate_health(hj);
    const int act = hj.value("active_requests", -99);
    const int pf = hj.value("prefilling_requests", -99);
    const int viol = hj.value("idle_audit_violations", -99);
    int r1_zombie_slices = 0;
    {
        std::lock_guard<std::mutex> lk(mb.mu_);
        for (int nt : mb.recorded_pf_slice_ntok) {
            if (nt == 1200) ++r1_zombie_slices;
        }
    }

    eng.begin_drain();
    eng.shutdown();
    const int kv_used_post_shutdown = mb.used_frames_rank0();
    ::unlink(tok_path.c_str());

    if (act != 0 || pf != 0 || viol != 0 || kv_used_post_shutdown != 0 || r1_zombie_slices != 0 ||
        vcli->deferred_raw_budget().used_bytes() != 0u) {
        std::fprintf(stderr,
                     "[FAIL][P0-1A] act=%d pf=%d viol=%d kv_used_post_shutdown=%d r1_zombie_slices=%d raw_budget=%zu\n",
                     act, pf, viol, kv_used_post_shutdown, r1_zombie_slices, vcli->deferred_raw_budget().used_bytes());
        std::exit(1);
    }
    std::printf("[PASS] P0-1A: concurrent 2-req VL failure 0 crash, req2 succeeded, act=0 viol=0 kv_post=0 r1_zombie=0\n");
}

// ---------------------------------------------------------------------------
// Test P0-1B: Repeated single VL failures (> max_conc times) verify 0 slot leak & 0 active_count underflow.
// ---------------------------------------------------------------------------
void test_p0_1_repeated_single_vl_fail() {
    const std::string tok_path = write_mock_tekken("p01b");
    Tokenizer tok(tok_path);
    MiniChatCodec codec;

    auto vcli = std::make_shared<VisionSidecarClient>("", "", 5000, 64);
    vcli->set_local_raw_image_encoder_inline(
        [](const uint8_t*, size_t, int, VisionEncodedSpan&, std::string& err,
           int& st, std::string&, bool&) {
            err = "injected failure";
            st = 500;
            return false;
        });

    VlMockClusterBackend mb(1, /*slots_per_rank=*/2, /*total_kv_frames=*/64);
    ServingEngineConfig cfg;
    cfg.arch_name = "mock-vl";
    cfg.topology_label = "TP1";
    cfg.profile_name = "interactive";
    cfg.roce_sysfs_dir = "off";
    cfg.max_slots = 2;
    cfg.kv_cap = 4096;
    cfg.frontend.max_conc = 2;
    cfg.frontend.max_queue = 8;
    cfg.frontend.log_requests = false;
    cfg.cluster.enable_cluster_scheduler = true;
    cfg.cluster.world_size = 1;
    cfg.cluster.slots_per_rank = 2;
    cfg.cluster.dummy_slot = 2;
    cfg.cluster.gen_seq_cap = 4096;
    cfg.cluster.eos_id = kEosId;
    cfg.cluster.eot_id = kEosId;
    cfg.cluster.bos_id = 1;
    cfg.cluster.use_spec_drafter = false;
    cfg.cluster.eff_coalesce_ms = 0;
    cfg.cluster.vision_client = vcli;

    ServingEngine eng(mb, tok, codec, nullptr, nullptr, cfg);

    // 5 consecutive VL failures (> slots_per_rank=2): unfixed code leaks every slot & underflows active_count to -5!
    for (int k = 0; k < 5; ++k) {
        auto r = eng.create_request();
        r->prompt_ids = make_tokens(64, k + 10);
        r->max_tokens = 4;
        r->t_enqueued = std::chrono::steady_clock::now();
        r->vl_client = vcli;
        FrontendRequest::DeferredVlItem di;
        di.start_pos = 4;
        di.n_tokens = 16;
        di.raw_bytes = {9, 8, 7};
        di.materialized = false;
        assert(vcli->deferred_raw_budget().try_acquire(di.raw_bytes.size()));
        r->vl_deferred_raw_bytes = di.raw_bytes.size();
        r->vl_deferred_items.push_back(std::move(di));
        std::string err;
        int st = 0;
        assert(eng.submit_request(r, err, st) && st == 200);
        assert(wait_req_done(r, 3000));
        assert(r->error_http_status.load() >= 400);
    }
    wait_engine_idle(eng, 3000);
    const int kv_used_after_5_fails = mb.used_frames_rank0();

    // Now submit a normal text request — if slots leaked, this would hang forever!
    auto ok_req = eng.create_request();
    ok_req->prompt_ids = make_tokens(32, 99);
    ok_req->max_tokens = 4;
    ok_req->t_enqueued = std::chrono::steady_clock::now();
    std::string err;
    int st = 0;
    assert(eng.submit_request(ok_req, err, st) && st == 200);
    assert(wait_req_done(ok_req, 3000));
    assert(ok_req->error_http_status.load() == 0);

    wait_engine_idle(eng, 3000);
    ojson hj;
    eng.populate_health(hj);
    const int act = hj.value("active_requests", -99);
    const int viol = hj.value("idle_audit_violations", -99);
    eng.begin_drain();
    eng.shutdown();
    const int kv_used_post_shutdown = mb.used_frames_rank0();
    ::unlink(tok_path.c_str());

    if (act != 0 || viol != 0 || kv_used_after_5_fails != 0 || kv_used_post_shutdown != 0) {
        std::fprintf(stderr, "[FAIL][P0-1B] act=%d viol=%d kv_after_5_fails=%d kv_post_shutdown=%d\n",
                     act, viol, kv_used_after_5_fails, kv_used_post_shutdown);
        std::exit(1);
    }
    std::printf("[PASS] P0-1B: 5x VL failures (> max_conc=2) leaked 0 slots/KV, active_count=0, viol=0\n");
}

// ---------------------------------------------------------------------------
// Test P0-1C: PrefixLoad fails after push_back_trailing() + re-materialize at pos=0 fails.
// Exercises PlacedSlotGuard tearing down an already-created active_prefills[pl.r] + dummy_slot
// while trailing req2 (pushed back with done_pf[1]=1) still completes cleanly with 0 leaks.
// ---------------------------------------------------------------------------
void test_p0_1_prefix_load_fallback_vl_fail() {
    const std::string tok_path = write_mock_tekken("p01c");
    Tokenizer tok(tok_path);
    MiniChatCodec codec;

    PrefixRadixDir rdir;
    PrefixKvLayout rlay = PrefixKvLayout::make(true, true, false, true, false);
    rdir.init(rlay, 64ull << 20, 128, 32, nullptr, nullptr);

    auto prompt1 = make_tokens(1024, 21);
    std::array<uint8_t, 32> sha0{};
    sha0.fill(0x55u);
    std::vector<VlPrefixSpan> seed_vl = {{16, 32, sha0}};
    auto sp_plan = rdir.prepare_save(prompt1.data(), 512, 0, /*full_40l=*/true, &seed_vl);
    assert(sp_plan.should_save);
    rdir.commit_save(sp_plan, prompt1.data());

    auto vcli = std::make_shared<VisionSidecarClient>("", "", 5000, 64);
    // Inline encode fails when PrefixLoad fails and scheduler tries to re-materialize span 0 at pos=0!
    vcli->set_local_raw_image_encoder_inline(
        [](const uint8_t*, size_t, int, VisionEncodedSpan&, std::string& err,
           int& st, std::string&, bool&) {
            err = "injected post-PrefixLoad fallback encode failure";
            st = 500;
            return false;
        });

    VlMockClusterBackend mb(1, 4, 128);
    mb.fail_prefix_load = true;  // forces PrefixLoad to fail after push_back_trailing()!

    ServingEngineConfig cfg;
    cfg.arch_name = "mock-p01c";
    cfg.topology_label = "TP1";
    cfg.profile_name = "interactive";
    cfg.roce_sysfs_dir = "off";
    cfg.max_slots = 4;
    cfg.kv_cap = 8192;
    cfg.frontend.max_conc = 4;
    cfg.frontend.max_queue = 8;
    cfg.frontend.log_requests = false;
    cfg.cluster.enable_cluster_scheduler = true;
    cfg.cluster.world_size = 1;
    cfg.cluster.slots_per_rank = 4;
    cfg.cluster.dummy_slot = 4;
    cfg.cluster.gen_seq_cap = 8192;
    cfg.cluster.eos_id = kEosId;
    cfg.cluster.eot_id = kEosId;
    cfg.cluster.bos_id = 1;
    cfg.cluster.use_spec_drafter = false;
    cfg.cluster.http_batch_prefill = false;
    cfg.cluster.eff_coalesce_ms = 50;
    cfg.cluster.radix_dir = &rdir;
    cfg.cluster.vision_client = vcli;

    ServingEngine eng(mb, tok, codec, nullptr, nullptr, cfg);

    // Req 1: hits Radix [0..512), so initial prepare_req_vl_for_launch(512) skips span 0 (pos 16..48)
    // with defer_release_raw=true. Then push_back_trailing() moves Req 2, PrefixLoad fails,
    // and fallback prepare_req_vl_for_launch(0) fails!
    auto r1 = eng.create_request();
    r1->prompt_ids = prompt1;
    r1->max_tokens = 4;
    r1->t_enqueued = std::chrono::steady_clock::now();
    r1->vl_client = vcli;
    FrontendRequest::DeferredVlItem d0;
    d0.start_pos = 16; d0.n_tokens = 32; d0.max_n_token = 1024;
    d0.span_sha256 = sha0; d0.raw_bytes = {1, 2, 3, 4}; d0.materialized = false;
    assert(vcli->deferred_raw_budget().try_acquire(d0.raw_bytes.size()));
    r1->vl_deferred_raw_bytes = d0.raw_bytes.size();
    r1->vl_deferred_items.push_back(std::move(d0));
    r1->vl_prefix_spans = {{16, 32, sha0}};

    // Req 2: longer text request placed AFTER Req 1 -> pushed back by push_back_trailing()!
    auto r2 = eng.create_request();
    r2->prompt_ids = make_tokens(1400, 22);
    r2->max_tokens = 4;
    r2->t_enqueued = std::chrono::steady_clock::now();

    std::string err;
    int st = 0;
    assert(eng.submit_request(r1, err, st) && st == 200);
    assert(eng.submit_request(r2, err, st) && st == 200);
    assert(wait_req_done(r1, 5000));
    assert(wait_req_done(r2, 5000));
    assert(r1->error_http_status.load() >= 400);
    assert(r2->error_http_status.load() == 0);

    wait_engine_idle(eng, 5000);
    ojson hj;
    eng.populate_health(hj);
    const int act = hj.value("active_requests", -99);
    const int pf = hj.value("prefilling_requests", -99);
    const int viol = hj.value("idle_audit_violations", -99);
    int r1_zombie_slices = 0;
    {
        std::lock_guard<std::mutex> lk(mb.mu_);
        for (int nt : mb.recorded_pf_slice_ntok) {
            if (nt == 1024) ++r1_zombie_slices;
        }
    }
    const int pfx_loads = mb.prefix_load_calls;
    const size_t raw_left = vcli->deferred_raw_budget().used_bytes();

    eng.begin_drain();
    eng.shutdown();
    const int kv_used_post = mb.used_frames_rank0();
    ::unlink(tok_path.c_str());

    if (pfx_loads < 1 || act != 0 || pf != 0 || viol != 0 || kv_used_post != 0 ||
        r1_zombie_slices != 0 || raw_left != 0u) {
        std::fprintf(stderr,
                     "[FAIL][P0-1C] pfx_loads=%d act=%d pf=%d viol=%d kv_used_post=%d r1_zombie=%d raw_left=%zu\n",
                     pfx_loads, act, pf, viol, kv_used_post, r1_zombie_slices, raw_left);
        std::exit(1);
    }
    std::printf("[PASS] P0-1C: PrefixLoad-fail + fallback VL-fail rolled back active_prefills & dummy_slot cleanly\n");
}

// ---------------------------------------------------------------------------
// Test P0-2: 2702x644 banner + 84000x14 ultra-wide with "max_n_token": 2048.
// On unfixed 25c5a38: codec outputs max_n_token=2048 -> n_llm_pad=1280 > 1024 (RED!).
// ---------------------------------------------------------------------------
void test_p0_2_vision_max_n_token_clamp() {
    const auto spec32 = VisionTowerSpec::make_vit_32l_3x3_exact();
    assert(spec32.max_llm_tokens == 1024u);
    assert(spec32.max_vit_tokens == 8960u);

    // Build real OpenAI chat JSON payload with "max_n_token": 2048
    ojson msgs = ojson::array({{
        {"role", "user"},
        {"content", ojson::array({
            {{"type", "text"}, {"text", "describe"}},
            {{"type", "image_url"}, {"image_url", {{"url", "data:image/png;base64,AAAA"}, {"max_n_token", 2048}}}},
            {{"type", "image"}, {"url", "data:image/png;base64,BBBB"}, {"max_n_token", 2048}},
        })},
    }});
    dsv41_codec::ChatEncodeOptions dopt;
    auto dsv_vl = dsv41_codec::encode_dsv41_chat_vl(msgs, nullptr, nullptr, dopt);
    assert(dsv_vl.media_items.size() == 2u);

    mistral_codec::ChatEncodeOptions mopt;
    auto m5_vl = mistral_codec::encode_mistral_chat_vl(msgs, nullptr, nullptr, mopt);
    assert(m5_vl.media_items.size() == 2u);

    // Check 2702x644 banner with codec's parsed max_n_token
    const int dsv_mt0 = dsv_vl.media_items[0].max_n_token;
    const int dsv_mt1 = dsv_vl.media_items[1].max_n_token;
    const int m5_mt0 = m5_vl.media_items[0].max_n_token;
    const int m5_mt1 = m5_vl.media_items[1].max_n_token;

    const auto gp = plan_grid_3x3_delim(2702, 644, dsv_mt0, int(spec32.min_pixels));
    const uint32_t n_llm = uint32_t(gp.n_llm_h * gp.n_llm_w);
    const uint32_t m_llm = (n_llm <= 64u) ? 64u : 256u;
    const uint32_t n_llm_pad = ((n_llm + m_llm - 1u) / m_llm) * m_llm;

    if (dsv_mt0 > int(spec32.max_llm_tokens) || dsv_mt1 > int(spec32.max_llm_tokens) ||
        m5_mt0 > int(spec32.max_llm_tokens) || m5_mt1 > int(spec32.max_llm_tokens) ||
        n_llm_pad > spec32.max_llm_tokens) {
        std::fprintf(stderr,
                     "[FAIL][P0-2] max_n_token bypass! dsv=(%d,%d) m5=(%d,%d) 2702x644->n_llm=%u n_llm_pad=%u > %u\n",
                     dsv_mt0, dsv_mt1, m5_mt0, m5_mt1, n_llm, n_llm_pad, spec32.max_llm_tokens);
        std::exit(1);
    }

    // Also verify 84000x14 ultra-wide clamped to 1024 never produces n_llm_pad > 1024
    const auto gp_wide = plan_grid_3x3_delim(84000, 14, dsv_mt0, int(spec32.min_pixels));
    const uint32_t wn_llm = uint32_t(gp_wide.n_llm_h * gp_wide.n_llm_w);
    const uint32_t wn_llm_pad = compute_vision_llm_pad(wn_llm);
    assert(wn_llm_pad <= spec32.max_llm_tokens);

    // SSOT clamp_vision_max_tokens truth table
    assert(clamp_vision_max_tokens(0, 1024u) == 1024);
    assert(clamp_vision_max_tokens(-10, 1024u) == 1024);
    assert(clamp_vision_max_tokens(1, 1024u) == 64);
    assert(clamp_vision_max_tokens(64, 1024u) == 64);
    assert(clamp_vision_max_tokens(512, 1024u) == 512);
    assert(clamp_vision_max_tokens(1024, 1024u) == 1024);
    assert(clamp_vision_max_tokens(2048, 1024u) == 1024);
    assert(clamp_vision_max_tokens(999999, 1024u) == 1024);
    assert(clamp_vision_max_tokens(2048, 512u) == 512);
    assert(clamp_vision_max_tokens(0, 512u) == 512);

    // Fail-closed encode_chunk_hpu bounds guard: MUST reject raw unclamped 2702x644 @ 2048 (n_llm_pad=1280)
    // and 84000x14 @ 2048 (n_llm_pad=2048), and MUST accept clamped 2702x644 @ 1024!
    std::string berr;
    const auto gp_bad_banner = plan_grid_3x3_delim(2702, 644, 2048, int(spec32.min_pixels));
    const uint32_t bad_vit = uint32_t(gp_bad_banner.n_vit_h * gp_bad_banner.n_vit_w);
    const uint32_t bad_pad = (bad_vit <= 128u) ? 128u : (((bad_vit + 255u) / 256u) * 256u);
    assert(compute_vision_llm_pad(uint32_t(gp_bad_banner.n_llm_h * gp_bad_banner.n_llm_w)) == 1280u);
    assert(!validate_vision_tower_frame_bounds(bad_vit, bad_pad,
                                               uint32_t(gp_bad_banner.n_llm_h),
                                               uint32_t(gp_bad_banner.n_llm_w),
                                               spec32.max_vit_tokens, spec32.max_llm_tokens, berr));
    const auto gp_bad_wide = plan_grid_3x3_delim(84000, 14, 2048, int(spec32.min_pixels));
    const uint32_t bw_vit = uint32_t(gp_bad_wide.n_vit_h * gp_bad_wide.n_vit_w);
    const uint32_t bw_pad = (bw_vit <= 128u) ? 128u : (((bw_vit + 255u) / 256u) * 256u);
    assert(compute_vision_llm_pad(uint32_t(gp_bad_wide.n_llm_h * gp_bad_wide.n_llm_w)) == 2048u);
    assert(!validate_vision_tower_frame_bounds(bw_vit, bw_pad,
                                               uint32_t(gp_bad_wide.n_llm_h),
                                               uint32_t(gp_bad_wide.n_llm_w),
                                               spec32.max_vit_tokens, spec32.max_llm_tokens, berr));
    // Reject n_vit > max_vit_tokens (8960)
    assert(!validate_vision_tower_frame_bounds(8961u, 9216u, 10u, 10u,
                                               spec32.max_vit_tokens, spec32.max_llm_tokens, berr));
    // Accept clamped 2702x644 @ 1024
    const uint32_t ok_vit = uint32_t(gp.n_vit_h * gp.n_vit_w);
    const uint32_t ok_pad = (ok_vit <= 128u) ? 128u : (((ok_vit + 255u) / 256u) * 256u);
    assert(validate_vision_tower_frame_bounds(ok_vit, ok_pad,
                                              uint32_t(gp.n_llm_h), uint32_t(gp.n_llm_w),
                                              spec32.max_vit_tokens, spec32.max_llm_tokens, berr));

    std::printf("[PASS] P0-2: codecs clamp max_n_token=2048->%d, 2702x644 n_llm_pad=%u<=1024, 84000x14 n_llm_pad=%u<=1024, arena guard RED/GREEN OK\n",
                dsv_mt0, n_llm_pad, wn_llm_pad);
}

// ---------------------------------------------------------------------------
// Test P1-5: 2-DP equal-length requests with vl_deferred_items MUST NOT enter PrefillDpWave unmaterialized.
// ---------------------------------------------------------------------------
void test_p1_5_dp_wave_deferred_vl_gate() {
    const std::string tok_path = write_mock_tekken("p15");
    Tokenizer tok(tok_path);
    MiniChatCodec codec;

    auto vcli = std::make_shared<VisionSidecarClient>("", "", 5000, 64);
    vcli->set_local_raw_image_encoder_inline(
        [&](const uint8_t*, size_t, int, VisionEncodedSpan& out, std::string& err,
            int&, std::string& ep, bool&) {
            std::vector<uint16_t> dummy(16u * 64u, 0x3C00u);
            assert(vcli->materialize_raw_span(dummy.data(), dummy.size() * 2u, out.shm_path, err));
            out.n_tokens = 16;
            out.n_bytes = dummy.size() * 2u;
            std::memset(out.sha256, 0x5A, 32u);
            ep = "mock-hpu";
            return true;
        });

    VlMockClusterBackend mb(/*dp_groups=*/2, /*slots_per_rank=*/4, /*total_kv_frames=*/128);
    ServingEngineConfig cfg;
    cfg.arch_name = "mock-dp2-vl";
    cfg.topology_label = "DP2";
    cfg.profile_name = "interactive";
    cfg.roce_sysfs_dir = "off";
    cfg.dp_size = 2;
    cfg.tp_size = 1;
    cfg.max_slots = 8;
    cfg.kv_cap = 4096;
    cfg.frontend.max_conc = 8;
    cfg.frontend.max_queue = 16;
    cfg.frontend.log_requests = false;
    cfg.cluster.enable_cluster_scheduler = true;
    cfg.cluster.world_size = 2;
    cfg.cluster.slots_per_rank = 4;
    cfg.cluster.dummy_slot = 4;
    cfg.cluster.gen_seq_cap = 4096;
    cfg.cluster.eos_id = kEosId;
    cfg.cluster.eot_id = kEosId;
    cfg.cluster.bos_id = 1;
    cfg.cluster.use_spec_drafter = false;
    cfg.cluster.allow_dp_prefill = true;
    cfg.cluster.http_batch_prefill = false;
    cfg.cluster.eff_coalesce_ms = 50;
    cfg.cluster.vision_client = vcli;

    ServingEngine eng(mb, tok, codec, nullptr, nullptr, cfg);

    auto make_def_req = [&](int seed) {
        auto r = eng.create_request();
        r->prompt_ids = make_tokens(128, seed);
        r->max_tokens = 4;
        r->t_enqueued = std::chrono::steady_clock::now();
        r->vl_client = vcli;
        FrontendRequest::DeferredVlItem di;
        di.start_pos = 8;
        di.n_tokens = 16;
        di.raw_bytes = {uint8_t(seed), 2, 3, 4};
        di.materialized = false;
        assert(vcli->deferred_raw_budget().try_acquire(di.raw_bytes.size()));
        r->vl_deferred_raw_bytes = di.raw_bytes.size();
        r->vl_deferred_items.push_back(std::move(di));
        r->vl_prefix_spans.push_back({8, 16, {}});
        return r;
    };
    auto r1 = make_def_req(1);
    auto r2 = make_def_req(2);
    std::string err;
    int st = 0;
    assert(eng.submit_request(r1, err, st) && st == 200);
    assert(eng.submit_request(r2, err, st) && st == 200);
    assert(wait_req_done(r1, 5000));
    assert(wait_req_done(r2, 5000));
    wait_engine_idle(eng, 3000);

    const int dp_waves = mb.dp_wave_calls;
    const size_t pf_cnt = mb.recorded_pf_vl_cnts.size();
    bool all_have_vl = (pf_cnt >= 2u);
    for (int vc : mb.recorded_pf_vl_cnts) {
        if (vc != 1) all_have_vl = false;
    }

    eng.begin_drain();
    eng.shutdown();
    ::unlink(tok_path.c_str());

    if (dp_waves != 0 || !all_have_vl) {
        std::fprintf(stderr, "[FAIL][P1-5] unmaterialized deferred VL slipped into PrefillDpWave! dp_waves=%d pf_cnt=%zu all_have_vl=%d\n",
                     dp_waves, pf_cnt, int(all_have_vl));
        std::exit(1);
    }
    std::printf("[PASS] P1-5: 2-DP deferred VL gated out of PrefillDpWave (dp_waves=0, materialized vl_span_cnt=1)\n");
}

// ---------------------------------------------------------------------------
// Test P1-6A: HTTP 64-span unified cap when any_deferred == true (1 cached + 64 uncached = 65 -> 400).
// ---------------------------------------------------------------------------
void test_p1_6_http_64_span_cap() {
    const std::string tok_path = write_mock_tekken("p16a");
    Tokenizer tok(tok_path);
    MiniChatCodec codec;

    auto mc = std::make_shared<VisionMetaCache>(4ull << 20);
    std::array<uint8_t, 16> pfx{};
    pfx[0] = 7;
    mc->set_epoch("mock-hpu", pfx, "bf16");

    const auto img0_raw = make_ppm_bytes(8, 8, 1);
    uint8_t img0_sha[32]{};
    vision_sha256(img0_raw.data(), img0_raw.size(), img0_sha);
    auto k0 = mc->make_key(img0_sha, 1024, 0u);
    VisionMetaEntry ent0{};
    ent0.n_tokens = 16;
    ent0.span_sha256.fill(0x11u);
    mc->insert(k0, ent0);

    auto vcli = std::make_shared<VisionSidecarClient>("", "", 5000, 64);
    vcli->set_meta_cache(mc);
    int encode_images_calls = 0;
    vcli->set_local_image_encoder(
        [&](const std::vector<VisionImageReqSpec>& specs, std::vector<VisionEncodedSpan>& out,
            std::string& err, int&, std::string& ep, bool&) {
            ++encode_images_calls;
            out.clear();
            ep = "mock-hpu";
            std::vector<uint16_t> dummy(16u * 64u, 0x3C00u);
            for (size_t i = 0; i < specs.size(); ++i) {
                VisionEncodedSpan sp{};
                assert(vcli->materialize_raw_span(dummy.data(), dummy.size() * 2u, sp.shm_path, err));
                sp.n_tokens = 16;
                sp.n_bytes = dummy.size() * 2u;
                std::memset(sp.sha256, int(0x20 + (i & 0x7f)), 32u);
                out.push_back(std::move(sp));
            }
            return true;
        },
        "mock-hpu");

    VlMockClusterBackend mb(1, 4, 128);
    ServingEngineConfig cfg;
    cfg.arch_name = "mock-p16";
    cfg.topology_label = "TP1";
    cfg.profile_name = "interactive";
    cfg.roce_sysfs_dir = "off";
    cfg.max_slots = 4;
    cfg.kv_cap = 8192;
    cfg.frontend.served_name = "mock-vl";
    cfg.frontend.max_seq_len = 8192;
    cfg.frontend.max_conc = 4;
    cfg.frontend.max_queue = 8;
    cfg.frontend.log_requests = false;
    cfg.cluster.enable_cluster_scheduler = true;
    cfg.cluster.world_size = 1;
    cfg.cluster.slots_per_rank = 4;
    cfg.cluster.dummy_slot = 4;
    cfg.cluster.gen_seq_cap = 8192;
    cfg.cluster.eos_id = kEosId;
    cfg.cluster.eot_id = kEosId;
    cfg.cluster.bos_id = 1;
    cfg.cluster.use_spec_drafter = false;
    cfg.cluster.vision_client = vcli;

    ServingEngine eng(mb, tok, codec, nullptr, nullptr, cfg);
    httplib::Server svr;
    register_frontend_routes(svr, eng);
    const int port = svr.bind_to_any_port("127.0.0.1");
    assert(port > 0);
    std::thread th([&]() { svr.listen_after_bind(); });
    std::this_thread::sleep_for(std::chrono::milliseconds(30));

    // 1 cached image (any_deferred=true) + 64 uncached images = 65 total spans -> MUST return HTTP 400!
    ojson content = ojson::array();
    content.push_back({{"type", "image_url"},
                       {"image_url", {{"url", "data:image/x-portable-pixmap;base64," + b64_encode(img0_raw)}}}});
    for (int i = 1; i <= 64; ++i) {
        const auto raw = make_ppm_bytes(8, 8, uint8_t(i + 5));
        content.push_back({{"type", "image_url"},
                           {"image_url", {{"url", "data:image/x-portable-pixmap;base64," + b64_encode(raw)}}}});
    }
    ojson body = {
        {"model", "mock-vl"},
        {"max_tokens", 2},
        {"messages", ojson::array({{{"role", "user"}, {"content", content}}})},
    };
    httplib::Client cli("127.0.0.1", port);
    cli.set_read_timeout(10, 0);
    auto resp = cli.Post("/v1/chat/completions", body.dump(), "application/json");
    assert(resp != nullptr);
    const int http_status = resp->status;

    svr.stop();
    th.join();
    eng.begin_drain();
    eng.shutdown();
    ::unlink(tok_path.c_str());

    if (http_status != 400 || encode_images_calls != 0) {
        std::fprintf(stderr, "[FAIL][P1-6A] 1 cached + 64 uncached (=65) returned HTTP %d (want 400), encode_calls=%d (want 0)\n",
                     http_status, encode_images_calls);
        std::exit(1);
    }

    // Also verify plan_vision_materialization(salt_mismatch=true) skips already-materialized items!
    std::vector<VisionSpanRange> mix_spans(2);
    mix_spans[0] = {16, 32, /*materialized=*/false, /*raw_available=*/true, 64, {}};
    mix_spans[1] = {600, 32, /*materialized=*/true, /*raw_available=*/false, 0, {}};
    const auto mix_plan = plan_vision_materialization(mix_spans, 512, 512, 0u, 64u, 0, /*salt_mismatch=*/true);
    assert(mix_plan.action == VisionMaterializeAction::RebuildFullSaltMismatch);
    assert(mix_plan.rpc_span_indices.size() == 2u);
    assert(mix_plan.materialize_indices.size() == 1u && mix_plan.materialize_indices[0] == 0u);

    std::printf("[PASS] P1-6A: 1 cached + 64 uncached (=65 spans) rejected with HTTP 400 + mixed salt_mismatch planner OK\n");
}

// ---------------------------------------------------------------------------
// Test P1-6B: Mixed request (deferred cached span 0 + eagerly materialized span 1 with empty raw_bytes)
// triggers salt_mismatch on span 0 -> MUST NOT fail trying to re-encode span 1 AND MUST invalidate stale radix_hit!
// ---------------------------------------------------------------------------
void test_p1_6_mixed_salt_mismatch_and_radix_invalidate() {
    const std::string tok_path = write_mock_tekken("p16b");
    Tokenizer tok(tok_path);
    MiniChatCodec codec;

    PrefixRadixDir rdir;
    PrefixKvLayout rlay = PrefixKvLayout::make(true, true, false, true, false);
    rdir.init(rlay, 64ull << 20, 128, 32, nullptr, nullptr);

    // Seed Radix cache with a prompt using OLD stale salt 0x11 for span 0!
    auto prompt = make_tokens(1024, 5);
    std::array<uint8_t, 32> stale_sha{};
    stale_sha.fill(0x11u);
    std::array<uint8_t, 32> actual_sha{};
    actual_sha.fill(0x22u);
    std::array<uint8_t, 32> mat_sha{};
    mat_sha.fill(0x33u);

    std::vector<VlPrefixSpan> seed_vl = {{16, 32, stale_sha}};
    auto sp_plan = rdir.prepare_save(prompt.data(), 512, 0, /*full_40l=*/true, &seed_vl);
    assert(sp_plan.should_save);
    rdir.commit_save(sp_plan, prompt.data());

    auto mc = std::make_shared<VisionMetaCache>(4ull << 20);
    std::array<uint8_t, 16> ep_pfx{};
    ep_pfx[0] = 3;
    mc->set_epoch("mock-hpu", ep_pfx, "bf16");

    std::array<uint8_t, 32> raw0_sha{};
    raw0_sha.fill(0x77u);
    VisionMetaEntry ent0{};
    ent0.n_tokens = 32;
    ent0.span_sha256 = stale_sha;
    mc->insert(mc->make_key(raw0_sha.data(), 1024, 0u), ent0);

    std::array<uint8_t, 32> raw2_sha{};
    raw2_sha.fill(0x88u);
    VisionMetaEntry ent2{};
    ent2.n_tokens = 32;
    ent2.span_sha256 = stale_sha;  // will mismatch on encode!
    mc->insert(mc->make_key(raw2_sha.data(), 1024, 0u), ent2);

    auto vcli = std::make_shared<VisionSidecarClient>("", "", 5000, 64);
    vcli->set_meta_cache(mc);
    vcli->set_local_raw_image_encoder_inline(
        [&](const uint8_t*, size_t, int, VisionEncodedSpan& out, std::string& err,
            int&, std::string& ep, bool&) {
            std::vector<uint16_t> dummy(32u * 64u, 0x3C00u);
            assert(vcli->materialize_raw_span(dummy.data(), dummy.size() * 2u, out.shm_path, err));
            out.n_tokens = 32;
            out.n_bytes = dummy.size() * 2u;
            std::memcpy(out.sha256, actual_sha.data(), 32u);  // differs from stale_sha -> salt_mismatch!
            ep = "mock-hpu";
            return true;
        });

    // Eagerly materialized span 1 lives in /dev/shm with empty raw_bytes!
    std::string mat_shm;
    std::string merr;
    std::vector<uint16_t> dummy_mat(32u * 64u, 0x3C00u);
    assert(vcli->materialize_raw_span(dummy_mat.data(), dummy_mat.size() * 2u, mat_shm, merr));

    VlMockClusterBackend mb(1, 4, 128);
    ServingEngineConfig cfg;
    cfg.arch_name = "mock-p16b";
    cfg.topology_label = "TP1";
    cfg.profile_name = "interactive";
    cfg.roce_sysfs_dir = "off";
    cfg.max_slots = 4;
    cfg.kv_cap = 8192;
    cfg.frontend.max_conc = 4;
    cfg.frontend.max_queue = 8;
    cfg.frontend.log_requests = false;
    cfg.cluster.enable_cluster_scheduler = true;
    cfg.cluster.world_size = 1;
    cfg.cluster.slots_per_rank = 4;
    cfg.cluster.dummy_slot = 4;
    cfg.cluster.gen_seq_cap = 8192;
    cfg.cluster.eos_id = kEosId;
    cfg.cluster.eot_id = kEosId;
    cfg.cluster.bos_id = 1;
    cfg.cluster.use_spec_drafter = false;
    cfg.cluster.radix_dir = &rdir;
    cfg.cluster.vision_client = vcli;

    ServingEngine eng(mb, tok, codec, nullptr, nullptr, cfg);

    auto req = eng.create_request();
    req->prompt_ids = prompt;
    req->max_tokens = 4;
    req->t_enqueued = std::chrono::steady_clock::now();
    req->vl_client = vcli;
    req->vl_shm_leases.emplace_back("mock-hpu", mat_shm);

    // Span 0 (pos 16..48): cached historical image (in prefix [0..512))
    FrontendRequest::DeferredVlItem d0;
    d0.start_pos = 16; d0.n_tokens = 32; d0.max_n_token = 1024;
    d0.raw_sha256 = raw0_sha; d0.span_sha256 = stale_sha;
    d0.raw_bytes = {1, 2, 3, 4}; d0.materialized = false;
    // Span 1 (pos 600..632): eagerly materialized image with EMPTY raw_bytes!
    FrontendRequest::DeferredVlItem d1;
    d1.start_pos = 600; d1.n_tokens = 32; d1.max_n_token = 1024;
    d1.span_sha256 = mat_sha; d1.shm_path = mat_shm; d1.used_endpoint = "mock-hpu";
    d1.materialized = true;
    // Span 2 (pos 700..732): tail cached image whose encode triggers salt_mismatch!
    FrontendRequest::DeferredVlItem d2;
    d2.start_pos = 700; d2.n_tokens = 32; d2.max_n_token = 1024;
    d2.raw_sha256 = raw2_sha; d2.span_sha256 = stale_sha;
    d2.raw_bytes = {5, 6, 7, 8}; d2.materialized = false;

    const size_t raw_tot = d0.raw_bytes.size() + d2.raw_bytes.size();
    assert(vcli->deferred_raw_budget().try_acquire(raw_tot));
    req->vl_deferred_raw_bytes = raw_tot;
    req->vl_deferred_items.push_back(std::move(d0));
    req->vl_deferred_items.push_back(std::move(d1));
    req->vl_deferred_items.push_back(std::move(d2));
    req->vl_prefix_spans = {{16, 32, stale_sha}, {600, 32, mat_sha}, {700, 32, stale_sha}};

    std::string err;
    int st = 0;
    assert(eng.submit_request(req, err, st) && st == 200);
    assert(wait_req_done(req, 5000));
    wait_engine_idle(eng, 3000);

    const int req_err = req->error_http_status.load();
    const int pfx_loads = mb.prefix_load_calls;
    const bool updated_salt = (!req->vl_prefix_spans.empty() && req->vl_prefix_spans[0].sha256 == actual_sha);

    eng.begin_drain();
    eng.shutdown();
    ::unlink(tok_path.c_str());

    if (req_err != 0 || pfx_loads != 0 || !updated_salt) {
        std::fprintf(stderr,
                     "[FAIL][P1-6B] req_err=%d (want 0) stale_prefix_loads=%d (want 0) updated_salt=%d\n",
                     req_err, pfx_loads, int(updated_salt));
        std::exit(1);
    }
    std::printf("[PASS] P1-6B: mixed salt_mismatch preserved materialized span, invalidated stale radix_hit (pfx_loads=0)\n");
}

// ---------------------------------------------------------------------------
// Test P1-7: OOM EvictAndRequeue keeps vl_shm_leases & shm_path alive across recompute, releases on finish.
// ---------------------------------------------------------------------------
void test_p1_7_oom_requeue_preserves_vl_shm() {
    const std::string tok_path = write_mock_tekken("p17");
    Tokenizer tok(tok_path);
    MiniChatCodec codec;

    auto vcli = std::make_shared<VisionSidecarClient>("", "", 5000, 64);
    std::string shm_path;
    std::string merr;
    std::vector<uint16_t> dummy(16u * 64u, 0x3C00u);
    assert(vcli->materialize_raw_span(dummy.data(), dummy.size() * 2u, shm_path, merr));
    assert(::access(shm_path.c_str(), F_OK) == 0);

    // Total frames = 18: 2 requests (each initially reserves 9 pages -> 18/18 full;
    // when Req A tries to grow during decode, OOM EvictAndRequeue preempts Req B (newer enqueue_seq)!).
    // Total frames = 10: Req A (prompt=8150, reserve=16342 -> 5 pages) + Req B (prompt=200, reserve=8392 -> 5 pages).
    // 5 + 5 = 10 frames (0 free). When Req A decodes past 16375 tokens (needs 8 pages), OOM EvictAndRequeue
    // preempts Req B (newer enqueue_seq) and requeues it for full VL recompute!
    VlMockClusterBackend mb(1, 4, /*total_kv_frames=*/10);
    mb.decode_non_eos_steps = 1200;
    mb.spec_burst_len = 10;

    ServingEngineConfig cfg;
    cfg.arch_name = "mock-p17";
    cfg.topology_label = "TP1";
    cfg.profile_name = "interactive";
    cfg.roce_sysfs_dir = "off";
    cfg.max_slots = 4;
    cfg.kv_cap = 32768;
    cfg.frontend.max_conc = 4;
    cfg.frontend.max_queue = 8;
    cfg.frontend.log_requests = false;
    cfg.cluster.enable_cluster_scheduler = true;
    cfg.cluster.world_size = 1;
    cfg.cluster.slots_per_rank = 4;
    cfg.cluster.dummy_slot = 4;
    cfg.cluster.gen_seq_cap = 32768;
    cfg.cluster.eos_id = kEosId;
    cfg.cluster.eot_id = kEosId;
    cfg.cluster.bos_id = 1;
    cfg.cluster.use_spec_drafter = true;
    cfg.cluster.http_batch_prefill = false;
    cfg.cluster.eff_coalesce_ms = 40;
    cfg.cluster.vision_client = vcli;

    ServingEngine eng(mb, tok, codec, nullptr, nullptr, cfg);

    auto req_a = eng.create_request();
    req_a->prompt_ids = make_tokens(8150, 1);
    req_a->max_tokens = 8300;
    req_a->t_enqueued = std::chrono::steady_clock::now();

    auto req_b = eng.create_request();
    req_b->prompt_ids = make_tokens(200, 2);
    req_b->max_tokens = 8350;
    req_b->t_enqueued = std::chrono::steady_clock::now();
    req_b->vl_client = vcli;
    req_b->vl_shm_leases.emplace_back("mock-hpu", shm_path);
    RpcVlSpan rs{};
    rs.start_pos = 16;
    rs.n_tokens = 16;
    rs.n_bytes = dummy.size() * 2u;
    std::memset(rs.sha256, 0x44, 32u);
    std::snprintf(rs.shm_path, sizeof(rs.shm_path), "%s", shm_path.c_str());
    req_b->vl_rpc_spans.push_back(rs);
    req_b->vl_prefix_spans.push_back({16, 16, {}});

    std::string err;
    int st = 0;
    assert(eng.submit_request(req_a, err, st) && st == 200);
    assert(eng.submit_request(req_b, err, st) && st == 200);

    assert(wait_req_done(req_a, 8000));
    assert(wait_req_done(req_b, 8000));
    wait_engine_idle(eng, 3000);

    ojson hj;
    eng.populate_health(hj);
    const uint64_t preempts = hj.value("oom_preemptions_total", uint64_t{0});
    const bool shm_unlinked_after = (::access(shm_path.c_str(), F_OK) != 0);
    std::vector<bool> vl_exists_snap;
    std::vector<std::string> vl_paths_snap;
    {
        std::lock_guard<std::mutex> lk(mb.mu_);
        vl_exists_snap = mb.recorded_pf_vl_shm_exists;
        vl_paths_snap = mb.recorded_pf_vl_shm_paths;
    }

    eng.begin_drain();
    eng.shutdown();
    ::unlink(tok_path.c_str());

    if (preempts == 0u || vl_exists_snap.size() < 2u || !vl_exists_snap[1] || !shm_unlinked_after) {
        std::fprintf(stderr,
                     "[FAIL][P1-7] preempts=%llu vl_pf_count=%zu second_pf_shm_exists=%d shm_unlinked_after=%d path1='%s'\n",
                     static_cast<unsigned long long>(preempts),
                     vl_exists_snap.size(),
                     (vl_exists_snap.size() >= 2u ? int(vl_exists_snap[1]) : -1),
                     int(shm_unlinked_after),
                     (vl_paths_snap.size() >= 2u ? vl_paths_snap[1].c_str() : ""));
        std::exit(1);
    }
    std::printf("[PASS] P1-7: OOM EvictAndRequeue (preempts=%llu) preserved vl_shm across recompute & unlinked on finish\n",
                static_cast<unsigned long long>(preempts));
}

// ---------------------------------------------------------------------------
// Test P1-8: SSE ignore_eos empty-delta write failure & abrupt disconnect cancel `st->cancelled`.
// ---------------------------------------------------------------------------
class SseCancelTestBackend final : public ServingBackend {
public:
    SseCancelTestBackend(const Tokenizer& tok, const ChatCodec& codec, FrontendConfig cfg)
        : tok_(tok), codec_(codec), cfg_(std::move(cfg)) {}
    const Tokenizer& tokenizer() const override { return tok_; }
    const ChatCodec& chat_codec() const override { return codec_; }
    const FrontendConfig& config() const override { return cfg_; }
    std::shared_ptr<VisionSidecarClient> vision_client() const override { return nullptr; }
    FlightRecorder* flight_recorder() override { return nullptr; }
    FrontendCounters& counters() override { return counters_; }
    const GuidedVocabIndex* guided_vocab() const override { return nullptr; }
    bool is_draining() const override { return false; }
    bool supports_prompt_logprobs() const override { return false; }
    bool submit_request(std::shared_ptr<FrontendRequest> req, std::string&, int& status) override {
        {
            std::lock_guard<std::mutex> lk(mu_);
            last_req = req;
        }
        cv_.notify_all();
        status = 200;
        return true;
    }
    void populate_health(ojson& j) const override { j["status"] = "ok"; }
    void append_prometheus_metrics(std::string&) const override {}

    std::shared_ptr<FrontendRequest> wait_last_req(int timeout_ms = 3000) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&]() { return last_req != nullptr; });
        return last_req;
    }

    std::mutex mu_;
    std::condition_variable cv_;
    std::shared_ptr<FrontendRequest> last_req;

private:
    const Tokenizer& tok_;
    const ChatCodec& codec_;
    FrontendConfig cfg_;
    FrontendCounters counters_{};
};

void test_p1_8_sse_cancel_and_ignore_eos() {
    const std::string tok_path = write_mock_tekken("p18");
    Tokenizer tok(tok_path);
    MiniChatCodec codec;

    FrontendConfig fcfg;
    fcfg.served_name = "mock-sse";
    fcfg.log_requests = false;
    fcfg.keepalive_sec = 0;

    SseCancelTestBackend sb(tok, codec, fcfg);
    httplib::Server svr;
    register_frontend_routes(svr, sb);
    const int port = svr.bind_to_any_port("127.0.0.1");
    assert(port > 0);
    std::thread th([&]() { svr.listen_after_bind(); });
    std::this_thread::sleep_for(std::chrono::milliseconds(30));

    // Subcase A: ignore_eos=true, client connects, reads headers, immediately RSTs socket;
    // then backend pushes EOS tokens (producing empty text -> triggers ignore_eos empty-delta emit_delta!).
    const std::string body =
        R"({"model":"mock-sse","stream":true,"ignore_eos":true,"max_tokens":64,"messages":[{"role":"user","content":"hi"}]})";
    const std::string raw_http =
        "POST /v1/chat/completions HTTP/1.1\r\n"
        "Host: 127.0.0.1\r\n"
        "Content-Type: application/json\r\n"
        "Content-Length: " + std::to_string(body.size()) + "\r\n"
        "Connection: close\r\n\r\n" + body;

    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    assert(fd >= 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(uint16_t(port));
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    assert(::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
    // Set SO_LINGER {1, 0} so close() sends immediate TCP RST!
    linger lg{1, 0};
    (void)::setsockopt(fd, SOL_SOCKET, SO_LINGER, &lg, sizeof(lg));
    assert(::send(fd, raw_http.data(), raw_http.size(), 0) == ssize_t(raw_http.size()));

    auto req = sb.wait_last_req(3000);
    assert(req != nullptr);
    // Close client socket immediately (abrupt RST before or right at headers/body)!
    ::close(fd);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));

    // Push EOS tokens (with ignore_eos=true, detok returns "" -> hits lines 1561-1563 empty delta write!)
    // Repeat several times to flush kernel send buffer & trigger EPIPE/ECONNRESET.
    bool saw_cancelled = false;
    for (int i = 0; i < 40; ++i) {
        if (req->cancelled.load(std::memory_order_acquire)) {
            saw_cancelled = true;
            break;
        }
        req->push_token(kEosId, false);
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
    }
    if (!saw_cancelled) saw_cancelled = req->cancelled.load(std::memory_order_acquire);
    // Unblock provider thread cleanly before stopping server.
    req->push_token(-1, true, "stop");

    svr.stop();
    th.join();
    ::unlink(tok_path.c_str());

    if (!saw_cancelled) {
        std::fprintf(stderr, "[FAIL][P1-8] SSE ignore_eos / pre-header RST left st->cancelled == false!\n");
        std::exit(1);
    }
    std::printf("[PASS] P1-8: SSE RST / ignore_eos empty-delta failure cleanly set st->cancelled=true\n");
}

// ---------------------------------------------------------------------------
// Test P1-9: /v1/radix_digest MUST emit exactly 1 ETag header (on 200 and 304) + Seqlock concurrent stress.
// ---------------------------------------------------------------------------
void test_p1_9_single_etag_and_seqlock() {
    const std::string tok_path = write_mock_tekken("p19");
    Tokenizer tok(tok_path);
    MiniChatCodec codec;

    PrefixRadixDir rdir;
    PrefixKvLayout rlay = PrefixKvLayout::make(true, true, false, true, false);
    rdir.init(rlay, 32ull << 20, 128, 32, nullptr, nullptr);
    auto p0 = make_tokens(512, 7);
    auto plan = rdir.prepare_save(p0.data(), 512, 0, false);
    assert(plan.should_save);
    rdir.commit_save(plan, p0.data());

    VlMockClusterBackend mb(1, 2, 64);
    ServingEngineConfig cfg;
    cfg.arch_name = "mock-p19";
    cfg.topology_label = "TP1";
    cfg.profile_name = "interactive";
    cfg.roce_sysfs_dir = "off";
    cfg.max_slots = 2;
    cfg.kv_cap = 4096;
    cfg.frontend.log_requests = false;
    cfg.cluster.enable_cluster_scheduler = true;
    cfg.cluster.world_size = 1;
    cfg.cluster.slots_per_rank = 2;
    cfg.cluster.dummy_slot = 2;
    cfg.cluster.gen_seq_cap = 4096;
    cfg.cluster.eos_id = kEosId;
    cfg.cluster.eot_id = kEosId;
    cfg.cluster.bos_id = 1;
    cfg.cluster.radix_dir = &rdir;

    ServingEngine eng(mb, tok, codec, nullptr, nullptr, cfg);
    httplib::Server svr;
    register_frontend_routes(svr, eng);
    const int port = svr.bind_to_any_port("127.0.0.1");
    assert(port > 0);
    std::thread th([&]() { svr.listen_after_bind(); });
    std::this_thread::sleep_for(std::chrono::milliseconds(30));

    httplib::Client cli("127.0.0.1", port);
    auto r200 = cli.Get("/v1/radix_digest");
    assert(r200 != nullptr && r200->status == 200);
    const size_t etag_200 = r200->headers.count("ETag");
    const std::string etag_val = r200->get_header_value("ETag");
    auto r304 = cli.Get("/v1/radix_digest", httplib::Headers{{"If-None-Match", etag_val}});
    assert(r304 != nullptr && r304->status == 304);
    const size_t etag_304 = r304->headers.count("ETag");

    // Concurrent Seqlock writer/reader stress (TSan-checked!)
    std::atomic<bool> stop_stress{false};
    std::thread reader([&]() {
        while (!stop_stress.load(std::memory_order_acquire)) {
            RadixDigestSnapshot snap;
            rdir.export_radix_digest("", snap);
        }
    });
    for (int it = 0; it < 64; ++it) {
        auto pp = make_tokens(512, 100 + it);
        auto pl = rdir.prepare_save(pp.data(), 512, 0, false);
        if (pl.should_save) rdir.commit_save(pl, pp.data());
    }
    stop_stress.store(true, std::memory_order_release);
    reader.join();

    svr.stop();
    th.join();
    eng.begin_drain();
    eng.shutdown();
    ::unlink(tok_path.c_str());

    if (etag_200 != 1u || etag_304 != 1u) {
        std::fprintf(stderr, "[FAIL][P1-9] duplicate/missing ETag! count(200)=%zu count(304)=%zu\n",
                     etag_200, etag_304);
        std::exit(1);
    }
    std::printf("[PASS] P1-9: /v1/radix_digest single ETag (200=%zu, 304=%zu) + Seqlock stress OK\n",
                etag_200, etag_304);
}

// ---------------------------------------------------------------------------
// Test P1-10: LibavVideoDecoder hardening (4-lib LGPL firewall + seek overflow UB guard + frame cap).
// ---------------------------------------------------------------------------
void test_p1_10_libav_guards() {
    std::string reason;
    const char* clean = "--enable-shared --disable-static --disable-doc --arch=x86_64";
    assert(!is_lgpl_safe_ffmpeg_config(nullptr, reason));
    assert(!is_lgpl_safe_ffmpeg_config("--enable-gpl", reason));
    assert(is_lgpl_safe_ffmpeg_config(clean, reason));

    // 4-library LGPL firewall truth table: ANY single GPL/nonfree/empty lib MUST fail closed!
    assert(check_all_libav_configs_lgpl_safe(clean, clean, clean, clean, reason));
    assert(!check_all_libav_configs_lgpl_safe("--enable-gpl", clean, clean, clean, reason));
    assert(!check_all_libav_configs_lgpl_safe(clean, "--enable-gpl", clean, clean, reason));
    assert(!check_all_libav_configs_lgpl_safe(clean, clean, "--enable-nonfree", clean, reason));
    assert(!check_all_libav_configs_lgpl_safe(clean, clean, clean, nullptr, reason));
    assert(!check_all_libav_configs_lgpl_safe(clean, clean, clean, "", reason));

    // Signed overflow UB guard in video_mem_seek_compute (checked under UBSan!)
    int64_t target = -1;
    constexpr int kAvSeekSizeVal = 0x10000;
    assert(video_mem_seek_compute(10, 100, 0, kAvSeekSizeVal, target) && target == 100);
    assert(video_mem_seek_compute(10, 100, 25, SEEK_SET, target) && target == 25);
    assert(video_mem_seek_compute(10, 100, 15, SEEK_CUR, target) && target == 25);
    assert(video_mem_seek_compute(10, 100, -10, SEEK_END, target) && target == 90);
    // Overflow & out-of-bounds cases (would be signed overflow UB without __builtin_add_overflow!)
    assert(!video_mem_seek_compute(10, 100, std::numeric_limits<int64_t>::max(), SEEK_CUR, target));
    assert(!video_mem_seek_compute(10, 100, std::numeric_limits<int64_t>::max(), SEEK_END, target));
    assert(!video_mem_seek_compute(10, 100, std::numeric_limits<int64_t>::min(), SEEK_CUR, target));
    assert(!video_mem_seek_compute(10, 100, -11, SEEK_CUR, target));
    assert(!video_mem_seek_compute(10, 100, 101, SEEK_SET, target));
    assert(!video_mem_seek_compute(10, 100, 1, SEEK_END, target));

    // Verify 4-lib LGPL dlopen loads cleanly on hosts with LGPL FFmpeg 6.0 (or cleanly falls back otherwise).
    LibavVideoDecoder host_dec;
    if (host_dec.try_load()) {
        const auto [u, c, f, s] = host_dec.major_versions();
        assert(u == 58 && c == 60 && f == 60 && s == 7);
    }

    std::printf("[PASS] P1-10: 4-lib LGPL firewall + overflow-safe mem_seek_cb (UBSan-clean) OK\n");
}

// ---------------------------------------------------------------------------
// Synthetic uncompressed 24-bit RGB RIFF/AVI generator (zero external tools).
// ---------------------------------------------------------------------------
std::vector<uint8_t> make_synthetic_avi(int w, int h, int n_frames, int fps) {
    auto push_u16 = [](std::vector<uint8_t>& b, uint16_t v) {
        b.push_back(uint8_t(v & 0xffu));
        b.push_back(uint8_t((v >> 8) & 0xffu));
    };
    auto push_u32 = [](std::vector<uint8_t>& b, uint32_t v) {
        b.push_back(uint8_t(v & 0xffu));
        b.push_back(uint8_t((v >> 8) & 0xffu));
        b.push_back(uint8_t((v >> 16) & 0xffu));
        b.push_back(uint8_t((v >> 24) & 0xffu));
    };
    auto push_cc = [](std::vector<uint8_t>& b, const char cc[4]) {
        b.insert(b.end(), cc, cc + 4);
    };

    const uint32_t stride = uint32_t((w * 3 + 3) & ~3);
    const uint32_t frame_bytes = stride * uint32_t(h);
    const uint32_t usec_per_frame = (fps > 0) ? uint32_t(1000000 / fps) : 40000u;

    // strh (56 bytes)
    std::vector<uint8_t> strh;
    push_cc(strh, "vids");
    push_cc(strh, "DIB ");
    push_u32(strh, 0);               // dwFlags
    push_u16(strh, 0);               // wPriority
    push_u16(strh, 0);               // wLanguage
    push_u32(strh, 0);               // dwInitialFrames
    push_u32(strh, 1);               // dwScale
    push_u32(strh, uint32_t(fps));   // dwRate
    push_u32(strh, 0);               // dwStart
    push_u32(strh, uint32_t(n_frames));  // dwLength
    push_u32(strh, frame_bytes);     // dwSuggestedBufferSize
    push_u32(strh, 0);               // dwQuality
    push_u32(strh, 0);               // dwSampleSize
    push_u16(strh, 0); push_u16(strh, 0);
    push_u16(strh, uint16_t(w)); push_u16(strh, uint16_t(h));

    // strf (40 bytes BITMAPINFOHEADER)
    std::vector<uint8_t> strf;
    push_u32(strf, 40);
    push_u32(strf, uint32_t(w));
    push_u32(strf, uint32_t(h));
    push_u16(strf, 1);               // biPlanes
    push_u16(strf, 24);              // biBitCount
    push_u32(strf, 0);               // BI_RGB
    push_u32(strf, frame_bytes);
    push_u32(strf, 0); push_u32(strf, 0); push_u32(strf, 0); push_u32(strf, 0);

    // strl LIST
    std::vector<uint8_t> strl;
    push_cc(strl, "strl");
    push_cc(strl, "strh"); push_u32(strl, uint32_t(strh.size())); strl.insert(strl.end(), strh.begin(), strh.end());
    push_cc(strl, "strf"); push_u32(strl, uint32_t(strf.size())); strl.insert(strl.end(), strf.begin(), strf.end());

    // avih (56 bytes)
    std::vector<uint8_t> avih;
    push_u32(avih, usec_per_frame);
    push_u32(avih, frame_bytes * uint32_t(std::max(1, fps)));
    push_u32(avih, 0);
    push_u32(avih, 0);
    push_u32(avih, uint32_t(n_frames));
    push_u32(avih, 0);
    push_u32(avih, 1);               // dwStreams
    push_u32(avih, frame_bytes);
    push_u32(avih, uint32_t(w));
    push_u32(avih, uint32_t(h));
    for (int i = 0; i < 4; ++i) push_u32(avih, 0);

    // hdrl LIST
    std::vector<uint8_t> hdrl;
    push_cc(hdrl, "hdrl");
    push_cc(hdrl, "avih"); push_u32(hdrl, uint32_t(avih.size())); hdrl.insert(hdrl.end(), avih.begin(), avih.end());
    push_cc(hdrl, "LIST"); push_u32(hdrl, uint32_t(strl.size())); hdrl.insert(hdrl.end(), strl.begin(), strl.end());

    // movi LIST
    const uint32_t movi_size = 4u + uint32_t(n_frames) * (8u + frame_bytes);
    const uint32_t riff_size = 4u + (8u + uint32_t(hdrl.size())) + (8u + movi_size);

    std::vector<uint8_t> avi;
    avi.reserve(8u + riff_size);
    push_cc(avi, "RIFF"); push_u32(avi, riff_size); push_cc(avi, "AVI ");
    push_cc(avi, "LIST"); push_u32(avi, uint32_t(hdrl.size())); avi.insert(avi.end(), hdrl.begin(), hdrl.end());
    push_cc(avi, "LIST"); push_u32(avi, movi_size); push_cc(avi, "movi");

    std::vector<uint8_t> fbuf(frame_bytes, 0u);
    for (int fi = 0; fi < n_frames; ++fi) {
        const uint8_t b = uint8_t((fi * 37) & 255);
        const uint8_t g = uint8_t((fi * 73) & 255);
        const uint8_t r = uint8_t((fi * 113) & 255);
        for (int y = 0; y < h; ++y) {
            uint8_t* row = fbuf.data() + size_t(y) * stride;
            for (int x = 0; x < w; ++x) {
                row[x * 3 + 0] = b;
                row[x * 3 + 1] = g;
                row[x * 3 + 2] = r;
            }
        }
        push_cc(avi, "00db");
        push_u32(avi, frame_bytes);
        avi.insert(avi.end(), fbuf.begin(), fbuf.end());
    }
    return avi;
}

// ---------------------------------------------------------------------------
// Test P1-6C (Round-2 Bug #1): Eagerly materialized Image 0 (pos=16, < radix_hit=512, empty raw_bytes)
// + deferred Image 1 (pos=600, stale salt). When Image 1 hits salt_mismatch, all items are now
// materialized -> prepare_req_vl_for_launch MUST STILL include Image 0 in req->vl_rpc_spans!
// ---------------------------------------------------------------------------
void test_p1_6_salt_mismatch_preserves_prefix_materialized_span() {
    const std::string tok_path = write_mock_tekken("p16c");
    Tokenizer tok(tok_path);
    MiniChatCodec codec;

    PrefixRadixDir rdir;
    PrefixKvLayout rlay = PrefixKvLayout::make(true, true, false, true, false);
    rdir.init(rlay, 64ull << 20, 128, 32, nullptr, nullptr);

    auto prompt = make_tokens(1024, 31);
    std::array<uint8_t, 32> mat0_sha{};
    mat0_sha.fill(0xA1u);
    std::array<uint8_t, 32> stale1_sha{};
    stale1_sha.fill(0xB1u);
    std::array<uint8_t, 32> actual1_sha{};
    actual1_sha.fill(0xC2u);

    // Seed Radix [0..512) covering Image 0 at pos 16..48
    std::vector<VlPrefixSpan> seed_vl = {{16, 32, mat0_sha}};
    auto sp_plan = rdir.prepare_save(prompt.data(), 512, 0, /*full_40l=*/true, &seed_vl);
    assert(sp_plan.should_save);
    rdir.commit_save(sp_plan, prompt.data());

    auto mc = std::make_shared<VisionMetaCache>(4ull << 20);
    std::array<uint8_t, 16> ep_pfx{};
    ep_pfx[0] = 9;
    mc->set_epoch("mock-hpu", ep_pfx, "bf16");
    std::array<uint8_t, 32> raw1_sha{};
    raw1_sha.fill(0x99u);
    VisionMetaEntry ent1{};
    ent1.n_tokens = 32;
    ent1.span_sha256 = stale1_sha;
    mc->insert(mc->make_key(raw1_sha.data(), 1024, 0u), ent1);

    auto vcli = std::make_shared<VisionSidecarClient>("", "", 5000, 64);
    vcli->set_meta_cache(mc);
    vcli->set_local_raw_image_encoder_inline(
        [&](const uint8_t*, size_t, int, VisionEncodedSpan& out, std::string& err,
            int&, std::string& ep, bool&) {
            std::vector<uint16_t> dummy(32u * 64u, 0x3C00u);
            assert(vcli->materialize_raw_span(dummy.data(), dummy.size() * 2u, out.shm_path, err));
            out.n_tokens = 32;
            out.n_bytes = dummy.size() * 2u;
            std::memcpy(out.sha256, actual1_sha.data(), 32u);
            ep = "mock-hpu";
            return true;
        });

    std::string mat0_shm, merr;
    std::vector<uint16_t> dummy0(32u * 64u, 0x3C00u);
    assert(vcli->materialize_raw_span(dummy0.data(), dummy0.size() * 2u, mat0_shm, merr));

    // Seed Radix with ONLY stale prefix? Actually after salt_mismatch, req->vl_prefix_spans still
    // has mat0_sha at pos 16 (unchanged) — make prompt differ or use a Radix hit on [0..512) that
    // gets invalidated via ResumeParked OR Radix miss on pos 16! To test Radix miss after salt_mismatch,
    // put BOTH Image 0 (pos 16, materialized=true, empty raw_bytes) AND Image 1 (pos 300, < 512? No,
    // Image 1 at pos 600 > 512, AND seed Radix with stale1_sha at pos 16? No, even cleaner:
    // Use LazyPark resume! Wait — in Radix, if prompt [0..512) only contains Image 0 (pos 16, mat0_sha),
    // re-querying Radix at line 594 STILL hits [0..512)! What if Image 1 is at pos 490..522 (straddling 512)
    // so it's in [0..512) radix block AND end_pos=522 > 512 (so Iter 1 materializes Image 1 -> salt_mismatch
    // -> re-query Radix MISSES block 1 (256..512) -> falls back to prefix_len=256 or cold prefill from 0
    // if Image 1 is at pos 240..272 with radix_hit=256!).
    // EXACTLY: radix_hit = 256 (block 0: [0..256)), Image 0 at pos 16..48 (materialized=true, <256),
    // Image 1 at pos 240..272 (straddles 256 -> end_pos=272 > 256, AND inside block 0 so salt_mismatch
    // invalidates block 0 completely -> cold prefill from pos 0 MUST have BOTH Image 0 and Image 1!).
    PrefixRadixDir rdir2;
    rdir2.init(rlay, 64ull << 20, 128, 32, nullptr, nullptr);
    std::vector<VlPrefixSpan> seed_vl2 = {{16, 32, mat0_sha}, {240, 32, stale1_sha}};
    auto sp2 = rdir2.prepare_save(prompt.data(), 256, 0, /*full_40l=*/true, &seed_vl2);
    assert(sp2.should_save);
    rdir2.commit_save(sp2, prompt.data());

    VlMockClusterBackend mb(1, 4, 128);
    ServingEngineConfig cfg;
    cfg.arch_name = "mock-p16c";
    cfg.topology_label = "TP1";
    cfg.profile_name = "interactive";
    cfg.roce_sysfs_dir = "off";
    cfg.max_slots = 4;
    cfg.kv_cap = 8192;
    cfg.frontend.max_conc = 4;
    cfg.frontend.max_queue = 8;
    cfg.frontend.log_requests = false;
    cfg.cluster.enable_cluster_scheduler = true;
    cfg.cluster.world_size = 1;
    cfg.cluster.slots_per_rank = 4;
    cfg.cluster.dummy_slot = 4;
    cfg.cluster.gen_seq_cap = 8192;
    cfg.cluster.eos_id = kEosId;
    cfg.cluster.eot_id = kEosId;
    cfg.cluster.bos_id = 1;
    cfg.cluster.use_spec_drafter = false;
    cfg.cluster.radix_dir = &rdir2;
    cfg.cluster.vision_client = vcli;

    ServingEngine eng(mb, tok, codec, nullptr, nullptr, cfg);

    auto req = eng.create_request();
    req->prompt_ids = prompt;
    req->max_tokens = 4;
    req->t_enqueued = std::chrono::steady_clock::now();
    req->vl_client = vcli;
    req->vl_shm_leases.emplace_back("mock-hpu", mat0_shm);

    // Image 0 at pos 16..48 (< active_hit=256): ALREADY eagerly materialized, empty raw_bytes!
    FrontendRequest::DeferredVlItem d0;
    d0.start_pos = 16; d0.n_tokens = 32; d0.max_n_token = 1024;
    d0.span_sha256 = mat0_sha; d0.shm_path = mat0_shm; d0.used_endpoint = "mock-hpu";
    d0.materialized = true;
    // Image 1 at pos 240..272 (straddles active_hit=256): deferred cached with STALE salt!
    FrontendRequest::DeferredVlItem d1;
    d1.start_pos = 240; d1.n_tokens = 32; d1.max_n_token = 1024;
    d1.raw_sha256 = raw1_sha; d1.span_sha256 = stale1_sha;
    d1.raw_bytes = {1, 2, 3, 4}; d1.materialized = false;

    assert(vcli->deferred_raw_budget().try_acquire(d1.raw_bytes.size()));
    req->vl_deferred_raw_bytes = d1.raw_bytes.size();
    req->vl_deferred_items.push_back(std::move(d0));
    req->vl_deferred_items.push_back(std::move(d1));
    req->vl_prefix_spans = {{16, 32, mat0_sha}, {240, 32, stale1_sha}};

    std::string err;
    int st = 0;
    assert(eng.submit_request(req, err, st) && st == 200);
    assert(wait_req_done(req, 5000));
    wait_engine_idle(eng, 3000);

    const int req_err = req->error_http_status.load();
    const int pfx_loads = mb.prefix_load_calls;
    std::vector<int32_t> first_pf_starts;
    {
        std::lock_guard<std::mutex> lk(mb.mu_);
        if (!mb.recorded_pf_vl_starts.empty()) first_pf_starts = mb.recorded_pf_vl_starts[0];
    }

    eng.begin_drain();
    eng.shutdown();
    ::unlink(tok_path.c_str());

    if (req_err != 0 || pfx_loads != 0 || first_pf_starts.size() != 2u ||
        first_pf_starts[0] != 16 || first_pf_starts[1] != 240) {
        std::fprintf(stderr,
                     "[FAIL][P1-6C] materialized prefix image DROPPED on salt_mismatch! req_err=%d pfx_loads=%d pf_vl_cnt=%zu (want 2: {16,240})\n",
                     req_err, pfx_loads, first_pf_starts.size());
        std::exit(1);
    }
    std::printf("[PASS] P1-6C: salt_mismatch with materialized prefix span preserved BOTH spans {16, 240} in cold prefill\n");
}

// ---------------------------------------------------------------------------
// Test P0-2B (Round-2 Bug #4): 64-bit JSON max_n_token integer wraparound guard.
// ---------------------------------------------------------------------------
void test_p0_2_int64_overflow() {
    ojson msgs = ojson::array({{
        {"role", "user"},
        {"content", ojson::array({
            {{"type", "image_url"}, {"image_url", {{"url", "data:image/png;base64,AAAA"}, {"max_n_token", uint64_t{4294967360ull}}}}},
            {{"type", "image_url"}, {"image_url", {{"url", "data:image/png;base64,BBBB"}, {"max_n_token", int64_t{2147483648ll}}}}},
            {{"type", "image"}, {"url", "data:image/png;base64,CCCC"}, {"max_n_token", uint64_t{18446744073709551615ull}}},
            {{"type", "image"}, {"url", "data:image/png;base64,DDDD"}, {"max_n_token", int64_t{-9999999999ll}}},
        })},
    }});
    dsv41_codec::ChatEncodeOptions dopt;
    auto dsv_vl = dsv41_codec::encode_dsv41_chat_vl(msgs, nullptr, nullptr, dopt);
    mistral_codec::ChatEncodeOptions mopt;
    auto m5_vl = mistral_codec::encode_mistral_chat_vl(msgs, nullptr, nullptr, mopt);
    assert(dsv_vl.media_items.size() == 4u && m5_vl.media_items.size() == 4u);
    for (size_t i = 0; i < 4u; ++i) {
        if (dsv_vl.media_items[i].max_n_token != 1024 || m5_vl.media_items[i].max_n_token != 1024) {
            std::fprintf(stderr,
                         "[FAIL][P0-2B] 64-bit max_n_token wraparound at idx=%zu: dsv=%d m5=%d (want 1024)\n",
                         i, dsv_vl.media_items[i].max_n_token, m5_vl.media_items[i].max_n_token);
            std::exit(1);
        }
    }
    std::printf("[PASS] P0-2B: 64-bit signed/unsigned JSON max_n_token clamps cleanly to 1024 with 0 wraparound\n");
}

// ---------------------------------------------------------------------------
// Test P1-10B (Round-2 Bug #5): Seek AVSEEK_SIZE|AVSEEK_FORCE + invalid whence + real synthetic AVI runtime tests!
// ---------------------------------------------------------------------------
void test_p1_10_libav_runtime_avi_and_whence() {
    int64_t target = -1;
    constexpr int kAvSeekSizeVal = 0x10000;
    constexpr int kAvSeekForceVal = 0x20000;
    // Bug #5a: AVSEEK_SIZE | AVSEEK_FORCE must return total_size (100), NOT SEEK_SET(0)!
    if (!video_mem_seek_compute(10, 100, 0, kAvSeekSizeVal | kAvSeekForceVal, target) || target != 100) {
        std::fprintf(stderr, "[FAIL][P1-10B] AVSEEK_SIZE|AVSEEK_FORCE returned target=%lld (want 100)\n",
                     static_cast<long long>(target));
        std::exit(1);
    }
    // SEEK_CUR | AVSEEK_FORCE is valid FFmpeg seek
    if (!video_mem_seek_compute(10, 100, 5, SEEK_CUR | kAvSeekForceVal, target) || target != 15) {
        std::fprintf(stderr, "[FAIL][P1-10B] SEEK_CUR|AVSEEK_FORCE failed (target=%lld, want 15)\n",
                     static_cast<long long>(target));
        std::exit(1);
    }
    // Invalid whence=4 must be rejected (NOT masked to SEEK_SET via & 0x3!)
    if (video_mem_seek_compute(10, 100, 5, 4, target)) {
        std::fprintf(stderr, "[FAIL][P1-10B] invalid whence=4 accepted with target=%lld (want false)\n",
                     static_cast<long long>(target));
        std::exit(1);
    }

    LibavVideoDecoder dec;
    if (!dec.try_load()) {
        std::printf("[PASS] P1-10B: whence checks OK (no host LGPL libav for synthetic AVI runtime test)\n");
        return;
    }

    // 1) Valid 30-frame 32x32 AVI @ 10fps -> MUST succeed!
    {
        auto avi_ok = make_synthetic_avi(32, 32, 30, 10);
        DecodedVideoPlan plan;
        std::string err;
        bool fb = false;
        if (!dec.extract_frames(avi_ok.data(), avi_ok.size(), 8, 4096, plan, err, fb)) {
            std::fprintf(stderr, "[FAIL][P1-10B] valid 30-frame AVI failed: %s (fb=%d)\n", err.c_str(), int(fb));
            std::exit(1);
        }
        assert(!plan.frames.empty() && plan.backend_used == "libav-lgpl");
    }

    // 2) 6005-frame DoS AVI @ 1000fps (est_dur=6.005s <= 600s, <144 candidates) with DEFAULT cap=6000!
    {
        auto avi_dos = make_synthetic_avi(16, 16, 6005, 1000);
        DecodedVideoPlan plan;
        std::string err;
        bool fb = false;
        const bool ok = dec.extract_frames(avi_dos.data(), avi_dos.size(), 8, 4096, plan, err, fb);
        if (ok || fb || err.find("Pass-1 cap") == std::string::npos) {
            std::fprintf(stderr, "[FAIL][P1-10B] 6005-frame AVI not blocked by default 6000-frame cap! ok=%d fb=%d err='%s'\n",
                         int(ok), int(fb), err.c_str());
            std::exit(1);
        }
    }

    // 3) Oversized 4097x16 AVI -> rejected by kMaxFrameDim guard!
    {
        auto avi_big = make_synthetic_avi(4097, 16, 2, 10);
        DecodedVideoPlan plan;
        std::string err;
        bool fb = false;
        const bool ok = dec.extract_frames(avi_big.data(), avi_big.size(), 8, 4096, plan, err, fb);
        if (ok || fb) {
            std::fprintf(stderr, "[FAIL][P1-10B] 4097x16 oversized AVI not rejected! ok=%d fb=%d err='%s'\n",
                         int(ok), int(fb), err.c_str());
            std::exit(1);
        }
    }

    // 4) Wall-clock deadline on <32-frame high-res AVI (20 frames of 1024x1024 with 1ms deadline).
    // On unfixed 6529f2a: `(frame_counter & 31) == 0` NEVER checks deadline on <= 20 frames -> SUCCEEDS (RED)!
    {
        auto avi_slow = make_synthetic_avi(1024, 1024, 20, 10);
        DecodedVideoPlan plan;
        std::string err;
        bool fb = false;
        const bool ok = dec.extract_frames(avi_slow.data(), avi_slow.size(), 8, 4096, plan, err, fb,
                                           kMaxVideoDurationSec, 1280, 6000, /*max_decode_wall_ms=*/1);
        if (ok || fb || err.find("timeout") == std::string::npos) {
            std::fprintf(stderr, "[FAIL][P1-10B] <32-frame slow AVI bypassed 1ms wall-clock timeout! ok=%d fb=%d err='%s'\n",
                         int(ok), int(fb), err.c_str());
            std::exit(1);
        }
    }

    std::printf("[PASS] P1-10B: whence flags + real LGPL libav AVI (valid, 6005-frame cap, 4097x16 bomb, <32-frame 1ms wall timeout) ALL PASS\n");
}

// ---------------------------------------------------------------------------
// Test P1-6D (Round-2 Bug #3): ResumeParked with host_kv_offload + active prefix_lease_id
// encountering vl_salt_mismatch MUST send SlotPrepare(reset_slot=1) BEFORE releasing lease
// and MUST preserve all visual spans (including already-materialized prefix spans) in cold prefill.
// ---------------------------------------------------------------------------
void test_p1_6_park_salt_mismatch_detach_order() {
    const std::string tok_path = write_mock_tekken("p16d");
    Tokenizer tok(tok_path);
    MiniChatCodec codec;

    PrefixRadixDir rdir;
    PrefixKvLayout rlay = PrefixKvLayout::make(true, true, false, true, false);
    rdir.init(rlay, 64ull << 20, 128, 32, nullptr, nullptr);

    auto prompt1 = make_tokens(600, 41);
    auto prompt2 = prompt1;
    auto tail2 = make_tokens(150, 42);
    prompt2.insert(prompt2.end(), tail2.begin(), tail2.end());  // 750 tokens extending prompt1

    std::array<uint8_t, 32> mat0_sha{};
    mat0_sha.fill(0xD1u);
    std::array<uint8_t, 32> stale1_sha{};
    stale1_sha.fill(0xE1u);
    std::array<uint8_t, 32> actual1_sha{};
    actual1_sha.fill(0xF2u);

    // Seed Radix [0..512) with mat0_sha so Turn 1 gets a live prefix_lease_id and parks it.
    std::vector<VlPrefixSpan> seed_vl = {{16, 32, mat0_sha}};
    auto sp = rdir.prepare_save(prompt1.data(), 512, 0, /*full_40l=*/true, &seed_vl);
    assert(sp.should_save);
    rdir.commit_save(sp, prompt1.data());

    auto mc = std::make_shared<VisionMetaCache>(4ull << 20);
    std::array<uint8_t, 16> ep_pfx{};
    ep_pfx[0] = 5;
    mc->set_epoch("mock-hpu", ep_pfx, "bf16");
    std::array<uint8_t, 32> raw1_sha{};
    raw1_sha.fill(0x66u);
    VisionMetaEntry ent1{};
    ent1.n_tokens = 32;
    ent1.span_sha256 = stale1_sha;
    mc->insert(mc->make_key(raw1_sha.data(), 1024, 0u), ent1);

    auto vcli = std::make_shared<VisionSidecarClient>("", "", 5000, 64);
    vcli->set_meta_cache(mc);
    vcli->set_local_raw_image_encoder_inline(
        [&](const uint8_t*, size_t, int, VisionEncodedSpan& out, std::string& err,
            int&, std::string& ep, bool&) {
            std::vector<uint16_t> dummy(32u * 64u, 0x3C00u);
            assert(vcli->materialize_raw_span(dummy.data(), dummy.size() * 2u, out.shm_path, err));
            out.n_tokens = 32;
            out.n_bytes = dummy.size() * 2u;
            std::memcpy(out.sha256, actual1_sha.data(), 32u);
            ep = "mock-hpu";
            return true;
        });

    std::string mat0_shm1, mat0_shm2, merr;
    std::vector<uint16_t> dummy0(32u * 64u, 0x3C00u);
    assert(vcli->materialize_raw_span(dummy0.data(), dummy0.size() * 2u, mat0_shm1, merr));
    assert(vcli->materialize_raw_span(dummy0.data(), dummy0.size() * 2u, mat0_shm2, merr));

    // host_offload=true so Turn 1 acquires a live Radix prefix_lease_id and parks slot 0!
    VlMockClusterBackend mb(/*dp_groups=*/1, /*slots_per_rank=*/4, /*total_kv_frames=*/128, /*host_offload=*/true);
    ServingEngineConfig cfg;
    cfg.arch_name = "mock-p16d";
    cfg.topology_label = "TP1";
    cfg.profile_name = "interactive";
    cfg.roce_sysfs_dir = "off";
    cfg.max_slots = 4;
    cfg.kv_cap = 8192;
    cfg.frontend.max_conc = 4;
    cfg.frontend.max_queue = 8;
    cfg.frontend.log_requests = false;
    cfg.cluster.enable_cluster_scheduler = true;
    cfg.cluster.world_size = 1;
    cfg.cluster.slots_per_rank = 4;
    cfg.cluster.dummy_slot = 4;
    cfg.cluster.gen_seq_cap = 8192;
    cfg.cluster.eos_id = kEosId;
    cfg.cluster.eot_id = kEosId;
    cfg.cluster.bos_id = 1;
    cfg.cluster.use_spec_drafter = false;
    cfg.cluster.http_batch_prefill = false;
    cfg.cluster.radix_dir = &rdir;
    cfg.cluster.vision_client = vcli;

    ServingEngine eng(mb, tok, codec, nullptr, nullptr, cfg);

    // Turn 1: hits Radix [0..512), completes and parks slot 0 with live prefix_lease_id!
    auto r1 = eng.create_request();
    r1->prompt_ids = prompt1;
    r1->max_tokens = 2;
    r1->t_enqueued = std::chrono::steady_clock::now();
    r1->vl_client = vcli;
    r1->vl_shm_leases.emplace_back("mock-hpu", mat0_shm1);
    RpcVlSpan rs0{};
    rs0.start_pos = 16; rs0.n_tokens = 32; rs0.n_bytes = dummy0.size() * 2u;
    std::memcpy(rs0.sha256, mat0_sha.data(), 32u);
    std::snprintf(rs0.shm_path, sizeof(rs0.shm_path), "%s", mat0_shm1.c_str());
    r1->vl_rpc_spans.push_back(rs0);
    r1->vl_prefix_spans = {{16, 32, mat0_sha}};
    ParkedVlSpan pks0{};
    pks0.start_pos = 16; pks0.n_tokens = 32;
    std::memcpy(pks0.sha256, mat0_sha.data(), 32u);
    r1->vl_parked_spans = {pks0};

    std::string err;
    int st = 0;
    assert(eng.submit_request(r1, err, st) && st == 200);
    assert(wait_req_done(r1, 5000));
    wait_engine_idle(eng, 3000);

    // Reset counters before Turn 2 ResumeParked + vl_salt_mismatch
    {
        std::lock_guard<std::mutex> lk(mb.mu_);
        mb.slot_prepare_reset_calls = 0;
        mb.recorded_pf_vl_starts.clear();
    }

    // Turn 2: resumes parked slot 0 (which owns prefix_lease_id!) and has Image 0 (materialized, pos 16)
    // + Image 1 (deferred stale salt, pos 620) -> triggers vl_salt_mismatch on ResumeParked!
    auto r2 = eng.create_request();
    r2->prompt_ids = prompt2;
    r2->max_tokens = 2;
    r2->t_enqueued = std::chrono::steady_clock::now();
    r2->vl_client = vcli;
    r2->vl_shm_leases.emplace_back("mock-hpu", mat0_shm2);
    FrontendRequest::DeferredVlItem d0;
    d0.start_pos = 16; d0.n_tokens = 32; d0.max_n_token = 1024;
    d0.span_sha256 = mat0_sha; d0.shm_path = mat0_shm2; d0.used_endpoint = "mock-hpu";
    d0.materialized = true;
    FrontendRequest::DeferredVlItem d1;
    d1.start_pos = 620; d1.n_tokens = 32; d1.max_n_token = 1024;
    d1.raw_sha256 = raw1_sha; d1.span_sha256 = stale1_sha;
    d1.raw_bytes = {1, 2, 3, 4}; d1.materialized = false;
    assert(vcli->deferred_raw_budget().try_acquire(d1.raw_bytes.size()));
    r2->vl_deferred_raw_bytes = d1.raw_bytes.size();
    r2->vl_deferred_items.push_back(std::move(d0));
    r2->vl_deferred_items.push_back(std::move(d1));
    r2->vl_prefix_spans = {{16, 32, mat0_sha}, {620, 32, stale1_sha}};
    ParkedVlSpan pks1{};
    pks1.start_pos = 620; pks1.n_tokens = 32;
    std::memcpy(pks1.sha256, stale1_sha.data(), 32u);
    r2->vl_parked_spans = {pks0, pks1};

    assert(eng.submit_request(r2, err, st) && st == 200);
    assert(wait_req_done(r2, 5000));
    wait_engine_idle(eng, 3000);

    int reset_calls = 0;
    std::vector<int32_t> t2_vl_starts;
    {
        std::lock_guard<std::mutex> lk(mb.mu_);
        reset_calls = mb.slot_prepare_reset_calls;
        if (!mb.recorded_pf_vl_starts.empty()) t2_vl_starts = mb.recorded_pf_vl_starts[0];
    }
    const int r2_err = r2->error_http_status.load();

    eng.begin_drain();
    eng.shutdown();
    ::unlink(tok_path.c_str());

    if (r2_err != 0 || reset_calls < 1 || t2_vl_starts.size() != 2u ||
        t2_vl_starts[0] != 16 || t2_vl_starts[1] != 620) {
        std::fprintf(stderr,
                     "[FAIL][P1-6D] ResumeParked+salt_mismatch WAR detach/spans broken! r2_err=%d reset_calls=%d vl_cnt=%zu\n",
                     r2_err, reset_calls, t2_vl_starts.size());
        std::exit(1);
    }
    std::printf("[PASS] P1-6D: ResumeParked + salt_mismatch issued SlotPrepare(reset=1) before lease release & kept BOTH spans {16, 620}\n");
}

// ---------------------------------------------------------------------------
// Test P1-11: BoundedW8A8 BF16 fallback row bounds guard (negative & out-of-bounds throw).
// ---------------------------------------------------------------------------
void test_p1_11_bounded_fallback_bounds() {
    // Valid boundary rows MUST pass without throwing
    validate_bounded_lmhead_fallback_row(0, 48);
    validate_bounded_lmhead_fallback_row(47, 48);
    validate_bounded_lmhead_fallback_row(0, 1);

    auto expect_throw = [](int b, int cap) {
        bool threw = false;
        try {
            validate_bounded_lmhead_fallback_row(b, cap);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        assert(threw);
    };
    expect_throw(-1, 48);
    expect_throw(48, 48);
    expect_throw(49, 48);
    expect_throw(0, 0);
    expect_throw(0, -4);
    expect_throw(std::numeric_limits<int>::max(), 48);
    expect_throw(std::numeric_limits<int>::min(), 48);

    std::printf("[PASS] P1-11: BoundedW8A8 fallback bounds guard accepts [0..cap-1] and throws on all OOB/negative rows\n");
}

}  // namespace

int main(int argc, char** argv) {
    std::string only;
    if (argc == 3 && std::string(argv[1]) == "--case") {
        only = argv[2];
    }
    auto want = [&](const char* name) { return only.empty() || only == name; };

    if (want("p0_1_concurrent")) test_p0_1_concurrent_vl_fail();
    if (want("p0_1_single")) test_p0_1_repeated_single_vl_fail();
    if (want("p0_1_pfx_fb")) test_p0_1_prefix_load_fallback_vl_fail();
    if (want("p0_2")) test_p0_2_vision_max_n_token_clamp();
    if (want("p1_5")) test_p1_5_dp_wave_deferred_vl_gate();
    if (want("p1_6_64cap")) test_p1_6_http_64_span_cap();
    if (want("p1_6_salt")) test_p1_6_mixed_salt_mismatch_and_radix_invalidate();
    if (want("p1_6_salt_mat_prefix")) test_p1_6_salt_mismatch_preserves_prefix_materialized_span();
    if (want("p1_6_park_salt_order")) test_p1_6_park_salt_mismatch_detach_order();
    if (want("p0_2_int64")) test_p0_2_int64_overflow();
    if (want("p1_7")) test_p1_7_oom_requeue_preserves_vl_shm();
    if (want("p1_8")) test_p1_8_sse_cancel_and_ignore_eos();
    if (want("p1_9")) test_p1_9_single_etag_and_seqlock();
    if (want("p1_10")) test_p1_10_libav_guards();
    if (want("p1_10_runtime")) test_p1_10_libav_runtime_avi_and_whence();
    if (want("p1_11")) test_p1_11_bounded_fallback_bounds();

    std::printf("[ALL PASS] test_vision_hotfix_guards (filter='%s')\n", only.empty() ? "all" : only.c_str());
    return 0;
}
