// SPDX-License-Identifier: Apache-2.0
// Layer 2: Model-agnostic unified ServingEngine implementation.
#include "g2m/serving_engine.hpp"
#include "serving_cluster_core.hpp"
#include "g2m/serving_dp_router.hpp"
#include "g2m/serving_supervisor.hpp"
#include "g2m/spec_sampling.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace g2m {
namespace {

// Case-insensitive classification of a backend exception message as a KV-capacity exhaustion
// (paged KV pool / out-of-KV) so the engine can propagate HTTP 503 instead of a silent abort.
bool is_kv_exhausted_error(std::string_view msg) noexcept {
    std::string lower;
    lower.reserve(msg.size());
    for (char c : msg) {
        lower.push_back(char(std::tolower(static_cast<unsigned char>(c))));
    }
    const bool has_kv = (lower.find("kv") != std::string::npos);
    if (has_kv && lower.find("exhaust") != std::string::npos) return true;
    if (lower.find("out of kv") != std::string::npos) return true;
    if (has_kv && lower.find("kv pool") != std::string::npos &&
        lower.find("full") != std::string::npos) {
        return true;
    }
    return false;
}

uint64_t srv_splitmix64(uint64_t& state) noexcept {
    state += 0x9e3779b97f4a7c15ull;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

void fill_vl_spans_from_mm(const MmappedVlSpans* mm,
                           const std::vector<RpcVlSpan>& rpc_spans,
                           size_t slice_start,
                           size_t slice_end,
                           std::vector<BackendVlSpan>& out) {
    out.clear();
    if (!mm) return;
    for (size_t i = 0; i < mm->spans.size(); ++i) {
        const auto& vs = mm->spans[i];
        const size_t s0 = size_t(std::max<int32_t>(0, vs.start_pos));
        const size_t s1 = s0 + size_t(std::max<int32_t>(0, vs.n_tokens));
        if (s1 > slice_start && s0 < slice_end) {
            BackendVlSpan bs{};
            bs.start_pos = vs.start_pos;
            bs.n_tokens = vs.n_tokens;
            bs.bf16_data = vs.bf16_data;
            std::memcpy(bs.sha256, vs.sha256.data(), 32u);
            if (i < rpc_spans.size()) {
                bs.n_bytes = rpc_spans[i].n_bytes;
                std::memcpy(bs.shm_path, rpc_spans[i].shm_path, sizeof(bs.shm_path));
            }
            out.push_back(bs);
        }
    }
}

}  // namespace

int32_t serving_argmax(const float* v, size_t n) {
    if (v == nullptr || n == 0) return 0;
    int32_t best = 0;
    float bv = v[0];
    for (size_t i = 1; i < n; ++i) {
        if (v[i] > bv) {
            bv = v[i];
            best = int32_t(i);
        }
    }
    return best;
}

float serving_log_softmax_prob(const float* logits, size_t n, int32_t tok) {
    if (logits == nullptr || n == 0 || tok < 0 || size_t(tok) >= n) return 0.0f;
    float mx = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < n; ++i) {
        const float v = logits[i];
        if (std::isfinite(v) && v > mx) mx = v;
    }
    if (!std::isfinite(mx)) return 0.0f;
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const float v = logits[i];
        if (std::isfinite(v)) sum += std::exp(double(v - mx));
    }
    if (sum <= 0.0) return 0.0f;
    const float tv = logits[size_t(tok)];
    if (!std::isfinite(tv)) return -1.0e9f;
    return float(double(tv - mx) - std::log(sum));
}

int32_t serving_sample_logits(float* logits, size_t n, const SamplingParams& sp,
                              const std::vector<int32_t>& prompt_ids,
                              const std::vector<int32_t>& gen_ids,
                              uint64_t seed, float* out_lp,
                              const GuidedDecoder* guided,
                              GuidedMaskStats* guided_stats) {
    if (logits == nullptr || n == 0) {
        if (out_lp) *out_lp = 0.0f;
        return 0;
    }

    const bool use_guided = (guided != nullptr && guided->active() && !guided->is_unconstrained());

    // Fast path 1: greedy without penalties under guided grammar verifies the raw argmax against
    // the grammar in O(1) (~0.1-0.5 us) instead of building the 16 KiB allowed-token bitset.
    // An allowed argmax is returned untouched (fast-accept); only a disallowed argmax falls back
    // to the exact masked argmax.
    if (use_guided && sp.temperature <= 1e-4f && !sp.has_penalties()) {
        const bool sparse_mask = guided->is_thinking_specials_only();
        const int32_t raw_best = serving_argmax(logits, n);
        if (guided->is_token_allowed(raw_best)) {
            if (guided_stats && (sparse_mask || out_lp == nullptr)) ++guided_stats->fast_accepts;
            if (out_lp) {
                // `is_thinking_specials_only()` is an O(|specials|) sparse mask (zero 16 KiB build).
                guided->apply_mask_to_logits(logits, n, guided_stats);
                *out_lp = serving_log_softmax_prob(logits, n, raw_best);
            }
            return raw_best;
        }
        const int32_t best = guided->argmax_allowed_logits(logits, n, guided_stats);
        if (out_lp) {
            guided->apply_mask_to_logits(logits, n, guided_stats);
            *out_lp = serving_log_softmax_prob(logits, n, best);
        }
        return best;
    }

    // 1. Repetition / presence / frequency penalties.
    if (sp.has_penalties()) {
        const bool do_rp = std::fabs(sp.repetition_penalty - 1.0f) > 1e-5f;
        const bool do_pf = std::fabs(sp.presence_penalty) > 1e-5f || std::fabs(sp.frequency_penalty) > 1e-5f;
        if (do_rp) {
            std::unordered_set<int32_t> seen;
            seen.reserve(prompt_ids.size() + gen_ids.size() + 1);
            auto apply_rp = [&](int32_t t) {
                if (t < 0 || size_t(t) >= n) return;
                if (!seen.insert(t).second) return;
                float& v = logits[size_t(t)];
                v = (v > 0.0f) ? (v / sp.repetition_penalty) : (v * sp.repetition_penalty);
            };
            for (int32_t t : prompt_ids) apply_rp(t);
            for (int32_t t : gen_ids) apply_rp(t);
        }
        if (do_pf) {
            std::unordered_map<int32_t, int> counts;
            counts.reserve(gen_ids.size() * 2 + 1);
            for (int32_t t : gen_ids) ++counts[t];
            for (const auto& kv : counts) {
                const int32_t t = kv.first;
                if (t < 0 || size_t(t) >= n) continue;
                logits[size_t(t)] -= sp.frequency_penalty * float(kv.second) + sp.presence_penalty;
            }
        }
    }

    // 2. Optional Guided JSON / Grammar mask (or zero-bitset stochastic fast candidate collection).
    std::vector<std::pair<float, int32_t>> fast_probs;
    double fast_sum = 0.0;
    bool have_fast_probs = false;
    if (use_guided) {
        if (guided->is_thinking_specials_only()) {
            // `[THINK]` with structured output required: only specials/stop/empty tokens are
            // disallowed, so the O(|specials|) sparse mask replaces the 16 KiB bitset build.
            guided->apply_mask_to_logits(logits, n, guided_stats);
            if (guided_stats) ++guided_stats->fast_accepts;
        } else if (sp.temperature > 1e-4f && !sp.has_penalties() && out_lp == nullptr &&
                   (sp.min_p <= 0.0f || sp.min_p >= 1.0e-6f)) {
            const GuidedSampleFilterResult fres = guided->try_collect_sampling_candidates(
                logits, n, sp.temperature, sp.top_p, fast_probs, fast_sum, guided_stats);
            if (fres == GuidedSampleFilterResult::FastCandidatesReady) {
                have_fast_probs = true;
            } else if (fres == GuidedSampleFilterResult::NeedFullMask) {
                guided->apply_mask_to_logits(logits, n, guided_stats);
            }
        } else {
            guided->apply_mask_to_logits(logits, n, guided_stats);
        }
    }

    // 3. Greedy fast path.
    if (sp.temperature <= 1e-4f) {
        const int32_t best = serving_argmax(logits, n);
        if (out_lp) *out_lp = serving_log_softmax_prob(logits, n, best);
        return best;
    }

    // 3b. Guided stochastic fast path: `try_collect_sampling_candidates` already produced the exact
    // allowed-token top-support probabilities without building the 16 KiB bitset.
    if (have_fast_probs) {
        double sum = 0.0;
        size_t keep = 0;
        finish_filtered_dist(fast_probs, fast_sum, sp.top_k, sp.top_p, sum, keep, sp.min_p);
        if (keep == 0u || sum <= 0.0) {
            const int32_t best = serving_argmax(logits, n);
            if (out_lp) *out_lp = serving_log_softmax_prob(logits, n, best);
            return best;
        }
        uint64_t rng = seed;
        const double u = double(srv_splitmix64(rng) >> 11) * (1.0 / 9007199254740992.0);
        double target = u * sum;
        int32_t picked = fast_probs[0].second;
        for (size_t i = 0; i < keep; ++i) {
            picked = fast_probs[i].second;
            target -= double(fast_probs[i].first);
            if (target <= 0.0) break;
        }
        if (out_lp) *out_lp = serving_log_softmax_prob(logits, n, picked);
        return picked;
    }

    // 4. NC-4 exact two-pass sampling (`penalties -> T -> min_p -> top_k -> top_p`, FLOOR=1e-5 + Pick::Unsure retry).
    uint64_t rng = seed;
    const double u = double(srv_splitmix64(rng) >> 11) * (1.0 / 9007199254740992.0);
    thread_local std::vector<std::pair<float, int32_t>> tls_sample_cands;
    const int32_t picked = ExactTwoPassSampler::sample(
        logits, n, sp.temperature, sp.min_p, sp.top_k, sp.top_p, u, tls_sample_cands);
    if (out_lp) *out_lp = serving_log_softmax_prob(logits, n, picked);
    return picked;
}

ServingEngine::ServingEngine(ModelBackend& backend,
                             const Tokenizer& tok,
                             const ChatCodec& codec,
                             std::shared_ptr<VisionPipeline> vision,
                             const GuidedVocabIndex* guided_vocab,
                             const ServingEngineConfig& cfg)
    : backend_(backend),
      tok_(tok),
      codec_(codec),
      vision_(std::move(vision)),
      guided_vocab_(guided_vocab),
      cfg_(cfg) {
    if (vision_) {
        vision_client_ = vision_->client();
    }
    if (!vision_client_ && cfg_.cluster.vision_client) {
        vision_client_ = cfg_.cluster.vision_client;
    }
    if (!vision_client_) {
        vision_client_ = std::make_shared<VisionSidecarClient>(
            std::string{}, std::string{}, 5000, codec_.vision_hidden_dim());
    }
    if (!cfg_.flight_recorder_path.empty()) {
        flight_recorder_.configure(FlightRecorderConfig{true, cfg_.flight_recorder_path});
    }
    cfg_.tp_size = std::max(1, cfg_.tp_size);
    cfg_.max_slots = std::max(1, cfg_.max_slots);
    cfg_.kv_cap = std::max(1, cfg_.kv_cap);
    cfg_.prefill_share_pct = std::clamp(cfg_.prefill_share_pct, 0, 95);
    cfg_.frontend.guided_decoding_enabled = (guided_vocab_ != nullptr && guided_vocab_->ready());
    if (cfg_.cluster.enable_cluster_scheduler && backend_.supports_cluster_frames()) {
        cluster_rt_ = std::make_unique<ClusterServingRuntime>(
            backend_, tok_, codec_, guided_vocab_, cfg_, counters_, flight_recorder_);
        return;
    }
    spec_hyst_.reset();
    spec_hyst_.max_mtp_batch = SpecBatchHysteresis::kMaxMtpBatch;
    spec_hyst_.configure_for_tp(cfg_.tp_size);
    if (cfg_.code_pool_soft_bytes > 0u && cfg_.code_pool_hard_bytes > 0u) {
        code_pool_hyst_ = CodePoolHysteresis::with_watermarks(cfg_.code_pool_soft_bytes,
                                                             cfg_.code_pool_hard_bytes);
    }
    if (!cfg_.roce_sysfs_dir.empty() && cfg_.roce_sysfs_dir != "off") {
        roce_monitor_ = std::make_unique<RoceHealthMonitor>(
            cfg_.roce_sysfs_dir, RoceHealthMonitor::kDefaultRefreshIntervalMs, cfg_.roce_modules);
        roce_monitor_->start_background();
    }
    slots_.resize(size_t(cfg_.max_slots));
    sched_thread_ = std::thread([this]() { sched_loop(); });
}

ServingEngine::~ServingEngine() {
    shutdown();
}

bool ServingEngine::validate_guided_spec(const std::string& wire_spec, std::string& err_msg) {
    if (!guided_vocab_ || !guided_vocab_->ready()) {
        err_msg = "guided decoding is not enabled on this server";
        return false;
    }
    CompiledGuidedGrammar check;
    return grammar_cache_.get_or_compile(wire_spec, *guided_vocab_, check, err_msg);
}

bool ServingEngine::has_active_work() const {
    if (cluster_rt_) return cluster_rt_->has_active_work();
    return counters_.active_gauge.load(std::memory_order_relaxed) > 0 ||
           counters_.pending_gauge.load(std::memory_order_relaxed) > 0;
}

std::shared_ptr<FrontendRequest> ServingEngine::create_request() const {
    if (cluster_rt_) return cluster_rt_->create_request();
    return std::make_shared<FrontendRequest>();
}

bool ServingEngine::submit_request(std::shared_ptr<FrontendRequest> req, std::string& err_msg, int& http_status) {
    if (cluster_rt_) return cluster_rt_->submit_request(std::move(req), err_msg, http_status);
    if (draining_.load(std::memory_order_acquire) || stop_sched_.load(std::memory_order_acquire)) {
        err_msg = "Server is shutting down";
        http_status = 503;
        return false;
    }
    if (req->prompt_ids.empty() || req->prompt_ids.size() >= size_t(cfg_.kv_cap)) {
        err_msg = "prompt length (" + std::to_string(req->prompt_ids.size()) +
                  ") is out of range for kv_cap (" + std::to_string(cfg_.kv_cap) + ")";
        http_status = 400;
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(q_mu_);
        if (draining_.load(std::memory_order_acquire) || stop_sched_.load(std::memory_order_acquire)) {
            err_msg = "Server is shutting down";
            http_status = 503;
            return false;
        }
        prune_cancelled_pending_locked();
        if (counters_.active_gauge.load(std::memory_order_acquire) == 0 && pending_q_.empty() &&
            !backend_.can_admit_slot_tokens(std::min<size_t>(size_t(cfg_.kv_cap),
                                                             req->prompt_ids.size() + 1u))) {
            err_msg = "KV cache capacity temporarily exhausted";
            http_status = 503;
            return false;
        }
        if (cfg_.frontend.max_queue > 0 && int(pending_q_.size()) >= cfg_.frontend.max_queue) {
            counters_.req_rejected_429.fetch_add(1, std::memory_order_relaxed);
            err_msg = "server queue full (" + std::to_string(pending_q_.size()) + "/" +
                      std::to_string(cfg_.frontend.max_queue) + ")";
            http_status = 429;
            return false;
        }
        const uint64_t rid = counters_.req_counter.fetch_add(1, std::memory_order_relaxed) + 1;
        req->id = rid;
        req->rng_state ^= (rid * 0x9e3779b97f4a7c15ull);
        pending_q_.push_back(std::move(req));
        counters_.pending_gauge.fetch_add(1, std::memory_order_relaxed);
        counters_.note_work_active(steady_now_ns());
    }
    q_cv_.notify_one();
    http_status = 200;
    return true;
}

ModelsMetadata ServingEngine::models_metadata() const {
    if (cluster_rt_) return cluster_rt_->models_metadata();
    const PrefixCacheTelemetry pcs = backend_.prefix_cache_telemetry();
    const ModelCapabilities caps = backend_.capabilities();
    ModelsMetadata m;
    m.served_name = cfg_.frontend.served_name;
    m.ckpt_dir = cfg_.frontend.ckpt_dir;
    m.max_seq_len = cfg_.frontend.max_seq_len;
    m.default_max_tokens = cfg_.frontend.default_max_tokens;
    m.supports_vision = (vision_ != nullptr && vision_->hpu_enabled()) ||
                        (vision_client_ != nullptr && vision_client_->enabled());
    m.supports_video = false;
    m.supports_reasoning = (codec_.think_end_token_id() >= 0);
    m.thinking_levels = {};
    m.supports_prompt_caching = pcs.enabled || caps.supports_nvme_prefix_l2;
    m.supports_function_calling = true;
    m.supports_prompt_logprobs = supports_prompt_logprobs();
    m.spec_decoding = caps.supports_speculative_decode || (backend_.spec_depth() > 0);
    m.default_temperature = cfg_.frontend.default_temperature;
    m.default_top_p = cfg_.frontend.default_top_p;
    return m;
}

void ServingEngine::populate_health(ojson& j) const {
    if (cluster_rt_) {
        cluster_rt_->populate_health(j);
        return;
    }
    const HbmBudgetSnapshot hb = backend_.hbm_budget_snapshot();
    const ModelCapabilities& caps = backend_.capabilities();
    const PrefixCacheTelemetry pcs = backend_.prefix_cache_telemetry();
    const uint64_t cp_cap_eff =
        (hb.code_pool_cap_bytes > 0u) ? hb.code_pool_cap_bytes : cfg_.code_pool_hard_bytes;
    const uint64_t spec_steps = spec_steps_total_.load(std::memory_order_relaxed);
    const uint64_t spec_drafted = spec_drafted_total_.load(std::memory_order_relaxed);
    const uint64_t spec_accepted = spec_accepted_total_.load(std::memory_order_relaxed);
    const bool spec_on = (caps.supports_speculative_decode || backend_.spec_depth() > 0);
    const int sdepth = backend_.spec_depth();

    j["status"] = "ok";
    j["arch"] = cfg_.arch_name;
    j["comm_backend"] = backend_.comm_backend_name();
    j["world_size"] = cfg_.dp_size * cfg_.tp_size;
    j["topology"] = cfg_.topology_label;
    j["profile"] = cfg_.profile_name;
    j["dp_size"] = cfg_.dp_size;
    j["tp_size"] = cfg_.tp_size;
    j["max_seq_len"] = cfg_.kv_cap;
    j["max_concurrency"] = cfg_.max_slots;
    j["active_requests"] = counters_.active_gauge.load(std::memory_order_relaxed);
    j["pending_requests"] = counters_.pending_gauge.load(std::memory_order_relaxed);
    j["prefilling_requests"] = prefilling_requests_gauge_.load(std::memory_order_relaxed);
    j["active_prefill_tokens_done"] = active_prefill_tokens_done_gauge_.load(std::memory_order_relaxed);
    j["active_prefill_tokens_total"] = active_prefill_tokens_total_gauge_.load(std::memory_order_relaxed);
    j["total_requests"] = counters_.req_counter.load(std::memory_order_relaxed);
    j["total_gen_tokens"] = gen_tokens_total_.load(std::memory_order_relaxed);
    j["total_decode_steps"] = decode_steps_total_.load(std::memory_order_relaxed);
    j["guided_decoding"] = cfg_.frontend.guided_decoding_enabled;
    j["mtp_enabled"] = spec_on;
    j["mtp_depth"] = uint32_t(sdepth);
    j["mtp_steps"] = spec_steps;
    j["mtp_drafted"] = spec_drafted;
    j["mtp_accepted"] = spec_accepted;
    j["mtp_mean_accept"] =
        (spec_steps > 0) ? (double(spec_accepted + spec_steps) / double(spec_steps)) : 1.0;
    j["hbm_weights_mib"] = double(hb.weights_bytes) / double(1ull << 20);
    j["hbm_kv_mib"] = double(hb.kv_fix_bytes) / double(1ull << 20);
    j["hbm_free_mib"] = double(hb.synapse_free_bytes) / double(1ull << 20);
    j["kv_pool_pages_used"] = hb.kv_pages_used;
    j["kv_pool_pages_total"] = hb.kv_pages_total;
    j["kv_pool_block_tokens"] = 256u;
    j["code_pool_used_mib"] = double(hb.code_pool_used_bytes) / double(1ull << 20);
    j["code_pool_cap_mib"] = double(hb.code_pool_cap_bytes) / double(1ull << 20);
    j["code_pool_evictions"] = hb.code_pool_evictions;
    j["code_pool_used_bytes"] = hb.code_pool_used_bytes;
    j["code_pool_cap_bytes"] = cp_cap_eff;
    j["code_pool_soft_mib"] = double(cfg_.code_pool_soft_bytes) / double(1ull << 20);
    j["code_pool_hard_mib"] = double(cfg_.code_pool_hard_bytes) / double(1ull << 20);
    j["kv_pages_used"] = hb.kv_pages_used;
    j["kv_pages_total"] = hb.kv_pages_total;
    j["guided_steps_total"] = guided_steps_total_.load(std::memory_order_relaxed);
    j["guided_fast_accepts_total"] = guided_fast_accepts_total_.load(std::memory_order_relaxed);
    j["slot_release_errors"] = release_slot_errors_total_.load(std::memory_order_relaxed);
    j["model"] = cfg_.frontend.served_name;
    j["auth_enabled"] = !cfg_.frontend.api_key.empty();
    j["max_queue"] = cfg_.frontend.max_queue;
    j["default_max_tokens"] = cfg_.frontend.default_max_tokens;
    j["keepalive_sec"] = cfg_.frontend.keepalive_sec;
    j["draining"] = draining_.load(std::memory_order_acquire);
    j["vision_enabled"] = vision_client_->enabled();
    j["vision_backend"] = vision_ ? vision_->backend_name() : "none";
    j["vision_endpoint"] = vision_client_->primary_endpoint();
    j["vision_fallback_endpoint"] = vision_client_->fallback_endpoint();
    j["vision_requests"] = vision_client_->request_count();
    j["vision_failovers"] = vision_client_->failover_count();
    j["vision_hpu_encodes"] = vision_ ? vision_->encode_count() : 0ull;
    j["vision_cache_hits"] = vision_ ? vision_->cache_hits() : 0ull;
    j["vision_cache_misses"] = vision_ ? vision_->cache_misses() : 0ull;
    j["prefix_cache_enabled"] = pcs.enabled;
    j["prefix_cache_hits"] = pcs.hits;
    j["prefix_cache_misses"] = pcs.misses;
    j["prefix_cache_cached_tokens_total"] = pcs.cached_tokens_total;
    j["prefix_cache_used_mib"] = double(pcs.used_bytes) / double(1ull << 20);
    j["prefix_cache_budget_mib"] = double(pcs.budget_bytes) / double(1ull << 20);
    j["prefix_cache_blocks"] = pcs.blocks;
    j["prefix_cache_ckpts"] = pcs.ckpts;
    j["prefix_disk_hits"] = pcs.disk_hits;
    j["prefix_disk_writes"] = pcs.disk_writes;
    j["prefix_disk_corrupt_rejects"] = pcs.disk_corrupt_rejects;
    {
        ojson hbj;
        hbj["weights_bytes"] = hb.weights_bytes;
        hbj["kv_fix_bytes"] = hb.kv_fix_bytes;
        hbj["synapse_free_bytes"] = hb.synapse_free_bytes;
        hbj["code_pool_used_bytes"] = hb.code_pool_used_bytes;
        hbj["code_pool_cap_bytes"] = cp_cap_eff;
        hbj["code_pool_evictions"] = hb.code_pool_evictions;
        j["hbm_breakdown"] = std::move(hbj);
    }
    const RoceHealthSnapshot roce = roce_monitor_ ? roce_monitor_->snapshot() : RoceHealthSnapshot{};
    {
        ojson rj;
        rj["available"] = roce.available;
        rj["devices_scanned"] = roce.devices_scanned;
        rj["ports_scanned"] = roce.ports_scanned;
        rj["unmapped_devices_skipped"] = roce.unmapped_devices_skipped;
        {
            ojson sm_arr = ojson::array();
            for (int m : roce.scoped_modules) sm_arr.push_back(m);
            rj["scoped_modules"] = std::move(sm_arr);
            ojson dev_arr = ojson::array();
            for (const auto& d : roce.devices) {
                ojson dj;
                dj["name"] = d.name;
                dj["module_id"] = d.module_id;
                dj["bdf"] = d.bdf;
                dj["ports_scanned"] = d.ports_scanned;
                dev_arr.push_back(std::move(dj));
            }
            rj["devices"] = std::move(dev_arr);
        }
        rj["baseline_uncorrectable"] = roce.baseline_uncorrectable;
        rj["current_uncorrectable"] = roce.current_uncorrectable;
        rj["roce_uncorrectable_delta"] = roce.uncorrectable_delta;
        rj["baseline_corrected"] = roce.baseline_corrected;
        rj["current_corrected"] = roce.current_corrected;
        rj["roce_corrected_delta"] = roce.corrected_delta;
        rj["baseline_link_toggles"] = roce.baseline_link_toggles;
        rj["current_link_toggles"] = roce.current_link_toggles;
        rj["roce_link_toggles_delta"] = roce.link_toggles_delta;
        rj["roce_degraded"] = roce.degraded;
        rj["last_refresh_unix_ms"] = roce.last_refresh_unix_ms;
        {
            ojson pd_arr = ojson::array();
            for (const auto& pd : roce.port_deltas) {
                ojson pj;
                pj["id"] = pd.id;
                pj["device"] = pd.device;
                pj["module_id"] = pd.module_id;
                pj["port"] = pd.port;
                pj["uncorrectable_delta"] = pd.uncorrectable_delta;
                pj["corrected_delta"] = pd.corrected_delta;
                pj["link_toggles_delta"] = pd.link_toggles_delta;
                pd_arr.push_back(std::move(pj));
            }
            rj["port_deltas"] = std::move(pd_arr);
        }
        j["roce"] = std::move(rj);
        j["roce_uncorrectable_delta"] = roce.uncorrectable_delta;
        j["roce_link_toggles_delta"] = roce.link_toggles_delta;
        j["roce_degraded"] = roce.degraded;
    }
    {
        const SlowPathAlertEval sp_eval = evaluate_engine_slowpath(hb, roce);
        j["slowpath_degraded"] = sp_eval.degraded;
        ojson sp_arr = ojson::array();
        for (const auto& a : sp_eval.alerts) sp_arr.push_back(a);
        j["slowpath_alerts"] = std::move(sp_arr);
    }
    backend_.populate_backend_health(j);
}

// Layer-2 slow-path degradation evaluation shared by /health, /metrics and DP replica stats.
SlowPathAlertEval ServingEngine::evaluate_engine_slowpath(const HbmBudgetSnapshot& hb,
                                                         const RoceHealthSnapshot& roce) const {
    SlowPathHealthInputs spi{};
    spi.guided_enabled = cfg_.frontend.guided_decoding_enabled;
    spi.guided_steps_total = guided_steps_total_.load(std::memory_order_relaxed);
    spi.guided_fast_accepts_total = guided_fast_accepts_total_.load(std::memory_order_relaxed);
    spi.code_pool_used_bytes = hb.code_pool_used_bytes;
    spi.code_pool_cap_bytes =
        (hb.code_pool_cap_bytes > 0u) ? hb.code_pool_cap_bytes : cfg_.code_pool_hard_bytes;
    spi.code_pool_evictions = hb.code_pool_evictions;
    spi.roce_degraded = roce.degraded;
    spi.roce_uncorrectable_delta = roce.uncorrectable_delta;
    spi.roce_link_toggles_delta = roce.link_toggles_delta;
    SlowPathAlertThresholds thr{};
    thr.code_pool_warn_ratio = (cfg_.code_pool_soft_bytes > 0u && cfg_.code_pool_hard_bytes > 0u)
                                   ? code_pool_hyst_.warn_ratio()
                                   : 0.90;
    SlowPathAlertEval eval = evaluate_slowpath_alerts(spi, SlowPathAlertLabels{}, thr);
    if (release_slot_errors_total_.load(std::memory_order_relaxed) > 0u) {
        eval.alerts.emplace_back("slot_release_error");
        eval.degraded = true;
    }
    return eval;
}

bool ServingEngine::slot_guided_fast_eligible(const ActiveSlot& a) noexcept {
    // Fast-eligible guided states need no full 16 KiB logit mask: unconstrained free text, or
    // `[THINK]` specials-only with structured output required (O(|specials|) sparse mask).
    return !a.guided_active || a.guided.is_unconstrained() || a.guided.is_thinking_specials_only();
}

// Guided-step accounting entry point: `fast_accept_delta` carries the `guided_stats_.fast_accepts`
// increments observed while sampling this token; when it is zero, `fast_accept` marks tokens that
// were accepted without a full 16 KiB mask (unconstrained free text, or a grammar-allowed emit
// during `[THINK]` specials-only).
void ServingEngine::note_guided_token_sampled(bool fast_accept,
                                             uint64_t fast_accept_delta) noexcept {
    guided_steps_total_.fetch_add(1, std::memory_order_relaxed);
    if (fast_accept_delta > 0u) {
        guided_fast_accepts_total_.fetch_add(fast_accept_delta, std::memory_order_relaxed);
    } else if (fast_accept) {
        guided_fast_accepts_total_.fetch_add(1, std::memory_order_relaxed);
    }
}

void ServingEngine::append_prometheus_metrics(std::string& out) const {
    if (cluster_rt_) {
        cluster_rt_->append_prometheus_metrics(out);
        return;
    }
    const HbmBudgetSnapshot hb = backend_.hbm_budget_snapshot();
    const ModelCapabilities& caps = backend_.capabilities();
    const PrefixCacheTelemetry pcs = backend_.prefix_cache_telemetry();
    const uint64_t spec_steps = spec_steps_total_.load(std::memory_order_relaxed);
    const uint64_t spec_drafted = spec_drafted_total_.load(std::memory_order_relaxed);
    const uint64_t spec_accepted = spec_accepted_total_.load(std::memory_order_relaxed);
    const uint64_t spec_emitted = spec_emitted_tokens_total_.load(std::memory_order_relaxed);
    const bool spec_on = (caps.supports_speculative_decode || backend_.spec_depth() > 0);

    PrometheusTextWriter pw(out);
    pw.add_u64("g2m_active_requests", "Currently active requests.", "gauge",
               uint64_t(std::max(0, counters_.active_gauge.load(std::memory_order_relaxed))));
    pw.add_u64("g2m_pending_requests", "Currently queued pending requests.", "gauge",
               uint64_t(std::max(0, counters_.pending_gauge.load(std::memory_order_relaxed))));
    pw.add_u64("g2m_prefilling_requests", "Currently active requests in prefill phase.", "gauge",
               uint64_t(std::max(0, prefilling_requests_gauge_.load(std::memory_order_relaxed))));
    pw.add_u64("g2m_active_prefill_tokens_done", "Completed prompt tokens across active prefilling requests.", "gauge",
               uint64_t(std::max(0, active_prefill_tokens_done_gauge_.load(std::memory_order_relaxed))));
    pw.add_u64("g2m_active_prefill_tokens_total", "Total prompt tokens across active prefilling requests.", "gauge",
               uint64_t(std::max(0, active_prefill_tokens_total_gauge_.load(std::memory_order_relaxed))));
    pw.add_u64("g2m_requests_total", "Total accepted requests.", "counter",
               counters_.req_counter.load(std::memory_order_relaxed));
    pw.add_u64("g2m_requests_rejected_total", "Total rejected requests (HTTP 429).", "counter",
               counters_.req_rejected_429.load(std::memory_order_relaxed));
    pw.add_u64("g2m_generated_tokens_total", "Total generated output tokens.", "counter",
               gen_tokens_total_.load(std::memory_order_relaxed));
    pw.add_u64("g2m_decode_steps_total", "Total batched decode steps executed.", "counter",
               decode_steps_total_.load(std::memory_order_relaxed));
    pw.add_u64("g2m_mtp_enabled", "Whether speculative decoding is enabled (1) or disabled (0).", "gauge",
               spec_on ? 1ull : 0ull);
    pw.add_u64("g2m_mtp_depth", "Configured speculative draft depth.", "gauge",
               uint64_t(std::max(0, backend_.spec_depth())));
    pw.add_u64("g2m_mtp_steps_total", "Total speculative decode steps executed.", "counter", spec_steps);
    pw.add_u64("g2m_mtp_drafted_total", "Total draft tokens proposed.", "counter", spec_drafted);
    pw.add_u64("g2m_mtp_accepted_total", "Total bonus draft tokens accepted.", "counter", spec_accepted);
    pw.add_u64("g2m_mtp_emitted_tokens_total", "Total verified tokens emitted.", "counter", spec_emitted);
    pw.add_u64("g2m_hbm_weights_bytes", "HBM bytes occupied by model weights.", "gauge", hb.weights_bytes);
    pw.add_u64("g2m_hbm_kv_bytes", "HBM bytes occupied by per-slot KV/state.", "gauge", hb.kv_fix_bytes);
    pw.add_u64("g2m_hbm_free_bytes", "Free HBM bytes reported by the device.", "gauge", hb.synapse_free_bytes);
    pw.add_u64("g2m_code_pool_used_bytes", "HBM bytes occupied by the TPC code pool.", "gauge",
               hb.code_pool_used_bytes);
    pw.add_u64("g2m_code_pool_cap_bytes", "Effective TPC code pool hard cap in bytes.", "gauge",
               (hb.code_pool_cap_bytes > 0u) ? hb.code_pool_cap_bytes : cfg_.code_pool_hard_bytes);
    pw.add_u64("g2m_code_pool_evictions_total", "Total TPC code pool eviction events.", "counter",
               hb.code_pool_evictions);
    pw.add_u64("g2m_kv_pages_used", "Paged KV pool pages currently in use.", "gauge", hb.kv_pages_used);
    pw.add_u64("g2m_kv_pages_total", "Paged KV pool total pages.", "gauge", hb.kv_pages_total);
    pw.add_u64("g2m_guided_steps_total", "Total guided-decoding token sampling steps executed.", "counter",
               guided_steps_total_.load(std::memory_order_relaxed));
    pw.add_u64("g2m_guided_fast_accepts_total", "Total guided-decoding steps accepted without logit masking.",
               "counter", guided_fast_accepts_total_.load(std::memory_order_relaxed));
    pw.add_u64("g2m_slot_release_errors_total", "Total backend release_slot exceptions swallowed by finish_slot.",
               "counter", release_slot_errors_total_.load(std::memory_order_relaxed));
    pw.add_u64("g2m_vision_requests_total", "Total vision sidecar encode requests issued.", "counter",
               vision_client_->request_count());
    pw.add_u64("g2m_vision_failovers_total", "Total vision sidecar failovers.", "counter",
               vision_client_->failover_count());
    pw.add_u64("g2m_vision_hpu_encodes_total", "Total in-process HPU vision encodes executed.", "counter",
               vision_ ? vision_->encode_count() : 0ull);
    pw.add_u64("g2m_vision_cache_hits_total", "Total in-process HPU vision LRU cache hits.", "counter",
               vision_ ? vision_->cache_hits() : 0ull);
    pw.add_u64("g2m_vision_cache_misses_total", "Total in-process HPU vision LRU cache misses.", "counter",
               vision_ ? vision_->cache_misses() : 0ull);
    pw.add_u64("g2m_prefix_cache_enabled", "Whether prefix cache is enabled.", "gauge",
               pcs.enabled ? 1ull : 0ull);
    pw.add_u64("g2m_prefix_cache_hits_total", "Total prefix cache hits.", "counter", pcs.hits);
    pw.add_u64("g2m_prefix_cache_misses_total", "Total prefix cache misses.", "counter", pcs.misses);
    pw.add_u64("g2m_prefix_cache_cached_tokens_total", "Total prompt tokens served from prefix cache.", "counter",
               pcs.cached_tokens_total);
    pw.add_u64("g2m_prefix_cache_used_bytes", "Host RAM bytes used by prefix cache on rank 0.", "gauge",
               pcs.used_bytes);
    pw.add_u64("g2m_prefix_disk_hits_total", "Total NVMe L2 prefix cache disk hits.", "counter", pcs.disk_hits);
    pw.add_u64("g2m_prefix_disk_writes_total", "Total NVMe L2 prefix cache writes.", "counter", pcs.disk_writes);
    pw.add_u64("g2m_prefix_disk_corrupt_rejects_total", "Total NVMe L2 corrupt rejects.", "counter",
               pcs.disk_corrupt_rejects);
    const RoceHealthSnapshot roce = roce_monitor_ ? roce_monitor_->snapshot() : RoceHealthSnapshot{};
    pw.add_u64("g2m_roce_degraded", "Whether the RoCE/HBL NIC fabric is degraded (1) or healthy (0).", "gauge",
               roce.degraded ? 1ull : 0ull);
    pw.add_u64("g2m_roce_uncorrectable_delta", "RoCE uncorrectable hw_counter delta since baseline.", "gauge",
               roce.uncorrectable_delta);
    {
        const SlowPathAlertEval sp_eval = evaluate_engine_slowpath(hb, roce);
        pw.add_u64("g2m_slowpath_degraded", "Whether any Layer-2 slow-path degradation alert is active.", "gauge",
                   sp_eval.degraded ? 1ull : 0ull);
        const auto alert_names = slowpath_alert_names();
        out += "# TYPE g2m_slowpath_alert gauge\n";
        for (size_t k = 0; k < kSlowPathAlertCount; ++k) {
            out += "g2m_slowpath_alert{alert=\"";
            out += alert_names[k];
            out += "\"} ";
            out += sp_eval.flags[k] ? "1\n" : "0\n";
        }
        out += "g2m_slowpath_alert{alert=\"slot_release_error\"} ";
        out += (release_slot_errors_total_.load(std::memory_order_relaxed) > 0u) ? "1\n" : "0\n";
    }
    backend_.append_backend_metrics(out);
}

void ServingEngine::export_dp_stats(DpReplicaStats& out) const {
    const HbmBudgetSnapshot hb = backend_.hbm_budget_snapshot();
    const ModelCapabilities& caps = backend_.capabilities();
    const PrefixCacheTelemetry pcs = backend_.prefix_cache_telemetry();
    out.active_reqs.store(counters_.active_gauge.load(std::memory_order_relaxed), std::memory_order_relaxed);
    out.pending_reqs.store(counters_.pending_gauge.load(std::memory_order_relaxed), std::memory_order_relaxed);
    out.prefilling_reqs.store(prefilling_requests_gauge_.load(std::memory_order_relaxed), std::memory_order_relaxed);
    out.active_prefill_tokens_done.store(
        uint64_t(std::max(0, active_prefill_tokens_done_gauge_.load(std::memory_order_relaxed))),
        std::memory_order_relaxed);
    out.active_prefill_tokens_total.store(
        uint64_t(std::max(0, active_prefill_tokens_total_gauge_.load(std::memory_order_relaxed))),
        std::memory_order_relaxed);
    out.total_reqs.store(counters_.req_counter.load(std::memory_order_relaxed), std::memory_order_relaxed);
    out.gen_tokens.store(gen_tokens_total_.load(std::memory_order_relaxed), std::memory_order_relaxed);
    out.decode_steps.store(decode_steps_total_.load(std::memory_order_relaxed), std::memory_order_relaxed);
    out.spec_enabled.store((caps.supports_speculative_decode || backend_.spec_depth() > 0) ? 1u : 0u,
                           std::memory_order_relaxed);
    out.spec_depth.store(uint32_t(std::max(0, backend_.spec_depth())), std::memory_order_relaxed);
    out.spec_steps.store(spec_steps_total_.load(std::memory_order_relaxed), std::memory_order_relaxed);
    out.spec_drafted.store(spec_drafted_total_.load(std::memory_order_relaxed), std::memory_order_relaxed);
    out.spec_accepted.store(spec_accepted_total_.load(std::memory_order_relaxed), std::memory_order_relaxed);
    out.spec_emitted.store(spec_emitted_tokens_total_.load(std::memory_order_relaxed), std::memory_order_relaxed);
    out.hbm_weights_bytes.store(hb.weights_bytes, std::memory_order_relaxed);
    out.hbm_kv_bytes.store(hb.kv_fix_bytes, std::memory_order_relaxed);
    out.hbm_free_bytes.store(hb.synapse_free_bytes, std::memory_order_relaxed);
    out.kv_pages_used.store(hb.kv_pages_used, std::memory_order_relaxed);
    out.kv_pages_total.store(hb.kv_pages_total, std::memory_order_relaxed);
    out.code_pool_bytes.store(hb.code_pool_used_bytes, std::memory_order_relaxed);
    out.code_pool_cap_bytes.store(hb.code_pool_cap_bytes, std::memory_order_relaxed);
    out.code_pool_evictions.store(hb.code_pool_evictions, std::memory_order_relaxed);
    out.prefix_cache_enabled.store(pcs.enabled ? 1u : 0u, std::memory_order_relaxed);
    out.pc_used_bytes.store(pcs.used_bytes, std::memory_order_relaxed);
    out.pc_budget_bytes.store(pcs.budget_bytes, std::memory_order_relaxed);
    out.pc_blocks.store(pcs.blocks, std::memory_order_relaxed);
    out.pc_ckpts.store(pcs.ckpts, std::memory_order_relaxed);
    out.pc_hits.store(pcs.hits, std::memory_order_relaxed);
    out.pc_misses.store(pcs.misses, std::memory_order_relaxed);
    out.pc_cached_tokens.store(pcs.cached_tokens_total, std::memory_order_relaxed);
    out.pc_disk_hits.store(pcs.disk_hits, std::memory_order_relaxed);
    out.pc_disk_writes.store(pcs.disk_writes, std::memory_order_relaxed);
    out.pc_disk_corrupt.store(pcs.disk_corrupt_rejects, std::memory_order_relaxed);
    out.vis_hpu_encodes.store(vision_ ? vision_->encode_count() : 0ull, std::memory_order_relaxed);
    out.vis_cache_hits.store(vision_ ? vision_->cache_hits() : 0ull, std::memory_order_relaxed);
    out.vis_cache_misses.store(vision_ ? vision_->cache_misses() : 0ull, std::memory_order_relaxed);
    const uint64_t slot_rel_errs = release_slot_errors_total_.load(std::memory_order_relaxed);
    out.guided_steps_total.store(guided_steps_total_.load(std::memory_order_relaxed),
                                 std::memory_order_relaxed);
    out.guided_fast_accepts_total.store(guided_fast_accepts_total_.load(std::memory_order_relaxed),
                                        std::memory_order_relaxed);
    out.slot_release_errors.store(slot_rel_errs, std::memory_order_relaxed);
    const RoceHealthSnapshot roce = roce_monitor_ ? roce_monitor_->snapshot() : RoceHealthSnapshot{};
    const SlowPathAlertEval sp_eval = evaluate_engine_slowpath(hb, roce);
    out.slowpath_degraded.store(sp_eval.degraded ? 1u : 0u, std::memory_order_relaxed);
    uint32_t sp_mask = 0u;
    for (size_t k = 0; k < kSlowPathAlertCount; ++k) {
        if (sp_eval.flags[k]) sp_mask |= (1u << k);
    }
    if (slot_rel_errs > 0u) sp_mask |= (1u << kSlowPathAlertCount);
    out.slowpath_alert_mask.store(sp_mask, std::memory_order_relaxed);
    out.roce_degraded.store(roce.degraded ? 1u : 0u, std::memory_order_relaxed);
    out.roce_uncorrectable_delta.store(roce.uncorrectable_delta, std::memory_order_relaxed);
    out.roce_link_toggles_delta.store(roce.link_toggles_delta, std::memory_order_relaxed);
}

void ServingEngine::wake_scheduler() {
    if (cluster_rt_) {
        cluster_rt_->wake_scheduler();
        return;
    }
    {
        std::lock_guard<std::mutex> lk(q_mu_);
        aux_wake_ = true;
    }
    q_cv_.notify_one();
}

void ServingEngine::begin_drain() {
    draining_.store(true, std::memory_order_release);
    if (cluster_rt_) {
        cluster_rt_->begin_drain();
        return;
    }
    q_cv_.notify_all();
}

void ServingEngine::shutdown() {
    if (shutdown_done_.exchange(true, std::memory_order_acq_rel)) return;
    draining_.store(true, std::memory_order_release);
    stop_sched_.store(true, std::memory_order_release);
    if (cluster_rt_) {
        cluster_rt_->shutdown();
        return;
    }
    if (vision_) vision_->begin_shutdown();
    q_cv_.notify_all();
    if (sched_thread_.joinable()) sched_thread_.join();
    if (roce_monitor_) roce_monitor_->stop_background();
    backend_.shutdown();
}

bool ServingEngine::encode_vision_rpc(const std::vector<VisionImageReqSpec>& specs,
                                      std::vector<VisionEncodedSpan>& out_spans,
                                      std::string& err, int& out_http_status,
                                      std::string& used_endpoint, bool& allow_sidecar_fallback) {
    VisionEncodeRequest vr{specs.data(), specs.size()};
    VisionEncodeResult vres;
    const bool ok = backend_.encode_vision(vr, vres);
    out_spans = std::move(vres.spans);
    err = std::move(vres.err);
    out_http_status = vres.http_status;
    used_endpoint = std::move(vres.used_endpoint);
    allow_sidecar_fallback = vres.allow_sidecar_fallback;
    return ok;
}

void ServingEngine::sync_prefill_gauges() noexcept {
    int n_pf = 0;
    int done = 0;
    int total = 0;
    for (const auto& sl : slots_) {
        if (sl.active && sl.prefilling) {
            ++n_pf;
            done += int(std::min<size_t>(sl.prefill_off, sl.prompt_len));
            total += int(sl.prompt_len);
        }
    }
    prefilling_requests_gauge_.store(n_pf, std::memory_order_relaxed);
    active_prefill_tokens_done_gauge_.store(done, std::memory_order_relaxed);
    active_prefill_tokens_total_gauge_.store(total, std::memory_order_relaxed);
}

void ServingEngine::finish_slot(int s, int32_t tok, const char* reason, float lp, int err_http_status,
                               const std::string& err_msg) {
    auto& a = slots_[size_t(s)];
    if (!a.active) return;
    auto req = a.req;
    a.vl_mm.reset();
    req->release_vl_shm();
    a.active = false;
    a.prefilling = false;
    a.prefill_reset_done = false;
    a.prefill_off = 0;
    a.prefix_restored_len = 0;
    a.short_batch_pfx_probe = -1;
    a.req.reset();
    a.gen_ids.clear();
    a.cur_tok = -1;
    a.detok.reset();
    a.decoded_tail.clear();
    a.guided = GuidedDecoder{};
    a.guided_active = false;
    sync_prefill_gauges();
    if (!stop_sched_.load(std::memory_order_acquire)) {
        try {
            backend_.release_slot(s);
        } catch (const std::exception& e) {
            release_slot_errors_total_.fetch_add(1, std::memory_order_relaxed);
            std::fprintf(stderr, "[serving_engine] finish_slot release_slot(%d) failed: %s\n", s, e.what());
        } catch (...) {
            release_slot_errors_total_.fetch_add(1, std::memory_order_relaxed);
            std::fprintf(stderr, "[serving_engine] finish_slot release_slot(%d) failed: unknown exception\n", s);
        }
    }
    counters_.active_gauge.fetch_sub(1, std::memory_order_relaxed);
    if (err_http_status >= 400) {
        req->push_error(err_http_status, err_msg, reason);
    } else {
        req->push_token(tok, /*done=*/true, reason, lp);
    }
}

// Drops cancelled requests sitting in `pending_q_` so a cancelled burst never pins queue capacity
// and turns into false HTTP 429s. Caller must hold `q_mu_`.
void ServingEngine::prune_cancelled_pending_locked() {
    if (pending_q_.empty()) return;
    std::deque<std::shared_ptr<FrontendRequest>> kept;
    std::vector<std::shared_ptr<FrontendRequest>> cancelled;
    for (auto& r : pending_q_) {
        if (r && r->cancelled.load(std::memory_order_acquire)) {
            cancelled.push_back(std::move(r));
        } else {
            kept.push_back(std::move(r));
        }
    }
    if (cancelled.empty()) {
        pending_q_.swap(kept);
        return;
    }
    pending_q_.swap(kept);
    for (auto& r : cancelled) {
        counters_.pending_gauge.fetch_sub(1, std::memory_order_relaxed);
        r->release_vl_shm();
        r->push_token(-1, /*done=*/true, "abort", 0.0f);
    }
}

void ServingEngine::deliver_token(int s, int32_t tok, float lp) {
    auto& a = slots_[size_t(s)];
    if (!a.active) return;
    auto req = a.req;
    if (!req->has_first_tok.load(std::memory_order_acquire)) {
        req->finalize_first_token_timing(std::chrono::steady_clock::now());
    }
    req->t_last_tok = std::chrono::steady_clock::now();
    req->has_last_tok = true;

    const bool is_eos = (!req->ignore_eos && tok_.eos_id() >= 0 && tok == tok_.eos_id());
    if (is_eos) {
        finish_slot(s, -1, "stop", 0.0f);
        return;
    }

    a.gen_ids.push_back(tok);
    a.cur_tok = tok;
    ++a.gen_count;
    gen_tokens_total_.fetch_add(1, std::memory_order_relaxed);

    if (a.guided_active) {
        (void)a.guided.advance(tok);
    }

    const bool hit_max = (a.gen_count >= a.max_tokens);
    const bool hit_kv = (a.prompt_len + size_t(a.gen_count) >= size_t(cfg_.kv_cap));
    bool hit_stop = false;
    if (!req->stop_seqs.empty() && a.detok) {
        a.decoded_tail += a.detok->push(tok);
        const size_t keep = a.max_stop_len + 256;
        if (a.decoded_tail.size() > keep) a.decoded_tail.erase(0, a.decoded_tail.size() - keep);
        for (const auto& st : req->stop_seqs) {
            if (!st.empty() && a.decoded_tail.find(st) != std::string::npos) {
                hit_stop = true;
                break;
            }
        }
    }
    if (hit_stop) {
        finish_slot(s, tok, "stop", lp);
    } else if (hit_max || hit_kv) {
        finish_slot(s, tok, "length", lp);
    } else {
        req->push_token(tok, /*done=*/false, nullptr, lp);
    }
}

bool ServingEngine::admit_slot(int s, std::shared_ptr<FrontendRequest> req) {
    if (req->cancelled.load(std::memory_order_acquire)) {
        req->push_token(-1, /*done=*/true, "abort", 0.0f);
        return false;
    }
    const size_t plen = req->prompt_ids.size();
    const int max_new = std::max(0, std::min(req->max_tokens, cfg_.kv_cap - int(plen)));
    if (max_new <= 0) {
        req->push_token(-1, /*done=*/true, "length", 0.0f);
        return false;
    }
    auto& a = slots_[size_t(s)];
    a.req = req;
    a.gen_ids.clear();
    a.cur_tok = -1;
    a.active = true;
    a.prefilling = true;
    a.prefill_reset_done = false;
    a.prefill_off = 0;
    a.prefix_restored_len = 0;
    a.short_batch_pfx_probe = -1;
    a.vl_mm.reset();
    a.guided = GuidedDecoder{};
    a.guided_active = false;
    if (!req->guided_wire_spec.empty() && guided_vocab_ && guided_vocab_->ready()) {
        CompiledGuidedGrammar gram;
        std::string gerr;
        if (grammar_cache_.get_or_compile(req->guided_wire_spec, *guided_vocab_, gram, gerr)) {
            a.guided = GuidedDecoder(guided_vocab_, std::move(gram));
            a.guided_active = a.guided.active();
        } else {
            std::fprintf(stderr, "[serving_engine] guided compile failed for req #%llu: %s\n",
                         static_cast<unsigned long long>(req->id), gerr.c_str());
        }
    }
    if (!req->vl_rpc_spans.empty()) {
        try {
            auto mm = std::make_unique<MmappedVlSpans>();
            for (const auto& rs : req->vl_rpc_spans) {
                mm->map_span(rs.start_pos, rs.n_tokens, rs.n_bytes, rs.sha256, rs.shm_path,
                             codec_.vision_hidden_dim());
            }
            a.vl_mm = std::move(mm);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[serving_engine] failed to mmap VL span for req #%llu: %s\n",
                         static_cast<unsigned long long>(req->id), e.what());
            req->release_vl_shm();
            req->push_token(-1, /*done=*/true, "abort", 0.0f);
            a.req.reset();
            a.active = false;
            a.prefilling = false;
            a.guided = GuidedDecoder{};
            a.guided_active = false;
            return false;
        }
    }
    a.prompt_len = plen;
    a.max_tokens = max_new;
    a.gen_count = 0;
    a.max_stop_len = 0;
    for (const auto& st : req->stop_seqs) a.max_stop_len = std::max(a.max_stop_len, st.size());
    a.decoded_tail.clear();
    a.detok = req->stop_seqs.empty() ? nullptr : std::make_unique<Detokenizer>(tok_);
    counters_.active_gauge.fetch_add(1, std::memory_order_relaxed);
    sync_prefill_gauges();
    return true;
}

double ServingEngine::step_prefill_slice(int s, size_t max_slice_toks) {
    const auto t0 = std::chrono::steady_clock::now();
    auto& a = slots_[size_t(s)];
    if (!a.active || !a.prefilling) return 0.0;
    if (a.req->cancelled.load(std::memory_order_acquire)) {
        finish_slot(s, -1, "abort", 0.0f);
        return 0.0;
    }

    const bool want_plp = (a.req->req_prompt_logprobs >= 0);
    const bool want_cache_save = cfg_.enable_prefix_cache_save && !want_plp && a.prompt_len >= 32u;
    const bool need_cpu = a.req->sp.need_cpu_logits() || a.guided_active;
    if (!a.prefill_reset_done && a.prefill_off == 0u) {
        a.req->record_queue_wait_at(t0);
    }
    if (!a.prefill_reset_done && a.prefill_off == 0u && !want_plp && a.prompt_len >= 32u) {
        try {
            PrefixTransferRequest mr{};
            mr.mode = PrefixTransferMode::Match;
            mr.slot = s;
            mr.prompt_ids = a.req->prompt_ids.data();
            mr.n_prompt_ids = a.prompt_len - 1u;
            mr.vl_prefix_spans = a.req->vl_prefix_spans.empty() ? nullptr : a.req->vl_prefix_spans.data();
            mr.n_vl_prefix_spans = a.req->vl_prefix_spans.size();
            mr.record_telemetry = true;
            PrefixTransferResult mres{};
            backend_.prefix_capture_restore(mr, mres);
            if (mres.ok && mres.matched_len > 0u && mres.matched_len < a.prompt_len) {
                PrefixTransferRequest rr = mr;
                rr.mode = PrefixTransferMode::Restore;
                rr.prefix_len = mres.matched_len;
                PrefixTransferResult rres{};
                backend_.prefix_capture_restore(rr, rres);
                if (rres.ok) {
                    a.prefill_off = mres.matched_len;
                    a.prefix_restored_len = mres.matched_len;
                    a.prefill_reset_done = true;
                    a.req->cached_prompt_tokens.store(int(mres.matched_len), std::memory_order_release);
                    a.req->cache_source.store(uint8_t(PromptCacheSource::Radix), std::memory_order_release);
                    a.req->restore_us.store(uint64_t(std::max(0.0, rres.elapsed_ms) * 1000.0),
                                            std::memory_order_release);
                    sync_prefill_gauges();
                }
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[serving_engine] prefix restore skipped: %s\n", e.what());
        }
    }

    const size_t remaining = a.prompt_len - a.prefill_off;
    if (want_plp && cfg_.max_rpc_tokens_cap > 0u && remaining > cfg_.max_rpc_tokens_cap) {
        // M5-S1.2: protect prompt_logprobs — never silently truncate across max_rpc_tokens_cap.
        finish_slot(s, -1, "abort", 0.0f, 400,
                    "prompt length exceeds max_rpc_tokens_cap for prompt_logprobs");
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    size_t slice_n = want_plp ? remaining : std::min(remaining, max_slice_toks);
    if (!want_plp && cfg_.max_rpc_tokens_cap > 0u) {
        slice_n = std::min(slice_n, cfg_.max_rpc_tokens_cap);
    }
    // M5-S1.2: snap intermediate slices down to `prefill_align_quantum` (default 256) instead of
    // hard 2048/4096 cuts or `remaining - 1` tail fragmentation. Final slice runs intact without split.
    if (!want_plp && a.prefill_off + slice_n < a.prompt_len && cfg_.prefill_align_quantum > 0u) {
        const size_t q = cfg_.prefill_align_quantum;
        const size_t next_pos = a.prefill_off + slice_n;
        const size_t aligned_end = (next_pos / q) * q;
        if (aligned_end > a.prefill_off) {
            slice_n = aligned_end - a.prefill_off;
        }
    }
    const bool is_last = (a.prefill_off + slice_n >= a.prompt_len);

    std::vector<BackendVlSpan> active_vl;
    fill_vl_spans_from_mm(a.vl_mm.get(), a.req->vl_rpc_spans, a.prefill_off, a.prefill_off + slice_n, active_vl);

    PrefillChunkRequest pr{};
    pr.slot = s;
    pr.tokens = a.req->prompt_ids.data() + a.prefill_off;
    pr.n_tokens = slice_n;
    pr.vl_spans = active_vl.empty() ? nullptr : active_vl.data();
    pr.n_vl_spans = active_vl.size();
    pr.reset_slot_first = !a.prefill_reset_done;
    pr.want_argmax = (is_last && !need_cpu);
    pr.want_logits = (is_last && need_cpu);
    pr.want_prompt_logprobs = (is_last && want_plp);

    PrefillChunkResult pres{};
    const auto t_pf0 = std::chrono::steady_clock::now();
    try {
        backend_.prefill_chunk(pr, pres);
        a.prefill_reset_done = true;
        counters_.record_step_progress(steady_now_ns());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[serving_engine] prefill failed for req #%llu: %s\n",
                     static_cast<unsigned long long>(a.req->id), e.what());
        if (is_kv_exhausted_error(e.what())) {
            finish_slot(s, -1, "abort", 0.0f, 503, e.what());
        } else {
            finish_slot(s, -1, "abort", 0.0f);
        }
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    const auto pf_us = static_cast<uint64_t>(std::max<int64_t>(
        0, std::chrono::duration_cast<std::chrono::microseconds>(
               std::chrono::steady_clock::now() - t_pf0)
               .count()));
    a.req->tail_prefill_us.fetch_add(pf_us, std::memory_order_relaxed);
    for (int os = 0; os < cfg_.max_slots; ++os) {
        if (os == s) continue;
        auto& oa = slots_[size_t(os)];
        if (oa.active && !oa.prefilling && oa.req) {
            oa.req->record_prefill_stolen_us(pf_us);
        }
    }

    a.prefill_off += slice_n;
    sync_prefill_gauges();
    if (want_cache_save) {
        const size_t pos = a.prefill_off;
        const bool at_prompt_end = is_last && (pos == a.prompt_len);
        const bool at_periodic = !is_last && (pos > a.prefix_restored_len) &&
                                 (pos == 2048u || (pos >= 4096u && (pos % 4096u) == 0u));
        if ((at_prompt_end || at_periodic) && pos > a.prefix_restored_len) {
            try {
                PrefixTransferRequest sr{};
                sr.mode = PrefixTransferMode::Save;
                sr.slot = s;
                sr.prompt_ids = a.req->prompt_ids.data();
                sr.n_prompt_ids = a.prompt_len;
                sr.vl_prefix_spans = a.req->vl_prefix_spans.empty() ? nullptr : a.req->vl_prefix_spans.data();
                sr.n_vl_prefix_spans = a.req->vl_prefix_spans.size();
                sr.prefix_len = pos;
                PrefixTransferResult sres{};
                backend_.prefix_capture_restore(sr, sres);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[serving_engine] prefix save skipped: %s\n", e.what());
            }
        }
    }

    if (is_last) {
        if (want_plp && !pres.prompt_lps.empty()) {
            a.req->prompt_lps = std::move(pres.prompt_lps);
        }
        int32_t next_tok = pres.next_token;
        float lp = 0.0f;
        if (need_cpu) {
            const uint64_t gfast_before = guided_stats_.fast_accepts;
            next_tok = serving_sample_logits(
                pres.logits.data(), pres.logits.size(), a.req->sp, a.req->prompt_ids, a.gen_ids,
                a.req->next_seed(), a.req->sp.want_logprobs ? &lp : nullptr,
                a.guided_active ? &a.guided : nullptr, &guided_stats_);
            if (a.guided_active) {
                // Fast-accept = unconstrained free text, or a grammar-allowed emit during `[THINK]`
                // specials-only (sparse O(|specials|) mask) — checked before deliver_token().
                const bool fast_accept =
                    a.guided.is_unconstrained() ||
                    (a.guided.is_thinking_specials_only() && a.guided.is_token_allowed(next_tok));
                note_guided_token_sampled(fast_accept, guided_stats_.fast_accepts - gfast_before);
            }
        }
        a.vl_mm.reset();
        a.req->release_vl_shm();
        a.prefilling = false;
        sync_prefill_gauges();
        if (next_tok < 0) {
            finish_slot(s, -1, "abort", 0.0f);
        } else {
            deliver_token(s, next_tok, lp);
        }
    }
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

double ServingEngine::step_prefill_short_batch(const std::vector<int>& short_slots) {
    const auto t0 = std::chrono::steady_clock::now();
    if (short_slots.empty()) return 0.0;
    PrefillBatchRequest pbr{};
    pbr.slots.reserve(short_slots.size());
    pbr.token_ptrs.reserve(short_slots.size());
    pbr.token_lens.reserve(short_slots.size());
    pbr.want_logits.reserve(short_slots.size());
    for (int s : short_slots) {
        auto& a = slots_[size_t(s)];
        a.req->record_queue_wait_at(t0);
        pbr.slots.push_back(s);
        pbr.token_ptrs.push_back(a.req->prompt_ids.data());
        pbr.token_lens.push_back(a.prompt_len);
        pbr.want_logits.push_back((a.req->sp.need_cpu_logits() || a.guided_active) ? 1u : 0u);
    }
    PrefillBatchResult pbres{};
    try {
        backend_.prefill_batch(pbr, pbres);
        counters_.record_step_progress(steady_now_ns());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[serving_engine] prefill_batch failed: %s\n", e.what());
        const bool kv_exhausted = is_kv_exhausted_error(e.what());
        for (int s : short_slots) {
            if (kv_exhausted) {
                finish_slot(s, -1, "abort", 0.0f, 503, e.what());
            } else {
                finish_slot(s, -1, "abort", 0.0f);
            }
        }
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    const uint64_t pf_batch_us = static_cast<uint64_t>(std::max<int64_t>(
        0, std::chrono::duration_cast<std::chrono::microseconds>(
               std::chrono::steady_clock::now() - t0)
               .count()));
    for (int s : short_slots) {
        auto& a = slots_[size_t(s)];
        if (a.req) a.req->tail_prefill_us.fetch_add(pf_batch_us, std::memory_order_relaxed);
    }
    for (int os = 0; os < cfg_.max_slots; ++os) {
        auto& oa = slots_[size_t(os)];
        if (oa.active && !oa.prefilling && oa.req) {
            oa.req->record_prefill_stolen_us(pf_batch_us);
        }
    }
    const size_t V = size_t(std::max(0, backend_.capabilities().vocab_size));
    for (size_t i = 0; i < short_slots.size(); ++i) {
        const int s = short_slots[i];
        auto& a = slots_[size_t(s)];
        if (!a.active || !a.prefilling) continue;
        a.prefill_reset_done = true;
        a.prefill_off = a.prompt_len;
        a.vl_mm.reset();
        a.req->release_vl_shm();
        a.prefilling = false;
        sync_prefill_gauges();
        if (a.req->cancelled.load(std::memory_order_acquire)) {
            finish_slot(s, -1, "abort", 0.0f);
            continue;
        }
        int32_t next_tok = -1;
        float lp = 0.0f;
        if (pbr.want_logits[i] != 0u) {
            if (i >= pbres.logits.size() || (V > 0u && pbres.logits[i].size() < V)) {
                finish_slot(s, -1, "abort", 0.0f);
                continue;
            }
            const uint64_t gfast_before = guided_stats_.fast_accepts;
            next_tok = serving_sample_logits(
                pbres.logits[i].data(), pbres.logits[i].size(), a.req->sp, a.req->prompt_ids, a.gen_ids,
                a.req->next_seed(), a.req->sp.want_logprobs ? &lp : nullptr,
                a.guided_active ? &a.guided : nullptr, &guided_stats_);
            if (a.guided_active) {
                const bool fast_accept =
                    a.guided.is_unconstrained() ||
                    (a.guided.is_thinking_specials_only() && a.guided.is_token_allowed(next_tok));
                note_guided_token_sampled(fast_accept, guided_stats_.fast_accepts - gfast_before);
            }
        } else {
            if (i >= pbres.next_tokens.size()) {
                finish_slot(s, -1, "abort", 0.0f);
                continue;
            }
            next_tok = pbres.next_tokens[i];
        }
        if (next_tok < 0) {
            finish_slot(s, -1, "abort", 0.0f);
            continue;
        }
        deliver_token(s, next_tok, lp);
    }
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void ServingEngine::decode_step_all() {
    std::vector<int> active_slots;
    active_slots.reserve(size_t(cfg_.max_slots));
    for (int s = 0; s < cfg_.max_slots; ++s) {
        auto& a = slots_[size_t(s)];
        if (!a.active || a.prefilling || a.cur_tok < 0) continue;
        active_slots.push_back(s);
    }
    if (active_slots.empty()) return;

    // Commit-2 (M5-S1.1): Partition active decode slots into `mtp_slots` (speculative fast path,
    // including `[THINK]` specials-only with `stop_burst_tok = </think>`) and `plain_slots`
    // (constrained guided PDA, penalties, logprobs, rem<2, rem_kv tight, or !slot_spec_ready).
    // A single constrained/penalty slot never disables MTP for sibling unconstrained/thinking slots.
    const bool spec_on = (backend_.capabilities().supports_speculative_decode || backend_.spec_depth() > 0);
    const bool dev_penalties = backend_.capabilities().supports_on_device_penalties;
    std::vector<int> mtp_candidates;
    std::vector<int> plain_slots;
    mtp_candidates.reserve(active_slots.size());
    plain_slots.reserve(active_slots.size());
    bool plain_has_nontransient = false;

    for (int s : active_slots) {
        const auto& a = slots_[size_t(s)];
        const auto& req = a.req;
        const int rem_toks = a.max_tokens - a.gen_count;
        const bool no_logprobs = (req->sp.want_logprobs == 0u && req->req_logprobs == 0 &&
                                  req->req_prompt_logprobs < 0);
        const bool guided_fast = slot_guided_fast_eligible(a);
        const bool need_host_penalties = req->sp.has_penalties() && !dev_penalties;
        const bool non_transient_block = (!guided_fast || need_host_penalties || !no_logprobs ||
                                          !backend_.slot_spec_ready(s));
        const bool can_mtp_base = spec_on && !non_transient_block && rem_toks >= 2;
        if (can_mtp_base) {
            mtp_candidates.push_back(s);
        } else {
            if (non_transient_block) plain_has_nontransient = true;
            plain_slots.push_back(s);
        }
    }

    std::vector<int> mtp_slots;
    int gamma = 0;
    const int hyst_batch_cap = std::max(spec_hyst_.max_gamma3_batch, spec_hyst_.max_gamma1_batch);
    bool kv_ok_sent_to_plain_by_hyst = false;
    bool kv_ok_sent_to_plain_by_bypass = false;
    bool kv_ok_sent_to_plain_by_high_batch = false;
    if (!mtp_candidates.empty()) {
        // M5-S1.3: evaluate the cost-model split gate BEFORE calling `spec_hyst_.select_gamma` so
        // merged/skipped MTP steps never mutate or pollute `SpecBatchHysteresis` cooldown/bypass state.
        bool allow_spec_attempt = true;
        if (!plain_slots.empty()) {
            bool mtp_any_stochastic = false;
            for (int s : mtp_candidates) {
                if (slots_[size_t(s)].req->sp.temperature > 1e-4f) {
                    mtp_any_stochastic = true;
                    break;
                }
            }
            if (!SpecBatchHysteresis::should_split_mtp_plain(
                    int(mtp_candidates.size()), int(plain_slots.size()), spec_hyst_.accept_ema,
                    mtp_any_stochastic, !plain_has_nontransient)) {
                allow_spec_attempt = false;
            }
        }
        if (allow_spec_attempt) {
            // Check minimal KV headroom (gamma>=1 requires >=3) before advancing hysteresis state.
            std::vector<int> kv_ok;
            kv_ok.reserve(mtp_candidates.size());
            for (int s : mtp_candidates) {
                const int rem_kv = cfg_.kv_cap - int(backend_.slot_position(s));
                if (rem_kv >= 5) {
                    kv_ok.push_back(s);
                } else {
                    plain_slots.push_back(s);
                }
            }
            if (!kv_ok.empty()) {
                int mtp_max_pos = 0;
                for (int s : kv_ok) mtp_max_pos = std::max(mtp_max_pos, int(backend_.slot_position(s)));
                const int prev_bypass = spec_hyst_.bypass_remaining;
                const bool prev_in_high = spec_hyst_.v2_in_high_batch;
                gamma = spec_hyst_.select_gamma(int(kv_ok.size()), mtp_max_pos);
                if (gamma > 0) {
                    mtp_slots = std::move(kv_ok);
                } else {
                    kv_ok_sent_to_plain_by_hyst = true;
                    kv_ok_sent_to_plain_by_bypass = (prev_bypass > 0);
                    kv_ok_sent_to_plain_by_high_batch = (prev_in_high || int(kv_ok.size()) > hyst_batch_cap);
                    plain_slots.insert(plain_slots.end(), kv_ok.begin(), kv_ok.end());
                }
            }
        } else {
            plain_slots.insert(plain_slots.end(), mtp_candidates.begin(), mtp_candidates.end());
        }
    }

    // Group A: Speculative MTP decode batch.
    if (!mtp_slots.empty() && gamma > 0) {
        DecodeBatchRequest dbr{};
        dbr.slots = mtp_slots;
        dbr.cur_tokens.reserve(mtp_slots.size());
        dbr.rem_tokens.reserve(mtp_slots.size());
        dbr.sampling.reserve(mtp_slots.size());
        const int32_t think_end_id = codec_.think_end_token_id();
        for (int s : mtp_slots) {
            const auto& a = slots_[size_t(s)];
            const auto& req = a.req;
            dbr.cur_tokens.push_back(a.cur_tok);
            dbr.rem_tokens.push_back(uint32_t(a.max_tokens - a.gen_count));
            const int32_t stop_burst_tok =
                (a.guided_active && a.guided.is_thinking_specials_only()) ? think_end_id : -1;
            dbr.sampling.push_back(BackendSamplingConfig{req->sp.temperature, req->sp.top_k,
                                                         req->sp.top_p, req->next_seed(),
                                                         stop_burst_tok, req->sp.min_p,
                                                         req->sp.repetition_penalty,
                                                         req->sp.presence_penalty,
                                                         req->sp.frequency_penalty});
        }
        dbr.want_logits = false;
        dbr.spec_gamma = gamma;
        DecodeBatchResult dbres{};
        bool mtp_failed = false;
        try {
            backend_.decode_batch(dbr, dbres);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[serving_engine] speculative decode_batch failed: %s\n", e.what());
            const bool kv_exhausted = is_kv_exhausted_error(e.what());
            for (int s : mtp_slots) {
                if (kv_exhausted) {
                    finish_slot(s, -1, "abort", 0.0f, 503, e.what());
                } else {
                    finish_slot(s, -1, "abort", 0.0f);
                }
            }
            mtp_failed = true;
        }
        if (!mtp_failed && dbres.used_spec) {
            counters_.record_step_progress(steady_now_ns());
            const size_t B = mtp_slots.size();
            uint64_t total_emitted = 0;
            for (size_t i = 0; i < B && i < dbres.bursts.size(); ++i) {
                total_emitted += uint64_t(dbres.bursts[i].size());
            }
            const double acc_rate =
                (dbres.drafted > 0u) ? (double(dbres.accepted) / double(dbres.drafted)) : 0.0;
            spec_hyst_.record_accept_v2(double(total_emitted) / double(B), acc_rate, gamma);
            decode_steps_total_.fetch_add(1, std::memory_order_relaxed);
            for (int s : mtp_slots) {
                if (slots_[size_t(s)].active && slots_[size_t(s)].req) {
                    slots_[size_t(s)].req->record_decode_step_concurrency(int(B));
                }
            }
            spec_steps_total_.fetch_add(uint64_t(B), std::memory_order_relaxed);
            spec_drafted_total_.fetch_add(uint64_t(dbres.drafted), std::memory_order_relaxed);
            spec_accepted_total_.fetch_add(total_emitted > B ? (total_emitted - B) : 0u,
                                           std::memory_order_relaxed);
            spec_emitted_tokens_total_.fetch_add(total_emitted, std::memory_order_relaxed);
            for (size_t i = 0; i < B; ++i) {
                const int s = mtp_slots[i];
                auto& a = slots_[size_t(s)];
                if (!a.active) continue;
                if (i >= dbres.bursts.size() || dbres.bursts[i].empty()) {
                    finish_slot(s, -1, "abort", 0.0f);
                    continue;
                }
                const size_t n_emit = std::min<size_t>(dbres.bursts[i].size(), size_t(dbr.rem_tokens[i]));
                for (size_t j = 0; j < n_emit; ++j) {
                    if (!a.active) break;
                    if (a.req->cancelled.load(std::memory_order_acquire)) {
                        finish_slot(s, -1, "abort", 0.0f);
                        break;
                    }
                    const int32_t tok = dbres.bursts[i][j];
                    if (a.guided_active) {
                        const bool fast_ok =
                            a.guided.is_unconstrained() ||
                            (a.guided.is_thinking_specials_only() && a.guided.is_token_allowed(tok));
                        note_guided_token_sampled(fast_ok, 0u);
                    }
                    deliver_token(s, tok, 0.0f);
                }
            }
        } else if (!mtp_failed) {
            // Backend declined speculative execution: fall back to Group B in the same step.
            plain_slots.insert(plain_slots.end(), mtp_slots.begin(), mtp_slots.end());
        }
    }

    if (plain_slots.empty()) return;
    if (plain_slots.size() > 1u) {
        std::sort(plain_slots.begin(), plain_slots.end());
    }

    // Group B: Plain 1-token decode batch (on-device sampling when no slot needs host logits).
    bool plain_any_cpu = false;
    bool plain_any_host_logits = false;
    std::vector<int32_t> plain_cur_toks;
    plain_cur_toks.reserve(plain_slots.size());
    for (int s : plain_slots) {
        const auto& a = slots_[size_t(s)];
        const auto& req = a.req;
        plain_cur_toks.push_back(a.cur_tok);
        const bool guided_constrained = a.guided_active && !slot_guided_fast_eligible(a);
        if (req->sp.need_cpu_logits() || guided_constrained) plain_any_cpu = true;
        const bool need_host_penalties = req->sp.has_penalties() && !dev_penalties;
        if (guided_constrained || need_host_penalties || req->sp.want_logprobs != 0u ||
            req->req_logprobs != 0 || req->req_prompt_logprobs >= 0) {
            plain_any_host_logits = true;
        }
    }

    // Wave M5-P0.2 + M5-S1.1 + NC-4: on-device sampling hook. `[THINK]` specials-only slots and
    // native-penalty backends stay on device without downloading 1 MiB/slot logits.
    const bool use_dev_sample = plain_any_cpu && !plain_any_host_logits &&
                                backend_.capabilities().supports_on_device_sampling;

    DecodeBatchRequest dbr{};
    dbr.slots = plain_slots;
    dbr.cur_tokens = std::move(plain_cur_toks);
    if (use_dev_sample) {
        dbr.sampling.reserve(plain_slots.size());
        for (int s : plain_slots) {
            const auto& req = slots_[size_t(s)].req;
            dbr.sampling.push_back(BackendSamplingConfig{req->sp.temperature, req->sp.top_k,
                                                         req->sp.top_p, req->next_seed(), -1,
                                                         req->sp.min_p, req->sp.repetition_penalty,
                                                         req->sp.presence_penalty,
                                                         req->sp.frequency_penalty});
        }
        dbr.want_logits = false;
    } else {
        dbr.want_logits = plain_any_cpu;
    }
    dbr.spec_gamma = 0;
    std::vector<int> was_spec_ready_plain;
    was_spec_ready_plain.reserve(plain_slots.size());
    for (int s : plain_slots) {
        if (backend_.slot_spec_ready(s)) was_spec_ready_plain.push_back(s);
    }

    DecodeBatchResult dbres{};
    try {
        backend_.decode_batch(dbr, dbres);
        counters_.record_step_progress(steady_now_ns());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[serving_engine] decode_batch failed: %s\n", e.what());
        const bool kv_exhausted = is_kv_exhausted_error(e.what());
        for (int s : plain_slots) {
            if (kv_exhausted) {
                finish_slot(s, -1, "abort", 0.0f, 503, e.what());
            } else {
                finish_slot(s, -1, "abort", 0.0f);
            }
        }
        return;
    }

    // M5-Serve P2: Backends whose plain decode clears `has_last_h` (e.g. skipping MTP KV catch-up)
    // drop `slot_spec_ready(s)` from true -> false after a single plain step. If `SpecBatchHysteresis`
    // kept `bypass_remaining=7` / `in_probe=true` / `v2_in_high_batch=true` frozen with no spec-ready
    // slots left, every subsequent fresh high-accept request would be poisoned off MTP on step 1.
    // Self-heal only the bypass/cooldown/EMA fields here (never clobber TP `gamma1_enabled` settings).
    bool dropped_spec_ready = false;
    for (int s : was_spec_ready_plain) {
        if (slots_[size_t(s)].active && !backend_.slot_spec_ready(s)) {
            dropped_spec_ready = true;
            break;
        }
    }
    if (dropped_spec_ready && kv_ok_sent_to_plain_by_hyst) {
        if (kv_ok_sent_to_plain_by_bypass) {
            spec_hyst_.bypass_remaining = 0;
            spec_hyst_.in_probe = false;
            spec_hyst_.low_accept_streak = 0;
            spec_hyst_.accept_ema = SpecBatchHysteresis::kInitAcceptEma;
            spec_hyst_.accept_ema_init = false;
            spec_hyst_.acc_rate_ema = SpecBatchHysteresis::kInitAccRateEma;
            spec_hyst_.acc_rate_ema_init = false;
        }
        if (kv_ok_sent_to_plain_by_high_batch) {
            spec_hyst_.v2_in_high_batch = false;
            spec_hyst_.v2_high_batch_cooldown = 0;
        }
    } else if (mtp_candidates.empty()) {
        if (spec_hyst_.bypass_remaining > 0) {
            --spec_hyst_.bypass_remaining;
            if (spec_hyst_.bypass_remaining == 0) {
                spec_hyst_.in_probe = false;
                spec_hyst_.low_accept_streak = 0;
            }
        }
        if (spec_hyst_.v2_in_high_batch && int(plain_slots.size()) <= hyst_batch_cap) {
            ++spec_hyst_.v2_high_batch_cooldown;
            if (spec_hyst_.v2_high_batch_cooldown >= std::max(1, spec_hyst_.v2_down_cooldown_steps)) {
                spec_hyst_.v2_in_high_batch = false;
                spec_hyst_.v2_high_batch_cooldown = 0;
            }
        }
    }
    decode_steps_total_.fetch_add(1, std::memory_order_relaxed);
    for (int s : plain_slots) {
        if (slots_[size_t(s)].active && slots_[size_t(s)].req) {
            slots_[size_t(s)].req->record_decode_step_concurrency(int(plain_slots.size()));
        }
    }

    const size_t V = size_t(std::max(0, backend_.capabilities().vocab_size));
    for (size_t i = 0; i < plain_slots.size(); ++i) {
        const int s = plain_slots[i];
        auto& a = slots_[size_t(s)];
        if (!a.active) continue;
        if (a.req->cancelled.load(std::memory_order_acquire)) {
            finish_slot(s, -1, "abort", 0.0f);
            continue;
        }
        int32_t tok = -1;
        float lp = 0.0f;
        uint64_t guided_fast_delta = 0u;
        const bool slot_guided_active = a.guided_active;
        const bool slot_guided_unconstrained = slot_guided_active && a.guided.is_unconstrained();
        const bool slot_guided_thinking = slot_guided_active && a.guided.is_thinking_specials_only();
        const bool slot_guided = slot_guided_active && !slot_guided_unconstrained;
        if (plain_any_cpu && !use_dev_sample) {
            if (V == 0u || dbres.logits.size() < (i + 1) * V) {
                finish_slot(s, -1, "abort", 0.0f);
                continue;
            }
            float* row = dbres.logits.data() + i * V;
            if (a.req->sp.need_cpu_logits() || slot_guided) {
                const uint64_t gfast_before = guided_stats_.fast_accepts;
                tok = serving_sample_logits(row, V, a.req->sp, a.req->prompt_ids, a.gen_ids,
                                            a.req->next_seed(),
                                            a.req->sp.want_logprobs ? &lp : nullptr,
                                            slot_guided ? &a.guided : nullptr, &guided_stats_);
                guided_fast_delta = guided_stats_.fast_accepts - gfast_before;
            } else {
                tok = serving_argmax(row, V);
            }
        } else {
            if (i >= dbres.next_tokens.size()) {
                finish_slot(s, -1, "abort", 0.0f);
                continue;
            }
            tok = dbres.next_tokens[i];
        }
        if (tok < 0) {
            finish_slot(s, -1, "abort", 0.0f);
            continue;
        }
        if (slot_guided_active) {
            const bool fast_ok =
                slot_guided_unconstrained || (slot_guided_thinking && a.guided.is_token_allowed(tok));
            note_guided_token_sampled(fast_ok, guided_fast_delta);
        }
        deliver_token(s, tok, lp);
    }
}

void ServingEngine::abort_pending() {
    std::deque<std::shared_ptr<FrontendRequest>> local;
    {
        std::lock_guard<std::mutex> lk(q_mu_);
        local.swap(pending_q_);
    }
    for (auto& r : local) {
        counters_.pending_gauge.fetch_sub(1, std::memory_order_relaxed);
        r->release_vl_shm();
        r->push_token(-1, /*done=*/true, "abort", 0.0f);
    }
    if (vision_) vision_->begin_shutdown();
}

void ServingEngine::sched_loop() {
    for (;;) {
        auto any_active = [&]() {
            for (int s = 0; s < cfg_.max_slots; ++s) {
                if (slots_[size_t(s)].active) return true;
            }
            return false;
        };
        if (!any_active()) {
            std::unique_lock<std::mutex> ul(q_mu_);
            if (pending_q_.empty() && !aux_wake_ && !stop_sched_.load(std::memory_order_acquire)) {
                counters_.clear_active_work_if_idle();
                q_cv_.wait_for(ul, std::chrono::milliseconds(5), [&]() {
                    return !pending_q_.empty() || aux_wake_ || stop_sched_.load(std::memory_order_acquire);
                });
            }
            aux_wake_ = false;
        }
        if (stop_sched_.load(std::memory_order_acquire)) {
            abort_pending();
            for (int s = 0; s < cfg_.max_slots; ++s) {
                if (slots_[size_t(s)].active) finish_slot(s, -1, "abort", 0.0f);
            }
            break;
        }

        // 1. Drain auxiliary owner-thread work (e.g. HPU Direct-SCAL vision jobs).
        backend_.poll_auxiliary_work();

        // 2. Admit pending requests into free slots respecting dynamic KV budget.
        for (int s = 0; s < cfg_.max_slots; ++s) {
            if (slots_[size_t(s)].active) continue;
            int n_active_now = 0;
            for (int k = 0; k < cfg_.max_slots; ++k) {
                if (slots_[size_t(k)].active) ++n_active_now;
            }
            std::shared_ptr<FrontendRequest> req;
            {
                std::lock_guard<std::mutex> lk(q_mu_);
                prune_cancelled_pending_locked();
                if (pending_q_.empty()) break;
                const size_t est_toks = std::min<size_t>(
                    size_t(cfg_.kv_cap), pending_q_.front()->prompt_ids.size() + 256u);
                if (n_active_now > 0 && !backend_.can_admit_slot_tokens(est_toks)) {
                    break;
                }
                req = std::move(pending_q_.front());
                pending_q_.pop_front();
            }
            counters_.pending_gauge.fetch_sub(1, std::memory_order_relaxed);
            admit_slot(s, std::move(req));
        }

        // 3. Time-sliced chunked prefill interleaved with continuous batched decode.
        int n_decoding = 0;
        int pf_slot = -1;
        bool has_short_waiting = false;
        for (int off = 0; off < cfg_.max_slots; ++off) {
            const int s = (pf_rr_ + off) % cfg_.max_slots;
            const auto& a = slots_[size_t(s)];
            if (!a.active) continue;
            if (a.prefilling) {
                if (pf_slot < 0) pf_slot = s;
                const size_t rem_pf = (a.prompt_len > a.prefill_off) ? (a.prompt_len - a.prefill_off) : 0u;
                if (rem_pf <= 512u) has_short_waiting = true;
            } else if (a.cur_tok >= 0) {
                ++n_decoding;
            }
        }

        std::vector<int> short_batch;
        if (pf_slot >= 0 && backend_.supports_prefill_batch()) {
            size_t short_batch_toks = 0u;
            for (int off = 0; off < cfg_.max_slots && short_batch.size() < cfg_.short_batch_max_slots; ++off) {
                const int s = (pf_rr_ + off) % cfg_.max_slots;
                auto& a = slots_[size_t(s)];
                if (!a.active || !a.prefilling) continue;
                if (a.prefill_reset_done || a.prefill_off != 0u) continue;
                if (a.prompt_len < 1u || a.prompt_len > cfg_.short_batch_max_prompt) continue;
                if (a.vl_mm || a.req->req_prompt_logprobs >= 0) continue;
                bool pfx_hit = false;
                if (a.prompt_len >= 32u) {
                    if (a.short_batch_pfx_probe < 0) {
                        bool probed_hit = false;
                        try {
                            PrefixTransferRequest mr{};
                            mr.mode = PrefixTransferMode::Match;
                            mr.slot = s;
                            mr.prompt_ids = a.req->prompt_ids.data();
                            mr.n_prompt_ids = a.prompt_len - 1u;
                            mr.vl_prefix_spans =
                                a.req->vl_prefix_spans.empty() ? nullptr : a.req->vl_prefix_spans.data();
                            mr.n_vl_prefix_spans = a.req->vl_prefix_spans.size();
                            PrefixTransferResult mres{};
                            backend_.prefix_capture_restore(mr, mres);
                            probed_hit = (mres.ok && mres.matched_len > 0u);
                        } catch (const std::exception&) {
                            probed_hit = false;
                        }
                        a.short_batch_pfx_probe = probed_hit ? 1 : 0;
                    }
                    pfx_hit = (a.short_batch_pfx_probe > 0);
                }
                if (pfx_hit) continue;
                if (cfg_.max_rpc_tokens_cap > 0u &&
                    short_batch_toks + a.prompt_len > cfg_.max_rpc_tokens_cap) {
                    continue;
                }
                short_batch.push_back(s);
                short_batch_toks += a.prompt_len;
            }
        }

        if (pf_slot >= 0 && n_decoding == 0) {
            if (short_batch.size() >= 2u) {
                (void)step_prefill_short_batch(short_batch);
                pf_rr_ = (short_batch.back() + 1) % cfg_.max_slots;
            } else {
                (void)step_prefill_slice(pf_slot, cfg_.idle_slice_toks);
                pf_rr_ = (pf_slot + 1) % cfg_.max_slots;
            }
            pf_credit_ms_ = 0.0;
        } else if (n_decoding > 0) {
            const auto td0 = std::chrono::steady_clock::now();
            decode_step_all();
            const double dec_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - td0).count();
            if (pf_slot >= 0) {
                // M5-S1.2: 1% anti-starvation floor when G2M_PREFILL_SHARE_PCT=0 + immediate -50 ms
                // debt cap upon short/short-tail arrival so a prior long prefill cannot cause 2s HoL.
                const int eff_share = std::clamp(cfg_.prefill_share_pct, 1, 95);
                const double ratio = double(eff_share) / double(100 - eff_share);
                if (has_short_waiting && pf_credit_ms_ < -50.0) {
                    pf_credit_ms_ = -50.0;
                }
                pf_credit_ms_ = std::min(500.0, pf_credit_ms_ + dec_ms * ratio);
                if (pf_credit_ms_ >= 0.0) {
                    double pf_ms = 0.0;
                    if (short_batch.size() >= 2u) {
                        pf_ms = step_prefill_short_batch(short_batch);
                        pf_rr_ = (short_batch.back() + 1) % cfg_.max_slots;
                    } else {
                        pf_ms = step_prefill_slice(pf_slot, cfg_.active_slice_toks);
                        pf_rr_ = (pf_slot + 1) % cfg_.max_slots;
                    }
                    const double min_debt = has_short_waiting ? -50.0 : -2000.0;
                    pf_credit_ms_ = std::max(min_debt, pf_credit_ms_ - pf_ms);
                }
            }
        }

        // 4. Drain / stop handling.
        if (stop_sched_.load(std::memory_order_acquire)) {
            abort_pending();
            for (int s = 0; s < cfg_.max_slots; ++s) {
                if (slots_[size_t(s)].active) finish_slot(s, -1, "abort", 0.0f);
            }
            break;
        }
        if (draining_.load(std::memory_order_acquire)) {
            bool rem = any_active();
            if (!rem) {
                std::lock_guard<std::mutex> lk(q_mu_);
                rem = !pending_q_.empty();
            }
            if (!rem) break;
        }
    }
}

}  // namespace g2m
