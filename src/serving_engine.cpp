// SPDX-License-Identifier: Apache-2.0
// Layer 2: Model-agnostic unified ServingEngine implementation.
#include "g2m/serving_engine.hpp"
#include "g2m/serving_dp_router.hpp"
#include "g2m/serving_supervisor.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace g2m {
namespace {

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

    // Fast path: greedy without penalties under guided grammar skips mutating full logit array.
    if (use_guided && sp.temperature <= 1e-4f && !sp.has_penalties()) {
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

    // 2. Optional Guided JSON / Grammar mask.
    if (use_guided) {
        guided->apply_mask_to_logits(logits, n, guided_stats);
    }

    // 3. Greedy fast path.
    if (sp.temperature <= 1e-4f) {
        const int32_t best = serving_argmax(logits, n);
        if (out_lp) *out_lp = serving_log_softmax_prob(logits, n, best);
        return best;
    }

    // 4. Temperature + top_k + top_p sampling (raw-logit-first, pre-exp nth_element cap).
    float mx = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < n; ++i) {
        const float v = logits[i];
        if (v > mx && v < std::numeric_limits<float>::infinity()) mx = v;
    }
    if (!std::isfinite(mx)) {
        const int32_t best = use_guided ? guided->argmax_allowed_logits(logits, n, guided_stats)
                                        : serving_argmax(logits, n);
        if (out_lp) *out_lp = 0.0f;
        return best;
    }

    const float inv_t = 1.0f / sp.temperature;
    const float cut = mx - 12.0f * sp.temperature;
    std::vector<std::pair<float, int32_t>> probs;
    probs.reserve(2048);
    for (size_t i = 0; i < n; ++i) {
        const float v = logits[i];
        if (v >= cut && v < std::numeric_limits<float>::infinity()) {
            probs.emplace_back(v, int32_t(i));
        }
    }
    if (probs.empty()) {
        const int32_t best = serving_argmax(logits, n);
        if (out_lp) *out_lp = serving_log_softmax_prob(logits, n, best);
        return best;
    }

    auto cmp = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
    };
    const size_t pre_cap = (sp.top_k > 0) ? size_t(sp.top_k) : 2048u;
    if (probs.size() > pre_cap) {
        std::nth_element(probs.begin(), probs.begin() + ptrdiff_t(pre_cap), probs.end(), cmp);
        probs.resize(pre_cap);
    }
    double sum = 0.0;
    size_t out_n = 0;
    for (size_t i = 0; i < probs.size(); ++i) {
        const float p = std::exp((probs[i].first - mx) * inv_t);
        if (p > 0.0f) {
            probs[out_n++] = {p, probs[i].second};
            sum += double(p);
        }
    }
    probs.resize(out_n);
    if (probs.empty() || sum <= 0.0) {
        const int32_t best = serving_argmax(logits, n);
        if (out_lp) *out_lp = serving_log_softmax_prob(logits, n, best);
        return best;
    }

    size_t keep = probs.size();
    std::sort(probs.begin(), probs.begin() + ptrdiff_t(keep), cmp);
    if (sp.min_p > 0.0f && sum > 0.0 && keep > 1) {
        const double min_thr = double(sp.min_p) * double(probs[0].first);
        size_t new_keep = 1;
        double new_sum = double(probs[0].first);
        for (size_t i = 1; i < keep; ++i) {
            if (double(probs[i].first) < min_thr) break;
            new_sum += double(probs[i].first);
            new_keep = i + 1;
        }
        keep = new_keep;
        sum = new_sum;
    }
    if (sp.top_p > 0.0f && sp.top_p < 1.0f && sum > 0.0 && keep > 1) {
        double cum = 0.0;
        const double thr = double(sp.top_p) * sum;
        size_t new_keep = keep;
        for (size_t i = 0; i < keep; ++i) {
            cum += double(probs[i].first);
            if (cum >= thr) {
                new_keep = i + 1;
                break;
            }
        }
        keep = new_keep;
        sum = cum;
    }

    uint64_t rng = seed;
    const double u = double(srv_splitmix64(rng) >> 11) * (1.0 / 9007199254740992.0);
    double target = u * sum;
    int32_t picked = probs[0].second;
    for (size_t i = 0; i < keep; ++i) {
        picked = probs[i].second;
        target -= double(probs[i].first);
        if (target <= 0.0) break;
    }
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
    spec_hyst_.reset();
    spec_hyst_.max_mtp_batch = SpecBatchHysteresis::kMaxMtpBatch;
    spec_hyst_.configure_for_tp(cfg_.tp_size);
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

bool ServingEngine::submit_request(std::shared_ptr<FrontendRequest> req, std::string& err_msg, int& http_status) {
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
    }
    q_cv_.notify_one();
    http_status = 200;
    return true;
}

ModelsMetadata ServingEngine::models_metadata() const {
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
    const HbmBudgetSnapshot hb = backend_.hbm_budget_snapshot();
    const ModelCapabilities& caps = backend_.capabilities();
    const PrefixCacheTelemetry pcs = backend_.prefix_cache_telemetry();
    const uint64_t spec_steps = spec_steps_total_.load(std::memory_order_relaxed);
    const uint64_t spec_drafted = spec_drafted_total_.load(std::memory_order_relaxed);
    const uint64_t spec_accepted = spec_accepted_total_.load(std::memory_order_relaxed);
    const bool spec_on = (caps.supports_speculative_decode || backend_.spec_depth() > 0);
    const int sdepth = backend_.spec_depth();

    j["status"] = "ok";
    j["arch"] = cfg_.arch_name;
    j["world_size"] = cfg_.dp_size * cfg_.tp_size;
    j["topology"] = cfg_.topology_label;
    j["profile"] = cfg_.profile_name;
    j["dp_size"] = cfg_.dp_size;
    j["tp_size"] = cfg_.tp_size;
    j["max_seq_len"] = cfg_.kv_cap;
    j["max_concurrency"] = cfg_.max_slots;
    j["active_requests"] = counters_.active_gauge.load(std::memory_order_relaxed);
    j["pending_requests"] = counters_.pending_gauge.load(std::memory_order_relaxed);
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
    j["model"] = cfg_.frontend.served_name;
    j["auth_enabled"] = !cfg_.frontend.api_key.empty();
    j["max_queue"] = cfg_.frontend.max_queue;
    j["default_max_tokens"] = cfg_.frontend.default_max_tokens;
    j["default_temperature"] = clean_float_to_double(cfg_.frontend.default_temperature);
    j["default_top_p"] = clean_float_to_double(cfg_.frontend.default_top_p);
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
    backend_.populate_backend_health(j);
}

void ServingEngine::append_prometheus_metrics(std::string& out) const {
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
    backend_.append_backend_metrics(out);
}

void ServingEngine::export_dp_stats(DpReplicaStats& out) const {
    const HbmBudgetSnapshot hb = backend_.hbm_budget_snapshot();
    const ModelCapabilities& caps = backend_.capabilities();
    const PrefixCacheTelemetry pcs = backend_.prefix_cache_telemetry();
    out.active_reqs.store(counters_.active_gauge.load(std::memory_order_relaxed), std::memory_order_relaxed);
    out.pending_reqs.store(counters_.pending_gauge.load(std::memory_order_relaxed), std::memory_order_relaxed);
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
}

void ServingEngine::wake_scheduler() {
    {
        std::lock_guard<std::mutex> lk(q_mu_);
        aux_wake_ = true;
    }
    q_cv_.notify_one();
}

void ServingEngine::begin_drain() {
    draining_.store(true, std::memory_order_release);
    q_cv_.notify_all();
}

void ServingEngine::shutdown() {
    if (shutdown_done_.exchange(true, std::memory_order_acq_rel)) return;
    draining_.store(true, std::memory_order_release);
    stop_sched_.store(true, std::memory_order_release);
    if (vision_) vision_->begin_shutdown();
    q_cv_.notify_all();
    if (sched_thread_.joinable()) sched_thread_.join();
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

void ServingEngine::finish_slot(int s, int32_t tok, const char* reason, float lp) {
    auto& a = slots_[size_t(s)];
    if (!a.active) return;
    auto req = a.req;
    a.vl_mm.reset();
    req->release_vl_shm();
    req->push_token(tok, /*done=*/true, reason, lp);
    counters_.active_gauge.fetch_sub(1, std::memory_order_relaxed);
    a.active = false;
    a.prefilling = false;
    a.prefill_reset_done = false;
    a.prefill_off = 0;
    a.prefix_restored_len = 0;
    a.req.reset();
    a.gen_ids.clear();
    a.cur_tok = -1;
    a.detok.reset();
    a.decoded_tail.clear();
    a.guided = GuidedDecoder{};
    a.guided_active = false;
    if (!stop_sched_.load(std::memory_order_acquire)) {
        try {
            backend_.release_slot(s);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[serving_engine] finish_slot release_slot(%d) failed: %s\n", s, e.what());
        }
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
                }
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[serving_engine] prefix restore skipped: %s\n", e.what());
        }
    }

    const size_t remaining = a.prompt_len - a.prefill_off;
    size_t slice_n = want_plp ? remaining : std::min(remaining, max_slice_toks);
    if (cfg_.max_rpc_tokens_cap > 0u) {
        slice_n = std::min(slice_n, cfg_.max_rpc_tokens_cap);
    }
    if (want_cache_save && !want_plp && a.prefill_off + slice_n == a.prompt_len && remaining > 1u) {
        // Split final token off so penultimate prompt checkpoint (prompt_len - 1) is saved cleanly.
        slice_n = remaining - 1u;
    } else if (want_cache_save && !want_plp && remaining > 1u) {
        const size_t next_pos = a.prefill_off + slice_n;
        const size_t boundary = (a.prefill_off < 2048u) ? 2048u : ((a.prefill_off / 4096u + 1u) * 4096u);
        if (boundary > a.prefill_off && boundary < next_pos && boundary < a.prompt_len) {
            slice_n = boundary - a.prefill_off;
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
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[serving_engine] prefill failed for req #%llu: %s\n",
                     static_cast<unsigned long long>(a.req->id), e.what());
        finish_slot(s, -1, "abort", 0.0f);
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    const auto pf_us = static_cast<uint64_t>(std::max<int64_t>(
        0, std::chrono::duration_cast<std::chrono::microseconds>(
               std::chrono::steady_clock::now() - t_pf0)
               .count()));
    a.req->tail_prefill_us.fetch_add(pf_us, std::memory_order_relaxed);

    a.prefill_off += slice_n;
    if (want_cache_save && !is_last) {
        const size_t pos = a.prefill_off;
        const bool at_prompt_penult = (pos == a.prompt_len - 1u);
        const bool at_periodic = (pos > a.prefix_restored_len) &&
                                 (pos == 2048u || (pos >= 4096u && (pos % 4096u) == 0u));
        if ((at_prompt_penult || at_periodic) && pos > a.prefix_restored_len) {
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
            next_tok = serving_sample_logits(
                pres.logits.data(), pres.logits.size(), a.req->sp, a.req->prompt_ids, a.gen_ids,
                a.req->next_seed(), a.req->sp.want_logprobs ? &lp : nullptr,
                a.guided_active ? &a.guided : nullptr, &guided_stats_);
        }
        a.vl_mm.reset();
        a.req->release_vl_shm();
        a.prefilling = false;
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
        pbr.slots.push_back(s);
        pbr.token_ptrs.push_back(a.req->prompt_ids.data());
        pbr.token_lens.push_back(a.prompt_len);
        pbr.want_logits.push_back((a.req->sp.need_cpu_logits() || a.guided_active) ? 1u : 0u);
    }
    PrefillBatchResult pbres{};
    try {
        backend_.prefill_batch(pbr, pbres);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[serving_engine] prefill_batch failed: %s\n", e.what());
        for (int s : short_slots) finish_slot(s, -1, "abort", 0.0f);
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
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
            next_tok = serving_sample_logits(
                pbres.logits[i].data(), pbres.logits[i].size(), a.req->sp, a.req->prompt_ids, a.gen_ids,
                a.req->next_seed(), a.req->sp.want_logprobs ? &lp : nullptr,
                a.guided_active ? &a.guided : nullptr, &guided_stats_);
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
    std::vector<int32_t> cur_toks;
    active_slots.reserve(size_t(cfg_.max_slots));
    cur_toks.reserve(size_t(cfg_.max_slots));
    bool any_cpu = false;
    bool any_guided_constrained = false;
    for (int s = 0; s < cfg_.max_slots; ++s) {
        auto& a = slots_[size_t(s)];
        if (!a.active || a.prefilling || a.cur_tok < 0) continue;
        active_slots.push_back(s);
        cur_toks.push_back(a.cur_tok);
        if (a.req->sp.need_cpu_logits()) any_cpu = true;
        if (a.guided_active && !a.guided.is_unconstrained()) {
            any_guided_constrained = true;
            any_cpu = true;
        }
    }
    if (active_slots.empty()) return;

    int max_pos = 0;
    for (int s : active_slots) max_pos = std::max(max_pos, int(backend_.slot_position(s)));
    const int gamma = spec_hyst_.select_gamma(int(active_slots.size()), max_pos);
    const bool spec_on = (backend_.capabilities().supports_speculative_decode || backend_.spec_depth() > 0);
    if (gamma > 0 && spec_on && !any_guided_constrained) {
        bool all_ok = true;
        std::vector<uint32_t> rem_vec;
        std::vector<BackendSamplingConfig> scfgs;
        rem_vec.reserve(active_slots.size());
        scfgs.reserve(active_slots.size());
        for (int s : active_slots) {
            auto& a = slots_[size_t(s)];
            auto req = a.req;
            const int rem_toks = a.max_tokens - a.gen_count;
            const int sl_pos = int(backend_.slot_position(s));
            const int rem_kv = cfg_.kv_cap - sl_pos;
            const bool no_logprobs = req->sp.want_logprobs == 0 && req->req_logprobs == 0 &&
                                     req->req_prompt_logprobs < 0;
            if (req->sp.has_penalties() || !no_logprobs || rem_toks < 2 ||
                rem_kv < (gamma + 2) || !backend_.slot_spec_ready(s)) {
                all_ok = false;
                break;
            }
            rem_vec.push_back(uint32_t(rem_toks));
            scfgs.push_back(BackendSamplingConfig{req->sp.temperature, req->sp.top_k, req->sp.top_p,
                                                  req->next_seed(), req->sp.min_p});
        }
        if (all_ok) {
            DecodeBatchRequest dbr{};
            dbr.slots = active_slots;
            dbr.cur_tokens = cur_toks;
            dbr.rem_tokens = std::move(rem_vec);
            dbr.sampling = std::move(scfgs);
            dbr.want_logits = false;
            dbr.spec_gamma = gamma;
            DecodeBatchResult dbres{};
            try {
                backend_.decode_batch(dbr, dbres);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[serving_engine] speculative decode_batch failed: %s\n", e.what());
                for (int s : active_slots) finish_slot(s, -1, "abort", 0.0f);
                return;
            }
            if (dbres.used_spec) {
                const size_t B = active_slots.size();
                uint64_t total_emitted = 0;
                for (size_t i = 0; i < B && i < dbres.bursts.size(); ++i) {
                    total_emitted += uint64_t(dbres.bursts[i].size());
                }
                const double acc_rate =
                    (dbres.drafted > 0u) ? (double(dbres.accepted) / double(dbres.drafted)) : 0.0;
                spec_hyst_.record_accept_v2(double(total_emitted) / double(B), acc_rate, gamma);
                decode_steps_total_.fetch_add(1, std::memory_order_relaxed);
                spec_steps_total_.fetch_add(uint64_t(B), std::memory_order_relaxed);
                spec_drafted_total_.fetch_add(uint64_t(dbres.drafted), std::memory_order_relaxed);
                spec_accepted_total_.fetch_add(total_emitted > B ? (total_emitted - B) : 0u,
                                               std::memory_order_relaxed);
                spec_emitted_tokens_total_.fetch_add(total_emitted, std::memory_order_relaxed);
                for (size_t i = 0; i < B; ++i) {
                    const int s = active_slots[i];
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
                        deliver_token(s, dbres.bursts[i][j], 0.0f);
                    }
                }
                return;
            }
        }
    }

    // Wave M5-P0.2: on-device sampling hook. When the backend supports on-device sampling
    // and every active slot needs no host-side logits (no penalties, no logprobs, no prompt
    // logprobs, no guided constraint), ship the per-slot sampling config + seed with the
    // decode batch and consume dbres.next_tokens directly instead of downloading logits.
    bool use_dev_sample = any_cpu && !any_guided_constrained &&
                          backend_.capabilities().supports_on_device_sampling;
    if (use_dev_sample) {
        for (int s : active_slots) {
            const auto& req = slots_[size_t(s)].req;
            if (req->sp.has_penalties() || req->sp.want_logprobs != 0u ||
                req->req_logprobs != 0 || req->req_prompt_logprobs >= 0) {
                use_dev_sample = false;
                break;
            }
        }
    }

    DecodeBatchRequest dbr{};
    dbr.slots = active_slots;
    dbr.cur_tokens = cur_toks;
    if (use_dev_sample) {
        dbr.sampling.reserve(active_slots.size());
        for (int s : active_slots) {
            const auto& req = slots_[size_t(s)].req;
            dbr.sampling.push_back(BackendSamplingConfig{req->sp.temperature, req->sp.top_k,
                                                         req->sp.top_p, req->next_seed(), req->sp.min_p});
        }
        dbr.want_logits = false;
    } else {
        dbr.want_logits = any_cpu;
    }
    dbr.spec_gamma = 0;
    DecodeBatchResult dbres{};
    try {
        backend_.decode_batch(dbr, dbres);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[serving_engine] decode_batch failed: %s\n", e.what());
        for (int s : active_slots) finish_slot(s, -1, "abort", 0.0f);
        return;
    }
    decode_steps_total_.fetch_add(1, std::memory_order_relaxed);

    const size_t V = size_t(std::max(0, backend_.capabilities().vocab_size));
    for (size_t i = 0; i < active_slots.size(); ++i) {
        const int s = active_slots[i];
        auto& a = slots_[size_t(s)];
        if (!a.active) continue;
        if (a.req->cancelled.load(std::memory_order_acquire)) {
            finish_slot(s, -1, "abort", 0.0f);
            continue;
        }
        int32_t tok = -1;
        float lp = 0.0f;
        if (any_cpu && !use_dev_sample) {
            if (V == 0u || dbres.logits.size() < (i + 1) * V) {
                finish_slot(s, -1, "abort", 0.0f);
                continue;
            }
            float* row = dbres.logits.data() + i * V;
            const bool slot_guided = a.guided_active && !a.guided.is_unconstrained();
            if (a.req->sp.need_cpu_logits() || slot_guided) {
                tok = serving_sample_logits(row, V, a.req->sp, a.req->prompt_ids, a.gen_ids,
                                            a.req->next_seed(),
                                            a.req->sp.want_logprobs ? &lp : nullptr,
                                            slot_guided ? &a.guided : nullptr, &guided_stats_);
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
                if (a.prefill_off == 0u && a.prompt_len <= 256u) has_short_waiting = true;
            } else if (a.cur_tok >= 0) {
                ++n_decoding;
            }
        }

        std::vector<int> short_batch;
        if (pf_slot >= 0 && backend_.supports_prefill_batch()) {
            size_t short_batch_toks = 0u;
            for (int off = 0; off < cfg_.max_slots && short_batch.size() < cfg_.short_batch_max_slots; ++off) {
                const int s = (pf_rr_ + off) % cfg_.max_slots;
                const auto& a = slots_[size_t(s)];
                if (!a.active || !a.prefilling) continue;
                if (a.prefill_reset_done || a.prefill_off != 0u) continue;
                if (a.prompt_len < 1u || a.prompt_len > cfg_.short_batch_max_prompt) continue;
                if (a.vl_mm || a.req->req_prompt_logprobs >= 0) continue;
                bool pfx_hit = false;
                if (a.prompt_len >= 32u) {
                    try {
                        PrefixTransferRequest mr{};
                        mr.mode = PrefixTransferMode::Match;
                        mr.slot = s;
                        mr.prompt_ids = a.req->prompt_ids.data();
                        mr.n_prompt_ids = a.prompt_len - 1u;
                        mr.vl_prefix_spans = a.req->vl_prefix_spans.empty() ? nullptr : a.req->vl_prefix_spans.data();
                        mr.n_vl_prefix_spans = a.req->vl_prefix_spans.size();
                        PrefixTransferResult mres{};
                        backend_.prefix_capture_restore(mr, mres);
                        pfx_hit = (mres.ok && mres.matched_len > 0u);
                    } catch (const std::exception&) {
                        pfx_hit = false;
                    }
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
            if (pf_slot >= 0 && cfg_.prefill_share_pct > 0) {
                const double ratio =
                    double(cfg_.prefill_share_pct) / double(100 - cfg_.prefill_share_pct);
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
