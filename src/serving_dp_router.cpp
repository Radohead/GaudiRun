// SPDX-License-Identifier: Apache-2.0
// Layer 2: Model-agnostic DP replica Unix socket IPC bridge & prefix-affinity DP router.
#include "g2m/serving_dp_router.hpp"
#include "g2m/serving_supervisor.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <deque>
#include <limits>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#include <utility>

namespace g2m {
namespace {

uint32_t dp_reason_to_code(const std::string& r) noexcept {
    if (r == "stop") return 0u;
    if (r == "length") return 1u;
    if (r == "tool_calls") return 3u;
    return 2u;
}

const char* dp_code_to_reason(uint32_t c) noexcept {
    switch (c) {
        case 0u: return "stop";
        case 1u: return "length";
        case 3u: return "tool_calls";
        default: return "abort";
    }
}

}  // namespace

bool dp_sock_write_all(int fd, const void* data, size_t bytes) noexcept {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    size_t off = 0u;
    while (off < bytes) {
        const ssize_t n = ::send(fd, p + off, bytes - off, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        off += size_t(n);
    }
    return true;
}

bool dp_sock_read_all(int fd, void* data, size_t bytes) noexcept {
    uint8_t* p = static_cast<uint8_t*>(data);
    size_t off = 0u;
    while (off < bytes) {
        const ssize_t n = ::recv(fd, p + off, bytes - off, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        off += size_t(n);
    }
    return true;
}

void run_dp_replica_bridge(ServingEngine& engine,
                           int data_fd,
                           int vis_fd,
                           DpReplicaStats& stats,
                           std::atomic<uint32_t>& shutdown_req,
                           int group_id,
                           std::atomic<uint32_t>* local_sig_cnt,
                           int parent_pid) {
    auto should_force_abort = [&]() noexcept -> bool {
        if (shutdown_req.load(std::memory_order_acquire) != 0u) return true;
        if (local_sig_cnt && local_sig_cnt->load(std::memory_order_acquire) >= 2u) return true;
        if (parent_pid > 0 && ::kill(pid_t(parent_pid), 0) != 0 && errno == ESRCH) return true;
        return false;
    };
    std::atomic<bool> stop_stats{false};
    std::thread stats_thr([&]() {
        while (!stop_stats.load(std::memory_order_acquire)) {
            engine.export_dp_stats(stats);
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    });

    std::thread vis_thr;
    if (group_id == 0 && vis_fd >= 0) {
        vis_thr = std::thread([&]() {
            for (;;) {
                uint32_t n_specs = 0u;
                if (!dp_sock_read_all(vis_fd, &n_specs, sizeof(n_specs))) break;
                std::vector<VisionImageReqSpec> specs(n_specs);
                bool read_ok = true;
                for (uint32_t i = 0u; i < n_specs; ++i) {
                    int32_t max_tok = 0;
                    uint32_t ulen = 0u;
                    if (!dp_sock_read_all(vis_fd, &max_tok, sizeof(max_tok)) ||
                        !dp_sock_read_all(vis_fd, &ulen, sizeof(ulen))) {
                        read_ok = false;
                        break;
                    }
                    std::string url(ulen, '\0');
                    if (ulen > 0u && !dp_sock_read_all(vis_fd, url.data(), ulen)) {
                        read_ok = false;
                        break;
                    }
                    specs[i] = VisionImageReqSpec{std::move(url), max_tok};
                }
                if (!read_ok) break;
                std::vector<VisionEncodedSpan> out_spans;
                std::string err, used_ep;
                int http_st = 500;
                bool allow_fb = false;
                const bool ok =
                    engine.encode_vision_rpc(specs, out_spans, err, http_st, used_ep, allow_fb);
                const uint8_t ok_u8 = ok ? 1u : 0u;
                const uint8_t fb_u8 = allow_fb ? 1u : 0u;
                const int32_t st_i32 = int32_t(http_st);
                const uint32_t elen = uint32_t(err.size());
                const uint32_t nsp = ok ? uint32_t(out_spans.size()) : 0u;
                auto release_unsent_spans = [&]() {
                    if (out_spans.empty()) return;
                    auto vc = engine.vision_client();
                    if (!vc) return;
                    std::vector<std::string> paths;
                    paths.reserve(out_spans.size());
                    for (const auto& sp : out_spans) {
                        if (!sp.shm_path.empty()) paths.push_back(sp.shm_path);
                    }
                    if (!paths.empty()) vc->release_spans("", paths);
                };
                if (!dp_sock_write_all(vis_fd, &ok_u8, 1u) ||
                    !dp_sock_write_all(vis_fd, &fb_u8, 1u) ||
                    !dp_sock_write_all(vis_fd, &st_i32, sizeof(st_i32)) ||
                    !dp_sock_write_all(vis_fd, &elen, sizeof(elen)) ||
                    (elen > 0u && !dp_sock_write_all(vis_fd, err.data(), elen)) ||
                    !dp_sock_write_all(vis_fd, &nsp, sizeof(nsp))) {
                    release_unsent_spans();
                    break;
                }
                bool wr_ok = true;
                for (uint32_t i = 0u; i < nsp; ++i) {
                    const auto& sp = out_spans[i];
                    const uint8_t chit = sp.cache_hit ? 1u : 0u;
                    const uint32_t plen = uint32_t(sp.shm_path.size());
                    if (!dp_sock_write_all(vis_fd, &sp.n_tokens, sizeof(sp.n_tokens)) ||
                        !dp_sock_write_all(vis_fd, &sp.n_bytes, sizeof(sp.n_bytes)) ||
                        !dp_sock_write_all(vis_fd, sp.sha256, 32u) ||
                        !dp_sock_write_all(vis_fd, &chit, 1u) ||
                        !dp_sock_write_all(vis_fd, &plen, sizeof(plen)) ||
                        (plen > 0u && !dp_sock_write_all(vis_fd, sp.shm_path.data(), plen))) {
                        wr_ok = false;
                        break;
                    }
                }
                if (!wr_ok) {
                    release_unsent_spans();
                    break;
                }
            }
        });
    }

    std::mutex tx_mu;
    std::mutex act_mu;
    std::condition_variable fwds_cv;
    int active_fwds = 0;
    std::unordered_map<uint64_t, std::shared_ptr<FrontendRequest>> active_map;

    // Persistent forwarder worker pool. Workers are pre-warmed before `stats.ready` is published,
    // so live serving never pays OS thread-creation jitter on the token forwarding hot path.
    constexpr size_t kInitialFwdWorkers = 16u;
    constexpr size_t kFwdBatchMax = 16u;
    struct FwdJob {
        uint64_t parent_rid = 0;
        std::shared_ptr<FrontendRequest> lreq;
    };
    std::mutex pool_mu;
    std::condition_variable pool_cv;
    std::deque<FwdJob> pending_jobs;
    size_t idle_workers = 0;
    bool pool_stop = false;
    std::vector<std::thread> fwd_pool;

    auto send_tok_frame = [&](const DpTokenHdr& th, const std::vector<PromptTokenLogprob>* plps) -> bool {
        std::lock_guard<std::mutex> lk(tx_mu);
        const uint32_t op = kDpOpToken;
        if (!dp_sock_write_all(data_fd, &op, sizeof(op)) ||
            !dp_sock_write_all(data_fd, &th, sizeof(th))) {
            return false;
        }
        if (plps && !plps->empty() &&
            !dp_sock_write_all(data_fd, plps->data(), plps->size() * sizeof(PromptTokenLogprob))) {
            return false;
        }
        return true;
    };

    // Writes a whole coalesced burst of token frames under ONE tx_mu acquisition.
    using FwdFrame = std::pair<DpTokenHdr, const std::vector<PromptTokenLogprob>*>;
    auto send_tok_batch = [&](const std::vector<FwdFrame>& frames) -> bool {
        std::lock_guard<std::mutex> lk(tx_mu);
        const uint32_t op = kDpOpToken;
        for (const FwdFrame& fr : frames) {
            const DpTokenHdr& th = fr.first;
            const std::vector<PromptTokenLogprob>* plps = fr.second;
            if (!dp_sock_write_all(data_fd, &op, sizeof(op)) ||
                !dp_sock_write_all(data_fd, &th, sizeof(th))) {
                return false;
            }
            if (plps && !plps->empty() &&
                !dp_sock_write_all(data_fd, plps->data(), plps->size() * sizeof(PromptTokenLogprob))) {
                return false;
            }
        }
        return true;
    };

    // Persistent worker: wait for a job, forward its token stream until the request is done,
    // release the active bookkeeping, then wait for the next job.
    auto fwd_worker_fn = [&]() {
        for (;;) {
            FwdJob job;
            {
                std::unique_lock<std::mutex> lk(pool_mu);
                ++idle_workers;
                pool_cv.wait(lk, [&]() { return !pending_jobs.empty() || pool_stop; });
                --idle_workers;
                if (pending_jobs.empty() && pool_stop) return;
                job = std::move(pending_jobs.front());
                pending_jobs.pop_front();
            }
            const std::shared_ptr<FrontendRequest>& lreq = job.lreq;
            std::vector<std::pair<int32_t, float>> batch;
            std::vector<FwdFrame> frames;
            batch.reserve(kFwdBatchMax);
            frames.reserve(kFwdBatchMax);
            for (;;) {
                batch.clear();
                frames.clear();
                bool is_done = false;
                std::string reason;
                {
                    std::unique_lock<std::mutex> ul(lreq->mu);
                    lreq->cv.wait(ul, [&]() { return !lreq->out_q.empty() || lreq->finished; });
                    // Coalesce up to kFwdBatchMax buffered tokens (MTP bursts) per lock acquisition.
                    while (!lreq->out_q.empty() && batch.size() < kFwdBatchMax) {
                        const int32_t tok = lreq->out_q.front();
                        lreq->out_q.pop_front();
                        const float lp = lreq->out_lp_q.empty() ? 0.0f : lreq->out_lp_q.front();
                        if (!lreq->out_lp_q.empty()) lreq->out_lp_q.pop_front();
                        batch.emplace_back(tok, lp);
                    }
                    is_done = lreq->finished && lreq->out_q.empty();
                    if (is_done) reason = lreq->finish_reason;
                }
                const int32_t cached_tok = lreq->cached_prompt_tokens.load(std::memory_order_acquire);
                const uint8_t cache_src = lreq->cache_source.load(std::memory_order_acquire);
                const uint8_t stage_used = lreq->prefill_stage_used.load(std::memory_order_acquire) ? 1u : 0u;
                const uint64_t queue_wait_us = lreq->queue_wait_us.load(std::memory_order_acquire);
                const uint64_t restore_us = lreq->restore_us.load(std::memory_order_acquire);
                const uint64_t stage_upload_us = lreq->stage_upload_us.load(std::memory_order_acquire);
                const uint64_t tail_prefill_us = lreq->tail_prefill_us.load(std::memory_order_acquire);
                const uint64_t post_restore_gap_us = lreq->post_restore_gap_us.load(std::memory_order_acquire);
                const uint64_t dec_steps_seen = lreq->dec_steps_seen.load(std::memory_order_acquire);
                const uint64_t dec_act_sum = lreq->dec_act_sum.load(std::memory_order_acquire);
                const uint64_t pf_stolen_us = lreq->pf_stolen_us.load(std::memory_order_acquire);
                const int err_http_i = lreq->error_http_status.load(std::memory_order_acquire);
                const uint16_t err_http =
                    (err_http_i > 0 && err_http_i <= 65535) ? uint16_t(err_http_i) : uint16_t(0u);
                // Export stats BEFORE the final done=1 frame so `total_gen_tokens` is final there.
                if (is_done) engine.export_dp_stats(stats);
                if (batch.empty()) {
                    // Finished without a trailing token: emit a single done frame.
                    DpTokenHdr th{};
                    th.req_id = job.parent_rid;
                    th.tok = -1;
                    th.lp = 0.0f;
                    th.cached_tokens = cached_tok;
                    th.done = 1u;
                    th.reason_code = dp_reason_to_code(reason);
                    th.n_plp = uint32_t(lreq->prompt_lps.size());
                    th.cache_source = cache_src;
                    th.prefill_stage_used = stage_used;
                    th.queue_wait_us = queue_wait_us;
                    th.restore_us = restore_us;
                    th.stage_upload_us = stage_upload_us;
                    th.tail_prefill_us = tail_prefill_us;
                    th.post_restore_gap_us = post_restore_gap_us;
                    th.error_http_status = err_http;
                    th.dec_steps_seen = dec_steps_seen;
                    th.dec_act_sum = dec_act_sum;
                    th.pf_stolen_us = pf_stolen_us;
                    frames.emplace_back(th, &lreq->prompt_lps);
                } else {
                    for (size_t i = 0u; i < batch.size(); ++i) {
                        const bool frame_done = is_done && (i + 1u == batch.size());
                        DpTokenHdr th{};
                        th.req_id = job.parent_rid;
                        th.tok = batch[i].first;
                        th.lp = batch[i].second;
                        th.cached_tokens = cached_tok;
                        th.done = frame_done ? 1u : 0u;
                        th.reason_code = frame_done ? dp_reason_to_code(reason) : 0u;
                        th.n_plp = frame_done ? uint32_t(lreq->prompt_lps.size()) : 0u;
                        th.cache_source = cache_src;
                        th.prefill_stage_used = stage_used;
                        th.queue_wait_us = queue_wait_us;
                        th.restore_us = restore_us;
                        th.stage_upload_us = stage_upload_us;
                        th.tail_prefill_us = tail_prefill_us;
                        th.post_restore_gap_us = post_restore_gap_us;
                        th.error_http_status = err_http;
                        th.dec_steps_seen = dec_steps_seen;
                        th.dec_act_sum = dec_act_sum;
                        th.pf_stolen_us = pf_stolen_us;
                        frames.emplace_back(th, frame_done ? &lreq->prompt_lps : nullptr);
                    }
                }
                // If the parent closed data_fd (hard abort/shutdown), cancel the in-flight request so
                // forwarders and engine drain do not wait indefinitely on a long generation.
                if (!send_tok_batch(frames)) {
                    lreq->cancelled.store(true, std::memory_order_release);
                    engine.wake_scheduler();
                }
                if (is_done) break;
            }
            {
                std::lock_guard<std::mutex> lk(act_mu);
                active_map.erase(job.parent_rid);
                --active_fwds;
            }
            fwds_cv.notify_all();
        }
    };

    // Pre-warm the pool BEFORE publishing `stats.ready`, so replica readiness guarantees every
    // forwarder worker is already alive and parked on pool_cv.
    fwd_pool.reserve(kInitialFwdWorkers);
    for (size_t i = 0u; i < kInitialFwdWorkers; ++i) {
        fwd_pool.emplace_back(fwd_worker_fn);
    }
    engine.export_dp_stats(stats);
    stats.ready.store(1u, std::memory_order_release);

    for (;;) {
        if (should_force_abort()) break;
        struct pollfd pfd{};
        pfd.fd = data_fd;
        pfd.events = POLLIN;
        const int prc = ::poll(&pfd, 1, 50);
        if (prc == 0) {
            // Keep live prefill gauges (prefilling_requests / active_prefill_tokens_{done,total})
            // fresh during long prefills in DP mode.
            engine.export_dp_stats(stats);
            continue;
        }
        if (prc < 0) {
            if (errno == EINTR) continue;
            break;
        }
        uint32_t op = 0u;
        if (!dp_sock_read_all(data_fd, &op, sizeof(op))) break;
        if (op == kDpOpDrain) {
            break;
        } else if (op == kDpOpCancel) {
            uint64_t rid = 0u;
            if (!dp_sock_read_all(data_fd, &rid, sizeof(rid))) break;
            std::lock_guard<std::mutex> lk(act_mu);
            const auto it = active_map.find(rid);
            if (it != active_map.end()) {
                it->second->cancelled.store(true, std::memory_order_release);
            }
        } else if (op == kDpOpSubmit) {
            DpSubmitHdr hdr{};
            if (!dp_sock_read_all(data_fd, &hdr, sizeof(hdr))) break;
            auto lreq = std::make_shared<FrontendRequest>();
            lreq->prompt_ids.resize(hdr.n_prompt);
            if (hdr.n_prompt > 0u &&
                !dp_sock_read_all(data_fd, lreq->prompt_ids.data(),
                                  size_t(hdr.n_prompt) * sizeof(int32_t))) {
                break;
            }
            lreq->vl_rpc_spans.resize(hdr.n_vl_rpc);
            if (hdr.n_vl_rpc > 0u &&
                !dp_sock_read_all(data_fd, lreq->vl_rpc_spans.data(),
                                  size_t(hdr.n_vl_rpc) * sizeof(RpcVlSpan))) {
                break;
            }
            lreq->vl_prefix_spans.resize(hdr.n_vl_prefix);
            if (hdr.n_vl_prefix > 0u &&
                !dp_sock_read_all(data_fd, lreq->vl_prefix_spans.data(),
                                  size_t(hdr.n_vl_prefix) * sizeof(VlPrefixSpan))) {
                break;
            }
            lreq->stop_seqs.reserve(hdr.n_stops);
            bool st_ok = true;
            for (uint32_t i = 0u; i < hdr.n_stops; ++i) {
                uint32_t sl = 0u;
                if (!dp_sock_read_all(data_fd, &sl, sizeof(sl))) {
                    st_ok = false;
                    break;
                }
                std::string s(sl, '\0');
                if (sl > 0u && !dp_sock_read_all(data_fd, s.data(), sl)) {
                    st_ok = false;
                    break;
                }
                lreq->stop_seqs.push_back(std::move(s));
            }
            if (!st_ok) break;
            if (hdr.guided_spec_bytes > 0u) {
                lreq->guided_wire_spec.resize(hdr.guided_spec_bytes);
                if (!dp_sock_read_all(data_fd, lreq->guided_wire_spec.data(), hdr.guided_spec_bytes)) {
                    break;
                }
            }
            lreq->max_tokens = hdr.max_tokens;
            lreq->req_prompt_logprobs = hdr.req_prompt_logprobs;
            lreq->req_logprobs = hdr.req_logprobs;
            lreq->ignore_eos = (hdr.flags & 1u) != 0u;
            lreq->enable_thinking = (hdr.flags & 2u) != 0u;
            lreq->parse_tools = (hdr.flags & 4u) != 0u;
            lreq->parallel_tool_calls = (hdr.flags & 8u) != 0u;
            lreq->sp.want_logprobs = (hdr.flags & 16u) != 0u ? 1u : 0u;
            lreq->guided_need_tok0 = (hdr.flags & 32u) != 0u;
            lreq->sp.temperature = hdr.temperature;
            lreq->sp.top_p = hdr.top_p;
            lreq->sp.min_p = hdr.min_p;
            lreq->sp.top_k = hdr.top_k;
            lreq->sp.repetition_penalty = hdr.repetition_penalty;
            lreq->sp.presence_penalty = hdr.presence_penalty;
            lreq->sp.frequency_penalty = hdr.frequency_penalty;
            lreq->sp.seed = hdr.seed;
            lreq->rng_state = hdr.seed ? hdr.seed : 1ull;

            std::string err;
            int hst = 500;
            if (!engine.submit_request(lreq, err, hst)) {
                DpTokenHdr th{};
                th.req_id = hdr.req_id;
                th.tok = -1;
                th.done = 1u;
                th.reason_code = 2u;
                th.error_http_status = (hst >= 400 && hst <= 65535) ? uint16_t(hst) : uint16_t(0u);
                send_tok_frame(th, nullptr);
                continue;
            }
            {
                std::lock_guard<std::mutex> lk(act_mu);
                active_map[hdr.req_id] = lreq;
                ++active_fwds;
            }
            {
                std::lock_guard<std::mutex> lk(pool_mu);
                pending_jobs.push_back(FwdJob{hdr.req_id, std::move(lreq)});
                if (idle_workers < pending_jobs.size()) {
                    // Queued jobs exceed parked workers: grow the pool lazily (no starvation at C > 64).
                    try {
                        fwd_pool.emplace_back(fwd_worker_fn);
                    } catch (...) {
                        // Thread creation exhausted; existing workers still drain the queue.
                    }
                }
            }
            pool_cv.notify_one();
        }
    }

    engine.begin_drain();
    {
        bool aborted_active = false;
        std::unique_lock<std::mutex> lk(act_mu);
        while (active_fwds > 0) {
            if (!aborted_active && should_force_abort()) {
                aborted_active = true;
                for (auto& kv : active_map) {
                    if (kv.second) kv.second->cancelled.store(true, std::memory_order_release);
                }
                engine.wake_scheduler();
            }
            fwds_cv.wait_for(lk, std::chrono::milliseconds(50), [&]() { return active_fwds == 0; });
        }
    }
    {
        std::lock_guard<std::mutex> lk(pool_mu);
        pool_stop = true;
    }
    pool_cv.notify_all();
    for (auto& t : fwd_pool) {
        if (t.joinable()) t.join();
    }
    fwd_pool.clear();
    if (vis_fd >= 0) ::shutdown(vis_fd, SHUT_RDWR);
    if (vis_thr.joinable()) vis_thr.join();
    if (vis_fd >= 0) ::close(vis_fd);
    engine.export_dp_stats(stats);
    stop_stats.store(true, std::memory_order_release);
    if (stats_thr.joinable()) stats_thr.join();
    engine.shutdown();
    ::close(data_fd);
}

DpRouterServingBackend::DpRouterServingBackend(const DpRouterConfig& cfg,
                                               const Tokenizer& tok,
                                               const ChatCodec& codec,
                                               const GuidedVocabIndex* guided_vocab,
                                               std::vector<int> data_fds,
                                               int vis_fd,
                                               DpSharedBoard* board)
    : cfg_(cfg),
      tok_(tok),
      codec_(codec),
      guided_vocab_(guided_vocab),
      data_fds_(std::move(data_fds)),
      vis_fd_(vis_fd),
      board_(board) {
    cfg_.frontend.guided_decoding_enabled = (guided_vocab_ != nullptr && guided_vocab_->ready());
    if (cfg_.code_pool_soft_bytes > 0u && cfg_.code_pool_hard_bytes > 0u) {
        code_pool_hyst_ = CodePoolHysteresis::with_watermarks(cfg_.code_pool_soft_bytes,
                                                             cfg_.code_pool_hard_bytes);
    }
    if (!cfg_.roce_sysfs_dir.empty()) {
        roce_monitor_ = std::make_unique<RoceHealthMonitor>(
            cfg_.roce_sysfs_dir, RoceHealthMonitor::kDefaultRefreshIntervalMs, cfg_.roce_modules);
        roce_monitor_->start_background();
    }
    vision_ = std::make_shared<VisionPipeline>();
    if (vis_fd_ >= 0 && cfg_.use_hpu_vision_rpc) {
        const int tmo_ms = (cfg_.vision_timeout_ms > 0) ? cfg_.vision_timeout_ms : 180000;
        struct timeval tv{};
        tv.tv_sec = tmo_ms / 1000;
        tv.tv_usec = (tmo_ms % 1000) * 1000;
        (void)::setsockopt(vis_fd_, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        (void)::setsockopt(vis_fd_, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
        vision_->init_local_hook(
            cfg_.vision_fallback_endpoint, cfg_.vision_timeout_ms, cfg_.vision_hidden_dim,
            [this](const std::vector<VisionImageReqSpec>& specs,
                   std::vector<VisionEncodedSpan>& out_spans,
                   std::string& err, int& out_http_status,
                   std::string& used_endpoint, bool& allow_sidecar_fallback) {
                return rpc_hpu_vision(specs, out_spans, err, out_http_status,
                                      used_endpoint, allow_sidecar_fallback);
            },
            "hpu", "hpu-direct-scal");
    } else {
        vision_->init_sidecar(cfg_.vision_primary_endpoint, cfg_.vision_fallback_endpoint,
                              cfg_.vision_timeout_ms, cfg_.vision_hidden_dim);
    }
    vision_client_ = vision_->client();

    const int D = cfg_.topo.dp_size;
    tx_mus_ = std::make_unique<std::mutex[]>(size_t(D));
    in_flight_.assign(size_t(D), 0);
    reader_threads_.reserve(size_t(D));
    for (int g = 0; g < D; ++g) {
        reader_threads_.emplace_back([this, g]() { reader_loop(g); });
    }
    cancel_thread_ = std::thread([this]() { cancel_loop(); });
}

DpRouterServingBackend::~DpRouterServingBackend() {
    shutdown();
}

bool DpRouterServingBackend::validate_guided_spec(const std::string& wire_spec, std::string& err_msg) {
    if (!guided_vocab_ || !guided_vocab_->ready()) {
        err_msg = "guided decoding is not enabled on this server";
        return false;
    }
    CompiledGuidedGrammar check;
    return grammar_cache_.get_or_compile(wire_spec, *guided_vocab_, check, err_msg);
}

bool DpRouterServingBackend::submit_request(std::shared_ptr<FrontendRequest> req,
                                            std::string& err_msg,
                                            int& http_status) {
    if (draining_.load(std::memory_order_acquire) || stop_.load(std::memory_order_acquire)) {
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

    const int D = cfg_.topo.dp_size;
    int chosen = 0;
    uint64_t rid = 0u;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (draining_.load(std::memory_order_acquire) || stop_.load(std::memory_order_acquire)) {
            err_msg = "Server is shutting down";
            http_status = 503;
            return false;
        }
        int total_in = 0;
        int min_load = std::numeric_limits<int>::max();
        for (int g = 0; g < D; ++g) {
            total_in += in_flight_[size_t(g)];
            min_load = std::min(min_load, in_flight_[size_t(g)]);
        }
        if (cfg_.frontend.max_queue > 0 && total_in >= cfg_.frontend.max_conc + cfg_.frontend.max_queue) {
            counters_.req_rejected_429.fetch_add(1, std::memory_order_relaxed);
            err_msg = "server queue full";
            http_status = 429;
            return false;
        }
        bool have_aff = false;
        int pref_g = -1;
        uint64_t aff_key = 0u;
        if (req->prompt_ids.size() >= 256u) {
            const PrefixHash128 h = PrefixHash128::advance_range(
                PrefixHash128::seed(), req->prompt_ids.data(), 0, 256, &req->vl_prefix_spans);
            aff_key = h.h1 ^ (h.h2 * 0x9e3779b97f4a7c15ull);
            have_aff = true;
            const auto ait = aff_map_.find(aff_key);
            if (ait != aff_map_.end()) pref_g = ait->second;
        }
        if (pref_g >= 0 && pref_g < D &&
            in_flight_[size_t(pref_g)] <= min_load + 1 &&
            in_flight_[size_t(pref_g)] < cfg_.slots_per_replica * 2) {
            chosen = pref_g;
        } else {
            int best_g = rr_ % D;
            int best_l = in_flight_[size_t(best_g)];
            for (int off = 1; off < D; ++off) {
                const int g = (rr_ + off) % D;
                if (in_flight_[size_t(g)] < best_l) {
                    best_l = in_flight_[size_t(g)];
                    best_g = g;
                }
            }
            chosen = best_g;
            rr_ = (chosen + 1) % D;
        }
        if (have_aff) {
            if (aff_map_.size() > 4096u) aff_map_.clear();
            aff_map_[aff_key] = chosen;
        }
        rid = counters_.req_counter.fetch_add(1, std::memory_order_relaxed) + 1;
        req->id = rid;
        req->rng_state ^= (rid * 0x9e3779b97f4a7c15ull);
        active_[rid] = ActiveEntry{req, chosen, false};
        ++in_flight_[size_t(chosen)];
        counters_.active_gauge.fetch_add(1, std::memory_order_relaxed);
    }

    DpSubmitHdr hdr{};
    hdr.req_id = rid;
    hdr.max_tokens = req->max_tokens;
    hdr.req_prompt_logprobs = req->req_prompt_logprobs;
    hdr.req_logprobs = req->req_logprobs;
    hdr.flags = (req->ignore_eos ? 1u : 0u) |
                (req->enable_thinking ? 2u : 0u) |
                (req->parse_tools ? 4u : 0u) |
                (req->parallel_tool_calls ? 8u : 0u) |
                (req->sp.want_logprobs ? 16u : 0u) |
                (req->guided_need_tok0 ? 32u : 0u);
    hdr.temperature = req->sp.temperature;
    hdr.top_p = req->sp.top_p;
    hdr.min_p = req->sp.min_p;
    hdr.top_k = req->sp.top_k;
    hdr.repetition_penalty = req->sp.repetition_penalty;
    hdr.presence_penalty = req->sp.presence_penalty;
    hdr.frequency_penalty = req->sp.frequency_penalty;
    hdr.seed = req->rng_state;
    hdr.n_prompt = uint32_t(req->prompt_ids.size());
    hdr.n_vl_rpc = uint32_t(req->vl_rpc_spans.size());
    hdr.n_vl_prefix = uint32_t(req->vl_prefix_spans.size());
    hdr.n_stops = uint32_t(req->stop_seqs.size());
    hdr.guided_spec_bytes = uint32_t(req->guided_wire_spec.size());

    bool sent = false;
    {
        std::lock_guard<std::mutex> lk(tx_mus_[size_t(chosen)]);
        const int fd = data_fds_[size_t(chosen)];
        const uint32_t op = kDpOpSubmit;
        sent = dp_sock_write_all(fd, &op, sizeof(op)) &&
               dp_sock_write_all(fd, &hdr, sizeof(hdr)) &&
               dp_sock_write_all(fd, req->prompt_ids.data(), size_t(hdr.n_prompt) * sizeof(int32_t)) &&
               (hdr.n_vl_rpc == 0u ||
                dp_sock_write_all(fd, req->vl_rpc_spans.data(), size_t(hdr.n_vl_rpc) * sizeof(RpcVlSpan))) &&
               (hdr.n_vl_prefix == 0u ||
                dp_sock_write_all(fd, req->vl_prefix_spans.data(),
                                  size_t(hdr.n_vl_prefix) * sizeof(VlPrefixSpan)));
        for (uint32_t i = 0u; sent && i < hdr.n_stops; ++i) {
            const uint32_t sl = uint32_t(req->stop_seqs[i].size());
            sent = dp_sock_write_all(fd, &sl, sizeof(sl)) &&
                   (sl == 0u || dp_sock_write_all(fd, req->stop_seqs[i].data(), sl));
        }
        if (sent && hdr.guided_spec_bytes > 0u) {
            sent = dp_sock_write_all(fd, req->guided_wire_spec.data(), hdr.guided_spec_bytes);
        }
    }
    if (!sent) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            active_.erase(rid);
            if (in_flight_[size_t(chosen)] > 0) --in_flight_[size_t(chosen)];
            counters_.active_gauge.fetch_sub(1, std::memory_order_relaxed);
        }
        err_msg = "DP replica IPC write failed";
        http_status = 503;
        return false;
    }
    http_status = 200;
    return true;
}

ModelsMetadata DpRouterServingBackend::models_metadata() const {
    const AggStats a = aggregate();
    ModelsMetadata m;
    m.served_name = cfg_.frontend.served_name;
    m.ckpt_dir = cfg_.frontend.ckpt_dir;
    m.max_seq_len = cfg_.frontend.max_seq_len;
    m.default_max_tokens = cfg_.frontend.default_max_tokens;
    m.supports_vision = (vision_ != nullptr && vision_->hpu_enabled()) ||
                        (cfg_.use_hpu_vision_rpc && vis_fd_ >= 0) ||
                        (vision_client_ != nullptr && vision_client_->enabled());
    m.supports_video = false;
    m.supports_reasoning = (codec_.think_end_token_id() >= 0);
    m.thinking_levels = {};
    m.supports_prompt_caching = a.pc_enabled;
    m.supports_function_calling = true;
    m.supports_prompt_logprobs = supports_prompt_logprobs();
    m.spec_decoding = a.spec_enabled;
    m.default_temperature = cfg_.frontend.default_temperature;
    m.default_top_p = cfg_.frontend.default_top_p;
    return m;
}

void DpRouterServingBackend::populate_health(ojson& j) const {
    const AggStats a = aggregate();
    const uint64_t cp_cap_eff =
        (a.code_pool_cap_bytes > 0u) ? a.code_pool_cap_bytes : cfg_.code_pool_hard_bytes;
    j["status"] = "ok";
    j["arch"] = cfg_.arch_name;
    j["comm_backend"] = cfg_.comm_backend.empty() ? "single" : cfg_.comm_backend;
    j["world_size"] = cfg_.topo.dp_size * cfg_.topo.tp_size;
    j["topology"] = cfg_.topo.label;
    j["profile"] = cfg_.topo.profile;
    j["dp_size"] = cfg_.topo.dp_size;
    j["tp_size"] = cfg_.topo.tp_size;
    j["max_seq_len"] = cfg_.kv_cap;
    j["max_concurrency"] = cfg_.frontend.max_conc;
    j["active_requests"] = counters_.active_gauge.load(std::memory_order_relaxed);
    j["pending_requests"] = a.pending_reqs;
    j["prefilling_requests"] = a.prefilling_reqs;
    j["active_prefill_tokens_done"] = a.active_prefill_tokens_done;
    j["active_prefill_tokens_total"] = a.active_prefill_tokens_total;
    j["total_requests"] = counters_.req_counter.load(std::memory_order_relaxed);
    j["total_gen_tokens"] = a.gen_tokens;
    j["total_decode_steps"] = a.decode_steps;
    j["guided_decoding"] = cfg_.frontend.guided_decoding_enabled;
    j["mtp_enabled"] = a.spec_enabled;
    j["mtp_depth"] = a.spec_depth;
    j["mtp_steps"] = a.spec_steps;
    j["mtp_drafted"] = a.spec_drafted;
    j["mtp_accepted"] = a.spec_accepted;
    j["mtp_mean_accept"] =
        (a.spec_steps > 0) ? (double(a.spec_accepted + a.spec_steps) / double(a.spec_steps)) : 1.0;
    j["hbm_weights_mib"] = double(a.hbm_weights_bytes) / double(1ull << 20);
    j["hbm_kv_mib"] = double(a.hbm_kv_bytes) / double(1ull << 20);
    j["hbm_free_mib"] = double(a.hbm_free_bytes) / double(1ull << 20);
    j["kv_pool_pages_used"] = a.kv_pages_used;
    j["kv_pool_pages_total"] = a.kv_pages_total;
    j["kv_pool_block_tokens"] = 256u;
    j["code_pool_used_mib"] = double(a.code_pool_bytes) / double(1ull << 20);
    j["code_pool_cap_mib"] = double(a.code_pool_cap_bytes) / double(1ull << 20);
    j["code_pool_evictions"] = a.code_pool_evictions;
    j["code_pool_used_bytes"] = a.code_pool_bytes;
    j["code_pool_cap_bytes"] = cp_cap_eff;
    j["code_pool_soft_mib"] = double(cfg_.code_pool_soft_bytes) / double(1ull << 20);
    j["code_pool_hard_mib"] = double(cfg_.code_pool_hard_bytes) / double(1ull << 20);
    j["kv_pages_used"] = a.kv_pages_used;
    j["kv_pages_total"] = a.kv_pages_total;
    j["guided_steps_total"] = a.guided_steps_total;
    j["guided_fast_accepts_total"] = a.guided_fast_accepts_total;
    j["slot_release_errors"] = a.slot_release_errors;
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
    j["vision_hpu_encodes"] = a.vis_hpu_encodes;
    j["vision_cache_hits"] = a.vis_cache_hits;
    j["vision_cache_misses"] = a.vis_cache_misses;
    j["prefix_cache_enabled"] = a.pc_enabled;
    j["prefix_cache_hits"] = a.pc_hits;
    j["prefix_cache_misses"] = a.pc_misses;
    j["prefix_cache_cached_tokens_total"] = a.pc_cached_tokens;
    j["prefix_cache_used_mib"] = double(a.pc_used_bytes) / double(1ull << 20);
    j["prefix_cache_budget_mib"] = double(a.pc_budget_bytes) / double(1ull << 20);
    j["prefix_cache_blocks"] = a.pc_blocks;
    j["prefix_cache_ckpts"] = a.pc_ckpts;
    j["prefix_disk_hits"] = a.pc_disk_hits;
    j["prefix_disk_writes"] = a.pc_disk_writes;
    j["prefix_disk_corrupt_rejects"] = a.pc_disk_corrupt;
    {
        ojson hbj;
        hbj["weights_bytes"] = a.hbm_weights_bytes;
        hbj["kv_fix_bytes"] = a.hbm_kv_bytes;
        hbj["synapse_free_bytes"] = a.hbm_free_bytes;
        hbj["code_pool_used_bytes"] = a.code_pool_bytes;
        hbj["code_pool_cap_bytes"] = cp_cap_eff;
        hbj["code_pool_evictions"] = a.code_pool_evictions;
        j["hbm_breakdown"] = std::move(hbj);
    }
    const RoceHealthSnapshot roce = effective_roce_snapshot(a);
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
        const SlowPathAlertEval sp_eval = evaluate_router_slowpath(a, roce);
        j["slowpath_degraded"] = sp_eval.degraded;
        ojson sp_arr = ojson::array();
        for (const auto& al : sp_eval.alerts) sp_arr.push_back(al);
        j["slowpath_alerts"] = std::move(sp_arr);
    }
}

void DpRouterServingBackend::append_prometheus_metrics(std::string& out) const {
    const AggStats a = aggregate();
    PrometheusTextWriter pw(out);
    pw.add_u64("g2m_active_requests", "Currently active requests.", "gauge",
               uint64_t(std::max(0, counters_.active_gauge.load(std::memory_order_relaxed))));
    pw.add_u64("g2m_pending_requests", "Currently queued pending requests.", "gauge", a.pending_reqs);
    pw.add_u64("g2m_prefilling_requests", "Currently active requests in prefill phase.", "gauge", a.prefilling_reqs);
    pw.add_u64("g2m_active_prefill_tokens_done", "Completed prompt tokens across active prefilling requests.", "gauge",
               a.active_prefill_tokens_done);
    pw.add_u64("g2m_active_prefill_tokens_total", "Total prompt tokens across active prefilling requests.", "gauge",
               a.active_prefill_tokens_total);
    pw.add_u64("g2m_requests_total", "Total accepted requests.", "counter",
               counters_.req_counter.load(std::memory_order_relaxed));
    pw.add_u64("g2m_requests_rejected_total", "Total rejected requests (HTTP 429).", "counter",
               counters_.req_rejected_429.load(std::memory_order_relaxed));
    pw.add_u64("g2m_generated_tokens_total", "Total generated output tokens.", "counter", a.gen_tokens);
    pw.add_u64("g2m_decode_steps_total", "Total batched decode steps executed.", "counter", a.decode_steps);
    pw.add_u64("g2m_mtp_enabled", "Whether speculative decoding is enabled.", "gauge",
               a.spec_enabled ? 1ull : 0ull);
    pw.add_u64("g2m_mtp_depth", "Configured speculative draft depth.", "gauge", uint64_t(a.spec_depth));
    pw.add_u64("g2m_mtp_steps_total", "Total speculative decode steps.", "counter", a.spec_steps);
    pw.add_u64("g2m_mtp_drafted_total", "Total speculative draft tokens.", "counter", a.spec_drafted);
    pw.add_u64("g2m_mtp_accepted_total", "Total bonus accepted draft tokens.", "counter", a.spec_accepted);
    pw.add_u64("g2m_mtp_emitted_tokens_total", "Total emitted speculative tokens.", "counter", a.spec_emitted);
    pw.add_u64("g2m_hbm_weights_bytes", "HBM weights bytes.", "gauge", a.hbm_weights_bytes);
    pw.add_u64("g2m_hbm_kv_bytes", "HBM KV bytes.", "gauge", a.hbm_kv_bytes);
    pw.add_u64("g2m_hbm_free_bytes", "Minimum free HBM bytes across replicas.", "gauge", a.hbm_free_bytes);
    pw.add_u64("g2m_code_pool_used_bytes", "Max code pool used bytes across replicas.", "gauge",
               a.code_pool_bytes);
    pw.add_u64("g2m_code_pool_cap_bytes", "Effective code pool hard cap in bytes across replicas.", "gauge",
               (a.code_pool_cap_bytes > 0u) ? a.code_pool_cap_bytes : cfg_.code_pool_hard_bytes);
    pw.add_u64("g2m_code_pool_evictions_total", "Total code pool eviction events across replicas.",
               "counter", a.code_pool_evictions);
    pw.add_u64("g2m_kv_pages_used", "Paged KV pool pages currently in use across replicas.", "gauge",
               a.kv_pages_used);
    pw.add_u64("g2m_kv_pages_total", "Paged KV pool total pages across replicas.", "gauge",
               a.kv_pages_total);
    pw.add_u64("g2m_guided_steps_total", "Total guided-decoding token sampling steps across replicas.",
               "counter", a.guided_steps_total);
    pw.add_u64("g2m_guided_fast_accepts_total",
               "Total guided-decoding steps accepted without logit masking across replicas.", "counter",
               a.guided_fast_accepts_total);
    pw.add_u64("g2m_slot_release_errors_total",
               "Total backend release_slot exceptions swallowed by replica finish_slot.", "counter",
               a.slot_release_errors);
    pw.add_u64("g2m_vision_requests_total", "Total vision encode requests.", "counter",
               vision_client_->request_count());
    pw.add_u64("g2m_vision_failovers_total", "Total vision failovers.", "counter",
               vision_client_->failover_count());
    pw.add_u64("g2m_vision_hpu_encodes_total", "Total HPU vision encodes.", "counter", a.vis_hpu_encodes);
    pw.add_u64("g2m_vision_cache_hits_total", "Total HPU vision cache hits.", "counter", a.vis_cache_hits);
    pw.add_u64("g2m_vision_cache_misses_total", "Total HPU vision cache misses.", "counter", a.vis_cache_misses);
    pw.add_u64("g2m_prefix_cache_enabled", "Whether prefix cache is enabled.", "gauge",
               a.pc_enabled ? 1ull : 0ull);
    pw.add_u64("g2m_prefix_cache_hits_total", "Total prefix cache hits.", "counter", a.pc_hits);
    pw.add_u64("g2m_prefix_cache_misses_total", "Total prefix cache misses.", "counter", a.pc_misses);
    pw.add_u64("g2m_prefix_cache_cached_tokens_total", "Total cached prompt tokens.", "counter",
               a.pc_cached_tokens);
    pw.add_u64("g2m_prefix_cache_used_bytes", "Total prefix cache host RAM used bytes.", "gauge",
               a.pc_used_bytes);
    pw.add_u64("g2m_prefix_disk_hits_total", "Total NVMe L2 hits.", "counter", a.pc_disk_hits);
    pw.add_u64("g2m_prefix_disk_writes_total", "Total NVMe L2 writes.", "counter", a.pc_disk_writes);
    pw.add_u64("g2m_prefix_disk_corrupt_rejects_total", "Total NVMe L2 corrupt rejects.", "counter",
               a.pc_disk_corrupt);
    const RoceHealthSnapshot roce = effective_roce_snapshot(a);
    pw.add_u64("g2m_roce_degraded", "Whether the RoCE/HBL NIC fabric is degraded (1) or healthy (0).", "gauge",
               roce.degraded ? 1ull : 0ull);
    pw.add_u64("g2m_roce_uncorrectable_delta", "RoCE uncorrectable hw_counter delta since baseline.", "gauge",
               roce.uncorrectable_delta);
    pw.add_u64("g2m_comm_backend_native", "1 if Native RDMA collective backend is active, 0 otherwise.", "gauge",
               (cfg_.comm_backend == "native") ? 1ull : 0ull);
    {
        const SlowPathAlertEval sp_eval = evaluate_router_slowpath(a, roce);
        pw.add_u64("g2m_slowpath_degraded", "Whether any Layer-2 slow-path degradation alert is active.",
                   "gauge", sp_eval.degraded ? 1ull : 0ull);
        const auto alert_names = slowpath_alert_names();
        out += "# TYPE g2m_slowpath_alert gauge\n";
        for (size_t k = 0; k < kSlowPathAlertCount; ++k) {
            out += "g2m_slowpath_alert{alert=\"";
            out += alert_names[k];
            out += "\"} ";
            out += sp_eval.flags[k] ? "1\n" : "0\n";
        }
        out += "g2m_slowpath_alert{alert=\"slot_release_error\"} ";
        out += (a.slot_release_errors > 0u) ? "1\n" : "0\n";
    }
}

void DpRouterServingBackend::begin_drain() {
    draining_.store(true, std::memory_order_release);
    for (int g = 0; g < cfg_.topo.dp_size; ++g) {
        std::lock_guard<std::mutex> lk(tx_mus_[size_t(g)]);
        const int fd = data_fds_[size_t(g)];
        if (fd >= 0) {
            const uint32_t op = kDpOpDrain;
            (void)dp_sock_write_all(fd, &op, sizeof(op));
        }
    }
}

void DpRouterServingBackend::shutdown() {
    if (shutdown_done_.exchange(true, std::memory_order_acq_rel)) return;
    draining_.store(true, std::memory_order_release);
    stop_.store(true, std::memory_order_release);
    if (board_) board_->shutdown_req.store(1u, std::memory_order_release);
    if (roce_monitor_) roce_monitor_->stop_background();
    if (cancel_thread_.joinable()) cancel_thread_.join();
    for (int g = 0; g < cfg_.topo.dp_size; ++g) {
        std::lock_guard<std::mutex> lk(tx_mus_[size_t(g)]);
        const int fd = data_fds_[size_t(g)];
        if (fd >= 0) {
            const uint32_t op = kDpOpDrain;
            (void)dp_sock_write_all(fd, &op, sizeof(op));
            ::shutdown(fd, SHUT_RDWR);
        }
    }
    for (auto& t : reader_threads_) {
        if (t.joinable()) t.join();
    }
    for (int fd : data_fds_) {
        if (fd >= 0) ::close(fd);
    }
    data_fds_.clear();
    if (vis_fd_ >= 0) {
        ::shutdown(vis_fd_, SHUT_RDWR);
        ::close(vis_fd_);
        vis_fd_ = -1;
    }
}

DpRouterServingBackend::AggStats DpRouterServingBackend::aggregate() const noexcept {
    AggStats a;
    uint64_t min_free = std::numeric_limits<uint64_t>::max();
    for (int g = 0; g < cfg_.topo.dp_size; ++g) {
        const auto& r = board_->replicas[g];
        a.pending_reqs += uint64_t(std::max(0, r.pending_reqs.load(std::memory_order_relaxed)));
        a.prefilling_reqs += uint64_t(std::max(0, r.prefilling_reqs.load(std::memory_order_relaxed)));
        a.active_prefill_tokens_done += r.active_prefill_tokens_done.load(std::memory_order_relaxed);
        a.active_prefill_tokens_total += r.active_prefill_tokens_total.load(std::memory_order_relaxed);
        a.gen_tokens += r.gen_tokens.load(std::memory_order_relaxed);
        a.decode_steps += r.decode_steps.load(std::memory_order_relaxed);
        if (r.spec_enabled.load(std::memory_order_relaxed) != 0u) a.spec_enabled = true;
        a.spec_depth = std::max(a.spec_depth, r.spec_depth.load(std::memory_order_relaxed));
        a.spec_steps += r.spec_steps.load(std::memory_order_relaxed);
        a.spec_drafted += r.spec_drafted.load(std::memory_order_relaxed);
        a.spec_accepted += r.spec_accepted.load(std::memory_order_relaxed);
        a.spec_emitted += r.spec_emitted.load(std::memory_order_relaxed);
        a.hbm_weights_bytes = std::max(a.hbm_weights_bytes, r.hbm_weights_bytes.load(std::memory_order_relaxed));
        a.hbm_kv_bytes = std::max(a.hbm_kv_bytes, r.hbm_kv_bytes.load(std::memory_order_relaxed));
        const uint64_t fb = r.hbm_free_bytes.load(std::memory_order_relaxed);
        if (fb > 0u) min_free = std::min(min_free, fb);
        a.kv_pages_used += r.kv_pages_used.load(std::memory_order_relaxed);
        a.kv_pages_total += r.kv_pages_total.load(std::memory_order_relaxed);
        a.code_pool_bytes = std::max(a.code_pool_bytes, r.code_pool_bytes.load(std::memory_order_relaxed));
        a.code_pool_cap_bytes = std::max(a.code_pool_cap_bytes, r.code_pool_cap_bytes.load(std::memory_order_relaxed));
        a.code_pool_evictions += r.code_pool_evictions.load(std::memory_order_relaxed);
        if (r.prefix_cache_enabled.load(std::memory_order_relaxed) != 0u) a.pc_enabled = true;
        a.pc_used_bytes += r.pc_used_bytes.load(std::memory_order_relaxed);
        a.pc_budget_bytes += r.pc_budget_bytes.load(std::memory_order_relaxed);
        a.pc_blocks += r.pc_blocks.load(std::memory_order_relaxed);
        a.pc_ckpts += r.pc_ckpts.load(std::memory_order_relaxed);
        a.pc_hits += r.pc_hits.load(std::memory_order_relaxed);
        a.pc_misses += r.pc_misses.load(std::memory_order_relaxed);
        a.pc_cached_tokens += r.pc_cached_tokens.load(std::memory_order_relaxed);
        a.pc_disk_hits += r.pc_disk_hits.load(std::memory_order_relaxed);
        a.pc_disk_writes += r.pc_disk_writes.load(std::memory_order_relaxed);
        a.pc_disk_corrupt += r.pc_disk_corrupt.load(std::memory_order_relaxed);
        a.vis_hpu_encodes += r.vis_hpu_encodes.load(std::memory_order_relaxed);
        a.vis_cache_hits += r.vis_cache_hits.load(std::memory_order_relaxed);
        a.vis_cache_misses += r.vis_cache_misses.load(std::memory_order_relaxed);
        a.guided_steps_total += r.guided_steps_total.load(std::memory_order_relaxed);
        a.guided_fast_accepts_total += r.guided_fast_accepts_total.load(std::memory_order_relaxed);
        a.slot_release_errors += r.slot_release_errors.load(std::memory_order_relaxed);
        if (r.slowpath_degraded.load(std::memory_order_relaxed) != 0u) a.slowpath_degraded = true;
        a.slowpath_alert_mask |= r.slowpath_alert_mask.load(std::memory_order_relaxed);
        if (r.roce_degraded.load(std::memory_order_relaxed) != 0u) a.roce_degraded = true;
        a.roce_uncorrectable_delta += r.roce_uncorrectable_delta.load(std::memory_order_relaxed);
        a.roce_link_toggles_delta += r.roce_link_toggles_delta.load(std::memory_order_relaxed);
    }
    a.hbm_free_bytes = (min_free == std::numeric_limits<uint64_t>::max()) ? 0u : min_free;
    return a;
}

// Merges the router's own RoCE monitor snapshot (if configured) with the replica-reported deltas.
RoceHealthSnapshot DpRouterServingBackend::effective_roce_snapshot(const AggStats& a) const {
    RoceHealthSnapshot roce{};
    if (roce_monitor_) roce = roce_monitor_->snapshot();
    if (a.roce_degraded) roce.degraded = true;
    if (a.roce_uncorrectable_delta > roce.uncorrectable_delta) {
        roce.uncorrectable_delta = a.roce_uncorrectable_delta;
    }
    if (a.roce_link_toggles_delta > roce.link_toggles_delta) {
        roce.link_toggles_delta = a.roce_link_toggles_delta;
    }
    return roce;
}

// Layer-2 slow-path degradation evaluation for the DP router (mirrors ServingEngine semantics).
SlowPathAlertEval DpRouterServingBackend::evaluate_router_slowpath(const AggStats& a,
                                                                  const RoceHealthSnapshot& roce) const {
    SlowPathHealthInputs spi{};
    spi.guided_enabled = cfg_.frontend.guided_decoding_enabled;
    spi.guided_steps_total = a.guided_steps_total;
    spi.guided_fast_accepts_total = a.guided_fast_accepts_total;
    spi.code_pool_used_bytes = a.code_pool_bytes;
    spi.code_pool_cap_bytes =
        (a.code_pool_cap_bytes > 0u) ? a.code_pool_cap_bytes : cfg_.code_pool_hard_bytes;
    spi.code_pool_evictions = a.code_pool_evictions;
    spi.roce_degraded = roce.degraded;
    spi.roce_uncorrectable_delta = roce.uncorrectable_delta;
    spi.roce_link_toggles_delta = roce.link_toggles_delta;
    SlowPathAlertThresholds thr{};
    thr.code_pool_warn_ratio = (cfg_.code_pool_soft_bytes > 0u && cfg_.code_pool_hard_bytes > 0u)
                                   ? code_pool_hyst_.warn_ratio()
                                   : 0.90;
    SlowPathAlertEval eval = evaluate_slowpath_alerts(spi, SlowPathAlertLabels{}, thr);
    // Replica-reported alert bits the router cannot recompute locally (host-table residency,
    // shared-page indexer batching, native comm slow-path fallback) are merged so DP /health stays consistent.
    const auto alert_names = slowpath_alert_names();
    for (size_t k = 0; k < kSlowPathAlertCount; ++k) {
        if (!eval.flags[k] && ((a.slowpath_alert_mask >> k) & 1u) != 0u) {
            eval.flags[k] = true;
            eval.alerts.emplace_back(alert_names[k]);
        }
    }
    if (a.slot_release_errors > 0u) {
        eval.alerts.emplace_back("slot_release_error");
    }
    eval.degraded = !eval.alerts.empty();
    return eval;
}

bool DpRouterServingBackend::rpc_hpu_vision(const std::vector<VisionImageReqSpec>& specs,
                                            std::vector<VisionEncodedSpan>& out_spans,
                                            std::string& err, int& out_http_status,
                                            std::string& used_endpoint, bool& allow_sidecar_fallback) {
    out_spans.clear();
    used_endpoint = "hpu-direct-scal";
    allow_sidecar_fallback = false;
    std::lock_guard<std::mutex> lk(vis_rpc_mu_);
    const bool has_fb = !cfg_.vision_fallback_endpoint.empty();
    if (vis_fd_ < 0) {
        err = "HPU vision RPC socket closed";
        out_http_status = 503;
        allow_sidecar_fallback = has_fb;
        return false;
    }
    auto close_vis_fd = [&]() {
        if (vis_fd_ >= 0) {
            ::close(vis_fd_);
            vis_fd_ = -1;
        }
    };
    auto release_partial_spans = [&]() {
        if (out_spans.empty() || !vision_client_) return;
        std::vector<std::string> paths;
        paths.reserve(out_spans.size());
        for (const auto& sp : out_spans) {
            if (!sp.shm_path.empty()) paths.push_back(sp.shm_path);
        }
        if (!paths.empty()) vision_client_->release_spans("", paths);
        out_spans.clear();
    };
    const uint32_t n_specs = uint32_t(specs.size());
    bool ok_io = dp_sock_write_all(vis_fd_, &n_specs, sizeof(n_specs));
    for (uint32_t i = 0u; ok_io && i < n_specs; ++i) {
        const uint32_t ulen = uint32_t(specs[i].url.size());
        ok_io = dp_sock_write_all(vis_fd_, &specs[i].max_n_token, sizeof(specs[i].max_n_token)) &&
                dp_sock_write_all(vis_fd_, &ulen, sizeof(ulen)) &&
                (ulen == 0u || dp_sock_write_all(vis_fd_, specs[i].url.data(), ulen));
    }
    if (!ok_io) {
        const bool is_tmo = (errno == EAGAIN || errno == EWOULDBLOCK);
        // Close stateful stream socket on write error/timeout so late replies cannot desync future requests.
        close_vis_fd();
        err = is_tmo ? "HPU vision RPC write timed out" : "HPU vision RPC write failed";
        out_http_status = is_tmo ? 504 : 503;
        allow_sidecar_fallback = has_fb;
        return false;
    }
    uint8_t ok_u8 = 0u, fb_u8 = 0u;
    int32_t st_i32 = 500;
    uint32_t elen = 0u, nsp = 0u;
    if (!dp_sock_read_all(vis_fd_, &ok_u8, 1u) ||
        !dp_sock_read_all(vis_fd_, &fb_u8, 1u) ||
        !dp_sock_read_all(vis_fd_, &st_i32, sizeof(st_i32)) ||
        !dp_sock_read_all(vis_fd_, &elen, sizeof(elen))) {
        const bool is_tmo = (errno == EAGAIN || errno == EWOULDBLOCK);
        close_vis_fd();
        err = is_tmo ? "HPU vision RPC read timed out" : "HPU vision RPC read failed";
        out_http_status = is_tmo ? 504 : 503;
        allow_sidecar_fallback = has_fb;
        return false;
    }
    constexpr uint32_t kMaxRpcErrBytes = 65536u;
    constexpr uint32_t kMaxRpcSpans = 64u;
    constexpr uint32_t kMaxRpcPathBytes = 4096u;
    if (elen > kMaxRpcErrBytes) {
        close_vis_fd();
        err = "HPU vision RPC err length out of bounds";
        out_http_status = 503;
        allow_sidecar_fallback = has_fb;
        return false;
    }
    err.resize(elen);
    if (elen > 0u && !dp_sock_read_all(vis_fd_, err.data(), elen)) {
        close_vis_fd();
        err = "HPU vision RPC err read failed";
        out_http_status = 503;
        allow_sidecar_fallback = has_fb;
        return false;
    }
    if (!dp_sock_read_all(vis_fd_, &nsp, sizeof(nsp)) || nsp > kMaxRpcSpans) {
        close_vis_fd();
        err = "HPU vision RPC count read failed";
        out_http_status = 503;
        allow_sidecar_fallback = has_fb;
        return false;
    }
    out_http_status = int(st_i32);
    allow_sidecar_fallback = (fb_u8 != 0u);
    out_spans.reserve(nsp);
    for (uint32_t i = 0u; i < nsp; ++i) {
        VisionEncodedSpan sp;
        uint8_t chit = 0u;
        uint32_t plen = 0u;
        if (!dp_sock_read_all(vis_fd_, &sp.n_tokens, sizeof(sp.n_tokens)) ||
            !dp_sock_read_all(vis_fd_, &sp.n_bytes, sizeof(sp.n_bytes)) ||
            !dp_sock_read_all(vis_fd_, sp.sha256, 32u) ||
            !dp_sock_read_all(vis_fd_, &chit, 1u) ||
            !dp_sock_read_all(vis_fd_, &plen, sizeof(plen)) ||
            plen > kMaxRpcPathBytes) {
            close_vis_fd();
            err = "HPU vision RPC span read failed";
            out_http_status = 503;
            allow_sidecar_fallback = has_fb;
            release_partial_spans();
            return false;
        }
        sp.shm_path.resize(plen);
        if (plen > 0u && !dp_sock_read_all(vis_fd_, sp.shm_path.data(), plen)) {
            close_vis_fd();
            err = "HPU vision RPC path read failed";
            out_http_status = 503;
            allow_sidecar_fallback = has_fb;
            release_partial_spans();
            return false;
        }
        sp.cache_hit = (chit != 0u);
        out_spans.push_back(std::move(sp));
    }
    return (ok_u8 != 0u);
}

void DpRouterServingBackend::reader_loop(int g) {
    const int fd = data_fds_[size_t(g)];
    for (;;) {
        uint32_t op = 0u;
        if (!dp_sock_read_all(fd, &op, sizeof(op))) break;
        if (op != kDpOpToken) break;
        DpTokenHdr th{};
        if (!dp_sock_read_all(fd, &th, sizeof(th))) break;
        std::vector<PromptTokenLogprob> plps;
        if (th.n_plp > 0u) {
            plps.resize(th.n_plp);
            if (!dp_sock_read_all(fd, plps.data(), size_t(th.n_plp) * sizeof(PromptTokenLogprob))) break;
        }
        std::shared_ptr<FrontendRequest> req;
        {
            std::lock_guard<std::mutex> lk(mu_);
            const auto it = active_.find(th.req_id);
            if (it != active_.end()) {
                req = it->second.req;
                if (th.done != 0u) {
                    active_.erase(it);
                    if (in_flight_[size_t(g)] > 0) --in_flight_[size_t(g)];
                    counters_.active_gauge.fetch_sub(1, std::memory_order_relaxed);
                }
            }
        }
        if (!req) continue;
        if (th.cached_tokens > 0) {
            req->cached_prompt_tokens.store(th.cached_tokens, std::memory_order_release);
        }
        if (th.cache_source != 0u) {
            req->cache_source.store(th.cache_source, std::memory_order_release);
        }
        if (th.prefill_stage_used != 0u) {
            req->prefill_stage_used.store(true, std::memory_order_release);
        }
        if (th.queue_wait_us > 0u) {
            req->queue_wait_us.store(th.queue_wait_us, std::memory_order_release);
        }
        if (th.restore_us > 0u) {
            req->restore_us.store(th.restore_us, std::memory_order_release);
        }
        if (th.stage_upload_us > 0u) {
            req->stage_upload_us.store(th.stage_upload_us, std::memory_order_release);
        }
        if (th.tail_prefill_us > 0u) {
            req->tail_prefill_us.store(th.tail_prefill_us, std::memory_order_release);
        }
        if (th.post_restore_gap_us > 0u) {
            req->post_restore_gap_us.store(th.post_restore_gap_us, std::memory_order_release);
        }
        if (th.dec_steps_seen > 0u) {
            req->dec_steps_seen.store(th.dec_steps_seen, std::memory_order_release);
        }
        if (th.dec_act_sum > 0u) {
            req->dec_act_sum.store(th.dec_act_sum, std::memory_order_release);
        }
        if (th.pf_stolen_us > 0u) {
            req->pf_stolen_us.store(th.pf_stolen_us, std::memory_order_release);
        }
        if (!req->has_first_tok.load(std::memory_order_acquire) && th.tok >= 0) {
            req->finalize_first_token_timing(std::chrono::steady_clock::now());
        }
        req->t_last_tok = std::chrono::steady_clock::now();
        req->has_last_tok = true;
        if (th.done != 0u) {
            if (!plps.empty()) req->prompt_lps = std::move(plps);
            req->release_vl_shm();
            const char* rstr = dp_code_to_reason(th.reason_code);
            if (th.error_http_status >= uint16_t(400)) {
                req->push_error(int(th.error_http_status),
                                "KV cache capacity temporarily exhausted", rstr);
            } else {
                req->push_token(th.tok, /*done=*/true, rstr, th.lp);
            }
        } else {
            req->push_token(th.tok, /*done=*/false, nullptr, th.lp);
        }
    }
    std::vector<std::shared_ptr<FrontendRequest>> orphans;
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto it = active_.begin(); it != active_.end();) {
            if (it->second.group == g) {
                orphans.push_back(it->second.req);
                it = active_.erase(it);
                if (in_flight_[size_t(g)] > 0) --in_flight_[size_t(g)];
                counters_.active_gauge.fetch_sub(1, std::memory_order_relaxed);
            } else {
                ++it;
            }
        }
    }
    for (auto& r : orphans) {
        r->release_vl_shm();
        r->push_token(-1, /*done=*/true, "abort", 0.0f);
    }
}

void DpRouterServingBackend::cancel_loop() {
    while (!stop_.load(std::memory_order_acquire)) {
        std::vector<std::pair<int, uint64_t>> to_cancel;
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (auto& kv : active_) {
                if (!kv.second.cancel_sent && kv.second.req->cancelled.load(std::memory_order_acquire)) {
                    kv.second.cancel_sent = true;
                    to_cancel.emplace_back(kv.second.group, kv.first);
                }
            }
        }
        for (const auto& [g, rid] : to_cancel) {
            std::lock_guard<std::mutex> lk(tx_mus_[size_t(g)]);
            const int fd = data_fds_[size_t(g)];
            if (fd >= 0) {
                const uint32_t op = kDpOpCancel;
                (void)dp_sock_write_all(fd, &op, sizeof(op));
                (void)dp_sock_write_all(fd, &rid, sizeof(rid));
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
}

}  // namespace g2m
