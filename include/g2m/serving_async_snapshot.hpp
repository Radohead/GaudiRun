// Model-agnostic Layer-2 Non-Blocking / Async Prefix KV Snapshot Finalizer & Deferral Policy.
// Design & Concurrency Invariants (4C-Serve Item 4):
//   1. HPU-synchronized D2H read (`CMD_PREFIX_SAVE` / `snapshot_kv_radix`) runs strictly on the
//      scheduler/RPC thread into exclusively allocated `/dev/shm` slots (zero HPU stream race with
//      active TP4 decode steps!).
//   2. Heavy pure-CPU & I/O finalization (64-bit block/ckpt payload checksums for Peer-RO publication,
//      deep copy & NVMe L2 `persist_ckpt_batch` enqueue, shared lookup hash computation) is offloaded
//      to a single bounded background worker thread using refcounted immutable token buffers and the
//      exclusively-owned, un-evictable `/dev/shm` slots of the in-flight `SavePlan`.
//   3. `PrefixRadixDir` remains strictly single-owner (scheduler thread): the worker pushes finished
//      `AsyncSnapshotResult` records to a mutex-protected `completed_` queue, which the scheduler
//      drains in O(num_new_blocks) microseconds via `commit_save_precomputed()` or `abort_save()`.
//   4. Lifecycle & Zero-Leak Proof:
//      - On request abort/cancel while a snapshot is in flight: the job owns an independent
//        `std::shared_ptr<const std::vector<int32_t>>` token copy and exclusive `SavePlan` slots,
//        so freeing the request never causes use-after-free; caller may commit or abort cleanly.
//      - On bounded-queue backpressure (`max_pending_jobs` / `max_pending_bytes`): optional snapshots
//        are rejected upfront (or caller runs sync commit / aborts plan immediately) so host RAM
//        stays strictly bounded.
//      - On graceful shutdown (`drain()`): waits for worker completion and returns every finished
//        and unstarted job to the scheduler thread so EVERY `/dev/shm` slot and ancestor RAM pin
//        is either committed or released via `abort_save()` before `PrefixShmPool::detach()`.
#pragma once

#include "g2m/prefix_radix_cache.hpp"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace g2m {

enum class ThinkSnapshotMode : uint8_t {
    Auto = 0,    // Save </think> on solo stream (active_decode_slots < 2); defer/skip on multi-stream batches
    Always = 1,  // Always capture </think> snapshots (async-finalized when async enabled)
    Off = 2,     // Never capture mid-decode </think> snapshots (rely on prefill + post_decode + LazyPark)
};

struct PrefixSnapshotPolicy {
    bool async_finalize = true;                     // CLI --prefix-async-snapshot 0|1 (default 1)
    ThinkSnapshotMode think_mode = ThinkSnapshotMode::Auto;  // CLI --prefix-think-snapshot auto|always|off
    bool post_decode_enabled = true;                // CLI --prefix-post-decode-snapshot 0|1 (default 1)
    int multistream_swa_wrap_min_len = 4096;        // Skip optional mid-batch swa_wrap for short prompts under >=2 streams

    static bool parse_think_mode(std::string_view raw, ThinkSnapshotMode& out) noexcept {
        if (raw == "auto") { out = ThinkSnapshotMode::Auto; return true; }
        if (raw == "always") { out = ThinkSnapshotMode::Always; return true; }
        if (raw == "off") { out = ThinkSnapshotMode::Off; return true; }
        return false;
    }

    static const char* think_mode_name(ThinkSnapshotMode m) noexcept {
        switch (m) {
            case ThinkSnapshotMode::Always: return "always";
            case ThinkSnapshotMode::Off: return "off";
            default: return "auto";
        }
    }

    // Decide whether a mid-decode `</think>` HPU D2H snapshot should fire right now.
    // Returns false (defer/skip) in Auto mode when `active_decode_slots >= 2` so one stream finishing
    // `</think>` does not stall sibling TP4 decode streams (post_decode + LazyPark preserve hit rate).
    bool should_capture_think_snapshot(int active_decode_slots) const noexcept {
        if (think_mode == ThinkSnapshotMode::Off) return false;
        if (think_mode == ThinkSnapshotMode::Always) return true;
        return active_decode_slots < 2;
    }

    // Decide whether a mid-decode `swa_wrap` HPU D2H snapshot should fire right now.
    bool should_capture_swa_wrap_snapshot(int active_decode_slots, int prompt_save_len) const noexcept {
        if (think_mode == ThinkSnapshotMode::Always || !async_finalize) return true;
        if (active_decode_slots < 2) return true;
        return prompt_save_len >= multistream_swa_wrap_min_len;
    }
};

struct AsyncSnapshotStats {
    uint64_t submitted = 0;
    uint64_t finalized = 0;
    uint64_t committed = 0;
    uint64_t aborted = 0;
    uint64_t dropped_backpressure = 0;
    uint64_t pending_jobs = 0;
    uint64_t pending_bytes = 0;
};

struct AsyncSnapshotJob {
    uint64_t job_id = 0;
    uint64_t req_id = 0;
    bool is_post_decode = false;
    bool is_think_save = false;
    bool compute_lookup_hash = false;
    bool abort_only = false;  // Set if job cancelled before finalization

    PrefixRadixDir::SavePlan plan{};
    std::shared_ptr<const std::vector<int32_t>> tokens;
    std::shared_ptr<const std::vector<VlPrefixSpan>> vl_spans;
    std::shared_ptr<const std::vector<CanonKeyEntry>> canon_bindings;

    // Ancestor block metadata captured on scheduler thread while `plan.existing_tip_node` is pinned (+1).
    // Allows background worker to prepare NVMe disk batch without touching `PrefixRadixDir` maps!
    std::vector<int32_t> full_chain_block_slots;
    std::vector<PrefixHash128> full_chain_block_keys;
    std::vector<PrefixHash128> full_chain_block_salts;
    bool full_chain_complete = false;

    uint64_t est_memory_bytes = 0;

    // Computed off-thread by AsyncPrefixSnapshotWorker:
    std::vector<uint64_t> new_block_checksums;
    uint64_t ckpt_checksum = 0;
    bool has_precomputed_checksums = false;
    bool disk_persisted_sync = false;
    bool disk_queued_async = false;
    PrefixHash128 lookup_hash{};
    bool has_lookup_hash = false;
};

// Bounded single-worker background finalizer for prefix KV snapshots.
// Never mutates `PrefixRadixDir`; only reads immutable refcounted token buffers and exclusively-owned
// (or ancestor-pinned) `/dev/shm` slots, computes checksum64 + lookup hash, and enqueues NVMe L2 writes.
class AsyncPrefixSnapshotWorker {
public:
    struct Config {
        size_t max_pending_jobs = 16;
        uint64_t max_pending_bytes = 64ull << 20;  // 64 MiB bounded host queue cap
    };

    AsyncPrefixSnapshotWorker() = default;
    ~AsyncPrefixSnapshotWorker() { stop_and_discard(); }
    AsyncPrefixSnapshotWorker(const AsyncPrefixSnapshotWorker&) = delete;
    AsyncPrefixSnapshotWorker& operator=(const AsyncPrefixSnapshotWorker&) = delete;

    void start(const PrefixKvLayout& layout, PrefixShmPool* pool, PrefixDiskStore* disk, Config cfg) {
        stop_and_discard();
        std::lock_guard<std::mutex> lk(mu_);
        layout_ = layout;
        pool_ = pool;
        disk_ = disk;
        cfg_ = cfg;
        stop_ = false;
        running_ = true;
        worker_ = std::thread([this]() { run_loop(); });
    }

    void start(const PrefixKvLayout& layout, PrefixShmPool* pool, PrefixDiskStore* disk) {
        start(layout, pool, disk, Config{});
    }

    bool running() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return running_;
    }

    // Submit a prepared + D2H-populated snapshot job for off-thread CPU/SHM-checksum/NVMe finalization.
    // Returns false immediately (non-blocking!) if worker is stopped or bounded queue capacity is full.
    bool try_submit(AsyncSnapshotJob&& job) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!running_ || stop_) return false;
        const size_t inflight = pending_.size() + (active_job_ ? 1u : 0u);
        if (inflight >= cfg_.max_pending_jobs ||
            (cfg_.max_pending_bytes > 0 && pending_bytes_ + job.est_memory_bytes > cfg_.max_pending_bytes && inflight > 0)) {
            ++stats_.dropped_backpressure;
            return false;
        }
        job.job_id = ++next_job_id_;
        pending_bytes_ += job.est_memory_bytes;
        ++stats_.submitted;
        stats_.pending_jobs = pending_.size() + 1u + (active_job_ ? 1u : 0u);
        stats_.pending_bytes = pending_bytes_;
        pending_.push_back(std::move(job));
        cv_.notify_one();
        return true;
    }

    // Mark any still-queued (not yet executing) jobs for `req_id` as abort_only so the scheduler
    // releases their `/dev/shm` slots cleanly on next drain without wasting CPU/disk I/O.
    size_t cancel_queued_for_req(uint64_t req_id) {
        std::lock_guard<std::mutex> lk(mu_);
        size_t n = 0;
        for (auto& j : pending_) {
            if (j.req_id == req_id && !j.abort_only) {
                j.abort_only = true;
                ++n;
            }
        }
        return n;
    }

    // Non-blocking drain of finalized jobs back to the scheduler thread for fast O(N) Radix commit/abort.
    std::vector<AsyncSnapshotJob> poll_completed() {
        std::vector<AsyncSnapshotJob> out;
        std::lock_guard<std::mutex> lk(mu_);
        if (completed_.empty()) return out;
        out.reserve(completed_.size());
        while (!completed_.empty()) {
            out.push_back(std::move(completed_.front()));
            completed_.pop_front();
        }
        return out;
    }

    // Blocking shutdown drain: waits for worker to finish all queued/in-flight jobs, stops thread,
    // and returns EVERY completed job so the caller can commit/abort every single SavePlan with 0 leaks.
    std::vector<AsyncSnapshotJob> drain_and_stop(bool abort_unstarted = false) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!running_) {
                std::vector<AsyncSnapshotJob> rem;
                while (!completed_.empty()) {
                    rem.push_back(std::move(completed_.front()));
                    completed_.pop_front();
                }
                return rem;
            }
            if (abort_unstarted) {
                for (auto& j : pending_) j.abort_only = true;
            }
            stop_ = true;
        }
        cv_.notify_all();
        if (worker_.joinable()) worker_.join();
        std::lock_guard<std::mutex> lk(mu_);
        running_ = false;
        std::vector<AsyncSnapshotJob> out;
        out.reserve(completed_.size());
        while (!completed_.empty()) {
            out.push_back(std::move(completed_.front()));
            completed_.pop_front();
        }
        pending_bytes_ = 0;
        stats_.pending_jobs = 0;
        stats_.pending_bytes = 0;
        return out;
    }

    void record_committed() noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        ++stats_.committed;
    }

    void record_aborted() noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        ++stats_.aborted;
    }

    AsyncSnapshotStats stats() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return stats_;
    }

private:
    void stop_and_discard() {
        (void)drain_and_stop(/*abort_unstarted=*/true);
    }

    void finalize_job(AsyncSnapshotJob& job) {
        if (job.abort_only || !job.plan.should_save || !job.tokens) return;

        // 1. Precompute 64-bit checksums for Peer-RO /dev/shm publication (off decode thread!)
        if (pool_ && pool_->active() && pool_->is_owner()) {
            job.new_block_checksums.resize(size_t(job.plan.num_new_blocks), 0ull);
            for (int k = 0; k < job.plan.num_new_blocks; ++k) {
                const uint32_t bslot = uint32_t(job.plan.new_block_slots[size_t(k)]);
                const uint8_t* ptr = pool_->block_ptr_const(bslot);
                job.new_block_checksums[size_t(k)] = PrefixHash128::checksum64(ptr, size_t(layout_.block_bytes));
            }
            if (job.plan.ckpt_slot >= 0 && job.full_chain_complete) {
                job.ckpt_checksum = pool_->prepare_ckpt_peer_payload_checksum(
                    uint32_t(job.plan.ckpt_slot), uint32_t(job.plan.ckpt_bytes), job.full_chain_block_slots);
                job.has_precomputed_checksums = true;
            }
        }

        // 2. Prepare & enqueue NVMe L2 persistence batch off the decode thread!
        if (disk_ && disk_->enabled() && pool_ && pool_->active() && job.full_chain_complete) {
            const int n_blocks = job.plan.prefix_len / PrefixKvLayout::kBlockTokens;
            if (int(job.full_chain_block_slots.size()) == n_blocks &&
                int(job.full_chain_block_keys.size()) == n_blocks &&
                int(job.full_chain_block_salts.size()) == n_blocks &&
                int(job.tokens->size()) >= job.plan.prefix_len &&
                job.plan.ckpt_slot >= 0) {
                std::vector<PrefixDiskStore::PendingBlockData> pending_blocks;
                bool any_vl_salt = (job.plan.tail_mm_salt.h1 != 0ull || job.plan.tail_mm_salt.h2 != 0ull);
                bool chain_ok = true;
                for (int b = 0; b < n_blocks; ++b) {
                    const PrefixHash128& bkey = job.full_chain_block_keys[size_t(b)];
                    const PrefixHash128& bsalt = job.full_chain_block_salts[size_t(b)];
                    if (bsalt.h1 != 0ull || bsalt.h2 != 0ull) any_vl_salt = true;
                    if (!disk_->has_block_verified_or_inflight(bkey)) {
                        const int32_t bslot = job.full_chain_block_slots[size_t(b)];
                        if (bslot < 0) {
                            chain_ok = false;
                            break;
                        }
                        PrefixDiskStore::PendingBlockData pbd;
                        pbd.key = bkey;
                        pbd.mm_salt = bsalt;
                        const uint8_t* src = pool_->block_ptr_const(uint32_t(bslot));
                        pbd.data.assign(src, src + size_t(layout_.block_bytes));
                        pending_blocks.push_back(std::move(pbd));
                    }
                }
                if (chain_ok && n_blocks > 0) {
                    PrefixDiskStore::DiskCkptMeta dm;
                    dm.anchor_key = job.full_chain_block_keys.back();
                    dm.full_key = job.plan.full_key;
                    dm.tail_mm_salt = job.plan.tail_mm_salt;
                    dm.prefix_len = job.plan.prefix_len;
                    dm.replay_min_pos = job.plan.replay_min_pos;
                    dm.full_40l = job.plan.full_40l;
                    dm.has_vl_salts = any_vl_salt;
                    dm.payload_bytes = job.plan.ckpt_bytes;
                    dm.tokens.assign(job.tokens->data(), job.tokens->data() + job.plan.prefix_len);
                    dm.block_keys = job.full_chain_block_keys;
                    if (any_vl_salt) dm.block_mm_salts = job.full_chain_block_salts;
                    const uint8_t* csrc = pool_->ckpt_ptr_const(uint32_t(job.plan.ckpt_slot));
                    std::vector<uint8_t> ckpt_copy(csrc, csrc + size_t(job.plan.ckpt_bytes));
                    const bool queued_or_written =
                        disk_->persist_ckpt_batch(std::move(pending_blocks), std::move(dm), std::move(ckpt_copy));
                    if (queued_or_written) {
                        if (!disk_->async_writes()) job.disk_persisted_sync = true;
                        else job.disk_queued_async = true;
                    }
                }
            }
        }

        // 3. Optional SharedPrefixLookupPool content hash off the decode thread
        if (job.compute_lookup_hash && int(job.tokens->size()) >= job.plan.prefix_len && job.plan.prefix_len > 0) {
            const auto* vl_ptr = (job.vl_spans && !job.vl_spans->empty()) ? job.vl_spans.get() : nullptr;
            job.lookup_hash = vl_ptr
                ? PrefixHash128::advance_range(PrefixHash128::seed(), job.tokens->data(), 0, job.plan.prefix_len, vl_ptr)
                : PrefixHash128::advance(PrefixHash128::seed(), job.tokens->data(), job.plan.prefix_len);
            job.has_lookup_hash = true;
        }
    }

    void run_loop() {
        for (;;) {
            AsyncSnapshotJob job;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() { return stop_ || !pending_.empty(); });
                if (pending_.empty() && stop_) break;
                job = std::move(pending_.front());
                pending_.pop_front();
                active_job_ = true;
            }
            finalize_job(job);
            {
                std::lock_guard<std::mutex> lk(mu_);
                active_job_ = false;
                if (pending_bytes_ >= job.est_memory_bytes) pending_bytes_ -= job.est_memory_bytes;
                else pending_bytes_ = 0;
                ++stats_.finalized;
                stats_.pending_jobs = pending_.size();
                stats_.pending_bytes = pending_bytes_;
                completed_.push_back(std::move(job));
            }
        }
    }

    PrefixKvLayout layout_{};
    PrefixShmPool* pool_ = nullptr;
    PrefixDiskStore* disk_ = nullptr;
    Config cfg_{};

    mutable std::mutex mu_;
    std::condition_variable cv_;
    bool stop_ = false;
    bool running_ = false;
    bool active_job_ = false;
    uint64_t next_job_id_ = 0;
    uint64_t pending_bytes_ = 0;
    std::deque<AsyncSnapshotJob> pending_;
    std::deque<AsyncSnapshotJob> completed_;
    AsyncSnapshotStats stats_{};
    std::thread worker_;
};

}  // namespace g2m
