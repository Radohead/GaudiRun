#pragma once

// Layer-2 Serving Control Plane primitives (STL-only, zero model-specific dependencies).
//
//   - AdmissionWatermark : KV admission reserve scaling with active decoder count.
//   - OomPreemptionPolicy: Option A "Evict & Recompute" preemption reusing the Radix cache,
//     with in-flight-IO immunity, lone-request termination and admission cooldown.
//   - PrefixWarQueue     : Evict-before-Save WAR ordering invariant + offload block pinning
//     so a prefix block can never be recycled while an async offload is still reading it.
//   - DpSkewSnapshot / DpSkewCounters: lock-free per-DP imbalance telemetry.

#include "g2m/step_frame.hpp"
#include "g2m/unified_scheduler_policy.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace g2m {

// ---------------------------------------------------------------------------
// Admission KV watermark reserve.
//
// Reserving head-room for already-running decoders (which grow one KV page per step)
// prevents a fast prefill flood from driving the pool to a hard OOM. The reserve scales
// with the decoder count and is capped at 1/8 of the pool so it can never starve admission.
// ---------------------------------------------------------------------------

struct AdmissionWatermark {
    static constexpr int kMinPoolBlocks = 32;

    double conservativeness = 1.0;

    void set_conservativeness(double c) noexcept {
        if (!std::isfinite(c)) {
            conservativeness = 1.0;
            return;
        }
        conservativeness = std::clamp(c, 0.0, 4.0);
    }

    double effective_conservativeness() const noexcept {
        if (!std::isfinite(conservativeness)) return 1.0;
        return std::clamp(conservativeness, 0.0, 4.0);
    }

    int reserved_blocks(int active_decoders, int total_blocks) const noexcept {
        if (active_decoders <= 0 || total_blocks < kMinPoolBlocks) return 0;
        const double eff_c = effective_conservativeness();
        if (eff_c <= 0.0) return 0;
        const double need = std::ceil(double(active_decoders) * eff_c * 2.0);
        if (!(need > 0.0)) return 0;  // also rejects NaN
        const int cap = total_blocks / 8;
        if (need >= double(cap)) return cap;
        return std::min(static_cast<int>(need), cap);
    }

    int effective_admit_free(int free_blocks, int active_decoders, int total_blocks,
                             bool is_idle) const noexcept {
        if (is_idle) return free_blocks;
        return std::max(0, free_blocks - reserved_blocks(active_decoders, total_blocks));
    }
};

// ---------------------------------------------------------------------------
// OOM preemption policy (Option A: Evict & Recompute reusing the Radix cache).
//
// Decision ladder when a step needs more KV pages than are free:
//   1. Reclaim parked (evictable) pages first — no request is disturbed.
//   2. No running slot -> nothing to do.
//   3. Exactly one running slot -> wait if its IO is in flight, else terminate it.
//   4. Two or more -> evict the newest prefilling slot (else the newest decode slot) that
//      has no in-flight IO, and requeue it for recompute from the retained radix blocks.
//      If every running slot has IO in flight, wait one step.
// After an eviction, admission defers for kPostPreemptCooldownSteps steps while the pool is
// still above 85% occupancy, so the requeued request is not immediately re-admitted.
// ---------------------------------------------------------------------------

class OomPreemptionPolicy {
public:
    enum class OomPreemptAction : uint8_t {
        None = 0,
        ReclaimParkedFirst,
        EvictAndRequeue,
        WaitInFlightIo,
        TerminateLoneLength,
    };

    struct RunningSlotView {
        int dp_rank = 0;
        int slot = 0;
        uint64_t req_uid = 0;
        uint64_t enqueue_seq = 0;
        int prompt_len = 0;
        int generated_len = 0;
        int reserved_pages = 0;
        bool is_prefilling = false;
        bool has_in_flight_io = false;
        bool has_active_guided_fsm = false;
    };

    struct OomPreemptDecision {
        OomPreemptAction action = OomPreemptAction::None;
        int victim_dp_rank = -1;
        int victim_slot = -1;
        uint64_t victim_req_uid = 0;
        int freed_pages_est = 0;
    };

    // Recompute payload for an evicted request: prompt + everything already generated is
    // re-prefilled from scratch, reusing the radix blocks that are still resident.
    struct RecomputeState {
        std::vector<int32_t> recompute_prompt;
        size_t preempted_generated_count = 0;
        size_t emitted_len_watermark = 0;
    };

    static constexpr int kPostPreemptCooldownSteps = 2;
    static constexpr double kCooldownKvUsedRatio = 0.85;

    // Evaluates OOM preemption. When `target_dp_rank >= 0` (non-replicated DP rank OOM), ONLY
    // slots residing on `target_dp_rank` are considered so an OOM on rank `r` NEVER evicts a
    // victim on another DP rank (which would free 0 pages on rank `r`).
    // Among eligible non-IO victims, prefers: non-guided prefill -> guided prefill ->
    // non-guided decode -> guided decode (newest enqueue_seq within each tier).
    OomPreemptDecision evaluate(const RunningSlotView* running, size_t n_running, int free_pages,
                                int need_extra_pages, int evictable_parked_pages,
                                uint64_t step_seq, int target_dp_rank = -1) noexcept {
        OomPreemptDecision dec;
        if (need_extra_pages <= free_pages) return dec;
        if (evictable_parked_pages > 0) {
            dec.action = OomPreemptAction::ReclaimParkedFirst;
            return dec;
        }
        if (running == nullptr || n_running == 0) return dec;

        size_t eligible_cnt = 0;
        size_t lone_idx = n_running;
        for (size_t i = 0; i < n_running; ++i) {
            if (target_dp_rank >= 0 && running[i].dp_rank != target_dp_rank) continue;
            ++eligible_cnt;
            lone_idx = i;
        }
        if (eligible_cnt == 0) return dec;
        if (eligible_cnt == 1) {
            dec.action = running[lone_idx].has_in_flight_io ? OomPreemptAction::WaitInFlightIo
                                                            : OomPreemptAction::TerminateLoneLength;
            dec.victim_dp_rank = running[lone_idx].dp_rank;
            dec.victim_slot = running[lone_idx].slot;
            dec.victim_req_uid = running[lone_idx].req_uid;
            dec.freed_pages_est = running[lone_idx].reserved_pages;
            return dec;
        }
        // Candidate scan: slots with in-flight IO are immune. Prefer non-guided victims before
        // guided-FSM victims, and prefilling slots before decode slots (newest enqueue_seq wins).
        const size_t kNone = n_running;
        size_t best_pf_plain = kNone;
        size_t best_pf_guided = kNone;
        size_t best_dec_plain = kNone;
        size_t best_dec_guided = kNone;
        auto consider = [&](size_t& cur, size_t idx) {
            if (cur == kNone || running[idx].enqueue_seq > running[cur].enqueue_seq) cur = idx;
        };
        for (size_t i = 0; i < n_running; ++i) {
            const RunningSlotView& v = running[i];
            if (target_dp_rank >= 0 && v.dp_rank != target_dp_rank) continue;
            if (v.has_in_flight_io) continue;
            if (v.is_prefilling) {
                if (!v.has_active_guided_fsm) consider(best_pf_plain, i);
                else consider(best_pf_guided, i);
            } else {
                if (!v.has_active_guided_fsm) consider(best_dec_plain, i);
                else consider(best_dec_guided, i);
            }
        }
        const size_t pick = (best_pf_plain != kNone)   ? best_pf_plain
                          : (best_pf_guided != kNone)  ? best_pf_guided
                          : (best_dec_plain != kNone)  ? best_dec_plain
                                                       : best_dec_guided;
        if (pick == kNone) {
            dec.action = OomPreemptAction::WaitInFlightIo;
            return dec;
        }
        const RunningSlotView& victim = running[pick];
        dec.action = OomPreemptAction::EvictAndRequeue;
        dec.victim_dp_rank = victim.dp_rank;
        dec.victim_slot = victim.slot;
        dec.victim_req_uid = victim.req_uid;
        dec.freed_pages_est = victim.reserved_pages;
        last_preempt_step_ = step_seq;
        return dec;
    }

    bool in_admission_cooldown(uint64_t step_seq, double kv_used_ratio) const noexcept {
        if (last_preempt_step_ == 0) return false;
        const uint64_t until = last_preempt_step_ + uint64_t(kPostPreemptCooldownSteps);
        return step_seq <= until && kv_used_ratio >= kCooldownKvUsedRatio;
    }

    uint64_t last_preempt_step() const noexcept { return last_preempt_step_; }

    void reset() noexcept { last_preempt_step_ = 0; }

    static RecomputeState build_recompute_state(const std::vector<int32_t>& original_prompt,
                                               const std::vector<int32_t>& generated_tokens,
                                               size_t emitted_len_watermark = 0) {
        RecomputeState st;
        st.recompute_prompt.reserve(original_prompt.size() + generated_tokens.size());
        st.recompute_prompt = original_prompt;
        st.recompute_prompt.insert(st.recompute_prompt.end(), generated_tokens.begin(),
                                   generated_tokens.end());
        st.preempted_generated_count = generated_tokens.size();
        const size_t total = st.recompute_prompt.size();
        st.emitted_len_watermark = (emitted_len_watermark > total) ? total : emitted_len_watermark;
        return st;
    }

private:
    uint64_t last_preempt_step_ = 0;
};

// ---------------------------------------------------------------------------
// Prefix cache WAR queue: Evict-before-Save ordering invariant.
//
// A prefix block that an async offload (Save) is still reading must never be evicted or
// recycled underneath it. This queue enforces the invariant on two axes:
//   - Ordering: DropStateOnly ops are always dispatched strictly before EvictBlock ops
//     (FIFO inside each kind), and undispatched ops are re-prepended ahead of newer work.
//   - Pinning : begin_offload() pins the block hash; complete_offload() unpins it and
//     releases any slot recycle that was deferred while the offload was in flight.
// ---------------------------------------------------------------------------

class PrefixWarQueue {
public:
    enum class PrefixWarOpKind : uint8_t { DropStateOnly = 0, EvictBlock = 1 };

    struct PrefixWarOp {
        PrefixWarOpKind kind = PrefixWarOpKind::EvictBlock;
        int32_t slot_or_block = -1;
        uint64_t generation = 0;
        uint64_t hash = 0;
    };

    struct PendingOffloadTicket {
        uint64_t ticket_id = 0;
        int dp_rank = 0;
        int slot = 0;
        uint64_t block_hash = 0;
        uint64_t generation = 0;
    };

    struct SlotId {
        int dp_rank = 0;
        int slot = 0;
        uint64_t generation = 0;
        bool operator==(const SlotId& o) const noexcept {
            return dp_rank == o.dp_rank && slot == o.slot && generation == o.generation;
        }
    };

    void enqueue_drop_state(int32_t slot_or_block, uint64_t generation, uint64_t hash) {
        pending_.push_back(
            PrefixWarOp{PrefixWarOpKind::DropStateOnly, slot_or_block, generation, hash});
    }

    void enqueue_evict(int32_t slot_or_block, uint64_t generation, uint64_t hash) {
        pending_.push_back(PrefixWarOp{PrefixWarOpKind::EvictBlock, slot_or_block, generation, hash});
    }

    // Returns every pending op with DropStateOnly strictly before EvictBlock, FIFO within each
    // kind, and empties the pending list.
    std::vector<PrefixWarOp> take_ordered_evicts() {
        std::vector<PrefixWarOp> out;
        out.reserve(pending_.size());
        for (const PrefixWarOp& op : pending_) {
            if (op.kind == PrefixWarOpKind::DropStateOnly) out.push_back(op);
        }
        for (const PrefixWarOp& op : pending_) {
            if (op.kind == PrefixWarOpKind::EvictBlock) out.push_back(op);
        }
        pending_.clear();
        return out;
    }

    // Re-prepends undispatched ops ahead of anything enqueued since, preserving input order,
    // so a partial dispatch cannot invert the WAR invariant.
    void requeue_undispatched(const std::vector<PrefixWarOp>& ops) {
        if (ops.empty()) return;
        pending_.insert(pending_.begin(), ops.begin(), ops.end());
    }

    bool has_pending_ops() const noexcept { return !pending_.empty(); }
    size_t pending_op_count() const noexcept { return pending_.size(); }

    // Begins an async offload of `block_hash` from (dp_rank, slot, generation): pins the hash
    // until the matching complete_offload() so no evict/recycle can race the reader.
    uint64_t begin_offload(int dp_rank, int slot, uint64_t block_hash, uint64_t generation = 0) {
        PendingOffloadTicket t;
        t.ticket_id = ++next_ticket_id_;
        t.dp_rank = dp_rank;
        t.slot = slot;
        t.block_hash = block_hash;
        t.generation = generation;
        offloads_.push_back(t);
        hash_pins_.push_back(block_hash);
        erase_slot(ready_, SlotId{dp_rank, slot, generation});
        return t.ticket_id;
    }

    // Completes the offload: unpins the hash and promotes every deferred slot recycle that is
    // now safe (its last in-flight offload finished). Returns false for an unknown ticket.
    bool complete_offload(uint64_t ticket_id) {
        for (size_t i = 0; i < offloads_.size(); ++i) {
            if (offloads_[i].ticket_id != ticket_id) continue;
            const uint64_t hash = offloads_[i].block_hash;
            offloads_.erase(offloads_.begin() + static_cast<std::ptrdiff_t>(i));
            unpin_hash(hash);
            promote_ready_slots();
            return true;
        }
        return false;
    }

    bool is_hash_protected(uint64_t block_hash) const noexcept {
        return std::find(hash_pins_.begin(), hash_pins_.end(), block_hash) != hash_pins_.end();
    }

    size_t pending_offload_count() const noexcept { return offloads_.size(); }

    bool can_recycle_slot(int dp_rank, int slot) const noexcept {
        for (const PendingOffloadTicket& t : offloads_) {
            if (t.dp_rank == dp_rank && t.slot == slot) return false;
        }
        return true;
    }

    // Returns true when the slot can be recycled immediately; otherwise the request is
    // deferred (tagged with `generation` to prevent ABA against a subsequent occupant)
    // and released by the completing offload.
    bool request_recycle_slot(int dp_rank, int slot, uint64_t generation = 0) {
        const SlotId id{dp_rank, slot, generation};
        if (!can_recycle_slot(dp_rank, slot)) {
            if (!contains(deferred_, id)) deferred_.push_back(id);
            return false;
        }
        erase_slot(deferred_, id);
        erase_slot(ready_, id);
        return true;
    }

    std::vector<SlotId> drain_ready_recycles() {
        std::vector<SlotId> out;
        out.swap(ready_);
        return out;
    }

    // Invalidates any stale deferred/ready recycles for `(dp_rank, slot)` whose generation
    // differs from `current_generation` (prevents ABA when a slot is re-admitted & re-parked).
    void invalidate_stale_recycles(int dp_rank, int slot, uint64_t current_generation) noexcept {
        auto prune = [&](std::vector<SlotId>& v) {
            v.erase(std::remove_if(v.begin(), v.end(), [&](const SlotId& id) {
                        return id.dp_rank == dp_rank && id.slot == slot &&
                               id.generation != current_generation;
                    }),
                    v.end());
        };
        prune(deferred_);
        prune(ready_);
    }

    size_t deferred_recycle_count() const noexcept { return deferred_.size(); }

private:
    static bool contains(const std::vector<SlotId>& v, const SlotId& id) noexcept {
        return std::find(v.begin(), v.end(), id) != v.end();
    }

    static bool erase_slot(std::vector<SlotId>& v, const SlotId& id) noexcept {
        for (size_t i = 0; i < v.size(); ++i) {
            if (v[i] == id) {
                v.erase(v.begin() + static_cast<std::ptrdiff_t>(i));
                return true;
            }
        }
        return false;
    }

    void unpin_hash(uint64_t hash) noexcept {
        for (size_t i = 0; i < hash_pins_.size(); ++i) {
            if (hash_pins_[i] == hash) {
                hash_pins_.erase(hash_pins_.begin() + static_cast<std::ptrdiff_t>(i));
                return;
            }
        }
    }

    void promote_ready_slots() {
        for (size_t i = 0; i < deferred_.size();) {
            const SlotId id = deferred_[i];
            if (!can_recycle_slot(id.dp_rank, id.slot)) {
                ++i;
                continue;
            }
            if (!contains(ready_, id)) ready_.push_back(id);
            deferred_.erase(deferred_.begin() + static_cast<std::ptrdiff_t>(i));
        }
    }

    std::vector<PrefixWarOp> pending_;
    std::vector<PendingOffloadTicket> offloads_;
    std::vector<uint64_t> hash_pins_;
    std::vector<SlotId> deferred_;
    std::vector<SlotId> ready_;
    uint64_t next_ticket_id_ = 0;
};

// ---------------------------------------------------------------------------
// DP imbalance telemetry: max/min/mean/skew across active DP groups.
// ---------------------------------------------------------------------------

struct DpSkewSnapshot {
    int dp_groups = 0;
    uint64_t max_val = 0;
    uint64_t min_val = 0;
    uint64_t sum = 0;
    uint64_t skew = 0;        // max_val - min_val
    double mean = 0.0;
    double skew_ratio = 1.0;  // max_val / mean; 1.0 when idle
    uint64_t vals[kStepFrameMaxRanks] = {};
};

inline DpSkewSnapshot compute_dp_skew(const uint64_t* vals, int dp_groups) noexcept {
    DpSkewSnapshot snap;
    const int n = std::clamp(dp_groups, 0, static_cast<int>(kStepFrameMaxRanks));
    snap.dp_groups = n;
    if (vals == nullptr || n <= 0) return snap;
    uint64_t mx = vals[0];
    uint64_t mn = vals[0];
    uint64_t sum = 0;
    for (int r = 0; r < n; ++r) {
        const uint64_t v = vals[r];
        snap.vals[r] = v;
        mx = (v > mx) ? v : mx;
        mn = (v < mn) ? v : mn;
        sum += v;
    }
    snap.max_val = mx;
    snap.min_val = mn;
    snap.sum = sum;
    snap.skew = mx - mn;
    snap.mean = double(sum) / double(n);
    snap.skew_ratio = (snap.mean > 0.0) ? (double(mx) / snap.mean) : 1.0;
    return snap;
}

// Lock-free per-DP counters feeding the skew snapshots above. Relaxed atomics: these are
// observability-only and never gate scheduling decisions.
class DpSkewCounters {
public:
    std::atomic<uint64_t> active_slots[kStepFrameMaxRanks] = {};
    std::atomic<uint64_t> completed_reqs[kStepFrameMaxRanks] = {};
    std::atomic<uint64_t> prefill_steps[kStepFrameMaxRanks] = {};
    std::atomic<uint64_t> decode_steps[kStepFrameMaxRanks] = {};
    std::atomic<uint64_t> prefill_tokens[kStepFrameMaxRanks] = {};
    std::atomic<uint64_t> decode_tokens[kStepFrameMaxRanks] = {};

    void reset() noexcept {
        for (size_t r = 0; r < kStepFrameMaxRanks; ++r) {
            active_slots[r].store(0, std::memory_order_relaxed);
            completed_reqs[r].store(0, std::memory_order_relaxed);
            prefill_steps[r].store(0, std::memory_order_relaxed);
            decode_steps[r].store(0, std::memory_order_relaxed);
            prefill_tokens[r].store(0, std::memory_order_relaxed);
            decode_tokens[r].store(0, std::memory_order_relaxed);
        }
    }

    DpSkewSnapshot snapshot_completed_skew(int dp_groups) const noexcept {
        return snapshot_of(completed_reqs, dp_groups);
    }

    DpSkewSnapshot snapshot_decode_step_skew(int dp_groups) const noexcept {
        return snapshot_of(decode_steps, dp_groups);
    }

    DpSkewSnapshot snapshot_prefill_step_skew(int dp_groups) const noexcept {
        return snapshot_of(prefill_steps, dp_groups);
    }

    DpSkewSnapshot snapshot_active_slot_skew(int dp_groups) const noexcept {
        return snapshot_of(active_slots, dp_groups);
    }

private:
    static DpSkewSnapshot snapshot_of(const std::atomic<uint64_t>* arr, int dp_groups) noexcept {
        const int n = std::clamp(dp_groups, 0, static_cast<int>(kStepFrameMaxRanks));
        uint64_t vals[kStepFrameMaxRanks] = {};
        for (int r = 0; r < n; ++r) vals[r] = arr[r].load(std::memory_order_relaxed);
        return compute_dp_skew(vals, n);
    }
};

}  // namespace g2m
