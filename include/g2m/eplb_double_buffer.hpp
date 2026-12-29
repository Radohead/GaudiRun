// SPDX-License-Identifier: Apache-2.0
// Pure double-buffered dynamic EPLB controller (48+A+S, ep4_eplb_lut_buf_[2], Mode S1 trickle P2P).
// Zero SynapseAI / backend dependencies: compatible with both `native` and `hcl` step boundaries.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace g2m {

// Default opt-in posture for E7b step-boundary micro-drip P2P (G2-BUG-62).
// Default `false` keeps the Window 1 STW path until `--eplb-trickle 1` is explicitly requested.
inline constexpr bool kDefaultEplbTrickle = false;
// Must match comm_detail::kMaxP2pRecvs (32 ops per rank per direction per send_recv_batch call,
// strictly below ScaleUpArc kScaleUpSobRingCount = 64).
inline constexpr uint32_t kEplbMaxP2pRecvs = 32u;
inline constexpr uint32_t kEplbMaxP2pOpsPerRank = kEplbMaxP2pRecvs;

struct EplbCopyOp {
    int l = 0;
    int src_r = 0;
    int src_le = 0;
    int dst_r = 0;
    int dst_le = 0;
};

enum class EplbBufState : uint8_t {
    Idle = 0,
    Trickling = 1,
    ReadyToFlip = 2,
    GuardingFlip = 3,
    Cooldown = 4,
};

enum class EplbRollbackReason : uint8_t {
    None = 0,
    P2pError = 1,
    SkewRegression = 2,
    StepStall = 3,
    Manual = 4,
};

struct EplbPartition {
    int primary_experts = 48;  // Fixed identity experts per rank on EP8.
    int active_replicas = 0;   // A: live replica slots routed by active_buf.
    int staging_replicas = 0;  // S: disjoint staging slots populated by trickle P2P.
    int total_replicas() const noexcept { return active_replicas + staging_replicas; }
    int e_loc() const noexcept { return primary_experts + active_replicas + staging_replicas; }
};

// Splits `total_rep` replica slots into disjoint (A active, S staging) for double-buffered updates:
//   R=8 -> A=6, S=2; R=6 -> A=4, S=2; R=4 -> A=3, S=1; R=2 -> A=1, S=1; R<=1 -> A=R, S=0.
inline constexpr EplbPartition make_eplb_as_partition(int total_rep, int primary = 48) noexcept {
    EplbPartition p{primary, 0, 0};
    if (total_rep <= 0) return p;
    if (total_rep == 1) {
        p.active_replicas = 1;
        return p;
    }
    const int s = (total_rep >= 6) ? 2 : 1;
    p.staging_replicas = s;
    p.active_replicas = total_rep - s;
    return p;
}

// Returns true iff partition has both active and staging slots (physical A+S isolation possible).
inline constexpr bool eplb_can_enforce_as_staging(const EplbPartition& part) noexcept {
    return (part.active_replicas > 0) && (part.staging_replicas > 0);
}

// Exact device byte size of one [num_layers, num_experts] i32 EPLB LUT buffer (+60 KiB for 40x384).
inline constexpr uint64_t compute_eplb_lut_bytes(int num_layers = 40, int num_experts = 384) noexcept {
    return uint64_t(num_layers) * uint64_t(num_experts) * sizeof(int32_t);
}

struct EplbConfig {
    int num_layers = 40;
    int max_layers_per_step = 2;             // Mode S1 micro-drip: 1..2 layers per step boundary.
    uint64_t guard_window_ns = 15000000000ull; // 15 s post-flip monitoring window.
    uint64_t cooldown_ns = 15000000000ull;     // 15 s cooldown after rollback.
    double max_skew_regress_ratio = 1.05;      // Auto-rollback if post-flip skew > 1.05 * pre_flip skew.
    double max_step_ms_regress_ratio = 1.15;   // Optional stall guard if step time spikes > 15%.
};

struct EplbTrickleSlice {
    int layer_begin = 0;  // index into pending_layers_
    int layer_count = 0;
    int staging_buf = 1;
};

class EplbDoubleBufferController {
public:
    EplbDoubleBufferController() = default;

    void init(int total_replicas, const EplbConfig& cfg = EplbConfig{}) noexcept {
        cfg_ = cfg;
        if (cfg_.max_layers_per_step < 1) cfg_.max_layers_per_step = 1;
        if (cfg_.max_layers_per_step > 2) cfg_.max_layers_per_step = 2;
        part_ = make_eplb_as_partition(total_replicas);
        active_buf_ = 0;
        prev_buf_ = 0;
        state_ = EplbBufState::Idle;
        pending_layers_.clear();
        cursor_ = 0;
        epoch_ = 0;
        flip_ts_ns_ = 0;
        cooldown_until_ns_ = 0;
        pre_flip_skew_ = 1.0;
        pre_flip_step_ms_ = 0.0;
        last_rollback_reason_ = EplbRollbackReason::None;
        flips_ = 0;
        rollbacks_ = 0;
        trickled_layers_ = 0;
    }

    int active_buf() const noexcept { return active_buf_; }
    int staging_buf() const noexcept { return 1 - active_buf_; }
    int prev_buf() const noexcept { return prev_buf_; }
    EplbBufState state() const noexcept { return state_; }
    const EplbPartition& partition() const noexcept { return part_; }
    bool can_guard_rollback() const noexcept { return eplb_can_enforce_as_staging(part_); }
    EplbRollbackReason last_rollback_reason() const noexcept { return last_rollback_reason_; }
    uint64_t epoch() const noexcept { return epoch_; }
    uint64_t flips() const noexcept { return flips_; }
    uint64_t rollbacks() const noexcept { return rollbacks_; }
    uint64_t trickled_layers() const noexcept { return trickled_layers_; }
    size_t pending_remaining() const noexcept {
        return (cursor_ < pending_layers_.size()) ? (pending_layers_.size() - cursor_) : 0u;
    }

    bool can_begin_rebalance(uint64_t now_ns) const noexcept {
        if (state_ == EplbBufState::Idle) return true;
        if (state_ == EplbBufState::Cooldown) return now_ns >= cooldown_until_ns_;
        return false;
    }

    bool begin_rebalance(const std::vector<int>& dirty_layers,
                         uint64_t now_ns,
                         double baseline_skew,
                         double baseline_step_ms = 0.0) {
        if (!can_begin_rebalance(now_ns) || dirty_layers.empty()) return false;
        pending_layers_ = dirty_layers;
        cursor_ = 0;
        pre_flip_skew_ = (baseline_skew > 0.0) ? baseline_skew : 1.0;
        pre_flip_step_ms_ = (baseline_step_ms > 0.0) ? baseline_step_ms : 0.0;
        state_ = EplbBufState::Trickling;
        last_rollback_reason_ = EplbRollbackReason::None;
        return true;
    }

    // Returns the next 1..2 layer micro-drip slice for the step boundary (compatible with native & hcl).
    bool next_trickle_slice(EplbTrickleSlice& out, std::vector<int>& out_layers) {
        out_layers.clear();
        if (state_ != EplbBufState::Trickling || cursor_ >= pending_layers_.size()) return false;
        const int take = std::min<int>(cfg_.max_layers_per_step, int(pending_layers_.size() - cursor_));
        out.layer_begin = int(cursor_);
        out.layer_count = take;
        out.staging_buf = staging_buf();
        out_layers.reserve(size_t(take));
        for (int i = 0; i < take; ++i) {
            out_layers.push_back(pending_layers_[cursor_ + size_t(i)]);
        }
        return true;
    }

    // Commits a completed micro-drip slice; aborts cleanly on P2P error leaving active_buf untouched.
    void finish_trickle_slice(int count, bool p2p_ok, uint64_t now_ns) noexcept {
        if (state_ != EplbBufState::Trickling) return;
        if (!p2p_ok) {
            pending_layers_.clear();
            cursor_ = 0;
            last_rollback_reason_ = EplbRollbackReason::P2pError;
            ++rollbacks_;
            state_ = EplbBufState::Cooldown;
            cooldown_until_ns_ = now_ns + cfg_.cooldown_ns;
            return;
        }
        const size_t adv = std::min<size_t>(size_t(std::max(0, count)), pending_layers_.size() - cursor_);
        cursor_ += adv;
        trickled_layers_ += uint64_t(adv);
        if (cursor_ >= pending_layers_.size()) {
            state_ = EplbBufState::ReadyToFlip;
        }
    }

    // O(1) atomic buffer index flip once all trickled/staged layers landed cleanly in staging_buf.
    // P0-2 Fail-Closed: only enters rollback-capable GuardingFlip when physical A+S isolation is active
    // (S > 0 && allow_guard_rollback); otherwise (e.g. R < 2 in-place) transitions directly to Idle.
    bool flip_if_ready(uint64_t now_ns, bool allow_guard_rollback = true) noexcept {
        if (state_ != EplbBufState::ReadyToFlip) return false;
        const bool can_guard = allow_guard_rollback && can_guard_rollback();
        if (can_guard) {
            prev_buf_ = active_buf_;
            active_buf_ ^= 1;
            state_ = EplbBufState::GuardingFlip;
        } else {
            active_buf_ ^= 1;
            prev_buf_ = active_buf_;
            state_ = EplbBufState::Idle;
        }
        ++epoch_;
        ++flips_;
        flip_ts_ns_ = now_ns;
        pending_layers_.clear();
        cursor_ = 0;
        return true;
    }

    // Immediate O(1) (<10 us) rollback to prev_buf_.
    bool rollback(EplbRollbackReason reason, uint64_t now_ns) noexcept {
        if (reason == EplbRollbackReason::None) return false;
        if (state_ == EplbBufState::GuardingFlip || state_ == EplbBufState::ReadyToFlip) {
            if (state_ == EplbBufState::GuardingFlip) active_buf_ = prev_buf_;
            ++epoch_;
        }
        pending_layers_.clear();
        cursor_ = 0;
        last_rollback_reason_ = reason;
        ++rollbacks_;
        state_ = EplbBufState::Cooldown;
        cooldown_until_ns_ = now_ns + cfg_.cooldown_ns;
        return true;
    }

    // Post-flip 15 s guard observer: returns true if an automatic rollback fired.
    bool observe_post_flip(uint64_t now_ns, double measured_skew, double measured_step_ms = 0.0,
                           bool p2p_error = false) noexcept {
        if (state_ == EplbBufState::Cooldown) {
            if (now_ns >= cooldown_until_ns_) state_ = EplbBufState::Idle;
            return false;
        }
        if (state_ != EplbBufState::GuardingFlip) return false;
        if (p2p_error) {
            return rollback(EplbRollbackReason::P2pError, now_ns);
        }
        if (pre_flip_skew_ > 0.0 && measured_skew > pre_flip_skew_ * cfg_.max_skew_regress_ratio) {
            return rollback(EplbRollbackReason::SkewRegression, now_ns);
        }
        if (pre_flip_step_ms_ > 0.0 && measured_step_ms > pre_flip_step_ms_ * cfg_.max_step_ms_regress_ratio) {
            return rollback(EplbRollbackReason::StepStall, now_ns);
        }
        if (now_ns >= flip_ts_ns_ + cfg_.guard_window_ns) {
            state_ = EplbBufState::Idle;
        }
        return false;
    }

private:
    EplbConfig cfg_{};
    EplbPartition part_{};
    int active_buf_ = 0;
    int prev_buf_ = 0;
    EplbBufState state_ = EplbBufState::Idle;
    std::vector<int> pending_layers_;
    size_t cursor_ = 0;
    uint64_t epoch_ = 0;
    uint64_t flip_ts_ns_ = 0;
    uint64_t cooldown_until_ns_ = 0;
    double pre_flip_skew_ = 1.0;
    double pre_flip_step_ms_ = 0.0;
    EplbRollbackReason last_rollback_reason_ = EplbRollbackReason::None;
    uint64_t flips_ = 0;
    uint64_t rollbacks_ = 0;
    uint64_t trickled_layers_ = 0;
};

// Effective runtime gate for E7b trickle mode (Fail-Closed when S == 0, e.g. R <= 1).
inline constexpr bool eplb_trickle_effective(
    bool ep8_dyn_rep_active, bool requested_trickle, const EplbPartition& part) noexcept {
    return ep8_dyn_rep_active && requested_trickle && (part.staging_replicas > 0);
}

// P0-1: Broadcasts Rank 0's monotonic timestamp across all 8 ranks via `allgather_u64_fn`,
// guaranteeing bit-identical `synced_now_ns` so no rank can split across 15s guard/cooldown edges.
template <typename AllGatherU64Fn>
inline uint64_t sync_eplb_clock_ns(uint64_t local_now_ns, uint64_t& last_synced_ns,
                                   AllGatherU64Fn&& allgather_u64_fn) {
    std::array<uint64_t, 8> all_ns{};
    allgather_u64_fn(local_now_ns, all_ns);
    uint64_t synced = all_ns[0];
    if (synced < last_synced_ns) synced = last_synced_ns;
    last_synced_ns = synced;
    return synced;
}

// P0-2: Keeps host physical HBM residency table `slot_ge` strictly faithful to completed P2P chunks.
// Completed chunks publish the copied primary expert (`src_r * 48 + src_le`) into `dst_le`;
// failed chunks invalidate their destination slots to -1 (active pinned slots remain intact under A+S).
inline void apply_eplb_chunk_slot_ge_update(
    std::array<std::array<std::array<int16_t, 64>, 40>, 8>& slot_ge,
    const std::vector<EplbCopyOp>& chunk,
    bool chunk_ok) noexcept {
    for (const auto& c : chunk) {
        if (c.l < 0 || c.l >= 40 || c.dst_r < 0 || c.dst_r >= 8 || c.dst_le < 48 || c.dst_le >= 64) {
            continue;
        }
        if (chunk_ok && c.src_r >= 0 && c.src_r < 8 && c.src_le >= 0 && c.src_le < 48) {
            slot_ge[size_t(c.dst_r)][size_t(c.l)][size_t(c.dst_le)] = int16_t(c.src_r * 48 + c.src_le);
        } else {
            slot_ge[size_t(c.dst_r)][size_t(c.l)][size_t(c.dst_le)] = -1;
        }
    }
}

// P0-2: Fail-Closed identity LUT + routing reset (used when R < 2 in-place STW P2P fails partially).
inline void reset_eplb_to_identity_routing(
    int my_r,
    int total_replicas,
    std::vector<int32_t>& lut_host,
    std::array<std::array<int8_t, 384>, 40>& owner,
    std::array<std::array<int8_t, 384>, 40>& split_peer,
    std::array<std::array<std::array<int16_t, 64>, 40>, 8>& slot_ge) {
    lut_host.assign(40ull * 384ull, -1);
    for (int l = 0; l < 40; ++l) {
        for (int ge = 0; ge < 384; ++ge) {
            const int hr = ge / 48;
            owner[size_t(l)][size_t(ge)] = int8_t(hr);
            split_peer[size_t(l)][size_t(ge)] = -1;
            if (hr == my_r) {
                lut_host[size_t(l) * 384ull + size_t(ge)] = (ge % 48) & 0xff;
            }
        }
        for (int r = 0; r < 8; ++r) {
            for (int s = 0; s < total_replicas && (48 + s) < 64; ++s) {
                slot_ge[size_t(r)][size_t(l)][size_t(48 + s)] = -1;
            }
        }
    }
}

// Deterministically splits global EP8 copy ops into chunks where EVERY rank has BOTH
// <= max_ops_per_rank send descriptors AND <= max_ops_per_rank recv descriptors
// (strictly <= 32 < ScaleUpArc kScaleUpSobRingCount=64, keeping each copy's send+recv in one chunk).
// Identical input on all 8 ranks yields identical chunk boundaries and call counts.
inline std::vector<std::vector<EplbCopyOp>> plan_eplb_p2p_chunks(
    const std::vector<EplbCopyOp>& copies,
    uint32_t ops_per_copy,
    uint32_t max_ops_per_rank = kEplbMaxP2pOpsPerRank) {
    if (ops_per_copy == 0u || max_ops_per_rank < ops_per_copy) {
        throw std::invalid_argument("plan_eplb_p2p_chunks: invalid ops_per_copy/max_ops_per_rank");
    }
    std::vector<std::vector<EplbCopyOp>> chunks;
    if (copies.empty()) return chunks;
    std::array<uint32_t, 8> send_cnt{};
    std::array<uint32_t, 8> recv_cnt{};
    chunks.emplace_back();
    for (const auto& c : copies) {
        if (c.src_r < 0 || c.src_r >= 8 || c.dst_r < 0 || c.dst_r >= 8 || c.src_r == c.dst_r) {
            throw std::invalid_argument("plan_eplb_p2p_chunks: invalid src_r/dst_r in copy op");
        }
        if (send_cnt[size_t(c.src_r)] + ops_per_copy > max_ops_per_rank ||
            recv_cnt[size_t(c.dst_r)] + ops_per_copy > max_ops_per_rank) {
            chunks.emplace_back();
            send_cnt.fill(0u);
            recv_cnt.fill(0u);
        }
        chunks.back().push_back(c);
        send_cnt[size_t(c.src_r)] += ops_per_copy;
        recv_cnt[size_t(c.dst_r)] += ops_per_copy;
    }
    return chunks;
}

// Executes a global slice of copy ops across all 8 ranks in lockstep with per-chunk completion tracking:
//   - Always invokes `send_recv_fn(chunk)` on every rank (even when a rank has 0 local ops,
//     since send_recv_batch participates in collective oob_allgather).
//   - Always invokes `barrier_fn()` unconditionally outside any `if (!ops.empty())` guard.
//   - Always synchronizes chunk status via `agree_all_fn(chunk_ok)` so all ranks abort together.
//   - Invokes `on_chunk_done_fn(chunk, all_ok)` after each chunk's collective status settles.
template <typename SyncFn, typename SendRecvFn, typename BarrierFn, typename AgreeAllFn, typename OnChunkDoneFn>
inline bool execute_eplb_trickle_chunks_tracked(
    const std::vector<EplbCopyOp>& slice_copies,
    uint32_t ops_per_copy,
    uint32_t max_ops_per_rank,
    SyncFn&& sync_fn,
    SendRecvFn&& send_recv_fn,
    BarrierFn&& barrier_fn,
    AgreeAllFn&& agree_all_fn,
    OnChunkDoneFn&& on_chunk_done_fn) {
    std::vector<std::vector<EplbCopyOp>> chunks;
    bool plan_ok = true;
    try {
        chunks = plan_eplb_p2p_chunks(slice_copies, ops_per_copy, max_ops_per_rank);
    } catch (...) {
        plan_ok = false;
    }
    if (!plan_ok || chunks.empty()) {
        barrier_fn();
        return agree_all_fn(plan_ok);
    }
    for (const auto& chunk : chunks) {
        bool chunk_ok = true;
        try {
            sync_fn();
            send_recv_fn(chunk);
        } catch (...) {
            chunk_ok = false;
        }
        barrier_fn();
        const bool all_ok = agree_all_fn(chunk_ok);
        on_chunk_done_fn(chunk, all_ok);
        if (!all_ok) return false;
    }
    return true;
}

template <typename SyncFn, typename SendRecvFn, typename BarrierFn, typename AgreeAllFn>
inline bool execute_eplb_trickle_chunks(
    const std::vector<EplbCopyOp>& slice_copies,
    uint32_t ops_per_copy,
    uint32_t max_ops_per_rank,
    SyncFn&& sync_fn,
    SendRecvFn&& send_recv_fn,
    BarrierFn&& barrier_fn,
    AgreeAllFn&& agree_all_fn) {
    return execute_eplb_trickle_chunks_tracked(
        slice_copies, ops_per_copy, max_ops_per_rank,
        std::forward<SyncFn>(sync_fn),
        std::forward<SendRecvFn>(send_recv_fn),
        std::forward<BarrierFn>(barrier_fn),
        std::forward<AgreeAllFn>(agree_all_fn),
        [](const std::vector<EplbCopyOp>&, bool) {});
}

struct EplbLayerPlanResult {
    bool ok = false;
    std::array<std::array<int16_t, 64>, 8> next_slot_ge{};
    std::vector<EplbCopyOp> copies;
};

// Plans minimal P2P replica copies for layer `layer_id` on an 8-rank EP8 topology.
// When `enforce_as_staging == true` (E7b trickle mode), strictly enforces `EplbPartition` (A active, S staging):
//   - At most `part.active_replicas` foreign experts may be routed per rank (<= A).
//   - Every copy destination slot `dst_le = 48 + s` is strictly disjoint from all slots
//     currently referenced by `active_owner` / `active_peer` in `current_slot_ge`.
//   - Fails closed (`ok = false`) if `S <= 0` (for `R > 0`) or if `missing > free_staging`.
inline EplbLayerPlanResult plan_eplb_layer_copies(
    int layer_id,
    int total_replicas,
    const EplbPartition& part,
    bool enforce_as_staging,
    const std::array<int8_t, 384>& active_owner,
    const std::array<int8_t, 384>& active_peer,
    const std::array<int8_t, 384>& next_owner,
    const std::array<int8_t, 384>& next_peer,
    const std::array<std::array<int16_t, 64>, 8>& current_slot_ge) {
    EplbLayerPlanResult res;
    res.next_slot_ge = current_slot_ge;
    if (total_replicas < 0 || total_replicas > 16) return res;
    if (total_replicas == 0) {
        res.ok = true;
        return res;
    }
    if (enforce_as_staging && (part.total_replicas() != total_replicas ||
                               part.staging_replicas <= 0 || part.active_replicas <= 0)) {
        return res;
    }
    const int max_foreign = enforce_as_staging ? part.active_replicas : total_replicas;
    for (int r = 0; r < 8; ++r) {
        std::array<bool, 16> active_pinned{};
        if (enforce_as_staging) {
            for (int ge = 0; ge < 384; ++ge) {
                if (ge / 48 == r) continue;
                if (int(active_owner[size_t(ge)]) == r || int(active_peer[size_t(ge)]) == r) {
                    for (int s = 0; s < total_replicas; ++s) {
                        if (int(current_slot_ge[size_t(r)][size_t(48 + s)]) == ge) {
                            active_pinned[size_t(s)] = true;
                            break;
                        }
                    }
                }
            }
        }
        std::vector<int> need_foreign;
        for (int ge = 0; ge < 384; ++ge) {
            if (ge / 48 == r) continue;
            if (int(next_owner[size_t(ge)]) == r || int(next_peer[size_t(ge)]) == r) {
                need_foreign.push_back(ge);
            }
        }
        if (int(need_foreign.size()) > max_foreign) return EplbLayerPlanResult{false, current_slot_ge, {}};

        std::array<bool, 16> slot_reserved = active_pinned;
        std::vector<int> missing;
        for (int ge : need_foreign) {
            int found = -1;
            for (int s = 0; s < total_replicas; ++s) {
                if (int(current_slot_ge[size_t(r)][size_t(48 + s)]) == ge) {
                    found = s;
                    break;
                }
            }
            if (found >= 0) slot_reserved[size_t(found)] = true;
            else missing.push_back(ge);
        }
        size_t free_slots = 0u;
        for (int s = 0; s < total_replicas; ++s) {
            if (!slot_reserved[size_t(s)]) ++free_slots;
        }
        if (missing.size() > free_slots) return EplbLayerPlanResult{false, current_slot_ge, {}};

        int cur_s = 0;
        for (int ge : missing) {
            while (cur_s < total_replicas && slot_reserved[size_t(cur_s)]) ++cur_s;
            if (cur_s >= total_replicas) return EplbLayerPlanResult{false, current_slot_ge, {}};
            slot_reserved[size_t(cur_s)] = true;
            res.next_slot_ge[size_t(r)][size_t(48 + cur_s)] = int16_t(ge);
            res.copies.push_back(EplbCopyOp{layer_id, ge / 48, ge % 48, r, 48 + cur_s});
        }
    }
    res.ok = true;
    return res;
}

}  // namespace g2m
