#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace g2m {

// Single pure-function SSOT for Gaudi2 compute_media_scheduler (ARCFARM_0) global fence
// counters [0..63] (qman_fw gaudi2_arc_common_packets.h: SCHED_ARC_GLOBAL_FENCE_COUNTERS_COUNT=64;
// Synapse ScalDev::numberOfFences=32 bump-allocates [0..31]; [32..59] unused by Synapse/SCAL).
inline constexpr uint32_t kSchedGlobalFenceCount   = 64u;
inline constexpr uint32_t kSynapseMaxReservedFence = 31u;
inline constexpr uint32_t kMaxHclBridgeLanes       = 2u;  // Lane 0 (MB0) & Lane 1 (MB1)

inline constexpr uint32_t kChainFenceId            = 63u; // mme_attention0 on-device chain barrier
inline constexpr uint32_t kHclWaitFenceId          = 62u; // Lane 0 SM3 LongMonitor -> compute wait
inline constexpr uint32_t kCommTpcDoneFenceId      = 61u; // mme_attention1 TPC done (DO NOT REUSE!)
inline constexpr uint32_t kCommTpcWaitFenceId      = 60u; // mme_attention1 SM3 wait (DO NOT REUSE!)
inline constexpr uint32_t kHclWaitFenceId1         = 59u; // Lane 1 SM3 LongMonitor -> compute wait

// SM2 mme_attention_monitors (tools/scal-g2m.json: base=621, size=1424 -> 1409 usable, 15 reserved):
//   -15..-14 (2 mons): chain_mon_hcl1_fence  (Lane 1: SM3 hcl_out_long_so[1]++ + fence63)
//   -13..-12 (2 mons): chain_mon_hcl1_host   (Lane 1: SM3 hcl_out_long_so[1]++ + host_sob)
//   -11      (1 mon):  chain_mon_gather      (original -11 preserved in place)
//   -10      (1 mon):  chain_mon_fence       (original -10 preserved in place)
//    -9      (1 mon):  chain_mon_host        (original  -9 preserved in place)
//    -8..-7  (2 mons): chain_mon_both        (original  -8 preserved in place)
//    -6      (1 mon):  chain_mon_hcl         (original  -6 preserved in place; Lane 0)
//    -5..-4  (2 mons): chain_mon_hcl_fence   (original  -5 preserved in place; Lane 0)
//    -3..-2  (2 mons): chain_mon_hcl_host    (original  -3 preserved in place; Lane 0)
//    -1      (1 mon):  chain_mon_hcl1        (Lane 1: SM3 hcl_out_long_so[1]++, reclaims tail spare)
inline constexpr uint32_t kSm2MmeAttentionMonCount = 1424u;
inline constexpr uint32_t kReservedChainMons       = 15u;
inline constexpr uint32_t kUsableChainMons         = kSm2MmeAttentionMonCount - kReservedChainMons; // 1409
inline constexpr uint32_t kMmeMonLimitDefault      = 112u;
inline constexpr uint32_t kTpcMonF2BaseDefault     = 1200u;
inline constexpr uint32_t kFg2aMaxMonitorEnd       = 1398u; // FG2-A [0..1397] <= 1409 (11 mons headroom)

// Strongly typed communication lane selector (shared by DirectRuntime SM2<->SM3 bridge and CommBackend).
enum class CommLane : uint8_t {
    Lane0 = 0, // Primary micro-batch / legacy single-lane path (Fence 62)
    Lane1 = 1, // Secondary TBO micro-batch path (Fence 59)
};

inline constexpr uint32_t to_lane_index(CommLane lane) noexcept {
    return static_cast<uint32_t>(lane);
}

inline uint32_t validate_hcl_bridge_lane(uint32_t lane, const char* site = "direct_mme") {
    if (lane >= kMaxHclBridgeLanes) {
        throw std::invalid_argument(std::string(site ? site : "direct_mme") +
                                    ": comm lane " + std::to_string(lane) +
                                    " out of range [0, " + std::to_string(kMaxHclBridgeLanes - 1u) + "]");
    }
    return lane;
}

inline uint32_t hcl_wait_fence_id_for_lane(uint32_t lane) {
    validate_hcl_bridge_lane(lane, "hcl_wait_fence_id_for_lane");
    return (lane == 0u) ? kHclWaitFenceId : kHclWaitFenceId1;
}

struct SyncSigEvent {
    int sob_rel = -1;     // >= 0 private SOB, -1 host/chain completion SOB, -2 async gather SOB
    uint32_t credits = 0; // static credits emitted; may be 0 when is_dyn_mme
};

struct SyncStageDesc {
    uint32_t stage_idx = 0;
    bool is_mme = false;
    uint32_t engine_mask = 0; // MME: bitmask 1/2/3; TPC: active TPC count 1..24
    int wait_sob = -1;
    uint32_t wait_target = 0;
    bool is_dyn_wait = false;
    bool is_dyn_mme = false;
    uint32_t fence_id = 3;
    uint32_t mon_first = 0;
    int opt_id = -1;
    std::vector<SyncSigEvent> sigs;
    uint32_t tpc_core_mask = 0; // Optional 24-bit TPC core bitmask (0 => [0..engine_mask-1])
};

struct SyncPoolLimits {
    uint32_t sob_off = 0;
    uint32_t sob_pool_cap = 254;      // 256 SM2 SOBs minus 2 reserved (gather + chain)
    uint32_t max_sob_per_plan = 254;  // 64 when lane > 0
    uint32_t mme_mon_begin = 0;
    uint32_t mme_mon_end = kMmeMonLimitDefault;
    uint32_t tpc_mon_begin = kMmeMonLimitDefault;
    uint32_t tpc_mon_end = kUsableChainMons; // 1424 SM2 monitors minus 15 reserved chain monitors = 1409
    uint32_t next_mme_mon = 0;
    uint32_t next_tpc_mon = kMmeMonLimitDefault;
    uint32_t max_sob_used = 0;
    uint32_t host_credits = 0;
    uint32_t dyn_host_credits = 0;
    uint64_t opt_mask = ~uint64_t(0);
};

struct SyncAuditReport {
    bool ok = true;
    uint32_t peak_sob_rel = 0;
    uint32_t mme_mons_used = 0;
    uint32_t tpc_mons_used = 0;
    std::vector<std::string> errors;
    std::vector<std::string> warnings;
};

// Static/runtime configuration of the dual-lane SM2 <-> SM3 hardware bridge on compute_media_scheduler.
struct HclBridgeFenceConfig {
    uint32_t mon_pool_base = 621u;
    uint32_t mon_pool_size = kSm2MmeAttentionMonCount;
    uint32_t reserved_chain_mons = kReservedChainMons;
    uint32_t enabled_lanes = kMaxHclBridgeLanes;

    uint32_t chain_fence_id = kChainFenceId;
    std::array<uint32_t, kMaxHclBridgeLanes> hcl_wait_fence_id{kHclWaitFenceId, kHclWaitFenceId1};
    uint32_t comm_tpc_done_fence_id = kCommTpcDoneFenceId;
    uint32_t comm_tpc_wait_fence_id = kCommTpcWaitFenceId;

    // SM3 8-aligned LongSOs and 4-aligned LongMonitors (0 = disabled when lane/comm_tpc inactive).
    std::array<uint32_t, kMaxHclBridgeLanes> hcl_out_long_so{1920u, 1912u};
    std::array<uint32_t, kMaxHclBridgeLanes> hcl_wait_sm3_mon{1624u, 1628u};
    bool comm_tpc_enabled = true;
    uint32_t comm_tpc_long_so = 1928u;
    uint32_t comm_tpc_sm3_mon = 1632u;

    // Relative offsets inside mme_attention_monitors [0..mon_pool_size-1] for all 10 reserved handles.
    struct MonSpan {
        const char* name = "";
        uint32_t rel_base = 0u;
        uint32_t count = 0u;
    };
    std::array<MonSpan, 10> chain_mon_spans{{
        {"chain_mon_hcl1_fence", kSm2MmeAttentionMonCount - 15u, 2u},
        {"chain_mon_hcl1_host",  kSm2MmeAttentionMonCount - 13u, 2u},
        {"chain_mon_gather",     kSm2MmeAttentionMonCount - 11u, 1u},
        {"chain_mon_fence",      kSm2MmeAttentionMonCount - 10u, 1u},
        {"chain_mon_host",       kSm2MmeAttentionMonCount -  9u, 1u},
        {"chain_mon_both",       kSm2MmeAttentionMonCount -  8u, 2u},
        {"chain_mon_hcl",        kSm2MmeAttentionMonCount -  6u, 1u},
        {"chain_mon_hcl_fence",  kSm2MmeAttentionMonCount -  5u, 2u},
        {"chain_mon_hcl_host",   kSm2MmeAttentionMonCount -  3u, 2u},
        {"chain_mon_hcl1",       kSm2MmeAttentionMonCount -  1u, 1u},
    }};
};

enum class DualLaneBridgeOpKind : uint8_t {
    SignalHcl = 0,    // Compute plan completes -> SM2 chain_mon increments hcl_out_long_so[lane]
    CommLaunch = 1,   // Comm stream on `lane` optionally waits on hcl_out_long_so[lane] >= dep_target & produces comm_seq[lane]++
    ArmWaitHcl = 2,   // Compute arms SM3 LongMonitor[lane] for comm_long_so[lane] >= target -> fence(lane)
    FenceWaitHcl = 3, // Compute executes FENCE_WAIT(fence_id, 1) consuming credit on `lane`
};

struct DualLaneBridgeOp {
    DualLaneBridgeOpKind kind = DualLaneBridgeOpKind::SignalHcl;
    uint32_t lane = 0u;
    uint32_t fence_id = kHclWaitFenceId; // Used by ArmWaitHcl / FenceWaitHcl (must match lane's fence!)
    uint64_t target = 0u;                // Wait target for CommLaunch (dep on compute) or ArmWaitHcl (dep on comm)
};

// Pure read-only black-box auditor checking Gaudi2 SM2 SOB/Monitor bounds,
// producer/consumer barrier credit pairing, and same-fence credit-stealing races.
SyncAuditReport audit_sync_stages(std::span<const SyncStageDesc> stages, const SyncPoolLimits& limits);

// Pure read-only hardware-bridge auditor checking scheduler fence non-collision (Fence 59 vs
// 60/61/62/63 & Synapse [0..31]), SM2 reserved monitor bounds (1409 usable, kTpcMonF2Base=1200,
// FG2-A [0..1397]), and SM3 LongSO/LongMonitor alignment & disjointness.
SyncAuditReport audit_hcl_bridge_config(const HclBridgeFenceConfig& cfg);

// Pure read-only state-machine auditor for interleaved Lane 0 (Fence 62) & Lane 1 (Fence 59)
// SM2 <-> SM3 token advancement, monitor arming, and fence-wait pairing.
SyncAuditReport audit_dual_lane_bridge_trace(std::span<const DualLaneBridgeOp> ops,
                                             uint32_t enabled_lanes = kMaxHclBridgeLanes);

} // namespace g2m
