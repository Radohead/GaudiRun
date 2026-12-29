#pragma once
// Internal Direct-SCAL QMAN packet helpers and Pimpl definitions shared by
// direct_mme.cpp, direct_mme_emit.cpp, and direct_mme_submit.cpp.
// Direct Gaudi2 MME + TPC + SRAM runtime via Synapse's SCAL instance + Tier-2 SM2<->SM3 HCL bridge.
#include "g2m/direct_mme.hpp"
#include "g2m/scal_ring.hpp"

#include <hlthunk.h>
#include <synapse_api.h>
#include <synapse_types.h>
#include "gaudi2/gaudi2.h"
#include "gaudi2/gaudi2_packets.h"

#include "gaudi2_direct/hcl/gaudi2_arc_sched_packets.h"
#include "gaudi2_direct/hcl/scal.h"
#include "gaudi2_direct/synapseai-core/gaudi2/asic_reg/gaudi2_blocks.h"
#include "gaudi2_direct/synapseai-core/gaudi2/gaudi2_tpc_descriptor.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <elf.h>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>


namespace g2m {
namespace direct_detail {

constexpr uint32_t kRateLimiter = 0x040404u;
constexpr uint32_t kOwnRing = 65536u;
constexpr uint32_t kOwnBudget = kOwnRing - 512u;
constexpr uint64_t kMme0FenceAddr = 0x1000007ffc0ca2dcull;
constexpr uint64_t kMme2FenceAddr = 0x1000007ffc4ca2dcull;

inline uint64_t fence_reg(uint64_t fence3_addr, uint32_t fence_id) {
    return fence3_addr - uint64_t(3 - fence_id) * 0x14ull;
}

inline uint64_t tpc_fence_addr(uint32_t index, uint32_t fence_id = 3) {
    return fence_reg(0x1000007ffc00a2dcull + uint64_t(index / 6) * 0x200000ull + uint64_t(index % 6) * 0x10000ull,
                     fence_id);
}

inline uint32_t tpc_hw_dtype(DType dt) {
    switch (dt) {
        case DType::I8:   return 0;
        case DType::I16:  return 1;
        case DType::I32:  return 2;
        case DType::U8:   return 3;
        case DType::BF16: return 6;
        case DType::F32:  return 7;
        case DType::F16:  return 8;
        case DType::F8_152: return 9;
        case DType::F8:   return 10;
        default: throw std::invalid_argument("direct_mme: unsupported TPC dtype");
    }
}

inline void push_reg(std::vector<char>& raw, uint16_t addr, uint32_t val, bool eng_barrier = false, bool msg_barrier = true) {
    const size_t off = raw.size();
    raw.resize(off + sizeof(packet_wreg32), 0);
    auto* p = reinterpret_cast<packet_wreg32*>(raw.data() + off);
    p->opcode = PACKET_WREG_32;
    p->msg_barrier = msg_barrier ? 1 : 0;
    p->reg_offset = addr;
    p->value = val;
    p->eng_barrier = eng_barrier ? 1 : 0;
}

inline void push_regs_bulk(std::vector<char>& raw, uint16_t addr, const uint32_t* words, uint32_t count,
                    bool eng_barrier, bool msg_barrier = true) {
    uint32_t i = 0;
    if ((addr & 7) == 4 && count >= 3) {
        push_reg(raw, addr, words[0], eng_barrier, msg_barrier);
        i = 1;
    }
    if (((addr + i * 4) & 7) == 0 && count - i >= 2) {
        const uint32_t pairs = (count - i) / 2;
        const size_t off = raw.size();
        raw.resize(off + sizeof(packet_wreg_bulk) + size_t(pairs) * 8, 0);
        auto* p = reinterpret_cast<packet_wreg_bulk*>(raw.data() + off);
        p->size64 = pairs;
        p->opcode = PACKET_WREG_BULK;
        p->msg_barrier = msg_barrier ? 1 : 0;
        p->eng_barrier = eng_barrier ? 1 : 0;
        p->reg_offset = uint16_t(addr + i * 4);
        std::memcpy(raw.data() + off + sizeof(packet_wreg_bulk), words + i, size_t(pairs) * 8);
        i += pairs * 2;
    }
    for (; i < count; ++i) push_reg(raw, uint16_t(addr + i * 4), words[i], i == 0 && eng_barrier, msg_barrier);
}

inline int64_t find_reg_payload(const std::vector<char>& raw, size_t from, uint32_t reg) {
    for (size_t off = from; off + 8 <= raw.size();) {
        const auto* p = reinterpret_cast<const packet_wreg32*>(raw.data() + off);
        if (p->opcode == PACKET_WREG_BULK) {
            const auto* b = reinterpret_cast<const packet_wreg_bulk*>(p);
            const uint32_t first = b->reg_offset, n = b->size64 * 2u;
            if (reg >= first && reg < first + n * 4u) return int64_t(off + 8 + (reg - first));
            off += 8 + size_t(b->size64) * 8;
            continue;
        }
        if (p->opcode == PACKET_MSG_LONG) {
            off += sizeof(packet_msg_long);
            continue;
        }
        if (p->opcode == PACKET_WREG_32 && p->reg_offset == reg)
            return int64_t(off + offsetof(packet_wreg32, value));
        off += 8;
    }
    return -1;
}

inline void push_timestamp(std::vector<char>& raw, uint64_t addr, bool eng_barrier, bool msg_barrier = false) {
    const size_t off = raw.size();
    raw.resize(off + sizeof(packet_msg_long), 0);
    auto* ml = reinterpret_cast<packet_msg_long*>(raw.data() + off);
    ml->value = 0u;
    ml->opcode = PACKET_MSG_LONG;
    ml->op = 1u;  // Gaudi2 QMAN hardware 32-bit 50 MHz timestamp write to HBM addr
    ml->weakly_ordered = 1u;
    ml->eng_barrier = eng_barrier ? 1u : 0u;
    ml->msg_barrier = msg_barrier ? 1u : 0u;
    ml->addr = addr;
}

inline void push_fence(std::vector<char>& raw, uint32_t id = 3, bool msg_barrier = true) {
    const size_t off = raw.size();
    raw.resize(off + sizeof(packet_fence), 0);
    auto* f = reinterpret_cast<packet_fence*>(raw.data() + off);
    f->opcode = PACKET_FENCE;
    f->msg_barrier = msg_barrier ? 1 : 0;
    f->id = id;
    f->target_val = 1;
    f->dec_val = 1;
}

inline void push_finish(std::vector<char>& raw, bool eng_barrier = true, bool msg_barrier = true) {
    const size_t off = raw.size();
    raw.resize(off + sizeof(packet_nop), 0);
    auto* p = reinterpret_cast<packet_nop*>(raw.data() + off);
    p->opcode = PACKET_NOP;
    p->eng_barrier = eng_barrier ? 1 : 0;
    p->msg_barrier = msg_barrier ? 1 : 0;
    p->swtc = 1;
}

inline bool validate_static_program(const std::vector<char>& raw, uint32_t group, bool allow_async_tick = false) {
    if (raw.empty() || (raw.size() % 8) != 0 || raw.size() > 8191) return false;
    for (size_t off = 0; off < raw.size(); off += 8) {
        const auto* p = reinterpret_cast<const packet_wreg32*>(raw.data() + off);
        if (p->opcode == PACKET_WREG_BULK) {
            const auto* b = reinterpret_cast<const packet_wreg_bulk*>(p);
            const uint32_t first = b->reg_offset;
            const uint32_t last = first + b->size64 * 8u - 4u;
            const bool allowed = (group == SCAL_MME_COMPUTE_GROUP)
                                     ? (first >= 0xb008 && last <= 0xb2dc)
                                     : (first >= 0xb5dc && last < 0xb5dc + sizeof(gaudi2::Gaudi2TpcDesc));
            if (!allowed || !b->size64 || (!allow_async_tick && !b->msg_barrier) || b->swtc ||
                off + 8 + size_t(b->size64) * 8 > raw.size())
                return false;
            off += size_t(b->size64) * 8;
            continue;
        }
        if (p->opcode == PACKET_WREG_32) {
            const uint32_t reg = p->reg_offset;
            const bool allowed = (group == SCAL_MME_COMPUTE_GROUP)
                                     ? ((reg >= 0xb008 && reg <= 0xb2dc) || reg == 0xb004)
                                     : ((reg >= 0xb5dc && reg < 0xb5dc + sizeof(gaudi2::Gaudi2TpcDesc)) ||
                                        reg == 0xbd94 || reg == 0xbd98);
            if (!allowed || (!allow_async_tick && !p->msg_barrier) || p->swtc) return false;
        } else if (p->opcode == PACKET_FENCE) {
            const auto* f = reinterpret_cast<const packet_fence*>(p);
            if ((f->id != 3 && f->id != 2) || f->target_val != 1 || f->dec_val != 1)
                return false;
        } else if (p->opcode == PACKET_MSG_LONG) {
            const auto* ml = reinterpret_cast<const packet_msg_long*>(p);
            if (!allow_async_tick || ml->op != 1u || ml->swtc || off + sizeof(packet_msg_long) > raw.size())
                return false;
            off += 8;  // loop adds another 8 -> total +16 bytes
        } else if (p->opcode == PACKET_NOP) {
            const auto* n = reinterpret_cast<const packet_nop*>(p);
            if (off + 8 != raw.size() || !n->swtc) return false;
        } else {
            return false;
        }
    }
    return reinterpret_cast<const packet_nop*>(raw.data() + raw.size() - 8)->opcode == PACKET_NOP;
}


inline double now_us() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::micro>(clock::now().time_since_epoch()).count();
}

inline uint32_t build_sm_arm_val(uint32_t so_idx, uint32_t sod15) {
    packet_msg_short f{};
    f.mon_arm_register.sync_group_id = (so_idx >> 3) & 0xFFu;
    f.mon_arm_register.mask = (~(1u << (so_idx & 7u))) & 0xFFu;
    f.mon_arm_register.mode = 0;  // BIG_EQUAL (>=)
    f.mon_arm_register.sync_value = sod15 & 0x7FFFu;
    return f.value;
}

inline uint32_t build_long_mon_config(uint32_t so_idx, uint32_t wr_num) {
    // Gaudi2 reg_mon_config: bit 0=long_sob, bits[5:6]=wr_num, bits[19:16]=msb_sid.
    return (1u << 0) | ((wr_num & 3u) << 5) | ((((so_idx >> 3) >> 8) & 0xfu) << 16);
}


struct BoundCommTpcCcb {
    scal_buffer_handle_t buf = nullptr;
    void* host = nullptr;
    uint32_t pi = 0u;
};

inline std::mutex& bound_comm_tpc_ccb_mu() {
    static std::mutex mu;
    return mu;
}

inline std::unordered_map<scal_stream_handle_t, BoundCommTpcCcb>& bound_comm_tpc_ccb_map() {
    static std::unordered_map<scal_stream_handle_t, BoundCommTpcCcb> map;
    return map;
}

}  // namespace direct_detail

using namespace direct_detail;

struct PreparedEcb {
    uint64_t meta_core_addr = 0;
    uint64_t code_dev_addr = 0;
    uint32_t group = 0;
    std::vector<uint32_t> engine_offsets;
    std::vector<char> shadow;
    bool dirty = false;
};

struct DirectRuntime::Impl {
    DirectRuntime::Options opt;
    synDeviceId dev_id = 0;
    int fd = -1;
    uint64_t sram_base = 0;
    uint64_t sram_size = 0;
    uint64_t sram_usable = 0;

    scal_handle_t scal = nullptr;
    scal_stream_handle_t stream = nullptr;
    scal_host_fence_counter_handle_t fence = nullptr;
    scal_pool_handle_t host_pool = nullptr;
    scal_pool_handle_t hbm_pool = nullptr;
    struct PoolUse {
        std::atomic<uint64_t> code{0};
        std::atomic<uint64_t> meta{0};
        std::atomic<uint32_t> plans{0};
    };
    std::shared_ptr<PoolUse> pool_use = std::make_shared<PoolUse>();
    std::shared_ptr<DirectCodePoolAllocator> code_pool_alloc = std::make_shared<DirectCodePoolAllocator>();
    struct InflightChainRec {
        uint32_t credits = 0;
        std::vector<DirectPlan*> plans;
    };
    std::deque<InflightChainRec> inflight_chains;
    void release_inflight_chains_for_credits(uint64_t drained_credits) noexcept {
        uint64_t rem = drained_credits;
        while (rem > 0ull && !inflight_chains.empty()) {
            auto& front = inflight_chains.front();
            if (rem >= front.credits) {
                rem -= front.credits;
                for (DirectPlan* pl : front.plans) {
                    if (pl) pl->unpin_inflight();
                }
                inflight_chains.pop_front();
            } else {
                front.credits -= static_cast<uint32_t>(rem);
                rem = 0ull;
            }
        }
    }
    scal_pool_handle_t bin_pool = nullptr;
    scal_buffer_handle_t cmd_buf = nullptr;
    void* commands = nullptr;
    volatile const uint64_t* host_counter = nullptr;
    const uint64_t* host_req_counter = nullptr;

    uint32_t pi = 0;
    uint32_t run_start = 0;
    uint32_t sub_align = 1;
    uint32_t cmd_align = 64;
    uint32_t host_sob = 0;
    uint32_t sob_base = 0, sob_count = 0;
    uint32_t mon_base = 0, mon_count = 0;
    uint64_t sched_dccm_mq = 0;
    uint64_t host_sob_addr64 = 0;

    // Reserved SM2 chain monitors at the top of mme_attention_monitors (15 monitors reserved, 1409 usable):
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
    static constexpr uint32_t kReservedChainMons = g2m::kReservedChainMons;       // 15
    static constexpr uint32_t kChainFenceId = g2m::kChainFenceId;                 // 63
    static constexpr uint32_t kHclWaitFenceId = g2m::kHclWaitFenceId;             // 62 (Lane 0)
    static constexpr uint32_t kCommTpcDoneFenceId = g2m::kCommTpcDoneFenceId;     // 61 (mme_attention1)
    static constexpr uint32_t kCommTpcWaitFenceId = g2m::kCommTpcWaitFenceId;     // 60 (mme_attention1)
    static constexpr uint32_t kHclWaitFenceId1 = g2m::kHclWaitFenceId1;           // 59 (Lane 1)
    static constexpr uint32_t kMaxHclLanes = g2m::kMaxHclBridgeLanes;             // 2
    static constexpr size_t kPdmaTxOff = 65536;  // [0..48K): PDMA_RX (up to 384*24*4=36864B), [48K..64K): meta_src (up to 16K), [64K..cap): DynMME TX
    static constexpr uint64_t kDefaultWaitTimeoutUs = 10000000ull;  // 10.0s fail-closed ceiling under NUMA reclaim / disk pread jitter
    uint32_t chain_sob = 0;
    uint32_t gather_sob = 0;            // sob_base + sob_count - 2: dedicated async moe_gather completion SOB
    uint32_t comm_tpc_sob = 0;          // tail entry of SM2 compute_completion_queues_sfg_sos (disjoint from mme_attention_sos)
    uint32_t comm_tpc_mon = 0;          // tail 2 entries of SM2 compute_completion_queue_sfg_monitors (SM3 comm_tpc_long_so++ + fence61)
    uint32_t chain_mon_hcl1_fence = 0;  // -15..-14 (2 mons): SM3 hcl_out_long_so[1]++ + fence63
    uint32_t chain_mon_hcl1_host = 0;   // -13..-12 (2 mons): SM3 hcl_out_long_so[1]++ + host_sob
    uint32_t chain_mon_gather = 0;      // -11 (1 mon): gather_sob -> chain_sob (+1)
    uint32_t chain_mon_fence = 0;       // -10 (1 mon): fence63
    uint32_t chain_mon_host = 0;        //  -9 (1 mon): host_sob
    uint32_t chain_mon_both = 0;        //  -8..-7 (2 mons): fence63 + host_sob
    uint32_t chain_mon_hcl = 0;         //  -6 (1 mon): SM3 hcl_out_long_so[0]++
    uint32_t chain_mon_hcl_fence = 0;   //  -5..-4 (2 mons): SM3 hcl_out_long_so[0]++ + fence63
    uint32_t chain_mon_hcl_host = 0;    //  -3..-2 (2 mons): SM3 hcl_out_long_so[0]++ + host_sob
    uint32_t chain_mon_hcl1 = 0;        //  -1 (1 mon): SM3 hcl_out_long_so[1]++
    bool chain_enabled = false;
    ScalStreamRingTracker ring_tracker;

    // Tier-2 SM2 <-> SM3 Dual-Lane LongSO bridge state (Lane 0: Fence 62, Lane 1: Fence 59)
    bool hcl_bridge_enabled = false;
    uint32_t hcl_bridge_lanes = 0;
    std::array<uint32_t, kMaxHclLanes> hcl_out_long_so{0u, 0u};
    std::array<uint64_t, kMaxHclLanes> hcl_out_long_so_addr64{0ull, 0ull};
    std::array<std::atomic<uint64_t>, kMaxHclLanes> hcl_out_seq{};
    std::array<uint32_t, kMaxHclLanes> hcl_wait_sm3_mon{0u, 0u};
    uint64_t wa_sob_addr64 = 0;
    std::array<uint32_t, kMaxHclLanes> sm3_mon_configured_so{~0u, ~0u};
    std::array<uint64_t, kMaxHclLanes> sm3_mon_prev_target{0ull, 0ull};

    // Dedicated `mme_attention1` async TPC-reduce lane (completely disjoint from mme_attention0;
    // serialized by comm_tpc_mu so dual-lane ScaleUpArc host threads never race on its CCB ring).
    mutable std::mutex comm_tpc_mu;
    bool comm_tpc_enabled = false;
    scal_stream_handle_t comm_tpc_stream = nullptr;
    scal_buffer_handle_t comm_tpc_cmd_buf = nullptr;
    void* comm_tpc_commands = nullptr;
    uint32_t comm_tpc_pi = 0;
    uint32_t comm_tpc_sub_align = 1;
    uint32_t comm_tpc_cmd_align = 64;
    uint32_t comm_tpc_long_so = 0;
    uint64_t comm_tpc_long_so_addr64 = 0;
    std::atomic<uint64_t> comm_tpc_seq{0ull};
    uint32_t comm_tpc_sm3_mon = 0;
    uint32_t comm_tpc_sm3_cfg_so = ~0u;
    uint64_t comm_tpc_sm3_prev_target = 0;
    volatile uint32_t* sm3_objs = nullptr;
    std::deque<std::pair<uint32_t, uint64_t>> comm_tpc_ring_q;

    std::array<uint64_t, 2048> mon_cfg{};
    std::array<uint8_t, 2048> mon_wr{};
    bool mon_rearm_only = true;

    std::mutex isa_mu;
    std::map<std::string, uint64_t> isa_cache;
    std::unordered_map<uint64_t, std::string> isa_names;
    // Phase 8 W0.1: Opt-in zero-fence 50 MHz hardware timestamp profiler (null when disabled -> 0 alloc, 0 overhead).
    struct TickSlotMeta {
        std::string plan_tag;
        std::string op_name;
        bool is_mme = false;
        bool is_dyn = false;
        uint32_t stage_idx = 0;
        uint32_t active_engines = 0;
        uint32_t engine_mask = 0;
        bool alive = true;
    };
    struct TickProfState {
        static constexpr uint32_t kSlotBytes = 256u;     // 64 x u32: [0..23]=t_start[eng], [32..55]=t_end[eng]
        static constexpr uint32_t kSentinel = 0xA5A55A5Au;
        bool enabled = false;
        uint32_t max_slots = 0;
        uint32_t sink_slot = 0;      // reserved last slot for overflow discard (never read by collect)
        uint32_t dyn_base = 0;
        uint32_t static_used = 0;
        uint32_t dyn_used = 0;
        uint32_t dropped = 0;
        uint64_t dev_addr = 0;
        double mhz = 49.97681;
        std::vector<TickSlotMeta> static_meta;
        std::vector<TickSlotMeta> dyn_meta;
        std::mutex mu;
        std::unordered_map<void*, std::function<void()>> rebound_restorers;

        uint64_t start_addr(uint32_t slot, uint32_t eng) const {
            return dev_addr + uint64_t(slot) * kSlotBytes + uint64_t(eng) * 4ull;
        }
        uint64_t end_addr(uint32_t slot, uint32_t eng) const {
            return dev_addr + uint64_t(slot) * kSlotBytes + uint64_t(32u + eng) * 4ull;
        }
        int32_t alloc_static(const TickSlotMeta& m) {
            if (!enabled || static_used >= dyn_base) {
                if (enabled) ++dropped;
                return -1;
            }
            const uint32_t idx = static_used++;
            static_meta.push_back(m);
            return int32_t(idx);
        }
        int32_t alloc_dyn(const TickSlotMeta& m) {
            if (!enabled || dyn_base + dyn_used >= sink_slot) {
                if (enabled) ++dropped;
                return -1;
            }
            const uint32_t idx = dyn_base + dyn_used++;
            dyn_meta.push_back(m);
            return int32_t(idx);
        }
    };
    std::shared_ptr<TickProfState> tick_prof;
    DirectRuntime::PdmaScatterStats pdma_scatter_stats{};
    synStreamHandle patch_stream = nullptr;
    void* patch_stage = nullptr;
    size_t patch_stage_cap = 0;
    scal_buffer_handle_t pdma_buf = nullptr;
    void* pdma_host = nullptr;
    uint64_t pdma_dev = 0;
    size_t pdma_cap = 0;
    size_t pdma_tx_ring_off = 0;
    // Dedicated disjoint host_shared staging for overlapped PDMA_RX [0..8K) & DirectDynMmeSet TX [8K..cap):
    scal_buffer_handle_t pdma_dyn_buf = nullptr;
    void* pdma_dyn_host = nullptr;
    uint64_t pdma_dyn_dev = 0;
    size_t pdma_dyn_cap = 0;
    // Dedicated 4 KiB ping-pong staging for zero-bounce async commit PDMA_H2D -> fence63:
    scal_buffer_handle_t pdma_ctrl_buf = nullptr;
    void* pdma_ctrl_host = nullptr;
    uint64_t pdma_ctrl_dev = 0;
    uint32_t pdma_ctrl_slot = 0;
    // Dedicated disjoint ring staging for async scatter PDMA_H2D -> fence63 (never aliased by flush_patches / sync PDMA!):
    scal_buffer_handle_t pdma_f63_buf = nullptr;
    void* pdma_f63_host = nullptr;
    uint64_t pdma_f63_dev = 0;
    size_t pdma_f63_cap = 0;
    HostPcieMapAtomicCounters pcie_map_counters;
    std::atomic<uint32_t> pcie_4k_warn_count{0};
    std::shared_ptr<SramCodeBumpPool> sram_code_pool;

    ~Impl() {
        while (!inflight_chains.empty()) {
            for (DirectPlan* pl : inflight_chains.front().plans) {
                if (pl) pl->unpin_inflight();
            }
            inflight_chains.pop_front();
        }
        if (tick_prof && tick_prof->dev_addr) {
            synDeviceFree(dev_id, tick_prof->dev_addr, 0);
            tick_prof->dev_addr = 0;
            tick_prof->enabled = false;
        }
        {
            std::lock_guard<std::mutex> clk(comm_tpc_mu);
            const uint64_t cseq = comm_tpc_seq.load(std::memory_order_acquire);
            if (comm_tpc_enabled && cseq > 0u) {
                try { wait_comm_tpc_seq(cseq, 2000000ull); } catch (...) {}
            }
        }
        // Keep the bound mme_attention1 CCB alive for the lifetime of the SCAL stream
        // (matching mme_attention0 cmd_buf; G2-BUG-05 forbids re-binding or freeing an
        // active SCAL stream CCB) and persist the monotonic PI so a subsequent
        // DirectRuntime on the same Device resumes seamlessly without PI==CI stall.
        if (comm_tpc_stream && comm_tpc_cmd_buf) {
            std::lock_guard<std::mutex> lk(direct_detail::bound_comm_tpc_ccb_mu());
            auto& entry = direct_detail::bound_comm_tpc_ccb_map()[comm_tpc_stream];
            entry.buf = comm_tpc_cmd_buf;
            entry.host = comm_tpc_commands;
            entry.pi = comm_tpc_pi;
        }
        if (patch_stream) synStreamDestroy(patch_stream);
        if (patch_stage) synHostFree(dev_id, patch_stage, 0);
        if (pdma_f63_buf) scal_free_buffer(pdma_f63_buf);
        if (pdma_ctrl_buf) scal_free_buffer(pdma_ctrl_buf);
        if (pdma_dyn_buf) scal_free_buffer(pdma_dyn_buf);
        if (pdma_buf) scal_free_buffer(pdma_buf);
    }

    void ensure_pdma_f63_buf(size_t bytes) {
        if (pdma_f63_buf && bytes <= pdma_f63_cap) return;
        if (bytes > (~size_t(0)) - 4095u)
            throw std::runtime_error("direct_mme: pdma_f63 buffer size overflow");
        if (pdma_f63_buf) {
            scal_free_buffer(pdma_f63_buf);
            pdma_f63_buf = nullptr;
            pdma_f63_host = nullptr;
            pdma_f63_dev = 0;
            pdma_f63_cap = 0;
            pdma_tx_ring_off = 0;
        }
        const size_t new_cap = std::max<size_t>((bytes + 4095u) & ~size_t(4095u), 1024u << 10);
        scal_buffer_handle_t new_buf = nullptr;
        if (scal_allocate_buffer(host_pool, new_cap, &new_buf))
            throw std::runtime_error("direct_mme: cannot allocate host_shared pdma_f63 buffer");
        scal_buffer_info_t bi{};
        if (scal_buffer_get_info(new_buf, &bi) || !bi.host_address || !bi.device_address) {
            scal_free_buffer(new_buf);
            throw std::runtime_error("direct_mme: host_shared pdma_f63 buffer info missing");
        }
        pdma_f63_buf = new_buf;
        pdma_f63_host = bi.host_address;
        pdma_f63_dev = bi.device_address;
        pdma_f63_cap = new_cap;
        pdma_tx_ring_off = 0;
    }

    void ensure_pdma_ctrl_buf() {
        if (pdma_ctrl_buf) return;
        scal_buffer_handle_t new_buf = nullptr;
        if (scal_allocate_buffer(host_pool, 4096u, &new_buf))
            throw std::runtime_error("direct_mme: cannot allocate host_shared pdma_ctrl buffer");
        scal_buffer_info_t bi{};
        if (scal_buffer_get_info(new_buf, &bi) || !bi.host_address || !bi.device_address) {
            scal_free_buffer(new_buf);
            throw std::runtime_error("direct_mme: host_shared pdma_ctrl buffer info missing");
        }
        pdma_ctrl_buf = new_buf;
        pdma_ctrl_host = bi.host_address;
        pdma_ctrl_dev = bi.device_address;
    }

    void ensure_pdma_buf(size_t bytes) {
        if (pdma_buf && bytes <= pdma_cap) return;
        if (bytes > (~size_t(0)) - 4095u)
            throw std::runtime_error("direct_mme: pdma buffer size overflow");
        if (pdma_buf) {
            scal_free_buffer(pdma_buf);
            pdma_buf = nullptr;
            pdma_host = nullptr;
            pdma_dev = 0;
            pdma_cap = 0;
        }
        const size_t new_cap = std::max<size_t>((bytes + 4095u) & ~size_t(4095u), 256u << 10);
        scal_buffer_handle_t new_buf = nullptr;
        if (scal_allocate_buffer(host_pool, new_cap, &new_buf))
            throw std::runtime_error("direct_mme: cannot allocate host_shared pdma buffer");
        scal_buffer_info_t bi{};
        if (scal_buffer_get_info(new_buf, &bi) || !bi.host_address || !bi.device_address) {
            scal_free_buffer(new_buf);
            throw std::runtime_error("direct_mme: host_shared pdma buffer info missing host/device addr");
        }
        pdma_buf = new_buf;
        pdma_host = bi.host_address;
        pdma_dev = bi.device_address;
        pdma_cap = new_cap;
    }

    void ensure_pdma_dyn_buf(size_t tx_bytes) {
        if (tx_bytes > (~size_t(0)) - kPdmaTxOff - 4095u)
            throw std::runtime_error("direct_mme: pdma_dyn buffer size overflow");
        const size_t need = kPdmaTxOff + tx_bytes;
        if (pdma_dyn_buf && need <= pdma_dyn_cap) return;
        if (pdma_dyn_buf) {
            scal_free_buffer(pdma_dyn_buf);
            pdma_dyn_buf = nullptr;
            pdma_dyn_host = nullptr;
            pdma_dyn_dev = 0;
            pdma_dyn_cap = 0;
        }
        const size_t new_cap = std::max<size_t>((need + 4095u) & ~size_t(4095u), 1024u << 10);
        scal_buffer_handle_t new_buf = nullptr;
        if (scal_allocate_buffer(host_pool, new_cap, &new_buf))
            throw std::runtime_error("direct_mme: cannot allocate host_shared pdma_dyn buffer");
        scal_buffer_info_t bi{};
        if (scal_buffer_get_info(new_buf, &bi) || !bi.host_address || !bi.device_address) {
            scal_free_buffer(new_buf);
            throw std::runtime_error("direct_mme: host_shared pdma_dyn buffer info missing host/device addr");
        }
        pdma_dyn_buf = new_buf;
        pdma_dyn_host = bi.host_address;
        pdma_dyn_dev = bi.device_address;
        pdma_dyn_cap = new_cap;
    }

    void emit_pdma_batch(uint32_t group, uint32_t dir, const sched_arc_pdma_commands_params_t* ps, uint32_t count,
                         uint32_t sig_sob_abs) {
        struct __attribute__((aligned(4), packed)) Cmd2 {
            sched_arc_cmd_pdma_batch_transfer_t hdr;
            sched_arc_pdma_commands_params_t p[2];
        } cmd{};
        cmd.hdr.opcode = SCHED_COMPUTE_ARC_CMD_PDMA_BATCH_TRANSFER;
        cmd.hdr.engine_group_type = group;
        cmd.hdr.watch_dog_sig_value = 0;
        cmd.hdr.signal_to_cg = 0;
        cmd.hdr.workload_type = ENG_PDMA_ARC_CMD_BATCH_NO_FRAGMENTATION;
        cmd.hdr.stream_ctxt_id = dir;
        cmd.hdr.api_id = 0;
        cmd.hdr.has_payload = 1;
        cmd.hdr.batch_count = count;
        cmd.hdr.pay_data = 0x80000001u;
        cmd.hdr.pay_addr = uint32_t(mmDCORE2_SYNC_MNGR_OBJS_BASE + sig_sob_abs * 4);
        for (uint32_t i = 0; i < count; ++i) cmd.p[i] = ps[i];
        append(&cmd, 16u + 20u * count);
        if (sig_sob_abs == host_sob && host_sob_addr64 != 0ull) note_host_signal(1u);
    }

    void emit_pdma_1(uint32_t group, uint32_t dir, uint64_t src, uint64_t dst, uint32_t bytes, uint32_t sig_sob_abs) {
        sched_arc_pdma_commands_params_t p{bytes, src, dst};
        emit_pdma_batch(group, dir, &p, 1, sig_sob_abs);
    }

    void ensure_patch_buf(size_t bytes) {
        if (!patch_stream) check(synStreamCreateGeneric(&patch_stream, dev_id, 0), "direct_mme patch stream");
        if (bytes > patch_stage_cap) {
            const size_t new_cap = std::max<size_t>(bytes, 256u << 10);
            void* new_stage = nullptr;
            check(synHostMalloc(dev_id, new_cap, 0, &new_stage), "direct_mme patch stage");
            if (patch_stage) {
                synHostFree(dev_id, patch_stage, 0);
                patch_stage = nullptr;
                patch_stage_cap = 0;
            }
            patch_stage = new_stage;
            patch_stage_cap = new_cap;
        }
    }

    void begin() { run_start = pi; }
    char* slot() { return static_cast<char*>(commands) + (pi & (kOwnRing - 1)); }

    void reserve(uint32_t bytes) {
        const uint32_t rem = cmd_align - (pi % cmd_align);
        const uint32_t pad = rem < bytes ? rem : 0;
        if (pi - run_start + pad + bytes > kOwnBudget)
            throw std::runtime_error("direct_mme: SCAL command buffer overflow (>64 KiB)");
        if (pad) {
            auto* nop = reinterpret_cast<sched_arc_cmd_nop_t*>(slot());
            nop->opcode = SCHED_COMPUTE_ARC_CMD_NOP;
            nop->padding_count = pad / 4 - 1;
            pi += pad;
        }
    }

    void append(const void* data, uint32_t bytes) {
        if (bytes > cmd_align || (bytes % 4) != 0) throw std::runtime_error("direct_mme: bad SCAL cmd size");
        reserve(bytes);
        std::memcpy(slot(), data, bytes);
        pi += bytes;
    }

    void lbw(uint64_t addr, uint32_t val) {
        sched_arc_cmd_lbw_write_t w{};
        w.opcode = SCHED_COMPUTE_ARC_CMD_LBW_WRITE;
        w.dst_addr = uint32_t(addr);
        w.src_data = val;
        append(&w, sizeof(w));
        if (host_sob_addr64 != 0ull && addr == host_sob_addr64 && (val & 0x80000000u) != 0u) {
            const uint32_t inc = val & 0x7fffu;
            if (inc > 0u) note_host_signal(inc);
        }
    }

    void fence_wait(uint32_t fence_id, uint32_t target = 1) {
        sched_arc_cmd_fence_wait_t w{};
        w.opcode = SCHED_COMPUTE_ARC_CMD_FENCE_WAIT;
        w.fence_id = fence_id;
        w.target = target;
        append(&w, sizeof(w));
    }

    void cfg_chain_monitor_1(uint32_t monitor, uint32_t sob, uint64_t dst, uint32_t payload) {
        const uint64_t base = mmDCORE2_SYNC_MNGR_OBJS_BASE;
        packet_msg_short f{};
        f.mon_config_register.msb_sid = (sob / 8) >> 8;
        lbw(base + 0x10000 + monitor * 4, f.value);
        lbw(base + 0x8000 + monitor * 4, uint32_t(dst));
        lbw(base + 0xa000 + monitor * 4, uint32_t(dst >> 32));
        lbw(base + 0xc000 + monitor * 4, payload);
    }

    void cfg_chain_monitor_2(uint32_t monitor, uint32_t sob, uint64_t dst0, uint32_t pay0, uint64_t dst1, uint32_t pay1) {
        const uint64_t base = mmDCORE2_SYNC_MNGR_OBJS_BASE;
        const uint64_t dsts[2] = {dst0, dst1};
        const uint32_t pays[2] = {pay0, pay1};
        for (uint32_t i = 0; i < 2; ++i) {
            packet_msg_short f{};
            f.mon_config_register.msb_sid = (sob / 8) >> 8;
            f.mon_config_register.wr_num = i ? 0 : 1;
            const uint32_t m = monitor + i;
            lbw(base + 0x10000 + m * 4, f.value);
            lbw(base + 0x8000 + m * 4, uint32_t(dsts[i]));
            lbw(base + 0xa000 + m * 4, uint32_t(dsts[i] >> 32));
            lbw(base + 0xc000 + m * 4, pays[i]);
        }
    }

    void arm_only(uint32_t monitor, uint32_t sob, uint32_t target) {
        const uint64_t base = mmDCORE2_SYNC_MNGR_OBJS_BASE;
        lbw(base + 0xe000 + monitor * 4, build_sm_arm_val(sob, target));
    }

    uint32_t require_hcl_lane(uint32_t lane, const char* site) const {
        g2m::validate_hcl_bridge_lane(lane, site);
        if (!hcl_bridge_enabled) {
            throw std::runtime_error(std::string(site ? site : "direct_mme") +
                                     ": HCL bridge not enabled (use scal-g2m.json)");
        }
        if (lane >= hcl_bridge_lanes) {
            throw std::runtime_error(std::string(site ? site : "direct_mme") +
                                     ": comm lane " + std::to_string(lane) +
                                     " unavailable (hcl_bridge_lanes=" +
                                     std::to_string(hcl_bridge_lanes) + ")");
        }
        return lane;
    }

    uint64_t next_hcl_out_seq(uint32_t lane) noexcept {
        return hcl_out_seq[lane].fetch_add(1ull, std::memory_order_acq_rel) + 1ull;
    }

    uint32_t select_hcl_chain_mon(uint32_t lane, bool also_fence63, bool also_host) const {
        require_hcl_lane(lane, "select_hcl_chain_mon");
        if (lane == 0u) {
            return also_fence63 ? chain_mon_hcl_fence
                                : (also_host ? chain_mon_hcl_host : chain_mon_hcl);
        }
        return also_fence63 ? chain_mon_hcl1_fence
                            : (also_host ? chain_mon_hcl1_host : chain_mon_hcl1);
    }

    g2m::HclBridgeFenceConfig make_hcl_bridge_audit_config() const noexcept {
        g2m::HclBridgeFenceConfig cfg{};
        cfg.mon_pool_base = mon_base;
        cfg.mon_pool_size = mon_count;
        cfg.reserved_chain_mons = kReservedChainMons;
        cfg.enabled_lanes = hcl_bridge_lanes ? hcl_bridge_lanes : 1u;
        cfg.chain_fence_id = kChainFenceId;
        cfg.hcl_wait_fence_id = {kHclWaitFenceId, kHclWaitFenceId1};
        cfg.comm_tpc_done_fence_id = kCommTpcDoneFenceId;
        cfg.comm_tpc_wait_fence_id = kCommTpcWaitFenceId;
        cfg.hcl_out_long_so = hcl_out_long_so;
        cfg.hcl_wait_sm3_mon = hcl_wait_sm3_mon;
        cfg.comm_tpc_enabled = comm_tpc_enabled;
        cfg.comm_tpc_long_so = comm_tpc_long_so;
        cfg.comm_tpc_sm3_mon = comm_tpc_sm3_mon;
        cfg.chain_mon_spans = {{
            {"chain_mon_hcl1_fence", chain_mon_hcl1_fence - mon_base, 2u},
            {"chain_mon_hcl1_host",  chain_mon_hcl1_host - mon_base,  2u},
            {"chain_mon_gather",     chain_mon_gather - mon_base,     1u},
            {"chain_mon_fence",      chain_mon_fence - mon_base,      1u},
            {"chain_mon_host",       chain_mon_host - mon_base,       1u},
            {"chain_mon_both",       chain_mon_both - mon_base,       2u},
            {"chain_mon_hcl",        chain_mon_hcl - mon_base,        1u},
            {"chain_mon_hcl_fence",  chain_mon_hcl_fence - mon_base,  2u},
            {"chain_mon_hcl_host",   chain_mon_hcl_host - mon_base,   2u},
            {"chain_mon_hcl1",       chain_mon_hcl1 - mon_base,       1u},
        }};
        return cfg;
    }

    // Full 60-bit SM3 LongSO reset (zero upper words so+1..so+3 BEFORE setting so+0 to 0 in long mode).
    // Prevents stale bits [59:15] from surviving DirectRuntime recreation after >=32,768 steps (G2-BUG-05).
    void emit_reset_sm3_long_so(uint32_t long_so_idx) {
        if (long_so_idx == 0u || long_so_idx + 4u > 8192u || (long_so_idx % 8u) != 0u) {
            throw std::invalid_argument("direct_mme: SM3 long_so_idx out of valid 8-aligned range");
        }
        const uint64_t sm3 = mmDCORE3_SYNC_MNGR_OBJS_BASE;
        for (uint32_t k = 1u; k < 4u; ++k) {
            lbw(sm3 + uint64_t(long_so_idx + k) * 4ull, 0u);
        }
        lbw(sm3 + uint64_t(long_so_idx) * 4ull, 0x01000000u);
    }

    // Internal emitter used both during init self-test and live submissions.
    void emit_arm_sm3_long_monitor_lane_raw(uint32_t lane, uint32_t long_so_idx, uint64_t target) {
        g2m::validate_hcl_bridge_lane(lane, "emit_arm_sm3_long_monitor_lane");
        if (long_so_idx == 0u || long_so_idx + 8u > 8192u || (long_so_idx % 8u) != 0u)
            throw std::invalid_argument("direct_mme: SM3 long_so_idx must be non-zero, 8-aligned, and < 8192");
        const uint64_t sm3 = mmDCORE3_SYNC_MNGR_OBJS_BASE;
        const uint32_t M = hcl_wait_sm3_mon[lane];
        const uint32_t wait_fence = g2m::hcl_wait_fence_id_for_lane(lane);
        if (sm3_mon_configured_so[lane] != long_so_idx) {
            sched_mon_exp_fence_t fmsg{};
            fmsg.opcode = MON_EXP_FENCE_UPDATE;
            fmsg.fence_id = wait_fence;
            // Master monitor M: long_sob=1, wr_num=1 (2 writes: scheduler fence 62/59 + SW-67146 dummy write)
            lbw(sm3 + 0x10000 + M * 4, build_long_mon_config(long_so_idx, 1));
            lbw(sm3 + 0x8000 + M * 4, uint32_t(sched_dccm_mq));
            lbw(sm3 + 0xa000 + M * 4, uint32_t(sched_dccm_mq >> 32));
            lbw(sm3 + 0xc000 + M * 4, fmsg.raw);
            // Second write payload on M+1: dummy write 0 to DCORE0 sos_pool_long_monitor_wa (SW-67146)
            lbw(sm3 + 0x8000 + (M + 1) * 4, uint32_t(wa_sob_addr64));
            lbw(sm3 + 0xa000 + (M + 1) * 4, uint32_t(wa_sob_addr64 >> 32));
            lbw(sm3 + 0xc000 + (M + 1) * 4, 0u);
            // Clear upper 3 monitor arm registers (bits 15..59 = 0)
            lbw(sm3 + 0xe000 + (M + 1) * 4, 0u);
            lbw(sm3 + 0xe000 + (M + 2) * 4, 0u);
            lbw(sm3 + 0xe000 + (M + 3) * 4, 0u);
            sm3_mon_configured_so[lane] = long_so_idx;
            sm3_mon_prev_target[lane] = 0;
        }
        // Update upper 15-bit target slices (M+1..M+3) BEFORE arming M (bits 0..14).
        uint64_t prev = sm3_mon_prev_target[lane];
        uint64_t cur = target;
        for (uint32_t i = 1; i <= 3; ++i) {
            prev >>= 15;
            cur >>= 15;
            if ((prev & 0x7FFFu) != (cur & 0x7FFFu)) {
                lbw(sm3 + 0xe000 + (M + i) * 4, build_sm_arm_val(long_so_idx, uint32_t(cur & 0x7FFFu)));
            }
        }
        // Arm master M last (triggers hardware monitor activation).
        lbw(sm3 + 0xe000 + M * 4, build_sm_arm_val(long_so_idx, uint32_t(target & 0x7FFFu)));
        sm3_mon_prev_target[lane] = target;
    }

    // Arm the SM3 LongMonitor for `lane` (with Gaudi2 SW-67146 dual-write WA) to watch SM3 LongSO
    // `long_so_idx >= target`, releasing scheduler fence 62 (Lane 0) or 59 (Lane 1).
    // Does NOT emit fence_wait (caller places fence_wait where needed).
    void emit_arm_sm3_long_monitor_lane(uint32_t lane, uint32_t long_so_idx, uint64_t target) {
        require_hcl_lane(lane, "emit_arm_sm3_long_monitor_lane");
        emit_arm_sm3_long_monitor_lane_raw(lane, long_so_idx, target);
    }

    void emit_arm_sm3_long_monitor(uint32_t long_so_idx, uint64_t target) {
        emit_arm_sm3_long_monitor_lane(0u, long_so_idx, target);
    }

    uint64_t read_comm_tpc_long_so() const noexcept {
        if (!sm3_objs) return 0u;
        const uint32_t so = comm_tpc_long_so;
        const uint64_t seq = comm_tpc_seq.load(std::memory_order_acquire);
        if (seq > 0u && seq < 0x7FFFu) {
            return scal_read_mapped_reg(&sm3_objs[so]) & 0x7FFFu;
        }
        if (seq > 0u && seq < (1ULL << 30)) {
            for (;;) {
                const uint64_t h1a = scal_read_mapped_reg(&sm3_objs[so + 1u]) & 0x7FFFu;
                const uint64_t l0 = scal_read_mapped_reg(&sm3_objs[so + 0u]) & 0x7FFFu;
                const uint64_t h1b = scal_read_mapped_reg(&sm3_objs[so + 1u]) & 0x7FFFu;
                if (h1a == h1b) return l0 | (h1a << 15);
            }
        }
        for (;;) {
            const uint64_t h1a = scal_read_mapped_reg(&sm3_objs[so + 1u]) & 0x7FFFu;
            const uint64_t h2 = scal_read_mapped_reg(&sm3_objs[so + 2u]) & 0x7FFFu;
            const uint64_t h3 = scal_read_mapped_reg(&sm3_objs[so + 3u]) & 0x7FFFu;
            const uint64_t l0 = scal_read_mapped_reg(&sm3_objs[so + 0u]) & 0x7FFFu;
            const uint64_t h1b = scal_read_mapped_reg(&sm3_objs[so + 1u]) & 0x7FFFu;
            if (h1a == h1b) return l0 | (h1a << 15) | (h2 << 30) | (h3 << 45);
        }
    }

    void wait_comm_tpc_seq(uint64_t target, uint64_t timeout_us = kDefaultWaitTimeoutUs) const {
        if (target == 0u || !sm3_objs) return;
        if (read_comm_tpc_long_so() >= target) return;
        const auto t0 = std::chrono::steady_clock::now();
        for (uint32_t spins = 0u;; ++spins) {
            const uint64_t cur = read_comm_tpc_long_so();
            if (cur >= target) return;
            if ((spins & 255u) == 255u) {
                const uint64_t us = static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now() - t0).count());
                if (us >= timeout_us) {
                    throw std::runtime_error("direct_mme: comm_tpc (mme_attention1) timed out waiting for SM3 LongSO " +
                                             std::to_string(comm_tpc_long_so) + " >= " + std::to_string(target) +
                                             " (current=" + std::to_string(cur) + ")");
                }
                std::this_thread::yield();
            }
#if defined(__x86_64__) || defined(_M_X64)
            __builtin_ia32_pause();
#endif
        }
    }

    char* comm_tpc_slot() { return static_cast<char*>(comm_tpc_commands) + (comm_tpc_pi & (kOwnRing - 1)); }

    void comm_tpc_append(const void* data, uint32_t bytes) {
        if (bytes > comm_tpc_cmd_align || (bytes % 4) != 0)
            throw std::runtime_error("direct_mme: bad comm_tpc SCAL cmd size");
        const uint32_t rem = comm_tpc_cmd_align - (comm_tpc_pi % comm_tpc_cmd_align);
        const uint32_t pad = (rem < bytes) ? rem : 0u;
        if (pad) {
            auto* nop = reinterpret_cast<sched_arc_cmd_nop_t*>(comm_tpc_slot());
            nop->opcode = SCHED_COMPUTE_ARC_CMD_NOP;
            nop->padding_count = pad / 4 - 1;
            comm_tpc_pi += pad;
        }
        std::memcpy(comm_tpc_slot(), data, bytes);
        comm_tpc_pi += bytes;
    }

    void comm_tpc_lbw(uint64_t addr, uint32_t val) {
        sched_arc_cmd_lbw_write_t w{};
        w.opcode = SCHED_COMPUTE_ARC_CMD_LBW_WRITE;
        w.dst_addr = uint32_t(addr);
        w.src_data = val;
        comm_tpc_append(&w, sizeof(w));
    }

    void comm_tpc_fence_wait(uint32_t fence_id, uint32_t target = 1) {
        sched_arc_cmd_fence_wait_t w{};
        w.opcode = SCHED_COMPUTE_ARC_CMD_FENCE_WAIT;
        w.fence_id = fence_id;
        w.target = target;
        comm_tpc_append(&w, sizeof(w));
    }

    void comm_tpc_arm_sm3_long_monitor(uint32_t long_so_idx, uint64_t target) {
        if (long_so_idx == 0u || long_so_idx + 8u > 8192u || (long_so_idx % 8u) != 0u)
            throw std::invalid_argument("direct_mme: comm_tpc SM3 long_so_idx must be non-zero, 8-aligned, and < 8192");
        const uint64_t sm3 = mmDCORE3_SYNC_MNGR_OBJS_BASE;
        const uint32_t M = comm_tpc_sm3_mon;
        if (comm_tpc_sm3_cfg_so != long_so_idx) {
            sched_mon_exp_fence_t fmsg{};
            fmsg.opcode = MON_EXP_FENCE_UPDATE;
            fmsg.fence_id = kCommTpcWaitFenceId;
            comm_tpc_lbw(sm3 + 0x10000 + M * 4, build_long_mon_config(long_so_idx, 1));
            comm_tpc_lbw(sm3 + 0x8000 + M * 4, uint32_t(sched_dccm_mq));
            comm_tpc_lbw(sm3 + 0xa000 + M * 4, uint32_t(sched_dccm_mq >> 32));
            comm_tpc_lbw(sm3 + 0xc000 + M * 4, fmsg.raw);
            comm_tpc_lbw(sm3 + 0x8000 + (M + 1) * 4, uint32_t(wa_sob_addr64));
            comm_tpc_lbw(sm3 + 0xa000 + (M + 1) * 4, uint32_t(wa_sob_addr64 >> 32));
            comm_tpc_lbw(sm3 + 0xc000 + (M + 1) * 4, 0u);
            comm_tpc_lbw(sm3 + 0xe000 + (M + 1) * 4, 0u);
            comm_tpc_lbw(sm3 + 0xe000 + (M + 2) * 4, 0u);
            comm_tpc_lbw(sm3 + 0xe000 + (M + 3) * 4, 0u);
            comm_tpc_sm3_cfg_so = long_so_idx;
            comm_tpc_sm3_prev_target = 0;
        }
        uint64_t prev = comm_tpc_sm3_prev_target;
        uint64_t cur = target;
        for (uint32_t i = 1; i <= 3; ++i) {
            prev >>= 15;
            cur >>= 15;
            if ((prev & 0x7FFFu) != (cur & 0x7FFFu)) {
                comm_tpc_lbw(sm3 + 0xe000 + (M + i) * 4, build_sm_arm_val(long_so_idx, uint32_t(cur & 0x7FFFu)));
            }
        }
        comm_tpc_lbw(sm3 + 0xe000 + M * 4, build_sm_arm_val(long_so_idx, uint32_t(target & 0x7FFFu)));
        comm_tpc_sm3_prev_target = target;
    }

    void comm_tpc_queue_ecb(const PreparedEcb& job) {
        struct {
            sched_arc_cmd_update_recipe_base_v2_t command;
            uint64_t address;
        } update{};
        update.command.opcode = SCHED_COMPUTE_ARC_CMD_UPDATE_RECIPE_BASE_V2;
        update.command.num_recipe_addrs = 1;
        update.command.num_engine_group_type = 1;
        update.command.recipe_base_index0 = 5;
        update.command.engine_group_type[0] = job.group;
        update.address = job.code_dev_addr;
        comm_tpc_append(&update, sizeof(update));
        sched_arc_cmd_dispatch_compute_ecb_list_t dispatch{};
        dispatch.opcode = SCHED_COMPUTE_ARC_CMD_DISPATCH_COMPUTE_ECB_LIST_V3;
        dispatch.engine_group_type = job.group;
        dispatch.cmpt_stream_index = 2;
        dispatch.single_static_chunk = 1;
        dispatch.single_dynamic_chunk = 1;
        dispatch.static_ecb_list_offset = 1;
        dispatch.dynamic_ecb_list_addr_256 = job.meta_core_addr >> 8;
        comm_tpc_append(&dispatch, sizeof(dispatch));
    }

    void comm_tpc_submit() {
        const uint32_t align = std::max(comm_tpc_cmd_align, comm_tpc_sub_align);
        if (align > 1u) {
            const uint32_t rem = comm_tpc_pi % align;
            if (rem != 0u) {
                const uint32_t pad = align - rem;
                auto* dst = comm_tpc_slot();
                auto* nop = reinterpret_cast<sched_arc_cmd_nop_t*>(dst);
                nop->opcode = SCHED_COMPUTE_ARC_CMD_NOP;
                nop->padding_count = pad / 4 - 1;
                if (pad > sizeof(*nop)) std::memset(dst + sizeof(*nop), 0, pad - sizeof(*nop));
                comm_tpc_pi += pad;
            }
        }
        __sync_synchronize();
        const int rc = scal_stream_submit(comm_tpc_stream, comm_tpc_pi & (kOwnRing - 1), comm_tpc_sub_align);
        if (rc) throw std::runtime_error("direct_mme: comm_tpc scal_stream_submit failed rc=" + std::to_string(rc));
    }

    void submit() {
        __sync_synchronize();
        const int rc = scal_stream_submit(stream, pi & (kOwnRing - 1), sub_align);
        if (rc) throw std::runtime_error("direct_mme: scal_stream_submit failed rc=" + std::to_string(rc));
    }

    void note_host_signal(uint64_t credits = 1u) {
        ring_tracker.record_host_signal(pi, credits);
    }

    void note_chain_mon_signal(uint32_t cmon) {
        if (cmon == chain_mon_host || cmon == chain_mon_both ||
            cmon == chain_mon_hcl_host || cmon == chain_mon_hcl1_host) {
            note_host_signal(1u);
        }
    }

    uint64_t poll_hw_counter() const {
        return host_counter ? *host_counter : ring_tracker.awaited_credits;
    }

    void wait_hw_counter_nondestructive(uint64_t target_abs, uint64_t timeout_us, const char* tag) {
        if (!host_counter) return;
        if (*host_counter >= target_abs) return;
        const auto t_start = std::chrono::steady_clock::now();
        const auto spin_end = t_start + std::chrono::milliseconds(opt.spin_wait ? 50 : 0);
        const auto yield_end = spin_end + std::chrono::milliseconds(2);
        const auto deadline = t_start + std::chrono::microseconds(timeout_us);
        for (uint32_t it = 0; *host_counter < target_abs; ++it) {
            if ((it & 255u) == 255u) {
                const auto now = std::chrono::steady_clock::now();
                if (now >= deadline) {
                    const uint64_t cur = *host_counter;
                    const uint64_t req = host_req_counter ? *host_req_counter : 0;
                    throw std::runtime_error("direct_mme: host_counter nondestructive wait timed out"
                                             " (target_abs=" + std::to_string(target_abs) +
                                             ", host_ctr=" + std::to_string(cur) +
                                             ", req_ctr=" + std::to_string(req) +
                                             ", timeout_us=" + std::to_string(timeout_us) +
                                             (tag ? (std::string(", tag=") + tag) : std::string()) + ")");
                }
                if (now >= yield_end) {
                    std::this_thread::sleep_for(std::chrono::microseconds(2));
                    continue;
                }
                if (now >= spin_end) {
                    std::this_thread::yield();
                    continue;
                }
            }
#if defined(__x86_64__) || defined(_M_X64)
            __builtin_ia32_pause();
#endif
        }
    }

    void wait_fence(uint64_t credits, uint64_t timeout_us = kDefaultWaitTimeoutUs, const char* tag = nullptr) {
        if (opt.spin_wait && host_counter && host_req_counter) {
            const uint64_t target = *host_req_counter + credits;
            if (*host_counter < target) {
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(50);
                for (uint32_t it = 0; *host_counter < target; ++it) {
                    if ((it & 255u) == 255u && std::chrono::steady_clock::now() >= deadline) break;
#if defined(__x86_64__) || defined(_M_X64)
                    __builtin_ia32_pause();
#endif
                }
            }
        }
        const int rc = scal_host_fence_counter_wait(fence, credits, timeout_us);
        if (rc) {
            const uint64_t cur = host_counter ? *host_counter : 0;
            const uint64_t req = host_req_counter ? *host_req_counter : 0;
            throw std::runtime_error("direct_mme: scal_host_fence_counter_wait failed rc=" + std::to_string(rc) +
                                     " (want=" + std::to_string(credits) + ", host_ctr=" + std::to_string(cur) +
                                     ", req_ctr=" + std::to_string(req) + ", timeout_us=" + std::to_string(timeout_us) +
                                     (tag ? (std::string(", tag=") + tag) : std::string()) + ")");
        }
        ring_tracker.on_wait_complete(credits, host_counter ? *host_counter : 0ull);
    }

    // Wait for `own_credits` JUST emitted by a synchronous helper without being satisfied prematurely
    // by earlier caller-owned pending host_sob credits (e.g., deferred D2H credits).
    void wait_fence_own(uint64_t own_credits, uint64_t timeout_us = kDefaultWaitTimeoutUs, const char* tag = nullptr) {
        const uint64_t need_abs = ring_tracker.own_sync_target_ctr(own_credits);
        if (host_counter && host_req_counter && need_abs > *host_req_counter + own_credits) {
            wait_hw_counter_nondestructive(need_abs, timeout_us, tag);
        }
        wait_fence(own_credits, timeout_us, tag);
    }

    // Drain `credits` of this call's own chunks while preserving `ext_pending` caller-owned credits
    // AND keeping double-buffering overlap (waits for exact FIFO target `req + ext_pending + credits`).
    void wait_fence_with_ext_pending(uint64_t credits, uint64_t ext_pending,
                                     uint64_t timeout_us = kDefaultWaitTimeoutUs, const char* tag = nullptr) {
        if (ext_pending > 0u && host_counter && host_req_counter) {
            const uint64_t need_abs = *host_req_counter + ext_pending + credits;
            wait_hw_counter_nondestructive(need_abs, timeout_us, tag);
        }
        wait_fence(credits, timeout_us, tag);
    }

    // Stream-wide cross-call 64 KiB SCAL command ring wrap-around guard.
    void ensure_ring_room(uint32_t need_bytes, const char* tag = "cross_call_ring_guard") {
        ring_tracker.ensure_room(
            pi, need_bytes,
            [&]() -> uint64_t { return poll_hw_counter(); },
            [&](uint64_t tgt) { wait_hw_counter_nondestructive(tgt, kDefaultWaitTimeoutUs, tag); },
            [&]() -> uint32_t {
                begin();
                lbw(mmDCORE2_SYNC_MNGR_OBJS_BASE + host_sob * 4, 0x80000001u);
                submit();
                wait_fence_own(1u, kDefaultWaitTimeoutUs, tag);
                return pi;
            });
    }

    void arm_monitor(uint32_t monitor, uint32_t sob, uint32_t target, uint64_t dst) {
        const uint64_t base = mmDCORE2_SYNC_MNGR_OBJS_BASE;
        packet_msg_short f{};
        const uint32_t sl = monitor % 2048;
        const uint64_t key = dst ^ (uint64_t((sob / 8) >> 8) << 1) ^ 1ull;
        if (!mon_rearm_only || mon_cfg[sl] != key || mon_wr[sl] != 0) {
            f.mon_config_register.msb_sid = (sob / 8) >> 8;
            lbw(base + 0x10000 + monitor * 4, f.value);
            lbw(base + 0x8000 + monitor * 4, uint32_t(dst));
            lbw(base + 0xa000 + monitor * 4, uint32_t(dst >> 32));
            lbw(base + 0xc000 + monitor * 4, 1);
            mon_cfg[sl] = key;
            mon_wr[sl] = 0;
        }
        lbw(base + 0xe000 + monitor * 4, build_sm_arm_val(sob, target));
    }

    void arm_monitor_multi(uint32_t monitor, uint32_t count, uint32_t sob, uint32_t target, const uint64_t* dsts) {
        const uint64_t base = mmDCORE2_SYNC_MNGR_OBJS_BASE;
        packet_msg_short f{};
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t m = monitor + i, sl = m % 2048;
            const uint8_t wr = i ? 0 : uint8_t(count - 1);
            const uint64_t key = dsts[i] ^ (uint64_t((sob / 8) >> 8) << 1) ^ 1ull;
            if (mon_rearm_only && mon_cfg[sl] == key && mon_wr[sl] == wr) continue;
            f.value = 0;
            f.mon_config_register.msb_sid = (sob / 8) >> 8;
            f.mon_config_register.wr_num = wr;
            lbw(base + 0x10000 + m * 4, f.value);
            lbw(base + 0x8000 + m * 4, uint32_t(dsts[i]));
            lbw(base + 0xa000 + m * 4, uint32_t(dsts[i] >> 32));
            lbw(base + 0xc000 + m * 4, 1);
            mon_cfg[sl] = key;
            mon_wr[sl] = wr;
        }
        lbw(base + 0xe000 + monitor * 4, build_sm_arm_val(sob, target));
    }

    void queue_ecb(const PreparedEcb& job) {
        struct {
            sched_arc_cmd_update_recipe_base_v2_t command;
            uint64_t address;
        } update{};
        update.command.opcode = SCHED_COMPUTE_ARC_CMD_UPDATE_RECIPE_BASE_V2;
        update.command.num_recipe_addrs = 1;
        update.command.num_engine_group_type = 1;
        update.command.recipe_base_index0 = 6;
        update.command.engine_group_type[0] = job.group;
        update.address = job.code_dev_addr;
        append(&update, sizeof(update));
        sched_arc_cmd_dispatch_compute_ecb_list_t dispatch{};
        dispatch.opcode = SCHED_COMPUTE_ARC_CMD_DISPATCH_COMPUTE_ECB_LIST_V3;
        dispatch.engine_group_type = job.group;
        dispatch.cmpt_stream_index = 3;
        dispatch.single_static_chunk = 1;
        dispatch.single_dynamic_chunk = 1;
        dispatch.static_ecb_list_offset = 1;
        dispatch.dynamic_ecb_list_addr_256 = job.meta_core_addr >> 8;
        append(&dispatch, sizeof(dispatch));
    }

    static void build_ecb_bytes(uint32_t group, const std::vector<std::vector<char>>& programs,
                                std::vector<char>& combined, std::vector<uint32_t>& offsets,
                                bool allow_async_tick = false) {
        const uint32_t engines = uint32_t(programs.size());
        if (!engines || engines > 30) throw std::runtime_error("direct_mme: bad engine count");
        offsets.clear();
        combined.clear();
        for (const auto& raw : programs) {
            if (!validate_static_program(raw, group, allow_async_tick))
                throw std::runtime_error("direct_mme: static QMAN program validation failed");
            combined.resize((combined.size() + 63) & ~size_t(63), 0);
            offsets.push_back(uint32_t(combined.size()));
            combined.insert(combined.end(), raw.begin(), raw.end());
        }
        combined.resize((combined.size() + 255) & ~size_t(255), 0);
    }

    static void fill_ecb_meta(void* meta_dst, const std::vector<std::vector<char>>& programs,
                              const std::vector<uint32_t>& offsets, uint32_t addr_index = 6u) {
        const uint32_t engines = uint32_t(programs.size());
        std::memset(meta_dst, 0, 512);
        for (uint32_t part = 0; part < 2; ++part) {
            auto* sz = reinterpret_cast<eng_arc_cmd_list_size_t*>(static_cast<char*>(meta_dst) + 256 * part);
            sz->cmd_type = ECB_CMD_LIST_SIZE;
            sz->topology_start = 1;
            sz->list_size = 256;
        }
        auto* dyn = reinterpret_cast<eng_arc_cmd_nop_t*>(static_cast<char*>(meta_dst) + 4);
        dyn->cmd_type = ECB_CMD_NOP;
        dyn->switch_cq = 1;
        dyn->yield = 1;
        dyn->padding = 62;
        auto* entries = reinterpret_cast<eng_arc_cmd_static_desc_v2_t*>(static_cast<char*>(meta_dst) + 260);
        for (uint32_t i = 0; i < engines; ++i) {
            entries[i].cmd_type = ECB_CMD_STATIC_DESC_V2;
            entries[i].cpu_index = i;
            entries[i].addr_index = addr_index & 7u;
            entries[i].size = uint32_t(programs[i].size());
            entries[i].addr_offset = offsets[i];
            entries[i].yield = (i == engines - 1) ? 1 : 0;
        }
        const uint32_t used = 4 + engines * uint32_t(sizeof(*entries));
        auto* pad = reinterpret_cast<eng_arc_cmd_nop_t*>(static_cast<char*>(meta_dst) + 256 + used);
        pad->cmd_type = ECB_CMD_NOP;
        pad->padding = (256 - used) / 4 - 1;
    }

    void upload_and_verify(const std::vector<char>& all_code, uint64_t dst_dev_addr) {
        ensure_patch_buf(all_code.size());
        std::memcpy(patch_stage, all_code.data(), all_code.size());
        check(synMemCopyAsync(patch_stream, reinterpret_cast<uintptr_t>(patch_stage), all_code.size(),
                              dst_dev_addr, HOST_TO_DRAM), "direct_mme upload plan ECBs");
        check(synStreamSynchronize(patch_stream), "direct_mme sync upload plan ECBs");
        static const bool verify_rb = std::getenv("G2M_DIRECT_VERIFY_ECB") != nullptr;
        if (verify_rb) {
            std::memset(patch_stage, 0, all_code.size());
            check(synMemCopyAsync(patch_stream, dst_dev_addr, all_code.size(),
                                  reinterpret_cast<uintptr_t>(patch_stage), DRAM_TO_HOST), "direct_mme readback plan ECBs");
            check(synStreamSynchronize(patch_stream), "direct_mme sync readback plan ECBs");
            if (std::memcmp(patch_stage, all_code.data(), all_code.size()) != 0)
                throw std::runtime_error("direct_mme: plan ECB readback verification mismatch");
        }
    }
};

struct DirectDynMmeSet::Impl {
    DirectRuntime& rt;
    struct DynStage {
        bool active = false;
        bool has_wait = false;
        uint32_t wait_target = 0;
        uint32_t sig_credits = 0;
        std::vector<PreparedEcb> ecbs;
    };
    struct DiffKey {
        const MmeTemplate* prev_t;
        const MmeTemplate* cur_t;
        uint8_t prev_act;
        uint8_t cur_act;
        uint8_t eng;
        bool operator<(const DiffKey& o) const {
            return std::tie(prev_t, cur_t, prev_act, cur_act, eng) <
                   std::tie(o.prev_t, o.cur_t, o.prev_act, o.cur_act, o.eng);
        }
    };
    struct DiffBlob {
        std::vector<char> raw;
        int32_t sob_byte_off = -1;
    };
    struct DiffSlot {
        DiffKey key{};
        DiffBlob blob;
        bool used = false;
    };
    std::vector<DynStage> stages;
    uint32_t max_ecbs = 0;
    size_t max_code_bytes = 0;
    scal_buffer_handle_t meta_buf = nullptr;
    scal_buffer_handle_t code_buf = nullptr;
    void* meta_host = nullptr;
    uint64_t meta_core = 0;
    uint64_t code_dev = 0;
    uint32_t ecb_used = 0;
    size_t code_used = 0;
    std::shared_ptr<DirectRuntime::Impl::PoolUse> pool_use;
    std::shared_ptr<DirectCodePoolAllocator> code_pool_alloc;
    alignas(64) char prog_buf[2][8192];
    std::vector<DiffSlot> diff_ht = std::vector<DiffSlot>(1024);
    size_t diff_cnt = 0;
    const MmeTemplate* chain_tmpl[2] = {nullptr, nullptr};
    uint8_t chain_act[2] = {0, 0};
    uint32_t chain_sob[2] = {0, 0};
    std::string prof_tag;
    std::shared_ptr<DirectRuntime::Impl::TickProfState> tick_prof;
    std::vector<uint32_t> dev_tick_slots;

    Impl(DirectRuntime& r, uint32_t num_stages, uint32_t max_e, size_t max_c)
        : rt(r), stages(num_stages), max_ecbs(max_e), max_code_bytes(max_c ? ((max_c + 255) & ~size_t(255)) : 0u) {
        auto& s = rt.impl();
        if (max_code_bytes > 0 && s.code_pool_alloc) {
            (void)s.code_pool_alloc->ensure_headroom(max_code_bytes);
        }
        const int rc_h = scal_allocate_aligned_buffer(s.host_pool, size_t(max_ecbs) * 512, 256, &meta_buf);
        const int rc_d = (rc_h || max_code_bytes == 0)
                             ? 0
                             : scal_allocate_aligned_buffer(s.hbm_pool, max_code_bytes, 256, &code_buf);
        if (rc_h || rc_d)
            throw std::runtime_error("direct_mme: DirectDynMmeSet alloc failed");
        scal_buffer_info_t mi{}, ci{};
        if (scal_buffer_get_info(meta_buf, &mi) ||
            (code_buf && scal_buffer_get_info(code_buf, &ci)) ||
            !mi.host_address || !mi.core_address || (mi.core_address % 256) != 0)
            throw std::runtime_error("direct_mme: DirectDynMmeSet buffer info failed");
        meta_host = mi.host_address;
        meta_core = mi.core_address;
        code_dev = code_buf ? ci.device_address : 0ull;
        pool_use = s.pool_use;
        code_pool_alloc = s.code_pool_alloc;
        if (max_code_bytes > 0) {
            pool_use->code.fetch_add(max_code_bytes, std::memory_order_relaxed);
            if (code_pool_alloc) code_pool_alloc->on_alloc(max_code_bytes, /*is_plan=*/false);
        }
        pool_use->meta.fetch_add(uint64_t(max_ecbs) * 512ull, std::memory_order_relaxed);
        std::memset(meta_host, 0, size_t(max_ecbs) * 512);
        for (uint32_t slot = 0; slot < max_ecbs; ++slot) {
            char* md = static_cast<char*>(meta_host) + size_t(slot) * 512;
            for (uint32_t part = 0; part < 2; ++part) {
                auto* sz = reinterpret_cast<eng_arc_cmd_list_size_t*>(md + 256 * part);
                sz->cmd_type = ECB_CMD_LIST_SIZE;
                sz->topology_start = 1;
                sz->list_size = 256;
            }
            auto* dyn = reinterpret_cast<eng_arc_cmd_nop_t*>(md + 4);
            dyn->cmd_type = ECB_CMD_NOP;
            dyn->switch_cq = 1;
            dyn->yield = 1;
            dyn->padding = 62;
            auto* entries = reinterpret_cast<eng_arc_cmd_static_desc_v2_t*>(md + 260);
            for (uint32_t i = 0; i < 2; ++i) {
                entries[i].cmd_type = ECB_CMD_STATIC_DESC_V2;
                entries[i].cpu_index = i;
                entries[i].addr_index = 6;
                entries[i].yield = (i == 1) ? 1 : 0;
            }
            const uint32_t used = 4 + 2 * uint32_t(sizeof(*entries));
            auto* pad = reinterpret_cast<eng_arc_cmd_nop_t*>(md + 256 + used);
            pad->cmd_type = ECB_CMD_NOP;
            pad->padding = (256 - used) / 4 - 1;
        }
    }

    ~Impl() {
        if (tick_prof) {
            for (uint32_t sl : dev_tick_slots) {
                if (sl < tick_prof->static_meta.size()) tick_prof->static_meta[sl].alive = false;
            }
        }
        if (code_pool_alloc && max_code_bytes > 0) {
            code_pool_alloc->on_free(max_code_bytes, /*is_plan=*/false);
        }
        if (pool_use) {
            pool_use->code.fetch_sub(max_code_bytes, std::memory_order_relaxed);
            pool_use->meta.fetch_sub(uint64_t(max_ecbs) * 512ull, std::memory_order_relaxed);
        }
        if (code_buf) scal_free_buffer(code_buf);
        if (meta_buf) scal_free_buffer(meta_buf);
    }

    static const MmeDesc& find_desc(const MmeTemplate& tmpl, uint32_t act, uint32_t eng) {
        for (const auto& ds : tmpl.descs)
            if (ds.act == act && ds.engine == eng) return ds;
        throw std::runtime_error("direct_mme: dyn MME missing (act, eng)");
    }

    const DiffBlob& get_diff(const MmeTemplate* prev_t, uint8_t prev_act,
                             const MmeTemplate* cur_t, uint8_t cur_act, uint8_t eng, bool diff_on) {
        const DiffKey key{diff_on ? prev_t : nullptr, cur_t, diff_on ? prev_act : uint8_t(0), cur_act, eng};
        const size_t mask = diff_ht.size() - 1;
        size_t h = (reinterpret_cast<uintptr_t>(key.prev_t) >> 4) * 11400714819323198485ull ^
                   (reinterpret_cast<uintptr_t>(key.cur_t) >> 4) * 14029467366897019727ull ^
                   (uint64_t(key.prev_act) << 16) ^ (uint64_t(key.cur_act) << 8) ^ uint64_t(key.eng);
        size_t idx = h & mask;
        for (size_t probe = 0; probe < diff_ht.size(); ++probe) {
            auto& sl = diff_ht[idx];
            if (!sl.used) {
                if (diff_cnt * 2 >= diff_ht.size()) {
                    std::vector<DiffSlot> grown(diff_ht.size() * 2);
                    const size_t nmask = grown.size() - 1;
                    for (auto& old : diff_ht) {
                        if (!old.used) continue;
                        size_t nh = (reinterpret_cast<uintptr_t>(old.key.prev_t) >> 4) * 11400714819323198485ull ^
                                    (reinterpret_cast<uintptr_t>(old.key.cur_t) >> 4) * 14029467366897019727ull ^
                                    (uint64_t(old.key.prev_act) << 16) ^ (uint64_t(old.key.cur_act) << 8) ^ uint64_t(old.key.eng);
                        size_t ni = nh & nmask;
                        while (grown[ni].used) ni = (ni + 1) & nmask;
                        grown[ni] = std::move(old);
                    }
                    diff_ht = std::move(grown);
                    return get_diff(prev_t, prev_act, cur_t, cur_act, eng, diff_on);
                }
                constexpr uint32_t kAddrWords = 8, kSobWord = (0x14c - 8) / 4;
                const auto& cur_w = find_desc(*cur_t, cur_act, eng).words;
                DiffBlob blob;
                if (!key.prev_t) {
                    push_regs_bulk(blob.raw, uint16_t(0xb008 + 4 * kAddrWords), cur_w.data() + kAddrWords, 182 - kAddrWords, false);
                } else {
                    const auto& prev_w = find_desc(*key.prev_t, key.prev_act, eng).words;
                    auto need = [&](uint32_t i) { return i != kSobWord && cur_w[i] != prev_w[i]; };
                    for (uint32_t i = kAddrWords; i < 182;) {
                        if (!need(i)) { ++i; continue; }
                        uint32_t j = i + 1;
                        for (uint32_t k = j; k < 182 && k < j + 2; ++k)
                            if (need(k)) { j = k + 1; k = j - 1; }
                        push_regs_bulk(blob.raw, uint16_t(0xb008 + 4 * i), cur_w.data() + i, j - i, false);
                        i = j;
                    }
                }
                const int64_t so = find_reg_payload(blob.raw, 0, uint32_t(0xb008 + 4 * kSobWord));
                blob.sob_byte_off = so >= 0 ? int32_t(so) : -1;
                sl.key = key;
                sl.blob = std::move(blob);
                sl.used = true;
                ++diff_cnt;
                return sl.blob;
            }
            if (sl.key.prev_t == key.prev_t && sl.key.cur_t == key.cur_t &&
                sl.key.prev_act == key.prev_act && sl.key.cur_act == key.cur_act && sl.key.eng == key.eng) {
                return sl.blob;
            }
            idx = (idx + 1) & mask;
        }
        throw std::runtime_error("direct_mme: diff_ht full");
    }
};

struct DirectPlan::Impl {
    DirectRuntime& rt;
    struct PatchLoc {
        uint32_t stage = 0, chunk = 0, engine = 0, off_lo = 0, off_hi = 0;
        uint64_t init_addr = 0;
        // Per-descriptor relative byte offset of a synthesized MmeDesc (0 for
        // dump-loaded / hand-built descriptors). patch_addr() writes addr + addend
        // so one template stays reusable at any caller-supplied base address.
        uint64_t addend = 0;
    };
    struct SrfPatchLoc {
        uint32_t stage = 0, chunk = 0, engine = 0, off = 0;
    };
    struct TickLoc {
        uint32_t stage = 0, chunk = 0, engine = 0, off = 0;
        bool is_end = false;
    };
    struct Stage {
        uint32_t group = 0;
        std::vector<std::vector<std::vector<char>>> chunks;
        std::vector<std::vector<char>> cur;
        uint32_t cnt[2] = {0, 0};
        bool fence_added[2] = {false, false};
        int32_t tick_slot = -1;
        std::string tick_op_name;
        bool tick_start_emitted[2] = {false, false};
        std::vector<TickLoc> tick_locs;
        int wait_sob = -1;
        uint32_t wait_target = 0;
        uint32_t fence_id = 3;
        int dyn_wait_slot = -1;
        const DirectDynMmeSet* dyn_set = nullptr;
        uint32_t dyn_stage_idx = 0;
        int opt_id = -1;
        int sig_sob_rel = -1;
        uint32_t sig_credits = 0;
        std::vector<g2m::SyncSigEvent> sig_events;
        uint32_t engine_mask = 0;
        uint32_t tpc_core_mask = 0;
        uint32_t mon_first = 0;
        std::vector<PreparedEcb> ecbs;
        std::vector<uint32_t> last[2];

        void flush_mme_chunk(bool msg_barrier = true) {
            if (!cnt[0] && !cnt[1] && (cur.size() < 2u || (cur[0].empty() && cur[1].empty()))) return;
            for (uint32_t e = 0; e < 2; ++e) push_finish(cur[e], false, msg_barrier);
            chunks.push_back(std::move(cur));
            cur.assign(2, {});
            cnt[0] = cnt[1] = 0;
            last[0].clear();
            last[1].clear();
        }
    };
    std::vector<Stage> stages;
    std::map<int, std::vector<PatchLoc>> patches;
    std::map<int, std::vector<SrfPatchLoc>> srf_patches;
    // P2-C: O(1) flat mirror of patches/srf_patches for tags in [0, kFastPatchTagLimit).
    // Built once at the end of prepare(); every in-range map entry is replicated here so a
    // missing/empty fast slot is authoritative (no map lookup needed on the hot patch path).
    static constexpr int kFastPatchTagLimit = 256;
    std::vector<std::vector<PatchLoc>> patches_fast;
    std::vector<std::vector<SrfPatchLoc>> srf_patches_fast;
    uint32_t max_sob_used = 0;
    uint32_t host_credits = 0;
    uint32_t dyn_host_credits = 0;
    static constexpr uint32_t kMmeMonLimit = 112;
    static constexpr uint32_t kMmeMonF2Base = 96;
    static constexpr uint32_t kTpcMonF2Base = 1200;
    uint32_t next_mme_mon = 0;
    uint32_t next_tpc_mon = kMmeMonLimit;
    uint32_t next_mme_mon_f2 = kMmeMonF2Base;
    uint32_t next_tpc_mon_f2 = kTpcMonF2Base;
    uint32_t mme_chunk_limit = 9;
    bool mme_stage_break = false;
    bool tpc_merge = false;
    int tpc_merge_stage = -1;
    bool tpc_lean = false;
    bool mme_merge = false;
    int mme_merge_stage = -1;
    int32_t mme_merge_last_tick_stage = -1;
    int next_opt_id = -1;
    int next_dyn_wait = -1;
    uint64_t opt_mask = ~uint64_t(0);
    std::array<uint32_t, 64> dyn_wait_targets{};
    uint32_t lane = 0;
    uint32_t recipe_base_idx = 6u;
    uint32_t fence_id = 3;
    uint32_t sob_off = 0;
    uint32_t mme_mon_end = kMmeMonLimit;
    uint32_t tpc_mon_end = 0;

    uint32_t alloc_mme_mon(uint32_t st_fence) {
        if (lane == 0 && st_fence == 2u && next_mme_mon_f2 + 2u <= mme_mon_end && next_mme_mon <= kMmeMonF2Base) {
            const uint32_t m = next_mme_mon_f2;
            next_mme_mon_f2 += 2u;
            return m;
        }
        const uint32_t m = next_mme_mon;
        next_mme_mon += 2u;
        return m;
    }
    uint32_t alloc_tpc_mon(uint32_t st_fence) {
        const auto& s = rt.impl();
        const uint32_t max_mons = s.chain_enabled ? (s.mon_count - DirectRuntime::Impl::kReservedChainMons) : s.mon_count;
        const uint32_t lim = tpc_mon_end ? std::min(tpc_mon_end, max_mons) : max_mons;
        if (lane == 0 && st_fence == 2u && next_tpc_mon_f2 + 24u <= lim && next_tpc_mon <= kTpcMonF2Base) {
            const uint32_t m = next_tpc_mon_f2;
            next_tpc_mon_f2 += 24u;
            return m;
        }
        const uint32_t m = next_tpc_mon;
        next_tpc_mon += 24u;
        return m;
    }
    scal_buffer_handle_t plan_meta = nullptr;
    scal_buffer_handle_t plan_code = nullptr;
    bool prepared = false;
    bool any_dirty = false;
    std::vector<PreparedEcb*> dirty_ecbs;

    explicit Impl(DirectRuntime& r, uint32_t /*init_mon*/) : rt(r) {}
    uint64_t code_bytes = 0, meta_bytes = 0;
    std::shared_ptr<DirectRuntime::Impl::PoolUse> pool_use;
    std::shared_ptr<DirectCodePoolAllocator> code_pool_alloc;
    std::atomic<uint32_t> in_flight_pins{0};
    std::string prof_tag;
    std::shared_ptr<DirectRuntime::Impl::TickProfState> tick_prof;
    std::vector<uint32_t> owned_tick_slots;
    void restore_static_tick_slots() {
        if (!tick_prof || !prepared) return;
        for (auto& st : stages) {
            if (st.tick_slot < 0 || st.tick_locs.empty()) continue;
            for (const auto& loc : st.tick_locs) {
                if (loc.stage >= stages.size()) continue;
                auto& target_st = stages[loc.stage];
                if (loc.chunk >= target_st.ecbs.size() || loc.engine >= target_st.ecbs[loc.chunk].engine_offsets.size()) continue;
                auto& ecb = target_st.ecbs[loc.chunk];
                const uint64_t addr = loc.is_end ? tick_prof->end_addr(uint32_t(st.tick_slot), loc.engine)
                                                 : tick_prof->start_addr(uint32_t(st.tick_slot), loc.engine);
                const size_t base_off = size_t(ecb.engine_offsets[loc.engine]);
                std::memcpy(ecb.shadow.data() + base_off + loc.off, &addr, sizeof(addr));
                if (!ecb.dirty) {
                    ecb.dirty = true;
                    dirty_ecbs.push_back(&ecb);
                }
            }
            any_dirty = true;
        }
    }
    ~Impl() {
        const uint32_t pins = in_flight_pins.load(std::memory_order_acquire);
        if (pins > 0u) {
            std::fprintf(stderr, "[direct_mme][BUG] destroying in-flight DirectPlan (pins=%u, tag=%s)\n",
                         pins, prof_tag.c_str());
        }
        if (tick_prof) {
            {
                std::lock_guard<std::mutex> lk(tick_prof->mu);
                tick_prof->rebound_restorers.erase(this);
            }
            for (uint32_t sl : owned_tick_slots) {
                if (sl < tick_prof->static_meta.size()) tick_prof->static_meta[sl].alive = false;
            }
        }
        if (code_pool_alloc && code_bytes > 0) {
            code_pool_alloc->on_free(code_bytes, /*is_plan=*/true);
        }
        if (pool_use) {
            pool_use->code.fetch_sub(code_bytes, std::memory_order_relaxed);
            pool_use->meta.fetch_sub(meta_bytes, std::memory_order_relaxed);
            pool_use->plans.fetch_sub(1u, std::memory_order_relaxed);
        }
        if (plan_code) scal_free_buffer(plan_code);
        if (plan_meta) scal_free_buffer(plan_meta);
    }
};

namespace direct_detail {

inline bool is_sob_reachable_from_stage(const DirectPlan::Impl& p, size_t from_stage, int target_sob) {
    if (from_stage >= p.stages.size() || target_sob < 0) return false;
    std::unordered_set<int> reach;
    auto add_sigs = [&](const DirectPlan::Impl::Stage& st) {
        if (st.sig_sob_rel >= 0) reach.insert(st.sig_sob_rel);
        for (const auto& se : st.sig_events) {
            if (se.sob_rel >= 0) reach.insert(se.sob_rel);
        }
    };
    add_sigs(p.stages[from_stage]);
    for (size_t k = from_stage + 1u; k < p.stages.size(); ++k) {
        const auto& st_k = p.stages[k];
        if (st_k.wait_sob >= 0 && reach.count(st_k.wait_sob) > 0u) {
            add_sigs(st_k);
        }
    }
    return reach.count(target_sob) > 0u;
}

inline bool is_merge_causal_safe(const DirectPlan::Impl& p, int merge_stage, uint32_t group,
                                 int wait_sob, uint32_t st_fence) {
    if (merge_stage < 0 || size_t(merge_stage) >= p.stages.size()) return false;
    if (wait_sob < 0) return true;
    for (size_t k = size_t(merge_stage); k < p.stages.size(); ++k) {
        const auto& sk = p.stages[k];
        if (sk.group != group) continue;
        if (sk.wait_sob >= 0 && sk.fence_id == st_fence) {
            if (sk.wait_sob != wait_sob && !is_sob_reachable_from_stage(p, k, wait_sob)) {
                return false;
            }
        }
    }
    return true;
}

inline void emit_sob_resets(DirectRuntime::Impl& s, const DirectPlan::Impl& p) {
    const uint64_t base = mmDCORE2_SYNC_MNGR_OBJS_BASE;
    for (uint32_t i = 0; i < p.max_sob_used; ++i) s.lbw(base + (s.sob_base + p.sob_off + i) * 4, 0);
}

inline uint32_t compute_skip_sig(const DirectPlan::Impl& p, std::array<uint32_t, 64>& skip_sig) {
    skip_sig.fill(0);
    uint32_t skip_host = 0;
    if (p.opt_mask == ~uint64_t(0)) return 0;
    for (const auto& st : p.stages) {
        if (st.opt_id < 0 || ((p.opt_mask >> st.opt_id) & 1ull)) continue;
        if (st.sig_sob_rel < 0) skip_host += st.sig_credits;
        else if (st.sig_sob_rel < 64) skip_sig[size_t(st.sig_sob_rel)] += st.sig_credits;
    }
    return skip_host;
}

inline uint32_t effective_host_credits(const DirectPlan::Impl& p, std::array<uint32_t, 64>& skip_sig) {
    const uint32_t skip = compute_skip_sig(p, skip_sig);
    return (p.dyn_host_credits > 0) ? p.dyn_host_credits : (p.host_credits - skip);
}

inline void emit_stage(DirectRuntime::Impl& s, const DirectPlan::Impl& p, const DirectPlan::Impl::Stage& st,
                       const std::array<uint32_t, 64>& skip_sig) {
    if (st.dyn_set != nullptr) {
        const auto& ds = st.dyn_set->impl().stages[st.dyn_stage_idx];
        if (!ds.active) return;
        if (ds.has_wait && st.wait_sob >= 0) {
            const uint32_t sob = s.sob_base + p.sob_off + uint32_t(st.wait_sob);
            uint32_t m = s.mon_base + st.mon_first;
            s.arm_monitor(m++, sob, ds.wait_target, fence_reg(kMme0FenceAddr, st.fence_id));
            s.arm_monitor(m++, sob, ds.wait_target, fence_reg(kMme2FenceAddr, st.fence_id));
        }
        for (const auto& ecb : ds.ecbs) s.queue_ecb(ecb);
        return;
    }
    if (st.opt_id >= 0 && !((p.opt_mask >> st.opt_id) & 1ull)) return;
    if (st.wait_sob >= 0) {
        const uint32_t sob = s.sob_base + p.sob_off + uint32_t(st.wait_sob);
        const uint32_t target = (st.dyn_wait_slot >= 0)
                                    ? p.dyn_wait_targets[size_t(st.dyn_wait_slot)]
                                    : (st.wait_target - (st.wait_sob < 64 ? skip_sig[size_t(st.wait_sob)] : 0u));
        if (st.group == SCAL_MME_COMPUTE_GROUP) {
            uint32_t m = s.mon_base + st.mon_first;
            if (st.engine_mask & 1u) s.arm_monitor(m++, sob, target, fence_reg(kMme0FenceAddr, st.fence_id));
            if (st.engine_mask & 2u) s.arm_monitor(m++, sob, target, fence_reg(kMme2FenceAddr, st.fence_id));
        } else {
            for (uint32_t i = 0; i < 24; i += 4) {
                uint64_t dsts[4];
                for (uint32_t j = 0; j < 4; ++j) dsts[j] = tpc_fence_addr(i + j, st.fence_id);
                s.arm_monitor_multi(s.mon_base + st.mon_first + i, 4, sob, target, dsts);
            }
        }
    }
    for (const auto& ecb : st.ecbs) s.queue_ecb(ecb);
}

inline void emit_plan_stages(DirectRuntime::Impl& s, const DirectPlan::Impl& p, const std::array<uint32_t, 64>& skip_sig) {
    emit_sob_resets(s, p);
    for (const auto& st : p.stages) emit_stage(s, p, st, skip_sig);
}

inline uint32_t est_plan_cmd_bytes(const DirectRuntime::Impl& s, const DirectPlan::Impl& p) {
    uint32_t bytes = (p.max_sob_used + 2u) * 16u + 160u;
    for (const auto& st : p.stages) {
        if (st.dyn_set != nullptr) {
            const auto& ds = st.dyn_set->impl().stages[st.dyn_stage_idx];
            if (!ds.active) continue;
            if (ds.has_wait && st.wait_sob >= 0) {
                const uint32_t sob = s.sob_base + p.sob_off + uint32_t(st.wait_sob);
                uint32_t m = s.mon_base + st.mon_first;
                uint32_t miss = 0;
                for (uint64_t base_addr : {kMme0FenceAddr, kMme2FenceAddr}) {
                    const uint32_t sl = (m++) % 2048u;
                    const uint64_t dst = fence_reg(base_addr, st.fence_id);
                    const uint64_t key = dst ^ (uint64_t((sob / 8) >> 8) << 1) ^ 1ull;
                    if (!s.mon_rearm_only || s.mon_cfg[sl] != key || s.mon_wr[sl] != 0) ++miss;
                }
                bytes += 32u + miss * 64u;
            }
            bytes += uint32_t(ds.ecbs.size()) * 64u;
            continue;
        }
        if (st.opt_id >= 0 && !((p.opt_mask >> st.opt_id) & 1ull)) continue;
        if (st.wait_sob >= 0) {
            const uint32_t sob = s.sob_base + p.sob_off + uint32_t(st.wait_sob);
            if (st.group == SCAL_MME_COMPUTE_GROUP) {
                uint32_t m = s.mon_base + st.mon_first;
                uint32_t miss = 0;
                if (st.engine_mask & 1u) {
                    const uint32_t sl = (m++) % 2048u;
                    const uint64_t dst = fence_reg(kMme0FenceAddr, st.fence_id);
                    const uint64_t key = dst ^ (uint64_t((sob / 8) >> 8) << 1) ^ 1ull;
                    if (!s.mon_rearm_only || s.mon_cfg[sl] != key || s.mon_wr[sl] != 0) ++miss;
                }
                if (st.engine_mask & 2u) {
                    const uint32_t sl = (m++) % 2048u;
                    const uint64_t dst = fence_reg(kMme2FenceAddr, st.fence_id);
                    const uint64_t key = dst ^ (uint64_t((sob / 8) >> 8) << 1) ^ 1ull;
                    if (!s.mon_rearm_only || s.mon_cfg[sl] != key || s.mon_wr[sl] != 0) ++miss;
                }
                bytes += 32u + miss * 64u;
            } else {
                uint32_t miss = 0;
                for (uint32_t i = 0; i < 24; ++i) {
                    const uint32_t sl = (s.mon_base + st.mon_first + i) % 2048u;
                    const uint64_t dst = tpc_fence_addr(i, st.fence_id);
                    const uint8_t wr = (i & 3u) ? 0u : 3u;
                    const uint64_t key = dst ^ (uint64_t((sob / 8) >> 8) << 1) ^ 1ull;
                    if (!s.mon_rearm_only || s.mon_cfg[sl] != key || s.mon_wr[sl] != wr) ++miss;
                }
                bytes += 96u + miss * 64u;
            }
        }
        bytes += uint32_t(st.ecbs.size()) * 64u;
    }
    return bytes;
}

}  // namespace direct_detail

}  // namespace g2m
