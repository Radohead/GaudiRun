// Model-agnostic Direct-SCAL PlanBuilder IR & automatic SOB credit tracker (Layer 1: g2m_runtime).
// Eliminates magic integer patch tags and manual wait_target bookkeeping for new model backends.
#pragma once

#include "g2m/direct_mme.hpp"
#include "g2m/hazard_engine.hpp"
#include "g2m/sync_audit.hpp"
#include "g2m/tpc_validate.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace g2m {

// Strongly-typed patch & synchronization handles (zero runtime overhead vs raw int tags).
struct AddrPatchHandle {
    int tag = -1;
    bool valid() const noexcept { return tag >= 0; }
};

struct SrfPatchHandle {
    int tag = -1;
    bool valid() const noexcept { return tag >= 0; }
};

struct SobHandle {
    int id = -1;
    bool valid() const noexcept { return id >= 0; }
};

// Lightweight 1D..4D DirectTpcTensor builders.
inline DirectTpcTensor tpc_tensor_1d(uint64_t addr, DType dt, uint32_t d0) noexcept {
    return {addr, dt, 1, {d0, 1, 1, 1, 1}, {0, 0, 0, 0, 0}, 0};
}
inline DirectTpcTensor tpc_tensor_2d(uint64_t addr, DType dt, uint32_t d0, uint32_t d1, uint32_t pad = 0u) noexcept {
    return {addr, dt, 2, {d0, d1, 1, 1, 1}, {0, 0, 0, 0, 0}, pad};
}
inline DirectTpcTensor tpc_tensor_3d(uint64_t addr, DType dt, uint32_t d0, uint32_t d1, uint32_t d2) noexcept {
    return {addr, dt, 3, {d0, d1, d2, 1, 1}, {0, 0, 0, 0, 0}, 0};
}
inline DirectTpcTensor tpc_tensor_4d(uint64_t addr, DType dt, uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3) noexcept {
    return {addr, dt, 4, {d0, d1, d2, d3, 1}, {0, 0, 0, 0, 0}, 0};
}
inline DirectTpcTensor tpc_tensor_strided(uint64_t addr, DType dt, uint32_t dims,
                                          std::array<uint32_t, 5> sizes,
                                          std::array<uint32_t, 5> strides,
                                          uint32_t pad = 0u) noexcept {
    return {addr,
            dt,
            dims,
            {sizes[0], sizes[1], sizes[2], sizes[3], sizes[4]},
            {strides[0], strides[1], strides[2], strides[3], strides[4]},
            pad};
}

#ifndef G2M_CPU_ONLY
// Type-safe convenience wrappers around DirectPlan patching.
inline void patch_addr(DirectPlan& pl, AddrPatchHandle h, uint64_t addr) {
    if (h.valid()) pl.patch_addr(h.tag, addr);
}
inline void patch_addr_delta(DirectPlan& pl, AddrPatchHandle h, int64_t delta) {
    if (h.valid()) pl.patch_addr_delta(h.tag, delta);
}
inline void patch_srf(DirectPlan& pl, SrfPatchHandle h, uint32_t val) {
    if (h.valid()) pl.patch_srf(h.tag, val);
}

// Linear/DAG SOB credit tracker (promoted from model-specific engine internals into g2m_runtime).
struct SobTracker {
    int next_sob = 0;
    int last_sob = -1;
    uint32_t last_credits = 0;

    uint32_t add_tpc(DirectPlan& pl, uint64_t isa, std::span<const DirectTpcTensor> ts,
                     std::span<const uint32_t> srfs, uint32_t rows, bool is_final = false,
                     int wait_sob_override = -2, uint32_t wait_tgt_override = 0, uint32_t tpcs = 24,
                     std::span<const int> t_tags = {}, std::span<const int> s_tags = {}) {
        const int wsob = (wait_sob_override == -2) ? last_sob : wait_sob_override;
        const uint32_t wtgt = (wait_sob_override == -2) ? last_credits : wait_tgt_override;
        const int ssob = is_final ? -1 : next_sob++;
        const uint32_t active = std::min(tpcs, rows);
        pl.add_tpc_grid(isa, ts, srfs, {rows, 1, 1, 1, 1}, /*split_dim=*/0, tpcs, wsob, wtgt, ssob,
                        0xa, t_tags, 0, s_tags);
        if (!is_final) {
            last_sob = ssob;
            last_credits = active;
        }
        return active;
    }

    uint32_t add_tpc_into(DirectPlan& pl, uint64_t isa, std::span<const DirectTpcTensor> ts,
                          std::span<const uint32_t> srfs, uint32_t rows, int wsob, uint32_t wtgt,
                          int ssob, uint32_t tpcs = 24,
                          std::span<const int> t_tags = {}, std::span<const int> s_tags = {},
                          int override_fence = -1, uint32_t tpc_start = 0) {
        const uint32_t active = std::min(std::min(tpcs, 24u - tpc_start), rows);
        pl.add_tpc_grid(isa, ts, srfs, {rows, 1, 1, 1, 1}, /*split_dim=*/0, tpcs, wsob, wtgt, ssob,
                        0xa, t_tags, 0, s_tags, override_fence, tpc_start);
        return active;
    }

    uint32_t add_mme(DirectPlan& pl, const MmeTemplate& tmpl, uint64_t a, uint64_t b, uint64_t c0,
                     bool is_final = false, int wait_sob_override = -2, uint32_t wait_tgt_override = 0,
                     std::array<int, 4> ptags = {-1, -1, -1, -1}) {
        const int wsob = (wait_sob_override == -2) ? last_sob : wait_sob_override;
        const uint32_t wtgt = (wait_sob_override == -2) ? last_credits : wait_tgt_override;
        const int ssob = is_final ? -1 : next_sob++;
        pl.add_mme(tmpl, a, b, c0, 0, wsob, wtgt, ssob, ptags);
        if (!is_final) {
            last_sob = ssob;
            last_credits = tmpl.signal_count;
        }
        return tmpl.signal_count;
    }

    uint32_t add_mme_into(DirectPlan& pl, const MmeTemplate& tmpl, uint64_t a, uint64_t b, uint64_t c0,
                          int wsob, uint32_t wtgt, int ssob, std::array<int, 4> ptags = {-1, -1, -1, -1}) {
        pl.add_mme(tmpl, a, b, c0, 0, wsob, wtgt, ssob, ptags);
        return tmpl.signal_count;
    }
};

// Strongly-typed DAG PlanBuilder with automatic SOB credit accumulation and safe patch handles.
// Used directly by new model backends (e.g. g2m_mistral5) without manual raw-int tag bookkeeping.
class PlanBuilder {
public:
    static constexpr int kMaxSobs = 248;

    explicit PlanBuilder(DirectPlan& plan) : plan_(plan) {}

    DirectPlan& plan() noexcept { return plan_; }
    const DirectPlan& plan() const noexcept { return plan_; }

    SobHandle alloc_sob() {
        if (next_sob_ >= kMaxSobs) {
            throw std::logic_error("PlanBuilder: SOB handle overflow (max 248)");
        }
        credits_[size_t(next_sob_)] = 0u;
        return SobHandle{next_sob_++};
    }

    AddrPatchHandle alloc_addr_patch() noexcept { return AddrPatchHandle{next_addr_tag_++}; }
    SrfPatchHandle alloc_srf_patch() noexcept { return SrfPatchHandle{next_srf_tag_++}; }

    uint32_t sob_credits(SobHandle s) const noexcept {
        return (s.id >= 0 && s.id < next_sob_) ? credits_[size_t(s.id)] : 0u;
    }

    uint32_t tpc(uint64_t isa,
                 std::span<const DirectTpcTensor> tensors,
                 std::span<const uint32_t> srfs,
                 std::array<uint32_t, 5> grid,
                 uint32_t split_dim,
                 uint32_t tpcs,
                 SobHandle wait_sob,
                 SobHandle sig_sob,
                 uint32_t tpc_cmd = 0xa,
                 std::span<const AddrPatchHandle> addr_handles = {},
                 std::span<const SrfPatchHandle> srf_handles = {},
                 int override_fence = -1,
                 uint32_t tpc_start = 0) {
        std::vector<int> t_tags;
        if (!addr_handles.empty()) {
            t_tags.reserve(addr_handles.size());
            for (const auto& h : addr_handles) t_tags.push_back(h.tag);
        }
        std::vector<int> s_tags;
        if (!srf_handles.empty()) {
            s_tags.reserve(srf_handles.size());
            for (const auto& h : srf_handles) s_tags.push_back(h.tag);
        }
        const uint32_t wt = wait_sob.valid() ? sob_credits(wait_sob) : 0u;
        plan_.add_tpc_grid(isa, tensors, srfs, grid, split_dim, tpcs,
                           wait_sob.id, wt, sig_sob.id, tpc_cmd,
                           t_tags, 0u, s_tags, override_fence, tpc_start);
        const uint32_t max_t = (tpc_start < 24u) ? std::min(tpcs, 24u - tpc_start) : 0u;
        const uint32_t active = (split_dim < 5u) ? std::min(max_t, grid[split_dim]) : max_t;
        if (sig_sob.valid()) credits_[size_t(sig_sob.id)] += active;
        return active;
    }

    uint32_t mme(const MmeTemplate& tmpl,
                 uint64_t a,
                 uint64_t b,
                 uint64_t c0,
                 SobHandle wait_sob,
                 SobHandle sig_sob,
                 std::array<AddrPatchHandle, 4> addr_handles = {},
                 uint64_t c1 = 0u,
                 int override_fence = -1) {
        const std::array<int, 4> ptags = {
            addr_handles[0].tag, addr_handles[1].tag, addr_handles[2].tag, addr_handles[3].tag
        };
        const uint32_t wt = wait_sob.valid() ? sob_credits(wait_sob) : 0u;
        plan_.add_mme(tmpl, a, b, c0, c1, wait_sob.id, wt, sig_sob.id, ptags, override_fence);
        if (sig_sob.valid()) credits_[size_t(sig_sob.id)] += tmpl.signal_count;
        return tmpl.signal_count;
    }

    uint32_t mme_pair(const MmeTemplate& tmpl,
                      uint64_t a0, uint64_t b0, uint64_t c0,
                      uint64_t a1, uint64_t b1, uint64_t c1,
                      SobHandle wait_sob,
                      SobHandle sig_sob,
                      std::array<AddrPatchHandle, 4> patch0 = {},
                      std::array<AddrPatchHandle, 4> patch1 = {},
                      int override_fence = -1) {
        const std::array<int, 4> p0 = {patch0[0].tag, patch0[1].tag, patch0[2].tag, patch0[3].tag};
        const std::array<int, 4> p1 = {patch1[0].tag, patch1[1].tag, patch1[2].tag, patch1[3].tag};
        const uint32_t wt = wait_sob.valid() ? sob_credits(wait_sob) : 0u;
        // DirectPlan::add_mme_pair emits every engine-0 descriptor on BOTH MME cores
        // (each engine signals once per engine-0 descriptor), so credits are 2x e0 signals.
        uint32_t e0_signals = 0;
        for (const auto& d : tmpl.descs)
            if (d.engine == 0 && d.signals()) ++e0_signals;
        const uint32_t pair_signals = e0_signals * 2u;
        plan_.add_mme_pair(tmpl, a0, b0, c0, a1, b1, c1, wait_sob.id, wt, sig_sob.id, p0, p1, override_fence);
        if (sig_sob.valid()) credits_[size_t(sig_sob.id)] += pair_signals;
        return pair_signals;
    }

    int sob_count() const noexcept { return next_sob_; }
    int addr_patch_count() const noexcept { return next_addr_tag_; }
    int srf_patch_count() const noexcept { return next_srf_tag_; }

private:
    DirectPlan& plan_;
    int next_sob_ = 0;
    int next_addr_tag_ = 0;
    int next_srf_tag_ = 0;
    std::array<uint32_t, kMaxSobs> credits_{};
};
#endif  // !G2M_CPU_ONLY

// ICD-V2-2: Automatic RAW/WAR/WAW HazardEngine-backed DAG builder with Pitfall #16
// shared-TPC-SOB enforcement, automatic fence 2/3 alternation, cross-domain PatchSlot
// alias validation, and dual-audit integration with audit_sync_stages().
enum class HazardAccess : uint8_t {
    Read = 0,
    Write = 1,
    ReadWrite = 2,
};

struct GraphTensor {
    DirectTpcTensor desc{};
    AddrRef addr_ref{};
    HazardAccess access = HazardAccess::Read;
    AddrPatchHandle patch{};
};

inline GraphTensor graph_tensor_read(const DirectTpcTensor& desc, AddrRef ref,
                                     AddrPatchHandle patch = {}) noexcept {
    return GraphTensor{desc, ref, HazardAccess::Read, patch};
}
inline GraphTensor graph_tensor_write(const DirectTpcTensor& desc, AddrRef ref,
                                      AddrPatchHandle patch = {}) noexcept {
    return GraphTensor{desc, ref, HazardAccess::Write, patch};
}
inline GraphTensor graph_tensor_rw(const DirectTpcTensor& desc, AddrRef ref,
                                   AddrPatchHandle patch = {}) noexcept {
    return GraphTensor{desc, ref, HazardAccess::ReadWrite, patch};
}
inline GraphTensor graph_tensor_patched(const DirectTpcTensor& desc, uint32_t patch_id,
                                        int64_t offset, HazardAccess access,
                                        AddrPatchHandle patch = {}) noexcept {
    return GraphTensor{desc, AddrRef::patched(patch_id, offset), access, patch};
}

class PlanGraphBuilder {
public:
    static constexpr int kMaxSobs = 248;

#ifndef G2M_CPU_ONLY
    explicit PlanGraphBuilder(DirectPlan& plan) : plan_(&plan) {}
#endif
    PlanGraphBuilder() = default;  // Pure-CPU dry-run mode (zero Synapse/HW)

    uint32_t alloc_patch_slot() {
        const uint32_t id = static_cast<uint32_t>(patch_handles_.size());  // 1-based
        if (id == 0u) patch_handles_.push_back(AddrPatchHandle{});
        const uint32_t pid = static_cast<uint32_t>(patch_handles_.size());
        patch_handles_.push_back(AddrPatchHandle{next_addr_tag_++});
        return pid;
    }

    AddrPatchHandle patch_handle(uint32_t patch_id) const noexcept {
        return (patch_id < patch_handles_.size()) ? patch_handles_[patch_id] : AddrPatchHandle{};
    }

    SrfPatchHandle alloc_srf_patch() noexcept { return SrfPatchHandle{next_srf_tag_++}; }

    size_t add_mme(const MmeTemplate& tmpl,
                   AddrRef a, size_t a_bytes,
                   AddrRef b, size_t b_bytes,
                   AddrRef c0, size_t c0_bytes,
                   bool c_accumulate = false,
                   AddrRef c1 = {}, size_t c1_bytes = 0,
                   std::array<AddrPatchHandle, 4> addr_handles = {}) {
        if (finalized_) throw std::logic_error("PlanGraphBuilder: already finalized");
        if (!a.is_patched() && a.addr != 0ull) validate_mme_addr_128b(a.addr, "A", "PlanGraphBuilder::add_mme");
        if (!b.is_patched() && b.addr != 0ull) validate_mme_addr_128b(b.addr, "B", "PlanGraphBuilder::add_mme");
        if (!c0.is_patched() && c0.addr != 0ull) validate_mme_addr_128b(c0.addr, "C0", "PlanGraphBuilder::add_mme");
        if (!c1.is_patched() && c1.addr != 0ull && c1_bytes > 0u) {
            validate_mme_addr_128b(c1.addr, "C1", "PlanGraphBuilder::add_mme");
        }

        std::vector<Interval> reads;
        std::vector<Interval> writes;
        if (a_bytes > 0u) reads.push_back(Interval::make(a, a_bytes));
        if (b_bytes > 0u) reads.push_back(Interval::make(b, b_bytes));
        if (c0_bytes > 0u) {
            const auto iv = Interval::make(c0, c0_bytes);
            if (c_accumulate) reads.push_back(iv);
            writes.push_back(iv);
        }
        if (c1_bytes > 0u) {
            const auto iv = Interval::make(c1, c1_bytes);
            if (c_accumulate) reads.push_back(iv);
            writes.push_back(iv);
        }
        (void)hazard_.add_op(EngineKind::Mme, 1u, reads, writes);

        GraphOp op{};
        op.is_mme = true;
        op.tmpl = &tmpl;
        op.a = a.addr;
        op.b = b.addr;
        op.c0 = c0.addr;
        op.c1 = c1.addr;
        op.mme_handles = addr_handles;
        op.credits = tmpl.signal_count;
        op.engine_mask = tmpl.engine_mask ? tmpl.engine_mask : 3u;
        ops_.push_back(std::move(op));
        return ops_.size() - 1u;
    }

    size_t add_tpc(uint64_t isa,
                   std::span<const GraphTensor> tensors,
                   std::span<const uint32_t> srfs,
                   std::array<uint32_t, 5> grid,
                   uint32_t split_dim,
                   uint32_t tpcs = 24u,
                   uint32_t tpc_cmd = 0xa,
                   std::span<const SrfPatchHandle> srf_handles = {},
                   uint32_t tpc_start = 0u) {
        if (finalized_) throw std::logic_error("PlanGraphBuilder: already finalized");
        if (tensors.empty() || tensors.size() > 16u || srfs.size() > 32u) {
            throw std::invalid_argument("PlanGraphBuilder::add_tpc: bad tensor/SRF count");
        }
        validate_tpc_grid_launch(grid, split_dim, tpcs, tpc_start);

        std::vector<Interval> reads;
        std::vector<Interval> writes;
        GraphOp op{};
        op.is_mme = false;
        op.isa = isa;
        op.grid = grid;
        op.split_dim = split_dim;
        op.tpcs = tpcs;
        op.tpc_cmd = tpc_cmd;
        op.tpc_start = tpc_start;
        op.tpc_tensors.reserve(tensors.size());
        op.tpc_addr_tags.reserve(tensors.size());
        op.srfs.assign(srfs.begin(), srfs.end());
        if (!srf_handles.empty()) {
            if (srf_handles.size() != srfs.size()) {
                throw std::invalid_argument("PlanGraphBuilder::add_tpc: srf_handles size mismatch");
            }
            op.srf_tags.reserve(srf_handles.size());
            for (const auto& h : srf_handles) op.srf_tags.push_back(h.tag);
        }
        bool any_t_patch = false;
        for (const auto& gt : tensors) {
            const size_t bytes = validate_tpc_tensor_desc(gt.desc);
            op.tpc_tensors.push_back(gt.desc);
            op.tpc_addr_tags.push_back(gt.patch.tag);
            if (gt.patch.valid()) any_t_patch = true;
            const Interval iv = Interval::make(gt.addr_ref, bytes);
            if (gt.access == HazardAccess::Read || gt.access == HazardAccess::ReadWrite) {
                reads.push_back(iv);
            }
            if (gt.access == HazardAccess::Write || gt.access == HazardAccess::ReadWrite) {
                writes.push_back(iv);
            }
        }
        if (!any_t_patch) op.tpc_addr_tags.clear();

        (void)hazard_.add_op(EngineKind::Tpc, 1u, reads, writes);
        const uint32_t max_t = std::min(tpcs, 24u - tpc_start);
        op.credits = std::min(max_t, grid[split_dim]);
        op.engine_mask = op.credits;
        ops_.push_back(std::move(op));
        return ops_.size() - 1u;
    }

    void barrier() {
        if (finalized_) throw std::logic_error("PlanGraphBuilder: already finalized");
        hazard_.barrier();
    }

    void require_disjoint(const Interval& a, const Interval& b) {
        hazard_.add_disjoint_requirement(a, b);
    }

#ifndef G2M_CPU_ONLY
    void finalize() {
        if (finalized_) return;
        const Schedule sched = materialize_schedule();
        if (plan_ != nullptr) {
            for (size_t i = 0; i < ops_.size(); ++i) {
                const auto& op = ops_[i];
                const int wsob = sched.wait_sob[i];
                const uint32_t wtgt = sched.wait_target[i];
                const int ssob = sched.sig_sob[i];
                const int fence = static_cast<int>(sched.fence_id[i]);
                if (op.is_mme) {
                    plan_->end_mme_stage();
                    const std::array<int, 4> ptags = {
                        op.mme_handles[0].tag, op.mme_handles[1].tag,
                        op.mme_handles[2].tag, op.mme_handles[3].tag
                    };
                    plan_->add_mme(*op.tmpl, op.a, op.b, op.c0, op.c1,
                                   wsob, wtgt, ssob, ptags, fence);
                    plan_->end_mme_stage();
                } else {
                    plan_->add_tpc_grid(op.isa, op.tpc_tensors, op.srfs,
                                        op.grid, op.split_dim, op.tpcs,
                                        wsob, wtgt, ssob, op.tpc_cmd,
                                        op.tpc_addr_tags, 0u, op.srf_tags,
                                        fence, op.tpc_start);
                }
            }
        }
        finalized_ = true;
    }
#endif  // !G2M_CPU_ONLY

    SyncAuditReport finalize_to_audit_stages(std::vector<SyncStageDesc>* out_stages = nullptr,
                                             SyncPoolLimits* out_limits = nullptr) {
        const Schedule sched = materialize_schedule();
        SyncPoolLimits lim{};
        lim.sob_off = 0u;
        lim.sob_pool_cap = 254u;
        lim.max_sob_per_plan = 254u;
        lim.mme_mon_begin = 0u;
        lim.mme_mon_end = kMmeMonLimitDefault;
        lim.tpc_mon_begin = kMmeMonLimitDefault;
        lim.tpc_mon_end = kUsableChainMons;
        lim.max_sob_used = sched.max_sob_used;
        lim.host_credits = sched.host_credits;
        uint32_t next_mme = 0u, next_mme_f2 = 96u;
        uint32_t next_tpc = 112u, next_tpc_f2 = 1200u;

        std::vector<SyncStageDesc> descs;
        descs.reserve(ops_.size());
        for (size_t i = 0; i < ops_.size(); ++i) {
            const auto& op = ops_[i];
            SyncStageDesc d{};
            d.stage_idx = static_cast<uint32_t>(i);
            d.is_mme = op.is_mme;
            d.engine_mask = op.engine_mask;
            d.wait_sob = sched.wait_sob[i];
            d.wait_target = sched.wait_target[i];
            d.fence_id = sched.fence_id[i];
            if (d.wait_sob >= 0) {
                if (d.is_mme) {
                    if (d.fence_id == 2u && next_mme_f2 + 2u <= 112u && next_mme <= 96u) {
                        d.mon_first = next_mme_f2;
                        next_mme_f2 += 2u;
                    } else {
                        d.mon_first = next_mme;
                        next_mme += 2u;
                    }
                } else {
                    if (d.fence_id == 2u && next_tpc_f2 + 24u <= kUsableChainMons && next_tpc <= kTpcMonF2BaseDefault) {
                        d.mon_first = next_tpc_f2;
                        next_tpc_f2 += 24u;
                    } else {
                        d.mon_first = next_tpc;
                        next_tpc += 24u;
                    }
                }
            }
            d.sigs.push_back(SyncSigEvent{sched.sig_sob[i], op.credits});
            descs.push_back(std::move(d));
        }
        lim.next_mme_mon = next_mme;
        lim.next_tpc_mon = next_tpc;
        finalized_ = true;
        auto rep = audit_sync_stages(descs, lim);
        if (out_stages) *out_stages = std::move(descs);
        if (out_limits) *out_limits = lim;
        return rep;
    }

#ifndef G2M_CPU_ONLY
    SyncAuditReport audit_and_prepare() {
        if (!plan_) throw std::logic_error("PlanGraphBuilder::audit_and_prepare requires a DirectPlan");
        finalize();
        auto rep = plan_->audit_sync_manager(~uint64_t(0));
        if (!rep.ok) {
            std::string msg = "PlanGraphBuilder: Sync-Manager audit failed:";
            for (const auto& e : rep.errors) msg += "\n  - " + e;
            throw std::runtime_error(msg);
        }
        plan_->prepare();
        return rep;
    }
#endif  // !G2M_CPU_ONLY

    void validate_aliases(const std::vector<uint64_t>& patch_bases) const {
        HazardEngine::validate_runtime_aliases(alias_pairs_, patch_bases);
    }

    const std::vector<UnorderedAliasPair>& alias_pairs() const noexcept { return alias_pairs_; }
    size_t shared_tpc_barriers_added() const noexcept { return shared_tpc_barriers_added_; }
    size_t op_count() const noexcept { return ops_.size(); }

private:
    struct GraphOp {
        bool is_mme = false;
        const MmeTemplate* tmpl = nullptr;
        uint64_t a = 0, b = 0, c0 = 0, c1 = 0;
        std::array<AddrPatchHandle, 4> mme_handles{};
        uint64_t isa = 0;
        std::vector<DirectTpcTensor> tpc_tensors;
        std::vector<uint32_t> srfs;
        std::array<uint32_t, 5> grid{};
        uint32_t split_dim = 0;
        uint32_t tpcs = 24u;
        uint32_t tpc_cmd = 0xa;
        uint32_t tpc_start = 0u;
        std::vector<int> tpc_addr_tags;
        std::vector<int> srf_tags;
        uint32_t credits = 0;
        uint32_t engine_mask = 0;
    };

    struct Schedule {
        std::vector<int> wait_sob;
        std::vector<uint32_t> wait_target;
        std::vector<int> sig_sob;
        std::vector<uint32_t> fence_id;
        uint32_t max_sob_used = 0;
        uint32_t host_credits = 0;
    };

    Schedule materialize_schedule() {
        const size_t n = ops_.size();
        Schedule sc;
        sc.wait_sob.assign(n, -1);
        sc.wait_target.assign(n, 0u);
        sc.sig_sob.assign(n, -1);
        sc.fence_id.assign(n, 3u);
        if (n == 0u) return sc;

        const FinalizedGraph fg = hazard_.finalize_graph();
        alias_pairs_ = fg.alias_pairs;
        shared_tpc_barriers_added_ = fg.shared_tpc_barriers_added;

        const auto& rec_ops = hazard_.recorded_ops();
        std::vector<size_t> mme_seq_to_op(1u, 0u);
        std::vector<size_t> tpc_seq_to_op(1u, 0u);
        for (size_t i = 0u; i < n; ++i) {
            if (ops_[i].is_mme) mme_seq_to_op.push_back(i);
            else tpc_seq_to_op.push_back(i);
        }

        // Collect effective wait stamps (incl. Pitfall #16 finalized TPC waits).
        std::vector<std::vector<size_t>> wait_prods(n);
        size_t tpc_k = 0u;
        for (size_t i = 0u; i < n; ++i) {
            OpStamp w = rec_ops[i].wait;
            if (!ops_[i].is_mme) {
                if (tpc_k < fg.tpc_waits.size()) w = fg.tpc_waits[tpc_k];
                ++tpc_k;
            }
            if (w.mme > 0u && w.mme < mme_seq_to_op.size()) {
                wait_prods[i].push_back(mme_seq_to_op[w.mme]);
            }
            if (w.tpc > 0u && w.tpc < tpc_seq_to_op.size()) {
                const size_t tp_op = tpc_seq_to_op[w.tpc];
                if (wait_prods[i].empty() || wait_prods[i][0] != tp_op) {
                    wait_prods[i].push_back(tp_op);
                }
            }
        }

        // Union-Find co-waited producers so multi-producer joins share one private SOB.
        std::vector<size_t> parent(n);
        for (size_t i = 0u; i < n; ++i) parent[i] = i;
        auto find_root = [&](size_t x) {
            while (parent[x] != x) {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            return x;
        };
        auto unite = [&](size_t a, size_t b) {
            a = find_root(a);
            b = find_root(b);
            if (a != b) parent[b] = a;
        };
        std::vector<uint8_t> is_waited(n, 0u);
        for (size_t i = 0u; i < n; ++i) {
            for (size_t p : wait_prods[i]) is_waited[p] = 1u;
            for (size_t k = 1u; k < wait_prods[i].size(); ++k) {
                unite(wait_prods[i][0], wait_prods[i][k]);
            }
        }

        // Assign sequential SOB IDs ONLY to equivalence classes that have >= 1 waiter
        // (guarantees zero orphan SOB warnings). Unwaited ops signal host SOB (-1).
        std::vector<int> root_to_sob(n, -1);
        int next_sob = 0;
        for (size_t i = 0u; i < n; ++i) {
            if (!is_waited[i]) {
                sc.sig_sob[i] = -1;
                sc.host_credits += ops_[i].credits;
                continue;
            }
            const size_t r = find_root(i);
            if (root_to_sob[r] < 0) {
                if (next_sob >= kMaxSobs) {
                    throw std::logic_error("PlanGraphBuilder: SOB pool overflow (max 248)");
                }
                root_to_sob[r] = next_sob++;
            }
            sc.sig_sob[i] = root_to_sob[r];
        }
        sc.max_sob_used = static_cast<uint32_t>(next_sob);

        // Compute exact wait_sob and cumulative wait_target from all earlier producers sharing that SOB.
        for (size_t i = 0u; i < n; ++i) {
            if (wait_prods[i].empty()) continue;
            const int sob = sc.sig_sob[wait_prods[i][0]];
            sc.wait_sob[i] = sob;
            uint32_t tgt = 0u;
            for (size_t p = 0u; p < i; ++p) {
                if (sc.sig_sob[p] == sob) tgt += ops_[p].credits;
            }
            sc.wait_target[i] = tgt;
        }

        // Build causal reachability matching sync_audit.cpp to assign fence_id 3 vs 2.
        const size_t V = 2u * n;
        std::vector<std::vector<size_t>> adj(V);
        for (size_t i = 0u; i < n; ++i) {
            adj[2u * i].push_back(2u * i + 1u);
            if (sc.wait_sob[i] >= 0) {
                uint32_t cum = 0u;
                for (size_t p = 0u; p < i; ++p) {
                    if (sc.sig_sob[p] != sc.wait_sob[i]) continue;
                    adj[2u * p + 1u].push_back(2u * i);
                    cum += ops_[p].credits;
                    if (cum >= sc.wait_target[i]) break;
                }
            }
        }
        for (size_t i = 0u; i < n; ++i) {
            for (size_t j = i + 1u; j < n; ++j) {
                if (ops_[i].is_mme != ops_[j].is_mme) continue;
                if (ops_[i].is_mme) {
                    if ((ops_[i].engine_mask & ops_[j].engine_mask) != 0u) {
                        adj[2u * i + 1u].push_back(2u * j);
                        adj[2u * i + 1u].push_back(2u * j + 1u);
                    }
                } else {
                    adj[2u * i].push_back(2u * j);
                    if (ops_[i].engine_mask <= ops_[j].engine_mask) {
                        adj[2u * i + 1u].push_back(2u * j + 1u);
                    }
                }
            }
        }
        std::vector<std::vector<uint8_t>> reach(V, std::vector<uint8_t>(V, 0u));
        std::vector<size_t> stack;
        for (size_t src = 0u; src < V; ++src) {
            stack.clear();
            for (size_t nxt : adj[src]) {
                if (!reach[src][nxt]) {
                    reach[src][nxt] = 1u;
                    stack.push_back(nxt);
                }
            }
            while (!stack.empty()) {
                const size_t u = stack.back();
                stack.pop_back();
                for (size_t v : adj[u]) {
                    if (!reach[src][v]) {
                        reach[src][v] = 1u;
                        stack.push_back(v);
                    }
                }
            }
        }

        auto active_prods_of = [&](size_t idx) {
            std::vector<size_t> ps;
            if (sc.wait_sob[idx] < 0) return ps;
            uint32_t cum = 0u;
            for (size_t p = 0u; p < idx; ++p) {
                if (sc.sig_sob[p] != sc.wait_sob[idx]) continue;
                ps.push_back(p);
                cum += ops_[p].credits;
                if (cum >= sc.wait_target[idx]) break;
            }
            return ps;
        };

        for (size_t b = 0u; b < n; ++b) {
            if (sc.wait_sob[b] < 0) continue;
            const auto prods_b = active_prods_of(b);
            if (prods_b.empty()) continue;
            const size_t qb_last = prods_b.back();
            bool need_f2 = false;
            for (size_t a = 0u; a < b; ++a) {
                if (ops_[a].is_mme != ops_[b].is_mme) continue;
                if (sc.wait_sob[a] < 0 || sc.fence_id[a] != 3u) continue;
                if (sc.wait_sob[a] == sc.wait_sob[b] && sc.wait_target[b] >= sc.wait_target[a]) continue;
                const auto prods_a = active_prods_of(a);
                for (size_t pa : prods_a) {
                    const bool ordered = (pa == qb_last) ||
                                         (reach[2u * pa + 1u][2u * qb_last + 1u] != 0u) ||
                                         (reach[2u * a][2u * qb_last + 1u] != 0u);
                    if (!ordered) {
                        need_f2 = true;
                        break;
                    }
                }
                if (need_f2) break;
            }
            if (need_f2) sc.fence_id[b] = 2u;
        }
        return sc;
    }

    DirectPlan* plan_ = nullptr;
    HazardEngine hazard_;
    std::vector<GraphOp> ops_;
    std::vector<AddrPatchHandle> patch_handles_;
    int next_addr_tag_ = 0;
    int next_srf_tag_ = 0;
    std::vector<UnorderedAliasPair> alias_pairs_;
    size_t shared_tpc_barriers_added_ = 0u;
    bool finalized_ = false;
};

}  // namespace g2m
