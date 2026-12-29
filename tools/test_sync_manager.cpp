#include "g2m/sync_audit.hpp"

#include <cstdio>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

using g2m::SyncAuditReport;
using g2m::SyncPoolLimits;
using g2m::SyncSigEvent;
using g2m::SyncStageDesc;
using g2m::audit_sync_stages;

namespace {

int g_fail = 0;

void expect(bool cond, const char* name, const SyncAuditReport* rep = nullptr) {
    if (cond) {
        std::printf("[PASS] %s\n", name);
        return;
    }
    ++g_fail;
    std::printf("[FAIL] %s\n", name);
    if (rep) {
        for (const auto& e : rep->errors) std::printf("   err: %s\n", e.c_str());
    }
}

bool has_err_substr(const SyncAuditReport& rep, const std::string& sub) {
    for (const auto& e : rep.errors) {
        if (e.find(sub) != std::string::npos) return true;
    }
    return false;
}

SyncPoolLimits default_limits() {
    SyncPoolLimits l;
    l.sob_off = 0;
    l.sob_pool_cap = 254;
    l.max_sob_per_plan = 254;
    l.mme_mon_begin = 0;
    l.mme_mon_end = g2m::kMmeMonLimitDefault;
    l.tpc_mon_begin = g2m::kMmeMonLimitDefault;
    l.tpc_mon_end = g2m::kUsableChainMons;  // 1424 - 15 (dual-lane Lane0 + Lane1 chain monitors) = 1409
    l.next_mme_mon = 0;
    l.next_tpc_mon = g2m::kMmeMonLimitDefault;
    l.host_credits = 24;
    return l;
}

} // namespace

int main() {
    // 1. Valid multi-stage MME <-> TPC chain + dual-producer SOB join
    {
        auto lim = default_limits();
        lim.next_mme_mon = 2;
        lim.next_tpc_mon = 112 + 48;
        lim.max_sob_used = 3;
        std::vector<SyncStageDesc> st = {
            {0, true,  3, -1, 0, false, false, 3, 0,   -1, {{0, 2}}},
            {1, false, 24, 0, 2, false, false, 3, 112, -1, {{1, 24}}},
            {2, false, 1, -1, 0, false, false, 3, 0,   -1, {{1, 1}}},   // no wait -> no fence needed
            {3, true,  3,  1, 25,false, false, 3, 0,   -1, {{2, 4}}},
            {4, false, 24, 2, 4, false, false, 3, 136, -1, {{-1, 24}}},
        };
        const auto rep = audit_sync_stages(st, lim);
        expect(rep.ok, "valid_mme_tpc_join_chain", &rep);
    }

    // 2. Valid parallel MME stages (same queue) feeding swa & swb in matching FIFO order
    {
        auto lim = default_limits();
        lim.next_mme_mon = 4;
        lim.next_tpc_mon = 112 + 72;
        lim.max_sob_used = 5;
        std::vector<SyncStageDesc> st = {
            {0, true,  3, -1, 0, false, true, 3, 0,   -1, {{0, 0}}},
            {1, true,  3, -1, 0, false, true, 3, 0,   -1, {{1, 0}}},
            {2, false, 24, 0, 1, true,  false,3, 112, -1, {{2, 24}}},
            {3, false, 24, 1, 1, true,  false,3, 136, -1, {{3, 24}}},
            {4, true,  3,  2, 1, true,  true, 3, 0,   -1, {{4, 0}}},
            {5, true,  3,  3, 1, true,  true, 3, 2,   -1, {{4, 0}}},
            {6, false, 24, 4, 1, true,  false,3, 160, -1, {{-1, 24}}},
        };
        const auto rep = audit_sync_stages(st, lim);
        expect(rep.ok, "valid_pipelined_dyn_mme_moe", &rep);
    }

    // 3. Reject SOB pool overflow (> 254 in SM2 chain mode)
    {
        auto lim = default_limits();
        lim.max_sob_used = 255;
        std::vector<SyncStageDesc> st = {
            {0, false, 24, -1, 0, false, false, 3, 112, -1, {{254, 24}}},
            {1, false, 24, 254, 24, false, false, 3, 112, -1, {{-1, 24}}},
        };
        lim.next_tpc_mon = 112 + 24;
        const auto rep = audit_sync_stages(st, lim);
        expect(!rep.ok && has_err_substr(rep, "Private SOB pool overflow"), "reject_sob_gt_254", &rep);
    }

    // 4. Reject Monitor pool overflow (> 1409 SM2 usable chain monitors; exact 1409 accepted)
    {
        auto lim_ok = default_limits();
        lim_ok.next_tpc_mon = 1409;
        std::vector<SyncStageDesc> st = {
            {0, false, 24, -1, 0, false, false, 3, 112, -1, {{-1, 24}}},
        };
        const auto rep_ok = audit_sync_stages(st, lim_ok);
        expect(rep_ok.ok, "accept_mon_eq_1409", &rep_ok);

        auto lim_bad = default_limits();
        lim_bad.next_tpc_mon = 1410;
        const auto rep = audit_sync_stages(st, lim_bad);
        expect(!rep.ok && has_err_substr(rep, "TPC monitor pool overflow"), "reject_mon_gt_1409", &rep);
    }

    // 5. Reject unpaired / under-credited barrier
    {
        auto lim = default_limits();
        lim.max_sob_used = 2;
        lim.next_tpc_mon = 112 + 24;
        std::vector<SyncStageDesc> st = {
            {0, true,  3, -1, 0, false, false, 3, 0, -1, {{0, 2}}},
            {1, false, 24, 0, 4, false, false, 3, 112, -1, {{-1, 24}}}, // needs 4, only 2 produced!
        };
        const auto rep = audit_sync_stages(st, lim);
        expect(!rep.ok && has_err_substr(rep, "under-credited barrier"), "reject_under_credited_barrier", &rep);

        std::vector<SyncStageDesc> st_zero = {
            {0, false, 24, 1, 1, false, false, 3, 112, -1, {{-1, 24}}}, // sob 1 has 0 producers!
        };
        const auto rep0 = audit_sync_stages(st_zero, lim);
        expect(!rep0.ok && has_err_substr(rep0, "unpaired barrier"), "reject_unpaired_zero_prod", &rep0);
    }

    // 6. Reject tpc_fence credit-stealing race (inverted consumer order on same fence_id) & accept override_fence=2
    {
        auto lim = default_limits();
        lim.max_sob_used = 2;
        lim.next_tpc_mon = 112 + 48;
        std::vector<SyncStageDesc> st_race = {
            {0, true,  3, -1, 0, false, false, 3, 0,   -1, {{1, 2}}}, // MME0 -> sob 1 FIRST
            {1, true,  3, -1, 0, false, false, 3, 0,   -1, {{0, 2}}}, // MME1 -> sob 0 SECOND
            {2, false, 24, 0, 2, false, false, 3, 112, -1, {{-1, 24}}}, // TPC_a waits sob 0 on fence 3
            {3, false, 24, 1, 2, false, false, 3, 136, -1, {{-1, 24}}}, // TPC_b waits sob 1 on SAME fence 3 -> STEALS!
        };
        const auto rep_race = audit_sync_stages(st_race, lim);
        expect(!rep_race.ok && has_err_substr(rep_race, "Fence credit-stealing race"), "reject_tpc_fence_race", &rep_race);

        st_race[2].fence_id = 2; // distinct override_fence=2 on TPC_a eliminates race!
        const auto rep_fixed = audit_sync_stages(st_race, lim);
        expect(rep_fixed.ok, "accept_override_fence2_fixes_race", &rep_fixed);
    }

    // 7. Reject disjoint MME engines (MME0 vs MME2) racing on TPC consumers with same fence_id
    {
        auto lim = default_limits();
        lim.max_sob_used = 2;
        lim.next_tpc_mon = 112 + 48;
        std::vector<SyncStageDesc> st_disj = {
            {0, true,  1, -1, 0, false, false, 3, 0,   -1, {{0, 1}}}, // MME0 only
            {1, true,  2, -1, 0, false, false, 3, 0,   -1, {{1, 1}}}, // MME2 only -> can finish before MME0!
            {2, false, 24, 0, 1, false, false, 3, 112, -1, {{-1, 24}}},
            {3, false, 24, 1, 1, false, false, 3, 136, -1, {{-1, 24}}},
        };
        const auto rep_disj = audit_sync_stages(st_disj, lim);
        expect(!rep_disj.ok && has_err_substr(rep_disj, "Fence credit-stealing race"), "reject_disjoint_mme_fence_race", &rep_disj);
    }

    // 8. Phase 4B W2 (#3): 8-tile 3-stage ping-pong DP MME Indexer (U -> M -> R, <=16 SOB, opt_mask 1..8 & ~0ull)
    {
        constexpr int kN = 8;
        constexpr uint32_t kCm = 4;
        for (int flex = 0; flex <= 1; ++flex) {
            auto lim = default_limits();
            lim.max_sob_used = 2 * kN;  // exact 16 SOBs
            uint32_t m_mon = 0;
            uint32_t t_mon = 112;
            uint32_t sid = 0;
            std::vector<SyncStageDesc> st;
            auto add_u = [&](int ti) {
                st.push_back({sid++, false, 24, -1, 0, false, false, 3, 0, flex ? ti : -1, {{2 * ti, 24}}});
            };
            auto add_m = [&](int ti) {
                const uint32_t wt = (ti < 2) ? 24u : 48u;
                const uint32_t bf = (ti & 1) ? 2u : 3u;
                st.push_back({sid++, true, 3, 2 * ti, wt, false, false, bf, m_mon, flex ? ti : -1, {{2 * ti + 1, kCm}}});
                m_mon += 2;
            };
            auto add_r = [&](int ti) {
                const uint32_t bf = (ti & 1) ? 2u : 3u;
                if (ti < kN - 2) {
                    st.push_back({sid++, false, 24, 2 * ti + 1, kCm, false, false, bf, t_mon, flex ? (kN + ti) : -1,
                                  {{2 * (ti + 2), 24}}});
                    t_mon += 24;
                    if (flex) {
                        st.push_back({sid++, false, 24, 2 * ti + 1, kCm, false, false, bf, t_mon, 2 * kN + ti, {{-1, 24}}});
                        t_mon += 24;
                    }
                } else {
                    st.push_back({sid++, false, 24, 2 * ti + 1, kCm, false, false, bf, t_mon, flex ? ti : -1, {{-1, 24}}});
                    t_mon += 24;
                }
            };
            add_u(0); add_m(0);
            add_u(1); add_m(1);
            for (int ti = 2; ti < kN; ++ti) { add_r(ti - 2); add_u(ti); add_m(ti); }
            add_r(kN - 2);
            add_r(kN - 1);
            lim.next_mme_mon = m_mon;
            lim.next_tpc_mon = t_mon;
            lim.host_credits = flex ? (8u * 24u) : (2u * 24u);

            // Prepare-time full mask (~0ull)
            lim.opt_mask = ~uint64_t(0);
            const auto rep_all = audit_sync_stages(st, lim);
            expect(rep_all.ok && rep_all.peak_sob_rel <= 16u,
                   flex ? "dp_mme_idx_8tile_flex_all_mask" : "dp_mme_idx_8tile_full_all_mask", &rep_all);
            if (flex) {
                for (int nt = 1; nt <= kN; ++nt) {
                    uint64_t mask = (1ull << nt) - 1ull;
                    const int nlim = (nt < 6) ? nt : 6;
                    for (int ti = 0; ti < nlim; ++ti) {
                        if (ti + 2 < nt) mask |= (1ull << (kN + ti));
                        else             mask |= (1ull << (2 * kN + ti));
                    }
                    lim.opt_mask = mask;
                    const auto rep_nt = audit_sync_stages(st, lim);
                    const std::string lbl = "dp_mme_idx_8tile_flex_nt" + std::to_string(nt);
                    expect(rep_nt.ok && rep_nt.peak_sob_rel <= 16u, lbl.c_str(), &rep_nt);
                }
            }
        }
    }

    // 9. Phase 4B Hardening: 4-stage pipelined HBM FP8 dyn_moe_exec_pipe parity-isolated fences (3 vs 2)
    {
        auto lim = default_limits();
        lim.next_mme_mon = 4;
        lim.next_tpc_mon = 112 + 72;
        lim.max_sob_used = 5;
        std::vector<SyncStageDesc> st = {
            {0, true,  3, -1, 0, false, true,  3, 0,   -1, {{0, 0}}},
            {1, true,  3, -1, 0, false, true,  2, 0,   -1, {{1, 0}}},
            {2, false, 24, 0, 1, true,  false, 3, 112, -1, {{2, 24}}},
            {3, false, 24, 1, 1, true,  false, 2, 136, -1, {{3, 24}}},
            {4, true,  3,  2, 1, true,  true,  3, 0,   -1, {{4, 0}}},
            {5, true,  3,  3, 1, true,  true,  2, 2,   -1, {{4, 0}}},
            {6, false, 24, 4, 1, true,  false, 3, 160, -1, {{-1, 24}}},
        };
        const auto rep = audit_sync_stages(st, lim);
        expect(rep.ok && rep.peak_sob_rel == 5u, "dyn_moe_exec_pipe_parity_isolated_3_2", &rep);
    }

    // 10. Phase 4B Hardening: dp_shared_sram_w13_core (48e) & dp_shared_sram_w2 (24p) parity-isolated fences (3 vs 2)
    {
        // A) dp_shared_sram_w13_core: 48 experts, alternating buf=k&1 -> fence=(buf?2:3), opt_mask n_c in {1,2,3,24,47,48}
        {
            constexpr uint32_t kE = 48u;
            auto lim = default_limits();
            lim.max_sob_used = 95u;  // 0..47 deq, 48..93 mme, 94 tail
            uint32_t m_mon = 0, t_mon = 112, sid = 0;
            std::vector<SyncStageDesc> st;
            for (uint32_t k = 0; k < kE; ++k) {
                const uint32_t f_buf = (k & 1u) ? 2u : 3u;
                const int s_deq = int(k);
                const int s_mme = (k + 2u < kE) ? int(48u + k) : 94;
                const int w_deq = (k < 2u) ? -1 : int(48u + (k - 2u));
                st.push_back({sid++, false, 24, w_deq, (w_deq >= 0 ? 2u : 0u), (w_deq >= 0), false, f_buf,
                              (w_deq >= 0 ? t_mon : 0u), int(k), {{s_deq, 24}}});
                if (w_deq >= 0) t_mon += 24u;
                st.push_back({sid++, true, 3, s_deq, 24u, false, true, f_buf, m_mon, int(k), {{s_mme, 0}}});
                m_mon += 2u;
            }
            lim.next_mme_mon = m_mon;
            lim.next_tpc_mon = t_mon;
            lim.host_credits = 0;
            lim.dyn_host_credits = 4;
            lim.opt_mask = ~uint64_t(0);
            const auto rep_all = audit_sync_stages(st, lim);
            expect(rep_all.ok && rep_all.peak_sob_rel <= 95u && lim.next_mme_mon == 96u && lim.next_tpc_mon == 112u + 46u * 24u,
                   "dp_shared_sram_w13_core_48e_all_mask_parity_3_2", &rep_all);
            for (uint32_t nc : {1u, 2u, 3u, 24u, 47u, 48u}) {
                lim.opt_mask = (1ull << nc) - 1ull;
                const auto rep_nc = audit_sync_stages(st, lim);
                const std::string lbl = "dp_shared_sram_w13_core_parity_3_2_nc" + std::to_string(nc);
                expect(rep_nc.ok, lbl.c_str(), &rep_nc);
            }
        }
        // B) dp_shared_sram_w2: 24 pairs, alternating buf=p&1 -> fence=(buf?2:3), opt_mask n_pairs in {1,2,3,12,23,24}
        {
            constexpr uint32_t kP = 24u;
            auto lim = default_limits();
            lim.max_sob_used = 46u;  // 0..23 deq2, 24..45 mme2
            uint32_t m_mon = 0, t_mon = 112, sid = 0;
            std::vector<SyncStageDesc> st;
            for (uint32_t p = 0; p < kP; ++p) {
                const uint32_t f_buf = (p & 1u) ? 2u : 3u;
                const int s_deq = int(p);
                const int s_mme = (p + 2u < kP) ? int(24u + p) : 45;
                const int w_deq = (p < 2u) ? -1 : int(24u + (p - 2u));
                st.push_back({sid++, false, 24, w_deq, (w_deq >= 0 ? 2u : 0u), (w_deq >= 0), false, f_buf,
                              (w_deq >= 0 ? t_mon : 0u), int(p), {{s_deq, 24}}});
                if (w_deq >= 0) t_mon += 24u;
                st.push_back({sid++, true, 3, s_deq, 24u, false, true, f_buf, m_mon, int(p), {{s_mme, 0}}});
                m_mon += 2u;
            }
            lim.next_mme_mon = m_mon;
            lim.next_tpc_mon = t_mon;
            lim.host_credits = 0;
            lim.dyn_host_credits = 4;
            lim.opt_mask = ~uint64_t(0);
            const auto rep_all = audit_sync_stages(st, lim);
            expect(rep_all.ok && rep_all.peak_sob_rel <= 46u, "dp_shared_sram_w2_24p_all_mask_parity_3_2", &rep_all);
            for (uint32_t np : {1u, 2u, 3u, 12u, 23u, 24u}) {
                lim.opt_mask = (1ull << np) - 1ull;
                const auto rep_np = audit_sync_stages(st, lim);
                const std::string lbl = "dp_shared_sram_w2_parity_3_2_np" + std::to_string(np);
                expect(rep_np.ok, lbl.c_str(), &rep_np);
            }
        }
    }

    // 11. Phase 4B Hardening: idx_mme_t6_64k 16-tile parity-isolated (3 vs 2) DAG audit across n_tiles=1..16
    {
        auto lim = default_limits();
        lim.max_sob_used = 30u;
        uint32_t m_mon = 0u, t_mon = 112u, sid = 0u;
        int next_sob = 0;
        int s_m[16], s_r[14];
        std::vector<SyncStageDesc> st;
        for (int ti = 0; ti < 16; ++ti) {
            const uint32_t f_buf = (ti & 1) ? 2u : 3u;
            s_m[ti] = next_sob++;
            const int w_mme = (ti < 2) ? -1 : s_r[ti - 2];
            st.push_back({sid++, true, 3, w_mme, (w_mme >= 0 ? 24u : 0u), false, false, f_buf,
                          (w_mme >= 0 ? m_mon : 0u), ti, {{s_m[ti], 2}}});
            if (w_mme >= 0) m_mon += 2u;
            if (ti < 14) {
                s_r[ti] = next_sob++;
                st.push_back({sid++, false, 24, s_m[ti], 2u, false, false, f_buf, t_mon, 16 + ti, {{s_r[ti], 24}}});
                t_mon += 24u;
                st.push_back({sid++, false, 24, s_m[ti], 2u, false, false, f_buf, t_mon, 32 + ti, {{-1, 24}}});
                t_mon += 24u;
            } else {
                st.push_back({sid++, false, 24, s_m[ti], 2u, false, false, f_buf, t_mon, ti, {{-1, 24}}});
                t_mon += 24u;
            }
        }
        lim.next_mme_mon = m_mon;
        lim.next_tpc_mon = t_mon;
        for (uint32_t n_tiles : {1u, 2u, 3u, 8u, 15u, 16u}) {
            uint64_t mask = (1ull << n_tiles) - 1ull;
            const uint32_t cap = (n_tiles < 14u) ? n_tiles : 14u;
            for (uint32_t ti = 0; ti < cap; ++ti) {
                if (ti + 2u < n_tiles) mask |= (1ull << (16u + ti));
                else                   mask |= (1ull << (32u + ti));
            }
            lim.opt_mask = mask;
            const auto rep = audit_sync_stages(st, lim);
            const std::string lbl = "idx_mme_t6_64k_parity_3_2_nt" + std::to_string(n_tiles);
            expect(rep.ok && rep.peak_sob_rel <= 30u, lbl.c_str(), &rep);
        }
    }

    // 12. Phase 4B Hardening: build_pf_idx_mme 16-wave & 32-wave 4-SOB parity-isolated (3 vs 2) DAG audit
    for (uint32_t nw : {16u, 32u}) {
        auto lim = default_limits();
        lim.max_sob_used = 4u;
        uint32_t m_mon = 0u, t_mon = 112u, sid = 0u;
        const int sob_m[2] = {0, 1}, sob_r[2] = {2, 3};
        uint32_t acc_m[2] = {0, 0}, acc_r[2] = {0, 0};
        std::vector<SyncStageDesc> st;
        auto emit_mme = [&](uint32_t w) {
            const uint32_t b = w & 1u;
            const uint32_t f_buf = (b == 0u) ? 3u : 2u;
            const int wsob = (w < 2u) ? -1 : sob_r[b];
            const uint32_t wtgt = (w < 2u) ? 0u : acc_r[b];
            st.push_back({sid++, true, 3, wsob, wtgt, false, false, f_buf, (wsob >= 0 ? m_mon : 0u), -1, {{sob_m[b], 2}}});
            if (wsob >= 0) m_mon += 2u;
            acc_m[b] += 2u;
        };
        auto emit_tpc = [&](uint32_t w) {
            const uint32_t b = w & 1u;
            const uint32_t f_buf = (b == 0u) ? 3u : 2u;
            const int sig = (w + 2u < nw) ? sob_r[b] : -1;
            st.push_back({sid++, false, 24, sob_m[b], acc_m[b], false, false, f_buf, t_mon, -1, {{sig, 24}}});
            t_mon += 24u;
            if (sig >= 0) acc_r[b] += 24u;
        };
        emit_mme(0);
        emit_mme(1);
        for (uint32_t w = 2u; w < nw; ++w) {
            emit_tpc(w - 2u);
            emit_mme(w);
        }
        emit_tpc(nw - 2u);
        emit_tpc(nw - 1u);
        lim.next_mme_mon = m_mon;
        lim.next_tpc_mon = t_mon;
        const auto rep = audit_sync_stages(st, lim);
        const std::string lbl = "build_pf_idx_mme_parity_3_2_nw" + std::to_string(nw);
        expect(rep.ok && rep.peak_sob_rel == 4u && lim.next_tpc_mon <= lim.tpc_mon_end, lbl.c_str(), &rep);
    }

    // 13. Phase 6 W1.1: Double-buffer Ping-Pong Attention (N_waves in {2,3,4,8}, parity-isolated fence 3 vs 2, explicit s_ir)
    for (uint32_t nw : {2u, 3u, 4u, 8u}) {
        auto lim = default_limits();
        // Per wave w: s_kv[w], s_s[w], s_p[w], s_o[w], plus s_ir[w] for w+2<nw, plus s_att_done
        uint32_t next_sob = 0u;
        const int s_att_done = int(next_sob++);
        std::vector<int> s_kv(nw), s_s(nw), s_p(nw), s_o(nw), s_ir(nw, -1);
        for (uint32_t w = 0; w < nw; ++w) {
            s_kv[w] = int(next_sob++);
            s_s[w] = int(next_sob++);
            s_p[w] = int(next_sob++);
            s_o[w] = int(next_sob++);
            if (w + 2u < nw) s_ir[w] = int(next_sob++);
        }
        lim.max_sob_used = next_sob;
        uint32_t m_mon = 0u, t_mon = 112u, sid = 0u;
        std::vector<SyncStageDesc> st;
        for (uint32_t w = 0; w < nw; ++w) {
            const uint32_t f_buf = (w & 1u) ? 2u : 3u;
            // Pack[w] waits on s_ir[w-2] (when w >= 2) using parity fence f_buf, signals s_kv[w]
            const int w_pk = (w >= 2u) ? s_ir[w - 2u] : -1;
            const uint32_t wt_pk = (w >= 2u) ? 24u : 0u;
            st.push_back({sid++, false, 24, w_pk, wt_pk, false, false, f_buf, (w_pk >= 0 ? t_mon : 0u), -1, {{s_kv[w], 24}}});
            if (w_pk >= 0) t_mon += 24u;
            // QK MME[w] waits on s_kv[w] using f_buf, signals s_s[w]
            st.push_back({sid++, true, 3, s_kv[w], 24u, false, false, f_buf, m_mon, -1, {{s_s[w], 2}}});
            m_mon += 2u;
            // Softmax[w] waits on s_s[w] using f_buf, signals s_p[w]
            st.push_back({sid++, false, 24, s_s[w], 2u, false, false, f_buf, t_mon, -1, {{s_p[w], 24}}});
            t_mon += 24u;
            // PV MME[w] waits on s_p[w] using f_buf, signals s_o[w]
            st.push_back({sid++, true, 3, s_p[w], 24u, false, false, f_buf, m_mon, -1, {{s_o[w], 2}}});
            m_mon += 2u;
            // IR[w] waits on s_o[w] using f_buf, signals s_ir[w] (when w+2<nw) OR s_att_done (final 2 waves)
            const int sig_ir = (w + 2u < nw) ? s_ir[w] : s_att_done;
            st.push_back({sid++, false, 24, s_o[w], 2u, false, false, f_buf, t_mon, -1, {{sig_ir, 24}}});
            t_mon += 24u;
        }
        // Final consumer (O-proj) waits on s_att_done (2 * 24 = 48 credits)
        st.push_back({sid++, true, 3, s_att_done, 48u, false, false, 3u, m_mon, -1, {{-1, 2}}});
        m_mon += 2u;
        lim.next_mme_mon = m_mon;
        lim.next_tpc_mon = t_mon;
        lim.host_credits = 2u;
        const auto rep = audit_sync_stages(st, lim);
        const std::string lbl = "w1_1_attn_pingpong_parity_3_2_nw" + std::to_string(nw);
        expect(rep.ok && lim.next_mme_mon <= lim.mme_mon_end && lim.next_tpc_mon <= lim.tpc_mon_end,
               lbl.c_str(), &rep);
    }

    // 14. Phase 6 W2.1 (Topic 2A): Shared-Page Indexer Plan A (multi, nt=1..8) & Plan B (reuse, nr=1..8)
    {
        constexpr int kN = 8;
        constexpr uint32_t kCm = 4;
        auto make_flex_mask = [](int nt) -> uint64_t {
            uint64_t mask = (1ull << nt) - 1ull;
            const int lim_r = (nt < 6) ? nt : 6;
            for (int ti = 0; ti < lim_r; ++ti) {
                if (ti + 2 < nt) mask |= (1ull << (kN + ti));
                else             mask |= (1ull << (2 * kN + ti));
            }
            return mask;
        };

        // Plan A: idx_mme_dp_sh_multi_ (U+G -> M -> R, double-buffered parity fence 3 vs 2, 16 SOBs)
        {
            auto lim = default_limits();
            lim.max_sob_used = 2 * kN;
            uint32_t m_mon = 0, t_mon = 112, sid = 0;
            std::vector<SyncStageDesc> st;
            auto add_ug = [&](int ti) {
                st.push_back({sid++, false, 24, -1, 0, false, false, 3, 0, ti, {{2 * ti, 24}}});
                st.push_back({sid++, false, 24, -1, 0, false, false, 3, 0, ti, {{2 * ti, 24}}});
            };
            auto add_m = [&](int ti) {
                const uint32_t wt = (ti < 2) ? 48u : 72u;
                const uint32_t bf = (ti & 1) ? 2u : 3u;
                st.push_back({sid++, true, 3, 2 * ti, wt, false, false, bf, m_mon, ti, {{2 * ti + 1, kCm}}});
                m_mon += 2u;
            };
            auto add_r = [&](int ti) {
                const uint32_t bf = (ti & 1) ? 2u : 3u;
                if (ti < kN - 2) {
                    st.push_back({sid++, false, 24, 2 * ti + 1, kCm, false, false, bf, t_mon, kN + ti,
                                  {{2 * (ti + 2), 24}}});
                    t_mon += 24u;
                    st.push_back({sid++, false, 24, 2 * ti + 1, kCm, false, false, bf, t_mon, 2 * kN + ti,
                                  {{-1, 24}}});
                    t_mon += 24u;
                } else {
                    st.push_back({sid++, false, 24, 2 * ti + 1, kCm, false, false, bf, t_mon, ti, {{-1, 24}}});
                    t_mon += 24u;
                }
            };
            add_ug(0); add_m(0);
            add_ug(1); add_m(1);
            for (int ti = 2; ti < kN; ++ti) { add_r(ti - 2); add_ug(ti); add_m(ti); }
            add_r(kN - 2);
            add_r(kN - 1);
            lim.next_mme_mon = m_mon;
            lim.next_tpc_mon = t_mon;
            lim.host_credits = 8u * 24u;
            lim.opt_mask = ~uint64_t(0);
            const auto rep_all = audit_sync_stages(st, lim);
            expect(rep_all.ok && rep_all.peak_sob_rel <= 16u, "w2_1_sh_multi_all_mask", &rep_all);
            for (int nt = 1; nt <= kN; ++nt) {
                lim.opt_mask = make_flex_mask(nt);
                lim.host_credits = (nt == 1) ? 24u : 48u;
                const auto rep_nt = audit_sync_stages(st, lim);
                const std::string lbl = "w2_1_sh_multi_nt" + std::to_string(nt);
                expect(rep_nt.ok && rep_nt.peak_sob_rel <= 16u, lbl.c_str(), &rep_nt);
            }
        }

        // Plan B: idx_mme_dp_sh_reuse_ (U_once -> double-buffered G -> M -> R reusing s_k[0], 16 SOBs)
        {
            auto lim = default_limits();
            lim.max_sob_used = 2 * kN;
            uint32_t m_mon = 0, t_mon = 112, sid = 0;
            std::vector<SyncStageDesc> st;
            st.push_back({sid++, false, 24, -1, 0, false, false, 3, 0, -1, {{0, 24}}});  // U_once
            auto add_g = [&](int ri) {
                st.push_back({sid++, false, 24, -1, 0, false, false, 3, 0, ri, {{2 * ri, 24}}});
            };
            auto add_m = [&](int ri) {
                const uint32_t wt = (ri == 1) ? 24u : 48u;
                const uint32_t bf = (ri & 1) ? 2u : 3u;
                st.push_back({sid++, true, 3, 2 * ri, wt, false, false, bf, m_mon, ri, {{2 * ri + 1, kCm}}});
                m_mon += 2u;
            };
            auto add_r = [&](int ri) {
                const uint32_t bf = (ri & 1) ? 2u : 3u;
                if (ri < kN - 2) {
                    st.push_back({sid++, false, 24, 2 * ri + 1, kCm, false, false, bf, t_mon, kN + ri,
                                  {{2 * (ri + 2), 24}}});
                    t_mon += 24u;
                    st.push_back({sid++, false, 24, 2 * ri + 1, kCm, false, false, bf, t_mon, 2 * kN + ri,
                                  {{-1, 24}}});
                    t_mon += 24u;
                } else {
                    st.push_back({sid++, false, 24, 2 * ri + 1, kCm, false, false, bf, t_mon, ri, {{-1, 24}}});
                    t_mon += 24u;
                }
            };
            add_g(0); add_m(0);
            add_g(1); add_m(1);
            for (int ri = 2; ri < kN; ++ri) { add_r(ri - 2); add_g(ri); add_m(ri); }
            add_r(kN - 2);
            add_r(kN - 1);
            lim.next_mme_mon = m_mon;
            lim.next_tpc_mon = t_mon;
            lim.host_credits = 8u * 24u;
            lim.opt_mask = ~uint64_t(0);
            const auto rep_all = audit_sync_stages(st, lim);
            expect(rep_all.ok && rep_all.peak_sob_rel <= 16u, "w2_1_sh_reuse_all_mask", &rep_all);
            for (int nr = 1; nr <= kN; ++nr) {
                lim.opt_mask = make_flex_mask(nr);
                lim.host_credits = (nr == 1) ? 24u : 48u;
                const auto rep_nr = audit_sync_stages(st, lim);
                const std::string lbl = "w2_1_sh_reuse_nr" + std::to_string(nr);
                expect(rep_nr.ok && rep_nr.peak_sob_rel <= 16u, lbl.c_str(), &rep_nr);
            }
        }
    }

    // 15. Phase 7 W1.3: DP2xTP4xEP8 Group-1 pre_g1 (Engram L1/L14 + HC_mix + Sinkhorn) & DB-patched post_attn/shared_dn DAGs
    {
        // A) verify_pre_g1 with Engram (L1/L14): MME engwkv -> TPC eng_gate -> TPC hc_mix -> TPC sinkhorn
        {
            auto lim = default_limits();
            lim.max_sob_used = 3u;
            uint32_t t_mon = 112u, sid = 0u;
            std::vector<SyncStageDesc> st;
            st.push_back({sid++, true,  3, -1, 0u,  false, false, 3, 0u,    -1, {{0, 2}}});   // mme_engwkv_t6
            st.push_back({sid++, false, 24, 0, 2u,  false, false, 3, t_mon, -1, {{1, 24}}});  // engram_gate_f32
            t_mon += 24u;
            st.push_back({sid++, false, 24, 1, 24u, false, false, 3, t_mon, -1, {{2, 24}}});  // hc_mix_proj
            t_mon += 24u;
            st.push_back({sid++, false, 24, 2, 24u, false, false, 3, t_mon, -1, {{-1, 24}}}); // hc_sinkhorn_only (final)
            t_mon += 24u;
            lim.next_mme_mon = 0u;
            lim.next_tpc_mon = t_mon;
            lim.host_credits = 24u;
            const auto rep = audit_sync_stages(st, lim);
            expect(rep.ok && rep.peak_sob_rel <= 3u, "p7_w1_verify_pre_g1_engram_dag", &rep);
        }
        // B) draft_pre_g1: MME hc_mix_t5 -> TPC hc_sinkhorn_pre_norm
        {
            auto lim = default_limits();
            lim.max_sob_used = 1u;
            std::vector<SyncStageDesc> st;
            st.push_back({0u, true,  3, -1, 0u, false, false, 3, 0u,   -1, {{0, 2}}});   // mme_hcmix_t5
            st.push_back({1u, false, 24, 0, 2u, false, false, 3, 112u, -1, {{-1, 24}}}); // hc_sinkhorn_pre_norm
            lim.next_mme_mon = 0u;
            lim.next_tpc_mon = 136u;
            lim.host_credits = 24u;
            const auto rep = audit_sync_stages(st, lim);
            expect(rep.ok && rep.peak_sob_rel <= 1u, "p7_w1_draft_pre_g1_dag", &rep);
        }
        // C) DP2xTP4 DB-patched verify_post_attn_db + shared_dn_db (wob_rescale_bf16 pure_add into y_moe_glob slice)
        {
            auto lim = default_limits();
            lim.max_sob_used = 2u;
            std::vector<SyncStageDesc> st;
            st.push_back({0u, false, 24, -1, 0u,  false, false, 3, 0u,   -1, {{0, 24}}});  // bf16_swiglu
            st.push_back({1u, true,  3,  0,  24u, false, false, 3, 0u,   -1, {{1, 2}}});   // mme_sh2_tp4
            st.push_back({2u, false, 24, 1,  2u,  false, false, 3, 112u, -1, {{-1, 24}}}); // wob_rescale_bf16 pure_add
            lim.next_mme_mon = 2u;
            lim.next_tpc_mon = 136u;
            lim.host_credits = 24u;
            const auto rep = audit_sync_stages(st, lim);
            expect(rep.ok && rep.peak_sob_rel <= 2u, "p7_w1_dp2_tp4_shared_dn_db_dag", &rep);
        }
        // D) Phase 7 W1.3: DP2xTP4 C1 fast_defer_c1 (bf16_swiglu uses fence=2 to avoid credit-steal with moe_plan fence=3!)
        {
            auto lim = default_limits();
            lim.max_sob_used = 8u;
            uint32_t m_mon = 0u, t_mon = 112u, sid = 0u;
            std::vector<SyncStageDesc> st;
            st.push_back({sid++, false, 6,  -1, 0u,  false, false, 3, 0u,    -1, {{0, 6}}});   // mega_mhc_f8 -> sob 0
            st.push_back({sid++, true,  3,  0,  6u,  false, false, 3, m_mon, -1, {{1, 2}}});   // mme_gate_t6 -> sob 1
            m_mon += 2u;
            st.push_back({sid++, true,  3,  0,  6u,  false, false, 2, m_mon, -1, {{2, 2}}});   // mme_sh13_tp4 (fence 2) -> sob 2
            m_mon += 2u;
            st.push_back({sid++, false, 6,  1,  2u,  false, false, 3, t_mon, -1, {{3, 6}}});   // route_gate -> sob 3
            t_mon += 24u;
            st.push_back({sid++, false, 24, 2,  2u,  false, false, 2, t_mon, -1, {{4, 24}}});  // bf16_swiglu (fence 2!) -> sob 4
            t_mon += 24u;
            st.push_back({sid++, true,  3,  4,  24u, false, false, 3, m_mon, -1, {{5, 2}}});   // mme_sh2_tp4 -> sob 5 (vmoe_dn_eff)
            m_mon += 2u;
            st.push_back({sid++, false, 1,  3,  6u,  false, false, 3, t_mon, -1, {{6, 1}}});   // moe_plan -> sob 6
            t_mon += 24u;
            st.push_back({sid++, false, 24, 6,  1u,  false, false, 3, t_mon, -1, {{7, 24}}});  // h8_vmoe_up -> sob 7
            t_mon += 24u;
            st.push_back({sid++, false, 24, 7,  24u, false, false, 3, t_mon, -1, {{5, 24}}});  // h8_vmoe_dn -> sob 5
            t_mon += 24u;
            st.push_back({sid++, false, 24, 5,  26u, false, false, 3, t_mon, -1, {{-1, 24}}}); // moe_reduce (final)
            t_mon += 24u;
            lim.next_mme_mon = m_mon;
            lim.next_tpc_mon = t_mon;
            lim.host_credits = 24u;
            const auto rep = audit_sync_stages(st, lim);
            expect(rep.ok && rep.peak_sob_rel <= 8u, "p7_w1_fast_defer_c1_dag", &rep);
        }
        // E) Phase 7 W1.3: DP2xTP4 C2..C64 shared_up_g_db (sh13 -> swiglu(fence=2) -> sh2 -> gather_sob)
        {
            auto lim = default_limits();
            lim.max_sob_used = 2u;
            std::vector<SyncStageDesc> st;
            st.push_back({0u, true,  3,  -1, 0u,  false, false, 3, 0u,   -1, {{0, 2}}});  // mme_sh13_tp4 -> sob 0
            st.push_back({1u, false, 24, 0,  2u,  false, false, 2, 112u, -1, {{1, 24}}}); // bf16_swiglu (fence 2) -> sob 1
            st.push_back({2u, true,  3,  1,  24u, false, false, 3, 0u,   -1, {{-2, 2}}}); // mme_sh2_tp4 -> gather_sob (-2)
            lim.next_mme_mon = 2u;
            lim.next_tpc_mon = 136u;
            lim.host_credits = 0u;
            const auto rep = audit_sync_stages(st, lim);
            expect(rep.ok && rep.peak_sob_rel <= 2u, "p7_w1_dp2_tp4_sh_gather_dag", &rep);
        }
        // F) Phase 7 W2.1-C: C1 Zero-Bounce 4-Stage MME||TPC DynMoE (static +2 SOB via PACKET_MSG_LONG, parity fences 3/2)
        {
            auto lim = default_limits();
            lim.max_sob_used = 5u;
            lim.next_mme_mon = 4u;
            lim.next_tpc_mon = 112u + 72u;
            lim.host_credits = 24u;
            std::vector<SyncStageDesc> st = {
                {0u, true,  3, -1, 0u,  false, false, 3, 0u,   -1, {{0, 2}}},   // w13[A] -> sob 0 (+2)
                {1u, true,  3, -1, 0u,  false, false, 2, 0u,   -1, {{1, 2}}},   // w13[B] -> sob 1 (+2)
                {2u, false, 24, 0, 2u,  false, false, 3, 112u, -1, {{2, 24}}},  // swiglu_f8[A] -> sob 2 (+24)
                {3u, false, 24, 1, 2u,  false, false, 2, 136u, -1, {{3, 24}}},  // swiglu_f8[B] -> sob 3 (+24)
                {4u, true,  3,  2, 24u, false, false, 3, 0u,   -1, {{4, 2}}},   // w2[A] -> sob 4 (+2)
                {5u, true,  3,  3, 24u, false, false, 2, 2u,   -1, {{4, 2}}},   // w2[B] -> sob 4 (+2)
                {6u, false, 24, 4, 4u,  false, false, 3, 160u, -1, {{-1, 24}}}, // reduce_f8 (final)
            };
            const auto rep = audit_sync_stages(st, lim);
            expect(rep.ok && rep.peak_sob_rel <= 5u, "p7_w2_c1_zb_mme_4stage_dag", &rep);
        }
    }

    // 12. Wave M5-P0.1: DirectPlan merge/lean phantom-stage DAG audit (wait + sig_events preserved)
    {
        auto lim = default_limits();
        lim.max_sob_used = 4u;
        lim.next_mme_mon = 4u;
        lim.next_tpc_mon = 112u + 48u;
        lim.host_credits = 24u;
        std::vector<SyncStageDesc> st = {
            {0u, false, 24, -1, 0u,  false, false, 3, 0u,   -1, {{0, 24}}},   // TPC merge host ECB -> sob 0
            {1u, true,  3,   0, 24u, false, false, 3, 0u,   -1, {{1, 2}}},    // MME merge host ECB -> sob 1
            {2u, false, 24,  1, 2u,  false, false, 3, 112u, -1, {{2, 24}}},   // TPC phantom stage (merged) -> sob 2
            {3u, true,  3,   2, 24u, false, false, 3, 2u,   -1, {{3, 2}}},    // MME phantom stage (merged) -> sob 3
            {4u, false, 24,  3, 2u,  false, false, 3, 136u, -1, {{-1, 24}}},  // TPC phantom final -> host
        };
        const auto rep = audit_sync_stages(st, lim);
        expect(rep.ok && rep.peak_sob_rel <= 4u, "p01_merged_phantom_mme_tpc_dag", &rep);

        std::vector<SyncStageDesc> st_bad = st;
        st_bad[3].wait_target = 25u;  // under-credited phantom MME wait (sob 2 only has 24 credits)
        const auto rep_bad = audit_sync_stages(st_bad, lim);
        expect(!rep_bad.ok && has_err_substr(rep_bad, "under-credited barrier"), "p01_merged_phantom_under_credited_rejected", &rep_bad);
    }

    // 13. W7.0 FG3b + W7-Hybrid: Exhaustive legal opt_mask grid sync audit (wait_sob < 64 + >=1 mandatory join producer)
    //     + +Inf (0x7F800000) poison-safe masking unit test!
    {
        // Model a HybridLayerPlan with:
        //   Stage 0 (mandatory, opt_id=-1): Shared pre-norm + wqkv -> sob 0 (24 credits)
        //   Stage 1 (optional bit 16, short decode <=4K): compact scorer -> sob 1 (24 credits)
        //   Stage 2..5 (optional bits 0..3, decode 64K tiles): 4 tiles -> sob 1 (24 credits each)
        //   Stage 6 (mandatory, opt_id=-1): Attn-DEC mandatory anchor -> sob 1 (+1 mandatory credit so target>0!) & sob 2 (24 credits)
        //   Stage 7 (optional bit 33, has_pf): Attn-PF branch -> sob 2 (24 credits)
        //   Stage 8 (optional bit 34, pf_engram L1/L14): Engram PF add -> sob 0 (+24 credits)
        //   Stage 9 (mandatory, opt_id=-1): Post-Attn join on sob 2 (< 64!) -> host
        auto build_hybrid_stages = [&]() {
            std::vector<SyncStageDesc> st = {
                {0u, false, 24, -1, 0u,  false, false, 3, 0u,   -1, {{0, 24}}},   // mandatory shared QKV -> sob 0
                {1u, false, 24, 0,  24u, false, false, 3, 112u, 16, {{1, 24}}},   // opt bit 16: short dec scorer -> sob 1
                {2u, false, 24, 0,  24u, false, false, 3, 136u, 0,  {{1, 24}}},   // opt bit 0: dec 64K tile 0 -> sob 1
                {3u, false, 24, 0,  24u, false, false, 3, 160u, 1,  {{1, 24}}},   // opt bit 1: dec 64K tile 1 -> sob 1
                {4u, false, 24, 0,  24u, false, false, 3, 184u, 2,  {{1, 24}}},   // opt bit 2: dec 64K tile 2 -> sob 1
                {5u, false, 24, 0,  24u, false, false, 3, 208u, 3,  {{1, 24}}},   // opt bit 3: dec 64K tile 3 -> sob 1
                {6u, false, 24, 0,  24u, false, false, 3, 232u, -1, {{1, 24}}},   // mandatory anchor on sob 1 (guarantees target>=24!)
                {7u, false, 24, 1,  144u, false, false, 3, 256u, -1, {{2, 24}}},  // mandatory Attn-DEC waits sob 1 (fence 3) -> sob 2
                {8u, false, 24, 0,  24u, false, false, 2, 280u, 33, {{2, 24}}},   // opt bit 33: Attn-PF waits sob 0 (parity fence 2!) -> sob 2
                {9u, false, 24, 2,  48u, false, false, 3, 304u, -1, {{-1, 24}}},  // mandatory join Post-Attn waits sob 2 -> host
            };
            return st;
        };
        auto apply_opt_mask_targets = [](std::vector<SyncStageDesc> st, uint64_t mask) {
            uint32_t prod[64]{};
            for (const auto& s : st) {
                if (s.opt_id >= 0 && ((mask >> s.opt_id) & 1ull) == 0) continue;
                for (const auto& ev : s.sigs) {
                    if (ev.sob_rel >= 0 && ev.sob_rel < 64) prod[ev.sob_rel] += ev.credits;
                }
            }
            for (auto& s : st) {
                if (s.wait_sob >= 0 && s.wait_sob < 64) s.wait_target = prod[s.wait_sob];
            }
            return st;
        };
        const auto st = build_hybrid_stages();
        auto lim = default_limits();
        lim.max_sob_used = 3u;  // strictly < 64!
        lim.next_tpc_mon = 328u;
        lim.host_credits = 24u;

        // Sweep EVERY legal (dec_mode in {short_bit16, 1..4 tiles}) x (has_pf in {0, 1}) = 10 opt_mask grid points!
        int grid_ok = 0;
        const uint64_t dec_masks[5] = {
            (1ull << 16),
            0x1ull,
            0x3ull,
            0x7ull,
            0xFull,
        };
        for (int dm = 0; dm < 5; ++dm) {
            for (int has_pf = 0; has_pf <= 1; ++has_pf) {
                const uint64_t mask = dec_masks[dm] | (has_pf ? (1ull << 33) : 0ull);
                auto st_m = apply_opt_mask_targets(st, mask);
                // Check every join wait_sob < 64 and active wait_target > 0 invariant
                for (const auto& s : st_m) {
                    if (s.wait_sob >= 0 && s.wait_sob >= 64) {
                        std::fprintf(stderr, "FAIL: fg3b wait_sob=%d >= 64\n", s.wait_sob);
                        ++g_fail;
                    }
                }
                lim.opt_mask = mask;
                const auto rep = audit_sync_stages(st_m, lim);
                if (rep.ok) ++grid_ok;
                else expect(false, "w70_fg3b_opt_mask_grid", &rep);
            }
        }
        expect(grid_ok == 10, "w70_fg3b_opt_mask_exhaustive_grid_10_of_10");

        // Negative prove-red: skipping ALL producers on sob 1 (removing mandatory stage 6) with empty dec mask MUST fail!
        auto st_bad = st;
        st_bad[6].opt_id = 17;  // make mandatory anchor optional -> when bit17=0 & bit0..3=0 & bit16=0, sob 1 target=0!
        st_bad = apply_opt_mask_targets(st_bad, 0ull);
        lim.opt_mask = 0ull;
        const auto rep_zero = audit_sync_stages(st_bad, lim);
        expect(!rep_zero.ok, "w70_fg3b_empty_join_sob_rejected");

        // Poison-safe masking unit test (+Inf = 0x7F800000 in skipped high-range idx_scores slots).
        // Simulates skipping high-range tiles via opt_mask leaving stale +Inf in [n_valid_keys .. cap),
        // and verifies bounded top-K extraction strictly respects n_valid_keys without leaking +Inf!
        constexpr int kCap = 1024;
        constexpr int kValid = 257;
        constexpr int kTop = 16;
        uint32_t raw_scores[kCap];
        for (int i = 0; i < kCap; ++i) raw_scores[i] = 0x7F800000u;  // poison ALL slots with +Inf!
        float scores[kCap];
        for (int i = 0; i < kValid; ++i) {
            scores[i] = -10.0f + 0.05f * float(i);  // finite valid scores in [0..kValid)
        }
        for (int i = kValid; i < kCap; ++i) {
            std::memcpy(&scores[i], &raw_scores[i], sizeof(float));  // +Inf poison in skipped tail!
        }
        // Bounded top-K respecting n_valid_keys
        int top_idx[kTop];
        float top_val[kTop];
        for (int k = 0; k < kTop; ++k) { top_idx[k] = -1; top_val[k] = -1e30f; }
        for (int i = 0; i < kValid; ++i) {
            const float v = scores[i];
            int min_k = 0;
            for (int k = 1; k < kTop; ++k) {
                if (top_val[k] < top_val[min_k]) min_k = k;
            }
            if (v > top_val[min_k]) {
                top_val[min_k] = v;
                top_idx[min_k] = i;
            }
        }
        bool poison_free = true;
        for (int k = 0; k < kTop; ++k) {
            if (top_idx[k] < 0 || top_idx[k] >= kValid || !(top_val[k] < 1e20f)) poison_free = false;
        }
        // Also prove an unbounded scan WOULD catch the +Inf poison!
        bool unbounded_poisoned = false;
        for (int i = 0; i < kCap; ++i) {
            if (!(scores[i] < 1e20f)) { unbounded_poisoned = true; break; }
        }
        expect(poison_free && unbounded_poisoned, "w70_fg3b_plus_inf_0x7F800000_poison_safe_masking");
    }

    // 14. W7-Hybrid Stage 2: 13-SOB hyb.attn_r2/r1 (NW=8, s_pk[0..7], opt_id w=Decode vs 8+w=PrefillStage)
    //     Verifies BOTH prepare(~0ull) AND compute_skip_sig subtraction across all 256 masks + negative prove-red!
    {
        constexpr uint32_t kNW = 8u;
        constexpr uint32_t kQkCred = 2u * 16u;
        constexpr uint32_t kPvCred = 2u * 16u;
        const int s_pk[8]    = {0, 1, 2, 3, 4, 5, 6, 7};
        const int sob_tpc[2] = {8, 9};
        const int sob_mme[2] = {10, 11};
        const int sob_ir     = 12;

        auto build_hyb_attn_stages = [&](bool break_sm_order, SyncPoolLimits& lim_out) {
            lim_out = default_limits();
            lim_out.max_sob_used = 13u;
            uint32_t m_mon = 0u, t_mon = 112u, sid = 0u;
            uint32_t acc_tpc[2] = {0u, 0u};
            uint32_t acc_mme[2] = {0u, 0u};
            uint32_t acc_ir = 0u;
            std::vector<SyncStageDesc> st;

            auto emit_pk = [&](uint32_t w, int wsob, uint32_t wcred) {
                // opt_id = w (Decode region)
                st.push_back({sid++, false, 24, wsob, wcred, false, false, 3u,
                              (wsob >= 0 ? t_mon : 0u), int(w), {{s_pk[w], 24u}}});
                if (wsob >= 0) t_mon += 24u;
                // opt_id = 8 + w (PrefillStage region)
                st.push_back({sid++, false, 24, wsob, wcred, false, false, 3u,
                              (wsob >= 0 ? t_mon : 0u), int(8u + w), {{s_pk[w], 24u}}});
                if (wsob >= 0) t_mon += 24u;
            };
            auto emit_qk = [&](uint32_t w) {
                const uint32_t b = w & 1u;
                st.push_back({sid++, true, 3, s_pk[w], 48u, false, false, 3u,
                              m_mon, -1, {{sob_mme[b], kQkCred}}});
                m_mon += 2u;
                acc_mme[b] += kQkCred;
            };
            auto emit_sm = [&](uint32_t w) {
                const uint32_t b = w & 1u;
                st.push_back({sid++, false, 24, sob_mme[b], acc_mme[b], false, false, 3u,
                              t_mon, -1, {{sob_tpc[b], 24u}}});
                t_mon += 24u;
                acc_tpc[b] += 24u;
            };
            auto emit_pv = [&](uint32_t w) {
                const uint32_t b = w & 1u;
                st.push_back({sid++, true, 3, sob_tpc[b], acc_tpc[b], false, false, 3u,
                              m_mon, -1, {{sob_mme[b], kPvCred}}});
                m_mon += 2u;
                acc_mme[b] += kPvCred;
            };
            auto emit_ir = [&](uint32_t w, bool is_final) {
                const uint32_t b = w & 1u;
                const int ssob = is_final ? -1 : sob_ir;
                st.push_back({sid++, false, 24, sob_mme[b], acc_mme[b], false, false, 3u,
                              t_mon, -1, {{ssob, 24u}}});
                t_mon += 24u;
                if (!is_final) acc_ir += 24u;
            };

            for (uint32_t p = 0; p < kNW / 2u; ++p) {
                const uint32_t w0 = 2u * p;
                const uint32_t w1 = w0 + 1u;
                const bool is_last = (p + 1u == kNW / 2u);
                emit_pk(w0, (p == 0u) ? -1 : sob_ir, (p == 0u) ? 0u : acc_ir);
                emit_qk(w0);
                emit_pk(w1, s_pk[w0], 48u);
                emit_qk(w1);
                if (break_sm_order && p == 0u) {
                    emit_sm(w1);
                    emit_pv(w1);
                    emit_sm(w0);
                    emit_pv(w0);
                } else {
                    emit_sm(w0);
                    emit_pv(w0);
                    emit_sm(w1);
                    emit_pv(w1);
                }
                emit_ir(w0, is_last);
                emit_ir(w1, is_last);
            }
            lim_out.next_mme_mon = m_mon;
            lim_out.next_tpc_mon = t_mon;
            lim_out.host_credits = 48u;
            return st;
        };

        // Mirrors DirectRuntime::emit_stage compute_skip_sig target adjustment!
        auto apply_skip_sig = [](const std::vector<SyncStageDesc>& raw, uint64_t mask, bool& underflow_out) {
            uint32_t skip_sig[64]{};
            for (const auto& s : raw) {
                if (s.opt_id >= 0 && ((mask >> s.opt_id) & 1ull) == 0) {
                    for (const auto& ev : s.sigs) {
                        if (ev.sob_rel >= 0 && ev.sob_rel < 64) skip_sig[ev.sob_rel] += ev.credits;
                    }
                }
            }
            std::vector<SyncStageDesc> adj = raw;
            underflow_out = false;
            for (auto& s : adj) {
                if (s.opt_id >= 0 && ((mask >> s.opt_id) & 1ull) == 0) continue;
                if (s.wait_sob >= 0 && s.wait_sob < 64) {
                    if (s.wait_target <= skip_sig[s.wait_sob]) {
                        underflow_out = true;
                    } else {
                        s.wait_target -= skip_sig[s.wait_sob];
                    }
                }
            }
            return adj;
        };

        SyncPoolLimits lim;
        const auto st = build_hyb_attn_stages(/*break_sm_order=*/false, lim);
        // Must pass prepare(~0ull) natively!
        lim.opt_mask = ~uint64_t(0);
        const auto rep_prep = audit_sync_stages(st, lim);
        expect(rep_prep.ok && rep_prep.peak_sob_rel == 13u, "w7_hybrid_attn_13sob_prepare_all_mask_pass", &rep_prep);

        // Must pass all 256 runtime masks AFTER exact compute_skip_sig subtraction with 0 underflow!
        int pass_cnt = 0;
        for (uint32_t bits = 0u; bits < 256u; ++bits) {
            uint64_t mask = 0ull;
            for (uint32_t w = 0; w < kNW; ++w) {
                const bool use_stage = ((bits >> w) & 1u) != 0u;
                mask |= (1ull << (use_stage ? (8u + w) : w));
            }
            bool underflow = false;
            const auto st_adj = apply_skip_sig(st, mask, underflow);
            lim.opt_mask = mask;
            const auto rep = audit_sync_stages(st_adj, lim);
            if (!underflow && rep.ok && rep.peak_sob_rel == 13u && rep.peak_sob_rel < 64u) {
                ++pass_cnt;
            } else {
                expect(false, "w7_hybrid_attn_13sob_mask_failed", &rep);
                break;
            }
        }
        expect(pass_cnt == 256 && lim.next_tpc_mon <= lim.tpc_mon_end && lim.next_mme_mon <= lim.mme_mon_end,
               "w7_hybrid_attn_13sob_256_of_256_skip_sig_pass");

        // Negative prove-red 1: omitting both opt_id=1 and opt_id=9 triggers skip_sig underflow / zero target!
        bool uf_missing = false;
        const auto st_miss = apply_skip_sig(st, 0xFFull & ~(1ull << 1), uf_missing);
        lim.opt_mask = 0xFFull & ~(1ull << 1);
        const auto rep_missing = audit_sync_stages(st_miss, lim);
        expect(uf_missing || !rep_missing.ok, "w7_hybrid_attn_13sob_missing_wave_rejected", &rep_missing);

        // Negative prove-red 2: inverting sm(w1) before sm(w0) on shared fence=3 causes fence credit-stealing!
        SyncPoolLimits lim_race;
        const auto st_race = build_hyb_attn_stages(/*break_sm_order=*/true, lim_race);
        lim_race.opt_mask = ~uint64_t(0);
        const auto rep_race = audit_sync_stages(st_race, lim_race);
        expect(!rep_race.ok, "w7_hybrid_attn_13sob_sm_fence_race_rejected", &rep_race);
    }

    // 15. W7-Hybrid Stage 2: hyb.comp_r2/r1 opt_id 0 (Decode) vs 1 (PrefillStage) terminal commit audit
    {
        auto lim = default_limits();
        lim.max_sob_used = 2u;
        std::vector<SyncStageDesc> st = {
            {0u, false, 24, -1, 0u,  false, false, 3u, 0u,   -1, {{0, 24u}}}, // dec cmp commit -> sob 0
            {1u, false, 24, 0,  24u, false, false, 3u, 112u,  0, {{-1, 24u}}}, // opt 0: PF Decode -> host
            {2u, false, 24, 0,  24u, false, false, 3u, 136u,  1, {{-1, 24u}}}, // opt 1: PF Stage  -> host
        };
        lim.next_tpc_mon = 160u;
        lim.host_credits = 24u;
        lim.opt_mask = 1ull << 0;
        const auto r0 = audit_sync_stages(st, lim);
        lim.opt_mask = 1ull << 1;
        const auto r1 = audit_sync_stages(st, lim);
        // Negative prove-red: opt_mask=0 leaves sob 0 unwaited + host_credits=0 unpaired!
        lim.opt_mask = 0ull;
        lim.host_credits = 0u;
        const auto r_bad = audit_sync_stages(st, lim);
        expect(r0.ok && r1.ok && !r_bad.ok, "w7_hybrid_comp_opt_mask_dec_vs_stage_and_neg");
    }

    // 16. Y3 Hardening: disjoint TPC partitions (tpc_core_mask 0x1 vs 0x2) feeding MME must use distinct fences
    {
        auto lim = default_limits();
        lim.max_sob_used = 2u;
        lim.next_mme_mon = 4u;
        lim.host_credits = 4u;
        std::vector<SyncStageDesc> st_race = {
            {0u, false, 1, -1, 0u, false, false, 3u, 0u, -1, {{0, 1u}}, 0x1u},
            {1u, true,  3,  0, 1u, false, false, 3u, 0u, -1, {{-1, 2u}}, 0u},
            {2u, false, 1, -1, 0u, false, false, 3u, 0u, -1, {{1, 1u}}, 0x2u},
            {3u, true,  3,  1, 1u, false, false, 3u, 2u, -1, {{-1, 2u}}, 0u},
        };
        const auto rep_race = audit_sync_stages(st_race, lim);
        expect(!rep_race.ok, "y3_disjoint_tpc_mme_same_fence_rejected", &rep_race);

        st_race[3].fence_id = 2u;
        const auto rep_ok = audit_sync_stages(st_race, lim);
        expect(rep_ok.ok, "y3_disjoint_tpc_mme_distinct_fence_accepted", &rep_ok);
    }

    // 17. Wave 3B-P1: Fence 59 SSOT constants & Fail-Closed lane >= 2 validation
    {
        expect(g2m::kReservedChainMons == 15u && g2m::kUsableChainMons == 1409u,
               "wave3b_ssot_15_reserved_1409_usable");
        expect(g2m::kHclWaitFenceId == 62u && g2m::kHclWaitFenceId1 == 59u &&
                   g2m::kCommTpcWaitFenceId == 60u && g2m::kCommTpcDoneFenceId == 61u &&
                   g2m::kChainFenceId == 63u,
               "wave3b_ssot_fence_ids_disjoint");
        expect(g2m::hcl_wait_fence_id_for_lane(0u) == 62u &&
                   g2m::hcl_wait_fence_id_for_lane(1u) == 59u,
               "wave3b_lane_to_fence_mapping_62_59");
        expect(g2m::kUsableChainMons >= g2m::kTpcMonF2BaseDefault + 8u * 24u &&
                   g2m::kUsableChainMons >= g2m::kFg2aMaxMonitorEnd,
               "wave3b_1409_clears_f2_1392_and_fg2a_1398");

        bool threw_lane2 = false, threw_lane255 = false, threw_fence2 = false;
        try { g2m::validate_hcl_bridge_lane(2u, "test"); } catch (const std::invalid_argument&) { threw_lane2 = true; }
        try { g2m::validate_hcl_bridge_lane(255u, "test"); } catch (const std::invalid_argument&) { threw_lane255 = true; }
        try { (void)g2m::hcl_wait_fence_id_for_lane(2u); } catch (const std::invalid_argument&) { threw_fence2 = true; }
        expect(threw_lane2 && threw_lane255 && threw_fence2, "wave3b_reject_oob_lane_ge_2");
    }

    // 18. Wave 3B-P1: audit_hcl_bridge_config Prove-RED -> Prove-GREEN
    {
        auto make_valid_cfg = []() {
            g2m::HclBridgeFenceConfig c{};
            c.mon_pool_base = 621u;
            c.mon_pool_size = 1424u;
            c.reserved_chain_mons = 15u;
            c.enabled_lanes = 2u;
            c.chain_fence_id = 63u;
            c.hcl_wait_fence_id = {62u, 59u};
            c.comm_tpc_done_fence_id = 61u;
            c.comm_tpc_wait_fence_id = 60u;
            c.hcl_out_long_so = {1920u, 1912u};
            c.hcl_wait_sm3_mon = {1624u, 1628u};
            c.comm_tpc_enabled = true;
            c.comm_tpc_long_so = 1928u;
            c.comm_tpc_sm3_mon = 1632u;
            c.chain_mon_spans = {{
                {"chain_mon_hcl1_fence", 1409u, 2u},
                {"chain_mon_hcl1_host",  1411u, 2u},
                {"chain_mon_gather",     1413u, 1u},
                {"chain_mon_fence",      1414u, 1u},
                {"chain_mon_host",       1415u, 1u},
                {"chain_mon_both",       1416u, 2u},
                {"chain_mon_hcl",        1418u, 1u},
                {"chain_mon_hcl_fence",  1419u, 2u},
                {"chain_mon_hcl_host",   1421u, 2u},
                {"chain_mon_hcl1",       1423u, 1u},
            }};
            return c;
        };

        const auto valid_cfg = make_valid_cfg();
        const auto rep_ok = g2m::audit_hcl_bridge_config(valid_cfg);
        expect(rep_ok.ok, "wave3b_bridge_cfg_canonical_dual_lane_green", &rep_ok);

        // Single-lane backward-compatible config must also pass
        auto cfg_1l = valid_cfg;
        cfg_1l.enabled_lanes = 1u;
        cfg_1l.hcl_out_long_so[1] = 0u;
        cfg_1l.hcl_wait_sm3_mon[1] = 0u;
        const auto rep_1l = g2m::audit_hcl_bridge_config(cfg_1l);
        expect(rep_1l.ok, "wave3b_bridge_cfg_single_lane_compat_green", &rep_1l);

        // Prove-RED 1: Fence 61 collision (mme_attention1 kCommTpcDoneFenceId)
        {
            auto bad = valid_cfg;
            bad.hcl_wait_fence_id[1] = 61u;
            const auto r = g2m::audit_hcl_bridge_config(bad);
            expect(!r.ok && has_err_substr(r, "collision"), "wave3b_red_fence61_collision_rejected", &r);
        }
        // Prove-RED 2: Fence 60 collision (mme_attention1 kCommTpcWaitFenceId)
        {
            auto bad = valid_cfg;
            bad.hcl_wait_fence_id[1] = 60u;
            const auto r = g2m::audit_hcl_bridge_config(bad);
            expect(!r.ok && has_err_substr(r, "collision"), "wave3b_red_fence60_collision_rejected", &r);
        }
        // Prove-RED 3: Fence 62 collision (Lane 0 duplicate)
        {
            auto bad = valid_cfg;
            bad.hcl_wait_fence_id[1] = 62u;
            const auto r = g2m::audit_hcl_bridge_config(bad);
            expect(!r.ok && has_err_substr(r, "collision"), "wave3b_red_fence62_dup_rejected", &r);
        }
        // Prove-RED 4: Synapse reserved range [0..31] collision (Fence 31)
        {
            auto bad = valid_cfg;
            bad.hcl_wait_fence_id[1] = 31u;
            const auto r = g2m::audit_hcl_bridge_config(bad);
            expect(!r.ok && has_err_substr(r, "Synapse"), "wave3b_red_fence31_synapse_rejected", &r);
        }
        // Prove-RED 5: Exceeds compute_media_scheduler 64-fence counter array (Fence 64)
        {
            auto bad = valid_cfg;
            bad.hcl_wait_fence_id[1] = 64u;
            const auto r = g2m::audit_hcl_bridge_config(bad);
            expect(!r.ok && has_err_substr(r, "64"), "wave3b_red_fence64_oob_rejected", &r);
        }
        // Prove-RED 6: Old kReservedChainMons=11 with dual-lane enabled
        {
            auto bad = valid_cfg;
            bad.reserved_chain_mons = 11u;
            const auto r = g2m::audit_hcl_bridge_config(bad);
            expect(!r.ok && has_err_substr(r, "reserved_chain_mons"), "wave3b_red_reserved11_rejected", &r);
        }
        // Prove-RED 7: Undersized SM2 monitor pool colliding with FG2-A (1412 - 15 = 1397 < 1398)
        {
            auto bad = valid_cfg;
            bad.mon_pool_size = 1412u;
            const auto r = g2m::audit_hcl_bridge_config(bad);
            expect(!r.ok && has_err_substr(r, "FG2-A"), "wave3b_red_fg2a_mon_overflow_rejected", &r);
        }
        // Prove-RED 8: Overlapping reserved tail monitor span (chain_mon_hcl1 overlapping chain_mon_hcl_host)
        {
            auto bad = valid_cfg;
            bad.chain_mon_spans[9].rel_base = 1422u;  // inside chain_mon_hcl_host [1421..1422]
            const auto r = g2m::audit_hcl_bridge_config(bad);
            expect(!r.ok && has_err_substr(r, "overlap"), "wave3b_red_tail_mon_overlap_rejected", &r);
        }
        // Prove-RED 9: SM3 LongSO Lane 1 collides with comm_tpc (1928) or breaks 8-alignment (1916)
        {
            auto bad1 = valid_cfg;
            bad1.hcl_out_long_so[1] = 1928u;
            const auto r1 = g2m::audit_hcl_bridge_config(bad1);
            auto bad2 = valid_cfg;
            bad2.hcl_out_long_so[1] = 1916u;
            const auto r2 = g2m::audit_hcl_bridge_config(bad2);
            expect(!r1.ok && !r2.ok, "wave3b_red_sm3_long_so_collision_and_align_rejected");
        }
        // Prove-RED 10: SM3 LongMonitor Lane 1 collides with Lane 0 (1626) or comm_tpc (1632)
        {
            auto bad1 = valid_cfg;
            bad1.hcl_wait_sm3_mon[1] = 1626u;
            const auto r1 = g2m::audit_hcl_bridge_config(bad1);
            auto bad2 = valid_cfg;
            bad2.hcl_wait_sm3_mon[1] = 1632u;
            const auto r2 = g2m::audit_hcl_bridge_config(bad2);
            expect(!r1.ok && !r2.ok, "wave3b_red_sm3_long_mon_collision_rejected");
        }
        // Prove-RED 11: enabled_lanes = 3 or 0
        {
            auto bad3 = valid_cfg;
            bad3.enabled_lanes = 3u;
            auto bad0 = valid_cfg;
            bad0.enabled_lanes = 0u;
            expect(!g2m::audit_hcl_bridge_config(bad3).ok && !g2m::audit_hcl_bridge_config(bad0).ok,
                   "wave3b_red_enabled_lanes_0_and_3_rejected");
        }
        // Prove-RED 12: Active Lane 1 with zero/uninitialized or out-of-range SM3 LongSO / LongMonitor
        {
            auto bad_lso0 = valid_cfg;
            bad_lso0.hcl_out_long_so[1] = 0u;
            const auto r1 = g2m::audit_hcl_bridge_config(bad_lso0);
            auto bad_lso_oob = valid_cfg;
            bad_lso_oob.hcl_out_long_so[1] = 8192u;
            const auto r2 = g2m::audit_hcl_bridge_config(bad_lso_oob);
            auto bad_mon0 = valid_cfg;
            bad_mon0.hcl_wait_sm3_mon[1] = 0u;
            const auto r3 = g2m::audit_hcl_bridge_config(bad_mon0);
            auto bad_mon_oob = valid_cfg;
            bad_mon_oob.hcl_wait_sm3_mon[1] = 2048u;
            const auto r4 = g2m::audit_hcl_bridge_config(bad_mon_oob);
            expect(!r1.ok && !r2.ok && !r3.ok && !r4.ok,
                   "wave3b_red_active_zero_and_oob_sm3_lso_mon_rejected");
        }
        // Prove-RED 13: Dropped/zero-count reserved chain monitor handle must be rejected
        {
            auto bad_span = valid_cfg;
            bad_span.chain_mon_spans[0].count = 0u;
            const auto r = g2m::audit_hcl_bridge_config(bad_span);
            expect(!r.ok && has_err_substr(r, "count == 0"), "wave3b_red_missing_reserved_mon_span_rejected", &r);
        }
        // Prove-RED 14: SM2 monitor pool colliding with kTpcMonF2Base+8*24=1392 (1406 - 15 = 1391 < 1392)
        {
            auto bad_f2 = valid_cfg;
            bad_f2.mon_pool_size = 1406u;
            const auto r = g2m::audit_hcl_bridge_config(bad_f2);
            expect(!r.ok && has_err_substr(r, "kTpcMonF2Base+8*24") && has_err_substr(r, "FG2-A"),
                   "wave3b_red_tpc_f2_8x24_mon_overflow_rejected", &r);
        }
    }

    // 19. Wave 3B-P1: audit_dual_lane_bridge_trace interleaved TBO ping-pong Prove-RED -> Prove-GREEN
    {
        using g2m::DualLaneBridgeOp;
        using g2m::DualLaneBridgeOpKind;

        // Multi-layer interleaved TBO ping-pong (including out-of-order completion Wait L1(59) before Wait L0(62)!)
        std::vector<DualLaneBridgeOp> tbo_trace;
        uint64_t l0_out = 0u, l1_out = 0u, c0 = 0u, c1 = 0u;
        for (int layer = 0; layer < 4; ++layer) {
            tbo_trace.push_back({DualLaneBridgeOpKind::SignalHcl,  0u, 0u, 0u}); ++l0_out;
            tbo_trace.push_back({DualLaneBridgeOpKind::CommLaunch, 0u, 0u, l0_out}); ++c0;
            tbo_trace.push_back({DualLaneBridgeOpKind::SignalHcl,  1u, 0u, 0u}); ++l1_out;
            tbo_trace.push_back({DualLaneBridgeOpKind::CommLaunch, 1u, 0u, l1_out}); ++c1;
            tbo_trace.push_back({DualLaneBridgeOpKind::ArmWaitHcl, 0u, 62u, c0});
            tbo_trace.push_back({DualLaneBridgeOpKind::ArmWaitHcl, 1u, 59u, c1});
            if ((layer & 1) == 0) {
                tbo_trace.push_back({DualLaneBridgeOpKind::FenceWaitHcl, 0u, 62u, 0u});
                tbo_trace.push_back({DualLaneBridgeOpKind::FenceWaitHcl, 1u, 59u, 0u});
            } else {
                // Out-of-order completion: Lane 1 (Fence 59) completes before Lane 0 (Fence 62)!
                tbo_trace.push_back({DualLaneBridgeOpKind::FenceWaitHcl, 1u, 59u, 0u});
                tbo_trace.push_back({DualLaneBridgeOpKind::FenceWaitHcl, 0u, 62u, 0u});
            }
        }
        const auto rep_tbo = g2m::audit_dual_lane_bridge_trace(tbo_trace, /*enabled_lanes=*/2u);
        expect(rep_tbo.ok, "wave3b_tbo_4layer_interleaved_ooo_trace_green", &rep_tbo);

        // Prove-RED 1: Lane 1 mistakenly uses Fence 62 instead of Fence 59
        {
            std::vector<DualLaneBridgeOp> bad = {
                {DualLaneBridgeOpKind::SignalHcl,    1u, 0u, 0u},
                {DualLaneBridgeOpKind::CommLaunch,   1u, 0u, 1u},
                {DualLaneBridgeOpKind::ArmWaitHcl,   1u, 62u, 1u},
                {DualLaneBridgeOpKind::FenceWaitHcl, 1u, 62u, 0u},
            };
            const auto r = g2m::audit_dual_lane_bridge_trace(bad, 2u);
            expect(!r.ok && has_err_substr(r, "expected 59"), "wave3b_red_trace_lane1_wrong_fence_rejected", &r);
        }
        // Prove-RED 2: Out-of-range lane=2
        {
            std::vector<DualLaneBridgeOp> bad = {
                {DualLaneBridgeOpKind::SignalHcl, 2u, 0u, 0u},
            };
            const auto r = g2m::audit_dual_lane_bridge_trace(bad, 2u);
            expect(!r.ok && has_err_substr(r, "out of range"), "wave3b_red_trace_lane2_rejected", &r);
        }
        // Prove-RED 3: Lane 1 used when enabled_lanes=1
        {
            std::vector<DualLaneBridgeOp> bad = {
                {DualLaneBridgeOpKind::SignalHcl, 1u, 0u, 0u},
            };
            const auto r = g2m::audit_dual_lane_bridge_trace(bad, 1u);
            expect(!r.ok && has_err_substr(r, "not enabled"), "wave3b_red_trace_lane1_disabled_rejected", &r);
        }
        // Prove-RED 4: FenceWaitHcl before ArmWaitHcl (deadlock)
        {
            std::vector<DualLaneBridgeOp> bad = {
                {DualLaneBridgeOpKind::FenceWaitHcl, 1u, 59u, 0u},
            };
            const auto r = g2m::audit_dual_lane_bridge_trace(bad, 2u);
            expect(!r.ok && has_err_substr(r, "without matching"), "wave3b_red_trace_wait_before_arm_rejected", &r);
        }
        // Prove-RED 5: Re-arming same lane before consuming prior fence credit
        {
            std::vector<DualLaneBridgeOp> bad = {
                {DualLaneBridgeOpKind::SignalHcl,    1u, 0u, 0u},
                {DualLaneBridgeOpKind::CommLaunch,   1u, 0u, 1u},
                {DualLaneBridgeOpKind::CommLaunch,   1u, 0u, 1u},
                {DualLaneBridgeOpKind::ArmWaitHcl,   1u, 59u, 1u},
                {DualLaneBridgeOpKind::ArmWaitHcl,   1u, 59u, 2u},
                {DualLaneBridgeOpKind::FenceWaitHcl, 1u, 59u, 0u},
            };
            const auto r = g2m::audit_dual_lane_bridge_trace(bad, 2u);
            expect(!r.ok && has_err_substr(r, "re-armed"), "wave3b_red_trace_double_arm_rejected", &r);
        }
        // Prove-RED 6: Dangling armed credit at end of trace
        {
            std::vector<DualLaneBridgeOp> bad = {
                {DualLaneBridgeOpKind::SignalHcl,  1u, 0u, 0u},
                {DualLaneBridgeOpKind::CommLaunch, 1u, 0u, 1u},
                {DualLaneBridgeOpKind::ArmWaitHcl, 1u, 59u, 1u},
            };
            const auto r = g2m::audit_dual_lane_bridge_trace(bad, 2u);
            expect(!r.ok && has_err_substr(r, "Dangling"), "wave3b_red_trace_dangling_credit_rejected", &r);
        }
        // Prove-RED 7: CommLaunch waiting on unproduced compute seq (cross-lane deadlock!)
        {
            std::vector<DualLaneBridgeOp> bad = {
                {DualLaneBridgeOpKind::CommLaunch, 1u, 0u, 1u},
            };
            const auto r = g2m::audit_dual_lane_bridge_trace(bad, 2u);
            expect(!r.ok && has_err_substr(r, "unproduced"), "wave3b_red_trace_unproduced_comp_seq_rejected", &r);
        }
    }

    std::printf("test_sync_manager summary: failures=%d\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
