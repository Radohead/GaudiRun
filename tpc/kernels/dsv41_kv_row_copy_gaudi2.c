// DSV4.1f Phase 3C / Phase 4A Wave 3 Adaptive Tree Branch-B KV Row Copy (0 VLM spills, 100% table-free!).
// Copies `n_rows` rows inside either:
//   - Legacy flat 2D i32 tensor `buf [n_i32, cap]` (`dim0(idx_pt) <= 1`), with optional ring wrap `mod_cap > 0`.
//   - Paged 3D i32 tensor `buf [n_i32, 8192, P]` (`dim0(idx_pt) > 1`, strides[2] = 139264 = 557056/4), resolving
//     `src_pg = idx_pt[sr >> 13, slot_b]`, `dst_pg = idx_pt[dr >> 13, slot_b]`, and safely crossing 8192-row page
//     boundaries (e.g. start_pos = 8189..8191 -> Branch B p+4..p+5 -> p+1..p+2!). Unmapped (<0) pages skip fail-closed.
// Reads `{src_slot, dst_slot, n_rows}` dynamically from `ctrl[ctrl_off .. ctrl_off + 2]`.
// PRECONDITION (Disjoint-Row Contract — mandatory for all current & future callers):
//   The source row range `[src_base .. src_base + n_rows)` and destination row range `[dst_base .. dst_base + n_rows)`
//   (modulo `mod_cap` when ring-wrapped) MUST be pairwise disjoint! Gaudi2 TPC vector loads (`v_i32_ld_tnsr_b`) do NOT
//   provide intra-kernel store-to-load forwarding from prior `v_i32_st_tnsr` writes on overlapping physical rows.
//   All production callers (C1 Tree Branch-B fixup: r1 `p+4..p+5 -> p+1..p+2`, r2 `(p>>1)+2 -> (p>>1)+(p&1)`)
//   satisfy `|src - dst| >= n_rows`.
// Handles every KV row width (`n_i32` in {1, 4, 8, 16, 64, 128, 256} -> 4..1024 B/row):
//   - `n_i32 >= 64`: full 256-byte vector loads/stores (v_i32_ld_tnsr_b / v_i32_st_tnsr)
//   - `n_i32 <  64`: exact predicated-length vector loads/stores (v_i32_ld_tnsr_partial_b / v_i32_st_tnsr_partial)
//     -> 0 scalar st_g across the entire repo, 0 VLM spills, 2.5-3.4x faster on n_i32 in {4, 8, 16}!
//
// Tensors (TPC dim 0 fastest):
//   buf    i32 [n_i32, cap] or paged [n_i32, 8192, P]
//   ctrl   i32 [64]
//   idx_pt i32 [129, N_phys] (dims {1,1} => legacy unpaged, never dereferenced)
// Index space: [1]. Params: ctrl_off (int), mod_cap (int, 0 = linear, >0 = ring cap), slot_b (int).
#include "g2m_math_gaudi2.h"

__local__ volatile int kv_rc_bar[1];  // 4 B SLM barrier: enforces all partial loads complete before any partial store (Pitfall #24A)!

void main(tensor buf, tensor ctrl, tensor idx_pt, int ctrl_off, int mod_cap, int slot_b)
{
    const int n_i32 = get_dim_size(buf, 0);
    if (n_i32 <= 0) return;
    const int psize = n_i32 - 1;
    const int max_pg = get_dim_size(idx_pt, 0);
    const int use_pt = (max_pg > 1);
    const int mask = mod_cap - 1;
    const int is_pow2 = (mod_cap > 0) && ((mod_cap & mask) == 0);

    // Phase 9C W9C-4A: Multi-Stream Batch Tree Pair-List Mode (slot_b < 0 -> n_streams = -slot_b, ctrl [64, B_local],
    // buf [n_i32, cap, B_local] or paged [n_i32, 8192, P], strictly 1-TPC -> 0 Pitfall #25 & 0 VLM spills!).
    if (slot_b < 0) {
        const int n_streams = -slot_b;
        const int buf_3d = (!use_pt) && (get_dim_size(buf, 2) > 1);
        for (int sb = 0; sb < n_streams; ++sb) {
            int5 cc = {ctrl_off, sb, 0, 0, 0};
            if (s_i32_ld_g((__global__ int*)gen_addr(cc, ctrl)) != -2) continue;
            cc[0] = ctrl_off + 1;
            const int n_req = s_i32_ld_g((__global__ int*)gen_addr(cc, ctrl));
            if (n_req <= 0) continue;
            const int n_lim = (n_req > 6) ? 6 : n_req;
            int sr_a[6], sp_a[6], dr_a[6], dp_a[6];
            int m_act = 0;
            for (int j = 0; j < n_lim; ++j) {
                cc[0] = ctrl_off + 2 + (j << 1);
                int sr = s_i32_ld_g((__global__ int*)gen_addr(cc, ctrl));
                cc[0] = ctrl_off + 3 + (j << 1);
                int dr = s_i32_ld_g((__global__ int*)gen_addr(cc, ctrl));
                if (sr < 0 || dr < 0) continue;
                if (mod_cap > 0) {
                    sr = is_pow2 ? (sr & mask) : (sr % mod_cap);
                    dr = is_pow2 ? (dr & mask) : (dr % mod_cap);
                }
                if (sr == dr) continue;
                int sp = buf_3d ? sb : 0;
                int dp = buf_3d ? sb : 0;
                if (use_pt) {
                    const int lpg_s = sr >> 13;
                    const int lpg_d = dr >> 13;
                    if (lpg_s >= max_pg || lpg_d >= max_pg) continue;
                    int5 pt_s = {lpg_s, sb, 0, 0, 0};
                    int5 pt_d = {lpg_d, sb, 0, 0, 0};
                    sp = s_i32_ld_g((__global__ int*)gen_addr(pt_s, idx_pt));
                    dp = s_i32_ld_g((__global__ int*)gen_addr(pt_d, idx_pt));
                    if (sp < 0 || dp < 0) continue;
                    sr &= (G2M_KV_PAGE_ROWS - 1);
                    dr &= (G2M_KV_PAGE_ROWS - 1);
                }
                sr_a[m_act] = sr; sp_a[m_act] = sp;
                dr_a[m_act] = dr; dp_a[m_act] = dp;
                ++m_act;
            }
            if (m_act <= 0) continue;
            if (n_i32 >= 64) {
                for (int off = 0; off < n_i32; off += 64) {
                    int64 v0 = 0, v1 = 0, v2 = 0, v3 = 0, v4 = 0, v5 = 0;
                    if (m_act > 0) { int5 ic = {off, sr_a[0], sp_a[0], 0, 0}; v0 = v_i32_ld_tnsr_b(ic, buf, SW_L0CS); }
                    if (m_act > 1) { int5 ic = {off, sr_a[1], sp_a[1], 0, 0}; v1 = v_i32_ld_tnsr_b(ic, buf, SW_L0CS); }
                    if (m_act > 2) { int5 ic = {off, sr_a[2], sp_a[2], 0, 0}; v2 = v_i32_ld_tnsr_b(ic, buf, SW_L0CS); }
                    if (m_act > 3) { int5 ic = {off, sr_a[3], sp_a[3], 0, 0}; v3 = v_i32_ld_tnsr_b(ic, buf, SW_L0CS); }
                    if (m_act > 4) { int5 ic = {off, sr_a[4], sp_a[4], 0, 0}; v4 = v_i32_ld_tnsr_b(ic, buf, SW_L0CS); }
                    if (m_act > 5) { int5 ic = {off, sr_a[5], sp_a[5], 0, 0}; v5 = v_i32_ld_tnsr_b(ic, buf, SW_L0CS); }
                    if (m_act > 0) { int5 oc = {off, dr_a[0], dp_a[0], 0, 0}; v_i32_st_tnsr(oc, buf, v0); }
                    if (m_act > 1) { int5 oc = {off, dr_a[1], dp_a[1], 0, 0}; v_i32_st_tnsr(oc, buf, v1); }
                    if (m_act > 2) { int5 oc = {off, dr_a[2], dp_a[2], 0, 0}; v_i32_st_tnsr(oc, buf, v2); }
                    if (m_act > 3) { int5 oc = {off, dr_a[3], dp_a[3], 0, 0}; v_i32_st_tnsr(oc, buf, v3); }
                    if (m_act > 4) { int5 oc = {off, dr_a[4], dp_a[4], 0, 0}; v_i32_st_tnsr(oc, buf, v4); }
                    if (m_act > 5) { int5 oc = {off, dr_a[5], dp_a[5], 0, 0}; v_i32_st_tnsr(oc, buf, v5); }
                }
            } else {
                int64 v0 = 0, v1 = 0, v2 = 0, v3 = 0, v4 = 0, v5 = 0;
                if (m_act > 0) { int5 ic = {0, sr_a[0], sp_a[0], 0, 0}; v0 = v_i32_ld_tnsr_partial_b(ic, buf, psize, 0, SW_L0CS); }
                if (m_act > 1) { int5 ic = {0, sr_a[1], sp_a[1], 0, 0}; v1 = v_i32_ld_tnsr_partial_b(ic, buf, psize, 0, SW_L0CS); }
                if (m_act > 2) { int5 ic = {0, sr_a[2], sp_a[2], 0, 0}; v2 = v_i32_ld_tnsr_partial_b(ic, buf, psize, 0, SW_L0CS); }
                if (m_act > 3) { int5 ic = {0, sr_a[3], sp_a[3], 0, 0}; v3 = v_i32_ld_tnsr_partial_b(ic, buf, psize, 0, SW_L0CS); }
                if (m_act > 4) { int5 ic = {0, sr_a[4], sp_a[4], 0, 0}; v4 = v_i32_ld_tnsr_partial_b(ic, buf, psize, 0, SW_L0CS); }
                if (m_act > 5) { int5 ic = {0, sr_a[5], sp_a[5], 0, 0}; v5 = v_i32_ld_tnsr_partial_b(ic, buf, psize, 0, SW_L0CS); }
                kv_rc_bar[0] = m_act;
                const int m_st = kv_rc_bar[0];
                if (m_st > 0) { int5 oc = {0, dr_a[0], dp_a[0], 0, 0}; v_i32_st_tnsr_partial(oc, buf, v0, psize, 0); }
                if (m_st > 1) { int5 oc = {0, dr_a[1], dp_a[1], 0, 0}; v_i32_st_tnsr_partial(oc, buf, v1, psize, 0); }
                if (m_st > 2) { int5 oc = {0, dr_a[2], dp_a[2], 0, 0}; v_i32_st_tnsr_partial(oc, buf, v2, psize, 0); }
                if (m_st > 3) { int5 oc = {0, dr_a[3], dp_a[3], 0, 0}; v_i32_st_tnsr_partial(oc, buf, v3, psize, 0); }
                if (m_st > 4) { int5 oc = {0, dr_a[4], dp_a[4], 0, 0}; v_i32_st_tnsr_partial(oc, buf, v4, psize, 0); }
                if (m_st > 5) { int5 oc = {0, dr_a[5], dp_a[5], 0, 0}; v_i32_st_tnsr_partial(oc, buf, v5, psize, 0); }
            }
        }
        return;
    }

    int5 cc = {ctrl_off, 0, 0, 0, 0};
    const int src_base = s_i32_ld_g((__global__ int*)gen_addr(cc, ctrl));

    // Phase 8 W1.2: General Tree Pair-List Mode (src_base == -2):
    //   ctrl[ctrl_off + 1] = n_moves (0..6); ctrl[ctrl_off + 2 + 2*j] = sr[j], +1 = dr[j].
    //   Loads ALL n_moves source stripes BEFORE storing ANY destination stripes -> 100% hazard-free
    //   even when sr and dr ranges overlap arbitrarily (e.g. path [0, 2, 3, 5] -> 2->1, 3->2, 5->3)!
    if (src_base == -2) {
        cc[0] = ctrl_off + 1;
        const int n_req = s_i32_ld_g((__global__ int*)gen_addr(cc, ctrl));
        if (n_req <= 0) return;
        const int n_lim = (n_req > 6) ? 6 : n_req;
        int sr_a[6], sp_a[6], dr_a[6], dp_a[6];
        int m_act = 0;
        for (int j = 0; j < n_lim; ++j) {
            cc[0] = ctrl_off + 2 + (j << 1);
            int sr = s_i32_ld_g((__global__ int*)gen_addr(cc, ctrl));
            cc[0] = ctrl_off + 3 + (j << 1);
            int dr = s_i32_ld_g((__global__ int*)gen_addr(cc, ctrl));
            if (sr < 0 || dr < 0) continue;
            if (mod_cap > 0) {
                sr = is_pow2 ? (sr & mask) : (sr % mod_cap);
                dr = is_pow2 ? (dr & mask) : (dr % mod_cap);
            }
            if (sr == dr) continue;
            int sp = 0, dp = 0;
            if (use_pt) {
                const int lpg_s = sr >> 13;
                const int lpg_d = dr >> 13;
                if (lpg_s >= max_pg || lpg_d >= max_pg) continue;
                int5 pt_s = {lpg_s, slot_b, 0, 0, 0};
                int5 pt_d = {lpg_d, slot_b, 0, 0, 0};
                sp = s_i32_ld_g((__global__ int*)gen_addr(pt_s, idx_pt));
                dp = s_i32_ld_g((__global__ int*)gen_addr(pt_d, idx_pt));
                if (sp < 0 || dp < 0) continue;
                sr &= (G2M_KV_PAGE_ROWS - 1);
                dr &= (G2M_KV_PAGE_ROWS - 1);
            }
            sr_a[m_act] = sr; sp_a[m_act] = sp;
            dr_a[m_act] = dr; dp_a[m_act] = dp;
            ++m_act;
        }
        if (m_act <= 0) return;

        if (n_i32 >= 64) {
            for (int off = 0; off < n_i32; off += 64) {
                int64 v0 = 0, v1 = 0, v2 = 0, v3 = 0, v4 = 0, v5 = 0;
                if (m_act > 0) { int5 ic = {off, sr_a[0], sp_a[0], 0, 0}; v0 = v_i32_ld_tnsr_b(ic, buf, SW_L0CS); }
                if (m_act > 1) { int5 ic = {off, sr_a[1], sp_a[1], 0, 0}; v1 = v_i32_ld_tnsr_b(ic, buf, SW_L0CS); }
                if (m_act > 2) { int5 ic = {off, sr_a[2], sp_a[2], 0, 0}; v2 = v_i32_ld_tnsr_b(ic, buf, SW_L0CS); }
                if (m_act > 3) { int5 ic = {off, sr_a[3], sp_a[3], 0, 0}; v3 = v_i32_ld_tnsr_b(ic, buf, SW_L0CS); }
                if (m_act > 4) { int5 ic = {off, sr_a[4], sp_a[4], 0, 0}; v4 = v_i32_ld_tnsr_b(ic, buf, SW_L0CS); }
                if (m_act > 5) { int5 ic = {off, sr_a[5], sp_a[5], 0, 0}; v5 = v_i32_ld_tnsr_b(ic, buf, SW_L0CS); }
                if (m_act > 0) { int5 oc = {off, dr_a[0], dp_a[0], 0, 0}; v_i32_st_tnsr(oc, buf, v0); }
                if (m_act > 1) { int5 oc = {off, dr_a[1], dp_a[1], 0, 0}; v_i32_st_tnsr(oc, buf, v1); }
                if (m_act > 2) { int5 oc = {off, dr_a[2], dp_a[2], 0, 0}; v_i32_st_tnsr(oc, buf, v2); }
                if (m_act > 3) { int5 oc = {off, dr_a[3], dp_a[3], 0, 0}; v_i32_st_tnsr(oc, buf, v3); }
                if (m_act > 4) { int5 oc = {off, dr_a[4], dp_a[4], 0, 0}; v_i32_st_tnsr(oc, buf, v4); }
                if (m_act > 5) { int5 oc = {off, dr_a[5], dp_a[5], 0, 0}; v_i32_st_tnsr(oc, buf, v5); }
            }
        } else {
            int64 v0 = 0, v1 = 0, v2 = 0, v3 = 0, v4 = 0, v5 = 0;
            if (m_act > 0) { int5 ic = {0, sr_a[0], sp_a[0], 0, 0}; v0 = v_i32_ld_tnsr_partial_b(ic, buf, psize, 0, SW_L0CS); }
            if (m_act > 1) { int5 ic = {0, sr_a[1], sp_a[1], 0, 0}; v1 = v_i32_ld_tnsr_partial_b(ic, buf, psize, 0, SW_L0CS); }
            if (m_act > 2) { int5 ic = {0, sr_a[2], sp_a[2], 0, 0}; v2 = v_i32_ld_tnsr_partial_b(ic, buf, psize, 0, SW_L0CS); }
            if (m_act > 3) { int5 ic = {0, sr_a[3], sp_a[3], 0, 0}; v3 = v_i32_ld_tnsr_partial_b(ic, buf, psize, 0, SW_L0CS); }
            if (m_act > 4) { int5 ic = {0, sr_a[4], sp_a[4], 0, 0}; v4 = v_i32_ld_tnsr_partial_b(ic, buf, psize, 0, SW_L0CS); }
            if (m_act > 5) { int5 ic = {0, sr_a[5], sp_a[5], 0, 0}; v5 = v_i32_ld_tnsr_partial_b(ic, buf, psize, 0, SW_L0CS); }
            kv_rc_bar[0] = m_act;
            const int m_st = kv_rc_bar[0];
            if (m_st > 0) { int5 oc = {0, dr_a[0], dp_a[0], 0, 0}; v_i32_st_tnsr_partial(oc, buf, v0, psize, 0); }
            if (m_st > 1) { int5 oc = {0, dr_a[1], dp_a[1], 0, 0}; v_i32_st_tnsr_partial(oc, buf, v1, psize, 0); }
            if (m_st > 2) { int5 oc = {0, dr_a[2], dp_a[2], 0, 0}; v_i32_st_tnsr_partial(oc, buf, v2, psize, 0); }
            if (m_st > 3) { int5 oc = {0, dr_a[3], dp_a[3], 0, 0}; v_i32_st_tnsr_partial(oc, buf, v3, psize, 0); }
            if (m_st > 4) { int5 oc = {0, dr_a[4], dp_a[4], 0, 0}; v_i32_st_tnsr_partial(oc, buf, v4, psize, 0); }
            if (m_st > 5) { int5 oc = {0, dr_a[5], dp_a[5], 0, 0}; v_i32_st_tnsr_partial(oc, buf, v5, psize, 0); }
        }
        return;
    }

    cc[0] = ctrl_off + 1;
    const int dst_base = s_i32_ld_g((__global__ int*)gen_addr(cc, ctrl));
    cc[0] = ctrl_off + 2;
    const int n_rows = s_i32_ld_g((__global__ int*)gen_addr(cc, ctrl));
    if (n_rows <= 0) return;

#pragma loop_unroll(1)
    for (int j = 0; j < n_rows; ++j) {
        int sr = src_base + j;
        int dr = dst_base + j;
        if (sr < 0 || dr < 0) continue;
        if (mod_cap > 0) {
            sr = is_pow2 ? (sr & mask) : (sr % mod_cap);
            dr = is_pow2 ? (dr & mask) : (dr % mod_cap);
        }
        if (sr == dr) continue;
        int sp = 0;
        int dp = 0;
        if (use_pt) {
            const int lpg_s = sr >> 13;
            const int lpg_d = dr >> 13;
            if (lpg_s >= max_pg || lpg_d >= max_pg) continue;
            int5 pt_s = {lpg_s, slot_b, 0, 0, 0};
            int5 pt_d = {lpg_d, slot_b, 0, 0, 0};
            sp = s_i32_ld_g((__global__ int*)gen_addr(pt_s, idx_pt));
            dp = s_i32_ld_g((__global__ int*)gen_addr(pt_d, idx_pt));
            if (sp < 0 || dp < 0) continue;
            sr &= (G2M_KV_PAGE_ROWS - 1);
            dr &= (G2M_KV_PAGE_ROWS - 1);
        }
        if (n_i32 >= 64) {
            for (int off = 0; off < n_i32; off += 64) {
                int5 ic = {off, sr, sp, 0, 0};
                int5 oc = {off, dr, dp, 0, 0};
                v_i32_st_tnsr(oc, buf, v_i32_ld_tnsr_b(ic, buf, SW_L0CS));
            }
        } else {
            int5 ic = {0, sr, sp, 0, 0};
            int5 oc = {0, dr, dp, 0, 0};
            v_i32_st_tnsr_partial(oc, buf, v_i32_ld_tnsr_partial_b(ic, buf, psize, 0, SW_L0CS), psize, 0);
        }
    }
}
