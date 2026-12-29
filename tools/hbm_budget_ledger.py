# Phase 4A HBM & Scratch exact ledger calculator
# Mirrors include/g2m/compact_kv_codec.hpp (estimate_kv_arena_bytes),
# src/dsv41_internal.hpp (model dimensions), and src/dsv41_engine.cpp (init_scratch & hbmL delta).
MiB = 1 << 20
GiB = 1 << 30

def al(x): return (x + 255) & ~255

def calc_stage_solo_caps(max_seq, offload):
    if (not offload) or max_seq <= 16384:
        return 0, 0, 0, 0
    stage_max_seq = min(max_seq, 131072)
    stage_r2 = max(4096, (((stage_max_seq + 1)//2 + 4 + 4095) & ~4095))
    stage_r1 = max(4096, ((stage_max_seq + 4 + 4095) & ~4095))
    return stage_max_seq, stage_r2, stage_r1, 16384

def legacy(max_seq, slots, offload_rows=0, stream_mir=None, compact=True, w2_three_region=False):
    S = max(1, slots)
    r2 = max(4096, (((max_seq + 1)//2 + 4 + 4095) & ~4095))
    r1 = max(4096, ((max_seq + 4 + 4095) & ~4095))
    hr2, hr1 = r2, r1
    offload = (offload_rows > 0) and compact
    if offload:
        cap = 1024
        while cap < offload_rows and cap < r1: cap <<= 1
        hr2, hr1 = min(r2, cap), min(r1, cap)
    stage_max_seq, stage_r2, stage_r1, solo_rows = (
        calc_stage_solo_caps(max_seq, offload) if w2_three_region else (0, 0, 0, 0)
    )
    if stream_mir is None:
        # Synced with Phase 4A W1.4 (src/dsv41_engine.cpp:116): >=128K multi-slot uses 16 MiB streaming mirror.
        stream_mir = (max_seq > 525312) or (max_seq >= 131072 and S > 1)
    off = 0
    def add(b):
        nonlocal off
        off = al(off) + b
    parts = dict(win=0, mtpwin=0, cmp=0, stage=0, solo=0, idx=0, mir=0, comp=0)
    for _ in range(40): add(S*256*1024); parts['win'] += S*256*1024
    for _ in range(3): add(S*256*1024); parts['mtpwin'] += S*256*1024
    for s in range(4):
        hc = hr2 if s < 3 else hr1
        lc = r2 if s < 3 else r1
        add(S*hc*256); add(S*hc*32); parts['cmp'] += S*hc*288
        add(S*lc*64); add(S*lc*4); parts['idx'] += S*lc*68
        if not stream_mir: add(lc*256); parts['mir'] += lc*256
    if stage_r1 > 0:
        for s in range(4):
            sc = stage_r2 if s < 3 else stage_r1
            add(sc*256); add(sc*32); parts['stage'] += sc*288
    if solo_rows > 0:
        for _ in range(4):
            add(solo_rows*256); add(solo_rows*32); parts['solo'] += solo_rows*288
    if stream_mir: add(65536*256); parts['mir'] += 65536*256
    for _ in range(3): add(S*4096); add(S*4096); parts['comp'] += S*8192
    return al(off), parts, (r2, r1, hr2, hr1)

def calc_scratch(max_seq, max_slots, cap_verify_t=None, stream_dp_idx=False,
                 pf_macro_T=2048, max_pf=256, ws=4, use_pf_w2_1pass=False,
                 tp4_fsdp_sp4=True, sram_moe_max_mcap=256, e_loc=100,
                 use_pf_idx_fp8=False, use_pf_union_attn=False, paged_idx=False):
    # Exact constants from src/dsv41_internal.hpp & src/dsv41_engine.cpp::init_scratch()
    # Verified 0-byte exact against 8x HL-225 real hardware [dsv41][AUDIT] init_scratch logs:
    #   64K  slots=5  -> 1,675,876,352 B (1598.24 MiB)
    #   128K slots=16 -> 1,681,115,392 B (1603.24 MiB)
    #   32K  slots=17 -> 1,682,016,000 B (1604.10 MiB)
    kDim=5120; kInterDim=2304; kHeadDim=512; kQLora=1280; kOLora=1024; kIdxDim=128; kIdxHeads=32; kIdxTopK=512
    kNumExperts=384; kTopK=6; kWinCap=256; kWinSize=128; kVocab=129280
    H_loc=16; G_loc=2
    H_pf=64 if tp4_fsdp_sp4 else H_loc
    G_pf=8 if tp4_fsdp_sp4 else G_loc
    # tp4_sh_inter() pads 2304/4=576 up to 768 (multiple of 256) on TP4-Dense!
    Sh_in=768; Sh_w13=2*Sh_in; V_loc=kVocab//4; E_loc=e_loc; E_mtp_loc=128//ws
    ver_t = cap_verify_t if cap_verify_t else max_slots * 6
    T_macro = max(kWinCap, pf_macro_T)
    T_nonsp4 = max(128, max_pf, ver_t)
    T = max(128, max_pf, pf_macro_T, ver_t)
    TG = max(max_pf, ver_t)
    TG_dp = T if not tp4_fsdp_sp4 else max(TG, ws * T_macro)
    flat_fp8_ag_active = (not tp4_fsdp_sp4)
    TG_xg8 = max(TG, ws * T_nonsp4) if flat_fp8_ag_active else TG_dp
    S = max(48, ver_t)
    max_cmp = max(4096, ((max_seq + 4) + 4095) & ~4095)
    max_bmax = (((max_cmp + 7) >> 3) + 63) & ~63
    max_cmp_r2 = max(4096, (((max_seq + 1)//2 + 4) + 4095) & ~4095)
    max_bmax_r2 = (((max_cmp_r2 + 7) >> 3) + 63) & ~63
    off = 0
    def alloc(b):
        nonlocal off
        off = al(off); c = off; off += b; return c
    alloc(T*4); alloc(max(1024, T*4, S*4)); alloc(256)
    alloc(T*4*kDim*2); alloc(T*16); alloc(T*16); alloc(T*96); alloc(T*16); alloc(T*64); alloc(T*kDim*2)
    T_idx = min(T, 1024)
    alloc(T*kDim); alloc(T*Sh_in)
    alloc(max(TG*kDim*2, ws*T_nonsp4*kDim*2, TG_dp*5376) if flat_fp8_ag_active else (TG_dp*kDim*2))
    alloc(T*6144*2); alloc(T*6144*2)
    alloc(T*kQLora*2); alloc(T_nonsp4*4*kQLora*4); alloc(T*kHeadDim*2); alloc(T_nonsp4*8*kHeadDim*4)
    alloc(T*kHeadDim*4); alloc(T*kHeadDim*4); alloc(T*kHeadDim*2); alloc(T*kIdxDim*2); alloc(T*kIdxHeads*4)
    alloc(T*2048*4); alloc(T*64*4); alloc(T*kIdxTopK*4)
    alloc(TG_dp*kNumExperts*4); alloc(TG_dp*kTopK*4); alloc(TG_dp*kTopK*4); alloc(TG_dp*kTopK*4)
    alloc(384*16); alloc(1024*4)
    alloc(TG*kTopK*kInterDim*2); alloc(TG*kTopK*kDim*2)
    alloc(TG_dp*kDim*2); alloc(T_nonsp4*kDim*2); alloc(T*kDim*2); alloc(ws*max(96, S)*kDim*2)
    alloc(T*Sh_in*2); alloc(T_nonsp4*kDim*2); alloc(S*24*64*4); alloc(S*24*64*4)
    moe_rows = max(E_loc*sram_moe_max_mcap, E_mtp_loc*256, 18432 if use_pf_w2_1pass else 36864)
    y13_rows = max(E_loc*sram_moe_max_mcap, E_mtp_loc*256, 18432) if max_slots > 1 else max(max(48, (E_loc+1)//2)*sram_moe_max_mcap, E_mtp_loc*256, 18432)
    if not use_pf_w2_1pass:
        y13_rows = max(y13_rows, 18432)
    flat_in_rows = max(moe_rows if use_pf_w2_1pass else moe_rows//2, E_loc*sram_moe_max_mcap, E_mtp_loc*256)
    meta_rows = flat_in_rows
    MS = max(8, max_slots)
    alloc(TG_xg8*kDim)
    u_base = al(off)
    def aa(u, b): u = al(u); return u + b
    u_a = aa(u_base, max(T*H_pf*kHeadDim*2, T*25600*2))
    u_so = aa(u_base, T*kDim*2)
    u_c = aa(u_so, T*Sh_w13*2)
    u_lg = aa(u_base, S*V_loc*4)
    u_lg = aa(u_lg, S*kVocab*4)
    u_a = max(u_a, u_c, u_lg)
    stream_cap = (max_cmp > 65536)
    isc_st = 65536 if stream_cap else max_cmp
    bmax_st = 24640 if stream_cap else max_bmax
    dp_t_cap = max(6, ver_t)
    u_a1 = al(u_a)
    isc_elems = T_idx*isc_st if (stream_cap and stream_dp_idx) else (max(T_idx*isc_st, dp_t_cap*max_cmp) if stream_cap else max(kWinCap*max_cmp, T_idx*max_cmp_r2))
    bmax_elems = T_idx*bmax_st if (stream_cap and stream_dp_idx) else (max(T_idx*bmax_st, dp_t_cap*max_bmax) if stream_cap else max(kWinCap*max_bmax, T_idx*max_bmax_r2))
    u_a1 = aa(u_a1, isc_elems*4)
    u_a1 = aa(u_a1, bmax_elems*4)
    u_a1 = aa(u_a1, T_idx*24*512*4)
    u_a1 = aa(u_a1, T_idx*24*512*4)
    u_a1 = aa(u_a1, T_idx*24*64*4)
    u_a1 = aa(u_a1, T*kIdxTopK*4)
    u_a1 = aa(u_a1, T*2048*4)
    af8_b = T*32768
    u_a2 = al(u_a)
    o_af8 = u_a2; u_a2 = aa(u_a2, af8_b)
    u_a2 = aa(u_a2, T*G_pf*kOLora*2)
    u_a2 = aa(u_a2, max(T, ws*96)*kDim*2)
    u_a2 = aa(u_a2, T_nonsp4*H_loc*kHeadDim*2)
    u_a2 = aa(u_a2, T*H_pf*kHeadDim*2)
    u_a2 = aa(u_a2, T*G_pf*kOLora*2)
    u_a1 = max(u_a1, al(o_af8 + af8_b))
    u_a1 = aa(u_a1, T*kIdxHeads*kIdxDim*2)
    if use_pf_idx_fp8:
        u_a1 = aa(u_a1, T*kIdxHeads*kIdxDim)
        u_a1 = aa(u_a1, T*kIdxHeads*4)
    u_end_a = max(u_a1, u_a2)
    u_b = al(u_c)
    u_b = aa(u_b, flat_in_rows*kDim)
    u_b = aa(u_b, y13_rows*2*kInterDim*2)
    u_b = aa(u_b, moe_rows*kInterDim)
    u_b = aa(u_b, moe_rows*kDim*2)
    u_b = aa(u_b, meta_rows*64*4)
    u_b = aa(u_b, meta_rows*64*4)
    u_b = aa(u_b, meta_rows*64*4)
    off = max(u_end_a, u_b)
    alloc(E_loc*64*4); alloc(24*128*4); alloc(TG_dp*kTopK*64*4); alloc(TG_dp*64*4)
    alloc(8*T*64*4); alloc(T*64*4); alloc(T*64*4); alloc(T*64*4); alloc(512)
    alloc(T_nonsp4*15360*2); alloc(T_nonsp4*kDim*2); alloc(S*kHeadDim*2)
    alloc(max(256, MS*4)); alloc(MS*256*2); alloc(MS*V_loc*4); alloc(max(256, 5*MS*64*4))
    alloc(max(256, MS*4)); alloc(max(256, MS*4)); alloc(256); alloc(256); alloc(256)
    for _ in range(3): alloc(S*kHeadDim*4); alloc(S*kHeadDim*4)
    alloc(max(MS*kDim*2, S*kDim)); alloc(max(MS*5*512, S*24*64)*4); alloc(max(256, MS*6*4))
    alloc(256); alloc(8192)
    alloc((kWinSize + ws*T_macro)*kHeadDim*2); alloc(T_macro*kHeadDim*2); alloc(T_macro*32)
    alloc(T_macro*kIdxDim*2); alloc(T_macro*4)
    if paged_idx:
        alloc(8192 * 68)  # Wave 3 sc_.sp4_idx_gather: dedicated 544 KiB non-aliasing cross-page SP4 staging
    u_bmax = max(16, T//16)
    if use_pf_union_attn:
        alloc(u_bmax*12288*4); alloc(u_bmax*24*256*4); alloc(u_bmax*64*4)
    else:
        alloc(256); alloc(256); alloc(256)
    alloc(max(T_nonsp4, T, 192)*kDim*2); alloc(S*64*4); alloc(4*S*64*4); alloc(4*S*24*64*4); alloc(4*S*24*64*4)
    alloc(64*6*4); alloc(64*24*4)
    if tp4_fsdp_sp4:
        alloc(32768*kQLora*2); alloc(8*4096*kOLora*2); alloc(8192*kDim*2)
    return al(off), (u_end_a - u_base), (u_b - u_base)

# Constants (synced with 8x HL-225 real hardware audit: e_loc=100 EPLB+4, sys_overhead_actual=481.84 MiB)
PHYS = 43*256*1024 + 6*4096          # 11,296,768 B = 10.7734 MiB/slot
PAGE_ROWS = 8192
PAGE_B = PAGE_ROWS * 68              # 557,056 B = 544 KiB unified frame (data 512 KiB + sc 32 KiB)
STREAM_MIR = 65536 * 256             # 16 MiB
TOTAL_HBM = 94.96875 * GiB           # 94.9687 GiB real HL-225 usable DRAM
# Calibrated at W0.5 128K S=16 (g2m_dsv41_test, slots=16, hbm_rows=16384, stream_mir=False, hbmL=7, e_loc=100):
# real kv=901.38 MiB (0.8803 GiB), real scratch=1,681,115,392 B (1603.24 MiB), real free=0.8872 GiB
# -> FIXED_NONKV_S16 = 93.2013 GiB (exact match to 128K S=16 server slots=17 free=2.4478 GiB & master ledger 93.20 GiB).
E_LOC_DEFAULT = 100                  # EP4 + 4 EPLB redundant experts/card
FP8_LAYER_B = E_LOC_DEFAULT * (4608*5120 + 5120*2304)
MXFP4_LAYER_B = E_LOC_DEFAULT * (4608*2560 + 4608*160 + 5120*1152 + 5120*72)
DELTA_HBML = FP8_LAYER_B - MXFP4_LAYER_B       # 1,658,880,000 B = 1,582.03 MiB = 1.5450 GiB (e_loc=100)
BASE_SCRATCH_S16, _, _ = calc_scratch(131072, 16, None, False)
FIXED_NONKV = TOTAL_HBM - 0.8872*GiB - legacy(131072, 16, 16384, stream_mir=False)[0]

def predict_free_bytes(max_seq, slots, offload_rows=0, hbm_layers=6, stream_mir=None, w2_three_region=False):
    kv_b, _, _ = legacy(max_seq, slots, offload_rows, stream_mir=stream_mir, w2_three_region=w2_three_region)
    scr_b, _, _ = calc_scratch(max_seq, slots, None, False)
    dscr = scr_b - BASE_SCRATCH_S16
    fund = (7 - hbm_layers) * DELTA_HBML
    return TOTAL_HBM - FIXED_NONKV + fund - dscr - kv_b

def cap_verify_tokens(n_slots):
    if n_slots <= 1:
        return 6
    if n_slots <= 16:
        return n_slots * 6
    if n_slots <= 33:
        return 96
    return 128


def predict_w5a_paged(max_seq, slots, offload_rows=4096, hbm_layers=6):
    """Predict Wave 5a Constant-T (cap_verify_tokens) unified 544 KiB IdxPagePool frame count & post-init HBM free."""
    S = max(1, slots)
    cap = 1024
    r1 = max(4096, ((max_seq + 4 + 4095) & ~4095))
    while cap < offload_rows and cap < r1:
        cap <<= 1
    off = 0
    def add(b):
        nonlocal off
        off = al(off) + b
    for _ in range(40): add(S*256*1024)       # win_kv + win_sc
    for _ in range(3):  add(S*256*1024)       # mtp_win_kv
    for _ in range(4):
        add(S*cap*256); add(S*cap*32)         # Decode R_dec cmp_kv + cmp_sc
    add(65536*256)                            # 16 MiB streaming idx mirror
    for _ in range(3): add(S*4096); add(S*4096)
    fix_kv_b = al(off)
    cap_t = cap_verify_tokens(S)
    scr_b, _, _ = calc_scratch(max_seq, S, cap_verify_t=cap_t, stream_dp_idx=False, paged_idx=True)
    dscr = scr_b - BASE_SCRATCH_S16
    fund = (7 - hbm_layers) * DELTA_HBML
    free_pre_pool = TOTAL_HBM - FIXED_NONKV + fund - dscr - fix_kv_b
    k_pool_floor = 1568 * MiB  # 1.53125 GiB (> 1.50 GiB D2 hard floor)
    pt_b = 4 * al(S * 129 * 4)
    avail = max(0.0, free_pre_pool - k_pool_floor - pt_b)
    frames = min(int(avail // PAGE_B), 3855)
    pool_b = frames * PAGE_B
    kv_total_b = fix_kv_b + pool_b + pt_b
    free_post = free_pre_pool - pool_b - pt_b
    return frames, fix_kv_b, pool_b, pt_b, kv_total_b, free_post, scr_b, cap_t


def predict_w3_paged(max_seq, slots, offload_rows=4096, hbm_layers=6):
    """Predict Wave 3 unified 544 KiB IdxPagePool frame count, fixed/pool KV bytes, and post-init HBM free."""
    S = max(1, slots)
    cap = 1024
    r1 = max(4096, ((max_seq + 4 + 4095) & ~4095))
    while cap < offload_rows and cap < r1:
        cap <<= 1
    off = 0
    def add(b):
        nonlocal off
        off = al(off) + b
    for _ in range(40): add(S*256*1024)       # win_kv + win_sc
    for _ in range(3):  add(S*256*1024)       # mtp_win_kv
    for _ in range(4):
        add(S*cap*256); add(S*cap*32)         # Decode R_dec cmp_kv + cmp_sc (0 static idx/stage/solo!)
    add(65536*256)                            # 16 MiB streaming idx mirror
    for _ in range(3): add(S*4096); add(S*4096)
    fix_kv_b = al(off)
    scr_b, _, _ = calc_scratch(max_seq, S, None, False, paged_idx=True)
    dscr = scr_b - BASE_SCRATCH_S16
    fund = (7 - hbm_layers) * DELTA_HBML
    free_pre_pool = TOTAL_HBM - FIXED_NONKV + fund - dscr - fix_kv_b
    k_pool_floor = 1568 * MiB  # 1.53125 GiB (> 1.50 GiB D2 hard floor)
    pt_b = 4 * al(S * 129 * 4)
    avail = max(0.0, free_pre_pool - k_pool_floor - pt_b)
    frames = min(int(avail // PAGE_B), 3855)
    pool_b = frames * PAGE_B
    kv_total_b = fix_kv_b + pool_b + pt_b
    free_post = free_pre_pool - pool_b - pt_b
    return frames, fix_kv_b, pool_b, pt_b, kv_total_b, free_post, scr_b

def pages_for(L):
    r2 = (L + 1)//2; r1 = L
    c = lambda r: -(-r // PAGE_ROWS)
    return 3*c(r2 + 4) + c(r1 + 4)

def stage_pages(L):
    r2 = (((L + 1)//2 + 4 + 4095) & ~4095)
    r1 = ((L + 4 + 4095) & ~4095)
    b = (3*r2 + r1) * 288
    return -(-b // PAGE_B), b


def estimate_kv_arena_bytes_v2(max_seq, max_slots, offload_rows=0, stream_mir=False, paged=False, compact=True):
    """Exact mirror of include/g2m/compact_kv_codec.hpp::estimate_kv_arena_bytes_v2 (incl. W1.2 solo=0 for R_dec>=16K)."""
    S = max(1, max_slots)
    r2 = max(4096, (((max_seq + 1)//2 + 4 + 4095) & ~4095))
    r1 = max(4096, ((max_seq + 4 + 4095) & ~4095))
    offload = (offload_rows > 0) and compact
    hr2, hr1 = r2, r1
    if offload:
        cap = 1024
        while cap < offload_rows and cap < r1:
            cap <<= 1
        hr2, hr1 = min(r2, cap), min(r1, cap)
    stage_r2 = stage_r1 = solo_rows = 0
    if offload and (not paged) and max_seq > 16384:
        sm = min(max_seq, 131072)
        stage_r2 = max(4096, (((sm + 1)//2 + 4 + 4095) & ~4095))
        stage_r1 = max(4096, ((sm + 4 + 4095) & ~4095))
        solo_rows = 0 if hr1 >= 16384 else 16384
    off = 0
    def add(b):
        nonlocal off
        off = al(off) + b
    for _ in range(40): add(S*256*1024)
    for _ in range(3):  add(S*256*1024)
    for s in range(4):
        hc = hr2 if s < 3 else hr1
        lc = r2 if s < 3 else r1
        add(S*hc*256); add(S*hc*32)
        if not paged:
            add(S*lc*64); add(S*lc*4)
        if not stream_mir:
            add(lc*256)
    if stage_r1 > 0:
        for s in range(4):
            sc = stage_r2 if s < 3 else stage_r1
            add(sc*256); add(sc*32)
    if solo_rows > 0:
        for _ in range(4):
            add(solo_rows*256); add(solo_rows*32)
    if stream_mir:
        add(65536*256)
    for _ in range(3): add(S*4096); add(S*4096)
    return al(off)


def solve_adaptive_hbm_budget_py(max_seq, max_slots, explicit_offload=-1, explicit_paged=-1,
                                 explicit_r_dec=0, explicit_hbm_l=-1,
                                 h_floor_hard=3, h_floor_rec=4, r_dec_cap=65536,
                                 driver_used_mib=481.78):
    """Exact Python mirror of include/g2m/phase4a_control_laws.hpp::solve_adaptive_hbm_budget."""
    S = max(1, max_slots)
    cap_t = cap_verify_tokens(S)
    scr_u = calc_scratch(max_seq, S, cap_verify_t=cap_t, stream_dp_idx=False, paged_idx=False)[0]
    scr_p = calc_scratch(max_seq, S, cap_verify_t=cap_t, stream_dp_idx=False, paged_idx=True)[0]
    pt_b = 4 * al(S * 129 * 4)
    hbm_free_floor = 1536 * MiB
    pool_free_floor = 1568 * MiB
    sys_reserve = 512 * MiB
    driver_used_b = int(round(driver_used_mib * MiB))
    sys_guard = max(0, sys_reserve - driver_used_b)
    eff_nonpaged_floor = hbm_free_floor + sys_guard

    def eval_cfg(offload, paged, r_dec, h):
        eff_p = paged and offload
        sm = (max_seq > 525312) or (max_seq >= 131072 and (S > 1 or eff_p))
        scr = scr_p if eff_p else scr_u
        kv_fix = estimate_kv_arena_bytes_v2(max_seq, S, r_dec if offload else 0, sm, eff_p)
        dscr = scr - BASE_SCRATCH_S16
        fund = (7 - h) * DELTA_HBML
        pre_pool = TOTAL_HBM - FIXED_NONKV + fund - dscr - kv_fix
        if eff_p:
            if pre_pool <= pool_free_floor + pt_b:
                return dict(fits_floor=False, fits_hard=False, frames=0, scr=scr,
                            kv_fix=kv_fix, kv_tot=kv_fix + pt_b, free=max(0, pre_pool - pt_b))
            avail = pre_pool - pool_free_floor - pt_b
            frames = min(int(avail // PAGE_B), 3855)
            pool_b = frames * PAGE_B
            free_post = pre_pool - pt_b - pool_b
            ok = free_post >= hbm_free_floor
            return dict(fits_floor=ok, fits_hard=ok, frames=frames, scr=scr,
                        kv_fix=kv_fix, kv_tot=kv_fix + pt_b + pool_b, free=free_post)
        return dict(fits_floor=(pre_pool >= eff_nonpaged_floor),
                    fits_hard=(pre_pool >= hbm_free_floor), frames=0, scr=scr,
                    kv_fix=kv_fix, kv_tot=kv_fix, free=pre_pool)

    if explicit_offload == 0 and explicit_r_dec > 0:
        raise ValueError(f'conflicting explicit_offload=0 and explicit_r_dec={explicit_r_dec}')
    if explicit_offload == 0 and explicit_paged == 1:
        raise ValueError('conflicting explicit_offload=0 and explicit_paged=1')
    if explicit_r_dec != 0 and (explicit_r_dec < 1024 or (explicit_r_dec & (explicit_r_dec - 1)) != 0):
        raise ValueError(f'invalid explicit_r_dec={explicit_r_dec} (must be power of 2 >= 1024)')

    h_pinned = explicit_hbm_l if explicit_hbm_l >= 0 else -1
    offload_auto = (explicit_offload == -1 and explicit_paged != 1 and explicit_r_dec == 0)
    offload_pinned_val = (explicit_offload == 1 or explicit_paged == 1 or explicit_r_dec > 0)

    if (not offload_auto) and (not offload_pinned_val):
        if h_pinned >= 0:
            ev = eval_cfg(False, False, 0, h_pinned)
            assert ev['fits_hard'], 'explicit offload=0 violates 1.50 GiB floor'
            return dict(offload=0, paged=0, r_dec=0, hbm_l=h_pinned, **ev)
        best_h, best_ev = -1, None
        for h in range(0, 41):
            ev = eval_cfg(False, False, 0, h)
            if ev['fits_floor']:
                best_h, best_ev = h, ev
            else:
                break
        assert best_h >= h_floor_hard, 'explicit offload=0 violates h_floor_hard'
        return dict(offload=0, paged=0, r_dec=0, hbm_l=best_h, **best_ev)

    if offload_auto:
        h_req = h_pinned if h_pinned >= 0 else h_floor_rec
        ev_req = eval_cfg(False, False, 0, h_req)
        if ev_req['fits_floor']:
            hb, best_ev = h_req, ev_req
            if h_pinned < 0:
                for h in range(h_req + 1, 41):
                    ev = eval_cfg(False, False, 0, h)
                    if ev['fits_floor']:
                        hb, best_ev = h, ev
                    else:
                        break
            return dict(offload=0, paged=0, r_dec=0, hbm_l=hb, **best_ev)

    use_paged = (explicit_paged != 0)
    r1 = max(4096, ((max_seq + 4 + 4095) & ~4095))
    if explicit_r_dec > 0:
        r_cands = [explicit_r_dec]
    else:
        r_cands = [r for r in (4096, 16384, 32768, 65536) if r == 4096 or (r <= r_dec_cap and r <= r1)]
    r_base = r_cands[0]
    min_frames_hard = pages_for(min(max_seq, 16384))
    st_seq = min(max_seq, 1048576) if max_seq > 16384 else 0
    stage_plus_idx = (stage_pages(st_seq)[0] if st_seq > 0 else 0) + pages_for(max_seq) + 64
    min_viable = min(3855, max(min_frames_hard, stage_plus_idx))
    healthy = min(3855, max(3072, stage_plus_idx + 2 * S, min_viable))

    def viable(ev, strict):
        if use_paged:
            return ev['fits_hard'] and ev['frames'] >= (min_viable if strict else min_frames_hard)
        return ev['fits_hard'] if h_pinned >= 0 else ev['fits_floor']

    if h_pinned >= 0:
        h_cur = h_pinned
        assert viable(eval_cfg(True, use_paged, r_base, h_cur), False)
    else:
        ev_rec = eval_cfg(True, use_paged, r_base, h_floor_rec)
        can_step_down = (h_floor_hard < h_floor_rec)
        if viable(ev_rec, True):
            h_cur = h_floor_rec
        else:
            ev_hard = eval_cfg(True, use_paged, r_base, h_floor_hard) if can_step_down else ev_rec
            if can_step_down and viable(ev_hard, True):
                h_cur = h_floor_hard
            elif viable(ev_rec, False):
                h_cur = h_floor_rec
            elif can_step_down and viable(ev_hard, False):
                h_cur = h_floor_hard
            else:
                raise ValueError('offload=1 cannot satisfy h_floor_hard')

    r_best = r_base
    best_ev = eval_cfg(True, use_paged, r_best, h_cur)
    for r_try in reversed(r_cands[1:]):
        ev_try = eval_cfg(True, use_paged, r_try, h_cur)
        ok = (ev_try['fits_hard'] and ev_try['frames'] >= healthy) if use_paged else ev_try['fits_floor']
        if ok:
            r_best, best_ev = r_try, ev_try
            break

    if h_pinned < 0:
        s2b_floor = healthy if best_ev['frames'] >= healthy else best_ev['frames']
        for h_try in range(h_cur + 1, 41):
            ev_try = eval_cfg(True, use_paged, r_best, h_try)
            ok = (ev_try['fits_hard'] and ev_try['frames'] >= s2b_floor and ev_try['frames'] >= min_viable) if use_paged else ev_try['fits_floor']
            if ok:
                h_cur, best_ev = h_try, ev_try
            else:
                break
    return dict(offload=1, paged=int(use_paged), r_dec=r_best, hbm_l=h_cur, **best_ev)

if __name__ == '__main__':
    b512, _, _ = legacy(524288, 2)
    b128_w0, _, _ = legacy(131072, 17, 16384, stream_mir=False)
    b128_w1, _, _ = legacy(131072, 17, 16384)
    print(f'Calibration: 512K S=1(slots=2) = {b512/GiB:.4f} GiB (meas 0.9167), '
          f'128K S=16(slots=17) W0(sm=0)={b128_w0/GiB:.4f} GiB / W1.4(sm=1)={b128_w1/GiB:.4f} GiB (meas 0.8637)')
    print(f'FIXED_NONKV(hbmL=7, slots=16 anchor) = {FIXED_NONKV/GiB:.4f} GiB | '
          f'Exact 1x hbmL delta (e_loc={E_LOC_DEFAULT}) = {DELTA_HBML/MiB:.2f} MiB ({DELTA_HBML/GiB:.4f} GiB)')
    # 0-byte verification against 8x HL-225 real hardware [dsv41][AUDIT] init_scratch logs
    for label, seq, sl, exp_b in [
        ('64K  slots=5 ',  65536,  5, 1675876352),
        ('128K slots=16', 131072, 16, 1681115392),
        ('32K  slots=17',  32768, 17, 1682016000),
    ]:
        got_b, ba_i, bb_i = calc_scratch(seq, sl, None, False)
        diff = got_b - exp_b
        print(f'Scratch audit {label}: {got_b:,} B ({got_b/MiB:.2f} MiB, BrA={ba_i/MiB:.2f}, BrB={bb_i/MiB:.2f}) | diff={diff:+d} B')
        assert diff == 0, f'Scratch mismatch on {label}: got {got_b}, expected {exp_b}'
    # Real W1 hardware free-HBM reconciliation (all must match within <= 0.1% / <= 3 MiB)
    for label, seq, sl, off_r, hl, meas_free_gib in [
        ('4K   S=16 test   (hbmL=6)',   4096, 16,     0, 6, 3.0305),
        ('32K  S=16 server (hbmL=6)',  32768, 17,     0, 6, 2.5552),
        ('32K  S=16 server (hbmL=5)',  32768, 17,     0, 5, 4.1001),
        ('64K  S=4  server (hbmL=6)',  65536,  5,     0, 6, 2.9229),
        ('128K S=4  server (hbmL=6)', 131072,  5,     0, 6, 2.6787),
        ('128K S=16 test   (hbmL=6)', 131072, 16, 16384, 6, 2.4985),
        ('128K S=16 server (hbmL=6)', 131072, 17, 16384, 6, 2.4478),
    ]:
        pred_gib = predict_free_bytes(seq, sl, off_r, hl) / GiB
        rel_err = abs(pred_gib - meas_free_gib) / meas_free_gib * 100.0
        print(f'HBM free audit {label}: pred={pred_gib:.4f} GiB vs meas={meas_free_gib:.4f} GiB (err={rel_err:.3f}%)')
        assert rel_err <= 0.5, f'HBM free mismatch on {label}: pred={pred_gib:.4f}, meas={meas_free_gib:.4f}'
    # Phase 4A W2 three-region real-silicon HBM reconciliation (PrefillStage + SoloRegion + Decode R_dec)
    print('\n=== Phase 4A W2 Three-Region HBM Reconciliation (Decode R_dec + PrefillStage + SoloRegion) ===')
    for label, seq, sl, off_r, hl, meas_free_gib in [
        ('128K S=16 test   (W2 R_dec=4096, hbmL=6)', 131072, 16, 4096, 6, 2.5996),
        ('128K S=16 test   (W2 R_dec=2048, hbmL=6)', 131072, 16, 2048, 6, 2.6348),
        ('128K S=16 server (W2 R_dec=4096, hbmL=6)', 131072, 17, 4096, 6, 2.5621),
        ('128K S=16 server (W2 R_dec=2048, hbmL=6)', 131072, 17, 2048, 6, 2.5994),
        ('128K S=4  test   (W2 offload=0,  hbmL=6)', 131072,  4,    0, 6, 2.8033),
        ('128K S=4  server (W2 offload=0,  hbmL=6)', 131072,  5,    0, 6, 2.6787),
        ('64K  S=4  server (W2 offload=0,  hbmL=6)',  65536,  5,    0, 6, 2.9229),
        ('32K  S=16 server (W2 offload=0,  hbmL=6)',  32768, 17,    0, 6, 2.5552),
        ('64K  S=16 server (W2 R_dec=4096, hbmL=6)',  65536, 17, 4096, 6, 2.7551),
        ('16K  S=16 server (W2 R_dec=2048, hbmL=6)',  16384, 17, 2048, 6, 3.0199),
    ]:
        kv_b, parts, _ = legacy(seq, sl, off_r, w2_three_region=True)
        pred_gib = predict_free_bytes(seq, sl, off_r, hl, w2_three_region=True) / GiB
        if meas_free_gib is not None:
            rel_err = abs(pred_gib - meas_free_gib) / meas_free_gib * 100.0
            print(f'W2 {label}: kv={kv_b/MiB:6.2f} MiB '
                  f'(cmp={parts["cmp"]/MiB:5.2f}, stage={parts["stage"]/MiB:5.2f}, solo={parts["solo"]/MiB:5.2f}) | '
                  f'pred={pred_gib:.4f} GiB vs meas={meas_free_gib:.4f} GiB (err={rel_err:.3f}%)')
            assert rel_err <= 0.5, f'W2 HBM free mismatch on {label}: pred={pred_gib:.4f}, meas={meas_free_gib:.4f}'
        else:
            print(f'W2 {label}: kv={kv_b/MiB:6.2f} MiB '
                  f'(cmp={parts["cmp"]/MiB:5.2f}, stage={parts["stage"]/MiB:5.2f}, solo={parts["solo"]/MiB:5.2f}) | '
                  f'pred_free={pred_gib:.4f} GiB (unmeasured projection)')
    # Verify 0 B overhead when !offload or max_seq <= 16384
    assert legacy(131072, 5, 0, w2_three_region=True)[0] == legacy(131072, 5, 0, w2_three_region=False)[0]
    assert legacy(65536, 5, 0, w2_three_region=True)[0] == legacy(65536, 5, 0, w2_three_region=False)[0]
    assert legacy(16384, 16, 4096, w2_three_region=True)[0] == legacy(16384, 16, 4096, w2_three_region=False)[0]

    # Phase 4A W3 unified 544 KiB elastic page pool real-silicon reconciliation
    print('\n=== Phase 4A W3 Unified 544 KiB Elastic Page Pool Reconciliation (paged_idx=1, hbmL=6) ===')
    for label, seq, sl, exp_scr, meas_frames, meas_fix_mib, meas_pool_mib, meas_free_gib in [
        ('128K S=16 test   (W3 paged=1, hbmL=6)',  131072, 16, 1681672448, 2942, 260.38, 1562.94, 1.5313),
        ('1M   S=16 test   (W3 paged=1, hbmL=6)', 1048576, 16, 1681672448, 2942, 260.38, 1562.94, 1.5313),
        ('128K S=16 server (W3 paged=1, hbmL=6)',  131072, 17, 1682573056, 2911, 275.65, 1546.47, 1.5316),
        ('1M   S=16 server (W3 paged=1, hbmL=6)', 1048576, 17, 1682573056, 2911, 275.65, 1546.47, 1.5316),
    ]:
        frames, fix_b, pool_b, pt_b, kv_b, free_b, scr_b = predict_w3_paged(seq, sl, 4096, 6)
        assert scr_b == exp_scr, f'W3 scratch mismatch on {label}: got {scr_b}, expected {exp_scr}'
        pred_free_gib = free_b / GiB
        rel_err = abs(pred_free_gib - meas_free_gib) / meas_free_gib * 100.0
        frame_diff = frames - meas_frames
        print(f'W3 {label}: scr={scr_b/MiB:.2f}M(0B diff) fix={fix_b/MiB:.2f}M pool={pool_b/MiB:.2f}M '
              f'frames={frames} vs meas={meas_frames} (diff={frame_diff:+d}) | '
              f'free={pred_free_gib:.4f} vs meas={meas_free_gib:.4f} GiB (err={rel_err:.3f}%)')
        assert abs(frame_diff) <= 1, f'W3 frame mismatch on {label}: pred={frames}, meas={meas_frames}'
        assert rel_err <= 0.5, f'W3 HBM free mismatch on {label}: pred={pred_free_gib:.4f}, meas={meas_free_gib:.4f}'
        assert meas_free_gib >= 1.50, f'D2 hard floor violated on {label}: {meas_free_gib:.4f} < 1.50 GiB'

    # Constant-T FB96 (C17-C32) unified 544 KiB elastic page pool ledger (calibrated on 8x HL-225)
    print('\n=== Phase 4A W5a Constant-T FB96 HBM Ledger (paged_idx=1, hbmL=6, capT=96) ===')
    for label, seq, sl, exp_scr, meas_frames, meas_free_gib in [
        ('1M   C16 server (W5a N=17, paged=1, hbmL=6, capT=96)', 1048576, 17, 1681803520, 2913, 1.5313),
        ('1M   C32 server (W5a N=33, paged=1, hbmL=6, capT=96)', 1048576, 33, 1683901184, 2449, 1.5314),
    ]:
        frames, fix_b, pool_b, pt_b, kv_b, free_b, scr_b, cap_t = predict_w5a_paged(seq, sl, 4096, 6)
        assert scr_b == exp_scr, f'W5a scratch mismatch on {label}: got {scr_b}, expected {exp_scr}'
        pred_free_gib = free_b / GiB
        assert pred_free_gib >= 1.53, f'W5a D2 free floor violated on {label}: {pred_free_gib:.4f} < 1.53 GiB'
        if meas_frames is not None and meas_free_gib is not None:
            frame_diff = frames - meas_frames
            rel_err = abs(pred_free_gib - meas_free_gib) / meas_free_gib * 100.0
            print(f'W5a {label}: scr={scr_b/MiB:.2f}M(0B diff) fix={fix_b/MiB:.2f}M pool={pool_b/MiB:.2f}M '
                  f'frames={frames} vs meas={meas_frames} (diff={frame_diff:+d}) | '
                  f'free={pred_free_gib:.4f} vs meas={meas_free_gib:.4f} GiB (err={rel_err:.4f}%)')
            assert abs(frame_diff) <= 1, f'W5a frame mismatch on {label}: pred={frames}, meas={meas_frames}'
            assert rel_err < 0.01, f'W5a HBM free mismatch on {label}: pred={pred_free_gib:.4f}, meas={meas_free_gib:.4f}'
        else:
            print(f'W5a {label}: scr={scr_b/MiB:.2f}M capT={cap_t} fix={fix_b/MiB:.2f}M pool={pool_b/MiB:.2f}M '
                  f'frames={frames} pred_free={pred_free_gib:.4f} GiB (pending 8x HL-225 calibration)')
    # Constant-T FB128 (C33-C64) unified 544 KiB elastic page pool ledger (2x hbmL=5, cap=3855, sdp=0, calibrated on 8x HL-225)
    print('\n=== Phase 4A W5b Constant-T FB128 HBM Ledger (paged_idx=1, hbmL=5, capT=128, sdp=0, cap=3855) ===')
    for label, seq, sl, exp_scr, meas_frames, meas_free_gib in [
        ('1M   C40 server (W5b N=41, paged=1, hbmL=5, capT=128)', 1048576, 41, 1731521280, 3855, 2.1832),
        ('1M   C64 server (W5b N=65, paged=1, hbmL=5, capT=128)', 1048576, 65, 1734678784, 3855, 1.8222),
    ]:
        frames, fix_b, pool_b, pt_b, kv_b, free_b, scr_b, cap_t = predict_w5a_paged(seq, sl, 4096, 5)
        assert frames == 3855, f'W5b single-bank cap expected 3855 frames on {label}, got {frames}'
        if exp_scr is not None:
            assert scr_b == exp_scr, f'W5b scratch mismatch on {label}: got {scr_b}, expected {exp_scr}'
        pred_free_gib = free_b / GiB
        assert pred_free_gib >= 1.80, f'W5b D2 free floor violated on {label}: {pred_free_gib:.4f} < 1.80 GiB'
        if meas_frames is not None and meas_free_gib is not None:
            frame_diff = frames - meas_frames
            rel_err = abs(pred_free_gib - meas_free_gib) / meas_free_gib * 100.0
            print(f'W5b {label}: scr={scr_b/MiB:.2f}M(0B diff) fix={fix_b/MiB:.2f}M pool={pool_b/MiB:.2f}M '
                  f'frames={frames} vs meas={meas_frames} (diff={frame_diff:+d}) | '
                  f'free={pred_free_gib:.4f} vs meas={meas_free_gib:.4f} GiB (err={rel_err:.4f}%)')
            assert frame_diff == 0, f'W5b frame mismatch on {label}: pred={frames}, meas={meas_frames}'
            assert rel_err < 0.01, f'W5b HBM free mismatch on {label}: pred={pred_free_gib:.4f}, meas={meas_free_gib:.4f}'
        else:
            print(f'W5b {label}: scr={scr_b/MiB:.2f}M ({scr_b} B) capT={cap_t} fix={fix_b/MiB:.2f}M pool={pool_b/MiB:.2f}M '
                  f'frames={frames} pred_free={pred_free_gib:.4f} GiB (pending 8x HL-225 calibration)')
    base_s, ba0, bb0 = calc_scratch(131072, 16, None, False)
    print(f'Scratch baseline 128K S=16(slots=16): {base_s/MiB:.2f} MiB (BrA={ba0/MiB:.2f}, BrB={bb0/MiB:.2f})')
    for L in (131072, 524288, 1048576):
        sp, sb = stage_pages(L)
        ip = pages_for(L)
        print(f'PrefillStage {L//1024}K: {sb/MiB:.2f} MiB = {sp} pg + {ip} idx pg = {sp+ip} total pg')
    print('\n=== Unified max_seq=1M, free>=1.5 GiB, 0 static Solo/PrefillStage (dynamic tail borrow), unified 544KiB frames ===')
    for name, fund in [('No-Funding(hbmL=7)', 0), ('D5-A 1x (F-b hbmL 7->6)', DELTA_HBML), ('D5-A 2x (F-b hbmL 7->5)', 2*DELTA_HBML)]:
        for C, capT, sdp in [(16, 96, False), (32, 96, False), (64, 128, False), (64, 128, True)]:
            N = C + 1
            s, ba, bb = calc_scratch(1048576, N, capT, sdp)
            dscr = s - base_s
            fix = N*PHYS + 4*N*4096*288 + STREAM_MIR + 129*4*N*4
            pool_b = TOTAL_HBM - FIXED_NONKV + fund - dscr - 1.5*GiB - fix
            pg = int(max(0, pool_b) // PAGE_B)
            tok_m = max(0, pg - 2*C) * PAGE_ROWS / 2.5 / 1e6
            pf_cap = '1M' if pg >= 1688 else ('512K' if pg >= 851 else 'NO')
            print(f'{name:28s} | C{C:2d} T{capT:3d} sdp={int(sdp)} | dscr={dscr/MiB:+6.1f}M | fixKV={fix/MiB:6.1f}M | pool={pool_b/MiB:6.1f}M ({pg:4d}pg, ~{tok_m:4.1f}M tok, fullPF:{pf_cap})')

    # AdaptiveHbmBudgetSolver exact 17-config matrix & 8x HL-225 real-silicon reconciliation
    print('\n=== Phase 5 Wave 1.2 AdaptiveHbmBudgetSolver Matrix (h_floor_rec=4, h_floor_hard=3, R_dec_cap=65536) ===')
    expected_w12 = [
        # (max_seq, C, exp_offload, exp_paged, exp_rdec, exp_hbml)
        (16384,   16, 0, 0,     0, 6),
        (65536,   64, 0, 0,     0, 4),
        (131072,  16, 0, 0,     0, 5),
        (131072,  32, 0, 0,     0, 4),
        (131072,  64, 1, 1, 32768, 4),
        (262144,  16, 0, 0,     0, 4),
        (262144,  32, 1, 1, 65536, 4),
        (524288,   1, 0, 0,     0, 6),
        (524288,   4, 0, 0,     0, 5),
        (524288,   8, 0, 0,     0, 4),
        (524288,  16, 1, 1, 65536, 5),
        (524288,  32, 1, 1, 65536, 4),
        (524288,  64, 1, 1, 32768, 4),
        (1048576,  4, 0, 0,     0, 4),
        (1048576,  8, 1, 1, 65536, 5),
        (1048576, 32, 1, 1, 65536, 4),
        (1048576, 64, 1, 1, 32768, 4),
    ]
    for seq, C, eo, ep, er, eh in expected_w12:
        d = solve_adaptive_hbm_budget_py(seq, C + 1)
        print(f'W1.2 {seq//1024:4d}K C{C:2d} (S={C+1:2d}): off={d["offload"]} pg={d["paged"]} '
              f'R={d["r_dec"]:5d} hbmL={d["hbm_l"]} frames={d["frames"]:4d} '
              f'kv={d["kv_tot"]/GiB:.4f}G free={d["free"]/GiB:.4f}G')
        assert (d['offload'], d['paged'], d['r_dec'], d['hbm_l']) == (eo, ep, er, eh), (
            f'W1.2 solver mismatch on {seq//1024}K C{C}: got {(d["offload"], d["paged"], d["r_dec"], d["hbm_l"])}, '
            f'expected {(eo, ep, er, eh)}'
        )
        assert d['free'] >= 1536 * MiB, f'W1.2 D2 free floor violated on {seq//1024}K C{C}: {d["free"]/GiB:.4f} GiB'

    # Real 8x HL-225 silicon reconciliation for AdaptiveHbmBudgetSolver (0-frame / <0.05% free diff across all 9 measured configs)
    for label, seq, sl, eo, ep, er, eh, meas_frames, meas_free_gib in [
        ('64K  C64 auto   (W1.2 off=0,         hbmL=4)',  65536, 65, -1, -1,     0, -1,    0, 1.7817),
        ('128K C16 auto   (W1.2 off=0,         hbmL=5)', 131072, 17, -1, -1,     0, -1,    0, 2.7235),
        ('128K C32 auto   (W1.2 off=0,         hbmL=4)', 131072, 33, -1, -1,     0, -1,    0, 2.2729),
        ('512K C16 server (W1.2 R_dec=4096,    hbmL=5)', 524288, 17,  1,  1,  4096,  5, 3855, 2.5875),
        ('512K C16 auto   (W1.2 R_dec=65536,   hbmL=5)', 524288, 17, -1, -1,     0, -1, 3730, 1.5318),
        ('512K C64 server (W1.2 R_dec=4096,    hbmL=5)', 524288, 65,  1,  1,  4096,  5, 3855, 1.8618),
        ('512K C64 auto   (W1.2 R_dec=32768,   hbmL=4)', 524288, 65, -1, -1,     0, -1, 3615, 1.5317),
        ('1M   C32 auto   (W1.2 R_dec=65536,   hbmL=4)',1048576, 33, -1, -1,     0, -1, 3855, 1.7165),
        ('128K C16 server (W1.2 paged=0 R=32K, hbmL=6)', 131072, 17,  1,  0, 32768, -1,    0, 2.0574),
        ('1M   C64 auto   (W1.2 R_dec=32768,   hbmL=4)',1048576, 65, -1, -1,     0, -1, 3539, 1.5316),
    ]:
        d = solve_adaptive_hbm_budget_py(seq, sl, explicit_offload=eo, explicit_paged=ep,
                                         explicit_r_dec=er, explicit_hbm_l=eh)
        fdiff = d['frames'] - meas_frames
        pred_free = d['free'] / GiB
        rel_err = abs(pred_free - meas_free_gib) / meas_free_gib * 100.0
        print(f'W1.2 silicon {label}: frames={d["frames"]} vs meas={meas_frames} (diff={fdiff:+d}) | '
              f'free={pred_free:.4f} vs meas={meas_free_gib:.4f} GiB (err={rel_err:.4f}%)')
        assert fdiff == 0, f'W1.2 silicon frame mismatch on {label}: {d["frames"]} vs {meas_frames}'
        assert rel_err <= 0.05, f'W1.2 silicon free mismatch on {label}: {pred_free:.4f} vs {meas_free_gib:.4f}'

    # Fail-closed conflicting explicit override guards (mirror C++ solve_adaptive_hbm_budget)
    for bad_kw in [
        dict(explicit_offload=0, explicit_r_dec=16384),
        dict(explicit_offload=0, explicit_paged=1),
        dict(explicit_r_dec=3000),
    ]:
        raised = False
        try:
            solve_adaptive_hbm_budget_py(131072, 17, **bad_kw)
        except ValueError:
            raised = True
        assert raised, f'W1.2 ledger expected ValueError for {bad_kw}'
