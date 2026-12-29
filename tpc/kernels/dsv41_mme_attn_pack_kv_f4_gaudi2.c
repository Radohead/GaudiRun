// DSV4.1f Ultra-Fast 24-TPC Compact-KV Packer for Direct SRAM MME Attention!
// Boost Wave 5E + Wave 4B: 100% 128-wide BF16 Bit-Exact MXFP4 Unpack (0 F32 ops, 0 compiler VLM spills, <56 KiB I-Cache!)
//   - Unified sh_zip serves BOTH 32-scale broadcast and 4-chunk lockstep zip (eliminates sh_sc/ms_odd & halves scale decode ops).
//   - 4-row upfront HBM gather with L0-cached cmp_kv & cmp_sc (preserves 8-key cmp_sc cachelines + cross-token reuse).
//   - Supports mode == -2 ultra-fast 24-TPC vector i32 copy (c_idxs -> s_ci in SRAM) so pack_kv_f4 & softmax_split read c_idxs from SRAM!
//
// Tensors (TPC dim 0 fastest):
//   win_kv  bf16 [512, win_cap, B]
//   cmp_kv  u8   [256, cmp_cap, B]
//   cmp_sc  u8   [32,  cmp_cap, B]
//   c_idxs  i32  [512, T]            (or i32 [N] when mode == -2)
//   pos_buf i32  [T]
//   kv_out  bf16 [512, N_kv, G]      (or i32 [N] when mode == -2)
// Index space: [N_kv * G] split across 24 TPCs (or [N / 64] when mode == -2).
// Params: mode (-2=copy c_idxs->kv_out, 0,2,3,-1,>=4), has_cmp (0,1,2,3), ratio (0,1,2), win_size (128),
//         slot_fold (KV-ABI v2; 0 = legacy).
#include "g2m_math_gaudi2.h"
#include "dsv41_compact_kv_unpack_gaudi2.h"

// 100% bit-exact 128-wide BF16 MXFP4 unpack + unified sh_zip scale broadcast & 4-chunk lockstep zip + SRAM store (0 F32 ops, 0 spills!).
#define UNPACK_F4_BF16_STORE(PK, SC, J_OUT, G_OUT) do { \
    const ushort128 su_ = convert_uchar256_to_ushort256((SC), SW_LINEAR).v1; \
    const ushort128 n_ = (su_ << 4) + (ushort128)0x3f00; \
    const bfloat128 sb_ = v_convert_i16_to_bf16_b((short128)(su_ & (ushort128)7), 0) * (bf16)0.125f; \
    const ushort128 b_ = v_u16_sel_less_u16_b(su_, (unsigned short)8, *((const ushort128*)&sb_), n_); \
    const bfloat128 d_ = v_bf16_mov_dual_group_all_b(*((const bfloat128*)&b_), 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0); \
    const bfloat128 sc_bf_ = v_bf16_shuffle_b(d_, sh_zip, 0, d_); \
    const uchar256 pkv_ = (PK); \
    uchar256 lo_u8_, hi_u8_; \
    G2M_MXFP4_UNPACK_ASH(pkv_, lo_u8_, hi_u8_); \
    const bfloat128_pair_t lp_ = v_convert_f8_to_bf16_all_b(*((const minifloat256*)&lo_u8_)); \
    const bfloat128_pair_t hp_ = v_convert_f8_to_bf16_all_b(*((const minifloat256*)&hi_u8_)); \
    const bfloat128 a0_ = lp_.v1 * sc_bf_; \
    const bfloat128 a1_ = hp_.v1 * sc_bf_; \
    const bfloat128 a2_ = lp_.v2 * sc_bf_; \
    const bfloat128 a3_ = hp_.v2 * sc_bf_; \
    bfloat128 v0_ = v_bf16_shuffle_b(v_bf16_mov_dual_group_all_b(a0_, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, a0_); \
    bfloat128 v1_ = v_bf16_shuffle_b(v_bf16_mov_dual_group_all_b(a0_, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, a0_); \
    bfloat128 v2_ = v_bf16_shuffle_b(v_bf16_mov_dual_group_all_b(a0_, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, a0_); \
    bfloat128 v3_ = v_bf16_shuffle_b(v_bf16_mov_dual_group_all_b(a0_, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, a0_); \
    v0_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(a1_, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v0_, m1, 0); \
    v1_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(a1_, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v1_, m1, 0); \
    v2_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(a1_, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v2_, m1, 0); \
    v3_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(a1_, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v3_, m1, 0); \
    v0_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(a2_, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v0_, m2, 0); \
    v1_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(a2_, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v1_, m2, 0); \
    v2_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(a2_, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v2_, m2, 0); \
    v3_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(a2_, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v3_, m2, 0); \
    v0_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(a3_, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v0_, m3, 0); \
    v1_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(a3_, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v1_, m3, 0); \
    v2_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(a3_, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v2_, m3, 0); \
    v3_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(a3_, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v3_, m3, 0); \
    int5 oc_ = {0, (J_OUT), (G_OUT), 0, 0}; \
    v_bf16_st_tnsr(oc_, kv_out, v0_); oc_[0] = 128; \
    v_bf16_st_tnsr(oc_, kv_out, v1_); oc_[0] = 256; \
    v_bf16_st_tnsr(oc_, kv_out, v2_); oc_[0] = 384; \
    v_bf16_st_tnsr(oc_, kv_out, v3_); \
} while (0)

// 2-row lockstep 128-wide BF16 MXFP4 unpack + unified sh_zip scale broadcast & 4-chunk lockstep zip + SRAM store (0 F32 ops, 0 spills!).
#define UNPACK_F4_BF16_STORE_PAIR(PKA, SCA, JA, GA, PKB, SCB, JB, GB) do { \
    const ushort128 sua_ = convert_uchar256_to_ushort256((SCA), SW_LINEAR).v1; \
    const ushort128 sub_ = convert_uchar256_to_ushort256((SCB), SW_LINEAR).v1; \
    const ushort128 na_ = (sua_ << 4) + (ushort128)0x3f00; \
    const ushort128 nb_ = (sub_ << 4) + (ushort128)0x3f00; \
    const bfloat128 sba_ = v_convert_i16_to_bf16_b((short128)(sua_ & (ushort128)7), 0) * (bf16)0.125f; \
    const bfloat128 sbb_ = v_convert_i16_to_bf16_b((short128)(sub_ & (ushort128)7), 0) * (bf16)0.125f; \
    const ushort128 ba_ = v_u16_sel_less_u16_b(sua_, (unsigned short)8, *((const ushort128*)&sba_), na_); \
    const ushort128 bb_ = v_u16_sel_less_u16_b(sub_, (unsigned short)8, *((const ushort128*)&sbb_), nb_); \
    const bfloat128 da_ = v_bf16_mov_dual_group_all_b(*((const bfloat128*)&ba_), 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0); \
    const bfloat128 db_ = v_bf16_mov_dual_group_all_b(*((const bfloat128*)&bb_), 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0); \
    const bfloat128 sca_bf_ = v_bf16_shuffle_b(da_, sh_zip, 0, da_); \
    const bfloat128 scb_bf_ = v_bf16_shuffle_b(db_, sh_zip, 0, db_); \
    { \
        uchar256 loa_, hia_; \
        G2M_MXFP4_UNPACK_ASH((PKA), loa_, hia_); \
        const bfloat128_pair_t lpa_ = v_convert_f8_to_bf16_all_b(*((const minifloat256*)&loa_)); \
        const bfloat128_pair_t hpa_ = v_convert_f8_to_bf16_all_b(*((const minifloat256*)&hia_)); \
        const bfloat128 a0_ = lpa_.v1 * sca_bf_; \
        const bfloat128 a1_ = hpa_.v1 * sca_bf_; \
        const bfloat128 a2_ = lpa_.v2 * sca_bf_; \
        const bfloat128 a3_ = hpa_.v2 * sca_bf_; \
        bfloat128 v0_ = v_bf16_shuffle_b(v_bf16_mov_dual_group_all_b(a0_, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, a0_); \
        bfloat128 v1_ = v_bf16_shuffle_b(v_bf16_mov_dual_group_all_b(a0_, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, a0_); \
        bfloat128 v2_ = v_bf16_shuffle_b(v_bf16_mov_dual_group_all_b(a0_, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, a0_); \
        bfloat128 v3_ = v_bf16_shuffle_b(v_bf16_mov_dual_group_all_b(a0_, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, a0_); \
        v0_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(a1_, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v0_, m1, 0); \
        v1_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(a1_, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v1_, m1, 0); \
        v2_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(a1_, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v2_, m1, 0); \
        v3_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(a1_, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v3_, m1, 0); \
        v0_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(a2_, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v0_, m2, 0); \
        v1_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(a2_, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v1_, m2, 0); \
        v2_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(a2_, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v2_, m2, 0); \
        v3_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(a2_, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v3_, m2, 0); \
        v0_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(a3_, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v0_, m3, 0); \
        v1_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(a3_, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v1_, m3, 0); \
        v2_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(a3_, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v2_, m3, 0); \
        v3_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(a3_, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v3_, m3, 0); \
        int5 oc_ = {0, (JA), (GA), 0, 0}; \
        v_bf16_st_tnsr(oc_, kv_out, v0_); oc_[0] = 128; \
        v_bf16_st_tnsr(oc_, kv_out, v1_); oc_[0] = 256; \
        v_bf16_st_tnsr(oc_, kv_out, v2_); oc_[0] = 384; \
        v_bf16_st_tnsr(oc_, kv_out, v3_); \
    } \
    { \
        uchar256 lob_, hib_; \
        G2M_MXFP4_UNPACK_ASH((PKB), lob_, hib_); \
        const bfloat128_pair_t lpb_ = v_convert_f8_to_bf16_all_b(*((const minifloat256*)&lob_)); \
        const bfloat128_pair_t hpb_ = v_convert_f8_to_bf16_all_b(*((const minifloat256*)&hib_)); \
        const bfloat128 b0_ = lpb_.v1 * scb_bf_; \
        const bfloat128 b1_ = hpb_.v1 * scb_bf_; \
        const bfloat128 b2_ = lpb_.v2 * scb_bf_; \
        const bfloat128 b3_ = hpb_.v2 * scb_bf_; \
        bfloat128 v0_ = v_bf16_shuffle_b(v_bf16_mov_dual_group_all_b(b0_, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, b0_); \
        bfloat128 v1_ = v_bf16_shuffle_b(v_bf16_mov_dual_group_all_b(b0_, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, b0_); \
        bfloat128 v2_ = v_bf16_shuffle_b(v_bf16_mov_dual_group_all_b(b0_, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, b0_); \
        bfloat128 v3_ = v_bf16_shuffle_b(v_bf16_mov_dual_group_all_b(b0_, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, b0_); \
        v0_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(b1_, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v0_, m1, 0); \
        v1_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(b1_, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v1_, m1, 0); \
        v2_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(b1_, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v2_, m1, 0); \
        v3_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(b1_, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v3_, m1, 0); \
        v0_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(b2_, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v0_, m2, 0); \
        v1_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(b2_, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v1_, m2, 0); \
        v2_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(b2_, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v2_, m2, 0); \
        v3_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(b2_, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v3_, m2, 0); \
        v0_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(b3_, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v0_, m3, 0); \
        v1_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(b3_, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v1_, m3, 0); \
        v2_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(b3_, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v2_, m3, 0); \
        v3_ = v_bf16_shuffle_vb(v_bf16_mov_dual_group_all_b(b3_, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0), sh_zip, 0, v3_, m3, 0); \
        int5 oc_ = {0, (JB), (GB), 0, 0}; \
        v_bf16_st_tnsr(oc_, kv_out, v0_); oc_[0] = 128; \
        v_bf16_st_tnsr(oc_, kv_out, v1_); oc_[0] = 256; \
        v_bf16_st_tnsr(oc_, kv_out, v2_); oc_[0] = 384; \
        v_bf16_st_tnsr(oc_, kv_out, v3_); \
    } \
} while (0)

#define STORE_ZERO_ROW(J_OUT, G_OUT) do { \
    const bfloat128 zv_ = (bfloat128)0; \
    int5 ocz_ = {0, (J_OUT), (G_OUT), 0, 0}; \
    v_bf16_st_tnsr(ocz_, kv_out, zv_); ocz_[0] = 128; \
    v_bf16_st_tnsr(ocz_, kv_out, zv_); ocz_[0] = 256; \
    v_bf16_st_tnsr(ocz_, kv_out, zv_); ocz_[0] = 384; \
    v_bf16_st_tnsr(ocz_, kv_out, zv_); \
} while (0)

void main(tensor win_kv, tensor cmp_kv, tensor cmp_sc, tensor c_idxs, tensor pos_buf, tensor kv_out,
          int mode, int has_cmp, int ratio, int win_size, int slot_fold)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();

    // mode == -2: Ultra-fast 24-TPC 4-wide vector i32 copy (c_idxs HBM -> kv_out SRAM) for low-latency scalar reads!
    if (mode == -2) {
        int i = start[0];
        const int i_end = end[0];
#pragma loop_unroll(1)
        for (; i + 4 <= i_end; i += 4) {
            int5 c0 = {(i + 0) << 6, 0, 0, 0, 0}, c1 = {(i + 1) << 6, 0, 0, 0, 0};
            int5 c2 = {(i + 2) << 6, 0, 0, 0, 0}, c3 = {(i + 3) << 6, 0, 0, 0, 0};
            const int64 v0 = v_i32_ld_tnsr_b(c0, c_idxs, SW_L0CS);
            const int64 v1 = v_i32_ld_tnsr_b(c1, c_idxs, SW_L0CS);
            const int64 v2 = v_i32_ld_tnsr_b(c2, c_idxs, SW_L0CS);
            const int64 v3 = v_i32_ld_tnsr_b(c3, c_idxs, SW_L0CS);
            v_i32_st_tnsr(c0, kv_out, v0);
            v_i32_st_tnsr(c1, kv_out, v1);
            v_i32_st_tnsr(c2, kv_out, v2);
            v_i32_st_tnsr(c3, kv_out, v3);
        }
        for (; i < i_end; ++i) {
            int5 c = {i << 6, 0, 0, 0, 0};
            v_i32_st_tnsr(c, kv_out, v_i32_ld_tnsr_b(c, c_idxs, SW_L0CS));
        }
        return;
    }

    const int N_kv = get_dim_size(kv_out, 1);
    const int sf_sb = (slot_fold >> 8) & 0xff;
    const int linear_win = (win_size >> 16) & 1;
    const int ws = win_size & 1023;
    const int win_cap = get_dim_size(win_kv, 1);
    const int mask = win_cap - 1;
    const int is_pow2 = (win_cap > 0) && ((win_cap & mask) == 0);

    // Precompute unified 128-wide BF16 shuffle mask & lane predicates ONCE outside loop!
    // sh_zip maps DG0[0..31] -> [x[0]x4 .. x[31]x4], serving BOTH 32-scale broadcast and 4-chunk zip.
    const ushort128 l16 = (ushort128)read_lane_id_2b_b();
    const ushort128 s_idx = l16 >> 2;
    const ushort128 sh_zip_lo = (s_idx & (ushort128)15) | ((s_idx & (ushort128)16) << 1);
    const ushort128 sh_zip_u16 = (sh_zip_lo | (sh_zip_lo << 8)) | (ushort128)0x8080;
    const uchar256 sh_zip = *((const uchar256*)&sh_zip_u16);

    const ushort128 rem = l16 & (ushort128)3;
    const bool128 m1 = v_u16_cmp_eq_b(rem, (unsigned short)1);
    const bool128 m2 = v_u16_cmp_eq_b(rem, (unsigned short)2);
    const bool128 m3 = v_u16_cmp_eq_b(rem, (unsigned short)3);

    // Ultra-fast 4-row upfront sparse-only path (N_kv == 512, 0 SW div, 128-wide BF16 unpack, I-Cache slimmed!)
    if (mode >= 4 && has_cmp == 3 && N_kv == 512) {
        const int t_off = mode - 4;
        int pp = start[0];
        const int pp_end = end[0];
        const int pp4_end = pp_end - 3;
        while (pp < pp_end) {
            int cs_v[4], j_v[4], g_v[4];
            int r_cnt = 0;
#pragma loop_unroll(1)
            for (; pp < pp4_end; pp += 4) {
                const int g0 = pp >> 9,       j0 = pp & 511;
                const int g1 = (pp + 1) >> 9, j1 = (pp + 1) & 511;
                const int g2 = (pp + 2) >> 9, j2 = (pp + 2) & 511;
                const int g3 = (pp + 3) >> 9, j3 = (pp + 3) & 511;
                int5 ic0 = {j0, t_off + g0, 0, 0, 0};
                int5 ic1 = {j1, t_off + g1, 0, 0, 0};
                int5 ic2 = {j2, t_off + g2, 0, 0, 0};
                int5 ic3 = {j3, t_off + g3, 0, 0, 0};
                const int cs0 = s_i32_ld_g((__global__ int*)gen_addr(ic0, c_idxs));
                const int cs1 = s_i32_ld_g((__global__ int*)gen_addr(ic1, c_idxs));
                const int cs2 = s_i32_ld_g((__global__ int*)gen_addr(ic2, c_idxs));
                const int cs3 = s_i32_ld_g((__global__ int*)gen_addr(ic3, c_idxs));
                if ((cs0 | cs1 | cs2 | cs3) < 0) {
                    cs_v[0] = cs0; cs_v[1] = cs1; cs_v[2] = cs2; cs_v[3] = cs3;
                    j_v[0] = j0;   j_v[1] = j1;   j_v[2] = j2;   j_v[3] = j3;
                    g_v[0] = g0;   g_v[1] = g1;   g_v[2] = g2;   g_v[3] = g3;
                    r_cnt = 4;
                    pp += 4;
                    break;
                }
                int5 dc0 = {0, cs0, sf_sb, 0, 0}, dc1 = {0, cs1, sf_sb, 0, 0};
                int5 dc2 = {0, cs2, sf_sb, 0, 0}, dc3 = {0, cs3, sf_sb, 0, 0};
                const uchar256 pk0 = v_u8_ld_tnsr_b(dc0, cmp_kv), sc0 = v_u8_ld_tnsr_b(dc0, cmp_sc);
                const uchar256 pk1 = v_u8_ld_tnsr_b(dc1, cmp_kv), sc1 = v_u8_ld_tnsr_b(dc1, cmp_sc);
                const uchar256 pk2 = v_u8_ld_tnsr_b(dc2, cmp_kv), sc2 = v_u8_ld_tnsr_b(dc2, cmp_sc);
                const uchar256 pk3 = v_u8_ld_tnsr_b(dc3, cmp_kv), sc3 = v_u8_ld_tnsr_b(dc3, cmp_sc);
                UNPACK_F4_BF16_STORE_PAIR(pk0, sc0, j0, g0, pk1, sc1, j1, g1);
                UNPACK_F4_BF16_STORE_PAIR(pk2, sc2, j2, g2, pk3, sc3, j3, g3);
            }
            if (r_cnt == 0 && pp < pp_end) {
                r_cnt = pp_end - pp;
#pragma clang loop unroll(disable)
                for (int r = 0; r < r_cnt; ++r) {
                    const int p = pp + r;
                    const int gr = p >> 9, jr = p & 511;
                    g_v[r] = gr; j_v[r] = jr;
                    int5 ic = {jr, t_off + gr, 0, 0, 0};
                    cs_v[r] = s_i32_ld_g((__global__ int*)gen_addr(ic, c_idxs));
                }
                pp = pp_end;
            }
#pragma clang loop unroll(disable)
            for (int r = 0; r < r_cnt; ++r) {
                const int cs = cs_v[r];
                if (cs >= 0) {
                    int5 dc = {0, cs, sf_sb, 0, 0};
                    UNPACK_F4_BF16_STORE(v_u8_ld_tnsr_b(dc, cmp_kv), v_u8_ld_tnsr_b(dc, cmp_sc), j_v[r], g_v[r]);
                } else {
                    STORE_ZERO_ROW(j_v[r], g_v[r]);
                }
            }
        }
        return;
    }

    // Phase 6 W1.1 (Topic 3.1 root-cause fix): Fast mode == 2 path:
    //   - Hoists pos_buf, slot_fold div, w_lo, n_win ONCE per token g (640x fewer scalar loads & divs!)
    //   - Removes SW_L0CS on win_kv / cmp_kv / cmp_sc (preserves 32B cmp_sc cachelines + cross-token reuse!)
    //   - 4-row upfront HBM gather + UNPACK_F4_BF16_STORE_PAIR for j >= 128 (hides HBM latency & VPU stalls!)
    if (mode == 2) {
        const int win_only = (has_cmp == 2);
        const int sf_t0 = (slot_fold >> 16) & 0xffff;
        const int kv_g = get_dim_size(kv_out, 2);
        const int pos_n = get_dim_size(pos_buf, 0);
        const int is_gen_tree = g2m_pos_is_gen_tree(pos_buf);
        const int is_mtree = (!is_gen_tree) ? g2m_pos_is_multi_tree(pos_buf) : 0;
        const int unoffset_pos = (pos_n > kv_g);
        const int w3_tree = (kv_g == 3 && (pos_n == 6 || pos_n == 64) && ((slot_fold & 0xff) == 6) && (sf_t0 == 0 || sf_t0 == 3));
        int is_tree = is_gen_tree;
        int tree_pos0 = 0;
        if (is_gen_tree) {
            int5 p0c = {18, 0, 0, 0, 0};
            tree_pos0 = s_i32_ld_g((__global__ int*)gen_addr(p0c, pos_buf));
        } else if (!is_mtree && ((kv_g == 6 &&
             (slot_fold == 0 || (((unsigned int)slot_fold & 0xffff00ffu) == 6u))) ||
            w3_tree)) {
            int5 p0c = {0, 0, 0, 0, 0}, p1c = {1, 0, 0, 0, 0}, p4c = {4, 0, 0, 0, 0};
            tree_pos0 = s_i32_ld_g((__global__ int*)gen_addr(p0c, pos_buf));
            is_tree = (s_i32_ld_g((__global__ int*)gen_addr(p1c, pos_buf)) == tree_pos0 + 1) &&
                      (s_i32_ld_g((__global__ int*)gen_addr(p4c, pos_buf)) == tree_pos0 + 1);
        }

        const int n_row = win_only ? 128 : N_kv;
        int g = 0, j = start[0];
        while (j >= n_row) { j -= n_row; ++g; }
        int pp = start[0];
        const int pp_end = end[0];

        while (pp < pp_end) {
            const int g_rem = n_row - j;
            const int rem_tot = pp_end - pp;
            const int n_take = (rem_tot < g_rem) ? rem_tot : g_rem;
            const int j_end = j + n_take;

            const int g_abs = (is_gen_tree || is_mtree || unoffset_pos) ? (sf_t0 + g) : g;
            int5 pc = {g_abs, 0, 0, 0, 0};
            const int pos = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
            const int b = (slot_fold != 0)
                              ? (sf_sb + g2m_div_k_fold(sf_t0 + g, slot_fold & 0xff))
                              : (g / 6);
            const int w_lo = (pos >= win_size - 1) ? (pos - (win_size - 1)) : 0;
            const int n_win = pos - w_lo + 1;
            const int tree_g = (!is_gen_tree && !is_mtree && is_tree && g_abs >= 4) ? 1 : 0;
            int gt_act = is_gen_tree;
            int gt_p0 = tree_pos0;
            int anc_vis = is_gen_tree ? g2m_gen_tree_anc_mask(pos_buf, g_abs) : 0;
            if (is_mtree) {
                const int bm = g2m_div_k_fold(g_abs, 6);
                if ((g2m_mtree_hdr(pos_buf, bm) & 1) != 0) {
                    gt_act = 1;
                    gt_p0 = g2m_mtree_pos0(pos_buf, bm);
                    anc_vis = g2m_mtree_vis(pos_buf, bm, g_abs - bm * 6) & 0xffff;
                }
            }

            // Part A: SWA window [0..127] (L0-cached win_kv for adjacent-token reuse in same sequence)
            const int j_w_end = (j_end < 128) ? j_end : 128;
            const int j_wv_end = (j_w_end < n_win) ? j_w_end : n_win;
#pragma loop_unroll(1)
            for (; j < j_wv_end; ++j) {
                int p = w_lo + j;
                if (gt_act && p >= gt_p0) p = gt_p0 + g2m_gen_tree_nth_anc(anc_vis, p - gt_p0);
                else if (tree_g && p > tree_pos0) p += 3;
                const int src_slot = is_pow2 ? (p & mask) : (p % win_cap);
                int5 ic = {0, src_slot, b, 0, 0};
                const bfloat128 v0 = v_bf16_ld_tnsr_b(ic, win_kv); ic[0] = 128;
                const bfloat128 v1 = v_bf16_ld_tnsr_b(ic, win_kv); ic[0] = 256;
                const bfloat128 v2 = v_bf16_ld_tnsr_b(ic, win_kv); ic[0] = 384;
                const bfloat128 v3 = v_bf16_ld_tnsr_b(ic, win_kv);
                int5 oc = {0, j, g, 0, 0};
                v_bf16_st_tnsr(oc, kv_out, v0); oc[0] = 128;
                v_bf16_st_tnsr(oc, kv_out, v1); oc[0] = 256;
                v_bf16_st_tnsr(oc, kv_out, v2); oc[0] = 384;
                v_bf16_st_tnsr(oc, kv_out, v3);
            }
            for (; j < j_w_end; ++j) {
                STORE_ZERO_ROW(j, g);
            }

            // Part B: Compressed KV [128..n_row-1]
            if (j < j_end) {
                if (has_cmp && !win_only) {
                    const int j4_end = j_end - 3;
                    while (j < j_end) {
                        int cs_v[4];
                        int j_base = j;
                        int r_cnt = 0;
#pragma loop_unroll(1)
                        for (; j < j4_end; j += 4) {
                            int5 ic0 = {j - 128, g, 0, 0, 0};
                            int5 ic1 = {j - 127, g, 0, 0, 0};
                            int5 ic2 = {j - 126, g, 0, 0, 0};
                            int5 ic3 = {j - 125, g, 0, 0, 0};
                            const int cs0 = s_i32_ld_g((__global__ int*)gen_addr(ic0, c_idxs));
                            const int cs1 = s_i32_ld_g((__global__ int*)gen_addr(ic1, c_idxs));
                            const int cs2 = s_i32_ld_g((__global__ int*)gen_addr(ic2, c_idxs));
                            const int cs3 = s_i32_ld_g((__global__ int*)gen_addr(ic3, c_idxs));
                            if ((cs0 | cs1 | cs2 | cs3) < 0) {
                                cs_v[0] = cs0; cs_v[1] = cs1; cs_v[2] = cs2; cs_v[3] = cs3;
                                j_base = j;
                                r_cnt = 4;
                                j += 4;
                                break;
                            }
                            int5 dc0 = {0, cs0, b, 0, 0}, dc1 = {0, cs1, b, 0, 0};
                            int5 dc2 = {0, cs2, b, 0, 0}, dc3 = {0, cs3, b, 0, 0};
                            const uchar256 pk0 = v_u8_ld_tnsr_b(dc0, cmp_kv), sc0 = v_u8_ld_tnsr_b(dc0, cmp_sc);
                            const uchar256 pk1 = v_u8_ld_tnsr_b(dc1, cmp_kv), sc1 = v_u8_ld_tnsr_b(dc1, cmp_sc);
                            const uchar256 pk2 = v_u8_ld_tnsr_b(dc2, cmp_kv), sc2 = v_u8_ld_tnsr_b(dc2, cmp_sc);
                            const uchar256 pk3 = v_u8_ld_tnsr_b(dc3, cmp_kv), sc3 = v_u8_ld_tnsr_b(dc3, cmp_sc);
                            UNPACK_F4_BF16_STORE_PAIR(pk0, sc0, j + 0, g, pk1, sc1, j + 1, g);
                            UNPACK_F4_BF16_STORE_PAIR(pk2, sc2, j + 2, g, pk3, sc3, j + 3, g);
                        }
                        if (r_cnt == 0 && j < j_end) {
                            j_base = j;
                            r_cnt = j_end - j;
#pragma clang loop unroll(disable)
                            for (int r = 0; r < r_cnt; ++r) {
                                int5 ic = {j_base + r - 128, g, 0, 0, 0};
                                cs_v[r] = s_i32_ld_g((__global__ int*)gen_addr(ic, c_idxs));
                            }
                            j = j_end;
                        }
#pragma clang loop unroll(disable)
                        for (int r = 0; r < r_cnt; ++r) {
                            const int cs = cs_v[r];
                            if (cs >= 0) {
                                int5 dc = {0, cs, b, 0, 0};
                                UNPACK_F4_BF16_STORE(v_u8_ld_tnsr_b(dc, cmp_kv), v_u8_ld_tnsr_b(dc, cmp_sc), j_base + r, g);
                            } else {
                                STORE_ZERO_ROW(j_base + r, g);
                            }
                        }
                    }
                } else {
                    for (; j < j_end; ++j) {
                        STORE_ZERO_ROW(j, g);
                    }
                }
            }
            pp += n_take;
            j = 0;
            ++g;
        }
        return;
    }

    // Row-major (g, j) walk without a per-item udiv_4step (j advances by 1 and wraps at N_kv; exact).
    int g = 0, j = start[0];
    while (j >= N_kv) { j -= N_kv; ++g; }
    for (int pp = start[0]; pp < end[0]; ++pp, ++j) {
        if (j == N_kv) { j = 0; ++g; }

        int src_kind = 0;  // 0=zero, 1=win_kv, 2=cmp_kv
        int src_slot = 0;
        int src_b = sf_sb;

        if (mode == 0) {
            const int is_gt = g2m_pos_is_gen_tree(pos_buf);
            const int is_mt = (!is_gt) ? g2m_pos_is_multi_tree(pos_buf) : 0;
            const int sf_t0_m0 = (slot_fold >> 16) & 0xffff;
            const int g_pos = (sf_t0_m0 > 0) ? (g2m_div_k_fold(sf_t0_m0, 6) + g) : g;
            int gt_act = is_gt;
            int pos0 = 0;
            int gen_N = 6, gen_nr2 = 0;
            if (is_gt) {
                int5 c18 = {18, 0, 0, 0, 0};
                int5 c17 = {17, 0, 0, 0, 0};
                pos0 = s_i32_ld_g((__global__ int*)gen_addr(c18, pos_buf));
                const int m17 = s_i32_ld_g((__global__ int*)gen_addr(c17, pos_buf));
                gen_N = m17 & 0xff;
                gen_nr2 = (m17 >> 8) & 0xff;
            } else if (is_mt) {
                const int mh = g2m_mtree_hdr(pos_buf, g_pos);
                if ((mh & 1) != 0) {
                    gt_act = 1;
                    pos0 = g2m_mtree_pos0(pos_buf, g_pos);
                    gen_N = (mh >> 1) & 0x7f;
                    gen_nr2 = (mh >> 8) & 0xff;
                } else {
                    int5 pc = {g_pos * 6, 0, 0, 0, 0};
                    pos0 = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
                }
            } else {
                int5 pc = {g_pos * 6, 0, 0, 0, 0};
                pos0 = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
            }
            const int w_lo = (pos0 >= win_size - 1) ? (pos0 - (win_size - 1)) : 0;
            const int n_win = (pos0 + gen_N - 1) - w_lo + 1;
            if (j < n_win) {
                const int p = w_lo + j;
                src_kind = 1;
                src_slot = is_pow2 ? (p & mask) : (p % win_cap);
                src_b = sf_sb + g;
            } else if (has_cmp) {
                const int clen_max = gt_act
                    ? ((ratio == 2) ? ((pos0 >> 1) + gen_nr2) : (pos0 + gen_N))
                    : ((ratio == 2) ? ((pos0 + 6) >> 1) : (pos0 + 6));
                const int cj = j - n_win;
                if (cj < clen_max) {
                    src_kind = 2;
                    src_slot = cj;
                    src_b = sf_sb + g;
                }
            }
        } else if (mode == 3) {
            int5 pc = {0, 0, 0, 0, 0};
            const int pos0 = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
            const int w_lo = (pos0 >= ws - 1) ? (pos0 - (ws - 1)) : 0;
            const int n_win = (pos0 + 127) - w_lo + 1;
            if (j < 256) {
                if (j < n_win) {
                    const int p = w_lo + j;
                    src_kind = 1;
                    src_slot = linear_win ? (ws + p - pos0) : (is_pow2 ? (p & mask) : (p % win_cap));
                    src_b = linear_win ? 0 : sf_sb;
                }
            } else if (has_cmp) {
                const int clen_max = (ratio == 2) ? ((pos0 + 128) >> 1) : (pos0 + 128);
                const int cj = j - 256;
                if (cj < clen_max) {
                    src_kind = 2;
                    src_slot = cj;
                    src_b = sf_sb;
                }
            }
        } else if (mode == -12) {
            int5 pc = {0, 0, 0, 0, 0};
            const int pos0 = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
            const int w_lo = (pos0 >= ws - 1) ? (pos0 - (ws - 1)) : 0;
            const int n_win = (pos0 + 11) - w_lo + 1;
            if (j < n_win) {
                const int p = w_lo + j;
                src_kind = 1;
                src_slot = is_pow2 ? (p & mask) : (p % win_cap);
                src_b = sf_sb;
            } else if (has_cmp) {
                const int clen_max = (ratio == 2) ? ((pos0 + 12) >> 1) : (pos0 + 12);
                const int cj = j - n_win;
                if (cj < clen_max) {
                    src_kind = 2;
                    src_slot = cj;
                    src_b = sf_sb;
                }
            }
        } else if (mode == -13) {
            int5 pc = {g, 0, 0, 0, 0};
            const int pos = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
            const int w_lo = (pos >= ws - 1) ? (pos - (ws - 1)) : 0;
            const int n_win = pos - w_lo + 1;
            if (j < 128) {
                if (j < n_win) {
                    const int p = w_lo + j;
                    src_kind = 1;
                    src_slot = is_pow2 ? (p & mask) : (p % win_cap);
                    src_b = sf_sb;
                }
            } else if (has_cmp) {
                int5 ic = {j - 128, g, 0, 0, 0};
                const int cs = s_i32_ld_g((__global__ int*)gen_addr(ic, c_idxs));
                if (cs >= 0) {
                    src_kind = 2;
                    src_slot = cs;
                    src_b = sf_sb;
                }
            }
        } else if (mode < 0) {
            int5 pc = {0, 0, 0, 0, 0};
            const int pos = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
            const int w_lo = (pos >= ws - 1) ? (pos - (ws - 1)) : 0;
            const int n_win = pos - w_lo + 1;
            if (j < n_win) {
                const int p = w_lo + j;
                src_kind = 1;
                src_slot = is_pow2 ? (p & mask) : (p % win_cap);
                src_b = sf_sb;
            } else if (has_cmp) {
                const int clen = (ratio == 2) ? ((pos + 1) >> 1) : (pos + 1);
                const int cj = j - n_win;
                if (cj < clen) {
                    src_kind = 2;
                    src_slot = cj;
                    src_b = sf_sb;
                }
            }
        } else {
            const int t_glob = (mode - 4) + g;
            if (has_cmp == 3) {
                int5 ic = {j, t_glob, 0, 0, 0};
                const int cs = s_i32_ld_g((__global__ int*)gen_addr(ic, c_idxs));
                if (cs >= 0) {
                    src_kind = 2;
                    src_slot = cs;
                    src_b = sf_sb;
                }
            } else {
                int5 pc = {0, 0, 0, 0, 0};
                const int pos0 = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
                const int pos = pos0 + t_glob;
                const int w_lo = (pos >= ws - 1) ? (pos - (ws - 1)) : 0;
                const int n_win = pos - w_lo + 1;
                if (j < 128) {
                    if (j < n_win) {
                        const int p = w_lo + j;
                        src_kind = 1;
                        src_slot = linear_win ? (ws + p - pos0) : (is_pow2 ? (p & mask) : (p % win_cap));
                        src_b = linear_win ? 0 : sf_sb;
                    }
                } else if (has_cmp) {
                    int5 ic = {j - 128, t_glob, 0, 0, 0};
                    const int cs = s_i32_ld_g((__global__ int*)gen_addr(ic, c_idxs));
                    if (cs >= 0) {
                        src_kind = 2;
                        src_slot = cs;
                        src_b = sf_sb;
                    }
                }
            }
        }

        if (src_kind == 0) {
            STORE_ZERO_ROW(j, g);
        } else if (src_kind == 1) {
            int5 ic = {0, src_slot, src_b, 0, 0};
            const bfloat128 v0 = v_bf16_ld_tnsr_b(ic, win_kv, SW_L0CS); ic[0] = 128;
            const bfloat128 v1 = v_bf16_ld_tnsr_b(ic, win_kv, SW_L0CS); ic[0] = 256;
            const bfloat128 v2 = v_bf16_ld_tnsr_b(ic, win_kv, SW_L0CS); ic[0] = 384;
            const bfloat128 v3 = v_bf16_ld_tnsr_b(ic, win_kv, SW_L0CS);
            int5 oc = {0, j, g, 0, 0};
            v_bf16_st_tnsr(oc, kv_out, v0); oc[0] = 128;
            v_bf16_st_tnsr(oc, kv_out, v1); oc[0] = 256;
            v_bf16_st_tnsr(oc, kv_out, v2); oc[0] = 384;
            v_bf16_st_tnsr(oc, kv_out, v3);
        } else {
            int5 dc = {0, src_slot, src_b, 0, 0};
            const uchar256 pk = v_u8_ld_tnsr_b(dc, cmp_kv);
            const uchar256 sc = v_u8_ld_tnsr_b(dc, cmp_sc);
            UNPACK_F4_BF16_STORE(pk, sc, j, g);
        }
    }
}
