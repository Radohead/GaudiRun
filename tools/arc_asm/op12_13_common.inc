/* SPDX-License-Identifier: Apache-2.0
 * Shared parameterized ARCv2 HS (archs, little-endian) extension for
 * SynapseAI 1.24.1-482 Engine ARC firmware (`eng_tpc_cmpt.bin`, `eng_mme_cmpt.bin`).
 *
 * Placement: VMA 0x40006400 (linked via op12_13.ld; >202 KiB zeroed HBM headroom).
 * Entry:     Patched 4-byte branch at 0x40006018 inside the silicon-verified
 *            Level 1 v2 trampoline (opcodes 5, 9, 10, 11 remain byte-for-byte
 *            identical to the Level 1 m0-verified image).
 *
 * Registers live on entry (verified against 1.24.1-482 disassembly):
 *   r0   = command word0 (must remain intact unless clearing yield bit on mismatch)
 *   r1   = cmd_type (4-bit opcode)
 *   r12  = current Static ECB byte offset (advance by 8 or 12 on completion)
 *   r14  = loop-yield flag (owned by stock_fifo_full_vma)
 *   r15  = pointer to current command word0
 *   sp   = 0x4003b800 (HBM stack; NEVER modify — TPC reads eng_id from [sp, 0x5c])
 *   REG_CQ_STATE = r22 (TPC) / r20 (MME)
 *   REG_CI_BASE  = r19 (TPC) / r17 (MME)
 *   REG_RB_BASE  = r17 (TPC) / r22 (MME)  ([REG_RB_BASE + idx*8 + 212/216] = recipe_base[idx])
 *
 * DCCM layout (32 KiB, 0x80000000..0x80007FFF, zero stock collision):
 *   0x80003000..0x80006FFF : pred_cache (64 x 256 B = 16 KiB)
 *   0x80007E00..0x80007EFF : sob_exp[0..127] (uint16_t)
 *   0x80007F00..0x80007F0F : MOE_DISPATCH resume cursor (cursor_e, active_flag,
 *                            dispatched_cnt, last_overflow_fired)
 *   0x80007F10..0x80007F2B : Saved r4..r10 scratch area (28 B; keeps HBM sp untouched)
 *
 * Implemented opcodes:
 *   OPCODE 12 (0xC) — ECB_CMD_LOAD_PRED_HBM (8 B, zero SRAM):
 *     word0: cmd_type:4 | yield:1 | reset_sobs:1 | use_region5:1 | rsv:1 |
 *            cpu_index:8 | num_lines_m1:6 | dst_line_slot:6 | addr_index:3 | rsv:1
 *     word1: hbm_byte_off (256 B aligned; bounded within 256 MiB HBM window)
 *
 *   OPCODE 13 (0xD) — ECB_CMD_MOE_DISPATCH (12 B, read-only (e x tier) table, zero WAR):
 *     word0: cmd_type:4 | yield:1 | mode:2 | num_tiers_m1:3 | cpu_index:8 |
 *            e_count_m1:9 | addr_index:3 | entry_size_256:1 | has_sob_inc:1
 *     word1: table_off (64 B aligned offset inside recipe_base[addr_index])
 *     word2: m_cap:12 | sob_slot:7 | sob_inc_per_job:5 | pred_slot_base:8
 *
 *   G2-BUG-55 safety: OPCODE 13 never sets swtc=1 mid-stream. Callers append an
 *   epilogue STATIC_DESC_V2(yield=1) with PACKET_NOP(swtc=1) and fill every idle
 *   engine in the cluster with PACKET_NOP(swtc=1).
 */

    .equ ECB_CMD_LOAD_PRED_HBM,  12
    .equ ECB_CMD_MOE_DISPATCH,   13

    .equ AUX_HBM2_LSB_ADDR,      0x80000160
    .equ AUX_HBM2_MSB_ADDR,      0x80000164
    .equ AUX_HBM2_OFFSET,        0x80000178
    .equ AUX_DMA_CH_ID,          0x00000d01
    .equ AUX_DMA_SRC,            0x00000d02
    .equ AUX_DMA_DST,            0x00000d04
    .equ AUX_DMA_SIZE,           0x00000d07
    .equ AUX_DMA_STATUS,         0x00000d20
    .equ AUX_DMA_ACK,            0x00000d40

    .equ ARC_REGION5_BASE,       0x50000000
    .equ ARC_REGION6_BASE,       0x60000000
    .equ ARC_HBM_WIN_BYTES,      0x10000000

    .equ DCCM_PRED_CACHE,        0x80003000
    .equ DCCM_PRED_CACHE_END,    0x80007000
    .equ DCCM_SOB_EXP,           0x80007e00
    .equ DCCM_SOB_EXP_END,       0x80007f00
    .equ DCCM_MOE_CURSOR,        0x80007f00
    .equ DCCM_MOE_SAVE_REGS,     0x80007f10

    .equ CQ_PTR_LO_OFF,          0x10
    .equ CQ_SIZE_OFF,            0x18
    .equ CQ_PUSH_OFF,            0x1c
    .equ CQ_PI_OFF,              52
    .equ RB_ARRAY_OFF,           212

    .equ PRED_HDR_SIZE,          64
    .equ PRED_HDR_DESC_BYTES,    16
    .equ PRED_HDR_OV_OFF,        20
    .equ PRED_HDR_OV_BYTES,      24
    .equ PRED_HDR_OV_CREDITS,    28

    .macro LOAD_ENG_ID dst
    .if ENG_IS_TPC
        ld_s    \dst, [sp, 0x5c]
        ldb     \dst, [\dst, -6]
    .else
        ldb     \dst, [0x4003a005]
    .endif
    .endm

    .text
    .align 4
    .global _op12_13_entry
_op12_13_entry:
    cmp_s   r1, ECB_CMD_LOAD_PRED_HBM
    beq     .L_op12_load_pred_hbm
    cmp_s   r1, ECB_CMD_MOE_DISPATCH
    beq     .L_op13_moe_dispatch
    b       _sym_stock_unexp

/* =========================================================================
 * OPCODE 12: LOAD_PRED_HBM (8 B)
 * ========================================================================= */
.L_op12_load_pred_hbm:
    /* Engine filter: cpu_index = word0[15:8] */
    LOAD_ENG_ID r1
    lsr     r2, r0, 8
    and     r2, r2, 0xff
    breq.nt r1, r2, .L_op12_match
    cmp_s   r2, 0xfe
    beq     .L_op12_match
    bclr_s  r0, r0, 4
    st_s    r0, [r15, 0]
    add     r12, r12, 8
    b       _sym_stock_unexp

.L_op12_match:
    /* Compute transfer size in bytes: ((word0[21:16]) + 1) << 8 (256..16384 B). */
    lsr     r2, r0, 16
    bmsk    r2, r2, 5
    add_s   r2, r2, 1
    asl     r2, r2, 8               /* r2 = num_bytes */

    /* Validate dst_line_slot + num_lines <= 64 (never overflow pred_cache). */
    lsr     r1, r0, 22
    bmsk    r1, r1, 5
    asl     r1, r1, 8               /* r1 = dst_off */
    add     r3, r1, r2
    brls.nt r3, 0x4000, 1f
    b       .L_op12_done
1:

    /* Validate hbm_byte_off is 256 B aligned (bitwise AND via tst, NOT single-bit btst!). */
    ld_s    r3, [r15, 4]            /* r3 = hbm_byte_off */
    tst     r3, 255
    bne     .L_op12_done

    /* Branch on use_region5 (word0 bit 6). */
    bbit0.nt r0, 6, 1f
    b       .L_op12_region5
1:

    /* Dynamic ARC_REGION6_HBM2 path: map 64-bit recipe_base[addr_index] + hbm_byte_off. */
    lsr     r1, r0, 28
    bmsk    r1, r1, 2               /* addr_index (0..7) */
    ADD3_RB r1, r1
    ld      r13, [r1, RB_ARRAY_OFF]     /* lo32 */
    ld      r1,  [r1, RB_ARRAY_OFF + 4] /* hi32 */
    add     r13, r13, r3                /* eff_lo = lo32 + hbm_byte_off */
    brhs.nt r13, r3, .L_op12_no_carry
    add     r1, r1, 1                   /* hi32 += carry */
.L_op12_no_carry:
    /* Guard against crossing a 256 MiB HBM2 window boundary. */
    and     r3, r13, 0x0fffffff         /* r3 = win_off */
    add     r2, r3, r2                  /* end_off = win_off + num_bytes */
    brls.nt r2, ARC_HBM_WIN_BYTES, 1f
    b       .L_op12_done
1:

    /* Check/update AUX_HBM2_LSB_ADDR, AUX_HBM2_MSB_ADDR, AUX_HBM2_OFFSET. */
    lsr     r13, r13, 28                /* desired lsb (bits [31:28]) */
    and     r13, r13, 0xf
    lr      r2, [AUX_HBM2_LSB_ADDR]
    brne.nt r2, r13, .L_op12_prog_hbm2
    lr      r2, [AUX_HBM2_MSB_ADDR]
    brne.nt r2, r1, .L_op12_prog_hbm2
    lr      r2, [AUX_HBM2_OFFSET]
    breq.nt r2, 0, .L_op12_hbm2_ready

.L_op12_prog_hbm2:
    sr      r13, [AUX_HBM2_LSB_ADDR]
    sr      r1,  [AUX_HBM2_MSB_ADDR]
    mov     r2, 0
    sr      r2,  [AUX_HBM2_OFFSET]
    lr      r2,  [AUX_HBM2_MSB_ADDR]    /* readback barrier */

.L_op12_hbm2_ready:
    mov     r2, ARC_REGION6_BASE
    add     r13, r3, r2                 /* src_arc_addr = 0x60000000 + win_off */
    b       .L_op12_maybe_reset_sobs

.L_op12_region5:
    /* Direct ARC_REGION5 (hbm_shared 0x50000000) path: guard overflow & 256 MiB bound. */
    add     r1, r3, r2
    brlo.nt r1, r3, .L_op12_done
    brhi.nt r1, ARC_HBM_WIN_BYTES, .L_op12_done
    mov     r2, ARC_REGION5_BASE
    add     r13, r3, r2                 /* src_arc_addr = 0x50000000 + hbm_byte_off */

.L_op12_maybe_reset_sobs:
    /* Optional reset_sobs (word0 bit 5): zero DCCM sob_exp[0..127]. */
    bbit0.nt r0, 5, .L_op12_do_dma
    mov     r1, DCCM_SOB_EXP
    mov     r2, DCCM_SOB_EXP_END
    mov_s   r3, 0
.L_op12_zero_sob:
    st.ab   r3, [r1, 4]
    brlo.nt r1, r2, .L_op12_zero_sob

.L_op12_do_dma:
    /* Issue synchronous DMA Ch1 from HBM (r13) -> DCCM pred_cache (matching L1 protocol). */
    mov     r3, DCCM_DMA_STATE
    ld_s    r1, [r3, 8]
    add_s   r1, r1, 1
    bmsk_s  r1, r1, 2
    st      r1, [r3, 8]

    mov_s   r2, 1
    sr      r2, [AUX_DMA_CH_ID]
    sr      r13, [AUX_DMA_SRC]

    lsr     r2, r0, 22
    bmsk    r2, r2, 5
    asl     r2, r2, 8
    mov     r13, DCCM_PRED_CACHE
    add_s   r2, r2, r13
    sr      r2, [AUX_DMA_DST]

    lsr     r2, r0, 16
    bmsk    r2, r2, 5
    add_s   r2, r2, 1
    asl     r2, r2, 8
    sr      r2, [AUX_DMA_SIZE]

    add_s   r1, r1, 8
    mov_s   r2, 1
    asl     r2, r2, r1
    ld_s    r1, [r3, 0]
    tst_s   r1, r2
    bne     .L_op12_dma_clear
.L_op12_dma_poll:
    lr      r13, [AUX_DMA_STATUS]
    tst_s   r13, r2
    beq     .L_op12_dma_poll
    sr      r13, [AUX_DMA_ACK]
    or_s    r1, r1, r13
.L_op12_dma_clear:
    bic_s   r1, r1, r2
    st      r1, [r3, 0]

.L_op12_done:
    add     r12, r12, 8
    b       _sym_stock_unexp

/* =========================================================================
 * OPCODE 13: MOE_DISPATCH (12 B)
 * ========================================================================= */
.L_op13_moe_dispatch:
    /* Engine filter: cpu_index = word0[17:10] */
    LOAD_ENG_ID r1
    lsr     r2, r0, 10
    and     r2, r2, 0xff
    breq.nt r1, r2, .L_op13_match
    cmp_s   r2, 0xfe
    beq     .L_op13_match
    bclr_s  r0, r0, 4
    st_s    r0, [r15, 0]
    add     r12, r12, 12
    b       _sym_stock_unexp

.L_op13_match:
    /* Reject reserved mode == 3 fail-closed. */
    lsr     r1, r0, 5
    and     r1, r1, 3
    brne.nt r1, 3, 1f
    b       .L_op13_skip_no_save
1:

    /* Save r4..r10 in DCCM scratch (keeps HBM sp completely untouched). */
    mov     r1, DCCM_MOE_SAVE_REGS
    st      r4,  [r1, 0]
    st      r5,  [r1, 4]
    st      r6,  [r1, 8]
    st      r7,  [r1, 12]
    st      r8,  [r1, 16]
    st      r9,  [r1, 20]
    st      r10, [r1, 24]

    /* Decode e_count (1..512) into r5. */
    lsr     r5, r0, 18
    bmsk    r5, r5, 8
    add_s   r5, r5, 1

    /* Decode num_tiers (1..8) into r7. */
    lsr     r7, r0, 7
    and     r7, r7, 7
    add_s   r7, r7, 1

    /* Load word2 into r9; compute pred_base = 0x80003000 + pred_slot_base * 256 in r6. */
    ld      r9, [r15, 8]
    lsr     r1, r9, 24
    and     r1, r1, 0xff
    asl     r1, r1, 8
    mov     r6, DCCM_PRED_CACHE
    add     r6, r6, r1

    /* Bounds check: pred_base + 64 + e_count*2 <= DCCM_PRED_CACHE_END (0x80007000). */
    asl     r2, r5, 1
    add     r2, r2, PRED_HDR_SIZE
    add     r2, r6, r2
    brhi.nt r2, DCCM_PRED_CACHE_END, 1f
    b       2f
1:
    b       .L_op13_finish_clear
2:

    /* Compute desc_table_abs_lo = recipe_base[addr_index].lo + table_off in r8. */
    lsr     r1, r0, 27
    and     r1, r1, 7
    ADD3_RB r1, r1
    ld      r8, [r1, RB_ARRAY_OFF]
    ld      r2, [r15, 4]            /* word1 = table_off */
    add     r8, r8, r2

    /* entry_stride = (word0 bit 30) ? 256 : 128 in r10. */
    mov     r10, 128
    bbit0.nt r0, 30, .L_op13_stride_ok
    mov     r10, 256
.L_op13_stride_ok:

    /* Check FIFO-full resume cursor at DCCM_MOE_CURSOR. */
    mov     r3, DCCM_MOE_CURSOR
    ld      r1, [r3, 4]             /* active_flag */
    brne.nt r1, 1, 1f
    b       .L_op13_resume_loop
1:
    breq.nt r1, 2, .L_op13_try_overflow

    /* Fresh invocation: initialize cursor diagnostics. */
    mov_s   r2, 0
    st      r2, [r3, 0]             /* cursor_e = 0 */
    st      r2, [r3, 8]             /* dispatched_cnt = 0 */
    st      r2, [r3, 12]            /* last_overflow_fired = 0 */

    /* If mode == 2 (overflow_guard), pre-scan cnt[0..e_count-1] against m_cap. */
    lsr     r1, r0, 5
    and     r1, r1, 3
    brne.nt r1, 2, 1f
    b       2f
1:
    b       .L_op13_start_fresh_loop
2:

    bmsk    r13, r9, 11             /* r13 = m_cap (word2[11:0]) */
    mov_s   r4, 0
    add     r2, r6, PRED_HDR_SIZE   /* r2 = &cnt[0] */
.L_op13_ov_scan:
    ldh     r1, [r2]
    brhi.nt r1, r13, .L_op13_try_overflow
    add     r2, r2, 2
    add_s   r4, r4, 1
    brlo.nt r4, r5, .L_op13_ov_scan
    b       .L_op13_start_fresh_loop

.L_op13_try_overflow:
    /* Load overflow descriptor offset & size from MoePredHeader. */
    ld      r1, [r6, PRED_HDR_OV_BYTES]
    breq.nt r1, 0, .L_op13_ov_done_flag
    brhi.nt r1, 8191, .L_op13_ov_done_flag

    /* Check Static-CQ 8-entry FIFO free slot before pushing overflow descriptor. */
    LD_CI   r2, 4
    LD_CQ   r13, CQ_PI_OFF
    sub_s   r2, r13, r2
    bmsk_s  r2, r2, 3
    breq.nt r2, 8, .L_op13_yield_overflow

    /* Push overflow_glob descriptor (swtc=0 enforced by host packer). */
    ld      r2, [r6, PRED_HDR_OV_OFF]
    add     r2, r8, r2              /* ptr = desc_table_abs_lo + overflow_off */
    LD_CQ   r3, CQ_PTR_LO_OFF
    st.di   r2, [r3]
    LD_CQ   r3, CQ_SIZE_OFF
    st.di   r1, [r3]
    LD_CQ   r3, CQ_PUSH_OFF
    st.di   0, [r3]
    add_s   r13, r13, 1
    bmsk    r2, r13, 3
    ST_CQ_PI r2

    /* Update DCCM sob_exp[sob_slot] += overflow_credits if has_sob_inc (bit 31). */
    bbit0.nt r0, 31, .L_op13_ov_inc_done
    lsr     r1, r9, 12
    bmsk    r1, r1, 6               /* sob_slot = word2[18:12] */
    mov     r3, DCCM_SOB_EXP
    add1    r3, r3, r1
    ldh     r1, [r3]
    ld      r2, [r6, PRED_HDR_OV_CREDITS]
    add_s   r1, r1, r2
    sth     r1, [r3]

.L_op13_ov_inc_done:
    mov     r3, DCCM_MOE_CURSOR
    mov_s   r2, 1
    st      r2, [r3, 8]             /* dispatched_cnt = 1 */
.L_op13_ov_done_flag:
    mov     r3, DCCM_MOE_CURSOR
    mov_s   r2, 1
    st      r2, [r3, 12]            /* last_overflow_fired = 1 */
    b       .L_op13_finish_clear

.L_op13_yield_overflow:
    mov     r3, DCCM_MOE_CURSOR
    mov_s   r2, 2
    st      r2, [r3, 4]             /* active_flag = 2 (retry overflow) */
    b       .L_op13_restore_and_fifo_full

.L_op13_resume_loop:
    ld      r4, [r3, 0]             /* r4 = saved cursor_e */
    b       .L_op13_loop_check

.L_op13_start_fresh_loop:
    mov_s   r4, 0

.L_op13_loop_check:
    brhs.nt r4, r5, .L_op13_finish_clear

.L_op13_expert_loop:
    /* Load cnt[e] (uint16_t) from pred_cache + 64 + e*2. */
    add1    r1, r6, r4
    ldh     r2, [r1, PRED_HDR_SIZE]
    breq.nt r2, 0, .L_op13_next_expert

    /* Determine tier in [0..num_tiers-1] using monotonic tier_max[0..7] at [r6 + t*2]. */
    mov_s   r1, 0                   /* r1 = tier */
    sub     r13, r7, 1              /* r13 = num_tiers - 1 */
    breq.nt r13, 0, .L_op13_tier_found
.L_op13_tier_scan:
    add1    r3, r6, r1
    ldh     r3, [r3, 0]
    brls.nt r2, r3, .L_op13_tier_found
    add_s   r1, r1, 1
    brlo.nt r1, r13, .L_op13_tier_scan
.L_op13_tier_found:
    /* entry_size check (fail-closed if desc_bytes == 0 or > entry_stride). */
    ld      r2, [r6, PRED_HDR_DESC_BYTES]
    breq.nt r2, 0, .L_op13_next_expert
    brhi.nt r2, r10, .L_op13_next_expert

    /* Check Static-CQ 8-entry FIFO free slot BEFORE pushing descriptor. */
    LD_CI   r3, 4
    LD_CQ   r13, CQ_PI_OFF
    sub_s   r3, r13, r3
    bmsk_s  r3, r3, 3
    breq.nt r3, 8, .L_op13_yield_loop

    /* Compute entry_ptr = desc_table_abs_lo + (e * num_tiers + tier) * entry_stride. */
    mpy     r3, r4, r7
    add     r3, r3, r1
    cmp     r10, 256
    beq     .L_op13_shift_256
    asl     r3, r3, 7
    b       .L_op13_push_entry
.L_op13_shift_256:
    asl     r3, r3, 8
.L_op13_push_entry:
    add     r3, r8, r3              /* r3 = entry_ptr */
    LD_CQ   r1, CQ_PTR_LO_OFF
    st.di   r3, [r1]
    LD_CQ   r1, CQ_SIZE_OFF
    st.di   r2, [r1]
    LD_CQ   r1, CQ_PUSH_OFF
    st.di   0, [r1]
    add_s   r13, r13, 1
    bmsk    r2, r13, 3
    ST_CQ_PI r2

    /* Increment diagnostic dispatched_cnt. */
    mov     r3, DCCM_MOE_CURSOR
    ld      r1, [r3, 8]
    add_s   r1, r1, 1
    st      r1, [r3, 8]

    /* Update DCCM sob_exp[sob_slot] += sob_inc_per_job if has_sob_inc (bit 31). */
    bbit0.nt r0, 31, .L_op13_next_expert
    lsr     r1, r9, 12
    bmsk    r1, r1, 6               /* sob_slot = word2[18:12] */
    mov     r3, DCCM_SOB_EXP
    add1    r3, r3, r1
    ldh     r1, [r3]
    lsr     r2, r9, 19
    bmsk    r2, r2, 4               /* sob_inc_per_job = word2[23:19] (0..31) */
    add_s   r1, r1, r2
    sth     r1, [r3]

.L_op13_next_expert:
    add_s   r4, r4, 1
    brlo.nt r4, r5, .L_op13_expert_loop

.L_op13_finish_clear:
    mov     r3, DCCM_MOE_CURSOR
    mov_s   r2, 0
    st      r2, [r3, 0]             /* cursor_e = 0 */
    st      r2, [r3, 4]             /* active_flag = 0 */

    /* Restore r4..r10 and advance ECB cursor r12 by 12 B. */
    mov     r1, DCCM_MOE_SAVE_REGS
    ld      r4,  [r1, 0]
    ld      r5,  [r1, 4]
    ld      r6,  [r1, 8]
    ld      r7,  [r1, 12]
    ld      r8,  [r1, 16]
    ld      r9,  [r1, 20]
    ld      r10, [r1, 24]
.L_op13_skip_no_save:
    add     r12, r12, 12
    b       _sym_stock_unexp

.L_op13_yield_loop:
    mov     r3, DCCM_MOE_CURSOR
    st      r4, [r3, 0]             /* save next expert index */
    mov_s   r2, 1
    st      r2, [r3, 4]             /* active_flag = 1 (resume loop) */
.L_op13_restore_and_fifo_full:
    mov     r1, DCCM_MOE_SAVE_REGS
    ld      r4,  [r1, 0]
    ld      r5,  [r1, 4]
    ld      r6,  [r1, 8]
    ld      r7,  [r1, 12]
    ld      r8,  [r1, 16]
    ld      r9,  [r1, 20]
    ld      r10, [r1, 24]
    b       _sym_stock_fifo_full
