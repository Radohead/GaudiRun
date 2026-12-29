/* SPDX-License-Identifier: Apache-2.0
 * Target binding for SynapseAI 1.24.1-482 eng_mme_cmpt.bin (OPCODE 12/13).
 * Register & DCCM constants verified by arc-linux-gnu-objdump disassembly.
 */
    .equ ENG_IS_TPC,          0
    .equ DCCM_DMA_STATE,      0x800020a0

    /* Direct register macros (GNU binutils 2.42 arc-as treats .equ reg names as symbols). */
    .macro ADD3_RB dst, idx
        add3    \dst, r22, \idx
    .endm
    .macro LD_CI dst, off
        ld      \dst, [r17, \off]
    .endm
    .macro LD_CQ dst, off
        ld      \dst, [r20, \off]
    .endm
    .macro ST_CQ_PI src
        st      \src, [r20, 52]
    .endm

    .include "op12_13_common.inc"
