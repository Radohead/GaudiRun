/* SPDX-License-Identifier: Apache-2.0
 * Target binding for SynapseAI 1.24.1-482 eng_tpc_cmpt.bin (OPCODE 12/13).
 * Register & DCCM constants verified by arc-linux-gnu-objdump disassembly.
 */
    .equ ENG_IS_TPC,          1
    .equ DCCM_DMA_STATE,      0x80002638

    /* Direct register macros (GNU binutils 2.42 arc-as treats .equ reg names as symbols). */
    .macro ADD3_RB dst, idx
        add3    \dst, r17, \idx
    .endm
    .macro LD_CI dst, off
        ld      \dst, [r19, \off]
    .endm
    .macro LD_CQ dst, off
        ld      \dst, [r22, \off]
    .endm
    .macro ST_CQ_PI src
        st      \src, [r22, 52]
    .endm

    .include "op12_13_common.inc"
