/* SPDX-License-Identifier: Apache-2.0
 * 4-byte redirect stub replacing fallback `b stock_unexp_vma` at 0x40006018
 * inside the Level 1 silicon-verified trampoline.
 */
    .text
    .align 2
    .global _redirect_entry
_redirect_entry:
    b   _op12_13_entry
