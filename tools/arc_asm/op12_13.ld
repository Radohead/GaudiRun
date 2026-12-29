/* SPDX-License-Identifier: Apache-2.0
 * Linker script pinning OPCODE 12/13 extension at VMA 0x40006400
 * (inside verified zeroed HBM region [0x400062D0..0x40038000)).
 */
ENTRY(_op12_13_entry)
SECTIONS
{
  . = 0x40006400;
  .text : { *(.text*) }
  /DISCARD/ : { *(.comment) *(.note*) *(.ARM.*) *(.eh_frame*) *(.ARC.*) }
}
