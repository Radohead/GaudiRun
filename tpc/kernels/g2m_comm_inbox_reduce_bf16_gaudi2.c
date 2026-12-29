// SPDX-License-Identifier: Apache-2.0
// Deterministic FP32-accumulated 24-core TPC VPU BF16 reduction (2..8 ranks).
// Used for both 1-RTT Direct-Inbox (<=128 KiB) and K=2 double-buffered stage slices (>128 KiB).
// Tensors:
//   in_send:  BF16 [cols, 1] (dim 0 fastest = element count)
//   in_inbox: BF16 [row_stride_elems, num_rows]
//   out_recv: BF16 [cols, 1]
// SRFs:
//   world_size: rank count in [2, 8]
//   rank:       local rank in [0, world_size)
//   slot_base:  row offset inside in_inbox = slot_or_bank * (world_size - 1)
// Grid: {ceil(cols / 128), 1, 1, 1, 1}, split along dim 0 across up to 24 TPCs.
// Sums strictly in canonical ascending rank order 0..world_size-1 in FP32 VRF
// (split into branch-free 0..rank-1, rank, rank+1..world_size-1 phases for peak VLIW throughput)
// before rounding once to BF16 -> 0-ULP bit-exact across all ranks.
// All tensor loads finish strictly before st_tnsr to out_recv (Pitfall #24A & in-place safe).
void main(tensor in_send, tensor in_inbox, tensor out_recv,
          int world_size, int rank, int slot_base) {
    const int5 idx_start = get_index_space_offset();
    const int5 idx_end   = idx_start + get_index_space_size();
    const int cols       = get_dim_size(in_send, 0);

    for (int tile = idx_start[0]; tile < idx_end[0]; ++tile) {
        const int c = tile * 128;
        if (c >= cols) break;

        float64 acc_lo = v_f32_mov_b(0.0f);
        float64 acc_hi = v_f32_mov_b(0.0f);
        const int5 send_coord = {c, 0, 0, 0, 0};

        // Phase 1: ranks 0 .. rank - 1 (peer_slot == r)
        for (int r = 0; r < rank; ++r) {
            const int5 in_coord = {c, slot_base + r, 0, 0, 0};
            const bfloat128 x_bf = v_bf16_ld_tnsr_b(in_coord, in_inbox);
            const float128 x_f = v_convert_bf16_to_f32_all_b(x_bf);
            acc_lo = v_f32_add_b(acc_lo, x_f.v1);
            acc_hi = v_f32_add_b(acc_hi, x_f.v2);
        }

        // Phase 2: local rank
        {
            const bfloat128 x_bf = v_bf16_ld_tnsr_b(send_coord, in_send);
            const float128 x_f = v_convert_bf16_to_f32_all_b(x_bf);
            acc_lo = v_f32_add_b(acc_lo, x_f.v1);
            acc_hi = v_f32_add_b(acc_hi, x_f.v2);
        }

        // Phase 3: ranks rank + 1 .. world_size - 1 (peer_slot == r - 1)
        for (int r = rank + 1; r < world_size; ++r) {
            const int5 in_coord = {c, slot_base + (r - 1), 0, 0, 0};
            const bfloat128 x_bf = v_bf16_ld_tnsr_b(in_coord, in_inbox);
            const float128 x_f = v_convert_bf16_to_f32_all_b(x_bf);
            acc_lo = v_f32_add_b(acc_lo, x_f.v1);
            acc_hi = v_f32_add_b(acc_hi, x_f.v2);
        }

        const bfloat128 y_bf = v_convert_f32_to_bf16_all_b((float128){acc_lo, acc_hi});
        v_bf16_st_tnsr(send_coord, out_recv, y_bf);
    }
}
