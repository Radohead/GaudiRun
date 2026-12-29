// SPDX-License-Identifier: Apache-2.0
// Deterministic canonical-order 24-core TPC VPU FP32 reduction (2..8 ranks).
// Used for both 1-RTT Direct-Inbox (<=128 KiB) and K=2 double-buffered stage slices (>128 KiB).
// Tensors:
//   in_send:  F32 [cols, 1] (dim 0 fastest = element count)
//   in_stage: F32 [row_stride_elems, num_rows]
//   out_recv: F32 [cols, 1]
// SRFs:
//   world_size: rank count in [2, 8]
//   rank:       local rank in [0, world_size)
//   slot_base:  row offset inside in_stage = slot_or_bank * (world_size - 1)
// Grid: {ceil(cols / 64), 1, 1, 1, 1}, split along dim 0 across up to 24 TPCs.
// Seeds from rank 0 and sums strictly in canonical ascending order 1..world_size-1 in FP32 VRF
// -> 0-ULP bit-exact vs (((x[0] + x[1]) + ... ) + x[W-1]) across all ranks (including -0.0f & cancellation).
// All tensor loads finish strictly before st_tnsr to out_recv (Pitfall #24A & in-place safe).
void main(tensor in_send, tensor in_stage, tensor out_recv,
          int world_size, int rank, int slot_base) {
    const int5 idx_start = get_index_space_offset();
    const int5 idx_end   = idx_start + get_index_space_size();
    const int cols       = get_dim_size(in_send, 0);

    for (int tile = idx_start[0]; tile < idx_end[0]; ++tile) {
        const int c = tile * 64;
        if (c >= cols) break;

        const int5 send_coord = {c, 0, 0, 0, 0};
        float64 acc;
        if (rank == 0) {
            acc = v_f32_ld_tnsr_b(send_coord, in_send);
            for (int r = 1; r < world_size; ++r) {
                const int5 in_coord = {c, slot_base + (r - 1), 0, 0, 0};
                acc = v_f32_add_b(acc, v_f32_ld_tnsr_b(in_coord, in_stage));
            }
        } else {
            const int5 c0 = {c, slot_base, 0, 0, 0};
            acc = v_f32_ld_tnsr_b(c0, in_stage);
            for (int r = 1; r < rank; ++r) {
                const int5 in_coord = {c, slot_base + r, 0, 0, 0};
                acc = v_f32_add_b(acc, v_f32_ld_tnsr_b(in_coord, in_stage));
            }
            acc = v_f32_add_b(acc, v_f32_ld_tnsr_b(send_coord, in_send));
            for (int r = rank + 1; r < world_size; ++r) {
                const int5 in_coord = {c, slot_base + (r - 1), 0, 0, 0};
                acc = v_f32_add_b(acc, v_f32_ld_tnsr_b(in_coord, in_stage));
            }
        }
        v_f32_st_tnsr(send_coord, out_recv, acc);
    }
}
