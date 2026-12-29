# Direct table-free Gaudi2 TPC kernels compiled to ELF .o (loaded directly into SCAL hbm_binary)
# plus .s assembly outputs audited by tools/check_direct_kernels.sh for zero LOOKUP/CALC_FP_SPECIAL.
find_program(TPC_COMPILER tpc-clang HINTS /opt/habanalabs/bin /usr/bin REQUIRED)

set(G2M_TPC_COMMON_KERNELS
  g2m_test_add_bf16_gaudi2
  g2m_comm_inbox_reduce_bf16_gaudi2
  g2m_comm_reduce_f32_gaudi2
)

set(G2M_TPC_DSV41_KERNELS
  dsv41_mxfp8_gemv_gaudi2
  dsv41_mxfp8_gemv_sk_gaudi2
  dsv41_mxfp8_gemm_b_gaudi2
  dsv41_mxfp8_swiglu_gaudi2
  dsv41_mxfp8_swiglu_b_gaudi2
  dsv41_mxfp8_deq_bf16_gaudi2
  dsv41_mxfp4_deq_bf16_gaudi2
  dsv41_mxfp4_deq_fp8_gaudi2
  dsv41_mxfp4_deq2_fp8_gaudi2
  dsv41_bf16_swiglu_gaudi2
  dsv41_bf16_col_gemm_gaudi2
  dsv41_f8_col_gemm_gaudi2
  dsv41_bf16_to_f8_gaudi2
  dsv41_sk_rmsnorm_gaudi2
  dsv41_bf16_gemm4_gaudi2
  dsv41_moe_plan_gaudi2
  dsv41_mxfp4_moe_up_gaudi2
  dsv41_mxfp4_moe_dn_gaudi2
  dsv41_mxfp4_vmoe_up_gaudi2
  dsv41_mxfp4_vmoe_dn_gaudi2
  dsv41_moe_reduce_gaudi2
  dsv41_h8_moe_up_gaudi2
  dsv41_h8_moe_dn_gaudi2
  dsv41_h8_vmoe_up_gaudi2
  dsv41_h8_vmoe_dn_gaudi2
  dsv41_bf16_to_h8_gaudi2
  dsv41_moe_mme_gather_gaudi2
  dsv41_moe_route_pack_gaudi2
  dsv41_moe_gather_sram_gaudi2
  dsv41_moe_mme_swiglu_gaudi2
  dsv41_moe_sram_swiglu_gaudi2
  dsv41_moe_mme_reduce_gaudi2
  dsv41_moe_mme_reduce_slice_gaudi2
  dsv41_woa_transpose_gaudi2
  dsv41_embed_init_gaudi2
  dsv41_engram_gate_gaudi2
  dsv41_hc_mix_proj_gaudi2
  dsv41_hc_mix_proj_bf16_gaudi2
  dsv41_hc_sinkhorn_pre_norm_gaudi2
  dsv41_hc_post_gaudi2
  dsv41_bf16_gemv_gaudi2
  dsv41_bf16_gemv_bf16_gaudi2
  dsv41_route_gate_gaudi2
  dsv41_rmsnorm_gaudi2
  dsv41_rope_64_gaudi2
  dsv41_kv_commit_gaudi2
  dsv41_compressor_gaudi2
  dsv41_indexer_score_gaudi2
  dsv41_indexer_mme_reduce_gaudi2
  dsv41_indexer_mme_reduce_bf16_gaudi2
  dsv41_indexer_mme_reduce_f8_bf16_gaudi2
  dsv41_indexer_mme_reduce_f8_r1c_gaudi2
  dsv41_indexer_mme_reduce_f8_152_sqz_gaudi2
  dsv41_iq_to_f8_gaudi2
  dsv41_indexer_pack_cand_k_gaudi2
  dsv41_indexer_pack_cand_k_f4_f8_gaudi2
  dsv41_indexer_bmax128_filter_gaudi2
  dsv41_indexer_topk_p1_gaudi2
  dsv41_indexer_topk_gaudi2
  dsv41_indexer_topk_pf0_gaudi2
  dsv41_indexer_topk_pf1_gaudi2
  dsv41_indexer_topk_pf2_gaudi2
  dsv41_csa2_attn_gaudi2
  dsv41_csa2_attn_h4_gaudi2
  dsv41_mme_attn_pack_kv_gaudi2
  dsv41_c1_attn_short_4k_gaudi2
  dsv41_mme_attn_softmax_gaudi2
  dsv41_o_invrope_tr_gaudi2
  dsv41_h_mean4_gaudi2
  dsv41_dspark_attn_gaudi2
  dsv41_markov_embed_gaudi2
  dsv41_markov_add_argmax_gaudi2
  dsv41_markov_sample_top192_gaudi2
  dsv41_comp_rollback_gaudi2
  dsv41_kv_row_copy_gaudi2
  dsv41_final_norm_gaudi2
  dsv41_argmax_gaudi2
  dsv41_dfly_mtp_prep_gaudi2
  dsv41_dfly_embed_fuse_gaudi2
  dsv41_dfly_pack_kv_gaudi2
  dsv41_dfly_pack_kv_f4_gaudi2
  dsv41_dfly_softmax_gaudi2
  dsv41_dfly_embed_norm_gaudi2
  dsv41_dfly_hc_fuse_gaudi2
  dsv41_dfly_blk_attn_invrope_gaudi2
  dsv41_dfly_add3_gaudi2
  dsv41_dfly_save_state_gaudi2
  dsv41_dfly_topk_cand_gaudi2
  dsv41_dfly_cand_lmhead_gaudi2
  dsv41_route_pkt_gaudi2
  dsv41_route_pkt_f8_gaudi2
  dsv41_moe_gather_sram_f8_gaudi2
  dsv41_bf16_to_f8_dyn_gaudi2
  dsv41_mxfp4_chan_scale_gaudi2
  dsv41_mxfp4_deq_f8_143_gaudi2
  dsv41_mxfp4_deq2_f8_143_gaudi2
  dsv41_moe_sram_swiglu_f8_gaudi2
  dsv41_moe_mme_reduce_f8_gaudi2
  dsv41_mxfp8_deq_f8_pc_gaudi2
  dsv41_mxfp8_deq_f8_pc_sq_gaudi2
  dsv41_bf16_to_f8_hilo_gaudi2
  dsv41_q_rescale_rope_gaudi2
  dsv41_woa_rescale_quant_gaudi2
  dsv41_hc_post_f8_gaudi2
  dsv41_moe_mme_swiglu_f8_gaudi2
  dsv41_f8_moe_up_gaudi2
  dsv41_f8_moe_dn_gaudi2
  dsv41_f8_vmoe_up_gaudi2
  dsv41_f8_vmoe_dn_gaudi2
  dsv41_f8_vmoe_f8_up_gaudi2
  dsv41_f8_vmoe_f8_dn_gaudi2
  dsv41_mxfp4_vmoe_f8_up_gaudi2
  dsv41_mxfp4_vmoe_f8_dn_gaudi2
  dsv41_final_norm_f8_gaudi2
  dsv41_lmhead_topk_cand_gaudi2
  dsv41_lmhead_rescore_gaudi2
  dsv41_rmsnorm_f8_hilo_gaudi2
  dsv41_o_invrope_f8_hilo_gaudi2
  dsv41_kv_norm_rope_commit_gaudi2
  dsv41_hc_sinkhorn_only_gaudi2
  dsv41_hc_pre_norm_s64_gaudi2
  dsv41_sinkhorn_64lane_gaudi2
  dsv41_kv_commit_f4_gaudi2
  dsv41_mme_attn_pack_kv_f4_gaudi2
  dsv41_mme_attn_pack_kv_f4_p1_gaudi2
  dsv41_csa2_attn_f4_gaudi2
  dsv41_csa2_attn_h4_f4_gaudi2
  dsv41_sh_swiglu_f8_gaudi2
  dsv41_final_norm_f8_hilo_gaudi2
  dsv41_rmsnorm_rescale_f8_gaudi2
  dsv41_kv_norm_rope_commit_f8_gaudi2
  dsv41_engram_gate_f8_gaudi2
  dsv41_iq_rescale_rope_gaudi2
  dsv41_c1_moe_pack_gaudi2
  dsv41_moe_mme_reduce_f8_ovf_gaudi2
  dsv41_moe_gather_flat_f8_gaudi2
  dsv41_moe_swiglu_flat_f8_gaudi2
  dsv41_moe_reduce_flat_f8_gaudi2
  dsv41_mme_attn_softmax_split_gaudi2
  dsv41_mme_attn_pack_kv_f8_gaudi2
  dsv41_mme_attn_softmax_split_f8_gaudi2
  dsv41_mme_attn_softmax_split_qsc_gaudi2
  dsv41_o_invrope_add_tr_gaudi2
  dsv41_o_invrope_add_tr_sc_gaudi2
  dsv41_o_invrope_add_f8_gaudi2
  dsv41_conf_head_gaudi2
  dsv41_indexer_score_f4_gaudi2
  dsv41_indexer_pack_cand_k_f4_gaudi2
  dsv41_idx_unpack_f4_gaudi2
  dsv41_idx_unpack_f4_f8_gaudi2
  dsv41_idx_unpack_page_sram_gaudi2
  dsv41_indexer_mme_reduce_paged_gaudi2
  dsv41_idx_gather_iq_gaudi2
  dsv41_indexer_mme_reduce_shared_gaudi2
  dsv41_idx_page_scatter_gaudi2
  dsv41_win_unpack_f8_gaudi2
  dsv41_kv_norm_rope_commit_swa_gaudi2
  dsv41_kv_norm_rope_commit_f8_swa_gaudi2
  dsv41_csa2_attn_swa_gaudi2
  dsv41_csa2_attn_h4_swa_gaudi2
  dsv41_mme_attn_pack_kv_swa_gaudi2
  dsv41_dfly_pack_kv_swa_gaudi2
  dsv41_attn_union_build_gaudi2
  dsv41_attn_union_pack_kv_f4_gaudi2
  dsv41_attn_union_sm_gaudi2
  dsv41_attn_union_acc_gaudi2
  dsv41_route_gate_eplb_gaudi2
  dsv41_route_pkt_f8_eplb_gaudi2
  dsv41_mega_mhc_f8_gaudi2
  dsv41_wob_rescale_bf16_gaudi2
  dsv41_tp4_unpack_wqb_gaudi2
  dsv41_zb_moe_pack_gaudi2
  dsv41_c1_zb_gather_qman_gaudi2
  dsv41_tree_topk_reduce_gaudi2
  dsv41_tree_build_gaudi2
  dsv41_tree_build_batch_gaudi2
  dsv41_mega_mhc_s24_gaudi2
  dsv41_fp8_deinterleave_t_gaudi2
  dsv41_f8_moe_up_tp_gaudi2
  dsv41_moe_mme_swiglu_f8_tp_gaudi2
  dsv41_moe_swiglu_flat_f8_tp_gaudi2
  dsv41_mxfp4_deq_tp4_batched_f8_143_gaudi2
  dsv41_c1_sram_tp4_pack_gaudi2
  dsv41_route_gate_vl_gaudi2
  dsv41_route_gate_eplb_vl_gaudi2
  dsv41_moe_swiglu_flat_h8_gaudi2
  dsv41_moe_reduce_flat_h8_gaudi2
  dsv41_zero_u8_gaudi2
)

set(G2M_TPC_MISTRAL5_KERNELS
  m5_embed_wide_gaudi2
  m5_embed_wide_vl_gaudi2
  m5_wide_read_norm_gaudi2
  m5_wide_read_norm_f8_gaudi2
  m5_wide_write_gaudi2
  m5_clamped_relu2_gaudi2
  m5_pf_clamped_relu2_gaudi2
  m5_clamped_relu2_f8s_gaudi2
  m5_gdp_conv_silu_f8s_gaudi2
  m5_gdp_recur_f32_gaudi2
  m5_gdp_conv_batch_f8s_gaudi2
  m5_gdp_recur_multi_f32_gaudi2
  m5_gdp_prep_qkv_gaudi2
  m5_gdp_recur_pf_f32_gaudi2
  m5_pf_gdp_seq1_gaudi2
  m5_gdp_y_transpose_gaudi2
  m5_gdp_wy_db_prep_gaudi2
  m5_gdp_wy_prep_gaudi2
  m5_gdp_wy_solve_init_gaudi2
  m5_gdp_wy_dbl_step_gaudi2
  m5_gdp_wy_s2_u_gaudi2
  m5_gdp_wy_s2_upd_gaudi2
  m5_gdp_wy_y_out_gaudi2
  m5_gdp_onorm_f8s_gaudi2
  m5_mqa_qkv_commit_gaudi2
  m5_layernorm_gaudi2
  m5_idx_score_gaudi2
  m5_idx_topk2048_pf1_gaudi2
  m5_idx_topk2048_pf2_gaudi2
  m5_idx_topk2048_pf_sqz_gaudi2
  m5_idx_topk2048_dec_vpu_radix_gaudi2
  m5_idx_topk2048_dec_vpu_bm_gaudi2
  m5_idx_topk2048_dec_vpu_emit_gaudi2
  m5_mqa_gather_kv_gaudi2
  m5_mqa_softmax_gaudi2
  m5_route512_gaudi2
  m5_f32_to_bf16_gaudi2
  m5_moe_up_mxfp4_gaudi2
  m5_moe_dn_mxfp4_gaudi2
  m5_moe_combine_norm_gaudi2
  m5_moe_pack_ar_gaudi2
  m5_moe_unpack_norm_gaudi2
  m5_moe_plan_gaudi2
  m5_moe_vup_mxfp4_gaudi2
  m5_moe_vdn_mxfp4_gaudi2
  m5_moe_deq_sram_gaudi2
  m5_moe_pf_gather_gaudi2
  m5_moe_pf_scatter_gaudi2
  m5_bf16_add_gaudi2
  m5_argmax_f32_gaudi2
  m5_tp_ag_reduce_gaudi2
  m5_tp_ag_wide_write_gaudi2
  m5_mtp_prep_gaudi2
  m5_vis_qkv_rope_gaudi2
  m5_vis_softmax_gaudi2
  m5_vis_attn_out_gaudi2
  m5_vis_swiglu_gaudi2
  m5_vis_patch_merge_gaudi2
  m5_vis_gelu_tanh_gaudi2
  m5_logits_topk_f32_gaudi2
  m5_rmsnorm_f8_gaudi2
  m5_bf16_copy_gaudi2
)

set(G2M_TPC_VISION_KERNELS
  vis_qkv_bias_rope_hd64_gaudi2
  vis_attn_out_bias_hd64_gaudi2
  vis_patch_unfold_3x3_gaudi2
  vis_bias_gelu_exact_gaudi2
  vis_bias_add_gaudi2
)

set(G2M_TPC_KERNELS
  ${G2M_TPC_COMMON_KERNELS}
  ${G2M_TPC_DSV41_KERNELS}
  ${G2M_TPC_MISTRAL5_KERNELS}
  ${G2M_TPC_VISION_KERNELS}
)

set(G2M_TPC_HEADERS
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/g2m_math_gaudi2.h"
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/m5_math_gaudi2.h"
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/dsv41_compact_kv_unpack_gaudi2.h"
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/dsv41_compact_kv_pack_gaudi2.h"
)

function(g2m_add_tpc_group TARGET_NAME)
  set(GROUP_OUTPUTS)
  foreach(KERNEL ${ARGN})
    set(TPC_SRC "${CMAKE_CURRENT_SOURCE_DIR}/kernels/${KERNEL}.c")
    set(TPC_OBJ "${CMAKE_CURRENT_BINARY_DIR}/${KERNEL}.o")
    set(TPC_ASM "${CMAKE_CURRENT_BINARY_DIR}/${KERNEL}.s")
    add_custom_command(
      OUTPUT "${TPC_OBJ}" "${TPC_ASM}"
      COMMAND "${TPC_COMPILER}" -Wall -Werror -O2 -march=gaudi2 "${TPC_SRC}" -c -o "${TPC_OBJ}"
      COMMAND "${TPC_COMPILER}" -Wall -Werror -O2 -march=gaudi2 "${TPC_SRC}" -S -o "${TPC_ASM}"
      DEPENDS "${TPC_SRC}" ${G2M_TPC_HEADERS}
      VERBATIM
    )
    list(APPEND GROUP_OUTPUTS "${TPC_OBJ}" "${TPC_ASM}")
  endforeach()
  add_custom_target(${TARGET_NAME} DEPENDS ${GROUP_OUTPUTS})
endfunction()

g2m_add_tpc_group(g2m_tpc_common ${G2M_TPC_COMMON_KERNELS})
g2m_add_tpc_group(g2m_tpc_dsv41 ${G2M_TPC_DSV41_KERNELS})
g2m_add_tpc_group(g2m_tpc_mistral5 ${G2M_TPC_MISTRAL5_KERNELS})
g2m_add_tpc_group(g2m_tpc_vision ${G2M_TPC_VISION_KERNELS})

add_custom_target(g2m_tpc_objects ALL)
add_dependencies(g2m_tpc_objects g2m_tpc_common g2m_tpc_dsv41 g2m_tpc_mistral5 g2m_tpc_vision)

add_custom_target(check_direct_kernels
  COMMAND bash "${CMAKE_SOURCE_DIR}/tools/check_direct_kernels.sh" "${CMAKE_CURRENT_BINARY_DIR}" ${G2M_TPC_KERNELS}
  DEPENDS g2m_tpc_objects
  VERBATIM
)
