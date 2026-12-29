cmake_minimum_required(VERSION 3.20)
project(g2m LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(G2M_CPU_ONLY "Build only zero-SynapseAI CPU L0 tests and offline tools" OFF)
set(G2M_SANITIZER "OFF" CACHE STRING "Sanitizer preset: OFF | asan_ubsan | tsan")
set_property(CACHE G2M_SANITIZER PROPERTY STRINGS "OFF" "asan_ubsan" "tsan")

if(G2M_SANITIZER STREQUAL "OFF" OR G2M_SANITIZER STREQUAL "")
  # Production default: no sanitizer instrumentation.
elseif(G2M_SANITIZER STREQUAL "asan_ubsan")
  add_compile_options(
    -fsanitize=address,undefined
    -fno-sanitize-recover=all
    -fno-omit-frame-pointer
    -g
    -O1
  )
  add_link_options(-fsanitize=address,undefined)
elseif(G2M_SANITIZER STREQUAL "tsan")
  add_compile_options(
    -fsanitize=thread
    -fno-omit-frame-pointer
    -g
    -O1
  )
  add_link_options(-fsanitize=thread)
else()
  message(FATAL_ERROR "Invalid G2M_SANITIZER='${G2M_SANITIZER}'. Expected one of: OFF, asan_ubsan, tsan.")
endif()

# P1: Build-freshness git commit stamp.
#   - Unset or empty G2M_GIT_COMMIT (default): cmake/gen_git_commit.cmake probes
#     `git rev-parse --short HEAD` on EVERY `cmake --build` and rewrites
#     ${CMAKE_BINARY_DIR}/generated/g2m_git_commit.hpp ONLY when the commit changed, so
#     effective_manifest.git_commit never goes stale after a new commit (and an unchanged
#     HEAD costs 0 recompiles).
#   - -DG2M_GIT_COMMIT=<sha> pins an explicit override (e.g. release builds without .git);
#     a non-empty value always wins verbatim over live git probing. Reset a previously
#     cached pin with -DG2M_GIT_COMMIT="" (or unset the cache entry) to resume auto-tracking.
set(G2M_GIT_COMMIT "" CACHE STRING "Optional pinned git commit override; empty = auto-track git HEAD on every build")

list(APPEND CMAKE_MODULE_PATH ${CMAKE_SOURCE_DIR}/cmake)
find_package(Threads REQUIRED)
find_package(ZLIB REQUIRED)
find_library(ZSTD_LIBRARY NAMES zstd REQUIRED)

enable_testing()

# Pure-host VLIW IR/DAG/math core (zero SynapseAI, hlthunk, hccl, or g2m_runtime dependency).
# In G2M_CPU_ONLY mode, also includes the zero-SDK planners, codegen backend, pure-host MME
# descriptor synthesizer, and sync auditor so test_vliw_codegen and test_op_plans run under ASan/UBSan/TSan.
if(G2M_CPU_ONLY)
  add_compile_definitions(G2M_CPU_ONLY=1)
  add_library(g2m_ops_core STATIC
    src/ops/vliw/vliw_program.cpp
    src/ops/vliw/vliw_dag.cpp
    src/ops/vliw/gaudi2_vliw_math.cpp
    src/ops/sha256.cpp
    src/ops/codegen.cpp
    src/ops/moe_plan.cpp
    src/ops/attention_plan.cpp
    src/ops/linear_attn_plan.cpp
    src/ops/vliw/codegen_vliw_backend.cpp
    src/direct_mme_synth.cpp
    src/sync_audit.cpp
  )
  target_include_directories(g2m_ops_core PUBLIC include)
  target_include_directories(g2m_ops_core SYSTEM PRIVATE third_party)
  target_link_libraries(g2m_ops_core PUBLIC Threads::Threads)
  target_compile_options(g2m_ops_core PRIVATE -Wall -Wextra)

  add_executable(test_vliw_codegen tools/test_vliw_codegen.cpp)
  target_include_directories(test_vliw_codegen PRIVATE include third_party)
  target_link_libraries(test_vliw_codegen PRIVATE g2m_ops_core Threads::Threads)
  target_compile_options(test_vliw_codegen PRIVATE -Wall -Wextra)
  add_test(NAME test_vliw_codegen COMMAND test_vliw_codegen)
  set_tests_properties(test_vliw_codegen PROPERTIES LABELS "cpu_l0")

  add_executable(test_op_plans tools/test_op_plans.cpp)
  target_include_directories(test_op_plans PRIVATE include third_party)
  target_link_libraries(test_op_plans PRIVATE g2m_ops_core Threads::Threads)
  target_compile_options(test_op_plans PRIVATE -Wall -Wextra)
  add_test(NAME test_op_plans COMMAND test_op_plans)
  set_tests_properties(test_op_plans PROPERTIES LABELS "cpu_l0")
else()
  add_library(g2m_ops_core STATIC
    src/ops/vliw/vliw_program.cpp
    src/ops/vliw/vliw_dag.cpp
    src/ops/vliw/gaudi2_vliw_math.cpp
  )
  target_include_directories(g2m_ops_core PUBLIC include)
  target_compile_options(g2m_ops_core PRIVATE -Wall -Wextra)
endif()

# Layer 2b: 100% model-agnostic text/tokenization/guided-FSM library (zero SynapseAI dependency)
file(GLOB G2M_JINJA_SOURCES third_party/llama/jinja/*.cpp)
add_library(g2m_text STATIC
  src/tokenizer.cpp
  src/guided_decoding.cpp
  third_party/llama/unicode.cpp
  third_party/llama/unicode-data.cpp
  third_party/llama/json.cpp
  third_party/llama/common_unicode.cpp
  ${G2M_JINJA_SOURCES}
)
target_include_directories(g2m_text PUBLIC include third_party PRIVATE third_party/llama)

add_library(g2m_httplib STATIC third_party/httplib/httplib.cpp)
target_include_directories(g2m_httplib PUBLIC third_party)
target_compile_definitions(g2m_httplib PUBLIC CPPHTTPLIB_ZLIB_SUPPORT CPPHTTPLIB_ZSTD_SUPPORT)
target_link_libraries(g2m_httplib PUBLIC ZLIB::ZLIB ${ZSTD_LIBRARY} Threads::Threads)

# ============================================================================
# Full SynapseAI / Gaudi2 targets (skipped when G2M_CPU_ONLY=ON)
# ============================================================================
if(NOT G2M_CPU_ONLY)
  find_package(SynapseAI REQUIRED)
  add_subdirectory(tpc)

  # P1: Auto-fresh G2M_GIT_COMMIT generated header. g2m_git_commit_gen runs on EVERY build;
  # cmake/gen_git_commit.cmake rewrites the header ONLY when the commit changed, so Ninja/Make
  # leave the mtime untouched when HEAD is unchanged (0 recompiles) and a new commit recompiles
  # ONLY src/git_commit.cpp + relinks — no full reconfigure required.
  set(G2M_GIT_COMMIT_HDR "${CMAKE_BINARY_DIR}/generated/g2m_git_commit.hpp")
  add_custom_target(g2m_git_commit_gen ALL
    COMMAND ${CMAKE_COMMAND}
      "-DG2M_SOURCE_DIR=${CMAKE_SOURCE_DIR}"
      "-DG2M_OUT_HEADER=${G2M_GIT_COMMIT_HDR}"
      "-DG2M_GIT_COMMIT_OVERRIDE=${G2M_GIT_COMMIT}"
      -P "${CMAKE_SOURCE_DIR}/cmake/gen_git_commit.cmake"
    BYPRODUCTS "${G2M_GIT_COMMIT_HDR}"
    COMMENT "Probing git HEAD for g2m_git_commit.hpp"
    VERBATIM
  )
  set_source_files_properties(src/git_commit.cpp PROPERTIES
    OBJECT_DEPENDS "${G2M_GIT_COMMIT_HDR}"
  )

  # Layer 1: 100% model-agnostic Direct-SCAL bare-metal runtime (QMAN/MME/TPC/HCCL/PDMA/Telemetry)
  add_library(g2m_runtime STATIC
    src/git_commit.cpp
    src/runtime.cpp
    src/graph.cpp
    src/direct_mme.cpp
    src/direct_mme_emit.cpp
    src/direct_mme_submit.cpp
    src/direct_mme_synth.cpp
    src/direct_plan_cache.cpp
    src/sync_audit.cpp
    src/shm_coord.cpp
    src/ep_comm.cpp
    src/comm/hbl_transport.cpp
    src/comm/native_comm_backend.cpp
    src/comm/scaleup_arc_comm_backend.cpp
    src/fast_ar.cpp
    src/weights.cpp
    src/flight_recorder.cpp
    src/circuit_breaker.cpp
    src/telemetry.cpp
  )
  target_include_directories(g2m_runtime PUBLIC include)
  target_include_directories(g2m_runtime PRIVATE "${CMAKE_BINARY_DIR}/generated")
  target_include_directories(g2m_runtime SYSTEM PRIVATE
    third_party
    ${SynapseAI_INCLUDE_DIR}
    /usr/include/drm
    /opt/habanalabs/src/hl-thunk/include/uapi
    /opt/habanalabs/src/hl-thunk/include/specs
  )
  if(EXISTS "/opt/habanalabs/rdma-core/src/build/include")
    target_include_directories(g2m_runtime SYSTEM PRIVATE /opt/habanalabs/rdma-core/src/build/include)
  endif()
  target_link_libraries(g2m_runtime PUBLIC
    SynapseAI::SynapseAI
    ${SynapseAI_HCL_LIBRARY}
    ${SynapseAI_SCAL_LIBRARY}
    ${SynapseAI_HLTHUNK_LIBRARY}
    Threads::Threads
    ${CMAKE_DL_LIBS}
    rt
  )
  target_compile_options(g2m_runtime PRIVATE -Wall -Wextra)
  target_compile_definitions(g2m_runtime PUBLIC
    G2M_TPC_OBJ_DIR="${CMAKE_BINARY_DIR}/tpc"
    G2M_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
  )
  add_dependencies(g2m_runtime g2m_tpc_common g2m_git_commit_gen)

  # Layer 1b: 100% model-agnostic VLIW Codegen + parameterized op planners (reuses pure-host g2m_ops_core)
  add_library(g2m_ops STATIC
    src/ops/sha256.cpp
    src/ops/codegen.cpp
    src/ops/kernel_cache.cpp
    src/ops/moe_plan.cpp
    src/ops/attention_plan.cpp
    src/ops/linear_attn_plan.cpp
    src/ops/vliw/codegen_vliw_backend.cpp
  )
  target_include_directories(g2m_ops PUBLIC include)
  target_include_directories(g2m_ops SYSTEM PRIVATE third_party)
  target_link_libraries(g2m_ops PUBLIC g2m_ops_core g2m_runtime Threads::Threads)
  target_compile_options(g2m_ops PRIVATE -Wall -Wextra)

  # Layer 2: Model-agnostic dual-backend Vision Encoder, MetaCache, LGPL libav dlopen & Pipeline
  add_library(g2m_vision STATIC
    src/vision_img.cpp
    src/vision_meta_cache.cpp
    src/vision_video_libav.cpp
    src/vision_encoder.cpp
    src/vision_tower_runner.cpp
    src/vision_pipeline.cpp
  )
  target_include_directories(g2m_vision PUBLIC include)
  target_include_directories(g2m_vision SYSTEM PRIVATE third_party)
  target_link_libraries(g2m_vision PUBLIC g2m_runtime g2m_ops g2m_httplib PRIVATE ZLIB::ZLIB ${CMAKE_DL_LIBS})
  target_compile_options(g2m_vision PRIVATE -Wall -Wextra)
  add_dependencies(g2m_vision g2m_tpc_mistral5 g2m_tpc_vision)

  # Layer 2: 100% model-agnostic serving foundation (Paged KV, Unified Radix+DevVA+NVMe L2, ServingEngine, DP Router, Supervisor)
  add_library(g2m_serving STATIC
    src/kv_pages.cpp
    src/kv_cache.cpp
    src/host_kv_offload.cpp
    src/kv_trace.cpp
    src/prefix_radix_cache.cpp
    src/host_table_residency.cpp
    src/tinylfu_row_cache.cpp
    src/uring_batch_reader.cpp
    src/unified_prefix_cache.cpp
    src/serving_supervisor.cpp
    src/serving_engine.cpp
    src/serving_cluster_telemetry.cpp
    src/serving_cluster_loop.cpp
    src/serving_cluster_delivery.cpp
    src/serving_cluster_prefix.cpp
    src/serving_cluster_park.cpp
    src/serving_cluster_admit.cpp
    src/serving_cluster_pf_wave.cpp
    src/serving_cluster_pf_launch.cpp
    src/serving_cluster_hol_bypass.cpp
    src/serving_cluster_ap.cpp
    src/serving_cluster_oom_c1.cpp
    src/serving_cluster_dp_step.cpp
    src/serving_dp_router.cpp
  )
  target_include_directories(g2m_serving PUBLIC include)
  target_include_directories(g2m_serving SYSTEM PRIVATE
    third_party
    ${SynapseAI_INCLUDE_DIR}
    /usr/include/drm
    /opt/habanalabs/src/hl-thunk/include/uapi
    /opt/habanalabs/src/hl-thunk/include/specs
  )
  target_link_libraries(g2m_serving PUBLIC g2m_runtime g2m_ops g2m_vision g2m_text g2m_httplib)
  target_compile_options(g2m_serving PRIVATE -Wall -Wextra)

  # Layer 3: DeepSeek-V4.1-Flash model-specific engine, DSpark/DFly2 plans, Engram, and ModelBackend adapter
  add_library(g2m_dsv41 STATIC
    src/engram.cpp
    src/dsv41_engine.cpp
    src/dsv41_backend.cpp
    src/dsv41_layer_emit.cpp
    src/dsv41_prefill_plans.cpp
    src/dsv41_prefill.cpp
    src/dsv41_decode.cpp
    src/dsv41_prefix.cpp
    src/dsv41_dspark.cpp
    src/dsv41_dspark_emit.cpp
    src/dsv41_dspark_plans.cpp
    src/dsv41_dspark_plans_c1.cpp
    src/dsv41_dspark_plans_c1_wide.cpp
    src/dsv41_dspark_c1.cpp
    src/dsv41_dspark_batch.cpp
    src/dsv41_hybrid_plans.cpp
    src/dsv41_dfly2.cpp
  )
  target_include_directories(g2m_dsv41 PUBLIC include)
  target_include_directories(g2m_dsv41 SYSTEM PRIVATE
    third_party
    ${SynapseAI_INCLUDE_DIR}
    /usr/include/drm
    /opt/habanalabs/src/hl-thunk/include/uapi
    /opt/habanalabs/src/hl-thunk/include/specs
  )
  target_link_libraries(g2m_dsv41 PUBLIC g2m_serving g2m_runtime)
  target_compile_options(g2m_dsv41 PRIVATE -Wall -Wextra)
  add_dependencies(g2m_dsv41 g2m_tpc_dsv41)

  # Umbrella target preserving single-target linking for full-stack model binaries
  add_library(g2m_core INTERFACE)
  target_link_libraries(g2m_core INTERFACE g2m_dsv41 g2m_serving g2m_runtime)

  # Layer 3b: Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) Pure Direct-SCAL engine (ZERO dep on g2m_dsv41!)
  add_library(g2m_mistral5 STATIC
    src/mistral5_engine.cpp
    src/mistral5_prefill.cpp
    src/mistral5_sram_moe.cpp
    src/mistral5_decode.cpp
    src/mistral5_mtp.cpp
    src/mistral5_backend.cpp
    src/mistral5_prefix_cache.cpp
  )
  target_include_directories(g2m_mistral5 PUBLIC include)
  target_include_directories(g2m_mistral5 SYSTEM PRIVATE third_party)
  target_link_libraries(g2m_mistral5 PUBLIC g2m_serving g2m_runtime g2m_text)
  target_link_libraries(g2m_mistral5 PRIVATE ZLIB::ZLIB)
  target_compile_options(g2m_mistral5 PRIVATE -Wall -Wextra)
  add_dependencies(g2m_mistral5 g2m_tpc_mistral5)

  add_executable(g2m_mistral5_test apps/g2m_mistral5_test.cpp)
  target_include_directories(g2m_mistral5_test PRIVATE include third_party)
  target_link_libraries(g2m_mistral5_test PRIVATE g2m_mistral5)
  target_compile_options(g2m_mistral5_test PRIVATE -Wall -Wextra)

  # Runtime-only diagnostic & microbenchmark binaries (zero dependency on g2m_dsv41)
  add_executable(g2m_direct_tool apps/g2m_direct_tool.cpp)
  target_include_directories(g2m_direct_tool SYSTEM PRIVATE third_party)
  target_link_libraries(g2m_direct_tool PRIVATE g2m_runtime)
  add_dependencies(g2m_direct_tool g2m_tpc_dsv41)

  add_executable(g2m_comm_bench apps/g2m_comm_bench.cpp)
  target_link_libraries(g2m_comm_bench PRIVATE g2m_runtime)

  # Full-stack DeepSeek-V4.1-Flash test harness & production OpenAI HTTP server
  add_executable(g2m_dsv41_test apps/g2m_dsv41_test.cpp)
  target_link_libraries(g2m_dsv41_test PRIVATE g2m_core g2m_text)

  # Layer 2c: 100% model-agnostic OpenAI HTTP server frontend (CLI + routes)
  add_library(g2m_server_frontend STATIC
    apps/g2m_server_cli.cpp
    apps/g2m_server_routes.cpp
  )
  target_include_directories(g2m_server_frontend PUBLIC include)
  target_include_directories(g2m_server_frontend SYSTEM PUBLIC third_party)
  target_link_libraries(g2m_server_frontend PUBLIC g2m_serving g2m_runtime g2m_text g2m_httplib)
  target_compile_options(g2m_server_frontend PRIVATE -Wall -Wextra)

  add_executable(g2m_server
    apps/g2m_server.cpp
    apps/g2m_server_dsv41.cpp
    apps/g2m_server_dsv41_worker.cpp
    apps/g2m_server_mistral5.cpp
    apps/g2m_server_rpc.cpp
  )
  target_include_directories(g2m_server PRIVATE apps third_party)
  target_link_libraries(g2m_server PRIVATE g2m_server_frontend g2m_core g2m_text g2m_httplib g2m_mistral5)
  target_compile_options(g2m_server PRIVATE -Wall -Wextra)

  # S2 Compile & Link Isolation Test: links ONLY g2m_server_frontend + g2m_serving + g2m_runtime + g2m_text + g2m_httplib (ZERO g2m_dsv41!)
  add_executable(test_runtime_serving_isolation tools/test_runtime_serving_isolation.cpp)
  target_include_directories(test_runtime_serving_isolation PRIVATE include third_party)
  target_link_libraries(test_runtime_serving_isolation PRIVATE g2m_server_frontend g2m_serving g2m_runtime g2m_text g2m_httplib)
  target_compile_options(test_runtime_serving_isolation PRIVATE -Wall -Wextra)

  add_executable(test_tekken_and_m5_pack tools/test_tekken_and_m5_pack.cpp)
  target_include_directories(test_tekken_and_m5_pack PRIVATE include third_party)
  target_link_libraries(test_tekken_and_m5_pack PRIVATE g2m_runtime g2m_text)
  target_compile_options(test_tekken_and_m5_pack PRIVATE -Wall -Wextra)

  add_executable(test_zc_pdma tools/test_zc_pdma.cpp)
  target_link_libraries(test_zc_pdma PRIVATE g2m_runtime)

  add_executable(test_kv_abi_v2_device tools/test_kv_abi_v2_device.cpp)
  target_link_libraries(test_kv_abi_v2_device PRIVATE g2m_runtime)
  add_dependencies(test_kv_abi_v2_device g2m_tpc_dsv41)

  add_executable(test_w75_m0_parity tools/test_w75_m0_parity.cpp)
  target_link_libraries(test_w75_m0_parity PRIVATE g2m_runtime)
  add_dependencies(test_w75_m0_parity g2m_tpc_dsv41)

  add_executable(test_mme_synth tools/test_mme_synth.cpp)
  target_include_directories(test_mme_synth PRIVATE include third_party)
  target_link_libraries(test_mme_synth PRIVATE g2m_runtime)
  target_compile_options(test_mme_synth PRIVATE -Wall -Wextra)

  add_executable(test_prefill_m0_silicon tools/test_prefill_m0_silicon.cpp)
  target_include_directories(test_prefill_m0_silicon PRIVATE include third_party)
  target_link_libraries(test_prefill_m0_silicon PRIVATE g2m_runtime Threads::Threads)
  target_compile_options(test_prefill_m0_silicon PRIVATE -Wall -Wextra)

  add_executable(test_hazard_engine tools/test_hazard_engine.cpp)
  target_include_directories(test_hazard_engine PRIVATE include third_party)
  target_link_libraries(test_hazard_engine PRIVATE g2m_runtime)
  target_compile_options(test_hazard_engine PRIVATE -Wall -Wextra)

  add_executable(test_native_comm tools/test_native_comm.cpp)
  target_include_directories(test_native_comm PRIVATE include third_party)
  target_link_libraries(test_native_comm PRIVATE g2m_runtime)
  target_compile_options(test_native_comm PRIVATE -Wall -Wextra)

  add_executable(probe_scaleup_rdv tools/probe_scaleup_rdv.cpp)
  target_include_directories(probe_scaleup_rdv PRIVATE src)
  target_include_directories(probe_scaleup_rdv SYSTEM PRIVATE
    third_party
    ${SynapseAI_INCLUDE_DIR}
    /usr/include/drm
    /opt/habanalabs/src/hl-thunk/include/uapi
    /opt/habanalabs/src/hl-thunk/include/specs
  )
  if(EXISTS "/opt/habanalabs/rdma-core/src/build/include")
    target_include_directories(probe_scaleup_rdv SYSTEM PRIVATE /opt/habanalabs/rdma-core/src/build/include)
  endif()
  target_link_libraries(probe_scaleup_rdv PRIVATE
    ${SynapseAI_SCAL_LIBRARY}
    ${SynapseAI_HLTHUNK_LIBRARY}
    Threads::Threads
    ${CMAKE_DL_LIBS}
  )
  target_compile_options(probe_scaleup_rdv PRIVATE -Wall -Wextra)

  add_executable(test_vliw_codegen tools/test_vliw_codegen.cpp)
  target_include_directories(test_vliw_codegen PRIVATE include third_party)
  target_link_libraries(test_vliw_codegen PRIVATE g2m_ops Threads::Threads)
  target_compile_options(test_vliw_codegen PRIVATE -Wall -Wextra)
  add_test(NAME test_vliw_codegen COMMAND test_vliw_codegen)
  set_tests_properties(test_vliw_codegen PROPERTIES LABELS "cpu_l0")

  add_executable(test_op_plans tools/test_op_plans.cpp)
  target_include_directories(test_op_plans PRIVATE include third_party)
  target_link_libraries(test_op_plans PRIVATE g2m_ops Threads::Threads)
  target_compile_options(test_op_plans PRIVATE -Wall -Wextra)
  add_test(NAME test_op_plans COMMAND test_op_plans)
  set_tests_properties(test_op_plans PROPERTIES LABELS "cpu_l0")

  add_executable(test_vision_pipeline tools/test_vision_pipeline.cpp)
  target_include_directories(test_vision_pipeline PRIVATE include third_party)
  target_link_libraries(test_vision_pipeline PRIVATE g2m_vision Threads::Threads)
  target_compile_options(test_vision_pipeline PRIVATE -Wall -Wextra)

  add_executable(test_vis_kernels_silicon tools/test_vis_kernels_silicon.cpp)
  target_include_directories(test_vis_kernels_silicon PRIVATE include third_party)
  target_link_libraries(test_vis_kernels_silicon PRIVATE g2m_runtime g2m_ops Threads::Threads)
  target_compile_options(test_vis_kernels_silicon PRIVATE -Wall -Wextra)
  add_dependencies(test_vis_kernels_silicon g2m_tpc_vision g2m_tpc_mistral5)

  add_executable(test_vision_tower_silicon tools/test_vision_tower_silicon.cpp)
  target_include_directories(test_vision_tower_silicon PRIVATE include third_party)
  target_link_libraries(test_vision_tower_silicon PRIVATE g2m_vision Threads::Threads)
  target_compile_options(test_vision_tower_silicon PRIVATE -Wall -Wextra)

  add_executable(test_serving_engine tools/test_serving_engine.cpp)
  target_include_directories(test_serving_engine PRIVATE include third_party)
  target_link_libraries(test_serving_engine PRIVATE g2m_server_frontend g2m_serving g2m_vision g2m_runtime g2m_text g2m_httplib Threads::Threads)
  target_compile_options(test_serving_engine PRIVATE -Wall -Wextra)

  add_executable(tpc_sim_check tools/tpc_sim_check.cpp)
  target_include_directories(tpc_sim_check PRIVATE include)
  target_link_libraries(tpc_sim_check PRIVATE ${CMAKE_DL_LIBS})
  target_compile_definitions(tpc_sim_check PRIVATE
    G2M_TPC_OBJ_DIR="${CMAKE_BINARY_DIR}/tpc"
  )
  add_dependencies(tpc_sim_check g2m_tpc_objects)

  # RL-P0-3: Pure-CPU regression test for P0-2/P0-3 frontend hardening (zero SynapseAI dependency at runtime)
  add_executable(test_p0_frontend_guards tools/test_p0_frontend_guards.cpp)
  target_include_directories(test_p0_frontend_guards PRIVATE include third_party)
  target_link_libraries(test_p0_frontend_guards PRIVATE g2m_server_frontend g2m_serving g2m_runtime g2m_text g2m_httplib Threads::Threads)
  target_compile_options(test_p0_frontend_guards PRIVATE -Wall -Wextra)

  # RL-P0-1: Silicon regression test for zero-TPC-ABI pos_buf / tree_pos_buf isolation
  add_executable(test_p0_pos_buf_isolation tools/test_p0_pos_buf_isolation.cpp)
  target_link_libraries(test_p0_pos_buf_isolation PRIVATE g2m_core)

  # Pure-CPU Layer-2 StepFrame, control-plane invariants, 13,824 truth table & 10,000-step chaos sim
  add_executable(test_control_plane tools/test_control_plane.cpp)
  target_include_directories(test_control_plane PRIVATE include third_party)
  target_compile_options(test_control_plane PRIVATE -Wall -Wextra -Wpedantic)
  target_link_libraries(test_control_plane PRIVATE g2m_serving g2m_runtime g2m_text Threads::Threads)

  # Lane C6-P2 Level 1: Single-card m0 isolated Engine ARC V2 silicon PoC (zero RoCE QP)
  add_executable(test_arc_v2_silicon_poc tools/test_arc_v2_silicon_poc.cpp)
  target_include_directories(test_arc_v2_silicon_poc PRIVATE include src)
  target_include_directories(test_arc_v2_silicon_poc SYSTEM PRIVATE
    third_party
    ${SynapseAI_INCLUDE_DIR}
    /usr/include/drm
    /opt/habanalabs/src/hl-thunk/include/uapi
    /opt/habanalabs/src/hl-thunk/include/specs
  )
  target_link_libraries(test_arc_v2_silicon_poc PRIVATE g2m_runtime)
  target_compile_options(test_arc_v2_silicon_poc PRIVATE -Wall -Wextra)
  add_dependencies(test_arc_v2_silicon_poc g2m_tpc_common)

  # Wave 0 Probe A: Single-card m0 50 MHz 48e MXFP4->SRAM vs HBM FP8 breakeven probe (zero RoCE QP)
  add_executable(test_w0_mxfp4_probe_a tools/test_w0_mxfp4_probe_a.cpp)
  target_include_directories(test_w0_mxfp4_probe_a PRIVATE include src)
  target_include_directories(test_w0_mxfp4_probe_a SYSTEM PRIVATE
    third_party
    ${SynapseAI_INCLUDE_DIR}
    /usr/include/drm
    /opt/habanalabs/src/hl-thunk/include/uapi
    /opt/habanalabs/src/hl-thunk/include/specs
  )
  target_link_libraries(test_w0_mxfp4_probe_a PRIVATE g2m_runtime)
  target_compile_options(test_w0_mxfp4_probe_a PRIVATE -Wall -Wextra)
  add_dependencies(test_w0_mxfp4_probe_a g2m_tpc_dsv41)

  # RL-P1-0: Silicon accuracy test for hybrid non-16 / w_min / pf_tokens_is_slice
  add_executable(test_p1_hybrid_accuracy tools/test_p1_hybrid_accuracy.cpp)
  target_link_libraries(test_p1_hybrid_accuracy PRIVATE g2m_core)
endif()

# ============================================================================
# Zero-SynapseAI Pure-CPU L0 Unit Tests & Standalone Offline Tools
# ============================================================================
add_executable(test_mistral5_vision_img tools/test_mistral5_vision_img.cpp src/vision_img.cpp)
target_include_directories(test_mistral5_vision_img PRIVATE include third_party)
target_link_libraries(test_mistral5_vision_img PRIVATE ZLIB::ZLIB)
target_compile_options(test_mistral5_vision_img PRIVATE -Wall -Wextra)

add_executable(test_mistral5_prefix_cache tools/test_mistral5_prefix_cache.cpp src/mistral5_prefix_cache.cpp src/unified_prefix_cache.cpp src/prefix_radix_cache.cpp)
target_include_directories(test_mistral5_prefix_cache PRIVATE include third_party)
target_link_libraries(test_mistral5_prefix_cache PRIVATE Threads::Threads rt)
target_compile_options(test_mistral5_prefix_cache PRIVATE -Wall -Wextra)

add_executable(test_mistral5_weightpack_3d tools/test_mistral5_weightpack_3d.cpp)
target_include_directories(test_mistral5_weightpack_3d PRIVATE include)
target_compile_definitions(test_mistral5_weightpack_3d PRIVATE G2M_CPU_ONLY=1)
target_compile_options(test_mistral5_weightpack_3d PRIVATE -Wall -Wextra)

add_executable(test_sram_layout tools/test_sram_layout.cpp)
target_include_directories(test_sram_layout PRIVATE include)

add_executable(test_sync_manager tools/test_sync_manager.cpp src/sync_audit.cpp)
target_include_directories(test_sync_manager PRIVATE include)

add_executable(test_safety_guards tools/test_safety_guards.cpp src/flight_recorder.cpp src/circuit_breaker.cpp src/kv_trace.cpp src/kv_pages.cpp src/unified_prefix_cache.cpp src/prefix_radix_cache.cpp)
target_include_directories(test_safety_guards PRIVATE include third_party)
target_link_libraries(test_safety_guards PRIVATE g2m_httplib Threads::Threads rt)

add_executable(test_prefix_nvme_l2 tools/test_prefix_nvme_l2.cpp src/unified_prefix_cache.cpp src/prefix_radix_cache.cpp)
target_include_directories(test_prefix_nvme_l2 PRIVATE include third_party)
target_link_libraries(test_prefix_nvme_l2 PRIVATE Threads::Threads rt)

add_executable(test_guided_decoding tools/test_guided_decoding.cpp)
target_include_directories(test_guided_decoding PRIVATE include third_party)
target_link_libraries(test_guided_decoding PRIVATE g2m_text Threads::Threads)

add_executable(test_plan_cache tools/test_plan_cache.cpp src/direct_plan_cache.cpp)
target_include_directories(test_plan_cache PRIVATE include)
target_link_libraries(test_plan_cache PRIVATE Threads::Threads)
target_compile_options(test_plan_cache PRIVATE -Wall -Wextra)

add_executable(test_kv_pages tools/test_kv_pages.cpp src/kv_pages.cpp)
target_include_directories(test_kv_pages PRIVATE include)
target_compile_options(test_kv_pages PRIVATE -Wall -Wextra)

add_executable(test_prefix_cache tools/test_prefix_cache.cpp src/unified_prefix_cache.cpp src/prefix_radix_cache.cpp)
target_include_directories(test_prefix_cache PRIVATE include third_party)
target_link_libraries(test_prefix_cache PRIVATE Threads::Threads rt)
target_compile_options(test_prefix_cache PRIVATE -Wall -Wextra)

add_executable(test_vision_meta_cache tools/test_vision_meta_cache.cpp src/vision_meta_cache.cpp)
target_include_directories(test_vision_meta_cache PRIVATE include third_party)
target_link_libraries(test_vision_meta_cache PRIVATE Threads::Threads)
target_compile_options(test_vision_meta_cache PRIVATE -Wall -Wextra)

add_executable(test_prefill_fastpaths tools/test_prefill_fastpaths.cpp src/direct_mme_synth.cpp)
target_compile_definitions(test_prefill_fastpaths PRIVATE G2M_CPU_ONLY)
target_include_directories(test_prefill_fastpaths PRIVATE include third_party)
target_link_libraries(test_prefill_fastpaths PRIVATE Threads::Threads)
target_compile_options(test_prefill_fastpaths PRIVATE -Wall -Wextra)

add_executable(test_fp8_wht_quant tools/test_fp8_wht_quant.cpp)
target_compile_definitions(test_fp8_wht_quant PRIVATE G2M_CPU_ONLY)
target_include_directories(test_fp8_wht_quant PRIVATE include third_party)
target_link_libraries(test_fp8_wht_quant PRIVATE Threads::Threads)
target_compile_options(test_fp8_wht_quant PRIVATE -Wall -Wextra -Wpedantic)
# Standalone CPU-only Engram I/O and gather microbenchmark (zero SynapseAI dependency)
add_executable(bench_engram_io tools/bench_engram_io.cpp src/engram.cpp src/tinylfu_row_cache.cpp src/uring_batch_reader.cpp)
target_include_directories(bench_engram_io PRIVATE include third_party)
target_link_libraries(bench_engram_io PRIVATE Threads::Threads rt)
target_compile_options(bench_engram_io PRIVATE -Wall -Wextra)

# Standalone offline Engram packer: safetensors -> G2EP0001 (zero SynapseAI dependency)
add_executable(g2m_pack_engram apps/g2m_pack_engram.cpp)
target_include_directories(g2m_pack_engram PRIVATE include third_party)
target_link_libraries(g2m_pack_engram PRIVATE Threads::Threads rt)
target_compile_options(g2m_pack_engram PRIVATE -Wall -Wextra)

# Standalone host table residency keeper daemon (zero SynapseAI dependency)
add_executable(g2m_engram_keeper apps/g2m_engram_keeper.cpp src/host_table_residency.cpp)
target_include_directories(g2m_engram_keeper PRIVATE include third_party)
target_link_libraries(g2m_engram_keeper PRIVATE Threads::Threads rt)
target_compile_options(g2m_engram_keeper PRIVATE -Wall -Wextra)

# L0 CPU unit tests for Layer-2 host table residency / tiered row cache / io_uring batch reader (zero SynapseAI dependency)
add_executable(test_host_table_residency tools/test_host_table_residency.cpp src/host_table_residency.cpp)
target_include_directories(test_host_table_residency PRIVATE include third_party)
target_link_libraries(test_host_table_residency PRIVATE Threads::Threads rt)
target_compile_options(test_host_table_residency PRIVATE -Wall -Wextra)

add_executable(test_tinylfu_row_cache tools/test_tinylfu_row_cache.cpp src/tinylfu_row_cache.cpp)
target_include_directories(test_tinylfu_row_cache PRIVATE include third_party)
target_link_libraries(test_tinylfu_row_cache PRIVATE Threads::Threads rt)
target_compile_options(test_tinylfu_row_cache PRIVATE -Wall -Wextra)

add_executable(test_uring_batch_reader tools/test_uring_batch_reader.cpp src/uring_batch_reader.cpp)
target_include_directories(test_uring_batch_reader PRIVATE include third_party)
target_link_libraries(test_uring_batch_reader PRIVATE Threads::Threads rt)
target_compile_options(test_uring_batch_reader PRIVATE -Wall -Wextra)

add_executable(test_engram_pack_and_avx512 tools/test_engram_pack_and_avx512.cpp src/engram.cpp src/tinylfu_row_cache.cpp src/uring_batch_reader.cpp)
target_include_directories(test_engram_pack_and_avx512 PRIVATE include third_party)
target_link_libraries(test_engram_pack_and_avx512 PRIVATE Threads::Threads rt)
target_compile_options(test_engram_pack_and_avx512 PRIVATE -Wall -Wextra)

add_executable(test_engram_tiered tools/test_engram_tiered.cpp src/engram.cpp src/tinylfu_row_cache.cpp src/uring_batch_reader.cpp)
target_include_directories(test_engram_tiered PRIVATE include third_party)
target_link_libraries(test_engram_tiered PRIVATE Threads::Threads rt)
target_compile_options(test_engram_tiered PRIVATE -Wall -Wextra)

# L0 CPU unit test for the model-agnostic /v1/models capability card (zero SynapseAI dependency)
add_executable(test_models_metadata tools/test_models_metadata.cpp)
target_include_directories(test_models_metadata PRIVATE include third_party)
target_compile_options(test_models_metadata PRIVATE -Wall -Wextra)

# L0 CPU regression suite for V2-RC hardening fixes (zero SynapseAI dependency; ASan/UBSan-compatible)
add_executable(test_v2_rc_regressions
  tools/test_v2_rc_regressions.cpp
  src/vision_img.cpp
  src/unified_prefix_cache.cpp
  src/prefix_radix_cache.cpp
  src/mistral5_prefix_cache.cpp
  src/host_table_residency.cpp
  src/shm_coord.cpp
  src/kv_pages.cpp
  apps/g2m_server_cli.cpp
)
target_include_directories(test_v2_rc_regressions PRIVATE include third_party)
target_link_libraries(test_v2_rc_regressions PRIVATE g2m_text ZLIB::ZLIB Threads::Threads rt)
target_compile_options(test_v2_rc_regressions PRIVATE -Wall -Wextra)

# L0 CPU unit test for 4C-Serve Item 3 + FG3a (SRPT starvation-free prefill + HoL bypass; zero SynapseAI dependency)
add_executable(test_srpt_scheduler tools/test_srpt_scheduler.cpp apps/g2m_server_cli.cpp)
target_include_directories(test_srpt_scheduler PRIVATE include third_party)
target_link_libraries(test_srpt_scheduler PRIVATE g2m_text Threads::Threads rt)
target_compile_options(test_srpt_scheduler PRIVATE -Wall -Wextra)

# L0 CPU multi-threaded stress/abort/zero-leak test for 4C-Serve Item 4 (Async Prefix KV Snapshots; zero SynapseAI dependency)
add_executable(test_async_prefix_snapshot tools/test_async_prefix_snapshot.cpp src/unified_prefix_cache.cpp src/prefix_radix_cache.cpp apps/g2m_server_cli.cpp)
target_include_directories(test_async_prefix_snapshot PRIVATE include third_party)
target_link_libraries(test_async_prefix_snapshot PRIVATE g2m_text Threads::Threads rt)
target_compile_options(test_async_prefix_snapshot PRIVATE -Wall -Wextra)

# L0 CPU unit test for Layer-2 slow-path degradation alerts (zero SynapseAI dependency)
add_executable(test_slowpath_alerts tools/test_slowpath_alerts.cpp)
target_include_directories(test_slowpath_alerts PRIVATE include)
target_compile_options(test_slowpath_alerts PRIVATE -Wall -Wextra)

# L0 CPU unit test for W4.8 E6a-1 Super-PromptLookup (tenant isolation, TTL zero-erasure, SPSC & lock-free stress)
add_executable(test_prompt_lookup tools/test_prompt_lookup.cpp)
target_include_directories(test_prompt_lookup PRIVATE include)
target_link_libraries(test_prompt_lookup PRIVATE Threads::Threads)
target_compile_options(test_prompt_lookup PRIVATE -Wall -Wextra)

# Phase 1 Contract 2: Pure-CPU L0 policy unit tests (zero SynapseAI dependency)
add_executable(test_p1_policy_guards tools/test_p1_policy_guards.cpp)
target_include_directories(test_p1_policy_guards PRIVATE include)
target_compile_options(test_p1_policy_guards PRIVATE -Wall -Wextra -Wpedantic)

# Adopted orphan pure-CPU L0 tests (zero SynapseAI dependency)
add_executable(test_kv_compression tools/test_kv_compression.cpp)
target_include_directories(test_kv_compression PRIVATE include)
target_compile_options(test_kv_compression PRIVATE -Wall -Wextra)

add_executable(test_dsv41_chat_codec tools/test_dsv41_chat_codec.cpp)
target_include_directories(test_dsv41_chat_codec PRIVATE include third_party)
target_compile_options(test_dsv41_chat_codec PRIVATE -Wall -Wextra)

add_executable(test_prefix_radix_cache tools/test_prefix_radix_cache.cpp src/unified_prefix_cache.cpp src/prefix_radix_cache.cpp)
target_include_directories(test_prefix_radix_cache PRIVATE include third_party)
target_link_libraries(test_prefix_radix_cache PRIVATE Threads::Threads rt)
target_compile_options(test_prefix_radix_cache PRIVATE -Wall -Wextra)

# Lane A3: Pure-CPU L0 test for GET /v1/radix_digest + cross-language SHA-256 Bloom parity (zero card)
if(G2M_CPU_ONLY)
  add_executable(test_radix_digest
    tools/test_radix_digest.cpp
    apps/g2m_server_cli.cpp
    apps/g2m_server_routes.cpp
    src/serving_engine.cpp
    src/serving_supervisor.cpp
    src/serving_dp_router.cpp
    src/serving_cluster_telemetry.cpp
    src/serving_cluster_loop.cpp
    src/serving_cluster_delivery.cpp
    src/serving_cluster_prefix.cpp
    src/serving_cluster_park.cpp
    src/serving_cluster_admit.cpp
    src/serving_cluster_pf_wave.cpp
    src/serving_cluster_pf_launch.cpp
    src/serving_cluster_hol_bypass.cpp
    src/serving_cluster_ap.cpp
    src/serving_cluster_oom_c1.cpp
    src/serving_cluster_dp_step.cpp
    src/prefix_radix_cache.cpp
    src/unified_prefix_cache.cpp
    src/kv_pages.cpp
    src/kv_trace.cpp
    src/flight_recorder.cpp
    src/circuit_breaker.cpp
    src/telemetry.cpp
    src/vision_img.cpp
    src/vision_meta_cache.cpp
    src/vision_video_libav.cpp
    src/vision_pipeline.cpp
  )
  target_include_directories(test_radix_digest PRIVATE include third_party)
  target_link_libraries(test_radix_digest PRIVATE g2m_text g2m_httplib ZLIB::ZLIB ${CMAKE_DL_LIBS} Threads::Threads rt)
else()
  add_executable(test_radix_digest tools/test_radix_digest.cpp)
  target_include_directories(test_radix_digest PRIVATE include third_party)
  target_link_libraries(test_radix_digest PRIVATE g2m_server_frontend g2m_serving g2m_runtime g2m_text g2m_httplib Threads::Threads)
endif()
target_compile_options(test_radix_digest PRIVATE -Wall -Wextra)
target_compile_definitions(test_radix_digest PRIVATE G2M_SOURCE_DIR="${CMAKE_SOURCE_DIR}")

# Vision pipeline pure-CPU L0 prove-red/prove-green suite (zero SynapseAI dependency)
if(G2M_CPU_ONLY)
  add_executable(test_vision_hotfix_guards
    tools/test_vision_hotfix_guards.cpp
    apps/g2m_server_cli.cpp
    apps/g2m_server_routes.cpp
    src/serving_engine.cpp
    src/serving_supervisor.cpp
    src/serving_dp_router.cpp
    src/serving_cluster_telemetry.cpp
    src/serving_cluster_loop.cpp
    src/serving_cluster_delivery.cpp
    src/serving_cluster_prefix.cpp
    src/serving_cluster_park.cpp
    src/serving_cluster_admit.cpp
    src/serving_cluster_pf_wave.cpp
    src/serving_cluster_pf_launch.cpp
    src/serving_cluster_hol_bypass.cpp
    src/serving_cluster_ap.cpp
    src/serving_cluster_oom_c1.cpp
    src/serving_cluster_dp_step.cpp
    src/prefix_radix_cache.cpp
    src/unified_prefix_cache.cpp
    src/kv_pages.cpp
    src/kv_trace.cpp
    src/flight_recorder.cpp
    src/circuit_breaker.cpp
    src/telemetry.cpp
    src/vision_img.cpp
    src/vision_meta_cache.cpp
    src/vision_video_libav.cpp
    src/vision_pipeline.cpp
  )
  target_include_directories(test_vision_hotfix_guards PRIVATE include third_party)
  target_link_libraries(test_vision_hotfix_guards PRIVATE g2m_text g2m_httplib ZLIB::ZLIB ${CMAKE_DL_LIBS} Threads::Threads rt)
else()
  add_executable(test_vision_hotfix_guards tools/test_vision_hotfix_guards.cpp)
  target_include_directories(test_vision_hotfix_guards PRIVATE include third_party)
  target_link_libraries(test_vision_hotfix_guards PRIVATE g2m_server_frontend g2m_serving g2m_vision g2m_runtime g2m_text g2m_httplib Threads::Threads)
endif()
target_compile_options(test_vision_hotfix_guards PRIVATE -Wall -Wextra)

# Lane A8: Pure-CPU CLI helper for automated Rust <-> C++ differential fuzzing of canon v2 hashing
add_executable(g2m_canon_v2_cli
  tools/g2m_canon_v2_cli.cpp
  src/prefix_radix_cache.cpp
  src/unified_prefix_cache.cpp
)
target_include_directories(g2m_canon_v2_cli PRIVATE include third_party)
target_link_libraries(g2m_canon_v2_cli PRIVATE Threads::Threads rt)
target_compile_options(g2m_canon_v2_cli PRIVATE -Wall -Wextra)

# Lane B2: Pure-CPU L0 test for GaudiRT Feature 2 PMMU/EDMA/PDMA guards + partition-scoped RoceHealthMonitor
add_executable(test_pmmu_and_roce_scope tools/test_pmmu_and_roce_scope.cpp src/telemetry.cpp)
target_include_directories(test_pmmu_and_roce_scope PRIVATE include)
target_link_libraries(test_pmmu_and_roce_scope PRIVATE Threads::Threads)
target_compile_options(test_pmmu_and_roce_scope PRIVATE -Wall -Wextra)

# Lane C6-P2: Pure-CPU L0 test for Engine ARC V2 capability probe, hybrid routing & ECB packer
add_executable(test_arc_v2_dispatch tools/test_arc_v2_dispatch.cpp)
target_include_directories(test_arc_v2_dispatch PRIVATE include)
target_compile_options(test_arc_v2_dispatch PRIVATE -Wall -Wextra -Wpedantic)

# Pure-CPU L0 & Prove-RED tests for DSV4.1 control laws, indexer budget, frame_gen, and Fence 59 TBO
add_executable(test_dsv41_control_laws tools/test_dsv41_control_laws.cpp src/kv_pages.cpp src/sync_audit.cpp)
target_include_directories(test_dsv41_control_laws PRIVATE include src)
target_compile_options(test_dsv41_control_laws PRIVATE -Wall -Wextra -Wpedantic)

# Pure-CPU L0 + TSan/ASan/UBSan tests for Engram L1 pre-launch & 3L Draft TP-MME WeightPack slicing
add_executable(test_decode_policy_zero_card
  tools/test_decode_policy_zero_card.cpp
  src/engram.cpp
  src/tinylfu_row_cache.cpp
  src/uring_batch_reader.cpp
  src/weights.cpp
)
target_compile_definitions(test_decode_policy_zero_card PRIVATE G2M_CPU_ONLY=1)
target_include_directories(test_decode_policy_zero_card PRIVATE include third_party)
target_link_libraries(test_decode_policy_zero_card PRIVATE Threads::Threads rt)
target_compile_options(test_decode_policy_zero_card PRIVATE -Wall -Wextra)

# Register all pure-CPU L0 tests with CTest label "cpu_l0"
foreach(t
  test_sram_layout
  test_sync_manager
  test_kv_pages
  test_plan_cache
  test_models_metadata
  test_slowpath_alerts
  test_pmmu_and_roce_scope
  test_arc_v2_dispatch
  test_dsv41_control_laws
  test_decode_policy_zero_card
  test_mistral5_vision_img
  test_mistral5_prefix_cache
  test_mistral5_weightpack_3d
  test_prefix_nvme_l2
  test_prefix_cache
  test_guided_decoding
  test_safety_guards
  test_host_table_residency
  test_tinylfu_row_cache
  test_uring_batch_reader
  test_srpt_scheduler
  test_async_prefix_snapshot
  test_prompt_lookup
  test_p1_policy_guards
  test_v2_rc_regressions
  test_kv_compression
  test_dsv41_chat_codec
  test_prefix_radix_cache
  test_radix_digest
  test_vision_hotfix_guards
  test_vision_meta_cache
  test_prefill_fastpaths
  test_fp8_wht_quant
)
  add_test(NAME ${t} COMMAND ${t})
  set_tests_properties(${t} PROPERTIES LABELS "cpu_l0")
endforeach()

add_test(NAME test_engram_pack_and_avx512 COMMAND test_engram_pack_and_avx512 $<TARGET_FILE:g2m_pack_engram>)
set_tests_properties(test_engram_pack_and_avx512 PROPERTIES LABELS "cpu_l0")

add_test(NAME test_engram_tiered COMMAND test_engram_tiered $<TARGET_FILE:g2m_pack_engram>)
set_tests_properties(test_engram_tiered PROPERTIES LABELS "cpu_l0")

# Pure-CPU L0 Prove-RED/GREEN tests for DP8 default policy, TBO, indexer chain, and Engram WKV guards
add_executable(test_dp8_policy_and_tbo tools/test_dp8_policy_and_tbo.cpp src/kv_pages.cpp src/sync_audit.cpp)
target_include_directories(test_dp8_policy_and_tbo PRIVATE include src)
target_compile_options(test_dp8_policy_and_tbo PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME test_dp8_policy_and_tbo COMMAND test_dp8_policy_and_tbo)
set_tests_properties(test_dp8_policy_and_tbo PROPERTIES LABELS "cpu_l0")

# Pure-CPU L0 + ASan/UBSan/LSan + TSan prove-RED/prove-GREEN suite for 4-card agent serving guards
if(G2M_CPU_ONLY)
  add_executable(test_serving_4c_agent_guards
    tests/test_serving_4c_agent_guards.cpp
    src/serving_engine.cpp
    src/serving_supervisor.cpp
    src/serving_dp_router.cpp
    src/serving_cluster_telemetry.cpp
    src/serving_cluster_loop.cpp
    src/serving_cluster_delivery.cpp
    src/serving_cluster_prefix.cpp
    src/serving_cluster_park.cpp
    src/serving_cluster_admit.cpp
    src/serving_cluster_pf_wave.cpp
    src/serving_cluster_pf_launch.cpp
    src/serving_cluster_hol_bypass.cpp
    src/serving_cluster_ap.cpp
    src/serving_cluster_oom_c1.cpp
    src/serving_cluster_dp_step.cpp
    src/prefix_radix_cache.cpp
    src/unified_prefix_cache.cpp
    src/kv_pages.cpp
    src/kv_trace.cpp
    src/flight_recorder.cpp
    src/circuit_breaker.cpp
    src/telemetry.cpp
    src/vision_img.cpp
    src/vision_meta_cache.cpp
    src/vision_video_libav.cpp
    src/vision_pipeline.cpp
  )
  target_include_directories(test_serving_4c_agent_guards PRIVATE include third_party)
  target_link_libraries(test_serving_4c_agent_guards PRIVATE g2m_text g2m_httplib ZLIB::ZLIB ${CMAKE_DL_LIBS} Threads::Threads rt)
else()
  add_executable(test_serving_4c_agent_guards tests/test_serving_4c_agent_guards.cpp)
  target_include_directories(test_serving_4c_agent_guards PRIVATE include third_party)
  target_link_libraries(test_serving_4c_agent_guards PRIVATE g2m_server_frontend g2m_serving g2m_vision g2m_runtime g2m_text g2m_httplib Threads::Threads)
endif()
target_compile_options(test_serving_4c_agent_guards PRIVATE -Wall -Wextra)
add_test(NAME test_serving_4c_agent_guards COMMAND test_serving_4c_agent_guards)
set_tests_properties(test_serving_4c_agent_guards PROPERTIES LABELS "cpu_l0")

# Pure-CPU L0 + ASan/UBSan/LSan + TSan prove-RED/prove-GREEN suite for PrefixShmPool nc budget law
add_executable(test_prefix_shm_nc_budget
  tests/test_prefix_shm_nc_budget.cpp
  src/unified_prefix_cache.cpp
  src/prefix_radix_cache.cpp
)
target_include_directories(test_prefix_shm_nc_budget PRIVATE include third_party)
target_link_libraries(test_prefix_shm_nc_budget PRIVATE Threads::Threads rt)
target_compile_options(test_prefix_shm_nc_budget PRIVATE -Wall -Wextra)
add_test(NAME test_prefix_shm_nc_budget COMMAND test_prefix_shm_nc_budget)
set_tests_properties(test_prefix_shm_nc_budget PROPERTIES LABELS "cpu_l0")

# Pure-CPU L0 + ASan/UBSan/LSan + TSan prove-RED/prove-GREEN suite for
# ep_size>=8 comm_rs_fp32 SSOT, adaptive 64/256 MiB pf_kv_f8_ded_bytes,
# and 8c DP2xTP4 prefill indexer code_pool slimming policy.
add_executable(test_ep8_fp32_and_kv_scratch tests/test_ep8_fp32_and_kv_scratch.cpp)
target_include_directories(test_ep8_fp32_and_kv_scratch PRIVATE include third_party)
target_compile_options(test_ep8_fp32_and_kv_scratch PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME test_ep8_fp32_and_kv_scratch COMMAND test_ep8_fp32_and_kv_scratch)
set_tests_properties(test_ep8_fp32_and_kv_scratch PROPERTIES LABELS "cpu_l0")

# Issue #10: SmartDynK T=0/T>0 isolation & mixed-context cost model, TP4 minimal-span
# gather planner & symmetry guard, persistent StochasticVerifyPool bit-exactness,
# batch stochastic drafting RPC glue, GuidedDecoder & TSan stress.
add_executable(test_issue10_t1_verify_and_dynk
  tools/test_issue10_t1_verify_and_dynk.cpp
)
target_include_directories(test_issue10_t1_verify_and_dynk PRIVATE include third_party)
target_link_libraries(test_issue10_t1_verify_and_dynk PRIVATE g2m_text Threads::Threads)
target_compile_options(test_issue10_t1_verify_and_dynk PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME test_issue10_t1_verify_and_dynk COMMAND test_issue10_t1_verify_and_dynk)
set_tests_properties(test_issue10_t1_verify_and_dynk PROPERTIES LABELS "cpu_l0")
