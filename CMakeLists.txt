cmake_minimum_required(VERSION 3.20)
project(g2m LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

list(APPEND CMAKE_MODULE_PATH ${CMAKE_SOURCE_DIR}/cmake)
find_package(SynapseAI REQUIRED)
find_package(Threads REQUIRED)
find_package(ZLIB REQUIRED)
find_library(ZSTD_LIBRARY NAMES zstd REQUIRED)

add_subdirectory(tpc)

# Layer 1: 100% model-agnostic Direct-SCAL bare-metal runtime (QMAN/MME/TPC/HCCL/PDMA/Telemetry)
add_library(g2m_runtime STATIC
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
  src/fast_ar.cpp
  src/weights.cpp
  src/flight_recorder.cpp
  src/circuit_breaker.cpp
  src/telemetry.cpp
)
target_include_directories(g2m_runtime PUBLIC include)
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
add_dependencies(g2m_runtime g2m_tpc_common)

# Layer 1b: 100% model-agnostic pure-host VLIW Codegen + parameterized op planners (zero Synapse/tpc-clang subprocess)
add_library(g2m_ops STATIC
  src/ops/sha256.cpp
  src/ops/codegen.cpp
  src/ops/kernel_cache.cpp
  src/ops/moe_plan.cpp
  src/ops/attention_plan.cpp
  src/ops/linear_attn_plan.cpp
  src/ops/vliw/vliw_program.cpp
  src/ops/vliw/vliw_dag.cpp
  src/ops/vliw/gaudi2_vliw_math.cpp
  src/ops/vliw/codegen_vliw_backend.cpp
)
target_include_directories(g2m_ops PUBLIC include)
target_include_directories(g2m_ops SYSTEM PRIVATE third_party)
target_link_libraries(g2m_ops PUBLIC g2m_runtime Threads::Threads)
target_compile_options(g2m_ops PRIVATE -Wall -Wextra)

# Layer 2: Model-agnostic dual-backend Vision Encoder & Pipeline (HPU ViT + Sidecar fallback + SHA-256 LRU)
add_library(g2m_vision STATIC
  src/vision_img.cpp
  src/vision_encoder.cpp
  src/vision_pipeline.cpp
)
target_include_directories(g2m_vision PUBLIC include)
target_include_directories(g2m_vision SYSTEM PRIVATE third_party)
target_link_libraries(g2m_vision PUBLIC g2m_runtime g2m_ops g2m_httplib PRIVATE ZLIB::ZLIB)
target_compile_options(g2m_vision PRIVATE -Wall -Wextra)
add_dependencies(g2m_vision g2m_tpc_mistral5)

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

# Layer 2b: 100% model-agnostic text/tokenization/guided-FSM library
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

add_executable(test_mistral5_vision_img tools/test_mistral5_vision_img.cpp src/vision_img.cpp)
target_include_directories(test_mistral5_vision_img PRIVATE include third_party)
target_link_libraries(test_mistral5_vision_img PRIVATE ZLIB::ZLIB)
target_compile_options(test_mistral5_vision_img PRIVATE -Wall -Wextra)

add_executable(test_mistral5_prefix_cache tools/test_mistral5_prefix_cache.cpp src/mistral5_prefix_cache.cpp src/unified_prefix_cache.cpp src/prefix_radix_cache.cpp)
target_include_directories(test_mistral5_prefix_cache PRIVATE include third_party)
target_link_libraries(test_mistral5_prefix_cache PRIVATE Threads::Threads rt)
target_compile_options(test_mistral5_prefix_cache PRIVATE -Wall -Wextra)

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

add_library(g2m_httplib STATIC third_party/httplib/httplib.cpp)
target_include_directories(g2m_httplib PUBLIC third_party)
target_compile_definitions(g2m_httplib PUBLIC CPPHTTPLIB_ZLIB_SUPPORT CPPHTTPLIB_ZSTD_SUPPORT)
target_link_libraries(g2m_httplib PUBLIC ZLIB::ZLIB ${ZSTD_LIBRARY} Threads::Threads)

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
  apps/g2m_server_sched.cpp
  apps/g2m_server_rpc.cpp
)
target_include_directories(g2m_server PRIVATE apps third_party)
target_link_libraries(g2m_server PRIVATE g2m_server_frontend g2m_core g2m_text g2m_httplib g2m_mistral5)
target_compile_options(g2m_server PRIVATE -Wall -Wextra)

# L0 Unit & Architectural Isolation Tests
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

add_executable(test_mme_synth tools/test_mme_synth.cpp)
target_include_directories(test_mme_synth PRIVATE include third_party)
target_link_libraries(test_mme_synth PRIVATE g2m_runtime)
target_compile_options(test_mme_synth PRIVATE -Wall -Wextra)

add_executable(test_hazard_engine tools/test_hazard_engine.cpp)
target_include_directories(test_hazard_engine PRIVATE include third_party)
target_link_libraries(test_hazard_engine PRIVATE g2m_runtime)
target_compile_options(test_hazard_engine PRIVATE -Wall -Wextra)

add_executable(test_native_comm tools/test_native_comm.cpp)
target_include_directories(test_native_comm PRIVATE include third_party)
target_link_libraries(test_native_comm PRIVATE g2m_runtime)
target_compile_options(test_native_comm PRIVATE -Wall -Wextra)

add_executable(test_vliw_codegen tools/test_vliw_codegen.cpp)
target_include_directories(test_vliw_codegen PRIVATE include third_party)
target_link_libraries(test_vliw_codegen PRIVATE g2m_ops Threads::Threads)
target_compile_options(test_vliw_codegen PRIVATE -Wall -Wextra)

add_executable(test_op_plans tools/test_op_plans.cpp)
target_include_directories(test_op_plans PRIVATE include third_party)
target_link_libraries(test_op_plans PRIVATE g2m_ops Threads::Threads)
target_compile_options(test_op_plans PRIVATE -Wall -Wextra)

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

add_executable(test_vision_pipeline tools/test_vision_pipeline.cpp)
target_include_directories(test_vision_pipeline PRIVATE include third_party)
target_link_libraries(test_vision_pipeline PRIVATE g2m_vision Threads::Threads)
target_compile_options(test_vision_pipeline PRIVATE -Wall -Wextra)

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
target_include_directories(test_v2_rc_regressions PRIVATE include third_party ${SynapseAI_INCLUDE_DIR})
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
