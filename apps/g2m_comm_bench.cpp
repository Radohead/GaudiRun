// Phase 1 Multi-Card Direct MME/TPC + HCCL Verification & Benchmark Harness.
// Validates:
//   1. Hardware self-test of SM2 -> SM3 LongSO & SM3 LongMonitor (SW-67146 WA) -> FENCE_WAIT(62) on every rank
//   2. Bit-exact Direct(TPC) -> EpCommunicator(AllGather / ReduceScatter / Broadcast / Reduce / AllReduce) -> Direct(TPC)
//      under both Tier-1 (spin sync) and Tier-2 (hardware SM2<->SM3 LongSO async chaining), including 40-layer chain
//   3. 40-layer latency sweep (Tier-1 vs Tier-2) across DSV4.1f EP8 payloads: 10KB, 60KB, 640KB, 3.84MB
//   4. True engine-orthogonal hardware overlap: Direct MME GEMM || HCL Scale-Up Collective (when --mme-desc given)
#include "g2m/direct_mme.hpp"
#include "g2m/ep_comm.hpp"
#include "g2m/fast_ar.hpp"
#include "g2m/graph.hpp"
#include "g2m/numeric.hpp"
#include "g2m/runtime.hpp"
#include "g2m/shm_coord.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

using namespace g2m;

namespace {

double now_us() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::micro>(clock::now().time_since_epoch()).count();
}

uint32_t f32_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    return u;
}

std::vector<int> parse_modules(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(std::stoi(tok));
    }
    return out;
}

double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t idx = std::min(v.size() - 1, size_t(std::floor(p * double(v.size() - 1))));
    return v[idx];
}

struct BenchConfig {
    std::vector<int> modules = {6, 7, 4, 5};
    std::string mme_desc_dir;
    std::string scal_cfg;
    int layers = 40;
    int iters = 15;
    int warmup = 5;
    bool run_tier1 = true;
    bool run_tier2 = true;
    bool allow_all_modules = false;
    CommOptions comm_opts{};
};

void validate_bench_modules(const BenchConfig& cfg) {
    if (cfg.modules.empty() || cfg.modules.size() > static_cast<size_t>(kMaxRanks)) {
        throw std::invalid_argument("modules must contain 1..8 entries");
    }
    uint32_t seen_mask = 0u;
    for (int m : cfg.modules) {
        if (m < 0 || m >= kMaxRanks) {
            throw std::invalid_argument("module ID " + std::to_string(m) + " out of range [0..7]");
        }
        const uint32_t bit = 1u << static_cast<uint32_t>(m);
        if ((seen_mask & bit) != 0u) {
            throw std::invalid_argument("duplicate module ID " + std::to_string(m));
        }
        seen_mask |= bit;
        if (cfg.comm_opts.backend == CommBackendKind::Native && !cfg.allow_all_modules && m > 3) {
            throw std::invalid_argument(
                "REFUSED: --comm-backend native is restricted to modules {0,1,2,3} (got module " +
                std::to_string(m) + "; pass --allow-all-modules only when explicitly approved)");
        }
    }
}

int run_worker(const BenchConfig& cfg, int rank, int world_size, int module_id, const std::string& shm_name) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (!DirectRuntime::ensure_scal_config(cfg.scal_cfg)) {
        throw std::runtime_error("scal-g2m.json not found");
    }

    ShmCoord coord(shm_name, world_size, /*owner=*/false);
    Device dev(module_id, cfg.comm_opts.backend != CommBackendKind::Native);
    const auto info = dev.info();
    if (rank == 0) {
        std::printf("=== g2m Phase 1 Multi-Card Direct+HCCL Benchmark ===\n");
        std::printf("World size: %d cards | Driver: %s | Device: %s (%.1f GiB HBM)\n",
                    world_size, info.driver.c_str(), info.name.c_str(),
                    double(info.total_bytes) / double(1ull << 30));
        std::printf("SCAL_CONFIG_FILE_PATH=%s\n", std::getenv("SCAL_CONFIG_FILE_PATH"));
    }

    // 1. Anchor Synapse MME+TPC once before DirectRuntime runs MME/TPC plans.
    Stream syn_st(dev);
    run_direct_anchor(dev, syn_st);

    // 2. Initialize DirectRuntime (runs SM2 chain + Tier-2 SM2<->SM3 LongSO SW-67146 hardware self-test!).
    DirectRuntime rt(dev);
    if (!rt.chain_enabled() || !rt.hcl_bridge_enabled()) {
        throw std::runtime_error("DirectRuntime chain or Tier-2 HCL bridge failed to initialize");
    }

    // 3. Initialize EpCommunicator (HCCL or Native RDMA + Tier-2 LongSO hooks).
    CommOptions eff_opts = make_comm_options(cfg.comm_opts.backend, cfg.modules,
                                             cfg.comm_opts.native_transport);
    if (cfg.comm_opts.backend == CommBackendKind::Native && !cfg.allow_all_modules) {
        eff_opts.allow_all_modules = false;
    }
    EpCommunicator comm(dev, coord, rank, world_size, /*requested_tier=*/2, /*group_id=*/-1, eff_opts);
    coord.barrier();
    std::printf("[rank %d | mod %d] DirectRuntime OK (SM3 out_long_so=%u) | EpComm OK (backend=%s, tier=%d, hw_chain=%d, lanes=%u)\n",
                rank, module_id, rt.hcl_out_long_so(),
                (comm.backend_kind() == CommBackendKind::Native) ? "native" : "hcl",
                comm.tier(), comm.hw_chain_supported() ? 1 : 0, comm.max_concurrent_lanes());
    coord.barrier();

    if (world_size > 1 && !comm.hw_chain_supported()) {
        throw std::runtime_error("Tier-2 HCL LongSO hook not available on this rank");
    }

    // Load our table-free test TPC kernel (out = in + bias in BF16).
    const std::string tpc_obj = std::string(G2M_TPC_OBJ_DIR) + "/g2m_test_add_bf16_gaudi2.o";
    const uint64_t isa_add = rt.load_tpc_elf(tpc_obj);

    // =========================================================================
    // TEST 2: Bit-Exact Correctness (Direct TPC -> HCCL -> Direct TPC)
    // =========================================================================
    {
        // Local tensor: [rows=24, cols=256] BF16 => 6144 elements (12 KiB/rank), global AllGather => 12*W KiB.
        constexpr uint32_t kCols = 256;
        constexpr uint32_t kRows = 24;
        constexpr uint32_t kLocalElems = kRows * kCols;
        const uint32_t kGlobalElems = kLocalElems * uint32_t(world_size);

        DeviceBuffer d_in(dev, kLocalElems * 2);
        DeviceBuffer d_pre(dev, kLocalElems * 2);
        DeviceBuffer d_ag(dev, kGlobalElems * 2);
        DeviceBuffer d_mid(dev, kGlobalElems * 2);
        DeviceBuffer d_rs(dev, kLocalElems * 2);
        DeviceBuffer d_out(dev, kLocalElems * 2);
        HostBuffer h_buf(dev, kGlobalElems * 2 + 4096);
        const bool is_native = (comm.backend_kind() == CommBackendKind::Native);
        if (is_native) {
            comm.register_buffer(d_pre.address(), d_pre.size());
            comm.register_buffer(d_ag.address(), d_ag.size());
            comm.register_buffer(d_mid.address(), d_mid.size());
            comm.register_buffer(d_rs.address(), d_rs.size());
        }

        // Fill rank-specific exact representable BF16 integers: rank + 1 (1, 2, ..., W).
        const float init_val = float(rank + 1);
        const uint16_t init_bf = to_bf16(init_val);
        for (uint32_t i = 0; i < kLocalElems; ++i) h_buf.as<uint16_t>()[i] = init_bf;
        syn_st.upload(h_buf, 0, d_in, 0, kLocalElems * 2);
        syn_st.synchronize();

        auto make_add_plan = [&](const DeviceBuffer& src, const DeviceBuffer& dst, uint32_t rows, float bias) {
            auto pl = std::make_unique<DirectPlan>(rt);
            DirectTpcTensor ts[2] = {
                {src.address(), DType::BF16, 2, {kCols, rows, 1, 1, 1}, {0, 0, 0, 0, 0}, 0},
                {dst.address(), DType::BF16, 2, {kCols, rows, 1, 1, 1}, {0, 0, 0, 0, 0}, 0},
            };
            const uint32_t srf[1] = {f32_bits(bias)};
            pl->add_tpc(isa_add, ts, srf, rows, 24);
            pl->prepare();
            return pl;
        };

        // Pre: d_pre = d_in + 1.0  (= rank + 2)
        // AllGather: d_ag[r] = r + 2
        // Mid: d_mid = d_ag + 0.5  (= r + 2.5)
        // ReduceScatter(Sum): d_rs = sum_over_ranks(rank + 2.5) = W * (rank + 2.5)
        // Post: d_out = d_rs + 0.25 (= W * (rank + 2.5) + 0.25)
        auto p_pre  = make_add_plan(d_in, d_pre, kRows, 1.0f);
        auto p_mid  = make_add_plan(d_ag, d_mid, kRows * uint32_t(world_size), 0.5f);
        auto p_post = make_add_plan(d_rs, d_out, kRows, 0.25f);

        const float expected_single = float(world_size) * (float(rank) + 2.5f) + 0.25f;
        const uint16_t expected_bf = to_bf16(expected_single);

        auto verify_buf = [&](const DeviceBuffer& buf, uint32_t elems, uint16_t exp_bf, const char* label) {
            syn_st.download(buf, 0, h_buf, 0, elems * 2);
            syn_st.synchronize();
            uint32_t bad = 0;
            uint16_t first_got = 0;
            for (uint32_t i = 0; i < elems; ++i) {
                if (h_buf.as<uint16_t>()[i] != exp_bf) {
                    if (bad == 0) first_got = h_buf.as<uint16_t>()[i];
                    ++bad;
                }
            }
            if (bad > 0) {
                throw std::runtime_error(std::string(label) + " mismatch on rank " + std::to_string(rank) +
                                         ": bad=" + std::to_string(bad) + "/" + std::to_string(elems) +
                                         " got=" + std::to_string(from_bf16(first_got)) +
                                         " exp=" + std::to_string(from_bf16(exp_bf)));
            }
        };

        // 2a. Tier-1 correctness
        if (cfg.run_tier1) {
            syn_st.zero(d_out, 0, d_out.size());
            syn_st.synchronize();
            coord.barrier();
            p_pre->run();
            comm.all_gather(d_pre.address(), d_ag.address(), kLocalElems, hcclBfloat16);
            comm.synchronize();
            p_mid->run();
            comm.reduce_scatter(d_mid.address(), d_rs.address(), kLocalElems, hcclBfloat16, hcclSum);
            comm.synchronize();
            p_post->run();
            verify_buf(d_out, kLocalElems, expected_bf, "Tier1-AG+RS");
            coord.barrier();
            if (rank == 0) std::printf("[PASS] Test 2a: Tier-1 Direct->AG->Direct->RS->Direct bit-exact (%u elems/rank)\n", kLocalElems);
        }

        // 2b. Tier-2 correctness (single layer + 40-layer hardware-chained pipeline with ZERO host waits!)
        if (cfg.run_tier2 && world_size > 1) {
            syn_st.zero(d_out, 0, d_out.size());
            syn_st.synchronize();
            coord.barrier();
            {
                const uint64_t t1 = rt.submit_plan_signal_hcl(*p_pre);
                comm.wait_long_so(rt.hcl_out_long_so(), t1);
                comm.all_gather(d_pre.address(), d_ag.address(), kLocalElems, hcclBfloat16);
                const HclSyncInfo e1 = comm.record_long_so();

                uint64_t t2 = 0;
                rt.submit_plan_after_hcl(uint32_t(e1.long_so_index), e1.target_value, *p_mid, false, &t2);
                comm.wait_long_so(rt.hcl_out_long_so(), t2);
                comm.reduce_scatter(d_mid.address(), d_rs.address(), kLocalElems, hcclBfloat16, hcclSum);
                const HclSyncInfo e2 = comm.record_long_so();

                rt.submit_plan_after_hcl(uint32_t(e2.long_so_index), e2.target_value, *p_post, /*signal_host=*/true);
                rt.wait_host_credits(1);
            }
            verify_buf(d_out, kLocalElems, expected_bf, "Tier2-1layer-AG+RS");
            coord.barrier();
            if (rank == 0) std::printf("[PASS] Test 2b: Tier-2 1-layer HW-chained Direct->AG->Direct->RS->Direct bit-exact\n");

            // 2c. Tier-2 Broadcast + Reduce (C1 single-active-DP fast path!)
            // Root 0 broadcasts d_pre (= 2.0), all ranks add 1.0 (= 3.0), Reduce(Sum, root=0) -> 3.0*W, post +0.5 -> 3W+0.5
            auto p_bcast_mid = make_add_plan(d_ag, d_mid, kRows, 1.0f);  // reuse first kLocalElems of d_ag/d_mid
            syn_st.zero(d_ag, 0, kLocalElems * 2);
            syn_st.zero(d_rs, 0, kLocalElems * 2);
            syn_st.zero(d_out, 0, d_out.size());
            syn_st.synchronize();
            coord.barrier();
            {
                const uint64_t t1 = rt.submit_plan_signal_hcl(*p_pre);
                comm.wait_long_so(rt.hcl_out_long_so(), t1);
                comm.broadcast(d_pre.address(), d_ag.address(), kLocalElems, hcclBfloat16, /*root=*/0);
                const HclSyncInfo e1 = comm.record_long_so();

                uint64_t t2 = 0;
                rt.submit_plan_after_hcl(uint32_t(e1.long_so_index), e1.target_value, *p_bcast_mid, false, &t2);
                comm.wait_long_so(rt.hcl_out_long_so(), t2);
                comm.reduce(d_mid.address(), d_rs.address(), kLocalElems, hcclBfloat16, /*root=*/0, hcclSum);
                const HclSyncInfo e2 = comm.record_long_so();

                rt.submit_plan_after_hcl(uint32_t(e2.long_so_index), e2.target_value, *p_post, /*signal_host=*/true);
                rt.wait_host_credits(1);
            }
            if (rank == 0) {
                const float exp_br = float(world_size) * 3.0f + 0.25f;
                verify_buf(d_out, kLocalElems, to_bf16(exp_br), "Tier2-Bcast+Reduce");
            }
            coord.barrier();
            if (rank == 0) std::printf("[PASS] Test 2c: Tier-2 C1 Broadcast(root=0) + Reduce(root=0) HW-chained bit-exact\n");

            // 2d. 40-layer back-to-back Tier-2 pipeline (zero host sync inside the 40 layers!)
            // Each layer: d_buf = d_buf + 1.0 -> AllGather(d_buf -> d_ag) -> d_buf = d_ag[rank] + 0.0 -> check value = init + 40!
            DeviceBuffer d_acc(dev, kLocalElems * 2);
            DeviceBuffer d_acc_tmp(dev, kLocalElems * 2);
            if (is_native) comm.register_buffer(d_acc_tmp.address(), d_acc_tmp.size());
            for (uint32_t i = 0; i < kLocalElems; ++i) h_buf.as<uint16_t>()[i] = to_bf16(float(rank));
            syn_st.upload(h_buf, 0, d_acc, 0, kLocalElems * 2);
            syn_st.synchronize();

            auto p_step_inc = make_add_plan(d_acc, d_acc_tmp, kRows, 1.0f);
            // Read back slice of rank `rank` from d_ag (byte offset = rank * kLocalElems * 2) and add 0.0 -> d_acc
            auto p_step_copy = std::make_unique<DirectPlan>(rt);
            {
                const uint64_t slice_addr = d_ag.address() + uint64_t(rank) * uint64_t(kLocalElems) * 2ull;
                DirectTpcTensor ts[2] = {
                    {slice_addr, DType::BF16, 2, {kCols, kRows, 1, 1, 1}, {0, 0, 0, 0, 0}, 0},
                    {d_acc.address(), DType::BF16, 2, {kCols, kRows, 1, 1, 1}, {0, 0, 0, 0, 0}, 0},
                };
                const uint32_t srf[1] = {f32_bits(0.0f)};
                p_step_copy->add_tpc(isa_add, ts, srf, kRows, 24);
                p_step_copy->prepare();
            }

            coord.barrier();
            for (int l = 0; l < cfg.layers; ++l) {
                const bool last = (l + 1 == cfg.layers);
                // Keep <= 10 layers unwaited in 64 KiB SCAL command ring? 40 layers * ~240B = ~9.6 KiB << 64 KiB!
                const uint64_t t_sig = rt.submit_plan_signal_hcl(*p_step_inc);
                comm.wait_long_so(rt.hcl_out_long_so(), t_sig);
                comm.all_gather(d_acc_tmp.address(), d_ag.address(), kLocalElems, hcclBfloat16);
                const HclSyncInfo ev = comm.record_long_so();
                // On non-last layers, emit fence63 after copy so next layer's p_step_inc waits for d_acc!
                rt.submit_plan_after_hcl(uint32_t(ev.long_so_index), ev.target_value, *p_step_copy,
                                         /*signal_host=*/last, /*out_hcl_seq=*/nullptr, /*also_fence63=*/!last);
            }
            rt.wait_host_credits(1);
            verify_buf(d_acc, kLocalElems, to_bf16(float(rank + cfg.layers)), "Tier2-40layer-chain");
            if (is_native) comm.unregister_buffer(d_acc_tmp.address());
            coord.barrier();
            if (rank == 0) {
                std::printf("[PASS] Test 2d: Tier-2 %d-layer zero-host-wait HW chain bit-exact (acc = rank + %d)\n",
                            cfg.layers, cfg.layers);
            }

            // 2e. CommToken async API check (all_gather_async / reduce_scatter_async / poll_token / wait_token_host)
            syn_st.zero(d_ag, 0, d_ag.size());
            syn_st.zero(d_rs, 0, d_rs.size());
            syn_st.zero(d_out, 0, d_out.size());
            syn_st.synchronize();
            coord.barrier();
            {
                CommStreamDesc desc{};
                desc.lane = 0;
                desc.dep_sm3_long_so_idx = 0;
                desc.dep_target = 0;
                desc.allow_rtr_elision = true;
                desc.enable_slice_pipeline = true;

                p_pre->run();
                const CommToken tok_ag = comm.all_gather_async(
                    d_pre.address(), d_ag.address(), kLocalElems, hcclBfloat16, desc);
                if (tok_ag.valid()) {
                    comm.wait_token_host(tok_ag);
                    if (!comm.poll_token(tok_ag)) {
                        throw std::runtime_error("Test 2e: poll_token(tok_ag) false after wait_token_host");
                    }
                } else {
                    comm.synchronize();
                }

                p_mid->run();
                const CommToken tok_rs = comm.reduce_scatter_async(
                    d_mid.address(), d_rs.address(), kLocalElems, hcclBfloat16, hcclSum, desc);
                if (tok_rs.valid()) {
                    comm.wait_token_host(tok_rs);
                    if (!comm.poll_token(tok_rs)) {
                        throw std::runtime_error("Test 2e: poll_token(tok_rs) false after wait_token_host");
                    }
                } else {
                    comm.synchronize();
                }

                p_post->run();
                verify_buf(d_out, kLocalElems, expected_bf, "Test2e-CommToken-AG+RS");
            }
            coord.barrier();
            if (rank == 0) {
                std::printf("[PASS] Test 2e: CommToken all_gather_async + reduce_scatter_async + poll/wait bit-exact (max_lanes=%u)\n",
                            comm.max_concurrent_lanes());
            }
        }
        if (is_native) {
            comm.unregister_buffer(d_pre.address());
            comm.unregister_buffer(d_ag.address());
            comm.unregister_buffer(d_mid.address());
            comm.unregister_buffer(d_rs.address());
        }
    }

    // =========================================================================
    // TEST 3: 40-Layer Latency Sweep (Tier-1 vs Tier-2) on DSV4.1f Payloads
    // =========================================================================
    if (world_size > 1) {
        struct PayloadCase {
            const char* name;
            size_t local_bytes;   // per-rank slice bytes for AG / RS, or full message bytes for Bcast / Reduce
            bool is_bcast_reduce; // true => Broadcast + Reduce (C1 single-DP fast path); false => AllGather + ReduceScatter
        };
        // Exact DeepSeek-V4.1-Flash EP8 payload footprints (H=5120, FP8=5KB/tok, BF16=10KB/tok):
        //   - C1 Bcast+Reduce (1 tok): 5 KB FP8 Bcast + 10 KB BF16 Reduce (use 10 KB BF16 both for conservative bound)
        //   - C1 AG+RS (1 tok/rank, 8 ranks = 80 KB global): 10 KB/rank
        //   - C1+DSpark Bcast+Reduce (6 tok): 60 KB BF16
        //   - C8+DSpark AG+RS (6 tok/rank = 60 KB/rank, 480 KB global)
        //   - C64 AG+RS (8 tok/rank = 80 KB/rank, 640 KB global)
        //   - C64+DSpark AG+RS (48 tok/rank = 480 KB/rank, 3.84 MB global)
        const std::vector<PayloadCase> cases = {
            {"C1_10KB_Bcast+Red",    10u * 1024u,  true},
            {"C1_10KB/r_AG+RS",      10u * 1024u,  false},
            {"C1D_60KB_Bcast+Red",   60u * 1024u,  true},
            {"C8D_60KB/r_AG+RS",     60u * 1024u,  false},
            {"C64_80KB/r_AG+RS",     80u * 1024u,  false},
            {"C64D_480KB/r_AG+RS",   480u * 1024u, false},
        };

        const size_t max_local = 512u * 1024u;
        const size_t max_global = max_local * size_t(world_size);
        DeviceBuffer d_loc_a(dev, max_local);
        DeviceBuffer d_loc_b(dev, max_local);
        DeviceBuffer d_glb_a(dev, max_global);
        DeviceBuffer d_glb_b(dev, max_global);
        syn_st.zero(d_loc_a, 0, d_loc_a.size());
        syn_st.zero(d_glb_a, 0, d_glb_a.size());
        syn_st.synchronize();
        const bool is_native_t3 = (comm.backend_kind() == CommBackendKind::Native);
        if (is_native_t3) {
            comm.register_buffer(d_loc_b.address(), d_loc_b.size());
            comm.register_buffer(d_glb_a.address(), d_glb_a.size());
            comm.register_buffer(d_glb_b.address(), d_glb_b.size());
        }

        // Tiny Direct TPC op (24 rows x 128 cols = 6 KiB, ~4 us) representing pre/post-comm Direct compute.
        auto make_tiny_tpc = [&](const DeviceBuffer& src, const DeviceBuffer& dst) {
            auto pl = std::make_unique<DirectPlan>(rt);
            DirectTpcTensor ts[2] = {
                {src.address(), DType::BF16, 2, {128, 24, 1, 1, 1}, {0, 0, 0, 0, 0}, 0},
                {dst.address(), DType::BF16, 2, {128, 24, 1, 1, 1}, {0, 0, 0, 0, 0}, 0},
            };
            const uint32_t srf[1] = {f32_bits(0.0f)};
            pl->add_tpc(isa_add, ts, srf, 24, 24);
            pl->prepare();
            return pl;
        };
        auto p_tiny1 = make_tiny_tpc(d_loc_a, d_loc_b);
        auto p_tiny2 = make_tiny_tpc(d_glb_a, d_glb_b);
        auto p_tiny3 = make_tiny_tpc(d_loc_b, d_loc_a);

        // Measure standalone tiny TPC baseline for reference.
        std::vector<double> tpc_samples;
        for (int it = 0; it < cfg.warmup + cfg.iters; ++it) {
            const double t0 = now_us();
            p_tiny1->run();
            const double dt = now_us() - t0;
            if (it >= cfg.warmup) tpc_samples.push_back(dt);
        }
        const double tpc_med = percentile(tpc_samples, 0.50);

        if (rank == 0) {
            std::printf("\n=== Test 3: %d-Layer Latency Benchmark (tiny TPC baseline = %.1f us) ===\n",
                        cfg.layers, tpc_med);
            std::printf("%-22s | %-10s | %10s | %10s | %10s | %10s\n",
                        "Payload Case", "Global B", "Tier1/lay", "Tier1 40L", "Tier2/lay", "Tier2 40L");
            std::printf("-----------------------+------------+------------+------------+------------+-----------\n");
        }

        for (const auto& pc : cases) {
            const size_t bf16_elems = pc.local_bytes / 2;
            const size_t global_bytes = pc.is_bcast_reduce ? pc.local_bytes : (pc.local_bytes * size_t(world_size));

            auto run_tier1_40L = [&]() {
                for (int l = 0; l < cfg.layers; ++l) {
                    p_tiny1->run();
                    if (pc.is_bcast_reduce) {
                        comm.broadcast(d_loc_b.address(), d_glb_a.address(), bf16_elems, hcclBfloat16, 0);
                    } else {
                        comm.all_gather(d_loc_b.address(), d_glb_a.address(), bf16_elems, hcclBfloat16);
                    }
                    comm.synchronize();
                    p_tiny2->run();
                    if (pc.is_bcast_reduce) {
                        comm.reduce(d_glb_b.address(), d_loc_b.address(), bf16_elems, hcclBfloat16, 0, hcclSum);
                    } else {
                        comm.reduce_scatter(d_glb_b.address(), d_loc_b.address(), bf16_elems, hcclBfloat16, hcclSum);
                    }
                    comm.synchronize();
                    p_tiny3->run();
                }
            };

            auto run_tier2_40L = [&]() {
                // Chunk host credit every 10 layers so 64 KiB SCAL command ring never approaches capacity.
                // Each layer emits ~400B -> 10 layers = 4 KiB; wait oldest chunk if >= 2 chunks in flight.
                constexpr int kChunkLayers = 10;
                int in_flight_credits = 0;
                for (int l = 0; l < cfg.layers; ++l) {
                    const bool is_last = (l + 1 == cfg.layers);
                    const bool is_chunk_end = (((l + 1) % kChunkLayers) == 0) || is_last;

                    const uint64_t t1 = rt.submit_plan_signal_hcl(*p_tiny1);
                    comm.wait_long_so(rt.hcl_out_long_so(), t1);
                    if (pc.is_bcast_reduce) {
                        comm.broadcast(d_loc_b.address(), d_glb_a.address(), bf16_elems, hcclBfloat16, 0);
                    } else {
                        comm.all_gather(d_loc_b.address(), d_glb_a.address(), bf16_elems, hcclBfloat16);
                    }
                    const HclSyncInfo e1 = comm.record_long_so();

                    uint64_t t2 = 0;
                    rt.submit_plan_after_hcl(uint32_t(e1.long_so_index), e1.target_value, *p_tiny2, false, &t2);
                    comm.wait_long_so(rt.hcl_out_long_so(), t2);
                    if (pc.is_bcast_reduce) {
                        comm.reduce(d_glb_b.address(), d_loc_b.address(), bf16_elems, hcclBfloat16, 0, hcclSum);
                    } else {
                        comm.reduce_scatter(d_glb_b.address(), d_loc_b.address(), bf16_elems, hcclBfloat16, hcclSum);
                    }
                    const HclSyncInfo e2 = comm.record_long_so();

                    rt.submit_plan_after_hcl(uint32_t(e2.long_so_index), e2.target_value, *p_tiny3,
                                             /*signal_host=*/is_chunk_end, /*out_hcl_seq=*/nullptr,
                                             /*also_fence63=*/!is_last);
                    if (is_chunk_end) {
                        ++in_flight_credits;
                        if (!is_last && in_flight_credits >= 2) {
                            rt.wait_host_credits(1);
                            --in_flight_credits;
                        }
                    }
                }
                if (in_flight_credits > 0) rt.wait_host_credits(uint64_t(in_flight_credits));
            };

            std::vector<double> s_t1, s_t2;
            if (cfg.run_tier1) {
                for (int it = 0; it < cfg.warmup + cfg.iters; ++it) {
                    coord.barrier();
                    const double t0 = now_us();
                    run_tier1_40L();
                    const double dt = now_us() - t0;
                    if (it >= cfg.warmup) s_t1.push_back(dt);
                }
            }
            if (cfg.run_tier2) {
                for (int it = 0; it < cfg.warmup + cfg.iters; ++it) {
                    coord.barrier();
                    const double t0 = now_us();
                    run_tier2_40L();
                    const double dt = now_us() - t0;
                    if (it >= cfg.warmup) s_t2.push_back(dt);
                }
            }
            const double m1_ms = percentile(s_t1, 0.50) / 1000.0;
            const double m2_ms = percentile(s_t2, 0.50) / 1000.0;
            coord.board().rank_metrics[rank][0] = m1_ms;
            coord.board().rank_metrics[rank][1] = m2_ms;
            coord.barrier();
            if (rank == 0) {
                double max_t1 = 0, max_t2 = 0;
                for (int r = 0; r < world_size; ++r) {
                    max_t1 = std::max(max_t1, coord.board().rank_metrics[r][0]);
                    max_t2 = std::max(max_t2, coord.board().rank_metrics[r][1]);
                }
                std::printf("%-22s | %7.1f KB | %7.1f us | %7.2f ms | %7.1f us | %7.2f ms\n",
                            pc.name, double(global_bytes) / 1024.0,
                            max_t1 * 1000.0 / cfg.layers, max_t1,
                            max_t2 * 1000.0 / cfg.layers, max_t2);
            }
        }
        if (is_native_t3) {
            comm.unregister_buffer(d_loc_b.address());
            comm.unregister_buffer(d_glb_a.address());
            comm.unregister_buffer(d_glb_b.address());
        }
    }

    // =========================================================================
    // TEST 5: 4-Card PCIe-SHM AVX-512 Fast AllReduce vs Tier-2 HCL (10KB & 60KB)
    // =========================================================================
    if (world_size > 1) {
        FastArChannel fast_ar(rt, coord, rank, world_size, shm_name + "_far");
        if (rank == 0) {
            std::printf("\n=== Test 5: PCIe-SHM AVX-512 Fast AllReduce vs Tier-2 HCL (%d layers, world=%d, fast_ar=%d) ===\n",
                        cfg.layers, world_size, fast_ar.enabled() ? 1 : 0);
        }
        if (!fast_ar.enabled()) {
            if (rank == 0) {
                std::printf("  [SKIP] FastArChannel unavailable (hlthunk_host_memory_map or world_size check failed)\n");
            }
        } else {
            struct FastCase {
                const char* name;
                uint32_t rows;  // elems = rows * 256
            };
            const FastCase fcases[] = {
                {"10KB (T=1, 5120)",  20u},
                {"60KB (T=6, 30720)", 120u},
            };
            constexpr uint32_t kCols = 256u;
            const size_t kMaxBytes = 120u * kCols * 2u;
            DeviceBuffer d_in_f(dev, kMaxBytes);
            DeviceBuffer d_out_f(dev, kMaxBytes);
            DeviceBuffer d_ag_f(dev, kMaxBytes * size_t(world_size));
            HostBuffer h_chk(dev, kMaxBytes + 4096u);
            const bool is_native_t5 = (comm.backend_kind() == CommBackendKind::Native);
            if (is_native_t5) {
                comm.register_buffer(d_in_f.address(), d_in_f.size());
                comm.register_buffer(d_out_f.address(), d_out_f.size());
                comm.register_buffer(d_ag_f.address(), d_ag_f.size());
            }

            if (rank == 0) {
                std::printf("%-18s | %11s | %11s | %11s | %11s | %11s\n",
                            "Payload Case", "TPC+FastAR", "PDMA+FastAR", "CPU FastAR", "T2 HCL AR", "T2 HCL AG");
                std::printf("-------------------+-------------+-------------+-------------+-------------+------------\n");
            }

            for (const auto& fc : fcases) {
                const size_t elems = size_t(fc.rows) * kCols;
                const size_t bytes = elems * 2u;

                // 5a. Bit-exactness verification: HBM -> TPC(PCIe write) -> FastAR -> TPC(PCIe read) -> HBM
                const uint16_t rank_v = to_bf16(float(rank + 1));
                for (size_t i = 0; i < elems; ++i) h_chk.as<uint16_t>()[i] = rank_v;
                syn_st.upload(h_chk, 0, d_in_f, 0, bytes);
                syn_st.synchronize();

                auto make_add_va = [&](uint64_t src_va, uint64_t dst_va, float bias) {
                    auto pl = std::make_unique<DirectPlan>(rt);
                    DirectTpcTensor ts[2] = {
                        {src_va, DType::BF16, 2, {kCols, fc.rows, 1, 1, 1}, {0, 0, 0, 0, 0}, 0},
                        {dst_va, DType::BF16, 2, {kCols, fc.rows, 1, 1, 1}, {0, 0, 0, 0, 0}, 0},
                    };
                    const uint32_t srf[1] = {f32_bits(bias)};
                    pl->add_tpc(isa_add, ts, srf, fc.rows, 24);
                    pl->prepare();
                    return pl;
                };

                auto p_wr_shm = make_add_va(d_in_f.address(), fast_ar.send_dev_va(), 0.0f);
                auto p_rd_shm = make_add_va(fast_ar.recv_dev_va(), d_out_f.address(), 0.5f);
                p_wr_shm->run();
                fast_ar.all_reduce_bf16(elems);
                p_rd_shm->run();

                syn_st.download(d_out_f, 0, h_chk, 0, bytes);
                syn_st.synchronize();
                const float sum_ranks = float(world_size * (world_size + 1)) * 0.5f;
                const uint16_t exp_bf = to_bf16(sum_ranks + 0.5f);
                uint32_t bad = 0;
                uint16_t first_got = 0;
                for (size_t i = 0; i < elems; ++i) {
                    if (h_chk.as<uint16_t>()[i] != exp_bf) {
                        if (bad == 0) first_got = h_chk.as<uint16_t>()[i];
                        ++bad;
                    }
                }
                if (bad > 0) {
                    throw std::runtime_error(std::string("FastAR exactness mismatch on rank ") +
                                             std::to_string(rank) + " (" + fc.name + "): bad=" +
                                             std::to_string(bad) + "/" + std::to_string(elems) +
                                             " got=" + std::to_string(from_bf16(first_got)) +
                                             " exp=" + std::to_string(from_bf16(exp_bf)));
                }

                auto p_hcl_pre  = make_add_va(d_in_f.address(), d_out_f.address(), 0.0f);
                auto p_hcl_post = make_add_va(d_out_f.address(), d_in_f.address(), 0.0f);
                auto p_hcl_agp  = make_add_va(d_ag_f.address(), d_ag_f.address(), 0.0f);

                std::vector<double> v_tpc, v_pdma, v_cpu, v_hcl_ar, v_hcl_ag;
                for (int it = 0; it < cfg.warmup + cfg.iters; ++it) {
                    coord.barrier();
                    double t0 = now_us();
                    for (int l = 0; l < cfg.layers; ++l) {
                        p_wr_shm->run();
                        fast_ar.all_reduce_bf16(elems);
                        p_rd_shm->run();
                    }
                    double dt = now_us() - t0;
                    if (it >= cfg.warmup) v_tpc.push_back(dt);

                    coord.barrier();
                    t0 = now_us();
                    for (int l = 0; l < cfg.layers; ++l) {
                        rt.pdma_d2h_sync(d_in_f.address(), fast_ar.send_host_ptr(), bytes);
                        fast_ar.all_reduce_bf16(elems);
                        rt.pdma_h2d_sync(fast_ar.recv_host_ptr(), d_out_f.address(), bytes);
                    }
                    dt = now_us() - t0;
                    if (it >= cfg.warmup) v_pdma.push_back(dt);

                    coord.barrier();
                    t0 = now_us();
                    for (int l = 0; l < cfg.layers; ++l) {
                        fast_ar.all_reduce_bf16(elems);
                    }
                    dt = now_us() - t0;
                    if (it >= cfg.warmup) v_cpu.push_back(dt);

                    auto run_t2_coll = [&](bool is_ag) {
                        constexpr int kChunk = 10;
                        int inflight = 0;
                        for (int l = 0; l < cfg.layers; ++l) {
                            const bool last = (l + 1 == cfg.layers);
                            const bool cend = (((l + 1) % kChunk) == 0) || last;
                            const uint64_t sq = rt.submit_plan_signal_hcl(*p_hcl_pre);
                            comm.wait_long_so(rt.hcl_out_long_so(), sq);
                            if (is_ag) {
                                comm.all_gather(d_out_f.address(), d_ag_f.address(), elems, hcclBfloat16);
                            } else {
                                comm.all_reduce(d_in_f.address(), d_out_f.address(), elems, hcclBfloat16, hcclSum);
                            }
                            const HclSyncInfo ev = comm.record_long_so();
                            rt.submit_plan_after_hcl(uint32_t(ev.long_so_index), ev.target_value,
                                                     is_ag ? *p_hcl_agp : *p_hcl_post,
                                                     cend, nullptr, !last);
                            if (cend) {
                                ++inflight;
                                if (!last && inflight >= 2) { rt.wait_host_credits(1); --inflight; }
                            }
                        }
                        if (inflight > 0) rt.wait_host_credits(uint64_t(inflight));
                    };

                    coord.barrier();
                    t0 = now_us();
                    run_t2_coll(false);
                    dt = now_us() - t0;
                    if (it >= cfg.warmup) v_hcl_ar.push_back(dt);

                    coord.barrier();
                    t0 = now_us();
                    run_t2_coll(true);
                    dt = now_us() - t0;
                    if (it >= cfg.warmup) v_hcl_ag.push_back(dt);
                }

                coord.board().rank_metrics[rank][0] = percentile(v_tpc, 0.50) / 1000.0;
                coord.board().rank_metrics[rank][1] = percentile(v_pdma, 0.50) / 1000.0;
                coord.board().rank_metrics[rank][2] = percentile(v_cpu, 0.50) / 1000.0;
                coord.board().rank_metrics[rank][3] = percentile(v_hcl_ar, 0.50) / 1000.0;
                coord.board().rank_metrics[rank][4] = percentile(v_hcl_ag, 0.50) / 1000.0;
                coord.barrier();
                if (rank == 0) {
                    double m[5] = {};
                    for (int r = 0; r < world_size; ++r)
                        for (int k = 0; k < 5; ++k)
                            m[k] = std::max(m[k], coord.board().rank_metrics[r][k]);
                    std::printf("%-18s | %8.2f ms | %8.2f ms | %8.2f ms | %8.2f ms | %8.2f ms\n",
                                fc.name, m[0], m[1], m[2], m[3], m[4]);
                }
            }
            if (is_native_t5) {
                comm.unregister_buffer(d_in_f.address());
                comm.unregister_buffer(d_out_f.address());
                comm.unregister_buffer(d_ag_f.address());
            }
        }
    }

    // =========================================================================
    // TEST 4: Engine-Orthogonal Hardware Overlap (Direct MME GEMM || HCL Scale-Up)
    // =========================================================================
    if (world_size > 1 && !cfg.mme_desc_dir.empty() && cfg.run_tier2) {
        const std::string mme_dir = cfg.mme_desc_dir + "/bench_mme_med/mme_debug";
        if (std::filesystem::exists(mme_dir)) {
            const MmeTemplate tmpl = MmeTemplate::load_dir(mme_dir);
            // bench_mme_med: [128, 5120] x [2304, 5120]^T -> [128, 2304] BF16
            DeviceBuffer da(dev, 128ull * 5120 * 2);
            DeviceBuffer db(dev, 2304ull * 5120 * 2);
            DeviceBuffer dc(dev, 128ull * 2304 * 2);
            syn_st.zero(da, 0, da.size());
            syn_st.zero(db, 0, db.size());
            syn_st.zero(dc, 0, dc.size());

            // 480 KB/rank (3.84 MB global for 8 cards) AllGather + ReduceScatter payload.
            const size_t loc_bytes = 480u * 1024u;
            const size_t bf16_elems = loc_bytes / 2;
            DeviceBuffer d_loc_a(dev, loc_bytes);
            DeviceBuffer d_loc_b(dev, loc_bytes);
            DeviceBuffer d_glb_a(dev, loc_bytes * size_t(world_size));
            syn_st.zero(d_loc_a, 0, d_loc_a.size());
            syn_st.zero(d_glb_a, 0, d_glb_a.size());
            syn_st.synchronize();
            const bool is_native_t4 = (comm.backend_kind() == CommBackendKind::Native);
            if (is_native_t4) {
                comm.register_buffer(d_loc_b.address(), d_loc_b.size());
                comm.register_buffer(d_glb_a.address(), d_glb_a.size());
            }

            // Pre & Post tiny TPC plans + Overlap MME plan (2 back-to-back MME GEMMs ≈ 180-250 us to match HCL window).
            auto p_pre = std::make_unique<DirectPlan>(rt);
            auto p_post = std::make_unique<DirectPlan>(rt);
            {
                DirectTpcTensor t1[2] = {
                    {d_loc_a.address(), DType::BF16, 2, {128, 24, 1, 1, 1}, {0, 0, 0, 0, 0}, 0},
                    {d_loc_b.address(), DType::BF16, 2, {128, 24, 1, 1, 1}, {0, 0, 0, 0, 0}, 0},
                };
                const uint32_t srf[1] = {f32_bits(0.0f)};
                p_pre->add_tpc(isa_add, t1, srf, 24, 24);
                p_pre->prepare();
                p_post->add_tpc(isa_add, t1, srf, 24, 24);
                p_post->prepare();
            }
            auto p_mme = std::make_unique<DirectPlan>(rt);
            p_mme->add_mme(tmpl, da.address(), db.address(), dc.address());
            p_mme->add_mme(tmpl, da.address(), db.address(), dc.address());
            p_mme->prepare();

            const int N = cfg.layers;
            auto bench_fn = [&](const auto& fn) {
                std::vector<double> samples;
                for (int it = 0; it < cfg.warmup + cfg.iters; ++it) {
                    coord.barrier();
                    const double t0 = now_us();
                    fn();
                    const double dt = now_us() - t0;
                    if (it >= cfg.warmup) samples.push_back(dt);
                }
                return percentile(samples, 0.50);
            };

            // 4a. MME-only (N layers chained)
            std::vector<DirectPlan*> mme_chain(N, p_mme.get());
            const double us_mme = bench_fn([&]() { (void)rt.run_chain(mme_chain); });

            // 4b. HCL-only (N layers of Pre -> AG+RS -> Post via Tier-2, no MME)
            const double us_hcl = bench_fn([&]() {
                constexpr int kChunk = 10;
                int inflight = 0;
                for (int l = 0; l < N; ++l) {
                    const bool last = (l + 1 == N);
                    const bool cend = (((l + 1) % kChunk) == 0) || last;
                    const uint64_t t1 = rt.submit_plan_signal_hcl(*p_pre);
                    comm.wait_long_so(rt.hcl_out_long_so(), t1);
                    comm.all_gather(d_loc_b.address(), d_glb_a.address(), bf16_elems, hcclBfloat16);
                    comm.reduce_scatter(d_glb_a.address(), d_loc_b.address(), bf16_elems, hcclBfloat16, hcclSum);
                    const HclSyncInfo ev = comm.record_long_so();
                    rt.submit_plan_after_hcl(uint32_t(ev.long_so_index), ev.target_value, *p_post,
                                             cend, nullptr, !last);
                    if (cend) {
                        ++inflight;
                        if (!last && inflight >= 2) { rt.wait_host_credits(1); --inflight; }
                    }
                }
                if (inflight > 0) rt.wait_host_credits(uint64_t(inflight));
            });

            // 4c. Sequential (Pre -> HCL -> MME, no overlap)
            const double us_seq = bench_fn([&]() {
                constexpr int kChunk = 8;
                int inflight = 0;
                for (int l = 0; l < N; ++l) {
                    const bool last = (l + 1 == N);
                    const bool cend = (((l + 1) % kChunk) == 0) || last;
                    const uint64_t t1 = rt.submit_plan_signal_hcl(*p_pre);
                    comm.wait_long_so(rt.hcl_out_long_so(), t1);
                    comm.all_gather(d_loc_b.address(), d_glb_a.address(), bf16_elems, hcclBfloat16);
                    comm.reduce_scatter(d_glb_a.address(), d_loc_b.address(), bf16_elems, hcclBfloat16, hcclSum);
                    const HclSyncInfo ev = comm.record_long_so();
                    rt.submit_plan_after_hcl(uint32_t(ev.long_so_index), ev.target_value, *p_mme,
                                             cend, nullptr, !last);
                    if (cend) {
                        ++inflight;
                        if (!last && inflight >= 2) { rt.wait_host_credits(1); --inflight; }
                    }
                }
                if (inflight > 0) rt.wait_host_credits(uint64_t(inflight));
            });

            // 4d. Overlapped (Pre -> [HCL || MME] -> Post via submit_overlap_then_join_hcl!)
            const double us_ovl = bench_fn([&]() {
                constexpr int kChunk = 8;
                int inflight = 0;
                for (int l = 0; l < N; ++l) {
                    const bool last = (l + 1 == N);
                    const bool cend = (((l + 1) % kChunk) == 0) || last;
                    const uint64_t t1 = rt.submit_plan_signal_hcl(*p_pre, /*also_fence63=*/true);
                    comm.wait_long_so(rt.hcl_out_long_so(), t1);
                    comm.all_gather(d_loc_b.address(), d_glb_a.address(), bf16_elems, hcclBfloat16);
                    comm.reduce_scatter(d_glb_a.address(), d_loc_b.address(), bf16_elems, hcclBfloat16, hcclSum);
                    const HclSyncInfo ev = comm.record_long_so();
                    rt.submit_overlap_then_join_hcl(*p_mme, uint32_t(ev.long_so_index), ev.target_value, *p_post,
                                                    cend, nullptr, !last);
                    if (cend) {
                        ++inflight;
                        if (!last && inflight >= 2) { rt.wait_host_credits(1); --inflight; }
                    }
                }
                if (inflight > 0) rt.wait_host_credits(uint64_t(inflight));
            });

            coord.board().rank_metrics[rank][0] = us_mme;
            coord.board().rank_metrics[rank][1] = us_hcl;
            coord.board().rank_metrics[rank][2] = us_seq;
            coord.board().rank_metrics[rank][3] = us_ovl;
            coord.barrier();
            if (rank == 0) {
                double mme = 0, hcl = 0, seq = 0, ovl = 0;
                for (int r = 0; r < world_size; ++r) {
                    mme = std::max(mme, coord.board().rank_metrics[r][0]);
                    hcl = std::max(hcl, coord.board().rank_metrics[r][1]);
                    seq = std::max(seq, coord.board().rank_metrics[r][2]);
                    ovl = std::max(ovl, coord.board().rank_metrics[r][3]);
                }
                const double ideal = std::max(mme, hcl);
                const double saved = seq - ovl;
                const double hide_pct = 100.0 * saved / std::max(1.0, std::min(mme, hcl));
                std::printf("\n=== Test 4: Hardware MME || HCL Scale-Up Overlap (%d layers, %zu KB/rank AG+RS) ===\n",
                            N, loc_bytes / 1024);
                std::printf("  MME-only   : %7.2f ms (%6.1f us/layer)\n", mme / 1000.0, mme / N);
                std::printf("  HCL-only   : %7.2f ms (%6.1f us/layer)\n", hcl / 1000.0, hcl / N);
                std::printf("  Sequential : %7.2f ms (%6.1f us/layer)\n", seq / 1000.0, seq / N);
                std::printf("  Overlapped : %7.2f ms (%6.1f us/layer)  [ideal max(MME,HCL) = %.2f ms]\n",
                            ovl / 1000.0, ovl / N, ideal / 1000.0);
                std::printf("  Hidden time: %7.2f ms (%.1f%% of min(MME, HCL) hidden via engine orthogonality!)\n",
                            saved / 1000.0, hide_pct);
            }
            if (is_native_t4) {
                comm.unregister_buffer(d_loc_b.address());
                comm.unregister_buffer(d_glb_a.address());
            }
        } else if (rank == 0) {
            std::printf("\n[SKIP] Test 4: MME descriptors not found at %s (run g2m_direct_tool capture first)\n",
                        mme_dir.c_str());
        }
    }

    // =========================================================================
    // TEST 6: Phase 6 W3.2 BF16 vs FP32 HCL AllReduce & ReduceScatter Sweep
    // =========================================================================
    if (world_size > 1 && cfg.run_tier2) {
        struct Fp32Case {
            const char* name;
            size_t elems;     // per-rank elements (for RS: recv_count; for AR: total count)
            bool is_rs;       // false => AllReduce, true => ReduceScatter
        };
        // Exact DSV4.1f 8-card EP8 MoE payloads (H = 5120):
        //   T=1 (Oracle/C1 decode): 5,120 elems (10 KB BF16 / 20 KB FP32)
        //   T=6 (C1 DSpark verify): 30,720 elems (60 KB BF16 / 120 KB FP32)
        //   T=48/r (C64 B8 K6 RS):  245,760 elems/rank (480 KB BF16 / 960 KB FP32)
        //   T=96/r (C128 B16 K6 RS): 491,520 elems/rank (960 KB BF16 / 1.92 MB FP32)
        //   T=128/r (PF128 SP8 RS): 655,360 elems/rank (1.28 MB BF16 / 2.56 MB FP32)
        const std::vector<Fp32Case> f32_cases = {
            {"T1_AR_5K",      1u * 5120u,   false},
            {"T6_AR_30K",     6u * 5120u,   false},
            {"C64_RS_48t/r",  48u * 5120u,  true},
            {"C128_RS_96t/r", 96u * 5120u,  true},
            {"PF128_RS_128t", 128u * 5120u, true},
        };
        const size_t max_loc_f32 = 128u * 5120u * 4u;
        const size_t max_glb_f32 = max_loc_f32 * size_t(world_size);
        DeviceBuffer d_loc_f(dev, max_loc_f32);
        DeviceBuffer d_glb_f(dev, max_glb_f32);
        DeviceBuffer d_out_f(dev, max_loc_f32);
        syn_st.zero(d_loc_f, 0, d_loc_f.size());
        syn_st.zero(d_glb_f, 0, d_glb_f.size());
        syn_st.zero(d_out_f, 0, d_out_f.size());
        syn_st.synchronize();
        const bool is_native_t6 = (comm.backend_kind() == CommBackendKind::Native);
        if (is_native_t6) {
            comm.register_buffer(d_loc_f.address(), d_loc_f.size());
            comm.register_buffer(d_glb_f.address(), d_glb_f.size());
            comm.register_buffer(d_out_f.address(), d_out_f.size());
        }

        auto p_f_pre = std::make_unique<DirectPlan>(rt);
        auto p_f_post = std::make_unique<DirectPlan>(rt);
        {
            DirectTpcTensor t_a[2] = {
                {d_loc_f.address(), DType::BF16, 2, {128, 24, 1, 1, 1}, {0, 0, 0, 0, 0}, 0},
                {d_out_f.address(), DType::BF16, 2, {128, 24, 1, 1, 1}, {0, 0, 0, 0, 0}, 0},
            };
            const uint32_t srf[1] = {f32_bits(0.0f)};
            p_f_pre->add_tpc(isa_add, t_a, srf, 24, 24);
            p_f_pre->prepare();
            p_f_post->add_tpc(isa_add, t_a, srf, 24, 24);
            p_f_post->prepare();
        }

        if (rank == 0) {
            std::printf("\n=== Test 6: Phase 6 W3.2 BF16 vs FP32 HCL (%d layers, world=%d, Tier-2 HW-chain) ===\n",
                        cfg.layers, world_size);
            std::printf("%-16s | %11s | %11s | %11s | %10s\n",
                        "Payload", "BF16 (ms)", "FP32 (ms)", "Delta (ms)", "Ratio");
            std::printf("-----------------+-------------+-------------+-------------+-----------\n");
        }
        for (const auto& fc : f32_cases) {
            auto run_dt = [&](hcclDataType_t dt) -> double {
                std::vector<double> samples;
                for (int it = 0; it < cfg.warmup + cfg.iters; ++it) {
                    coord.barrier();
                    const double t0 = now_us();
                    constexpr int kChunk = 10;
                    int inflight = 0;
                    for (int l = 0; l < cfg.layers; ++l) {
                        const bool last = (l + 1 == cfg.layers);
                        const bool cend = (((l + 1) % kChunk) == 0) || last;
                        const uint64_t sq = rt.submit_plan_signal_hcl(*p_f_pre);
                        comm.wait_long_so(rt.hcl_out_long_so(), sq);
                        if (fc.is_rs) {
                            comm.reduce_scatter(d_glb_f.address(), d_out_f.address(), fc.elems, dt, hcclSum);
                        } else {
                            comm.all_reduce(d_loc_f.address(), d_out_f.address(), fc.elems, dt, hcclSum);
                        }
                        const HclSyncInfo ev = comm.record_long_so();
                        rt.submit_plan_after_hcl(uint32_t(ev.long_so_index), ev.target_value, *p_f_post,
                                                 cend, nullptr, !last);
                        if (cend) {
                            ++inflight;
                            if (!last && inflight >= 2) { rt.wait_host_credits(1); --inflight; }
                        }
                    }
                    if (inflight > 0) rt.wait_host_credits(uint64_t(inflight));
                    const double dt_us = now_us() - t0;
                    if (it >= cfg.warmup) samples.push_back(dt_us);
                }
                return percentile(samples, 0.50) / 1000.0;
            };
            const double bf16_ms = run_dt(hcclBfloat16);
            double fp32_ms = -1.0;
            bool fp32_ok = true;
            try {
                fp32_ms = run_dt(hcclFloat32);
            } catch (const std::exception& e) {
                fp32_ok = false;
                if (rank == 0) {
                    std::fprintf(stderr, "[Test 6] %s FP32 unavailable: %s\n", fc.name, e.what());
                }
            }
            const bool all_fp32_ok = coord.all_ranks_and(rank, fp32_ok);
            coord.board().rank_metrics[rank][0] = bf16_ms;
            coord.board().rank_metrics[rank][1] = all_fp32_ok ? fp32_ms : -1.0;
            coord.barrier();
            if (rank == 0) {
                double mb = 0.0, mf = 0.0;
                for (int r = 0; r < world_size; ++r) {
                    mb = std::max(mb, coord.board().rank_metrics[r][0]);
                    if (all_fp32_ok) mf = std::max(mf, coord.board().rank_metrics[r][1]);
                }
                if (all_fp32_ok) {
                    std::printf("%-16s | %8.3f ms | %8.3f ms | %+8.3f ms | %8.2fx\n",
                                fc.name, mb, mf, mf - mb, (mb > 0.0) ? (mf / mb) : 0.0);
                } else {
                    std::printf("%-16s | %8.3f ms |         N/A |         N/A |       N/A\n",
                                fc.name, mb);
                }
            }
        }
        if (is_native_t6) {
            comm.unregister_buffer(d_loc_f.address());
            comm.unregister_buffer(d_glb_f.address());
            comm.unregister_buffer(d_out_f.address());
        }
    }

    coord.barrier();
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    BenchConfig cfg;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--modules" && i + 1 < argc) cfg.modules = parse_modules(argv[++i]);
        else if (a == "--mme-desc" && i + 1 < argc) cfg.mme_desc_dir = argv[++i];
        else if (a == "--scal-cfg" && i + 1 < argc) cfg.scal_cfg = argv[++i];
        else if (a == "--layers" && i + 1 < argc) cfg.layers = std::atoi(argv[++i]);
        else if (a == "--iters" && i + 1 < argc) cfg.iters = std::atoi(argv[++i]);
        else if (a == "--warmup" && i + 1 < argc) cfg.warmup = std::atoi(argv[++i]);
        else if (a == "--tier" && i + 1 < argc) {
            const std::string t = argv[++i];
            cfg.run_tier1 = (t == "1" || t == "both");
            cfg.run_tier2 = (t == "2" || t == "both");
        } else if (a == "--comm-backend") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "FATAL: --comm-backend requires hcl|native|native-arc|native-host\n");
                return 2;
            }
            std::string v = argv[++i];
            for (char& c : v) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (v != "hcl" && v != "native" && v != "native-arc" && v != "native-host") {
                std::fprintf(stderr, "FATAL: invalid --comm-backend '%s' (expected hcl|native|native-arc|native-host)\n", v.c_str());
                return 2;
            }
            cfg.comm_opts.backend = (v == "hcl") ? CommBackendKind::Hcl : CommBackendKind::Native;
            cfg.comm_opts.native_transport = resolve_native_transport_kind(v);
        } else if (a == "--allow-all-modules") {
            cfg.allow_all_modules = true;
        } else if (a == "-h" || a == "--help") {
            std::printf("Usage: %s [--modules 0,1,2,3] [--tier 1|2|both] [--mme-desc DIR] [--layers 40] [--iters 15] [--comm-backend hcl|native] [--allow-all-modules]\n",
                        argv[0]);
            return 0;
        }
    }

    try {
        validate_bench_modules(cfg);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        return 2;
    }

    const std::string shm_name = "/g2m_bench_" + std::to_string(getpid());
    try {
        return run_multi_rank(cfg.modules, shm_name, [&](int rank, int world_size, int module_id, const std::string& shm) {
            return run_worker(cfg, rank, world_size, module_id, shm);
        });
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
}
