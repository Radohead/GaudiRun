// Multi-card (8-card DP8xEP8 / 4-card DP4xEP4) DeepSeek-V4.1-Flash End-to-End Validation & Benchmark Harness.
//   1. Verifies exact per-layer & final-logit accuracy against /dev/shm/g2m/oracle_raw/ (Golden Oracle)
//   2. Verifies greedy token generation on "The capital of France is" + 4 decode steps
//   3. Benchmarks pure C1 8-card Direct decode latency (ms/step & tok/s) using zero-rebuild DirectPlans + Tier-2 HCL
#include "g2m/direct_mme.hpp"
#include "g2m/dsv41_engine.hpp"
#include "g2m/ep_comm.hpp"
#include "g2m/graph.hpp"
#include "g2m/runtime.hpp"
#include "g2m/serving_frontend.hpp"
#include "g2m/shm_coord.hpp"
#include "g2m/tokenizer.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

using namespace g2m;

namespace {

std::vector<int> parse_modules_csv(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(std::stoi(tok));
    }
    return out;
}

// G2-BUG-57: strict base-10 CLI integer parser (rejects empty, signed, whitespace, trailing
// garbage and overflow) so --sram-code-pool-kb is validated BEFORE forking worker processes.
bool parse_pure_int_cli(const char* s, int& out) {
    if (!s || *s == '\0') return false;
    for (const unsigned char* p = reinterpret_cast<const unsigned char*>(s); *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') return false;
    }
    errno = 0;
    char* end = nullptr;
    const long v = std::strtol(s, &end, 10);
    if (errno == ERANGE || end == s || (end && *end != '\0')) return false;
    if (v < std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max()) return false;
    out = static_cast<int>(v);
    return true;
}

template <typename T>
std::vector<T> read_bin(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open " + path);
    const auto sz = size_t(f.tellg());
    f.seekg(0);
    std::vector<T> v(sz / sizeof(T));
    f.read(reinterpret_cast<char*>(v.data()), std::streamsize(sz));
    return v;
}

struct VecStats {
    double cos_sim = 0.0;
    double max_abs = 0.0;
    double rel_l2 = 0.0;
};

VecStats compare_f32(const std::vector<float>& a, const std::vector<float>& b) {
    const size_t n = std::min(a.size(), b.size());
    double dot = 0, na = 0, nb = 0, diff2 = 0, max_a = 0;
    for (size_t i = 0; i < n; ++i) {
        const double x = a[i], y = b[i];
        dot += x * y;
        na += x * x;
        nb += y * y;
        const double d = std::fabs(x - y);
        if (d > max_a) max_a = d;
        diff2 += d * d;
    }
    VecStats st;
    st.cos_sim = (na > 0 && nb > 0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
    st.max_abs = max_a;
    st.rel_l2 = (nb > 0) ? std::sqrt(diff2 / nb) : std::sqrt(diff2);
    return st;
}

struct TestArgs {
    std::vector<int> modules = {0, 1, 2, 3, 4, 5, 6, 7};
    std::string weight_dir = "/dev/shm/g2m/dsv41_ep8";
    std::string ckpt_dir = "/mnt/dsv41/DeepSeek-V4.1-Flash";
    std::string engram_meta = "/dev/shm/g2m/engram_meta.bin";
    std::string mme_desc_dir = "./mme_descs";
    std::string oracle_dir = "/dev/shm/g2m/oracle_raw";
    std::string scal_cfg;
    std::string comm_backend = "hcl";  // --comm-backend auto|hcl|native|native-arc|native-host (default hcl; native opt-in)
    std::string dfly2_dir;
    int dfly2_topk = 3;
    int max_seq_len = 4096;
    int max_slots = 0;  // 0 = auto (16 on 4-card <=16K ctx, else 8)
    int tp_size = 0;    // 0 = auto (4 on 4-card, 1 on 8-card; pass 4 on 8-card for DP2xTP4xEP8)
    int bench_steps = 32;
    int warmup_steps = 4;
    bool check_layers = true;
    bool kv_quant_sim = true;
    bool profile_c1 = false;
    bool bench_dp = false;
    bool bench_dspark = false;
    bool chat_template = false;
    bool bench_long_ctx = false;
    bool bench_eat = false;
    bool bench_eat_dspark = false;
    bool bench_eat_lc512k = false;
    bool bench_eat_lc512k_dspark = false;
    bool bench_prefill = false;
    std::string kv_trace_path;  // Phase 4A W0.2 diagnostic CLI (--kv-trace PATH, default OFF)
    int host_kv_hbm_rows = 0;   // Phase 4A W2 diagnostic CLI (--host-kv-hbm-rows N, 0 -> default 4096)
    int kv_paged = -1;          // Phase 4A W3 diagnostic CLI (--kv-paged 0|1, -1 = auto)
    bool test_w3_paged = false; // Phase 4A W3 real-silicon gate: kv_move_slot + C1 Tree 8192 boundary + page leak check
    bool test_w3_kc2 = false;   // Phase 4A W3 KC-1/KC-2 direct silicon benchmark: 120K C1 & C16 3x+2sigma (+ 1M KC-1 capacity)
    bool bench_topic2a = false; // Phase 6 W2.1 Topic 2A Apple-to-Apple Unshared vs CoW-Shared 64K/128K parity + speedup
    bool bench_host_remap = false; // Phase 6 W3.1 Host KV Offload 5-stage remap + steady dual-track benchmark (n=3 +-2sigma)
    bool hcl_fp32 = false;         // Phase 6 W3.2 opt-in CLI (--hcl-fp32): legacy alias for --comm-rs-fp32 1
    int comm_rs_fp32 = -1;         // Wave 3A CLI (--comm-rs-fp32 0|1): orthogonal FP32 MoE RS/AR (-1 = inherit hcl_fp32)
    int pf_tbo = 0;                // Wave 3B-P2 opt-in CLI (--pf-tbo 0|1): 8c Fence 59 2x1024 half-layer TBO (default 0)
    int tbo_debug_stop_layer = -1; // Lane B18 bisect hook (--tbo-debug-stop-layer L; default -1 = off)
    bool pf_tbo_test_allow_4c = false; // Strictly test-only 4c DP4xEP4 TBO reproducer (--tbo-test-allow-4c)
    bool skip_oracle = false;          // Opt-in (--skip-oracle): skip Step-1 oracle_raw decode for standalone --bench-prefill
    bool profile_device_tick = false;  // Phase 8 W0.1 opt-in CLI (--profile-device-tick): 50 MHz zero-fence HW Gantt capture
    bool profile_tick_baseline = false; // Phase 8 W0.1 unprofiled baseline on exact same trace for overhead audit
    std::string profile_tick_out = "/tmp/phase8_w0/tick";
    std::string profile_tick_mode = "c1";  // "c1" or "c2"
    int profile_tick_pos = 4096;
    int profile_tick_k = 0;              // Post-9 P10-B2 CLI (--profile-tick-k 1|2|3|4|6 or CSV list, 0=default)
    std::string profile_tick_k_list;     // Optional comma-separated K sweep in a single model load
    bool test_gen_tree = false;          // Phase 8 W1.2 arbitrary-tree bit-exactness gate (BIT_EXACT_PASS)
    bool test_batch_tree_parity = false; // Phase 9C W9C-4A multi-stream 0Tr-FGCB-Tree (B=4/8) bit-exactness gate
    bool test_dyn_k_parity = false;      // Post-9 P10-B2 physical dynamic-K shrinking silicon parity gate
    bool test_b32_dp = false;            // Wave 3A P0-7 DP4/DP8 chunked 2x16 B=32 draft + folded K=3 verify parity gate
    int gen_tree_pos = 0;                // Optional single position override (0 = run {248, 541[, 8190][, 122880]})
    bool c1_exact_moe = false;           // Diagnostic CLI (--c1-exact-moe): force exact MoE path on 4c for bit-exact isolation
    std::string bias_vl_path;            // Phase 9A opt-in CLI (--bias-vl PATH): 60 KiB [40,384] F32 VL router bias
    std::string vl_golden_dir;           // Phase 9A-M1 Golden Logits parity gate (--vl-golden-dir DIR)
    int ep8_dyn_replicas = -1;           // Phase 9C-3 CLI (--ep8-dyn-replicas -1/0/4/8): -1=auto on 8c Track B
    bool eplb_trickle = false;           // Opt-in CLI (--eplb-trickle 0|1, default 0): E7b Mode S1 micro-drip P2P
    int pf_hilo_mask = 15;               // Track S CLI (--pf-hilo-mask 0..63): prefill selective HiLo bitmask (auto 63 on 8c DP8xEP8)
    bool pf_hilo_mask_set = false;
    bool pf_w2_1pass = false;            // Track S CLI (--pf-w2-1pass 0|1): prefill MoE W2 1-pass FP8
    int pf_attn_fp8 = 2;                 // W2b V1-1 CLI (--pf-attn-fp8 0|1|2): 0=BF16, 1=QK FP8+PV BF16, 2=QK+PV FP8 W=32 (default)
    int sram_code_pool_kb = 0;           // G2-BUG-57 CLI (--sram-code-pool-kb 0..2560): SRAM TPC code pool KiB
    int moe_fp8_143 = -1;                // G2-BUG-57 CLI (--moe-fp8-143 auto|0|1): -1=auto, 0=FP8_152, 1=FP8_143+w2_hilo
    bool route3b = false;                // G2-BUG-57 CLI (--route3b 0|1): W7.5 Route 3B F32 bmax128 + L20 tau_2047 pruning
    bool route3b_l20_only = true;        // Wave 1.5 CLI (--route3b-l20-only 0|1): restrict Route 3B bmax128 tail writes to L20
    bool route1c = false;                // W7.5 Route 1C CLI (--route1c 0|1): persistent FP8_143+F32 k_scale (132 B/row) indexer
    bool pf_idx_fp8 = false;             // G2-BUG-57 CLI (--pf-idx-fp8 0|1): W7.5-PF FP8_152 Dual-SQZ prefill indexer
    bool pf_att_sp_dedup = true;         // Wave 1.5 R1-1 CLI (--pf-att-sp-dedup 0|1): 4c pf_att_sp zero-drain subplan dedup
    bool dsv41_mme_merge = true;         // Wave 1.5 R1-2 CLI (--dsv41-mme-merge 0|1): safe static DSV4.1 DirectPlan MME merge
    bool dyn_ovf_batch = true;           // Wave 1.5 R1-3 CLI (--dyn-ovf-batch 0|1): W2HiLo cap256 + batched overflow + LPT A/B
    bool mme_splitk = false;             // Wave 1.5 R1-3 opt-in CLI (--mme-splitk 0|1): deterministic 2-slot FP32 fused Split-K (default 0 per 4c E2E & B6/B12 gate)
    bool moe_w2_wht64 = false;           // Wave 2A R1-4 CLI (--moe-w2-wht64 0|1)
    bool moe_w2_wht64_set = false;
    bool moe_w2_wht32 = false;           // Wave 3A CLI (--moe-w2-wht32 0|1)
    std::string moe_w2_wht64_scope = "hbm";
    bool moe_w2_wht64_scope_set = false;
    std::string moe_w2_wht64_hilo_keep;
    bool moe_w2_wht64_hilo_keep_set = false;
    bool pf_idx_zero_survivor = true;    // Wave 2A R1-6 CLI (--pf-idx-zero-survivor 0|1)
    std::string dense_hilo_layers;       // Wave 2A R1-5 CLI (--dense-hilo-layers spec)
    std::string sq_calib_path;           // Wave 2A R1-5 CLI (--sq-calib path)
    bool epilogue_f8_fuse = false;       // Wave 2A R1-5 CLI (--epilogue-f8-fuse 0|1)
    bool rdec_surplus = true;            // Wave 4A CLI (--rdec-surplus 0|1)
    bool c1_attn_short_4k = true;        // Wave 4A CLI (--c1-attn-short-4k 0|1)
    bool engram_l1_prelaunch = true;     // Wave 4A CLI (--engram-l1-prelaunch 0|1)
    bool draft_tp_moe = false;           // Wave 4A CLI (--draft-tp-moe 0|1)
    std::string probe_act_sensitivity_out; // Wave 1.5 CLI (--probe-act-sensitivity PATH): dump 40L activation sensitivity JSON
    std::string dump_chan_amax_out;      // Wave 2A CLI (--dump-chan-amax PATH): dump per-layer per-op chan_amax[K] JSON for SmoothQuant
    std::string engram_pack_path;
    double engram_cache_gb = 0.0;
    bool engram_cache_share = true;
    std::string engram_io_engine = "auto";
    std::string engram_direct_io = "auto";
    int engram_io_qd = 0;
};

int run_worker(const TestArgs& args, int rank, int world_size, int module_id, const std::string& shm_name) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (!DirectRuntime::ensure_scal_config(args.scal_cfg))
        throw std::runtime_error("scal-g2m.json not found");

    const CommBackendKind comm_kind =
        resolve_comm_backend_is_native(args.comm_backend, world_size, CommAutoModel::Dsv41, args.tp_size)
            ? CommBackendKind::Native
            : CommBackendKind::Hcl;
    const bool init_hccl = (world_size <= 1) || (comm_kind != CommBackendKind::Native);
    const CommOptions comm_opts = make_comm_options(
        comm_kind, args.modules, resolve_native_transport_kind(args.comm_backend));
    ShmCoord coord(shm_name, world_size, /*owner=*/false);
    Device dev(module_id, init_hccl);
    Stream syn_st(dev);
    run_direct_anchor(dev, syn_st);

    DirectRuntime rt(dev, uint64_t(args.sram_code_pool_kb) * 1024ull);
    std::unique_ptr<EpCommunicator> comm, tp_comm, dp_comm;
    if (world_size > 1) {
        comm = std::make_unique<EpCommunicator>(dev, coord, rank, world_size, /*requested_tier=*/2,
                                                /*group_id=*/-1, comm_opts);
    }
    coord.barrier();
    if (world_size == 8 && args.tp_size == 4) {
        tp_comm = std::make_unique<EpCommunicator>(
            dev, coord, rank % 4, 4, /*requested_tier=*/2, /*group_id=*/rank / 4, comm_opts);
        coord.barrier();
        dp_comm = std::make_unique<EpCommunicator>(
            dev, coord, rank / 4, 2, /*requested_tier=*/2, /*group_id=*/rank % 4, comm_opts);
        coord.barrier();
    }

    Dsv41Config cfg;
    cfg.weight_dir = args.weight_dir;
    cfg.ckpt_dir = args.ckpt_dir;
    cfg.engram_meta_path = args.engram_meta;
    cfg.engram_pack_path = args.engram_pack_path;
    cfg.engram_cache_gb = args.engram_cache_gb;
    cfg.engram_cache_share = args.engram_cache_share;
    cfg.engram_io_engine = args.engram_io_engine;
    cfg.engram_direct_io = args.engram_direct_io;
    cfg.engram_io_qd = args.engram_io_qd;
    cfg.mme_desc_dir = args.mme_desc_dir;
    cfg.world_size = world_size;
    cfg.rank = rank;
    cfg.tp_size = args.tp_size;
    cfg.kv_quant_sim = args.kv_quant_sim;
    cfg.dfly2_dir = args.dfly2_dir;
    cfg.dfly2_top_k = args.dfly2_topk;
    cfg.kv_trace_path = args.kv_trace_path;
    cfg.host_kv_hbm_rows = args.host_kv_hbm_rows;
    cfg.kv_paged = args.kv_paged;
    cfg.hcl_fp32 = args.hcl_fp32;
    cfg.comm_rs_fp32 = args.comm_rs_fp32;
    cfg.pf_tbo = args.pf_tbo;
    cfg.tbo_debug_stop_layer = args.tbo_debug_stop_layer;
    cfg.pf_tbo_test_allow_4c = args.pf_tbo_test_allow_4c;
    cfg.profile_device_tick = args.profile_device_tick;
    cfg.c1_exact_moe = args.c1_exact_moe;
    cfg.bias_vl_path = args.bias_vl_path;
    cfg.ep8_dyn_replicas = args.ep8_dyn_replicas;
    cfg.eplb_trickle = args.eplb_trickle;
    cfg.pf_hilo_mask = args.pf_hilo_mask;
    cfg.pf_hilo_mask_set = args.pf_hilo_mask_set;
    cfg.pf_w2_1pass = args.pf_w2_1pass;
    cfg.pf_attn_fp8 = args.pf_attn_fp8;
    cfg.moe_fp8_143 = args.moe_fp8_143;
    cfg.route3b = args.route3b;
    cfg.route3b_l20_only = args.route3b_l20_only;
    cfg.route1c = args.route1c;
    cfg.pf_idx_fp8 = args.pf_idx_fp8;
    cfg.pf_att_sp_dedup = args.pf_att_sp_dedup;
    cfg.dsv41_mme_merge = args.dsv41_mme_merge;
    cfg.dyn_ovf_batch = args.dyn_ovf_batch;
    cfg.mme_splitk = args.mme_splitk;
    cfg.moe_w2_wht64 = args.moe_w2_wht64;
    cfg.moe_w2_wht64_set = args.moe_w2_wht64_set;
    cfg.moe_w2_wht32 = args.moe_w2_wht32;
    cfg.moe_w2_wht64_scope = args.moe_w2_wht64_scope;
    cfg.moe_w2_wht64_scope_set = args.moe_w2_wht64_scope_set;
    cfg.moe_w2_wht64_hilo_keep = args.moe_w2_wht64_hilo_keep;
    cfg.moe_w2_wht64_hilo_keep_set = args.moe_w2_wht64_hilo_keep_set;
    cfg.pf_idx_zero_survivor = args.pf_idx_zero_survivor;
    cfg.dense_hilo_layers = args.dense_hilo_layers;
    cfg.sq_calib_path = args.sq_calib_path;
    cfg.epilogue_f8_fuse = args.epilogue_f8_fuse;
    cfg.rdec_surplus = args.rdec_surplus;
    cfg.c1_attn_short_4k = args.c1_attn_short_4k;
    cfg.engram_l1_prelaunch = args.engram_l1_prelaunch;
    cfg.draft_tp_moe = args.draft_tp_moe;
    cfg.max_seq_len = args.max_seq_len;
    if (args.max_slots > 0) {
        cfg.max_slots = args.max_slots;
    } else if (world_size == 4 && cfg.max_seq_len <= 16384 && !args.bench_eat && !args.bench_eat_dspark) {
        cfg.max_slots = 16;
    }
    if ((args.bench_eat || args.bench_eat_dspark) && cfg.max_seq_len < 131072) {
        cfg.max_seq_len = 131072;
    }
    if (args.bench_prefill && args.max_slots == 0 && cfg.max_seq_len >= 65536) {
        cfg.max_slots = 1;
    }
    if (args.bench_eat_lc512k || args.bench_eat_lc512k_dspark) {
        if (cfg.max_seq_len < 524416) cfg.max_seq_len = 524416;  // 512K + 128 guard
        cfg.max_slots = 1;  // 1 local slot/card serves both C1 (replicated) and C8 (DP8xEP8 B_local=1)
    }

    Dsv41Engine engine(cfg, dev, syn_st, rt, comm.get(), tp_comm.get(), dp_comm.get());
    if (rank == 0) {
        const auto em = engine.effective_manifest();
        std::printf("[g2m_dsv41_test] startup: sram_code_pool_kb=%d kv_quant_sim=%d dp_mme_idx_enabled=%d pf_hilo=%d comm_rs_fp32=%d pf_tbo=%d moe_f8_143=%d coll=%s route3b=%d route3b_l20=%d route1c=%d pf_idx_fp8=%d pf_sp_dedup=%d mme_merge=%d dyn_ovf_b=%d splitk=%d wht_rot=%d wht64=%d(%s,%s,%d/40) wht32=%d(%s,%d/40) zsurv=%d epifuse=%d eplb_trickle=%d rdec=%d(surplus=%d,applied=%d,smir=%d,unbound=%d) c1_r3b=%d c1_short4k=%d(act=%d) eng_pre=%d draft_tp_moe=%d(f=%d,%s)\n",
                    args.sram_code_pool_kb, args.kv_quant_sim ? 1 : 0,
                    em.dp_mme_idx_enabled ? 1 : 0, em.pf_hilo_mask, em.comm_rs_fp32 ? 1 : 0,
                    em.pf_tbo ? 1 : 0, em.use_moe_fp8_143 ? 1 : 0, em.collective_dtype.c_str(),
                    em.route3b ? 1 : 0, em.route3b_l20_only ? 1 : 0,
                    em.route1c ? 1 : 0, em.pf_idx_fp8 ? 1 : 0, em.pf_att_sp_dedup ? 1 : 0,
                    em.dsv41_mme_merge ? 1 : 0, em.dyn_ovf_batch ? 1 : 0, em.mme_splitk ? 1 : 0,
                    em.moe_w2_wht_rot,
                    em.moe_w2_wht64 ? 1 : 0, em.moe_w2_wht64_scope.c_str(),
                    em.layer_wht64_mask_hex.c_str(), em.wht64_layer_count,
                    em.moe_w2_wht32 ? 1 : 0, em.layer_wht_mask_hex.c_str(), em.moe_w2_wht32_layers,
                    em.pf_idx_zero_survivor ? 1 : 0, em.epilogue_f8_fuse ? 1 : 0,
                    em.eplb_trickle ? 1 : 0, em.host_kv_hbm_rows, em.rdec_surplus ? 1 : 0,
                    em.rdec_surplus_applied ? 1 : 0, em.stream_idx_mirror ? 1 : 0,
                    em.stream_mir_unbound ? 1 : 0, em.c1_route3b ? 1 : 0,
                    em.c1_attn_short_4k ? 1 : 0, em.c1_attn_short_4k_active ? 1 : 0,
                    em.engram_l1_prelaunch ? 1 : 0, em.draft_tp_moe ? 1 : 0, em.draft_tp_moe_f_loc,
                    em.draft_tp_moe_reason.c_str());
        std::fflush(stdout);
    }
    const bool tp4 = engine.tp4_dense_enabled();
    const bool single_dp = (engine.dp_groups() == 1);
    const bool is_dp2 = engine.is_dp2_tp4();
    const bool in_g0 = (engine.dp_rank() == 0);
    const bool copy_lg = in_g0 && (tp4 || (rank == 0));
    auto sync_c1_tok = [&](int32_t& tok) {
        if (!is_dp2) return;
        if (rank == 0) coord.board().bcast_i32[0] = tok;
        coord.barrier();
        tok = coord.board().bcast_i32[0];
        coord.barrier();
    };
    auto sync_c1_g1_engram = [&](int pos_cur) {
        if (!is_dp2) return;
        if (rank == 0) {
            int32_t p3[3]{-1, -1, -1};
            engine.get_engram_prev3(0, pos_cur, p3);
            for (int k = 0; k < 3; ++k) coord.board().bcast_i32[16 + k] = p3[k];
        }
        coord.barrier();
        if (!in_g0) {
            int32_t p3[3]{coord.board().bcast_i32[16], coord.board().bcast_i32[17], coord.board().bcast_i32[18]};
            engine.set_c1_g1_engram_prev(pos_cur, p3);
        }
        coord.barrier();
    };
    auto sync_c1_verify_in = [&](int32_t toks6[6], bool& is_tr) {
        if (!is_dp2) return;
        if (rank == 0) {
            for (int k = 0; k < 6; ++k) coord.board().bcast_i32[k] = toks6[k];
            coord.board().bcast_i32[6] = is_tr ? 1 : 0;
        }
        coord.barrier();
        for (int k = 0; k < 6; ++k) toks6[k] = coord.board().bcast_i32[k];
        is_tr = (coord.board().bcast_i32[6] != 0);
        coord.barrier();
    };
    auto sync_c1_commit = [&](int& n_emit, int& branch, int32_t& next_anchor) {
        if (!is_dp2) return;
        if (rank == 0) {
            coord.board().bcast_i32[0] = n_emit;
            coord.board().bcast_i32[1] = branch;
            coord.board().bcast_i32[2] = next_anchor;
        }
        coord.barrier();
        n_emit = coord.board().bcast_i32[0];
        branch = coord.board().bcast_i32[1];
        next_anchor = coord.board().bcast_i32[2];
        coord.barrier();
    };
    coord.barrier();

    // ---- Phase 9A-M1: Official 3-Case VL Golden Logits Parity Gate (--vl-golden-dir) ----
    if (!args.vl_golden_dir.empty()) {
        auto read_vec_i32 = [&](const std::string& p) {
            std::ifstream f(p, std::ios::binary | std::ios::ate);
            if (!f.is_open()) throw std::runtime_error("vl-golden: cannot open " + p);
            const size_t sz = size_t(f.tellg());
            f.seekg(0);
            std::vector<int32_t> v(sz / sizeof(int32_t));
            f.read(reinterpret_cast<char*>(v.data()), std::streamsize(sz));
            return v;
        };
        auto read_vec_u16 = [&](const std::string& p) {
            std::ifstream f(p, std::ios::binary | std::ios::ate);
            if (!f.is_open()) throw std::runtime_error("vl-golden: cannot open " + p);
            const size_t sz = size_t(f.tellg());
            f.seekg(0);
            std::vector<uint16_t> v(sz / sizeof(uint16_t));
            f.read(reinterpret_cast<char*>(v.data()), std::streamsize(sz));
            return v;
        };
        auto read_vec_f32 = [&](const std::string& p) {
            std::ifstream f(p, std::ios::binary | std::ios::ate);
            if (!f.is_open()) throw std::runtime_error("vl-golden: cannot open " + p);
            const size_t sz = size_t(f.tellg());
            f.seekg(0);
            std::vector<float> v(sz / sizeof(float));
            f.read(reinterpret_cast<char*>(v.data()), std::streamsize(sz));
            return v;
        };
        const char* case_names[3] = {"case1_geom_count", "case2_ocr_digits", "case3_mid_turn"};
        int fails = 0;
        for (const char* cname : case_names) {
            const std::string base = args.vl_golden_dir + "/" + cname;
            const auto prompt_ids = read_vec_i32(base + "_prompt_ids.bin");
            const auto ref_logits = read_vec_f32(base + "_logits.bin");
            const auto vis_bf16 = read_vec_u16(base + "_vision_bf16.bin");
            const std::string fp32_path = base + "_vision_fp32_enc_bf16.bin";
            std::vector<uint16_t> vis_fp32;
            if (std::filesystem::exists(fp32_path)) vis_fp32 = read_vec_u16(fp32_path);

            int img_start = -1, img_len = 0;
            for (int i = 0; i < int(prompt_ids.size()); ++i) {
                if (prompt_ids[size_t(i)] == EngramTable::kImageTokenId) {
                    if (img_start < 0) img_start = i;
                    ++img_len;
                }
            }
            if (img_start < 0 || size_t(img_len) * 5120u != vis_bf16.size()) {
                throw std::runtime_error(std::string("vl-golden: bad image span in ") + cname);
            }
            int32_t ref_argmax = 0;
            float ref_max = ref_logits[0];
            for (int i = 1; i < int(ref_logits.size()); ++i) {
                if (ref_logits[size_t(i)] > ref_max) { ref_max = ref_logits[size_t(i)]; ref_argmax = i; }
            }

            auto eval_span = [&](const char* tag, const std::vector<uint16_t>& span_buf, bool strict_gate) {
                engine.reset();
                std::vector<VlSpan> spans(1);
                spans[0].start_pos = img_start;
                spans[0].n_tokens = img_len;
                spans[0].bf16_data = span_buf.data();
                ScopedVlSpans guard(engine, &spans);
                coord.barrier();
                auto res = engine.prefill(prompt_ids, /*copy_logits=*/copy_lg);
                int32_t next_tok = res.next_token;
                sync_c1_tok(next_tok);
                sync_c1_g1_engram(int(prompt_ids.size()));
                // Also run 1 decode step right across the VL prefill->decode Engram boundary!
                auto dstep = engine.decode_step(next_tok, int(prompt_ids.size()), /*copy_logits=*/false);
                coord.barrier();
                if (rank == 0) {
                    double dot = 0.0, na = 0.0, nb = 0.0, max_abs = 0.0;
                    int32_t got_argmax = 0;
                    float got_max = res.logits[0];
                    for (size_t i = 0; i < ref_logits.size(); ++i) {
                        const double a = double(res.logits[i]);
                        const double b = double(ref_logits[i]);
                        dot += a * b; na += a * a; nb += b * b;
                        max_abs = std::max(max_abs, std::abs(a - b));
                        if (res.logits[i] > got_max) { got_max = res.logits[i]; got_argmax = int32_t(i); }
                    }
                    const double cos = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
                    const bool ok = (cos >= 0.999) && (got_argmax == ref_argmax);
                    std::printf("[VL_GOLDEN][%s][%s] S=%zu img=[%d..%d) cos=%.6f max_abs=%.4f "
                                "argmax=%d (ref=%d, match=%d) next_dec=%d pf=%.2fms -> %s\n",
                                cname, tag, prompt_ids.size(), img_start, img_start + img_len,
                                cos, max_abs, got_argmax, ref_argmax,
                                (got_argmax == ref_argmax) ? 1 : 0, dstep.next_token,
                                res.step_ms, ok ? "PASS" : "FAIL");
                    if (strict_gate && !ok) ++fails;
                }
            };
            eval_span("official_bf16", vis_bf16, /*strict_gate=*/true);
            if (!vis_fp32.empty()) {
                eval_span("avx512_fp32", vis_fp32, /*strict_gate=*/false);
            }
        }
        coord.barrier();
        if (rank == 0) {
            std::printf("[VL_GOLDEN] SUMMARY: %s (fails=%d, bias_vl_loaded=%d)\n",
                        (fails == 0) ? "ALL_PASS" : "FAILED", fails, engine.bias_vl_loaded() ? 1 : 0);
        }
        return (rank == 0 && fails != 0) ? 1 : 0;
    }

    // ---- Wave 1.5: 40-Layer DSV4.1 Real Activation Outlier & Quantization Sensitivity Probe (feeds Wave 2A) ----
    if (!args.probe_act_sensitivity_out.empty()) {
        std::vector<std::vector<int32_t>> samples;
        {
            std::ifstream jf("/dev/shm/g2m/oracle_ppl_bf16_v41.json");
            if (jf) {
                std::string raw((std::istreambuf_iterator<char>(jf)), std::istreambuf_iterator<char>());
                size_t pos = 0;
                while ((pos = raw.find("\"ids\"", pos)) != std::string::npos) {
                    const size_t b = raw.find('[', pos);
                    const size_t e = (b != std::string::npos) ? raw.find(']', b) : std::string::npos;
                    if (b == std::string::npos || e == std::string::npos) break;
                    std::vector<int32_t> ids;
                    const char* s = raw.c_str() + b + 1;
                    const char* endp = raw.c_str() + e;
                    while (s < endp) {
                        while (s < endp && (*s < '0' || *s > '9')) ++s;
                        if (s >= endp) break;
                        char* nxt = nullptr;
                        long v = std::strtol(s, &nxt, 10);
                        if (nxt == s) break;
                        ids.push_back(int32_t(v));
                        s = nxt;
                    }
                    if (!ids.empty()) {
                        if (ids.size() > 2048u) ids.resize(2048u);
                        samples.push_back(std::move(ids));
                    }
                    pos = e + 1;
                    if (samples.size() >= 6u) break;
                }
            }
        }
        if (samples.empty()) {
            Tokenizer tok(args.ckpt_dir + "/tokenizer.json");
            const std::vector<std::string> fallback = {
                "Explain how sparse attention, multi-head latent compression, and mixture-of-experts routing "
                "interact inside modern large language models. Cover memory bandwidth bottlenecks and numerical "
                "stability across 40 transformer layers with BF16 weights and FP8 activations.\n",
                "Write a lock-free SPSC ring buffer in C++20 using std::atomic with acquire-release memory ordering "
                "and prove why no ABA hazard occurs under bounded capacity.\n",
            };
            for (const auto& txt : fallback) {
                std::vector<int32_t> ids = {tok.bos_id()};
                auto enc = tok.encode(txt, false);
                ids.insert(ids.end(), enc.begin(), enc.end());
                if (ids.size() > 256u) ids.resize(256u);
                samples.push_back(std::move(ids));
            }
        }
        Dsv41StepDebug probe_dbg;
        probe_dbg.enabled = true;
        probe_dbg.capture_act_stats = true;
        probe_dbg.layers.clear();
        size_t total_tokens = 0;
        for (size_t si = 0; si < samples.size(); ++si) {
            engine.reset_slot(0);
            engine.prefill(samples[si], /*copy_logits=*/false, &probe_dbg);
            total_tokens += samples[si].size();
            coord.barrier();
        }
        int reconcile_fails = 0;
        if (rank == 0) {
            static const char* kOps[6] = {"wqkv", "wq_b", "wo_a", "wo_b", "sh13", "moe_w2"};
            struct LayerRank {
                int layer = 0;
                double max_fp8_rel_l2 = 0.0;
                double moe_w2_rel_l2 = 0.0;
                double max_chan_ratio = 0.0;
                double max_kurtosis = 0.0;
                double score = 0.0;
            };
            std::vector<LayerRank> ranks(40);
            std::ofstream ofs(args.probe_act_sensitivity_out);
            if (!ofs) throw std::runtime_error("cannot open --probe-act-sensitivity output: " + args.probe_act_sensitivity_out);
            ofs << std::fixed << std::setprecision(6);
            ofs << "{\n";
            ofs << "  \"model\": \"DeepSeek-V4.1-Flash\",\n";
            ofs << "  \"n_samples\": " << samples.size() << ",\n";
            ofs << "  \"total_tokens\": " << total_tokens << ",\n";
            ofs << "  \"layers\": [\n";
            std::printf("\n[ACT_PROBE] 40-Layer Activation Sensitivity Summary (samples=%zu, tokens=%zu):\n",
                        samples.size(), total_tokens);
            std::printf("  L  | wqkv_relL2  wq_b_relL2  wo_a_relL2  wo_b_relL2  sh13_relL2  moeW2_relL2 | max_ch_rat  max_kurt\n");
            for (int l = 0; l < 40; ++l) {
                ranks[size_t(l)].layer = l;
                ofs << "    {\"layer\": " << l << ", \"ops\": {\n";
                double op_rl2[6] = {0, 0, 0, 0, 0, 0};
                for (int oi = 0; oi < 6; ++oi) {
                    const std::string key = "l" + std::to_string(l) + "." + kOps[oi];
                    auto it = probe_dbg.act_stats.find(key);
                    double g_amax = 0.0, ch_max = 0.0, ch_p99 = 0.0, ch_med = 0.0, ch_ratio = 0.0;
                    double row_rat_mean = 0.0, row_rat_max = 0.0, kurt = 0.0, fp8_rl2 = 0.0;
                    uint64_t n_rows = 0, n_elems = 0;
                    if (it != probe_dbg.act_stats.end() && it->second.n_elems > 0) {
                        const auto& st = it->second;
                        g_amax = st.global_amax;
                        n_rows = st.n_rows;
                        n_elems = st.n_elems;
                        row_rat_mean = (n_rows > 0) ? (st.row_ratio_sum / double(n_rows)) : 0.0;
                        row_rat_max = st.row_ratio_max;
                        std::vector<float> ca = st.chan_amax;
                        std::sort(ca.begin(), ca.end());
                        if (!ca.empty()) {
                            ch_max = ca.back();
                            ch_p99 = ca[size_t(std::min<size_t>(ca.size() - 1u, (ca.size() * 99u) / 100u))];
                            ch_med = ca[ca.size() / 2u];
                            ch_ratio = (ch_max > 0.0) ? (ch_max / std::max(ch_med, 1.0e-7)) : 0.0;
                        }
                        const double n = double(st.n_elems);
                        const double mu = st.sum_x / n;
                        const double m2 = st.sum_x2 / n;
                        const double m3 = st.sum_x3 / n;
                        const double m4 = st.sum_x4 / n;
                        const double var = std::max(0.0, m2 - mu * mu);
                        if (var > 1.0e-18) {
                            const double mu2 = mu * mu;
                            const double c4 = m4 - 4.0 * mu * m3 + 6.0 * mu2 * m2 - 3.0 * mu2 * mu2;
                            kurt = c4 / (var * var) - 3.0;
                        }
                        fp8_rl2 = (st.sum_x2 > 1.0e-18) ? std::sqrt(st.fp8_err2 / st.sum_x2) : 0.0;
                    }
                    // Fail-closed horizontal reconciliation: dense ops MUST observe all total_tokens rows!
                    if (oi < 5 && n_rows != total_tokens) {
                        ++reconcile_fails;
                        std::fprintf(stderr, "[ACT_PROBE FAIL] %s n_rows=%llu != total_tokens=%zu\n",
                                     key.c_str(), (unsigned long long)n_rows, total_tokens);
                    } else if (oi == 5 && n_rows == 0) {
                        ++reconcile_fails;
                        std::fprintf(stderr, "[ACT_PROBE FAIL] %s n_rows=0 (no local routed tokens captured)\n",
                                     key.c_str());
                    }
                    op_rl2[oi] = fp8_rl2;
                    ranks[size_t(l)].max_fp8_rel_l2 = std::max(ranks[size_t(l)].max_fp8_rel_l2, fp8_rl2);
                    if (oi == 5) ranks[size_t(l)].moe_w2_rel_l2 = fp8_rl2;
                    ranks[size_t(l)].max_chan_ratio = std::max(ranks[size_t(l)].max_chan_ratio, ch_ratio);
                    ranks[size_t(l)].max_kurtosis = std::max(ranks[size_t(l)].max_kurtosis, kurt);
                    ofs << "      \"" << kOps[oi] << "\": {"
                        << "\"n_rows\": " << n_rows
                        << ", \"n_elems\": " << n_elems
                        << ", \"global_amax\": " << g_amax
                        << ", \"chan_amax_max\": " << ch_max
                        << ", \"chan_amax_p99\": " << ch_p99
                        << ", \"chan_amax_median\": " << ch_med
                        << ", \"chan_outlier_ratio\": " << ch_ratio
                        << ", \"row_outlier_mean\": " << row_rat_mean
                        << ", \"row_outlier_max\": " << row_rat_max
                        << ", \"excess_kurtosis\": " << kurt
                        << ", \"fp8_1pass_rel_l2\": " << fp8_rl2
                        << "}" << ((oi + 1 < 6) ? "," : "") << "\n";
                }
                // Composite Wave 2A HiLo retention score: combines FP8 1-pass rel_l2 error with
                // log-scaled channel outlier ratio and heavy-tail excess kurtosis so real outlier
                // layers (SmoothQuant / WHT / HiLo candidates) rise cleanly above the ~0.0265 Gaussian floor.
                const double log_ch = std::log10(std::max(1.0, ranks[size_t(l)].max_chan_ratio));
                const double log_ku = std::log10(std::max(1.0, 1.0 + std::max(0.0, ranks[size_t(l)].max_kurtosis)));
                ranks[size_t(l)].score = ranks[size_t(l)].max_fp8_rel_l2 + 0.5 * ranks[size_t(l)].moe_w2_rel_l2 +
                                         0.015 * log_ch + 0.010 * log_ku;
                ofs << "    }}" << ((l + 1 < 40) ? "," : "") << "\n";
                std::printf("  L%02d | %10.5f  %10.5f  %10.5f  %10.5f  %10.5f  %11.5f | %10.2f  %8.1f\n",
                            l, op_rl2[0], op_rl2[1], op_rl2[2], op_rl2[3], op_rl2[4], op_rl2[5],
                            ranks[size_t(l)].max_chan_ratio, ranks[size_t(l)].max_kurtosis);
            }
            std::vector<LayerRank> sorted_ranks = ranks;
            std::sort(sorted_ranks.begin(), sorted_ranks.end(), [](const LayerRank& a, const LayerRank& b) {
                return a.score > b.score;
            });
            ofs << "  ],\n";
            ofs << "  \"reconcile_fails\": " << reconcile_fails << ",\n";
            ofs << "  \"sensitivity_ranking\": [\n";
            std::printf("[ACT_PROBE] Top-8 Most Sensitive Layers for Hi+Lo Retention (reconcile_fails=%d):\n",
                        reconcile_fails);
            for (size_t i = 0; i < sorted_ranks.size(); ++i) {
                const auto& r = sorted_ranks[i];
                ofs << "    {\"rank\": " << (i + 1)
                    << ", \"layer\": " << r.layer
                    << ", \"score\": " << r.score
                    << ", \"max_fp8_1pass_rel_l2\": " << r.max_fp8_rel_l2
                    << ", \"moe_w2_rel_l2\": " << r.moe_w2_rel_l2
                    << ", \"max_chan_outlier_ratio\": " << r.max_chan_ratio
                    << ", \"max_excess_kurtosis\": " << r.max_kurtosis
                    << "}" << ((i + 1 < sorted_ranks.size()) ? "," : "") << "\n";
                if (i < 8u) {
                    std::printf("  #%zu: L%02d (score=%.5f, max_fp8_relL2=%.5f, moeW2_relL2=%.5f, max_ch_ratio=%.2f, max_kurt=%.1f)\n",
                                i + 1, r.layer, r.score, r.max_fp8_rel_l2, r.moe_w2_rel_l2, r.max_chan_ratio, r.max_kurtosis);
                }
            }
            ofs << "  ]\n}\n";
            ofs.close();
            std::printf("[ACT_PROBE] Wrote 40-layer sensitivity JSON -> %s\n", args.probe_act_sensitivity_out.c_str());
            if (!args.dump_chan_amax_out.empty()) {
                std::ofstream caf(args.dump_chan_amax_out);
                if (!caf) throw std::runtime_error("cannot open --dump-chan-amax output: " + args.dump_chan_amax_out);
                caf << std::setprecision(7);
                caf << "{\n  \"total_tokens\": " << total_tokens << ",\n  \"tensors\": {\n";
                bool first_t = true;
                for (int l = 0; l < 40; ++l) {
                    for (int oi = 0; oi < 6; ++oi) {
                        const std::string key = "l" + std::to_string(l) + "." + kOps[oi];
                        auto it = probe_dbg.act_stats.find(key);
                        if (it == probe_dbg.act_stats.end() || it->second.chan_amax.empty()) continue;
                        if (!first_t) caf << ",\n";
                        first_t = false;
                        caf << "    \"" << key << "\": [";
                        const auto& v = it->second.chan_amax;
                        for (size_t ci = 0; ci < v.size(); ++ci) {
                            if (ci > 0) caf << ",";
                            caf << v[ci];
                        }
                        caf << "]";
                    }
                }
                caf << "\n  }\n}\n";
                caf.close();
                std::printf("[ACT_PROBE] Wrote per-channel chan_amax JSON -> %s\n", args.dump_chan_amax_out.c_str());
            }
        }
        coord.barrier();
        return (rank == 0 && reconcile_fails != 0) ? 1 : 0;
    }

    // ---- Phase 8 Wave 0.1: Clean-Room 50 MHz Zero-Fence Hardware Gantt Capture (--profile-device-tick) ----
    if ((args.profile_device_tick || args.profile_tick_baseline) && !args.bench_prefill) {
        Tokenizer tok(args.ckpt_dir + "/tokenizer.json");
        auto now_ms = []() {
            return std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
        };
        auto now_us = []() {
            return std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
        };
        const std::string p_g0 =
            "Explain how sparse attention, multi-head latent compression, and mixture-of-experts routing "
            "interact inside modern large language models. Cover memory bandwidth bottlenecks during low "
            "concurrency speculative decoding, how KV cache compression reduces HBM traffic at 4K and 120K "
            "context lengths, and why expert load imbalance creates tail latency across distributed ranks. "
            "Provide concrete numerical formulas and step-by-step architectural reasoning:\n";
        const std::string p_g1 =
            "Write a clean, well-structured C++20 lock-free ring buffer and explain memory ordering "
            "guarantees with acquire-release atomics, false sharing mitigation across 64-byte cache lines, "
            "and bounded backpressure under concurrent producer and consumer threads on dual-socket servers:\n";
        auto make_nat_256 = [&](const std::string& base) {
            std::vector<int32_t> ids = {tok.bos_id()};
            const auto enc = tok.encode(base, false);
            while (ids.size() < 256u) {
                for (int32_t id : enc) {
                    if (ids.size() >= 256u) break;
                    ids.push_back(id);
                }
            }
            return ids;
        };
        const bool is_c2 = (args.profile_tick_mode == "c2");
        const bool batch_tree = (args.profile_tick_mode.size() >= 6 &&
                                 args.profile_tick_mode.substr(args.profile_tick_mode.size() - 5) == "_tree");
        const bool real_ctx = (args.profile_tick_mode.size() >= 6 &&
                               args.profile_tick_mode.substr(args.profile_tick_mode.size() - 5) == "_real");
        int batch_b = 0;
        int active_b = 0;
        if (args.profile_tick_mode.size() >= 2 && args.profile_tick_mode[0] == 'b') {
            batch_b = std::atoi(args.profile_tick_mode.c_str() + 1);
            if (batch_b <= 0) batch_b = 8;
            active_b = batch_b;
            const size_t act_pos = args.profile_tick_mode.find("_act");
            if (act_pos != std::string::npos) {
                const int parsed_a = std::atoi(args.profile_tick_mode.c_str() + act_pos + 4);
                active_b = std::clamp(parsed_a, 1, batch_b);
            }
        }
        std::vector<uint8_t> act_mask(size_t(std::max(1, batch_b)), 0u);
        for (int b = 0; b < active_b; ++b) act_mask[size_t(b)] = 1u;
        auto draft_plan_b = [](int b) -> int {
            if (b > 16 && b <= 48) return 32;
            if (b > 8) return 16;
            if (b > 4) return 8;
            if (b > 2) return 4;
            return b;
        };
        const int target_pos = args.profile_tick_pos;

        std::vector<int> k_runs;
        if (!args.profile_tick_k_list.empty()) {
            size_t p0 = 0;
            while (p0 < args.profile_tick_k_list.size()) {
                size_t cm = args.profile_tick_k_list.find(',', p0);
                if (cm == std::string::npos) cm = args.profile_tick_k_list.size();
                int kv = std::atoi(args.profile_tick_k_list.substr(p0, cm - p0).c_str());
                if (kv > 0) k_runs.push_back(kv);
                p0 = (cm < args.profile_tick_k_list.size()) ? (cm + 1) : cm;
            }
        }
        if (k_runs.empty()) k_runs.push_back(args.profile_tick_k);
        int cur_tick_k = k_runs[0];

        engine.reset();
        if (batch_b > 0) {
            const int eff_k = (cur_tick_k > 0) ? cur_tick_k : k_fold_for_batch(batch_b);
            if (eff_k > 1 && !(batch_b > 16 && batch_b <= 48 && eff_k <= 2)) engine.prepare_dspark_dp(draft_plan_b(batch_b));
            engine.prepare_dspark_dp(select_verify_plan_batch(batch_b, eff_k));
        } else if (is_c2) engine.prepare_dspark_dp(1);
        else engine.prepare_dspark_c1();
        coord.barrier();

        const std::string p_pool[8] = {
            p_g0,
            p_g1,
            "Derive the convergence rate of accelerated Nesterov gradient descent on L-smooth strongly convex "
            "objectives using a Lyapunov potential function, and contrast it with heavy-ball momentum:\n",
            "Design a production-grade PostgreSQL schema and indexing strategy for a multi-tenant time-series "
            "observability pipeline handling 2 million metric points per second with 90-day retention:\n",
            "Analyze the macroeconomic transmission channels of central bank quantitative tightening on sovereign "
            "yield curves, repo market liquidity, commercial bank reserve balances, and corporate credit spreads:\n",
            "Implement an async Rust Tokio HTTP/2 reverse proxy with circuit breaking, EWMA load balancing, "
            "graceful connection draining, and structured OpenTelemetry span propagation:\n",
            "Explain the biochemical regulation of oxidative phosphorylation in mitochondria, including proton "
            "motive force, ATP synthase rotary catalysis, uncoupling proteins, and feedback via ADP/ATP ratio:\n",
            "Write a Python pytest suite and property-based Hypothesis generator to verify a B+ tree key-value "
            "storage engine under random splits, merges, crash recovery, and concurrent range iterators:\n",
        };
        std::vector<int32_t> anchors(size_t(std::max(1, batch_b)), 0);
        std::vector<int32_t> npos_b(size_t(std::max(1, batch_b)), target_pos);
        int32_t anchor = 0;
        int npos = target_pos;
        if (batch_b > 0) {
            std::vector<int32_t> real_corpus;
            if (real_ctx && target_pos > 256) {
                // P1.3 Step 2B: Load genuine non-repeating source/doc corpus for real 1M prefill (zero 256-tok periodicity!).
                std::vector<std::filesystem::path> files;
                for (const char* sub : {"src", "include/g2m", "tpc/kernels", "tools", "apps"}) {
                    std::error_code ec;
                    if (!std::filesystem::is_directory(sub, ec)) continue;
                    for (const auto& e : std::filesystem::directory_iterator(sub, ec)) {
                        if (e.is_regular_file(ec)) files.push_back(e.path());
                    }
                }
                std::sort(files.begin(), files.end());
                std::string buf;
                buf.reserve(8ull << 20);
                for (const auto& fp : files) {
                    std::ifstream ifs(fp, std::ios::binary);
                    if (!ifs) continue;
                    buf += "\n// FILE: " + fp.filename().string() + "\n";
                    std::string chunk((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
                    buf += chunk;
                    if (buf.size() >= (6ull << 20)) break;
                }
                if (buf.size() >= 4096) {
                    real_corpus = tok.encode(buf, false);
                }
                if (rank == 0) {
                    std::printf("[P1.3_REAL_CTX] loaded real corpus: files=%zu bytes=%zu tokens=%zu\n",
                                files.size(), buf.size(), real_corpus.size());
                    std::fflush(stdout);
                }
            }
            for (int b = 0; b < active_b; ++b) {
                const int sid = engine.dp_rank() * batch_b + b;
                if (real_ctx && target_pos > 256 && real_corpus.size() >= 1024u) {
                    std::vector<int32_t> pb;
                    pb.reserve(size_t(target_pos));
                    pb.push_back(tok.bos_id());
                    const size_t n_c = real_corpus.size();
                    const size_t stride_off = (size_t(b) * 97531u) % n_c;
                    size_t cursor = stride_off;
                    int seg_id = 0;
                    while (int(pb.size()) < target_pos) {
                        const int take = std::min<int>(target_pos - int(pb.size()), int(n_c - cursor));
                        pb.insert(pb.end(), real_corpus.begin() + ptrdiff_t(cursor),
                                  real_corpus.begin() + ptrdiff_t(cursor + size_t(take)));
                        cursor = (cursor + size_t(take) + size_t(seg_id * 131 + b * 17)) % n_c;
                        ++seg_id;
                    }
                    auto rp = engine.prefill_slot(b, pb, /*dp_mode=*/false, false, nullptr);
                    anchors[size_t(b)] = rp.next_token;
                    npos_b[size_t(b)] = target_pos;
                } else {
                    const std::string prompt_s = "Stream #" + std::to_string(sid) + " (topic " +
                        std::to_string((sid * 7 + 3) % 97) + "): " + p_pool[size_t(sid) & 7u];
                    const auto pb = make_nat_256(prompt_s);
                    auto rp = engine.prefill_slot(b, pb, /*dp_mode=*/false, false, nullptr);
                    if (target_pos > 256) engine.seed_long_ctx_kv_for_bench(b, 256, target_pos);
                    anchors[size_t(b)] = rp.next_token;
                    npos_b[size_t(b)] = std::max(256, target_pos);
                }
            }
            for (int b = active_b; b < batch_b; ++b) {
                anchors[size_t(b)] = 0;
                npos_b[size_t(b)] = 0;
            }
            anchor = anchors[0];
        } else if (is_c2) {
            const auto p256 = make_nat_256((engine.dp_rank() == 1) ? p_g1 : p_g0);
            auto rp = engine.prefill_slot(0, p256, /*dp_mode=*/!single_dp, false, nullptr);
            engine.seed_long_ctx_kv_for_bench(0, 256, target_pos);
            anchor = rp.next_token;
        } else {
            const auto p256 = make_nat_256(p_g0);
            auto rp = engine.prefill(p256, false, nullptr);
            engine.seed_long_ctx_kv_for_bench(0, 256, target_pos);
            anchor = rp.next_token;
            sync_c1_tok(anchor);
        }
        coord.barrier();

        int bench_tree_streams = 0, bench_tree_branch_wins = 0;
        std::string first_step_vtoks;
        auto run_one_step = [&](double& dr_ms, double& vr_ms, double& cm_ms, bool capture_ticks,
                                std::vector<DirectTickEvent>* out_dr_ev,
                                std::vector<DirectTickEvent>* out_vr_ev,
                                double* out_vr_t0_us = nullptr,
                                bool capture_vtoks = false) -> int {
            if (batch_b > 0 && batch_tree) {
                std::vector<uint8_t> is_st(size_t(batch_b), 0);
                std::vector<float> temps(size_t(batch_b), 0.0f);
                std::vector<int32_t> topks(size_t(batch_b), 0);
                std::vector<float> topps(size_t(batch_b), 1.0f);
                std::vector<g2m::SpecTreeTopology> trees(static_cast<size_t>(batch_b));
                std::vector<std::array<g2m::DraftSparseDist, g2m::SpecTreeTopology::kMaxNodes>> q_arr(static_cast<size_t>(batch_b));
                if (capture_ticks) {
                    coord.barrier();
                    rt.reset_device_tick_buffer();
                    coord.barrier();
                }
                const double td0 = now_ms();
                engine.dspark_draft_batch_tree(
                    anchors.data(), npos_b.data(), batch_b,
                    is_st.data(), temps.data(), topks.data(), topps.data(), nullptr,
                    trees.data(), reinterpret_cast<g2m::DraftSparseDist (*)[g2m::SpecTreeTopology::kMaxNodes]>(q_arr.data()),
                    nullptr, /*force_mode=*/0);
                dr_ms = now_ms() - td0;
                if (capture_ticks && out_dr_ev) *out_dr_ev = rt.collect_device_ticks();
                if (capture_ticks) {
                    coord.barrier();
                    rt.reset_device_tick_buffer();
                    coord.barrier();
                }
                if (out_vr_t0_us) *out_vr_t0_us = now_us();
                const auto vr = engine.dspark_verify_batch_gen_tree(
                    trees.data(), npos_b.data(), batch_b, nullptr, nullptr, /*gather_sparse_topk=*/false);
                if (capture_ticks && out_vr_ev) *out_vr_ev = rt.collect_device_ticks();
                std::vector<int32_t> comm(size_t(batch_b), 1);
                int paths[16][g2m::SpecTreeTopology::kMaxNodes] = {};
                int tot_comm = 0;
                for (int b = 0; b < batch_b; ++b) {
                    int32_t emitted[g2m::SpecTreeTopology::kMaxNodes] = {};
                    const int n_emit = g2m::verify_gen_tree_greedy(
                        trees[size_t(b)], vr.target_tokens.data() + size_t(b) * 6u, emitted, paths[b]);
                    comm[size_t(b)] = n_emit;
                    anchors[size_t(b)] = emitted[n_emit - 1];
                    tot_comm += n_emit;
                    if (trees[size_t(b)].is_gen_tree) {
                        ++bench_tree_streams;
                        if (n_emit >= 2 && paths[b][n_emit - 1] != n_emit - 1) ++bench_tree_branch_wins;
                    }
                }
                const double tc0 = now_ms();
                engine.dspark_commit_batch_gen_tree(npos_b.data(), trees.data(), paths, comm.data(), batch_b);
                cm_ms = now_ms() - tc0;
                for (int b = 0; b < batch_b; ++b) npos_b[size_t(b)] += comm[size_t(b)];
                for (int b = active_b; b < batch_b; ++b) {
                    anchors[size_t(b)] = 0;
                    npos_b[size_t(b)] = 0;
                }
                anchor = anchors[0];
                vr_ms = vr.verify_ms;
                return tot_comm;
            } else if (batch_b > 0) {
                const int eff_k = (cur_tick_k > 0) ? cur_tick_k : k_fold_for_batch(batch_b);
                Dsv41DraftResult dr;
                if (eff_k > 1) {
                    if (capture_ticks) {
                        coord.barrier();
                        rt.reset_device_tick_buffer();
                        coord.barrier();
                    }
                    dr = engine.dspark_draft_batch(anchors.data(), npos_b.data(), batch_b, /*slot_base=*/0,
                                                   /*max_steps_override=*/eff_k - 1);
                    if (capture_ticks && out_dr_ev) *out_dr_ev = rt.collect_device_ticks();
                } else {
                    dr.draft_ms = 0.0;
                    if (capture_ticks && out_dr_ev) out_dr_ev->clear();
                }
                std::vector<int32_t> toks_k(size_t(batch_b) * size_t(eff_k), 0);
                for (int b = 0; b < batch_b; ++b) {
                    toks_k[size_t(b) * size_t(eff_k) + 0u] = anchors[size_t(b)];
                    for (int k = 0; k < eff_k - 1; ++k) {
                        toks_k[size_t(b) * size_t(eff_k) + 1u + size_t(k)] = dr.draft_tokens[size_t(b) * 5u + size_t(k)];
                    }
                }
                if (capture_ticks) {
                    coord.barrier();
                    rt.reset_device_tick_buffer();
                    coord.barrier();
                }
                if (out_vr_t0_us) *out_vr_t0_us = now_us();
                const auto vr = engine.dspark_verify_batch(toks_k.data(), npos_b.data(), batch_b,
                                                           (active_b < batch_b) ? act_mask.data() : nullptr,
                                                           nullptr, /*slot_base=*/0,
                                                           /*gather_sparse_topk=*/false, /*k_ver_override=*/eff_k);
                if (capture_ticks && out_vr_ev) *out_vr_ev = rt.collect_device_ticks();
                if (capture_vtoks && rank == 0) {
                    first_step_vtoks.clear();
                    const int nshow = std::min(active_b, 6);
                    for (int b = 0; b < nshow; ++b) {
                        if (b > 0) first_step_vtoks += ";";
                        first_step_vtoks += "s" + std::to_string(b) + ":";
                        for (int k = 0; k < eff_k; ++k) {
                            if (k > 0) first_step_vtoks += ",";
                            first_step_vtoks += std::to_string(vr.target_tokens[size_t(b) * size_t(eff_k) + size_t(k)]);
                        }
                    }
                }
                std::vector<int32_t> comm(size_t(batch_b), 0);
                int tot_comm = 0;
                for (int b = 0; b < active_b; ++b) {
                    int acc = 0;
                    while (acc < eff_k - 1 &&
                           vr.target_tokens[size_t(b) * size_t(eff_k) + size_t(acc)] == dr.draft_tokens[size_t(b) * 5u + size_t(acc)]) {
                        ++acc;
                    }
                    comm[size_t(b)] = acc + 1;
                    anchors[size_t(b)] = vr.target_tokens[size_t(b) * size_t(eff_k) + size_t(acc)];
                    tot_comm += acc + 1;
                }
                const double tc0 = now_ms();
                engine.dspark_commit_batch(npos_b.data(), comm.data(), batch_b, /*slot_base=*/0, /*k_ver_override=*/eff_k);
                cm_ms = now_ms() - tc0;
                for (int b = 0; b < active_b; ++b) npos_b[size_t(b)] += comm[size_t(b)];
                for (int b = active_b; b < batch_b; ++b) {
                    anchors[size_t(b)] = 0;
                    npos_b[size_t(b)] = 0;
                }
                anchor = anchors[0];
                dr_ms = dr.draft_ms;
                vr_ms = vr.verify_ms;
                return tot_comm;
            } else if (!is_c2) {
                sync_c1_g1_engram(npos);
                if (capture_ticks) {
                    coord.barrier();
                    rt.reset_device_tick_buffer();
                    coord.barrier();
                }
                const auto dr = engine.dspark_draft_c1(anchor, npos);
                if (capture_ticks && out_dr_ev) *out_dr_ev = rt.collect_device_ticks();
                int32_t toks6[6] = {anchor, dr.draft_tokens[0], dr.draft_tokens[1],
                                    dr.draft_tokens[2], dr.draft_tokens[3], dr.draft_tokens[4]};
                bool is_tr = dr.is_tree;
                sync_c1_verify_in(toks6, is_tr);
                if (capture_ticks) {
                    coord.barrier();
                    rt.reset_device_tick_buffer();
                    coord.barrier();
                }
                if (out_vr_t0_us) *out_vr_t0_us = now_us();
                const auto vr = engine.dspark_verify_c1(toks6, npos, /*gather_sparse_topk=*/false, is_tr);
                if (capture_ticks && out_vr_ev) *out_vr_ev = rt.collect_device_ticks();
                int committed = 1, br = 0;
                int32_t next_a = 0;
                const double tc0 = now_ms();
                if (is_tr) {
                    const int32_t t0 = vr.target_tokens[0];
                    if (t0 == toks6[1]) {
                        int acc = 1;
                        while (acc < 3 && vr.target_tokens[size_t(acc)] == toks6[1 + acc]) ++acc;
                        committed = acc + 1;
                        next_a = vr.target_tokens[size_t(acc)];
                    } else if (t0 == toks6[4]) {
                        br = 1;
                        if (vr.target_tokens[4] == toks6[5]) {
                            committed = 3;
                            next_a = vr.target_tokens[5];
                        } else {
                            committed = 2;
                            next_a = vr.target_tokens[4];
                        }
                    } else {
                        committed = 1;
                        next_a = t0;
                    }
                    sync_c1_commit(committed, br, next_a);
                    engine.dspark_commit_c1_tree(npos, committed, br);
                } else {
                    int acc = 0;
                    while (acc < 5 && vr.target_tokens[size_t(acc)] == toks6[1 + acc]) ++acc;
                    committed = acc + 1;
                    next_a = vr.target_tokens[size_t(acc)];
                    sync_c1_commit(committed, br, next_a);
                    engine.dspark_commit_c1(npos, committed);
                }
                cm_ms = now_ms() - tc0;
                anchor = next_a;
                npos += committed;
                dr_ms = dr.draft_ms;
                vr_ms = vr.verify_ms;
                return committed;
            } else {
                int32_t p32 = npos;
                if (capture_ticks) {
                    coord.barrier();
                    rt.reset_device_tick_buffer();
                    coord.barrier();
                }
                const auto dr = engine.dspark_draft_batch(&anchor, &p32, 1);
                if (capture_ticks && out_dr_ev) *out_dr_ev = rt.collect_device_ticks();
                int32_t toks6[6] = {anchor, dr.draft_tokens[0], dr.draft_tokens[1],
                                    dr.draft_tokens[2], dr.draft_tokens[3], dr.draft_tokens[4]};
                if (capture_ticks) {
                    coord.barrier();
                    rt.reset_device_tick_buffer();
                    coord.barrier();
                }
                if (out_vr_t0_us) *out_vr_t0_us = now_us();
                const auto vr = engine.dspark_verify_batch(toks6, &p32, 1);
                if (capture_ticks && out_vr_ev) *out_vr_ev = rt.collect_device_ticks();
                int acc = 0;
                while (acc < 5 && vr.target_tokens[size_t(acc)] == dr.draft_tokens[size_t(acc)]) ++acc;
                int32_t comm = acc + 1;
                const double tc0 = now_ms();
                engine.dspark_commit_batch(&p32, &comm, 1);
                cm_ms = now_ms() - tc0;
                anchor = vr.target_tokens[size_t(acc)];
                npos += comm;
                dr_ms = dr.draft_ms;
                vr_ms = vr.verify_ms;
                return comm;
            }
        };

        const std::vector<int32_t> init_anchors = anchors;
        const std::vector<int32_t> init_npos_b = npos_b;
        const int32_t init_anchor = anchor;
        const int init_npos = npos;

        for (size_t ki = 0; ki < k_runs.size(); ++ki) {
            cur_tick_k = k_runs[ki];
            anchors = init_anchors;
            npos_b = init_npos_b;
            anchor = init_anchor;
            npos = init_npos;
            const int eff_k_log = (batch_b > 0)
                ? ((cur_tick_k > 0) ? cur_tick_k : k_fold_for_batch(batch_b))
                : Dsv41Engine::kVerifyBlockK;
            const uint64_t cp_before_k = engine.hbm_breakdown().code_pool_used_bytes;
            if (batch_b > 0 && ki > 0) {
                if (eff_k_log > 1 && !(batch_b > 16 && batch_b <= 48 && eff_k_log <= 2)) engine.prepare_dspark_dp(draft_plan_b(batch_b));
                engine.prepare_dspark_dp(select_verify_plan_batch(batch_b, eff_k_log));
                coord.barrier();
            }

        double dm = 0, vm = 0, cm = 0;
        for (int w = 0; w < 4; ++w) (void)run_one_step(dm, vm, cm, false, nullptr, nullptr, nullptr, /*capture_vtoks=*/(w == 0));
        bench_tree_streams = 0;
        bench_tree_branch_wins = 0;
        coord.barrier();

        constexpr int kN = 8;
        std::vector<double> drs(kN), vrs(kN), cms(kN), tots(kN);
        std::vector<int32_t> step_toks(kN);
        int sum_comm_r = 0;
        for (int i = 0; i < kN; ++i) {
            sum_comm_r += run_one_step(drs[i], vrs[i], cms[i], false, nullptr, nullptr);
            tots[i] = drs[i] + vrs[i] + cms[i];
            step_toks[i] = anchor;
        }
        coord.barrier();
        auto mean_2sd = [](const std::vector<double>& v, double& m, double& s2) {
            m = 0;
            for (double x : v) m += x;
            m /= double(v.size());
            double ss = 0;
            for (double x : v) ss += (x - m) * (x - m);
            s2 = 2.0 * std::sqrt(ss / double(std::max<size_t>(1, v.size() - 1)));
        };
        if (rank == 0) {
            double md, sd, mv, sv, mc, sc, mt, st;
            mean_2sd(drs, md, sd);
            mean_2sd(vrs, mv, sv);
            mean_2sd(cms, mc, sc);
            mean_2sd(tots, mt, st);
            const int eff_b = (batch_b > 0) ? active_b : 1;
            const int b_plan_log = (batch_b > 0) ? select_verify_plan_batch(batch_b, eff_k_log) : 1;
            const int t_ver_log = (batch_b > 0) ? (k_fold_for_batch(b_plan_log) * b_plan_log) : Dsv41Engine::kVerifyBlockK;
            const double avg_acc = double(sum_comm_r) / double(kN * eff_b);
            const double stream_tps = avg_acc / (mt * 1e-3);
            const double est_agg_tps = (batch_b > 0)
                ? (double(engine.dp_groups() * active_b) * avg_acc / (mt * 1e-3))
                : stream_tps;
            std::printf("[W01_BENCH mode=%s B_local=%d B_act=%d B_plan=%d T_ver=%d K=%d W=%d dp=%d tp=%d pos=%d prof=%d n=%d] "
                        "draft=%.3f+-%.3f ms | verify=%.3f+-%.3f ms | commit=%.3f+-%.3f ms | total=%.3f+-%.3f ms | "
                        "r0_acc=%.2f stream_tps=%.1f est_tps=%.1f%s | toks=[%d,%d,%d,%d,%d] | first_step_vtoks=[%s]\n",
                        args.profile_tick_mode.c_str(), (batch_b > 0 ? batch_b : 1), eff_b, b_plan_log, t_ver_log,
                        eff_k_log, world_size, engine.dp_groups(), engine.tp_size(), target_pos,
                        args.profile_device_tick ? 1 : 0, kN, md, sd, mv, sv, mc, sc, mt, st,
                        avg_acc, stream_tps, est_agg_tps,
                        batch_tree ? (" | tree_streams=" + std::to_string(bench_tree_streams) +
                                      " branch_wins=" + std::to_string(bench_tree_branch_wins)).c_str() : "",
                        step_toks[0], step_toks[1], step_toks[2], step_toks[3], step_toks[4],
                        first_step_vtoks.c_str());
            const auto hb = engine.hbm_breakdown();
            const int64_t cp_delta_b = int64_t(hb.code_pool_used_bytes) - int64_t(cp_before_k);
            std::printf("[W01_HBM K=%d] free=%.2f GiB | code_pool=%.2f/%.2f MiB (used_B=%llu delta_B=%lld ev=%llu)\n",
                        eff_k_log,
                        double(hb.synapse_free_bytes) / double(1ull << 30),
                        double(hb.code_pool_used_bytes) / double(1ull << 20),
                        double(hb.code_pool_cap_bytes) / double(1ull << 20),
                        static_cast<unsigned long long>(hb.code_pool_used_bytes),
                        static_cast<long long>(cp_delta_b),
                        static_cast<unsigned long long>(engine.code_pool_eviction_count()));
            if (rank == 0 && args.route1c) engine.print_r1c_stats();
            std::fflush(stdout);
        }

        if (args.profile_device_tick) {
            // Live per-rank tick frequency sanity check against CLOCK_MONOTONIC across 25 ms sleep:
            std::vector<DirectTickEvent> ev_cal1_d, ev_cal1_v, ev_cal2_d, ev_cal2_v;
            double d1 = 0, v1 = 0, c1 = 0, d2 = 0, v2 = 0, c2 = 0;
            double tv0 = 0, tv1 = 0;
            (void)run_one_step(d1, v1, c1, true, &ev_cal1_d, &ev_cal1_v, &tv0);
            ::usleep(25000);
            (void)run_one_step(d2, v2, c2, true, &ev_cal2_d, &ev_cal2_v, &tv1);
            const double mhz = rt.device_tick_mhz();
            const uint32_t dropped = rt.device_tick_dropped();
            if (!ev_cal1_v.empty() && !ev_cal2_v.empty()) {
                const uint32_t dticks = uint32_t(ev_cal2_v[0].t_start_min - ev_cal1_v[0].t_start_min);
                const double est = (tv1 > tv0) ? (double(dticks) / (tv1 - tv0)) : 0.0;
                if (rank == 0) {
                    std::printf("[W01_CAL r=0 K=%d] tick_mhz_used=%.5f (live_est=%.3f MHz, dr_ev=%zu, vr_ev=%zu, dropped=%u)\n",
                                eff_k_log, mhz, est, ev_cal2_d.size(), ev_cal2_v.size(), dropped);
                }
            }
            const std::string out_pref = (k_runs.size() > 1)
                ? (args.profile_tick_out + "_K" + std::to_string(eff_k_log))
                : args.profile_tick_out;
            auto dump_csv = [&](const std::string& kind, const std::vector<DirectTickEvent>& evs, double host_ms) {
                const std::string path = out_pref + "_" + kind + "_r" + std::to_string(rank) + ".csv";
                const auto parent = std::filesystem::path(path).parent_path();
                if (!parent.empty()) {
                    std::error_code ec;
                    std::filesystem::create_directories(parent, ec);
                }
                std::ofstream f(path);
                if (!f) {
                    throw std::runtime_error("w01: failed to open tick CSV for write: " + path);
                }
                f << "rank,mhz,host_ms,slot,plan_tag,op_name,is_mme,is_dyn,has_end,stage,engines,"
                     "t_start_min,t_start_max,t_end_min,t_end_max,dur_us,skew_us,rel_start_us,rel_end_us,"
                     "sum_core_us,avg_cores\n";
                const uint32_t t0_ref = evs.empty() ? 0u : evs[0].t_start_min;
                for (const auto& e : evs) {
                    const double dur_us = e.has_end ? (double(static_cast<int32_t>(e.t_end_max - e.t_start_min)) / mhz) : -1.0;
                    const double skew_us = e.has_end ? (double(static_cast<int32_t>(e.t_end_max - e.t_end_min)) / mhz) : 0.0;
                    const double rs_us = double(static_cast<int32_t>(e.t_start_min - t0_ref)) / mhz;
                    const double re_us = e.has_end ? (double(static_cast<int32_t>(e.t_end_max - t0_ref)) / mhz) : rs_us;
                    const double sum_core_us = (e.has_end && e.valid_core_count > 0u)
                        ? (double(e.sum_core_ticks) / mhz) : 0.0;
                    const double avg_cores = (e.has_end && e.valid_core_count > 0u && dur_us > 0.0)
                        ? (sum_core_us / dur_us) : 0.0;
                    char line[640];
                    std::snprintf(line, sizeof(line),
                                  "%d,%.5f,%.4f,%u,%s,%s,%d,%d,%d,%u,%u,%u,%u,%u,%u,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f\n",
                                  rank, mhz, host_ms, e.slot_index, e.plan_tag.c_str(), e.op_name.c_str(),
                                  e.is_mme ? 1 : 0, e.is_dyn ? 1 : 0, e.has_end ? 1 : 0, e.stage_idx, e.active_engines,
                                  e.t_start_min, e.t_start_max, e.t_end_min, e.t_end_max,
                                  dur_us, skew_us, rs_us, re_us, sum_core_us, avg_cores);
                    f << line;
                }
                if (!f.good()) {
                    throw std::runtime_error("w01: failed while writing tick CSV: " + path);
                }
            };
            dump_csv("draft", ev_cal2_d, d2);
            dump_csv("verify", ev_cal2_v, v2);
        }
        coord.barrier();
        }
        return 0;
    }

    // ---- Phase 8 Wave 1 Arbitrary-Tree Bit-Exactness Gate (--test-gen-tree) ----
    if (args.test_gen_tree) {
        if (rank == 0) {
            std::printf("\n=== Phase 8 W1 Arbitrary-Tree Bit-Exactness Gate (tp4=%d dp2=%d max_seq=%d paged=%d host_kv=%d) ===\n",
                        tp4 ? 1 : 0, is_dp2 ? 1 : 0, cfg.max_seq_len,
                        engine.kv_paged_enabled() ? 1 : 0, engine.host_kv_offload_enabled() ? 1 : 0);
        }
        bool all_ok = true;
        engine.prepare_dspark_c1();

        std::vector<int> test_positions;
        if (args.gen_tree_pos > 0) {
            test_positions.push_back(args.gen_tree_pos);
        } else {
            test_positions.push_back(248);  // SWA 256-slot wraparound (even pos0)!
            test_positions.push_back(541);  // Sparse Indexer > 512 (odd pos0 r2 parity)!
            if (cfg.max_seq_len >= 16384 && engine.c1_tree_max_pos() >= 8200) {
                test_positions.push_back(8190);  // Cross-8192 paged boundary!
            }
            if (cfg.max_seq_len >= 32768 && engine.c1_tree_max_pos() >= 16400) {
                test_positions.push_back(16377);  // Mixed pruned/unpruned L20->L24..36 16384 boundary!
            }
            if (cfg.max_seq_len >= 131072 && engine.c1_tree_max_pos() >= 65560) {
                test_positions.push_back(65534);  // Cross-65536 64K-segment streaming boundary!
            }
            if (cfg.max_seq_len >= 131072 && engine.c1_tree_max_pos() >= 122900) {
                test_positions.push_back(122880);  // 120K (120*1024) streaming + pruned L24..36!
            }
        }

        auto seed_at_pos = [&](int target_pos, int32_t& out_anchor) {
            engine.reset();
            if (target_pos <= 9000) {
                std::vector<int32_t> p(static_cast<size_t>(target_pos));
                for (int i = 0; i < target_pos; ++i) p[size_t(i)] = 100 + ((i * 53 + 7) % 4096);
                int rmin = 0;
                auto pf = engine.prefill_slot_range(0, p, 0, target_pos, rmin, false, false);
                out_anchor = pf.next_token;
            } else {
                const int pfx = 256;
                const int aligned = target_pos & ~255;
                const int rem = target_pos - aligned;
                std::vector<int32_t> p(static_cast<size_t>(pfx));
                for (int i = 0; i < pfx; ++i) p[size_t(i)] = 100 + ((i * 53 + 7) % 4096);
                int rmin = 0;
                auto pf = engine.prefill_slot_range(0, p, 0, pfx, rmin, false, false);
                if (aligned > pfx) engine.seed_long_ctx_kv_for_bench(0, pfx, aligned);
                if (rem > 0) {
                    std::vector<int32_t> p_full(static_cast<size_t>(target_pos));
                    for (int i = 0; i < target_pos; ++i) p_full[size_t(i)] = 100 + ((i * 53 + 7) % 4096);
                    pf = engine.prefill_slot_range(0, p_full, aligned, target_pos, rmin, false, false);
                }
                out_anchor = pf.next_token;
            }
            sync_c1_tok(out_anchor);
            sync_c1_g1_engram(target_pos);
        };

        auto diff_logits = [&](const std::vector<float>& a, const std::vector<float>& b,
                               int& out_diffs, float& out_max_abs, double& out_cos) {
            out_diffs = 0;
            out_max_abs = 0.0f;
            const auto st = compare_f32(a, b);
            out_max_abs = st.max_abs;
            out_cos = st.cos_sim;
            const size_t n = std::min(a.size(), b.size());
            for (size_t i = 0; i < n; ++i) {
                if (a[i] != b[i]) ++out_diffs;
            }
        };

        struct TopoCase {
            const char* name;
            int8_t par[6];
            int path[6];
            int path_len;
        };
        static constexpr TopoCase kCases6[] = {
            {"depth5_chain",   {-1, 0, 1, 2, 3, 4}, {0, 1, 2, 3, 4, 5}, 6},
            {"wide_star_s5",   {-1, 0, 0, 0, 0, 0}, {0, 5, 0, 0, 0, 0}, 2},
            {"fork_d2_0145",   {-1, 0, 1, 2, 1, 4}, {0, 1, 4, 5, 0, 0}, 4},
            {"fork_d3_0125",   {-1, 0, 1, 2, 3, 2}, {0, 1, 2, 5, 0, 0}, 4},
            {"legacy_b_045",   {-1, 0, 1, 2, 0, 4}, {0, 4, 5, 0, 0, 0}, 3},
        };

        if (rank == 0) {
            std::printf("[GEN-TREE] wide_support: N8=%d N12=%d (4c_cap_ok=%d)\n",
                        engine.c1_wide_supported(8) ? 1 : 0,
                        engine.c1_wide_supported(12) ? 1 : 0,
                        (!tp4 || is_dp2 || !engine.c1_wide_supported(12)) ? 1 : 0);
            if (tp4 && !is_dp2 && engine.c1_wide_supported(12)) {
                std::fprintf(stderr, "FATAL: 4-card MUST NEVER enable N=12!\n");
                all_ok = false;
            }
        }

        struct WideTopoCase {
            const char* name;
            int n_nodes;
            int8_t par[12];
            int path[12];
            int path_len;
        };
        static constexpr WideTopoCase kCasesWide8[] = {
            {"n8_star_s7",       8, {-1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {0, 7, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, 2},
            {"n8_fork_d2_01567", 8, {-1, 0, 1, 2, 3, 1, 5, 6, 0, 0, 0, 0}, {0, 1, 5, 6, 7, 0, 0, 0, 0, 0, 0, 0}, 5},
            {"n8_fork_d3_01267", 8, {-1, 0, 1, 2, 3, 4, 2, 6, 0, 0, 0, 0}, {0, 1, 2, 6, 7, 0, 0, 0, 0, 0, 0, 0}, 5},
        };
        static constexpr WideTopoCase kCasesWide12[] = {
            {"n12_star_s11",       12, {-1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {0, 11, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, 2},
            {"n12_fork_d2_0189ab", 12, {-1, 0, 1, 2, 3, 4, 0, 6, 1, 8, 9, 10}, {0, 1, 8, 9, 10, 11, 0, 0, 0, 0, 0, 0}, 6},
            {"n12_fork_d3_01279b", 12, {-1, 0, 1, 2, 3, 4, 0, 2, 3, 7, 1, 9}, {0, 1, 2, 7, 9, 11, 0, 0, 0, 0, 0, 0}, 6},
            {"n12_deep_chain11",   12, {-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10}, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 12},
            {"n12_deep_fork_d8",   12, {-1, 0, 1, 2, 0, 4, 2, 6, 7, 8, 9, 10}, {0, 1, 2, 6, 7, 8, 9, 10, 11, 0, 0, 0}, 9},
        };
        auto run_wide_case = [&](int pos0, const WideTopoCase& wc) {
            const int K = wc.n_nodes;
            const int32_t probe_tok = 777;
            int32_t anchor = 0;
            seed_at_pos(pos0, anchor);

            g2m::SpecTreeTopology tr;
            tr.n_nodes = K;
            tr.target_n = K;
            tr.is_gen_tree = true;
            const int32_t node_toks[12] = {anchor, 311, 422, 533, 644, 755, 866, 977, 1088, 1199, 1310, 1421};
            for (int t = 0; t < K; ++t) {
                tr.tok[t] = node_toks[t];
                tr.par[t] = wc.par[t];
            }
            tr.build_derived(pos0);

            // 1. Run wide arbitrary tree verify + capture leaf logits + commit + probe decode_step!
            (void)engine.dspark_verify_c1_gen_tree(tr, pos0, /*gather_sparse_topk=*/false);
            if (tp4 && in_g0) engine.gather_tp4_logits(0, K);
            std::vector<float> tr_node_logits;
            int32_t tr_cc[4] = {};
            std::vector<int32_t> tr_cb, tr_ci;
            const int leaf_slot = wc.path[wc.path_len - 1];
            if (rank == 0) {
                engine.download_slot_logits(leaf_slot, tr_node_logits);
                if (pos0 > 16384) engine.dump_c1_idx_state(leaf_slot, tr_cc, tr_cb, tr_ci);
            }
            coord.barrier();
            engine.dspark_commit_c1_gen_tree(pos0, tr, wc.path, wc.path_len);
            sync_c1_g1_engram(pos0 + wc.path_len);
            auto tr_probe = engine.decode_step(probe_tok, pos0 + wc.path_len, copy_lg);
            coord.barrier();

            // 2. Golden reference: EXACT T=6 linear dspark_verify_c1 along wc.path tokens (1 or 2 chunks) + commit + probe!
            int32_t anchor_ref = 0;
            seed_at_pos(pos0, anchor_ref);
            std::vector<float> ref_node_logits;
            int32_t ref_cc[4] = {};
            std::vector<int32_t> ref_cb, ref_ci;
            int ref_off = 0;
            while (ref_off < wc.path_len) {
                const int chunk = std::min(6, wc.path_len - ref_off);
                int32_t lin_toks[6] = {anchor_ref, 911, 922, 933, 944, 955};
                for (int k = 0; k < chunk; ++k) lin_toks[k] = tr.tok[wc.path[ref_off + k]];
                (void)engine.dspark_verify_c1(lin_toks, pos0 + ref_off, /*gather_sparse_topk=*/false, /*is_tree=*/false);
                const bool is_last_chunk = (ref_off + chunk == wc.path_len);
                if (is_last_chunk) {
                    if (tp4 && in_g0) engine.gather_tp4_logits(0, 6);
                    if (rank == 0) {
                        engine.download_slot_logits(chunk - 1, ref_node_logits);
                        if (pos0 > 16384) engine.dump_c1_idx_state(chunk - 1, ref_cc, ref_cb, ref_ci);
                    }
                }
                coord.barrier();
                engine.dspark_commit_c1(pos0 + ref_off, chunk);
                ref_off += chunk;
                sync_c1_g1_engram(pos0 + ref_off);
            }
            auto ref_probe = engine.decode_step(probe_tok, pos0 + wc.path_len, copy_lg);
            coord.barrier();

            if (rank == 0) {
                int n_diff_v = 0, n_diff_p = 0;
                float max_v = 0.0f, max_p = 0.0f;
                double cos_v = 0.0, cos_p = 0.0;
                diff_logits(tr_node_logits, ref_node_logits, n_diff_v, max_v, cos_v);
                diff_logits(tr_probe.logits, ref_probe.logits, n_diff_p, max_p, cos_p);
                const bool exact_v = (n_diff_v == 0 && max_v == 0.0f);
                const bool exact_p = (n_diff_p == 0 && max_p == 0.0f && tr_probe.next_token == ref_probe.next_token);
                const bool ok = exact_v && exact_p;
                std::printf("[GEN-TREE][pos=%d][%s] verify_leaf(s%d->%d): diff=%d/%zu max=%.6f cos=%.8f | "
                            "post_commit_probe(pos=%d): diff=%d/%zu max=%.6f cos=%.8f tok=%d/%d -> %s\n",
                            pos0, wc.name, leaf_slot, wc.path_len - 1,
                            n_diff_v, tr_node_logits.size(), max_v, cos_v,
                            pos0 + wc.path_len, n_diff_p, tr_probe.logits.size(), max_p, cos_p,
                            tr_probe.next_token, ref_probe.next_token,
                            ok ? "BIT_EXACT_PASS" : "FAIL");
                if (!ok && pos0 > 16384) {
                    int cb_diff = 0, ci_diff = 0;
                    const int nb_tr = std::clamp(tr_cc[0], 0, 2048);
                    const int nb_rf = std::clamp(ref_cc[0], 0, 2048);
                    for (int i = 0; i < std::min(nb_tr, nb_rf); ++i) cb_diff += (tr_cb[size_t(i)] != ref_cb[size_t(i)]);
                    for (int i = 0; i < 512; ++i) ci_diff += (tr_ci[size_t(i)] != ref_ci[size_t(i)]);
                    std::printf("    [DIAG] tr_cc=[%d,%d,%d,%d] ref_cc=[%d,%d,%d,%d] cb_diff=%d ci_diff=%d\n",
                                tr_cc[0], tr_cc[1], tr_cc[2], tr_cc[3],
                                ref_cc[0], ref_cc[1], ref_cc[2], ref_cc[3], cb_diff, ci_diff);
                    std::printf("    [DIAG] tr_cb_tail=[%d,%d,%d,%d,%d] ref_cb_tail=[%d,%d,%d,%d,%d]\n",
                                nb_tr>=5?tr_cb[size_t(nb_tr-5)]:-1, nb_tr>=4?tr_cb[size_t(nb_tr-4)]:-1,
                                nb_tr>=3?tr_cb[size_t(nb_tr-3)]:-1, nb_tr>=2?tr_cb[size_t(nb_tr-2)]:-1,
                                nb_tr>=1?tr_cb[size_t(nb_tr-1)]:-1,
                                nb_rf>=5?ref_cb[size_t(nb_rf-5)]:-1, nb_rf>=4?ref_cb[size_t(nb_rf-4)]:-1,
                                nb_rf>=3?ref_cb[size_t(nb_rf-3)]:-1, nb_rf>=2?ref_cb[size_t(nb_rf-2)]:-1,
                                nb_rf>=1?ref_cb[size_t(nb_rf-1)]:-1);
                    std::printf("    [DIAG] tr_ci_tail=[%d,%d,%d,%d,%d,%d,%d,%d] ref_ci_tail=[%d,%d,%d,%d,%d,%d,%d,%d]\n",
                                tr_ci[504], tr_ci[505], tr_ci[506], tr_ci[507], tr_ci[508], tr_ci[509], tr_ci[510], tr_ci[511],
                                ref_ci[504], ref_ci[505], ref_ci[506], ref_ci[507], ref_ci[508], ref_ci[509], ref_ci[510], ref_ci[511]);
                }
                if (!ok) all_ok = false;
            }
        };

        for (int pos0 : test_positions) {
            if (rank == 0) {
                std::printf("\n--- [GEN-TREE] Testing pos0 = %d ---\n", pos0);
            }
            const int32_t probe_tok = 777;
            for (const auto& tc : kCases6) {
                int32_t anchor = 0;
                seed_at_pos(pos0, anchor);

                g2m::SpecTreeTopology tr;
                tr.n_nodes = 6;
                tr.target_n = 6;
                tr.is_gen_tree = true;
                const int32_t node_toks[6] = {anchor, 311, 422, 533, 644, 755};
                for (int t = 0; t < 6; ++t) {
                    tr.tok[t] = node_toks[t];
                    tr.par[t] = tc.par[t];
                }
                tr.build_derived(pos0);

                // 1. Run general tree verify + capture leaf logits + commit along tc.path + probe decode_step!
                (void)engine.dspark_verify_c1_gen_tree(tr, pos0, /*gather_sparse_topk=*/false);
                if (tp4 && in_g0) engine.gather_tp4_logits(0, 6);
                std::vector<float> tr_node_logits;
                std::vector<float> tr_all_lg[6];
                int32_t tr_all_cc[6][4] = {};
                std::vector<int32_t> tr_all_cb[6], tr_all_ci[6];
                const int leaf_slot = tc.path[tc.path_len - 1];
                if (rank == 0) {
                    engine.download_slot_logits(leaf_slot, tr_node_logits);
                    if (pos0 >= 16376) {
                        for (int s = 0; s < 6; ++s) {
                            engine.download_slot_logits(s, tr_all_lg[s]);
                            engine.dump_c1_idx_state(s, tr_all_cc[s], tr_all_cb[s], tr_all_ci[s]);
                        }
                    }
                }
                coord.barrier();
                engine.dspark_commit_c1_gen_tree(pos0, tr, tc.path, tc.path_len);
                sync_c1_g1_engram(pos0 + tc.path_len);
                auto tr_probe = engine.decode_step(probe_tok, pos0 + tc.path_len, copy_lg);
                coord.barrier();

                // 2. Golden reference: exact same prefix + linear verify along tc.path tokens + commit + probe!
                int32_t anchor_ref = 0;
                seed_at_pos(pos0, anchor_ref);
                int32_t lin_toks[6] = {anchor_ref, 911, 922, 933, 944, 955};
                for (int k = 0; k < tc.path_len; ++k) lin_toks[k] = tr.tok[tc.path[k]];
                (void)engine.dspark_verify_c1(lin_toks, pos0, /*gather_sparse_topk=*/false, /*is_tree=*/false);
                if (tp4 && in_g0) engine.gather_tp4_logits(0, 6);
                std::vector<float> ref_node_logits;
                std::vector<float> ref_all_lg[6];
                int32_t ref_all_cc[6][4] = {};
                std::vector<int32_t> ref_all_cb[6], ref_all_ci[6];
                if (rank == 0) {
                    engine.download_slot_logits(tc.path_len - 1, ref_node_logits);
                    if (pos0 >= 16376) {
                        for (int s = 0; s < 6; ++s) {
                            engine.download_slot_logits(s, ref_all_lg[s]);
                            engine.dump_c1_idx_state(s, ref_all_cc[s], ref_all_cb[s], ref_all_ci[s]);
                        }
                    }
                }
                coord.barrier();
                engine.dspark_commit_c1(pos0, tc.path_len);
                sync_c1_g1_engram(pos0 + tc.path_len);
                auto ref_probe = engine.decode_step(probe_tok, pos0 + tc.path_len, copy_lg);
                coord.barrier();

                if (rank == 0) {
                    int n_diff_v = 0, n_diff_p = 0;
                    float max_v = 0.0f, max_p = 0.0f;
                    double cos_v = 0.0, cos_p = 0.0;
                    diff_logits(tr_node_logits, ref_node_logits, n_diff_v, max_v, cos_v);
                    diff_logits(tr_probe.logits, ref_probe.logits, n_diff_p, max_p, cos_p);
                    const bool exact_v = (n_diff_v == 0 && max_v == 0.0f);
                    const bool exact_p = (n_diff_p == 0 && max_p == 0.0f && tr_probe.next_token == ref_probe.next_token);
                    const bool ok = exact_v && exact_p;
                    std::printf("[GEN-TREE][pos=%d][%s] verify_leaf(s%d->%d): diff=%d/%zu max=%.6f cos=%.8f | "
                                "post_commit_probe(pos=%d): diff=%d/%zu max=%.6f cos=%.8f tok=%d/%d -> %s\n",
                                pos0, tc.name, leaf_slot, tc.path_len - 1,
                                n_diff_v, tr_node_logits.size(), max_v, cos_v,
                                pos0 + tc.path_len, n_diff_p, tr_probe.logits.size(), max_p, cos_p,
                                tr_probe.next_token, ref_probe.next_token,
                                ok ? "BIT_EXACT_PASS" : "FAIL");
                    if (!ok && pos0 >= 16376) {
                        for (int k = 0; k < tc.path_len; ++k) {
                            const int ts = tc.path[k];
                            int nd = 0; float mx = 0.0f; double cs = 0.0;
                            diff_logits(tr_all_lg[ts], ref_all_lg[k], nd, mx, cs);
                            int cbd = 0, cid = 0, has8191_tr = 0, has8191_rf = 0;
                            const int nbt = std::clamp(tr_all_cc[ts][0], 0, 2048);
                            const int nbr = std::clamp(ref_all_cc[k][0], 0, 2048);
                            for (int i = 0; i < nbt; ++i) if (tr_all_cb[ts][size_t(i)] == 8191) has8191_tr = 1;
                            for (int i = 0; i < nbr; ++i) if (ref_all_cb[k][size_t(i)] == 8191) has8191_rf = 1;
                            for (int i = 0; i < std::min(nbt, nbr); ++i) cbd += (tr_all_cb[ts][size_t(i)] != ref_all_cb[k][size_t(i)]);
                            for (int i = 0; i < 512; ++i) cid += (tr_all_ci[ts][size_t(i)] != ref_all_ci[k][size_t(i)]);
                            std::printf("    [SLOT k=%d ts=%d->rs=%d] lg_diff=%d max=%.6f cos=%.8f | cc=%d/%d cb_diff=%d ci_diff=%d has8191=%d/%d cb_tail=(%d,%d)/(%d,%d)\n",
                                        k, ts, k, nd, mx, cs, tr_all_cc[ts][0], ref_all_cc[k][0], cbd, cid, has8191_tr, has8191_rf,
                                        nbt>=2?tr_all_cb[ts][size_t(nbt-2)]:-1, nbt>=1?tr_all_cb[ts][size_t(nbt-1)]:-1,
                                        nbr>=2?ref_all_cb[k][size_t(nbr-2)]:-1, nbr>=1?ref_all_cb[k][size_t(nbr-1)]:-1);
                        }
                    }
                    if (!ok) all_ok = false;
                }
            }
            engine.reset();
            if (engine.c1_wide_supported(8) && engine.c1_tree_supported_for(0, pos0, 8)) {
                for (const auto& wc : kCasesWide8) run_wide_case(pos0, wc);
            }
            engine.reset();
            if (engine.c1_wide_supported(12) && engine.c1_tree_supported_for(0, pos0, 12)) {
                for (const auto& wc : kCasesWide12) run_wide_case(pos0, wc);
            }
        }

        // Live End-to-End Greedy 0Tr-FGCB-Tree Draft+Verify+Commit Parity (8 steps @ live_pos0!) + T=0.7 Stochastic Invariants
        {
            const int live_pos0 = (args.gen_tree_pos > 0) ? args.gen_tree_pos : 248;
            int32_t anc0 = 0;
            seed_at_pos(live_pos0, anc0);
            std::vector<int32_t> seq_tree = {anc0};
            int cur_pos = live_pos0;
            int tree_steps = 0, branch_wins = 0;
            for (int step = 0; step < 8; ++step) {
                g2m::SpecTreeTopology tr;
                engine.dspark_draft_c1_gen_tree(seq_tree.back(), cur_pos, 6, false, 0.0f, 0, 1.0f,
                                                nullptr, tr, nullptr, /*force_mode=*/0);
                // Broadcast rank 0 tree across all ranks!
                if (rank == 0) {
                    coord.board().bcast_i32[0] = tr.n_nodes;
                    coord.board().bcast_i32[1] = tr.is_gen_tree ? 1 : 0;
                    for (int i = 0; i < 6; ++i) {
                        coord.board().bcast_i32[2 + i] = tr.tok[i];
                        coord.board().bcast_i32[8 + i] = tr.par[i];
                    }
                }
                coord.barrier();
                tr.n_nodes = coord.board().bcast_i32[0];
                tr.target_n = 6;
                tr.is_gen_tree = (coord.board().bcast_i32[1] != 0);
                for (int i = 0; i < 6; ++i) {
                    tr.tok[i] = coord.board().bcast_i32[2 + i];
                    tr.par[i] = int8_t(coord.board().bcast_i32[8 + i]);
                }
                tr.build_derived(cur_pos);
                coord.barrier();

                sync_c1_g1_engram(cur_pos);
                auto vr = engine.dspark_verify_c1_gen_tree(tr, cur_pos, false);
                int32_t emitted[g2m::SpecTreeTopology::kMaxNodes]{};
                int path[g2m::SpecTreeTopology::kMaxNodes]{};
                int n_emit = 0;
                if (rank == 0) {
                    n_emit = g2m::verify_gen_tree_greedy(tr, vr.target_tokens.data(), emitted, path);
                    coord.board().bcast_i32[0] = n_emit;
                    for (int k = 0; k < n_emit; ++k) {
                        coord.board().bcast_i32[1 + k] = emitted[k];
                        coord.board().bcast_i32[16 + k] = path[k];
                    }
                }
                coord.barrier();
                n_emit = coord.board().bcast_i32[0];
                for (int k = 0; k < n_emit; ++k) {
                    emitted[k] = coord.board().bcast_i32[1 + k];
                    path[k] = coord.board().bcast_i32[16 + k];
                }
                coord.barrier();
                engine.dspark_commit_c1_gen_tree(cur_pos, tr, path, n_emit);
                if (tr.is_gen_tree) ++tree_steps;
                for (int k = 0; k < n_emit; ++k) {
                    if (path[k] != k) { ++branch_wins; break; }
                }
                for (int k = 0; k < n_emit; ++k) seq_tree.push_back(emitted[k]);
                cur_pos += n_emit;
            }

            // Golden reference 1: EXACT T=6 linear dspark_verify_c1(is_tree=false) token-by-token (MUST be 100% bit-exact!)
            int32_t anc_lin = 0;
            seed_at_pos(live_pos0, anc_lin);
            std::vector<int32_t> seq_lin_t6 = {anc_lin};
            const int n_gen = int(seq_tree.size()) - 1;
            for (int i = 0; i < n_gen; ++i) {
                sync_c1_g1_engram(live_pos0 + i);
                int32_t lin6[6] = {seq_lin_t6.back(), 11, 12, 13, 14, 15};
                auto vr_ref = engine.dspark_verify_c1(lin6, live_pos0 + i, false, /*is_tree=*/false);
                int32_t nt = vr_ref.target_tokens[0];
                sync_c1_tok(nt);
                engine.dspark_commit_c1(live_pos0 + i, 1);
                seq_lin_t6.push_back(nt);
            }
            // Golden reference 2: T=1 decode_step (diagnostic comparison)
            int32_t anc_t1 = 0;
            seed_at_pos(live_pos0, anc_t1);
            std::vector<int32_t> seq_lin_t1 = {anc_t1};
            for (int i = 0; i < n_gen; ++i) {
                sync_c1_g1_engram(live_pos0 + i);
                auto dr = engine.decode_step(seq_lin_t1.back(), live_pos0 + i, false);
                int32_t nt = dr.next_token;
                sync_c1_tok(nt);
                seq_lin_t1.push_back(nt);
            }
            // Stochastic T=0.7 live draft invariant check
            float u128[128];
            std::mt19937_64 s_rng(20261215ull);
            std::uniform_real_distribution<double> u01(0.0, 1.0);
            for (int i = 0; i < 128; ++i) u128[i] = float(u01(s_rng));
            g2m::SpecTreeTopology st_tr;
            g2m::DraftSparseDist st_q[g2m::SpecTreeTopology::kMaxNodes];
            engine.dspark_draft_c1_gen_tree(seq_lin_t6.back(), live_pos0 + n_gen, 6, true, 0.7f, 0, 0.95f,
                                            u128, st_tr, st_q, /*force_mode=*/0);
            coord.barrier();
            if (rank == 0) {
                bool seq_eq_t6 = (seq_tree == seq_lin_t6);
                int first_diff_t6 = -1, first_diff_t1 = -1;
                for (size_t i = 0; i < seq_tree.size(); ++i) {
                    if (first_diff_t6 < 0 && seq_tree[i] != seq_lin_t6[i]) first_diff_t6 = int(i);
                    if (first_diff_t1 < 0 && seq_tree[i] != seq_lin_t1[i]) first_diff_t1 = int(i);
                }
                bool stoch_ok = (st_tr.n_nodes >= 2 && st_tr.n_nodes <= 6 && st_tr.par[0] == -1);
                for (int u = 0; u < st_tr.n_nodes && stoch_ok; ++u) {
                    int ch[16]{};
                    const int nc = st_tr.children_of(u, ch);
                    if (nc > 0) {
                        double qsum = 0.0;
                        for (const auto& e : st_q[u].entries) qsum += double(e.second);
                        if (std::abs(qsum - 1.0) > 1e-3) stoch_ok = false;
                        for (int r = 0; r < nc; ++r) {
                            if (st_q[u].prob(st_tr.tok[ch[r]]) <= 0.0) stoch_ok = false;
                            for (int r2 = r + 1; r2 < nc; ++r2) {
                                if (st_tr.tok[ch[r]] == st_tr.tok[ch[r2]]) stoch_ok = false;
                            }
                        }
                    }
                }
                std::printf("[GEN-TREE][LIVE-E2E] linear_verify_parity=%s (first_diff_t6=%d, first_diff_t1=%d, gen=%d toks, 8 steps, avg=%.2f tok/step, tree_steps=%d, branch_wins=%d) | "
                            "stoch_T0.7_q_invariants=%s (N=%d max_d=%d)\n",
                            seq_eq_t6 ? "BIT_EXACT_PASS" : "FAIL", first_diff_t6, first_diff_t1,
                            n_gen, double(n_gen) / 8.0,
                            tree_steps, branch_wins,
                            stoch_ok ? "PASS" : "FAIL", st_tr.n_nodes, st_tr.max_depth());
                if (!seq_eq_t6 || !stoch_ok) all_ok = false;
            }

            // Live End-to-End Greedy & Stochastic Parity for wide N=8 (and 8c N=12)!
            std::vector<int> live_wide_ns;
            engine.reset();
            if (engine.c1_wide_supported(8) && engine.c1_tree_supported_for(0, live_pos0, 8)) live_wide_ns.push_back(8);
            if (engine.c1_wide_supported(12) && engine.c1_tree_supported_for(0, live_pos0, 12)) live_wide_ns.push_back(12);
            for (int wn : live_wide_ns) {
                int32_t anc_w = 0;
                seed_at_pos(live_pos0, anc_w);
                std::vector<int32_t> seq_w = {anc_w};
                int cur_p = live_pos0;
                int w_tree_steps = 0, w_branch_wins = 0;
                for (int step = 0; step < 8; ++step) {
                    g2m::SpecTreeTopology tr;
                    engine.dspark_draft_c1_gen_tree(seq_w.back(), cur_p, wn, false, 0.0f, 0, 1.0f,
                                                    nullptr, tr, nullptr, /*force_mode=*/0);
                    if (rank == 0) {
                        coord.board().bcast_i32[0] = tr.n_nodes;
                        coord.board().bcast_i32[1] = tr.is_gen_tree ? 1 : 0;
                        coord.board().bcast_i32[26] = tr.target_n;
                        for (int i = 0; i < tr.target_n && i < 12; ++i) {
                            coord.board().bcast_i32[2 + i] = tr.tok[i];
                            coord.board().bcast_i32[14 + i] = tr.par[i];
                        }
                    }
                    coord.barrier();
                    if (engine.is_dp2_tp4() && tr.target_n != coord.board().bcast_i32[26]) {
                        throw std::runtime_error("DP2xTP4 dspark_draft_c1_gen_tree target_n mismatch across groups: rank=" +
                                                 std::to_string(rank) + " got=" + std::to_string(tr.target_n) +
                                                 " r0=" + std::to_string(coord.board().bcast_i32[26]));
                    }
                    tr.n_nodes = coord.board().bcast_i32[0];
                    tr.target_n = coord.board().bcast_i32[26];
                    tr.is_gen_tree = (coord.board().bcast_i32[1] != 0);
                    for (int i = 0; i < tr.target_n && i < 12; ++i) {
                        tr.tok[i] = coord.board().bcast_i32[2 + i];
                        tr.par[i] = int8_t(coord.board().bcast_i32[14 + i]);
                    }
                    tr.build_derived(cur_p);
                    coord.barrier();

                    sync_c1_g1_engram(cur_p);
                    auto vr = engine.dspark_verify_c1_gen_tree(tr, cur_p, false);
                    int32_t emitted[g2m::SpecTreeTopology::kMaxNodes]{};
                    int path[g2m::SpecTreeTopology::kMaxNodes]{};
                    int n_emit = 0;
                    if (rank == 0) {
                        n_emit = g2m::verify_gen_tree_greedy(tr, vr.target_tokens.data(), emitted, path);
                        coord.board().bcast_i32[0] = n_emit;
                        for (int k = 0; k < n_emit; ++k) {
                            coord.board().bcast_i32[1 + k] = emitted[k];
                            coord.board().bcast_i32[16 + k] = path[k];
                        }
                    }
                    coord.barrier();
                    n_emit = coord.board().bcast_i32[0];
                    for (int k = 0; k < n_emit; ++k) {
                        emitted[k] = coord.board().bcast_i32[1 + k];
                        path[k] = coord.board().bcast_i32[16 + k];
                    }
                    coord.barrier();
                    engine.dspark_commit_c1_gen_tree(cur_p, tr, path, n_emit);
                    if (tr.is_gen_tree) ++w_tree_steps;
                    for (int k = 0; k < n_emit; ++k) {
                        if (path[k] != k) { ++w_branch_wins; break; }
                    }
                    for (int k = 0; k < n_emit; ++k) seq_w.push_back(emitted[k]);
                    cur_p += n_emit;
                }
                int32_t anc_wref = 0;
                seed_at_pos(live_pos0, anc_wref);
                std::vector<int32_t> seq_wref = {anc_wref};
                const int w_ngen = int(seq_w.size()) - 1;
                for (int i = 0; i < w_ngen; ++i) {
                    sync_c1_g1_engram(live_pos0 + i);
                    int32_t lin6[6] = {seq_wref.back(), 11, 12, 13, 14, 15};
                    auto vr_ref = engine.dspark_verify_c1(lin6, live_pos0 + i, false, /*is_tree=*/false);
                    int32_t nt = vr_ref.target_tokens[0];
                    sync_c1_tok(nt);
                    engine.dspark_commit_c1(live_pos0 + i, 1);
                    seq_wref.push_back(nt);
                }
                g2m::SpecTreeTopology wst_tr;
                g2m::DraftSparseDist wst_q[g2m::SpecTreeTopology::kMaxNodes];
                engine.dspark_draft_c1_gen_tree(seq_wref.back(), live_pos0 + w_ngen, wn, true, 0.7f, 0, 0.95f,
                                                u128, wst_tr, wst_q, /*force_mode=*/0);
                if (rank == 0) coord.board().bcast_i32[26] = wst_tr.target_n;
                coord.barrier();
                if (engine.is_dp2_tp4() && wst_tr.target_n != coord.board().bcast_i32[26]) {
                    throw std::runtime_error("DP2xTP4 stochastic dspark_draft_c1_gen_tree target_n mismatch across groups: rank=" +
                                             std::to_string(rank) + " got=" + std::to_string(wst_tr.target_n) +
                                             " r0=" + std::to_string(coord.board().bcast_i32[26]));
                }
                coord.barrier();
                if (rank == 0) {
                    const bool eq_w = (seq_w == seq_wref);
                    int fd_w = -1;
                    for (size_t i = 0; i < seq_w.size(); ++i) {
                        if (seq_w[i] != seq_wref[i]) { fd_w = int(i); break; }
                    }
                    bool wst_ok = (wst_tr.n_nodes >= 2 && wst_tr.n_nodes <= wn && wst_tr.par[0] == -1);
                    for (int u = 0; u < wst_tr.n_nodes && wst_ok; ++u) {
                        int ch[16]{};
                        const int nc = wst_tr.children_of(u, ch);
                        if (nc > 0) {
                            double qsum = 0.0;
                            for (const auto& e : wst_q[u].entries) qsum += double(e.second);
                            if (std::abs(qsum - 1.0) > 1e-3) wst_ok = false;
                            for (int r = 0; r < nc; ++r) {
                                if (wst_q[u].prob(wst_tr.tok[ch[r]]) <= 0.0) wst_ok = false;
                                for (int r2 = r + 1; r2 < nc; ++r2) {
                                    if (wst_tr.tok[ch[r]] == wst_tr.tok[ch[r2]]) wst_ok = false;
                                }
                            }
                        }
                    }
                    std::printf("[GEN-TREE][LIVE-E2E-N%d] linear_verify_parity=%s (first_diff=%d, gen=%d toks, 8 steps, avg=%.2f tok/step, tree_steps=%d, branch_wins=%d) | "
                                "stoch_T0.7_q_invariants=%s (N=%d max_d=%d)\n",
                                wn, eq_w ? "BIT_EXACT_PASS" : "FAIL", fd_w, w_ngen, double(w_ngen) / 8.0,
                                w_tree_steps, w_branch_wins,
                                wst_ok ? "PASS" : "FAIL", wst_tr.n_nodes, wst_tr.max_depth());
                    if (!eq_w || !wst_ok) all_ok = false;
                }
            }
        }

        if (rank == 0) {
            std::printf("=== Phase 8 W1 Arbitrary-Tree Gate OVERALL: %s ===\n", all_ok ? "BIT_EXACT_PASS" : "FAIL");
        }
        if (world_size > 1) {
            if (rank == 0) coord.board().bcast_i32[0] = all_ok ? 1 : 0;
            coord.barrier();
            all_ok = (coord.board().bcast_i32[0] != 0);
        }
        return all_ok ? 0 : 1;
    }

    // ---- Phase 9C Wave 9C-4A: Multi-Stream 0Tr-FGCB-Tree (B=4/8) Bit-Exactness Gate (--test-batch-tree-parity) ----
    if (args.test_batch_tree_parity) {
        if (rank == 0) {
            std::printf("\n=== Phase 9C W9C-4A Multi-Stream Tree Bit-Exactness Gate (W=%d tp=%d max_seq=%d max_slots=%d paged=%d) ===\n",
                        world_size, engine.tp_size(), cfg.max_seq_len, cfg.max_slots, engine.kv_paged_enabled() ? 1 : 0);
        }
        bool all_ok = true;
        auto diff_logits = [&](const std::vector<float>& a, const std::vector<float>& b,
                               int& out_diffs, float& out_max_abs, double& out_cos) {
            out_diffs = 0;
            out_max_abs = 0.0f;
            const auto st = compare_f32(a, b);
            out_max_abs = st.max_abs;
            out_cos = st.cos_sim;
            const size_t n = std::min(a.size(), b.size());
            for (size_t i = 0; i < n; ++i) {
                if (a[i] != b[i]) ++out_diffs;
            }
        };
        std::vector<int> batch_sizes = {4};
        if (cfg.max_slots >= 8) batch_sizes.push_back(8);

        std::vector<int> test_positions;
        if (args.gen_tree_pos > 0) {
            test_positions.push_back(args.gen_tree_pos);
        } else {
            const int cands[] = {248, 541, 8190, 16382, 122880, 999936};
            for (int p : cands) {
                if (p + 64 <= cfg.max_seq_len) test_positions.push_back(p);
            }
        }

        struct StreamSpec {
            const char* name;
            bool is_tree;
            bool active;
            int pos_off;
            int8_t par[6];
            int path[6];
            int path_len;
        };
        static constexpr StreamSpec kSpecs[8] = {
            {"fork_root",   true,  true,  0, {-1, 0, 0, 1, 2, 4}, {0, 2, 4, 5, 0, 0}, 4},
            {"fork_mid",    true,  true,  0, {-1, 0, 1, 2, 1, 4}, {0, 1, 4, 5, 0, 0}, 4},
            {"linear_mix",  false, true,  0, {-1, 0, 1, 2, 3, 4}, {0, 1, 2, 3, 0, 0}, 4},
            {"star_s5",     true,  true,  0, {-1, 0, 0, 0, 0, 0}, {0, 5, 0, 0, 0, 0}, 2},
            {"fork_d2_w1",  true,  true,  0, {-1, 0, 1, 1, 2, 3}, {0, 1, 3, 5, 0, 0}, 4},
            {"odd_pos_f",   true,  true,  1, {-1, 0, 0, 1, 2, 4}, {0, 2, 4, 5, 0, 0}, 4},
            {"commit1",     true,  true,  0, {-1, 0, 1, 2, 1, 4}, {0, 0, 0, 0, 0, 0}, 1},
            {"inactive_s7", false, false, 0, {-1, 0, 1, 2, 3, 4}, {0, 0, 0, 0, 0, 0}, 1},
        };

        auto seed_batch_slots = [&](int B_local, int base_pos, std::vector<int32_t>& out_anchors,
                                    std::vector<int32_t>& out_pos) {
            engine.reset();
            out_anchors.assign(size_t(B_local), 0);
            out_pos.assign(size_t(B_local), base_pos);
            for (int b = 0; b < B_local; ++b) {
                const int p_len = base_pos + kSpecs[b].pos_off;
                out_pos[size_t(b)] = p_len;
                const int sid = rank * B_local + b;
                if (p_len <= 9000) {
                    std::vector<int32_t> p(static_cast<size_t>(p_len));
                    for (int i = 0; i < p_len; ++i) p[size_t(i)] = 100 + ((i * 53 + sid * 17 + 7) % 4096);
                    int rmin = 0;
                    auto pf = engine.prefill_slot_range(b, p, 0, p_len, rmin, false, false);
                    out_anchors[size_t(b)] = pf.next_token;
                } else {
                    const int pfx = 256;
                    const int aligned = p_len & ~255;
                    const int rem = p_len - aligned;
                    std::vector<int32_t> p(static_cast<size_t>(pfx));
                    for (int i = 0; i < pfx; ++i) p[size_t(i)] = 100 + ((i * 53 + sid * 17 + 7) % 4096);
                    int rmin = 0;
                    auto pf = engine.prefill_slot_range(b, p, 0, pfx, rmin, false, false);
                    if (aligned > pfx) engine.seed_long_ctx_kv_for_bench(b, pfx, aligned);
                    if (rem > 0) {
                        std::vector<int32_t> p_full(static_cast<size_t>(p_len));
                        for (int i = 0; i < p_len; ++i) p_full[size_t(i)] = 100 + ((i * 53 + sid * 17 + 7) % 4096);
                        pf = engine.prefill_slot_range(b, p_full, aligned, p_len, rmin, false, false);
                    }
                    out_anchors[size_t(b)] = pf.next_token;
                }
            }
            coord.barrier();
        };

        for (int B_local : batch_sizes) {
            if (!engine.batch_tree_supported(B_local)) {
                if (rank == 0) std::printf("[BATCH-TREE][B=%d] batch_tree_supported=0 -> FAIL\n", B_local);
                all_ok = false;
                continue;
            }
            engine.prepare_dspark_dp(B_local);
            coord.barrier();

            for (int pos0 : test_positions) {
                if (rank == 0) {
                    std::printf("\n--- [BATCH-TREE] B=%d pos0=%d ---\n", B_local, pos0);
                }
                std::vector<int32_t> anc_tr, pos_tr;
                seed_batch_slots(B_local, pos0, anc_tr, pos_tr);

                std::vector<g2m::SpecTreeTopology> trees(static_cast<size_t>(B_local));
                std::vector<uint8_t> act_mask(size_t(B_local), 1);
                int paths[8][g2m::SpecTreeTopology::kMaxNodes] = {};
                std::vector<int32_t> comm(size_t(B_local), 1);
                std::vector<int32_t> probe_toks(size_t(B_local), 777);
                std::vector<int32_t> probe_pos(size_t(B_local), 0);

                for (int b = 0; b < B_local; ++b) {
                    const auto& sp = kSpecs[b];
                    act_mask[size_t(b)] = sp.active ? 1 : 0;
                    trees[size_t(b)].n_nodes = 6;
                    trees[size_t(b)].target_n = 6;
                    trees[size_t(b)].is_gen_tree = sp.is_tree;
                    const int32_t ntoks[6] = {anc_tr[size_t(b)], 311 + b * 13, 422 + b * 13, 533 + b * 13,
                                              644 + b * 13, 755 + b * 13};
                    for (int t = 0; t < 6; ++t) {
                        trees[size_t(b)].tok[t] = ntoks[t];
                        trees[size_t(b)].par[t] = sp.par[t];
                    }
                    trees[size_t(b)].build_derived(pos_tr[size_t(b)]);
                    comm[size_t(b)] = sp.active ? sp.path_len : 0;
                    for (int k = 0; k < sp.path_len; ++k) paths[b][k] = sp.path[k];
                    probe_toks[size_t(b)] = 777 + b * 29;
                    probe_pos[size_t(b)] = pos_tr[size_t(b)] + (sp.active ? sp.path_len : 0);
                }

                // 1. Multi-stream tree verify + download leaf logits + tree commit + decode_batch probe!
                (void)engine.dspark_verify_batch_gen_tree(
                    trees.data(), pos_tr.data(), B_local, act_mask.data(), nullptr, /*gather_sparse_topk=*/false);
                std::vector<std::vector<float>> tr_leaf_lg(static_cast<size_t>(B_local));
                if (rank == 0) {
                    for (int b = 0; b < B_local; ++b) {
                        if (!kSpecs[b].active) continue;
                        const int leaf_s = kSpecs[b].path[kSpecs[b].path_len - 1];
                        engine.download_slot_logits(b * 6 + leaf_s, tr_leaf_lg[size_t(b)]);
                    }
                }
                coord.barrier();
                engine.dspark_commit_batch_gen_tree(pos_tr.data(), trees.data(), paths, comm.data(), B_local);
                auto tr_probe = engine.decode_batch(probe_toks.data(), probe_pos.data(), B_local, false, nullptr);
                std::vector<std::vector<float>> tr_probe_lg(static_cast<size_t>(B_local));
                if (rank == 0) {
                    for (int b = 0; b < B_local; ++b) {
                        if (!kSpecs[b].active) continue;
                        engine.download_slot_logits(b, tr_probe_lg[size_t(b)]);
                    }
                }
                coord.barrier();

                // 2. Golden linear reference: identical seeded KV + linear dspark_verify_batch along each stream's path + commit + decode_batch probe!
                std::vector<int32_t> anc_ref, pos_ref;
                seed_batch_slots(B_local, pos0, anc_ref, pos_ref);
                std::vector<int32_t> lin_toks(size_t(B_local) * 6u, 0);
                for (int b = 0; b < B_local; ++b) {
                    const auto& sp = kSpecs[b];
                    const int32_t fill[6] = {anc_ref[size_t(b)], 911 + b, 922 + b, 933 + b, 944 + b, 955 + b};
                    for (int t = 0; t < 6; ++t) lin_toks[size_t(b) * 6u + size_t(t)] = fill[t];
                    if (sp.active) {
                        for (int k = 0; k < sp.path_len; ++k) {
                            lin_toks[size_t(b) * 6u + size_t(k)] = trees[size_t(b)].tok[sp.path[k]];
                        }
                    }
                }
                (void)engine.dspark_verify_batch(lin_toks.data(), pos_ref.data(), B_local, act_mask.data(), nullptr, 0);
                std::vector<std::vector<float>> ref_leaf_lg(static_cast<size_t>(B_local));
                if (rank == 0) {
                    for (int b = 0; b < B_local; ++b) {
                        if (!kSpecs[b].active) continue;
                        engine.download_slot_logits(b * 6 + (kSpecs[b].path_len - 1), ref_leaf_lg[size_t(b)]);
                    }
                }
                coord.barrier();
                engine.dspark_commit_batch(pos_ref.data(), comm.data(), B_local, 0);
                auto ref_probe = engine.decode_batch(probe_toks.data(), probe_pos.data(), B_local, false, nullptr);
                std::vector<std::vector<float>> ref_probe_lg(static_cast<size_t>(B_local));
                if (rank == 0) {
                    for (int b = 0; b < B_local; ++b) {
                        if (!kSpecs[b].active) continue;
                        engine.download_slot_logits(b, ref_probe_lg[size_t(b)]);
                    }
                }
                coord.barrier();

                if (rank == 0) {
                    for (int b = 0; b < B_local; ++b) {
                        if (!kSpecs[b].active) continue;
                        int nd_v = 0, nd_p = 0;
                        float mx_v = 0.0f, mx_p = 0.0f;
                        double cs_v = 0.0, cs_p = 0.0;
                        diff_logits(tr_leaf_lg[size_t(b)], ref_leaf_lg[size_t(b)], nd_v, mx_v, cs_v);
                        diff_logits(tr_probe_lg[size_t(b)], ref_probe_lg[size_t(b)], nd_p, mx_p, cs_p);
                        const bool exact_v = (nd_v == 0 && mx_v == 0.0f);
                        const bool exact_p = (nd_p == 0 && mx_p == 0.0f &&
                                              tr_probe.next_tokens[size_t(b)] == ref_probe.next_tokens[size_t(b)]);
                        const bool ok = exact_v && exact_p;
                        std::printf("[BATCH-TREE][B=%d pos=%d][s%d:%s] verify_leaf(n%d->%d): diff=%d/%zu max=%.6f cos=%.8f | "
                                    "post_commit_probe(pos=%d): diff=%d/%zu max=%.6f cos=%.8f tok=%d/%d -> %s\n",
                                    B_local, pos_tr[size_t(b)], b, kSpecs[b].name,
                                    kSpecs[b].path[kSpecs[b].path_len - 1], kSpecs[b].path_len - 1,
                                    nd_v, tr_leaf_lg[size_t(b)].size(), mx_v, cs_v,
                                    probe_pos[size_t(b)], nd_p, tr_probe_lg[size_t(b)].size(), mx_p, cs_p,
                                    tr_probe.next_tokens[size_t(b)], ref_probe.next_tokens[size_t(b)],
                                    ok ? "BIT_EXACT_PASS" : "FAIL");
                        if (!ok) all_ok = false;
                    }
                }
            }

            // 3. Live 4-step E2E drafter + verifier + committer parity (greedy T=0) & stochastic T=0.7 invariants!
            {
                const int live_pos0 = 256;
                std::vector<int32_t> anc_live, pos_live;
                seed_batch_slots(B_local, live_pos0, anc_live, pos_live);
                std::vector<std::vector<int32_t>> tree_seqs(static_cast<size_t>(B_local));
                for (int b = 0; b < B_local; ++b) tree_seqs[size_t(b)].push_back(anc_live[size_t(b)]);

                std::vector<uint8_t> is_st_z(size_t(B_local), 0);
                std::vector<float> temps_z(size_t(B_local), 0.0f);
                std::vector<int32_t> topks_z(size_t(B_local), 0);
                std::vector<float> topps_z(size_t(B_local), 1.0f);
                std::vector<g2m::SpecTreeTopology> trs(static_cast<size_t>(B_local));
                std::vector<std::array<g2m::DraftSparseDist, g2m::SpecTreeTopology::kMaxNodes>> qs(static_cast<size_t>(B_local));
                int live_tree_streams = 0, live_branch_wins = 0, tot_gen = 0;

                for (int st = 0; st < 4; ++st) {
                    engine.dspark_draft_batch_tree(
                        anc_live.data(), pos_live.data(), B_local,
                        is_st_z.data(), temps_z.data(), topks_z.data(), topps_z.data(), nullptr,
                        trs.data(), reinterpret_cast<g2m::DraftSparseDist (*)[g2m::SpecTreeTopology::kMaxNodes]>(qs.data()),
                        nullptr, /*force_mode=*/0);
                    auto vr = engine.dspark_verify_batch_gen_tree(trs.data(), pos_live.data(), B_local, nullptr, nullptr, false);
                    int paths[8][g2m::SpecTreeTopology::kMaxNodes] = {};
                    std::vector<int32_t> comm(size_t(B_local), 1);
                    for (int b = 0; b < B_local; ++b) {
                        int32_t emitted[g2m::SpecTreeTopology::kMaxNodes] = {};
                        const int n_emit = g2m::verify_gen_tree_greedy(
                            trs[size_t(b)], vr.target_tokens.data() + size_t(b) * 6u, emitted, paths[b]);
                        comm[size_t(b)] = n_emit;
                        for (int k = 0; k < n_emit; ++k) tree_seqs[size_t(b)].push_back(emitted[k]);
                        anc_live[size_t(b)] = emitted[n_emit - 1];
                        if (trs[size_t(b)].is_gen_tree) {
                            ++live_tree_streams;
                            if (n_emit >= 2 && paths[b][n_emit - 1] != n_emit - 1) ++live_branch_wins;
                        }
                        tot_gen += n_emit;
                    }
                    engine.dspark_commit_batch_gen_tree(pos_live.data(), trs.data(), paths, comm.data(), B_local);
                    for (int b = 0; b < B_local; ++b) pos_live[size_t(b)] += comm[size_t(b)];
                }

                // Compare every stream's generated tokens against EXACT T=6 linear dspark_verify_batch (comm=1/step)!
                std::vector<int32_t> anc_gold, pos_gold;
                seed_batch_slots(B_local, live_pos0, anc_gold, pos_gold);
                int max_len = 0;
                for (int b = 0; b < B_local; ++b) max_len = std::max(max_len, int(tree_seqs[static_cast<size_t>(b)].size()) - 1);
                if (world_size > 1) {
                    coord.board().bcast_i32[rank] = max_len;
                    coord.barrier();
                    for (int r = 0; r < world_size; ++r) max_len = std::max(max_len, int(coord.board().bcast_i32[r]));
                    coord.barrier();
                }
                std::vector<std::vector<int32_t>> gold_seqs(static_cast<size_t>(B_local));
                for (int b = 0; b < B_local; ++b) gold_seqs[size_t(b)].push_back(anc_gold[size_t(b)]);
                std::vector<int32_t> comm1(static_cast<size_t>(B_local), 1);
                std::vector<int32_t> lin_step_toks(static_cast<size_t>(B_local) * 6u, 0);
                for (int step = 0; step < max_len; ++step) {
                    for (int b = 0; b < B_local; ++b) {
                        lin_step_toks[size_t(b) * 6u + 0u] = anc_gold[size_t(b)];
                        for (int k = 1; k < 6; ++k) lin_step_toks[size_t(b) * 6u + size_t(k)] = 100 + k;
                    }
                    auto dr = engine.dspark_verify_batch(lin_step_toks.data(), pos_gold.data(), B_local, nullptr, nullptr, 0);
                    engine.dspark_commit_batch(pos_gold.data(), comm1.data(), B_local, 0);
                    for (int b = 0; b < B_local; ++b) {
                        const int32_t nt = dr.target_tokens[size_t(b) * 6u + 0u];
                        gold_seqs[size_t(b)].push_back(nt);
                        anc_gold[size_t(b)] = nt;
                        pos_gold[size_t(b)] += 1;
                    }
                }

                // Also test mixed greedy + stochastic T=0.7 drafting invariants in one call!
                std::vector<uint8_t> mix_st(size_t(B_local), 0);
                std::vector<float> mix_t(size_t(B_local), 0.0f);
                std::vector<int32_t> mix_k(size_t(B_local), 0);
                std::vector<float> mix_p(size_t(B_local), 1.0f);
                std::vector<float> mix_u(size_t(B_local) * 64u, 0.37f);
                for (int b = 0; b < B_local; ++b) {
                    if (b & 1) { mix_st[size_t(b)] = 1; mix_t[size_t(b)] = 0.7f; mix_p[size_t(b)] = 0.95f; }
                }
                engine.dspark_draft_batch_tree(
                    anc_gold.data(), pos_gold.data(), B_local,
                    mix_st.data(), mix_t.data(), mix_k.data(), mix_p.data(), mix_u.data(),
                    trs.data(), reinterpret_cast<g2m::DraftSparseDist (*)[g2m::SpecTreeTopology::kMaxNodes]>(qs.data()),
                    nullptr, /*force_mode=*/0);

                if (rank == 0) {
                    int tok_mismatches = 0;
                    for (int b = 0; b < B_local; ++b) {
                        for (size_t i = 0; i < tree_seqs[size_t(b)].size(); ++i) {
                            if (tree_seqs[size_t(b)][i] != gold_seqs[size_t(b)][i]) ++tok_mismatches;
                        }
                    }
                    bool st_ok = true;
                    for (int b = 0; b < B_local; ++b) {
                        const auto& tr = trs[size_t(b)];
                        if (tr.n_nodes != 6 || tr.par[0] != -1) st_ok = false;
                        for (int u = 1; u < tr.n_nodes; ++u) {
                            if (tr.par[u] < 0 || tr.par[u] >= u) st_ok = false;
                        }
                        if (mix_st[size_t(b)]) {
                            for (int u = 0; u < tr.n_nodes; ++u) {
                                int ch[6], nc = tr.children_of(u, ch);
                                if (nc > 0) {
                                    double psum = 0.0;
                                    for (const auto& e : qs[size_t(b)][u].entries) psum += double(e.second);
                                    if (psum <= 0.0 || psum > 1.005) st_ok = false;
                                    for (int r = 0; r < nc; ++r) {
                                        if (qs[size_t(b)][u].prob(tr.tok[ch[r]]) <= 0.0) st_ok = false;
                                        for (int r2 = r + 1; r2 < nc; ++r2) {
                                            if (tr.tok[ch[r]] == tr.tok[ch[r2]]) st_ok = false;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    const bool live_ok = (tok_mismatches == 0 && st_ok);
                    std::printf("[BATCH-TREE][LIVE-E2E B=%d] greedy_decode_parity=%s (mismatches=%d, gen=%d toks / %d streams, avg=%.2f tok/step, tree_streams=%d, branch_wins=%d) | "
                                "mixed_stoch_T0.7_invariants=%s\n",
                                B_local, tok_mismatches == 0 ? "BIT_EXACT_PASS" : "FAIL", tok_mismatches,
                                tot_gen, B_local * 4, double(tot_gen) / double(B_local * 4),
                                live_tree_streams, live_branch_wins,
                                st_ok ? "PASS" : "FAIL");
                    if (!live_ok) all_ok = false;
                }
            }
        }

        if (rank == 0) {
            std::printf("=== Phase 9C W9C-4A Multi-Stream Tree Gate OVERALL: %s ===\n", all_ok ? "BIT_EXACT_PASS" : "FAIL");
        }
        if (world_size > 1) {
            if (rank == 0) coord.board().bcast_i32[0] = all_ok ? 1 : 0;
            coord.barrier();
            all_ok = (coord.board().bcast_i32[0] != 0);
        }
        return all_ok ? 0 : 1;
    }

    // ---- Post-9 Stage P10-B2 Physical Dynamic-K Shrinking Silicon Parity Gate (--test-dyn-k-parity) ----
    if (args.test_dyn_k_parity) {
        Tokenizer tok(args.ckpt_dir + "/tokenizer.json");
        if (rank == 0) {
            std::printf("\n=== Physical Dynamic-K Shrinking Silicon Parity Gate (W=%d tp=%d max_seq=%d slots=%d) ===\n",
                        world_size, engine.tp_size(), cfg.max_seq_len, cfg.max_slots);
        }
        bool all_ok = true;
        const std::vector<int> b_list = {2, 4, 8, 16};
        std::vector<int> pos_list;
        if (args.gen_tree_pos > 0) {
            pos_list.push_back(args.gen_tree_pos);
        } else {
            for (int p : {248, 541, 8190, 16377, 122880}) {
                if (p + 128 < cfg.max_seq_len) pos_list.push_back(p);
            }
        }
        const int target_gen_toks = 14;
        const std::string p_seed[8] = {
            "Explain the key differences between B+ trees and LSM trees in high-write storage engines:\n",
            "Write a Python implementation of Dijkstra's shortest path algorithm using heapq:\n",
            "Derive the convergence rate of Nesterov accelerated gradient descent on convex objectives:\n",
            "Analyze TCP BBR congestion control and pacing behavior under shallow datacenter buffers:\n",
            "Implement a lock-free SPSC ring buffer in C++20 with acquire-release atomics:\n",
            "Describe PostgreSQL MVCC tuple visibility, vacuum freeze horizons, and WAL checkpoints:\n",
            "Compare speculative decoding draft-verify trade-offs across short and long contexts:\n",
            "Explain how sparse top-k attention indexers prune KV pages beyond 16K sequence length:\n",
        };
        auto make_prompt_n = [&](int sid, int len) {
            std::vector<int32_t> ids = tok.encode("Stream " + std::to_string(sid) + ": " + p_seed[size_t(sid) & 7u], true);
            const size_t base_n = std::max<size_t>(1, ids.size());
            while (int(ids.size()) < len) {
                ids.push_back(ids[ids.size() % base_n]);
            }
            ids.resize(size_t(len));
            return ids;
        };

        for (int B_local : b_list) {
            if (B_local > cfg.max_slots) continue;
            for (int target_pos : pos_list) {
                auto seed_batch = [&](std::vector<int32_t>& anchors, std::vector<int32_t>& npos_b) {
                    engine.reset();
                    anchors.assign(size_t(B_local), 0);
                    npos_b.assign(size_t(B_local), target_pos);
                    for (int b = 0; b < B_local; ++b) {
                        const int sid = engine.dp_rank() * 16 + b;
                        int rmin = 0;
                        if (target_pos <= 1024) {
                            auto pb = make_prompt_n(sid, target_pos);
                            auto rp = engine.prefill_slot_range(b, pb, 0, target_pos, rmin, false, false);
                            anchors[size_t(b)] = rp.next_token;
                        } else {
                            const int pfx = 256;
                            const int aligned = target_pos & ~255;
                            const int rem = target_pos - aligned;
                            auto pb = make_prompt_n(sid, pfx);
                            auto rp = engine.prefill_slot_range(b, pb, 0, pfx, rmin, false, false);
                            if (aligned > pfx) engine.seed_long_ctx_kv_for_bench(b, pfx, aligned);
                            if (rem > 0) {
                                auto pf = make_prompt_n(sid, target_pos);
                                rp = engine.prefill_slot_range(b, pf, aligned, target_pos, rmin, false, false);
                            }
                            anchors[size_t(b)] = rp.next_token;
                        }
                        npos_b[size_t(b)] = target_pos;
                    }
                    coord.barrier();
                };

                auto run_schedule = [&](const std::vector<int>& k_sched,
                                        std::vector<std::vector<int32_t>>& out_seq,
                                        std::vector<float>* step0_logits_out = nullptr) {
                    std::vector<int32_t> anchors, npos_b;
                    seed_batch(anchors, npos_b);
                    out_seq.assign(size_t(B_local), {});
                    for (int b = 0; b < B_local; ++b) out_seq[size_t(b)].push_back(anchors[size_t(b)]);
                    int step = 0;
                    while (true) {
                        bool done = true;
                        for (int b = 0; b < B_local; ++b) {
                            if (int(out_seq[size_t(b)].size()) < target_gen_toks) { done = false; break; }
                        }
                        if (world_size > 1) {
                            const int off = (step & 1) * 16;
                            coord.board().bcast_i32[off + rank] = done ? 1 : 0;
                            coord.barrier();
                            bool all_done = true;
                            for (int r = 0; r < world_size; ++r) {
                                if (coord.board().bcast_i32[off + r] == 0) { all_done = false; break; }
                            }
                            done = all_done;
                        }
                        if (done || step >= 32) break;
                        const int km = k_sched[size_t(step) % k_sched.size()];
                        if (km == -6 && engine.batch_tree_supported(B_local)) {
                            std::vector<uint8_t> is_st(size_t(B_local), 0);
                            std::vector<float> temps(size_t(B_local), 1.0f), topps(size_t(B_local), 1.0f);
                            std::vector<int32_t> topks(size_t(B_local), 0);
                            std::vector<g2m::SpecTreeTopology> trs(static_cast<size_t>(B_local));
                            engine.dspark_draft_batch_tree(anchors.data(), npos_b.data(), B_local,
                                                           is_st.data(), temps.data(), topks.data(), topps.data(),
                                                           nullptr, trs.data(), nullptr, nullptr, 0);
                            const auto vr = engine.dspark_verify_batch_gen_tree(trs.data(), npos_b.data(), B_local);
                            if (step == 0 && step0_logits_out) {
                                if (engine.tp4_dense_enabled()) engine.gather_tp4_logits(0, 6);
                                if (rank == 0) engine.download_slot_logits(0, *step0_logits_out);
                            }
                            std::vector<int32_t> comm(size_t(B_local), 1);
                            int paths[16][g2m::SpecTreeTopology::kMaxNodes] = {};
                            for (int b = 0; b < B_local; ++b) {
                                int32_t em[g2m::SpecTreeTopology::kMaxNodes] = {};
                                const int ne = g2m::verify_gen_tree_greedy(
                                    trs[size_t(b)], vr.target_tokens.data() + size_t(b) * 6u, em, paths[b]);
                                comm[size_t(b)] = ne;
                                for (int j = 0; j < ne; ++j) out_seq[size_t(b)].push_back(em[j]);
                                anchors[size_t(b)] = em[ne - 1];
                            }
                            engine.dspark_commit_batch_gen_tree(npos_b.data(), trs.data(), paths, comm.data(), B_local);
                            for (int b = 0; b < B_local; ++b) npos_b[size_t(b)] += comm[size_t(b)];
                        } else {
                            const int K = (km == -6) ? 6 : km;
                            Dsv41DraftResult dr;
                            if (K > 1) {
                                dr = engine.dspark_draft_batch(anchors.data(), npos_b.data(), B_local, 0, K - 1);
                            }
                            std::vector<int32_t> tk(size_t(B_local) * size_t(K), 0);
                            for (int b = 0; b < B_local; ++b) {
                                tk[size_t(b) * size_t(K)] = anchors[size_t(b)];
                                for (int k = 0; k < K - 1; ++k) {
                                    tk[size_t(b) * size_t(K) + 1u + size_t(k)] = dr.draft_tokens[size_t(b) * 5u + size_t(k)];
                                }
                            }
                            const auto vr = engine.dspark_verify_batch(tk.data(), npos_b.data(), B_local,
                                                                       nullptr, nullptr, 0, false, K);
                            if (step == 0 && step0_logits_out) {
                                if (engine.tp4_dense_enabled()) engine.gather_tp4_logits(0, K);
                                if (rank == 0) engine.download_slot_logits(0, *step0_logits_out);
                            }
                            std::vector<int32_t> comm(size_t(B_local), 1);
                            for (int b = 0; b < B_local; ++b) {
                                int acc = 0;
                                while (acc < K - 1 &&
                                       vr.target_tokens[size_t(b) * size_t(K) + size_t(acc)] == dr.draft_tokens[size_t(b) * 5u + size_t(acc)]) {
                                    ++acc;
                                }
                                comm[size_t(b)] = acc + 1;
                                for (int k = 0; k < acc; ++k) out_seq[size_t(b)].push_back(dr.draft_tokens[size_t(b) * 5u + size_t(k)]);
                                const int32_t last_t = vr.target_tokens[size_t(b) * size_t(K) + size_t(acc)];
                                out_seq[size_t(b)].push_back(last_t);
                                anchors[size_t(b)] = last_t;
                            }
                            engine.dspark_commit_batch(npos_b.data(), comm.data(), B_local, 0, K);
                            for (int b = 0; b < B_local; ++b) npos_b[size_t(b)] += comm[size_t(b)];
                        }
                        ++step;
                    }
                    coord.barrier();
                };

                std::vector<std::vector<int32_t>> gold;
                std::vector<float> gold_lg0;
                run_schedule({6}, gold, &gold_lg0);

                struct CaseSpec { const char* name; std::vector<int> sched; };
                std::vector<CaseSpec> cases = {
                    {"K6_repeat",     {6}},
                    {"K1_skip_draft", {1}},
                    {"K2_folded",     {2}},
                    {"K3_folded",     {3}},
                    {"K4_folded",     {4}},
                    {"dyn_6_3_1_2_4_1_6", {6, 3, 1, 2, 4, 1, 6}},
                };
                if (engine.batch_tree_supported(B_local)) {
                    cases.push_back({"dyn_tree_3_1_tree", {-6, 3, 1, -6, 1, 3, -6}});
                }

                for (const auto& cs : cases) {
                    std::vector<std::vector<int32_t>> got;
                    std::vector<float> got_lg0;
                    run_schedule(cs.sched, got, &got_lg0);
                    int mm = 0;
                    int checked = 0;
                    int first_b = -1, first_j = -1, first_g = -1, first_v = -1;
                    for (int b = 0; b < B_local; ++b) {
                        const int lim = std::min<int>({target_gen_toks, int(gold[size_t(b)].size()), int(got[size_t(b)].size())});
                        for (int j = 0; j < lim; ++j) {
                            ++checked;
                            if (gold[size_t(b)][size_t(j)] != got[size_t(b)][size_t(j)]) {
                                if (first_b < 0) {
                                    first_b = b; first_j = j;
                                    first_g = gold[size_t(b)][size_t(j)];
                                    first_v = got[size_t(b)][size_t(j)];
                                }
                                ++mm;
                            }
                        }
                    }
                    decltype(compare_f32(got_lg0, gold_lg0)) st0{};
                    if (rank == 0 && !gold_lg0.empty() && !got_lg0.empty()) {
                        st0 = compare_f32(got_lg0, gold_lg0);
                    }
                    if (mm > 0 && rank == 0) {
                        std::printf("  [DIAG r0 B=%d pos=%d %s] first_mm b=%d j=%d gold=%d got=%d (r0_mm=%d) s0_cos=%.6f s0_max=%.4f\n",
                                    B_local, target_pos, cs.name, first_b, first_j, first_g, first_v, mm,
                                    st0.cos_sim, st0.max_abs);
                    }
                    if (world_size > 1) {
                        coord.board().bcast_i32[rank] = mm;
                        coord.barrier();
                        int tot_mm = 0;
                        for (int r = 0; r < world_size; ++r) tot_mm += coord.board().bcast_i32[r];
                        mm = tot_mm;
                    }
                    if (mm != 0) all_ok = false;
                    if (rank == 0) {
                        const auto hb = engine.hbm_breakdown();
                        std::printf("[DYN-K-PARITY B=%2d pos=%6d %-18s] mismatches=%d/%d (r0_chk) s0_cos=%.6f s0_max=%.4f cp=%.2fMiB ev=%llu -> %s\n",
                                    B_local, target_pos, cs.name, mm, checked,
                                    st0.cos_sim, st0.max_abs,
                                    double(hb.code_pool_used_bytes) / double(1ull << 20),
                                    static_cast<unsigned long long>(engine.code_pool_eviction_count()),
                                    (mm == 0) ? "BIT_EXACT_PASS" : "FAIL");
                    }
                }
            }
        }
        if (rank == 0) {
            std::printf("=== Physical Dynamic-K Parity OVERALL: %s ===\n",
                        all_ok ? "BIT_EXACT_PASS" : "FAIL");
        }
        if (world_size > 1) {
            if (rank == 0) coord.board().bcast_i32[0] = all_ok ? 1 : 0;
            coord.barrier();
            all_ok = (coord.board().bcast_i32[0] != 0);
        }
        return all_ok ? 0 : 1;
    }

    // ---- Wave 3A Target 5 (P0-7): DP4xEP4 / DP8xEP8 Chunked 2x16 B=32 Draft + Folded K=3 Verify Parity Gate ----
    if (args.test_b32_dp) {
        if (cfg.max_slots < 32) {
            if (rank == 0) std::fprintf(stderr, "FATAL: --test-b32-dp requires --max-slots >= 32 (got %d)\n", cfg.max_slots);
            return 2;
        }
        Tokenizer tok(args.ckpt_dir + "/tokenizer.json");
        const int target_pos = (args.gen_tree_pos > 0) ? args.gen_tree_pos : 320;
        const int n_steps = 4;
        if (rank == 0) {
            std::printf("\n=== B=32 Chunked Draft + Folded K=3 Verify Parity Gate (W=%d tp=%d pos=%d slots=%d steps=%d) ===\n",
                        world_size, engine.tp_size(), target_pos, cfg.max_slots, n_steps);
        }
        const std::string p_seed[8] = {
            "Explain the key differences between B+ trees and LSM trees in high-write storage engines:\n",
            "Write a Python implementation of Dijkstra's shortest path algorithm using heapq:\n",
            "Derive the convergence rate of Nesterov accelerated gradient descent on convex objectives:\n",
            "Analyze TCP BBR congestion control and pacing behavior under shallow datacenter buffers:\n",
            "Implement a lock-free SPSC ring buffer in C++20 with acquire-release atomics:\n",
            "Describe PostgreSQL MVCC tuple visibility, vacuum freeze horizons, and WAL checkpoints:\n",
            "Compare speculative decoding draft-verify trade-offs across short and long contexts:\n",
            "Explain how sparse top-k attention indexers prune KV pages beyond 16K sequence length:\n",
        };
        auto make_prompt_n = [&](int sid, int len) {
            std::vector<int32_t> ids = tok.encode("Stream " + std::to_string(sid) + ": " + p_seed[size_t(sid) & 7u], true);
            const size_t base_n = std::max<size_t>(1, ids.size());
            while (int(ids.size()) < len) ids.push_back(ids[ids.size() % base_n]);
            ids.resize(size_t(len));
            return ids;
        };

        // 1) Gold reference via 2x B=16 (slot_base=0, K=3) for streams 0..15 and 16..31 on every rank!
        std::vector<int32_t> gold_draft_s0(32u * 2u, 0);
        std::vector<std::vector<int32_t>> gold_seq(32);
        std::vector<float> gold_lg16;
        for (int half = 0; half < 2; ++half) {
            engine.reset();
            std::vector<int32_t> anch(16, 0), npos(16, target_pos);
            for (int b = 0; b < 16; ++b) {
                const int sid = engine.dp_rank() * 32 + half * 16 + b;
                auto pb = make_prompt_n(sid, target_pos);
                int rmin = 0;
                auto rp = engine.prefill_slot_range(b, pb, 0, target_pos, rmin, false, false);
                anch[size_t(b)] = rp.next_token;
                gold_seq[size_t(half * 16 + b)].push_back(rp.next_token);
            }
            coord.barrier();
            for (int st = 0; st < n_steps; ++st) {
                const auto dr = engine.dspark_draft_batch(anch.data(), npos.data(), 16, 0, 2);
                if (st == 0) {
                    for (int b = 0; b < 16; ++b) {
                        gold_draft_s0[size_t((half * 16 + b) * 2 + 0)] = dr.draft_tokens[size_t(b * 5 + 0)];
                        gold_draft_s0[size_t((half * 16 + b) * 2 + 1)] = dr.draft_tokens[size_t(b * 5 + 1)];
                    }
                }
                std::vector<int32_t> tk(16u * 3u, 0);
                for (int b = 0; b < 16; ++b) {
                    tk[size_t(b * 3 + 0)] = anch[size_t(b)];
                    tk[size_t(b * 3 + 1)] = dr.draft_tokens[size_t(b * 5 + 0)];
                    tk[size_t(b * 3 + 2)] = dr.draft_tokens[size_t(b * 5 + 1)];
                }
                const auto vr = engine.dspark_verify_batch(tk.data(), npos.data(), 16, nullptr, nullptr, 0, false, 3);
                if (half == 1 && st == 0 && rank == 0) engine.download_slot_logits(0, gold_lg16);
                std::vector<int32_t> comm(16, 1);
                for (int b = 0; b < 16; ++b) {
                    int acc = 0;
                    while (acc < 2 && vr.target_tokens[size_t(b * 3 + acc)] == dr.draft_tokens[size_t(b * 5 + acc)]) ++acc;
                    comm[size_t(b)] = acc + 1;
                    for (int k = 0; k < acc; ++k) gold_seq[size_t(half * 16 + b)].push_back(dr.draft_tokens[size_t(b * 5 + k)]);
                    const int32_t lt = vr.target_tokens[size_t(b * 3 + acc)];
                    gold_seq[size_t(half * 16 + b)].push_back(lt);
                    anch[size_t(b)] = lt;
                }
                engine.dspark_commit_batch(npos.data(), comm.data(), 16, 0, 3);
                for (int b = 0; b < 16; ++b) npos[size_t(b)] += comm[size_t(b)];
            }
            coord.barrier();
        }

        // 2) Test B=32 (slots 0..31 simultaneously: 2x16 chunked draft + folded B_plan=16 K=3 verify/commit)!
        engine.reset();
        std::vector<int32_t> anch32(32, 0), npos32(32, target_pos);
        std::vector<std::vector<int32_t>> got_seq(32);
        for (int b = 0; b < 32; ++b) {
            const int sid = engine.dp_rank() * 32 + b;
            auto pb = make_prompt_n(sid, target_pos);
            int rmin = 0;
            auto rp = engine.prefill_slot_range(b, pb, 0, target_pos, rmin, false, false);
            anch32[size_t(b)] = rp.next_token;
            got_seq[size_t(b)].push_back(rp.next_token);
        }
        coord.barrier();

        int draft_mm_h0 = 0, draft_mm_h1 = 0, seq_mm_h0 = 0, seq_mm_h1 = 0, seq_chk = 0;
        std::vector<float> got_lg16;
        double sum_drf_ms = 0.0, sum_ver_ms = 0.0;
        for (int st = 0; st < n_steps; ++st) {
            const auto dr = engine.dspark_draft_batch(anch32.data(), npos32.data(), 32, 0, 2);
            sum_drf_ms += dr.draft_ms;
            if (st == 0) {
                for (int b = 0; b < 32; ++b) {
                    for (int k = 0; k < 2; ++k) {
                        if (dr.draft_tokens[size_t(b * 5 + k)] != gold_draft_s0[size_t(b * 2 + k)]) {
                            if (b < 16) ++draft_mm_h0; else ++draft_mm_h1;
                        }
                    }
                }
            }
            std::vector<int32_t> tk(32u * 3u, 0);
            for (int b = 0; b < 32; ++b) {
                tk[size_t(b * 3 + 0)] = anch32[size_t(b)];
                tk[size_t(b * 3 + 1)] = dr.draft_tokens[size_t(b * 5 + 0)];
                tk[size_t(b * 3 + 2)] = dr.draft_tokens[size_t(b * 5 + 1)];
            }
            const auto vr = engine.dspark_verify_batch(tk.data(), npos32.data(), 32, nullptr, nullptr, 0, false, 3);
            sum_ver_ms += vr.verify_ms;
            if (st == 0 && rank == 0) engine.download_slot_logits(16 * 3, got_lg16);
            std::vector<int32_t> comm(32, 1);
            for (int b = 0; b < 32; ++b) {
                int acc = 0;
                while (acc < 2 && vr.target_tokens[size_t(b * 3 + acc)] == dr.draft_tokens[size_t(b * 5 + acc)]) ++acc;
                comm[size_t(b)] = acc + 1;
                for (int k = 0; k < acc; ++k) got_seq[size_t(b)].push_back(dr.draft_tokens[size_t(b * 5 + k)]);
                const int32_t lt = vr.target_tokens[size_t(b * 3 + acc)];
                got_seq[size_t(b)].push_back(lt);
                anch32[size_t(b)] = lt;
            }
            engine.dspark_commit_batch(npos32.data(), comm.data(), 32, 0, 3);
            for (int b = 0; b < 32; ++b) npos32[size_t(b)] += comm[size_t(b)];
        }
        for (int b = 0; b < 32; ++b) {
            const size_t n = std::min(gold_seq[size_t(b)].size(), got_seq[size_t(b)].size());
            if (gold_seq[size_t(b)].size() != got_seq[size_t(b)].size()) {
                if (b < 16) ++seq_mm_h0; else ++seq_mm_h1;
            }
            for (size_t j = 0; j < n; ++j) {
                ++seq_chk;
                if (gold_seq[size_t(b)][j] != got_seq[size_t(b)][j]) {
                    if (b < 16) ++seq_mm_h0; else ++seq_mm_h1;
                }
            }
        }
        int down_mm = 0;
        {
            // 3) Scale-down parity check: B=32 (left cur_draft_slot_base=16) -> B=16 (must reset slot_base=0!).
            engine.reset();
            std::vector<int32_t> anch16(16, 0), npos16(16, target_pos);
            for (int b = 0; b < 16; ++b) {
                const int sid = engine.dp_rank() * 32 + b;
                auto pb = make_prompt_n(sid, target_pos);
                int rmin = 0;
                auto rp = engine.prefill_slot_range(b, pb, 0, target_pos, rmin, false, false);
                anch16[size_t(b)] = rp.next_token;
            }
            coord.barrier();
            const auto dr16 = engine.dspark_draft_batch(anch16.data(), npos16.data(), 16, 0, 2);
            for (int b = 0; b < 16; ++b) {
                for (int k = 0; k < 2; ++k) {
                    if (dr16.draft_tokens[size_t(b * 5 + k)] != gold_draft_s0[size_t(b * 2 + k)]) {
                        ++down_mm;
                    }
                }
            }
            coord.barrier();
        }
        int tot_d_h0 = draft_mm_h0, tot_d_h1 = draft_mm_h1, tot_s_h0 = seq_mm_h0, tot_s_h1 = seq_mm_h1, tot_down = down_mm;
        if (world_size > 1) {
            auto& b0 = coord.board().bcast_i32_banks[0];  // 128 int32 slots (W<=8 -> indices [0..39] strictly in-bounds)
            b0[rank] = draft_mm_h0;
            b0[8 + rank] = draft_mm_h1;
            b0[16 + rank] = seq_mm_h0;
            b0[24 + rank] = seq_mm_h1;
            b0[32 + rank] = down_mm;
            coord.barrier();
            tot_d_h0 = tot_d_h1 = tot_s_h0 = tot_s_h1 = tot_down = 0;
            for (int r = 0; r < world_size; ++r) {
                tot_d_h0 += b0[r];
                tot_d_h1 += b0[8 + r];
                tot_s_h0 += b0[16 + r];
                tot_s_h1 += b0[24 + r];
                tot_down += b0[32 + r];
            }
        }
        VecStats st16{};
        if (rank == 0 && !gold_lg16.empty() && !got_lg16.empty()) st16 = compare_f32(got_lg16, gold_lg16);
        const bool pass = (tot_d_h0 == 0 && tot_d_h1 == 0 && tot_s_h0 == 0 && tot_s_h1 == 0 && tot_down == 0);
        if (rank == 0) {
            const auto hb = engine.hbm_breakdown();
            std::printf("[B32-DP-PARITY W=%d C=%d] draft_mm=(h0:%d,h1:%d)/%d seq_mm=(h0:%d,h1:%d)/%d(r0) down16_mm=%d/%d slot16_cos=%.6f slot16_max=%.4f avg_drf=%.2fms avg_ver=%.2fms cp=%.2fMiB ev=%llu -> %s\n",
                        world_size, world_size * 32, tot_d_h0, tot_d_h1, world_size * 64,
                        tot_s_h0, tot_s_h1, seq_chk, tot_down, world_size * 32, st16.cos_sim, st16.max_abs,
                        sum_drf_ms / double(n_steps), sum_ver_ms / double(n_steps),
                        double(hb.code_pool_used_bytes) / double(1ull << 20),
                        static_cast<unsigned long long>(engine.code_pool_eviction_count()),
                        pass ? "BIT_EXACT_PASS" : "FAIL");
        }
        return pass ? 0 : 1;
    }

    // ---- Phase 4A Wave 3 Real-Silicon Gate (--test-w3-paged) ----
    if (args.test_w3_paged) {
        if (rank == 0) {
            const auto b0 = engine.kv_budget();
            std::printf("\n=== Paged KV Real-Silicon Gate (paged=%d frames=%d free=%d stage_max=%d) ===\n",
                        b0.paged_idx ? 1 : 0, b0.total_frames, b0.free_frames, b0.stage_max_seq);
        }
        bool all_ok = true;
        // 1. kv_move_slot(0, 1) + kv_move_slot(1, 0) bit-exactness across multi-page 9000-token context!
        const int test_len = std::min(9000, std::max(512, cfg.max_seq_len - 128)) & ~1;
        std::vector<int32_t> long_prompt(static_cast<size_t>(test_len));
        for (int i = 0; i < test_len; ++i) long_prompt[size_t(i)] = 100 + ((i * 37 + 13) % 4096);
        engine.reset();
        int rmin_ref = 0;
        auto ref_pf = engine.prefill_slot_range(0, long_prompt, 0, test_len, rmin_ref, false, copy_lg);
        const int32_t tok_ref0 = ref_pf.next_token;
        auto ref_d1 = engine.decode_step(tok_ref0, test_len, copy_lg);
        const int32_t tok_ref1 = ref_d1.next_token;
        auto ref_d2 = engine.decode_step(tok_ref1, test_len + 1, copy_lg);
        const int32_t tok_ref2 = ref_d2.next_token;
        coord.barrier();

        // Now repeat with kv_move_slot(0, 1) -> decode_batch on slot 1? -> kv_move_slot(1, 0) -> decode_step!
        engine.reset();
        const auto b_idle = engine.kv_budget();
        if (b_idle.paged_idx && b_idle.free_frames != b_idle.total_frames) {
            if (rank == 0) std::printf("[W3-GATE][FAIL] page leak after reset: free=%d total=%d\n", b_idle.free_frames, b_idle.total_frames);
            all_ok = false;
        }
        int rmin_mv = 0;
        auto mv_pf = engine.prefill_slot_range(0, long_prompt, 0, test_len, rmin_mv, false, copy_lg);
        engine.kv_move_slot(0, 1);
        engine.kv_move_slot(1, 0);
        auto mv_d1 = engine.decode_step(mv_pf.next_token, test_len, copy_lg);
        engine.kv_move_slot(0, 1);
        engine.kv_move_slot(1, 0);
        auto mv_d2 = engine.decode_step(mv_d1.next_token, test_len + 1, copy_lg);
        coord.barrier();
        const bool move_ok = (mv_pf.next_token == tok_ref0 && mv_d1.next_token == tok_ref1 && mv_d2.next_token == tok_ref2);
        if (rank == 0) {
            const auto st2 = compare_f32(mv_d2.logits, ref_d2.logits);
            std::printf("[W3-GATE] kv_move_slot (L=%d, cross-8192=%d): ref=[%d,%d,%d] got=[%d,%d,%d] cos=%.6f max_abs=%.3e -> %s\n",
                        test_len, (test_len > 8192) ? 1 : 0, tok_ref0, tok_ref1, tok_ref2,
                        mv_pf.next_token, mv_d1.next_token, mv_d2.next_token,
                        st2.cos_sim, st2.max_abs, (move_ok && st2.max_abs < 1e-3f) ? "PASS" : "FAIL");
            if (!move_ok || st2.max_abs >= 1e-3f) all_ok = false;
        }

        // 2. C1 Tree Branch B fixup crossing 8192-row page boundary (pos0 = 8190 -> Branch B rows 8194,8195 -> 8191,8192!)
        if (cfg.max_seq_len >= 16384 && engine.c1_tree_supported()) {
            const int tree_pos0 = 8190;
            std::vector<int32_t> p8190(static_cast<size_t>(tree_pos0));
            for (int i = 0; i < tree_pos0; ++i) p8190[size_t(i)] = 200 + ((i * 53 + 7) % 4096);
            engine.reset();
            int rmin_t = 0;
            auto pf_t = engine.prefill_slot_range(0, p8190, 0, tree_pos0, rmin_t, false, false);
            const int32_t anchor = pf_t.next_token;
            // Force a C1 Tree verify at pos0=8190 where Branch B wins (commit_branch=1, n_emit=3: anchor, b0, b1)!
            const int32_t b0 = 42, b1 = 99;
            int32_t tree_toks[6] = {anchor, 11, 12, 13, b0, b1};
            engine.prepare_dspark_c1();
            (void)engine.dspark_verify_c1(tree_toks, tree_pos0, /*gather_sparse_topk=*/false, /*is_tree=*/true);
            engine.dspark_commit_c1_tree(tree_pos0, /*n_emit=*/3, /*branch=*/1);
            // After Branch B fixup across page 0 <-> page 1, run decode_step at pos=8193 (feeding token b1=99? Wait: pos 8190=anchor, 8191=b0, 8192=b1 -> next pos=8193!)
            const int32_t probe_tok = 77;
            auto tree_d = engine.decode_step(probe_tok, tree_pos0 + 3, copy_lg);
            coord.barrier();

            // Golden reference: exact same p8190 prefix + linear dspark_verify_c1([anchor, b0, b1, ...]) + commit(3)
            // (exact same T=6 verify kernels; isolates paged c1_tree_fixup_b 8194..8195 -> 8191..8192 across 8192!)
            engine.reset();
            int rmin_rt = 0;
            (void)engine.prefill_slot_range(0, p8190, 0, tree_pos0, rmin_rt, false, false);
            int32_t lin_toks[6] = {anchor, b0, b1, 11, 12, 13};
            (void)engine.dspark_verify_c1(lin_toks, tree_pos0, /*gather_sparse_topk=*/false, /*is_tree=*/false);
            engine.dspark_commit_c1(tree_pos0, /*n_emit=*/3);
            auto ref_tree_d = engine.decode_step(probe_tok, tree_pos0 + 3, copy_lg);
            // Also run Branch A linear reference to prove cross-8192 Branch B fixup actually overwrote Branch A KV!
            engine.reset();
            int rmin_ra = 0;
            (void)engine.prefill_slot_range(0, p8190, 0, tree_pos0, rmin_ra, false, false);
            int32_t lin_a_toks[6] = {anchor, 11, 12, 13, 11, 12};
            (void)engine.dspark_verify_c1(lin_a_toks, tree_pos0, /*gather_sparse_topk=*/false, /*is_tree=*/false);
            engine.dspark_commit_c1(tree_pos0, /*n_emit=*/3);
            auto ref_bra_d = engine.decode_step(probe_tok, tree_pos0 + 3, copy_lg);
            coord.barrier();
            if (rank == 0) {
                const auto st_tr = compare_f32(tree_d.logits, ref_tree_d.logits);
                const auto st_ba = compare_f32(tree_d.logits, ref_bra_d.logits);
                const bool tr_ok = (tree_d.next_token == ref_tree_d.next_token) &&
                                   (st_tr.cos_sim > 0.975) && (st_tr.cos_sim > st_ba.cos_sim + 0.01);
                std::printf("[W3-GATE] C1 Tree Branch-B cross-8192 fixup (pos0=8190, 8194..8195->8191..8192): "
                            "refB=%d got=%d cosB=%.6f (vs refA=%d cosA=%.6f) -> %s\n",
                            ref_tree_d.next_token, tree_d.next_token, st_tr.cos_sim,
                            ref_bra_d.next_token, st_ba.cos_sim,
                            tr_ok ? "PASS" : "FAIL");
                if (!tr_ok) all_ok = false;
            }
        }

        // 3. Unaligned SP4 cross-page continuation (prefix 8100 -> append 4096 via SP4 idx_page_scatter across 8192!)
        //    Compare against exact same prefix 8100 + 16x 256-tok non-SP4 chunks (kv_commit_f4) followed by decode_step.
        if (cfg.max_seq_len >= 16384) {
            const int p1 = 8100, p2 = 4096;
            std::vector<int32_t> cont_p(static_cast<size_t>(p1 + p2));
            for (int i = 0; i < p1 + p2; ++i) cont_p[size_t(i)] = 300 + ((i * 71 + 19) % 4096);
            engine.reset();
            int rmin_c1 = 0;
            (void)engine.prefill_slot_range(0, cont_p, 0, p1, rmin_c1, false, false);
            auto res_c2 = engine.prefill_slot_range(0, cont_p, p1, p1 + p2, rmin_c1, false, copy_lg);
            auto dec_c2 = engine.decode_step(res_c2.next_token, p1 + p2, copy_lg);
            coord.barrier();

            engine.reset();
            int rmin_refc = 0;
            (void)engine.prefill_slot_range(0, cont_p, 0, p1, rmin_refc, false, false);
            Dsv41StepResult res_refc;
            for (int off = p1; off < p1 + p2; off += 256) {
                const bool want_lg = (off + 256 == p1 + p2) && copy_lg;
                res_refc = engine.prefill_slot_range(0, cont_p, off, off + 256, rmin_refc, false, want_lg);
            }
            auto dec_refc = engine.decode_step(res_refc.next_token, p1 + p2, copy_lg);
            coord.barrier();
            if (rank == 0) {
                const auto st_c = compare_f32(res_c2.logits, res_refc.logits);
                const auto st_dc = compare_f32(dec_c2.logits, dec_refc.logits);
                const bool cont_ok = (res_c2.next_token == res_refc.next_token) &&
                                     (dec_c2.next_token == dec_refc.next_token) &&
                                     (st_c.cos_sim > 0.99) && (st_dc.cos_sim > 0.995);
                std::printf("[W3-GATE] Unaligned SP4 cross-page continuation (%d+%d across 8192): "
                            "pf=%d/%d(cos=%.6f) dec=%d/%d(cos=%.6f) -> %s\n",
                            p1, p2, res_refc.next_token, res_c2.next_token, st_c.cos_sim,
                            dec_refc.next_token, dec_c2.next_token, st_dc.cos_sim,
                            cont_ok ? "PASS" : "FAIL");
                if (!cont_ok) all_ok = false;
            }
        }

        // 4. Real-silicon D2D collision evacuation (evac_moves > 0) bit-exactness proof!
        //    Strands slot 0's 7 multi-page idx_k frames inside the 1M PrefillStage high-end tail [f_beg .. P),
        //    triggers a real 1M PrefillStage borrow via Stream::copy_d2d_multi + idx_pt scatter, and verifies
        //    bit-exact decode logits on evacuated slot 0 + 0 frame leaks!
        const auto b_pre_ev = engine.kv_budget();
        if (b_pre_ev.paged_idx && b_pre_ev.stage_max_seq >= 524288 && cfg.max_slots >= 8) {
            const int stage_seq = b_pre_ev.stage_max_seq;
            const int stage_f = KvGeometry::stage_frames_for_tokens(stage_seq);
            const int f_beg = b_pre_ev.total_frames - stage_f;
            const int fill_pos = (stage_seq - 4096) & ~255;
            const int slot_ev = cfg.max_slots - 2;  // leave dummy_slot (max_slots-1) untouched
            std::vector<int32_t> p256(256);
            for (int i = 0; i < 256; ++i) p256[size_t(i)] = 500 + ((i * 29 + 3) % 2048);

            engine.reset();
            int n_fill = 0;
            for (int s = 1; s < slot_ev; ++s) {
                if (engine.kv_budget().used_idx_frames >= f_beg + 8) break;
                int rmin_f = 0;
                (void)engine.prefill_slot_range(s, p256, 0, 256, rmin_f, false, false);
                engine.seed_long_ctx_kv_for_bench(s, 256, fill_pos);
                n_fill = s;
            }
            // Prefill slot 0 (9000 tokens = 7 idx_k frames) strictly above f_beg!
            int rmin_ev0 = 0;
            auto ev_pf = engine.prefill_slot_range(0, long_prompt, 0, test_len, rmin_ev0, false, copy_lg);
            // Release all filler slots 1..n_fill so low frames [0..f_beg) become free while slot 0 stays stranded high!
            for (int s = 1; s <= n_fill; ++s) engine.kv_release(s);
            const auto b_stranded = engine.kv_budget();
            const uint64_t evac_before = b_stranded.total_evac_moves;

            // Borrow full stage_seq PrefillStage on slot_ev (only run first 256-tok slice -> triggers D2D evac!)
            std::vector<int32_t> big_p(size_t(stage_seq), 512);
            int rmin_big = 0;
            (void)engine.prefill_slot_range(slot_ev, big_p, 0, 256, rmin_big, false, false);
            const auto b_mid = engine.kv_budget();
            const uint64_t evac_delta = b_mid.total_evac_moves - evac_before;
            const bool stage_hit = (b_mid.stage_frames == stage_f);
            engine.kv_release(slot_ev);

            // Decode evacuated slot 0 and verify bit-exact match against un-evacuated golden ref_d1 / ref_d2!
            auto ev_d1 = engine.decode_step(ev_pf.next_token, test_len, copy_lg);
            auto ev_d2 = engine.decode_step(ev_d1.next_token, test_len + 1, copy_lg);
            coord.barrier();
            if (rank == 0) {
                const int min_evac = KvGeometry::pages_for_tokens(test_len);
                const auto st_ev = compare_f32(ev_d2.logits, ref_d2.logits);
                const bool ev_ok = (b_stranded.low_watermark > f_beg) && stage_hit &&
                                   (evac_delta >= uint64_t(min_evac)) &&
                                   (ev_pf.next_token == tok_ref0) && (ev_d1.next_token == tok_ref1) &&
                                   (ev_d2.next_token == tok_ref2) && (st_ev.max_abs < 1e-3f);
                std::printf("[W3-GATE] Real-silicon D2D collision evac (f_beg=%d stranded_wm=%d stage_f=%d evac_moves=%llu/%d): "
                            "ref=[%d,%d,%d] got=[%d,%d,%d] cos=%.6f max_abs=%.3e -> %s\n",
                            f_beg, b_stranded.low_watermark, b_mid.stage_frames,
                            static_cast<unsigned long long>(evac_delta), min_evac,
                            tok_ref0, tok_ref1, tok_ref2,
                            ev_pf.next_token, ev_d1.next_token, ev_d2.next_token,
                            st_ev.cos_sim, st_ev.max_abs, ev_ok ? "PASS" : "FAIL");
                if (!ev_ok) all_ok = false;
            }
        }

        // 5. Clean kv_release 0-leak check
        engine.kv_release(0);
        engine.kv_release(1);
        coord.barrier();
        const auto b_end = engine.kv_budget();
        if (b_end.paged_idx && (b_end.free_frames != b_end.total_frames || b_end.used_idx_frames != 0 ||
                                b_end.solo_frames != 0 || b_end.stage_frames != 0)) {
            if (rank == 0) {
                std::printf("[W3-GATE][FAIL] resource leak after kv_release: free=%d/%d idx=%d solo=%d stage=%d\n",
                            b_end.free_frames, b_end.total_frames, b_end.used_idx_frames,
                            b_end.solo_frames, b_end.stage_frames);
            }
            all_ok = false;
        } else if (rank == 0) {
            std::printf("[W3-GATE] Zero-leak page pool check: free=%d/%d evac=%llu stage_borrows=%llu -> PASS\n",
                        b_end.free_frames, b_end.total_frames,
                        static_cast<unsigned long long>(b_end.total_evac_moves),
                        static_cast<unsigned long long>(b_end.stage_borrows));
        }
        return all_ok ? 0 : 1;
    }

    if (args.test_w3_kc2) {
        auto kc2_now_ms = []() -> double {
            return std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now().time_since_epoch())
                .count();
        };
        auto calc_mean_std = [](const std::vector<double>& v, double& mean, double& sd) {
            mean = 0.0;
            for (double x : v) mean += x;
            mean /= std::max<size_t>(1, v.size());
            double var = 0.0;
            for (double x : v) var += (x - mean) * (x - mean);
            sd = (v.size() > 1) ? std::sqrt(var / double(v.size() - 1)) : 0.0;
        };
        auto fnv_mix = [](uint64_t h, int32_t x) -> uint64_t {
            h ^= uint64_t(uint32_t(x));
            return h * 1099511628211ull;
        };
        const int kTargetPos = std::min(122880, (args.max_seq_len - 512) & ~255);
        std::vector<int32_t> p256(256);
        for (int i = 0; i < 256; ++i) p256[size_t(i)] = 1000 + ((i * 73 + 19) % 20000);

        if (rank == 0) {
            const auto b0 = engine.kv_budget();
            std::printf("\n=== Phase 4A W3 KC-2 Direct Benchmark (pos=%d, paged=%d, frames=%d/%d, max_seq=%d, slots=%d) ===\n",
                        kTargetPos, b0.paged_idx ? 1 : 0, b0.free_frames, b0.total_frames, cfg.max_seq_len, cfg.max_slots);
        }

        // ---- 1. 120K C1 (DSpark + Pure Decode), 3x repeats ----
        std::vector<double> c1_spec_p50s, c1_spec_means, c1_pure_p50s;
        std::vector<uint64_t> c1_hashes;
        for (int rep = 0; rep < 3; ++rep) {
            engine.reset();
            engine.prepare_dspark_c1();
            coord.barrier();
            auto rp = engine.prefill(p256, false, nullptr);
            engine.seed_long_ctx_kv_for_bench(0, 256, kTargetPos);
            coord.barrier();
            int32_t anchor = rp.next_token;
            int npos = kTargetPos;
            auto do_c1_step = [&](double& dr_ms, double& vr_ms, double& tot_ms, uint64_t& h) -> int {
                const auto dr = engine.dspark_draft_c1(anchor, npos);
                int32_t toks6[6] = {anchor, dr.draft_tokens[0], dr.draft_tokens[1],
                                    dr.draft_tokens[2], dr.draft_tokens[3], dr.draft_tokens[4]};
                const auto vr = engine.dspark_verify_c1(toks6, npos);
                int acc = 0;
                while (acc < 5 && vr.target_tokens[size_t(acc)] == dr.draft_tokens[size_t(acc)]) ++acc;
                const int comm_n = acc + 1;
                const double tc0 = kc2_now_ms();
                engine.dspark_commit_c1(npos, comm_n);
                const double tc_ms = kc2_now_ms() - tc0;
                for (int j = 0; j < acc; ++j) h = fnv_mix(h, dr.draft_tokens[size_t(j)]);
                anchor = vr.target_tokens[size_t(acc)];
                h = fnv_mix(h, anchor);
                npos += comm_n;
                dr_ms = dr.draft_ms;
                vr_ms = vr.verify_ms;
                tot_ms = dr.draft_ms + vr.verify_ms + tc_ms;
                return comm_n;
            };
            double dm = 0, vm = 0, tm = 0;
            uint64_t h = 14695981039346656037ull;
            for (int w = 0; w < 2; ++w) (void)do_c1_step(dm, vm, tm, h);
            coord.barrier();
            std::vector<double> ts;
            ts.reserve(16);
            double sum_dr = 0, sum_vr = 0, sum_t = 0;
            int tot_toks = 0;
            for (int st = 0; st < 16; ++st) {
                tot_toks += do_c1_step(dm, vm, tm, h);
                sum_dr += dm; sum_vr += vm; sum_t += tm;
                ts.push_back(tm);
            }
            coord.barrier();
            std::sort(ts.begin(), ts.end());
            const double p50 = ts[ts.size() / 2];
            const double mean_s = sum_t / double(ts.size());
            // Pure decode_step (16 steps)
            anchor = engine.decode_step(anchor, npos++, false, nullptr).next_token;
            coord.barrier();
            std::vector<double> dms;
            dms.reserve(16);
            for (int st = 0; st < 16; ++st) {
                auto rd = engine.decode_step(anchor, npos++, false, nullptr);
                anchor = rd.next_token;
                h = fnv_mix(h, anchor);
                dms.push_back(rd.step_ms);
            }
            coord.barrier();
            std::sort(dms.begin(), dms.end());
            const double pure_p50 = dms[dms.size() / 2];
            c1_spec_p50s.push_back(p50);
            c1_spec_means.push_back(mean_s);
            c1_pure_p50s.push_back(pure_p50);
            c1_hashes.push_back(h);
            if (rank == 0) {
                std::printf("  [W3-KC2 C1 rep %d/3] spec_p50=%.3fms spec_mean=%.3fms (dr=%.2f vr=%.2f avg_tok=%.2f) pure_p50=%.3fms hash=%016llx\n",
                            rep + 1, p50, mean_s, sum_dr / 16.0, sum_vr / 16.0, double(tot_toks) / 16.0,
                            pure_p50, static_cast<unsigned long long>(h));
            }
        }
        if (rank == 0) {
            double m1, s1, m2, s2, m3, s3;
            calc_mean_std(c1_spec_p50s, m1, s1);
            calc_mean_std(c1_spec_means, m2, s2);
            calc_mean_std(c1_pure_p50s, m3, s3);
            std::printf("  [W3-KC2 C1 SUMMARY] spec_p50=%.3f +/- %.3fms (2s=%.3f) | spec_mean=%.3f +/- %.3fms | pure_p50=%.3f +/- %.3fms (2s=%.3f) | hash=%016llx\n",
                        m1, s1, 2.0 * s1, m2, s2, m3, s3, 2.0 * s3, static_cast<unsigned long long>(c1_hashes[0]));
        }

        // ---- 2. 120K C16 (ALL 16 slots simultaneously resident at 120K = 1.966M active tokens!), 3x repeats ----
        const int B16 = std::min(16, cfg.max_slots);
        std::vector<double> c16_p50s, c16_means;
        std::vector<uint64_t> c16_hashes;
        for (int rep = 0; rep < 3; ++rep) {
            engine.reset();
            engine.prepare_dspark_dp(B16);
            coord.barrier();
            std::vector<int32_t> anch(static_cast<size_t>(B16), 0);
            std::vector<int32_t> npos(static_cast<size_t>(B16), static_cast<int32_t>(kTargetPos));
            for (int b = 0; b < B16; ++b) {
                std::vector<int32_t> pb = p256;
                pb[0] = 1000 + b * 37;
                pb[1] = 2000 + b * 53;
                auto rpb = engine.prefill_slot(b, pb, /*dp_mode=*/!tp4, false, nullptr);
                engine.seed_long_ctx_kv_for_bench(b, 256, kTargetPos);
                anch[size_t(b)] = rpb.next_token;
            }
            coord.barrier();
            auto do_c16_step = [&](double& dr_ms, double& vr_ms, double& tot_ms, uint64_t& h) -> double {
                const auto dr = engine.dspark_draft_batch(anch.data(), npos.data(), B16);
                std::vector<int32_t> toks6(size_t(B16) * 6u);
                for (int b = 0; b < B16; ++b) {
                    toks6[size_t(b) * 6u] = anch[size_t(b)];
                    for (int k = 0; k < 5; ++k) toks6[size_t(b) * 6u + 1u + size_t(k)] = dr.draft_tokens[size_t(b) * 5u + size_t(k)];
                }
                const auto vr = engine.dspark_verify_batch(toks6.data(), npos.data(), B16);
                std::vector<int32_t> comm_v(size_t(B16), 1);
                int sum_comm = 0;
                for (int b = 0; b < B16; ++b) {
                    int acc = 0;
                    while (acc < 5 && vr.target_tokens[size_t(b) * 6u + size_t(acc)] == dr.draft_tokens[size_t(b) * 5u + size_t(acc)]) ++acc;
                    comm_v[size_t(b)] = acc + 1;
                    sum_comm += acc + 1;
                    for (int j = 0; j < acc; ++j) h = fnv_mix(h, dr.draft_tokens[size_t(b) * 5u + size_t(j)]);
                    anch[size_t(b)] = vr.target_tokens[size_t(b) * 6u + size_t(acc)];
                    h = fnv_mix(h, anch[size_t(b)]);
                }
                const double tc0 = kc2_now_ms();
                engine.dspark_commit_batch(npos.data(), comm_v.data(), B16);
                const double tc_ms = kc2_now_ms() - tc0;
                for (int b = 0; b < B16; ++b) npos[size_t(b)] += comm_v[size_t(b)];
                dr_ms = dr.draft_ms;
                vr_ms = vr.verify_ms;
                tot_ms = dr.draft_ms + vr.verify_ms + tc_ms;
                return double(sum_comm) / double(B16);
            };
            double dm = 0, vm = 0, tm = 0;
            uint64_t h = 14695981039346656037ull;
            for (int w = 0; w < 2; ++w) (void)do_c16_step(dm, vm, tm, h);
            coord.barrier();
            const auto b_live = engine.kv_budget();
            std::vector<double> ts;
            ts.reserve(12);
            double sum_dr = 0, sum_vr = 0, sum_t = 0, sum_at = 0;
            for (int st = 0; st < 12; ++st) {
                sum_at += do_c16_step(dm, vm, tm, h);
                sum_dr += dm; sum_vr += vm; sum_t += tm;
                ts.push_back(tm);
            }
            coord.barrier();
            std::sort(ts.begin(), ts.end());
            const double p50 = ts[ts.size() / 2];
            const double mean_s = sum_t / double(ts.size());
            c16_p50s.push_back(p50);
            c16_means.push_back(mean_s);
            c16_hashes.push_back(h);
            if (rank == 0) {
                std::printf("  [W3-KC2 C%d rep %d/3] p50=%.3fms mean=%.3fms (dr=%.2f vr=%.2f avg_tok=%.2f) used_idx=%d/%d hash=%016llx\n",
                            B16, rep + 1, p50, mean_s, sum_dr / 12.0, sum_vr / 12.0, sum_at / 12.0,
                            b_live.used_idx_frames, b_live.total_frames, static_cast<unsigned long long>(h));
            }
            for (int b = 0; b < B16; ++b) engine.kv_release(b);
            coord.barrier();
        }
        if (rank == 0) {
            double m1, s1, m2, s2;
            calc_mean_std(c16_p50s, m1, s1);
            calc_mean_std(c16_means, m2, s2);
            std::printf("  [W3-KC2 C%d SUMMARY] p50=%.3f +/- %.3fms (2s=%.3f) | mean=%.3f +/- %.3fms (2s=%.3f) | hash=%016llx\n",
                        B16, m1, s1, 2.0 * s1, m2, s2, 2.0 * s2, static_cast<unsigned long long>(c16_hashes[0]));
        }

        // ---- 3. Optional 1M KC-1 Real-Silicon Capacity Proof (16x512K = 8.38M live + 9x1M = 9.43M reserved) ----
        bool cap_ok = true;
        if (cfg.max_seq_len >= 1048576 && engine.kv_paged_enabled() && cfg.max_slots >= 16) {
            engine.reset();
            coord.barrier();
            // 3a: Live 16 x 524,032 = 8,384,512 active tokens mapped into Gaudi2 HBM + real 16-slot verify step!
            const int kPos512k = 524032;
            std::vector<int32_t> anch(16, 0), npos(16, kPos512k);
            for (int b = 0; b < 16; ++b) {
                if (!engine.kv_reserve(b, 524288)) cap_ok = false;
                auto rpb = engine.prefill_slot(b, p256, /*dp_mode=*/!tp4, false, nullptr);
                engine.seed_long_ctx_kv_for_bench(b, 256, kPos512k);
                anch[size_t(b)] = rpb.next_token;
            }
            coord.barrier();
            const auto b_8m = engine.kv_budget();
            const auto dr8 = engine.dspark_draft_batch(anch.data(), npos.data(), 16);
            std::vector<int32_t> t6(16 * 6);
            for (int b = 0; b < 16; ++b) {
                t6[size_t(b) * 6u] = anch[size_t(b)];
                for (int k = 0; k < 5; ++k) t6[size_t(b) * 6u + 1u + size_t(k)] = dr8.draft_tokens[size_t(b) * 5u + size_t(k)];
            }
            const auto vr8 = engine.dspark_verify_batch(t6.data(), npos.data(), 16);
            coord.barrier();
            if (rank == 0) {
                std::printf("  [W3-KC1 LIVE 16x512K = 8.38M tokens] used_idx=%d/%d free=%d host_priv=%.1fMiB vr=%.2fms tok0=%d -> %s\n",
                            b_8m.used_idx_frames, b_8m.total_frames, b_8m.free_frames,
                            double(b_8m.host_private_bytes) / double(1ull << 20),
                            vr8.verify_ms, vr8.target_tokens[0], cap_ok ? "PASS" : "FAIL");
            }
            for (int b = 0; b < 16; ++b) engine.kv_release(b);
            coord.barrier();

            // 3b: Admission reserve proof for 9 x 1M = 9,437,184 tokens (4.50x static 2.00M) + 10th cleanly denied!
            int ok_1m = 0;
            for (int b = 0; b < 10; ++b) {
                if (engine.kv_reserve(b, 1048576)) ++ok_1m;
            }
            const auto b_9m = engine.kv_budget();
            const bool adm_ok = (ok_1m == 9) && (b_9m.reserved_pages == 9 * KvGeometry::pages_for_tokens(1048576));
            if (!adm_ok) cap_ok = false;
            if (rank == 0) {
                std::printf("  [W3-KC1 ADMIT 9x1M = 9.44M tokens (4.50x static)] admitted=%d/10 reserved=%d/%d -> %s\n",
                            ok_1m, b_9m.reserved_pages, b_9m.total_frames, adm_ok ? "PASS" : "FAIL");
            }
            for (int b = 0; b < 10; ++b) engine.kv_release(b);
            coord.barrier();
        }
        const auto b_fin = engine.kv_budget();
        const bool leak_ok = !b_fin.paged_idx || (b_fin.free_frames == b_fin.total_frames && b_fin.used_idx_frames == 0);
        if (rank == 0) {
            std::printf("  [W3-KC2 POST] free=%d/%d used_idx=%d evac=%llu -> %s\n",
                        b_fin.free_frames, b_fin.total_frames, b_fin.used_idx_frames,
                        static_cast<unsigned long long>(b_fin.total_evac_moves),
                        (cap_ok && leak_ok) ? "PASS" : "FAIL");
        }
        return (cap_ok && leak_ok) ? 0 : 1;
    }

    // ---- 0c. Phase 6 W2.1 Topic 2A Apple-to-Apple Unshared vs CoW-Shared Parity + Speedup (--bench-topic2a) ----
    if (args.bench_topic2a) {
        const bool tp4 = engine.tp4_dense_enabled();
        std::vector<int32_t> p256(256);
        for (int i = 0; i < 256; ++i) p256[size_t(i)] = 100 + ((i * 37 + 13) % 4096);
        const std::vector<int> ctx_list = {65536, 131072};
        std::vector<int> b_list;
        if (tp4) {
            for (int B : {8, 16, 64}) if (B <= cfg.max_slots) b_list.push_back(B);
        } else {
            for (int B : {8, 16}) if (B <= cfg.max_slots) b_list.push_back(B);
        }
        auto calc_ms = [](const std::vector<double>& v, double& mean, double& sd) {
            mean = 0.0;
            for (double x : v) mean += x;
            mean /= double(std::max<size_t>(1, v.size()));
            double ss = 0.0;
            for (double x : v) ss += (x - mean) * (x - mean);
            sd = (v.size() > 1) ? std::sqrt(ss / double(v.size() - 1)) : 0.0;
        };
        bool all_pass = true;
        if (rank == 0) {
            std::printf("\n=== Phase 6 W2.1 Topic 2A Apple-to-Apple Unshared vs CoW-Shared (%d-card, paged=%d, offload=%d) ===\n",
                        world_size, engine.kv_paged_enabled() ? 1 : 0, engine.host_kv_offload_enabled() ? 1 : 0);
        }
        for (int ctx_len : ctx_list) {
            if (ctx_len + 16 > cfg.max_seq_len) continue;
            for (int B : b_list) {
                const int k_ver = (B >= 64) ? 2 : ((B >= 32) ? 3 : 6);
                // Check if unshared B slots fit in physical pool; if not (e.g. 128K B=64 needs 2560 frames <= 3539 -> fits!), still check!
                const int need_unsh_frames = B * KvGeometry::pages_for_tokens(ctx_len + 16);
                const auto kb0 = engine.kv_budget();
                const bool can_unsh = !kb0.paged_idx || (need_unsh_frames <= kb0.total_frames);
                engine.reset();
                coord.barrier();

                std::vector<int32_t> toks(size_t(B * k_ver));
                std::vector<int32_t> pos(size_t(B), ctx_len);
                for (int b = 0; b < B; ++b) {
                    for (int k = 0; k < k_ver; ++k) {
                        toks[size_t(b * k_ver + k)] = 200 + ((b * 97 + k * 31 + ctx_len) % 8192);
                    }
                }

                // 1) Unshared baseline (exclusive frames per slot, shared_page_refs == 0)
                double unsh_mean = 0.0, unsh_sd = 0.0;
                int unsh_frames = 0;
                std::vector<int32_t> unsh_targets;
                if (can_unsh) {
                    for (int b = 0; b < B; ++b) {
                        (void)engine.prefill_slot(b, p256, /*dp_mode=*/!tp4, false, nullptr);
                        engine.seed_long_ctx_kv_for_bench(b, 256, ctx_len);
                    }
                    coord.barrier();
                    unsh_frames = engine.kv_budget().used_idx_frames;
                    engine.reset_shared_idx_stats();
                    for (int w = 0; w < 2; ++w) (void)engine.dspark_verify_batch(toks.data(), pos.data(), B);
                    coord.barrier();
                    std::vector<double> reps;
                    for (int rep = 0; rep < 3; ++rep) {
                        double s_ms = 0.0;
                        for (int it = 0; it < 5; ++it) {
                            const auto vr = engine.dspark_verify_batch(toks.data(), pos.data(), B);
                            s_ms += vr.verify_ms;
                            if (rep == 0 && it == 0) unsh_targets = vr.target_tokens;
                        }
                        reps.push_back(s_ms / 5.0);
                    }
                    coord.barrier();
                    calc_ms(reps, unsh_mean, unsh_sd);
                    for (int b = 1; b < B; ++b) engine.kv_release(b);
                    coord.barrier();
                } else {
                    (void)engine.prefill_slot(0, p256, /*dp_mode=*/!tp4, false, nullptr);
                    engine.seed_long_ctx_kv_for_bench(0, 256, ctx_len);
                    coord.barrier();
                }

                // 2) CoW-Shared (slot 0 -> slots 1..B-1 via copy_kv_slot CoW sharing!)
                for (int b = 1; b < B; ++b) {
                    engine.copy_kv_slot(0, b, ctx_len);
                }
                coord.barrier();
                const auto kb_sh = engine.kv_budget();
                engine.reset_shared_idx_stats();
                for (int w = 0; w < 2; ++w) (void)engine.dspark_verify_batch(toks.data(), pos.data(), B);
                coord.barrier();
                std::vector<double> sh_reps;
                std::vector<int32_t> sh_targets;
                for (int rep = 0; rep < 3; ++rep) {
                    double s_ms = 0.0;
                    for (int it = 0; it < 5; ++it) {
                        const auto vr = engine.dspark_verify_batch(toks.data(), pos.data(), B);
                        s_ms += vr.verify_ms;
                        if (rep == 0 && it == 0) sh_targets = vr.target_tokens;
                    }
                    sh_reps.push_back(s_ms / 5.0);
                }
                coord.barrier();
                double sh_mean = 0.0, sh_sd = 0.0;
                calc_ms(sh_reps, sh_mean, sh_sd);
                const auto sh_st = engine.shared_idx_stats();

                int mismatches = 0;
                if (can_unsh) {
                    if (unsh_targets.size() != sh_targets.size()) {
                        mismatches = -1;
                    } else {
                        for (size_t i = 0; i < unsh_targets.size(); ++i) {
                            if (unsh_targets[i] != sh_targets[i]) ++mismatches;
                        }
                    }
                }
                for (int b = 0; b < B; ++b) engine.kv_release(b);
                coord.barrier();
                const auto kb_post = engine.kv_budget();
                const bool leak_ok = !kb_post.paged_idx ||
                                     (kb_post.used_idx_frames == 0 && kb_post.shared_page_refs == 0 &&
                                      kb_post.free_frames == kb_post.total_frames);
                if (mismatches != 0 || !leak_ok) all_pass = false;
                if (rank == 0) {
                    const double sp = (can_unsh && sh_mean > 0.0) ? (unsh_mean / sh_mean) : 0.0;
                    const double fr_sav = (can_unsh && kb_sh.used_idx_frames > 0)
                                              ? (double(unsh_frames) / double(kb_sh.used_idx_frames))
                                              : 0.0;
                    const double coal = (sh_st.batched_pages > 0)
                                            ? (double(sh_st.batched_slot_pages) / double(sh_st.batched_pages))
                                            : 0.0;
                    std::printf("  [T2A %3dK B=%2d (C=%3d, K=%d)] unsh=%.2f+-%.2fms (%4d fr) -> sh=%.2f+-%.2fms (%3d fr, %.1fx fr_sav) | "
                                "speedup=%.2fx (-%.2fms) | coal=%.1fx sh_pg=%llu solo_pg=%llu | parity_diff=%d/%zu | 0leak=%d evict=%llu\n",
                                ctx_len / 1024, B, tp4 ? B : (B * world_size), k_ver,
                                unsh_mean, 2.0 * unsh_sd, unsh_frames,
                                sh_mean, 2.0 * sh_sd, kb_sh.used_idx_frames, fr_sav,
                                sp, unsh_mean - sh_mean, coal,
                                static_cast<unsigned long long>(sh_st.batched_pages),
                                static_cast<unsigned long long>(sh_st.single_pages),
                                mismatches, sh_targets.size(), leak_ok ? 1 : 0,
                                static_cast<unsigned long long>(engine.code_pool_eviction_count()));
                }
            }
        }
        if (rank == 0) {
            std::printf("  [T2A SUMMARY] code_pool=%.2f MiB evict=%llu -> %s\n",
                        double(rt.code_pool_used_bytes()) / double(1ull << 20),
                        static_cast<unsigned long long>(engine.code_pool_eviction_count()),
                        all_pass ? "PASS" : "FAIL");
        }
        return all_pass ? 0 : 1;
    }

    // ---- 0d. Phase 6 W3.1 Host KV Offload Remap & Steady Throughput Benchmark (--bench-host-remap, n=3 +-2sigma) ----
    if (args.bench_host_remap) {
        const bool tp4 = engine.tp4_dense_enabled();
        auto now_ms = []() {
            return std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
        };
        auto mean_2sd = [](const std::vector<double>& v, double& m, double& sd2) {
            m = 0.0;
            for (double x : v) m += x;
            m /= double(std::max<size_t>(1, v.size()));
            double ss = 0.0;
            for (double x : v) ss += (x - m) * (x - m);
            sd2 = (v.size() > 1) ? (2.0 * std::sqrt(ss / double(v.size() - 1))) : 0.0;
        };
        struct RemapCase {
            const char* name;
            int B;
            int n_short;
            int short_len;
            int long_len;
        };
        std::vector<RemapCase> cases;
        if (tp4) {
            if (cfg.max_slots >= 64) {
                cases.push_back({"C64_4K",          64, 64, 4096, 4096});
                cases.push_back({"50x4K+14x120K",   64, 50, 4096, 122880});
            }
            if (cfg.max_slots >= 16) {
                cases.push_back({"16x128K",         16, 0,  4096, 131072});
            }
            if (cfg.max_slots >= 64) {
                cases.push_back({"64x120K",         64, 0,  4096, 122880});
            }
        } else {
            if (cfg.max_slots >= 8) {
                cases.push_back({"8C_C64_4K",       8,  8,  4096, 4096});
                cases.push_back({"8C_C64_120K",     8,  0,  4096, 122880});
            }
            if (cfg.max_slots >= 16) {
                cases.push_back({"8C_C128_4K",      16, 16, 4096, 4096});
                cases.push_back({"8C_C128_120K",    16, 0,  4096, 122880});
            }
        }
        // Build realistic token stream from tokenizer if available, else deterministic rich vocabulary.
        std::vector<int32_t> vocab_pool;
        try {
            Tokenizer tok(args.ckpt_dir + "/tokenizer.json");
            const std::string prose =
                "Intel Gaudi2 features 24 Tensor Processor Cores and 2 Matrix Multiplication Engines with 96 GiB HBM2E "
                "and 48 MiB on-chip SRAM connected by 21 active 100 Gbps RoCE scale-up ports. DeepSeek-V4.1-Flash uses "
                "40 transformer layers with mHC=4 residual streams, 64 attention heads, sliding window attention of 128 "
                "tokens, and sparse top-512 global indexing over MXFP4 compressed KV caches stored in Host RAM. "
                "void remap_slot(int slot, const int32_t* idx, int32_t* out) { for (int j = 0; j < 512; ++j) out[j] = idx[j]; }\n";
            for (int r = 0; r < 40; ++r) {
                auto enc = tok.encode("Section " + std::to_string(r) + ": " + prose, false);
                vocab_pool.insert(vocab_pool.end(), enc.begin(), enc.end());
            }
        } catch (...) {
            vocab_pool.resize(4096);
            for (size_t i = 0; i < vocab_pool.size(); ++i) vocab_pool[i] = 100 + int32_t((i * 131 + 17) % 16384);
        }
        if (rank == 0) {
            std::printf("\n=== Phase 6 W3.1 Host KV Remap & Steady Benchmark (%d-card, offload=%d, paged=%d, slots=%d, seq=%d) ===\n",
                        world_size, engine.host_kv_offload_enabled() ? 1 : 0,
                        engine.kv_paged_enabled() ? 1 : 0, cfg.max_slots, cfg.max_seq_len);
        }
        constexpr int kWarmup = 2;
        constexpr int kReps = 3;
        constexpr int kStepsPerRep = 6;
        for (const auto& cs : cases) {
            if (cs.long_len + 128 > cfg.max_seq_len) continue;
            const int B = cs.B;
            const int k_ver = g2m::k_fold_for_batch(B);
            const int max_draft = k_ver - 1;
            const int conc = tp4 ? B : (B * world_size);
            engine.reset();
            coord.barrier();

            std::vector<int32_t> anchors(size_t(B), 100);
            std::vector<int32_t> npos(size_t(B), 0);
            for (int b = 0; b < B; ++b) {
                const int target_len = (b < cs.n_short) ? cs.short_len : cs.long_len;
                const int seed_len = 1024;
                std::vector<int32_t> p(static_cast<size_t>(seed_len));
                const size_t off = (size_t(b) * 173u + size_t(rank) * 31u) % std::max<size_t>(1, vocab_pool.size());
                for (int i = 0; i < seed_len; ++i) {
                    p[size_t(i)] = vocab_pool[(off + size_t(i)) % vocab_pool.size()];
                }
                const auto rp = engine.prefill_slot(b, p, /*dp_mode=*/!tp4, false, nullptr);
                engine.seed_long_ctx_kv_for_bench(b, seed_len, target_len);
                anchors[size_t(b)] = rp.next_token;
                npos[size_t(b)] = target_len;
            }
            coord.barrier();

            auto run_one_step = [&](double& dr_ms, double& vr_ms, double& tot_ms, uint64_t& tok_hash) -> int {
                const auto dr = engine.dspark_draft_batch(anchors.data(), npos.data(), B);
                std::vector<int32_t> toks(size_t(B * k_ver));
                for (int b = 0; b < B; ++b) {
                    toks[size_t(b * k_ver)] = anchors[size_t(b)];
                    for (int k = 0; k < max_draft; ++k) {
                        toks[size_t(b * k_ver + 1 + k)] = dr.draft_tokens[size_t(b * 5 + k)];
                    }
                }
                const auto vr = engine.dspark_verify_batch(toks.data(), npos.data(), B);
                std::vector<int32_t> comm(size_t(B), 1);
                int step_toks = 0;
                for (int b = 0; b < B; ++b) {
                    int acc = 0;
                    while (acc < max_draft &&
                           vr.target_tokens[size_t(b * k_ver + acc)] == dr.draft_tokens[size_t(b * 5 + acc)]) {
                        ++acc;
                    }
                    comm[size_t(b)] = acc + 1;
                    for (int k = 0; k <= acc; ++k) {
                        const uint32_t tv = uint32_t(vr.target_tokens[size_t(b * k_ver + k)]);
                        tok_hash ^= uint64_t(tv) + 0x9e3779b97f4a7c15ull + (tok_hash << 6) + (tok_hash >> 2);
                    }
                    anchors[size_t(b)] = vr.target_tokens[size_t(b * k_ver + acc)];
                    step_toks += comm[size_t(b)];
                }
                const double tc0 = now_ms();
                engine.dspark_commit_batch(npos.data(), comm.data(), B);
                const double tc_ms = now_ms() - tc0;
                for (int b = 0; b < B; ++b) npos[size_t(b)] += comm[size_t(b)];
                dr_ms = dr.draft_ms;
                vr_ms = vr.verify_ms;
                tot_ms = dr.draft_ms + vr.verify_ms + tc_ms;
                return step_toks;
            };

            uint64_t dummy_hash = 0xcbf29ce484222325ull;
            for (int w = 0; w < kWarmup; ++w) {
                double d0 = 0, v0 = 0, t0 = 0;
                (void)run_one_step(d0, v0, t0, dummy_hash);
            }
            coord.barrier();

            std::vector<double> r_step, r_dr, r_vr, r_tps, r_avg;
            std::vector<double> r_d2h, r_lkp, r_gth, r_pdma, r_h2d, r_tot5, r_ing;
            uint64_t parity_hash = 0xcbf29ce484222325ull;
            HostKvStatsV2 last_s2{};
            for (int rep = 0; rep < kReps; ++rep) {
                engine.reset_host_kv_stats();
                coord.barrier();
                double s_dr = 0, s_vr = 0, s_tot = 0;
                int s_toks = 0;
                for (int st = 0; st < kStepsPerRep; ++st) {
                    double dm = 0, vm = 0, tm = 0;
                    s_toks += run_one_step(dm, vm, tm, parity_hash);
                    s_dr += dm; s_vr += vm; s_tot += tm;
                }
                coord.barrier();
                const auto s2 = engine.host_kv_stats_v2();
                last_s2 = s2;
                const double step_ms = s_tot / double(kStepsPerRep);
                const double avg_t = double(s_toks) / double(kStepsPerRep * B);
                const double agg_tps = (avg_t * double(conc) * 1000.0) / std::max(1e-6, step_ms);
                r_step.push_back(step_ms);
                r_dr.push_back(s_dr / double(kStepsPerRep));
                r_vr.push_back(s_vr / double(kStepsPerRep));
                r_avg.push_back(avg_t);
                r_tps.push_back(agg_tps);
                const double inv_s = 1e-3 / double(kStepsPerRep);
                r_d2h.push_back(double(s2.d2h_cidx_us) * inv_s);
                r_lkp.push_back(double(s2.cpu_lookup_evict_us) * inv_s);
                r_gth.push_back(double(s2.cpu_gather_us) * inv_s);
                r_pdma.push_back(double(s2.pdma_h2d_kv_us) * inv_s);
                r_h2d.push_back(double(s2.h2d_cidx_remap_us) * inv_s);
                r_tot5.push_back(double(s2.total_remap_5stage_us()) * inv_s);
                r_ing.push_back(double(s2.ingest_d2h_us) * inv_s);
            }
            if (rank == 0) {
                double m_step, s_step, m_dr, s_dr, m_vr, s_vr, m_tps, s_tps, m_avg, s_avg;
                double m_d2h, s_d2h, m_lkp, s_lkp, m_gth, s_gth, m_pdma, s_pdma, m_h2d, s_h2d, m_tot5, s_tot5, m_ing, s_ing;
                mean_2sd(r_step, m_step, s_step);
                mean_2sd(r_dr, m_dr, s_dr);
                mean_2sd(r_vr, m_vr, s_vr);
                mean_2sd(r_tps, m_tps, s_tps);
                mean_2sd(r_avg, m_avg, s_avg);
                mean_2sd(r_d2h, m_d2h, s_d2h);
                mean_2sd(r_lkp, m_lkp, s_lkp);
                mean_2sd(r_gth, m_gth, s_gth);
                mean_2sd(r_pdma, m_pdma, s_pdma);
                mean_2sd(r_h2d, m_h2d, s_h2d);
                mean_2sd(r_tot5, m_tot5, s_tot5);
                mean_2sd(r_ing, m_ing, s_ing);
                double miss_pct[4] = {};
                for (int s = 0; s < 4; ++s) {
                    const uint64_t tot = last_s2.by_src[size_t(s)].unique_hits + last_s2.by_src[size_t(s)].unique_misses;
                    miss_pct[s] = (tot > 0) ? (100.0 * double(last_s2.by_src[size_t(s)].unique_misses) / double(tot)) : 0.0;
                }
                std::printf("  [W3_REMAP %-14s B=%2d K=%d C=%3d] step=%.2f+-%.2fms (dr=%.2f vr=%.2f) avg=%.3f+-%.3f agg=%.1f+-%.1f tok/s | "
                            "5st=%.2f+-%.2fms [d2h=%.2f lkp=%.2f+-%.2f gth=%.2f+-%.2f pdma=%.2f h2d=%.2f+-%.2f ing=%.2f] | "
                            "miss%%=%.2f/%.2f/%.2f/%.2f | cp=%.2fMiB evict=%llu | hash=%016llx\n",
                            cs.name, B, k_ver, conc,
                            m_step, s_step, m_dr, m_vr, m_avg, s_avg, m_tps, s_tps,
                            m_tot5, s_tot5, m_d2h, m_lkp, s_lkp, m_gth, s_gth, m_pdma, m_h2d, s_h2d, m_ing,
                            miss_pct[0], miss_pct[1], miss_pct[2], miss_pct[3],
                            double(rt.code_pool_used_bytes()) / double(1ull << 20),
                            static_cast<unsigned long long>(engine.code_pool_eviction_count()),
                            static_cast<unsigned long long>(parity_hash));
            }
            for (int b = 0; b < B; ++b) engine.kv_release(b);
            coord.barrier();
        }
        return 0;
    }

    // ---- 1. Oracle Validation on "The capital of France is" + 4 decode steps ----
    std::vector<int32_t> prompt_ids;
    std::vector<int32_t> gold_gen;
    int exact_matches = 0;
    double step_cos[4] = {0, 0, 0, 0};
    bool step_ok[4] = {false, false, false, false};
    int pos = 0;
    if (!args.skip_oracle) {
    prompt_ids = read_bin<int32_t>(args.oracle_dir + "/prompt_ids.bin");
    gold_gen = read_bin<int32_t>(args.oracle_dir + "/generated_ids.bin");

    if (rank == 0) {
        std::printf("\n=== g2m DSV4.1f %d-Card Direct Oracle Validation ===\n", world_size);
        std::printf("Prompt (%zu tokens):", prompt_ids.size());
        for (int32_t id : prompt_ids) std::printf(" %d", id);
        std::printf(" | Golden next 4:");
        for (int32_t id : gold_gen) std::printf(" %d", id);
        std::printf("\n");
    }

    Dsv41StepDebug dbg0;
    dbg0.enabled = args.check_layers && (rank == 0);
    // Note: on multi-card, ALL ranks must follow the same dynamic/debug branch so HCCL stays in lockstep!
    // prefill() always uses run_forward_dynamic, so rank 0 dumping debug tensors does NOT desync HCCL!
    const auto r0 = engine.prefill(prompt_ids, /*copy_logits=*/copy_lg, &dbg0);
    coord.barrier();

    if (rank == 0) {
        // Check Engram hashes & embedding bit-exactness!
        if (dbg0.enabled) {
            const auto gold_eh = read_bin<int64_t>(args.oracle_dir + "/s0_engram_hashes.bin");
            const auto& got_eh = dbg0.i64_tensors.at("engram_hashes");
            size_t eh_diff = 0;
            for (size_t i = 0; i < gold_eh.size(); ++i) eh_diff += (gold_eh[i] != got_eh[i]);
            const auto gold_emb = read_bin<float>(args.oracle_dir + "/s0_l1_engram_emb.bin");
            const auto emb_st = compare_f32(dbg0.f32_tensors.at("l1_engram_emb"), gold_emb);
            std::printf("[s0] Engram hashes diff=%zu/%zu | L1 engram_emb cos=%.6f max_abs=%.3e\n",
                        eh_diff, gold_eh.size(), emb_st.cos_sim, emb_st.max_abs);

            for (int l : dbg0.layers) {
                const std::string lp = "l" + std::to_string(l);
                const auto st_att = compare_f32(dbg0.f32_tensors.at(lp + "_attn_out"),
                                                read_bin<float>(args.oracle_dir + "/s0_" + lp + "_attn_out.bin"));
                const auto st_ym = compare_f32(dbg0.f32_tensors.at(lp + "_y_moe"),
                                               read_bin<float>(args.oracle_dir + "/s0_" + lp + "_y_moe.bin"));
                const auto st_so = compare_f32(dbg0.f32_tensors.at(lp + "_s_out"),
                                               read_bin<float>(args.oracle_dir + "/s0_" + lp + "_s_out.bin"));
                const auto st_ffn = compare_f32(dbg0.f32_tensors.at(lp + "_after_ffn"),
                                                read_bin<float>(args.oracle_dir + "/s0_" + lp + "_after_ffn.bin"));
                const auto st_pm = compare_f32(dbg0.f32_tensors.at(lp + "_pre_mix"),
                                               read_bin<float>(args.oracle_dir + "/s0_" + lp + "_pre_mix.bin"));
                const auto gold_idx = read_bin<int32_t>(args.oracle_dir + "/s0_" + lp + "_top_idx.bin");
                const auto& got_idx = dbg0.i32_tensors.at(lp + "_top_idx");
                const auto gold_tw = read_bin<float>(args.oracle_dir + "/s0_" + lp + "_top_w.bin");
                const auto& got_tw = dbg0.f32_tensors.at(lp + "_top_w");
                int idx_hit = 0;
                for (int32_t g : gold_idx)
                    if (std::find(got_idx.begin(), got_idx.end(), g) != got_idx.end()) ++idx_hit;
                std::printf("  L%02d | attn cos=%.5f | top6=%d/6 | ym cos=%.5f | so cos=%.5f | ffn cos=%.5f (rel=%.4f) | pm max=%.2e\n",
                            l, st_att.cos_sim, idx_hit, st_ym.cos_sim, st_so.cos_sim, st_ffn.cos_sim, st_ffn.rel_l2, st_pm.max_abs);
                if (l == 0 || l == 2 || l == 20) {
                    const auto st_fx = compare_f32(dbg0.f32_tensors.at(lp + "_ffn_x"),
                                                   read_bin<float>(args.oracle_dir + "/s0_" + lp + "_ffn_x.bin"));
                    std::printf("       ffn_x cos=%.6f rel=%.4f max=%.3e | got_idx=[%d,%d,%d,%d,%d,%d] gold=[%d,%d,%d,%d,%d,%d] tw0=%.4f/%.4f\n",
                                st_fx.cos_sim, st_fx.rel_l2, st_fx.max_abs,
                                got_idx[0], got_idx[1], got_idx[2], got_idx[3], got_idx[4], got_idx[5],
                                gold_idx[0], gold_idx[1], gold_idx[2], gold_idx[3], gold_idx[4], gold_idx[5],
                                got_tw[0], gold_tw[0]);
                }
            }
            const auto st_hn = compare_f32(dbg0.f32_tensors.at("hnorm"),
                                           read_bin<float>(args.oracle_dir + "/step0_hnorm.bin"));
            std::printf("  Final h_norm cos=%.6f rel_l2=%.4f max_abs=%.3e\n", st_hn.cos_sim, st_hn.rel_l2, st_hn.max_abs);
        }

        const auto gold_lg0 = read_bin<float>(args.oracle_dir + "/step0_logits.bin");
        const auto st_lg0 = compare_f32(r0.logits, gold_lg0);
        const bool ok0 = (r0.next_token == gold_gen[0]);
        step_ok[0] = ok0;
        step_cos[0] = st_lg0.cos_sim;
        exact_matches += ok0 ? 1 : 0;
        std::printf("[step 0 prefill] got=%d (max_logit=%.3f) vs gold=%d | logits cos=%.6f rel_l2=%.4f | %s (%.2f ms)\n",
                    r0.next_token, r0.max_logit, gold_gen[0], st_lg0.cos_sim, st_lg0.rel_l2,
                    ok0 ? "MATCH" : "DIFF", r0.step_ms);
    }

    // Decode steps 1..3 (feed golden tokens on step 1 if checking layers so we compare s1 apples-to-apples!)
    int32_t cur_tok = r0.next_token;
    sync_c1_tok(cur_tok);
    pos = int(prompt_ids.size());
    for (int ds = 1; ds < int(gold_gen.size()); ++ds) {
        sync_c1_g1_engram(pos);
        Dsv41StepDebug dbg_s;
        dbg_s.enabled = (ds == 1) && args.check_layers;
        const auto rd = engine.decode_step(cur_tok, pos, /*copy_logits=*/copy_lg, dbg_s.enabled ? &dbg_s : nullptr);
        coord.barrier();
        if (rank == 0) {
            if (dbg_s.enabled) {
                std::printf("  --- s1 (decode pos=%d, tok=%d) layer diff ---\n", pos, cur_tok);
                for (int l : dbg_s.layers) {
                    const std::string lp = "l" + std::to_string(l);
                    const auto st_att = compare_f32(dbg_s.f32_tensors.at(lp + "_attn_out"),
                                                    read_bin<float>(args.oracle_dir + "/s1_" + lp + "_attn_out.bin"));
                    const auto st_ym = compare_f32(dbg_s.f32_tensors.at(lp + "_y_moe"),
                                                   read_bin<float>(args.oracle_dir + "/s1_" + lp + "_y_moe.bin"));
                    const auto st_so = compare_f32(dbg_s.f32_tensors.at(lp + "_s_out"),
                                                   read_bin<float>(args.oracle_dir + "/s1_" + lp + "_s_out.bin"));
                    const auto st_ffn = compare_f32(dbg_s.f32_tensors.at(lp + "_after_ffn"),
                                                    read_bin<float>(args.oracle_dir + "/s1_" + lp + "_after_ffn.bin"));
                    const auto gold_idx = read_bin<int32_t>(args.oracle_dir + "/s1_" + lp + "_top_idx.bin");
                    const auto& got_idx = dbg_s.i32_tensors.at(lp + "_top_idx");
                    int idx_hit = 0;
                    for (int32_t g : gold_idx)
                        if (std::find(got_idx.begin(), got_idx.end(), g) != got_idx.end()) ++idx_hit;
                    std::printf("  s1 L%02d | attn cos=%.5f | top6=%d/6 | ym cos=%.5f | so cos=%.5f | ffn cos=%.5f (rel=%.4f)\n",
                                l, st_att.cos_sim, idx_hit, st_ym.cos_sim, st_so.cos_sim, st_ffn.cos_sim, st_ffn.rel_l2);
                }
            }
            const auto gold_lg = read_bin<float>(args.oracle_dir + "/step" + std::to_string(ds) + "_logits.bin");
            const auto st_lg = compare_f32(rd.logits, gold_lg);
            const bool ok = (rd.next_token == gold_gen[size_t(ds)]);
            if (ds < 4) { step_ok[ds] = ok; step_cos[ds] = st_lg.cos_sim; }
            exact_matches += ok ? 1 : 0;
            std::printf("[step %d decode pos=%d] got=%d (max_logit=%.3f) vs gold=%d | logits cos=%.6f rel_l2=%.4f | %s (%.2f ms)\n",
                        ds, pos, rd.next_token, rd.max_logit, gold_gen[size_t(ds)],
                        st_lg.cos_sim, st_lg.rel_l2, ok ? "MATCH" : "DIFF", rd.step_ms);
        }
        cur_tok = rd.next_token;
        sync_c1_tok(cur_tok);
        ++pos;
    }
    }  // !args.skip_oracle

    if (args.profile_c1) {
        engine.profile_c1_breakdown(pos);
        if (args.bench_dp) engine.profile_dp_breakdown();
        coord.barrier();
    }

    // ---- 2. Pure C1 8-Card Direct Decode Latency Benchmark ----
    if (!args.skip_oracle && args.bench_steps > 0) {
        engine.reset();
        coord.barrier();
        auto r_p = engine.prefill(prompt_ids, false, nullptr);
        coord.barrier();
        int32_t tok = r_p.next_token;
        sync_c1_tok(tok);
        int bpos = int(prompt_ids.size());
        for (int w = 0; w < args.warmup_steps; ++w) {
            sync_c1_g1_engram(bpos);
            auto r = engine.decode_step(tok, bpos++, false, nullptr);
            tok = r.next_token;
            sync_c1_tok(tok);
        }
        coord.barrier();

        std::vector<double> step_ms;
        step_ms.reserve(size_t(args.bench_steps));
        for (int i = 0; i < args.bench_steps; ++i) {
            sync_c1_g1_engram(bpos);
            auto r = engine.decode_step(tok, bpos++, false, nullptr);
            tok = r.next_token;
            sync_c1_tok(tok);
            step_ms.push_back(r.step_ms);
        }
        coord.barrier();

        if (rank == 0) {
            std::sort(step_ms.begin(), step_ms.end());
            double sum = 0;
            for (double v : step_ms) sum += v;
            const double mean = sum / double(step_ms.size());
            const double p50 = step_ms[step_ms.size() / 2];
            const double p10 = step_ms[step_ms.size() / 10];
            const double p90 = step_ms[(step_ms.size() * 9) / 10];
            std::printf("\n=== C1 %d-Card Direct Decode Benchmark (%d steps, zero-rebuild + Tier-2 HCL overlap) ===\n",
                        world_size, args.bench_steps);
            std::printf("  p10=%.2f ms | p50=%.2f ms (%.1f tok/s) | mean=%.2f ms (%.1f tok/s) | p90=%.2f ms\n",
                        p10, p50, 1000.0 / p50, mean, 1000.0 / mean, p90);
        }
    }

    // ---- 3. Multi-Stream DPxEP Validation & Benchmark (C8, C16, C32, C64 on 8 cards / TP4 C1..C16 on 4 cards) ----
    if (!args.skip_oracle && args.bench_dp) {
        const auto gold_lg1 = (rank == 0) ? read_bin<float>(args.oracle_dir + "/step1_logits.bin") : std::vector<float>{};
        const int eff_world = tp4 ? 1 : world_size;
        if (rank == 0) {
            std::printf("\n=== Multi-Stream %s Validation & Pure-Decode Benchmark (%d steps) ===\n",
                        tp4 ? "TP4xEP4" : ("DP" + std::to_string(world_size) + "xEP" + std::to_string(world_size)).c_str(),
                        std::max(16, args.bench_steps));
            std::printf("  %-8s | %-6s | %-18s | %8s | %8s | %10s | %10s\n",
                        "Conc", "B_loc", "Slot0 Accuracy", "p10 ms", "p50 ms", "tok/s/usr", "Agg tok/s");
        }
        const int buckets[5] = {1, 2, 4, 8, 16};
        const int dp_steps = std::max(16, args.bench_steps);
        for (int B : buckets) {
            if (B > cfg.max_slots) continue;
            engine.reset();
            engine.prepare_dp_bucket(B);
            coord.barrier();

            // Prefill ALL B slots on ALL ranks simultaneously with independent per-rank/per-slot prompts!
            // Rank 0 Slot 0 uses the exact Golden Oracle prompt; all other slots get varied token sequences!
            std::vector<int32_t> cur_toks(size_t(B), 0);
            std::vector<int32_t> cur_pos(size_t(B), 0);
            const int src_r = tp4 ? 0 : rank;
            for (int b = 0; b < B; ++b) {
                std::vector<int32_t> p_ids = prompt_ids;
                if (!(src_r == 0 && b == 0)) {
                    // Perturb prompt tokens per (rank, slot) so all W*B streams exercise distinct MoE routing!
                    for (size_t i = 0; i < p_ids.size(); ++i) {
                        p_ids[i] = int32_t((p_ids[i] + (src_r * 17 + b * 31 + int(i) * 13) * 7) % 100000 + 10);
                    }
                }
                const auto rp = engine.prefill_slot(b, p_ids, /*dp_mode=*/!tp4, /*copy_logits=*/false, nullptr);
                cur_toks[size_t(b)] = rp.next_token;
                cur_pos[size_t(b)] = int32_t(p_ids.size());
            }
            coord.barrier();

            // Step 1 accuracy check on Rank 0 Slot 0 while ALL W*B - 1 other streams run concurrently!
            std::vector<float> s0_lg;
            const auto br0 = engine.decode_batch(cur_toks.data(), cur_pos.data(), B,
                                                 /*copy_slot0_logits=*/copy_lg, &s0_lg);
            std::string acc_str;
            if (rank == 0) {
                const auto st = compare_f32(s0_lg, gold_lg1);
                char buf[64];
                std::snprintf(buf, sizeof(buf), "tok=%d(%s) cos=%.4f",
                              br0.next_tokens[0], (br0.next_tokens[0] == gold_gen[1]) ? "OK" : "DIFF", st.cos_sim);
                acc_str = buf;
            }
            for (int b = 0; b < B; ++b) {
                cur_toks[size_t(b)] = br0.next_tokens[size_t(b)];
                cur_pos[size_t(b)] += 1;
            }

            // Warmup (4 steps)
            for (int w = 0; w < 4; ++w) {
                const auto br = engine.decode_batch(cur_toks.data(), cur_pos.data(), B);
                for (int b = 0; b < B; ++b) {
                    cur_toks[size_t(b)] = br.next_tokens[size_t(b)];
                    cur_pos[size_t(b)] += 1;
                }
            }
            coord.barrier();

            // Timed decode steps
            std::vector<double> dms;
            dms.reserve(size_t(dp_steps));
            for (int i = 0; i < dp_steps; ++i) {
                const auto br = engine.decode_batch(cur_toks.data(), cur_pos.data(), B);
                dms.push_back(br.step_ms);
                for (int b = 0; b < B; ++b) {
                    cur_toks[size_t(b)] = br.next_tokens[size_t(b)];
                    cur_pos[size_t(b)] += 1;
                }
            }
            coord.barrier();

            if (rank == 0) {
                std::sort(dms.begin(), dms.end());
                const double p10 = dms[dms.size() / 10];
                const double p50 = dms[dms.size() / 2];
                const int conc = eff_world * B;
                const double usr_tps = 1000.0 / p50;
                const double agg_tps = usr_tps * double(conc);
                std::printf("  C%-7d | %-6d | %-18s | %8.2f | %8.2f | %10.1f | %10.1f\n",
                            conc, B, acc_str.c_str(), p10, p50, usr_tps, agg_tps);
            }
        }
    }

    // ---- 4. Phase 4: DSpark Speculative Decoding Lossless Equivalence & Full C1-C64 Benchmark ----
    if (args.bench_dspark && engine.dspark_enabled()) {
        Tokenizer tok(args.ckpt_dir + "/tokenizer.json");
        auto now_ms = []() {
            return std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
        };

        // 4a. Lossless Greedy Equivalence Gate on C1: first check step-1 logits cos (verify_c1[0] vs decode_step), then 48 tokens!
        const std::string eq_prompt = "Explain how a transformer self-attention layer works in detail:\n";
        std::vector<int32_t> eq_ids = {tok.bos_id()};
        {
            auto enc = tok.encode(eq_prompt, false);
            eq_ids.insert(eq_ids.end(), enc.begin(), enc.end());
        }
        {
            // Direct 6-slot logit comparison: dspark_verify_c1([anchor, ...], npos) vs 6 teacher-forced decode_step calls!
            engine.reset();
            engine.prepare_dspark_c1();
            coord.barrier();
            auto rp2 = engine.prefill(eq_ids, false, nullptr);
            auto dr2 = engine.dspark_draft_c1(rp2.next_token, int(eq_ids.size()));
            int32_t t6[6] = {rp2.next_token, dr2.draft_tokens[0], dr2.draft_tokens[1],
                             dr2.draft_tokens[2], dr2.draft_tokens[3], dr2.draft_tokens[4]};
            auto vr2 = engine.dspark_verify_c1(t6, int(eq_ids.size()));
            if (tp4) engine.gather_tp4_logits(0, 6);
            coord.barrier();
            std::vector<std::vector<float>> vlg(6);
            if (rank == 0) {
                for (int k = 0; k < 6; ++k) engine.download_slot_logits(k, vlg[size_t(k)]);
            }

            engine.reset();
            coord.barrier();
            auto rp = engine.prefill(eq_ids, false, nullptr);
            std::vector<Dsv41StepResult> rds(6);
            for (int k = 0; k < 6; ++k) {
                rds[size_t(k)] = engine.decode_step(t6[k], int(eq_ids.size()) + k, /*copy_logits=*/copy_lg, nullptr);
            }
            coord.barrier();

            if (rank == 0) {
                const auto& rd = rds[0];
                const auto& vlg0 = vlg[0];
                auto st = compare_f32(vlg0, rd.logits);
                std::printf("\n[DSpark Diag] decode_step(tok=%d,pos=%zu)->%d vs verify_c1[0]->%d | logits cos=%.6f rel_l2=%.4f max_abs=%.3e\n",
                            rp.next_token, eq_ids.size(), rd.next_token, vr2.target_tokens[0],
                            st.cos_sim, st.rel_l2, st.max_abs);
                std::printf("  decode top-3: ");
                std::vector<std::pair<float, int>> srt;
                for (int i = 0; i < int(rd.logits.size()); ++i) srt.push_back({rd.logits[size_t(i)], i});
                std::partial_sort(srt.begin(), srt.begin() + 5, srt.end(), std::greater<>());
                for (int k = 0; k < 5; ++k) std::printf("%d(%.3f) ", srt[size_t(k)].second, srt[size_t(k)].first);
                std::printf("\n  verify top-3: ");
                srt.clear();
                for (int i = 0; i < int(vlg0.size()); ++i) srt.push_back({vlg0[size_t(i)], i});
                std::partial_sort(srt.begin(), srt.begin() + 5, srt.end(), std::greater<>());
                for (int k = 0; k < 5; ++k) std::printf("%d(%.3f) ", srt[size_t(k)].second, srt[size_t(k)].first);
                std::printf("\n  [DSpark Diag 6-slot]");
                for (int k = 0; k < 6; ++k) {
                    auto stk = compare_f32(vlg[size_t(k)], rds[size_t(k)].logits);
                    std::printf(" k=%d:cos=%.6f/rel=%.4f(%d/%d)%s",
                                k, stk.cos_sim, stk.rel_l2,
                                rds[size_t(k)].next_token, vr2.target_tokens[size_t(k)],
                                (k < 5) ? " |" : "\n");
                }
            }
            engine.profile_dspark_breakdown();
            coord.barrier();
        }
        const int kEqLen = 48;
        std::vector<int32_t> ref_seq;
        std::vector<std::array<std::pair<float, int>, 3>> ref_top3;
        {
            engine.reset();
            coord.barrier();
            auto rp = engine.prefill(eq_ids, /*copy_logits=*/copy_lg, nullptr);
            int32_t cur = rp.next_token;
            sync_c1_tok(cur);
            int p = int(eq_ids.size());
            auto save_top3 = [&](const std::vector<float>& lg) {
                std::array<std::pair<float, int>, 3> top{};
                if (rank == 0 && lg.size() >= 3) {
                    std::vector<std::pair<float, int>> srt;
                    srt.reserve(lg.size());
                    for (int i = 0; i < int(lg.size()); ++i) srt.push_back({lg[size_t(i)], i});
                    std::partial_sort(srt.begin(), srt.begin() + 3, srt.end(), std::greater<>());
                    top[0] = srt[0]; top[1] = srt[1]; top[2] = srt[2];
                }
                ref_top3.push_back(top);
            };
            ref_seq.push_back(cur);
            save_top3(rp.logits);
            for (int i = 1; i < kEqLen; ++i) {
                sync_c1_g1_engram(p);
                auto rd = engine.decode_step(cur, p++, /*copy_logits=*/copy_lg, nullptr);
                cur = rd.next_token;
                sync_c1_tok(cur);
                ref_seq.push_back(cur);
                save_top3(rd.logits);
            }
            coord.barrier();
        }
        std::vector<int32_t> spec_seq;
        int eq_steps = 0;
        double eq_drf_ms = 0.0, eq_ver_ms = 0.0;
        {
            engine.reset();
            engine.prepare_dspark_c1();
            coord.barrier();
            auto rp = engine.prefill(eq_ids, false, nullptr);
            int32_t anchor = rp.next_token;
            sync_c1_tok(anchor);
            int npos = int(eq_ids.size());
            spec_seq.push_back(anchor);
            while (int(spec_seq.size()) < kEqLen) {
                sync_c1_g1_engram(npos);
                auto dr = engine.dspark_draft_c1(anchor, npos);
                int32_t toks6[6] = {anchor, dr.draft_tokens[0], dr.draft_tokens[1],
                                    dr.draft_tokens[2], dr.draft_tokens[3], dr.draft_tokens[4]};
                bool dummy_tr = false;
                sync_c1_verify_in(toks6, dummy_tr);
                auto vr = engine.dspark_verify_c1(toks6, npos);
                int acc = 0;
                while (acc < 5 && vr.target_tokens[size_t(acc)] == toks6[1 + acc]) ++acc;
                int committed = acc + 1;
                int br0 = 0;
                int32_t next_anchor = vr.target_tokens[size_t(acc)];
                sync_c1_commit(committed, br0, next_anchor);
                engine.dspark_commit_c1(npos, committed);
                for (int j = 0; j < committed - 1; ++j) spec_seq.push_back(toks6[1 + j]);
                spec_seq.push_back(next_anchor);
                anchor = next_anchor;
                npos += committed;
                ++eq_steps;
                eq_drf_ms += dr.draft_ms;
                eq_ver_ms += vr.verify_ms;
            }
            coord.barrier();
        }
        int eq_match = 0;
        int first_diff = -1;
        for (int i = 0; i < kEqLen; ++i) {
            if (ref_seq[size_t(i)] == spec_seq[size_t(i)]) ++eq_match;
            else if (first_diff < 0) first_diff = i;
        }
        if (rank == 0) {
            const double avg_acc = double(int(spec_seq.size()) - 1) / double(std::max(1, eq_steps));
            std::printf("\n=== Speculative (%s) Lossless Greedy Equivalence Gate (C1, %d tokens) ===\n",
                        engine.drafter_name(), kEqLen);
            std::printf("  Match: %d/%d (%s, first_diff=%d) | steps=%d | avg_tok/step=%.2f | draft=%.2f ms | verify=%.2f ms\n",
                        eq_match, kEqLen, (eq_match == kEqLen) ? "EXACT PASS" : "DIFF", first_diff,
                        eq_steps, avg_acc, eq_drf_ms / eq_steps, eq_ver_ms / eq_steps);
            std::string txt = tok.decode(std::span<const int32_t>(spec_seq.data(), size_t(kEqLen)), true);
            for (char& c : txt) if (c == '\n') c = ' ';
            std::printf("  Output preview: \"%s\"\n", txt.substr(0, 140).c_str());
            if (first_diff >= 0) {
                std::printf("  ref :");
                for (int i = std::max(0, first_diff - 2); i < std::min(kEqLen, first_diff + 8); ++i)
                    std::printf(" %d", ref_seq[size_t(i)]);
                std::printf("\n  spec:");
                for (int i = std::max(0, first_diff - 2); i < std::min(kEqLen, first_diff + 8); ++i)
                    std::printf(" %d", spec_seq[size_t(i)]);
                const auto& rt3 = ref_top3[size_t(first_diff)];
                std::printf("\n  ref[%d] top-3: %d(%.3f) %d(%.3f) %d(%.3f) | margin=%.3f\n",
                            first_diff, rt3[0].second, rt3[0].first, rt3[1].second, rt3[1].first,
                            rt3[2].second, rt3[2].first, rt3[0].first - rt3[1].first);
            }
        }

        // 4a-2. Phase 3C Direction 3.2: Single-slot T=12 PromptLookup Verify Bit-Exactness Gate (short cb=0 + sparse cb=3!)
        if (engine.c1_t12_supported()) {
            // (a) Short-ctx (cb=0): verify all 48 tokens against ref_seq using partial + full T=12 commits (odd & even boundaries!)
            engine.reset();
            coord.barrier();
            auto r_t12 = engine.prefill(eq_ids, false, nullptr);
            std::vector<int32_t> t12_seq = {r_t12.next_token};
            int t12_pos = int(eq_ids.size());
            int t12_steps = 0;
            double t12_ver_ms = 0.0;
            const int target_lens[6] = {11, 7, 4, 11, 9, 11};  // exercises full 12-commit + partial odd/even rollback!
            while (int(t12_seq.size()) < kEqLen) {
                const int cur_i = int(t12_seq.size()) - 1;
                const int match_k = target_lens[t12_steps % 6];
                int32_t toks12[12];
                toks12[0] = t12_seq.back();
                for (int k = 0; k < 11; ++k) {
                    const int idx = cur_i + 1 + k;
                    int32_t d = (idx < kEqLen) ? ref_seq[size_t(idx)] : 198;
                    if (k == match_k) d = (d == 198) ? 220 : 198;  // deliberate mismatch to test partial commit!
                    toks12[1 + k] = d;
                }
                const auto vr = engine.dspark_verify_c1_t12(toks12, t12_pos);
                int acc = 0;
                while (acc < 11 && vr.target_tokens[size_t(acc)] == toks12[1 + acc]) ++acc;
                const int committed = acc + 1;
                engine.dspark_commit_c1_t12(t12_pos, committed);
                for (int k = 0; k < acc; ++k) t12_seq.push_back(toks12[1 + k]);
                t12_seq.push_back(vr.target_tokens[size_t(acc)]);
                t12_pos += committed;
                ++t12_steps;
                t12_ver_ms += vr.verify_ms;
            }
            coord.barrier();
            int t12_match = 0, t12_first_diff = -1;
            for (int i = 0; i < kEqLen; ++i) {
                if (ref_seq[size_t(i)] == t12_seq[size_t(i)]) ++t12_match;
                else if (t12_first_diff < 0) t12_first_diff = i;
            }

            // (a2) Mid-ctx (cb=2, pos ~ 280 -> non-zero w_lo sliding window in mode=-12!): verify 16 tokens vs decode_step!
            std::vector<int32_t> mid_prompt = eq_ids;
            while (mid_prompt.size() < 280u) {
                mid_prompt.insert(mid_prompt.end(), eq_ids.begin() + 1, eq_ids.end());
            }
            constexpr int kMidEqLen = 16;
            engine.reset();
            coord.barrier();
            auto r_midref = engine.prefill(mid_prompt, false, nullptr);
            std::vector<int32_t> mid_ref = {r_midref.next_token};
            for (int s = 1; s < kMidEqLen; ++s) {
                auto rs = engine.decode_step(mid_ref.back(), int(mid_prompt.size()) + s - 1, false, nullptr);
                mid_ref.push_back(rs.next_token);
            }
            coord.barrier();
            engine.reset();
            coord.barrier();
            auto r_midt12 = engine.prefill(mid_prompt, false, nullptr);
            std::vector<int32_t> mid_t12 = {r_midt12.next_token};
            int mid_pos = int(mid_prompt.size());
            int mid_steps = 0;
            while (int(mid_t12.size()) < kMidEqLen) {
                const int cur_i = int(mid_t12.size()) - 1;
                const int match_k = (mid_steps == 0) ? 9 : 11;
                int32_t toks12[12];
                toks12[0] = mid_t12.back();
                for (int k = 0; k < 11; ++k) {
                    const int idx = cur_i + 1 + k;
                    int32_t d = (idx < kMidEqLen) ? mid_ref[size_t(idx)] : 198;
                    if (k == match_k) d = (d == 198) ? 220 : 198;
                    toks12[1 + k] = d;
                }
                const auto vr = engine.dspark_verify_c1_t12(toks12, mid_pos);
                int acc = 0;
                while (acc < 11 && vr.target_tokens[size_t(acc)] == toks12[1 + acc]) ++acc;
                const int committed = acc + 1;
                engine.dspark_commit_c1_t12(mid_pos, committed);
                for (int k = 0; k < acc; ++k) mid_t12.push_back(toks12[1 + k]);
                mid_t12.push_back(vr.target_tokens[size_t(acc)]);
                mid_pos += committed;
                ++mid_steps;
            }
            coord.barrier();
            int mid_match = 0, mid_first_diff = -1;
            for (int i = 0; i < kMidEqLen; ++i) {
                if (mid_ref[size_t(i)] == mid_t12[size_t(i)]) ++mid_match;
                else if (mid_first_diff < 0) mid_first_diff = i;
            }

            // (b) Sparse-ctx (cb=3, pos > 520): verify 24 tokens against T=1 decode_step reference!
            std::vector<int32_t> lc_prompt = eq_ids;
            while (lc_prompt.size() < 540u) {
                lc_prompt.insert(lc_prompt.end(), eq_ids.begin() + 1, eq_ids.end());
            }
            constexpr int kLcEqLen = 24;
            engine.reset();
            coord.barrier();
            auto r_lcref = engine.prefill(lc_prompt, false, nullptr);
            std::vector<int32_t> lc_ref = {r_lcref.next_token};
            for (int s = 1; s < kLcEqLen; ++s) {
                auto rs = engine.decode_step(lc_ref.back(), int(lc_prompt.size()) + s - 1, false, nullptr);
                lc_ref.push_back(rs.next_token);
            }
            coord.barrier();
            engine.reset();
            coord.barrier();
            auto r_lct12 = engine.prefill(lc_prompt, false, nullptr);
            std::vector<int32_t> lc_t12 = {r_lct12.next_token};
            int lc_pos = int(lc_prompt.size());
            int lc_steps = 0;
            double lc_ver_ms = 0.0;
            while (int(lc_t12.size()) < kLcEqLen) {
                const int cur_i = int(lc_t12.size()) - 1;
                const int match_k = (lc_steps == 0) ? 11 : 7;
                int32_t toks12[12];
                toks12[0] = lc_t12.back();
                for (int k = 0; k < 11; ++k) {
                    const int idx = cur_i + 1 + k;
                    int32_t d = (idx < kLcEqLen) ? lc_ref[size_t(idx)] : 198;
                    if (k == match_k) d = (d == 198) ? 220 : 198;
                    toks12[1 + k] = d;
                }
                const auto vr = engine.dspark_verify_c1_t12(toks12, lc_pos);
                int acc = 0;
                while (acc < 11 && vr.target_tokens[size_t(acc)] == toks12[1 + acc]) ++acc;
                const int committed = acc + 1;
                engine.dspark_commit_c1_t12(lc_pos, committed);
                for (int k = 0; k < acc; ++k) lc_t12.push_back(toks12[1 + k]);
                lc_t12.push_back(vr.target_tokens[size_t(acc)]);
                lc_pos += committed;
                ++lc_steps;
                lc_ver_ms += vr.verify_ms;
            }
            coord.barrier();
            int lc_match = 0, lc_first_diff = -1;
            for (int i = 0; i < kLcEqLen; ++i) {
                if (lc_ref[size_t(i)] == lc_t12[size_t(i)]) ++lc_match;
                else if (lc_first_diff < 0) lc_first_diff = i;
            }
            if (rank == 0) {
                std::printf("=== Phase 3C C1 T=12 PromptLookup Verify Equivalence Gate ===\n");
                std::printf("  Short (cb=0): %d/%d (%s, first_diff=%d) | steps=%d | avg_verify=%.2f ms | burst_12=%.1f tok/s\n",
                            t12_match, kEqLen, (t12_match == kEqLen) ? "EXACT PASS" : "DIFF", t12_first_diff,
                            t12_steps, t12_ver_ms / std::max(1, t12_steps),
                            12000.0 / std::max(0.01, t12_ver_ms / std::max(1, t12_steps)));
                std::printf("  Mid   (cb=2): %d/%d (%s, first_diff=%d) | steps=%d\n",
                            mid_match, kMidEqLen, (mid_match == kMidEqLen) ? "EXACT PASS" : "DIFF", mid_first_diff,
                            mid_steps);
                std::printf("  Sparse(cb=3): %d/%d (%s, first_diff=%d) | steps=%d | avg_verify=%.2f ms | burst_12=%.1f tok/s\n",
                            lc_match, kLcEqLen, (lc_match == kLcEqLen) ? "EXACT PASS" : "DIFF", lc_first_diff,
                            lc_steps, lc_ver_ms / std::max(1, lc_steps),
                            12000.0 / std::max(0.01, lc_ver_ms / std::max(1, lc_steps)));
            }
        }

        // 4a-3. Phase 3C Direction 3.1: S=6 Adaptive Top-2 Root Tree Equivalence Gate (Short + Mid + Sparse + clen=512 edge!)
        if (engine.c1_tree_supported()) {
            auto run_tree_eq = [&](const std::vector<int32_t>& prompt, const std::vector<int32_t>& ref,
                                   bool rig_branch_b, int& out_steps, int& out_b_wins, int& out_first_diff,
                                   double& out_dr_ms, double& out_vr_ms,
                                   std::vector<int32_t>* out_seq = nullptr) -> int {
                const int target_len = int(ref.size());
                engine.reset();
                coord.barrier();
                auto r0 = engine.prefill(prompt, false, nullptr);
                int32_t t0_init = r0.next_token;
                sync_c1_tok(t0_init);
                std::vector<int32_t> seq = {t0_init};
                int pos = int(prompt.size());
                out_steps = 0;
                out_b_wins = 0;
                out_dr_ms = 0.0;
                out_vr_ms = 0.0;
                while (int(seq.size()) < target_len) {
                    sync_c1_g1_engram(pos);
                    const auto dr = engine.dspark_draft_c1(seq.back(), pos, /*force_tree=*/1);
                    int32_t toks6[6] = {seq.back(), dr.draft_tokens[0], dr.draft_tokens[1],
                                        dr.draft_tokens[2], dr.draft_tokens[3], dr.draft_tokens[4]};
                    bool is_tr = dr.is_tree;
                    if (rig_branch_b && is_tr) {
                        // Force alternating Branch B (comm=3, comm=2) & Branch A on even/odd pos0!
                        const int cur_i = int(seq.size()) - 1;
                        if (out_steps % 3 != 2 && cur_i + 2 < target_len) {
                            const int32_t gold1 = ref[size_t(cur_i + 1)];
                            const int32_t gold2 = ref[size_t(cur_i + 2)];
                            toks6[1] = (gold1 == 198) ? 220 : 198;  // intentionally reject rA!
                            toks6[4] = gold1;                       // accept rB!
                            toks6[5] = (out_steps % 3 == 0) ? gold2 : ((gold2 == 198) ? 220 : 198);  // comm=3 vs comm=2!
                        }
                    }
                    sync_c1_verify_in(toks6, is_tr);
                    const auto vr = engine.dspark_verify_c1(toks6, pos, /*gather_sparse_topk=*/false, is_tr);
                    int n_emit = 1;
                    int branch = 0;
                    int32_t next_tok = 0;
                    if (is_tr) {
                        const int32_t t0 = vr.target_tokens[0];
                        if (t0 == toks6[1]) {
                            int acc = 1;
                            while (acc < 3 && vr.target_tokens[size_t(acc)] == toks6[1 + acc]) ++acc;
                            n_emit = acc + 1;
                            next_tok = vr.target_tokens[size_t(acc)];
                        } else if (t0 == toks6[4]) {
                            branch = 1;
                            if (vr.target_tokens[4] == toks6[5]) {
                                next_tok = vr.target_tokens[5];
                                n_emit = 3;
                            } else {
                                next_tok = vr.target_tokens[4];
                                n_emit = 2;
                            }
                        } else {
                            next_tok = t0;
                            n_emit = 1;
                        }
                        sync_c1_commit(n_emit, branch, next_tok);
                        if (branch == 1) {
                            ++out_b_wins;
                            seq.push_back(toks6[4]);
                            if (n_emit == 3) seq.push_back(toks6[5]);
                            seq.push_back(next_tok);
                        } else {
                            for (int k = 0; k < n_emit - 1; ++k) seq.push_back(toks6[1 + k]);
                            seq.push_back(next_tok);
                        }
                        engine.dspark_commit_c1_tree(pos, n_emit, branch);
                    } else {
                        int acc = 0;
                        while (acc < 5 && vr.target_tokens[size_t(acc)] == toks6[1 + acc]) ++acc;
                        n_emit = acc + 1;
                        next_tok = vr.target_tokens[size_t(acc)];
                        sync_c1_commit(n_emit, branch, next_tok);
                        for (int k = 0; k < n_emit - 1; ++k) seq.push_back(toks6[1 + k]);
                        seq.push_back(next_tok);
                        engine.dspark_commit_c1(pos, n_emit);
                    }
                    pos += n_emit;
                    ++out_steps;
                    out_dr_ms += dr.draft_ms;
                    out_vr_ms += vr.verify_ms;
                }
                coord.barrier();
                int match = 0;
                out_first_diff = -1;
                for (int i = 0; i < target_len; ++i) {
                    if (seq[size_t(i)] == ref[size_t(i)]) ++match;
                    else if (out_first_diff < 0) out_first_diff = i;
                }
                if (out_seq) *out_seq = std::move(seq);
                return match;
            };

            // (a) Short (cb=0, 48 tok): Branch-B KV commit cosine fidelity + natural vs rigged Branch-B stress!
            double b2_cos = 0.0, b3_cos = 0.0;
            {
                engine.reset(); coord.barrier();
                auto r0 = engine.prefill(eq_ids, false, nullptr);
                int32_t tc = r0.next_token;
                sync_c1_tok(tc);
                int pc = int(eq_ids.size());
                std::vector<float> ref_lg;
                for (int s = 1; s <= 19; ++s) {
                    sync_c1_g1_engram(pc);
                    const bool wl = (s == 19) && copy_lg;
                    auto rd = engine.decode_step(tc, pc++, wl, nullptr);
                    if (wl) ref_lg = rd.logits;
                    tc = rd.next_token;
                    sync_c1_tok(tc);
                }
                auto check_brb = [&](int comm) -> double {
                    engine.reset(); coord.barrier();
                    auto r = engine.prefill(eq_ids, false, nullptr);
                    int32_t r_tok = r.next_token;
                    sync_c1_tok(r_tok);
                    int p = int(eq_ids.size());
                    int32_t t6[6] = {r_tok, 19334, 85, 28, ref_seq[1], ref_seq[2]};
                    sync_c1_g1_engram(p);
                    auto v = engine.dspark_verify_c1(t6, p, false, true);
                    engine.dspark_commit_c1_tree(p, comm, /*branch=*/1);
                    p += comm;
                    int32_t tk = v.target_tokens[(comm == 2) ? 4 : 5];
                    sync_c1_tok(tk);
                    std::vector<float> lg;
                    for (int s = comm + 1; s <= 19; ++s) {
                        sync_c1_g1_engram(p);
                        const bool wl = (s == 19) && copy_lg;
                        auto rd = engine.decode_step(tk, p++, wl, nullptr);
                        if (wl) lg = rd.logits;
                        tk = rd.next_token;
                        sync_c1_tok(tk);
                    }
                    return (rank == 0) ? compare_f32(lg, ref_lg).cos_sim : 1.0;
                };
                b2_cos = check_brb(2);
                b3_cos = check_brb(3);
            }
            int ts_st = 0, ts_bw = 0, ts_fd = -1;
            double ts_dr = 0.0, ts_vr = 0.0;
            std::vector<int32_t> ts_seq, tr_seq;
            const int ts_m = run_tree_eq(eq_ids, ref_seq, /*rig_branch_b=*/false, ts_st, ts_bw, ts_fd, ts_dr, ts_vr, &ts_seq);
            int tr_st = 0, tr_bw = 0, tr_fd = -1;
            double tr_dr = 0.0, tr_vr = 0.0;
            const int tr_m = run_tree_eq(eq_ids, ref_seq, /*rig_branch_b=*/true, tr_st, tr_bw, tr_fd, tr_dr, tr_vr, &tr_seq);
            int nat_vs_rig = 0;
            for (int i = 0; i < kEqLen && i < int(ts_seq.size()) && i < int(tr_seq.size()); ++i) {
                if (ts_seq[size_t(i)] == tr_seq[size_t(i)]) ++nat_vs_rig;
            }

            // (b) Mid (cb=2, pos > 240, 16 tok) rigged Branch B!
            std::vector<int32_t> tmid_p = eq_ids;
            while (tmid_p.size() < 245u) tmid_p.insert(tmid_p.end(), eq_ids.begin() + 1, eq_ids.end());
            std::vector<int32_t> tmid_ref;
            {
                engine.reset();
                coord.barrier();
                auto rr = engine.prefill(tmid_p, false, nullptr);
                int32_t mt = rr.next_token;
                sync_c1_tok(mt);
                tmid_ref.push_back(mt);
                for (int s = 1; s < 16; ++s) {
                    sync_c1_g1_engram(int(tmid_p.size()) + s - 1);
                    mt = engine.decode_step(tmid_ref.back(), int(tmid_p.size()) + s - 1, false, nullptr).next_token;
                    sync_c1_tok(mt);
                    tmid_ref.push_back(mt);
                }
                coord.barrier();
            }
            int tm_st = 0, tm_bw = 0, tm_fd = -1;
            double tm_dr = 0.0, tm_vr = 0.0;
            const int tm_m = run_tree_eq(tmid_p, tmid_ref, /*rig_branch_b=*/true, tm_st, tm_bw, tm_fd, tm_dr, tm_vr);

            // (c) Sparse (cb=3, pos ~ 540, 20 tok) AND boundary (pos ~ 1016..1036 across r2 clen==512!)
            std::vector<int32_t> tlc_p = eq_ids;
            while (tlc_p.size() < 540u) tlc_p.insert(tlc_p.end(), eq_ids.begin() + 1, eq_ids.end());
            std::vector<int32_t> tlc_ref;
            {
                engine.reset();
                coord.barrier();
                auto rr = engine.prefill(tlc_p, false, nullptr);
                int32_t lt = rr.next_token;
                sync_c1_tok(lt);
                tlc_ref.push_back(lt);
                for (int s = 1; s < 20; ++s) {
                    sync_c1_g1_engram(int(tlc_p.size()) + s - 1);
                    lt = engine.decode_step(tlc_ref.back(), int(tlc_p.size()) + s - 1, false, nullptr).next_token;
                    sync_c1_tok(lt);
                    tlc_ref.push_back(lt);
                }
                coord.barrier();
            }
            int tl_st = 0, tl_bw = 0, tl_fd = -1;
            double tl_dr = 0.0, tl_vr = 0.0;
            const int tl_m = run_tree_eq(tlc_p, tlc_ref, /*rig_branch_b=*/true, tl_st, tl_bw, tl_fd, tl_dr, tl_vr);

            std::vector<int32_t> tbnd_p = eq_ids;
            while (tbnd_p.size() < 1016u) tbnd_p.insert(tbnd_p.end(), eq_ids.begin() + 1, eq_ids.end());
            std::vector<int32_t> tbnd_ref;
            {
                engine.reset();
                coord.barrier();
                auto rr = engine.prefill(tbnd_p, false, nullptr);
                int32_t bt = rr.next_token;
                sync_c1_tok(bt);
                tbnd_ref.push_back(bt);
                for (int s = 1; s < 24; ++s) {
                    sync_c1_g1_engram(int(tbnd_p.size()) + s - 1);
                    bt = engine.decode_step(tbnd_ref.back(), int(tbnd_p.size()) + s - 1, false, nullptr).next_token;
                    sync_c1_tok(bt);
                    tbnd_ref.push_back(bt);
                }
                coord.barrier();
            }
            int tb_st = 0, tb_bw = 0, tb_fd = -1;
            double tb_dr = 0.0, tb_vr = 0.0;
            const int tb_m = run_tree_eq(tbnd_p, tbnd_ref, /*rig_branch_b=*/true, tb_st, tb_bw, tb_fd, tb_dr, tb_vr);

            if (rank == 0) {
                const bool brb_ok = (b2_cos >= 0.999 && b3_cos >= 0.999 && nat_vs_rig == kEqLen);
                std::printf("=== Phase 3C C1 S=6 Top-2 Root Tree Equivalence Gate ===\n");
                std::printf("  Branch-B KV commit: emit2 cos=%.6f emit3 cos=%.6f nat==rigB %d/%d (%s)\n",
                            b2_cos, b3_cos, nat_vs_rig, kEqLen, brb_ok ? "PASS" : "FAIL");
                std::printf("  Short (cb=0, nat):  %d/%d (vs T=1 decode, first_diff=%d) | steps=%d b_wins=%d draft=%.2fms verify=%.2fms\n",
                            ts_m, kEqLen, ts_fd, ts_st, ts_bw,
                            ts_dr / std::max(1, ts_st), ts_vr / std::max(1, ts_st));
                std::printf("  Short (cb=0, rigB): %d/%d (vs T=1 decode, first_diff=%d) | steps=%d b_wins=%d\n",
                            tr_m, kEqLen, tr_fd, tr_st, tr_bw);
                std::printf("  Mid   (cb=2, rigB): %d/16 (%s, first_diff=%d) | steps=%d b_wins=%d\n",
                            tm_m, (tm_m == 16) ? "EXACT PASS" : "DIFF", tm_fd, tm_st, tm_bw);
                std::printf("  Sparse(cb=3, 540+): %d/20 (%s, first_diff=%d) | steps=%d b_wins=%d\n",
                            tl_m, (tl_m == 20) ? "EXACT PASS" : "DIFF", tl_fd, tl_st, tl_bw);
                std::printf("  Edge  (1016..1040): %d/24 (%s, first_diff=%d) | steps=%d b_wins=%d\n",
                            tb_m, (tb_m == 24) ? "EXACT PASS" : "DIFF", tb_fd, tb_st, tb_bw);
            }
        }

        // 4b. Full 8-Card DSpark Benchmark across C1, C8, C16, C32, C64 with 16 diverse real natural prompts (untruncated)!
        const std::vector<std::string> real_texts = {
            "Write a clean Python implementation of quicksort with detailed comments:\n```python\n",
            "Explain the mathematical derivation of FlashAttention step by step:\n1.",
            "Write a C++20 thread-safe ring buffer class with atomic head and tail:\n```cpp\n",
            "Summarize the key differences between TCP and UDP protocols in networking:\n1.",
            "Write a Python implementation of binary search tree insert and lookup:\n```python\n",
            "Explain how modern solid-state drives manage wear leveling and garbage collection:\n1.",
            "Write a Python script using asyncio to fetch multiple URLs concurrently:\n```python\n",
            "Describe the history and architecture of the Linux virtual memory subsystem:\n1.",
            "Write a clean Python implementation of merge sort with time complexity notes:\n```python\n",
            "Explain how B-trees and LSM-trees differ in database storage engines:\n1.",
            "Write a clean implementation of Dijkstra shortest path algorithm in Rust:\n```rust\n",
            "Compare Mixture of Experts (MoE) with dense transformer models in detail:\n1.",
            "Explain the mechanics of CPU branch prediction and out-of-order execution:\n1.",
            "Write a SQL query to find the top 3 highest-paid employees per department:\n```sql\n",
            "Write a clean Python implementation of an LRU cache using OrderedDict:\n```python\n",
            "Explain how HTTPS TLS 1.3 handshake establishes an encrypted connection:\n1.",
        };
        std::vector<std::vector<int32_t>> real_prompts;
        const int32_t id_user = tok.token_id("<｜User｜>");
        const int32_t id_asst = tok.token_id("<｜Assistant｜>");
        const int32_t id_end_think = tok.token_id("</think>");
        for (const auto& s : real_texts) {
            std::vector<int32_t> ids = {tok.bos_id()};
            if (args.chat_template && id_user >= 0 && id_asst >= 0) {
                ids.push_back(id_user);
                auto enc = tok.encode(s, false);
                ids.insert(ids.end(), enc.begin(), enc.end());
                ids.push_back(id_asst);
                if (id_end_think >= 0) ids.push_back(id_end_think);
            } else {
                auto enc = tok.encode(s, false);
                ids.insert(ids.end(), enc.begin(), enc.end());
            }
            real_prompts.push_back(std::move(ids));
        }

        if (rank == 0) {
            std::printf("\n=== Speculative (%s%s) %d-Card Pure-Decode Benchmark (C1, C8, C16, C32, C64) ===\n",
                        engine.drafter_name(), args.chat_template ? ", dsv41-chat" : "", world_size);
            std::printf("  %-6s | %-5s | %8s | %8s | %8s | %8s | %10s | %10s\n",
                        "Conc", "B_loc", "draft ms", "verif ms", "step p50", "tok/step", "tok/s/usr", "Agg tok/s");
        }

        // Benchmark C1 (24 steps after 4 warmup)
        {
            engine.reset();
            coord.barrier();
            auto rp = engine.prefill(real_prompts[0], false, nullptr);
            int32_t anchor = rp.next_token;
            sync_c1_tok(anchor);
            int npos = int(real_prompts[0].size());
            auto step_c1 = [&](double& dr_ms, double& vr_ms, double& tot_ms) -> int {
                sync_c1_g1_engram(npos);
                const auto dr = engine.dspark_draft_c1(anchor, npos);
                int32_t toks6[6] = {anchor, dr.draft_tokens[0], dr.draft_tokens[1],
                                    dr.draft_tokens[2], dr.draft_tokens[3], dr.draft_tokens[4]};
                bool dummy_tr = false;
                sync_c1_verify_in(toks6, dummy_tr);
                const auto vr = engine.dspark_verify_c1(toks6, npos);
                int acc = 0;
                while (acc < 5 && vr.target_tokens[size_t(acc)] == toks6[1 + acc]) ++acc;
                int committed = acc + 1;
                int br0 = 0;
                int32_t next_a = vr.target_tokens[size_t(acc)];
                sync_c1_commit(committed, br0, next_a);
                const double tc0 = now_ms();
                engine.dspark_commit_c1(npos, committed);
                const double tc_ms = now_ms() - tc0;
                anchor = next_a;
                npos += committed;
                dr_ms = dr.draft_ms;
                vr_ms = vr.verify_ms;
                tot_ms = dr.draft_ms + vr.verify_ms + tc_ms;
                return committed;
            };
            double dm, vm, tm;
            for (int w = 0; w < 4; ++w) (void)step_c1(dm, vm, tm);
            coord.barrier();
            std::vector<double> t_all;
            double sum_dr = 0, sum_vr = 0, sum_tot = 0;
            int tot_toks = 0;
            const int N_C1 = 24;
            for (int i = 0; i < N_C1; ++i) {
                tot_toks += step_c1(dm, vm, tm);
                sum_dr += dm; sum_vr += vm; sum_tot += tm;
                t_all.push_back(tm);
            }
            coord.barrier();
            if (rank == 0) {
                std::sort(t_all.begin(), t_all.end());
                const double p50 = t_all[t_all.size() / 2];
                const double avg_t = double(tot_toks) / double(N_C1);
                const double tps = double(tot_toks) / (sum_tot * 1e-3);
                std::printf("  C%-5d | %-5d | %8.2f | %8.2f | %8.2f | %8.2f | %10.1f | %10.1f\n",
                            1, 1, sum_dr / N_C1, sum_vr / N_C1, p50, avg_t, tps, tps);
            }
        }

        // Phase 3C A/B: C1 Linear vs Adaptive S=6 Top-2 Root Tree across 5 high-entropy prose/reasoning prompts
        if (engine.c1_tree_supported()) {
            const int prose_idx[5] = {1, 3, 5, 7, 11};
            auto run_prose_ab = [&](int force_mode, double& out_tps, double& out_tok_step,
                                    double& out_dr_ms, double& out_vr_ms, int& out_tree_st, int& out_bw) {
                double sum_dr = 0, sum_vr = 0, sum_tot = 0;
                int tot_toks = 0, tot_steps = 0;
                out_tree_st = 0;
                out_bw = 0;
                for (int pi : prose_idx) {
                    const auto& p_ids = real_prompts[size_t(pi)];
                    engine.reset();
                    coord.barrier();
                    auto rp = engine.prefill(p_ids, false, nullptr);
                    int32_t anchor = rp.next_token;
                    sync_c1_tok(anchor);
                    int npos = int(p_ids.size());
                    for (int s = 0; s < 24; ++s) {
                        sync_c1_g1_engram(npos);
                        const auto dr = engine.dspark_draft_c1(anchor, npos, force_mode);
                        int32_t toks6[6] = {anchor, dr.draft_tokens[0], dr.draft_tokens[1],
                                            dr.draft_tokens[2], dr.draft_tokens[3], dr.draft_tokens[4]};
                        bool is_tr = dr.is_tree;
                        sync_c1_verify_in(toks6, is_tr);
                        const auto vr = engine.dspark_verify_c1(toks6, npos, false, is_tr);
                        int committed = 1, branch = 0;
                        int32_t next_a = 0;
                        const double tc0 = now_ms();
                        if (is_tr) {
                            ++out_tree_st;
                            const int32_t t0 = vr.target_tokens[0];
                            if (t0 == toks6[1]) {
                                int acc = 1;
                                while (acc < 3 && vr.target_tokens[size_t(acc)] == toks6[1 + acc]) ++acc;
                                committed = acc + 1;
                                next_a = vr.target_tokens[size_t(acc)];
                            } else if (t0 == toks6[4]) {
                                branch = 1;
                                if (vr.target_tokens[4] == toks6[5]) {
                                    committed = 3;
                                    next_a = vr.target_tokens[5];
                                } else {
                                    committed = 2;
                                    next_a = vr.target_tokens[4];
                                }
                            } else {
                                committed = 1;
                                next_a = t0;
                            }
                            sync_c1_commit(committed, branch, next_a);
                            if (branch == 1) ++out_bw;
                            anchor = next_a;
                            engine.dspark_commit_c1_tree(npos, committed, branch);
                        } else {
                            int acc = 0;
                            while (acc < 5 && vr.target_tokens[size_t(acc)] == toks6[1 + acc]) ++acc;
                            committed = acc + 1;
                            next_a = vr.target_tokens[size_t(acc)];
                            sync_c1_commit(committed, branch, next_a);
                            anchor = next_a;
                            engine.dspark_commit_c1(npos, committed);
                        }
                        const double tc_ms = now_ms() - tc0;
                        npos += committed;
                        if (s >= 2) {  // skip 2 warmup steps per prompt
                            tot_toks += committed;
                            ++tot_steps;
                            sum_dr += dr.draft_ms;
                            sum_vr += vr.verify_ms;
                            sum_tot += dr.draft_ms + vr.verify_ms + tc_ms;
                        }
                    }
                    coord.barrier();
                }
                out_tok_step = double(tot_toks) / std::max(1, tot_steps);
                out_dr_ms = sum_dr / std::max(1, tot_steps);
                out_vr_ms = sum_vr / std::max(1, tot_steps);
                out_tps = double(tot_toks) / std::max(1e-6, sum_tot * 1e-3);
            };
            double lin_tps = 0, lin_ts = 0, lin_dr = 0, lin_vr = 0;
            int lin_tr = 0, lin_bw = 0;
            run_prose_ab(-1, lin_tps, lin_ts, lin_dr, lin_vr, lin_tr, lin_bw);
            double tr_tps = 0, tr_ts = 0, tr_dr = 0, tr_vr = 0;
            int tr_tr = 0, tr_bw = 0;
            run_prose_ab(0, tr_tps, tr_ts, tr_dr, tr_vr, tr_tr, tr_bw);
            if (rank == 0) {
                std::printf("  [Prose5 A/B] Linear: %.1f tok/s (%.2f tok/st, dr=%.2f vr=%.2f) | "
                            "Tree: %.1f tok/s (%.2f tok/st, dr=%.2f vr=%.2f, tree=%d/120, b_wins=%d, delta=%+.1f%%)\n",
                            lin_tps, lin_ts, lin_dr, lin_vr,
                            tr_tps, tr_ts, tr_dr, tr_vr, tr_tr, tr_bw,
                            100.0 * (tr_tps - lin_tps) / std::max(1e-6, lin_tps));
            }
        }

        // Benchmark DPxEP buckets: B_local in {1, 2, 4, 8} -> C8, C16, C32, C64
        // Equal-length prefill WITHOUT truncating any prompt ending: left-pad shorter prompts with '\n' after BOS!
        size_t max_plen = 0;
        for (const auto& vp : real_prompts) max_plen = std::max(max_plen, vp.size());
        const auto nl_enc = tok.encode("\n", false);
        const int32_t nl_tok = nl_enc.empty() ? 198 : nl_enc[0];
        std::vector<std::vector<int32_t>> eq_prompts = real_prompts;
        for (auto& vp : eq_prompts) {
            if (vp.size() < max_plen) {
                vp.insert(vp.begin() + 1, max_plen - vp.size(), nl_tok);
            }
        }

        const int buckets[6] = {1, 2, 4, 8, 16, 32};
        const int N_DP = 20;
        if (world_size == 4 && !tp4) {
            for (int conc : {2, 3}) {
                engine.reset();
                engine.prepare_dspark_dp(1);
                coord.barrier();

                const auto& p_ids = eq_prompts[size_t((rank * 3) % int(eq_prompts.size()))];
                const auto rp = engine.prefill_slot(0, p_ids, /*dp_mode=*/true, false, nullptr);
                int32_t anchor = rp.next_token;
                int32_t npos = int32_t(p_ids.size());
                const uint8_t am[1] = {uint8_t(rank < conc ? 1 : 0)};
                coord.barrier();

                auto step_partial = [&](double& dr_ms, double& vr_ms, double& tot_ms) -> int {
                    const auto dr = engine.dspark_draft_batch(&anchor, &npos, 1);
                    int32_t toks6[6] = {anchor, dr.draft_tokens[0], dr.draft_tokens[1],
                                        dr.draft_tokens[2], dr.draft_tokens[3], dr.draft_tokens[4]};
                    const auto vr = engine.dspark_verify_batch(toks6, &npos, 1, am);
                    int acc = 0;
                    while (acc < 5 && vr.target_tokens[size_t(acc)] == dr.draft_tokens[size_t(acc)]) ++acc;
                    int32_t comm[1] = {am[0] ? (acc + 1) : 0};
                    if (am[0]) anchor = vr.target_tokens[size_t(acc)];
                    const double tc0 = now_ms();
                    engine.dspark_commit_batch(&npos, comm, 1);
                    const double tc_ms = now_ms() - tc0;
                    npos += comm[0];
                    dr_ms = dr.draft_ms;
                    vr_ms = vr.verify_ms;
                    tot_ms = dr.draft_ms + vr.verify_ms + tc_ms;
                    return comm[0];
                };

                double dm, vm, tm;
                for (int w = 0; w < 4; ++w) (void)step_partial(dm, vm, tm);
                coord.barrier();

                std::vector<double> t_all;
                double sum_dr = 0, sum_vr = 0, sum_tot = 0;
                int local_toks = 0;
                for (int i = 0; i < N_DP; ++i) {
                    local_toks += step_partial(dm, vm, tm);
                    sum_dr += dm; sum_vr += vm; sum_tot += tm;
                    t_all.push_back(tm);
                }
                coord.barrier();
                if (rank == 0) {
                    std::sort(t_all.begin(), t_all.end());
                    const double p50 = t_all[t_all.size() / 2];
                    const double avg_t = double(local_toks) / double(N_DP);
                    const double usr_tps = (avg_t * 1000.0) / (sum_tot / double(N_DP));
                    const double agg_tps = usr_tps * double(conc);
                    std::printf("  C%-5d | %-5d | %8.2f | %8.2f | %8.2f | %8.2f | %10.1f | %10.1f\n",
                                conc, 1, sum_dr / N_DP, sum_vr / N_DP, p50, avg_t, usr_tps, agg_tps);
                }
            }
        } else if (world_size == 4 && tp4 && cfg.max_slots >= 4) {
            // TP4-Dense C3 benchmark: 3 active slots inside B=4 bucket (tok_active masks slot 3 out of MoE!)
            const int B = 4;
            const int conc = 3;
            engine.reset();
            engine.prepare_dspark_dp(B);
            coord.barrier();

            std::vector<int32_t> anchors(size_t(B), 0);
            std::vector<int32_t> npos(size_t(B), 0);
            const uint8_t am[4] = {1, 1, 1, 0};
            for (int b = 0; b < B; ++b) {
                const auto& p_ids = eq_prompts[size_t((b * 5) % int(eq_prompts.size()))];
                const auto rp = engine.prefill_slot(b, p_ids, /*dp_mode=*/false, false, nullptr);
                anchors[size_t(b)] = rp.next_token;
                npos[size_t(b)] = int32_t(p_ids.size());
            }
            coord.barrier();

            const bool use_varlen3 = engine.mtp_varlen_enabled();
            auto step_c3 = [&](double& dr_ms, double& vr_ms, double& tot_ms, int& vtok_out) -> int {
                const auto dr = engine.dspark_draft_batch(anchors.data(), npos.data(), B);
                int32_t vlen[4] = {6, 6, 6, 0};
                if (use_varlen3) {
                    const float* probs = dr.conf_probs.empty() ? nullptr : dr.conf_probs.data();
                    const auto prop = engine.mtp_varlen().prepare_rank(B, am, nullptr, nullptr, probs);
                    const int target_q = engine.mtp_varlen().sync_via_shm(coord, rank, prop);
                    engine.mtp_varlen().assign_verify_lens(B, am, nullptr, nullptr, prop, target_q, vlen);
                }
                int32_t toks6[24];
                for (int b = 0; b < B; ++b) {
                    toks6[b * 6] = anchors[size_t(b)];
                    for (int k = 0; k < 5; ++k) toks6[b * 6 + 1 + k] = dr.draft_tokens[size_t(b * 5 + k)];
                }
                const auto vr = engine.dspark_verify_batch(toks6, npos.data(), B, am, use_varlen3 ? vlen : nullptr);
                int32_t comm[4] = {0, 0, 0, 0};
                int step_toks = 0;
                vtok_out = 0;
                for (int b = 0; b < conc; ++b) {
                    const int max_draft = use_varlen3 ? std::clamp(int(vlen[b]) - 1, 0, 5) : 5;
                    int acc = 0;
                    while (acc < max_draft && vr.target_tokens[size_t(b * 6 + acc)] == dr.draft_tokens[size_t(b * 5 + acc)]) ++acc;
                    comm[b] = acc + 1;
                    anchors[size_t(b)] = vr.target_tokens[size_t(b * 6 + acc)];
                    step_toks += comm[b];
                    vtok_out += vlen[b];
                }
                const double tc0 = now_ms();
                engine.dspark_commit_batch(npos.data(), comm, B);
                const double tc_ms = now_ms() - tc0;
                for (int b = 0; b < conc; ++b) npos[size_t(b)] += comm[b];
                dr_ms = dr.draft_ms;
                vr_ms = vr.verify_ms;
                tot_ms = dr.draft_ms + vr.verify_ms + tc_ms;
                return step_toks;
            };

            double dm, vm, tm;
            int vt = 0;
            for (int w = 0; w < 4; ++w) (void)step_c3(dm, vm, tm, vt);
            coord.barrier();

            std::vector<double> t_all;
            double sum_dr = 0, sum_vr = 0, sum_tot = 0;
            int local_toks = 0, vtok_tot = 0;
            for (int i = 0; i < N_DP; ++i) {
                local_toks += step_c3(dm, vm, tm, vt);
                vtok_tot += vt;
                sum_dr += dm; sum_vr += vm; sum_tot += tm;
                t_all.push_back(tm);
            }
            coord.barrier();
            if (rank == 0) {
                std::sort(t_all.begin(), t_all.end());
                const double p50 = t_all[t_all.size() / 2];
                const double avg_t = double(local_toks) / double(N_DP * conc);
                const double usr_tps = (avg_t * 1000.0) / (sum_tot / double(N_DP));
                const double agg_tps = usr_tps * double(conc);
                std::printf("  C%-5d | %-5d | %8.2f | %8.2f | %8.2f | %8.2f | %10.1f | %10.1f",
                            conc, B, sum_dr / N_DP, sum_vr / N_DP, p50, avg_t, usr_tps, agg_tps);
                if (use_varlen3) {
                    const double avg_v = double(vtok_tot) / double(N_DP * conc);
                    std::printf("  [mtp_vlen=%.2f,T_ver=%.1f]", avg_v, avg_v * double(conc));
                }
                std::printf("\n");
            }
        }
        for (int B : buckets) {
            if (B > cfg.max_slots || B > Dsv41Engine::kVerifyBatchMax) continue;
            if (B > 16 && !tp4) continue;
            const int k_ver = (B >= 64) ? 2 : ((B >= 32) ? 3 : 6);
            const int k_drf = k_ver - 1;
            engine.reset();
            engine.prepare_dspark_dp(B);
            coord.barrier();

            std::vector<int32_t> anchors(size_t(B), 0);
            std::vector<int32_t> npos(size_t(B), 0);
            const int src_r = engine.dp_rank();
            for (int b = 0; b < B; ++b) {
                const auto& p_ids = eq_prompts[size_t((src_r * 3 + b * 5) % int(eq_prompts.size()))];
                const auto rp = engine.prefill_slot(b, p_ids, /*dp_mode=*/!single_dp, false, nullptr);
                anchors[size_t(b)] = rp.next_token;
                npos[size_t(b)] = int32_t(p_ids.size());
            }
            coord.barrier();

            auto step_dp = [&](double& dr_ms, double& vr_ms, double& tot_ms, int& slot0_toks) -> int {
                const auto dr = engine.dspark_draft_batch(anchors.data(), npos.data(), B);
                int32_t toks6[Dsv41Engine::kMaxVerifyTokens];
                for (int b = 0; b < B; ++b) {
                    toks6[b * k_ver] = anchors[size_t(b)];
                    for (int k = 0; k < k_drf; ++k) toks6[b * k_ver + 1 + k] = dr.draft_tokens[size_t(b * 5 + k)];
                }
                const auto vr = engine.dspark_verify_batch(toks6, npos.data(), B);
                int32_t comm[Dsv41Engine::kVerifyBatchMax];
                int step_toks = 0;
                for (int b = 0; b < B; ++b) {
                    int acc = 0;
                    while (acc < k_drf && vr.target_tokens[size_t(b * k_ver + acc)] == dr.draft_tokens[size_t(b * 5 + acc)]) ++acc;
                    comm[b] = acc + 1;
                    anchors[size_t(b)] = vr.target_tokens[size_t(b * k_ver + acc)];
                    step_toks += comm[b];
                }
                slot0_toks = comm[0];
                const double tc0 = now_ms();
                engine.dspark_commit_batch(npos.data(), comm, B);
                const double tc_ms = now_ms() - tc0;
                for (int b = 0; b < B; ++b) npos[size_t(b)] += comm[b];
                dr_ms = dr.draft_ms;
                vr_ms = vr.verify_ms;
                tot_ms = dr.draft_ms + vr.verify_ms + tc_ms;
                return step_toks;
            };

            double dm, vm, tm;
            int s0t = 0;
            for (int w = 0; w < 4; ++w) (void)step_dp(dm, vm, tm, s0t);
            coord.barrier();

            std::vector<double> t_all;
            double sum_dr = 0, sum_vr = 0, sum_tot = 0;
            int local_toks = 0, s0_tot = 0, ver_tok_tot = 0;
            int slot_tots[64] = {};
            const bool use_varlen = engine.mtp_varlen_enabled() && (B >= (tp4 ? 2 : 4) && B <= 16);
            for (int i = 0; i < N_DP; ++i) {
                const auto dr = engine.dspark_draft_batch(anchors.data(), npos.data(), B);
                int32_t vlen[Dsv41Engine::kVerifyBatchMax];
                for (int b = 0; b < B; ++b) vlen[b] = k_ver;
                if (use_varlen) {
                    const float* probs = dr.conf_probs.empty() ? nullptr : dr.conf_probs.data();
                    const auto prop = engine.mtp_varlen().prepare_rank(B, nullptr, nullptr, nullptr, probs);
                    const int target_q = engine.mtp_varlen().sync_via_shm(coord, rank, prop);
                    engine.mtp_varlen().assign_verify_lens(B, nullptr, nullptr, nullptr, prop, target_q, vlen);
                }
                int32_t toks6[Dsv41Engine::kMaxVerifyTokens];
                for (int b = 0; b < B; ++b) {
                    toks6[b * k_ver] = anchors[size_t(b)];
                    for (int k = 0; k < k_drf; ++k) toks6[b * k_ver + 1 + k] = dr.draft_tokens[size_t(b * 5 + k)];
                }
                const auto vr = engine.dspark_verify_batch(toks6, npos.data(), B, nullptr, use_varlen ? vlen : nullptr);
                int32_t comm[Dsv41Engine::kVerifyBatchMax];
                int step_toks = 0;
                for (int b = 0; b < B; ++b) {
                    const int max_draft = use_varlen ? std::clamp(int(vlen[b]) - 1, 0, k_drf) : k_drf;
                    int acc = 0;
                    while (acc < max_draft && vr.target_tokens[size_t(b * k_ver + acc)] == dr.draft_tokens[size_t(b * 5 + acc)]) ++acc;
                    comm[b] = acc + 1;
                    anchors[size_t(b)] = vr.target_tokens[size_t(b * k_ver + acc)];
                    step_toks += comm[b];
                    slot_tots[b] += comm[b];
                    ver_tok_tot += vlen[b];
                }
                s0t = comm[0];
                const double tc0 = now_ms();
                engine.dspark_commit_batch(npos.data(), comm, B);
                const double tc_ms = now_ms() - tc0;
                for (int b = 0; b < B; ++b) npos[size_t(b)] += comm[b];
                dm = dr.draft_ms; vm = vr.verify_ms; tm = dm + vm + tc_ms;
                local_toks += step_toks;
                s0_tot += s0t;
                sum_dr += dm; sum_vr += vm; sum_tot += tm;
                t_all.push_back(tm);
            }
            coord.barrier();
            if (rank == 0) {
                std::sort(t_all.begin(), t_all.end());
                const double p50 = t_all[t_all.size() / 2];
                const double avg_t = double(local_toks) / double(N_DP * B);
                const double s0_avg = double(s0_tot) / double(N_DP);
                const int conc = engine.dp_groups() * B;
                const double usr_tps = (avg_t * 1000.0) / (sum_tot / double(N_DP));
                const double agg_tps = usr_tps * double(conc);
                std::printf("  C%-5d | %-5d | %8.2f | %8.2f | %8.2f | %5.2f(s0:%.2f) | %10.1f | %10.1f",
                            conc, B, sum_dr / N_DP, sum_vr / N_DP, p50, avg_t, s0_avg, usr_tps, agg_tps);
                if (use_varlen) {
                    const double avg_v = double(ver_tok_tot) / double(N_DP * B);
                    std::printf("  [mtp_vlen=%.2f,T_ver=%.1f]", avg_v, avg_v * double(conc));
                }
                if (B > 1) {
                    std::printf("  [slots:");
                    for (int b = 0; b < B; ++b) std::printf(" %.2f", double(slot_tots[b]) / double(N_DP));
                    std::printf("]");
                }
                std::printf("\n");
            }
        }

        // 4c. Optional Long-Context (pos ~ 1024, sparse cb=2!) Speculative Benchmark (DFly2 index sharing vs DSpark!)
        if (args.bench_long_ctx) {
            std::string long_txt =
                "You are reviewing a multi-card C++20 inference engine for DeepSeek-V4.1-Flash on Intel Gaudi2.\n"
                "Below are design notes covering memory layout, attention sparsity, MoE routing, and speculative decoding:\n\n";
            for (int rep = 0; rep < 14; ++rep) {
                long_txt += "Section " + std::to_string(rep + 1) + ": "
                    "DeepSeek-V4.1-Flash uses 40 transformer layers with mHC=4 residual streams, 64 attention heads of dim 512, "
                    "a 128-token local sliding window, and compressed global latents produced at layers 2, 8, 14 (ratio 2) and "
                    "layer 20 (ratio 1). At layers 28, 32, and 36, the sparse indexer selects the top-512 global KV entries from "
                    "layer 20's cache using 32 indexer heads of dim 128. DFly2 pairs each of its 3 draft layers with target layers "
                    "28, 32, and 36, reading both the target's 128-token local window and its top-512 sparse global entries with "
                    "zero drafter KV cache. Each draft step runs 128 MXFP4 routed experts (top-3) plus 1 BF16 shared expert.\n";
            }
            long_txt += "\nBased on Section 7 and Section 12 above, write a clean C++20 summary function returning the paired target layer IDs and top-k size:\n```cpp\n";
            std::vector<int32_t> long_ids = {tok.bos_id()};
            if (args.chat_template && id_user >= 0 && id_asst >= 0) {
                long_ids.push_back(id_user);
                auto enc = tok.encode(long_txt, false);
                long_ids.insert(long_ids.end(), enc.begin(), enc.end());
                long_ids.push_back(id_asst);
                if (id_end_think >= 0) long_ids.push_back(id_end_think);
            } else {
                auto enc = tok.encode(long_txt, false);
                long_ids.insert(long_ids.end(), enc.begin(), enc.end());
            }
            if (int(long_ids.size()) > 1000) long_ids.resize(1000);
            engine.reset();
            coord.barrier();
            auto rp = engine.prefill(long_ids, false, nullptr);
            int32_t anchor = rp.next_token;
            int npos = int(long_ids.size());
            double sum_dr = 0, sum_vr = 0, sum_tot = 0;
            int tot_toks = 0;
            constexpr int N_LC = 24;
            for (int w = 0; w < 2; ++w) {
                const auto dr = engine.dspark_draft_c1(anchor, npos);
                int32_t toks6[6] = {anchor, dr.draft_tokens[0], dr.draft_tokens[1],
                                    dr.draft_tokens[2], dr.draft_tokens[3], dr.draft_tokens[4]};
                const auto vr = engine.dspark_verify_c1(toks6, npos);
                int acc = 0;
                while (acc < 5 && vr.target_tokens[size_t(acc)] == dr.draft_tokens[size_t(acc)]) ++acc;
                engine.dspark_commit_c1(npos, acc + 1);
                anchor = vr.target_tokens[size_t(acc)];
                npos += acc + 1;
            }
            coord.barrier();
            for (int i = 0; i < N_LC; ++i) {
                const auto dr = engine.dspark_draft_c1(anchor, npos);
                int32_t toks6[6] = {anchor, dr.draft_tokens[0], dr.draft_tokens[1],
                                    dr.draft_tokens[2], dr.draft_tokens[3], dr.draft_tokens[4]};
                const auto vr = engine.dspark_verify_c1(toks6, npos);
                int acc = 0;
                while (acc < 5 && vr.target_tokens[size_t(acc)] == dr.draft_tokens[size_t(acc)]) ++acc;
                const int committed = acc + 1;
                const double tc0 = now_ms();
                engine.dspark_commit_c1(npos, committed);
                const double tc_ms = now_ms() - tc0;
                anchor = vr.target_tokens[size_t(acc)];
                npos += committed;
                sum_dr += dr.draft_ms; sum_vr += vr.verify_ms; sum_tot += dr.draft_ms + vr.verify_ms + tc_ms;
                tot_toks += committed;
            }
            coord.barrier();
            if (rank == 0) {
                const double avg_t = double(tot_toks) / double(N_LC);
                const double tps = double(tot_toks) / (sum_tot * 1e-3);
                std::printf("\n=== Long-Context Speculative (%s, prompt=%zu, end_pos=%d, cb=2 sparse!) ===\n",
                            engine.drafter_name(), long_ids.size(), npos);
                std::printf("  C1-Long | prefill=%.1f ms | draft=%.2f ms | verify=%.2f ms | step=%.2f ms | %.2f tok/step | %.1f tok/s\n",
                            rp.step_ms, sum_dr / N_LC, sum_vr / N_LC, sum_tot / N_LC, avg_t, tps);
            }
        }
    }

    // ---- 5. Frozen EAT 4-Axis Benchmark Suite (--bench-eat for DFly2+Core+Prefill+128K; --bench-eat-dspark for DSpark) ----
    bool eat_gates_ok = true;
    if (args.bench_eat || args.bench_eat_dspark) {
        Tokenizer tok(args.ckpt_dir + "/tokenizer.json");
        auto now_ms = []() {
            return std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
        };
        const int32_t id_user = tok.token_id("<｜User｜>");
        const int32_t id_asst = tok.token_id("<｜Assistant｜>");
        const int32_t id_end_think = tok.token_id("</think>");
        auto encode_prompt = [&](const std::string& s, bool use_chat) {
            std::vector<int32_t> ids = {tok.bos_id()};
            if (use_chat && id_user >= 0 && id_asst >= 0) {
                ids.push_back(id_user);
                auto enc = tok.encode(s, false);
                ids.insert(ids.end(), enc.begin(), enc.end());
                ids.push_back(id_asst);
                if (id_end_think >= 0) ids.push_back(id_end_think);
            } else {
                auto enc = tok.encode(s, false);
                ids.insert(ids.end(), enc.begin(), enc.end());
            }
            return ids;
        };

        const std::vector<std::string> real_texts = {
            "Write a clean Python implementation of quicksort with detailed comments:\n```python\n",
            "Explain the mathematical derivation of FlashAttention step by step:\n1.",
            "Write a C++20 thread-safe ring buffer class with atomic head and tail:\n```cpp\n",
            "Summarize the key differences between TCP and UDP protocols in networking:\n1.",
            "Write a Python implementation of binary search tree insert and lookup:\n```python\n",
            "Explain how modern solid-state drives manage wear leveling and garbage collection:\n1.",
            "Write a Python script using asyncio to fetch multiple URLs concurrently:\n```python\n",
            "Describe the history and architecture of the Linux virtual memory subsystem:\n1.",
            "Write a clean Python implementation of merge sort with time complexity notes:\n```python\n",
            "Explain how B-trees and LSM-trees differ in database storage engines:\n1.",
            "Write a clean implementation of Dijkstra shortest path algorithm in Rust:\n```rust\n",
            "Compare Mixture of Experts (MoE) with dense transformer models in detail:\n1.",
            "Explain the mechanics of CPU branch prediction and out-of-order execution:\n1.",
            "Write a SQL query to find the top 3 highest-paid employees per department:\n```sql\n",
            "Write a clean Python implementation of an LRU cache using OrderedDict:\n```python\n",
            "Explain how HTTPS TLS 1.3 handshake establishes an encrypted connection:\n1.",
        };

        auto make_long_prompt = [&](int target_len, bool use_chat) {
            std::string txt =
                "You are reviewing a multi-card C++20 inference engine for DeepSeek-V4.1-Flash on Intel Gaudi2.\n"
                "Below are design notes covering memory layout, attention sparsity, MoE routing, and speculative decoding:\n\n";
            const int reps = std::max(36, target_len / 80 + 4);
            for (int rep = 0; rep < reps; ++rep) {
                txt += "Section " + std::to_string(rep + 1) + ": "
                    "DeepSeek-V4.1-Flash uses 40 transformer layers with mHC=4 residual streams, 64 attention heads of dim 512, "
                    "a 128-token local sliding window, and compressed global latents produced at layers 2, 8, 14 (ratio 2) and "
                    "layer 20 (ratio 1). At layers 28, 32, and 36, the sparse indexer selects the top-512 global KV entries from "
                    "layer 20's cache using 32 indexer heads of dim 128. DFly2 pairs each of its 3 draft layers with target layers "
                    "28, 32, and 36, reading both the target's 128-token local window and its top-512 sparse global entries with "
                    "zero drafter KV cache. Each draft step runs 128 MXFP4 routed experts (top-3) plus 1 BF16 shared expert.\n";
            }
            txt += "\nBased on Section 7 and Section 12 above, write a clean C++20 summary function returning the paired target layer IDs and top-k size:\n```cpp\n";
            auto ids = encode_prompt(txt, use_chat);
            if (int(ids.size()) > target_len) ids.resize(size_t(target_len));
            while (int(ids.size()) < target_len) ids.push_back(ids[size_t(ids.size() % 128) + 1]);
            return ids;
        };

        const bool use_chat = args.bench_eat;  // DFly2 uses dsv41-chat; DSpark uses raw!
        std::vector<std::vector<int32_t>> prompts;
        for (const auto& s : real_texts) prompts.push_back(encode_prompt(s, use_chat));
        size_t max_plen = 0;
        for (const auto& vp : prompts) max_plen = std::max(max_plen, vp.size());
        const auto nl_enc = tok.encode("\n", false);
        const int32_t nl_tok = nl_enc.empty() ? 198 : nl_enc[0];
        std::vector<std::vector<int32_t>> eq_prompts = prompts;
        for (auto& vp : eq_prompts) {
            if (vp.size() < max_plen) vp.insert(vp.begin() + 1, max_plen - vp.size(), nl_tok);
        }

        // Helper: 6-slot teacher-forced verify vs decode_step exactness + 16-token greedy equivalence gate
        auto run_spec_eq_gate = [&](const char* gate_name) {
            const auto eq_ids = encode_prompt("Explain how a transformer self-attention layer works in detail:\n", false);
            engine.reset();
            engine.prepare_dspark_c1();
            coord.barrier();
            auto rp2 = engine.prefill(eq_ids, false, nullptr);
            auto dr2 = engine.dspark_draft_c1(rp2.next_token, int(eq_ids.size()));
            int32_t t6[6] = {rp2.next_token, dr2.draft_tokens[0], dr2.draft_tokens[1],
                             dr2.draft_tokens[2], dr2.draft_tokens[3], dr2.draft_tokens[4]};
            auto vr2 = engine.dspark_verify_c1(t6, int(eq_ids.size()));
            if (tp4) engine.gather_tp4_logits(0, 6);
            coord.barrier();
            std::vector<std::vector<float>> v_lgs(6);
            if (rank == 0) {
                for (int k = 0; k < 6; ++k) engine.download_slot_logits(k, v_lgs[size_t(k)]);
            }

            // Teacher-forced 6 sequential decode_step calls on identical t6[0..5]
            engine.reset();
            coord.barrier();
            (void)engine.prefill(eq_ids, false, nullptr);
            double min_vcos = 1.0;
            int slot_matches = 0;
            for (int k = 0; k < 6; ++k) {
                auto rd = engine.decode_step(t6[k], int(eq_ids.size()) + k, /*copy_logits=*/copy_lg, nullptr);
                if (rank == 0) {
                    const double c = compare_f32(v_lgs[size_t(k)], rd.logits).cos_sim;
                    if (c < min_vcos) min_vcos = c;
                    if (vr2.target_tokens[size_t(k)] == rd.next_token) ++slot_matches;
                }
            }
            coord.barrier();

            // Multi-step greedy rollout check (16 tokens, verifies commit + rollback across multiple steps)
            constexpr int kEqLen = 16;
            std::vector<int32_t> ref_seq;
            {
                engine.reset();
                coord.barrier();
                auto r0p = engine.prefill(eq_ids, false, nullptr);
                int32_t cur = r0p.next_token;
                int p = int(eq_ids.size());
                ref_seq.push_back(cur);
                for (int i = 1; i < kEqLen; ++i) {
                    auto rds = engine.decode_step(cur, p++, false, nullptr);
                    cur = rds.next_token;
                    ref_seq.push_back(cur);
                }
                coord.barrier();
            }
            std::vector<int32_t> spec_seq;
            {
                engine.reset();
                engine.prepare_dspark_c1();
                coord.barrier();
                auto r0p = engine.prefill(eq_ids, false, nullptr);
                int32_t anchor = r0p.next_token;
                int npos = int(eq_ids.size());
                spec_seq.push_back(anchor);
                while (int(spec_seq.size()) < kEqLen) {
                    auto dr = engine.dspark_draft_c1(anchor, npos);
                    int32_t toks6[6] = {anchor, dr.draft_tokens[0], dr.draft_tokens[1],
                                        dr.draft_tokens[2], dr.draft_tokens[3], dr.draft_tokens[4]};
                    auto vr = engine.dspark_verify_c1(toks6, npos);
                    int acc = 0;
                    while (acc < 5 && vr.target_tokens[size_t(acc)] == dr.draft_tokens[size_t(acc)]) ++acc;
                    const int committed = acc + 1;
                    engine.dspark_commit_c1(npos, committed);
                    for (int j = 0; j < acc; ++j) spec_seq.push_back(dr.draft_tokens[size_t(j)]);
                    anchor = vr.target_tokens[size_t(acc)];
                    spec_seq.push_back(anchor);
                    npos += committed;
                }
                coord.barrier();
            }
            int eq_match = 0;
            for (int i = 0; i < kEqLen; ++i) eq_match += (ref_seq[size_t(i)] == spec_seq[size_t(i)]);
            if (rank == 0) {
                const bool ok = (min_vcos >= 0.995) && (slot_matches >= 5) && (eq_match == kEqLen);
                if (!ok) eat_gates_ok = false;
                std::printf("EAT_GATE %s=%s slots=%d/6 min_vcos=%.6f rollout=%d/%d\n",
                            gate_name, ok ? "PASS" : "FAIL", slot_matches, min_vcos, eq_match, kEqLen);
            }
        };

        // Helper: C1 speculative benchmark
        auto run_spec_c1 = [&](const char* metric_name, const std::vector<int32_t>& pids, int n_steps) {
            engine.reset();
            engine.prepare_dspark_c1();
            coord.barrier();
            auto rp = engine.prefill(pids, false, nullptr);
            int32_t anchor = rp.next_token;
            int npos = int(pids.size());
            auto step_one = [&](double& tot_ms) -> int {
                const auto dr = engine.dspark_draft_c1(anchor, npos);
                int32_t toks6[6] = {anchor, dr.draft_tokens[0], dr.draft_tokens[1],
                                    dr.draft_tokens[2], dr.draft_tokens[3], dr.draft_tokens[4]};
                const auto vr = engine.dspark_verify_c1(toks6, npos);
                int acc = 0;
                while (acc < 5 && vr.target_tokens[size_t(acc)] == dr.draft_tokens[size_t(acc)]) ++acc;
                const int committed = acc + 1;
                const double tc0 = now_ms();
                engine.dspark_commit_c1(npos, committed);
                const double tc_ms = now_ms() - tc0;
                anchor = vr.target_tokens[size_t(acc)];
                npos += committed;
                tot_ms = dr.draft_ms + vr.verify_ms + tc_ms;
                return committed;
            };
            double tm = 0.0;
            for (int w = 0; w < 4; ++w) (void)step_one(tm);
            coord.barrier();
            double sum_tot = 0.0;
            int tot_toks = 0;
            for (int i = 0; i < n_steps; ++i) {
                tot_toks += step_one(tm);
                sum_tot += tm;
            }
            coord.barrier();
            if (rank == 0) {
                const double tps = double(tot_toks) / (sum_tot * 1e-3);
                std::printf("EAT_METRIC %s=%.4f (avg_tok=%.2f step=%.2fms)\n",
                            metric_name, tps, double(tot_toks) / double(n_steps), sum_tot / double(n_steps));
            }
        };

        // Helper: DPxEP speculative benchmark for a given B_local
        auto run_spec_dp = [&](const char* metric_name, int B, int n_steps) {
            engine.reset();
            engine.prepare_dspark_dp(B);
            coord.barrier();
            std::vector<int32_t> anchors(size_t(B), 0), npos(size_t(B), 0);
            const int src_r = tp4 ? 0 : rank;
            for (int b = 0; b < B; ++b) {
                const auto& p_ids = eq_prompts[size_t((src_r * 3 + b * 5) % int(eq_prompts.size()))];
                const auto rp = engine.prefill_slot(b, p_ids, /*dp_mode=*/!tp4, false, nullptr);
                anchors[size_t(b)] = rp.next_token;
                npos[size_t(b)] = int32_t(p_ids.size());
            }
            coord.barrier();
            auto step_dp = [&](double& tot_ms) -> int {
                const auto dr = engine.dspark_draft_batch(anchors.data(), npos.data(), B);
                int32_t toks6[48];
                for (int b = 0; b < B; ++b) {
                    toks6[b * 6] = anchors[size_t(b)];
                    for (int k = 0; k < 5; ++k) toks6[b * 6 + 1 + k] = dr.draft_tokens[size_t(b * 5 + k)];
                }
                const auto vr = engine.dspark_verify_batch(toks6, npos.data(), B);
                int32_t comm[8];
                int step_toks = 0;
                for (int b = 0; b < B; ++b) {
                    int acc = 0;
                    while (acc < 5 && vr.target_tokens[size_t(b * 6 + acc)] == dr.draft_tokens[size_t(b * 5 + acc)]) ++acc;
                    comm[b] = acc + 1;
                    anchors[size_t(b)] = vr.target_tokens[size_t(b * 6 + acc)];
                    step_toks += comm[b];
                }
                const double tc0 = now_ms();
                engine.dspark_commit_batch(npos.data(), comm, B);
                const double tc_ms = now_ms() - tc0;
                for (int b = 0; b < B; ++b) npos[size_t(b)] += comm[b];
                tot_ms = dr.draft_ms + vr.verify_ms + tc_ms;
                return step_toks;
            };
            double tm = 0.0;
            for (int w = 0; w < 4; ++w) (void)step_dp(tm);
            coord.barrier();
            double sum_tot = 0.0;
            int local_toks = 0;
            for (int i = 0; i < n_steps; ++i) {
                local_toks += step_dp(tm);
                sum_tot += tm;
            }
            coord.barrier();
            if (rank == 0) {
                const double avg_t = double(local_toks) / double(n_steps * B);
                const int conc = (tp4 ? 1 : world_size) * B;
                const double agg_tps = (avg_t * 1000.0 / (sum_tot / double(n_steps))) * double(conc);
                std::printf("EAT_METRIC %s=%.4f (C%d avg_tok=%.2f step=%.2fms)\n",
                            metric_name, agg_tps, conc, avg_t, sum_tot / double(n_steps));
            }
        };

        if (args.bench_eat) {
            if (!engine.dfly2_enabled())
                throw std::runtime_error("--bench-eat requires --dfly2-dir");

            // Gate A: Chunked prefill (132 = 128 + 4) exact equivalence vs 128-prefill + 4x decode_step
            {
                const auto p132 = make_long_prompt(132, false);
                const std::vector<int32_t> p128(p132.begin(), p132.begin() + 128);
                engine.reset();
                coord.barrier();
                auto r_ch = engine.prefill(p132, /*copy_logits=*/(rank == 0), nullptr);
                coord.barrier();

                engine.reset();
                coord.barrier();
                (void)engine.prefill(p128, false, nullptr);
                Dsv41StepResult r_ref;
                for (int i = 0; i < 4; ++i) {
                    r_ref = engine.decode_step(p132[size_t(128 + i)], 128 + i, /*copy_logits=*/(rank == 0 && i == 3), nullptr);
                }
                coord.barrier();
                if (rank == 0) {
                    const auto st = compare_f32(r_ch.logits, r_ref.logits);
                    const bool ok = (r_ch.next_token == r_ref.next_token) && (st.cos_sim >= 0.990);
                    if (!ok) eat_gates_ok = false;
                    std::printf("EAT_GATE chunked_prefill=%s cos=%.6f tok=%d/%d\n",
                                ok ? "PASS" : "FAIL", st.cos_sim, r_ch.next_token, r_ref.next_token);
                }
            }

            // Gate B: DP8xEP8 multi-stream accuracy (C8 and C64)
            {
                const auto gold_lg1 = (rank == 0) ? read_bin<float>(args.oracle_dir + "/step1_logits.bin") : std::vector<float>{};
                double dp_cos[2] = {0.0, 0.0};
                bool dp_ok[2] = {true, true};
                const int bs[2] = {1, 8};
                for (int bi = 0; bi < 2; ++bi) {
                    const int B = bs[bi];
                    engine.reset();
                    engine.prepare_dp_bucket(B);
                    coord.barrier();
                    std::vector<int32_t> cur_toks(size_t(B), 0), cur_pos(size_t(B), 0);
                    for (int b = 0; b < B; ++b) {
                        std::vector<int32_t> p_ids = prompt_ids;
                        if (!(rank == 0 && b == 0)) {
                            for (size_t i = 0; i < p_ids.size(); ++i)
                                p_ids[i] = int32_t((p_ids[i] + (rank * 17 + b * 31 + int(i) * 13) * 7) % 100000 + 10);
                        }
                        const auto rp = engine.prefill_slot(b, p_ids, /*dp_mode=*/true, false, nullptr);
                        cur_toks[size_t(b)] = rp.next_token;
                        cur_pos[size_t(b)] = int32_t(p_ids.size());
                    }
                    coord.barrier();
                    std::vector<float> s0_lg;
                    const auto br0 = engine.decode_batch(cur_toks.data(), cur_pos.data(), B,
                                                         /*copy_slot0_logits=*/(rank == 0), &s0_lg);
                    coord.barrier();
                    if (rank == 0) {
                        dp_cos[bi] = compare_f32(s0_lg, gold_lg1).cos_sim;
                        dp_ok[bi] = (br0.next_tokens[0] == gold_gen[1]) && (dp_cos[bi] >= 0.930);
                    }
                }
                if (rank == 0) {
                    const bool ok = dp_ok[0] && dp_ok[1];
                    if (!ok) eat_gates_ok = false;
                    std::printf("EAT_GATE dp_acc=%s c8_cos=%.6f c64_cos=%.6f\n",
                                ok ? "PASS" : "FAIL", dp_cos[0], dp_cos[1]);
                }
            }

            // Gate C: DFly2-B6 lossless greedy equivalence (48 tokens)
            run_spec_eq_gate("dfly2_eq");

            // Axis 1A: Pure C1 decode (32 steps, median p50)
            {
                engine.reset();
                coord.barrier();
                auto r_p = engine.prefill(prompt_ids, false, nullptr);
                int32_t cur = r_p.next_token;
                int bpos = int(prompt_ids.size());
                for (int w = 0; w < 4; ++w) cur = engine.decode_step(cur, bpos++, false, nullptr).next_token;
                coord.barrier();
                std::vector<double> dms;
                dms.reserve(32);
                for (int i = 0; i < 32; ++i) {
                    auto rd = engine.decode_step(cur, bpos++, false, nullptr);
                    cur = rd.next_token;
                    dms.push_back(rd.step_ms);
                }
                coord.barrier();
                if (rank == 0) {
                    std::sort(dms.begin(), dms.end());
                    const double p50 = dms[dms.size() / 2];
                    std::printf("EAT_METRIC C1_pure=%.4f (p50=%.2fms)\n", 1000.0 / p50, p50);
                }
            }

            // Axis 1B: DFly2-B6 C1 (dsv41-chat)
            run_spec_c1("C1_dfly2", prompts[0], 24);

            // Axis 2A: DFly2-B6 Multi-stream C8 / C32 / C64 (dsv41-chat)
            run_spec_dp("C8_dfly2", 1, 20);
            run_spec_dp("C32_dfly2", 4, 20);
            run_spec_dp("C64_dfly2", 8, 20);

            // Axis 3A: DP8 parallel Prefill (T=256 per card -> 2048 tokens/wave, 2 timed repeats after 1 warmup)
            {
                auto p256 = make_long_prompt(256, true);
                for (size_t i = 4; i < p256.size(); ++i) {
                    p256[i] = int32_t((p256[i] + rank * 37) % 100000 + 10);
                }
                engine.reset();
                coord.barrier();
                (void)engine.prefill_slot(0, p256, /*dp_mode=*/true, false, nullptr);
                coord.barrier();
                double sum_ms = 0.0;
                for (int rep = 0; rep < 2; ++rep) {
                    engine.reset();
                    coord.barrier();
                    const double t0 = now_ms();
                    (void)engine.prefill_slot(0, p256, /*dp_mode=*/true, false, nullptr);
                    coord.barrier();
                    sum_ms += (now_ms() - t0);
                }
                if (rank == 0) {
                    const double avg_ms = 0.5 * sum_ms;
                    const double tps = double(world_size * 256) / (avg_ms * 1e-3);
                    std::printf("EAT_METRIC PF_dp8_256=%.4f (avg=%.2fms)\n", tps, avg_ms);
                }
            }

            // Axis 3B + Axis 4A: GaudiInfer 4K Peak Prefill KPI (T=4096) -> immediately run LC_4096_dfly2!
            {
                const auto p4096 = make_long_prompt(4096, true);
                engine.reset();
                coord.barrier();
                const double t0 = now_ms();
                auto rp_last = engine.prefill(p4096, false, nullptr);
                coord.barrier();
                const double pf_ms = now_ms() - t0;
                if (rank == 0) {
                    std::printf("EAT_METRIC PF_c1_4096=%.4f (ttft=%.2fms)\n", 4096.0 / (pf_ms * 1e-3), pf_ms);
                }

                // Immediately measure LC_4096_dfly2 (cb=2 sparse!) on the freshly prefilled 4096-token KV cache
                engine.prepare_dspark_c1();
                coord.barrier();
                int32_t anchor = rp_last.next_token;
                int npos = int(p4096.size());
                auto step_lc = [&](double& tot_ms) -> int {
                    const auto dr = engine.dspark_draft_c1(anchor, npos);
                    int32_t toks6[6] = {anchor, dr.draft_tokens[0], dr.draft_tokens[1],
                                        dr.draft_tokens[2], dr.draft_tokens[3], dr.draft_tokens[4]};
                    const auto vr = engine.dspark_verify_c1(toks6, npos);
                    int acc = 0;
                    while (acc < 5 && vr.target_tokens[size_t(acc)] == dr.draft_tokens[size_t(acc)]) ++acc;
                    const int committed = acc + 1;
                    const double tc0 = now_ms();
                    engine.dspark_commit_c1(npos, committed);
                    const double tc_ms = now_ms() - tc0;
                    anchor = vr.target_tokens[size_t(acc)];
                    npos += committed;
                    tot_ms = dr.draft_ms + vr.verify_ms + tc_ms;
                    return committed;
                };
                double tm = 0.0;
                for (int w = 0; w < 2; ++w) (void)step_lc(tm);
                coord.barrier();
                double sum_tot = 0.0;
                int tot_toks = 0;
                constexpr int N_LC4K = 16;
                for (int i = 0; i < N_LC4K; ++i) {
                    tot_toks += step_lc(tm);
                    sum_tot += tm;
                }
                coord.barrier();
                if (rank == 0) {
                    const double tps = double(tot_toks) / (sum_tot * 1e-3);
                    std::printf("EAT_METRIC LC_4096_dfly2=%.4f (avg_tok=%.2f step=%.2fms)\n",
                                tps, double(tot_toks) / double(N_LC4K), sum_tot / double(N_LC4K));
                }
            }

            // Gate D + Axis 4B: True 128K (pos=128,000, triggers L20 Top-2048 cand_mode=1 + L24..36 cand_mode=2!)
            {
                const auto p256 = make_long_prompt(256, true);
                constexpr int kPos128k = 128000;
                engine.reset();
                coord.barrier();
                auto rp0 = engine.prefill(p256, false, nullptr);
                engine.seed_long_ctx_kv_for_bench(0, 256, kPos128k);
                coord.barrier();
                auto rd128 = engine.decode_step(rp0.next_token, kPos128k, /*copy_logits=*/(rank == 0), nullptr);
                coord.barrier();

                // Reset & re-seed identically, then run verify_c1 at pos=128,000 to prove 128K decode==verify consistency
                engine.reset();
                engine.prepare_dspark_c1();
                coord.barrier();
                auto rp1 = engine.prefill(p256, false, nullptr);
                engine.seed_long_ctx_kv_for_bench(0, 256, kPos128k);
                coord.barrier();
                int32_t anchor = rp1.next_token;
                int npos = kPos128k;
                auto dr0 = engine.dspark_draft_c1(anchor, npos);
                int32_t t6_0[6] = {anchor, dr0.draft_tokens[0], dr0.draft_tokens[1],
                                   dr0.draft_tokens[2], dr0.draft_tokens[3], dr0.draft_tokens[4]};
                auto vr0 = engine.dspark_verify_c1(t6_0, npos);
                coord.barrier();
                if (rank == 0) {
                    std::vector<float> vlg0;
                    engine.download_slot_logits(0, vlg0);
                    const double c128 = compare_f32(vlg0, rd128.logits).cos_sim;
                    const bool finite_ok = std::isfinite(rd128.max_logit) && rd128.max_logit > 1.0f && rd128.max_logit < 100.0f;
                    const bool ok = finite_ok && (c128 >= 0.980) && (vr0.target_tokens[0] == rd128.next_token);
                    if (!ok) eat_gates_ok = false;
                    std::printf("EAT_GATE lc_128k=%s cos=%.6f tok=%d/%d max_logit=%.3f\n",
                                ok ? "PASS" : "FAIL", c128, vr0.target_tokens[0], rd128.next_token, rd128.max_logit);
                }
                // Commit warmup step 0 (populates real 128K dfly_prev_h & dfly_c_idxs!)
                {
                    int acc = 0;
                    while (acc < 5 && vr0.target_tokens[size_t(acc)] == dr0.draft_tokens[size_t(acc)]) ++acc;
                    engine.dspark_commit_c1(npos, acc + 1);
                    anchor = vr0.target_tokens[size_t(acc)];
                    npos += acc + 1;
                }
                // 4 timed DFly2-B6 steps at pos ~ 128,000+
                auto step_128k = [&](double& tot_ms) -> int {
                    const auto dr = engine.dspark_draft_c1(anchor, npos);
                    int32_t toks6[6] = {anchor, dr.draft_tokens[0], dr.draft_tokens[1],
                                        dr.draft_tokens[2], dr.draft_tokens[3], dr.draft_tokens[4]};
                    const auto vr = engine.dspark_verify_c1(toks6, npos);
                    int acc = 0;
                    while (acc < 5 && vr.target_tokens[size_t(acc)] == dr.draft_tokens[size_t(acc)]) ++acc;
                    const int committed = acc + 1;
                    const double tc0 = now_ms();
                    engine.dspark_commit_c1(npos, committed);
                    const double tc_ms = now_ms() - tc0;
                    anchor = vr.target_tokens[size_t(acc)];
                    npos += committed;
                    tot_ms = dr.draft_ms + vr.verify_ms + tc_ms;
                    return committed;
                };
                double tm = 0.0;
                double sum_tot = 0.0;
                int tot_toks = 0;
                constexpr int N_128K = 4;
                for (int i = 0; i < N_128K; ++i) {
                    tot_toks += step_128k(tm);
                    sum_tot += tm;
                }
                coord.barrier();
                if (rank == 0) {
                    const double tps = double(tot_toks) / (sum_tot * 1e-3);
                    std::printf("EAT_METRIC LC_128k_dfly2=%.4f (avg_tok=%.2f step=%.2fms)\n",
                                tps, double(tot_toks) / double(N_128K), sum_tot / double(N_128K));
                }

                // Pure decode_step at pos ~ 128,000+ (1 warmup + 4 timed steps -> median p50)
                anchor = engine.decode_step(anchor, npos++, false, nullptr).next_token;
                coord.barrier();
                std::vector<double> d128;
                d128.reserve(N_128K);
                for (int i = 0; i < N_128K; ++i) {
                    auto rd = engine.decode_step(anchor, npos++, false, nullptr);
                    anchor = rd.next_token;
                    d128.push_back(rd.step_ms);
                }
                coord.barrier();
                if (rank == 0) {
                    std::sort(d128.begin(), d128.end());
                    const double p50 = d128[d128.size() / 2];
                    std::printf("EAT_METRIC LC_128k_pure=%.4f (p50=%.2fms)\n", 1000.0 / p50, p50);
                }
            }
        }

        if (args.bench_eat_dspark) {
            if (!engine.dspark_enabled() || engine.dfly2_enabled())
                throw std::runtime_error("--bench-eat-dspark requires DSpark enabled (no --dfly2-dir)");
            run_spec_eq_gate("dspark_eq");
            run_spec_c1("C1_dspark", prompts[0], 24);
            run_spec_dp("C8_dspark", 1, 20);
            run_spec_dp("C64_dspark", 8, 20);

            // LC_4096_dspark (raw 4096 prefill + 16 DSpark steps at pos=4096+)
            {
                const auto p4096 = make_long_prompt(4096, false);
                engine.reset();
                engine.prepare_dspark_c1();
                coord.barrier();
                auto rp = engine.prefill(p4096, false, nullptr);
                int32_t anchor = rp.next_token;
                int npos = int(p4096.size());
                auto step_lc = [&](double& tot_ms) -> int {
                    const auto dr = engine.dspark_draft_c1(anchor, npos);
                    int32_t toks6[6] = {anchor, dr.draft_tokens[0], dr.draft_tokens[1],
                                        dr.draft_tokens[2], dr.draft_tokens[3], dr.draft_tokens[4]};
                    const auto vr = engine.dspark_verify_c1(toks6, npos);
                    int acc = 0;
                    while (acc < 5 && vr.target_tokens[size_t(acc)] == dr.draft_tokens[size_t(acc)]) ++acc;
                    const int committed = acc + 1;
                    const double tc0 = now_ms();
                    engine.dspark_commit_c1(npos, committed);
                    const double tc_ms = now_ms() - tc0;
                    anchor = vr.target_tokens[size_t(acc)];
                    npos += committed;
                    tot_ms = dr.draft_ms + vr.verify_ms + tc_ms;
                    return committed;
                };
                double tm = 0.0;
                for (int w = 0; w < 2; ++w) (void)step_lc(tm);
                coord.barrier();
                double sum_tot = 0.0;
                int tot_toks = 0;
                constexpr int N_LC4K = 16;
                for (int i = 0; i < N_LC4K; ++i) {
                    tot_toks += step_lc(tm);
                    sum_tot += tm;
                }
                coord.barrier();
                if (rank == 0) {
                    const double tps = double(tot_toks) / (sum_tot * 1e-3);
                    std::printf("EAT_METRIC LC_4096_dspark=%.4f (avg_tok=%.2f step=%.2fms)\n",
                                tps, double(tot_toks) / double(N_LC4K), sum_tot / double(N_LC4K));
                }
            }
        }
    }

    // ---- 6. Frozen EAT 512..512K C1-C8 Decode Sweep (--bench-eat-lc512k / --bench-eat-lc512k-dspark) ----
    if (args.bench_eat_lc512k || args.bench_eat_lc512k_dspark) {
        Tokenizer tok(args.ckpt_dir + "/tokenizer.json");
        auto now_ms = []() {
            return std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
        };
        const int32_t id_user = tok.token_id("<｜User｜>");
        const int32_t id_asst = tok.token_id("<｜Assistant｜>");
        const int32_t id_end_think = tok.token_id("</think>");
        auto encode_prompt = [&](const std::string& s, bool use_chat) {
            std::vector<int32_t> ids = {tok.bos_id()};
            if (use_chat && id_user >= 0 && id_asst >= 0) {
                ids.push_back(id_user);
                auto enc = tok.encode(s, false);
                ids.insert(ids.end(), enc.begin(), enc.end());
                ids.push_back(id_asst);
                if (id_end_think >= 0) ids.push_back(id_end_think);
            } else {
                auto enc = tok.encode(s, false);
                ids.insert(ids.end(), enc.begin(), enc.end());
            }
            return ids;
        };
        auto make_prompt_len = [&](int target_len, bool use_chat, int variant) {
            std::string txt =
                "You are reviewing a multi-card C++20 inference engine for DeepSeek-V4.1-Flash on Intel Gaudi2.\n"
                "Variant " + std::to_string(variant) + " design notes covering KV layout, sparse attention, MoE routing, and speculative decoding:\n\n";
            const int reps = std::max(8, target_len / 75 + 4);
            for (int rep = 0; rep < reps; ++rep) {
                txt += "Section " + std::to_string(rep + 1 + variant * 7) + ": "
                    "DeepSeek-V4.1-Flash uses 40 transformer layers with mHC=4 residual streams, 64 attention heads of dim 512, "
                    "a 128-token local sliding window, and compressed global latents produced at layers 2, 8, 14 (ratio 2) and "
                    "layer 20 (ratio 1). At layers 28, 32, and 36, the sparse indexer selects the top-512 global KV entries from "
                    "layer 20's cache using 32 indexer heads of dim 128. Each step executes routed MXFP4 experts plus a BF16 shared expert.\n";
            }
            txt += "\nWrite a clean C++20 summary function returning the paired layer IDs and top-k size:\n```cpp\n";
            auto ids = encode_prompt(txt, use_chat);
            if (int(ids.size()) > target_len) ids.resize(size_t(target_len));
            while (int(ids.size()) < target_len) ids.push_back(ids[size_t(ids.size() % 128) + 1]);
            return ids;
        };

        // Shared 6-slot verify vs decode_step + 16-tok greedy rollout gate
        auto run_spec_eq_gate_lc = [&](const char* gate_name) {
            const auto eq_ids = encode_prompt("Explain how a transformer self-attention layer works in detail:\n", false);
            engine.reset();
            engine.prepare_dspark_c1();
            coord.barrier();
            auto rp2 = engine.prefill(eq_ids, false, nullptr);
            auto dr2 = engine.dspark_draft_c1(rp2.next_token, int(eq_ids.size()));
            int32_t t6[6] = {rp2.next_token, dr2.draft_tokens[0], dr2.draft_tokens[1],
                             dr2.draft_tokens[2], dr2.draft_tokens[3], dr2.draft_tokens[4]};
            auto vr2 = engine.dspark_verify_c1(t6, int(eq_ids.size()));
            coord.barrier();
            std::vector<std::vector<float>> v_lgs(6);
            if (rank == 0) {
                for (int k = 0; k < 6; ++k) engine.download_slot_logits(k, v_lgs[size_t(k)]);
            }
            engine.reset();
            coord.barrier();
            (void)engine.prefill(eq_ids, false, nullptr);
            double min_vcos = 1.0;
            int slot_matches = 0;
            for (int k = 0; k < 6; ++k) {
                auto rd = engine.decode_step(t6[k], int(eq_ids.size()) + k, /*copy_logits=*/(rank == 0), nullptr);
                if (rank == 0) {
                    const double c = compare_f32(v_lgs[size_t(k)], rd.logits).cos_sim;
                    if (c < min_vcos) min_vcos = c;
                    if (vr2.target_tokens[size_t(k)] == rd.next_token) ++slot_matches;
                }
            }
            coord.barrier();
            constexpr int kEqLen = 16;
            std::vector<int32_t> ref_seq, spec_seq;
            {
                engine.reset();
                coord.barrier();
                auto r0p = engine.prefill(eq_ids, false, nullptr);
                int32_t cur = r0p.next_token;
                int p = int(eq_ids.size());
                ref_seq.push_back(cur);
                for (int i = 1; i < kEqLen; ++i) {
                    auto rds = engine.decode_step(cur, p++, false, nullptr);
                    cur = rds.next_token;
                    ref_seq.push_back(cur);
                }
                coord.barrier();
            }
            {
                engine.reset();
                engine.prepare_dspark_c1();
                coord.barrier();
                auto r0p = engine.prefill(eq_ids, false, nullptr);
                int32_t anchor = r0p.next_token;
                int npos = int(eq_ids.size());
                spec_seq.push_back(anchor);
                while (int(spec_seq.size()) < kEqLen) {
                    auto dr = engine.dspark_draft_c1(anchor, npos);
                    int32_t toks6[6] = {anchor, dr.draft_tokens[0], dr.draft_tokens[1],
                                        dr.draft_tokens[2], dr.draft_tokens[3], dr.draft_tokens[4]};
                    auto vr = engine.dspark_verify_c1(toks6, npos);
                    int acc = 0;
                    while (acc < 5 && vr.target_tokens[size_t(acc)] == dr.draft_tokens[size_t(acc)]) ++acc;
                    const int committed = acc + 1;
                    engine.dspark_commit_c1(npos, committed);
                    for (int j = 0; j < acc; ++j) spec_seq.push_back(dr.draft_tokens[size_t(j)]);
                    anchor = vr.target_tokens[size_t(acc)];
                    spec_seq.push_back(anchor);
                    npos += committed;
                }
                coord.barrier();
            }
            int eq_match = 0;
            for (int i = 0; i < kEqLen; ++i) eq_match += (ref_seq[size_t(i)] == spec_seq[size_t(i)]);
            if (rank == 0) {
                const bool ok = (min_vcos >= 0.995) && (slot_matches >= 5) && (eq_match == kEqLen);
                if (!ok) eat_gates_ok = false;
                std::printf("EAT_GATE %s=%s slots=%d/6 min_vcos=%.6f rollout=%d/%d\n",
                            gate_name, ok ? "PASS" : "FAIL", slot_matches, min_vcos, eq_match, kEqLen);
            }
        };

        // Helper: C1 equivalence gate at arbitrary pos (either real prefill or 256-seeded KV)
        auto run_c1_ctx_eq_gate = [&](const char* gate_name, int target_pos, bool real_prefill, bool use_chat) {
            const auto p_ids = make_prompt_len(real_prefill ? target_pos : 256, use_chat, 0);
            engine.reset();
            coord.barrier();
            auto rp0 = engine.prefill(p_ids, false, nullptr);
            if (!real_prefill) engine.seed_long_ctx_kv_for_bench(0, 256, target_pos);
            coord.barrier();
            auto rd = engine.decode_step(rp0.next_token, target_pos, /*copy_logits=*/copy_lg, nullptr);
            coord.barrier();

            engine.reset();
            engine.prepare_dspark_c1();
            coord.barrier();
            auto rp1 = engine.prefill(p_ids, false, nullptr);
            if (!real_prefill) engine.seed_long_ctx_kv_for_bench(0, 256, target_pos);
            coord.barrier();
            auto dr0 = engine.dspark_draft_c1(rp1.next_token, target_pos);
            int32_t t6[6] = {rp1.next_token, dr0.draft_tokens[0], dr0.draft_tokens[1],
                             dr0.draft_tokens[2], dr0.draft_tokens[3], dr0.draft_tokens[4]};
            auto vr0 = engine.dspark_verify_c1(t6, target_pos);
            if (tp4) engine.gather_tp4_logits(0, 1);
            coord.barrier();
            if (rank == 0) {
                std::vector<float> vlg0;
                engine.download_slot_logits(0, vlg0);
                const double c = compare_f32(vlg0, rd.logits).cos_sim;
                const double min_cos = real_prefill ? 0.990 : 0.950;
                const bool finite_ok = std::isfinite(rd.max_logit) && rd.max_logit > 1.0f && rd.max_logit < 100.0f;
                const bool ok = finite_ok && (c >= min_cos) && (vr0.target_tokens[0] == rd.next_token);
                if (!ok) eat_gates_ok = false;
                std::printf("EAT_GATE %s=%s pos=%d cos=%.6f tok=%d/%d max_logit=%.3f\n",
                            gate_name, ok ? "PASS" : "FAIL", target_pos, c, vr0.target_tokens[0], rd.next_token, rd.max_logit);
            }
        };

        // Helper: C8 (DP8xEP8 B_local=1) equivalence gate at target_pos
        auto run_c8_ctx_eq_gate = [&](const char* gate_name, int target_pos, bool use_chat) {
            const auto p256_r = make_prompt_len(256, use_chat, tp4 ? 0 : rank);
            engine.reset();
            engine.prepare_dp_bucket(1);
            coord.barrier();
            auto rp0 = engine.prefill_slot(0, p256_r, /*dp_mode=*/!tp4, false, nullptr);
            engine.seed_long_ctx_kv_for_bench(0, 256, target_pos);
            coord.barrier();
            int32_t tok_in = rp0.next_token;
            int32_t pos_in = target_pos;
            std::vector<float> dp_lg0;
            auto br0 = engine.decode_batch(&tok_in, &pos_in, 1, /*copy_slot0_logits=*/copy_lg, &dp_lg0);
            coord.barrier();

            engine.reset();
            engine.prepare_dspark_dp(1);
            coord.barrier();
            auto rp1 = engine.prefill_slot(0, p256_r, /*dp_mode=*/!tp4, false, nullptr);
            engine.seed_long_ctx_kv_for_bench(0, 256, target_pos);
            coord.barrier();
            int32_t anch = rp1.next_token;
            int32_t pcur = target_pos;
            auto dr0 = engine.dspark_draft_batch(&anch, &pcur, 1);
            int32_t t6[6] = {anch, dr0.draft_tokens[0], dr0.draft_tokens[1],
                             dr0.draft_tokens[2], dr0.draft_tokens[3], dr0.draft_tokens[4]};
            auto vr0 = engine.dspark_verify_batch(t6, &pcur, 1);
            if (tp4) engine.gather_tp4_logits(0, 1);
            coord.barrier();
            if (rank == 0) {
                std::vector<float> vlg0;
                engine.download_slot_logits(0, vlg0);
                const double c = compare_f32(vlg0, dp_lg0).cos_sim;
                const bool finite_ok = std::isfinite(br0.max_logits[0]) && br0.max_logits[0] > 1.0f && br0.max_logits[0] < 100.0f;
                const bool ok = finite_ok && (c >= 0.950) && (vr0.target_tokens[0] == br0.next_tokens[0]);
                if (!ok) eat_gates_ok = false;
                std::printf("EAT_GATE %s=%s pos=%d cos=%.6f tok=%d/%d max_logit=%.3f\n",
                            gate_name, ok ? "PASS" : "FAIL", target_pos, c, vr0.target_tokens[0], br0.next_tokens[0], br0.max_logits[0]);
            }
        };

        struct CtxPoint { int len; const char* tag; int spec_steps; bool run_pure; };
        const std::vector<CtxPoint> ladder11 = {
            {512,    "512",  7, true},
            {1024,   "1k",   7, false},
            {2048,   "2k",   7, false},
            {4096,   "4k",   7, true},
            {8192,   "8k",   7, false},
            {16384,  "16k",  7, false},
            {32768,  "32k",  7, true},
            {65536,  "64k",  5, false},
            {131072, "128k", 5, true},
            {262144, "256k", 5, false},
            {524288, "512k", 5, true},
        };
        const std::vector<CtxPoint> ladder_dspark = {
            {512,    "512",  7, false},
            {4096,   "4k",   7, false},
            {65536,  "64k",  5, false},
            {131072, "128k", 5, false},
            {262144, "256k", 5, false},
            {524288, "512k", 5, false},
        };

        auto bench_c1_point = [&](const char* prefix, const CtxPoint& cp, bool use_chat, bool also_pure) {
            const auto p256 = make_prompt_len(256, use_chat, 0);
            engine.reset();
            engine.prepare_dspark_c1();
            coord.barrier();
            auto rp = engine.prefill(p256, false, nullptr);
            engine.seed_long_ctx_kv_for_bench(0, 256, cp.len);
            coord.barrier();
            int32_t anchor = rp.next_token;
            int npos = cp.len;
            auto step_one = [&](double& dr_ms, double& vr_ms, double& tot_ms) -> int {
                const auto dr = engine.dspark_draft_c1(anchor, npos);
                int32_t toks6[6] = {anchor, dr.draft_tokens[0], dr.draft_tokens[1],
                                    dr.draft_tokens[2], dr.draft_tokens[3], dr.draft_tokens[4]};
                const auto vr = engine.dspark_verify_c1(toks6, npos);
                int acc = 0;
                while (acc < 5 && vr.target_tokens[size_t(acc)] == dr.draft_tokens[size_t(acc)]) ++acc;
                const int committed = acc + 1;
                const double tc0 = now_ms();
                engine.dspark_commit_c1(npos, committed);
                const double tc_ms = now_ms() - tc0;
                anchor = vr.target_tokens[size_t(acc)];
                npos += committed;
                dr_ms = dr.draft_ms;
                vr_ms = vr.verify_ms;
                tot_ms = dr.draft_ms + vr.verify_ms + tc_ms;
                return committed;
            };
            double dm = 0, vm = 0, tm = 0;
            const int n_warm = (cp.len <= 32768) ? 2 : 1;
            for (int w = 0; w < n_warm; ++w) (void)step_one(dm, vm, tm);
            coord.barrier();
            std::vector<double> t_all;
            t_all.reserve(size_t(cp.spec_steps));
            double sum_dr = 0, sum_vr = 0;
            int tot_toks = 0;
            for (int i = 0; i < cp.spec_steps; ++i) {
                tot_toks += step_one(dm, vm, tm);
                sum_dr += dm; sum_vr += vm;
                t_all.push_back(tm);
            }
            coord.barrier();
            if (rank == 0) {
                std::sort(t_all.begin(), t_all.end());
                const double p50 = t_all[t_all.size() / 2];
                const double step_rate = 1000.0 / p50;  // zero-jitter speculative steps/sec!
                std::printf("EAT_METRIC %s_%s=%.4f (p50=%.2fms dr=%.2f vr=%.2f avg_tok=%.2f)\n",
                            prefix, cp.tag, step_rate, p50, sum_dr / double(cp.spec_steps),
                            sum_vr / double(cp.spec_steps), double(tot_toks) / double(cp.spec_steps));
            }
            if (also_pure) {
                anchor = engine.decode_step(anchor, npos++, false, nullptr).next_token;
                coord.barrier();
                std::vector<double> dms;
                dms.reserve(5);
                for (int i = 0; i < 5; ++i) {
                    auto rd = engine.decode_step(anchor, npos++, false, nullptr);
                    anchor = rd.next_token;
                    dms.push_back(rd.step_ms);
                }
                coord.barrier();
                if (rank == 0) {
                    std::sort(dms.begin(), dms.end());
                    const double p50 = dms[dms.size() / 2];
                    std::printf("EAT_METRIC C1_pure_%s=%.4f (p50=%.2fms)\n", cp.tag, 1000.0 / p50, p50);
                }
            }
        };

        auto bench_c8_point = [&](const char* prefix, const CtxPoint& cp, bool use_chat, bool also_pure) {
            const int eff_w = tp4 ? 1 : world_size;
            const auto p256_r = make_prompt_len(256, use_chat, tp4 ? 0 : rank);
            engine.reset();
            engine.prepare_dspark_dp(1);
            coord.barrier();
            auto rp = engine.prefill_slot(0, p256_r, /*dp_mode=*/!tp4, false, nullptr);
            engine.seed_long_ctx_kv_for_bench(0, 256, cp.len);
            coord.barrier();
            int32_t anch = rp.next_token;
            int32_t npos = cp.len;
            auto step_one = [&](double& dr_ms, double& vr_ms, double& tot_ms) -> int {
                const auto dr = engine.dspark_draft_batch(&anch, &npos, 1);
                int32_t toks6[6] = {anch, dr.draft_tokens[0], dr.draft_tokens[1],
                                    dr.draft_tokens[2], dr.draft_tokens[3], dr.draft_tokens[4]};
                const auto vr = engine.dspark_verify_batch(toks6, &npos, 1);
                int acc = 0;
                while (acc < 5 && vr.target_tokens[size_t(acc)] == dr.draft_tokens[size_t(acc)]) ++acc;
                const int32_t committed = acc + 1;
                const double tc0 = now_ms();
                engine.dspark_commit_batch(&npos, &committed, 1);
                const double tc_ms = now_ms() - tc0;
                anch = vr.target_tokens[size_t(acc)];
                npos += committed;
                dr_ms = dr.draft_ms;
                vr_ms = vr.verify_ms;
                tot_ms = dr.draft_ms + vr.verify_ms + tc_ms;
                return committed;
            };
            double dm = 0, vm = 0, tm = 0;
            const int n_warm = (cp.len <= 32768) ? 2 : 1;
            for (int w = 0; w < n_warm; ++w) (void)step_one(dm, vm, tm);
            coord.barrier();
            std::vector<double> t_all;
            t_all.reserve(size_t(cp.spec_steps));
            double sum_dr = 0, sum_vr = 0;
            int tot_toks = 0;
            for (int i = 0; i < cp.spec_steps; ++i) {
                tot_toks += step_one(dm, vm, tm);
                sum_dr += dm; sum_vr += vm;
                t_all.push_back(tm);
            }
            coord.barrier();
            if (rank == 0) {
                std::sort(t_all.begin(), t_all.end());
                const double p50 = t_all[t_all.size() / 2];
                const double agg_step_rate = (1000.0 / p50) * double(eff_w);  // zero-jitter C8 stream-steps/sec!
                std::printf("EAT_METRIC %s_%s=%.4f (C%d p50=%.2fms dr=%.2f vr=%.2f avg_tok=%.2f)\n",
                            prefix, cp.tag, agg_step_rate, eff_w, p50,
                            sum_dr / double(cp.spec_steps), sum_vr / double(cp.spec_steps),
                            double(tot_toks) / double(cp.spec_steps));
            }
            if (also_pure) {
                engine.prepare_dp_bucket(1);
                coord.barrier();
                auto brw = engine.decode_batch(&anch, &npos, 1);
                anch = brw.next_tokens[0];
                npos += 1;
                coord.barrier();
                std::vector<double> dms;
                dms.reserve(5);
                for (int i = 0; i < 5; ++i) {
                    auto br = engine.decode_batch(&anch, &npos, 1);
                    anch = br.next_tokens[0];
                    npos += 1;
                    dms.push_back(br.step_ms);
                }
                coord.barrier();
                if (rank == 0) {
                    std::sort(dms.begin(), dms.end());
                    const double p50 = dms[dms.size() / 2];
                    const double agg_tps = (1000.0 / p50) * double(eff_w);
                    std::printf("EAT_METRIC C8_pure_%s=%.4f (C%d p50=%.2fms)\n", cp.tag, agg_tps, eff_w, p50);
                }
            }
        };

        if (args.bench_eat_lc512k) {
            if (!engine.dfly2_enabled())
                throw std::runtime_error("--bench-eat-lc512k requires --dfly2-dir");

            // Gate 1: chunked prefill (132 = 128 + 4)
            {
                const auto p132 = make_prompt_len(132, false, 0);
                const std::vector<int32_t> p128(p132.begin(), p132.begin() + 128);
                engine.reset();
                coord.barrier();
                auto r_ch = engine.prefill(p132, /*copy_logits=*/copy_lg, nullptr);
                coord.barrier();
                engine.reset();
                coord.barrier();
                (void)engine.prefill(p128, false, nullptr);
                Dsv41StepResult r_ref;
                for (int i = 0; i < 4; ++i) {
                    r_ref = engine.decode_step(p132[size_t(128 + i)], 128 + i, /*copy_logits=*/(copy_lg && i == 3), nullptr);
                }
                coord.barrier();
                if (rank == 0) {
                    const auto st = compare_f32(r_ch.logits, r_ref.logits);
                    const bool ok = (r_ch.next_token == r_ref.next_token) && (st.cos_sim >= 0.990);
                    if (!ok) eat_gates_ok = false;
                    std::printf("EAT_GATE chunked_prefill=%s cos=%.6f tok=%d/%d\n",
                                ok ? "PASS" : "FAIL", st.cos_sim, r_ch.next_token, r_ref.next_token);
                }
            }

            // Gate 2: C8 DP8xEP8 step-1 Oracle accuracy
            {
                const auto gold_lg1 = (rank == 0) ? read_bin<float>(args.oracle_dir + "/step1_logits.bin") : std::vector<float>{};
                engine.reset();
                engine.prepare_dp_bucket(1);
                coord.barrier();
                std::vector<int32_t> p_ids = prompt_ids;
                if (!tp4 && rank != 0) {
                    for (size_t i = 0; i < p_ids.size(); ++i)
                        p_ids[i] = int32_t((p_ids[i] + (rank * 17 + int(i) * 13) * 7) % 100000 + 10);
                }
                const auto rp = engine.prefill_slot(0, p_ids, /*dp_mode=*/!tp4, false, nullptr);
                int32_t cur_tok = rp.next_token;
                int32_t cur_pos = int32_t(p_ids.size());
                coord.barrier();
                std::vector<float> s0_lg;
                const auto br0 = engine.decode_batch(&cur_tok, &cur_pos, 1, /*copy_slot0_logits=*/copy_lg, &s0_lg);
                coord.barrier();
                if (rank == 0) {
                    const double c8_cos = compare_f32(s0_lg, gold_lg1).cos_sim;
                    const bool ok = (br0.next_tokens[0] == gold_gen[1]) && (c8_cos >= 0.930);
                    if (!ok) eat_gates_ok = false;
                    std::printf("EAT_GATE dp_c8_acc=%s c8_cos=%.6f tok=%d/%d\n",
                                ok ? "PASS" : "FAIL", c8_cos, br0.next_tokens[0], gold_gen[1]);
                }
            }

            // Gate 3..7: DFly2 equivalence + real 4K prefill eq + 64K eq + 512K C1 eq + 512K C8 eq
            run_spec_eq_gate_lc("dfly2_eq");
            run_c1_ctx_eq_gate("lc_4k_eq", 4096, /*real_prefill=*/true, /*use_chat=*/true);
            run_c1_ctx_eq_gate("lc_64k_eq", 65536, /*real_prefill=*/false, /*use_chat=*/true);
            run_c1_ctx_eq_gate("lc_512k_c1_eq", 524288, /*real_prefill=*/false, /*use_chat=*/true);
            run_c8_ctx_eq_gate("lc_512k_c8_eq", 524288, /*use_chat=*/true);

            // Axis 1 + Axis 3(C1): C1 DFly2-B6 & Pure Target across 512..512K
            for (const auto& cp : ladder11) {
                bench_c1_point("C1_dfly2", cp, /*use_chat=*/true, cp.run_pure);
            }
            // Axis 2 + Axis 3(C8): C8 DFly2-B6 & Pure Target across 512..512K
            for (const auto& cp : ladder11) {
                bench_c8_point("C8_dfly2", cp, /*use_chat=*/true, cp.run_pure);
            }
        }

        if (args.bench_eat_lc512k_dspark) {
            if (!engine.dspark_enabled() || engine.dfly2_enabled())
                throw std::runtime_error("--bench-eat-lc512k-dspark requires DSpark enabled (no --dfly2-dir)");
            run_spec_eq_gate_lc("dspark_eq");
            run_c1_ctx_eq_gate("lc_512k_dspark_eq", 524288, /*real_prefill=*/false, /*use_chat=*/false);
            for (const auto& cp : ladder_dspark) {
                bench_c1_point("C1_dspark", cp, /*use_chat=*/false, false);
            }
            for (const auto& cp : ladder_dspark) {
                bench_c8_point("C8_dspark", cp, /*use_chat=*/false, false);
            }
        }
    }

    // ---- 7. Fast-Track Phase P7 Prefill Parity + Cold Prefill Speed Sweep (--bench-prefill) ----
    if (args.bench_prefill) {
        std::vector<int32_t> real_seed;
        {
            std::ifstream jf("/dev/shm/g2m/oracle_ppl_bf16_v41.json");
            if (jf) {
                std::string raw((std::istreambuf_iterator<char>(jf)), std::istreambuf_iterator<char>());
                const auto p = raw.find("\"ids\"");
                if (p != std::string::npos) {
                    const auto b = raw.find('[', p);
                    const auto e = raw.find(']', b);
                    if (b != std::string::npos && e != std::string::npos) {
                        const char* s = raw.c_str() + b + 1;
                        const char* endp = raw.c_str() + e;
                        while (s < endp) {
                            while (s < endp && (*s < '0' || *s > '9')) ++s;
                            if (s >= endp) break;
                            char* nxt = nullptr;
                            long v = std::strtol(s, &nxt, 10);
                            if (nxt == s) break;
                            real_seed.push_back(int32_t(v));
                            s = nxt;
                        }
                    }
                }
            }
        }
        auto make_prompt = [&](int len) {
            std::vector<int32_t> ids(static_cast<size_t>(len));
            if (!real_seed.empty()) {
                for (int i = 0; i < len; ++i) ids[static_cast<size_t>(i)] = real_seed[static_cast<size_t>(i) % real_seed.size()];
            } else {
                for (int i = 0; i < len; ++i) {
                    const uint32_t h = uint32_t(i + 1) * 2654435761u;
                    ids[static_cast<size_t>(i)] = 1000 + int32_t((h >> 12) % 24000u);
                }
            }
            return ids;
        };
        auto log_prob_of = [](const std::vector<float>& lg, int32_t tok) -> double {
            float mx = -1.0e30f;
            for (float v : lg) if (v > mx) mx = v;
            double sum = 0.0;
            for (float v : lg) sum += std::exp(double(v - mx));
            return double(lg[static_cast<size_t>(tok)] - mx) - std::log(sum);
        };

        // 7a. 4K Replay + SP4 Parity Gate (full 40L reference vs P7 fast SP4+Replay on real text!)
        const int par_len = std::min(4096, cfg.max_seq_len - 32);
        const auto ids_par = make_prompt(par_len);
        engine.reset();
        coord.barrier();
        const auto r_ref = engine.prefill_slot(0, ids_par, /*dp_mode=*/false, /*copy_logits=*/copy_lg,
                                               nullptr, nullptr, /*disable_replay=*/true);
        std::vector<int32_t> ref_gen = {r_ref.next_token};
        std::vector<double> ref_lps;
        if (rank == 0) ref_lps.push_back(log_prob_of(r_ref.logits, r_ref.next_token));
        int32_t tcur = r_ref.next_token;
        for (int s = 0; s < 15; ++s) {
            auto rd = engine.decode_step(tcur, par_len + s, /*copy_logits=*/copy_lg, nullptr);
            tcur = rd.next_token;
            ref_gen.push_back(tcur);
            if (rank == 0) ref_lps.push_back(log_prob_of(rd.logits, tcur));
        }
        coord.barrier();

        engine.reset();
        coord.barrier();
        const auto r_fast = engine.prefill_slot(0, ids_par, /*dp_mode=*/false, /*copy_logits=*/copy_lg,
                                                nullptr, nullptr, /*disable_replay=*/false);
        std::vector<int32_t> fast_gen = {r_fast.next_token};
        std::vector<double> fast_lps_on_ref;
        if (rank == 0) fast_lps_on_ref.push_back(log_prob_of(r_fast.logits, ref_gen[0]));
        tcur = r_fast.next_token;
        for (int s = 0; s < 15; ++s) {
            auto rd = engine.decode_step(tcur, par_len + s, /*copy_logits=*/copy_lg, nullptr);
            tcur = rd.next_token;
            fast_gen.push_back(tcur);
            if (rank == 0) fast_lps_on_ref.push_back(log_prob_of(rd.logits, ref_gen[static_cast<size_t>(s + 1)]));
        }
        coord.barrier();

        if (rank == 0) {
            const auto st = compare_f32(r_fast.logits, r_ref.logits);
            double sum_dlp = 0.0, max_dlp = 0.0;
            int gen_match = 0;
            for (size_t i = 0; i < ref_gen.size(); ++i) {
                gen_match += (ref_gen[i] == fast_gen[i]);
                const double d = std::fabs(fast_lps_on_ref[i] - ref_lps[i]);
                sum_dlp += d;
                if (d > max_dlp) max_dlp = d;
            }
            const double mean_dlp = sum_dlp / double(ref_gen.size());
            const char* rmode = std::getenv("G2M_PREFILL_REF_MODE");
            const char* rpath = "/tmp/g2m_p7_ref_fast_logits.bin";
            if (rmode && std::strcmp(rmode, "save") == 0) {
                std::ofstream of(rpath, std::ios::binary);
                of.write(reinterpret_cast<const char*>(r_fast.logits.data()),
                         std::streamsize(r_fast.logits.size() * sizeof(float)));
                std::printf("  [saved fast logits baseline -> %s]\n", rpath);
            } else if (rmode && std::strcmp(rmode, "compare") == 0) {
                const auto base_lg = read_bin<float>(rpath);
                const auto stb = compare_f32(r_fast.logits, base_lg);
                const double dlpb = std::fabs(log_prob_of(r_fast.logits, r_fast.next_token) -
                                              log_prob_of(base_lg, r_fast.next_token));
                std::printf("  [vs saved P7-OFF fast baseline] cos=%.8f max_abs=%.3e |dlogprob|=%.6f\n",
                            stb.cos_sim, stb.max_abs, dlpb);
            }
            const bool par_ok = (gen_match == int(ref_gen.size())) && (mean_dlp <= 0.021);
            std::printf("\n=== P7 Prefill Fast-Gate (%d tok real-text: full 40L vs SP4+Replay) ===\n", par_len);
            std::printf("  ref_tok=%d fast_tok=%d | 16-step match=%d/16 | logits cos=%.8f max_abs=%.3e | mean|dlogprob|=%.6f max=%.6f | %s\n",
                        r_ref.next_token, r_fast.next_token, gen_match, st.cos_sim, st.max_abs, mean_dlp, max_dlp,
                        par_ok ? "PASS" : "FAIL");
            if (!par_ok) eat_gates_ok = false;
        }

        // 7b. Cold Prefill Speed Sweep (4K, 16K, 64K, 120K, 256K, 512K, 1M up to max_seq_len)
        const bool quick_pf = (std::getenv("G2M_PREFILL_QUICK") != nullptr && std::atoi(std::getenv("G2M_PREFILL_QUICK")) != 0);
        std::vector<int> sweep_lens = {4096, 16384, 65536, 122880, 262144, 524288, 1048576};
        if (const char* env_lens = std::getenv("G2M_PREFILL_SWEEP_LENS"); env_lens && *env_lens) {
            sweep_lens.clear();
            const char* p = env_lens;
            while (*p) {
                while (*p == ',' || *p == ' ') ++p;
                if (!*p) break;
                char* endp = nullptr;
                long v = std::strtol(p, &endp, 10);
                if (endp == p) break;
                if (v > 0) sweep_lens.push_back(int(v));
                p = endp;
            }
        }
        if (rank == 0) {
            std::printf("\n=== P7 Cold Prefill Throughput Sweep (max_seq_len=%d, quick=%d) ===\n",
                        cfg.max_seq_len, quick_pf ? 1 : 0);
        }
        if (args.profile_device_tick) {
            engine.set_prefill_tick_capture_last_chunk(true);
        }
        const char* sweep_lg_mode = std::getenv("G2M_PREFILL_SWEEP_LOGITS_MODE");
        const char* sweep_lg_path = std::getenv("G2M_PREFILL_SWEEP_LOGITS_PATH");
        const bool sweep_lg_save = (sweep_lg_mode && std::strcmp(sweep_lg_mode, "save") == 0 && sweep_lg_path && *sweep_lg_path);
        const bool sweep_lg_cmp  = (sweep_lg_mode && std::strcmp(sweep_lg_mode, "compare") == 0 && sweep_lg_path && *sweep_lg_path);
        const bool sweep_copy_lg = copy_lg && (sweep_lg_save || sweep_lg_cmp);
        for (int L : sweep_lens) {
            if (quick_pf && L > 16384) continue;
            if (L > cfg.max_seq_len) continue;
            const auto ids_l = make_prompt(L);
            const auto t_rst0 = std::chrono::steady_clock::now();
            engine.reset();
            const double rst_ms = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - t_rst0).count();
            coord.barrier();
            const auto t_start = std::chrono::steady_clock::now();
            const auto rp = engine.prefill_slot(0, ids_l, /*dp_mode=*/false, /*copy_logits=*/sweep_copy_lg, nullptr);
            coord.barrier();
            const double wall_ms = std::chrono::duration<double, std::milli>(
                                       std::chrono::steady_clock::now() - t_start)
                                       .count();
            if (rank == 0) {
                const double tps = double(L) / (wall_ms * 1e-3);
                const double ms_per_4k = wall_ms * (4096.0 / double(L));
                const double cp_mib = double(rt.code_pool_used_bytes()) / double(1ull << 20);
                std::printf("  L=%7d | wall=%9.2f ms (r0=%9.2f ms, rst=%.2f ms) | %9.1f tok/s | %6.1f ms/4K | next_tok=%d | code_pool=%.2f MiB\n",
                            L, wall_ms, rp.step_ms, rst_ms, tps, ms_per_4k, rp.next_token, cp_mib);
                if (sweep_lg_save && !rp.logits.empty()) {
                    std::ofstream of(sweep_lg_path, std::ios::binary);
                    of.write(reinterpret_cast<const char*>(rp.logits.data()),
                             std::streamsize(rp.logits.size() * sizeof(float)));
                    std::printf("  [SWEEP_LOGITS_SAVED L=%d n=%zu next_tok=%d path=%s]\n",
                                L, rp.logits.size(), rp.next_token, sweep_lg_path);
                } else if (sweep_lg_cmp && !rp.logits.empty()) {
                    const auto base_lg = read_bin<float>(sweep_lg_path);
                    const auto stb = compare_f32(rp.logits, base_lg);
                    size_t bit_diff = 0;
                    uint32_t max_ulp = 0;
                    int32_t base_tok = -1;
                    float base_mx = -1.0e30f;
                    const size_t n_cmp = std::min(rp.logits.size(), base_lg.size());
                    for (size_t i = 0; i < n_cmp; ++i) {
                        if (base_lg[i] > base_mx) { base_mx = base_lg[i]; base_tok = int32_t(i); }
                        uint32_t a_bits = 0, b_bits = 0;
                        std::memcpy(&a_bits, &rp.logits[i], sizeof(uint32_t));
                        std::memcpy(&b_bits, &base_lg[i], sizeof(uint32_t));
                        if (a_bits != b_bits) {
                            ++bit_diff;
                            const uint32_t d = (a_bits > b_bits) ? (a_bits - b_bits) : (b_bits - a_bits);
                            if (d > max_ulp) max_ulp = d;
                        }
                    }
                    const double dlpb = std::fabs(log_prob_of(rp.logits, rp.next_token) -
                                                  log_prob_of(base_lg, rp.next_token));
                    std::printf("  [SWEEP_LOGITS_COMPARE L=%d] cos=%.8f max_abs=%.3e bit_diff=%zu/%zu max_ulp=%u |dlogprob|=%.6f next_tok=%d base_tok=%d\n",
                                L, stb.cos_sim, stb.max_abs, bit_diff, n_cmp, max_ulp, dlpb, rp.next_token, base_tok);
                }
            }
            if (args.profile_device_tick) {
                const auto& evs = engine.last_pf_tick_events();
                const double mhz = rt.device_tick_mhz();
                const uint32_t dropped = rt.device_tick_dropped();
                if (!args.profile_tick_out.empty()) {
                    const std::string path = args.profile_tick_out + "_pf" + std::to_string(L) + "_r" + std::to_string(rank) + ".csv";
                    const auto parent = std::filesystem::path(path).parent_path();
                    if (!parent.empty()) {
                        std::error_code ec;
                        std::filesystem::create_directories(parent, ec);
                    }
                    std::ofstream f(path);
                    if (f) {
                        f << "rank,L,pos0,chunk_T,mhz,host_ms,slot,plan_tag,op_name,is_mme,is_dyn,has_end,stage,engines,"
                             "t_start_min,t_start_max,t_end_min,t_end_max,dur_us,skew_us,rel_start_us,rel_end_us,"
                             "sum_core_us,avg_cores\n";
                        uint32_t t0_ref = 0u;
                        bool have_ref = false;
                        for (const auto& e : evs) {
                            if (!have_ref || int32_t(e.t_start_min - t0_ref) < 0) {
                                t0_ref = e.t_start_min;
                                have_ref = true;
                            }
                        }
                        for (const auto& e : evs) {
                            const double dur_us = e.has_end ? (double(int32_t(e.t_end_max - e.t_start_min)) / mhz) : -1.0;
                            const double skew_us = e.has_end ? (double(int32_t(e.t_end_max - e.t_end_min)) / mhz) : 0.0;
                            const double rs_us = double(int32_t(e.t_start_min - t0_ref)) / mhz;
                            const double re_us = e.has_end ? (double(int32_t(e.t_end_max - t0_ref)) / mhz) : rs_us;
                            const double sum_core_us = (e.has_end && e.valid_core_count > 0u)
                                ? (double(e.sum_core_ticks) / mhz) : 0.0;
                            const double avg_cores = (e.has_end && e.valid_core_count > 0u && dur_us > 0.0)
                                ? (sum_core_us / dur_us) : 0.0;
                            char line[640];
                            std::snprintf(line, sizeof(line),
                                          "%d,%d,%d,%d,%.5f,%.4f,%u,%s,%s,%d,%d,%d,%u,%u,%u,%u,%u,%u,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f\n",
                                          rank, L, engine.last_pf_tick_chunk_pos0(), engine.last_pf_tick_chunk_T(),
                                          mhz, engine.last_pf_tick_chunk_ms(), e.slot_index,
                                          e.plan_tag.c_str(), e.op_name.c_str(),
                                          e.is_mme ? 1 : 0, e.is_dyn ? 1 : 0, e.has_end ? 1 : 0,
                                          e.stage_idx, e.active_engines,
                                          e.t_start_min, e.t_start_max, e.t_end_min, e.t_end_max,
                                          dur_us, skew_us, rs_us, re_us, sum_core_us, avg_cores);
                            f << line;
                        }
                    }
                }
                if (rank == 0 && !evs.empty()) {
                    uint32_t t_min = evs[0].t_start_min;
                    uint32_t t_max = evs[0].has_end ? evs[0].t_end_max : evs[0].t_start_min;
                    for (const auto& e : evs) {
                        if (int32_t(e.t_start_min - t_min) < 0) t_min = e.t_start_min;
                        const uint32_t te = e.has_end ? e.t_end_max : e.t_start_min;
                        if (int32_t(te - t_max) > 0) t_max = te;
                    }
                    auto union_us = [&](auto pred) -> double {
                        std::vector<std::pair<double, double>> ivs;
                        for (const auto& e : evs) {
                            if (!e.has_end || !pred(e)) continue;
                            const double s = double(int32_t(e.t_start_min - t_min)) / mhz;
                            const double t = double(int32_t(e.t_end_max - t_min)) / mhz;
                            if (t > s) ivs.emplace_back(s, t);
                        }
                        if (ivs.empty()) return 0.0;
                        std::sort(ivs.begin(), ivs.end());
                        double tot = 0.0, cs = ivs[0].first, ce = ivs[0].second;
                        for (size_t i = 1; i < ivs.size(); ++i) {
                            if (ivs[i].first <= ce) ce = std::max(ce, ivs[i].second);
                            else { tot += (ce - cs); cs = ivs[i].first; ce = ivs[i].second; }
                        }
                        tot += (ce - cs);
                        return tot;
                    };
                    auto has_pfx = [](const std::string& tag, const char* p) {
                        return tag.rfind(p, 0) == 0;
                    };
                    const double span_ms = double(int32_t(t_max - t_min)) / (mhz * 1000.0);
                    const double mme_ms  = union_us([](const DirectTickEvent& e) { return e.is_mme; }) * 1e-3;
                    const double tpc_ms  = union_us([](const DirectTickEvent& e) { return !e.is_mme; }) * 1e-3;
                    const double act_ms  = union_us([](const DirectTickEvent&) { return true; }) * 1e-3;
                    const double overlap_ms = std::max(0.0, (mme_ms + tpc_ms) - act_ms);
                    const double idle_ms = std::max(0.0, span_ms - act_ms);
                    auto p_qkv = [&](const DirectTickEvent& e) { return has_pfx(e.plan_tag, "pf_qkv") || has_pfx(e.plan_tag, "pf_comp") || has_pfx(e.plan_tag, "pf_engram") || has_pfx(e.plan_tag, "pf_sp4_stage"); };
                    auto p_idx = [&](const DirectTickEvent& e) { return has_pfx(e.plan_tag, "pf_idx_"); };
                    auto p_att = [&](const DirectTickEvent& e) { return has_pfx(e.plan_tag, "pf_att_") || has_pfx(e.plan_tag, "pf_win_sync"); };
                    auto p_pa  = [&](const DirectTickEvent& e) { return has_pfx(e.plan_tag, "pf_post_attn"); };
                    auto p_moe = [&](const DirectTickEvent& e) { return has_pfx(e.plan_tag, "pf_moe_") || has_pfx(e.plan_tag, "pf_dyn_") || has_pfx(e.plan_tag, "pf_flat_"); };
                    auto p_sh  = [&](const DirectTickEvent& e) { return has_pfx(e.plan_tag, "pf_sh_") || has_pfx(e.plan_tag, "pf_post_moe"); };
                    const double qkv_ms  = union_us(p_qkv) * 1e-3;
                    const double idx_ms  = union_us(p_idx) * 1e-3;
                    const double att_ms  = union_us(p_att) * 1e-3;
                    const double pa_ms   = union_us(p_pa) * 1e-3;
                    const double moe_ms  = union_us(p_moe) * 1e-3;
                    const double sh_ms   = union_us(p_sh) * 1e-3;
                    std::printf("    [50MHz_GANTT L=%d pos0=%d T=%d ev=%zu drop=%u] span=%.2fms (host=%.2fms) | MME=%.2fms TPC=%.2fms overlap=%.2fms active=%.2fms IDLE/RoCE=%.2fms (%.1f%%) | qkv=%.2f idx=%.2f att=%.2f postA=%.2f moe=%.2f sh+pm=%.2f\n",
                                L, engine.last_pf_tick_chunk_pos0(), engine.last_pf_tick_chunk_T(),
                                evs.size(), dropped, span_ms, engine.last_pf_tick_chunk_ms(),
                                mme_ms, tpc_ms, overlap_ms, act_ms, idle_ms, (span_ms > 0 ? 100.0 * idle_ms / span_ms : 0.0),
                                qkv_ms, idx_ms, att_ms, pa_ms, moe_ms, sh_ms);
                    // ---- NC-1 Item 2b: per-core utilization, inter-op gaps, and "alone" time per prefill stage ----
                    const auto valid_core = [](const DirectTickEvent& e) {
                        return e.has_end && e.valid_core_count > 0u && int32_t(e.t_end_max - e.t_start_min) > 0;
                    };
                    const auto avg_cores_over = [&](auto pred) -> double {
                        double sum_us = 0.0;
                        bool any = false;
                        for (const auto& e : evs) {
                            if (!valid_core(e) || !pred(e)) continue;
                            sum_us += double(e.sum_core_ticks) / mhz;
                            any = true;
                        }
                        if (!any) return -1.0;
                        const double denom = union_us([&](const DirectTickEvent& e) { return valid_core(e) && pred(e); });
                        return (denom > 0.0) ? (sum_us / denom) : -1.0;
                    };
                    const double tpc_avg_cores = avg_cores_over([](const DirectTickEvent& e) { return !e.is_mme; });
                    const double mme_avg_cores = avg_cores_over([](const DirectTickEvent& e) { return e.is_mme; });
                    // Merged busy-interval gap distribution (us) over sorted valid has_end intervals (t > s).
                    std::vector<std::pair<double, double>> all_ivs;
                    all_ivs.reserve(evs.size());
                    for (const auto& e : evs) {
                        if (!e.has_end) continue;
                        const double s = double(int32_t(e.t_start_min - t_min)) / mhz;
                        const double t = double(int32_t(e.t_end_max - t_min)) / mhz;
                        if (t > s) all_ivs.emplace_back(s, t);
                    }
                    std::sort(all_ivs.begin(), all_ivs.end());
                    std::vector<double> gaps_us;
                    {
                        bool have_iv = false;
                        double cur_end = 0.0;
                        for (const auto& iv : all_ivs) {
                            if (!have_iv) { cur_end = iv.second; have_iv = true; continue; }
                            if (iv.first <= cur_end) {
                                cur_end = std::max(cur_end, iv.second);
                            } else {
                                gaps_us.push_back(iv.first - cur_end);
                                cur_end = iv.second;
                            }
                        }
                    }
                    const size_t gap_n = gaps_us.size();
                    double gap_mean_us = 0.0, gap_max_us = 0.0, gap_p95_us = 0.0;
                    if (gap_n > 0) {
                        double gsum = 0.0;
                        for (const double g : gaps_us) {
                            gsum += g;
                            gap_max_us = std::max(gap_max_us, g);
                        }
                        gap_mean_us = gsum / double(gap_n);
                        std::sort(gaps_us.begin(), gaps_us.end());
                        const size_t p95_idx = std::min(gap_n - 1, size_t(std::ceil(0.95 * double(gap_n))) - 1);
                        gap_p95_us = gaps_us[p95_idx];
                    }
                    // "Alone" time: part of a subsystem's union that is not overlapped by complementary work.
                    const auto alone_us = [&](auto pred) -> double {
                        bool has_mme = false, has_tpc = false;
                        for (const auto& e : evs) {
                            if (!e.has_end || !pred(e)) continue;
                            const double s = double(int32_t(e.t_start_min - t_min)) / mhz;
                            const double t = double(int32_t(e.t_end_max - t_min)) / mhz;
                            if (t <= s) continue;
                            if (e.is_mme) has_mme = true; else has_tpc = true;
                        }
                        if (!has_mme && !has_tpc) return 0.0;
                        double v = 0.0;
                        if (has_tpc && !has_mme) {
                            v = union_us([&](const DirectTickEvent& e) { return pred(e) || e.is_mme; })
                                - union_us([](const DirectTickEvent& e) { return e.is_mme; });
                        } else if (has_mme && !has_tpc) {
                            v = union_us([&](const DirectTickEvent& e) { return pred(e) || !e.is_mme; })
                                - union_us([](const DirectTickEvent& e) { return !e.is_mme; });
                        } else {
                            v = union_us([](const DirectTickEvent&) { return true; })
                                - union_us([&](const DirectTickEvent& e) { return !pred(e); });
                        }
                        return std::max(0.0, v);
                    };
                    // Per-subsystem avg cores: TPC matching events if any, else MME matching events (-1.0 if none).
                    const auto sub_avg_cores = [&](auto pred) -> double {
                        const double tpc_c = avg_cores_over([&](const DirectTickEvent& e) { return pred(e) && !e.is_mme; });
                        if (tpc_c >= 0.0) return tpc_c;
                        return avg_cores_over([&](const DirectTickEvent& e) { return pred(e) && e.is_mme; });
                    };
                    const auto fmt_c = [](double c) -> std::string {
                        if (c < 0.0) return std::string("-");
                        char buf[512];
                        std::snprintf(buf, sizeof(buf), "%.2f", c);
                        return std::string(buf);
                    };
                    const double qkv_alone_ms = alone_us(p_qkv) * 1e-3;
                    const double idx_alone_ms = alone_us(p_idx) * 1e-3;
                    const double att_alone_ms = alone_us(p_att) * 1e-3;
                    const double pa_alone_ms  = alone_us(p_pa) * 1e-3;
                    const double moe_alone_ms = alone_us(p_moe) * 1e-3;
                    const double sh_alone_ms  = alone_us(p_sh) * 1e-3;
                    const std::string tpc_c_s = fmt_c(tpc_avg_cores);
                    const std::string mme_c_s = fmt_c(mme_avg_cores);
                    const std::string qkv_c_s = fmt_c(sub_avg_cores(p_qkv));
                    const std::string idx_c_s = fmt_c(sub_avg_cores(p_idx));
                    const std::string att_c_s = fmt_c(sub_avg_cores(p_att));
                    const std::string pa_c_s  = fmt_c(sub_avg_cores(p_pa));
                    const std::string moe_c_s = fmt_c(sub_avg_cores(p_moe));
                    const std::string sh_c_s  = fmt_c(sub_avg_cores(p_sh));
                    std::printf("      [50MHz_CORES L=%d] TPC_avg_c=%s MME_avg_c=%s | gaps n=%zu mean=%.1fus max=%.1fus p95=%.1fus | "
                                "alone_ms/avg_c: qkv=%.2f/%s idx=%.2f/%s att=%.2f/%s postA=%.2f/%s moe=%.2f/%s sh+pm=%.2f/%s\n",
                                L, tpc_c_s.c_str(), mme_c_s.c_str(),
                                gap_n, gap_mean_us, gap_max_us, gap_p95_us,
                                qkv_alone_ms, qkv_c_s.c_str(), idx_alone_ms, idx_c_s.c_str(),
                                att_alone_ms, att_c_s.c_str(), pa_alone_ms, pa_c_s.c_str(),
                                moe_alone_ms, moe_c_s.c_str(), sh_alone_ms, sh_c_s.c_str());
                }
            }
        }
        engine.set_prefill_tick_capture_last_chunk(false);
        if (rank == 0) {
            const double cp_mib = double(rt.code_pool_used_bytes()) / double(1ull << 20);
            const bool cp_ok = (cp_mib < 108.0);
            std::printf("  code_pool final = %.2f MiB (< 108.0 MiB -> %s)\n", cp_mib, cp_ok ? "PASS" : "FAIL");
            if (!cp_ok) eat_gates_ok = false;
        }
    }

    coord.barrier();
    engine.flush_kv_trace();
    if (rank == 0 && engine.host_kv_offload_enabled()) {
        engine.print_host_kv_stats_v2("dsv41_test");
    }
    const bool oracle_pass = args.skip_oracle ||
                             (exact_matches == int(gold_gen.size())) ||
                             (step_ok[0] && step_ok[1] && step_cos[0] >= 0.92 && step_cos[1] >= 0.92 && step_cos[2] >= 0.92);
    const bool pass = oracle_pass && eat_gates_ok;
    if (rank == 0) {
        if (args.skip_oracle) {
            std::printf("\nOracle Step-1 skipped (--skip-oracle); gates -> %s\n", pass ? "PASS" : "FAIL");
        } else {
            std::printf("\nOracle greedy token match: %d/%zu (step0..2 cos=%.4f/%.4f/%.4f -> %s)\n",
                        exact_matches, gold_gen.size(), step_cos[0], step_cos[1], step_cos[2],
                        pass ? "PASS" : "FAIL");
        }
    }
    return (rank == 0 && !pass) ? 1 : 0;
}

void print_usage(const char* argv0) {
    std::printf(
        "Usage: %s [OPTIONS]\n"
        "\n"
        "GaudiRun g2m_dsv41_test - DeepSeek-V4.1-Flash multi-card (4c DP4xEP4 / 8c DP8xEP8 / 8c DP2xTP4xEP8)\n"
        "end-to-end accuracy gate and silicon benchmark harness for Intel Gaudi2.\n"
        "(--help / -h prints this summary and exits 0 immediately, before ShmCoord or /dev/accel are opened)\n"
        "\n"
        "Model paths & topology:\n"
        "  --modules LIST                 Comma-separated Gaudi2 module IDs (default: 0,1,2,3,4,5,6,7)\n"
        "  --weights DIR                  Packed .g2w weight shards directory\n"
        "  --ckpt DIR                     Model checkpoint directory (tokenizer + metadata)\n"
        "  --engram-meta FILE             Auxiliary lookup metadata binary (model-specific)\n"
        "  --mme-desc, --mme-desc-dir DIR Captured MME descriptor directory (default: ./mme_descs)\n"
        "  --oracle DIR                   Golden Oracle reference logits directory\n"
        "  --scal-cfg FILE                SCAL config JSON\n"
        "  --tp-size N                    Dense TP degree override: 0(auto), 1, 2, 4 (4 on 8 cards -> DP2xTP4xEP8)\n"
        "  --comm-backend MODE            Collective transport: auto|hcl|native|native-arc|native-host (default: hcl)\n"
        "  --hcl-fp32                     Legacy alias for --comm-rs-fp32 1 (FP32 MoE collectives)\n"
        "  --comm-rs-fp32 0|1             Orthogonal FP32 MoE RS/AR collectives (default: 1 on 8-card EP8, 0 on <=4-card)\n"
        "  --pf-tbo 0|1                   8-card Fence 59 2x1024 half-layer Prefill TBO (default: 0; Fail-Closed on 4c/TP4)\n"
        "  --max-seq-len N                Max context length (default: 4096)\n"
        "  --max-slots N                  Max concurrent local slots (0 = auto: 16 on 4c <=16K ctx, else 8)\n"
        "\n"
        "Precision, KV & prefill control (fail-closed CLI):\n"
        "  --no-kv-quant                  Disable exact FP8/FP4 KV quant-dequant sim. WARNING: also turns off\n"
        "                                 compact_kv/compact_idx -> dp_mme_idx_seg OFF -> ~16.8x slower TPC fallback\n"
        "  --kv-paged 0|1                 Paged KV + host-RAM offload toggle (default: auto)\n"
        "  --moe-fp8-143 auto|0|1         MoE FP8_143+w2_hilo override (auto=engine default, 0=FP8_152, 1=FP8_143)\n"
        "  --pf-hilo-mask MASK            Prefill selective HiLo bitmask [0..63] (default: 15)\n"
        "  --pf-w2-1pass 0|1              Prefill MoE W2 single-pass FP8 (default: 0)\n"
        "  --pf-attn-fp8 0|1|2            Prefill attention FP8_143 MME: 0=BF16, 1=QK FP8, 2=QK+PV FP8 (default: 2)\n"
        "  --route3b 0|1                  Indexer F32 block-max128 + L20 threshold pruning (default: 0)\n"
        "  --route3b-l20-only 0|1         Restrict indexer block-max128 tail writes to L20 (default: 1)\n"
        "  --route1c 0|1                  Persistent FP8_143+F32 k_scale (132 B/row) indexer (default: 0)\n"
        "  --pf-idx-fp8 0|1               FP8_152 dual-scale prefill indexer (default: 0)\n"
        "  --pf-att-sp-dedup 0|1          4-card sequence-parallel attention zero-drain subplan dedup (default: 1)\n"
        "  --dsv41-mme-merge 0|1          Safe static DSV4.1 DirectPlan MME merge (default: 1)\n"
        "  --dyn-ovf-batch 0|1            W2HiLo cap256 + batched overflow + LPT A/B scheduling (default: 1)\n"
        "  --mme-splitk 0|1               Deterministic 2-slot FP32 fused Split-K (default: 0)\n"
        "  --moe-w2-wht64 0|1             WHT-64 1-Pass FP8_143 MoE W2 rotation (default: 0)\n"
        "  --moe-w2-wht32 0|1             WHT-32 (rot=2) 1-Pass FP8_143 MoE W2 for TP8 F_loc=288 (default: 0)\n"
        "  --moe-w2-wht64-scope hbm|all40 WHT layer scope (alias: --moe-w2-wht-scope, default: hbm)\n"
        "  --moe-w2-wht64-hilo-keep SPEC  Layers kept on W2HiLo (CSV/ranges/hex, alias: --moe-w2-wht-hilo-keep)\n"
        "  --pf-idx-zero-survivor 0|1     1M Indexer zero-survivor early exit (default: 1)\n"
        "  --dense-hilo-layers SPEC       Symmetric 40L Dense HiLo precision overrides\n"
        "  --sq-calib PATH                Offline SmoothQuant static-fold calibration JSON\n"
        "  --epilogue-f8-fuse 0|1         Fused pre-norm 1-Pass FP8 epilogue (default: 0)\n"
        "  --rdec-surplus 0|1             Long-context (120K+) decode-row ladder & surplus HBM auto-sizing (default: 1)\n"
        "  --c1-attn-short-4k 0|1         Fused linear short-context single-stream attention (default: 1)\n"
        "  --engram-l1-prelaunch 0|1      Draft-to-Verify host lookup L1 pre-launch (default: 1)\n"
        "  --draft-tp-moe 0|1             3-layer speculative draft TP-MME MoE (default: 0)\n"
        "  --probe-act-sensitivity FILE   Run 40L activation outlier & sensitivity probe and save JSON\n"
        "  --dump-chan-amax FILE          Dump per-channel chan_amax JSON alongside --probe-act-sensitivity\n"
        "  --ep8-dyn-replicas N           Dynamic EP hot-replica count: -1(auto), 0, 4, 8\n"
        "  --eplb-trickle 0|1             Background micro-drip EPLB P2P expert migration with A+S staging (default: 0)\n"
        "  --sram-code-pool-kb N          SRAM TPC code pool in KiB [0..2560] (pure integer, default: 0)\n"
        "  --host-kv-hbm-rows N           Per-slot decode hot HBM rows (power of 2 >= 1024)\n"
        "  --kv-trace FILE                Diagnostic KV trace output file (default: off)\n"
        "\n"
        "Engram / host lookup-table cache (optional):\n"
        "  --engram-pack PATH             Optional compact single-file lookup table\n"
        "  --engram-cache-gb F            Tiered row cache host RAM budget in GiB (default: 0)\n"
        "  --engram-cache-share 0|1       Share tiered row cache across ranks via MAP_SHARED (default: 1)\n"
        "  --engram-io-engine MODE        NVMe IO engine: auto|uring|pread (default: auto)\n"
        "  --engram-direct-io MODE        O_DIRECT mode: auto|on|off (default: auto)\n"
        "  --engram-io-qd N               Per-worker io_uring queue depth [0..256] (0=auto, default: 0)\n"
        "\n"
        "Benchmarks & validation gates:\n"
        "  --bench-steps N                Decode benchmark steps (default: 32)\n"
        "  --no-layer-check               Disable per-layer Golden Oracle logits comparison\n"
        "  --profile-c1                   C1 decode profiling mode\n"
        "  --bench-dp                     Data-parallel serving benchmark\n"
        "  --bench-dspark                 DSpark speculative decode benchmark\n"
        "  --bench-prefill                Prefill latency benchmark\n"
        "  --skip-oracle                  Skip Step-1 oracle_raw decode (for standalone --bench-prefill)\n"
        "  --bench-long-ctx               Long-context benchmark\n"
        "  --bench-eat, --bench-eat-dspark                 EAT acceptance gate (plain / DSpark)\n"
        "  --bench-eat-lc512k, --bench-eat-lc512k-dspark   EAT gate at 512K context (plain / DSpark)\n"
        "  --bench-topic2a                Unshared vs CoW-shared 64K/128K parity + speedup\n"
        "  --bench-host-remap             Host KV offload 5-stage remap + steady dual-track benchmark\n"
        "  --chat-template                Apply chat template to prompts\n"
        "  --dfly2-dir DIR                External DFly2 drafter weight directory\n"
        "  --dfly2-topk N                 External drafter top-k candidates (default: 3)\n"
        "  --test-w3-paged                Paged KV silicon gate: kv_move_slot + C1 Tree 8192 boundary + page leak\n"
        "  --test-w3-kc2                  Long-context paged KV silicon benchmark (120K C1 & C16 + 1M capacity)\n"
        "  --c1-exact-moe                 Disable 4c kcap=8 MoE split for bit-exact isolation\n"
        "  --bias-vl FILE                 Optional 60 KiB [40,384] F32 VL MoE routing bias\n"
        "  --vl-golden-dir DIR            Official 3-case VL golden logits parity gate\n"
        "\n"
        "Speculative / tree gates:\n"
        "  --test-gen-tree                Arbitrary-tree bit-exactness gate (BIT_EXACT_PASS)\n"
        "  --test-batch-tree-parity       Multi-stream 0Tr-FGCB-Tree (B=4/8) bit-exactness gate\n"
        "  --test-dyn-k-parity            Physical dynamic-K shrinking silicon parity gate\n"
        "  --test-b32-dp                  DP4/DP8 B=32 chunked draft + K=3 verify parity gate\n"
        "  --gen-tree-pos N               Optional single tree-gate position override (0 = default sweep)\n"
        "\n"
        "Device tick profiling (50 MHz zero-fence HW Gantt):\n"
        "  --profile-device-tick          Enable 50 MHz device tick capture\n"
        "  --profile-tick-baseline        Unprofiled baseline on the exact same trace (overhead audit)\n"
        "  --profile-tick-mode MODE       Capture mode: c1 | c2 | bN | bN_tree | ..._real (default: c1)\n"
        "  --profile-tick-pos N           Capture decode position (default: 4096)\n"
        "  --profile-tick-out DIR         Tick trace output directory\n"
        "  --profile-tick-k K[,K...]      Capture K sweep (1|2|3|4|6, comma-separated list)\n"
        "\n"
        "  -h, --help                     Show this help message and exit 0 immediately\n",
        argv0);
}

}  // namespace

int main(int argc, char** argv) {
    TestArgs args;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            return 0;
        }
        if (a == "--modules" && i + 1 < argc) args.modules = parse_modules_csv(argv[++i]);
        else if (a == "--weights" && i + 1 < argc) args.weight_dir = argv[++i];
        else if (a == "--ckpt" && i + 1 < argc) args.ckpt_dir = argv[++i];
        else if (a == "--engram-meta" && i + 1 < argc) args.engram_meta = argv[++i];
        else if (a == "--engram-pack" && i + 1 < argc) args.engram_pack_path = argv[++i];
        else if (a == "--engram-cache-gb" && i + 1 < argc) args.engram_cache_gb = std::max(0.0, std::atof(argv[++i]));
        else if (a == "--engram-cache-share" && i + 1 < argc) args.engram_cache_share = (std::atoi(argv[++i]) != 0);
        else if (a == "--engram-io-engine" && i + 1 < argc) args.engram_io_engine = argv[++i];
        else if (a == "--engram-direct-io" && i + 1 < argc) args.engram_direct_io = argv[++i];
        else if (a == "--engram-io-qd" && i + 1 < argc) args.engram_io_qd = std::clamp(std::atoi(argv[++i]), 0, 256);
        else if ((a == "--mme-desc" || a == "--mme-desc-dir") && i + 1 < argc) args.mme_desc_dir = argv[++i];
        else if (a == "--oracle" && i + 1 < argc) args.oracle_dir = argv[++i];
        else if (a == "--scal-cfg" && i + 1 < argc) args.scal_cfg = argv[++i];
        else if (a == "--dfly2-dir" && i + 1 < argc) args.dfly2_dir = argv[++i];
        else if (a == "--dfly2-topk" && i + 1 < argc) args.dfly2_topk = std::atoi(argv[++i]);
        else if (a == "--max-seq-len" && i + 1 < argc) args.max_seq_len = std::atoi(argv[++i]);
        else if (a == "--max-slots" && i + 1 < argc) args.max_slots = std::atoi(argv[++i]);
        else if (a == "--tp-size" && i + 1 < argc) args.tp_size = std::atoi(argv[++i]);
        else if (a == "--bench-steps" && i + 1 < argc) args.bench_steps = std::atoi(argv[++i]);
        else if (a == "--no-layer-check") args.check_layers = false;
        else if (a == "--no-kv-quant") args.kv_quant_sim = false;
        else if (a == "--profile-c1") args.profile_c1 = true;
        else if (a == "--bench-dp") args.bench_dp = true;
        else if (a == "--bench-dspark") args.bench_dspark = true;
        else if (a == "--chat-template") args.chat_template = true;
        else if (a == "--bench-long-ctx") args.bench_long_ctx = true;
        else if (a == "--bench-eat") args.bench_eat = true;
        else if (a == "--bench-eat-dspark") args.bench_eat_dspark = true;
        else if (a == "--bench-eat-lc512k") args.bench_eat_lc512k = true;
        else if (a == "--bench-eat-lc512k-dspark") args.bench_eat_lc512k_dspark = true;
        else if (a == "--bench-prefill") args.bench_prefill = true;
        else if (a == "--skip-oracle") args.skip_oracle = true;
        else if (a == "--kv-trace" && i + 1 < argc) args.kv_trace_path = argv[++i];
        else if (a == "--host-kv-hbm-rows") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "FATAL: --host-kv-hbm-rows requires a power-of-2 integer >= 1024\n");
                return 2;
            }
            try {
                args.host_kv_hbm_rows = g2m::parse_host_kv_hbm_rows_cli(argv[++i]);
            } catch (const std::invalid_argument& e) {
                std::fprintf(stderr, "FATAL: %s\n", e.what());
                return 2;
            }
        } else if (a == "--kv-paged") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "FATAL: --kv-paged requires 0 or 1\n");
                return 2;
            }
            const std::string v = argv[++i];
            if (v == "0") args.kv_paged = 0;
            else if (v == "1") args.kv_paged = 1;
            else {
                std::fprintf(stderr, "FATAL: invalid --kv-paged '%s' (expected 0 or 1)\n", v.c_str());
                return 2;
            }
        } else if (a == "--test-w3-paged") {
            args.test_w3_paged = true;
        } else if (a == "--bench-topic2a") {
            args.bench_topic2a = true;
        } else if (a == "--bench-host-remap") {
            args.bench_host_remap = true;
        } else if (a == "--test-w3-kc2") {
            args.test_w3_kc2 = true;
        } else if (a == "--hcl-fp32") {
            args.hcl_fp32 = true;
        } else if (a == "--comm-rs-fp32") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "FATAL: --comm-rs-fp32 requires 0 or 1\n");
                return 2;
            }
            try {
                args.comm_rs_fp32 = g2m::parse_comm_rs_fp32_cli(argv[++i]);
            } catch (const std::invalid_argument& e) {
                std::fprintf(stderr, "FATAL: %s\n", e.what());
                return 2;
            }
        } else if (a == "--pf-tbo") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "FATAL: --pf-tbo requires 0 or 1\n");
                return 2;
            }
            try {
                args.pf_tbo = g2m::parse_pf_tbo_cli(argv[++i]);
            } catch (const std::invalid_argument& e) {
                std::fprintf(stderr, "FATAL: %s\n", e.what());
                return 2;
            }
        } else if (a == "--tbo-debug-stop-layer" && i + 1 < argc) {
            args.tbo_debug_stop_layer = std::atoi(argv[++i]);
        } else if (a == "--tbo-test-allow-4c") {
            args.pf_tbo_test_allow_4c = true;
        } else if (a == "--profile-device-tick") {
            args.profile_device_tick = true;
        } else if (a == "--profile-tick-baseline") {
            args.profile_tick_baseline = true;
        } else if (a == "--profile-tick-out" && i + 1 < argc) {
            args.profile_tick_out = argv[++i];
        } else if (a == "--profile-tick-mode" && i + 1 < argc) {
            args.profile_tick_mode = argv[++i];
        } else if (a == "--profile-tick-pos" && i + 1 < argc) {
            args.profile_tick_pos = std::atoi(argv[++i]);
        } else if (a == "--profile-tick-k" && i + 1 < argc) {
            const std::string ks = argv[++i];
            if (ks.find(',') != std::string::npos) {
                args.profile_tick_k_list = ks;
                args.profile_tick_k = std::atoi(ks.c_str());
            } else {
                args.profile_tick_k = std::atoi(ks.c_str());
            }
        } else if (a == "--test-gen-tree") {
            args.test_gen_tree = true;
        } else if (a == "--test-batch-tree-parity") {
            args.test_batch_tree_parity = true;
        } else if (a == "--test-dyn-k-parity") {
            args.test_dyn_k_parity = true;
        } else if (a == "--test-b32-dp") {
            args.test_b32_dp = true;
        } else if (a == "--gen-tree-pos" && i + 1 < argc) {
            args.gen_tree_pos = std::atoi(argv[++i]);
        } else if (a == "--c1-exact-moe") {
            args.c1_exact_moe = true;
        } else if (a == "--bias-vl" && i + 1 < argc) {
            args.bias_vl_path = argv[++i];
        } else if (a == "--vl-golden-dir" && i + 1 < argc) {
            args.vl_golden_dir = argv[++i];
        } else if (a == "--ep8-dyn-replicas" && i + 1 < argc) {
            args.ep8_dyn_replicas = std::atoi(argv[++i]);
        } else if (a == "--eplb-trickle") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "FATAL: --eplb-trickle requires 0 or 1\n");
                return 2;
            }
            const std::string v = argv[++i];
            if (v == "0") args.eplb_trickle = false;
            else if (v == "1") args.eplb_trickle = true;
            else {
                std::fprintf(stderr, "FATAL: invalid --eplb-trickle '%s' (expected 0 or 1)\n", v.c_str());
                return 2;
            }
        } else if (a == "--pf-hilo-mask" && i + 1 < argc) {
            args.pf_hilo_mask = std::clamp(std::atoi(argv[++i]), 0, 63);
            args.pf_hilo_mask_set = true;
        } else if (a == "--pf-w2-1pass" && i + 1 < argc) {
            args.pf_w2_1pass = (std::atoi(argv[++i]) != 0);
        } else if (a == "--pf-attn-fp8" && i + 1 < argc) {
            args.pf_attn_fp8 = std::clamp(std::atoi(argv[++i]), 0, 2);
        } else if (a == "--sram-code-pool-kb") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "FATAL: --sram-code-pool-kb requires an integer in [0, 2560]\n");
                return 2;
            }
            const char* raw = argv[++i];
            int kb = 0;
            if (!parse_pure_int_cli(raw, kb) || kb < 0 || kb > 2560) {
                std::fprintf(stderr, "FATAL: invalid --sram-code-pool-kb '%s' (expected pure integer in [0, 2560])\n", raw);
                return 2;
            }
            args.sram_code_pool_kb = kb;
        } else if (a == "--moe-fp8-143") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "FATAL: --moe-fp8-143 requires auto|0|1\n");
                return 2;
            }
            const std::string raw = argv[++i];
            std::string v = raw;
            for (char& c : v) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (v == "auto" || v == "-1") args.moe_fp8_143 = -1;
            else if (v == "0") args.moe_fp8_143 = 0;
            else if (v == "1") args.moe_fp8_143 = 1;
            else {
                std::fprintf(stderr, "FATAL: invalid --moe-fp8-143 '%s' (expected auto|0|1)\n", raw.c_str());
                return 2;
            }
        } else if (a == "--route3b") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "FATAL: --route3b requires 0 or 1\n");
                return 2;
            }
            const std::string v = argv[++i];
            if (v == "0") args.route3b = false;
            else if (v == "1") args.route3b = true;
            else {
                std::fprintf(stderr, "FATAL: invalid --route3b '%s' (expected 0 or 1)\n", v.c_str());
                return 2;
            }
        } else if (a == "--route3b-l20-only") {
            if (i + 1 >= argc) { std::fprintf(stderr, "FATAL: --route3b-l20-only requires 0 or 1\n"); return 2; }
            const std::string v = argv[++i];
            if (v == "0") args.route3b_l20_only = false;
            else if (v == "1") args.route3b_l20_only = true;
            else { std::fprintf(stderr, "FATAL: invalid --route3b-l20-only '%s'\n", v.c_str()); return 2; }
        } else if (a == "--route1c") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "FATAL: --route1c requires 0 or 1\n");
                return 2;
            }
            const std::string v = argv[++i];
            if (v == "0") args.route1c = false;
            else if (v == "1") args.route1c = true;
            else {
                std::fprintf(stderr, "FATAL: invalid --route1c '%s' (expected 0 or 1)\n", v.c_str());
                return 2;
            }
        } else if (a == "--pf-idx-fp8") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "FATAL: --pf-idx-fp8 requires 0 or 1\n");
                return 2;
            }
            const std::string v = argv[++i];
            if (v == "0") args.pf_idx_fp8 = false;
            else if (v == "1") args.pf_idx_fp8 = true;
            else {
                std::fprintf(stderr, "FATAL: invalid --pf-idx-fp8 '%s' (expected 0 or 1)\n", v.c_str());
                return 2;
            }
        } else if (a == "--pf-att-sp-dedup") {
            if (i + 1 >= argc) { std::fprintf(stderr, "FATAL: --pf-att-sp-dedup requires 0 or 1\n"); return 2; }
            const std::string v = argv[++i];
            if (v == "0") args.pf_att_sp_dedup = false;
            else if (v == "1") args.pf_att_sp_dedup = true;
            else { std::fprintf(stderr, "FATAL: invalid --pf-att-sp-dedup '%s'\n", v.c_str()); return 2; }
        } else if (a == "--dsv41-mme-merge") {
            if (i + 1 >= argc) { std::fprintf(stderr, "FATAL: --dsv41-mme-merge requires 0 or 1\n"); return 2; }
            const std::string v = argv[++i];
            if (v == "0") args.dsv41_mme_merge = false;
            else if (v == "1") args.dsv41_mme_merge = true;
            else { std::fprintf(stderr, "FATAL: invalid --dsv41-mme-merge '%s'\n", v.c_str()); return 2; }
        } else if (a == "--dyn-ovf-batch") {
            if (i + 1 >= argc) { std::fprintf(stderr, "FATAL: --dyn-ovf-batch requires 0 or 1\n"); return 2; }
            const std::string v = argv[++i];
            if (v == "0") args.dyn_ovf_batch = false;
            else if (v == "1") args.dyn_ovf_batch = true;
            else { std::fprintf(stderr, "FATAL: invalid --dyn-ovf-batch '%s'\n", v.c_str()); return 2; }
        } else if (a == "--mme-splitk") {
            if (i + 1 >= argc) { std::fprintf(stderr, "FATAL: --mme-splitk requires 0 or 1\n"); return 2; }
            const std::string v = argv[++i];
            if (v == "0") args.mme_splitk = false;
            else if (v == "1") args.mme_splitk = true;
            else { std::fprintf(stderr, "FATAL: invalid --mme-splitk '%s'\n", v.c_str()); return 2; }
        } else if (a == "--moe-w2-wht64") {
            if (i + 1 >= argc) { std::fprintf(stderr, "FATAL: --moe-w2-wht64 requires 0 or 1\n"); return 2; }
            const std::string v = argv[++i];
            if (v == "0") args.moe_w2_wht64 = false;
            else if (v == "1") args.moe_w2_wht64 = true;
            else { std::fprintf(stderr, "FATAL: invalid --moe-w2-wht64 '%s'\n", v.c_str()); return 2; }
            args.moe_w2_wht64_set = true;
        } else if (a == "--moe-w2-wht32") {
            if (i + 1 >= argc) { std::fprintf(stderr, "FATAL: --moe-w2-wht32 requires 0 or 1\n"); return 2; }
            const std::string v = argv[++i];
            if (v == "0") args.moe_w2_wht32 = false;
            else if (v == "1") args.moe_w2_wht32 = true;
            else { std::fprintf(stderr, "FATAL: invalid --moe-w2-wht32 '%s'\n", v.c_str()); return 2; }
        } else if (a == "--moe-w2-wht64-scope" || a == "--moe-w2-wht-scope") {
            if (i + 1 >= argc) { std::fprintf(stderr, "FATAL: %s requires hbm or all40\n", a.c_str()); return 2; }
            args.moe_w2_wht64_scope = argv[++i];
            args.moe_w2_wht64_scope_set = true;
        } else if (a == "--moe-w2-wht64-hilo-keep" || a == "--moe-w2-wht-hilo-keep") {
            if (i + 1 >= argc) { std::fprintf(stderr, "FATAL: %s requires csv|hex\n", a.c_str()); return 2; }
            args.moe_w2_wht64_hilo_keep = argv[++i];
            args.moe_w2_wht64_hilo_keep_set = true;
        } else if (a == "--pf-idx-zero-survivor") {
            if (i + 1 >= argc) { std::fprintf(stderr, "FATAL: --pf-idx-zero-survivor requires 0 or 1\n"); return 2; }
            const std::string v = argv[++i];
            if (v == "0") args.pf_idx_zero_survivor = false;
            else if (v == "1") args.pf_idx_zero_survivor = true;
            else { std::fprintf(stderr, "FATAL: invalid --pf-idx-zero-survivor '%s'\n", v.c_str()); return 2; }
        } else if (a == "--dense-hilo-layers" && i + 1 < argc) {
            args.dense_hilo_layers = argv[++i];
        } else if (a == "--sq-calib" && i + 1 < argc) {
            args.sq_calib_path = argv[++i];
        } else if (a == "--epilogue-f8-fuse") {
            if (i + 1 >= argc) { std::fprintf(stderr, "FATAL: --epilogue-f8-fuse requires 0 or 1\n"); return 2; }
            const std::string v = argv[++i];
            if (v == "0") args.epilogue_f8_fuse = false;
            else if (v == "1") args.epilogue_f8_fuse = true;
            else { std::fprintf(stderr, "FATAL: invalid --epilogue-f8-fuse '%s'\n", v.c_str()); return 2; }
        } else if (a == "--rdec-surplus") {
            if (i + 1 >= argc) { std::fprintf(stderr, "FATAL: --rdec-surplus requires 0 or 1\n"); return 2; }
            const std::string v = argv[++i];
            if (v == "0") args.rdec_surplus = false;
            else if (v == "1") args.rdec_surplus = true;
            else { std::fprintf(stderr, "FATAL: invalid --rdec-surplus '%s'\n", v.c_str()); return 2; }
        } else if (a == "--c1-attn-short-4k") {
            if (i + 1 >= argc) { std::fprintf(stderr, "FATAL: --c1-attn-short-4k requires 0 or 1\n"); return 2; }
            const std::string v = argv[++i];
            if (v == "0") args.c1_attn_short_4k = false;
            else if (v == "1") args.c1_attn_short_4k = true;
            else { std::fprintf(stderr, "FATAL: invalid --c1-attn-short-4k '%s'\n", v.c_str()); return 2; }
        } else if (a == "--engram-l1-prelaunch") {
            if (i + 1 >= argc) { std::fprintf(stderr, "FATAL: --engram-l1-prelaunch requires 0 or 1\n"); return 2; }
            const std::string v = argv[++i];
            if (v == "0") args.engram_l1_prelaunch = false;
            else if (v == "1") args.engram_l1_prelaunch = true;
            else { std::fprintf(stderr, "FATAL: invalid --engram-l1-prelaunch '%s'\n", v.c_str()); return 2; }
        } else if (a == "--draft-tp-moe") {
            if (i + 1 >= argc) { std::fprintf(stderr, "FATAL: --draft-tp-moe requires 0 or 1\n"); return 2; }
            const std::string v = argv[++i];
            if (v == "0") args.draft_tp_moe = false;
            else if (v == "1") args.draft_tp_moe = true;
            else { std::fprintf(stderr, "FATAL: invalid --draft-tp-moe '%s'\n", v.c_str()); return 2; }
        } else if (a == "--probe-act-sensitivity" && i + 1 < argc) {
            args.probe_act_sensitivity_out = argv[++i];
        } else if (a == "--dump-chan-amax" && i + 1 < argc) {
            args.dump_chan_amax_out = argv[++i];
        } else if (a == "--comm-backend") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "FATAL: --comm-backend requires auto|hcl|native|native-arc|native-host\n");
                return 2;
            }
            std::string v = argv[++i];
            for (char& c : v) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (v != "auto" && v != "hcl" && v != "native" && v != "native-arc" && v != "native-host") {
                std::fprintf(stderr, "FATAL: invalid --comm-backend '%s' (expected auto|hcl|native|native-arc|native-host)\n", v.c_str());
                return 2;
            }
            args.comm_backend = v;
        }
    }

    if (!args.kv_quant_sim) {
        std::fprintf(stderr,
                     "[WARN] ============================================================================\n"
                     "[WARN] --no-kv-quant disables compact_kv/compact_idx -> dp_mme_idx_seg is OFF and the\n"
                     "[WARN] ~16.8x slower TPC dsv41_indexer_score_gaudi2 fallback runs instead.\n"
                     "[WARN] Omit --no-kv-quant for the fast MME dp_mme_idx_seg verify path.\n"
                     "[WARN] ============================================================================\n");
        std::fflush(stderr);
    }

    // Wave 3A + Lane B18 (#1A) Fail-Fast: validate resolved defaults BEFORE opening ShmCoord or forking workers.
    {
        const int W_pre = int(args.modules.size());
        const bool tp4_pre = (args.tp_size == 4 && (W_pre == 4 || W_pre == 8)) || (args.tp_size == 0 && W_pre == 4);
        if (!g2m::dsv41_tbo_debug_stop_layer_valid(args.tbo_debug_stop_layer)) {
            std::fprintf(stderr, "FATAL: invalid --tbo-debug-stop-layer %d (expected -1 or 0..19)\n",
                         args.tbo_debug_stop_layer);
            return 2;
        }
        const auto dp8_def = g2m::resolve_dp8_default_track(
            g2m::make_dp8_default_track_input(
                W_pre, tp4_pre, !args.dfly2_dir.empty(),
                args.moe_fp8_143,
                args.moe_w2_wht64, args.moe_w2_wht64_set,
                args.moe_w2_wht32,
                args.pf_hilo_mask, args.pf_hilo_mask_set,
                args.comm_rs_fp32,
                args.pf_tbo,
                args.moe_w2_wht64_hilo_keep_set, args.moe_w2_wht64_hilo_keep,
                args.moe_w2_wht64_scope_set, args.moe_w2_wht64_scope));
        const auto rs_pol = g2m::resolve_dsv41_comm_rs_fp32_default({
            W_pre, g2m::dsv41_default_ep_size(W_pre), tp4_pre, args.comm_rs_fp32, args.hcl_fp32,
            /*use_pf_1cat_moe=*/!tp4_pre});
        if (!rs_pol.valid) {
            std::fprintf(stderr, "FATAL: invalid --comm-rs-fp32/--hcl-fp32: %s\n", rs_pol.reason);
            return 2;
        }
        {
            const bool is_nat_arc_pre =
                g2m::resolve_comm_backend_is_native(args.comm_backend, W_pre, g2m::CommAutoModel::Dsv41, args.tp_size) &&
                (g2m::resolve_native_transport_kind(args.comm_backend) == g2m::NativeTransportKind::ScaleUpArc);
            const bool allow_4c_test = args.pf_tbo_test_allow_4c && (W_pre == 4) && !tp4_pre && is_nat_arc_pre;
            if (!allow_4c_test) {
                const auto tbo_pol = g2m::resolve_pf_tbo_policy({
                    W_pre, tp4_pre, dp8_def.pf_tbo, is_nat_arc_pre ? 2u : 1u, /*bridge_lanes=*/2u});
                if (!tbo_pol.valid) {
                    std::fprintf(stderr, "FATAL: invalid --pf-tbo: %s\n", tbo_pol.reason);
                    return 2;
                }
            }
        }
        const auto wht_sel = g2m::resolve_moe_w2_wht_cli(dp8_def.moe_w2_wht64, args.moe_w2_wht32);
        if (!wht_sel.valid) {
            std::fprintf(stderr, "FATAL: invalid WHT CLI flags: %s\n", wht_sel.reason);
            return 2;
        }
        const auto wht_fp8 = g2m::validate_wht_cli_fp8_143_compat(wht_sel.rot, dp8_def.moe_fp8_143);
        if (!wht_fp8.valid) {
            std::fprintf(stderr, "FATAL: invalid WHT/--moe-fp8-143 combination: %s\n", wht_fp8.reason);
            return 2;
        }
        try {
            (void)g2m::parse_wht64_scope(dp8_def.moe_w2_wht64_scope);
            if (!dp8_def.moe_w2_wht64_hilo_keep.empty()) {
                (void)g2m::parse_layer_mask40(dp8_def.moe_w2_wht64_hilo_keep);
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "FATAL: invalid WHT scope/mask: %s\n", e.what());
            return 2;
        }
    }

    // P0-5 Fail-Fast: validate --profile-tick-pos 256 alignment BEFORE spawning multi-card cold boot.
    if (args.profile_device_tick) {
        try {
            g2m::validate_profile_tick_pos(args.profile_tick_mode, args.profile_tick_pos, args.max_seq_len);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "FATAL: %s\n", e.what());
            return 2;
        }
    }

    const int W = int(args.modules.size());
    const std::string shm_name = "/g2m_dsv41_" + std::to_string(::getpid());
    ShmCoord owner(shm_name, W, /*owner=*/true);

    if (W == 1) {
        try {
            return run_worker(args, 0, 1, args.modules[0], shm_name);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "FATAL [rank 0]: %s\n", e.what());
            return 1;
        }
    }

    std::vector<pid_t> pids;
    for (int r = 0; r < W; ++r) {
        const pid_t pid = ::fork();
        if (pid < 0) {
            std::perror("fork");
            return 1;
        }
        if (pid == 0) {
            try {
                const int rc = run_worker(args, r, W, args.modules[size_t(r)], shm_name);
                ::_exit(rc);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "FATAL [rank %d mod %d]: %s\n", r, args.modules[size_t(r)], e.what());
                ::_exit(1);
            }
        }
        pids.push_back(pid);
    }

    int worst_rc = 0;
    for (int r = 0; r < W; ++r) {
        int st = 0;
        ::waitpid(pids[size_t(r)], &st, 0);
        const int rc = WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st);
        if (rc != 0) {
            std::fprintf(stderr, "[parent] rank %d exited with code %d\n", r, rc);
            worst_rc = rc;
        }
    }
    return worst_rc;
}
