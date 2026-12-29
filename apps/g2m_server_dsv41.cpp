// SPDX-License-Identifier: Apache-2.0
// Thin DeepSeek-V4.1-Flash OpenAI HTTP server launcher (Route 2A: Layer-2 ServingEngine + supervisor).
#include "g2m_server_internal.hpp"
#include "g2m/serving_supervisor.hpp"
#include "g2m/engram_pack_format.hpp"
#include "g2m/host_table_residency.hpp"
#include "g2m/prefix_radix_cache.hpp"
#include "g2m/tinylfu_row_cache.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace g2m {
namespace srv_detail {

std::unique_ptr<ChatCodec> make_dsv41_chat_codec(int32_t think_end_id);
int run_dsv41_worker(const ServerArgs& args, int rank, int world_size, int module_id,
                     const std::string& shm_name, const std::string& pfx_shm_name,
                     ServerRpcBoard* rpc, const Tokenizer* shared_tok,
                     const GuidedVocabIndex* shared_gv,
                     TinyLfuRowCache* const shared_engram_caches[2]);

bool validate_dsv41_server_args(const ServerArgs& args, int& exit_code) {
    exit_code = 0;
    if (!args.host_kv_hbm_rows_raw.empty()) {
        try {
            const_cast<ServerArgs&>(args).host_kv_hbm_rows =
                g2m::parse_host_kv_hbm_rows_cli(args.host_kv_hbm_rows_raw.c_str());
        } catch (const std::invalid_argument& e) {
            std::fprintf(stderr, "FATAL: %s\n", e.what());
            exit_code = 2;
            return false;
        }
    }
    {
        g2m::DynKMode parsed{};
        if (!g2m::parse_dyn_k_mode(args.smart_dyn_k_mode, parsed)) {
            std::fprintf(stderr,
                         "FATAL: invalid --smart-dyn-k '%s' (expected auto|off|fixed1|fixed2|fixed3|fixed4|fixed6)\n",
                         args.smart_dyn_k_mode.c_str());
            exit_code = 2;
            return false;
        }
    }
    const int W = int(args.modules.size());
    std::string main_profile = !args.profile.empty() ? args.profile : server_env_str("G2M_SERVING_PROFILE", "interactive");
    for (char& c : main_profile) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    {
        const bool tp4_dense = g2m::resolve_server_use_tp4_dense(
            W, main_profile, args.tp_size, !args.dfly2_dir.empty());
        const auto dp8_def = g2m::resolve_dp8_default_track(
            g2m::make_dp8_default_track_input(
                W, tp4_dense, !args.dfly2_dir.empty(),
                args.moe_fp8_143,
                args.moe_w2_wht64, args.moe_w2_wht64_set,
                args.moe_w2_wht32,
                args.pf_hilo_mask, args.pf_hilo_mask_set,
                args.comm_rs_fp32,
                args.pf_tbo,
                args.moe_w2_wht64_hilo_keep_set, args.moe_w2_wht64_hilo_keep,
                args.moe_w2_wht64_scope_set, args.moe_w2_wht64_scope));
        const auto rs_f32_pol = g2m::resolve_dsv41_comm_rs_fp32_default({
            W, g2m::dsv41_default_ep_size(W), tp4_dense, args.comm_rs_fp32, args.hcl_fp32,
            /*use_pf_1cat_moe=*/!tp4_dense});
        if (!rs_f32_pol.valid) {
            std::fprintf(stderr, "FATAL: invalid --comm-rs-fp32/--hcl-fp32: %s\n", rs_f32_pol.reason);
            exit_code = 2;
            return false;
        }
        {
            const bool is_nat_arc_pre =
                g2m::resolve_comm_backend_is_native(args.comm_backend, W, g2m::CommAutoModel::Dsv41, args.tp_size) &&
                (g2m::resolve_native_transport_kind(args.comm_backend) == g2m::NativeTransportKind::ScaleUpArc);
            const auto tbo_pol = g2m::resolve_pf_tbo_policy({
                W, tp4_dense, dp8_def.pf_tbo, is_nat_arc_pre ? 2u : 1u, /*bridge_lanes=*/2u});
            if (!tbo_pol.valid) {
                std::fprintf(stderr, "FATAL: invalid --pf-tbo: %s\n", tbo_pol.reason);
                exit_code = 2;
                return false;
            }
        }
        const auto wht_sel = g2m::resolve_moe_w2_wht_cli(dp8_def.moe_w2_wht64, args.moe_w2_wht32);
        if (!wht_sel.valid) {
            std::fprintf(stderr, "FATAL: invalid WHT CLI flags: %s\n", wht_sel.reason);
            exit_code = 2;
            return false;
        }
        const auto wht_fp8 = g2m::validate_wht_cli_fp8_143_compat(wht_sel.rot, dp8_def.moe_fp8_143);
        if (!wht_fp8.valid) {
            std::fprintf(stderr, "FATAL: invalid WHT/--moe-fp8-143 combination: %s\n", wht_fp8.reason);
            exit_code = 2;
            return false;
        }
    }
    if (args.max_slots > 16) {
        if (!args.dspark) {
            std::fprintf(stderr, "FATAL: --max-slots %d (FB96/FB128) requires DSpark speculative decoding\n", args.max_slots);
            exit_code = 2;
            return false;
        }
        if (!args.dfly2_dir.empty()) {
            std::fprintf(stderr, "FATAL: --max-slots %d (FB96/FB128) requires DSpark drafter\n", args.max_slots);
            exit_code = 2;
            return false;
        }
        const bool allow_big_slots = g2m::allow_big_slots_for_server(
            W, main_profile, args.max_slots, args.tp_size, args.dspark, !args.dfly2_dir.empty());
        if (!allow_big_slots) {
            std::fprintf(stderr,
                         "FATAL: --max-slots %d exceeds supported DSpark cap "
                         "(TP4-Dense <= 64, DP4xEP4/DP8xEP8 <= 32)\n",
                         args.max_slots);
            exit_code = 2;
            return false;
        }
    }
    {
        // Host lookup-table (Engram) CLI validation: fail closed before forking any worker.
        const HostTableCliArgs& tc = args.table_cache;
        g2m::ResidencyMode rmode = g2m::ResidencyMode::kAuto;
        if (!g2m::parse_residency_mode(tc.residency, rmode)) {
            std::fprintf(stderr,
                         "FATAL: invalid --engram-residency '%s' (expected auto|off|prewarm|mlock|mlock-strict)\n",
                         tc.residency.c_str());
            exit_code = 2;
            return false;
        }
        std::string io_engine = tc.io_engine;
        for (char& c : io_engine) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (io_engine != "auto" && io_engine != "uring" && io_engine != "pread") {
            std::fprintf(stderr, "FATAL: invalid --engram-io-engine '%s' (expected auto|uring|pread)\n",
                         tc.io_engine.c_str());
            exit_code = 2;
            return false;
        }
        std::string direct_io = tc.direct_io;
        for (char& c : direct_io) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (direct_io != "auto" && direct_io != "on" && direct_io != "off") {
            std::fprintf(stderr, "FATAL: invalid --engram-direct-io '%s' (expected auto|on|off)\n",
                         tc.direct_io.c_str());
            exit_code = 2;
            return false;
        }
        if (tc.io_qd < 0 || tc.io_qd > 256) {
            std::fprintf(stderr, "FATAL: --engram-io-qd %d out of range [0, 256] (0 = auto)\n", tc.io_qd);
            exit_code = 2;
            return false;
        }
        if (!(tc.min_residency >= 0.0 && tc.min_residency <= 1.0)) {
            std::fprintf(stderr, "FATAL: --engram-min-residency %.4f out of range [0, 1]\n", tc.min_residency);
            exit_code = 2;
            return false;
        }
        if (!(tc.cache_gb >= 0.0)) {
            std::fprintf(stderr, "FATAL: --engram-cache-gb %.3f must be >= 0\n", tc.cache_gb);
            exit_code = 2;
            return false;
        }
        if (tc.residency_reserve_gb < 0) {
            std::fprintf(stderr, "FATAL: --engram-residency-reserve-gb %d must be >= 0\n", tc.residency_reserve_gb);
            exit_code = 2;
            return false;
        }
    }
    return true;
}

int run_dsv41_server(ServerArgs& args) {
    if (args.ckpt_dir.empty()) args.ckpt_dir = "/mnt/dsv41/DeepSeek-V4.1-Flash";
    int val_rc = 0;
    if (!validate_dsv41_server_args(args, val_rc)) return val_rc;

    const int W = int(args.modules.size());
    const std::string shm_name = "/g2m_srv_" + std::to_string(::getpid());
    std::string pfx_shm_name = args.prefix_shm_name.empty()
                                   ? ("/g2m_pfx_" + std::to_string(args.port) + "_" + std::to_string(::getpid()))
                                   : args.prefix_shm_name;
    if (!pfx_shm_name.empty() && pfx_shm_name[0] != '/') pfx_shm_name.insert(pfx_shm_name.begin(), '/');
    const std::string pfx_lease_name = PrefixShmPool::lease_shm_name(pfx_shm_name);
    ShmCoord owner(shm_name, W, /*owner=*/true);
    struct PfxShmUnlinkGuard {
        std::string name, lease_name;
        ~PfxShmUnlinkGuard() {
            if (!name.empty()) ::shm_unlink(name.c_str());
            if (!lease_name.empty()) ::shm_unlink(lease_name.c_str());
        }
    } pfx_shm_guard{pfx_shm_name, pfx_lease_name};

    void* rpc_mem = ::mmap(nullptr, sizeof(ServerRpcBoard), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (rpc_mem == MAP_FAILED) {
        std::perror("mmap rpc");
        return 1;
    }
    auto* rpc = new (rpc_mem) ServerRpcBoard();

    // Stage 1 (PR #3): Single parent-owned HostTableResidency (POSIX mlock is NOT inherited across fork,
    // so 4/8 workers share 1 locked Page Cache copy with 0 extra VMAs and 0x RAM duplication!).
    auto publish_residency = [&](const g2m::HostTableResidencyStats& st) {
        auto store_d = [](std::atomic<uint64_t>& a, double d) {
            uint64_t bits = 0;
            std::memcpy(&bits, &d, sizeof(bits));
            a.store(bits, std::memory_order_relaxed);
        };
        rpc->telemetry.engram_total_bytes.store(st.total_bytes, std::memory_order_relaxed);
        rpc->telemetry.engram_locked_bytes.store(st.locked_bytes, std::memory_order_relaxed);
        rpc->telemetry.engram_reused_locked_bytes.store(st.reused_locked_bytes, std::memory_order_relaxed);
        rpc->telemetry.engram_prewarmed_bytes.store(st.prewarmed_bytes, std::memory_order_relaxed);
        rpc->telemetry.engram_rewarm_count.store(st.rewarm_count, std::memory_order_relaxed);
        rpc->telemetry.engram_mlock_failures.store(st.mlock_failures, std::memory_order_relaxed);
        store_d(rpc->telemetry.engram_resident_ratio_bits, st.resident_ratio);
        store_d(rpc->telemetry.engram_l1_ratio_bits, st.extent_ratio[0]);
        store_d(rpc->telemetry.engram_l14_ratio_bits, st.extent_ratio[1]);
        store_d(rpc->telemetry.engram_prewarm_sec_bits, st.prewarm_seconds);
        rpc->telemetry.engram_keeper_detected.store(st.keeper_detected ? 1u : 0u, std::memory_order_relaxed);
        rpc->telemetry.engram_active_residency_mode.store(uint32_t(st.active_mode), std::memory_order_relaxed);
        rpc->telemetry.engram_other_claim_bytes.store(st.other_claim_bytes, std::memory_order_relaxed);
        rpc->telemetry.engram_headroom_insufficient.store(st.headroom_insufficient ? uint8_t(1) : uint8_t(0),
                                                          std::memory_order_relaxed);
        rpc->telemetry.engram_residency_ready.store(1u, std::memory_order_release);
    };

    const HostTableCliArgs& tc = args.table_cache;
    g2m::ResidencyMode engram_rmode = g2m::ResidencyMode::kAuto;
    (void)g2m::parse_residency_mode(tc.residency, engram_rmode);

    std::unique_ptr<g2m::HostTableResidency> engram_residency;
    std::thread residency_stop_thr;
    std::atomic<bool> residency_stopping{false};
    struct ResidencyStopJoinGuard {
        std::thread& thr;
        ~ResidencyStopJoinGuard() {
            if (thr.joinable()) thr.join();
        }
    } residency_stop_guard{residency_stop_thr};
    std::vector<g2m::HostTableExtent> engram_exts;
    std::string engram_rerr;
    if (engram_rmode != g2m::ResidencyMode::kOff || tc.cache_gb > 0.0) {
        auto pread_all_fn = [](int fd, void* dst, size_t n, uint64_t off) -> bool {
            auto* p = static_cast<uint8_t*>(dst);
            size_t got = 0;
            while (got < n) {
                const ssize_t r = ::pread(fd, p + got, n - got, off_t(off + got));
                if (r < 0) { if (errno == EINTR) continue; return false; }
                if (r == 0) return false;
                got += size_t(r);
            }
            return true;
        };
        if (!tc.pack_path.empty()) {
            const int fd = ::open(tc.pack_path.c_str(), O_RDONLY);
            if (fd < 0) {
                engram_rerr = "cannot open --engram-pack " + tc.pack_path + ": " + std::strerror(errno);
            } else {
                uint8_t hdr[4096]{};
                if (!pread_all_fn(fd, hdr, sizeof(hdr), 0) || std::memcmp(hdr, "G2EP0001", 8) != 0) {
                    engram_rerr = "invalid G2EP0001 header in " + tc.pack_path;
                } else {
                    uint32_t lids[2]{};
                    uint64_t soffs[2]{}, sbytes[2]{};
                    std::memcpy(lids, hdr + 24, 8);
                    std::memcpy(soffs, hdr + 48, 16);
                    std::memcpy(sbytes, hdr + 64, 16);
                    for (int i = 0; i < 2; ++i) {
                        engram_exts.push_back(g2m::HostTableExtent{tc.pack_path, soffs[i], sbytes[i], "l" + std::to_string(lids[i])});
                    }
                }
                ::close(fd);
            }
        } else {
            uint32_t lids[2] = {1, 14};
            {
                const int mfd = ::open(args.engram_meta.c_str(), O_RDONLY);
                if (mfd >= 0) {
                    char magic[8]{};
                    uint32_t hdr[6]{};
                    uint32_t mlids[2]{};
                    if (pread_all_fn(mfd, magic, 8, 0) && std::memcmp(magic, "G2EM0001", 8) == 0 &&
                        pread_all_fn(mfd, hdr, sizeof(hdr), 8) && pread_all_fn(mfd, mlids, sizeof(mlids), 32)) {
                        lids[0] = mlids[0];
                        lids[1] = mlids[1];
                    }
                    ::close(mfd);
                }
            }
            std::ifstream idx_f(args.ckpt_dir + "/model.safetensors.index.json");
            if (!idx_f) {
                engram_rerr = "cannot open model.safetensors.index.json in " + args.ckpt_dir;
            } else {
                try {
                    nlohmann::json idx_j;
                    idx_f >> idx_j;
                    const auto& wm = idx_j.at("weight_map");
                    for (int i = 0; i < 2; ++i) {
                        const std::string wkey = "layers." + std::to_string(lids[i]) + ".engram.embed.weight";
                        const std::string skey = "layers." + std::to_string(lids[i]) + ".engram.embed.scale";
                        const std::string sh_path = args.ckpt_dir + "/" + wm.at(wkey).get<std::string>();
                        const int sfd = ::open(sh_path.c_str(), O_RDONLY);
                        if (sfd < 0) { engram_rerr = "cannot open " + sh_path; break; }
                        uint64_t hlen = 0;
                        if (!pread_all_fn(sfd, &hlen, 8, 0) || hlen == 0 || hlen > (64ull << 20)) {
                            ::close(sfd); engram_rerr = "bad safetensors header len in " + sh_path; break;
                        }
                        std::string hstr(size_t(hlen), '\0');
                        if (!pread_all_fn(sfd, hstr.data(), size_t(hlen), 8)) {
                            ::close(sfd); engram_rerr = "short read safetensors header in " + sh_path; break;
                        }
                        ::close(sfd);
                        const auto j = nlohmann::json::parse(hstr);
                        const uint64_t base = 8 + hlen;
                        const uint64_t w0 = base + j.at(wkey).at("data_offsets").at(0).get<uint64_t>();
                        const uint64_t w1 = base + j.at(wkey).at("data_offsets").at(1).get<uint64_t>();
                        const uint64_t s0 = base + j.at(skey).at("data_offsets").at(0).get<uint64_t>();
                        const uint64_t s1 = base + j.at(skey).at("data_offsets").at(1).get<uint64_t>();
                        const uint64_t lo = std::min(w0, s0);
                        const uint64_t hi = std::max(w1, s1);
                        engram_exts.push_back(g2m::HostTableExtent{sh_path, lo, hi - lo, "l" + std::to_string(lids[i])});
                    }
                } catch (const std::exception& e) {
                    engram_rerr = e.what();
                }
            }
        }
    }

    // P0-3: Compute tier plan for Scenario B (whole-table promotion when budget covers L1 + min L14 cache).
    g2m::EngramTierPlan tier_plan{};
    if (tc.cache_gb > 0.0) {
        const uint64_t total_b = uint64_t(tc.cache_gb * double(1ull << 30));
        if (engram_exts.size() == 2) {
            tier_plan = g2m::plan_engram_tiers(total_b, engram_exts[0].length, engram_exts[1].length, true);
        } else {
            tier_plan = g2m::plan_engram_tiers(total_b, 0, 0, false);
        }
    }

    const int64_t pfx_req_mb_pre = !args.dfly2_dir.empty()
        ? 0
        : std::max<int64_t>(0, (args.prefix_cache_mb >= 0)
                                   ? args.prefix_cache_mb
                                   : server_env_int64("G2M_PREFIX_CACHE_MB", 32768));
    uint64_t est_pfx_bytes_pre = (pfx_req_mb_pre > 0) ? (uint64_t(pfx_req_mb_pre) << 20) : 0ull;
    {
        const uint64_t shm_avail = PrefixShmPool::query_shm_avail_bytes();
        if (shm_avail > 0) {
            const uint64_t shm_cap = shm_avail / 3ull;
            if (est_pfx_bytes_pre > shm_cap) est_pfx_bytes_pre = shm_cap;
        }
    }

    if (engram_rmode != g2m::ResidencyMode::kOff) {
        std::vector<g2m::HostTableExtent> res_exts;
        if (tc.cache_gb <= 0.0) {
            res_exts = engram_exts;
        } else if (engram_exts.size() == 2) {
            for (int i = 0; i < 2; ++i) {
                if (tier_plan.promote[i]) res_exts.push_back(engram_exts[i]);
            }
        }
        if (engram_rerr.empty() && !res_exts.empty()) {
            // Issue #5 P1-5: Account host RAM claimed by sibling subsystems (the /dev/shm prefix radix
            // pool + the per-rank HostKvOffloadStore fixed staging + Scenario B TinyLFU cache) so
            // kAuto/kMlock never over-commit RAM.
            const uint64_t est_pfx_bytes = est_pfx_bytes_pre;
            const uint64_t est_host_kv_bytes = uint64_t(std::max(1, W)) * (24ull << 20);
            uint64_t est_engram_cache_bytes = 0ull;
            if (tc.cache_gb > 0.0) {
                for (int i = 0; i < 2; ++i) {
                    if (!tier_plan.promote[i]) est_engram_cache_bytes += tier_plan.cache_budget[i];
                }
            }
            const uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();
            auto sat_add = [&](uint64_t a, uint64_t b) { return (a > kMaxU64 - b) ? kMaxU64 : (a + b); };
            const uint64_t other_claim_bytes =
                sat_add(sat_add(est_pfx_bytes, est_host_kv_bytes), est_engram_cache_bytes);
            g2m::HostTableResidencyConfig rcfg{};
            rcfg.mode = engram_rmode;
            rcfg.reserve_bytes = uint64_t(std::max(0, tc.residency_reserve_gb)) << 30;
            rcfg.min_residency = tc.min_residency;
            rcfg.other_claim_bytes = other_claim_bytes;
            rcfg.start_watchdog_on_start = false;
            std::printf("[g2m_server] engram residency budget: other_claim=%.1f GiB (prefix_cache=%.1f GiB + host_kv=%.2f GiB + engram_cache=%.1f GiB), reserve=%d GiB\n",
                        double(other_claim_bytes) / double(1ull << 30),
                        double(est_pfx_bytes) / double(1ull << 30),
                        double(est_host_kv_bytes) / double(1ull << 30),
                        double(est_engram_cache_bytes) / double(1ull << 30),
                        tc.residency_reserve_gb);
            std::fflush(stdout);
            engram_residency = std::make_unique<g2m::HostTableResidency>();
            const auto t_res0 = std::chrono::steady_clock::now();
            if (!engram_residency->start(res_exts, rcfg, &engram_rerr)) {
                if (engram_rmode == g2m::ResidencyMode::kMlockStrict) {
                    std::fprintf(stderr, "FATAL [engram-residency]: %s\n", engram_rerr.c_str());
                    ::munmap(rpc_mem, sizeof(ServerRpcBoard));
                    return 1;
                }
                std::fprintf(stderr, "[engram-residency] WARNING: %s (continuing without lock protection)\n", engram_rerr.c_str());
                engram_residency.reset();
            } else {
                const auto st = engram_residency->stats();
                publish_residency(st);
                const double res_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_res0).count();
                std::printf("[engram-residency] mode=%s extents=%zu total=%.2fGiB locked=%.2fGiB reused=%.2fGiB resident=%.4f keeper=%d prewarm=%.2fs init=%.1fms\n",
                            g2m::residency_mode_name(st.active_mode),
                            res_exts.size(),
                            double(st.total_bytes) / double(1ull << 30),
                            double(st.locked_bytes) / double(1ull << 30),
                            double(st.reused_locked_bytes) / double(1ull << 30),
                            st.resident_ratio, int(st.keeper_detected), st.prewarm_seconds, res_ms);
                std::fflush(stdout);
                if (st.headroom_insufficient) {
                    std::fprintf(stderr,
                                 "[engram-residency] WARNING: insufficient host RAM headroom for reserve=%d GiB + other_claim=%.1f GiB "
                                 "(prefix_cache=%.1f GiB + host_kv=%.2f GiB); runtime page-cache eviction will stall Engram lookups. "
                                 "Mitigate with --engram-cache-gb <N> (NVMe tiered cache) or lower --prefix-cache-mb <M>\n",
                                 tc.residency_reserve_gb,
                                 double(other_claim_bytes) / double(1ull << 30),
                                 double(est_pfx_bytes) / double(1ull << 30),
                                 double(est_host_kv_bytes) / double(1ull << 30));
                    std::fflush(stderr);
                }
            }
        } else if (!engram_rerr.empty() && tc.cache_gb <= 0.0) {
            if (engram_rmode == g2m::ResidencyMode::kMlockStrict) {
                std::fprintf(stderr, "FATAL [engram-residency]: %s\n", engram_rerr.c_str());
                ::munmap(rpc_mem, sizeof(ServerRpcBoard));
                return 1;
            }
            std::fprintf(stderr, "[engram-residency] WARNING: %s\n", engram_rerr.c_str());
        }
    }

    // Stage 2B: Pre-fork MAP_SHARED TinyLfuRowCache for non-promoted Scenario B shards.
    TinyLfuRowCache shared_engram_caches[2];
    struct SharedEngramCacheGuard {
        TinyLfuRowCache* c;
        ~SharedEngramCacheGuard() {
            c[0].destroy();
            c[1].destroy();
        }
    } shared_ec_guard{shared_engram_caches};
    TinyLfuRowCache* shared_ec_ptrs[2] = {nullptr, nullptr};
    if (tc.cache_gb > 0.0 && tc.cache_share) {
        bool ok = true;
        uint64_t total_alloc = 0;
        for (int i = 0; i < 2; ++i) {
            if (tier_plan.promote[i] || tier_plan.cache_budget[i] == 0) continue;
            if (!shared_engram_caches[i].init(tier_plan.cache_budget[i], g2m::kG2epRowBytes,
                                              /*process_shared=*/true, /*fill_empty_slots=*/true)) {
                ok = false;
                break;
            }
            shared_ec_ptrs[i] = &shared_engram_caches[i];
            total_alloc += shared_engram_caches[i].total_bytes();
        }
        if (ok) {
            if (shared_ec_ptrs[0] || shared_ec_ptrs[1]) {
                std::printf("[engram-cache] MAP_SHARED TinyLFU ready: %.2f GiB total (%llu + %llu slots, promoted=[%d,%d], 264B packed)\n",
                            double(total_alloc) / double(1ull << 30),
                            static_cast<unsigned long long>(shared_ec_ptrs[0] ? shared_ec_ptrs[0]->total_slots() : 0ull),
                            static_cast<unsigned long long>(shared_ec_ptrs[1] ? shared_ec_ptrs[1]->total_slots() : 0ull),
                            int(tier_plan.promote[0]), int(tier_plan.promote[1]));
            }
        } else {
            std::fprintf(stderr, "FATAL: failed to allocate MAP_SHARED TinyLfuRowCache (%.2f GiB)\n", tc.cache_gb);
            if (engram_residency) engram_residency->stop();
            ::munmap(rpc_mem, sizeof(ServerRpcBoard));
            return 1;
        }
    }

    // Dynamically cap per-rank HostKvOffloadStore private slab budget from post-residency available
    // host RAM so high-concurrency offload cannot OOM 256-384 GiB hosts while preserving Scenario A mlock.
    {
        const uint64_t avail_post = g2m::HostTableResidency::query_available_ram_bytes();
        if (avail_post > 0) {
            const uint64_t safety_reserve = std::min<uint64_t>(
                16ull << 30, uint64_t(std::max(0, tc.residency_reserve_gb)) << 30);
            const uint64_t reserved = est_pfx_bytes_pre + safety_reserve;
            const uint64_t rem = (avail_post > reserved) ? (avail_post - reserved) : 0ull;
            const uint64_t per_rank_raw = (rem * 4ull / 5ull) / uint64_t(std::max(1, W));
            const uint64_t dyn_cap = std::clamp<uint64_t>(
                per_rank_raw, 256ull << 20, g2m::HostKvChunkStorage::kDefaultPrivateBudgetBytes);
            rpc->arena.host_kv_private_budget_bytes = dyn_cap;
        }
    }

    std::unique_ptr<Tokenizer> shared_tok;
    std::unique_ptr<GuidedVocabIndex> guided_vocab;
    if (args.guided_decoding) {
        try {
            shared_tok = std::make_unique<Tokenizer>(args.ckpt_dir + "/tokenizer.json");
            guided_vocab = std::make_unique<GuidedVocabIndex>(*shared_tok);
            std::printf("[guided] CoW-shared VocabIndex ready: vocab=%zu, mem=%.2f MiB (+0 B HBM)\n",
                        guided_vocab->vocab_size(), double(guided_vocab->memory_bytes()) / 1048576.0);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[guided] WARNING: failed to build VocabIndex (%s), disabling\n", e.what());
            shared_tok.reset();
            guided_vocab.reset();
        }
    }

    SupervisorHooks hooks;
    hooks.log_prefix = "[g2m_server]";
    hooks.escalate_ratio = 0.75;
    hooks.on_after_fork = [&]() {
        if (engram_residency) engram_residency->start_watchdog();
    };
    hooks.run_child = [&](int r) -> int {
        try {
            return run_dsv41_worker(args, r, W, args.modules[size_t(r)], shm_name, pfx_shm_name, rpc,
                                    shared_tok.get(), guided_vocab.get(), shared_ec_ptrs);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "FATAL [rank %d mod %d]: %s\n", r, args.modules[size_t(r)], e.what());
            owner.signal_error();
            rpc->telemetry.shutdown_requested.store(1u, std::memory_order_release);
            if (r == 0) {
                rpc->ctrl.reset_for(g2m::StepFrameKind::Quit,
                                    rpc->seq.load(std::memory_order_relaxed) + 1u);
                rpc->seq.fetch_add(1, std::memory_order_release);
            }
            return 1;
        }
    };
    hooks.on_signal = [&](int sig, bool rank0_alive) {
        std::printf("[g2m_server] master caught signal %d: initiating graceful /dev/accel teardown (timeout=%ds)...\n",
                    sig, args.shutdown_timeout_sec);
        std::fflush(stdout);
        if (!rank0_alive && rpc->telemetry.shutdown_requested.load(std::memory_order_acquire) == 0) {
            rpc->telemetry.shutdown_requested.store(1u, std::memory_order_release);
            rpc->ctrl.reset_for(g2m::StepFrameKind::Quit, rpc->seq.load(std::memory_order_relaxed) + 1u);
            rpc->seq.fetch_add(1, std::memory_order_release);
        }
        if (engram_residency && !residency_stopping.exchange(true, std::memory_order_acq_rel)) {
            residency_stop_thr = std::thread([&]() { engram_residency->stop(); });
        }
    };
    hooks.on_child_exit = [&](int r, int rc, bool any_alive, bool& started) {
        if (r == 0 && any_alive && rpc->telemetry.shutdown_requested.load(std::memory_order_acquire) == 0) {
            started = true;
            owner.signal_error();
            rpc->telemetry.shutdown_requested.store(1u, std::memory_order_release);
            rpc->ctrl.reset_for(g2m::StepFrameKind::Quit, rpc->seq.load(std::memory_order_relaxed) + 1u);
            rpc->seq.fetch_add(1, std::memory_order_release);
        } else if (r > 0 && rc != 0 && !started && any_alive) {
            started = true;
            owner.signal_error();
            rpc->telemetry.shutdown_requested.store(1u, std::memory_order_release);
        }
    };
    hooks.on_escalate_sigterm = [&](int r, bool rank0_alive) -> bool {
        const uint32_t sd_req = rpc->telemetry.shutdown_requested.load(std::memory_order_acquire);
        const uint32_t acked = rpc->telemetry.quit_acked_mask.load(std::memory_order_acquire);
        if (!rank0_alive && sd_req == 0) {
            rpc->telemetry.shutdown_requested.store(1u, std::memory_order_release);
            rpc->ctrl.reset_for(g2m::StepFrameKind::Quit, rpc->seq.load(std::memory_order_relaxed) + 1u);
            rpc->seq.fetch_add(1, std::memory_order_release);
        }
        if (r == 0) return sd_req == 0;
        return (acked & (1u << uint32_t(r))) == 0u;
    };
    auto last_res_pub = std::chrono::steady_clock::now();
    hooks.on_tick = [&]() {
        if (!engram_residency || residency_stopping.load(std::memory_order_acquire)) return;
        const auto now = std::chrono::steady_clock::now();
        if (now - last_res_pub >= std::chrono::seconds(5)) {
            last_res_pub = now;
            publish_residency(engram_residency->stats());
        }
    };
    hooks.on_done = [&](double teardown_ms, bool forced_sigkill, int worst_rc) {
        if (residency_stop_thr.joinable()) residency_stop_thr.join();
        if (!residency_stopping.load(std::memory_order_acquire) && engram_residency) {
            engram_residency->stop();
        }
        engram_residency.reset();
        if (!forced_sigkill && worst_rc == 0) {
            std::printf("[g2m_server] graceful teardown complete in %.1f ms (all %d ranks released /dev/accel cleanly)\n",
                        teardown_ms, W);
            std::fflush(stdout);
        }
    };

    const int rc = run_multi_rank_supervisor(W, args.shutdown_timeout_sec, hooks);
    if (residency_stop_thr.joinable()) residency_stop_thr.join();
    if (!residency_stopping.load(std::memory_order_acquire) && engram_residency) {
        engram_residency->stop();
    }
    engram_residency.reset();
    ::munmap(rpc_mem, sizeof(ServerRpcBoard));
    return rc;
}

}  // namespace srv_detail
}  // namespace g2m
