// g2m_server: Native C++20 Multi-Card (8-card DP2xTP4 / DP8xEP8 / 4-card TP4xEP4) Continuous-Batching
// OpenAI HTTP Server for DeepSeek-V4.1-Flash on Intel Gaudi2 (Direct-SCAL MME + TPC + Tier-2 HCCL).
//
// Modular layout (L6 decomposition):
//   - apps/g2m_server.cpp        : Worker lifecycle, SHM/RPC bootstrap, async-signal-safe /dev/accel graceful teardown
//   - apps/g2m_server_cli.cpp    : CLI flag parsing, chat/VL template wrappers, per-rank telemetry publish
//   - apps/g2m_server_routes.cpp : OpenAI HTTP routes + L6 /health & /metrics (HBM breakdown, ITL quantiles, RoCE NIC)
//   - apps/g2m_server_sched.cpp  : Continuous-batching scheduler loop, async token delivery + rolling ITL capture
//   - apps/g2m_server_rpc.cpp    : Collective multi-rank RPC execution, stochastic verification, Guided FSM hooks
#include "g2m_server_state.hpp"
#include "g2m/host_table_residency.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <memory>
#include <poll.h>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace g2m;

namespace {

using namespace g2m::srv_detail;

// Async-signal-safe self-pipe notification (POSIX write(2) on non-blocking pipe).
int g_rank0_sig_pipe[2] = {-1, -1};
volatile sig_atomic_t g_rank0_sig_num = 0;

void handle_rank0_sig(int sig) {
    g_rank0_sig_num = sig;
    if (g_rank0_sig_pipe[1] >= 0) {
        const char b = 1;
        const ssize_t ignored = ::write(g_rank0_sig_pipe[1], &b, 1);
        (void)ignored;
    }
}

volatile sig_atomic_t g_worker_sig_num = 0;
void handle_worker_sig(int sig) {
    g_worker_sig_num = sig;
}

volatile sig_atomic_t g_parent_sig_num = 0;
volatile sig_atomic_t g_parent_sig_count = 0;
void handle_parent_sig(int sig) {
    g_parent_sig_num = sig;
    g_parent_sig_count = g_parent_sig_count + 1;
}

void install_signal_handler(int sig, void (*handler)(int), int flags = 0) {
    struct sigaction sa{};
    sa.sa_handler = handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = flags;
    ::sigaction(sig, &sa, nullptr);
}

int run_worker(const ServerArgs& args, int rank, int world_size, int module_id,
               const std::string& shm_name, const std::string& pfx_shm_name, ServerRpcBoard* rpc,
               const Tokenizer* shared_tok, const GuidedVocabIndex* guided_vocab,
               TinyLfuRowCache* shared_ec0, TinyLfuRowCache* shared_ec1) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    // Catch SIGINT/SIGTERM early on worker ranks (SA_RESTART so Synapse ioctl teardown is never EINTR'd!).
    if (rank > 0) {
        g_worker_sig_num = 0;
        install_signal_handler(SIGINT, handle_worker_sig, SA_RESTART);
        install_signal_handler(SIGTERM, handle_worker_sig, SA_RESTART);
    }

    if (!DirectRuntime::ensure_scal_config(args.scal_cfg)) {
        throw std::runtime_error("scal-g2m.json not found");
    }

    ShmCoord coord(shm_name, world_size, /*owner=*/false);
    Device dev(module_id);
    Stream syn_st(dev);
    run_direct_anchor(dev, syn_st);

    std::string serving_profile = !args.profile.empty() ? args.profile : server_env_str("G2M_SERVING_PROFILE", "interactive");
    for (char& c : serving_profile) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (serving_profile != "interactive" && serving_profile != "throughput") {
        throw std::invalid_argument("invalid serving profile '" + serving_profile + "' (expected interactive or throughput)");
    }
    const bool throughput_profile = (serving_profile == "throughput");
    const bool allow_dp2_tp4 = (world_size == 8) && !throughput_profile && args.dfly2_dir.empty();
    const int req_tp_size = (world_size == 4) ? 4 : (allow_dp2_tp4 ? 4 : 1);

    DirectRuntime rt(dev);
    std::unique_ptr<EpCommunicator> comm, tp_comm, dp_comm;
    if (world_size > 1) {
        comm = std::make_unique<EpCommunicator>(dev, coord, rank, world_size, /*requested_tier=*/2);
    }
    coord.barrier();
    if (world_size == 8 && req_tp_size == 4) {
        tp_comm = std::make_unique<EpCommunicator>(
            dev, coord, rank % 4, 4, /*requested_tier=*/2, /*group_id=*/rank / 4);
        coord.barrier();
        dp_comm = std::make_unique<EpCommunicator>(
            dev, coord, rank / 4, 2, /*requested_tier=*/2, /*group_id=*/rank % 4);
        coord.barrier();
    }

    const int slots_per_rank = std::clamp(args.max_slots, 1, kMaxSlotsPerRank);
    const int dummy_slot = slots_per_rank;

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
    cfg.engram_shared_caches[0] = shared_ec0;
    cfg.engram_shared_caches[1] = shared_ec1;
    cfg.mme_desc_dir = args.mme_desc_dir;
    cfg.tpc_obj_dir = args.tpc_obj_dir;
    cfg.world_size = world_size;
    cfg.rank = rank;
    cfg.tp_size = req_tp_size;
    cfg.max_seq_len = args.max_seq_len;
    cfg.max_prefill_tokens = args.max_prefill;
    cfg.max_slots = slots_per_rank + 1;
    cfg.enable_dspark = args.dspark;
    cfg.dfly2_dir = args.dspark ? args.dfly2_dir : std::string{};
    cfg.dfly2_top_k = args.dfly2_topk;
    cfg.kv_trace_path = args.kv_trace_path;
    cfg.host_kv_hbm_rows = args.host_kv_hbm_rows;
    cfg.kv_paged = args.kv_paged;
    cfg.fb128_force_f2 = args.fb128_force_f2;
    cfg.hcl_fp32 = args.hcl_fp32;
    cfg.ep8_dyn_replicas = args.ep8_dyn_replicas;
    if (!args.bias_vl_path.empty()) {
        cfg.bias_vl_path = args.bias_vl_path;
    } else if (!args.vision_endpoint.empty()) {
        constexpr const char* kDefaultBiasVl = "/dev/shm/g2m/vision/bias_vl.bin";
        if (::access(kDefaultBiasVl, R_OK) == 0) cfg.bias_vl_path = kDefaultBiasVl;
    }

    Dsv41Engine engine(cfg, dev, syn_st, rt, comm.get(), tp_comm.get(), dp_comm.get());
    Dsv41ModelBackend backend(engine, rank, world_size, slots_per_rank);
    const bool use_dspark = args.dspark && engine.dspark_enabled();
    g2m::DynKMode smart_dyn_k_mode = g2m::DynKMode::Auto;
    (void)g2m::parse_dyn_k_mode(args.smart_dyn_k_mode, smart_dyn_k_mode);
    if (use_dspark && smart_dyn_k_mode == g2m::DynKMode::Auto) {
        engine.set_smart_dyn_k_conf(true);
    }
    if (slots_per_rank > 16 && (!use_dspark || !engine.tp4_dense_enabled() || engine.dfly2_enabled())) {
        throw std::invalid_argument(
            "g2m_server: --max-slots > 16 (FB96/FB128) requires TP4-Dense DSpark engine (no --no-dspark / --drafter dfly2 / DP8)");
    }
    const int gen_seq_cap = std::min<int>(int(kMaxRpcTokens), std::max(args.max_seq_len, engine.kv_max_pos()));
    const int seq_guard_cfg = use_dspark ? 8 : 1;

    if (use_dspark) {
        engine.prepare_dspark_c1();
        if (throughput_profile) {
            if (slots_per_rank >= 16) engine.prepare_dspark_dp(16);
            else if (slots_per_rank >= 2) engine.prepare_dspark_dp(2);
        } else {
            if (engine.is_dp2_tp4()) {
                engine.prepare_dspark_dp(1);
                engine.ensure_dspark_dp_ctx(1, 3);
            }
            if (slots_per_rank >= 2) {
                engine.prepare_dspark_dp(2);
                if (engine.tp4_dense_enabled() && (engine.host_kv_offload_enabled() || engine.is_dp2_tp4())) {
                    engine.ensure_dspark_dp_ctx(2, 3);
                }
                if (engine.is_dp2_tp4() && slots_per_rank >= 4) {
                    engine.prepare_dspark_dp(4);
                    engine.ensure_dspark_dp_ctx(4, 3);
                }
            }
        }
    } else {
        engine.prepare_dp_bucket(1);
        if (throughput_profile && slots_per_rank >= 16) {
            engine.prepare_dp_bucket(16);
        } else if (slots_per_rank >= 2) {
            engine.prepare_dp_bucket(2);
        }
    }

    constexpr bool pfx_shm_share_en = true;
    const int64_t pfx_req_mb = engine.dfly2_enabled()
        ? 0
        : std::max<int64_t>(0, (args.prefix_cache_mb >= 0) ? args.prefix_cache_mb
                                                           : server_env_int64("G2M_PREFIX_CACHE_MB", 32768));
    const std::string pfx_disk_dir = !args.prefix_disk_dir.empty()
        ? args.prefix_disk_dir
        : server_env_str("G2M_PREFIX_DISK_DIR", "");

    PrefixShmPool pfx_pool;
    uint64_t pfx_eff_budget_bytes = 0;
    PrefixShmPool::Config pfx_pool_cfg{};
    if (rank == 0 && pfx_req_mb > 0) {
        const PrefixKvLayout layout = engine.prefix_kv_layout();
        pfx_pool_cfg = PrefixShmPool::plan_pool(layout, uint64_t(pfx_req_mb) << 20,
                                                pfx_shm_share_en, pfx_shm_name, pfx_eff_budget_bytes);
        if (pfx_eff_budget_bytes > 0) {
            pfx_pool.create_owner(pfx_pool_cfg);
            rpc->pfx_pool_enabled = 1;
            rpc->pfx_pool_shm_share = pfx_pool_cfg.shm_share ? 1 : 0;
            rpc->pfx_pool_block_stride = pfx_pool_cfg.block_stride;
            rpc->pfx_pool_ckpt_stride = pfx_pool_cfg.ckpt_stride;
            rpc->pfx_pool_max_blocks = pfx_pool_cfg.max_blocks;
            rpc->pfx_pool_max_ckpts = pfx_pool_cfg.max_ckpts;
            rpc->pfx_pool_block_data_off = pfx_pool_cfg.block_data_off;
            rpc->pfx_pool_ckpt_data_off = pfx_pool_cfg.ckpt_data_off;
            rpc->pfx_pool_total_bytes = pfx_pool_cfg.total_bytes;
            if ((pfx_eff_budget_bytes >> 20) < uint64_t(pfx_req_mb)) {
                std::printf("[prefix_radix] Auto-capped G2M_PREFIX_CACHE_MB %lld -> %llu MiB (<= shm_avail/3)\n",
                            static_cast<long long>(pfx_req_mb),
                            static_cast<unsigned long long>(pfx_eff_budget_bytes >> 20));
            }
        }
    }
    coord.barrier();
    if (rank > 0 && rpc->pfx_pool_enabled) {
        PrefixShmPool::Config wcfg;
        wcfg.shm_name = pfx_shm_name;
        wcfg.shm_share = (rpc->pfx_pool_shm_share != 0);
        wcfg.block_stride = rpc->pfx_pool_block_stride;
        wcfg.ckpt_stride = rpc->pfx_pool_ckpt_stride;
        wcfg.max_blocks = rpc->pfx_pool_max_blocks;
        wcfg.max_ckpts = rpc->pfx_pool_max_ckpts;
        wcfg.block_data_off = rpc->pfx_pool_block_data_off;
        wcfg.ckpt_data_off = rpc->pfx_pool_ckpt_data_off;
        wcfg.total_bytes = rpc->pfx_pool_total_bytes;
        pfx_pool.attach_worker(wcfg);
    }
    if (pfx_req_mb > 0) {
        engine.warm_prefix_stage_bufs();
    }
    publish_rank_telemetry(engine, rank, rpc);
    coord.barrier();

    std::vector<float> logits_tmp;
    SlotHistory slot_hist[kMaxSlotsPerRank];
    LocalPrefixStore pfx_store;
    GuidedRuntimeCtx guided_ctx;
    guided_ctx.vocab = guided_vocab;
    guided_ctx.enabled = args.guided_decoding && (guided_vocab != nullptr) && guided_vocab->ready();

    if (rank > 0) {
        constexpr int rpc_spin_us = 2000;
        uint64_t seen = 0;
        for (;;) {
            if (rpc->seq.load(std::memory_order_acquire) == seen) {
                if (rpc_spin_us > 0) {
                    const auto t_spin = std::chrono::steady_clock::now();
                    while (rpc->seq.load(std::memory_order_acquire) == seen) {
                        if (rpc->shutdown_requested.load(std::memory_order_acquire) != 0) break;
                        for (int k = 0; k < 64; ++k) {
#if defined(__x86_64__) || defined(__i386__)
                            __builtin_ia32_pause();
#endif
                        }
                        const auto el_us = std::chrono::duration_cast<std::chrono::microseconds>(
                            std::chrono::steady_clock::now() - t_spin).count();
                        if (el_us >= rpc_spin_us) break;
                    }
                }
                while (rpc->seq.load(std::memory_order_acquire) == seen) {
                    if (rpc->shutdown_requested.load(std::memory_order_acquire) != 0 && rpc->cmd == CMD_QUIT) {
                        break;
                    }
                    if (g_worker_sig_num != 0 && ::getppid() == 1) {
                        break;  // Orphaned after unexpected parent death; unwind cleanly to release /dev/accel
                    }
                    usleep(20);
                }
            }
            const uint64_t cur_seq = rpc->seq.load(std::memory_order_acquire);
            if (cur_seq == seen) {
                if (rpc->cmd == CMD_QUIT || (g_worker_sig_num != 0 && ::getppid() == 1)) break;
                continue;
            }
            seen = cur_seq;
            if (rpc->cmd == CMD_QUIT) break;
            execute_rpc_command(engine, coord, rank, rpc, logits_tmp, slot_hist, pfx_store, pfx_pool, slots_per_rank, &guided_ctx);
            coord.barrier();
        }
        rpc->quit_acked_mask.fetch_or(1u << uint32_t(rank), std::memory_order_release);
        guided_ctx.stop_prefetcher();
        backend.shutdown();
        return 0;  // Normal stack unwinding runs ~Dsv41Engine -> ~EpCommunicator -> ~DirectRuntime -> ~Device (/dev/accel)
    }

    // ---- Rank 0: Tokenizer + Continuous-Batching Scheduler + OpenAI HTTP Server ----
    std::unique_ptr<Tokenizer> owned_tok;
    if (!shared_tok) {
        owned_tok = std::make_unique<Tokenizer>(args.ckpt_dir + "/tokenizer.json");
        shared_tok = owned_tok.get();
    }
    const Tokenizer& tok = *shared_tok;

    PrefixDiskStore pfx_disk;
    PrefixRadixDir radix_dir;
    if (pfx_eff_budget_bytes > 0) {
        const PrefixKvLayout pfx_layout = engine.prefix_kv_layout();
        if (!pfx_disk_dir.empty()) {
            PrefixDiskStore::Config dcfg;
            dcfg.dir = pfx_disk_dir;
            dcfg.max_disk_bytes = (args.prefix_disk_max_mb > 0) ? (uint64_t(args.prefix_disk_max_mb) << 20) : 0ull;
            dcfg.async_writes = args.prefix_disk_async;
            dcfg.io_threads = uint32_t(std::clamp(args.prefix_disk_io_threads, 1, 16));
            dcfg.model_fingerprint = pfx_layout.model_fingerprint;
            if (!args.prefix_disk_fp_salt.empty()) {
                dcfg.model_fingerprint.h1 ^= PrefixHash128::checksum64(args.prefix_disk_fp_salt.data(),
                                                                       args.prefix_disk_fp_salt.size());
                dcfg.model_fingerprint.h2 ^= (uint64_t(PrefixHash128::crc32(args.prefix_disk_fp_salt.data(),
                                                                            args.prefix_disk_fp_salt.size())) << 17) ^
                                             0x53414c5446503230ull;
            }
            pfx_disk.init(dcfg, pfx_layout);
            if (pfx_disk.enabled()) {
                std::printf("[prefix_disk] L2/L3 NVMe persistence active: dir=%s budget=%lld MiB async=%d io_threads=%u fp=%s\n",
                            pfx_disk.dir().c_str(), static_cast<long long>(args.prefix_disk_max_mb),
                            dcfg.async_writes ? 1 : 0, dcfg.io_threads, pfx_disk.model_fingerprint().hex().c_str());
            }
        }
        radix_dir.init(pfx_layout, pfx_eff_budget_bytes, pfx_pool_cfg.max_blocks, pfx_pool_cfg.max_ckpts,
                       &pfx_pool, pfx_disk.enabled() ? &pfx_disk : nullptr);
    }

    ServerRuntimeContext ctx(args, engine, backend, rt, coord, rpc, tok, logits_tmp, slot_hist,
                             pfx_store, pfx_pool, guided_ctx, pfx_disk, radix_dir);
    ctx.world_size = world_size;
    ctx.serving_profile = serving_profile;
    ctx.throughput_profile = throughput_profile;
    ctx.slots_per_rank = slots_per_rank;
    ctx.dummy_slot = dummy_slot;
    ctx.gen_seq_cap = gen_seq_cap;
    ctx.seq_guard_cfg = seq_guard_cfg;
    ctx.pfx_shm_name = pfx_shm_name;
    ctx.pfx_eff_budget_bytes = pfx_eff_budget_bytes;
    ctx.use_dspark = use_dspark;
    ctx.smart_dyn_k_mode = smart_dyn_k_mode;
    ctx.eos_id = tok.eos_id();
    ctx.eot_id = tok.token_id("<|EOT|>");
    ctx.think_end_id = tok.token_id("</think>");
    ctx.bos_id = std::max(0, tok.bos_id());
    ctx.tp4 = engine.tp4_dense_enabled();
    ctx.tp_sz = engine.tp_size();
    ctx.sched_world = engine.dp_groups();
    ctx.single_dp = (ctx.sched_world == 1);
    ctx.max_conc = ctx.sched_world * slots_per_rank;
    ctx.topo_mode = backend.capabilities().architecture_tag;

    ctx.pfx_budget_mb = int64_t(pfx_eff_budget_bytes >> 20);
    const char* env_raw_slice = std::getenv("G2M_CHUNKED_PREFILL_SLICE");
    const bool slice_env_explicit = (env_raw_slice && *env_raw_slice);
    const int raw_slice = std::max(0, server_env_int("G2M_CHUNKED_PREFILL_SLICE", ctx.tp4 ? 4096 : 2048));
    ctx.chunk_slice_toks = (raw_slice > 0) ? std::max(1024, ((raw_slice + 1023) / 1024) * 1024) : 0;
    const int default_active_slice = throughput_profile ? 4096 : 512;
    const int raw_active_slice = (args.chunk_active_slice_toks > 0)
        ? args.chunk_active_slice_toks
        : (slice_env_explicit ? ctx.chunk_slice_toks : default_active_slice);
    ctx.chunk_active_slice_toks = (ctx.chunk_slice_toks == 0 || raw_active_slice <= 0)
        ? 0
        : std::max(256, ((raw_active_slice + 255) / 256) * 256);

    ctx.vision_client = std::make_shared<VisionSidecarClient>(
        args.vision_endpoint, args.vision_fallback_endpoint, args.vision_timeout_ms);
    const int default_prefill_share = throughput_profile ? 75 : 50;
    ctx.prefill_share_pct = std::clamp(server_env_int("G2M_PREFILL_SHARE_PCT", default_prefill_share), 0, 95);
    ctx.eff_coalesce_ms = args.coalesce_ms_set ? args.coalesce_ms : (throughput_profile ? 5 : 2);
    ctx.allow_dp_prefill = (ctx.sched_world > 1) && !engine.is_dp2_tp4();
    ctx.http_batch_prefill = use_dspark && !engine.is_dp2_tp4() && !engine.use_tp4_moe();
    ctx.mtp_varlen = use_dspark && engine.mtp_varlen_enabled();
    ctx.prompt_lookup_enabled = use_dspark && (args.prompt_lookup != 0);
    ctx.c1_t12_enabled = ctx.prompt_lookup_enabled && engine.c1_t12_supported();
    ctx.c1_t12_max_pos = ctx.c1_t12_enabled ? engine.c1_t12_max_pos() : 0;
    ctx.leviathan_draft = use_dspark;
    ctx.adaptive_dspark = use_dspark && !ctx.mtp_varlen;
    ctx.default_temperature = std::max(0.0f, float(server_env_double("G2M_DEFAULT_TEMPERATURE", 0.0)));
    ctx.default_top_p = std::clamp(float(server_env_double("G2M_DEFAULT_TOP_P", 1.0)), 1e-4f, 1.0f);
    if (!args.api_key.empty()) {
        ctx.api_key = args.api_key;
    } else if (const char* env_k = std::getenv("G2M_API_KEY"); env_k && *env_k) {
        ctx.api_key = env_k;
    }
    const char* env_max_q = std::getenv("G2M_MAX_QUEUE");
    const bool max_q_explicit = args.max_queue_set || (env_max_q && *env_max_q);
    const int default_max_queue = std::max(args.max_queue, ctx.max_conc);
    ctx.max_queue = std::max(0, server_env_int("G2M_MAX_QUEUE", max_q_explicit ? args.max_queue : default_max_queue));
    ctx.default_max_tokens = std::max(1, server_env_int("G2M_DEFAULT_MAX_TOKENS", args.default_max_tokens));
    ctx.keepalive_sec = std::max(0, server_env_int("G2M_SSE_KEEPALIVE_SEC", args.keepalive_sec));
    ctx.log_requests = (server_env_int("G2M_LOG_REQUESTS", 1) != 0);

    {
        const g2m::DynKTopology dk_topo =
            (engine.tp4_dense_enabled() && !engine.is_dp2_tp4()) ? g2m::DynKTopology::TrackC_4c
            : (engine.is_dp2_tp4() ? g2m::DynKTopology::TrackA_8c : g2m::DynKTopology::TrackB_8c);
        ctx.smart_dyn_k.configure(dk_topo, smart_dyn_k_mode);
    }
    {
        FlightRecorderConfig fr_cfg;
        fr_cfg.dump_path = !args.flight_recorder_path.empty()
                               ? args.flight_recorder_path
                               : server_env_str("G2M_FLIGHT_RECORDER_PATH", "");
        fr_cfg.enabled = !fr_cfg.dump_path.empty() || (server_env_int("G2M_FLIGHT_RECORDER", 0) != 0);
        ctx.flight_recorder.configure(fr_cfg);
    }
    ctx.cb_cfg.enabled = args.circuit_breaker || (server_env_int("G2M_CIRCUIT_BREAKER", 0) != 0);
    ctx.cb_cfg.max_cycles = std::max(0, args.cb_max_cycles);
    ctx.cb_cfg.min_span = std::max(1, args.cb_min_span);
    ctx.cb_cfg.max_nudges = std::max(0, args.cb_max_nudges);
    ctx.cb_cfg.test_nan_step = server_env_int("G2M_CB_TEST_NAN", -1);
    ctx.cb_cfg.snapshot_path = !args.cb_snapshot_path.empty()
                                   ? args.cb_snapshot_path
                                   : server_env_str("G2M_CB_SNAPSHOT", "");
    ctx.kv_budget_snap = engine.kv_budget();

    // Start non-blocking background RoCE NIC telemetry refresher (interval >= 2.5s; 0 us on inference hot path!)
    ctx.roce_monitor.start_background();

    std::thread delivery_thread([&ctx]() { run_delivery_loop(ctx); });
    std::thread sched_thread([&ctx]() { run_scheduler_loop(ctx); });

    httplib::Server svr;
    register_server_routes(svr, ctx);
    svr.new_task_queue = [max_conc = ctx.max_conc]() -> httplib::TaskQueue* {
        return new httplib::ThreadPool(std::max<size_t>(128, size_t(max_conc) + 32));
    };

    // Async-signal-safe self-pipe + dedicated shutdown watcher thread so signal handlers NEVER call httplib::stop() directly.
    g_rank0_sig_num = 0;
    if (::pipe2(g_rank0_sig_pipe, O_NONBLOCK | O_CLOEXEC) != 0) {
        g_rank0_sig_pipe[0] = -1;
        g_rank0_sig_pipe[1] = -1;
    }
    install_signal_handler(SIGINT, handle_rank0_sig);
    install_signal_handler(SIGTERM, handle_rank0_sig);

    std::atomic<bool> watch_exit{false};
    std::thread shutdown_watcher([&]() {
        bool logged = false;
        while (!watch_exit.load(std::memory_order_acquire)) {
            if (g_rank0_sig_pipe[0] >= 0) {
                struct pollfd pfd{g_rank0_sig_pipe[0], POLLIN, 0};
                const int pr = ::poll(&pfd, 1, 50);
                if (pr > 0 && (pfd.revents & POLLIN)) {
                    char sink[32];
                    while (::read(g_rank0_sig_pipe[0], sink, sizeof(sink)) > 0) {}
                }
            } else {
                std::this_thread::sleep_for(std::chrono::milliseconds(25));
            }
            if (g_rank0_sig_num != 0) {
                if (!logged) {
                    logged = true;
                    std::printf("[g2m_server] received signal %d: draining HTTP & shutting down cleanly...\n",
                                int(g_rank0_sig_num));
                    std::fflush(stdout);
                    ctx.draining.store(true, std::memory_order_release);
                    ctx.stop_sched.store(true, std::memory_order_release);
                    ctx.q_cv.notify_all();
                }
                // Retry svr.stop() until svr.listen() returns (eliminates pre-listen signal race).
                svr.stop();
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
        }
    });

    std::printf("[g2m_server] READY on http://%s:%d (%d-card %s continuous batching, profile=%s, drafter=%s, max_seq=%d, max_conc=%d, max_queue=%d, default_max_tok=%d, keepalive=%ds, auth=%d, chunk_slice=%d, active_slice=%d, prefill_share=%d%%, coalesce_ms=%d, default_temp=%.2f, default_top_p=%.2f, prefix_cache=%lld MiB [radix=1 shm=1 post_decode=1 disk=%d], shutdown_timeout=%ds, model=%s, vocab=%zu)\n",
                args.host.c_str(), args.port, world_size, ctx.topo_mode.c_str(), serving_profile.c_str(),
                use_dspark ? engine.drafter_name() : "none", args.max_seq_len, ctx.max_conc,
                ctx.max_queue, ctx.default_max_tokens, ctx.keepalive_sec, ctx.api_key.empty() ? 0 : 1,
                ctx.chunk_slice_toks, ctx.chunk_active_slice_toks, ctx.prefill_share_pct, ctx.eff_coalesce_ms,
                double(ctx.default_temperature), double(ctx.default_top_p),
                static_cast<long long>(ctx.pfx_budget_mb),
                pfx_disk.enabled() ? 1 : 0, args.shutdown_timeout_sec,
                args.served_name.c_str(), tok.vocab_size());
    std::fflush(stdout);

    if (g_rank0_sig_num == 0) {
        svr.listen(args.host, args.port);
    }

    // Orderly multi-stage teardown guaranteeing /dev/accel/accel* release across all ranks
    ctx.draining.store(true, std::memory_order_release);
    ctx.stop_sched.store(true, std::memory_order_release);
    ctx.q_cv.notify_all();
    watch_exit.store(true, std::memory_order_release);
    if (shutdown_watcher.joinable()) shutdown_watcher.join();
    if (g_rank0_sig_pipe[0] >= 0) { ::close(g_rank0_sig_pipe[0]); g_rank0_sig_pipe[0] = -1; }
    if (g_rank0_sig_pipe[1] >= 0) { ::close(g_rank0_sig_pipe[1]); g_rank0_sig_pipe[1] = -1; }

    sched_thread.join();
    ctx.roce_monitor.stop_background();
    pfx_disk.shutdown();
    guided_ctx.stop_prefetcher();
    if (ctx.flight_recorder.enabled()) ctx.flight_recorder.flush_to_file();
    if (engine.host_kv_offload_enabled()) engine.print_host_kv_stats_v2("server_r0");
    backend.shutdown();
    {
        std::lock_guard lk(ctx.deliv_mu);
        ctx.stop_deliv = true;
    }
    ctx.deliv_cv.notify_all();
    delivery_thread.join();

    // Dispatch orderly CMD_QUIT to worker ranks 1..W-1 and wait boundedly for ack so all workers unwind Synapse cleanly.
    rpc->shutdown_requested.store(1u, std::memory_order_release);
    rpc->cmd = CMD_QUIT;
    rpc->seq.fetch_add(1, std::memory_order_release);
    if (world_size > 1) {
        const uint32_t expected_mask = ((1u << uint32_t(world_size)) - 1u) & ~1u;
        const auto ack_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(3000);
        while ((rpc->quit_acked_mask.load(std::memory_order_acquire) & expected_mask) != expected_mask &&
               std::chrono::steady_clock::now() < ack_deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    ServerArgs args;
    int parse_rc = 0;
    if (!parse_server_args(argc, argv, args, parse_rc)) {
        return parse_rc;
    }

    const int W = int(args.modules.size());
    const std::string shm_name = "/g2m_srv_" + std::to_string(::getpid());
    std::string pfx_shm_name = args.prefix_shm_name.empty()
                                   ? ("/g2m_pfx_" + std::to_string(args.port) + "_" + std::to_string(::getpid()))
                                   : args.prefix_shm_name;
    if (!pfx_shm_name.empty() && pfx_shm_name[0] != '/') pfx_shm_name.insert(pfx_shm_name.begin(), '/');
    const std::string pfx_lease_name = PrefixShmPool::lease_shm_name(pfx_shm_name);
    ShmCoord owner(shm_name, W, /*owner=*/true);
    struct PfxShmUnlinkGuard {
        std::string name;
        std::string lease_name;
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

    // Stage 1: Single parent-owned HostTableResidency (POSIX mlock is NOT inherited across fork,
    // so 4/8 workers share 1 locked Page Cache copy with 0 extra VMAs and 0x RAM duplication!).
    auto publish_residency = [&](const g2m::HostTableResidencyStats& st) {
        auto store_d = [](std::atomic<uint64_t>& a, double d) {
            uint64_t bits = 0;
            std::memcpy(&bits, &d, sizeof(bits));
            a.store(bits, std::memory_order_relaxed);
        };
        rpc->engram_total_bytes.store(st.total_bytes, std::memory_order_relaxed);
        rpc->engram_locked_bytes.store(st.locked_bytes, std::memory_order_relaxed);
        rpc->engram_reused_locked_bytes.store(st.reused_locked_bytes, std::memory_order_relaxed);
        rpc->engram_prewarmed_bytes.store(st.prewarmed_bytes, std::memory_order_relaxed);
        rpc->engram_rewarm_count.store(st.rewarm_count, std::memory_order_relaxed);
        rpc->engram_mlock_failures.store(st.mlock_failures, std::memory_order_relaxed);
        store_d(rpc->engram_resident_ratio_bits, st.resident_ratio);
        store_d(rpc->engram_l1_ratio_bits, st.extent_ratio[0]);
        store_d(rpc->engram_l14_ratio_bits, st.extent_ratio[1]);
        store_d(rpc->engram_prewarm_sec_bits, st.prewarm_seconds);
        rpc->engram_keeper_detected.store(st.keeper_detected ? 1u : 0u, std::memory_order_relaxed);
        rpc->engram_active_residency_mode.store(uint32_t(st.active_mode), std::memory_order_relaxed);
        rpc->engram_residency_ready.store(1u, std::memory_order_release);
    };

    std::unique_ptr<g2m::HostTableResidency> engram_residency;
    std::vector<g2m::HostTableExtent> engram_exts;
    std::string engram_rerr;
    if (args.engram_residency != "off" || args.engram_cache_gb > 0.0) {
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
        if (!args.engram_pack_path.empty()) {
            const int fd = ::open(args.engram_pack_path.c_str(), O_RDONLY);
            if (fd < 0) {
                engram_rerr = "cannot open --engram-pack " + args.engram_pack_path + ": " + std::strerror(errno);
            } else {
                uint8_t hdr[4096]{};
                if (!pread_all_fn(fd, hdr, sizeof(hdr), 0) || std::memcmp(hdr, "G2EP0001", 8) != 0) {
                    engram_rerr = "invalid G2EP0001 header in " + args.engram_pack_path;
                } else {
                    uint32_t lids[2]{};
                    uint64_t soffs[2]{}, sbytes[2]{};
                    std::memcpy(lids, hdr + 24, 8);
                    std::memcpy(soffs, hdr + 48, 16);
                    std::memcpy(sbytes, hdr + 64, 16);
                    for (int i = 0; i < 2; ++i) {
                        engram_exts.push_back(g2m::HostTableExtent{args.engram_pack_path, soffs[i], sbytes[i], "l" + std::to_string(lids[i])});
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
    if (args.engram_cache_gb > 0.0) {
        const uint64_t total_b = uint64_t(args.engram_cache_gb * double(1ull << 30));
        if (engram_exts.size() == 2) {
            tier_plan = g2m::plan_engram_tiers(total_b, engram_exts[0].length, engram_exts[1].length, true);
        } else {
            tier_plan = g2m::plan_engram_tiers(total_b, 0, 0, false);
        }
    }

    if (args.engram_residency != "off") {
        g2m::ResidencyMode rmode = g2m::ResidencyMode::kAuto;
        (void)g2m::parse_residency_mode(args.engram_residency, rmode);
        std::vector<g2m::HostTableExtent> res_exts;
        if (args.engram_cache_gb <= 0.0) {
            res_exts = engram_exts;
        } else if (engram_exts.size() == 2) {
            for (int i = 0; i < 2; ++i) {
                if (tier_plan.promote[i]) res_exts.push_back(engram_exts[i]);
            }
        }
        if (engram_rerr.empty() && !res_exts.empty()) {
            g2m::HostTableResidencyConfig rcfg{};
            rcfg.mode = rmode;
            rcfg.reserve_bytes = uint64_t(std::max(0, args.engram_residency_reserve_gb)) << 30;
            rcfg.min_residency = args.engram_min_residency;
            engram_residency = std::make_unique<g2m::HostTableResidency>();
            const auto t_res0 = std::chrono::steady_clock::now();
            if (!engram_residency->start(res_exts, rcfg, &engram_rerr)) {
                if (rmode == g2m::ResidencyMode::kMlockStrict) {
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
            }
        } else if (!engram_rerr.empty() && args.engram_cache_gb <= 0.0) {
            if (rmode == g2m::ResidencyMode::kMlockStrict) {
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
    if (args.engram_cache_gb > 0.0 && args.engram_cache_share) {
        bool ok = true;
        uint64_t total_alloc = 0;
        for (int i = 0; i < 2; ++i) {
            if (tier_plan.promote[i] || tier_plan.cache_budget[i] == 0) continue;
            if (!shared_engram_caches[i].init(tier_plan.cache_budget[i], kG2epRowBytes,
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
            std::fprintf(stderr, "FATAL: failed to allocate MAP_SHARED TinyLfuRowCache (%.2f GiB)\n", args.engram_cache_gb);
            if (engram_residency) engram_residency->stop();
            ::munmap(rpc_mem, sizeof(ServerRpcBoard));
            return 1;
        }
    }

    // Post-9 L3-B: Load Tokenizer & build immutable GuidedVocabIndex ONCE before fork()
    // so all W worker processes share it zero-dup via Linux Copy-on-Write (+0 B HBM!).
    std::unique_ptr<Tokenizer> shared_tok;
    std::unique_ptr<GuidedVocabIndex> guided_vocab;
    if (args.guided_decoding) {
        try {
            shared_tok = std::make_unique<Tokenizer>(args.ckpt_dir + "/tokenizer.json");
            guided_vocab = std::make_unique<GuidedVocabIndex>(*shared_tok);
            std::printf("[guided] CoW-shared VocabIndex ready: vocab=%zu, mem=%.2f MiB (+0 B HBM)\n",
                        guided_vocab->vocab_size(), double(guided_vocab->memory_bytes()) / 1048576.0);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[guided] WARNING: failed to build VocabIndex (%s), disabling guided decoding\n",
                         e.what());
            shared_tok.reset();
            guided_vocab.reset();
        }
    }
    std::fflush(stdout);
    std::fflush(stderr);

    std::vector<pid_t> pids;
    pids.reserve(size_t(W));
    for (int r = 0; r < W; ++r) {
        const pid_t pid = ::fork();
        if (pid < 0) {
            std::perror("fork");
            for (pid_t p : pids) {
                if (p > 0) ::kill(p, SIGTERM);
            }
            if (engram_residency) {
                engram_residency->stop();
                engram_residency.reset();
            }
            ::munmap(rpc_mem, sizeof(ServerRpcBoard));
            return 1;
        }
        if (pid == 0) {
            try {
                const int rc = run_worker(args, r, W, args.modules[size_t(r)], shm_name, pfx_shm_name, rpc,
                                          shared_tok.get(), guided_vocab.get(), shared_ec_ptrs[0], shared_ec_ptrs[1]);
                ::_exit(rc);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "FATAL [rank %d mod %d]: %s\n", r, args.modules[size_t(r)], e.what());
                if (r == 0) {
                    rpc->shutdown_requested.store(1u, std::memory_order_release);
                    rpc->cmd = CMD_QUIT;
                    rpc->seq.fetch_add(1, std::memory_order_release);
                }
                ::_exit(1);
            }
        }
        pids.push_back(pid);
    }

    g_parent_sig_num = 0;
    g_parent_sig_count = 0;
    install_signal_handler(SIGINT, handle_parent_sig);
    install_signal_handler(SIGTERM, handle_parent_sig);

    std::vector<bool> reaped(size_t(W), false);
    int alive_cnt = W;
    int worst_rc = 0;
    bool shutdown_started = false;
    bool worker_sigterm_sent = false;
    bool forced_sigkill = false;
    std::chrono::steady_clock::time_point shutdown_start_tp{};
    const auto timeout_ms = std::chrono::milliseconds(int64_t(std::clamp(args.shutdown_timeout_sec, 1, 120)) * 1000LL);

    auto reap_nonblocking = [&]() {
        for (int r = 0; r < W; ++r) {
            if (reaped[size_t(r)]) continue;
            int st = 0;
            const pid_t wp = ::waitpid(pids[size_t(r)], &st, WNOHANG);
            if (wp > 0) {
                reaped[size_t(r)] = true;
                --alive_cnt;
                const int rc = WIFEXITED(st) ? WEXITSTATUS(st) : (128 + WTERMSIG(st));
                if (rc != 0) worst_rc = rc;
                // If rank 0 exited cleanly or crashed while workers still wait, ensure workers exit too.
                if (r == 0 && alive_cnt > 0 && rpc->shutdown_requested.load(std::memory_order_acquire) == 0) {
                    if (!shutdown_started) {
                        shutdown_started = true;
                        shutdown_start_tp = std::chrono::steady_clock::now();
                    }
                    rpc->shutdown_requested.store(1u, std::memory_order_release);
                    rpc->cmd = CMD_QUIT;
                    rpc->seq.fetch_add(1, std::memory_order_release);
                } else if (r > 0 && rc != 0 && !shutdown_started && alive_cnt > 0) {
                    // Unexpected worker crash: trigger orderly shutdown so rank 0 does not hang forever.
                    shutdown_started = true;
                    shutdown_start_tp = std::chrono::steady_clock::now();
                    if (!reaped[0] && pids[0] > 0) ::kill(pids[0], SIGTERM);
                }
            }
        }
    };

    auto last_res_pub = std::chrono::steady_clock::now();
    while (alive_cnt > 0) {
        reap_nonblocking();
        if (alive_cnt == 0) break;
        if (engram_residency) {
            const auto now_tp = std::chrono::steady_clock::now();
            if (now_tp - last_res_pub >= std::chrono::seconds(1)) {
                last_res_pub = now_tp;
                publish_residency(engram_residency->stats());
            }
        }

        if (g_parent_sig_num != 0 && !shutdown_started) {
            shutdown_started = true;
            shutdown_start_tp = std::chrono::steady_clock::now();
            std::printf("[g2m_server] master caught signal %d: initiating graceful /dev/accel teardown (timeout=%ds)...\n",
                        int(g_parent_sig_num), args.shutdown_timeout_sec);
            std::fflush(stdout);
            if (!reaped[0] && pids[0] > 0) {
                ::kill(pids[0], SIGTERM);
            } else if (rpc->shutdown_requested.load(std::memory_order_acquire) == 0) {
                rpc->shutdown_requested.store(1u, std::memory_order_release);
                rpc->cmd = CMD_QUIT;
                rpc->seq.fetch_add(1, std::memory_order_release);
            }
        }

        if (shutdown_started) {
            const auto elapsed = std::chrono::steady_clock::now() - shutdown_start_tp;
            if ((!worker_sigterm_sent && elapsed >= (timeout_ms * 3) / 4) || g_parent_sig_count >= 2) {
                worker_sigterm_sent = true;
                const uint32_t sd_req = rpc->shutdown_requested.load(std::memory_order_acquire);
                const uint32_t acked = rpc->quit_acked_mask.load(std::memory_order_acquire);
                // NEVER mutate rpc->cmd/seq while rank 0 is still alive (rank 0 is the sole RPC producer).
                if (reaped[0] && sd_req == 0) {
                    rpc->shutdown_requested.store(1u, std::memory_order_release);
                    rpc->cmd = CMD_QUIT;
                    rpc->seq.fetch_add(1, std::memory_order_release);
                }
                // Only re-signal ranks that have NOT already acknowledged shutdown and entered ~Device() teardown.
                if (!reaped[0] && pids[0] > 0 && sd_req == 0) {
                    ::kill(pids[0], SIGTERM);
                }
                for (int r = 1; r < W; ++r) {
                    if (!reaped[size_t(r)] && pids[size_t(r)] > 0 && (acked & (1u << uint32_t(r))) == 0u) {
                        ::kill(pids[size_t(r)], SIGTERM);
                    }
                }
            }
            if (elapsed >= timeout_ms) {
                std::fprintf(stderr,
                             "[g2m_server] WARNING: %d worker(s) wedged past %ds shutdown timeout; escalating SIGKILL by PID\n",
                             alive_cnt, args.shutdown_timeout_sec);
                for (int r = 0; r < W; ++r) {
                    if (!reaped[size_t(r)] && pids[size_t(r)] > 0) {
                        ::kill(pids[size_t(r)], SIGKILL);
                    }
                }
                for (int r = 0; r < W; ++r) {
                    if (reaped[size_t(r)]) continue;
                    int st = 0;
                    while (::waitpid(pids[size_t(r)], &st, 0) < 0 && errno == EINTR) {}
                    reaped[size_t(r)] = true;
                    --alive_cnt;
                    if (WIFSIGNALED(st)) {
                        forced_sigkill = true;
                    } else if (WIFEXITED(st) && WEXITSTATUS(st) != 0) {
                        worst_rc = WEXITSTATUS(st);
                    }
                }
                break;
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }

    if (shutdown_started && !forced_sigkill && worst_rc == 0) {
        const double teardown_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - shutdown_start_tp).count();
        std::printf("[g2m_server] graceful teardown complete in %.1f ms (all %d ranks released /dev/accel cleanly)\n",
                    teardown_ms, W);
        std::fflush(stdout);
    }

    if (engram_residency) {
        engram_residency->stop();
        engram_residency.reset();
    }
    ::munmap(rpc_mem, sizeof(ServerRpcBoard));
    if (forced_sigkill) return 137;
    return worst_rc;
}
