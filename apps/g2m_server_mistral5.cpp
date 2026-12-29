// SPDX-License-Identifier: Apache-2.0
// Thin Mistral 5 Nano OpenAI HTTP server launcher (ICD-V2-4: delegates serving/DP/supervisor to Layer-2).
#include "g2m/mistral5_backend.hpp"
#include "g2m/mistral_chat_codec.hpp"
#include "g2m/serving_dp_router.hpp"
#include "g2m/serving_engine.hpp"
#include "g2m/serving_frontend.hpp"
#include "g2m/serving_supervisor.hpp"
#include "g2m/shm_coord.hpp"
#include "g2m/vision_encoder.hpp"

#include "httplib/httplib.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace g2m {
namespace {

std::atomic<bool> g_m5_sig_stop{false};
std::atomic<uint32_t> g_m5_dp_sig_cnt{0};

void m5_rank0_sig_handler(int) {
    g_m5_sig_stop.store(true, std::memory_order_release);
}

void m5_dp_replica_sig_handler(int) {
    g_m5_dp_sig_cnt.fetch_add(1u, std::memory_order_release);
}

void m5_install_sig(int sig) {
    struct sigaction sa{};
    sa.sa_handler = m5_rank0_sig_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    ::sigaction(sig, &sa, nullptr);
}

void m5_install_dp_sig(int sig) {
    struct sigaction sa{};
    sa.sa_handler = m5_dp_replica_sig_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    ::sigaction(sig, &sa, nullptr);
}

void m5_apply_env_defaults(ServerArgs& args) {
    if (args.prefix_cache_mb < 0) args.prefix_cache_mb = server_env_int64("G2M_PREFIX_CACHE_MB", -1);
    if (args.prefix_disk_dir.empty()) args.prefix_disk_dir = server_env_str("G2M_PREFIX_DISK_DIR", "");
    if (args.flight_recorder_path.empty()) {
        args.flight_recorder_path = server_env_str("G2M_FLIGHT_RECORDER_PATH", "");
    }
}

CommOptions m5_comm_opts(const ServerArgs& args, int tp_size) {
    // Gate #1 single SSOT: explicit native always wins, `hcl` is an unconditional rollback escape
    // hatch, and `auto` resolves to native for Mistral 5 TP4 only (DP4/DP2/TP2 stay on HCL).
    const bool use_native = resolve_comm_backend_is_native(
        args.comm_backend, int(args.modules.size()), CommAutoModel::Mistral5, tp_size);
    return make_comm_options(use_native ? CommBackendKind::Native : CommBackendKind::Hcl,
                             args.modules, resolve_native_transport_kind(args.comm_backend));
}

DpTopologyPlan m5_select_topology(const ServerArgs& args, int W) {
    DpTopologyPlan plan;
    std::string prof = !args.profile.empty() ? args.profile : server_env_str("G2M_SERVING_PROFILE", "interactive");
    for (char& c : prof) c = char(std::tolower(static_cast<unsigned char>(c)));
    if (prof != "throughput") prof = "interactive";
    plan.profile = prof;

    const int max_slots = std::clamp(args.max_slots, 1, 8);
    const int kv_cap = std::max(args.max_seq_len, 2048);
    std::string ve = args.vision_endpoint;
    for (char& c : ve) c = char(std::tolower(static_cast<unsigned char>(c)));
    const bool is_hpu_vis = (ve == "hpu" || ve.rfind("hpu://", 0) == 0);

    auto fits = [&](int tp) -> bool {
        const double w_gb = (tp == 1) ? 56.5 : ((tp == 2) ? 29.5 : 16.0);
        const double kv_gb = (double(max_slots) * 9.0 * double(kv_cap) * 1280.0 +
                              double(max_slots + 1) * 5.0 * 32.0 * (887808.0 / double(tp))) /
                             double(1ull << 30);
        const double vis_gb = is_hpu_vis ? 3.5 : 0.0;
        return (w_gb + kv_gb + vis_gb + 4.0) <= 92.0;
    };

    if (prof == "interactive" || W == 1) {
        plan.dp_size = 1;
        plan.tp_size = W;
        plan.label = "TP" + std::to_string(W);
        return plan;
    }
    if (W == 4) {
        if (fits(1)) { plan.dp_size = 4; plan.tp_size = 1; plan.label = "DP4"; }
        else if (fits(2)) { plan.dp_size = 2; plan.tp_size = 2; plan.label = "DP2xTP2"; }
        else { plan.dp_size = 1; plan.tp_size = 4; plan.label = "TP4"; }
        return plan;
    }
    if (fits(1)) { plan.dp_size = 2; plan.tp_size = 1; plan.label = "DP2"; }
    else { plan.dp_size = 1; plan.tp_size = 2; plan.label = "TP2"; }
    return plan;
}

ServingEngineConfig make_m5_engine_cfg(const ServerArgs& args, const DpTopologyPlan& topo,
                                       int max_slots, int kv_cap, bool guided_on) {
    ServingEngineConfig sc;
    sc.arch_name = "mistral5";
    sc.topology_label = topo.label;
    sc.profile_name = topo.profile;
    sc.dp_size = topo.dp_size;
    sc.tp_size = topo.tp_size;
    sc.max_slots = max_slots;
    sc.kv_cap = kv_cap;
    sc.prompt_logprobs_cap = 8192u;
    sc.idle_slice_toks = 2048u;
    // M5-S1.2: honor `--chunk-active-slice-toks` (0 -> calibrated default 512) + 256-tok alignment quantum.
    sc.active_slice_toks = (args.chunk_active_slice_toks > 0)
                               ? size_t(args.chunk_active_slice_toks)
                               : 512u;
    sc.prefill_align_quantum = 256u;
    sc.prefill_share_pct = std::clamp(server_env_int("G2M_PREFILL_SHARE_PCT", 50), 0, 95);
    sc.short_batch_max_prompt = 64u;
    sc.short_batch_max_slots = 8u;
    sc.max_rpc_tokens_cap = size_t(kv_cap);
    sc.enable_prefix_cache_save = true;
    sc.flight_recorder_path = args.flight_recorder_path;
    // M5-S0.1: pass the RoCE sysfs root through and arm CL-5 Mistral 5 code pool watermarks (65/75 MiB).
    sc.roce_sysfs_dir = args.roce_sysfs_dir;
    sc.roce_modules = args.modules;
    sc.code_pool_soft_bytes = 65ull << 20;
    sc.code_pool_hard_bytes = 75ull << 20;
    sc.frontend.served_name = (args.served_name == "DeepSeek-V4.1-Flash")
                                  ? std::string("NemoChonk-Nano-95B-A7B-Preview")
                                  : args.served_name;
    sc.frontend.api_key = args.api_key;
    sc.frontend.ckpt_dir = args.ckpt_dir;
    sc.frontend.max_seq_len = kv_cap;
    sc.frontend.gen_seq_cap = kv_cap;
    sc.frontend.seq_guard_cfg = 8;
    sc.frontend.max_conc = max_slots;
    sc.frontend.max_queue = args.max_queue;
    sc.frontend.default_max_tokens = std::min(args.default_max_tokens, kv_cap);
    sc.frontend.keepalive_sec = args.keepalive_sec;
    sc.frontend.max_decompress_mb = args.max_decompress_mb;
    sc.frontend.guided_decoding_enabled = guided_on;
    sc.frontend.server_role = args.server_role;
    sc.frontend.listen_port = args.port;
    return sc;
}

std::shared_ptr<VisionPipeline> init_m5_vision(const ServerArgs& args, const std::string& g2w_path,
                                               Mistral5Engine& eng, int tp_rank,
                                               std::function<void()> wake_fn) {
    auto vp = std::make_shared<VisionPipeline>();
    const std::string def_bundle =
        (std::filesystem::path(g2w_path).parent_path() / "mistral5_vision.bin").string();
    std::string vis_bundle;
    if (tp_rank == 0 && parse_hpu_vision_arg(args.vision_endpoint, def_bundle, vis_bundle)) {
        const uint64_t cp_before = eng.hbm_budget().code_pool_used_bytes;
        vp->init_hpu(eng.device(), eng.stream(), eng.direct_runtime(), vis_bundle, args.mme_desc_dir,
                     args.tpc_obj_dir, args.vision_fallback_endpoint, args.vision_timeout_ms,
                     /*hidden_dim=*/3072u, std::move(wake_fn));
        const auto hb = eng.hbm_budget();
        std::fprintf(stderr,
                     "[g2m_server][mistral5] HPU vision enabled: %s (w=%.2f MiB, sc=%.2f MiB, cp=+%.2f MiB)\n",
                     vis_bundle.c_str(), double(vp->weights_bytes()) / 1048576.0,
                     double(vp->scratch_bytes()) / 1048576.0,
                     double(hb.code_pool_used_bytes - cp_before) / 1048576.0);
    } else {
        vp->init_sidecar(args.vision_endpoint, args.vision_fallback_endpoint, args.vision_timeout_ms, 3072u);
    }
    return vp;
}

std::pair<std::unique_ptr<Tokenizer>, std::unique_ptr<GuidedVocabIndex>>
build_m5_guided_cow(const ServerArgs& args, const std::string& tekken_path) {
    auto tok = std::make_unique<Tokenizer>(tekken_path);
    std::unique_ptr<GuidedVocabIndex> gv;
    if (args.guided_decoding) {
        gv = std::make_unique<GuidedVocabIndex>(*tok, tok->eos_id(), mistral_codec::kThinkCloseId);
        std::fprintf(stderr, "[g2m_server][mistral5] CoW-shared GuidedVocabIndex: vocab=%zu, mem=%.2f MiB (+0 B HBM)\n",
                     gv->vocab_size(), double(gv->memory_bytes()) / 1048576.0);
    }
    return {std::move(tok), std::move(gv)};
}

int serve_http_until_signal(ServingBackend& backend, const ServerArgs& args, const std::string& label,
                            std::function<void()> on_drain, std::function<void()> on_abort,
                            std::atomic<uint32_t>* ext_stop) {
    httplib::Server svr;
    register_frontend_routes(svr, backend);
    if (!svr.bind_to_port(args.host, args.port)) {
        std::fprintf(stderr, "FATAL: bind %s:%d failed\n", args.host.c_str(), args.port);
        return 1;
    }
    std::atomic<bool> http_done{false};
    std::thread http_thr([&]() {
        svr.listen_after_bind();
        http_done.store(true, std::memory_order_release);
    });
    std::printf("[g2m_server][mistral5] READY %s on http://%s:%d\n", label.c_str(), args.host.c_str(), args.port);
    std::fflush(stdout);
    while (!http_done.load(std::memory_order_acquire) &&
           !g_m5_sig_stop.load(std::memory_order_acquire) &&
           !(ext_stop && ext_stop->load(std::memory_order_acquire) != 0u)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    if (on_drain) on_drain();
    const auto drain_t0 = std::chrono::steady_clock::now();
    const int grace_abort_sec = std::max(2, std::min(args.shutdown_timeout_sec - 5, 12));
    bool aborted = false;
    while (!http_done.load(std::memory_order_acquire)) {
        svr.stop();
        const auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::steady_clock::now() - drain_t0).count();
        if (!aborted && elapsed >= grace_abort_sec && on_abort) {
            aborted = true;
            on_abort();
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    if (http_thr.joinable()) http_thr.join();
    return 0;
}

int run_m5_http_rank(ServerArgs& args, const DpTopologyPlan& topo, int world_size, ShmCoord* coord,
                     M5ServerRpc* rpc, int32_t* rpc_toks, size_t rpc_toks_cap,
                     const Tokenizer* shared_tok, const GuidedVocabIndex* shared_gv) {
    g_m5_sig_stop.store(false, std::memory_order_release);
    m5_install_sig(SIGINT);
    m5_install_sig(SIGTERM);
    const std::string g2w = m5_resolve_g2w(args);
    const std::string tek = m5_resolve_tekken(args, g2w);
    const int max_slots = std::clamp(args.max_slots, 1, 8);
    const int kv_cap = std::max(args.max_seq_len, 2048);
    const int mod = args.modules.empty() ? 0 : args.modules[0];

    std::unique_ptr<Tokenizer> own_tok;
    std::unique_ptr<GuidedVocabIndex> own_gv;
    const Tokenizer* tok = shared_tok;
    const GuidedVocabIndex* gv = shared_gv;
    if (!tok) {
        auto pair = build_m5_guided_cow(args, tek);
        own_tok = std::move(pair.first);
        own_gv = std::move(pair.second);
        tok = own_tok.get();
        gv = own_gv.get();
    }
    auto codec = make_mistral5_chat_codec();
    Mistral5Engine eng(g2w, args.mme_desc_dir, mod, uint32_t(max_slots), uint32_t(kv_cap),
                       args.tpc_obj_dir, 0, world_size, coord, m5_comm_opts(args, world_size),
                       uint32_t(args.m5_draft_vocab_limit));
    auto pfx = m5_make_prefix_cache(args, g2w, eng, 0, -1);
    std::unique_ptr<ServingEngine> srv;
    auto vp = init_m5_vision(args, g2w, eng, 0, [&]() { if (srv) srv->wake_scheduler(); });
    Mistral5ModelBackend backend(eng, 0, world_size, coord, rpc, rpc_toks, rpc_toks_cap, pfx.get(), vp, gv != nullptr);
    auto cfg = make_m5_engine_cfg(args, topo, max_slots, kv_cap, gv != nullptr);
    if (cfg.frontend.ckpt_dir.empty()) cfg.frontend.ckpt_dir = g2w;
    srv = std::make_unique<ServingEngine>(backend, *tok, *codec, vp, gv, cfg);
    const int rc = serve_http_until_signal(
        *srv, args, topo.label,
        [&]() { srv->begin_drain(); },
        [&]() { srv->shutdown(); },
        rpc ? &rpc->shutdown_req : nullptr);
    srv->begin_drain();
    srv->shutdown();
    return rc;
}

int run_m5_dp_replica(const ServerArgs& base, const DpTopologyPlan& topo, int g, int parent_pid,
                      int data_fd, int vis_fd, DpSharedBoard* board,
                      const Tokenizer* tok, const GuidedVocabIndex* gv) {
    // Harness uses os.killpg(pgid, SIGTERM); catch signals instead of SIG_IGN so 2nd SIGTERM
    // or parent death aborts cleanly instead of hanging or leaving orphan TP grandchildren.
    g_m5_dp_sig_cnt.store(0u, std::memory_order_release);
    m5_install_dp_sig(SIGINT);
    m5_install_dp_sig(SIGTERM);
    ::prctl(PR_SET_PDEATHSIG, SIGTERM);
    if (::getppid() != parent_pid) {
        if (vis_fd >= 0) ::close(vis_fd);
        if (data_fd >= 0) ::close(data_fd);
        return 0;
    }
    ServerArgs ra = base;
    ra.modules.assign(base.modules.begin() + g * topo.tp_size, base.modules.begin() + (g + 1) * topo.tp_size);
    if (g != 0) { ra.vision_endpoint.clear(); ra.vision_fallback_endpoint.clear(); }
    const int tp = topo.tp_size;
    std::unique_ptr<ShmCoord> owner_c, r0_c;
    void* rpc_mem = nullptr; void* tok_mem = nullptr; size_t tok_b = 0, tok_cap = 0;
    M5ServerRpc* rpc = nullptr; int32_t* rpc_toks = nullptr;
    std::vector<pid_t> wpids;
    auto cleanup = [&](bool is_error) {
        if (rpc && tp > 1) {
            if (is_error) rpc->worker_error.store(1u, std::memory_order_release);
            rpc->shutdown_req.store(1u, std::memory_order_release);
            rpc->rank0_exited.store(1u, std::memory_order_release);
            rpc->cmd = M5_CMD_QUIT;
            rpc->seq.fetch_add(1u, std::memory_order_release);
        }
        if (is_error) {
            if (r0_c) r0_c->signal_error();
            if (owner_c) owner_c->signal_error();
        }
        if (!wpids.empty()) {
            const auto t0 = std::chrono::steady_clock::now();
            std::vector<bool> reaped(wpids.size(), false);
            size_t alive = wpids.size();
            bool sent_term = false;
            while (alive > 0u) {
                for (size_t i = 0; i < wpids.size(); ++i) {
                    if (reaped[i] || wpids[i] <= 0) continue;
                    int st = 0;
                    if (::waitpid(wpids[i], &st, WNOHANG) > 0) {
                        reaped[i] = true;
                        --alive;
                    }
                }
                if (alive == 0u) break;
                const auto elapsed = std::chrono::steady_clock::now() - t0;
                if (!sent_term && elapsed >= std::chrono::seconds(5)) {
                    sent_term = true;
                    for (size_t i = 0; i < wpids.size(); ++i) {
                        if (!reaped[i] && wpids[i] > 0) ::kill(wpids[i], SIGTERM);
                    }
                }
                if (elapsed >= std::chrono::seconds(8)) {
                    for (size_t i = 0; i < wpids.size(); ++i) {
                        if (!reaped[i] && wpids[i] > 0) ::kill(wpids[i], SIGKILL);
                    }
                    for (size_t i = 0; i < wpids.size(); ++i) {
                        if (reaped[i] || wpids[i] <= 0) continue;
                        int st = 0;
                        while (::waitpid(wpids[i], &st, 0) < 0 && errno == EINTR) {}
                        reaped[i] = true;
                        --alive;
                    }
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
        }
        r0_c.reset(); owner_c.reset();
        if (tok_mem && tok_mem != MAP_FAILED) ::munmap(tok_mem, tok_b);
        if (rpc_mem && rpc_mem != MAP_FAILED) ::munmap(rpc_mem, sizeof(M5ServerRpc));
    };
    try {
        if (tp > 1) {
            const std::string shm = "/g2m_m5_dp_" + std::to_string(parent_pid) + "_g" + std::to_string(g);
            owner_c = std::make_unique<ShmCoord>(shm, tp, true);
            tok_cap = size_t(std::max(ra.max_seq_len, 2048));
            tok_b = tok_cap * sizeof(int32_t);
            rpc_mem = ::mmap(nullptr, sizeof(M5ServerRpc), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
            tok_mem = ::mmap(nullptr, tok_b, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
            if (rpc_mem == MAP_FAILED || tok_mem == MAP_FAILED) throw std::runtime_error("mmap dp rpc failed");
            rpc = new (rpc_mem) M5ServerRpc();
            rpc->rank0_pid.store(int32_t(::getpid()), std::memory_order_release);
            rpc_toks = static_cast<int32_t*>(tok_mem);
            std::fflush(stdout); std::fflush(stderr);
            const pid_t replica_pid = ::getpid();
            for (int r = 1; r < tp; ++r) {
                const pid_t wp = ::fork();
                if (wp < 0) throw std::runtime_error("fork dp TP worker failed");
                if (wp == 0) {
                    ::prctl(PR_SET_PDEATHSIG, SIGTERM);
                    if (::getppid() != replica_pid) ::_exit(0);
                    ::_exit(run_m5_worker_rank(ra, r, tp, ra.modules[size_t(r)], shm, rpc, rpc_toks, g));
                }
                wpids.push_back(wp);
            }
            r0_c = std::make_unique<ShmCoord>(shm, tp, false);
        }
        if (board->shutdown_req.load(std::memory_order_acquire) != 0u ||
            g_m5_dp_sig_cnt.load(std::memory_order_acquire) >= 2u) {
            if (vis_fd >= 0) ::close(vis_fd);
            if (data_fd >= 0) ::close(data_fd);
            cleanup(/*is_error=*/true);
            return 0;
        }
        const std::string g2w = m5_resolve_g2w(ra);
        const int max_slots = std::clamp(ra.max_slots, 1, 8);
        const int kv_cap = std::max(ra.max_seq_len, 2048);
        auto codec = make_mistral5_chat_codec();
        Mistral5Engine eng(g2w, ra.mme_desc_dir, ra.modules[0], uint32_t(max_slots), uint32_t(kv_cap),
                           ra.tpc_obj_dir, 0, tp, r0_c.get(), m5_comm_opts(ra, tp),
                           uint32_t(ra.m5_draft_vocab_limit));
        auto pfx = m5_make_prefix_cache(ra, g2w, eng, 0, g);
        std::unique_ptr<ServingEngine> srv;
        auto vp = init_m5_vision(ra, g2w, eng, 0, [&]() { if (srv) srv->wake_scheduler(); });
        Mistral5ModelBackend backend(eng, 0, tp, r0_c.get(), rpc, rpc_toks, tok_cap, pfx.get(), vp, gv != nullptr);
        auto cfg = make_m5_engine_cfg(ra, topo, max_slots, kv_cap, gv != nullptr);
        if (cfg.frontend.ckpt_dir.empty()) cfg.frontend.ckpt_dir = g2w;
        srv = std::make_unique<ServingEngine>(backend, *tok, *codec, vp, gv, cfg);
        run_dp_replica_bridge(*srv, data_fd, vis_fd, board->replicas[g], board->shutdown_req, g,
                              &g_m5_dp_sig_cnt, parent_pid);
        cleanup(/*is_error=*/false);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FATAL [mistral5 dp group %d]: %s\n", g, e.what());
        board->replicas[g].error.store(1u, std::memory_order_release);
        board->shutdown_req.store(1u, std::memory_order_release);
        if (vis_fd >= 0) ::close(vis_fd);
        if (data_fd >= 0) ::close(data_fd);
        cleanup(/*is_error=*/true);
        return 1;
    }
}

int run_m5_dp_server(ServerArgs& args, const DpTopologyPlan& topo) {
    const std::string g2w = m5_resolve_g2w(args);
    const std::string tek = m5_resolve_tekken(args, g2w);
    auto [tok, gv] = build_m5_guided_cow(args, tek);
    auto codec = make_mistral5_chat_codec();
    const int D = topo.dp_size;
    auto* board_mem = ::mmap(nullptr, sizeof(DpSharedBoard), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (board_mem == MAP_FAILED) return 1;
    auto* board = new (board_mem) DpSharedBoard();
    std::vector<int> p_fds(size_t(D), -1), c_fds(size_t(D), -1);
    int vis_p = -1, vis_c = -1;
    for (int g = 0; g < D; ++g) {
        int sv[2];
        if (::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) return 1;
        p_fds[size_t(g)] = sv[0]; c_fds[size_t(g)] = sv[1];
    }
    const std::string def_bundle = (std::filesystem::path(g2w).parent_path() / "mistral5_vision.bin").string();
    std::string vb;
    const bool use_hpu_vis = parse_hpu_vision_arg(args.vision_endpoint, def_bundle, vb);
    if (use_hpu_vis) {
        int sv[2];
        if (::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0) { vis_p = sv[0]; vis_c = sv[1]; }
    }
    g_m5_sig_stop.store(false, std::memory_order_release);
    m5_install_sig(SIGINT);
    m5_install_sig(SIGTERM);
    const int parent_pid = int(::getpid());
    std::vector<pid_t> pids;
    bool fork_failed = false;
    for (int g = 0; g < D; ++g) {
        const pid_t p = ::fork();
        if (p < 0) {
            std::fprintf(stderr, "FATAL [mistral5 dp]: fork failed for replica %d: %s\n", g, std::strerror(errno));
            fork_failed = true;
            break;
        }
        if (p == 0) {
            for (int k = 0; k < D; ++k) { ::close(p_fds[size_t(k)]); if (k != g) ::close(c_fds[size_t(k)]); }
            if (vis_p >= 0) ::close(vis_p);
            if (g != 0 && vis_c >= 0) { ::close(vis_c); vis_c = -1; }
            ::_exit(run_m5_dp_replica(args, topo, g, parent_pid, c_fds[size_t(g)], (g == 0) ? vis_c : -1, board, tok.get(), gv.get()));
        }
        pids.push_back(p);
    }
    for (int g = 0; g < D; ++g) ::close(c_fds[size_t(g)]);
    if (vis_c >= 0) ::close(vis_c);

    auto reap_dp_children = [&](int timeout_sec) -> int {
        int worst_rc = 0;
        const size_t n = pids.size();
        std::vector<bool> reaped(n, false);
        size_t alive = n;
        const auto t0 = std::chrono::steady_clock::now();
        const auto timeout_ms = std::chrono::milliseconds(int64_t(std::clamp(timeout_sec, 1, 120)) * 1000LL);
        const auto escalate_ms = std::chrono::milliseconds(int64_t(double(timeout_ms.count()) * 0.75));
        bool escalated_term = false;
        while (alive > 0) {
            for (size_t i = 0; i < n; ++i) {
                if (reaped[i] || pids[i] <= 0) continue;
                int st = 0;
                const pid_t wp = ::waitpid(pids[i], &st, WNOHANG);
                if (wp > 0) {
                    reaped[i] = true;
                    --alive;
                    if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) worst_rc = 1;
                }
            }
            if (alive == 0) break;
            const auto elapsed = std::chrono::steady_clock::now() - t0;
            if (!escalated_term && elapsed >= escalate_ms) {
                escalated_term = true;
                for (size_t i = 0; i < n; ++i) if (!reaped[i] && pids[i] > 0) ::kill(pids[i], SIGTERM);
            }
            if (elapsed >= timeout_ms) {
                for (size_t i = 0; i < n; ++i) if (!reaped[i] && pids[i] > 0) ::kill(pids[i], SIGKILL);
                for (size_t i = 0; i < n; ++i) {
                    if (reaped[i] || pids[i] <= 0) continue;
                    int st = 0;
                    while (::waitpid(pids[i], &st, 0) < 0 && errno == EINTR) {}
                    reaped[i] = true;
                    --alive;
                    if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) worst_rc = 1;
                }
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        return worst_rc;
    };

    // Wait for all D DP replicas to finish loading weights and mark ready before binding HTTP.
    bool all_ready = false;
    bool startup_failed = fork_failed;
    if (fork_failed) {
        board->shutdown_req.store(1u, std::memory_order_release);
    }
    while (!all_ready && !startup_failed) {
        if (g_m5_sig_stop.load(std::memory_order_acquire) ||
            board->shutdown_req.load(std::memory_order_acquire) != 0u) {
            startup_failed = true;
            break;
        }
        int ready_cnt = 0;
        for (int g = 0; g < D; ++g) {
            if (board->replicas[g].error.load(std::memory_order_acquire) != 0u) {
                startup_failed = true;
                break;
            }
            int st = 0;
            const pid_t wp = ::waitpid(pids[size_t(g)], &st, WNOHANG);
            if (wp > 0) {
                pids[size_t(g)] = -1;
                std::fprintf(stderr, "FATAL [mistral5 dp]: replica %d exited before ready\n", g);
                startup_failed = true;
                break;
            }
            if (board->replicas[g].ready.load(std::memory_order_acquire) != 0u) ++ready_cnt;
        }
        if (ready_cnt == D) {
            all_ready = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    if (startup_failed) {
        board->shutdown_req.store(1u, std::memory_order_release);
        for (int g = 0; g < D; ++g) {
            if (p_fds[size_t(g)] >= 0) { ::close(p_fds[size_t(g)]); p_fds[size_t(g)] = -1; }
        }
        if (vis_p >= 0) { ::close(vis_p); vis_p = -1; }
        (void)reap_dp_children(args.shutdown_timeout_sec);
        ::munmap(board_mem, sizeof(DpSharedBoard));
        return 1;
    }

    DpRouterConfig rc;
    rc.arch_name = "mistral5";
    rc.comm_backend = (topo.tp_size <= 1)
                          ? "single"
                          : ((m5_comm_opts(args, topo.tp_size).backend == CommBackendKind::Native) ? "native" : "hcl");
    rc.topo = topo; rc.slots_per_replica = std::clamp(args.max_slots, 1, 8);
    rc.kv_cap = std::max(args.max_seq_len, 2048); rc.use_hpu_vision_rpc = use_hpu_vis;
    rc.vision_primary_endpoint = args.vision_endpoint; rc.vision_fallback_endpoint = args.vision_fallback_endpoint;
    rc.vision_timeout_ms = args.vision_timeout_ms; rc.vision_hidden_dim = 3072u;
    rc.roce_sysfs_dir = args.roce_sysfs_dir;
    rc.roce_modules = args.modules;
    rc.code_pool_soft_bytes = 65ull << 20;
    rc.code_pool_hard_bytes = 75ull << 20;
    auto ec = make_m5_engine_cfg(args, topo, D * rc.slots_per_replica, rc.kv_cap, gv != nullptr);
    if (ec.frontend.ckpt_dir.empty()) ec.frontend.ckpt_dir = g2w;
    rc.frontend = ec.frontend;
    rc.frontend.max_queue = std::max(args.max_queue, rc.frontend.max_conc * 2);
    int http_rc = 1;
    {
        DpRouterServingBackend router(rc, *tok, *codec, gv.get(), p_fds, vis_p, board);
        http_rc = serve_http_until_signal(
            router, args, topo.label,
            [&]() { router.begin_drain(); },
            [&]() { router.shutdown(); },
            &board->shutdown_req);
        router.begin_drain();
        router.shutdown();
    }
    board->shutdown_req.store(1u, std::memory_order_release);
    const int child_worst = reap_dp_children(args.shutdown_timeout_sec);
    const int worst = (http_rc != 0) ? http_rc : child_worst;
    ::munmap(board_mem, sizeof(DpSharedBoard));
    return worst;
}

}  // namespace

int run_mistral5_server(ServerArgs& args) {
    m5_apply_env_defaults(args);
    const int W = args.modules.empty() ? 1 : int(args.modules.size());
    if (W != 1 && W != 2 && W != 4) {
        std::fprintf(stderr, "FATAL: mistral5 server requires 1, 2, or 4 modules (got %d)\n", W);
        return 2;
    }
    const DpTopologyPlan topo = m5_select_topology(args, W);
    args.profile = topo.profile;
    std::fprintf(stderr, "[g2m_server][mistral5] selected topology: %s (profile=%s, dp=%d, tp=%d, W=%d)\n",
                 topo.label.c_str(), topo.profile.c_str(), topo.dp_size, topo.tp_size, W);
    if (topo.dp_size > 1) return run_m5_dp_server(args, topo);
    if (W == 1) {
        try {
            return run_m5_http_rank(args, topo, 1, nullptr, nullptr, nullptr, 0, nullptr, nullptr);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "FATAL [mistral5 rank 0]: %s\n", e.what());
            return 1;
        }
    }

    const std::string g2w = m5_resolve_g2w(args);
    const std::string tek = m5_resolve_tekken(args, g2w);
    auto [tok, gv] = build_m5_guided_cow(args, tek);
    const std::string shm = "/g2m_m5_srv_" + std::to_string(::getpid());
    ShmCoord owner(shm, W, /*owner=*/true);
    const size_t tok_cap = size_t(std::max(args.max_seq_len, 2048));
    const size_t tok_b = tok_cap * sizeof(int32_t);
    void* rpc_mem = ::mmap(nullptr, sizeof(M5ServerRpc), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    void* tok_mem = ::mmap(nullptr, tok_b, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (rpc_mem == MAP_FAILED || tok_mem == MAP_FAILED) return 1;
    auto* rpc = new (rpc_mem) M5ServerRpc();
    auto* rpc_toks = static_cast<int32_t*>(tok_mem);

    SupervisorHooks hooks;
    hooks.log_prefix = "[g2m_server][mistral5]";
    hooks.run_child = [&](int r) -> int {
        if (r == 0) {
            ShmCoord c(shm, W, false);
            try { return run_m5_http_rank(args, topo, W, &c, rpc, rpc_toks, tok_cap, tok.get(), gv.get()); }
            catch (const std::exception& e) {
                std::fprintf(stderr, "FATAL [mistral5 rank 0]: %s\n", e.what());
                rpc->worker_error.store(1u, std::memory_order_release);
                rpc->shutdown_req.store(1u, std::memory_order_release);
                rpc->rank0_exited.store(1u, std::memory_order_release);
                c.signal_error();
                rpc->cmd = M5_CMD_QUIT; rpc->seq.fetch_add(1u, std::memory_order_release);
                return 1;
            }
        }
        return run_m5_worker_rank(args, r, W, args.modules[size_t(r)], shm, rpc, rpc_toks);
    };
    hooks.on_fork_failed = [&]() { rpc->shutdown_req.store(1u, std::memory_order_release); };
    hooks.on_signal = [&](int, bool) { rpc->shutdown_req.store(1u, std::memory_order_release); };
    hooks.on_child_exit = [&](int, int rc, bool, bool& started) {
        if (rc != 0 && !started) {
            started = true;
            rpc->worker_error.store(1u, std::memory_order_release);
            rpc->shutdown_req.store(1u, std::memory_order_release);
            owner.signal_error();
        }
    };
    const int rc = run_multi_rank_supervisor(W, args.shutdown_timeout_sec, hooks);
    ::munmap(tok_mem, tok_b);
    ::munmap(rpc_mem, sizeof(M5ServerRpc));
    return rc;
}

}  // namespace g2m
