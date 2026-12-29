// RL-P0-1 Silicon Gate: Zero-TPC-ABI pos_buf / tree_pos_buf isolation.
//
// Injects {0x54524545 at [16], 0x54524546 at [64]} via PDMA H2D into either
// sc_.pos_buf (proves RED sensitivity) or sc_.tree_pos_buf (proves GREEN 0-ULP isolation),
// and compares clean reference vs post-injection across:
//   (a) 4 B linear decode_step (logits bitwise 0-ULP + argmax) & B=1 linear verify
//   (b) B=2, B=4, B=8 linear verify (target_tokens bitwise)
//   (c) !use_c1_chain_commit_ commit + verify (linear commit + Branch-B tree commit + post-commit logits)
//   (d) interleaved tree verify (dspark_verify_c1_gen_tree) -> linear verify -> tree verify
//
// Prints code_pool_before, code_pool_after, code_pool_delta, evictions, synapse_free_bytes.
// Returns non-zero on ANY mismatch.

#include "g2m/direct_mme.hpp"
#include "g2m/dsv41_engine.hpp"
#include "g2m/ep_comm.hpp"
#include "g2m/graph.hpp"
#include "g2m/runtime.hpp"
#include "g2m/shm_coord.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

using namespace g2m;

namespace {

std::vector<int> parse_modules(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(std::stoi(tok));
    }
    return out;
}

struct Args {
    std::vector<int> modules = {0, 1, 2, 3};
    std::string weight_dir = "/dev/shm/g2m/dsv41_ep4";
    std::string ckpt_dir = "/mnt/dsv41/DeepSeek-V4.1-Flash";
    std::string engram_meta = "/dev/shm/g2m/engram_meta.bin";
    std::string engram_pack;
    double engram_cache_gb = 0.0;
    std::string mme_desc_dir = "./mme_descs";
    std::string scal_cfg;
    std::string comm_backend = "hcl";  // --comm-backend hcl|native (default hcl; native opt-in)
    std::string inject_target = "tree_pos_buf";  // "pos_buf" | "tree_pos_buf"
    int max_seq_len = 4096;
    int max_slots = 0;
    int tp_size = 0;
    bool kv_quant_sim = true;
};

struct Snapshot {
    std::vector<float> dec_logits;
    int32_t dec_tok = -1;
    std::vector<int32_t> lin_b1;
    std::vector<int32_t> lin_b2;
    std::vector<int32_t> lin_b4;
    std::vector<int32_t> lin_b8;
    std::vector<int32_t> commit_post_lin;
    std::vector<float> commit_post_logits;
    int32_t commit_post_tok = -1;
    std::vector<int32_t> il_tree1;
    std::vector<int32_t> il_lin;
    std::vector<int32_t> il_tree2;
};

bool eq_f32_bitwise(const std::vector<float>& a, const std::vector<float>& b, size_t& out_diffs, float& out_max_abs) {
    out_diffs = 0;
    out_max_abs = 0.0f;
    if (a.size() != b.size()) {
        out_diffs = std::max(a.size(), b.size());
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, &a[i], 4);
        std::memcpy(&ub, &b[i], 4);
        if (ua != ub) {
            ++out_diffs;
            const float d = std::fabs(a[i] - b[i]);
            if (d > out_max_abs) out_max_abs = d;
        }
    }
    return out_diffs == 0;
}

bool eq_i32(const std::vector<int32_t>& a, const std::vector<int32_t>& b, size_t& out_diffs) {
    out_diffs = 0;
    if (a.size() != b.size()) {
        out_diffs = std::max(a.size(), b.size());
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) ++out_diffs;
    }
    return out_diffs == 0;
}

int run_worker(const Args& args, int rank, int world_size, int module_id, const std::string& shm_name) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (!DirectRuntime::ensure_scal_config(args.scal_cfg)) {
        throw std::runtime_error("scal-g2m.json not found");
    }

    const CommBackendKind comm_kind =
        (args.comm_backend == "native") ? CommBackendKind::Native : CommBackendKind::Hcl;
    const bool init_hccl = (world_size <= 1) || (comm_kind != CommBackendKind::Native);
    const CommOptions comm_opts = make_comm_options(comm_kind, args.modules);
    ShmCoord coord(shm_name, world_size, /*owner=*/false);
    Device dev(module_id, init_hccl);
    Stream syn_st(dev);
    run_direct_anchor(dev, syn_st);

    DirectRuntime rt(dev);
    std::unique_ptr<EpCommunicator> comm, tp_comm, dp_comm;
    if (world_size > 1) {
        comm = std::make_unique<EpCommunicator>(dev, coord, rank, world_size, /*requested_tier=*/2,
                                                /*group_id=*/-1, comm_opts);
    }
    coord.barrier();
    if (world_size == 8 && args.tp_size == 4) {
        tp_comm = std::make_unique<EpCommunicator>(dev, coord, rank % 4, 4, 2, rank / 4, comm_opts);
        coord.barrier();
        dp_comm = std::make_unique<EpCommunicator>(dev, coord, rank / 4, 2, 2, rank % 4, comm_opts);
        coord.barrier();
    }
    if (rank == 0) {
        std::printf("[p0-posbuf] comm_backend=%s init_hccl=%d world=%d tp=%d\n",
                    args.comm_backend.c_str(), init_hccl ? 1 : 0, world_size, args.tp_size);
    }

    Dsv41Config cfg;
    cfg.weight_dir = args.weight_dir;
    cfg.ckpt_dir = args.ckpt_dir;
    cfg.engram_meta_path = args.engram_meta;
    cfg.engram_pack_path = args.engram_pack;
    cfg.engram_cache_gb = args.engram_cache_gb;
    cfg.mme_desc_dir = args.mme_desc_dir;
    cfg.world_size = world_size;
    cfg.rank = rank;
    cfg.tp_size = args.tp_size;
    cfg.kv_quant_sim = args.kv_quant_sim;
    cfg.max_seq_len = args.max_seq_len;
    cfg.max_slots = (args.max_slots > 0) ? args.max_slots : ((world_size == 4) ? 16 : 8);

    Dsv41Engine engine(cfg, dev, syn_st, rt, comm.get(), tp_comm.get(), dp_comm.get());
    // Force !use_c1_chain_commit_ before prepare_dspark_c1() so commit_plan / c1_tree_fixup_b bind sc_.pos_buf!
    engine.set_c1_chain_commit_for_test(false);

    const bool tp4 = engine.tp4_dense_enabled();
    const bool in_g0 = (engine.dp_rank() == 0);
    const bool copy_lg = in_g0 && (tp4 || (rank == 0));

    const uint64_t pos_addr = engine.pos_buf_dev_addr();
    const uint64_t tree_pos_addr = engine.tree_pos_buf_dev_addr();
    if (pos_addr == 0 || tree_pos_addr == 0 || tree_pos_addr < pos_addr + 1024ull || (tree_pos_addr & 255ull) != 0ull) {
        throw std::runtime_error("P0-1 invariant violation: pos_buf=" + std::to_string(pos_addr) +
                                 " tree_pos_buf=" + std::to_string(tree_pos_addr));
    }
    const bool inject_pos = (args.inject_target == "pos_buf");
    const bool inject_tree = (args.inject_target == "tree_pos_buf");
    if (!inject_pos && !inject_tree) {
        throw std::invalid_argument("--inject-target must be pos_buf or tree_pos_buf");
    }
    const uint64_t inject_addr = inject_pos ? pos_addr : tree_pos_addr;

    auto inject_magics = [&]() {
        const int32_t m_gen = kGenTreePosMagic;                       // 0x54524545
        const int32_t m_multi = SpecTreeTopology::kMultiTreePosMagic; // 0x54524546
        engine.pdma_h2d_for_test(inject_addr + 16ull * 4ull, &m_gen, 4u);
        engine.pdma_h2d_for_test(inject_addr + 64ull * 4ull, &m_multi, 4u);
    };

    auto make_prompt = [](int len, int salt) {
        std::vector<int32_t> p(static_cast<size_t>(len));
        for (int i = 0; i < len; ++i) p[static_cast<size_t>(i)] = 100 + ((i * 53 + salt * 17 + 7) % 4096);
        return p;
    };

    auto sync_tok = [&](int32_t& tok) {
        if (engine.dp_groups() <= 1) return;
        if (rank == 0) coord.board().bcast_i32[0] = tok;
        coord.barrier();
        tok = coord.board().bcast_i32[0];
        coord.barrier();
    };

    auto make_tree6 = [&](int32_t anchor, int pos0) {
        SpecTreeTopology tr{};
        tr.n_nodes = 6;
        tr.target_n = 6;
        tr.is_gen_tree = true;
        tr.tok[0] = anchor;
        tr.tok[1] = 301; tr.tok[2] = 302; tr.tok[3] = 303;
        tr.tok[4] = 401; tr.tok[5] = 402;
        tr.par[0] = -1; tr.par[1] = 0; tr.par[2] = 1; tr.par[3] = 2; tr.par[4] = 0; tr.par[5] = 4;
        tr.build_derived(pos0);
        return tr;
    };

    const int kPromptLen = 544;  // >512 so sparse indexer + SWA + r2 compressor all engage!
    const auto prompt = make_prompt(kPromptLen, 1);

    auto run_suite = [&](bool do_inject, Snapshot& out) {
        engine.prepare_dspark_c1();

        // (a) 4 B linear decode_step + B=1 linear verify
        engine.reset();
        auto pf = engine.prefill_slot(0, prompt, /*dp_mode=*/false, /*copy_logits=*/false);
        int32_t anchor = pf.next_token;
        sync_tok(anchor);
        if (do_inject) inject_magics();
        auto ds = engine.decode_step(anchor, kPromptLen, /*copy_logits=*/copy_lg);
        out.dec_tok = ds.next_token;
        out.dec_logits = std::move(ds.logits);

        engine.reset();
        pf = engine.prefill_slot(0, prompt, /*dp_mode=*/false, /*copy_logits=*/false);
        anchor = pf.next_token;
        sync_tok(anchor);
        int32_t toks6[6] = {anchor, 201, 202, 203, 204, 205};
        if (do_inject) inject_magics();
        out.lin_b1 = engine.dspark_verify_c1(toks6, kPromptLen, false, /*is_tree=*/false).target_tokens;

        // (b) B=2, B=4, B=8 linear verify
        for (int B : {2, 4, 8}) {
            if (B > cfg.max_slots) continue;
            engine.reset();
            std::vector<int32_t> sp(size_t(B), kPromptLen);
            std::vector<int32_t> t_batch(size_t(B) * 6, 0);
            for (int b = 0; b < B; ++b) {
                auto pb = make_prompt(kPromptLen, b + 10);
                auto pfb = engine.prefill_slot(b, pb, /*dp_mode=*/false, /*copy_logits=*/false);
                int32_t ab = pfb.next_token;
                t_batch[size_t(b * 6 + 0)] = ab;
                for (int k = 1; k < 6; ++k) t_batch[size_t(b * 6 + k)] = 500 + b * 10 + k;
            }
            if (do_inject) inject_magics();
            auto vr = engine.dspark_verify_batch(t_batch.data(), sp.data(), B);
            if (B == 2) out.lin_b2 = std::move(vr.target_tokens);
            if (B == 4) out.lin_b4 = std::move(vr.target_tokens);
            if (B == 8) out.lin_b8 = std::move(vr.target_tokens);
        }

        // (c) !use_c1_chain_commit_ commit + verify (linear commit + Branch-B tree commit + post-commit decode logits)
        engine.reset();
        pf = engine.prefill_slot(0, prompt, /*dp_mode=*/false, /*copy_logits=*/false);
        anchor = pf.next_token;
        sync_tok(anchor);
        int32_t c_toks6[6] = {anchor, 211, 212, 213, 214, 215};
        if (do_inject) inject_magics();
        (void)engine.dspark_verify_c1(c_toks6, kPromptLen, false, /*is_tree=*/false);
        engine.dspark_commit_c1(kPromptLen, 2);
        const int pos1 = kPromptLen + 2;
        int32_t next_toks6[6] = {212, 221, 222, 223, 224, 225};
        if (do_inject) inject_magics();
        (void)engine.dspark_verify_c1(next_toks6, pos1, false, /*is_tree=*/true);
        engine.dspark_commit_c1_tree(pos1, 2, /*branch=*/1);
        const int pos2 = pos1 + 2;
        int32_t post_toks6[6] = {224, 231, 232, 233, 234, 235};
        if (do_inject) inject_magics();
        out.commit_post_lin = engine.dspark_verify_c1(post_toks6, pos2, false, /*is_tree=*/false).target_tokens;
        auto cds = engine.decode_step(224, pos2, /*copy_logits=*/copy_lg);
        out.commit_post_tok = cds.next_token;
        out.commit_post_logits = std::move(cds.logits);

        // (d) interleaved tree verify -> linear verify -> tree verify
        engine.reset();
        pf = engine.prefill_slot(0, prompt, /*dp_mode=*/false, /*copy_logits=*/false);
        anchor = pf.next_token;
        sync_tok(anchor);
        auto tr1 = make_tree6(anchor, kPromptLen);
        if (do_inject) inject_magics();
        out.il_tree1 = engine.dspark_verify_c1_gen_tree(tr1, kPromptLen, false).target_tokens;
        int32_t lin_mid[6] = {anchor, 601, 602, 603, 604, 605};
        if (do_inject) inject_magics();
        out.il_lin = engine.dspark_verify_c1(lin_mid, kPromptLen, false, /*is_tree=*/false).target_tokens;
        if (do_inject) inject_magics();
        out.il_tree2 = engine.dspark_verify_c1_gen_tree(tr1, kPromptLen, false).target_tokens;
    };

    const uint64_t code_pool_before = engine.hbm_breakdown().code_pool_used_bytes;
    const uint64_t ev_before = engine.code_pool_eviction_count();

    Snapshot clean_ref, injected;
    run_suite(/*do_inject=*/false, clean_ref);
    const uint64_t code_pool_mid = engine.hbm_breakdown().code_pool_used_bytes;
    run_suite(/*do_inject=*/true, injected);

    const uint64_t code_pool_after = engine.hbm_breakdown().code_pool_used_bytes;
    const uint64_t code_pool_delta = code_pool_after - code_pool_mid;
    const uint64_t evictions = engine.code_pool_eviction_count() - ev_before;
    const uint64_t synapse_free_bytes = engine.synapse_free_bytes_for_test();

    int mismatches = 0;
    auto check_vec = [&](const char* label, const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
        size_t diffs = 0;
        const bool ok = eq_i32(a, b, diffs);
        if (!ok) ++mismatches;
        if (rank == 0) {
            std::printf("  [RL-P0-1] %-24s: %s (diffs=%zu/%zu)\n", label, ok ? "PASS" : "FAIL", diffs, a.size());
        }
    };
    auto check_f32 = [&](const char* label, const std::vector<float>& a, const std::vector<float>& b,
                         int32_t ta, int32_t tb) {
        size_t diffs = 0;
        float max_abs = 0.0f;
        const bool ok = eq_f32_bitwise(a, b, diffs, max_abs) && (ta == tb);
        if (!ok) ++mismatches;
        if (rank == 0) {
            std::printf("  [RL-P0-1] %-24s: %s (logit_diffs=%zu/%zu max_abs=%.6g argmax=%d vs %d)\n",
                        label, ok ? "PASS" : "FAIL", diffs, a.size(), double(max_abs), ta, tb);
        }
    };

    if (rank == 0) {
        std::printf("\n=== RL-P0-1 pos_buf Isolation (target=%s, pos_buf=0x%llx, tree_pos_buf=0x%llx) ===\n",
                    args.inject_target.c_str(),
                    static_cast<unsigned long long>(pos_addr),
                    static_cast<unsigned long long>(tree_pos_addr));
    }
    if (copy_lg) {
        check_f32("(a) decode_4B_logits", clean_ref.dec_logits, injected.dec_logits,
                  clean_ref.dec_tok, injected.dec_tok);
    } else if (clean_ref.dec_tok != injected.dec_tok) {
        ++mismatches;
    }
    check_vec("(a) linear_verify_B1", clean_ref.lin_b1, injected.lin_b1);
    if (!clean_ref.lin_b2.empty()) check_vec("(b) linear_verify_B2", clean_ref.lin_b2, injected.lin_b2);
    if (!clean_ref.lin_b4.empty()) check_vec("(b) linear_verify_B4", clean_ref.lin_b4, injected.lin_b4);
    if (!clean_ref.lin_b8.empty()) check_vec("(b) linear_verify_B8", clean_ref.lin_b8, injected.lin_b8);
    check_vec("(c) commit_post_lin", clean_ref.commit_post_lin, injected.commit_post_lin);
    if (copy_lg) {
        check_f32("(c) commit_post_logits", clean_ref.commit_post_logits, injected.commit_post_logits,
                  clean_ref.commit_post_tok, injected.commit_post_tok);
    } else if (clean_ref.commit_post_tok != injected.commit_post_tok) {
        ++mismatches;
    }
    check_vec("(d) il_tree1", clean_ref.il_tree1, injected.il_tree1);
    check_vec("(d) il_lin", clean_ref.il_lin, injected.il_lin);
    check_vec("(d) il_tree2", clean_ref.il_tree2, injected.il_tree2);

    if (rank == 0) {
        std::printf("  code_pool_before=%llu\n", static_cast<unsigned long long>(code_pool_before));
        std::printf("  code_pool_after=%llu\n", static_cast<unsigned long long>(code_pool_after));
        std::printf("  code_pool_delta=%llu\n", static_cast<unsigned long long>(code_pool_delta));
        std::printf("  evictions=%llu\n", static_cast<unsigned long long>(evictions));
        std::printf("  synapse_free_bytes=%llu\n", static_cast<unsigned long long>(synapse_free_bytes));
        std::printf("  RESULT=%s (mismatches=%d)\n", (mismatches == 0) ? "PASS" : "FAIL", mismatches);
    }
    coord.barrier();
    return (mismatches == 0) ? 0 : 2;
}

}  // namespace

int main(int argc, char** argv) {
    Args args;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--modules" && i + 1 < argc) {
            args.modules = parse_modules(argv[++i]);
        } else if (a == "--weights" && i + 1 < argc) {
            args.weight_dir = argv[++i];
        } else if (a == "--ckpt" && i + 1 < argc) {
            args.ckpt_dir = argv[++i];
        } else if (a == "--engram-meta" && i + 1 < argc) {
            args.engram_meta = argv[++i];
        } else if (a == "--engram-pack" && i + 1 < argc) {
            args.engram_pack = argv[++i];
        } else if (a == "--engram-cache-gb" && i + 1 < argc) {
            args.engram_cache_gb = std::atof(argv[++i]);
        } else if (a == "--mme-desc" && i + 1 < argc) {
            args.mme_desc_dir = argv[++i];
        } else if (a == "--scal-cfg" && i + 1 < argc) {
            args.scal_cfg = argv[++i];
        } else if (a == "--inject-target" && i + 1 < argc) {
            args.inject_target = argv[++i];
        } else if (a == "--max-seq-len" && i + 1 < argc) {
            args.max_seq_len = std::atoi(argv[++i]);
        } else if (a == "--max-slots" && i + 1 < argc) {
            args.max_slots = std::atoi(argv[++i]);
        } else if (a == "--tp-size" && i + 1 < argc) {
            args.tp_size = std::atoi(argv[++i]);
        } else if (a == "--kv-quant-sim" && i + 1 < argc) {
            args.kv_quant_sim = (std::atoi(argv[++i]) != 0);
        } else if (a == "--comm-backend") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "--comm-backend requires hcl|native\n");
                return 1;
            }
            std::string v = argv[++i];
            for (char& c : v) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (v != "hcl" && v != "native") {
                std::fprintf(stderr, "Invalid --comm-backend '%s' (expected hcl|native)\n", v.c_str());
                return 1;
            }
            args.comm_backend = v;
        } else {
            std::fprintf(stderr, "Unknown arg: %s\n", a.c_str());
            return 1;
        }
    }

    const int W = int(args.modules.size());
    const std::string shm_name = "/g2m_p0_posbuf_" + std::to_string(::getpid());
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
