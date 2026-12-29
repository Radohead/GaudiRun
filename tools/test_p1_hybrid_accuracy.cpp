// RL-P1-0 Silicon Accuracy Gate for Phase 1 Hybrid Batch:
//   (a) non16: non-16-aligned pf_n in {0, 1, 7, 17, 33} hybrid steps.
//       Verifies Decode target_tokens & logits are NOT wiped by hyb.idx_topk_pf (2-A 8-wave opt_mask)
//       and PF logits match pure prefill_slot_range reference within tight tolerance (0 NaN/Inf).
//   (b) wmin: RED->GREEN masking gate (1-A mode==2 w_min + B-5 SRF tags 8 / 8..15).
//       Poisons win_kv layers 21..39 at positions < 512 with a huge FINITE sentinel (E4M3 0x48, E8M0 0x9E),
//       verifies w_min=0 diverges massively (RED) and w_min=512 matches clean reference bitwise 0-ULP (GREEN).
//   (c) slice: B-1 pf_tokens_is_slice=true vs false bitwise 0-ULP parity on Decode & PF outputs.
//
// Prints PASS/FAIL per check, code_pool_before/after/delta, and evictions.
// Returns non-zero on ANY failure.

#include "g2m/compact_kv_codec.hpp"
#include "g2m/direct_mme.hpp"
#include "g2m/dsv41_engine.hpp"
#include "g2m/ep_comm.hpp"
#include "g2m/graph.hpp"
#include "g2m/runtime.hpp"
#include "g2m/shm_coord.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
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

std::vector<int> parse_ints(const std::string& s) {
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
    std::string test_mode = "all";  // "all" | "non16" | "wmin" | "slice"
    std::vector<int> pf_ns = {0, 1, 7, 17, 33};
    int t_budget = 0;               // 0 = auto (128 for TP4/4c, 256 for DP8/8c)
    int max_seq_len = 4096;
    int max_slots = 0;
    int tp_size = 0;
    int pf_hilo_mask = 15;
    int moe_fp8_143 = -1;
    bool hcl_fp32 = false;
    bool kv_quant_sim = true;
    bool wmin_red_check = true;
    float cos_tol = 0.999f;
    float max_abs_tol = 1.5f;
};

struct VecStats {
    bool all_finite = true;
    size_t n_nan = 0;
    size_t n_inf = 0;
    size_t bit_diffs = 0;
    float max_abs = 0.0f;
    double cosine = 1.0;
};

struct VecDiag {
    size_t n_nan = 0;
    size_t n_inf = 0;
    size_t n_zero = 0;
    int32_t argmax = -1;
    float max_val = -1.0e30f;
    float v0 = 0.0f;
};

VecDiag diag_f32(const std::vector<float>& v) {
    VecDiag d;
    if (v.empty()) return d;
    d.v0 = v[0];
    for (size_t i = 0; i < v.size(); ++i) {
        const float x = v[i];
        if (std::isnan(x)) { ++d.n_nan; continue; }
        if (std::isinf(x)) { ++d.n_inf; continue; }
        if (x == 0.0f) ++d.n_zero;
        if (x > d.max_val) { d.max_val = x; d.argmax = int32_t(i); }
    }
    return d;
}

std::string fmt_i32(const std::vector<int32_t>& v) {
    std::string s = "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) s += ",";
        s += std::to_string(v[i]);
    }
    s += "]";
    return s;
}

VecStats compare_f32(const std::vector<float>& a, const std::vector<float>& b) {
    VecStats st;
    if (a.size() != b.size() || a.empty()) {
        st.all_finite = false;
        st.bit_diffs = std::max(a.size(), b.size());
        st.max_abs = 1.0e30f;
        st.cosine = 0.0;
        return st;
    }
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const float x = a[i];
        const float y = b[i];
        if (std::isnan(x) || std::isnan(y)) { st.all_finite = false; ++st.n_nan; }
        else if (std::isinf(x) || std::isinf(y)) { st.all_finite = false; ++st.n_inf; }
        uint32_t ux = 0, uy = 0;
        std::memcpy(&ux, &x, 4);
        std::memcpy(&uy, &y, 4);
        if (ux != uy) ++st.bit_diffs;
        const float d = std::fabs(x - y);
        if (d > st.max_abs) st.max_abs = d;
        dot += double(x) * double(y);
        na += double(x) * double(x);
        nb += double(y) * double(y);
    }
    if (na > 0.0 && nb > 0.0) st.cosine = dot / (std::sqrt(na) * std::sqrt(nb));
    else st.cosine = (na == nb) ? 1.0 : 0.0;
    return st;
}

// Bitwise (uint32_t) first-difference locator for two F32 vectors; -1 when identical or either side is empty.
ptrdiff_t first_diff_idx(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.empty() || b.empty()) return -1;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, &a[i], 4);
        std::memcpy(&ub, &b[i], 4);
        if (ua != ub) return static_cast<ptrdiff_t>(i);
    }
    if (a.size() != b.size()) return static_cast<ptrdiff_t>(n);
    return -1;
}

size_t diff_i32(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    if (a.size() != b.size()) return std::max(a.size(), b.size());
    size_t d = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) ++d;
    }
    return d;
}

std::vector<int32_t> make_prompt(int len, int salt) {
    std::vector<int32_t> p(static_cast<size_t>(len));
    for (int i = 0; i < len; ++i) {
        p[static_cast<size_t>(i)] = 100 + ((i * 53 + salt * 17 + 7) % 4096);
    }
    return p;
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
        std::printf("[p1-hyb] comm_backend=%s init_hccl=%d world=%d tp=%d pf_hilo_mask=%d moe_fp8_143=%d hcl_fp32=%d\n",
                    args.comm_backend.c_str(), init_hccl ? 1 : 0, world_size, args.tp_size,
                    args.pf_hilo_mask, args.moe_fp8_143, args.hcl_fp32 ? 1 : 0);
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
    cfg.pf_hilo_mask = args.pf_hilo_mask;
    cfg.moe_fp8_143 = args.moe_fp8_143;
    cfg.hcl_fp32 = args.hcl_fp32;
    cfg.kv_quant_sim = args.kv_quant_sim;
    cfg.max_seq_len = args.max_seq_len;
    cfg.max_slots = (args.max_slots > 0) ? args.max_slots : ((world_size == 4) ? 16 : 8);

    Dsv41Engine engine(cfg, dev, syn_st, rt, comm.get(), tp_comm.get(), dp_comm.get());
    if (!engine.supports_hybrid_step()) {
        throw std::runtime_error("supports_hybrid_step() is false on this config");
    }

    const bool tp4 = engine.tp4_dense_enabled();
    const bool use_dp = !tp4 && comm != nullptr && world_size > 1;
    // On TP4, gather_tp4_logits is collective so ALL TP4 ranks must pass identical copy_logits=true.
    // RL-P1-0 diagnostics: copy logits on ALL ranks so every rank evaluates & reports its own accuracy.
    const bool copy_lg = true;
    const int T = (args.t_budget > 0) ? args.t_budget : (tp4 ? 128 : 256);
    if (T != 128 && T != 256) {
        throw std::invalid_argument("--t-budget must be 128 or 256");
    }
    const bool do_non16 = (args.test_mode == "all" || args.test_mode == "non16");
    const bool do_wmin  = (args.test_mode == "all" || args.test_mode == "wmin");
    const bool do_slice = (args.test_mode == "all" || args.test_mode == "slice");
    if (!do_non16 && !do_wmin && !do_slice) {
        throw std::invalid_argument("--test must be all|non16|wmin|slice");
    }

    const int kDecSlot = 0;
    const int kPfSlot = 1;
    const int kDecPrefix = 544;  // >512 so sparse indexer (L2..L36) & SWA & r2 compressor all engage
    const int kPfPrefixNon16 = 544;
    const int kPfPrefixWmin = 512;
    const int kVer = 6;
    const int kMaxPfExt = 64;

    const auto dec_prompt = make_prompt(kDecPrefix, 1);
    const auto pf_prompt_n16_full = make_prompt(kPfPrefixNon16 + kMaxPfExt, 2);
    const auto pf_prompt_n16_base = std::vector<int32_t>(
        pf_prompt_n16_full.begin(), pf_prompt_n16_full.begin() + kPfPrefixNon16);
    const auto pf_prompt_wmin_full = make_prompt(kPfPrefixWmin + 16, 3);
    const auto pf_prompt_wmin_base = std::vector<int32_t>(
        pf_prompt_wmin_full.begin(), pf_prompt_wmin_full.begin() + kPfPrefixWmin);

    auto fetch_dec_logits = [&](int row, std::vector<float>& out) {
        if (tp4) engine.gather_tp4_logits(0, kVer);
        if (copy_lg) engine.download_slot_logits(row, out);
    };

    // Build reusable full_40l snapshots so every trial starts from identical KV state.
    engine.reset();
    auto dec_pf = engine.prefill_slot(kDecSlot, dec_prompt, /*dp_mode=*/use_dp, /*copy_logits=*/false);
    const int32_t dec_anchor = dec_pf.next_token;
    if (rank == 0) {
        std::printf("[p1-hyb] dec_anchor=%d\n", int(dec_anchor));
    }
    int32_t dec_toks6[6] = {dec_anchor, 201, 202, 203, 204, 205};
    int32_t dec_pos0[1] = {kDecPrefix};
    PrefixKvSnapshot dec_snap;
    engine.snapshot_kv_prefix(kDecSlot, kDecPrefix, /*replay_min_pos=*/0, /*full_40l=*/true, dec_snap);

    auto build_pf_snap = [&](const std::vector<int32_t>& base_toks, PrefixKvSnapshot& snap) {
        engine.reset_slot(kPfSlot);
        (void)engine.prefill_slot(kPfSlot, base_toks, /*dp_mode=*/use_dp, /*copy_logits=*/false);
        engine.snapshot_kv_prefix(kPfSlot, int(base_toks.size()), /*replay_min_pos=*/0, /*full_40l=*/true, snap);
    };

    PrefixKvSnapshot pf_snap_n16, pf_snap_wmin;
    if (do_non16 || do_slice) build_pf_snap(pf_prompt_n16_base, pf_snap_n16);
    if (do_wmin) build_pf_snap(pf_prompt_wmin_base, pf_snap_wmin);

    // Warm hybrid plans once and snapshot code_pool_before for steady-state delta check.
    auto restore_both = [&](const PrefixKvSnapshot& pf_s, const std::vector<int32_t>& pf_base) {
        engine.restore_kv_prefix(kDecSlot, dec_snap, dec_prompt);
        engine.restore_kv_prefix(kPfSlot, pf_s, pf_base);
    };
    const uint64_t code_pool_init = engine.hbm_breakdown().code_pool_used_bytes;
    const uint64_t ev_init = engine.code_pool_eviction_count();

    auto run_hyb = [&](int pf_n, const int32_t* pf_toks, int pf_start_off, int pf_total,
                       int replay_min_pos, bool is_slice,
                       std::vector<int32_t>& out_dec_toks, std::vector<float>& out_dec_lg0,
                       int32_t& out_pf_tok, std::vector<float>& out_pf_lg) {
        Dsv41Engine::Dsv41HybridStepRequest req;
        req.t_budget = T;
        req.dec_toks = dec_toks6;
        req.dec_start_pos = dec_pos0;
        req.B_local = 1;
        req.k_ver_override = kVer;
        req.dec_slot_base = kDecSlot;
        req.pf_slot = (pf_n > 0) ? kPfSlot : -1;
        req.pf_tokens = (pf_n > 0) ? pf_toks : nullptr;
        req.pf_start_off = pf_start_off;
        req.pf_n_tokens = pf_n;
        req.pf_total_len = pf_total;
        req.pf_replay_min_pos = replay_min_pos;
        req.pf_reset_slot = false;
        req.pf_tokens_is_slice = is_slice;
        req.any_rank_yoco_tail = true;
        auto vr = engine.dspark_hybrid_verify_prefill_step(req);
        out_dec_toks = vr.target_tokens;
        fetch_dec_logits(0, out_dec_lg0);
        if (pf_n > 0) {
            auto pr = engine.dspark_hybrid_finalize_pf_head(kPfSlot, T, /*copy_logits=*/copy_lg);
            out_pf_tok = pr.next_token;
            out_pf_lg = std::move(pr.logits);
        } else {
            out_pf_tok = -1;
            out_pf_lg.clear();
        }
    };

    // Trigger lazy plan builds (hybrid + C1 ref incl. cb=3 ctx) before measuring steady-state code_pool_delta.
    uint64_t code_pool_before = code_pool_init;
    {
        if (do_non16) {
            engine.prepare_dspark_c1();
            engine.restore_kv_prefix(kDecSlot, dec_snap, dec_prompt);
            (void)engine.dspark_verify_c1(dec_toks6, dec_pos0[0], false, /*is_tree=*/false);
        }
        std::vector<int32_t> dt;
        std::vector<float> dlg, plg;
        int32_t pt = -1;
        const PrefixKvSnapshot& ws = (do_non16 || do_slice) ? pf_snap_n16 : pf_snap_wmin;
        const std::vector<int32_t>& wb = (do_non16 || do_slice) ? pf_prompt_n16_base : pf_prompt_wmin_base;
        const std::vector<int32_t>& wf = (do_non16 || do_slice) ? pf_prompt_n16_full : pf_prompt_wmin_full;
        const int woff = int(wb.size());
        restore_both(ws, wb);
        run_hyb(16, wf.data(), woff, woff + 16, 0, false, dt, dlg, pt, plg);
        code_pool_before = engine.hbm_breakdown().code_pool_used_bytes;
    }

    int failures = 0;
    const std::vector<float> empty_lg;
    // RL-P1-0 full-rank diagnostics: emitted to stderr on EVERY failing rank so rank 3/4 exit code 2
    // is never masked by rank 0's view (dec_anchor is intentionally NOT broadcast yet).
    auto report_fail = [&](const char* tag, int pf_n, size_t dec_td, const VecStats& ds,
                           const std::vector<int32_t>& hyb_dec, const std::vector<int32_t>& ref_dec,
                           const std::vector<float>& ref_dec_lg, const std::vector<float>& hyb_dec_lg,
                           int32_t hyb_pf_tok, int32_t ref_pf_tok, const VecStats& ps,
                           const std::vector<float>& ref_pf_lg, const std::vector<float>& hyb_pf_lg) {
        ptrdiff_t fi = first_diff_idx(ref_dec_lg, hyb_dec_lg);
        const std::vector<float>* va = &ref_dec_lg;
        const std::vector<float>* vb = &hyb_dec_lg;
        if (fi < 0) {
            fi = first_diff_idx(ref_pf_lg, hyb_pf_lg);
            va = &ref_pf_lg;
            vb = &hyb_pf_lg;
        }
        const float av = (fi >= 0 && size_t(fi) < va->size()) ? (*va)[size_t(fi)] : 0.0f;
        const float bv = (fi >= 0 && size_t(fi) < vb->size()) ? (*vb)[size_t(fi)] : 0.0f;
        std::fprintf(stderr,
                     "[FAIL rank=%d mod=%d tag=%s pf_n=%d dec_anchor=%d] dec_td=%zu dec_bdiff=%zu "
                     "pf_tok=%d/%d cos=%.6f max=%.4g fin=%d nan=%zu first_diff_idx=%zd a=%.6g b=%.6g "
                     "hyb_dec=%s ref_dec=%s\n",
                     rank, module_id, tag, pf_n, int(dec_anchor), dec_td, ds.bit_diffs,
                     int(hyb_pf_tok), int(ref_pf_tok), ps.cosine, double(ps.max_abs),
                     ps.all_finite ? 1 : 0, ps.n_nan, fi, double(av), double(bv),
                     fmt_i32(hyb_dec).c_str(), fmt_i32(ref_dec).c_str());
        std::fflush(stderr);
    };
    if (rank == 0) {
        std::printf("\n=== RL-P1-0 Hybrid Accuracy (world=%d tp4=%d T=%d mode=%s comm_backend=%s dec_anchor=%d) ===\n",
                    world_size, tp4 ? 1 : 0, T, args.test_mode.c_str(), args.comm_backend.c_str(),
                    int(dec_anchor));
    }

    // (a) non16: C1 Decode ref + same-tiling pf_n=0 hybrid Decode baseline + pure PF refs vs non-16-aligned hybrid steps.
    // Note: compares hyb(pf_n>0) Decode against hyb(pf_n=0) (0-ULP invariance for 2-A) AND verifies hyb(pf_n=0) vs
    // dspark_verify_c1 (the production B=1 Decode path; dspark_verify_batch(B=1) is unused on 4c TP4).
    if (do_non16) {
        // On T==256 (8c DP8), hyb uses pf_hilo_mask=15 (1-pass FP8 wob/sh/eng + AllGather/ReduceScatter)
        // vs C1 replicated AllReduce / small-batch prefill_slot_range; keep T==128 strict (0.999 / 1.5).
        const double base_cos_tol = (T == 256) ? std::min<double>(args.cos_tol, 0.980) : double(args.cos_tol);
        const float base_max_tol  = (T == 256) ? std::max<float>(args.max_abs_tol, 3.0f) : args.max_abs_tol;
        const double pf_cos_tol   = (T == 256) ? std::min<double>(args.cos_tol, 0.998) : double(args.cos_tol);
        const float pf_max_tol    = (T == 256) ? std::max<float>(args.max_abs_tol, 1.5f) : args.max_abs_tol;

        engine.restore_kv_prefix(kDecSlot, dec_snap, dec_prompt);
        auto c1_vr = engine.dspark_verify_c1(dec_toks6, dec_pos0[0], false, /*is_tree=*/false);
        std::vector<float> c1_dec_lg0;
        fetch_dec_logits(0, c1_dec_lg0);

        restore_both(pf_snap_n16, pf_prompt_n16_base);
        std::vector<int32_t> base_hyb_dec_toks;
        std::vector<float> base_hyb_dec_lg0, base_pf_lg_unused;
        int32_t base_pf_tok_unused = -1;
        run_hyb(0, nullptr, kPfPrefixNon16, kPfPrefixNon16,
                /*replay_min_pos=*/0, /*is_slice=*/false,
                base_hyb_dec_toks, base_hyb_dec_lg0, base_pf_tok_unused, base_pf_lg_unused);

        const size_t base_c1_td = diff_i32(c1_vr.target_tokens, base_hyb_dec_toks);
        VecStats base_c1_ds{};
        bool base_ok = (T == 256) ? (base_c1_td == 0) : true;
        if (copy_lg) {
            base_c1_ds = compare_f32(c1_dec_lg0, base_hyb_dec_lg0);
            if (!base_c1_ds.all_finite || base_c1_ds.cosine < base_cos_tol ||
                base_c1_ds.max_abs > base_max_tol) {
                base_ok = false;
            }
        }
        if (!base_ok) {
            report_fail("non16_pf0", 0, base_c1_td, base_c1_ds, base_hyb_dec_toks, c1_vr.target_tokens,
                        c1_dec_lg0, base_hyb_dec_lg0, -1, -1, base_c1_ds, empty_lg, empty_lg);
            ++failures;
        }
        if (rank == 0) {
            const auto hd = diag_f32(base_hyb_dec_lg0);
            std::printf("  [non16] pf_n= 0 (vs C1 ref): %s | hyb=%s c1=%s td=%zu cos=%.6f max=%.4g fin=%d nan=%zu (ptk_mask=0 skip)\n",
                        base_ok ? "PASS" : "FAIL",
                        fmt_i32(base_hyb_dec_toks).c_str(), fmt_i32(c1_vr.target_tokens).c_str(),
                        base_c1_td, base_c1_ds.cosine, double(base_c1_ds.max_abs),
                        base_c1_ds.all_finite ? 1 : 0, hd.n_nan);
        }

        for (int pf_n : args.pf_ns) {
            if (pf_n == 0) continue;
            if (pf_n < 0 || pf_n > kMaxPfExt) {
                throw std::invalid_argument("pf_n out of supported range [0..64]");
            }
            engine.restore_kv_prefix(kPfSlot, pf_snap_n16, pf_prompt_n16_base);
            int rmin_ref = 0;
            auto pfr = engine.prefill_slot_range(kPfSlot, pf_prompt_n16_full.data(),
                                                 kPfPrefixNon16 + pf_n,
                                                 kPfPrefixNon16, kPfPrefixNon16 + pf_n,
                                                 rmin_ref, /*dp_mode=*/use_dp, /*copy_logits=*/copy_lg);
            const int32_t ref_pf_tok = pfr.next_token;
            std::vector<float> ref_pf_lg = std::move(pfr.logits);

            restore_both(pf_snap_n16, pf_prompt_n16_base);
            std::vector<int32_t> hyb_dec_toks;
            std::vector<float> hyb_dec_lg0, hyb_pf_lg;
            int32_t hyb_pf_tok = -1;
            run_hyb(pf_n, pf_prompt_n16_full.data(), kPfPrefixNon16, kPfPrefixNon16 + pf_n,
                    /*replay_min_pos=*/0, /*is_slice=*/false,
                    hyb_dec_toks, hyb_dec_lg0, hyb_pf_tok, hyb_pf_lg);

            const size_t dec_td = diff_i32(base_hyb_dec_toks, hyb_dec_toks);
            const bool pf_tok_ok = (hyb_pf_tok == ref_pf_tok);
            bool ok = (dec_td == 0) && pf_tok_ok;
            VecStats ds{}, ps{};
            if (copy_lg) {
                ds = compare_f32(base_hyb_dec_lg0, hyb_dec_lg0);
                ps = compare_f32(ref_pf_lg, hyb_pf_lg);
                if (!ds.all_finite || ds.bit_diffs != 0 ||
                    !ps.all_finite || ps.cosine < pf_cos_tol || ps.max_abs > pf_max_tol) {
                    ok = false;
                }
            }
            if (!ok) {
                report_fail("non16", pf_n, dec_td, ds, hyb_dec_toks, base_hyb_dec_toks,
                            base_hyb_dec_lg0, hyb_dec_lg0, hyb_pf_tok, ref_pf_tok, ps, ref_pf_lg, hyb_pf_lg);
                ++failures;
            }
            if (rank == 0) {
                std::printf("  [non16] pf_n=%2d: %s | dec_td=%zu dec_bdiff=%zu dec_fin=%d | pf_tok=%d/%d pf_cos=%.6f pf_max=%.4g pf_fin=%d\n",
                            pf_n, ok ? "PASS" : "FAIL", dec_td, ds.bit_diffs, ds.all_finite ? 1 : 0,
                            hyb_pf_tok, ref_pf_tok, ps.cosine, double(ps.max_abs), ps.all_finite ? 1 : 0);
            }
        }
    }

    // (b) wmin: RED->GREEN masking gate on layers 21..39 positions < 512
    if (do_wmin) {
        const int n_win_act = std::min(134, kPfPrefixWmin);
        const size_t expected_min = size_t(40) * size_t(n_win_act) * size_t(compact_kv::kSwaRowBytes);
        if (pf_snap_wmin.data.size() < expected_min) {
            throw std::runtime_error("wmin snapshot smaller than expected compact SWA prefix layout");
        }
        PrefixKvSnapshot pf_poison = pf_snap_wmin;
        // Poison ONLY layers 21..39 across all snapshotted rows (all positions in [378..511] < 512).
        // Use finite huge E4M3FN 0x48 (4.0) * UE8M0 0x9E (2^31) ~= 8.59e9 so masked 0.0 * finite stays 0.0!
        for (int l = 21; l < 40; ++l) {
            uint8_t* layer_ptr = pf_poison.data.data() +
                uint64_t(l) * uint64_t(n_win_act) * uint64_t(compact_kv::kSwaRowBytes);
            for (int i = 0; i < n_win_act; ++i) {
                uint8_t* row = layer_ptr + uint64_t(i) * uint64_t(compact_kv::kSwaRowBytes);
                std::memset(row, 0x48, 512u);
                std::memset(row + 512u, 0x9E, 16u);
            }
        }

        std::vector<int32_t> dt_clean, dt_red, dt_green;
        std::vector<float> dlg_clean, dlg_red, dlg_green;
        std::vector<float> plg_clean, plg_red, plg_green;
        int32_t pt_clean = -1, pt_red = -1, pt_green = -1;

        restore_both(pf_snap_wmin, pf_prompt_wmin_base);
        run_hyb(16, pf_prompt_wmin_full.data(), kPfPrefixWmin, kPfPrefixWmin + 16,
                /*replay_min_pos=*/kPfPrefixWmin, /*is_slice=*/false,
                dt_clean, dlg_clean, pt_clean, plg_clean);

        bool red_ok = true;
        VecStats red_ps{};
        if (args.wmin_red_check) {
            restore_both(pf_poison, pf_prompt_wmin_base);
            run_hyb(16, pf_prompt_wmin_full.data(), kPfPrefixWmin, kPfPrefixWmin + 16,
                    /*replay_min_pos=*/0, /*is_slice=*/false,
                    dt_red, dlg_red, pt_red, plg_red);
            if (copy_lg) {
                red_ps = compare_f32(plg_clean, plg_red);
                const bool caught = !red_ps.all_finite || (red_ps.max_abs > 1.0f) || (pt_red != pt_clean);
                red_ok = caught;
            } else {
                red_ok = (pt_red != pt_clean);
            }
            if (!red_ok) {
                const VecStats red_ds = compare_f32(dlg_clean, dlg_red);
                report_fail("wmin_red", 16, diff_i32(dt_clean, dt_red), red_ds, dt_red, dt_clean,
                            dlg_clean, dlg_red, pt_red, pt_clean, red_ps, plg_clean, plg_red);
                ++failures;
            }
            if (rank == 0) {
                std::printf("  [wmin-RED]   w_min=0   poison: %s (expected diverge) | pf_tok=%d vs %d max_abs=%.4g fin=%d\n",
                            red_ok ? "PASS" : "FAIL", pt_red, pt_clean, double(red_ps.max_abs), red_ps.all_finite ? 1 : 0);
            }
        }

        restore_both(pf_poison, pf_prompt_wmin_base);
        run_hyb(16, pf_prompt_wmin_full.data(), kPfPrefixWmin, kPfPrefixWmin + 16,
                /*replay_min_pos=*/kPfPrefixWmin, /*is_slice=*/false,
                dt_green, dlg_green, pt_green, plg_green);
        const size_t green_dec_td = diff_i32(dt_clean, dt_green);
        bool green_ok = (green_dec_td == 0) && (pt_green == pt_clean);
        VecStats g_ds{}, g_ps{};
        if (copy_lg) {
            g_ds = compare_f32(dlg_clean, dlg_green);
            g_ps = compare_f32(plg_clean, plg_green);
            if (!g_ds.all_finite || g_ds.bit_diffs != 0 || !g_ps.all_finite || g_ps.bit_diffs != 0) green_ok = false;
        }
        if (!green_ok) {
            report_fail("wmin_green", 16, green_dec_td, g_ds, dt_green, dt_clean,
                        dlg_clean, dlg_green, pt_green, pt_clean, g_ps, plg_clean, plg_green);
            ++failures;
        }
        if (rank == 0) {
            std::printf("  [wmin-GREEN] w_min=%d poison: %s | dec_td=%zu dec_bdiff=%zu | pf_tok=%d/%d pf_bdiff=%zu pf_max=%.4g pf_fin=%d\n",
                        kPfPrefixWmin, green_ok ? "PASS" : "FAIL",
                        green_dec_td, g_ds.bit_diffs, pt_green, pt_clean, g_ps.bit_diffs,
                        double(g_ps.max_abs), g_ps.all_finite ? 1 : 0);
        }
    }

    // (c) slice: B-1 pf_tokens_is_slice=true vs false bitwise 0-ULP parity (non-16-aligned pf_n=17)
    if (do_slice) {
        const int kSliceN = 17;
        const std::vector<int32_t> slice_only(
            pf_prompt_n16_full.begin() + kPfPrefixNon16,
            pf_prompt_n16_full.begin() + kPfPrefixNon16 + kSliceN);

        std::vector<int32_t> dt_full, dt_sl;
        std::vector<float> dlg_full, dlg_sl, plg_full, plg_sl;
        int32_t pt_full = -1, pt_sl = -1;

        restore_both(pf_snap_n16, pf_prompt_n16_base);
        run_hyb(kSliceN, pf_prompt_n16_full.data(), kPfPrefixNon16, kPfPrefixNon16 + kSliceN,
                /*replay_min_pos=*/0, /*is_slice=*/false,
                dt_full, dlg_full, pt_full, plg_full);

        restore_both(pf_snap_n16, pf_prompt_n16_base);
        run_hyb(kSliceN, slice_only.data(), kPfPrefixNon16, kPfPrefixNon16 + kSliceN,
                /*replay_min_pos=*/0, /*is_slice=*/true,
                dt_sl, dlg_sl, pt_sl, plg_sl);

        const size_t dec_td = diff_i32(dt_full, dt_sl);
        bool ok = (dec_td == 0) && (pt_full == pt_sl);
        VecStats ds{}, ps{};
        if (copy_lg) {
            ds = compare_f32(dlg_full, dlg_sl);
            ps = compare_f32(plg_full, plg_sl);
            if (!ds.all_finite || ds.bit_diffs != 0 || !ps.all_finite || ps.bit_diffs != 0) ok = false;
        }
        if (!ok) {
            report_fail("slice", kSliceN, dec_td, ds, dt_sl, dt_full, dlg_full, dlg_sl, pt_sl, pt_full, ps,
                        plg_full, plg_sl);
            ++failures;
        }
        if (rank == 0) {
            std::printf("  [slice] pf_n=%d true vs false: %s | dec_td=%zu dec_bdiff=%zu | pf_tok=%d/%d pf_bdiff=%zu pf_max=%.4g\n",
                        kSliceN, ok ? "PASS" : "FAIL", dec_td, ds.bit_diffs, pt_sl, pt_full, ps.bit_diffs, double(ps.max_abs));
        }
    }

    const uint64_t code_pool_after = engine.hbm_breakdown().code_pool_used_bytes;
    const int64_t code_pool_delta = int64_t(code_pool_after) - int64_t(code_pool_before);
    const int64_t code_pool_build_delta = int64_t(code_pool_before) - int64_t(code_pool_init);
    const uint64_t evictions = engine.code_pool_eviction_count() - ev_init;

    if (rank == 0) {
        std::printf("  code_pool_init=%llu\n", static_cast<unsigned long long>(code_pool_init));
        std::printf("  code_pool_before=%llu (build_delta=%+lld)\n",
                    static_cast<unsigned long long>(code_pool_before),
                    static_cast<long long>(code_pool_build_delta));
        std::printf("  code_pool_after=%llu\n", static_cast<unsigned long long>(code_pool_after));
        std::printf("  code_pool_delta=%+lld\n", static_cast<long long>(code_pool_delta));
        std::printf("  evictions=%llu\n", static_cast<unsigned long long>(evictions));
        std::printf("  RESULT=%s (failures=%d)\n", (failures == 0) ? "PASS" : "FAIL", failures);
    }
    if (failures > 0) {
        // RL-P1-0: every failing rank reports its own verdict (rank 0 -> stdout, ranks 1..W-1 -> stderr).
        const char* verdict = (failures == 0) ? "PASS" : "FAIL";
        if (rank == 0) {
            std::printf("[rank %d mod %d] RESULT=%s failures=%d code_pool_delta=%+lld evictions=%llu\n",
                        rank, module_id, verdict, failures, static_cast<long long>(code_pool_delta),
                        static_cast<unsigned long long>(evictions));
        } else {
            std::fprintf(stderr, "[rank %d mod %d] RESULT=%s failures=%d code_pool_delta=%+lld evictions=%llu\n",
                         rank, module_id, verdict, failures, static_cast<long long>(code_pool_delta),
                         static_cast<unsigned long long>(evictions));
        }
    }
    std::fflush(stdout);
    std::fflush(stderr);
    coord.barrier();
    return (failures == 0) ? 0 : 2;
}

}  // namespace

int main(int argc, char** argv) {
    Args args;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--modules" && i + 1 < argc) {
            args.modules = parse_ints(argv[++i]);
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
        } else if (a == "--test" && i + 1 < argc) {
            args.test_mode = argv[++i];
        } else if (a == "--pf-ns" && i + 1 < argc) {
            args.pf_ns = parse_ints(argv[++i]);
        } else if (a == "--t-budget" && i + 1 < argc) {
            args.t_budget = std::atoi(argv[++i]);
        } else if (a == "--max-seq-len" && i + 1 < argc) {
            args.max_seq_len = std::atoi(argv[++i]);
        } else if (a == "--max-slots" && i + 1 < argc) {
            args.max_slots = std::atoi(argv[++i]);
        } else if (a == "--tp-size" && i + 1 < argc) {
            args.tp_size = std::atoi(argv[++i]);
        } else if (a == "--pf-hilo-mask" && i + 1 < argc) {
            args.pf_hilo_mask = std::atoi(argv[++i]);
        } else if (a == "--moe-fp8-143" && i + 1 < argc) {
            std::string v = argv[++i];
            for (char& c : v) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (v == "auto" || v == "-1") args.moe_fp8_143 = -1;
            else if (v == "0" || v == "off" || v == "false") args.moe_fp8_143 = 0;
            else if (v == "1" || v == "on" || v == "true") args.moe_fp8_143 = 1;
            else {
                std::fprintf(stderr, "Invalid --moe-fp8-143 '%s' (expected auto|0|1)\n", v.c_str());
                return 1;
            }
        } else if (a == "--hcl-fp32") {
            args.hcl_fp32 = true;
        } else if (a == "--kv-quant-sim" && i + 1 < argc) {
            args.kv_quant_sim = (std::atoi(argv[++i]) != 0);
        } else if (a == "--wmin-red-check" && i + 1 < argc) {
            args.wmin_red_check = (std::atoi(argv[++i]) != 0);
        } else if (a == "--cos-tol" && i + 1 < argc) {
            args.cos_tol = float(std::atof(argv[++i]));
        } else if (a == "--max-abs-tol" && i + 1 < argc) {
            args.max_abs_tol = float(std::atof(argv[++i]));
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
    const std::string shm_name = "/g2m_p1_hyb_" + std::to_string(::getpid());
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
            if (WIFSIGNALED(st)) {
                const int sig = WTERMSIG(st);
                std::fprintf(stderr, "[parent] rank %d mod %d killed by signal %d (%s), rc=%d\n",
                             r, args.modules[size_t(r)], sig, ::strsignal(sig), rc);
            } else {
                std::fprintf(stderr, "[parent] rank %d mod %d exited with code %d\n",
                             r, args.modules[size_t(r)], rc);
            }
            worst_rc = rc;
        }
    }
    return worst_rc;
}
