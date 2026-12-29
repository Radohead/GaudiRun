// Phase 4A W2 L1 silicon test: KV-ABI v2 equivalence suites (tools/kv_abi_v2_suites.hpp) on ONE real Gaudi2 module.
// Covers all 18 KV-ABI v2 kernels -- including the 11 FP8/MXFP4-convert kernels that libtpcsim 1.24.1 cannot execute --
// and compares every legacy configuration against v1 golden ELFs (real hardware executes udiv_4step correctly).
// Every region is surrounded by 4 KiB 0xA5 guard bands in HBM that must survive every launch (0 out-of-bounds bytes).
//
// Usage (g2m_4a only, through the launch wrapper):
//   bash tools/launch_g2m_4a.sh --allow-peer-external exec -- \
//     ./build/test_kv_abi_v2_device --module 0 [--v1-ref-dir=DIR] [--suite=legacy|fold|paged|all] [--obj-dir=DIR]
#include "g2m/direct_mme.hpp"
#include "g2m/graph.hpp"
#include "g2m/runtime.hpp"

#include "kv_abi_v2_suites.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace g2m_kvsuite;

constexpr size_t kGuard = 4096;
constexpr uint8_t kCanary = 0xA5;

g2m::DType dev_dtype(KDt d) {
    switch (d) {
        case KDt::F32: return g2m::DType::F32;
        case KDt::BF16: return g2m::DType::BF16;
        case KDt::I32: return g2m::DType::I32;
        default: return g2m::DType::U8;
    }
}

struct DevKvExec final : KExec {
    g2m::DirectRuntime& rt;
    std::vector<g2m::DeviceBuffer> bufs;
    std::vector<size_t> payload;

    DevKvExec(g2m::DirectRuntime& r, const g2m::Device& dev, const KImage& img) : rt(r) {
        std::vector<uint8_t> stage;
        for (const auto& reg : img.regions) {
            const size_t total = reg.payload + 2 * kGuard;
            g2m::DeviceBuffer b(dev, total);
            stage.assign(total, kCanary);
            std::memcpy(stage.data() + kGuard, reg.data(), reg.payload);
            rt.pdma_h2d_sync(stage.data(), b.address(), total);
            bufs.push_back(std::move(b));
            payload.push_back(reg.payload);
        }
    }

    void launch(const std::string& dir, const std::string& kernel, const KBinds& binds, const std::vector<uint32_t>& srfs,
                uint32_t grid, uint32_t tpcs) override {
        const uint64_t isa = rt.load_tpc_elf(dir + "/" + kernel + ".o");
        std::vector<g2m::DirectTpcTensor> ts;
        for (const auto& [r, k] : binds) {
            g2m::DirectTpcTensor t;
            t.addr = bufs[size_t(r)].address() + kGuard + k.va_offset;
            t.dtype = dev_dtype(k.dtype);
            t.dims = k.dims;
            for (int d = 0; d < 5; ++d) {
                t.sizes[d] = k.sizes[size_t(d)];
                t.strides[d] = k.strides[size_t(d)];
            }
            t.padding = k.padding;
            ts.push_back(t);
        }
        g2m::DirectPlan pl(rt);
        pl.add_tpc_grid(isa, ts, srfs, {grid, 1, 1, 1, 1}, 0, tpcs, -1, 0, -1);
        pl.prepare();
        pl.run();
    }

    void fetch(KImage& out) override {
        std::vector<uint8_t> stage;
        for (size_t i = 0; i < out.regions.size(); ++i) {
            const size_t total = payload[i] + 2 * kGuard;
            stage.assign(total, 0);
            rt.pdma_d2h_sync(bufs[i].address(), stage.data(), total);
            for (size_t g = 0; g < kGuard; ++g) {
                if (stage[g] != kCanary || stage[kGuard + payload[i] + g] != kCanary) {
                    throw std::runtime_error("device guard band corrupted around region #" + std::to_string(i) +
                                             " (out-of-bounds HBM write)");
                }
            }
            std::memcpy(out.regions[i].data(), stage.data() + kGuard, payload[i]);
        }
    }
};

struct DevKvBackend final : KBackend {
    g2m::DirectRuntime& rt;
    const g2m::Device& dev;
    DevKvBackend(g2m::DirectRuntime& r, const g2m::Device& d) : rt(r), dev(d) { udiv_ok = true; }
    std::unique_ptr<KExec> open(const KImage& img) override { return std::make_unique<DevKvExec>(rt, dev, img); }
};

void run_route_gate_eplb_silicon_suite(g2m::DirectRuntime& rt, const g2m::Device& dev, const std::string& obj_dir) {
    constexpr uint32_t E = 384u, K_top = 6u, e_loc = 100u;
    constexpr float route_scale = 1.5f;
    const uint64_t k_rge = rt.load_tpc_elf(obj_dir + "/dsv41_route_gate_eplb_gaudi2.o");

    auto f32_bits_u = [](float v) -> uint32_t {
        uint32_t u = 0;
        std::memcpy(&u, &v, 4);
        return u;
    };
    auto mk1 = [](uint64_t addr, g2m::DType dt, uint32_t s0) {
        g2m::DirectTpcTensor t;
        t.addr = addr;
        t.dtype = dt;
        t.dims = 1;
        t.sizes[0] = s0;
        return t;
    };
    auto mk2 = [](uint64_t addr, g2m::DType dt, uint32_t s0, uint32_t s1) {
        g2m::DirectTpcTensor t;
        t.addr = addr;
        t.dtype = dt;
        t.dims = 2;
        t.sizes[0] = s0;
        t.sizes[1] = s1;
        return t;
    };
    auto check_guards = [](const std::vector<uint8_t>& stage, size_t payload_bytes, const char* label) {
        for (size_t g = 0; g < kGuard; ++g) {
            if (stage[g] != kCanary || stage[kGuard + payload_bytes + g] != kCanary) {
                throw std::runtime_error(std::string("route_gate_eplb guard band corrupted: ") + label);
            }
        }
    };

    // Build realistic EPLB LUT covering n_rep in {1,2,4}, le in 0..99 (including 96..99), and -1
    std::vector<int32_t> lut(E, -1);
    for (uint32_t e = 0; e < E; ++e) {
        if ((e % 4u) == 0u) {
            lut[e] = int32_t((e / 4u) | (0u << 8) | (0u << 12));           // n_rep=1, le=0..95
        } else if (e == 1u || e == 5u || e == 9u || e == 13u) {
            lut[e] = int32_t((96u + (e / 4u)) | (1u << 8) | (1u << 12));   // n_rep=2, ord=1, le=96..99
        } else if ((e % 4u) == 1u) {
            lut[e] = int32_t(((e / 4u) & 0x5fu) | (1u << 8) | (0u << 12)); // n_rep=2, ord=0
        } else if (e == 2u || e == 10u || e == 18u || e == 26u) {
            lut[e] = int32_t((96u + (e / 8u)) | (3u << 8) | ((e / 8u) << 12)); // n_rep=4, le=96..99
        } else {
            lut[e] = -1;
        }
    }

    int total_cases = 0;
    int total_checks = 0;
    int total_mismatches = 0;
    int printed_mismatches = 0;
    std::string first_err;

    for (uint32_t T : {1u, 6u, 24u, 48u}) {
        const size_t logits_b = size_t(E) * T * 4u;
        const size_t bias_b = size_t(E) * 4u;
        const size_t lut_b = size_t(E) * 4u;
        const size_t out_i_b = size_t(K_top) * T * 4u;
        const size_t out_f_b = size_t(K_top) * T * 4u;

        g2m::DeviceBuffer b_logits(dev, logits_b + 2 * kGuard);
        g2m::DeviceBuffer b_bias(dev, bias_b + 2 * kGuard);
        g2m::DeviceBuffer b_lut(dev, lut_b + 2 * kGuard);
        g2m::DeviceBuffer b_iloc(dev, out_i_b + 2 * kGuard);
        g2m::DeviceBuffer b_tw(dev, out_f_b + 2 * kGuard);
        g2m::DeviceBuffer b_iglob(dev, out_i_b + 2 * kGuard);

        std::vector<uint8_t> st_lut(lut_b + 2 * kGuard, kCanary);
        std::memcpy(st_lut.data() + kGuard, lut.data(), lut_b);
        rt.pdma_h2d_sync(st_lut.data(), b_lut.address(), st_lut.size());

        std::vector<float> logits(size_t(E) * T);
        std::vector<float> bias(E);
        for (int pattern = 0; pattern < 4; ++pattern) {
            std::mt19937 rng(0x52474500u + T * 17u + uint32_t(pattern) * 101u);
            std::uniform_real_distribution<float> ld(-4.0f, 4.0f), bd(-0.5f, 0.5f);
            for (uint32_t e = 0; e < E; ++e) bias[e] = bd(rng);
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t e = 0; e < E; ++e) logits[size_t(t) * E + e] = ld(rng);
            }
            if (pattern == 1) {
                // Adversarial Group-1-only winners (lane & 8 != 0)
                const uint32_t g1_winners[] = {8u, 11u, 15u, 27u, 45u, 61u, 77u, 333u};
                for (uint32_t t = 0; t < T; ++t) {
                    for (int wi = 0; wi < 8; ++wi) {
                        const uint32_t e = g1_winners[(wi + int(t)) % 8];
                        logits[size_t(t) * E + e] = 6.5f - 0.12f * float(wi);
                        bias[e] = 0.25f;
                    }
                }
            } else if (pattern == 2) {
                // Mixed Group-0 and Group-1 winners with close scores
                const uint32_t mix_winners[] = {3u, 12u, 20u, 28u, 41u, 59u, 64u, 79u};
                for (uint32_t t = 0; t < T; ++t) {
                    for (int wi = 0; wi < 8; ++wi) {
                        const uint32_t e = mix_winners[(wi + int(t)) % 8];
                        logits[size_t(t) * E + e] = 5.0f - 0.05f * float(wi);
                        bias[e] = 0.1f;
                    }
                }
            } else if (pattern == 3) {
                // Exact ties across dual-groups and within Group-0 & Group-1 (ascending index tie-break!)
                for (uint32_t e = 0; e < E; ++e) bias[e] = 0.25f;
                const uint32_t tie_e[] = {0u, 4u, 8u, 12u, 15u, 68u, 76u, 328u, 335u};
                for (uint32_t t = 0; t < T; ++t) {
                    for (uint32_t e : tie_e) logits[size_t(t) * E + e] = 6.0f;
                }
            }

            std::vector<uint8_t> st_log(logits_b + 2 * kGuard, kCanary);
            std::vector<uint8_t> st_bias(bias_b + 2 * kGuard, kCanary);
            std::memcpy(st_log.data() + kGuard, logits.data(), logits_b);
            std::memcpy(st_bias.data() + kGuard, bias.data(), bias_b);
            rt.pdma_h2d_sync(st_log.data(), b_logits.address(), st_log.size());
            rt.pdma_h2d_sync(st_bias.data(), b_bias.address(), st_bias.size());

            // Precompute exact CPU FP64 top-6 reference
            std::vector<std::array<int32_t, K_top>> ref_ge(T);
            std::vector<std::array<double, K_top>> ref_w(T);
            for (uint32_t t = 0; t < T; ++t) {
                std::vector<std::tuple<double, int, double>> cand;
                cand.reserve(E);
                for (uint32_t e = 0; e < E; ++e) {
                    const double x = double(logits[size_t(t) * E + e]);
                    const double sp = std::log1p(std::exp(-std::abs(x))) + std::max(x, 0.0);
                    const double s = std::sqrt(sp);
                    cand.emplace_back(-(s + double(bias[e])), int(e), s);
                }
                std::sort(cand.begin(), cand.end());
                double wsum = 1e-20;
                for (uint32_t k = 0; k < K_top; ++k) wsum += std::get<2>(cand[k]);
                for (uint32_t k = 0; k < K_top; ++k) {
                    ref_ge[t][k] = int32_t(std::get<1>(cand[k]));
                    ref_w[t][k] = std::get<2>(cand[k]) / wsum * double(route_scale);
                }
            }

            for (int e_start : {0, -1, -7, -40, -1000000}) {
                ++total_cases;
                std::vector<uint8_t> st_iloc(out_i_b + 2 * kGuard, kCanary);
                std::vector<uint8_t> st_tw(out_f_b + 2 * kGuard, kCanary);
                std::vector<uint8_t> st_iglob(out_i_b + 2 * kGuard, kCanary);
                rt.pdma_h2d_sync(st_iloc.data(), b_iloc.address(), st_iloc.size());
                rt.pdma_h2d_sync(st_tw.data(), b_tw.address(), st_tw.size());
                rt.pdma_h2d_sync(st_iglob.data(), b_iglob.address(), st_iglob.size());

                g2m::DirectTpcTensor ts[6] = {
                    mk2(b_logits.address() + kGuard, g2m::DType::F32, E, T),
                    mk1(b_bias.address() + kGuard, g2m::DType::F32, E),
                    mk1(b_lut.address() + kGuard, g2m::DType::I32, E),
                    mk2(b_iloc.address() + kGuard, g2m::DType::I32, K_top, T),
                    mk2(b_tw.address() + kGuard, g2m::DType::F32, K_top, T),
                    mk2(b_iglob.address() + kGuard, g2m::DType::I32, K_top, T),
                };
                const uint32_t srfs[4] = {f32_bits_u(route_scale), K_top, uint32_t(e_start), e_loc};
                g2m::DirectPlan pl(rt);
                pl.add_tpc_grid(k_rge, ts, srfs, {T, 1, 1, 1, 1}, 0u, std::min<uint32_t>(24u, T), -1, 0u, -1);
                pl.prepare();
                pl.run();

                rt.pdma_d2h_sync(b_iloc.address(), st_iloc.data(), st_iloc.size());
                rt.pdma_d2h_sync(b_tw.address(), st_tw.data(), st_tw.size());
                rt.pdma_d2h_sync(b_iglob.address(), st_iglob.data(), st_iglob.size());
                check_guards(st_iloc, out_i_b, "idx_local");
                check_guards(st_tw, out_f_b, "top_w");
                check_guards(st_iglob, out_i_b, "idx_glob");

                const auto* got_iloc = reinterpret_cast<const int32_t*>(st_iloc.data() + kGuard);
                const auto* got_tw = reinterpret_cast<const float*>(st_tw.data() + kGuard);
                const auto* got_iglob = reinterpret_cast<const int32_t*>(st_iglob.data() + kGuard);

                const bool identity_freeze = (e_start <= -1000000);
                const int home_base = identity_freeze ? (-1000000 - e_start) : 0;
                const int home_cnt = (e_loc >= 96) ? 96 : ((e_loc >= 48) ? 48 : 16);
                const bool decode_coalesce = (!identity_freeze && e_start < 0);
                const int coal_bias = decode_coalesce ? (-e_start - 1) : 0;

                for (uint32_t t = 0; t < T; ++t) {
                    for (uint32_t k = 0; k < K_top; ++k) {
                        ++total_checks;
                        const int rge = ref_ge[t][k];
                        int rle = -1;
                        if (identity_freeze) {
                            const int rel = rge - home_base;
                            if (rel >= 0 && rel < home_cnt) rle = rel;
                        } else {
                            const int ent = lut[size_t(rge)];
                            if (ent >= 0) {
                                const int rmask = (ent >> 8) & 3;
                                const int rord = (ent >> 12) & 3;
                                const int t_sel = decode_coalesce ? (rge + coal_bias) : int(t);
                                if ((t_sel & rmask) == rord) rle = ent & 0xff;
                            }
                        }
                        const int gge = got_iglob[size_t(t) * K_top + k];
                        const int gle = got_iloc[size_t(t) * K_top + k];
                        const float gw = got_tw[size_t(t) * K_top + k];
                        const double rw = ref_w[t][k];
                        if (gge != rge || gle != rle || !std::isfinite(gw) || std::abs(double(gw) - rw) > 1e-5) {
                            ++total_mismatches;
                            if (printed_mismatches < 10) {
                                std::fprintf(stderr,
                                             "[MISMATCH] route_gate_eplb T=%u pat=%d e_start=%d t=%u k=%u | "
                                             "got_ge=%d ref_ge=%d (g1=%d/%d) | got_le=%d ref_le=%d | "
                                             "got_w=%.6f ref_w=%.6f\n",
                                             T, pattern, e_start, t, k,
                                             gge, rge, ((gge & 8) != 0 ? 1 : 0), ((rge & 8) != 0 ? 1 : 0),
                                             gle, rle, double(gw), rw);
                                ++printed_mismatches;
                            }
                            if (first_err.empty()) {
                                first_err = "T=" + std::to_string(T) + " pat=" + std::to_string(pattern) +
                                            " e_start=" + std::to_string(e_start) + " t=" + std::to_string(t) +
                                            " k=" + std::to_string(k) + " got_ge=" + std::to_string(gge) +
                                            " ref_ge=" + std::to_string(rge);
                            }
                        }
                    }
                }
            }
        }
    }
    if (total_mismatches > 0) {
        throw std::runtime_error("route_gate_eplb silicon FAIL: " + std::to_string(total_mismatches) +
                                 "/" + std::to_string(total_checks) + " mismatches (first: " + first_err + ")");
    }
    std::printf("[PASS] silicon route_gate_eplb (%d cases, %d checks, T={1,6,24,48}, 4 patterns incl. Group-1 & ties, "
                "e_start={0,-1,-7,-40,-1000000}, 0 guard-band hits, 0 mismatches)\n",
                total_cases, total_checks);
}

}  // namespace

int main(int argc, char** argv) {
    auto parse_strict_int = [](const char* s, int& out) -> bool {
        if (!s || *s == '\0') return false;
        if (*s < '0' || *s > '9') {
            if (*s != '-' || s[1] < '0' || s[1] > '9') return false;
        }
        errno = 0;
        char* end = nullptr;
        const long v = std::strtol(s, &end, 10);
        if (errno != 0 || end == s || *end != '\0') return false;
        if (*s == '-' && v == 0) return false;
        if (v < std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max()) return false;
        out = static_cast<int>(v);
        return true;
    };
    int mod_id = 0;
    std::string suite = "all", v1_dir, obj_dir = G2M_TPC_OBJ_DIR;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--module" && i + 1 < argc) {
            const char* val = argv[++i];
            if (!parse_strict_int(val, mod_id)) {
                std::fprintf(stderr, "[FAIL] invalid --module integer '%s' (expected 0..3)\n", val);
                return 2;
            }
            if (mod_id < 0 || mod_id > 3) {
                std::fprintf(stderr, "[FAIL] test_kv_abi_v2_device is restricted to g2m_4a modules 0..3 (got %d)\n", mod_id);
                return 2;
            }
        } else if (a.rfind("--module=", 0) == 0) {
            const char* val = a.c_str() + 9;
            if (!parse_strict_int(val, mod_id)) {
                std::fprintf(stderr, "[FAIL] invalid --module integer '%s' (expected 0..3)\n", val);
                return 2;
            }
            if (mod_id < 0 || mod_id > 3) {
                std::fprintf(stderr, "[FAIL] test_kv_abi_v2_device is restricted to g2m_4a modules 0..3 (got %d)\n", mod_id);
                return 2;
            }
        } else if (a.rfind("--v1-ref-dir=", 0) == 0) {
            v1_dir = a.substr(13);
            if (v1_dir.empty()) {
                std::fprintf(stderr, "[FAIL] --v1-ref-dir requires a non-empty directory\n");
                return 2;
            }
        } else if (a.rfind("--suite=", 0) == 0) {
            suite = a.substr(8);
        } else if (a.rfind("--obj-dir=", 0) == 0) {
            obj_dir = a.substr(10);
            if (obj_dir.empty()) {
                std::fprintf(stderr, "[FAIL] --obj-dir requires a non-empty directory\n");
                return 2;
            }
        } else {
            std::fprintf(stderr, "usage: %s [--module N] [--v1-ref-dir=DIR] [--suite=legacy|fold|paged|sync_slope|route_gate_eplb|all] [--obj-dir=DIR]\n", argv[0]);
            return 2;
        }
    }
    if (mod_id < 0 || mod_id > 3) {
        std::fprintf(stderr, "[FAIL] test_kv_abi_v2_device is restricted to g2m_4a modules 0..3 (got %d)\n", mod_id);
        return 2;
    }
    if (suite != "all" && suite != "legacy" && suite != "fold" && suite != "paged" &&
        suite != "sync_slope" && suite != "route_gate_eplb") {
        std::fprintf(stderr, "[FAIL] unknown --suite='%s' (expected legacy|fold|paged|sync_slope|route_gate_eplb|all)\n", suite.c_str());
        return 2;
    }
    if (!g2m::DirectRuntime::ensure_scal_config()) {
        std::fprintf(stderr, "[FAIL] cannot locate scal-g2m.json\n");
        return 1;
    }
    int fails = 0;
    try {
        g2m::Device dev(mod_id);
        g2m::Stream syn_st(dev);
        g2m::run_direct_anchor(dev, syn_st);
        g2m::DirectRuntime rt(dev);
        auto run = [&](const char* name, int (*fn)(KBackend&)) {
            DevKvBackend be(rt, dev);
            be.dir = obj_dir;
            be.v1_dir = v1_dir;
            const auto t0 = std::chrono::steady_clock::now();
            try {
                const int n = fn(be);
                const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                if (be.checks == 0) throw std::runtime_error("no equivalence check executed");
                std::printf("[PASS] silicon %s (module %d: %d byte-exact checks / %d scenarios, %llu launches, v1 golden "
                            "cmp=%d%s, 0 guard-band hits, %.1f s)\n",
                            name, mod_id, be.checks, n, (unsigned long long)be.launches, be.v1_cmp,
                            v1_dir.empty() ? " [--v1-ref-dir not given]" : "", s);
            } catch (const std::exception& e) {
                ++fails;
                std::fprintf(stderr, "[FAIL] silicon %s: %s\n", name, e.what());
            }
            std::fflush(stdout);
        };
        if (suite == "all" || suite == "legacy") run("kv_abi_v2_legacy_parity", &kv_suite_legacy_parity);
        if (suite == "all" || suite == "fold") run("kv_abi_v2_fold_addressing", &kv_suite_fold_addressing);
        if (suite == "all" || suite == "paged") run("kv_abi_v2_paged_idx", &kv_suite_paged_idx);

        // Phase 6 W1.1 L0 Guard: Pitfall #12 128B MME alignment assertions + OUTER_LOOP descriptor sanity
        if (suite != "sync_slope" && suite != "route_gate_eplb") {
            const auto pv4w = g2m::MmeTemplate::make_attn_pv_4w1h_single(16, 256, 512);
            if (!pv4w.can_outer_loop() || pv4w.signal_count != 1u) {
                throw std::runtime_error("W1.1 L0: make_attn_pv_4w1h_single failed can_outer_loop/signal_count check");
            }
            const auto ol = pv4w.with_outer_loop(8u, 16u * 256u, 256u * 512u, 16u * 512u, true);
            const uint32_t exp_ol = 2u | (2u << 3) | (2u << 6) | (7u << 16);
            if (ol.signal_count != 1u || ol.descs.size() != 1u ||
                ol.descs[0].words[161] != exp_ol || ol.descs[0].words[162] != 0u ||
                ol.descs[0].words[14u + 7u] != 16u * 256u ||
                ol.descs[0].words[36u + 7u] != 256u * 512u ||
                ol.descs[0].words[58u + 7u] != 16u * 512u) {
                throw std::runtime_error("W1.1 L0: with_outer_loop register encoding mismatch");
            }
            // Misaligned add_mme must throw std::invalid_argument
            bool caught_add = false;
            try {
                g2m::DirectPlan pl_bad(rt);
                pl_bad.add_mme(ol, 0x100040ull, 0x200000ull, 0x300000ull);
            } catch (const std::invalid_argument&) {
                caught_add = true;
            }
            if (!caught_add) throw std::runtime_error("W1.1 L0 Pitfall #12: add_mme accepted misaligned address!");
            // Misaligned patch_addr / patch_addr_delta on MME stage must throw std::invalid_argument
            bool caught_patch = false;
            bool caught_delta = false;
            {
                g2m::DirectPlan pl_ok(rt);
                pl_ok.add_mme(ol, 0x100000ull, 0x200000ull, 0x300000ull, 0ull, -1, 0u, -1, {0, 1, 2, -1});
                pl_ok.prepare();
                try {
                    pl_ok.patch_addr(0u, 0x100040ull);
                } catch (const std::invalid_argument&) {
                    caught_patch = true;
                }
                try {
                    pl_ok.patch_addr_delta(1u, 64);
                } catch (const std::invalid_argument&) {
                    caught_delta = true;
                }
            }
            if (!caught_patch || !caught_delta) {
                throw std::runtime_error("W1.1 L0 Pitfall #12: patch_addr/patch_addr_delta accepted misaligned MME address!");
            }
            // Misaligned DirectDynMmeSet::set_stage must throw std::invalid_argument
            bool caught_dyn = false;
            {
                g2m::DirectDynMmeSet dyn_set(rt, 1u, 4u, 64u << 10);
                dyn_set.reset();
                const g2m::DirectMmeJob bad_job[1] = {{&ol, 0x100000ull, 0x200040ull, 0x300000ull, 0ull}};
                try {
                    (void)dyn_set.set_stage(0u, bad_job, false, 0u, 3u, rt.sob_base());
                } catch (const std::invalid_argument&) {
                    caught_dyn = true;
                }
            }
            if (!caught_dyn) {
                throw std::runtime_error("W1.1 L0 Pitfall #12: DirectDynMmeSet::set_stage accepted misaligned MME address!");
            }
            std::printf("[PASS] silicon w1_1_pitfall12_and_outer_loop_l0 (128B add/patch/delta/dyn_set asserts + 4w1h OUTER_LOOP)\n");
            // Phase 9B L1 Guard: Randomized silicon parity for make_fp8_balanced_w13_tb (M=8..256) & make_fp8_w2_4w1h (M=128..256)
            {
                auto fp8_to_f32 = [](uint8_t x) -> float {
                    const int s = (x >> 7) & 1, e = (x >> 3) & 0xF, m = x & 0x7;
                    if (e == 15 && m == 7) return 0.0f;
                    const float v = (e == 0) ? std::ldexp(float(m), -9) : std::ldexp(1.0f + float(m) / 8.0f, e - 7);
                    return s ? -v : v;
                };
                auto bf16_to_f32 = [](uint16_t b) -> float {
                    uint32_t u = uint32_t(b) << 16;
                    float f = 0.0f;
                    std::memcpy(&f, &u, 4);
                    return f;
                };
                uint32_t rng = 0x12345678u;
                auto xr = [&]() -> uint32_t { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };
                g2m::DeviceBuffer arena(dev, 36ull << 20);
                const size_t offA = 2ull << 20, offB = 8ull << 20, offC = 16ull << 20;
                const uint32_t K1 = 5120u, Nh = 288u;
                for (uint32_t M : {8u, 16u, 32u, 64u, 128u, 256u}) {
                    const size_t ab = size_t(M) * K1, bb = size_t(2) * Nh * K1, cb = size_t(2) * M * Nh * 2;
                    g2m::HostBuffer hA(dev, ab), hB(dev, bb), hC(dev, cb + 4096);
                    uint8_t* A = hA.as<uint8_t>(); uint8_t* B = hB.as<uint8_t>(); uint16_t* C = hC.as<uint16_t>();
                    for (size_t i = 0; i < ab; ++i) { uint32_t r = xr(); A[i] = uint8_t(((r & 1u) << 7) | ((4u + ((r >> 1) % 5u)) << 3) | ((r >> 5) & 7u)); }
                    for (size_t i = 0; i < bb; ++i) { uint32_t r = xr(); B[i] = uint8_t(((r & 1u) << 7) | ((3u + ((r >> 1) % 5u)) << 3) | ((r >> 5) & 7u)); }
                    for (size_t i = 0; i < (cb + 4096) / 2; ++i) C[i] = 0xDEADu;
                    syn_st.upload(hA, 0, arena, offA, ab);
                    syn_st.upload(hB, 0, arena, offB, bb);
                    syn_st.upload(hC, 0, arena, offC, cb + 4096);
                    syn_st.synchronize();
                    const auto tm = g2m::MmeTemplate::make_fp8_balanced_w13_tb(M, K1, Nh);
                    g2m::DirectPlan pl(rt);
                    pl.add_mme(tm, arena.address() + offA, arena.address() + offB, arena.address() + offC, 0, -1, 0, -1);
                    pl.prepare();
                    pl.run();
                    syn_st.download(arena, offC, hC, 0, cb + 4096);
                    syn_st.synchronize();
                    for (size_t i = cb / 2; i < (cb + 4096) / 2; ++i) {
                        if (C[i] != 0xDEADu) throw std::runtime_error("Phase 9B L1: make_fp8_balanced_w13_tb OOB write");
                    }
                    for (uint32_t p = 0; p < 2; ++p) {
                        for (uint32_t m : {0u, M / 2u, M - 1u, (M > 128u ? 128u : 0u)}) {
                            for (uint32_t n : {0u, 127u, 255u, 256u, Nh - 1u}) {
                                double acc = 0.0;
                                for (uint32_t k = 0; k < K1; ++k) acc += double(fp8_to_f32(A[size_t(m) * K1 + k])) * double(fp8_to_f32(B[size_t(p * Nh + n) * K1 + k]));
                                const float got = bf16_to_f32(C[size_t(p) * M * Nh + size_t(m) * Nh + n]);
                                const double rel = std::fabs(double(got) - acc) / (std::fabs(acc) + 1e-2);
                                if (rel > 0.02) throw std::runtime_error("Phase 9B L1: make_fp8_balanced_w13_tb mismatch M=" + std::to_string(M));
                            }
                        }
                    }
                }
                const uint32_t K2 = 288u, N2 = 5120u;
                for (uint32_t M : {128u, 256u}) {
                    const size_t ab = size_t(M) * K2, bb = size_t(K2) * N2, cb = size_t(M) * N2 * 2;
                    g2m::HostBuffer hA(dev, ab), hB(dev, bb), hC(dev, cb + 4096);
                    uint8_t* A = hA.as<uint8_t>(); uint8_t* B = hB.as<uint8_t>(); uint16_t* C = hC.as<uint16_t>();
                    for (size_t i = 0; i < ab; ++i) { uint32_t r = xr(); A[i] = uint8_t(((r & 1u) << 7) | ((4u + ((r >> 1) % 5u)) << 3) | ((r >> 5) & 7u)); }
                    for (size_t i = 0; i < bb; ++i) { uint32_t r = xr(); B[i] = uint8_t(((r & 1u) << 7) | ((3u + ((r >> 1) % 5u)) << 3) | ((r >> 5) & 7u)); }
                    for (size_t i = 0; i < (cb + 4096) / 2; ++i) C[i] = 0xDEADu;
                    syn_st.upload(hA, 0, arena, offA, ab);
                    syn_st.upload(hB, 0, arena, offB, bb);
                    syn_st.upload(hC, 0, arena, offC, cb + 4096);
                    syn_st.synchronize();
                    const auto tm = g2m::MmeTemplate::make_fp8_w2_4w1h(M, K2, N2);
                    g2m::DirectPlan pl(rt);
                    pl.add_mme(tm, arena.address() + offA, arena.address() + offB, arena.address() + offC, 0, -1, 0, -1);
                    pl.prepare();
                    pl.run();
                    syn_st.download(arena, offC, hC, 0, cb + 4096);
                    syn_st.synchronize();
                    for (size_t i = cb / 2; i < (cb + 4096) / 2; ++i) {
                        if (C[i] != 0xDEADu) throw std::runtime_error("Phase 9B L1: make_fp8_w2_4w1h OOB write");
                    }
                    for (uint32_t m : {0u, 127u, M - 1u, (M > 128u ? 128u : 0u)}) {
                        for (uint32_t n : {0u, 256u, 511u, 512u, 2559u, N2 - 1u}) {
                            double acc = 0.0;
                            for (uint32_t k = 0; k < K2; ++k) acc += double(fp8_to_f32(A[size_t(m) * K2 + k])) * double(fp8_to_f32(B[size_t(k) * N2 + n]));
                            const float got = bf16_to_f32(C[size_t(m) * N2 + n]);
                            const double rel = std::fabs(double(got) - acc) / (std::fabs(acc) + 1e-2);
                            if (rel > 0.02) throw std::runtime_error("Phase 9B L1: make_fp8_w2_4w1h mismatch M=" + std::to_string(M));
                        }
                    }
                }
                std::printf("[PASS] silicon p9b_fp8_moe_mme_m256 (w13_tb M=8..256 + w2_4w1h M=128..256 randomized parity, 0 OOB)\n");
            }
        }

        // Phase 6 W2.1 (Topic 2A) Real-Silicon Bit-Exact Parity Test:
        // Compares G=8 batched shared-page F32 MME (idx_gather_iq + idx_unpack_page_sram + p_idx_dot_t16_8192 +
        // indexer_mme_reduce_shared) against G=1 baseline (idx_unpack_page_sram + d_idx_dot_t2_8192 +
        // indexer_mme_reduce_paged) on real Gaudi2 HPU, asserting 0.000000e+00 max_abs_diff (0 ULP)!
        if (suite != "sync_slope" && suite != "route_gate_eplb") {
            std::string mme_dir = std::string(G2M_SOURCE_DIR) + "/mme_descs";
            if (!std::filesystem::exists(mme_dir + "/p_idx_dot_t16_8192/mme_debug")) {
                mme_dir = "mme_descs";
            }
            const auto tmpl_t2  = g2m::MmeTemplate::load_dir(mme_dir + "/d_idx_dot_t2_8192/mme_debug");
            const auto tmpl_t16 = g2m::MmeTemplate::load_dir(mme_dir + "/p_idx_dot_t16_8192/mme_debug");
            const uint64_t k_unpack = rt.load_tpc_elf(obj_dir + "/dsv41_idx_unpack_page_sram_gaudi2.o");
            const uint64_t k_gather = rt.load_tpc_elf(obj_dir + "/dsv41_idx_gather_iq_gaudi2.o");
            const uint64_t k_red_p  = rt.load_tpc_elf(obj_dir + "/dsv41_indexer_mme_reduce_paged_gaudi2.o");
            const uint64_t k_red_sh = rt.load_tpc_elf(obj_dir + "/dsv41_indexer_mme_reduce_shared_gaudi2.o");

            constexpr uint32_t kIdxDim = 128u;
            constexpr uint32_t kIdxHeads = 32u;
            constexpr uint32_t kSlots = 8u;
            constexpr uint32_t kToks = 16u;  // 8 slots * 2 tokens
            constexpr uint32_t kPages = 4u;  // phys_pg=2 holds our shared page
            constexpr uint32_t kPageStride = 557056u;  // 2048 * (256 + 16)
            constexpr uint32_t kScoreStride = 16384u;

            // Deterministic test inputs in HBM
            g2m::DeviceBuffer buf_pool(dev, uint64_t(kPages) * kPageStride);
            g2m::DeviceBuffer buf_pt(dev, uint64_t(kSlots) * 129ull * 4ull);
            g2m::DeviceBuffer buf_iq(dev, uint64_t(kToks) * kIdxHeads * kIdxDim * 2ull);
            g2m::DeviceBuffer buf_iw(dev, uint64_t(kToks) * kIdxHeads * 4ull);
            g2m::DeviceBuffer buf_pos(dev, uint64_t(kToks) * 4ull);
            g2m::DeviceBuffer buf_ref(dev, uint64_t(kToks) * kScoreStride * 4ull);
            g2m::DeviceBuffer buf_sh(dev, uint64_t(kToks) * kScoreStride * 4ull);

            std::vector<uint8_t> h_pool(uint64_t(kPages) * kPageStride, 0u);
            uint32_t rng = 0x13579BDFu;
            auto nxt = [&]() -> uint32_t {
                rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                return rng;
            };
            // Populate physical page 2: 2048 quads of MXFP4 codes (256B) + scales (16B, E8M0 in [120..130])
            uint8_t* pg2 = h_pool.data() + 2ull * kPageStride;
            for (size_t i = 0; i < 2048ull * 256ull; ++i) pg2[i] = uint8_t(nxt() & 0xFFu);
            uint8_t* pg2_sc = pg2 + 2048ull * 256ull;
            for (size_t i = 0; i < 2048ull * 16ull; ++i) pg2_sc[i] = uint8_t(120u + (nxt() % 11u));
            rt.pdma_h2d_sync(h_pool.data(), buf_pool.address(), h_pool.size());

            // All 8 slots map logical page 1 (k_base=8192) -> physical page 2 (CoW shared!)
            std::vector<int32_t> h_pt(size_t(kSlots) * 129u, -1);
            for (uint32_t s = 0; s < kSlots; ++s) {
                h_pt[size_t(s) * 129u + 1u] = 2;
                h_pt[size_t(s) * 129u + 8u] = 2;  // also test wrap_64k at k_base=65536 (page 8)
            }
            rt.pdma_h2d_sync(h_pt.data(), buf_pt.address(), h_pt.size() * 4u);

            std::vector<uint16_t> h_iq(size_t(kToks) * kIdxHeads * kIdxDim);
            for (size_t i = 0; i < h_iq.size(); ++i) {
                const float v = (float(int(nxt() % 2001) - 1000)) * 0.001f;
                uint32_t u = 0; std::memcpy(&u, &v, 4);
                h_iq[i] = uint16_t(u >> 16);
            }
            rt.pdma_h2d_sync(h_iq.data(), buf_iq.address(), h_iq.size() * 2u);

            std::vector<float> h_iw(size_t(kToks) * kIdxHeads);
            for (size_t i = 0; i < h_iw.size(); ++i) {
                h_iw[i] = (float(int(nxt() % 2001) - 1000)) * 0.0005f;
            }
            rt.pdma_h2d_sync(h_iw.data(), buf_iw.address(), h_iw.size() * 4u);

            // Mix of causal mid-page positions, full-page positions, and one inactive token (-1)
            const std::vector<int32_t> h_pos = {
                12000, 12001, 16383, 16384, 20000, 20001, 8192, 8193,
                10500, -1,    16000, 16001, 24000, 24001, 9000, 9001
            };
            rt.pdma_h2d_sync(h_pos.data(), buf_pos.address(), h_pos.size() * 4u);

            std::vector<float> init_sc(size_t(kToks) * kScoreStride, -7.25f);
            rt.pdma_h2d_sync(init_sc.data(), buf_ref.address(), init_sc.size() * 4u);
            rt.pdma_h2d_sync(init_sc.data(), buf_sh.address(), init_sc.size() * 4u);

            auto align256 = [](uint64_t x) { return (x + 255ull) & ~255ull; };
            const uint64_t s_k  = align256(rt.sram_base());
            const uint64_t s_d  = align256(s_k + 8192ull * kIdxDim * 2ull);
            const uint64_t s_iq = align256(s_d + uint64_t(kToks) * kIdxHeads * 8192ull * 4ull);

            auto make_t3 = [](uint64_t addr, g2m::DType dt, uint32_t d0, uint32_t d1, uint32_t d2, uint32_t st2_elems = 0u) {
                g2m::DirectTpcTensor t{};
                t.addr = addr; t.dtype = dt; t.dims = 3;
                t.sizes[0] = d0; t.sizes[1] = d1; t.sizes[2] = d2;
                if (st2_elems != 0u) {
                    t.strides[0] = 1u; t.strides[1] = d0; t.strides[2] = st2_elems;
                }
                return t;
            };
            auto make_t2 = [](uint64_t addr, g2m::DType dt, uint32_t d0, uint32_t d1) {
                g2m::DirectTpcTensor t{};
                t.addr = addr; t.dtype = dt; t.dims = 2;
                t.sizes[0] = d0; t.sizes[1] = d1;
                return t;
            };
            auto make_t1 = [](uint64_t addr, g2m::DType dt, uint32_t d0) {
                g2m::DirectTpcTensor t{};
                t.addr = addr; t.dtype = dt; t.dims = 1;
                t.sizes[0] = d0;
                return t;
            };

            const auto t_ik_f4 = make_t3(buf_pool.address(), g2m::DType::U8, 256u, 2048u, kPages, kPageStride);
            const auto t_ik_sc = make_t3(buf_pool.address() + 2048ull * 256ull, g2m::DType::U8, 16u, 2048u, kPages, kPageStride);
            const auto t_pt    = make_t2(buf_pt.address(), g2m::DType::I32, 129u, kSlots);
            const auto t_sk    = make_t2(s_k, g2m::DType::BF16, kIdxDim, 8192u);
            const auto t_pos   = make_t1(buf_pos.address(), g2m::DType::I32, kToks);
            const auto t_iw    = make_t2(buf_iw.address(), g2m::DType::F32, kIdxHeads, kToks);

            auto run_case = [&](uint32_t k_base, uint32_t flags, uint32_t active_slots, int32_t pos_add, const char* tag) {
                std::vector<int32_t> pos_case = h_pos;
                for (auto& p : pos_case) if (p >= 0) p += pos_add;
                rt.pdma_h2d_sync(pos_case.data(), buf_pos.address(), pos_case.size() * 4u);
                rt.pdma_h2d_sync(init_sc.data(), buf_ref.address(), init_sc.size() * 4u);
                rt.pdma_h2d_sync(init_sc.data(), buf_sh.address(), init_sc.size() * 4u);

                // Reference: G=1 per slot using d_idx_dot_t2_8192 + indexer_mme_reduce_paged
                for (uint32_t b = 0; b < active_slots; ++b) {
                    g2m::DirectPlan pl(rt);
                    const uint32_t slot_tok = (b << 16) | (b * 2u);
                    const g2m::DirectTpcTensor tu[5] = {t_ik_f4, t_ik_sc, t_sk, t_pos, t_pt};
                    const uint32_t su[4] = {k_base, slot_tok, (2u << 8) | 1u, 1u};
                    pl.add_tpc_grid(k_unpack, tu, su, {24u, 1, 1, 1, 1}, 0u, 24u, -1, 0u, 0);
                    const uint64_t iq_b = buf_iq.address() + uint64_t(b * 2u) * kIdxHeads * kIdxDim * 2ull;
                    pl.add_mme(tmpl_t2, iq_b, s_k, s_d, 0, 0, 24u, 1);
                    const auto t_sd2 = make_t3(s_d, g2m::DType::F32, 8192u, kIdxHeads, 2u);
                    const auto t_out = make_t2(buf_ref.address(), g2m::DType::F32, kScoreStride, kToks);
                    const g2m::DirectTpcTensor tr[5] = {t_sd2, t_iw, t_pos, t_out, t_pt};
                    const uint32_t sr[4] = {slot_tok, k_base, 1u, flags};
                    pl.add_tpc_grid(k_red_p, tr, sr, {256u, 1, 1, 1, 1}, 0u, 24u, 1, tmpl_t2.signal_count, -1);
                    pl.prepare();
                    pl.run();
                }

                // Topic 2A Shared: 1 unpack + idx_gather_iq + p_idx_dot_t16_8192 + indexer_mme_reduce_shared
                {
                    uint32_t tmap[4] = {0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu};
                    const uint32_t n_act_t = active_slots * 2u;
                    for (uint32_t ti = 0; ti < n_act_t; ++ti) {
                        const uint32_t w = ti >> 2;
                        const uint32_t sh = (ti & 3u) * 8u;
                        tmap[w] = (tmap[w] & ~(0xffu << sh)) | ((ti & 0xffu) << sh);
                    }
                    g2m::DirectPlan pl(rt);
                    const g2m::DirectTpcTensor tu[5] = {t_ik_f4, t_ik_sc, t_sk, t_pos, t_pt};
                    const uint32_t su[4] = {k_base, 0u, 1u /*k_cnt=0, ratio=1*/, 1u};
                    pl.add_tpc_grid(k_unpack, tu, su, {24u, 1, 1, 1, 1}, 0u, 24u, -1, 0u, 0);
                    const auto t_iq_in  = make_t3(buf_iq.address(), g2m::DType::BF16, kIdxDim, kIdxHeads, kToks);
                    const auto t_iq_out = make_t3(s_iq, g2m::DType::BF16, kIdxDim, kIdxHeads, 16u);
                    const g2m::DirectTpcTensor tg[2] = {t_iq_in, t_iq_out};
                    pl.add_tpc_grid(k_gather, tg, tmap, {64u, 1, 1, 1, 1}, 0u, 24u, -1, 0u, 0);
                    pl.add_mme(tmpl_t16, s_iq, s_k, s_d, 0, 0, 48u, 1);
                    const auto t_sd16 = make_t3(s_d, g2m::DType::F32, 8192u, kIdxHeads, 16u);
                    const auto t_out  = make_t2(buf_sh.address(), g2m::DType::F32, kScoreStride, kToks);
                    const g2m::DirectTpcTensor tr[5] = {t_sd16, t_iw, t_pos, t_out, t_pt};
                    const uint32_t sr[7] = {k_base, 1u /*rep_slot=0, ratio=1*/, flags, tmap[0], tmap[1], tmap[2], tmap[3]};
                    pl.add_tpc_grid(k_red_sh, tr, sr, {2048u, 1, 1, 1, 1}, 0u, 24u, 1, tmpl_t16.signal_count, -1);
                    pl.prepare();
                    pl.run();
                }

                std::vector<float> out_ref(size_t(kToks) * kScoreStride);
                std::vector<float> out_sh(size_t(kToks) * kScoreStride);
                rt.pdma_d2h_sync(buf_ref.address(), out_ref.data(), out_ref.size() * 4u);
                rt.pdma_d2h_sync(buf_sh.address(), out_sh.data(), out_sh.size() * 4u);

                float max_diff = 0.0f;
                size_t mismatches = 0;
                for (size_t i = 0; i < out_ref.size(); ++i) {
                    const float d = std::fabs(out_ref[i] - out_sh[i]);
                    if (d > max_diff) max_diff = d;
                    uint32_t ur = 0, us = 0;
                    std::memcpy(&ur, &out_ref[i], 4);
                    std::memcpy(&us, &out_sh[i], 4);
                    if (ur != us) ++mismatches;
                }
                if (max_diff != 0.0f || mismatches != 0) {
                    throw std::runtime_error(std::string("W2.1 Topic 2A bit-exact FAIL [") + tag +
                                             "]: max_abs_diff=" + std::to_string(max_diff) +
                                             " bit_mismatches=" + std::to_string(mismatches));
                }
            };

            run_case(8192u,  0u,     8u, 0,     "G=8 full 16tok k_base=8192");
            run_case(8192u,  0u,     5u, 0,     "G=5 partial 10tok+6pad k_base=8192");
            run_case(65536u, 0x100u, 8u, 65536, "G=8 wrap_64k k_base=65536");
            std::printf("[PASS] silicon w2_1_shared_idx_bit_exact (G=8 full, G=5 partial+pad, wrap_64k: max_abs_diff=0.000000e+00, 0 bit mismatches!)\n");

            // Isolated dense-Indexer silicon timing benchmark (1 shared 8192-row page, G=8 & G=64, n=3 x 20 iters):
            {
                std::vector<int32_t> pos_full(kToks, 20000);
                rt.pdma_h2d_sync(pos_full.data(), buf_pos.address(), pos_full.size() * 4u);
                const uint32_t tmap_full[4] = {0x03020100u, 0x07060504u, 0x0b0a0908u, 0x0f0e0d0cu};
                // Baseline G=1 chained 8x (unpack + d_idx_dot_t2_8192 + reduce_paged)
                g2m::DirectPlan pl_g1(rt);
                for (uint32_t b = 0; b < 8u; ++b) {
                    const int s_in = int(b * 2u);
                    const int s_out = int(b * 2u + 1u);
                    const uint32_t slot_tok = (b << 16) | (b * 2u);
                    const g2m::DirectTpcTensor tu[5] = {t_ik_f4, t_ik_sc, t_sk, t_pos, t_pt};
                    const uint32_t su[4] = {8192u, slot_tok, (2u << 8) | 1u, 1u};
                    pl_g1.add_tpc_grid(k_unpack, tu, su, {24u, 1, 1, 1, 1}, 0u, 24u, -1, 0u, s_in);
                    const uint64_t iq_b = buf_iq.address() + uint64_t(b * 2u) * kIdxHeads * kIdxDim * 2ull;
                    pl_g1.add_mme(tmpl_t2, iq_b, s_k, s_d, 0, s_in, (b == 0u) ? 24u : 48u, s_out);
                    const auto t_sd2 = make_t3(s_d, g2m::DType::F32, 8192u, kIdxHeads, 2u);
                    const auto t_out = make_t2(buf_ref.address(), g2m::DType::F32, kScoreStride, kToks);
                    const g2m::DirectTpcTensor tr[5] = {t_sd2, t_iw, t_pos, t_out, t_pt};
                    const uint32_t sr[4] = {slot_tok, 8192u, 1u, 0u};
                    const int next_in = (b + 1u < 8u) ? int((b + 1u) * 2u) : -1;
                    pl_g1.add_tpc_grid(k_red_p, tr, sr, {256u, 1, 1, 1, 1}, 0u, 24u, s_out, tmpl_t2.signal_count, next_in);
                }
                pl_g1.prepare();

                // Topic 2A G=8: 1 unpack + gather + p_idx_dot_t16_8192 + reduce_shared
                g2m::DirectPlan pl_g8(rt);
                {
                    const g2m::DirectTpcTensor tu[5] = {t_ik_f4, t_ik_sc, t_sk, t_pos, t_pt};
                    const uint32_t su[4] = {8192u, 0u, 1u, 1u};
                    pl_g8.add_tpc_grid(k_unpack, tu, su, {24u, 1, 1, 1, 1}, 0u, 24u, -1, 0u, 0);
                    const auto t_iq_in  = make_t3(buf_iq.address(), g2m::DType::BF16, kIdxDim, kIdxHeads, kToks);
                    const auto t_iq_out = make_t3(s_iq, g2m::DType::BF16, kIdxDim, kIdxHeads, 16u);
                    const g2m::DirectTpcTensor tg[2] = {t_iq_in, t_iq_out};
                    pl_g8.add_tpc_grid(k_gather, tg, tmap_full, {64u, 1, 1, 1, 1}, 0u, 24u, -1, 0u, 0);
                    pl_g8.add_mme(tmpl_t16, s_iq, s_k, s_d, 0, 0, 48u, 1);
                    const auto t_sd16 = make_t3(s_d, g2m::DType::F32, 8192u, kIdxHeads, 16u);
                    const auto t_out  = make_t2(buf_sh.address(), g2m::DType::F32, kScoreStride, kToks);
                    const g2m::DirectTpcTensor tr[5] = {t_sd16, t_iw, t_pos, t_out, t_pt};
                    const uint32_t sr[7] = {8192u, 1u, 0u, tmap_full[0], tmap_full[1], tmap_full[2], tmap_full[3]};
                    pl_g8.add_tpc_grid(k_red_sh, tr, sr, {2048u, 1, 1, 1, 1}, 0u, 24u, 1, tmpl_t16.signal_count, -1);
                }
                pl_g8.prepare();

                // Topic 2A G=64 (Plan B double-buffered: 1 unpack -> 8 rounds of 16 tok = 128 tok!)
                const uint64_t s_k0  = align256(rt.sram_base());
                const uint64_t s_d0  = align256(s_k0 + 8192ull * kIdxDim * 2ull);
                const uint64_t s_d1  = align256(s_d0 + 16ull * kIdxHeads * 8192ull * 4ull);
                const uint64_t s_iq0 = align256(s_d1 + 16ull * kIdxHeads * 8192ull * 4ull);
                const uint64_t s_iq1 = align256(s_iq0 + 16ull * kIdxHeads * kIdxDim * 2ull);
                g2m::DirectPlan pl_g64(rt);
                {
                    const g2m::DirectTpcTensor tu[5] = {t_ik_f4, t_ik_sc, make_t2(s_k0, g2m::DType::BF16, kIdxDim, 8192u), t_pos, t_pt};
                    const uint32_t su[4] = {8192u, 0u, 1u, 1u};
                    pl_g64.add_tpc_grid(k_unpack, tu, su, {24u, 1, 1, 1, 1}, 0u, 24u, -1, 0u, 0);
                    auto emit_g = [&](int ri) {
                        const uint64_t siq = (ri & 1) ? s_iq1 : s_iq0;
                        const g2m::DirectTpcTensor tg[2] = {
                            make_t3(buf_iq.address(), g2m::DType::BF16, kIdxDim, kIdxHeads, kToks),
                            make_t3(siq, g2m::DType::BF16, kIdxDim, kIdxHeads, 16u),
                        };
                        pl_g64.add_tpc_grid(k_gather, tg, tmap_full, {64u, 1, 1, 1, 1}, 0u, 24u, -1, 0u, ri * 2);
                    };
                    auto emit_m = [&](int ri) {
                        const uint64_t siq = (ri & 1) ? s_iq1 : s_iq0;
                        const uint64_t sd  = (ri & 1) ? s_d1  : s_d0;
                        const int fence = (ri & 1) ? 2 : 3;
                        const uint32_t wt = (ri == 1) ? 24u : 48u;
                        pl_g64.add_mme(tmpl_t16, siq, s_k0, sd, 0, ri * 2, wt, ri * 2 + 1, {-1,-1,-1,-1}, fence);
                    };
                    auto emit_r = [&](int ri) {
                        const uint64_t sd = (ri & 1) ? s_d1 : s_d0;
                        const int fence = (ri & 1) ? 2 : 3;
                        const g2m::DirectTpcTensor tr[5] = {
                            make_t3(sd, g2m::DType::F32, 8192u, kIdxHeads, 16u),
                            t_iw, t_pos, make_t2(buf_sh.address(), g2m::DType::F32, kScoreStride, kToks), t_pt
                        };
                        const uint32_t sr[7] = {8192u, 1u, 0u, tmap_full[0], tmap_full[1], tmap_full[2], tmap_full[3]};
                        const int sig = (ri < 6) ? ((ri + 2) * 2) : -1;
                        pl_g64.add_tpc_grid(k_red_sh, tr, sr, {2048u, 1, 1, 1, 1}, 0u, 24u, ri * 2 + 1, tmpl_t16.signal_count, sig, 0xa, {}, 0u, {}, fence);
                    };
                    emit_g(0); emit_m(0); emit_g(1); emit_m(1);
                    for (int ri = 2; ri < 8; ++ri) { emit_r(ri - 2); emit_g(ri); emit_m(ri); }
                    emit_r(6); emit_r(7);
                }
                pl_g64.prepare();

                auto time_us = [&](g2m::DirectPlan& pl, int iters = 20) -> double {
                    for (int w = 0; w < 3; ++w) pl.run();
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int i = 0; i < iters; ++i) pl.run();
                    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                    return us / double(iters);
                };
                double g1_us = 0, g8_us = 0, g64_us = 0;
                for (int r = 0; r < 3; ++r) {
                    g1_us += time_us(pl_g1);
                    g8_us += time_us(pl_g8);
                    g64_us += time_us(pl_g64);
                }
                g1_us /= 3.0; g8_us /= 3.0; g64_us /= 3.0;
                const double g1_64_us = g1_us * 8.0;  // 64 slots = 8 x 8 slots
                std::printf("[BENCH] silicon w2_1_dense_indexer_isolated (1 shared 8192-row page): "
                            "G=8: %.1f -> %.1f us (%.2fx) | G=64(128tok): %.1f -> %.1f us (%.2fx!)\n",
                            g1_us, g8_us, g1_us / g8_us, g1_64_us, g64_us, g1_64_us / g64_us);
            }

            // Phase 8 W0.1 silicon gate: 50 MHz async device-tick profiler invariants
            // (all-24-TPC capture, DAG-aware MME t_end, reset stale-slot restoration, overflow sink_slot, 32-bit wrap).
            {
                if (rt.device_tick_enabled() || rt.device_tick_dropped() != 0u || !rt.collect_device_ticks().empty()) {
                    throw std::runtime_error("W0.1 tick_prof: expected disabled/empty state before enable");
                }
                rt.enable_device_tick_profiler(256u);  // static [0..126], dyn [127..254] (128 slots), sink=255
                if (!rt.device_tick_enabled() || rt.device_tick_dropped() != 0u) {
                    throw std::runtime_error("W0.1 tick_prof: failed to enable profiler");
                }
                const g2m::DirectTpcTensor tu[5] = {t_ik_f4, t_ik_sc, t_sk, t_pos, t_pt};
                const uint32_t su[4] = {8192u, 0u, 1u, 1u};
                g2m::DirectPlan pl_a(rt), pl_b(rt), pl_dag(rt);
                pl_a.set_prof_tag("w01_plan_a");
                pl_a.add_tpc_grid(k_unpack, tu, su, {24u, 1, 1, 1, 1}, 0u, 24u, -1, 0u, -1);
                pl_a.prepare();

                pl_b.set_prof_tag("w01_plan_b");
                pl_b.add_tpc_grid(k_unpack, tu, su, {24u, 1, 1, 1, 1}, 0u, 24u, -1, 0u, -1);
                pl_b.prepare();

                // DAG plan: TPC(0) -> MME_0(sob 0->1) -> TPC_mid(sob 1->2) -> MME_1(sob 2->host).
                // MME_0 is NOT last_mme_si, yet MME_1 transitively depends on MME_0 via TPC_mid -> must have has_end=true!
                pl_dag.set_prof_tag("w01_plan_dag");
                pl_dag.add_tpc_grid(k_unpack, tu, su, {24u, 1, 1, 1, 1}, 0u, 24u, -1, 0u, 0);
                pl_dag.add_mme(tmpl_t2, buf_iq.address(), s_k, s_d, 0, 0, 24u, 1);
                pl_dag.add_tpc_grid(k_unpack, tu, su, {24u, 1, 1, 1, 1}, 0u, 24u, 1, tmpl_t2.signal_count, 2);
                pl_dag.add_mme(tmpl_t2, buf_iq.address(), s_k, s_d, 0, 2, 24u, -1);
                pl_dag.prepare();

                // 1) Basic all-24-TPC + DAG MME capture check
                rt.reset_device_tick_buffer();
                pl_a.run();
                pl_dag.run();
                const auto ev1 = rt.collect_device_ticks();
                int dag_mme_ended = 0, dag_tpc_ended = 0;
                for (const auto& e : ev1) {
                    if (!e.has_end) throw std::runtime_error("W0.1 tick_prof: unexpected has_end=false on " + e.plan_tag);
                    const int32_t dur = static_cast<int32_t>(e.t_end_max - e.t_start_min);
                    const int32_t skew = static_cast<int32_t>(e.t_end_max - e.t_end_min);
                    if (dur <= 0 || skew < 0 || skew > dur) {
                        throw std::runtime_error("W0.1 tick_prof: invalid dur/skew on " + e.plan_tag +
                                                 " dur=" + std::to_string(dur) + " skew=" + std::to_string(skew));
                    }
                    if (e.plan_tag == "w01_plan_dag") {
                        if (e.is_mme) ++dag_mme_ended;
                        else ++dag_tpc_ended;
                    }
                }
                if (dag_mme_ended != 2 || dag_tpc_ended != 2) {
                    throw std::runtime_error("W0.1 tick_prof: expected 2 MME + 2 TPC ended events in DAG, got " +
                                             std::to_string(dag_mme_ended) + "/" + std::to_string(dag_tpc_ended));
                }

                // 2) reset_device_tick_buffer() stale-slot protection:
                // Rebind pl_a to dyn_base+0, reset (restoring pl_a to its static slot), rebind pl_b to dyn_base+0,
                // run pl_b, sleep 2 ms, then run pl_a WITHOUT rebinding -> pl_b's dyn slot MUST NOT be overwritten!
                rt.reset_device_tick_buffer();
                pl_a.rebind_tick_slots("rebind_a_old");
                pl_a.run();
                rt.reset_device_tick_buffer();
                pl_b.rebind_tick_slots("rebind_b_new");
                pl_b.run();
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
                pl_a.run();
                const auto ev2 = rt.collect_device_ticks();
                const g2m::DirectTickEvent* eb = nullptr;
                const g2m::DirectTickEvent* ea = nullptr;
                for (const auto& e : ev2) {
                    if (e.plan_tag == "rebind_b_new") eb = &e;
                    if (e.plan_tag == "w01_plan_a") ea = &e;
                }
                if (!eb || !ea) {
                    throw std::runtime_error("W0.1 tick_prof: stale-slot test missing rebind_b_new or restored w01_plan_a");
                }
                const int32_t gap_ba = static_cast<int32_t>(ea->t_start_min - eb->t_end_max);
                if (gap_ba < 50000) {  // >= 1 ms @ 50 MHz (slept 2 ms)
                    throw std::runtime_error("W0.1 tick_prof: stale-slot overwrite detected! gap_ba=" + std::to_string(gap_ba));
                }

                // 3) Overflow sink_slot protection (dyn_cap = 128 for max_slots = 256):
                rt.reset_device_tick_buffer();
                for (int k = 0; k < 128; ++k) {
                    pl_a.rebind_tick_slots("ovf_" + std::to_string(k));
                }
                if (rt.device_tick_dropped() != 0u) {
                    throw std::runtime_error("W0.1 tick_prof: unexpected drop before capacity");
                }
                pl_a.run();  // writes to last valid dyn slot (ovf_127)
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
                pl_a.rebind_tick_slots("ovf_128_overflow");  // overflows -> must redirect to sink_slot!
                if (rt.device_tick_dropped() != 1u) {
                    throw std::runtime_error("W0.1 tick_prof: expected dropped=1 on overflow, got " +
                                             std::to_string(rt.device_tick_dropped()));
                }
                pl_a.run();  // writes to sink_slot, MUST NOT touch ovf_127!
                pl_b.run();  // static timestamp AFTER 2 ms sleep
                const auto ev3 = rt.collect_device_ticks();
                const g2m::DirectTickEvent* e127 = nullptr;
                const g2m::DirectTickEvent* eb3 = nullptr;
                for (const auto& e : ev3) {
                    if (e.plan_tag == "ovf_127") e127 = &e;
                    if (e.plan_tag == "w01_plan_b") eb3 = &e;
                }
                if (!e127 || !eb3) {
                    throw std::runtime_error("W0.1 tick_prof: overflow sink test missing ovf_127 or w01_plan_b");
                }
                const int32_t gap_ovf = static_cast<int32_t>(eb3->t_start_min - e127->t_end_max);
                if (gap_ovf < 50000) {
                    throw std::runtime_error("W0.1 tick_prof: overflow overwrote ovf_127! gap_ovf=" + std::to_string(gap_ovf));
                }

                // 4) 32-bit 50 MHz wraparound modular delta & sorting check:
                {
                    const uint32_t w0 = 0xFFFFFFF0u;
                    const uint32_t w1 = 0x00000020u;
                    const int32_t d_wrap = static_cast<int32_t>(w1 - w0);
                    if (d_wrap != 0x30) {
                        throw std::runtime_error("W0.1 tick_prof: 32-bit wrap delta failed");
                    }
                }
                std::printf("[PASS] silicon phase8_w01_device_tick_profiler (24-TPC + DAG MME 2/2 + reset stale-slot gap=%.2f ms + overflow sink dropped=1 gap=%.2f ms + 32b wrap)\n",
                            double(gap_ba) / (rt.device_tick_mhz() * 1000.0),
                            double(gap_ovf) / (rt.device_tick_mhz() * 1000.0));
            }
        }

        // Phase 8 W2.3 Mandatory Silicon Gate: Calibrated syn_sync_delay Hardware Overlap & Barrier Slope Test!
        // Uses compute-bound dsv41_hc_sinkhorn_only_gaudi2 (zero HBM contention, runtime linear in sinkhorn_iters)
        // on disjoint SameTpcPartition (Bg: TPC 12..23, iters=2400; Probe(k): TPC 0..5, iters=300*k, k=1..4):
        //   - Serial (Bg -> SOB 0 -> Probe): OLS slope d(T_serial)/d(T_probe) MUST be 1.00 +- 0.02 + gap >= 0
        //   - Overlapped (Bg || Probe, fence=3 vs fence=2): OLS slope d(T_overlap)/d(T_probe) MUST be 0.00 +- 0.05
        //     + 100% byte-exact output parity vs solo runs
        //   - Producer -> SOB 0 -> Data-Dependent Consumer (add_bf16): gap >= 0 AND byte-exact HBM visibility!
        if (suite == "all" || suite == "sync_slope") {
            if (!rt.device_tick_enabled()) {
                rt.enable_device_tick_profiler(256u);
            }
            const uint64_t k_sink = rt.load_tpc_elf(obj_dir + "/dsv41_hc_sinkhorn_only_gaudi2.o");
            const uint64_t k_add  = rt.load_tpc_elf(obj_dir + "/g2m_test_add_bf16_gaudi2.o");

            auto f32_bits_u = [](float v) -> uint32_t {
                uint32_t u = 0;
                std::memcpy(&u, &v, 4);
                return u;
            };
            auto mk1 = [](uint64_t a, g2m::DType dt, uint32_t d0) {
                g2m::DirectTpcTensor t;
                t.addr = a; t.dtype = dt; t.dims = 1;
                t.sizes[0] = d0; t.sizes[1] = 1; t.sizes[2] = 1; t.sizes[3] = 1; t.sizes[4] = 1;
                t.strides[0] = 1; t.strides[1] = 1; t.strides[2] = 1; t.strides[3] = 1; t.strides[4] = 1;
                return t;
            };
            auto mk2 = [](uint64_t a, g2m::DType dt, uint32_t d0, uint32_t d1) {
                g2m::DirectTpcTensor t;
                t.addr = a; t.dtype = dt; t.dims = 2;
                t.sizes[0] = d0; t.sizes[1] = d1; t.sizes[2] = 1; t.sizes[3] = 1; t.sizes[4] = 1;
                t.strides[0] = 1; t.strides[1] = d0; t.strides[2] = 1; t.strides[3] = 1; t.strides[4] = 1;
                return t;
            };

            constexpr uint32_t kTBg = 12u;
            constexpr uint32_t kTPr = 6u;
            constexpr uint32_t kItersBg = 2400u;
            const uint32_t kItersPr[4] = {300u, 600u, 900u, 1200u};

            g2m::DeviceBuffer buf_mix_bg(dev, 4096), buf_mix_pr(dev, 4096);
            g2m::DeviceBuffer buf_sc(dev, 4096), buf_bs(dev, 4096);
            g2m::DeviceBuffer buf_pre_bg(dev, 4096), buf_post_bg(dev, 4096), buf_comb_bg(dev, 4096);
            g2m::DeviceBuffer buf_pre_pr(dev, 4096), buf_post_pr(dev, 4096), buf_comb_pr(dev, 4096);
            g2m::DeviceBuffer buf_add_out(dev, 4096);

            std::vector<float> h_mix_bg(24 * kTBg), h_mix_pr(24 * kTPr), h_sc(3, 0.12f), h_bs(24, 0.0f);
            for (size_t i = 0; i < h_mix_bg.size(); ++i) h_mix_bg[i] = 0.05f * std::sin(float(i + 1) * 0.37f);
            for (size_t i = 0; i < h_mix_pr.size(); ++i) h_mix_pr[i] = 0.05f * std::cos(float(i + 3) * 0.29f);
            for (size_t i = 0; i < h_bs.size(); ++i) h_bs[i] = 0.02f * std::sin(float(i + 5) * 0.19f);
            rt.pdma_h2d_sync(h_mix_bg.data(), buf_mix_bg.address(), h_mix_bg.size() * 4);
            rt.pdma_h2d_sync(h_mix_pr.data(), buf_mix_pr.address(), h_mix_pr.size() * 4);
            rt.pdma_h2d_sync(h_sc.data(), buf_sc.address(), h_sc.size() * 4);
            rt.pdma_h2d_sync(h_bs.data(), buf_bs.address(), h_bs.size() * 4);

            const g2m::DirectTpcTensor t_bg[6] = {
                mk2(buf_mix_bg.address(), g2m::DType::F32, 24u, kTBg),
                mk1(buf_sc.address(), g2m::DType::F32, 3u),
                mk1(buf_bs.address(), g2m::DType::F32, 24u),
                mk2(buf_pre_bg.address(), g2m::DType::F32, 4u, kTBg),
                mk2(buf_post_bg.address(), g2m::DType::F32, 4u, kTBg),
                mk2(buf_comb_bg.address(), g2m::DType::F32, 16u, kTBg),
            };
            const g2m::DirectTpcTensor t_pr[6] = {
                mk2(buf_mix_pr.address(), g2m::DType::F32, 24u, kTPr),
                mk1(buf_sc.address(), g2m::DType::F32, 3u),
                mk1(buf_bs.address(), g2m::DType::F32, 24u),
                mk2(buf_pre_pr.address(), g2m::DType::F32, 4u, kTPr),
                mk2(buf_post_pr.address(), g2m::DType::F32, 4u, kTPr),
                mk2(buf_comb_pr.address(), g2m::DType::F32, 16u, kTPr),
            };
            const uint32_t s_bg[2] = {f32_bits_u(1e-6f), kItersBg};

            auto measure_plan = [&](g2m::DirectPlan& pl, int warmup, int reps,
                                    bool check_serial_gap, double* min_gap_us_out) -> double {
                const double mhz = rt.device_tick_mhz();
                for (int w = 0; w < warmup; ++w) {
                    rt.reset_device_tick_buffer();
                    pl.run();
                }
                std::vector<double> durs;
                durs.reserve(size_t(reps));
                double min_gap = 1e30;
                for (int r = 0; r < reps; ++r) {
                    rt.reset_device_tick_buffer();
                    pl.run();
                    const auto ev = rt.collect_device_ticks();
                    if (ev.empty()) throw std::runtime_error("sync_slope: empty device tick events");
                    uint32_t t0 = ev[0].t_start_min;
                    uint32_t t1 = ev[0].t_end_max;
                    for (const auto& e : ev) {
                        if (!e.has_end) throw std::runtime_error("sync_slope: has_end=false");
                        if (static_cast<int32_t>(e.t_start_min - t0) < 0) t0 = e.t_start_min;
                        if (static_cast<int32_t>(e.t_end_max - t1) > 0) t1 = e.t_end_max;
                    }
                    durs.push_back(double(static_cast<int32_t>(t1 - t0)) / mhz);
                    if (check_serial_gap) {
                        if (ev.size() < 2u) throw std::runtime_error("sync_slope: expected 2 stages for serial gap");
                        const double gap_us = double(static_cast<int32_t>(ev[1].t_start_min - ev[0].t_end_max)) / mhz;
                        if (gap_us < min_gap) min_gap = gap_us;
                    }
                }
                if (min_gap_us_out) *min_gap_us_out = min_gap;
                std::sort(durs.begin(), durs.end());
                return durs[durs.size() / 2];
            };

            // Solo Bg reference
            g2m::DirectPlan pl_bg(rt);
            pl_bg.set_prof_tag("slope_bg");
            pl_bg.add_tpc_grid(k_sink, t_bg, s_bg, {kTBg, 1, 1, 1, 1}, 0u, 12u, -1, 0u, -1, 0xa, {}, 0u, {}, 3, 12u);
            pl_bg.prepare();
            const double t_bg_us = measure_plan(pl_bg, 3, 15, false, nullptr);
            std::vector<uint8_t> ref_bg(16 * kTBg * 4);
            rt.pdma_d2h_sync(buf_comb_bg.address(), ref_bg.data(), ref_bg.size());

            double t_probe[4] = {}, t_serial[4] = {}, t_overlap[4] = {};
            double min_ser_gap = 1e30;
            std::vector<uint8_t> got_bg(ref_bg.size()), got_pr(16 * kTPr * 4), ref_pr(16 * kTPr * 4);
            const std::vector<uint8_t> poison_bg(ref_bg.size(), 0x5Au);
            const std::vector<uint8_t> poison_pr(ref_pr.size(), 0xA5u);

            for (int k = 0; k < 4; ++k) {
                const uint32_t s_pr[2] = {f32_bits_u(1e-6f), kItersPr[k]};

                // 1) Solo Probe(k)
                g2m::DirectPlan pl_pr(rt);
                pl_pr.set_prof_tag("slope_pr_" + std::to_string(k));
                pl_pr.add_tpc_grid(k_sink, t_pr, s_pr, {kTPr, 1, 1, 1, 1}, 0u, 6u, -1, 0u, -1, 0xa, {}, 0u, {}, 2, 0u);
                pl_pr.prepare();
                t_probe[k] = measure_plan(pl_pr, 3, 15, false, nullptr);
                rt.pdma_d2h_sync(buf_comb_pr.address(), ref_pr.data(), ref_pr.size());

                // 2) Serial: Bg (TPC 12..23, sig SOB 0) -> Probe(k) (TPC 0..5, wait SOB 0 target=12)
                g2m::DirectPlan pl_ser(rt);
                pl_ser.set_prof_tag("slope_ser_" + std::to_string(k));
                pl_ser.add_tpc_grid(k_sink, t_bg, s_bg, {kTBg, 1, 1, 1, 1}, 0u, 12u, -1, 0u, 0, 0xa, {}, 0u, {}, 3, 12u);
                pl_ser.add_tpc_grid(k_sink, t_pr, s_pr, {kTPr, 1, 1, 1, 1}, 0u, 6u, 0, 12u, -1, 0xa, {}, 0u, {}, 3, 0u);
                pl_ser.prepare();
                double g_us = 0.0;
                t_serial[k] = measure_plan(pl_ser, 3, 15, true, &g_us);
                if (g_us < min_ser_gap) min_ser_gap = g_us;

                // 3) Overlapped: Bg (TPC 12..23, fence=3) || Probe(k) (TPC 0..5, fence=2)
                rt.pdma_h2d_sync(poison_bg.data(), buf_comb_bg.address(), poison_bg.size());
                rt.pdma_h2d_sync(poison_pr.data(), buf_comb_pr.address(), poison_pr.size());
                g2m::DirectPlan pl_ovl(rt);
                pl_ovl.set_prof_tag("slope_ovl_" + std::to_string(k));
                pl_ovl.add_tpc_grid(k_sink, t_bg, s_bg, {kTBg, 1, 1, 1, 1}, 0u, 12u, -1, 0u, -1, 0xa, {}, 0u, {}, 3, 12u);
                pl_ovl.add_tpc_grid(k_sink, t_pr, s_pr, {kTPr, 1, 1, 1, 1}, 0u, 6u, -1, 0u, -1, 0xa, {}, 0u, {}, 2, 0u);
                pl_ovl.prepare();
                t_overlap[k] = measure_plan(pl_ovl, 3, 15, false, nullptr);
                rt.pdma_d2h_sync(buf_comb_bg.address(), got_bg.data(), got_bg.size());
                rt.pdma_d2h_sync(buf_comb_pr.address(), got_pr.data(), got_pr.size());
                if (got_bg != ref_bg || got_pr != ref_pr) {
                    throw std::runtime_error("sync_slope: overlapped SameTpcPartition output mismatch at k=" + std::to_string(k));
                }
            }

            auto ols_slope = [](const double x[4], const double y[4]) -> double {
                double mx = 0.0, my = 0.0;
                for (int i = 0; i < 4; ++i) { mx += x[i]; my += y[i]; }
                mx *= 0.25; my *= 0.25;
                double num = 0.0, den = 0.0;
                for (int i = 0; i < 4; ++i) {
                    num += (x[i] - mx) * (y[i] - my);
                    den += (x[i] - mx) * (x[i] - mx);
                }
                return (den > 0.0) ? (num / den) : 0.0;
            };
            const double slope_ser = ols_slope(t_probe, t_serial);
            const double slope_ovl = ols_slope(t_probe, t_overlap);

            // 4) Data-Dependent Producer (TPC 12..23) -> SOB 0 (12 cred) -> Consumer add_bf16 (TPC 0..1)
            const std::vector<uint8_t> poison_1k(1024, 0x5Au);
            rt.pdma_h2d_sync(poison_1k.data(), buf_comb_bg.address(), poison_1k.size());
            rt.pdma_h2d_sync(poison_1k.data(), buf_add_out.address(), poison_1k.size());
            const g2m::DirectTpcTensor t_add[2] = {
                mk2(buf_comb_bg.address(), g2m::DType::BF16, 128u, 2u),
                mk2(buf_add_out.address(), g2m::DType::BF16, 128u, 2u),
            };
            const uint32_t s_add[1] = {f32_bits_u(1.0f)};
            g2m::DirectPlan pl_dep(rt);
            pl_dep.set_prof_tag("slope_dep");
            pl_dep.add_tpc_grid(k_sink, t_bg, s_bg, {kTBg, 1, 1, 1, 1}, 0u, 12u, -1, 0u, 0, 0xa, {}, 0u, {}, 3, 12u);
            pl_dep.add_tpc_grid(k_add, t_add, s_add, {1u, 2u, 1, 1, 1}, 1u, 2u, 0, 12u, -1, 0xa, {}, 0u, {}, 2, 0u);
            pl_dep.prepare();
            double dep_gap_us = 0.0;
            (void)measure_plan(pl_dep, 1, 5, true, &dep_gap_us);
            std::vector<uint16_t> got_add(256);
            rt.pdma_d2h_sync(buf_add_out.address(), got_add.data(), 512);
            // Reference: run add_bf16 alone on ref_bg (first 512 B = 256 BF16 elements)
            rt.pdma_h2d_sync(ref_bg.data(), buf_comb_bg.address(), 512);
            rt.pdma_h2d_sync(poison_1k.data(), buf_add_out.address(), 512);
            g2m::DirectPlan pl_add_ref(rt);
            pl_add_ref.add_tpc_grid(k_add, t_add, s_add, {1u, 2u, 1, 1, 1}, 1u, 2u, -1, 0u, -1, 0xa, {}, 0u, {}, 2, 0u);
            pl_add_ref.prepare();
            pl_add_ref.run();
            std::vector<uint16_t> ref_add(256);
            rt.pdma_d2h_sync(buf_add_out.address(), ref_add.data(), 512);
            if (got_add != ref_add) {
                throw std::runtime_error("sync_slope: data-dependent Producer->SOB->Consumer output mismatch (missing barrier!)");
            }
            // Allow <= 0.50 us LBW-ring timestamp read skew between TPC 23 post-signal stamp & TPC 0 post-fence stamp
            // (a missing barrier on T_bg ~ 150-300 us produces dep_gap ~ -T_bg << -0.50 us!).
            if (min_ser_gap < -0.50 || dep_gap_us < -0.50) {
                throw std::runtime_error("sync_slope: missing barrier gap detected (ser=" + std::to_string(min_ser_gap) +
                                         " us, dep=" + std::to_string(dep_gap_us) + " us)");
            }
            if (std::fabs(slope_ser - 1.0) > 0.02) {
                throw std::runtime_error("sync_slope: serial OLS slope " + std::to_string(slope_ser) + " outside 1.00 +- 0.02");
            }
            if (std::fabs(slope_ovl) > 0.05) {
                throw std::runtime_error("sync_slope: overlap OLS slope " + std::to_string(slope_ovl) + " outside 0.00 +- 0.05");
            }
            std::printf("[PASS] silicon phase8_w23_sync_slope (T_bg=%.1f us | T_pr=[%.1f,%.1f,%.1f,%.1f] | "
                        "T_ser=[%.1f,%.1f,%.1f,%.1f] slope=%.4f [1.00+-0.02] | "
                        "T_ovl=[%.1f,%.1f,%.1f,%.1f] slope=%.4f [0.00+-0.05] | "
                        "min_ser_gap=%.2f us dep_gap=%.2f us byte_exact=PASS)\n",
                        t_bg_us,
                        t_probe[0], t_probe[1], t_probe[2], t_probe[3],
                        t_serial[0], t_serial[1], t_serial[2], t_serial[3], slope_ser,
                        t_overlap[0], t_overlap[1], t_overlap[2], t_overlap[3], slope_ovl,
                        min_ser_gap, dep_gap_us);
        }

        if (suite == "all" || suite == "route_gate_eplb") {
            run_route_gate_eplb_silicon_suite(rt, dev, obj_dir);
        }

        if (suite == "all" || suite == "p9c_topk") {
            // Phase 9C-1 silicon unit test: indexer_topk_p1 (use_bm=1 @ 500K & use_bm=2 @ 1M) + indexer_topk vs CPU Top-512!
            const uint64_t k_p1 = rt.load_tpc_elf(obj_dir + "/dsv41_indexer_topk_p1_gaudi2.o");
            const uint64_t k_p2 = rt.load_tpc_elf(obj_dir + "/dsv41_indexer_topk_gaudi2.o");

            constexpr uint32_t kT = 4u;
            constexpr uint32_t kTopK = 512u;
            constexpr uint32_t kMaxN = 1048576u;
            constexpr uint32_t kMaxB = kMaxN / 8u;
            g2m::DeviceBuffer buf_scores(dev, uint64_t(kMaxN) * kT * 4ull);
            g2m::DeviceBuffer buf_pos(dev, 64u * 4u);
            g2m::DeviceBuffer buf_cblk(dev, 2048ull * kT * 4ull);
            g2m::DeviceBuffer buf_ccnt(dev, 64ull * kT * 4ull);
            g2m::DeviceBuffer buf_cbmx(dev, uint64_t(kMaxB) * kT * 4ull);
            g2m::DeviceBuffer buf_tval(dev, uint64_t(kTopK) * 24ull * kT * 4ull);
            g2m::DeviceBuffer buf_tidx(dev, uint64_t(kTopK) * 24ull * kT * 4ull);
            g2m::DeviceBuffer buf_tcnt(dev, 64ull * 24ull * kT * 4ull);
            g2m::DeviceBuffer buf_cidx(dev, uint64_t(kTopK) * kT * 4ull);
            g2m::DeviceBuffer buf_sval(dev, uint64_t(kTopK) * kT * 4ull);
            g2m::DeviceBuffer buf_scvl(dev, 2048ull * kT * 4ull);

            auto mk1 = [](uint64_t a, g2m::DType dt, uint32_t d0) {
                g2m::DirectTpcTensor t;
                t.addr = a; t.dtype = dt; t.dims = 1;
                t.sizes[0] = d0; t.sizes[1] = 1; t.sizes[2] = 1; t.sizes[3] = 1; t.sizes[4] = 1;
                t.strides[0] = 1; t.strides[1] = 1; t.strides[2] = 1; t.strides[3] = 1; t.strides[4] = 1;
                return t;
            };
            auto mk2 = [](uint64_t a, g2m::DType dt, uint32_t d0, uint32_t d1) {
                g2m::DirectTpcTensor t;
                t.addr = a; t.dtype = dt; t.dims = 2;
                t.sizes[0] = d0; t.sizes[1] = d1; t.sizes[2] = 1; t.sizes[3] = 1; t.sizes[4] = 1;
                t.strides[0] = 1; t.strides[1] = d0; t.strides[2] = 1; t.strides[3] = 1; t.strides[4] = 1;
                return t;
            };
            auto mk3 = [](uint64_t a, g2m::DType dt, uint32_t d0, uint32_t d1, uint32_t d2) {
                g2m::DirectTpcTensor t;
                t.addr = a; t.dtype = dt; t.dims = 3;
                t.sizes[0] = d0; t.sizes[1] = d1; t.sizes[2] = d2; t.sizes[3] = 1; t.sizes[4] = 1;
                t.strides[0] = 1; t.strides[1] = d0; t.strides[2] = d0 * d1; t.strides[3] = 1; t.strides[4] = 1;
                return t;
            };

            const int test_ns[3] = {500000, 999936, 999939};
            const int test_ratios[3] = {2, 1, 1};
            std::vector<float> h_scores(size_t(kMaxN) * kT, -1.0e30f);
            for (int ci = 0; ci < 3; ++ci) {
                const int N = test_ns[ci];
                const int ratio = test_ratios[ci];
                const int pos_val = (ratio == 2) ? (2 * N - 1) : (N - 1);
                std::vector<int32_t> h_pos(64, pos_val);
                for (uint32_t t = 0; t < kT; ++t) {
                    float* row = h_scores.data() + size_t(t) * kMaxN;
                    std::mt19937 rng(202609u + ci * 100u + t * 17u);
                    if (t == 0) {
                        // Concentrated dense realistic scores
                        std::normal_distribution<float> nd(5.0f, 1.2f);
                        for (int i = 0; i < N; ++i) row[i] = nd(rng);
                    } else if (t == 1) {
                        // Heavy ties right at Top-512 threshold (including non-mod4 tail when N=999939)
                        for (int i = 0; i < N; ++i) row[i] = -2.0f + float(i % 7) * 0.1f;
                        for (int i = 0; i < 300; ++i) row[(i * 1597) % N] = 10.0f + float(i) * 0.01f;
                        for (int i = 0; i < 1200; ++i) row[(i * 791 + 13) % N] = 8.5f;
                        if (N > 999936) {
                            row[N - 7] = 12.5f;
                            row[N - 3] = 8.5f;
                            row[N - 2] = 8.5f;
                            row[N - 1] = 8.5f;
                        }
                    } else if (t == 2) {
                        // Skewed: all Top-512 inside 2 partitions
                        std::uniform_real_distribution<float> ud(-5.0f, 1.0f);
                        for (int i = 0; i < N; ++i) row[i] = ud(rng);
                        for (int i = 0; i < 400; ++i) row[1000 + i * 3] = 20.0f + float(i) * 0.02f;
                        for (int i = 0; i < 200; ++i) row[(N / 2) + i * 5] = 18.0f + float(i) * 0.02f;
                        if (N > 999936) {
                            row[N - 5] = 25.0f;
                            row[N - 1] = 25.5f;
                        }
                    } else {
                        // Extreme dynamic range + negative values + near-zero u16 floor
                        std::uniform_real_distribution<float> ud(-1e5f, -1e-2f);
                        for (int i = 0; i < N; ++i) row[i] = ud(rng);
                        for (int i = 0; i < 600; ++i) row[(i * 1009 + 7) % N] = -0.001f + float(i) * 0.0005f;
                        if (N > 999936) {
                            row[N - 6] = 1.0f;
                            row[N - 2] = 0.5f;
                        }
                    }
                }
                rt.pdma_h2d_sync(h_scores.data(), buf_scores.address(), uint32_t(h_scores.size() * 4));
                rt.pdma_h2d_sync(h_pos.data(), buf_pos.address(), uint32_t(h_pos.size() * 4));

                g2m::DirectTpcTensor t_p1[8] = {
                    mk2(buf_scores.address(), g2m::DType::F32, kMaxN, kT),
                    mk1(buf_pos.address(), g2m::DType::I32, kT),
                    mk2(buf_cblk.address(), g2m::DType::I32, 2048u, kT),
                    mk2(buf_ccnt.address(), g2m::DType::I32, 64u, kT),
                    mk2(buf_cbmx.address(), g2m::DType::F32, kMaxB, kT),
                    mk3(buf_tval.address(), g2m::DType::F32, kTopK, 24u, kT),
                    mk3(buf_tidx.address(), g2m::DType::I32, kTopK, 24u, kT),
                    mk3(buf_tcnt.address(), g2m::DType::I32, 64u, 24u, kT),
                };
                g2m::DirectTpcTensor t_p2[10] = {
                    mk1(buf_pos.address(), g2m::DType::I32, kT),
                    mk2(buf_cblk.address(), g2m::DType::I32, 2048u, kT),
                    mk2(buf_ccnt.address(), g2m::DType::I32, 64u, kT),
                    mk2(buf_cbmx.address(), g2m::DType::F32, kMaxB, kT),
                    mk3(buf_tval.address(), g2m::DType::F32, kTopK, 24u, kT),
                    mk3(buf_tidx.address(), g2m::DType::I32, kTopK, 24u, kT),
                    mk3(buf_tcnt.address(), g2m::DType::I32, 64u, 24u, kT),
                    mk2(buf_cidx.address(), g2m::DType::I32, kTopK, kT),
                    mk2(buf_sval.address(), g2m::DType::F32, kTopK, kT),
                    mk2(buf_scvl.address(), g2m::DType::F32, 2048u, kT),
                };
                const uint32_t s0[6] = {uint32_t(ratio), 0u, 0u, kTopK, 2048u, 0u};
                const uint32_t s1[6] = {uint32_t(ratio), 0u, 0u, kTopK, 2048u, 1u};
                g2m::DirectPlan pl(rt);
                pl.add_tpc_grid(k_p1, t_p1, s0, {24u * kT, 1, 1, 1, 1}, 0u, 24u, -1, 0u, 0);
                pl.add_tpc_grid(k_p1, t_p1, s1, {24u * kT, 1, 1, 1, 1}, 0u, 24u, 0, 24u, 1);
                pl.add_tpc_grid(k_p2, t_p2, s0, {kT, 1, 1, 1, 1}, 0u, kT, 1, 24u, 2);
                pl.add_tpc_grid(k_p2, t_p2, s1, {kT, 1, 1, 1, 1}, 0u, kT, 2, kT, -1);
                pl.prepare();
                pl.run();

                std::vector<int32_t> got_idx(size_t(kTopK) * kT, -1);
                rt.pdma_d2h_sync(buf_cidx.address(), got_idx.data(), uint32_t(got_idx.size() * 4));
                for (uint32_t t = 0; t < kT; ++t) {
                    const float* row = h_scores.data() + size_t(t) * kMaxN;
                    std::vector<int> ref(static_cast<size_t>(N));
                    std::iota(ref.begin(), ref.end(), 0);
                    std::nth_element(ref.begin(), ref.begin() + kTopK, ref.end(), [&](int a, int b) {
                        return (row[a] != row[b]) ? (row[a] > row[b]) : (a < b);
                    });
                    std::sort(ref.begin(), ref.begin() + kTopK, [&](int a, int b) {
                        return (row[a] != row[b]) ? (row[a] > row[b]) : (a < b);
                    });
                    const float thr = row[ref[kTopK - 1]];
                    std::vector<int> got(got_idx.begin() + size_t(t) * kTopK, got_idx.begin() + size_t(t + 1) * kTopK);
                    std::vector<int> got_s = got;
                    std::sort(got_s.begin(), got_s.end());
                    for (uint32_t k = 0; k < kTopK; ++k) {
                        if (got_s[k] < 0 || got_s[k] >= N) {
                            throw std::runtime_error("p9c_topk: OOB idx=" + std::to_string(got_s[k]) +
                                                     " at N=" + std::to_string(N) + " t=" + std::to_string(t));
                        }
                        if (k > 0 && got_s[k] == got_s[k - 1]) {
                            throw std::runtime_error("p9c_topk: duplicate idx=" + std::to_string(got_s[k]) +
                                                     " at N=" + std::to_string(N) + " t=" + std::to_string(t));
                        }
                    }
                    // Compare exact u16-ordered threshold (since topk_p1 filters at ordered-u16 granularity, Stage 2 merges exact F32!)
                    auto f32_to_u16 = [](float x) -> uint32_t {
                        uint32_t b; std::memcpy(&b, &x, 4);
                        const uint32_t ord = (b & 0x80000000u) ? ~b : (b ^ 0x80000000u);
                        return ord >> 16;
                    };
                    const uint32_t thr_u16 = std::max<uint32_t>(256u, f32_to_u16(thr));
                    int strict_miss = 0, sub_thr = 0;
                    for (uint32_t k = 0; k < kTopK; ++k) {
                        if (row[got[k]] < thr && std::max<uint32_t>(256u, f32_to_u16(row[got[k]])) < thr_u16) ++sub_thr;
                    }
                    for (uint32_t k = 0; k < kTopK; ++k) {
                        const int ri = ref[k];
                        if (std::max<uint32_t>(256u, f32_to_u16(row[ri])) > thr_u16) {
                            if (!std::binary_search(got_s.begin(), got_s.end(), ri)) ++strict_miss;
                        }
                    }
                    if (strict_miss > 0 || sub_thr > 0) {
                        throw std::runtime_error("p9c_topk: mismatch at N=" + std::to_string(N) + " t=" + std::to_string(t) +
                                                 " strict_miss=" + std::to_string(strict_miss) +
                                                 " sub_thr=" + std::to_string(sub_thr));
                    }
                }
            }
            std::printf("[PASS] silicon phase9c_topk_1m_parity (N=500K [use_bm=1], N=999936 & N=999939 [use_bm=2, non-mod4 tail], 4 adversarial dists x 512 exact Top-K, 0 misses, 0 dups)\n");

            // P1.3: Long-Context Indexer Top-K & L20 cand_blocks Adversarial Parity (cm in {0, 1}):
            // Verifies 0 misses, 0 dups, 0 sub-threshold on N in {122880, 500000, 999936, 999939 [3 mod 4]} across
            // normal, heavy-tie, causal-recency p==23 overflow, and ALL-ZERO distributions + L20 Top-2048 cand_blocks!
            {
                const int b8_ns[4] = {122880, 500000, 999936, 999939};
                const int b8_ratios[4] = {1, 2, 1, 1};
                const uint32_t b8_cms[4] = {1u, 0u, 1u, 1u};
                std::vector<float> h_bmax(size_t(kMaxB) * kT, -1.0e30f);
                for (int ci = 0; ci < 4; ++ci) {
                    const int N = b8_ns[ci];
                    const int ratio = b8_ratios[ci];
                    const uint32_t cm_val = b8_cms[ci];
                    const int pos_val = (ratio == 2) ? (2 * N - 1) : (N - 1);
                    std::vector<int32_t> h_pos(64, pos_val);
                    std::fill(h_scores.begin(), h_scores.end(), -1.0e30f);
                    std::fill(h_bmax.begin(), h_bmax.end(), -1.0e30f);
                    for (uint32_t t = 0; t < kT; ++t) {
                        float* row = h_scores.data() + size_t(t) * kMaxN;
                        std::mt19937 rng(202613u + ci * 131u + t * 29u);
                        if (t == 0) {
                            std::normal_distribution<float> nd(5.0f, 1.2f);
                            for (int i = 0; i < N; ++i) row[i] = nd(rng);
                        } else if (t == 1) {
                            // Heavy ties right at Top-512 threshold + non-mod4 tail
                            for (int i = 0; i < N; ++i) row[i] = -2.0f + float(i % 7) * 0.1f;
                            for (int i = 0; i < 300; ++i) row[(i * 1597) % N] = 10.0f + float(i) * 0.01f;
                            for (int i = 0; i < 1200; ++i) row[(i * 791 + 13) % N] = 8.5f;
                            if (N > 999936) {
                                row[N - 7] = 12.5f;
                                row[N - 3] = 8.5f;
                                row[N - 2] = 8.5f;
                                row[N - 1] = 8.5f;
                            }
                        } else if (t == 2) {
                            // Skewed causal-recency overflow (>1500 hot keys inside last partition p==23 incl. partial tail -> triggers SLM binary search!)
                            std::uniform_real_distribution<float> ud(-5.0f, 1.0f);
                            for (int i = 0; i < N; ++i) row[i] = ud(rng);
                            const int hot0 = std::max(0, N - 3000);
                            for (int i = hot0; i < N; ++i) row[i] = 15.0f + float((i - hot0) % 1600) * 0.01f;
                            if (N > 999936) {
                                row[N - 5] = 35.0f;
                                row[N - 1] = 36.0f;
                            }
                        } else {
                            // Extreme ALL-ZERO / ALL-TIED distribution (tests ascending tie-break [0..511])
                            for (int i = 0; i < N; ++i) row[i] = 0.0f;
                        }
                        const int n_blk = (N + 7) >> 3;
                        float* brow = h_bmax.data() + size_t(t) * kMaxB;
                        for (int b = 0; b < n_blk; ++b) {
                            float mx = -1.0e30f;
                            const int j1 = std::min(N, (b + 1) * 8);
                            for (int j = b * 8; j < j1; ++j) {
                                if (row[j] > mx) mx = row[j];
                            }
                            brow[b] = mx;
                        }
                    }
                    std::vector<float> poison_bmax(size_t(kMaxB) * kT, -999.0f);
                    rt.pdma_h2d_sync(h_scores.data(), buf_scores.address(), uint32_t(h_scores.size() * 4));
                    rt.pdma_h2d_sync(poison_bmax.data(), buf_cbmx.address(), uint32_t(poison_bmax.size() * 4));
                    rt.pdma_h2d_sync(h_pos.data(), buf_pos.address(), uint32_t(h_pos.size() * 4));

                    g2m::DirectTpcTensor t_p1[8] = {
                        mk2(buf_scores.address(), g2m::DType::F32, kMaxN, kT),
                        mk1(buf_pos.address(), g2m::DType::I32, kT),
                        mk2(buf_cblk.address(), g2m::DType::I32, 2048u, kT),
                        mk2(buf_ccnt.address(), g2m::DType::I32, 64u, kT),
                        mk2(buf_cbmx.address(), g2m::DType::F32, kMaxB, kT),
                        mk3(buf_tval.address(), g2m::DType::F32, kTopK, 24u, kT),
                        mk3(buf_tidx.address(), g2m::DType::I32, kTopK, 24u, kT),
                        mk3(buf_tcnt.address(), g2m::DType::I32, 64u, 24u, kT),
                    };
                    g2m::DirectTpcTensor t_p2[10] = {
                        mk1(buf_pos.address(), g2m::DType::I32, kT),
                        mk2(buf_cblk.address(), g2m::DType::I32, 2048u, kT),
                        mk2(buf_ccnt.address(), g2m::DType::I32, 64u, kT),
                        mk2(buf_cbmx.address(), g2m::DType::F32, kMaxB, kT),
                        mk3(buf_tval.address(), g2m::DType::F32, kTopK, 24u, kT),
                        mk3(buf_tidx.address(), g2m::DType::I32, kTopK, 24u, kT),
                        mk3(buf_tcnt.address(), g2m::DType::I32, 64u, 24u, kT),
                        mk2(buf_cidx.address(), g2m::DType::I32, kTopK, kT),
                        mk2(buf_sval.address(), g2m::DType::F32, kTopK, kT),
                        mk2(buf_scvl.address(), g2m::DType::F32, 2048u, kT),
                    };
                    const uint32_t s0[6] = {uint32_t(ratio), 0u, cm_val, kTopK, 2048u, 0u};
                    const uint32_t s1[6] = {uint32_t(ratio), 0u, cm_val, kTopK, 2048u, 1u};
                    const uint32_t s0_p2[6] = {uint32_t(ratio), 0u, cm_val & 0xffu, kTopK, 2048u, 0u};
                    const uint32_t s1_p2[6] = {uint32_t(ratio), 0u, cm_val & 0xffu, kTopK, 2048u, 1u};
                    g2m::DirectPlan pl(rt);
                    pl.add_tpc_grid(k_p1, t_p1, s0, {24u * kT, 1, 1, 1, 1}, 0u, 24u, -1, 0u, 0);
                    pl.add_tpc_grid(k_p1, t_p1, s1, {24u * kT, 1, 1, 1, 1}, 0u, 24u, 0, 24u, 1);
                    pl.add_tpc_grid(k_p2, t_p2, s0_p2, {kT, 1, 1, 1, 1}, 0u, kT, 1, 24u, 2);
                    pl.add_tpc_grid(k_p2, t_p2, s1_p2, {kT, 1, 1, 1, 1}, 0u, kT, 2, kT, -1);
                    pl.prepare();
                    pl.run();

                    std::vector<int32_t> got_idx(size_t(kTopK) * kT, -1);
                    std::vector<int32_t> got_blk(size_t(2048u) * kT, -1);
                    rt.pdma_d2h_sync(buf_cidx.address(), got_idx.data(), uint32_t(got_idx.size() * 4));
                    if ((cm_val & 0xffu) == 1u) {
                        rt.pdma_d2h_sync(buf_cblk.address(), got_blk.data(), uint32_t(got_blk.size() * 4));
                    }
                    auto f32_to_u16 = [](float x) -> uint32_t {
                        uint32_t b; std::memcpy(&b, &x, 4);
                        const uint32_t ord = (b & 0x80000000u) ? ~b : (b ^ 0x80000000u);
                        return ord >> 16;
                    };
                    for (uint32_t t = 0; t < kT; ++t) {
                        const float* row = h_scores.data() + size_t(t) * kMaxN;
                        std::vector<int> ref(static_cast<size_t>(N));
                        std::iota(ref.begin(), ref.end(), 0);
                        std::nth_element(ref.begin(), ref.begin() + kTopK, ref.end(), [&](int a, int b) {
                            return (row[a] != row[b]) ? (row[a] > row[b]) : (a < b);
                        });
                        std::sort(ref.begin(), ref.begin() + kTopK, [&](int a, int b) {
                            return (row[a] != row[b]) ? (row[a] > row[b]) : (a < b);
                        });
                        const float thr = row[ref[kTopK - 1]];
                        std::vector<int> got(got_idx.begin() + size_t(t) * kTopK, got_idx.begin() + size_t(t + 1) * kTopK);
                        std::vector<int> got_s = got;
                        std::sort(got_s.begin(), got_s.end());
                        for (uint32_t k = 0; k < kTopK; ++k) {
                            if (got_s[k] < 0 || got_s[k] >= N) {
                                throw std::runtime_error("p13_bmax8_topk: OOB idx=" + std::to_string(got_s[k]) +
                                                         " at N=" + std::to_string(N) + " t=" + std::to_string(t));
                            }
                            if (k > 0 && got_s[k] == got_s[k - 1]) {
                                throw std::runtime_error("p13_bmax8_topk: dup idx=" + std::to_string(got_s[k]) +
                                                         " at N=" + std::to_string(N) + " t=" + std::to_string(t));
                            }
                            if (t == 3 && got_s[k] != int(k)) {
                                throw std::runtime_error("p13_bmax8_topk: all-zero tie break mismatch at k=" +
                                                         std::to_string(k) + " got=" + std::to_string(got_s[k]));
                            }
                        }
                        const uint32_t thr_u16 = f32_to_u16(thr);
                        int strict_miss = 0, sub_thr = 0;
                        for (uint32_t k = 0; k < kTopK; ++k) {
                            if (row[got[k]] < thr && f32_to_u16(row[got[k]]) < thr_u16) ++sub_thr;
                        }
                        for (uint32_t k = 0; k < kTopK; ++k) {
                            const int ri = ref[k];
                            if (f32_to_u16(row[ri]) > thr_u16) {
                                if (!std::binary_search(got_s.begin(), got_s.end(), ri)) ++strict_miss;
                            }
                        }
                        if (strict_miss > 0 || sub_thr > 0) {
                            throw std::runtime_error("p13_bmax8_topk: mismatch at N=" + std::to_string(N) + " t=" + std::to_string(t) +
                                                     " strict_miss=" + std::to_string(strict_miss) +
                                                     " sub_thr=" + std::to_string(sub_thr));
                        }
                        if ((cm_val & 0xffu) == 1u) {
                            const int n_blk = (N + 7) >> 3;
                            const int last_blk = (N - 1) >> 3;
                            const float* brow = h_bmax.data() + size_t(t) * kMaxB;
                            std::vector<int> bref;
                            bref.reserve(size_t(n_blk - 1));
                            for (int b = 0; b < n_blk; ++b) if (b != last_blk) bref.push_back(b);
                            std::nth_element(bref.begin(), bref.begin() + 2047, bref.end(), [&](int a, int b) {
                                return (brow[a] != brow[b]) ? (brow[a] > brow[b]) : (a < b);
                            });
                            const uint32_t bthr_u16 = f32_to_u16(brow[bref[2047]]);
                            std::vector<int> gb(got_blk.begin() + size_t(t) * 2048u, got_blk.begin() + size_t(t + 1) * 2048u);
                            std::sort(gb.begin(), gb.end());
                            if (!std::binary_search(gb.begin(), gb.end(), last_blk)) {
                                throw std::runtime_error("p13_bmax8_cand: missing pinned last_blk at N=" + std::to_string(N) + " t=" + std::to_string(t));
                            }
                            int b_miss = 0, b_sub = 0;
                            for (int k = 0; k < 2048; ++k) {
                                if (gb[k] < 0 || gb[k] >= n_blk || (k > 0 && gb[k] == gb[k - 1])) {
                                    throw std::runtime_error("p13_bmax8_cand: bad/dup blk at N=" + std::to_string(N) + " t=" + std::to_string(t));
                                }
                                if (gb[k] != last_blk && f32_to_u16(brow[gb[k]]) < bthr_u16) ++b_sub;
                            }
                            for (int k = 0; k < 2047; ++k) {
                                if (f32_to_u16(brow[bref[k]]) > bthr_u16 && !std::binary_search(gb.begin(), gb.end(), bref[k])) ++b_miss;
                            }
                            if (b_miss > 0 || b_sub > 0) {
                                throw std::runtime_error("p13_bmax8_cand: mismatch at N=" + std::to_string(N) + " t=" + std::to_string(t) +
                                                         " b_miss=" + std::to_string(b_miss) + " b_sub=" + std::to_string(b_sub));
                            }
                        }
                    }
                }
                std::printf("[PASS] silicon phase9c_topk_1m_l20_parity (N=120K/500K/999936/999939 [3 mod 4], normal/ties/causal-p23-overflow/all-zero + L20 Top-2048 cand_blocks, 0 misses, 0 dups)\n");
            }

            // Lane B6 W7.5 Route 3B: F32 bmax128 in scores tail (+0 new tensors) + L20 tau_2047 lossless pigeonhole pruning
            // Verifies (1) on-device mme_reduce emit_bmax128 bit-exactness, (2) 1M parity (0 miss / 0 dup / pinned last_blk),
            // and (3) steady-state A/B latency (Route 3B ON vs OFF) at N=999,939, T=4 for cm in {0, 1}.
            {
                const uint64_t k_red = rt.load_tpc_elf(obj_dir + "/dsv41_indexer_mme_reduce_gaudi2.o");
                const uint64_t k_bf = rt.load_tpc_elf(obj_dir + "/dsv41_indexer_bmax128_filter_gaudi2.o");
                constexpr uint32_t kBmaxTail = 8256u;
                constexpr uint32_t kMaxNr3b = kMaxN + kBmaxTail;
                g2m::DeviceBuffer buf_scores_r3b(dev, uint64_t(kMaxNr3b) * kT * 4ull);
                // (1) Verify on-device dsv41_indexer_mme_reduce_gaudi2 emit_bmax128 bit-exactness (TILE_N=8192, TW=1)
                {
                    constexpr uint32_t kTileN = 8192u;
                    constexpr uint32_t kStrR = kTileN + kBmaxTail;
                    std::vector<float> h_dots(size_t(kTileN) * 32u, 0.0f);
                    std::vector<float> h_iw(32u, 0.0f);
                    std::mt19937 rng(202631u);
                    std::normal_distribution<float> nd(0.0f, 1.5f);
                    for (auto& x : h_dots) x = nd(rng);
                    for (auto& x : h_iw) x = std::abs(nd(rng)) * 0.25f + 0.05f;
                    std::vector<int32_t> h_p(4, int32_t(kTileN - 1));
                    g2m::DeviceBuffer b_dots(dev, h_dots.size() * 4ull);
                    g2m::DeviceBuffer b_iw(dev, 32ull * 4ull);
                    g2m::DeviceBuffer b_pos(dev, 64ull * 4ull);
                    g2m::DeviceBuffer b_sc(dev, uint64_t(kStrR) * 4ull);
                    rt.pdma_h2d_sync(h_dots.data(), b_dots.address(), uint32_t(h_dots.size() * 4));
                    rt.pdma_h2d_sync(h_iw.data(), b_iw.address(), uint32_t(h_iw.size() * 4));
                    rt.pdma_h2d_sync(h_p.data(), b_pos.address(), 16u);
                    g2m::DirectTpcTensor tr[5] = {
                        mk3(b_dots.address(), g2m::DType::F32, kTileN, 32u, 1u),
                        mk2(b_iw.address(), g2m::DType::F32, 32u, 1u),
                        mk1(b_pos.address(), g2m::DType::I32, 1u),
                        mk2(buf_ccnt.address(), g2m::DType::I32, 64u, 1u),
                        mk2(b_sc.address(), g2m::DType::F32, kStrR, 1u),
                    };
                    const uint32_t sr[5] = {0u, 0u, 1u, 1u /*is_prefill=1*/, 0x200u | ((kTileN >> 6) << 16)};
                    g2m::DirectPlan pr(rt);
                    pr.add_tpc_grid(k_red, tr, sr, {kTileN / 128u, 1, 1, 1, 1}, 0u, 24u, -1, 0u, -1);
                    pr.prepare();
                    pr.run();
                    std::vector<float> got_sc(kStrR, -999.0f);
                    rt.pdma_d2h_sync(b_sc.address(), got_sc.data(), uint32_t(got_sc.size() * 4));
                    for (uint32_t sb = 0u; sb < kTileN / 128u; ++sb) {
                        float ref_mx = -1.0e30f;
                        for (uint32_t j = sb * 128u; j < (sb + 1u) * 128u; ++j) {
                            if (got_sc[j] > ref_mx) ref_mx = got_sc[j];
                        }
                        if (std::fabs(got_sc[kTileN + sb] - ref_mx) > 1e-6f) {
                            throw std::runtime_error("route3b mme_reduce bmax128 mismatch at sb=" + std::to_string(sb) +
                                                     " got=" + std::to_string(got_sc[kTileN + sb]) +
                                                     " ref=" + std::to_string(ref_mx));
                        }
                    }
                    std::printf("[PASS] silicon route3b_mme_reduce_bmax128_parity (TILE_N=8192, 64/64 exact super-block maxes)\n");
                }
                // (2) Verify 1M Route 3B parity (N=999,936 & 999,939 [3 mod 4], cm in {0, 1}, 4 adversarial dists)
                std::vector<float> h_sr3b(size_t(kMaxNr3b) * kT, -1.0e30f);
                std::vector<float> h_bmax(size_t(kMaxB) * kT, -1.0e30f);
                const int r3b_ns[2] = {999936, 999939};
                for (int ci = 0; ci < 2; ++ci) {
                    const int N = r3b_ns[ci];
                    for (uint32_t cm_val : {0u, 1u}) {
                        const int pos_val = N - 1;
                        std::vector<int32_t> h_pos(64, pos_val);
                        std::fill(h_sr3b.begin(), h_sr3b.end(), -1.0e30f);
                        std::fill(h_bmax.begin(), h_bmax.end(), -1.0e30f);
                        for (uint32_t t = 0; t < kT; ++t) {
                            float* row = h_sr3b.data() + size_t(t) * kMaxNr3b;
                            std::mt19937 rng(202633u + ci * 131u + t * 29u + cm_val * 7u);
                            if (t == 0) {
                                std::normal_distribution<float> nd(5.0f, 1.2f);
                                for (int i = 0; i < N; ++i) row[i] = nd(rng);
                            } else if (t == 1) {
                                for (int i = 0; i < N; ++i) row[i] = -2.0f + float(i % 7) * 0.1f;
                                for (int i = 0; i < 300; ++i) row[(i * 1597) % N] = 10.0f + float(i) * 0.01f;
                                for (int i = 0; i < 1200; ++i) row[(i * 791 + 13) % N] = 8.5f;
                                if (N > 999936) { row[N - 7] = 12.5f; row[N - 3] = 8.5f; row[N - 2] = 8.5f; row[N - 1] = 8.5f; }
                            } else if (t == 2) {
                                std::uniform_real_distribution<float> ud(-5.0f, 1.0f);
                                for (int i = 0; i < N; ++i) row[i] = ud(rng);
                                const int hot0 = std::max(0, N - 3000);
                                for (int i = hot0; i < N; ++i) row[i] = 15.0f + float((i - hot0) % 1600) * 0.01f;
                                if (N > 999936) { row[N - 5] = 35.0f; row[N - 1] = 36.0f; }
                            } else {
                                for (int i = 0; i < N; ++i) row[i] = 0.0f;
                            }
                            const int n_sb = (N + 127) >> 7;
                            for (int sb = 0; sb < n_sb; ++sb) {
                                float mx = -1.0e30f;
                                const int j1 = std::min(N, (sb + 1) * 128);
                                for (int j = sb * 128; j < j1; ++j) if (row[j] > mx) mx = row[j];
                                row[kMaxN + sb] = mx;
                            }
                            const int n_blk = (N + 7) >> 3;
                            float* brow = h_bmax.data() + size_t(t) * kMaxB;
                            for (int b = 0; b < n_blk; ++b) {
                                float mx = -1.0e30f;
                                const int j1 = std::min(N, (b + 1) * 8);
                                for (int j = b * 8; j < j1; ++j) if (row[j] > mx) mx = row[j];
                                brow[b] = mx;
                            }
                        }
                        std::vector<float> poison_bmax(size_t(kMaxB) * kT, -999.0f);
                        rt.pdma_h2d_sync(h_sr3b.data(), buf_scores_r3b.address(), uint32_t(h_sr3b.size() * 4));
                        rt.pdma_h2d_sync(poison_bmax.data(), buf_cbmx.address(), uint32_t(poison_bmax.size() * 4));
                        rt.pdma_h2d_sync(h_pos.data(), buf_pos.address(), uint32_t(h_pos.size() * 4));
                        g2m::DirectTpcTensor t_p1[8] = {
                            mk2(buf_scores_r3b.address(), g2m::DType::F32, kMaxNr3b, kT),
                            mk1(buf_pos.address(), g2m::DType::I32, kT),
                            mk2(buf_cblk.address(), g2m::DType::I32, 2048u, kT),
                            mk2(buf_ccnt.address(), g2m::DType::I32, 64u, kT),
                            mk2(buf_cbmx.address(), g2m::DType::F32, kMaxB, kT),
                            mk3(buf_tval.address(), g2m::DType::F32, kTopK, 24u, kT),
                            mk3(buf_tidx.address(), g2m::DType::I32, kTopK, 24u, kT),
                            mk3(buf_tcnt.address(), g2m::DType::I32, 64u, 24u, kT),
                        };
                        g2m::DirectTpcTensor t_p2[10] = {
                            mk1(buf_pos.address(), g2m::DType::I32, kT),
                            mk2(buf_cblk.address(), g2m::DType::I32, 2048u, kT),
                            mk2(buf_ccnt.address(), g2m::DType::I32, 64u, kT),
                            mk2(buf_cbmx.address(), g2m::DType::F32, kMaxB, kT),
                            mk3(buf_tval.address(), g2m::DType::F32, kTopK, 24u, kT),
                            mk3(buf_tidx.address(), g2m::DType::I32, kTopK, 24u, kT),
                            mk3(buf_tcnt.address(), g2m::DType::I32, 64u, 24u, kT),
                            mk2(buf_cidx.address(), g2m::DType::I32, kTopK, kT),
                            mk2(buf_sval.address(), g2m::DType::F32, kTopK, kT),
                            mk2(buf_scvl.address(), g2m::DType::F32, 2048u, kT),
                        };
                        const uint32_t cm_on = cm_val | 0x800u;
                        g2m::DirectTpcTensor t_bf[3] = {
                            mk2(buf_scores_r3b.address(), g2m::DType::F32, kMaxNr3b, kT),
                            mk1(buf_pos.address(), g2m::DType::I32, kT),
                            mk3(buf_tcnt.address(), g2m::DType::I32, 64u, 24u, kT),
                        };
                        const uint32_t s_bf[5] = {1u, 0u, cm_val, kTopK, 2048u};
                        const uint32_t s0[6] = {1u, 0u, cm_on, kTopK, 2048u, 0u};
                        const uint32_t s1[6] = {1u, 0u, cm_on, kTopK, 2048u, 1u};
                        const uint32_t s0_p2[6] = {1u, 0u, cm_val, kTopK, 2048u, 0u};
                        const uint32_t s1_p2[6] = {1u, 0u, cm_val, kTopK, 2048u, 1u};
                        g2m::DirectPlan pl_on(rt);
                        pl_on.add_tpc_grid(k_bf, t_bf, s_bf, {24u * kT, 1, 1, 1, 1}, 0u, 24u, -1, 0u, 0);
                        pl_on.add_tpc_grid(k_p1, t_p1, s0, {24u * kT, 1, 1, 1, 1}, 0u, 24u, 0, 24u, 1);
                        pl_on.add_tpc_grid(k_p1, t_p1, s1, {24u * kT, 1, 1, 1, 1}, 0u, 24u, 1, 24u, 2);
                        pl_on.add_tpc_grid(k_p2, t_p2, s0_p2, {kT, 1, 1, 1, 1}, 0u, kT, 2, 24u, 3);
                        pl_on.add_tpc_grid(k_p2, t_p2, s1_p2, {kT, 1, 1, 1, 1}, 0u, kT, 3, kT, -1);
                        pl_on.prepare();
                        pl_on.run();

                        std::vector<int32_t> got_idx(size_t(kTopK) * kT, -1);
                        std::vector<int32_t> got_blk(size_t(2048u) * kT, -1);
                        rt.pdma_d2h_sync(buf_cidx.address(), got_idx.data(), uint32_t(got_idx.size() * 4));
                        if (cm_val == 1u) rt.pdma_d2h_sync(buf_cblk.address(), got_blk.data(), uint32_t(got_blk.size() * 4));
                        auto f32_to_u16 = [](float x) -> uint32_t {
                            uint32_t b; std::memcpy(&b, &x, 4);
                            return ((b & 0x80000000u) ? ~b : (b ^ 0x80000000u)) >> 16;
                        };
                        for (uint32_t t = 0; t < kT; ++t) {
                            const float* row = h_sr3b.data() + size_t(t) * kMaxNr3b;
                            std::vector<int> ref(static_cast<size_t>(N));
                            std::iota(ref.begin(), ref.end(), 0);
                            std::nth_element(ref.begin(), ref.begin() + kTopK, ref.end(), [&](int a, int b) {
                                return (row[a] != row[b]) ? (row[a] > row[b]) : (a < b);
                            });
                            std::sort(ref.begin(), ref.begin() + kTopK, [&](int a, int b) {
                                return (row[a] != row[b]) ? (row[a] > row[b]) : (a < b);
                            });
                            const uint32_t thr_u16 = std::max<uint32_t>(256u, f32_to_u16(row[ref[kTopK - 1]]));
                            std::vector<int> got(got_idx.begin() + size_t(t) * kTopK, got_idx.begin() + size_t(t + 1) * kTopK);
                            std::sort(got.begin(), got.end());
                            for (uint32_t k = 0; k < kTopK; ++k) {
                                if (got[k] < 0 || got[k] >= N || (k > 0 && got[k] == got[k - 1])) {
                                    throw std::runtime_error("route3b_topk: OOB/dup at N=" + std::to_string(N) + " cm=" + std::to_string(cm_val) + " t=" + std::to_string(t));
                                }
                                if (t == 3 && got[k] != int(k)) {
                                    throw std::runtime_error("route3b_topk: all-zero tie mismatch");
                                }
                                if (std::max<uint32_t>(256u, f32_to_u16(row[got[k]])) < thr_u16) {
                                    throw std::runtime_error("route3b_topk: sub-thr at N=" + std::to_string(N) + " cm=" + std::to_string(cm_val) + " t=" + std::to_string(t));
                                }
                            }
                            for (uint32_t k = 0; k < kTopK; ++k) {
                                if (std::max<uint32_t>(256u, f32_to_u16(row[ref[k]])) > thr_u16 &&
                                    !std::binary_search(got.begin(), got.end(), ref[k])) {
                                    throw std::runtime_error("route3b_topk: strict miss at N=" + std::to_string(N) + " cm=" + std::to_string(cm_val) + " t=" + std::to_string(t));
                                }
                            }
                            if (cm_val == 1u) {
                                const int n_blk = (N + 7) >> 3;
                                const int last_blk = (N - 1) >> 3;
                                const float* brow = h_bmax.data() + size_t(t) * kMaxB;
                                std::vector<int> bref;
                                bref.reserve(size_t(n_blk - 1));
                                for (int b = 0; b < n_blk; ++b) if (b != last_blk) bref.push_back(b);
                                std::nth_element(bref.begin(), bref.begin() + 2047, bref.end(), [&](int a, int b) {
                                    return (brow[a] != brow[b]) ? (brow[a] > brow[b]) : (a < b);
                                });
                                const uint32_t bthr_u16 = f32_to_u16(brow[bref[2047]]);
                                std::vector<int> gb(got_blk.begin() + size_t(t) * 2048u, got_blk.begin() + size_t(t + 1) * 2048u);
                                std::sort(gb.begin(), gb.end());
                                if (!std::binary_search(gb.begin(), gb.end(), last_blk)) {
                                    throw std::runtime_error("route3b_cand: missing pinned last_blk");
                                }
                                for (int k = 0; k < 2048; ++k) {
                                    if (gb[k] < 0 || gb[k] >= n_blk || (k > 0 && gb[k] == gb[k - 1])) {
                                        throw std::runtime_error("route3b_cand: bad/dup blk");
                                    }
                                    if (gb[k] != last_blk && f32_to_u16(brow[gb[k]]) < bthr_u16) {
                                        throw std::runtime_error("route3b_cand: sub-thr blk");
                                    }
                                }
                                for (int k = 0; k < 2047; ++k) {
                                    if (f32_to_u16(brow[bref[k]]) > bthr_u16 && !std::binary_search(gb.begin(), gb.end(), bref[k])) {
                                        throw std::runtime_error("route3b_cand: strict miss blk");
                                    }
                                }
                            }
                        }

                        // (3) Timing A/B at N=999,939 (last iteration ci==1): Route 3B ON vs OFF (20 runs after 3 warmup)
                        if (ci == 1) {
                            const uint32_t s0_off[6] = {1u, 0u, cm_val, kTopK, 2048u, 0u};
                            const uint32_t s1_off[6] = {1u, 0u, cm_val, kTopK, 2048u, 1u};
                            g2m::DirectPlan pl_off(rt);
                            pl_off.add_tpc_grid(k_p1, t_p1, s0_off, {24u * kT, 1, 1, 1, 1}, 0u, 24u, -1, 0u, 0);
                            pl_off.add_tpc_grid(k_p1, t_p1, s1_off, {24u * kT, 1, 1, 1, 1}, 0u, 24u, 0, 24u, 1);
                            pl_off.add_tpc_grid(k_p2, t_p2, s0_p2, {kT, 1, 1, 1, 1}, 0u, kT, 1, 24u, 2);
                            pl_off.add_tpc_grid(k_p2, t_p2, s1_p2, {kT, 1, 1, 1, 1}, 0u, kT, 2, kT, -1);
                            pl_off.prepare();
                            auto bench_us = [&](g2m::DirectPlan& p) -> double {
                                for (int w = 0; w < 3; ++w) p.run();
                                const auto t0 = std::chrono::steady_clock::now();
                                for (int it = 0; it < 20; ++it) p.run();
                                const auto dt = std::chrono::duration_cast<std::chrono::microseconds>(
                                    std::chrono::steady_clock::now() - t0).count();
                                return double(dt) / 20.0;
                            };
                            const double us_off = bench_us(pl_off);
                            const double us_on = bench_us(pl_on);
                            std::printf("[BENCH] route3b_1m_ab N=%d T=%u cm=%u: off=%.2f us  on=%.2f us  speedup=%.3fx (delta=%.2f us)\n",
                                        N, kT, cm_val, us_off, us_on, (us_on > 0.0) ? (us_off / us_on) : 0.0, us_off - us_on);
                        }
                    }
                }
                std::printf("[PASS] silicon route3b_bmax128_1m_parity (N=999936/999939 [3 mod 4], cm=0/1, 4 dists, 0 misses, 0 dups)\n");
            }

            // Post-9C L4-1/L4-2: Streaming 64K-segment T in {1, 6} (24-TPC Regime 2 + 64-lane SIMD Butterfly Left-Pack)
            // verifies BOTH c_idxs (Top-512) AND cand_blocks (Top-2048 + pinned last_blk) across boundary N
            // (32897, 65536, 65537, 66048, 98433, 122886, 190003) and adversarial tie/u16-collision/subnormal dists!
            {
                const uint32_t kMaxTs = 6u;
                const uint32_t kSeg = 65536u;
                const uint32_t kCbMax = 8960u;
                const uint32_t kCandB = 2048u;
                g2m::DeviceBuffer s_scores(dev, size_t(kSeg) * kMaxTs * 4u);
                g2m::DeviceBuffer s_pos(dev, size_t(kMaxTs) * 4u);
                g2m::DeviceBuffer s_cblk(dev, size_t(kCandB) * kMaxTs * 4u);
                g2m::DeviceBuffer s_ccnt(dev, size_t(64u) * kMaxTs * 4u);
                g2m::DeviceBuffer s_cbmx(dev, size_t(kCbMax) * kMaxTs * 4u);
                g2m::DeviceBuffer s_tval(dev, size_t(kTopK) * 24u * kMaxTs * 4u);
                g2m::DeviceBuffer s_tidx(dev, size_t(kTopK) * 24u * kMaxTs * 4u);
                g2m::DeviceBuffer s_tcnt(dev, size_t(64u) * 24u * kMaxTs * 4u);
                g2m::DeviceBuffer s_cidx(dev, size_t(kTopK) * kMaxTs * 4u);
                g2m::DeviceBuffer s_sval(dev, size_t(kTopK) * kMaxTs * 4u);
                g2m::DeviceBuffer s_scvl(dev, size_t(kCandB) * kMaxTs * 4u);
                auto f32_to_u16 = [](float x) -> uint32_t {
                    uint32_t b; std::memcpy(&b, &x, 4);
                    const uint32_t ord = (b & 0x80000000u) ? ~b : (b ^ 0x80000000u);
                    return ord >> 16;
                };
                struct StreamCase { uint32_t T; int N; int dist_offset; };
                const StreamCase stream_cases[] = {
                    {1u, 32897,  0},  // single-seg non-mod8, ALL_ZERO
                    {1u, 65536,  1},  // exact 1-seg boundary, ALL_FLOOR
                    {1u, 65537,  2},  // 1-token final seg2, U16_COLLISION
                    {1u, 66048,  5},  // 512-token final seg2, BOUNDARY_TIE_511
                    {1u, 98433,  6},  // 2-seg mid non-mod8, LAST_BLK_MIN
                    {6u, 65537,  0},  // T=6 2-seg 1-token tail
                    {6u, 98433,  2},  // T=6 2-seg mixed adversarial
                    {6u, 122886, 0},  // T=6 2-seg realistic 120K
                    {6u, 190003, 0},  // T=6 3-seg non-mod8 + mid STREAM_FILTER
                };
                for (const auto& scase : stream_cases) {
                    const uint32_t kTs = scase.T;
                    const int N = scase.N;
                    const int n_segs = (N + int(kSeg) - 1) / int(kSeg);
                    std::vector<float> full_scores(size_t(N) * kTs, 0.0f);
                    std::vector<int32_t> pos_v(kTs, N - 1);
                    std::mt19937 rng(0x57ea1000u + uint32_t(N) + kTs * 131u);
                    for (uint32_t t = 0; t < kTs; ++t) {
                        float* row = full_scores.data() + size_t(t) * size_t(N);
                        const int d = (int(t) + scase.dist_offset) % 8;
                        if (d == 0) {
                            // ALL_ZERO (100% ties) when T=1 or seg-boundary stress, else uniform
                            if (kTs == 1u) {
                                for (int i = 0; i < N; ++i) row[i] = 0.0f;
                            } else {
                                std::uniform_real_distribution<float> ud(-10.0f, 10.0f);
                                for (int i = 0; i < N; ++i) row[i] = ud(rng);
                            }
                        } else if (d == 1) {
                            if (kTs == 1u) {
                                for (int i = 0; i < N; ++i) row[i] = -1.0e30f;
                            } else {
                                for (int i = 0; i < N; ++i) row[i] = ((i % 13) == 0) ? 5.0f : -2.0f;
                                for (int i = 0; i < 180; ++i) row[(i * 733 + 11) % N] = 15.0f + float(i) * 0.01f;
                            }
                        } else if (d == 2) {
                            // U16_COLLISION (distinct f32 sharing identical ordered-u16 bucket)
                            for (int i = 0; i < N; ++i) row[i] = 1.0f + 1.0e-6f * float(i % 997);
                            for (int i = 0; i < 200; ++i) row[(i * 613 + 7) % N] = 2.0f + 1.0e-6f * float(i);
                        } else if (d == 3) {
                            // Causal recency heavy in final segment (>512 winners in last segment)
                            std::uniform_real_distribution<float> ud(-5.0f, 1.0f);
                            for (int i = 0; i < N; ++i) row[i] = ud(rng);
                            for (int i = std::max(0, N - 1200); i < N; ++i) row[i] = 12.0f + float(i - std::max(0, N - 1200)) * 0.005f;
                        } else if (d == 4) {
                            // Sparse peaks across all segments + exact block-tie stress on cand_blocks
                            for (int i = 0; i < N; ++i) row[i] = -1.0f;
                            for (int b = 0; b < (N >> 3); b += 5) row[b * 8 + (b & 7)] = 4.0f;
                            for (int i = 0; i < 600; ++i) row[(i * 293 + 3) % N] = 20.0f + float(i % 17) * 0.125f;
                        } else if (d == 5) {
                            // BOUNDARY_TIE_511 (511 strict winners + huge tie plateau)
                            for (int i = 0; i < N; ++i) row[i] = ((i % 7) == 0) ? 5.0f : -3.0f;
                            for (int i = 0; i < 511; ++i) row[(i * 251 + 3) % N] = 100.0f;
                        } else if (d == 6) {
                            // LAST_BLK_MIN_AND_BLOCK_TIES (forces pinned last_blk when last_blk has lowest score)
                            for (int i = 0; i < N; ++i) row[i] = -2.0f;
                            for (int b = 0; b < (N >> 3); b += 3) row[b * 8 + (b & 7)] = 7.0f;
                            for (int i = std::max(0, ((N - 1) & ~7)); i < N; ++i) row[i] = -1.0e20f;
                        } else {
                            // SUBNORM_NEG_ZERO + sparse peaks
                            std::uniform_real_distribution<float> ud(-1e-37f, 1e-37f);
                            for (int i = 0; i < N; ++i) {
                                if ((i & 3) == 0) row[i] = -0.0f;
                                else if ((i & 3) == 1) row[i] = +0.0f;
                                else row[i] = ud(rng);
                            }
                            for (int i = 0; i < 520; ++i) row[(i * 389 + 17) % N] = 1.0e-3f + float(i) * 1e-5f;
                        }
                    }
                    rt.pdma_h2d_sync(pos_v.data(), s_pos.address(), uint32_t(pos_v.size() * 4u));
                    // Poison outputs so stale HBM values from prior iterations can never mask bugs
                    std::vector<int32_t> p_ci(size_t(kTopK) * kTs, -777);
                    std::vector<int32_t> p_cb(size_t(kCandB) * kTs, -888);
                    std::vector<int32_t> p_cc(size_t(64u) * kTs, -999);
                    rt.pdma_h2d_sync(p_ci.data(), s_cidx.address(), uint32_t(p_ci.size() * 4u));
                    rt.pdma_h2d_sync(p_cb.data(), s_cblk.address(), uint32_t(p_cb.size() * 4u));
                    rt.pdma_h2d_sync(p_cc.data(), s_ccnt.address(), uint32_t(p_cc.size() * 4u));
                    std::vector<float> seg_buf(size_t(kSeg) * kTs, -1e30f);
                    for (int si = 0; si < n_segs; ++si) {
                        const int k0 = si * int(kSeg);
                        const int slen = std::min(int(kSeg), N - k0);
                        std::fill(seg_buf.begin(), seg_buf.end(), -1e30f);
                        for (uint32_t t = 0; t < kTs; ++t) {
                            std::memcpy(seg_buf.data() + size_t(t) * kSeg,
                                        full_scores.data() + size_t(t) * size_t(N) + size_t(k0),
                                        size_t(slen) * sizeof(float));
                        }
                        rt.pdma_h2d_sync(seg_buf.data(), s_scores.address(), uint32_t(seg_buf.size() * 4u));
                        const uint32_t nf = (si + 1 == n_segs && n_segs > 1) ? 0x400u : 0u;
                        const uint32_t cm_s = 1u | 0x200u | nf | (uint32_t(si) << 16);
                        g2m::DirectTpcTensor t_p1[8] = {
                            mk2(s_scores.address(), g2m::DType::F32, kSeg, kTs),
                            mk1(s_pos.address(), g2m::DType::I32, kTs),
                            mk2(s_cblk.address(), g2m::DType::I32, kCandB, kTs),
                            mk2(s_ccnt.address(), g2m::DType::I32, 64u, kTs),
                            mk2(s_cbmx.address(), g2m::DType::F32, kCbMax, kTs),
                            mk3(s_tval.address(), g2m::DType::F32, kTopK, 24u, kTs),
                            mk3(s_tidx.address(), g2m::DType::I32, kTopK, 24u, kTs),
                            mk3(s_tcnt.address(), g2m::DType::I32, 64u, 24u, kTs),
                        };
                        g2m::DirectTpcTensor t_p2[10] = {
                            mk1(s_pos.address(), g2m::DType::I32, kTs),
                            mk2(s_cblk.address(), g2m::DType::I32, kCandB, kTs),
                            mk2(s_ccnt.address(), g2m::DType::I32, 64u, kTs),
                            mk2(s_cbmx.address(), g2m::DType::F32, kCbMax, kTs),
                            mk3(s_tval.address(), g2m::DType::F32, kTopK, 24u, kTs),
                            mk3(s_tidx.address(), g2m::DType::I32, kTopK, 24u, kTs),
                            mk3(s_tcnt.address(), g2m::DType::I32, 64u, 24u, kTs),
                            mk2(s_cidx.address(), g2m::DType::I32, kTopK, kTs),
                            mk2(s_sval.address(), g2m::DType::F32, kTopK, kTs),
                            mk2(s_scvl.address(), g2m::DType::F32, kCandB, kTs),
                        };
                        const uint32_t s0[6] = {1u, 0u, cm_s, kTopK, kCandB, 0u};
                        const uint32_t s1[6] = {1u, 0u, cm_s, kTopK, kCandB, 1u};
                        g2m::DirectPlan pl(rt);
                        pl.add_tpc_grid(k_p1, t_p1, s0, {24u * kTs, 1, 1, 1, 1}, 0u, 24u, -1, 0u, 0);
                        pl.add_tpc_grid(k_p1, t_p1, s1, {24u * kTs, 1, 1, 1, 1}, 0u, 24u, 0, 24u, 1);
                        pl.add_tpc_grid(k_p2, t_p2, s0, {kTs, 1, 1, 1, 1}, 0u, kTs, 1, 24u, 2);
                        pl.add_tpc_grid(k_p2, t_p2, s1, {kTs, 1, 1, 1, 1}, 0u, kTs, 2, kTs, -1);
                        pl.prepare();
                        pl.run();
                    }
                    std::vector<int32_t> got_ci(size_t(kTopK) * kTs, -1);
                    std::vector<int32_t> got_cb(size_t(kCandB) * kTs, -1);
                    std::vector<int32_t> got_cc(size_t(64u) * kTs, -1);
                    rt.pdma_d2h_sync(s_cidx.address(), got_ci.data(), uint32_t(got_ci.size() * 4u));
                    rt.pdma_d2h_sync(s_cblk.address(), got_cb.data(), uint32_t(got_cb.size() * 4u));
                    rt.pdma_d2h_sync(s_ccnt.address(), got_cc.data(), uint32_t(got_cc.size() * 4u));
                    const int n_blks = (N + 7) >> 3;
                    const int last_blk = (N - 1) >> 3;
                    for (uint32_t t = 0; t < kTs; ++t) {
                        const float* row = full_scores.data() + size_t(t) * size_t(N);
                        // 1. Verify Top-512 c_idxs
                        std::vector<int> ref(static_cast<size_t>(N));
                        std::iota(ref.begin(), ref.end(), 0);
                        std::nth_element(ref.begin(), ref.begin() + (kTopK - 1u), ref.end(), [&](int a, int b) {
                            return (row[a] != row[b]) ? (row[a] > row[b]) : (a < b);
                        });
                        std::sort(ref.begin(), ref.begin() + kTopK, [&](int a, int b) {
                            return (row[a] != row[b]) ? (row[a] > row[b]) : (a < b);
                        });
                        const float thr = row[ref[kTopK - 1]];
                        const uint32_t thr_u16 = std::max<uint32_t>(1u, f32_to_u16(thr));
                        std::vector<int> got(got_ci.begin() + size_t(t) * kTopK, got_ci.begin() + size_t(t + 1) * kTopK);
                        std::vector<int> got_s = got;
                        std::sort(got_s.begin(), got_s.end());
                        for (uint32_t k = 0; k < kTopK; ++k) {
                            if (got_s[k] < 0 || got_s[k] >= N)
                                throw std::runtime_error("l4_stream_topk: c_idxs OOB T=" + std::to_string(kTs) + " N=" + std::to_string(N) + " t=" + std::to_string(t));
                            if (k > 0 && got_s[k] == got_s[k - 1])
                                throw std::runtime_error("l4_stream_topk: c_idxs dup T=" + std::to_string(kTs) + " N=" + std::to_string(N) + " t=" + std::to_string(t));
                        }
                        int sm = 0, st = 0;
                        for (uint32_t k = 0; k < kTopK; ++k) {
                            if (row[got[k]] < thr && std::max<uint32_t>(1u, f32_to_u16(row[got[k]])) < thr_u16) ++st;
                            const int ri = ref[k];
                            if (std::max<uint32_t>(1u, f32_to_u16(row[ri])) > thr_u16 &&
                                !std::binary_search(got_s.begin(), got_s.end(), ri)) ++sm;
                        }
                        if (sm > 0 || st > 0) {
                            throw std::runtime_error("l4_stream_topk: c_idxs mismatch T=" + std::to_string(kTs) + " N=" + std::to_string(N) + " t=" + std::to_string(t) +
                                                     " sm=" + std::to_string(sm) + " st=" + std::to_string(st));
                        }
                        // 2. Verify Top-2048 cand_blocks (+ pinned last_blk!)
                        const int out_b = got_cc[size_t(t) * 64u];
                        if (out_b != int(kCandB)) {
                            throw std::runtime_error("l4_stream_topk: cand_cnt=" + std::to_string(out_b) + " != 2048 T=" + std::to_string(kTs) + " N=" + std::to_string(N));
                        }
                        std::vector<float> bmax(size_t(n_blks), -1e30f);
                        for (int b = 0; b < n_blks; ++b) {
                            float mx = -1e30f;
                            for (int r = 0; r < 8 && (b * 8 + r) < N; ++r) mx = std::max(mx, row[b * 8 + r]);
                            bmax[size_t(b)] = mx;
                        }
                        std::vector<int> bref;
                        bref.reserve(size_t(n_blks - 1));
                        for (int b = 0; b < n_blks; ++b) if (b != last_blk) bref.push_back(b);
                        const size_t need_b = kCandB - 1u;
                        std::nth_element(bref.begin(), bref.begin() + (need_b - 1u), bref.end(), [&](int a, int b) {
                            return (bmax[size_t(a)] != bmax[size_t(b)]) ? (bmax[size_t(a)] > bmax[size_t(b)]) : (a < b);
                        });
                        const float bthr = bmax[size_t(bref[need_b - 1u])];
                        const uint32_t bthr_u16 = std::max<uint32_t>(1u, f32_to_u16(bthr));
                        std::vector<int> gb(got_cb.begin() + size_t(t) * kCandB, got_cb.begin() + size_t(t + 1) * kCandB);
                        std::vector<int> gbs = gb;
                        std::sort(gbs.begin(), gbs.end());
                        bool has_last = false;
                        for (uint32_t k = 0; k < kCandB; ++k) {
                            if (gbs[k] < 0 || gbs[k] >= n_blks)
                                throw std::runtime_error("l4_stream_topk: cand_blocks OOB T=" + std::to_string(kTs) + " N=" + std::to_string(N) + " t=" + std::to_string(t));
                            if (k > 0 && gbs[k] == gbs[k - 1])
                                throw std::runtime_error("l4_stream_topk: cand_blocks dup=" + std::to_string(gbs[k]) + " T=" + std::to_string(kTs) + " N=" + std::to_string(N) + " t=" + std::to_string(t));
                            if (gbs[k] == last_blk) has_last = true;
                        }
                        if (!has_last) {
                            throw std::runtime_error("l4_stream_topk: last_blk missing T=" + std::to_string(kTs) + " N=" + std::to_string(N) + " t=" + std::to_string(t));
                        }
                        int bsm = 0, bst = 0;
                        for (uint32_t k = 0; k < kCandB; ++k) {
                            if (gb[k] != last_blk && bmax[size_t(gb[k])] < bthr &&
                                std::max<uint32_t>(1u, f32_to_u16(bmax[size_t(gb[k])])) < bthr_u16) ++bst;
                        }
                        for (size_t k = 0; k < need_b; ++k) {
                            const int rb = bref[k];
                            if (std::max<uint32_t>(1u, f32_to_u16(bmax[size_t(rb)])) > bthr_u16 &&
                                !std::binary_search(gbs.begin(), gbs.end(), rb)) ++bsm;
                        }
                        if (bsm > 0 || bst > 0) {
                            throw std::runtime_error("l4_stream_topk: cand_blocks mismatch T=" + std::to_string(kTs) + " N=" + std::to_string(N) + " t=" + std::to_string(t) +
                                                     " bsm=" + std::to_string(bsm) + " bst=" + std::to_string(bst));
                        }
                    }
                }
                std::printf("[PASS] silicon post9_l4_stream_topk_t6_parity (9 (T in {1,6}, boundary N in [32897..190003]) configs x 8 adversarial dists x [Top-512 c_idxs + Top-2048 cand_blocks + last_blk], 0 misses, 0 dups)\n");
            }

            // Post-9C L4-3: dsv41_idx_unpack_f4_gaudi2 (SWP + cached idx_pt) bit-exactness + guard-band audit
            // across page boundaries (q=2048/4096/6144), pg_b=-1 unmapped pages, non-mod4 n_rows, and balanced/non-balanced grids!
            {
                const uint64_t k_unp = rt.load_tpc_elf(obj_dir + "/dsv41_idx_unpack_f4_gaudi2.o");
                constexpr uint32_t kPageQuads = 2048u;
                constexpr uint32_t kFrames = 4u;
                constexpr uint32_t kFrameBytes = 557056u;  // 2048 * (256 + 16)
                constexpr uint32_t kOutRows = 16400u;
                constexpr uint32_t kGuardRows = 16u;

                g2m::DeviceBuffer b_pool(dev, size_t(kFrames) * kFrameBytes);
                g2m::DeviceBuffer b_pt(dev, 129u * 2u * 4u);
                g2m::DeviceBuffer b_pos(dev, 64u);
                g2m::DeviceBuffer b_out(dev, size_t(kOutRows + 2 * kGuardRows) * 128u * 2u);
                g2m::DeviceBuffer b_ref(dev, 4u * 128u * 2u);

                std::vector<uint8_t> pool_h(size_t(kFrames) * kFrameBytes, 0);
                std::mt19937 rng(0x4f4f1234u);
                for (uint32_t f = 0; f < kFrames; ++f) {
                    uint8_t* fb = pool_h.data() + size_t(f) * kFrameBytes;
                    for (size_t i = 0; i < size_t(kPageQuads) * 256u; ++i) fb[i] = uint8_t(rng() & 0xffu);
                    uint8_t* sc = fb + size_t(kPageQuads) * 256u;
                    for (size_t i = 0; i < size_t(kPageQuads) * 16u; ++i) sc[i] = uint8_t(115u + (rng() % 20u));
                }
                rt.pdma_h2d_sync(pool_h.data(), b_pool.address(), pool_h.size());

                // Page table for slot 1: page 0 -> frame 2, page 1 -> -1 (unmapped), page 2 -> frame 0, page 3 -> frame 3
                std::vector<int32_t> pt_h(129u * 2u, -1);
                pt_h[129 + 0] = 2;
                pt_h[129 + 1] = -1;
                pt_h[129 + 2] = 0;
                pt_h[129 + 3] = 3;
                rt.pdma_h2d_sync(pt_h.data(), b_pt.address(), pt_h.size() * 4u);

                auto mk_f4 = [&]() {
                    g2m::DirectTpcTensor t;
                    t.addr = b_pool.address(); t.dtype = g2m::DType::U8; t.dims = 3;
                    t.sizes[0] = 256u; t.sizes[1] = kPageQuads; t.sizes[2] = kFrames;
                    t.strides[2] = kFrameBytes;
                    return t;
                };
                auto mk_sc = [&]() {
                    g2m::DirectTpcTensor t;
                    t.addr = b_pool.address() + size_t(kPageQuads) * 256u; t.dtype = g2m::DType::U8; t.dims = 3;
                    t.sizes[0] = 16u; t.sizes[1] = kPageQuads; t.sizes[2] = kFrames;
                    t.strides[2] = kFrameBytes;
                    return t;
                };

                struct UnpCase { int q0; int n_rows; int ratio_flags; const char* name; };
                const UnpCase unp_cases[] = {
                    {0, 1, 0x101, "q0_n1_zbd"},
                    {0, 2, 0x101, "q0_n2_zbd"},
                    {0, 3, 0x101, "q0_n3_zbd"},
                    {0, 4, 0x101, "q0_n4_zbd"},
                    {0, 5, 0x101, "q0_n5_zbd"},
                    {0, 7, 0x101, "q0_n7_zbd"},
                    {0, 8, 0x101, "q0_n8_zbd"},
                    {0, 9, 0x101, "q0_n9_zbd"},
                    {0, 15, 0x301, "q0_n15_bal_zbd"},
                    {0, 17, 0x301, "q0_n17_bal_zbd"},
                    {2045, 25, 0x101, "cross_valid_to_unmapped_n25"},
                    {2045, 25, 0x301, "cross_valid_to_unmapped_bal_n25"},
                    {4093, 27, 0x101, "cross_unmapped_to_valid_n27"},
                    {4093, 27, 0x301, "cross_unmapped_to_valid_bal_n27"},
                    {6141, 31, 0x101, "cross_frame0_to_frame3_n31"},
                    {6141, 31, 0x301, "cross_frame0_to_frame3_bal_n31"},
                    {0, 8195, 0x301, "full_page0_plus_3rows_unmapped"},
                    {4096, 8195, 0x301, "full_page2_plus_3rows_page3"},
                    {10, 19, 0x201, "nonzero_base_n19_bal"},
                };
                const uint16_t kCanary16 = 0xA55Au;
                for (const auto& c : unp_cases) {
                    const int n_quads = (c.n_rows + 3) >> 2;
                    const bool zbd = ((c.ratio_flags & 0x100) != 0);
                    const bool bal = ((c.ratio_flags & 0x200) != 0);
                    const int dst_start = zbd ? 0 : (c.q0 << 2);
                    const int dst_end = dst_start + c.n_rows;

                    std::vector<uint16_t> out_h(size_t(kOutRows + 2 * kGuardRows) * 128u, kCanary16);
                    rt.pdma_h2d_sync(out_h.data(), b_out.address(), out_h.size() * 2u);

                    g2m::DirectTpcTensor ts[5] = {
                        mk_f4(),
                        mk_sc(),
                        mk2(b_out.address() + size_t(kGuardRows) * 128u * 2u, g2m::DType::BF16, 128u, kOutRows),
                        mk1(b_pos.address(), g2m::DType::I32, 1u),
                        mk2(b_pt.address(), g2m::DType::I32, 129u, 2u),
                    };
                    const uint32_t srfs[4] = {uint32_t(c.q0), uint32_t(c.n_rows), uint32_t(c.ratio_flags), 1u};
                    const uint32_t grid = bal ? 24u : uint32_t(n_quads);
                    g2m::DirectPlan pl(rt);
                    pl.add_tpc_grid(k_unp, ts, srfs, {grid, 1, 1, 1, 1}, 0u, std::min<uint32_t>(24u, grid), -1, 0u, -1);
                    pl.prepare();
                    pl.run();
                    rt.pdma_d2h_sync(b_out.address(), out_h.data(), out_h.size() * 2u);

                    for (int r = -int(kGuardRows); r < dst_start; ++r) {
                        const uint16_t* rowp = out_h.data() + size_t(r + int(kGuardRows)) * 128u;
                        for (int d = 0; d < 128; ++d) {
                            if (rowp[d] != kCanary16)
                                throw std::runtime_error(std::string("l4_idx_unpack_f4 OOB BEFORE dst in ") + c.name);
                        }
                    }
                    for (int r = dst_end; r < int(kOutRows + kGuardRows); ++r) {
                        const uint16_t* rowp = out_h.data() + size_t(r + int(kGuardRows)) * 128u;
                        for (int d = 0; d < 128; ++d) {
                            if (rowp[d] != kCanary16)
                                throw std::runtime_error(std::string("l4_idx_unpack_f4 OOB AFTER dst in ") + c.name);
                        }
                    }
                    std::vector<int> check_qs;
                    if (n_quads <= 32) {
                        for (int iq = 0; iq < n_quads; ++iq) check_qs.push_back(iq);
                    } else {
                        for (int iq = 0; iq < 8; ++iq) check_qs.push_back(iq);
                        for (int iq = 2044; iq <= 2051 && iq < n_quads; ++iq) check_qs.push_back(iq);
                        for (int iq = std::max(0, n_quads - 8); iq < n_quads; ++iq) check_qs.push_back(iq);
                    }
                    std::vector<uint16_t> ref1(4u * 128u, 0);
                    for (int iq : check_qs) {
                        const int q = c.q0 + iq;
                        const int rows_in_q = std::min(4, c.n_rows - (iq << 2));
                        g2m::DirectTpcTensor tr[5] = {
                            mk_f4(),
                            mk_sc(),
                            mk2(b_ref.address(), g2m::DType::BF16, 128u, 4u),
                            mk1(b_pos.address(), g2m::DType::I32, 1u),
                            mk2(b_pt.address(), g2m::DType::I32, 129u, 2u),
                        };
                        const uint32_t s_ref[4] = {uint32_t(q), uint32_t(rows_in_q), 0x101u, 1u};
                        g2m::DirectPlan pr(rt);
                        pr.add_tpc_grid(k_unp, tr, s_ref, {1u, 1, 1, 1, 1}, 0u, 1u, -1, 0u, -1);
                        pr.prepare();
                        pr.run();
                        rt.pdma_d2h_sync(b_ref.address(), ref1.data(), ref1.size() * 2u);
                        for (int r = 0; r < rows_in_q; ++r) {
                            const int dst_r = dst_start + (iq << 2) + r;
                            const uint16_t* gotp = out_h.data() + size_t(dst_r + int(kGuardRows)) * 128u;
                            const uint16_t* refp = ref1.data() + size_t(r) * 128u;
                            if (std::memcmp(gotp, refp, 128u * 2u) != 0) {
                                throw std::runtime_error(std::string("l4_idx_unpack_f4 BIT MISMATCH in ") + c.name +
                                                         " q=" + std::to_string(q) + " r=" + std::to_string(r));
                            }
                        }
                    }
                }
                std::printf("[PASS] silicon post9_l4_idx_unpack_f4_swp_parity (19 paged/boundary/unmapped/non-mod4/balanced cases, 0 OOB guard hits, 0 bit mismatches)\n");
            }
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[FAIL] test_kv_abi_v2_device: %s\n", e.what());
        return 1;
    }
    std::printf("test_kv_abi_v2_device summary: failures=%d\n", fails);
    return fails ? 1 : 0;
}
