// SPDX-License-Identifier: Apache-2.0
// Wave 4A Zero-Card Pure-CPU L0 & TSan/ASan/UBSan Test Suite:
//   1) Blade 3c: EngramTable::start_async_pair + is_async_l1_ready + C1EngramPrelaunchController
//      (hit, token-mismatch miss, hist_prev3-mismatch miss, tree-topology miss, reset_and_drain,
//       concurrent multi-step stress -> TSan 0-race & bit-exact parity vs sync gather!)
//   2) Blade 3d: WeightPack::set_mtp_tp_moe_slice on real synthetic 8-shard .g2w packs
//      (4c TP4 F_loc=576 unpadded + 8c TP8 F_loc=288 pad_w13_256=true, bit-exact full 128E
//       reconstruction across all ranks, l0..l39 untouched, + Prove-RED fail-closed guards!)
#include "g2m/dsv41_control_laws.hpp"
#include "g2m/engram.hpp"
#include "g2m/weights.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

std::atomic<int> g_checks{0};

void expect_true(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] test_decode_policy_zero_card: %s\n", msg);
        std::exit(1);
    }
    g_checks.fetch_add(1, std::memory_order_relaxed);
}

template <typename Fn>
void expect_throws(Fn&& fn, const char* msg) {
    bool threw = false;
    try {
        fn();
    } catch (const std::exception&) {
        threw = true;
    }
    expect_true(threw, msg);
}

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// ---------- Synthetic Engram fixture (matches test_engram_tiered.cpp format) ----------
void write_engram_safetensors(const std::string& path, int lid, uint64_t rows, uint64_t seed) {
    std::vector<uint8_t> w(rows * 256), s(rows * 8);
    for (size_t i = 0; i < w.size(); ++i) w[i] = uint8_t(splitmix64(seed + i) & 0xffu);
    for (size_t i = 0; i < s.size(); ++i) s[i] = uint8_t(splitmix64(seed + 999983ull + i) & 0xffu);
    const std::string wk = "layers." + std::to_string(lid) + ".engram.embed.weight";
    const std::string sk = "layers." + std::to_string(lid) + ".engram.embed.scale";
    nlohmann::ordered_json hdr;
    hdr[wk] = {{"dtype", "F8_E4M3"}, {"shape", {rows, 256}}, {"data_offsets", {0, w.size()}}};
    hdr[sk] = {{"dtype", "F8_E8M0"}, {"shape", {rows, 8}}, {"data_offsets", {w.size(), w.size() + s.size()}}};
    const std::string hstr = hdr.dump();
    const uint64_t hlen = hstr.size();
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(&hlen), 8);
    f.write(hstr.data(), std::streamsize(hstr.size()));
    f.write(reinterpret_cast<const char*>(w.data()), std::streamsize(w.size()));
    f.write(reinterpret_cast<const char*>(s.data()), std::streamsize(s.size()));
}

void write_engram_meta(const std::string& path, uint32_t vocab, uint64_t rows0, uint64_t rows1) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    const char magic[8] = {'G', '2', 'E', 'M', '0', '0', '0', '1'};
    f.write(magic, 8);
    const uint32_t hdr[6] = {vocab, vocab, 0u, 2u, 4u, 8u};
    f.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    const uint32_t lids[2] = {1u, 14u};
    const uint64_t nemb[2] = {rows0, rows1};
    f.write(reinterpret_cast<const char*>(lids), sizeof(lids));
    f.write(reinterpret_cast<const char*>(nemb), sizeof(nemb));
    std::vector<int32_t> tmap(vocab);
    for (uint32_t i = 0; i < vocab; ++i) tmap[i] = int32_t(i);
    f.write(reinterpret_cast<const char*>(tmap.data()), std::streamsize(tmap.size() * sizeof(int32_t)));
    int64_t primes[2][3][8]{}, offsets[2][24]{}, mults[2][4]{};
    for (int l = 0; l < 2; ++l) {
        const int64_t cap = int64_t((l == 0 ? rows0 : rows1) / 24);
        int64_t off = 0;
        for (int n = 0; n < 3; ++n) {
            for (int h = 0; h < 8; ++h) {
                primes[l][n][h] = cap - (n * 3 + h);
                offsets[l][n * 8 + h] = off;
                off += primes[l][n][h];
            }
        }
        mults[l][0] = 1000003ll;
        mults[l][1] = 2000003ll;
        mults[l][2] = 3000017ll;
        mults[l][3] = 4000037ll;
    }
    f.write(reinterpret_cast<const char*>(primes), sizeof(primes));
    f.write(reinterpret_cast<const char*>(offsets), sizeof(offsets));
    f.write(reinterpret_cast<const char*>(mults), sizeof(mults));
}

void write_engram_index(const std::string& path) {
    nlohmann::ordered_json j;
    j["metadata"] = {{"total_size", 0}};
    j["weight_map"] = {
        {"layers.1.engram.embed.weight", "model-00047-of-00048.safetensors"},
        {"layers.1.engram.embed.scale", "model-00047-of-00048.safetensors"},
        {"layers.14.engram.embed.weight", "model-00048-of-00048.safetensors"},
        {"layers.14.engram.embed.scale", "model-00048-of-00048.safetensors"},
    };
    std::ofstream f(path, std::ios::trunc);
    f << j.dump(2) << "\n";
}

// ---------- Synthetic .g2w writer for Blade 3d WeightPack tests ----------
struct SynthTensor {
    std::string name;
    std::string dtype;
    std::vector<uint64_t> shape;
    std::vector<uint8_t> data;
};

void write_g2w_file(const std::string& path, const std::vector<SynthTensor>& tensors) {
    auto align256 = [](uint64_t x) { return (x + 255ull) & ~255ull; };
    nlohmann::ordered_json j;
    j["format"] = "g2e-weights-1";
    nlohmann::ordered_json jt = nlohmann::ordered_json::object();
    uint64_t off = 0;
    for (const auto& t : tensors) {
        off = align256(off);
        jt[t.name] = {
            {"dtype", t.dtype},
            {"shape", t.shape},
            {"offset", off},
            {"bytes", uint64_t(t.data.size())},
        };
        off += t.data.size();
    }
    const uint64_t data_bytes = align256(off);
    j["data_start"] = 0ull;  // patched below once header size is known
    j["data_bytes"] = data_bytes;
    j["tensors"] = jt;
    std::string hstr = j.dump();
    uint64_t data_start = align256(16ull + hstr.size());
    j["data_start"] = data_start;
    hstr = j.dump();
    if (align256(16ull + hstr.size()) > data_start) {
        data_start = align256(16ull + hstr.size());
        j["data_start"] = data_start;
        hstr = j.dump();
    }

    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write("G2EW0001", 8);
    const uint64_t hlen = hstr.size();
    f.write(reinterpret_cast<const char*>(&hlen), 8);
    f.write(hstr.data(), std::streamsize(hstr.size()));
    std::vector<uint8_t> pad(size_t(data_start - (16ull + hlen)), 0);
    if (!pad.empty()) f.write(reinterpret_cast<const char*>(pad.data()), std::streamsize(pad.size()));

    uint64_t cur = 0;
    for (const auto& t : tensors) {
        const uint64_t target = jt[t.name]["offset"].get<uint64_t>();
        if (target > cur) {
            std::vector<uint8_t> z(size_t(target - cur), 0);
            f.write(reinterpret_cast<const char*>(z.data()), std::streamsize(z.size()));
            cur = target;
        }
        f.write(reinterpret_cast<const char*>(t.data.data()), std::streamsize(t.data.size()));
        cur += t.data.size();
    }
    if (data_bytes > cur) {
        std::vector<uint8_t> z(size_t(data_bytes - cur), 0);
        f.write(reinterpret_cast<const char*>(z.data()), std::streamsize(z.size()));
    }
}

void test_blade3c_engram_prelaunch_tsan_and_exactness(const std::string& tmpdir) {
    const std::string edir = tmpdir + "/engram";
    std::filesystem::create_directories(edir);
    const uint32_t kVocab = 4096;
    const uint64_t kRows0 = 4099;
    const uint64_t kRows1 = 4201;
    const std::string meta_path = edir + "/engram_meta.bin";
    write_engram_meta(meta_path, kVocab, kRows0, kRows1);
    write_engram_safetensors(edir + "/model-00047-of-00048.safetensors", 1, kRows0, 101);
    write_engram_safetensors(edir + "/model-00048-of-00048.safetensors", 14, kRows1, 202);
    write_engram_index(edir + "/model.safetensors.index.json");

    g2m::EngramConfig ecfg{};
    ecfg.cache_gb = 0.0;
    ecfg.io_engine = "pread";
    ecfg.direct_io = "off";
    g2m::EngramTable tbl(meta_path, edir, ecfg);
    expect_true(!tbl.is_async_l1_ready(), "Prove-RED: is_async_l1_ready MUST be false before any async launch");

    // Build history prefix of 16 tokens
    std::vector<int32_t> hist;
    std::vector<int32_t> prefix(16);
    for (int i = 0; i < 16; ++i) prefix[size_t(i)] = 10 + i * 7;
    tbl.push_tokens(hist, 0, prefix.data(), 16);

    g2m::C1EngramPrelaunchController ctrl;
    std::vector<uint16_t> l1_async(12 * 6144, 0);
    std::vector<uint16_t> l14_async(12 * 6144, 0);
    std::vector<uint16_t> l1_ref(12 * 6144, 0);
    std::vector<uint16_t> l14_ref(12 * 6144, 0);

    // 1) Multi-step concurrent stress (32 steps: alternating hits, token misses, hist_prev3 misses, cancels!)
    for (int step = 0; step < 32; ++step) {
        const int start_pos = 16 + step * 3;
        const int K = (step % 3 == 0) ? 6 : ((step % 3 == 1) ? 8 : 12);
        std::array<int32_t, 12> toks{};
        for (int i = 0; i < K; ++i) toks[size_t(i)] = int32_t((step * 97 + i * 19 + 5) % int(kVocab));

        // Build key and compute hashes into member-owned buffers WITHOUT mutating hist!
        g2m::C1EngramPrelaunchKey key{};
        key.g1 = false;
        key.start_pos = start_pos;
        key.K = K;
        key.is_tree = false;
        key.n_nodes = K;
        for (int k = 0; k < 3; ++k) {
            const int p = start_pos - 3 + k;
            key.hist_prev3[size_t(k)] = (p >= 0 && p < int(hist.size())) ? hist[size_t(p)] : -1;
        }
        key.toks = toks;

        std::vector<int32_t> lin(size_t(3 + K), -1);
        for (int k = 0; k < 3; ++k) lin[size_t(k)] = key.hist_prev3[size_t(k)];
        for (int t = 0; t < K; ++t) lin[size_t(3 + t)] = tbl.compress_token(toks[size_t(t)]);
        std::vector<int32_t> mini;
        for (int t = 0; t < K; ++t) {
            const int win_len = std::min(4, start_pos + t + 1);
            mini.resize(size_t(win_len));
            for (int sh = 0; sh < win_len; ++sh) mini[size_t(win_len - 1 - sh)] = lin[size_t(3 + t - sh)];
            tbl.compute_hashes(0, mini, win_len - 1, 1, ctrl.h_l1_buf() + size_t(t) * 24);
            tbl.compute_hashes(1, mini, win_len - 1, 1, ctrl.h_l14_buf() + size_t(t) * 24);
        }

        // Launch async pair (exercises worker thread synchronization under TSan)
        tbl.start_async_pair(ctrl.h_l1_buf(), l1_async.data(), ctrl.h_l14_buf(), l14_async.data(), K);
        ctrl.mark_launched(key);

        // Concurrent polling of is_async_l1_ready() while background worker runs (TSan atomic/mutex check!)
        for (int poll = 0; poll < 50; ++poll) {
            if (tbl.is_async_l1_ready()) break;
            std::this_thread::yield();
        }

        if (step % 4 == 1) {
            // Prove-RED: token mismatch MUST miss & drain cleanly
            auto bad_req = key;
            bad_req.toks[1] ^= 1;
            expect_true(!ctrl.try_consume_match(bad_req), "token mismatch must miss");
            expect_true(ctrl.active(), "miss leaves active=true until caller drains");
            ctrl.reset_and_drain([&]() { tbl.wait_async_l14(); });
            expect_true(!ctrl.active(), "reset_and_drain clears active");
        } else if (step % 4 == 2) {
            // Prove-RED: hist_prev3 mutation between Draft and Verify MUST miss & drain cleanly!
            auto bad_req = key;
            bad_req.hist_prev3[2] ^= 7;
            expect_true(!ctrl.try_consume_match(bad_req), "hist_prev3 mismatch must miss");
            ctrl.reset_and_drain([&]() { tbl.wait_async_l14(); });
        } else if (step % 4 == 3) {
            // Prove-RED: tree topology mismatch MUST miss & drain cleanly!
            auto bad_req = key;
            bad_req.is_tree = true;
            expect_true(!ctrl.try_consume_match(bad_req), "tree-mode mismatch must miss");
            ctrl.reset_and_drain([&]() { tbl.wait_async_l14(); });
        } else {
            // Exact match HIT -> verify bit-exact parity against synchronous lookup!
            expect_true(ctrl.try_consume_match(key), "exact prelaunch key must hit");
            expect_true(!ctrl.active(), "hit consumes active flag");
            tbl.wait_async_l1();
            expect_true(tbl.is_async_l1_ready(), "is_async_l1_ready must be true after wait_async_l1");
            tbl.wait_async_l14();

            std::vector<int32_t> hist_ref = hist;
            tbl.push_tokens(hist_ref, start_pos, toks.data(), K);
            tbl.lookup_tokens_bf16(0, hist_ref, start_pos, K, l1_ref.data());
            tbl.lookup_tokens_bf16(1, hist_ref, start_pos, K, l14_ref.data());
            expect_true(std::memcmp(l1_async.data(), l1_ref.data(), size_t(K) * 6144u * sizeof(uint16_t)) == 0,
                        "prelaunched L1 embeddings must be bit-exact vs sync gather");
            expect_true(std::memcmp(l14_async.data(), l14_ref.data(), size_t(K) * 6144u * sizeof(uint16_t)) == 0,
                        "prelaunched L14 embeddings must be bit-exact vs sync gather");
        }

        // Advance history by 3 committed tokens
        tbl.push_tokens(hist, start_pos, toks.data(), 3);
    }

    expect_true(ctrl.hits() == 8u, "expected 8 prelaunch hits");
    expect_true(ctrl.misses() == 24u, "expected 24 prelaunch misses");
    expect_true(ctrl.cancels() == 24u, "expected 24 clean reset_and_drain cancels");

    // 2) Prove-RED/GREEN: exception in async L1 worker MUST keep is_async_l1_ready() == false EVEN AFTER wait_async_l1()!
    {
        std::array<int64_t, 24> bad_h{};
        std::array<int64_t, 24> ok_h{};
        bad_h.fill(int64_t(kRows0 + 17));  // guaranteed out of range -> throws std::out_of_range
        ok_h.fill(0);
        tbl.start_async_pair(bad_h.data(), l1_async.data(), ok_h.data(), l14_async.data(), 1);
        expect_throws([&]() { tbl.wait_async_l1(); },
                      "Prove-RED: out-of-range L1 hash must rethrow from wait_async_l1()");
        expect_true(!tbl.is_async_l1_ready(),
                    "Prove-RED: is_async_l1_ready() MUST remain false after failed wait_async_l1() cleared async_l1_ex_");
        tbl.wait_async_l14();
        // Subsequent valid launch must recover cleanly!
        tbl.start_async_pair(ok_h.data(), l1_async.data(), ok_h.data(), l14_async.data(), 1);
        tbl.wait_async_l1();
        expect_true(tbl.is_async_l1_ready(), "is_async_l1_ready() recovers to true on next valid generation");
        tbl.wait_async_l14();
    }

    // 3) True multi-thread TSan stress: dedicated background thread hammers is_async_l1_ready() while main thread runs launches!
    {
        std::atomic<bool> stop_poll{false};
        std::atomic<uint64_t> poll_iters{0};
        std::thread poller([&]() {
            while (!stop_poll.load(std::memory_order_relaxed)) {
                (void)tbl.is_async_l1_ready();
                poll_iters.fetch_add(1, std::memory_order_relaxed);
            }
        });
        std::array<int64_t, 6 * 24> ok6{};
        for (int iter = 0; iter < 16; ++iter) {
            for (size_t i = 0; i < ok6.size(); ++i) ok6[i] = int64_t((iter * 13 + i) % 256);
            tbl.start_async_pair(ok6.data(), l1_async.data(), ok6.data(), l14_async.data(), 6);
            tbl.wait_async_l1();
            tbl.wait_async_l14();
        }
        stop_poll.store(true, std::memory_order_relaxed);
        poller.join();
        expect_true(poll_iters.load(std::memory_order_relaxed) > 0, "concurrent TSan poller executed");
    }

    // 4) Normalized n_nodes < K gen_tree key equality (mirrors prelaunch_c1_engram + dspark_verify_c1_gen_tree)
    {
        auto build_norm_key = [](int n_nodes, int K, const int32_t* raw_toks, bool pre_pad) {
            g2m::C1EngramPrelaunchKey k{};
            k.start_pos = 128;
            k.K = K;
            k.is_tree = true;
            k.n_nodes = n_nodes;
            for (int i = 0; i < K; ++i) {
                k.toks[size_t(i)] = (i < n_nodes) ? raw_toks[i] : (pre_pad ? raw_toks[0] : 0);
                k.par[size_t(i)] = (i == 0) ? -1 : int8_t(i - 1);
                k.dep[size_t(i)] = int8_t(i);
            }
            return k;
        };
        const int32_t toks_4[4] = {42, 100, 200, 300};
        const auto unpadded = build_norm_key(4, 6, toks_4, false);
        const auto padded_prod = build_norm_key(4, 6, toks_4, true);
        const auto padded_cons = build_norm_key(4, 6, toks_4, true);
        expect_true(unpadded != padded_cons, "Prove-RED: unpadded n_nodes<K key misses padded verify consumer");
        expect_true(padded_prod == padded_cons, "Normalized n_nodes<K producer & consumer keys match");
    }

    std::printf("[PASS] Blade 3c Engram L1 pre-launch TSan & bit-exact parity (hits=%llu misses=%llu cancels=%llu)\n",
                static_cast<unsigned long long>(ctrl.hits()),
                static_cast<unsigned long long>(ctrl.misses()),
                static_cast<unsigned long long>(ctrl.cancels()));
}

void test_blade3d_mtp_tp_moe_weightpack_slicing(const std::string& tmpdir) {
    // Use compact representative dims with exact divisibility invariants:
    //   E_total = 128 across 8 EP8 shards (16 experts/shard),
    //   H = 128 (so w13.w has rows = H/2 = 64, w13.s has rows = H/32 = 4),
    //   F = 2304 (exact real DSV4.1f intermediate_dim! 2*F = 4608, TP4 -> F_loc=576/2F=1152, TP8 -> F_loc=288/2F=576->pad 768!)
    // Also include a sentinel trunk tensor l0.moe.w13.w to verify set_mtp_tp_moe_slice NEVER disturbs trunk l0..l39!
    constexpr uint64_t kE = 128;
    constexpr uint64_t kShards = 8;
    constexpr uint64_t kEPerShard = kE / kShards;  // 16
    constexpr uint64_t kH = 128;
    constexpr uint64_t kF = 2304;

    const std::string wdir = tmpdir + "/weights";
    std::filesystem::create_directories(wdir);

    // Ground-truth full 128-expert tensors for mtp0 (w13.w, w13.s, w2.w, w2.s) + sentinel l0.moe.w13.w
    const std::vector<uint64_t> sh_w13w = {kE, kH / 2, 2 * kF};
    const std::vector<uint64_t> sh_w13s = {kE, kH / 32, 2 * kF};
    const std::vector<uint64_t> sh_w2w  = {kE, kF / 2, kH};
    const std::vector<uint64_t> sh_w2s  = {kE, kF / 32, kH};

    auto make_pattern = [](size_t n, uint64_t seed) {
        std::vector<uint8_t> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = uint8_t(splitmix64(seed + i) & 0xffu);
        return v;
    };
    const auto full_w13w = make_pattern(size_t(kE * (kH / 2) * (2 * kF)), 1111);
    const auto full_w13s = make_pattern(size_t(kE * (kH / 32) * (2 * kF)), 2222);
    const auto full_w2w  = make_pattern(size_t(kE * (kF / 2) * kH), 3333);
    const auto full_w2s  = make_pattern(size_t(kE * (kF / 32) * kH), 4444);
    const auto full_w13s_bf16 = make_pattern(size_t(kE * (kH / 32) * (2 * kF) * 2), 6666);
    const auto sentinel_l0 = make_pattern(size_t(16 * 32 * 256), 5555);

    std::vector<std::string> shard_paths;
    for (uint64_t s = 0; s < kShards; ++s) {
        const std::string sp = wdir + "/dsv41_ep8_r" + std::to_string(s) + ".g2w";
        shard_paths.push_back(sp);
        auto slice_e = [&](const std::vector<uint8_t>& full, uint64_t exp_bytes) {
            std::vector<uint8_t> sub(size_t(kEPerShard * exp_bytes));
            std::memcpy(sub.data(), full.data() + size_t(s * kEPerShard * exp_bytes), sub.size());
            return sub;
        };
        std::vector<SynthTensor> ts;
        ts.push_back({"mtp0.moe.w13.w", "u8",   {kEPerShard, kH / 2, 2 * kF}, slice_e(full_w13w, (kH / 2) * (2 * kF))});
        ts.push_back({"mtp0.moe.w13.s", "u8",   {kEPerShard, kH / 32, 2 * kF}, slice_e(full_w13s, (kH / 32) * (2 * kF))});
        ts.push_back({"mtp1.moe.w13.s", "bf16", {kEPerShard, kH / 32, 2 * kF}, slice_e(full_w13s_bf16, (kH / 32) * (2 * kF) * 2)});
        ts.push_back({"mtp0.moe.w2.w",  "u8",   {kEPerShard, kF / 2, kH},      slice_e(full_w2w, (kF / 2) * kH)});
        ts.push_back({"mtp0.moe.w2.s",  "u8",   {kEPerShard, kF / 32, kH},     slice_e(full_w2s, (kF / 32) * kH)});
        ts.push_back({"l0.moe.w13.w",   "u8",   {16, 32, 256},                 sentinel_l0});
        write_g2w_file(sp, ts);
    }

    auto verify_tp_world = [&](int tp_world, bool pad_w13_256) {
        const uint64_t f_loc = kF / uint64_t(tp_world);
        const uint64_t w13_cols_raw = 2 * f_loc;
        const uint64_t w13_cols_pad = pad_w13_256 ? ((w13_cols_raw + 255ull) & ~255ull) : w13_cols_raw;
        std::vector<uint8_t> rec_w13w(full_w13w.size(), 0xAA);
        std::vector<uint8_t> rec_w13s(full_w13s.size(), 0xAA);
        std::vector<uint8_t> rec_w13s_bf16(full_w13s_bf16.size(), 0xAA);
        std::vector<uint8_t> rec_w2w(full_w2w.size(), 0xAA);
        std::vector<uint8_t> rec_w2s(full_w2s.size(), 0xAA);

        for (int r = 0; r < tp_world; ++r) {
            g2m::WeightPack wp(shard_paths[0]);
            wp.set_mtp_tp_moe_slice(r, tp_world, shard_paths, pad_w13_256);
            expect_true(wp.has_mtp_tp_moe_slice() && wp.mtp_tp_moe_world() == tp_world &&
                            wp.mtp_tp_moe_pad_w13_256() == pad_w13_256,
                        "mtp_tp_moe metadata matches");
            // Trunk l0.moe.w13.w MUST be 100% untouched!
            const auto l0_got = wp.read("l0.moe.w13.w");
            expect_true(l0_got == sentinel_l0, "set_mtp_tp_moe_slice must NOT touch trunk l0..l39 tensors");

            // Verify exact shapes & sizes
            wp.check("mtp0.moe.w13.w", g2m::DType::U8, {kE, kH / 2, w13_cols_pad});
            wp.check("mtp0.moe.w13.s", g2m::DType::U8, {kE, kH / 32, w13_cols_pad});
            wp.check("mtp0.moe.w2.w",  g2m::DType::U8, {kE, f_loc / 2, kH});
            wp.check("mtp0.moe.w2.s",  g2m::DType::U8, {kE, f_loc / 32, kH});

            const auto rw13w = wp.read("mtp0.moe.w13.w");
            const auto rw13s = wp.read("mtp0.moe.w13.s");
            const auto rw2w  = wp.read("mtp0.moe.w2.w");
            const auto rw2s  = wp.read("mtp0.moe.w2.s");

            // Stitch rank r's slice back into rec_* AND verify zero-padding columns when pad_w13_256==true!
            for (uint64_t e = 0; e < kE; ++e) {
                for (uint64_t row = 0; row < kH / 2; ++row) {
                    const uint8_t* src = rw13w.data() + (e * (kH / 2) + row) * w13_cols_pad;
                    uint8_t* dst = rec_w13w.data() + (e * (kH / 2) + row) * (2 * kF) + uint64_t(r) * w13_cols_raw;
                    std::memcpy(dst, src, size_t(w13_cols_raw));
                    for (uint64_t c = w13_cols_raw; c < w13_cols_pad; ++c) {
                        expect_true(src[c] == 0u, "w13.w pad_w13_256 tail must be zero-filled");
                    }
                }
                for (uint64_t row = 0; row < kH / 32; ++row) {
                    const uint8_t* src = rw13s.data() + (e * (kH / 32) + row) * w13_cols_pad;
                    uint8_t* dst = rec_w13s.data() + (e * (kH / 32) + row) * (2 * kF) + uint64_t(r) * w13_cols_raw;
                    std::memcpy(dst, src, size_t(w13_cols_raw));
                    for (uint64_t c = w13_cols_raw; c < w13_cols_pad; ++c) {
                        expect_true(src[c] == 0u, "w13.s pad_w13_256 tail must be zero-filled");
                    }
                }
                {
                    const uint64_t dst_rows = f_loc / 2;
                    const uint8_t* src = rw2w.data() + e * dst_rows * kH;
                    uint8_t* dst = rec_w2w.data() + (e * (kF / 2) + uint64_t(r) * dst_rows) * kH;
                    std::memcpy(dst, src, size_t(dst_rows * kH));
                }
                {
                    const uint64_t dst_rows = f_loc / 32;
                    const uint8_t* src = rw2s.data() + e * dst_rows * kH;
                    uint8_t* dst = rec_w2s.data() + (e * (kF / 32) + uint64_t(r) * dst_rows) * kH;
                    std::memcpy(dst, src, size_t(dst_rows * kH));
                }
            }
            // Also verify 2-byte BF16 elem_b=2 with pad_w13_256 (catches bytes-vs-elements alignment bugs!)
            const auto& ew13s_bf = wp.at("mtp1.moe.w13.s");
            expect_true(ew13s_bf.shape == std::vector<uint64_t>({kE, kH / 32, w13_cols_pad}) &&
                            ew13s_bf.bytes == kE * (kH / 32) * w13_cols_pad * 2,
                        "mtp1.moe.w13.s BF16 shape/bytes mismatch");
            const auto bw13s_bf = wp.read("mtp1.moe.w13.s");
            for (uint64_t e = 0; e < kE; ++e) {
                for (uint64_t row = 0; row < kH / 32; ++row) {
                    const uint8_t* src = bw13s_bf.data() + ((e * (kH / 32) + row) * w13_cols_pad) * 2;
                    uint8_t* dst = rec_w13s_bf16.data() + ((e * (kH / 32) + row) * (2 * kF) + uint64_t(r) * w13_cols_raw) * 2;
                    std::memcpy(dst, src, size_t(w13_cols_raw * 2));
                    for (uint64_t c = w13_cols_raw * 2; c < w13_cols_pad * 2; ++c) {
                        expect_true(src[c] == 0u, "mtp1.moe.w13.s BF16 pad bytes must be 0");
                    }
                }
            }
        }
        expect_true(rec_w13w == full_w13w, "reconstructed mtp0.moe.w13.w must be 100% bit-exact");
        expect_true(rec_w13s == full_w13s, "reconstructed mtp0.moe.w13.s must be 100% bit-exact");
        expect_true(rec_w13s_bf16 == full_w13s_bf16, "reconstructed mtp1.moe.w13.s BF16 (elem_b=2) must be 100% bit-exact");
        expect_true(rec_w2w == full_w2w,   "reconstructed mtp0.moe.w2.w must be 100% bit-exact");
        expect_true(rec_w2s == full_w2s,   "reconstructed mtp0.moe.w2.s must be 100% bit-exact");
    };

    // 4c TP4 (F_loc=576, unpadded) & 8c TP8/DP2xTP4 (F_loc=288, pad_w13_256=true)
    verify_tp_world(4, false);
    verify_tp_world(8, true);

    // Prove-RED fail-closed negative guards
    {
        g2m::WeightPack wp(shard_paths[0]);
        expect_throws([&]() { wp.set_mtp_tp_moe_slice(0, 2, shard_paths, false); },
                      "Prove-RED: tp_world=2 must throw");
        expect_throws([&]() { wp.set_mtp_tp_moe_slice(4, 4, shard_paths, false); },
                      "Prove-RED: tp_rank >= tp_world must throw");
        std::vector<std::string> bad7(shard_paths.begin(), shard_paths.begin() + 7);
        expect_throws([&]() { wp.set_mtp_tp_moe_slice(0, 4, bad7, false); },
                      "Prove-RED: 7 shards (!= 8) must throw");
        // Missing shard file
        auto bad_miss = shard_paths;
        bad_miss[7] = wdir + "/does_not_exist.g2w";
        expect_throws([&]() { wp.set_mtp_tp_moe_slice(0, 4, bad_miss, false); },
                      "Prove-RED: missing shard file must throw");
    }

    std::printf("[PASS] Blade 3d WeightPack::set_mtp_tp_moe_slice TP4(F=576) & TP8(F=288,pad256) bit-exact + Prove-RED\n");
}

}  // namespace

int main() {
    const char* env_tmp = std::getenv("TMPDIR");
    const std::string tmp_root = (env_tmp && *env_tmp) ? std::string(env_tmp) : std::string("/tmp");
    const std::string tmpdir = tmp_root + "/g2m_test_wave4a_" + std::to_string(::getpid());
    std::filesystem::remove_all(tmpdir);
    std::filesystem::create_directories(tmpdir);
    try {
        test_blade3c_engram_prelaunch_tsan_and_exactness(tmpdir);
        test_blade3d_mtp_tp_moe_weightpack_slicing(tmpdir);
    } catch (...) {
        std::filesystem::remove_all(tmpdir);
        throw;
    }
    std::filesystem::remove_all(tmpdir);
    std::printf("[PASS] test_decode_policy_zero_card: %d checks passed (0 failed)\n",
                g_checks.load(std::memory_order_relaxed));
    return 0;
}
