// L0 CPU unit test: exhaustive AVX-512 bit-exactness (65,536 pairs) + G2EP0001 P1/P2 pack parity
// + batch dedup + kImageTokenId (129264) DEAD=-1 across chunk & Prefill->Decode boundaries.
#include "g2m/engram.hpp"
#include "g2m/engram_pack_format.hpp"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #expr); std::abort(); } } while (0)

namespace {

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

void write_safetensors_shard(const std::string& path, int lid, uint64_t rows, uint64_t seed) {
    std::vector<uint8_t> w(rows * 256), s(rows * 8);
    for (size_t i = 0; i < w.size(); ++i) w[i] = uint8_t(splitmix64(seed + i) & 0xffu);
    for (size_t i = 0; i < s.size(); ++i) s[i] = uint8_t(splitmix64(seed + 1000003ull + i) & 0xffu);

    const std::string wk = "layers." + std::to_string(lid) + ".engram.embed.weight";
    const std::string sk = "layers." + std::to_string(lid) + ".engram.embed.scale";
    nlohmann::ordered_json hdr;
    hdr[wk] = {{"dtype", "F8_E4M3"}, {"shape", {rows, 256}}, {"data_offsets", {0, w.size()}}};
    hdr[sk] = {{"dtype", "F8_E8M0"}, {"shape", {rows, 8}}, {"data_offsets", {w.size(), w.size() + s.size()}}};
    std::string hstr = hdr.dump();
    const uint64_t hlen = hstr.size();

    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    CHECK(f.good());
    f.write(reinterpret_cast<const char*>(&hlen), 8);
    f.write(hstr.data(), std::streamsize(hstr.size()));
    f.write(reinterpret_cast<const char*>(w.data()), std::streamsize(w.size()));
    f.write(reinterpret_cast<const char*>(s.data()), std::streamsize(s.size()));
    f.close();
}

void write_engram_meta(const std::string& path, uint32_t vocab, uint64_t rows0, uint64_t rows1) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    CHECK(f.good());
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

    int64_t primes[2][3][8]{};
    int64_t offsets[2][24]{};
    int64_t mults[2][4]{};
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
    f.close();
}

void write_index_json(const std::string& path) {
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

}  // namespace

int main(int argc, char** argv) {
    const std::string packer = (argc > 1) ? argv[1] : "./build/g2m_pack_engram";
    const std::string tmpdir = "/tmp/g2m_test_pack_" + std::to_string(::getpid());
    std::filesystem::remove_all(tmpdir);
    std::filesystem::create_directories(tmpdir);

    const uint32_t kVocab = 130000;  // includes kImageTokenId = 129264
    const uint64_t kRows0 = 5117;    // intentionally NOT multiple of 15 or 16!
    const uint64_t kRows1 = 5233;
    const std::string meta_path = tmpdir + "/engram_meta.bin";
    write_engram_meta(meta_path, kVocab, kRows0, kRows1);
    write_safetensors_shard(tmpdir + "/model-00047-of-00048.safetensors", 1, kRows0, 0x1111ull);
    write_safetensors_shard(tmpdir + "/model-00048-of-00048.safetensors", 14, kRows1, 0x2222ull);
    write_index_json(tmpdir + "/model.safetensors.index.json");

    // 1. Exhaustive 65,536 (e4m3, e8m0) AVX-512 vs scalar bit-exactness check!
    {
        g2m::EngramTable tbl(meta_path, tmpdir);
        const bool has_avx = g2m::EngramTable::cpu_supports_avx512_dequant();
        uint8_t w256[256], s8[8];
        uint16_t out_s[256], out_v[256];
        for (int e8 = 0; e8 < 256; ++e8) {
            std::memset(s8, e8, 8);
            for (int e4 = 0; e4 < 256; ++e4) w256[e4] = uint8_t(e4);
            tbl.dequant_row_scalar(w256, s8, out_s);
            tbl.dequant_row_avx512(w256, s8, out_v);
            if (std::memcmp(out_s, out_v, sizeof(out_s)) != 0) {
                for (int i = 0; i < 256; ++i) {
                    if (out_s[i] != out_v[i]) {
                        std::fprintf(stderr, "[FAIL] dequant mismatch e8=%d e4=%d scalar=0x%04x avx=0x%04x\n",
                                     e8, i, out_s[i], out_v[i]);
                        std::filesystem::remove_all(tmpdir);
                        return 1;
                    }
                }
            }
        }
        std::printf("[PASS] exhaustive 65536 (e4m3, e8m0) bit-exact check (avx512_active=%d)\n", int(has_avx));
    }

    // 2. Pack P1 (dense264) and P2 (block4k) via g2m_pack_engram
    const std::string p1_path = tmpdir + "/engram_p1.g2ep";
    const std::string p2_path = tmpdir + "/engram_p2.g2ep";
    const std::string cmd1 = packer + " --ckpt " + tmpdir + " --engram-meta " + meta_path +
                             " --out " + p1_path + " --layout dense264 --verify 1024";
    const std::string cmd2 = packer + " --ckpt " + tmpdir + " --engram-meta " + meta_path +
                             " --out " + p2_path + " --layout block4k --verify 1024";
    CHECK(std::system(cmd1.c_str()) == 0);
    CHECK(std::system(cmd2.c_str()) == 0);

    // 3. Bit-exact parity: raw vs P1 vs P2, including repeated tokens & image token 129264 crossing chunk + prefill->decode!
    std::vector<int32_t> tokens;
    for (int i = 0; i < 20; ++i) tokens.push_back(100 + (i % 5));  // lots of dup n-grams!
    tokens.push_back(g2m::EngramTable::kImageTokenId);             // DEAD at boundary!
    tokens.push_back(g2m::EngramTable::kImageTokenId);
    for (int i = 0; i < 12; ++i) tokens.push_back(200 + (i % 3));
    tokens.push_back(g2m::EngramTable::kImageTokenId);             // DEAD right before decode transition
    for (int i = 0; i < 10; ++i) tokens.push_back(300 + (i % 4));

    auto run_seq = [&](const g2m::EngramConfig& cfg) -> std::vector<uint16_t> {
        g2m::EngramTable tbl(meta_path, tmpdir, cfg);
        std::vector<int32_t> hist;
        std::vector<uint16_t> all(tokens.size() * 2 * 6144, 0);
        // Chunked prefill: [0..19], [19..25] (spans DEAD!), [25..34] (ends on DEAD!), then C1 decode!
        const std::vector<std::pair<int, int>> spans = {{0, 19}, {19, 6}, {25, 9}};
        for (auto [start, len] : spans) {
            tbl.push_tokens(hist, start, tokens.data() + start, len);
            tbl.lookup_tokens_bf16(0, hist, start, len, all.data() + size_t(start) * 6144);
            tbl.lookup_tokens_bf16(1, hist, start, len, all.data() + (tokens.size() + size_t(start)) * 6144);
        }
        for (size_t pos = 34; pos < tokens.size(); ++pos) {
            tbl.push_tokens(hist, int(pos), tokens.data() + pos, 1);
            tbl.lookup_tokens_bf16(0, hist, int(pos), 1, all.data() + pos * 6144);
            tbl.lookup_tokens_bf16(1, hist, int(pos), 1, all.data() + (tokens.size() + pos) * 6144);
        }
        // Verify DEAD positions are strictly all-zero!
        for (size_t pos = 0; pos < tokens.size(); ++pos) {
            if (tokens[pos] == g2m::EngramTable::kImageTokenId) {
                for (int l = 0; l < 2; ++l) {
                    const uint16_t* row = all.data() + (size_t(l) * tokens.size() + pos) * 6144;
                    for (int k = 0; k < 6144; ++k) CHECK(row[k] == 0);
                }
            }
        }
        return all;
    };

    const auto ref = run_seq(g2m::EngramConfig{});
    g2m::EngramConfig cfg_p1;
    cfg_p1.pack_path = p1_path;
    const auto out_p1 = run_seq(cfg_p1);
    CHECK(ref == out_p1);

    g2m::EngramConfig cfg_p2;
    cfg_p2.pack_path = p2_path;
    const auto out_p2 = run_seq(cfg_p2);
    CHECK(ref == out_p2);

    std::filesystem::remove_all(tmpdir);
    std::printf("[PASS] raw vs G2EP0001 P1 (dense264) vs P2 (block4k) bit-exact (incl. dup + DEAD=129264 boundaries)\n");
    std::printf("[ALL PASS] test_engram_pack_and_avx512\n");
    return 0;
}
