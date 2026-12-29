// SPDX-License-Identifier: Apache-2.0
// Lane A3: Pure-CPU L0 test for GET /v1/radix_digest + cross-language SHA-256 Bloom parity (zero card).
// Uses mock HTTP port 18095 exclusively; touches zero hardware accelerators.
#ifdef NDEBUG
#undef NDEBUG
#endif

#include "g2m/canon_prefix_hash.hpp"
#include "g2m/dsv41_chat_codec.hpp"
#include "g2m/model_backend.hpp"
#include "g2m/prefix_radix_cache.hpp"
#include "g2m/serving_engine.hpp"
#include "g2m/serving_frontend.hpp"
#include "g2m/tokenizer.hpp"
#include "httplib/httplib.h"

#include <nlohmann/json.hpp>

#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <set>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace g2m;

namespace {

constexpr int32_t kThinkCloseId = 6;
constexpr int32_t kByteBase = 16;
constexpr int32_t kVocabSize = 272;

struct OracleKey {
    PrefixHash128 key;
    const char* hex32;
    uint64_t pair_h1;
    uint64_t pair_h2;
};

constexpr OracleKey kOracleKeys[3] = {
    {{0x0000000000000000ull, 0x000000000000000aull},
     "0000000000000000000000000000000a",
     0x42021ac96dad813bull, 0xf09e061c43e97a89ull},
    {{0x0123456789abcdefull, 0xfedcba9876543210ull},
     "0123456789abcdeffedcba9876543210",
     0x411d3f1d2390ff3full, 0x482ac8df4e730781ull},
    {{0xdeadbeefcafebabeull, 0x0123456789abcdefull},
     "deadbeefcafebabe0123456789abcdef",
     0xe7a06416e346c568ull, 0x7d34a002e5154999ull},
};

bool is_lower_hex32(const std::string& s) {
    if (s.size() != 32u) return false;
    for (char c : s) {
        const bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        if (!ok) return false;
    }
    return true;
}

std::string write_mock_tekken() {
    const std::string path = "/tmp/g2m_radix_digest_tok_" + std::to_string(long(::getpid())) + ".json";
    static const char kB64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    auto b64_1 = [&](uint8_t b) {
        std::string s;
        s.push_back(kB64[b >> 2]);
        s.push_back(kB64[(b & 3) << 4]);
        s.append("==");
        return s;
    };
    ojson j;
    j["config"] = {
        {"pattern", "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+|\\s+|."},
        {"default_vocab_size", kVocabSize},
        {"default_num_special_tokens", kByteBase},
    };
    ojson vocab = ojson::array();
    for (int b = 0; b < 256; ++b) {
        vocab.push_back({{"rank", b}, {"token_bytes", b64_1(uint8_t(b))}});
    }
    j["vocab"] = std::move(vocab);
    j["special_tokens"] = ojson::array({
        {{"rank", 0}, {"token_str", "<unk>"}, {"is_control", true}},
        {{"rank", 1}, {"token_str", "<s>"}, {"is_control", true}},
        {{"rank", 2}, {"token_str", "</s>"}, {"is_control", true}},
        {{"rank", 3}, {"token_str", "<\xef\xbd\x9c" "begin\xe2\x96\x81of\xe2\x96\x81sentence\xef\xbd\x9c>"}, {"is_control", true}},
        {{"rank", 4}, {"token_str", "<\xef\xbd\x9cUser\xef\xbd\x9c>"}, {"is_control", true}},
        {{"rank", 5}, {"token_str", "<\xef\xbd\x9c" "Assistant\xef\xbd\x9c>"}, {"is_control", true}},
        {{"rank", 6}, {"token_str", "</think>"}, {"is_control", true}},
        {{"rank", 7}, {"token_str", "<\xef\xbd\x9c" "end\xe2\x96\x81of\xe2\x96\x81sentence\xef\xbd\x9c>"}, {"is_control", true}},
        {{"rank", 8}, {"token_str", "<think>"}, {"is_control", true}},
        {{"rank", 10}, {"token_str", "[IMG]"}, {"is_control", true}},
    });
    std::FILE* f = std::fopen(path.c_str(), "wb");
    assert(f != nullptr);
    const std::string d = j.dump();
    assert(std::fwrite(d.data(), 1, d.size(), f) == d.size());
    std::fclose(f);
    return path;
}

class DummyStreamParser final : public ChatStreamParser {
public:
    void push(std::string_view) override {}
    void finish() override {}
    bool alive() const noexcept override { return true; }
    bool calls_closed() const noexcept override { return false; }
    bool saw_tool_calls() const noexcept override { return false; }
};

class DummyChatCodec final : public ChatCodec {
public:
    std::string format_chat(const ojson&, const ojson*, const ojson*, const Tokenizer&,
                            bool, int, const std::string&, const std::string&, bool) const override {
        return {};
    }
    FrontendVlEncodedChat format_chat_vl(const ojson&, const ojson*, const ojson*, const Tokenizer&,
                                         bool, int, const std::string&, const std::string&, bool) const override {
        return {};
    }
    bool messages_have_tool_history(const ojson&) const override { return false; }
    bool has_calls_close_marker(std::string_view) const override { return false; }
    int32_t image_token_id() const noexcept override { return 10; }
    std::string_view think_end_marker() const noexcept override { return "</think>"; }
    int32_t think_end_token_id() const noexcept override { return kThinkCloseId; }
    ParsedChatCompletion parse_completion(std::string_view, bool, bool, uint64_t, size_t) const override {
        return {};
    }
    std::unique_ptr<ChatStreamParser> make_stream_parser(bool, bool, uint64_t, ChatStreamCallbacks,
                                                         size_t) const override {
        return std::make_unique<DummyStreamParser>();
    }
};

class MinimalModelBackend final : public ModelBackend {
public:
    MinimalModelBackend() {
        caps_.model_family = "mock-radix-digest";
        caps_.architecture_tag = "Mock-Radix";
        caps_.world_size = 1;
        caps_.tp_size = 1;
        caps_.dp_groups = 1;
        caps_.ep_size = 1;
        caps_.max_seq_len = 4096;
        caps_.max_slots_per_rank = 4;
        caps_.vocab_size = kVocabSize;
    }
    const ModelCapabilities& capabilities() const noexcept override { return caps_; }
    HbmBudgetSnapshot hbm_budget_snapshot() const override {
        HbmBudgetSnapshot hb{};
        hb.kv_pages_total = 100;
        hb.kv_pages_used = 42;
        return hb;
    }
    void release_slot(int) override {}
    void shutdown() override {}
    DecodeStepResult decode_step(const DecodeStepRequest&) override {
        DecodeStepResult r{};
        r.accepted_count = 1;
        r.tokens[0] = 2;
        return r;
    }
    void populate_backend_health(nlohmann::ordered_json& j) const override {
        j["kv_pool_utilization"] = 0.42;
        j["effective_manifest"] = {{"weight_fingerprint", "9f86d081884c7d659a2feaa0c55ad015"}};
    }

private:
    ModelCapabilities caps_{};
};

class BareServingBackend final : public ServingBackend {
public:
    BareServingBackend(const Tokenizer& tok, const ChatCodec& codec, FrontendConfig cfg)
        : tok_(tok), codec_(codec), cfg_(std::move(cfg)) {}
    const Tokenizer& tokenizer() const override { return tok_; }
    const ChatCodec& chat_codec() const override { return codec_; }
    const FrontendConfig& config() const override { return cfg_; }
    std::shared_ptr<VisionSidecarClient> vision_client() const override { return nullptr; }
    FlightRecorder* flight_recorder() override { return nullptr; }
    FrontendCounters& counters() override { return counters_; }
    const GuidedVocabIndex* guided_vocab() const override { return nullptr; }
    bool is_draining() const override { return false; }
    bool supports_prompt_logprobs() const override { return false; }
    bool submit_request(std::shared_ptr<FrontendRequest>, std::string& err, int& status) override {
        err = "unused";
        status = 501;
        return false;
    }
    void populate_health(ojson& j) const override { j["status"] = "ok"; }
    void append_prometheus_metrics(std::string&) const override {}

private:
    const Tokenizer& tok_;
    const ChatCodec& codec_;
    FrontendConfig cfg_;
    FrontendCounters counters_{};
};

std::vector<int32_t> make_prompt(int blocks, int32_t seed) {
    std::vector<int32_t> toks(size_t(blocks) * size_t(PrefixKvLayout::kBlockTokens));
    for (size_t i = 0; i < toks.size(); ++i) {
        toks[i] = int32_t((i * 131u + uint32_t(seed) * 977u + 17u) % 240u + 16u);
    }
    return toks;
}

void save_prefix_only(PrefixRadixDir& dir, const std::vector<int32_t>& prompt) {
    const int P = int(prompt.size());
    auto plan = dir.prepare_save(prompt.data(), P, 0, /*full_40l=*/false);
    assert(plan.should_save);
    dir.commit_save(plan, prompt.data());
}

void test_cross_language_oracle_vectors() {
    for (const auto& ok : kOracleKeys) {
        assert(ok.key.hex32() == ok.hex32);
        assert(is_lower_hex32(ok.key.hex32()));
        uint64_t h1 = 0, h2 = 0;
        RadixBloomFilter::hash_pair(ok.key, h1, h2);
        assert(h1 == ok.pair_h1);
        assert(h2 == ok.pair_h2);
        assert((h2 & 1ull) == 1ull);
    }

    // B256_K4 exact cross-language oracle
    RadixBloomFilter bf;
    assert(RadixBloomFilter::init(bf, 256, 4));
    for (const auto& ok : kOracleKeys) bf.insert(ok.key);
    assert(bf.bits_base64() == "AgAAAAAACIgCIAAAAAEAAAAAAAQAAAAAFQBAAAAAAAA=");
    for (const auto& ok : kOracleKeys) assert(bf.contains(ok.key));

    // Red-first mutation verification: flipping 1 bit changes Base64 and fails equality
    std::vector<uint8_t> decoded;
    assert(decode_base64_standard("AgAAAAAACIgCIAAAAAEAAAAAAAQAAAAAFQBAAAAAAAA=", decoded));
    assert(decoded == bf.bits);
    decoded[0] ^= 0x01u;
    assert(encode_base64_standard(decoded.data(), decoded.size()) != bf.bits_base64());

    // B130_K7 (non-byte-aligned 130 bits + '=' padding)
    RadixBloomFilter bf130;
    assert(RadixBloomFilter::init(bf130, 130, 7));
    for (const auto& ok : kOracleKeys) bf130.insert(ok.key);
    assert(bf130.bits_base64() == "AMAxAghAgAACAQAslEAAGAI=");
    for (const auto& ok : kOracleKeys) assert(bf130.contains(ok.key));

    // SINGLE_ZERO_B64_K3
    RadixBloomFilter bf0;
    assert(RadixBloomFilter::init(bf0, 64, 3));
    bf0.insert(PrefixHash128{0ull, 0ull});
    assert(bf0.bits_base64() == "AAAgAIAAAEA=");
    assert(bf0.contains(PrefixHash128{0ull, 0ull}));

    // Tenant-separated domain vectors (must match Python SHA-256 oracle and remain disjoint)
    const char* alpha_hex[3] = {
        "c1ee9751f12cf27784643e5fd8b520b9",
        "cb02b61070798af1e770a3eda273f929",
        "bd00ebfb09c3f391c7ad36a525c98f74",
    };
    const char* beta_hex[3] = {
        "88220f46a479520c19dce32d55c4f0d5",
        "6ad75efcf52f20d1343443d96f661222",
        "48bda91c800361f8034350b4a9b6df55",
    };
    RadixBloomFilter bfa, bfb;
    assert(RadixBloomFilter::init(bfa, 256, 4));
    assert(RadixBloomFilter::init(bfb, 256, 4));
    for (int i = 0; i < 3; ++i) {
        const PrefixHash128 ka = apply_radix_tenant_domain(kOracleKeys[i].key, "tenant-alpha");
        const PrefixHash128 kb = apply_radix_tenant_domain(kOracleKeys[i].key, "tenant-beta");
        assert(ka.hex32() == alpha_hex[i]);
        assert(kb.hex32() == beta_hex[i]);
        assert(ka != kb);
        bfa.insert(ka);
        bfb.insert(kb);
    }
    assert(bfa.bits_base64() == "AAAAgCQBAAAEAAABAAAAAAAAAIAAAAAgAAAAACAACBA=");
    assert(bfb.bits_base64() == "AAAAgAAEAAAQIACAAAIAAACAAAAAAAAAIABAAAABEAQ=");

    // Boundary & malformed validation (fail-closed)
    RadixBloomFilter bad;
    assert(!RadixBloomFilter::init(bad, 0, 4));
    assert(!RadixBloomFilter::init(bad, kRadixBloomMaxBits + 1u, 4));
    assert(!RadixBloomFilter::init(bad, 256, 0));
    assert(!RadixBloomFilter::init(bad, 256, kRadixBloomMaxHashes + 1u));
    assert(!RadixBloomFilter::from_bytes(bad, std::vector<uint8_t>(1, 0), 16, 4));
    assert(!decode_base64_standard("ABC", decoded));
    assert(!decode_base64_standard("AB=C", decoded));
    assert(!decode_base64_standard("AB$C", decoded));

    std::string st;
    assert(sanitize_radix_tenant_namespace("tenant-alpha", st) && st == "tenant-alpha");
    assert(sanitize_radix_tenant_namespace("org.1:team_2", st) && st == "org.1:team_2");
    assert(!sanitize_radix_tenant_namespace("", st));
    assert(!sanitize_radix_tenant_namespace("   ", st));
    assert(!sanitize_radix_tenant_namespace("bad tenant", st));
    assert(!sanitize_radix_tenant_namespace("bad\r\ninject", st));
    assert(!sanitize_radix_tenant_namespace("a/b", st));
    assert(!sanitize_radix_tenant_namespace(std::string(129, 'a'), st));

    assert(etag_matches_if_none_match("\"42\"", 42));
    assert(etag_matches_if_none_match("W/\"42\"", 42));
    assert(etag_matches_if_none_match("\"1\", \"42\", \"99\"", 42));
    assert(etag_matches_if_none_match("*", 42));
    assert(!etag_matches_if_none_match("\"41\"", 42));
    assert(!etag_matches_if_none_match("42", 42));
    assert(!etag_matches_if_none_match("", 0));

    std::cout << "[PASS] 1. Cross-language SHA-256 Bloom/hex32/tenant/ETag oracle vectors (bit-exact)\n";
}

void test_radix_dir_lifecycle_cap_and_concurrency() {
    PrefixKvLayout lay = PrefixKvLayout::make(true, true, false, true, false);
    lay.model_fingerprint = PrefixHash128{0x9f86d081884c7d65ull, 0x9a2feaa0c55ad015ull};

    // 1) Empty -> save 2 blocks -> evict via tight budget -> verify epoch monotonicity
    {
        PrefixRadixDir dir;
        const uint64_t two_blk_budget = 2ull * lay.block_bytes + lay.ckpt_bytes(512, false);
        dir.init(lay, two_blk_budget, 8, 4, /*pool=*/nullptr, /*disk=*/nullptr);
        RadixDigestSnapshot snap;
        dir.export_radix_digest("", snap);
        assert(snap.schema_version == 1u);
        assert(snap.block_tokens == 256u);
        assert(snap.epoch == 0u);
        assert(snap.total_cached_blocks == 0u);
        assert(snap.prefix_hashes.empty());
        assert(!snap.has_bloom);

        const auto p1 = make_prompt(2, 1);
        save_prefix_only(dir, p1);
        RadixDigestSnapshot s1;
        dir.export_radix_digest("", s1);
        assert(s1.epoch > snap.epoch);
        assert(s1.total_cached_blocks == 2u);
        assert(s1.prefix_hashes.size() == 2u);
        assert(s1.has_bloom);
        for (const auto& k : s1.prefix_hashes) assert(s1.bloom.contains(k));

        // Save disjoint 2-block prompt -> evicts p1
        const auto p2 = make_prompt(2, 99);
        save_prefix_only(dir, p2);
        RadixDigestSnapshot s2;
        dir.export_radix_digest("", s2);
        assert(s2.epoch > s1.epoch);
        assert(s2.total_cached_blocks == 2u);
        assert(s2.prefix_hashes != s1.prefix_hashes);
        for (const auto& k : s2.prefix_hashes) assert(s2.bloom.contains(k));
    }

    // 2) > 4096 live blocks: prefix_hashes capped strictly at 4096, Bloom covers 100% of live blocks
    {
        PrefixRadixDir dir;
        constexpr int kBlocks = 4200;
        const uint64_t big_budget = uint64_t(kBlocks) * lay.block_bytes + 4ull * lay.ckpt_bytes(256, false);
        dir.init(lay, big_budget, uint32_t(kBlocks + 16), 8, /*pool=*/nullptr, /*disk=*/nullptr);
        // Save 168 disjoint prompts of 25 blocks each? Actually single chain of 4200 blocks uses only 1 ckpt!
        const auto huge = make_prompt(kBlocks, 7);
        save_prefix_only(dir, huge);
        RadixDigestSnapshot sh;
        dir.export_radix_digest("", sh);
        assert(sh.total_cached_blocks == uint64_t(kBlocks));
        assert(sh.prefix_hashes.size() == kRadixDigestMaxPrefixHashes);
        assert(sh.has_bloom);
        assert(sh.bloom.num_bits <= kRadixBloomMaxBits);
        assert(sh.bloom.num_hashes >= 1u && sh.bloom.num_hashes <= kRadixBloomMaxHashes);

        // Verify ALL 4200 chained keys (including the oldest 104 truncated from prefix_hashes) are in Bloom!
        PrefixHash128 kh = PrefixHash128::seed();
        for (int b = 0; b < kBlocks; ++b) {
            kh = PrefixHash128::advance_range(kh, huge.data() + size_t(b) * 256u, b * 256, 256, nullptr);
            assert(sh.bloom.contains(kh));
        }
    }

    // 3) Lock-free concurrent writer + 4 readers stress test (TSan-clean)
    {
        PrefixRadixDir dir;
        const uint64_t budget = 16ull * lay.block_bytes + 8ull * lay.ckpt_bytes(512, false);
        dir.init(lay, budget, 32, 16, /*pool=*/nullptr, /*disk=*/nullptr);
        std::atomic<bool> stop{false};
        std::vector<std::thread> readers;
        std::atomic<uint64_t> reads{0};
        for (int t = 0; t < 4; ++t) {
            readers.emplace_back([&, t]() {
                uint64_t prev_ep = 0;
                const char* tname = (t % 2 == 0) ? "" : "tenant-alpha";
                while (!stop.load(std::memory_order_acquire)) {
                    RadixDigestSnapshot rs;
                    dir.export_radix_digest(tname, rs);
                    assert(rs.epoch >= prev_ep);
                    assert(rs.prefix_hashes.size() <= kRadixDigestMaxPrefixHashes);
                    assert(rs.total_cached_blocks <= 32u);
                    prev_ep = rs.epoch;
                    reads.fetch_add(1, std::memory_order_relaxed);
                }
            });
        }
        for (int i = 0; i < 120; ++i) {
            const auto p = make_prompt(2, i + 100);
            save_prefix_only(dir, p);
        }
        stop.store(true, std::memory_order_release);
        for (auto& th : readers) th.join();
        assert(reads.load() > 0u);
    }

    std::cout << "[PASS] 2. PrefixRadixDir lifecycle, >4096 cap + 100% Bloom recall, concurrent lock-free stress\n";
}

void test_canon_v2_oracle_fixture_and_eviction() {
#ifndef G2M_SOURCE_DIR
#define G2M_SOURCE_DIR "."
#endif
    const char* env_dir = std::getenv("G2M_FIXTURE_DIR");
    const std::string base_dir = (env_dir && *env_dir) ? std::string(env_dir) : std::string(G2M_SOURCE_DIR);
    std::ifstream ifs(base_dir + "/tests/fixtures/radix_canon_v2_vectors.json");
    if (!ifs.is_open()) ifs.open("../tests/fixtures/radix_canon_v2_vectors.json");
    if (!ifs.is_open()) ifs.open("../../tests/fixtures/radix_canon_v2_vectors.json");
    assert(ifs.is_open() && "missing tests/fixtures/radix_canon_v2_vectors.json");
    ojson fix = ojson::parse(ifs);
    assert(fix["fixture_version"] == 2);
    assert(fix["hash_scheme"] == kHashSchemeUtf8CanonV2);
    assert(fix["canon_spec_version"] == kCanonSpecVersionV2);
    assert(fix["canon_block_units"] == kCanonBlockUnitsV2);
    const auto& cases = fix["cases"];

    auto check_case = [&](const char* name) {
        const auto& c = cases.at(name);
        const auto blocks = compute_canon_prefix_blocks_v2(c["request"]);
        const auto& exp = c["expected_blocks"];
        assert(blocks.size() == exp.size());
        for (size_t i = 0; i < blocks.size(); ++i) {
            assert(blocks[i].hex32() == exp[i].get<std::string>());
        }
        return blocks;
    };

    const auto t1 = check_case("openai_turn1");
    const auto t2 = check_case("openai_turn2_reordered_tools_required");
    assert(t2.size() > t1.size());
    for (size_t i = 0; i < t1.size(); ++i) assert(t2[i] == t1[i]);
    check_case("openai_turn1_tool_choice_none");
    const auto mm_c = check_case("multimodal_openai_compact");
    const auto mm_w = check_case("multimodal_openai_wrapped_alias");
    const auto mm_d = check_case("multimodal_openai_different_image");
    assert(mm_c == mm_w && mm_c != mm_d);

    // Tenant v2 separation parity
    const auto& exp_a = cases["openai_turn1"]["expected_tenant_alpha"];
    const auto& exp_b = cases["openai_turn1"]["expected_tenant_beta"];
    assert(exp_a.size() == t1.size() && exp_b.size() == t1.size());
    for (size_t i = 0; i < t1.size(); ++i) {
        assert(apply_radix_tenant_domain_v2(t1[i], "tenant-alpha").hex32() == exp_a[i].get<std::string>());
        assert(apply_radix_tenant_domain_v2(t1[i], "tenant-beta").hex32() == exp_b[i].get<std::string>());
    }
    // Bloom 512/h4 parity
    RadixBloomFilter bf;
    assert(RadixBloomFilter::init(bf, 512u, 4u));
    for (const auto& k : t1) bf.insert(k);
    assert(bf.bits_base64() == cases["openai_turn1"]["expected_bloom_512_h4"].get<std::string>());

    // 91K-equiv long prompt parity
    {
        const auto& lc = cases["long_91k_equiv"];
        const std::string unit = lc["system_unit"].get<std::string>();
        const size_t rep = lc["system_repeat"].get<size_t>();
        std::string sys_txt;
        sys_txt.reserve(unit.size() * rep);
        for (size_t i = 0; i < rep; ++i) sys_txt.append(unit);
        ojson req;
        req["model"] = "deepseek-auto";
        req["messages"] = ojson::array({
            ojson{{"role", "system"}, {"content", std::move(sys_txt)}},
            ojson{{"role", "user"}, {"content", lc["user_turn1"]}},
        });
        const auto lb = compute_canon_prefix_blocks_v2(req);
        assert(lb.size() == lc["expected_block_count"].get<size_t>());
        assert(lb.front().hex32() == lc["expected_head_block"].get<std::string>());
        assert(lb[lc["expected_mid_block_index"].get<size_t>()].hex32() ==
               lc["expected_mid_block"].get<std::string>());
        assert(lb.back().hex32() == lc["expected_tail_block"].get<std::string>());
    }

    // P1-12: Scientific-notation floats / -0.0 & ASCII-only ws / non-bool parallel_tool_calls parity
    for (const char* cname :
         {"p1_12_scientific_floats_and_neg_zero", "p1_12_ws_vtab_nbsp_and_nonbool_ptc"}) {
        const auto& c = cases[cname];
        const auto got = compute_canon_prefix_blocks_v2(c["request"]);
        const auto& exp = c["expected_blocks"];
        assert(got.size() == exp.size());
        for (size_t i = 0; i < got.size(); ++i) {
            assert(got[i].hex32() == exp[i].get<std::string>());
        }
    }

    // P1-12 direct JCS float & ASCII-only trim unit checks
    {
        assert(canon_v2_detail::canonicalize_json_v2(ojson(1e-6)) == "0.000001");
        assert(canon_v2_detail::canonicalize_json_v2(ojson(1e-5)) == "0.00001");
        assert(canon_v2_detail::canonicalize_json_v2(ojson(1e-7)) == "1e-7");
        assert(canon_v2_detail::canonicalize_json_v2(ojson(1e20)) == "100000000000000000000");
        assert(canon_v2_detail::canonicalize_json_v2(ojson(1e21)) == "1e+21");
        assert(canon_v2_detail::canonicalize_json_v2(ojson(-0.0)) == "0");
        assert(canon_v2_detail::canonicalize_json_v2(ojson(1.0)) == "1");
        assert(canon_v2_detail::canonicalize_json_v2(ojson(5e-324)) == "5e-324");
        assert(!canon_v2_detail::is_ascii_ws(static_cast<unsigned char>('\v')));
        assert(canon_v2_detail::is_ascii_ws(static_cast<unsigned char>('\f')));
        const auto s_plain = canon_v2_detail::media_salt_v2("img", "https://example.invalid/a.png");
        const auto s_vtab = canon_v2_detail::media_salt_v2("img", "\vhttps://example.invalid/a.png");
        assert(s_plain != s_vtab);
    }

    // P1-13: Large CJK (> 4,500 canon blocks) must NOT truncate at 4096; > 16384 downsamples preserving tail-32 + head
    {
        static_assert(kMaxCanonBindingsPerReq == 16384u);
        const auto& cc = cases["p1_13_cjk_over_4096_blocks"];
        const std::string unit = cc["system_unit"].get<std::string>();
        const size_t rep = cc["system_repeat"].get<size_t>();
        std::string sys_txt;
        sys_txt.reserve(unit.size() * rep);
        for (size_t i = 0; i < rep; ++i) sys_txt.append(unit);
        ojson req;
        req["model"] = "deepseek-auto";
        req["messages"] = ojson::array({
            ojson{{"role", "system"}, {"content", std::move(sys_txt)}},
            ojson{{"role", "user"}, {"content", cc["user_turn1"]}},
        });
        const auto bindings = compute_canon_prefix_bindings_v2(req, 500000u, 256u, nullptr);
        assert(bindings.size() == cc["expected_block_count"].get<size_t>());
        assert(bindings.size() > 4500u);
        assert(bindings.front().key.hex32() == cc["expected_head_block"].get<std::string>());
        assert(bindings[4095].key.hex32() == cc["expected_block_4095"].get<std::string>());
        assert(bindings[4096].key.hex32() == cc["expected_block_4096"].get<std::string>());
        assert(bindings.back().key.hex32() == cc["expected_tail_block"].get<std::string>());

        // Synthetic extreme >16384 downsampling check (both at small custom cap=64 and full 16384)
        std::vector<CanonPrefixBinding> huge(20000u);
        for (size_t i = 0; i < huge.size(); ++i) {
            huge[i] = CanonPrefixBinding{PrefixHash128{uint64_t(i + 1u), 0xabcdu}, uint32_t(i / 4u)};
        }
        const auto ds16k = downsample_canon_bindings_preserve_tail(huge, kMaxCanonBindingsPerReq);
        assert(ds16k.size() == kMaxCanonBindingsPerReq);
        assert(ds16k[0].key == huge[0].key);
        assert(ds16k[1].key == huge[1].key);
        for (size_t t = 0; t < kCanonTailPreserveBindings; ++t) {
            assert(ds16k[ds16k.size() - kCanonTailPreserveBindings + t].key ==
                   huge[huge.size() - kCanonTailPreserveBindings + t].key);
        }
        // Verify strictly monotonic order (no duplicates or inversions)
        for (size_t i = 1; i < ds16k.size(); ++i) {
            assert(ds16k[i].key.h1 > ds16k[i - 1].key.h1);
        }
    }

    // P1-12: kMaxCanonKeysPerSlot == 16u retains 16 distinct keys on 1 physical KV slot without eviction
    {
        static_assert(kMaxCanonKeysPerSlot == 16u);
        PrefixKvLayout lay = PrefixKvLayout::make(true, true, false, true, false);
        PrefixRadixDir dir;
        dir.init(lay, 2ull * lay.block_bytes + 4ull * lay.ckpt_bytes(256, false), 2, 4, nullptr, nullptr);
        const auto p_shared = make_prompt(1, 7777);
        for (uint64_t k = 0; k < 16u; ++k) {
            const std::vector<CanonKeyEntry> cb = {{PrefixHash128{0x9000ull + k, 0x1234ull}, 0u}};
            auto pl = dir.prepare_save(p_shared.data(), int(p_shared.size()), 0, false);
            if (pl.should_save) dir.commit_save(pl, p_shared.data(), &cb);
            else {
                // Physical block already resident; bind additional canon key via lookup/re-save path
                auto pl2 = dir.prepare_save(p_shared.data(), int(p_shared.size()), 0, true);
                if (pl2.should_save) dir.commit_save(pl2, p_shared.data(), &cb);
            }
        }
        // Direct attach of all 16 canon keys on slot 0 in one commit must retain all 16
        PrefixRadixDir dir16;
        dir16.init(lay, 2ull * lay.block_bytes + 4ull * lay.ckpt_bytes(256, false), 2, 4, nullptr, nullptr);
        std::vector<CanonKeyEntry> cb16;
        for (uint64_t k = 0; k < 16u; ++k) cb16.push_back({PrefixHash128{0xA000ull + k, 0x5678ull}, 0u});
        auto pl16 = dir16.prepare_save(p_shared.data(), int(p_shared.size()), 0, false);
        assert(pl16.should_save);
        dir16.commit_save(pl16, p_shared.data(), &cb16);
        RadixDigestSnapshot snap16;
        dir16.export_radix_digest_canon("", snap16);
        assert(snap16.total_cached_blocks == 16u);
    }

    // CanonDigestSidecar reverse-map eviction + TSan concurrent stress
    {
        PrefixKvLayout lay = PrefixKvLayout::make(true, true, false, true, false);
        PrefixRadixDir dir;
        dir.init(lay, 2ull * lay.block_bytes + 4ull * lay.ckpt_bytes(512, false), 2, 4, nullptr, nullptr);
        const auto p_a = make_prompt(2, 1001);
        const auto p_b = make_prompt(2, 2002);
        const std::vector<CanonKeyEntry> cb_a = {{t1[0], 0u}, {t1[1], 1u}};
        const std::vector<CanonKeyEntry> cb_b = {{mm_d[0], 0u}, {mm_d[1], 1u}};

        auto pa = dir.prepare_save(p_a.data(), int(p_a.size()), 0, false);
        assert(pa.should_save);
        dir.commit_save(pa, p_a.data(), &cb_a);

        RadixDigestSnapshot snap1;
        dir.export_radix_digest_canon("", snap1);
        assert(snap1.schema_version == kRadixDigestSchemaVersionV2);
        assert(snap1.hash_scheme == kHashSchemeUtf8CanonV2);
        assert(snap1.canon_spec_version == kCanonSpecVersionV2);
        assert(snap1.total_cached_blocks == 2u);
        assert(snap1.has_bloom && snap1.bloom.contains(t1[0]) && snap1.bloom.contains(t1[1]));

        // Saving p_b with max_blocks=2 evicts p_a -> ZERO stale t1 keys may remain!
        auto pb = dir.prepare_save(p_b.data(), int(p_b.size()), 0, false);
        assert(pb.should_save);
        dir.commit_save(pb, p_b.data(), &cb_b);

        RadixDigestSnapshot snap2;
        dir.export_radix_digest_canon("", snap2);
        assert(snap2.total_cached_blocks == 2u);
        std::set<std::string> h2;
        for (const auto& k : snap2.prefix_hashes) h2.insert(k.hex32());
        assert(h2.count(t1[0].hex32()) == 0u && h2.count(t1[1].hex32()) == 0u);
        assert(h2.count(mm_d[0].hex32()) == 1u && h2.count(mm_d[1].hex32()) == 1u);

        // Concurrent insert/evict/export TSan stress
        std::atomic<bool> stop{false};
        std::vector<std::thread> readers;
        for (int ri = 0; ri < 2; ++ri) {
            readers.emplace_back([&, ri]() {
                RadixDigestSnapshot rs;
                while (!stop.load(std::memory_order_relaxed)) {
                    dir.export_radix_digest_canon(ri == 0 ? "" : "tenant-alpha", rs);
                    assert(rs.total_cached_blocks <= 16u);
                }
            });
        }
        for (int it = 0; it < 200; ++it) {
            auto pt = make_prompt(2, 3000 + it);
            const std::vector<CanonKeyEntry> cbt = {
                {PrefixHash128{uint64_t(it + 1), 0x1111ull}, 0u},
                {PrefixHash128{uint64_t(it + 1), 0x2222ull}, 1u},
            };
            auto pl = dir.prepare_save(pt.data(), int(pt.size()), 0, false);
            if (pl.should_save) dir.commit_save(pl, pt.data(), &cbt);
        }
        stop.store(true, std::memory_order_relaxed);
        for (auto& th : readers) th.join();
    }
    std::cout << "[PASS] 2b. CanonPrefixHash v2 oracle fixture parity + reverse-map eviction + TSan stress\n";
}

void run_http_server_test(bool dump_json) {
    const std::string tok_path = write_mock_tekken();
    Tokenizer tok(tok_path);
    DummyChatCodec codec;

    int last_port = 0;

    // Case A: bare ServingBackend (not ServingEngine) -> 404 Not Found
    {
        httplib::Server svr;
        const int port = svr.bind_to_any_port("127.0.0.1");
        assert(port > 0);
        FrontendConfig fcfg;
        fcfg.served_name = "bare";
        fcfg.listen_port = port;
        BareServingBackend bare(tok, codec, fcfg);
        register_frontend_routes(svr, bare);
        std::thread th([&]() { svr.listen_after_bind(); });
        while (!svr.is_running()) std::this_thread::sleep_for(std::chrono::milliseconds(5));

        httplib::Client cli("127.0.0.1", port);
        auto res = cli.Get("/v1/radix_digest");
        assert(res && res->status == 404);
        svr.stop();
        th.join();
    }

    // Case B/C/D: real ServingEngine with PrefixRadixDir + api_key configured (secret leak check)
    {
        PrefixKvLayout lay = PrefixKvLayout::make(true, true, false, true, false);
        lay.model_fingerprint = PrefixHash128{0x9f86d081884c7d65ull, 0x9a2feaa0c55ad015ull};
        PrefixRadixDir dir;
        dir.init(lay, 8ull * lay.block_bytes + 4ull * lay.ckpt_bytes(512, false), 16, 8, nullptr, nullptr);

        httplib::Server svr;
        const int port = svr.bind_to_any_port("127.0.0.1");
        assert(port > 0);
        last_port = port;

        MinimalModelBackend mb;
        ServingEngineConfig cfg;
        cfg.frontend.served_name = "mock-model";
        cfg.frontend.api_key = "SUPER_SECRET_KEY_NEVER_LEAK_123456";
        cfg.frontend.listen_port = port;
        cfg.max_slots = 4;
        cfg.kv_cap = 2048;
        cfg.cluster.radix_dir = &dir;
        ServingEngine eng(mb, tok, codec, nullptr, nullptr, cfg);

        register_frontend_routes(svr, eng);
        std::thread th([&]() { svr.listen_after_bind(); });
        while (!svr.is_running()) std::this_thread::sleep_for(std::chrono::milliseconds(5));

        httplib::Client cli("127.0.0.1", port);

        // Empty cache -> 200 OK (v2 default utf8_canon_sha256_b256_v2), single ETag header, 304 on match
        auto r0 = cli.Get("/v1/radix_digest");
        assert(r0 && r0->status == 200);
        assert(r0->headers.count("ETag") == 1u);
        assert(r0->get_header_value("ETag") == "\"utf8_canon_sha256_b256_v2-0\"");
        assert(r0->get_header_value("X-G2M-Hash-Scheme") == "utf8_canon_sha256_b256_v2");
        assert(r0->get_header_value("Vary") == "X-G2M-Tenant");
        auto j0 = ojson::parse(r0->body);
        assert(j0["schema_version"] == 2);
        assert(j0["hash_scheme"] == "utf8_canon_sha256_b256_v2");
        assert(j0["canon_spec_version"] == 2);
        assert(j0["block_tokens"] == 256);
        assert(j0["epoch"] == 0);
        assert(j0["total_cached_blocks"] == 0);
        assert(j0["prefix_hashes"].is_array() && j0["prefix_hashes"].empty());
        assert(r0->body.find("SUPER_SECRET_KEY_NEVER_LEAK_123456") == std::string::npos);

        auto r304 = cli.Get("/v1/radix_digest", httplib::Headers{{"If-None-Match", "\"utf8_canon_sha256_b256_v2-0\""}});
        assert(r304 && r304->status == 304);
        assert(r304->headers.count("ETag") == 1u);
        auto r200_miss = cli.Get("/v1/radix_digest", httplib::Headers{{"If-None-Match", "\"utf8_canon_sha256_b256_v2-999\""}});
        assert(r200_miss && r200_miss->status == 200);
        assert(r200_miss->headers.count("ETag") == 1u);

        // Save 2 blocks -> test explicit ?hash_scheme=token_splitmix64_b256_v1 compatibility & ETag==1
        const auto p1 = make_prompt(2, 42);
        save_prefix_only(dir, p1);
        auto r1 = cli.Get("/v1/radix_digest?hash_scheme=token_splitmix64_b256_v1");
        assert(r1 && r1->status == 200);
        assert(r1->headers.count("ETag") == 1u);
        const std::string etag1 = r1->get_header_value("ETag");
        assert(etag1 == "\"token_splitmix64_b256_v1-2\"");
        assert(r1->get_header_value("X-G2M-Hash-Scheme") == "token_splitmix64_b256_v1");
        auto j1 = ojson::parse(r1->body);
        assert(j1["schema_version"] == 2);
        assert(j1["hash_scheme"] == "token_splitmix64_b256_v1");
        assert(j1["block_tokens"] == 256);
        assert(j1["epoch"] == 2);
        assert(j1["total_cached_blocks"] == 2);
        assert(j1["prefix_hashes"].size() == 2);
        for (const auto& h : j1["prefix_hashes"]) assert(is_lower_hex32(h.get<std::string>()));
        assert(j1["bloom_filter"]["hash_alg"] == "sha256_double_hash");
        assert(j1["bloom_filter"]["num_bits"].get<size_t>() <= kRadixBloomMaxBits);
        assert(j1["bloom_filter"]["num_hashes"].get<uint32_t>() >= 1u);
        assert(j1["bloom_filter"]["num_hashes"].get<uint32_t>() <= kRadixBloomMaxHashes);
        assert(j1["kv_pool_utilization"].get<double>() >= 0.0 && j1["kv_pool_utilization"].get<double>() <= 1.0);
        assert(std::fabs(j1["kv_pool_utilization"].get<double>() - 0.42) < 1e-6);
        assert(j1["model_fingerprint"] == "9f86d081884c7d659a2feaa0c55ad015");
        assert(r1->body.find("SUPER_SECRET_KEY_NEVER_LEAK_123456") == std::string::npos);
        assert(!j1.contains("tokens") && !j1.contains("prompt") && !j1.contains("messages"));

        auto rw304 = cli.Get("/v1/radix_digest?hash_scheme=token_splitmix64_b256_v1",
                             httplib::Headers{{"If-None-Match", "W/\"token_splitmix64_b256_v1-2\""}});
        assert(rw304 && rw304->status == 304);
        assert(rw304->headers.count("ETag") == 1u);

        // Unknown hash_scheme fails closed with 400
        assert(cli.Get("/v1/radix_digest?hash_scheme=bogus_v99")->status == 400);

        // W4.8 Fail-Closed Tenant Isolation over HTTP (both v1 query & v2 default)
        auto ra = cli.Get("/v1/radix_digest?hash_scheme=token_splitmix64_b256_v1",
                          httplib::Headers{{"X-G2M-Tenant", "tenant-alpha"}});
        auto rb = cli.Get("/v1/radix_digest?hash_scheme=token_splitmix64_b256_v1",
                          httplib::Headers{{"X-G2M-Tenant", "tenant-beta"}});
        assert(ra && ra->status == 200 && rb && rb->status == 200);
        auto ja = ojson::parse(ra->body);
        auto jb = ojson::parse(rb->body);
        std::set<std::string> sg, sa, sb;
        for (const auto& h : j1["prefix_hashes"]) sg.insert(h.get<std::string>());
        for (const auto& h : ja["prefix_hashes"]) sa.insert(h.get<std::string>());
        for (const auto& h : jb["prefix_hashes"]) sb.insert(h.get<std::string>());
        for (const auto& x : sa) {
            assert(sg.count(x) == 0);
            assert(sb.count(x) == 0);
        }
        assert(ja["bloom_filter"]["bits_base64"] != jb["bloom_filter"]["bits_base64"]);
        assert(ja["bloom_filter"]["bits_base64"] != j1["bloom_filter"]["bits_base64"]);

        // Invalid X-G2M-Tenant fails closed with 400 Bad Request
        assert(cli.Get("/v1/radix_digest", httplib::Headers{{"X-G2M-Tenant", ""}})->status == 400);
        assert(cli.Get("/v1/radix_digest", httplib::Headers{{"X-G2M-Tenant", "bad tenant!"}})->status == 400);
        assert(cli.Get("/v1/radix_digest", httplib::Headers{{"X-G2M-Tenant", std::string(129, 'z')}})->status == 400);

        if (dump_json) {
            std::cout << "RADIX_DIGEST_ORACLE_JSON=" << r1->body << "\n";
        }

        svr.stop();
        th.join();
        eng.shutdown();
    }

    std::remove(tok_path.c_str());
    std::cout << "[PASS] 3. Live HTTP GET /v1/radix_digest (ephemeral port " << last_port
              << "): 404/200/304/ETag/Bloom/tenant-isolation/400/zero-leak\n";
}

}  // namespace

void test_p1_14_seg_end_tokens_tools_and_multimodal() {
    // 1. Prove-RED vs Prove-GREEN on Audit Slice 2 P1-14 counterexample:
    //    10,000-token `tools` preamble (physical blocks 0..38) + 2,000-token user message (blocks 39..46).
    ojson big_tools = ojson::array();
    for (int i = 0; i < 64; ++i) {
        big_tools.push_back(ojson{
            {"type", "function"},
            {"function",
             {{"name", "tool_" + std::to_string(i)},
              {"description", std::string(150, 'T')},
              {"parameters", {{"type", "object"}, {"properties", {{"x", {{"type", "number"}}}}}}}}},
        });
    }
    std::string user_msg(8192, 'U');  // 8 canon chunks (~2,000 tokens)
    ojson req_tools;
    req_tools["model"] = "mock-model";
    req_tools["tools"] = big_tools;
    req_tools["messages"] = ojson::array({ojson{{"role", "user"}, {"content", user_msg}}});

    // RED baseline (old nullptr interpolation): binds message chunks onto tools blocks 5..35!
    const auto red_bindings = compute_canon_prefix_bindings_v2(req_tools, 12000u, 256u, nullptr);
    assert(red_bindings.size() >= 8u);
    assert(red_bindings[0].covering_block_idx < 20u);  // Proves old bug misbound onto tools block!

    // GREEN (explicit seg_start_tokens=[10000], seg_end_tokens=[12000]): ALL chunks bind >= block 39!
    const std::vector<size_t> starts = {10000u};
    const std::vector<size_t> ends = {12000u};
    const auto green_bindings = compute_canon_prefix_bindings_v2(
        req_tools, 12000u, 256u, &ends, 0u, kMaxCanonBindingsPerReq, &starts);
    assert(green_bindings.size() == red_bindings.size());
    for (const auto& cb : green_bindings) {
        assert(cb.covering_block_idx >= 39u && cb.covering_block_idx <= 46u);
    }

    // Verify ZERO ghost hits in PrefixRadixDir when only tools blocks (0..38) are cached!
    {
        PrefixKvLayout lay = PrefixKvLayout::make(true, true, false, true, false);
        PrefixRadixDir dir;
        dir.init(lay, 64ull * lay.block_bytes + 4ull * lay.ckpt_bytes(12000, false), 64, 4, nullptr, nullptr);
        const auto partial_tools_only = make_prompt(20, 4242);  // only 20 blocks (5120 tokens) of tools saved
        auto pl_red = dir.prepare_save(partial_tools_only.data(), int(partial_tools_only.size()), 0, false);
        assert(pl_red.should_save);
        dir.commit_save(pl_red, partial_tools_only.data(), &red_bindings);
        RadixDigestSnapshot snap_red;
        dir.export_radix_digest_canon("", snap_red);
        assert(snap_red.total_cached_blocks > 0u);  // RED proved: ghost message keys leaked on partial tools!

        PrefixRadixDir dir_green;
        dir_green.init(lay, 64ull * lay.block_bytes + 4ull * lay.ckpt_bytes(12000, false), 64, 4, nullptr, nullptr);
        auto pl_g = dir_green.prepare_save(partial_tools_only.data(), int(partial_tools_only.size()), 0, false);
        assert(pl_g.should_save);
        dir_green.commit_save(pl_g, partial_tools_only.data(), &green_bindings);
        RadixDigestSnapshot snap_green;
        dir_green.export_radix_digest_canon("", snap_green);
        assert(snap_green.total_cached_blocks == 0u);  // GREEN proved: 0 ghost message keys!
    }

    // 2. Reverse multimodal case: 2,000-tok text msg (blocks 0..7) + 4,096-tok 4-image msg (blocks 8..23).
    //    Evicting trailing image blocks 8..23 MUST keep early text canon keys alive on blocks 0..7!
    {
        ojson mm_req;
        mm_req["model"] = "mock-model";
        mm_req["messages"] = ojson::array({
            ojson{{"role", "user"}, {"content", std::string(4096, 'A')}},
            ojson{{"role", "user"},
                  {"content",
                   ojson::array({
                       {{"type", "image_url"}, {"image_url", {{"url", "https://example.invalid/1.png"}}}},
                       {{"type", "image_url"}, {"image_url", {{"url", "https://example.invalid/2.png"}}}},
                       {{"type", "image_url"}, {"image_url", {{"url", "https://example.invalid/3.png"}}}},
                       {{"type", "image_url"}, {"image_url", {{"url", "https://example.invalid/4.png"}}}},
                   })}},
        });
        const auto red_mm = compute_canon_prefix_bindings_v2(mm_req, 6096u, 256u, nullptr);
        // Old interpolation stretches msg0 across all 6096 tokens -> misbinds msg0 onto image blocks >= 8!
        bool red_leaked_into_img = false;
        for (size_t i = 0; i + 1 < red_mm.size(); ++i) {
            if (red_mm[i].covering_block_idx >= 8u) red_leaked_into_img = true;
        }
        assert(red_leaked_into_img);

        const std::vector<size_t> mm_starts = {0u, 2000u};
        const std::vector<size_t> mm_ends = {2000u, 6096u};
        const auto green_mm = compute_canon_prefix_bindings_v2(
            mm_req, 6096u, 256u, &mm_ends, 0u, kMaxCanonBindingsPerReq, &mm_starts);
        assert(green_mm.size() == red_mm.size());
        for (size_t i = 0; i + 1 < green_mm.size(); ++i) {
            assert(green_mm[i].covering_block_idx <= 7u);
        }
        assert(green_mm.back().covering_block_idx == 23u);
    }

    // 3. End-to-end live HTTP POST /v1/chat/completions through real Dsv41ChatCodec anchors!
    {
        class Dsv41AnchorCodec final : public ChatCodec {
        public:
            std::string format_chat(const ojson& m, const ojson* t, const ojson* rf, const Tokenizer&,
                                    bool et, int re, const std::string& tc, const std::string& fn,
                                    bool pt) const override {
                dsv41_codec::ChatEncodeOptions opt;
                opt.enable_thinking = et;
                opt.reasoning_effort = re;
                opt.tool_choice_mode = tc;
                opt.forced_tool_name = fn;
                opt.parallel_tool_calls = pt;
                opt.add_bos = false;
                opt.has_ds_sys = false;
                opt.has_ds_user = false;
                opt.has_think = false;
                return dsv41_codec::encode_dsv41_chat(m, t, rf, opt);
            }
            FrontendVlEncodedChat format_chat_vl(const ojson& m, const ojson* t, const ojson* rf,
                                                 const Tokenizer&, bool et, int re,
                                                 const std::string& tc, const std::string& fn,
                                                 bool pt) const override {
                dsv41_codec::ChatEncodeOptions opt;
                opt.enable_thinking = et;
                opt.reasoning_effort = re;
                opt.tool_choice_mode = tc;
                opt.forced_tool_name = fn;
                opt.parallel_tool_calls = pt;
                opt.add_bos = false;
                opt.has_ds_sys = false;
                opt.has_ds_user = false;
                opt.has_think = false;
                auto src = dsv41_codec::encode_dsv41_chat_vl(m, t, rf, opt);
                FrontendVlEncodedChat dst;
                dst.text_parts = std::move(src.text_parts);
                dst.error = std::move(src.error);
                for (const auto& a : src.msg_start_anchors) {
                    dst.msg_start_anchors.push_back(FrontendVlMsgAnchor{a.part_idx, a.byte_off});
                }
                for (const auto& a : src.msg_end_anchors) {
                    dst.msg_end_anchors.push_back(FrontendVlMsgAnchor{a.part_idx, a.byte_off});
                }
                return dst;
            }
            bool messages_have_tool_history(const ojson& m) const override {
                return dsv41_codec::messages_have_tool_history(m);
            }
            bool has_calls_close_marker(std::string_view) const override { return false; }
            int32_t image_token_id() const noexcept override { return 10; }
            std::string_view think_end_marker() const noexcept override { return "</think>"; }
            int32_t think_end_token_id() const noexcept override { return kThinkCloseId; }
            ParsedChatCompletion parse_completion(std::string_view, bool, bool, uint64_t, size_t) const override {
                return {};
            }
            std::unique_ptr<ChatStreamParser> make_stream_parser(bool, bool, uint64_t, ChatStreamCallbacks,
                                                                 size_t) const override {
                return std::make_unique<DummyStreamParser>();
            }
        };

        class CapturingBackend final : public ServingBackend {
        public:
            CapturingBackend(const Tokenizer& t, const ChatCodec& c, FrontendConfig cfg)
                : tok_(t), codec_(c), cfg_(std::move(cfg)) {}
            const Tokenizer& tokenizer() const override { return tok_; }
            const ChatCodec& chat_codec() const override { return codec_; }
            const FrontendConfig& config() const override { return cfg_; }
            std::shared_ptr<VisionSidecarClient> vision_client() const override { return nullptr; }
            FlightRecorder* flight_recorder() override { return nullptr; }
            FrontendCounters& counters() override { return counters_; }
            const GuidedVocabIndex* guided_vocab() const override { return nullptr; }
            bool is_draining() const override { return false; }
            bool supports_prompt_logprobs() const override { return false; }
            bool submit_request(std::shared_ptr<FrontendRequest> req, std::string&, int&) override {
                captured_prompt_len = req->prompt_ids.size();
                if (req->canon_prefix_bindings) captured_bindings = *req->canon_prefix_bindings;
                req->push_error(500, "captured_for_test");
                return true;
            }
            void populate_health(ojson& j) const override { j["status"] = "ok"; }
            void append_prometheus_metrics(std::string&) const override {}
            size_t captured_prompt_len = 0;
            std::vector<CanonKeyEntry> captured_bindings;
        private:
            const Tokenizer& tok_;
            const ChatCodec& codec_;
            FrontendConfig cfg_;
            FrontendCounters counters_{};
        };

        const std::string tok_path = write_mock_tekken();
        Tokenizer tok(tok_path);
        Dsv41AnchorCodec dsv_codec;
        httplib::Server svr;
        const int port = svr.bind_to_any_port("127.0.0.1");
        assert(port > 0);
        FrontendConfig fcfg;
        fcfg.served_name = "mock-model";
        fcfg.listen_port = port;
        fcfg.max_seq_len = 65536;
        CapturingBackend cap(tok, dsv_codec, fcfg);
        register_frontend_routes(svr, cap);
        std::thread th([&]() { svr.listen_after_bind(); });
        while (!svr.is_running()) std::this_thread::sleep_for(std::chrono::milliseconds(5));

        httplib::Client cli("127.0.0.1", port);
        ojson live_req = req_tools;
        live_req["max_tokens"] = 4;
        live_req["stream"] = false;
        auto r = cli.Post("/v1/chat/completions", live_req.dump(), "application/json");
        assert(r != nullptr);
        svr.stop();
        th.join();
        std::remove(tok_path.c_str());

        // Under byte-level mock tekken, 64 tools (~16KB) > 10,000 tokens -> > 40 physical blocks!
        assert(cap.captured_prompt_len > 15000u);
        assert(cap.captured_bindings.size() >= 8u);
        // Every user message canon binding MUST start AFTER the ~16K-token tools preamble (>= block 40)!
        for (const auto& cb : cap.captured_bindings) {
            assert(cb.covering_block_idx >= 40u);
        }
    }

    // 4. Regression guard for P1-14 multi-turn special tokens (`parse_special=true` on slices k>=2):
    //    With real DSV4.1 special tags (<|User|>/<|Assistant|>/<|end_of_sentence|>/<think>/</think>),
    //    40 short multi-turn messages after a ~16K-token tools preamble MUST NOT skew tools end
    //    backwards into physical tools blocks (would fail if slices k>=2 passed parse_special=false!).
    {
        class Dsv41SpecialAnchorCodec final : public ChatCodec {
        public:
            std::string format_chat(const ojson& m, const ojson* t, const ojson* rf, const Tokenizer&,
                                    bool et, int re, const std::string& tc, const std::string& fn,
                                    bool pt) const override {
                dsv41_codec::ChatEncodeOptions opt;
                opt.enable_thinking = et;
                opt.reasoning_effort = re;
                opt.tool_choice_mode = tc;
                opt.forced_tool_name = fn;
                opt.parallel_tool_calls = pt;
                opt.add_bos = true;
                opt.has_ds_sys = false;
                opt.has_ds_user = true;
                opt.has_think = true;
                return dsv41_codec::encode_dsv41_chat(m, t, rf, opt);
            }
            FrontendVlEncodedChat format_chat_vl(const ojson& m, const ojson* t, const ojson* rf,
                                                 const Tokenizer&, bool et, int re,
                                                 const std::string& tc, const std::string& fn,
                                                 bool pt) const override {
                dsv41_codec::ChatEncodeOptions opt;
                opt.enable_thinking = et;
                opt.reasoning_effort = re;
                opt.tool_choice_mode = tc;
                opt.forced_tool_name = fn;
                opt.parallel_tool_calls = pt;
                opt.add_bos = true;
                opt.has_ds_sys = false;
                opt.has_ds_user = true;
                opt.has_think = true;
                auto src = dsv41_codec::encode_dsv41_chat_vl(m, t, rf, opt);
                FrontendVlEncodedChat dst;
                dst.text_parts = std::move(src.text_parts);
                dst.error = std::move(src.error);
                for (const auto& a : src.msg_start_anchors) {
                    dst.msg_start_anchors.push_back(FrontendVlMsgAnchor{a.part_idx, a.byte_off});
                }
                for (const auto& a : src.msg_end_anchors) {
                    dst.msg_end_anchors.push_back(FrontendVlMsgAnchor{a.part_idx, a.byte_off});
                }
                return dst;
            }
            bool messages_have_tool_history(const ojson& m) const override {
                return dsv41_codec::messages_have_tool_history(m);
            }
            bool has_calls_close_marker(std::string_view) const override { return false; }
            int32_t image_token_id() const noexcept override { return 10; }
            std::string_view think_end_marker() const noexcept override { return "</think>"; }
            int32_t think_end_token_id() const noexcept override { return kThinkCloseId; }
            ParsedChatCompletion parse_completion(std::string_view, bool, bool, uint64_t, size_t) const override {
                return {};
            }
            std::unique_ptr<ChatStreamParser> make_stream_parser(bool, bool, uint64_t, ChatStreamCallbacks,
                                                                 size_t) const override {
                return std::make_unique<DummyStreamParser>();
            }
        };

        class CapturingBackend2 final : public ServingBackend {
        public:
            CapturingBackend2(const Tokenizer& t, const ChatCodec& c, FrontendConfig cfg)
                : tok_(t), codec_(c), cfg_(std::move(cfg)) {}
            const Tokenizer& tokenizer() const override { return tok_; }
            const ChatCodec& chat_codec() const override { return codec_; }
            const FrontendConfig& config() const override { return cfg_; }
            std::shared_ptr<VisionSidecarClient> vision_client() const override { return nullptr; }
            FlightRecorder* flight_recorder() override { return nullptr; }
            FrontendCounters& counters() override { return counters_; }
            const GuidedVocabIndex* guided_vocab() const override { return nullptr; }
            bool is_draining() const override { return false; }
            bool supports_prompt_logprobs() const override { return false; }
            bool submit_request(std::shared_ptr<FrontendRequest> req, std::string&, int&) override {
                captured_prompt_len = req->prompt_ids.size();
                if (req->canon_prefix_bindings) captured_bindings = *req->canon_prefix_bindings;
                req->push_error(500, "captured_for_test");
                return true;
            }
            void populate_health(ojson& j) const override { j["status"] = "ok"; }
            void append_prometheus_metrics(std::string&) const override {}
            size_t captured_prompt_len = 0;
            std::vector<CanonKeyEntry> captured_bindings;
        private:
            const Tokenizer& tok_;
            const ChatCodec& codec_;
            FrontendConfig cfg_;
            FrontendCounters counters_{};
        };

        const std::string tok_path = write_mock_tekken();
        Tokenizer tok(tok_path);
        Dsv41SpecialAnchorCodec dsv_codec;
        ojson mt_msgs = ojson::array();
        for (int turn = 0; turn < 40; ++turn) {
            mt_msgs.push_back(ojson{{"role", "user"}, {"content", "q" + std::to_string(turn)}});
            mt_msgs.push_back(ojson{
                {"role", "assistant"},
                {"reasoning_content", "r" + std::to_string(turn)},
                {"content", "a" + std::to_string(turn)},
            });
        }
        mt_msgs.push_back(ojson{{"role", "user"}, {"content", "final"}});

        // Compute true exact tools preamble token count using the same tokenizer & codec
        auto enc_exact = dsv_codec.format_chat_vl(mt_msgs, &big_tools, nullptr, tok, true, 0, "auto", "", true);
        assert(!enc_exact.text_parts.empty() && !enc_exact.msg_start_anchors.empty());
        const size_t true_tools_toks =
            tok.encode(enc_exact.text_parts[0].substr(0u, enc_exact.msg_start_anchors[0].byte_off), true).size();
        const uint32_t true_tools_end_blk = uint32_t((true_tools_toks - 1u) / 256u);
        assert(true_tools_end_blk >= 55u);

        httplib::Server svr;
        const int port = svr.bind_to_any_port("127.0.0.1");
        assert(port > 0);
        FrontendConfig fcfg;
        fcfg.served_name = "mock-model";
        fcfg.listen_port = port;
        fcfg.max_seq_len = 65536;
        CapturingBackend2 cap(tok, dsv_codec, fcfg);
        register_frontend_routes(svr, cap);
        std::thread th([&]() { svr.listen_after_bind(); });
        while (!svr.is_running()) std::this_thread::sleep_for(std::chrono::milliseconds(5));

        ojson mt_req;
        mt_req["model"] = "mock-model";
        mt_req["tools"] = big_tools;
        mt_req["messages"] = mt_msgs;
        mt_req["enable_thinking"] = true;
        mt_req["max_tokens"] = 4;
        mt_req["stream"] = false;
        httplib::Client cli("127.0.0.1", port);
        auto r = cli.Post("/v1/chat/completions", mt_req.dump(), "application/json");
        assert(r != nullptr);
        svr.stop();
        th.join();
        std::remove(tok_path.c_str());

        assert(cap.captured_bindings.size() >= 81u);
        // Under old `parse_special=(k==1u)` bug, 40 turns of unparsed special tags pulled msg[0]
        // ~10 KV blocks BACKWARDS into the tools preamble (< true_tools_end_blk - 5).
        // With `parse_special=true`, msg[0] MUST anchor strictly at/after true_tools_end_blk!
        assert(cap.captured_bindings[0].covering_block_idx >= true_tools_end_blk);
    }
    std::cout << "[PASS] 2c. P1-14 exact seg_start/seg_end token anchoring (10K tools + multimodal + live HTTP route)\n";
}

int main(int argc, char** argv) {
    bool dump_json = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--dump-json") == 0) dump_json = true;
    }
    test_cross_language_oracle_vectors();
    test_radix_dir_lifecycle_cap_and_concurrency();
    test_canon_v2_oracle_fixture_and_eviction();
    test_p1_14_seg_end_tokens_tools_and_multimodal();
    run_http_server_test(dump_json);
    std::cout << "[PASS] test_radix_digest ALL CHECKS GREEN\n";
    return 0;
}
