// Stage M0 Verification: Tekken v15 Tokenizer + G2EW0001 WeightPack & TensorSliceSpec (TP=1/2/4).
// Usage:
//   test_tekken_and_m5_pack                              (self-contained synthetic checks)
//   test_tekken_and_m5_pack <tekken.json> [m5.g2w]       (real NemoChonk checks)
//   test_tekken_and_m5_pack --dump-ids <tekken.json>     (print JSON token IDs for Python parity check)
//   test_tekken_and_m5_pack --deepseek <tokenizer.json>  (DeepSeek-V4.1 round-trip + 32K/64K/128K stress)

#ifdef NDEBUG
#undef NDEBUG
#endif
#include "g2m/mistral_chat_codec.hpp"
#include "g2m/pyjson.hpp"
#include "g2m/tokenizer.hpp"
#include "g2m/weights.hpp"

#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace g2m;

namespace {

std::vector<std::string> parity_strings() {
    return {
        "Hello, world!",
        "The capital of France is",
        "12345",
        "123456",
        "1234567890",
        "1 12 123 1234 12345 1234567",
        "don't can't I'm we're you'll she'd it's",
        "http://example.com/a/b/c//d\nnext",
        "a/b/c/d!//\r\n  indented   word",
        "int main() { return 0; }\n",
        "你好世界！人工智能在Gaudi2上运行。",
        "日本語と한국어とFrançais café naïve résumé",
        "Emoji test: 🚀🔥💡🤖🎉",
        "   leading and trailing spaces   ",
        "\n\n\r\n  \n  hello\t\tworld  ",
        "foo_bar-baz.qux:1234/path?a=1&b=2",
        "UPPER lower CamelCase HTTPServer XMLParser",
        "<s>[INST]Hello[/INST]</s>",
        "[THINK]Let's compute 12345 + 67890.[/THINK]80235",
        "[TOOL_CALLS]get_weather[CALL_ID]call_1[ARGS]{\"city\":\"Paris\"}",
        "[SYSTEM_PROMPT]You are helpful.[/SYSTEM_PROMPT][INST]Hi[/INST]",
        "[AVAILABLE_TOOLS][{\"name\":\"fn\"}][/AVAILABLE_TOOLS]",
        "[TOOL_RESULTS]{\"ok\":true}[/TOOL_RESULTS]",
        "!!!???...---///\n",
        "pi = 3.14159265358979323846",
        "mixed123ABC4567def89012GHI",
    };
}

void write_synthetic_tekken(const std::string& path) {
    static const char kB64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    auto b64 = [](const std::string& s) {
        std::string out;
        int val = 0, valb = -6;
        for (unsigned char c : s) {
            val = (val << 8) + c;
            valb += 8;
            while (valb >= 0) {
                out.push_back(kB64[(val >> valb) & 0x3F]);
                valb -= 6;
            }
        }
        if (valb > -6) out.push_back(kB64[((val << 8) >> (valb + 8)) & 0x3F]);
        while (out.size() % 4) out.push_back('=');
        return out;
    };
    nlohmann::ordered_json j;
    j["config"] = {
        {"pattern", "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*|\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))|\\p{N}{1,2}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},
        {"default_vocab_size", 1260},
        {"default_num_special_tokens", 1000},
    };
    nlohmann::ordered_json vocab = nlohmann::ordered_json::array();
    for (int i = 0; i < 256; ++i) {
        std::string one(1, char(i));
        vocab.push_back({{"rank", i}, {"token_bytes", b64(one)}});
    }
    // Add right-aligned digit merges to verify v15 splitting ("12345" -> "12" + "345")
    vocab.push_back({{"rank", 256}, {"token_bytes", b64("12")}});
    vocab.push_back({{"rank", 257}, {"token_bytes", b64("34")}});
    vocab.push_back({{"rank", 258}, {"token_bytes", b64("345")}});
    vocab.push_back({{"rank", 259}, {"token_bytes", b64("123")}});
    j["vocab"] = std::move(vocab);
    j["special_tokens"] = nlohmann::ordered_json::array({
        {{"rank", 0}, {"token_str", "<unk>"}, {"is_control", true}},
        {{"rank", 1}, {"token_str", "<s>"}, {"is_control", true}},
        {{"rank", 2}, {"token_str", "</s>"}, {"is_control", true}},
        {{"rank", 3}, {"token_str", "[INST]"}, {"is_control", true}},
        {{"rank", 4}, {"token_str", "[/INST]"}, {"is_control", true}},
        {{"rank", 34}, {"token_str", "[THINK]"}, {"is_control", false}},
        {{"rank", 35}, {"token_str", "[/THINK]"}, {"is_control", false}},
    });
    std::FILE* f = std::fopen(path.c_str(), "wb");
    assert(f != nullptr);
    const std::string s = j.dump();
    assert(std::fwrite(s.data(), 1, s.size(), f) == s.size());
    std::fclose(f);
}

void write_synthetic_g2ew(const std::string& path) {
    constexpr uint64_t kDataStart = 4096;
    const std::vector<uint8_t> data(4096, 0x5Au);
    nlohmann::ordered_json hdr;
    hdr["format"] = "g2e-weights-1";
    hdr["version"] = 1;
    hdr["model_type"] = "synthetic_m5";
    hdr["data_start"] = kDataStart;
    hdr["data_bytes"] = 4096;
    hdr["tensors"]["B3.moe.w1.wq"] = {{"dtype", "u8"}, {"shape", {2, 4, 256}}, {"offset", 0}, {"bytes", 2048}};
    const std::string hs = hdr.dump();
    std::FILE* f = std::fopen(path.c_str(), "wb");
    assert(f != nullptr);
    const char magic[8] = {'G', '2', 'E', 'W', '0', '0', '0', '1'};
    const uint64_t hlen = uint64_t(hs.size());
    const size_t nw1 = std::fwrite(magic, 1, 8, f);
    const size_t nw2 = std::fwrite(&hlen, 1, 8, f);
    const size_t nw3 = std::fwrite(hs.data(), 1, hs.size(), f);
    const uint64_t pad = kDataStart - 16 - hlen;
    std::vector<uint8_t> z(pad, 0);
    const size_t nw4 = std::fwrite(z.data(), 1, z.size(), f);
    const size_t nw5 = std::fwrite(data.data(), 1, data.size(), f);
    (void)nw1; (void)nw2; (void)nw3; (void)nw4; (void)nw5;
    assert(nw1 == 8 && nw2 == 8 && nw3 == hs.size() && nw4 == z.size() && nw5 == data.size());
    std::fclose(f);
}

void write_synthetic_slice_g2w(const std::string& path) {
    constexpr uint64_t kDataStart = 4096;
    constexpr uint64_t kDataBytes = 1024;
    std::vector<uint8_t> data(kDataBytes);
    for (uint64_t i = 0; i < kDataBytes; ++i) data[i] = uint8_t((i * 131u + 7u) & 0xFFu);
    nlohmann::ordered_json hdr;
    hdr["format"] = "g2e-weights-1";
    hdr["version"] = 1;
    hdr["model_type"] = "synthetic_slice";
    hdr["data_start"] = kDataStart;
    hdr["data_bytes"] = kDataBytes;
    hdr["tensors"]["v1d"] = {{"dtype", "u8"}, {"shape", {24}}, {"offset", 0}, {"bytes", 24}};
    hdr["tensors"]["t3d_mid"] = {{"dtype", "u8"}, {"shape", {4, 8, 6}}, {"offset", 128}, {"bytes", 192}};
    hdr["tensors"]["t3d_inner"] = {{"dtype", "u8"}, {"shape", {4, 6, 8}}, {"offset", 384}, {"bytes", 192}};
    const std::string hs = hdr.dump();
    std::FILE* f = std::fopen(path.c_str(), "wb");
    assert(f != nullptr);
    const char magic[8] = {'G', '2', 'E', 'W', '0', '0', '0', '1'};
    const uint64_t hlen = uint64_t(hs.size());
    const size_t nw1 = std::fwrite(magic, 1, 8, f);
    const size_t nw2 = std::fwrite(&hlen, 1, 8, f);
    const size_t nw3 = std::fwrite(hs.data(), 1, hs.size(), f);
    const uint64_t pad = kDataStart - 16 - hlen;
    std::vector<uint8_t> z(pad, 0);
    const size_t nw4 = std::fwrite(z.data(), 1, z.size(), f);
    const size_t nw5 = std::fwrite(data.data(), 1, data.size(), f);
    (void)nw1; (void)nw2; (void)nw3; (void)nw4; (void)nw5;
    assert(nw1 == 8 && nw2 == 8 && nw3 == hs.size() && nw4 == z.size() && nw5 == data.size());
    std::fclose(f);
}

// GPT-2 byte-level BPE spelling (exact inverse of llama.cpp unicode_utf8_to_byte used by Tokenizer).
std::string byte_to_gpt2_utf8(uint8_t b) {
    auto direct = [](int c) {
        return (c >= 0x21 && c <= 0x7E) || (c >= 0xA1 && c <= 0xAC) || (c >= 0xAE && c <= 0xFF);
    };
    uint32_t cp = 0;
    if (direct(int(b))) {
        cp = uint32_t(b);
    } else {
        uint32_t n = 0;
        for (int c = 0; c < int(b); ++c) {
            if (!direct(c)) ++n;
        }
        cp = 256u + n;
    }
    std::string out;
    if (cp < 0x80u) {
        out.push_back(char(cp));
    } else if (cp < 0x800u) {
        out.push_back(char(0xC0u | (cp >> 6)));
        out.push_back(char(0x80u | (cp & 0x3Fu)));
    } else if (cp < 0x10000u) {
        out.push_back(char(0xE0u | (cp >> 12)));
        out.push_back(char(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(char(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(char(0xF0u | (cp >> 18)));
        out.push_back(char(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(char(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(char(0x80u | (cp & 0x3Fu)));
    }
    return out;
}

std::string utf8_encode_cpt(uint32_t cp) {
    std::string out;
    if (cp < 0x80u) {
        out.push_back(char(cp));
    } else if (cp < 0x800u) {
        out.push_back(char(0xC0u | (cp >> 6)));
        out.push_back(char(0x80u | (cp & 0x3Fu)));
    } else if (cp < 0x10000u) {
        out.push_back(char(0xE0u | (cp >> 12)));
        out.push_back(char(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(char(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(char(0xF0u | (cp >> 18)));
        out.push_back(char(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(char(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(char(0x80u | (cp & 0x3Fu)));
    }
    return out;
}

std::string repeat_str(const std::string& unit, size_t n) {
    std::string out;
    out.reserve(unit.size() * n);
    for (size_t i = 0; i < n; ++i) out += unit;
    return out;
}

// Synthetic DeepSeek-V4.1 BPE tokenizer.json carrying the 3 exact sequential Split pre-tokenizers.
// `custom_regex_only` writes a single un-accelerated "[a-z]+" Split regex (hits unicode_regex_split_stl()).
void write_synthetic_dsv41_tokenizer(const std::string& path, bool custom_regex_only) {
    nlohmann::ordered_json vocab = nlohmann::ordered_json::object();
    int32_t next_id = 0;
    for (int b = 0; b < 256; ++b) {
        vocab[byte_to_gpt2_utf8(uint8_t(b))] = next_id++;
    }
    const std::string sa = byte_to_gpt2_utf8(uint8_t('a'));
    // "aa" / "aaa" exist in vocab; no ["aa","aa"] merge so strict wave-order BPE must emit
    // "aaaa" -> ["aa","aa"] (never the naive greedy ["aaa","a"]).
    vocab[sa + sa] = next_id++;
    vocab[sa + sa + sa] = next_id++;
    // Boundary probe: spelled(0xA5)="\xC2\xA5" + spelled(0xE9)="\xC3\xA9" spans U+9FA5|U+9FA6
    // (E9 BE A5 | E9 BE A6), so the rank-2 merge fires ONLY if both codepoints share a pre-tokenizer word.
    const std::string s_a5 = byte_to_gpt2_utf8(0xA5);
    const std::string s_e9 = byte_to_gpt2_utf8(0xE9);
    vocab[s_a5 + s_e9] = next_id++;

    nlohmann::ordered_json merges = nlohmann::ordered_json::array();
    merges.push_back(nlohmann::ordered_json::array({"a", "a"}));    // rank 0
    merges.push_back(nlohmann::ordered_json::array({"aa", "a"}));   // rank 1
    merges.push_back(nlohmann::ordered_json::array({s_a5, s_e9}));  // rank 2 (CJK boundary probe)

    nlohmann::ordered_json j;
    j["model"] = {
        {"type", "BPE"},
        {"vocab", vocab},
        {"merges", merges},
        {"ignore_merges", false},
    };
    j["added_tokens"] = nlohmann::ordered_json::array();

    auto make_split = [](const std::string& regex) {
        nlohmann::ordered_json p = nlohmann::ordered_json::object();
        p["type"] = "Split";
        p["pattern"] = nlohmann::ordered_json::object();
        p["pattern"]["Regex"] = regex;
        p["behavior"] = "Isolated";
        return p;
    };
    // Exact DeepSeek-V4.1 3-stage sequential Split pre-tokenizers.
    const std::string kRegexNum = "\\p{N}{1,3}";
    const std::string kRegexCjk =
        "\x5B\xE4\xB8\x80-\xE9\xBE\xA5\xE3\x81\x80-\xE3\x82\x9F\xE3\x82\xA0-\xE3\x83\xBF\x5D+";
    const std::string kRegexMain =
        R"([!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
    if (custom_regex_only) {
        j["pre_tokenizer"] = make_split("[a-z]+");
    } else {
        nlohmann::ordered_json seq = nlohmann::ordered_json::array();
        seq.push_back(make_split(kRegexNum));
        seq.push_back(make_split(kRegexCjk));
        seq.push_back(make_split(kRegexMain));
        j["pre_tokenizer"] = nlohmann::ordered_json::object();
        j["pre_tokenizer"]["type"] = "Sequence";
        j["pre_tokenizer"]["pretokenizers"] = seq;
    }
    std::FILE* f = std::fopen(path.c_str(), "wb");
    assert(f != nullptr);
    const std::string s = j.dump();
    assert(std::fwrite(s.data(), 1, s.size(), f) == s.size());
    std::fclose(f);
}

void run_synthetic_tests() {
    const std::string tk = "/tmp/g2m_synth_tekken_v15.json";
    write_synthetic_tekken(tk);
    Tokenizer tok(tk);
    assert(tok.is_tekken());
    assert(tok.bos_id() == 1 && tok.eos_id() == 2);
    // Right-aligned 3-digit check: "12345" MUST split as "12" (1256) + "345" (1258)
    const auto ids_num = tok.encode("12345", true);
    assert(ids_num.size() == 2 && ids_num[0] == 1256 && ids_num[1] == 1258);
    // Special tokens check
    const auto ids_sp = tok.encode("<s>[INST][THINK]hi[/THINK][/INST]</s>", true);
    assert(ids_sp.front() == 1 && ids_sp[1] == 3 && ids_sp[2] == 34 && ids_sp.back() == 2);
    std::remove(tk.c_str());

    const std::string gw = "/tmp/g2m_synth_g2ew.g2w";
    write_synthetic_g2ew(gw);
    WeightPack wp(gw);
    assert(wp.pack_format() == "g2e-weights-1");
    wp.set_tensor_slice("B3.moe.w1.wq", TensorSliceSpec{/*axis=*/-1, /*offset=*/64, /*length=*/64, /*pad_align=*/256});
    const auto& e = wp.at("B3.moe.w1.wq");
    (void)e;
    assert(e.shape.size() == 3 && e.shape[0] == 2 && e.shape[1] == 4 && e.shape[2] == 256);
    assert(e.bytes == 2ull * 4ull * 256ull);
    std::remove(gw.c_str());
    std::printf("[PASS] synthetic Tekken v15 (12345->12+345, specials) + G2EW0001 TensorSliceSpec\n");
}

void run_synthetic_slice_tests() {
    const std::string gw = "/tmp/g2m_synth_slice.g2w";
    write_synthetic_slice_g2w(gw);

    // 1D axis=0 slicing: [24] -> [12] and [6], byte-exact against the full read.
    {
        WeightPack full_pack(gw);
        const auto full = full_pack.read("v1d");
        assert(full.size() == 24);

        WeightPack p12(gw);
        p12.set_tensor_slice("v1d", TensorSliceSpec{/*axis=*/0, /*offset=*/0, /*count=*/12, /*pad_align=*/1});
        assert(p12.at("v1d").shape == std::vector<uint64_t>({12}));
        assert(p12.at("v1d").bytes == 12ull);
        const auto s12 = p12.read("v1d");
        assert(s12.size() == 12 && std::memcmp(s12.data(), full.data(), 12) == 0);

        WeightPack p6(gw);
        p6.set_tensor_slice("v1d", TensorSliceSpec{0, 6, 6, 1});
        assert(p6.at("v1d").shape == std::vector<uint64_t>({6}));
        assert(p6.at("v1d").bytes == 6ull);
        const auto s6 = p6.read("v1d");
        assert(s6.size() == 6 && std::memcmp(s6.data(), full.data() + 6, 6) == 0);

        // 1D axis=0 with pad_align exercises the generic (non row-slice) path.
        WeightPack ppad(gw);
        ppad.set_tensor_slice("v1d", TensorSliceSpec{0, 4, 6, 8});
        assert(ppad.at("v1d").shape == std::vector<uint64_t>({8}));
        assert(ppad.at("v1d").bytes == 8ull);
        const auto spad = ppad.read("v1d");
        assert(spad.size() == 8 && std::memcmp(spad.data(), full.data() + 4, 6) == 0);
        assert(spad[6] == 0 && spad[7] == 0);
    }

    // 3D axis=1 slicing: [4, 8, 6] -> [4, 4, 6] (TP=2) and [4, 2, 6] (TP=4) at every rank offset.
    {
        WeightPack full_pack(gw);
        const auto full = full_pack.read("t3d_mid");
        assert(full.size() == 4 * 8 * 6);
        auto ref_mid = [&](uint64_t off, uint64_t cnt) {
            std::vector<uint8_t> out(size_t(4 * cnt * 6));
            for (size_t r = 0; r < 4; ++r) {
                std::memcpy(out.data() + r * size_t(cnt * 6),
                            full.data() + r * 48 + size_t(off * 6), size_t(cnt * 6));
            }
            return out;
        };
        for (uint64_t off : {0ull, 4ull}) {
            WeightPack p(gw);
            p.set_tensor_slice("t3d_mid", TensorSliceSpec{/*axis=*/1, off, 4, 1});
            assert(p.at("t3d_mid").shape == std::vector<uint64_t>({4, 4, 6}));
            assert(p.at("t3d_mid").bytes == 4ull * 4ull * 6ull);
            const auto got = p.read("t3d_mid");
            const auto want = ref_mid(off, 4);
            assert(got == want);
        }
        for (uint64_t off : {0ull, 2ull, 4ull, 6ull}) {
            WeightPack p(gw);
            p.set_tensor_slice("t3d_mid", TensorSliceSpec{1, off, 2, 1});
            assert(p.at("t3d_mid").shape == std::vector<uint64_t>({4, 2, 6}));
            assert(p.at("t3d_mid").bytes == 4ull * 2ull * 6ull);
            const auto got = p.read("t3d_mid");
            const auto want = ref_mid(off, 2);
            assert(got == want);
        }
    }

    // 3D axis=-1 slicing: [4, 6, 8] -> [4, 6, 4] and [4, 6, 2], byte-exact.
    {
        WeightPack full_pack(gw);
        const auto full = full_pack.read("t3d_inner");
        assert(full.size() == 4 * 6 * 8);
        auto ref_inner = [&](uint64_t off, uint64_t cnt) {
            std::vector<uint8_t> out(size_t(24 * cnt));
            for (size_t r = 0; r < 24; ++r) {
                std::memcpy(out.data() + r * size_t(cnt),
                            full.data() + r * 8 + size_t(off), size_t(cnt));
            }
            return out;
        };
        for (uint64_t off : {0ull, 4ull}) {
            WeightPack p(gw);
            p.set_tensor_slice("t3d_inner", TensorSliceSpec{/*axis=*/-1, off, 4, 1});
            assert(p.at("t3d_inner").shape == std::vector<uint64_t>({4, 6, 4}));
            assert(p.at("t3d_inner").bytes == 4ull * 6ull * 4ull);
            const auto got = p.read("t3d_inner");
            const auto want = ref_inner(off, 4);
            assert(got == want);
        }
        for (uint64_t off : {0ull, 6ull}) {
            WeightPack p(gw);
            p.set_tensor_slice("t3d_inner", TensorSliceSpec{-1, off, 2, 1});
            assert(p.at("t3d_inner").shape == std::vector<uint64_t>({4, 6, 2}));
            assert(p.at("t3d_inner").bytes == 4ull * 6ull * 2ull);
            const auto got = p.read("t3d_inner");
            const auto want = ref_inner(off, 2);
            assert(got == want);
        }
    }

    std::remove(gw.c_str());
    std::printf("[PASS] synthetic N-D TensorSliceSpec (1D axis=0, 3D axis=1, 3D axis=-1 byte-exact)\n");
}

void dump_ids_json(const std::string& tekken_path) {
    Tokenizer tok(tekken_path);
    nlohmann::ordered_json out = nlohmann::ordered_json::array();
    for (const auto& s : parity_strings()) {
        const auto ids = tok.encode(s, true);
        out.push_back({{"text", s}, {"ids", ids}});
    }
    std::printf("%s\n", out.dump().c_str());
}

void run_real_tekken_test(const std::string& tekken_path) {
    Tokenizer tok(tekken_path);
    assert(tok.is_tekken());
    assert(tok.vocab_size() == 262144);
    assert(tok.bos_id() == 1 && tok.eos_id() == 2);
    assert(tok.token_id("[INST]") == 3);
    assert(tok.token_id("[/INST]") == 4);
    assert(tok.token_id("[TOOL_CALLS]") == 9);
    assert(tok.token_id("[ARGS]") == 32);
    assert(tok.token_id("[CALL_ID]") == 33);
    assert(tok.token_id("[THINK]") == 34);
    assert(tok.token_id("[/THINK]") == 35);

    const auto tests = parity_strings();
    for (const auto& s : tests) {
        const auto ids = tok.encode(s, true);
        const std::string rt = tok.decode(ids, /*skip_special=*/false);
        if (rt != s) {
            std::fprintf(stderr, "FAIL round-trip for [%s] -> [%s]\n", s.c_str(), rt.c_str());
            assert(false);
        }
    }
    // Verify skip_special preserves [THINK]/[/THINK] (is_control=false) and strips [INST] (is_control=true)
    const auto sp = tok.encode("[INST][THINK]abc[/THINK][/INST]", true);
    const std::string stripped = tok.decode(sp, /*skip_special=*/true);
    assert(stripped == "[THINK]abc[/THINK]");
    std::printf("[PASS] real Tekken v15 (%zu strings round-trip, vocab=262144, specials OK)\n", tests.size());
}

void run_real_pack_test(const std::string& g2w_path) {
    WeightPack wp(g2w_path);
    assert(wp.pack_format() == "g2e-weights-1");
    assert(wp.at("embed.weight").shape == std::vector<uint64_t>({262144, 3072}));
    assert(wp.at("lm_head.weight").shape == std::vector<uint64_t>({262144, 3072}));
    assert(wp.at("B0.gdp.wqkvg").shape == std::vector<uint64_t>({18432, 3072}));
    assert(wp.at("B3.mqa.wqkv").shape == std::vector<uint64_t>({4608, 3072}));
    assert(wp.at("B3.moe.w1.wq").shape == std::vector<uint64_t>({512, 384, 4096}));
    assert(wp.at("B3.moe.w2.wq").shape == std::vector<uint64_t>({512, 2048, 768}));
    assert(wp.at("MTP.L0.moe.w1.wq").shape == std::vector<uint64_t>({512, 384, 4096}));

    // Verify TP=1, 2, 4 online TensorSliceSpec metadata updates
    for (int tp : {1, 2, 4}) {
        WeightPack p(g2w_path);
        const uint64_t n_w1 = 4096 / uint64_t(tp);
        const uint64_t n_lm = 262144 / uint64_t(tp);
        const uint64_t n_q = 4096 / uint64_t(tp);
        p.set_tensor_slice("B3.moe.w1.wq", TensorSliceSpec{-1, 0, n_w1, 256});
        p.set_tensor_slice("lm_head.weight", TensorSliceSpec{0, 0, n_lm, 0});
        p.set_tensor_slice("B3.mqa.wqkv", TensorSliceSpec{0, 0, n_q, 0});
        assert(p.at("B3.moe.w1.wq").shape == std::vector<uint64_t>({512, 384, n_w1}));
        assert(p.at("B3.moe.w1.wq").bytes == 512ull * 384ull * n_w1);
        assert(p.at("lm_head.weight").shape == std::vector<uint64_t>({n_lm, 3072}));
        assert(p.at("B3.mqa.wqkv").shape == std::vector<uint64_t>({n_q, 3072}));
    }
    std::printf("[PASS] real G2EW0001 pack verified (%s, TP=1/2/4 TensorSliceSpec metadata OK)\n", g2w_path.c_str());
}

// Self-contained DeepSeek-V4.1 tokenizer regression suite (no external files required):
//   - strict wave-order BPE ("aaaa" -> ["aa","aa"], never ["aaa","a"])
//   - CJK range boundary U+9FA5 vs U+9FA6
//   - 32K/64K/128K contiguous runs under an 8 MiB stack, each < 2.0 s, exact round-trip
//   - un-accelerated "[a-z]+" regex (unicode_regex_split_stl() std::regex fallback)
void run_deepseek_tokenizer_regression_tests() {
    const std::string tk = "/tmp/g2m_test_dsv41_tok.json";
    write_synthetic_dsv41_tokenizer(tk, /*custom_regex_only=*/false);
    {
        Tokenizer tok(tk);
        assert(!tok.is_tekken());

        // 1. Strict wave-order BPE: rank-0 ("a","a") merges across the whole word first, so
        //    "aaaa" -> ["aa","aa"] (2 tokens), NEVER the naive left-to-right greedy ["aaa","a"].
        const auto ids_aaaa = tok.encode("aaaa", /*parse_special=*/false);
        if (ids_aaaa.size() != 2 || tok.token_bytes(ids_aaaa[0]) != "aa" ||
            tok.token_bytes(ids_aaaa[1]) != "aa") {
            std::fprintf(stderr, "FAIL strict wave-order BPE: \"aaaa\" -> %zu token(s) [", ids_aaaa.size());
            for (auto id : ids_aaaa) std::fprintf(stderr, "%s", tok.token_bytes(id).c_str());
            std::fprintf(stderr, "] (expected [aa][aa])\n");
            assert(false);
        }
        assert(tok.decode(ids_aaaa, /*skip_special=*/false) == "aaaa");

        // 2. CJK range boundary: U+9FA5 (in-range) vs U+9FA6 (out-of-range) split cleanly.
        //    The rank-3 (spelled 0xA5, spelled 0xE9) merge spans the U+9FA5|U+9FA6 byte boundary
        //    (E9 BE A5 | E9 BE A6), so it fires ONLY if both codepoints share a pre-tokenizer word.
        const std::string cjk_in = "\xE9\xBE\xA5";   // U+9FA5 (inside [U+4E00..U+9FA5])
        const std::string cjk_out = "\xE9\xBE\xA6";  // U+9FA6 (outside)
        const auto ids_in = tok.encode(cjk_in, /*parse_special=*/false);
        const auto ids_out = tok.encode(cjk_out, /*parse_special=*/false);
        const auto ids_pair = tok.encode(cjk_in + cjk_out, /*parse_special=*/false);
        assert(tok.decode(ids_in, false) == cjk_in);
        assert(tok.decode(ids_out, false) == cjk_out);
        assert(tok.decode(ids_pair, false) == cjk_in + cjk_out);
        assert(ids_in.size() == 3 && ids_out.size() == 3);
        assert(ids_pair.size() == ids_in.size() + ids_out.size());  // 6: no cross-boundary merge
        std::printf("[PASS] dsv41 tokenizer: strict wave-order BPE + U+9FA5|U+9FA6 boundary split\n");

        // 3. 32K/64K/128K contiguous runs: no crash under an 8 MiB stack, each < 2.0 s, exact round-trip.
        struct StressCase { std::string name; std::string text; };
        std::vector<StressCase> stress;
        stress.push_back({"cjk_32k", repeat_str("\xE5\xAD\x97", 32768)});          // 字 x32768
        stress.push_back({"cjk_64k", repeat_str("\xE5\xAD\x97", 65536)});
        stress.push_back({"cjk_128k", repeat_str("\xE5\xAD\x97", 131072)});
        stress.push_back({"cjk_phrase_8192x", repeat_str("测试文本内容示例", 8192)});
        stress.push_back({"ascii_a_64k", std::string(65536, 'a')});
        stress.push_back({"space_64k", std::string(65536, ' ')});
        stress.push_back({"punct_64k", std::string(65536, '!')});
        stress.push_back({"digit_64k", std::string(65536, '9')});
        std::string cjk_cycle;
        cjk_cycle.reserve(32768u * 3u);
        for (int i = 0; i < 32768; ++i) {
            cjk_cycle += utf8_encode_cpt(0x4E00u + uint32_t(i % (0x9FA5 - 0x4E00 + 1)));
        }
        stress.push_back({"cjk_cycle_32k", cjk_cycle});

        for (const auto& c : stress) {
            const auto t0 = std::chrono::steady_clock::now();
            const auto ids = tok.encode(c.text, /*parse_special=*/false);
            const double ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            const std::string back = tok.decode(ids, /*skip_special=*/false);
            if (back != c.text) {
                std::fprintf(stderr, "FAIL round-trip for stress case %s (%zu B -> %zu B)\n",
                             c.name.c_str(), c.text.size(), back.size());
                assert(false);
            }
            if (ms >= 2000.0) {
                std::fprintf(stderr, "FAIL stress case %s took %.1f ms (>= 2000 ms)\n", c.name.c_str(), ms);
                assert(false);
            }
            std::printf("[PASS] dsv41 tokenizer stress %-18s %7zu B -> %7zu tokens in %7.1f ms\n",
                        c.name.c_str(), c.text.size(), ids.size(), ms);
        }
    }

    // 4. Un-accelerated regex "[a-z]+" hits unicode_regex_split_stl() std::regex fallback.
    const std::string tk_stl = "/tmp/g2m_test_dsv41_tok_stl.json";
    write_synthetic_dsv41_tokenizer(tk_stl, /*custom_regex_only=*/true);
    {
        Tokenizer tok_stl(tk_stl);
        const std::string a64k(65536, 'a');
        const auto t0 = std::chrono::steady_clock::now();
        const auto ids = tok_stl.encode(a64k, /*parse_special=*/false);
        const double ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        assert(!ids.empty());
        assert(tok_stl.decode(ids, /*skip_special=*/false) == a64k);
        std::printf("[PASS] dsv41 tokenizer un-accelerated regex \"[a-z]+\" (stl fallback): 'a'*65536 -> %zu tokens in %.1f ms\n",
                    ids.size(), ms);
    }
    std::remove(tk.c_str());
    std::remove(tk_stl.c_str());
}

// Real DeepSeek-V4.1-Flash/tokenizer.json round-trip + 32K/64K/128K stress suite.
void run_real_deepseek_test(const std::string& tokenizer_path) {
    Tokenizer tok(tokenizer_path);
    const auto tests = parity_strings();
    for (const auto& s : tests) {
        const auto ids = tok.encode(s, /*parse_special=*/true);
        const std::string rt = tok.decode(ids, /*skip_special=*/false);
        if (rt != s) {
            std::fprintf(stderr, "FAIL DeepSeek round-trip for [%s] -> [%s]\n", s.c_str(), rt.c_str());
            assert(false);
        }
    }
    std::printf("[PASS] DeepSeek-V4.1 tokenizer round-trip (%zu strings, vocab=%zu)\n",
                tests.size(), tok.vocab_size());

    struct StressCase { std::string name; std::string text; };
    std::vector<StressCase> stress;
    stress.push_back({"cjk_32k", repeat_str("\xE5\xAD\x97", 32768)});
    stress.push_back({"cjk_64k", repeat_str("\xE5\xAD\x97", 65536)});
    stress.push_back({"cjk_128k", repeat_str("\xE5\xAD\x97", 131072)});
    stress.push_back({"ascii_a_64k", std::string(65536, 'a')});
    stress.push_back({"space_64k", std::string(65536, ' ')});
    stress.push_back({"punct_64k", std::string(65536, '!')});
    stress.push_back({"digit_64k", std::string(65536, '9')});
    std::string cjk_cycle;
    cjk_cycle.reserve(32768u * 3u);
    for (int i = 0; i < 32768; ++i) {
        cjk_cycle += utf8_encode_cpt(0x4E00u + uint32_t(i % (0x9FA5 - 0x4E00 + 1)));
    }
    stress.push_back({"cjk_cycle_32k", cjk_cycle});

    for (const auto& c : stress) {
        const auto t0 = std::chrono::steady_clock::now();
        const auto ids = tok.encode(c.text, /*parse_special=*/false);
        const double ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const std::string back = tok.decode(ids, /*skip_special=*/false);
        if (back != c.text) {
            std::fprintf(stderr, "FAIL DeepSeek round-trip for stress case %s\n", c.name.c_str());
            assert(false);
        }
        std::printf("[PASS] DeepSeek stress %-18s %7zu B -> %7zu tokens in %7.1f ms\n",
                    c.name.c_str(), c.text.size(), ids.size(), ms);
    }
}

// NC-3: Exact byte-level checks for pyjson (Python json.dumps ensure_ascii=False),
// Mistral v15 InstructRequestNormalizerV15 + [MODEL_SETTINGS] + [CALL_ID] compat policy,
// and 4-state incremental streaming Delta::ToolArgs FSM.
void run_nc3_pyjson_and_v15_codec_tests() {
    using namespace mistral_codec;

    // 1. pyjson exact parity with Python `json.dumps(..., ensure_ascii=False)` & yage `pyjson.rs`.
    {
        const ojson v = ojson::parse(
            R"({"b": [1, 2.5, 1e-7, 1e16, 100.0, 0.0001, true, null], "a": "é\n\u0001"})");
        const std::string got = pyjson::dumps(v);
        const std::string want =
            R"({"b": [1, 2.5, 1e-07, 1e+16, 100.0, 0.0001, true, null], "a": "é\n\u0001"})";
        assert(got == want);

        // Additional float boundaries: 0.0, -0.0, 1e-4, 9.9999e-5, 1e15, -1.5e-7, 1e100.
        ojson fb = ojson::array({0.0, -0.0, 1e-4, 9e-5, 1e15, -1.5e-7, 1e100});
        assert(pyjson::dumps(fb) == "[0.0, -0.0, 0.0001, 9e-05, 1000000000000000.0, -1.5e-07, 1e+100]");

        // Strict UTF-8 validation: valid multi-byte passes; invalid continuation/overlong/surrogate fails.
        assert(pyjson::is_valid_utf8("Hello 世界 🚀 café"));
        assert(!pyjson::is_valid_utf8(std::string("\x80", 1)));
        assert(!pyjson::is_valid_utf8(std::string("\xC0\xAF", 2)));       // overlong '/'
        assert(!pyjson::is_valid_utf8(std::string("\xED\xA0\x80", 3)));   // UTF-16 surrogate
        bool threw = false;
        try {
            ojson bad_s = std::string("bad\xFF", 4);
            (void)pyjson::dumps(bad_s, /*strict_utf8=*/true);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        assert(threw);

        // first_json_value: strips trailing garbage & normalizes with pyjson; empty -> "{}".
        assert(pyjson::first_json_value(R"(  {"city":"Paris","t":100.0} trailing junk )") ==
               R"({"city": "Paris", "t": 100.0})");
        assert(pyjson::first_json_value("   \n\t ") == "{}");
        assert(pyjson::first_json_value("not_json  ") == "not_json");
    }

    // 2. InstructRequestNormalizerV15: consecutive same-role merge, tool schema defaults,
    //    tool results reorder to assistant call order, [MODEL_SETTINGS], NO [CALL_ID] on encode, prefix:true.
    {
        const ojson tools = ojson::array({
            {{"type", "function"}, {"function", {{"name", "get_weather"}}}},
        });
        const ojson rf = {
            {"type", "json_schema"},
            {"json_schema",
             {{"name", "res"},
              {"schema", {{"type", "object"}, {"properties", {{"temp", {{"type", "number"}, {"default", 20.0}}}}}}}}},
        };
        const ojson msgs = ojson::array({
            {{"role", "system"}, {"content", "Sys1"}},
            {{"role", "developer"}, {"content", "Sys2"}},
            {{"role", "user"}, {"content", "U1"}},
            {{"role", "user"}, {"content", "U2"}},
            {{"role", "assistant"},
             {"reasoning_content", "Check two cities."},
             {"content", nullptr},
             {"tool_calls", ojson::array({
                                {{"id", "c_first"},
                                 {"type", "function"},
                                 {"function", {{"name", "get_weather"}, {"arguments", R"({"city":"Paris","n":1e-7})"}}}},
                                {{"id", "c_second"},
                                 {"type", "function"},
                                 {"function", {{"name", "get_weather"}, {"arguments", R"({"city":"Lyon"})"}}}},
                            })}},
            // Deliberately reversed tool result order -> normalizer must reorder to c_first then c_second!
            {{"role", "tool"}, {"tool_call_id", "c_second"}, {"content", "18C"}},
            {{"role", "tool"}, {"tool_call_id", "c_first"}, {"content", "22C"}},
            {{"role", "assistant"}, {"content", "Summary:   "}, {"prefix", true}},
        });
        ChatEncodeOptions opt;
        opt.add_bos = true;
        opt.enable_thinking = true;
        opt.reasoning_effort = "max";
        const std::string p = encode_mistral_chat(msgs, &tools, &rf, opt);
        // Consecutive system+developer merged with "\n\n"
        assert(p.find("[SYSTEM_PROMPT]Sys1\n\nSys2[/SYSTEM_PROMPT]") != std::string::npos);
        // Tool schema auto-filled description="" and parameters={} via pyjson
        assert(p.find(R"([AVAILABLE_TOOLS][{"type": "function", "function": {"name": "get_weather", "description": "", "parameters": {}}}][/AVAILABLE_TOOLS])") !=
               std::string::npos);
        // [MODEL_SETTINGS] includes json_schema (with pyjson 20.0) + reasoning_effort="max"
        assert(p.find(R"([MODEL_SETTINGS]{"json_schema": {"type": "object", "properties": {"temp": {"type": "number", "default": 20.0}}}, "reasoning_effort": "max"}[/MODEL_SETTINGS])") !=
               std::string::npos);
        // Consecutive user messages merged with "\n\n"
        assert(p.find("[INST]U1\n\nU2[/INST]") != std::string::npos);
        // Encode side STOPS emitting [CALL_ID]!
        assert(p.find("[CALL_ID]") == std::string::npos);
        assert(p.find(R"([TOOL_CALLS]get_weather[ARGS]{"city": "Paris", "n": 1e-07}[TOOL_CALLS]get_weather[ARGS]{"city": "Lyon"}</s>)") !=
               std::string::npos);
        // Tool results reordered: 22C (c_first) BEFORE 18C (c_second)
        assert(p.find("[TOOL_RESULTS]22C[/TOOL_RESULTS][TOOL_RESULTS]18C[/TOOL_RESULTS]") != std::string::npos);
        // Final prefix:true assistant trims trailing spaces, emits NO </s>, and NO trailing [THINK]
        assert(p.size() >= 8u && p.substr(p.size() - 8u) == "Summary:");
        // VL text-only parity
        const auto vl = encode_mistral_chat_vl(msgs, &tools, &rf, opt);
        assert(vl.error.empty() && vl.text_parts.size() == 1u && vl.text_parts[0] == p);
    }

    // 3. 4-State Incremental Streaming FSM: chunk-by-chunk Delta::ToolArgs BEFORE finish(),
    //    omitted [ARGS] `{` fallback, trailing-whitespace hold-back drop, and legacy [CALL_ID] compat!
    {
        std::string r_acc, c_acc;
        std::vector<std::pair<std::string, std::string>> starts;
        std::vector<std::vector<std::string>> arg_chunks;
        MistralStreamParser sp(
            /*enable_thinking=*/true, /*parse_tools=*/true, /*req_id=*/42u,
            {
                [&](const std::string& d) { r_acc += d; return true; },
                [&](const std::string& d) { c_acc += d; return true; },
                [&](size_t idx, const std::string& id, const std::string& name) {
                    if (idx >= starts.size()) {
                        starts.resize(idx + 1u);
                        arg_chunks.resize(idx + 1u);
                    }
                    starts[idx] = {id, name};
                    return true;
                },
                [&](size_t idx, const std::string& delta) {
                    if (idx < arg_chunks.size()) arg_chunks[idx].push_back(delta);
                    return true;
                },
            });
        // Feed reasoning with trailing ws + [/THINK] + ws-only gap + tool1 (with [ARGS] split across chunks)
        // + tool2 (omitted [ARGS] `{` fallback) + tool3 (legacy [CALL_ID] compat).
        sp.push("[THINK]need weather ");
        sp.push("\n[/THINK]\n\n[TOOL_CALLS]get_weather[ARGS]");
        assert(r_acc == "need weather");
        assert(c_acc.empty());
        assert(starts.size() == 1u && starts[0].second == "get_weather");
        // Incremental chunks MUST arrive BEFORE finish()!
        sp.push("{\"city\":");
        assert(arg_chunks[0].size() == 1u && arg_chunks[0][0] == "{\"city\":");
        sp.push(" \"Paris\"}");
        assert(arg_chunks[0].size() == 2u && arg_chunks[0][1] == " \"Paris\"}");
        // Tool 2 omits [ARGS] -> `{` triggers start_call and feeds `{` into ToolArgs immediately!
        sp.push("[TOOL_CALLS]get_weather{\"city\": \"Lyon\"}");
        assert(starts.size() == 2u && starts[1].second == "get_weather");
        // Tool 3 uses legacy [CALL_ID] -> backward-compat read!
        sp.push("[TOOL_CALLS]ping[CALL_ID]legacy_99[ARGS]{\"ok\":true}</s>");
        assert(starts.size() == 3u && starts[2].first == "legacy_99" && starts[2].second == "ping");
        sp.finish();
        assert(sp.saw_tool_calls() && sp.calls_closed());
        assert(r_acc == "need weather" && c_acc.empty());
    }

    // 4. Non-streaming parse_mistral_completion: trailing garbage stripped + `{` fallback + ws drop.
    {
        const std::string raw =
            "[THINK]need weather \n[/THINK]\n\n"
            "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"} trailing"
            "[TOOL_CALLS]get_weather{\"city\":\"Lyon\"}";
        const auto m = parse_mistral_completion(raw, /*enable_thinking=*/true, /*parse_tools=*/true, 7u);
        assert(m.reasoning_content == "need weather");
        assert(m.content.empty());
        assert(m.tool_calls.size() == 2u);
        assert(m.tool_calls[0].name == "get_weather");
        assert(m.tool_calls[0].arguments_json == R"({"city": "Paris"})");
        assert(m.tool_calls[1].name == "get_weather");
        assert(m.tool_calls[1].arguments_json == R"({"city": "Lyon"})");
    }

    std::printf("[PASS] NC-3 pyjson + Mistral v15 normalizer + [MODEL_SETTINGS] + incremental Delta::ToolArgs FSM\n");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 3 && std::string(argv[1]) == "--dump-ids") {
        dump_ids_json(argv[2]);
        return 0;
    }
    if (argc == 3 && std::string(argv[1]) == "--deepseek") {
        run_real_deepseek_test(argv[2]);
        return 0;
    }
    run_synthetic_tests();
    run_synthetic_slice_tests();
    run_deepseek_tokenizer_regression_tests();
    run_nc3_pyjson_and_v15_codec_tests();
    if (argc >= 2) run_real_tekken_test(argv[1]);
    if (argc >= 3) run_real_pack_test(argv[2]);
    std::printf("[PASS] ALL test_tekken_and_m5_pack checks passed.\n");
    return 0;
}
