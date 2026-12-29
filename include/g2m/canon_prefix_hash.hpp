// SPDX-License-Identifier: Apache-2.0
// Zero-dependency canonical UTF-8 prefix hashing & tenant separation for G2M-V2
// `/v1/radix_digest` keyspace `utf8_canon_sha256_b256_v2` (schema_version = 2).
// Bit-exact match to the cross-language oracle (`utf8_canon_sha256_b256_v2`):
//   - Integer-only chunking: unit(b) = 1 + (b >> 7), CANON_BLOCK_UNITS_V2 = 1024
//   - Zero-alloc streaming base64 SHA-256 redaction for multimodal data URIs
//   - Model-alias independent; tool_choice / parallel_tool_calls appended post-anchor
//   - W4.8 tenant separation tag: "g2m_radix_tenant_v2\0"
#pragma once

#include "g2m/prefix_radix_cache.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

namespace g2m {

// P1-13: Raised 4096 -> 16384 to cover 1M all-CJK prompts (6K-8K canon blocks + message anchors)
// without truncation; inputs exceeding kMaxCanonBindingsPerReq downsample while strictly
// preserving head anchors (0, 1) and the final kCanonTailPreserveBindings (32) entries.
inline constexpr size_t kMaxCanonBindingsPerReq = 16384u;
inline constexpr size_t kCanonTailPreserveBindings = 32u;

using CanonPrefixBinding = CanonKeyEntry;

namespace canon_v2_detail {

inline uint32_t rotr32(uint32_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (32u - n));
}

inline uint64_t load_be64(const uint8_t* p) noexcept {
    return (uint64_t(p[0]) << 56) | (uint64_t(p[1]) << 48) | (uint64_t(p[2]) << 40) |
           (uint64_t(p[3]) << 32) | (uint64_t(p[4]) << 24) | (uint64_t(p[5]) << 16) |
           (uint64_t(p[6]) << 8) | uint64_t(p[7]);
}

inline void store_be32(uint32_t v, uint8_t out[4]) noexcept {
    out[0] = uint8_t((v >> 24) & 0xffu);
    out[1] = uint8_t((v >> 16) & 0xffu);
    out[2] = uint8_t((v >> 8) & 0xffu);
    out[3] = uint8_t(v & 0xffu);
}

inline void store_be64(uint64_t v, uint8_t out[8]) noexcept {
    out[0] = uint8_t((v >> 56) & 0xffu);
    out[1] = uint8_t((v >> 48) & 0xffu);
    out[2] = uint8_t((v >> 40) & 0xffu);
    out[3] = uint8_t((v >> 32) & 0xffu);
    out[4] = uint8_t((v >> 24) & 0xffu);
    out[5] = uint8_t((v >> 16) & 0xffu);
    out[6] = uint8_t((v >> 8) & 0xffu);
    out[7] = uint8_t(v & 0xffu);
}

// Compact FIPS 180-4 streaming SHA-256 (zero heap allocation).
class CanonSha256 {
public:
    CanonSha256() noexcept = default;

    void update(const void* data, size_t len) noexcept {
        const auto* p = static_cast<const uint8_t*>(data);
        total_bits_ += uint64_t(len) * 8ull;
        while (len > 0u) {
            const size_t take = std::min<size_t>(len, 64u - buf_len_);
            std::memcpy(buf_ + buf_len_, p, take);
            buf_len_ += take;
            p += take;
            len -= take;
            if (buf_len_ == 64u) {
                compress(buf_);
                buf_len_ = 0u;
            }
        }
    }

    void update_str(std::string_view s) noexcept {
        if (!s.empty()) update(s.data(), s.size());
    }

    void update_u8(uint8_t b) noexcept { update(&b, 1u); }

    void update_u32_be(uint32_t v) noexcept {
        uint8_t tmp[4];
        store_be32(v, tmp);
        update(tmp, 4u);
    }

    void finalize(uint8_t out[32]) noexcept {
        buf_[buf_len_++] = 0x80u;
        if (buf_len_ > 56u) {
            while (buf_len_ < 64u) buf_[buf_len_++] = 0x00u;
            compress(buf_);
            buf_len_ = 0u;
        }
        while (buf_len_ < 56u) buf_[buf_len_++] = 0x00u;
        store_be64(total_bits_, buf_ + 56u);
        compress(buf_);
        for (size_t i = 0; i < 8u; ++i) {
            store_be32(h_[i], out + i * 4u);
        }
    }

    std::array<uint8_t, 32> finalize_arr() noexcept {
        std::array<uint8_t, 32> out{};
        finalize(out.data());
        return out;
    }

    PrefixHash128 finalize_u128() noexcept {
        uint8_t d[32];
        finalize(d);
        return PrefixHash128{load_be64(d), load_be64(d + 8)};
    }

private:
    void compress(const uint8_t block[64]) noexcept {
        static constexpr uint32_t k[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
        };
        uint32_t w[64];
        for (size_t i = 0; i < 16u; ++i) {
            w[i] = (uint32_t(block[i * 4u]) << 24) | (uint32_t(block[i * 4u + 1u]) << 16) |
                   (uint32_t(block[i * 4u + 2u]) << 8) | uint32_t(block[i * 4u + 3u]);
        }
        for (size_t i = 16u; i < 64u; ++i) {
            const uint32_t s0 = rotr32(w[i - 15u], 7u) ^ rotr32(w[i - 15u], 18u) ^ (w[i - 15u] >> 3u);
            const uint32_t s1 = rotr32(w[i - 2u], 17u) ^ rotr32(w[i - 2u], 19u) ^ (w[i - 2u] >> 10u);
            w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], hh = h_[7];
        for (size_t i = 0; i < 64u; ++i) {
            const uint32_t S1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = hh + S1 + ch + k[i] + w[i];
            const uint32_t S0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;
            hh = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += hh;
    }

    uint32_t h_[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    uint8_t buf_[64]{};
    size_t buf_len_ = 0u;
    uint64_t total_bits_ = 0ull;
};

// Strictly aligned with Rust `u8::is_ascii_whitespace()` (space, tab, CR, LF, FF — NOT '\v').
inline bool is_ascii_ws(unsigned char c) noexcept {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f';
}

inline std::string_view trim_ascii_ws(std::string_view s) noexcept {
    while (!s.empty() && is_ascii_ws(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
    while (!s.empty() && is_ascii_ws(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
    return s;
}

inline std::string to_lower_ascii(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        out.push_back(char((c >= 'A' && c <= 'Z') ? (c - 'A' + 'a') : c));
    }
    return out;
}

inline void append_json_escaped_string(std::string_view s, std::string& out) {
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out.append("\\\""); break;
            case '\\': out.append("\\\\"); break;
            case '\b': out.append("\\b"); break;
            case '\f': out.append("\\f"); break;
            case '\n': out.append("\\n"); break;
            case '\r': out.append("\\r"); break;
            case '\t': out.append("\\t"); break;
            default:
                if (c < 0x20u) {
                    static constexpr char kHex[] = "0123456789abcdef";
                    out.append("\\u00");
                    out.push_back(kHex[(c >> 4) & 0xfu]);
                    out.push_back(kHex[c & 0xfu]);
                } else {
                    out.push_back(char(c));
                }
                break;
        }
    }
    out.push_back('"');
}

// Deterministic RFC-8785 (JCS / ECMAScript Number::toString) finite IEEE-754 formatter.
// Uses C++17/20 Ryu `std::to_chars(scientific)` shortest round-trip digits and formats identically
// to Rust `format_jcs_f64` and the Python oracle across all finite doubles (including -0.0, 1.0,
// 1e-6, 1e-5, 1e-7, 1e20, 1e21, subnormals).
inline void append_jcs_f64(double x, std::string& out) {
    if (!std::isfinite(x)) {
        out.append("null");
        return;
    }
    if (x == 0.0) {
        out.push_back('0');
        return;
    }
    const bool neg = (x < 0.0);
    const double abs_x = neg ? -x : x;
    char buf[64];
    auto res = std::to_chars(buf, buf + sizeof(buf), abs_x, std::chars_format::scientific);
    if (res.ec != std::errc{}) {
        const int nlen = std::snprintf(buf, sizeof(buf), "%.17e", abs_x);
        res.ptr = buf + (nlen > 0 ? nlen : 0);
    }
    const std::string_view raw(buf, size_t(res.ptr - buf));
    const size_t e_pos = raw.find_first_of("eE");
    const std::string_view mantissa = (e_pos == std::string_view::npos) ? raw : raw.substr(0u, e_pos);
    int exp_part = 0;
    if (e_pos != std::string_view::npos) {
        const std::string_view ep = raw.substr(e_pos + 1u);
        size_t idx = 0u;
        int sign = 1;
        if (idx < ep.size() && ep[idx] == '+') ++idx;
        else if (idx < ep.size() && ep[idx] == '-') { sign = -1; ++idx; }
        int mag = 0;
        while (idx < ep.size() && ep[idx] >= '0' && ep[idx] <= '9') {
            mag = mag * 10 + int(ep[idx] - '0');
            ++idx;
        }
        exp_part = sign * mag;
    }

    char digits[64];
    size_t dlen = 0u;
    int frac_digits = 0;
    bool after_dot = false;
    for (char ch : mantissa) {
        if (ch == '.') {
            after_dot = true;
        } else if (ch >= '0' && ch <= '9' && dlen < sizeof(digits)) {
            digits[dlen++] = ch;
            if (after_dot) ++frac_digits;
        }
    }
    size_t lead = 0u;
    while (lead < dlen && digits[lead] == '0') ++lead;
    if (lead == dlen) {
        out.push_back('0');
        return;
    }
    size_t end = dlen;
    while (end > lead && digits[end - 1u] == '0') --end;
    const size_t trail_zeros = dlen - end;
    const char* sig = digits + lead;
    const int k = int(end - lead);
    const int n = exp_part - frac_digits + int(trail_zeros) + k;

    if (neg) out.push_back('-');
    if (k <= n && n <= 21) {
        out.append(sig, size_t(k));
        out.append(size_t(n - k), '0');
    } else if (0 < n && n <= 21) {
        out.append(sig, size_t(n));
        out.push_back('.');
        out.append(sig + n, size_t(k - n));
    } else if (-6 < n && n <= 0) {
        out.append("0.");
        out.append(size_t(-n), '0');
        out.append(sig, size_t(k));
    } else {
        out.push_back(sig[0]);
        if (k > 1) {
            out.push_back('.');
            out.append(sig + 1, size_t(k - 1));
        }
        out.push_back('e');
        const int e = n - 1;
        if (e >= 0) out.push_back('+');
        out.append(std::to_string(e));
    }
}

// Canonical JSON with RFC-8785 (JCS) finite float serialization, sorted keys, and compact separators.
template <typename JsonT>
inline void append_canonical_json(const JsonT& val, std::string& out) {
    if (val.is_null()) {
        out.append("null");
    } else if (val.is_boolean()) {
        out.append(val.template get<bool>() ? "true" : "false");
    } else if (val.is_number_unsigned()) {
        out.append(std::to_string(val.template get<uint64_t>()));
    } else if (val.is_number_integer()) {
        out.append(std::to_string(val.template get<int64_t>()));
    } else if (val.is_number_float()) {
        append_jcs_f64(val.template get<double>(), out);
    } else if (val.is_string()) {
        append_json_escaped_string(val.template get_ref<const std::string&>(), out);
    } else if (val.is_array()) {
        out.push_back('[');
        bool first = true;
        for (const auto& elem : val) {
            if (!first) out.push_back(',');
            first = false;
            append_canonical_json(elem, out);
        }
        out.push_back(']');
    } else if (val.is_object()) {
        std::vector<std::string_view> keys;
        keys.reserve(val.size());
        for (auto it = val.begin(); it != val.end(); ++it) {
            keys.push_back(it.key());
        }
        std::sort(keys.begin(), keys.end(), [](std::string_view a, std::string_view b) {
            return std::lexicographical_compare(
                reinterpret_cast<const unsigned char*>(a.data()),
                reinterpret_cast<const unsigned char*>(a.data() + a.size()),
                reinterpret_cast<const unsigned char*>(b.data()),
                reinterpret_cast<const unsigned char*>(b.data() + b.size()));
        });
        out.push_back('{');
        for (size_t i = 0; i < keys.size(); ++i) {
            if (i > 0u) out.push_back(',');
            append_json_escaped_string(keys[i], out);
            out.push_back(':');
            append_canonical_json(val.at(std::string(keys[i])), out);
        }
        out.push_back('}');
    } else {
        out.append("null");
    }
}

template <typename JsonT>
inline std::string canonicalize_json_v2(const JsonT& val) {
    std::string out;
    out.reserve(64u);
    append_canonical_json(val, out);
    return out;
}

inline int b64_val(unsigned char c) noexcept {
    if (c >= 'A' && c <= 'Z') return int(c - 'A');
    if (c >= 'a' && c <= 'z') return int(c - 'a' + 26);
    if (c >= '0' && c <= '9') return int(c - '0' + 52);
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

// Zero-alloc streaming base64 decoder into SHA-256 (validates strictly like Python validate=True).
inline bool stream_b64_into_sha256(std::string_view payload, CanonSha256& h) noexcept {
    int q[4] = {0, 0, 0, 0};
    int qn = 0;
    bool seen_pad = false;
    for (unsigned char c : payload) {
        if (is_ascii_ws(c)) continue;
        if (c == '=') {
            if (qn < 2 || qn >= 4) return false;
            q[qn++] = -2;
            seen_pad = true;
            if (qn == 4) {
                if (q[2] == -2 && q[3] != -2) return false;
                if (q[2] == -2 && q[3] == -2) {
                    const uint8_t b0 = uint8_t((q[0] << 2) | (q[1] >> 4));
                    h.update_u8(b0);
                } else {
                    const uint8_t b0 = uint8_t((q[0] << 2) | (q[1] >> 4));
                    const uint8_t b1 = uint8_t(((q[1] & 0x0f) << 4) | (q[2] >> 2));
                    h.update_u8(b0);
                    h.update_u8(b1);
                }
                qn = 0;
            }
            continue;
        }
        if (seen_pad) return false;
        const int v = b64_val(c);
        if (v < 0) return false;
        q[qn++] = v;
        if (qn == 4) {
            const uint8_t out3[3] = {
                uint8_t((q[0] << 2) | (q[1] >> 4)),
                uint8_t(((q[1] & 0x0f) << 4) | (q[2] >> 2)),
                uint8_t(((q[2] & 0x03) << 6) | q[3]),
            };
            h.update(out3, 3u);
            qn = 0;
        }
    }
    return qn == 0;
}

inline std::array<uint8_t, 32> media_salt_v2(std::string_view kind, std::string_view uri) noexcept {
    const std::string_view trimmed = trim_ascii_ws(uri);
    const bool is_img = (kind == "img");
    if (trimmed.rfind("data:", 0) == 0) {
        const size_t comma = trimmed.find(',');
        if (comma != std::string_view::npos) {
            const std::string meta = to_lower_ascii(trimmed.substr(5u, comma - 5u));
            const std::string_view payload = trimmed.substr(comma + 1u);
            if (meta.find(";base64") != std::string::npos) {
                CanonSha256 hb;
                const char* tag = is_img ? "img_b64\0" : "vid_b64\0";
                hb.update(tag, 8u);
                if (stream_b64_into_sha256(payload, hb)) {
                    return hb.finalize_arr();
                }
            }
        }
        CanonSha256 hr;
        const char* tag = is_img ? "img_raw\0" : "vid_raw\0";
        hr.update(tag, 8u);
        hr.update_str(trimmed);
        return hr.finalize_arr();
    }
    CanonSha256 hu;
    const char* tag = is_img ? "img_url\0" : "vid_url\0";
    hu.update(tag, 8u);
    hu.update_str(trimmed);
    return hu.finalize_arr();
}

struct ThinkingEffortV2 {
    uint8_t thinking_flag = 0u;  // 0 = unspecified, 1 = true, 2 = false
    uint8_t effort_byte = 255u;  // 1..=100, or 255 = unspecified
};

template <typename JsonT>
inline ThinkingEffortV2 normalize_thinking_and_effort_v2(const JsonT& body) {
    bool has_explicit = false;
    int en = -1;  // -1 = None, 0 = false, 1 = true
    if (body.contains("enable_thinking") && body["enable_thinking"].is_boolean()) {
        en = body["enable_thinking"].template get<bool>() ? 1 : 0;
        has_explicit = true;
    }
    if (en < 0 && body.contains("chat_template_kwargs") && body["chat_template_kwargs"].is_object()) {
        const auto& ctk = body["chat_template_kwargs"];
        if (ctk.contains("enable_thinking") && ctk["enable_thinking"].is_boolean()) {
            en = ctk["enable_thinking"].template get<bool>() ? 1 : 0;
            has_explicit = true;
        } else if (ctk.contains("thinking") && ctk["thinking"].is_boolean()) {
            en = ctk["thinking"].template get<bool>() ? 1 : 0;
            has_explicit = true;
        }
    }

    uint8_t effort = 255u;
    if (body.contains("reasoning_effort")) {
        const auto& re = body["reasoning_effort"];
        if (re.is_string()) {
            const std::string key = to_lower_ascii(trim_ascii_ws(re.template get_ref<const std::string&>()));
            if (key == "low") { effort = 50u; if (!has_explicit) en = 1; }
            else if (key == "medium") { effort = 65u; if (!has_explicit) en = 1; }
            else if (key == "high") { effort = 75u; if (!has_explicit) en = 1; }
            else if (key == "xhigh") { effort = 90u; if (!has_explicit) en = 1; }
            else if (key == "max") { effort = 100u; if (!has_explicit) en = 1; }
            else if (key == "none" || key == "off") { en = 0; }
        } else if (re.is_number_integer() && !re.is_boolean()) {
            const int64_t v = re.is_number_unsigned()
                                  ? int64_t(std::min<uint64_t>(re.template get<uint64_t>(), 1000ull))
                                  : re.template get<int64_t>();
            if (v >= 1 && v <= 100) {
                effort = uint8_t(v);
                if (!has_explicit) en = 1;
            }
        }
    }
    const uint8_t flag = (en < 0) ? 0u : (en > 0 ? 1u : 2u);
    return ThinkingEffortV2{flag, effort};
}

struct ToolChoiceNormV2 {
    std::string mode = "auto";
    std::string forced_name;
    bool parallel_tools = true;
};

template <typename JsonT>
inline ToolChoiceNormV2 normalize_tool_choice_v2(const JsonT& body) {
    ToolChoiceNormV2 out;
    if (body.contains("tool_choice")) {
        const auto& tc = body["tool_choice"];
        if (tc.is_string()) {
            const std::string s = to_lower_ascii(trim_ascii_ws(tc.template get_ref<const std::string&>()));
            if (s == "auto" || s == "none" || s == "required") out.mode = s;
        } else if (tc.is_object()) {
            const std::string t = (tc.contains("type") && tc["type"].is_string())
                                      ? tc["type"].template get<std::string>()
                                      : std::string();
            if (t == "function" && tc.contains("function") && tc["function"].is_object()) {
                const auto& fn = tc["function"];
                if (fn.contains("name") && fn["name"].is_string()) {
                    const std::string_view nm = trim_ascii_ws(fn["name"].template get_ref<const std::string&>());
                    if (!nm.empty()) {
                        out.mode = "function";
                        out.forced_name.assign(nm.data(), nm.size());
                    }
                }
            } else if (t == "auto" || t == "none" || t == "required") {
                out.mode = t;
            }
        }
    }
    if (body.contains("parallel_tool_calls") && body["parallel_tool_calls"].is_boolean()) {
        // P1-12: strict JSON boolean semantics matching Rust `Value::as_bool()` (default true).
        out.parallel_tools = body["parallel_tool_calls"].template get<bool>();
    }
    return out;
}

template <typename JsonT>
inline std::array<uint8_t, 32> canonical_tools_hash_v2(const JsonT& body, std::string_view tc_mode) {
    if (tc_mode == "none" || !body.contains("tools") || !body["tools"].is_array() || body["tools"].empty()) {
        return {};
    }
    const std::string s = canonicalize_json_v2(body["tools"]);
    std::array<uint8_t, 32> out{};
    radix_sha256(s.data(), s.size(), out.data());
    return out;
}

template <typename JsonT>
inline std::array<uint8_t, 32> canonical_rf_hash_v2(const JsonT& body) {
    if (!body.contains("response_format") || body["response_format"].is_null()) return {};
    const auto& rf = body["response_format"];
    if (rf.is_object() && rf.empty()) return {};
    const std::string s = canonicalize_json_v2(rf);
    std::array<uint8_t, 32> out{};
    radix_sha256(s.data(), s.size(), out.data());
    return out;
}

template <typename JsonT>
inline void append_canonical_tool_calls_v2(const JsonT& tcs, std::string& out) {
    if (!tcs.is_array()) {
        append_canonical_json(tcs, out);
        return;
    }
    JsonT normalized = JsonT::array();
    for (const auto& item : tcs) {
        JsonT cp = item;
        if (cp.is_object() && cp.contains("function") && cp["function"].is_object()) {
            auto& fn = cp["function"];
            if (fn.contains("arguments") && fn["arguments"].is_string()) {
                const auto& raw_args = fn["arguments"].template get_ref<const std::string&>();
                const auto parsed = nlohmann::json::parse(raw_args, nullptr, false);
                if (!parsed.is_discarded()) {
                    fn["arguments"] = canonicalize_json_v2(parsed);
                }
            }
        }
        normalized.push_back(std::move(cp));
    }
    append_canonical_json(normalized, out);
}

struct SegmentV2 {
    std::string text;
    std::vector<std::array<uint8_t, 32>> salts;
};

template <typename JsonT>
inline std::vector<SegmentV2> extract_segments_v2(const JsonT& body) {
    std::vector<SegmentV2> segs;
    if (body.contains("messages") && body["messages"].is_array()) {
        const auto& msgs = body["messages"];
        segs.reserve(msgs.size());
        for (const auto& msg : msgs) {
            if (!msg.is_object()) continue;
            SegmentV2 seg;
            const std::string role = (msg.contains("role") && msg["role"].is_string())
                                         ? msg["role"].template get<std::string>()
                                         : std::string("user");
            seg.text.append("role:");
            seg.text.append(role);
            seg.text.push_back('\n');

            if (msg.contains("name") && msg["name"].is_string()) {
                const auto& nm = msg["name"].template get_ref<const std::string&>();
                if (!nm.empty()) {
                    seg.text.append("\x1ename:");
                    seg.text.append(nm);
                    seg.text.push_back('\n');
                }
            }
            if (msg.contains("tool_call_id") && msg["tool_call_id"].is_string()) {
                const auto& id = msg["tool_call_id"].template get_ref<const std::string&>();
                if (!id.empty()) {
                    seg.text.append("\x1etool_call_id:");
                    seg.text.append(id);
                    seg.text.push_back('\n');
                }
            }
            std::string_view reasoning;
            if (msg.contains("reasoning_content") && msg["reasoning_content"].is_string()) {
                reasoning = msg["reasoning_content"].template get_ref<const std::string&>();
            }
            if (reasoning.empty() && msg.contains("reasoning") && msg["reasoning"].is_string()) {
                reasoning = msg["reasoning"].template get_ref<const std::string&>();
            }
            if (!reasoning.empty()) {
                seg.text.append("\x1ereasoning:");
                seg.text.append(reasoning);
                seg.text.push_back('\n');
            }

            if (msg.contains("content")) {
                const auto& content = msg["content"];
                if (content.is_string()) {
                    seg.text.append(content.template get_ref<const std::string&>());
                } else if (content.is_array()) {
                    for (const auto& part : content) {
                        if (!part.is_object()) {
                            append_canonical_json(part, seg.text);
                            continue;
                        }
                        const std::string_view ptype =
                            (part.contains("type") && part["type"].is_string())
                                ? std::string_view(part["type"].template get_ref<const std::string&>())
                                : std::string_view{};
                        if (ptype == "text") {
                            if (part.contains("text") && part["text"].is_string()) {
                                seg.text.append(part["text"].template get_ref<const std::string&>());
                            }
                        } else if (ptype == "image_url" || ptype == "input_image") {
                            seg.text.append("\x1eimg\n");
                            if (part.contains("image_url")) {
                                const auto& obj = part["image_url"];
                                if (obj.is_object() && obj.contains("url") && obj["url"].is_string()) {
                                    seg.salts.push_back(media_salt_v2("img", obj["url"].template get_ref<const std::string&>()));
                                } else if (obj.is_string()) {
                                    seg.salts.push_back(media_salt_v2("img", obj.template get_ref<const std::string&>()));
                                }
                            }
                        } else if (ptype == "video_url" || ptype == "input_video") {
                            seg.text.append("\x1evid\n");
                            if (part.contains("video_url")) {
                                const auto& obj = part["video_url"];
                                if (obj.is_object() && obj.contains("url") && obj["url"].is_string()) {
                                    seg.salts.push_back(media_salt_v2("vid", obj["url"].template get_ref<const std::string&>()));
                                } else if (obj.is_string()) {
                                    seg.salts.push_back(media_salt_v2("vid", obj.template get_ref<const std::string&>()));
                                }
                            }
                        } else {
                            append_canonical_json(part, seg.text);
                        }
                    }
                }
            }

            if (msg.contains("tool_calls") && msg["tool_calls"].is_array() && !msg["tool_calls"].empty()) {
                seg.text.append("\x1etool_calls:");
                append_canonical_tool_calls_v2(msg["tool_calls"], seg.text);
            }
            segs.push_back(std::move(seg));
        }
    } else if (body.contains("prompt") && body["prompt"].is_string()) {
        SegmentV2 seg;
        seg.text = body["prompt"].template get<std::string>();
        segs.push_back(std::move(seg));
    }
    return segs;
}

inline PrefixHash128 chain_hash_v2(PrefixHash128 prev, const uint8_t* chunk, size_t chunk_len,
                                    const std::vector<std::array<uint8_t, 32>>& salts) noexcept {
    CanonSha256 h;
    h.update("g2m_blk_v2\0", 11u);
    uint8_t prev_be[16];
    prev.to_be16(prev_be);
    h.update(prev_be, 16u);
    h.update_u32_be(uint32_t(chunk_len));
    if (chunk_len > 0u) h.update(chunk, chunk_len);
    h.update_u32_be(uint32_t(salts.size()));
    for (const auto& s : salts) h.update(s.data(), s.size());
    return h.finalize_u128();
}

}  // namespace canon_v2_detail

inline bool etag_matches_scheme_v2(std::string_view if_none_match,
                                   std::string_view hash_scheme,
                                   uint64_t epoch) noexcept {
    const std::string target = "\"" + std::string(hash_scheme) + "-" + std::to_string(epoch) + "\"";
    const std::string weak_target = "W/" + target;
    size_t pos = 0u;
    while (pos <= if_none_match.size()) {
        const size_t comma = if_none_match.find(',', pos);
        const size_t end = (comma == std::string_view::npos) ? if_none_match.size() : comma;
        const std::string_view tok = canon_v2_detail::trim_ascii_ws(if_none_match.substr(pos, end - pos));
        if (tok == "*" || tok == target || tok == weak_target) return true;
        if (comma == std::string_view::npos) break;
        pos = comma + 1u;
    }
    return false;
}

// Downsamples an oversized canonical binding vector strictly preserving head anchors (0, 1),
// evenly spaced stride anchors across the middle, and ALL last `tail_keep` entries (default 32),
// guaranteeing tail-24 gateway probes and tail markers are never silently dropped (P1-13).
inline std::vector<CanonPrefixBinding> downsample_canon_bindings_preserve_tail(
    const std::vector<CanonPrefixBinding>& full,
    size_t max_bindings = kMaxCanonBindingsPerReq,
    size_t tail_keep = kCanonTailPreserveBindings) {
    if (max_bindings == 0u || full.size() <= max_bindings) return full;
    const size_t n = full.size();
    const size_t eff_tail = std::min<size_t>(tail_keep, max_bindings);
    const size_t head_len = n - eff_tail;
    const size_t head_budget = max_bindings - eff_tail;

    std::vector<CanonPrefixBinding> out;
    out.reserve(max_bindings);
    if (head_budget > 0u && head_len > 0u) {
        if (head_budget == 1u) {
            out.push_back(full[0]);
        } else if (head_budget == 2u) {
            out.push_back(full[0]);
            if (head_len > 1u) out.push_back(full[1]);
        } else {
            size_t last_idx = SIZE_MAX;
            auto emit_idx = [&](size_t idx) {
                if (idx < head_len && idx != last_idx) {
                    out.push_back(full[idx]);
                    last_idx = idx;
                }
            };
            emit_idx(0u);
            if (head_len > 1u) emit_idx(1u);
            const size_t rem = head_budget - out.size();
            if (rem > 0u && head_len > 2u) {
                const size_t span = head_len - 2u;  // indices in [2 .. head_len - 1]
                if (rem == 1u) {
                    emit_idx(2u + span / 2u);
                } else {
                    __extension__ using u128_t = unsigned __int128;
                    for (size_t k = 0u; k < rem; ++k) {
                        const size_t idx = 2u + size_t((u128_t(k) * (span - 1u)) / (rem - 1u));
                        emit_idx(idx);
                    }
                }
            }
        }
    }
    for (size_t i = head_len; i < n; ++i) {
        out.push_back(full[i]);
    }
    return out;
}

struct CanonPrefixSummaryV2 {
    PrefixHash128 seed{};
    std::vector<CanonPrefixBinding> full_bindings;
    std::string tail_markers;
};

template <typename JsonT>
inline CanonPrefixSummaryV2 compute_canon_prefix_summary_v2(
    const JsonT& body,
    size_t prompt_token_count,
    uint32_t block_tokens = 256u,
    const std::vector<size_t>* seg_end_tokens = nullptr,
    size_t first_seg_start_tok = 0u,
    const std::vector<size_t>* seg_start_tokens = nullptr) {
    using namespace canon_v2_detail;
    const ThinkingEffortV2 te = normalize_thinking_and_effort_v2(body);
    const ToolChoiceNormV2 tc = normalize_tool_choice_v2(body);
    const std::vector<SegmentV2> segs = extract_segments_v2(body);
    const auto tools_hash = canonical_tools_hash_v2(body, tc.mode);
    const auto rf_hash = canonical_rf_hash_v2(body);

    CanonSha256 seed_h;
    seed_h.update("g2m_canon_v2\0", 13u);
    seed_h.update(tools_hash.data(), tools_hash.size());
    seed_h.update_u8(te.thinking_flag);
    seed_h.update_u8(te.effort_byte);
    seed_h.update(rf_hash.data(), rf_hash.size());
    const PrefixHash128 seed = seed_h.finalize_u128();

    const bool use_seg_bounds = (seg_end_tokens != nullptr && seg_end_tokens->size() == segs.size());
    const bool use_seg_starts =
        use_seg_bounds && (seg_start_tokens != nullptr && seg_start_tokens->size() == segs.size());
    uint64_t total_units = 0ull;
    if (!use_seg_bounds) {
        for (const auto& seg : segs) {
            for (unsigned char b : seg.text) total_units += uint64_t(1u + (b >> 7u));
        }
    }

    const uint32_t eff_bt = (block_tokens == 0u) ? 256u : block_tokens;
    CanonPrefixSummaryV2 summary;
    summary.seed = seed;
    auto& out = summary.full_bindings;
    out.reserve(segs.size() + (total_units / kCanonBlockUnitsV2) + 2u);

    auto push_binding = [&](PrefixHash128 key, size_t end_tok) {
        const size_t clamped = std::min(end_tok, prompt_token_count);
        const uint32_t blk_idx = (clamped == 0u) ? 0u : uint32_t((clamped - 1u) / eff_bt);
        out.push_back(CanonPrefixBinding{key, blk_idx});
    };

    const std::vector<std::array<uint8_t, 32>> no_salts;
    PrefixHash128 prev = seed;
    std::vector<uint8_t> chunk_buf;
    chunk_buf.reserve(kCanonBlockUnitsV2);
    uint32_t chunk_units = 0u;
    uint64_t cum_units = 0ull;
    size_t prev_seg_tok = std::min(first_seg_start_tok, prompt_token_count);

    for (size_t si = 0; si < segs.size(); ++si) {
        const auto& seg = segs[si];
        bool emitted_salt = false;
        const size_t seg_bytes = seg.text.size();
        const size_t seg_end_tok =
            use_seg_bounds ? std::min((*seg_end_tokens)[si], prompt_token_count) : 0u;
        const size_t seg_lo_tok =
            use_seg_starts
                ? std::min(std::max(prev_seg_tok, (*seg_start_tokens)[si]), seg_end_tok)
                : std::min(prev_seg_tok, seg_end_tok);
        const size_t seg_toks = (use_seg_bounds && seg_end_tok > seg_lo_tok) ? (seg_end_tok - seg_lo_tok) : 0u;

        auto est_end_tok = [&](size_t byte_off) -> size_t {
            if (use_seg_bounds) {
                if (seg_bytes == 0u) return seg_end_tok;
                __extension__ using u128_t = unsigned __int128;
                return seg_lo_tok + size_t((u128_t(byte_off) * seg_toks + seg_bytes - 1u) / seg_bytes);
            }
            if (total_units == 0ull) return prompt_token_count;
            __extension__ using u128_t = unsigned __int128;
            return size_t((u128_t(cum_units) * prompt_token_count + total_units - 1u) / total_units);
        };

        for (size_t bi = 0; bi < seg_bytes; ++bi) {
            const uint8_t b = static_cast<uint8_t>(seg.text[bi]);
            chunk_buf.push_back(b);
            const uint32_t u = 1u + (uint32_t(b) >> 7u);
            chunk_units += u;
            cum_units += u;
            if (chunk_units >= kCanonBlockUnitsV2) {
                const auto& salts_ref = emitted_salt ? no_salts : seg.salts;
                emitted_salt = true;
                prev = chain_hash_v2(prev, chunk_buf.data(), chunk_buf.size(), salts_ref);
                push_binding(prev, est_end_tok(bi + 1u));
                chunk_buf.clear();
                chunk_units = 0u;
            }
        }
        const auto& salts_ref = emitted_salt ? no_salts : seg.salts;
        prev = chain_hash_v2(prev, chunk_buf.data(), chunk_buf.size(), salts_ref);
        push_binding(prev, use_seg_bounds ? seg_end_tok : est_end_tok(seg_bytes));
        chunk_buf.clear();
        chunk_units = 0u;
        if (use_seg_bounds) prev_seg_tok = std::max(prev_seg_tok, seg_end_tok);
    }

    if (out.empty()) {
        push_binding(seed, prompt_token_count);
    }

    std::string& tail_markers = summary.tail_markers;
    if (tc.mode == "required") tail_markers.append("\x1etc:required");
    else if (tc.mode == "function" && !tc.forced_name.empty()) {
        tail_markers.append("\x1etc:function:");
        tail_markers.append(tc.forced_name);
    }
    if (!tc.parallel_tools && tc.mode != "none") {
        tail_markers.append("\x1eptc:false");
    }
    if (!tail_markers.empty()) {
        prev = chain_hash_v2(prev, reinterpret_cast<const uint8_t*>(tail_markers.data()),
                             tail_markers.size(), no_salts);
        push_binding(prev, prompt_token_count);
    }

    return summary;
}

template <typename JsonT>
inline std::vector<CanonPrefixBinding> compute_canon_prefix_bindings_v2(
    const JsonT& body,
    size_t prompt_token_count,
    uint32_t block_tokens = 256u,
    const std::vector<size_t>* seg_end_tokens = nullptr,
    size_t first_seg_start_tok = 0u,
    size_t max_bindings = kMaxCanonBindingsPerReq,
    const std::vector<size_t>* seg_start_tokens = nullptr) {
    auto summary = compute_canon_prefix_summary_v2(
        body, prompt_token_count, block_tokens, seg_end_tokens, first_seg_start_tok, seg_start_tokens);
    return downsample_canon_bindings_preserve_tail(summary.full_bindings, max_bindings);
}

template <typename JsonT>
inline std::vector<PrefixHash128> compute_canon_prefix_blocks_v2(const JsonT& body) {
    const auto summary = compute_canon_prefix_summary_v2(body, 0u, 256u, nullptr);
    std::vector<PrefixHash128> blocks;
    blocks.reserve(summary.full_bindings.size());
    for (const auto& b : summary.full_bindings) blocks.push_back(b.key);
    return blocks;
}

}  // namespace g2m
