// SPDX-License-Identifier: Apache-2.0
// Zero-dependency Python `json.dumps(value, ensure_ascii=False)` formatter & `raw_decode`
// first-JSON-value extractor for Mistral v15 chat templates and tool-call normalization.
// Matches Python's `json.dumps(ensure_ascii=False)` separators (", " / ": "), key insertion
// order (via nlohmann::ordered_json), shortest round-trip float repr (fixed with ".0" for
// 1e-4 <= |x| < 1e16, else d.ddde±XX with >=2-digit exponent), and strict RFC-3629 UTF-8 check.
#pragma once

#include <nlohmann/json.hpp>

#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>

namespace g2m::pyjson {

using ojson = nlohmann::ordered_json;

// Strict RFC-3629 UTF-8 validator (rejects overlong forms, surrogates U+D800..U+DFFF, >U+10FFFF).
inline bool is_valid_utf8(std::string_view s) noexcept {
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        const uint8_t b0 = static_cast<uint8_t>(s[i]);
        if (b0 < 0x80u) {
            ++i;
        } else if (b0 >= 0xC2u && b0 <= 0xDFu) {
            if (i + 1u >= n) return false;
            const uint8_t b1 = static_cast<uint8_t>(s[i + 1u]);
            if ((b1 & 0xC0u) != 0x80u) return false;
            i += 2u;
        } else if (b0 >= 0xE0u && b0 <= 0xEFu) {
            if (i + 2u >= n) return false;
            const uint8_t b1 = static_cast<uint8_t>(s[i + 1u]);
            const uint8_t b2 = static_cast<uint8_t>(s[i + 2u]);
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) return false;
            if (b0 == 0xE0u && b1 < 0xA0u) return false;  // overlong
            if (b0 == 0xEDu && b1 >= 0xA0u) return false; // UTF-16 surrogate
            i += 3u;
        } else if (b0 >= 0xF0u && b0 <= 0xF4u) {
            if (i + 3u >= n) return false;
            const uint8_t b1 = static_cast<uint8_t>(s[i + 1u]);
            const uint8_t b2 = static_cast<uint8_t>(s[i + 2u]);
            const uint8_t b3 = static_cast<uint8_t>(s[i + 3u]);
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) return false;
            if (b0 == 0xF0u && b1 < 0x90u) return false;  // overlong
            if (b0 == 0xF4u && b1 > 0x8Fu) return false;  // > U+10FFFF
            i += 4u;
        } else {
            return false;
        }
    }
    return true;
}

inline void write_float(std::string& out, double f) {
    if (std::isnan(f)) {
        out.append("NaN");
        return;
    }
    if (std::isinf(f)) {
        out.append(f > 0.0 ? "Infinity" : "-Infinity");
        return;
    }
    // Shortest round-trip scientific representation via C++17/20 Ryu `std::to_chars`.
    char sci_buf[64];
    auto [sci_end, sci_ec] = std::to_chars(sci_buf, sci_buf + sizeof(sci_buf), f, std::chars_format::scientific);
    if (sci_ec != std::errc{}) {
        char fb[64];
        const int n = std::snprintf(fb, sizeof(fb), "%.17g", f);
        if (n > 0) out.append(fb, size_t(n));
        return;
    }
    const std::string_view sci(sci_buf, size_t(sci_end - sci_buf));
    const size_t epos = sci.find('e');
    if (epos == std::string_view::npos) {
        out.append(sci);
        if (sci.find('.') == std::string_view::npos) out.append(".0");
        return;
    }
    const std::string_view mantissa = sci.substr(0, epos);
    int exponent = 0;
    const char* exp_p = sci.data() + epos + 1u;
    const char* exp_end = sci.data() + sci.size();
    if (exp_p < exp_end && *exp_p == '+') ++exp_p;  // std::from_chars rejects leading '+'
    (void)std::from_chars(exp_p, exp_end, exponent);
    // Python repr(float): positional for 1e-4 <= |x| < 1e16 (and ±0.0 which has exponent==0),
    // with trailing ".0" when the positional form has no decimal point.
    if (exponent >= -4 && exponent < 16) {
        char fix_buf[64];
        auto [fix_end, fix_ec] = std::to_chars(fix_buf, fix_buf + sizeof(fix_buf), f, std::chars_format::fixed);
        if (fix_ec == std::errc{}) {
            const std::string_view fix(fix_buf, size_t(fix_end - fix_buf));
            out.append(fix);
            if (fix.find('.') == std::string_view::npos) out.append(".0");
            return;
        }
    }
    // Scientific form `mantissa + "e" + sign + >=2-digit exponent` (e.g. 1e-07, 1e+16, -1.5e-07).
    out.append(mantissa);
    out.push_back('e');
    out.push_back(exponent < 0 ? '-' : '+');
    const int abs_exp = exponent < 0 ? -exponent : exponent;
    char ebuf[16];
    const int en = std::snprintf(ebuf, sizeof(ebuf), "%02d", abs_exp);
    if (en > 0) out.append(ebuf, size_t(en));
}

inline void write_string(std::string& out, std::string_view s, bool strict_utf8 = true) {
    if (strict_utf8 && !is_valid_utf8(s)) {
        throw std::invalid_argument("pyjson: invalid UTF-8 in string");
    }
    out.push_back('"');
    const size_t n = s.size();
    size_t i = 0;
    while (i < n) {
        const uint8_t b0 = static_cast<uint8_t>(s[i]);
        if (b0 < 0x80u) {
            switch (b0) {
                case '"':  out.append("\\\""); break;
                case '\\': out.append("\\\\"); break;
                case '\n': out.append("\\n");  break;
                case '\r': out.append("\\r");  break;
                case '\t': out.append("\\t");  break;
                case '\b': out.append("\\b");  break;
                case '\f': out.append("\\f");  break;
                default:
                    if (b0 < 0x20u) {
                        char ub[8];
                        std::snprintf(ub, sizeof(ub), "\\u%04x", unsigned(b0));
                        out.append(ub, 6u);
                    } else {
                        out.push_back(static_cast<char>(b0));
                    }
                    break;
            }
            ++i;
            continue;
        }
        // Multi-byte UTF-8 sequence (already validated when strict_utf8 == true).
        size_t seq_len = 0;
        if (b0 >= 0xC2u && b0 <= 0xDFu && i + 1u < n &&
            (static_cast<uint8_t>(s[i + 1u]) & 0xC0u) == 0x80u) {
            seq_len = 2u;
        } else if (b0 >= 0xE0u && b0 <= 0xEFu && i + 2u < n) {
            const uint8_t b1 = static_cast<uint8_t>(s[i + 1u]);
            const uint8_t b2 = static_cast<uint8_t>(s[i + 2u]);
            if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u &&
                !(b0 == 0xE0u && b1 < 0xA0u) && !(b0 == 0xEDu && b1 >= 0xA0u)) {
                seq_len = 3u;
            }
        } else if (b0 >= 0xF0u && b0 <= 0xF4u && i + 3u < n) {
            const uint8_t b1 = static_cast<uint8_t>(s[i + 1u]);
            const uint8_t b2 = static_cast<uint8_t>(s[i + 2u]);
            const uint8_t b3 = static_cast<uint8_t>(s[i + 3u]);
            if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u &&
                !(b0 == 0xF0u && b1 < 0x90u) && !(b0 == 0xF4u && b1 > 0x8Fu)) {
                seq_len = 4u;
            }
        }
        if (seq_len > 0u) {
            out.append(s.data() + i, seq_len);
            i += seq_len;
        } else {
            out.append("\xEF\xBF\xBD", 3u);  // U+FFFD replacement when strict_utf8 == false
            ++i;
        }
    }
    out.push_back('"');
}

template <typename JsonT>
inline void write_value(std::string& out, const JsonT& v, bool strict_utf8 = true) {
    using vt = typename JsonT::value_t;
    switch (v.type()) {
        case vt::null:
            out.append("null");
            break;
        case vt::boolean:
            out.append(v.template get<bool>() ? "true" : "false");
            break;
        case vt::number_integer: {
            char buf[32];
            const int64_t val = v.template get<int64_t>();
            auto [end, ec] = std::to_chars(buf, buf + sizeof(buf), val);
            if (ec == std::errc{}) out.append(buf, size_t(end - buf));
            break;
        }
        case vt::number_unsigned: {
            char buf[32];
            const uint64_t val = v.template get<uint64_t>();
            auto [end, ec] = std::to_chars(buf, buf + sizeof(buf), val);
            if (ec == std::errc{}) out.append(buf, size_t(end - buf));
            break;
        }
        case vt::number_float:
            write_float(out, v.template get<double>());
            break;
        case vt::string:
            write_string(out, v.template get_ref<const std::string&>(), strict_utf8);
            break;
        case vt::array: {
            out.push_back('[');
            bool first = true;
            for (const auto& item : v) {
                if (!first) out.append(", ");
                first = false;
                write_value(out, item, strict_utf8);
            }
            out.push_back(']');
            break;
        }
        case vt::object: {
            out.push_back('{');
            bool first = true;
            for (auto it = v.begin(); it != v.end(); ++it) {
                if (!first) out.append(", ");
                first = false;
                write_string(out, it.key(), strict_utf8);
                out.append(": ");
                write_value(out, it.value(), strict_utf8);
            }
            out.push_back('}');
            break;
        }
        default:
            out.append("null");
            break;
    }
}

template <typename JsonT>
inline std::string dumps(const JsonT& v, bool strict_utf8 = true) {
    std::string out;
    write_value(out, v, strict_utf8);
    return out;
}

// Extracts the first complete JSON value from `text` (matching Python `JSONDecoder.raw_decode`
// after skipping leading ASCII whitespace), drops any trailing garbage, and formats it with
// `pyjson::dumps`. Returns "{}" when empty, or trimmed `text` when not valid JSON.
inline std::string first_json_value(std::string_view text) {
    auto is_ws = [](char c) noexcept {
        return c == ' ' || c == '\t' || c == '\n' || c == '\r';
    };
    size_t lo = 0;
    while (lo < text.size() && is_ws(text[lo])) ++lo;
    std::string_view trimmed = text.substr(lo);
    if (trimmed.empty()) return "{}";

    auto trim_end = [&](std::string_view sv) -> std::string {
        size_t hi = sv.size();
        while (hi > 0 && is_ws(sv[hi - 1u])) --hi;
        return std::string(sv.substr(0, hi));
    };

    const char c0 = trimmed[0];
    size_t end_pos = 0;
    if (c0 == '{' || c0 == '[') {
        int depth = 0;
        bool in_str = false;
        bool esc = false;
        for (size_t i = 0; i < trimmed.size(); ++i) {
            const char ch = trimmed[i];
            if (in_str) {
                if (esc) {
                    esc = false;
                } else if (ch == '\\') {
                    esc = true;
                } else if (ch == '"') {
                    in_str = false;
                }
            } else {
                if (ch == '"') {
                    in_str = true;
                } else if (ch == '{' || ch == '[') {
                    ++depth;
                } else if (ch == '}' || ch == ']') {
                    --depth;
                    if (depth == 0) {
                        end_pos = i + 1u;
                        break;
                    }
                    if (depth < 0) break;
                }
            }
        }
    } else if (c0 == '"') {
        bool esc = false;
        for (size_t i = 1; i < trimmed.size(); ++i) {
            const char ch = trimmed[i];
            if (esc) {
                esc = false;
            } else if (ch == '\\') {
                esc = true;
            } else if (ch == '"') {
                end_pos = i + 1u;
                break;
            }
        }
    } else {
        size_t i = 0;
        while (i < trimmed.size() && !is_ws(trimmed[i]) &&
               trimmed[i] != ',' && trimmed[i] != '}' && trimmed[i] != ']' &&
               trimmed[i] != ':' && trimmed[i] != '{' && trimmed[i] != '[' && trimmed[i] != '"') {
            ++i;
        }
        end_pos = i;
    }

    if (end_pos > 0u) {
        const std::string_view prefix = trimmed.substr(0, end_pos);
        ojson parsed = ojson::parse(prefix.begin(), prefix.end(), nullptr, /*allow_exceptions=*/false);
        if (!parsed.is_discarded()) {
            return dumps(parsed, /*strict_utf8=*/false);
        }
    }
    return trim_end(trimmed);
}

// Normalizes a JSON string via `pyjson::dumps(json.loads(s))`, returning "{}" for empty
// and `s` verbatim when not valid JSON (matches yage `chat::normalize_json`).
inline std::string normalize_json_str(std::string_view s) {
    if (s.empty()) return "{}";
    ojson parsed = ojson::parse(s.begin(), s.end(), nullptr, /*allow_exceptions=*/false);
    if (!parsed.is_discarded()) {
        return dumps(parsed, /*strict_utf8=*/false);
    }
    return std::string(s);
}

}  // namespace g2m::pyjson
