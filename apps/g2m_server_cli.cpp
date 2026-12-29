// g2m_server_cli.cpp: Model-agnostic CLI argument parser, env helpers, and JSON utilities
// compiled into libg2m_server_frontend.a (ZERO model-specific dependencies).
#include "g2m/serving_frontend.hpp"
#include "g2m/mme_selector_guards.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

namespace g2m {

int server_env_int(const char* name, int def) {
    const char* s = std::getenv(name);
    return (s && *s) ? std::atoi(s) : def;
}

int64_t server_env_int64(const char* name, int64_t def) {
    const char* s = std::getenv(name);
    return (s && *s) ? std::atoll(s) : def;
}

std::string server_env_str(const char* name, const char* def) {
    const char* s = std::getenv(name);
    return (s && *s) ? std::string(s) : std::string(def);
}

double server_env_double(const char* name, double def) {
    const char* s = std::getenv(name);
    return (s && *s) ? std::atof(s) : def;
}

void append_json_escaped_ascii(std::string& dst, std::string_view s) {
    static constexpr char kHex[] = "0123456789abcdef";
    auto append_u16 = [&](uint16_t v) {
        char buf[6] = {'\\', 'u', kHex[(v >> 12) & 0xf], kHex[(v >> 8) & 0xf], kHex[(v >> 4) & 0xf], kHex[v & 0xf]};
        dst.append(buf, 6);
    };
    const size_t n = s.size();
    size_t i = 0;
    while (i < n) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c >= 0x20 && c < 0x7f) {
            if (c == '"') dst.append("\\\"", 2);
            else if (c == '\\') dst.append("\\\\", 2);
            else dst.push_back(char(c));
            ++i;
        } else if (c < 0x20) {
            switch (c) {
                case '\b': dst.append("\\b", 2); break;
                case '\f': dst.append("\\f", 2); break;
                case '\n': dst.append("\\n", 2); break;
                case '\r': dst.append("\\r", 2); break;
                case '\t': dst.append("\\t", 2); break;
                default: append_u16(c); break;
            }
            ++i;
        } else {
            uint32_t cp = 0xFFFDu;
            size_t adv = 1;
            if ((c & 0xE0) == 0xC0 && i + 1 < n) {
                cp = ((c & 0x1Fu) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3Fu);
                adv = 2;
            } else if ((c & 0xF0) == 0xE0 && i + 2 < n) {
                cp = ((c & 0x0Fu) << 12) | ((static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 6) |
                     (static_cast<unsigned char>(s[i + 2]) & 0x3Fu);
                adv = 3;
            } else if ((c & 0xF8) == 0xF0 && i + 3 < n) {
                cp = ((c & 0x07u) << 18) | ((static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 12) |
                     ((static_cast<unsigned char>(s[i + 2]) & 0x3Fu) << 6) |
                     (static_cast<unsigned char>(s[i + 3]) & 0x3Fu);
                adv = 4;
            }
            if (cp <= 0xFFFFu) {
                append_u16(uint16_t(cp));
            } else if (cp <= 0x10FFFFu) {
                cp -= 0x10000u;
                append_u16(uint16_t(0xD800u | (cp >> 10)));
                append_u16(uint16_t(0xDC00u | (cp & 0x3FFu)));
            } else {
                append_u16(0xFFFDu);
            }
            i += adv;
        }
    }
}

namespace {

bool parse_strict_int(const char* s, int& out) {
    if (!s || *s == '\0') return false;
    errno = 0;
    char* end = nullptr;
    const long v = std::strtol(s, &end, 10);
    if (errno == ERANGE || end == s || *end != '\0') return false;
    if (v < std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max()) return false;
    out = static_cast<int>(v);
    return true;
}

bool parse_strict_int64(const char* s, int64_t& out) {
    if (!s || *s == '\0') return false;
    errno = 0;
    char* end = nullptr;
    const long long v = std::strtoll(s, &end, 10);
    if (errno == ERANGE || end == s || *end != '\0') return false;
    out = static_cast<int64_t>(v);
    return true;
}

bool parse_strict_double(const char* s, double& out) {
    if (!s || *s == '\0') return false;
    errno = 0;
    char* end = nullptr;
    const double v = std::strtod(s, &end);
    if (errno == ERANGE || end == s || *end != '\0' || !std::isfinite(v)) return false;
    out = v;
    return true;
}

bool parse_strict_bool01(const char* s, bool& out) {
    if (!s) return false;
    if (s[0] == '0' && s[1] == '\0') { out = false; return true; }
    if (s[0] == '1' && s[1] == '\0') { out = true; return true; }
    return false;
}

}  // namespace

std::vector<int> parse_modules(const std::string& s) {
    if (s.empty()) {
        throw std::invalid_argument("empty module list");
    }
    std::vector<int> out;
    std::unordered_set<int> seen;
    size_t start = 0;
    while (true) {
        const size_t comma = s.find(',', start);
        const std::string tok = (comma == std::string::npos) ? s.substr(start) : s.substr(start, comma - start);
        int mod_id = -1;
        if (!parse_strict_int(tok.c_str(), mod_id) || mod_id < 0 || mod_id >= 64) {
            throw std::invalid_argument("invalid module id '" + tok + "' (expected integer in [0, 63])");
        }
        if (!seen.insert(mod_id).second) {
            throw std::invalid_argument("duplicate module id " + std::to_string(mod_id));
        }
        out.push_back(mod_id);
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return out;
}

int round_bucket(int max_slot_plus_1, int slots_per_rank) {
    const int max_b = (slots_per_rank <= 1) ? 1
                    : (slots_per_rank <= 2) ? 2
                    : (slots_per_rank <= 4) ? 4
                    : (slots_per_rank <= 8) ? 8
                    : (slots_per_rank <= 16) ? 16
                    : (slots_per_rank <= 32) ? 32 : 64;
    if (max_slot_plus_1 <= 1) return 1;
    if (max_slot_plus_1 <= 2) return std::min(2, max_b);
    if (max_slot_plus_1 <= 4) return std::min(4, max_b);
    if (max_slot_plus_1 <= 8) return std::min(8, max_b);
    if (max_slot_plus_1 <= 16) return std::min(16, max_b);
    if (max_slot_plus_1 <= 32) return std::min(32, max_b);
    return max_b;
}

bool parse_server_args(int argc, char** argv, ServerArgs& args, int& exit_code) {
    exit_code = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-h" || a == "--help") {
            std::printf(
                "Usage: %s [OPTIONS]\n"
                "\n"
                "GaudiRun (g2m_server) - Standalone C++20 OpenAI inference server for Intel Gaudi2.\n"
                "\n"
                "Core paths & topology:\n"
                "  --arch auto|dsv41|mistral5     Model architecture selector (default: auto)\n"
                "  --modules LIST                 Comma-separated Gaudi2 module IDs (default: 0,1,2,3,4,5,6,7)\n"
                "  --ckpt DIR                     Model checkpoint directory (tokenizer + metadata)\n"
                "  --weights DIR                  Packed .g2w weight shards or file\n"
                "  --engram-meta FILE             Auxiliary lookup metadata binary (model-specific)\n"
                "  --mme-desc, --mme-desc-dir DIR Captured MME descriptor directory (default: ./mme_descs)\n"
                "  --scal-cfg FILE                SCAL config JSON (auto-discovers tools/scal-g2m.json)\n"
                "  --tpc-dir DIR                  Compiled TPC .o directory (auto-discovers ../tpc, ./tpc, build/tpc)\n"
                "  --sram-code-pool-kb N          SRAM TPC code pool in KiB [0..2560] (default: 0)\n"
                "  --hcl-fp32                     Legacy alias for --comm-rs-fp32 1 (FP32 MoE collectives)\n"
                "  --comm-rs-fp32 0|1             Orthogonal FP32 MoE RS/AR collectives (default: 1 on 8-card EP8, 0 on <=4-card)\n"
                "  --pf-tbo 0|1                   8-card Fence 59 2x1024 half-layer Prefill TBO (default: 0; Fail-Closed on 4c/TP4)\n"
                "  --comm-backend auto|native|native-arc|native-host|hcl  Collective transport backend (default: auto [dsv41: native for 4c & 8c; mistral5: native for TP4, hcl otherwise])\n"
                "  --tp-size N                    Dense TP degree override: 0(auto), 1, 2, 4 (default: 0)\n"
                "  --ep8-dyn-replicas N           Dynamic EP replica count: -1(auto), 0, 4, 8\n"
                "  --eplb-trickle 0|1             Background micro-drip EPLB P2P expert migration with A+S staging (default: 0)\n"
                "  --pf-hilo-mask MASK            Prefill selective HiLo bitmask [0..63] (default: 15)\n"
                "  --pf-w2-1pass 0|1              Prefill MoE W2 single-pass FP8 (default: 0)\n"
                "  --route3b 0|1                  Indexer F32 block-max128 + L20 threshold pruning (default: 0)\n"
                "  --route3b-l20-only 0|1         Restrict indexer block-max128 tail writes to L20 (default: 1)\n"
                "  --route1c 0|1                  Persistent FP8_143+F32 k_scale (132 B/row) indexer (default: 0)\n"
                "  --pf-idx-fp8 0|1               FP8_152 dual-scale prefill indexer (default: 0)\n"
                "  --pf-att-sp-dedup 0|1          4-card sequence-parallel attention zero-drain subplan dedup (default: 1)\n"
                "  --dsv41-mme-merge 0|1          Safe static DSV4.1 DirectPlan MME merge (default: 1)\n"
                "  --dyn-ovf-batch 0|1            W2HiLo cap256 + batched overflow + LPT A/B scheduling (default: 1)\n"
                "  --mme-splitk 0|1               Deterministic 2-slot FP32 fused Split-K (default: 0)\n"
                "  --moe-w2-wht64 0|1             WHT-64 1-Pass FP8_143 MoE W2 rotation (default: 0)\n"
                "  --moe-w2-wht32 0|1             WHT-32 (rot=2) 1-Pass FP8_143 MoE W2 for TP8 F_loc=288 (default: 0)\n"
                "  --moe-w2-wht64-scope hbm|all40 WHT layer scope: HBM layers only or all 40L (alias: --moe-w2-wht-scope, default: hbm)\n"
                "  --moe-w2-wht64-hilo-keep SPEC  Layers kept on W2HiLo (CSV/ranges/hex, alias: --moe-w2-wht-hilo-keep, default: empty)\n"
                "  --pf-idx-zero-survivor 0|1     1M Indexer zero-survivor early exit (default: 1)\n"
                "  --dense-hilo-layers SPEC       Symmetric 40L Dense HiLo precision overrides (default: empty)\n"
                "  --sq-calib PATH                Offline SmoothQuant static-fold calibration JSON (default: empty)\n"
                "  --epilogue-f8-fuse 0|1         Fused pre-norm 1-Pass FP8 epilogue (default: 0)\n"
                "  --rdec-surplus 0|1             Long-context (120K+) decode-row ladder & surplus HBM auto-sizing (default: 1)\n"
                "  --c1-attn-short-4k 0|1         Fused linear short-context single-stream attention (default: 1)\n"
                "  --engram-l1-prelaunch 0|1      Draft-to-Verify host lookup L1 pre-launch (default: 1)\n"
                "  --draft-tp-moe 0|1             3-layer speculative draft TP-MME MoE (default: 0)\n"
                "  --dp-length-aware 0|1          Length-aware DP rank placement (default: 0)\n"
                "  --lmhead-bounded-cert 0|1      Enable Cauchy-Schwarz BoundedW8A8 lm_head BF16 cert fallback (default: 0)\n"
                "  --moe-fp8-143 auto|0|1         MoE FP8_143 + W2 HiLo precision override (default: auto)\n"
                "\n"
                "Host table cache (auxiliary lookup tables, model-specific, optional):\n"
                "  --engram-pack PATH             Optional compact single-file lookup table\n"
                "  --engram-residency MODE        Host RAM residency: auto|off|prewarm|mlock|mlock-strict (default: auto)\n"
                "  --engram-residency-reserve-gb N  Reserve host RAM headroom in GiB (default: 32)\n"
                "  --engram-min-residency F       Watchdog mincore() rewarm threshold [0..1] (default: 0.95)\n"
                "  --engram-cache-gb F            Tiered row cache total host RAM budget in GiB (default: 0)\n"
                "  --engram-cache-share 0|1       Share tiered row cache across ranks via MAP_SHARED (default: 1)\n"
                "  --engram-io-engine MODE        NVMe IO engine: auto|uring|pread (default: auto)\n"
                "  --engram-direct-io MODE        O_DIRECT mode: auto|on|off (default: auto)\n"
                "  --engram-io-qd N               Per-worker io_uring queue depth [0..256] (0=auto, default: 0)\n"
                "\n"
                "Serving & context:\n"
                "  --host ADDR                    Bind address (default: 0.0.0.0)\n"
                "  --port PORT                    HTTP listen port (default: 8080)\n"
                "  --model-name NAME              Served OpenAI model ID\n"
                "  --api-key KEY                  Optional Bearer API key (or G2M_API_KEY env)\n"
                "  --profile interactive|throughput  Serving topology profile (default: interactive)\n"
                "  --max-seq-len N                Max context length, up to 1048576 (default: 32768)\n"
                "  --max-prefill N                Non-SP4 prefill chunk cap [2..256] (default: 256; DSV4.1 SP4 auto-scales to 2048/rank)\n"
                "  --max-slots N                  Max concurrent slots per rank [1..%d] (default: %d)\n"
                "  --max-queue N                  Max pending HTTP requests in queue (default: 64)\n"
                "  --default-max-tokens N         Default completion token limit (default: 32768)\n"
                "  --keepalive-sec N              SSE keepalive comment interval in seconds (default: 10)\n"
                "  --coalesce-ms N                Scheduler batch coalescing window in ms (default: 2)\n"
                "  --chunk-active-slice-toks N    Active prefill chunk slice cap (0 = auto)\n"
                "  --prefill-bypass-max-delta N   Max uncached tokens for active_prefill HoL bypass (0=off, default: 512)\n"
                "  --prefill-aging-sec N          SRPT anti-starvation aging threshold in seconds (default: 15)\n"
                "  --prefill-bypass-quota N       Max short HoL bypasses per active_prefill slice (default: 4)\n"
                "  --hybrid-batch auto|0|1        Fused decode+prefill hybrid step (default: auto [8c DP8 interactive: 1, throughput/4c: 0])\n"
                "  --max-decompress-mb N          HTTP payload / gzip / zstd decompression cap [1..512] (default: 64)\n"
                "\n"
                "Speculative decoding & guided output:\n"
                "  --drafter none|dspark|dfly2    Speculative drafter selector\n"
                "  --dspark / --no-dspark         Enable or disable built-in speculative drafter\n"
                "  --dfly2-dir DIR                External drafter weight directory\n"
                "  --dfly2-topk N                 External drafter top-k candidates (default: 3)\n"
                "  --smart-dyn-k MODE             Adaptive speculation: auto|off|fixed1..fixed6 (default: auto)\n"
                "  --c1-tree-mode MODE            Single-stream tree mode: auto|n6|n8|n12|fixed6|fixed8|fixed12\n"
                "  --fb128-mode auto|f2           Folded high-concurrency bucket mode (default: auto)\n"
                "  --prompt-lookup 0|1            Suffix-matching Prompt Lookup (default: 1)\n"
                "  --guided-decoding 0|1          Guided JSON/Schema/Tool FSM (default: 1)\n"
                "  --m5-draft-vocab-limit N       MTP draft FP8 lm_head vocab prefix limit (0=full, default: 0)\n"
                "\n"
                "KV cache & prefix reuse:\n"
                "  --kv-paged 0|1                 Paged KV + host-RAM offload toggle (default: auto)\n"
                "  --host-kv-hbm-rows N           Per-slot hot HBM rows (power of 2 >= 1024; model-validated)\n"
                "  --kv-trace FILE                Diagnostic KV trace output file (default: off)\n"
                "  --prefix-cache-mb N            In-RAM /dev/shm radix prefix cache budget in MiB\n"
                "  --prefix-shm-name NAME         POSIX shm segment name for prefix cache\n"
                "  --prefix-peer-shm NAME         Mount peer read-only prefix shm segment (repeatable)\n"
                "  --no-prefix-peer-auto          Disable automatic peer shm discovery\n"
                "  --prefix-disk-dir DIR          Persistent NVMe L2 prefix cache directory\n"
                "  --prefix-disk-max-mb N         Max NVMe L2 cache size in MiB (default: 16384)\n"
                "  --prefix-disk-async 0|1        Async NVMe L2 writes (default: 1)\n"
                "  --prefix-disk-io-threads N     NVMe L2 IO thread count [1..16] (default: 4)\n"
                "  --prefix-disk-fp-salt STR      Model-fingerprint salt for prefix disk cache\n"
                "  --prefix-async-snapshot 0|1    Offload prefix snapshot checksum/NVMe finalization off decode loop (default: 1)\n"
                "  --prefix-think-snapshot MODE   Mid-decode </think> snapshot policy: auto|always|off (default: auto)\n"
                "  --prefix-post-decode-snapshot 0|1  Capture post-decode prefix snapshots on stream completion (default: 1)\n"
                "\n"
                "Multimodal sidecar:\n"
                "  --vision-endpoint URL          Vision endpoint: unix:///..., http://host:port, or hpu[:///path]\n"
                "  --vision-fallback-endpoint URL Automatic fallback vision sidecar endpoint\n"
                "  --vision-hpu-mode MODE         HPU vision memory mode: auto|resident|stream (default: auto)\n"
                "  --vision-meta-cache-mb N       Issue #9 vision metadata cache MiB (default: 16; 0=off)\n"
                "  --video-decoder MODE           Video decode backend: auto|libav|pyav (default: auto)\n"
                "  --bias-vl FILE                 Optional vision routing bias file\n"
                "  --vision-timeout-ms N          Vision sidecar request timeout in ms (default: 180000)\n"
                "\n"
                "Reliability, diagnostics & shutdown:\n"
                "  --flight-recorder FILE         Flight recorder ring-buffer dump path\n"
                "  --circuit-breaker              Enable degeneration loop circuit breaker\n"
                "  --cb-max-cycles N              Circuit breaker max repetition cycles (default: 3)\n"
                "  --cb-min-span N                Circuit breaker min span tokens (default: 32)\n"
                "  --cb-max-nudges N              Circuit breaker max nudges before stop (default: 0)\n"
                "  --cb-snapshot FILE             Circuit breaker snapshot dump path\n"
                "  --shutdown-timeout-sec N       Graceful device teardown timeout [1..120] (default: 30)\n"
                "  --roce-sysfs-dir DIR           InfiniBand/RoCE sysfs root (default: /sys/class/infiniband)\n"
                "  --server-role ROLE             Server telemetry role: prod|bench|staging (default: prod)\n"
                "  -h, --help                     Show this help message and exit\n",
                argv[0], kFrontendMaxSlotsPerRank, kFrontendDefaultSlotsPerRank);
            exit_code = 0;
            return false;
        }
        auto require_val = [&](const char* flag_name, const char* hint = "a value") -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "FATAL: %s requires %s\n", flag_name, hint);
                exit_code = 2;
                return nullptr;
            }
            return argv[++i];
        };
        auto parse_int_flag = [&](const char* flag_name, int& dst, int lo, int hi) -> bool {
            const char* raw = require_val(flag_name, "an integer");
            if (!raw) return false;
            int v = 0;
            if (!parse_strict_int(raw, v) || v < lo || v > hi) {
                std::fprintf(stderr, "FATAL: invalid %s '%s' (expected integer in [%d, %d])\n",
                             flag_name, raw, lo, hi);
                exit_code = 2;
                return false;
            }
            dst = v;
            return true;
        };
        auto parse_i64_flag = [&](const char* flag_name, int64_t& dst, int64_t lo, int64_t hi) -> bool {
            const char* raw = require_val(flag_name, "an integer");
            if (!raw) return false;
            int64_t v = 0;
            if (!parse_strict_int64(raw, v) || v < lo || v > hi) {
                std::fprintf(stderr, "FATAL: invalid %s '%s' (expected integer in [%lld, %lld])\n",
                             flag_name, raw, static_cast<long long>(lo), static_cast<long long>(hi));
                exit_code = 2;
                return false;
            }
            dst = v;
            return true;
        };
        auto parse_bool01_flag = [&](const char* flag_name, bool& dst) -> bool {
            const char* raw = require_val(flag_name, "0 or 1");
            if (!raw) return false;
            if (!parse_strict_bool01(raw, dst)) {
                std::fprintf(stderr, "FATAL: invalid %s '%s' (expected 0 or 1)\n", flag_name, raw);
                exit_code = 2;
                return false;
            }
            return true;
        };

        if (a == "--arch") {
            const char* raw = require_val("--arch", "auto|dsv41|mistral5");
            if (!raw) return false;
            std::string v = raw;
            for (char& c : v) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (v != "auto" && v != "dsv41" && v != "mistral5") {
                std::fprintf(stderr, "FATAL: invalid --arch '%s' (expected auto|dsv41|mistral5)\n", v.c_str());
                exit_code = 2;
                return false;
            }
            args.arch = v;
        }
        else if (a == "--modules") {
            const char* raw = require_val("--modules", "comma-separated module IDs");
            if (!raw) return false;
            try {
                args.modules = parse_modules(raw);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "FATAL: invalid --modules '%s': %s\n", raw, e.what());
                exit_code = 2;
                return false;
            }
        }
        else if (a == "--weights") {
            const char* raw = require_val("--weights", "a path");
            if (!raw) return false;
            args.weight_dir = raw;
        }
        else if (a == "--ckpt") {
            const char* raw = require_val("--ckpt", "a directory");
            if (!raw) return false;
            args.ckpt_dir = raw;
        }
        else if (a == "--engram-meta") {
            const char* raw = require_val("--engram-meta", "a file path");
            if (!raw) return false;
            args.engram_meta = raw;
        }
        else if (a == "--engram-pack") {
            const char* raw = require_val("--engram-pack", "a path");
            if (!raw) return false;
            args.table_cache.pack_path = raw;
        }
        else if (a == "--engram-residency") {
            const char* raw = require_val("--engram-residency", "auto|off|prewarm|mlock|mlock-strict");
            if (!raw) return false;
            std::string v = raw;
            for (char& c : v) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (v != "auto" && v != "off" && v != "prewarm" && v != "mlock" && v != "mlock-strict" &&
                v != "mlock_strict") {
                std::fprintf(stderr, "FATAL: invalid --engram-residency '%s'\n", v.c_str());
                exit_code = 2;
                return false;
            }
            args.table_cache.residency = v;
        }
        else if (a == "--engram-residency-reserve-gb") {
            if (!parse_int_flag("--engram-residency-reserve-gb", args.table_cache.residency_reserve_gb, 0, 1048576))
                return false;
        }
        else if (a == "--engram-min-residency") {
            const char* raw = require_val("--engram-min-residency", "a finite value in [0, 1]");
            if (!raw) return false;
            double v = 0.0;
            if (!parse_strict_double(raw, v) || v < 0.0 || v > 1.0) {
                std::fprintf(stderr, "FATAL: --engram-min-residency '%s' must be a finite number in [0, 1]\n", raw);
                exit_code = 2;
                return false;
            }
            args.table_cache.min_residency = v;
        }
        else if (a == "--engram-cache-gb") {
            const char* raw = require_val("--engram-cache-gb", "a finite value >= 0");
            if (!raw) return false;
            double v = 0.0;
            if (!parse_strict_double(raw, v) || v < 0.0) {
                std::fprintf(stderr, "FATAL: --engram-cache-gb '%s' must be a finite number >= 0\n", raw);
                exit_code = 2;
                return false;
            }
            args.table_cache.cache_gb = v;
        }
        else if (a == "--engram-cache-share") {
            if (!parse_bool01_flag("--engram-cache-share", args.table_cache.cache_share)) return false;
        }
        else if (a == "--engram-io-engine") {
            const char* raw = require_val("--engram-io-engine", "auto|uring|pread");
            if (!raw) return false;
            std::string v = raw;
            for (char& c : v) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (v != "auto" && v != "uring" && v != "pread") {
                std::fprintf(stderr, "FATAL: invalid --engram-io-engine '%s'\n", v.c_str());
                exit_code = 2;
                return false;
            }
            args.table_cache.io_engine = v;
        }
        else if (a == "--engram-direct-io") {
            const char* raw = require_val("--engram-direct-io", "auto|on|off");
            if (!raw) return false;
            std::string v = raw;
            for (char& c : v) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (v != "auto" && v != "on" && v != "off") {
                std::fprintf(stderr, "FATAL: invalid --engram-direct-io '%s'\n", v.c_str());
                exit_code = 2;
                return false;
            }
            args.table_cache.direct_io = v;
        }
        else if (a == "--engram-io-qd") {
            if (!parse_int_flag("--engram-io-qd", args.table_cache.io_qd, 0, 256)) return false;
        }
        else if (a == "--mme-desc" || a == "--mme-desc-dir") {
            const char* raw = require_val(a.c_str(), "a directory");
            if (!raw) return false;
            args.mme_desc_dir = raw;
        }
        else if (a == "--scal-cfg") {
            const char* raw = require_val("--scal-cfg", "a file path");
            if (!raw) return false;
            args.scal_cfg = raw;
        }
        else if (a == "--tpc-dir") {
            const char* raw = require_val("--tpc-dir", "a directory");
            if (!raw) return false;
            args.tpc_obj_dir = raw;
        }
        else if (a == "--dfly2-dir") {
            const char* raw = require_val("--dfly2-dir", "a directory");
            if (!raw) return false;
            args.dfly2_dir = raw;
        }
        else if (a == "--dfly2-topk") {
            if (!parse_int_flag("--dfly2-topk", args.dfly2_topk, 1, 64)) return false;
        }
        else if (a == "--drafter") {
            const char* raw = require_val("--drafter", "none|dspark|dfly2");
            if (!raw) return false;
            std::string d = raw;
            for (char& c : d) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (d == "none") { args.dspark = false; args.dfly2_dir.clear(); }
            else if (d == "dspark") { args.dspark = true; args.dfly2_dir.clear(); }
            else if (d == "dfly2") { args.dspark = true; if (args.dfly2_dir.empty()) args.dfly2_dir = "/dev/shm/g2m/dfly2_ep8"; }
            else {
                std::fprintf(stderr, "FATAL: invalid --drafter '%s' (expected none|dspark|dfly2)\n", raw);
                exit_code = 2;
                return false;
            }
        }
        else if (a == "--host") {
            const char* raw = require_val("--host", "an address");
            if (!raw) return false;
            args.host = raw;
        }
        else if (a == "--port") {
            if (!parse_int_flag("--port", args.port, 1, 65535)) return false;
        }
        else if (a == "--model-name") {
            const char* raw = require_val("--model-name", "a model name");
            if (!raw) return false;
            args.served_name = raw;
        }
        else if (a == "--api-key") {
            const char* raw = require_val("--api-key", "an API key");
            if (!raw) return false;
            args.api_key = raw;
        }
        else if (a == "--max-seq-len") {
            if (!parse_int_flag("--max-seq-len", args.max_seq_len, 1, 1048576)) return false;
        }
        else if (a == "--max-prefill") {
            if (!parse_int_flag("--max-prefill", args.max_prefill, 1, 65536)) return false;
        }
        else if (a == "--max-slots") {
            if (!parse_int_flag("--max-slots", args.max_slots, 1, kFrontendMaxSlotsPerRank)) return false;
        }
        else if (a == "--max-queue") {
            if (!parse_int_flag("--max-queue", args.max_queue, 0, 1000000)) return false;
            args.max_queue_set = true;
        }
        else if (a == "--default-max-tokens") {
            if (!parse_int_flag("--default-max-tokens", args.default_max_tokens, 1, 1048576)) return false;
        }
        else if (a == "--keepalive-sec") {
            if (!parse_int_flag("--keepalive-sec", args.keepalive_sec, 0, 86400)) return false;
        }
        else if (a == "--coalesce-ms") {
            if (!parse_int_flag("--coalesce-ms", args.coalesce_ms, 0, 60000)) return false;
            args.coalesce_ms_set = true;
        }
        else if (a == "--profile") {
            const char* raw = require_val("--profile", "interactive|throughput");
            if (!raw) return false;
            args.profile = raw;
        }
        else if (a == "--dspark") args.dspark = true;
        else if (a == "--no-dspark") args.dspark = false;
        else if (a == "--flight-recorder") {
            const char* raw = require_val("--flight-recorder", "a file path");
            if (!raw) return false;
            args.flight_recorder_path = raw;
        }
        else if (a == "--circuit-breaker") args.circuit_breaker = true;
        else if (a == "--cb-max-cycles") {
            if (!parse_int_flag("--cb-max-cycles", args.cb_max_cycles, 0, 1000000)) return false;
        }
        else if (a == "--cb-min-span") {
            if (!parse_int_flag("--cb-min-span", args.cb_min_span, 1, 1048576)) return false;
        }
        else if (a == "--cb-max-nudges") {
            if (!parse_int_flag("--cb-max-nudges", args.cb_max_nudges, 0, 1000)) return false;
        }
        else if (a == "--cb-snapshot") {
            const char* raw = require_val("--cb-snapshot", "a file path");
            if (!raw) return false;
            args.cb_snapshot_path = raw;
        }
        else if (a == "--kv-trace") {
            const char* raw = require_val("--kv-trace", "a file path");
            if (!raw) return false;
            args.kv_trace_path = raw;
        }
        else if (a == "--host-kv-hbm-rows") {
            const char* raw = require_val("--host-kv-hbm-rows", "a power-of-2 integer >= 1024");
            if (!raw) return false;
            args.host_kv_hbm_rows_raw = raw;
        } else if (a == "--kv-paged") {
            bool b = false;
            if (!parse_bool01_flag("--kv-paged", b)) return false;
            args.kv_paged = b ? 1 : 0;
        } else if (a == "--kv-pool-max-frames") {
            if (!parse_int_flag("--kv-pool-max-frames", args.kv_pool_max_frames, 0, 3855)) return false;
        } else if (a == "--c1-tree-mode") {
            const char* raw = require_val("--c1-tree-mode", "auto|n6|n8|n12|fixed6|fixed8|fixed12");
            if (!raw) return false;
            const std::string m = raw;
            if (m != "auto" && m != "n6" && m != "n8" && m != "n12" &&
                m != "fixed6" && m != "fixed8" && m != "fixed12") {
                std::fprintf(stderr, "FATAL: invalid --c1-tree-mode '%s'\n", m.c_str());
                exit_code = 2;
                return false;
            }
            args.c1_tree_mode = m;
        } else if (a == "--fb128-mode") {
            const char* raw = require_val("--fb128-mode", "auto|f2");
            if (!raw) return false;
            const std::string v = raw;
            if (v == "auto") args.fb128_force_f2 = false;
            else if (v == "f2") args.fb128_force_f2 = true;
            else {
                std::fprintf(stderr, "FATAL: invalid --fb128-mode '%s' (expected auto or f2)\n", v.c_str());
                exit_code = 2;
                return false;
            }
        } else if (a == "--prefix-shm-name") {
            const char* raw = require_val("--prefix-shm-name", "a POSIX shm name");
            if (!raw) return false;
            args.prefix_shm_name = raw;
        } else if (a == "--prefix-peer-shm") {
            const char* raw = require_val("--prefix-peer-shm", "a POSIX shm name");
            if (!raw) return false;
            args.prefix_peer_shms.emplace_back(raw);
        } else if (a == "--no-prefix-peer-auto") {
            args.prefix_peer_auto = false;
        } else if (a == "--hcl-fp32") {
            args.hcl_fp32 = true;
        } else if (a == "--comm-rs-fp32") {
            if (!parse_int_flag("--comm-rs-fp32", args.comm_rs_fp32, 0, 1)) return false;
        } else if (a == "--pf-tbo") {
            if (!parse_int_flag("--pf-tbo", args.pf_tbo, 0, 1)) return false;
        } else if (a == "--comm-backend") {
            const char* raw = require_val("--comm-backend", "auto|native|native-arc|native-host|hcl");
            if (!raw) return false;
            std::string v = raw;
            for (char& c : v) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (v != "auto" && v != "hcl" && v != "native" &&
                v != "native-arc" && v != "native-host") {
                std::fprintf(stderr, "FATAL: invalid --comm-backend '%s' (expected auto|native|native-arc|native-host|hcl)\n", v.c_str());
                exit_code = 2;
                return false;
            }
            args.comm_backend = v;
        } else if (a == "--vision-endpoint") {
            const char* raw = require_val("--vision-endpoint", "an endpoint URL");
            if (!raw) return false;
            args.vision_endpoint = raw;
        } else if (a == "--vision-fallback-endpoint") {
            const char* raw = require_val("--vision-fallback-endpoint", "an endpoint URL");
            if (!raw) return false;
            args.vision_fallback_endpoint = raw;
        } else if (a == "--vision-hpu-mode") {
            const char* raw = require_val("--vision-hpu-mode", "auto|resident|stream");
            if (!raw) return false;
            std::string v = raw;
            for (char& c : v) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (v != "auto" && v != "resident" && v != "stream") {
                std::fprintf(stderr, "FATAL: invalid --vision-hpu-mode '%s' (expected auto|resident|stream)\n", v.c_str());
                exit_code = 2;
                return false;
            }
            args.vision_hpu_mode = v;
        } else if (a == "--vision-meta-cache-mb") {
            if (!parse_int_flag("--vision-meta-cache-mb", args.vision_meta_cache_mb, 0, 1024)) return false;
        } else if (a == "--video-decoder") {
            const char* raw = require_val("--video-decoder", "auto|libav|pyav");
            if (!raw) return false;
            std::string v = raw;
            for (char& c : v) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (v != "auto" && v != "libav" && v != "pyav") {
                std::fprintf(stderr, "FATAL: invalid --video-decoder '%s' (expected auto|libav|pyav)\n", v.c_str());
                exit_code = 2;
                return false;
            }
            args.video_decoder = v;
        } else if (a == "--bias-vl") {
            const char* raw = require_val("--bias-vl", "a file path");
            if (!raw) return false;
            args.bias_vl_path = raw;
        } else if (a == "--vision-timeout-ms") {
            if (!parse_int_flag("--vision-timeout-ms", args.vision_timeout_ms, 500, 3600000)) return false;
        } else if (a == "--max-decompress-mb") {
            if (!parse_int_flag("--max-decompress-mb", args.max_decompress_mb, 1, 512)) return false;
        } else if (a == "--chunk-active-slice-toks") {
            if (!parse_int_flag("--chunk-active-slice-toks", args.chunk_active_slice_toks, 0, 1048576)) return false;
        } else if (a == "--prefill-bypass-max-delta") {
            if (!parse_int_flag("--prefill-bypass-max-delta", args.prefill_bypass_max_delta, 0, 4096)) return false;
        } else if (a == "--prefill-aging-sec") {
            if (!parse_int_flag("--prefill-aging-sec", args.prefill_aging_sec, 0, 3600)) return false;
        } else if (a == "--prefill-bypass-quota") {
            if (!parse_int_flag("--prefill-bypass-quota", args.prefill_bypass_quota, 0, 64)) return false;
        } else if (a == "--hybrid-batch") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "FATAL: missing value for --hybrid-batch (expected auto|0|1)\n");
                exit_code = 2;
                return false;
            }
            std::string v = argv[++i];
            for (char& c : v) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (v == "auto" || v == "-1") {
                args.hybrid_batch = -1;
            } else if (v == "1" || v == "true" || v == "on") {
                args.hybrid_batch = 1;
            } else if (v == "0" || v == "false" || v == "off") {
                args.hybrid_batch = 0;
            } else {
                std::fprintf(stderr, "FATAL: invalid --hybrid-batch '%s' (expected auto|-1|0|1|true|false|on|off)\n",
                             argv[i]);
                exit_code = 2;
                return false;
            }
        } else if (a == "--ep8-dyn-replicas") {
            if (!parse_int_flag("--ep8-dyn-replicas", args.ep8_dyn_replicas, -1, 16)) return false;
        } else if (a == "--eplb-trickle") {
            if (!parse_bool01_flag("--eplb-trickle", args.eplb_trickle)) return false;
        } else if (a == "--tp-size") {
            int tp = 0;
            if (!parse_int_flag("--tp-size", tp, 0, 4)) return false;
            if (tp != 0 && tp != 1 && tp != 2 && tp != 4) {
                std::fprintf(stderr, "FATAL: invalid --tp-size %d (expected 0, 1, 2, or 4)\n", tp);
                exit_code = 2;
                return false;
            }
            args.tp_size = tp;
        } else if (a == "--pf-hilo-mask") {
            if (!parse_int_flag("--pf-hilo-mask", args.pf_hilo_mask, 0, 63)) return false;
            args.pf_hilo_mask_set = true;
        } else if (a == "--pf-w2-1pass") {
            if (!parse_bool01_flag("--pf-w2-1pass", args.pf_w2_1pass)) return false;
        } else if (a == "--pf-attn-fp8") {
            if (!parse_int_flag("--pf-attn-fp8", args.pf_attn_fp8, 0, 2)) return false;
        } else if (a == "--route3b") {
            if (!parse_bool01_flag("--route3b", args.route3b)) return false;
        } else if (a == "--route3b-l20-only") {
            if (!parse_bool01_flag("--route3b-l20-only", args.route3b_l20_only)) return false;
        } else if (a == "--route1c") {
            if (!parse_bool01_flag("--route1c", args.route1c)) return false;
        } else if (a == "--pf-idx-fp8") {
            if (!parse_bool01_flag("--pf-idx-fp8", args.pf_idx_fp8)) return false;
        } else if (a == "--pf-att-sp-dedup") {
            if (!parse_bool01_flag("--pf-att-sp-dedup", args.pf_att_sp_dedup)) return false;
        } else if (a == "--dsv41-mme-merge") {
            if (!parse_bool01_flag("--dsv41-mme-merge", args.dsv41_mme_merge)) return false;
        } else if (a == "--dyn-ovf-batch") {
            if (!parse_bool01_flag("--dyn-ovf-batch", args.dyn_ovf_batch)) return false;
        } else if (a == "--mme-splitk") {
            if (!parse_bool01_flag("--mme-splitk", args.mme_splitk)) return false;
        } else if (a == "--moe-w2-wht64") {
            if (!parse_bool01_flag("--moe-w2-wht64", args.moe_w2_wht64)) return false;
            args.moe_w2_wht64_set = true;
        } else if (a == "--moe-w2-wht32") {
            if (!parse_bool01_flag("--moe-w2-wht32", args.moe_w2_wht32)) return false;
        } else if (a == "--moe-w2-wht64-scope" || a == "--moe-w2-wht-scope") {
            const char* raw = require_val(a.c_str(), "hbm|all40");
            if (!raw) return false;
            try {
                (void)parse_wht64_scope(raw);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "FATAL: invalid %s '%s': %s\n", a.c_str(), raw, e.what());
                exit_code = 2;
                return false;
            }
            args.moe_w2_wht64_scope = raw;
            args.moe_w2_wht64_scope_set = true;
        } else if (a == "--moe-w2-wht64-hilo-keep" || a == "--moe-w2-wht-hilo-keep") {
            const char* raw = require_val(a.c_str(), "csv|hex");
            if (!raw) return false;
            args.moe_w2_wht64_hilo_keep = raw;
            args.moe_w2_wht64_hilo_keep_set = true;
        } else if (a == "--pf-idx-zero-survivor") {
            if (!parse_bool01_flag("--pf-idx-zero-survivor", args.pf_idx_zero_survivor)) return false;
        } else if (a == "--dense-hilo-layers") {
            const char* raw = require_val("--dense-hilo-layers", "spec");
            if (!raw) return false;
            args.dense_hilo_layers = raw;
        } else if (a == "--sq-calib") {
            const char* raw = require_val("--sq-calib", "path");
            if (!raw) return false;
            args.sq_calib_path = raw;
        } else if (a == "--epilogue-f8-fuse") {
            if (!parse_bool01_flag("--epilogue-f8-fuse", args.epilogue_f8_fuse)) return false;
        } else if (a == "--rdec-surplus") {
            if (!parse_bool01_flag("--rdec-surplus", args.rdec_surplus)) return false;
        } else if (a == "--c1-attn-short-4k") {
            if (!parse_bool01_flag("--c1-attn-short-4k", args.c1_attn_short_4k)) return false;
        } else if (a == "--engram-l1-prelaunch") {
            if (!parse_bool01_flag("--engram-l1-prelaunch", args.engram_l1_prelaunch)) return false;
        } else if (a == "--draft-tp-moe") {
            if (!parse_bool01_flag("--draft-tp-moe", args.draft_tp_moe)) return false;
        } else if (a == "--dp-length-aware") {
            if (!parse_bool01_flag("--dp-length-aware", args.dp_length_aware)) return false;
        } else if (a == "--moe-fp8-143") {
            const char* raw = require_val("--moe-fp8-143", "auto|0|1");
            if (!raw) return false;
            std::string v = raw;
            for (char& c : v) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (v == "auto" || v == "-1") args.moe_fp8_143 = -1;
            else if (v == "1" || v == "true" || v == "on") args.moe_fp8_143 = 1;
            else if (v == "0" || v == "false" || v == "off") args.moe_fp8_143 = 0;
            else {
                std::fprintf(stderr, "FATAL: invalid --moe-fp8-143 '%s' (expected auto|0|1)\n", raw);
                exit_code = 2;
                return false;
            }
        } else if (a == "--prefix-cache-mb") {
            if (!parse_i64_flag("--prefix-cache-mb", args.prefix_cache_mb, 0, 16LL * 1024LL * 1024LL)) return false;
        } else if (a == "--prefix-disk-dir") {
            const char* raw = require_val("--prefix-disk-dir", "a directory");
            if (!raw) return false;
            args.prefix_disk_dir = raw;
        } else if (a == "--prefix-disk-max-mb") {
            if (!parse_i64_flag("--prefix-disk-max-mb", args.prefix_disk_max_mb, 0, 64LL * 1024LL * 1024LL)) return false;
        } else if (a == "--prefix-disk-async") {
            if (!parse_bool01_flag("--prefix-disk-async", args.prefix_disk_async)) return false;
        } else if (a == "--prefix-disk-io-threads") {
            if (!parse_int_flag("--prefix-disk-io-threads", args.prefix_disk_io_threads, 1, 16)) return false;
        } else if (a == "--prefix-disk-fp-salt") {
            const char* raw = require_val("--prefix-disk-fp-salt", "a salt string");
            if (!raw) return false;
            args.prefix_disk_fp_salt = raw;
        } else if (a == "--prefix-async-snapshot") {
            if (!parse_bool01_flag("--prefix-async-snapshot", args.prefix_async_snapshot)) return false;
        } else if (a == "--prefix-think-snapshot") {
            const char* raw = require_val("--prefix-think-snapshot", "auto|always|off");
            if (!raw) return false;
            std::string v = raw;
            for (char& c : v) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (v != "auto" && v != "always" && v != "off") {
                std::fprintf(stderr, "FATAL: invalid --prefix-think-snapshot '%s' (expected auto|always|off)\n", raw);
                exit_code = 2;
                return false;
            }
            args.prefix_think_snapshot = v;
        } else if (a == "--prefix-post-decode-snapshot") {
            if (!parse_bool01_flag("--prefix-post-decode-snapshot", args.prefix_post_decode_snapshot)) return false;
        } else if (a == "--prompt-lookup") {
            bool b = false;
            if (!parse_bool01_flag("--prompt-lookup", b)) return false;
            args.prompt_lookup = b ? 1 : 0;
        } else if (a == "--guided-decoding") {
            if (!parse_bool01_flag("--guided-decoding", args.guided_decoding)) return false;
        } else if (a == "--m5-draft-vocab-limit") {
            if (!parse_int_flag("--m5-draft-vocab-limit", args.m5_draft_vocab_limit, 0, 262144)) return false;
        } else if (a == "--smart-dyn-k") {
            const char* raw = require_val("--smart-dyn-k", "auto|off|fixed1|fixed2|fixed3|fixed4|fixed6");
            if (!raw) return false;
            args.smart_dyn_k_mode = raw;
        } else if (a == "--shutdown-timeout-sec") {
            if (!parse_int_flag("--shutdown-timeout-sec", args.shutdown_timeout_sec, 1, 120)) return false;
        } else if (a == "--roce-sysfs-dir") {
            const char* raw = require_val("--roce-sysfs-dir", "a directory");
            if (!raw) return false;
            args.roce_sysfs_dir = raw;
        } else if (a == "--sram-code-pool-kb") {
            if (!parse_int_flag("--sram-code-pool-kb", args.sram_code_pool_kb, 0, 2560)) return false;
        } else if (a == "--lmhead-bounded-cert") {
            if (!parse_bool01_flag("--lmhead-bounded-cert", args.lmhead_bounded_cert)) return false;
        } else if (a == "--server-role") {
            const char* raw = require_val("--server-role", "prod|bench|staging");
            if (!raw) return false;
            std::string v = raw;
            for (char& c : v) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (!is_valid_server_role(v)) {
                std::fprintf(stderr, "FATAL: invalid --server-role '%s' (expected prod|bench|staging)\n", raw);
                exit_code = 2;
                return false;
            }
            args.server_role = v;
        } else {
            std::fprintf(stderr, "FATAL: unknown option '%s' (run with --help for usage)\n", a.c_str());
            exit_code = 2;
            return false;
        }
    }

    const WhtCliSelection wht_sel = resolve_moe_w2_wht_cli(args.moe_w2_wht64, args.moe_w2_wht32);
    if (!wht_sel.valid) {
        std::fprintf(stderr, "FATAL: invalid WHT CLI flags: %s\n", wht_sel.reason);
        exit_code = 2;
        return false;
    }
    const WhtCliSelection wht_fp8 = validate_wht_cli_fp8_143_compat(wht_sel.rot, args.moe_fp8_143);
    if (!wht_fp8.valid) {
        std::fprintf(stderr, "FATAL: invalid WHT/--moe-fp8-143 combination: %s\n", wht_fp8.reason);
        exit_code = 2;
        return false;
    }
    if (!args.moe_w2_wht64_hilo_keep.empty()) {
        try {
            (void)parse_layer_mask40(args.moe_w2_wht64_hilo_keep);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "FATAL: invalid --moe-w2-wht64-hilo-keep '%s': %s\n",
                         args.moe_w2_wht64_hilo_keep.c_str(), e.what());
            exit_code = 2;
            return false;
        }
    }

    const int W = int(args.modules.size());
    if (W <= 0 || W > kFrontendMaxRanks) {
        std::fprintf(stderr, "invalid world_size %d (must be 1..%d)\n", W, kFrontendMaxRanks);
        exit_code = 1;
        return false;
    }
    std::string main_profile = !args.profile.empty() ? args.profile : server_env_str("G2M_SERVING_PROFILE", "interactive");
    for (char& c : main_profile) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (main_profile != "interactive" && main_profile != "throughput") {
        std::fprintf(stderr, "invalid --profile '%s' (must be interactive or throughput)\n", main_profile.c_str());
        exit_code = 1;
        return false;
    }
    if (!args.profile.empty()) args.profile = main_profile;
    return true;
}

}  // namespace g2m
