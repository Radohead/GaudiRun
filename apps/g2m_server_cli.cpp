// g2m_server_cli.cpp: CLI argument parser, chat template wrappers, JSON escaping, and per-rank telemetry publish.
#include "g2m_server_internal.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <stdexcept>

namespace g2m {
namespace srv_detail {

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

std::vector<int> parse_modules(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(std::stoi(tok));
    }
    return out;
}

std::string format_deepseek_chat(const ojson& messages, const ojson* tools, const ojson* response_format,
                                 const Tokenizer& tok, bool enable_thinking, int reasoning_effort,
                                 const std::string& tool_choice_mode, const std::string& forced_tool_name,
                                 bool parallel_tool_calls) {
    dsv41_codec::ChatEncodeOptions opt;
    opt.enable_thinking = enable_thinking;
    opt.reasoning_effort = reasoning_effort;
    opt.drop_thinking = true;
    opt.add_bos = (tok.token_id("<｜begin▁of▁sentence｜>") >= 0);
    opt.has_ds_user = (tok.token_id("<｜User｜>") >= 0);
    opt.has_ds_sys = (tok.token_id("<｜System｜>") >= 0);
    opt.has_think = (opt.has_ds_user && tok.token_id("</think>") >= 0);
    opt.tool_choice_mode = tool_choice_mode;
    opt.forced_tool_name = forced_tool_name;
    opt.parallel_tool_calls = parallel_tool_calls;
    return dsv41_codec::encode_dsv41_chat(messages, tools, response_format, opt);
}

dsv41_codec::VlEncodedChat format_deepseek_chat_vl(const ojson& messages, const ojson* tools,
                                                   const ojson* response_format, const Tokenizer& tok,
                                                   bool enable_thinking, int reasoning_effort,
                                                   const std::string& tool_choice_mode,
                                                   const std::string& forced_tool_name, bool parallel_tool_calls) {
    dsv41_codec::ChatEncodeOptions opt;
    opt.enable_thinking = enable_thinking;
    opt.reasoning_effort = reasoning_effort;
    opt.drop_thinking = true;
    opt.add_bos = (tok.token_id("<｜begin▁of▁sentence｜>") >= 0);
    opt.has_ds_user = (tok.token_id("<｜User｜>") >= 0);
    opt.has_ds_sys = (tok.token_id("<｜System｜>") >= 0);
    opt.has_think = (opt.has_ds_user && tok.token_id("</think>") >= 0);
    opt.tool_choice_mode = tool_choice_mode;
    opt.forced_tool_name = forced_tool_name;
    opt.parallel_tool_calls = parallel_tool_calls;
    return dsv41_codec::encode_dsv41_chat_vl(messages, tools, response_format, opt);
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

void publish_rank_telemetry(const Dsv41Engine& engine, int rank, ServerRpcBoard* rpc) {
    if (!rpc || rank < 0 || rank >= kMaxRanks) return;
    const auto hb = engine.hbm_breakdown();
    const KvBudgetInfo kb = engine.kv_budget();
    if (engine.kv_paged_enabled() || engine.host_kv_offload_enabled()) {
        rpc->rank_admit_free[rank] = kb.admission_free_pages;
        rpc->rank_host_priv[rank] = kb.host_private_bytes;
    }
    rpc->rank_synapse_total_bytes[rank] = hb.synapse_total_bytes;
    rpc->rank_synapse_free_bytes[rank] = hb.synapse_free_bytes;
    rpc->rank_code_pool_used[rank] = hb.code_pool_used_bytes;
    rpc->rank_code_pool_cap[rank] = hb.code_pool_cap_bytes;
    rpc->rank_code_pool_evictions[rank] = engine.code_pool_eviction_count();
    rpc->rank_kv_pool_total_frames[rank] = uint64_t(std::max(0, kb.total_frames));
    rpc->rank_kv_pool_used_frames[rank] = uint64_t(std::max(0, kb.total_frames - kb.free_frames));
    rpc->rank_dp_residency_mask[rank] = engine.dp_plan_residency_mask();
    rpc->rank_telemetry_valid[rank] = 1;
}

bool parse_server_args(int argc, char** argv, ServerArgs& args, int& exit_code) {
    exit_code = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-h" || a == "--help") {
            std::printf(
                "Usage: %s [OPTIONS]\n"
                "\n"
                "GaudiRun (g2m_server) - Standalone C++20 OpenAI inference server for 4x/8x Intel Gaudi2.\n"
                "\n"
                "Core paths & topology:\n"
                "  --modules LIST                 Comma-separated Gaudi2 module IDs (default: 0,1,2,3,4,5,6,7)\n"
                "  --ckpt DIR                     Model checkpoint directory (tokenizer + Engram safetensors)\n"
                "  --weights DIR                  Packed .g2w weight shards (default: /dev/shm/g2m/dsv41_ep8)\n"
                "  --engram-meta FILE             Engram metadata binary (default: /dev/shm/g2m/engram_meta.bin)\n"
                "  --engram-pack PATH             Optional compact single-file lookup table (G2EP0001)\n"
                "  --engram-residency MODE        Host RAM residency: auto|off|prewarm|mlock|mlock-strict (default: auto)\n"
                "  --engram-residency-reserve-gb N  Reserve host RAM headroom in GiB (default: 32)\n"
                "  --engram-min-residency F       Watchdog mincore() rewarm threshold [0..1] (default: 0.95)\n"
                "  --engram-cache-gb F            Tiered row cache total host RAM budget in GiB (default: 0)\n"
                "  --engram-cache-share 0|1       Share tiered row cache across ranks via MAP_SHARED (default: 1)\n"
                "  --engram-io-engine MODE        NVMe IO engine: auto|uring|pread (default: auto)\n"
                "  --engram-direct-io MODE        O_DIRECT mode: auto|on|off (default: auto)\n"
                "  --engram-io-qd N               Per-worker io_uring queue depth [0..256] (0=auto, default: 0)\n"
                "  --mme-desc DIR                 Captured MME descriptor directory (default: ./mme_descs)\n"
                "  --scal-cfg FILE                SCAL config JSON (auto-discovers tools/scal-g2m.json)\n"
                "  --tpc-dir DIR                  Compiled TPC .o directory (auto-discovers ../tpc, ./tpc, build/tpc)\n"
                "\n"
                "Serving & context:\n"
                "  --host ADDR                    Bind address (default: 0.0.0.0)\n"
                "  --port PORT                    HTTP listen port (default: 8080)\n"
                "  --model-name NAME              Served OpenAI model ID (default: DeepSeek-V4.1-Flash)\n"
                "  --api-key KEY                  Optional Bearer API key (or G2M_API_KEY env)\n"
                "  --profile interactive|throughput  Serving topology profile (default: interactive)\n"
                "  --max-seq-len N                Max context length, up to 1048576 (default: 32768)\n"
                "  --max-prefill N                Non-SP4 prefill chunk cap [2..256] (default: 256; DSV4.1 SP4 auto-scales to 2048/rank)\n"
                "  --max-slots N                  Max concurrent slots per rank [1..%d] (default: %d)\n"
                "  --kv-paged 0|1                 Paged KV + host-RAM offload toggle (default: auto)\n"
                "  --smart-dyn-k MODE             Adaptive speculation: auto|off|fixed1..fixed6 (default: auto)\n"
                "  --prompt-lookup 0|1            Suffix-matching Prompt Lookup (default: 1)\n"
                "  --guided-decoding 0|1          Zero-slowdown Guided JSON/Schema FSM (default: 1)\n"
                "  --hcl-fp32                     FP32 MoE collectives for strict cross-rank parity\n"
                "\n"
                "Prefix cache & multimodal sidecar:\n"
                "  --prefix-cache-mb N            In-RAM /dev/shm radix prefix cache budget in MiB\n"
                "  --prefix-disk-dir DIR          Optional persistent NVMe L2 prefix cache directory\n"
                "  --prefix-disk-max-mb N         Max NVMe L2 cache size in MiB (default: 16384)\n"
                "  --vision-endpoint URL          Vision sidecar endpoint (e.g. unix:///tmp/g2m_vision.sock)\n"
                "  --vision-fallback-endpoint URL Automatic fallback vision sidecar endpoint\n"
                "  --bias-vl FILE                 Optional 60 KiB VL routing bias (auto when vision enabled)\n"
                "  --vision-timeout-ms N          Vision sidecar request timeout in ms (default: 180000)\n"
                "  --shutdown-timeout-sec N       Graceful /dev/accel teardown timeout [1..120] (default: 30)\n"
                "  -h, --help                     Show this help message and exit\n",
                argv[0], kMaxSlotsPerRank, kDefaultSlotsPerRank);
            exit_code = 0;
            return false;
        }
        if (a == "--modules" && i + 1 < argc) args.modules = parse_modules(argv[++i]);
        else if (a == "--weights" && i + 1 < argc) args.weight_dir = argv[++i];
        else if (a == "--ckpt" && i + 1 < argc) args.ckpt_dir = argv[++i];
        else if (a == "--engram-meta" && i + 1 < argc) args.engram_meta = argv[++i];
        else if (a == "--engram-pack" && i + 1 < argc) args.engram_pack_path = argv[++i];
        else if (a == "--engram-residency" && i + 1 < argc) {
            std::string v = argv[++i];
            for (char& c : v) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (v != "auto" && v != "off" && v != "prewarm" && v != "mlock" && v != "mlock-strict" && v != "mlock_strict") {
                std::fprintf(stderr, "FATAL: invalid --engram-residency '%s'\n", v.c_str());
                exit_code = 2;
                return false;
            }
            args.engram_residency = v;
        }
        else if (a == "--engram-residency-reserve-gb" && i + 1 < argc) {
            const int v = std::atoi(argv[++i]);
            if (v < 0) {
                std::fprintf(stderr, "FATAL: --engram-residency-reserve-gb must be >= 0\n");
                exit_code = 2;
                return false;
            }
            args.engram_residency_reserve_gb = v;
        }
        else if (a == "--engram-min-residency" && i + 1 < argc) {
            const double v = std::atof(argv[++i]);
            if (v < 0.0 || v > 1.0) {
                std::fprintf(stderr, "FATAL: --engram-min-residency must be in [0, 1]\n");
                exit_code = 2;
                return false;
            }
            args.engram_min_residency = v;
        }
        else if (a == "--engram-cache-gb" && i + 1 < argc) {
            const double v = std::atof(argv[++i]);
            if (v < 0.0) {
                std::fprintf(stderr, "FATAL: --engram-cache-gb must be >= 0\n");
                exit_code = 2;
                return false;
            }
            args.engram_cache_gb = v;
        }
        else if (a == "--engram-cache-share" && i + 1 < argc) args.engram_cache_share = (std::atoi(argv[++i]) != 0);
        else if (a == "--engram-io-engine" && i + 1 < argc) {
            std::string v = argv[++i];
            for (char& c : v) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (v != "auto" && v != "uring" && v != "pread") {
                std::fprintf(stderr, "FATAL: invalid --engram-io-engine '%s'\n", v.c_str());
                exit_code = 2;
                return false;
            }
            args.engram_io_engine = v;
        }
        else if (a == "--engram-direct-io" && i + 1 < argc) {
            std::string v = argv[++i];
            for (char& c : v) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (v != "auto" && v != "on" && v != "off") {
                std::fprintf(stderr, "FATAL: invalid --engram-direct-io '%s'\n", v.c_str());
                exit_code = 2;
                return false;
            }
            args.engram_direct_io = v;
        }
        else if (a == "--engram-io-qd" && i + 1 < argc) {
            const int v = std::atoi(argv[++i]);
            if (v < 0 || v > 256) {
                std::fprintf(stderr, "FATAL: --engram-io-qd must be in [0, 256] (0 = auto)\n");
                exit_code = 2;
                return false;
            }
            args.engram_io_qd = v;
        }
        else if ((a == "--mme-desc" || a == "--mme-desc-dir") && i + 1 < argc) args.mme_desc_dir = argv[++i];
        else if (a == "--scal-cfg" && i + 1 < argc) args.scal_cfg = argv[++i];
        else if (a == "--tpc-dir" && i + 1 < argc) args.tpc_obj_dir = argv[++i];
        else if (a == "--dfly2-dir" && i + 1 < argc) args.dfly2_dir = argv[++i];
        else if (a == "--dfly2-topk" && i + 1 < argc) args.dfly2_topk = std::atoi(argv[++i]);
        else if (a == "--drafter" && i + 1 < argc) {
            const std::string d = argv[++i];
            if (d == "none") { args.dspark = false; args.dfly2_dir.clear(); }
            else if (d == "dspark") { args.dspark = true; args.dfly2_dir.clear(); }
            else if (d == "dfly2") { args.dspark = true; if (args.dfly2_dir.empty()) args.dfly2_dir = "/dev/shm/g2m/dfly2_ep8"; }
        }
        else if (a == "--host" && i + 1 < argc) args.host = argv[++i];
        else if (a == "--port" && i + 1 < argc) args.port = std::atoi(argv[++i]);
        else if (a == "--model-name" && i + 1 < argc) args.served_name = argv[++i];
        else if (a == "--api-key" && i + 1 < argc) args.api_key = argv[++i];
        else if (a == "--max-seq-len" && i + 1 < argc) args.max_seq_len = std::atoi(argv[++i]);
        else if (a == "--max-prefill") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "FATAL: --max-prefill requires a positive integer\n");
                exit_code = 2;
                return false;
            }
            const int v = std::atoi(argv[++i]);
            if (v < 1) {
                std::fprintf(stderr, "FATAL: --max-prefill requires a positive integer\n");
                exit_code = 2;
                return false;
            }
            args.max_prefill = v;
        }
        else if (a == "--max-slots") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "FATAL: --max-slots requires an integer in [1, %d]\n", kMaxSlotsPerRank);
                exit_code = 2;
                return false;
            }
            const int v = std::atoi(argv[++i]);
            if (v < 1 || v > kMaxSlotsPerRank) {
                std::fprintf(stderr, "FATAL: invalid --max-slots %d (Wave 5b supported range is [1, %d])\n",
                             v, kMaxSlotsPerRank);
                exit_code = 2;
                return false;
            }
            args.max_slots = v;
        }
        else if (a == "--max-queue" && i + 1 < argc) { args.max_queue = std::max(0, std::atoi(argv[++i])); args.max_queue_set = true; }
        else if (a == "--default-max-tokens" && i + 1 < argc) args.default_max_tokens = std::max(1, std::atoi(argv[++i]));
        else if (a == "--keepalive-sec" && i + 1 < argc) args.keepalive_sec = std::max(0, std::atoi(argv[++i]));
        else if (a == "--coalesce-ms" && i + 1 < argc) { args.coalesce_ms = std::atoi(argv[++i]); args.coalesce_ms_set = true; }
        else if (a == "--profile" && i + 1 < argc) args.profile = argv[++i];
        else if (a == "--dspark") args.dspark = true;
        else if (a == "--no-dspark") args.dspark = false;
        else if (a == "--flight-recorder" && i + 1 < argc) args.flight_recorder_path = argv[++i];
        else if (a == "--circuit-breaker") args.circuit_breaker = true;
        else if (a == "--cb-max-cycles" && i + 1 < argc) args.cb_max_cycles = std::max(0, std::atoi(argv[++i]));
        else if (a == "--cb-min-span" && i + 1 < argc) args.cb_min_span = std::max(1, std::atoi(argv[++i]));
        else if (a == "--cb-max-nudges" && i + 1 < argc) args.cb_max_nudges = std::max(0, std::atoi(argv[++i]));
        else if (a == "--cb-snapshot" && i + 1 < argc) args.cb_snapshot_path = argv[++i];
        else if (a == "--kv-trace" && i + 1 < argc) args.kv_trace_path = argv[++i];
        else if (a == "--host-kv-hbm-rows") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "FATAL: --host-kv-hbm-rows requires a power-of-2 integer >= 1024\n");
                exit_code = 2;
                return false;
            }
            try {
                args.host_kv_hbm_rows = g2m::parse_host_kv_hbm_rows_cli(argv[++i]);
            } catch (const std::invalid_argument& e) {
                std::fprintf(stderr, "FATAL: %s\n", e.what());
                exit_code = 2;
                return false;
            }
        } else if (a == "--kv-paged") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "FATAL: --kv-paged requires 0 or 1\n");
                exit_code = 2;
                return false;
            }
            const std::string v = argv[++i];
            if (v == "0") args.kv_paged = 0;
            else if (v == "1") args.kv_paged = 1;
            else {
                std::fprintf(stderr, "FATAL: invalid --kv-paged '%s' (expected 0 or 1)\n", v.c_str());
                exit_code = 2;
                return false;
            }
        } else if (a == "--c1-tree-mode" && i + 1 < argc) {
            const std::string m = argv[++i];
            if (m != "auto" && m != "n6" && m != "n8" && m != "n12" &&
                m != "fixed6" && m != "fixed8" && m != "fixed12") {
                std::fprintf(stderr, "FATAL: invalid --c1-tree-mode '%s'\n", m.c_str());
                exit_code = 2;
                return false;
            }
            args.c1_tree_mode = m;
        } else if (a == "--fb128-mode") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "FATAL: --fb128-mode requires 'auto' or 'f2'\n");
                exit_code = 2;
                return false;
            }
            const std::string v = argv[++i];
            if (v == "auto") args.fb128_force_f2 = false;
            else if (v == "f2") args.fb128_force_f2 = true;
            else {
                std::fprintf(stderr, "FATAL: invalid --fb128-mode '%s' (expected auto or f2)\n", v.c_str());
                exit_code = 2;
                return false;
            }
        } else if (a == "--prefix-shm-name" && i + 1 < argc) {
            args.prefix_shm_name = argv[++i];
        } else if (a == "--prefix-peer-shm" && i + 1 < argc) {
            args.prefix_peer_shms.emplace_back(argv[++i]);
        } else if (a == "--no-prefix-peer-auto") {
            args.prefix_peer_auto = false;
        } else if (a == "--hcl-fp32") {
            args.hcl_fp32 = true;
        } else if (a == "--vision-endpoint" && i + 1 < argc) {
            args.vision_endpoint = argv[++i];
        } else if (a == "--vision-fallback-endpoint" && i + 1 < argc) {
            args.vision_fallback_endpoint = argv[++i];
        } else if (a == "--bias-vl" && i + 1 < argc) {
            args.bias_vl_path = argv[++i];
        } else if (a == "--vision-timeout-ms" && i + 1 < argc) {
            args.vision_timeout_ms = std::max(500, std::atoi(argv[++i]));
        } else if (a == "--max-decompress-mb" && i + 1 < argc) {
            args.max_decompress_mb = std::clamp(std::atoi(argv[++i]), 1, 512);
        } else if (a == "--chunk-active-slice-toks" && i + 1 < argc) {
            args.chunk_active_slice_toks = std::max(0, std::atoi(argv[++i]));
        } else if (a == "--ep8-dyn-replicas" && i + 1 < argc) {
            args.ep8_dyn_replicas = std::atoi(argv[++i]);
        } else if (a == "--prefix-cache-mb" && i + 1 < argc) {
            args.prefix_cache_mb = std::max<int64_t>(0, std::atoll(argv[++i]));
        } else if (a == "--prefix-disk-dir" && i + 1 < argc) {
            args.prefix_disk_dir = argv[++i];
        } else if (a == "--prefix-disk-max-mb" && i + 1 < argc) {
            args.prefix_disk_max_mb = std::max<int64_t>(0, std::atoll(argv[++i]));
        } else if (a == "--prefix-disk-async" && i + 1 < argc) {
            args.prefix_disk_async = (std::atoi(argv[++i]) != 0);
        } else if (a == "--prefix-disk-io-threads" && i + 1 < argc) {
            args.prefix_disk_io_threads = std::clamp(std::atoi(argv[++i]), 1, 16);
        } else if (a == "--prefix-disk-fp-salt" && i + 1 < argc) {
            args.prefix_disk_fp_salt = argv[++i];
        } else if (a == "--prompt-lookup" && i + 1 < argc) {
            args.prompt_lookup = (std::atoi(argv[++i]) != 0) ? 1 : 0;
        } else if (a == "--guided-decoding" && i + 1 < argc) {
            args.guided_decoding = (std::atoi(argv[++i]) != 0);
        } else if (a == "--smart-dyn-k" && i + 1 < argc) {
            const std::string m = argv[++i];
            g2m::DynKMode parsed{};
            if (!g2m::parse_dyn_k_mode(m, parsed)) {
                std::fprintf(stderr, "FATAL: invalid --smart-dyn-k '%s' (expected auto|off|fixed1|fixed2|fixed3|fixed4|fixed6)\n",
                             m.c_str());
                exit_code = 2;
                return false;
            }
            args.smart_dyn_k_mode = m;
        } else if (a == "--smart-dyn-k") {
            std::fprintf(stderr, "FATAL: --smart-dyn-k requires a value (auto|off|fixed1|fixed2|fixed3|fixed4|fixed6)\n");
            exit_code = 2;
            return false;
        } else if (a == "--shutdown-timeout-sec" && i + 1 < argc) {
            args.shutdown_timeout_sec = std::clamp(std::atoi(argv[++i]), 1, 120);
        } else if (a == "--roce-sysfs-dir" && i + 1 < argc) {
            args.roce_sysfs_dir = argv[++i];
        }
    }

    const int W = int(args.modules.size());
    if (W <= 0 || W > kMaxRanks) {
        std::fprintf(stderr, "invalid world_size %d (must be 1..%d)\n", W, kMaxRanks);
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
    if (args.max_slots > 16) {
        if (!args.dspark) {
            std::fprintf(stderr,
                         "FATAL: --max-slots %d (FB96/FB128) requires DSpark speculative decoding (incompatible with --no-dspark / --drafter none)\n",
                         args.max_slots);
            exit_code = 2;
            return false;
        }
        if (!args.dfly2_dir.empty()) {
            std::fprintf(stderr,
                         "FATAL: --max-slots %d (FB96/FB128) requires DSpark drafter (incompatible with --drafter dfly2 / --dfly2-dir)\n",
                         args.max_slots);
            exit_code = 2;
            return false;
        }
        const bool allow_big_slots = (W == 4) || (W == 8 && main_profile == "interactive");
        if (!allow_big_slots) {
            std::fprintf(stderr,
                         "FATAL: --max-slots %d (FB96/FB128) requires 4-card TP4xEP4 or 8-card interactive DP2xTP4xEP8 topology (got %d modules, profile=%s)\n",
                         args.max_slots, W, main_profile.c_str());
            exit_code = 2;
            return false;
        }
    }
    return true;
}

}  // namespace srv_detail
}  // namespace g2m
