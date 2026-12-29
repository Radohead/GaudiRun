// SPDX-License-Identifier: Apache-2.0
// Layer 3: Mistral 5 Nano ICD-V2-4 5-primitive ModelBackend + multi-rank TP RPC worker.
#include "g2m/mistral5_backend.hpp"
#include "g2m/mistral_chat_codec.hpp"
#include "g2m/shm_coord.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <unistd.h>
#include <utility>
#include <vector>

namespace g2m {
namespace {

inline void m5_cpu_relax() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_ia32_pause();
#endif
}

std::atomic<uint32_t> g_m5_worker_stop_cnt{0};

void m5_worker_signal_handler(int) {
    g_m5_worker_stop_cnt.fetch_add(1u, std::memory_order_release);
}

void m5_install_worker_signal(int sig) {
    struct sigaction sa{};
    sa.sa_handler = m5_worker_signal_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_RESTART;
    ::sigaction(sig, &sa, nullptr);
}

class Mistral5ChatStreamParserAdapter final : public ChatStreamParser {
public:
    Mistral5ChatStreamParserAdapter(bool enable_thinking, bool parse_tools, uint64_t req_id,
                                    ChatStreamCallbacks cb, size_t max_tc)
        : inner_(enable_thinking, parse_tools, req_id,
                 mistral_codec::MistralStreamParser::Callbacks{
                     std::move(cb.on_reasoning),
                     std::move(cb.on_content),
                     std::move(cb.on_tool_call_start),
                     std::move(cb.on_tool_call_args),
                 },
                 max_tc) {}

    void push(std::string_view chunk) override { inner_.push(chunk); }
    void finish() override { inner_.finish(); }
    bool alive() const noexcept override { return inner_.alive(); }
    bool calls_closed() const noexcept override { return inner_.calls_closed(); }
    bool saw_tool_calls() const noexcept override { return inner_.saw_tool_calls(); }

private:
    mistral_codec::MistralStreamParser inner_;
};

class Mistral5ChatCodecAdapter final : public ChatCodec {
public:
    std::string format_chat(const ojson& messages, const ojson* tools, const ojson* response_format,
                            const Tokenizer& tok, bool enable_thinking, int reasoning_effort,
                            const std::string& tool_choice_mode, const std::string& forced_tool_name,
                            bool parallel_tool_calls) const override {
        (void)tok;
        mistral_codec::ChatEncodeOptions opt;
        opt.add_bos = true;
        opt.enable_thinking = enable_thinking;
        opt.parallel_tool_calls = parallel_tool_calls;
        opt.tool_choice_mode = tool_choice_mode;
        opt.forced_tool_name = forced_tool_name;
        opt.reasoning_effort = mistral_codec::reasoning_effort_from_int(reasoning_effort);
        opt.emit_model_settings = true;
        return mistral_codec::encode_mistral_chat(messages, tools, response_format, opt);
    }

    FrontendVlEncodedChat format_chat_vl(const ojson& messages, const ojson* tools,
                                         const ojson* response_format, const Tokenizer& tok,
                                         bool enable_thinking, int reasoning_effort,
                                         const std::string& tool_choice_mode,
                                         const std::string& forced_tool_name,
                                         bool parallel_tool_calls) const override {
        (void)tok;
        mistral_codec::ChatEncodeOptions opt;
        opt.add_bos = true;
        opt.enable_thinking = enable_thinking;
        opt.parallel_tool_calls = parallel_tool_calls;
        opt.tool_choice_mode = tool_choice_mode;
        opt.forced_tool_name = forced_tool_name;
        opt.reasoning_effort = mistral_codec::reasoning_effort_from_int(reasoning_effort);
        opt.emit_model_settings = true;
        const mistral_codec::VlEncodedChat enc =
            mistral_codec::encode_mistral_chat_vl(messages, tools, response_format, opt);
        FrontendVlEncodedChat res;
        res.error = enc.error;
        res.text_parts = enc.text_parts;
        res.media_items.reserve(enc.media_items.size());
        for (const auto& mi : enc.media_items) {
            FrontendVlMediaItem item;
            item.kind = (static_cast<uint8_t>(mi.kind) == 1u) ? FrontendVlMediaItem::Kind::Video
                                                              : FrontendVlMediaItem::Kind::Image;
            item.url = mi.url;
            item.max_n_token = mi.max_n_token;
            item.max_frames = mi.max_frames;
            item.target_total_tokens = mi.target_total_tokens;
            res.media_items.push_back(std::move(item));
        }
        return res;
    }

    bool messages_have_tool_history(const ojson& messages) const override {
        return mistral_codec::messages_have_tool_history(messages);
    }

    bool has_calls_close_marker(std::string_view) const override {
        // Mistral v15 tool calls have no closing delimiter and terminate at EOS;
        // triggering early stop on [TOOL_CALLS] truncates arguments right after [ARGS].
        return false;
    }

    bool supports_dsml_guided_tools() const noexcept override { return false; }
    int32_t image_token_id() const noexcept override { return 10; }
    uint64_t vision_hidden_dim() const noexcept override { return 3072u; }
    std::string_view think_end_marker() const noexcept override { return mistral_codec::kThinkClose; }
    int32_t think_end_token_id() const noexcept override { return mistral_codec::kThinkCloseId; }
    bool keep_special_token(int32_t token_id, bool parse_tools, bool enable_thinking) const noexcept override {
        if (parse_tools && (token_id == mistral_codec::kToolCallsId ||
                            token_id == mistral_codec::kArgsId ||
                            token_id == mistral_codec::kCallIdId)) {
            return true;
        }
        if (enable_thinking && (token_id == mistral_codec::kThinkOpenId ||
                                token_id == mistral_codec::kThinkCloseId)) {
            return true;
        }
        return false;
    }

    ParsedChatCompletion parse_completion(std::string_view text, bool enable_thinking, bool parse_tools,
                                          uint64_t req_id, size_t max_tool_calls) const override {
        const auto p = mistral_codec::parse_mistral_completion(text, enable_thinking, parse_tools,
                                                               req_id, max_tool_calls);
        ParsedChatCompletion out;
        out.reasoning_content = p.reasoning_content;
        out.content = p.content;
        out.calls_closed = p.calls_closed;
        out.tool_calls.reserve(p.tool_calls.size());
        for (const auto& tc : p.tool_calls) {
            out.tool_calls.push_back(ParsedChatToolCall{tc.id, tc.name, tc.arguments_json});
        }
        return out;
    }

    std::unique_ptr<ChatStreamParser> make_stream_parser(bool enable_thinking, bool parse_tools,
                                                         uint64_t req_id, ChatStreamCallbacks cb,
                                                         size_t max_tool_calls) const override {
        return std::make_unique<Mistral5ChatStreamParserAdapter>(enable_thinking, parse_tools, req_id,
                                                                 std::move(cb), max_tool_calls);
    }
};

}  // namespace

std::unique_ptr<ChatCodec> make_mistral5_chat_codec() {
    return std::make_unique<Mistral5ChatCodecAdapter>();
}

std::string m5_resolve_g2w(const ServerArgs& args) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const std::string& wd = args.weight_dir;
    if (!wd.empty()) {
        const fs::path p(wd);
        if (p.extension() == ".g2w" && fs::is_regular_file(p, ec)) return p.string();
        const fs::path cand = p / "mistral5_nano_mxfp4.g2w";
        if (fs::is_regular_file(cand, ec)) return cand.string();
    }
    throw std::runtime_error(
        "mistral5: cannot locate weights: expected a .g2w file or <weight_dir>/mistral5_nano_mxfp4.g2w "
        "(weight_dir='" + wd + "')");
}

std::string m5_resolve_tekken(const ServerArgs& args, const std::string& g2w_path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!args.ckpt_dir.empty()) {
        const fs::path cand = fs::path(args.ckpt_dir) / "tekken.json";
        if (fs::is_regular_file(cand, ec)) return cand.string();
        throw std::runtime_error("mistral5: missing tokenizer file '" + cand.string() + "'");
    }
    const fs::path cand = fs::path(g2w_path).parent_path() / "tekken.json";
    if (fs::is_regular_file(cand, ec)) return cand.string();
    throw std::runtime_error("mistral5: missing tokenizer file '" + cand.string() +
                             "' (pass --ckpt DIR or place tekken.json next to the .g2w)");
}

std::unique_ptr<Mistral5PrefixCache> m5_make_prefix_cache(const ServerArgs& args,
                                                          const std::string& g2w_path,
                                                          Mistral5Engine& eng,
                                                          int rank,
                                                          int dp_replica_id) {
    const int64_t mb = (args.prefix_cache_mb < 0) ? 2048 : args.prefix_cache_mb;
    if (mb == 0) return nullptr;
    std::string disk_dir = args.prefix_disk_dir;
    if (!disk_dir.empty() && dp_replica_id >= 0) {
        disk_dir += "/dp" + std::to_string(dp_replica_id);
    }
    const M5PrefixLayout lay = eng.prefix_layout();
    DirectRuntime& rt = eng.direct_runtime();
    M5PrefixCacheConfig cfg;
    cfg.ram_budget_bytes = uint64_t(mb) << 20;
    cfg.disk_dir = disk_dir;
    cfg.disk_max_bytes = uint64_t(std::max<int64_t>(0, args.prefix_disk_max_mb)) << 20;
    cfg.model_fp = compute_m5_model_fingerprint(g2w_path, lay, args.prefix_disk_fp_salt, /*include_rank=*/true);
    cfg.block_fp = compute_m5_model_fingerprint(g2w_path, lay, args.prefix_disk_fp_salt, /*include_rank=*/false);
    cfg.write_shared_blocks_to_disk = (rank == 0);
    cfg.map_host_pcie = [&rt](void* p, size_t n) { return rt.map_host_pcie(p, n); };
    cfg.unmap_host_pcie = [&rt](uint64_t va) { rt.unmap_host_pcie(va); };
    return std::make_unique<Mistral5PrefixCache>(lay, cfg);
}

void m5_publish_hbm(M5ServerRpc* rpc, int rank, const HbmBudgetSnapshot& hb) {
    if (!rpc || rank < 0 || rank >= 8) return;
    rpc->rank_hbm_weights_mib[rank] = double(hb.weights_bytes) / double(1ull << 20);
    rpc->rank_hbm_kv_mib[rank] = double(hb.kv_fix_bytes) / double(1ull << 20);
    rpc->rank_hbm_free_mib[rank] = double(hb.synapse_free_bytes) / double(1ull << 20);
    rpc->rank_code_pool_mib[rank] = double(hb.code_pool_used_bytes) / double(1ull << 20);
    rpc->rank_code_pool_cap_bytes[rank] = hb.code_pool_cap_bytes;
    rpc->rank_code_pool_evictions[rank] = hb.code_pool_evictions;
    rpc->rank_kv_pages_used[rank] = hb.kv_pages_used;
    rpc->rank_kv_pages_total[rank] = hb.kv_pages_total;
    rpc->rank_hbm_valid[rank].store(1u, std::memory_order_release);
}

int run_m5_worker_rank(ServerArgs& args, int rank, int world_size, int module_id,
                       const std::string& shm_name, M5ServerRpc* rpc, int32_t* rpc_toks,
                       int dp_replica_id) {
    g_m5_worker_stop_cnt.store(0u, std::memory_order_release);
    m5_install_worker_signal(SIGINT);
    m5_install_worker_signal(SIGTERM);

    ShmCoord coord(shm_name, world_size, /*owner=*/false);
    try {
        const std::string g2w_path = m5_resolve_g2w(args);
        const uint32_t max_slots = uint32_t(std::clamp(args.max_slots, 1, 8));
        const uint32_t kv_cap = uint32_t(std::max(args.max_seq_len, 2048));
        // Gate #1 single SSOT: rank 0 and every TP worker resolve identical CommOptions.
        // `world_size` is this DP replica's TP group size (passed as tp_size to the SSOT).
        const bool comm_is_native = resolve_comm_backend_is_native(
            args.comm_backend, int(args.modules.size()), CommAutoModel::Mistral5, world_size);
        const CommOptions comm_opts = make_comm_options(
            comm_is_native ? CommBackendKind::Native : CommBackendKind::Hcl,
            args.modules, resolve_native_transport_kind(args.comm_backend));
        Mistral5Engine eng(g2w_path, args.mme_desc_dir, module_id, max_slots, kv_cap,
                           args.tpc_obj_dir, rank, world_size, &coord, comm_opts,
                           uint32_t(args.m5_draft_vocab_limit));
        m5_publish_hbm(rpc, rank, eng.hbm_budget());
        auto prefix_cache = m5_make_prefix_cache(args, g2w_path, eng, rank, dp_replica_id);

        uint64_t last_seq = 0;
        int32_t tmp_tok = -1;
        std::vector<int32_t> tmp_next;
        std::vector<float> tmp_logits;
        std::vector<int32_t> tmp_mtp_out;

        for (;;) {
            uint32_t idle_spins = 0u;
            while (rpc->seq.load(std::memory_order_acquire) == last_seq) {
                if (rpc->worker_error.load(std::memory_order_acquire) != 0u || coord.has_error()) return 1;
                if (rpc->rank0_exited.load(std::memory_order_acquire) != 0u) return 0;
                const uint32_t sig_cnt = g_m5_worker_stop_cnt.load(std::memory_order_acquire);
                if (sig_cnt >= 2u) return 0;
                if ((++idle_spins & 65535u) == 0u) {
                    const int32_t r0p = rpc->rank0_pid.load(std::memory_order_acquire);
                    if (r0p > 0 && ::kill(pid_t(r0p), 0) != 0 && errno == ESRCH) {
                        return (sig_cnt > 0u || rpc->shutdown_req.load(std::memory_order_acquire) != 0u) ? 0 : 1;
                    }
                    if (dp_replica_id >= 0 && ::getppid() == 1) {
                        return (sig_cnt > 0u || rpc->shutdown_req.load(std::memory_order_acquire) != 0u) ? 0 : 1;
                    }
                }
                m5_cpu_relax();
            }
            last_seq = rpc->seq.load(std::memory_order_acquire);
            const uint32_t cmd = rpc->cmd;
            if (cmd == M5_CMD_RESET_SLOT) {
                eng.reset_slot(rpc->slot);
            } else if (cmd == M5_CMD_PREFILL) {
                MmappedVlSpans vl_mm;
                const uint32_t n_vl = std::min<uint32_t>(rpc->pf_vl_span_count,
                                                         uint32_t(kFrontendMaxRpcVlSpans));
                bool run_prefill = true;
                if (n_vl > 0u) {
                    bool map_ok = true;
                    try {
                        for (uint32_t i = 0; i < n_vl; ++i) {
                            const RpcVlSpan& rs = rpc->pf_vl_spans[i];
                            vl_mm.map_span(rs.start_pos, rs.n_tokens, rs.n_bytes, rs.sha256, rs.shm_path,
                                           /*hidden_dim=*/3072u);
                        }
                    } catch (const std::exception& e) {
                        std::fprintf(stderr, "WARN [mistral5 rank %d]: VL span map failed: %s\n", rank, e.what());
                        vl_mm.clear();
                        map_ok = false;
                    }
                    rpc->pc_rank_ok[rank].store(map_ok ? 1u : 0u, std::memory_order_release);
                    coord.barrier();
                    for (int r = 0; r < world_size; ++r) {
                        if (rpc->pc_rank_ok[r].load(std::memory_order_acquire) == 0u) {
                            run_prefill = false;
                            break;
                        }
                    }
                }
                if (run_prefill) {
                    eng.prefill_slot(rpc->slot,
                                     std::span<const int32_t>(rpc_toks, rpc->n_tokens),
                                     rpc->want_argmax ? &tmp_tok : nullptr,
                                     rpc->want_logits ? &tmp_logits : nullptr,
                                     nullptr, vl_mm.spans,
                                     nullptr, (rpc->want_prompt_logprobs != 0u));
                }
                vl_mm.clear();
            } else if (cmd == M5_CMD_DECODE_BATCH) {
                if (rpc->decode_sampled != 0u) {
                    tmp_next.clear();
                    eng.decode_batch_sampled(std::span<const uint32_t>(rpc->decode_slots, rpc->n_batch),
                                             std::span<const int32_t>(rpc->decode_tokens, rpc->n_batch),
                                             std::span<const M5MtpSampleConfig>(rpc->decode_samples, rpc->n_batch),
                                             tmp_next);
                } else {
                    eng.decode_batch(std::span<const uint32_t>(rpc->decode_slots, rpc->n_batch),
                                     std::span<const int32_t>(rpc->decode_tokens, rpc->n_batch),
                                     rpc->want_argmax ? &tmp_next : nullptr,
                                     rpc->want_logits ? &tmp_logits : nullptr);
                }
            } else if (cmd == M5_CMD_DECODE_MTP) {
                tmp_mtp_out.clear();
                const M5MtpSampleConfig scfg = rpc->mtp_sample;
                eng.decode_mtp_step(rpc->mtp_slot, rpc->mtp_last_tok, rpc->mtp_max_new,
                                    tmp_mtp_out, nullptr, nullptr, nullptr,
                                    rpc->mtp_gamma, &scfg);
            } else if (cmd == M5_CMD_DECODE_MTP_BATCH) {
                const uint32_t nb = std::min<uint32_t>(rpc->mtp_batch_n, 8u);
                std::vector<std::vector<int32_t>> tmp_bursts;
                eng.decode_mtp_batch(std::span<const uint32_t>(rpc->mtp_batch_slots, nb),
                                     std::span<const int32_t>(rpc->mtp_batch_last_toks, nb),
                                     std::span<const uint32_t>(rpc->mtp_batch_max_new, nb),
                                     tmp_bursts, nullptr, nullptr,
                                     rpc->mtp_batch_gamma,
                                     std::span<const M5MtpSampleConfig>(rpc->mtp_batch_samples, nb));
            } else if (cmd == M5_CMD_PREFILL_SHORT_BATCH) {
                const uint32_t nb = std::min<uint32_t>(rpc->pf_batch_n, 8u);
                std::vector<uint32_t> pslots;
                std::vector<std::span<const int32_t>> tok_spans;
                std::vector<uint8_t> want_logits_mask;
                pslots.reserve(nb);
                tok_spans.reserve(nb);
                want_logits_mask.reserve(nb);
                for (uint32_t i = 0; i < nb; ++i) {
                    pslots.push_back(rpc->pf_batch_slots[i]);
                    tok_spans.emplace_back(rpc_toks + rpc->pf_batch_offs[i],
                                           size_t(rpc->pf_batch_lens[i]));
                    want_logits_mask.push_back(rpc->pf_batch_want_logits[i]);
                }
                eng.prefill_short_batch(pslots, tok_spans, want_logits_mask, nullptr, nullptr);
            } else if (cmd == M5_CMD_PREFIX_RESTORE) {
                const uint32_t plen = rpc->pc_prefix_len;
                const uint32_t n_vl = std::min<uint32_t>(rpc->pc_vl_span_count,
                                                         uint32_t(kFrontendMaxRpcVlSpans));
                std::vector<VlPrefixSpan> vls;
                vls.reserve(n_vl);
                for (uint32_t i = 0; i < n_vl; ++i) vls.push_back(rpc->pc_vl_spans[i]);
                bool local_ok = false;
                M5RestoreBundle bundle;
                if (prefix_cache && plen > 0u) {
                    try {
                        const M5PrefixKeys keys = compute_m5_prefix_keys(rpc_toks, size_t(plen), &vls);
                        local_ok = prefix_cache->prepare_restore(keys, bundle) && bundle.snap != nullptr;
                    } catch (const std::exception& e) {
                        std::fprintf(stderr, "WARN [mistral5 rank %d]: prefix prepare_restore failed: %s\n",
                                     rank, e.what());
                        local_ok = false;
                    }
                }
                rpc->pc_rank_ok[rank].store(local_ok ? 1u : 0u, std::memory_order_release);
                coord.barrier();
                bool all_ok = true;
                for (int r = 0; r < world_size; ++r) {
                    if (rpc->pc_rank_ok[r].load(std::memory_order_acquire) == 0u) {
                        all_ok = false;
                        break;
                    }
                }
                if (all_ok) {
                    if (!bundle.block_ptrs.empty()) {
                        eng.import_kv_blocks(rpc->slot, 0u, bundle.block_ptrs, &bundle.block_dev_vas);
                    }
                    eng.import_boundary_state(rpc->slot, *bundle.snap);
                }
            } else if (cmd == M5_CMD_PREFIX_SAVE) {
                const uint32_t slen = rpc->pc_prefix_len;
                if (prefix_cache && slen > 0u) {
                    try {
                        const uint32_t n_vl = std::min<uint32_t>(rpc->pc_vl_span_count,
                                                                 uint32_t(kFrontendMaxRpcVlSpans));
                        std::vector<VlPrefixSpan> vls;
                        vls.reserve(n_vl);
                        for (uint32_t i = 0; i < n_vl; ++i) vls.push_back(rpc->pc_vl_spans[i]);
                        const M5PrefixKeys keys = compute_m5_prefix_keys(rpc_toks, size_t(slen), &vls);
                        std::vector<uint32_t> missing;
                        auto bufs = prefix_cache->acquire_missing_blocks(keys, missing);
                        std::vector<uint8_t*> ptrs(bufs.size(), nullptr);
                        std::vector<uint64_t> dev_vas(bufs.size(), 0ull);
                        for (size_t i = 0; i < bufs.size(); ++i) {
                            ptrs[i] = bufs[i].host_ptr;
                            dev_vas[i] = bufs[i].dev_va;
                        }
                        M5BoundarySnapshot snap;
                        try {
                            if (!missing.empty()) {
                                eng.export_kv_blocks(rpc->slot, missing, ptrs, &dev_vas);
                            }
                            eng.export_boundary_state(rpc->slot, snap);
                        } catch (...) {
                            prefix_cache->release_uncommitted_blocks(bufs);
                            throw;
                        }
                        prefix_cache->commit_checkpoint(keys, missing, std::move(bufs), std::move(snap));
                    } catch (const std::exception& e) {
                        std::fprintf(stderr, "WARN [mistral5 rank %d]: prefix save skipped: %s\n", rank, e.what());
                    }
                }
            } else if (cmd == M5_CMD_QUIT) {
                rpc->done_workers.fetch_add(1u, std::memory_order_release);
                return 0;
            }
            m5_publish_hbm(rpc, rank, eng.hbm_budget());
            rpc->done_workers.fetch_add(1u, std::memory_order_release);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FATAL [mistral5 rank %d mod %d]: %s\n", rank, module_id, e.what());
        rpc->worker_error.store(1u, std::memory_order_release);
        rpc->shutdown_req.store(1u, std::memory_order_release);
        coord.signal_error();
        return 1;
    }
}

Mistral5ModelBackend::Mistral5ModelBackend(Mistral5Engine& engine) : engine_(engine) {
    const auto& c = engine_.config();
    caps_.model_family = "mistral5";
    caps_.architecture_tag = "NemoChonk-Nano-95B-A7B-Preview";
    caps_.world_size = 1;
    caps_.tp_size = 1;
    caps_.dp_groups = 1;
    caps_.ep_size = 1;
    caps_.max_seq_len = int(engine_.kv_cap());
    caps_.max_slots_per_rank = int(engine_.max_slots());
    caps_.vocab_size = int(c.vocab);
    caps_.supports_paged_kv = true;
    caps_.supports_speculative_decode = engine_.has_mtp();
    caps_.supports_vision = false;
    caps_.supports_nvme_prefix_l2 = false;
    caps_.supports_guided_decoding = false;
    caps_.supports_on_device_sampling = true;
    caps_.supports_on_device_penalties = true;
}

Mistral5ModelBackend::Mistral5ModelBackend(Mistral5Engine& engine,
                                           int tp_rank,
                                           int tp_world,
                                           ShmCoord* coord,
                                           M5ServerRpc* rpc,
                                           int32_t* rpc_toks,
                                           size_t rpc_toks_cap,
                                           Mistral5PrefixCache* prefix_cache,
                                           std::shared_ptr<VisionPipeline> vision,
                                           bool guided_enabled)
    : engine_(engine),
      tp_rank_(tp_rank),
      tp_world_(tp_world),
      coord_(coord),
      rpc_(rpc),
      rpc_toks_(rpc_toks),
      rpc_toks_cap_(rpc_toks_cap),
      prefix_cache_(prefix_cache),
      vision_(std::move(vision)) {
    const auto& c = engine_.config();
    caps_.model_family = "mistral5";
    caps_.architecture_tag = "NemoChonk-Nano-95B-A7B-Preview";
    caps_.world_size = tp_world_;
    caps_.tp_size = tp_world_;
    caps_.dp_groups = 1;
    caps_.ep_size = tp_world_;
    caps_.max_seq_len = int(engine_.kv_cap());
    caps_.max_slots_per_rank = int(engine_.max_slots());
    caps_.vocab_size = int(c.vocab);
    caps_.supports_paged_kv = true;
    caps_.supports_speculative_decode = engine_.has_mtp();
    caps_.supports_vision = (vision_ != nullptr && vision_->client() != nullptr && vision_->client()->enabled());
    caps_.supports_nvme_prefix_l2 = (prefix_cache_ != nullptr && !prefix_cache_->config().disk_dir.empty());
    caps_.supports_guided_decoding = guided_enabled;
    caps_.supports_on_device_sampling = true;
    caps_.supports_on_device_penalties = true;
    m5_publish_hbm(rpc_, tp_rank_, engine_.hbm_budget());
    if (rpc_ != nullptr) {
        rpc_->rank0_pid.store(int32_t(::getpid()), std::memory_order_release);
        rpc_->mtp_enabled = engine_.has_mtp() ? 1u : 0u;
        rpc_->mtp_depth = engine_.has_mtp() ? engine_.mtp_depth() : 0u;
    }
}

void Mistral5ModelBackend::rpc_begin(uint32_t cmd) {
    if (!rpc_ || tp_world_ <= 1) return;
    if (rpc_->worker_error.load(std::memory_order_acquire) != 0u || (coord_ && coord_->has_error())) {
        throw std::runtime_error("mistral5: TP worker already in error state");
    }
    rpc_->done_workers.store(0u, std::memory_order_release);
    rpc_->cmd = cmd;
    rpc_in_flight_ = true;
    rpc_->seq.fetch_add(1u, std::memory_order_release);
}

void Mistral5ModelBackend::rpc_wait() {
    if (!rpc_ || tp_world_ <= 1) return;
    constexpr auto kRpcWaitTimeout = std::chrono::seconds(300);
    const auto deadline = std::chrono::steady_clock::now() + kRpcWaitTimeout;
    uint32_t spins = 0u;
    while (rpc_->done_workers.load(std::memory_order_acquire) < uint32_t(tp_world_ - 1)) {
        if (rpc_->worker_error.load(std::memory_order_acquire) != 0u || (coord_ && coord_->has_error())) {
            rpc_in_flight_ = false;
            throw std::runtime_error("mistral5: TP worker error detected during collective RPC");
        }
        // Poll the wall clock only every 4096 spins so the hot microsecond path stays overhead-free.
        if ((++spins & 4095u) == 0u && std::chrono::steady_clock::now() > deadline) {
            rpc_->worker_error.store(1u, std::memory_order_release);
            rpc_->shutdown_req.store(1u, std::memory_order_release);
            if (coord_) coord_->signal_error();
            rpc_in_flight_ = false;
            std::fprintf(stderr, "FATAL [mistral5 rank %d]: TP collective RPC (cmd=%u) timed out after 300s\n",
                         tp_rank_, rpc_->cmd);
            throw std::runtime_error("mistral5: TP collective RPC timed out after 300s");
        }
        m5_cpu_relax();
    }
    rpc_in_flight_ = false;
    if (rpc_->worker_error.load(std::memory_order_acquire) != 0u || (coord_ && coord_->has_error())) {
        throw std::runtime_error("mistral5: TP worker error detected");
    }
}

HbmBudgetSnapshot Mistral5ModelBackend::hbm_budget_snapshot() const {
    return engine_.hbm_budget();
}

size_t Mistral5ModelBackend::slot_position(int slot) const noexcept {
    if (slot < 0 || uint32_t(slot) >= engine_.max_slots()) return 0u;
    return size_t(engine_.slot_position(uint32_t(slot)));
}

bool Mistral5ModelBackend::can_admit_slot_tokens(size_t est_tokens) const noexcept {
    return engine_.can_admit_slot_tokens(uint32_t(est_tokens));
}

void Mistral5ModelBackend::clear_pending_junction(int slot) noexcept {
    if (slot < 0 || slot >= 8) return;
    pending_junction_pos_[slot] = 0u;
    pending_junction_prompt_[slot].clear();
    pending_junction_vl_[slot].clear();
}

void Mistral5ModelBackend::save_pending_junction(int slot) {
    if (!prefix_cache_ || slot < 0 || slot >= 8) return;
    const uint32_t jpos = pending_junction_pos_[slot];
    if (jpos == 0u || pending_junction_prompt_[slot].size() != size_t(jpos)) {
        clear_pending_junction(slot);
        return;
    }
    // Move prompt & VL spans into local owning storage BEFORE clearing per-slot state so
    // prefix_capture_restore() never dereferences pointers to cleared vectors (UB / ASan).
    std::vector<int32_t> saved_prompt = std::move(pending_junction_prompt_[slot]);
    std::vector<VlPrefixSpan> saved_vl = std::move(pending_junction_vl_[slot]);
    clear_pending_junction(slot);

    PrefixTransferRequest sr{};
    sr.mode = PrefixTransferMode::Save;
    sr.slot = slot;
    sr.prompt_ids = saved_prompt.data();
    sr.n_prompt_ids = size_t(jpos);
    sr.vl_prefix_spans = saved_vl.empty() ? nullptr : saved_vl.data();
    sr.n_vl_prefix_spans = saved_vl.size();
    sr.prefix_len = size_t(jpos);
    const M5PrefixKeys jkeys = compute_m5_prefix_keys(sr.prompt_ids, sr.n_prompt_ids, &saved_vl);
    try {
        PrefixTransferResult sres{};
        prefix_capture_restore(sr, sres);
        if (sres.ok) prefix_cache_->mark_junction(jkeys.full_key);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "WARN [mistral5]: Y4 junction save at %u skipped: %s\n", jpos, e.what());
    }
}

void Mistral5ModelBackend::release_slot(int slot) {
    clear_pending_junction(slot);
    if (slot < 0 || uint32_t(slot) >= engine_.max_slots()) return;
    if (rpc_ && tp_world_ > 1) {
        if (!rpc_in_flight_ && rpc_->worker_error.load(std::memory_order_acquire) == 0u) {
            rpc_->slot = uint32_t(slot);
            rpc_begin(M5_CMD_RESET_SLOT);
            engine_.reset_slot(uint32_t(slot));
            rpc_wait();
        }
    } else {
        engine_.reset_slot(uint32_t(slot));
    }
}

void Mistral5ModelBackend::poll_auxiliary_work() {
    if (vision_) vision_->drain_hpu_jobs();
}

void Mistral5ModelBackend::shutdown() {
    if (rpc_ != nullptr && tp_world_ > 1 && !quit_sent_) {
        quit_sent_ = true;
        rpc_->done_workers.store(0u, std::memory_order_release);
        rpc_->cmd = M5_CMD_QUIT;
        rpc_->seq.fetch_add(1u, std::memory_order_release);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (rpc_->done_workers.load(std::memory_order_acquire) < uint32_t(tp_world_ - 1) &&
               rpc_->worker_error.load(std::memory_order_acquire) == 0u &&
               std::chrono::steady_clock::now() < deadline) {
            m5_cpu_relax();
        }
        rpc_->rank0_exited.store(1u, std::memory_order_release);
    }
}

void Mistral5ModelBackend::prefill_chunk(const PrefillChunkRequest& req, PrefillChunkResult& out) {
    const auto t0 = std::chrono::steady_clock::now();
    out = PrefillChunkResult{};
    if (!req.tokens || req.n_tokens == 0u) return;

    // Y4: If a 64-tok grid junction lies strictly inside this prefill slice, split once at the
    // verified junction position, commit the junction checkpoint, then execute the remainder.
    if (!req.want_prompt_logprobs && prefix_cache_ != nullptr && req.slot >= 0 && req.slot < 8 &&
        pending_junction_pos_[req.slot] > 0u) {
        const uint32_t jpos = pending_junction_pos_[req.slot];
        const uint32_t cur_pos = req.reset_slot_first ? 0u : engine_.slot_position(uint32_t(req.slot));
        const uint64_t end_pos = uint64_t(cur_pos) + uint64_t(req.n_tokens);
        const auto& jp = pending_junction_prompt_[req.slot];
        if (cur_pos >= jpos || jp.size() != size_t(jpos)) {
            clear_pending_junction(req.slot);
        } else if (cur_pos < jpos && end_pos >= uint64_t(jpos)) {
            // Y4 P2-1: If any VL span crosses jpos (s0 < jpos < s1), retreat jpos to s0 (fixed point)
            // so 100% of VL spans land cleanly in either vl_head or vl_tail (zero silent image drops).
            std::vector<M5VlSpanRange> vl_ranges;
            if (req.vl_spans && req.n_vl_spans > 0u) {
                vl_ranges.reserve(req.n_vl_spans);
                for (size_t i = 0u; i < req.n_vl_spans; ++i) {
                    vl_ranges.push_back(M5VlSpanRange{req.vl_spans[i].start_pos, req.vl_spans[i].n_tokens});
                }
            }
            const M5JunctionVlSplit split = plan_m5_junction_vl_split(
                jpos, cur_pos, vl_ranges.empty() ? nullptr : vl_ranges.data(), vl_ranges.size());
            if (split.aligned_jpos == 0u) {
                clear_pending_junction(req.slot);
            } else {
                const uint32_t eff_jpos = split.aligned_jpos;
                if (split.retreated) {
                    pending_junction_pos_[req.slot] = eff_jpos;
                    pending_junction_prompt_[req.slot].resize(size_t(eff_jpos));
                    auto& pvl = pending_junction_vl_[req.slot];
                    pvl.erase(std::remove_if(pvl.begin(), pvl.end(), [&](const VlPrefixSpan& vs) {
                        if (vs.start_pos < 0 || vs.n_tokens <= 0) return true;
                        const uint64_t s1 = uint64_t(vs.start_pos) + uint64_t(vs.n_tokens);
                        return s1 > uint64_t(eff_jpos);
                    }), pvl.end());
                }
                const size_t cut = size_t(eff_jpos - cur_pos);
                const bool slice_matches = (std::memcmp(req.tokens, jp.data() + cur_pos, cut * sizeof(int32_t)) == 0);
                if (!slice_matches) {
                    clear_pending_junction(req.slot);
                } else if (cut < req.n_tokens) {
                    std::vector<BackendVlSpan> vl_head, vl_tail;
                    vl_head.reserve(split.head_indices.size());
                    vl_tail.reserve(split.tail_indices.size());
                    for (size_t idx : split.head_indices) vl_head.push_back(req.vl_spans[idx]);
                    for (size_t idx : split.tail_indices) vl_tail.push_back(req.vl_spans[idx]);
                    PrefillChunkRequest p1 = req;
                    p1.n_tokens = cut;
                    p1.vl_spans = vl_head.empty() ? nullptr : vl_head.data();
                    p1.n_vl_spans = vl_head.size();
                    p1.want_argmax = false;
                    p1.want_logits = false;
                    p1.want_prompt_logprobs = false;
                    PrefillChunkResult r1{};
                    // Save pending junction before recursing so the inner call runs unsplit and saves after p1.
                    const uint32_t saved_jpos = pending_junction_pos_[req.slot];
                    pending_junction_pos_[req.slot] = 0u;
                    try {
                        prefill_chunk(p1, r1);
                    } catch (...) {
                        clear_pending_junction(req.slot);
                        throw;
                    }
                    pending_junction_pos_[req.slot] = saved_jpos;
                    save_pending_junction(req.slot);

                    PrefillChunkRequest p2 = req;
                    p2.tokens = req.tokens + cut;
                    p2.n_tokens = req.n_tokens - cut;
                    p2.vl_spans = vl_tail.empty() ? nullptr : vl_tail.data();
                    p2.n_vl_spans = vl_tail.size();
                    p2.reset_slot_first = false;
                    prefill_chunk(p2, out);
                    out.prefill_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count();
                    return;
                }
            }
        }
    }

    std::vector<VlSpan> vl_spans;
    std::vector<RpcVlSpan> rpc_vl;
    if (req.vl_spans && req.n_vl_spans > 0u) {
        const size_t nv = std::min<size_t>(req.n_vl_spans, size_t(kFrontendMaxRpcVlSpans));
        vl_spans.reserve(nv);
        rpc_vl.reserve(nv);
        for (size_t i = 0; i < nv; ++i) {
            const BackendVlSpan& bs = req.vl_spans[i];
            VlSpan vs{};
            vs.start_pos = bs.start_pos;
            vs.n_tokens = bs.n_tokens;
            vs.bf16_data = bs.bf16_data;
            std::memcpy(vs.sha256.data(), bs.sha256, 32u);
            vl_spans.push_back(vs);
            RpcVlSpan rs{};
            rs.start_pos = bs.start_pos;
            rs.n_tokens = bs.n_tokens;
            rs.n_bytes = bs.n_bytes;
            std::memcpy(rs.sha256, bs.sha256, 32u);
            std::memcpy(rs.shm_path, bs.shm_path, sizeof(rs.shm_path));
            rpc_vl.push_back(rs);
        }
    }
    const std::span<const int32_t> tok_span(req.tokens, req.n_tokens);
    int32_t next_tok = -1;

    if (rpc_ && tp_world_ > 1) {
        if (req.n_tokens > rpc_toks_cap_) {
            throw std::runtime_error("mistral5: prefill_chunk exceeded rpc_toks_cap");
        }
        if (req.reset_slot_first) {
            rpc_->slot = uint32_t(req.slot);
            rpc_begin(M5_CMD_RESET_SLOT);
            engine_.reset_slot(uint32_t(req.slot));
            rpc_wait();
        }
        std::memcpy(rpc_toks_, req.tokens, req.n_tokens * sizeof(int32_t));
        rpc_->slot = uint32_t(req.slot);
        rpc_->n_tokens = uint32_t(req.n_tokens);
        rpc_->want_logits = req.want_logits ? 1u : 0u;
        rpc_->want_argmax = req.want_argmax ? 1u : 0u;
        rpc_->want_prompt_logprobs = req.want_prompt_logprobs ? 1u : 0u;
        rpc_->pf_vl_span_count = uint32_t(rpc_vl.size());
        for (size_t i = 0; i < rpc_vl.size(); ++i) rpc_->pf_vl_spans[i] = rpc_vl[i];
        if (!rpc_vl.empty()) {
            for (int r = 0; r < tp_world_; ++r) rpc_->pc_rank_ok[r].store(0u, std::memory_order_release);
        }
        rpc_begin(M5_CMD_PREFILL);
        bool run_prefill = true;
        try {
            if (!rpc_vl.empty()) {
                rpc_->pc_rank_ok[tp_rank_].store(1u, std::memory_order_release);
                coord_->barrier();
                for (int r = 0; r < tp_world_; ++r) {
                    if (rpc_->pc_rank_ok[r].load(std::memory_order_acquire) == 0u) {
                        run_prefill = false;
                        break;
                    }
                }
            }
            if (run_prefill) {
                engine_.prefill_slot(uint32_t(req.slot), tok_span,
                                     req.want_argmax ? &next_tok : nullptr,
                                     req.want_logits ? &out.logits : nullptr,
                                     nullptr, vl_spans,
                                     req.want_prompt_logprobs ? &out.prompt_lps : nullptr,
                                     req.want_prompt_logprobs);
            }
        } catch (...) {
            rpc_->worker_error.store(1u, std::memory_order_release);
            rpc_->shutdown_req.store(1u, std::memory_order_release);
            if (coord_) coord_->signal_error();
            rpc_in_flight_ = false;
            throw;
        }
        rpc_wait();
        if (!run_prefill) {
            throw std::runtime_error("mistral5: VL span mmap failed on one or more TP worker ranks");
        }
    } else {
        if (req.reset_slot_first) {
            engine_.reset_slot(uint32_t(req.slot));
        }
        engine_.prefill_slot(uint32_t(req.slot), tok_span,
                             req.want_argmax ? &next_tok : nullptr,
                             req.want_logits ? &out.logits : nullptr,
                             nullptr, vl_spans,
                             req.want_prompt_logprobs ? &out.prompt_lps : nullptr,
                             req.want_prompt_logprobs);
    }
    out.next_token = next_tok;
    if (!req.want_prompt_logprobs && prefix_cache_ != nullptr && req.slot >= 0 && req.slot < 8 &&
        pending_junction_pos_[req.slot] > 0u &&
        engine_.slot_position(uint32_t(req.slot)) == pending_junction_pos_[req.slot]) {
        save_pending_junction(req.slot);
    }
    out.prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void Mistral5ModelBackend::prefill_batch(const PrefillBatchRequest& req, PrefillBatchResult& out) {
    const auto t0 = std::chrono::steady_clock::now();
    out = PrefillBatchResult{};
    const size_t nb = std::min<size_t>(req.slots.size(), 8u);
    if (nb == 0u) return;

    std::vector<uint32_t> pslots;
    std::vector<std::span<const int32_t>> tok_spans;
    pslots.reserve(nb);
    tok_spans.reserve(nb);
    for (size_t i = 0; i < nb; ++i) {
        pslots.push_back(uint32_t(req.slots[i]));
        tok_spans.emplace_back(req.token_ptrs[i], req.token_lens[i]);
    }
    if (rpc_ && tp_world_ > 1) {
        size_t off = 0u;
        rpc_->pf_batch_n = uint32_t(nb);
        for (size_t i = 0; i < nb; ++i) {
            const size_t len = req.token_lens[i];
            if (off + len > rpc_toks_cap_) {
                throw std::runtime_error("mistral5: prefill_batch exceeded rpc_toks_cap");
            }
            std::memcpy(rpc_toks_ + off, req.token_ptrs[i], len * sizeof(int32_t));
            rpc_->pf_batch_slots[i] = uint32_t(req.slots[i]);
            rpc_->pf_batch_offs[i] = uint32_t(off);
            rpc_->pf_batch_lens[i] = uint32_t(len);
            rpc_->pf_batch_want_logits[i] = (i < req.want_logits.size()) ? req.want_logits[i] : 0u;
            off += len;
        }
        rpc_begin(M5_CMD_PREFILL_SHORT_BATCH);
        try {
            engine_.prefill_short_batch(pslots, tok_spans, req.want_logits, &out.next_tokens, &out.logits);
        } catch (...) {
            rpc_->worker_error.store(1u, std::memory_order_release);
            rpc_->shutdown_req.store(1u, std::memory_order_release);
            if (coord_) coord_->signal_error();
            rpc_in_flight_ = false;
            throw;
        }
        rpc_wait();
    } else {
        engine_.prefill_short_batch(pslots, tok_spans, req.want_logits, &out.next_tokens, &out.logits);
    }
    out.prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

DecodeStepResult Mistral5ModelBackend::decode_step(const DecodeStepRequest& req) {
    const auto t0 = std::chrono::steady_clock::now();
    DecodeStepResult res{};
    const uint32_t s = uint32_t(req.slot);
    std::vector<int32_t> next_ids;
    std::vector<float> logits;
    engine_.decode_batch(std::span<const uint32_t>(&s, 1),
                         std::span<const int32_t>(&req.token_id, 1),
                         &next_ids,
                         req.copy_logits ? &logits : nullptr);
    if (!next_ids.empty()) {
        res.accepted_count = 1;
        res.tokens[0] = next_ids[0];
    }
    res.step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

void Mistral5ModelBackend::decode_batch(const DecodeBatchRequest& req, DecodeBatchResult& out) {
    const auto t0 = std::chrono::steady_clock::now();
    out = DecodeBatchResult{};
    const size_t B = req.slots.size();
    if (B == 0u) return;

    std::vector<uint32_t> u_slots(B);
    for (size_t i = 0; i < B; ++i) u_slots[i] = uint32_t(req.slots[i]);

    const bool mtp_on = engine_.has_mtp() || (rpc_ != nullptr && rpc_->mtp_enabled != 0u);
    if (req.spec_gamma > 0 && mtp_on && !req.want_logits && req.rem_tokens.size() == B &&
        req.sampling.size() == B) {
        const uint32_t gamma = uint32_t(req.spec_gamma);
        if (B == 1u) {
            const auto& sc0 = req.sampling[0];
            const M5MtpSampleConfig scfg{sc0.temperature, sc0.top_k, sc0.top_p, sc0.seed, sc0.stop_burst_tok,
                                         sc0.min_p, sc0.repetition_penalty, sc0.presence_penalty,
                                         sc0.frequency_penalty};
            std::vector<int32_t> mtp_toks;
            uint32_t drafted = 0, accepted = 0;
            if (rpc_ && tp_world_ > 1) {
                rpc_->mtp_slot = u_slots[0];
                rpc_->mtp_last_tok = req.cur_tokens[0];
                rpc_->mtp_max_new = req.rem_tokens[0];
                rpc_->mtp_gamma = gamma;
                rpc_->mtp_sample = scfg;
                rpc_begin(M5_CMD_DECODE_MTP);
                try {
                    engine_.decode_mtp_step(u_slots[0], req.cur_tokens[0], req.rem_tokens[0],
                                            mtp_toks, &drafted, &accepted, nullptr, gamma, &scfg);
                } catch (...) {
                    rpc_->worker_error.store(1u, std::memory_order_release);
                    rpc_->shutdown_req.store(1u, std::memory_order_release);
                    if (coord_) coord_->signal_error();
                    rpc_in_flight_ = false;
                    throw;
                }
                rpc_wait();
            } else {
                engine_.decode_mtp_step(u_slots[0], req.cur_tokens[0], req.rem_tokens[0],
                                        mtp_toks, &drafted, &accepted, nullptr, gamma, &scfg);
            }
            if (rpc_ != nullptr) {
                const size_t n_pub = std::min<size_t>(mtp_toks.size(), 8);
                rpc_->mtp_out_count = uint32_t(n_pub);
                rpc_->mtp_drafted = drafted;
                rpc_->mtp_accepted = accepted;
                for (size_t i = 0; i < n_pub; ++i) rpc_->mtp_out_toks[i] = mtp_toks[i];
                const M5MtpStats st = engine_.mtp_stats();
                rpc_->mtp_steps_total = st.steps;
                rpc_->mtp_drafted_total = st.drafted;
                rpc_->mtp_accepted_total = st.accepted;
            }
            out.used_spec = true;
            out.drafted = drafted;
            out.accepted = accepted;
            out.bursts.push_back(std::move(mtp_toks));
            out.step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return;
        } else {
            std::vector<M5MtpSampleConfig> scfgs;
            scfgs.reserve(B);
            for (size_t i = 0; i < B; ++i) {
                const auto& sci = req.sampling[i];
                scfgs.push_back(M5MtpSampleConfig{sci.temperature, sci.top_k, sci.top_p, sci.seed,
                                                  sci.stop_burst_tok, sci.min_p, sci.repetition_penalty,
                                                  sci.presence_penalty, sci.frequency_penalty});
            }
            uint32_t drafted = 0, accepted = 0;
            if (rpc_ && tp_world_ > 1) {
                rpc_->mtp_batch_n = uint32_t(B);
                rpc_->mtp_batch_gamma = gamma;
                for (size_t i = 0; i < B; ++i) {
                    rpc_->mtp_batch_slots[i] = u_slots[i];
                    rpc_->mtp_batch_last_toks[i] = req.cur_tokens[i];
                    rpc_->mtp_batch_max_new[i] = req.rem_tokens[i];
                    rpc_->mtp_batch_samples[i] = scfgs[i];
                }
                rpc_begin(M5_CMD_DECODE_MTP_BATCH);
                try {
                    engine_.decode_mtp_batch(u_slots, req.cur_tokens, req.rem_tokens, out.bursts,
                                             &drafted, &accepted, gamma,
                                             std::span<const M5MtpSampleConfig>(scfgs));
                } catch (...) {
                    rpc_->worker_error.store(1u, std::memory_order_release);
                    rpc_->shutdown_req.store(1u, std::memory_order_release);
                    if (coord_) coord_->signal_error();
                    rpc_in_flight_ = false;
                    throw;
                }
                rpc_wait();
            } else {
                engine_.decode_mtp_batch(u_slots, req.cur_tokens, req.rem_tokens, out.bursts,
                                         &drafted, &accepted, gamma,
                                         std::span<const M5MtpSampleConfig>(scfgs));
            }
            if (rpc_ != nullptr) {
                const M5MtpStats st = engine_.mtp_stats();
                rpc_->mtp_steps_total = st.steps;
                rpc_->mtp_drafted_total = st.drafted;
                rpc_->mtp_accepted_total = st.accepted;
            }
            out.used_spec = true;
            out.drafted = drafted;
            out.accepted = accepted;
            out.step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return;
        }
    }

    // Wave M5-P0.2: on-device top-K certificate sampling (zero full-logits download) whenever the caller
    // supplied sampling configs and did not ask for logits or MTP speculative decode.
    if (!req.want_logits && !req.sampling.empty() && req.spec_gamma == 0) {
        std::vector<M5MtpSampleConfig> scfgs;
        scfgs.reserve(B);
        for (size_t i = 0; i < B; ++i) {
            const BackendSamplingConfig& sc = (i < req.sampling.size()) ? req.sampling[i] : BackendSamplingConfig{};
            scfgs.push_back(M5MtpSampleConfig{sc.temperature, sc.top_k, sc.top_p, sc.seed, sc.stop_burst_tok,
                                              sc.min_p, sc.repetition_penalty, sc.presence_penalty,
                                              sc.frequency_penalty});
        }
        if (rpc_ && tp_world_ > 1) {
            rpc_->n_batch = uint32_t(B);
            rpc_->want_logits = 0u;
            rpc_->want_argmax = 0u;
            rpc_->decode_sampled = 1u;
            for (size_t i = 0; i < B && i < 8u; ++i) {
                rpc_->decode_slots[i] = u_slots[i];
                rpc_->decode_tokens[i] = req.cur_tokens[i];
                rpc_->decode_samples[i] = scfgs[i];
            }
            rpc_begin(M5_CMD_DECODE_BATCH);
            try {
                engine_.decode_batch_sampled(u_slots, req.cur_tokens,
                                             std::span<const M5MtpSampleConfig>(scfgs), out.next_tokens);
            } catch (...) {
                rpc_->worker_error.store(1u, std::memory_order_release);
                rpc_->shutdown_req.store(1u, std::memory_order_release);
                if (coord_) coord_->signal_error();
                rpc_in_flight_ = false;
                throw;
            }
            rpc_wait();
        } else {
            engine_.decode_batch_sampled(u_slots, req.cur_tokens,
                                         std::span<const M5MtpSampleConfig>(scfgs), out.next_tokens);
        }
        out.step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return;
    }

    if (rpc_ && tp_world_ > 1) {
        rpc_->n_batch = uint32_t(B);
        for (size_t i = 0; i < B; ++i) {
            rpc_->decode_slots[i] = u_slots[i];
            rpc_->decode_tokens[i] = req.cur_tokens[i];
        }
        rpc_->want_logits = req.want_logits ? 1u : 0u;
        rpc_->want_argmax = req.want_logits ? 0u : 1u;
        rpc_->decode_sampled = 0u;
        rpc_begin(M5_CMD_DECODE_BATCH);
        try {
            engine_.decode_batch(u_slots, req.cur_tokens,
                                 req.want_logits ? nullptr : &out.next_tokens,
                                 req.want_logits ? &out.logits : nullptr);
        } catch (...) {
            rpc_->worker_error.store(1u, std::memory_order_release);
            rpc_->shutdown_req.store(1u, std::memory_order_release);
            if (coord_) coord_->signal_error();
            rpc_in_flight_ = false;
            throw;
        }
        rpc_wait();
    } else {
        engine_.decode_batch(u_slots, req.cur_tokens,
                             req.want_logits ? nullptr : &out.next_tokens,
                             req.want_logits ? &out.logits : nullptr);
    }
    out.step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

bool Mistral5ModelBackend::slot_spec_ready(int slot) const noexcept {
    if (slot < 0 || uint32_t(slot) >= engine_.max_slots()) return false;
    return engine_.slot_mtp_ready(uint32_t(slot));
}

int Mistral5ModelBackend::spec_depth() const noexcept {
    return engine_.has_mtp() ? int(engine_.mtp_depth()) : 0;
}

void Mistral5ModelBackend::prefix_capture_restore(const PrefixTransferRequest& req, PrefixTransferResult& out) {
    const auto t0 = std::chrono::steady_clock::now();
    out = PrefixTransferResult{};
    if (!prefix_cache_ || !req.prompt_ids || req.n_prompt_ids == 0u) return;

    std::vector<VlPrefixSpan> vls;
    if (req.vl_prefix_spans && req.n_vl_prefix_spans > 0u) {
        vls.assign(req.vl_prefix_spans, req.vl_prefix_spans + req.n_vl_prefix_spans);
    }

    if (req.mode == PrefixTransferMode::Match) {
        M5PrefixMatch m;
        if (prefix_cache_->match_longest(req.prompt_ids, req.n_prompt_ids, &vls, m) && m.prefix_len > 0u) {
            out.ok = true;
            out.matched_len = m.prefix_len;
        } else if (req.record_telemetry) {
            prefix_cache_->record_miss();
        }
        if (req.record_telemetry && req.slot >= 0 && req.slot < 8) {
            const uint32_t jpos = prefix_cache_->suggest_junction(
                req.prompt_ids, req.n_prompt_ids, &vls, uint32_t(out.matched_len));
            if (jpos > 0u && jpos <= req.n_prompt_ids) {
                pending_junction_pos_[req.slot] = jpos;
                pending_junction_prompt_[req.slot].assign(req.prompt_ids, req.prompt_ids + jpos);
                pending_junction_vl_[req.slot].clear();
                for (const auto& vs : vls) {
                    if (vs.start_pos >= 0 && vs.n_tokens > 0 &&
                        uint64_t(vs.start_pos) + uint64_t(vs.n_tokens) <= uint64_t(jpos)) {
                        pending_junction_vl_[req.slot].push_back(vs);
                    }
                }
            } else {
                clear_pending_junction(req.slot);
            }
            prefix_cache_->record_prompt_grid(req.prompt_ids, req.n_prompt_ids, &vls);
        }
    } else if (req.mode == PrefixTransferMode::Restore) {
        const size_t plen = req.prefix_len;
        if (plen == 0u || plen > req.n_prompt_ids) return;
        if (rpc_ && tp_world_ > 1) {
            if (plen > rpc_toks_cap_) {
                if (req.record_telemetry) prefix_cache_->record_miss();
                return;
            }
            std::memcpy(rpc_toks_, req.prompt_ids, plen * sizeof(int32_t));
            const size_t n_vl = std::min<size_t>(vls.size(), size_t(kFrontendMaxRpcVlSpans));
            rpc_->slot = uint32_t(req.slot);
            rpc_->pc_prefix_len = uint32_t(plen);
            rpc_->pc_vl_span_count = uint32_t(n_vl);
            for (size_t i = 0; i < n_vl; ++i) rpc_->pc_vl_spans[i] = vls[i];
            for (int r = 0; r < tp_world_; ++r) rpc_->pc_rank_ok[r].store(0u, std::memory_order_release);
            rpc_begin(M5_CMD_PREFIX_RESTORE);
            bool all_ok = true;
            try {
                const M5PrefixKeys keys = compute_m5_prefix_keys(req.prompt_ids, plen, &vls);
                M5RestoreBundle bundle;
                bool local_ok = false;
                try {
                    local_ok = prefix_cache_->prepare_restore(keys, bundle) && bundle.snap != nullptr;
                } catch (...) {
                    local_ok = false;
                }
                rpc_->pc_rank_ok[tp_rank_].store(local_ok ? 1u : 0u, std::memory_order_release);
                coord_->barrier();
                for (int r = 0; r < tp_world_; ++r) {
                    if (rpc_->pc_rank_ok[r].load(std::memory_order_acquire) == 0u) {
                        all_ok = false;
                        break;
                    }
                }
                if (all_ok) {
                    if (!bundle.block_ptrs.empty()) {
                        engine_.import_kv_blocks(uint32_t(req.slot), 0u, bundle.block_ptrs, &bundle.block_dev_vas);
                    }
                    engine_.import_boundary_state(uint32_t(req.slot), *bundle.snap);
                    engine_.reset_slot_prompt_history(uint32_t(req.slot),
                                                      std::span<const int32_t>(req.prompt_ids, plen));
                }
            } catch (...) {
                rpc_->worker_error.store(1u, std::memory_order_release);
                rpc_->shutdown_req.store(1u, std::memory_order_release);
                if (coord_) coord_->signal_error();
                rpc_in_flight_ = false;
                throw;
            }
            rpc_wait();
            out.ok = all_ok;
            out.matched_len = all_ok ? plen : 0u;
            if (all_ok) prefix_cache_->record_hit(uint32_t(plen));
            else prefix_cache_->record_miss();
        } else {
            const M5PrefixKeys keys = compute_m5_prefix_keys(req.prompt_ids, plen, &vls);
            M5RestoreBundle bundle;
            if (prefix_cache_->prepare_restore(keys, bundle) && bundle.snap != nullptr) {
                if (!bundle.block_ptrs.empty()) {
                    engine_.import_kv_blocks(uint32_t(req.slot), 0u, bundle.block_ptrs, &bundle.block_dev_vas);
                }
                engine_.import_boundary_state(uint32_t(req.slot), *bundle.snap);
                engine_.reset_slot_prompt_history(uint32_t(req.slot),
                                                  std::span<const int32_t>(req.prompt_ids, plen));
                out.ok = true;
                out.matched_len = plen;
                prefix_cache_->record_hit(uint32_t(plen));
            } else {
                prefix_cache_->record_miss();
            }
        }
    } else if (req.mode == PrefixTransferMode::Save) {
        const size_t slen = req.prefix_len;
        if (slen == 0u || slen > req.n_prompt_ids) return;
        prefix_cache_->record_prompt_grid(req.prompt_ids, slen, &vls);
        const M5PrefixKeys check_keys = compute_m5_prefix_keys(req.prompt_ids, slen, &vls);
        if (prefix_cache_->has_checkpoint(check_keys.full_key)) {
            out.ok = true;
            out.matched_len = slen;
            return;
        }
        auto do_local_save = [&]() {
            std::vector<uint32_t> missing;
            auto bufs = prefix_cache_->acquire_missing_blocks(check_keys, missing);
            std::vector<uint8_t*> ptrs(bufs.size(), nullptr);
            std::vector<uint64_t> dev_vas(bufs.size(), 0ull);
            for (size_t i = 0; i < bufs.size(); ++i) {
                ptrs[i] = bufs[i].host_ptr;
                dev_vas[i] = bufs[i].dev_va;
            }
            M5BoundarySnapshot snap;
            try {
                if (!missing.empty()) {
                    engine_.export_kv_blocks(uint32_t(req.slot), missing, ptrs, &dev_vas);
                }
                engine_.export_boundary_state(uint32_t(req.slot), snap);
            } catch (...) {
                prefix_cache_->release_uncommitted_blocks(bufs);
                throw;
            }
            prefix_cache_->commit_checkpoint(check_keys, missing, std::move(bufs), std::move(snap));
        };
        if (rpc_ && tp_world_ > 1) {
            if (slen > rpc_toks_cap_) return;
            std::memcpy(rpc_toks_, req.prompt_ids, slen * sizeof(int32_t));
            const size_t n_vl = std::min<size_t>(vls.size(), size_t(kFrontendMaxRpcVlSpans));
            rpc_->slot = uint32_t(req.slot);
            rpc_->pc_prefix_len = uint32_t(slen);
            rpc_->pc_vl_span_count = uint32_t(n_vl);
            for (size_t i = 0; i < n_vl; ++i) rpc_->pc_vl_spans[i] = vls[i];
            rpc_begin(M5_CMD_PREFIX_SAVE);
            try {
                do_local_save();
            } catch (...) {
                // Still wait for workers to complete M5_CMD_PREFIX_SAVE cleanly (save is non-collective).
                rpc_wait();
                throw;
            }
            rpc_wait();
        } else {
            do_local_save();
        }
        out.ok = true;
        out.matched_len = slen;
    }
    out.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

PrefixCacheTelemetry Mistral5ModelBackend::prefix_cache_telemetry() const {
    PrefixCacheTelemetry t{};
    if (!prefix_cache_) return t;
    const M5PrefixCacheStats pcs = prefix_cache_->stats();
    t.enabled = true;
    t.hits = pcs.hits;
    t.misses = pcs.misses;
    t.cached_tokens_total = pcs.cached_tokens_total;
    t.used_bytes = pcs.used_bytes;
    t.budget_bytes = pcs.budget_bytes;
    t.blocks = pcs.num_blocks;
    t.ckpts = pcs.num_ckpts;
    t.disk_hits = pcs.disk_hits;
    t.disk_writes = pcs.disk_writes;
    t.disk_corrupt_rejects = pcs.disk_corrupt_rejects;
    return t;
}

bool Mistral5ModelBackend::encode_vision(const VisionEncodeRequest& req, VisionEncodeResult& out) {
    out = VisionEncodeResult{};
    if (!vision_ || !req.specs) {
        out.err = "Vision pipeline is not initialized";
        out.http_status = 500;
        return false;
    }
    std::vector<VisionImageReqSpec> specs(req.specs, req.specs + req.n_specs);
    out.ok = vision_->encode_images(specs, out.spans, out.err, out.http_status,
                                    out.used_endpoint, out.allow_sidecar_fallback);
    return out.ok;
}

void Mistral5ModelBackend::populate_backend_health(nlohmann::ordered_json& j) const {
    j["comm_backend"] = engine_.comm_backend_name();
    if (tp_world_ > 1) {
        const CommStats cs = engine_.comm_stats();
        ojson cj;
        cj["ag_inbox_fast_calls"] = cs.ag_inbox_fast_calls;
        cj["ag_direct_rtr_elided"] = cs.ag_direct_rtr_elided;
        cj["ag_direct_rtr_calls"] = cs.ag_direct_rtr_calls;
        cj["ar_inbox_tpc_fast_calls"] = cs.ar_inbox_tpc_fast_calls;
        cj["ar_inbox_edma_fast_calls"] = cs.ar_inbox_edma_fast_calls;
        cj["ar_sibo_fp32_calls"] = cs.ar_sibo_fp32_calls;
        cj["ar_tpc_pipelined_calls"] = cs.ar_tpc_pipelined_calls;
        cj["ar_edma_pipelined_calls"] = cs.ar_edma_pipelined_calls;
        cj["ar_edma_single_slice_calls"] = cs.ar_edma_single_slice_calls;
        cj["rs_inbox_tpc_fast_calls"] = cs.rs_inbox_tpc_fast_calls;
        cj["rs_inbox_edma_fast_calls"] = cs.rs_inbox_edma_fast_calls;
        cj["rs_sibo_fp32_calls"] = cs.rs_sibo_fp32_calls;
        cj["rs_tpc_pipelined_calls"] = cs.rs_tpc_pipelined_calls;
        cj["rs_edma_pipelined_calls"] = cs.rs_edma_pipelined_calls;
        cj["rs_edma_single_slice_calls"] = cs.rs_edma_single_slice_calls;
        cj["va_reg_cache_hits"] = cs.va_reg_cache_hits;
        cj["va_oob_fallback_calls"] = cs.va_oob_fallback_calls;
        cj["host_credit_stalls"] = cs.host_credit_stalls;
        cj["pdma_inbox_flushes"] = cs.pdma_inbox_flushes;
        j["comm_stats"] = std::move(cj);
    }
    const HbmBudgetSnapshot hb = engine_.hbm_budget();
    constexpr double kMib = double(1ull << 20);
    ojson ranks_arr = ojson::array();
    double max_cp_mib = 0.0;
    uint64_t max_evict = 0;
    if (rpc_ == nullptr) {
        ojson e;
        e["rank"] = 0;
        e["weights_mib"] = double(hb.weights_bytes) / kMib;
        e["kv_mib"] = double(hb.kv_fix_bytes) / kMib;
        e["free_mib"] = double(hb.synapse_free_bytes) / kMib;
        e["code_pool_used_mib"] = double(hb.code_pool_used_bytes) / kMib;
        e["code_pool_cap_bytes"] = hb.code_pool_cap_bytes;
        e["code_pool_evictions"] = hb.code_pool_evictions;
        e["kv_pages_used"] = hb.kv_pages_used;
        e["kv_pages_total"] = hb.kv_pages_total;
        ranks_arr.push_back(std::move(e));
    } else {
        // Refresh the local (rank 0) snapshot before reading the shared per-rank table.
        m5_publish_hbm(rpc_, tp_rank_, hb);
        for (int r = 0; r < tp_world_ && r < 8; ++r) {
            if (rpc_->rank_hbm_valid[r].load(std::memory_order_acquire) == 0u) continue;
            ojson e;
            e["rank"] = r;
            e["weights_mib"] = rpc_->rank_hbm_weights_mib[r];
            e["kv_mib"] = rpc_->rank_hbm_kv_mib[r];
            e["free_mib"] = rpc_->rank_hbm_free_mib[r];
            e["code_pool_used_mib"] = rpc_->rank_code_pool_mib[r];
            e["code_pool_cap_bytes"] = rpc_->rank_code_pool_cap_bytes[r];
            e["code_pool_evictions"] = rpc_->rank_code_pool_evictions[r];
            e["kv_pages_used"] = rpc_->rank_kv_pages_used[r];
            e["kv_pages_total"] = rpc_->rank_kv_pages_total[r];
            max_cp_mib = std::max(max_cp_mib, rpc_->rank_code_pool_mib[r]);
            max_evict = std::max(max_evict, rpc_->rank_code_pool_evictions[r]);
            ranks_arr.push_back(std::move(e));
        }
        if (tp_world_ > 1) {
            j["rank_max_code_pool_used_mib"] = max_cp_mib;
            j["rank_max_code_pool_evictions"] = max_evict;
            const auto it = j.find("code_pool_evictions");
            if (it != j.end() && it->is_number() && max_evict > it->get<uint64_t>()) {
                j["code_pool_evictions"] = max_evict;
            }
        }
    }
    j["per_rank_hbm"] = std::move(ranks_arr);
}

void Mistral5ModelBackend::append_backend_metrics(std::string& out) const {
    const HbmBudgetSnapshot hb = engine_.hbm_budget();
    constexpr double kMib = double(1ull << 20);
    std::string cp_body;
    std::string free_body;
    auto add_rank = [&](int rank, uint64_t cp_used_bytes, uint64_t hbm_free_bytes) {
        const std::string rk = std::to_string(rank);
        cp_body += "g2m_rank_code_pool_used_bytes{rank=\"" + rk + "\"} " +
                   std::to_string(cp_used_bytes) + "\n";
        free_body += "g2m_rank_hbm_free_bytes{rank=\"" + rk + "\"} " +
                     std::to_string(hbm_free_bytes) + "\n";
    };
    if (rpc_ == nullptr) {
        add_rank(0, hb.code_pool_used_bytes, hb.synapse_free_bytes);
    } else {
        // Refresh the local (rank 0) snapshot before reading the shared per-rank table.
        m5_publish_hbm(rpc_, tp_rank_, hb);
        for (int r = 0; r < tp_world_ && r < 8; ++r) {
            if (rpc_->rank_hbm_valid[r].load(std::memory_order_acquire) == 0u) continue;
            // MiB values were derived by dividing exact byte counts by 2^20, so this round-trips exactly.
            const uint64_t cp_bytes =
                uint64_t(rpc_->rank_code_pool_mib[r] * kMib + 0.5);
            const uint64_t free_bytes =
                uint64_t(std::max(0.0, rpc_->rank_hbm_free_mib[r]) * kMib + 0.5);
            add_rank(r, cp_bytes, free_bytes);
        }
    }
    out += "# HELP g2m_comm_backend_native 1 if Native RDMA collective backend is active, 0 otherwise.\n";
    out += "# TYPE g2m_comm_backend_native gauge\n";
    out += std::string("g2m_comm_backend_native ") +
           (engine_.comm_is_native() ? "1\n" : "0\n");
    if (tp_world_ > 1) {
        const CommStats cs = engine_.comm_stats();
        out += "# TYPE g2m_comm_fast_calls_total counter\n";
        out += "g2m_comm_fast_calls_total " + std::to_string(cs.total_fast_calls()) + "\n";
        out += "# TYPE g2m_comm_va_reg_hits_total counter\n";
        out += "g2m_comm_va_reg_hits_total " + std::to_string(cs.va_reg_cache_hits) + "\n";
        out += "# TYPE g2m_comm_va_oob_fallbacks_total counter\n";
        out += "g2m_comm_va_oob_fallbacks_total " + std::to_string(cs.va_oob_fallback_calls) + "\n";
        out += "# TYPE g2m_comm_host_credit_stalls_total counter\n";
        out += "g2m_comm_host_credit_stalls_total " + std::to_string(cs.host_credit_stalls) + "\n";
    }
    if (cp_body.empty()) return;
    out += "# HELP g2m_rank_code_pool_used_bytes TPC code pool bytes in use per TP rank.\n";
    out += "# TYPE g2m_rank_code_pool_used_bytes gauge\n";
    out += cp_body;
    out += "# HELP g2m_rank_hbm_free_bytes Free HBM bytes reported by each TP rank.\n";
    out += "# TYPE g2m_rank_hbm_free_bytes gauge\n";
    out += free_body;
}

}  // namespace g2m
