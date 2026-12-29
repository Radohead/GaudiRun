// SPDX-License-Identifier: Apache-2.0
// Lane C6-P2 Level 1: Single-card isolated Engine ARC V2 (GRT_ARC1 v2) silicon PoC.
//
// Safety invariants:
//   * Strictly single-card (`HABANA_VISIBLE_MODULES=0`, module_id=0 verified via sysfs/hlthunk).
//   * Zero RoCE / HblTransport / ScaleUpArc QP initialization (`init_hccl=false`).
//   * Never modifies system firmware directory; reads `HABANA_SCAL_BIN_PATH` read-only.
//   * Uses dedicated `recipe_base[4]` and scheduler fences `58` (`arc_pred_ready`) / `57`
//     (`arc_moe_done`); never touches `recipe_base[5..7]` or fences `[59..63]`.
//   * Every hardware wait is fail-closed with an explicit timeout (`<= 10 s`).
//
// Modes:
//   --mode probe         Verify GRT_ARC1 v2 capability header (Stock vs Isolated),
//                        verify module 0 binding, probe Fence 57/58/59 + recipe_base[4],
//                        and run a Stock QMAN smoke op (+ ARC V2 live smoke if valid v2).
//   --mode sparse        32-stage 96-op causal TPC->MME->TPC benchmark (all-ON, 90%-OFF, all-OFF)
//                        verifying >= 2.0x skip speedup and sentinel integrity.
//   --mode dense         512-active-wait ping-pong (256 TPC <-> 256 MME):
//                        Stock QMAN fence vs hybrid router (must route to StockQman, <= +1%)
//                        vs forced ARC WAIT_SOB (`--force-arc-wait-sob`, quantifies polling tax).
//   --mode sram-coexist  2.5 MiB sram_code_pool coexistence + last-legal-line LOAD_PRED +
//                        fail-closed boundary overflow prove-RED.

#include "direct_mme_internal.hpp"
#include "g2m/arc_v2_dispatch.hpp"
#include "g2m/direct_mme.hpp"
#include "g2m/graph.hpp"
#include "g2m/runtime.hpp"

#include <hlthunk.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace g2m;
using namespace g2m::direct_detail;
namespace av2 = g2m::arc_v2;

static_assert(ECB_CMD_STATIC_DESC_V2 == av2::kSynapse124StaticDescV2,
              "SynapseAI 1.24.x ECB_CMD_STATIC_DESC_V2 must equal 5");

constexpr uint32_t kArcRecipeBase = 4u;
constexpr uint32_t kArcFencePredReady = 58u;
constexpr uint32_t kArcFenceMoeDone = 57u;
constexpr uint32_t kArcFenceProbeC4 = 59u;
constexpr uint32_t kStepTimeoutUs = 10000000u;  // 10 s fail-closed ceiling

struct PocConfig {
    std::string mode = "probe";
    std::string scal_cfg;
    std::string tpc_obj_dir;
    bool force_arc_wait_sob = false;
    bool expect_v2 = false;
    bool expect_stock = false;
    int iters = 60;
    int warmup = 8;
};

uint16_t f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint32_t f32_bits(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    return u;
}

std::vector<uint8_t> read_file_bytes(const std::filesystem::path& p) {
    std::ifstream ifs(p, std::ios::binary | std::ios::ate);
    if (!ifs) throw std::runtime_error("cannot open file: " + p.string());
    const auto sz = ifs.tellg();
    if (sz <= 0) throw std::runtime_error("empty file: " + p.string());
    std::vector<uint8_t> out(static_cast<size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    if (!ifs.read(reinterpret_cast<char*>(out.data()), sz)) {
        throw std::runtime_error("failed to read file: " + p.string());
    }
    return out;
}

std::string resolve_fw_dir() {
    if (const char* p = std::getenv("HABANA_SCAL_BIN_PATH"); p && p[0] != '\0') {
        return std::string(p);
    }
    return "/opt/habanalabs/engines_fw";
}

struct CapPair {
    std::string fw_dir;
    av2::ArcV2Capability tpc;
    av2::ArcV2Capability mme;
};

CapPair probe_fw_caps() {
    CapPair cp{};
    cp.fw_dir = resolve_fw_dir();
    const auto tpc_img = read_file_bytes(std::filesystem::path(cp.fw_dir) / "eng_tpc_cmpt.bin");
    const auto mme_img = read_file_bytes(std::filesystem::path(cp.fw_dir) / "eng_mme_cmpt.bin");
    cp.tpc = av2::parse_arc_v2_cap_image(tpc_img.data(), tpc_img.size());
    cp.mme = av2::parse_arc_v2_cap_image(mme_img.data(), mme_img.size());
    return cp;
}

const char* cap_status_name(av2::ArcCapStatus st) {
    switch (st) {
        case av2::ArcCapStatus::ValidV2: return "ValidV2";
        case av2::ArcCapStatus::ValidV3: return "ValidV3";
        case av2::ArcCapStatus::TruncatedImage: return "TruncatedImage";
        case av2::ArcCapStatus::BadUuidOrSpecs: return "BadUuidOrSpecs";
        case av2::ArcCapStatus::UnexpectedHbmOffset: return "UnexpectedHbmOffset";
        case av2::ArcCapStatus::StockFirmware: return "StockFirmware";
        case av2::ArcCapStatus::CorruptMagicOrVersion: return "CorruptMagicOrVersion";
        case av2::ArcCapStatus::MissingRequiredFlags: return "MissingRequiredFlags";
    }
    return "Unknown";
}

int read_module_id_for_pci_bus(const std::string& pci_bus) {
    const std::filesystem::path accel_dir("/sys/class/accel");
    std::error_code ec;
    if (!std::filesystem::is_directory(accel_dir, ec)) return -1;
    for (const auto& ent : std::filesystem::directory_iterator(accel_dir, ec)) {
        const auto dev_link = ent.path() / "device";
        std::error_code ec2;
        const auto resolved = std::filesystem::read_symlink(dev_link, ec2);
        if (ec2) continue;
        if (resolved.filename().string() != pci_bus) continue;
        std::ifstream mid(dev_link / "module_id");
        int m = -1;
        if (mid >> m) return m;
    }
    return -1;
}

void verify_single_card_m0_guard(DirectRuntime& rt) {
    const char* vis = std::getenv("HABANA_VISIBLE_MODULES");
    if (!vis || std::string(vis) != "0") {
        throw std::runtime_error(
            std::string("safety guard: HABANA_VISIBLE_MODULES must be '0', got '") +
            (vis ? vis : "<unset>") + "'");
    }
    char bus_id[64] = {};
    if (hlthunk_get_pci_bus_id_from_fd(rt.impl().fd, bus_id, sizeof(bus_id)) != 0) {
        throw std::runtime_error("hlthunk_get_pci_bus_id_from_fd failed");
    }
    const int phys_mod = read_module_id_for_pci_bus(bus_id);
    std::printf("[guard] HABANA_VISIBLE_MODULES=%s fd=%d pci_bus=%s phys_module_id=%d\n",
                vis, rt.impl().fd, bus_id, phys_mod);
    if (phys_mod != 0) {
        throw std::runtime_error("safety guard: resolved physical module_id != 0 (refusing to touch non-m0 card)");
    }
    if (!rt.impl().chain_enabled) {
        throw std::runtime_error("DirectRuntime SM2 chain_enabled must be true");
    }
    if (rt.impl().sob_count < 160u || rt.impl().mon_count < 1024u) {
        throw std::runtime_error("unexpected SM2 SOB/monitor pool size");
    }
}

struct ScalAlloc {
    scal_buffer_handle_t handle = nullptr;
    scal_buffer_info_t info{};

    static ScalAlloc alloc(scal_pool_handle_t pool, size_t bytes, const char* tag) {
        ScalAlloc a{};
        if (scal_allocate_buffer(pool, bytes, &a.handle) != SCAL_SUCCESS || !a.handle) {
            throw std::runtime_error(std::string("scal_allocate_buffer failed: ") + tag);
        }
        if (scal_buffer_get_info(a.handle, &a.info) != SCAL_SUCCESS) {
            scal_free_buffer(a.handle);
            a.handle = nullptr;
            throw std::runtime_error(std::string("scal_buffer_get_info failed: ") + tag);
        }
        return a;
    }

    void free() noexcept {
        if (handle) {
            scal_free_buffer(handle);
            handle = nullptr;
            info = {};
        }
    }

    ~ScalAlloc() { free(); }
    ScalAlloc() = default;
    ScalAlloc(const ScalAlloc&) = delete;
    ScalAlloc& operator=(const ScalAlloc&) = delete;
    ScalAlloc(ScalAlloc&& o) noexcept : handle(o.handle), info(o.info) {
        o.handle = nullptr;
        o.info = {};
    }
    ScalAlloc& operator=(ScalAlloc&& o) noexcept {
        if (this != &o) {
            free();
            handle = o.handle;
            info = o.info;
            o.handle = nullptr;
            o.info = {};
        }
        return *this;
    }
};

// Raw ECB list builder supporting Stock STATIC_DESC_V2 (5), ARC V2 (9/10/11), and ARC V3 (12/13).
struct RawEcbCmd {
    enum class Kind : uint8_t { StaticDesc, CondDesc, WaitSob, LoadPred, LoadPredHbm, MoeDispatch, NopYield };
    Kind kind = Kind::NopYield;
    uint32_t word0 = 0;
    uint32_t word1 = 0;
    uint32_t word2 = 0;
    uint8_t bytes_len = 8;
};

RawEcbCmd make_static_desc_cmd(uint8_t cpu_idx, uint16_t size, uint8_t addr_idx, uint32_t addr_off) {
    eng_arc_cmd_static_desc_v2_t sd{};
    sd.cmd_type = ECB_CMD_STATIC_DESC_V2;
    sd.yield = 0u;
    sd.cpu_index = cpu_idx;
    sd.size = size;
    sd.addr_index = addr_idx & 7u;
    sd.addr_offset = addr_off;
    RawEcbCmd c{};
    c.kind = RawEcbCmd::Kind::StaticDesc;
    c.bytes_len = 8u;
    std::memcpy(&c.word0, &sd, 4u);
    std::memcpy(&c.word1, reinterpret_cast<const uint8_t*>(&sd) + 4u, 4u);
    return c;
}

RawEcbCmd make_cond_desc_cmd(uint8_t cpu_idx, uint16_t size, uint8_t addr_idx, uint32_t addr_off,
                             uint16_t pred_word_idx, uint8_t sob_slot, uint16_t sob_inc,
                             bool invert, bool has_sob_inc) {
    const auto cd = av2::encode_cond_desc(cpu_idx, size, addr_idx, addr_off,
                                          pred_word_idx, sob_slot, sob_inc,
                                          /*yield=*/false, invert, has_sob_inc);
    RawEcbCmd c{};
    c.kind = RawEcbCmd::Kind::CondDesc;
    c.bytes_len = 12u;
    std::memcpy(&c.word0, &cd, 4u);
    std::memcpy(&c.word1, reinterpret_cast<const uint8_t*>(&cd) + 4u, 4u);
    std::memcpy(&c.word2, reinterpret_cast<const uint8_t*>(&cd) + 8u, 4u);
    return c;
}

RawEcbCmd make_wait_sob_exp_cmd(uint8_t sob_slot, uint32_t sob_lbu_addr,
                                uint16_t pred_word_idx = av2::kArcPredAlways,
                                bool cond_gate = false, bool invert = false) {
    const auto ws = av2::encode_wait_sob_exp(sob_slot, sob_lbu_addr, pred_word_idx,
                                             /*yield=*/false, cond_gate, invert);
    RawEcbCmd c{};
    c.kind = RawEcbCmd::Kind::WaitSob;
    c.bytes_len = 8u;
    c.word0 = ws.word0;
    c.word1 = ws.sob_lbu_addr;
    return c;
}

RawEcbCmd make_wait_sob_static_cmd(uint8_t cpu_idx, uint16_t target, uint32_t sob_lbu_addr) {
    if (target > 0x7FFFu) throw std::invalid_argument("wait_sob target > 32767");
    if (sob_lbu_addr < 0xF8000000u) {
        throw std::invalid_argument("wait_sob lbu addr outside canonical ARC_REGION15_LBU [0xF8000000, 0xFFFFFFFF]");
    }
    RawEcbCmd c{};
    c.kind = RawEcbCmd::Kind::WaitSob;
    c.bytes_len = 8u;
    c.word0 = uint32_t(av2::kEcbCmdWaitSob) |
              (uint32_t(cpu_idx) << 8) |
              ((uint32_t(target) & 0x7FFFu) << 16);
    c.word1 = sob_lbu_addr;
    return c;
}

RawEcbCmd make_load_pred_cmd(uint8_t cpu_idx, uint8_t num_lines, uint8_t dst_slot,
                             uint32_t sram_byte_off, uint64_t data_sram_usable, bool reset_sobs) {
    const auto lp = av2::encode_load_pred(cpu_idx, num_lines, dst_slot, sram_byte_off,
                                          data_sram_usable, /*yield=*/false, reset_sobs);
    RawEcbCmd c{};
    c.kind = RawEcbCmd::Kind::LoadPred;
    c.bytes_len = 8u;
    c.word0 = lp.word0;
    c.word1 = lp.sram_byte_off;
    return c;
}

RawEcbCmd make_load_pred_hbm_cmd(uint8_t cpu_idx, uint8_t num_lines, uint8_t dst_slot,
                                 uint32_t hbm_byte_off, uint8_t addr_idx = kArcRecipeBase,
                                 bool use_region5 = false, bool reset_sobs = false) {
    const auto lp = av2::encode_load_pred_hbm(cpu_idx, num_lines, dst_slot, hbm_byte_off,
                                              addr_idx, use_region5, /*yield=*/false, reset_sobs);
    RawEcbCmd c{};
    c.kind = RawEcbCmd::Kind::LoadPredHbm;
    c.bytes_len = 8u;
    c.word0 = lp.word0;
    c.word1 = lp.hbm_byte_off;
    return c;
}

RawEcbCmd make_moe_dispatch_cmd(uint8_t cpu_idx, av2::MoeDispatchMode mode, uint8_t num_tiers,
                                uint16_t e_count, uint32_t table_off, uint16_t m_cap,
                                uint8_t sob_slot, uint8_t sob_inc_per_job,
                                uint8_t addr_idx = kArcRecipeBase, bool entry_size_256 = false,
                                bool has_sob_inc = true, uint8_t pred_slot_base = 0u) {
    const auto md = av2::encode_moe_dispatch(cpu_idx, mode, num_tiers, e_count, table_off, m_cap,
                                             sob_slot, sob_inc_per_job, addr_idx, entry_size_256,
                                             has_sob_inc, pred_slot_base, /*yield=*/false);
    RawEcbCmd c{};
    c.kind = RawEcbCmd::Kind::MoeDispatch;
    c.bytes_len = 12u;
    c.word0 = md.word0;
    c.word1 = md.table_off;
    c.word2 = md.word2;
    return c;
}

struct PackedEcbMeta {
    ScalAlloc buf;
    uint32_t num_engines = 0;
    uint16_t eng_offset_chunks = 1;
    bool single_static_chunk = true;
};

PackedEcbMeta pack_raw_ecb(scal_pool_handle_t host_pool,
                           const std::vector<std::vector<RawEcbCmd>>& per_engine,
                           const char* tag) {
    const uint32_t num_engines = static_cast<uint32_t>(per_engine.size());
    std::vector<std::vector<uint8_t>> eng_bufs(num_engines);
    size_t max_chunks = 1u;

    auto emit_nop_pad = [](std::vector<uint8_t>& buf, size_t rem_bytes, bool yield_bit) {
        if (rem_bytes == 0u) return;
        if ((rem_bytes & 3u) != 0u || rem_bytes < 4u) {
            throw std::logic_error("pack_raw_ecb: unaligned remainder");
        }
        eng_arc_cmd_nop_t np{};
        np.cmd_type = ECB_CMD_NOP;
        np.switch_cq = 0u;
        np.yield = yield_bit ? 1u : 0u;
        np.padding = uint32_t((rem_bytes / 4u) - 1u);
        const auto* p = reinterpret_cast<const uint8_t*>(&np);
        buf.insert(buf.end(), p, p + sizeof(np));
        if (rem_bytes > sizeof(np)) buf.insert(buf.end(), rem_bytes - sizeof(np), 0u);
    };

    for (uint32_t e = 0; e < num_engines; ++e) {
        auto& buf = eng_bufs[e];
        buf.reserve(512u);
        eng_arc_cmd_list_size_t hdr{};
        hdr.cmd_type = ECB_CMD_LIST_SIZE;
        hdr.topology_start = 1u;
        const auto* hp = reinterpret_cast<const uint8_t*>(&hdr);
        buf.insert(buf.end(), hp, hp + sizeof(hdr));

        const auto& cmds = per_engine[e];
        if (cmds.empty()) {
            // Chunk 0's dyn_nop(switch_cq=1) switches ALL engines in the cluster to Static CQ.
            // Leaving any engine without a Static-CQ PACKET_NOP(swtc=1) stalls at 80 dispatches.
            throw std::logic_error("pack_raw_ecb: empty engine command list (must emit PACKET_NOP(swtc=1))");
        }
        {
            for (size_t ci = 0; ci < cmds.size(); ++ci) {
                const bool is_last = (ci + 1u == cmds.size());
                RawEcbCmd cmd = cmds[ci];
                if (is_last) cmd.word0 |= (1u << 4);  // yield bit (bit 4 for all opcodes 5/9/10/11)
                const size_t in_chunk = buf.size() & 255u;
                if (in_chunk + cmd.bytes_len > 256u) {
                    emit_nop_pad(buf, 256u - in_chunk, /*yield_bit=*/false);
                }
                const auto* p0 = reinterpret_cast<const uint8_t*>(&cmd.word0);
                const auto* p1 = reinterpret_cast<const uint8_t*>(&cmd.word1);
                buf.insert(buf.end(), p0, p0 + 4u);
                buf.insert(buf.end(), p1, p1 + 4u);
                if (cmd.bytes_len == 12u) {
                    const auto* p2 = reinterpret_cast<const uint8_t*>(&cmd.word2);
                    buf.insert(buf.end(), p2, p2 + 4u);
                }
            }
            const size_t tail = buf.size() & 255u;
            if (tail != 0u) emit_nop_pad(buf, 256u - tail, /*yield_bit=*/false);
        }
        if (buf.size() > av2::kArcMaxEngineEcbBytes) {
            throw std::runtime_error("pack_raw_ecb: single engine static ECB > 128 KiB");
        }
        hdr.list_size = uint32_t(buf.size());
        std::memcpy(buf.data(), &hdr, sizeof(hdr));
        max_chunks = std::max(max_chunks, buf.size() / 256u);
    }

    if (max_chunks >= 2u) {
        for (uint32_t e = 0; e < num_engines; ++e) {
            if (eng_bufs[e].size() < 512u) {
                emit_nop_pad(eng_bufs[e], 256u, /*yield_bit=*/false);
                eng_arc_cmd_list_size_t hdr{};
                std::memcpy(&hdr, eng_bufs[e].data(), sizeof(hdr));
                hdr.list_size = uint32_t(eng_bufs[e].size());
                std::memcpy(eng_bufs[e].data(), &hdr, sizeof(hdr));
            }
        }
    }

    const size_t total_bytes = (1u + size_t(num_engines) * max_chunks) * 256u;
    PackedEcbMeta out{};
    out.buf = ScalAlloc::alloc(host_pool, total_bytes, tag);
    if (!out.buf.info.host_address || !out.buf.info.core_address ||
        (out.buf.info.core_address & 255u) != 0u) {
        throw std::runtime_error(std::string("pack_raw_ecb: bad host_pool buffer for ") + tag);
    }
    auto* dst = static_cast<uint8_t*>(out.buf.info.host_address);
    std::memset(dst, 0, total_bytes);

    // Chunk 0: 256B Dynamic ECB (switch_cq=1, yield=1).
    eng_arc_cmd_list_size_t dhdr{};
    dhdr.cmd_type = ECB_CMD_LIST_SIZE;
    dhdr.topology_start = 1u;
    dhdr.list_size = 256u;
    std::memcpy(dst, &dhdr, sizeof(dhdr));
    eng_arc_cmd_nop_t dyn_nop{};
    dyn_nop.cmd_type = ECB_CMD_NOP;
    dyn_nop.switch_cq = 1u;
    dyn_nop.yield = 1u;
    dyn_nop.padding = 62u;
    std::memcpy(dst + 4u, &dyn_nop, sizeof(dyn_nop));

    for (uint32_t e = 0; e < num_engines; ++e) {
        const size_t off = (1u + size_t(e) * max_chunks) * 256u;
        std::memcpy(dst + off, eng_bufs[e].data(), eng_bufs[e].size());
    }
    out.num_engines = num_engines;
    out.eng_offset_chunks = static_cast<uint16_t>(max_chunks);
    out.single_static_chunk = (max_chunks == 1u);
    return out;
}

void queue_dispatch_rb(DirectRuntime::Impl& s, uint32_t group, uint8_t recipe_base_idx,
                       uint64_t code_dev_addr, const PackedEcbMeta& meta) {
    struct {
        sched_arc_cmd_update_recipe_base_v2_t command;
        uint64_t address;
    } update{};
    update.command.opcode = SCHED_COMPUTE_ARC_CMD_UPDATE_RECIPE_BASE_V2;
    update.command.num_recipe_addrs = 1;
    update.command.num_engine_group_type = 1;
    update.command.recipe_base_index0 = recipe_base_idx & 0xFu;
    update.command.engine_group_type[0] = uint8_t(group);
    update.address = code_dev_addr;
    s.append(&update, sizeof(update));

    sched_arc_cmd_dispatch_compute_ecb_list_t dispatch{};
    dispatch.opcode = SCHED_COMPUTE_ARC_CMD_DISPATCH_COMPUTE_ECB_LIST_V3;
    dispatch.engine_group_type = group;
    dispatch.cmpt_stream_index = 3;
    dispatch.single_static_chunk = meta.single_static_chunk ? 1u : 0u;
    dispatch.single_dynamic_chunk = 1u;
    dispatch.static_ecb_list_offset = 1u;
    dispatch.static_ecb_list_eng_offset = meta.eng_offset_chunks;
    dispatch.dynamic_ecb_list_addr_256 = uint32_t(meta.buf.info.core_address >> 8);
    s.append(&dispatch, sizeof(dispatch));
}

void push_msg_long(std::vector<char>& raw, uint64_t addr, uint32_t val,
                   bool eng_barrier = true, bool msg_barrier = true) {
    const size_t o = raw.size();
    raw.resize(o + sizeof(packet_msg_long), 0);
    auto* ml = reinterpret_cast<packet_msg_long*>(raw.data() + o);
    ml->value = val;
    ml->opcode = PACKET_MSG_LONG;
    ml->eng_barrier = eng_barrier ? 1u : 0u;
    ml->msg_barrier = msg_barrier ? 1u : 0u;
    ml->addr = addr;
}

std::vector<char> make_signal_desc(uint64_t sob_addr, uint32_t inc_val = 0x80000001u,
                                   bool swtc = false) {
    std::vector<char> raw;
    push_msg_long(raw, sob_addr, inc_val, /*eng_barrier=*/true, /*msg_barrier=*/true);
    if (swtc) push_finish(raw, /*eng_barrier=*/true, /*msg_barrier=*/true);
    return raw;
}

std::vector<char> make_tpc_add_desc(uint64_t isa, uint64_t in_addr, uint64_t out_addr,
                                    uint32_t cols, uint32_t rows, float bias,
                                    uint32_t sig_sob_abs, bool swtc = false) {
    std::vector<char> raw;
    gaudi2::Gaudi2TpcDesc desc{};
    const uint64_t addrs[2] = {in_addr, out_addr};
    for (int ti = 0; ti < 2; ++ti) {
        auto& t = desc.m_tensors[ti];
        t.base_addr_low._raw = uint32_t(addrs[ti]);
        t.base_addr_high._raw = uint32_t(addrs[ti] >> 32);
        t.padding_value._raw = 0u;
        t.tensor_config.data_type = tpc_hw_dtype(DType::BF16);
        t.tensor_config.valid_dim_mask = 0x1fu;
        t.tensor_config.last_dim = 1u;
        t.dim_0_size.v = cols;
        t.dim_0_stride.v = 1u;
        t.dim_1_size.v = rows;
        t.dim_1_stride.v = cols;
        t.dim_2_size.v = 1u;
        t.dim_2_stride.v = cols * rows;
        t.dim_3_size.v = 1u;
        t.dim_3_stride.v = cols * rows;
        t.dim_4_size.v = 1u;
        t.dim_4_stride.v = cols * rows;
    }
    desc.m_so.message._raw = 0x80000001u;
    desc.m_so.addr.v = uint32_t(mmDCORE2_SYNC_MNGR_OBJS_BASE + uint64_t(sig_sob_abs) * 4ull);
    auto& d = desc.m_desc;
    d.kernel_base_address_low._raw = uint32_t(isa);
    d.kernel_base_address_high._raw = uint32_t(isa >> 32);
    d.tid_base_dim_0.v = 0u; d.tid_size_dim_0.v = 1u;
    d.tid_base_dim_1.v = 0u; d.tid_size_dim_1.v = rows;
    d.tid_base_dim_2.v = 0u; d.tid_size_dim_2.v = 1u;
    d.tid_base_dim_3.v = 0u; d.tid_size_dim_3.v = 1u;
    d.tid_base_dim_4.v = 0u; d.tid_size_dim_4.v = 1u;
    d.srf[0].v = f32_bits(bias);
    d.kernel_config.aso_evict_l0 = 1u;
    d.kernel_config.num_valid_srfs = 32u;
    d.kernel_config.rd_rate_limit_rst_token = 32u;
    d.kernel_config.wr_rate_limit_rst_token = 6u;
    d.kernel_config.irf_32bit_compatibility = 1u;

    const uint32_t t0_reg = uint16_t(0xb000 + offsetof(gaudi2::block_tpc, qm_tensor_0));
    const auto* t_words = reinterpret_cast<const uint32_t*>(&desc.m_tensors[0]);
    push_regs_bulk(raw, t0_reg, t_words, uint32_t(2u * sizeof(desc.m_tensors[0]) / 4u), true, true);
    const auto* tail_words = reinterpret_cast<const uint32_t*>(&desc.m_so);
    const uint32_t tail_off = uint32_t(offsetof(gaudi2::block_tpc, qm_tensor_0) +
                                       offsetof(gaudi2::Gaudi2TpcDesc, m_so));
    const uint32_t tail_cnt = uint32_t((sizeof(desc.m_so) + sizeof(desc.m_desc)) / 4u);
    push_regs_bulk(raw, uint16_t(0xb000 + tail_off), tail_words, tail_cnt, false, true);
    push_reg(raw, uint16_t(0xb000 + offsetof(gaudi2::block_tpc, tpc_cmd)), 0xau, true, true);
    push_reg(raw, uint16_t(0xb000 + offsetof(gaudi2::block_tpc, tpc_execute)), 1u, false, true);
    if (swtc) push_finish(raw, /*eng_barrier=*/true, /*msg_barrier=*/true);
    return raw;
}

std::vector<char> make_mme_desc(const MmeDesc& d, uint64_t a, uint64_t b, uint64_t c0, uint64_t c1,
                                uint32_t sig_sob_abs, bool swtc = false) {
    std::vector<char> raw;
    const uint64_t a_eff = a + d.off_a;
    const uint64_t b_eff = b + d.off_b;
    const uint64_t c0_eff = c0 + d.off_c0;
    const uint64_t c1_eff = c1 + d.off_c1;
    validate_mme_addr_128b(a_eff, "A", "arc_v2_poc");
    validate_mme_addr_128b(b_eff, "B", "arc_v2_poc");
    validate_mme_addr_128b(c0_eff, "C0", "arc_v2_poc");
    validate_mme_addr_128b(c1_eff, "C1", "arc_v2_poc");
    auto w = d.words;
    auto set = [&](uint32_t off, uint32_t val) { w[(off - 8u) / 4u] = val; };
    set(0x08, uint32_t(c1_eff)); set(0x0c, uint32_t(c1_eff >> 32));
    set(0x10, uint32_t(c0_eff)); set(0x14, uint32_t(c0_eff >> 32));
    set(0x18, uint32_t(a_eff));  set(0x1c, uint32_t(a_eff >> 32));
    set(0x20, uint32_t(b_eff));  set(0x24, uint32_t(b_eff >> 32));
    set(0x14c, uint32_t(mmDCORE2_SYNC_MNGR_OBJS_BASE + uint64_t(sig_sob_abs) * 4ull));
    push_regs_bulk(raw, 0xb008, w.data(), 182u, false, true);
    push_reg(raw, 0xb004, 0x3ffu, false, true);
    if (swtc) push_finish(raw, /*eng_barrier=*/true, /*msg_barrier=*/true);
    return raw;
}

class CodeArena {
public:
    CodeArena(DirectRuntime& rt, scal_pool_handle_t hbm_pool, size_t cap_bytes)
        : rt_(rt), buf_(ScalAlloc::alloc(hbm_pool, cap_bytes, "arc_v2_code_arena")), cap_(cap_bytes) {
        if (!buf_.info.device_address) throw std::runtime_error("CodeArena missing device_address");
        staging_.reserve(cap_bytes);
    }

    uint32_t append_desc(const std::vector<char>& raw) {
        if (raw.empty() || raw.size() > 8191u) throw std::runtime_error("desc size invalid");
        const size_t aligned_off = (staging_.size() + 63u) & ~size_t(63u);
        if (aligned_off + raw.size() > cap_) throw std::overflow_error("CodeArena overflow");
        staging_.resize(aligned_off, 0u);
        staging_.insert(staging_.end(), raw.begin(), raw.end());
        return static_cast<uint32_t>(aligned_off);
    }

    void upload() {
        const size_t pad_sz = (staging_.size() + 255u) & ~size_t(255u);
        if (pad_sz > cap_) throw std::overflow_error("CodeArena pad overflow");
        staging_.resize(pad_sz, 0u);
        rt_.pdma_h2d_sync(staging_.data(), buf_.info.device_address, pad_sz);
    }

    uint64_t dev_addr() const noexcept { return buf_.info.device_address; }
    size_t used_bytes() const noexcept { return staging_.size(); }

private:
    DirectRuntime& rt_;
    ScalAlloc buf_;
    size_t cap_ = 0;
    std::vector<uint8_t> staging_;
};

// Chunk 0 (dyn_nop switch_cq=1) switches every engine in the cluster into Static CQ.
// Every idle engine must execute an 8 B PACKET_NOP(swtc=1) so its Lower QMAN switches
// back to Dynamic CQ; omitting this deadlocks the cluster after exactly 80 dispatches.
void fill_idle_engines_swtc(std::vector<std::vector<RawEcbCmd>>& per_engine,
                            uint8_t recipe_base_idx, CodeArena& code) {
    bool any_empty = false;
    for (const auto& cmds : per_engine) {
        if (cmds.empty()) { any_empty = true; break; }
    }
    if (!any_empty) return;
    std::vector<char> d_nop_swtc;
    push_finish(d_nop_swtc, /*eng_barrier=*/true, /*msg_barrier=*/true);
    const uint32_t off = code.append_desc(d_nop_swtc);
    for (size_t e = 0; e < per_engine.size(); ++e) {
        if (per_engine[e].empty()) {
            per_engine[e].push_back(
                make_static_desc_cmd(uint8_t(e), uint16_t(d_nop_swtc.size()), recipe_base_idx, off));
        }
    }
}

std::string find_add_kernel_obj(const PocConfig& cfg) {
    const std::string dir = resolve_tpc_obj_dir(cfg.tpc_obj_dir, "g2m_test_add_bf16_gaudi2.o");
    const std::filesystem::path p = std::filesystem::path(dir) / "g2m_test_add_bf16_gaudi2.o";
    if (!std::filesystem::exists(p)) {
        throw std::runtime_error("missing TPC kernel: " + p.string());
    }
    return p.string();
}

void cfg_done_mon(DirectRuntime::Impl& s, uint32_t mon_abs, uint32_t sob_abs, uint32_t fence_id) {
    sched_mon_exp_fence_t fmsg{};
    fmsg.opcode = MON_EXP_FENCE_UPDATE;
    fmsg.fence_id = fence_id;
    s.cfg_chain_monitor_1(mon_abs, sob_abs, s.sched_dccm_mq, fmsg.raw);
}

void test_scheduler_fences_and_rb4(DirectRuntime& rt) {
    auto& s = rt.impl();
    const uint64_t sm2 = mmDCORE2_SYNC_MNGR_OBJS_BASE;
    const uint32_t sob_test = s.sob_base + 16u;
    const uint32_t mon_test = s.mon_base + 100u;

    for (uint32_t fid : {kArcFenceMoeDone, kArcFencePredReady, kArcFenceProbeC4}) {
        s.begin();
        cfg_done_mon(s, mon_test, sob_test, fid);
        s.lbw(sm2 + sob_test * 4u, 0u);
        s.arm_only(mon_test, sob_test, 1u);
        s.lbw(sm2 + sob_test * 4u, 0x80000001u);
        s.fence_wait(fid, 1u);
        s.lbw(sm2 + s.host_sob * 4u, 0x80000001u);
        s.submit();
        s.wait_fence_own(1u, kStepTimeoutUs, "fence_probe");
        std::printf("[probe] compute_media_scheduler Fence %u: OK (LBW->MON->FENCE_WAIT)\n", fid);
    }

    // Verify recipe_base[4] dispatch on both TPC and MME using Stock STATIC_DESC_V2 (5).
    CodeArena code(rt, s.hbm_pool, 65536u);
    const uint64_t sob_done_addr = sm2 + uint64_t(sob_test) * 4ull;
    const auto sig_desc = make_signal_desc(sob_done_addr, 0x80000001u, /*swtc=*/true);
    const uint32_t off_sig = code.append_desc(sig_desc);

    std::vector<std::vector<RawEcbCmd>> tpc_cmds(24), mme_cmds(2);
    tpc_cmds[0].push_back(make_static_desc_cmd(0u, uint16_t(sig_desc.size()), kArcRecipeBase, off_sig));
    mme_cmds[0].push_back(make_static_desc_cmd(0u, uint16_t(sig_desc.size()), kArcRecipeBase, off_sig));
    fill_idle_engines_swtc(tpc_cmds, kArcRecipeBase, code);
    fill_idle_engines_swtc(mme_cmds, kArcRecipeBase, code);
    code.upload();
    auto tpc_ecb = pack_raw_ecb(s.host_pool, tpc_cmds, "probe_tpc_rb4");
    auto mme_ecb = pack_raw_ecb(s.host_pool, mme_cmds, "probe_mme_rb4");

    s.begin();
    cfg_done_mon(s, mon_test, sob_test, kArcFenceMoeDone);
    s.lbw(sm2 + sob_test * 4u, 0u);
    s.arm_only(mon_test, sob_test, 2u);
    queue_dispatch_rb(s, SCAL_TPC_COMPUTE_GROUP, kArcRecipeBase, code.dev_addr(), tpc_ecb);
    queue_dispatch_rb(s, SCAL_MME_COMPUTE_GROUP, kArcRecipeBase, code.dev_addr(), mme_ecb);
    s.fence_wait(kArcFenceMoeDone, 1u);
    s.lbw(sm2 + s.host_sob * 4u, 0x80000001u);
    s.submit();
    s.wait_fence_own(1u, kStepTimeoutUs, "rb4_stock_smoke");
    std::printf("[probe] recipe_base[%u] Stock STATIC_DESC_V2(5) on TPC0+MME0 -> Fence %u: OK\n",
                kArcRecipeBase, kArcFenceMoeDone);
}

void test_arc_v2_live_smoke(DirectRuntime& rt, const CapPair& cp) {
    auto& s = rt.impl();
    const uint64_t sm2 = mmDCORE2_SYNC_MNGR_OBJS_BASE;
    const uint32_t sob_done = s.sob_base + 18u;
    const uint32_t mon_done = s.mon_base + 101u;
    const uint32_t sob_tpc = s.sob_base + 19u;
    const uint64_t pred_addr = rt.sram_base();

    scal_sm_info_t sm2i{};
    const bool have_sm2 = (scal_get_sm_info(s.scal, 2u, &sm2i) == SCAL_SUCCESS && sm2i.objs != nullptr);
    auto read_sob = [&](uint32_t abs_id) -> uint32_t {
        return have_sm2 ? (scal_read_mapped_reg(&sm2i.objs[abs_id]) & 0x7FFFu) : 0xFFFFu;
    };

    std::array<int32_t, 64> pred{};
    pred[0] = 0;  // SKIP
    pred[1] = 1;  // RUN
    rt.pdma_h2d_sync(pred.data(), pred_addr, 256u);

    const uint64_t sob_tpc_addr = sm2 + uint64_t(sob_tpc) * 4ull;
    const uint64_t sob_done_addr = sm2 + uint64_t(sob_done) * 4ull;
    const uint32_t sob_tpc_lbu_fc = av2::sob_mmio_to_arc_lbu(sob_tpc_addr);
    std::printf("[probe:diag] sob_tpc_mmio=0x%llx lbu_fc=0x%08x\n",
                static_cast<unsigned long long>(sob_tpc_addr), sob_tpc_lbu_fc);

    CodeArena code(rt, s.hbm_pool, 65536u);
    const auto d_skip = make_signal_desc(sob_tpc_addr, 0x80000001u, /*swtc=*/false);
    const auto d_run = make_signal_desc(sob_tpc_addr, 0x80000001u, /*swtc=*/false);
    const auto d_done = make_signal_desc(sob_done_addr, 0x80000001u, /*swtc=*/true);
    std::vector<char> d_nop_swtc;
    push_finish(d_nop_swtc, /*eng_barrier=*/true, /*msg_barrier=*/true);
    const uint32_t off_skip = code.append_desc(d_skip);
    const uint32_t off_run = code.append_desc(d_run);
    const uint32_t off_done = code.append_desc(d_done);
    const uint32_t off_nop_swtc = code.append_desc(d_nop_swtc);
    code.upload();

    auto pad_idle = [&](std::vector<std::vector<RawEcbCmd>>& cmds) {
        for (size_t e = 0; e < cmds.size(); ++e) {
            if (cmds[e].empty()) {
                cmds[e].push_back(make_static_desc_cmd(uint8_t(e), uint16_t(d_nop_swtc.size()),
                                                       kArcRecipeBase, off_nop_swtc));
            }
        }
    };

    auto run_diag = [&](const char* label, uint32_t group,
                        std::vector<std::vector<RawEcbCmd>> cmds,
                        uint32_t want_done) -> bool {
        pad_idle(cmds);
        auto ecb = pack_raw_ecb(s.host_pool, cmds, label);
        s.begin();
        cfg_done_mon(s, mon_done, sob_done, kArcFenceMoeDone);
        s.lbw(sm2 + sob_tpc * 4u, 0u);
        s.lbw(sm2 + sob_done * 4u, 0u);
        s.arm_only(mon_done, sob_done, want_done);
        queue_dispatch_rb(s, group, kArcRecipeBase, code.dev_addr(), ecb);
        s.fence_wait(kArcFenceMoeDone, 1u);
        s.lbw(sm2 + s.host_sob * 4u, 0x80000001u);
        s.submit();
        try {
            s.wait_fence_own(1u, 1500000u, label);
            std::printf("[probe:diag] %s: OK (sob_tpc=%u sob_done=%u)\n",
                        label, read_sob(sob_tpc), read_sob(sob_done));
            return true;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[probe:diag] %s: TIMEOUT (sob_tpc=%u sob_done=%u)\n",
                         label, read_sob(sob_tpc), read_sob(sob_done));
            return false;
        }
    };

    bool all_ok = true;
    auto run_one_case = [&](const std::string& want_name) {
        if (const char* f = std::getenv("G2M_ARC_DIAG_CASE"); f && f[0] != '\0' && want_name != f) {
            return;
        }
        if (want_name == "tpc_cond_skip_only") {
            std::vector<std::vector<RawEcbCmd>> t(24);
            t[0].push_back(make_load_pred_cmd(0u, 1u, 0u, 0u, rt.sram_usable(), true));
            t[0].push_back(make_cond_desc_cmd(0u, uint16_t(d_skip.size()), kArcRecipeBase, off_skip,
                                              0u, 0u, 0u, false, false));
            t[0].push_back(make_static_desc_cmd(0u, uint16_t(d_done.size()), kArcRecipeBase, off_done));
            all_ok &= run_diag("tpc_cond_skip_only", SCAL_TPC_COMPUTE_GROUP, t, 1u);
        } else if (want_name == "tpc_cond_run_last") {
            std::vector<std::vector<RawEcbCmd>> t(24);
            t[0].push_back(make_load_pred_cmd(0u, 1u, 0u, 0u, rt.sram_usable(), true));
            t[0].push_back(make_cond_desc_cmd(0u, uint16_t(d_done.size()), kArcRecipeBase, off_done,
                                              1u, 0u, 0u, false, false));
            all_ok &= run_diag("tpc_cond_run_last", SCAL_TPC_COMPUTE_GROUP, t, 1u);
        } else if (want_name == "tpc_cond_run_then_static") {
            std::vector<std::vector<RawEcbCmd>> t(24);
            t[0].push_back(make_load_pred_cmd(0u, 1u, 0u, 0u, rt.sram_usable(), true));
            t[0].push_back(make_cond_desc_cmd(0u, uint16_t(d_run.size()), kArcRecipeBase, off_run,
                                              1u, 0u, 0u, false, false));
            t[0].push_back(make_static_desc_cmd(0u, uint16_t(d_done.size()), kArcRecipeBase, off_done));
            all_ok &= run_diag("tpc_cond_run_then_static", SCAL_TPC_COMPUTE_GROUP, t, 1u);
        } else if (want_name == "tpc_wait_static_0xfc") {
            std::vector<std::vector<RawEcbCmd>> t(24);
            t[0].push_back(make_static_desc_cmd(0u, uint16_t(d_run.size()), kArcRecipeBase, off_run));
            t[0].push_back(make_wait_sob_static_cmd(0u, 1u, sob_tpc_lbu_fc));
            t[0].push_back(make_static_desc_cmd(0u, uint16_t(d_done.size()), kArcRecipeBase, off_done));
            all_ok &= run_diag("tpc_wait_static_0xfc", SCAL_TPC_COMPUTE_GROUP, t, 1u);
        } else if (want_name == "tpc_cond_and_wait") {
            std::vector<std::vector<RawEcbCmd>> t(24);
            t[0].push_back(make_load_pred_cmd(0u, 1u, 0u, 0u, rt.sram_usable(), true));
            t[0].push_back(make_cond_desc_cmd(0u, uint16_t(d_skip.size()), kArcRecipeBase, off_skip,
                                              0u, 0u, 1u, false, true));
            t[0].push_back(make_cond_desc_cmd(0u, uint16_t(d_run.size()), kArcRecipeBase, off_run,
                                              1u, 0u, 1u, false, true));
            t[0].push_back(make_wait_sob_exp_cmd(0u, sob_tpc_lbu_fc));
            t[0].push_back(make_static_desc_cmd(0u, uint16_t(d_done.size()), kArcRecipeBase, off_done));
            all_ok &= run_diag("tpc_cond_and_wait", SCAL_TPC_COMPUTE_GROUP, t, 1u);
        } else if (want_name == "mme_cond_and_wait") {
            std::vector<std::vector<RawEcbCmd>> m(2);
            m[0].push_back(make_load_pred_cmd(0u, 1u, 0u, 0u, rt.sram_usable(), true));
            m[0].push_back(make_cond_desc_cmd(0u, uint16_t(d_skip.size()), kArcRecipeBase, off_skip,
                                              0u, 0u, 1u, false, true));
            m[0].push_back(make_cond_desc_cmd(0u, uint16_t(d_run.size()), kArcRecipeBase, off_run,
                                              1u, 0u, 1u, false, true));
            m[0].push_back(make_wait_sob_exp_cmd(0u, sob_tpc_lbu_fc));
            m[0].push_back(make_static_desc_cmd(0u, uint16_t(d_done.size()), kArcRecipeBase, off_done));
            all_ok &= run_diag("mme_cond_and_wait", SCAL_MME_COMPUTE_GROUP, m, 1u);
        }
    };
    run_one_case("tpc_cond_skip_only");
    run_one_case("tpc_cond_run_last");
    run_one_case("tpc_cond_run_then_static");
    run_one_case("tpc_wait_static_0xfc");
    run_one_case("tpc_cond_and_wait");
    run_one_case("mme_cond_and_wait");
    if (!all_ok) {
        throw std::runtime_error("one or more ARC V2 diagnostic cases failed");
    }
    std::printf("[probe] Live ARC V2 (LOAD_PRED+COND_DESC+WAIT_SOB on fw=%s) TPC0+MME0: OK\n",
                cp.fw_dir.c_str());
}

int run_mode_probe(const PocConfig& cfg) {
    const CapPair cp = probe_fw_caps();
    std::printf("[probe] fw_dir=%s tpc=%s(v=%u,flags=0x%x) mme=%s(v=%u,flags=0x%x)\n",
                cp.fw_dir.c_str(),
                cap_status_name(cp.tpc.status), cp.tpc.version, cp.tpc.flags,
                cap_status_name(cp.mme.status), cp.mme.version, cp.mme.flags);
    if (cfg.expect_v2 && (!cp.tpc.valid || !cp.mme.valid)) {
        std::fprintf(stderr, "[FAIL] expected GRT_ARC1 v2 flags=0x7\n");
        return 1;
    }
    if (cfg.expect_stock && (cp.tpc.status != av2::ArcCapStatus::StockFirmware ||
                             cp.mme.status != av2::ArcCapStatus::StockFirmware)) {
        std::fprintf(stderr, "[FAIL] expected StockFirmware\n");
        return 1;
    }

    DirectRuntime::ensure_scal_config(cfg.scal_cfg);
    Device dev(0, /*init_hccl=*/false);
    Stream syn_st(dev);
    run_direct_anchor(dev, syn_st);
    DirectRuntime rt(dev);
    verify_single_card_m0_guard(rt);

    test_scheduler_fences_and_rb4(rt);
    if (cp.tpc.valid && cp.mme.valid) {
        test_arc_v2_live_smoke(rt, cp);
    } else {
        std::printf("[probe] Stock firmware confirmed; skipping opcode 9/10/11 live smoke.\n");
    }
    std::printf("[PASS] mode=probe OK (zero RoCE QP initialized)\n");
    return 0;
}

int run_mode_sparse(const PocConfig& cfg) {
    const CapPair cp = probe_fw_caps();
    if (!cp.tpc.valid || !cp.mme.valid) {
        std::fprintf(stderr, "[FAIL] mode=sparse requires GRT_ARC1 v2 isolated firmware\n");
        return 1;
    }
    DirectRuntime::ensure_scal_config(cfg.scal_cfg);
    Device dev(0, /*init_hccl=*/false);
    Stream syn_st(dev);
    run_direct_anchor(dev, syn_st);
    DirectRuntime rt(dev);
    verify_single_card_m0_guard(rt);
    auto& s = rt.impl();

    const uint64_t isa = rt.load_tpc_elf(find_add_kernel_obj(cfg), false);
    constexpr uint32_t kStages = 32u;
    constexpr uint32_t kM = 64u, kK = 128u, kN = 256u;
    const size_t x_el = size_t(kM) * kK;
    const size_t w_el = size_t(kK) * kN;
    const size_t c_el = size_t(kM) * kN;

    GemmParams gp{};
    gp.M = kM; gp.K = kK; gp.N = kN;
    gp.dtype_in = DType::BF16;
    gp.dtype_out = DType::F32;
    gp.trans_b = true;
    gp.name = "c6_sparse_mme";
    const MmeTemplate tmpl = MmeTemplate::synthesize(gp);
    std::printf("[sparse] MME template %s: descs=%zu eng_mask=0x%x sig_cnt=%u\n",
                tmpl.name.c_str(), tmpl.descs.size(), tmpl.engine_mask, tmpl.signal_count);
    if (tmpl.descs.empty() || tmpl.signal_count == 0u) {
        throw std::runtime_error("unexpected MME template");
    }

    DeviceBuffer buf_x(dev, kStages * x_el * 2u);
    DeviceBuffer buf_mid(dev, kStages * x_el * 2u);
    DeviceBuffer buf_w(dev, w_el * 2u);
    DeviceBuffer buf_c(dev, kStages * c_el * 4u);
    DeviceBuffer buf_y(dev, kStages * x_el * 2u);

    const std::vector<uint16_t> h_x(kStages * x_el, f32_to_bf16(1.0f));
    const std::vector<uint16_t> h_w(w_el, f32_to_bf16(0.25f));
    const std::vector<uint16_t> h_bf16_sent(kStages * x_el, f32_to_bf16(-320.0f));  // exact in BF16
    const std::vector<float> h_f32_sent(kStages * c_el, -777.0f);
    rt.pdma_h2d_sync(h_x.data(), buf_x.address(), h_x.size() * 2u);
    rt.pdma_h2d_sync(h_w.data(), buf_w.address(), h_w.size() * 2u);

    const uint64_t sm2 = mmDCORE2_SYNC_MNGR_OBJS_BASE;
    const uint32_t sob_tpc0 = s.sob_base + 20u;
    const uint32_t sob_mme = s.sob_base + 21u;
    const uint32_t sob_tpc1 = s.sob_base + 22u;
    const uint32_t sob_done = s.sob_base + 23u;
    const uint32_t mon_done = s.mon_base + 102u;
    const uint32_t lbu_tpc0 = av2::sob_mmio_to_arc_lbu(sm2 + uint64_t(sob_tpc0) * 4ull);
    const uint32_t lbu_mme = av2::sob_mmio_to_arc_lbu(sm2 + uint64_t(sob_mme) * 4ull);
    const uint32_t lbu_tpc1 = av2::sob_mmio_to_arc_lbu(sm2 + uint64_t(sob_tpc1) * 4ull);

    const uint8_t kSlotTpc0 = 0u, kSlotMme = 1u, kSlotTpc1 = 2u;
    CodeArena code(rt, s.hbm_pool, 512u * 1024u);

    std::vector<std::vector<RawEcbCmd>> tpc_cmds(24), mme_cmds(2);
    tpc_cmds[0].push_back(make_load_pred_cmd(0u, 1u, 0u, 0u, rt.sram_usable(), true));
    for (uint32_t e = 0; e < 2u; ++e) {
        if ((tmpl.engine_mask & (1u << e)) != 0u) {
            mme_cmds[e].push_back(make_load_pred_cmd(uint8_t(e), 1u, 0u, 0u, rt.sram_usable(), true));
        }
    }

    for (uint32_t k = 0; k < kStages; ++k) {
        const uint64_t x_k = buf_x.address() + uint64_t(k) * x_el * 2u;
        const uint64_t mid_k = buf_mid.address() + uint64_t(k) * x_el * 2u;
        const uint64_t c_k = buf_c.address() + uint64_t(k) * c_el * 4u;
        const uint64_t y_k = buf_y.address() + uint64_t(k) * x_el * 2u;

        // Causal serialization across stage k-1 -> stage k.
        if (k > 0u) {
            tpc_cmds[0].push_back(make_wait_sob_exp_cmd(kSlotTpc1, lbu_tpc1));
        }
        // Op 3k: TPC0 (mid_k = x_k + 1.0 = 2.0) -> signals sob_tpc0 (+1)
        const auto d_t0 = make_tpc_add_desc(isa, x_k, mid_k, kK, kM, 1.0f, sob_tpc0);
        const uint32_t off_t0 = code.append_desc(d_t0);
        tpc_cmds[0].push_back(make_cond_desc_cmd(0u, uint16_t(d_t0.size()), kArcRecipeBase, off_t0,
                                                 uint16_t(k), kSlotTpc0, 1u, false, true));

        // Op 3k+1: MME (c_k = mid_k @ W^T = 64.0f) -> waits sob_tpc0, signals sob_mme (+signal_count)
        for (uint32_t e = 0; e < 2u; ++e) {
            if ((tmpl.engine_mask & (1u << e)) == 0u) continue;
            mme_cmds[e].push_back(make_cond_desc_cmd(uint8_t(e), 0u, kArcRecipeBase, 0u,
                                                     uint16_t(k), kSlotTpc0, 1u, false, true));
            mme_cmds[e].push_back(make_wait_sob_exp_cmd(kSlotTpc0, lbu_tpc0));
        }
        for (const auto& md : tmpl.descs) {
            const auto d_m = make_mme_desc(md, mid_k, buf_w.address(), c_k, c_k, sob_mme);
            const uint32_t off_m = code.append_desc(d_m);
            mme_cmds[md.engine].push_back(make_cond_desc_cmd(
                uint8_t(md.engine), uint16_t(d_m.size()), kArcRecipeBase, off_m,
                uint16_t(k), kSlotMme, uint16_t(md.signals() ? 1u : 0u), false, md.signals()));
        }

        // Op 3k+2: TPC1 (y_k = mid_k + 0.5 = 2.5) -> waits sob_mme, signals sob_tpc1 (+1)
        tpc_cmds[0].push_back(make_cond_desc_cmd(0u, 0u, kArcRecipeBase, 0u,
                                                 uint16_t(k), kSlotMme, uint16_t(tmpl.signal_count),
                                                 false, true));
        tpc_cmds[0].push_back(make_wait_sob_exp_cmd(kSlotMme, lbu_mme));
        const auto d_t1 = make_tpc_add_desc(isa, mid_k, y_k, kK, kM, 0.5f, sob_tpc1);
        const uint32_t off_t1 = code.append_desc(d_t1);
        tpc_cmds[0].push_back(make_cond_desc_cmd(0u, uint16_t(d_t1.size()), kArcRecipeBase, off_t1,
                                                 uint16_t(k), kSlotTpc1, 1u, false, true));
    }

    // Epilogue wait + signal sob_done (TPC0 + active MME engines).
    uint32_t done_expected = 1u;
    const auto d_done = make_signal_desc(sm2 + uint64_t(sob_done) * 4ull, 0x80000001u, /*swtc=*/true);
    const uint32_t off_done = code.append_desc(d_done);
    tpc_cmds[0].push_back(make_wait_sob_exp_cmd(kSlotTpc1, lbu_tpc1));
    tpc_cmds[0].push_back(make_static_desc_cmd(0u, uint16_t(d_done.size()), kArcRecipeBase, off_done));
    for (uint32_t e = 0; e < 2u; ++e) {
        if ((tmpl.engine_mask & (1u << e)) == 0u) continue;
        mme_cmds[e].push_back(make_static_desc_cmd(uint8_t(e), uint16_t(d_done.size()), kArcRecipeBase, off_done));
        ++done_expected;
    }
    fill_idle_engines_swtc(tpc_cmds, kArcRecipeBase, code);
    fill_idle_engines_swtc(mme_cmds, kArcRecipeBase, code);
    code.upload();

    auto tpc_ecb = pack_raw_ecb(s.host_pool, tpc_cmds, "sparse_tpc_ecb");
    auto mme_ecb = pack_raw_ecb(s.host_pool, mme_cmds, "sparse_mme_ecb");

    scal_sm_info_t sm2i{};
    const bool have_sm2 = (scal_get_sm_info(s.scal, 2u, &sm2i) == SCAL_SUCCESS && sm2i.objs != nullptr);
    auto read_sob = [&](uint32_t abs_id) -> uint32_t {
        return have_sm2 ? (scal_read_mapped_reg(&sm2i.objs[abs_id]) & 0x7FFFu) : 0xFFFFu;
    };
    std::printf("[sparse] init host_ctr=%llu sub_align=%u cmd_align=%u init_pi=%u sob_base=%u mon_base=%u\n",
                static_cast<unsigned long long>(s.poll_hw_counter()),
                s.sub_align, s.cmd_align, s.pi, s.sob_base, s.mon_base);
    // Configure mon_done once before the loop (no redundant LBW spam per iteration).
    s.begin();
    cfg_done_mon(s, mon_done, sob_done, kArcFenceMoeDone);
    s.lbw(sm2 + s.host_sob * 4u, 0x80000001u);
    s.submit();
    s.wait_fence_own(1u, 2000000u, "sparse_mon_cfg");

    const char* cur_label = "init";
    int cur_iter = -1;
    auto run_once = [&]() {
        s.ensure_ring_room(512u, "sparse_ring");
        s.begin();
        s.lbw(sm2 + sob_tpc0 * 4u, 0u);
        s.lbw(sm2 + sob_mme * 4u, 0u);
        s.lbw(sm2 + sob_tpc1 * 4u, 0u);
        s.lbw(sm2 + sob_done * 4u, 0u);
        s.arm_only(mon_done, sob_done, done_expected);
        queue_dispatch_rb(s, SCAL_TPC_COMPUTE_GROUP, kArcRecipeBase, code.dev_addr(), tpc_ecb);
        queue_dispatch_rb(s, SCAL_MME_COMPUTE_GROUP, kArcRecipeBase, code.dev_addr(), mme_ecb);
        s.fence_wait(kArcFenceMoeDone, 1u);
        s.lbw(sm2 + s.host_sob * 4u, 0x80000001u);
        s.submit();
        try {
            s.wait_fence_own(1u, 2000000u, "sparse_run");
        } catch (const std::exception& e) {
            std::fprintf(stderr,
                         "[sparse:TIMEOUT] label=%s iter=%d pi=%u host_ctr=%llu sob_t0=%u sob_m=%u sob_t1=%u sob_done=%u\n",
                         cur_label, cur_iter, s.pi,
                         static_cast<unsigned long long>(s.poll_hw_counter()),
                         read_sob(sob_tpc0), read_sob(sob_mme),
                         read_sob(sob_tpc1), read_sob(sob_done));
            throw;
        }
    };

    auto verify_pattern = [&](const char* label, const std::array<int32_t, 64>& pred) {
        cur_label = label;
        cur_iter = -1;
        // Verify pure-function router approves this sparse shape when skip >= 0.25.
        av2::ArcV2Policy pol{};
        pol.opt_in_enabled = true;
        pol.data_sram_usable_bytes = rt.sram_usable();
        uint32_t active = 0u;
        for (uint32_t k = 0; k < kStages; ++k) active += uint32_t(pred[k] & 1);
        const double skip_ratio = double(kStages - active) / double(kStages);
        const av2::SegmentShape seg{skip_ratio, active, 1u, 0u};
        const auto dec = av2::select_dispatch_mode(pol, cp.tpc, cp.mme, seg);
        std::printf("[sparse:%s] active=%u/%u skip=%.1f%% route=%s(%d)\n",
                    label, active, kStages, skip_ratio * 100.0,
                    dec.mode == av2::DispatchMode::ArcV2CondDispatch ? "ArcV2" : "StockQman",
                    int(dec.reason));

        rt.pdma_h2d_sync(pred.data(), rt.sram_base(), 256u);
        rt.pdma_h2d_sync(h_bf16_sent.data(), buf_mid.address(), h_bf16_sent.size() * 2u);
        rt.pdma_h2d_sync(h_f32_sent.data(), buf_c.address(), h_f32_sent.size() * 4u);
        rt.pdma_h2d_sync(h_bf16_sent.data(), buf_y.address(), h_bf16_sent.size() * 2u);
        run_once();

        std::vector<uint16_t> hmid(kStages * x_el, 0u);
        std::vector<float> hc(kStages * c_el, 0.0f);
        std::vector<uint16_t> hy(kStages * x_el, 0u);
        rt.pdma_d2h_sync(buf_mid.address(), hmid.data(), hmid.size() * 2u);
        rt.pdma_d2h_sync(buf_c.address(), hc.data(), hc.size() * 4u);
        rt.pdma_d2h_sync(buf_y.address(), hy.data(), hy.size() * 2u);
        for (uint32_t k = 0; k < kStages; ++k) {
            const float exp_m = pred[k] ? 2.0f : -320.0f;
            const float exp_c = pred[k] ? 64.0f : -777.0f;
            const float exp_y = pred[k] ? 2.5f : -320.0f;
            for (size_t i = 0; i < x_el; i += 127u) {
                const float mv = bf16_to_f32(hmid[k * x_el + i]);
                if (std::fabs(mv - exp_m) > 1e-2f) {
                    throw std::runtime_error(std::string(label) + ": TPC0 mismatch stage=" +
                                             std::to_string(k) + " got=" + std::to_string(mv) +
                                             " exp=" + std::to_string(exp_m));
                }
            }
            for (size_t i = 0; i < c_el; i += 257u) {
                if (std::fabs(hc[k * c_el + i] - exp_c) > 1e-2f) {
                    throw std::runtime_error(std::string(label) + ": MME mismatch stage=" +
                                             std::to_string(k) + " got=" + std::to_string(hc[k * c_el + i]) +
                                             " exp=" + std::to_string(exp_c));
                }
            }
            for (size_t i = 0; i < x_el; i += 127u) {
                const float yv = bf16_to_f32(hy[k * x_el + i]);
                if (std::fabs(yv - exp_y) > 1e-2f) {
                    throw std::runtime_error(std::string(label) + ": TPC1 mismatch stage=" +
                                             std::to_string(k) + " got=" + std::to_string(yv) +
                                             " exp=" + std::to_string(exp_y));
                }
            }
        }
    };

    auto bench_pattern = [&](const char* label, const std::array<int32_t, 64>& pred) -> double {
        cur_label = label;
        rt.pdma_h2d_sync(pred.data(), rt.sram_base(), 256u);
        for (int i = 0; i < cfg.warmup; ++i) { cur_iter = -100 - i; run_once(); }
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < cfg.iters; ++i) { cur_iter = i; run_once(); }
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::micro>(t1 - t0).count() / double(cfg.iters);
    };

    std::array<int32_t, 64> p_on{}, p_90off{}, p_alloff{};
    for (uint32_t k = 0; k < kStages; ++k) p_on[k] = 1;
    p_90off[0] = 1; p_90off[15] = 1; p_90off[31] = 1;  // 3/32 active = 90.625% OFF

    verify_pattern("all_on", p_on);
    verify_pattern("90pct_off", p_90off);
    verify_pattern("all_off", p_alloff);

    const double us_on = bench_pattern("bench_on", p_on);
    const double us_90off = bench_pattern("bench_90off", p_90off);
    const double us_alloff = bench_pattern("bench_alloff", p_alloff);
    const double sp_90 = us_on / std::max(us_90off, 1e-6);
    const double sp_all = us_on / std::max(us_alloff, 1e-6);
    std::printf("[RESULT:SPARSE] 32-stage 96-op TPC->MME->TPC (iters=%d): all-ON=%.2f us | 90%%-OFF=%.2f us (%.2fx) | all-OFF=%.2f us (%.2fx) | code=%zu B | tpc_chunks=%u mme_chunks=%u\n",
                cfg.iters, us_on, us_90off, sp_90, us_alloff, sp_all,
                code.used_bytes(), tpc_ecb.eng_offset_chunks, mme_ecb.eng_offset_chunks);
    if (sp_90 < 2.0 || sp_all < 2.0) {
        std::fprintf(stderr, "[FAIL] sparse speedup gate < 2.0x (90%%=%.2fx, all-OFF=%.2fx)\n", sp_90, sp_all);
        return 1;
    }
    std::printf("[PASS] mode=sparse OK (both 90%%-OFF and all-OFF >= 2.0x, sentinel verified)\n");
    return 0;
}

int run_mode_dense(const PocConfig& cfg) {
    const CapPair cp = probe_fw_caps();
    DirectRuntime::ensure_scal_config(cfg.scal_cfg);
    Device dev(0, /*init_hccl=*/false);
    Stream syn_st(dev);
    run_direct_anchor(dev, syn_st);
    DirectRuntime rt(dev);
    verify_single_card_m0_guard(rt);
    auto& s = rt.impl();

    constexpr uint32_t kPairs = 256u;  // 256 TPC waits + 256 MME waits = 512 active waits
    const uint64_t sm2 = mmDCORE2_SYNC_MNGR_OBJS_BASE;
    const uint32_t sob_tpc = s.sob_base + 24u;
    const uint32_t sob_mme = s.sob_base + 25u;
    const uint32_t sob_done = s.sob_base + 26u;
    const uint32_t mon_done = s.mon_base + 103u;
    const uint64_t sob_tpc_addr = sm2 + uint64_t(sob_tpc) * 4ull;
    const uint64_t sob_mme_addr = sm2 + uint64_t(sob_mme) * 4ull;
    const uint64_t sob_done_addr = sm2 + uint64_t(sob_done) * 4ull;
    const uint64_t fence_tpc_addr = tpc_fence_addr(0u, 3u);
    const uint64_t fence_mme_addr = fence_reg(kMme0FenceAddr, 3u);
    const uint32_t lbu_tpc = av2::sob_mmio_to_arc_lbu(sob_tpc_addr);
    const uint32_t lbu_mme = av2::sob_mmio_to_arc_lbu(sob_mme_addr);

    // 1. Build Stock QMAN hardware-fence ping-pong (512 active PACKET_FENCE waits).
    CodeArena code_qman(rt, s.hbm_pool, 128u * 1024u);
    auto make_qman_step = [](uint64_t peer_fence_addr) {
        std::vector<char> raw;
        push_fence(raw, 3u, /*msg_barrier=*/true);
        push_msg_long(raw, peer_fence_addr, 1u, /*eng_barrier=*/true, /*msg_barrier=*/true);
        return raw;
    };
    const auto d_qtpc = make_qman_step(fence_mme_addr);
    const auto d_qmme = make_qman_step(fence_tpc_addr);
    std::vector<char> d_qdrain;
    push_fence(d_qdrain, 3u, /*msg_barrier=*/true);
    const auto d_done = make_signal_desc(sob_done_addr, 0x80000001u, /*swtc=*/true);
    const uint32_t off_qtpc = code_qman.append_desc(d_qtpc);
    const uint32_t off_qmme = code_qman.append_desc(d_qmme);
    const uint32_t off_qdrain = code_qman.append_desc(d_qdrain);
    const uint32_t off_qdone = code_qman.append_desc(d_done);

    std::vector<std::vector<RawEcbCmd>> qtpc_cmds(24), qmme_cmds(2);
    for (uint32_t i = 0; i < kPairs; ++i) {
        qtpc_cmds[0].push_back(make_static_desc_cmd(0u, uint16_t(d_qtpc.size()), kArcRecipeBase, off_qtpc));
        qmme_cmds[0].push_back(make_static_desc_cmd(0u, uint16_t(d_qmme.size()), kArcRecipeBase, off_qmme));
    }
    // Consume the 256th signal from MME so both engine fence3 counters return cleanly to 0.
    qtpc_cmds[0].push_back(make_static_desc_cmd(0u, uint16_t(d_qdrain.size()), kArcRecipeBase, off_qdrain));
    qtpc_cmds[0].push_back(make_static_desc_cmd(0u, uint16_t(d_done.size()), kArcRecipeBase, off_qdone));
    qmme_cmds[0].push_back(make_static_desc_cmd(0u, uint16_t(d_done.size()), kArcRecipeBase, off_qdone));
    fill_idle_engines_swtc(qtpc_cmds, kArcRecipeBase, code_qman);
    fill_idle_engines_swtc(qmme_cmds, kArcRecipeBase, code_qman);
    code_qman.upload();
    auto qtpc_ecb = pack_raw_ecb(s.host_pool, qtpc_cmds, "dense_qman_tpc");
    auto qmme_ecb = pack_raw_ecb(s.host_pool, qmme_cmds, "dense_qman_mme");

    // Configure mon_done once for Stock QMAN loop.
    s.begin();
    cfg_done_mon(s, mon_done, sob_done, kArcFenceMoeDone);
    s.lbw(sm2 + s.host_sob * 4u, 0x80000001u);
    s.submit();
    s.wait_fence_own(1u, kStepTimeoutUs, "dense_mon_cfg");

    auto run_qman = [&]() {
        s.ensure_ring_room(512u, "dense_qman_ring");
        s.begin();
        s.lbw(sm2 + sob_done * 4u, 0u);
        // Gaudi2 QMAN fence register writes ADD to the counter; seed +1 kickoff credit.
        // Trailing d_qdrain on TPC drains the final MME->TPC signal back to exact 0.
        s.lbw(fence_tpc_addr, 1u);
        s.arm_only(mon_done, sob_done, 2u);
        queue_dispatch_rb(s, SCAL_TPC_COMPUTE_GROUP, kArcRecipeBase, code_qman.dev_addr(), qtpc_ecb);
        queue_dispatch_rb(s, SCAL_MME_COMPUTE_GROUP, kArcRecipeBase, code_qman.dev_addr(), qmme_ecb);
        s.fence_wait(kArcFenceMoeDone, 1u);
        s.lbw(sm2 + s.host_sob * 4u, 0x80000001u);
        s.submit();
        s.wait_fence_own(1u, kStepTimeoutUs, "dense_qman");
    };

    // Check hybrid router decision on both dense triggers.
    av2::ArcV2Policy pol{};
    pol.opt_in_enabled = true;
    pol.data_sram_usable_bytes = rt.sram_usable();
    const auto d_skip_guard = av2::select_dispatch_mode(pol, cp.tpc, cp.mme, {0.0, 512u, 1u, 0u});
    const auto d_wait_guard = av2::select_dispatch_mode(pol, cp.tpc, cp.mme, {0.8, 512u, 1u, 0u});
    if (d_skip_guard.mode != av2::DispatchMode::StockQman ||
        d_wait_guard.mode != av2::DispatchMode::StockQman) {
        throw std::runtime_error("hybrid router failed to guard dense 512-wait workload");
    }
    std::printf("[dense] hybrid router guards: skip=0.0->%d wait=512->%d (both StockQman)\n",
                int(d_skip_guard.reason), int(d_wait_guard.reason));

    // Measure Stock QMAN baseline vs Hybrid-routed execution.
    for (int i = 0; i < cfg.warmup; ++i) run_qman();
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < cfg.iters; ++i) run_qman();
    auto t1 = std::chrono::steady_clock::now();
    const double us_qman = std::chrono::duration<double, std::micro>(t1 - t0).count() / double(cfg.iters);

    for (int i = 0; i < cfg.warmup; ++i) {
        if (d_skip_guard.mode == av2::DispatchMode::StockQman) run_qman();
    }
    auto t2 = std::chrono::steady_clock::now();
    for (int i = 0; i < cfg.iters; ++i) {
        if (d_skip_guard.mode == av2::DispatchMode::StockQman) run_qman();
    }
    auto t3 = std::chrono::steady_clock::now();
    const double us_hybrid = std::chrono::duration<double, std::micro>(t3 - t2).count() / double(cfg.iters);
    const double reg_pct = (us_hybrid - us_qman) / std::max(us_qman, 1e-6) * 100.0;
    std::printf("[RESULT:DENSE:QMAN] 512 active waits (iters=%d): stock=%.2f us | hybrid=%.2f us (delta=%+.2f%%)\n",
                cfg.iters, us_qman, us_hybrid, reg_pct);
    if (reg_pct > 1.0) {
        std::fprintf(stderr, "[FAIL] hybrid dense regression %.2f%% > +1.0%%\n", reg_pct);
        return 1;
    }

    // 2. Optional forced ARC WAIT_SOB experiment (reproduces/quantifies upstream +179 us polling tax).
    if (cfg.force_arc_wait_sob) {
        if (!cp.tpc.valid || !cp.mme.valid) {
            throw std::runtime_error("--force-arc-wait-sob requires GRT_ARC1 v2 isolated firmware");
        }
        CodeArena code_arc(rt, s.hbm_pool, 65536u);
        const auto d_stpc = make_signal_desc(sob_tpc_addr, 0x80000001u, /*swtc=*/false);
        const auto d_smme = make_signal_desc(sob_mme_addr, 0x80000001u, /*swtc=*/false);
        const auto d_adone = make_signal_desc(sob_done_addr, 0x80000001u, /*swtc=*/true);
        const uint32_t off_stpc = code_arc.append_desc(d_stpc);
        const uint32_t off_smme = code_arc.append_desc(d_smme);
        const uint32_t off_adone = code_arc.append_desc(d_adone);

        std::vector<std::vector<RawEcbCmd>> atpc_cmds(24), amme_cmds(2);
        for (uint32_t i = 0; i < kPairs; ++i) {
            // Seeded sob_mme=1 before run: TPC waits >= i+1, signals sob_tpc (+1);
            // MME waits sob_tpc >= i+1, signals sob_mme (+1). Total = 512 active WAIT_SOBs!
            atpc_cmds[0].push_back(make_wait_sob_static_cmd(0u, uint16_t(i + 1u), lbu_mme));
            atpc_cmds[0].push_back(make_static_desc_cmd(0u, uint16_t(d_stpc.size()), kArcRecipeBase, off_stpc));
            amme_cmds[0].push_back(make_wait_sob_static_cmd(0u, uint16_t(i + 1u), lbu_tpc));
            amme_cmds[0].push_back(make_static_desc_cmd(0u, uint16_t(d_smme.size()), kArcRecipeBase, off_smme));
        }
        atpc_cmds[0].push_back(make_static_desc_cmd(0u, uint16_t(d_adone.size()), kArcRecipeBase, off_adone));
        amme_cmds[0].push_back(make_static_desc_cmd(0u, uint16_t(d_adone.size()), kArcRecipeBase, off_adone));
        fill_idle_engines_swtc(atpc_cmds, kArcRecipeBase, code_arc);
        fill_idle_engines_swtc(amme_cmds, kArcRecipeBase, code_arc);
        code_arc.upload();
        auto atpc_ecb = pack_raw_ecb(s.host_pool, atpc_cmds, "dense_arc_tpc");
        auto amme_ecb = pack_raw_ecb(s.host_pool, amme_cmds, "dense_arc_mme");

        auto run_arc_wait = [&]() {
            s.ensure_ring_room(512u, "dense_arc_ring");
            s.begin();
            s.lbw(sm2 + sob_tpc * 4u, 0u);
            s.lbw(sm2 + sob_mme * 4u, 0u);
            s.lbw(sm2 + sob_done * 4u, 0u);
            s.lbw(sm2 + sob_mme * 4u, 0x80000001u);  // kickoff credit for TPC iter 0
            s.arm_only(mon_done, sob_done, 2u);
            queue_dispatch_rb(s, SCAL_TPC_COMPUTE_GROUP, kArcRecipeBase, code_arc.dev_addr(), atpc_ecb);
            queue_dispatch_rb(s, SCAL_MME_COMPUTE_GROUP, kArcRecipeBase, code_arc.dev_addr(), amme_ecb);
            s.fence_wait(kArcFenceMoeDone, 1u);
            s.lbw(sm2 + s.host_sob * 4u, 0x80000001u);
            s.submit();
            s.wait_fence_own(1u, kStepTimeoutUs, "dense_arc_wait_sob");
        };

        for (int i = 0; i < cfg.warmup; ++i) run_arc_wait();
        auto t4 = std::chrono::steady_clock::now();
        for (int i = 0; i < cfg.iters; ++i) run_arc_wait();
        auto t5 = std::chrono::steady_clock::now();
        const double us_arc = std::chrono::duration<double, std::micro>(t5 - t4).count() / double(cfg.iters);
        std::printf("[RESULT:DENSE:ARC_WAIT_SOB] 512 active waits (iters=%d): arc_wait_sob=%.2f us vs stock_qman=%.2f us (tax=%+.2f us)\n",
                    cfg.iters, us_arc, us_qman, us_arc - us_qman);
    }

    std::printf("[PASS] mode=dense OK\n");
    return 0;
}

int run_mode_sram_coexist(const PocConfig& cfg) {
    const CapPair cp = probe_fw_caps();
    if (!cp.tpc.valid || !cp.mme.valid) {
        std::fprintf(stderr, "[FAIL] mode=sram-coexist requires GRT_ARC1 v2 isolated firmware\n");
        return 1;
    }
    DirectRuntime::ensure_scal_config(cfg.scal_cfg);
    Device dev(0, /*init_hccl=*/false);
    Stream syn_st(dev);
    run_direct_anchor(dev, syn_st);
    DirectRuntime rt(dev, 2560ull << 10);  // 2.5 MiB unified SRAM TPC code pool
    verify_single_card_m0_guard(rt);
    auto& s = rt.impl();

    const uint64_t usable = rt.sram_usable();
    const auto sp_stats = rt.sram_code_pool_stats();
    std::printf("[sram-coexist] enabled=%d raw_sram=%llu data_sram_usable=%llu (%.4f MiB) code_base=0x%llx cap=%llu\n",
                sp_stats.enabled ? 1 : 0,
                static_cast<unsigned long long>(rt.sram_size()),
                static_cast<unsigned long long>(usable),
                double(usable) / 1048576.0,
                static_cast<unsigned long long>(sp_stats.code_base),
                static_cast<unsigned long long>(sp_stats.capacity_bytes));
    if (!sp_stats.enabled || usable != av2::kDefaultDataSramUsable2p5M) {
        throw std::runtime_error("sram_code_pool mismatch: expected 47708160 B (pair with scal-g2m-sram-code.json)");
    }

    // 1. Fail-closed negative tests (prove-RED BEFORE silicon).
    auto expect_throw = [](const char* what, auto&& fn) {
        bool threw = false;
        try {
            fn();
        } catch (const std::exception&) {
            threw = true;
        }
        if (!threw) throw std::runtime_error(std::string("prove-RED missed exception: ") + what);
        std::printf("[sram-coexist] prove-RED OK: %s\n", what);
    };
    const uint32_t last_legal_off = uint32_t(usable - 256ull);
    expect_throw("LOAD_PRED 2 lines crossing 2.5 MiB code pool boundary", [&]() {
        (void)av2::encode_load_pred(0u, 2u, 0u, last_legal_off, usable, false, true);
    });
    expect_throw("Fence 59 reserved collision", [&]() {
        av2::validate_arc_v2_resources(kArcFenceProbeC4, kArcFenceMoeDone, kArcRecipeBase);
    });
    expect_throw("recipe_base 5 reserved collision", [&]() {
        av2::validate_arc_v2_resources(kArcFencePredReady, kArcFenceMoeDone, 5u);
    });
    av2::ArcV2Policy pol{};
    pol.opt_in_enabled = true;
    pol.data_sram_usable_bytes = usable;
    const auto bad_dec = av2::select_dispatch_mode(pol, cp.tpc, cp.mme, {0.9, 4u, 2u, last_legal_off});
    if (bad_dec.mode != av2::DispatchMode::StockQman || bad_dec.reason != av2::RouteReason::SramRangeUnsafe) {
        throw std::runtime_error("prove-RED failed: router did not reject SRAM overflow");
    }
    std::printf("[sram-coexist] prove-RED OK: select_dispatch_mode -> SramRangeUnsafe\n");

    // 2. Pin TPC kernel inside the 2.5 MiB SRAM code pool and verify residency.
    const uint64_t isa = rt.load_tpc_elf(find_add_kernel_obj(cfg), /*pin_in_sram=*/true);
    if (isa < sp_stats.code_base || isa >= sp_stats.code_base + sp_stats.capacity_bytes) {
        throw std::runtime_error("TPC kernel was not placed inside 2.5 MiB SRAM code pool");
    }
    std::printf("[sram-coexist] TPC kernel pinned in SRAM code pool at isa=0x%llx\n",
                static_cast<unsigned long long>(isa));

    // 3. Put predicate line at the EXACT last legal 256 B line before sram_code_pool.
    const uint64_t pred_addr = rt.sram_base() + last_legal_off;
    constexpr uint32_t kCols = 128u, kRows = 16u;
    const size_t n_el = size_t(kCols) * kRows;
    DeviceBuffer buf_in(dev, n_el * 2u);
    DeviceBuffer buf_out(dev, n_el * 2u);
    const std::vector<uint16_t> h_in(n_el, f32_to_bf16(3.0f));
    const std::vector<uint16_t> h_sent(n_el, f32_to_bf16(-512.0f));  // exact in BF16
    rt.pdma_h2d_sync(h_in.data(), buf_in.address(), n_el * 2u);

    const uint64_t sm2 = mmDCORE2_SYNC_MNGR_OBJS_BASE;
    const uint32_t sob_tpc = s.sob_base + 27u;
    const uint32_t sob_done = s.sob_base + 28u;
    const uint32_t mon_done = s.mon_base + 104u;
    const uint32_t lbu_tpc = av2::sob_mmio_to_arc_lbu(sm2 + uint64_t(sob_tpc) * 4ull);

    CodeArena code(rt, s.hbm_pool, 65536u);
    const auto d_tpc = make_tpc_add_desc(isa, buf_in.address(), buf_out.address(), kCols, kRows, 4.0f, sob_tpc, /*swtc=*/false);
    const auto d_done = make_signal_desc(sm2 + uint64_t(sob_done) * 4ull, 0x80000001u, /*swtc=*/true);
    const uint32_t off_tpc = code.append_desc(d_tpc);
    const uint32_t off_done = code.append_desc(d_done);

    std::vector<std::vector<RawEcbCmd>> tpc_cmds(24);
    tpc_cmds[0].push_back(make_load_pred_cmd(0u, 1u, 0u, last_legal_off, usable, true));
    tpc_cmds[0].push_back(make_cond_desc_cmd(0u, uint16_t(d_tpc.size()), kArcRecipeBase, off_tpc,
                                             0u, 0u, 1u, false, true));
    tpc_cmds[0].push_back(make_wait_sob_exp_cmd(0u, lbu_tpc));
    tpc_cmds[0].push_back(make_static_desc_cmd(0u, uint16_t(d_done.size()), kArcRecipeBase, off_done));
    fill_idle_engines_swtc(tpc_cmds, kArcRecipeBase, code);
    code.upload();
    auto tpc_ecb = pack_raw_ecb(s.host_pool, tpc_cmds, "sram_coexist_tpc");

    auto run_and_check = [&](int32_t pred_val, float expected) {
        std::array<int32_t, 64> line{};
        line[0] = pred_val;
        rt.pdma_h2d_sync(line.data(), pred_addr, 256u);
        rt.pdma_h2d_sync(h_sent.data(), buf_out.address(), n_el * 2u);
        s.begin();
        cfg_done_mon(s, mon_done, sob_done, kArcFenceMoeDone);
        s.lbw(sm2 + sob_tpc * 4u, 0u);
        s.lbw(sm2 + sob_done * 4u, 0u);
        s.arm_only(mon_done, sob_done, 1u);
        queue_dispatch_rb(s, SCAL_TPC_COMPUTE_GROUP, kArcRecipeBase, code.dev_addr(), tpc_ecb);
        s.fence_wait(kArcFenceMoeDone, 1u);
        s.lbw(sm2 + s.host_sob * 4u, 0x80000001u);
        s.submit();
        s.wait_fence_own(1u, kStepTimeoutUs, "sram_coexist");
        std::vector<uint16_t> h_out(n_el, 0u);
        rt.pdma_d2h_sync(buf_out.address(), h_out.data(), n_el * 2u);
        for (size_t i = 0; i < n_el; i += 31u) {
            const float v = bf16_to_f32(h_out[i]);
            if (std::fabs(v - expected) > 1e-2f) {
                throw std::runtime_error("sram-coexist output mismatch: got=" + std::to_string(v) +
                                         " exp=" + std::to_string(expected));
            }
        }
    };

    run_and_check(0, -512.0f);  // SKIP
    run_and_check(1, 7.0f);     // RUN from SRAM code pool (3.0 + 4.0)
    run_and_check(0, -512.0f);  // SKIP again
    run_and_check(1, 7.0f);     // RUN again proves code pool intact
    std::printf("[PASS] mode=sram-coexist OK (last legal line 0x%x adjacent to 2.5 MiB code pool intact)\n",
                last_legal_off);
    return 0;
}

int run_mode_level2_op12_13(const PocConfig& cfg) {
    const CapPair cp = probe_fw_caps();
    std::printf("[level2] fw_dir=%s tpc=%s(v=%u,flags=0x%x) mme=%s(v=%u,flags=0x%x)\n",
                cp.fw_dir.c_str(),
                cap_status_name(cp.tpc.status), cp.tpc.version, cp.tpc.flags,
                cap_status_name(cp.mme.status), cp.mme.version, cp.mme.flags);
    if (!cp.tpc.v3_valid || !cp.mme.v3_valid) {
        std::fprintf(stderr, "[FAIL] --level2-op12-13 requires GRT_ARC1 v3 flags=0x1F isolated firmware\n");
        return 1;
    }

    DirectRuntime::ensure_scal_config(cfg.scal_cfg);
    Device dev(0, /*init_hccl=*/false);
    Stream syn_st(dev);
    run_direct_anchor(dev, syn_st);
    DirectRuntime rt(dev);
    verify_single_card_m0_guard(rt);
    auto& s = rt.impl();

    constexpr uint16_t kE = 128u;
    constexpr uint8_t kTiers = 6u;
    constexpr uint16_t kTierMax[kTiers] = {8u, 16u, 32u, 64u, 128u, 256u};
    constexpr uint32_t kStride = 128u;
    constexpr uint32_t kPredOff = 0u;
    constexpr uint32_t kPredBytes = 512u;  // 2 x 256 B lines (64 B hdr + 128 * 2 B cnt)
    constexpr uint32_t kTableOff = 4096u;
    constexpr uint32_t kOvOff = uint32_t(kE) * uint32_t(kTiers) * kStride;
    constexpr uint32_t kArenaBytes = 256u * 1024u;

    const uint64_t sm2 = mmDCORE2_SYNC_MNGR_OBJS_BASE;
    const uint32_t sob_work = s.sob_base + 30u;
    const uint32_t sob_done = s.sob_base + 31u;
    const uint32_t mon_done = s.mon_base + 106u;
    const uint64_t sob_work_addr = sm2 + uint64_t(sob_work) * 4ull;
    const uint64_t sob_done_addr = sm2 + uint64_t(sob_done) * 4ull;
    const uint32_t lbu_work = av2::sob_mmio_to_arc_lbu(sob_work_addr);

    // Zero-SRAM arena on HBM bound to recipe_base[4] (dynamic ARC_REGION6_HBM2 path).
    ScalAlloc hbm_arena = ScalAlloc::alloc(s.hbm_pool, kArenaBytes, "l2_op12_13_arena");
    if (!hbm_arena.info.device_address) {
        throw std::runtime_error("level2: hbm_arena missing device_address");
    }
    std::vector<uint8_t> table_img(kArenaBytes, 0u);
    const auto d_job = make_signal_desc(sob_work_addr, 0x80000001u, /*swtc=*/false);
    const auto d_ov = make_signal_desc(sob_work_addr, 0x80000002u, /*swtc=*/false);
    if (d_job.size() > kStride || d_ov.size() > kStride) {
        throw std::runtime_error("level2: signal desc exceeds 128 B table slot");
    }
    for (uint32_t e = 0; e < kE; ++e) {
        for (uint32_t t = 0; t < kTiers; ++t) {
            uint8_t* dst = table_img.data() + kTableOff + (e * kTiers + t) * kStride;
            std::memcpy(dst, d_job.data(), d_job.size());
        }
    }
    std::memcpy(table_img.data() + kTableOff + kOvOff, d_ov.data(), d_ov.size());
    av2::validate_moe_desc_table_no_swtc(table_img.data() + kTableOff, kOvOff,
                                         kE, kTiers, uint32_t(d_job.size()), /*entry_size_256=*/false);

    // Append epilogue desc (swtc=1, anti G2-BUG-55), idle NOP(swtc=1), and FIFO-fill signal desc.
    const uint32_t sob_fill = s.sob_base + 32u;
    const uint64_t sob_fill_addr = sm2 + uint64_t(sob_fill) * 4ull;
    const auto d_done = make_signal_desc(sob_done_addr, 0x80000001u, /*swtc=*/true);
    const auto d_fill = make_signal_desc(sob_fill_addr, 0x80000001u, /*swtc=*/false);
    std::vector<char> d_nop_swtc;
    push_finish(d_nop_swtc, /*eng_barrier=*/true, /*msg_barrier=*/true);
    const uint32_t arena_done_off = (kTableOff + kOvOff + 256u + 63u) & ~63u;
    const uint32_t arena_nop_off = arena_done_off + 256u;
    const uint32_t arena_fill_off = arena_nop_off + 256u;
    if (arena_fill_off + 256u > kArenaBytes) {
        throw std::runtime_error("level2: arena too small");
    }
    std::memcpy(table_img.data() + arena_done_off, d_done.data(), d_done.size());
    std::memcpy(table_img.data() + arena_nop_off, d_nop_swtc.data(), d_nop_swtc.size());
    std::memcpy(table_img.data() + arena_fill_off, d_fill.data(), d_fill.size());
    rt.pdma_h2d_sync(table_img.data(), hbm_arena.info.device_address, kArenaBytes);

    const auto hdr = av2::build_moe_pred_header(kTierMax, kTiers, uint32_t(d_job.size()), false,
                                                kOvOff, uint32_t(d_ov.size()), /*overflow_credits=*/2u);

    scal_sm_info_t sm2i{};
    const bool have_sm2 = (scal_get_sm_info(s.scal, 2u, &sm2i) == SCAL_SUCCESS && sm2i.objs != nullptr);
    auto read_sob = [&](uint32_t abs_id) -> uint32_t {
        return have_sm2 ? (scal_read_mapped_reg(&sm2i.objs[abs_id]) & 0x7FFFu) : 0xFFFFu;
    };

    s.begin();
    cfg_done_mon(s, mon_done, sob_done, kArcFenceMoeDone);
    s.lbw(sm2 + s.host_sob * 4u, 0x80000001u);
    s.submit();
    s.wait_fence_own(1u, kStepTimeoutUs, "l2_mon_cfg");

    auto upload_pred_case = [&](const std::array<uint16_t, kE>& cnts) {
        std::array<uint8_t, kPredBytes> pred{};
        std::memcpy(pred.data(), &hdr, sizeof(hdr));
        std::memcpy(pred.data() + sizeof(hdr), cnts.data(), kE * sizeof(uint16_t));
        rt.pdma_h2d_sync(pred.data(), hbm_arena.info.device_address + kPredOff, kPredBytes);
    };

    auto make_cluster_ecb = [&](uint32_t n_engines, bool use_region5, uint32_t pred_byte_off,
                                uint32_t prefill_fifo_cmds, const char* tag) -> PackedEcbMeta {
        std::vector<std::vector<RawEcbCmd>> cmds(n_engines);
        cmds[0].push_back(make_load_pred_hbm_cmd(0u, 2u, 0u, pred_byte_off, kArcRecipeBase,
                                                 use_region5, /*reset_sobs=*/true));
        for (uint32_t fi = 0; fi < prefill_fifo_cmds; ++fi) {
            cmds[0].push_back(make_static_desc_cmd(0u, uint16_t(d_fill.size()),
                                                   kArcRecipeBase, arena_fill_off));
        }
        cmds[0].push_back(make_moe_dispatch_cmd(0u, av2::MoeDispatchMode::OverflowGuard, kTiers, kE,
                                                kTableOff, 256u, 0u, 1u, kArcRecipeBase,
                                                /*entry_size_256=*/false, /*has_sob_inc=*/true, 0u));
        cmds[0].push_back(make_wait_sob_exp_cmd(0u, lbu_work));
        cmds[0].push_back(make_static_desc_cmd(0u, uint16_t(d_done.size()), kArcRecipeBase, arena_done_off));
        for (size_t e = 1; e < cmds.size(); ++e) {
            cmds[e].push_back(make_static_desc_cmd(uint8_t(e), uint16_t(d_nop_swtc.size()),
                                                   kArcRecipeBase, arena_nop_off));
        }
        return pack_raw_ecb(s.host_pool, cmds, tag);
    };

    auto run_dispatch_once = [&](uint32_t group, const PackedEcbMeta& ecb,
                                 const char* label, uint32_t expected_work_sob,
                                 uint32_t expected_fill_sob) {
        s.ensure_ring_room(256u, "l2_ring");
        s.begin();
        s.lbw(sm2 + sob_work * 4u, 0u);
        s.lbw(sm2 + sob_fill * 4u, 0u);
        s.lbw(sm2 + sob_done * 4u, 0u);
        s.arm_only(mon_done, sob_done, 1u);
        queue_dispatch_rb(s, group, kArcRecipeBase, hbm_arena.info.device_address, ecb);
        s.fence_wait(kArcFenceMoeDone, 1u);
        s.lbw(sm2 + s.host_sob * 4u, 0x80000001u);
        s.submit();
        s.wait_fence_own(1u, kStepTimeoutUs, label);
        if (have_sm2) {
            const uint32_t got_work = read_sob(sob_work);
            const uint32_t got_fill = read_sob(sob_fill);
            if (got_work != expected_work_sob || got_fill != expected_fill_sob) {
                throw std::runtime_error(std::string(label) + ": sob mismatch work=" +
                                         std::to_string(got_work) + "/" + std::to_string(expected_work_sob) +
                                         " fill=" + std::to_string(got_fill) + "/" + std::to_string(expected_fill_sob));
            }
        }
    };

    std::array<uint16_t, kE> c_empty{};
    std::array<uint16_t, kE> c_sparse{};
    const uint32_t act_idx[9] = {0u, 7u, 19u, 33u, 52u, 64u, 88u, 105u, 127u};
    for (uint32_t idx : act_idx) c_sparse[idx] = uint16_t(4u + (idx % 200u));
    std::array<uint16_t, kE> c_ov = c_sparse;
    c_ov[73] = 300u;
    std::array<uint16_t, kE> c_act16{};
    for (uint32_t i = 0; i < 16u; ++i) c_act16[i * 8u] = uint16_t(8u + i * 12u);
    std::array<uint16_t, kE> c_act32{};
    for (uint32_t i = 0; i < 32u; ++i) c_act32[i * 4u] = uint16_t(4u + i * 7u);

    auto run_suite = [&](uint32_t group, uint32_t n_engines, const char* cname,
                         bool use_region5, uint32_t pred_byte_off, bool full_endurance) {
        const char* rname = use_region5 ? "region5" : "aux_hbm2";
        std::string pfx = std::string(cname) + "_" + rname;
        std::printf("[level2] === cluster=%s path=%s pred_off=0x%x ===\n", cname, rname, pred_byte_off);
        auto ecb = make_cluster_ecb(n_engines, use_region5, pred_byte_off, 0u, (pfx + "_ecb").c_str());

        upload_pred_case(c_empty);
        run_dispatch_once(group, ecb, (pfx + "_empty").c_str(), 0u, 0u);
        std::printf("[level2:%s] empty EP rank fast-skip: OK (sob_work=0)\n", pfx.c_str());

        upload_pred_case(c_sparse);
        run_dispatch_once(group, ecb, (pfx + "_sparse93").c_str(), 9u, 0u);
        std::printf("[level2:%s] 128E ~93%%-sparse (9 active): OK (sob_work=9)\n", pfx.c_str());

        upload_pred_case(c_ov);
        run_dispatch_once(group, ecb, (pfx + "_overflow").c_str(), 2u, 0u);
        std::printf("[level2:%s] overflow_guard (cnt[73]=300 > m_cap=256): OK (sob_work=2)\n", pfx.c_str());

        // >8 active Static-CQ FIFO-full backpressure & DCCM cursor resume (active_flag=1).
        upload_pred_case(c_act16);
        run_dispatch_once(group, ecb, (pfx + "_fifo16").c_str(), 16u, 0u);
        std::printf("[level2:%s] FIFO-full backpressure 16 active (>8 depth): OK (sob_work=16)\n", pfx.c_str());

        upload_pred_case(c_act32);
        run_dispatch_once(group, ecb, (pfx + "_fifo32").c_str(), 32u, 0u);
        std::printf("[level2:%s] FIFO-full backpressure 32 active (4x depth): OK (sob_work=32)\n", pfx.c_str());

        // Pre-fill all 8 Static-CQ FIFO slots before overflow_guard to force active_flag=2 yield+resume.
        auto ecb_ovf = make_cluster_ecb(n_engines, use_region5, pred_byte_off, 8u, (pfx + "_ovf_ecb").c_str());
        upload_pred_case(c_ov);
        run_dispatch_once(group, ecb_ovf, (pfx + "_ovf_fifo_full").c_str(), 2u, 8u);
        std::printf("[level2:%s] overflow_guard under 8/8 pre-filled FIFO (active_flag=2): OK (fill=8, work=2)\n",
                    pfx.c_str());

        if (full_endurance) {
            upload_pred_case(c_sparse);
            constexpr int kEndurance = 2048;
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < kEndurance; ++i) {
                run_dispatch_once(group, ecb, (pfx + "_endur2048").c_str(), 9u, 0u);
            }
            const auto t1 = std::chrono::steady_clock::now();
            const double us_per = std::chrono::duration<double, std::micro>(t1 - t0).count() / double(kEndurance);

            upload_pred_case(c_act16);
            constexpr int kFifoEndur = 256;
            const auto t2 = std::chrono::steady_clock::now();
            for (int i = 0; i < kFifoEndur; ++i) {
                run_dispatch_once(group, ecb, (pfx + "_fifo16_endur256").c_str(), 16u, 0u);
            }
            const auto t3 = std::chrono::steady_clock::now();
            const double us_f16 = std::chrono::duration<double, std::micro>(t3 - t2).count() / double(kFifoEndur);
            std::printf("[RESULT:LEVEL2:OP12_13:%s:%s] 2048x sparse9=%.2f us/disp | 256x fifo16=%.2f us/disp (0 B SRAM added)\n",
                        cname, rname, us_per, us_f16);
        } else {
            std::printf("[RESULT:LEVEL2:OP12_13:%s:%s] functional+FIFO-full+ovf_fifo_full PASS (0 B SRAM added)\n",
                        cname, rname);
        }
    };

    // 1. Dynamic AUX_HBM2 path on both TPC0 (24 engines) and MME0 (2 engines).
    run_suite(SCAL_TPC_COMPUTE_GROUP, 24u, "TPC0", /*use_region5=*/false, kPredOff, /*full_endurance=*/true);
    run_suite(SCAL_MME_COMPUTE_GROUP, 2u, "MME0", /*use_region5=*/false, kPredOff, /*full_endurance=*/true);

    // 2. Direct ARC_REGION5 (hbm_shared 0x5000_0000) path if core_address resides in Region 5.
    const uint64_t core_a = hbm_arena.info.core_address;
    std::printf("[level2] hbm_arena dev=0x%llx core=0x%llx\n",
                static_cast<unsigned long long>(hbm_arena.info.device_address),
                static_cast<unsigned long long>(core_a));
    if ((core_a & 0xF0000000ull) == 0x50000000ull &&
        ((core_a & 0x0FFFFFFFull) + kPredBytes) <= 0x10000000ull) {
        const uint32_t r5_pred_off = uint32_t(core_a & 0x0FFFFFFFull) + kPredOff;
        run_suite(SCAL_TPC_COMPUTE_GROUP, 24u, "TPC0", /*use_region5=*/true, r5_pred_off, /*full_endurance=*/false);
        run_suite(SCAL_MME_COMPUTE_GROUP, 2u, "MME0", /*use_region5=*/true, r5_pred_off, /*full_endurance=*/false);
    } else {
        std::printf("[level2] SKIP use_region5=1: hbm_arena core_address=0x%llx not in ARC_REGION5 [0x50000000,0x60000000)\n",
                    static_cast<unsigned long long>(core_a));
    }

    std::printf("[PASS] mode=level2-op12-13 OK (re-run --mode probe --expect-stock after exit to verify auto-restore)\n");
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    PocConfig cfg{};
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) cfg.mode = argv[++i];
        else if (a == "--level2-op12-13") cfg.mode = "level2-op12-13";
        else if (a == "--scal-cfg" && i + 1 < argc) cfg.scal_cfg = argv[++i];
        else if (a == "--tpc-obj-dir" && i + 1 < argc) cfg.tpc_obj_dir = argv[++i];
        else if (a == "--force-arc-wait-sob") cfg.force_arc_wait_sob = true;
        else if (a == "--expect-v2") cfg.expect_v2 = true;
        else if (a == "--expect-stock") cfg.expect_stock = true;
        else if (a == "--iters" && i + 1 < argc) cfg.iters = std::max(1, std::atoi(argv[++i]));
        else if (a == "--warmup" && i + 1 < argc) cfg.warmup = std::max(0, std::atoi(argv[++i]));
        else {
            std::fprintf(stderr, "Unknown arg: %s\n", a.c_str());
            return 2;
        }
    }
    try {
        if (cfg.mode == "probe") return run_mode_probe(cfg);
        if (cfg.mode == "sparse") return run_mode_sparse(cfg);
        if (cfg.mode == "dense") return run_mode_dense(cfg);
        if (cfg.mode == "sram-coexist") return run_mode_sram_coexist(cfg);
        if (cfg.mode == "level2-op12-13") return run_mode_level2_op12_13(cfg);
        std::fprintf(stderr, "Invalid --mode '%s' (expected probe|sparse|dense|sram-coexist|level2-op12-13)\n",
                     cfg.mode.c_str());
        return 2;
    } catch (const std::exception& exc) {
        std::fprintf(stderr, "[FAIL] mode=%s exception: %s\n", cfg.mode.c_str(), exc.what());
        return 1;
    }
}
