// Direct Gaudi2 MME/TPC descriptor emitters: DirectDynMmeSet and DirectPlan build/patch/prepare/run.
#include "direct_mme_internal.hpp"
#include "g2m/tpc_validate.hpp"

namespace g2m {

DirectDynMmeSet::DirectDynMmeSet(DirectRuntime& rt, uint32_t num_stages, uint32_t max_ecbs, size_t max_code_bytes)
    : impl_(std::make_unique<Impl>(rt, num_stages, max_ecbs, max_code_bytes)) {}
DirectDynMmeSet::~DirectDynMmeSet() = default;

void DirectDynMmeSet::reset_diff_state() {
    auto& d = *impl_;
    d.chain_tmpl[0] = d.chain_tmpl[1] = nullptr;
    d.chain_act[0] = d.chain_act[1] = 0;
    d.chain_sob[0] = d.chain_sob[1] = 0;
}

void DirectDynMmeSet::reset() {
    auto& d = *impl_;
    if (d.max_code_bytes > 0) d.rt.impl().ensure_pdma_dyn_buf(d.max_code_bytes);
    d.ecb_used = 0;
    d.code_used = 0;
    reset_diff_state();
    for (auto& st : d.stages) {
        st.active = false;
        st.has_wait = false;
        st.wait_target = 0;
        st.sig_credits = 0;
        st.ecbs.clear();
    }
}

DevMmeStageInfo DirectDynMmeSet::init_device_stage(uint32_t stage_idx, const MmeTemplate& tmpl,
                                                   uint64_t rw_code_dev, uint32_t k_cap,
                                                   bool has_wait, uint32_t wait_target, uint32_t fence_id,
                                                   uint32_t sig_sob_abs) {
    auto& d = *impl_;
    if (stage_idx >= d.stages.size()) throw std::out_of_range("direct_mme: init_device_stage stage_idx out of range");
    if ((rw_code_dev & 255ull) != 0ull) throw std::invalid_argument("direct_mme: rw_code_dev must be 256B aligned");
    if (k_cap == 0u || (k_cap & 3u) != 0u) throw std::invalid_argument("direct_mme: k_cap must be positive mult of 4");
    if (d.ecb_used >= d.max_ecbs) throw std::runtime_error("direct_mme: init_device_stage exceeds max_ecbs");
    // Fail-closed: the 64B RW-HBM patch slot only carries 4 absolute addresses, so
    // synthesized templates with per-descriptor relative byte offsets cannot be used here.
    for (const auto& desc : tmpl.descs) {
        if (desc.off_a || desc.off_b || desc.off_c0 || desc.off_c1) {
            throw std::invalid_argument(
                "direct_mme: init_device_stage does not support per-descriptor byte offsets "
                "(off_a/off_b/off_c0/off_c1 must be 0)");
        }
    }

    auto& st = d.stages[stage_idx];
    st.ecbs.clear();
    st.active = true;
    st.has_wait = has_wait;
    st.wait_target = has_wait ? wait_target : 0u;
    st.sig_credits = 2u;

    const uint64_t sob_addr64 = mmDCORE2_SYNC_MNGR_OBJS_BASE + uint64_t(sig_sob_abs) * 4ull;
    const uint32_t sob_addr32 = uint32_t(sob_addr64);

    auto& tp_ptr = d.rt.impl().tick_prof;
    int32_t tick_slot = -1;
    if (tp_ptr && tp_ptr->enabled) {
        d.tick_prof = tp_ptr;
        DirectRuntime::Impl::TickSlotMeta m{};
        m.plan_tag = d.prof_tag.empty() ? "dyn_dev_mme" : d.prof_tag;
        m.op_name = (tmpl.name.empty() ? "mme" : tmpl.name) + "_dev_s" + std::to_string(stage_idx);
        m.is_mme = true;
        m.is_dyn = true;
        m.stage_idx = stage_idx;
        m.active_engines = 2u;
        m.engine_mask = 3u;
        tick_slot = tp_ptr->alloc_static(m);
        if (tick_slot >= 0) d.dev_tick_slots.push_back(uint32_t(tick_slot));
    }

    std::vector<char> prog[2];
    uint32_t slot_byte_off[2] = {0u, 0u};
    for (uint32_t eng = 0; eng < 2; ++eng) {
        const auto& desc = Impl::find_desc(tmpl, 0u, eng);
        auto& raw = prog[eng];
        if (has_wait) {
            packet_fence fp{};
            fp.dec_val = 1;
            fp.target_val = 1;
            fp.id = fence_id;
            fp.opcode = PACKET_FENCE;
            fp.msg_barrier = 1;
            const size_t o = raw.size();
            raw.resize(o + 8);
            std::memcpy(raw.data() + o, &fp, 8);
        }
        std::array<uint32_t, 182> w = desc.words;
        w[80] &= ~(1u << 6);  // disable per-GEMM signalEn0; PACKET_MSG_LONG emits fixed +2 credits
        w[81] = sob_addr32;
        push_regs_bulk(raw, uint16_t(0xb008 + 4 * 8), w.data() + 8, 182 - 8, false, /*msg_barrier=*/true);
        if (tick_slot >= 0) {
            push_timestamp(raw, tp_ptr->start_addr(uint32_t(tick_slot), eng), /*eng_barrier=*/false, /*msg_barrier=*/false);
        }
        while ((raw.size() & 255u) != 0u) {
            packet_nop np{};
            np.opcode = PACKET_NOP;
            np.msg_barrier = (tick_slot < 0) ? 1u : 0u;
            const size_t o = raw.size();
            raw.resize(o + 8);
            std::memcpy(raw.data() + o, &np, 8);
        }
        slot_byte_off[eng] = uint32_t(raw.size());
        for (uint32_t k = 0; k < k_cap * 8u; ++k) {
            packet_nop np{};
            np.opcode = PACKET_NOP;
            np.msg_barrier = (tick_slot < 0) ? 1u : 0u;
            const size_t o = raw.size();
            raw.resize(o + 8);
            std::memcpy(raw.data() + o, &np, 8);
        }
        packet_msg_long ml{};
        ml.value = 0x80000001u;
        ml.opcode = PACKET_MSG_LONG;
        ml.eng_barrier = 1;
        ml.msg_barrier = (tick_slot < 0) ? 1u : 0u;
        ml.addr = sob_addr64;
        const size_t om = raw.size();
        raw.resize(om + 16);
        std::memcpy(raw.data() + om, &ml, 16);
        if (tick_slot >= 0) {
            push_timestamp(raw, tp_ptr->end_addr(uint32_t(tick_slot), eng), /*eng_barrier=*/false, /*msg_barrier=*/false);
        }
        push_finish(raw, /*eng_barrier=*/(tick_slot < 0), /*msg_barrier=*/(tick_slot < 0));
    }

    const uint32_t off0 = 0u;
    const uint32_t off1 = uint32_t((prog[0].size() + 255u) & ~size_t(255u));
    const size_t chunk_bytes = (size_t(off1) + prog[1].size() + 255u) & ~size_t(255u);
    std::vector<char> host_img(chunk_bytes, 0);
    std::memcpy(host_img.data() + off0, prog[0].data(), prog[0].size());
    std::memcpy(host_img.data() + off1, prog[1].data(), prog[1].size());
    d.rt.pdma_h2d_sync(host_img.data(), rw_code_dev, chunk_bytes);

    char* md = static_cast<char*>(d.meta_host) + size_t(d.ecb_used) * 512;
    auto* entries = reinterpret_cast<eng_arc_cmd_static_desc_v2_t*>(md + 260);
    entries[0].size = uint32_t(prog[0].size());
    entries[0].addr_offset = off0;
    entries[1].size = uint32_t(prog[1].size());
    entries[1].addr_offset = off1;

    PreparedEcb ecb{};
    ecb.meta_core_addr = d.meta_core + uint64_t(d.ecb_used) * 512ull;
    ecb.code_dev_addr = rw_code_dev;
    ecb.group = SCAL_MME_COMPUTE_GROUP;
    st.ecbs.push_back(std::move(ecb));
    ++d.ecb_used;

    DevMmeStageInfo out{};
    out.code_dev = rw_code_dev;
    out.off0_u32 = (off0 + slot_byte_off[0]) / 4u;
    out.off1_u32 = (off1 + slot_byte_off[1]) / 4u;
    out.total_u32 = uint32_t(chunk_bytes / 4u);
    out.total_bytes = uint32_t(chunk_bytes);
    return out;
}

uint32_t DirectDynMmeSet::set_stage(uint32_t stage_idx, std::span<const DirectMmeJob> jobs,
                                    bool has_wait, uint32_t wait_target, uint32_t fence_id, uint32_t sig_sob_abs,
                                    bool continue_diff) {
    auto& d = *impl_;
    if (stage_idx >= d.stages.size()) throw std::out_of_range("direct_mme: dyn stage index out of range");
    auto& st = d.stages[stage_idx];
    st.ecbs.clear();
    st.sig_credits = 0;
    if (jobs.empty()) {
        st.active = false;
        st.has_wait = false;
        st.wait_target = 0;
        return 0;
    }
    st.active = true;
    st.has_wait = has_wait;
    st.wait_target = wait_target;

    const bool diff_on = d.rt.impl().opt.mme_diff;
    auto& s = d.rt.impl();
    char* const pdma_base = static_cast<char*>(s.pdma_dyn_host) + DirectRuntime::Impl::kPdmaTxOff;
    const uint32_t sob_addr = uint32_t(mmDCORE2_SYNC_MNGR_OBJS_BASE + sig_sob_abs * 4);

    packet_wreg_bulk addr_hdr{};
    addr_hdr.size64 = 4;
    addr_hdr.opcode = PACKET_WREG_BULK;
    addr_hdr.msg_barrier = 1;
    addr_hdr.reg_offset = 0xb008;
    packet_wreg32 sob_pkt{};
    sob_pkt.opcode = PACKET_WREG_32;
    sob_pkt.msg_barrier = 1;
    sob_pkt.reg_offset = 0xb14c;  // syncObject.addrLow = 0xb008 + 4 * ((0x14c - 8) / 4)
    sob_pkt.value = sob_addr;
    packet_wreg32 exec_pkt{};
    exec_pkt.opcode = PACKET_WREG_32;
    exec_pkt.msg_barrier = 1;
    exec_pkt.reg_offset = 0xb004;
    exec_pkt.value = 0x3ff;
    packet_fence fence_pkt{};
    fence_pkt.opcode = PACKET_FENCE;
    fence_pkt.msg_barrier = 1;
    fence_pkt.id = fence_id;
    fence_pkt.target_val = 1;
    fence_pkt.dec_val = 1;
    packet_nop fin_pkt{};
    fin_pkt.opcode = PACKET_NOP;
    fin_pkt.msg_barrier = 1;
    fin_pkt.swtc = 1;

    size_t sz[2] = {0, 0};
    bool fence_added[2] = {false, false};
    bool tick_start_emitted[2] = {false, false};
    auto& tp_ptr = s.tick_prof;
    int32_t dyn_tick_slot = -1;
    if (tp_ptr && tp_ptr->enabled) {
        DirectRuntime::Impl::TickSlotMeta m{};
        m.plan_tag = d.prof_tag.empty() ? "dyn_mme_set" : d.prof_tag;
        const std::string tname = (jobs[0].tmpl && !jobs[0].tmpl->name.empty()) ? jobs[0].tmpl->name : "mme";
        m.op_name = tname + "_s" + std::to_string(stage_idx) + "_n" + std::to_string(jobs.size());
        m.is_mme = true;
        m.is_dyn = true;
        m.stage_idx = stage_idx;
        m.active_engines = 2u;
        m.engine_mask = 3u;
        dyn_tick_slot = tp_ptr->alloc_dyn(m);
    }
    if (dyn_tick_slot >= 0) {
        addr_hdr.msg_barrier = 0;
        sob_pkt.msg_barrier = 0;
        exec_pkt.msg_barrier = 0;
        fence_pkt.msg_barrier = 0;
        fin_pkt.msg_barrier = 0;
    }
    const size_t chunk_lim = (dyn_tick_slot >= 0) ? 7240u : 7300u;
    const MmeTemplate* last_tmpl[2] = {continue_diff ? d.chain_tmpl[0] : nullptr,
                                       continue_diff ? d.chain_tmpl[1] : nullptr};
    uint8_t last_act[2] = {continue_diff ? d.chain_act[0] : uint8_t(0),
                           continue_diff ? d.chain_act[1] : uint8_t(0)};
    uint32_t last_sob[2] = {continue_diff ? d.chain_sob[0] : 0u,
                            continue_diff ? d.chain_sob[1] : 0u};

    auto flush_chunk = [&] {
        if (!sz[0] && !sz[1]) return;
        std::memcpy(d.prog_buf[0] + sz[0], &fin_pkt, 8); sz[0] += 8;
        std::memcpy(d.prog_buf[1] + sz[1], &fin_pkt, 8); sz[1] += 8;
        const uint32_t off0 = 0;
        const uint32_t off1 = uint32_t((sz[0] + 63) & ~size_t(63));
        const size_t chunk_bytes = (size_t(off1) + sz[1] + 255) & ~size_t(255);
        if (d.ecb_used >= d.max_ecbs || d.code_used + chunk_bytes > d.max_code_bytes)
            throw std::runtime_error("direct_mme: DirectDynMmeSet capacity exceeded");
        char* dst = pdma_base + d.code_used;
        std::memcpy(dst + off0, d.prog_buf[0], sz[0]);
        if (off1 > sz[0]) std::memset(dst + sz[0], 0, off1 - sz[0]);
        std::memcpy(dst + off1, d.prog_buf[1], sz[1]);
        if (chunk_bytes > off1 + sz[1]) std::memset(dst + off1 + sz[1], 0, chunk_bytes - (off1 + sz[1]));

        char* md = static_cast<char*>(d.meta_host) + size_t(d.ecb_used) * 512;
        auto* entries = reinterpret_cast<eng_arc_cmd_static_desc_v2_t*>(md + 260);
        entries[0].size = uint32_t(sz[0]);
        entries[0].addr_offset = off0;
        entries[1].size = uint32_t(sz[1]);
        entries[1].addr_offset = off1;

        PreparedEcb ecb{};
        ecb.meta_core_addr = d.meta_core + uint64_t(d.ecb_used) * 512ull;
        ecb.code_dev_addr = d.code_dev + d.code_used;
        ecb.group = SCAL_MME_COMPUTE_GROUP;
        st.ecbs.push_back(std::move(ecb));

        ++d.ecb_used;
        d.code_used += chunk_bytes;
        sz[0] = sz[1] = 0;
        if (!continue_diff) {
            last_tmpl[0] = last_tmpl[1] = nullptr;
            last_sob[0] = last_sob[1] = 0;
        }
    };

    for (const auto& job : jobs) {
        validate_mme_addr_128b(job.a,  "A",  "DirectDynMmeSet::set_stage");
        validate_mme_addr_128b(job.b,  "B",  "DirectDynMmeSet::set_stage");
        validate_mme_addr_128b(job.c0, "C0", "DirectDynMmeSet::set_stage");
        validate_mme_addr_128b(job.c1, "C1", "DirectDynMmeSet::set_stage");
        const auto& tmpl = *job.tmpl;
        st.sig_credits += tmpl.signal_count;
        for (const auto& desc : tmpl.descs) {
            const uint64_t a_eff = job.a + desc.off_a;
            const uint64_t b_eff = job.b + desc.off_b;
            const uint64_t c0_eff = job.c0 + desc.off_c0;
            const uint64_t c1_eff = job.c1 + desc.off_c1;
            validate_mme_addr_128b(a_eff,  "A",  "DirectDynMmeSet::set_stage");
            validate_mme_addr_128b(b_eff,  "B",  "DirectDynMmeSet::set_stage");
            validate_mme_addr_128b(c0_eff, "C0", "DirectDynMmeSet::set_stage");
            validate_mme_addr_128b(c1_eff, "C1", "DirectDynMmeSet::set_stage");
            const uint64_t addr4[4] = {c1_eff, c0_eff, a_eff, b_eff};
            const uint32_t e = desc.engine;
            if (e == 0 && (sz[0] > chunk_lim || sz[1] > chunk_lim)) flush_chunk();
            char* dst = d.prog_buf[e] + sz[e];
            if (has_wait && !fence_added[e]) {
                std::memcpy(dst, &fence_pkt, 8);
                dst += 8;
                fence_added[e] = true;
            }
            if (dyn_tick_slot >= 0 && !tick_start_emitted[e]) {
                packet_msg_long ts{};
                ts.opcode = PACKET_MSG_LONG;
                ts.op = 1u;
                ts.weakly_ordered = 1u;
                ts.msg_barrier = 0u;
                ts.addr = tp_ptr->start_addr(uint32_t(dyn_tick_slot), e);
                std::memcpy(dst, &ts, 16);
                dst += 16;
                tick_start_emitted[e] = true;
            }
            std::memcpy(dst, &addr_hdr, 8);
            std::memcpy(dst + 8, addr4, 32);
            dst += 40;
            const uint8_t da = uint8_t(desc.act);
            bool wrote_sob = false;
            if (!(diff_on && last_tmpl[e] == job.tmpl && last_act[e] == da)) {
                const auto& blob = d.get_diff(last_tmpl[e], last_act[e], job.tmpl, da, uint8_t(e), diff_on);
                const size_t bn = blob.raw.size();
                if (bn) {
                    std::memcpy(dst, blob.raw.data(), bn);
                    if (blob.sob_byte_off >= 0) {
                        std::memcpy(dst + blob.sob_byte_off, &sob_addr, 4);
                        last_sob[e] = sob_addr;
                        wrote_sob = true;
                    }
                    dst += bn;
                }
                last_tmpl[e] = job.tmpl;
                last_act[e] = da;
            }
            if (!wrote_sob && sob_addr != last_sob[e]) {
                std::memcpy(dst, &sob_pkt, 8);
                dst += 8;
                last_sob[e] = sob_addr;
            }
            std::memcpy(dst, &exec_pkt, 8);
            dst += 8;
            sz[e] = size_t(dst - d.prog_buf[e]);
        }
    }
    if (dyn_tick_slot >= 0) {
        const uint32_t emask = (tick_start_emitted[0] ? 1u : 0u) | (tick_start_emitted[1] ? 2u : 0u);
        const size_t dm_idx = size_t(uint32_t(dyn_tick_slot) - tp_ptr->dyn_base);
        if (dm_idx < tp_ptr->dyn_meta.size()) {
            tp_ptr->dyn_meta[dm_idx].engine_mask = emask;
            tp_ptr->dyn_meta[dm_idx].active_engines = (tick_start_emitted[0] ? 1u : 0u) + (tick_start_emitted[1] ? 1u : 0u);
        }
        for (uint32_t e = 0; e < 2; ++e) {
            if (tick_start_emitted[e] && sz[e] + 24 <= sizeof(d.prog_buf[e])) {
                packet_msg_long te{};
                te.opcode = PACKET_MSG_LONG;
                te.op = 1u;
                te.weakly_ordered = 1u;
                te.eng_barrier = 1u;
                te.msg_barrier = 0u;
                te.addr = tp_ptr->end_addr(uint32_t(dyn_tick_slot), e);
                std::memcpy(d.prog_buf[e] + sz[e], &te, 16);
                sz[e] += 16;
            }
        }
    }
    flush_chunk();
    if (continue_diff) {
        d.chain_tmpl[0] = last_tmpl[0];
        d.chain_tmpl[1] = last_tmpl[1];
        d.chain_act[0] = last_act[0];
        d.chain_act[1] = last_act[1];
        d.chain_sob[0] = last_sob[0];
        d.chain_sob[1] = last_sob[1];
    }
    return st.sig_credits;
}

void DirectDynMmeSet::upload() {
    auto& d = *impl_;
    if (!d.code_used) return;
    auto& s = d.rt.impl();
    s.ensure_ring_room(128u, "dyn_mme_upload_ring");
    s.begin();
    s.emit_pdma_1(SCAL_PDMA_TX_DATA_GROUP, PDMA_DIR_HOST2DEV,
                  s.pdma_dyn_dev + DirectRuntime::Impl::kPdmaTxOff, d.code_dev, uint32_t(d.code_used), s.host_sob);
    s.submit();
    s.wait_fence_own(1, DirectRuntime::Impl::kDefaultWaitTimeoutUs, "dyn_mme_upload");
}

bool DirectDynMmeSet::get_upload_xfer(uint64_t& src_dev_va, uint64_t& dst_dev_va, uint32_t& bytes) const {
    const auto& d = *impl_;
    if (!d.code_used) return false;
    const auto& s = d.rt.impl();
    src_dev_va = s.pdma_dyn_dev + DirectRuntime::Impl::kPdmaTxOff;
    dst_dev_va = d.code_dev;
    bytes = uint32_t(d.code_used);
    return true;
}

uint32_t DirectDynMmeSet::stage_credits(uint32_t stage_idx) const { return impl_->stages.at(stage_idx).sig_credits; }
size_t DirectDynMmeSet::last_code_bytes() const { return impl_->code_used; }
uint32_t DirectDynMmeSet::last_ecb_count() const { return impl_->ecb_used; }
uint64_t DirectDynMmeSet::code_dev_addr() const { return impl_->code_dev; }
void DirectDynMmeSet::set_prof_tag(const std::string& tag) {
    impl_->prof_tag = tag;
    if (impl_->tick_prof) {
        for (uint32_t sl : impl_->dev_tick_slots) {
            if (sl < impl_->tick_prof->static_meta.size()) impl_->tick_prof->static_meta[sl].plan_tag = tag;
        }
    }
}


DirectPlan::DirectPlan(DirectRuntime& rt, uint32_t init_mon) : impl_(std::make_unique<Impl>(rt, init_mon)) {}
DirectPlan::~DirectPlan() = default;

void DirectPlan::set_lane(uint32_t lane) {
    auto& p = *impl_;
    if (!p.stages.empty() || lane > 2) throw std::logic_error("direct_mme: set_lane before first stage (0..2)");
    p.lane = lane;
    p.tpc_merge_stage = -1;
    p.mme_merge_stage = -1;
    p.mme_merge_last_tick_stage = -1;
    if (lane == 1) {
        p.sob_off = 0; p.next_mme_mon = 0; p.mme_mon_end = 56; p.next_tpc_mon = Impl::kMmeMonLimit; p.tpc_mon_end = 752;
    } else if (lane == 2) {
        p.sob_off = 64; p.next_mme_mon = 56; p.mme_mon_end = 112; p.next_tpc_mon = 752; p.tpc_mon_end = 1392;
        p.fence_id = 2;
    }
}

size_t DirectPlan::stage_count() const { return impl_->stages.size(); }
void DirectPlan::set_mme_chunk_limit(uint32_t n) {
    if (n < 1 || n > 9) throw std::invalid_argument("direct_mme: MME chunk limit 1..9");
    impl_->mme_chunk_limit = n;
}
void DirectPlan::end_mme_stage() {
    impl_->mme_stage_break = true;
    impl_->mme_merge_stage = -1;
    impl_->mme_merge_last_tick_stage = -1;
}
void DirectPlan::set_tpc_merge(bool enable) {
    auto& p = *impl_;
    if (p.prepared) throw std::logic_error("direct_mme: set_tpc_merge after prepare()");
    p.tpc_merge = enable;
    if (!enable) p.tpc_merge_stage = -1;
}
void DirectPlan::set_tpc_lean(bool enable) {
    auto& p = *impl_;
    if (p.prepared) throw std::logic_error("direct_mme: set_tpc_lean after prepare()");
    p.tpc_lean = enable;
}
void DirectPlan::use_comm_tpc_lane() {
    auto& p = *impl_;
    if (p.prepared) throw std::logic_error("direct_mme: use_comm_tpc_lane after prepare()");
    p.recipe_base_idx = 5u;
}
void DirectPlan::set_mme_merge(bool enable) {
    auto& p = *impl_;
    if (p.prepared) throw std::logic_error("direct_mme: set_mme_merge after prepare()");
    p.mme_merge = enable;
    if (!enable) {
        p.mme_merge_stage = -1;
        p.mme_merge_last_tick_stage = -1;
    }
}
void DirectPlan::set_opt_id(int id) {
    if (id < -1 || id >= 64) throw std::invalid_argument("direct_mme: opt_id must be -1 or 0..63");
    if (impl_->next_opt_id != id) impl_->mme_stage_break = true;
    if (id >= 0) {
        impl_->tpc_merge_stage = -1;
        impl_->mme_merge_stage = -1;
        impl_->mme_merge_last_tick_stage = -1;
    }
    impl_->next_opt_id = id;
}
void DirectPlan::set_opt_mask(uint64_t mask) { impl_->opt_mask = mask; }
void DirectPlan::set_next_dyn_wait(int slot) {
    if (slot < -1 || slot >= 64) throw std::invalid_argument("direct_mme: dyn_wait slot must be -1 or 0..63");
    impl_->next_dyn_wait = slot;
}
void DirectPlan::set_dyn_wait(int slot, uint32_t target) {
    if (slot < 0 || slot >= 64) throw std::invalid_argument("direct_mme: dyn_wait slot out of range");
    impl_->dyn_wait_targets[size_t(slot)] = target;
}
void DirectPlan::set_dyn_host_credits(uint32_t credits) { impl_->dyn_host_credits = credits; }
void DirectPlan::set_prof_tag(const std::string& tag) {
    auto& p = *impl_;
    p.prof_tag = tag;
    if (p.tick_prof) {
        for (uint32_t sl : p.owned_tick_slots) {
            if (sl < p.tick_prof->static_meta.size()) p.tick_prof->static_meta[sl].plan_tag = tag;
        }
    }
}
void DirectPlan::rebind_tick_slots(const std::string& new_plan_tag) {
    auto& p = *impl_;
    auto& tp = p.rt.impl().tick_prof;
    if (!tp || !tp->enabled || !p.prepared) return;
    bool did_rebind = false;
    for (size_t si = 0; si < p.stages.size(); ++si) {
        auto& st = p.stages[si];
        if (st.tick_slot < 0 || st.tick_locs.empty()) continue;
        if (st.opt_id >= 0 && !((p.opt_mask >> uint32_t(st.opt_id)) & 1ull)) continue;
        DirectRuntime::Impl::TickSlotMeta m = tp->static_meta[size_t(st.tick_slot)];
        m.plan_tag = new_plan_tag;
        m.is_dyn = true;
        m.alive = true;
        const int32_t dslot = tp->alloc_dyn(m);
        // On overflow (dslot < 0), redirect writes to dedicated sink_slot so we NEVER
        // overwrite a prior layer's live dynamic slot!
        const uint32_t target_slot = (dslot >= 0) ? uint32_t(dslot) : tp->sink_slot;
        for (const auto& loc : st.tick_locs) {
            if (loc.stage >= p.stages.size()) continue;
            auto& target_st = p.stages[loc.stage];
            if (loc.chunk >= target_st.ecbs.size() || loc.engine >= target_st.ecbs[loc.chunk].engine_offsets.size()) continue;
            auto& ecb = target_st.ecbs[loc.chunk];
            const uint64_t addr = loc.is_end ? tp->end_addr(target_slot, loc.engine)
                                             : tp->start_addr(target_slot, loc.engine);
            const size_t base_off = size_t(ecb.engine_offsets[loc.engine]);
            std::memcpy(ecb.shadow.data() + base_off + loc.off, &addr, sizeof(addr));
            if (!ecb.dirty) {
                ecb.dirty = true;
                p.dirty_ecbs.push_back(&ecb);
            }
        }
        p.any_dirty = true;
        did_rebind = true;
    }
    if (did_rebind) {
        p.tick_prof = tp;
        auto* raw_p = &p;
        std::lock_guard<std::mutex> lk(tp->mu);
        tp->rebound_restorers[raw_p] = [raw_p]() { raw_p->restore_static_tick_slots(); };
    }
}

void DirectPlan::add_dyn_mme(const DirectDynMmeSet* dyn_set, uint32_t dyn_stage_idx, int wait_sob, int sig_sob,
                             int override_fence) {
    auto& p = *impl_;
    if (p.prepared) throw std::logic_error("direct_mme: plan already prepared");
    if (!dyn_set || dyn_stage_idx >= dyn_set->impl().stages.size())
        throw std::invalid_argument("direct_mme: bad dyn_set/stage_idx");
    if (sig_sob < 0) throw std::logic_error("direct_mme: dynamic MME stage must signal a private SOB");
    if (override_fence >= 0 && override_fence != 2 && override_fence != 3)
        throw std::invalid_argument("direct_mme: override_fence must be 2 or 3");
    p.max_sob_used = std::max(p.max_sob_used, uint32_t(sig_sob) + 1);
    if (wait_sob >= 0) p.max_sob_used = std::max(p.max_sob_used, uint32_t(wait_sob) + 1);
    Impl::Stage st;
    st.group = SCAL_MME_COMPUTE_GROUP;
    st.wait_sob = wait_sob;
    st.fence_id = (override_fence >= 0) ? uint32_t(override_fence) : p.fence_id;
    st.dyn_set = dyn_set;
    st.dyn_stage_idx = dyn_stage_idx;
    st.sig_sob_rel = sig_sob;
    st.sig_events.push_back({sig_sob, 0u});
    st.engine_mask = 3u;
    if (wait_sob >= 0) {
        st.mon_first = p.alloc_mme_mon(st.fence_id);
    }
    p.stages.push_back(std::move(st));
    p.mme_stage_break = true;
    p.mme_merge_stage = -1;
    p.mme_merge_last_tick_stage = -1;
}

void DirectPlan::add_mme(const MmeTemplate& tmpl, uint64_t a, uint64_t b, uint64_t c0, uint64_t c1,
                         int wait_sob, uint32_t wait_target, int sig_sob, std::array<int, 4> patch_tags,
                         int override_fence) {
    auto& p = *impl_;
    if (p.prepared) throw std::logic_error("direct_mme: plan already prepared");
    validate_mme_addr_128b(a,  "A",  "DirectPlan::add_mme");
    validate_mme_addr_128b(b,  "B",  "DirectPlan::add_mme");
    validate_mme_addr_128b(c0, "C0", "DirectPlan::add_mme");
    validate_mme_addr_128b(c1, "C1", "DirectPlan::add_mme");
    // Optional MME stages with wait_sob are valid under suffix-skipped prefix masks (producer always active when consumer is active).
    const uint32_t st_fence = override_fence >= 0 ? uint32_t(override_fence) : p.fence_id;
    const uint32_t done_sob = p.rt.impl().chain_enabled ? p.rt.impl().chain_sob : p.rt.host_sob();
    const uint32_t sob_idx = (sig_sob == -2)
                                 ? p.rt.impl().gather_sob
                                 : (sig_sob < 0 ? done_sob : (p.rt.sob_base() + p.sob_off + uint32_t(sig_sob)));
    if (sig_sob == -1) p.host_credits += tmpl.signal_count;
    else if (sig_sob >= 0) p.max_sob_used = std::max(p.max_sob_used, uint32_t(sig_sob) + 1);
    if (wait_sob >= 0) p.max_sob_used = std::max(p.max_sob_used, uint32_t(wait_sob) + 1);

    auto& tp_ptr = p.rt.impl().tick_prof;
    const std::string tname = tmpl.name.empty() ? "mme" : tmpl.name;

    // mme_merge: append MME descriptors onto the active merge target's ECB chunks
    // (preserving causal fence safety, per-descriptor off_a/b/c0/c1, patch_tags, and 50 MHz ticks).
    const bool can_mme_merge =
        p.mme_merge && p.mme_merge_stage >= 0 && p.next_opt_id < 0 && p.lane == 0 && !p.mme_stage_break &&
        p.stages[size_t(p.mme_merge_stage)].group == SCAL_MME_COMPUTE_GROUP &&
        p.stages[size_t(p.mme_merge_stage)].dyn_set == nullptr &&
        !p.stages[size_t(p.mme_merge_stage)].cur.empty() &&
        (p.stages[size_t(p.mme_merge_stage)].engine_mask == tmpl.engine_mask ||
         (wait_sob < 0 &&
          ((p.stages[size_t(p.mme_merge_stage)].engine_mask & tmpl.engine_mask) == tmpl.engine_mask))) &&
        is_merge_causal_safe(p, p.mme_merge_stage, SCAL_MME_COMPUTE_GROUP, wait_sob, st_fence);
    if (can_mme_merge) {
        p.mme_stage_break = false;
        const uint32_t tstage = uint32_t(p.mme_merge_stage);
        const bool mme_mb = !(tp_ptr && tp_ptr->enabled);
        size_t owner_stage = size_t(tstage);
        const bool has_intervening = (p.stages.size() - 1u > owner_stage);

        if (wait_sob >= 0) {
            if (tp_ptr && tp_ptr->enabled && p.mme_merge_last_tick_stage >= 0 &&
                size_t(p.mme_merge_last_tick_stage) < p.stages.size() &&
                is_sob_reachable_from_stage(p, size_t(p.mme_merge_last_tick_stage), wait_sob)) {
                auto& prev_ts = p.stages[size_t(p.mme_merge_last_tick_stage)];
                auto& tg_cur = p.stages[owner_stage];
                for (uint32_t e = 0; e < 2; ++e) {
                    if (prev_ts.tick_start_emitted[e]) {
                        prev_ts.tick_locs.push_back({tstage, uint32_t(tg_cur.chunks.size()), e,
                                                     uint32_t(tg_cur.cur[e].size() + offsetof(packet_msg_long, addr)), true});
                        push_timestamp(tg_cur.cur[e], tp_ptr->end_addr(uint32_t(prev_ts.tick_slot), e),
                                       /*eng_barrier=*/true, /*msg_barrier=*/false);
                        prev_ts.tick_start_emitted[e] = false;
                    }
                }
            }
            Impl::Stage ph;
            ph.group = SCAL_MME_COMPUTE_GROUP;
            ph.opt_id = -1;
            ph.sig_sob_rel = sig_sob;
            ph.sig_credits = tmpl.signal_count;
            ph.sig_events.push_back({sig_sob, tmpl.signal_count});
            ph.wait_sob = wait_sob;
            ph.wait_target = wait_target;
            ph.fence_id = st_fence;
            ph.engine_mask = tmpl.engine_mask;
            ph.mon_first = p.alloc_mme_mon(st_fence);
            if (tp_ptr && tp_ptr->enabled) {
                p.tick_prof = tp_ptr;
                DirectRuntime::Impl::TickSlotMeta m{};
                m.plan_tag = p.prof_tag;
                m.op_name = tname;
                m.is_mme = true;
                m.stage_idx = uint32_t(p.stages.size());
                m.engine_mask = tmpl.engine_mask;
                m.active_engines = ((tmpl.engine_mask & 1u) ? 1u : 0u) + ((tmpl.engine_mask & 2u) ? 1u : 0u);
                ph.tick_slot = tp_ptr->alloc_static(m);
                ph.tick_op_name = tname;
                if (ph.tick_slot >= 0) p.owned_tick_slots.push_back(uint32_t(ph.tick_slot));
            }
            owner_stage = p.stages.size();
            p.stages.push_back(std::move(ph));
        } else if (has_intervening) {
            // Preserve exact DAG ordering in audit_sync_stages() when a TPC stage sits between tg and this wait-free MME.
            Impl::Stage ph;
            ph.group = SCAL_MME_COMPUTE_GROUP;
            ph.opt_id = -1;
            ph.sig_sob_rel = sig_sob;
            ph.sig_credits = tmpl.signal_count;
            ph.sig_events.push_back({sig_sob, tmpl.signal_count});
            ph.engine_mask = tmpl.engine_mask;
            owner_stage = p.stages.size();
            p.stages.push_back(std::move(ph));
        } else {
            auto& tg0 = p.stages[owner_stage];
            tg0.sig_credits += tmpl.signal_count;
            tg0.sig_events.push_back({sig_sob, tmpl.signal_count});
            if (tg0.tick_slot >= 0 && tg0.tick_op_name.size() < 96u) {
                tg0.tick_op_name += "+" + tname;
            }
        }

        auto& tg = p.stages[tstage];
        auto& owner = p.stages[owner_stage];
        bool fenced[2] = {false, false};
        for (const auto& d : tmpl.descs) {
            if (d.engine > 1) throw std::runtime_error("direct_mme: invalid MME engine index");
            if (tg.cnt[d.engine] >= p.mme_chunk_limit) tg.flush_mme_chunk(mme_mb);
            if (wait_sob >= 0 && !fenced[d.engine]) {
                push_fence(tg.cur[d.engine], st_fence, mme_mb);
                tg.last[d.engine].clear();
                fenced[d.engine] = true;
            }
            if (wait_sob >= 0 && owner.tick_slot >= 0 && !owner.tick_start_emitted[d.engine]) {
                owner.tick_locs.push_back({tstage, uint32_t(tg.chunks.size()), d.engine,
                                           uint32_t(tg.cur[d.engine].size() + offsetof(packet_msg_long, addr)), false});
                push_timestamp(tg.cur[d.engine], tp_ptr->start_addr(uint32_t(owner.tick_slot), d.engine), false, false);
                owner.tick_start_emitted[d.engine] = true;
            }
            const uint32_t chunk_idx = uint32_t(tg.chunks.size());
            const size_t scan_from = tg.cur[d.engine].size();
            const uint64_t a_eff = a + d.off_a;
            const uint64_t b_eff = b + d.off_b;
            const uint64_t c0_eff = c0 + d.off_c0;
            const uint64_t c1_eff = c1 + d.off_c1;
            validate_mme_addr_128b(a_eff,  "A",  "DirectPlan::add_mme");
            validate_mme_addr_128b(b_eff,  "B",  "DirectPlan::add_mme");
            validate_mme_addr_128b(c0_eff, "C0", "DirectPlan::add_mme");
            validate_mme_addr_128b(c1_eff, "C1", "DirectPlan::add_mme");
            auto w = d.words;
            auto set = [&](uint32_t off, uint32_t val) { w[(off - 8) / 4] = val; };
            set(0x08, uint32_t(c1_eff)); set(0x0c, uint32_t(c1_eff >> 32));
            set(0x10, uint32_t(c0_eff)); set(0x14, uint32_t(c0_eff >> 32));
            set(0x18, uint32_t(a_eff));  set(0x1c, uint32_t(a_eff >> 32));
            set(0x20, uint32_t(b_eff));  set(0x24, uint32_t(b_eff >> 32));
            set(0x14c, uint32_t(mmDCORE2_SYNC_MNGR_OBJS_BASE + sob_idx * 4));
            const bool diff_on = p.rt.impl().opt.mme_diff;
            auto& lastw = tg.last[d.engine];
            if (!diff_on || lastw.size() != w.size()) {
                push_regs_bulk(tg.cur[d.engine], 0xb008, w.data(), 182, false, mme_mb);
            } else {
                constexpr uint32_t kAddrWords = 8, kSobWord = (0x14c - 8) / 4;
                push_regs_bulk(tg.cur[d.engine], 0xb008, w.data(), kAddrWords, false, mme_mb);
                auto need = [&](uint32_t i) { return w[i] != lastw[i] || i == kSobWord; };
                for (uint32_t i = kAddrWords; i < 182;) {
                    if (!need(i)) { ++i; continue; }
                    uint32_t j = i + 1;
                    for (uint32_t k = j; k < 182 && k < j + 2; ++k)
                        if (need(k)) { j = k + 1; k = j - 1; }
                    push_regs_bulk(tg.cur[d.engine], uint16_t(0xb008 + 4 * i), w.data() + i, j - i, false, mme_mb);
                    i = j;
                }
            }
            lastw.assign(w.begin(), w.end());
            auto rec_mme = [&](int tag, uint32_t reg_lo, uint64_t init_a, uint64_t addend) {
                if (tag < 0) return;
                const int64_t lo = find_reg_payload(tg.cur[d.engine], scan_from, reg_lo);
                const int64_t hi = find_reg_payload(tg.cur[d.engine], scan_from, reg_lo + 4);
                if (lo < 0 || hi < 0) throw std::runtime_error("direct_mme: MME patch reg not found");
                p.patches[tag].push_back({tstage, chunk_idx, d.engine, uint32_t(lo), uint32_t(hi), init_a, addend});
            };
            rec_mme(patch_tags[0], 0xb018, a_eff, d.off_a);
            rec_mme(patch_tags[1], 0xb020, b_eff, d.off_b);
            rec_mme(patch_tags[2], 0xb010, c0_eff, d.off_c0);
            rec_mme(patch_tags[3], 0xb008, c1_eff, d.off_c1);
            push_reg(tg.cur[d.engine], 0xb004, 0x3ff, false, mme_mb);
            ++tg.cnt[d.engine];
        }
        if (wait_sob >= 0 && owner.tick_slot >= 0) {
            p.mme_merge_last_tick_stage = int32_t(owner_stage);
        }
        return;
    }

    const bool append_prev = (!p.mme_stage_break && wait_sob < 0 && !p.stages.empty() &&
                              p.stages.back().group == SCAL_MME_COMPUTE_GROUP &&
                              p.stages.back().dyn_set == nullptr &&
                              !p.stages.back().cur.empty() &&
                              ((p.stages.back().engine_mask & tmpl.engine_mask) == tmpl.engine_mask) &&
                              p.stages.back().opt_id == p.next_opt_id &&
                              (p.next_opt_id < 0 || p.stages.back().sig_sob_rel == sig_sob));
    p.mme_stage_break = false;
    if (!append_prev) {
        Impl::Stage st;
        st.group = SCAL_MME_COMPUTE_GROUP;
        st.cur.assign(2, {});
        st.opt_id = p.next_opt_id;
        st.sig_sob_rel = sig_sob;
        st.wait_sob = wait_sob;
        st.wait_target = wait_target;
        st.fence_id = st_fence;
        st.engine_mask = tmpl.engine_mask;
        if (wait_sob >= 0) {
            st.mon_first = p.alloc_mme_mon(st_fence);
        }
        p.stages.push_back(std::move(st));
        if (p.mme_merge && p.next_opt_id < 0 && p.lane == 0) {
            p.mme_merge_stage = int(p.stages.size() - 1);
            p.mme_merge_last_tick_stage = -1;
        }
    }
    const uint32_t stage_idx = uint32_t(p.stages.size() - 1);
    auto& st = p.stages.back();
    st.sig_credits += tmpl.signal_count;
    st.sig_events.push_back({sig_sob, tmpl.signal_count});

    if (tp_ptr && tp_ptr->enabled) {
        if (!append_prev) {
            p.tick_prof = tp_ptr;
            DirectRuntime::Impl::TickSlotMeta m{};
            m.plan_tag = p.prof_tag;
            m.op_name = tname;
            m.is_mme = true;
            m.stage_idx = stage_idx;
            m.engine_mask = tmpl.engine_mask;
            m.active_engines = ((tmpl.engine_mask & 1u) ? 1u : 0u) + ((tmpl.engine_mask & 2u) ? 1u : 0u);
            st.tick_slot = tp_ptr->alloc_static(m);
            st.tick_op_name = tname;
            if (st.tick_slot >= 0) {
                p.owned_tick_slots.push_back(uint32_t(st.tick_slot));
                if (p.mme_merge && p.mme_merge_stage == int(stage_idx)) {
                    p.mme_merge_last_tick_stage = int32_t(stage_idx);
                }
            }
        } else if (st.tick_slot >= 0 && st.tick_op_name.size() < 96u) {
            st.tick_op_name += "+" + tname;
        }
    }

    const bool mme_mb = (st.tick_slot < 0) && !(p.mme_merge && tp_ptr && tp_ptr->enabled);
    for (const auto& d : tmpl.descs) {
        if (d.engine > 1) throw std::runtime_error("direct_mme: invalid MME engine index");
        if (st.cnt[d.engine] >= p.mme_chunk_limit) st.flush_mme_chunk(mme_mb);
        if (st.wait_sob >= 0 && !st.fence_added[d.engine]) {
            push_fence(st.cur[d.engine], st.fence_id, mme_mb);
            st.fence_added[d.engine] = true;
        }
        if (st.tick_slot >= 0 && !st.tick_start_emitted[d.engine]) {
            st.tick_locs.push_back({stage_idx, uint32_t(st.chunks.size()), d.engine,
                                    uint32_t(st.cur[d.engine].size() + offsetof(packet_msg_long, addr)), false});
            push_timestamp(st.cur[d.engine], tp_ptr->start_addr(uint32_t(st.tick_slot), d.engine), false, false);
            st.tick_start_emitted[d.engine] = true;
        }
        const uint32_t chunk_idx = uint32_t(st.chunks.size());
        const size_t scan_from = st.cur[d.engine].size();
        const uint64_t a_eff = a + d.off_a;
        const uint64_t b_eff = b + d.off_b;
        const uint64_t c0_eff = c0 + d.off_c0;
        const uint64_t c1_eff = c1 + d.off_c1;
        validate_mme_addr_128b(a_eff,  "A",  "DirectPlan::add_mme");
        validate_mme_addr_128b(b_eff,  "B",  "DirectPlan::add_mme");
        validate_mme_addr_128b(c0_eff, "C0", "DirectPlan::add_mme");
        validate_mme_addr_128b(c1_eff, "C1", "DirectPlan::add_mme");
        auto w = d.words;
        auto set = [&](uint32_t off, uint32_t val) { w[(off - 8) / 4] = val; };
        set(0x08, uint32_t(c1_eff)); set(0x0c, uint32_t(c1_eff >> 32));
        set(0x10, uint32_t(c0_eff)); set(0x14, uint32_t(c0_eff >> 32));
        set(0x18, uint32_t(a_eff));  set(0x1c, uint32_t(a_eff >> 32));
        set(0x20, uint32_t(b_eff));  set(0x24, uint32_t(b_eff >> 32));
        set(0x14c, uint32_t(mmDCORE2_SYNC_MNGR_OBJS_BASE + sob_idx * 4));
        const bool diff_on = p.rt.impl().opt.mme_diff;
        auto& lastw = st.last[d.engine];
        if (!diff_on || lastw.size() != w.size()) {
            push_regs_bulk(st.cur[d.engine], 0xb008, w.data(), 182, false, mme_mb);
        } else {
            constexpr uint32_t kAddrWords = 8, kSobWord = (0x14c - 8) / 4;
            push_regs_bulk(st.cur[d.engine], 0xb008, w.data(), kAddrWords, false, mme_mb);
            auto need = [&](uint32_t i) { return w[i] != lastw[i] || i == kSobWord; };
            for (uint32_t i = kAddrWords; i < 182;) {
                if (!need(i)) { ++i; continue; }
                uint32_t j = i + 1;
                for (uint32_t k = j; k < 182 && k < j + 2; ++k)
                    if (need(k)) { j = k + 1; k = j - 1; }
                push_regs_bulk(st.cur[d.engine], uint16_t(0xb008 + 4 * i), w.data() + i, j - i, false, mme_mb);
                i = j;
            }
        }
        lastw.assign(w.begin(), w.end());
        auto rec_mme = [&](int tag, uint32_t reg_lo, uint64_t init_a, uint64_t addend) {
            if (tag < 0) return;
            const int64_t lo = find_reg_payload(st.cur[d.engine], scan_from, reg_lo);
            const int64_t hi = find_reg_payload(st.cur[d.engine], scan_from, reg_lo + 4);
            if (lo < 0 || hi < 0) throw std::runtime_error("direct_mme: MME patch reg not found");
            p.patches[tag].push_back({stage_idx, chunk_idx, d.engine, uint32_t(lo), uint32_t(hi), init_a, addend});
        };
        rec_mme(patch_tags[0], 0xb018, a_eff, d.off_a);
        rec_mme(patch_tags[1], 0xb020, b_eff, d.off_b);
        rec_mme(patch_tags[2], 0xb010, c0_eff, d.off_c0);
        rec_mme(patch_tags[3], 0xb008, c1_eff, d.off_c1);
        push_reg(st.cur[d.engine], 0xb004, 0x3ff, false, mme_mb);
        ++st.cnt[d.engine];
    }
}

void DirectPlan::add_mme_pair(const MmeTemplate& tmpl,
                              uint64_t a0, uint64_t b0, uint64_t c0,
                              uint64_t a1, uint64_t b1, uint64_t c1,
                              int wait_sob, uint32_t wait_target, int sig_sob,
                              std::array<int, 4> patch0, std::array<int, 4> patch1,
                              int override_fence) {
    auto& p = *impl_;
    if (p.prepared) throw std::logic_error("direct_mme: plan already prepared");
    validate_mme_addr_128b(a0, "A0", "DirectPlan::add_mme_pair");
    validate_mme_addr_128b(b0, "B0", "DirectPlan::add_mme_pair");
    validate_mme_addr_128b(c0, "C0", "DirectPlan::add_mme_pair");
    validate_mme_addr_128b(a1, "A1", "DirectPlan::add_mme_pair");
    validate_mme_addr_128b(b1, "B1", "DirectPlan::add_mme_pair");
    validate_mme_addr_128b(c1, "C1", "DirectPlan::add_mme_pair");
    const uint32_t st_fence = (override_fence >= 0) ? uint32_t(override_fence) : p.fence_id;
    uint32_t e0_signals = 0;
    for (const auto& d : tmpl.descs)
        if (d.engine == 0 && d.signals()) ++e0_signals;
    const uint32_t pair_signals = e0_signals * 2u;
    const uint32_t done_sob = p.rt.impl().chain_enabled ? p.rt.impl().chain_sob : p.rt.host_sob();
    const uint32_t sob_idx = (sig_sob == -2)
                                 ? p.rt.impl().gather_sob
                                 : (sig_sob < 0 ? done_sob : (p.rt.sob_base() + p.sob_off + uint32_t(sig_sob)));
    if (sig_sob == -1) p.host_credits += pair_signals;
    else if (sig_sob >= 0) p.max_sob_used = std::max(p.max_sob_used, uint32_t(sig_sob) + 1);
    if (wait_sob >= 0) p.max_sob_used = std::max(p.max_sob_used, uint32_t(wait_sob) + 1);

    constexpr uint32_t kBothMask = 3u;
    const bool append_prev = (!p.mme_stage_break && wait_sob < 0 && !p.stages.empty() &&
                              p.stages.back().group == SCAL_MME_COMPUTE_GROUP &&
                              p.stages.back().dyn_set == nullptr &&
                              !p.stages.back().cur.empty() &&
                              p.stages.back().engine_mask == kBothMask &&
                              p.stages.back().opt_id == p.next_opt_id &&
                              (p.next_opt_id < 0 || p.stages.back().sig_sob_rel == sig_sob));
    p.mme_stage_break = false;
    p.mme_merge_stage = -1;
    p.mme_merge_last_tick_stage = -1;
    if (!append_prev) {
        Impl::Stage st;
        st.group = SCAL_MME_COMPUTE_GROUP;
        st.cur.assign(2, {});
        st.opt_id = p.next_opt_id;
        st.wait_sob = wait_sob;
        st.wait_target = wait_target;
        st.fence_id = st_fence;
        st.sig_sob_rel = sig_sob;
        st.engine_mask = kBothMask;
        if (wait_sob >= 0) {
            st.mon_first = p.alloc_mme_mon(st_fence);
        }
        p.stages.push_back(std::move(st));
    }
    const uint32_t stage_idx = uint32_t(p.stages.size() - 1);
    auto& st = p.stages.back();
    st.sig_credits += pair_signals;
    st.sig_events.push_back({sig_sob, pair_signals});

    auto& tp_ptr = p.rt.impl().tick_prof;
    if (tp_ptr && tp_ptr->enabled) {
        const std::string tname = (tmpl.name.empty() ? "mme" : tmpl.name) + "_pair";
        if (!append_prev) {
            p.tick_prof = tp_ptr;
            DirectRuntime::Impl::TickSlotMeta m{};
            m.plan_tag = p.prof_tag;
            m.op_name = tname;
            m.is_mme = true;
            m.stage_idx = stage_idx;
            m.engine_mask = kBothMask;
            m.active_engines = 2u;
            st.tick_slot = tp_ptr->alloc_static(m);
            st.tick_op_name = tname;
            if (st.tick_slot >= 0) p.owned_tick_slots.push_back(uint32_t(st.tick_slot));
        } else if (st.tick_slot >= 0 && st.tick_op_name.size() < 96u) {
            st.tick_op_name += "+" + tname;
        }
    }

    const bool pair_mb = (st.tick_slot < 0);
    for (const auto& d : tmpl.descs) {
        if (d.engine != 0) continue;
        if (st.cnt[0] >= 9 || st.cnt[1] >= 9) st.flush_mme_chunk(pair_mb);
        auto emit_one = [&](uint32_t eng, uint64_t a, uint64_t b, uint64_t c, const std::array<int, 4>& pt) {
            if (st.wait_sob >= 0 && !st.fence_added[eng]) {
                push_fence(st.cur[eng], st.fence_id, pair_mb);
                st.fence_added[eng] = true;
            }
            if (st.tick_slot >= 0 && !st.tick_start_emitted[eng]) {
                st.tick_locs.push_back({stage_idx, uint32_t(st.chunks.size()), eng,
                                        uint32_t(st.cur[eng].size() + offsetof(packet_msg_long, addr)), false});
                push_timestamp(st.cur[eng], tp_ptr->start_addr(uint32_t(st.tick_slot), eng), false, false);
                st.tick_start_emitted[eng] = true;
            }
            const uint32_t chunk_idx = uint32_t(st.chunks.size());
            const size_t scan_from = st.cur[eng].size();
            const uint64_t a_eff = a + d.off_a;
            const uint64_t b_eff = b + d.off_b;
            const uint64_t c_eff = c + d.off_c0;
            validate_mme_addr_128b(a_eff, "A", "DirectPlan::add_mme_pair");
            validate_mme_addr_128b(b_eff, "B", "DirectPlan::add_mme_pair");
            validate_mme_addr_128b(c_eff, "C0", "DirectPlan::add_mme_pair");
            auto w = d.words;
            auto set = [&](uint32_t off, uint32_t val) { w[(off - 8) / 4] = val; };
            set(0x08, 0); set(0x0c, 0);
            set(0x10, uint32_t(c_eff)); set(0x14, uint32_t(c_eff >> 32));
            set(0x18, uint32_t(a_eff)); set(0x1c, uint32_t(a_eff >> 32));
            set(0x20, uint32_t(b_eff)); set(0x24, uint32_t(b_eff >> 32));
            set(0x14c, uint32_t(mmDCORE2_SYNC_MNGR_OBJS_BASE + sob_idx * 4));
            push_regs_bulk(st.cur[eng], 0xb008, w.data(), 182, false, pair_mb);
            st.last[eng].clear();
            auto rec_mme = [&](int tag, uint32_t reg_lo, uint64_t init_a, uint64_t addend) {
                if (tag < 0) return;
                const int64_t lo = find_reg_payload(st.cur[eng], scan_from, reg_lo);
                const int64_t hi = find_reg_payload(st.cur[eng], scan_from, reg_lo + 4);
                if (lo < 0 || hi < 0) throw std::runtime_error("direct_mme: MME pair patch reg not found");
                p.patches[tag].push_back({stage_idx, chunk_idx, eng, uint32_t(lo), uint32_t(hi), init_a, addend});
            };
            rec_mme(pt[0], 0xb018, a_eff, d.off_a);
            rec_mme(pt[1], 0xb020, b_eff, d.off_b);
            rec_mme(pt[2], 0xb010, c_eff, d.off_c0);
            rec_mme(pt[3], 0xb008, 0, 0);
            push_reg(st.cur[eng], 0xb004, 0x3ff, false, pair_mb);
            ++st.cnt[eng];
        };
        emit_one(0, a0, b0, c0, patch0);
        emit_one(1, a1, b1, c1, patch1);
    }
}

void DirectPlan::add_tpc_grid(uint64_t isa, std::span<const DirectTpcTensor> tensors, std::span<const uint32_t> srfs,
                              std::array<uint32_t, 5> grid_sizes, uint32_t split_dim, uint32_t tpcs,
                              int wait_sob, uint32_t wait_target, int sig_sob, uint32_t tpc_cmd,
                              std::span<const int> tensor_patch_tags, uint32_t split_base,
                              std::span<const int> srf_patch_tags, int override_fence, uint32_t tpc_start) {
    auto& p = *impl_;
    if (p.prepared) throw std::logic_error("direct_mme: plan already prepared");
    if (tensors.empty() || tensors.size() > 16 || srfs.size() > 32 || split_dim >= 5 || !grid_sizes[split_dim] ||
        !tpcs || tpcs > 24 || tpc_start >= 24 ||
        (!tensor_patch_tags.empty() && tensor_patch_tags.size() != tensors.size()) ||
        (!srf_patch_tags.empty() && srf_patch_tags.size() != srfs.size()))
        throw std::invalid_argument("direct_mme: bad TPC parameters");
    validate_tpc_grid_launch(grid_sizes, split_dim, tpcs, tpc_start);
    for (const auto& tv : tensors) {
        (void)validate_tpc_tensor_desc(tv);
    }
    if (override_fence >= 0 && override_fence != 2 && override_fence != 3)
        throw std::invalid_argument("direct_mme: override_fence must be 2 or 3");
    const uint32_t st_fence = (override_fence >= 0) ? uint32_t(override_fence) : p.fence_id;
    const uint32_t total_work = grid_sizes[split_dim];
    const uint32_t active_tpcs = std::min(std::min(tpcs, 24u - tpc_start), total_work);
    const uint32_t tpc_end = tpc_start + active_tpcs;
    const uint32_t done_sob = p.rt.impl().chain_enabled ? p.rt.impl().chain_sob : p.rt.host_sob();
    const uint32_t sob_idx = (sig_sob == -3)
                                 ? p.rt.impl().comm_tpc_sob
                                 : ((sig_sob == -2)
                                        ? p.rt.impl().gather_sob
                                        : (sig_sob < 0 ? done_sob : (p.rt.sob_base() + p.sob_off + uint32_t(sig_sob))));
    if (sig_sob == -1 || sig_sob == -3) p.host_credits += active_tpcs;
    else if (sig_sob >= 0) p.max_sob_used = std::max(p.max_sob_used, uint32_t(sig_sob) + 1);
    if (wait_sob >= 0) p.max_sob_used = std::max(p.max_sob_used, uint32_t(wait_sob) + 1);

    const uint32_t stage_idx = uint32_t(p.stages.size());
    Impl::Stage st;
    st.group = SCAL_TPC_COMPUTE_GROUP;
    st.wait_sob = wait_sob;
    st.wait_target = wait_target;
    st.fence_id = st_fence;
    st.dyn_wait_slot = p.next_dyn_wait;
    p.next_dyn_wait = -1;
    st.opt_id = p.next_opt_id;
    st.sig_sob_rel = sig_sob;
    st.sig_credits = active_tpcs;
    st.sig_events.push_back({sig_sob, active_tpcs});
    st.engine_mask = active_tpcs;
    st.tpc_core_mask = ((active_tpcs >= 32u) ? ~0u : ((1u << active_tpcs) - 1u)) << tpc_start;
    if (wait_sob >= 0) {
        st.mon_first = p.alloc_tpc_mon(st_fence);
    }

    const uint32_t t0_reg = uint16_t(0xb000 + offsetof(gaudi2::block_tpc, qm_tensor_0));
    auto& tp_ptr = p.rt.impl().tick_prof;
    if (tp_ptr && tp_ptr->enabled) {
        p.tick_prof = tp_ptr;
        DirectRuntime::Impl::TickSlotMeta m{};
        m.plan_tag = p.prof_tag;
        auto itn = p.rt.impl().isa_names.find(isa);
        m.op_name = (itn != p.rt.impl().isa_names.end()) ? itn->second : "tpc";
        m.is_mme = false;
        m.stage_idx = stage_idx;
        m.active_engines = active_tpcs;
        m.engine_mask = ((active_tpcs >= 32u) ? ~0u : ((1u << active_tpcs) - 1u)) << tpc_start;
        st.tick_slot = tp_ptr->alloc_static(m);
        st.tick_op_name = m.op_name;
        if (st.tick_slot >= 0) p.owned_tick_slots.push_back(uint32_t(st.tick_slot));
    }
    const bool tpc_mb = (st.tick_slot < 0);
    std::vector<std::vector<char>> progs(24);
    for (uint32_t i = 0; i < 24; ++i) {
        bool did_tend = false;
        if (i >= tpc_start && i < tpc_end) {
            const uint32_t li = i - tpc_start;
            const uint32_t first = total_work * li / active_tpcs;
            const uint32_t work = total_work * (li + 1) / active_tpcs - first;
            if (wait_sob >= 0) push_fence(progs[i], st_fence, tpc_mb);
            gaudi2::Gaudi2TpcDesc desc{};
            for (size_t ti = 0; ti < tensors.size(); ++ti) {
                const auto& in = tensors[ti];
                auto& t = desc.m_tensors[ti];
                t.base_addr_low._raw = uint32_t(in.addr);
                t.base_addr_high._raw = uint32_t(in.addr >> 32);
                t.padding_value._raw = in.padding;
                t.tensor_config.data_type = tpc_hw_dtype(in.dtype);
                t.tensor_config.valid_dim_mask = 0x1f;
                t.tensor_config.last_dim = in.dims > 0 ? (in.dims - 1) : 0;
                uint32_t st0 = in.strides[0] ? in.strides[0] : 1u;
                uint32_t st1 = in.strides[1] ? in.strides[1] : st0 * in.sizes[0];
                uint32_t st2 = in.strides[2] ? in.strides[2] : st1 * in.sizes[1];
                uint32_t st3 = in.strides[3] ? in.strides[3] : st2 * in.sizes[2];
                uint32_t st4 = in.strides[4] ? in.strides[4] : st3 * in.sizes[3];
                t.dim_0_size.v = in.sizes[0]; t.dim_0_stride.v = st0;
                t.dim_1_size.v = in.sizes[1]; t.dim_1_stride.v = st1;
                t.dim_2_size.v = in.sizes[2]; t.dim_2_stride.v = st2;
                t.dim_3_size.v = in.sizes[3]; t.dim_3_stride.v = st3;
                t.dim_4_size.v = in.sizes[4]; t.dim_4_stride.v = st4;
            }
            desc.m_so.message._raw = 0x80000001u;
            desc.m_so.addr.v = uint32_t(mmDCORE2_SYNC_MNGR_OBJS_BASE + sob_idx * 4);
            auto& d = desc.m_desc;
            d.kernel_base_address_low._raw = uint32_t(isa);
            d.kernel_base_address_high._raw = uint32_t(isa >> 32);
            uint32_t base[5] = {0, 0, 0, 0, 0};
            uint32_t sz[5] = {grid_sizes[0], grid_sizes[1], grid_sizes[2], grid_sizes[3], grid_sizes[4]};
            base[split_dim] = split_base + first;
            sz[split_dim] = work;
            d.tid_base_dim_0.v = base[0]; d.tid_size_dim_0.v = sz[0];
            d.tid_base_dim_1.v = base[1]; d.tid_size_dim_1.v = sz[1];
            d.tid_base_dim_2.v = base[2]; d.tid_size_dim_2.v = sz[2];
            d.tid_base_dim_3.v = base[3]; d.tid_size_dim_3.v = sz[3];
            d.tid_base_dim_4.v = base[4]; d.tid_size_dim_4.v = sz[4];
            for (size_t k = 0; k < srfs.size(); ++k) d.srf[k].v = srfs[k];
            d.kernel_config.aso_evict_l0 = 1;
            d.kernel_config.num_valid_srfs = 32;
            constexpr uint32_t kTpcRdTokens = 32u;
            d.kernel_config.rd_rate_limit_rst_token = kTpcRdTokens;
            d.kernel_config.wr_rate_limit_rst_token = 6;
            d.kernel_config.irf_32bit_compatibility = 1;
            const auto* t_words = reinterpret_cast<const uint32_t*>(&desc.m_tensors[0]);
            const uint32_t t_cnt = uint32_t(tensors.size() * sizeof(desc.m_tensors[0]) / 4);
            push_regs_bulk(progs[i], t0_reg, t_words, t_cnt, true, tpc_mb);
            const auto* tail_words = reinterpret_cast<const uint32_t*>(&desc.m_so);
            const uint32_t tail_off = uint32_t(offsetof(gaudi2::block_tpc, qm_tensor_0) + offsetof(gaudi2::Gaudi2TpcDesc, m_so));
            const uint32_t tail_cnt = uint32_t((sizeof(desc.m_so) + sizeof(desc.m_desc)) / 4);
            const size_t tail_scan = progs[i].size();
            push_regs_bulk(progs[i], uint16_t(0xb000 + tail_off), tail_words, tail_cnt, false, tpc_mb);
            if (i == tpc_start && !srf_patch_tags.empty()) {
                const uint32_t srf0_reg = uint32_t(0xb000 + offsetof(gaudi2::block_tpc, qm_tensor_0) +
                                                   offsetof(gaudi2::Gaudi2TpcDesc, m_desc) +
                                                   offsetof(gaudi2::block_tpc_non_tensor_descriptor, srf));
                for (size_t k = 0; k < srfs.size(); ++k) {
                    if (srf_patch_tags[k] >= 0) {
                        const int64_t off = find_reg_payload(progs[i], tail_scan, srf0_reg + uint32_t(k * 4));
                        if (off < 0) throw std::runtime_error("direct_mme: TPC SRF patch reg not found");
                        for (uint32_t eng = tpc_start; eng < tpc_end; ++eng)
                            p.srf_patches[srf_patch_tags[k]].push_back({stage_idx, 0, eng, uint32_t(off)});
                    }
                }
            }
            if (!(p.tpc_lean && tpc_cmd == 0u)) {
                push_reg(progs[i], uint16_t(0xb000 + offsetof(gaudi2::block_tpc, tpc_cmd)), tpc_cmd, true, tpc_mb);
            }
            if (st.tick_slot >= 0) {
                // Emitted AFTER tensor/SRF bulk writes & tpc_cmd(eng_barrier=1) on ALL active cores with
                // msg_barrier=0: zero patch-offset shift, zero HBM BRESP stall, and 0 blind spots on cores 1..22!
                st.tick_locs.push_back({stage_idx, 0u, i, uint32_t(progs[i].size() + offsetof(packet_msg_long, addr)), false});
                push_timestamp(progs[i], tp_ptr->start_addr(uint32_t(st.tick_slot), i), false, false);
            }
            push_reg(progs[i], uint16_t(0xb000 + offsetof(gaudi2::block_tpc, tpc_execute)), 1, false, tpc_mb);
            if (st.tick_slot >= 0) {
                st.tick_locs.push_back({stage_idx, 0u, i, uint32_t(progs[i].size() + offsetof(packet_msg_long, addr)), true});
                push_timestamp(progs[i], tp_ptr->end_addr(uint32_t(st.tick_slot), i), /*eng_barrier=*/true, /*msg_barrier=*/false);
                did_tend = true;
            }
            push_finish(progs[i], !did_tend && !p.tpc_lean, tpc_mb);
        } else {
            // Idle TPCs in a partitioned stage skip tpc_cmd and eng_barrier so concurrent kernels on
            // disjoint TPC partitions run in full hardware parallelism without draining each other!
            if (wait_sob >= 0) push_fence(progs[i], st_fence, tpc_mb);
            push_finish(progs[i], /*eng_barrier=*/false, tpc_mb);
        }
    }
    if (!tensor_patch_tags.empty()) {
        for (size_t ti = 0; ti < tensors.size(); ++ti) {
            if (tensor_patch_tags[ti] >= 0) {
                const uint32_t reg_lo = t0_reg + uint32_t(ti * sizeof(gaudi2::block_tpc_tensor));
                const int64_t lo = find_reg_payload(progs[tpc_start], 0, reg_lo);
                const int64_t hi = find_reg_payload(progs[tpc_start], 0, reg_lo + 4);
                if (lo < 0 || hi < 0) throw std::runtime_error("direct_mme: TPC patch reg not found");
                for (uint32_t eng = tpc_start; eng < tpc_end; ++eng)
                    p.patches[tensor_patch_tags[ti]].push_back({stage_idx, 0, eng, uint32_t(lo), uint32_t(hi), tensors[ti].addr});
            }
        }
    }
    // tpc_merge: append this kernel to the merge target's ECB (causal-safe on same fence_id).
    const bool can_start_merge = p.tpc_merge && p.lane == 0 && st.opt_id < 0;
    if (!can_start_merge) {
        p.tpc_merge_stage = -1;
    } else {
        bool fits = p.tpc_merge_stage >= 0 &&
                    is_merge_causal_safe(p, p.tpc_merge_stage, SCAL_TPC_COMPUTE_GROUP, wait_sob, st_fence);
        if (fits) {
            const auto& tgt = p.stages[size_t(p.tpc_merge_stage)].chunks.back();
            for (uint32_t i = 0; i < 24 && fits; ++i) {
                fits = (tgt[i].size() - sizeof(packet_nop) + progs[i].size()) <= 8000u;
            }
        }
        if (fits) {
            const uint32_t tstage = uint32_t(p.tpc_merge_stage);
            auto& tgs = p.stages[tstage];
            auto& tgt = tgs.chunks.back();
            const uint32_t tchunk = uint32_t(tgs.chunks.size() - 1u);
            uint32_t base[24];
            for (uint32_t i = 0; i < 24; ++i) {
                tgt[i].resize(tgt[i].size() - sizeof(packet_nop));
                base[i] = uint32_t(tgt[i].size());
                tgt[i].insert(tgt[i].end(), progs[i].begin(), progs[i].end());
            }
            for (auto& [tag, locs] : p.patches) {
                (void)tag;
                for (auto& loc : locs) {
                    if (loc.stage != stage_idx) continue;
                    loc.stage = tstage;
                    loc.chunk = tchunk;
                    loc.off_lo += base[loc.engine];
                    loc.off_hi += base[loc.engine];
                }
            }
            for (auto& [tag, locs] : p.srf_patches) {
                (void)tag;
                for (auto& loc : locs) {
                    if (loc.stage != stage_idx) continue;
                    loc.stage = tstage;
                    loc.chunk = tchunk;
                    loc.off += base[loc.engine];
                }
            }
            for (auto& loc : st.tick_locs) {
                loc.stage = tstage;
                loc.chunk = tchunk;
                loc.off += base[loc.engine];
            }
            p.stages.push_back(std::move(st));  // phantom stage: no ECB of its own, only monitors + sig_events
            return;
        }
        p.tpc_merge_stage = int(p.stages.size());
    }
    st.chunks.push_back(std::move(progs));
    p.stages.push_back(std::move(st));
}

void DirectPlan::add_tpc(uint64_t isa, std::span<const DirectTpcTensor> tensors, std::span<const uint32_t> srfs,
                         uint32_t rows, uint32_t tpcs, int wait_sob, uint32_t wait_target, int sig_sob,
                         uint32_t tpc_cmd, std::span<const int> tensor_patch_tags,
                         std::span<const int> srf_patch_tags) {
    add_tpc_grid(isa, tensors, srfs, {1, rows, 1, 1, 1}, 1, tpcs, wait_sob, wait_target, sig_sob, tpc_cmd,
                 tensor_patch_tags, 0, srf_patch_tags);
}

void DirectPlan::patch_addr(int tag, uint64_t addr) {
    auto& p = *impl_;
    if (!p.prepared) throw std::logic_error("direct_mme: patch_addr before prepare()");
    const std::vector<Impl::PatchLoc>* locs = nullptr;
    if (tag >= 0 && tag < Impl::kFastPatchTagLimit) {
        const size_t ti = size_t(tag);
        if (ti < p.patches_fast.size() && !p.patches_fast[ti].empty()) locs = &p.patches_fast[ti];
    } else {
        auto it = p.patches.find(tag);
        if (it != p.patches.end()) locs = &it->second;
    }
    if (!locs) return;
    for (const auto& loc : *locs) {
        const uint64_t eff = addr + loc.addend;
        const uint32_t lo = uint32_t(eff);
        const uint32_t hi = uint32_t(eff >> 32);
        if (p.stages[loc.stage].group == SCAL_MME_COMPUTE_GROUP) {
            validate_mme_addr_128b(eff, "patched", "DirectPlan::patch_addr");
        }
        auto& ecb = p.stages[loc.stage].ecbs[loc.chunk];
        const size_t base_off = size_t(ecb.engine_offsets[loc.engine]);
        uint32_t old_lo = 0, old_hi = 0;
        std::memcpy(&old_lo, ecb.shadow.data() + base_off + loc.off_lo, 4);
        std::memcpy(&old_hi, ecb.shadow.data() + base_off + loc.off_hi, 4);
        if (old_lo == lo && old_hi == hi) continue;
        std::memcpy(ecb.shadow.data() + base_off + loc.off_lo, &lo, 4);
        std::memcpy(ecb.shadow.data() + base_off + loc.off_hi, &hi, 4);
        if (!ecb.dirty) {
            ecb.dirty = true;
            p.dirty_ecbs.push_back(&ecb);
        }
        p.any_dirty = true;
    }
}

void DirectPlan::patch_addr_delta(int tag, int64_t delta) {
    auto& p = *impl_;
    if (!p.prepared) throw std::logic_error("direct_mme: patch_addr_delta before prepare()");
    const std::vector<Impl::PatchLoc>* locs = nullptr;
    if (tag >= 0 && tag < Impl::kFastPatchTagLimit) {
        const size_t ti = size_t(tag);
        if (ti < p.patches_fast.size() && !p.patches_fast[ti].empty()) locs = &p.patches_fast[ti];
    } else {
        auto it = p.patches.find(tag);
        if (it != p.patches.end()) locs = &it->second;
    }
    if (!locs) return;
    for (const auto& loc : *locs) {
        const uint64_t addr = uint64_t(int64_t(loc.init_addr) + delta);
        if (p.stages[loc.stage].group == SCAL_MME_COMPUTE_GROUP) {
            validate_mme_addr_128b(addr, "patched_delta", "DirectPlan::patch_addr_delta");
        }
        const uint32_t lo = uint32_t(addr);
        const uint32_t hi = uint32_t(addr >> 32);
        auto& ecb = p.stages[loc.stage].ecbs[loc.chunk];
        const size_t base_off = size_t(ecb.engine_offsets[loc.engine]);
        uint32_t old_lo = 0, old_hi = 0;
        std::memcpy(&old_lo, ecb.shadow.data() + base_off + loc.off_lo, 4);
        std::memcpy(&old_hi, ecb.shadow.data() + base_off + loc.off_hi, 4);
        if (old_lo == lo && old_hi == hi) continue;
        std::memcpy(ecb.shadow.data() + base_off + loc.off_lo, &lo, 4);
        std::memcpy(ecb.shadow.data() + base_off + loc.off_hi, &hi, 4);
        if (!ecb.dirty) {
            ecb.dirty = true;
            p.dirty_ecbs.push_back(&ecb);
        }
        p.any_dirty = true;
    }
}

void DirectPlan::patch_srf(int tag, uint32_t val) {
    auto& p = *impl_;
    if (!p.prepared) throw std::logic_error("direct_mme: patch_srf before prepare()");
    const std::vector<Impl::SrfPatchLoc>* locs = nullptr;
    if (tag >= 0 && tag < Impl::kFastPatchTagLimit) {
        const size_t ti = size_t(tag);
        if (ti < p.srf_patches_fast.size() && !p.srf_patches_fast[ti].empty()) locs = &p.srf_patches_fast[ti];
    } else {
        auto it = p.srf_patches.find(tag);
        if (it != p.srf_patches.end()) locs = &it->second;
    }
    if (!locs) return;
    for (const auto& loc : *locs) {
        auto& ecb = p.stages[loc.stage].ecbs[loc.chunk];
        const size_t base_off = size_t(ecb.engine_offsets[loc.engine]);
        uint32_t old_val = 0;
        std::memcpy(&old_val, ecb.shadow.data() + base_off + loc.off, 4);
        if (old_val == val) continue;
        std::memcpy(ecb.shadow.data() + base_off + loc.off, &val, 4);
        if (!ecb.dirty) {
            ecb.dirty = true;
            p.dirty_ecbs.push_back(&ecb);
        }
        p.any_dirty = true;
    }
}

g2m::SyncAuditReport DirectPlan::audit_sync_manager(uint64_t opt_mask) const {
    const auto& p = *impl_;
    const auto& s = p.rt.impl();
    const uint32_t max_sobs = s.chain_enabled ? (s.sob_count - 2u) : s.sob_count;
    const uint32_t max_mons = s.chain_enabled ? (s.mon_count - DirectRuntime::Impl::kReservedChainMons) : s.mon_count;

    g2m::SyncPoolLimits lim;
    lim.sob_off = p.sob_off;
    lim.sob_pool_cap = max_sobs;
    lim.max_sob_per_plan = (p.lane > 0) ? 64u : max_sobs;
    if (p.lane == 1) {
        lim.mme_mon_begin = 0; lim.mme_mon_end = 56;
        lim.tpc_mon_begin = Impl::kMmeMonLimit; lim.tpc_mon_end = 752;
    } else if (p.lane == 2) {
        lim.mme_mon_begin = 56; lim.mme_mon_end = 112;
        lim.tpc_mon_begin = 752; lim.tpc_mon_end = std::min(1392u, max_mons);
    } else {
        lim.mme_mon_begin = 0; lim.mme_mon_end = p.mme_mon_end;
        lim.tpc_mon_begin = Impl::kMmeMonLimit;
        lim.tpc_mon_end = p.tpc_mon_end ? std::min(p.tpc_mon_end, max_mons) : max_mons;
    }
    lim.next_mme_mon = p.next_mme_mon;
    lim.next_tpc_mon = p.next_tpc_mon;
    lim.max_sob_used = p.max_sob_used;
    lim.host_credits = p.host_credits;
    lim.dyn_host_credits = p.dyn_host_credits;
    lim.opt_mask = opt_mask;

    std::vector<g2m::SyncStageDesc> descs;
    descs.reserve(p.stages.size());
    for (size_t i = 0; i < p.stages.size(); ++i) {
        const auto& st = p.stages[i];
        g2m::SyncStageDesc d;
        d.stage_idx = uint32_t(i);
        d.is_mme = (st.group == SCAL_MME_COMPUTE_GROUP);
        d.engine_mask = st.engine_mask;
        d.tpc_core_mask = st.tpc_core_mask;
        d.wait_sob = st.wait_sob;
        d.wait_target = st.wait_target;
        d.is_dyn_wait = (st.dyn_wait_slot >= 0) || (st.dyn_set != nullptr);
        d.is_dyn_mme = (st.dyn_set != nullptr);
        d.fence_id = st.fence_id;
        d.mon_first = st.mon_first;
        d.opt_id = st.opt_id;
        d.sigs = st.sig_events;
        descs.push_back(std::move(d));
    }
    auto rep = g2m::audit_sync_stages(descs, lim);
    if (s.hcl_bridge_enabled) {
        const auto bridge_rep = g2m::audit_hcl_bridge_config(s.make_hcl_bridge_audit_config());
        if (!bridge_rep.ok) {
            rep.ok = false;
            rep.errors.insert(rep.errors.end(), bridge_rep.errors.begin(), bridge_rep.errors.end());
        }
    }
    return rep;
}

void DirectPlan::prepare() {
    auto& p = *impl_;
    if (p.prepared) return;
    auto& s = p.rt.impl();
    const uint32_t max_sobs = s.chain_enabled ? (s.sob_count - 2u) : s.sob_count;
    const uint32_t max_mons = s.chain_enabled ? (s.mon_count - DirectRuntime::Impl::kReservedChainMons) : s.mon_count;
    if (p.sob_off + p.max_sob_used > max_sobs)
        throw std::runtime_error("direct_mme: plan exceeds private SOB pool");
    if (p.lane && p.max_sob_used > 64)
        throw std::runtime_error("direct_mme: plan exceeds lane SOBs");
    if (p.next_mme_mon > p.mme_mon_end || p.next_tpc_mon > (p.tpc_mon_end ? std::min(p.tpc_mon_end, max_mons) : max_mons) ||
        (p.next_mme_mon_f2 > Impl::kMmeMonF2Base && p.next_mme_mon > Impl::kMmeMonF2Base) ||
        (p.next_tpc_mon_f2 > Impl::kTpcMonF2Base && p.next_tpc_mon > Impl::kTpcMonF2Base))
        throw std::runtime_error("direct_mme: plan exceeds private monitor pool");
    {
        const auto rep = audit_sync_manager(~uint64_t(0));
        if (!rep.ok) {
            std::string msg = "direct_mme: Sync-Manager audit failed (tag=" + p.prof_tag + ", stages=" + std::to_string(p.stages.size()) + "):";
            for (const auto& e : rep.errors) msg += "\n  - " + e;
            for (size_t i = 0; i < p.stages.size(); ++i) {
                const auto& st = p.stages[i];
                msg += "\n  [#" + std::to_string(i) + (st.group == SCAL_MME_COMPUTE_GROUP ? " MME" : " TPC") +
                       " mask=" + std::to_string(st.engine_mask) +
                       " wait=" + std::to_string(st.wait_sob) + "@" + std::to_string(st.wait_target) +
                       " sigs=";
                for (const auto& ev : st.sig_events) {
                    msg += std::to_string(ev.sob_rel) + ":" + std::to_string(ev.credits) + ",";
                }
                msg += "]";
            }
            throw std::runtime_error(msg);
        }
    }
    bool has_gather_sig = false;
    bool has_dyn_mme = false;
    for (const auto& st : p.stages) {
        if (st.sig_sob_rel == -2) has_gather_sig = true;
        if (st.dyn_set != nullptr) has_dyn_mme = true;
    }
    if (p.host_credits == 0 && !has_gather_sig && !has_dyn_mme)
        throw std::runtime_error("direct_mme: plan has no stage signaling completion SOB");

    const bool allow_async_tick = (s.tick_prof && s.tick_prof->enabled);
    auto mme_tend_is_barrier_free = [&](int si) -> bool {
        int next_mme = -1;
        for (int k = si + 1; k < int(p.stages.size()); ++k) {
            if (p.stages[size_t(k)].group == SCAL_MME_COMPUTE_GROUP && p.stages[size_t(k)].dyn_set == nullptr) {
                next_mme = k;
                break;
            }
        }
        if (next_mme < 0) return true;  // last static MME stage in plan
        std::unordered_set<int> reach;
        const auto& src = p.stages[size_t(si)];
        if (src.sig_sob_rel >= 0) reach.insert(src.sig_sob_rel);
        for (const auto& se : src.sig_events) {
            if (se.sob_rel >= 0) reach.insert(se.sob_rel);
        }
        for (int k = si + 1; k <= next_mme; ++k) {
            const auto& st_k = p.stages[size_t(k)];
            if (k == next_mme) {
                return (st_k.wait_sob >= 0) && (reach.count(st_k.wait_sob) > 0u);
            }
            if (st_k.wait_sob >= 0 && reach.count(st_k.wait_sob) > 0u) {
                if (st_k.sig_sob_rel >= 0) reach.insert(st_k.sig_sob_rel);
                for (const auto& se : st_k.sig_events) {
                    if (se.sob_rel >= 0) reach.insert(se.sob_rel);
                }
            }
        }
        return false;
    };
    size_t num_ecbs = 0;
    size_t total_code = 0;
    // Pass 1: emit barrier-free t_end timestamps while all merge-target cur[] buffers are still open.
    for (int si = 0; si < int(p.stages.size()); ++si) {
        auto& st = p.stages[size_t(si)];
        if (st.group == SCAL_MME_COMPUTE_GROUP && st.dyn_set == nullptr) {
            if (st.tick_slot >= 0 && allow_async_tick) {
                if (mme_tend_is_barrier_free(si) && (st.tick_start_emitted[0] || st.tick_start_emitted[1])) {
                    const uint32_t tstage = st.cur.empty()
                                                ? (!st.tick_locs.empty() ? st.tick_locs[0].stage : uint32_t(si))
                                                : uint32_t(si);
                    auto& target_st = p.stages[size_t(tstage)];
                    if (!target_st.cur.empty()) {
                        for (uint32_t e = 0; e < 2; ++e) {
                            if (st.tick_start_emitted[e]) {
                                st.tick_locs.push_back({tstage, uint32_t(target_st.chunks.size()), e,
                                                        uint32_t(target_st.cur[e].size() + offsetof(packet_msg_long, addr)), true});
                                push_timestamp(target_st.cur[e], s.tick_prof->end_addr(uint32_t(st.tick_slot), e),
                                               /*eng_barrier=*/true, /*msg_barrier=*/false);
                            }
                        }
                    }
                }
                if (size_t(st.tick_slot) < s.tick_prof->static_meta.size()) {
                    auto& sm = s.tick_prof->static_meta[size_t(st.tick_slot)];
                    sm.op_name = st.tick_op_name;
                    sm.engine_mask = st.engine_mask;
                    sm.active_engines = ((st.engine_mask & 1u) ? 1u : 0u) + ((st.engine_mask & 2u) ? 1u : 0u);
                }
            }
        }
    }
    // Pass 2: flush non-empty MME cur[] buffers and build ECBs (skipping phantom merged stages).
    for (int si = 0; si < int(p.stages.size()); ++si) {
        auto& st = p.stages[size_t(si)];
        if (st.group == SCAL_MME_COMPUTE_GROUP && st.dyn_set == nullptr && !st.cur.empty()) {
            const bool mb = (st.tick_slot < 0) && !(p.mme_merge && allow_async_tick);
            st.flush_mme_chunk(/*msg_barrier=*/mb);
        }
        st.ecbs.reserve(st.chunks.size());
        for (const auto& ch : st.chunks) {
            PreparedEcb ecb{};
            ecb.group = st.group;
            DirectRuntime::Impl::build_ecb_bytes(st.group, ch, ecb.shadow, ecb.engine_offsets, allow_async_tick);
            total_code += ecb.shadow.size();
            ++num_ecbs;
            st.ecbs.push_back(std::move(ecb));
        }
    }
    if (s.code_pool_alloc && total_code > 0u) {
        (void)s.code_pool_alloc->ensure_headroom(total_code);
    }
    const int rc_h = scal_allocate_aligned_buffer(s.host_pool, num_ecbs * 512, 256, &p.plan_meta);
    const int rc_d = rc_h ? 0 : scal_allocate_aligned_buffer(s.hbm_pool, total_code, 256, &p.plan_code);
    if (rc_h || rc_d)
        throw std::runtime_error("direct_mme: plan alloc failed (rc_h=" + std::to_string(rc_h) +
                                 " rc_d=" + std::to_string(rc_d) +
                                 " req_meta=" + std::to_string(num_ecbs * 512) +
                                 " req_code=" + std::to_string(total_code) +
                                 " used_code_MiB=" + std::to_string(s.pool_use->code.load(std::memory_order_relaxed) >> 20) +
                                 " used_meta_MiB=" + std::to_string(s.pool_use->meta.load(std::memory_order_relaxed) >> 20) +
                                 " plans=" + std::to_string(s.pool_use->plans.load(std::memory_order_relaxed)) + ")");
    p.code_bytes = total_code;
    p.meta_bytes = num_ecbs * 512ull;
    p.pool_use = s.pool_use;
    p.code_pool_alloc = s.code_pool_alloc;
    if (p.code_pool_alloc && total_code > 0u) {
        p.code_pool_alloc->on_alloc(total_code, /*is_plan=*/true);
    }
    s.pool_use->code.fetch_add(total_code, std::memory_order_relaxed);
    s.pool_use->meta.fetch_add(p.meta_bytes, std::memory_order_relaxed);
    s.pool_use->plans.fetch_add(1u, std::memory_order_relaxed);

    scal_buffer_info_t mi{}, ci{};
    if (scal_buffer_get_info(p.plan_meta, &mi) || scal_buffer_get_info(p.plan_code, &ci) ||
        !mi.host_address || !mi.core_address || (mi.core_address % 256) != 0)
        throw std::runtime_error("direct_mme: plan buffer info failed");

    std::vector<char> all_code(total_code, 0);
    size_t ecb_idx = 0, code_off = 0;
    for (int pass = 0; pass < 2; ++pass) {
        const uint32_t want_group = (pass == 0) ? SCAL_MME_COMPUTE_GROUP : SCAL_TPC_COMPUTE_GROUP;
        for (auto& st : p.stages) {
            if (st.group != want_group) continue;
            for (size_t k = 0; k < st.ecbs.size(); ++k) {
                auto& ecb = st.ecbs[k];
                ecb.meta_core_addr = mi.core_address + ecb_idx * 512ull;
                ecb.code_dev_addr = ci.device_address + code_off;
                DirectRuntime::Impl::fill_ecb_meta(static_cast<char*>(mi.host_address) + ecb_idx * 512ull,
                                                   st.chunks[k], ecb.engine_offsets, p.recipe_base_idx);
                std::memcpy(all_code.data() + code_off, ecb.shadow.data(), ecb.shadow.size());
                code_off += ecb.shadow.size();
                ++ecb_idx;
            }
            st.chunks.clear();
        }
    }
    s.upload_and_verify(all_code, ci.device_address);
    p.prepared = true;

    const uint64_t base = mmDCORE2_SYNC_MNGR_OBJS_BASE;
    uint32_t batch_lbws = 0;
    s.ensure_ring_room(42000u, "plan_prepare_mon_cfg_ring");
    s.begin();
    auto flush_cfg = [&] {
        if (!batch_lbws) return;
        s.lbw(base + s.host_sob * 4, 0x80000001u);
        s.submit();
        s.wait_fence_own(1, DirectRuntime::Impl::kDefaultWaitTimeoutUs, "plan_prepare_mon_cfg");
        s.ensure_ring_room(42000u, "plan_prepare_mon_cfg_ring");
        s.begin();
        batch_lbws = 0;
    };
    for (const auto& st : p.stages) {
        if (st.wait_sob < 0) continue;
        const uint32_t sob = s.sob_base + p.sob_off + uint32_t(st.wait_sob);
        if (st.group == SCAL_MME_COMPUTE_GROUP) {
            uint32_t m = s.mon_base + st.mon_first;
            auto cfg_one = [&](uint64_t dst) {
                if (batch_lbws > 2500) flush_cfg();
                const uint32_t sl = m % 2048;
                const uint64_t key = dst ^ (uint64_t((sob / 8) >> 8) << 1) ^ 1ull;
                if (s.mon_cfg[sl] != key || s.mon_wr[sl] != 0) {
                    packet_msg_short f{};
                    f.mon_config_register.msb_sid = (sob / 8) >> 8;
                    s.lbw(base + 0x10000 + m * 4, f.value);
                    s.lbw(base + 0x8000 + m * 4, uint32_t(dst));
                    s.lbw(base + 0xa000 + m * 4, uint32_t(dst >> 32));
                    s.lbw(base + 0xc000 + m * 4, 1);
                    s.mon_cfg[sl] = key;
                    s.mon_wr[sl] = 0;
                    batch_lbws += 4;
                }
                ++m;
            };
            if (st.engine_mask & 1u) cfg_one(fence_reg(kMme0FenceAddr, st.fence_id));
            if (st.engine_mask & 2u) cfg_one(fence_reg(kMme2FenceAddr, st.fence_id));
        } else {
            for (uint32_t i = 0; i < 24; i += 4) {
                if (batch_lbws > 2500) flush_cfg();
                for (uint32_t j = 0; j < 4; ++j) {
                    const uint32_t m = s.mon_base + st.mon_first + i + j, sl = m % 2048;
                    const uint64_t dst = tpc_fence_addr(i + j, st.fence_id);
                    const uint8_t wr = j ? 0 : 3u;
                    const uint64_t key = dst ^ (uint64_t((sob / 8) >> 8) << 1) ^ 1ull;
                    if (s.mon_cfg[sl] == key && s.mon_wr[sl] == wr) continue;
                    packet_msg_short f{};
                    f.mon_config_register.msb_sid = (sob / 8) >> 8;
                    f.mon_config_register.wr_num = wr;
                    s.lbw(base + 0x10000 + m * 4, f.value);
                    s.lbw(base + 0x8000 + m * 4, uint32_t(dst));
                    s.lbw(base + 0xa000 + m * 4, uint32_t(dst >> 32));
                    s.lbw(base + 0xc000 + m * 4, 1);
                    s.mon_cfg[sl] = key;
                    s.mon_wr[sl] = wr;
                    batch_lbws += 4;
                }
            }
        }
    }
    flush_cfg();

    // P2-C: Build the O(1) flat patch tables once (mirrors every in-range map entry so the hot
    // patch path never touches std::map for tags in [0, kFastPatchTagLimit)).
    p.patches_fast.clear();
    p.srf_patches_fast.clear();
    for (const auto& [tag, locs] : p.patches) {
        if (tag < 0 || tag >= Impl::kFastPatchTagLimit) continue;
        if (size_t(tag) >= p.patches_fast.size()) p.patches_fast.resize(size_t(tag) + 1u);
        p.patches_fast[size_t(tag)] = locs;
    }
    for (const auto& [tag, locs] : p.srf_patches) {
        if (tag < 0 || tag >= Impl::kFastPatchTagLimit) continue;
        if (size_t(tag) >= p.srf_patches_fast.size()) p.srf_patches_fast.resize(size_t(tag) + 1u);
        p.srf_patches_fast[size_t(tag)] = locs;
    }
}


uint64_t DirectPlan::code_bytes() const noexcept {
    return impl_->code_bytes;
}

void DirectPlan::pin_inflight() noexcept {
    impl_->in_flight_pins.fetch_add(1u, std::memory_order_relaxed);
}

void DirectPlan::unpin_inflight() noexcept {
    uint32_t prev = impl_->in_flight_pins.load(std::memory_order_relaxed);
    while (prev > 0u &&
           !impl_->in_flight_pins.compare_exchange_weak(prev, prev - 1u, std::memory_order_release, std::memory_order_relaxed)) {
    }
}

bool DirectPlan::is_inflight() const noexcept {
    return impl_->in_flight_pins.load(std::memory_order_acquire) > 0u;
}

double DirectPlan::run() {
    auto& p = *impl_;
    if (!p.prepared) prepare();
    struct SinglePin {
        DirectPlan* pl;
        explicit SinglePin(DirectPlan* x) noexcept : pl(x) { pl->pin_inflight(); }
        ~SinglePin() { pl->unpin_inflight(); }
    } pin(this);
    auto& s = p.rt.impl();
    if (p.any_dirty) {
        DirectPlan* self = this;
        p.rt.flush_patches(std::span<DirectPlan* const>(&self, 1));
    }
    std::array<uint32_t, 64> skip_sig;
    const uint32_t eff_host = effective_host_credits(p, skip_sig);
    const uint64_t base = mmDCORE2_SYNC_MNGR_OBJS_BASE;
    s.ensure_ring_room(est_plan_cmd_bytes(s, p) + 128u, "plan_run_ring");
    s.begin();
    if (s.chain_enabled) {
        s.lbw(base + s.chain_sob * 4, 0);
        s.arm_only(s.chain_mon_host, s.chain_sob, eff_host);
    }
    emit_plan_stages(s, p, skip_sig);
    s.note_host_signal(s.chain_enabled ? 1u : eff_host);
    const double t0 = now_us();
    s.submit();
    s.wait_fence_own(s.chain_enabled ? 1u : eff_host, DirectRuntime::Impl::kDefaultWaitTimeoutUs, "plan_run");
    return now_us() - t0;
}


}  // namespace g2m
