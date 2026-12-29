#include "dsv41_internal.hpp"
#include "g2m/prefix_radix_cache.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace g2m {
using namespace dsv41_detail;

namespace {

// Phase 6 W2.1 (Topic 2A): Compute deterministic 128-bit content keys for every full 8192-row idx_k page
// covered by `prefix_tokens[0..prefix_len)`. Ratio-2 sources (s=0,1,2) have 64 Radix blocks (16384 tok)/page;
// Ratio-1 source (s=3) has 32 Radix blocks (8192 tok)/page.
void compute_full_idx_page_keys(const int32_t* prefix_tokens, int prefix_len,
                                std::array<std::vector<SharedIdxPageKey>, 4>& out_keys,
                                const std::vector<VlSpan>* vl_spans = nullptr) {
    for (int s = 0; s < 4; ++s) out_keys[size_t(s)].clear();
    if (!prefix_tokens || prefix_len < 8192) return;
    const int n_blocks = prefix_len / PrefixKvLayout::kBlockTokens;
    const int n_r1 = n_blocks / 32;
    const int n_r2 = n_blocks / 64;
    if (n_r1 <= 0) return;
    std::vector<VlPrefixSpan> pfx_spans;
    const std::vector<VlPrefixSpan>* pfx_ptr = nullptr;
    if (vl_spans && !vl_spans->empty()) {
        pfx_spans.reserve(vl_spans->size());
        for (const auto& sp : *vl_spans) {
            pfx_spans.push_back(VlPrefixSpan{sp.start_pos, sp.n_tokens, sp.sha256});
        }
        pfx_ptr = &pfx_spans;
    }
    for (int s = 0; s < 3; ++s) out_keys[size_t(s)].reserve(size_t(n_r2));
    out_keys[3].reserve(size_t(n_r1));
    PrefixHash128 h = PrefixHash128::seed();
    for (int b = 0; b < n_r1 * 32; ++b) {
        const int blk_start = b * PrefixKvLayout::kBlockTokens;
        h = PrefixHash128::advance_range(h, prefix_tokens + blk_start, blk_start,
                                         PrefixKvLayout::kBlockTokens, pfx_ptr);
        const int done_b = b + 1;
        if ((done_b & 31) == 0) {
            const int pg1 = (done_b >> 5) - 1;
            if (pg1 < KvGeometry::kMaxPages) {
                out_keys[3].push_back(SharedIdxPageKey{h.h1, h.h2, int8_t(3), int16_t(pg1)});
            }
        }
        if ((done_b & 63) == 0) {
            const int pg2 = (done_b >> 6) - 1;
            if (pg2 < KvGeometry::kMaxPages) {
                for (int s = 0; s < 3; ++s) {
                    out_keys[size_t(s)].push_back(SharedIdxPageKey{h.h1, h.h2, int8_t(s), int16_t(pg2)});
                }
            }
        }
    }
}

template <class Fn>
void run_parallel_layers(int n_layers, Fn&& fn) {
    if (n_layers <= 6) {
        fn(0, n_layers);
        return;
    }
    constexpr int kThreads = 4;
    const int per = (n_layers + kThreads - 1) / kThreads;
    std::thread workers[kThreads - 1];
    for (int ti = 0; ti < kThreads - 1; ++ti) {
        const int a = std::min(n_layers, (ti + 1) * per);
        const int b = std::min(n_layers, a + per);
        workers[ti] = std::thread(fn, a, b);
    }
    fn(0, std::min(n_layers, per));
    for (int ti = 0; ti < kThreads - 1; ++ti) workers[ti].join();
}

struct HbmSeg {
    const DeviceBuffer* buf = nullptr;
    uint64_t off = 0;
    uint64_t bytes = 0;
};

std::vector<HbmSeg> build_prefix_tail_hbm_segs(const Dsv41KvCache& kv, int slot,
                                               int prefix_len, bool full_40l,
                                               bool include_cmp = true,
                                               bool include_idx = true) {
    const DeviceBuffer* arena = kv.arena.get();
    const uint64_t base = arena->address();
    const uint64_t mtp_win_b = kv.mtp_win_slot_bytes();
    const uint64_t st_b = kv.comp_state_slot_bytes();
    std::vector<HbmSeg> segs;
    segs.reserve(64);
    if (full_40l) {
        for (int m = 0; m < Dsv41KvCache::kNumMtpLayers; ++m) {
            segs.push_back({arena, kv.mtp_win_addr(m, slot) - base, mtp_win_b});
        }
    }
    for (int s = 0; s < 4; ++s) {
        const int ratio = (s < 3) ? 2 : 1;
        const uint64_t c_n = uint64_t((prefix_len + ratio - 1) / ratio);
        const uint64_t cb = std::min<uint64_t>(kv.cmp_slot_bytes(s), align256_u(c_n * kv.cmp_row_bytes()));
        if (include_cmp) {
            if (cb > 0) segs.push_back({arena, kv.cmp_addr(s, slot) - base, cb});
            if (kv.compact_cmp) {
                const uint64_t sb = std::min<uint64_t>(kv.cmp_sc_slot_bytes(s), align256_u(c_n * kv.cmp_sc_row_bytes()));
                if (sb > 0) segs.push_back({arena, kv.cmp_sc_addr(s, slot) - base, sb});
            }
        }
        if (include_idx) {
            if (kv.paged_idx) {
                const DeviceBuffer* pbuf = &kv.idx_pool.buffer();
                const int n_pg = KvGeometry::pages_for_rows(int(c_n));
                // Emit all data page slices first, then all scale page slices (bit-identical wire layout vs unpaged!).
                for (int pg = 0; pg < n_pg; ++pg) {
                    const int phys = kv.idx_pool.phys_frame(s, slot, pg);
                    if (phys < 0 || kv.idx_pool.allocator().is_sink_frame(phys)) {
                        throw std::runtime_error("dsv41: prefix seg paged idx_k frame unmapped or sink (src=" +
                                                 std::to_string(s) + ", slot=" + std::to_string(slot) +
                                                 ", pg=" + std::to_string(pg) + ")");
                    }
                    const uint64_t rows_in_pg = std::min<uint64_t>(
                        uint64_t(KvGeometry::kPageRows), c_n - uint64_t(pg) * uint64_t(KvGeometry::kPageRows));
                    const uint64_t db = std::min<uint64_t>(
                        uint64_t(KvGeometry::kPageDataB), align256_u(rows_in_pg * kv.idx_row_bytes()));
                    if (db > 0) segs.push_back({pbuf, kv.idx_pool.frame_data_off(phys), db});
                }
                if (kv.compact_idx) {
                    for (int pg = 0; pg < n_pg; ++pg) {
                        const int phys = kv.idx_pool.phys_frame(s, slot, pg);
                        const uint64_t rows_in_pg = std::min<uint64_t>(
                            uint64_t(KvGeometry::kPageRows), c_n - uint64_t(pg) * uint64_t(KvGeometry::kPageRows));
                        const uint64_t sb = std::min<uint64_t>(
                            uint64_t(KvGeometry::kPageScB), align256_u(rows_in_pg * kv.idx_sc_row_bytes()));
                        if (sb > 0) segs.push_back({pbuf, kv.idx_pool.frame_sc_off(phys), sb});
                    }
                }
            } else {
                const uint64_t ib = std::min<uint64_t>(kv.idx_slot_bytes(s), align256_u(c_n * kv.idx_row_bytes()));
                if (ib > 0) segs.push_back({arena, kv.idx_addr(s, slot) - base, ib});
                if (kv.compact_idx) {
                    const uint64_t isb = std::min<uint64_t>(kv.idx_sc_slot_bytes(s), align256_u(c_n * kv.idx_sc_row_bytes()));
                    if (isb > 0) segs.push_back({arena, kv.idx_sc_addr(s, slot) - base, isb});
                }
            }
        }
    }
    for (int s = 0; s < 3; ++s) {
        segs.push_back({arena, kv.comp_kv_addr(s, slot) - base, st_b});
        segs.push_back({arena, kv.comp_sc_addr(s, slot) - base, st_b});
    }
    return segs;
}

std::vector<HbmSeg> build_prefix_full_hbm_segs(const Dsv41KvCache& kv, int slot,
                                               int prefix_len, bool full_40l,
                                               bool include_cmp = true,
                                               bool include_idx = true) {
    const DeviceBuffer* arena = kv.arena.get();
    const uint64_t base = arena->address();
    const uint64_t win_b = kv.win_slot_bytes();
    const uint64_t win_sc_b = kv.win_sc_slot_bytes();
    const int n_win_layers = full_40l ? Dsv41KvCache::kNumLayers : 21;
    std::vector<HbmSeg> segs;
    segs.reserve(128);
    for (int l = 0; l < n_win_layers; ++l) {
        segs.push_back({arena, kv.win_addr(l, slot) - base, win_b});
        if (kv.compact_win) {
            segs.push_back({arena, kv.win_sc_addr(l, slot) - base, win_sc_b});
        }
    }
    auto tail = build_prefix_tail_hbm_segs(kv, slot, prefix_len, full_40l, include_cmp, include_idx);
    segs.insert(segs.end(), tail.begin(), tail.end());
    return segs;
}

}  // namespace

void Dsv41Engine::ensure_prefix_stage_bufs(bool double_buf) {
    constexpr uint64_t kStageBytes = 16ull << 20;
    if (!prefix_stage_buf_[0]) {
        prefix_stage_buf_[0] = std::make_unique<HostBuffer>(dev_, kStageBytes);
        prefix_stage_ev_[0] = std::make_unique<Event>(dev_);
    }
    if (double_buf && !prefix_stage_buf_[1]) {
        prefix_stage_buf_[1] = std::make_unique<HostBuffer>(dev_, kStageBytes);
        prefix_stage_ev_[1] = std::make_unique<Event>(dev_);
    }
}

void Dsv41Engine::ensure_prefix_devva_stage_bufs() {
    if (prefix_devva_init_tried_) return;
    prefix_devva_init_tried_ = true;
    constexpr uint64_t kStageBytes = 16ull << 20;
    try {
        auto pool = std::make_unique<PrefixDevVaSlabPool>();
        PrefixDevVaSlabPool::Config cfg;
        cfg.block_bytes = kStageBytes;
        cfg.ram_budget_bytes = 2ull * kStageBytes;
        cfg.max_slots_per_slab = 1u;
        cfg.map_host_pcie = [this](void* ptr, size_t n) { return rt_.map_host_pcie(ptr, n); };
        cfg.unmap_host_pcie = [this](uint64_t va) { rt_.unmap_host_pcie(va); };
        pool->init(cfg);
        auto s0 = pool->acquire_fixed_slab(kStageBytes);
        auto s1 = pool->acquire_fixed_slab(kStageBytes);
        if (s0.dev_va == 0ull || s1.dev_va == 0ull) {
            pool->release_all();
            return;
        }
        prefix_devva_ptr_[0] = s0.host_ptr;
        prefix_devva_va_[0] = s0.dev_va;
        prefix_devva_ptr_[1] = s1.host_ptr;
        prefix_devva_va_[1] = s1.dev_va;
        prefix_devva_pool_ = std::move(pool);
    } catch (...) {
        prefix_devva_ptr_[0] = prefix_devva_ptr_[1] = nullptr;
        prefix_devva_va_[0] = prefix_devva_va_[1] = 0ull;
        prefix_devva_pool_.reset();
    }
}

namespace {

void hash_file_sample_into(const std::string& path, uint64_t& a, uint64_t& b) noexcept {
    auto mix = [&](uint64_t v) noexcept {
        const uint64_t x = v + 0x9e3779b97f4a7c15ull;
        a = (a ^ x) * 0xbf58476d1ce4e5b9ull;
        a ^= (a >> 30);
        b = (b + (x ^ (b >> 27))) * 0x94d049bb133111ebull;
        b ^= (b >> 31);
    };
    if (path.empty()) return;
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return;
    struct stat st{};
    if (::fstat(fd, &st) == 0 && st.st_size > 0) {
        const uint64_t fsz = uint64_t(st.st_size);
        mix(fsz);
        uint8_t buf[4096];
        const size_t head_n = size_t(std::min<uint64_t>(fsz, sizeof(buf)));
        const ssize_t r1 = ::pread(fd, buf, head_n, 0);
        if (r1 > 0) {
            mix(PrefixHash128::checksum64(buf, size_t(r1)));
            mix(uint64_t(PrefixHash128::crc32(buf, size_t(r1))));
        }
        if (fsz > sizeof(buf)) {
            const off_t tail_off = off_t(fsz - sizeof(buf));
            const ssize_t r2 = ::pread(fd, buf, sizeof(buf), tail_off);
            if (r2 > 0) {
                mix(PrefixHash128::checksum64(buf, size_t(r2)));
                mix(uint64_t(PrefixHash128::crc32(buf, size_t(r2))));
            }
        }
    }
    ::close(fd);
}

}  // namespace

PrefixHash128 Dsv41Engine::prefix_model_fingerprint() const {
    if (cached_prefix_fp_ready_) return cached_prefix_fp_;
    uint64_t a = 0x47324d4d4f444650ull;  // "G2MMODFP"
    uint64_t b = 0x243f6a8885a308d3ull;
    auto mix = [&](uint64_t v) noexcept {
        const uint64_t x = v + 0x9e3779b97f4a7c15ull;
        a = (a ^ x) * 0xbf58476d1ce4e5b9ull;
        a ^= (a >> 30);
        b = (b + (x ^ (b >> 27))) * 0x94d049bb133111ebull;
        b ^= (b >> 31);
    };
    // 1. Model architecture & KV geometry constants
    mix(uint64_t(Dsv41KvCache::kNumLayers));
    mix(uint64_t(kDim));
    mix(uint64_t(kHeadDim));
    mix(uint64_t(kIdxDim));
    mix(uint64_t(kVocab));
    // 2. Topology & numerical precision flags (prevents cross-topology / cross-quant cache poisoning)
    mix(uint64_t(cfg_.world_size));
    mix(uint64_t(tp_size_));
    mix(uint64_t(dp_groups_));
    uint64_t flags = 0;
    if (is_dp2_tp4()) flags |= (1ull << 0);
    if (use_tp4_dense_) flags |= (1ull << 1);
    if (use_tp4_moe_) flags |= (1ull << 2);
    if (use_tp8_moe_) flags |= (1ull << 3);
    if (use_hbm_fp8_moe_) flags |= (1ull << 4);
    if (use_sram_fp8_moe_) flags |= (1ull << 5);
    if (use_moe_fp8_143_) flags |= (1ull << 6);
    if (use_moe_w2_hilo_) flags |= (1ull << 7);
    if (use_hcl_fp32_) flags |= (1ull << 8);
    if (use_hbm_bf16_dense_) flags |= (1ull << 9);
    if (use_hbm_fp8_dense_) flags |= (1ull << 10);
    if (use_hbm_fp8_dense_hilo_) flags |= (1ull << 11);
    if (use_fp8_shared_expert_) flags |= (1ull << 12);
    if (use_fp8_wqa_) flags |= (1ull << 13);
    if (use_fp8_wkv_) flags |= (1ull << 14);
    if (cfg_.kv_quant_sim) flags |= (1ull << 15);
    if (kv_.compact_cmp) flags |= (1ull << 16);
    if (kv_.compact_idx) flags |= (1ull << 17);
    if (kv_.compact_win) flags |= (1ull << 18);
    if (use_prefix_compact_swa_) flags |= (1ull << 19);
    if (bias_vl_loaded()) flags |= (1ull << 20);
    if (use_hbm_fp8_dense_ && (pf_hilo_mask_ & 63) != 63) flags |= (uint64_t((~pf_hilo_mask_) & 63) << 21);
    if (use_pf_w2_1pass_) flags |= (1ull << 27);
    mix(flags);
    mix(uint64_t(hbm_fp8_layers_));
    if (layer_wht64_mask_ != 0ull) {
        mix((layer_wht_rot_ == WhtRotBlockSize::Wht32) ? 0x5748543332ull : 0x5748543634ull);  // "WHT32" / "WHT64"
        mix(layer_wht64_mask_);
    }
    if (use_sym_dense_hilo_) {
        mix(0x4448494c4full);  // "DHILO"
        mix(PrefixHash128::checksum64(layer_hilo_mask_.data(), layer_hilo_mask_.size()));
    }
    if (!sq_calib_sha256_.empty()) {
        mix(0x535143414cull);  // "SQCAL"
        mix(PrefixHash128::checksum64(sq_calib_sha256_.data(), sq_calib_sha256_.size()));
    }
    if (cfg_.epilogue_f8_fuse) {
        mix(0x4550494638ull);  // "EPIF8"
    }
    // 3. Weight pack header JSON, sizes, and head/tail content samples (independent of rank)
    if (shared_w_) {
        const auto& hj = shared_w_->header_json();
        mix(shared_w_->data_bytes());
        if (!hj.empty()) {
            mix(PrefixHash128::checksum64(hj.data(), hj.size()));
            mix(uint64_t(PrefixHash128::crc32(hj.data(), hj.size())));
        }
        hash_file_sample_into(shared_w_->path(), a, b);
    }
    hash_file_sample_into(cfg_.weight_dir + "/dsv41_ep8_r0.g2w", a, b);
    hash_file_sample_into(cfg_.engram_meta_path, a, b);
    hash_file_sample_into(cfg_.ckpt_dir + "/tokenizer.json", a, b);
    if (!cfg_.bias_vl_path.empty()) {
        hash_file_sample_into(cfg_.bias_vl_path, a, b);
    }
    if (a == 0ull && b == 0ull) a = 1ull;
    cached_prefix_fp_ = {a, b};
    cached_prefix_fp_ready_ = true;
    return cached_prefix_fp_;
}

PrefixKvLayout Dsv41Engine::prefix_kv_layout() const {
    PrefixKvLayout l = PrefixKvLayout::make(kv_.compact_cmp, kv_.compact_idx, kv_.compact_win,
                                            use_prefix_compact_swa_, host_kv_.enabled());
    l.model_fingerprint = prefix_model_fingerprint();
    return l;
}

void Dsv41Engine::warm_prefix_stage_bufs() {
    ensure_prefix_stage_bufs(true);
}

void Dsv41Engine::arm_interior_swa_capture(const std::vector<int>& positions) {
    interior_cap_pos_ = positions;
    interior_captures_.clear();
}

std::vector<InteriorSwaCapture> Dsv41Engine::take_interior_swa_captures() {
    interior_cap_pos_.clear();
    return std::move(interior_captures_);
}

std::vector<std::pair<uint64_t, uint64_t>> Dsv41Engine::build_prefix_segments(int slot, int prefix_len, bool full_40l) const {
    auto hsegs = build_prefix_full_hbm_segs(kv_, slot, prefix_len, full_40l, /*include_cmp=*/true, /*include_idx=*/!kv_.paged_idx);
    std::vector<std::pair<uint64_t, uint64_t>> segs;
    segs.reserve(hsegs.size());
    for (const auto& s : hsegs) segs.emplace_back(s.off, s.bytes);
    return segs;
}

void Dsv41Engine::copy_kv_slot(int src_slot, int dst_slot, int seq_len) {
    drain_c1_commit();
    drain_pf_lookahead();
    if (src_slot == dst_slot) return;
    if (dst_slot == 0) c1_deferred_ingest_pending_ = false;
    if (kv_.index_mirror && idx_mirror_slot_ == dst_slot) {
        idx_mirror_slot_ = -1;
    }
    const bool inc_cmp = !host_kv_.enabled();
    const bool inc_idx = !kv_.paged_idx;
    const auto src_segs = build_prefix_full_hbm_segs(kv_, src_slot, seq_len, /*full_40l=*/true, inc_cmp, inc_idx);
    const auto dst_segs = build_prefix_full_hbm_segs(kv_, dst_slot, seq_len, /*full_40l=*/true, inc_cmp, inc_idx);
    if (!src_segs.empty()) {
        std::vector<uint64_t> sa, da, sz;
        sa.reserve(src_segs.size());
        da.reserve(src_segs.size());
        sz.reserve(src_segs.size());
        for (size_t i = 0; i < src_segs.size(); ++i) {
            if (src_segs[i].bytes == 0ull) continue;
            sa.push_back(src_segs[i].buf->address() + src_segs[i].off);
            da.push_back(dst_segs[i].buf->address() + dst_segs[i].off);
            sz.push_back(src_segs[i].bytes);
        }
        if (!sa.empty()) {
            syn_st_.copy_d2d_multi(sa.data(), da.data(), sz.data(), sa.size());
        }
    }
    if (kv_.paged_idx) {
        if (!kv_.idx_pool.copy_slot_pages(rt_, syn_st_, src_slot, dst_slot, seq_len)) {
            if (host_kv_.enabled()) {
                if (host_kv_.solo_owner_slot() >= 0) {
                    host_kv_.ensure_slot_region(rt_, syn_st_, kv_, host_kv_.solo_owner_slot(), KvHbmRegion::Decode);
                }
                if (host_kv_.stage_owner_slot() >= 0 &&
                    host_kv_.stage_owner_slot() != src_slot &&
                    host_kv_.stage_owner_slot() != dst_slot) {
                    host_kv_.ensure_slot_region(rt_, syn_st_, kv_, host_kv_.stage_owner_slot(), KvHbmRegion::Decode);
                }
            }
            if (!kv_.idx_pool.copy_slot_pages(rt_, syn_st_, src_slot, dst_slot, seq_len)) {
                throw std::runtime_error("dsv41: copy_kv_slot paged idx_k pool exhausted");
            }
        }
        // P0-8: Invalidate destination Route 1C sidecar pages copied into dst_slot.
        for (int s = 0; s < 4; ++s) {
            const int ratio = (s < 3) ? 2 : 1;
            r1c_invalidate_slot_pages(s, dst_slot, 0, (seq_len + ratio - 1) / ratio);
        }
    }
    comp_hist_[size_t(dst_slot)] = comp_hist_[size_t(src_slot)];
    if (seq_len >= 0 && int(comp_hist_[size_t(dst_slot)].size()) > seq_len) {
        comp_hist_[size_t(dst_slot)].resize(size_t(seq_len));
    }
    if (host_kv_.enabled()) host_kv_.copy_slot(rt_, syn_st_, kv_, src_slot, dst_slot, seq_len);
    set_slot_kv_seq_len(dst_slot, seq_len);
}

void Dsv41Engine::snapshot_kv_prefix(int slot, int prefix_len, int replay_min_pos, bool full_40l, PrefixKvSnapshot& out) {
    drain_c1_commit();
    constexpr uint64_t kStageBytes = 16ull << 20;
    const bool use_pinner = true;
    ensure_prefix_stage_bufs(use_pinner);
    ensure_prefix_devva_stage_bufs();

    const uint64_t arena_base = kv_.arena->address();
    const int n_win_layers = full_40l ? Dsv41KvCache::kNumLayers : 21;
    const int n_win_act = use_prefix_compact_swa_ ? std::min(134, std::max(0, prefix_len)) : 0;
    const uint64_t win_compact_bytes =
        uint64_t(n_win_layers) * uint64_t(n_win_act) * uint64_t(compact_kv::kSwaRowBytes);
    const auto segs = use_prefix_compact_swa_
                          ? build_prefix_tail_hbm_segs(kv_, slot, prefix_len, full_40l)
                          : build_prefix_full_hbm_segs(kv_, slot, prefix_len, full_40l);
    uint64_t tail_bytes = 0;
    for (const auto& sg : segs) tail_bytes += sg.bytes;
    out.prefix_len = prefix_len;
    out.replay_min_pos = replay_min_pos;
    out.full_40l = full_40l;
    out.data.resize(win_compact_bytes + tail_bytes);

    // Step 2.3: Batch all n_win_layers SWA downloads into 16 MiB stage buf (1 sync instead of 40!)
    if (use_prefix_compact_swa_ && n_win_act > 0) {
        const uint64_t win_b = kv_.win_slot_bytes();
        const uint64_t win_sc_b = kv_.compact_win ? kv_.win_sc_slot_bytes() : 0ull;
        const uint64_t layer_raw = win_b + win_sc_b;
        for (int l = 0; l < n_win_layers; ++l) {
            const uint64_t off = uint64_t(l) * layer_raw;
            syn_st_.download(*kv_.arena, kv_.win_addr(l, slot) - arena_base, *prefix_stage_buf_[0], off, win_b);
            if (kv_.compact_win) {
                syn_st_.download(*kv_.arena, kv_.win_sc_addr(l, slot) - arena_base, *prefix_stage_buf_[0], off + win_b, win_sc_b);
            }
        }
        syn_st_.synchronize();
        const uint8_t* st_base = prefix_stage_buf_[0]->as<uint8_t>();
        run_parallel_layers(n_win_layers, [&](int l0, int l1) {
            for (int l = l0; l < l1; ++l) {
                const uint8_t* st_ptr = st_base + uint64_t(l) * layer_raw;
                uint8_t* dst_layer = out.data.data() + uint64_t(l) * uint64_t(n_win_act) * uint64_t(compact_kv::kSwaRowBytes);
                for (int i = 0; i < n_win_act; ++i) {
                    const int ring = (prefix_len - n_win_act + i) & (kWinCap - 1);
                    uint8_t* dst_row = dst_layer + uint64_t(i) * uint64_t(compact_kv::kSwaRowBytes);
                    if (kv_.compact_win) {
                        std::memcpy(dst_row, st_ptr + uint64_t(ring) * kHeadDim, kHeadDim);
                        std::memcpy(dst_row + kHeadDim, st_ptr + win_b + uint64_t(ring) * 16ull, 16ull);
                    } else {
                        const uint16_t* bf16_row = reinterpret_cast<const uint16_t*>(st_ptr + uint64_t(ring) * kHeadDim * 2ull);
                        compact_kv::pack_swa_row_g32(bf16_row, dst_row);
                    }
                }
            }
        });
    }

    if (!use_pinner) {
        uint64_t out_off = win_compact_bytes, st_off = 0;
        auto flush_stage = [&]() {
            if (st_off == 0) return;
            syn_st_.synchronize();
            std::memcpy(out.data.data() + out_off, prefix_stage_buf_[0]->as<uint8_t>(), st_off);
            out_off += st_off;
            st_off = 0;
        };
        for (const auto& sg : segs) {
            uint64_t pos = 0;
            while (pos < sg.bytes) {
                if (st_off == kStageBytes) flush_stage();
                const uint64_t chunk = std::min(sg.bytes - pos, kStageBytes - st_off);
                syn_st_.download(*sg.buf, sg.off + pos, *prefix_stage_buf_[0], st_off, chunk);
                st_off += chunk;
                pos += chunk;
            }
        }
        flush_stage();
        if (host_kv_.enabled()) {
            host_kv_.snapshot_slot(slot, prefix_len, out.host_cmp_data);
        } else {
            out.host_cmp_data.clear();
        }
        return;
    }

    // Double-buffered pinned HostBuffer pool: overlaps PCIe D2H of batch i+1 with host memcpy of batch i!
    int cur = 0;
    uint64_t st_off = 0, queued_off = win_compact_bytes;
    int prev = -1;
    uint64_t prev_off = 0, prev_bytes = 0;
    auto drain_prev = [&]() {
        if (prev < 0) return;
        prefix_stage_ev_[prev]->synchronize();
        std::memcpy(out.data.data() + prev_off, prefix_stage_buf_[prev]->as<uint8_t>(), prev_bytes);
        prev = -1;
    };
    auto submit_cur = [&]() {
        if (st_off == 0) return;
        prefix_stage_ev_[cur]->record(syn_st_);
        drain_prev();
        prev = cur;
        prev_off = queued_off;
        prev_bytes = st_off;
        queued_off += st_off;
        st_off = 0;
        cur ^= 1;
    };
    for (const auto& sg : segs) {
        uint64_t pos = 0;
        while (pos < sg.bytes) {
            if (st_off == kStageBytes) submit_cur();
            const uint64_t chunk = std::min(sg.bytes - pos, kStageBytes - st_off);
            syn_st_.download(*sg.buf, sg.off + pos, *prefix_stage_buf_[cur], st_off, chunk);
            st_off += chunk;
            pos += chunk;
        }
    }
    submit_cur();
    drain_prev();
    if (host_kv_.enabled()) {
        host_kv_.snapshot_slot(slot, prefix_len, out.host_cmp_data);
    } else {
        out.host_cmp_data.clear();
    }
}

void Dsv41Engine::restore_kv_prefix(int slot, const PrefixKvSnapshot& snap, const std::vector<int32_t>& prefix_tokens) {
    drain_c1_commit();
    drain_pf_lookahead();
    if (slot == 0) c1_deferred_ingest_pending_ = false;
    if (c6_journal_.active && c6_journal_.slot == slot) {
        c6_journal_.active = false;
        ++c6_journal_.rounds_rolled_back;
    }
    if (kv_.index_mirror && idx_mirror_slot_ == slot) {
        idx_mirror_slot_ = -1;
    }
    if (host_kv_.enabled()) {
        host_kv_.reset_slot(slot, &kv_);
    }
    if (kv_.paged_idx) {
        const int saved_res = kv_.idx_pool.allocator().reserved_pages_of(slot);
        kv_.idx_pool.release_slot(&rt_, syn_st_, slot);
        if (saved_res > 0) (void)kv_.idx_pool.allocator_mut().reserve_pages(slot, saved_res);
        if (!ensure_idx_mapped(slot, snap.prefix_len)) {
            throw std::runtime_error("dsv41: paged idx_k pool exhausted in restore_kv_prefix");
        }
    }
    constexpr uint64_t kStageBytes = 16ull << 20;
    const bool use_pinner = true;
    ensure_prefix_stage_bufs(use_pinner);

    const uint64_t arena_base = kv_.arena->address();
    const int n_win_layers = snap.full_40l ? Dsv41KvCache::kNumLayers : 21;
    const int n_win_act = use_prefix_compact_swa_ ? std::min(134, std::max(0, snap.prefix_len)) : 0;
    const uint64_t win_compact_bytes =
        uint64_t(n_win_layers) * uint64_t(n_win_act) * uint64_t(compact_kv::kSwaRowBytes);
    const auto segs = use_prefix_compact_swa_
                          ? build_prefix_tail_hbm_segs(kv_, slot, snap.prefix_len, snap.full_40l)
                          : build_prefix_full_hbm_segs(kv_, slot, snap.prefix_len, snap.full_40l);
    uint64_t tail_bytes = 0;
    for (const auto& sg : segs) tail_bytes += sg.bytes;
    if (win_compact_bytes + tail_bytes != snap.data.size() || int(prefix_tokens.size()) < snap.prefix_len) {
        throw std::runtime_error("dsv41: prefix cache snapshot size mismatch");
    }

    int cur = 0;
    bool in_flight[2] = {false, false};

    // Step 2.3: Batch all n_win_layers SWA uploads into 16 MiB stage buf[0] (0 extra syncs via double-buffer overlap!)
    if (use_prefix_compact_swa_ && n_win_act > 0) {
        const uint64_t win_b = kv_.win_slot_bytes();
        const uint64_t win_sc_b = kv_.compact_win ? kv_.win_sc_slot_bytes() : 0ull;
        const uint64_t layer_raw = win_b + win_sc_b;
        uint8_t* st_base = prefix_stage_buf_[0]->as<uint8_t>();
        run_parallel_layers(n_win_layers, [&](int l0, int l1) {
            for (int l = l0; l < l1; ++l) {
                uint8_t* st_ptr = st_base + uint64_t(l) * layer_raw;
                std::memset(st_ptr, 0, layer_raw);
                const uint8_t* src_layer =
                    snap.data.data() + uint64_t(l) * uint64_t(n_win_act) * uint64_t(compact_kv::kSwaRowBytes);
                for (int i = 0; i < n_win_act; ++i) {
                    const int ring = (snap.prefix_len - n_win_act + i) & (kWinCap - 1);
                    const uint8_t* src_row = src_layer + uint64_t(i) * uint64_t(compact_kv::kSwaRowBytes);
                    if (kv_.compact_win) {
                        std::memcpy(st_ptr + uint64_t(ring) * kHeadDim, src_row, kHeadDim);
                        std::memcpy(st_ptr + win_b + uint64_t(ring) * 16ull, src_row + kHeadDim, 16ull);
                    } else {
                        uint16_t* bf16_row = reinterpret_cast<uint16_t*>(st_ptr + uint64_t(ring) * kHeadDim * 2ull);
                        compact_kv::unpack_swa_row_g32(src_row, bf16_row);
                    }
                }
            }
        });
        for (int l = 0; l < n_win_layers; ++l) {
            const uint64_t off = uint64_t(l) * layer_raw;
            syn_st_.upload(*prefix_stage_buf_[0], off, *kv_.arena, kv_.win_addr(l, slot) - arena_base, win_b);
            if (kv_.compact_win) {
                syn_st_.upload(*prefix_stage_buf_[0], off + win_b, *kv_.arena, kv_.win_sc_addr(l, slot) - arena_base, win_sc_b);
            }
        }
        if (use_pinner) {
            prefix_stage_ev_[0]->record(syn_st_);
            in_flight[0] = true;
            cur = 1;
        } else {
            syn_st_.synchronize();
        }
    }

    size_t seg_idx = 0;
    uint64_t seg_pos = 0, in_off = win_compact_bytes;
    while (seg_idx < segs.size()) {
        if (use_pinner && in_flight[cur]) {
            prefix_stage_ev_[cur]->synchronize();
            in_flight[cur] = false;
        }
        const uint64_t rem_all = uint64_t(snap.data.size()) - in_off;
        const uint64_t batch = std::min(kStageBytes, rem_all);
        std::memcpy(prefix_stage_buf_[cur]->as<uint8_t>(), snap.data.data() + in_off, batch);
        uint64_t st_off = 0;
        while (st_off < batch) {
            const auto& sg = segs[seg_idx];
            const uint64_t chunk = std::min(sg.bytes - seg_pos, batch - st_off);
            syn_st_.upload(*prefix_stage_buf_[cur], st_off, *sg.buf, sg.off + seg_pos, chunk);
            st_off += chunk;
            seg_pos += chunk;
            if (seg_pos == sg.bytes) {
                ++seg_idx;
                seg_pos = 0;
            }
        }
        if (use_pinner) {
            prefix_stage_ev_[cur]->record(syn_st_);
            in_flight[cur] = true;
            cur ^= 1;
        } else {
            syn_st_.synchronize();
        }
        in_off += batch;
    }
    comp_hist_[size_t(slot)].clear();
    engram_->push_tokens(comp_hist_[size_t(slot)], 0, prefix_tokens.data(), snap.prefix_len);
    if (use_pinner) syn_st_.synchronize();
    if (host_kv_.enabled()) {
        host_kv_.restore_slot(rt_, syn_st_, kv_, slot, snap.prefix_len,
                              snap.host_cmp_data.data(), snap.host_cmp_data.size());
    }
    set_slot_kv_seq_len(slot, snap.prefix_len);
}

void Dsv41Engine::snapshot_kv_radix(int slot, int prefix_len, bool full_40l,
                                    int first_block, int num_blocks, uint8_t* const* block_ptrs,
                                    uint8_t* ckpt_dst, size_t ckpt_bytes, bool save_ckpt,
                                    const int32_t* prefix_tokens) {
    drain_c1_commit();
    // Phase 6 W2.3 (Gaudi2-dsv41 010d8c6): explicit end_pos <= seq_len & SWA ring margin check!
    // When compact-SWA is active, snapshot exports kSwaActRows=134 rows -> safe headroom is 256 - 134 = 122
    // (otherwise full 256-slot ring preserves 128-row active SWA window -> headroom 256 - 128 = 128).
    {
        const int live_len = slot_kv_seq_len(slot);
        const int req_swa_rows = use_prefix_compact_swa_ ? PrefixKvLayout::kSwaActRows : kWinSize;
        const auto bnd = validate_kv_export_bounds(prefix_len, live_len, cfg_.max_seq_len,
                                                   PrefixKvLayout::kBlockTokens, kWinCap, req_swa_rows);
        if (!bnd.ok) {
            throw std::runtime_error(std::string("dsv41: snapshot_kv_radix bounds check failed (") +
                                     bnd.reason + ", end_pos=" + std::to_string(prefix_len) +
                                     ", seq_len=" + std::to_string(live_len) + ")");
        }
    }
    constexpr uint64_t kStageBytes = 16ull << 20;
    const bool use_pinner = true;
    ensure_prefix_stage_bufs(use_pinner);

    const PrefixKvLayout layout = prefix_kv_layout();
    const uint64_t expect_ckpt_b = layout.ckpt_bytes(prefix_len, full_40l);
    if ((save_ckpt && (!ckpt_dst || ckpt_bytes != expect_ckpt_b)) ||
        prefix_len < PrefixKvLayout::kBlockTokens || (prefix_len & 1) != 0) {
        throw std::runtime_error("dsv41: snapshot_kv_radix invalid arguments/size");
    }
    const int total_full_blocks = prefix_len / PrefixKvLayout::kBlockTokens;
    const int tail_tokens = save_ckpt ? (prefix_len % PrefixKvLayout::kBlockTokens) : 0;
    if (first_block < 0 || num_blocks < 0 || first_block + num_blocks > total_full_blocks) {
        throw std::runtime_error("dsv41: snapshot_kv_radix block range out of bounds");
    }
    auto register_cow_pages = [&]() {
        if (kv_.paged_idx && prefix_tokens != nullptr && prefix_len >= 8192) {
            std::array<std::vector<SharedIdxPageKey>, 4> pkeys;
            compute_full_idx_page_keys(prefix_tokens, prefix_len, pkeys, active_vl_spans_);
            for (int s = 0; s < 4; ++s) {
                for (const auto& key : pkeys[size_t(s)]) {
                    (void)kv_.idx_pool.register_shared_page(s, slot, key.page_idx, key);
                }
            }
        }
    };
    if (!save_ckpt && num_blocks == 0) {
        register_cow_pages();
        return;
    }

    const uint64_t arena_base = kv_.arena->address();
    const int n_win_layers = full_40l ? Dsv41KvCache::kNumLayers : 21;
    const int n_win_act = use_prefix_compact_swa_ ? std::min(PrefixKvLayout::kSwaActRows, prefix_len) : 0;
    const uint64_t win_b = kv_.win_slot_bytes();
    const uint64_t win_sc_b = kv_.compact_win ? kv_.win_sc_slot_bytes() : 0ull;
    const uint64_t win_layer_raw = win_b + win_sc_b;
    const bool partial_win_dma = use_prefix_compact_swa_ && !kv_.compact_win && n_win_act > 0;
    const uint64_t win_row_bf16_b = uint64_t(kHeadDim) * 2ull;
    const uint64_t win_layer_stage_b = partial_win_dma ? (uint64_t(n_win_act) * win_row_bf16_b) : win_layer_raw;
    const int win_ring0 = partial_win_dma ? ((prefix_len - n_win_act) & (kWinCap - 1)) : 0;
    const int win_len1 = partial_win_dma ? std::min(n_win_act, kWinCap - win_ring0) : 0;
    const int win_len2 = partial_win_dma ? (n_win_act - win_len1) : 0;
    const uint64_t mtp_slot_b = kv_.mtp_win_slot_bytes();
    const uint64_t all_mtp_b = full_40l ? (uint64_t(Dsv41KvCache::kNumMtpLayers) * mtp_slot_b) : 0ull;
    const uint64_t st_b = kv_.comp_state_slot_bytes();
    const uint64_t all_st_b = 6ull * st_b;

    // 1. Batch ONLY active 134 win_kv rows (47.7% less PCIe D2H!) + [mtp_win_kv] + comp_state into prefix_stage_buf_[0]!
    uint64_t mtp_stage_off = 0;
    uint64_t st_stage_off = 0;
    if (save_ckpt) {
        uint64_t meta_off = 0;
        for (int l = 0; l < n_win_layers; ++l) {
            if (partial_win_dma) {
                const uint64_t wbase = kv_.win_addr(l, slot) - arena_base;
                const uint64_t b1 = uint64_t(win_len1) * win_row_bf16_b;
                syn_st_.download(*kv_.arena, wbase + uint64_t(win_ring0) * win_row_bf16_b, *prefix_stage_buf_[0], meta_off, b1);
                if (win_len2 > 0) {
                    syn_st_.download(*kv_.arena, wbase, *prefix_stage_buf_[0], meta_off + b1, uint64_t(win_len2) * win_row_bf16_b);
                }
            } else {
                syn_st_.download(*kv_.arena, kv_.win_addr(l, slot) - arena_base, *prefix_stage_buf_[0], meta_off, win_b);
                if (kv_.compact_win) {
                    syn_st_.download(*kv_.arena, kv_.win_sc_addr(l, slot) - arena_base, *prefix_stage_buf_[0], meta_off + win_b, win_sc_b);
                }
            }
            meta_off += win_layer_stage_b;
        }
        mtp_stage_off = meta_off;
        if (full_40l) {
            for (int m = 0; m < Dsv41KvCache::kNumMtpLayers; ++m) {
                syn_st_.download(*kv_.arena, kv_.mtp_win_addr(m, slot) - arena_base, *prefix_stage_buf_[0], meta_off, mtp_slot_b);
                meta_off += mtp_slot_b;
            }
        }
        st_stage_off = meta_off;
        for (int s = 0; s < 3; ++s) {
            syn_st_.download(*kv_.arena, kv_.comp_kv_addr(s, slot) - arena_base, *prefix_stage_buf_[0], meta_off, st_b);
            meta_off += st_b;
            syn_st_.download(*kv_.arena, kv_.comp_sc_addr(s, slot) - arena_base, *prefix_stage_buf_[0], meta_off, st_b);
            meta_off += st_b;
        }
        prefix_stage_ev_[0]->record(syn_st_);
    }

    const auto blk_slice = layout.global_slice(PrefixKvLayout::kBlockTokens);
    const auto tail_slice = layout.global_slice(tail_tokens);
    const uint64_t win_out_b = layout.win_bytes(prefix_len, full_40l);
    uint8_t* mtp_dst = save_ckpt ? (ckpt_dst + win_out_b) : nullptr;
    uint8_t* st_dst = save_ckpt ? (mtp_dst + all_mtp_b) : nullptr;
    uint8_t* tail_dst = save_ckpt ? (st_dst + all_st_b) : nullptr;

    // 2. Build HBM global KV download operations (coalesced contiguous ranges across new blocks + tail!)
    struct DownItem {
        const DeviceBuffer* dev_buf;
        uint64_t hbm_off;
        uint64_t dma_len;
        uint64_t st_off;
        bool is_tail;
        int k_begin;
        int k_count;
        uint64_t blk_sub_off;
        uint64_t blk_bytes;
        uint64_t tail_sub_off;
        uint64_t tail_exact_bytes;
    };
    struct DownBatch {
        std::vector<DownItem> items;
    };
    std::vector<DownBatch> batches;

    if (num_blocks > 0 || tail_tokens > 0) {
        struct TensorSpec {
            const DeviceBuffer* dev_buf;
            uint64_t hbm_base_off;
            uint64_t slot_bytes;
            uint64_t row_bytes;
            int ratio;
            uint64_t blk_sub_off;
            uint64_t tail_sub_off;
            int paged_src;   // >=0 when paged idx_k/idx_sc in IdxPagePool
            bool paged_sc;
        };
        std::vector<TensorSpec> specs;
        specs.reserve(16);
        for (int s = 0; s < 4; ++s) {
            const int ratio = (s < 3) ? 2 : 1;
            if (!host_kv_.enabled()) {
                specs.push_back({kv_.arena.get(), kv_.cmp_addr(s, slot) - arena_base, kv_.cmp_slot_bytes(s),
                                 kv_.cmp_row_bytes(), ratio, blk_slice.cmp_off[s], tail_slice.cmp_off[s], -1, false});
                if (kv_.compact_cmp) {
                    specs.push_back({kv_.arena.get(), kv_.cmp_sc_addr(s, slot) - arena_base, kv_.cmp_sc_slot_bytes(s),
                                     kv_.cmp_sc_row_bytes(), ratio, blk_slice.cmp_sc_off[s], tail_slice.cmp_sc_off[s], -1, false});
                }
            }
            if (kv_.paged_idx) {
                specs.push_back({&kv_.idx_pool.buffer(), 0ull, kv_.idx_slot_bytes(s),
                                 kv_.idx_row_bytes(), ratio, blk_slice.idx_off[s], tail_slice.idx_off[s], s, false});
                if (kv_.compact_idx) {
                    specs.push_back({&kv_.idx_pool.buffer(), 0ull, kv_.idx_sc_slot_bytes(s),
                                     kv_.idx_sc_row_bytes(), ratio, blk_slice.idx_sc_off[s], tail_slice.idx_sc_off[s], s, true});
                }
            } else {
                specs.push_back({kv_.arena.get(), kv_.idx_addr(s, slot) - arena_base, kv_.idx_slot_bytes(s),
                                 kv_.idx_row_bytes(), ratio, blk_slice.idx_off[s], tail_slice.idx_off[s], -1, false});
                if (kv_.compact_idx) {
                    specs.push_back({kv_.arena.get(), kv_.idx_sc_addr(s, slot) - arena_base, kv_.idx_sc_slot_bytes(s),
                                     kv_.idx_sc_row_bytes(), ratio, blk_slice.idx_sc_off[s], tail_slice.idx_sc_off[s], -1, false});
                }
            }
        }

        DownBatch cur_b;
        uint64_t st_used = 0;
        auto flush_batch_plan = [&]() {
            if (!cur_b.items.empty()) {
                batches.push_back(std::move(cur_b));
                cur_b = DownBatch{};
                st_used = 0;
            }
        };
        for (const auto& sp : specs) {
            const uint64_t blk_rows = uint64_t(PrefixKvLayout::kBlockTokens / sp.ratio);
            const uint64_t blk_bytes = blk_rows * sp.row_bytes;  // always multiple of 512 B!
            const int blks_per_pg = KvGeometry::kPageRows / int(blk_rows);  // 64 (r2) or 32 (r1) exact!
            int k = 0;
            while (k < num_blocks) {
                if (st_used + blk_bytes > kStageBytes) flush_batch_plan();
                const int max_k = int((kStageBytes - st_used) / blk_bytes);
                int take = std::min(num_blocks - k, std::max(1, max_k));
                uint64_t hbm_off = 0ull;
                if (sp.paged_src >= 0) {
                    const int b_abs = first_block + k;
                    const int pg = b_abs / blks_per_pg;
                    const int in_pg_blk = b_abs % blks_per_pg;
                    take = std::min(take, blks_per_pg - in_pg_blk);
                    const int phys = kv_.idx_pool.phys_frame(sp.paged_src, slot, pg);
                    if (phys < 0 || kv_.idx_pool.allocator().is_sink_frame(phys)) {
                        throw std::runtime_error("dsv41: snapshot_kv_radix paged frame unmapped or sink (src=" +
                                                 std::to_string(sp.paged_src) + ", slot=" + std::to_string(slot) +
                                                 ", pg=" + std::to_string(pg) + ")");
                    }
                    const uint64_t foff = sp.paged_sc ? kv_.idx_pool.frame_sc_off(phys)
                                                      : kv_.idx_pool.frame_data_off(phys);
                    hbm_off = foff + uint64_t(in_pg_blk) * blk_bytes;
                } else {
                    hbm_off = sp.hbm_base_off + uint64_t(first_block + k) * blk_bytes;
                }
                const uint64_t bytes = uint64_t(take) * blk_bytes;
                cur_b.items.push_back({sp.dev_buf, hbm_off, bytes, st_used, false, k, take, sp.blk_sub_off, blk_bytes, 0, 0});
                st_used += bytes;
                k += take;
            }
            if (tail_tokens > 0) {
                const uint64_t tail_rows = uint64_t(tail_tokens / sp.ratio);
                const uint64_t exact_b = tail_rows * sp.row_bytes;
                uint64_t hbm_off = 0ull;
                uint64_t dma_len = 0ull;
                if (sp.paged_src >= 0) {
                    const int pg = total_full_blocks / blks_per_pg;
                    const int in_pg_blk = total_full_blocks % blks_per_pg;
                    const int phys = kv_.idx_pool.phys_frame(sp.paged_src, slot, pg);
                    if (phys < 0 || kv_.idx_pool.allocator().is_sink_frame(phys)) {
                        throw std::runtime_error("dsv41: snapshot_kv_radix tail paged frame unmapped or sink");
                    }
                    const uint64_t foff = sp.paged_sc ? kv_.idx_pool.frame_sc_off(phys)
                                                      : kv_.idx_pool.frame_data_off(phys);
                    const uint64_t in_pg_off = uint64_t(in_pg_blk) * blk_bytes;
                    const uint64_t slice_cap = sp.paged_sc ? uint64_t(KvGeometry::kPageScB)
                                                           : uint64_t(KvGeometry::kPageDataB);
                    hbm_off = foff + in_pg_off;
                    dma_len = std::min(slice_cap - in_pg_off, align256_u(exact_b));
                } else {
                    const uint64_t rel_off = uint64_t(total_full_blocks) * blk_bytes;
                    hbm_off = sp.hbm_base_off + rel_off;
                    dma_len = std::min(sp.slot_bytes - rel_off, align256_u(exact_b));
                }
                if (st_used + dma_len > kStageBytes) flush_batch_plan();
                cur_b.items.push_back({sp.dev_buf, hbm_off, dma_len, st_used, true, 0, 0, 0, 0, sp.tail_sub_off, exact_b});
                st_used = align256_u(st_used + dma_len);
            }
        }
        flush_batch_plan();
    }

    auto queue_down_batch = [&](const DownBatch& b, int buf_idx) {
        for (const auto& it : b.items) {
            syn_st_.download(*it.dev_buf, it.hbm_off, *prefix_stage_buf_[buf_idx], it.st_off, it.dma_len);
        }
        prefix_stage_ev_[buf_idx]->record(syn_st_);
    };
    auto scatter_down_batch = [&](const DownBatch& b, int buf_idx) {
        const uint8_t* base = prefix_stage_buf_[buf_idx]->as<uint8_t>();
        for (const auto& it : b.items) {
            const uint8_t* src = base + it.st_off;
            if (!it.is_tail) {
                if (it.k_count >= 16 && uint64_t(it.k_count) * it.blk_bytes >= (1ull << 20)) {
                    const int mid = it.k_count / 2;
                    std::thread t2([&]() {
                        for (int j = mid; j < it.k_count; ++j) {
                            std::memcpy(block_ptrs[it.k_begin + j] + it.blk_sub_off,
                                        src + uint64_t(j) * it.blk_bytes, it.blk_bytes);
                        }
                    });
                    for (int j = 0; j < mid; ++j) {
                        std::memcpy(block_ptrs[it.k_begin + j] + it.blk_sub_off,
                                    src + uint64_t(j) * it.blk_bytes, it.blk_bytes);
                    }
                    t2.join();
                } else {
                    for (int j = 0; j < it.k_count; ++j) {
                        std::memcpy(block_ptrs[it.k_begin + j] + it.blk_sub_off,
                                    src + uint64_t(j) * it.blk_bytes, it.blk_bytes);
                    }
                }
            } else {
                std::memcpy(tail_dst + it.tail_sub_off, src, it.tail_exact_bytes);
            }
        }
    };

    // Overlap batch 0 global KV download into buf[1] while we wait for & pack SWA+MTP+comp_state from buf[0]!
    size_t next_bi = 0;
    int prev_buf = -1;
    size_t prev_bi = 0;
    if (use_pinner && !batches.empty()) {
        queue_down_batch(batches[0], save_ckpt ? 1 : 0);
        prev_buf = save_ckpt ? 1 : 0;
        prev_bi = 0;
        next_bi = 1;
    }

    // If host_kv_.enabled(), copy cmp_kv + cmp_sc purely on CPU while DMAs run in parallel!
    if (host_kv_.enabled()) {
        for (int s = 0; s < 4; ++s) {
            const int ratio = (s < 3) ? 2 : 1;
            const int blk_rows = PrefixKvLayout::kBlockTokens / ratio;
            for (int k = 0; k < num_blocks; ++k) {
                const int b = first_block + k;
                host_kv_.read_rows(s, slot, b * blk_rows, blk_rows,
                                   block_ptrs[k] + blk_slice.cmp_off[s],
                                   kv_.compact_cmp ? (block_ptrs[k] + blk_slice.cmp_sc_off[s]) : nullptr);
            }
            if (tail_tokens > 0) {
                const int t_rows = tail_tokens / ratio;
                host_kv_.read_rows(s, slot, total_full_blocks * blk_rows, t_rows,
                                   tail_dst + tail_slice.cmp_off[s],
                                   kv_.compact_cmp ? (tail_dst + tail_slice.cmp_sc_off[s]) : nullptr);
            }
        }
    }

    // Wait for buf[0] (SWA + MTP + comp_state) -> pack & copy into ckpt_dst (buf[0] is then free for ping-pong!)
    if (save_ckpt) {
        prefix_stage_ev_[0]->synchronize();
        const uint8_t* meta_base = prefix_stage_buf_[0]->as<uint8_t>();
        if (use_prefix_compact_swa_ && n_win_act > 0) {
            run_parallel_layers(n_win_layers, [&](int l0, int l1) {
                for (int l = l0; l < l1; ++l) {
                    const uint8_t* st_ptr = meta_base + uint64_t(l) * win_layer_stage_b;
                    uint8_t* dst_layer = ckpt_dst + uint64_t(l) * uint64_t(n_win_act) * uint64_t(compact_kv::kSwaRowBytes);
                    if (partial_win_dma) {
                        for (int i = 0; i < n_win_act; ++i) {
                            const uint16_t* bf16_row = reinterpret_cast<const uint16_t*>(st_ptr + uint64_t(i) * win_row_bf16_b);
                            compact_kv::pack_swa_row_g32(bf16_row, dst_layer + uint64_t(i) * uint64_t(compact_kv::kSwaRowBytes));
                        }
                    } else {
                        for (int i = 0; i < n_win_act; ++i) {
                            const int ring = (prefix_len - n_win_act + i) & (kWinCap - 1);
                            uint8_t* dst_row = dst_layer + uint64_t(i) * uint64_t(compact_kv::kSwaRowBytes);
                            if (kv_.compact_win) {
                                std::memcpy(dst_row, st_ptr + uint64_t(ring) * kHeadDim, kHeadDim);
                                std::memcpy(dst_row + kHeadDim, st_ptr + win_b + uint64_t(ring) * 16ull, 16ull);
                            } else {
                                const uint16_t* bf16_row = reinterpret_cast<const uint16_t*>(st_ptr + uint64_t(ring) * kHeadDim * 2ull);
                                compact_kv::pack_swa_row_g32(bf16_row, dst_row);
                            }
                        }
                    }
                }
            });
        } else if (win_out_b > 0) {
            std::memcpy(ckpt_dst, meta_base, win_out_b);
        }
        if (all_mtp_b > 0) std::memcpy(mtp_dst, meta_base + mtp_stage_off, all_mtp_b);
        std::memcpy(st_dst, meta_base + st_stage_off, all_st_b);
    }

    // 3. Drain/ping-pong remaining global KV download batches
    if (!use_pinner) {
        for (const auto& b : batches) {
            queue_down_batch(b, 0);
            prefix_stage_ev_[0]->synchronize();
            scatter_down_batch(b, 0);
        }
    } else {
        int cur = save_ckpt ? 0 : 1;
        while (next_bi < batches.size()) {
            queue_down_batch(batches[next_bi], cur);
            if (prev_buf >= 0) {
                prefix_stage_ev_[prev_buf]->synchronize();
                scatter_down_batch(batches[prev_bi], prev_buf);
            }
            prev_buf = cur;
            prev_bi = next_bi;
            ++next_bi;
            cur ^= 1;
        }
        if (prev_buf >= 0) {
            prefix_stage_ev_[prev_buf]->synchronize();
            scatter_down_batch(batches[prev_bi], prev_buf);
        }
    }

    // Phase 6 W2.1 (Topic 2A): Register full frozen 8192-row idx_k pages in CoW content-key table so
    // subsequent Radix restores on other slots attach directly with 0 HBM frame alloc & 0 PCIe H2D!
    register_cow_pages();
}

void Dsv41Engine::restore_kv_radix(int slot, int prefix_len, bool full_40l,
                                   int num_blocks, const uint8_t* const* block_ptrs,
                                   const uint8_t* ckpt_src, size_t ckpt_bytes,
                                   const int32_t* prefix_tokens,
                                   bool zero_copy_views,
                                   bool allow_sharded_ag,
                                   const uint64_t* block_dev_vas) {
    drain_c1_commit();
    drain_pf_lookahead();
    if (slot == 0) c1_deferred_ingest_pending_ = false;
    if (c6_journal_.active && c6_journal_.slot == slot) {
        c6_journal_.active = false;
        ++c6_journal_.rounds_rolled_back;
    }
    if (kv_.index_mirror && idx_mirror_slot_ == slot) {
        idx_mirror_slot_ = -1;
    }
    if (host_kv_.enabled()) {
        host_kv_.reset_slot(slot, &kv_);
    }

    // Phase 6 W2.1 (Topic 2A): Attach matching full frozen 8192-row idx_k pages via CoW refcnt BEFORE
    // allocating frames or uploading blocks (0 frame alloc, 0 PCIe H2D for shared prefix pages!).
    std::array<std::vector<SharedIdxPageKey>, 4> cow_page_keys;
    std::array<std::array<uint8_t, KvGeometry::kMaxPages>, 4> shared_attached{};
    if (kv_.paged_idx) {
        const int saved_res = kv_.idx_pool.allocator().reserved_pages_of(slot);
        kv_.idx_pool.release_slot(&rt_, syn_st_, slot);
        if (saved_res > 0) {
            (void)kv_.idx_pool.allocator_mut().reserve_pages(slot, saved_res);
        }
        if (prefix_tokens && prefix_len >= 8192) {
            compute_full_idx_page_keys(prefix_tokens, prefix_len, cow_page_keys, active_vl_spans_);
            std::vector<std::pair<int, int>> shared_dirty;
            for (int s = 0; s < 4; ++s) {
                for (const auto& key : cow_page_keys[size_t(s)]) {
                    if (kv_.idx_pool.try_attach_shared_page(rt_, s, slot, key.page_idx, key, &shared_dirty)) {
                        shared_attached[size_t(s)][size_t(key.page_idx)] = 1u;
                    }
                }
            }
            if (!shared_dirty.empty()) {
                kv_.idx_pool.flush_dirty_pt(rt_, shared_dirty);
            }
        }
        if (!ensure_idx_mapped(slot, prefix_len)) {
            // Atomic OOM rollback: release any shared CoW refs attached to `slot` before throwing!
            kv_.idx_pool.release_slot(&rt_, syn_st_, slot);
            if (saved_res > 0) {
                (void)kv_.idx_pool.allocator_mut().reserve_pages(slot, saved_res);
            }
            throw std::runtime_error("dsv41: paged idx_k pool exhausted in restore_kv_radix (slot=" +
                                     std::to_string(slot) + ", prefix_len=" + std::to_string(prefix_len) + ")");
        }
    }
    const int shard_blocks =
        (allow_sharded_ag && comm_ != nullptr && cfg_.world_size > 1 && !host_kv_.enabled() && !kv_.paged_idx)
            ? (num_blocks / cfg_.world_size)
            : 0;
    const bool use_sharded_ag = (shard_blocks >= 4);
    const int aligned_blocks = use_sharded_ag ? (shard_blocks * cfg_.world_size) : 0;

    std::exception_ptr pre_ag_ex;
    bool pre_ag_ok = true;
    const uint64_t arena_base = kv_.arena->address();
    struct TensorSpec {
        const DeviceBuffer* dev_buf;
        uint64_t hbm_base_off;
        uint64_t slot_bytes;
        uint64_t row_bytes;
        int ratio;
        uint64_t blk_sub_off;
        uint64_t tail_sub_off;
        int paged_src;
        bool paged_sc;
    };
    std::vector<TensorSpec> specs;
    specs.reserve(16);

    try {
    constexpr uint64_t kStageBytes = 16ull << 20;
    const bool use_pinner = true;
    ensure_prefix_stage_bufs(use_pinner);

    const PrefixKvLayout layout = prefix_kv_layout();
    const uint64_t expect_ckpt_b = layout.ckpt_bytes(prefix_len, full_40l);
    const int total_full_blocks = prefix_len / PrefixKvLayout::kBlockTokens;
    const int tail_tokens = prefix_len % PrefixKvLayout::kBlockTokens;
    if (!ckpt_src || !prefix_tokens || ckpt_bytes != expect_ckpt_b || num_blocks != total_full_blocks ||
        prefix_len < PrefixKvLayout::kBlockTokens || (prefix_len & 1) != 0) {
        throw std::runtime_error("dsv41: restore_kv_radix invalid arguments/size");
    }

    const int n_win_layers = full_40l ? Dsv41KvCache::kNumLayers : 21;
    const int n_win_act = use_prefix_compact_swa_ ? std::min(PrefixKvLayout::kSwaActRows, prefix_len) : 0;
    const uint64_t win_b = kv_.win_slot_bytes();
    const uint64_t win_sc_b = kv_.compact_win ? kv_.win_sc_slot_bytes() : 0ull;
    const uint64_t win_layer_raw = win_b + win_sc_b;
    const bool partial_win_dma = use_prefix_compact_swa_ && !kv_.compact_win && n_win_act > 0;
    const uint64_t win_row_bf16_b = uint64_t(kHeadDim) * 2ull;
    const uint64_t win_layer_stage_b = partial_win_dma ? (uint64_t(n_win_act) * win_row_bf16_b) : win_layer_raw;
    const int win_ring0 = partial_win_dma ? ((prefix_len - n_win_act) & (kWinCap - 1)) : 0;
    const int win_len1 = partial_win_dma ? std::min(n_win_act, kWinCap - win_ring0) : 0;
    const int win_len2 = partial_win_dma ? (n_win_act - win_len1) : 0;
    const uint64_t mtp_slot_b = kv_.mtp_win_slot_bytes();
    const uint64_t all_mtp_b = full_40l ? (uint64_t(Dsv41KvCache::kNumMtpLayers) * mtp_slot_b) : 0ull;
    const uint64_t st_b = kv_.comp_state_slot_bytes();
    const uint64_t all_st_b = 6ull * st_b;

    const uint64_t win_in_b = layout.win_bytes(prefix_len, full_40l);
    const uint8_t* mtp_src = ckpt_src + win_in_b;
    const uint8_t* st_src = mtp_src + all_mtp_b;
    const uint8_t* tail_src = st_src + all_st_b;

    // 1. Unpack ONLY active 134 win_kv rows (zero 10 MiB memset, 47.7% less PCIe H2D!) + MTP + comp_state in 1 batch!
    uint8_t* meta_base = prefix_stage_buf_[0]->as<uint8_t>();
    if (use_prefix_compact_swa_ && n_win_act > 0) {
        run_parallel_layers(n_win_layers, [&](int l0, int l1) {
            for (int l = l0; l < l1; ++l) {
                uint8_t* st_ptr = meta_base + uint64_t(l) * win_layer_stage_b;
                const uint8_t* src_layer =
                    ckpt_src + uint64_t(l) * uint64_t(n_win_act) * uint64_t(compact_kv::kSwaRowBytes);
                if (partial_win_dma) {
                    for (int i = 0; i < n_win_act; ++i) {
                        uint16_t* bf16_row = reinterpret_cast<uint16_t*>(st_ptr + uint64_t(i) * win_row_bf16_b);
                        compact_kv::unpack_swa_row_g32(src_layer + uint64_t(i) * uint64_t(compact_kv::kSwaRowBytes), bf16_row);
                    }
                } else {
                    std::memset(st_ptr, 0, win_layer_raw);
                    for (int i = 0; i < n_win_act; ++i) {
                        const int ring = (prefix_len - n_win_act + i) & (kWinCap - 1);
                        const uint8_t* src_row = src_layer + uint64_t(i) * uint64_t(compact_kv::kSwaRowBytes);
                        if (kv_.compact_win) {
                            std::memcpy(st_ptr + uint64_t(ring) * kHeadDim, src_row, kHeadDim);
                            std::memcpy(st_ptr + win_b + uint64_t(ring) * 16ull, src_row + kHeadDim, 16ull);
                        } else {
                            uint16_t* bf16_row = reinterpret_cast<uint16_t*>(st_ptr + uint64_t(ring) * kHeadDim * 2ull);
                            compact_kv::unpack_swa_row_g32(src_row, bf16_row);
                        }
                    }
                }
            }
        });
    } else if (win_in_b > 0) {
        std::memcpy(meta_base, ckpt_src, win_in_b);
    }

    uint64_t meta_off = 0;
    for (int l = 0; l < n_win_layers; ++l) {
        if (partial_win_dma) {
            const uint64_t wbase = kv_.win_addr(l, slot) - arena_base;
            const uint64_t b1 = uint64_t(win_len1) * win_row_bf16_b;
            syn_st_.upload(*prefix_stage_buf_[0], meta_off, *kv_.arena, wbase + uint64_t(win_ring0) * win_row_bf16_b, b1);
            if (win_len2 > 0) {
                syn_st_.upload(*prefix_stage_buf_[0], meta_off + b1, *kv_.arena, wbase, uint64_t(win_len2) * win_row_bf16_b);
            }
        } else {
            syn_st_.upload(*prefix_stage_buf_[0], meta_off, *kv_.arena, kv_.win_addr(l, slot) - arena_base, win_b);
            if (kv_.compact_win) {
                syn_st_.upload(*prefix_stage_buf_[0], meta_off + win_b, *kv_.arena, kv_.win_sc_addr(l, slot) - arena_base, win_sc_b);
            }
        }
        meta_off += win_layer_stage_b;
    }
    if (all_mtp_b > 0) {
        std::memcpy(meta_base + meta_off, mtp_src, all_mtp_b);
        for (int m = 0; m < Dsv41KvCache::kNumMtpLayers; ++m) {
            syn_st_.upload(*prefix_stage_buf_[0], meta_off, *kv_.arena, kv_.mtp_win_addr(m, slot) - arena_base, mtp_slot_b);
            meta_off += mtp_slot_b;
        }
    } else {
        // Async-zero untouched decoder win_kv[21..39] & mtp_win_kv[0..2] without an extra host sync!
        for (int l = 21; l < Dsv41KvCache::kNumLayers; ++l) {
            syn_st_.zero(*kv_.arena, kv_.win_addr(l, slot) - arena_base, win_b);
            if (kv_.compact_win) syn_st_.zero(*kv_.arena, kv_.win_sc_addr(l, slot) - arena_base, win_sc_b);
        }
        for (int m = 0; m < Dsv41KvCache::kNumMtpLayers; ++m) {
            syn_st_.zero(*kv_.arena, kv_.mtp_win_addr(m, slot) - arena_base, mtp_slot_b);
        }
    }
    std::memcpy(meta_base + meta_off, st_src, all_st_b);
    for (int s = 0; s < 3; ++s) {
        syn_st_.upload(*prefix_stage_buf_[0], meta_off, *kv_.arena, kv_.comp_kv_addr(s, slot) - arena_base, st_b);
        meta_off += st_b;
        syn_st_.upload(*prefix_stage_buf_[0], meta_off, *kv_.arena, kv_.comp_sc_addr(s, slot) - arena_base, st_b);
        meta_off += st_b;
    }

    int cur = 0;
    bool in_flight[2] = {false, false};
    if (use_pinner) {
        prefix_stage_ev_[0]->record(syn_st_);
        in_flight[0] = true;
        cur = 1;
    } else {
        syn_st_.synchronize();
    }

    const auto blk_slice = layout.global_slice(PrefixKvLayout::kBlockTokens);
    const auto tail_slice = layout.global_slice(tail_tokens);

    // 2. If host_kv_.enabled(), attach 4e zero-copy /dev/shm read-only block views (0 Host RAM copies!)
    //    or populate private Host RAM cmp_kv + cmp_sc purely on CPU overlapped behind buf[0] DMA!
    if (host_kv_.enabled()) {
        if (zero_copy_views && num_blocks > 0) {
            for (int s = 0; s < 4; ++s) {
                std::vector<HostKvChunkStorage::SharedBlockView> views;
                views.reserve(size_t(num_blocks));
                for (int b = 0; b < num_blocks; ++b) {
                    views.push_back({block_ptrs[b] + blk_slice.cmp_off[s],
                                     kv_.compact_cmp ? (block_ptrs[b] + blk_slice.cmp_sc_off[s]) : nullptr});
                }
                host_kv_.attach_shared_blocks(s, slot, std::move(views));
            }
            if (tail_tokens > 0) {
                for (int s = 0; s < 4; ++s) {
                    const int ratio = (s < 3) ? 2 : 1;
                    const int blk_rows = PrefixKvLayout::kBlockTokens / ratio;
                    const int t_rows = tail_tokens / ratio;
                    host_kv_.write_rows(s, slot, total_full_blocks * blk_rows, t_rows,
                                        tail_src + tail_slice.cmp_off[s],
                                        kv_.compact_cmp ? (tail_src + tail_slice.cmp_sc_off[s]) : nullptr);
                }
            }
        } else {
            for (int s = 0; s < 4; ++s) {
                const int ratio = (s < 3) ? 2 : 1;
                const int blk_rows = PrefixKvLayout::kBlockTokens / ratio;
                for (int b = 0; b < num_blocks; ++b) {
                    host_kv_.write_rows(s, slot, b * blk_rows, blk_rows,
                                        block_ptrs[b] + blk_slice.cmp_off[s],
                                        kv_.compact_cmp ? (block_ptrs[b] + blk_slice.cmp_sc_off[s]) : nullptr);
                }
                if (tail_tokens > 0) {
                    const int t_rows = tail_tokens / ratio;
                    host_kv_.write_rows(s, slot, total_full_blocks * blk_rows, t_rows,
                                        tail_src + tail_slice.cmp_off[s],
                                        kv_.compact_cmp ? (tail_src + tail_slice.cmp_sc_off[s]) : nullptr);
                }
            }
        }
    }

    // 3. Tensor-coalesced 16 MiB double-buffered H2D across all blocks [0..num_blocks) + tail!
    for (int s = 0; s < 4; ++s) {
        const int ratio = (s < 3) ? 2 : 1;
        if (!host_kv_.enabled()) {
            specs.push_back({kv_.arena.get(), kv_.cmp_addr(s, slot) - arena_base, kv_.cmp_slot_bytes(s),
                             kv_.cmp_row_bytes(), ratio, blk_slice.cmp_off[s], tail_slice.cmp_off[s], -1, false});
            if (kv_.compact_cmp) {
                specs.push_back({kv_.arena.get(), kv_.cmp_sc_addr(s, slot) - arena_base, kv_.cmp_sc_slot_bytes(s),
                                 kv_.cmp_sc_row_bytes(), ratio, blk_slice.cmp_sc_off[s], tail_slice.cmp_sc_off[s], -1, false});
            }
        }
        if (kv_.paged_idx) {
            specs.push_back({&kv_.idx_pool.buffer(), 0ull, kv_.idx_slot_bytes(s),
                             kv_.idx_row_bytes(), ratio, blk_slice.idx_off[s], tail_slice.idx_off[s], s, false});
            if (kv_.compact_idx) {
                specs.push_back({&kv_.idx_pool.buffer(), 0ull, kv_.idx_sc_slot_bytes(s),
                                 kv_.idx_sc_row_bytes(), ratio, blk_slice.idx_sc_off[s], tail_slice.idx_sc_off[s], s, true});
            }
        } else {
            specs.push_back({kv_.arena.get(), kv_.idx_addr(s, slot) - arena_base, kv_.idx_slot_bytes(s),
                             kv_.idx_row_bytes(), ratio, blk_slice.idx_off[s], tail_slice.idx_off[s], -1, false});
            if (kv_.compact_idx) {
                specs.push_back({kv_.arena.get(), kv_.idx_sc_addr(s, slot) - arena_base, kv_.idx_sc_slot_bytes(s),
                                 kv_.idx_sc_row_bytes(), ratio, blk_slice.idx_sc_off[s], tail_slice.idx_sc_off[s], -1, false});
            }
        }
    }

    struct UpOp {
        const DeviceBuffer* dev_buf;
        uint64_t st_off;
        uint64_t hbm_off;
        uint64_t dma_len;
    };
    std::vector<UpOp> pending_ops;
    pending_ops.reserve(32);
    uint64_t st_used = 0;
    bool cur_ready = false;

    auto ensure_cur_ready = [&]() {
        if (cur_ready) return;
        if (use_pinner && in_flight[cur]) {
            prefix_stage_ev_[cur]->synchronize();
            in_flight[cur] = false;
        }
        cur_ready = true;
    };
    auto submit_up_batch = [&]() {
        if (pending_ops.empty()) return;
        for (const auto& op : pending_ops) {
            syn_st_.upload(*prefix_stage_buf_[cur], op.st_off, *op.dev_buf, op.hbm_off, op.dma_len);
        }
        pending_ops.clear();
        st_used = 0;
        cur_ready = false;
        if (use_pinner) {
            prefix_stage_ev_[cur]->record(syn_st_);
            in_flight[cur] = true;
            cur ^= 1;
        } else {
            syn_st_.synchronize();
        }
    };

    // Wave V2.3: Check if every block has a live PCIe DevVA (Path 1: zero CPU memcpy!).
    bool all_blocks_have_devva = (block_dev_vas != nullptr && num_blocks > 0 && !use_sharded_ag);
    if (all_blocks_have_devva) {
        for (int b = 0; b < num_blocks; ++b) {
            if (block_dev_vas[b] == 0ull) {
                all_blocks_have_devva = false;
                break;
            }
        }
    }
    // Path 2: Direct-SCAL DevVA THP slab staging (bypasses synMemCopyAsync; sync via wait_fence_own).
    const bool use_devva_stage = (!use_sharded_ag && !all_blocks_have_devva && prefix_devva_va_[0] != 0ull);
    std::vector<DirectRuntime::PdmaDevVaXfer> devva_block_xfers;
    std::vector<DirectRuntime::PdmaDevVaXfer> devva_stage_xfers;
    if (all_blocks_have_devva) devva_block_xfers.reserve(size_t(num_blocks) * specs.size());
    if (use_devva_stage) devva_stage_xfers.reserve(32u);

    auto copy_blocks_into_stage = [&](uint8_t* dst_st, int b0, int take, uint64_t sub_off, uint64_t blk_bytes) {
        if (take >= 16 && uint64_t(take) * blk_bytes >= (1ull << 20)) {
            const int mid = take / 2;
            std::thread t2([&]() {
                for (int j = mid; j < take; ++j) {
                    std::memcpy(dst_st + uint64_t(j) * blk_bytes, block_ptrs[b0 + j] + sub_off, blk_bytes);
                }
            });
            for (int j = 0; j < mid; ++j) {
                std::memcpy(dst_st + uint64_t(j) * blk_bytes, block_ptrs[b0 + j] + sub_off, blk_bytes);
            }
            t2.join();
        } else {
            for (int j = 0; j < take; ++j) {
                std::memcpy(dst_st + uint64_t(j) * blk_bytes, block_ptrs[b0 + j] + sub_off, blk_bytes);
            }
        }
    };

    auto flush_devva_stage = [&]() {
        if (devva_stage_xfers.empty()) return;
        rt_.pdma_h2d_devva_scatter_sync(devva_stage_xfers);
        devva_stage_xfers.clear();
        st_used = 0;
    };

    for (const auto& sp : specs) {
        const uint64_t blk_rows = uint64_t(PrefixKvLayout::kBlockTokens / sp.ratio);
        const uint64_t blk_bytes = blk_rows * sp.row_bytes;  // always multiple of 512 B!
        const int blks_per_pg = KvGeometry::kPageRows / int(blk_rows);
        bool tail_done = false;
        auto upload_block_range = [&](int b_start, int b_end, bool allow_tail_coalesce) {
            if (all_blocks_have_devva) {
                for (int b = b_start; b < b_end; ++b) {
                    uint64_t hbm_off = 0ull;
                    if (sp.paged_src >= 0) {
                        const int pg = b / blks_per_pg;
                        const int in_pg_blk = b % blks_per_pg;
                        if (pg < KvGeometry::kMaxPages && shared_attached[size_t(sp.paged_src)][size_t(pg)] != 0u) {
                            continue;
                        }
                        const int phys = kv_.idx_pool.phys_frame(sp.paged_src, slot, pg);
                        if (phys < 0) {
                            throw std::runtime_error("dsv41: restore_kv_radix paged frame unmapped");
                        }
                        const uint64_t foff = sp.paged_sc ? kv_.idx_pool.frame_sc_off(phys)
                                                          : kv_.idx_pool.frame_data_off(phys);
                        hbm_off = foff + uint64_t(in_pg_blk) * blk_bytes;
                    } else {
                        hbm_off = sp.hbm_base_off + uint64_t(b) * blk_bytes;
                    }
                    devva_block_xfers.push_back(DirectRuntime::PdmaDevVaXfer{
                        block_dev_vas[b] + sp.blk_sub_off,
                        sp.dev_buf->address() + hbm_off,
                        uint32_t(blk_bytes),
                    });
                }
                return;
            }
            int b = b_start;
            while (b < b_end) {
                if (st_used + blk_bytes > kStageBytes) {
                    if (use_devva_stage) flush_devva_stage();
                    else submit_up_batch();
                }
                if (!use_devva_stage) ensure_cur_ready();
                uint8_t* st_ptr = use_devva_stage ? prefix_devva_ptr_[0] : prefix_stage_buf_[cur]->as<uint8_t>();
                const uint64_t st_va = use_devva_stage ? prefix_devva_va_[0] : 0ull;
                const int max_b = int((kStageBytes - st_used) / blk_bytes);
                int take = std::min(b_end - b, std::max(1, max_b));
                uint64_t hbm_off = 0ull;
                bool can_coalesce_tail = allow_tail_coalesce;
                if (sp.paged_src >= 0) {
                    const int pg = b / blks_per_pg;
                    const int in_pg_blk = b % blks_per_pg;
                    const int rem_in_pg = blks_per_pg - in_pg_blk;
                    if (pg < KvGeometry::kMaxPages && shared_attached[size_t(sp.paged_src)][size_t(pg)] != 0u) {
                        b += std::min(b_end - b, rem_in_pg);
                        continue;
                    }
                    take = std::min(take, rem_in_pg);
                    const int phys = kv_.idx_pool.phys_frame(sp.paged_src, slot, pg);
                    if (phys < 0) {
                        throw std::runtime_error("dsv41: restore_kv_radix paged frame unmapped");
                    }
                    const uint64_t foff = sp.paged_sc ? kv_.idx_pool.frame_sc_off(phys)
                                                      : kv_.idx_pool.frame_data_off(phys);
                    hbm_off = foff + uint64_t(in_pg_blk) * blk_bytes;
                    // Only coalesce tail when tail stays on the SAME physical page as [b .. b+take)!
                    if (in_pg_blk + take >= blks_per_pg) can_coalesce_tail = false;
                } else {
                    hbm_off = sp.hbm_base_off + uint64_t(b) * blk_bytes;
                }
                const uint64_t start_st = st_used;
                copy_blocks_into_stage(st_ptr + start_st, b, take, sp.blk_sub_off, blk_bytes);
                const uint64_t chunk_b = uint64_t(take) * blk_bytes;
                st_used += chunk_b;
                // Coalesce contiguous tail right onto this upload if it finishes the tensor and fits!
                if (can_coalesce_tail && b + take == num_blocks && tail_tokens > 0) {
                    const uint64_t tail_rows = uint64_t(tail_tokens / sp.ratio);
                    const uint64_t exact_t = tail_rows * sp.row_bytes;
                    uint64_t dma_t = 0ull;
                    if (sp.paged_src >= 0) {
                        const int in_pg_t = num_blocks % blks_per_pg;
                        const uint64_t in_pg_off = uint64_t(in_pg_t) * blk_bytes;
                        const uint64_t slice_cap = sp.paged_sc ? uint64_t(KvGeometry::kPageScB)
                                                               : uint64_t(KvGeometry::kPageDataB);
                        dma_t = std::min(slice_cap - in_pg_off, align256_u(exact_t));
                    } else {
                        const uint64_t rel_t = uint64_t(num_blocks) * blk_bytes;
                        dma_t = std::min(sp.slot_bytes - rel_t, align256_u(exact_t));
                    }
                    if (st_used + dma_t <= kStageBytes) {
                        std::memcpy(st_ptr + st_used, tail_src + sp.tail_sub_off, exact_t);
                        if (dma_t > exact_t) std::memset(st_ptr + st_used + exact_t, 0, dma_t - exact_t);
                        st_used = align256_u(st_used + dma_t);
                        if (use_devva_stage) {
                            devva_stage_xfers.push_back(DirectRuntime::PdmaDevVaXfer{
                                st_va + start_st, sp.dev_buf->address() + hbm_off, uint32_t(chunk_b + dma_t)});
                        } else {
                            pending_ops.push_back({sp.dev_buf, start_st, hbm_off, chunk_b + dma_t});
                        }
                        tail_done = true;
                        b += take;
                        continue;
                    }
                }
                if (use_devva_stage) {
                    devva_stage_xfers.push_back(DirectRuntime::PdmaDevVaXfer{
                        st_va + start_st, sp.dev_buf->address() + hbm_off, uint32_t(chunk_b)});
                } else {
                    pending_ops.push_back({sp.dev_buf, start_st, hbm_off, chunk_b});
                }
                b += take;
            }
        };

        if (use_sharded_ag) {
            const int my_b0 = cfg_.rank * shard_blocks;
            const int my_b1 = my_b0 + shard_blocks;
            upload_block_range(my_b0, my_b1, /*allow_tail_coalesce=*/false);
            if (aligned_blocks < num_blocks) {
                upload_block_range(aligned_blocks, num_blocks, /*allow_tail_coalesce=*/true);
            }
        } else {
            upload_block_range(0, num_blocks, /*allow_tail_coalesce=*/true);
        }

        if (tail_tokens > 0 && !tail_done) {
            const uint64_t tail_rows = uint64_t(tail_tokens / sp.ratio);
            const uint64_t exact_t = tail_rows * sp.row_bytes;
            uint64_t hbm_off = 0ull;
            uint64_t dma_t = 0ull;
            if (sp.paged_src >= 0) {
                const int pg = num_blocks / blks_per_pg;
                const int in_pg_blk = num_blocks % blks_per_pg;
                const int phys = kv_.idx_pool.phys_frame(sp.paged_src, slot, pg);
                if (phys < 0) {
                    throw std::runtime_error("dsv41: restore_kv_radix tail paged frame unmapped");
                }
                const uint64_t foff = sp.paged_sc ? kv_.idx_pool.frame_sc_off(phys)
                                                  : kv_.idx_pool.frame_data_off(phys);
                const uint64_t in_pg_off = uint64_t(in_pg_blk) * blk_bytes;
                const uint64_t slice_cap = sp.paged_sc ? uint64_t(KvGeometry::kPageScB)
                                                       : uint64_t(KvGeometry::kPageDataB);
                hbm_off = foff + in_pg_off;
                dma_t = std::min(slice_cap - in_pg_off, align256_u(exact_t));
            } else {
                const uint64_t rel_t = uint64_t(num_blocks) * blk_bytes;
                hbm_off = sp.hbm_base_off + rel_t;
                dma_t = std::min(sp.slot_bytes - rel_t, align256_u(exact_t));
            }
            if (st_used + dma_t > kStageBytes) {
                if (use_devva_stage) flush_devva_stage();
                else submit_up_batch();
            }
            if (!use_devva_stage) ensure_cur_ready();
            uint8_t* st_ptr = use_devva_stage ? prefix_devva_ptr_[0] : prefix_stage_buf_[cur]->as<uint8_t>();
            const uint64_t start_st = st_used;
            std::memcpy(st_ptr + start_st, tail_src + sp.tail_sub_off, exact_t);
            if (dma_t > exact_t) std::memset(st_ptr + start_st + exact_t, 0, dma_t - exact_t);
            st_used = align256_u(start_st + dma_t);
            if (use_devva_stage) {
                devva_stage_xfers.push_back(DirectRuntime::PdmaDevVaXfer{
                    prefix_devva_va_[0] + start_st, sp.dev_buf->address() + hbm_off, uint32_t(dma_t)});
            } else {
                pending_ops.push_back({sp.dev_buf, start_st, hbm_off, dma_t});
            }
        }
    }
    if (all_blocks_have_devva && !devva_block_xfers.empty()) {
        rt_.pdma_h2d_devva_scatter_sync(devva_block_xfers);
    }
    if (use_devva_stage) {
        flush_devva_stage();
    }
    submit_up_batch();

    // Async-zero a small 4 KiB safety guard right past restored compact scale arrays (guards SIMD padding rows).
    for (int s = 0; s < 4; ++s) {
        const int ratio = (s < 3) ? 2 : 1;
        const uint64_t n_rows = uint64_t(prefix_len / ratio);
        if (kv_.compact_cmp && !host_kv_.enabled()) {
            const uint64_t end_off = align256_u(n_rows * kv_.cmp_sc_row_bytes());
            const uint64_t rem_b = (end_off < kv_.cmp_sc_slot_bytes(s)) ? std::min<uint64_t>(4096ull, kv_.cmp_sc_slot_bytes(s) - end_off) : 0ull;
            if (rem_b > 0) syn_st_.zero(*kv_.arena, kv_.cmp_sc_addr(s, slot) - arena_base + end_off, rem_b);
        }
        if (kv_.compact_idx) {
            if (kv_.paged_idx) {
                const int pg = int(n_rows) >> KvGeometry::kPageShift;
                const uint64_t in_pg_end = align256_u(uint64_t(int(n_rows) & (KvGeometry::kPageRows - 1)) * kv_.idx_sc_row_bytes());
                const int phys = kv_.idx_pool.phys_frame(s, slot, pg);
                if (phys >= 0 && !kv_.idx_pool.allocator().is_page_shared(s, slot, pg) &&
                    in_pg_end < uint64_t(KvGeometry::kPageScB)) {
                    const uint64_t rem_b = std::min<uint64_t>(4096ull, uint64_t(KvGeometry::kPageScB) - in_pg_end);
                    syn_st_.zero(kv_.idx_pool.buffer(), kv_.idx_pool.frame_sc_off(phys) + in_pg_end, rem_b);
                }
            } else {
                const uint64_t end_off = align256_u(n_rows * kv_.idx_sc_row_bytes());
                const uint64_t rem_b = (end_off < kv_.idx_sc_slot_bytes(s)) ? std::min<uint64_t>(4096ull, kv_.idx_sc_slot_bytes(s) - end_off) : 0ull;
                if (rem_b > 0) syn_st_.zero(*kv_.arena, kv_.idx_sc_addr(s, slot) - arena_base + end_off, rem_b);
            }
        }
    }

    if (use_sharded_ag) {
        // Ensure local HBM shards are visible before cross-rank pre-collective consensus.
        syn_st_.synchronize();
    }
    } catch (...) {
        if (!use_sharded_ag) throw;
        pre_ag_ok = false;
        pre_ag_ex = std::current_exception();
    }

    if (use_sharded_ag) {
        // Cross-rank consensus BEFORE entering HCCL AllGather so a single-rank error can never deadlock peers!
        if (!all_ranks_agree_and(pre_ag_ok)) {
            if (pre_ag_ex) std::rethrow_exception(pre_ag_ex);
            throw std::runtime_error("dsv41: restore_kv_radix aborted before sharded all_gather due to peer error");
        }
        for (const auto& sp : specs) {
            const uint64_t blk_rows = uint64_t(PrefixKvLayout::kBlockTokens / sp.ratio);
            const uint64_t shard_bytes = uint64_t(shard_blocks) * blk_rows * sp.row_bytes;
            const uint64_t dev_base = arena_base + sp.hbm_base_off;
            comm_->all_gather(dev_base + uint64_t(cfg_.rank) * shard_bytes, dev_base,
                              size_t(shard_bytes / 2ull), hcclBfloat16);
        }
        // Overlap CPU Engram token history push behind HCCL RoCE AllGather!
        comp_hist_[size_t(slot)].clear();
        engram_->push_tokens(comp_hist_[size_t(slot)], 0, prefix_tokens, prefix_len);
        comm_->synchronize();
    } else {
        // Overlap CPU Engram token history push behind final PCIe H2D DMA + 4 KiB safety-guard zeros!
        comp_hist_[size_t(slot)].clear();
        engram_->push_tokens(comp_hist_[size_t(slot)], 0, prefix_tokens, prefix_len);
        syn_st_.synchronize();
        if (host_kv_.enabled()) {
            host_kv_.finish_restore(rt_, syn_st_, kv_, slot, prefix_len);
        }
    }
    // After H2D upload completes, register newly uploaded full frozen pages in the CoW content-key table.
    if (kv_.paged_idx && prefix_tokens && prefix_len >= 8192) {
        for (int s = 0; s < 4; ++s) {
            for (const auto& key : cow_page_keys[size_t(s)]) {
                if (shared_attached[size_t(s)][size_t(key.page_idx)] == 0u) {
                    (void)kv_.idx_pool.register_shared_page(s, slot, key.page_idx, key);
                }
            }
        }
    }
    set_slot_kv_seq_len(slot, prefix_len);
}

void Dsv41Engine::seed_long_ctx_kv_for_bench(int kv_slot, int prefix_len, int target_pos) {
    if (kv_slot < 0 || kv_slot >= cfg_.max_slots)
        throw std::invalid_argument("dsv41: seed_long_ctx invalid kv_slot");
    drain_c1_commit();
    if (kv_slot == 0) c1_deferred_ingest_pending_ = false;
    if (prefix_len < kWinCap || (prefix_len % kWinCap) != 0 ||
        target_pos <= prefix_len || (target_pos % kWinCap) != 0 ||
        target_pos + 64 > cfg_.max_seq_len)
        throw std::invalid_argument("dsv41: seed_long_ctx requires multiples of 256 within max_seq_len");

    auto& hist = comp_hist_[size_t(kv_slot)];
    if (int(hist.size()) < prefix_len)
        throw std::runtime_error("dsv41: seed_long_ctx requires prefill of prefix_len first");
    hist.resize(size_t(target_pos));
    for (int i = prefix_len; i < target_pos; ++i) {
        hist[size_t(i)] = hist[size_t(i % prefix_len)];
    }

    const uint64_t arena_base = kv_.arena->address();
    auto tile_d2d = [&](uint64_t dev_addr, int src_n, int dst_n, uint64_t row_bytes) {
        const uint64_t base_off = dev_addr - arena_base;
        int done = src_n;
        while (done < dst_n) {
            const int take = std::min(done, dst_n - done);
            syn_st_.copy(*kv_.arena, base_off, *kv_.arena, base_off + uint64_t(done) * row_bytes,
                         uint64_t(take) * row_bytes);
            done += take;
        }
    };

    if (kv_.paged_idx) {
        if (!ensure_idx_mapped(kv_slot, target_pos, 64)) {
            throw std::runtime_error("dsv41: paged idx_k pool exhausted in seed_long_ctx_kv_for_bench");
        }
    }
    if (kv_.index_mirror && idx_mirror_slot_ == kv_slot) {
        idx_mirror_slot_ = -1;
    }
    for (int s = 0; s < 4; ++s) {
        const int ratio = (s < 3) ? 2 : 1;
        const int src_n = prefix_len / ratio;
        const int dst_n = target_pos / ratio;
        if (!host_kv_.enabled()) {
            tile_d2d(kv_.cmp_addr(s, kv_slot), src_n, dst_n, kv_.cmp_row_bytes());
            if (kv_.compact_cmp) {
                tile_d2d(kv_.cmp_sc_addr(s, kv_slot), src_n, dst_n, kv_.cmp_sc_row_bytes());
            }
        }
        if (kv_.paged_idx) {
            const DeviceBuffer& pbuf = kv_.idx_pool.buffer();
            int dst_r = src_n;
            while (dst_r < dst_n) {
                const int src_r = dst_r % src_n;
                const int src_pg = src_r >> KvGeometry::kPageShift;
                const int dst_pg = dst_r >> KvGeometry::kPageShift;
                const int src_in = src_r & (KvGeometry::kPageRows - 1);
                const int dst_in = dst_r & (KvGeometry::kPageRows - 1);
                const int take = std::min({dst_n - dst_r, src_n - src_r,
                                           KvGeometry::kPageRows - src_in,
                                           KvGeometry::kPageRows - dst_in});
                const int sp = kv_.idx_pool.phys_frame(s, kv_slot, src_pg);
                const int dp = kv_.idx_pool.phys_frame(s, kv_slot, dst_pg);
                syn_st_.copy(pbuf, kv_.idx_pool.frame_data_off(sp) + uint64_t(src_in) * 64ull,
                             pbuf, kv_.idx_pool.frame_data_off(dp) + uint64_t(dst_in) * 64ull,
                             uint64_t(take) * 64ull);
                syn_st_.copy(pbuf, kv_.idx_pool.frame_sc_off(sp) + uint64_t(src_in) * 4ull,
                             pbuf, kv_.idx_pool.frame_sc_off(dp) + uint64_t(dst_in) * 4ull,
                             uint64_t(take) * 4ull);
                dst_r += take;
            }
            // P0-8: Invalidate Route 1C sidecar pages overwritten by seeded benchmark KV rows.
            r1c_invalidate_slot_pages(s, kv_slot, src_n, dst_n);
        } else {
            tile_d2d(kv_.idx_addr(s, kv_slot), src_n, dst_n, kv_.idx_row_bytes());
            if (kv_.compact_idx) {
                tile_d2d(kv_.idx_sc_addr(s, kv_slot), src_n, dst_n, kv_.idx_sc_row_bytes());
            }
        }
    }
    syn_st_.synchronize();
    if (host_kv_.enabled()) {
        host_kv_.seed_long_ctx(rt_, syn_st_, kv_, kv_slot, prefix_len, target_pos);
    }

    // Apply smooth YaRN RoPE shift across tiled [src_n .. dst_n) so 128K indexer scores have realistic
    // non-degenerate distributions (zero duplicate-chunk ties in Top-2048 blocks / Top-512 indices!).
    for (int s = 0; s < 4; ++s) {
        const int ratio = (s < 3) ? 2 : 1;
        const int src_n = prefix_len / ratio;
        const int dst_n = target_pos / ratio;
        for (int off = src_n; off < dst_n; off += 8192) {
            const int cnt = std::min(8192, dst_n - off);
            const int32_t p_off = off * ratio;
            rt_.pdma_h2d_sync(&p_off, sc_.pos_buf, 4u);
            DirectPlan pl(rt_);
            const uint32_t srp[3] = {0u, uint32_t(ratio), 0u};
            if (kv_.compact_idx) {
                SobTracker sob;
                DirectTpcTensor t_up[5] = {
                    t_idx_data_quad(kv_, s, kv_slot, 1u),
                    t_idx_sc_quad(kv_, s, kv_slot, 1u),
                    t2(sc_.o, DType::BF16, kIdxDim, uint32_t(cnt)),
                    t1(sc_.pos_buf, DType::I32, 1u),
                    t_idx_pt(kv_, s, sc_.pos_buf),
                };
                const uint32_t s_up[4] = {uint32_t(off >> 2), uint32_t(cnt), 0x101u,
                                          kv_.paged_idx ? uint32_t(kv_slot) : kSlotFoldLegacy};
                sob.add_tpc(pl, k_.idx_unpack_f4, t_up, s_up, uint32_t((cnt + 3) / 4));
                DirectTpcTensor t_ik[4] = {
                    t3(sc_.o, DType::BF16, kIdxDim, 1, uint32_t(cnt)),
                    rope_tensor(rope_.cos_cmp->address(), rope_, 0x3f800000u),
                    rope_tensor(rope_.sin_cmp->address(), rope_),
                    t1(sc_.pos_buf, DType::I32, 1),
                };
                sob.add_tpc(pl, k_.rope_64, t_ik, srp, uint32_t(cnt));
                DirectTpcTensor t_pk[5] = {
                    t2(sc_.o, DType::BF16, kIdxDim, uint32_t(cnt)),
                    t_idx_data_commit(kv_, s, kv_slot, 1u),
                    t_idx_sc_commit(kv_, s, kv_slot, 1u),
                    t1(sc_.pos_buf, DType::I32, 1u),
                    t_idx_pt(kv_, s, sc_.pos_buf),
                };
                const uint32_t s_pk[4] = {3u, 0u, uint32_t((ratio == 2) ? 1 : 0),
                                          kv_.paged_idx ? slot_fold_const(kv_slot) : kSlotFoldLegacy};
                sob.add_tpc(pl, k_.kv_commit_f4, t_pk, s_pk, uint32_t(cnt), /*is_final=*/true);
            } else {
                DirectTpcTensor t_ik[4] = {
                    t3(kv_.idx_addr(s, kv_slot) + uint64_t(off) * kIdxDim * 2, DType::BF16, kIdxDim, 1, uint32_t(cnt)),
                    rope_tensor(rope_.cos_cmp->address(), rope_, 0x3f800000u),
                    rope_tensor(rope_.sin_cmp->address(), rope_),
                    t1(sc_.pos_buf, DType::I32, 1),
                };
                pl.add_tpc_grid(k_.rope_64, t_ik, srp, {uint32_t(cnt), 1, 1, 1, 1}, 0, 24, -1, 0, -1);
                if (!kv_.compact_cmp) {
                    DirectTpcTensor t_ck[4] = {
                        t3(kv_.cmp_addr(s, kv_slot) + uint64_t(off) * kHeadDim * 2, DType::BF16, kHeadDim, 1, uint32_t(cnt)),
                        rope_tensor(rope_.cos_cmp->address(), rope_, 0x3f800000u),
                        rope_tensor(rope_.sin_cmp->address(), rope_),
                        t1(sc_.pos_buf, DType::I32, 1),
                    };
                    pl.add_tpc_grid(k_.rope_64, t_ck, srp, {uint32_t(cnt), 1, 1, 1, 1}, 0, 24, -1, 0, -1);
                }
            }
            pl.prepare();
            pl.run();
        }
    }
}


}  // namespace g2m
