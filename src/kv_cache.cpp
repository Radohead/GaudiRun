#include "g2m/kv_cache.hpp"
#include "g2m/direct_mme.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace g2m {

namespace {
constexpr uint64_t kAlign = 256;
uint64_t align_up(uint64_t x) { return (x + kAlign - 1) & ~(kAlign - 1); }

uint64_t kv_now_ms() {
    using namespace std::chrono;
    return uint64_t(duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count());
}

void build_rope_pair(int max_pos, double base, int orig_seq_len, double factor,
                     double beta_fast, double beta_slow, bool half_width, bool use_2d,
                     uint32_t& out_dim1, uint32_t& out_dim2,
                     std::vector<float>& cos_out, std::vector<float>& sin_out) {
    constexpr int dim = 64;
    constexpr int half = dim / 2;  // 32 complex pairs
    double freqs[half];
    for (int i = 0; i < half; ++i) {
        freqs[i] = 1.0 / std::pow(base, double(2 * i) / double(dim));
    }
    if (orig_seq_len > 0) {
        constexpr double kPi = 3.14159265358979323846;
        auto corrected_dim = [&](double rot) {
            return double(dim) * std::log(double(orig_seq_len) / (rot * 2.0 * kPi)) / (2.0 * std::log(base));
        };
        const double low = std::max(std::floor(corrected_dim(beta_fast)), 0.0);
        const double high = std::min(std::ceil(corrected_dim(beta_slow)), double(dim - 1));
        const double denom = std::max(high - low, 1e-3);
        for (int i = 0; i < half; ++i) {
            double ramp = (double(i) - low) / denom;
            ramp = std::clamp(ramp, 0.0, 1.0);
            const double smooth = 1.0 - ramp;
            freqs[i] = (freqs[i] / factor) * (1.0 - smooth) + freqs[i] * smooth;
        }
    }

    const size_t stride = half_width ? 32u : 64u;
    auto write_row = [&](float* cp, float* sp, double pos_val, bool identity) {
        if (identity) {
            for (size_t i = 0; i < stride; ++i) {
                cp[i] = 1.0f;
                sp[i] = 0.0f;
            }
            return;
        }
        if (half_width) {
            for (int i = 0; i < 32; ++i) {
                const double ang = pos_val * freqs[i];
                cp[i] = float(std::cos(ang));
                sp[i] = float(std::sin(ang));
            }
        } else {
            // Lanes 0..31: identity (nope dims); lanes 32..63: RoPE complex pairs!
            for (int i = 0; i < 32; ++i) {
                cp[i] = 1.0f;
                sp[i] = 0.0f;
            }
            for (int i = 0; i < 32; ++i) {
                const double ang = pos_val * freqs[i];
                cp[32 + i] = float(std::cos(ang));
                sp[32 + i] = float(std::sin(ang));
            }
        }
    };

    if (!use_2d) {
        out_dim1 = uint32_t(max_pos);
        out_dim2 = 1u;
        cos_out.resize(size_t(max_pos) * stride);
        sin_out.resize(size_t(max_pos) * stride);
        for (int p = 0; p < max_pos; ++p) {
            write_row(cos_out.data() + size_t(p) * stride, sin_out.data() + size_t(p) * stride, double(p), false);
        }
        return;
    }

    const uint32_t d1 = uint32_t(std::max(1024, (max_pos + 1023) >> 10));
    out_dim1 = d1;
    out_dim2 = 2u;
    const size_t slice_elems = size_t(d1) * stride;
    cos_out.resize(2u * slice_elems);
    sin_out.resize(2u * slice_elems);
    for (uint32_t p_lo = 0; p_lo < d1; ++p_lo) {
        write_row(cos_out.data() + size_t(p_lo) * stride, sin_out.data() + size_t(p_lo) * stride,
                  double(p_lo), p_lo >= 1024u);
    }
    for (uint32_t p_hi = 0; p_hi < d1; ++p_hi) {
        write_row(cos_out.data() + slice_elems + size_t(p_hi) * stride,
                  sin_out.data() + slice_elems + size_t(p_hi) * stride,
                  double(p_hi) * 1024.0, false);
    }
}

std::unique_ptr<DeviceBuffer> upload_f32(const Device& dev, const Stream& st, const std::vector<float>& v) {
    const uint64_t bytes = v.size() * sizeof(float);
    auto db = std::make_unique<DeviceBuffer>(dev, bytes);
    HostBuffer hb(dev, bytes);
    std::memcpy(hb.data(), v.data(), bytes);
    st.upload(hb, 0, *db, 0, bytes);
    st.synchronize();
    return db;
}
}  // namespace

void RopeTables::init(const Device& dev, const Stream& st, int max_seq_len, bool half_width, bool use_2d) {
    max_pos = max_seq_len;
    dim0 = half_width ? 32u : 64u;
    decomposed_2d = use_2d;
    std::vector<float> cw, sw, cc, sc;
    uint32_t d1_w = 0, d2_w = 1, d1_c = 0, d2_c = 1;
    build_rope_pair(max_pos, 10000.0, 0, 16.0, 32.0, 1.0, half_width, use_2d, d1_w, d2_w, cw, sw);
    build_rope_pair(max_pos, 160000.0, 65536, 16.0, 32.0, 1.0, half_width, use_2d, d1_c, d2_c, cc, sc);
    dim1 = d1_w;
    dim2 = d2_w;
    (void)d1_c;
    (void)d2_c;
    cos_win = upload_f32(dev, st, cw);
    sin_win = upload_f32(dev, st, sw);
    cos_cmp = upload_f32(dev, st, cc);
    sin_cmp = upload_f32(dev, st, sc);
}

// ============================================================================
// IdxPagePool (Phase 4A Wave 3 Device Wrapper around IdxPageAllocator)
// ============================================================================

IdxPagePool::IdxPagePool() = default;
IdxPagePool::~IdxPagePool() = default;

void IdxPagePool::init(const Device& dev, const Stream& st, int n_phys_slots, int num_frames,
                       bool reserve_dummy_sink) {
    if (num_frames <= 0) {
        throw std::invalid_argument("IdxPagePool::init: num_frames must be > 0");
    }
    int phys_frames = std::min(num_frames, KvGeometry::kMaxSingleBankFrames);
    int user_frames = phys_frames;
    int32_t sink_frame = -1;
    if (reserve_dummy_sink) {
        phys_frames = std::min(num_frames + 1, KvGeometry::kMaxSingleBankFrames);
        if (phys_frames >= 2) {
            user_frames = phys_frames - 1;
            sink_frame = int32_t(user_frames);
        }
    }
    const uint64_t pool_bytes = uint64_t(phys_frames) * uint64_t(KvGeometry::kFrameB);
    pt_src_stride_bytes_ = align_up(uint64_t(n_phys_slots) * uint64_t(KvGeometry::kMaxPages) * sizeof(int32_t));
    const uint64_t pt_total_bytes = 4ull * pt_src_stride_bytes_;

    dev_ = &dev;
    pool_arena_ = std::make_unique<DeviceBuffer>(dev, pool_bytes);
    pt_arena_ = std::make_unique<DeviceBuffer>(dev, pt_total_bytes);
    for (int s = 0; s < 4; ++s) {
        pt_dev_addrs_[size_t(s)] = pt_arena_->address() + uint64_t(s) * pt_src_stride_bytes_;
    }
    alloc_.init(n_phys_slots, user_frames, pool_arena_->address(), /*enforce_single_bank=*/true, sink_frame);
    reset(st);
}

void IdxPagePool::reset(const Stream& st, DirectRuntime* rt, uint64_t zero_u8_kern) {
    if (!active()) return;
    alloc_.reset();
    if (rt != nullptr && zero_u8_kern != 0ull && ((pool_arena_->size() & 255ull) == 0ull)) {
        if (!reset_pool_plan_) {
            reset_pool_plan_ = std::make_unique<DirectPlan>(*rt);
            auto& pl = *reset_pool_plan_;
            constexpr uint64_t kChunk = 256ull << 20;
            const uint64_t base = pool_arena_->address();
            for (uint64_t done = 0; done < pool_arena_->size(); done += kChunk) {
                const uint64_t n = std::min(kChunk, pool_arena_->size() - done);
                DirectTpcTensor t{};
                t.addr = base + done;
                t.dtype = DType::U8;
                t.dims = 3;
                t.sizes[0] = 256u;
                t.sizes[1] = uint32_t(n >> 8);
                t.sizes[2] = 1u;
                t.sizes[3] = 1u;
                t.sizes[4] = 1u;
                t.strides[0] = 1u;
                t.strides[1] = 256u;
                t.strides[2] = uint32_t(n);
                pl.add_tpc_grid(zero_u8_kern, std::span<const DirectTpcTensor>(&t, 1), {},
                                {24u, 1u, 1u, 1u, 1u}, 0u, 24u, -1, 0u, -1, 0xa);
            }
            pl.prepare();
        }
        reset_pool_plan_->run();
    } else {
        constexpr uint64_t kChunk = 256ull << 20;
        for (uint64_t done = 0; done < pool_arena_->size(); done += kChunk) {
            const uint64_t n = std::min(kChunk, pool_arena_->size() - done);
            st.zero(*pool_arena_, done, n);
        }
        st.synchronize();
    }
    sync_all_pt(st);
}

void IdxPagePool::sync_all_pt(const Stream& st) {
    if (!active() || !dev_) return;
    HostBuffer hb(*dev_, pt_arena_->size());
    std::memset(hb.data(), 0xff, pt_arena_->size());  // poison -1 across all padding too
    auto* dst = hb.as<uint8_t>();
    const size_t src_b = alloc_.pt_src_bytes();
    for (int s = 0; s < 4; ++s) {
        std::memcpy(dst + uint64_t(s) * pt_src_stride_bytes_, alloc_.pt_host_src(s), src_b);
    }
    st.upload(hb, 0, *pt_arena_, 0, pt_arena_->size());
    st.synchronize();
}

void IdxPagePool::sync_dirty_pt(DirectRuntime& rt, const std::vector<std::pair<int, int>>& dirty) {
    if (dirty.empty() || !active()) return;
    constexpr uint32_t kRowBytes = uint32_t(KvGeometry::kMaxPages * sizeof(int32_t));
    constexpr size_t kMaxBatch = 32u;
    DirectRuntime::PdmaH2D batch[kMaxBatch];
    size_t i = 0;
    while (i < dirty.size()) {
        const size_t n = std::min(kMaxBatch, dirty.size() - i);
        for (size_t k = 0; k < n; ++k) {
            const int s = dirty[i + k].first;
            const int sl = dirty[i + k].second;
            batch[k] = {
                alloc_.pt_host_slot(s, sl),
                pt_dev_addrs_[size_t(s)] + uint64_t(sl) * uint64_t(kRowBytes),
                kRowBytes,
            };
        }
        rt.pdma_h2d_scatter_sync(std::span<const DirectRuntime::PdmaH2D>(batch, n));
        i += n;
    }
}

void IdxPagePool::zero_dirty_frames_and_sync_pt(DirectRuntime& rt, const Stream& st,
                                                const std::vector<int>& new_frames,
                                                const std::vector<std::pair<int, int>>& dirty) {
    bool zeroed_any = false;
    for (int pg : new_frames) {
        if (alloc_.is_frame_sc_dirty(pg)) {
            st.zero(*pool_arena_, alloc_.frame_sc_off(pg), KvGeometry::kPageScB);
            alloc_.clear_frame_sc_dirty(pg);
            zeroed_any = true;
        }
    }
    if (zeroed_any) st.synchronize();
    sync_dirty_pt(rt, dirty);
}

void IdxPagePool::execute_evac_and_sync_pt(DirectRuntime& rt, const Stream& st,
                                           const std::vector<FrameEvacMove>& moves,
                                           const std::vector<std::pair<int, int>>& dirty) {
    if (!moves.empty()) {
        // Every evac move has src_frame >= f_beg > dst_frame -> pairwise disjoint -> 1 batched D2D ioctl + 1 sync!
        const uint64_t base = pool_arena_->address();
        std::vector<uint64_t> srcs(moves.size()), dsts(moves.size()), szs(moves.size(), KvGeometry::kFrameB);
        for (size_t i = 0; i < moves.size(); ++i) {
            srcs[i] = base + alloc_.frame_data_off(moves[i].src_frame);
            dsts[i] = base + alloc_.frame_data_off(moves[i].dst_frame);
        }
        // Strict ordering: D2D frame copies MUST complete before publishing new page-table entries!
        st.copy_d2d_multi(srcs.data(), dsts.data(), szs.data(), moves.size());
    }
    sync_dirty_pt(rt, dirty);
}

bool IdxPagePool::try_ensure_mapped_for_tokens(DirectRuntime& rt, const Stream& st, int slot, int tokens) {
    if (!active() || tokens <= 0) return true;
    std::vector<int> new_frames;
    std::vector<std::pair<int, int>> dirty;
    if (!alloc_.ensure_mapped_for_tokens(slot, tokens, &new_frames, &dirty)) {
        return false;
    }
    zero_dirty_frames_and_sync_pt(rt, st, new_frames, dirty);
    return true;
}

bool IdxPagePool::ensure_mapped_for_tokens(DirectRuntime& rt, const Stream& st, int slot, int tokens) {
    return try_ensure_mapped_for_tokens(rt, st, slot, tokens);
}

bool IdxPagePool::map_slot_to_sink_for_tokens(DirectRuntime& rt, int slot, int tokens) {
    if (!active() || tokens <= 0) return true;
    std::vector<std::pair<int, int>> dirty;
    if (!alloc_.map_slot_to_sink_for_tokens(slot, tokens, &dirty)) {
        return false;
    }
    sync_dirty_pt(rt, dirty);
    return true;
}

bool IdxPagePool::try_ensure_mapped_src(DirectRuntime& rt, const Stream& st, int src, int slot, int rows_hi) {
    if (!active() || rows_hi <= 0) return true;
    std::vector<int> new_frames;
    std::vector<std::pair<int, int>> dirty;
    if (!alloc_.ensure_mapped_src(src, slot, rows_hi, &new_frames, &dirty)) {
        return false;
    }
    zero_dirty_frames_and_sync_pt(rt, st, new_frames, dirty);
    return true;
}

void IdxPagePool::ensure_mapped_src(DirectRuntime& rt, const Stream& st, int src, int slot, int rows_hi) {
    if (!try_ensure_mapped_src(rt, st, src, slot, rows_hi)) {
        throw std::runtime_error("IdxPagePool: exhausted 544 KiB frames mapping src=" + std::to_string(src) +
                                 " slot=" + std::to_string(slot) + " rows=" + std::to_string(rows_hi));
    }
}

void IdxPagePool::release_slot(DirectRuntime* rt, const Stream& st, int slot) {
    if (!active()) return;
    std::vector<int> freed;
    std::vector<std::pair<int, int>> dirty;
    alloc_.release_slot(slot, &freed, &dirty);
    if (dirty.empty()) return;
    if (rt) {
        sync_dirty_pt(*rt, dirty);
    } else {
        sync_all_pt(st);
    }
}

void IdxPagePool::swap_slots(DirectRuntime& rt, int a, int b) {
    if (!active() || a == b) return;
    std::vector<std::pair<int, int>> dirty;
    alloc_.swap_slots(a, b, &dirty);
    sync_dirty_pt(rt, dirty);
}

bool IdxPagePool::copy_slot_pages(DirectRuntime& rt, const Stream& st, int src_slot, int dst_slot, int seq_len) {
    if (!active() || src_slot == dst_slot) return true;
    if (alloc_.slot_has_sink_pages(src_slot)) {
        throw std::logic_error("IdxPagePool::copy_slot_pages: refusing to copy from a slot containing dummy sink_frame");
    }
    const int saved_res = alloc_.reserved_pages_of(dst_slot);
    release_slot(&rt, st, dst_slot);
    if (saved_res > 0) {
        (void)alloc_.reserve_pages(dst_slot, saved_res);
    }
    if (seq_len <= 0) return true;

    // Phase 6 W2.1 (Topic 2A): Share full frozen 8192-row prefix pages via O(1) CoW refcnt (0 D2D copy, 0 frames),
    // and exclusively allocate + D2D-copy only partial tail pages.
    std::vector<std::pair<int, int>> shared_dirty;
    for (int s = 0; s < 4; ++s) {
        const int ratio = KvGeometry::ratio_of(s);
        const int full_pages = (seq_len / ratio) / KvGeometry::kPageRows;
        for (int pg = 0; pg < full_pages && pg < KvGeometry::kMaxPages; ++pg) {
            (void)alloc_.share_page_from(s, src_slot, dst_slot, pg, &shared_dirty);
        }
    }
    if (!shared_dirty.empty()) {
        sync_dirty_pt(rt, shared_dirty);
    }
    if (!try_ensure_mapped_for_tokens(rt, st, dst_slot, seq_len)) {
        // Atomic OOM rollback: release any CoW shared refs attached to dst_slot (preserving reservation).
        release_slot(&rt, st, dst_slot);
        if (saved_res > 0) {
            (void)alloc_.reserve_pages(dst_slot, saved_res);
        }
        return false;
    }

    std::vector<uint64_t> src_a, dst_a, sz_a;
    src_a.reserve(16);
    dst_a.reserve(16);
    sz_a.reserve(16);
    const uint64_t pool_base = pool_arena_->address();
    for (int s = 0; s < 4; ++s) {
        const int ratio = KvGeometry::ratio_of(s);
        const int rows = (seq_len + ratio - 1) / ratio;
        const int n_pg = KvGeometry::pages_for_rows(rows);
        for (int pg = 0; pg < n_pg; ++pg) {
            const int32_t sp = alloc_.page_of(s, src_slot, pg);
            const int32_t dp = alloc_.page_of(s, dst_slot, pg);
            if (sp >= 0 && dp >= 0 && sp != dp) {
                src_a.push_back(pool_base + alloc_.frame_data_off(sp));
                dst_a.push_back(pool_base + alloc_.frame_data_off(dp));
                sz_a.push_back(uint64_t(KvGeometry::kFrameB));
            }
        }
    }
    if (!src_a.empty()) {
        st.copy_d2d_multi(src_a.data(), dst_a.data(), sz_a.data(), src_a.size());
    }
    alloc_.bump_frame_gen_for_tokens(dst_slot, 0, seq_len);
    return true;
}

bool IdxPagePool::try_attach_shared_page(DirectRuntime& rt, int src, int dst_slot, int logical_pg,
                                         const SharedIdxPageKey& key,
                                         std::vector<std::pair<int, int>>* batch_dirty) {
    if (!active()) return false;
    if (batch_dirty) {
        return alloc_.try_attach_shared_page(src, dst_slot, logical_pg, key, batch_dirty);
    }
    std::vector<std::pair<int, int>> dirty;
    if (!alloc_.try_attach_shared_page(src, dst_slot, logical_pg, key, &dirty)) return false;
    sync_dirty_pt(rt, dirty);
    return true;
}

bool IdxPagePool::cow_ensure_writable_tokens(DirectRuntime& rt, const Stream& st, int slot, int tok_lo, int tok_hi) {
    if (!active() || tok_hi <= tok_lo) return true;
    const int lo = std::max(0, tok_lo);
    bool any_needed = false;
    int need_new_frames = 0;
    for (int s = 0; s < 4; ++s) {
        const int ratio = KvGeometry::ratio_of(s);
        const int pg_lo = (lo / ratio) / KvGeometry::kPageRows;
        const int pg_hi = std::min(KvGeometry::kMaxPages - 1,
                                   ((tok_hi + ratio - 1) / ratio + 4) / KvGeometry::kPageRows);
        for (int pg = pg_lo; pg <= pg_hi; ++pg) {
            if (alloc_.needs_cow_on_write(s, slot, pg)) {
                any_needed = true;
                if (alloc_.is_page_shared(s, slot, pg)) {
                    ++need_new_frames;
                }
            }
        }
    }
    if (!any_needed) {
        alloc_.bump_frame_gen_for_tokens(slot, lo, tok_hi);
        return true;
    }
    // Atomic OOM pre-check: never half-split pages across sources if insufficient free frames remain!
    if (need_new_frames > alloc_.free_frames()) return false;

    std::vector<uint64_t> src_a, dst_a, sz_a;
    std::vector<std::pair<int, int>> dirty;
    const uint64_t pool_base = pool_arena_->address();
    for (int s = 0; s < 4; ++s) {
        const int ratio = KvGeometry::ratio_of(s);
        const int pg_lo = (lo / ratio) / KvGeometry::kPageRows;
        const int pg_hi = std::min(KvGeometry::kMaxPages - 1,
                                   ((tok_hi + ratio - 1) / ratio + 4) / KvGeometry::kPageRows);
        for (int pg = pg_lo; pg <= pg_hi; ++pg) {
            if (!alloc_.needs_cow_on_write(s, slot, pg)) continue;
            int src_p = -1, dst_p = -1;
            const CowSplitStatus status = alloc_.cow_split_page(s, slot, pg, src_p, dst_p, &dirty);
            if (status == CowSplitStatus::OutOfFrames) {
                if (!src_a.empty()) st.copy_d2d_multi(src_a.data(), dst_a.data(), sz_a.data(), src_a.size());
                sync_dirty_pt(rt, dirty);
                return false;
            }
            if (status == CowSplitStatus::SplitCopied && src_p >= 0 && dst_p >= 0) {
                src_a.push_back(pool_base + alloc_.frame_data_off(src_p));
                dst_a.push_back(pool_base + alloc_.frame_data_off(dst_p));
                sz_a.push_back(uint64_t(KvGeometry::kFrameB));
            }
        }
    }
    if (!src_a.empty()) {
        st.copy_d2d_multi(src_a.data(), dst_a.data(), sz_a.data(), src_a.size());
    }
    sync_dirty_pt(rt, dirty);
    alloc_.bump_frame_gen_for_tokens(slot, lo, tok_hi);
    return true;
}

bool IdxPagePool::borrow_solo(DirectRuntime& rt, const Stream& st, int solo_frames, int active_slots,
                              uint64_t& out_base_addr) {
    out_base_addr = 0ull;
    if (!active()) return false;
    int start_frame = -1;
    std::vector<FrameEvacMove> moves;
    std::vector<std::pair<int, int>> dirty;
    if (!alloc_.borrow_solo(solo_frames, kv_now_ms(), active_slots, start_frame, moves, dirty)) {
        return false;
    }
    execute_evac_and_sync_pt(rt, st, moves, dirty);
    out_base_addr = pool_arena_->address() + uint64_t(start_frame) * uint64_t(KvGeometry::kFrameB);
    return true;
}

void IdxPagePool::release_solo() {
    if (!active()) return;
    alloc_.release_solo(kv_now_ms());
}

bool IdxPagePool::borrow_stage(DirectRuntime& rt, const Stream& st, int stage_frames, uint64_t& out_base_addr,
                               int reserve_headroom_frames) {
    out_base_addr = 0ull;
    if (!active()) return false;
    int start_frame = -1;
    std::vector<FrameEvacMove> moves;
    std::vector<std::pair<int, int>> dirty;
    if (!alloc_.borrow_stage(stage_frames, start_frame, moves, dirty, reserve_headroom_frames)) {
        return false;
    }
    execute_evac_and_sync_pt(rt, st, moves, dirty);
    out_base_addr = pool_arena_->address() + uint64_t(start_frame) * uint64_t(KvGeometry::kFrameB);
    return true;
}

void IdxPagePool::release_stage() {
    if (!active()) return;
    alloc_.release_stage();
}

// ============================================================================
// CompressedKvCache
// ============================================================================

void CompressedKvCache::init(const Device& dev, const Stream& st, int max_seq, int slots, bool compact_cmp_en,
                        int host_offload_hbm_rows, bool compact_idx_en, bool index_mirror_en, bool compact_win_en,
                        bool stream_idx_mirror_en, bool paged_idx_en) {
    max_seq_len = max_seq;
    max_slots = std::max(1, slots);
    max_cmp_r2 = std::max(4096, (((max_seq + 1) / 2 + 4 + 4095) & ~4095));
    max_cmp_r1 = std::max(4096, ((max_seq + 4 + 4095) & ~4095));
    compact_cmp = compact_cmp_en;
    compact_idx = compact_idx_en;
    compact_win = compact_win_en;
    index_mirror = compact_idx_en && index_mirror_en;
    stream_idx_mirror = index_mirror && stream_idx_mirror_en;
    idx_mirror_cap = stream_idx_mirror ? 65536 : max_cmp_r1;
    host_offload = (host_offload_hbm_rows > 0) && compact_cmp_en;
    paged_idx = paged_idx_en && compact_idx_en && host_offload;
    if (host_offload) {
        // Round hot-row pool capacity to a power of 2 >= 1024 (safe for >= 2x kIdxTopK).
        int cap = 1024;
        while (cap < host_offload_hbm_rows && cap < max_cmp_r1) cap <<= 1;
        hbm_cmp_r2 = std::min(max_cmp_r2, cap);
        hbm_cmp_r1 = std::min(max_cmp_r1, cap);
    } else {
        hbm_cmp_r2 = max_cmp_r2;
        hbm_cmp_r1 = max_cmp_r1;
    }
    if (!paged_idx) {
        compact_kv::calc_stage_solo_caps(max_seq, host_offload, stage_max_seq, stage_cmp_r2, stage_cmp_r1, solo_cmp_rows);
        if (hbm_cmp_r1 >= KvGeometry::kSoloRowsDefault) solo_cmp_rows = 0;
        stage_active_r2 = stage_cmp_r2;
        stage_active_r1 = stage_cmp_r1;
    } else {
        // Wave 3 paged mode: 0 B static PrefillStage / SoloRegion / idx_k; populated in init_paged_pool()!
        stage_max_seq = 0;
        stage_cmp_r2 = 0;
        stage_cmp_r1 = 0;
        stage_active_r2 = 0;
        stage_active_r1 = 0;
        solo_cmp_rows = 0;
    }

    uint64_t off = 0;
    auto alloc = [&](uint64_t bytes) -> uint64_t {
        off = align_up(off);
        const uint64_t cur = off;
        off += bytes;
        return cur;
    };

    const uint64_t S = uint64_t(max_slots);
    uint64_t win_off[kNumLayers], win_sc_off[kNumLayers]{};
    for (int l = 0; l < kNumLayers; ++l) {
        win_off[l] = alloc(S * win_slot_bytes());
        if (compact_win) win_sc_off[l] = alloc(S * win_sc_slot_bytes());
    }
    uint64_t mtp_win_off[kNumMtpLayers];
    for (int m = 0; m < kNumMtpLayers; ++m)
        mtp_win_off[m] = alloc(S * mtp_win_slot_bytes());

    uint64_t cmp_off[4], cmp_sc_off[4]{}, idx_off[4]{}, idx_sc_off[4]{}, idx_mir_off[4]{};
    uint64_t stage_off[4]{}, stage_sc_off[4]{}, solo_off[4]{}, solo_sc_off[4]{};
    uint64_t stream_mir_off = 0;
    for (int s = 0; s < 4; ++s) {
        cmp_off[s] = alloc(S * cmp_slot_bytes(s));
        if (compact_cmp) cmp_sc_off[s] = alloc(S * cmp_sc_slot_bytes(s));
        if (!paged_idx) {
            idx_off[s] = alloc(S * idx_slot_bytes(s));
            if (compact_idx) {
                idx_sc_off[s] = alloc(S * idx_sc_slot_bytes(s));
                if (index_mirror && !stream_idx_mirror) idx_mir_off[s] = alloc(idx_mirror_bytes(s));
            }
        } else if (index_mirror && !stream_idx_mirror) {
            idx_mir_off[s] = alloc(idx_mirror_bytes(s));
        }
    }
    if (!paged_idx && stage_cmp_r1 > 0) {
        for (int s = 0; s < 4; ++s) {
            const uint64_t sc = uint64_t(stage_cmp_cap(s));
            stage_off[s] = alloc(sc * 256ull);
            stage_sc_off[s] = alloc(sc * 32ull);
        }
    }
    if (!paged_idx && solo_cmp_rows > 0) {
        for (int s = 0; s < 4; ++s) {
            solo_off[s] = alloc(uint64_t(solo_cmp_rows) * 256ull);
            solo_sc_off[s] = alloc(uint64_t(solo_cmp_rows) * 32ull);
        }
    }
    if (stream_idx_mirror) {
        stream_mir_off = alloc(65536ull * uint64_t(kIdxDim) * 2ull);  // Single 16 MiB 64K-key streaming window!
    }

    uint64_t ckv_off[3], csc_off[3];
    for (int s = 0; s < 3; ++s) {
        ckv_off[s] = alloc(S * comp_state_slot_bytes());
        csc_off[s] = alloc(S * comp_state_slot_bytes());
    }

    off = align_up(off);
    arena = std::make_unique<DeviceBuffer>(dev, off);
    const uint64_t base = arena->address();
    for (int l = 0; l < kNumLayers; ++l) {
        win_kv_addr[l] = base + win_off[l];
        win_kv_sc_addr[l] = compact_win ? (base + win_sc_off[l]) : 0ull;
    }
    for (int m = 0; m < kNumMtpLayers; ++m) mtp_win_kv_addr[m] = base + mtp_win_off[m];
    for (int s = 0; s < 4; ++s) {
        cmp_kv_addr[s] = base + cmp_off[s];
        cmp_kv_sc_addr[s] = compact_cmp ? (base + cmp_sc_off[s]) : 0ull;
        idx_k_addr[s] = (!paged_idx) ? (base + idx_off[s]) : 0ull;
        idx_k_sc_addr[s] = (!paged_idx && compact_idx) ? (base + idx_sc_off[s]) : 0ull;
        idx_mirror_addr[s] = index_mirror ? (base + (stream_idx_mirror ? stream_mir_off : idx_mir_off[s])) : 0ull;
        stage_cmp_kv_addr[s] = (!paged_idx && stage_cmp_r1 > 0) ? (base + stage_off[s]) : 0ull;
        stage_cmp_kv_sc_addr[s] = (!paged_idx && stage_cmp_r1 > 0) ? (base + stage_sc_off[s]) : 0ull;
        solo_cmp_kv_addr[s] = (!paged_idx && solo_cmp_rows > 0) ? (base + solo_off[s]) : 0ull;
        solo_cmp_kv_sc_addr[s] = (!paged_idx && solo_cmp_rows > 0) ? (base + solo_sc_off[s]) : 0ull;
    }
    for (int s = 0; s < 3; ++s) {
        comp_kv_state_addr[s] = base + ckv_off[s];
        comp_sc_state_addr[s] = base + csc_off[s];
    }
    reset(dev, st);
}

void CompressedKvCache::init_paged_pool(const Device& dev, const Stream& st, int num_frames,
                                        bool reserve_dummy_sink) {
    if (!paged_idx) return;
    idx_pool.init(dev, st, max_slots, num_frames, reserve_dummy_sink);
    const int P = idx_pool.num_frames();

    // SoloRegion capability: anchored at fixed top-of-pool [P - 34 .. P) when dynamically leased!
    // Precomputing fixed top addresses lets dspark_c1_ bind them once (0 plan rebuilds, 0 static HBM cost).
    // Phase 5 Wave 1.2 Fix #1: When Decode hot-row capacity R_dec >= kSoloRowsDefault (16384), skip SoloRegion
    // (saves 34 frames AND prevents C=1 from shrinking from R_dec=32K/64K down to 16384!).
    if (host_offload && max_seq_len > 16384 &&
        hbm_cmp_r1 < KvGeometry::kSoloRowsDefault &&
        P >= KvGeometry::kSoloFramesDefault + 8) {
        solo_cmp_rows = KvGeometry::kSoloRowsDefault;
        uint64_t p = idx_pool.base_addr() + uint64_t(P - KvGeometry::kSoloFramesDefault) * uint64_t(KvGeometry::kFrameB);
        for (int s = 0; s < 4; ++s) {
            solo_cmp_kv_addr[s] = p;
            p += uint64_t(solo_cmp_rows) * 256ull;
            solo_cmp_kv_sc_addr[s] = p;
            p += uint64_t(solo_cmp_rows) * 32ull;
        }
    } else {
        solo_cmp_rows = 0;
        for (int s = 0; s < 4; ++s) {
            solo_cmp_kv_addr[s] = 0ull;
            solo_cmp_kv_sc_addr[s] = 0ull;
        }
    }

    // PrefillStage capability: dynamic high-end tail borrow up to max_seq_len (128K / 512K / 1M)!
    stage_max_seq = host_offload ? KvGeometry::max_stage_seq_for_frames(P, max_seq_len) : 0;
    if (stage_max_seq > 0) {
        KvGeometry::stage_caps_for_tokens(stage_max_seq, stage_cmp_r2, stage_cmp_r1);
    } else {
        stage_cmp_r2 = 0;
        stage_cmp_r1 = 0;
    }
    stage_active_r2 = 0;
    stage_active_r1 = 0;
    for (int s = 0; s < 4; ++s) {
        stage_cmp_kv_addr[s] = 0ull;
        stage_cmp_kv_sc_addr[s] = 0ull;
    }
}

bool CompressedKvCache::borrow_prefill_stage(DirectRuntime& rt, const Stream& st, int total_tokens, int slot) {
    if (!has_prefill_stage() || total_tokens <= 0 || total_tokens > stage_max_seq) return false;
    if (!paged_idx) return true;

    int r2 = 0, r1 = 0;
    KvGeometry::stage_caps_for_tokens(total_tokens, r2, r1);
    r2 = std::min(r2, stage_cmp_r2);
    r1 = std::min(r1, stage_cmp_r1);
    const int n_frames = KvGeometry::stage_frames_for_tokens(total_tokens);
    if (n_frames <= 0) return false;

    if (idx_pool.allocator().stage_leased()) {
        if (stage_active_r2 >= r2 && stage_active_r1 >= r1 && stage_cmp_kv_addr[0] != 0ull) {
            return true;
        }
        release_prefill_stage();
    }

    // Reserve enough free frames for ALL unmapped committed idx_k pages + this prefill's remaining idx_k growth
    // so borrowing PrefillStage can never starve either this prefill or any already-admitted active decode slot.
    const int need_self = KvGeometry::pages_for_tokens(total_tokens);
    int headroom = 0;
    if (slot >= 0 && slot < max_slots) {
        const int mapped_self = idx_pool.allocator().mapped_pages_of(slot);
        const int rem_self = std::max(0, need_self - mapped_self);
        if (slot == max_slots - 1 && idx_pool.allocator().reserved_pages_of(slot) == 0) {
            // Staging dummy_slot: destination slot's admission reservation already resides in unmapped_reserved_pages().
            headroom = std::max(idx_pool.allocator().unmapped_reserved_pages(), rem_self);
        } else {
            const int unmapped_other = idx_pool.allocator().unmapped_reserved_pages(slot);
            const int self_commit = std::max(idx_pool.allocator().reserved_pages_of(slot), need_self);
            const int self_unmapped = std::max(0, self_commit - mapped_self);
            headroom = unmapped_other + self_unmapped;
        }
    } else {
        headroom = std::max(idx_pool.allocator().unmapped_reserved_pages(), need_self);
    }

    uint64_t base = 0ull;
    if (!idx_pool.borrow_stage(rt, st, n_frames, base, headroom)) {
        return false;
    }
    stage_active_r2 = r2;
    stage_active_r1 = r1;
    uint64_t p = base;
    for (int s = 0; s < 4; ++s) {
        const uint64_t rows = uint64_t((s < 3) ? r2 : r1);
        stage_cmp_kv_addr[s] = p;
        p += rows * 256ull;
        stage_cmp_kv_sc_addr[s] = p;
        p += rows * 32ull;
    }
    return true;
}

void CompressedKvCache::release_prefill_stage() {
    if (!paged_idx) return;
    idx_pool.release_stage();
    stage_active_r2 = 0;
    stage_active_r1 = 0;
    for (int s = 0; s < 4; ++s) {
        stage_cmp_kv_addr[s] = 0ull;
        stage_cmp_kv_sc_addr[s] = 0ull;
    }
}

bool CompressedKvCache::borrow_solo_region(DirectRuntime& rt, const Stream& st, int active_slots) {
    if (!has_solo_region()) return false;
    if (!paged_idx) return true;
    uint64_t base = 0ull;
    if (!idx_pool.borrow_solo(rt, st, KvGeometry::kSoloFramesDefault, active_slots, base)) {
        return false;
    }
    if (base != solo_cmp_kv_addr[0]) {
        idx_pool.release_solo();
        throw std::logic_error("CompressedKvCache::borrow_solo_region: SoloRegion top-of-pool address invariant violated");
    }
    return true;
}

void CompressedKvCache::release_solo_region() {
    if (!paged_idx) return;
    idx_pool.release_solo();
}

void CompressedKvCache::reset(const Device& /*dev*/, const Stream& st, DirectRuntime* rt) {
    if (rt != nullptr && zero_u8_kern_ != 0ull && arena && ((arena->size() & 255ull) == 0ull)) {
        if (!reset_arena_plan_) {
            reset_arena_plan_ = std::make_unique<DirectPlan>(*rt);
            auto& pl = *reset_arena_plan_;
            constexpr uint64_t kChunk = 256ull << 20;  // 256 MiB = 1M x 256B vectors (32-bit safe)
            const uint64_t base = arena->address();
            for (uint64_t done = 0; done < arena->size(); done += kChunk) {
                const uint64_t n = std::min(kChunk, arena->size() - done);
                DirectTpcTensor t{};
                t.addr = base + done;
                t.dtype = DType::U8;
                t.dims = 3;
                t.sizes[0] = 256u;
                t.sizes[1] = uint32_t(n >> 8);
                t.sizes[2] = 1u;
                t.sizes[3] = 1u;
                t.sizes[4] = 1u;
                t.strides[0] = 1u;
                t.strides[1] = 256u;
                t.strides[2] = uint32_t(n);
                pl.add_tpc_grid(zero_u8_kern_, std::span<const DirectTpcTensor>(&t, 1), {},
                                {24u, 1u, 1u, 1u, 1u}, 0u, 24u, -1, 0u, -1, 0xa);
            }
            pl.prepare();
        }
        reset_arena_plan_->run();
    } else {
        constexpr uint64_t kChunk = 256ull << 20;
        for (uint64_t done = 0; done < arena->size(); done += kChunk) {
            const uint64_t n = std::min(kChunk, arena->size() - done);
            st.zero(*arena, done, n);
        }
        st.synchronize();
    }
    if (paged_idx && idx_pool.active()) {
        idx_pool.reset(st, rt, zero_u8_kern_);
        stage_active_r2 = 0;
        stage_active_r1 = 0;
        for (int s = 0; s < 4; ++s) {
            stage_cmp_kv_addr[s] = 0ull;
            stage_cmp_kv_sc_addr[s] = 0ull;
        }
    }
}

CompressedKvCache::CompressedKvCache() = default;
CompressedKvCache::~CompressedKvCache() = default;
void CompressedKvCache::set_zero_kernel(uint64_t isa) {
    zero_u8_kern_ = isa;
    reset_arena_plan_.reset();
    reset_slot_plan_.reset();
}

void CompressedKvCache::reset_slot(const Device& /*dev*/, const Stream& st, int slot, DirectRuntime* rt) {
    if (slot < 0 || slot >= max_slots) return;
    // Phase 9B W9B.2: 24-TPC 3D-strided zeroing kernel replaces 51-57 sequential synMemsetD32Async + stream syncs!
    const uint64_t win_stride = (kNumLayers > 1) ? (win_kv_addr[1] - win_kv_addr[0]) : 0ull;
    const uint64_t win_sc_stride = (compact_win && kNumLayers > 1) ? (win_kv_sc_addr[1] - win_kv_sc_addr[0]) : 0ull;
    const uint64_t mtp_stride = (kNumMtpLayers > 1) ? (mtp_win_kv_addr[1] - mtp_win_kv_addr[0]) : 0ull;
    const uint64_t comp_stride = comp_kv_state_addr[1] - comp_kv_state_addr[0];
    const uint64_t comp_sc_stride = comp_sc_state_addr[1] - comp_sc_state_addr[0];
    bool strides_uniform = (win_stride > 0ull && win_stride < (1ull << 32)) &&
                           (!compact_win || (win_sc_stride > 0ull && win_sc_stride < (1ull << 32))) &&
                           (mtp_stride > 0ull && mtp_stride < (1ull << 32)) &&
                           (comp_stride > 0ull && comp_stride < (1ull << 32)) &&
                           (comp_sc_stride > 0ull && comp_sc_stride < (1ull << 32));
    for (int l = 1; strides_uniform && l < kNumLayers; ++l) {
        if (win_kv_addr[l] - win_kv_addr[l - 1] != win_stride) strides_uniform = false;
        if (compact_win && (win_kv_sc_addr[l] - win_kv_sc_addr[l - 1] != win_sc_stride)) strides_uniform = false;
    }
    for (int m = 1; strides_uniform && m < kNumMtpLayers; ++m) {
        if (mtp_win_kv_addr[m] - mtp_win_kv_addr[m - 1] != mtp_stride) strides_uniform = false;
    }
    for (int s = 1; strides_uniform && s < 3; ++s) {
        if (comp_kv_state_addr[s] - comp_kv_state_addr[s - 1] != comp_stride) strides_uniform = false;
        if (comp_sc_state_addr[s] - comp_sc_state_addr[s - 1] != comp_sc_stride) strides_uniform = false;
    }
    const bool tpc_zero_ok =
        (rt != nullptr) && (zero_u8_kern_ != 0ull) && strides_uniform &&
        ((win_slot_bytes() & 255ull) == 0ull) &&
        (!compact_win || ((win_sc_slot_bytes() & 255ull) == 0ull)) &&
        ((mtp_win_slot_bytes() & 255ull) == 0ull) &&
        ((comp_state_slot_bytes() & 255ull) == 0ull);
    bool cmp_aligned = true;
    if (compact_cmp) {
        for (int s = 0; s < 4; ++s) {
            if ((cmp_sc_slot_bytes(s) & 255ull) != 0ull) cmp_aligned = false;
        }
    }
    if (compact_idx && !paged_idx) {
        for (int s = 0; s < 4; ++s) {
            if ((idx_sc_slot_bytes(s) & 255ull) != 0ull) cmp_aligned = false;
        }
    }
    if (tpc_zero_ok && cmp_aligned) {
        if (!reset_slot_plan_) {
            reset_slot_plan_ = std::make_unique<DirectPlan>(*rt);
            auto& pl = *reset_slot_plan_;
            auto add_z3d = [&](uint64_t addr, uint64_t plane_bytes, uint32_t n_planes, uint32_t stride_bytes, int tag) {
                if (plane_bytes == 0ull || n_planes == 0u) return;
                DirectTpcTensor t{};
                t.addr = addr;
                t.dtype = DType::U8;
                t.dims = 3;
                t.sizes[0] = 256u;
                t.sizes[1] = uint32_t(plane_bytes >> 8);
                t.sizes[2] = n_planes;
                t.sizes[3] = 1u;
                t.sizes[4] = 1u;
                t.strides[0] = 1u;
                t.strides[1] = 256u;
                t.strides[2] = (n_planes > 1u) ? stride_bytes : uint32_t(plane_bytes);
                t.strides[3] = 0u;
                t.strides[4] = 0u;
                const int tt[1] = {tag};
                pl.add_tpc_grid(zero_u8_kern_, std::span<const DirectTpcTensor>(&t, 1), {},
                                {24u, 1u, 1u, 1u, 1u}, 0u, 24u, -1, 0u, -1, 0xa,
                                std::span<const int>(tt, 1));
            };
            add_z3d(win_addr(0, 0), win_slot_bytes(), uint32_t(kNumLayers), uint32_t(win_stride), 0);
            if (compact_win) {
                add_z3d(win_sc_addr(0, 0), win_sc_slot_bytes(), uint32_t(kNumLayers), uint32_t(win_sc_stride), 1);
            }
            add_z3d(mtp_win_addr(0, 0), mtp_win_slot_bytes(), uint32_t(kNumMtpLayers), uint32_t(mtp_stride), 2);
            add_z3d(comp_kv_addr(0, 0), comp_state_slot_bytes(), 3u, uint32_t(comp_stride), 3);
            add_z3d(comp_sc_addr(0, 0), comp_state_slot_bytes(), 3u, uint32_t(comp_sc_stride), 4);
            if (compact_cmp) {
                for (int s = 0; s < 4; ++s) {
                    add_z3d(cmp_sc_addr(s, 0), cmp_sc_slot_bytes(s), 1u, 0u, 10 + s);
                }
            }
            if (compact_idx && !paged_idx) {
                for (int s = 0; s < 4; ++s) {
                    add_z3d(idx_sc_addr(s, 0), idx_sc_slot_bytes(s), 1u, 0u, 20 + s);
                }
            }
            pl.prepare();
        }
        auto& pl = *reset_slot_plan_;
        pl.patch_addr(0, win_addr(0, slot));
        if (compact_win) pl.patch_addr(1, win_sc_addr(0, slot));
        pl.patch_addr(2, mtp_win_addr(0, slot));
        pl.patch_addr(3, comp_kv_addr(0, slot));
        pl.patch_addr(4, comp_sc_addr(0, slot));
        if (compact_cmp) {
            for (int s = 0; s < 4; ++s) {
                if (cmp_sc_slot_bytes(s) > 0ull) pl.patch_addr(10 + s, cmp_sc_addr(s, slot));
            }
        }
        if (compact_idx && !paged_idx) {
            for (int s = 0; s < 4; ++s) {
                if (idx_sc_slot_bytes(s) > 0ull) pl.patch_addr(20 + s, idx_sc_addr(s, slot));
            }
        }
        pl.run();
    } else {
        const uint64_t base = arena->address();
        for (int l = 0; l < kNumLayers; ++l) {
            st.zero(*arena, win_addr(l, slot) - base, win_slot_bytes());
            if (compact_win) st.zero(*arena, win_sc_addr(l, slot) - base, win_sc_slot_bytes());
        }
        for (int m = 0; m < kNumMtpLayers; ++m)
            st.zero(*arena, mtp_win_addr(m, slot) - base, mtp_win_slot_bytes());
        for (int s = 0; s < 3; ++s) {
            st.zero(*arena, comp_kv_addr(s, slot) - base, comp_state_slot_bytes());
            st.zero(*arena, comp_sc_addr(s, slot) - base, comp_state_slot_bytes());
        }
        if (compact_cmp) {
            for (int s = 0; s < 4; ++s)
                st.zero(*arena, cmp_sc_addr(s, slot) - base, cmp_sc_slot_bytes(s));
        }
        if (compact_idx && !paged_idx) {
            for (int s = 0; s < 4; ++s)
                st.zero(*arena, idx_sc_addr(s, slot) - base, idx_sc_slot_bytes(s));
        }
        st.synchronize();
    }
    if (paged_idx && idx_pool.active()) {
        // Preserve any 4b admission page reservation on `slot` across prefill reset (full release uses kv_release).
        const int saved_res = idx_pool.allocator().reserved_pages_of(slot);
        idx_pool.release_slot(rt, st, slot);
        if (saved_res > 0) {
            (void)idx_pool.allocator_mut().reserve_pages(slot, saved_res);
        }
    }
}

}  // namespace g2m
