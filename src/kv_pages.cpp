#include "g2m/kv_pages.hpp"

#include <algorithm>
#include <bit>
#include <stdexcept>
#include <string>

namespace g2m {

void IdxPageAllocator::init(int n_phys_slots, int num_frames, uint64_t pool_base_addr,
                            bool enforce_single_bank, int32_t sink_frame) {
    if (n_phys_slots <= 0) {
        throw std::invalid_argument("IdxPageAllocator: n_phys_slots must be > 0");
    }
    if (num_frames <= 0 || num_frames > KvGeometry::kMaxBitsetFrames) {
        throw std::invalid_argument("IdxPageAllocator: num_frames out of range (" + std::to_string(num_frames) + ")");
    }
    const int total_phys = (sink_frame >= 0) ? (int(sink_frame) + 1) : num_frames;
    if (sink_frame >= 0 && sink_frame < num_frames) {
        throw std::invalid_argument("IdxPageAllocator: sink_frame must be >= num_frames (outside user pool)");
    }
    if (enforce_single_bank && total_phys > KvGeometry::kMaxSingleBankFrames) {
        throw std::invalid_argument("IdxPageAllocator: total_phys=" + std::to_string(total_phys) +
                                    " exceeds Gaudi2 32-bit AGU single-bank ceiling (" +
                                    std::to_string(KvGeometry::kMaxSingleBankFrames) + ")");
    }
    n_phys_slots_ = n_phys_slots;
    num_frames_ = num_frames;
    sink_frame_ = sink_frame;
    n_words_ = (num_frames + 63) / 64;
    pool_base_addr_ = pool_base_addr;

    owners_.assign(size_t(num_frames_), FrameOwner{});
    page_refcnt_.assign(size_t(num_frames_), 0u);
    frame_shared_key_.assign(size_t(num_frames_), SharedIdxPageKey{});
    shared_key_map_.clear();
    frame_sc_dirty_.assign(size_t(num_frames_), 0u);
    frame_gen_.assign(size_t(num_frames_), 0u);
    pt_host_.assign(size_t(KvGeometry::kNumSrcs) * size_t(n_phys_slots_) * size_t(KvGeometry::kMaxPages), -1);
    mapped_per_slot_.assign(size_t(n_phys_slots_), 0);
    reserved_per_slot_.assign(size_t(n_phys_slots_), 0);

    reset();
}

void IdxPageAllocator::reset() {
    free_bits_.fill(0ull);
    for (int w = 0; w < n_words_; ++w) {
        const int rem = num_frames_ - w * 64;
        free_bits_[size_t(w)] = (rem >= 64) ? ~0ull : ((1ull << rem) - 1ull);
    }
    std::fill(owners_.begin(), owners_.end(), FrameOwner{});
    std::fill(page_refcnt_.begin(), page_refcnt_.end(), uint16_t(0));
    std::fill(frame_shared_key_.begin(), frame_shared_key_.end(), SharedIdxPageKey{});
    shared_key_map_.clear();
    std::fill(frame_sc_dirty_.begin(), frame_sc_dirty_.end(), 0u);
    for (uint32_t& g : frame_gen_) ++g;
    std::fill(pt_host_.begin(), pt_host_.end(), -1);
    std::fill(mapped_per_slot_.begin(), mapped_per_slot_.end(), 0);
    std::fill(reserved_per_slot_.begin(), reserved_per_slot_.end(), 0);

    free_frames_ = num_frames_;
    used_idx_frames_ = 0;
    total_reserved_pages_ = 0;
    low_watermark_ = 0;
    shared_page_refs_ = 0;

    solo_leased_ = false;
    solo_start_frame_ = num_frames_;
    solo_frames_ = 0;
    last_solo_release_ms_ = 0;
    has_solo_release_ts_ = false;

    stage_leased_ = false;
    stage_start_frame_ = num_frames_;
    stage_frames_ = 0;
    timeout_remap_inflight_ = 0;
}

int32_t IdxPageAllocator::page_of(int src, int slot, int logical_pg) const noexcept {
    if (src < 0 || src >= KvGeometry::kNumSrcs || slot < 0 || slot >= n_phys_slots_ ||
        logical_pg < 0 || logical_pg >= KvGeometry::kMaxPages) {
        return -1;
    }
    return pt_val(src, slot, logical_pg);
}

void IdxPageAllocator::bump_frame_gen_for_tokens(int slot, int tok_lo, int tok_hi) noexcept {
    if (!initialized() || slot < 0 || slot >= n_phys_slots_ || tok_hi <= tok_lo || tok_hi <= 0) return;
    const int lo = std::max(0, tok_lo);
    for (int s = 0; s < KvGeometry::kNumSrcs; ++s) {
        const int ratio = KvGeometry::ratio_of(s);
        const int row0 = lo / ratio;
        const int row1 = (tok_hi + ratio - 1) / ratio;
        if (row1 <= row0) continue;
        const int pg0 = row0 >> KvGeometry::kPageShift;
        if (pg0 >= KvGeometry::kMaxPages) continue;
        const int pg1 = std::min(KvGeometry::kMaxPages - 1, (row1 - 1) >> KvGeometry::kPageShift);
        for (int pg = pg0; pg <= pg1; ++pg) {
            const int32_t phys = pt_val(s, slot, pg);
            if (phys >= 0 && phys < num_frames_ && !is_sink_frame(phys) &&
                owners_[size_t(phys)].kind == FrameKind::IdxPage &&
                page_refcnt_[size_t(phys)] <= 1u) {
                uint32_t& g = frame_gen_[size_t(phys)];
                if (++g == 0u) ++g;
            }
        }
    }
}

int IdxPageAllocator::mapped_pages_of(int slot) const noexcept {
    if (slot < 0 || slot >= n_phys_slots_) return 0;
    return mapped_per_slot_[size_t(slot)];
}

int IdxPageAllocator::reserved_pages_of(int slot) const noexcept {
    if (slot < 0 || slot >= n_phys_slots_) return 0;
    return reserved_per_slot_[size_t(slot)];
}

int IdxPageAllocator::admission_free_pages() const noexcept {
    if (!initialized()) return 0;
    // Physical idx_k frames currently occupied + logical unmapped reservations across active slots.
    // Identical to sum_s max(mapped[s], reserved[s]) when refcnt==1 everywhere, and avoids double-counting
    // shared CoW physical frames when refcnt > 1!
    const int committed_idx = used_idx_frames_ + unmapped_reserved_pages();
    // High-end Solo/Stage leases are transient (reclaimable), so admission checks against total idx_k capacity
    // minus currently committed idx_k pages (while live runtime mapping still checks actual free_frames_).
    const int avail = num_frames_ - committed_idx;
    return (avail > 0) ? avail : 0;
}

int IdxPageAllocator::unmapped_reserved_pages(int exclude_slot) const noexcept {
    if (!initialized()) return 0;
    int unmapped = 0;
    for (int s = 0; s < n_phys_slots_; ++s) {
        if (s == exclude_slot) continue;
        const int rem = reserved_per_slot_[size_t(s)] - mapped_per_slot_[size_t(s)];
        if (rem > 0) unmapped += rem;
    }
    return unmapped;
}

int IdxPageAllocator::freed_admission_pages_on_release(int slot) const noexcept {
    if (!initialized() || slot < 0 || slot >= n_phys_slots_) return 0;
    const int unmapped_res = std::max(0, reserved_per_slot_[size_t(slot)] - mapped_per_slot_[size_t(slot)]);
    int exclusive_frames = 0;
    for (int s = 0; s < KvGeometry::kNumSrcs; ++s) {
        for (int pg = 0; pg < KvGeometry::kMaxPages; ++pg) {
            const int32_t phys = pt_val(s, slot, pg);
            if (phys >= 0 && phys < num_frames_ && page_refcnt_[size_t(phys)] == 1u) {
                ++exclusive_frames;
            }
        }
    }
    return unmapped_res + exclusive_frames;
}

bool IdxPageAllocator::can_reserve(int pages) const noexcept {
    if (pages <= 0) return true;
    return pages <= admission_free_pages();
}

bool IdxPageAllocator::reserve_pages(int slot, int pages) noexcept {
    if (!initialized() || slot < 0 || slot >= n_phys_slots_ || pages < 0) return false;
    const int old_r = reserved_per_slot_[size_t(slot)];
    const int cur_m = mapped_per_slot_[size_t(slot)];
    const int old_commit = std::max(old_r, cur_m);
    const int new_commit = std::max(pages, cur_m);
    const int delta = new_commit - old_commit;
    if (delta > 0 && delta > admission_free_pages()) return false;
    reserved_per_slot_[size_t(slot)] = pages;
    total_reserved_pages_ += (pages - old_r);
    return true;
}

bool IdxPageAllocator::reserve_slot(int slot, int total_tokens) noexcept {
    return reserve_pages(slot, KvGeometry::pages_for_tokens(total_tokens));
}

void IdxPageAllocator::release_reservation(int slot) noexcept {
    if (!initialized() || slot < 0 || slot >= n_phys_slots_) return;
    total_reserved_pages_ -= reserved_per_slot_[size_t(slot)];
    reserved_per_slot_[size_t(slot)] = 0;
}

int IdxPageAllocator::alloc_lowest_below(int limit) noexcept {
    if (limit <= 0) return -1;
    const int cap = std::min(limit, num_frames_);
    const int max_w = (cap + 63) / 64;
    for (int w = 0; w < max_w; ++w) {
        const uint64_t word = free_bits_[size_t(w)];
        if (word != 0ull) {
            const int bit = std::countr_zero(word);
            const int p = (w << 6) + bit;
            if (p >= cap) return -1;
            clear_bit_free(p);
            --free_frames_;
            return p;
        }
    }
    return -1;
}

int IdxPageAllocator::count_free_below(int limit) const noexcept {
    if (limit <= 0) return 0;
    const int cap = std::min(limit, num_frames_);
    const int full_words = cap >> 6;
    int cnt = 0;
    for (int w = 0; w < full_words; ++w) {
        cnt += std::popcount(free_bits_[size_t(w)]);
    }
    const int tail_bits = cap & 63;
    if (tail_bits > 0 && full_words < n_words_) {
        const uint64_t mask = (1ull << tail_bits) - 1ull;
        cnt += std::popcount(free_bits_[size_t(full_words)] & mask);
    }
    return cnt;
}

void IdxPageAllocator::recompute_low_watermark() noexcept {
    int wm = 0;
    for (int p = num_frames_ - 1; p >= 0; --p) {
        if (owners_[size_t(p)].kind == FrameKind::IdxPage) {
            wm = p + 1;
            break;
        }
    }
    low_watermark_ = wm;
}

void IdxPageAllocator::mark_dirty_unique(std::vector<std::pair<int, int>>* out_dirty, int src, int slot) const {
    if (!out_dirty) return;
    for (const auto& kv : *out_dirty) {
        if (kv.first == src && kv.second == slot) return;
    }
    out_dirty->emplace_back(src, slot);
}

int IdxPageAllocator::find_any_slot_for_frame(int src, int logical_pg, int phys_pg, int exclude_slot) const noexcept {
    for (int sl = 0; sl < n_phys_slots_; ++sl) {
        if (sl == exclude_slot) continue;
        if (pt_val(src, sl, logical_pg) == phys_pg) return sl;
    }
    return -1;
}

void IdxPageAllocator::unregister_frame_key(int phys_pg) noexcept {
    if (phys_pg < 0 || phys_pg >= num_frames_) return;
    auto& fk = frame_shared_key_[size_t(phys_pg)];
    if (!fk.valid()) return;
    const auto it = shared_key_map_.find(fk);
    if (it != shared_key_map_.end() && it->second == phys_pg) {
        shared_key_map_.erase(it);
    }
    fk = SharedIdxPageKey{};
}

void IdxPageAllocator::unmap_single_page_ref(int src, int slot, int logical_pg,
                                             std::vector<int>* out_freed_frames,
                                             bool& wm_dirty) {
    const int32_t phys = pt_val(src, slot, logical_pg);
    if (phys < 0) return;
    pt_ref(src, slot, logical_pg) = -1;
    if (sink_frame_ >= num_frames_ && phys == sink_frame_) return;
    --mapped_per_slot_[size_t(slot)];
    if (phys >= num_frames_ || owners_[size_t(phys)].kind != FrameKind::IdxPage) return;
    if (page_refcnt_[size_t(phys)] > 1u) {
        --page_refcnt_[size_t(phys)];
        --shared_page_refs_;
        if (owners_[size_t(phys)].slot == int16_t(slot)) {
            const int rem_sl = find_any_slot_for_frame(src, logical_pg, phys, slot);
            if (rem_sl >= 0) owners_[size_t(phys)].slot = int16_t(rem_sl);
        }
        return;
    }
    unregister_frame_key(phys);
    page_refcnt_[size_t(phys)] = 0u;
    owners_[size_t(phys)] = FrameOwner{};
    frame_sc_dirty_[size_t(phys)] = 1u;
    ++frame_gen_[size_t(phys)];
    set_bit_free(phys);
    ++free_frames_;
    --used_idx_frames_;
    ++total_frees_;
    if (phys + 1 == low_watermark_) wm_dirty = true;
    if (out_freed_frames) out_freed_frames->push_back(phys);
}

bool IdxPageAllocator::ensure_mapped_src(int src, int slot, int rows_hi,
                                         std::vector<int>* out_new_frames,
                                         std::vector<std::pair<int, int>>* out_dirty_slots) {
    if (!initialized() || src < 0 || src >= KvGeometry::kNumSrcs || slot < 0 || slot >= n_phys_slots_) {
        return false;
    }
    if (rows_hi <= 0) return true;
    const int need_pages = KvGeometry::pages_for_rows(rows_hi);
    int missing = 0;
    for (int pg = 0; pg < need_pages; ++pg) {
        const int32_t p = pt_val(src, slot, pg);
        if (is_sink_frame(p)) return false;  // fail closed: never treat discardable sink_frame as a real user frame
        if (p < 0) ++missing;
    }
    if (missing == 0) return true;
    if (missing > free_frames_) return false;

    bool changed = false;
    for (int pg = 0; pg < need_pages; ++pg) {
        if (pt_val(src, slot, pg) >= 0) continue;
        const int phys = alloc_lowest_below(num_frames_);
        if (phys < 0) return false;  // unreachable since missing <= free_frames_
        owners_[size_t(phys)] = FrameOwner{FrameKind::IdxPage, int8_t(src), int16_t(slot), int16_t(pg)};
        page_refcnt_[size_t(phys)] = 1u;
        frame_shared_key_[size_t(phys)] = SharedIdxPageKey{};
        pt_ref(src, slot, pg) = phys;
        ++used_idx_frames_;
        ++mapped_per_slot_[size_t(slot)];
        ++total_allocs_;
        if (phys + 1 > low_watermark_) low_watermark_ = phys + 1;
        if (out_new_frames) out_new_frames->push_back(phys);
        changed = true;
    }
    if (changed) mark_dirty_unique(out_dirty_slots, src, slot);
    return true;
}

bool IdxPageAllocator::ensure_mapped_for_tokens(int slot, int tokens,
                                                std::vector<int>* out_new_frames,
                                                std::vector<std::pair<int, int>>* out_dirty_slots) {
    if (!initialized() || slot < 0 || slot >= n_phys_slots_) return false;
    if (tokens <= 0) return true;
    const int r2_hi = (tokens + 1) / 2 + 4;
    const int r1_hi = tokens + 4;
    // Atomic pre-check across all 4 sources so we never leave a slot half-mapped on OOM.
    int total_missing = 0;
    for (int s = 0; s < KvGeometry::kNumSrcs; ++s) {
        const int np = KvGeometry::pages_for_rows((s < 3) ? r2_hi : r1_hi);
        for (int pg = 0; pg < np; ++pg) {
            const int32_t p = pt_val(s, slot, pg);
            if (is_sink_frame(p)) return false;
            if (p < 0) ++total_missing;
        }
    }
    if (total_missing == 0) return true;
    if (total_missing > free_frames_) return false;

    for (int s = 0; s < KvGeometry::kNumSrcs; ++s) {
        if (!ensure_mapped_src(s, slot, (s < 3) ? r2_hi : r1_hi, out_new_frames, out_dirty_slots)) {
            return false;
        }
    }
    return true;
}

bool IdxPageAllocator::slot_has_sink_pages(int slot) const noexcept {
    if (!has_sink_frame() || slot < 0 || slot >= n_phys_slots_) return false;
    for (int s = 0; s < KvGeometry::kNumSrcs; ++s) {
        for (int pg = 0; pg < KvGeometry::kMaxPages; ++pg) {
            if (pt_val(s, slot, pg) == sink_frame_) return true;
        }
    }
    return false;
}

bool IdxPageAllocator::map_slot_to_sink_for_tokens(int slot, int tokens,
                                                   std::vector<std::pair<int, int>>* out_dirty_slots) {
    if (!has_sink_frame() || slot < 0 || slot >= n_phys_slots_) return false;
    // Fail closed: never mix discardable sink_frame pages with live user frames or reservations on the same slot.
    if (mapped_per_slot_[size_t(slot)] != 0 || reserved_per_slot_[size_t(slot)] != 0) return false;
    if (tokens <= 0) return true;
    const int r2_hi = (tokens + 1) / 2 + 4;
    const int r1_hi = tokens + 4;
    for (int s = 0; s < KvGeometry::kNumSrcs; ++s) {
        const int np = KvGeometry::pages_for_rows((s < 3) ? r2_hi : r1_hi);
        bool changed = false;
        for (int pg = 0; pg < np; ++pg) {
            if (pt_val(s, slot, pg) < 0) {
                pt_ref(s, slot, pg) = sink_frame_;
                changed = true;
            }
        }
        if (changed) mark_dirty_unique(out_dirty_slots, s, slot);
    }
    return true;
}

void IdxPageAllocator::release_slot(int slot,
                                    std::vector<int>* out_freed_frames,
                                    std::vector<std::pair<int, int>>* out_dirty_slots) {
    if (!initialized() || slot < 0 || slot >= n_phys_slots_) return;
    release_reservation(slot);
    bool wm_dirty = false;
    for (int s = 0; s < KvGeometry::kNumSrcs; ++s) {
        bool src_dirty = false;
        for (int pg = 0; pg < KvGeometry::kMaxPages; ++pg) {
            if (pt_val(s, slot, pg) < 0) continue;
            unmap_single_page_ref(s, slot, pg, out_freed_frames, wm_dirty);
            src_dirty = true;
        }
        if (src_dirty) mark_dirty_unique(out_dirty_slots, s, slot);
    }
    if (wm_dirty) recompute_low_watermark();
}

void IdxPageAllocator::swap_slots(int a, int b, std::vector<std::pair<int, int>>* out_dirty_slots) {
    if (!initialized() || a == b || a < 0 || b < 0 || a >= n_phys_slots_ || b >= n_phys_slots_) return;
    if (slot_has_sink_pages(a) || slot_has_sink_pages(b)) {
        throw std::logic_error("IdxPageAllocator::swap_slots: refusing to swap a slot containing dummy sink_frame");
    }
    std::swap(mapped_per_slot_[size_t(a)], mapped_per_slot_[size_t(b)]);
    std::swap(reserved_per_slot_[size_t(a)], reserved_per_slot_[size_t(b)]);
    for (int s = 0; s < KvGeometry::kNumSrcs; ++s) {
        bool changed = false;
        for (int pg = 0; pg < KvGeometry::kMaxPages; ++pg) {
            int32_t& pa = pt_ref(s, a, pg);
            int32_t& pb = pt_ref(s, b, pg);
            if (pa == pb) continue;
            std::swap(pa, pb);
            if (pa >= 0 && pa < num_frames_ && owners_[size_t(pa)].slot == int16_t(b)) {
                owners_[size_t(pa)].slot = int16_t(a);
            }
            if (pb >= 0 && pb < num_frames_ && owners_[size_t(pb)].slot == int16_t(a)) {
                owners_[size_t(pb)].slot = int16_t(b);
            }
            changed = true;
        }
        if (changed) {
            mark_dirty_unique(out_dirty_slots, s, a);
            mark_dirty_unique(out_dirty_slots, s, b);
        }
    }
}

bool IdxPageAllocator::register_shared_page(int src, int slot, int logical_pg, const SharedIdxPageKey& key) {
    if (!initialized() || !key.valid() || key.src != src || key.page_idx != logical_pg) return false;
    const int32_t phys = page_of(src, slot, logical_pg);
    if (phys < 0 || phys >= num_frames_ || owners_[size_t(phys)].kind != FrameKind::IdxPage) return false;
    if (frame_shared_key_[size_t(phys)].valid()) {
        return frame_shared_key_[size_t(phys)] == key;
    }
    const auto it = shared_key_map_.find(key);
    if (it != shared_key_map_.end()) {
        return true;  // another equivalent resident frame is already registered for this content key
    }
    frame_shared_key_[size_t(phys)] = key;
    shared_key_map_.emplace(key, int(phys));
    return true;
}

bool IdxPageAllocator::try_attach_shared_page(int src, int dst_slot, int logical_pg, const SharedIdxPageKey& key,
                                              std::vector<std::pair<int, int>>* out_dirty_slots) {
    if (!initialized() || !key.valid() || key.src != src || key.page_idx != logical_pg ||
        src < 0 || src >= KvGeometry::kNumSrcs || dst_slot < 0 || dst_slot >= n_phys_slots_ ||
        logical_pg < 0 || logical_pg >= KvGeometry::kMaxPages) {
        return false;
    }
    const auto it = shared_key_map_.find(key);
    if (it == shared_key_map_.end()) return false;
    const int phys = it->second;
    if (phys < 0 || phys >= num_frames_ || owners_[size_t(phys)].kind != FrameKind::IdxPage ||
        owners_[size_t(phys)].src != src || owners_[size_t(phys)].page_idx != logical_pg ||
        page_refcnt_[size_t(phys)] == 0u || page_refcnt_[size_t(phys)] >= 65535u) {
        return false;
    }
    if (pt_val(src, dst_slot, logical_pg) == phys) return true;
    bool wm_dirty = false;
    if (pt_val(src, dst_slot, logical_pg) >= 0) {
        unmap_single_page_ref(src, dst_slot, logical_pg, nullptr, wm_dirty);
        if (wm_dirty) recompute_low_watermark();
    }
    pt_ref(src, dst_slot, logical_pg) = phys;
    ++page_refcnt_[size_t(phys)];
    ++mapped_per_slot_[size_t(dst_slot)];
    ++shared_page_refs_;
    ++cow_shares_;
    mark_dirty_unique(out_dirty_slots, src, dst_slot);
    return true;
}

bool IdxPageAllocator::share_page_from(int src, int src_slot, int dst_slot, int logical_pg,
                                       std::vector<std::pair<int, int>>* out_dirty_slots) {
    if (!initialized() || src < 0 || src >= KvGeometry::kNumSrcs ||
        src_slot < 0 || src_slot >= n_phys_slots_ || dst_slot < 0 || dst_slot >= n_phys_slots_ ||
        logical_pg < 0 || logical_pg >= KvGeometry::kMaxPages) {
        return false;
    }
    const int32_t phys = pt_val(src, src_slot, logical_pg);
    if (phys < 0 || phys >= num_frames_ || owners_[size_t(phys)].kind != FrameKind::IdxPage ||
        page_refcnt_[size_t(phys)] == 0u || page_refcnt_[size_t(phys)] >= 65535u) {
        return false;
    }
    if (pt_val(src, dst_slot, logical_pg) == phys) return true;
    bool wm_dirty = false;
    if (pt_val(src, dst_slot, logical_pg) >= 0) {
        unmap_single_page_ref(src, dst_slot, logical_pg, nullptr, wm_dirty);
        if (wm_dirty) recompute_low_watermark();
    }
    pt_ref(src, dst_slot, logical_pg) = phys;
    ++page_refcnt_[size_t(phys)];
    ++mapped_per_slot_[size_t(dst_slot)];
    ++shared_page_refs_;
    ++cow_shares_;
    mark_dirty_unique(out_dirty_slots, src, dst_slot);
    return true;
}

CowSplitStatus IdxPageAllocator::cow_split_page(int src, int slot, int logical_pg,
                                                int& out_src_phys, int& out_dst_phys,
                                                std::vector<std::pair<int, int>>* out_dirty_slots) {
    out_src_phys = -1;
    out_dst_phys = -1;
    if (!initialized() || src < 0 || src >= KvGeometry::kNumSrcs || slot < 0 || slot >= n_phys_slots_ ||
        logical_pg < 0 || logical_pg >= KvGeometry::kMaxPages) {
        return CowSplitStatus::ExclusiveNoOp;
    }
    const int32_t phys = pt_val(src, slot, logical_pg);
    if (phys < 0 || phys >= num_frames_ || owners_[size_t(phys)].kind != FrameKind::IdxPage) {
        return CowSplitStatus::ExclusiveNoOp;
    }
    if (page_refcnt_[size_t(phys)] <= 1u) {
        if (frame_shared_key_[size_t(phys)].valid()) {
            unregister_frame_key(phys);
            return CowSplitStatus::UnregisteredNoCopy;
        }
        return CowSplitStatus::ExclusiveNoOp;
    }
    const int dst = alloc_lowest_below(num_frames_);
    if (dst < 0) return CowSplitStatus::OutOfFrames;

    --page_refcnt_[size_t(phys)];
    --shared_page_refs_;
    if (owners_[size_t(phys)].slot == int16_t(slot)) {
        const int rem_sl = find_any_slot_for_frame(src, logical_pg, phys, slot);
        if (rem_sl >= 0) owners_[size_t(phys)].slot = int16_t(rem_sl);
    }

    owners_[size_t(dst)] = FrameOwner{FrameKind::IdxPage, int8_t(src), int16_t(slot), int16_t(logical_pg)};
    page_refcnt_[size_t(dst)] = 1u;
    frame_shared_key_[size_t(dst)] = SharedIdxPageKey{};
    frame_sc_dirty_[size_t(dst)] = 0u;  // caller performs full 544 KiB D2D copy
    pt_ref(src, slot, logical_pg) = dst;
    ++used_idx_frames_;
    ++total_allocs_;
    ++cow_splits_;
    if (dst + 1 > low_watermark_) low_watermark_ = dst + 1;
    mark_dirty_unique(out_dirty_slots, src, slot);
    out_src_phys = phys;
    out_dst_phys = dst;
    return CowSplitStatus::SplitCopied;
}

bool IdxPageAllocator::borrow_high_range(FrameKind kind, int f_beg, int f_end,
                                         std::vector<FrameEvacMove>& out_moves,
                                         std::vector<std::pair<int, int>>& out_dirty_slots) {
    out_moves.clear();
    if (!initialized() || f_beg < 0 || f_end > num_frames_ || f_beg >= f_end) return false;

    int n_occ = 0;
    for (int p = f_beg; p < f_end; ++p) {
        const FrameKind k = owners_[size_t(p)].kind;
        if (k == FrameKind::Solo || k == FrameKind::PrefillStage) {
            return false;  // collision with another active high-end lease
        }
        if (k == FrameKind::IdxPage) ++n_occ;
    }
    if (n_occ > count_free_below(f_beg)) {
        return false;  // insufficient free low frames to evacuate colliding idx_k pages (atomic no-op)
    }

    // Relocate every colliding IdxPage down into the lowest free frame < f_beg.
    for (int p = f_beg; p < f_end; ++p) {
        if (owners_[size_t(p)].kind == FrameKind::IdxPage) {
            const int dst = alloc_lowest_below(f_beg);
            if (dst < 0) return false;  // unreachable given count_free_below check
            const FrameOwner ow = owners_[size_t(p)];
            const uint16_t rc = page_refcnt_[size_t(p)];
            const SharedIdxPageKey fk = frame_shared_key_[size_t(p)];
            owners_[size_t(dst)] = ow;
            page_refcnt_[size_t(dst)] = rc;
            frame_shared_key_[size_t(dst)] = fk;
            if (fk.valid()) {
                const auto it = shared_key_map_.find(fk);
                if (it != shared_key_map_.end() && it->second == p) {
                    it->second = dst;
                }
            }
            frame_sc_dirty_[size_t(dst)] = 0u;  // full 544 KiB D2D copy overwrites both data and sc
            if (rc <= 1u) {
                pt_ref(ow.src, ow.slot, ow.page_idx) = dst;
                mark_dirty_unique(&out_dirty_slots, ow.src, ow.slot);
            } else {
                for (int sl = 0; sl < n_phys_slots_; ++sl) {
                    if (pt_val(ow.src, sl, ow.page_idx) == p) {
                        pt_ref(ow.src, sl, ow.page_idx) = dst;
                        mark_dirty_unique(&out_dirty_slots, ow.src, sl);
                    }
                }
            }
            out_moves.push_back(FrameEvacMove{p, dst, ow.src, ow.slot, ow.page_idx});
            ++total_evac_moves_;
            // Frame `p` transitions directly from IdxPage -> high lease (bit stays 0, free_frames_ already decremented for dst)
            owners_[size_t(p)] = FrameOwner{kind, -1, -1, -1};
            page_refcnt_[size_t(p)] = 0u;
            frame_shared_key_[size_t(p)] = SharedIdxPageKey{};
        } else {
            // Frame `p` was Free -> claim for high lease
            clear_bit_free(p);
            --free_frames_;
            owners_[size_t(p)] = FrameOwner{kind, -1, -1, -1};
        }
    }
    recompute_low_watermark();
    return true;
}

void IdxPageAllocator::release_high_range(FrameKind kind, int f_beg, int f_end) {
    if (!initialized() || f_beg < 0 || f_end > num_frames_ || f_beg >= f_end) return;
    for (int p = f_beg; p < f_end; ++p) {
        if (owners_[size_t(p)].kind == kind) {
            owners_[size_t(p)] = FrameOwner{};
            frame_sc_dirty_[size_t(p)] = 1u;  // Solo/PrefillStage overwrote the [512..544 KiB) slice with cmp_kv
            ++frame_gen_[size_t(p)];
            set_bit_free(p);
            ++free_frames_;
        }
    }
}

bool IdxPageAllocator::borrow_solo(int solo_frames, uint64_t now_ms, int active_slots,
                                   int& out_start_frame,
                                   std::vector<FrameEvacMove>& out_moves,
                                   std::vector<std::pair<int, int>>& out_dirty_slots) {
    out_moves.clear();
    out_start_frame = -1;
    if (!initialized() || solo_frames <= 0 || solo_frames > num_frames_) return false;

    // ICD-3 CL-3 anti-thrashing: all SoloRegion borrows require active_slots <= 1 && !stage_leased_;
    // SoloRegion > 16K expansion (solo_frames > kSoloFramesDefault) additionally requires >= 500 ms cooldown
    // (matches can_borrow_solo_now exactly so caller gating and allocator admission never diverge).
    if (!solo_leased_) {
        const bool expand_cooldown =
            (solo_frames > KvGeometry::kSoloFramesDefault) && has_solo_release_ts_ &&
            now_ms >= last_solo_release_ms_ &&
            (now_ms - last_solo_release_ms_) < KvGeometry::kSoloExpandCooldownMs;
        if (active_slots > 1 || stage_leased_ || expand_cooldown) {
            ++solo_cooldown_denials_;
            return false;
        }
    }

    if (solo_leased_) {
        if (solo_frames_ == solo_frames) {
            out_start_frame = solo_start_frame_;
            return true;
        }
        return false;  // caller must release_solo before resizing
    }

    const int f_beg = num_frames_ - solo_frames;
    const int f_end = num_frames_;
    if (!borrow_high_range(FrameKind::Solo, f_beg, f_end, out_moves, out_dirty_slots)) {
        return false;
    }
    solo_leased_ = true;
    solo_start_frame_ = f_beg;
    solo_frames_ = solo_frames;
    ++solo_borrows_;
    out_start_frame = f_beg;
    return true;
}

void IdxPageAllocator::release_solo(uint64_t now_ms) {
    if (!solo_leased_) return;
    release_high_range(FrameKind::Solo, solo_start_frame_, solo_start_frame_ + solo_frames_);
    solo_leased_ = false;
    solo_start_frame_ = num_frames_;
    solo_frames_ = 0;
    last_solo_release_ms_ = now_ms;
    has_solo_release_ts_ = true;
}

bool IdxPageAllocator::borrow_stage(int stage_frames,
                                    int& out_start_frame,
                                    std::vector<FrameEvacMove>& out_moves,
                                    std::vector<std::pair<int, int>>& out_dirty_slots,
                                    int reserve_headroom_frames) {
    out_moves.clear();
    out_start_frame = -1;
    if (!initialized() || stage_frames <= 0 || stage_frames > num_frames_) {
        ++stage_borrow_denials_;
        return false;
    }
    if (stage_leased_) {
        if (stage_frames_ == stage_frames) {
            out_start_frame = stage_start_frame_;
            return true;
        }
        ++stage_borrow_denials_;
        return false;  // caller must release_stage before borrowing a different size
    }

    const int req_headroom = (reserve_headroom_frames > 0) ? reserve_headroom_frames : 0;
    if (free_frames_ - stage_frames < req_headroom) {
        ++stage_borrow_denials_;
        return false;  // leave enough free frames for unmapped reservations + prefilling slot's own idx_k pages
    }

    const int top = solo_leased_ ? solo_start_frame_ : num_frames_;
    const int f_beg = top - stage_frames;
    if (f_beg < 0) {
        ++stage_borrow_denials_;
        return false;
    }
    if (!borrow_high_range(FrameKind::PrefillStage, f_beg, top, out_moves, out_dirty_slots)) {
        ++stage_borrow_denials_;
        return false;
    }
    stage_leased_ = true;
    stage_start_frame_ = f_beg;
    stage_frames_ = stage_frames;
    ++stage_borrows_;
    out_start_frame = f_beg;
    return true;
}

void IdxPageAllocator::release_stage() {
    if (!stage_leased_) return;
    release_high_range(FrameKind::PrefillStage, stage_start_frame_, stage_start_frame_ + stage_frames_);
    stage_leased_ = false;
    stage_start_frame_ = num_frames_;
    stage_frames_ = 0;
}

bool IdxPageAllocator::try_begin_timeout_remap() noexcept {
    if (timeout_remap_inflight_ >= 1) return false;
    timeout_remap_inflight_ = 1;
    return true;
}

void IdxPageAllocator::end_timeout_remap() noexcept {
    if (timeout_remap_inflight_ > 0) --timeout_remap_inflight_;
}

bool IdxPageAllocator::check_invariants() const noexcept {
    if (!initialized()) return true;
    int cnt_free = 0, cnt_idx = 0, cnt_solo = 0, cnt_stage = 0;
    int max_idx_wm = 0;
    int shared_refs_calc = 0;
    std::vector<int> slot_cnt(size_t(n_phys_slots_), 0);
    std::vector<int> frame_pt_cnt(size_t(num_frames_), 0);

    for (int p = 0; p < num_frames_; ++p) {
        const bool bf = is_bit_free(p);
        const auto& ow = owners_[size_t(p)];
        const uint16_t rc = page_refcnt_[size_t(p)];
        if (ow.kind == FrameKind::Free) {
            if (!bf || rc != 0u || frame_shared_key_[size_t(p)].valid()) return false;
            ++cnt_free;
        } else {
            if (bf) return false;
            if (ow.kind == FrameKind::IdxPage) {
                ++cnt_idx;
                max_idx_wm = p + 1;
                if (rc == 0u) return false;
                if (rc > 1u) shared_refs_calc += int(rc - 1u);
                if (ow.src < 0 || ow.src >= KvGeometry::kNumSrcs ||
                    ow.slot < 0 || ow.slot >= n_phys_slots_ ||
                    ow.page_idx < 0 || ow.page_idx >= KvGeometry::kMaxPages) {
                    return false;
                }
                if (pt_val(ow.src, ow.slot, ow.page_idx) != p) return false;
                if (frame_shared_key_[size_t(p)].valid()) {
                    const auto it = shared_key_map_.find(frame_shared_key_[size_t(p)]);
                    if (it == shared_key_map_.end() || it->second != p) return false;
                }
            } else if (ow.kind == FrameKind::Solo) {
                ++cnt_solo;
                if (rc != 0u || frame_shared_key_[size_t(p)].valid()) return false;
                if (!solo_leased_ || p < solo_start_frame_ || p >= solo_start_frame_ + solo_frames_) return false;
            } else if (ow.kind == FrameKind::PrefillStage) {
                ++cnt_stage;
                if (rc != 0u || frame_shared_key_[size_t(p)].valid()) return false;
                if (!stage_leased_ || p < stage_start_frame_ || p >= stage_start_frame_ + stage_frames_) return false;
            } else {
                return false;
            }
        }
    }
    if (cnt_free != free_frames_ || cnt_idx != used_idx_frames_ ||
        cnt_solo != solo_frames_ || cnt_stage != stage_frames_) {
        return false;
    }
    if (cnt_free + cnt_idx + cnt_solo + cnt_stage != num_frames_) return false;
    if (low_watermark_ != max_idx_wm) return false;
    if (shared_refs_calc != shared_page_refs_) return false;

    for (const auto& [k, p] : shared_key_map_) {
        if (!k.valid() || p < 0 || p >= num_frames_ || owners_[size_t(p)].kind != FrameKind::IdxPage) return false;
        if (!(frame_shared_key_[size_t(p)] == k)) return false;
    }

    // Reverse check: every non-negative pt entry must point to a matching IdxPage owner (shared frames may have >1 slot).
    for (int s = 0; s < KvGeometry::kNumSrcs; ++s) {
        for (int sl = 0; sl < n_phys_slots_; ++sl) {
            for (int pg = 0; pg < KvGeometry::kMaxPages; ++pg) {
                const int32_t p = pt_val(s, sl, pg);
                if (p < 0) {
                    if (p != -1) return false;
                    continue;
                }
                if (sink_frame_ >= num_frames_ && p == sink_frame_) continue;
                if (p >= num_frames_) return false;
                const auto& ow = owners_[size_t(p)];
                if (ow.kind != FrameKind::IdxPage || ow.src != s || ow.page_idx != pg) {
                    return false;
                }
                ++frame_pt_cnt[size_t(p)];
                ++slot_cnt[size_t(sl)];
            }
        }
    }
    for (int sl = 0; sl < n_phys_slots_; ++sl) {
        if (slot_cnt[size_t(sl)] != mapped_per_slot_[size_t(sl)]) return false;
    }
    for (int p = 0; p < num_frames_; ++p) {
        if (frame_pt_cnt[size_t(p)] != int(page_refcnt_[size_t(p)])) return false;
    }
    return true;
}

PagePoolStats IdxPageAllocator::stats() const noexcept {
    PagePoolStats st;
    st.total_frames = num_frames_;
    st.free_frames = free_frames_;
    st.used_idx_frames = used_idx_frames_;
    st.solo_frames = solo_frames_;
    st.stage_frames = stage_frames_;
    st.reserved_pages = total_reserved_pages_;
    st.low_watermark = low_watermark_;
    st.shared_page_refs = shared_page_refs_;
    st.total_allocs = total_allocs_;
    st.total_frees = total_frees_;
    st.total_evac_moves = total_evac_moves_;
    st.solo_borrows = solo_borrows_;
    st.stage_borrows = stage_borrows_;
    st.stage_borrow_denials = stage_borrow_denials_;
    st.solo_cooldown_denials = solo_cooldown_denials_;
    st.cow_shares = cow_shares_;
    st.cow_splits = cow_splits_;
    return st;
}

// ============================================================================
// PagedKvBlockPool (ICD-V2-3)
// ============================================================================

void PagedKvBlockPool::init(const PagedKvPoolConfig& cfg, uint32_t num_slots, uint32_t total_blocks,
                            uint64_t pool_base_addr) {
    if (cfg.page_tokens == 0u || cfg.frame_bytes == 0ull || num_slots == 0u || total_blocks == 0u) {
        throw std::invalid_argument("PagedKvBlockPool::init: invalid geometry/capacity");
    }
    cfg_ = cfg;
    num_slots_ = num_slots;
    total_blocks_ = total_blocks;
    pool_base_addr_ = pool_base_addr;
    slots_.assign(num_slots_, SlotExtent{});
    used_blocks_ = 0u;
    free_blocks_ = total_blocks_;
    reserved_blocks_ = 0u;
    rebuild_free_list();
}

void PagedKvBlockPool::reset() {
    for (auto& sl : slots_) sl = SlotExtent{};
    used_blocks_ = 0u;
    free_blocks_ = total_blocks_;
    reserved_blocks_ = 0u;
    rebuild_free_list();
}

uint32_t PagedKvBlockPool::blocks_for_tokens(uint32_t tokens) const noexcept {
    if (tokens == 0u || cfg_.page_tokens == 0u) return 0u;
    const uint64_t b = (uint64_t(tokens) + uint64_t(cfg_.page_tokens) - 1ull) / uint64_t(cfg_.page_tokens);
    return (b > 0xFFFFFFFFull) ? 0xFFFFFFFFu : uint32_t(b);
}

PagedKvBlockPool::SlotExtent PagedKvBlockPool::slot_extent(uint32_t slot) const noexcept {
    if (slot >= num_slots_) return SlotExtent{};
    return slots_[slot];
}

uint32_t PagedKvBlockPool::slot_capacity_tokens(uint32_t slot) const noexcept {
    if (slot >= num_slots_) return 0u;
    const uint64_t toks = uint64_t(slots_[slot].num_blocks) * uint64_t(cfg_.page_tokens);
    return (toks > 0xFFFFFFFFull) ? 0xFFFFFFFFu : uint32_t(toks);
}

uint64_t PagedKvBlockPool::slot_base_addr(uint32_t slot) const noexcept {
    if (slot >= num_slots_ || slots_[slot].num_blocks == 0u) return 0ull;
    return pool_base_addr_ + uint64_t(slots_[slot].start_block) * cfg_.frame_bytes;
}

uint32_t PagedKvBlockPool::admission_free_blocks() const noexcept {
    uint64_t unmapped_res = 0ull;
    for (const auto& sl : slots_) {
        if (sl.reserved_blocks > sl.num_blocks) {
            unmapped_res += uint64_t(sl.reserved_blocks - sl.num_blocks);
        }
    }
    return (uint64_t(free_blocks_) > unmapped_res) ? uint32_t(uint64_t(free_blocks_) - unmapped_res) : 0u;
}

void PagedKvBlockPool::rebuild_free_list() noexcept {
    free_list_.clear();
    if (total_blocks_ == 0u) {
        used_blocks_ = 0u;
        free_blocks_ = 0u;
        return;
    }
    struct Span {
        uint32_t start;
        uint32_t len;
    };
    std::vector<Span> active;
    active.reserve(num_slots_);
    uint32_t used = 0u;
    for (const auto& sl : slots_) {
        if (sl.num_blocks > 0u) {
            active.push_back(Span{sl.start_block, sl.num_blocks});
            used += sl.num_blocks;
        }
    }
    std::sort(active.begin(), active.end(), [](const Span& a, const Span& b) {
        return a.start < b.start;
    });
    uint32_t cursor = 0u;
    for (const auto& sp : active) {
        if (sp.start > cursor) {
            free_list_.push_back(FreeExtent{cursor, sp.start - cursor});
        }
        cursor = sp.start + sp.len;
    }
    if (cursor < total_blocks_) {
        free_list_.push_back(FreeExtent{cursor, total_blocks_ - cursor});
    }
    used_blocks_ = used;
    free_blocks_ = (total_blocks_ >= used) ? (total_blocks_ - used) : 0u;
}

bool PagedKvBlockPool::plan_ensure_slot(uint32_t slot, uint32_t min_tokens,
                                        uint32_t granularity_blocks, GrowPlan& out_plan) const {
    out_plan = GrowPlan{};
    if (!initialized() || slot >= num_slots_) return false;
    const SlotExtent& cur = slots_[slot];
    const uint32_t raw_blocks = blocks_for_tokens(min_tokens);
    if (cfg_.max_pages_per_slot > 0u && raw_blocks > cfg_.max_pages_per_slot) return false;
    const uint32_t gran = std::max(1u, granularity_blocks);
    uint64_t need64 = (raw_blocks == 0u) ? 0ull : (((uint64_t(raw_blocks) + gran - 1ull) / gran) * gran);
    if (cfg_.max_pages_per_slot > 0u && need64 > uint64_t(cfg_.max_pages_per_slot)) {
        need64 = uint64_t(cfg_.max_pages_per_slot);
    }
    const uint32_t need_blocks = uint32_t(need64);
    if (cur.num_blocks >= need_blocks) {
        out_plan.ok = true;
        out_plan.moved = false;
        out_plan.in_place = false;
        out_plan.old_start = cur.start_block;
        out_plan.old_blocks = cur.num_blocks;
        out_plan.new_start = cur.start_block;
        out_plan.new_blocks = cur.num_blocks;
        return true;
    }
    // Fail-closed OOM check.
    if (uint64_t(free_blocks_) + uint64_t(cur.num_blocks) < uint64_t(need_blocks)) {
        return false;
    }

    // Path 1: Disjoint best-fit free extent >= need_blocks.
    bool found_fit = false;
    FreeExtent best{0u, 0xFFFFFFFFu};
    for (const auto& fe : free_list_) {
        if (fe.len >= need_blocks && fe.len < best.len) {
            best = fe;
            found_fit = true;
        }
    }
    if (found_fit) {
        out_plan.ok = true;
        out_plan.moved = true;
        out_plan.in_place = false;
        out_plan.old_start = cur.start_block;
        out_plan.old_blocks = cur.num_blocks;
        out_plan.new_start = best.start;
        out_plan.new_blocks = need_blocks;
        return true;
    }

    // Path 2: In-place right expansion if contiguous free extent follows immediately.
    if (cur.num_blocks > 0u) {
        const uint32_t cur_end = cur.start_block + cur.num_blocks;
        for (const auto& fe : free_list_) {
            if (fe.start == cur_end && uint64_t(cur.num_blocks) + uint64_t(fe.len) >= uint64_t(need_blocks)) {
                out_plan.ok = true;
                out_plan.moved = true;
                out_plan.in_place = true;
                out_plan.old_start = cur.start_block;
                out_plan.old_blocks = cur.num_blocks;
                out_plan.new_start = cur.start_block;
                out_plan.new_blocks = need_blocks;
                return true;
            }
        }
    }

    // Path 3A: Left-pack ALL active slots strictly left to 0 (overlap-free ascending order).
    // If tail room >= need_blocks, place `slot` disjointly at tail.
    struct ActiveSlot {
        uint32_t id;
        uint32_t start;
        uint32_t len;
    };
    std::vector<ActiveSlot> all_active;
    all_active.reserve(num_slots_);
    for (uint32_t i = 0u; i < num_slots_; ++i) {
        if (slots_[i].num_blocks > 0u) {
            all_active.push_back(ActiveSlot{i, slots_[i].start_block, slots_[i].num_blocks});
        }
    }
    std::sort(all_active.begin(), all_active.end(), [](const ActiveSlot& a, const ActiveSlot& b) {
        return a.start < b.start;
    });
    uint32_t pack_cur = 0u;
    uint32_t slot_after_compact = cur.start_block;
    std::vector<BlockMove> moves_left;
    moves_left.reserve(all_active.size());
    for (const auto& as : all_active) {
        if (pack_cur < as.start) {
            moves_left.push_back(BlockMove{as.id, as.start, pack_cur, as.len});
        }
        if (as.id == slot) slot_after_compact = pack_cur;
        pack_cur += as.len;
    }
    if (cur.num_blocks == 0u || uint64_t(total_blocks_ - pack_cur) >= uint64_t(need_blocks)) {
        out_plan.ok = true;
        out_plan.moved = true;
        out_plan.in_place = false;
        out_plan.old_start = (cur.num_blocks == 0u) ? 0u : slot_after_compact;
        out_plan.old_blocks = cur.num_blocks;
        out_plan.new_start = pack_cur;
        out_plan.new_blocks = need_blocks;
        out_plan.compact_moves = std::move(moves_left);
        return true;
    }

    // Path 3B: High-utilization zero-scratch split compaction around `slot` (guaranteed overlap-free).
    // - Slots strictly left of `slot` slide LEFT to 0 (ascending start order).
    // - Slots strictly right of `slot` slide RIGHT to total_blocks_ (descending start order).
    // - `slot` slides LEFT to left_end (if > left_end), then expands RIGHT in-place up to right_start.
    std::vector<ActiveSlot> left_s;
    std::vector<ActiveSlot> right_s;
    for (const auto& as : all_active) {
        if (as.id == slot) continue;
        if (as.start < cur.start_block) left_s.push_back(as);
        else right_s.push_back(as);
    }
    std::sort(left_s.begin(), left_s.end(), [](const ActiveSlot& a, const ActiveSlot& b) {
        return a.start < b.start;
    });
    std::sort(right_s.begin(), right_s.end(), [](const ActiveSlot& a, const ActiveSlot& b) {
        return a.start > b.start;
    });
    out_plan.compact_moves.clear();
    uint32_t left_end = 0u;
    for (const auto& as : left_s) {
        if (left_end < as.start) {
            out_plan.compact_moves.push_back(BlockMove{as.id, as.start, left_end, as.len});
        }
        left_end += as.len;
    }
    uint32_t right_start = total_blocks_;
    for (const auto& as : right_s) {
        const uint32_t dst = right_start - as.len;
        if (dst > as.start) {
            out_plan.compact_moves.push_back(BlockMove{as.id, as.start, dst, as.len});
        }
        right_start = dst;
    }
    if (cur.start_block > left_end) {
        out_plan.compact_moves.push_back(BlockMove{slot, cur.start_block, left_end, cur.num_blocks});
    }
    out_plan.ok = true;
    out_plan.moved = true;
    out_plan.in_place = true;
    out_plan.old_start = left_end;
    out_plan.old_blocks = cur.num_blocks;
    out_plan.new_start = left_end;
    out_plan.new_blocks = need_blocks;
    return true;
}

void PagedKvBlockPool::commit_grow(uint32_t slot, const GrowPlan& plan) {
    if (!plan.ok || slot >= num_slots_) {
        throw std::logic_error("PagedKvBlockPool::commit_grow: invalid plan or slot");
    }
    for (const auto& mv : plan.compact_moves) {
        if (mv.slot >= num_slots_ || slots_[mv.slot].num_blocks != mv.num_blocks ||
            slots_[mv.slot].start_block != mv.old_start_block) {
            throw std::logic_error("PagedKvBlockPool::commit_grow: stale compact move");
        }
        slots_[mv.slot].start_block = mv.new_start_block;
    }
    slots_[slot].start_block = plan.new_start;
    slots_[slot].num_blocks = plan.new_blocks;
    rebuild_free_list();
    if (!check_invariants()) {
        throw std::logic_error("PagedKvBlockPool::commit_grow: invariant violation");
    }
}

void PagedKvBlockPool::release_slot(uint32_t slot) {
    if (slot >= num_slots_) return;
    if (slots_[slot].reserved_blocks > 0u) {
        reserved_blocks_ -= std::min(reserved_blocks_, slots_[slot].reserved_blocks);
    }
    slots_[slot] = SlotExtent{};
    rebuild_free_list();
}

bool PagedKvBlockPool::can_reserve(uint32_t slot, uint32_t total_tokens) const noexcept {
    if (!initialized() || slot >= num_slots_) return false;
    const uint32_t need = blocks_for_tokens(total_tokens);
    if (cfg_.max_pages_per_slot > 0u && need > cfg_.max_pages_per_slot) return false;
    const SlotExtent& sl = slots_[slot];
    const uint32_t cur_eff = std::max(sl.num_blocks, sl.reserved_blocks);
    if (need <= cur_eff) return true;
    const uint32_t extra = need - cur_eff;
    return admission_free_blocks() >= extra;
}

bool PagedKvBlockPool::reserve_slot(uint32_t slot, uint32_t total_tokens) noexcept {
    if (!can_reserve(slot, total_tokens)) return false;
    const uint32_t need = blocks_for_tokens(total_tokens);
    SlotExtent& sl = slots_[slot];
    if (need > sl.reserved_blocks) {
        reserved_blocks_ += (need - sl.reserved_blocks);
        sl.reserved_blocks = need;
    }
    return true;
}

void PagedKvBlockPool::release_reservation(uint32_t slot) noexcept {
    if (slot >= num_slots_) return;
    SlotExtent& sl = slots_[slot];
    if (sl.reserved_blocks > 0u) {
        reserved_blocks_ -= std::min(reserved_blocks_, sl.reserved_blocks);
        sl.reserved_blocks = 0u;
    }
}

bool PagedKvBlockPool::check_invariants() const noexcept {
    if (!initialized()) return total_blocks_ == 0u && used_blocks_ == 0u && free_blocks_ == 0u;
    struct Span {
        uint32_t start;
        uint32_t end;
    };
    std::vector<Span> spans;
    spans.reserve(num_slots_ + free_list_.size());
    uint32_t used = 0u;
    uint32_t res_sum = 0u;
    for (const auto& sl : slots_) {
        res_sum += sl.reserved_blocks;
        if (sl.num_blocks == 0u) continue;
        if (uint64_t(sl.start_block) + uint64_t(sl.num_blocks) > uint64_t(total_blocks_)) return false;
        used += sl.num_blocks;
        spans.push_back(Span{sl.start_block, sl.start_block + sl.num_blocks});
    }
    uint32_t free_sum = 0u;
    for (const auto& fe : free_list_) {
        if (fe.len == 0u) return false;
        if (uint64_t(fe.start) + uint64_t(fe.len) > uint64_t(total_blocks_)) return false;
        free_sum += fe.len;
        spans.push_back(Span{fe.start, fe.start + fe.len});
    }
    if (used != used_blocks_ || free_sum != free_blocks_ || used + free_sum != total_blocks_) return false;
    if (res_sum != reserved_blocks_) return false;
    // Free list must be strictly sorted and non-adjacent (fully coalesced).
    for (size_t i = 1; i < free_list_.size(); ++i) {
        if (free_list_[i - 1].start + free_list_[i - 1].len >= free_list_[i].start) return false;
    }
    // Union of active + free extents must partition [0 .. total_blocks) exactly with 0 gaps/overlaps.
    std::sort(spans.begin(), spans.end(), [](const Span& a, const Span& b) {
        return a.start < b.start;
    });
    uint32_t cur = 0u;
    for (const auto& sp : spans) {
        if (sp.start != cur) return false;
        cur = sp.end;
    }
    return cur == total_blocks_;
}

}  // namespace g2m
