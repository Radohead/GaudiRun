#include "g2m/host_kv_offload.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <utility>

#if !defined(_WIN32)
#include <sched.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace g2m {

namespace {
constexpr size_t kCmpDataBytes = HostKvChunkStorage::kCmpDataBytes;
constexpr size_t kCmpScBytes = HostKvChunkStorage::kCmpScBytes;
constexpr size_t kIdxTopK = 512;
constexpr size_t kStageCapBytes = 16ull << 20;    // 16 MiB pinned zero-copy PDMA staging buffer (W1.2 / ICD-1)
constexpr size_t kCidxHalfBytes = 4ull << 20;     // 4 MiB logical + 4 MiB remapped c_idxs (covers T <= 2048)
constexpr size_t kCidxStageCapBytes = 2u * kCidxHalfBytes;
// Phase 4A W4.8 (E5-P0): zero-delta dual-buffer slicing of the EXISTING stage buffers (+0 B HBM / +0 B pinned).
constexpr size_t kStageSlotBytes = 8ull << 20;      // stage_raw_ = 2 x 8 MiB fence63 slots (offsets 0 / 8 MiB)
constexpr size_t kCidxRemapSlotBytes = 2ull << 20;  // cidx remap half = 2 x 2 MiB slots (4 MiB / 6 MiB)

inline uint64_t hk_now_us() {
    using namespace std::chrono;
    return uint64_t(duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count());
}

inline int hk_layer_group(int layer_id, int src) {
    switch (layer_id) {
        case 2:  return 0;
        case 8:  return 1;
        case 14: return 2;
        case 20: return 3;
        case 24: return 4;
        case 28: return 5;
        case 32: return 6;
        case 36: return 7;
        default:
            return (src >= 0 && src < 4) ? src : -1;
    }
}
}  // namespace

int HostKvOffloadStore::worker_thread_count() const {
    return pool_ ? pool_->num_threads() : 1;
}

void HostKvOffloadStore::free_table_host(SlotTable& tbl) {
    auto unmap_fn = [this](uint64_t va) {
        if (rt_ && va != 0ull) rt_->unmap_host_pcie(va);
    };
    const size_t freed = tbl.storage.release_all(unmap_fn);
    host_private_bytes_ = (host_private_bytes_ >= freed) ? (host_private_bytes_ - freed) : 0ull;
}

uint64_t HostKvOffloadStore::map_pcie_tracked(DirectRuntime& rt, void* ptr, size_t bytes) {
    const uint64_t t0 = hk_now_us();
    const uint64_t va = rt.map_host_pcie(ptr, bytes);
    const uint64_t dt = hk_now_us() - t0;
    ++stats_v2_.pcie_map_calls;
    stats_v2_.pcie_map_us += dt;
    if (va != 0ull) {
        const uint64_t pool_tag = (va >> 47);
        if (pool_tag == 0x1ffe1ull) ++stats_v2_.pcie_map_2m_hits;
        else ++stats_v2_.pcie_map_4k_fallbacks;
    }
    return va;
}

void HostKvOffloadStore::release_stage_buffers() {
    if (rt_) drain_pending_fence63(*rt_);
    fence63_state_.reset();
    if (rt_) {
        if (stage_dev_va_ != 0ull) {
            rt_->unmap_host_pcie(stage_dev_va_);
            stage_dev_va_ = 0ull;
        }
        if (cidx_stage_dev_va_ != 0ull) {
            rt_->unmap_host_pcie(cidx_stage_dev_va_);
            cidx_stage_dev_va_ = 0ull;
        }
    }
    if (stage_raw_) {
        HostKvSlabArena::free_block(stage_raw_, stage_raw_bytes_, stage_raw_mmap_);
        stage_raw_ = nullptr;
        stage_raw_bytes_ = 0;
        stage_raw_mmap_ = false;
    }
    if (cidx_stage_raw_) {
        HostKvSlabArena::free_block(cidx_stage_raw_, cidx_stage_bytes_, cidx_stage_mmap_);
        cidx_stage_raw_ = nullptr;
        cidx_stage_bytes_ = 0;
        cidx_stage_mmap_ = false;
    }
    stage_buf_.reset();
    last_cidx_logical_ptr_ = nullptr;
    last_cidx_logical_elems_ = 0;
}

HostKvOffloadStore::HostKvOffloadStore() = default;

HostKvOffloadStore::~HostKvOffloadStore() {
    stop_prealloc_.store(true, std::memory_order_release);
    if (prealloc_thr_.joinable()) prealloc_thr_.join();
    pool_.reset();
    for (auto& t : tables_) free_table_host(t);
    auto unmap_fn = [this](uint64_t va) {
        if (rt_ && va != 0ull) rt_->unmap_host_pcie(va);
    };
    slab_arena_.release_all(unmap_fn);
    release_stage_buffers();
}

void HostKvOffloadStore::init(const Device& dev, DirectRuntime& rt, const CompressedKvCache& kv) {
    stop_prealloc_.store(true, std::memory_order_release);
    if (prealloc_thr_.joinable()) prealloc_thr_.join();
    stop_prealloc_.store(false, std::memory_order_release);
    pool_.reset();
    for (auto& t : tables_) free_table_host(t);
    {
        auto old_unmap = [this](uint64_t va) {
            if (rt_ && va != 0ull) rt_->unmap_host_pcie(va);
        };
        slab_arena_.release_all(old_unmap);
    }
    release_stage_buffers();
    tables_.clear();
    slot_to_hid_.clear();
    host_private_bytes_ = 0;
    prealloc_planned_bytes_ = 0;
    stage_owner_slot_ = -1;
    solo_owner_slot_ = -1;
    rt_ = &rt;
    slab_arena_.set_default_unmap([this](uint64_t va) {
        if (rt_ && va != 0ull) rt_->unmap_host_pcie(va);
    });
    enabled_ = kv.host_offload && kv.compact_cmp;
    max_slots_ = kv.max_slots;
    stats_ = {};
    stats_v2_ = {};
    fence63_state_.reset();
    if (!enabled_) return;

    slot_to_hid_.resize(size_t(max_slots_));
    for (int b = 0; b < max_slots_; ++b) slot_to_hid_[size_t(b)] = b;
    tables_.resize(4u * size_t(max_slots_));
    for (int s = 0; s < 4; ++s) {
        const int lcap = kv.cmp_logical_cap(s);
        const int hcap = kv.cmp_hbm_cap(s);
        const int blk_rows = (s < 3) ? 128 : 256;  // PrefixKvLayout::kBlockTokens (256) / ratio
        decode_hbm_cap_[s] = hcap;
        for (int b = 0; b < max_slots_; ++b) {
            auto& tbl = table(s, b);
            tbl.region = KvHbmRegion::Decode;
            tbl.configure_meta(lcap, hcap, blk_rows, {}, &slab_arena_, /*slot_affinity=*/b);
        }
    }

    // Allocate 2 MiB-aligned pinned staging buffers for zero-copy PDMA (NEVER map /dev/shm!; MADV_HUGEPAGE untouched!).
    stage_raw_ = HostKvSlabArena::alloc_2m_aligned(kStageCapBytes, stage_raw_bytes_, stage_raw_mmap_, /*fault_2m=*/true);
    stage_dev_va_ = map_pcie_tracked(rt, stage_raw_, stage_raw_bytes_);
    if (stage_dev_va_ == 0ull) {
        HostKvSlabArena::free_block(stage_raw_, stage_raw_bytes_, stage_raw_mmap_);
        stage_raw_ = nullptr;
        stage_raw_bytes_ = 0;
        stage_raw_mmap_ = false;
        stage_buf_ = std::make_unique<HostBuffer>(dev, kStageCapBytes);
    }
    cidx_stage_raw_ = HostKvSlabArena::alloc_2m_aligned(kCidxStageCapBytes, cidx_stage_bytes_, cidx_stage_mmap_, /*fault_2m=*/true);
    cidx_stage_dev_va_ = map_pcie_tracked(rt, cidx_stage_raw_, cidx_stage_bytes_);
    if (cidx_stage_dev_va_ == 0ull) {
        HostKvSlabArena::free_block(cidx_stage_raw_, cidx_stage_bytes_, cidx_stage_mmap_);
        cidx_stage_raw_ = nullptr;
        cidx_stage_bytes_ = 0;
        cidx_stage_mmap_ = false;
    }
    pool_ = std::make_unique<NumaThreadPool>();
}

void HostKvOffloadStore::reset_slot_to_decode_empty(int slot, CompressedKvCache* kv, bool keep_host_storage) {
    if (stage_owner_slot_ == slot) {
        stage_owner_slot_ = -1;
        if (kv) kv->release_prefill_stage();
    }
    if (solo_owner_slot_ == slot) {
        solo_owner_slot_ = -1;
        if (kv) kv->release_solo_region();
    }
    for (int s = 0; s < 4; ++s) {
        auto& tbl = table(s, slot);
        // Must clear logical_to_hbm via the old hbm_to_logical BEFORE resizing hbm_to_logical down to dcap;
        // otherwise shrinking from Solo(16384)/PrefillStage(up to 524K) to Decode(4096) leaves stale
        // prow values >= 4096 in logical_to_hbm (causing OOB pin_epoch writes and false HBM hits!).
        tbl.clear_mappings();
        tbl.region = KvHbmRegion::Decode;
        const int dcap = decode_hbm_cap_[s];
        if (tbl.hbm_cap != dcap) {
            tbl.resize_hbm_cap(dcap);
        }
        if (!keep_host_storage) {
            free_table_host(tbl);
        }
    }
}

void HostKvOffloadStore::reset(CompressedKvCache* kv) {
    if (!enabled_) return;
    if (rt_) drain_pending_fence63(*rt_);
    fence63_state_.reset();
    stage_owner_slot_ = -1;
    solo_owner_slot_ = -1;
    if (kv) {
        kv->release_prefill_stage();
        kv->release_solo_region();
    }
    for (int b = 0; b < max_slots_; ++b) {
        slot_to_hid_[size_t(b)] = b;
    }
    for (int b = 0; b < max_slots_; ++b) reset_slot_to_decode_empty(b, nullptr, /*keep_host_storage=*/false);
}

void HostKvOffloadStore::reset_slot(int slot, CompressedKvCache* kv) {
    if (!enabled_ || slot < 0 || slot >= max_slots_) return;
    reset_slot_to_decode_empty(slot, kv, /*keep_host_storage=*/false);
}

void HostKvOffloadStore::truncate_slot_valid_len(int slot, int valid_tokens) {
    if (!enabled_ || slot < 0 || slot >= max_slots_ || valid_tokens < 0) return;
    for (int s = 0; s < 4; ++s) {
        const int ratio = (s < 3) ? 2 : 1;
        const int new_rows = (ratio == 2) ? (valid_tokens >> 1) : valid_tokens;
        auto& tbl = table(s, slot);
        if (new_rows < tbl.valid_len) {
            const int hi = std::min(tbl.valid_len, int(tbl.logical_to_hbm.size()));
            for (int lrow = std::max(0, new_rows); lrow < hi; ++lrow) {
                const int prow = tbl.logical_to_hbm[size_t(lrow)];
                if (prow >= 0 && prow < int(tbl.hbm_to_logical.size()) && tbl.hbm_to_logical[size_t(prow)] == lrow) {
                    tbl.hbm_to_logical[size_t(prow)] = -1;
                }
                tbl.logical_to_hbm[size_t(lrow)] = -1;
            }
            tbl.valid_len = new_rows;
            tbl.linear_filled = std::min(tbl.linear_filled, new_rows);
        }
    }
}

void HostKvOffloadStore::swap_slots(int a, int b) {
    if (!enabled_ || a == b || a < 0 || b < 0 || a >= max_slots_ || b >= max_slots_) return;
    std::swap(slot_to_hid_[size_t(a)], slot_to_hid_[size_t(b)]);
    if (stage_owner_slot_ == a) stage_owner_slot_ = b;
    else if (stage_owner_slot_ == b) stage_owner_slot_ = a;
    if (solo_owner_slot_ == a) solo_owner_slot_ = b;
    else if (solo_owner_slot_ == b) solo_owner_slot_ = a;
}

void HostKvOffloadStore::attach_shared_blocks(int src, int slot, std::vector<HostKvChunkStorage::SharedBlockView> views) {
    if (!enabled_ || src < 0 || src >= 4 || slot < 0 || slot >= max_slots_) return;
    table(src, slot).storage.attach_shared(std::move(views));
}

void HostKvOffloadStore::detach_shared_blocks(int slot) {
    if (!enabled_ || slot < 0 || slot >= max_slots_) return;
    for (int s = 0; s < 4; ++s) {
        table(s, slot).storage.detach_shared();
    }
}

int HostKvOffloadStore::shared_rows(int src, int slot) const {
    if (!enabled_ || src < 0 || src >= 4 || slot < 0 || slot >= max_slots_) return 0;
    return table(src, slot).storage.shared_rows;
}

KvHbmRegion HostKvOffloadStore::slot_region(int slot) const {
    if (!enabled_ || slot < 0 || slot >= max_slots_) return KvHbmRegion::Decode;
    return table(0, slot).region;
}

bool HostKvOffloadStore::identity_resident(int src, int slot) const {
    if (!enabled_ || src < 0 || src >= 4 || slot < 0 || slot >= max_slots_) return true;
    return table(src, slot).is_identity_resident();
}

bool HostKvOffloadStore::solo_identity_resident_for(const CompressedKvCache& kv, int slot, int end_pos) const {
    if (!enabled_) return true;
    if (!kv.has_c1_linear_region() || slot < 0 || slot >= max_slots_ || end_pos < 0) return false;
    if (kv.has_solo_region() && kv.paged_idx &&
        !kv.idx_pool.can_borrow_solo_now(KvGeometry::kSoloFramesDefault, /*active_slots=*/1)) {
        return false;
    }
    for (int s = 0; s < 4; ++s) {
        const int ratio = (s < 3) ? 2 : 1;
        const int need_rows = (ratio == 2) ? (end_pos >> 1) : end_pos;
        const int scap = kv.c1_linear_cap(s);
        if (need_rows > scap) return false;
        const auto& tbl = table(s, slot);
        if (tbl.valid_len > scap) return false;
        if (kv.has_solo_region()) {
            if (tbl.region == KvHbmRegion::Solo && !tbl.is_identity_resident()) return false;
        } else {
            if (tbl.region == KvHbmRegion::Decode && !tbl.is_identity_resident()) return false;
        }
    }
    return true;
}

void HostKvOffloadStore::upload_linear_rows(DirectRuntime& rt, const Stream& st, const CompressedKvCache& kv,
                                            int src, int slot, int count) {
    auto& tbl = table(src, slot);
    const int n = std::min(count, tbl.hbm_cap);
    if (n <= 0) return;
    drain_pending_fence63(rt);
    const uint64_t cmp_a = kv.region_cmp_addr(tbl.region, src, slot);
    const uint64_t cmp_sa = kv.region_cmp_sc_addr(tbl.region, src, slot);

    if (stage_dev_va_ != 0ull) {
        const int max_rows = int(kStageCapBytes / (kCmpDataBytes + kCmpScBytes));
        for (int off = 0; off < n; off += max_rows) {
            const int take = std::min(max_rows, n - off);
            const size_t db = size_t(take) * kCmpDataBytes;
            const size_t scb = size_t(take) * kCmpScBytes;
            if (pool_ && take >= 1024) {
                pool_->run([&](int tid, int nt) {
                    const int r0 = int((size_t(take) * size_t(tid)) / size_t(nt));
                    const int r1 = int((size_t(take) * size_t(tid + 1)) / size_t(nt));
                    const int rn = r1 - r0;
                    if (rn <= 0) return;
                    tbl.storage.read_contiguous(off + r0, rn,
                                                stage_raw_ + size_t(r0) * kCmpDataBytes,
                                                stage_raw_ + db + size_t(r0) * kCmpScBytes);
                });
            } else {
                tbl.storage.read_contiguous(off, take, stage_raw_, stage_raw_ + db);
            }
            DirectRuntime::PdmaDevVaXfer h2ds[2] = {
                {stage_dev_va_,      cmp_a  + uint64_t(off) * kCmpDataBytes, uint32_t(db)},
                {stage_dev_va_ + db, cmp_sa + uint64_t(off) * kCmpScBytes,   uint32_t(scb)},
            };
            rt.pdma_h2d_devva_scatter_sync(h2ds);
        }
    } else {
        const DeviceBuffer& dst_buf = kv.region_cmp_buffer(tbl.region);
        const uint64_t buf_base = dst_buf.address();
        const uint64_t data_base_off = cmp_a - buf_base;
        const uint64_t sc_base_off   = cmp_sa - buf_base;
        const int max_rows = int(kStageCapBytes / (kCmpDataBytes + kCmpScBytes));
        auto* sb = stage_buf_->as<uint8_t>();
        for (int off = 0; off < n; off += max_rows) {
            const int take = std::min(max_rows, n - off);
            const size_t db = size_t(take) * kCmpDataBytes;
            const size_t scb = size_t(take) * kCmpScBytes;
            tbl.storage.read_contiguous(off, take, sb, sb + db);
            st.upload(*stage_buf_, 0, dst_buf, data_base_off + uint64_t(off) * kCmpDataBytes, db);
            st.upload(*stage_buf_, db, dst_buf, sc_base_off + uint64_t(off) * kCmpScBytes, scb);
            st.synchronize();
        }
    }
    stats_.h2d_bytes += uint64_t(n) * (kCmpDataBytes + kCmpScBytes);
}

bool HostKvOffloadStore::ensure_slot_region(DirectRuntime& rt, const Stream& st, CompressedKvCache& kv,
                                            int slot, KvHbmRegion target, int total_tokens_hint, int active_slots) {
    if (!enabled_ || slot < 0 || slot >= max_slots_) return (target == KvHbmRegion::Decode);
    if (target == KvHbmRegion::PrefillStage && !kv.has_prefill_stage()) target = KvHbmRegion::Decode;
    if (target == KvHbmRegion::Solo && !kv.has_solo_region()) target = KvHbmRegion::Decode;

    const int eff_stage_tokens = (total_tokens_hint > 0) ? total_tokens_hint : kv.stage_max_seq;

    if (table(0, slot).region == target) {
        if (target == KvHbmRegion::Decode) return true;
        if (target == KvHbmRegion::Solo && solo_owner_slot_ == slot && kv.solo_region_active()) return true;
        if (target == KvHbmRegion::PrefillStage && stage_owner_slot_ == slot && kv.prefill_stage_active()) {
            // Check whether existing borrowed PrefillStage covers the requested total_tokens_hint.
            int need_r2 = 0, need_r1 = 0;
            KvGeometry::stage_caps_for_tokens(eff_stage_tokens, need_r2, need_r1);
            if (kv.stage_cmp_cap(0) >= need_r2 && kv.stage_cmp_cap(3) >= need_r1) {
                return true;
            }
            // Otherwise demote first so we can cleanly re-borrow the larger stage.
            ensure_slot_region(rt, st, kv, slot, KvHbmRegion::Decode);
        }
    }

    // Evict previous exclusive owner back to Decode before granting exclusive region to `slot`.
    if (target == KvHbmRegion::PrefillStage && stage_owner_slot_ >= 0 && stage_owner_slot_ != slot) {
        ensure_slot_region(rt, st, kv, stage_owner_slot_, KvHbmRegion::Decode);
    }
    if (target == KvHbmRegion::Solo && solo_owner_slot_ >= 0 && solo_owner_slot_ != slot) {
        ensure_slot_region(rt, st, kv, solo_owner_slot_, KvHbmRegion::Decode);
    }

    // Release any previous high-end lease currently held by `slot` itself.
    if (stage_owner_slot_ == slot) {
        stage_owner_slot_ = -1;
        kv.release_prefill_stage();
    }
    if (solo_owner_slot_ == slot) {
        solo_owner_slot_ = -1;
        kv.release_solo_region();
    }

    // Acquire dynamic Wave 3 high-end tail lease from IdxPagePool before transitioning `slot`.
    bool entered_requested = true;
    if (target == KvHbmRegion::PrefillStage) {
        if (!kv.borrow_prefill_stage(rt, st, eff_stage_tokens, slot)) {
            // Reclaim SoloRegion (34 frames) if held by another slot, then retry once!
            if (solo_owner_slot_ >= 0) {
                ensure_slot_region(rt, st, kv, solo_owner_slot_, KvHbmRegion::Decode);
            }
            if (!kv.borrow_prefill_stage(rt, st, eff_stage_tokens, slot)) {
                target = KvHbmRegion::Decode;
                entered_requested = false;
            }
        }
    } else if (target == KvHbmRegion::Solo) {
        if (!kv.borrow_solo_region(rt, st, active_slots)) {
            target = KvHbmRegion::Decode;
            entered_requested = false;
        }
    }

    if (target == KvHbmRegion::PrefillStage) stage_owner_slot_ = slot;
    else if (target == KvHbmRegion::Solo) solo_owner_slot_ = slot;

    // Issue #5 P0-4: count actual PrefillStage borrows + measure linear upload time for prompt_cache_timing telemetry.
    const bool count_stage_borrow = (target == KvHbmRegion::PrefillStage) && entered_requested;
    uint64_t stage_upload_us = 0ull;
    if (count_stage_borrow) ++stats_v2_.stage_borrows;

    for (int s = 0; s < 4; ++s) {
        auto& tbl = table(s, slot);
        const int saved_valid = tbl.valid_len;
        const int new_hcap = kv.region_cmp_cap(target, s);
        tbl.region = target;
        tbl.resize_hbm_cap(new_hcap);
        tbl.valid_len = saved_valid;

        if (saved_valid <= 0) {
            tbl.wrapped = false;
            tbl.linear_filled = 0;
        } else if (saved_valid <= new_hcap) {
            // Linearly populate target HBM so cb < 3 and identity_resident fast paths are 100% valid!
            if (count_stage_borrow) {
                const auto t_up0 = std::chrono::steady_clock::now();
                upload_linear_rows(rt, st, kv, s, slot, saved_valid);
                stage_upload_us += uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - t_up0).count());
            } else {
                upload_linear_rows(rt, st, kv, s, slot, saved_valid);
            }
            for (int i = 0; i < saved_valid; ++i) {
                tbl.hbm_to_logical[size_t(i)] = i;
                tbl.logical_to_hbm[size_t(i)] = i;
            }
            tbl.wrapped = false;
            tbl.linear_filled = saved_valid;
        } else {
            // valid_len > new_hcap (>= 1024 > 500 -> always cb == 3): 0 DMA, next remap fetches top-512 cleanly.
            tbl.wrapped = true;
            tbl.linear_filled = 0;
        }
    }
    if (count_stage_borrow) stats_v2_.stage_upload_us += stage_upload_us;
    return entered_requested;
}

bool HostKvOffloadStore::can_ingest_stage_async(DirectRuntime& rt, const CompressedKvCache& kv,
                                                int src, int slot, int logical_start, int count) {
    if (!enabled_ || count <= 0 || src < 0 || src >= 4 || slot < 0 || slot >= max_slots_) return false;
    auto& tbl = table(src, slot);
    // Phase 5 W1.2 Fix #2: Allow async zero-copy PDMA D2H ingest for BOTH active PrefillStage AND
    // linear non-wrapped Decode slots (e.g. R_dec >= prompt_len), avoiding 19.5x sync ingest fallback!
    const bool reg_ok = (tbl.region == KvHbmRegion::PrefillStage && kv.prefill_stage_active()) ||
                        (tbl.region == KvHbmRegion::Decode && !tbl.wrapped);
    if (!reg_ok || logical_start < 0 || logical_start + count > tbl.hbm_cap ||
        logical_start + count > tbl.logical_cap) {
        return false;
    }
    int n_spans = 0;
    uint64_t dst_d[4]{}, dst_s[4]{};
    int span_rows[4]{};
    size_t added = 0;
    auto map_fn = [this, &rt](void* ptr, size_t bytes) -> uint64_t {
        return map_pcie_tracked(rt, ptr, bytes);
    };
    const bool ok = tbl.storage.prepare_async_d2h_spans(logical_start, count, map_fn, &added,
                                                        n_spans, dst_d, dst_s, span_rows);
    host_private_bytes_ += added;
    return ok;
}

uint32_t HostKvOffloadStore::submit_ingest_stage_async(DirectRuntime& rt, const Stream& st, const CompressedKvCache& kv,
                                                       int src, int slot, int logical_start, int count) {
    if (!enabled_ || count <= 0 || src < 0 || src >= 4 || slot < 0 || slot >= max_slots_) return 0u;
    auto& tbl = table(src, slot);
    int n_spans = 0;
    uint64_t dst_d[4]{}, dst_s[4]{};
    int span_rows[4]{};
    size_t added = 0;
    auto map_fn = [this, &rt](void* ptr, size_t bytes) -> uint64_t {
        return map_pcie_tracked(rt, ptr, bytes);
    };
    const bool reg_ok = (tbl.region == KvHbmRegion::PrefillStage && kv.prefill_stage_active()) ||
                        (tbl.region == KvHbmRegion::Decode && !tbl.wrapped);
    const bool async_ok = reg_ok &&
                          logical_start >= 0 && (logical_start + count <= tbl.hbm_cap) &&
                          (logical_start + count <= tbl.logical_cap) &&
                          tbl.storage.prepare_async_d2h_spans(logical_start, count, map_fn, &added,
                                                              n_spans, dst_d, dst_s, span_rows);
    host_private_bytes_ += added;
    if (!async_ok) {
        ++stats_v2_.async_ingest_fallbacks;
        ingest_contiguous(rt, st, kv, src, slot, logical_start, count);
        return 0u;
    }

    const uint64_t t_ing0 = hk_now_us();
    const uint64_t cmp_a = kv.region_cmp_addr(tbl.region, src, slot);
    const uint64_t cmp_sa = kv.region_cmp_sc_addr(tbl.region, src, slot);
    DirectRuntime::PdmaDevVaXfer d2hs[8];
    int nx = 0;
    int cur = logical_start;
    for (int k = 0; k < n_spans; ++k) {
        const uint32_t db = uint32_t(size_t(span_rows[k]) * kCmpDataBytes);
        const uint32_t sb = uint32_t(size_t(span_rows[k]) * kCmpScBytes);
        d2hs[nx++] = {cmp_a + uint64_t(cur) * kCmpDataBytes, dst_d[k], db};
        d2hs[nx++] = {cmp_sa + uint64_t(cur) * kCmpScBytes, dst_s[k], sb};
        cur += span_rows[k];
    }
    const uint32_t credits = rt.submit_pdma_d2h_devva_scatter(
        std::span<const DirectRuntime::PdmaDevVaXfer>(d2hs, size_t(nx)));
    for (int i = 0; i < count; ++i) {
        const int row = logical_start + i;
        const int old_l = tbl.hbm_to_logical[size_t(row)];
        if (old_l >= 0 && old_l != row && tbl.logical_to_hbm[size_t(old_l)] == row) {
            tbl.logical_to_hbm[size_t(old_l)] = -1;
        }
        const int old_p = tbl.logical_to_hbm[size_t(row)];
        if (old_p >= 0 && old_p != row && tbl.hbm_to_logical[size_t(old_p)] == row) {
            tbl.hbm_to_logical[size_t(old_p)] = -1;
        }
        tbl.hbm_to_logical[size_t(row)] = row;
        tbl.logical_to_hbm[size_t(row)] = row;
    }
    tbl.valid_len = std::max(tbl.valid_len, logical_start + count);
    if (!tbl.wrapped && logical_start <= tbl.linear_filled) {
        tbl.linear_filled = std::max(tbl.linear_filled, std::min(tbl.hbm_cap, logical_start + count));
    }
    stats_.d2h_bytes += uint64_t(count) * (kCmpDataBytes + kCmpScBytes);
    stats_.ingest_rows += uint64_t(count);
    stats_v2_.ingest_d2h_us += (hk_now_us() - t_ing0);
    return credits;
}

uint32_t HostKvOffloadStore::submit_ingest_solo_async_all4(DirectRuntime& rt, const Stream& st,
                                                           const CompressedKvCache& kv, int slot,
                                                           int start_pos, int committed) {
    if (!enabled_ || committed <= 0 || slot < 0 || slot >= max_slots_) return 0u;
    const int r2_beg = start_pos >> 1;
    const int r2_end = (start_pos + committed) >> 1;
    const int r2_cnt = std::max(0, r2_end - r2_beg);
    const int starts[4] = {r2_beg, r2_beg, r2_beg, start_pos};
    const int counts[4] = {r2_cnt, r2_cnt, r2_cnt, committed};

    bool async_ok = true;
    int n_spans[4] = {0, 0, 0, 0};
    uint64_t dst_d[4][4]{}, dst_s[4][4]{};
    int span_rows[4][4]{};
    auto map_fn = [this, &rt](void* ptr, size_t bytes) -> uint64_t {
        return map_pcie_tracked(rt, ptr, bytes);
    };
    for (int s = 0; s < 4; ++s) {
        if (counts[s] <= 0) continue;
        auto& tbl = table(s, slot);
        if (tbl.wrapped || starts[s] < 0 || (starts[s] + counts[s] > tbl.hbm_cap) ||
            (starts[s] + counts[s] > tbl.logical_cap)) {
            async_ok = false;
            break;
        }
        if ((tbl.region == KvHbmRegion::Solo && !kv.solo_region_active()) ||
            (tbl.region == KvHbmRegion::PrefillStage && !kv.prefill_stage_active())) {
            async_ok = false;
            break;
        }
        size_t added = 0;
        const bool ok = tbl.storage.prepare_async_d2h_spans(starts[s], counts[s], map_fn, &added,
                                                            n_spans[s], dst_d[s], dst_s[s], span_rows[s]);
        host_private_bytes_ += added;
        if (!ok) {
            async_ok = false;
            break;
        }
    }
    if (!async_ok) {
        ++stats_v2_.async_ingest_fallbacks;
        for (int s = 0; s < 4; ++s) {
            if (counts[s] > 0) ingest_contiguous(rt, st, kv, s, slot, starts[s], counts[s]);
        }
        return 0u;
    }

    const uint64_t t_ing0 = hk_now_us();
    DirectRuntime::PdmaDevVaXfer d2hs[32];
    int nx = 0;
    for (int s = 0; s < 4; ++s) {
        if (counts[s] <= 0) continue;
        auto& tbl = table(s, slot);
        const uint64_t cmp_a = kv.region_cmp_addr(tbl.region, s, slot);
        const uint64_t cmp_sa = kv.region_cmp_sc_addr(tbl.region, s, slot);
        int cur = starts[s];
        for (int k = 0; k < n_spans[s]; ++k) {
            const uint32_t db = uint32_t(size_t(span_rows[s][k]) * kCmpDataBytes);
            const uint32_t sb = uint32_t(size_t(span_rows[s][k]) * kCmpScBytes);
            d2hs[nx++] = {cmp_a + uint64_t(cur) * kCmpDataBytes, dst_d[s][k], db};
            d2hs[nx++] = {cmp_sa + uint64_t(cur) * kCmpScBytes, dst_s[s][k], sb};
            cur += span_rows[s][k];
        }
        for (int i = 0; i < counts[s]; ++i) {
            const int row = starts[s] + i;
            const int old_l = tbl.hbm_to_logical[size_t(row)];
            if (old_l >= 0 && old_l != row && tbl.logical_to_hbm[size_t(old_l)] == row) {
                tbl.logical_to_hbm[size_t(old_l)] = -1;
            }
            const int old_p = tbl.logical_to_hbm[size_t(row)];
            if (old_p >= 0 && old_p != row && tbl.hbm_to_logical[size_t(old_p)] == row) {
                tbl.hbm_to_logical[size_t(old_p)] = -1;
            }
            tbl.hbm_to_logical[size_t(row)] = row;
            tbl.logical_to_hbm[size_t(row)] = row;
        }
        tbl.valid_len = std::max(tbl.valid_len, starts[s] + counts[s]);
        if (!tbl.wrapped && starts[s] <= tbl.linear_filled) {
            tbl.linear_filled = std::max(tbl.linear_filled, std::min(tbl.hbm_cap, starts[s] + counts[s]));
        }
        stats_.d2h_bytes += uint64_t(counts[s]) * (kCmpDataBytes + kCmpScBytes);
        stats_.ingest_rows += uint64_t(counts[s]);
    }
    const uint32_t credits = (nx > 0)
        ? rt.submit_pdma_d2h_devva_scatter(std::span<const DirectRuntime::PdmaDevVaXfer>(d2hs, size_t(nx)))
        : 0u;
    stats_v2_.ingest_d2h_us += (hk_now_us() - t_ing0);
    return credits;
}

void HostKvOffloadStore::ingest_contiguous(DirectRuntime& rt, const Stream& st, const CompressedKvCache& kv,
                                           int src, int slot, int logical_start, int count) {
    if (!enabled_ || count <= 0 || src < 0 || src >= 4 || slot < 0 || slot >= max_slots_) return;
    drain_pending_fence63(rt);
    const uint64_t t_ing0 = hk_now_us();
    auto& tbl = table(src, slot);
    if (logical_start < 0 || logical_start + count > tbl.logical_cap)
        throw std::out_of_range("host_kv_offload: ingest_contiguous out of logical bounds");
    host_private_bytes_ += tbl.storage.ensure_writable_range(logical_start, count);

    const int hcap = tbl.hbm_cap;
    const uint64_t cmp_a = kv.region_cmp_addr(tbl.region, src, slot);
    const uint64_t cmp_sa = kv.region_cmp_sc_addr(tbl.region, src, slot);
    const DeviceBuffer& src_buf = kv.region_cmp_buffer(tbl.region);
    const uint64_t buf_base = src_buf.address();
    const uint64_t data_base_off = cmp_a - buf_base;
    const uint64_t sc_base_off   = cmp_sa - buf_base;

    int rem = count;
    int cur_log = logical_start;
    const int max_chunk_rows = int(kStageCapBytes / (kCmpDataBytes + kCmpScBytes));
    while (rem > 0) {
        const int phys0 = cur_log % hcap;
        const int take = std::min({rem, hcap - phys0, max_chunk_rows});
        const uint64_t d_bytes = uint64_t(take) * kCmpDataBytes;
        const uint64_t s_bytes = uint64_t(take) * kCmpScBytes;

        if (stage_dev_va_ != 0ull) {
            DirectRuntime::PdmaDevVaXfer d2hs[2] = {
                {cmp_a + uint64_t(phys0) * kCmpDataBytes, stage_dev_va_, uint32_t(d_bytes)},
                {cmp_sa + uint64_t(phys0) * kCmpScBytes,  stage_dev_va_ + d_bytes, uint32_t(s_bytes)},
            };
            rt.pdma_d2h_devva_scatter_sync(d2hs);
            if (pool_ && take >= 1024) {
                pool_->run([&](int tid, int nt) {
                    const int r0 = int((size_t(take) * size_t(tid)) / size_t(nt));
                    const int r1 = int((size_t(take) * size_t(tid + 1)) / size_t(nt));
                    const int rn = r1 - r0;
                    if (rn <= 0) return;
                    // Chunks already allocated & CoW done by ensure_writable_range above -> thread-safe disjoint writes!
                    int done = 0;
                    while (done < rn) {
                        const int r = cur_log + r0 + done;
                        const int ci = r >> 13;
                        const int in_c = r & (HostKvChunkStorage::kChunkRows - 1);
                        const int sub = std::min(rn - done, HostKvChunkStorage::kChunkRows - in_c);
                        auto& c = tbl.storage.chunks[size_t(ci)];
                        std::memcpy(c.data_ptr() + size_t(in_c) * kCmpDataBytes,
                                    stage_raw_ + size_t(r0 + done) * kCmpDataBytes,
                                    size_t(sub) * kCmpDataBytes);
                        std::memcpy(c.sc_ptr() + size_t(in_c) * kCmpScBytes,
                                    stage_raw_ + d_bytes + size_t(r0 + done) * kCmpScBytes,
                                    size_t(sub) * kCmpScBytes);
                        done += sub;
                    }
                });
            } else {
                host_private_bytes_ += tbl.storage.write_contiguous(cur_log, take, stage_raw_, stage_raw_ + d_bytes);
            }
        } else {
            st.download(src_buf, data_base_off + uint64_t(phys0) * kCmpDataBytes, *stage_buf_, 0, d_bytes);
            st.download(src_buf, sc_base_off + uint64_t(phys0) * kCmpScBytes, *stage_buf_, d_bytes, s_bytes);
            st.synchronize();
            const auto* sb = stage_buf_->as<uint8_t>();
            host_private_bytes_ += tbl.storage.write_contiguous(cur_log, take, sb, sb + d_bytes);
        }

        for (int i = 0; i < take; ++i) {
            const int lrow = cur_log + i;
            const int prow = phys0 + i;
            const int old_l = tbl.hbm_to_logical[size_t(prow)];
            if (old_l >= 0 && old_l != lrow && tbl.logical_to_hbm[size_t(old_l)] == prow) {
                tbl.logical_to_hbm[size_t(old_l)] = -1;
            }
            const int old_p = tbl.logical_to_hbm[size_t(lrow)];
            if (old_p >= 0 && old_p != prow && tbl.hbm_to_logical[size_t(old_p)] == lrow) {
                tbl.hbm_to_logical[size_t(old_p)] = -1;
            }
            if (lrow >= hcap || prow != lrow || (old_l >= 0 && old_l != lrow)) {
                tbl.wrapped = true;
                tbl.linear_filled = 0;
            }
            tbl.hbm_to_logical[size_t(prow)] = lrow;
            tbl.logical_to_hbm[size_t(lrow)] = prow;
            if (!tbl.wrapped && lrow == tbl.linear_filled) ++tbl.linear_filled;
        }
        tbl.valid_len = std::max(tbl.valid_len, cur_log + take);
        stats_.d2h_bytes += d_bytes + s_bytes;
        stats_.ingest_rows += uint64_t(take);
        cur_log += take;
        rem -= take;
    }
    stats_v2_.ingest_d2h_us += (hk_now_us() - t_ing0);
}

void HostKvOffloadStore::ingest_positions(DirectRuntime& rt, const CompressedKvCache& kv,
                                          int src, int slot, const int32_t* pos_arr, int count, int ratio) {
    if (!enabled_ || !pos_arr || count <= 0 || src < 0 || src >= 4 || slot < 0 || slot >= max_slots_) return;
    constexpr int kMaxIngestPositions = 16;
    int lrows[kMaxIngestPositions];
    int n_rows = 0;
    for (int i = 0; i < count && n_rows < kMaxIngestPositions; ++i) {
        const int p = pos_arr[i];
        if (p < 0) continue;
        if (ratio == 2) {
            if ((p & 1) == 0) continue;
            lrows[n_rows++] = p >> 1;
        } else {
            lrows[n_rows++] = p;
        }
    }
    if (n_rows == 0) return;
    ingest_logical_rows(rt, kv, src, slot, lrows, n_rows);
}

void HostKvOffloadStore::ingest_logical_rows(DirectRuntime& rt, const CompressedKvCache& kv,
                                             int src, int slot, const int* lrows, int n_rows) {
    if (!enabled_ || !lrows || n_rows <= 0 || src < 0 || src >= 4 || slot < 0 || slot >= max_slots_) return;
    drain_pending_fence63(rt);
    const uint64_t t_ing0 = hk_now_us();
    auto& tbl = table(src, slot);
    const int hcap = tbl.hbm_cap;
    const uint64_t cmp_a = kv.region_cmp_addr(tbl.region, src, slot);
    const uint64_t cmp_sa = kv.region_cmp_sc_addr(tbl.region, src, slot);

    // Per-slot discrete commit position cap per ingest call (not a batch-size cap).
    constexpr int kMaxIngestPositions = 16;
    if (n_rows > kMaxIngestPositions) n_rows = kMaxIngestPositions;

    for (int i = 0; i < n_rows; ++i) {
        if (lrows[i] >= 0 && lrows[i] < tbl.logical_cap) {
            host_private_bytes_ += tbl.storage.ensure_writable_range(lrows[i], 1);
        }
    }

    if (stage_dev_va_ != 0ull) {
        DirectRuntime::PdmaDevVaXfer d2hs[2 * kMaxIngestPositions];
        int valid_rows[kMaxIngestPositions];
        int n_v = 0;
        int n_x = 0;
        size_t st_off = 0;
        for (int i = 0; i < n_rows; ++i) {
            const int lrow = lrows[i];
            if (lrow < 0 || lrow >= tbl.logical_cap) continue;
            const int prow = lrow % hcap;
            d2hs[n_x++] = {cmp_a + uint64_t(prow) * kCmpDataBytes,
                           stage_dev_va_ + st_off, uint32_t(kCmpDataBytes)};
            st_off += kCmpDataBytes;
            d2hs[n_x++] = {cmp_sa + uint64_t(prow) * kCmpScBytes,
                           stage_dev_va_ + st_off, uint32_t(kCmpScBytes)};
            st_off += kCmpScBytes;
            valid_rows[n_v++] = lrow;
            const int old_l = tbl.hbm_to_logical[size_t(prow)];
            if (old_l >= 0 && old_l != lrow && tbl.logical_to_hbm[size_t(old_l)] == prow) {
                tbl.logical_to_hbm[size_t(old_l)] = -1;
            }
            const int old_p = tbl.logical_to_hbm[size_t(lrow)];
            if (old_p >= 0 && old_p != prow && tbl.hbm_to_logical[size_t(old_p)] == lrow) {
                tbl.hbm_to_logical[size_t(old_p)] = -1;
            }
            if (lrow >= hcap || prow != lrow || (old_l >= 0 && old_l != lrow)) {
                tbl.wrapped = true;
                tbl.linear_filled = 0;
            }
            tbl.hbm_to_logical[size_t(prow)] = lrow;
            tbl.logical_to_hbm[size_t(lrow)] = prow;
            if (!tbl.wrapped && lrow == tbl.linear_filled) ++tbl.linear_filled;
            tbl.valid_len = std::max(tbl.valid_len, lrow + 1);
            tbl.note_direct_prow_write(prow);
        }
        if (n_x > 0) {
            rt.pdma_d2h_devva_scatter_sync(std::span<const DirectRuntime::PdmaDevVaXfer>(d2hs, size_t(n_x)));
            size_t off = 0;
            for (int i = 0; i < n_v; ++i) {
                host_private_bytes_ += tbl.storage.write_contiguous(valid_rows[i], 1,
                                                                    stage_raw_ + off,
                                                                    stage_raw_ + off + kCmpDataBytes);
                off += kCmpDataBytes + kCmpScBytes;
            }
            stats_.d2h_bytes += uint64_t(n_v) * (kCmpDataBytes + kCmpScBytes);
            stats_.ingest_rows += uint64_t(n_v);
        }
    } else {
        alignas(64) uint8_t tmp_rows[kMaxIngestPositions * (kCmpDataBytes + kCmpScBytes)];
        DirectRuntime::PdmaD2H d2hs[2 * kMaxIngestPositions];
        int valid_rows[kMaxIngestPositions];
        int n_v = 0;
        int n_x = 0;
        size_t off = 0;
        for (int i = 0; i < n_rows; ++i) {
            const int lrow = lrows[i];
            if (lrow < 0 || lrow >= tbl.logical_cap) continue;
            const int prow = lrow % hcap;
            d2hs[n_x++] = {cmp_a + uint64_t(prow) * kCmpDataBytes, tmp_rows + off, uint32_t(kCmpDataBytes)};
            off += kCmpDataBytes;
            d2hs[n_x++] = {cmp_sa + uint64_t(prow) * kCmpScBytes, tmp_rows + off, uint32_t(kCmpScBytes)};
            off += kCmpScBytes;
            valid_rows[n_v++] = lrow;
            const int old_l = tbl.hbm_to_logical[size_t(prow)];
            if (old_l >= 0 && old_l != lrow && tbl.logical_to_hbm[size_t(old_l)] == prow) {
                tbl.logical_to_hbm[size_t(old_l)] = -1;
            }
            const int old_p = tbl.logical_to_hbm[size_t(lrow)];
            if (old_p >= 0 && old_p != prow && tbl.hbm_to_logical[size_t(old_p)] == lrow) {
                tbl.hbm_to_logical[size_t(old_p)] = -1;
            }
            if (lrow >= hcap || prow != lrow || (old_l >= 0 && old_l != lrow)) {
                tbl.wrapped = true;
                tbl.linear_filled = 0;
            }
            tbl.hbm_to_logical[size_t(prow)] = lrow;
            tbl.logical_to_hbm[size_t(lrow)] = prow;
            if (!tbl.wrapped && lrow == tbl.linear_filled) ++tbl.linear_filled;
            tbl.valid_len = std::max(tbl.valid_len, lrow + 1);
            tbl.note_direct_prow_write(prow);
        }
        if (n_x > 0) {
            rt.pdma_d2h_scatter_sync(std::span<const DirectRuntime::PdmaD2H>(d2hs, size_t(n_x)));
            size_t roff = 0;
            for (int i = 0; i < n_v; ++i) {
                host_private_bytes_ += tbl.storage.write_contiguous(valid_rows[i], 1,
                                                                    tmp_rows + roff,
                                                                    tmp_rows + roff + kCmpDataBytes);
                roff += kCmpDataBytes + kCmpScBytes;
            }
            stats_.d2h_bytes += uint64_t(n_v) * (kCmpDataBytes + kCmpScBytes);
            stats_.ingest_rows += uint64_t(n_v);
        }
    }
    stats_v2_.ingest_d2h_us += (hk_now_us() - t_ing0);
}

// Phase 4A W4.8 (E5-P0): batched async zero-copy D2H ingest of newly committed positions across all active
// slots of one KV source (16x fewer D2H round trips). Coalesces contiguous (lrow, prow) runs per slot into
// 1-2 PDMA spans and submits ONE async D2H batch; rare CoW/unmapped runs fall back to one batched sync D2H.
uint32_t HostKvOffloadStore::ingest_positions_batch_async(DirectRuntime& rt, const CompressedKvCache& kv,
                                                          int src, int slot_base, const uint8_t* active_mask,
                                                          const int32_t* pos_flat, int B_local, int k_ver, int ratio) {
    if (!enabled_ || src < 0 || src >= 4 || !pos_flat || B_local <= 0 || k_ver <= 0) return 0u;
    const uint64_t t_ing0 = hk_now_us();
    auto map_fn = [this, &rt](void* ptr, size_t bytes) -> uint64_t {
        return map_pcie_tracked(rt, ptr, bytes);
    };
    struct FbRow {
        int slot;
        int lrow;
        int prow;
    };
    std::vector<DirectRuntime::PdmaDevVaXfer> d2h_xfers;
    std::vector<FbRow> fb_rows;
    std::vector<int> rows;
    rows.reserve(16);
    size_t n_rows_total = 0;
    for (int b = 0; b < B_local; ++b) {
        if (active_mask && !active_mask[b]) continue;
        const int slot = slot_base + b;
        if (slot < 0 || slot >= max_slots_) continue;
        auto& tbl = table(src, slot);
        const int hcap = tbl.hbm_cap;
        if (hcap <= 0) continue;
        rows.clear();
        const int32_t* const pb = pos_flat + size_t(b) * size_t(k_ver);
        for (int k = 0; k < k_ver; ++k) {
            const int p = pb[k];
            if (p < 0) continue;
            int lrow;
            if (ratio == 2) {
                if ((p & 1) == 0) continue;
                lrow = p >> 1;
            } else {
                lrow = p;
            }
            if (lrow < 0 || lrow >= tbl.logical_cap) continue;
            rows.push_back(lrow);
        }
        if (rows.empty()) continue;
        std::sort(rows.begin(), rows.end());
        rows.erase(std::unique(rows.begin(), rows.end()), rows.end());

        // Update HBM residency metadata + block-LRU direct-write tracking (identical to ingest_logical_rows).
        for (const int lrow : rows) {
            const int prow = lrow % hcap;
            const int old_l = tbl.hbm_to_logical[size_t(prow)];
            if (old_l >= 0 && old_l != lrow && tbl.logical_to_hbm[size_t(old_l)] == prow) {
                tbl.logical_to_hbm[size_t(old_l)] = -1;
            }
            const int old_p = tbl.logical_to_hbm[size_t(lrow)];
            if (old_p >= 0 && old_p != prow && tbl.hbm_to_logical[size_t(old_p)] == lrow) {
                tbl.hbm_to_logical[size_t(old_p)] = -1;
            }
            if (lrow >= hcap || prow != lrow || (old_l >= 0 && old_l != lrow)) {
                tbl.wrapped = true;
                tbl.linear_filled = 0;
            }
            tbl.hbm_to_logical[size_t(prow)] = lrow;
            tbl.logical_to_hbm[size_t(lrow)] = prow;
            if (!tbl.wrapped && lrow == tbl.linear_filled) ++tbl.linear_filled;
            tbl.valid_len = std::max(tbl.valid_len, lrow + 1);
            tbl.note_direct_prow_write(prow);
        }

        const uint64_t cmp_a = kv.region_cmp_addr(tbl.region, src, slot);
        const uint64_t cmp_sa = kv.region_cmp_sc_addr(tbl.region, src, slot);
        size_t i = 0;
        while (i < rows.size()) {
            const int run_lrow = rows[i];
            int prow_prev = run_lrow % hcap;
            size_t j = i + 1;
            while (j < rows.size() && rows[j] == rows[j - 1] + 1 && (rows[j] % hcap) == prow_prev + 1) {
                prow_prev = rows[j] % hcap;
                ++j;
            }
            const int run_len = int(j - i);
            const int prow0 = prow_prev - (run_len - 1);
            if (run_lrow < tbl.storage.shared_rows) {
                host_private_bytes_ += tbl.storage.ensure_writable_range(run_lrow, run_len);
            }
            int n_spans = 0;
            uint64_t dst_d[4]{};
            uint64_t dst_s[4]{};
            int span_rows[4]{};
            size_t added = 0;
            const bool async_ok = tbl.storage.prepare_async_d2h_spans(run_lrow, run_len, map_fn, &added,
                                                                      n_spans, dst_d, dst_s, span_rows);
            host_private_bytes_ += added;
            if (async_ok) {
                int prow_off = prow0;
                for (int k = 0; k < n_spans; ++k) {
                    const int rr = span_rows[k];
                    d2h_xfers.push_back({cmp_a + uint64_t(prow_off) * kCmpDataBytes, dst_d[k],
                                         uint32_t(size_t(rr) * kCmpDataBytes)});
                    d2h_xfers.push_back({cmp_sa + uint64_t(prow_off) * kCmpScBytes, dst_s[k],
                                         uint32_t(size_t(rr) * kCmpScBytes)});
                    prow_off += rr;
                }
            } else {
                for (size_t q = i; q < j; ++q) {
                    fb_rows.push_back({slot, rows[q], rows[q] % hcap});
                }
            }
            i = j;
        }
        n_rows_total += rows.size();
    }

    if (!fb_rows.empty()) {
        // Rare fallback (unmapped chunk / CoW span): ONE batched synchronous staging D2H after draining fence63.
        ++stats_v2_.async_ingest_fallbacks;
        drain_pending_fence63(rt);
        const int max_stage_rows = int(kStageCapBytes / (kCmpDataBytes + kCmpScBytes));
        std::vector<uint8_t> tmp_host;
        std::vector<DirectRuntime::PdmaD2H> sync_host_xfers;
        for (size_t pos = 0; pos < fb_rows.size(); pos += size_t(max_stage_rows)) {
            const size_t n = std::min(fb_rows.size() - pos, size_t(max_stage_rows));
            if (stage_dev_va_ != 0ull) {
                std::vector<DirectRuntime::PdmaDevVaXfer> sync_xfers;
                sync_xfers.reserve(n * 2u);
                for (size_t q = 0; q < n; ++q) {
                    const FbRow& r = fb_rows[pos + q];
                    const auto& tbl = table(src, r.slot);
                    const uint64_t cmp_a = kv.region_cmp_addr(tbl.region, src, r.slot);
                    const uint64_t cmp_sa = kv.region_cmp_sc_addr(tbl.region, src, r.slot);
                    const size_t off = q * (kCmpDataBytes + kCmpScBytes);
                    sync_xfers.push_back({cmp_a + uint64_t(r.prow) * kCmpDataBytes, stage_dev_va_ + off,
                                          uint32_t(kCmpDataBytes)});
                    sync_xfers.push_back({cmp_sa + uint64_t(r.prow) * kCmpScBytes,
                                          stage_dev_va_ + off + kCmpDataBytes, uint32_t(kCmpScBytes)});
                }
                rt.pdma_d2h_devva_scatter_sync(
                    std::span<const DirectRuntime::PdmaDevVaXfer>(sync_xfers.data(), sync_xfers.size()));
                for (size_t q = 0; q < n; ++q) {
                    const FbRow& r = fb_rows[pos + q];
                    const size_t off = q * (kCmpDataBytes + kCmpScBytes);
                    host_private_bytes_ += table(src, r.slot).storage.write_contiguous(
                        r.lrow, 1, stage_raw_ + off, stage_raw_ + off + kCmpDataBytes);
                }
            } else {
                tmp_host.resize(n * (kCmpDataBytes + kCmpScBytes));
                sync_host_xfers.clear();
                sync_host_xfers.reserve(n * 2u);
                for (size_t q = 0; q < n; ++q) {
                    const FbRow& r = fb_rows[pos + q];
                    const auto& tbl = table(src, r.slot);
                    const uint64_t cmp_a = kv.region_cmp_addr(tbl.region, src, r.slot);
                    const uint64_t cmp_sa = kv.region_cmp_sc_addr(tbl.region, src, r.slot);
                    const size_t off = q * (kCmpDataBytes + kCmpScBytes);
                    sync_host_xfers.push_back({cmp_a + uint64_t(r.prow) * kCmpDataBytes, tmp_host.data() + off,
                                               uint32_t(kCmpDataBytes)});
                    sync_host_xfers.push_back({cmp_sa + uint64_t(r.prow) * kCmpScBytes,
                                               tmp_host.data() + off + kCmpDataBytes, uint32_t(kCmpScBytes)});
                }
                rt.pdma_d2h_scatter_sync(
                    std::span<const DirectRuntime::PdmaD2H>(sync_host_xfers.data(), sync_host_xfers.size()));
                for (size_t q = 0; q < n; ++q) {
                    const FbRow& r = fb_rows[pos + q];
                    const size_t off = q * (kCmpDataBytes + kCmpScBytes);
                    host_private_bytes_ += table(src, r.slot).storage.write_contiguous(
                        r.lrow, 1, tmp_host.data() + off, tmp_host.data() + off + kCmpDataBytes);
                }
            }
        }
    }

    uint32_t credits = 0u;
    if (!d2h_xfers.empty()) {
        credits = rt.submit_pdma_d2h_devva_scatter(
            std::span<const DirectRuntime::PdmaDevVaXfer>(d2h_xfers.data(), d2h_xfers.size()));
    }
    stats_.d2h_bytes += uint64_t(n_rows_total) * (kCmpDataBytes + kCmpScBytes);
    stats_.ingest_rows += uint64_t(n_rows_total);
    stats_v2_.ingest_d2h_us += (hk_now_us() - t_ing0);
    return credits;
}

void HostKvOffloadStore::relocate_committed_rows(int src, int slot,
                                                 const int* src_lrows, const int* dst_lrows,
                                                 int n_pairs, int new_valid_len) {
    if (!enabled_ || src < 0 || src >= 4 || slot < 0 || slot >= max_slots_) return;
    host_private_bytes_ += table(src, slot).relocate_committed_rows(src_lrows, dst_lrows, n_pairs, new_valid_len);
}

void HostKvOffloadStore::ensure_linear_prefix(DirectRuntime& rt, const Stream& st, const CompressedKvCache& kv,
                                              int src, int slot, int count) {
    if (!enabled_ || count <= 0 || src < 0 || src >= 4 || slot < 0 || slot >= max_slots_) return;
    auto& tbl = table(src, slot);
    const int n = std::min(count, tbl.hbm_cap);
    if (n <= 0) return;

    // Fast path: check if [0..n-1] are already linearly resident at physical [0..n-1].
    bool all_linear = true;
    for (int i = 0; i < n; ++i) {
        if (tbl.hbm_to_logical[size_t(i)] != i) {
            all_linear = false;
            break;
        }
    }
    if (all_linear) {
        if (!tbl.wrapped) tbl.linear_filled = std::max(tbl.linear_filled, n);
        return;
    }

    upload_linear_rows(rt, st, kv, src, slot, n);
    for (int i = 0; i < n; ++i) {
        const int old_l = tbl.hbm_to_logical[size_t(i)];
        if (old_l >= 0 && old_l != i && tbl.logical_to_hbm[size_t(old_l)] == i) {
            tbl.logical_to_hbm[size_t(old_l)] = -1;
        }
        const int old_p = tbl.logical_to_hbm[size_t(i)];
        if (old_p >= 0 && old_p != i && tbl.hbm_to_logical[size_t(old_p)] == i) {
            tbl.hbm_to_logical[size_t(old_p)] = -1;
        }
        tbl.hbm_to_logical[size_t(i)] = i;
        tbl.logical_to_hbm[size_t(i)] = i;
    }
    if (!tbl.wrapped) tbl.linear_filled = std::max(tbl.linear_filled, n);
}

bool HostKvOffloadStore::remap_range_impl(DirectRuntime& rt, const Stream& st, const CompressedKvCache& kv,
                                          int src, const int* tok_slots, int tok_start, int tok_count,
                                          uint64_t c_idxs_dev_addr, bool throw_on_overflow, int layer_id,
                                          bool use_fence63) {
    if (!enabled_ || tok_count <= 0 || src < 0 || src >= 4) return true;
    const uint64_t t_lk0 = hk_now_us();
    const int lg = hk_layer_group(layer_id, src);
    const size_t sub_elems = size_t(tok_count) * kIdxTopK;
    const uint32_t sub_bytes = uint32_t(sub_elems * sizeof(int32_t));
    if (tok_start < 0 || !last_cidx_logical_ptr_ ||
        (size_t(tok_start) + size_t(tok_count)) * kIdxTopK > last_cidx_logical_elems_) {
        throw std::out_of_range("host_kv_offload: cached logical c_idxs range out of bounds");
    }
    const int32_t* src_logical = last_cidx_logical_ptr_ + size_t(tok_start) * kIdxTopK;

    // Phase 4A W4.8 (E5-P0): dual-buffer fence63 zero-sync H2D path. Reuses the existing 16 MiB stage_raw_
    // as 2 x 8 MiB slots and the existing 4 MiB remap half of cidx_stage_raw_ as 2 x 2 MiB slots (+0 B RAM).
    const bool fence63_ok = use_fence63 && rt.chain_enabled() &&
                            (stage_dev_va_ != 0ull) && (cidx_stage_dev_va_ != 0ull) &&
                            (sub_bytes <= kCidxRemapSlotBytes);
    bool fence63_path = fence63_ok;
    uint8_t f63_buf = 0;
    size_t cidx_remap_off = kCidxHalfBytes;
    if (fence63_path) {
        bool need_drain = false;
        f63_buf = fence63_state_.acquire_slot(need_drain);
        if (need_drain) rt.drain_fence63_sync();
        cidx_remap_off = kCidxHalfBytes + size_t(f63_buf) * kCidxRemapSlotBytes;
    } else {
        // Existing sync callers (prefill / decode fallback): drain any pending fence63 before reusing staging.
        drain_pending_fence63(rt);
    }
    const bool use_zc_cidx = (cidx_stage_dev_va_ != 0ull) && (sub_bytes <= kCidxHalfBytes);
    int32_t* remap_dst = nullptr;
    if (use_zc_cidx || fence63_path) {
        remap_dst = reinterpret_cast<int32_t*>(cidx_stage_raw_ + cidx_remap_off);
    } else {
        cidx_host_.resize(sub_elems);
        remap_dst = cidx_host_.data();
    }

    auto& misses = scratch_misses_;
    const HostKvRemapOutcome ro = host_kv_remap_batch(
        [&](int sl) -> HostKvSlotMeta& { return table(src, sl); },
        max_slots_, tok_slots, tok_count, src_logical, remap_dst,
        misses, remap_scratch_, pool_.get(), throw_on_overflow, kIdxTopK);

    if (!ro.ok) {
        stats_v2_.cpu_lookup_evict_us += (hk_now_us() - t_lk0);
        ++stats_v2_.subbatch_overflow_count;
        return false;
    }

    stats_.total_lookups += ro.raw_lookups;
    stats_.cache_hits += ro.raw_hits;
    stats_.cache_misses += ro.unique_misses;
    {
        auto& bs = stats_v2_.by_src[size_t(src)];
        ++bs.remap_calls;
        bs.unique_hits += ro.unique_hits;
        bs.unique_misses += ro.unique_misses;
        bs.raw_lookups += ro.raw_lookups;
        bs.raw_hits += ro.raw_hits;
        if (lg >= 0 && lg < HostKvStatsV2::kNumLayerGroups) {
            auto& bl = stats_v2_.by_layer[size_t(lg)];
            ++bl.remap_calls;
            bl.unique_hits += ro.unique_hits;
            bl.unique_misses += ro.unique_misses;
            bl.raw_lookups += ro.raw_lookups;
            bl.raw_hits += ro.raw_hits;
        }
    }
    stats_v2_.cpu_lookup_evict_us += (hk_now_us() - t_lk0);

    const uint64_t dst_dev = c_idxs_dev_addr + uint64_t(tok_start) * kIdxTopK * sizeof(int32_t);
    bool fence63_submitted = false;
    if (!misses.empty()) {
        const size_t total_miss_bytes = misses.size() * (kCmpDataBytes + kCmpScBytes);
        if (fence63_path && total_miss_bytes > kStageSlotBytes) {
            // Rare > 8 MiB miss burst: drain any in-flight fence63 slot and use the full-16 MiB synchronous path.
            drain_pending_fence63(rt);
            fence63_path = false;
        }
        const bool use_zc_pdma = (stage_dev_va_ != 0ull);
        uint8_t* const stage_ptr = fence63_path ? (stage_raw_ + size_t(f63_buf) * kStageSlotBytes)
                                                : (use_zc_pdma ? stage_raw_ : stage_buf_->as<uint8_t>());
        const uint64_t stage_dev_va = fence63_path ? (stage_dev_va_ + uint64_t(f63_buf) * kStageSlotBytes)
                                                   : stage_dev_va_;
        const size_t stage_cap_eff = fence63_path ? kStageSlotBytes : kStageCapBytes;
        const bool use_legacy_pdma = !use_zc_pdma && (total_miss_bytes <= 192u * 1024u) && (misses.size() <= 32u);

        auto& zc_xfers = scratch_zc_xfers_;
        auto& pdma_xfers = scratch_pdma_xfers_;
        zc_xfers.clear();
        pdma_xfers.clear();
        if (use_zc_pdma && zc_xfers.capacity() < misses.size() * 2u) zc_xfers.reserve(misses.size() * 2u);
        else if (use_legacy_pdma && pdma_xfers.capacity() < misses.size() * 2u) pdma_xfers.reserve(misses.size() * 2u);

        auto& batch_runs = scratch_runs_;
        batch_runs.clear();
        size_t st_off = 0;
        auto copy_row_to_stage = [&](const HostKvChunkStorage& stg, int lr, uint8_t* dst_d, uint8_t* dst_s) {
            const uint8_t* sd = nullptr;
            const uint8_t* ss = nullptr;
            if (stg.get_read_row(lr, sd, ss)) {
                std::memcpy(dst_d, sd, kCmpDataBytes);
                if (ss) std::memcpy(dst_s, ss, kCmpScBytes);
                else std::memset(dst_s, 0, kCmpScBytes);
            } else {
                std::memset(dst_d, 0, kCmpDataBytes);
                std::memset(dst_s, 0, kCmpScBytes);
            }
        };
        auto prefetch_row = [&](const HostKvChunkStorage& stg, int lr) {
#if defined(__GNUC__) || defined(__clang__)
            const uint8_t* sd = nullptr;
            const uint8_t* ss = nullptr;
            if (stg.get_read_row(lr, sd, ss)) {
                __builtin_prefetch(sd, 0, 1);
                __builtin_prefetch(sd + 128, 0, 1);
                if (ss) __builtin_prefetch(ss, 0, 1);
            }
#else
            (void)stg; (void)lr;
#endif
        };
        auto flush_batch = [&]() {
            if (batch_runs.empty()) return;
            size_t total_rows = 0;
            for (const auto& r : batch_runs) total_rows += r.run_n;

            const uint64_t t_g0 = hk_now_us();
            if (pool_ && pool_->num_threads() > 1 && total_rows >= 32u) {
                pool_->run([&](int tid, int nt) {
                    const size_t r0 = (total_rows * size_t(tid)) / size_t(nt);
                    const size_t r1 = (total_rows * size_t(tid + 1)) / size_t(nt);
                    if (r0 >= r1) return;
                    size_t cur = 0;
                    for (const auto& r : batch_runs) {
                        const size_t r_end = cur + r.run_n;
                        if (r_end > r0 && cur < r1) {
                            const size_t k0 = (r0 > cur) ? (r0 - cur) : 0u;
                            const size_t k1 = std::min(r.run_n, r1 - cur);
                            const auto& tbl = table(src, r.sl);
                            for (size_t k = k0; k < k1; ++k) {
                                if (k + 2u < k1) prefetch_row(tbl.storage, misses[r.miss_beg + k + 2u].lrow);
                                copy_row_to_stage(tbl.storage, misses[r.miss_beg + k].lrow,
                                                  stage_ptr + r.d_off + k * kCmpDataBytes,
                                                  stage_ptr + r.s_off + k * kCmpScBytes);
                            }
                        }
                        cur = r_end;
                        if (cur >= r1) break;
                    }
                });
            } else {
                for (const auto& r : batch_runs) {
                    const auto& tbl = table(src, r.sl);
                    for (size_t k = 0; k < r.run_n; ++k) {
                        if (k + 2u < r.run_n) prefetch_row(tbl.storage, misses[r.miss_beg + k + 2u].lrow);
                        copy_row_to_stage(tbl.storage, misses[r.miss_beg + k].lrow,
                                          stage_ptr + r.d_off + k * kCmpDataBytes,
                                          stage_ptr + r.s_off + k * kCmpScBytes);
                    }
                }
            }
            const uint64_t t_g1 = hk_now_us();
            stats_v2_.cpu_gather_us += (t_g1 - t_g0);

            uint64_t batch_h2d_kv_bytes = 0;
            for (const auto& r : batch_runs) {
                const auto& r_tbl = table(src, r.sl);
                const size_t d_bytes = r.run_n * kCmpDataBytes;
                const size_t s_bytes = r.run_n * kCmpScBytes;
                const uint64_t dev_d = kv.region_cmp_addr(r_tbl.region, src, r.sl) + uint64_t(r.p0) * kCmpDataBytes;
                const uint64_t dev_s = kv.region_cmp_sc_addr(r_tbl.region, src, r.sl) + uint64_t(r.p0) * kCmpScBytes;
                if (use_zc_pdma) {
                    zc_xfers.push_back({stage_dev_va + r.d_off, dev_d, uint32_t(d_bytes)});
                    zc_xfers.push_back({stage_dev_va + r.s_off, dev_s, uint32_t(s_bytes)});
                } else if (use_legacy_pdma) {
                    pdma_xfers.push_back({stage_ptr + r.d_off, dev_d, uint32_t(d_bytes)});
                    pdma_xfers.push_back({stage_ptr + r.s_off, dev_s, uint32_t(s_bytes)});
                } else {
                    const DeviceBuffer& dst_buf = kv.region_cmp_buffer(r_tbl.region);
                    const uint64_t bbase = dst_buf.address();
                    st.upload(*stage_buf_, r.d_off, dst_buf, dev_d - bbase, d_bytes);
                    st.upload(*stage_buf_, r.s_off, dst_buf, dev_s - bbase, s_bytes);
                }
                stats_.h2d_bytes += d_bytes + s_bytes;
                batch_h2d_kv_bytes += d_bytes + s_bytes;
            }
            if (use_zc_pdma) {
                if (!fence63_path) {
                    rt.pdma_h2d_devva_scatter_sync(zc_xfers);
                    zc_xfers.clear();
                }
            } else if (use_legacy_pdma) {
                rt.pdma_h2d_scatter_sync(pdma_xfers);
                pdma_xfers.clear();
            } else {
                st.synchronize();
            }
            stats_v2_.pdma_h2d_kv_us += (hk_now_us() - t_g1);
            stats_v2_.by_src[size_t(src)].h2d_kv_bytes += batch_h2d_kv_bytes;
            if (lg >= 0 && lg < HostKvStatsV2::kNumLayerGroups) {
                stats_v2_.by_layer[size_t(lg)].h2d_kv_bytes += batch_h2d_kv_bytes;
            }
            batch_runs.clear();
            st_off = 0;
        };

        const size_t max_run_rows = stage_cap_eff / (kCmpDataBytes + kCmpScBytes);
        size_t i = 0;
        while (i < misses.size()) {
            const int sl = misses[i].slot;
            const int p0 = misses[i].prow;
            size_t j = i + 1;
            while (j < misses.size() && (j - i) < max_run_rows &&
                   misses[j].slot == sl && misses[j].prow == p0 + int(j - i)) {
                ++j;
            }
            const size_t run_n = j - i;
            const size_t d_bytes = run_n * kCmpDataBytes;
            const size_t s_bytes = run_n * kCmpScBytes;
            if (st_off + d_bytes + s_bytes > stage_cap_eff) {
                flush_batch();
            }
            batch_runs.push_back({sl, p0, i, run_n, st_off, st_off + d_bytes});
            st_off += d_bytes + s_bytes;
            i = j;
        }
        flush_batch();
    }
    if (fence63_path) {
        // ONE fence63 batch: all miss rows (stage slot) + the remapped c_idxs slice (cidx slot).
        const uint64_t t_f63 = hk_now_us();
        auto& zc_xfers = scratch_zc_xfers_;
        if (misses.empty()) zc_xfers.clear();
        zc_xfers.push_back({cidx_stage_dev_va_ + cidx_remap_off, dst_dev, sub_bytes});
        rt.submit_pdma_h2d_devva_scatter_fence63(
            std::span<const DirectRuntime::PdmaDevVaXfer>(zc_xfers.data(), zc_xfers.size()));
        zc_xfers.clear();
        fence63_state_.commit_slot(f63_buf);
        fence63_submitted = true;
        stats_v2_.pdma_h2d_kv_us += (hk_now_us() - t_f63);
    }

    // remap_dst was already populated in-cache during host_kv_remap_batch -> direct PDMA H2D!
    const uint64_t t_rm0 = hk_now_us();
    if (!fence63_submitted) {
        if (use_zc_cidx) {
            DirectRuntime::PdmaDevVaXfer xfer = {cidx_stage_dev_va_ + cidx_remap_off, dst_dev, sub_bytes};
            rt.pdma_h2d_devva_scatter_sync(std::span<const DirectRuntime::PdmaDevVaXfer>(&xfer, 1));
        } else {
            rt.pdma_h2d_sync(cidx_host_.data(), dst_dev, sub_bytes);
        }
    }
    stats_.h2d_bytes += sub_bytes;
    stats_v2_.h2d_cidx_remap_us += (hk_now_us() - t_rm0);
    return true;
}

bool HostKvOffloadStore::try_sync_and_remap_c_idxs(DirectRuntime& rt, const Stream& st, const CompressedKvCache& kv,
                                                   int src, const int* tok_slots, int T, uint64_t c_idxs_dev_addr,
                                                   int layer_id) {
    if (!enabled_ || T <= 0 || src < 0 || src >= 4) return true;
    bool all_identity = true;
    for (int t = 0; t < T; ++t) {
        const int sl = tok_slots ? tok_slots[t] : 0;
        if (sl < 0 || sl >= max_slots_) continue;
        if (!identity_resident(src, sl)) {
            all_identity = false;
            break;
        }
    }
    if (all_identity) {
        last_cidx_logical_ptr_ = nullptr;
        last_cidx_logical_elems_ = 0;
        return true;
    }
    const uint64_t t_d2h0 = hk_now_us();
    const size_t total_elems = size_t(T) * kIdxTopK;
    const uint32_t cidx_bytes = uint32_t(total_elems * sizeof(int32_t));
    if (cidx_stage_dev_va_ != 0ull && cidx_bytes <= kCidxHalfBytes) {
        DirectRuntime::PdmaDevVaXfer xfer = {c_idxs_dev_addr, cidx_stage_dev_va_, cidx_bytes};
        rt.pdma_d2h_devva_scatter_sync(std::span<const DirectRuntime::PdmaDevVaXfer>(&xfer, 1));
        last_cidx_logical_ptr_ = reinterpret_cast<const int32_t*>(cidx_stage_raw_);
        last_cidx_logical_elems_ = total_elems;
    } else {
        cidx_logical_.resize(total_elems);
        rt.pdma_d2h_sync(c_idxs_dev_addr, cidx_logical_.data(), cidx_bytes);
        last_cidx_logical_ptr_ = cidx_logical_.data();
        last_cidx_logical_elems_ = total_elems;
    }
    stats_v2_.d2h_cidx_us += (hk_now_us() - t_d2h0);
    stats_.d2h_bytes += cidx_bytes;
    ++stats_.remap_calls;
    return remap_range_impl(rt, st, kv, src, tok_slots, 0, T, c_idxs_dev_addr, /*throw_on_overflow=*/false, layer_id);
}

bool HostKvOffloadStore::try_remap_cached_subrange(DirectRuntime& rt, const Stream& st, const CompressedKvCache& kv,
                                                   int src, int kv_slot, int tok_start, int tok_count,
                                                   uint64_t c_idxs_dev_addr, int layer_id, bool throw_on_overflow) {
    if (!enabled_ || tok_count <= 0 || src < 0 || src >= 4) return true;
    std::vector<int> slots(size_t(tok_count), kv_slot);
    return remap_range_impl(rt, st, kv, src, slots.data(), tok_start, tok_count, c_idxs_dev_addr,
                            throw_on_overflow, layer_id);
}

void HostKvOffloadStore::remap_cached_subrange(DirectRuntime& rt, const Stream& st, const CompressedKvCache& kv,
                                               int src, int kv_slot, int tok_start, int tok_count,
                                               uint64_t c_idxs_dev_addr, int layer_id) {
    (void)try_remap_cached_subrange(rt, st, kv, src, kv_slot, tok_start, tok_count, c_idxs_dev_addr,
                                    layer_id, /*throw_on_overflow=*/true);
}

void HostKvOffloadStore::sync_and_remap_c_idxs(DirectRuntime& rt, const Stream& st, const CompressedKvCache& kv,
                                               int src, const int* tok_slots, int T, uint64_t c_idxs_dev_addr,
                                               int layer_id) {
    if (!try_sync_and_remap_c_idxs(rt, st, kv, src, tok_slots, T, c_idxs_dev_addr, layer_id)) {
        throw std::runtime_error("host_kv_offload: HBM hot-row cache capacity exhausted by single batch");
    }
}

// Phase 4A W4.8 (E5-P0): ONE combined wait drains BOTH the batch ingest D2H credits and the c_idxs D2H credits
// (both signal host_sob in strict FIFO order), then the miss H2D + c_idxs remap H2D go out as ONE fence63 batch.
void HostKvOffloadStore::sync_and_remap_c_idxs_fence63(DirectRuntime& rt, const Stream& st, const CompressedKvCache& kv,
                                                       int src, const int* tok_slots, int T, uint64_t c_idxs_dev_addr,
                                                       int layer_id, uint32_t prior_ingest_d2h_credits) {
    if (!enabled_ || T <= 0 || src < 0 || src >= 4) {
        if (prior_ingest_d2h_credits > 0u) rt.wait_host_credits(prior_ingest_d2h_credits);
        last_cidx_logical_ptr_ = nullptr;
        last_cidx_logical_elems_ = 0;
        return;
    }
    bool all_identity = true;
    for (int t = 0; t < T; ++t) {
        const int sl = tok_slots ? tok_slots[t] : 0;
        if (sl < 0 || sl >= max_slots_) continue;
        if (!identity_resident(src, sl)) {
            all_identity = false;
            break;
        }
    }
    if (all_identity) {
        if (prior_ingest_d2h_credits > 0u) rt.wait_host_credits(prior_ingest_d2h_credits);
        last_cidx_logical_ptr_ = nullptr;
        last_cidx_logical_elems_ = 0;
        return;
    }
    const uint64_t t_d2h0 = hk_now_us();
    const size_t total_elems = size_t(T) * kIdxTopK;
    const uint32_t cidx_bytes = uint32_t(total_elems * sizeof(int32_t));
    if (cidx_stage_dev_va_ != 0ull && cidx_bytes <= kCidxHalfBytes) {
        DirectRuntime::PdmaDevVaXfer xfer = {c_idxs_dev_addr, cidx_stage_dev_va_, cidx_bytes};
        const uint32_t cidx_c = rt.submit_pdma_d2h_devva_scatter(
            std::span<const DirectRuntime::PdmaDevVaXfer>(&xfer, 1));
        const uint64_t wait_c = uint64_t(prior_ingest_d2h_credits) + uint64_t(cidx_c);
        if (wait_c > 0u) rt.wait_host_credits(wait_c);
        last_cidx_logical_ptr_ = reinterpret_cast<const int32_t*>(cidx_stage_raw_);
        last_cidx_logical_elems_ = total_elems;
    } else {
        if (prior_ingest_d2h_credits > 0u) rt.wait_host_credits(prior_ingest_d2h_credits);
        cidx_logical_.resize(total_elems);
        rt.pdma_d2h_sync(c_idxs_dev_addr, cidx_logical_.data(), cidx_bytes);
        last_cidx_logical_ptr_ = cidx_logical_.data();
        last_cidx_logical_elems_ = total_elems;
    }
    stats_v2_.d2h_cidx_us += (hk_now_us() - t_d2h0);
    stats_.d2h_bytes += cidx_bytes;
    ++stats_.remap_calls;
    if (!remap_range_impl(rt, st, kv, src, tok_slots, 0, T, c_idxs_dev_addr, /*throw_on_overflow=*/false, layer_id,
                          /*use_fence63=*/true)) {
        throw std::runtime_error("host_kv_offload: HBM hot-row cache capacity exhausted by single batch");
    }
}

void HostKvOffloadStore::restore_last_logical_cidxs(DirectRuntime& rt, uint64_t c_idxs_dev_addr, int T) const {
    if (!enabled_ || T <= 0) return;
    const size_t need_elems = size_t(T) * kIdxTopK;
    if (!last_cidx_logical_ptr_ || last_cidx_logical_elems_ < need_elems) {
        throw std::runtime_error("host_kv_offload: cached logical c_idxs unavailable for PrefillStage upgrade restore");
    }
    const uint32_t cidx_bytes = uint32_t(need_elems * sizeof(int32_t));
    if (cidx_stage_dev_va_ != 0ull && cidx_bytes <= kCidxHalfBytes &&
        last_cidx_logical_ptr_ == reinterpret_cast<const int32_t*>(cidx_stage_raw_)) {
        DirectRuntime::PdmaDevVaXfer xfer = {cidx_stage_dev_va_, c_idxs_dev_addr, cidx_bytes};
        rt.pdma_h2d_devva_scatter_sync(std::span<const DirectRuntime::PdmaDevVaXfer>(&xfer, 1));
    } else {
        rt.pdma_h2d_sync(last_cidx_logical_ptr_, c_idxs_dev_addr, cidx_bytes);
    }
}

void HostKvOffloadStore::copy_slot(DirectRuntime& rt, const Stream& st, CompressedKvCache& kv,
                                   int src_slot, int dst_slot, int seq_len) {
    if (!enabled_ || src_slot == dst_slot || src_slot < 0 || dst_slot < 0 ||
        src_slot >= max_slots_ || dst_slot >= max_slots_) {
        return;
    }
    // Cleanly release any high-end region owned by dst_slot while preserving src_slot's active residency!
    reset_slot_to_decode_empty(dst_slot, &kv, /*keep_host_storage=*/false);
    std::vector<uint8_t> tmp_d;
    std::vector<uint8_t> tmp_s;
    constexpr int kCopyBlock = 4096;
    for (int s = 0; s < 4; ++s) {
        const int ratio = (s < 3) ? 2 : 1;
        const auto& src = table(s, src_slot);
        auto& dst = table(s, dst_slot);
        const int n = std::min(src.valid_len, std::min(dst.logical_cap, (seq_len + ratio - 1) / ratio));
        if (n <= 0) continue;
        // Materialize all rows [0..n) into dst's own private TailChunks rather than duplicating raw
        // /dev/shm SharedBlockView pointers (which are bound exclusively to src_slot's Rank-0 Radix Lease!).
        tmp_d.resize(size_t(std::min(n, kCopyBlock)) * kCmpDataBytes);
        tmp_s.resize(size_t(std::min(n, kCopyBlock)) * kCmpScBytes);
        for (int off = 0; off < n; off += kCopyBlock) {
            const int take = std::min(kCopyBlock, n - off);
            src.storage.read_contiguous(off, take, tmp_d.data(), tmp_s.data());
            host_private_bytes_ += dst.storage.write_contiguous(off, take, tmp_d.data(), tmp_s.data());
        }
        dst.valid_len = n;
        if (n <= dst.hbm_cap) {
            dst.wrapped = false;
            ensure_linear_prefix(rt, st, kv, s, dst_slot, n);
            dst.linear_filled = n;
        } else {
            dst.wrapped = true;
            dst.linear_filled = 0;
        }
    }
}

void HostKvOffloadStore::snapshot_slot(int slot, int prefix_len, std::vector<uint8_t>& out) const {
    out.clear();
    if (!enabled_ || slot < 0 || slot >= max_slots_ || prefix_len <= 0) return;
    size_t total = 0;
    for (int s = 0; s < 4; ++s) {
        const int ratio = (s < 3) ? 2 : 1;
        const size_t n = size_t((prefix_len + ratio - 1) / ratio);
        total += n * (kCmpDataBytes + kCmpScBytes);
    }
    out.resize(total, 0);
    size_t off = 0;
    for (int s = 0; s < 4; ++s) {
        const int ratio = (s < 3) ? 2 : 1;
        const int n = (prefix_len + ratio - 1) / ratio;
        const auto& tbl = table(s, slot);
        tbl.storage.read_contiguous(0, n, out.data() + off, out.data() + off + size_t(n) * kCmpDataBytes);
        off += size_t(n) * (kCmpDataBytes + kCmpScBytes);
    }
}

void HostKvOffloadStore::restore_slot(DirectRuntime& rt, const Stream& st, CompressedKvCache& kv,
                                      int slot, int prefix_len, const uint8_t* data, size_t bytes) {
    if (!enabled_ || slot < 0 || slot >= max_slots_ || prefix_len <= 0 || !data || bytes == 0) return;
    reset_slot_to_decode_empty(slot, &kv, /*keep_host_storage=*/false);
    size_t off = 0;
    for (int s = 0; s < 4; ++s) {
        const int ratio = (s < 3) ? 2 : 1;
        const int n = (prefix_len + ratio - 1) / ratio;
        const size_t need = size_t(n) * (kCmpDataBytes + kCmpScBytes);
        if (off + need > bytes) throw std::runtime_error("host_kv_offload: restore snapshot size mismatch");
        auto& tbl = table(s, slot);
        const int copy_n = std::min(n, tbl.logical_cap);
        host_private_bytes_ += tbl.storage.write_contiguous(
            0, copy_n, data + off, data + off + size_t(n) * kCmpDataBytes);
        tbl.valid_len = copy_n;
        if (copy_n <= tbl.hbm_cap) {
            tbl.wrapped = false;
            ensure_linear_prefix(rt, st, kv, s, slot, copy_n);
            tbl.linear_filled = copy_n;
        } else {
            tbl.wrapped = true;
            tbl.linear_filled = 0;
        }
        off += need;
    }
}

void HostKvOffloadStore::read_rows(int s, int slot, int row_start, int row_count,
                                   uint8_t* dst_data, uint8_t* dst_sc) const {
    if (row_count <= 0) return;
    if (!enabled_ || s < 0 || s >= 4 || slot < 0 || slot >= max_slots_ || row_start < 0) {
        if (dst_data) std::memset(dst_data, 0, size_t(row_count) * kCmpDataBytes);
        if (dst_sc) std::memset(dst_sc, 0, size_t(row_count) * kCmpScBytes);
        return;
    }
    table(s, slot).storage.read_contiguous(row_start, row_count, dst_data, dst_sc);
}

void HostKvOffloadStore::write_rows(int s, int slot, int row_start, int row_count,
                                    const uint8_t* src_data, const uint8_t* src_sc) {
    if (!enabled_ || s < 0 || s >= 4 || slot < 0 || slot >= max_slots_ || row_start < 0 || row_count <= 0) return;
    host_private_bytes_ += table(s, slot).storage.write_contiguous(row_start, row_count, src_data, src_sc);
}

void HostKvOffloadStore::finish_restore(DirectRuntime& rt, const Stream& st, CompressedKvCache& kv,
                                        int slot, int prefix_len) {
    if (!enabled_ || slot < 0 || slot >= max_slots_ || prefix_len <= 0) return;
    reset_slot_to_decode_empty(slot, &kv, /*keep_host_storage=*/true);
    for (int s = 0; s < 4; ++s) {
        const int ratio = (s < 3) ? 2 : 1;
        const int n = (prefix_len + ratio - 1) / ratio;
        auto& tbl = table(s, slot);
        const int copy_n = std::min(n, tbl.logical_cap);
        tbl.valid_len = copy_n;
        if (copy_n <= tbl.hbm_cap) {
            tbl.wrapped = false;
            ensure_linear_prefix(rt, st, kv, s, slot, copy_n);
            tbl.linear_filled = copy_n;
        } else {
            tbl.wrapped = true;
            tbl.linear_filled = 0;
        }
    }
}

void HostKvOffloadStore::seed_long_ctx(DirectRuntime& rt, const Stream& st, CompressedKvCache& kv,
                                       int slot, int prefix_len, int target_pos) {
    if (!enabled_ || slot < 0 || slot >= max_slots_) return;
    ensure_slot_region(rt, st, kv, slot, KvHbmRegion::Decode);
    std::vector<uint8_t> tmp_d;
    std::vector<uint8_t> tmp_s;
    for (int s = 0; s < 4; ++s) {
        const int ratio = (s < 3) ? 2 : 1;
        const int src_n = prefix_len / ratio;
        const int dst_n = target_pos / ratio;
        auto& tbl = table(s, slot);
        tmp_d.resize(size_t(src_n) * kCmpDataBytes);
        tmp_s.resize(size_t(src_n) * kCmpScBytes);
        tbl.storage.read_contiguous(0, src_n, tmp_d.data(), tmp_s.data());
        int done = src_n;
        while (done < dst_n) {
            const int take = std::min(src_n, dst_n - done);
            host_private_bytes_ += tbl.storage.write_contiguous(done, take, tmp_d.data(), tmp_s.data());
            done += take;
        }
        tbl.valid_len = std::max(tbl.valid_len, dst_n);
        const int hot_n = std::min(tbl.valid_len, tbl.hbm_cap);
        tbl.wrapped = (tbl.valid_len > tbl.hbm_cap);
        if (hot_n > 0) {
            ensure_linear_prefix(rt, st, kv, s, slot, hot_n);
        }
        tbl.linear_filled = tbl.wrapped ? 0 : tbl.valid_len;
    }
}

}  // namespace g2m
