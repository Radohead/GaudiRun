// SPDX-License-Identifier: Apache-2.0
// Layer 2: Model-agnostic VisionMetaCache & two-stage on-demand materialization planner (Issue #9).
#include "g2m/vision_meta_cache.hpp"

#include <algorithm>
#include <cstring>
#include <exception>

namespace g2m {

size_t VisionMetaKeyHash::operator()(const VisionMetaKey& k) const noexcept {
    uint64_t h0 = 0;
    uint64_t h1 = 0;
    std::memcpy(&h0, k.raw_sha256.data(), sizeof(h0));
    std::memcpy(&h1, k.raw_sha256.data() + 8u, sizeof(h1));
    uint64_t h = h0 ^ (h1 + 0x9e3779b97f4a7c15ull + (h0 << 6) + (h0 >> 2));
    h ^= uint64_t(uint32_t(k.max_n_token)) * 0xbf58476d1ce4e5b9ull;
    h ^= (uint64_t(k.media_kind) * 0x94d049bb133111ebull) ^ (k.epoch_gen * 0xd6e8feb86659fd93ull);
    return size_t(h);
}

VisionMetaCache::VisionMetaCache(size_t max_bytes) : max_bytes_(max_bytes) {}

bool VisionMetaCache::set_epoch(const std::string& backend_id,
                                const std::array<uint8_t, 16>& bundle_sha256_prefix,
                                const std::string& compute_dtype) {
    VisionMetaEpoch next;
    next.backend_id = backend_id;
    next.bundle_sha256_prefix = bundle_sha256_prefix;
    next.compute_dtype = compute_dtype;
    std::lock_guard<std::mutex> lk(mu_);
    if (epoch_.generation != 0 && epoch_.same_namespace(next)) {
        return false;
    }
    next.generation = epoch_.generation + 1ull;
    epoch_ = std::move(next);
    if (!lru_.empty()) {
        lru_.clear();
        map_.clear();
        cur_bytes_ = 0;
    }
    epoch_rotations_.fetch_add(1, std::memory_order_relaxed);
    return true;
}

VisionMetaEpoch VisionMetaCache::current_epoch() const {
    std::lock_guard<std::mutex> lk(mu_);
    return epoch_;
}

void VisionMetaCache::set_max_bytes(size_t max_bytes) {
    std::lock_guard<std::mutex> lk(mu_);
    max_bytes_ = max_bytes;
    if (max_bytes_ == 0) {
        lru_.clear();
        map_.clear();
        cur_bytes_ = 0;
    } else {
        evict_for_locked(0u);
    }
}

VisionMetaKey VisionMetaCache::make_key(const uint8_t raw_sha256[32], int32_t max_n_token, uint8_t media_kind) const {
    VisionMetaKey k;
    if (raw_sha256) {
        std::memcpy(k.raw_sha256.data(), raw_sha256, 32u);
    }
    k.max_n_token = max_n_token;
    k.media_kind = media_kind;
    std::lock_guard<std::mutex> lk(mu_);
    k.epoch_gen = epoch_.generation;
    return k;
}

void VisionMetaCache::evict_for_locked(size_t need_bytes) {
    while (!lru_.empty() && (cur_bytes_ + need_bytes > max_bytes_)) {
        const auto& bk = lru_.back();
        const size_t sz = estimate_vision_meta_entry_bytes(bk.second);
        cur_bytes_ = (sz <= cur_bytes_) ? (cur_bytes_ - sz) : 0u;
        map_.erase(bk.first);
        lru_.pop_back();
        evictions_.fetch_add(1, std::memory_order_relaxed);
    }
}

bool VisionMetaCache::lookup(const VisionMetaKey& key, VisionMetaEntry& out) {
    std::lock_guard<std::mutex> lk(mu_);
    if (max_bytes_ == 0 || key.epoch_gen != epoch_.generation) {
        misses_.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    auto it = map_.find(key);
    if (it == map_.end()) {
        misses_.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    lru_.splice(lru_.begin(), lru_, it->second);
    out = it->second->second;
    hits_.fetch_add(1, std::memory_order_relaxed);
    return true;
}

void VisionMetaCache::insert(const VisionMetaKey& key, const VisionMetaEntry& entry) {
    const size_t sz = estimate_vision_meta_entry_bytes(entry);
    std::lock_guard<std::mutex> lk(mu_);
    if (max_bytes_ == 0 || sz > max_bytes_ || key.epoch_gen != epoch_.generation) {
        return;
    }
    auto it = map_.find(key);
    if (it != map_.end()) {
        const size_t old_sz = estimate_vision_meta_entry_bytes(it->second->second);
        cur_bytes_ = (old_sz <= cur_bytes_) ? (cur_bytes_ - old_sz) : 0u;
        lru_.erase(it->second);
        map_.erase(it);
    }
    evict_for_locked(sz);
    VisionMetaEntry copy = entry;
    copy.epoch_gen = key.epoch_gen;
    lru_.emplace_front(key, std::move(copy));
    map_[key] = lru_.begin();
    cur_bytes_ += sz;
}

VisionMetaEncodeResult VisionMetaCache::get_or_encode(const VisionMetaKey& key, const EncodeFn& encode_fn) {
    std::shared_ptr<InFlightSlot> slot;
    bool is_leader = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (max_bytes_ > 0 && key.epoch_gen == epoch_.generation) {
            auto it = map_.find(key);
            if (it != map_.end()) {
                lru_.splice(lru_.begin(), lru_, it->second);
                VisionMetaEncodeResult hit;
                hit.ok = true;
                hit.cache_hit = true;
                hit.entry = it->second->second;
                hits_.fetch_add(1, std::memory_order_relaxed);
                return hit;
            }
        }
        auto fit = in_flight_.find(key);
        if (fit != in_flight_.end()) {
            slot = fit->second;
            sf_joins_.fetch_add(1, std::memory_order_relaxed);
        } else {
            misses_.fetch_add(1, std::memory_order_relaxed);
            slot = std::make_shared<InFlightSlot>();
            in_flight_.emplace(key, slot);
            is_leader = true;
        }
    }

    if (!is_leader) {
        VisionMetaEncodeResult joined = slot->fut.get();
        joined.singleflight_joined = true;
        return joined;
    }

    // Execute encode_fn strictly outside mu_ so other keys and cache lookups stay unblocked.
    VisionMetaEncodeResult res;
    encode_calls_.fetch_add(1, std::memory_order_relaxed);
    try {
        VisionMetaEntry entry;
        std::string err;
        int status = 200;
        if (encode_fn && encode_fn(entry, err, status)) {
            entry.epoch_gen = key.epoch_gen;
            res.ok = true;
            res.entry = std::move(entry);
            res.http_status = 200;
        } else {
            res.ok = false;
            res.err = err.empty() ? "vision metadata encode failed" : std::move(err);
            res.http_status = (status >= 400 && status < 600) ? status : 500;
        }
    } catch (const std::exception& e) {
        res.ok = false;
        res.err = e.what();
        res.http_status = 500;
    } catch (...) {
        res.ok = false;
        res.err = "unknown exception during vision metadata encode";
        res.http_status = 500;
    }

    {
        std::lock_guard<std::mutex> lk(mu_);
        if (res.ok && max_bytes_ > 0 && key.epoch_gen == epoch_.generation) {
            const size_t sz = estimate_vision_meta_entry_bytes(res.entry);
            if (sz <= max_bytes_) {
                auto it = map_.find(key);
                if (it != map_.end()) {
                    const size_t old_sz = estimate_vision_meta_entry_bytes(it->second->second);
                    cur_bytes_ = (old_sz <= cur_bytes_) ? (cur_bytes_ - old_sz) : 0u;
                    lru_.erase(it->second);
                    map_.erase(it);
                }
                evict_for_locked(sz);
                lru_.emplace_front(key, res.entry);
                map_[key] = lru_.begin();
                cur_bytes_ += sz;
            }
        }
        auto fit = in_flight_.find(key);
        if (fit != in_flight_.end() && fit->second == slot) {
            in_flight_.erase(fit);
        }
    }
    slot->prom.set_value(res);
    return res;
}

bool VisionMetaCache::verify_or_invalidate_salt(const VisionMetaKey& key,
                                                const std::array<uint8_t, 32>& actual_span_sha256) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = map_.find(key);
    if (it == map_.end()) return true;
    if (it->second->second.span_sha256 == actual_span_sha256) return true;
    const size_t sz = estimate_vision_meta_entry_bytes(it->second->second);
    cur_bytes_ = (sz <= cur_bytes_) ? (cur_bytes_ - sz) : 0u;
    lru_.erase(it->second);
    map_.erase(it);
    salt_mismatches_.fetch_add(1, std::memory_order_relaxed);
    return false;
}

bool VisionMetaCache::invalidate(const VisionMetaKey& key) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = map_.find(key);
    if (it == map_.end()) return false;
    const size_t sz = estimate_vision_meta_entry_bytes(it->second->second);
    cur_bytes_ = (sz <= cur_bytes_) ? (cur_bytes_ - sz) : 0u;
    lru_.erase(it->second);
    map_.erase(it);
    return true;
}

void VisionMetaCache::clear() {
    std::lock_guard<std::mutex> lk(mu_);
    lru_.clear();
    map_.clear();
    cur_bytes_ = 0;
}

size_t VisionMetaCache::entry_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    return map_.size();
}

size_t VisionMetaCache::approx_bytes() const {
    std::lock_guard<std::mutex> lk(mu_);
    return cur_bytes_;
}

VisionMaterializePlan plan_vision_materialization(
    const std::vector<VisionSpanRange>& spans,
    int32_t eff_hit_pos,
    int32_t replay_min_pos,
    size_t inflight_deferred_raw_bytes,
    size_t req_raw_bytes,
    int retry_count,
    bool salt_mismatch,
    size_t max_deferred_raw_bytes,
    int max_retries) {
    VisionMaterializePlan plan;
    plan.need_lo = vision_need_lo(eff_hit_pos, replay_min_pos);

    if (salt_mismatch) {
        if (retry_count >= max_retries) {
            plan.action = VisionMaterializeAction::FailClosedRetryExhausted;
            plan.release_deferred_raw = true;
            return plan;
        }
        plan.action = VisionMaterializeAction::RebuildFullSaltMismatch;
        for (size_t i = 0; i < spans.size(); ++i) {
            plan.rpc_span_indices.push_back(i);
            // P1-6: never re-encode spans that are already materialized (their raw_bytes may be empty).
            if (!spans[i].materialized) {
                plan.materialize_indices.push_back(i);
            }
        }
        return plan;
    }

    bool missing_raw_on_evicted = false;
    for (size_t i = 0; i < spans.size(); ++i) {
        const auto& sp = spans[i];
        const int64_t end_pos = int64_t(sp.start_pos) + int64_t(sp.n_tokens);
        if (end_pos > int64_t(plan.need_lo)) {
            plan.rpc_span_indices.push_back(i);
            if (!sp.materialized) {
                plan.materialize_indices.push_back(i);
                if (!sp.raw_available) missing_raw_on_evicted = true;
            }
        }
    }

    if (plan.materialize_indices.empty()) {
        plan.action = VisionMaterializeAction::SkipAllCached;
        plan.release_deferred_raw = true;
        return plan;
    }

    if (missing_raw_on_evicted) {
        plan.need_eviction_rematerialize = true;
        plan.action = (retry_count >= max_retries)
            ? VisionMaterializeAction::FailClosedRetryExhausted
            : VisionMaterializeAction::RebuildFullSaltMismatch;
        return plan;
    }

    if (retry_count >= max_retries) {
        plan.action = VisionMaterializeAction::FailClosedRetryExhausted;
        plan.release_deferred_raw = true;
        return plan;
    }

    if (req_raw_bytes > max_deferred_raw_bytes ||
        inflight_deferred_raw_bytes > max_deferred_raw_bytes - req_raw_bytes) {
        plan.action = VisionMaterializeAction::SyncEagerDeferredCapExceeded;
        return plan;
    }

    plan.action = VisionMaterializeAction::MaterializeTail;
    return plan;
}

}  // namespace g2m
