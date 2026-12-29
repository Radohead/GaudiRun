// SPDX-License-Identifier: Apache-2.0
#include "g2m/ops/kernel_cache.hpp"

#include "g2m/direct_mme.hpp"

#include <new>
#include <span>
#include <stdexcept>

namespace g2m::ops {

VliwKernelCache::VliwKernelCache(DirectRuntime& rt) : rt_(rt) {}

Expected<KernelHandle, Error> VliwKernelCache::try_compile_or_get(const CodegenKernelSpec& spec) {
  std::string cache_key;
  std::string debug_name;
  try {
    cache_key = "vliw:" + spec.name + ":" + spec.canonical_hash;
    debug_name = "vliw_" + spec.name;
  } catch (const std::bad_alloc&) {
    return Unexpected(make_error(ErrCode::OutOfMemory, "VliwKernelCache: key allocation failed"));
  }

  std::unique_lock<std::mutex> lk(mu_);
  for (;;) {
    if (auto it = mem_cache_.find(cache_key); it != mem_cache_.end()) {
      ++hits_;
      return KernelHandle{it->second};
    }
    if (in_flight_.count(cache_key) == 0u) {
      try {
        in_flight_.insert(cache_key);
      } catch (const std::bad_alloc&) {
        return Unexpected(make_error(ErrCode::OutOfMemory, "VliwKernelCache: in_flight insert OOM"));
      }
      break;
    }
    cv_.wait(lk);
  }
  lk.unlock();

  struct InFlightGuard {
    std::mutex& mu;
    std::condition_variable& cv;
    std::unordered_set<std::string>& in_flight;
    const std::string& key;
    bool armed = true;
    ~InFlightGuard() noexcept {
      if (!armed) return;
      std::lock_guard<std::mutex> g(mu);
      in_flight.erase(key);
      cv.notify_all();
    }
  } guard{mu_, cv_, in_flight_, cache_key, true};

  auto text_r = try_compile_codegen_vliw(spec);
  if (!text_r) {
    return Unexpected(text_r.error());
  }

  uint64_t dev_addr = 0;
  const size_t isa_bytes = text_r->size();
  try {
    dev_addr = rt_.load_tpc_binary(
        cache_key,
        std::span<const uint8_t>(text_r->data(), text_r->size()),
        debug_name);
  } catch (const std::bad_alloc&) {
    return Unexpected(make_error(ErrCode::OutOfMemory, "VliwKernelCache: load_tpc_binary OOM"));
  } catch (const std::invalid_argument&) {
    return Unexpected(make_error(ErrCode::InvalidArg, "VliwKernelCache: invalid TPC binary"));
  } catch (const std::exception&) {
    return Unexpected(make_error(ErrCode::OpsCache, "VliwKernelCache: load_tpc_binary failed"));
  }
  if (dev_addr == 0ull) {
    return Unexpected(make_error(ErrCode::OpsCache, "VliwKernelCache: load_tpc_binary returned 0"));
  }

  {
    std::lock_guard<std::mutex> lk2(mu_);
    try {
      mem_cache_[cache_key] = dev_addr;
    } catch (const std::bad_alloc&) {
      return Unexpected(make_error(ErrCode::OutOfMemory, "VliwKernelCache: mem_cache insert OOM"));
    }
    ++compiled_;
    total_isa_bytes_ += isa_bytes;
    in_flight_.erase(cache_key);
    guard.armed = false;
    cv_.notify_all();
  }
  return KernelHandle{dev_addr};
}

uint64_t VliwKernelCache::compile_or_get(const CodegenKernelSpec& spec) {
  const std::string key = "vliw:" + spec.name + ":" + spec.canonical_hash;
  return compile_or_get_vliw(
      key,
      [&spec]() { return compile_codegen_vliw(spec); },
      "vliw_" + spec.name);
}

uint64_t VliwKernelCache::compile_or_get_vliw(
    const std::string& cache_key,
    const std::function<std::vector<uint8_t>()>& emit_fn,
    const std::string& debug_name) {
  if (cache_key.empty()) {
    throw std::invalid_argument("VliwKernelCache: empty cache_key");
  }
  if (!emit_fn) {
    throw std::invalid_argument("VliwKernelCache: null emit_fn");
  }

  std::unique_lock<std::mutex> lk(mu_);
  for (;;) {
    if (auto it = mem_cache_.find(cache_key); it != mem_cache_.end()) {
      ++hits_;
      return it->second;
    }
    if (in_flight_.count(cache_key) == 0u) {
      in_flight_.insert(cache_key);
      break;
    }
    cv_.wait(lk);
  }
  lk.unlock();

  uint64_t dev_addr = 0;
  size_t isa_bytes = 0;
  try {
    const std::vector<uint8_t> text = emit_fn();
    isa_bytes = text.size();
    dev_addr = rt_.load_tpc_binary(
        cache_key,
        std::span<const uint8_t>(text.data(), text.size()),
        debug_name.empty() ? cache_key : debug_name);
  } catch (...) {
    std::lock_guard<std::mutex> lk2(mu_);
    in_flight_.erase(cache_key);
    cv_.notify_all();
    throw;
  }

  {
    std::lock_guard<std::mutex> lk2(mu_);
    mem_cache_[cache_key] = dev_addr;
    ++compiled_;
    total_isa_bytes_ += isa_bytes;
    in_flight_.erase(cache_key);
    cv_.notify_all();
  }
  return dev_addr;
}

VliwKernelCache::Stats VliwKernelCache::stats() const {
  std::lock_guard<std::mutex> lk(mu_);
  return Stats{compiled_, hits_, total_isa_bytes_};
}

}  // namespace g2m::ops
