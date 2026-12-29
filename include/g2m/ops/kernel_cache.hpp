// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "g2m/expected.hpp"
#include "g2m/ops/codegen.hpp"

namespace g2m {
class DirectRuntime;
}  // namespace g2m

namespace g2m::ops {

// Self-contained FIPS 180-4 SHA-256 hex digest (pure host C++20, zero OpenSSL).
std::string sha256_hex(const uint8_t* data, size_t size);
std::string sha256_hex(std::string_view text);

// Strongly typed uploaded TPC kernel ISA handle (prevents confusion with tensor DevVA).
struct KernelHandle {
  uint64_t raw = 0;
  constexpr explicit operator bool() const noexcept { return raw != 0; }
  constexpr bool operator==(const KernelHandle&) const noexcept = default;
};

// Thread-safe, single-flight in-memory Gaudi2 VLIW machine-code cache bound to DirectRuntime.
// Zero tpc-clang subprocess, zero disk cache, zero runtime environment variables.
class VliwKernelCache {
 public:
  struct Stats {
    size_t compiled = 0;
    size_t hits = 0;
    size_t total_isa_bytes = 0;
  };

  explicit VliwKernelCache(DirectRuntime& rt);
  ~VliwKernelCache() = default;

  VliwKernelCache(const VliwKernelCache&) = delete;
  VliwKernelCache& operator=(const VliwKernelCache&) = delete;

  // Compile (or fetch cached) a CodegenKernelSpec directly to Gaudi2 VLIW machine code
  // and upload into SCAL hbm_binary.
  [[nodiscard]] Expected<KernelHandle, Error> try_compile_or_get(const CodegenKernelSpec& spec);
  [[nodiscard]] uint64_t compile_or_get(const CodegenKernelSpec& spec);

  // Compile (or fetch cached) arbitrary pure in-memory Gaudi2 VLIW .text bytes.
  [[nodiscard]] uint64_t compile_or_get_vliw(const std::string& cache_key,
                               const std::function<std::vector<uint8_t>()>& emit_fn,
                               const std::string& debug_name = "");

  Stats stats() const;

 private:
  DirectRuntime& rt_;
  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::unordered_set<std::string> in_flight_;
  std::unordered_map<std::string, uint64_t> mem_cache_;
  size_t compiled_ = 0;
  size_t hits_ = 0;
  size_t total_isa_bytes_ = 0;
};

}  // namespace g2m::ops
