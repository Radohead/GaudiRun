// Block-Shared Content-Hash Radix Prefix Cache + 4-Rank Zero-Dup POSIX /dev/shm Pool + Optional L3 Disk Store.
// Exploits DeepSeek-V4.1-Flash CSA2's strictly append-only, prefix-invariant global KV
// (cmp_kv[0..3] + idx_k[0..3] = exact 890 B/tok in compact mode):
//   - Partitions global KV into content-hashed 256-token blocks (227,840 B/block compact), stored 1x zero-dup.
//   - Attaches compact boundary state (win_kv + [mtp_win_kv] + comp_state + [unaligned tail_global_kv]) to Radix nodes.
//   - Shares blocks & boundary checkpoints across all W worker ranks via lazy sparse POSIX /dev/shm (1x D2H, 0x dup).
//   - Enforces exact real-byte budgets with ancestor-pinned ref-counted LRU eviction and fallocate hole-punching.
#pragma once

#include "g2m/compact_kv_codec.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace g2m {

class PrefixDevVaSlabPool;

struct VlPrefixSpan {
    int32_t start_pos = 0;
    int32_t n_tokens = 0;
    std::array<uint8_t, 32> sha256{};

    bool operator==(const VlPrefixSpan& o) const noexcept {
        return start_pos == o.start_pos && n_tokens == o.n_tokens && sha256 == o.sha256;
    }
    bool operator!=(const VlPrefixSpan& o) const noexcept { return !(*this == o); }
};

struct VlSpan {
    int32_t start_pos = 0;                // global prompt token offset where this image/frame span starts
    int32_t n_tokens = 0;                 // M = n_llm_h * (n_llm_w + 1) + 2
    const uint16_t* bf16_data = nullptr;  // host [n_tokens, 5120] BF16 pre-assembled span (with delimiters)
    std::array<uint8_t, 32> sha256{};     // SHA-256 content hash for Radix cache salt
};

struct PrefixHash128 {
    uint64_t h1 = 0;
    uint64_t h2 = 0;

    bool operator==(const PrefixHash128& o) const noexcept { return h1 == o.h1 && h2 == o.h2; }
    bool operator!=(const PrefixHash128& o) const noexcept { return !(*this == o); }

    static constexpr PrefixHash128 seed() noexcept {
        return {0x243f6a8885a308d3ull, 0x13198a2e03707344ull};
    }

    static PrefixHash128 advance(PrefixHash128 prev, const int32_t* toks, int n) noexcept;
    // Mix an already-computed 128-bit multimodal salt into an advanced token hash (shared by live & disk bootstrap).
    static PrefixHash128 advance_with_salt(PrefixHash128 prev, const int32_t* toks, int n,
                                           PrefixHash128 mm_salt) noexcept;
    // Phase 9A: deterministic 128-bit multimodal salt for token range [range_start, range_start + n).
    // Returns {0, 0} when vl_spans is null/empty or no span overlaps [range_start, range_start + n).
    static PrefixHash128 compute_range_mm_salt(int range_start, int n,
                                               const std::vector<VlPrefixSpan>* vl_spans) noexcept;
    static PrefixHash128 advance_range(PrefixHash128 prev, const int32_t* toks, int range_start, int n,
                                       const std::vector<VlPrefixSpan>* vl_spans = nullptr) noexcept;
    static uint64_t checksum64(const void* data, size_t bytes) noexcept;
    static uint32_t crc32(const void* data, size_t bytes) noexcept;
    std::string hex() const;
    // Lowercase 32-hex big-endian wire encoding for /v1/radix_digest (no underscore).
    void to_be16(uint8_t out[16]) const noexcept;
    std::string hex32() const;
};

// ============================================================================
// /v1/radix_digest Wire Contract Primitives (schema_version = 1)
// ============================================================================
inline constexpr uint32_t kRadixDigestSchemaVersion = 1u;
inline constexpr uint32_t kRadixDigestSchemaVersionV2 = 2u;
inline constexpr uint32_t kCanonSpecVersionV2 = 2u;
inline constexpr uint32_t kCanonBlockUnitsV2 = 1024u;
inline constexpr std::string_view kHashSchemeTokenV1 = "token_splitmix64_b256_v1";
inline constexpr std::string_view kHashSchemeUtf8CanonV2 = "utf8_canon_sha256_b256_v2";
// Per-physical-slot canonical v2 reverse-map capacity (P1-12: raised 8 -> 16 to avoid
// evicting warm system-prompt keys shared across >8 tool/effort profiles).
// Trust-domain declaration: digest_slots_ and canon_slots_ operate in a trusted single-tenant
// / internal-cluster control plane; X-G2M-Tenant provides routing domain separation, not
// cryptographic isolation against untrusted multi-tenant adversarial probing.
inline constexpr size_t kMaxCanonKeysPerSlot = 16u;
inline constexpr size_t kRadixDigestMaxPrefixHashes = 4096u;
inline constexpr size_t kRadixBloomMaxBits = 8u * 1024u * 1024u;
inline constexpr uint32_t kRadixBloomMaxHashes = 16u;
inline constexpr uint32_t kRadixBloomDefaultHashes = 4u;
inline constexpr size_t kRadixBloomDefaultMinBits = 4096u;

// FIPS 180-4 SHA-256 raw 32-byte digest (zero external deps, shared by Bloom & tenant separation).
void radix_sha256(const void* data, size_t len, uint8_t out[32]) noexcept;

// Standard RFC 4648 Base64 ('+', '/', '=') encoder/decoder for Bloom filter wire payloads.
std::string encode_base64_standard(const uint8_t* data, size_t len);
bool decode_base64_standard(std::string_view input, std::vector<uint8_t>& out);

// W4.8 Fail-Closed tenant namespace validator & SHA-256 domain separator.
// Accepts [A-Za-z0-9_.:-] of length 1..128; rejects empty, whitespace-only, or control/invalid bytes.
struct CanonKeyEntry {
    PrefixHash128 key{};
    uint32_t covering_block_idx = 0u;
};

bool sanitize_radix_tenant_namespace(std::string_view raw, std::string& out);
PrefixHash128 apply_radix_tenant_domain(PrefixHash128 key, std::string_view sanitized_tenant) noexcept;
PrefixHash128 apply_radix_tenant_domain_v2(PrefixHash128 key, std::string_view sanitized_tenant) noexcept;

// HTTP If-None-Match matcher for ETag: "<epoch>" (exact, weak W/"...", list, or "*").
bool etag_matches_if_none_match(std::string_view if_none_match, uint64_t epoch) noexcept;

struct RadixBloomFilter {
    std::vector<uint8_t> bits;
    size_t num_bits = 0;
    uint32_t num_hashes = 0;

    static bool init(RadixBloomFilter& out, size_t num_bits, uint32_t num_hashes);
    static bool from_bytes(RadixBloomFilter& out, std::vector<uint8_t> bits, size_t num_bits, uint32_t num_hashes);
    static void hash_pair(PrefixHash128 key, uint64_t& h1, uint64_t& h2) noexcept;
    void insert(PrefixHash128 key) noexcept;
    bool contains(PrefixHash128 key) const noexcept;
    std::string bits_base64() const;
};

struct RadixDigestSnapshot {
    uint32_t schema_version = kRadixDigestSchemaVersion;
    std::string hash_scheme;
    uint32_t canon_spec_version = 0u;
    uint32_t block_tokens = 256u;
    uint64_t epoch = 0;
    uint64_t total_cached_blocks = 0;
    std::vector<PrefixHash128> prefix_hashes;
    bool has_bloom = false;
    RadixBloomFilter bloom{};
};

struct PrefixKvLayout {
    static constexpr int kBlockTokens = 256;
    static constexpr int kSwaActRows = 134;
    static constexpr int kWinCap = 256;
    static constexpr int kNumLayers = 40;
    static constexpr int kNumEncLayers = 21;
    static constexpr int kNumMtpLayers = 3;
    static constexpr int kHeadDim = 512;
    static constexpr int kIdxDim = 128;

    bool compact_cmp = true;
    bool compact_idx = true;
    bool compact_win = false;
    bool prefix_compact_swa = true;
    bool host_offload = false;

    uint64_t cmp_row_bytes = 256;
    uint64_t cmp_sc_row_bytes = 32;
    uint64_t idx_row_bytes = 64;
    uint64_t idx_sc_row_bytes = 4;
    uint64_t win_row_bytes = 1024;
    uint64_t win_sc_row_bytes = 0;
    uint64_t mtp_win_slot_bytes = 262144;  // 256 * 512 * 2
    uint64_t comp_state_bytes = 24576;     // 3 * 2 * 2 * 512 * 4
    uint64_t block_bytes = 227840;         // exact 256 * 890 B in compact mode (288B/row cmp + 68B/row idx)
    uint64_t max_ckpt_bytes = 0;
    uint64_t layout_hash = 0;
    PrefixHash128 model_fingerprint{};     // Post-9 L2: 128-bit model/weight/topology fingerprint for NVMe isolation

    struct GlobalSliceLayout {
        uint64_t cmp_off[4]{};
        uint64_t cmp_bytes[4]{};
        uint64_t cmp_sc_off[4]{};
        uint64_t cmp_sc_bytes[4]{};
        uint64_t idx_off[4]{};
        uint64_t idx_bytes[4]{};
        uint64_t idx_sc_off[4]{};
        uint64_t idx_sc_bytes[4]{};
        uint64_t total_bytes = 0;
    };

    static PrefixKvLayout make(bool compact_cmp, bool compact_idx, bool compact_win,
                               bool prefix_compact_swa, bool host_offload);

    GlobalSliceLayout global_slice(int n_tokens) const;
    uint64_t win_bytes(int prefix_len, bool full_40l) const;
    uint64_t mtp_bytes(bool full_40l) const;
    uint64_t ckpt_bytes(int prefix_len, bool full_40l) const;
};

// ============================================================================
// Phase 6 W2.3 (Topic 5A): Cross-Instance Peer-RO /dev/shm Radix Prefix ABI
// ============================================================================
// Owner maps /dev/shm/<name> RW (sole writer) and /dev/shm/<name>_lease RW (4 KiB lease table).
// Sibling instances map /dev/shm/<name> STRICTLY PROT_READ (hardware MMU fault isolation!) and
// /dev/shm/<name>_lease RW solely to claim/release short-lived read leases.
constexpr uint64_t kPrefixPeerShmMagic = 0x47324D5058354131ull;  // "G2MPX5A1"
constexpr uint32_t kPrefixPeerShmVersion = 1u;
constexpr uint32_t kPrefixPeerMaxBlockSlots = 4096u;             // covers up to 1M tokens (4096 * 256)
constexpr uint32_t kPrefixPeerMaxLeases = 64u;                   // 64 * 64 B = 4096 B (1 page)

struct alignas(64) PrefixPeerHeader {
    uint64_t magic = 0;
    uint32_t version = 0;
    int32_t owner_pid = 0;
    uint32_t owner_uid = 0;
    uint32_t flags = 0;
    uint64_t owner_start_time = 0;
    uint64_t layout_hash = 0;
    uint64_t block_bytes = 0;
    uint64_t max_ckpt_payload_bytes = 0;
    uint64_t block_stride = 0;
    uint64_t ckpt_stride = 0;
    uint32_t max_blocks = 0;
    uint32_t max_ckpts = 0;
    uint64_t block_meta_off = 0;
    uint64_t ckpt_meta_off = 0;
    uint64_t block_data_off = 0;
    uint64_t ckpt_data_off = 0;
    uint64_t total_bytes = 0;
    std::atomic<uint64_t> dir_epoch{0};
    std::atomic<uint32_t> ready{0};
    uint32_t reserved = 0;
};

// 64-byte cache-line aligned lock-free block descriptor (odd gen = writing/invalid, even >= 2 = published).
struct alignas(64) PeerBlockMeta {
    std::atomic<uint64_t> gen{0};
    uint64_t key_h1 = 0;
    uint64_t key_h2 = 0;
    uint64_t payload_checksum = 0;
    uint32_t depth_blocks = 0;
    uint32_t reserved = 0;
    uint64_t pad[3]{};
};
static_assert(sizeof(PeerBlockMeta) == 64, "PeerBlockMeta must be 64B");

// 128-byte aligned lock-free checkpoint descriptor (odd gen = writing/invalid, even >= 2 = published).
// `uint32_t block_slots[num_blocks]` is stored at align4(ckpt_bytes) inside the ckpt data slot.
struct alignas(64) PeerCkptMeta {
    std::atomic<uint64_t> gen{0};
    uint64_t full_h1 = 0;
    uint64_t full_h2 = 0;
    uint64_t anchor_h1 = 0;
    uint64_t anchor_h2 = 0;
    uint64_t payload_checksum = 0;
    int32_t prefix_len = 0;
    int32_t replay_min_pos = 0;
    uint32_t num_blocks = 0;
    uint32_t ckpt_bytes = 0;
    uint32_t flags = 0;  // bit 0 = full_40l
    uint32_t reserved = 0;
    uint64_t pad[5]{};
};
static_assert(sizeof(PeerCkptMeta) == 128, "PeerCkptMeta must be 128B");

// 64-byte peer read lease slot inside separate 4 KiB /dev/shm/<name>_lease file.
// Owner defensively verifies `/proc/<peer_pid>/stat` start_time and auto-reclaims dead peers in <=10 ms.
// Tagged `state` encoding:
//   0 = free
//   non-zero = (uint64_t(uint32_t(pid)) << 32) | ((uint64_t(tag30) & 0x3fffffffull) << 2) | (mode & 3ull)
//   where mode == 2 (initializing, pid atomically visible to owner) and mode == 1 (active).
// All reclaim & release transitions use strict CAS against the exact tagged `state` (zero blind overwrites).
inline constexpr uint64_t make_peer_lease_state(int32_t pid, uint32_t tag30, uint32_t mode) noexcept {
    return (uint64_t(uint32_t(pid)) << 32) | ((uint64_t(tag30) & 0x3fffffffull) << 2) | (uint64_t(mode) & 3ull);
}
inline constexpr uint32_t peer_lease_state_mode(uint64_t st) noexcept { return uint32_t(st & 3ull); }
inline constexpr int32_t peer_lease_state_pid(uint64_t st) noexcept { return int32_t(uint32_t(st >> 32)); }

struct alignas(64) PeerLeaseSlot {
    std::atomic<uint64_t> state{0};        // 0 = free, tagged mode=2 init, tagged mode=1 active
    std::atomic<int32_t> peer_pid{0};
    std::atomic<int32_t> ckpt_slot{-1};
    std::atomic<uint64_t> peer_start_time{0};
    std::atomic<uint64_t> ckpt_gen{0};
    std::atomic<uint64_t> acquire_ns{0};
    uint64_t pad[3]{};
};
static_assert(sizeof(PeerLeaseSlot) == 64, "PeerLeaseSlot must be 64B");
static_assert(kPrefixPeerMaxLeases * sizeof(PeerLeaseSlot) == 4096, "Peer lease table must fit in 4 KiB");

// Linux /proc/<pid>/stat field-22 start_time helpers (prevents PID reuse false positives).
uint64_t read_proc_start_time(int32_t pid) noexcept;
bool is_pid_alive_with_start_time(int32_t pid, uint64_t expected_start_time) noexcept;
uint64_t peer_monotonic_ns() noexcept;

// ============================================================================
// Pure-Function PrefixShmPool Budget & Slot Planning Control Law (SSOT)
// ============================================================================
// Deterministic, zero-syscall, overflow-safe planner shared by PrefixShmPool::plan_pool and unit tests:
//   - Hard caps: max_blocks <= 524,288 (Peer-RO wire ABI ceiling), max_ckpts <= 2,048 (<= 8,192 wire ABI).
//   - Steady-state checkpoint share: 1/12 (~8.33%) of effective budget measured in exact ckpt_stride units
//     for all pools with cap >= 96 * ckpt_stride (eliminates legacy nc=8192 / +29.66 GiB over-allocation).
//   - Tight /dev/shm safety: when shm_share && shm_avail_bytes > 0, total_bytes <= shm_avail_bytes / 3
//     is unconditionally enforced (SIGBUS-free). Small-pool checkpoints stay <= 25% of safe_cap for
//     safe_cap >= 8 * ckpt_stride (<= 8 slots, vs legacy 50%), with an anti-livelock double-buffer floor
//     (nc >= 2 when cap >= 3 * ckpt_stride, e.g. 34.8% on 64 MiB /dev/shm) and mandatory 1-slot floor.
//   - Note on shm_avail_bytes == 0: matches PrefixShmPool::query_shm_avail_bytes() unknown/unconstrained
//     fallback (caller passing real statvfs bytes > 0 activates strict safe_cap = shm_avail_bytes / 3).
inline constexpr uint32_t kPrefixShmMaxBlocksCap = 524288u;
inline constexpr uint32_t kPrefixShmMaxCkptsCap = 2048u;
inline constexpr uint64_t kPrefixShmCkptBudgetDivisor = 12ull;      // 8.33% steady-state ckpt share
inline constexpr uint32_t kPrefixShmSmallCkptFloorCap = 8u;         // small-pool interior/multi-turn floor
inline constexpr uint64_t kPrefixShmSmallCkptShmDivisor = 4ull;     // <= 25% of /dev/shm cap for small floor
inline constexpr uint64_t kPrefixShmSmallCkptLocalDivisor = 2ull;   // lazy local-heap floor (0 B unused)
inline constexpr uint64_t kPrefixShmDoubleBufMinStrides = 3ull;     // nc>=2 when cap >= 3*ckpt_stride (anti-livelock)
inline constexpr uint32_t kPrefixShmMinSinglePrefixBlocks = 64u;    // 16K single-prefix floor on tiny unconstrained pools

struct PrefixShmPlanInput {
    uint64_t block_bytes = 0;
    uint64_t max_ckpt_payload_bytes = 0;
    uint64_t requested_budget_bytes = 0;
    bool shm_share = true;
    uint64_t shm_avail_bytes = 0;  // 0 = unknown / unconstrained (matches query_shm_avail_bytes fallback)
};

struct PrefixShmPlanResult {
    bool viable = false;
    uint64_t block_stride = 0;
    uint64_t ckpt_stride = 0;
    uint32_t max_blocks = 0;
    uint32_t max_ckpts = 0;
    uint64_t block_meta_off = 0;
    uint64_t ckpt_meta_off = 0;
    uint64_t block_data_off = 0;
    uint64_t ckpt_data_off = 0;
    uint64_t total_bytes = 0;
    uint64_t effective_budget_bytes = 0;
    uint64_t safe_cap_bytes = 0;  // UINT64_MAX when unconstrained
};

PrefixShmPlanResult plan_prefix_shm_counts(const PrefixShmPlanInput& in) noexcept;

// Shared POSIX /dev/shm pool (when shm_share=true) or per-rank local heap fallback (when shm_share=false).
// Sparse ftruncate guarantees ZERO physical pre-fault on startup; fallocate(PUNCH_HOLE) returns evicted pages.
// In Phase 6 W2.3 (Topic 5A), also exposes a lock-free Peer-RO directory + separate 4 KiB lease table.
class PrefixShmPool {
public:
    struct Config {
        std::string shm_name;
        bool shm_share = true;
        uint64_t layout_hash = 0;
        uint64_t block_bytes = 0;
        uint64_t max_ckpt_payload_bytes = 0;
        uint64_t block_stride = 0;
        uint64_t ckpt_stride = 0;
        uint32_t max_blocks = 0;
        uint32_t max_ckpts = 0;
        uint64_t block_meta_off = 0;
        uint64_t ckpt_meta_off = 0;
        uint64_t block_data_off = 0;
        uint64_t ckpt_data_off = 0;
        uint64_t total_bytes = 0;
        // Optional PCIe mapping hooks used ONLY when shm_share == false (never pins sparse /dev/shm).
        std::function<uint64_t(void*, size_t)> map_host_pcie;
        std::function<void(uint64_t)> unmap_host_pcie;
    };

    PrefixShmPool();
    ~PrefixShmPool();
    PrefixShmPool(const PrefixShmPool&) = delete;
    PrefixShmPool& operator=(const PrefixShmPool&) = delete;

    struct ShmOrphanCleanupResult {
        uint32_t unlinked_files = 0;
        uint64_t freed_bytes = 0;
        uint64_t logical_bytes = 0;
    };

    static uint64_t query_shm_avail_bytes();
    static std::string lease_shm_name(const std::string& shm_name) { return shm_name + "_lease"; }
    static ShmOrphanCleanupResult cleanup_dead_shm_orphans(const std::string& prefix = "g2m_pfx_",
                                                           const std::string& skip_shm_name = "") noexcept;
    static Config plan_pool(const PrefixKvLayout& layout, uint64_t requested_budget_bytes,
                            bool shm_share, const std::string& shm_name,
                            uint64_t& effective_budget_bytes,
                            uint64_t shm_avail_override = 0);

    void create_owner(const Config& cfg);
    void attach_worker(const Config& cfg);
    void detach();

    bool active() const { return active_; }
    bool shm_share() const { return cfg_.shm_share; }
    bool is_owner() const { return owner_; }
    const Config& config() const { return cfg_; }

    uint8_t* block_ptr(uint32_t slot);
    const uint8_t* block_ptr_const(uint32_t slot) const;
    uint64_t block_dev_va(uint32_t slot) const noexcept;
    uint8_t* ckpt_ptr(uint32_t slot);
    const uint8_t* ckpt_ptr_const(uint32_t slot) const;

    // On-demand per-slot physical backing in /dev/shm (preserves sparse ftruncate at startup while
    // guaranteeing SIGBUS-free ENOSPC handling before any write to a newly allocated slot).
    bool ensure_block_backed(uint32_t slot) noexcept;
    bool ensure_ckpt_backed(uint32_t slot, uint64_t need_bytes = 0) noexcept;
    uint64_t ckpt_backed_bytes(uint32_t slot) const noexcept;
    uint64_t total_ckpt_backed_bytes() const noexcept;

    void release_block_slot(uint32_t slot);
    void release_ckpt_slot(uint32_t slot);

    // Owner-only lock-free Peer-RO metadata publication & invalidation (odd=writing/invalid, even>=2=published).
    void publish_block_meta(uint32_t slot, PrefixHash128 key, uint32_t depth_blocks, uint64_t block_bytes);
    void publish_block_meta_with_checksum(uint32_t slot, PrefixHash128 key, uint32_t depth_blocks,
                                          uint64_t payload_checksum);
    void invalidate_block_meta(uint32_t slot);
    uint64_t prepare_ckpt_peer_payload_checksum(uint32_t slot, uint32_t ckpt_bytes,
                                                const std::vector<int32_t>& block_slots);
    void publish_ckpt_meta(uint32_t slot, PrefixHash128 full_key, PrefixHash128 anchor_key,
                           int32_t prefix_len, int32_t replay_min_pos, bool full_40l,
                           uint32_t ckpt_bytes, const std::vector<int32_t>& block_slots);
    void publish_ckpt_meta_with_checksum(uint32_t slot, PrefixHash128 full_key, PrefixHash128 anchor_key,
                                         int32_t prefix_len, int32_t replay_min_pos, bool full_40l,
                                         uint32_t ckpt_bytes, uint32_t num_blocks, uint64_t payload_checksum);
    void invalidate_ckpt_meta(uint32_t slot);

    // Owner-side peer lease table inspection & dead-peer auto-reclamation (<=10 ms).
    uint32_t reclaim_dead_peer_leases(uint64_t max_lease_age_ns = 30ull * 1000000000ull);
    bool is_ckpt_peer_leased(int32_t ckpt_slot, uint64_t max_lease_age_ns = 30ull * 1000000000ull);
    uint64_t dead_peer_leases_reclaimed() const noexcept { return dead_leases_reclaimed_; }
    double last_reclaim_us() const noexcept { return last_reclaim_us_; }

    // Raw metadata pointers for unit tests & diagnostics.
    PrefixPeerHeader* peer_header() noexcept;
    const PrefixPeerHeader* peer_header() const noexcept;
    PeerBlockMeta* block_meta_ptr(uint32_t slot) noexcept;
    PeerCkptMeta* ckpt_meta_ptr(uint32_t slot) noexcept;
    PeerLeaseSlot* lease_table() noexcept { return lease_base_; }

private:
    Config cfg_{};
    bool active_ = false;
    bool owner_ = false;
    int fd_ = -1;
    uint8_t* base_ = nullptr;
    uint64_t block_data_off_ = 0;
    uint64_t ckpt_data_off_ = 0;
    int lease_fd_ = -1;
    PeerLeaseSlot* lease_base_ = nullptr;
    uint64_t dead_leases_reclaimed_ = 0;
    double last_reclaim_us_ = 0.0;

    // Per-slot /dev/shm backing state (cleared on FALLOC_FL_PUNCH_HOLE in release_*_slot).
    std::vector<uint8_t> block_backed_;
    std::vector<uint64_t> ckpt_backed_bytes_;

    // Fallback heap or DevVA slab storage when shm_share == false
    std::vector<std::vector<uint8_t>> local_blocks_;
    std::vector<std::vector<uint8_t>> local_ckpts_;
    std::unique_ptr<PrefixDevVaSlabPool> devva_pool_;
    std::vector<uint8_t*> local_block_ptrs_;
    std::vector<uint64_t> local_block_dev_vas_;
    std::vector<uint32_t> local_block_slab_idx_;
    std::vector<uint32_t> local_block_slot_idx_;
};

// Cross-instance Peer-RO reader manager: discovers sibling same-UID /dev/shm/g2m_pfx_* pools
// (and optional explicit --prefix-peer-shm names), maps them STRICTLY PROT_READ, and performs
// lock-free seqlock + PrefixHash128 + checksum64 verified zero-recompute prefix imports!
struct PrefixPeerStats {
    uint64_t peers_mounted = 0;
    uint64_t peer_hits = 0;
    uint64_t peer_misses = 0;
    uint64_t peer_checksum_rejects = 0;
    uint64_t peer_gen_conflicts = 0;
    uint64_t peer_bytes_copied = 0;
    uint64_t peer_leases_acquired = 0;
    double last_restore_copy_ms = 0.0;
};

class PrefixRadixDir;

class PrefixPeerManager {
public:
    struct PeerHit {
        bool found = false;
        size_t peer_index = 0;
        std::string peer_shm_name;
        int32_t ckpt_slot = -1;
        uint64_t ckpt_gen = 0;
        int prefix_len = 0;
        int replay_min_pos = 0;
        bool full_40l = false;
        uint32_t num_blocks = 0;
        uint32_t ckpt_bytes = 0;
        PrefixHash128 full_key{};
        PrefixHash128 anchor_key{};
    };

    PrefixPeerManager() = default;
    ~PrefixPeerManager();
    PrefixPeerManager(const PrefixPeerManager&) = delete;
    PrefixPeerManager& operator=(const PrefixPeerManager&) = delete;

    void init(const PrefixKvLayout& layout, std::string own_shm_name,
              std::vector<std::string> explicit_peers, bool auto_discover = true);
    void shutdown();

    // Refresh peer mounts (attaches new live same-UID peers matching layout_hash, detaches dead ones).
    void refresh_peers(bool force = false);

    // Lock-free probe across all mounted PROT_READ peer pools for longest valid prefix match.
    PeerHit find_best(const std::vector<int32_t>& prompt, int replay_tail,
                      const std::vector<VlPrefixSpan>* vl_spans = nullptr);

    // Import matched checkpoint + missing blocks directly from peer's PROT_READ shm into local
    // PrefixRadixDir + PrefixShmPool, acquiring a peer lease during the copy and verifying
    // seqlock gen + PrefixHash128 + checksum64 on every block & checkpoint.
    bool import_hit_into_local(const PeerHit& hit, const std::vector<int32_t>& prompt,
                               PrefixRadixDir& local_dir, PrefixShmPool& local_pool,
                               std::vector<std::pair<bool, int32_t>>* out_evicted = nullptr,
                               const std::vector<VlPrefixSpan>* vl_spans = nullptr);

    // Low-level lease helpers exposed for unit tests (SIGKILL peer crash simulation).
    int acquire_peer_lease_raw(size_t peer_index, int32_t ckpt_slot, uint64_t ckpt_gen,
                               int32_t pid_override = 0, uint64_t start_time_override = 0,
                               uint64_t* out_state_token = nullptr);
    void release_peer_lease_raw(size_t peer_index, int lease_idx, uint64_t expected_state_token = 0ull);

    PrefixPeerStats stats() const noexcept;
    size_t peer_count() const noexcept { return peers_.size(); }

private:
    struct PeerMount {
        std::string shm_name;
        int fd = -1;
        uint8_t* ro_base = nullptr;
        uint64_t total_bytes = 0;
        // Cached, bounds-validated layout snapshot from PrefixPeerHeader (prevents TOCTOU OOB reads!).
        uint64_t block_stride = 0;
        uint64_t ckpt_stride = 0;
        uint32_t max_blocks = 0;
        uint32_t max_ckpts = 0;
        uint64_t block_meta_off = 0;
        uint64_t ckpt_meta_off = 0;
        uint64_t block_data_off = 0;
        uint64_t ckpt_data_off = 0;
        int lease_fd = -1;
        PeerLeaseSlot* lease_base = nullptr;
        std::array<std::atomic<uint64_t>, kPrefixPeerMaxLeases> owned_lease_tokens{};
        int32_t owner_pid = 0;
        uint64_t owner_start_time = 0;
        uint64_t cached_dir_epoch = 0;
        struct CachedCkpt {
            int32_t slot = -1;
            uint64_t gen = 0;
            PrefixHash128 full_key{};
            PrefixHash128 anchor_key{};
            int32_t prefix_len = 0;
            int32_t replay_min_pos = 0;
            uint32_t num_blocks = 0;
            uint32_t ckpt_bytes = 0;
            bool full_40l = false;
        };
        std::unordered_map<uint64_t, std::vector<CachedCkpt>> ckpt_by_h1;

        void close_all() noexcept;
        const PrefixPeerHeader* hdr() const noexcept {
            return reinterpret_cast<const PrefixPeerHeader*>(ro_base);
        }
        const PeerBlockMeta* blk_meta(uint32_t s) const noexcept {
            return reinterpret_cast<const PeerBlockMeta*>(ro_base + block_meta_off) + s;
        }
        const PeerCkptMeta* ckpt_meta(uint32_t s) const noexcept {
            return reinterpret_cast<const PeerCkptMeta*>(ro_base + ckpt_meta_off) + s;
        }
        const uint8_t* blk_data(uint32_t s) const noexcept {
            return ro_base + block_data_off + uint64_t(s) * block_stride;
        }
        const uint8_t* ckpt_data(uint32_t s) const noexcept {
            return ro_base + ckpt_data_off + uint64_t(s) * ckpt_stride;
        }
    };

    bool try_mount_peer(const std::string& shm_name);
    void rebuild_peer_index(PeerMount& pm);

    bool initialized_ = false;
    bool auto_discover_ = true;
    PrefixKvLayout layout_{};
    std::string own_shm_name_;
    std::vector<std::string> explicit_peers_;
    std::vector<std::unique_ptr<PeerMount>> peers_;
    uint64_t last_refresh_ns_ = 0;
    PrefixPeerStats stats_{};
};

// Post-9 L2: Production NVMe L2/L3 Content-Addressed Zero-Conversion mmap Persistence Store.
// - Stores raw V41-FP4 288 B/row (256B cmp + 32B sc) + 68 B/row idx blocks with ZERO CPU format conversion.
// - v2 headers carry version, layout_hash, 128-bit model/topology/weight fingerprint, block key, VL mm_salt,
//   header CRC32, payload CRC32 + 64-bit checksum64.
// - Crash-safe atomic writes (temp + fdatasync + rename), async background writer with clean flush/shutdown,
//   bounded disk capacity with ref-counted LRU eviction, mmap + MADV_WILLNEED parallel reload, and fail-closed
//   degradation on corrupt/truncated/mismatched/unwritable directories.
struct PrefixDiskStats {
    bool enabled = false;
    bool async_writes = false;
    uint64_t disk_used_bytes = 0;
    uint64_t disk_budget_bytes = 0;
    uint64_t disk_blocks = 0;
    uint64_t disk_ckpts = 0;
    uint64_t disk_evictions = 0;
    uint64_t disk_writes = 0;
    uint64_t disk_write_errors = 0;
    uint64_t disk_corrupt_rejects = 0;
    uint64_t disk_fingerprint_mismatches = 0;
    uint64_t disk_async_pending = 0;
    uint64_t disk_async_dropped = 0;
    double last_save_ms = 0.0;
    double last_load_ms = 0.0;
};

class PrefixDiskStore {
public:
    struct Config {
        std::string dir;
        uint64_t max_disk_bytes = 16ull << 30;        // 16 GiB default NVMe budget (0 = unlimited)
        bool async_writes = true;                     // background async persistence thread
        uint32_t io_threads = 4;                      // parallel block write / mmap read threads
        uint64_t max_async_queue_bytes = 512ull << 20;  // 512 MiB host queue backpressure cap
        PrefixHash128 model_fingerprint{};            // overrides layout.model_fingerprint if non-zero
    };

    struct DiskCkptMeta {
        PrefixHash128 anchor_key{};
        PrefixHash128 full_key{};
        PrefixHash128 tail_mm_salt{};
        int prefix_len = 0;
        int replay_min_pos = 0;
        bool full_40l = false;
        bool has_vl_salts = false;
        uint64_t payload_bytes = 0;
        std::vector<int32_t> tokens;
        std::vector<PrefixHash128> block_keys;
        std::vector<PrefixHash128> block_mm_salts;
        std::string file_path;
    };

    struct PendingBlockData {
        PrefixHash128 key{};
        PrefixHash128 mm_salt{};
        std::vector<uint8_t> data;
    };

    PrefixDiskStore();
    ~PrefixDiskStore();
    PrefixDiskStore(const PrefixDiskStore&) = delete;
    PrefixDiskStore& operator=(const PrefixDiskStore&) = delete;

    void init(const std::string& dir, const PrefixKvLayout& layout);
    void init(const Config& cfg, const PrefixKvLayout& layout);
    void flush();
    void shutdown();

    bool enabled() const noexcept;
    bool async_writes() const noexcept { return async_writes_; }
    const std::string& dir() const { return dir_; }
    PrefixHash128 model_fingerprint() const noexcept { return model_fp_; }
    uint64_t max_disk_bytes() const noexcept { return max_disk_bytes_; }
    uint32_t io_threads() const noexcept { return io_threads_; }
    uint64_t async_pending() const noexcept;
    PrefixDiskStats stats() const;

    bool has_block(PrefixHash128 key) const;
    bool has_block_indexed(PrefixHash128 key) const;
    bool has_block_verified(PrefixHash128 key) const;
    bool has_block_verified_or_inflight(PrefixHash128 key) const;
    bool has_ckpt_verified(PrefixHash128 full_key, int prefix_len, bool full_40l) const;
    bool has_ckpt_inflight(PrefixHash128 full_key, int prefix_len, bool full_40l) const;
    bool save_block(PrefixHash128 key, const uint8_t* data, size_t bytes,
                    PrefixHash128 mm_salt = {});
    bool load_block(PrefixHash128 key, uint8_t* dst, size_t expected_bytes,
                    PrefixHash128 expected_mm_salt = {}) const;

    bool save_ckpt(const DiskCkptMeta& meta, const uint8_t* payload, size_t payload_bytes);
    bool persist_ckpt_batch(std::vector<PendingBlockData> blocks, DiskCkptMeta meta,
                            std::vector<uint8_t> ckpt_payload);
    std::vector<DiskCkptMeta> scan_ckpts() const;
    bool load_ckpt_payload(const DiskCkptMeta& meta, uint8_t* dst, size_t expected_bytes) const;
    void record_load_ms(double ms) const noexcept;

private:
    struct Impl;
    std::string block_path(PrefixHash128 key) const;
    std::string ckpt_path(PrefixHash128 full_key, int prefix_len, bool full_40l) const;
    bool write_atomic(const std::string& final_path, const void* hdr, size_t hdr_bytes,
                      const void* mid, size_t mid_bytes,
                      const void* payload, size_t payload_bytes,
                      uint64_t* out_written_bytes = nullptr);
    bool execute_persist_batch_sync(const std::vector<PendingBlockData>& blocks,
                                    const DiskCkptMeta& meta,
                                    const uint8_t* ckpt_payload, size_t ckpt_bytes);
    void sweep_stale_tmp_files() const;
    void bootstrap_index_locked();
    void enforce_budget_locked(const std::string& protected_ckpt_path);

    std::unique_ptr<Impl> impl_;
    std::atomic<bool> enabled_{false};
    bool async_writes_ = false;
    uint32_t io_threads_ = 4;
    uint64_t max_disk_bytes_ = 0;
    uint64_t max_async_queue_bytes_ = 512ull << 20;
    std::string dir_;
    uint64_t layout_hash_ = 0;
    PrefixHash128 model_fp_{};
    std::atomic<uint64_t> tmp_seq_{0};
};

struct PrefixRadixStats {
    uint64_t live_blocks = 0;
    uint64_t live_ckpts = 0;
    uint64_t disk_only_ckpts = 0;
    uint64_t live_block_bytes = 0;
    uint64_t live_ckpt_bytes = 0;
    uint64_t used_bytes = 0;
    uint64_t budget_bytes = 0;
    uint64_t evictions = 0;
    uint64_t disk_hits = 0;
    uint64_t active_leases = 0;
    uint64_t leased_blocks = 0;
    uint64_t active_pins = 0;
    uint64_t running_pins = 0;
    uint64_t idle_pins = 0;
    uint64_t pinned_blocks = 0;
    uint64_t skipped_waiting_unpins = 0;
};

// Rank 0 Content-Hash Radix Prefix Directory with exact real-byte accounting & ancestor-pinned LRU eviction.
class PrefixRadixDir {
public:
    struct EvictedSlot {
        bool is_ckpt = false;
        int32_t slot = -1;
    };

    struct MatchResult {
        bool found = false;
        uint64_t ckpt_id = 0;
        int prefix_len = 0;
        int replay_min_pos = 0;
        bool full_40l = false;
        bool from_disk = false;
        int32_t ckpt_slot = -1;
        uint64_t ckpt_bytes = 0;
        std::vector<int32_t> block_slots;
        std::vector<EvictedSlot> evicted_slots;
    };

    struct SavePlan {
        bool should_save = false;
        uint64_t ckpt_id = 0;
        int prefix_len = 0;
        int replay_min_pos = 0;
        bool full_40l = false;
        int first_new_block = 0;
        int num_new_blocks = 0;
        int32_t ckpt_slot = -1;
        uint64_t ckpt_bytes = 0;
        std::vector<int32_t> new_block_slots;
        std::vector<EvictedSlot> evicted_slots;

        // Internal commit metadata
        uint32_t existing_tip_node = 0;
        bool existing_tip_pinned = false;
        PrefixHash128 existing_tip_key{};
        std::vector<PrefixHash128> new_block_keys;
        std::vector<PrefixHash128> new_block_mm_salts;
        PrefixHash128 full_key{};
        PrefixHash128 tail_mm_salt{};
        bool has_vl_spans = false;
        int tail_len = 0;
        bool overwrite_disk_ckpt = false;
        uint64_t existing_disk_ckpt_id = 0;
    };

    void init(const PrefixKvLayout& layout, uint64_t budget_bytes,
              uint32_t max_blocks, uint32_t max_ckpts,
              PrefixShmPool* pool, PrefixDiskStore* disk = nullptr);

    bool enabled() const { return budget_bytes_ > 0; }
    uint64_t budget_bytes() const { return budget_bytes_; }
    const PrefixKvLayout& layout() const { return layout_; }

    // Read-only best prefix match length for admission sorting (does not mutate LRU or load from disk).
    int probe_best_len(const std::vector<int32_t>& prompt, int replay_tail,
                       const std::vector<VlPrefixSpan>* vl_spans = nullptr) const;

    // Lookup longest valid prefix match; lazily materializes from L3 disk into shm pool if needed.
    MatchResult find_best(const std::vector<int32_t>& prompt, int replay_tail,
                          const std::vector<VlPrefixSpan>* vl_spans = nullptr);

    // Prepare incremental save of prefix [0..P): reuses all existing Radix blocks, allocates ONLY new blocks + ckpt.
    SavePlan prepare_save(const int32_t* prompt, int P, int rmin, bool full_40l,
                          const std::vector<VlPrefixSpan>* vl_spans = nullptr);
    [[nodiscard]] bool capture_save_chain(const SavePlan& plan, std::vector<int32_t>& out_slots,
                            std::vector<PrefixHash128>& out_keys,
                            std::vector<PrefixHash128>& out_salts) const;
    void commit_save(const SavePlan& plan, const int32_t* prompt,
                     const std::vector<CanonKeyEntry>* canon_bindings = nullptr);
    void commit_save_precomputed(const SavePlan& plan, const int32_t* prompt,
                                 const std::vector<uint64_t>* precomputed_block_checksums,
                                 bool has_precomputed_ckpt_checksum, uint64_t precomputed_ckpt_checksum,
                                 const std::vector<int32_t>* expected_chain_slots,
                                 bool disk_already_handled, bool disk_persisted_sync,
                                 const std::vector<CanonKeyEntry>* canon_bindings = nullptr);
    void abort_save(const SavePlan& plan);

    // Attach a pre-captured 21L interior checkpoint onto ALREADY-RESIDENT Radix blocks [0..P/256-1].
    bool attach_interior_ckpt(const int32_t* prompt, int P, int rmin,
                              const uint8_t* ckpt_blob, size_t ckpt_bytes,
                              std::vector<EvictedSlot>* out_evicted = nullptr,
                              const std::vector<VlPrefixSpan>* vl_spans = nullptr);

    // Check if an exact checkpoint (P, full_40l) is already resident in RAM/shm.
    bool has_resident_ckpt(const int32_t* prompt, int P, bool full_40l,
                           const std::vector<VlPrefixSpan>* vl_spans = nullptr) const;

    // Phase 4A Wave 3 (4e): Rank-0 Block Lease pinning so non-pinned /dev/shm blocks read by active slots
    // are NEVER evicted or FALLOC_FL_PUNCH_HOLE'd until worker detach ack returns to Rank 0.
    uint64_t acquire_lease_for_ckpt(uint64_t ckpt_id);
    void release_lease(uint64_t lease_id, std::vector<EvictedSlot>* out_evicted = nullptr);
    bool is_block_slot_leased(int32_t block_slot) const;

    // Phase 6 W3.4 (Clean-Room H5): Thinking Multi-Turn Agent KV Deadlock Prevention Triad:
    //   1. continues_pin: verifies strict continuation or TAIL_SLACK_BLOCKS (<think>-stripped boundary slack)
    //      before inheriting a pin, avoiding duplicate/orphaned pins or short-system-prompt hijack;
    //   2. kTailSlackBlocks: 1 Radix block (256 tokens) tail-block slack for <think>-stripped boundary shifts;
    //   3. Owner-Only Pin + unpin_idle_for_waiting (skipped_waiting active unpin): only owning session/request
    //      may renew/inherit/release a pin, and non-running pins are proactively unpinned LRU under pressure.
    static constexpr int kTailSlackBlocks = 1;
    uint64_t acquire_pin(uint64_t owner_id, uint64_t ckpt_id, bool is_running = true);
    bool continues_pin(uint64_t pin_id, uint64_t ckpt_id, int tail_slack_blocks = kTailSlackBlocks) const;
    uint64_t inherit_pin(uint64_t owner_id, uint64_t prev_pin_id, uint64_t new_ckpt_id,
                         bool is_running = true, int tail_slack_blocks = kTailSlackBlocks,
                         std::vector<EvictedSlot>* out_evicted = nullptr);
    bool set_pin_running(uint64_t owner_id, uint64_t pin_id, bool is_running);
    [[nodiscard]] bool release_pin(uint64_t owner_id, uint64_t pin_id, std::vector<EvictedSlot>* out_evicted = nullptr);
    size_t unpin_idle_for_waiting(size_t max_unpin = 0, std::vector<EvictedSlot>* out_evicted = nullptr);
    bool has_pin(uint64_t pin_id) const;

    PrefixRadixStats stats() const;

    // Lock-free, zero-allocation hot-path-safe /v1/radix_digest export (reads atomic per-slot seqlock table).
    uint64_t digest_epoch() const noexcept { return digest_epoch_.load(std::memory_order_acquire); }
    uint64_t canon_digest_epoch() const noexcept { return canon_digest_epoch_.load(std::memory_order_acquire); }
    void export_radix_digest(std::string_view sanitized_tenant, RadixDigestSnapshot& out,
                             size_t max_hashes = kRadixDigestMaxPrefixHashes,
                             bool include_bloom = true,
                             size_t bloom_min_bits = kRadixBloomDefaultMinBits,
                             uint32_t bloom_hashes = kRadixBloomDefaultHashes) const;
    void export_radix_digest_canon(std::string_view sanitized_tenant, RadixDigestSnapshot& out,
                                   size_t max_hashes = kRadixDigestMaxPrefixHashes,
                                   bool include_bloom = true,
                                   size_t bloom_min_bits = kRadixBloomDefaultMinBits,
                                   uint32_t bloom_hashes = kRadixBloomDefaultHashes) const;

    // Greedy LCP clustering order for pending admissions (keeps shared prefixes consecutive to maximize warm hits).
    static std::vector<size_t> lcp_cluster_order(const std::vector<const std::vector<int32_t>*>& prompts,
                                                 const std::vector<int>& hit_lens);

private:
    struct BlockNode {
        bool alive = false;
        uint32_t id = 0;
        uint32_t parent_id = 0;
        int depth_blocks = 0;  // 1-based block count (node represents depth_blocks * 256 tokens)
        PrefixHash128 key{};
        PrefixHash128 mm_salt{};  // Phase 9A: 128-bit SHA-256 salt over overlapping VL spans ({0,0} for pure text)
        int32_t block_slot = -1;  // -1 if disk-only (not currently in RAM/shm)
        bool on_disk = false;
        uint32_t ref_count = 0;   // #live child blocks + #live checkpoints + temporary pins
        uint32_t ram_ref_count = 0;  // #RAM-resident child blocks + #RAM-resident checkpoints + temporary RAM pins
        uint32_t lease_cnt = 0;   // Phase 4A Wave 3 (4e): active zero-copy HostKvOffloadStore readers
        uint32_t pin_cnt = 0;     // Phase 6 W3.4 (H5): owner-only soft session pins (unpinnable when idle)
        std::array<int32_t, PrefixKvLayout::kBlockTokens> tokens{};
        std::vector<uint64_t> ckpt_ids;
    };

    struct CkptEntry {
        bool alive = false;
        uint64_t id = 0;
        uint32_t anchor_node = 0;
        PrefixHash128 full_key{};
        PrefixHash128 tail_mm_salt{};  // Phase 9A: salt for unaligned tail tokens [base_len..prefix_len)
        int prefix_len = 0;
        int tail_len = 0;
        int replay_min_pos = 0;
        bool full_40l = false;
        int32_t ckpt_slot = -1;  // -1 if disk-only
        bool on_disk = false;
        uint64_t real_bytes = 0;
        uint64_t last_use = 0;
        std::vector<int32_t> tail_tokens;
        std::string disk_file_path;
    };

    struct ChildLookupKey {
        uint32_t parent_id = 0;
        uint64_t h1 = 0;
        uint64_t h2 = 0;
        bool operator==(const ChildLookupKey& o) const noexcept {
            return parent_id == o.parent_id && h1 == o.h1 && h2 == o.h2;
        }
    };
    struct ChildLookupHash {
        size_t operator()(const ChildLookupKey& k) const noexcept {
            uint64_t x = k.h1 ^ (k.h2 * 0x9e3779b97f4a7c15ull) ^ (uint64_t(k.parent_id) << 32);
            x ^= (x >> 33);
            x *= 0xff51afd7ed558ccdull;
            x ^= (x >> 33);
            return size_t(x);
        }
    };

    uint32_t find_child(uint32_t parent_id, PrefixHash128 key, const int32_t* block_toks,
                        PrefixHash128 mm_salt = {}) const;
    uint32_t alloc_block_node();
    void free_block_node_if_unused(uint32_t node_id, std::vector<EvictedSlot>* out_evicted);
    void release_ram_chain_if_unused(uint32_t node_id, std::vector<EvictedSlot>* out_evicted);
    void pin_ram_chain(uint32_t tip_node, int delta);
    [[nodiscard]] bool evict_one_lru(std::vector<EvictedSlot>* out_evicted, uint64_t protected_ckpt_id = 0);
    bool ensure_capacity(uint64_t need_bytes, uint32_t need_block_slots, uint32_t need_ckpt_slots,
                         std::vector<EvictedSlot>* out_evicted, uint64_t protected_ckpt_id = 0);
    bool materialize_ckpt_from_disk(CkptEntry& ckpt, const std::vector<int32_t>& prompt,
                                    std::vector<EvictedSlot>* out_evicted, bool& out_corrupt);
    void remove_ckpt_completely(uint64_t ckpt_id, std::vector<EvictedSlot>* out_evicted);
    void bootstrap_from_disk();

    PrefixKvLayout layout_{};
    uint64_t budget_bytes_ = 0;
    uint32_t max_blocks_ = 0;
    uint32_t max_ckpts_ = 0;
    uint64_t live_block_bytes_ = 0;
    uint64_t live_ckpt_bytes_ = 0;
    uint64_t live_blocks_ = 0;
    uint64_t live_ckpts_ = 0;
    uint64_t disk_only_ckpts_ = 0;
    uint64_t evictions_ = 0;
    uint64_t disk_hits_ = 0;
    uint64_t next_ckpt_id_ = 1;
    uint64_t next_lease_id_ = 1;
    uint64_t leased_blocks_ = 0;
    uint64_t next_pin_id_ = 1;
    uint64_t pinned_blocks_ = 0;
    uint64_t skipped_waiting_unpins_ = 0;
    uint64_t use_tick_ = 0;

    struct SessionPin {
        uint64_t pin_id = 0;
        uint64_t owner_id = 0;
        uint32_t anchor_node = 0;
        int prefix_len = 0;
        uint64_t last_use_tick = 0;
        bool is_running = false;
    };
    bool is_ancestor_node(uint32_t anc, uint32_t desc) const;
    bool continues_anchor(uint32_t pinned_anchor, uint32_t matched_anchor, int tail_slack_blocks) const;
    void add_pin_chain(uint32_t anchor);
    void remove_pin_chain(uint32_t anchor, std::vector<EvictedSlot>* out_evicted);

    PrefixShmPool* pool_ = nullptr;
    PrefixDiskStore* disk_ = nullptr;

    std::vector<BlockNode> nodes_;  // node 0 is synthetic root
    std::vector<uint32_t> free_node_ids_;
    std::unordered_map<ChildLookupKey, std::vector<uint32_t>, ChildLookupHash> child_map_;
    std::unordered_map<uint64_t, CkptEntry> ckpts_;
    std::unordered_map<uint64_t, uint32_t> leases_;  // lease_id -> anchor_node id
    std::unordered_map<uint64_t, SessionPin> pins_;  // pin_id -> H5 owner-only session pin

    std::vector<int32_t> free_block_slots_;
    std::vector<int32_t> free_ckpt_slots_;

    // Lock-free per-slot digest mirror allocated once in init() (zero locks, zero heap alloc on mutation).
    // gen % 4: 0 = empty, 1 = publishing, 2 = live, 3 = clearing. All fields atomic for TSan compliance.
    struct alignas(32) LiveBlockDigestSlot {
        std::atomic<uint64_t> gen{0};
        std::atomic<uint64_t> h1{0};
        std::atomic<uint64_t> h2{0};
        std::atomic<uint64_t> tick{0};
    };
    static_assert(sizeof(LiveBlockDigestSlot) == 32, "LiveBlockDigestSlot must be 32B");

    void publish_digest_slot(uint32_t slot, PrefixHash128 key, uint64_t tick) noexcept;
    void unpublish_digest_slot(uint32_t slot) noexcept;
    void publish_canon_key_on_slot(uint32_t block_slot, PrefixHash128 key, uint64_t tick) noexcept;
    void unpublish_canon_slots(uint32_t block_slot) noexcept;
    void attach_canon_bindings_to_chain(uint32_t tip_node, int n_blocks,
                                        const std::vector<CanonKeyEntry>& bindings) noexcept;

    std::unique_ptr<LiveBlockDigestSlot[]> digest_slots_;
    std::unique_ptr<LiveBlockDigestSlot[]> canon_slots_;  // flat [max_blocks * kMaxCanonKeysPerSlot] reverse-mapped mirror
    uint32_t digest_slots_cap_ = 0;
    std::atomic<uint32_t> digest_high_water_slot_{0};
    std::atomic<uint32_t> canon_high_water_block_{0};
    std::atomic<uint64_t> digest_epoch_{0};
    std::atomic<uint64_t> canon_digest_epoch_{0};
    bool digest_initialized_once_ = false;
};

}  // namespace g2m
