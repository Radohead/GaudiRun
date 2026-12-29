// g2m binary weight packs (.g2w, magic G2MW0001 / G2EW0001): 256-byte aligned tensor arena uploaded via double-buffered DMA.
#pragma once

#ifdef G2M_CPU_ONLY
#include "g2m/dtype.hpp"
#else
#include "g2m/runtime.hpp"
#endif

#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

namespace g2m {

struct WeightEntry {
    std::string name;
    DType dtype = DType::BF16;
    std::vector<uint64_t> shape;
    uint64_t offset = 0;         // HBM offset inside arena_ (when uploaded) or file offset before upload
    uint64_t bytes = 0;
    uint64_t file_offset_a = 0;  // original offset in path_ (data_start_ + file_offset_a)
    uint64_t bytes_a = 0;
    uint64_t file_offset_b = 0;  // original offset in path_b_ (for dual-shard EP8->EP4 merge)
    uint64_t bytes_b = 0;
    bool in_hbm = false;
};

struct TensorSliceSpec {
    int axis = 0;            // 0 = outermost dim; 1 = dim 1 (2D col slice); -1 = innermost dim (last axis)
    uint64_t offset = 0;     // element offset along target axis
    uint64_t count = 0;      // slice length along target axis
    uint64_t pad_align = 1;  // optional zero-pad alignment on sliced dimension
};

struct UploadStats {
    double seconds = 0;
    double gib = 0;
    double gib_per_s() const { return seconds > 0 ? gib / seconds : 0; }
};

class WeightPack {
public:
    explicit WeightPack(std::string path);
    // Virtual merged pack concatenating two EP8 rank shards (r{2r} + r{2r+1}) along outermost dim 0 (zero extra /dev/shm!).
    WeightPack(std::string path_a, std::string path_b);
    ~WeightPack();
    WeightPack(const WeightPack&) = delete;
    WeightPack& operator=(const WeightPack&) = delete;

    const std::string& path() const { return path_; }
    const std::string& header_json() const { return header_; }
    const std::string& pack_format() const { return format_; }
    uint64_t data_bytes() const { return data_bytes_; }
    const std::map<std::string, WeightEntry>& entries() const { return entries_; }

    bool has(const std::string& name) const { return entries_.count(name) != 0; }
    bool is_in_hbm(const std::string& name) const {
        const auto it = entries_.find(name);
        return it != entries_.end() && it->second.in_hbm;
    }
    const WeightEntry& at(const std::string& name) const;
    void check(const std::string& name, DType dtype, const std::vector<uint64_t>& shape) const;

#ifndef G2M_CPU_ONLY
    // Stream entire data region into one HBM arena with overlapped multi-threaded pread + double-buffered H2D DMA.
    UploadStats upload(const Device& device, const Stream& stream, uint64_t chunk_bytes = 256ull << 20);
    // Stream only tensors passing keep_fn(name) tightly into one HBM arena; excluded tensors remain readable via read_into().
    // When group_expert_layers is true, lays out routed MoE layer tensors contiguously across layers for 3D TPC indexing.
    // An optional sort_key_fn overrides the default layer-MoE grouping key.
    UploadStats upload_filtered(const Device& device,
                                const Stream& stream,
                                const std::function<bool(const std::string&)>& keep_fn,
                                uint64_t chunk_bytes = 256ull << 20,
                                bool group_expert_layers = false,
                                const std::function<std::pair<int, int>(const std::string&)>& sort_key_fn = nullptr);
    const DeviceBuffer& arena() const;
    uint64_t arena_bytes() const noexcept { return arena_ ? arena_->size() : 0ull; }
    uint64_t addr(const std::string& name) const;
#endif

    // Host-side read of one tensor (e.g. for embed/unit tests without HBM download).
    std::vector<uint8_t> read(const std::string& name) const;
    // Fast multi-threaded read of one tensor directly into a pre-allocated host buffer (for streaming H2D conversion).
    void read_into(const std::string& name, void* dst) const;
    // Fast multi-threaded read of contiguous axis-0 rows [row_start, row_start + row_count) from the original
    // unsliced tensor in path_ (safe even after set_tensor_row_slice was applied to the same tensor).
    void read_raw_rows(const std::string& name, uint64_t row_start, uint64_t row_count, void* dst) const;

    // Static EP4/EP8 expert permutation / DeepInfer EPLB (+R redundant experts) across all 8 EP8 shards:
    // local expert `le` (0..e_loc-1) on `rank` (0..world_size-1) loads original expert
    // `orig_e = perm_by_layer[layer][rank * e_loc + le]` from EP8 shard `orig_e / 48`.
    // When e_loc > 384/world_size, resizes all 40 layers' .moe.{w13,w2}.{w,s} shapes & bytes in-place.
    void set_ep4_permutation(int rank,
                             std::vector<std::string> ep8_paths,
                             std::vector<std::vector<int>> perm_by_layer,
                             int e_loc = 96,
                             int world_size = 4);
    bool has_ep4_permutation() const { return ep4_permuted_; }
    int ep4_e_loc() const { return ep4_e_loc_; }

    // Phase 8 W3: Full TP-MoE (TP8 or TP4) read-only slice across all 8 EP8 shards (zero /dev/shm modification!).
    // Loads rank `tp_rank`'s contiguous 1/tp_world slice of all 384 routed experts for l0..l39.moe.{w13,w2}.{w,s};
    // mtp*.moe.* stay untouched on the original EP pack.
    void set_tp_moe_slice(int tp_rank,
                          int tp_world,
                          std::vector<std::string> ep8_paths,
                          bool pad_w13_256);
    bool has_tp_moe_slice() const { return tp_moe_sliced_; }
    int tp_moe_world() const { return tp_moe_world_; }
    bool tp_moe_pad_w13_256() const { return tp_moe_pad_w13_256_; }

    // Wave 4A Blade 3d: 3L Draft TP-MME MTP MoE read-only slice across all 8 EP8 shards (0 B extra HBM!).
    // Slices mtp0..2.moe.{w13,w2}.{w,s} along intermediate_dim across tp_world (4 or 8) without disturbing
    // l0..l39 EP permutation or TP-MoE state.
    void set_mtp_tp_moe_slice(int tp_rank,
                              int tp_world,
                              std::vector<std::string> ep8_paths,
                              bool pad_w13_256 = false);
    bool has_mtp_tp_moe_slice() const { return mtp_tp_moe_sliced_; }
    int mtp_tp_moe_world() const { return mtp_tp_moe_world_; }
    bool mtp_tp_moe_pad_w13_256() const { return mtp_tp_moe_pad_w13_256_; }

    // Row-slice a tensor entry before upload_filtered/read (axis 0 contiguous slice).
    void set_tensor_row_slice(const std::string& name, uint64_t row_start, uint64_t row_count);
    // Generic online tensor slicing along axis 0 (contiguous), axis 1 (2D col), or -1 (innermost dim, incl. 3D [E,K,N]).
    void set_tensor_slice(const std::string& name, const TensorSliceSpec& spec);
    bool has_tensor_slice(const std::string& name) const { return tensor_slices_.count(name) != 0; }

private:
    struct ShardMeta {
        std::string path;
        uint64_t data_start = 0;
        std::map<std::string, WeightEntry> entries;
    };
    std::string path_, path_b_, header_, format_;
    bool merged_ = false;
    bool ep4_permuted_ = false;
    int ep4_rank_ = 0;
    int ep4_e_loc_ = 96;
    uint64_t ep_num_shards_ = 0;
    uint64_t ep_experts_per_shard_ = 0;
    uint64_t ep_total_experts_ = 0;
    bool tp_moe_sliced_ = false;
    int tp_moe_rank_ = 0;
    int tp_moe_world_ = 1;
    bool tp_moe_pad_w13_256_ = false;
    std::vector<ShardMeta> ep8_shards_;
    bool mtp_tp_moe_sliced_ = false;
    int mtp_tp_moe_rank_ = 0;
    int mtp_tp_moe_world_ = 1;
    bool mtp_tp_moe_pad_w13_256_ = false;
    uint64_t mtp_ep_num_shards_ = 0;
    uint64_t mtp_ep_experts_per_shard_ = 0;
    uint64_t mtp_ep_total_experts_ = 0;
    std::vector<ShardMeta> mtp_ep8_shards_;
    std::unordered_set<std::string> mtp_sliced_names_;
    std::vector<std::vector<int>> ep4_perm_;
    std::map<std::string, TensorSliceSpec> tensor_slices_;
    std::map<std::string, std::vector<uint64_t>> orig_shapes_;
    struct OrigRowMeta {
        uint64_t file_offset_a = 0;
        uint64_t total_rows = 0;
        uint64_t row_bytes = 0;
    };
    std::map<std::string, OrigRowMeta> orig_row_meta_;
    uint64_t data_start_ = 0;
    uint64_t data_start_b_ = 0;
    uint64_t data_bytes_ = 0;
    std::map<std::string, WeightEntry> entries_;
#ifndef G2M_CPU_ONLY
    std::unique_ptr<DeviceBuffer> arena_;
#endif
};

}  // namespace g2m
