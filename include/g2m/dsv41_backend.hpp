// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "g2m/dsv41_engine.hpp"
#include "g2m/model_backend.hpp"
#include "g2m/prefix_radix_cache.hpp"
#include "g2m/vision_client.hpp"

#include <cstddef>
#include <cstdint>

namespace g2m {

// Concrete zero-overhead ICD-V2-4 5-primitive ModelBackend adapter over Dsv41Engine.
// Keeps Dsv41Engine's hot QMAN execution path completely devirtualized while exposing the
// standard ModelBackend contract to serving/control-plane layers.
class Dsv41ModelBackend : public ModelBackend {
public:
    explicit Dsv41ModelBackend(Dsv41Engine& engine,
                               int rank = 0,
                               int world_size = 1,
                               int max_slots_per_rank = 1,
                               int vocab_size = 129280,
                               PrefixShmPool* prefix_pool = nullptr,
                               VisionSidecarClient* vision_client = nullptr);

    // Primitive 5: Lifecycle & budget.
    const ModelCapabilities& capabilities() const noexcept override { return caps_; }
    const char* comm_backend_name() const noexcept override { return engine_.comm_backend_name(); }
    HbmBudgetSnapshot hbm_budget_snapshot() const override;
    size_t slot_position(int slot) const noexcept override;
    bool can_admit_slot_tokens(size_t est_tokens) const noexcept override;
    void release_slot(int slot) override;
    void shutdown() override;

    // Primitive 1: Prefill chunk.
    void prefill_chunk(const PrefillChunkRequest& req, PrefillChunkResult& out) override;

    // Primitive 2: Single-slot decode (default decode_batch loops decode_step).
    DecodeStepResult decode_step(const DecodeStepRequest& req) override;
    int spec_depth() const noexcept override;

    // Primitive 2b (ICD-V2-4, W7-Hybrid): Fused heterogeneous decode + prefill step.
    bool supports_hybrid_step() const noexcept override;
    void hybrid_step(const HybridBatchDesc& desc, HybridBatchResult& out) override;

    // Primitive 3: Unified prefix cache hook.
    void prefix_capture_restore(const PrefixTransferRequest& req, PrefixTransferResult& out) override;

    // Primitive 4: Optional vision sidecar delegation.
    bool encode_vision(const VisionEncodeRequest& req, VisionEncodeResult& out) override;

    Dsv41Engine& engine() noexcept { return engine_; }
    const Dsv41Engine& engine() const noexcept { return engine_; }

private:
    Dsv41Engine& engine_;
    int rank_ = 0;
    PrefixShmPool* prefix_pool_ = nullptr;
    VisionSidecarClient* vision_client_ = nullptr;
    ModelCapabilities caps_{};
};

}  // namespace g2m
