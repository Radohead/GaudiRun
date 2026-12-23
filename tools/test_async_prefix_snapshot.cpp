// L0 Pure-CPU Multi-Threaded Stress, Abort & Zero-Leak Unit Tests for 4C-Serve Item 4
// (Non-Blocking / Async </think> & post_decode Prefix KV Snapshots).
#include "g2m/prefix_radix_cache.hpp"
#include "g2m/serving_async_snapshot.hpp"
#include "g2m/serving_frontend.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace g2m;

namespace {

#define REQUIRE(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s:%d: REQUIRE(%s) failed\n", __FILE__, __LINE__, #cond); \
        std::fflush(stderr); \
        std::exit(1); \
    } \
} while (0)

std::vector<int32_t> make_tokens(int n, int32_t salt = 0) {
    std::vector<int32_t> out(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) out[size_t(i)] = 1000 + i + salt;
    return out;
}

void fill_plan_payload(PrefixShmPool& pool, const PrefixKvLayout& layout,
                       const PrefixRadixDir::SavePlan& plan, uint8_t tag) {
    for (int k = 0; k < plan.num_new_blocks; ++k) {
        uint8_t* bp = pool.block_ptr(uint32_t(plan.new_block_slots[size_t(k)]));
        std::memset(bp, int(uint8_t(tag + k)), size_t(layout.block_bytes));
    }
    if (plan.ckpt_slot >= 0) {
        uint8_t* cp = pool.ckpt_ptr(uint32_t(plan.ckpt_slot));
        std::memset(cp, int(uint8_t(tag ^ 0x5Au)), size_t(plan.ckpt_bytes));
    }
}

void test_snapshot_deferral_policy() {
    PrefixSnapshotPolicy pol;
    // Default Auto: capture </think> on solo C=1, skip/defer under >=2 concurrent decode streams!
    REQUIRE(pol.async_finalize == true);
    REQUIRE(pol.think_mode == ThinkSnapshotMode::Auto);
    REQUIRE(pol.post_decode_enabled == true);
    REQUIRE(pol.should_capture_think_snapshot(1) == true);
    REQUIRE(pol.should_capture_think_snapshot(2) == false);
    REQUIRE(pol.should_capture_think_snapshot(4) == false);
    REQUIRE(pol.should_capture_think_snapshot(8) == false);

    // swa_wrap in multi-stream: skips tiny prompts (<4096) under >=2 streams, saves long prompts (>=4096)!
    REQUIRE(pol.should_capture_swa_wrap_snapshot(1, 512) == true);
    REQUIRE(pol.should_capture_swa_wrap_snapshot(4, 1024) == false);
    REQUIRE(pol.should_capture_swa_wrap_snapshot(4, 4096) == true);

    // Always mode captures </think> at all concurrencies; Off mode never captures </think>
    ThinkSnapshotMode m = ThinkSnapshotMode::Auto;
    REQUIRE(PrefixSnapshotPolicy::parse_think_mode("always", m) && m == ThinkSnapshotMode::Always);
    pol.think_mode = m;
    REQUIRE(pol.should_capture_think_snapshot(8) == true);
    REQUIRE(PrefixSnapshotPolicy::parse_think_mode("off", m) && m == ThinkSnapshotMode::Off);
    pol.think_mode = m;
    REQUIRE(pol.should_capture_think_snapshot(1) == false);
    REQUIRE(!PrefixSnapshotPolicy::parse_think_mode("invalid", m));
    std::printf("[PASS] test_snapshot_deferral_policy\n");
}

void test_async_commit_bit_exact_peer_checksum_and_disk() {
    const std::string shm_name = "/g2m_test_async_snap_" + std::to_string(::getpid());
    const std::string tmp_disk = "/tmp/g2m_test_async_snap_disk_" + std::to_string(::getpid());
    std::filesystem::remove_all(tmp_disk);

    PrefixKvLayout layout = PrefixKvLayout::make(true, true, false, true, true);
    uint64_t eff_b = 0;
    auto pcfg = PrefixShmPool::plan_pool(layout, 64ull << 20, /*shm_share=*/true, shm_name, eff_b);
    PrefixShmPool pool;
    pool.create_owner(pcfg);

    PrefixDiskStore disk;
    PrefixDiskStore::Config dcfg;
    dcfg.dir = tmp_disk;
    dcfg.max_disk_bytes = 64ull << 20;
    dcfg.async_writes = true;
    dcfg.io_threads = 2;
    disk.init(dcfg, layout);

    PrefixRadixDir dir;
    dir.init(layout, eff_b, pcfg.max_blocks, pcfg.max_ckpts, &pool, &disk);

    AsyncPrefixSnapshotWorker worker;
    worker.start(layout, &pool, &disk);

    // Submit 2 overlapping prefixes back-to-back BEFORE draining so the 2nd job exercises block-slot dedup!
    auto tok1 = std::make_shared<std::vector<int32_t>>(make_tokens(768));
    auto tok2 = std::make_shared<std::vector<int32_t>>(make_tokens(1024));
    // tok1 is an exact 768-token prefix of tok2!

    auto submit_one = [&](uint64_t req_id, const std::shared_ptr<std::vector<int32_t>>& toks, uint8_t tag) {
        auto plan = dir.prepare_save(toks->data(), int(toks->size()), /*rmin=*/0, /*full_40l=*/true, nullptr);
        REQUIRE(plan.should_save);
        fill_plan_payload(pool, layout, plan, tag);
        AsyncSnapshotJob job;
        job.req_id = req_id;
        job.is_post_decode = true;
        job.compute_lookup_hash = true;
        job.plan = std::move(plan);
        job.tokens = toks;
        job.full_chain_complete = dir.capture_save_chain(
            job.plan, job.full_chain_block_slots, job.full_chain_block_keys, job.full_chain_block_salts);
        job.est_memory_bytes = toks->size() * sizeof(int32_t) + job.plan.ckpt_bytes;
        REQUIRE(worker.try_submit(std::move(job)));
    };

    submit_one(101, tok1, 0x11);
    submit_one(102, tok2, 0x22);

    // Drain & commit all completed jobs on scheduler thread
    auto done_jobs = worker.drain_and_stop(/*abort_unstarted=*/false);
    REQUIRE(done_jobs.size() == 2);
    for (auto& j : done_jobs) {
        REQUIRE(!j.abort_only);
        REQUIRE(j.has_precomputed_checksums);
        REQUIRE(j.has_lookup_hash);
        dir.commit_save_precomputed(j.plan, j.tokens->data(),
                                    &j.new_block_checksums, j.has_precomputed_checksums, j.ckpt_checksum,
                                    &j.full_chain_block_slots,
                                    /*disk_already_handled=*/true, j.disk_persisted_sync);
        worker.record_committed();
    }

    // Verify BOTH checkpoints are hit via find_best() AND their Peer-RO checksums match raw /dev/shm bytes 100%!
    for (int qlen : {769, 1025}) {
        auto q = make_tokens(qlen);
        auto hit = dir.find_best(q, /*replay_tail=*/256, nullptr);
        REQUIRE(hit.found);
        REQUIRE(hit.prefix_len == qlen - 1);
        REQUIRE(hit.ckpt_slot >= 0);
        const PeerCkptMeta* cm = pool.ckpt_meta_ptr(uint32_t(hit.ckpt_slot));
        REQUIRE(cm != nullptr);
        const uint64_t g = cm->gen.load(std::memory_order_acquire);
        REQUIRE(g >= 2ull && (g & 1ull) == 0ull);
        const uint32_t bs_off = (cm->ckpt_bytes + 3u) & ~3u;
        const size_t total_len = size_t(bs_off) + size_t(cm->num_blocks) * sizeof(uint32_t);
        const uint64_t expect_csum = PrefixHash128::checksum64(pool.ckpt_ptr_const(uint32_t(hit.ckpt_slot)), total_len);
        REQUIRE(cm->payload_checksum == expect_csum);
        // Verify every block's PeerBlockMeta checksum matches raw block bytes!
        for (int32_t bslot : hit.block_slots) {
            const PeerBlockMeta* bm = pool.block_meta_ptr(uint32_t(bslot));
            REQUIRE(bm != nullptr);
            const uint64_t bg = bm->gen.load(std::memory_order_acquire);
            REQUIRE(bg >= 2ull && (bg & 1ull) == 0ull);
            const uint64_t expect_b = PrefixHash128::checksum64(pool.block_ptr_const(uint32_t(bslot)), size_t(layout.block_bytes));
            REQUIRE(bm->payload_checksum == expect_b);
        }
    }

    // Flush NVMe L2 disk store and verify persisted ckpts exist!
    disk.flush();
    const auto dstats = disk.stats();
    REQUIRE(dstats.disk_writes >= 2);
    REQUIRE(dstats.disk_write_errors == 0);

    disk.shutdown();
    pool.detach();
    std::filesystem::remove_all(tmp_disk);
    std::printf("[PASS] test_async_commit_bit_exact_peer_checksum_and_disk (overlapping dedup + Peer-RO csum + NVMe L2)\n");
}

void test_stress_abort_backpressure_and_zero_shm_leaks() {
    const std::string shm_name = "/g2m_test_async_stress_" + std::to_string(::getpid());
    PrefixKvLayout layout = PrefixKvLayout::make(true, true, false, true, true);
    uint64_t eff_b = 0;
    // Small pool (32 MiB) so LRU eviction + slot reuse + backpressure are heavily stressed!
    auto pcfg = PrefixShmPool::plan_pool(layout, 32ull << 20, /*shm_share=*/true, shm_name, eff_b);
    PrefixShmPool pool;
    pool.create_owner(pcfg);

    PrefixRadixDir dir;
    dir.init(layout, eff_b, pcfg.max_blocks, pcfg.max_ckpts, &pool, nullptr);

    AsyncPrefixSnapshotWorker worker;
    AsyncPrefixSnapshotWorker::Config wcfg;
    wcfg.max_pending_jobs = 8;
    wcfg.max_pending_bytes = 24ull << 20;  // Strict 24 MiB bounded host queue cap
    worker.start(layout, &pool, nullptr, wcfg);

    std::mt19937_64 rng(20261222ull);
    uint64_t leases_acquired = 0;
    uint64_t leases_released = 0;
    uint64_t sync_aborts = 0;
    uint64_t async_commits = 0;
    uint64_t async_aborts = 0;
    std::vector<uint64_t> active_leases;

    auto drain_ready = [&]() {
        auto done = worker.poll_completed();
        for (auto& j : done) {
            if (j.abort_only) {
                dir.abort_save(j.plan);
                worker.record_aborted();
                ++async_aborts;
            } else {
                dir.commit_save_precomputed(j.plan, j.tokens->data(),
                                            &j.new_block_checksums, j.has_precomputed_checksums, j.ckpt_checksum,
                                            &j.full_chain_block_slots,
                                            /*disk_already_handled=*/true, j.disk_persisted_sync);
                worker.record_committed();
                ++async_commits;
            }
        }
    };

    for (int iter = 0; iter < 120; ++iter) {
        drain_ready();
        const int plen = 512 + int(rng() % 3) * 256;  // 512 / 768 / 1024
        const int32_t salt = int32_t((iter % 24) * 10000);
        auto toks = std::make_shared<std::vector<int32_t>>(make_tokens(plen, salt));
        auto plan = dir.prepare_save(toks->data(), plen, /*rmin=*/0, /*full_40l=*/true, nullptr);
        if (plan.should_save) {
            fill_plan_payload(pool, layout, plan, uint8_t(iter & 0xFF));
            AsyncSnapshotJob job;
            job.req_id = uint64_t(iter + 1);
            job.is_post_decode = (iter % 2 == 0);
            job.is_think_save = !job.is_post_decode;
            job.plan = std::move(plan);
            job.tokens = toks;
            job.full_chain_complete = dir.capture_save_chain(
                job.plan, job.full_chain_block_slots, job.full_chain_block_keys, job.full_chain_block_salts);
            job.est_memory_bytes = toks->size() * sizeof(int32_t) + job.plan.ckpt_bytes;

            const auto st_before = worker.stats();
            REQUIRE(st_before.pending_bytes <= wcfg.max_pending_bytes || st_before.pending_jobs <= 1);
            if (!worker.try_submit(std::move(job))) {
                // Bounded backpressure: cleanly abort SavePlan immediately so ZERO /dev/shm slots leak!
                dir.abort_save(job.plan);
                ++sync_aborts;
            } else if (iter % 5 == 0) {
                // Simulate immediate client abort/disconnect while snapshot is queued!
                (void)worker.cancel_queued_for_req(uint64_t(iter + 1));
            }
        }

        // Interleave live Radix reads + lease acquire/release concurrently with background finalizer!
        if (iter % 3 == 0) {
            auto q = make_tokens(plen + 1, salt);
            auto hit = dir.find_best(q, 256, nullptr);
            if (hit.found && hit.ckpt_id != 0) {
                const uint64_t lid = dir.acquire_lease_for_ckpt(hit.ckpt_id);
                if (lid != 0) {
                    active_leases.push_back(lid);
                    ++leases_acquired;
                }
            }
        }
        if (active_leases.size() > 4) {
            dir.release_lease(active_leases.front(), nullptr);
            active_leases.erase(active_leases.begin());
            ++leases_released;
        }
    }

    // Graceful shutdown drain: commit/abort EVERY remaining job, release all leases, verify 0 leaks!
    auto rem = worker.drain_and_stop(/*abort_unstarted=*/true);
    for (auto& j : rem) {
        if (j.abort_only) {
            dir.abort_save(j.plan);
            worker.record_aborted();
            ++async_aborts;
        } else {
            dir.commit_save_precomputed(j.plan, j.tokens->data(),
                                        &j.new_block_checksums, j.has_precomputed_checksums, j.ckpt_checksum,
                                        &j.full_chain_block_slots,
                                        /*disk_already_handled=*/true, j.disk_persisted_sync);
            worker.record_committed();
            ++async_commits;
        }
    }
    for (uint64_t lid : active_leases) {
        dir.release_lease(lid, nullptr);
        ++leases_released;
    }
    active_leases.clear();

    const auto wst = worker.stats();
    const auto rst = dir.stats();
    REQUIRE(wst.pending_jobs == 0);
    REQUIRE(wst.pending_bytes == 0);
    REQUIRE(wst.submitted == async_commits + async_aborts);
    REQUIRE(async_commits > 0);
    REQUIRE(leases_acquired == leases_released);
    REQUIRE(rst.active_leases == 0);
    REQUIRE(rst.leased_blocks == 0);
    REQUIRE(rst.used_bytes <= rst.budget_bytes);

    pool.detach();
    std::printf("[PASS] test_stress_abort_backpressure_and_zero_shm_leaks "
                "(submitted=%llu, committed=%llu, aborted=%llu, sync_bp_aborts=%llu, leases=%llu/%llu, used=%llu/%llu B)\n",
                (unsigned long long)wst.submitted, (unsigned long long)async_commits,
                (unsigned long long)async_aborts, (unsigned long long)sync_aborts,
                (unsigned long long)leases_released, (unsigned long long)leases_acquired,
                (unsigned long long)rst.used_bytes, (unsigned long long)rst.budget_bytes);
}

void test_duplicate_concurrent_commit_and_cli_flags() {
    // 1. Concurrent identical SavePlans prepared back-to-back must dedup cleanly with ZERO /dev/shm slot leak!
    const std::string shm_name = "/g2m_test_async_dup_" + std::to_string(::getpid());
    PrefixKvLayout layout = PrefixKvLayout::make(true, true, false, true, true);
    uint64_t eff_b = 0;
    auto pcfg = PrefixShmPool::plan_pool(layout, 32ull << 20, /*shm_share=*/true, shm_name, eff_b);
    PrefixShmPool pool;
    pool.create_owner(pcfg);
    PrefixRadixDir dir;
    dir.init(layout, eff_b, pcfg.max_blocks, pcfg.max_ckpts, &pool, nullptr);

    auto toks = make_tokens(512, 999);
    auto p1 = dir.prepare_save(toks.data(), int(toks.size()), 0, true, nullptr);
    auto p2 = dir.prepare_save(toks.data(), int(toks.size()), 0, true, nullptr);
    REQUIRE(p1.should_save && p2.should_save);
    fill_plan_payload(pool, layout, p1, 0x33);
    fill_plan_payload(pool, layout, p2, 0x33);
    dir.commit_save_precomputed(p1, toks.data(), nullptr, false, 0ull, nullptr, false, false);
    const auto st1 = dir.stats();
    dir.commit_save_precomputed(p2, toks.data(), nullptr, false, 0ull, nullptr, false, false);
    const auto st2 = dir.stats();
    REQUIRE(st1.live_ckpts == 1 && st2.live_ckpts == 1);
    REQUIRE(st1.live_blocks == st2.live_blocks);
    REQUIRE(st1.used_bytes == st2.used_bytes);
    pool.detach();

    // 2. CLI flags (0 new G2M_* env vars!)
    ServerArgs a{};
    int rc = 0;
    const char* av[] = {
        "g2m_server",
        "--prefix-async-snapshot", "0",
        "--prefix-think-snapshot", "always",
        "--prefix-post-decode-snapshot", "0",
    };
    REQUIRE(parse_server_args(int(sizeof(av) / sizeof(av[0])), const_cast<char**>(av), a, rc));
    REQUIRE(rc == 0);
    REQUIRE(a.prefix_async_snapshot == false);
    REQUIRE(a.prefix_think_snapshot == "always");
    REQUIRE(a.prefix_post_decode_snapshot == false);

    ServerArgs bad{};
    int bad_rc = 0;
    const char* av_bad[] = {"g2m_server", "--prefix-think-snapshot", "bogus"};
    REQUIRE(!parse_server_args(3, const_cast<char**>(av_bad), bad, bad_rc));
    REQUIRE(bad_rc == 2);
    std::printf("[PASS] test_duplicate_concurrent_commit_and_cli_flags\n");
}

}  // namespace

int main() {
    test_snapshot_deferral_policy();
    test_async_commit_bit_exact_peer_checksum_and_disk();
    test_stress_abort_backpressure_and_zero_shm_leaks();
    test_duplicate_concurrent_commit_and_cli_flags();
    std::printf("ALL ASYNC PREFIX SNAPSHOT L0 UNIT TESTS PASSED!\n");
    return 0;
}
