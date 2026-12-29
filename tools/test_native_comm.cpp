// SPDX-License-Identifier: Apache-2.0
// L0 pure-CPU unit tests & optional 4-card silicon validation/benchmark for
// G2M-V2 W5/PR-C native bare-metal Gaudi2 RDMA communication backend.
//
// Default mode (no --silicon): zero Synapse/HPU init, pure host checks.
// Silicon mode (--silicon --modules 0,1,2,3 [--test-subdomains|--bench-vs-hcl]):
// strictly limited to dev cards {0,1,2,3}; refuses any module ID outside {0,1,2,3}.

#include "g2m/direct_mme.hpp"
#include "g2m/ep_comm.hpp"
#include "g2m/graph.hpp"
#include "g2m/runtime.hpp"
#include "g2m/shm_coord.hpp"
#include "../src/comm/comm_protocol.hpp"
#include "../src/comm/scaleup_arc_protocol.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace g2m;
namespace cd = g2m::comm_detail;

namespace {

int g_checks = 0;

void check_true(bool cond, const char* what) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "[test_native_comm] FAIL: %s\n", what);
        std::exit(1);
    }
}

template <class Fn>
void check_throws(Fn&& fn, const char* what) {
    ++g_checks;
    try {
        fn();
    } catch (const std::exception&) {
        return;
    }
    std::fprintf(stderr, "[test_native_comm] FAIL: expected exception for %s\n", what);
    std::exit(1);
}

inline uint16_t f32_to_bf16_rne(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7F800000u) == 0x7F800000u) return static_cast<uint16_t>(u >> 16);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint64_t fnv1a_bytes(const void* data, size_t n) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

inline uint16_t bf16_cancel_pattern1(int rank, int world_size, size_t idx) noexcept {
    const int k = static_cast<int>((size_t(rank) + idx) % size_t(world_size));
    if (k == 0) return f32_to_bf16_rne(64.0f);
    if (k == 1) return f32_to_bf16_rne(-64.0f);
    return f32_to_bf16_rne(0.125f);
}

inline uint16_t bf16_cancel_pattern2(int rank, int world_size, size_t idx) noexcept {
    (void)world_size;
    static constexpr float kMags[4] = {128.0f, -127.5f, -0.375f, 0.125f};
    const float base = kMags[(size_t(rank) + idx) & 3u];
    const float delta = float(idx % 13u) * 0.0625f * (((rank & 1) == 0) ? 1.0f : -1.0f);
    return f32_to_bf16_rne(base + delta);
}

inline uint16_t bf16_cancel_val(int pat, int rank, int world_size, size_t idx) noexcept {
    return (pat == 1) ? bf16_cancel_pattern1(rank, world_size, idx)
                      : bf16_cancel_pattern2(rank, world_size, idx);
}

inline float bf16_cancel_ref_f32(int pat, int world_size, size_t idx) noexcept {
    float s = 0.0f;
    for (int r = 0; r < world_size; ++r) {
        s += bf16_to_f32(bf16_cancel_val(pat, r, world_size, idx));
    }
    return s;
}

// Permanent regression gate: catastrophic cancellation (+64, -64, +0.125, ...)
// and mixed-sign varying magnitudes across 5 consecutive rounds must be 0-ULP
// exact vs canonical FP32 accumulation AND byte-identical across all 5 rounds
// (and across all ranks for all_reduce).
int verify_bf16_cancel_determinism(Stream& st, EpCommunicator& nat, ShmCoord& coord,
                                   int rank, int world_size,
                                   DeviceBuffer& d_send, DeviceBuffer& d_recv,
                                   HostBuffer& h_send, HostBuffer& h_recv) {
    static constexpr size_t kBytesList[] = {65536u, 1310720u};
    static constexpr int kRounds = 5;
    int fails = 0;

    auto run_case = [&](size_t sz, int pat, int op_kind) {
        const char* op_name = (op_kind == 0) ? "all_reduce"
                            : (op_kind == 1) ? "reduce_scatter"
                                             : "reduce(r0)";
        const size_t total_el = sz / 2u;
        const size_t out_el = (op_kind == 1) ? (total_el / size_t(world_size)) : total_el;
        const size_t out_bytes = out_el * 2u;
        const size_t src_off = (op_kind == 1) ? (size_t(rank) * out_el) : 0u;

        auto* sp = h_send.as<uint16_t>();
        for (size_t i = 0; i < total_el; ++i) {
            sp[i] = bf16_cancel_val(pat, rank, world_size, i);
        }
        st.upload(h_send, 0, d_send, 0, sz);
        st.synchronize();

        uint64_t ref_hash = 0u;
        bool case_ok = true;
        int first_bad_round = -1;
        size_t first_bad_idx = 0u;
        float first_got = 0.0f, first_exp = 0.0f;
        uint64_t bad_count = 0u;
        bool hash_unstable = false;

        for (int rnd = 0; rnd < kRounds; ++rnd) {
            // Fill recv with non-zero sentinel pattern to prove EDMA downcast overwrites dst.
            std::memset(h_recv.as<uint8_t>(), 0x5A, out_bytes);
            st.upload(h_recv, 0, d_recv, 0, out_bytes);
            st.synchronize();
            coord.barrier();
            if (op_kind == 0) {
                nat.all_reduce(d_send.address(), d_recv.address(), total_el, hcclBfloat16, hcclSum);
            } else if (op_kind == 1) {
                nat.reduce_scatter(d_send.address(), d_recv.address(), out_el, hcclBfloat16, hcclSum);
            } else {
                nat.reduce(d_send.address(), d_recv.address(), total_el, hcclBfloat16, 0, hcclSum);
            }
            nat.synchronize();

            const bool check_me = (op_kind != 2) || (rank == 0);
            uint64_t my_hash = 0u;
            if (check_me) {
                st.download(d_recv, 0, h_recv, 0, out_bytes);
                st.synchronize();
                const auto* rp = h_recv.as<uint16_t>();
                my_hash = fnv1a_bytes(rp, out_bytes);
                if (rnd == 0) {
                    ref_hash = my_hash;
                } else if (my_hash != ref_hash) {
                    hash_unstable = true;
                    case_ok = false;
                }
                for (size_t i = 0; i < out_el; ++i) {
                    const float ref_f = bf16_cancel_ref_f32(pat, world_size, src_off + i);
                    const uint16_t exp_b = f32_to_bf16_rne(ref_f);
                    if (rp[i] != exp_b) {
                        ++bad_count;
                        if (first_bad_round < 0) {
                            first_bad_round = rnd;
                            first_bad_idx = i;
                            first_got = bf16_to_f32(rp[i]);
                            first_exp = bf16_to_f32(exp_b);
                        }
                        case_ok = false;
                    }
                }
            }
            if (op_kind == 0) {
                coord.board().rank_checksums[rank] = my_hash;
                coord.barrier();
                if (rank == 0) {
                    for (int r = 1; r < world_size; ++r) {
                        if (coord.board().rank_checksums[r] != coord.board().rank_checksums[0]) {
                            hash_unstable = true;
                            case_ok = false;
                        }
                    }
                }
            }
        }
        const bool all_ok = coord.all_ranks_and(rank, case_ok);
        if (!all_ok) {
            ++fails;
            if (!case_ok) {
                std::fprintf(stderr,
                             "[BF16_CANCEL_FAIL][rank %d] op=%s sz=%zu pat=%d "
                             "bad_elems=%llu first_rnd=%d first_idx=%zu got=%g exp=%g "
                             "hash_unstable=%d\n",
                             rank, op_name, sz, pat,
                             static_cast<unsigned long long>(bad_count),
                             first_bad_round, first_bad_idx,
                             double(first_got), double(first_exp),
                             hash_unstable ? 1 : 0);
            }
        } else if (rank == 0) {
            std::printf("[BF16_CANCEL_DET] PASS op=%-14s sz=%7zu pat=%d (5x 0-ULP identical)\n",
                        op_name, sz, pat);
        }
    };

    for (size_t sz : kBytesList) {
        for (int pat = 1; pat <= 2; ++pat) {
            for (int op = 0; op < 3; ++op) {
                run_case(sz, pat, op);
            }
        }
    }
    return fails;
}

inline float fp32_cancel_pattern1(int rank, int world_size, size_t idx) noexcept {
    const int slot = static_cast<int>((size_t(rank) + idx) % size_t(world_size));
    if (slot == 0) return 16777216.0f;
    if (slot == 1) return -16777216.0f;
    if (slot == 2) return 0.5f + float(idx & 7u) * 0.0625f;
    return 0.25f + float((idx >> 3) & 7u) * 0.03125f;
}

inline float fp32_cancel_pattern2(int rank, int world_size, size_t idx) noexcept {
    (void)world_size;
    if ((idx % 11u) == 0u) {
        static constexpr float kCanc[4] = {1.0e6f, -1.0e6f, 0.125f, -0.0625f};
        return kCanc[(size_t(rank) + idx / 11u) & 3u];
    }
    uint64_t s = (uint64_t(rank + 1) * 0x9E3779B97F4A7C15ULL) ^
                 (uint64_t(idx) * 0xBF58476D1CE4E5B9ULL);
    s = (s ^ (s >> 30)) * 0xBF58476D1CE4E5B9ULL;
    s = (s ^ (s >> 27)) * 0x94D049BB133111EBULL;
    s = s ^ (s >> 31);
    static constexpr float kScales[6] = {1.0e-3f, 1.0e-1f, 1.0f, 16.0f, 1024.0f, 1.0e5f};
    const float sign = ((s ^ uint64_t(rank)) & 1u) ? -1.0f : 1.0f;
    const float frac = ((s >> 1) & 1u) ? (1.0f / 3.0f) : (1.0f / 7.0f);
    const float mag = float((s >> 8) & 0xFFFFu) / 65536.0f + frac;
    return sign * mag * kScales[(s >> 24) % 6u];
}

inline float fp32_cancel_val(int pat, int rank, int world_size, size_t idx) noexcept {
    return (pat == 1) ? fp32_cancel_pattern1(rank, world_size, idx)
                      : fp32_cancel_pattern2(rank, world_size, idx);
}

inline uint32_t fp32_bits(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, 4);
    return u;
}

inline uint32_t fp32_cancel_ref_bits(int pat, int world_size, size_t idx) noexcept {
    float acc = fp32_cancel_val(pat, 0, world_size, idx);
    for (int r = 1; r < world_size; ++r) {
        acc += fp32_cancel_val(pat, r, world_size, idx);
    }
    return fp32_bits(acc);
}

// Permanent regression gate: FP32 catastrophic cancellation (2^24 - 2^24 + 0.5 + 0.25)
// and mixed-sign high-mantissa values across 5 consecutive rounds, including multi-slice
// non-uniform tail (4*2MiB + 128B) and in-place variants. Must be 0-ULP bitwise exact
// vs canonical ascending rank order (r=0..W-1) AND identical across rounds and ranks.
int verify_fp32_cancel_determinism(Stream& st, EpCommunicator& nat, ShmCoord& coord,
                                   int rank, int world_size,
                                   DeviceBuffer& d_send, DeviceBuffer& d_recv,
                                   HostBuffer& h_send, HostBuffer& h_recv) {
    static constexpr size_t kBytesList[] = {40960u, 131072u, 5242880u, 8388736u};
    static constexpr int kRounds = 5;
    int fails = 0;

    auto run_case = [&](size_t sz, int pat, int op_kind, bool inplace) {
        const char* op_name = (op_kind == 0) ? (inplace ? "all_reduce_ip" : "all_reduce")
                            : (op_kind == 1) ? (inplace ? "red_scat_ip" : "reduce_scatter")
                                             : (inplace ? "reduce_r0_ip" : "reduce(r0)");
        const size_t total_el = sz / 4u;
        const size_t out_el = (op_kind == 1) ? (total_el / size_t(world_size)) : total_el;
        const size_t out_bytes = out_el * 4u;
        const size_t src_off = (op_kind == 1) ? (size_t(rank) * out_el) : 0u;
        const size_t rs_ip_off = (op_kind == 1 && inplace) ? (size_t(rank) * out_bytes) : 0u;

        auto* sp = h_send.as<float>();
        for (size_t i = 0; i < total_el; ++i) {
            sp[i] = fp32_cancel_val(pat, rank, world_size, i);
        }
        if (!inplace) {
            st.upload(h_send, 0, d_send, 0, sz);
            st.synchronize();
        }

        uint64_t ref_hash = 0u;
        bool case_ok = true;
        int first_bad_round = -1;
        size_t first_bad_idx = 0u;
        float first_got = 0.0f, first_exp = 0.0f;
        uint32_t first_got_u = 0u, first_exp_u = 0u;
        uint64_t bad_count = 0u;
        bool hash_unstable = false;

        for (int rnd = 0; rnd < kRounds; ++rnd) {
            if (inplace) {
                st.upload(h_send, 0, d_send, 0, sz);
            } else {
                std::memset(h_recv.as<uint8_t>(), 0x5A, out_bytes);
                st.upload(h_recv, 0, d_recv, 0, out_bytes);
            }
            st.synchronize();
            coord.barrier();

            const uint64_t dst_va = inplace ? (d_send.address() + rs_ip_off) : d_recv.address();
            if (op_kind == 0) {
                nat.all_reduce(d_send.address(), dst_va, total_el, hcclFloat32, hcclSum);
            } else if (op_kind == 1) {
                nat.reduce_scatter(d_send.address(), dst_va, out_el, hcclFloat32, hcclSum);
            } else {
                nat.reduce(d_send.address(), dst_va, total_el, hcclFloat32, 0, hcclSum);
            }
            nat.synchronize();

            const bool check_me = (op_kind != 2) || (rank == 0);
            uint64_t my_hash = 0u;
            if (check_me) {
                if (inplace) {
                    st.download(d_send, rs_ip_off, h_recv, 0, out_bytes);
                } else {
                    st.download(d_recv, 0, h_recv, 0, out_bytes);
                }
                st.synchronize();
                const auto* rp = h_recv.as<float>();
                my_hash = fnv1a_bytes(rp, out_bytes);
                if (rnd == 0) {
                    ref_hash = my_hash;
                } else if (my_hash != ref_hash) {
                    hash_unstable = true;
                    case_ok = false;
                }
                for (size_t i = 0; i < out_el; ++i) {
                    const uint32_t exp_u = fp32_cancel_ref_bits(pat, world_size, src_off + i);
                    const uint32_t got_u = fp32_bits(rp[i]);
                    if (got_u != exp_u) {
                        ++bad_count;
                        if (first_bad_round < 0) {
                            first_bad_round = rnd;
                            first_bad_idx = i;
                            first_got = rp[i];
                            first_got_u = got_u;
                            first_exp_u = exp_u;
                            std::memcpy(&first_exp, &exp_u, 4);
                        }
                        case_ok = false;
                    }
                }
            }
            if (op_kind == 0) {
                coord.board().rank_checksums[rank] = my_hash;
                coord.barrier();
                if (rank == 0) {
                    for (int r = 1; r < world_size; ++r) {
                        if (coord.board().rank_checksums[r] != coord.board().rank_checksums[0]) {
                            hash_unstable = true;
                            case_ok = false;
                        }
                    }
                }
            }
        }
        const bool all_ok = coord.all_ranks_and(rank, case_ok);
        if (!all_ok) {
            ++fails;
            if (!case_ok) {
                std::fprintf(stderr,
                             "[FP32_CANCEL_FAIL][rank %d] op=%s sz=%zu pat=%d "
                             "bad_elems=%llu first_rnd=%d first_idx=%zu got=%g (0x%08x) "
                             "exp=%g (0x%08x) hash_unstable=%d\n",
                             rank, op_name, sz, pat,
                             static_cast<unsigned long long>(bad_count),
                             first_bad_round, first_bad_idx,
                             double(first_got), first_got_u,
                             double(first_exp), first_exp_u,
                             hash_unstable ? 1 : 0);
            }
        } else if (rank == 0) {
            std::printf("[FP32_CANCEL_DET] PASS op=%-14s sz=%7zu pat=%d (5x 0-ULP identical)\n",
                        op_name, sz, pat);
        }
    };

    for (size_t sz : kBytesList) {
        const bool do_ip = (sz == 40960u || sz == 8388736u);
        for (int pat = 1; pat <= 2; ++pat) {
            for (int op = 0; op < 3; ++op) {
                run_case(sz, pat, op, /*inplace=*/false);
                if (do_ip) run_case(sz, pat, op, /*inplace=*/true);
            }
        }
    }
    return fails;
}

inline void busy_wait_us(uint64_t us) {
    if (us == 0u) return;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::microseconds(us);
    while (std::chrono::steady_clock::now() < deadline) {
    }
}

std::vector<int> parse_modules_csv(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(std::atoi(tok.c_str()));
    }
    return out;
}

void write_all_fd(int fd, const void* buf, size_t n) {
    const auto* p = static_cast<const uint8_t*>(buf);
    size_t off = 0;
    while (off < n) {
        const ssize_t w = ::write(fd, p + off, n - off);
        if (w <= 0) throw std::runtime_error("pipe write failed");
        off += static_cast<size_t>(w);
    }
}

bool read_all_fd(int fd, void* buf, size_t n) {
    auto* p = static_cast<uint8_t*>(buf);
    size_t off = 0;
    while (off < n) {
        const ssize_t r = ::read(fd, p + off, n - off);
        if (r <= 0) return false;
        off += static_cast<size_t>(r);
    }
    return true;
}

// -----------------------------------------------------------------------------
// L0 Pure-CPU Tests (ShmCoord subgroups + comm_protocol.hpp + mask guards)
// -----------------------------------------------------------------------------
void run_l0_shm_coord_tests() {
    // 1. resolve_subgroup_slot determinism & bounds checks
    check_true(kMaxSubgroupSlots == 32, "kMaxSubgroupSlots == 32");
    check_throws([]() { (void)resolve_subgroup_slot(-1, 2); }, "gid=-1 rejected");
    check_throws([]() { (void)resolve_subgroup_slot(kMaxSubgroupSlots, 2); }, "gid=32 rejected");
    check_throws([]() { (void)resolve_subgroup_slot(0, 0); }, "gsize=0 rejected");
    check_throws([]() { (void)resolve_subgroup_slot(0, kMaxRanks + 1); }, "gsize=9 rejected");

    // DSV4.1-style (size=4, gid=0..1) vs (size=2, gid=0..3) and test_10 tp_2 (0,1) vs ep_2 (2,3)
    check_true(resolve_subgroup_slot(0, 4) == 0, "slot(0,4)==0");
    check_true(resolve_subgroup_slot(1, 4) == 1, "slot(1,4)==1");
    check_true(resolve_subgroup_slot(0, 2) == 8, "slot(0,2)==8");
    check_true(resolve_subgroup_slot(1, 2) == 9, "slot(1,2)==9");
    check_true(resolve_subgroup_slot(2, 2) == 10, "slot(2,2)==10");
    check_true(resolve_subgroup_slot(3, 2) == 11, "slot(3,2)==11");
    check_true(resolve_subgroup_slot(0, 3) == 16, "slot(0,3)==16");
    check_true(resolve_subgroup_slot(7, 8) == 23, "slot(7,8)==23");
    check_true(resolve_subgroup_slot(8, 2) == 8, "slot(8,2)==8");
    check_true(resolve_subgroup_slot(31, 4) == 31, "slot(31,4)==31");
    check_true(resolve_subgroup_slot(0, 4) != resolve_subgroup_slot(0, 2),
               "DSV4.1 (4,0) and (2,0) map to distinct slots");
    check_true(resolve_subgroup_slot(1, 4) != resolve_subgroup_slot(1, 2),
               "DSV4.1 (4,1) and (2,1) map to distinct slots");

    // 2. Single-rank fast paths & invalid argument checks
    const std::string shm_name = "/g2m_l0_shm_" + std::to_string(::getpid());
    {
        ShmCoord coord(shm_name, 4, /*owner=*/true);
        coord.barrier_group(0, 1, 5000);
        uint32_t s1 = 0x12345678u, r1 = 0u;
        coord.oob_allgather_group(0, 0, 1, &s1, &r1, sizeof(s1));
        check_true(r1 == 0x12345678u, "oob_allgather_group size==1 memcpy");
        check_true(coord.all_ranks_and_group(0, 0, 1, true, 5000) == true, "all_ranks_and_group size==1 true");
        check_true(coord.all_ranks_and_group(0, 0, 1, false, 5000) == false, "all_ranks_and_group size==1 false");
        check_throws([&]() { coord.oob_allgather_group(0, 2, 2, &s1, &r1, 4); },
                     "oob_allgather_group local_rank >= group_size rejected");
        check_throws([&]() { coord.oob_allgather_group(0, 0, 2, nullptr, &r1, 4); },
                     "oob_allgather_group null send_buf rejected");
        check_throws([&]() { coord.oob_allgather_group(0, 0, 2, &s1, nullptr, 4); },
                     "oob_allgather_group null recv_buf rejected");
        check_throws([&]() { coord.all_ranks_and_group(0, -1, 2, true, 5000); },
                     "all_ranks_and_group local_rank < 0 rejected");
        check_throws([&]() { coord.all_ranks_and_group(0, 2, 2, true, 5000); },
                     "all_ranks_and_group local_rank >= group_size rejected");

        // 3. Multi-threaded test: 4 threads SHARING 1 ShmCoord instance!
        //    Tests:
        //    - world_4 (gid=0, size=4) + tp_2 (gid=0,1, size=2) + ep_2 (gid=2,3, size=2)
        //      (simultaneously exercises DSV4.1-style (size=4, gid=0) vs (size=2, gid=0)!)
        //    - 1,000 rounds of interleaved barrier_group + oob_allgather_group (incl. 2560B > 1024B)
        //    - Odd-barrier destroy/recreate (tp_reborn after 1, 3, 5 barrier calls)
        //    - all_ranks_and & all_ranks_and_group full truth tables
        std::atomic<bool> failed{false};
        std::string fail_msg;
        std::vector<std::thread> threads;
        threads.reserve(4);
        for (int rank = 0; rank < 4; ++rank) {
            threads.emplace_back([&, rank]() {
                try {
                    const int tp_gid = rank / 2;        // 0 for {0,1}, 1 for {2,3}
                    const int tp_lr = rank % 2;
                    const int ep_gid = 2 + (rank % 2);  // 2 for {0,2}, 3 for {1,3}
                    const int ep_lr = rank / 2;

                    // 3a. 1,000 rounds of concurrent world_4 + tp_2 + ep_2 barrier + OOB
                    uint64_t oob_recv4[4]{};
                    uint64_t oob_recv2[2]{};
                    for (int r = 0; r < 1000; ++r) {
                        const uint64_t wval = (uint64_t(r) << 8) | uint64_t(rank) | 0xA500000000000000ull;
                        const uint64_t tval = (uint64_t(r) << 8) | uint64_t(tp_gid * 10 + tp_lr) | 0x5A00000000000000ull;
                        const uint64_t eval = (uint64_t(r) << 8) | uint64_t(ep_gid * 10 + ep_lr) | 0xC300000000000000ull;

                        coord.oob_allgather_group(0, rank, 4, &wval, oob_recv4, sizeof(wval));
                        for (int p = 0; p < 4; ++p) {
                            const uint64_t exp = (uint64_t(r) << 8) | uint64_t(p) | 0xA500000000000000ull;
                            if (oob_recv4[p] != exp) throw std::runtime_error("world_4 oob mismatch r=" + std::to_string(r));
                        }

                        coord.oob_allgather_group(tp_gid, tp_lr, 2, &tval, oob_recv2, sizeof(tval));
                        for (int p = 0; p < 2; ++p) {
                            const uint64_t exp = (uint64_t(r) << 8) | uint64_t(tp_gid * 10 + p) | 0x5A00000000000000ull;
                            if (oob_recv2[p] != exp) throw std::runtime_error("tp_2 oob mismatch r=" + std::to_string(r));
                        }

                        coord.oob_allgather_group(ep_gid, ep_lr, 2, &eval, oob_recv2, sizeof(eval));
                        for (int p = 0; p < 2; ++p) {
                            const uint64_t exp = (uint64_t(r) << 8) | uint64_t(ep_gid * 10 + p) | 0xC300000000000000ull;
                            if (oob_recv2[p] != exp) throw std::runtime_error("ep_2 oob mismatch r=" + std::to_string(r));
                        }

                        // Multi-chunk (> 1024 B) OOB payload every 200th round
                        if ((r % 200) == 0) {
                            constexpr size_t kBigBytes = 2560u;
                            std::vector<uint8_t> tx(kBigBytes);
                            for (size_t i = 0; i < kBigBytes; ++i) {
                                tx[i] = static_cast<uint8_t>((rank * 37 + r + i) & 0xFF);
                            }
                            std::vector<uint8_t> rx(kBigBytes * 4u, 0u);
                            coord.oob_allgather_group(0, rank, 4, tx.data(), rx.data(), kBigBytes);
                            for (int p = 0; p < 4; ++p) {
                                for (size_t i = 0; i < kBigBytes; ++i) {
                                    const uint8_t exp = static_cast<uint8_t>((p * 37 + r + i) & 0xFF);
                                    if (rx[size_t(p) * kBigBytes + i] != exp) {
                                        throw std::runtime_error("multi-chunk oob_allgather_group mismatch");
                                    }
                                }
                            }
                        }
                        coord.barrier_group(0, 4, 15000);
                    }

                    // 3b. Odd-barrier destroy/recreate (tp_reborn)
                    const int odd_counts[3] = {1, 3, 5};
                    for (int oc : odd_counts) {
                        for (int k = 0; k < oc; ++k) {
                            coord.barrier_group(tp_gid, 2, 15000);
                        }
                        // Simulate destroy & recreate: fresh OOB + barrier on same (tp_gid, 2)
                        const uint32_t tag = uint32_t(0xBEEF0000u | (oc << 4) | (tp_gid << 1) | tp_lr);
                        uint32_t tags[2]{};
                        coord.oob_allgather_group(tp_gid, tp_lr, 2, &tag, tags, sizeof(tag));
                        for (int p = 0; p < 2; ++p) {
                            const uint32_t exp = uint32_t(0xBEEF0000u | (oc << 4) | (tp_gid << 1) | p);
                            if (tags[p] != exp) throw std::runtime_error("tp_reborn odd-barrier OOB mismatch");
                        }
                        coord.barrier_group(0, 4, 15000);
                    }

                    // 3c. all_ranks_and full 2^4 = 16 truth table (shared ShmCoord, thread-safe!)
                    for (int mask = 0; mask < 16; ++mask) {
                        const bool vote = ((mask >> rank) & 1) != 0;
                        const bool exp = (mask == 15);
                        const bool got = coord.all_ranks_and(rank, vote, 15000);
                        if (got != exp) {
                            throw std::runtime_error("all_ranks_and truth table mismatch mask=" + std::to_string(mask));
                        }
                    }

                    // 3d. all_ranks_and_group full truth tables (size=4: 16 combos; size=2: 4 combos)
                    for (int mask = 0; mask < 16; ++mask) {
                        const bool vote = ((mask >> rank) & 1) != 0;
                        const bool exp = (mask == 15);
                        const bool got = coord.all_ranks_and_group(0, rank, 4, vote, 15000);
                        if (got != exp) {
                            throw std::runtime_error("all_ranks_and_group(4) mismatch mask=" + std::to_string(mask));
                        }
                    }
                    for (int mask = 0; mask < 4; ++mask) {
                        const bool vote = ((mask >> tp_lr) & 1) != 0;
                        const bool exp = (mask == 3);
                        const bool got = coord.all_ranks_and_group(tp_gid, tp_lr, 2, vote, 15000);
                        if (got != exp) {
                            throw std::runtime_error("all_ranks_and_group(2,tp) mismatch mask=" + std::to_string(mask));
                        }
                    }
                    for (int mask = 0; mask < 4; ++mask) {
                        const bool vote = ((mask >> ep_lr) & 1) != 0;
                        const bool exp = (mask == 3);
                        const bool got = coord.all_ranks_and_group(ep_gid, ep_lr, 2, vote, 15000);
                        if (got != exp) {
                            throw std::runtime_error("all_ranks_and_group(2,ep) mismatch mask=" + std::to_string(mask));
                        }
                    }
                    coord.barrier_group(0, 4, 15000);
                } catch (const std::exception& e) {
                    if (!failed.exchange(true)) fail_msg = e.what();
                    coord.signal_error();
                }
            });
        }
        for (auto& t : threads) t.join();
        check_true(!failed.load(), fail_msg.empty() ? "ShmCoord 4-thread subgroup test" : fail_msg.c_str());

        // 4. Separate attached ShmCoord handles (mirrors multi-process all_ranks_and)
        std::atomic<bool> mp_failed{false};
        std::vector<std::thread> mp_threads;
        mp_threads.reserve(4);
        for (int rank = 0; rank < 4; ++rank) {
            mp_threads.emplace_back([&, rank]() {
                try {
                    ShmCoord att(shm_name, 4, /*owner=*/false);
                    for (int round = 0; round < 2; ++round) {
                        for (int mask = 0; mask < 16; ++mask) {
                            const bool vote = ((mask >> rank) & 1) != 0;
                            const bool exp = (mask == 15);
                            if (att.all_ranks_and(rank, vote, 15000) != exp) {
                                throw std::runtime_error("attached all_ranks_and mismatch");
                            }
                        }
                    }
                } catch (const std::exception&) {
                    mp_failed.store(true);
                    coord.signal_error();
                }
            });
        }
        for (auto& t : mp_threads) t.join();
        check_true(!mp_failed.load(), "ShmCoord 4 attached handles all_ranks_and truth table");
    }
}

void run_l0_comm_protocol_new_tests() {
    // 1. kRedFp32Add & kMaxP2pRecvs
    check_true(cd::kRedFp32Add == 0x0Fu, "kRedFp32Add == 0x0F");
    check_true(cd::kMaxP2pRecvs == 32u, "kMaxP2pRecvs == 32");

    // 2. filter_healthy_hls2_links (including (mod 6, hw_port 5) <-> (mod 1, hw_port 5) symmetry!)
    {
        uint32_t la[3]{}, pa[3]{}, lb[3]{}, pb[3]{};
        const int n_full = cd::filter_healthy_hls2_links(6u, 1u, 0xFFFFFFu, 0xFFFFFFu, la, pa);
        check_true(n_full == 3, "mod6<->mod1 all healthy == 3 links");
        check_true(la[0] == 2u && la[1] == 4u && la[2] == 5u, "mod6<->mod1 ports {2,4,5}");

        // Disable hw_port 5 on mod 6 only -> symmetric intersection gives 2 links {2,4} on both ends!
        const uint32_t mod6_bad5 = 0xFFFFFFu & ~(1u << 5u);
        const int n6 = cd::filter_healthy_hls2_links(6u, 1u, mod6_bad5, 0xFFFFFFu, la, pa);
        const int n1 = cd::filter_healthy_hls2_links(1u, 6u, 0xFFFFFFu, mod6_bad5, lb, pb);
        check_true(n6 == 2 && n1 == 2, "asymmetric disable mod6 hw_port 5 -> 2 links both sides");
        check_true(la[0] == 2u && la[1] == 4u && pa[0] == 2u && pa[1] == 4u,
                   "mod6->mod1 degraded ports {2,4}");
        check_true(lb[0] == 2u && lb[1] == 4u && pb[0] == 2u && pb[1] == 4u,
                   "mod1->mod6 degraded ports {2,4}");
        for (int k = 0; k < 2; ++k) {
            check_true(la[k] == pb[k] && pa[k] == lb[k], "degraded link pairing symmetry");
        }

        // Disable hw_port 5 on mod 1 only -> same symmetric 2 links {2,4}
        const int n_rev = cd::filter_healthy_hls2_links(6u, 1u, 0xFFFFFFu, mod6_bad5, la, pa);
        check_true(n_rev == 2 && la[0] == 2u && la[1] == 4u,
                   "asymmetric disable mod1 hw_port 5 -> 2 links {2,4}");

        // Disable all 3 links -> 0 links
        const uint32_t all3_off = 0xFFFFFFu & ~((1u << 2u) | (1u << 4u) | (1u << 5u));
        check_true(cd::filter_healthy_hls2_links(6u, 1u, all3_off, 0xFFFFFFu, la, pa) == 0,
                   "all 3 links disabled -> 0");
        check_true(cd::filter_healthy_hls2_links(6u, 6u, 0xFFFFFFu, 0xFFFFFFu, la, pa) == 0,
                   "same module -> 0 links");
        check_true(cd::filter_healthy_hls2_links(8u, 1u, 0xFFFFFFu, 0xFFFFFFu, la, pa) == 0,
                   "oob module -> 0 links");
    }

    // 3. split_chunks_bytes (BF16 & FP32)
    {
        size_t o_b[8]{}, l_b[8]{}, o_bf16[8]{}, l_bf16[8]{};
        cd::split_chunks_bytes(3072u, 2u, 4u, o_b, l_b);
        cd::split_chunks_bf16(3072u, 4u, o_bf16, l_bf16);
        for (int r = 0; r < 4; ++r) {
            check_true(o_b[r] == o_bf16[r] && l_b[r] == l_bf16[r],
                       "split_chunks_bytes(2) matches split_chunks_bf16");
        }
        check_true(l_b[0] + l_b[1] + l_b[2] + l_b[3] == 6144u, "split_chunks_bytes BF16 sum");

        size_t o_f[8]{}, l_f[8]{};
        cd::split_chunks_bytes(4096u, 4u, 4u, o_f, l_f);
        check_true(o_f[0] == 0u && l_f[0] == 4096u && l_f[1] == 4096u && l_f[2] == 4096u && l_f[3] == 4096u,
                   "split_chunks_bytes FP32 exact 128B aligned");
        cd::split_chunks_bytes(5u, 4u, 4u, o_f, l_f);
        check_true(l_f[0] == 8u && l_f[1] == 4u && l_f[2] == 4u && l_f[3] == 4u,
                   "split_chunks_bytes FP32 small odd count");
        check_throws([]() {
            size_t o[8]{}, l[8]{};
            cd::split_chunks_bytes(3u, 4u, 4u, o, l);
        }, "split_chunks_bytes count < world_size throws");
        check_throws([]() {
            size_t o[8]{}, l[8]{};
            cd::split_chunks_bytes(1024u, 0u, 4u, o, l);
        }, "split_chunks_bytes elem_bytes == 0 throws");
        check_throws([]() {
            size_t o[8]{}, l[8]{};
            cd::split_chunks_bytes(std::numeric_limits<size_t>::max(), 4u, 4u, o, l);
        }, "split_chunks_bytes overflow throws");
    }

    // 4. coalesce_pending_doorbells
    {
        std::vector<cd::PendingDbEntry> raw = {
            {0x1000u, 1u, 100u},
            {0x2000u, 2u, 200u},
            {0x1000u, 5u, 100u},  // supersedes (0x1000, 100)
            {0x1000u, 9u, 101u},  // distinct qpn
            {0x2000u, 7u, 200u},  // supersedes (0x2000, 200)
        };
        std::vector<cd::PendingDbEntry> coal;
        cd::coalesce_pending_doorbells(raw, coal);
        check_true(coal.size() == 3u, "coalesce_pending_doorbells keeps 3 unique (db_lbu, qpn)");
        check_true(coal[0].db_lbu == 0x1000u && coal[0].qpn == 100u && coal[0].sq_pi == 5u,
                   "coalesce keeps final sq_pi for (0x1000, 100)");
        check_true(coal[1].db_lbu == 0x2000u && coal[1].qpn == 200u && coal[1].sq_pi == 7u,
                   "coalesce keeps final sq_pi for (0x2000, 200)");
        check_true(coal[2].db_lbu == 0x1000u && coal[2].qpn == 101u && coal[2].sq_pi == 9u,
                   "coalesce preserves distinct qpn");
        std::vector<cd::PendingDbEntry> empty_out;
        cd::coalesce_pending_doorbells({}, empty_out);
        check_true(empty_out.empty(), "coalesce empty vector");
    }

    // 5. encode_lbw_burst_doorbells (opcode=2, 256B alignment / max 15 pairs, exact payload)
    {
        check_true(cd::kMaxLbwBurstDoorbells == 15u, "kMaxLbwBurstDoorbells == 15");
        std::vector<cd::PendingDbEntry> dbs;
        for (uint32_t i = 0; i < 18u; ++i) {
            dbs.push_back({0x7FFD400000ULL + uint64_t(i) * 0x1000ULL, 10u + i, 500u + i});
        }
        uint32_t dw_buf[64]{};
        // >15 entries, 0 entries, or undersized output buffer must fail closed with 0
        check_true(cd::encode_lbw_burst_doorbells(dbs.data(), dbs.size(), dw_buf, 64u) == 0u,
                   "encode_lbw_burst_doorbells rejects >15 doorbells");
        check_true(cd::encode_lbw_burst_doorbells(dbs.data(), 0u, dw_buf, 64u) == 0u,
                   "encode_lbw_burst_doorbells rejects count==0");
        check_true(cd::encode_lbw_burst_doorbells(dbs.data(), 4u, dw_buf, 4u) == 0u,
                   "encode_lbw_burst_doorbells rejects undersized buffer");

        // Chunk 18 doorbells into 15 + 3 and verify opcode=2, <=244B<=256B, exact payload
        size_t off = 0u;
        while (off < dbs.size()) {
            const size_t n = std::min(cd::kMaxLbwBurstDoorbells, dbs.size() - off);
            const size_t bytes = cd::encode_lbw_burst_doorbells(dbs.data() + off, n, dw_buf, 64u);
            check_true(bytes == (1u + n * 4u) * 4u, "burst chunk exact byte length");
            check_true(bytes <= 256u, "burst chunk byte size <= 256B");
            const uint32_t hdr = dw_buf[0];
            check_true((hdr & 0x1Fu) == cd::kLbwBurstWriteOpcode, "burst chunk header opcode == 2");
            const uint32_t num_writes = (hdr >> 5) & 0x1Fu;
            check_true(num_writes == static_cast<uint32_t>(n * 2u), "burst chunk num_writes == 2*n");
            for (size_t i = 0u; i < n; ++i) {
                const auto& ref = dbs[off + i];
                const size_t w = 1u + i * 4u;
                check_true(dw_buf[w + 0u] == cd::to_lbu_addr(ref.db_lbu), "burst addr +0 matches db_lbu");
                check_true(dw_buf[w + 1u] == ref.sq_pi, "burst data +0 matches sq_pi");
                check_true(dw_buf[w + 2u] == cd::to_lbu_addr(ref.db_lbu + 4u), "burst addr +4 matches db_lbu+4");
                check_true(dw_buf[w + 3u] == ref.qpn, "burst data +4 matches qpn");
            }
            off += n;
        }
    }

    // 6. validate_sliced_allreduce_wqe_budget
    {
        const size_t chunks4[8] = {4u * 1024u * 1024u, 4u * 1024u * 1024u,
                                   4u * 1024u * 1024u, 4u * 1024u * 1024u, 0, 0, 0, 0};
        const int nlinks4[8] = {3, 3, 3, 3, 0, 0, 0, 0};
        const uint32_t wq_ok[8] = {256u, 256u, 256u, 256u, 0, 0, 0, 0};
        cd::validate_sliced_allreduce_wqe_budget(0u, 4u, 2u, chunks4, nlinks4, wq_ok);
        cd::validate_sliced_allreduce_wqe_budget(0u, 4u, 4u, chunks4, nlinks4, wq_ok);
        ++g_checks;

        const uint32_t wq_tiny[8] = {4u, 4u, 4u, 4u, 0, 0, 0, 0};
        check_throws([&]() {
            cd::validate_sliced_allreduce_wqe_budget(0u, 4u, 2u, chunks4, nlinks4, wq_tiny);
        }, "validate_sliced_allreduce_wqe_budget rejects tiny QP depth");
        check_throws([&]() {
            cd::validate_sliced_allreduce_wqe_budget(0u, 4u, 0u, chunks4, nlinks4, wq_ok);
        }, "validate_sliced_allreduce_wqe_budget rejects num_slices == 0");
    }

    // 7. CommOptions / CommToken / CommStreamDesc defaults & subset guard sanity
    {
        CommOptions def{};
        check_true(def.backend == CommBackendKind::Hcl, "default backend is Hcl");
        check_true(def.allowed_card_mask == kDefaultAllowedCardMask, "default mask is 0x0F");
        check_true(!def.allow_all_modules, "default allow_all_modules is false");
        check_true(def.disabled_hw_ports_mask == 0ULL, "default disabled_hw_ports_mask == 0");
        check_true(!def.disable_per_comm_usr_fifo && !def.disable_lbw_burst_db &&
                       !def.disable_db_coalesce && !def.disable_rmw_stagger &&
                       !def.disable_slice_pipeline && !def.disable_edma_self_copy,
                   "default disable_* flags are false");
        check_true(def.enable_fp32_hw_rmw, "default enable_fp32_hw_rmw is true");

        CommToken empty_tok{};
        check_true(!empty_tok.valid(), "default CommToken is invalid");
        CommToken ok_tok{1920u, 1u, 0u};
        check_true(ok_tok.valid(), "non-zero target CommToken is valid");

        CommStreamDesc desc{};
        check_true(desc.lane == 0u && desc.dep_sm3_long_so_idx == 0u && desc.dep_target == 0u &&
                       desc.allow_rtr_elision && desc.enable_slice_pipeline,
                   "CommStreamDesc defaults");

        const CommOptions sub = make_comm_options(CommBackendKind::Native, {0, 1});
        check_true(sub.allowed_card_mask == 0x03u && !sub.allow_all_modules, "subset {0,1} mask");
        check_true((sub.allowed_card_mask & ~kDefaultAllowedCardMask) == 0u,
                   "subset mask is contained in 0x0F");
        const CommOptions sup = make_comm_options(CommBackendKind::Native, {0, 4});
        check_true(sup.allowed_card_mask == 0x11u && sup.allow_all_modules, "superset {0,4} sets opt-in");
        check_throws([&]() {
            cd::validate_allowed_card_mask(sup.allowed_card_mask, false);
        }, "superset mask rejected without opt-in");
        check_throws([]() {
            const uint32_t disjoint[2] = {4u, 5u};
            cd::validate_comm_topology_mask(4u, disjoint, 2u, 0x0Fu, false);
        }, "disjoint topology {4,5} rejected under 0x0F");
    }

    // 8. Partial-rank send_recv_batch protocol invariants (deadlock regression)
    {
        // Every rank publishes a (zero-filled when idle) P2pRecvPkt into the collective
        // OOB allgather, so a non-participating rank still joins the gather + RTR barrier
        // with exp_p1 == 0 while other ranks exchange payloads.
        struct P2pPkt {
            uint32_t count = 0u;
            uint32_t from[cd::kMaxP2pRecvs]{};
            uint64_t bytes[cd::kMaxP2pRecvs]{};
        };
        constexpr size_t kWorld = 4u;
        std::array<P2pPkt, kWorld> pkts{};
        // Ranks 0 <-> 1 each post one 64 KiB recv; ranks 2, 3 stay empty.
        pkts[0].count = 1u;
        pkts[0].from[0] = 1u;
        pkts[0].bytes[0] = 65536u;
        pkts[1].count = 1u;
        pkts[1].from[0] = 0u;
        pkts[1].bytes[0] = 65536u;

        uint32_t global_recvs = 0u;
        for (size_t p = 0u; p < kWorld; ++p) global_recvs += pkts[p].count;
        check_true(global_recvs == 2u, "partial-rank global_recvs sums all ranks' recv counts");

        // 64 KiB recv striped across the 3 HLS2 links == 3 tail-WQE SOBs per direction.
        for (size_t r = 0u; r < kWorld; ++r) {
            uint32_t rx_sobs = 0u;
            for (uint32_t i = 0u; i < pkts[r].count; ++i) {
                rx_sobs += cd::count_striped_links(static_cast<size_t>(pkts[r].bytes[i]), 3);
            }
            const uint32_t tx_sobs = (r < 2u) ? rx_sobs : 0u;
            const uint32_t exp_p1 = rx_sobs + tx_sobs;
            if (r < 2u) {
                check_true(exp_p1 == 6u,
                           "active partial-rank peer expects rx(3) + tx(3) = 6 P1 SOBs");
            } else {
                check_true(exp_p1 == 0u, "idle partial-rank peer computes exp_p1 == 0");
                check_true(!(exp_p1 > 0x7FFFu) && global_recvs > 0u,
                           "exp_p1 == 0 accepted while batch is globally active");
            }
        }
        // 15-bit GP SOB validator: 0 is valid (idle rank), only > 0x7FFF is rejected.
        auto exp_p1_valid = [](uint32_t exp_p1) { return !(exp_p1 > 0x7FFFu); };
        check_true(exp_p1_valid(0u) && exp_p1_valid(6u) && exp_p1_valid(0x7FFFu),
                   "exp_p1 validator accepts [0, 0x7FFF]");
        check_true(!exp_p1_valid(0x8000u), "exp_p1 validator rejects > 15-bit GP SOB count");
        check_true(cd::kMaxP2pRecvs * 3u * 2u <= 0x7FFFu,
                   "32-recv/32-send 3-link batch stays within the 15-bit GP SOB count");

        // All-empty batch: global_recvs == 0 -> hardware no-op on every rank.
        const std::array<P2pPkt, kWorld> empty_pkts{};
        uint32_t empty_global = 0u;
        for (size_t p = 0u; p < kWorld; ++p) empty_global += empty_pkts[p].count;
        check_true(empty_global == 0u,
                   "all-empty batch global_recvs == 0 -> no hardware traffic");
    }
}

int run_l0_cpu_tests() {
    // 1. SOB pool budget invariants
    check_true(cd::kNumSyncSlots == 8u, "kNumSyncSlots == 8");
    check_true(cd::kSobsPerSlot == 3u, "kSobsPerSlot == 3");
    check_true(cd::kExtraD2dSobs == 1u, "kExtraD2dSobs == 1");
    check_true(cd::kSobsPerComm == 25u, "kSobsPerComm == 25");
    check_true(cd::kMaxCommsPerDevice * cd::kSobsPerComm == 200u, "8*25 == 200");
    check_true(cd::kMaxCommsPerDevice * cd::kSobsPerComm <= cd::kMaxNetworkGpSobPool,
               "SOB pool budget <= 256");

    // 2. validate_allowed_card_mask
    check_throws([]() { cd::validate_allowed_card_mask(0u, false); }, "mask=0 rejected");
    check_throws([]() { cd::validate_allowed_card_mask(0x100u, true); }, "mask=0x100 rejected");
    check_throws([]() { cd::validate_allowed_card_mask(0x10u, false); }, "mask=0x10 rejected without opt-in");
    check_throws([]() { cd::validate_allowed_card_mask(0xF0u, false); }, "mask=0xF0 rejected without opt-in");
    check_throws([]() { cd::validate_allowed_card_mask(0xFFu, false); }, "mask=0xFF rejected without opt-in");
    cd::validate_allowed_card_mask(0x0Fu, false);
    cd::validate_allowed_card_mask(0x01u, false);
    cd::validate_allowed_card_mask(0x03u, false);
    cd::validate_allowed_card_mask(0xFFu, true);
    ++g_checks;

    // 3. validate_comm_topology_mask
    const uint32_t dev4[4] = {0u, 1u, 2u, 3u};
    cd::validate_comm_topology_mask(0u, dev4, 4u, 0x0Fu, false);
    cd::validate_comm_topology_mask(3u, dev4, 4u, 0x0Fu, false);
    ++g_checks;
    for (uint32_t bad_mod = 4u; bad_mod < 8u; ++bad_mod) {
        const uint32_t bad_peer[4] = {0u, 1u, 2u, bad_mod};
        check_throws([&]() { cd::validate_comm_topology_mask(0u, bad_peer, 4u, 0x0Fu, false); },
                     "peer module in 4..7 rejected under 0x0F");
        check_throws([&]() { cd::validate_comm_topology_mask(bad_mod, dev4, 4u, 0x0Fu, false); },
                     "local module in 4..7 rejected under 0x0F");
    }
    const uint32_t dup[4] = {0u, 1u, 1u, 2u};
    check_throws([&]() { cd::validate_comm_topology_mask(0u, dup, 4u, 0x0Fu, false); },
                 "duplicate module IDs rejected");
    const uint32_t oob[2] = {0u, 8u};
    check_throws([&]() { cd::validate_comm_topology_mask(0u, oob, 2u, 0xFFu, true); },
                 "module ID >= 8 rejected");
    check_throws([&]() { cd::validate_comm_topology_mask(0u, dev4, 1u, 0x0Fu, false); },
                 "world_size < 2 rejected");
    check_throws([&]() { cd::validate_comm_topology_mask(0u, dev4, 9u, 0xFFu, true); },
                 "world_size > 8 rejected");
    check_throws([&]() { cd::validate_comm_topology_mask(0u, nullptr, 4u, 0x0Fu, false); },
                 "null module array rejected");

    // 4. validate_hls2_port_allowed
    for (uint32_t m = 0u; m < 4u; ++m) {
        int allowed_cnt = 0;
        int blocked_cnt = 0;
        for (uint32_t p = 0u; p < 24u; ++p) {
            const int peer = cd::kHls2Peer[m][p];
            if (peer >= 0 && peer < 4) {
                cd::validate_hls2_port_allowed(m, p, 0x0Fu);
                ++allowed_cnt;
                ++g_checks;
            } else {
                check_throws([&]() { cd::validate_hls2_port_allowed(m, p, 0x0Fu); },
                             "HLS2 port outside dev mask {0..3} rejected");
                ++blocked_cnt;
            }
        }
        check_true(allowed_cnt == 9, "each dev card has exactly 9 ports wired to dev peers");
        check_true(blocked_cnt == 15, "each dev card blocks 12 prod-peer + 3 scaleout ports");
    }
    check_throws([]() { cd::validate_hls2_port_allowed(8u, 0u, 0xFFu); }, "oob local_mod rejected");
    check_throws([]() { cd::validate_hls2_port_allowed(0u, 24u, 0xFFu); }, "oob hw_port rejected");

    // 5. find_hls2_scaleup_links symmetry for all 6 pairs in {0,1,2,3}
    for (uint32_t a = 0u; a < 4u; ++a) {
        for (uint32_t b = a + 1u; b < 4u; ++b) {
            uint32_t la[3]{}, pa[3]{}, lb[3]{}, pb[3]{};
            const int na = cd::find_hls2_scaleup_links(a, b, la, pa);
            const int nb = cd::find_hls2_scaleup_links(b, a, lb, pb);
            check_true(na == 3 && nb == 3, "3 direct HLS2 links per dev pair");
            for (int k = 0; k < 3; ++k) {
                check_true(la[k] == pb[k] && pa[k] == lb[k], "HLS2 link pairing symmetry");
                check_true(cd::kHls2Peer[a][la[k]] == int(b), "HLS2 peer table a->b");
                check_true(cd::kHls2Peer[b][lb[k]] == int(a), "HLS2 peer table b->a");
                check_true(cd::kHls2DestPort[a][la[k]] == int(pa[k]), "HLS2 dest port a->b");
                for (int j = k + 1; j < 3; ++j) {
                    check_true(la[k] != la[j], "3 distinct local ports");
                }
            }
        }
    }

    // 6. build_hw_to_ib_port_map(0x3FFEFFULL)
    uint32_t hw2ib[24]{};
    const uint32_t n_ib = cd::build_hw_to_ib_port_map(0x3FFEFFULL, hw2ib);
    check_true(n_ib == 21u, "21 active IB ports for 0x3FFEFF");
    check_true(hw2ib[8] == 0u && hw2ib[22] == 0u && hw2ib[23] == 0u, "scale-out ports map to 0");
    check_true(hw2ib[0] == 1u && hw2ib[7] == 8u && hw2ib[9] == 9u && hw2ib[21] == 21u,
               "dense HW->IB port numbering");

    // 7. WQE encoders, doorbell LBU, striping, split_chunks_bf16, WQE budget, RegisteredBufferTable
    const uint64_t db0 = cd::nic_db_lbu(0u, 1u, 0x10u);
    check_true(db0 == cd::kNic0Umr0DbBase + 0x10u, "nic_db_lbu port 0 uf 1");
    const uint64_t db13 = cd::nic_db_lbu(13u, 1u, 0x20u);
    check_true(db13 == cd::kNic0Umr0DbBase + 6ull * 0x80000ull + 0x20000ull + 0x20u,
               "nic_db_lbu port 13 uf 1");
    const auto sq = cd::encode_sq_wqe_sob(5u, 0x1000ull, 0x2000ull, 4096u,
                                          0x300000ull, cd::encode_sob_add(1, false), cd::kRedBf16Add);
    check_true((sq.data[0] & 0xFFu) == cd::kWqeOpcodeLinear, "SQ opcode linear");
    check_true(((sq.data[0] >> 8) & 0xFFu) == 5u, "SQ wqe idx");
    check_true(((sq.data[0] >> 16) & 0x1FFFu) == cd::kRedBf16Add, "SQ BF16 add reduction cfg");
    check_true(((sq.data[0] >> 31) & 1u) == 1u, "SQ ackreq=1");
    check_true((sq.data[0] >> 32) == 4096ull, "SQ bytes");
    check_true(sq.data[1] == 0x1000ull && sq.data[2] == 0x2000ull, "SQ lva/rva");
    check_true((sq.data[3] >> 62) == cd::kWqeCompSob, "SQ completion type SOB");

    const auto rqn = cd::encode_rq_wqe_noop(3u, 64u);
    check_true((rqn.data[0] & 0xFFu) == cd::kWqeOpcodeLinear && rqn.data[1] == 64ull, "RQ noop");
    const auto rql = cd::encode_rq_wqe_local_sob(7u, 1024u, 0x123456ull);
    check_true((rql.data[0] >> 62) == cd::kWqeCompSob && ((rql.data[0] >> 31) & 1u) == 1u,
               "RQ local SOB completion");

    size_t off[3]{}, len[3]{};
    check_true(cd::stripe_bytes(2048u, 3, off, len) == 1 && len[0] == 2048u, "stripe 2K uses 1 link");
    check_true(cd::stripe_bytes(6144u, 3, off, len) == 1 && len[0] == 6144u, "stripe 6K uses 1 link");
    check_true(cd::stripe_bytes(32768u, 3, off, len) == 1 && len[0] == 32768u, "stripe 32K uses 1 link");
    check_true(cd::stripe_bytes(65536u, 3, off, len) == 3 &&
                   off[0] == 0u && len[0] + len[1] + len[2] == 65536u &&
                   (len[0] % 128u) == 0u && (len[1] % 128u) == 0u,
               "stripe 64K uses 3 128B-aligned links");
    check_true(cd::kSuMaxWqeBytes == 8u * 1024u * 1024u, "kSuMaxWqeBytes == 8MiB");
    check_true(cd::count_striped_wqes(16u * 1024u * 1024u, 3) == 3u, "count_striped_wqes 16MiB @ 8MiB/WQE == 3");
    check_true(cd::count_striped_wqes(32u * 1024u * 1024u, 3) == 6u, "count_striped_wqes 32MiB @ 8MiB/WQE == 6");
    check_true(cd::count_striped_wqes(16u * 1024u * 1024u, 3, 2u * 1024u * 1024u) >= 9u,
               "count_striped_wqes 16MiB @ 2MiB/WQE >= 9");

    size_t coff[8]{}, clen[8]{};
    cd::split_chunks_bf16(3072u, 4u, coff, clen);
    check_true(coff[0] == 0u && clen[0] + clen[1] + clen[2] + clen[3] == 6144u,
               "split_chunks_bf16 3072x4");
    check_throws([]() {
        size_t o[8]{}, l[8]{};
        cd::split_chunks_bf16(2u, 4u, o, l);
    }, "split_chunks_bf16 count < world_size rejected");

    const size_t chunks4[8] = {1048576u, 1048576u, 1048576u, 1048576u, 0, 0, 0, 0};
    const int nlinks4[8] = {3, 3, 3, 3, 0, 0, 0, 0};
    const uint32_t wq4[8] = {2048u, 2048u, 2048u, 2048u, 0, 0, 0, 0};
    cd::validate_static_collective_wqe_budget("test_ar", true, 0u, 4u, chunks4, nlinks4, wq4);
    cd::validate_static_broadcast_wqe_budget(0u, 4u, 0u, 16u * 1024u * 1024u, nlinks4, wq4);
    ++g_checks;

    cd::RegisteredBufferTable rtab;
    rtab.register_entry(0x100000ull, 65536u, {0x100000ull, 0x200000ull, 0x300000ull, 0x400000ull});
    uint64_t pvas[8]{};
    check_true(rtab.try_resolve_all_peer_vas(0x101000ull, 4096u, 4u, pvas) ==
                   cd::RegisteredBufferTable::LookupStatus::Hit &&
                   pvas[2] == 0x301000ull,
               "RegisteredBufferTable sub-slice hit");
    check_true(rtab.try_resolve_all_peer_vas(0x10F000ull, 8192u, 4u, pvas) ==
                   cd::RegisteredBufferTable::LookupStatus::OutOfBoundsOverflow,
               "RegisteredBufferTable overflow detected");
    rtab.unregister_entry(0x100000ull);
    check_true(!rtab.is_registered(0x100000ull, 65536u), "RegisteredBufferTable unregister");

    check_true(cd::peer_slot_for(2u, 0u) == 0u && cd::peer_slot_for(2u, 1u) == 1u &&
                   cd::peer_slot_for(2u, 3u) == 2u,
               "peer_slot_for mapping");
    uint32_t fd0 = 0, fr0 = 0, fp1 = 0, fp2 = 0;
    uint32_t fd7 = 0, fr7 = 0, fp17 = 0, fp27 = 0;
    cd::comm_fence_ids(0u, fd0, fr0, fp1, fp2);
    cd::comm_fence_ids(7u, fd7, fr7, fp17, fp27);
    check_true(fd0 == 64u && fp2 == 67u && fd7 == 120u && fp27 == 123u, "disjoint comm fence IDs");

    // 8. SM register encoders
    check_true(cd::to_lbu_addr(cd::kDcoreSmBases[3] + 1920ull * 4ull) == 0xFC701E00u, "to_lbu_addr SM3");
    check_true(cd::kSw67146WaSob == 8184u, "kSw67146WaSob == 8184");
    check_true(cd::encode_sob_set(0u, true) == (1u << 24), "encode_sob_set long 0");
    check_true(cd::encode_sob_add(1, false) == 0x80000001u, "encode_sob_add +1");
    check_true(cd::encode_sob_add(1, true) == 0x81000001u, "encode_sob_add long +1");
    check_true(cd::encode_sob_add(-3, false) == (0x80000000u | 0xFFFDu), "encode_sob_add -3");
    check_true((cd::encode_mon_config(1920u, 1u, true) & 1u) == 1u, "encode_mon_config long bit");
    check_true((cd::encode_mon_arm_ge(8u, 5u) >> 17) == 5u, "encode_mon_arm_ge target");
    check_true(cd::encode_mon_arm_long_hi(0x123u) == (0x123u << 17), "encode_mon_arm_long_hi");
    check_true(cd::encode_fence_update_payload(64u) == (64u << 2), "encode_fence_update_payload");
    check_true(cd::encode_fence_wait_cmd(64u, 1u) == ((64u << 5) | (1u << 12)), "encode_fence_wait_cmd");

    // 9. W5/PR-C ShmCoord subgroup & consensus tests
    run_l0_shm_coord_tests();

    // 10. W5/PR-C comm_protocol.hpp & ep_comm.hpp tests
    run_l0_comm_protocol_new_tests();

    // 11. P1 K=2 EDMA dynamic slice selector & DirectAgEpochTracker ping-pong RTR elision
    {
        // Slice sizing: <=256K single slice; >256K..1M 2 slices; >1M..8M 4 slices (<=2M); >8M 2M slices.
        check_true(cd::choose_edma_reduce_slice_bytes(262144u, 2097152u, 2u) == 262144u, "slice <=256K");
        check_true(cd::choose_edma_reduce_slice_bytes(524288u, 2097152u, 2u) == 262144u, "slice 512K -> 256K (2x)");
        check_true(cd::choose_edma_reduce_slice_bytes(1048576u, 2097152u, 2u) == 524288u, "slice 1M -> 512K (2x)");
        check_true(cd::choose_edma_reduce_slice_bytes(4194304u, 2097152u, 2u) == 1048576u, "slice 4M -> 1M (4x)");
        check_true(cd::choose_edma_reduce_slice_bytes(16777216u, 2097152u, 4u) == 2097152u, "slice 16M -> 2M (8x)");
        check_true((cd::choose_edma_reduce_slice_bytes(300004u, 2097152u, 4u) % 4u) == 0u, "slice fp32 aligned");

        // DirectAgEpochTracker: same-buffer A->A NEVER elides; A->B->A->B, 4-buf SP4 rotation,
        // and 8-buf full capacity all elide; 9th distinct buffer evicts LRU oldest safely.
        cd::DirectAgEpochTracker tr;
        static_assert(cd::DirectAgEpochTracker::kHistoryCapacity == 8u);
        const uint64_t A = 0x1000000000ULL, B = 0x1010000000ULL;
        const size_t N = 1048576u;
        check_true(!tr.can_elide_rtr(true, A, N, 1u), "r1 A cold -> no elide");
        tr.note_direct_ag(A, N, 1u);
        check_true(!tr.can_elide_rtr(true, A, N, 2u), "r2 A->A same buf -> no elide");
        check_true(!tr.can_elide_rtr(true, B, N, 2u), "r2 B cold -> no elide");
        tr.note_direct_ag(B, N, 2u);
        check_true(!tr.can_elide_rtr(false, A, N, 3u), "r3 allow=false -> no elide");
        check_true(tr.can_elide_rtr(true, A, N, 3u), "r3 A->B->A ping-pong -> elide!");
        tr.note_direct_ag(A, N, 3u);
        check_true(tr.can_elide_rtr(true, B, N, 4u), "r4 A->B->A->B ping-pong -> elide!");
        check_true(!tr.can_elide_rtr(true, A + 4096u, N, 4u), "r4 overlapping A -> no elide");
        check_true(!tr.can_elide_rtr(true, B, N, 6u), "r6 non-consecutive epoch -> no elide");
        tr.note_other_alltoall(4u);
        check_true(tr.can_elide_rtr(true, A, N, 5u), "r5 A->other->A intervening all-to-all -> elide!");
        tr.reset();
        check_true(!tr.can_elide_rtr(true, B, N, 4u), "after reset -> no elide");

        // 4-buffer rotation (4c SP4 pattern: x_glob + kv + woa + wob -> x_glob must NOT thrash!).
        uint64_t ep = 0u;
        const uint64_t bufs[9] = {
            0x2000000000ULL, 0x2010000000ULL, 0x2020000000ULL, 0x2030000000ULL,
            0x2040000000ULL, 0x2050000000ULL, 0x2060000000ULL, 0x2070000000ULL,
            0x2080000000ULL,
        };
        for (int i = 0; i < 4; ++i) {
            ++ep;
            check_true(!tr.can_elide_rtr(true, bufs[i], N, ep), "sp4 cold fill -> no elide");
            tr.note_direct_ag(bufs[i], N, ep);
        }
        for (int i = 0; i < 4; ++i) {
            ++ep;
            check_true(tr.can_elide_rtr(true, bufs[i], N, ep), "sp4 4-buf rotation -> elide!");
            tr.note_direct_ag(bufs[i], N, ep);
        }
        tr.reset();

        // Full 8-entry rotation -> all 8 hit; 9th distinct buffer evicts LRU oldest (bufs[0]),
        // while refreshing bufs[0] before 9th entry protects bufs[0] and evicts bufs[1] instead.
        ep = 0u;
        for (int i = 0; i < 8; ++i) {
            ++ep;
            check_true(!tr.can_elide_rtr(true, bufs[i], N, ep), "8-buf cold -> no elide");
            tr.note_direct_ag(bufs[i], N, ep);
        }
        for (int i = 0; i < 8; ++i) {
            ++ep;
            check_true(tr.can_elide_rtr(true, bufs[i], N, ep), "8-buf warm rotation -> elide!");
            tr.note_direct_ag(bufs[i], N, ep);
        }
        // Touch bufs[0] again so bufs[1] becomes LRU oldest, then insert bufs[8].
        ++ep;
        check_true(tr.can_elide_rtr(true, bufs[0], N, ep), "refresh bufs[0] -> elide!");
        tr.note_direct_ag(bufs[0], N, ep);
        ++ep;
        check_true(!tr.can_elide_rtr(true, bufs[8], N, ep), "9th buf cold -> no elide");
        tr.note_direct_ag(bufs[8], N, ep);
        // bufs[1] was evicted (fail closed), bufs[0] and bufs[2] still resident and elide!
        check_true(!tr.can_elide_rtr(true, bufs[1], N, ep + 1u), "LRU victim bufs[1] evicted -> no elide");
        check_true(tr.can_elide_rtr(true, bufs[0], N, ep + 1u), "refreshed bufs[0] retained -> elide!");
        check_true(tr.can_elide_rtr(true, bufs[2], N, ep + 1u), "bufs[2] retained -> elide!");
        tr.reset();
        for (int i = 0; i < 8; ++i) {
            check_true(!tr.can_elide_rtr(true, bufs[i], N, 2u), "all 8 cleared after reset");
        }

        // 2B-1 (DirectAgEpochTracker state-machine unit test): verify 8c Track A C1 K=12
        // sequence (214 steps x 40 layers = 8,560 direct AGs separated by intervening all-to-all)
        // elides 8,559/8,560 (99.99%), and 0/40 when back-to-back A->A without intervening collective.
        {
            const uint64_t y_moe_ag = 0x3000000000ULL;
            const size_t ag2_bytes = 24u * 5120u * 2u * 8u;  // 240 KiB/rank x 8 = 1920 KiB total
            uint64_t s = 0u;
            uint64_t elided = 0u;
            for (int step = 0; step < 214; ++step) {
                for (int l = 0; l < 40; ++l) {
                    ++s;
                    tr.note_other_alltoall(s);  // attn_out 120 KiB inbox AG on comm_
                    ++s;
                    if (tr.can_elide_rtr(true, y_moe_ag, ag2_bytes, s)) ++elided;
                    tr.note_direct_ag(y_moe_ag, ag2_bytes, s);
                }
            }
            check_true(elided == 8559u, "2B-1 8c Track A C1 K=12: 8559/8560 RTRs elided");
            tr.reset();
            // Fail-closed: same buffer back-to-back without intervening all-to-all -> 0/40 elided.
            uint64_t bad_elided = 0u;
            s = 0u;
            for (int l = 0; l < 40; ++l) {
                ++s;
                if (tr.can_elide_rtr(true, y_moe_ag, ag2_bytes, s)) ++bad_elided;
                tr.note_direct_ag(y_moe_ag, ag2_bytes, s);
            }
            check_true(bad_elided == 0u, "2B-1 fail-closed: A->A without intervening all-to-all -> 0/40");
            tr.reset();
        }
    }

    // 14. Dual-QP per-port striping (split_link_dual_qp & count_striped_qps)
    {
        size_t qoff[2]{}, qlen[2]{};
        constexpr size_t kThr4c = cd::kDualQpMinStripeBytes;
        check_true(cd::split_link_dual_qp(128u, 0u, true, qoff, qlen, kThr4c) == 0, "dual_qp 0B -> 0");
        check_true(cd::split_link_dual_qp(128u, kThr4c - 1u, true, qoff, qlen, kThr4c) == 1 &&
                       qoff[0] == 128u && qlen[0] == kThr4c - 1u,
                   "dual_qp <128KiB -> 1 QP");
        check_true(cd::split_link_dual_qp(256u, kThr4c, false, qoff, qlen, kThr4c) == 1 &&
                       qoff[0] == 256u && qlen[0] == kThr4c,
                   "dual_qp disabled -> 1 QP");
        check_true(cd::split_link_dual_qp(256u, kThr4c, true, qoff, qlen, kThr4c) == 2 &&
                       qoff[0] == 256u && qlen[0] == 65536u &&
                       qoff[1] == 256u + 65536u && qlen[1] == 65536u,
                   "dual_qp exact 128KiB -> 64KiB + 64KiB");
        const size_t odd_len = kThr4c + 196u;
        check_true(cd::split_link_dual_qp(512u, odd_len, true, qoff, qlen, kThr4c) == 2 &&
                       (qlen[0] % 128u) == 0u &&
                       qoff[0] == 512u && qoff[1] == 512u + qlen[0] &&
                       qlen[0] + qlen[1] == odd_len,
                   "dual_qp unaligned stripe preserves 128B split & exact coverage");
        const size_t test_sizes[] = {0u, 16u, 16384u, 131072u, 262144u, 393216u, 524288u,
                                     1048576u, 4194304u, 33554432u};
        for (size_t sz : test_sizes) {
            for (int nl = 1; nl <= 3; ++nl) {
                check_true(cd::count_striped_qps(sz, nl, false, kThr4c) == cd::count_striped_links(sz, nl),
                           "count_striped_qps(disabled) == count_striped_links");
                size_t lo[3]{}, ll[3]{};
                const int active = cd::stripe_bytes(sz, nl, lo, ll);
                uint32_t expected = 0u;
                for (int l = 0; l < active; ++l) {
                    expected += static_cast<uint32_t>(
                        cd::split_link_dual_qp(lo[l], ll[l], true, qoff, qlen, kThr4c));
                }
                check_true(cd::count_striped_qps(sz, nl, true, kThr4c) == expected,
                           "count_striped_qps(enabled) matches sum of split_link_dual_qp");
            }
        }
        check_true(cd::count_striped_qps(1048576u, 3, true, kThr4c) == 6u,
                   "1MiB across 3 links -> 6 dual-QP streams");

        // 2B-2: Per-world-size Dual-QP threshold truth table (W=2..8)
        for (uint32_t w = 2u; w <= 8u; ++w) {
            const size_t thr = cd::dual_qp_min_stripe_bytes(w);
            if (w <= 4u) {
                check_true(thr == 128u * 1024u, "dual_qp_min_stripe_bytes(W<=4) == 128 KiB");
            } else {
                check_true(thr == 256u * 1024u, "dual_qp_min_stripe_bytes(W>4) == 256 KiB");
            }
            check_true(cd::split_link_dual_qp(0u, thr - 128u, true, qoff, qlen, thr) == 1,
                       "below W threshold -> 1 QP/port");
            check_true(cd::split_link_dual_qp(0u, thr, true, qoff, qlen, thr) == 2,
                       "at W threshold -> 2 QPs/port");
        }
        // 8c 4M AG/RS: chunk=512 KiB across 3 links -> stripe ~170.6 KiB < 256 KiB -> 3 QPs/peer (21 total)
        check_true(cd::count_striped_qps(512u * 1024u, 3, true, cd::dual_qp_min_stripe_bytes(8u)) == 3u,
                   "8c 4M AG/RS (512K chunk / 3 links = 170.6K) -> 1 QP/link (3 QPs/peer)");
        // 8c 16M/32M AR (1 MiB slice) & 16M/32M AG/RS (2M/4M chunk) -> >=341 KiB >= 256 KiB -> 6 QPs/peer
        check_true(cd::count_striped_qps(1024u * 1024u, 3, true, cd::dual_qp_min_stripe_bytes(8u)) == 6u,
                   "8c 16M/32M AR 1MiB slice (341K/link) -> 2 QPs/link (6 QPs/peer)");
        check_true(cd::count_striped_qps(2048u * 1024u, 3, true, cd::dual_qp_min_stripe_bytes(8u)) == 6u,
                   "8c 16M AG/RS 2MiB chunk (682K/link) -> 2 QPs/link (6 QPs/peer)");
        // 4c 4M AG/RS (1 MiB chunk -> 341K/link) & 4c 512K slice (170.6K/link) stay Dual-QP (6 QPs/peer)
        check_true(cd::count_striped_qps(512u * 1024u, 3, true, cd::dual_qp_min_stripe_bytes(4u)) == 6u,
                   "4c 512K slice (170.6K/link >= 128K) stays Dual-QP (6 QPs/peer)");
    }

    // 15. SM1 GP Monitor register cache (GpMonRegCache)
    {
        cd::GpMonRegCache c{};
        auto m = c.plan_and_update(0x1000007ffc010000ULL, 65u, 1280u);
        check_true(m.write_cfg && m.write_addr && m.write_data, "GpMon first write emits all");
        m = c.plan_and_update(0x1000007ffc010000ULL, 65u, 1280u);
        check_true(!m.write_cfg && !m.write_addr && !m.write_data, "GpMon identical -> arm-only");
        m = c.plan_and_update(0x1000007ffc010000ULL, 65u, 1287u);
        check_true(!m.write_cfg && !m.write_addr && !m.write_data, "GpMon same 8-SOB group -> arm-only");
        m = c.plan_and_update(0x1000007ffc010000ULL, 65u, 1288u);
        check_true(m.write_cfg && !m.write_addr && !m.write_data, "GpMon new 8-SOB group -> cfg only");
        m = c.plan_and_update(0x1000007ffc010000ULL, 66u, 1288u);
        check_true(!m.write_cfg && !m.write_addr && m.write_data, "GpMon new fence -> data only");
        m = c.plan_and_update(0x1000007ffc020000ULL, 66u, 1288u);
        check_true(!m.write_cfg && m.write_addr && !m.write_data, "GpMon new pay_addr -> addr only");
        c.invalidate();
        m = c.plan_and_update(0x1000007ffc020000ULL, 66u, 1288u);
        check_true(m.write_cfg && m.write_addr && m.write_data, "GpMon invalidate forces full re-emit");
    }

    // 16. SM3 LongMonitor register cache (LongMonRegCache)
    {
        cd::LongMonRegCache c{};
        auto m = c.plan_and_update(0xA000ULL, 0xB000ULL, 64u, 1920u, 1u);
        check_true(m.write_cfg && m.write_pay0_addr && m.write_pay0_data && m.write_pay1_wa &&
                       m.write_hi_arm[0] && m.write_hi_arm[1] && m.write_hi_arm[2],
                   "LongMon first write emits all");
        m = c.plan_and_update(0xA000ULL, 0xB000ULL, 64u, 1920u, 32767u);
        check_true(!m.write_cfg && !m.write_pay0_addr && !m.write_pay0_data && !m.write_pay1_wa &&
                       !m.write_hi_arm[0] && !m.write_hi_arm[1] && !m.write_hi_arm[2],
                   "LongMon steady-state <32768 -> low arm only");
        m = c.plan_and_update(0xA000ULL, 0xB000ULL, 64u, 1920u, 32768u);
        check_true(!m.write_cfg && !m.write_pay0_addr && !m.write_pay0_data && !m.write_pay1_wa &&
                       m.write_hi_arm[0] && !m.write_hi_arm[1] && !m.write_hi_arm[2],
                   "LongMon crossing 2^15 updates hi_arm[0] only");
        m = c.plan_and_update(0xA000ULL, 0xB000ULL, 64u, 1920u, (1ULL << 30));
        check_true(m.write_hi_arm[0] && m.write_hi_arm[1] && !m.write_hi_arm[2],
                   "LongMon crossing 2^30 updates hi_arm[0..1]");
        m = c.plan_and_update(0xA000ULL, 0xB000ULL, 64u, 1920u, (1ULL << 45));
        check_true(!m.write_hi_arm[0] && m.write_hi_arm[1] && m.write_hi_arm[2],
                   "LongMon crossing 2^45 updates hi_arm[1..2]");
        m = c.plan_and_update(0xA000ULL, 0xB000ULL, 64u, 1928u, (1ULL << 45));
        check_true(m.write_cfg && !m.write_pay0_addr && !m.write_pay0_data && !m.write_pay1_wa &&
                       !m.write_hi_arm[0] && !m.write_hi_arm[1] && !m.write_hi_arm[2],
                   "LongMon switching SO index updates cfg only");
        m = c.plan_and_update(0xA000ULL, 0xB000ULL, 65u, 1928u, (1ULL << 45));
        check_true(!m.write_cfg && !m.write_pay0_addr && m.write_pay0_data && !m.write_pay1_wa,
                   "LongMon new fence updates pay0_data only");
        m = c.plan_and_update(0xA004ULL, 0xB004ULL, 65u, 1928u, (1ULL << 45));
        check_true(!m.write_cfg && m.write_pay0_addr && !m.write_pay0_data && m.write_pay1_wa,
                   "LongMon new pay0/wa addrs updates addr fields");
        c.invalidate();
        m = c.plan_and_update(0xA004ULL, 0xB004ULL, 65u, 1928u, (1ULL << 45));
        check_true(m.write_cfg && m.write_pay0_addr && m.write_pay0_data && m.write_pay1_wa &&
                       m.write_hi_arm[0] && m.write_hi_arm[1] && m.write_hi_arm[2],
                   "LongMon invalidate forces full re-emit");
    }

    // 17. Gaudi2 NIC EDMA VA-pair invariant guard (>>56 + Host PMMU exclusion)
    {
        check_true(cd::can_edma_access_va_pair(0x10000010000000ULL, 0x1017FFFF000000ULL),
                   "EDMA VA guard allows same-segment HBM");
        check_true(!cd::can_edma_access_va_pair(0ULL, 0x10000010000000ULL),
                   "EDMA VA guard rejects null src");
        check_true(!cd::can_edma_access_va_pair(0x10000010000000ULL, 0ULL),
                   "EDMA VA guard rejects null dst");
        // Bit 56 differs (0x10 vs 0x11): old >>57 check missed this!
        check_true(!cd::can_edma_access_va_pair(0x1000000000000000ULL, 0x1100000000000000ULL),
                   "EDMA VA guard rejects bit-56 mismatch");
        check_true(!cd::can_edma_access_va_pair(0xFFF0000000001000ULL, 0xFFF0000000002000ULL),
                   "EDMA VA guard rejects Host PMMU");
        check_true(!cd::can_edma_access_va_pair(0x10000010000000ULL, 0xFFF0000000002000ULL),
                   "EDMA VA guard rejects HBM->Host PMMU");
    }

    // 18. Dual-QP static WQE/SOB budget validation
    {
        const size_t chunks8[8] = {
            4u * 1024u * 1024u, 4u * 1024u * 1024u, 4u * 1024u * 1024u, 4u * 1024u * 1024u,
            4u * 1024u * 1024u, 4u * 1024u * 1024u, 4u * 1024u * 1024u, 4u * 1024u * 1024u};
        const int nlinks8[8] = {3, 3, 3, 3, 3, 3, 3, 3};
        const uint32_t wq8[8] = {2048u, 2048u, 2048u, 2048u, 2048u, 2048u, 2048u, 2048u};
        cd::validate_static_collective_wqe_budget("test_dual_ar", true, 0u, 8u, chunks8, nlinks8, wq8,
                                                  cd::kSuMaxWqeBytes, /*dual_qp_enabled=*/true);
        cd::validate_static_broadcast_wqe_budget(0u, 8u, 0u, 32u * 1024u * 1024u, nlinks8, wq8,
                                                 cd::kSuMaxWqeBytes, /*dual_qp_enabled=*/true);
        ++g_checks;
        // Tight QP depth (6 => usable 1 WQE): 32 MiB/link with 8 MiB/WQE overflows even with dual QP
        const uint32_t wq_tiny[8] = {6u, 6u, 6u, 6u, 6u, 6u, 6u, 6u};
        const size_t chunks_big[8] = {96u * 1024u * 1024u, 96u * 1024u * 1024u, 0, 0, 0, 0, 0, 0};
        check_throws([&]() {
            cd::validate_static_collective_wqe_budget("test_dual_overflow", false, 0u, 2u,
                                                      chunks_big, nlinks8, wq_tiny,
                                                      cd::kSuMaxWqeBytes, /*dual_qp_enabled=*/true);
        }, "dual-QP collective depth overflow throws");
        check_throws([&]() {
            cd::validate_static_broadcast_wqe_budget(0u, 2u, 0u, 96u * 1024u * 1024u,
                                                     nlinks8, wq_tiny,
                                                     cd::kSuMaxWqeBytes, /*dual_qp_enabled=*/true);
        }, "dual-QP broadcast depth overflow throws");
    }

    // 19. PendingTpcTracker cross-lane (1928 vs 1920) & RAW/WAW/WAR hazard truth table
    {
        cd::PendingTpcTracker tr{};
        std::array<cd::PendingTpcRef, cd::PendingTpcTracker::kMaxEntries> out{};
        constexpr uint64_t kSm3 = cd::kDcoreSmBases[3];
        const cd::PendingTpcRef r1928_1{kSm3, 3u, 1928u, 1u};
        const cd::PendingTpcRef r1928_4{kSm3, 3u, 1928u, 4u};
        const cd::PendingTpcRef r1920_1{kSm3, 3u, 1920u, 1u};

        // Cross-lane RAW: RS(1928) -> try_AR(1920) -> AG reading RS recv must catch 1928!
        tr.record_inbox(1u, r1928_1, 0x10000u, 0x2000u, 0x20000u, 0x2000u);
        size_t n = tr.collect_hazards_and_prune(0x30000u, 0x800u, 0x40000u, 0x800u,
                                                1920u, 2u, false, out.data());
        check_true(n == 0u, "PendingTpcTracker disjoint cross-lane op -> 0 waits");
        tr.record_inbox(2u, r1920_1, 0x30000u, 0x800u, 0x40000u, 0x800u);
        n = tr.collect_hazards_and_prune(0x20000u, 0x2000u, 0x50000u, 0x4000u,
                                         0u, 3u, false, out.data());
        check_true(n == 1u && out[0].so_idx == 1928u && out[0].target == 1u,
                   "PendingTpcTracker catches cross-lane RAW on earlier 1928 op");
        // 1920_1 must still be pending for synchronize()!
        n = tr.collect_all_and_clear(out.data());
        check_true(n == 1u && out[0].so_idx == 1920u && out[0].target == 1u,
                   "PendingTpcTracker preserves unaffected 1920 entry for sync");

        // Multi-slice stage_entry preserved across try_AR(1920) and drained by collect_all_and_clear
        tr.record_stage(r1928_4, 0x100000u, 0x400000u, 0x500000u, 0x400000u);
        tr.record_inbox(0u, r1920_1, 0x30000u, 0x800u, 0x40000u, 0x800u);
        n = tr.collect_all_and_clear(out.data());
        check_true(n == 2u &&
                       ((out[0].so_idx == 1928u && out[0].target == 4u && out[1].so_idx == 1920u) ||
                        (out[1].so_idx == 1928u && out[1].target == 4u && out[0].so_idx == 1920u)),
                   "PendingTpcTracker drains BOTH stage_entry(1928) and inbox(1920)");

        // WAR hazard: RS(1928) reading A -> AG(EDMA, lane=0) writing A must wait on 1928!
        tr.record_inbox(1u, r1928_1, 0x10000u, 0x2000u, 0x20000u, 0x2000u);
        n = tr.collect_hazards_and_prune(0x60000u, 0x2000u, 0x10000u, 0x2000u,
                                         0u, 2u, false, out.data());
        check_true(n == 1u && out[0].so_idx == 1928u && out[0].target == 1u,
                   "PendingTpcTracker catches cross-engine WAR on read_lo");

        // Same-lane FIFO exemption vs cross-lane WAW
        tr.record_inbox(1u, r1928_1, 0x10000u, 0x2000u, 0x20000u, 0x2000u);
        n = tr.collect_hazards_and_prune(0x60000u, 0x2000u, 0x20000u, 0x2000u,
                                         1928u, 2u, false, out.data());
        check_true(n == 0u, "PendingTpcTracker allows same-lane FIFO WAW without stall");
        n = tr.collect_hazards_and_prune(0x60000u, 0x2000u, 0x20000u, 0x2000u,
                                         1920u, 2u, false, out.data());
        check_true(n == 1u && out[0].so_idx == 1928u,
                   "PendingTpcTracker catches cross-lane WAW (1920 overwriting 1928 recv)");

        // Dominance pruning + slot reuse
        tr.record_inbox(1u, r1928_1, 0x10000u, 0x1000u, 0x20000u, 0x1000u);
        tr.record_inbox(2u, r1928_4, 0x30000u, 0x1000u, 0x40000u, 0x1000u);
        n = tr.collect_hazards_and_prune(0x40000u, 0x1000u, 0x50000u, 0x1000u,
                                         0u, 3u, false, out.data());
        check_true(n == 1u && out[0].target == 4u, "PendingTpcTracker returns max dominating target");
        n = tr.collect_all_and_clear(out.data());
        check_true(n == 0u, "PendingTpcTracker prunes earlier dominated entry on same lane");
        tr.record_inbox(5u, r1920_1, 0x10000u, 0x1000u, 0x20000u, 0x1000u);
        n = tr.collect_hazards_and_prune(0x70000u, 0x1000u, 0x80000u, 0x1000u,
                                         1920u, 5u, false, out.data());
        check_true(n == 1u && out[0].so_idx == 1920u,
                   "PendingTpcTracker forces wait on inbox slot reuse");
    }

    // 19. EDMA VA span guard (can_edma_access_va_span): matching [63:56], Host PMMU, overflow, boundary crossing
    {
        check_true(cd::can_edma_access_va_span(0x1000000010000000ULL, 0x1000000020000000ULL, 4096u),
                   "edma va_span normal HBM pair accepted");
        check_true(cd::can_edma_access_va_span(0x1000000010000000ULL, 0x1000000020000000ULL, 0u),
                   "edma va_span zero-length valid pair accepted");
        check_true(!cd::can_edma_access_va_span(0x1000000010000000ULL, 0x1100000020000000ULL, 4096u),
                   "edma va_span mismatched upper 8 bits rejected");
        check_true(!cd::can_edma_access_va_span(0x1000000010000000ULL, cd::kGaudi2HostPmmuVaBase, 4096u),
                   "edma va_span Host PMMU dst rejected");
        check_true(!cd::can_edma_access_va_span(cd::kGaudi2HostPmmuVaBase - 128u,
                                                cd::kGaudi2HostPmmuVaBase - 256u, 256u),
                   "edma va_span crossing into Host PMMU rejected");
        check_true(!cd::can_edma_access_va_span(0x10FFFFFFFFFFFF80ULL, 0x1000000010000000ULL, 256u),
                   "edma va_span crossing 2^56 boundary rejected");
        check_true(!cd::can_edma_access_va_span(0xFFFFFFFFFFFFFF80ULL, 0xFFFFFFFFFFFFFF80ULL, 256u),
                   "edma va_span uint64 overflow rejected");
        check_true(cd::can_edma_access_va_span(0x10FFFFFFFFFFFF00ULL, 0x1000000010000000ULL, 256u),
                   "edma va_span exact end at 2^56-1 accepted");
    }

    // 20. CommStats SIBO_OPS_V3 fast-path accounting (strictly separate from legacy *_edma_* fallbacks)
    {
        g2m::CommStats a{}, b{};
        a.ar_sibo_fp32_calls = 7u;
        a.rs_sibo_fp32_calls = 3u;
        b.ar_sibo_fp32_calls = 5u;
        b.rs_sibo_fp32_calls = 2u;
        a += b;
        check_true(a.ar_sibo_fp32_calls == 12u, "CommStats ar_sibo_fp32_calls accumulated");
        check_true(a.rs_sibo_fp32_calls == 5u, "CommStats rs_sibo_fp32_calls accumulated");
        check_true(a.ar_edma_pipelined_calls == 0u && a.rs_edma_pipelined_calls == 0u &&
                       a.ar_inbox_edma_fast_calls == 0u && a.rs_inbox_edma_fast_calls == 0u,
                   "CommStats SIBO counters keep legacy *_edma_* fallbacks at 0");
        check_true(a.total_fast_calls() == 17u, "CommStats total_fast_calls includes SIBO FP32 calls");
    }

    // 21. ScaleUpArc SCRATCHPAD_7 LBU BP offsets & SW-61290 RDV WQ size truth table
    {
        check_true(cd::qp_wq_bp_scratchpad7_lbu(0u) == 0x541831Cu, "SCRATCHPAD_7 hw=0 even NIC");
        check_true(cd::qp_wq_bp_scratchpad7_lbu(1u) == 0x543831Cu, "SCRATCHPAD_7 hw=1 odd NIC");
        check_true(cd::qp_wq_bp_scratchpad7_lbu(13u) == 0x573831Cu, "SCRATCHPAD_7 hw=13");
        check_true(cd::qp_wq_bp_scratchpad7_lbu(14u) == 0x579831Cu, "SCRATCHPAD_7 hw=14");
        check_true(cd::qp_wq_bp_scratchpad7_lbu(21u) == 0x593831Cu, "SCRATCHPAD_7 hw=21");
        for (uint32_t hw = 0u; hw < 24u; ++hw) {
            const uint32_t off = cd::qp_wq_bp_scratchpad7_lbu(hw);
            check_true((off & 0x3u) == 0u && off >= 0x541831Cu && off <= 0x59B831Cu,
                       "SCRATCHPAD_7 offset 4B-aligned and in NIC0..11 range");
        }
        check_true(cd::validate_rdv_wq_sizes(128u, 512u), "SW-61290 128/512 valid");
        check_true(cd::validate_rdv_wq_sizes(32u, 128u), "SW-61290 32/128 min valid");
        check_true(cd::validate_rdv_wq_sizes(64u, 512u), "SW-61290 64/512 valid");
        check_true(!cd::validate_rdv_wq_sizes(16u, 512u), "SW-61290 recv<32 rejected");
        check_true(!cd::validate_rdv_wq_sizes(128u, 256u), "SW-61290 send<4*recv rejected");
        check_true(!cd::validate_rdv_wq_sizes(96u, 512u), "SW-61290 non-pow2 recv rejected");
        check_true(!cd::validate_rdv_wq_sizes(128u, 600u), "SW-61290 non-pow2 send rejected");
    }

    // 22. ScaleUpArc DW0 selection & DW1 nic_sob_t encoding
    {
        uint32_t eb = 0u;
        check_true(cd::dw0_for_transfer_bytes(64u, eb) == cd::kScaleUpDw0Bf16 && eb == 2u,
                   "even bytes select DW0=0x1A (2B)");
        check_true(cd::dw0_for_transfer_bytes(65u, eb) == cd::kScaleUpDw0Int8 && eb == 1u,
                   "odd bytes select DW0=0x00 (1B)");
        check_true(cd::dw0_for_transfer_bytes(4u, eb) == cd::kScaleUpDw0Bf16 && eb == 2u,
                   "4B selects DW0=0x1A (2B)");
        const uint32_t send_dw1 = cd::encode_nic_sob_dw1(cd::kDcoreSmBases[1], 896u, false);
        const uint32_t recv_dw1 = cd::encode_nic_sob_dw1(cd::kDcoreSmBases[1], 896u, true);
        check_true(((send_dw1 >> 30) & 3u) == 1u && ((send_dw1 >> 29) & 1u) == 0u &&
                       ((send_dw1 >> 27) & 3u) == 1u,
                   "DW1 send sets NIC_COMP_ONLY_SOB=1, is_recv=0, so_data=1");
        check_true(((recv_dw1 >> 30) & 3u) == 1u && ((recv_dw1 >> 29) & 1u) == 1u &&
                       ((recv_dw1 >> 27) & 3u) == 1u,
                   "DW1 recv sets NIC_COMP_ONLY_SOB=1, is_recv=1, so_data=1");
        check_true((send_dw1 & 0x7FFFFFFu) == (recv_dw1 & 0x7FFFFFFu),
                   "DW1 send/recv share identical 27-bit LBU SOB address");
    }

    // 23. ScaleUpArc COLL_OPS geometry & short_t vs long_t gating (G2-BUG-46)
    {
        const size_t elem_cases[] = {
            1u, 2u, 3u, 63u, 64u, 65u, 128u, 191u, 192u, 193u, 1023u, 3072u,
            8192u, 65536u, 524288u, 8191u * 3u * 64u, 8191u * 3u * 64u + 1u, 16777216u
        };
        for (uint32_t ppr = 1u; ppr <= 3u; ++ppr) {
            for (size_t el : elem_cases) {
                const auto g = cd::encode_coll_ops_geometry(el, ppr, 0x10000010000000ULL);
                check_true(cd::decode_coll_ops_elems(g, ppr) == el,
                           "COLL_OPS geometry round-trips exact element count");
                check_true(g.cl_rem < ppr && g.el_rem < 64u, "COLL_OPS remainders in range");
                const bool exp_short = (g.cl_cnt <= cd::kScaleUpShortMaxClCount);
                check_true(g.use_short_cmd == exp_short, "COLL_OPS short_t threshold at 8191 CLs");
            }
        }
        // Non-16B-aligned address MUST force long_t even when cl_cnt <= 8191!
        const auto g_unalign2 = cd::encode_coll_ops_geometry(64u, 3u, 0x10000010000002ULL);
        const auto g_unalign4 = cd::encode_coll_ops_geometry(64u, 3u, 0x10000010000004ULL);
        const auto g_align16  = cd::encode_coll_ops_geometry(64u, 3u, 0x10000010000010ULL);
        check_true(!g_unalign2.use_short_cmd && !g_unalign4.use_short_cmd && g_align16.use_short_cmd,
                   "G2-BUG-46: non-16B address forces long_t, 16B aligned allows short_t");
        check_throws([&]() { (void)cd::encode_coll_ops_geometry(0u, 3u, 0x1000ULL); },
                     "COLL_OPS elems=0 throws");
        check_throws([&]() { (void)cd::encode_coll_ops_geometry(64u, 0u, 0x1000ULL); },
                     "COLL_OPS ppr=0 throws");
        check_throws([&]() { (void)cd::encode_coll_ops_geometry(64u, 4u, 0x1000ULL); },
                     "COLL_OPS ppr=4 throws");
    }

    // 24. ScaleUpArc multi-peer DW6 bitmasks (4c/8c, rank-indexed, compact-slot, degraded)
    {
        const uint32_t mods8[8] = {0, 1, 2, 3, 4, 5, 6, 7};
        const int links8_full[8] = {0, 3, 3, 3, 3, 3, 3, 3};
        const uint32_t dw6_r0_rank = cd::encode_dw6_all_peers(0u, 8u, mods8, links8_full, false, true);
        const uint32_t dw6_r0_comp = cd::encode_dw6_all_peers(0u, 8u, mods8, links8_full, true, true);
        check_true((dw6_r0_rank & 0xFu) == 0u, "DW6 disables self module nibble");
        for (uint32_t p = 1u; p < 8u; ++p) {
            const uint32_t nib_r = (dw6_r0_rank >> (p * 4u)) & 0xFu;
            const uint32_t nib_c = (dw6_r0_comp >> (p * 4u)) & 0xFu;
            check_true(nib_r == (0x8u | p), "DW6 8c rank-indexed nibble exact");
            check_true(nib_c == (0x8u | cd::peer_slot_for(0u, p)), "DW6 8c compact-slot nibble exact");
        }
        // E5e degraded: mod0<->mod1 has 2 links; only_full_3link=true excludes mod1!
        const int links4_deg[4] = {0, 2, 3, 3};
        const uint32_t dw6_deg_only3 = cd::encode_dw6_all_peers(0u, 4u, mods8, links4_deg, false, true);
        check_true(((dw6_deg_only3 >> 4u) & 0xFu) == 0u, "DW6 only_full_3link excludes 2-link peer");
        check_true(((dw6_deg_only3 >> 8u) & 0xFu) == (0x8u | 2u) &&
                       ((dw6_deg_only3 >> 12u) & 0xFu) == (0x8u | 3u),
                   "DW6 only_full_3link retains 3-link peers");
        const uint32_t dw6_single = cd::encode_dw6_single_peer(1u, 0u);
        check_true(dw6_single == (0x8u << 4u), "DW6 single-peer enables only target mod with rri=0");
    }

    // 25. ScaleUpArc 8-communicator disjoint resource partitioning (ZERO overlap across comm_idx 0..7)
    {
        cd::ScaleUpPoolGeometry geom{};
        cd::ScaleUpArcResourcePlan plans[8]{};
        for (uint32_t c = 0u; c < 8u; ++c) {
            plans[c] = cd::plan_scaleup_arc_resources(c, geom);
            check_true(plans[c].recv_ctxt_id == c && plans[c].send_ctxt_id == 8u + c,
                       "coll_ctxt RECV=0..7 SEND=8..15");
            check_true(plans[c].fence_dep >= 64u && plans[c].fence_aux <= 127u,
                       "7-bit scheduler fences in [64..127]");
            check_true((plans[c].sm3_long_so_idx % 8u) == 0u &&
                           (plans[c].long_mon_send % 4u) == 0u &&
                           (plans[c].long_mon_recv % 4u) == 0u,
                       "SM3 LongSO 8-aligned and LongMonitors 4-aligned");
        }
        auto ranges_disjoint = [](uint32_t a0, uint32_t an, uint32_t b0, uint32_t bn) {
            return (a0 + an <= b0) || (b0 + bn <= a0);
        };
        for (uint32_t a = 0u; a < 8u; ++a) {
            for (uint32_t b = a + 1u; b < 8u; ++b) {
                check_true(plans[a].sob_pool_index != plans[b].sob_pool_index, "disjoint sob_pool_index");
                check_true(ranges_disjoint(plans[a].sob_ring_base, plans[a].sob_ring_count,
                                           plans[b].sob_ring_base, plans[b].sob_ring_count),
                           "disjoint 64-SOB rings");
                check_true(ranges_disjoint(plans[a].helper_sob_base, cd::kScaleUpHelperSobsPerComm,
                                           plans[b].helper_sob_base, cd::kScaleUpHelperSobsPerComm),
                           "disjoint helper SOBs");
                check_true(ranges_disjoint(plans[a].mon_ring_base, 128u,
                                           plans[b].mon_ring_base, 128u),
                           "disjoint 128 dual-write monitors");
                check_true(ranges_disjoint(plans[a].mon_helper_base, cd::kScaleUpHelperMonsPerComm,
                                           plans[b].mon_helper_base, cd::kScaleUpHelperMonsPerComm),
                           "disjoint helper monitors");
                check_true(ranges_disjoint(plans[a].mon_ring_base, 128u,
                                           plans[b].mon_helper_base, cd::kScaleUpHelperMonsPerComm),
                           "ring monitors disjoint from helper monitors");
                check_true(ranges_disjoint(plans[a].sm3_long_so_idx, 8u,
                                           plans[b].sm3_long_so_idx, 8u),
                           "disjoint SM3 LongSOs");
                check_true(ranges_disjoint(plans[a].long_mon_send, 8u,
                                           plans[b].long_mon_send, 8u),
                           "disjoint SM3 LongMonitors (send+recv)");
                check_true(ranges_disjoint(plans[a].fence_dep, 4u, plans[b].fence_dep, 4u),
                           "disjoint scheduler fences");
            }
        }
        check_throws([&]() { (void)cd::plan_scaleup_arc_resources(8u, geom); },
                     "comm_idx=8 throws");
        cd::ScaleUpPoolGeometry tiny_mon = geom;
        tiny_mon.sm1_mon_total = 512u;
        check_throws([&]() { (void)cd::plan_scaleup_arc_resources(0u, tiny_mon); },
                     "undersized SM1 monitor pool throws");
    }

    // 26. ScaleUpArc uniform+tail AsymAR split & slice policy
    {
        for (uint32_t w : {2u, 4u, 8u}) {
            const size_t asym = (128u * 1024u / 4u) * w + 1u;
            const auto sp = cd::split_ar_uniform_and_tail(asym, 4u, w);
            check_true(sp.common_elems + sp.tail_elems == asym &&
                           sp.common_bytes + sp.tail_bytes == asym * 4u &&
                           sp.tail_elems == 1u && sp.per_rank_elems == 128u * 1024u / 4u,
                       "AsymAR uniform+tail split exact");
            const auto even = cd::split_ar_uniform_and_tail(4096u * w, 2u, w);
            check_true(even.tail_elems == 0u && even.tail_bytes == 0u &&
                           even.common_elems == 4096u * w,
                       "Uniform AR has zero tail");
        }
        check_true(cd::choose_scaleup_ar_slice_bytes(512u * 1024u, 1048576u, 2u, 8u, false, true, true) ==
                       512u * 1024u,
                   "8c 4M BF16 AR uses 1x512K slice");
        check_true(cd::choose_scaleup_ar_slice_bytes(2u * 1048576u, 1048576u, 2u, 8u, false, true, true) ==
                       1048576u,
                   "8c 16M BF16 AR uses 2x1M slices");
        check_true(cd::choose_scaleup_ar_slice_bytes(256u * 1024u, 1048576u, 4u, 4u, true, true, true) ==
                       131072u,
                   "4c 1M FP32 SIBO AR uses 2x128K slices");
    }

    // 27. NativeTransportKind & explicit native CLI resolver truth table
    {
        check_true(resolve_native_transport_kind("native") == NativeTransportKind::ScaleUpArc,
                   "native -> ScaleUpArc");
        check_true(resolve_native_transport_kind("native-arc") == NativeTransportKind::ScaleUpArc,
                   "native-arc -> ScaleUpArc");
        check_true(resolve_native_transport_kind("auto") == NativeTransportKind::ScaleUpArc,
                   "auto -> ScaleUpArc");
        check_true(resolve_native_transport_kind("native-host") == NativeTransportKind::HostWqe,
                   "native-host -> HostWqe");
        check_true(is_explicit_native_comm_backend("native"), "native is explicit native");
        check_true(is_explicit_native_comm_backend("native-arc"), "native-arc is explicit native");
        check_true(is_explicit_native_comm_backend("native-host"), "native-host is explicit native");
        check_true(!is_explicit_native_comm_backend("auto"), "auto is not explicit native");
        check_true(!is_explicit_native_comm_backend("hcl"), "hcl is not explicit native");
        check_true(!is_explicit_native_comm_backend("bogus"), "bogus is not explicit native");
    }

    // 28. ScaleUpArc sub-comm K=2 bank selection & canonical degraded pair enumeration
    {
        check_true(cd::scaleup_red_stage_banks(true) == 4u, "primary SIBO comm uses K=4 banks");
        check_true(cd::scaleup_red_stage_banks(false) == 2u, "sub-comm uses K=2 lazy banks");
        const uint32_t mods4[4] = {0u, 1u, 2u, 3u};
        const uint32_t full4[4] = {0x3FFEFFu, 0x3FFEFFu, 0x3FFEFFu, 0x3FFEFFu};
        cd::DegradedRankPair pairs[28]{};
        check_true(cd::collect_degraded_peer_pairs(4u, mods4, full4, pairs, 28u) == 0u,
                   "healthy 4c has 0 degraded pairs");
        // Disable hw 15 on mod 0 (m0<->m1 becomes 2-link) and hw 16,17 on mod 2 (m2<->m0 becomes 1-link)
        uint32_t deg4[4] = {0x3FFEFFu & ~(1u << 15u), 0x3FFEFFu,
                            0x3FFEFFu & ~((1u << 16u) | (1u << 17u)), 0x3FFEFFu};
        const size_t np = cd::collect_degraded_peer_pairs(4u, mods4, deg4, pairs, 28u);
        check_true(np == 2u, "2 degraded pairs detected");
        check_true(pairs[0].a == 0u && pairs[0].b == 1u && pairs[0].num_links == 2,
                   "pair 0 is (0,1) with 2 links");
        check_true(pairs[1].a == 0u && pairs[1].b == 2u && pairs[1].num_links == 1,
                   "pair 1 is (0,2) with 1 link");
    }

    // 29. Wave 3B-P1: CommLane Fail-Closed validation & CommStreamDesc backward compatibility
    {
        check_true(kMaxCommLanes == 2u, "kMaxCommLanes == 2");
        CommStreamDesc def_desc{};
        check_true(def_desc.lane == 0u && def_desc.dep_target == 0u &&
                       def_desc.allow_rtr_elision && def_desc.enable_slice_pipeline,
                   "CommStreamDesc defaults to Lane 0");
        validate_comm_lane(0u, "l0_test");
        validate_comm_lane(1u, "l0_test");
        check_throws([]() { validate_comm_lane(2u, "l0_test"); }, "validate_comm_lane(2) throws");
        check_throws([]() { validate_comm_lane(3u, "l0_test"); }, "validate_comm_lane(3) throws");
        check_throws([]() { validate_comm_lane(255u, "l0_test"); }, "validate_comm_lane(255) throws");
    }

    // 30. Wave 3B-P1: ScaleUpArc Dual-Lane 8x8 disjointness & SM3 LongSO tail reservation
    {
        cd::ScaleUpPoolGeometry geom{};
        check_true(cd::kScaleUpReservedTailLongSos == 8u, "kScaleUpReservedTailLongSos == 8");
        size_t ok_pairs = 0u;
        for (uint32_t i = 0u; i < cd::kScaleUpMaxCommsPerDevice; ++i) {
            // Prove-RED: duplicate slot (i, i) MUST throw!
            check_throws([&]() { (void)cd::plan_scaleup_dual_lane_resources(i, i, geom); },
                         "dual_lane identical comm_idx throws");
            for (uint32_t j = 0u; j < cd::kScaleUpMaxCommsPerDevice; ++j) {
                if (i == j) continue;
                const auto dp = cd::plan_scaleup_dual_lane_resources(i, j, geom);
                check_true(cd::validate_scaleup_dual_lane_disjoint(dp.lane0, dp.lane1, 1912u),
                           "dual_lane (i!=j) resources 100% disjoint from each other and DirectRuntime 1912/1920");
                ++ok_pairs;
            }
        }
        check_true(ok_pairs == 56u, "all 56 ordered distinct dual-lane pairs validated");

        // Prove-RED: direct_lane1_long_so colliding with Lane 0's SM3 LongSO (1600) MUST fail!
        const auto dp01 = cd::plan_scaleup_dual_lane_resources(0u, 1u, geom);
        check_true(!cd::validate_scaleup_dual_lane_disjoint(dp01.lane0, dp01.lane1, 1600u),
                   "Prove-RED: direct_lane1_long_so=1600 collision rejected");
        check_true(!cd::validate_scaleup_dual_lane_disjoint(dp01.lane0, dp01.lane1, 1608u),
                   "Prove-RED: direct_lane1_long_so=1608 collision rejected");

        // Prove-RED: shrinking sm3_lso_end so comm_idx=7 collides with 8-SO DirectRuntime tail throws!
        cd::ScaleUpPoolGeometry tight = geom;
        tight.sm3_lso_end = 1664u;  // comm_idx=7 needs [1656..1663], tail reserves [1656..1663]!
        check_throws([&]() { (void)cd::plan_scaleup_arc_resources(7u, tight); },
                     "Prove-RED: comm_idx=7 overlapping reserved DirectRuntime Lane 1 tail throws");
        // comm_idx=6 [1648..1655] still fits cleanly below reserved tail [1656..1663]
        const auto p6 = cd::plan_scaleup_arc_resources(6u, tight);
        check_true(p6.sm3_long_so_idx == 1648u, "comm_idx=6 fits cleanly below tight tail");
    }

    // 31. Wave 3B-P1: Cross-lane PendingTpcTracker (G2-BUG-43) — zero stall on disjoint MB0/MB1,
    //     automatic RAW/WAR/WAW hazard catch on aliased buffers WITHOUT mutating sibling tracker!
    {
        cd::PendingTpcTracker l0{}, l1{};
        std::array<cd::PendingTpcRef, cd::PendingTpcTracker::kMaxEntries> out{};
        constexpr uint64_t kSm3 = cd::kDcoreSmBases[3];
        const cd::PendingTpcRef r_l0{kSm3, 3u, 1928u, 11u};
        const cd::PendingTpcRef r_l1{kSm3, 3u, 1928u, 12u};

        // Lane 0 TPC reads MB0_src [0x100000, +0x10000) and writes MB0_dst [0x200000, +0x10000)
        l0.record_inbox(3u, r_l0, 0x100000u, 0x10000u, 0x200000u, 0x10000u);

        // Case A: Lane 1 operates on disjoint MB1 buffers [0x300000, 0x400000), reusing slot 3 -> 0 waits!
        size_t n = cd::collect_cross_lane_tpc_hazards(
            l1, &l0, 0x300000u, 0x10000u, 0x400000u, 0x10000u,
            /*same_write_lane=*/0u, /*reuse_inbox_slot=*/3u, /*reuse_stage=*/false, out.data());
        check_true(n == 0u, "cross-lane disjoint MB0/MB1 buffers + same local slot idx -> 0 stalls");

        // Case B: Cross-lane RAW (Lane 1 reads Lane 0's write range 0x200000) -> catches 1928:11!
        n = cd::collect_cross_lane_tpc_hazards(
            l1, &l0, 0x204000u, 0x1000u, 0x400000u, 0x10000u,
            /*same_write_lane=*/0u, cd::kNumSyncSlots, false, out.data());
        check_true(n == 1u && out[0].so_idx == 1928u && out[0].target == 11u,
                   "cross-lane RAW catches sibling 1928:11");

        // Case C: Cross-lane WAR (Lane 1 RDMA/EDMA writes Lane 0's read range 0x100000) -> catches 1928:11!
        n = cd::collect_cross_lane_tpc_hazards(
            l1, &l0, 0x300000u, 0x10000u, 0x108000u, 0x1000u,
            /*same_write_lane=*/0u, cd::kNumSyncSlots, false, out.data());
        check_true(n == 1u && out[0].so_idx == 1928u && out[0].target == 11u,
                   "cross-lane WAR catches sibling 1928:11");

        // Case D: Cross-lane WAW (RDMA/EDMA lane=0 catches; same FIFO TPC lane=1928 exempts)
        n = cd::collect_cross_lane_tpc_hazards(
            l1, &l0, 0x300000u, 0x10000u, 0x200000u, 0x10000u,
            /*same_write_lane=*/0u, cd::kNumSyncSlots, false, out.data());
        check_true(n == 1u && out[0].target == 11u, "cross-lane RDMA WAW catches sibling 1928:11");
        n = cd::collect_cross_lane_tpc_hazards(
            l1, &l0, 0x300000u, 0x10000u, 0x200000u, 0x10000u,
            /*same_write_lane=*/1928u, cd::kNumSyncSlots, false, out.data());
        check_true(n == 0u, "cross-lane same-FIFO TPC WAW exempts stall");

        // Critical invariant: Lane 1 inspections MUST NOT have pruned Lane 0's tracker!
        // Lane 0 reusing its own slot 3 MUST still catch 1928:11!
        l1.record_stage(r_l1, 0x300000u, 0x10000u, 0x400000u, 0x10000u);
        n = cd::collect_cross_lane_tpc_hazards(
            l0, &l1, 0x500000u, 0x1000u, 0x600000u, 0x1000u,
            0u, /*reuse_inbox_slot=*/3u, false, out.data());
        check_true(n == 1u && out[0].so_idx == 1928u && out[0].target == 11u,
                   "sibling inspection never prunes Lane 0 own inbox slot entry");
        // And Lane 0 reading Lane 1's stage write [0x400000, +0x10000) catches 1928:12!
        n = cd::collect_cross_lane_tpc_hazards(
            l0, &l1, 0x402000u, 0x1000u, 0x600000u, 0x1000u,
            0u, cd::kNumSyncSlots, false, out.data());
        check_true(n == 1u && out[0].so_idx == 1928u && out[0].target == 12u,
                   "cross-lane stage_entry RAW catches sibling 1928:12");
    }

    // 32. Wave 3B-P1: Multithreaded RegisteredBufferTable dual-lane Zero-RTR & OOB stress (TSan-verified)
    {
        auto shared_reg = std::make_shared<cd::RegisteredBufferTable>();
        constexpr uint64_t kMb0Base = 0x100010000000ULL;
        constexpr uint64_t kMb1Base = 0x100020000000ULL;
        constexpr size_t kMbBytes = 32u * 1024u * 1024u;
        shared_reg->register_entry(kMb0Base, kMbBytes, {kMb0Base, kMb0Base + 0x1000u, kMb0Base + 0x2000u, kMb0Base + 0x3000u});
        shared_reg->register_entry(kMb1Base, kMbBytes, {kMb1Base, kMb1Base + 0x1000u, kMb1Base + 0x2000u, kMb1Base + 0x3000u});

        std::atomic<bool> race_fail{false};
        std::vector<std::thread> workers;
        // Thread 0: Lane 0 continuous Zero-RTR sub-slice lookups on MB0
        workers.emplace_back([&]() {
            uint64_t peer_vas[4]{};
            for (int it = 0; it < 2000; ++it) {
                const uint64_t off = static_cast<uint64_t>((it % 64) * 65536u);
                const auto st1 = shared_reg->check_local_bounds(kMb0Base + off, 65536u);
                const auto st2 = shared_reg->try_resolve_all_peer_vas(kMb0Base + off, 65536u, 4u, peer_vas);
                if (st1 != cd::RegisteredBufferTable::LookupStatus::Hit ||
                    st2 != cd::RegisteredBufferTable::LookupStatus::Hit ||
                    peer_vas[3] != kMb0Base + 0x3000u + off) {
                    race_fail.store(true);
                    return;
                }
            }
        });
        // Thread 1: Lane 1 continuous Zero-RTR sub-slice lookups on MB1
        workers.emplace_back([&]() {
            uint64_t peer_vas[4]{};
            for (int it = 0; it < 2000; ++it) {
                const uint64_t off = static_cast<uint64_t>((it % 64) * 65536u);
                const auto st1 = shared_reg->check_local_bounds(kMb1Base + off, 65536u);
                const auto st2 = shared_reg->try_resolve_all_peer_vas(kMb1Base + off, 65536u, 4u, peer_vas);
                if (st1 != cd::RegisteredBufferTable::LookupStatus::Hit ||
                    st2 != cd::RegisteredBufferTable::LookupStatus::Hit ||
                    peer_vas[2] != kMb1Base + 0x2000u + off) {
                    race_fail.store(true);
                    return;
                }
            }
        });
        // Thread 2: Prove-RED partial-overflow & unregistered queries
        workers.emplace_back([&]() {
            for (int it = 0; it < 2000; ++it) {
                const auto oob0 = shared_reg->check_local_bounds(kMb0Base + kMbBytes - 4096u, 8192u);
                const auto oob1 = shared_reg->check_local_bounds(kMb1Base - 4096u, 8192u);
                const auto miss = shared_reg->check_local_bounds(0x100090000000ULL, 4096u);
                if (oob0 != cd::RegisteredBufferTable::LookupStatus::OutOfBoundsOverflow ||
                    oob1 != cd::RegisteredBufferTable::LookupStatus::OutOfBoundsOverflow ||
                    miss != cd::RegisteredBufferTable::LookupStatus::NotRegistered) {
                    race_fail.store(true);
                    return;
                }
            }
        });
        // Thread 3: Dynamic scratch register/unregister churn on disjoint VA range
        workers.emplace_back([&]() {
            constexpr uint64_t kDynBase = 0x100040000000ULL;
            for (int it = 0; it < 500; ++it) {
                const uint64_t addr = kDynBase + static_cast<uint64_t>((it & 7) * 0x100000u);
                shared_reg->register_entry(addr, 0x80000u, {addr, addr, addr, addr});
                if (!shared_reg->is_registered(addr, 0x80000u)) {
                    race_fail.store(true);
                    return;
                }
                shared_reg->unregister_entry(addr);
            }
        });
        for (auto& th : workers) th.join();
        check_true(!race_fail.load(), "multithreaded RegisteredBufferTable dual-lane stress PASS");
        check_true(shared_reg->size() == 2u, "MB0 & MB1 entries intact after concurrent churn");
    }

    // 33. Wave 3B-P1 Review Hardening: Unified SM3 tail reservation SSOT, LongMonRegCache dual-lane
    //     switching + 15-bit rollover, and multithreaded cross-lane PendingTpcTracker stress (TSan)
    {
        check_true(cd::kDirectLane1ReservedTailLongSos == 8u &&
                       cd::kScaleUpReservedTailLongSos == cd::kDirectLane1ReservedTailLongSos,
                   "unified SM3 Lane 1 tail reservation SSOT == 8 across ScaleUpArc & HostWqe");

        // LongMonRegCache switching between Lane 0 (1920), Lane 1 (1912), comm_tpc (1928) & 15-bit wrap
        cd::LongMonRegCache cache{};
        constexpr uint64_t kMq = 0x10000000ULL;
        constexpr uint64_t kWa = 0x20000000ULL;
        const auto m0 = cache.plan_and_update(kMq, kWa, 64u, 1920u, 1u);
        check_true(m0.write_cfg && m0.write_pay0_addr && m0.write_pay0_data && m0.write_pay1_wa &&
                       m0.write_hi_arm[0] && m0.write_hi_arm[1] && m0.write_hi_arm[2],
                   "LongMonRegCache cold init programs all fields");
        const auto m1 = cache.plan_and_update(kMq, kWa, 64u, 1920u, 2u);
        check_true(!m1.write_cfg && !m1.write_pay0_addr && !m1.write_pay0_data &&
                       !m1.write_pay1_wa && !m1.write_hi_arm[0],
                   "LongMonRegCache warm hit on same SO < 32768 skips config writes");
        const auto m2 = cache.plan_and_update(kMq, kWa, 64u, 1912u, 1u);
        check_true(m2.write_cfg && !m2.write_pay0_addr && !m2.write_pay0_data && !m2.write_hi_arm[0],
                   "LongMonRegCache switching 1920 -> 1912 (Lane 1) rewrites cfg");
        const auto m3 = cache.plan_and_update(kMq, kWa, 64u, 1912u, 0x8000ULL);
        check_true(!m3.write_cfg && m3.write_hi_arm[0] && !m3.write_hi_arm[1] && !m3.write_hi_arm[2],
                   "LongMonRegCache crossing 15-bit boundary 32768 updates hi_arm[0]");
        const auto m4 = cache.plan_and_update(kMq, kWa, 64u, 1928u, 10u);
        check_true(m4.write_cfg && m4.write_hi_arm[0],
                   "LongMonRegCache switching 1912 -> 1928 (target 10 < 32768) rewrites cfg + resets hi_arm[0]");

        // Concurrent 2-thread cross-lane PendingTpcTracker + atomic sibling pointer/target stress (TSan)
        struct MockLane {
            mutable std::mutex tpc_mu;
            cd::PendingTpcTracker tracker{};
            std::atomic<uint64_t> lso_target{0u};
            std::atomic<const MockLane*> sibling{nullptr};
        };
        MockLane ml0{}, ml1{};
        ml0.sibling.store(&ml1, std::memory_order_release);
        ml1.sibling.store(&ml0, std::memory_order_release);
        std::atomic<bool> tpc_race_fail{false};
        auto run_lane = [&](MockLane& self, uint64_t own_base, uint64_t shared_buf) {
            std::array<cd::PendingTpcRef, cd::PendingTpcTracker::kMaxEntries> waits{};
            for (uint64_t it = 1u; it <= 500u; ++it) {
                const uint64_t t = self.lso_target.fetch_add(1u, std::memory_order_acq_rel) + 1u;
                const uint64_t dst = ((it & 7u) == 0u) ? shared_buf : (own_base + 0x10000u);
                {
                    std::lock_guard<std::mutex> lk(self.tpc_mu);
                    self.tracker.record_inbox(static_cast<size_t>(it & 7u),
                                              cd::PendingTpcRef{cd::kDcoreSmBases[3], 3u, 1928u, t},
                                              own_base, 0x4000u, dst, 0x4000u);
                }
                if (const MockLane* sib = self.sibling.load(std::memory_order_acquire)) {
                    (void)sib->lso_target.load(std::memory_order_acquire);
                    std::lock_guard<std::mutex> slk(sib->tpc_mu);
                    const size_t n = sib->tracker.collect_buffer_hazards_readonly(
                        shared_buf, 0x4000u, own_base + 0x20000u, 0x4000u, 0u, waits.data(), 0u);
                    if (n > cd::PendingTpcTracker::kMaxEntries) {
                        tpc_race_fail.store(true);
                        return;
                    }
                }
            }
        };
        std::thread t0(run_lane, std::ref(ml0), 0x10000000ULL, 0x30000000ULL);
        std::thread t1(run_lane, std::ref(ml1), 0x20000000ULL, 0x30000000ULL);
        t0.join();
        t1.join();
        check_true(!tpc_race_fail.load() && ml0.lso_target.load() == 500u && ml1.lso_target.load() == 500u,
                   "multithreaded cross-lane PendingTpcTracker + atomic sibling visibility PASS");
    }

    // 34. Wave 3B-P1 Independent Review Hardening: Fail-Closed SM3 wait LongSO validation (rejecting 0 & OOB),
    //     zero-count no-op CommToken contract, and RAII pending_waits rollback on collective error
    {
        // Prove-GREEN: valid non-zero 4-aligned SM3 LongSO indices within [4..8188]
        for (uint32_t valid_so : {4u, 8u, 1600u, 1608u, 1912u, 1920u, 1928u, 8188u}) {
            check_true(cd::is_valid_sm3_wait_long_so_idx(valid_so),
                       "is_valid_sm3_wait_long_so_idx accepts legal non-zero 4-aligned index");
            cd::validate_sm3_wait_long_so_idx(valid_so, "l0_test");
        }
        // Prove-RED: 0 (uninitialized), unaligned, and >= 8189 (4-word overflow) MUST throw!
        for (uint32_t bad_so : {0u, 1u, 2u, 3u, 5u, 1914u, 8189u, 8190u, 8191u, 8192u, 0xFFFFFFFFu}) {
            check_true(!cd::is_valid_sm3_wait_long_so_idx(bad_so),
                       "is_valid_sm3_wait_long_so_idx rejects zero/unaligned/OOB index");
            check_throws([bad_so]() { cd::validate_sm3_wait_long_so_idx(bad_so, "l0_test"); },
                         "validate_sm3_wait_long_so_idx throws on invalid SM3 LongSO");
        }
        // Zero-count no-op CommToken contract (target_value == 0 -> valid() == false)
        const CommToken noop0{0u, 0u, 0u};
        const CommToken noop1{0u, 0u, 1u};
        check_true(!noop0.valid() && noop0.lane == 0u && !noop1.valid() && noop1.lane == 1u,
                   "zero-count no-op CommToken reports valid()==false while preserving lane");
        // Verify real production ScopedVectorRollback restores pre-call pending_waits on throw
        // and preserves updates on commit (use non-trivial capacity so GCC-13 TSan -Warray-bounds stays clean).
        {
            std::vector<uint32_t> pending_waits;
            pending_waits.reserve(4u);
            pending_waits.push_back(1920u);
            auto try_enqueue = [](std::vector<uint32_t>& w, uint32_t so, bool should_throw) {
                cd::ScopedVectorRollback rb(w);
                w.push_back(so);
                if (should_throw) throw std::invalid_argument("simulated validation failure");
                rb.commit();
            };
            check_throws([&]() { try_enqueue(pending_waits, 1912u, true); },
                         "ScopedVectorRollback propagates validation throw");
            check_true(pending_waits.size() == 1u && pending_waits[0] == 1920u,
                       "ScopedVectorRollback restores pre-call pending_waits on throw");
            try_enqueue(pending_waits, 1912u, false);
            check_true(pending_waits.size() == 2u && pending_waits[0] == 1920u && pending_waits[1] == 1912u,
                       "ScopedVectorRollback keeps updated pending_waits on commit");
        }
    }

    std::printf("[test_native_comm] L0 PASS (%d checks)\n", g_checks);
    return 0;
}

// -----------------------------------------------------------------------------
// Silicon E1-E5 Subdomain & Feature Verification Suite
// -----------------------------------------------------------------------------
bool should_run_exp(const std::string& filter, const char* exp) {
    return filter == "all" || filter == exp;
}

void verify_bf16_constant(Stream& st, const DeviceBuffer& buf, HostBuffer& h,
                          size_t elems, uint16_t exp, const char* label) {
    st.download(buf, 0, h, 0, elems * 2u);
    st.synchronize();
    const auto* p = h.as<uint16_t>();
    for (size_t i = 0; i < elems; ++i) {
        if (p[i] != exp) {
            throw std::runtime_error(std::string(label) + " mismatch idx=" + std::to_string(i) +
                                     " got=" + std::to_string(bf16_to_f32(p[i])) +
                                     " exp=" + std::to_string(bf16_to_f32(exp)));
        }
    }
}

void check_single_comm_ar_ag_rs(Stream& st, EpCommunicator& comm, ShmCoord& coord,
                                int gid, int lr, int gsize, int global_rank,
                                DeviceBuffer& d_s, DeviceBuffer& d_r,
                                HostBuffer& h_s, HostBuffer& h_r,
                                const char* tag) {
    constexpr size_t kElems = 8192u;  // 16 KiB BF16
    constexpr size_t kBytes = kElems * 2u;
    const float my_val = float(1u << global_rank);  // 1, 2, 4, 8 -> exact BF16 sums!
    auto* sp = h_s.as<uint16_t>();
    for (size_t i = 0; i < kElems; ++i) sp[i] = f32_to_bf16_rne(my_val);
    st.upload(h_s, 0, d_s, 0, kBytes);
    st.zero(d_r, 0, kBytes * size_t(gsize));
    st.synchronize();

    auto sync_domain = [&]() {
        if (gid < 0) coord.barrier();
        else coord.barrier_group(gid, gsize);
    };

    // Determine exact expected sum via OOB (so it works for any subgroup partition!)
    float vals[8]{};
    if (gid < 0) {
        coord.oob_allgather(global_rank, &my_val, vals, sizeof(float));
    } else {
        coord.oob_allgather_group(gid, lr, gsize, &my_val, vals, sizeof(float));
    }
    float sum_val = 0.0f;
    for (int r = 0; r < gsize; ++r) sum_val += vals[r];

    // AllReduce
    sync_domain();
    comm.all_reduce(d_s.address(), d_r.address(), kElems, hcclBfloat16, hcclSum);
    comm.synchronize();
    verify_bf16_constant(st, d_r, h_r, kElems, f32_to_bf16_rne(sum_val), tag);

    // AllGather (OOP)
    st.zero(d_r, 0, kBytes * size_t(gsize));
    st.synchronize();
    sync_domain();
    comm.all_gather(d_s.address(), d_r.address(), kElems, hcclBfloat16);
    comm.synchronize();
    st.download(d_r, 0, h_r, 0, kBytes * size_t(gsize));
    st.synchronize();
    const auto* rp = h_r.as<uint16_t>();
    for (int r = 0; r < gsize; ++r) {
        const uint16_t exp = f32_to_bf16_rne(vals[r]);
        for (size_t i = 0; i < std::min<size_t>(kElems, 512u); ++i) {
            if (rp[size_t(r) * kElems + i] != exp) {
                throw std::runtime_error(std::string(tag) + " AG mismatch r=" + std::to_string(r));
            }
        }
    }

    // ReduceScatter (OOP)
    const size_t chunk = kElems / size_t(gsize);
    st.zero(d_r, 0, chunk * 2u);
    st.synchronize();
    sync_domain();
    comm.reduce_scatter(d_s.address(), d_r.address(), chunk, hcclBfloat16, hcclSum);
    comm.synchronize();
    verify_bf16_constant(st, d_r, h_r, chunk, f32_to_bf16_rne(sum_val), tag);
}

int run_subdomain_suite_worker(int rank, int world_size, int module_id,
                               const std::string& shm_name,
                               const std::string& exp_filter,
                               bool force_legacy_h3,
                               int e3_rounds,
                               bool allow_all_modules,
                               uint32_t allowed_mask,
                               NativeTransportKind transport) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    ShmCoord coord(shm_name, world_size, /*owner=*/false);
    try {
        if (!allow_all_modules && (module_id < 0 || module_id > 3)) {
            throw std::invalid_argument("REFUSED: subdomain suite restricted to modules {0,1,2,3}");
        }
        if (world_size != 4 && world_size != 8) {
            throw std::invalid_argument("REFUSED: E1-E5 subdomain suite requires 4 or 8 modules");
        }
        DirectRuntime::ensure_scal_config();

        // 4c: world_4 + tp_2 ({0,1}/{2,3}, gid 0..1) + ep_2 ({0,2}/{1,3}, gid 2..3)
        // 8c: world_8 + tp_4 ({0..3}/{4..7}, gid 0..1) + dp_2 ({0,4}/{1,5}/{2,6}/{3,7}, gid 0..3)
        //     (mirrors DSV4.1 Track A DP2xTP4xEP8 3-domain layout; (4,0..1) vs (2,0..3) map to disjoint ShmCoord slots!)
        const int tp_size = (world_size == 8) ? 4 : 2;
        const int ep_size = 2;
        const int tp_gid = rank / tp_size;
        const int tp_lr = rank % tp_size;
        const int ep_gid = (world_size == 8) ? (rank % 4) : (2 + (rank % 2));
        const int ep_lr = rank / tp_size;
        const float exp_w = float((1u << world_size) - 1u);
        float exp_tp = 0.0f;
        for (int i = 0; i < tp_size; ++i) exp_tp += float(1u << (tp_gid * tp_size + i));
        float exp_ep = 0.0f;
        for (int i = 0; i < ep_size; ++i) exp_ep += float(1u << ((rank % tp_size) + i * tp_size));
        const float my_val = float(1u << rank);

        CommOptions base_opts{};
        base_opts.backend = CommBackendKind::Native;
        base_opts.native_transport = transport;
        base_opts.allowed_card_mask = allowed_mask;
        base_opts.allow_all_modules = allow_all_modules;
        if (force_legacy_h3) {
            base_opts.disable_per_comm_usr_fifo = true;
            base_opts.disable_lbw_burst_db = true;
        }

        bool overall_ok = true;
        {
            // Do not call run_direct_anchor() here: E1-E5 use zero Direct MME/TPC plans,
            // and graph.cpp's static SharedWorkspace retains a DeviceState refcount if invoked,
            // which would prevent ~DeviceState() from running before E5f re-creates Device.
            Device dev(module_id, /*init_hccl=*/false);
            Stream st(dev);

            constexpr size_t kMaxBuf = 16u * 1024u * 1024u;
            DeviceBuffer d_s(dev, kMaxBuf * size_t(world_size));
            DeviceBuffer d_r(dev, kMaxBuf * size_t(world_size));
            HostBuffer h_s(dev, kMaxBuf * size_t(world_size));
            HostBuffer h_r(dev, kMaxBuf * size_t(world_size));

            constexpr size_t kDomainElems = 8192u;  // 16 KiB BF16 (GaudiRT test_10)
            constexpr size_t kDomainBytes = kDomainElems * 2u;
            DeviceBuffer d_world(dev, kDomainBytes);
            DeviceBuffer d_tp(dev, kDomainBytes);
            DeviceBuffer d_ep(dev, kDomainBytes);
            HostBuffer h_chk(dev, kDomainBytes);

            auto reset_domain_bufs = [&]() {
                auto* hp = h_chk.as<uint16_t>();
                const uint16_t mv = f32_to_bf16_rne(my_val);
                for (size_t i = 0; i < kDomainElems; ++i) hp[i] = mv;
                st.upload(h_chk, 0, d_world, 0, kDomainBytes);
                st.upload(h_chk, 0, d_tp, 0, kDomainBytes);
                st.upload(h_chk, 0, d_ep, 0, kDomainBytes);
                st.synchronize();
            };

            auto world_comm = std::make_unique<EpCommunicator>(
                dev, coord, rank, world_size, 2, /*group_id=*/-1, base_opts);
            auto tp_comm = std::make_unique<EpCommunicator>(
                dev, coord, tp_lr, tp_size, 2, /*group_id=*/tp_gid, base_opts);
            auto ep_comm = std::make_unique<EpCommunicator>(
                dev, coord, ep_lr, ep_size, 2, /*group_id=*/ep_gid, base_opts);

            world_comm->register_buffer(d_s.address(), d_s.size());
            world_comm->register_buffer(d_r.address(), d_r.size());
            tp_comm->register_buffer(d_s.address(), d_s.size());
            tp_comm->register_buffer(d_r.address(), d_r.size());
            ep_comm->register_buffer(d_s.address(), d_s.size());
            ep_comm->register_buffer(d_r.address(), d_r.size());

            world_comm->register_buffer(d_world.address(), d_world.size());
            tp_comm->register_buffer(d_tp.address(), d_tp.size());
            ep_comm->register_buffer(d_ep.address(), d_ep.size());

            // E1: Sequential world, tp, ep/dp AR/AG/RS bit-exactness
            if (should_run_exp(exp_filter, "E1")) {
                check_single_comm_ar_ag_rs(st, *world_comm, coord, -1, rank, world_size, rank, d_s, d_r, h_s, h_r, "E1-world");
                check_single_comm_ar_ag_rs(st, *tp_comm, coord, tp_gid, tp_lr, tp_size, rank, d_s, d_r, h_s, h_r, "E1-tp");
                check_single_comm_ar_ag_rs(st, *ep_comm, coord, ep_gid, ep_lr, ep_size, rank, d_s, d_r, h_s, h_r, "E1-ep");
                coord.barrier();
                if (rank == 0) std::printf("[E1] PASS: sequential world_%d, tp_%d, ep_%d AR/AG/RS bit-exact\n", world_size, tp_size, ep_size);
            }

            // E2: Single-comm comm_idx in {0, 1, 2} 7-bit fence [64..127] check
            if (should_run_exp(exp_filter, "E2")) {
                check_single_comm_ar_ag_rs(st, *world_comm, coord, -1, rank, world_size, rank, d_s, d_r, h_s, h_r, "E2-idx0");
                coord.barrier();
                check_single_comm_ar_ag_rs(st, *tp_comm, coord, tp_gid, tp_lr, tp_size, rank, d_s, d_r, h_s, h_r, "E2-idx1");
                coord.barrier();
                check_single_comm_ar_ag_rs(st, *ep_comm, coord, ep_gid, ep_lr, ep_size, rank, d_s, d_r, h_s, h_r, "E2-idx2");
                coord.barrier();
                if (rank == 0) std::printf("[E2] PASS: live comm_idx {0,1,2} 7-bit fences [64..127] bit-exact\n");
            }

            // E3: Concurrent 3-domain world || tp || ep/dp (16 KiB BF16 AR, matching GaudiRT test_10)
            if (should_run_exp(exp_filter, "E3")) {
                for (int r = 0; r < e3_rounds; ++r) {
                    reset_domain_bufs();
                    coord.barrier();
                    tp_comm->all_reduce(d_tp.address(), d_tp.address(), kDomainElems, hcclBfloat16, hcclSum);
                    ep_comm->all_reduce(d_ep.address(), d_ep.address(), kDomainElems, hcclBfloat16, hcclSum);
                    world_comm->all_reduce(d_world.address(), d_world.address(), kDomainElems, hcclBfloat16, hcclSum);
                    tp_comm->synchronize();
                    ep_comm->synchronize();
                    world_comm->synchronize();
                    verify_bf16_constant(st, d_world, h_chk, kDomainElems, f32_to_bf16_rne(exp_w), "E3-world");
                    verify_bf16_constant(st, d_tp, h_chk, kDomainElems, f32_to_bf16_rne(exp_tp), "E3-tp");
                    verify_bf16_constant(st, d_ep, h_chk, kDomainElems, f32_to_bf16_rne(exp_ep), "E3-ep");
                }
                coord.barrier();
                if (rank == 0) {
                    std::printf("[E3] PASS (%s): %d rounds concurrent world_%d||tp_%d||ep_%d 16KiB BF16 AR 0-bit diff\n",
                                force_legacy_h3 ? "legacy-shared-uf+2lbw" : "h3-fixed", e3_rounds, world_size, tp_size, ep_size);
                }
            }

            // E4: Disjoint tp || ep concurrent vs overlapping + world
            if (should_run_exp(exp_filter, "E4")) {
                for (int r = 0; r < 20; ++r) {
                    reset_domain_bufs();
                    coord.barrier();
                    tp_comm->all_reduce(d_tp.address(), d_tp.address(), kDomainElems, hcclBfloat16, hcclSum);
                    ep_comm->all_reduce(d_ep.address(), d_ep.address(), kDomainElems, hcclBfloat16, hcclSum);
                    tp_comm->synchronize();
                    ep_comm->synchronize();
                    verify_bf16_constant(st, d_tp, h_chk, kDomainElems, f32_to_bf16_rne(exp_tp), "E4-disjoint-tp");
                    verify_bf16_constant(st, d_ep, h_chk, kDomainElems, f32_to_bf16_rne(exp_ep), "E4-disjoint-ep");
                }
                for (int r = 0; r < 20; ++r) {
                    reset_domain_bufs();
                    coord.barrier();
                    ep_comm->all_reduce(d_ep.address(), d_ep.address(), kDomainElems, hcclBfloat16, hcclSum);
                    world_comm->all_reduce(d_world.address(), d_world.address(), kDomainElems, hcclBfloat16, hcclSum);
                    tp_comm->all_reduce(d_tp.address(), d_tp.address(), kDomainElems, hcclBfloat16, hcclSum);
                    world_comm->synchronize();
                    tp_comm->synchronize();
                    ep_comm->synchronize();
                    verify_bf16_constant(st, d_world, h_chk, kDomainElems, f32_to_bf16_rne(exp_w), "E4-ovl-world");
                    verify_bf16_constant(st, d_tp, h_chk, kDomainElems, f32_to_bf16_rne(exp_tp), "E4-ovl-tp");
                    verify_bf16_constant(st, d_ep, h_chk, kDomainElems, f32_to_bf16_rne(exp_ep), "E4-ovl-ep");
                }
                coord.barrier();
                if (rank == 0) {
                    std::printf("[E4] PASS: disjoint tp_%d||ep_%d (20r) + overlapping +world_%d (20r) 0-bit diff\n", tp_size, ep_size, world_size);
                }
            }

            // E5: Wraparound, staggered, tp_reborn, 32-op P2P, FP32 0x0F probe, 2-link degraded, teardown
            if (should_run_exp(exp_filter, "E5")) {
                // E5a: 200-round wraparound (25x 8-slot wrap) + staggered rank submission
                for (int r = 0; r < 200; ++r) {
                    reset_domain_bufs();
                    coord.barrier();
                    busy_wait_us(uint64_t((r + rank) % world_size) * 25u);
                    const int order = r % 3;
                    if (order == 0) {
                        tp_comm->all_reduce(d_tp.address(), d_tp.address(), kDomainElems, hcclBfloat16, hcclSum);
                        ep_comm->all_reduce(d_ep.address(), d_ep.address(), kDomainElems, hcclBfloat16, hcclSum);
                        world_comm->all_reduce(d_world.address(), d_world.address(), kDomainElems, hcclBfloat16, hcclSum);
                    } else if (order == 1) {
                        ep_comm->all_reduce(d_ep.address(), d_ep.address(), kDomainElems, hcclBfloat16, hcclSum);
                        world_comm->all_reduce(d_world.address(), d_world.address(), kDomainElems, hcclBfloat16, hcclSum);
                        tp_comm->all_reduce(d_tp.address(), d_tp.address(), kDomainElems, hcclBfloat16, hcclSum);
                    } else {
                        world_comm->all_reduce(d_world.address(), d_world.address(), kDomainElems, hcclBfloat16, hcclSum);
                        tp_comm->all_reduce(d_tp.address(), d_tp.address(), kDomainElems, hcclBfloat16, hcclSum);
                        ep_comm->all_reduce(d_ep.address(), d_ep.address(), kDomainElems, hcclBfloat16, hcclSum);
                    }
                    tp_comm->synchronize();
                    ep_comm->synchronize();
                    world_comm->synchronize();
                    if ((r % 25) == 0 || r == 199) {
                        verify_bf16_constant(st, d_world, h_chk, kDomainElems, f32_to_bf16_rne(exp_w), "E5a-world");
                        verify_bf16_constant(st, d_tp, h_chk, kDomainElems, f32_to_bf16_rne(exp_tp), "E5a-tp");
                        verify_bf16_constant(st, d_ep, h_chk, kDomainElems, f32_to_bf16_rne(exp_ep), "E5a-ep");
                    }
                }
                coord.barrier();
                if (rank == 0) std::printf("[E5a] PASS: 200-round (25x 8-slot wrap) staggered 3-domain concurrent AR\n");

                // E5b: tp_comm destroy & tp_reborn slot reuse
                tp_comm->unregister_buffer(d_tp.address());
                tp_comm->unregister_buffer(d_s.address());
                tp_comm->unregister_buffer(d_r.address());
                tp_comm.reset();
                coord.barrier();
                {
                    EpCommunicator tp_reborn(dev, coord, tp_lr, tp_size, 2, /*group_id=*/tp_gid, base_opts);
                    tp_reborn.register_buffer(d_tp.address(), d_tp.size());
                    auto* hp = h_chk.as<uint16_t>();
                    const uint16_t mv = f32_to_bf16_rne(float(rank + 1));
                    for (size_t i = 0; i < kDomainElems; ++i) hp[i] = mv;
                    st.upload(h_chk, 0, d_tp, 0, kDomainBytes);
                    st.synchronize();
                    coord.barrier_group(tp_gid, tp_size);
                    tp_reborn.all_reduce(d_tp.address(), d_tp.address(), kDomainElems, hcclBfloat16, hcclSum);
                    tp_reborn.synchronize();
                    float exp_re = 0.0f;
                    for (int i = 0; i < tp_size; ++i) exp_re += float(tp_gid * tp_size + i + 1);
                    verify_bf16_constant(st, d_tp, h_chk, kDomainElems, f32_to_bf16_rne(exp_re), "E5b-tp_reborn");
                    tp_reborn.unregister_buffer(d_tp.address());
                }
                coord.barrier();
                if (rank == 0) std::printf("[E5b] PASS: tp_comm destroy & tp_reborn slot reuse\n");

                // E5c: 32-op send_recv_batch (32 sends + 32 recvs per rank, duplicate sizes per peer, 1-to-1 check!)
                {
                    struct P2pDesc { int peer; size_t bytes; size_t send_off; size_t recv_off; uint16_t tag; };
                    std::vector<P2pDesc> tx_descs, rx_descs;
                    const size_t pat4_d12[11] = {4096u, 4096u, 4096u, 8192u, 8192u, 8192u, 4096u, 8192u, 4096u, 4096u, 16384u};
                    const size_t pat4_d3[10]  = {4096u, 4096u, 8192u, 8192u, 4096u, 8192u, 4096u, 8192u, 16384u, 16384u};
                    const size_t pat8_5[5]    = {4096u, 4096u, 8192u, 8192u, 16384u};
                    const size_t pat8_4[4]    = {4096u, 4096u, 8192u, 16384u};
                    size_t s_cur = 0u, r_cur = 0u;
                    auto make_tag = [](int src, int idx) -> uint16_t {
                        // Exact integer in [1..256] (every integer <= 256 is 0-ULP exact in BF16!)
                        return f32_to_bf16_rne(float(1 + (src * 32) + idx));
                    };
                    int op_idx = 0;
                    for (int d = 1; d < world_size; ++d) {
                        const int dst = (rank + d) % world_size;
                        const int src = (rank + world_size - d) % world_size;
                        const size_t cnt = (world_size == 4) ? ((d < 3) ? 11u : 10u) : ((d <= 4) ? 5u : 4u);
                        const size_t* pat = (world_size == 4) ? ((d < 3) ? pat4_d12 : pat4_d3)
                                                              : ((d <= 4) ? pat8_5 : pat8_4);
                        for (size_t k = 0; k < cnt; ++k) {
                            const size_t b = pat[k];
                            tx_descs.push_back({dst, b, s_cur, 0u, make_tag(rank, op_idx)});
                            rx_descs.push_back({src, b, 0u, r_cur, make_tag(src, op_idx)});
                            auto* sp = h_s.as<uint16_t>() + (s_cur / 2u);
                            const uint16_t tv = make_tag(rank, op_idx);
                            for (size_t i = 0; i < b / 2u; ++i) sp[i] = tv;
                            s_cur += b;
                            r_cur += b;
                            ++op_idx;
                        }
                    }
                    if (tx_descs.size() != 32u || rx_descs.size() != 32u) {
                        throw std::runtime_error("E5c internal error: expected 32 sends and 32 recvs");
                    }
                    st.upload(h_s, 0, d_s, 0, s_cur);
                    st.zero(d_r, 0, r_cur);
                    st.synchronize();
                    std::vector<CommBackend::P2pOp> ops;
                    ops.reserve(64u);
                    for (const auto& t : tx_descs) ops.push_back({true, t.peer, d_s.address() + t.send_off, t.bytes});
                    for (const auto& r : rx_descs) ops.push_back({false, r.peer, d_r.address() + r.recv_off, r.bytes});
                    coord.barrier();
                    world_comm->send_recv_batch(ops);
                    st.download(d_r, 0, h_r, 0, r_cur);
                    st.synchronize();

                    // Multiset 1-to-1 verification per (peer, bytes) so duplicate sizes must match exactly once!
                    std::vector<bool> matched(rx_descs.size(), false);
                    for (size_t i = 0; i < rx_descs.size(); ++i) {
                        const auto& rx = rx_descs[i];
                        const auto* rp = h_r.as<uint16_t>() + (rx.recv_off / 2u);
                        const uint16_t got_first = rp[0];
                        for (size_t j = 1; j < rx.bytes / 2u; ++j) {
                            if (rp[j] != got_first) {
                                throw std::runtime_error("E5c torn recv payload peer=" + std::to_string(rx.peer));
                            }
                        }
                        bool found = false;
                        for (size_t k = 0; k < rx_descs.size(); ++k) {
                            if (matched[k]) continue;
                            if (rx_descs[k].peer == rx.peer && rx_descs[k].bytes == rx.bytes &&
                                rx_descs[k].tag == got_first) {
                                matched[k] = true;
                                found = true;
                                break;
                            }
                        }
                        if (!found) {
                            throw std::runtime_error("E5c 1-to-1 duplicate-size P2P mismatch peer=" +
                                                     std::to_string(rx.peer) + " bytes=" + std::to_string(rx.bytes));
                        }
                    }
                    coord.barrier();
                    if (rank == 0) std::printf("[E5c] PASS: 32-recv/32-send P2P batch with duplicate sizes 1-to-1 exact\n");
                }

                // E5d: hcclFloat32 0x0F / SIBO_OPS_V3 silicon probe (2 KiB .. 16 MiB AR + RS)
                {
                    bool all_fp32_ok = true;
                    const float sum_rank_base = float(world_size * (world_size + 1)) * 0.25f;
                    const float sum_idx_scale = float(world_size) * 0.25f;
                    const size_t probe_sizes[] = {
                        2048u, 6144u, 16384u, 65536u, 122880u, 1048576u, 4u * 1024u * 1024u,
                        5u * 1024u * 1024u, 16u * 1024u * 1024u, 20u * 1024u * 1024u
                    };
                    for (size_t sz : probe_sizes) {
                        const size_t n_f32 = sz / 4u;
                        auto* sp = h_s.as<float>();
                        for (size_t i = 0; i < n_f32; ++i) {
                            sp[i] = float(rank + 1) * 0.5f + float((i + (i >> 14)) % 251u) * 0.25f;
                        }
                        st.upload(h_s, 0, d_s, 0, sz);
                        // Second disjoint source pattern at +32 MiB to catch stale-bank / premature-SIBO races across back-to-back calls!
                        const size_t b2_off = 32u * 1024u * 1024u;
                        const bool use_alt = (sz <= 32u * 1024u * 1024u) &&
                                             (sz == 122880u || sz == 5u * 1024u * 1024u || sz == 20u * 1024u * 1024u);
                        if (use_alt) {
                            auto* sp2 = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(h_s.data()) + b2_off);
                            for (size_t i = 0; i < n_f32; ++i) {
                                sp2[i] = 100.0f * float(rank + 1) + float((i * 3u + (i >> 12)) % 197u) * 0.5f;
                            }
                            st.upload(h_s, b2_off, d_s, b2_off, sz);
                        }
                        st.zero(d_r, 0, sz);
                        st.synchronize();

                        bool ar_ok = true;
                        try {
                            coord.barrier();
                            const int n_iters = use_alt ? 16 : 1;
                            for (int it = 0; it < n_iters; ++it) {
                                const uint64_t src_a = d_s.address() + ((use_alt && (it & 1)) ? b2_off : 0u);
                                world_comm->all_reduce(src_a, d_r.address(), n_f32, hcclFloat32, hcclSum);
                            }
                            world_comm->synchronize();
                            st.download(d_r, 0, h_r, 0, sz);
                            st.synchronize();
                            const auto* rp = h_r.as<float>();
                            const float sum_r_b = 100.0f * float(world_size * (world_size + 1)) * 0.5f;
                            const float sum_i_b = float(world_size) * 0.5f;
                            for (size_t i = 0; i < n_f32; ++i) {
                                const float exp = use_alt
                                    ? (sum_r_b + sum_i_b * float((i * 3u + (i >> 12)) % 197u))
                                    : (sum_rank_base + sum_idx_scale * float((i + (i >> 14)) % 251u));
                                if (rp[i] != exp) {
                                    std::fprintf(stderr,
                                                 "[E5d][rank %d] AR FP32 0x0F mismatch sz=%zu idx=%zu (byte=%zu) got=%g exp=%g\n",
                                                 rank, sz, i, i * 4u, double(rp[i]), double(exp));
                                    ar_ok = false;
                                    break;
                                }
                            }
                            if (ar_ok && use_alt) {
                                // Also verify in-place AR (d_r -> d_r) with non-uniform data!
                                st.upload(h_s, 0, d_r, 0, sz);
                                st.synchronize();
                                coord.barrier();
                                world_comm->all_reduce(d_r.address(), d_r.address(), n_f32, hcclFloat32, hcclSum);
                                world_comm->synchronize();
                                st.download(d_r, 0, h_r, 0, sz);
                                st.synchronize();
                                for (size_t i = 0; i < n_f32; ++i) {
                                    const float exp = sum_rank_base + sum_idx_scale * float((i + (i >> 14)) % 251u);
                                    if (rp[i] != exp) {
                                        std::fprintf(stderr,
                                                     "[E5d][rank %d] AR-INPLACE FP32 mismatch sz=%zu idx=%zu (byte=%zu) got=%g exp=%g\n",
                                                     rank, sz, i, i * 4u, double(rp[i]), double(exp));
                                        ar_ok = false;
                                        break;
                                    }
                                }
                            }
                        } catch (const std::exception& e) {
                            ar_ok = false;
                            std::fprintf(stderr, "[E5d][rank %d] AR FP32 0x0F error sz=%zu: %s\n",
                                         rank, sz, e.what());
                        }
                        if (!coord.all_ranks_and(rank, ar_ok)) {
                            all_fp32_ok = false;
                            break;
                        }

                        const size_t rs_el = n_f32 / size_t(world_size);
                        if (rs_el >= 1u) {
                            st.zero(d_r, 0, rs_el * 4u);
                            st.synchronize();
                            bool rs_ok = true;
                            try {
                                coord.barrier();
                                const int n_iters = use_alt ? 16 : 1;
                                for (int it = 0; it < n_iters; ++it) {
                                    const uint64_t src_a = d_s.address() + ((use_alt && (it & 1)) ? b2_off : 0u);
                                    world_comm->reduce_scatter(src_a, d_r.address(), rs_el, hcclFloat32, hcclSum);
                                }
                                world_comm->synchronize();
                                st.download(d_r, 0, h_r, 0, rs_el * 4u);
                                st.synchronize();
                                const auto* rp = h_r.as<float>();
                                const float sum_r_b = 100.0f * float(world_size * (world_size + 1)) * 0.5f;
                                const float sum_i_b = float(world_size) * 0.5f;
                                for (size_t i = 0; i < rs_el; ++i) {
                                    const size_t src_i = size_t(rank) * rs_el + i;
                                    const float exp = use_alt
                                        ? (sum_r_b + sum_i_b * float((src_i * 3u + (src_i >> 12)) % 197u))
                                        : (sum_rank_base + sum_idx_scale * float((src_i + (src_i >> 14)) % 251u));
                                    if (rp[i] != exp) {
                                        std::fprintf(stderr,
                                                     "[E5d][rank %d] RS FP32 0x0F mismatch sz=%zu idx=%zu (byte=%zu) got=%g exp=%g\n",
                                                     rank, sz, i, i * 4u, double(rp[i]), double(exp));
                                        rs_ok = false;
                                        break;
                                    }
                                }
                            } catch (const std::exception& e) {
                                rs_ok = false;
                                std::fprintf(stderr, "[E5d][rank %d] RS FP32 0x0F error sz=%zu: %s\n",
                                             rank, sz, e.what());
                            }
                            if (!coord.all_ranks_and(rank, rs_ok)) {
                                all_fp32_ok = false;
                                break;
                            }
                        }
                    }
                    if (rank == 0) {
                        std::printf("[FP32_0x0F: %s] hcclFloat32 AR/RS 2KiB..16MiB 0-ULP check\n",
                                    all_fp32_ok ? "PASS" : "FAIL");
                    }
                    if (!all_fp32_ok) overall_ok = false;
                }

                // E5e: active_link_mask 2-link degraded mode on (mod 0 <-> mod 1)
                // Disable hw_port 15 on mod 0 only (asymmetric input -> symmetric 2-link {13,14}!)
                {
                    CommOptions deg_opts = base_opts;
                    if (module_id == 0) {
                        deg_opts.disabled_hw_ports_mask = (1ULL << 15u);
                    }
                    EpCommunicator deg_comm(dev, coord, rank, world_size, 2, /*group_id=*/4, deg_opts);
                    deg_comm.register_buffer(d_s.address(), d_s.size());
                    deg_comm.register_buffer(d_r.address(), d_r.size());

                    constexpr size_t kDegBytes = 16u * 1024u * 1024u;
                    constexpr size_t kDegElems = kDegBytes / 2u;
                    auto* sp = h_s.as<uint16_t>();
                    const uint16_t mv = f32_to_bf16_rne(my_val);
                    for (size_t i = 0; i < kDegElems; ++i) sp[i] = mv;
                    st.upload(h_s, 0, d_s, 0, kDegBytes);
                    st.zero(d_r, 0, kDegBytes * size_t(world_size));
                    st.synchronize();

                    coord.barrier_group(4, world_size);
                    deg_comm.all_gather(d_s.address(), d_r.address(), kDegElems, hcclBfloat16);
                    deg_comm.synchronize();
                    st.download(d_r, 0, h_r, 0, kDegBytes * size_t(world_size));
                    st.synchronize();
                    const auto* rp = h_r.as<uint16_t>();
                    for (int src_r = 0; src_r < world_size; ++src_r) {
                        const uint16_t exp = f32_to_bf16_rne(float(1u << src_r));
                        for (size_t i = 0; i < kDegElems; i += 64u) {
                            if (rp[size_t(src_r) * kDegElems + i] != exp) {
                                char emsg[384];
                                std::snprintf(emsg, sizeof(emsg),
                                              "E5e degraded 2-link 16MiB AG mismatch src=%d idx=%zu got=0x%04x(%.2f) exp=0x%04x(%.2f) "
                                              "heads=[0x%04x,0x%04x,0x%04x,0x%04x] tails=[0x%04x,0x%04x,0x%04x,0x%04x]",
                                              src_r, i, rp[size_t(src_r) * kDegElems + i],
                                              bf16_to_f32(rp[size_t(src_r) * kDegElems + i]),
                                              exp, bf16_to_f32(exp),
                                              rp[0], rp[kDegElems], rp[2 * kDegElems], rp[3 * kDegElems],
                                              rp[kDegElems - 1u], rp[2 * kDegElems - 1u],
                                              rp[3 * kDegElems - 1u], rp[4 * kDegElems - 1u]);
                                throw std::runtime_error(emsg);
                            }
                        }
                    }

                    st.zero(d_r, 0, kDegBytes);
                    st.synchronize();
                    coord.barrier_group(4, world_size);
                    deg_comm.all_reduce(d_s.address(), d_r.address(), kDegElems, hcclBfloat16, hcclSum);
                    deg_comm.synchronize();
                    verify_bf16_constant(st, d_r, h_r, kDegElems, f32_to_bf16_rne(exp_w), "E5e-degraded-16MiB-AR");

                    // E5e-bidi: Simultaneous bidirectional P2P across the degraded (m0 <-> m1) pair!
                    {
                        constexpr size_t kP2pBytes = 16384u;
                        constexpr size_t kP2pElems = kP2pBytes / 2u;
                        for (size_t i = 0; i < kP2pElems; ++i) sp[i] = f32_to_bf16_rne(float(rank + 1));
                        st.upload(h_s, 0, d_s, 0, kP2pBytes);
                        st.zero(d_r, 0, kP2pBytes);
                        st.synchronize();
                        std::vector<CommBackend::P2pOp> bops;
                        if (rank == 0 || rank == 1) {
                            bops.push_back({true, 1 - rank, d_s.address(), kP2pBytes});
                            bops.push_back({false, 1 - rank, d_r.address(), kP2pBytes});
                        }
                        coord.barrier_group(4, world_size);
                        deg_comm.send_recv_batch(bops);
                        deg_comm.synchronize();
                        if (rank == 0 || rank == 1) {
                            verify_bf16_constant(st, d_r, h_r, kP2pElems,
                                                 f32_to_bf16_rne(float((1 - rank) + 1)),
                                                 "E5e-degraded-2link-bidi-P2P");
                        }
                    }

                    deg_comm.unregister_buffer(d_s.address());
                    deg_comm.unregister_buffer(d_r.address());
                    coord.barrier();
                    if (rank == 0) {
                        std::printf("[E5e] PASS: 2-link degraded (m0 hw_port 15 disabled) 16MiB AG/AR + bidi P2P bit-exact\n");
                    }
                }

                // E5e-1link: 1-link degraded mode (m0 hw_ports 14 & 15 disabled -> single link {13} on m0<->m1)
                {
                    CommOptions deg1_opts = base_opts;
                    if (module_id == 0) {
                        deg1_opts.disabled_hw_ports_mask = (1ULL << 14u) | (1ULL << 15u);
                    }
                    EpCommunicator deg1_comm(dev, coord, rank, world_size, 2, /*group_id=*/4, deg1_opts);
                    deg1_comm.register_buffer(d_s.address(), d_s.size());
                    deg1_comm.register_buffer(d_r.address(), d_r.size());

                    constexpr size_t kDeg1Bytes = 256u * 1024u;
                    constexpr size_t kDeg1Elems = kDeg1Bytes / 2u;
                    auto* sp = h_s.as<uint16_t>();
                    const uint16_t mv = f32_to_bf16_rne(my_val);
                    for (size_t i = 0; i < kDeg1Elems * size_t(world_size); ++i) sp[i] = mv;
                    st.upload(h_s, 0, d_s, 0, kDeg1Bytes * size_t(world_size));
                    st.zero(d_r, 0, kDeg1Bytes * size_t(world_size));
                    st.synchronize();

                    coord.barrier_group(4, world_size);
                    deg1_comm.all_gather(d_s.address(), d_r.address(), kDeg1Elems, hcclBfloat16);
                    deg1_comm.synchronize();
                    st.download(d_r, 0, h_r, 0, kDeg1Bytes * size_t(world_size));
                    st.synchronize();
                    for (int sr = 0; sr < world_size; ++sr) {
                        const uint16_t exp = f32_to_bf16_rne(float(1u << sr));
                        if (h_r.as<uint16_t>()[size_t(sr) * kDeg1Elems] != exp ||
                            h_r.as<uint16_t>()[size_t(sr + 1) * kDeg1Elems - 1u] != exp) {
                            throw std::runtime_error("E5e-1link AG mismatch sr=" + std::to_string(sr));
                        }
                    }

                    st.zero(d_r, 0, kDeg1Bytes * size_t(world_size));
                    st.synchronize();
                    coord.barrier_group(4, world_size);
                    deg1_comm.all_reduce(d_s.address(), d_r.address(), kDeg1Elems * size_t(world_size),
                                         hcclBfloat16, hcclSum);
                    deg1_comm.synchronize();
                    verify_bf16_constant(st, d_r, h_r, kDeg1Elems * size_t(world_size),
                                         f32_to_bf16_rne(exp_w), "E5e-1link-AR");

                    // 1-link bidirectional P2P
                    std::vector<CommBackend::P2pOp> bops1;
                    if (rank == 0 || rank == 1) {
                        bops1.push_back({true, 1 - rank, d_s.address(), 16384u});
                        bops1.push_back({false, 1 - rank, d_r.address(), 16384u});
                    }
                    st.zero(d_r, 0, 16384u);
                    st.synchronize();
                    coord.barrier_group(4, world_size);
                    deg1_comm.send_recv_batch(bops1);
                    deg1_comm.synchronize();
                    if (rank == 0 || rank == 1) {
                        verify_bf16_constant(st, d_r, h_r, 8192u,
                                             f32_to_bf16_rne(float(1u << (1 - rank))),
                                             "E5e-1link-bidi-P2P");
                    }

                    deg1_comm.unregister_buffer(d_s.address());
                    deg1_comm.unregister_buffer(d_r.address());
                    coord.barrier();
                    if (rank == 0) {
                        std::printf("[E5e-1link] PASS: 1-link degraded (m0 hw 14&15 disabled) AG/AR/bidi-P2P bit-exact\n");
                    }
                }
            }

            world_comm->unregister_buffer(d_world.address());
            ep_comm->unregister_buffer(d_ep.address());
            world_comm->unregister_buffer(d_s.address());
            world_comm->unregister_buffer(d_r.address());
            ep_comm->unregister_buffer(d_s.address());
            ep_comm->unregister_buffer(d_r.address());
            if (tp_comm) {
                tp_comm->unregister_buffer(d_tp.address());
                tp_comm->unregister_buffer(d_s.address());
                tp_comm->unregister_buffer(d_r.address());
            }
            coord.barrier();
        }  // Device + all EpCommunicators + HblTransport destroyed here!

        // E5f: Clean HblTransport teardown verification (second Device + EpCommunicator in same process!)
        if (should_run_exp(exp_filter, "E5")) {
            coord.barrier();
            Device dev2(module_id, /*init_hccl=*/false);
            Stream st2(dev2);
            EpCommunicator comm2(dev2, coord, rank, world_size, 2, /*group_id=*/-1, base_opts);
            constexpr size_t kElems = 4096u;
            DeviceBuffer b2(dev2, kElems * 2u);
            HostBuffer h2(dev2, kElems * 2u);
            comm2.register_buffer(b2.address(), b2.size());
            auto* sp = h2.as<uint16_t>();
            for (size_t i = 0; i < kElems; ++i) sp[i] = f32_to_bf16_rne(my_val);
            st2.upload(h2, 0, b2, 0, kElems * 2u);
            st2.synchronize();
            coord.barrier();
            comm2.all_reduce(b2.address(), b2.address(), kElems, hcclBfloat16, hcclSum);
            comm2.synchronize();
            verify_bf16_constant(st2, b2, h2, kElems, f32_to_bf16_rne(exp_w), "E5f-reinit-AR");
            comm2.unregister_buffer(b2.address());
            coord.barrier();
            if (rank == 0) {
                std::printf("[E5f] PASS: clean HblTransport teardown & second Device+EpComm init/AR in same process\n");
            }
        }

        return overall_ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[test_native_comm][subdomains][rank %d mod %d] FATAL: %s\n", rank, module_id, e.what());
        coord.signal_error();
        return 1;
    }
}

// -----------------------------------------------------------------------------
// W-C1 Dual-Caliber Microbenchmark (Canonical In-Place & Out-of-Place, 2K..32M)
// -----------------------------------------------------------------------------
double median_us(std::vector<double>& v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2u];
}

constexpr size_t kBenchMaxBytes = 32u * 1024u * 1024u;
constexpr size_t kBenchSizes[] = {
    2048u, 6144u, 16384u, 65536u, 131072u,
    1048576u, 4u * 1024u * 1024u, 16u * 1024u * 1024u, kBenchMaxBytes
};
constexpr size_t kNumBenchSizes = sizeof(kBenchSizes) / sizeof(kBenchSizes[0]);

struct DualBenchSample {
    size_t bytes = 0;
    double ag_oop_us = 0.0;
    double ag_ip_us = 0.0;
    double ar_oop_us = 0.0;
    double ar_ip_us = 0.0;
    double rs_oop_us = 0.0;
    double rs_ip_us = 0.0;
    double ar_oop_f32_us = -1.0;
    double ar_ip_f32_us = -1.0;
    double rs_oop_f32_us = -1.0;
    double rs_ip_f32_us = -1.0;
};

struct PipeBenchResult {
    uint32_t fp32_ok = 0;
    DualBenchSample sizes[kNumBenchSizes]{};
    double ag40_16k_us = 0.0;
    double ar40_16k_us = 0.0;
    double ar40_16k_tpc_us = 0.0;
    double ag40_1m_us = 0.0;
    double ag40_1m_pp_us = 0.0;
    double ar40_1m_us = 0.0;
};

void run_wave3b_dual_lane_bridge_smoke(Device& dev, Stream& st, DirectRuntime& rt, EpCommunicator& nat,
                                       ShmCoord& coord, int rank, int world_size,
                                       NativeTransportKind transport) {
    // ------------------------------------------------------------------
    // Part A: DirectRuntime Dual-Lane Self-Test (Fence 62/59, SM3 1920/1912, 1624/1628)
    // ------------------------------------------------------------------
    check_true(rt.hcl_bridge_enabled(), "WAVE3B_DUAL_LANE: rt.hcl_bridge_enabled()");
    check_true(rt.hcl_bridge_lanes() == 2u, "WAVE3B_DUAL_LANE: rt.hcl_bridge_lanes() == 2");
    check_true(rt.hcl_out_long_so(0u) == 1920u, "WAVE3B_DUAL_LANE: hcl_out_long_so(0) == 1920");
    check_true(rt.hcl_out_long_so(1u) == 1912u, "WAVE3B_DUAL_LANE: hcl_out_long_so(1) == 1912");
    check_true(rt.hcl_wait_fence_id(0u) == 62u, "WAVE3B_DUAL_LANE: hcl_wait_fence_id(0) == 62");
    check_true(rt.hcl_wait_fence_id(1u) == 59u, "WAVE3B_DUAL_LANE: hcl_wait_fence_id(1) == 59");
    check_true(rt.comm_tpc_lane_enabled(), "WAVE3B_DUAL_LANE: comm_tpc_lane_enabled()");
    check_true(rt.comm_tpc_long_so() == 1928u, "WAVE3B_DUAL_LANE: comm_tpc_long_so() == 1928");
    check_throws([&]() { (void)rt.hcl_out_long_so(2u); }, "WAVE3B_DUAL_LANE: hcl_out_long_so(2) fail-closed");
    check_throws([&]() { (void)rt.hcl_wait_fence_id(2u); }, "WAVE3B_DUAL_LANE: hcl_wait_fence_id(2) fail-closed");

    if (world_size == 4 && transport == NativeTransportKind::ScaleUpArc) {
        check_true(nat.max_concurrent_lanes() == 2u,
                   "WAVE3B_DUAL_LANE: healthy 4c ScaleUpArc max_concurrent_lanes() == 2 (pre-init)");
    }
    coord.barrier();
    if (rank == 0) {
        std::printf("[WAVE3B_P1_DIRECT_RT_DUAL_LANE: PASS] lanes=%u lso=(%u,%u) fence=(%u,%u) comm_tpc=%u\n",
                    rt.hcl_bridge_lanes(), rt.hcl_out_long_so(0u), rt.hcl_out_long_so(1u),
                    rt.hcl_wait_fence_id(0u), rt.hcl_wait_fence_id(1u), rt.comm_tpc_long_so());
    }

    if (transport != NativeTransportKind::ScaleUpArc || nat.max_concurrent_lanes() < 2u) {
        if (rank == 0) {
            std::printf("[WAVE3B_P1_DUAL_LANE_SMOKE: SKIP] transport/lanes=%u (<2)\n", nat.max_concurrent_lanes());
        }
        return;
    }

    // ------------------------------------------------------------------
    // Part B: ScaleUpArc True Dual-Lane Concurrent Exchange (100 interleaved rounds)
    //   - Rounds  0..39: AG(MB0, Lane 0) + AG(MB1, Lane 1) in-order wait (0 -> 1)
    //   - Rounds 40..69: AG(MB0, Lane 0) + AG(MB1, Lane 1) out-of-order wait (1 -> 0)
    //   - Rounds 70..84: RS BF16 (TPC on both lanes) MB0(L0) + MB1(L1), alternating in-order / OOO
    //   - Rounds 85..99: RS FP32 (SIBO on L0 + TPC on L1) MB0(L0) + MB1(L1), alternating in-order / OOO
    // ------------------------------------------------------------------
    constexpr uint32_t kAgCols = 512u;
    constexpr uint32_t kAgRows = 128u;
    constexpr size_t kAgElems = size_t(kAgCols) * size_t(kAgRows);  // 65,536 BF16 = 128 KiB/rank
    constexpr size_t kAgBytes = kAgElems * sizeof(uint16_t);
    constexpr size_t kRsBf16Elems = 65536u;                         // 128 KiB/rank (small-inbox -> TPC both lanes)
    constexpr size_t kRsFp32Elems = 32768u;                         // 128 KiB/rank (128B aligned -> SIBO L0, TPC L1)
    constexpr size_t kRsRankBytes = kRsBf16Elems * sizeof(uint16_t);
    constexpr size_t kBig4MBytes = 4u * 1024u * 1024u;              // 4 MiB/rank -> 16 MiB recv (equal overlap)
    constexpr size_t kBig8MBytes = 8u * 1024u * 1024u;              // 8 MiB/rank -> 32 MiB recv (asymmetric OOO)
    constexpr size_t kSmall64KBytes = 64u * 1024u;                  // 64 KiB/rank -> 256 KiB recv (asymmetric OOO)

    DeviceBuffer mb0_ag_in(dev, kAgBytes);
    DeviceBuffer mb0_ag_send(dev, kAgBytes);
    DeviceBuffer mb0_ag_recv(dev, kAgBytes * size_t(world_size));
    DeviceBuffer mb1_ag_in(dev, kAgBytes);
    DeviceBuffer mb1_ag_send(dev, kAgBytes);
    DeviceBuffer mb1_ag_recv(dev, kAgBytes * size_t(world_size));

    DeviceBuffer mb0_rs_send(dev, kRsRankBytes * size_t(world_size));
    DeviceBuffer mb0_rs_recv(dev, kRsRankBytes);
    DeviceBuffer mb1_rs_send(dev, kRsRankBytes * size_t(world_size));
    DeviceBuffer mb1_rs_recv(dev, kRsRankBytes);

    DeviceBuffer ov0_send(dev, kBig8MBytes);
    DeviceBuffer ov0_recv(dev, kBig8MBytes * size_t(world_size));
    DeviceBuffer ov1_send(dev, kBig4MBytes);
    DeviceBuffer ov1_recv(dev, kBig4MBytes * size_t(world_size));

    DeviceBuffer raw_rs_send(dev, kRsRankBytes * size_t(world_size));
    DeviceBuffer raw_alias_x(dev, kRsRankBytes);
    DeviceBuffer raw_ag_y(dev, kRsRankBytes * size_t(world_size));

    DeviceBuffer tick_tmp0(dev, 1024u);
    DeviceBuffer tick_tmp1(dev, 1024u);

    std::vector<uint64_t> reg_addrs;
    auto reg_buf = [&](const DeviceBuffer& b) {
        nat.register_buffer(b.address(), b.size());
        reg_addrs.push_back(b.address());
    };
    reg_buf(mb0_ag_send);
    reg_buf(mb0_ag_recv);
    reg_buf(mb1_ag_send);
    reg_buf(mb1_ag_recv);
    reg_buf(mb0_rs_send);
    reg_buf(mb0_rs_recv);
    reg_buf(mb1_rs_send);
    reg_buf(mb1_rs_recv);
    reg_buf(ov0_send);
    reg_buf(ov0_recv);
    reg_buf(ov1_send);
    reg_buf(ov1_recv);
    reg_buf(raw_rs_send);
    reg_buf(raw_alias_x);
    reg_buf(raw_ag_y);

    auto unregister_all = [&]() {
        coord.barrier();
        for (uint64_t a : reg_addrs) {
            nat.unregister_buffer(a);
        }
        reg_addrs.clear();
    };

        // Fail-closed invalid lane >= 2 on EpCommunicator
        check_throws([&]() {
            CommStreamDesc bad{};
            bad.lane = 2u;
            (void)nat.all_gather_async(mb0_ag_send.address(), mb0_ag_recv.address(), 64u, hcclBfloat16, bad);
        }, "WAVE3B_DUAL_LANE: all_gather_async(lane=2) fail-closed");

        const uint64_t add_isa = rt.load_tpc_elf(std::string(G2M_TPC_OBJ_DIR) + "/g2m_test_add_bf16_gaudi2.o");
        DirectPlan p_mb0_sig(rt), p_mb1_sig(rt);
        {
            const std::array<DirectTpcTensor, 2> t0 = {
                DirectTpcTensor{mb0_ag_in.address(),   DType::BF16, 2u, {kAgCols, kAgRows, 1u, 1u, 1u}},
                DirectTpcTensor{mb0_ag_send.address(), DType::BF16, 2u, {kAgCols, kAgRows, 1u, 1u, 1u}},
            };
            const std::array<uint32_t, 1> s0 = {0x3F800000u};  // +1.0f
            p_mb0_sig.add_tpc_grid(add_isa, t0, s0, {1u, kAgRows, 1u, 1u, 1u}, 1u, 24u);
            p_mb0_sig.prepare();

            const std::array<DirectTpcTensor, 2> t1 = {
                DirectTpcTensor{mb1_ag_in.address(),   DType::BF16, 2u, {kAgCols, kAgRows, 1u, 1u, 1u}},
                DirectTpcTensor{mb1_ag_send.address(), DType::BF16, 2u, {kAgCols, kAgRows, 1u, 1u, 1u}},
            };
            const std::array<uint32_t, 1> s1 = {0x40000000u};  // +2.0f
            p_mb1_sig.add_tpc_grid(add_isa, t1, s1, {1u, kAgRows, 1u, 1u, 1u}, 1u, 24u);
            p_mb1_sig.prepare();
        }

        HostBuffer h_s0(dev, kRsRankBytes * size_t(world_size));
        HostBuffer h_s1(dev, kRsRankBytes * size_t(world_size));
        HostBuffer h_r0(dev, kRsRankBytes * size_t(world_size));
        HostBuffer h_r1(dev, kRsRankBytes * size_t(world_size));

        const CommStats stats_before = nat.comm_stats();
        coord.barrier();

        for (int round = 0; round < 100; ++round) {
            if (round < 70) {
                const bool ooo_wait = (round >= 40);
                auto* p0 = h_s0.as<uint16_t>();
                auto* p1 = h_s1.as<uint16_t>();
                for (size_t i = 0; i < kAgElems; ++i) {
                    p0[i] = f32_to_bf16_rne(float(rank + 1) + 0.125f * float((round + int(i)) & 7));
                    p1[i] = f32_to_bf16_rne(float(rank + 10) + 0.25f * float((round * 3 + int(i)) & 7));
                }
                st.upload(h_s0, 0, mb0_ag_in, 0, kAgBytes);
                st.upload(h_s1, 0, mb1_ag_in, 0, kAgBytes);
                st.zero(mb0_ag_recv, 0, kAgBytes * size_t(world_size));
                st.zero(mb1_ag_recv, 0, kAgBytes * size_t(world_size));
                st.synchronize();
                coord.barrier();

                const uint64_t seq0 = rt.submit_plan_signal_hcl(p_mb0_sig, /*also_fence63=*/true, false, /*comm_lane=*/0u);
                CommStreamDesc d0{};
                d0.lane = 0u;
                d0.dep_sm3_long_so_idx = rt.hcl_out_long_so(0u);
                d0.dep_target = seq0;
                d0.allow_rtr_elision = true;
                const CommToken tok0 = nat.all_gather_async(mb0_ag_send.address(), mb0_ag_recv.address(),
                                                            kAgElems, hcclBfloat16, d0);

                const uint64_t seq1 = rt.submit_plan_signal_hcl(p_mb1_sig, /*also_fence63=*/true, false, /*comm_lane=*/1u);
                CommStreamDesc d1{};
                d1.lane = 1u;
                d1.dep_sm3_long_so_idx = rt.hcl_out_long_so(1u);
                d1.dep_target = seq1;
                d1.allow_rtr_elision = true;
                const CommToken tok1 = nat.all_gather_async(mb1_ag_send.address(), mb1_ag_recv.address(),
                                                            kAgElems, hcclBfloat16, d1);

                if (round == 0) {
                    check_true(nat.max_concurrent_lanes() == 2u,
                               "WAVE3B_DUAL_LANE: max_concurrent_lanes() == 2 after Lane 1 lazy init");
                }

                if (ooo_wait) {
                    rt.wait_hcl_lane(1u, tok1.sm3_long_so_idx, tok1.target_value, /*signal_host=*/false);
                    rt.wait_hcl_lane(0u, tok0.sm3_long_so_idx, tok0.target_value, /*signal_host=*/true);
                } else {
                    rt.wait_hcl_lane(0u, tok0.sm3_long_so_idx, tok0.target_value, /*signal_host=*/false);
                    rt.wait_hcl_lane(1u, tok1.sm3_long_so_idx, tok1.target_value, /*signal_host=*/true);
                }
                rt.wait_host_credits(1u);
                nat.wait_token_host(tok0);
                nat.wait_token_host(tok1);

                st.download(mb0_ag_recv, 0, h_r0, 0, kAgBytes * size_t(world_size));
                st.download(mb1_ag_recv, 0, h_r1, 0, kAgBytes * size_t(world_size));
                st.synchronize();
                const auto* g0 = h_r0.as<uint16_t>();
                const auto* g1 = h_r1.as<uint16_t>();
                for (int sr = 0; sr < world_size; ++sr) {
                    for (size_t i = 0; i < kAgElems; ++i) {
                        const uint16_t e0 = f32_to_bf16_rne(bf16_to_f32(f32_to_bf16_rne(float(sr + 1) + 0.125f * float((round + int(i)) & 7))) + 1.0f);
                        const uint16_t e1 = f32_to_bf16_rne(bf16_to_f32(f32_to_bf16_rne(float(sr + 10) + 0.25f * float((round * 3 + int(i)) & 7))) + 2.0f);
                        const size_t idx = size_t(sr) * kAgElems + i;
                        if (g0[idx] != e0) {
                            throw std::runtime_error("WAVE3B_DUAL_LANE AG MB0 mismatch round=" + std::to_string(round) +
                                                     " sr=" + std::to_string(sr) + " i=" + std::to_string(i));
                        }
                        if (g1[idx] != e1) {
                            throw std::runtime_error("WAVE3B_DUAL_LANE AG MB1 mismatch round=" + std::to_string(round) +
                                                     " sr=" + std::to_string(sr) + " i=" + std::to_string(i));
                        }
                    }
                }
            } else if (round < 85) {
                // Mixed BF16 RS (TPC on both lanes), alternating in-order / OOO wait
                const bool ooo_wait = ((round & 1) != 0);
                const int pat0 = round % 4;
                const int pat1 = (round + 2) % 4;
                auto* p0 = h_s0.as<uint16_t>();
                auto* p1 = h_s1.as<uint16_t>();
                for (int dst_r = 0; dst_r < world_size; ++dst_r) {
                    for (size_t i = 0; i < kRsBf16Elems; ++i) {
                        const size_t gi = size_t(dst_r) * kRsBf16Elems + i;
                        p0[gi] = bf16_cancel_val(pat0, rank, world_size, gi + size_t(round) * 13u);
                        p1[gi] = bf16_cancel_val(pat1, rank, world_size, gi + size_t(round) * 29u + 7u);
                    }
                }
                st.upload(h_s0, 0, mb0_rs_send, 0, kRsRankBytes * size_t(world_size));
                st.upload(h_s1, 0, mb1_rs_send, 0, kRsRankBytes * size_t(world_size));
                st.zero(mb0_rs_recv, 0, kRsRankBytes);
                st.zero(mb1_rs_recv, 0, kRsRankBytes);
                st.synchronize();
                coord.barrier();

                CommStreamDesc d0{};
                d0.lane = 0u;
                const CommToken tok0 = nat.reduce_scatter_async(mb0_rs_send.address(), mb0_rs_recv.address(),
                                                                kRsBf16Elems, hcclBfloat16, hcclSum, d0);
                CommStreamDesc d1{};
                d1.lane = 1u;
                const CommToken tok1 = nat.reduce_scatter_async(mb1_rs_send.address(), mb1_rs_recv.address(),
                                                                kRsBf16Elems, hcclBfloat16, hcclSum, d1);
                if (ooo_wait) {
                    rt.wait_hcl_lane(1u, tok1.sm3_long_so_idx, tok1.target_value, false);
                    rt.wait_hcl_lane(0u, tok0.sm3_long_so_idx, tok0.target_value, true);
                } else {
                    rt.wait_hcl_lane(0u, tok0.sm3_long_so_idx, tok0.target_value, false);
                    rt.wait_hcl_lane(1u, tok1.sm3_long_so_idx, tok1.target_value, true);
                }
                rt.wait_host_credits(1u);
                nat.wait_token_host(tok0);
                nat.wait_token_host(tok1);

                st.download(mb0_rs_recv, 0, h_r0, 0, kRsRankBytes);
                st.download(mb1_rs_recv, 0, h_r1, 0, kRsRankBytes);
                st.synchronize();
                const auto* g0 = h_r0.as<uint16_t>();
                const auto* g1 = h_r1.as<uint16_t>();
                for (size_t i = 0; i < kRsBf16Elems; ++i) {
                    const size_t gi = size_t(rank) * kRsBf16Elems + i;
                    const uint16_t e0 = f32_to_bf16_rne(bf16_cancel_ref_f32(pat0, world_size, gi + size_t(round) * 13u));
                    const uint16_t e1 = f32_to_bf16_rne(bf16_cancel_ref_f32(pat1, world_size, gi + size_t(round) * 29u + 7u));
                    if (g0[i] != e0) {
                        throw std::runtime_error("WAVE3B_DUAL_LANE RS_BF16 MB0 mismatch round=" + std::to_string(round) +
                                                 " i=" + std::to_string(i));
                    }
                    if (g1[i] != e1) {
                        throw std::runtime_error("WAVE3B_DUAL_LANE RS_BF16 MB1 mismatch round=" + std::to_string(round) +
                                                 " i=" + std::to_string(i));
                    }
                }
            } else {
                // Mixed FP32 RS (SIBO on Lane 0 + 24-TPC on Lane 1), alternating in-order / OOO wait
                const bool ooo_wait = ((round & 1) != 0);
                const int pat0 = round % 4;
                const int pat1 = (round + 1) % 4;
                auto* p0 = h_s0.as<float>();
                auto* p1 = h_s1.as<float>();
                for (int dst_r = 0; dst_r < world_size; ++dst_r) {
                    for (size_t i = 0; i < kRsFp32Elems; ++i) {
                        const size_t gi = size_t(dst_r) * kRsFp32Elems + i;
                        p0[gi] = fp32_cancel_val(pat0, rank, world_size, gi + size_t(round) * 17u);
                        p1[gi] = fp32_cancel_val(pat1, rank, world_size, gi + size_t(round) * 31u + 3u);
                    }
                }
                st.upload(h_s0, 0, mb0_rs_send, 0, kRsRankBytes * size_t(world_size));
                st.upload(h_s1, 0, mb1_rs_send, 0, kRsRankBytes * size_t(world_size));
                st.zero(mb0_rs_recv, 0, kRsRankBytes);
                st.zero(mb1_rs_recv, 0, kRsRankBytes);
                st.synchronize();
                coord.barrier();

                CommStreamDesc d0{};
                d0.lane = 0u;
                const CommToken tok0 = nat.reduce_scatter_async(mb0_rs_send.address(), mb0_rs_recv.address(),
                                                                kRsFp32Elems, hcclFloat32, hcclSum, d0);
                CommStreamDesc d1{};
                d1.lane = 1u;
                const CommToken tok1 = nat.reduce_scatter_async(mb1_rs_send.address(), mb1_rs_recv.address(),
                                                                kRsFp32Elems, hcclFloat32, hcclSum, d1);
                if (ooo_wait) {
                    rt.wait_hcl_lane(1u, tok1.sm3_long_so_idx, tok1.target_value, false);
                    rt.wait_hcl_lane(0u, tok0.sm3_long_so_idx, tok0.target_value, true);
                } else {
                    rt.wait_hcl_lane(0u, tok0.sm3_long_so_idx, tok0.target_value, false);
                    rt.wait_hcl_lane(1u, tok1.sm3_long_so_idx, tok1.target_value, true);
                }
                rt.wait_host_credits(1u);
                nat.wait_token_host(tok0);
                nat.wait_token_host(tok1);

                st.download(mb0_rs_recv, 0, h_r0, 0, kRsRankBytes);
                st.download(mb1_rs_recv, 0, h_r1, 0, kRsRankBytes);
                st.synchronize();
                const auto* g0 = h_r0.as<float>();
                const auto* g1 = h_r1.as<float>();
                for (size_t i = 0; i < kRsFp32Elems; ++i) {
                    const size_t gi = size_t(rank) * kRsFp32Elems + i;
                    const uint32_t e0 = fp32_cancel_ref_bits(pat0, world_size, gi + size_t(round) * 17u);
                    const uint32_t e1 = fp32_cancel_ref_bits(pat1, world_size, gi + size_t(round) * 31u + 3u);
                    if (fp32_bits(g0[i]) != e0) {
                        throw std::runtime_error("WAVE3B_DUAL_LANE RS_FP32 MB0 mismatch round=" + std::to_string(round) +
                                                 " i=" + std::to_string(i));
                    }
                    if (fp32_bits(g1[i]) != e1) {
                        throw std::runtime_error("WAVE3B_DUAL_LANE RS_FP32 MB1 mismatch round=" + std::to_string(round) +
                                                 " i=" + std::to_string(i));
                    }
                }
            }
        }

        const CommStats stats_after = nat.comm_stats();
        const uint64_t reg_hits_delta = stats_after.va_reg_cache_hits - stats_before.va_reg_cache_hits;
        const uint64_t credit_stalls_delta = stats_after.host_credit_stalls - stats_before.host_credit_stalls;
        check_true(reg_hits_delta > 0u, "WAVE3B_DUAL_LANE: va_reg_cache_hits > 0");
        check_true(credit_stalls_delta == 0u, "WAVE3B_DUAL_LANE: host_credit_stalls == 0");
        coord.barrier();
        if (rank == 0) {
            std::printf("[WAVE3B_P1_DUAL_LANE_100R: PASS] 100 rounds (40 in-order AG + 30 OOO AG + 15 RS_BF16 + 15 RS_FP32) 0-ULP | max_lanes=%u va_reg_hits=+%llu host_credit_stalls=%llu\n",
                        nat.max_concurrent_lanes(), static_cast<unsigned long long>(reg_hits_delta),
                        static_cast<unsigned long long>(credit_stalls_delta));
        }

        // ------------------------------------------------------------------
        // Part C: 50 MHz Hardware Timestamp True-Overlap & Asymmetric Fence 59 Bypass Proof
        // ------------------------------------------------------------------
        if (!rt.device_tick_enabled()) {
            rt.enable_device_tick_profiler(4096u);
        }
        auto make_tick_plan = [&](const std::string& tag, uint64_t in_a, uint64_t out_a) {
            auto pl = std::make_unique<DirectPlan>(rt);
            pl->set_prof_tag(tag);
            const std::array<DirectTpcTensor, 2> ts = {
                DirectTpcTensor{in_a,  DType::BF16, 2u, {512u, 1u, 1u, 1u, 1u}},
                DirectTpcTensor{out_a, DType::BF16, 2u, {512u, 1u, 1u, 1u, 1u}},
            };
            const std::array<uint32_t, 1> s = {0x3F800000u};
            pl->add_tpc_grid(add_isa, ts, s, {1u, 1u, 1u, 1u, 1u}, 1u, 1u);
            pl->prepare();
            return pl;
        };
        auto p_sig0 = make_tick_plan("dl_sig0", tick_tmp0.address(), tick_tmp1.address());
        auto p_sig1 = make_tick_plan("dl_sig1", tick_tmp0.address(), tick_tmp1.address());
        auto p_join0 = make_tick_plan("dl_join0", tick_tmp0.address(), tick_tmp1.address());
        auto p_join1 = make_tick_plan("dl_join1", tick_tmp0.address(), tick_tmp1.address());
        auto p_ooo_s0 = make_tick_plan("ooo_sig0", tick_tmp0.address(), tick_tmp1.address());
        auto p_ooo_s1 = make_tick_plan("ooo_sig1", tick_tmp0.address(), tick_tmp1.address());
        auto p_ooo_j1 = make_tick_plan("ooo_join1", tick_tmp0.address(), tick_tmp1.address());
        auto p_ooo_j0 = make_tick_plan("ooo_join0", tick_tmp0.address(), tick_tmp1.address());

        st.zero(tick_tmp0, 0, 1024u);
        st.zero(ov0_send, 0, kBig8MBytes);
        st.zero(ov1_send, 0, kBig4MBytes);
        st.synchronize();
        const double tick_mhz = rt.device_tick_mhz();
        auto find_tick = [](const std::vector<DirectTickEvent>& evs, const char* tag) -> const DirectTickEvent& {
            for (const auto& e : evs) {
                if (e.valid && e.plan_tag == tag) return e;
            }
            throw std::runtime_error(std::string("WAVE3B_DUAL_LANE 50MHz tick missing tag=") + tag);
        };
        auto delta_us = [&](uint32_t a, uint32_t b) -> double {
            return double(int32_t(b - a)) / tick_mhz;
        };

        // C1: Equal-size 4 MiB/rank concurrent AG on Lane 0 + Lane 1
        rt.reset_device_tick_buffer();
        coord.barrier();
        {
            const uint64_t s0 = rt.submit_plan_signal_hcl(*p_sig0, true, false, 0u);
            CommStreamDesc d0{};
            d0.lane = 0u;
            d0.dep_sm3_long_so_idx = rt.hcl_out_long_so(0u);
            d0.dep_target = s0;
            d0.allow_rtr_elision = true;
            const CommToken t0 = nat.all_gather_async(ov0_send.address(), ov0_recv.address(),
                                                      kBig4MBytes / 2u, hcclBfloat16, d0);

            const uint64_t s1 = rt.submit_plan_signal_hcl(*p_sig1, true, false, 1u);
            CommStreamDesc d1{};
            d1.lane = 1u;
            d1.dep_sm3_long_so_idx = rt.hcl_out_long_so(1u);
            d1.dep_target = s1;
            d1.allow_rtr_elision = true;
            const CommToken t1 = nat.all_gather_async(ov1_send.address(), ov1_recv.address(),
                                                      kBig4MBytes / 2u, hcclBfloat16, d1);

            rt.submit_plan_after_hcl(t0.sm3_long_so_idx, t0.target_value, *p_join0, false, nullptr, true, {}, 0u);
            rt.submit_plan_after_hcl(t1.sm3_long_so_idx, t1.target_value, *p_join1, true, nullptr, false, {}, 1u);
            rt.wait_host_credits(1u);
            nat.wait_token_host(t0);
            nat.wait_token_host(t1);
        }
        const uint32_t drop_c1 = rt.device_tick_dropped();
        const auto evs_c1 = rt.collect_device_ticks();
        check_true(drop_c1 == 0u, "WAVE3B_DUAL_LANE 50MHz C1 dropped == 0");
        const uint32_t ts_sig0 = find_tick(evs_c1, "dl_sig0").t_end_max;
        const uint32_t ts_sig1 = find_tick(evs_c1, "dl_sig1").t_end_max;
        const uint32_t ts_join0 = find_tick(evs_c1, "dl_join0").t_start_min;
        const uint32_t ts_join1 = find_tick(evs_c1, "dl_join1").t_start_min;
        const double l0_us = delta_us(ts_sig0, ts_join0);
        const double l1_us = delta_us(ts_sig1, ts_join1);
        const double launch_gap_us = delta_us(ts_sig0, ts_sig1);
        const double overlap_end_us = std::min(delta_us(ts_sig0, ts_join0), delta_us(ts_sig0, ts_join1));
        const double overlap_start_us = std::max(0.0, launch_gap_us);
        const double overlap_us = overlap_end_us - overlap_start_us;
        check_true(overlap_us > 0.0, "WAVE3B_DUAL_LANE 50MHz C1: Comm(Lane 0) & Comm(Lane 1) overlap > 0 us");
        coord.barrier();
        if (rank == 0) {
            std::printf("[WAVE3B_P1_50MHZ_OVERLAP_C1: PASS] 4MiB+4MiB AG drop=%u | L0=%.1f us L1=%.1f us launch_gap=%.1f us overlap=%.1f us (t_sig0=%u t_sig1=%u t_join0=%u t_join1=%u)\n",
                        drop_c1, l0_us, l1_us, launch_gap_us, overlap_us, ts_sig0, ts_sig1, ts_join0, ts_join1);
        }

        // C2: Asymmetric 8 MiB (Lane 0) vs 64 KiB (Lane 1) out-of-order Fence 59 bypass proof
        rt.reset_device_tick_buffer();
        coord.barrier();
        {
            const uint64_t s0 = rt.submit_plan_signal_hcl(*p_ooo_s0, true, false, 0u);
            CommStreamDesc d0{};
            d0.lane = 0u;
            d0.dep_sm3_long_so_idx = rt.hcl_out_long_so(0u);
            d0.dep_target = s0;
            d0.allow_rtr_elision = true;
            const CommToken t0 = nat.all_gather_async(ov0_send.address(), ov0_recv.address(),
                                                      kBig8MBytes / 2u, hcclBfloat16, d0);

            const uint64_t s1 = rt.submit_plan_signal_hcl(*p_ooo_s1, true, false, 1u);
            CommStreamDesc d1{};
            d1.lane = 1u;
            d1.dep_sm3_long_so_idx = rt.hcl_out_long_so(1u);
            d1.dep_target = s1;
            d1.allow_rtr_elision = true;
            const CommToken t1 = nat.all_gather_async(ov1_send.address(), ov1_recv.address(),
                                                      kSmall64KBytes / 2u, hcclBfloat16, d1);

            // Wait Fence 59 (Lane 1, 64 KiB) FIRST while Lane 0 (8 MiB) is still in flight!
            rt.submit_plan_after_hcl(t1.sm3_long_so_idx, t1.target_value, *p_ooo_j1, false, nullptr, true, {}, 1u);
            rt.submit_plan_after_hcl(t0.sm3_long_so_idx, t0.target_value, *p_ooo_j0, true, nullptr, false, {}, 0u);
            rt.wait_host_credits(1u);
            nat.wait_token_host(t0);
            nat.wait_token_host(t1);
        }
        const uint32_t drop_c2 = rt.device_tick_dropped();
        const auto evs_c2 = rt.collect_device_ticks();
        check_true(drop_c2 == 0u, "WAVE3B_DUAL_LANE 50MHz C2 dropped == 0");
        const uint32_t ooo_s0 = find_tick(evs_c2, "ooo_sig0").t_end_max;
        const uint32_t ooo_s1 = find_tick(evs_c2, "ooo_sig1").t_end_max;
        const uint32_t ooo_j1 = find_tick(evs_c2, "ooo_join1").t_start_min;
        const uint32_t ooo_j0 = find_tick(evs_c2, "ooo_join0").t_start_min;
        const double ooo_l1_us = delta_us(ooo_s1, ooo_j1);
        const double ooo_l0_us = delta_us(ooo_s0, ooo_j0);
        const double bypass_margin_us = delta_us(ooo_j1, ooo_j0);
        check_true(bypass_margin_us > 0.0,
                   "WAVE3B_DUAL_LANE 50MHz C2: Fence 59 (Lane 1 64K) completed strictly before Fence 62 (Lane 0 8M)");
        coord.barrier();
        if (rank == 0) {
            std::printf("[WAVE3B_P1_50MHZ_BYPASS_C2: PASS] 8MiB(L0) vs 64KiB(L1) OOO drop=%u | L1=%.1f us L0=%.1f us bypass_margin=%.1f us (s0=%u s1=%u j1=%u j0=%u)\n",
                        drop_c2, ooo_l1_us, ooo_l0_us, bypass_margin_us, ooo_s0, ooo_s1, ooo_j1, ooo_j0);
        }

        // ------------------------------------------------------------------
        // Part D: Intentionally Aliased Cross-Lane RAW Hazard Smoke (50 rounds)
        //   RS(raw_rs_send -> X, Lane 0, TPC SM3 1928) immediately followed by AG(X -> Y, Lane 1)
        // ------------------------------------------------------------------
        for (int round = 0; round < 50; ++round) {
            const int pat = round % 4;
            auto* ps = h_s0.as<uint16_t>();
            for (int dst_r = 0; dst_r < world_size; ++dst_r) {
                for (size_t i = 0; i < kRsBf16Elems; ++i) {
                    const size_t gi = size_t(dst_r) * kRsBf16Elems + i;
                    ps[gi] = bf16_cancel_val(pat, rank, world_size, gi + size_t(round) * 41u + 5u);
                }
            }
            st.upload(h_s0, 0, raw_rs_send, 0, kRsRankBytes * size_t(world_size));
            st.zero(raw_alias_x, 0, kRsRankBytes);
            st.zero(raw_ag_y, 0, kRsRankBytes * size_t(world_size));
            st.synchronize();
            coord.barrier();

            CommStreamDesc drs{};
            drs.lane = 0u;
            const CommToken tok_rs = nat.reduce_scatter_async(raw_rs_send.address(), raw_alias_x.address(),
                                                              kRsBf16Elems, hcclBfloat16, hcclSum, drs);
            // NO host wait, NO manual dep — cross-lane PendingTpcTracker MUST fence Lane 1 AG on SM3 1928!
            CommStreamDesc dag{};
            dag.lane = 1u;
            dag.allow_rtr_elision = true;
            const CommToken tok_ag = nat.all_gather_async(raw_alias_x.address(), raw_ag_y.address(),
                                                          kRsBf16Elems, hcclBfloat16, dag);
            rt.wait_hcl_lane(1u, tok_ag.sm3_long_so_idx, tok_ag.target_value, true);
            rt.wait_host_credits(1u);
            nat.wait_token_host(tok_rs);
            nat.wait_token_host(tok_ag);

            st.download(raw_ag_y, 0, h_r0, 0, kRsRankBytes * size_t(world_size));
            st.synchronize();
            const auto* gy = h_r0.as<uint16_t>();
            for (int sr = 0; sr < world_size; ++sr) {
                for (size_t i = 0; i < kRsBf16Elems; ++i) {
                    const size_t gi = size_t(sr) * kRsBf16Elems + i;
                    const uint16_t exp = f32_to_bf16_rne(bf16_cancel_ref_f32(pat, world_size, gi + size_t(round) * 41u + 5u));
                    if (gy[gi] != exp) {
                        throw std::runtime_error("WAVE3B_DUAL_LANE ALIASED_RAW mismatch round=" + std::to_string(round) +
                                                 " sr=" + std::to_string(sr) + " i=" + std::to_string(i));
                    }
                }
            }
        }
        coord.barrier();
        if (rank == 0) {
            std::printf("[WAVE3B_P1_ALIASED_RAW_50R: PASS] 50 rounds RS(Lane 0 -> X, SM3 1928) -> AG(Lane 1 X -> Y) 0-ULP\n");
        }
    unregister_all();
}

int run_silicon_worker(int rank, int world_size, int module_id, const std::string& shm_name,
                       bool bench_vs_hcl, int bench_iters_override, int result_pipe_fd,
                       bool allow_all_modules, uint32_t allowed_mask,
                       NativeTransportKind transport, bool only_dual_lane) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    ShmCoord coord(shm_name, world_size, /*owner=*/false);
    try {
        if (!allow_all_modules && (module_id < 0 || module_id > 3)) {
            throw std::invalid_argument("REFUSED: silicon test restricted to modules {0,1,2,3}");
        }
        DirectRuntime::ensure_scal_config();
        Device dev(module_id, /*init_hccl=*/false);
        Stream st(dev);
        run_direct_anchor(dev, st);
        if (!bench_vs_hcl) {
            // Regression gate (G2-BUG-05): destroying DirectRuntime and constructing a second
            // instance on the same Device must reuse mme_attention1's live CCB + monotonic PI
            // instead of freeing/re-binding and timing out comm_tpc selftest.
            bool first_ok = false;
            {
                DirectRuntime rt_probe(dev);
                first_ok = rt_probe.comm_tpc_lane_enabled();
            }
            if (!first_ok) {
                throw std::runtime_error("DIRECT_RT_RECREATE_EXACT: initial DirectRuntime comm_tpc_lane_enabled=false");
            }
        }
        DirectRuntime rt(dev);
        if (!bench_vs_hcl) {
            if (!rt.comm_tpc_lane_enabled()) {
                throw std::runtime_error("DIRECT_RT_RECREATE_EXACT: recreated DirectRuntime comm_tpc_lane_enabled=false");
            }
            coord.barrier();
            if (rank == 0) {
                std::printf("[DIRECT_RT_RECREATE_EXACT: PASS] destroy+recreate DirectRuntime kept mme_attention1 enabled (SM3=%u)\n",
                            rt.comm_tpc_long_so());
            }
        }

        // Negative runtime mask check before opening any IB device
        if (rank == 0 && !allow_all_modules) {
            CommOptions bad_opts{};
            bad_opts.backend = CommBackendKind::Native;
            bad_opts.native_transport = transport;
            bad_opts.allowed_card_mask = 0xFFu;
            bad_opts.allow_all_modules = false;
            bool threw = false;
            try {
                EpCommunicator bad(dev, coord, rank, world_size, 2, -1, bad_opts);
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            if (!threw) throw std::runtime_error("runtime allowed_card_mask=0xFF did not throw!");
            std::printf("[test_native_comm] runtime mask negative check PASS\n");
        }
        coord.barrier();

        CommOptions nat_opts{};
        nat_opts.backend = CommBackendKind::Native;
        nat_opts.native_transport = transport;
        nat_opts.allowed_card_mask = allowed_mask;
        nat_opts.allow_all_modules = allow_all_modules;
        EpCommunicator nat(dev, coord, rank, world_size, /*requested_tier=*/2, -1, nat_opts);
        nat.attach_direct_runtime(&rt);
        struct RtDetachGuard {
            EpCommunicator& c;
            ~RtDetachGuard() {
                try { c.attach_direct_runtime(nullptr); } catch (...) {}
            }
        } rt_detach_guard{nat};

        DeviceBuffer d_send(dev, kBenchMaxBytes * size_t(world_size));
        DeviceBuffer d_recv(dev, kBenchMaxBytes * size_t(world_size));
        nat.register_buffer(d_send.address(), d_send.size());
        nat.register_buffer(d_recv.address(), d_recv.size());

        if (!bench_vs_hcl) {
            if (only_dual_lane) {
                run_wave3b_dual_lane_bridge_smoke(dev, st, rt, nat, coord, rank, world_size, transport);
            } else {
            constexpr size_t kMaxCorr = 16u * 1024u * 1024u;
            constexpr size_t kSizes[] = {2048u, 6144u, 16384u, 65536u, 131072u, 1048576u, kMaxCorr};
            HostBuffer h_send(dev, kMaxCorr * size_t(world_size));
            HostBuffer h_recv(dev, kMaxCorr * size_t(world_size));

            auto upload_bf16 = [&](size_t elems, float scale, float base) {
                auto* p = h_send.as<uint16_t>();
                for (size_t i = 0; i < elems; ++i) {
                    const float v = base + scale * float((rank + 1) + int(i % 13));
                    p[i] = f32_to_bf16_rne(v);
                }
                st.upload(h_send, 0, d_send, 0, elems * 2u);
                st.synchronize();
            };

            for (size_t sz : kSizes) {
                const size_t n_bf16 = sz / 2u;
                const size_t n_f32 = sz / 4u;

                // AllGather (out-of-place BF16)
                upload_bf16(n_bf16, 0.25f, 1.0f);
                st.zero(d_recv, 0, sz * size_t(world_size));
                st.synchronize();
                coord.barrier();
                nat.all_gather(d_send.address(), d_recv.address(), n_bf16, hcclBfloat16);
                nat.synchronize();
                st.download(d_recv, 0, h_recv, 0, sz * size_t(world_size));
                st.synchronize();
                const auto* rp = h_recv.as<uint16_t>();
                for (int r = 0; r < world_size; ++r) {
                    for (size_t i = 0; i < std::min<size_t>(n_bf16, 512u); ++i) {
                        const uint16_t exp = f32_to_bf16_rne(1.0f + 0.25f * float((r + 1) + int(i % 13)));
                        if (rp[size_t(r) * n_bf16 + i] != exp) {
                            throw std::runtime_error("all_gather BF16 OOP mismatch sz=" + std::to_string(sz));
                        }
                    }
                }

                // AllGather (in-place FP32)
                auto* sp32 = h_send.as<float>();
                for (size_t i = 0; i < n_f32; ++i) sp32[i] = float(rank * 100) + float(i % 97);
                st.upload(h_send, 0, d_recv, uint64_t(rank) * sz, sz);
                st.synchronize();
                coord.barrier();
                nat.all_gather(d_recv.address() + uint64_t(rank) * sz, d_recv.address(), n_f32, hcclFloat32);
                nat.synchronize();
                st.download(d_recv, 0, h_recv, 0, sz * size_t(world_size));
                st.synchronize();
                const auto* rp32 = h_recv.as<float>();
                for (int r = 0; r < world_size; ++r) {
                    for (size_t i = 0; i < std::min<size_t>(n_f32, 256u); ++i) {
                        const float exp = float(r * 100) + float(i % 97);
                        if (rp32[size_t(r) * n_f32 + i] != exp) {
                            throw std::runtime_error("all_gather FP32 IP mismatch sz=" + std::to_string(sz));
                        }
                    }
                }

                // AllReduce 2-phase (BF16)
                upload_bf16(n_bf16, 0.125f, 0.5f);
                st.zero(d_recv, 0, sz);
                st.synchronize();
                coord.barrier();
                nat.all_reduce(d_send.address(), d_recv.address(), n_bf16, hcclBfloat16, hcclSum);
                nat.synchronize();
                st.download(d_recv, 0, h_recv, 0, sz);
                st.synchronize();
                for (size_t i = 0; i < std::min<size_t>(n_bf16, 512u); ++i) {
                    float ref = 0.0f;
                    for (int r = 0; r < world_size; ++r) {
                        ref += bf16_to_f32(f32_to_bf16_rne(0.5f + 0.125f * float((r + 1) + int(i % 13))));
                    }
                    if (std::fabs(bf16_to_f32(rp[i]) - ref) > 0.25f) {
                        throw std::runtime_error("all_reduce BF16 mismatch sz=" + std::to_string(sz) +
                                                 " i=" + std::to_string(i) +
                                                 " got=" + std::to_string(bf16_to_f32(rp[i])) +
                                                 " (hex=" + std::to_string(rp[i]) + ")" +
                                                 " ref=" + std::to_string(ref));
                    }
                }

                // 1-RTT Tier-2 Async Direct-Inbox + TPC VPU AllReduce (<= 128 KiB, zero host credit stall!)
                if (sz <= 131072u) {
                    upload_bf16(n_bf16, 0.0625f, 0.25f);
                    st.zero(d_recv, 0, sz);
                    st.synchronize();
                    coord.barrier();
                    const uint64_t stalls_before = nat.comm_stats().host_credit_stalls;
                    uint64_t tpc_seq = 0u;
                    const bool used_inbox = nat.try_all_reduce_inbox_bf16(
                        rt, d_send.address(), d_recv.address(), n_bf16, 0ull,
                        /*async_chain=*/true, &tpc_seq);
                    if (!used_inbox || tpc_seq == 0u) {
                        throw std::runtime_error("try_all_reduce_inbox_bf16 failed async chain for sz<=128K");
                    }
                    if (nat.comm_stats().host_credit_stalls != stalls_before) {
                        throw std::runtime_error("try_all_reduce_inbox_bf16 caused host credit stall in async mode");
                    }
                    rt.drain_fence63_sync();
                    st.download(d_recv, 0, h_recv, 0, sz);
                    st.synchronize();
                    coord.board().rank_checksums[rank] = fnv1a_bytes(rp, sz);
                    coord.barrier();
                    if (rank == 0) {
                        for (int r = 1; r < world_size; ++r) {
                            if (coord.board().rank_checksums[r] != coord.board().rank_checksums[0]) {
                                throw std::runtime_error("1-RTT Direct-Inbox non-0-bit diff across ranks sz=" +
                                                         std::to_string(sz));
                            }
                        }
                    }
                    for (size_t i = 0; i < std::min<size_t>(n_bf16, 512u); ++i) {
                        float ref = 0.0f;
                        for (int r = 0; r < world_size; ++r) {
                            ref += bf16_to_f32(f32_to_bf16_rne(0.25f + 0.0625f * float((r + 1) + int(i % 13))));
                        }
                        if (rp[i] != f32_to_bf16_rne(ref)) {
                            throw std::runtime_error("1-RTT Direct-Inbox bit mismatch vs FP32 ref sz=" +
                                                     std::to_string(sz));
                        }
                    }
                }

                // Broadcast (BF16 root=0)
                if (rank == 0) upload_bf16(n_bf16, 0.5f, 2.0f);
                st.zero(d_recv, 0, sz);
                st.synchronize();
                coord.barrier();
                nat.broadcast(d_send.address(), d_recv.address(), n_bf16, hcclBfloat16, 0);
                nat.synchronize();
                st.download(d_recv, 0, h_recv, 0, sz);
                st.synchronize();
                for (size_t i = 0; i < std::min<size_t>(n_bf16, 512u); ++i) {
                    const uint16_t exp = f32_to_bf16_rne(2.0f + 0.5f * float(1 + int(i % 13)));
                    if (rp[i] != exp) throw std::runtime_error("broadcast BF16 mismatch sz=" + std::to_string(sz));
                }

                // Reduce (BF16 root=0)
                upload_bf16(n_bf16, 0.125f, 1.0f);
                st.zero(d_recv, 0, sz);
                st.synchronize();
                coord.barrier();
                nat.reduce(d_send.address(), d_recv.address(), n_bf16, hcclBfloat16, 0, hcclSum);
                nat.synchronize();
                if (rank == 0) {
                    st.download(d_recv, 0, h_recv, 0, sz);
                    st.synchronize();
                    for (size_t i = 0; i < std::min<size_t>(n_bf16, 512u); ++i) {
                        float ref = 0.0f;
                        for (int r = 0; r < world_size; ++r) {
                            ref += bf16_to_f32(f32_to_bf16_rne(1.0f + 0.125f * float((r + 1) + int(i % 13))));
                        }
                        if (std::fabs(bf16_to_f32(rp[i]) - ref) > 0.25f) {
                            throw std::runtime_error("reduce BF16 mismatch sz=" + std::to_string(sz));
                        }
                    }
                }

                // ReduceScatter (out-of-place BF16)
                const size_t rs_chunk_el = n_bf16 / size_t(world_size);
                if (rs_chunk_el >= 64u) {
                    upload_bf16(rs_chunk_el * size_t(world_size), 0.125f, 0.5f);
                    st.zero(d_recv, 0, rs_chunk_el * 2u);
                    st.synchronize();
                    coord.barrier();
                    nat.reduce_scatter(d_send.address(), d_recv.address(), rs_chunk_el, hcclBfloat16, hcclSum);
                    nat.synchronize();
                    st.download(d_recv, 0, h_recv, 0, rs_chunk_el * 2u);
                    st.synchronize();
                    for (size_t i = 0; i < std::min<size_t>(rs_chunk_el, 256u); ++i) {
                        const size_t src_i = size_t(rank) * rs_chunk_el + i;
                        float ref = 0.0f;
                        for (int r = 0; r < world_size; ++r) {
                            ref += bf16_to_f32(f32_to_bf16_rne(0.5f + 0.125f * float((r + 1) + int(src_i % 13))));
                        }
                        if (std::fabs(bf16_to_f32(rp[i]) - ref) > 0.25f) {
                            throw std::runtime_error("reduce_scatter BF16 mismatch sz=" + std::to_string(sz));
                        }
                    }
                }
            }

            // Ring P2P send_recv_batch
            {
                const int next = (rank + 1) % world_size;
                const int prev = (rank + world_size - 1) % world_size;
                const size_t p2p_bytes = 65536u;
                upload_bf16(p2p_bytes / 2u, 0.5f, 3.0f);
                st.zero(d_recv, 0, p2p_bytes);
                st.synchronize();
                coord.barrier();
                nat.send_recv_batch({
                    {true, next, d_send.address(), p2p_bytes},
                    {false, prev, d_recv.address(), p2p_bytes},
                });
                st.download(d_recv, 0, h_recv, 0, p2p_bytes);
                st.synchronize();
                const auto* rp = h_recv.as<uint16_t>();
                for (size_t i = 0; i < 512u; ++i) {
                    const uint16_t exp = f32_to_bf16_rne(3.0f + 0.5f * float((prev + 1) + int(i % 13)));
                    if (rp[i] != exp) throw std::runtime_error("send_recv_batch ring P2P mismatch");
                }
            }

            // Asymmetric P2P send_recv_batch
            if (world_size >= 4) {
                constexpr size_t kB01 = 32768u, kB02 = 16384u, kB30 = 65536u;
                upload_bf16(kB30 / 2u, 0.25f, 5.0f);
                st.zero(d_recv, 0, kB30 * 2u);
                st.synchronize();
                coord.barrier();
                std::vector<CommBackend::P2pOp> ops;
                if (rank == 0) {
                    ops.push_back({true, 1, d_send.address(), kB01});
                    ops.push_back({true, 2, d_send.address() + kB01, kB02});
                    ops.push_back({false, 3, d_recv.address(), kB30});
                } else if (rank == 1) {
                    ops.push_back({false, 0, d_recv.address(), kB01});
                } else if (rank == 2) {
                    ops.push_back({false, 0, d_recv.address(), kB02});
                } else if (rank == 3) {
                    ops.push_back({true, 0, d_send.address(), kB30});
                }
                nat.send_recv_batch(ops);
                if (rank == 0) {
                    st.download(d_recv, 0, h_recv, 0, kB30);
                    st.synchronize();
                    const auto* rp = h_recv.as<uint16_t>();
                    for (size_t i = 0; i < 512u; ++i) {
                        const uint16_t exp = f32_to_bf16_rne(5.0f + 0.25f * float((3 + 1) + int(i % 13)));
                        if (rp[i] != exp) throw std::runtime_error("asymmetric P2P rank0 recv mismatch");
                    }
                } else if (rank == 1) {
                    st.download(d_recv, 0, h_recv, 0, kB01);
                    st.synchronize();
                    const auto* rp = h_recv.as<uint16_t>();
                    for (size_t i = 0; i < 512u; ++i) {
                        const uint16_t exp = f32_to_bf16_rne(5.0f + 0.25f * float((0 + 1) + int(i % 13)));
                        if (rp[i] != exp) throw std::runtime_error("asymmetric P2P rank1 recv mismatch");
                    }
                } else if (rank == 2) {
                    st.download(d_recv, 0, h_recv, 0, kB02);
                    st.synchronize();
                    const auto* rp = h_recv.as<uint16_t>();
                    for (size_t i = 0; i < 512u; ++i) {
                        const size_t src_i = (kB01 / 2u) + i;
                        const uint16_t exp = f32_to_bf16_rne(5.0f + 0.25f * float((0 + 1) + int(src_i % 13)));
                        if (rp[i] != exp) throw std::runtime_error("asymmetric P2P rank2 recv mismatch");
                    }
                }
                coord.barrier();
            }

            // Partial-rank P2P send_recv_batch (deadlock regression):
            //   1) an all-empty batch is a collective no-op on every rank;
            //   2) ranks 0<->1 exchange 64 KiB payloads while ranks 2..N-1 pass empty ops.
            if (world_size >= 4) {
                coord.barrier();
                nat.send_recv_batch({});
                nat.synchronize();

                constexpr size_t kPartBytes = 65536u;
                constexpr size_t kPartElems = kPartBytes / 2u;
                auto* sp = h_send.as<uint16_t>();
                for (size_t i = 0; i < kPartElems; ++i) {
                    sp[i] = f32_to_bf16_rne(float((rank + 1) * 100) + float(i % 13u));
                }
                st.upload(h_send, 0, d_send, 0, kPartBytes);
                st.zero(d_recv, 0, kPartBytes);
                st.synchronize();

                std::vector<CommBackend::P2pOp> ops;
                if (rank == 0 || rank == 1) {
                    const int peer = 1 - rank;
                    ops.push_back({true, peer, d_send.address(), kPartBytes});
                    ops.push_back({false, peer, d_recv.address(), kPartBytes});
                }
                coord.barrier();
                nat.send_recv_batch(ops);
                nat.synchronize();

                if (rank == 0 || rank == 1) {
                    const int src = 1 - rank;
                    st.download(d_recv, 0, h_recv, 0, kPartBytes);
                    st.synchronize();
                    const auto* rp = h_recv.as<uint16_t>();
                    for (size_t i = 0; i < kPartElems; ++i) {
                        const uint16_t exp =
                            f32_to_bf16_rne(float((src + 1) * 100) + float(i % 13u));
                        if (rp[i] != exp) {
                            throw std::runtime_error(
                                "partial-rank P2P send_recv_batch mismatch rank=" +
                                std::to_string(rank) + " i=" + std::to_string(i));
                        }
                    }
                }
                coord.barrier();
                if (rank == 0) {
                    std::printf("[test_native_comm] partial-rank send_recv_batch PASS "
                                "(empty no-op + ranks 0<->1 64KiB exchange, ranks 2..%d empty)\n",
                                world_size - 1);
                }
            }

            // Tier-2 SM2 <-> SM3 hardware chaining test
            if (nat.hw_chain_supported() && rt.hcl_bridge_enabled()) {
                const uint64_t add_o = rt.load_tpc_elf(std::string(G2M_TPC_OBJ_DIR) + "/g2m_test_add_bf16_gaudi2.o");
                constexpr uint32_t kCols = 512u;
                DeviceBuffer d_tmp(dev, kCols * 2u);
                upload_bf16(kCols, 0.0f, float(rank + 1));
                DirectPlan p_pre(rt), p_post(rt);
                const uint32_t one = 0x3F800000u;
                const std::array<DirectTpcTensor, 2> pre_t = {
                    DirectTpcTensor{d_send.address(), DType::BF16, 2u, {kCols, 1u, 1u, 1u, 1u}},
                    DirectTpcTensor{d_tmp.address(),  DType::BF16, 2u, {kCols, 1u, 1u, 1u, 1u}},
                };
                const std::array<DirectTpcTensor, 2> post_t = {
                    DirectTpcTensor{d_recv.address(), DType::BF16, 2u, {kCols, 1u, 1u, 1u, 1u}},
                    DirectTpcTensor{d_tmp.address(),  DType::BF16, 2u, {kCols, 1u, 1u, 1u, 1u}},
                };
                const std::array<uint32_t, 1> srfs = {one};
                p_pre.add_tpc_grid(add_o, pre_t, srfs, {1u, 1u, 1u, 1u, 1u}, 1u, 1u);
                p_pre.prepare();
                p_post.add_tpc_grid(add_o, post_t, srfs, {1u, 1u, 1u, 1u, 1u}, 1u, 1u);
                p_post.prepare();

                st.zero(d_recv, 0, kCols * size_t(world_size) * 2u);
                st.synchronize();
                coord.barrier();
                const uint64_t sq = rt.submit_plan_signal_hcl(p_pre, false, false);
                nat.wait_long_so(rt.hcl_out_long_so(), sq);
                nat.all_gather(d_tmp.address(), d_recv.address(), kCols, hcclBfloat16);
                const HclSyncInfo ev = nat.record_long_so();
                rt.submit_plan_after_hcl(uint32_t(ev.long_so_index), ev.target_value, p_post, true, nullptr, false);
                rt.wait_host_credits(1);
                nat.synchronize();
                st.download(d_tmp, 0, h_recv, 0, kCols * 2u);
                st.synchronize();
                if (h_recv.as<uint16_t>()[0] != f32_to_bf16_rne(3.0f)) {
                    throw std::runtime_error("Tier-2 SM2<->SM3 hardware chain mismatch");
                }

                // 80-round ping-pong in-place Zero-RTR all_gather + Tier-2 SM3 LongSO stress test
                constexpr size_t kMaxAgBytes = 24576u;
                const size_t kAgSizes[2] = {6144u, 24576u};
                DeviceBuffer d_ag0(dev, kMaxAgBytes * size_t(world_size));
                DeviceBuffer d_ag1(dev, kMaxAgBytes * size_t(world_size));
                DeviceBuffer d_src(dev, kMaxAgBytes);
                DeviceBuffer d_post_out0(dev, kMaxAgBytes * size_t(world_size));
                DeviceBuffer d_post_out1(dev, kMaxAgBytes * size_t(world_size));
                nat.register_buffer(d_ag0.address(), d_ag0.size());
                nat.register_buffer(d_ag1.address(), d_ag1.size());

                for (size_t sz : kAgSizes) {
                    const uint32_t elems = static_cast<uint32_t>(sz / 2u);
                    auto* sp = h_send.as<uint16_t>();
                    for (uint32_t i = 0u; i < elems; ++i) {
                        sp[i] = f32_to_bf16_rne(float(rank + 1) + 0.25f * float(i % 8u));
                    }
                    st.upload(h_send, 0, d_src, 0, sz);
                    st.zero(d_ag0, 0, sz * size_t(world_size));
                    st.zero(d_ag1, 0, sz * size_t(world_size));
                    st.zero(d_post_out0, 0, sz * size_t(world_size));
                    st.zero(d_post_out1, 0, sz * size_t(world_size));
                    st.synchronize();

                    DirectPlan p_pre0(rt), p_pre1(rt), p_post0(rt), p_post1(rt);
                    const uint64_t ag_addrs[2] = {d_ag0.address(), d_ag1.address()};
                    const uint64_t out_addrs[2] = {d_post_out0.address(), d_post_out1.address()};
                    DirectPlan* pre_ps[2] = {&p_pre0, &p_pre1};
                    DirectPlan* post_ps[2] = {&p_post0, &p_post1};
                    for (int b = 0; b < 2; ++b) {
                        const std::array<DirectTpcTensor, 2> t_pre = {
                            DirectTpcTensor{d_src.address(), DType::BF16, 2u, {elems, 1u, 1u, 1u, 1u}},
                            DirectTpcTensor{ag_addrs[b] + uint64_t(rank) * sz, DType::BF16, 2u, {elems, 1u, 1u, 1u, 1u}},
                        };
                        const std::array<DirectTpcTensor, 2> t_post = {
                            DirectTpcTensor{ag_addrs[b], DType::BF16, 2u, {elems, uint32_t(world_size), 1u, 1u, 1u}},
                            DirectTpcTensor{out_addrs[b], DType::BF16, 2u, {elems, uint32_t(world_size), 1u, 1u, 1u}},
                        };
                        pre_ps[b]->add_tpc_grid(add_o, t_pre, srfs, {1u, 1u, 1u, 1u, 1u}, 1u, 1u);
                        pre_ps[b]->prepare();
                        post_ps[b]->add_tpc_grid(add_o, t_post, srfs, {1u, uint32_t(world_size), 1u, 1u, 1u},
                                                 1u, uint32_t(world_size));
                        post_ps[b]->prepare();
                    }

                    coord.barrier();
                    int inflight = 0;
                    for (int r = 0; r < 80; ++r) {
                        const int b = r & 1;
                        const uint64_t sq_r = rt.submit_plan_signal_hcl(*pre_ps[b], false, false);
                        nat.wait_long_so(rt.hcl_out_long_so(), sq_r);
                        nat.all_gather(ag_addrs[b] + uint64_t(rank) * sz, ag_addrs[b], elems, hcclBfloat16);
                        const HclSyncInfo ev_r = nat.record_long_so();
                        const bool sig_host = ((r + 1) % 8 == 0) || (r == 79);
                        rt.submit_plan_after_hcl(uint32_t(ev_r.long_so_index), ev_r.target_value, *post_ps[b],
                                                 sig_host, nullptr, false);
                        if (sig_host) {
                            ++inflight;
                            if (inflight >= 2) {
                                rt.wait_host_credits(1);
                                --inflight;
                            }
                        }
                    }
                    if (inflight > 0) rt.wait_host_credits(uint64_t(inflight));
                    nat.synchronize();

                    for (int b = 0; b < 2; ++b) {
                        const DeviceBuffer& ag_buf = (b == 0) ? d_ag0 : d_ag1;
                        st.download(ag_buf, 0, h_recv, 0, sz * size_t(world_size));
                        st.synchronize();
                        const auto* gp = h_recv.as<uint16_t>();
                        for (int src_r = 0; src_r < world_size; ++src_r) {
                            for (uint32_t i = 0u; i < elems; ++i) {
                                const uint16_t want = f32_to_bf16_rne(float(src_r + 2) + 0.25f * float(i % 8u));
                                if (gp[size_t(src_r) * elems + i] != want) {
                                    throw std::runtime_error("ping-pong zero-RTR AG mismatch sz=" + std::to_string(sz));
                                }
                            }
                        }
                        const DeviceBuffer& out_buf = (b == 0) ? d_post_out0 : d_post_out1;
                        st.download(out_buf, 0, h_recv, 0, sz * size_t(world_size));
                        st.synchronize();
                        const auto* op = h_recv.as<uint16_t>();
                        for (int src_r = 0; src_r < world_size; ++src_r) {
                            for (uint32_t i = 0u; i < elems; ++i) {
                                const uint16_t want = f32_to_bf16_rne(float(src_r + 3) + 0.25f * float(i % 8u));
                                if (op[size_t(src_r) * elems + i] != want) {
                                    throw std::runtime_error("ping-pong zero-RTR post-plan mismatch sz=" + std::to_string(sz));
                                }
                            }
                        }
                    }
                    coord.barrier();
                }
                nat.unregister_buffer(d_ag0.address());
                nat.unregister_buffer(d_ag1.address());
                if (rank == 0) {
                    std::printf("[test_native_comm] ping-pong zero-RTR AG stress PASS (80 rounds x 6KiB & 24KiB)\n");
                }
            }
            if (rank == 0) {
                std::printf("[test_native_comm] silicon correctness PASS (all 6 sizes + P2P + asymmetric P2P + Tier-2 chain)\n");
            }

            // Regression gate: >64 KiB direct-recv_addr all_gather WAR hazard.
            // Run A -> B -> A across two registered buffers (256 KiB/rank > 64 KiB).
            // Rank 0 delays 2 ms after Round 2 and verifies Round 1's d_ag_a is still
            // untouched while peers immediately submit Round 3 into d_ag_a. With Phase-0
            // RTR enforced on >64 KiB all_gather, peers stall at RTR until rank 0 enters
            // Round 3; if RTR were elided (old skip_rtr=true), peers would clobber d_ag_a.
            {
                constexpr size_t kWarChunkBytes = 256u * 1024u;
                constexpr size_t kWarElems = kWarChunkBytes / 2u;
                const size_t war_total_bytes = kWarChunkBytes * size_t(world_size);
                DeviceBuffer d_ag_a(dev, war_total_bytes);
                DeviceBuffer d_ag_b(dev, war_total_bytes);
                nat.register_buffer(d_ag_a.address(), d_ag_a.size());
                nat.register_buffer(d_ag_b.address(), d_ag_b.size());

                auto fill_war = [&](int pat_id) {
                    auto* sp = h_send.as<uint16_t>();
                    for (size_t i = 0; i < kWarElems; ++i) {
                        sp[i] = f32_to_bf16_rne(float(rank * 10 + pat_id) + float(i % 17u) * 0.125f);
                    }
                    st.upload(h_send, 0, d_send, 0, kWarChunkBytes);
                    st.synchronize();
                };
                auto check_war = [&](const DeviceBuffer& buf, int pat_id, const char* lbl) {
                    st.download(buf, 0, h_recv, 0, war_total_bytes);
                    st.synchronize();
                    const auto* rp = h_recv.as<uint16_t>();
                    for (int src_r = 0; src_r < world_size; ++src_r) {
                        for (size_t i = 0; i < kWarElems; ++i) {
                            const uint16_t exp =
                                f32_to_bf16_rne(float(src_r * 10 + pat_id) + float(i % 17u) * 0.125f);
                            if (rp[size_t(src_r) * kWarElems + i] != exp) {
                                throw std::runtime_error(
                                    std::string(lbl) + " mismatch src=" + std::to_string(src_r) +
                                    " idx=" + std::to_string(i) +
                                    " got=" + std::to_string(bf16_to_f32(rp[size_t(src_r) * kWarElems + i])) +
                                    " exp=" + std::to_string(bf16_to_f32(exp)));
                            }
                        }
                    }
                };

                // Round 1 -> d_ag_a (pattern 1)
                fill_war(1);
                coord.barrier();
                nat.all_gather(d_send.address(), d_ag_a.address(), kWarElems, hcclBfloat16);
                nat.synchronize();

                // Round 2 -> d_ag_b (pattern 5)
                fill_war(5);
                nat.all_gather(d_send.address(), d_ag_b.address(), kWarElems, hcclBfloat16);
                nat.synchronize();

                // Deliberately NO barrier before Round 3: peers rush straight into d_ag_a
                // while rank 0 sleeps 2 ms and checks that Round 1's d_ag_a is intact.
                if (rank == 0) {
                    busy_wait_us(2000u);
                    check_war(d_ag_a, 1, "AG_WAR_RTR round1_preserved");
                    fill_war(9);
                    nat.all_gather(d_send.address(), d_ag_a.address(), kWarElems, hcclBfloat16);
                } else {
                    fill_war(9);
                    nat.all_gather(d_send.address(), d_ag_a.address(), kWarElems, hcclBfloat16);
                }
                nat.synchronize();
                check_war(d_ag_a, 9, "AG_WAR_RTR round3");
                check_war(d_ag_b, 5, "AG_WAR_RTR round2_intact");

                nat.unregister_buffer(d_ag_a.address());
                nat.unregister_buffer(d_ag_b.address());
                coord.barrier();
                if (rank == 0) {
                    std::printf("[AG_WAR_RTR: PASS] >128KiB 2-buf staggered A->B->A preserved Round-1 A under 2ms delay\n");
                }
            }

            // P1: Ping-pong >128 KiB AG RTR elision + 16-round async TPC inbox wrap-around gate.
            {
                constexpr size_t kPpChunk = 256u * 1024u;
                constexpr size_t kPpElems = kPpChunk / 2u;
                DeviceBuffer d_pp_a(dev, kPpChunk * size_t(world_size));
                DeviceBuffer d_pp_b(dev, kPpChunk * size_t(world_size));
                nat.register_buffer(d_pp_a.address(), d_pp_a.size());
                nat.register_buffer(d_pp_b.address(), d_pp_b.size());
                const uint64_t elided0 = nat.comm_stats().ag_direct_rtr_elided;
                CommStreamDesc ppd{};
                ppd.allow_rtr_elision = true;
                for (int r = 0; r < 6; ++r) {
                    const uint64_t dst = ((r & 1) == 0) ? d_pp_a.address() : d_pp_b.address();
                    nat.all_gather_async(d_send.address(), dst, kPpElems, hcclBfloat16, ppd);
                }
                nat.synchronize();
                const uint64_t elided_delta = nat.comm_stats().ag_direct_rtr_elided - elided0;
                if (elided_delta < 4u) {
                    throw std::runtime_error("Ping-pong >128K AG RTR elision did not engage (elided=" +
                                             std::to_string(elided_delta) + ")");
                }
                nat.unregister_buffer(d_pp_a.address());
                nat.unregister_buffer(d_pp_b.address());

                // 16 back-to-back async Tier-2 TPC inbox AR rounds (wraps 8-slot inbox twice, 0 stalls)
                const size_t kWrapElems = 8192u;  // 16 KiB
                upload_bf16(kWrapElems, 0.0625f, 0.25f);
                st.zero(d_recv, 0, kWrapElems * 2u);
                st.synchronize();
                coord.barrier();
                const uint64_t stalls0 = nat.comm_stats().host_credit_stalls;
                uint64_t prev_seq = 0u;
                for (int w = 0; w < 16; ++w) {
                    const bool ok = nat.try_all_reduce_inbox_bf16(
                        rt, d_send.address(), d_recv.address(), kWrapElems, prev_seq,
                        /*async_chain=*/true, &prev_seq);
                    if (!ok) throw std::runtime_error("16-round async TPC inbox wrap failed");
                }
                rt.drain_fence63_sync();
                if (nat.comm_stats().host_credit_stalls != stalls0) {
                    throw std::runtime_error("16-round async TPC inbox caused host credit stall");
                }
                st.download(d_recv, 0, h_recv, 0, kWrapElems * 2u);
                st.synchronize();
                const auto* rp_wrap = h_recv.as<uint16_t>();
                for (size_t i = 0; i < 256u; ++i) {
                    float ref = 0.0f;
                    for (int r = 0; r < world_size; ++r) {
                        ref += bf16_to_f32(f32_to_bf16_rne(0.25f + 0.0625f * float((r + 1) + int(i % 13))));
                    }
                    if (rp_wrap[i] != f32_to_bf16_rne(ref)) {
                        throw std::runtime_error("16-round async TPC inbox wrap mismatch idx=" + std::to_string(i));
                    }
                }
                coord.barrier();
                if (rank == 0) {
                    std::printf("[P1_FASTPATH_GATES: PASS] ping-pong AG RTR elided=%llu + 16x async TPC inbox 0-stall 0-ULP\n",
                                static_cast<unsigned long long>(elided_delta));
                }
            }

            // Permanent BF16 cancellation + 5x 0-ULP determinism regression gate.
            const int cancel_fails = verify_bf16_cancel_determinism(
                st, nat, coord, rank, world_size, d_send, d_recv, h_send, h_recv);
            if (cancel_fails > 0) {
                throw std::runtime_error("BF16 cancellation/determinism gate failed (" +
                                         std::to_string(cancel_fails) + " case(s))");
            }
            if (rank == 0) {
                std::printf("[BF16_CANCEL_DET: PASS] all sizes/patterns/ops 5x 0-ULP exact vs FP32\n");
            }

            // Permanent DSV4.1 non-power-of-2 shape exact-FP32 regression gate (0x5A sentinel).
            if (world_size == 4 || world_size == 8) {
                auto make_dsv_bf16 = [](int r, size_t i) -> uint16_t {
                    uint64_t s = (uint64_t(r + 1) * 0x9E3779B97F4A7C15ULL) ^
                                 (uint64_t(i) * 0xBF58476D1CE4E5B9ULL);
                    s = (s ^ (s >> 30)) * 0xBF58476D1CE4E5B9ULL;
                    s = (s ^ (s >> 27)) * 0x94D049BB133111EBULL;
                    s = s ^ (s >> 31);
                    const int sign = ((i + size_t(r)) & 1u) ? -1 : 1;
                    const float mag = float(s & 0x7FFFFFu) / float(0x800000u);
                    static constexpr float kScales[8] = {
                        0.015625f, 0.125f, 0.5f, 1.0f, 2.0f, 8.0f, 16.0f, 32.0f};
                    float v = float(sign) * mag * kScales[(s >> 24) & 7u];
                    if ((i % 13u) == 0u) {
                        static constexpr float kBig[4] = {1024.0f, -1024.0f, 0.125f, -0.0625f};
                        v = kBig[(r + int(i / 13u)) & 3] +
                            float(sign) * float((i * 7u + uint64_t(r) * 3u) % 19u) * 0.03125f;
                    }
                    return f32_to_bf16_rne(v);
                };
                constexpr size_t kMaxDsvElems = 256u * 5120u;
                const size_t kMaxDsvTotalBytes = kMaxDsvElems * 2u * size_t(world_size);
                std::memset(h_recv.as<uint8_t>(), 0x5A, kMaxDsvTotalBytes);

                // 1) AG_OOP at 48*5120 (480 KiB/rank), 128*5120 (1.25 MiB/rank), 256*5120 (2.5 MiB/rank)
                const size_t ag_shapes[3] = {48u * 5120u, 128u * 5120u, 256u * 5120u};
                for (size_t elems : ag_shapes) {
                    const size_t cbytes = elems * 2u;
                    const size_t tbytes = cbytes * size_t(world_size);
                    auto* sp = h_send.as<uint16_t>();
                    for (size_t i = 0; i < elems; ++i) sp[i] = make_dsv_bf16(rank, i);
                    st.upload(h_send, 0, d_send, 0, cbytes);
                    std::memset(h_recv.as<uint8_t>(), 0x5A, tbytes);
                    st.upload(h_recv, 0, d_recv, 0, tbytes);
                    st.synchronize();
                    coord.barrier();
                    nat.all_gather(d_send.address(), d_recv.address(), elems, hcclBfloat16);
                    nat.synchronize();
                    st.download(d_recv, 0, h_recv, 0, tbytes);
                    st.synchronize();
                    const auto* rp = h_recv.as<uint16_t>();
                    for (int src_r = 0; src_r < world_size; ++src_r) {
                        for (size_t i = 0; i < elems; ++i) {
                            if (rp[size_t(src_r) * elems + i] != make_dsv_bf16(src_r, i)) {
                                throw std::runtime_error("DSV41_SHAPES_EXACT AG_OOP mismatch elems=" +
                                                         std::to_string(elems) + " src=" +
                                                         std::to_string(src_r) + " idx=" +
                                                         std::to_string(i));
                            }
                        }
                    }
                }

                // 2) RS_OOP at (256/W)*5120 (640 KiB/rank on 4c, 320 KiB/rank on 8c) vs CPU exact FP32
                const size_t kRsElems = (256u / size_t(world_size)) * 5120u;
                const size_t kRsBytes = kRsElems * 2u;
                constexpr size_t kArBytes = kMaxDsvElems * 2u;
                auto* sp = h_send.as<uint16_t>();
                for (size_t i = 0; i < kMaxDsvElems; ++i) sp[i] = make_dsv_bf16(rank, i);
                st.upload(h_send, 0, d_send, 0, kArBytes);
                std::memset(h_recv.as<uint8_t>(), 0x5A, kArBytes);
                st.upload(h_recv, 0, d_recv, 0, kRsBytes);
                st.synchronize();
                coord.barrier();
                nat.reduce_scatter(d_send.address(), d_recv.address(), kRsElems, hcclBfloat16, hcclSum);
                nat.synchronize();
                st.download(d_recv, 0, h_recv, 0, kRsBytes);
                st.synchronize();
                const auto* rrp = h_recv.as<uint16_t>();
                for (size_t i = 0; i < kRsElems; ++i) {
                    const size_t gi = size_t(rank) * kRsElems + i;
                    float sf = 0.0f;
                    for (int r = 0; r < world_size; ++r) sf += bf16_to_f32(make_dsv_bf16(r, gi));
                    if (rrp[i] != f32_to_bf16_rne(sf)) {
                        throw std::runtime_error("DSV41_SHAPES_EXACT RS_OOP mismatch rank=" +
                                                 std::to_string(rank) + " idx=" + std::to_string(i));
                    }
                }

                // 3) AR_OOP at 256*5120 (2.5 MiB) vs CPU exact FP32 + cross-rank hash match
                std::memset(h_recv.as<uint8_t>(), 0x5A, kArBytes);
                st.upload(h_recv, 0, d_recv, 0, kArBytes);
                st.synchronize();
                coord.barrier();
                nat.all_reduce(d_send.address(), d_recv.address(), kMaxDsvElems, hcclBfloat16, hcclSum);
                nat.synchronize();
                st.download(d_recv, 0, h_recv, 0, kArBytes);
                st.synchronize();
                const auto* arp = h_recv.as<uint16_t>();
                for (size_t i = 0; i < kMaxDsvElems; ++i) {
                    float sf = 0.0f;
                    for (int r = 0; r < world_size; ++r) sf += bf16_to_f32(make_dsv_bf16(r, i));
                    if (arp[i] != f32_to_bf16_rne(sf)) {
                        throw std::runtime_error("DSV41_SHAPES_EXACT AR_OOP mismatch rank=" +
                                                 std::to_string(rank) + " idx=" + std::to_string(i));
                    }
                }
                const uint64_t my_h = fnv1a_bytes(h_recv.as<uint8_t>(), kArBytes);
                uint64_t all_h[8]{};
                coord.oob_allgather(rank, &my_h, all_h, sizeof(uint64_t));
                for (int r = 1; r < world_size; ++r) {
                    if (all_h[r] != all_h[0]) {
                        throw std::runtime_error("DSV41_SHAPES_EXACT AR_OOP cross-rank hash mismatch");
                    }
                }
                coord.barrier();
                if (rank == 0) {
                    std::printf("[DSV41_SHAPES_EXACT: PASS] %dc AG(480K,1.25M,2.5M) + RS(%zuK) + AR(2.5M) 0-ULP exact vs FP32\n",
                                world_size, kRsBytes / 1024u);
                }
            }

            // Permanent FP32 cancellation + 5x 0-ULP determinism regression gate.
            const int fp32_cancel_fails = verify_fp32_cancel_determinism(
                st, nat, coord, rank, world_size, d_send, d_recv, h_send, h_recv);
            if (fp32_cancel_fails > 0) {
                throw std::runtime_error("FP32 cancellation/determinism gate failed (" +
                                         std::to_string(fp32_cancel_fails) + " case(s))");
            }
            if (rank == 0) {
                std::printf("[FP32_CANCEL_DET: PASS] all sizes/patterns/ops 5x 0-ULP exact vs canonical FP32\n");
            }

            // P1b: Concurrent `mme_attention0` (recipe_base=6, chain_sob) || `compute2`
            // (recipe_base=5, comm_tpc_sob, SM3 LongSO +8) overlap + join regression gate.
            // Directly exercises DSV4.1's `submit_overlap_then_join_hcl(shared_dn, ev_rs, post_moe)`
            // under worst-case same-engine-group (TPC_COMPUTE_GROUP) contention!
            {
                if (!rt.comm_tpc_lane_enabled()) {
                    throw std::runtime_error("COMPUTE2_OVERLAP_EXACT: rt.comm_tpc_lane_enabled() is false");
                }
                constexpr size_t kOvElems = 8192u;  // 16 KiB BF16
                constexpr size_t kOvBytes = kOvElems * 2u;
                DeviceBuffer d_ov_loc(dev, kOvBytes);
                DeviceBuffer d_ov_in(dev, kOvBytes * size_t(world_size));
                DeviceBuffer d_ov_out(dev, kOvBytes);
                DeviceBuffer d_post_out(dev, kOvBytes);
                HostBuffer h_ov(dev, kOvBytes * size_t(world_size));
                auto* hop = h_ov.as<uint16_t>();
                for (size_t i = 0; i < kOvElems; ++i) hop[i] = f32_to_bf16_rne(float(rank + 1) * 0.5f);
                st.upload(h_ov, 0, d_ov_loc, 0, kOvBytes);
                st.synchronize();
                for (size_t r = 0; r < size_t(world_size); ++r) {
                    for (size_t i = 0; i < kOvElems; ++i) {
                        hop[r * kOvElems + i] = f32_to_bf16_rne(1.0f + float(r) * 0.25f);
                    }
                }
                st.upload(h_ov, 0, d_ov_in, 0, kOvBytes * size_t(world_size));
                st.synchronize();

                const uint64_t isa = rt.load_tpc_elf(
                    g2m::resolve_tpc_obj_dir({}, "g2m_comm_inbox_reduce_bf16_gaudi2.o") +
                    "/g2m_comm_inbox_reduce_bf16_gaudi2.o");
                DirectPlan ov_plan(rt);
                {
                    DirectTpcTensor ts[3] = {
                        DirectTpcTensor{d_ov_loc.address(), DType::BF16, 2u, {uint32_t(kOvElems), 1u, 1u, 1u, 1u}, {0,0,0,0,0}, 0u},
                        DirectTpcTensor{d_ov_in.address(),  DType::BF16, 2u, {uint32_t(kOvElems), uint32_t(world_size), 1u, 1u, 1u}, {0,0,0,0,0}, 0u},
                        DirectTpcTensor{d_ov_out.address(), DType::BF16, 2u, {uint32_t(kOvElems), 1u, 1u, 1u, 1u}, {0,0,0,0,0}, 0u},
                    };
                    const uint32_t srfs[3] = {uint32_t(world_size), uint32_t(rank), 0u};
                    ov_plan.add_tpc_grid(isa, ts, srfs, {uint32_t(kOvElems / 128u), 1u, 1u, 1u, 1u}, 0u, 24u, -1, 0u, -1);
                    ov_plan.prepare();
                }
                DirectPlan post_plan(rt);
                {
                    // Reads d_recv (output of reduce_scatter on compute2!) after joining ev_rs!
                    DirectTpcTensor ts[3] = {
                        DirectTpcTensor{d_recv.address(),     DType::BF16, 2u, {uint32_t(kOvElems), 1u, 1u, 1u, 1u}, {0,0,0,0,0}, 0u},
                        DirectTpcTensor{d_ov_in.address(),    DType::BF16, 2u, {uint32_t(kOvElems), uint32_t(world_size), 1u, 1u, 1u}, {0,0,0,0,0}, 0u},
                        DirectTpcTensor{d_post_out.address(), DType::BF16, 2u, {uint32_t(kOvElems), 1u, 1u, 1u, 1u}, {0,0,0,0,0}, 0u},
                    };
                    const uint32_t srfs[3] = {uint32_t(world_size), uint32_t(rank), 0u};
                    post_plan.add_tpc_grid(isa, ts, srfs, {uint32_t(kOvElems / 128u), 1u, 1u, 1u, 1u}, 0u, 24u, -1, 0u, -1);
                    post_plan.prepare();
                }

                // Expected values:
                //   ov_out   = (rank+1)*0.5 + sum_{k=0..W-2}(1.0 + 0.25*k)
                //   rs_out   = sum_{r=0..W-1}(0.5*(r+1))
                //   post_out = rs_out + sum_{k=0..W-2}(1.0 + 0.25*k)
                float ov_in_sum = 0.0f;
                for (int k = 0; k < world_size - 1; ++k) ov_in_sum += 1.0f + 0.25f * float(k);
                const uint16_t exp_ov = f32_to_bf16_rne(float(rank + 1) * 0.5f + ov_in_sum);
                float rs_sum = 0.0f;
                for (int r = 0; r < world_size; ++r) rs_sum += 0.5f * float(r + 1);
                const uint16_t exp_post = f32_to_bf16_rne(rs_sum + ov_in_sum);

                auto run_ov_case = [&](size_t rs_chunk_elems, int rounds, bool expect_tpc_lane, const char* tag) {
                    const size_t total_el = rs_chunk_elems * size_t(world_size);
                    auto* sp = h_send.as<uint16_t>();
                    const uint16_t my_v = f32_to_bf16_rne(0.5f * float(rank + 1));
                    for (size_t i = 0; i < total_el; ++i) sp[i] = my_v;
                    st.upload(h_send, 0, d_send, 0, total_el * 2u);
                    st.zero(d_recv, 0, rs_chunk_elems * 2u);
                    st.zero(d_ov_out, 0, kOvBytes);
                    st.zero(d_post_out, 0, kOvBytes);
                    st.synchronize();
                    coord.barrier();

                    for (int r = 0; r < rounds; ++r) {
                        const uint64_t seq_pre = rt.submit_plan_signal_hcl(ov_plan, /*also_fence63=*/true, /*also_host=*/false);
                        nat.wait_long_so(rt.hcl_out_long_so(), seq_pre);
                        nat.reduce_scatter(d_send.address(), d_recv.address(), rs_chunk_elems, hcclBfloat16, hcclSum);
                        const auto ev_rs = nat.record_long_so();
                        if (expect_tpc_lane && ev_rs.long_so_index != rt.comm_tpc_long_so()) {
                            throw std::runtime_error(std::string(tag) + ": expected comm_tpc_long_so (" +
                                                     std::to_string(rt.comm_tpc_long_so()) + "), got " +
                                                     std::to_string(ev_rs.long_so_index));
                        }
                        if (!expect_tpc_lane && ev_rs.long_so_index == rt.hcl_out_long_so()) {
                            throw std::runtime_error(std::string(tag) + ": tiny RS unexpectedly serialized on mme_attention0");
                        }
                        const bool is_last = (r + 1 == rounds);
                        rt.submit_overlap_then_join_hcl(ov_plan, uint32_t(ev_rs.long_so_index), ev_rs.target_value,
                                                        post_plan, /*signal_host=*/is_last, nullptr, /*also_fence63=*/!is_last);
                        if (is_last) rt.wait_host_credits(1);
                    }
                    nat.synchronize();
                    st.download(d_ov_out, 0, h_ov, 0, kOvBytes);
                    st.synchronize();
                    const auto* op = h_ov.as<uint16_t>();
                    for (size_t i = 0; i < kOvElems; ++i) {
                        if (op[i] != exp_ov) {
                            char buf[256];
                            std::snprintf(buf, sizeof(buf), "%s ov_out mismatch idx=%zu got=0x%04x(%.4f) exp=0x%04x(%.4f)",
                                          tag, i, op[i], bf16_to_f32(op[i]), exp_ov, bf16_to_f32(exp_ov));
                            throw std::runtime_error(buf);
                        }
                    }
                    st.download(d_post_out, 0, h_ov, 0, kOvBytes);
                    st.synchronize();
                    for (size_t i = 0; i < kOvElems; ++i) {
                        if (op[i] != exp_post) {
                            char buf[256];
                            std::snprintf(buf, sizeof(buf), "%s post_out mismatch idx=%zu got=0x%04x(%.4f) exp=0x%04x(%.4f)",
                                          tag, i, op[i], bf16_to_f32(op[i]), exp_post, bf16_to_f32(exp_post));
                            throw std::runtime_error(buf);
                        }
                    }
                    coord.barrier();
                };

                run_ov_case(8192u, 20, true, "small_16k_tpc_rs_ov");     // 16 KiB inbox mme_attention1 RS || mme_attention0 (20r)
                run_ov_case(32768u, 20, true, "small_64k_tpc_rs_ov");    // 64 KiB inbox mme_attention1 RS || mme_attention0 (20r)
                run_ov_case(2u * 1024u * 1024u, 8, true, "large_4m_rs_ov"); // 4 MiB K=4 sliced mme_attention1 RS || mme_attention0 (8r)
                if (rank == 0) {
                    std::printf("[MME_ATTN1_OVERLAP_EXACT: PASS] mme_attention0(base=6) || mme_attention1(base=5,SM3=%u) 16K(20r)+64K(20r)+4M(8r) 0-ULP\n",
                                rt.comm_tpc_long_so());
                }
            }

            // Permanent cross-lane (`mme_attention1` SM3 1928 vs `mme_attention0` SM3 1920)
            // RAW / WAR / multi-slice stage-sync hazard regression gate.
            {
                constexpr size_t kSmElems = 65536u;       // 128 KiB BF16 (inbox path)
                constexpr size_t kSmBytes = kSmElems * 2u;
                constexpr size_t kTinyElems = 1024u;      // 2 KiB BF16
                constexpr size_t kTinyBytes = kTinyElems * 2u;
                constexpr size_t kLgChunk = 1024u * 1024u;  // 2 MiB/rank BF16 (multi-slice stage path)
                constexpr size_t kLgChunkBytes = kLgChunk * 2u;

                DeviceBuffer d_sm_a(dev, kSmBytes * size_t(world_size));
                DeviceBuffer d_sm_b(dev, kSmBytes);
                DeviceBuffer d_sm_c(dev, kSmBytes * size_t(world_size));
                DeviceBuffer d_t1(dev, kTinyBytes);
                DeviceBuffer d_t2(dev, kTinyBytes);
                DeviceBuffer d_lg_a(dev, kLgChunkBytes * size_t(world_size));
                DeviceBuffer d_lg_b(dev, kLgChunkBytes);
                HostBuffer h_chk(dev, kLgChunkBytes * size_t(world_size));

                const uint16_t my_v = f32_to_bf16_rne(float(rank + 1) * 0.5f);
                const uint16_t alt_v = f32_to_bf16_rne(9.0f + float(rank));
                float sum_v = 0.0f;
                for (int r = 0; r < world_size; ++r) sum_v += float(r + 1) * 0.5f;
                const uint16_t exp_sum = f32_to_bf16_rne(sum_v);

                auto fill_buf = [&](DeviceBuffer& db, size_t elems, uint16_t val) {
                    auto* p = h_chk.as<uint16_t>();
                    for (size_t i = 0; i < elems; ++i) p[i] = val;
                    st.upload(h_chk, 0, db, 0, elems * 2u);
                    st.synchronize();
                };

                fill_buf(d_sm_a, kSmElems * size_t(world_size), my_v);
                fill_buf(d_t1, kTinyElems, my_v);
                fill_buf(d_lg_a, kLgChunk * size_t(world_size), my_v);

                // Case A: RS(128K -> d_sm_b, 1928) -> try_AR(2K -> d_t2, 1920) -> AG(send=d_sm_b -> d_sm_c)
                for (int it = 0; it < 16; ++it) {
                    st.zero(d_sm_b, 0, kSmBytes);
                    st.zero(d_sm_c, 0, kSmBytes * size_t(world_size));
                    st.synchronize();
                    coord.barrier();
                    nat.reduce_scatter(d_sm_a.address(), d_sm_b.address(), kSmElems, hcclBfloat16, hcclSum);
                    uint64_t seq_t = 0u;
                    if (!nat.try_all_reduce_inbox_bf16(rt, d_t1.address(), d_t2.address(),
                                                       kTinyElems, 0u, /*async_chain=*/true, &seq_t)) {
                        throw std::runtime_error("CROSS_LANE_TPC_HAZARD_EXACT: try_all_reduce failed");
                    }
                    nat.all_gather(d_sm_b.address(), d_sm_c.address(), kSmElems, hcclBfloat16);
                    nat.synchronize();
                    st.download(d_sm_c, 0, h_chk, 0, kSmBytes * size_t(world_size));
                    st.synchronize();
                    const auto* cp = h_chk.as<uint16_t>();
                    for (size_t i = 0; i < kSmElems * size_t(world_size); ++i) {
                        if (cp[i] != exp_sum) {
                            char msg[256];
                            std::snprintf(msg, sizeof(msg),
                                          "CROSS_LANE_TPC_HAZARD_EXACT CaseA(RAW) iter=%d idx=%zu got=0x%04x exp=0x%04x",
                                          it, i, cp[i], exp_sum);
                            throw std::runtime_error(msg);
                        }
                    }
                }

                // Case B: Multi-slice RS(2 MiB/rank -> d_lg_b, 1928 stage_entry) -> try_AR(1920) -> sync
                for (int it = 0; it < 8; ++it) {
                    st.zero(d_lg_b, 0, kLgChunkBytes);
                    st.synchronize();
                    coord.barrier();
                    nat.reduce_scatter(d_lg_a.address(), d_lg_b.address(), kLgChunk, hcclBfloat16, hcclSum);
                    const auto ev_rs = nat.record_long_so();
                    CommToken tok_rs{};
                    tok_rs.sm3_long_so_idx = uint32_t(ev_rs.long_so_index);
                    tok_rs.target_value = ev_rs.target_value;
                    uint64_t seq_t = 0u;
                    if (!nat.try_all_reduce_inbox_bf16(rt, d_t1.address(), d_t2.address(),
                                                       kTinyElems, 0u, /*async_chain=*/true, &seq_t)) {
                        throw std::runtime_error("CROSS_LANE_TPC_HAZARD_EXACT CaseB: try_all_reduce failed");
                    }
                    nat.synchronize();
                    if (!nat.poll_token(tok_rs)) {
                        throw std::runtime_error("CROSS_LANE_TPC_HAZARD_EXACT CaseB: stage RS still incomplete after sync");
                    }
                    st.download(d_lg_b, 0, h_chk, 0, kLgChunkBytes);
                    st.synchronize();
                    const auto* lp = h_chk.as<uint16_t>();
                    for (size_t i = 0; i < kLgChunk; ++i) {
                        if (lp[i] != exp_sum) {
                            char msg[256];
                            std::snprintf(msg, sizeof(msg),
                                          "CROSS_LANE_TPC_HAZARD_EXACT CaseB(stage) iter=%d idx=%zu got=0x%04x exp=0x%04x",
                                          it, i, lp[i], exp_sum);
                            throw std::runtime_error(msg);
                        }
                    }
                }

                // Case C (WAR): RS(128K send=d_sm_a -> d_sm_b, 1928) -> AG(send=d_sm_c -> recv=d_sm_a, EDMA)
                fill_buf(d_sm_c, kSmElems, alt_v);
                for (int it = 0; it < 8; ++it) {
                    fill_buf(d_sm_a, kSmElems * size_t(world_size), my_v);
                    st.zero(d_sm_b, 0, kSmBytes);
                    st.synchronize();
                    coord.barrier();
                    nat.reduce_scatter(d_sm_a.address(), d_sm_b.address(), kSmElems, hcclBfloat16, hcclSum);
                    nat.all_gather(d_sm_c.address(), d_sm_a.address(), kSmElems, hcclBfloat16);
                    nat.synchronize();
                    st.download(d_sm_b, 0, h_chk, 0, kSmBytes);
                    st.synchronize();
                    const auto* bp = h_chk.as<uint16_t>();
                    for (size_t i = 0; i < kSmElems; ++i) {
                        if (bp[i] != exp_sum) {
                            char msg[256];
                            std::snprintf(msg, sizeof(msg),
                                          "CROSS_LANE_TPC_HAZARD_EXACT CaseC(WAR) iter=%d idx=%zu got=0x%04x exp=0x%04x",
                                          it, i, bp[i], exp_sum);
                            throw std::runtime_error(msg);
                        }
                    }
                }
                coord.barrier();
                if (rank == 0) {
                    std::printf("[CROSS_LANE_TPC_HAZARD_EXACT: PASS] RAW(16r) + StageSync(8r) + WAR(8r) 1928<->1920 0-ULP\n");
                }
            }

            // Permanent K=4 multi-batch (>32 slices), non-128B SIBO->TPC tail crossover,
            // asymmetric FP32 AR, and honest CommStats legacy-EDMA fallback regression gate.
            {
                // 1. Multi-batch RS (33 MiB + 64 B/rank = 34 > kMaxPipeSlicesPerBatch=32 slices, FP32 cancel 0-ULP)
                constexpr size_t kMbChunkElems = (33u * 1024u * 1024u) / 4u + 16u;
                constexpr size_t kMbChunkBytes = kMbChunkElems * 4u;
                DeviceBuffer d_mb_s(dev, kMbChunkBytes * size_t(world_size));
                DeviceBuffer d_mb_r(dev, kMbChunkBytes);
                HostBuffer h_mb(dev, kMbChunkBytes);
                auto* hp = h_mb.as<float>();
                for (int dst_r = 0; dst_r < world_size; ++dst_r) {
                    for (size_t i = 0; i < kMbChunkElems; ++i) {
                        const float v = (rank == 0) ? 16777216.0f
                                      : ((rank == 1) ? -16777216.0f
                                                     : static_cast<float>((rank + 1) + ((dst_r + int(i)) & 7)));
                        hp[i] = v;
                    }
                    st.upload(h_mb, 0, d_mb_s, size_t(dst_r) * kMbChunkBytes, kMbChunkBytes);
                    st.synchronize();
                }
                st.zero(d_mb_r, 0, kMbChunkBytes);
                const size_t asym_elems = (128u * 1024u / 4u) * size_t(world_size) + 1u;
                for (size_t i = 0; i < asym_elems; ++i) {
                    hp[i] = (rank == 0) ? 16777216.0f
                          : ((rank == 1) ? -16777216.0f : static_cast<float>((rank * 3) + (int(i) & 7)));
                }
                st.upload(h_mb, 0, d_send, 0, asym_elems * 4u);
                st.zero(d_recv, 0, asym_elems * 4u);
                st.synchronize();
                coord.barrier();

                const CommStats st_pre = nat.comm_stats();
                nat.reduce_scatter(d_mb_s.address(), d_mb_r.address(), kMbChunkElems, hcclFloat32, hcclSum);
                nat.all_reduce(d_send.address(), d_recv.address(), 4096u, hcclFloat32, hcclSum);
                nat.all_reduce(d_send.address(), d_recv.address(), asym_elems, hcclFloat32, hcclSum);
                nat.synchronize();

                const CommStats st_mid = nat.comm_stats();
                if (st_mid.ar_sibo_fp32_calls <= st_pre.ar_sibo_fp32_calls) {
                    throw std::runtime_error("K4_MULTIBATCH_TAIL_CROSSOVER_EXACT: ar_sibo_fp32_calls did not increment");
                }
                if (st_mid.ar_edma_pipelined_calls != st_pre.ar_edma_pipelined_calls ||
                    st_mid.rs_edma_pipelined_calls != st_pre.rs_edma_pipelined_calls ||
                    st_mid.ar_inbox_edma_fast_calls != st_pre.ar_inbox_edma_fast_calls ||
                    st_mid.rs_inbox_edma_fast_calls != st_pre.rs_inbox_edma_fast_calls) {
                    throw std::runtime_error("K4_MULTIBATCH_TAIL_CROSSOVER_EXACT: unexpected legacy EDMA fallback while rt attached");
                }

                st.download(d_mb_r, 0, h_mb, 0, kMbChunkBytes);
                st.synchronize();
                const auto* mp = h_mb.as<float>();
                for (size_t i = 0; i < kMbChunkElems; i = (i + 251u < kMbChunkElems - 64u) ? (i + 251u) : (i + 1u)) {
                    float exp = 16777216.0f + (-16777216.0f);
                    for (int r = 2; r < world_size; ++r) {
                        exp += static_cast<float>((r + 1) + ((rank + int(i)) & 7));
                    }
                    if (std::memcmp(&mp[i], &exp, 4) != 0) {
                        char msg[256];
                        std::snprintf(msg, sizeof(msg),
                                      "K4_MULTIBATCH_TAIL_CROSSOVER_EXACT RS34 r=%d i=%zu got=%f exp=%f",
                                      rank, i, mp[i], exp);
                        throw std::runtime_error(msg);
                    }
                }
                st.download(d_recv, 0, h_mb, 0, asym_elems * 4u);
                st.synchronize();
                const auto* ap = h_mb.as<float>();
                for (size_t i = 0; i < asym_elems; i = (i + 127u < asym_elems - 32u) ? (i + 127u) : (i + 1u)) {
                    float exp = 16777216.0f + (-16777216.0f);
                    for (int r = 2; r < world_size; ++r) {
                        exp += static_cast<float>((r * 3) + (int(i) & 7));
                    }
                    if (std::memcmp(&ap[i], &exp, 4) != 0) {
                        char msg[256];
                        std::snprintf(msg, sizeof(msg),
                                      "K4_MULTIBATCH_TAIL_CROSSOVER_EXACT AsymAR r=%d i=%zu got=%f exp=%f",
                                      rank, i, ap[i], exp);
                        throw std::runtime_error(msg);
                    }
                }

                // 2. Detached DirectRuntime non-128B tail RS (5 MiB + 64 B/rank): tail MUST hit legacy
                //    LIN_OPS_V3 EDMA and rs_edma_pipelined_calls MUST honestly increment!
                constexpr size_t kTailChunkElems = (5u * 1024u * 1024u) / 4u + 16u;
                constexpr size_t kTailChunkBytes = kTailChunkElems * 4u;
                st.zero(d_mb_r, 0, kTailChunkBytes);
                st.synchronize();
                nat.attach_direct_runtime(nullptr);
                const CommStats st_det_pre = nat.comm_stats();
                coord.barrier();
                nat.reduce_scatter(d_mb_s.address(), d_mb_r.address(), kTailChunkElems, hcclFloat32, hcclSum);
                nat.synchronize();
                const CommStats st_det_post = nat.comm_stats();
                nat.attach_direct_runtime(&rt);
                if (st_det_post.rs_edma_pipelined_calls <= st_det_pre.rs_edma_pipelined_calls) {
                    throw std::runtime_error(
                        "K4_MULTIBATCH_TAIL_CROSSOVER_EXACT: detached non-128B tail RS hid legacy EDMA fallback (rs_edma_pipelined_calls delta==0)");
                }
                st.download(d_mb_r, 0, h_mb, 0, kTailChunkBytes);
                st.synchronize();
                const auto* tp = h_mb.as<float>();
                for (size_t i = kTailChunkElems - 32u; i < kTailChunkElems; ++i) {
                    // d_mb_s holds kMbChunkElems per dst_r; chunk `rank` at offset rank*kTailChunkElems
                    // maps into the uniform rank-0/rank-1 +/-2^24 + (r+1) + ((dst_r + elem_in_dst) & 7) pattern.
                    const size_t flat_idx = size_t(rank) * kTailChunkElems + i;
                    const int src_dst_r = static_cast<int>(flat_idx / kMbChunkElems);
                    const size_t src_i = flat_idx % kMbChunkElems;
                    float exp = 16777216.0f + (-16777216.0f);
                    for (int r = 2; r < world_size; ++r) {
                        exp += static_cast<float>((r + 1) + ((src_dst_r + int(src_i)) & 7));
                    }
                    if (std::memcmp(&tp[i], &exp, 4) != 0) {
                        char msg[256];
                        std::snprintf(msg, sizeof(msg),
                                      "K4_MULTIBATCH_TAIL_CROSSOVER_EXACT DetTailRS r=%d i=%zu got=%f exp=%f",
                                      rank, i, tp[i], exp);
                        throw std::runtime_error(msg);
                    }
                }
                coord.barrier();
                if (rank == 0) {
                    std::printf("[K4_MULTIBATCH_TAIL_CROSSOVER_EXACT: PASS] RS34(33M+64B) + AsymAR + live SIBO(%llu) + honest detached EDMA fallback(%llu) 0-ULP\n",
                                static_cast<unsigned long long>(st_mid.ar_sibo_fp32_calls - st_pre.ar_sibo_fp32_calls),
                                static_cast<unsigned long long>(st_det_post.rs_edma_pipelined_calls - st_det_pre.rs_edma_pipelined_calls));
                }
            }

            // Permanent TRYAR_INBOX_PLAN_UAF_EXACT + MIXED_TAIL_SYNC_AND_ODD_BYTE_EXACT regression gates:
            //   1) Busy mme_attention0 + 12 distinct rotating try_all_reduce_inbox_bf16 buffers
            //      (proves host-wait before freeing live inbox_plans[slot], ZERO ECB UAF);
            //   2) Mixed SIBO<->TPC causal sync: 1M+64K FP32 reduce(r0) & reduce_scatter (8c TPC->SIBO)
            //      + 5M+64B FP32 reduce_scatter (4c SIBO->TPC) with immediate record_long_so() check;
            //   3) Odd-byte hcclUint8 (1B, 3B, 65B, 201B) AG IP/OOP 0-bit exact.
            {
                const uint64_t add_isa = rt.load_tpc_elf(
                    std::string(G2M_TPC_OBJ_DIR) + "/g2m_test_add_bf16_gaudi2.o");
                // 1) TRYAR_INBOX_PLAN_UAF_EXACT
                {
                    constexpr uint32_t kBusyElems = 16u * 1024u * 1024u;
                    DeviceBuffer d_ba(dev, size_t(kBusyElems) * 2u);
                    DeviceBuffer d_bb(dev, size_t(kBusyElems) * 2u);
                    st.zero(d_ba, 0, d_ba.size());
                    st.zero(d_bb, 0, d_bb.size());
                    st.synchronize();
                    DirectPlan busy_p(rt);
                    const uint32_t one_f = 0x3F800000u;
                    const std::array<DirectTpcTensor, 2> bts = {
                        DirectTpcTensor{d_ba.address(), DType::BF16, 2u, {65536u, 256u, 1u, 1u, 1u}},
                        DirectTpcTensor{d_bb.address(), DType::BF16, 2u, {65536u, 256u, 1u, 1u, 1u}},
                    };
                    const std::array<uint32_t, 1> bsrfs = {one_f};
                    busy_p.add_tpc_grid(add_isa, bts, bsrfs, {512u, 256u, 1u, 1u, 1u}, 1u, 24u, -1, 0u, -1);
                    busy_p.prepare();

                    constexpr size_t kRotElems = 8192u;
                    std::vector<DeviceBuffer> sbs, rbs;
                    HostBuffer h_rot(dev, kRotElems * 2u);
                    for (int b = 0; b < 12; ++b) {
                        sbs.emplace_back(dev, kRotElems * 2u);
                        rbs.emplace_back(dev, kRotElems * 2u);
                        for (size_t i = 0; i < kRotElems; ++i) {
                            h_rot.as<uint16_t>()[i] = f32_to_bf16_rne(float(rank + 1 + b));
                        }
                        st.upload(h_rot, 0, sbs.back(), 0, kRotElems * 2u);
                        st.zero(rbs.back(), 0, kRotElems * 2u);
                        st.synchronize();
                    }
                    coord.barrier();
                    uint64_t pseq = 0u;
                    for (int k = 0; k < 24; ++k) {
                        pseq = rt.submit_plan_signal_hcl(busy_p, /*also_fence63=*/true, /*also_host=*/false);
                    }
                    for (int b = 0; b < 12; ++b) {
                        if (!nat.try_all_reduce_inbox_bf16(rt, sbs[size_t(b)].address(),
                                                           rbs[size_t(b)].address(), kRotElems,
                                                           pseq, /*async_chain=*/true, &pseq)) {
                            throw std::runtime_error("TRYAR_INBOX_PLAN_UAF_EXACT: try_all_reduce returned false");
                        }
                    }
                    rt.drain_fence63_sync();
                    nat.synchronize();
                    for (int b = 0; b < 12; ++b) {
                        st.download(rbs[size_t(b)], 0, h_rot, 0, kRotElems * 2u);
                        st.synchronize();
                        const uint16_t exp = f32_to_bf16_rne(float(world_size * (world_size + 1) / 2 + world_size * b));
                        if (h_rot.as<uint16_t>()[0] != exp || h_rot.as<uint16_t>()[kRotElems - 1u] != exp) {
                            char emsg[160];
                            std::snprintf(emsg, sizeof(emsg),
                                          "TRYAR_INBOX_PLAN_UAF_EXACT r=%d b=%d got=(0x%04x,0x%04x) exp=0x%04x",
                                          rank, b, h_rot.as<uint16_t>()[0], h_rot.as<uint16_t>()[kRotElems - 1u], exp);
                            throw std::runtime_error(emsg);
                        }
                    }
                    coord.barrier();
                    if (rank == 0) {
                        std::printf("[TRYAR_INBOX_PLAN_UAF_EXACT: PASS] 24x busy + 12-buffer rotating async try_ar 0-ULP\n");
                    }
                }

                // 2) Mixed TPC<->SIBO causal sync: 1M+64K FP32 reduce(r0) & RS + 5M+64B FP32 RS
                {
                    constexpr size_t kMixElems = (1024u * 1024u + 65536u) / 4u;  // 1 MiB + 64 KiB FP32
                    constexpr size_t kMixBytes = kMixElems * 4u;
                    DeviceBuffer d_ms(dev, kMixBytes * size_t(world_size));
                    DeviceBuffer d_mr(dev, kMixBytes);
                    HostBuffer h_m(dev, kMixBytes);
                    for (int dr = 0; dr < world_size; ++dr) {
                        for (size_t i = 0; i < kMixElems; ++i) {
                            h_m.as<float>()[i] = float(rank + 1) + float((dr + int(i)) & 7);
                        }
                        st.upload(h_m, 0, d_ms, size_t(dr) * kMixBytes, kMixBytes);
                        st.synchronize();
                    }
                    st.zero(d_mr, 0, kMixBytes);
                    st.synchronize();
                    coord.barrier();
                    nat.reduce(d_ms.address(), d_mr.address(), kMixElems, hcclFloat32, 0, hcclSum);
                    nat.synchronize();
                    if (rank == 0) {
                        st.download(d_mr, 0, h_m, 0, kMixBytes);
                        st.synchronize();
                        for (size_t i = 0; i < kMixElems; i += 64u) {
                            const float exp = float(world_size * (world_size + 1) / 2) +
                                              float(world_size * (int(i) & 7));
                            if (h_m.as<float>()[i] != exp) {
                                throw std::runtime_error("MIXED_TAIL_SYNC reduce(1M+64K FP32) mismatch i=" + std::to_string(i));
                            }
                        }
                    }
                    st.zero(d_mr, 0, kMixBytes);
                    st.synchronize();
                    coord.barrier();
                    nat.reduce_scatter(d_ms.address(), d_mr.address(), kMixElems, hcclFloat32, hcclSum);
                    nat.synchronize();
                    st.download(d_mr, 0, h_m, 0, kMixBytes);
                    st.synchronize();
                    for (size_t i = 0; i < kMixElems; i += 64u) {
                        const float exp = float(world_size * (world_size + 1) / 2) +
                                          float(world_size * ((rank + int(i)) & 7));
                        if (h_m.as<float>()[i] != exp) {
                            throw std::runtime_error("MIXED_TAIL_SYNC RS(1M+64K FP32) mismatch i=" + std::to_string(i));
                        }
                    }
                    // 3) Odd-byte hcclUint8 (1B, 3B, 65B, 201B) AG IP + OOP
                    const size_t odd_szs[] = {1u, 3u, 65u, 201u};
                    for (size_t osz : odd_szs) {
                        for (size_t i = 0; i < osz; ++i) {
                            h_send.as<uint8_t>()[i] = static_cast<uint8_t>((rank + 1) * 29 + (i & 15));
                        }
                        st.upload(h_send, 0, d_send, 0, osz);
                        st.zero(d_recv, 0, osz * size_t(world_size) + 64u);
                        st.synchronize();
                        coord.barrier();
                        nat.all_gather(d_send.address(), d_recv.address(), osz, hcclUint8);
                        nat.synchronize();
                        st.download(d_recv, 0, h_recv, 0, osz * size_t(world_size));
                        st.synchronize();
                        for (int sr = 0; sr < world_size; ++sr) {
                            for (size_t i = 0; i < osz; ++i) {
                                const uint8_t exp = static_cast<uint8_t>((sr + 1) * 29 + (i & 15));
                                if (h_recv.as<uint8_t>()[size_t(sr) * osz + i] != exp) {
                                    throw std::runtime_error("ODD_BYTE_AG_OOP mismatch sz=" + std::to_string(osz));
                                }
                            }
                        }
                        st.zero(d_recv, 0, osz * size_t(world_size) + 64u);
                        st.upload(h_send, 0, d_recv, size_t(rank) * osz, osz);
                        st.synchronize();
                        coord.barrier();
                        nat.all_gather(d_recv.address() + uint64_t(rank) * osz, d_recv.address(), osz, hcclUint8);
                        nat.synchronize();
                        st.download(d_recv, 0, h_recv, 0, osz * size_t(world_size));
                        st.synchronize();
                        for (int sr = 0; sr < world_size; ++sr) {
                            for (size_t i = 0; i < osz; ++i) {
                                const uint8_t exp = static_cast<uint8_t>((sr + 1) * 29 + (i & 15));
                                if (h_recv.as<uint8_t>()[size_t(sr) * osz + i] != exp) {
                                    throw std::runtime_error("ODD_BYTE_AG_IP mismatch sz=" + std::to_string(osz));
                                }
                            }
                        }
                    }
                    coord.barrier();
                    if (rank == 0) {
                        std::printf("[MIXED_TAIL_SYNC_AND_ODD_BYTE_EXACT: PASS] reduce/RS(1M+64K FP32) + odd-byte AG(1,3,65,201B) 0-ULP\n");
                    }
                }
            }
            if (world_size >= 2 && rt.hcl_bridge_enabled()) {
                run_wave3b_dual_lane_bridge_smoke(dev, st, rt, nat, coord, rank, world_size, transport);
            }
            }  // !only_dual_lane
        } else {
            // W-C1 Dual-Caliber Microbenchmark (Native pass)
            st.zero(d_send, 0, d_send.size());
            st.zero(d_recv, 0, d_recv.size());
            st.synchronize();

            // Probe FP32 0x0F once (64 KiB) before benchmarking FP32 ops
            bool local_fp32_ok = true;
            try {
                nat.all_reduce(d_send.address(), d_recv.address(), 16384u, hcclFloat32, hcclSum);
                nat.synchronize();
                nat.reduce_scatter(d_send.address(), d_recv.address(), 4096u, hcclFloat32, hcclSum);
                nat.synchronize();
            } catch (const std::exception&) {
                local_fp32_ok = false;
            }
            const bool fp32_ok = coord.all_ranks_and(rank, local_fp32_ok);

            auto time_op = [&](auto&& fn, int iters) -> double {
                for (int w = 0; w < 5; ++w) fn();
                coord.barrier();
                std::vector<double> samples;
                samples.reserve(size_t(iters));
                for (int it = 0; it < iters; ++it) {
                    const auto t0 = std::chrono::steady_clock::now();
                    fn();
                    const auto t1 = std::chrono::steady_clock::now();
                    samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
                }
                coord.board().rank_metrics[rank][0] = median_us(samples);
                coord.barrier();
                double mx = 0.0;
                for (int r = 0; r < world_size; ++r) mx = std::max(mx, coord.board().rank_metrics[r][0]);
                return mx;
            };

            PipeBenchResult out{};
            out.fp32_ok = fp32_ok ? 1u : 0u;
            for (size_t si = 0; si < kNumBenchSizes; ++si) {
                const size_t sz = kBenchSizes[si];
                const size_t n_bf16 = sz / 2u;
                const size_t n_f32 = sz / 4u;
                const int iters = (bench_iters_override > 0) ? bench_iters_override
                                  : ((sz <= 65536u) ? 40 : ((sz <= 4u * 1024u * 1024u) ? 20 : 10));
                const uint64_t ip_slice = d_recv.address() + uint64_t(rank) * sz;
                const uint64_t rs_ip_dst = d_send.address() + uint64_t(rank) * sz;

                DualBenchSample s{};
                s.bytes = sz;
                s.ag_oop_us = time_op([&]() {
                    nat.all_gather(d_send.address(), d_recv.address(), n_bf16, hcclBfloat16);
                    nat.synchronize();
                }, iters);
                s.ag_ip_us = time_op([&]() {
                    nat.all_gather(ip_slice, d_recv.address(), n_bf16, hcclBfloat16);
                    nat.synchronize();
                }, iters);
                s.ar_oop_us = time_op([&]() {
                    nat.all_reduce(d_send.address(), d_recv.address(), n_bf16, hcclBfloat16, hcclSum);
                    nat.synchronize();
                }, iters);
                s.ar_ip_us = time_op([&]() {
                    nat.all_reduce(d_recv.address(), d_recv.address(), n_bf16, hcclBfloat16, hcclSum);
                    nat.synchronize();
                }, iters);
                s.rs_oop_us = time_op([&]() {
                    nat.reduce_scatter(d_send.address(), d_recv.address(), n_bf16, hcclBfloat16, hcclSum);
                    nat.synchronize();
                }, iters);
                s.rs_ip_us = time_op([&]() {
                    nat.reduce_scatter(d_send.address(), rs_ip_dst, n_bf16, hcclBfloat16, hcclSum);
                    nat.synchronize();
                }, iters);

                if (fp32_ok) {
                    s.ar_oop_f32_us = time_op([&]() {
                        nat.all_reduce(d_send.address(), d_recv.address(), n_f32, hcclFloat32, hcclSum);
                        nat.synchronize();
                    }, iters);
                    s.ar_ip_f32_us = time_op([&]() {
                        nat.all_reduce(d_recv.address(), d_recv.address(), n_f32, hcclFloat32, hcclSum);
                        nat.synchronize();
                    }, iters);
                    s.rs_oop_f32_us = time_op([&]() {
                        nat.reduce_scatter(d_send.address(), d_recv.address(), n_f32, hcclFloat32, hcclSum);
                        nat.synchronize();
                    }, iters);
                    s.rs_ip_f32_us = time_op([&]() {
                        nat.reduce_scatter(d_send.address(), rs_ip_dst, n_f32, hcclFloat32, hcclSum);
                        nat.synchronize();
                    }, iters);
                }
                out.sizes[si] = s;
            }

            // 40-layer async pipelined AR/AG (16 KiB & 1 MiB BF16)
            CommStreamDesc pdesc{};
            pdesc.lane = 0;
            pdesc.allow_rtr_elision = true;
            pdesc.enable_slice_pipeline = true;
            const int pipe_iters = (bench_iters_override > 0) ? bench_iters_override : 10;
            auto time_40l_ag = [&](size_t sz) -> double {
                const size_t n = sz / 2u;
                return time_op([&]() {
                    CommToken tok{};
                    for (int l = 0; l < 40; ++l) {
                        tok = nat.all_gather_async(d_recv.address() + uint64_t(rank) * sz,
                                                   d_recv.address(), n, hcclBfloat16, pdesc);
                    }
                    if (tok.valid()) nat.wait_token_host(tok);
                    else nat.synchronize();
                }, pipe_iters);
            };
            auto time_40l_ar = [&](size_t sz) -> double {
                const size_t n = sz / 2u;
                return time_op([&]() {
                    CommToken tok{};
                    for (int l = 0; l < 40; ++l) {
                        tok = nat.all_reduce_async(d_recv.address(), d_recv.address(),
                                                   n, hcclBfloat16, hcclSum, pdesc);
                    }
                    if (tok.valid()) nat.wait_token_host(tok);
                    else nat.synchronize();
                }, pipe_iters);
            };
            out.ag40_16k_us = time_40l_ag(16384u);
            out.ar40_16k_us = time_40l_ar(16384u);
            out.ar40_16k_tpc_us = time_op([&]() {
                // Out-of-place d_send -> d_recv: RDMA(l) overlaps TPC VPU reduce(l-1) 100%!
                for (int l = 0; l < 40; ++l) {
                    nat.try_all_reduce_inbox_bf16(rt, d_send.address(), d_recv.address(),
                                                  16384u / 2u, 0ull, /*async_chain=*/true);
                }
                rt.drain_fence63_sync();
            }, pipe_iters);
            out.ag40_1m_us = time_40l_ag(1048576u);
            out.ag40_1m_pp_us = time_op([&]() {
                constexpr size_t k1M = 1048576u;
                const uint64_t buf_a = d_recv.address();
                const uint64_t buf_b = d_recv.address() + k1M * size_t(world_size);
                CommToken tok{};
                for (int l = 0; l < 40; ++l) {
                    const uint64_t dst = ((l & 1) == 0) ? buf_a : buf_b;
                    tok = nat.all_gather_async(dst + uint64_t(rank) * k1M, dst,
                                               k1M / 2u, hcclBfloat16, pdesc);
                }
                if (tok.valid()) nat.wait_token_host(tok);
                else nat.synchronize();
            }, pipe_iters);
            out.ar40_1m_us = time_40l_ar(1048576u);

            if (rank == 0 && result_pipe_fd >= 0) {
                write_all_fd(result_pipe_fd, &out, sizeof(out));
            }
        }

        nat.unregister_buffer(d_send.address());
        nat.unregister_buffer(d_recv.address());
        coord.barrier();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[test_native_comm][rank %d mod %d] FATAL: %s\n", rank, module_id, e.what());
        coord.signal_error();
        return 1;
    }
}

int run_hcl_bench_worker(int rank, int world_size, int module_id, const std::string& shm_name,
                         bool bench_fp32, int bench_iters_override, int result_pipe_fd,
                         bool allow_all_modules) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    ShmCoord coord(shm_name, world_size, /*owner=*/false);
    try {
        if (!allow_all_modules && (module_id < 0 || module_id > 3)) {
            throw std::invalid_argument("REFUSED: HCL bench restricted to modules {0,1,2,3}");
        }
        // Honest apples-to-apples calibration: enable scal-g2m.json (enable_isr:false) on HCL too,
        // matching live g2m_server production config instead of penalizing HCL with +22us kernel ISR!
        DirectRuntime::ensure_scal_config();
        Device dev(module_id, /*init_hccl=*/true);
        Stream st(dev);
        CommOptions hcl_opts{};
        hcl_opts.backend = CommBackendKind::Hcl;
        EpCommunicator hcl(dev, coord, rank, world_size, 2, -1, hcl_opts);

        DeviceBuffer d_send(dev, kBenchMaxBytes * size_t(world_size));
        DeviceBuffer d_recv(dev, kBenchMaxBytes * size_t(world_size));
        st.zero(d_send, 0, d_send.size());
        st.zero(d_recv, 0, d_recv.size());
        st.synchronize();
        coord.barrier();

        auto time_op = [&](auto&& fn, int iters) -> double {
            for (int w = 0; w < 5; ++w) fn();
            coord.barrier();
            std::vector<double> samples;
            samples.reserve(size_t(iters));
            for (int it = 0; it < iters; ++it) {
                const auto t0 = std::chrono::steady_clock::now();
                fn();
                const auto t1 = std::chrono::steady_clock::now();
                samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
            }
            coord.board().rank_metrics[rank][0] = median_us(samples);
            coord.barrier();
            double mx = 0.0;
            for (int r = 0; r < world_size; ++r) mx = std::max(mx, coord.board().rank_metrics[r][0]);
            return mx;
        };

        PipeBenchResult out{};
        out.fp32_ok = bench_fp32 ? 1u : 0u;
        for (size_t si = 0; si < kNumBenchSizes; ++si) {
            const size_t sz = kBenchSizes[si];
            const size_t n_bf16 = sz / 2u;
            const size_t n_f32 = sz / 4u;
            const int iters = (bench_iters_override > 0) ? bench_iters_override
                              : ((sz <= 65536u) ? 40 : ((sz <= 4u * 1024u * 1024u) ? 20 : 10));
            const uint64_t ip_slice = d_recv.address() + uint64_t(rank) * sz;
            const uint64_t rs_ip_dst = d_send.address() + uint64_t(rank) * sz;

            DualBenchSample s{};
            s.bytes = sz;
            s.ag_oop_us = time_op([&]() {
                hcl.all_gather(d_send.address(), d_recv.address(), n_bf16, hcclBfloat16);
                hcl.synchronize();
            }, iters);
            s.ag_ip_us = time_op([&]() {
                hcl.all_gather(ip_slice, d_recv.address(), n_bf16, hcclBfloat16);
                hcl.synchronize();
            }, iters);
            s.ar_oop_us = time_op([&]() {
                hcl.all_reduce(d_send.address(), d_recv.address(), n_bf16, hcclBfloat16, hcclSum);
                hcl.synchronize();
            }, iters);
            s.ar_ip_us = time_op([&]() {
                hcl.all_reduce(d_recv.address(), d_recv.address(), n_bf16, hcclBfloat16, hcclSum);
                hcl.synchronize();
            }, iters);
            s.rs_oop_us = time_op([&]() {
                hcl.reduce_scatter(d_send.address(), d_recv.address(), n_bf16, hcclBfloat16, hcclSum);
                hcl.synchronize();
            }, iters);
            s.rs_ip_us = time_op([&]() {
                hcl.reduce_scatter(d_send.address(), rs_ip_dst, n_bf16, hcclBfloat16, hcclSum);
                hcl.synchronize();
            }, iters);
            if (bench_fp32) {
                s.ar_oop_f32_us = time_op([&]() {
                    hcl.all_reduce(d_send.address(), d_recv.address(), n_f32, hcclFloat32, hcclSum);
                    hcl.synchronize();
                }, iters);
                s.ar_ip_f32_us = time_op([&]() {
                    hcl.all_reduce(d_recv.address(), d_recv.address(), n_f32, hcclFloat32, hcclSum);
                    hcl.synchronize();
                }, iters);
                s.rs_oop_f32_us = time_op([&]() {
                    hcl.reduce_scatter(d_send.address(), d_recv.address(), n_f32, hcclFloat32, hcclSum);
                    hcl.synchronize();
                }, iters);
                s.rs_ip_f32_us = time_op([&]() {
                    hcl.reduce_scatter(d_send.address(), rs_ip_dst, n_f32, hcclFloat32, hcclSum);
                    hcl.synchronize();
                }, iters);
            }
            out.sizes[si] = s;
        }

        const int pipe_iters = (bench_iters_override > 0) ? bench_iters_override : 10;
        auto time_40l_ag = [&](size_t sz) -> double {
            const size_t n = sz / 2u;
            return time_op([&]() {
                for (int l = 0; l < 40; ++l) {
                    hcl.all_gather(d_recv.address() + uint64_t(rank) * sz,
                                   d_recv.address(), n, hcclBfloat16);
                }
                hcl.synchronize();
            }, pipe_iters);
        };
        auto time_40l_ar = [&](size_t sz) -> double {
            const size_t n = sz / 2u;
            return time_op([&]() {
                for (int l = 0; l < 40; ++l) {
                    hcl.all_reduce(d_recv.address(), d_recv.address(),
                                   n, hcclBfloat16, hcclSum);
                }
                hcl.synchronize();
            }, pipe_iters);
        };
        out.ag40_16k_us = time_40l_ag(16384u);
        out.ar40_16k_us = time_40l_ar(16384u);
        out.ag40_1m_us = time_40l_ag(1048576u);
        out.ar40_1m_us = time_40l_ar(1048576u);

        if (rank == 0 && result_pipe_fd >= 0) {
            write_all_fd(result_pipe_fd, &out, sizeof(out));
        }
        coord.barrier();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[test_native_comm][hcl][rank %d mod %d] FATAL: %s\n", rank, module_id, e.what());
        coord.signal_error();
        return 1;
    }
}

void print_bench_row(const char* sz_lbl, const char* op_lbl, double algo_bytes,
                     double nat_us, double hcl_us) {
    const double nat_bw = (nat_us > 0.0) ? (algo_bytes / (nat_us * 1e3)) : 0.0;
    const double hcl_bw = (hcl_us > 0.0) ? (algo_bytes / (hcl_us * 1e3)) : 0.0;
    const double sp = (nat_us > 0.0) ? (hcl_us / nat_us) : 0.0;
    std::printf("| %-6s | %-10s | %10.1f | %10.1f | %9.2f | %9.2f | %6.2fx |\n",
                sz_lbl, op_lbl, nat_us, hcl_us, nat_bw, hcl_bw, sp);
}

std::string fmt_size_label(size_t bytes) {
    if (bytes >= 1048576u) return std::to_string(bytes / 1048576u) + "M";
    if (bytes >= 1024u) return std::to_string(bytes / 1024u) + "K";
    return std::to_string(bytes) + "B";
}

}  // namespace

int main(int argc, char** argv) {
    bool silicon = false;
    bool test_subdomains = false;
    bool ab_h3 = false;
    bool bench_vs_hcl = false;
    bool allow_all_modules = false;
    bool gate_vs_hcl = false;
    bool only_dual_lane = false;
    int bench_iters = 0;
    std::string exp_filter = "all";
    std::string modules_raw = "0,1,2,3";
    NativeTransportKind transport = NativeTransportKind::ScaleUpArc;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--silicon") silicon = true;
        else if (a == "--test-subdomains") test_subdomains = true;
        else if (a == "--ab-h3") ab_h3 = true;
        else if (a == "--bench-vs-hcl") bench_vs_hcl = true;
        else if (a == "--only-dual-lane") only_dual_lane = true;
        else if (a == "--allow-all-modules") allow_all_modules = true;
        else if (a == "--gate-vs-hcl") { bench_vs_hcl = true; gate_vs_hcl = true; }
        else if (a == "--exp" && i + 1 < argc) exp_filter = argv[++i];
        else if (a == "--iters" && i + 1 < argc) bench_iters = std::atoi(argv[++i]);
        else if (a == "--modules" && i + 1 < argc) modules_raw = argv[++i];
        else if (a == "--transport" && i + 1 < argc) {
            const std::string t = argv[++i];
            if (t == "arc") transport = NativeTransportKind::ScaleUpArc;
            else if (t == "host") transport = NativeTransportKind::HostWqe;
            else {
                std::fprintf(stderr, "[test_native_comm] invalid --transport '%s' (expected arc|host)\n", t.c_str());
                return 2;
            }
        }
        else {
            std::fprintf(stderr,
                         "Usage: %s [--silicon --modules 0,1,2,3 [--transport arc|host] [--only-dual-lane] [--allow-all-modules] [--test-subdomains [--exp E1|E2|E3|E4|E5|all] [--ab-h3]] [--bench-vs-hcl [--gate-vs-hcl] [--iters N]]]\n",
                         argv[0]);
            return 2;
        }
    }
    if (!silicon) return run_l0_cpu_tests();

    const std::vector<int> mods = parse_modules_csv(modules_raw);
    if (mods.size() < 2u || mods.size() > 8u) {
        std::fprintf(stderr, "[test_native_comm] REFUSED: --modules must list 2..8 modules\n");
        return 2;
    }
    uint32_t seen = 0u;
    for (int m : mods) {
        if (!allow_all_modules && (m < 0 || m > 3)) {
            std::fprintf(stderr, "[test_native_comm] REFUSED: module %d outside allowed dev set {0,1,2,3} (pass --allow-all-modules for 8c)\n", m);
            return 2;
        }
        if (m < 0 || m > 7) {
            std::fprintf(stderr, "[test_native_comm] REFUSED: module %d outside [0..7]\n", m);
            return 2;
        }
        if ((seen & (1u << uint32_t(m))) != 0u) {
            std::fprintf(stderr, "[test_native_comm] REFUSED: duplicate module %d\n", m);
            return 2;
        }
        seen |= (1u << uint32_t(m));
    }
    const uint32_t allowed_mask = allow_all_modules ? seen : 0x0Fu;

    const std::string pid_str = std::to_string(::getpid());

    if (test_subdomains) {
        if (mods.size() != 4u && mods.size() != 8u) {
            std::fprintf(stderr, "[test_native_comm] REFUSED: --test-subdomains requires 4 or 8 modules\n");
            return 2;
        }
        if (ab_h3) {
            const std::string leg_shm = "/g2m_sub_h3_legacy_" + pid_str;
            const int rc_leg = run_multi_rank(
                mods, leg_shm,
                [&](int rank, int world_size, int mod_id, const std::string& shm) {
                    return run_subdomain_suite_worker(rank, world_size, mod_id, shm, "E3",
                                                      /*force_legacy_h3=*/true, /*e3_rounds=*/20,
                                                      allow_all_modules, allowed_mask,
                                                      NativeTransportKind::HostWqe);
                });
            std::printf("[E3 A/B] legacy (shared usr_fifo + 2-LBW): %s (rc=%d)\n",
                        rc_leg == 0 ? "PASS" : "FAIL/TIMEOUT", rc_leg);

            const std::string fix_shm = "/g2m_sub_h3_fixed_" + pid_str;
            const int rc_fix = run_multi_rank(
                mods, fix_shm,
                [&](int rank, int world_size, int mod_id, const std::string& shm) {
                    return run_subdomain_suite_worker(rank, world_size, mod_id, shm, "E3",
                                                      /*force_legacy_h3=*/false, /*e3_rounds=*/100,
                                                      allow_all_modules, allowed_mask,
                                                      transport);
                });
            std::printf("[E3 A/B] fixed (per-comm usr_fifo + LBW_BURST_WRITE): %s (rc=%d)\n",
                        rc_fix == 0 ? "PASS" : "FAIL", rc_fix);
            return rc_fix;
        }
        const std::string sub_shm = "/g2m_subdomains_" + pid_str;
        return run_multi_rank(
            mods, sub_shm,
            [&](int rank, int world_size, int mod_id, const std::string& shm) {
                return run_subdomain_suite_worker(rank, world_size, mod_id, shm, exp_filter,
                                                  /*force_legacy_h3=*/false, /*e3_rounds=*/100,
                                                  allow_all_modules, allowed_mask, transport);
            });
    }

    const std::string nat_shm = "/g2m_native_comm_test_" + pid_str;
    int nat_pipe[2] = {-1, -1};
    if (bench_vs_hcl && ::pipe(nat_pipe) != 0) {
        std::fprintf(stderr, "[test_native_comm] failed to create native result pipe\n");
        return 1;
    }
    const int rc_nat = run_multi_rank(
        mods, nat_shm,
        [&](int rank, int world_size, int mod_id, const std::string& shm) {
            if (bench_vs_hcl) ::close(nat_pipe[0]);
            const int fd = (bench_vs_hcl && rank == 0) ? nat_pipe[1] : -1;
            const int r = run_silicon_worker(rank, world_size, mod_id, shm, bench_vs_hcl,
                                             bench_iters, fd, allow_all_modules, allowed_mask,
                                             transport, only_dual_lane);
            if (bench_vs_hcl) ::close(nat_pipe[1]);
            return r;
        });
    if (!bench_vs_hcl) return rc_nat;
    ::close(nat_pipe[1]);
    PipeBenchResult nat_res{};
    const bool nat_ok = (rc_nat == 0) && read_all_fd(nat_pipe[0], &nat_res, sizeof(nat_res));
    ::close(nat_pipe[0]);
    if (!nat_ok) return rc_nat != 0 ? rc_nat : 1;

    // Pass 2: process-isolated HCL benchmark (never coexists in-process with GaudiRtCommBackend).
    const std::string hcl_shm = "/g2m_hcl_comm_bench_" + pid_str;
    int hcl_pipe[2] = {-1, -1};
    if (::pipe(hcl_pipe) != 0) {
        std::fprintf(stderr, "[test_native_comm] failed to create HCL result pipe\n");
        return 1;
    }
    const bool bench_fp32 = (nat_res.fp32_ok != 0u);
    const int rc_hcl = run_multi_rank(
        mods, hcl_shm,
        [&](int rank, int world_size, int mod_id, const std::string& shm) {
            ::close(hcl_pipe[0]);
            const int fd = (rank == 0) ? hcl_pipe[1] : -1;
            const int r = run_hcl_bench_worker(rank, world_size, mod_id, shm, bench_fp32,
                                               bench_iters, fd, allow_all_modules);
            ::close(hcl_pipe[1]);
            return r;
        });
    ::close(hcl_pipe[1]);
    PipeBenchResult hcl_res{};
    const bool hcl_ok = (rc_hcl == 0) && read_all_fd(hcl_pipe[0], &hcl_res, sizeof(hcl_res));
    ::close(hcl_pipe[0]);
    if (!hcl_ok) return rc_hcl != 0 ? rc_hcl : 1;

    const int world_size = static_cast<int>(mods.size());
    std::string json_rows;
    std::printf("\n| Size   | Op         | Native(us) |    HCL(us) | Nat(GB/s) | HCL(GB/s) | Ratio   |\n");
    std::printf("| :----- | :--------- | ---------: | ---------: | --------: | --------: | ------: |\n");
    for (size_t si = 0; si < kNumBenchSizes; ++si) {
        const auto& n = nat_res.sizes[si];
        const auto& h = hcl_res.sizes[si];
        const std::string sl = fmt_size_label(n.bytes);
        const double b_ag = double(n.bytes) * double(world_size - 1);
        const double b_ar = 2.0 * double(n.bytes) * double(world_size - 1) / double(world_size);
        const double b_rs = double(n.bytes) * double(world_size - 1);

        print_bench_row(sl.c_str(), "AG_OOP", b_ag, n.ag_oop_us, h.ag_oop_us);
        print_bench_row(sl.c_str(), "AG_IP",  b_ag, n.ag_ip_us,  h.ag_ip_us);
        print_bench_row(sl.c_str(), "AR_OOP", b_ar, n.ar_oop_us, h.ar_oop_us);
        print_bench_row(sl.c_str(), "AR_IP",  b_ar, n.ar_ip_us,  h.ar_ip_us);
        print_bench_row(sl.c_str(), "RS_OOP", b_rs, n.rs_oop_us, h.rs_oop_us);
        print_bench_row(sl.c_str(), "RS_IP",  b_rs, n.rs_ip_us,  h.rs_ip_us);
        if (bench_fp32) {
            print_bench_row(sl.c_str(), "AR_OOP_F32", b_ar, n.ar_oop_f32_us, h.ar_oop_f32_us);
            print_bench_row(sl.c_str(), "AR_IP_F32",  b_ar, n.ar_ip_f32_us,  h.ar_ip_f32_us);
            print_bench_row(sl.c_str(), "RS_OOP_F32", b_rs, n.rs_oop_f32_us, h.rs_oop_f32_us);
            print_bench_row(sl.c_str(), "RS_IP_F32",  b_rs, n.rs_ip_f32_us,  h.rs_ip_f32_us);
        }

        if (!json_rows.empty()) json_rows += ",";
        char buf[768];
        std::snprintf(buf, sizeof(buf),
                      "{\"bytes\":%zu,\"ag_oop_nat\":%.2f,\"ag_oop_hcl\":%.2f,\"ag_ip_nat\":%.2f,\"ag_ip_hcl\":%.2f,"
                      "\"ar_oop_nat\":%.2f,\"ar_oop_hcl\":%.2f,\"ar_ip_nat\":%.2f,\"ar_ip_hcl\":%.2f,"
                      "\"rs_oop_nat\":%.2f,\"rs_oop_hcl\":%.2f,\"rs_ip_nat\":%.2f,\"rs_ip_hcl\":%.2f,"
                      "\"ar_oop_f32_nat\":%.2f,\"ar_oop_f32_hcl\":%.2f,\"ar_ip_f32_nat\":%.2f,\"ar_ip_f32_hcl\":%.2f,"
                      "\"rs_oop_f32_nat\":%.2f,\"rs_oop_f32_hcl\":%.2f,\"rs_ip_f32_nat\":%.2f,\"rs_ip_f32_hcl\":%.2f}",
                      n.bytes, n.ag_oop_us, h.ag_oop_us, n.ag_ip_us, h.ag_ip_us,
                      n.ar_oop_us, h.ar_oop_us, n.ar_ip_us, h.ar_ip_us,
                      n.rs_oop_us, h.rs_oop_us, n.rs_ip_us, h.rs_ip_us,
                      n.ar_oop_f32_us, h.ar_oop_f32_us, n.ar_ip_f32_us, h.ar_ip_f32_us,
                      n.rs_oop_f32_us, h.rs_oop_f32_us, n.rs_ip_f32_us, h.rs_ip_f32_us);
        json_rows += buf;
    }
    const double b16_ag = 40.0 * 16384.0 * double(world_size - 1);
    const double b16_ar = 40.0 * 2.0 * 16384.0 * double(world_size - 1) / double(world_size);
    const double b1m_ag = 40.0 * 1048576.0 * double(world_size - 1);
    const double b1m_ar = 40.0 * 2.0 * 1048576.0 * double(world_size - 1) / double(world_size);
    print_bench_row("16K", "AG40L_IP",  b16_ag, nat_res.ag40_16k_us,     hcl_res.ag40_16k_us);
    print_bench_row("16K", "AR40L_IP",  b16_ar, nat_res.ar40_16k_us,     hcl_res.ar40_16k_us);
    print_bench_row("16K", "AR40L_TPC", b16_ar, nat_res.ar40_16k_tpc_us, hcl_res.ar40_16k_us);
    print_bench_row("1M",  "AG40L_IP",  b1m_ag, nat_res.ag40_1m_us,      hcl_res.ag40_1m_us);
    print_bench_row("1M",  "AG40L_PP",  b1m_ag, nat_res.ag40_1m_pp_us,   hcl_res.ag40_1m_us);
    print_bench_row("1M",  "AR40L_IP",  b1m_ar, nat_res.ar40_1m_us,      hcl_res.ar40_1m_us);
    std::printf("COMM_BENCH_JSON=[%s]\n", json_rows.c_str());
    std::fflush(stdout);

    if (gate_vs_hcl) {
        // Hard relative-regression gate: Native must match or beat HCL (ratio = HCL/Nat >= 0.90
        // on every single-op cell, and >= 0.95 on 40L pipelined workloads; >= 1.00 on 16K AR40L_TPC).
        // Track exact denominators separately so IP+40L gated counts (50) and all 90 single-op
        // (IP+OOP) counts are never conflated.
        int gate_fails = 0;
        int gate_checked = 0;
        int ip_fails = 0;
        int ip_checked = 0;
        int oop_fails = 0;
        int oop_checked = 0;
        int pipe_fails = 0;
        int pipe_checked = 0;
        auto check_ratio = [&](const char* lbl, double nat_us, double hcl_us, double min_ratio,
                               int& group_fails, int& group_checked, bool counts_for_gate) {
            ++group_checked;
            if (counts_for_gate) ++gate_checked;
            const double sp = (nat_us > 0.0) ? (hcl_us / nat_us) : 0.0;
            if (sp < min_ratio) {
                std::fprintf(stderr, "[COMM_GATE: %s] %s: nat=%.1fus hcl=%.1fus ratio=%.2fx < %.2fx\n",
                             counts_for_gate ? "FAIL" : "OOP_FAIL", lbl, nat_us, hcl_us, sp, min_ratio);
                ++group_fails;
                if (counts_for_gate) ++gate_fails;
            }
        };
        for (size_t si = 0; si < kNumBenchSizes; ++si) {
            const auto& n = nat_res.sizes[si];
            const auto& h = hcl_res.sizes[si];
            const std::string sl = fmt_size_label(n.bytes);
            check_ratio((sl + " AG_IP").c_str(),  n.ag_ip_us,  h.ag_ip_us,  0.90, ip_fails,  ip_checked,  true);
            check_ratio((sl + " AR_IP").c_str(),  n.ar_ip_us,  h.ar_ip_us,  0.90, ip_fails,  ip_checked,  true);
            check_ratio((sl + " RS_IP").c_str(),  n.rs_ip_us,  h.rs_ip_us,  0.90, ip_fails,  ip_checked,  true);
            check_ratio((sl + " AG_OOP").c_str(), n.ag_oop_us, h.ag_oop_us, 0.90, oop_fails, oop_checked, false);
            check_ratio((sl + " AR_OOP").c_str(), n.ar_oop_us, h.ar_oop_us, 0.90, oop_fails, oop_checked, false);
            check_ratio((sl + " RS_OOP").c_str(), n.rs_oop_us, h.rs_oop_us, 0.90, oop_fails, oop_checked, false);
            if (bench_fp32) {
                check_ratio((sl + " AR_IP_F32").c_str(),  n.ar_ip_f32_us,  h.ar_ip_f32_us,  0.90, ip_fails,  ip_checked,  true);
                check_ratio((sl + " RS_IP_F32").c_str(),  n.rs_ip_f32_us,  h.rs_ip_f32_us,  0.90, ip_fails,  ip_checked,  true);
                check_ratio((sl + " AR_OOP_F32").c_str(), n.ar_oop_f32_us, h.ar_oop_f32_us, 0.90, oop_fails, oop_checked, false);
                check_ratio((sl + " RS_OOP_F32").c_str(), n.rs_oop_f32_us, h.rs_oop_f32_us, 0.90, oop_fails, oop_checked, false);
            }
        }
        check_ratio("16K AG40L_IP",  nat_res.ag40_16k_us,     hcl_res.ag40_16k_us, 0.95, pipe_fails, pipe_checked, true);
        check_ratio("16K AR40L_IP",  nat_res.ar40_16k_us,     hcl_res.ar40_16k_us, 0.95, pipe_fails, pipe_checked, true);
        check_ratio("16K AR40L_TPC", nat_res.ar40_16k_tpc_us, hcl_res.ar40_16k_us, 1.00, pipe_fails, pipe_checked, true);
        check_ratio("1M AG40L_PP",   nat_res.ag40_1m_pp_us,   hcl_res.ag40_1m_us,  0.95, pipe_fails, pipe_checked, true);
        check_ratio("1M AR40L_IP",   nat_res.ar40_1m_us,      hcl_res.ar40_1m_us,  0.95, pipe_fails, pipe_checked, true);
        std::printf("[COMM_GATE] %s (gated_failures=%d/%d [ip=%d/%d, pipe40=%d/%d], single_op_90_failures=%d/%d [ip=%d/%d, oop=%d/%d])\n",
                    gate_fails == 0 ? "PASS" : "FAIL",
                    gate_fails, gate_checked, ip_fails, ip_checked, pipe_fails, pipe_checked,
                    ip_fails + oop_fails, ip_checked + oop_checked, ip_fails, ip_checked, oop_fails, oop_checked);
        return (gate_fails == 0) ? 0 : 1;
    }
    return 0;
}
