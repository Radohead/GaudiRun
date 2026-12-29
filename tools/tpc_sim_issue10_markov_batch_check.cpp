// Standalone Gaudi2 TPC Gen4 Hardware Simulator Verification & Statistical Gate
// for GitHub Issue #10 (DSV4.1 B >= 2 parallel stochastic Markov drafting):
//   Suite 0 (--prove-red): 5 fault-injection tests proving verifiers catch real defects before green
//   Suite 1 (B=1 A/B):     0-ULP bit-exact compatibility + Gen4 cycle regression <= +1% vs baseline ELF
//   Suite 2 (DP B=2..16):  Parallel multi-slot unpacked [64,24,B] (mixed T=0/T=1/top_k/top_p/seeds/extreme logits)
//                          vs FP64 reference, tested on both multi-TPC (1 slot/core) and multi-slot-per-core loops
//   Suite 3 (TP4 B=2..16): Full two-stage TP4 pipeline (mode=2 Top-48 packer across 4 ranks -> simulated
//                          AllGather [64,3*B,4] -> mode=1|packed_tp4 sampler) vs global 4-rank FP64 oracle
//   Suite 4 (Leviathan):   1,024 direct Gen4 kernel-sampled draws + 20,000 Monte Carlo Leviathan Eq.11 trials
//                          using REAL kernel-emitted q_dists: proves acceptance leap vs greedy AND exact
//                          unbiased marginal target distribution (chi-square + TVD gate)
//   Suite 5 (Engine SSOT): Exhaustive truth-table verification of production helpers in dsv41_control_laws.hpp
//                          (dsv41_validate_batch_stoch_scratch, scratch slices, param packer, q_dist unpacker,
//                          Dsv41BatchStochDraftConfig, and Dsv41DraftResult::slot_q_dists)
//
// Build directly on Gaudi2 host (no CMakeLists.txt changes):
//   g++ -O2 -std=c++20 -Wall -Wextra -Werror -Iinclude -isystem third_party -isystem /usr/include/habanalabs
//       -isystem /usr/include/drm -isystem /opt/habanalabs/src/hl-thunk/include/uapi
//       -isystem /opt/habanalabs/src/hl-thunk/include/specs tools/tpc_sim_issue10_markov_batch_check.cpp -ldl
//       -o logs/tpc_sim_issue10_markov_batch_check
#include "g2m/dsv41_engine.hpp"
#include "g2m/spec_sampling.hpp"

#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

// ============================================================================
// SECTION 1: libtpcsim Gen4 Infrastructure (forced gen=4 + 4 KiB Canaries)
// ============================================================================

struct SimFixState {
    std::vector<uint8_t> mmio_vec;
};
static thread_local SimFixState* g_cur_sim_fix = nullptr;
static const std::vector<uint8_t>& hooked_get_lcfg(void* vpe) {
    const auto* orig_vec = *reinterpret_cast<const std::vector<uint8_t>* const*>(
        reinterpret_cast<const char*>(vpe) + 0x170);
    if (orig_vec && orig_vec->size() > 0x500 && g_cur_sim_fix->mmio_vec.size() >= orig_vec->size()) {
        std::memcpy(g_cur_sim_fix->mmio_vec.data() + 0x500, orig_vec->data() + 0x500,
                    orig_vec->size() - 0x500);
    }
    return g_cur_sim_fix->mmio_vec;
}

enum class DType : uint8_t { F32, BF16, F16, F8, F8_152, I32, I64, I16, I8, U8 };

struct TpcSimTensorDesc {
    uint64_t baseAddr;
    uint32_t paddingValue;
    uint32_t configuration;
    struct {
        uint32_t size;
        uint32_t stride;
    } dim[5];
};
static_assert(sizeof(TpcSimTensorDesc) == 0x38, "TpcSimTensorDesc must be 56 bytes");

using ReadCB = void (*)(void* ctx, unsigned long addr, void* dst, unsigned long size, void* axuser);
using WriteCB = void (*)(void* ctx, unsigned long addr, const void* src, unsigned long size, void* axuser);
using CreateWithMemCBFn = void* (*)(uint8_t gen, uint8_t mode, ReadCB, WriteCB, void*, void*, void* ctx);
using VoidTpcFn = void (*)(void* tpc);
using LoadProgFn = void (*)(void* tpc, void* bin, uint32_t size);
using LoadDescFn = void (*)(void* tpc, uint32_t idx, const TpcSimTensorDesc* desc);
using SetSrfFn = void (*)(void* tpc, int reg, uint32_t val, uint32_t size, int thread);
using SetIrfFn = void (*)(void* tpc, int reg, int dim, int val, int thread);
using SetIrf32Fn = void (*)(void* tpc, bool enable);
using SetMemKbFn = void (*)(void* tpc, uint32_t kb);
using GetStatSzFn = uint32_t (*)(void* tpc);
using GetStatsFn = void (*)(void* tpc, uint32_t* buf, uint32_t size);

struct SimPerfStats {
    uint64_t cycles = 0;
    uint64_t max_cycles = 0;
    uint64_t insns = 0;
    uint64_t hbm_reads = 0;
    uint64_t hbm_writes = 0;
};

struct TpcSimApi {
    void* handle = nullptr;
    CreateWithMemCBFn createWithMemCB = nullptr;
    VoidTpcFn destruct = nullptr;
    VoidTpcFn init = nullptr;
    VoidTpcFn runFullKernel = nullptr;
    LoadProgFn loadVpeProgramInSize = nullptr;
    LoadDescFn loadTensorDescriptor = nullptr;
    SetSrfFn setSRF = nullptr;
    SetIrfFn setIRF = nullptr;
    SetIrf32Fn setIRF32mode = nullptr;
    SetMemKbFn setSlmSizeInKBytes = nullptr;
    SetMemKbFn setVlmSizeInKBytes = nullptr;
    GetStatSzFn getSupportedStatBufferSize = nullptr;
    GetStatsFn getVpeStatisticsInBuffer = nullptr;

    void load() {
        const char* env_lib = std::getenv("TPCSIM_LIB");
        const char* candidates[3] = {
            (env_lib && *env_lib) ? env_lib : "/usr/lib/habanalabs/libtpcsim_shared.so",
            "/usr/lib/habanalabs/libtpcsim_shared.so",
            "libtpcsim_shared.so",
        };
        for (const char* path : candidates) {
            handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
            if (handle) break;
        }
        if (!handle) {
            throw std::runtime_error(std::string("dlopen libtpcsim_shared.so failed: ") +
                                     (dlerror() ? dlerror() : "unknown"));
        }
        auto req = [&](auto& dst, const char* sym) {
            void* p = dlsym(handle, sym);
            if (!p) throw std::runtime_error(std::string("dlsym failed: ") + sym);
            dst = reinterpret_cast<std::decay_t<decltype(dst)>>(p);
        };
        req(createWithMemCB, "tpc_createWithMemCB");
        req(destruct, "tpc_destruct");
        req(init, "tpc_init");
        req(runFullKernel, "tpc_runFullKernel");
        req(loadVpeProgramInSize, "tpc_loadVpeProgramInSize");
        req(loadTensorDescriptor, "tpc_loadTensorDescriptor");
        req(setSRF, "tpc_setSRF");
        req(setIRF, "tpc_setIRF");
        req(setIRF32mode, "tpc_setIRF32mode");
        req(setSlmSizeInKBytes, "tpc_setSlmSizeInKBytes");
        req(setVlmSizeInKBytes, "tpc_setVlmSizeInKBytes");
        getSupportedStatBufferSize = reinterpret_cast<GetStatSzFn>(dlsym(handle, "tpc_getSupportedStatBufferSize"));
        getVpeStatisticsInBuffer = reinterpret_cast<GetStatsFn>(dlsym(handle, "tpc_getVpeStatisticsInBuffer"));
    }
};

uint32_t tpc_hw_dtype(DType dt) {
    switch (dt) {
        case DType::I8: return 0u;
        case DType::I16: return 1u;
        case DType::I32: return 2u;
        case DType::U8: return 3u;
        case DType::BF16: return 6u;
        case DType::F32: return 7u;
        case DType::F16: return 8u;
        case DType::F8_152: return 9u;
        case DType::F8: return 10u;
        default: throw std::invalid_argument("unsupported DType");
    }
}

size_t dtype_bytes(DType dt) {
    switch (dt) {
        case DType::I8: case DType::U8: case DType::F8_152: case DType::F8: return 1u;
        case DType::I16: case DType::BF16: case DType::F16: return 2u;
        case DType::I32: case DType::F32: return 4u;
        default: return 4u;
    }
}

bool checked_range(uint64_t off, uint64_t sz, size_t total) {
    return off <= uint64_t(total) && sz <= uint64_t(total) - off;
}

std::vector<uint8_t> extract_elf_text(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open TPC ELF: " + path);
    std::vector<uint8_t> elf((std::istreambuf_iterator<char>(f)), {});
    if (elf.size() < 52 || elf[0] != 0x7f || elf[1] != 'E' || elf[2] != 'L' || elf[3] != 'F')
        throw std::runtime_error("invalid ELF header: " + path);
    auto rd16 = [&](size_t off) -> uint16_t { uint16_t v = 0; std::memcpy(&v, elf.data() + off, 2); return v; };
    auto rd32 = [&](size_t off) -> uint32_t { uint32_t v = 0; std::memcpy(&v, elf.data() + off, 4); return v; };
    auto rd64 = [&](size_t off) -> uint64_t { uint64_t v = 0; std::memcpy(&v, elf.data() + off, 8); return v; };
    const uint8_t ei_class = elf[4];
    uint64_t shoff = 0; uint16_t shentsize = 0, shnum = 0, shstrndx = 0, min_shent = 0;
    if (ei_class == 1) { shoff = rd32(32); shentsize = rd16(46); shnum = rd16(48); shstrndx = rd16(50); min_shent = 40u; }
    else if (ei_class == 2) {
        if (elf.size() < 64) throw std::runtime_error("truncated ELF64 header: " + path);
        shoff = rd64(40); shentsize = rd16(58); shnum = rd16(60); shstrndx = rd16(62); min_shent = 64u;
    } else throw std::runtime_error("unsupported ELF class: " + path);
    if (shnum == 0 || shentsize < min_shent || shstrndx >= shnum ||
        !checked_range(shoff, uint64_t(shnum) * uint64_t(shentsize), elf.size()))
        throw std::runtime_error("corrupt ELF section table: " + path);
    const size_t str_hdr = size_t(shoff) + size_t(shstrndx) * size_t(shentsize);
    const uint64_t str_off = (ei_class == 1) ? rd32(str_hdr + 16) : rd64(str_hdr + 24);
    const uint64_t str_sz = (ei_class == 1) ? rd32(str_hdr + 20) : rd64(str_hdr + 32);
    if (!checked_range(str_off, str_sz, elf.size())) throw std::runtime_error("corrupt .shstrtab: " + path);
    for (uint16_t i = 0; i < shnum; ++i) {
        const size_t h = size_t(shoff) + size_t(i) * size_t(shentsize);
        const uint32_t name_off = rd32(h + 0);
        const uint64_t sec_off = (ei_class == 1) ? rd32(h + 16) : rd64(h + 24);
        const uint64_t sec_sz = (ei_class == 1) ? rd32(h + 20) : rd64(h + 32);
        if (uint64_t(name_off) < str_sz) {
            const char* nm = reinterpret_cast<const char*>(elf.data() + size_t(str_off) + size_t(name_off));
            const size_t max_len = size_t(str_sz - uint64_t(name_off));
            const size_t nlen = ::strnlen(nm, max_len);
            if (nlen == 5u && std::memcmp(nm, ".text", 5u) == 0) {
                if (sec_sz == 0 || !checked_range(sec_off, sec_sz, elf.size()))
                    throw std::runtime_error("invalid .text bounds: " + path);
                std::vector<uint8_t> txt(elf.begin() + ptrdiff_t(sec_off), elf.begin() + ptrdiff_t(sec_off + sec_sz));
                while ((txt.size() % 32u) != 0) txt.push_back(0);
                return txt;
            }
        }
    }
    throw std::runtime_error("no .text section in ELF: " + path);
}

struct SimTensorSpec {
    DType dtype = DType::F32;
    uint32_t dims = 1;
    std::array<uint32_t, 5> sizes{1, 1, 1, 1, 1};
    std::array<uint32_t, 5> strides{0, 0, 0, 0, 0};
    uint32_t paddingValue = 0;
    uint64_t va_offset = 0;
    size_t elem_count() const {
        size_t mx = 1; uint32_t st = 1;
        for (uint32_t d = 0; d < 5; ++d) {
            const uint32_t cur_st = strides[d] ? strides[d] : st;
            if (sizes[d] > 0) mx = std::max(mx, size_t(cur_st) * size_t(sizes[d]));
            st = cur_st * std::max(1u, sizes[d]);
        }
        return mx;
    }
    size_t payload_bytes() const { return elem_count() * dtype_bytes(dtype); }
};

SimTensorSpec make_t1(DType dt, uint32_t s0) {
    SimTensorSpec sp; sp.dtype = dt; sp.dims = 1; sp.sizes = {s0, 1, 1, 1, 1}; return sp;
}
SimTensorSpec make_t2(DType dt, uint32_t s0, uint32_t s1) {
    SimTensorSpec sp; sp.dtype = dt; sp.dims = 2; sp.sizes = {s0, s1, 1, 1, 1}; return sp;
}
SimTensorSpec make_t3(DType dt, uint32_t s0, uint32_t s1, uint32_t s2) {
    SimTensorSpec sp; sp.dtype = dt; sp.dims = 3; sp.sizes = {s0, s1, s2, 1, 1}; return sp;
}

struct SimRegion {
    static constexpr size_t kGuardBytes = 4096;
    static constexpr uint8_t kCanary = 0xA5;
    uint64_t base_va = 0; size_t payload_bytes = 0; bool writable = true;
    std::vector<uint8_t> raw;
    uint8_t* data() { return raw.data() + kGuardBytes; }
    const uint8_t* data() const { return raw.data() + kGuardBytes; }
    template <typename T> T* ptr() { return reinterpret_cast<T*>(data()); }
    template <typename T> const T* ptr() const { return reinterpret_cast<const T*>(data()); }
    void verify_guards(const std::string& label) const {
        for (size_t i = 0; i < kGuardBytes; ++i) {
            if (raw[i] != kCanary)
                throw std::runtime_error(label + ": pre-buffer canary corrupted at -" + std::to_string(kGuardBytes - i));
            if (raw[kGuardBytes + payload_bytes + i] != kCanary)
                throw std::runtime_error(label + ": post-buffer canary corrupted at +" + std::to_string(i));
        }
    }
};

struct SimMemory {
    const std::vector<uint8_t>* text = nullptr;
    std::vector<SimRegion> regions;
    uint64_t next_va = 0x10000000ull;
    uint64_t total_reads = 0, total_writes = 0;
    std::vector<std::string> violations;

    int add_region(size_t payload_bytes, bool writable = true, uint8_t fill = 0) {
        SimRegion r; r.base_va = next_va; r.payload_bytes = std::max<size_t>(payload_bytes, 64u);
        r.writable = writable; r.raw.assign(SimRegion::kGuardBytes * 2u + r.payload_bytes, SimRegion::kCanary);
        std::memset(r.data(), fill, r.payload_bytes);
        next_va += ((r.payload_bytes + 0xffffull) & ~0xffffull);
        regions.push_back(std::move(r));
        return int(regions.size() - 1);
    }
    int add_tensor(const SimTensorSpec& sp, bool writable = true, uint8_t fill = 0) {
        return add_region(sp.payload_bytes(), writable, fill);
    }
    static void read_cb(void* vctx, unsigned long addr, void* dst, unsigned long size, void*) {
        auto* self = static_cast<SimMemory*>(vctx);
        if (self->text && checked_range(uint64_t(addr), uint64_t(size), self->text->size())) {
            std::memcpy(dst, self->text->data() + addr, size); return;
        }
        for (const auto& r : self->regions) {
            if (addr >= r.base_va && checked_range(uint64_t(addr - r.base_va), uint64_t(size), r.payload_bytes)) {
                std::memcpy(dst, r.data() + (addr - r.base_va), size); self->total_reads += size; return;
            }
        }
        std::ostringstream os; os << "OOB READ addr=0x" << std::hex << addr << " size=" << std::dec << size;
        self->violations.push_back(os.str()); std::memset(dst, 0, size);
    }
    static void write_cb(void* vctx, unsigned long addr, const void* src, unsigned long size, void*) {
        auto* self = static_cast<SimMemory*>(vctx);
        for (auto& r : self->regions) {
            if (addr >= r.base_va && checked_range(uint64_t(addr - r.base_va), uint64_t(size), r.payload_bytes)) {
                if (!r.writable) {
                    std::ostringstream os; os << "WRITE TO RO REGION addr=0x" << std::hex << addr;
                    self->violations.push_back(os.str()); return;
                }
                std::memcpy(r.data() + (addr - r.base_va), src, size); self->total_writes += size; return;
            }
        }
        std::ostringstream os; os << "OOB WRITE addr=0x" << std::hex << addr << " size=" << std::dec << size;
        self->violations.push_back(os.str());
    }
    void verify_clean(const std::string& label) const {
        if (!violations.empty()) throw std::runtime_error(label + ": memory violation: " + violations.front());
        for (size_t i = 0; i < regions.size(); ++i) regions[i].verify_guards(label + " region#" + std::to_string(i));
    }
};

TpcSimTensorDesc make_desc(const SimTensorSpec& sp, uint64_t va) {
    TpcSimTensorDesc d{};
    d.baseAddr = va; d.paddingValue = sp.paddingValue;
    const uint32_t last_dim = sp.dims > 0 ? (sp.dims - 1u) : 0u;
    d.configuration = tpc_hw_dtype(sp.dtype) | (0x1fu << 8) | (last_dim << 16);
    uint32_t st0 = sp.strides[0] ? sp.strides[0] : 1u;
    uint32_t st1 = sp.strides[1] ? sp.strides[1] : (st0 * std::max(1u, sp.sizes[0]));
    uint32_t st2 = sp.strides[2] ? sp.strides[2] : (st1 * std::max(1u, sp.sizes[1]));
    uint32_t st3 = sp.strides[3] ? sp.strides[3] : (st2 * std::max(1u, sp.sizes[2]));
    uint32_t st4 = sp.strides[4] ? sp.strides[4] : (st3 * std::max(1u, sp.sizes[3]));
    if (last_dim < 1u) st1 = 0u;
    if (last_dim < 2u) st2 = 0u;
    if (last_dim < 3u) st3 = 0u;
    if (last_dim < 4u) st4 = 0u;
    d.dim[0] = {sp.sizes[0], st0}; d.dim[1] = {sp.sizes[1], st1}; d.dim[2] = {sp.sizes[2], st2};
    d.dim[3] = {sp.sizes[3], st3}; d.dim[4] = {sp.sizes[4], st4};
    return d;
}

void run_tpc_kernel_sim(const TpcSimApi& api, const std::vector<uint8_t>& text, const std::string& label,
                        SimMemory& mem, const std::vector<std::pair<int, SimTensorSpec>>& tensors,
                        const std::vector<uint32_t>& srfs, std::array<uint32_t, 5> grid_sizes,
                        uint32_t split_dim, uint32_t tpcs, SimPerfStats* perf = nullptr) {
    mem.text = &text; mem.violations.clear();
    const uint64_t rd0 = mem.total_reads, wr0 = mem.total_writes;
    if (perf) *perf = SimPerfStats{};
    const uint32_t total_work = grid_sizes[split_dim];
    const uint32_t active_tpcs = std::min(tpcs, total_work);
    for (uint32_t i = 0; i < active_tpcs; ++i) {
        const uint32_t first = total_work * i / active_tpcs;
        const uint32_t work = total_work * (i + 1) / active_tpcs - first;
        void* tpc = api.createWithMemCB(4, 0, &SimMemory::read_cb, &SimMemory::write_cb, nullptr, nullptr, &mem);
        if (!tpc) throw std::runtime_error("tpc_createWithMemCB(gen=4) failed for " + label);
        api.setSlmSizeInKBytes(tpc, 16u); api.setVlmSizeInKBytes(tpc, 80u);
        api.init(tpc); api.setIRF32mode(tpc, true);
        api.loadVpeProgramInSize(tpc, const_cast<uint8_t*>(text.data()), uint32_t(text.size()));
        for (size_t ti = 0; ti < tensors.size(); ++ti) {
            const auto d = make_desc(tensors[ti].second, mem.regions[size_t(tensors[ti].first)].base_va + tensors[ti].second.va_offset);
            api.loadTensorDescriptor(tpc, uint32_t(ti), &d);
        }
        SimFixState fix; fix.mmio_vec.assign(4096, 0);
        for (size_t ti = 0; ti < tensors.size() && ti < 16; ++ti) {
            const auto d50 = make_desc(tensors[ti].second, mem.regions[size_t(tensors[ti].first)].base_va + tensors[ti].second.va_offset);
            std::memcpy(fix.mmio_vec.data() + ti * 0x50, &d50, sizeof(d50));
        }
        void** vpe_arr = *reinterpret_cast<void***>(reinterpret_cast<char*>(tpc) + 0x40);
        void* vpe = vpe_arr[0];
        void** orig_vtbl = *reinterpret_cast<void***>(vpe);
        std::vector<void*> vtbl_copy(orig_vtbl, orig_vtbl + 160);
        vtbl_copy[0xa8 / 8] = reinterpret_cast<void*>(&hooked_get_lcfg);
        *reinterpret_cast<void***>(vpe) = vtbl_copy.data();
        g_cur_sim_fix = &fix;
        for (size_t k = 0; k < srfs.size(); ++k) api.setSRF(tpc, int(k), srfs[k], 4u, 0);
        for (uint32_t dim = 0; dim < 5; ++dim) {
            const uint32_t base = (dim == split_dim) ? first : 0u;
            const uint32_t sz = (dim == split_dim) ? work : grid_sizes[dim];
            api.setIRF(tpc, 0, int(dim), int(base), 0); api.setIRF(tpc, 1, int(dim), int(sz), 0);
        }
        api.runFullKernel(tpc);
        if (perf && api.getSupportedStatBufferSize && api.getVpeStatisticsInBuffer) {
            const uint32_t nstats = api.getSupportedStatBufferSize(tpc);
            if (nstats >= 2u) {
                std::vector<uint32_t> sbuf(nstats, 0u);
                api.getVpeStatisticsInBuffer(tpc, sbuf.data(), nstats);
                perf->cycles += sbuf[0];
                perf->max_cycles = std::max<uint64_t>(perf->max_cycles, sbuf[0]);
                perf->insns += sbuf[1];
            }
        }
        *reinterpret_cast<void***>(vpe) = orig_vtbl; g_cur_sim_fix = nullptr; api.destruct(tpc);
    }
    if (perf) {
        perf->hbm_reads = mem.total_reads - rd0;
        perf->hbm_writes = mem.total_writes - wr0;
    }
    mem.text = nullptr; mem.verify_clean(label);
}

// ============================================================================
// SECTION 2: Kernel ABI + Host FP64 Reference + Exact Verifier Predicates
// ============================================================================

static constexpr uint32_t kModeLegacyC1 = 0u;
static constexpr uint32_t kModeBatchLin = 1u;
static constexpr uint32_t kModeTp4Pack  = 2u;

uint32_t pack_step_idx(int step, uint32_t mode, bool packed_tp4 = false) {
    return uint32_t(step & 7) | ((mode & 3u) << 8) | (packed_tp4 ? (1u << 10) : 0u);
}

uint32_t host_fmix32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x85ebca6bu;
    x ^= x >> 13;
    x *= 0xc2b2ae35u;
    x ^= x >> 16;
    return x;
}

float host_slot_rng_u01(uint32_t seed_lo, uint32_t seed_hi, uint32_t slot_b, uint32_t step) {
    uint32_t h0 = seed_lo ^ ((slot_b + 1u) * 0x9e3779b9u) ^ ((step + 1u) * 0x85ebca6bu);
    uint32_t h1 = seed_hi ^ ((step + 1u) * 0xc2b2ae35u) ^ ((slot_b + 1u) * 0x27d4eb2du);
    h0 = host_fmix32(h0 ^ host_fmix32(h1));
    h1 = host_fmix32(h1 ^ h0);
    const uint32_t bits = 0x3f800000u | ((h0 ^ h1) >> 9);
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f - 1.0f;
}

struct SlotParamCfg {
    float temperature = 1.0f;
    int32_t top_k = 0;
    float top_p = 1.0f;
    float cut_n = 20.0f;
    std::array<float, 5> u5{0.1f, 0.2f, 0.3f, 0.4f, 0.5f};
    bool greedy = false;
    bool use_seed_rng = true;
    uint64_t seed = 0x123456789abcdef0ull;
};

void write_slot_params_row(float* row64, const SlotParamCfg& cfg) {
    std::memset(row64, 0, 64 * sizeof(float));
    const float inv_t = (cfg.greedy || cfg.temperature <= 1e-4f) ? 0.0f : (1.0f / cfg.temperature);
    row64[0] = inv_t;
    std::memcpy(&row64[1], &cfg.top_k, 4);
    row64[2] = cfg.top_p;
    row64[3] = cfg.cut_n;
    for (int s = 0; s < 5; ++s) row64[4 + s] = cfg.u5[size_t(s)];
    const uint32_t flags = (cfg.greedy ? 1u : 0u) | (cfg.use_seed_rng ? 2u : 0u);
    const uint32_t slo = uint32_t(cfg.seed & 0xffffffffull);
    const uint32_t shi = uint32_t((cfg.seed >> 32) & 0xffffffffull);
    std::memcpy(&row64[9], &flags, 4);
    std::memcpy(&row64[10], &slo, 4);
    std::memcpy(&row64[11], &shi, 4);
}

struct RefSlotOut {
    int32_t token = 0;
    size_t keep = 0;
    std::array<double, 192> prob{};
    std::array<int32_t, 192> id{};
};

RefSlotOut fp64_ref_slot(const std::array<float, 192>& logits,
                         const std::array<int32_t, 192>& ids,
                         const SlotParamCfg& cfg, int slot_b, int step) {
    RefSlotOut out{};
    out.prob.fill(0.0);
    out.id.fill(-1);

    const float inv_temp = (cfg.greedy || cfg.temperature <= 1e-4f) ? 0.0f : (1.0f / cfg.temperature);
    const bool eff_greedy = cfg.greedy || !(inv_temp > 0.0f) || inv_temp > 1.0e20f;
    const float cut_n = (cfg.cut_n > 0.0f) ? cfg.cut_n : 20.0f;
    float u_k = cfg.use_seed_rng
        ? host_slot_rng_u01(uint32_t(cfg.seed & 0xffffffffull), uint32_t(cfg.seed >> 32), uint32_t(slot_b), uint32_t(step))
        : cfg.u5[size_t(step)];
    if (!(u_k >= 0.0f)) u_k = 0.0f;
    if (u_k >= 1.0f) u_k = std::nextafter(1.0f, 0.0f);

    double raw_mx = -std::numeric_limits<double>::infinity();
    bool any_valid = false;
    for (size_t i = 0; i < 192; ++i) {
        if (std::isfinite(logits[i]) && ids[i] >= 0 && ids[i] < 0x7fffff) {
            any_valid = true;
            if (double(logits[i]) > raw_mx) raw_mx = double(logits[i]);
        }
    }
    if (!any_valid) return out;

    struct Cand { double w; int32_t id; size_t lane; };
    std::vector<Cand> cands;
    cands.reserve(192);
    for (size_t i = 0; i < 192; ++i) {
        if (!std::isfinite(logits[i]) || ids[i] < 0 || ids[i] >= 0x7fffff) continue;
        if (eff_greedy) {
            if (double(logits[i]) == raw_mx) cands.push_back({1.0, ids[i], i});
        } else {
            const double d = (double(logits[i]) - raw_mx) * double(inv_temp);
            if (d >= -double(cut_n)) {
                const double e = std::exp(d);
                if (e > 0.0) cands.push_back({e, ids[i], i});
            }
        }
    }
    if (cands.empty()) return out;

    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        if (a.w != b.w) return a.w > b.w;
        if (a.id != b.id) return a.id < b.id;
        return a.lane < b.lane;
    });

    const size_t max_rk = eff_greedy ? 1u : ((cfg.top_k > 0 && cfg.top_k < 192) ? size_t(cfg.top_k) : 192u);
    size_t lim = std::min(cands.size(), max_rk);
    double sum_k = 0.0;
    for (size_t i = 0; i < lim; ++i) sum_k += cands[i].w;

    size_t keep = lim;
    double final_sum = sum_k;
    if (!eff_greedy && cfg.top_p > 0.0f && cfg.top_p < 1.0f && lim > 1u && sum_k > 0.0) {
        const double thr = double(cfg.top_p) * sum_k;
        double cum = 0.0;
        for (size_t i = 0; i < lim; ++i) {
            cum += cands[i].w;
            if (cum >= thr) {
                keep = i + 1u;
                final_sum = cum;
                break;
            }
        }
    }

    const double target = double(u_k) * final_sum;
    double cum = 0.0;
    size_t pick = keep - 1u;
    for (size_t i = 0; i < keep; ++i) {
        cum += cands[i].w;
        if (cum >= target) { pick = i; break; }
    }
    out.token = cands[pick].id;
    out.keep = keep;
    for (size_t i = 0; i < keep; ++i) {
        out.prob[i] = cands[i].w / final_sum;
        out.id[i] = cands[i].id;
    }
    return out;
}

// Reusable strict verifier for a single slot's output (also exercised by --prove-red!).
struct VerifySlotReport {
    bool ok = true;
    std::string reason;
    double max_abs_err = 0.0;
    double prob_sum = 0.0;
};

VerifySlotReport verify_slot_output(const float* got_prob192, const int32_t* got_id192,
                                    int32_t got_prev_tok, int32_t got_out_tok,
                                    const RefSlotOut& ref, double prob_tol = 2.0e-5,
                                    bool check_exact_tok = true) {
    VerifySlotReport r{};
    if (got_prev_tok != got_out_tok) {
        r.ok = false;
        r.reason = "prev_tok (" + std::to_string(got_prev_tok) + ") != out_tok (" + std::to_string(got_out_tok) + ")";
        return r;
    }
    double s = 0.0;
    for (size_t i = 0; i < 192; ++i) {
        const float p = got_prob192[i];
        const int32_t id = got_id192[i];
        if (!std::isfinite(p) || p < 0.0f) {
            r.ok = false;
            r.reason = "non-finite or negative prob at lane " + std::to_string(i);
            return r;
        }
        s += double(p);
        if (i < ref.keep) {
            if (id < 0) {
                r.ok = false;
                r.reason = "invalid id=-1 inside active keep range lane " + std::to_string(i);
                return r;
            }
            const double err = std::abs(double(p) - ref.prob[i]);
            r.max_abs_err = std::max(r.max_abs_err, err);
            if (err > prob_tol) {
                r.ok = false;
                r.reason = "prob mismatch at lane " + std::to_string(i) + ": got=" + std::to_string(p) +
                           " ref=" + std::to_string(ref.prob[i]) + " err=" + std::to_string(err);
                return r;
            }
            // Only require exact ID order when adjacent probabilities aren't within f32 noise (~2e-6)
            const bool near_tie = (i > 0 && std::abs(ref.prob[i] - ref.prob[i - 1]) < 5e-6) ||
                                  (i + 1 < ref.keep && std::abs(ref.prob[i] - ref.prob[i + 1]) < 5e-6);
            if (!near_tie && id != ref.id[i]) {
                r.ok = false;
                r.reason = "id mismatch at lane " + std::to_string(i) + ": got=" + std::to_string(id) +
                           " ref=" + std::to_string(ref.id[i]);
                return r;
            }
        } else {
            if (p != 0.0f || id != -1) {
                r.ok = false;
                r.reason = "tail not cleared at lane " + std::to_string(i) + ": prob=" + std::to_string(p) +
                           " id=" + std::to_string(id);
                return r;
            }
        }
    }
    r.prob_sum = s;
    if (ref.keep > 0) {
        if (std::abs(s - 1.0) > 1.0e-5) {
            r.ok = false;
            r.reason = "q_dist unnormalized: sum=" + std::to_string(s);
            return r;
        }
    } else {
        if (s != 0.0) {
            r.ok = false;
            r.reason = "empty dist has nonzero sum=" + std::to_string(s);
            return r;
        }
    }
    if (check_exact_tok && got_out_tok != ref.token) {
        r.ok = false;
        r.reason = "sampled token mismatch: got=" + std::to_string(got_out_tok) +
                   " ref=" + std::to_string(ref.token);
        return r;
    }
    return r;
}

bool verify_rng_slot_independence(const std::vector<int32_t>& slot0_draws,
                                  const std::vector<int32_t>& slot1_draws,
                                  double max_collision_rate, std::string& reason) {
    if (slot0_draws.size() != slot1_draws.size() || slot0_draws.empty()) {
        reason = "invalid draw vector size";
        return false;
    }
    size_t eq = 0;
    for (size_t i = 0; i < slot0_draws.size(); ++i) {
        if (slot0_draws[i] == slot1_draws[i]) ++eq;
    }
    const double rate = double(eq) / double(slot0_draws.size());
    if (rate > max_collision_rate) {
        reason = "cross-slot RNG collision rate too high: " + std::to_string(rate) +
                 " > " + std::to_string(max_collision_rate);
        return false;
    }
    return true;
}

bool verify_b1_bit_exact(const std::vector<uint8_t>& base_bytes,
                         const std::vector<uint8_t>& new_bytes,
                         std::string& reason) {
    if (base_bytes.size() != new_bytes.size()) {
        reason = "size mismatch";
        return false;
    }
    for (size_t i = 0; i < base_bytes.size(); ++i) {
        if (base_bytes[i] != new_bytes[i]) {
            reason = "byte diff at offset " + std::to_string(i);
            return false;
        }
    }
    return true;
}

// ============================================================================
// SECTION 3: Suite 0 — --prove-red Fault Injection (Must Catch 5/5 Real Bugs)
// ============================================================================

void run_prove_red() {
    std::printf("=== Suite 0: --prove-red Fault Injection ===\n");
    int caught = 0;

    // Build one valid reference slot
    std::array<float, 192> logits{};
    std::array<int32_t, 192> ids{};
    for (size_t i = 0; i < 192; ++i) {
        logits[i] = 10.0f - 0.15f * float(i);
        ids[i] = int32_t(100 + i * 3);
    }
    SlotParamCfg cfg;
    cfg.temperature = 1.0f; cfg.top_k = 40; cfg.top_p = 0.9f; cfg.use_seed_rng = true; cfg.seed = 42;
    const RefSlotOut ref = fp64_ref_slot(logits, ids, cfg, 0, 0);
    std::array<float, 192> good_p{};
    std::array<int32_t, 192> good_i{};
    for (size_t i = 0; i < 192; ++i) { good_p[i] = float(ref.prob[i]); good_i[i] = ref.id[i]; }

    // Sanity: clean input passes
    {
        auto vr = verify_slot_output(good_p.data(), good_i.data(), ref.token, ref.token, ref);
        if (!vr.ok) throw std::runtime_error("prove-red clean sanity failed: " + vr.reason);
    }

    // RED-1: Shared RNG collision across two slots
    {
        std::vector<int32_t> s0(64), s1(64);
        for (size_t i = 0; i < 64; ++i) { s0[i] = int32_t(100 + (i % 10)); s1[i] = s0[i]; }
        std::string rsn;
        if (verify_rng_slot_independence(s0, s1, 0.35, rsn))
            throw std::runtime_error("RED-1 FAILED: verifier did NOT catch shared-RNG slot collision!");
        std::printf("  [RED-1 CAUGHT] shared_rng_collision -> %s\n", rsn.c_str());
        ++caught;
    }

    // RED-2: Unnormalized q_dist (sum = 1.15)
    {
        auto bad_p = good_p;
        for (size_t i = 0; i < ref.keep; ++i) bad_p[i] *= 1.15f;
        auto vr = verify_slot_output(bad_p.data(), good_i.data(), ref.token, ref.token, ref);
        if (vr.ok) throw std::runtime_error("RED-2 FAILED: verifier did NOT catch unnormalized q_dist!");
        std::printf("  [RED-2 CAUGHT] unnormalized_q_dist -> %s\n", vr.reason.c_str());
        ++caught;
    }

    // RED-3: Stale tail not cleared past keep_v
    {
        auto bad_p = good_p;
        auto bad_i = good_i;
        bad_p[ref.keep] = 1e-4f;
        bad_i[ref.keep] = 9999;
        auto vr = verify_slot_output(bad_p.data(), bad_i.data(), ref.token, ref.token, ref);
        if (vr.ok) throw std::runtime_error("RED-3 FAILED: verifier did NOT catch uncleared tail!");
        std::printf("  [RED-3 CAUGHT] stale_tail_not_cleared -> %s\n", vr.reason.c_str());
        ++caught;
    }

    // RED-4: Cross-slot OOB write corrupting adjacent slot's token/prob
    {
        auto bad_p = good_p;
        bad_p[0] += 0.05f;
        auto vr = verify_slot_output(bad_p.data(), good_i.data(), ref.token, ref.token + 1, ref);
        if (vr.ok) throw std::runtime_error("RED-4 FAILED: verifier did NOT catch cross-slot corruption!");
        std::printf("  [RED-4 CAUGHT] oob_cross_slot_corrupt -> %s\n", vr.reason.c_str());
        ++caught;
    }

    // RED-5: Broken B=1 legacy regression (1-byte bit flip)
    {
        std::vector<uint8_t> b0(256, 0x3c), b1 = b0;
        b1[17] ^= 0x01;
        std::string rsn;
        if (verify_b1_bit_exact(b0, b1, rsn))
            throw std::runtime_error("RED-5 FAILED: verifier did NOT catch B=1 bit regression!");
        std::printf("  [RED-5 CAUGHT] b1_legacy_regression -> %s\n", rsn.c_str());
        ++caught;
    }

    // RED-6: Fail-Closed scratch validator catches invalid B_plan / unaligned / dfly2 / null tp4_ag
    {
        const char* rsn = nullptr;
        if (g2m::dsv41_validate_batch_stoch_scratch(17, 16, true, false, 0x10000, 0x20000, 0x30000, 1, &rsn))
            throw std::runtime_error("RED-6 FAILED: validator allowed B_plan=17!");
        if (g2m::dsv41_validate_batch_stoch_scratch(16, 16, true, false, 0x10080, 0x20000, 0x30000, 1, &rsn))
            throw std::runtime_error("RED-6 FAILED: validator allowed unaligned dfly_cand_ids!");
        if (g2m::dsv41_validate_batch_stoch_scratch(16, 16, true, true, 0x10000, 0x20000, 0x30000, 1, &rsn))
            throw std::runtime_error("RED-6 FAILED: validator allowed dfly2_enabled=true!");
        if (g2m::dsv41_validate_batch_stoch_scratch(16, 16, true, false, 0x10000, 0, 0x30000, 1, &rsn))
            throw std::runtime_error("RED-6 FAILED: validator allowed null tp4_ag_part on TP4!");
        std::printf("  [RED-6 CAUGHT] fail_closed_scratch_guard -> %s\n", rsn ? rsn : "rejected");
        ++caught;
    }

    if (caught != 6) throw std::runtime_error("prove-red did not catch all 6 injected faults");
    std::printf("PASS: Suite 0 (--prove-red) caught 6/6 injected faults\n\n");
}

// ============================================================================
// SECTION 4: Suite 1 — B=1 Legacy C1 0-ULP & Cycle A/B vs Baseline ELF
// ============================================================================

void run_suite1_b1_ab(const TpcSimApi& api, const std::vector<uint8_t>& base_txt,
                      const std::vector<uint8_t>& new_txt) {
    std::printf("=== Suite 1: B=1 Legacy C1 0-ULP Bit-Exact & Cycle A/B ===\n");
    struct B1Case {
        const char* name;
        float temp;
        int32_t top_k;
        float top_p;
        int32_t allow_tree;
        float max_p1, min_p2, min_rat;
    };
    const std::vector<B1Case> cases = {
        {"linear_T1_full",     1.0f,   0, 1.00f, 0, 0.80f, 0.05f, 0.20f},
        {"linear_T08_k40_p90", 0.8f,  40, 0.90f, 0, 0.80f, 0.05f, 0.20f},
        {"tree_adapt_on",      1.0f, 192, 0.95f, 1, 0.95f, 0.05f, 0.10f},
        {"tree_adapt_off",     0.5f,  20, 0.80f, 1, 0.10f, 0.90f, 0.95f},
        {"tree_forced_2",      1.0f,  64, 0.92f, 2, 0.80f, 0.05f, 0.20f},
    };

    uint64_t total_base_cyc = 0, total_new_cyc = 0;
    int total_checks = 0;

    for (size_t ci = 0; ci < cases.size(); ++ci) {
        const auto& tc = cases[ci];
        auto run_chain = [&](const std::vector<uint8_t>& txt, const std::string& tag,
                             uint64_t& cyc_sum) -> std::vector<uint8_t> {
            std::normal_distribution<float> nd(0.0f, 1.8f);
            SimMemory mem;
            const auto sp_pv = make_t3(DType::F32, 64, 24, 1);
            const auto sp_pi = make_t3(DType::I32, 64, 24, 1);
            const auto sp_pm = make_t1(DType::F32, 64);
            const auto sp_pt = make_t1(DType::I32, 64);
            const auto sp_ot = make_t1(DType::I32, 64);
            const auto sp_cp = make_t2(DType::F32, 192, 5);
            const auto sp_ci = make_t2(DType::I32, 192, 5);
            const auto sp_tf = make_t3(DType::I32, 64, 24, 1);
            int r_pv = mem.add_tensor(sp_pv, false);
            int r_pi = mem.add_tensor(sp_pi, false);
            int r_pm = mem.add_tensor(sp_pm, false);
            int r_pt = mem.add_tensor(sp_pt, true, 0x55);
            int r_ot = mem.add_tensor(sp_ot, true, 0x00);
            int r_cp = mem.add_tensor(sp_cp, true, 0x77);
            int r_ci = mem.add_tensor(sp_ci, true, 0x77);
            int r_tf = mem.add_tensor(sp_tf, true, 0x00);

            // Populate params (exact C1 layout)
            float* pm = mem.regions[size_t(r_pm)].ptr<float>();
            std::memset(pm, 0, 64 * 4);
            pm[0] = 1.0f / tc.temp;
            std::memcpy(&pm[1], &tc.top_k, 4);
            pm[2] = tc.top_p;
            pm[3] = 20.0f;
            pm[4] = 0.13f; pm[5] = 0.41f; pm[6] = 0.72f; pm[7] = 0.27f; pm[8] = 0.88f;
            std::memcpy(&pm[10], &tc.allow_tree, 4);
            pm[11] = tc.max_p1;
            pm[12] = tc.min_p2;
            pm[13] = tc.min_rat;

            std::mt19937 lrng(uint32_t(1000u + ci * 31u));
            std::vector<uint8_t> snapshot;
            for (int step = 0; step < 5; ++step) {
                float* pv = mem.regions[size_t(r_pv)].ptr<float>();
                int32_t* pi = mem.regions[size_t(r_pi)].ptr<int32_t>();
                std::fill(pv, pv + 64 * 24, -1.0e20f);
                std::fill(pi, pi + 64 * 24, -1);
                for (int part = 0; part < 24; ++part) {
                    for (int lane = 0; lane < 8; ++lane) {
                        const int idx = part * 64 + lane;
                        const int tok = part * 500 + lane * 13 + step * 3 + 7;
                        // Give top candidates sharp gap to exercise tree & nucleus branches
                        float val = (part == 0 && lane == 0) ? 5.2f :
                                    (part == 0 && lane == 1) ? 4.8f :
                                    (part == 1 && lane == 0) ? 4.1f :
                                    (nd(lrng));
                        pv[idx] = val;
                        pi[idx] = tok;
                    }
                }
                SimPerfStats ps{};
                run_tpc_kernel_sim(api, txt, tag + "_" + tc.name + "_s" + std::to_string(step), mem,
                                   {{r_pv, sp_pv}, {r_pi, sp_pi}, {r_pm, sp_pm}, {r_pt, sp_pt},
                                    {r_ot, sp_ot}, {r_cp, sp_cp}, {r_ci, sp_ci}, {r_tf, sp_tf}},
                                   {uint32_t(step)}, {1, 1, 1, 1, 1}, 0, 1, &ps);
                cyc_sum += ps.cycles;
                auto append_reg = [&](int ridx) {
                    const auto& reg = mem.regions[size_t(ridx)];
                    snapshot.insert(snapshot.end(), reg.data(), reg.data() + reg.payload_bytes);
                };
                append_reg(r_pt); append_reg(r_ot); append_reg(r_cp); append_reg(r_ci); append_reg(r_tf);
            }
            return snapshot;
        };

        uint64_t c_base = 0, c_new = 0;
        auto snap_base = run_chain(base_txt, "base", c_base);
        auto snap_new  = run_chain(new_txt,  "new",  c_new);
        std::string rsn;
        if (!verify_b1_bit_exact(snap_base, snap_new, rsn)) {
            const size_t nshow = std::min<size_t>(16, (snap_base.size() - 512) / 4);
            std::fprintf(stderr, "  DEBUG B=1 %s diff (%s):\n", tc.name, rsn.c_str());
            for (size_t k = 0; k < nshow; ++k) {
                float fb = 0, fn = 0;
                std::memcpy(&fb, snap_base.data() + 512 + k * 4, 4);
                std::memcpy(&fn, snap_new.data() + 512 + k * 4, 4);
                int32_t ib = 0, in = 0;
                std::memcpy(&ib, snap_base.data() + 512 + 192 * 5 * 4 + k * 4, 4);
                std::memcpy(&in, snap_new.data() + 512 + 192 * 5 * 4 + k * 4, 4);
                if (fb != fn || ib != in)
                    std::fprintf(stderr, "    lane %zu: base=(%.8g, id=%d) new=(%.8g, id=%d)\n", k, fb, ib, fn, in);
            }
            throw std::runtime_error(std::string("Suite 1 B=1 0-ULP regression in ") + tc.name + ": " + rsn);
        }
        const double ratio = double(c_new) / std::max<double>(1.0, double(c_base));
        std::printf("  [B=1 %-18s] 0-ULP BIT-EXACT (5 steps) | base=%6llu cyc, new=%6llu cyc (%.3fx)\n",
                    tc.name, (unsigned long long)c_base, (unsigned long long)c_new, ratio);
        total_base_cyc += c_base;
        total_new_cyc += c_new;
        ++total_checks;
    }
    const double overall_ratio = double(total_new_cyc) / std::max<double>(1.0, double(total_base_cyc));
    std::printf("  B=1 aggregate: base=%llu cyc vs new=%llu cyc (%.4fx, limit <= 1.0100x)\n",
                (unsigned long long)total_base_cyc, (unsigned long long)total_new_cyc, overall_ratio);
    if (overall_ratio > 1.01) {
        throw std::runtime_error("Suite 1 B=1 cycle regression exceeded +1%!");
    }
    std::printf("PASS: Suite 1 (%d/5 B=1 cases 0-ULP bit-exact, %.2f%% cycle delta)\n\n",
                total_checks, (overall_ratio - 1.0) * 100.0);
}

// ============================================================================
// SECTION 5: Suite 2 — Batched Unpacked DP Path (B = 2, 4, 8, 16)
// ============================================================================

void populate_slot_test_case(int b, int step, std::array<float, 192>& logits,
                             std::array<int32_t, 192>& ids, SlotParamCfg& cfg, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0f, 2.2f);
    for (size_t i = 0; i < 192; ++i) {
        logits[i] = nd(rng);
        ids[i] = int32_t((b + 1) * 1000 + int(i) * 5 + step);
    }
    cfg = SlotParamCfg{};
    cfg.seed = 0x9e3779b97f4a7c15ull ^ (uint64_t(b + 1) * 0xbf58476d1ce4e5b9ull);
    cfg.use_seed_rng = true;
    cfg.cut_n = 20.0f;

    switch (b % 16) {
        case 0: // Pure greedy T=0 with exact tie on argmax (smallest token ID must win!)
            cfg.greedy = true; cfg.temperature = 0.0f;
            logits[7] = 12.5f; ids[7] = 700;
            logits[130] = 12.5f; ids[130] = 250; // smaller ID wins tie!
            logits[190] = 12.5f; ids[190] = 900;
            break;
        case 1: // Standard T=1.0 full top-192
            cfg.temperature = 1.0f; cfg.top_k = 0; cfg.top_p = 1.0f;
            break;
        case 2: // T=1.0, top_k=40, top_p=0.90
            cfg.temperature = 1.0f; cfg.top_k = 40; cfg.top_p = 0.90f;
            break;
        case 3: // T=0.7, top_k=50, top_p=0.95
            cfg.temperature = 0.7f; cfg.top_k = 50; cfg.top_p = 0.95f;
            break;
        case 4: // Explicit u5 (use_seed_rng=false)
            cfg.temperature = 1.1f; cfg.top_k = 100; cfg.top_p = 0.85f;
            cfg.use_seed_rng = false;
            cfg.u5 = {0.0f, 0.25f, 0.50f, 0.75f, 0.99999f};
            break;
        case 5: // Identical seed as slot 1 (slot index b must still decorrelate!)
            cfg.temperature = 1.0f; cfg.top_k = 0; cfg.top_p = 1.0f;
            cfg.seed = 0x9e3779b97f4a7c15ull ^ (2ull * 0xbf58476d1ce4e5b9ull);
            break;
        case 6: // Extreme large positive logits (+1e35) + deep negatives (-1e35)
            cfg.temperature = 1.0f; cfg.top_k = 16; cfg.top_p = 0.9f;
            for (size_t i = 0; i < 192; ++i) logits[i] = -1.0e35f;
            logits[3] = 1.0e35f; logits[17] = 1.0e35f; logits[88] = 1.0e35f;
            break;
        case 7: // Deep negative logits (< -1e30, regression test for g2m_max64 -1e30 floor!)
            cfg.temperature = 1.0f; cfg.top_k = 32; cfg.top_p = 0.95f;
            for (size_t i = 0; i < 192; ++i) logits[i] = -1.0e35f;
            logits[5] = -5.0e34f; ids[5] = 4201;
            logits[70] = -5.0e34f; ids[70] = 4202;
            break;
        case 8: // NaN / +Inf / -Inf + invalid token IDs (-1, 0x7fffff) mixed with valid lanes
            cfg.temperature = 0.9f; cfg.top_k = 24; cfg.top_p = 0.9f;
            logits[0] = std::numeric_limits<float>::quiet_NaN();
            logits[1] = std::numeric_limits<float>::infinity();
            logits[2] = -std::numeric_limits<float>::infinity();
            ids[3] = -1;
            ids[4] = 0x7fffff;
            logits[65] = std::numeric_limits<float>::quiet_NaN();
            logits[140] = std::numeric_limits<float>::infinity();
            break;
        case 9: // Greedy triggered by inv_temp == 0 even with greedy_flag=0
            cfg.greedy = false; cfg.temperature = 0.0f;
            break;
        case 10: // Very small top_k=1 (must behave like greedy with q(argmax)=1)
            cfg.temperature = 1.2f; cfg.top_k = 1; cfg.top_p = 1.0f;
            break;
        case 11: // Very tight top_p=0.10 (nucleus truncates to few tokens)
            cfg.temperature = 0.8f; cfg.top_k = 192; cfg.top_p = 0.10f;
            logits[10] = 6.0f; logits[20] = 5.5f; logits[30] = 5.0f;
            break;
        case 12: // ALL-INVALID lanes (all NaN / id=-1 -> must output prob=0, id=-1, tok=0, 0 NaN!)
            cfg.temperature = 1.0f; cfg.top_k = 40; cfg.top_p = 0.9f;
            for (size_t i = 0; i < 192; ++i) {
                logits[i] = (i % 2 == 0) ? std::numeric_limits<float>::quiet_NaN() : 1.0f;
                ids[i] = (i % 2 == 0) ? int32_t(i) : -1;
            }
            break;
        case 13: // Hot temperature T=2.5 across all 192 lanes
            cfg.temperature = 2.5f; cfg.top_k = 192; cfg.top_p = 0.98f;
            break;
        case 14: // Cold temperature T=0.15 with large cut_n
            cfg.temperature = 0.15f; cfg.top_k = 64; cfg.top_p = 0.95f;
            break;
        case 15: // Mix of greedy=true + NaN in lane 0
            cfg.greedy = true; cfg.temperature = 1.0f;
            logits[0] = std::numeric_limits<float>::quiet_NaN();
            logits[191] = 25.0f; ids[191] = 129279;
            break;
    }
}

void run_suite2_dp_batch(const TpcSimApi& api, const std::vector<uint8_t>& new_txt) {
    std::printf("=== Suite 2: Parallel Batched DP Path (B = 2, 4, 8, 16) ===\n");
    const std::array<int, 4> batch_sizes = {2, 4, 8, 16};
    double global_max_err = 0.0;
    int total_slot_steps = 0;

    for (int B : batch_sizes) {
        // Test BOTH multi-TPC (1 slot per core, matching real Gaudi2) AND 2-TPC (tests multi-slot loop!)
        const std::vector<uint32_t> tpc_configs = (B >= 4) ? std::vector<uint32_t>{uint32_t(B), 2u}
                                                           : std::vector<uint32_t>{uint32_t(B)};
        for (uint32_t tpcs : tpc_configs) {
            SimMemory mem;
            const auto sp_pv = make_t3(DType::F32, 64, 24, uint32_t(B));
            const auto sp_pi = make_t3(DType::I32, 64, 24, uint32_t(B));
            const auto sp_pm = make_t2(DType::F32, 64, uint32_t(B));
            const auto sp_pt = make_t1(DType::I32, uint32_t(B));
            const auto sp_ot = make_t1(DType::I32, uint32_t(5 * B));
            const auto sp_cp = make_t3(DType::F32, 192, 5, uint32_t(B));
            const auto sp_ci = make_t3(DType::I32, 192, 5, uint32_t(B));
            const auto sp_tf = make_t3(DType::I32, 64, 24, 1);

            int r_pv = mem.add_tensor(sp_pv, false);
            int r_pi = mem.add_tensor(sp_pi, false);
            int r_pm = mem.add_tensor(sp_pm, false);
            int r_pt = mem.add_tensor(sp_pt, true, 0xCC);
            int r_ot = mem.add_tensor(sp_ot, true, 0xCC);
            // Pre-poison cand_prob and cand_id to prove tail clearing!
            int r_cp = mem.add_tensor(sp_cp, true, 0x3F);
            int r_ci = mem.add_tensor(sp_ci, true, 0x3F);
            int r_tf = mem.add_tensor(sp_tf, false, 0x00); // read-only in mode=1: any write triggers violation!

            std::mt19937 rng(uint32_t(50000 + B * 100 + int(tpcs)));
            SimPerfStats ps_last{};
            for (int step = 0; step < 5; ++step) {
                std::vector<std::array<float, 192>> all_logits{size_t(B)};
                std::vector<std::array<int32_t, 192>> all_ids{size_t(B)};
                std::vector<SlotParamCfg> cfgs{size_t(B)};

                float* pv = mem.regions[size_t(r_pv)].ptr<float>();
                int32_t* pi = mem.regions[size_t(r_pi)].ptr<int32_t>();
                float* pm = mem.regions[size_t(r_pm)].ptr<float>();
                std::fill(pv, pv + 64 * 24 * B, -1.0e20f);
                std::fill(pi, pi + 64 * 24 * B, -1);

                for (int b = 0; b < B; ++b) {
                    populate_slot_test_case(b, step, all_logits[size_t(b)], all_ids[size_t(b)], cfgs[size_t(b)], rng);
                    for (int part = 0; part < 24; ++part) {
                        for (int lane = 0; lane < 8; ++lane) {
                            const size_t k = size_t(part * 8 + lane);
                            const size_t off = size_t(b) * 24u * 64u + size_t(part) * 64u + size_t(lane);
                            pv[off] = all_logits[size_t(b)][k];
                            pi[off] = all_ids[size_t(b)][k];
                        }
                    }
                    write_slot_params_row(pm + size_t(b) * 64u, cfgs[size_t(b)]);
                }

                run_tpc_kernel_sim(api, new_txt, "dp_B" + std::to_string(B) + "_tpc" + std::to_string(tpcs) + "_s" + std::to_string(step),
                                   mem,
                                   {{r_pv, sp_pv}, {r_pi, sp_pi}, {r_pm, sp_pm}, {r_pt, sp_pt},
                                    {r_ot, sp_ot}, {r_cp, sp_cp}, {r_ci, sp_ci}, {r_tf, sp_tf}},
                                   {pack_step_idx(step, kModeBatchLin, false)},
                                   {uint32_t(B), 1, 1, 1, 1}, 0, tpcs, &ps_last);

                const int32_t* pt = mem.regions[size_t(r_pt)].ptr<int32_t>();
                const int32_t* ot = mem.regions[size_t(r_ot)].ptr<int32_t>();
                const float* cp = mem.regions[size_t(r_cp)].ptr<float>();
                const int32_t* ci = mem.regions[size_t(r_ci)].ptr<int32_t>();

                for (int b = 0; b < B; ++b) {
                    const RefSlotOut ref = fp64_ref_slot(all_logits[size_t(b)], all_ids[size_t(b)], cfgs[size_t(b)], b, step);
                    const size_t base_off = (size_t(b) * 5u + size_t(step)) * 192u;
                    auto vr = verify_slot_output(cp + base_off, ci + base_off, pt[b], ot[b * 5 + step], ref);
                    if (!vr.ok) {
                        throw std::runtime_error("Suite 2 FAIL (B=" + std::to_string(B) + " tpcs=" + std::to_string(tpcs) +
                                                 " step=" + std::to_string(step) + " b=" + std::to_string(b) + "): " + vr.reason);
                    }
                    global_max_err = std::max(global_max_err, vr.max_abs_err);
                    ++total_slot_steps;
                }
            }
            std::printf("  [DP B=%2d, tpcs=%2u] 5 steps x %2d slots PASS | max_cyc=%llu | max_abs_err=%.2e\n",
                        B, tpcs, B, (unsigned long long)ps_last.max_cycles, global_max_err);
        }
    }
    std::printf("PASS: Suite 2 (%d slot-steps verified vs FP64 oracle, global max_abs_err=%.2e)\n\n",
                total_slot_steps, global_max_err);
}

// ============================================================================
// SECTION 6: Suite 3 — Full TP4 Two-Stage Pipeline (mode=2 -> AG -> mode=1|packed_tp4)
// ============================================================================

void run_suite3_tp4_pipeline(const TpcSimApi& api, const std::vector<uint8_t>& new_txt) {
    std::printf("=== Suite 3: Full TP4 Two-Stage Pipeline (B = 2, 4, 8, 16) ===\n");
    const std::array<int, 4> batch_sizes = {2, 4, 8, 16};
    double global_max_err = 0.0;
    int total_slot_steps = 0;

    for (int B : batch_sizes) {
        SimMemory mem;
        const auto sp_pv_r = make_t3(DType::F32, 64, 24, uint32_t(B));
        const auto sp_pi_r = make_t3(DType::I32, 64, 24, uint32_t(B));
        const auto sp_ag_p = make_t2(DType::I32, 64, uint32_t(3 * B));
        const auto sp_ag_r = make_t3(DType::F32, 64, uint32_t(3 * B), 4u);
        const auto sp_pm   = make_t2(DType::F32, 64, uint32_t(B));
        const auto sp_pt   = make_t1(DType::I32, uint32_t(B));
        const auto sp_ot   = make_t1(DType::I32, uint32_t(5 * B));
        const auto sp_cp   = make_t3(DType::F32, 192, 5, uint32_t(B));
        const auto sp_ci   = make_t3(DType::I32, 192, 5, uint32_t(B));
        const auto sp_ro   = make_t1(DType::I32, 64);

        int r_pv_r = mem.add_tensor(sp_pv_r, false);
        int r_pi_r = mem.add_tensor(sp_pi_r, false);
        int r_ag_p = mem.add_tensor(sp_ag_p, true, 0x55);
        int r_ag_r = mem.add_tensor(sp_ag_r, false);
        int r_pm   = mem.add_tensor(sp_pm, false);
        int r_pt   = mem.add_tensor(sp_pt, true, 0xCC);
        int r_ot   = mem.add_tensor(sp_ot, true, 0xCC);
        int r_cp   = mem.add_tensor(sp_cp, true, 0x3F);
        int r_ci   = mem.add_tensor(sp_ci, true, 0x3F);
        int r_ro   = mem.add_tensor(sp_ro, false, 0x00);

        std::mt19937 rng(uint32_t(80000 + B * 17));
        std::normal_distribution<float> nd(0.0f, 2.0f);
        SimPerfStats ps_pack{}, ps_samp{};

        for (int step = 0; step < 5; ++step) {
            // Prepare per-slot global 192-candidate expected union (4 ranks x Top-48 each)
            std::vector<std::array<float, 192>> merged_logits{size_t(B)};
            std::vector<std::array<int32_t, 192>> merged_ids{size_t(B)};
            std::vector<SlotParamCfg> cfgs{size_t(B)};
            float* pm = mem.regions[size_t(r_pm)].ptr<float>();
            for (int b = 0; b < B; ++b) {
                std::array<float, 192> dummy_l{}; std::array<int32_t, 192> dummy_i{};
                populate_slot_test_case(b, step, dummy_l, dummy_i, cfgs[size_t(b)], rng);
                write_slot_params_row(pm + size_t(b) * 64u, cfgs[size_t(b)]);
            }

            // Stage A: Run mode=2 (TP4 rank Top-48 packer) independently on each of 4 ranks
            uint8_t* ag_recv_bytes = mem.regions[size_t(r_ag_r)].data();
            for (int rank = 0; rank < 4; ++rank) {
                float* pv = mem.regions[size_t(r_pv_r)].ptr<float>();
                int32_t* pi = mem.regions[size_t(r_pi_r)].ptr<int32_t>();
                std::fill(pv, pv + 64 * 24 * B, -1.0e20f);
                std::fill(pi, pi + 64 * 24 * B, -1);

                for (int b = 0; b < B; ++b) {
                    struct Pair { float v; int32_t id; };
                    std::vector<Pair> rank_cands;
                    rank_cands.reserve(192);
                    for (int part = 0; part < 24; ++part) {
                        for (int lane = 0; lane < 8; ++lane) {
                            const size_t off = size_t(b) * 24u * 64u + size_t(part) * 64u + size_t(lane);
                            int32_t tid = rank * 32320 + part * 64 + lane * 3 + step + 1;
                            float val = nd(rng);
                            if ((b % 16) == 12) {
                                // All-invalid slot across all 4 ranks!
                                val = std::numeric_limits<float>::quiet_NaN();
                                tid = -1;
                            } else if ((b % 16) == 8 && part == 0 && lane < 3) {
                                val = (lane == 0) ? std::numeric_limits<float>::quiet_NaN()
                                                  : std::numeric_limits<float>::infinity();
                            } else if ((b % 16) == 0 && part == 0 && lane == 0) {
                                // Exact cross-rank tie on argmax -> rank 0 has smallest token ID!
                                val = 15.0f;
                            }
                            pv[off] = val;
                            pi[off] = tid;
                            if (std::isfinite(val) && tid >= 0 && tid < 0x7fffff) {
                                rank_cands.push_back({val, tid});
                            }
                        }
                    }
                    std::sort(rank_cands.begin(), rank_cands.end(), [](const Pair& a, const Pair& b2) {
                        return (a.v != b2.v) ? (a.v > b2.v) : (a.id < b2.id);
                    });
                    // Record expected 48 outputs of this rank into merged_logits/ids in exact kernel layout:
                    // chunk ch in 0..2 -> merged index ch*64 + rank*16 + l
                    for (int ch = 0; ch < 3; ++ch) {
                        for (int l = 0; l < 16; ++l) {
                            const size_t rk_i = size_t(ch * 16 + l);
                            const size_t m_i = size_t(ch * 64 + rank * 16 + l);
                            if (rk_i < rank_cands.size()) {
                                merged_logits[size_t(b)][m_i] = rank_cands[rk_i].v;
                                merged_ids[size_t(b)][m_i] = rank_cands[rk_i].id;
                            } else {
                                merged_logits[size_t(b)][m_i] = -std::numeric_limits<float>::infinity();
                                merged_ids[size_t(b)][m_i] = -1;
                            }
                        }
                    }
                }

                run_tpc_kernel_sim(api, new_txt, "tp4_pack_B" + std::to_string(B) + "_r" + std::to_string(rank),
                                   mem,
                                   {{r_pv_r, sp_pv_r}, {r_pi_r, sp_pi_r}, {r_ro, sp_ro}, {r_ro, sp_ro},
                                    {r_ag_p, sp_ag_p}, {r_ro, sp_ro}, {r_ro, sp_ro}, {r_ro, sp_ro}},
                                   {pack_step_idx(step, kModeTp4Pack, false)},
                                   {uint32_t(B), 1, 1, 1, 1}, 0, uint32_t(B), &ps_pack);

                // Simulated AllGather copy into rank slice of ag_recv[64, 3*B, 4]
                const size_t rank_bytes = size_t(3 * B) * 64u * sizeof(int32_t);
                std::memcpy(ag_recv_bytes + size_t(rank) * rank_bytes,
                            mem.regions[size_t(r_ag_p)].data(), rank_bytes);
            }

            // Stage B: Run mode=1 | packed_tp4 on AllGathered [64, 3*B, 4]
            run_tpc_kernel_sim(api, new_txt, "tp4_samp_B" + std::to_string(B) + "_s" + std::to_string(step),
                               mem,
                               {{r_ag_r, sp_ag_r}, {r_ro, sp_ro}, {r_pm, sp_pm}, {r_pt, sp_pt},
                                {r_ot, sp_ot}, {r_cp, sp_cp}, {r_ci, sp_ci}, {r_ro, sp_ro}},
                               {pack_step_idx(step, kModeBatchLin, true)},
                               {uint32_t(B), 1, 1, 1, 1}, 0, uint32_t(B), &ps_samp);

            const int32_t* pt = mem.regions[size_t(r_pt)].ptr<int32_t>();
            const int32_t* ot = mem.regions[size_t(r_ot)].ptr<int32_t>();
            const float* cp = mem.regions[size_t(r_cp)].ptr<float>();
            const int32_t* ci = mem.regions[size_t(r_ci)].ptr<int32_t>();
            for (int b = 0; b < B; ++b) {
                const RefSlotOut ref = fp64_ref_slot(merged_logits[size_t(b)], merged_ids[size_t(b)], cfgs[size_t(b)], b, step);
                const size_t base_off = (size_t(b) * 5u + size_t(step)) * 192u;
                auto vr = verify_slot_output(cp + base_off, ci + base_off, pt[b], ot[b * 5 + step], ref);
                if (!vr.ok) {
                    throw std::runtime_error("Suite 3 TP4 FAIL (B=" + std::to_string(B) +
                                             " step=" + std::to_string(step) + " b=" + std::to_string(b) + "): " + vr.reason);
                }
                global_max_err = std::max(global_max_err, vr.max_abs_err);
                ++total_slot_steps;
            }
        }
        std::printf("  [TP4 B=%2d] 5 steps x %2d slots PASS | pack_cyc=%llu, samp_cyc=%llu | max_abs_err=%.2e\n",
                    B, B, (unsigned long long)ps_pack.max_cycles, (unsigned long long)ps_samp.max_cycles, global_max_err);
    }
    std::printf("PASS: Suite 3 (%d TP4 slot-steps verified vs 4-rank global FP64 oracle, max_abs_err=%.2e)\n\n",
                total_slot_steps, global_max_err);
}

// ============================================================================
// SECTION 7: Suite 4 — Leviathan Eq.11 Acceptance Leap & Unbiased Marginal Gate
// ============================================================================

void run_suite4_leviathan_mc(const TpcSimApi& api, const std::vector<uint8_t>& new_txt) {
    std::printf("=== Suite 4: Leviathan Eq.11 Acceptance Leap & Unbiased Distribution Gate ===\n");
    // Construct realistic T=1.0 target logits p (top-1 mass ~ 0.44, 64 active tokens)
    // and correlated DSpark draft logits q_logits (slight perturbation -> theoretical sum min(p,q) ~ 0.84).
    constexpr int V = 64;
    std::array<float, 192> q_logits{};
    std::array<int32_t, 192> q_ids{};
    q_logits.fill(-1.0e20f);
    q_ids.fill(-1);

    std::vector<double> target_logits(V);
    std::mt19937 gen(77777u);
    std::normal_distribution<double> noise(0.0, 0.32);

    // Logit profile with p_1 ~= 0.44, rich tail across 64 tokens
    target_logits[0] = 3.35;
    target_logits[1] = 2.45;
    target_logits[2] = 1.95;
    target_logits[3] = 1.55;
    target_logits[4] = 1.25;
    target_logits[5] = 1.00;
    for (int i = 6; i < V; ++i) {
        target_logits[size_t(i)] = 0.85 - 0.14 * double(i - 6);
    }
    for (int i = 0; i < V; ++i) {
        q_logits[size_t(i)] = float(target_logits[size_t(i)] + noise(gen));
        q_ids[size_t(i)] = int32_t(1000 + i);
    }

    // Build exact filtered target distribution p (T=1.0, top_p=1.0)
    double p_mx = *std::max_element(target_logits.begin(), target_logits.end());
    std::vector<std::pair<float, int32_t>> p_probs;
    double p_sum = 0.0;
    for (int i = 0; i < V; ++i) {
        const float w = float(std::exp(target_logits[size_t(i)] - p_mx));
        p_probs.emplace_back(w, int32_t(1000 + i));
        p_sum += double(w);
    }
    std::sort(p_probs.begin(), p_probs.end(), [](const auto& a, const auto& b) {
        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
    });
    std::vector<double> p_norm(V, 0.0);
    for (const auto& pr : p_probs) p_norm[size_t(pr.second - 1000)] = double(pr.first) / p_sum;
    const double p1_greedy = p_norm[0];

    // Step 4A: Run REAL Gen4 TPC kernel across B=16 slots x 64 seed rounds = 1,024 direct hardware-sim draws!
    // Every slot sees the EXACT same q_logits with identical seed -> proves slot_b decorrelation + real q_dist!
    constexpr int B = 16;
    constexpr int kHwRounds = 64;
    SimMemory mem;
    const auto sp_pv = make_t3(DType::F32, 64, 24, B);
    const auto sp_pi = make_t3(DType::I32, 64, 24, B);
    const auto sp_pm = make_t2(DType::F32, 64, B);
    const auto sp_pt = make_t1(DType::I32, B);
    const auto sp_ot = make_t1(DType::I32, 5 * B);
    const auto sp_cp = make_t3(DType::F32, 192, 5, B);
    const auto sp_ci = make_t3(DType::I32, 192, 5, B);
    const auto sp_ro = make_t1(DType::I32, 64);

    int r_pv = mem.add_tensor(sp_pv, false);
    int r_pi = mem.add_tensor(sp_pi, false);
    int r_pm = mem.add_tensor(sp_pm, false);
    int r_pt = mem.add_tensor(sp_pt, true, 0);
    int r_ot = mem.add_tensor(sp_ot, true, 0);
    int r_cp = mem.add_tensor(sp_cp, true, 0);
    int r_ci = mem.add_tensor(sp_ci, true, 0);
    int r_ro = mem.add_tensor(sp_ro, false, 0);

    float* pv = mem.regions[size_t(r_pv)].ptr<float>();
    int32_t* pi = mem.regions[size_t(r_pi)].ptr<int32_t>();
    std::fill(pv, pv + 64 * 24 * B, -1.0e20f);
    std::fill(pi, pi + 64 * 24 * B, -1);
    for (int b = 0; b < B; ++b) {
        for (int part = 0; part < 24; ++part) {
            for (int lane = 0; lane < 8; ++lane) {
                const size_t k = size_t(part * 8 + lane);
                const size_t off = size_t(b) * 24u * 64u + size_t(part) * 64u + size_t(lane);
                pv[off] = q_logits[k];
                pi[off] = q_ids[k];
            }
        }
    }

    g2m::DraftSparseDist hw_q_dist;
    int32_t greedy_tok = -1;
    std::vector<int32_t> slot0_draws, slot1_draws;
    std::mt19937_64 hw_verify_rng(2026122901ull);
    int hw_accepts = 0;
    std::vector<int> hw_counts(V, 0);

    for (int rd = 0; rd < kHwRounds; ++rd) {
        float* pm = mem.regions[size_t(r_pm)].ptr<float>();
        for (int b = 0; b < B; ++b) {
            SlotParamCfg cfg;
            cfg.temperature = 1.0f; cfg.top_k = 0; cfg.top_p = 1.0f;
            cfg.use_seed_rng = true;
            // Deliberately pass the SAME base seed to ALL 16 slots each round to prove slot_b decorrelation!
            cfg.seed = 0xdeadbeef00000000ull + uint64_t(rd);
            write_slot_params_row(pm + size_t(b) * 64u, cfg);
        }
        run_tpc_kernel_sim(api, new_txt, "mc_hw_rd" + std::to_string(rd), mem,
                           {{r_pv, sp_pv}, {r_pi, sp_pi}, {r_pm, sp_pm}, {r_pt, sp_pt},
                            {r_ot, sp_ot}, {r_cp, sp_cp}, {r_ci, sp_ci}, {r_ro, sp_ro}},
                           {pack_step_idx(0, kModeBatchLin, false)},
                           {uint32_t(B), 1, 1, 1, 1}, 0, uint32_t(B), nullptr);

        const int32_t* ot = mem.regions[size_t(r_ot)].ptr<int32_t>();
        const float* cp = mem.regions[size_t(r_cp)].ptr<float>();
        const int32_t* ci = mem.regions[size_t(r_ci)].ptr<int32_t>();

        if (rd == 0) {
            // Capture REAL hardware-emitted q_dist from slot 0 (verify all 16 slots match bit-exact!)
            std::vector<std::pair<float, int32_t>> raw_q;
            double qsum = 0.0;
            for (int i = 0; i < 192; ++i) {
                if (ci[i] >= 0 && cp[i] > 0.0f) {
                    raw_q.emplace_back(cp[i], ci[i]);
                    qsum += double(cp[i]);
                }
            }
            if (std::abs(qsum - 1.0) > 1e-5)
                throw std::runtime_error("Suite 4: kernel q_dist unnormalized: sum=" + std::to_string(qsum));
            greedy_tok = ci[0];
            hw_q_dist.build_from_filtered(raw_q, qsum, raw_q.size());
            // Confirm all 16 slots produced identical q_dist for identical logits
            for (int b = 1; b < B; ++b) {
                const float* cpb = cp + size_t(b) * 5u * 192u;
                const int32_t* cib = ci + size_t(b) * 5u * 192u;
                for (int i = 0; i < 192; ++i) {
                    if (cpb[i] != cp[i] || cib[i] != ci[i])
                        throw std::runtime_error("Suite 4: q_dist inconsistency across identical slots");
                }
            }
        }
        slot0_draws.push_back(ot[0 * 5 + 0]);
        slot1_draws.push_back(ot[1 * 5 + 0]);

        for (int b = 0; b < B; ++b) {
            const int32_t dk = ot[b * 5 + 0];
            int32_t out_tok = -1;
            if (g2m::leviathan_verify_step(p_probs, p_sum, p_probs.size(), dk, &hw_q_dist, hw_verify_rng, out_tok)) {
                ++hw_accepts;
            }
            if (out_tok < 1000 || out_tok >= 1000 + V)
                throw std::runtime_error("Suite 4: out-of-range verified token");
            ++hw_counts[size_t(out_tok - 1000)];
        }
    }

    // Verify slot 0 and slot 1 drew independently despite identical logits & identical base seed!
    {
        std::string rsn;
        // Expected same-token coincidence rate = sum_x q(x)^2 ~= 0.25; require < 0.45 (shared RNG would be 1.00!)
        if (!verify_rng_slot_independence(slot0_draws, slot1_draws, 0.45, rsn))
            throw std::runtime_error("Suite 4 FAIL: " + rsn);
    }

    // Theoretical Leviathan Eq.11 acceptance rate: sum_x min(p(x), q(x))
    double theory_accept = 0.0;
    for (int i = 0; i < V; ++i) {
        theory_accept += std::min(p_norm[size_t(i)], hw_q_dist.prob(1000 + i));
    }
    const double hw_emp_accept = double(hw_accepts) / double(B * kHwRounds);
    double hw_tvd = 0.0;
    for (int i = 0; i < V; ++i) {
        hw_tvd += 0.5 * std::abs(double(hw_counts[size_t(i)]) / double(B * kHwRounds) - p_norm[size_t(i)]);
    }

    // Step 4B: 20,000 Monte Carlo Leviathan Eq.11 trials comparing Greedy (q_dist=nullptr) vs
    // REAL kernel-emitted hw_q_dist sampled with exact kernel Murmur3 PRNG!
    constexpr int kTrials = 20000;
    std::mt19937_64 vrng_stoch(2026122902ull);
    std::mt19937_64 vrng_greedy(2026122903ull);
    int stoch_accepts = 0, greedy_accepts = 0;
    std::vector<int> stoch_counts(V, 0);

    // Build exact CDF from kernel-emitted hw_q_dist
    std::vector<double> q_cdf(hw_q_dist.entries.size(), 0.0);
    double acc_c = 0.0;
    for (size_t i = 0; i < hw_q_dist.entries.size(); ++i) {
        acc_c += double(hw_q_dist.entries[i].second);
        q_cdf[i] = acc_c;
    }

    for (int t = 0; t < kTrials; ++t) {
        const float u = host_slot_rng_u01(uint32_t(t * 2654435761u), 0x517cc1b7u, uint32_t(t & 15), uint32_t((t >> 4) % 5));
        const double target = double(u) * acc_c;
        size_t idx = size_t(std::lower_bound(q_cdf.begin(), q_cdf.end(), target) - q_cdf.begin());
        if (idx >= hw_q_dist.entries.size()) idx = hw_q_dist.entries.size() - 1u;
        const int32_t dk = hw_q_dist.entries[idx].first;

        int32_t out_s = -1, out_g = -1;
        if (g2m::leviathan_verify_step(p_probs, p_sum, p_probs.size(), dk, &hw_q_dist, vrng_stoch, out_s)) {
            ++stoch_accepts;
        }
        if (g2m::leviathan_verify_step(p_probs, p_sum, p_probs.size(), greedy_tok, nullptr, vrng_greedy, out_g)) {
            ++greedy_accepts;
        }
        ++stoch_counts[size_t(out_s - 1000)];
    }

    const double emp_greedy_acc = double(greedy_accepts) / double(kTrials);
    const double emp_stoch_acc  = double(stoch_accepts) / double(kTrials);
    double tvd = 0.0;
    double chi2 = 0.0;
    int chi2_bins = 0;
    double tail_exp = 0.0, tail_obs = 0.0;
    for (int i = 0; i < V; ++i) {
        const double emp_p = double(stoch_counts[size_t(i)]) / double(kTrials);
        tvd += 0.5 * std::abs(emp_p - p_norm[size_t(i)]);
        const double exp_cnt = double(kTrials) * p_norm[size_t(i)];
        if (exp_cnt >= 10.0) {
            const double diff = double(stoch_counts[size_t(i)]) - exp_cnt;
            chi2 += (diff * diff) / exp_cnt;
            ++chi2_bins;
        } else {
            tail_exp += exp_cnt;
            tail_obs += double(stoch_counts[size_t(i)]);
        }
    }
    if (tail_exp >= 5.0) {
        const double diff = tail_obs - tail_exp;
        chi2 += (diff * diff) / tail_exp;
        ++chi2_bins;
    }
    const int df = std::max(1, chi2_bins - 1);
    const double chi2_per_df = chi2 / double(df);
    // Wilson-Hilferty normal approximation for chi2 z-score (p > 0.01 corresponds to z < 2.326)
    const double wh_z = (std::cbrt(chi2 / double(df)) - (1.0 - 2.0 / (9.0 * double(df)))) /
                        std::sqrt(2.0 / (9.0 * double(df)));

    std::printf("  Target top-1 p_1         = %.4f | Greedy MC accept  = %.4f\n", p1_greedy, emp_greedy_acc);
    std::printf("  Theory sum min(p, q)     = %.4f | Stoch  MC accept  = %.4f (delta = %+.4f)\n",
                theory_accept, emp_stoch_acc, emp_stoch_acc - emp_greedy_acc);
    std::printf("  Direct Gen4 HW 1024-draw = %.4f (TVD = %.4f, 16-slot independent)\n", hw_emp_accept, hw_tvd);
    std::printf("  Unbiasedness (20k MC):   TVD = %.4f (< 0.015), chi2 = %.2f (df=%d, chi2/df=%.3f, z=%.2f < 2.58)\n",
                tvd, chi2, df, chi2_per_df, wh_z);

    if (std::abs(emp_stoch_acc - theory_accept) > 0.015)
        throw std::runtime_error("Suite 4 FAIL: stochastic acceptance deviates from theory sum min(p,q)");
    if (emp_stoch_acc - emp_greedy_acc < 0.25)
        throw std::runtime_error("Suite 4 FAIL: stochastic acceptance did not leap over greedy");
    if (std::abs(hw_emp_accept - theory_accept) > 0.05)
        throw std::runtime_error("Suite 4 FAIL: direct Gen4 HW 1024-draw acceptance deviates from theory");
    if (tvd >= 0.015)
        throw std::runtime_error("Suite 4 FAIL: TVD exceeded 0.015 unbiasedness gate");
    if (wh_z >= 2.58) // p < 0.005
        throw std::runtime_error("Suite 4 FAIL: chi-square unbiasedness gate rejected target distribution");
    std::printf("PASS: Suite 4 (Leviathan Eq.11 acceptance %.1f%% -> %.1f%%, strictly unbiased target p)\n\n",
                emp_greedy_acc * 100.0, emp_stoch_acc * 100.0);
}

// ============================================================================
// SECTION 8: Suite 5 — Engine Control-Plane Pure-Function SSOT Truth Table
// ============================================================================

void run_suite5_engine_ssot() {
    std::printf("=== Suite 5: Engine Control-Plane Pure-Function SSOT Truth Table ===\n");
    int checks = 0;

    // 1. Exhaustive scratch validator & 256B alignment across B_plan in [1..16], max_slots in {1,4,8,16,32,64}, DP & TP4
    for (int B = 1; B <= 16; ++B) {
        for (int ms : {1, 4, 8, 16, 32, 64}) {
            for (bool tp4 : {false, true}) {
                const char* rsn = nullptr;
                const bool ok = g2m::dsv41_validate_batch_stoch_scratch(
                    B, ms, tp4, /*dfly2=*/false, 0x100000ull, tp4 ? 0x200000ull : 0ull,
                    tp4 ? 0x300000ull : 0ull, 0x400000ull, &rsn);
                if (!ok) {
                    throw std::runtime_error(std::string("Suite 5 FAIL: valid config rejected: ") +
                                             (rsn ? rsn : "null"));
                }
                const auto sl = g2m::dsv41_batch_stoch_scratch_slice(0x100000ull, B);
                if (sl.params_addr != 0x100000ull ||
                    sl.cand_prob_addr != 0x101000ull ||
                    sl.cand_id_addr != 0x101000ull + uint64_t(B) * 3840ull ||
                    sl.total_bytes > 294912ull ||
                    ((sl.params_addr | sl.cand_prob_addr | sl.cand_id_addr) & 255ull) != 0ull) {
                    throw std::runtime_error("Suite 5 FAIL: scratch slice layout/alignment invariant violated");
                }
                ++checks;
            }
        }
    }

    // 2. Exhaustive Fail-Closed rejection matrix
    struct BadCase { int B; int ms; bool tp4; bool dfly2; uint64_t cid; uint64_t agp; uint64_t agr; uint64_t kern; };
    const std::vector<BadCase> bads = {
        {0,  16, true,  false, 0x10000, 0x20000, 0x30000, 1},
        {17, 16, true,  false, 0x10000, 0x20000, 0x30000, 1},
        {16,  0, true,  false, 0x10000, 0x20000, 0x30000, 1},
        {16, 16, true,  true,  0x10000, 0x20000, 0x30000, 1},
        {16, 16, false, false, 0,       0,       0,       1},
        {16, 16, false, false, 0x10000, 0,       0,       0},
        {16, 16, false, false, 0x10040, 0,       0,       1},
        {16, 16, true,  false, 0x10000, 0,       0x30000, 1},
        {16, 16, true,  false, 0x10000, 0x20000, 0,       1},
    };
    for (size_t i = 0; i < bads.size(); ++i) {
        const auto& c = bads[i];
        const char* rsn = nullptr;
        if (g2m::dsv41_validate_batch_stoch_scratch(c.B, c.ms, c.tp4, c.dfly2, c.cid, c.agp, c.agr, c.kern, &rsn)) {
            throw std::runtime_error("Suite 5 FAIL: bad case #" + std::to_string(i) + " was not rejected!");
        }
        if (!rsn || !*rsn) throw std::runtime_error("Suite 5 FAIL: rejected without reason string");
        ++checks;
    }

    // 3. step_idx bitfield SSOT matches kernel ABI
    for (int step = 0; step < 5; ++step) {
        if (g2m::dsv41_pack_markov_sample_step(step, g2m::kDsv41MarkovSampleModeLegacyC1, false) != uint32_t(step))
            throw std::runtime_error("Suite 5 FAIL: legacy C1 step_idx drift");
        if (g2m::dsv41_pack_markov_sample_step(step, g2m::kDsv41MarkovSampleModeBatchLin, false) != (uint32_t(step) | 0x100u))
            throw std::runtime_error("Suite 5 FAIL: mode 1 step_idx mismatch");
        if (g2m::dsv41_pack_markov_sample_step(step, g2m::kDsv41MarkovSampleModeBatchLin, true) != (uint32_t(step) | 0x500u))
            throw std::runtime_error("Suite 5 FAIL: mode 1 packed_tp4 step_idx mismatch");
        if (g2m::dsv41_pack_markov_sample_step(step, g2m::kDsv41MarkovSampleModeTp4Pack, false) != (uint32_t(step) | 0x200u))
            throw std::runtime_error("Suite 5 FAIL: mode 2 step_idx mismatch");
        ++checks;
    }

    // 4. Dsv41BatchStochDraftConfig, param packer, q_dist byte unpacker (renorm + dedup + empty), and slot_q_dists
    {
        g2m::Dsv41BatchStochSlotParams slots[4]{};
        slots[0].temperature = 0.0f;                                          // greedy
        slots[1].temperature = 1.0f; slots[1].greedy = true;                  // forced greedy
        slots[2].temperature = std::numeric_limits<float>::quiet_NaN();       // NaN -> greedy
        slots[3].temperature = 0.8f; slots[3].top_k = 40; slots[3].top_p = 0.9f; slots[3].seed = 0x1122334455667788ull;

        g2m::Dsv41BatchStochDraftConfig cfg_greedy{slots, 3};
        if (cfg_greedy.any_stochastic(3)) throw std::runtime_error("Suite 5 FAIL: all-greedy detected as stochastic");
        g2m::Dsv41BatchStochDraftConfig cfg_mixed{slots, 4};
        if (!cfg_mixed.any_stochastic(4) || cfg_mixed.slot_is_stochastic(0) ||
            cfg_mixed.slot_is_stochastic(1) || cfg_mixed.slot_is_stochastic(2) ||
            !cfg_mixed.slot_is_stochastic(3)) {
            throw std::runtime_error("Suite 5 FAIL: mixed batch slot_is_stochastic mismatch");
        }

        float row[64];
        g2m::dsv41_pack_batch_stoch_params_row(row, slots[3]);
        uint32_t fl = 0, slo = 0, shi = 0; int32_t tk = 0;
        std::memcpy(&tk, &row[1], 4);
        std::memcpy(&fl, &row[9], 4);
        std::memcpy(&slo, &row[10], 4);
        std::memcpy(&shi, &row[11], 4);
        if (std::abs(row[0] - 1.25f) > 1e-6f || tk != 40 || std::abs(row[2] - 0.9f) > 1e-6f ||
            fl != g2m::kDsv41BatchStochFlagUseSeedRng || slo != 0x55667788u || shi != 0x11223344u) {
            throw std::runtime_error("Suite 5 FAIL: dsv41_pack_batch_stoch_params_row mismatch");
        }

        // Test strict-aliasing-safe byte unpacker: out-of-order IDs + duplicate ID merge + renorm + sentinel stop
        float raw_p[192]{}; int32_t raw_i[192]; std::fill(raw_i, raw_i + 192, -1);
        raw_p[0] = 0.50f; raw_i[0] = 300;
        raw_p[1] = 0.25f; raw_i[1] = 100;
        raw_p[2] = 0.15f; raw_i[2] = 300; // duplicate ID -> must merge with 300!
        raw_p[3] = 0.0f;  raw_i[3] = -1;
        raw_p[4] = 0.99f; raw_i[4] = 999; // past sentinel -> MUST be ignored!
        g2m::DraftSparseDist d;
        g2m::dsv41_unpack_markov_top192_q_dist_bytes(
            reinterpret_cast<const uint8_t*>(raw_p), reinterpret_cast<const uint8_t*>(raw_i), d);
        if (d.entries.size() != 2u || d.entries[0].first != 100 || d.entries[1].first != 300 ||
            std::abs(d.prob(100) - (0.25 / 0.90)) > 1e-5 ||
            std::abs(d.prob(300) - (0.65 / 0.90)) > 1e-5 ||
            d.prob(999) != 0.0) {
            throw std::runtime_error("Suite 5 FAIL: dsv41_unpack_markov_top192_q_dist_bytes invariant failed");
        }

        // Test Dsv41DraftResult::slot_q_dists accessor
        g2m::Dsv41DraftResult dr;
        if (dr.slot_q_dists(0) != nullptr) throw std::runtime_error("Suite 5 FAIL: empty result returned non-null");
        dr.batch_q_dists.resize(4 * 5);
        dr.batch_slot_is_stoch = {0, 0, 0, 1};
        dr.batch_q_dists[3 * 5 + 0] = d;
        if (dr.slot_q_dists(0) != nullptr || dr.slot_q_dists(-1) != nullptr || dr.slot_q_dists(4) != nullptr ||
            dr.slot_q_dists(3) == nullptr || std::abs(dr.slot_q_dists(3)[0].prob(300) - (0.65 / 0.90)) > 1e-5) {
            throw std::runtime_error("Suite 5 FAIL: Dsv41DraftResult::slot_q_dists mismatch");
        }
        ++checks;
    }

    std::printf("PASS: Suite 5 (%d engine SSOT truth-table & fail-closed checks PASS)\n\n", checks);
}

}  // namespace

int main(int argc, char** argv) {
    bool prove_red_only = false;
    bool run_prove_red_too = false;
    std::string base_elf = "logs/baseline_markov_sample_top192_gaudi2.o";
    std::string new_elf  = "build/tpc/dsv41_markov_sample_top192_gaudi2.o";

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--prove-red") {
            prove_red_only = true;
        } else if (arg == "--with-prove-red") {
            run_prove_red_too = true;
        } else if (arg == "--base-elf" && i + 1 < argc) {
            base_elf = argv[++i];
        } else if (arg == "--new-elf" && i + 1 < argc) {
            new_elf = argv[++i];
        }
    }

    try {
        if (prove_red_only) {
            run_prove_red();
            std::printf("ALL PROVE-RED CHECKS PASSED (6/6 FAULTS CAUGHT)\n");
            return 0;
        }
        if (run_prove_red_too) {
            run_prove_red();
        }
        run_suite5_engine_ssot();
        TpcSimApi api;
        api.load();
        const auto base_txt = extract_elf_text(base_elf);
        const auto new_txt  = extract_elf_text(new_elf);
        std::printf("Loaded ELFs: base=%s (%zu B .text), new=%s (%zu B .text)\n\n",
                    base_elf.c_str(), base_txt.size(), new_elf.c_str(), new_txt.size());
        run_suite1_b1_ab(api, base_txt, new_txt);
        run_suite2_dp_batch(api, new_txt);
        run_suite3_tp4_pipeline(api, new_txt);
        run_suite4_leviathan_mc(api, new_txt);
        std::printf("ALL GEN4 LIBTPCSIM ISSUE #10 BATCH STOCHASTIC SUITES PASSED!\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
}
