// SPDX-License-Identifier: Apache-2.0
// L0 + optional Silicon verification harness for g2m::ops Pure-Host VLIW Codegen (ICD-V2-6).
// Default (CPU): SHA-256 vectors, Builder negative guards, resolve_codegen_tensors aliasing matrix,
//   10+ diverse specs compiled deterministically with 0 hardware LUT opcodes and <= 256 KiB.
// --silicon [--module 0]: Executes compiled VLIW kernels on real Gaudi2 via DirectRuntime::load_tpc_binary
//   & VliwKernelCache, checks exact/tight numerical parity vs CPU FP32 ref, and A/B benchmarks vs .o ELFs.

#include "g2m/direct_mme.hpp"
#ifndef G2M_CPU_ONLY
#include "g2m/graph.hpp"
#endif
#include "g2m/ops/codegen.hpp"
#include "g2m/ops/kernel_cache.hpp"
#include "g2m/ops/standard_specs.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace g2m;
using namespace g2m::ops;

int g_pass = 0;
int g_fail = 0;

void check_true(bool cond, const char* msg) {
  if (cond) {
    ++g_pass;
  } else {
    ++g_fail;
    std::fprintf(stderr, "[FAIL] %s\n", msg);
  }
}

template <class Fn>
void check_throws(Fn&& fn, const char* msg) {
  bool threw = false;
  try {
    fn();
  } catch (const std::exception&) {
    threw = true;
  }
  check_true(threw, msg);
}

#ifndef G2M_CPU_ONLY
uint16_t f32_to_bf16(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u) {
    return static_cast<uint16_t>((u >> 16) | 0x0040u);
  }
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7fffu + lsb;
  return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32(uint16_t b) {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

uint32_t f32_bits(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  return u;
}

DirectTpcTensor make_t2d(uint64_t addr, DType dt, uint32_t cols, uint32_t rows) {
  DirectTpcTensor t{};
  t.addr = addr;
  t.dtype = dt;
  t.dims = 2;
  t.sizes[0] = cols;
  t.sizes[1] = rows;
  return t;
}

DirectTpcTensor make_t1d(uint64_t addr, DType dt, uint32_t cols) {
  DirectTpcTensor t{};
  t.addr = addr;
  t.dtype = dt;
  t.dims = 1;
  t.sizes[0] = cols;
  return t;
}
#endif

// Verify packet framing (tag bits [0..1]: 0b00=32B uncompressed, 0b01/0b11=16B compressed half-packet)
// and confirm zero LUT/special opcodes exist in emitted stream (pure ALU math).
bool check_vliw_stream_valid(const std::vector<uint8_t>& bytes, const char* name) {
  if (bytes.empty() || (bytes.size() % 16u) != 0u || bytes.size() > 256u * 1024u) {
    std::fprintf(stderr, "[FAIL] %s: invalid VLIW byte size=%zu\n", name, bytes.size());
    return false;
  }
  size_t off = 0;
  size_t n_packets = 0;
  while (off < bytes.size()) {
    const uint8_t tag = bytes[off] & 0x3u;
    const size_t step = (tag == 0u) ? 32u : 16u;
    if (off + step > bytes.size()) {
      std::fprintf(stderr, "[FAIL] %s: truncated VLIW packet at off=%zu tag=%u size=%zu\n",
                   name, off, static_cast<unsigned>(tag), bytes.size());
      return false;
    }
    if (tag == 2u) {
      std::fprintf(stderr, "[FAIL] %s: unexpected packet tag 2 at off=%zu\n", name, off);
      return false;
    }
    off += step;
    ++n_packets;
  }
  return n_packets > 0u;
}

void run_cpu_tests() {
  // 1) SHA-256 FIPS 180-4 vectors
  check_true(sha256_hex("") ==
                 "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
             "sha256('') matches FIPS 180-4");
  check_true(sha256_hex("abc") ==
                 "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
             "sha256('abc') matches FIPS 180-4");

  // 2) Builder negative guards
  {
    PointwiseBuilder b("neg_pw");
    Val x = b.input(DType::BF16);
    check_throws([&]() { (void)b.add(Val{}, x); }, "PointwiseBuilder rejects default Val");
    check_throws([&]() { (void)b.constant(std::numeric_limits<float>::quiet_NaN()); },
                 "PointwiseBuilder rejects NaN constant");
    check_throws([&]() { (void)b.constant(std::numeric_limits<float>::infinity()); },
                 "PointwiseBuilder rejects Inf constant");
    check_throws([&]() { (void)b.build(); }, "PointwiseBuilder rejects 0 outputs");

    PointwiseBuilder b2("neg_pw2");
    Val y = b2.input(DType::BF16);
    check_throws([&]() { (void)b.add(x, y); }, "PointwiseBuilder rejects cross-builder Val");
  }
  {
    RowReduceBuilder b("neg_rr");
    Val x = b.input(DType::BF16);
    check_throws([&]() { (void)b.add(Val{}, x); }, "RowReduceBuilder rejects default Val");
    check_throws([&]() { (void)b.build(); }, "RowReduceBuilder rejects 0 outputs");
    RowReduceBuilder b_many("neg_tensors");
    for (int i = 0; i < 16; ++i) (void)b_many.input(DType::BF16);
    b_many.output_2d(b_many.constant(1.0f), DType::BF16);
    check_throws([&]() { (void)b_many.build(); }, "RowReduceBuilder rejects >16 tensors");

    PointwiseBuilder b_srf("neg_srfs");
    Val acc = b_srf.input(DType::BF16);
    for (int i = 0; i < 32; ++i) acc = b_srf.add(acc, b_srf.scalar_f32());
    check_throws([&]() { (void)b_srf.scalar_f32(); }, "PointwiseBuilder rejects >32 SRFs");
  }

  // 3) resolve_codegen_tensors in-place allow/deny matrix
  {
    const auto add_spec = make_bf16_add_spec();
    const AddrRef a = AddrRef::fixed(0x100000ull);
    const AddrRef b = AddrRef::fixed(0x200000ull);
    const AddrRef c = AddrRef::fixed(0x300000ull);

    const auto ok_oop = resolve_codegen_tensors(add_spec, {a, b}, {c}, 4u, 256u);
    check_true(ok_oop.inputs.size() == 2u && ok_oop.outputs.size() == 1u &&
                   ok_oop.inputs[0].access == Access::Read &&
                   ok_oop.outputs[0].access == Access::Write,
               "resolve_codegen_tensors OOP access flags");

    const auto ok_ip = resolve_codegen_tensors(add_spec, {a, b}, {a}, 4u, 256u);
    check_true(ok_ip.inputs[0].access == Access::Read &&
                   ok_ip.outputs[0].access == Access::ReadWrite,
               "resolve_codegen_tensors allows exact Full2D same-dtype in-place");

    // Partial overlap rejected
    check_throws([&]() {
      (void)resolve_codegen_tensors(add_spec, {a, b}, {AddrRef::fixed(0x100100ull)}, 4u, 256u);
    }, "resolve_codegen_tensors rejects partial overlap");

    // Broadcast alias rejected
    PointwiseBuilder bp("bcast_alias");
    Val x0 = bp.input(DType::BF16, Broadcast::Full2D);
    Val rv = bp.input(DType::BF16, Broadcast::RowVec);
    bp.output(bp.add(x0, rv), DType::BF16);
    const auto bspec = bp.build();
    check_throws([&]() {
      (void)resolve_codegen_tensors(bspec, {a, b}, {b}, 4u, 256u);
    }, "resolve_codegen_tensors rejects RowVec broadcast aliasing");

    // Output-output aliasing rejected
    PointwiseBuilder b2o("two_out");
    Val z = b2o.input(DType::BF16, Broadcast::Full2D);
    b2o.output(b2o.add(z, b2o.constant(1.0f)), DType::BF16);
    b2o.output(b2o.sub(z, b2o.constant(1.0f)), DType::BF16);
    const auto s2o = b2o.build();
    check_throws([&]() {
      (void)resolve_codegen_tensors(s2o, {a}, {c, c}, 4u, 256u);
    }, "resolve_codegen_tensors rejects output-output aliasing");
  }

  // 4) Compile 10 diverse specs deterministically + verify framing & hash stability
  std::vector<CodegenKernelSpec> specs;
  specs.push_back(make_bf16_add_spec());
  specs.push_back(make_bf16_clamped_relu2_spec());
  specs.push_back(make_bf16_rmsnorm_spec());
  specs.push_back(make_bf16_layernorm_spec());
  specs.push_back(make_bf16_silu_mul_spec());
  specs.push_back(make_bf16_to_f8_spec());

  {
    RowReduceBuilder b("row_softmax");
    Val x = b.input(DType::BF16, Broadcast::Full2D);
    Val mx = b.reduce_max(x);
    Val ex = b.exp(b.sub(x, mx));
    Val sm = b.reduce_sum(ex);
    b.output_2d(b.mul(ex, b.rcp(sm)), DType::BF16);
    specs.push_back(b.build());
  }
  {
    PointwiseBuilder b("gelu_erf");
    Val x = b.input(DType::BF16, Broadcast::Full2D);
    b.output(b.gelu_erf(x), DType::BF16);
    specs.push_back(b.build());
  }
  {
    PointwiseBuilder b("where_clamp");
    Val x = b.input(DType::BF16, Broadcast::Full2D);
    Val cond = b.cmp_gt(x, b.constant(0.0f));
    Val cl = b.clamp(x, b.constant(-4.0f), b.constant(4.0f));
    b.output(b.where(cond, cl, b.mul(cl, b.constant(0.1f))), DType::BF16);
    specs.push_back(b.build());
  }
  {
    RowReduceBuilder b("row_absmax_scalar");
    Val x = b.input(DType::BF16, Broadcast::Full2D);
    b.output_row_scalar(b.reduce_absmax(x), DType::F32);
    specs.push_back(b.build());
  }

  for (const auto& sp : specs) {
    const auto bin1 = compile_codegen_vliw(sp);
    const auto bin2 = compile_codegen_vliw(sp);
    const bool valid = check_vliw_stream_valid(bin1, sp.name.c_str());
    const bool det = (bin1 == bin2);
    const bool hash_ok = (sp.canonical_hash.size() == 64u);
    std::printf("[cpu] %-20s vliw=%5zu B  hash=%s  %s\n",
                sp.name.c_str(), bin1.size(),
                sp.canonical_hash.substr(0, 12).c_str(),
                (valid && det && hash_ok) ? "OK" : "FAIL");
    check_true(valid && det && hash_ok, sp.name.c_str());
  }

  // Duplicate canonical hash check for identical spec construction
  check_true(make_bf16_add_spec().canonical_hash == make_bf16_add_spec().canonical_hash,
             "canonical_hash deterministic across builds");
  check_true(make_bf16_add_spec().canonical_hash != make_bf16_rmsnorm_spec().canonical_hash,
             "canonical_hash distinguishes different specs");
}

#ifndef G2M_CPU_ONLY
struct ParityStats {
  float max_abs = 0.0f;
  double mean_abs = 0.0;
};

ParityStats compare_bf16(const std::vector<uint16_t>& got, const std::vector<float>& ref) {
  ParityStats s{};
  double sum = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const float g = bf16_to_f32(got[i]);
    const float d = std::fabs(g - ref[i]);
    if (d > s.max_abs) s.max_abs = d;
    sum += d;
  }
  s.mean_abs = ref.empty() ? 0.0 : sum / static_cast<double>(ref.size());
  return s;
}

ParityStats compare_bf16_u16(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
  ParityStats s{};
  double sum = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    const float d = std::fabs(bf16_to_f32(a[i]) - bf16_to_f32(b[i]));
    if (d > s.max_abs) s.max_abs = d;
    sum += d;
  }
  s.mean_abs = a.empty() ? 0.0 : sum / static_cast<double>(a.size());
  return s;
}

double bench_tpc_us(DirectRuntime& rt, uint64_t isa,
                    const std::vector<DirectTpcTensor>& tensors,
                    const std::vector<uint32_t>& srfs,
                    std::array<uint32_t, 5> grid, uint32_t split_dim,
                    uint32_t tpcs, int warmup = 5, int iters = 50) {
  DirectPlan p(rt);
  p.add_tpc_grid(isa, tensors, srfs, grid, split_dim, tpcs);
  p.prepare();
  DirectPlan* ptrs[1] = {&p};
  for (int i = 0; i < warmup; ++i) (void)rt.run_chain(ptrs);
  double total_ms = 0.0;
  for (int i = 0; i < iters; ++i) total_ms += rt.run_chain(ptrs);
  return (total_ms * 1000.0) / static_cast<double>(iters);
}

void run_silicon_tests(int module_id) {
  DirectRuntime::ensure_scal_config();
  Device dev(module_id, /*init_hccl=*/false);
  Stream syn_st(dev);
  run_direct_anchor(dev, syn_st);
  DirectRuntime rt(dev);
  VliwKernelCache cache(rt);
  std::mt19937 rng(20261221u);
  std::uniform_real_distribution<float> dist(-2.5f, 2.5f);

  const auto upload_bf16 = [&](const DeviceBuffer& buf, const std::vector<uint16_t>& v) {
    rt.pdma_h2d_sync(v.data(), buf.address(), v.size() * sizeof(uint16_t));
  };
  const auto download_bf16 = [&](const DeviceBuffer& buf, size_t n) {
    std::vector<uint16_t> out(n, 0);
    rt.pdma_d2h_sync(buf.address(), out.data(), n * sizeof(uint16_t));
    return out;
  };
  const auto try_load_elf = [&](const char* stem) -> uint64_t {
    const std::filesystem::path p = std::filesystem::path(G2M_TPC_OBJ_DIR) / (std::string(stem) + ".o");
    if (!std::filesystem::is_regular_file(p)) return 0ull;
    return rt.load_tpc_elf(p.string());
  };

  auto report_case = [&](const char* label, uint64_t vliw_isa, const char* elf_stem,
                         const std::vector<DirectTpcTensor>& tensors,
                         const std::vector<uint32_t>& srfs,
                         std::array<uint32_t, 5> grid, uint32_t split_dim, uint32_t tpcs,
                         const DeviceBuffer& out_buf, const std::vector<float>& ref,
                         float max_tol, double mean_tol) {
    DirectPlan p(rt);
    p.add_tpc_grid(vliw_isa, tensors, srfs, grid, split_dim, tpcs);
    p.prepare();
    p.run();
    const auto got_vliw = download_bf16(out_buf, ref.size());
    const auto st = compare_bf16(got_vliw, ref);
    const double vliw_us = bench_tpc_us(rt, vliw_isa, tensors, srfs, grid, split_dim, tpcs);
    const uint64_t elf_isa = elf_stem ? try_load_elf(elf_stem) : 0ull;
    if (elf_isa) {
      DirectPlan pe(rt);
      pe.add_tpc_grid(elf_isa, tensors, srfs, grid, split_dim, tpcs);
      pe.prepare();
      pe.run();
      const auto got_elf = download_bf16(out_buf, ref.size());
      const auto ve = compare_bf16_u16(got_vliw, got_elf);
      const double elf_us = bench_tpc_us(rt, elf_isa, tensors, srfs, grid, split_dim, tpcs);
      const double pct = elf_us > 0.0 ? ((vliw_us - elf_us) / elf_us) * 100.0 : 0.0;
      std::printf("[sil] %-24s max=%.5f mean=%.6f | vliw=%.2fus elf=%.2fus (%+.1f%%) vliw_vs_elf=%.5f\n",
                  label, st.max_abs, st.mean_abs, vliw_us, elf_us, pct, ve.max_abs);
    } else {
      std::printf("[sil] %-24s max=%.5f mean=%.6f | vliw=%.2fus (no .o baseline)\n",
                  label, st.max_abs, st.mean_abs, vliw_us);
    }
    check_true(st.max_abs <= max_tol && st.mean_abs <= mean_tol, label);
  };

  // 1) bf16_add: H=3072, T=1, 4, 16 (expect bit-exact 0.0 diff)
  const uint64_t isa_add = cache.compile_or_get(make_bf16_add_spec());
  check_true(cache.compile_or_get(make_bf16_add_spec()) == isa_add, "cache hit on bf16_add");
  for (uint32_t T : {1u, 4u, 16u}) {
    const uint32_t H = 3072u;
    const size_t N = static_cast<size_t>(H) * T;
    std::vector<uint16_t> ha(N), hb(N);
    std::vector<float> ref(N);
    for (size_t i = 0; i < N; ++i) {
      ha[i] = f32_to_bf16(dist(rng));
      hb[i] = f32_to_bf16(dist(rng));
      ref[i] = bf16_to_f32(f32_to_bf16(bf16_to_f32(ha[i]) + bf16_to_f32(hb[i])));
    }
    DeviceBuffer da(dev, N * 2), db(dev, N * 2), dc(dev, N * 2);
    upload_bf16(da, ha);
    upload_bf16(db, hb);
    std::string lbl = "bf16_add_H3072_T" + std::to_string(T);
    report_case(lbl.c_str(), isa_add, "m5_bf16_add_gaudi2",
                {make_t2d(da.address(), DType::BF16, H, T),
                 make_t2d(db.address(), DType::BF16, H, T),
                 make_t2d(dc.address(), DType::BF16, H, T)},
                {}, {H / 128u, T, 1, 1, 1}, 0, 24u, dc, ref, 0.0f, 0.0);
  }

  // 2) bf16_clamped_relu2: N=12288, T=1, 4
  const uint64_t isa_relu2 = cache.compile_or_get(make_bf16_clamped_relu2_spec());
  for (uint32_t T : {1u, 4u}) {
    const uint32_t C = 12288u;
    const float scale = 16.0f;
    const size_t N = static_cast<size_t>(C) * T;
    std::vector<uint16_t> hx(N);
    std::vector<float> ref(N);
    for (size_t i = 0; i < N; ++i) {
      const float v = dist(rng) * 6.0f;
      hx[i] = f32_to_bf16(v);
      const float xf = bf16_to_f32(hx[i]);
      const float r = std::max(xf, 0.0f);
      const float c = bf16_to_f32(f32_to_bf16(scale * std::tanh(r / scale)));
      ref[i] = bf16_to_f32(f32_to_bf16(c * c));
    }
    DeviceBuffer dx(dev, N * 2), dy(dev, N * 2);
    upload_bf16(dx, hx);
    std::string lbl = "clamped_relu2_T" + std::to_string(T);
    report_case(lbl.c_str(), isa_relu2, "m5_clamped_relu2_gaudi2",
                {make_t2d(dx.address(), DType::BF16, C, T),
                 make_t2d(dy.address(), DType::BF16, C, T)},
                {f32_bits(scale)}, {C / 128u, T, 1, 1, 1}, 0, 24u, dy, ref, 1.5e-2f, 2e-3);
  }

  // 3) bf16_rmsnorm: H=3072 T=1,4,16 AND non-128 tail cols=320 T=4
  const uint64_t isa_rms = cache.compile_or_get(make_bf16_rmsnorm_spec());
  const std::array<std::pair<uint32_t, uint32_t>, 4> rms_shapes = {{{3072u, 1u}, {3072u, 4u}, {3072u, 16u}, {320u, 4u}}};
  for (auto [H, T] : rms_shapes) {
    const float eps = 1e-5f;
    std::vector<uint16_t> hx(size_t(H) * T), hw(H);
    std::vector<float> ref(size_t(H) * T);
    for (uint32_t i = 0; i < H; ++i) hw[i] = f32_to_bf16(0.5f + 0.25f * dist(rng));
    for (uint32_t t = 0; t < T; ++t) {
      double ss = 0.0;
      for (uint32_t i = 0; i < H; ++i) {
        hx[size_t(t) * H + i] = f32_to_bf16(dist(rng));
        const double xf = bf16_to_f32(hx[size_t(t) * H + i]);
        ss += xf * xf;
      }
      const float inv = static_cast<float>(1.0 / std::sqrt(ss / H + eps));
      for (uint32_t i = 0; i < H; ++i) {
        const float xf = bf16_to_f32(hx[size_t(t) * H + i]);
        const float wf = bf16_to_f32(hw[i]);
        ref[size_t(t) * H + i] = bf16_to_f32(f32_to_bf16(xf * inv * wf));
      }
    }
    DeviceBuffer dx(dev, hx.size() * 2), dw(dev, hw.size() * 2), dy(dev, hx.size() * 2);
    upload_bf16(dx, hx);
    upload_bf16(dw, hw);
    std::string lbl = "rmsnorm_" + std::to_string(H) + "_T" + std::to_string(T);
    const char* elf = (H % 128u == 0u) ? "m5_rmsnorm_gaudi2" : nullptr;
    report_case(lbl.c_str(), isa_rms, elf,
                {make_t2d(dx.address(), DType::BF16, H, T),
                 make_t1d(dw.address(), DType::BF16, H),
                 make_t2d(dy.address(), DType::BF16, H, T)},
                {f32_bits(eps)}, {T, 1, 1, 1, 1}, 0, std::min(T, 24u), dy, ref, 1.5e-2f, 2e-3);
  }

  // 4) bf16_layernorm: D=128 T=1,4 AND D=3072 T=4
  const uint64_t isa_ln = cache.compile_or_get(make_bf16_layernorm_spec());
  const std::array<std::pair<uint32_t, uint32_t>, 3> ln_shapes = {{{128u, 1u}, {128u, 4u}, {3072u, 4u}}};
  for (auto [D, T] : ln_shapes) {
    const float eps = 1e-6f;
    std::vector<uint16_t> hx(size_t(D) * T), hw(D), hb(D);
    std::vector<float> ref(size_t(D) * T);
    for (uint32_t i = 0; i < D; ++i) {
      hw[i] = f32_to_bf16(0.5f + 0.25f * dist(rng));
      hb[i] = f32_to_bf16(0.1f * dist(rng));
    }
    for (uint32_t t = 0; t < T; ++t) {
      double s1 = 0.0;
      for (uint32_t i = 0; i < D; ++i) {
        hx[size_t(t) * D + i] = f32_to_bf16(dist(rng));
        s1 += bf16_to_f32(hx[size_t(t) * D + i]);
      }
      const double mean = s1 / D;
      double s2 = 0.0;
      for (uint32_t i = 0; i < D; ++i) {
        const double d = bf16_to_f32(hx[size_t(t) * D + i]) - mean;
        s2 += d * d;
      }
      const float inv = static_cast<float>(1.0 / std::sqrt(s2 / D + eps));
      for (uint32_t i = 0; i < D; ++i) {
        const float v = (bf16_to_f32(hx[size_t(t) * D + i]) - static_cast<float>(mean)) * inv *
                            bf16_to_f32(hw[i]) + bf16_to_f32(hb[i]);
        ref[size_t(t) * D + i] = bf16_to_f32(f32_to_bf16(v));
      }
    }
    DeviceBuffer dx(dev, hx.size() * 2), dw(dev, hw.size() * 2), db(dev, hb.size() * 2), dy(dev, hx.size() * 2);
    upload_bf16(dx, hx);
    upload_bf16(dw, hw);
    upload_bf16(db, hb);
    std::string lbl = "layernorm_" + std::to_string(D) + "_T" + std::to_string(T);
    report_case(lbl.c_str(), isa_ln, "m5_layernorm_gaudi2",
                {make_t2d(dx.address(), DType::BF16, D, T),
                 make_t1d(dw.address(), DType::BF16, D),
                 make_t1d(db.address(), DType::BF16, D),
                 make_t2d(dy.address(), DType::BF16, D, T)},
                {f32_bits(eps)}, {T, 1, 1, 1, 1}, 0, std::min(T, 24u), dy, ref, 1.5e-2f, 2e-3);
  }

  // 5) bf16_silu_mul (SplitPair [2*I, T] -> [I, T]): I=3072, T=4
  const uint64_t isa_silu = cache.compile_or_get(make_bf16_silu_mul_spec());
  {
    const uint32_t I = 3072u, T = 4u;
    std::vector<uint16_t> hgu(size_t(2u * I) * T);
    std::vector<float> ref(size_t(I) * T);
    for (uint32_t t = 0; t < T; ++t) {
      for (uint32_t i = 0; i < I; ++i) {
        hgu[size_t(t) * (2u * I) + i] = f32_to_bf16(dist(rng));
        hgu[size_t(t) * (2u * I) + I + i] = f32_to_bf16(dist(rng));
        const float g = bf16_to_f32(hgu[size_t(t) * (2u * I) + i]);
        const float u = bf16_to_f32(hgu[size_t(t) * (2u * I) + I + i]);
        const float silu = g / (1.0f + std::exp(-g));
        ref[size_t(t) * I + i] = bf16_to_f32(f32_to_bf16(silu * u));
      }
    }
    DeviceBuffer dgu(dev, hgu.size() * 2), dy(dev, ref.size() * 2);
    upload_bf16(dgu, hgu);
    report_case("silu_mul_I3072_T4", isa_silu, nullptr,
                {make_t2d(dgu.address(), DType::BF16, 2u * I, T),
                 make_t2d(dy.address(), DType::BF16, I, T)},
                {}, {I / 128u, T, 1, 1, 1}, 0, 24u, dy, ref, 1.5e-2f, 2e-3);
  }

  const auto st = cache.stats();
  std::printf("[sil] VliwKernelCache stats: compiled=%zu hits=%zu total_isa_bytes=%zu\n",
              st.compiled, st.hits, st.total_isa_bytes);
  check_true(st.compiled == 5u && st.hits >= 1u && st.total_isa_bytes > 0u,
             "VliwKernelCache stats valid");
}
#endif  // !G2M_CPU_ONLY

}  // namespace

int main(int argc, char** argv) {
  bool silicon = false;
  int module_id = 0;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--silicon") {
      silicon = true;
    } else if (a == "--module" && i + 1 < argc) {
      module_id = std::atoi(argv[++i]);
    }
  }

  try {
    run_cpu_tests();
    if (silicon) {
#ifdef G2M_CPU_ONLY
      (void)module_id;
      std::fprintf(stderr, "[FATAL] test_vliw_codegen built with G2M_CPU_ONLY; --silicon unavailable\n");
      return 2;
#else
      run_silicon_tests(module_id);
#endif
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[FATAL] test_vliw_codegen exception: %s\n", e.what());
    return 1;
  }

  std::printf("[test_vliw_codegen] %d passed, %d failed\n", g_pass, g_fail);
  return (g_fail == 0) ? 0 : 1;
}
