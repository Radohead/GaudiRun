// SPDX-License-Identifier: Apache-2.0
// Standalone 1c validation & Decode-First benchmark binary for Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview).
#include "g2m/graph.hpp"
#include "g2m/mistral5_engine.hpp"
#include "g2m/mistral5_vision.hpp"
#include "g2m/serving_frontend.hpp"
#include "g2m/tokenizer.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <initializer_list>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

using namespace g2m;

namespace {

void write_f32_bin(const std::string& path, const std::vector<float>& v) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot write: " + path);
    f.write(reinterpret_cast<const char*>(v.data()), std::streamsize(v.size() * sizeof(float)));
}

std::vector<uint32_t> parse_csv_u32(const std::string& s) {
    std::vector<uint32_t> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(uint32_t(std::strtoul(tok.c_str(), nullptr, 10)));
    }
    return out;
}

std::vector<int> parse_csv_int(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(std::atoi(tok.c_str()));
    }
    return out;
}

// ---- Wave P0: 50 MHz DEVICE_TICK Gantt profiling helpers (--profile-m5) ----

bool m5_str_has(const std::string& s, const char* sub) {
    return s.find(sub) != std::string::npos;
}

bool m5_str_ends(const std::string& s, const char* suf) {
    const size_t n = std::strlen(suf);
    return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
}

bool m5_op_has_any(const DirectTickEvent& e, std::initializer_list<const char*> subs) {
    for (const char* s : subs) {
        if (e.op_name.find(s) != std::string::npos) return true;
    }
    return false;
}

bool m5_tag_or_op_has(const DirectTickEvent& e, const char* sub) {
    return e.plan_tag.find(sub) != std::string::npos || e.op_name.find(sub) != std::string::npos;
}

// Dump 50 MHz DEVICE_TICK events to CSV (schema identical to apps/g2m_dsv41_test.cpp).
// Tick deltas use signed 32-bit wrap-around safe arithmetic.
void write_tick_csv(const std::string& path, int rank, double mhz, double host_ms,
                    const std::vector<DirectTickEvent>& evs) {
    const auto parent = std::filesystem::path(path).parent_path();
    if (!parent.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(parent, ec);
    }
    std::ofstream f(path);
    if (!f) throw std::runtime_error("m5_prof: failed to open tick CSV for write: " + path);
    // NC-1: trailing sum_core_us/avg_cores columns keep the schema backwards-compatible.
    f << "rank,mhz,host_ms,slot,plan_tag,op_name,is_mme,is_dyn,has_end,stage,engines,"
         "t_start_min,t_start_max,t_end_min,t_end_max,dur_us,skew_us,rel_start_us,rel_end_us,"
         "sum_core_us,avg_cores\n";
    uint32_t t0_ref = 0u;
    bool have_ref = false;
    for (const auto& e : evs) {
        if (!e.valid) continue;
        if (!have_ref || int32_t(e.t_start_min - t0_ref) < 0) {
            t0_ref = e.t_start_min;
            have_ref = true;
        }
    }
    for (const auto& e : evs) {
        if (!e.valid) continue;
        const double dur_us = e.has_end ? (double(int32_t(e.t_end_max - e.t_start_min)) / mhz) : -1.0;
        const double skew_us = e.has_end ? (double(int32_t(e.t_end_max - e.t_end_min)) / mhz) : 0.0;
        const double rs_us = double(int32_t(e.t_start_min - t0_ref)) / mhz;
        const double re_us = e.has_end ? (double(int32_t(e.t_end_max - t0_ref)) / mhz) : rs_us;
        // NC-1: per-core tick occupancy (sum over valid cores / clock) and mean cores busy.
        const double sum_core_us = (e.has_end && e.valid_core_count > 0u)
            ? (double(e.sum_core_ticks) / mhz) : 0.0;
        const double avg_cores = (e.has_end && e.valid_core_count > 0u && dur_us > 0.0)
            ? (sum_core_us / dur_us) : 0.0;
        f << rank << ',' << std::fixed << std::setprecision(5) << mhz << ','
          << std::setprecision(4) << host_ms << ','
          << e.slot_index << ',' << e.plan_tag << ',' << e.op_name << ','
          << (e.is_mme ? 1 : 0) << ',' << (e.is_dyn ? 1 : 0) << ',' << (e.has_end ? 1 : 0) << ','
          << e.stage_idx << ',' << e.active_engines << ','
          << e.t_start_min << ',' << e.t_start_max << ',' << e.t_end_min << ',' << e.t_end_max << ','
          << std::setprecision(3) << dur_us << ',' << skew_us << ',' << rs_us << ',' << re_us
          << ',' << std::setprecision(3) << sum_core_us << ',' << avg_cores << '\n';
    }
    if (!f.good()) throw std::runtime_error("m5_prof: failed while writing tick CSV: " + path);
}

// 50 MHz Gantt decomposition (rank 0 only; caller guards).
void print_m5_gantt(const std::string& label, double mhz, double host_ms, uint32_t dropped,
                    const std::vector<DirectTickEvent>& evs) {
    std::vector<const DirectTickEvent*> ve;
    ve.reserve(evs.size());
    for (const auto& e : evs) {
        if (e.valid) ve.push_back(&e);
    }
    std::printf("[M5_50MHz_GANTT label=%s ev=%zu drop=%u]\n", label.c_str(), ve.size(), dropped);
    if (ve.empty()) {
        std::printf("  (no valid tick events)\n");
        return;
    }
    const double m = (mhz > 1.0) ? mhz : 49.97681;
    uint32_t t0 = ve[0]->t_start_min;
    for (const DirectTickEvent* e : ve) {
        if (int32_t(e->t_start_min - t0) < 0) t0 = e->t_start_min;
    }
    auto rel_s = [&](const DirectTickEvent& e) -> double {
        return double(int32_t(e.t_start_min - t0)) / m;
    };
    auto rel_e = [&](const DirectTickEvent& e) -> double {
        const double s = rel_s(e);
        if (!e.has_end) return s;
        const double t = double(int32_t(e.t_end_max - t0)) / m;
        return (t < s) ? s : t;
    };
    // Merge [start, end] intervals (us) in place and return the covered duration.
    auto union_ivs_us = [](std::vector<std::pair<double, double>>& ivs) -> double {
        if (ivs.empty()) return 0.0;
        std::sort(ivs.begin(), ivs.end());
        double tot = 0.0, cs = ivs[0].first, ce = ivs[0].second;
        for (size_t i = 1; i < ivs.size(); ++i) {
            if (ivs[i].first <= ce) {
                if (ivs[i].second > ce) ce = ivs[i].second;
            } else {
                tot += (ce - cs);
                cs = ivs[i].first;
                ce = ivs[i].second;
            }
        }
        tot += (ce - cs);
        return tot;
    };
    // Collect the non-degenerate [rel_start, rel_end] intervals of events matching pred.
    auto collect_ivs = [&](auto pred) {
        std::vector<std::pair<double, double>> ivs;
        ivs.reserve(ve.size());
        for (const DirectTickEvent* e : ve) {
            if (!pred(*e)) continue;
            const double s = rel_s(*e);
            const double t = rel_e(*e);
            if (t > s) ivs.emplace_back(s, t);
        }
        return ivs;
    };
    auto union_us = [&](auto pred) -> double {
        auto ivs = collect_ivs(pred);
        return union_ivs_us(ivs);
    };
    // NC-1: core occupancy = sum(core ticks)/MHz over the union of the very same events.
    auto avg_cores_over = [&](auto pred) -> double {
        std::vector<std::pair<double, double>> ivs;
        ivs.reserve(ve.size());
        double core_us = 0.0;
        for (const DirectTickEvent* e : ve) {
            if (!pred(*e)) continue;
            if (!e->has_end || e->valid_core_count == 0u) continue;
            const double s = rel_s(*e);
            const double t = rel_e(*e);
            if (!(t > s)) continue;
            ivs.emplace_back(s, t);
            core_us += double(e->sum_core_ticks) / m;
        }
        const double u = union_ivs_us(ivs);
        if (!(u > 0.0)) return -1.0;
        return core_us / u;
    };

    double max_end_us = 0.0;
    for (const DirectTickEvent* e : ve) {
        const double t = rel_e(*e);
        if (t > max_end_us) max_end_us = t;
    }
    const double span_ms = max_end_us / 1000.0;
    const double host_outside_ms = host_ms - span_ms;
    const double active_ms = union_us([](const DirectTickEvent&) { return true; }) / 1000.0;
    const double mme_ms = union_us([](const DirectTickEvent& e) { return e.is_mme; }) / 1000.0;
    const double tpc_ms = union_us([](const DirectTickEvent& e) { return !e.is_mme; }) / 1000.0;
    const double overlap_ms = (mme_ms + tpc_ms) - active_ms;
    const double idle_ms = span_ms - active_ms;
    // NC-1: overall core occupancy for the TPC and MME halves of the timeline (-1 = n/a).
    const double tpc_avg_cores = avg_cores_over([](const DirectTickEvent& e) { return !e.is_mme; });
    const double mme_avg_cores = avg_cores_over([](const DirectTickEvent& e) { return e.is_mme; });

    // Gap walk: sort by rel_start_us, merge overlapping intervals, attribute gaps to comm vs other.
    struct Iv { double s; double e; const DirectTickEvent* ev; };
    std::vector<Iv> ivs;
    ivs.reserve(ve.size());
    for (const DirectTickEvent* e : ve) ivs.push_back(Iv{rel_s(*e), rel_e(*e), e});
    std::sort(ivs.begin(), ivs.end(), [](const Iv& a, const Iv& b) {
        if (a.s != b.s) return a.s < b.s;
        return a.e < b.e;
    });
    double cur_end = ivs[0].e;
    double comm_gap_us = 0.0, other_gap_us = 0.0;
    uint32_t comm_n = 0u;
    for (size_t i = 1; i < ivs.size(); ++i) {
        if (ivs[i].s > cur_end) {
            const double g = ivs[i].s - cur_end;
            const bool is_comm = m5_str_ends(ivs[i].ev->plan_tag, "_post_ar") ||
                                 m5_op_has_any(*ivs[i].ev, {"tp_ag_reduce", "tp_ag_wide_write"});
            if (is_comm) { comm_gap_us += g; ++comm_n; }
            else { other_gap_us += g; }
            cur_end = ivs[i].e;
        } else if (ivs[i].e > cur_end) {
            cur_end = ivs[i].e;
        }
    }
    const double comm_gap_ms = comm_gap_us / 1000.0;
    const double other_gap_ms = other_gap_us / 1000.0;
    const double us_per_comm = comm_n ? (comm_gap_us / double(comm_n)) : 0.0;

    // NC-1: merged non-degenerate busy-interval gap distribution (matches harness, atlas & dsv41).
    std::vector<double> gaps_us;
    auto busy_ivs = collect_ivs([](const DirectTickEvent&) { return true; });
    if (busy_ivs.size() >= 2u) {
        std::sort(busy_ivs.begin(), busy_ivs.end());
        double busy_end = busy_ivs[0].second;
        gaps_us.reserve(busy_ivs.size() - 1u);
        for (size_t i = 1; i < busy_ivs.size(); ++i) {
            if (busy_ivs[i].first > busy_end) {
                gaps_us.push_back(busy_ivs[i].first - busy_end);
                busy_end = busy_ivs[i].second;
            } else if (busy_ivs[i].second > busy_end) {
                busy_end = busy_ivs[i].second;
            }
        }
    }
    const size_t gap_count = gaps_us.size();
    double gap_mean_us = 0.0, gap_max_us = 0.0, gap_p95_us = 0.0;
    if (gap_count > 0u) {
        double gap_sum_us = 0.0;
        for (double g : gaps_us) gap_sum_us += g;
        gap_mean_us = gap_sum_us / double(gap_count);
        std::sort(gaps_us.begin(), gaps_us.end());
        gap_max_us = gaps_us.back();
        const size_t p95_idx = std::min(gap_count - 1u,
                                        static_cast<size_t>(std::ceil(0.95 * double(gap_count))) - 1u);
        gap_p95_us = gaps_us[p95_idx];
    }

    const double pct_active = (span_ms > 0.0) ? (100.0 * active_ms / span_ms) : 0.0;
    const double pct_idle = (span_ms > 0.0) ? (100.0 * idle_ms / span_ms) : 0.0;
    auto fmt_avg = [](double v) {
        std::ostringstream os;
        if (v >= 0.0) os << std::fixed << std::setprecision(2) << v;
        else os << '-';
        return os.str();
    };
    std::printf("  span=%.3fms host=%.3fms host_outside=%.3fms | active=%.3fms (%.1f%%) idle=%.3fms (%.1f%%) | MME=%.3fms TPC=%.3fms overlap=%.3fms TPC_avg_c=%s MME_avg_c=%s\n",
                span_ms, host_ms, host_outside_ms, active_ms, pct_active, idle_ms, pct_idle,
                mme_ms, tpc_ms, overlap_ms, fmt_avg(tpc_avg_cores).c_str(), fmt_avg(mme_avg_cores).c_str());
    std::printf("  gaps: comm_gap=%.3fms (n=%u, %.1f us/comm) other_gap=%.3fms\n",
                comm_gap_ms, comm_n, us_per_comm, other_gap_ms);
    std::printf("  gap_dist: count=%zu mean=%.1fus max=%.1fus p95=%.1fus\n",
                gap_count, gap_mean_us, gap_max_us, gap_p95_us);

    // Per-subsystem interval unions (ms and % of span).
    auto is_embed = [](const DirectTickEvent& e) { return m5_tag_or_op_has(e, "embed"); };
    auto is_gdp_mme = [](const DirectTickEvent& e) {
        return e.is_mme && m5_op_has_any(e, {"gdp_qkvg", "gdp_db", "gdp_wo", "wy_b"});
    };
    auto is_gdp_conv = [](const DirectTickEvent& e) { return !e.is_mme && m5_op_has_any(e, {"gdp_conv_silu", "gdp_conv_batch"}); };
    auto is_gdp_recur = [](const DirectTickEvent& e) {
        return !e.is_mme && m5_op_has_any(e, {"gdp_recur_f32", "gdp_recur_multi", "gdp_prep_qkv", "gdp_recur_pf_f32", "gdp_y_transpose", "gdp_wy"});
    };
    auto is_gdp_onorm = [](const DirectTickEvent& e) { return !e.is_mme && m5_str_has(e.op_name, "gdp_onorm"); };
    auto is_wide_rw = [](const DirectTickEvent& e) {
        return !e.is_mme && m5_op_has_any(e, {"wide_read_norm", "wide_write"});
    };
    auto is_gdp_tpc = [&](const DirectTickEvent& e) {
        return is_gdp_conv(e) || is_gdp_recur(e) || is_gdp_onorm(e) || is_wide_rw(e);
    };
    auto is_mqa_mme = [](const DirectTickEvent& e) {
        return e.is_mme && m5_op_has_any(e, {"mqa_qkv", "idx_wkw", "idx_wq", "idx_sc", "mqa_qk", "mqa_pv", "mqa_pf_qk", "mqa_pf_pv", "mqa_wo"});
    };
    auto is_idx_score = [](const DirectTickEvent& e) { return !e.is_mme && m5_str_has(e.op_name, "idx_score"); };
    auto is_idx_topk = [](const DirectTickEvent& e) { return !e.is_mme && m5_str_has(e.op_name, "idx_topk2048_"); };
    auto is_mqa_gather = [](const DirectTickEvent& e) { return !e.is_mme && m5_str_has(e.op_name, "mqa_gather_kv"); };
    auto is_mqa_softmax = [](const DirectTickEvent& e) { return !e.is_mme && m5_str_has(e.op_name, "mqa_softmax"); };
    auto is_mqa_commit_ln = [](const DirectTickEvent& e) {
        return !e.is_mme && m5_op_has_any(e, {"mqa_qkv_commit", "layernorm"});
    };
    auto is_mqa_tpc = [&](const DirectTickEvent& e) {
        return is_idx_score(e) || is_idx_topk(e) || is_mqa_gather(e) || is_mqa_softmax(e) || is_mqa_commit_ln(e);
    };
    auto is_dense_ffn = [](const DirectTickEvent& e) {
        if (m5_op_has_any(e, {"dense_w1", "dense_w2"})) return true;
        return m5_str_has(e.op_name, "clamped_relu2") && m5_str_has(e.plan_tag, "_dense");
    };
    auto is_moe_mme = [](const DirectTickEvent& e) {
        return e.is_mme && m5_op_has_any(e, {"moe_gate", "moe_down", "moe_up", "sh_w1", "sh_w2"});
    };
    auto is_moe_mxfp4 = [](const DirectTickEvent& e) {
        return m5_op_has_any(e, {"moe_up_mxfp4", "moe_dn_mxfp4", "moe_vup_mxfp4", "moe_vdn_mxfp4",
                                 "moe_deq_sram", "moe_sram_w1", "moe_sram_w2"});
    };
    auto is_moe_glue = [](const DirectTickEvent& e) {
        if (m5_op_has_any(e, {"route512", "f32_to_bf16", "moe_plan", "moe_combine_norm", "moe_pack_ar", "moe_unpack_norm",
                              "moe_pf_gather", "moe_pf_scatter", "bf16_add"})) return true;
        return m5_str_has(e.op_name, "clamped_relu2") && m5_str_has(e.plan_tag, "_moe");
    };
    auto is_tp_ag_red = [](const DirectTickEvent& e) { return m5_op_has_any(e, {"tp_ag_reduce", "tp_ag_wide_write"}); };
    auto is_lmhead = [](const DirectTickEvent& e) {
        return m5_tag_or_op_has(e, "lmhead") || m5_tag_or_op_has(e, "argmax");
    };
    auto is_mtp_prep = [](const DirectTickEvent& e) { return m5_op_has_any(e, {"mtp_prep", "rmsnorm"}); };

    // NC-1: subsystem time spent without its non-co-executing peer set (yage activity.py parity).
    auto alone_us = [&](auto pred) -> double {
        std::vector<std::pair<double, double>> g;
        g.reserve(ve.size());
        bool has_mme = false, has_tpc = false;
        for (const DirectTickEvent* e : ve) {
            if (!pred(*e) || !e->has_end) continue;
            const double s = rel_s(*e);
            const double t = rel_e(*e);
            if (!(t > s)) continue;
            g.emplace_back(s, t);
            if (e->is_mme) has_mme = true;
            else has_tpc = true;
        }
        if (g.empty()) return 0.0;
        std::vector<std::pair<double, double>> other;
        if (has_tpc && !has_mme) {
            other = collect_ivs([](const DirectTickEvent& e) { return e.is_mme; });
        } else if (has_mme && !has_tpc) {
            other = collect_ivs([](const DirectTickEvent& e) { return !e.is_mme; });
        } else {
            other = collect_ivs([&](const DirectTickEvent& e) { return !pred(e); });
        }
        const double other_us = union_ivs_us(other);
        std::vector<std::pair<double, double>> both = other;
        both.insert(both.end(), g.begin(), g.end());
        return std::max(0.0, union_ivs_us(both) - other_us);
    };
    // NC-1: subsystem core occupancy; prefers TPC events, falls back to MME events.
    auto avg_cores = [&](auto pred) -> double {
        const double tpc_ac = avg_cores_over([&](const DirectTickEvent& e) {
            return !e.is_mme && pred(e);
        });
        if (tpc_ac >= 0.0) return tpc_ac;
        return avg_cores_over([&](const DirectTickEvent& e) {
            return e.is_mme && pred(e);
        });
    };
    auto pct = [&](double ms) { return (span_ms > 0.0) ? (100.0 * ms / span_ms) : 0.0; };
    auto fmt_ac5 = [](double v) {
        std::ostringstream os;
        if (v >= 0.0) os << std::fixed << std::setprecision(2) << std::setw(5) << v;
        else os << "  -  ";
        return os.str();
    };
    auto line = [&](const char* name, double ms, double alone_ms, double ac, const std::string& extra) {
        std::printf("    %-12s %8.3fms (%5.1f%%) alone=%7.3fms avg_c=%s%s\n",
                    name, ms, pct(ms), alone_ms, fmt_ac5(ac).c_str(), extra.c_str());
    };
    auto sub_line = [&](const char* name, auto pred, const std::string& extra) {
        line(name, union_us(pred) / 1000.0, alone_us(pred) / 1000.0, avg_cores(pred), extra);
    };
    auto fmt_sub4 = [](const char* a, double av, const char* b, double bv, const char* c, double cv,
                       const char* d, double dv) {
        std::ostringstream os;
        os << std::fixed << std::setprecision(3)
           << "  [" << a << '=' << av << ' ' << b << '=' << bv << ' ' << c << '=' << cv
           << ' ' << d << '=' << dv << ']';
        return os.str();
    };
    auto fmt_sub5 = [](const char* a, double av, const char* b, double bv, const char* c, double cv,
                       const char* d, double dv, const char* e, double ev) {
        std::ostringstream os;
        os << std::fixed << std::setprecision(3)
           << "  [" << a << '=' << av << ' ' << b << '=' << bv << ' ' << c << '=' << cv
           << ' ' << d << '=' << dv << ' ' << e << '=' << ev << ']';
        return os.str();
    };

    std::printf("  subsystems (union ms / %%span):\n");
    sub_line("embed", is_embed, "");
    sub_line("gdp_mme", is_gdp_mme, "");
    sub_line("gdp_tpc", is_gdp_tpc,
             fmt_sub4("gdp_conv", union_us(is_gdp_conv) / 1000.0,
                      "gdp_recur", union_us(is_gdp_recur) / 1000.0,
                      "gdp_onorm", union_us(is_gdp_onorm) / 1000.0,
                      "wide_rw", union_us(is_wide_rw) / 1000.0));
    sub_line("mqa_mme", is_mqa_mme, "");
    sub_line("mqa_tpc", is_mqa_tpc,
             fmt_sub5("idx_score", union_us(is_idx_score) / 1000.0,
                      "idx_topk", union_us(is_idx_topk) / 1000.0,
                      "mqa_gather", union_us(is_mqa_gather) / 1000.0,
                      "mqa_softmax", union_us(is_mqa_softmax) / 1000.0,
                      "mqa_commit_ln", union_us(is_mqa_commit_ln) / 1000.0));
    sub_line("dense_ffn", is_dense_ffn, "");
    sub_line("moe_mme", is_moe_mme, "");
    sub_line("moe_mxfp4", is_moe_mxfp4, "");
    sub_line("moe_glue", is_moe_glue, "");
    sub_line("tp_ag_red", is_tp_ag_red, "");
    sub_line("lmhead", is_lmhead, "");
    sub_line("mtp_prep", is_mtp_prep, "");
}

}  // namespace

int main(int argc, char** argv) {
    std::string g2w_path;
    std::string tekken_path;
    // Legacy --mme-desc path: optional and ignored since Wave V2.1 (native MME synthesis).
    std::string mme_dir;
    std::string tpc_dir;
    std::string dump_dir;
    std::string test_vision_bundle;
    std::string vision_dump_dir;
    std::string prompt = "The capital of France is";
    std::string bench_batch = "1,2,4,8";
    std::string modules_csv;
    std::string comm_backend = "hcl";  // --comm-backend auto|hcl|native|native-arc|native-host (default hcl; native opt-in)
    int module_id = 0;
    int gen_tokens = 0;
    int bench_steps = 32;
    uint32_t kv_cap = 32768;
    uint32_t draft_vocab_limit = 0;
    bool use_mtp = false;
    bool test_mtp_batch = false;
    bool profile_m5 = false;
    bool profile_dsa_only = false;
    bool test_topk = false;
    bool test_sram_moe = false;
    bool test_gdp_wy = false;
    bool test_p54 = false;
    bool test_p02 = false;
    std::string profile_out = "/tmp/m5_p0_tick";
    uint32_t profile_pos = 4096;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--g2w" && i + 1 < argc) g2w_path = argv[++i];
        else if (a == "--tekken" && i + 1 < argc) tekken_path = argv[++i];
        else if (a == "--mme-desc" && i + 1 < argc) mme_dir = argv[++i];
        else if (a == "--tpc-dir" && i + 1 < argc) tpc_dir = argv[++i];
        else if (a == "--dump-dir" && i + 1 < argc) dump_dir = argv[++i];
        else if (a == "--test-vision" && i + 1 < argc) test_vision_bundle = argv[++i];
        else if (a == "--vision-dump-dir" && i + 1 < argc) vision_dump_dir = argv[++i];
        else if (a == "--prompt" && i + 1 < argc) prompt = argv[++i];
        else if (a == "--module" && i + 1 < argc) module_id = std::atoi(argv[++i]);
        else if (a == "--modules" && i + 1 < argc) modules_csv = argv[++i];
        else if (a == "--gen" && i + 1 < argc) gen_tokens = std::atoi(argv[++i]);
        else if (a == "--bench-batch" && i + 1 < argc) bench_batch = argv[++i];
        else if (a == "--steps" && i + 1 < argc) bench_steps = std::atoi(argv[++i]);
        else if (a == "--kv-cap" && i + 1 < argc) kv_cap = uint32_t(std::strtoul(argv[++i], nullptr, 10));
        else if (a == "--m5-draft-vocab-limit" && i + 1 < argc) draft_vocab_limit = uint32_t(std::strtoul(argv[++i], nullptr, 10));
        else if (a == "--mtp") use_mtp = true;
        else if (a == "--test-mtp-batch") test_mtp_batch = true;
        else if (a == "--profile-m5") profile_m5 = true;
        else if (a == "--profile-dsa-only") profile_dsa_only = true;
        else if (a == "--test-topk") test_topk = true;
        else if (a == "--test-sram-moe") test_sram_moe = true;
        else if (a == "--test-gdp-wy") test_gdp_wy = true;
        else if (a == "--test-p54") test_p54 = true;
        else if (a == "--test-p02") test_p02 = true;
        else if (a == "--profile-out" && i + 1 < argc) profile_out = argv[++i];
        else if (a == "--profile-pos" && i + 1 < argc) profile_pos = uint32_t(std::strtoul(argv[++i], nullptr, 10));
        else if (a == "--comm-backend") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "FATAL: --comm-backend requires auto|hcl|native|native-arc|native-host\n");
                return 2;
            }
            std::string v = argv[++i];
            for (char& c : v) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (v != "auto" && v != "hcl" && v != "native" && v != "native-arc" && v != "native-host") {
                std::fprintf(stderr, "FATAL: invalid --comm-backend '%s' (expected auto|hcl|native|native-arc|native-host)\n", v.c_str());
                return 2;
            }
            comm_backend = v;
        }
        else {
            std::fprintf(stderr, "Usage: %s --g2w PATH --tekken PATH [--mme-desc DIR (legacy, ignored)] [--module 0 | --modules 0,1,2,3] [--dump-dir DIR] [--gen N] [--bench-batch 1,2,4,8] [--steps N] [--mtp] [--test-mtp-batch] [--profile-m5] [--profile-dsa-only] [--test-topk] [--test-p54] [--test-p02] [--profile-out PREFIX] [--profile-pos N] [--comm-backend auto|hcl|native|native-arc|native-host]\n", argv[0]);
            return 2;
        }
    }
    if (g2w_path.empty() || tekken_path.empty()) {
        std::fprintf(stderr, "ERROR: --g2w and --tekken are required\n");
        return 2;
    }

    std::vector<int> modules = modules_csv.empty() ? std::vector<int>{module_id} : parse_csv_int(modules_csv);
    if (modules.size() != 1u && modules.size() != 2u && modules.size() != 4u) {
        std::fprintf(stderr, "ERROR: --modules count must be 1, 2, or 4 (got %zu)\n", modules.size());
        return 2;
    }

    auto run_rank = [&](int rank, int world_size, int mod_id, ShmCoord* coord) -> int {
        std::setvbuf(stdout, nullptr, _IONBF, 0);
        const bool is_r0 = (rank == 0);
        Tokenizer tok(tekken_path);
        auto prompt_ids = tok.encode(prompt, /*parse_special=*/true);
        if (tok.bos_id() >= 0 && (prompt_ids.empty() || prompt_ids.front() != tok.bos_id())) {
            prompt_ids.insert(prompt_ids.begin(), tok.bos_id());
        }
        if (is_r0) {
            std::printf("[m5_test] tp=%d prompt=%s -> %zu tokens:", world_size, prompt.c_str(), prompt_ids.size());
            for (auto id : prompt_ids) std::printf(" %d", id);
            std::printf("\n");
        }

        const CommOptions copts = make_comm_options(
            resolve_comm_backend_is_native(comm_backend, world_size, CommAutoModel::Mistral5, world_size)
                ? CommBackendKind::Native
                : CommBackendKind::Hcl,
            modules, resolve_native_transport_kind(comm_backend));
        Mistral5Engine eng(g2w_path, mme_dir, mod_id, /*max_slots=*/8, kv_cap, tpc_dir, rank, world_size, coord, copts,
                           draft_vocab_limit);

        if (!test_vision_bundle.empty()) {
            if (!is_r0) return 0;
            const uint64_t cp0 = eng.hbm_budget().code_pool_used_bytes;
            Mistral5HpuVision vis(eng.device(), eng.stream(), eng.direct_runtime(),
                                  test_vision_bundle, mme_dir, tpc_dir);
            const uint64_t cp1 = eng.hbm_budget().code_pool_used_bytes;
            std::printf("[m5_vision] loaded: weights=%.2f MiB scratch=%.2f MiB cp_before=%.2f MiB cp_after_load=%.2f MiB\n",
                        double(vis.weights_bytes()) / double(1ull << 20),
                        double(vis.scratch_bytes()) / double(1ull << 20),
                        double(cp0) / double(1ull << 20),
                        double(cp1) / double(1ull << 20));
            struct Case { const char* name; int w; int h; };
            const Case cases[] = {
                {"sq224",   224, 224},
                {"ocr546",  546, 294},
                {"inv672",  672, 336},
                {"hi896",   896, 896},
            };
            bool all_ok = true;
            std::vector<std::string> json_items;
            if (!vision_dump_dir.empty()) std::filesystem::create_directories(vision_dump_dir);
            for (const auto& cs : cases) {
                M5DecodedImage img;
                img.width = cs.w;
                img.height = cs.h;
                img.rgb.resize(size_t(cs.w) * size_t(cs.h) * 3u);
                for (int y = 0; y < cs.h; ++y) {
                    for (int x = 0; x < cs.w; ++x) {
                        const bool cb = (((x / 28) + (y / 28)) & 1) != 0;
                        const size_t i = (size_t(y) * size_t(cs.w) + size_t(x)) * 3u;
                        img.rgb[i + 0] = uint8_t((x * 255) / std::max(1, cs.w - 1));
                        img.rgb[i + 1] = uint8_t((y * 255) / std::max(1, cs.h - 1));
                        img.rgb[i + 2] = cb ? 220u : 35u;
                    }
                }
                uint8_t in_sha[32]{};
                m5_sha256(img.rgb.data(), img.rgb.size(), in_sha);
                M5PreprocessedImage prep;
                std::string err;
                int st = 0;
                if (!m5_preprocess_pixtral_rgb(img, in_sha, 1024, prep, err, st)) {
                    std::fprintf(stderr, "[m5_vision] FAIL preprocess %s: %s\n", cs.name, err.c_str());
                    return 1;
                }
                M5VisionEncodeOutput o1, o2, o3;
                vis.encode_preprocessed_hpu(prep, o1);
                const double cold_ms = o1.hpu_ms;
                vis.encode_preprocessed_hpu(prep, o2);
                vis.encode_preprocessed_hpu(prep, o3);
                const double warm_ms = std::min(o2.hpu_ms, o3.hpu_ms);
                const bool det = (o1.span_bf16 == o2.span_bf16) && (o1.span_bf16 == o3.span_bf16);
                bool fin = true;
                for (uint16_t b : o1.span_bf16) {
                    uint32_t u = uint32_t(b) << 16;
                    float fv = 0.0f;
                    std::memcpy(&fv, &u, 4);
                    if (!std::isfinite(fv)) { fin = false; break; }
                }
                vis.insert_cache(in_sha, 1024, o1);
                M5VisionEncodeOutput oc;
                const auto tc0 = std::chrono::steady_clock::now();
                const bool hit = vis.lookup_cache(in_sha, 1024, oc);
                const double lru_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
                const bool ok = det && fin && hit && (oc.span_bf16 == o1.span_bf16) && (lru_ms < 5.0);
                if (!ok) all_ok = false;
                const double cp_cur = double(eng.hbm_budget().code_pool_used_bytes) / double(1ull << 20);
                std::printf("[m5_vision] %-7s %4dx%-4d n_vit=%4d n_pad=%4d grid=%2dx%-2d n_tok=%4d "
                            "cold=%.2fms warm=%.2fms lru=%.3fms cp=%.2fMiB finite=%s det=%s hit=%s\n",
                            cs.name, cs.w, cs.h, prep.n_vit, prep.n_pad,
                            prep.plan.n_llm_h, prep.plan.n_llm_w, prep.plan.n_tokens,
                            cold_ms, warm_ms, lru_ms, cp_cur,
                            fin ? "YES" : "NO", det ? "YES" : "NO", hit ? "YES" : "NO");
                if (!vision_dump_dir.empty()) {
                    auto wr = [](const std::string& path, const void* ptr, size_t nb) {
                        std::ofstream ofs(path, std::ios::binary);
                        if (!ofs) throw std::runtime_error("cannot write: " + path);
                        ofs.write(static_cast<const char*>(ptr), std::streamsize(nb));
                    };
                    const std::string pfx = vision_dump_dir + "/" + cs.name;
                    wr(pfx + "_patches_bf16.bin", prep.patches_bf16.data(), prep.patches_bf16.size() * 2);
                    wr(pfx + "_cos_f32.bin", prep.cos_f32.data(), prep.cos_f32.size() * 4);
                    wr(pfx + "_sin_f32.bin", prep.sin_f32.data(), prep.sin_f32.size() * 4);
                    wr(pfx + "_hpu_span_bf16.bin", o1.span_bf16.data(), o1.span_bf16.size() * 2);
                    std::ostringstream os;
                    os << "    {\"name\":\"" << cs.name << "\",\"width\":" << cs.w << ",\"height\":" << cs.h
                       << ",\"n_vit\":" << prep.n_vit << ",\"n_pad\":" << prep.n_pad
                       << ",\"n_llm_h\":" << prep.plan.n_llm_h << ",\"n_llm_w\":" << prep.plan.n_llm_w
                       << ",\"n_vit_h\":" << prep.plan.n_vit_h << ",\"n_vit_w\":" << prep.plan.n_vit_w
                       << ",\"best_height\":" << prep.plan.best_height << ",\"best_width\":" << prep.plan.best_width
                       << ",\"n_tokens\":" << prep.plan.n_tokens
                       << ",\"span_sha256_hex\":\"" << o1.span_sha256_hex << "\"}";
                    json_items.push_back(os.str());
                }
            }
            if (!vision_dump_dir.empty()) {
                std::ofstream mf(vision_dump_dir + "/manifest.json");
                mf << "{\n  \"cases\": [\n";
                for (size_t i = 0; i < json_items.size(); ++i) {
                    mf << json_items[i] << (i + 1 < json_items.size() ? ",\n" : "\n");
                }
                mf << "  ]\n}\n";
            }
            const double cp_end = double(eng.hbm_budget().code_pool_used_bytes) / double(1ull << 20);
            std::printf("[m5_vision] DONE: status=%s cp_delta=%.2f MiB cp_end=%.2f MiB\n",
                        all_ok ? "PASS" : "FAIL",
                        double(eng.hbm_budget().code_pool_used_bytes - cp0) / double(1ull << 20),
                        cp_end);
            std::fflush(stdout);
            return all_ok ? 0 : 1;
        }

        if (test_topk) {
            const bool ok = eng.test_topk();
            if (coord) coord->barrier();
            std::fflush(stdout);
            return ok ? 0 : 1;
        }
        if (test_sram_moe) {
            const bool ok = eng.test_sram_moe();
            if (coord) coord->barrier();
            std::fflush(stdout);
            return ok ? 0 : 1;
        }
        if (test_gdp_wy) {
            const bool ok = eng.test_gdp_wy();
            if (coord) coord->barrier();
            std::fflush(stdout);
            return ok ? 0 : 1;
        }
        if (test_p54) {
            const bool ok = eng.test_p54();
            if (coord) coord->barrier();
            std::fflush(stdout);
            return ok ? 0 : 1;
        }
        if (test_p02) {
            const bool ok = eng.test_p02();
            if (coord) coord->barrier();
            std::fflush(stdout);
            return ok ? 0 : 1;
        }

        // ---- Wave P1.4b: Batched MTP-3 parity test (B=2,4,5 + dynamic shrinkage) ----
        if (test_mtp_batch) {
            if (!eng.has_mtp()) {
                if (is_r0) std::printf("[mtp_batch] SKIP: model has no MTP weights\n");
                return 0;
            }
            static const char* kPrompts[5] = {
                "The capital of France is",
                "Write a concise Python function to compute Fibonacci numbers:",
                "Explain why the sky appears blue during the day in three sentences.",
                "A train travels 180 kilometers in 2 hours and 15 minutes. Its average speed is",
                "In distributed systems, consensus protocols like Raft guarantee safety by",
            };
            constexpr int kGenN = 32;
            std::array<std::vector<int32_t>, 5> p_ids;
            std::array<std::vector<int32_t>, 5> ref_ids;
            std::array<int32_t, 5> p0_arr{};
            for (int i = 0; i < 5; ++i) {
                p_ids[size_t(i)] = tok.encode(kPrompts[i], /*parse_special=*/true);
                if (tok.bos_id() >= 0 && (p_ids[size_t(i)].empty() || p_ids[size_t(i)].front() != tok.bos_id())) {
                    p_ids[size_t(i)].insert(p_ids[size_t(i)].begin(), tok.bos_id());
                }
                eng.reset_slot(0u);
                int32_t p0 = -1;
                eng.prefill_slot(0u, p_ids[size_t(i)], &p0);
                p0_arr[size_t(i)] = p0;
                ref_ids[size_t(i)].push_back(p0);
                int32_t cur = p0;
                for (int st = 1; st < kGenN; ++st) {
                    uint32_t s = 0u;
                    std::vector<int32_t> nx;
                    eng.decode_batch(std::span<const uint32_t>(&s, 1),
                                     std::span<const int32_t>(&cur, 1), &nx, nullptr);
                    cur = nx[0];
                    ref_ids[size_t(i)].push_back(cur);
                }
            }
            if (coord) coord->barrier();

            int any_fail = 0;
            for (uint32_t B : {2u, 4u, 5u}) {
                std::vector<std::vector<int32_t>> got(B);
                std::vector<int32_t> cur(B);
                for (uint32_t i = 0; i < B; ++i) {
                    eng.reset_slot(i);
                    int32_t p0 = -1;
                    eng.prefill_slot(i, p_ids[i], &p0);
                    got[i].push_back(p0);
                    cur[i] = p0;
                }
                uint64_t steps = 0, drafted = 0, acc_bonus = 0, emitted_tot = 0;
                const auto tb0 = std::chrono::steady_clock::now();
                for (;;) {
                    std::vector<uint32_t> act_sl, act_idx, act_rem;
                    std::vector<int32_t> act_tok;
                    for (uint32_t i = 0; i < B; ++i) {
                        const int rem = kGenN - int(got[i].size());
                        if (rem <= 0) continue;
                        if (rem == 1) {
                            std::vector<int32_t> nx;
                            eng.decode_batch(std::span<const uint32_t>(&i, 1),
                                             std::span<const int32_t>(&cur[i], 1), &nx, nullptr);
                            got[i].push_back(nx[0]);
                            cur[i] = nx[0];
                            continue;
                        }
                        act_sl.push_back(i);
                        act_idx.push_back(i);
                        act_tok.push_back(cur[i]);
                        act_rem.push_back(uint32_t(rem));
                    }
                    if (act_sl.empty()) break;
                    std::vector<std::vector<int32_t>> bursts;
                    uint32_t d = 0, a = 0;
                    eng.decode_mtp_batch(act_sl, act_tok, act_rem, bursts, &d, &a);
                    steps += act_sl.size();
                    drafted += d;
                    acc_bonus += a;
                    for (size_t k = 0; k < act_sl.size(); ++k) {
                        const uint32_t idx = act_idx[k];
                        for (int32_t tk : bursts[k]) {
                            if (int(got[idx].size()) < kGenN) got[idx].push_back(tk);
                        }
                        cur[idx] = got[idx].back();
                        emitted_tot += bursts[k].size();
                    }
                }
                const auto tb1 = std::chrono::steady_clock::now();
                const double ms = std::chrono::duration<double, std::milli>(tb1 - tb0).count();
                const double eff_tps = (ms > 0.0) ? (1000.0 * double(emitted_tot) / ms) : 0.0;
                const double mean_acc = (steps > 0) ? (double(emitted_tot) / double(steps)) : 1.0;

                int mismatches = 0;
                int first_slot = -1, first_pos = -1, first_ref = 0, first_got = 0;
                for (uint32_t i = 0; i < B; ++i) {
                    const size_t n = std::min(got[i].size(), ref_ids[i].size());
                    if (got[i].size() != ref_ids[i].size()) ++mismatches;
                    for (size_t p = 0; p < n; ++p) {
                        if (got[i][p] != ref_ids[i][p]) {
                            if (first_slot < 0) {
                                first_slot = int(i); first_pos = int(p);
                                first_ref = ref_ids[i][p]; first_got = got[i][p];
                            }
                            ++mismatches;
                            break;
                        }
                    }
                }
                if (mismatches > 0) any_fail = 1;
                if (is_r0) {
                    std::printf("[mtp_batch] B=%u: %s mismatches=%d eff=%.2f tok/s mean_accept=%.3f ms=%.1f",
                                B, mismatches == 0 ? "PASS" : "FAIL", mismatches, eff_tps, mean_acc, ms);
                    if (first_slot >= 0) {
                        std::printf(" (first slot=%d pos=%d ref=%d got=%d)",
                                    first_slot, first_pos, first_ref, first_got);
                    }
                    std::printf("\n");
                }
                if (coord) coord->barrier();
            }
            const auto hb = eng.hbm_budget();
            if (is_r0) {
                std::printf("[mtp_batch] post: code_pool=%.2f MiB | weights=%.2f GiB | free=%.2f/%.2f GiB\n",
                            double(hb.code_pool_used_bytes) / (1024.0 * 1024.0),
                            double(hb.weights_bytes) / (1024.0 * 1024.0 * 1024.0),
                            double(hb.synapse_free_bytes) / (1024.0 * 1024.0 * 1024.0),
                            double(hb.synapse_total_bytes) / (1024.0 * 1024.0 * 1024.0));
            }
            if (coord) coord->barrier();
            return any_fail;
        }

        // ---- Wave P0: 50 MHz DEVICE_TICK Gantt profiling harness (--profile-m5) ----
        if (profile_m5) {
            constexpr double kDefaultMhz = 49.97681;
            if (!profile_dsa_only) {
                eng.enable_device_tick_profiler(262144u);
                eng.set_device_tick_mhz(kDefaultMhz);
            }
            const double mhz = kDefaultMhz;
            uint32_t total_dropped = 0u;

            auto build_prompt = [&](size_t n) {
                std::vector<int32_t> out;
                out.reserve(n);
                if (prompt_ids.empty()) return out;
                const bool has_bos = (tok.bos_id() >= 0 && prompt_ids.front() == tok.bos_id());
                const size_t body = has_bos ? (prompt_ids.size() - 1u) : prompt_ids.size();
                for (size_t i = 0; i < n; ++i) {
                    if (i == 0u || body == 0u) {
                        out.push_back(prompt_ids[0]);
                    } else {
                        const size_t base = has_bos ? 1u : 0u;
                        out.push_back(prompt_ids[base + ((i - 1u) % body)]);
                    }
                }
                return out;
            };

            auto dump_and_print = [&](const std::string& kind, const std::string& label,
                                      const std::vector<DirectTickEvent>& evs, double host_ms,
                                      uint32_t dropped) {
                const std::string path = profile_out + "_" + kind + "_r" + std::to_string(rank) + ".csv";
                write_tick_csv(path, rank, mhz, host_ms, evs);
                if (is_r0) print_m5_gantt(label, mhz, host_ms, dropped, evs);
            };

            if (profile_dsa_only) {
                const uint64_t need_cap = uint64_t(profile_pos) + 256ull;
                if (eng.kv_cap() < need_cap) {
                    if (is_r0) {
                        std::printf("[M5_PROF_WARN] --profile-dsa-only requires kv_cap >= %llu (got %u)\n",
                                    static_cast<unsigned long long>(need_cap), eng.kv_cap());
                    }
                    if (coord) coord->barrier();
                    return 1;
                }
                eng.enable_device_tick_profiler(262144u);
                eng.set_device_tick_mhz(kDefaultMhz);
                const std::vector<int32_t> long_prompt = build_prompt(profile_pos);
                eng.reset_slot(0u);
                int32_t p0 = -1;
                eng.prefill_slot(0u, long_prompt, &p0);
                if (coord) coord->barrier();

                // Capture DSA T=128, T=512, T=2048, and T=4096 at pos = profile_pos.
                for (uint32_t pf_T : {128u, 512u, 2048u, 4096u}) {
                    if (pf_T > 128u && uint64_t(eng.kv_cap()) < uint64_t(profile_pos) + uint64_t(pf_T) + 256ull) continue;
                    const std::vector<int32_t> chunk = build_prompt(pf_T);
                    if (pf_T > 128u) {
                        eng.reset_slot(0u);
                        eng.prefill_slot(0u, long_prompt, &p0);
                    }
                    eng.set_prefill_tick_capture(true);
                    const auto tp0 = std::chrono::steady_clock::now();
                    eng.prefill_slot(0u, chunk, &p0);
                    const auto tp1 = std::chrono::steady_clock::now();
                    eng.set_prefill_tick_capture(false);
                    const double pf_wall_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
                    const std::vector<DirectTickEvent> evs = eng.last_pf_tick_events();
                    const double chunk_ms = eng.last_pf_tick_chunk_ms();
                    const uint32_t pf_drop = eng.device_tick_dropped();
                    total_dropped += pf_drop;
                    const std::string lbl = "DSA_PF" + std::to_string(pf_T) + "_pos" + std::to_string(profile_pos);
                    if (is_r0) {
                        std::printf("[M5_%s] chunk_T=%u pos0=%u chunk_ms=%.3f wall_ms=%.3f ev=%zu drop=%u\n",
                                    lbl.c_str(), eng.last_pf_tick_chunk_T(), eng.last_pf_tick_chunk_pos0(),
                                    chunk_ms, pf_wall_ms, evs.size(), pf_drop);
                    }
                    dump_and_print("dsa_pf" + std::to_string(pf_T) + "_pos" + std::to_string(profile_pos),
                                   lbl, evs, chunk_ms, pf_drop);

                    // Clean unprofiled wall time (zero rebind_tick_slots PDMA overhead) + per-rank sram_moe host split.
                    if (uint64_t(eng.slot_position(0u)) + uint64_t(pf_T) + 256ull <= uint64_t(eng.kv_cap())) {
                        const uint32_t unprof_pos0 = eng.slot_position(0u);
                        if (coord) coord->barrier();
                        eng.set_sram_moe_host_stats_enabled(true);
                        eng.reset_sram_moe_host_stats();
                        const auto tu0 = std::chrono::steady_clock::now();
                        eng.prefill_slot(0u, chunk, &p0);
                        const auto tu1 = std::chrono::steady_clock::now();
                        const auto hs = eng.sram_moe_host_stats();
                        eng.set_sram_moe_host_stats_enabled(false);
                        if (coord) coord->barrier();
                        const double unprof_ms = std::chrono::duration<double, std::milli>(tu1 - tu0).count();
                        if (is_r0) {
                            std::printf("[M5_DSA_PF%u_pos%u_UNPROFILED] chunk_T=%u pos0=%u unprof_ms=%.3f\n",
                                        pf_T, profile_pos, pf_T, unprof_pos0, unprof_ms);
                        }
                        if (hs.commit_calls > 0) {
                            const double dc = double(std::max<uint64_t>(1u, hs.d2h_calls));
                            const double pc = double(std::max<uint64_t>(1u, hs.prep_calls));
                            const double cc = double(std::max<uint64_t>(1u, hs.commit_calls));
                            std::printf("[M5_SRAM_HOST_STATS r=%d label=PF%u_pos%u] cpu=%d wall_ms=%.3f "
                                        "d2h_n=%llu d2h_us=%.1f/L(%.1fKB) "
                                        "prep_n=%llu(ovl=%llu) prep_us=%.1f/L(dyn=%.1f/L) "
                                        "commit_n=%llu commit_us=%.1f/L(memcpy=%.1f/L submit_wait=%.1f/L) "
                                        "bytes/L(host=%.1fKB devva=%.1fKB dirty=%.1fKB xfers_max=%llu) "
                                        "max(n_act=%u m_pad=%u waves=%u)\n",
                                        rank, pf_T, unprof_pos0, hs.last_cpu, unprof_ms,
                                        (unsigned long long)hs.d2h_calls, hs.d2h_us / dc, hs.d2h_bytes / dc / 1024.0,
                                        (unsigned long long)hs.prep_calls, (unsigned long long)hs.prep_overlapped_calls,
                                        hs.prep_us / pc, hs.prep_dyn_us / pc,
                                        (unsigned long long)hs.commit_calls, hs.commit_us / cc,
                                        hs.pdma_memcpy_us / cc, hs.pdma_submit_wait_us / cc,
                                        hs.pdma_host_bytes / cc / 1024.0, hs.pdma_devva_bytes / cc / 1024.0,
                                        hs.pdma_dirty_bytes / cc / 1024.0, (unsigned long long)hs.pdma_max_xfers,
                                        hs.max_n_act, hs.max_m_pad, hs.max_waves);
                            std::fflush(stdout);
                        }
                    }
                }

                // Optional long-context MTP-3 verify tick capture (before B=1 decode capture).
                if (use_mtp && eng.has_mtp()) {
                    std::vector<int32_t> burst;
                    eng.decode_mtp_step(0u, p0, 4u, burst);
                    const int32_t cur_mtp = burst.empty() ? p0 : burst.back();
                    if (coord) coord->barrier();
                    eng.reset_device_tick_buffer();
                    if (coord) coord->barrier();
                    M5MtpTickBreakdown mtp_ticks;
                    uint32_t drafted = 0u, accepted = 0u;
                    const auto tm0 = std::chrono::steady_clock::now();
                    eng.decode_mtp_step(0u, cur_mtp, 4u, burst, &drafted, &accepted, &mtp_ticks);
                    const double step_wall_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - tm0).count();
                    total_dropped += mtp_ticks.dropped_ticks;
                    double draft_ms = 0.0;
                    for (double dh : mtp_ticks.draft_host_ms) draft_ms += dh;
                    dump_and_print("dsa_mtp_verify_pos" + std::to_string(profile_pos),
                                   "DSA_MTP_VERIFY_pos" + std::to_string(profile_pos),
                                   mtp_ticks.verify_events, mtp_ticks.verify_host_ms, mtp_ticks.dropped_ticks);
                    if (is_r0) {
                        std::printf("[M5_DSA_MTP3_pos%u] draft_ms=%.3f verify_ms=%.3f kvsync_ms=%.3f step_ms=%.3f accepted=%u drafted=%u dropped=%u\n",
                                    profile_pos, draft_ms, mtp_ticks.verify_host_ms, mtp_ticks.kvsync_host_ms,
                                    step_wall_ms, mtp_ticks.accepted_tokens, drafted, mtp_ticks.dropped_ticks);
                    }
                    p0 = burst.empty() ? cur_mtp : burst.back();
                }

                // Warmup 1 B=1 decode step at pos = profile_pos + 128, then capture 1 clean step.
                std::vector<uint32_t> s1{0u};
                std::vector<int32_t> cur{p0};
                {
                    std::vector<int32_t> nx;
                    eng.decode_batch(s1, cur, &nx);
                    cur = std::move(nx);
                }
                if (coord) coord->barrier();
                eng.reset_device_tick_buffer();
                if (coord) coord->barrier();
                const auto td0 = std::chrono::steady_clock::now();
                {
                    std::vector<int32_t> nx;
                    eng.decode_batch(s1, cur, &nx);
                    cur = std::move(nx);
                }
                const auto td1 = std::chrono::steady_clock::now();
                const double dec_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
                const std::vector<DirectTickEvent> dec_evs = eng.collect_device_ticks();
                const uint32_t dec_drop = eng.device_tick_dropped();
                total_dropped += dec_drop;
                dump_and_print("dsa_dec_b1_pos" + std::to_string(profile_pos),
                               "DSA_DEC_B1_pos" + std::to_string(profile_pos),
                               dec_evs, dec_ms, dec_drop);

                const auto hb = eng.hbm_budget();
                if (is_r0) {
                    std::printf("[M5_DSA_PROF_DONE] total_dropped=%u | code_pool=%.2f MiB | free=%.2f/%.2f GiB\n",
                                total_dropped,
                                double(hb.code_pool_used_bytes) / (1024.0 * 1024.0),
                                double(hb.synapse_free_bytes) / (1024.0 * 1024.0 * 1024.0),
                                double(hb.synapse_total_bytes) / (1024.0 * 1024.0 * 1024.0));
                }
                if (coord) coord->barrier();
                std::fflush(stdout);
                return 0;
            }

            // (a) Live 50 MHz calibration against CLOCK_MONOTONIC across a 25 ms sleep.
            {
                eng.reset_slot(0u);
                int32_t p0 = -1;
                eng.prefill_slot(0u, prompt_ids, &p0);
                std::vector<uint32_t> s1{0u};
                std::vector<int32_t> cur{p0};
                for (int w = 0; w < 2; ++w) {
                    std::vector<int32_t> nx;
                    eng.decode_batch(s1, cur, &nx);
                    cur = std::move(nx);
                }
                if (coord) coord->barrier();
                eng.reset_device_tick_buffer();
                if (coord) coord->barrier();
                {
                    std::vector<int32_t> nx;
                    eng.decode_batch(s1, cur, &nx);
                    cur = std::move(nx);
                }
                const std::vector<DirectTickEvent> ev1 = eng.collect_device_ticks();
                const auto t1 = std::chrono::steady_clock::now();
                std::this_thread::sleep_for(std::chrono::milliseconds(25));
                if (coord) coord->barrier();
                eng.reset_device_tick_buffer();
                if (coord) coord->barrier();
                {
                    std::vector<int32_t> nx;
                    eng.decode_batch(s1, cur, &nx);
                    cur = std::move(nx);
                }
                const std::vector<DirectTickEvent> ev2 = eng.collect_device_ticks();
                const auto t2 = std::chrono::steady_clock::now();
                const double dt_us = std::chrono::duration<double, std::micro>(t2 - t1).count();
                double live_mhz = 0.0;
                if (!ev1.empty() && !ev2.empty() && dt_us > 1000.0) {
                    live_mhz = double(int32_t(ev2[0].t_start_min - ev1[0].t_start_min)) / dt_us;
                }
                const bool live_ok = std::isfinite(live_mhz) && live_mhz >= 45.0 && live_mhz <= 55.0;
                const uint32_t cal_drop = eng.device_tick_dropped();
                total_dropped += cal_drop;
                if (is_r0) {
                    std::printf("[M5_CAL r=0] default_mhz=%.5f live_est=%.3f MHz (in_range=%d dt_us=%.1f ev1=%zu ev2=%zu dropped=%u) -> using %.5f\n",
                                kDefaultMhz, live_mhz, live_ok ? 1 : 0, dt_us, ev1.size(), ev2.size(), cal_drop, mhz);
                }
            }

            // (b) Prefill T=128 and T=512 at pos0=0 (dense MQA path).
            for (uint32_t pf_T : {128u, 512u}) {
                const std::vector<int32_t> pf_tok = build_prompt(pf_T);
                eng.reset_slot(0u);
                int32_t p0 = -1;
                eng.set_prefill_tick_capture(true);
                const auto tp0 = std::chrono::steady_clock::now();
                eng.prefill_slot(0u, pf_tok, &p0);
                const auto tp1 = std::chrono::steady_clock::now();
                eng.set_prefill_tick_capture(false);
                const double pf_wall_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
                const std::vector<DirectTickEvent> evs = eng.last_pf_tick_events();
                const double chunk_ms = eng.last_pf_tick_chunk_ms();
                const uint32_t dropped = eng.device_tick_dropped();
                total_dropped += dropped;
                const std::string lbl = "PF" + std::to_string(pf_T) + "_pos0";
                if (is_r0) {
                    const auto hb_pf = eng.hbm_budget();
                    std::printf("[M5_%s] chunk_T=%u pos0=%u chunk_ms=%.3f wall_ms=%.3f ev=%zu drop=%u code_pool=%.2f MiB\n",
                                lbl.c_str(), eng.last_pf_tick_chunk_T(), eng.last_pf_tick_chunk_pos0(),
                                chunk_ms, pf_wall_ms, evs.size(), dropped,
                                double(hb_pf.code_pool_used_bytes) / (1024.0 * 1024.0));
                }
                dump_and_print("pf" + std::to_string(pf_T) + "_pos0", lbl, evs, chunk_ms, dropped);
            }

            // (c) Decode B=1, 4, 8 at short context.
            for (uint32_t B : {1u, 4u, 8u}) {
                std::vector<uint32_t> sls(B);
                std::vector<int32_t> cur_toks(B, -1);
                for (uint32_t i = 0; i < B; ++i) {
                    eng.reset_slot(i);
                    int32_t p0 = -1;
                    eng.prefill_slot(i, prompt_ids, &p0);
                    sls[i] = i;
                    cur_toks[i] = p0;
                }
                for (int w = 0; w < 2; ++w) {
                    std::vector<int32_t> nx;
                    eng.decode_batch(sls, cur_toks, &nx);
                    cur_toks = std::move(nx);
                }
                // Profiler-ON steady-state timing (overhead comparison vs profiler-OFF bench).
                const int prof_steps = (bench_steps > 0) ? bench_steps : 16;
                if (coord) coord->barrier();
                eng.reset_device_tick_buffer();
                if (coord) coord->barrier();
                const auto tt0 = std::chrono::steady_clock::now();
                for (int st = 0; st < prof_steps; ++st) {
                    std::vector<int32_t> nx;
                    eng.decode_batch(sls, cur_toks, &nx);
                    cur_toks = std::move(nx);
                }
                const auto tt1 = std::chrono::steady_clock::now();
                const double prof_ms_step =
                    std::chrono::duration<double, std::milli>(tt1 - tt0).count() / double(prof_steps);
                const uint32_t prof_drop = eng.device_tick_dropped();
                total_dropped += prof_drop;
                if (is_r0) {
                    std::printf("[M5_PROF_OVERHEAD] B=%u profiler_ON %.3f ms/step (%d steps, dropped=%u)\n",
                                B, prof_ms_step, prof_steps, prof_drop);
                }
                // Single-step Gantt capture.
                if (coord) coord->barrier();
                eng.reset_device_tick_buffer();
                if (coord) coord->barrier();
                const auto td0 = std::chrono::steady_clock::now();
                {
                    std::vector<int32_t> nx;
                    eng.decode_batch(sls, cur_toks, &nx);
                    cur_toks = std::move(nx);
                }
                const auto td1 = std::chrono::steady_clock::now();
                const double dec_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
                const std::vector<DirectTickEvent> evs = eng.collect_device_ticks();
                const uint32_t dropped = eng.device_tick_dropped();
                total_dropped += dropped;
                dump_and_print("dec_b" + std::to_string(B) + "_short",
                               "DEC_B" + std::to_string(B) + "_short", evs, dec_ms, dropped);
            }

            // (d) MTP-3 full step at short context (draft / verify T=4 / kvsync).
            if (eng.has_mtp()) {
                eng.reset_slot(0u);
                int32_t p0 = -1;
                eng.prefill_slot(0u, prompt_ids, &p0);
                std::vector<int32_t> burst;
                eng.decode_mtp_step(0u, p0, 4u, burst);  // warmup: prepares & caches the MTP chain
                const int32_t cur = burst.empty() ? p0 : burst.back();
                if (coord) coord->barrier();
                eng.reset_device_tick_buffer();
                if (coord) coord->barrier();
                M5MtpTickBreakdown mtp_ticks;
                uint32_t drafted = 0u, accepted = 0u;
                const auto tm0 = std::chrono::steady_clock::now();
                eng.decode_mtp_step(0u, cur, 4u, burst, &drafted, &accepted, &mtp_ticks);
                const auto tm1 = std::chrono::steady_clock::now();
                const double step_wall_ms = std::chrono::duration<double, std::milli>(tm1 - tm0).count();
                total_dropped += mtp_ticks.dropped_ticks;
                double draft_total_ms = 0.0;
                for (size_t i = 0; i < mtp_ticks.draft_events.size(); ++i) {
                    const double dh = (i < mtp_ticks.draft_host_ms.size()) ? mtp_ticks.draft_host_ms[i] : 0.0;
                    draft_total_ms += dh;
                    dump_and_print("mtp_draft" + std::to_string(i), "MTP_DRAFT" + std::to_string(i),
                                   mtp_ticks.draft_events[i], dh, mtp_ticks.dropped_ticks);
                }
                dump_and_print("mtp_verify_t4", "MTP_VERIFY_T4", mtp_ticks.verify_events,
                               mtp_ticks.verify_host_ms, mtp_ticks.dropped_ticks);
                if (!mtp_ticks.kvsync_events.empty()) {
                    dump_and_print("mtp_kvsync", "MTP_KVSYNC", mtp_ticks.kvsync_events,
                                   mtp_ticks.kvsync_host_ms, mtp_ticks.dropped_ticks);
                }
                const double step_total_ms = draft_total_ms + mtp_ticks.verify_host_ms + mtp_ticks.kvsync_host_ms;
                if (is_r0) {
                    std::printf("[M5_MTP3_SUMMARY] draft_total_ms=%.3f verify_host_ms=%.3f kvsync_host_ms=%.3f step_total_ms=%.3f wall_ms=%.3f accepted_tokens=%u drafted=%u out_accepted=%u dropped_ticks=%u\n",
                                draft_total_ms, mtp_ticks.verify_host_ms, mtp_ticks.kvsync_host_ms,
                                step_total_ms, step_wall_ms, mtp_ticks.accepted_tokens, drafted, accepted,
                                mtp_ticks.dropped_ticks);
                }
            }

            // (e) DSA active-path profiling at pos = profile_pos.
            const uint64_t need_cap = uint64_t(profile_pos) + 256ull;
            if (uint64_t(eng.kv_cap()) >= need_cap) {
                const std::vector<int32_t> long_prompt = build_prompt(size_t(profile_pos));
                eng.reset_slot(0u);
                int32_t p0 = -1;
                eng.prefill_slot(0u, long_prompt, &p0);  // capture OFF for the long prefix
                // Capture DSA T=128 and T=512 at pos = profile_pos.
                for (uint32_t pf_T : {128u, 512u}) {
                    if (pf_T == 512u && uint64_t(eng.kv_cap()) < uint64_t(profile_pos) + 1024ull) continue;
                    if (pf_T == 512u) {
                        eng.reset_slot(0u);
                        eng.prefill_slot(0u, long_prompt, &p0);
                    }
                    const std::vector<int32_t> chunk = build_prompt(pf_T);
                    eng.set_prefill_tick_capture(true);
                    const auto tp0 = std::chrono::steady_clock::now();
                    eng.prefill_slot(0u, chunk, &p0);
                    const auto tp1 = std::chrono::steady_clock::now();
                    eng.set_prefill_tick_capture(false);
                    const double pf_wall_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
                    const std::vector<DirectTickEvent> pf_evs = eng.last_pf_tick_events();
                    const double chunk_ms = eng.last_pf_tick_chunk_ms();
                    const uint32_t pf_drop = eng.device_tick_dropped();
                    total_dropped += pf_drop;
                    const std::string lbl = "PF" + std::to_string(pf_T) + "_pos" + std::to_string(profile_pos);
                    if (is_r0) {
                        const auto hb_pf = eng.hbm_budget();
                        std::printf("[M5_%s] chunk_T=%u pos0=%u chunk_ms=%.3f wall_ms=%.3f ev=%zu drop=%u code_pool=%.2f MiB\n",
                                    lbl.c_str(), eng.last_pf_tick_chunk_T(), eng.last_pf_tick_chunk_pos0(),
                                    chunk_ms, pf_wall_ms, pf_evs.size(), pf_drop,
                                    double(hb_pf.code_pool_used_bytes) / (1024.0 * 1024.0));
                    }
                    dump_and_print("pf" + std::to_string(pf_T) + "_pos" + std::to_string(profile_pos),
                                   lbl, pf_evs, chunk_ms, pf_drop);
                }

                // Warmup 1 B=1 decode step at pos = profile_pos + 128, then capture 1 step.
                std::vector<uint32_t> s1{0u};
                std::vector<int32_t> cur{p0};
                {
                    std::vector<int32_t> nx;
                    eng.decode_batch(s1, cur, &nx);
                    cur = std::move(nx);
                }
                if (coord) coord->barrier();
                eng.reset_device_tick_buffer();
                if (coord) coord->barrier();
                const auto td0 = std::chrono::steady_clock::now();
                {
                    std::vector<int32_t> nx;
                    eng.decode_batch(s1, cur, &nx);
                    cur = std::move(nx);
                }
                const auto td1 = std::chrono::steady_clock::now();
                const double dec_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
                const std::vector<DirectTickEvent> dec_evs = eng.collect_device_ticks();
                const uint32_t dec_drop = eng.device_tick_dropped();
                total_dropped += dec_drop;
                dump_and_print("dec_b1_pos" + std::to_string(profile_pos),
                               "DEC_B1_pos" + std::to_string(profile_pos),
                               dec_evs, dec_ms, dec_drop);
            } else if (is_r0) {
                std::printf("[M5_PROF_WARN] skipping DSA active-path profiling: kv_cap=%u < profile_pos+256=%llu (use --kv-cap >= %llu)\n",
                            eng.kv_cap(), static_cast<unsigned long long>(need_cap),
                            static_cast<unsigned long long>(need_cap));
            }

            // (f) Summary.
            const auto hb = eng.hbm_budget();
            if (is_r0) {
                std::printf("[M5_PROF_DONE] total_dropped=%u | code_pool=%.2f MiB | weights=%.2f GiB | kv=%.2f GiB | free=%.2f/%.2f GiB\n",
                            total_dropped,
                            double(hb.code_pool_used_bytes) / (1024.0 * 1024.0),
                            double(hb.weights_bytes) / (1024.0 * 1024.0 * 1024.0),
                            double(hb.kv_fix_bytes) / (1024.0 * 1024.0 * 1024.0),
                            double(hb.synapse_free_bytes) / (1024.0 * 1024.0 * 1024.0),
                            double(hb.synapse_total_bytes) / (1024.0 * 1024.0 * 1024.0));
            }
            if (coord) coord->barrier();
            std::fflush(stdout);
            return 0;
        }

        // 1. Prefill + optional full 40-block dump for Golden Oracle parity check
        int32_t pred0 = -1;
        M5BlockDump dump;
        const bool do_dump = !dump_dir.empty();
        eng.reset_slot(0);
        const auto tp0 = std::chrono::steady_clock::now();
        eng.prefill_slot(0, prompt_ids, &pred0, nullptr, do_dump ? &dump : nullptr);
        const auto tp1 = std::chrono::steady_clock::now();
        const double pf_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
        if (is_r0) {
            std::printf("[m5_test] prefill %zu tok in %.2f ms -> pred0=%d (%s)\n",
                        prompt_ids.size(), pf_ms, pred0, tok.decode(std::span<const int32_t>(&pred0, 1)).c_str());
        }

        if (do_dump && is_r0) {
            std::filesystem::create_directories(dump_dir);
            for (size_t b = 0; b < dump.block_traces.size(); ++b) {
                write_f32_bin(dump_dir + "/block_" + std::to_string(b) + ".bin", dump.block_traces[b]);
            }
            write_f32_bin(dump_dir + "/h_final.bin", dump.h_final);
            write_f32_bin(dump_dir + "/last_logits.bin", dump.last_logits);
            std::printf("[m5_test] dumped %zu blocks + h_final + last_logits to %s\n",
                        dump.block_traces.size(), dump_dir.c_str());
        }
        if (coord) coord->barrier();

        // 1b. Optional MTP-1 oracle parity dump
        if (use_mtp && eng.has_mtp()) {
            std::vector<float> mtp1_logits;
            eng.eval_mtp1_oracle(prompt_ids, pred0, mtp1_logits);
            if (is_r0) {
                int32_t m_top1 = 0;
                float m_bv = mtp1_logits[0];
                for (size_t i = 1; i < mtp1_logits.size(); ++i) {
                    if (mtp1_logits[i] > m_bv) { m_bv = mtp1_logits[i]; m_top1 = int32_t(i); }
                }
                std::printf("[m5_test] MTP-1 oracle top1=%d (logit=%.4f, text=%s)\n",
                            m_top1, m_bv, tok.decode(std::span<const int32_t>(&m_top1, 1)).c_str());
                if (do_dump) {
                    std::filesystem::create_directories(dump_dir);
                    write_f32_bin(dump_dir + "/mtp1_logits.bin", mtp1_logits);
                    std::printf("[m5_test] dumped mtp1_logits.bin to %s\n", dump_dir.c_str());
                }
            }
            if (coord) coord->barrier();
        }

        // 2. Greedy decode generation (non-MTP baseline + optional exact MTP-3 comparison)
        if (gen_tokens > 0) {
            std::vector<int32_t> out_ids;
            double base_tps = 0.0;
            {
                eng.reset_slot(0);
                int32_t p0 = -1;
                eng.prefill_slot(0, prompt_ids, &p0);
                out_ids.push_back(p0);
                int32_t cur = p0;
                const auto tg0 = std::chrono::steady_clock::now();
                for (int step = 1; step < gen_tokens; ++step) {
                    uint32_t s = 0;
                    std::vector<int32_t> nx;
                    eng.decode_batch(std::span<const uint32_t>(&s, 1),
                                     std::span<const int32_t>(&cur, 1),
                                     &nx, nullptr);
                    cur = nx[0];
                    out_ids.push_back(cur);
                }
                const auto tg1 = std::chrono::steady_clock::now();
                const double dec_s = std::chrono::duration<double>(tg1 - tg0).count();
                const int dec_n = std::max(1, gen_tokens - 1);
                base_tps = double(dec_n) / dec_s;
                if (is_r0) {
                    std::printf("[m5_test] GEN %d tok (%.2f tok/s, %.2f ms/tok): %s\n",
                                gen_tokens, base_tps, 1000.0 * dec_s / double(dec_n),
                                tok.decode(out_ids).c_str());
                }
            }
            if (use_mtp && eng.has_mtp()) {
                eng.reset_slot(0);
                int32_t p0 = -1;
                eng.prefill_slot(0, prompt_ids, &p0);
                std::vector<int32_t> mtp_ids;
                mtp_ids.push_back(p0);
                int32_t cur = p0;
                uint64_t steps = 0, drafted = 0, bonus_acc = 0;
                const auto tm0 = std::chrono::steady_clock::now();
                while (int(mtp_ids.size()) < gen_tokens) {
                    const uint32_t rem = uint32_t(gen_tokens - int(mtp_ids.size()));
                    std::vector<int32_t> burst;
                    uint32_t d = 0, a = 0;
                    eng.decode_mtp_step(0u, cur, rem, burst, &d, &a);
                    steps += 1u;
                    drafted += d;
                    bonus_acc += a;
                    for (int32_t tk : burst) {
                        if (int(mtp_ids.size()) < gen_tokens) mtp_ids.push_back(tk);
                    }
                    cur = mtp_ids.back();
                }
                const auto tm1 = std::chrono::steady_clock::now();
                const double ms_tot = std::chrono::duration<double, std::milli>(tm1 - tm0).count();
                const uint64_t emitted = uint64_t(std::max(1, int(mtp_ids.size()) - 1));
                const double eff_tps = 1000.0 * double(emitted) / ms_tot;
                const double ms_step = (steps > 0) ? (ms_tot / double(steps)) : 0.0;
                const double mean_acc = (steps > 0) ? (double(emitted) / double(steps)) : 1.0;
                const double acc_rate = (drafted > 0) ? (double(bonus_acc) / double(drafted)) : 0.0;

                int first_mismatch = -1;
                for (size_t i = 0; i < out_ids.size() && i < mtp_ids.size(); ++i) {
                    if (out_ids[i] != mtp_ids[i]) { first_mismatch = int(i); break; }
                }
                if (is_r0) {
                    std::printf("[m5_test] MTP-%u GEN %zu tok: steps=%llu drafted=%llu bonus_accepted=%llu mean_accept=%.3f accept_rate=%.1f%% ms/step=%.2f eff=%.2f tok/s (%.2fx vs base) exact_match=%s",
                                eng.mtp_depth(), mtp_ids.size(),
                                (unsigned long long)steps, (unsigned long long)drafted, (unsigned long long)bonus_acc,
                                mean_acc, 100.0 * acc_rate, ms_step, eff_tps,
                                (base_tps > 0.0) ? (eff_tps / base_tps) : 0.0,
                                (first_mismatch < 0 && out_ids.size() == mtp_ids.size()) ? "YES" : "NO");
                    if (first_mismatch >= 0) {
                        std::printf(" (first_mismatch idx=%d base=%d mtp=%d)",
                                    first_mismatch, out_ids[size_t(first_mismatch)], mtp_ids[size_t(first_mismatch)]);
                    }
                    std::printf("\n");
                }
                if (coord) coord->barrier();
            }
        }

        // 3. Multi-slot batched decode benchmark (C=1,2,4,8)
        if (!bench_batch.empty() && bench_steps > 0) {
            const auto bs = parse_csv_u32(bench_batch);
            if (is_r0) {
                std::printf("[m5_test] Batched Decode Benchmark (TP=%d, BF16+MXFP4, %d steps/bucket):\n", world_size, bench_steps);
            }
            for (uint32_t B : bs) {
                if (B == 0 || B > 8) continue;
                std::vector<uint32_t> sls(B);
                std::vector<int32_t> cur_toks(B, pred0);
                for (uint32_t i = 0; i < B; ++i) {
                    eng.reset_slot(i);
                    int32_t p0 = -1;
                    eng.prefill_slot(i, prompt_ids, &p0);
                    sls[i] = i;
                    cur_toks[i] = p0;
                }
                // Warmup 2 steps
                for (int w = 0; w < 2; ++w) {
                    std::vector<int32_t> nx;
                    eng.decode_batch(sls, cur_toks, &nx);
                    cur_toks = std::move(nx);
                }
                if (coord) coord->barrier();
                const auto tb0 = std::chrono::steady_clock::now();
                for (int st = 0; st < bench_steps; ++st) {
                    std::vector<int32_t> nx;
                    eng.decode_batch(sls, cur_toks, &nx);
                    cur_toks = std::move(nx);
                }
                const auto tb1 = std::chrono::steady_clock::now();
                const double ms_tot = std::chrono::duration<double, std::milli>(tb1 - tb0).count();
                const double ms_step = ms_tot / double(bench_steps);
                const double usr_tps = 1000.0 / ms_step;
                const double agg_tps = usr_tps * double(B);
                if (is_r0) {
                    std::printf("  B=%u: %.2f ms/step | %.2f tok/s/usr | %.2f tok/s agg\n",
                                B, ms_step, usr_tps, agg_tps);
                }
            }
            const auto hb = eng.hbm_budget();
            if (is_r0) {
                std::printf("[m5_test] post-bench: code_pool=%.2f MiB | weights=%.2f GiB | kv=%.2f GiB | free=%.2f/%.2f GiB\n",
                            double(hb.code_pool_used_bytes) / (1024.0 * 1024.0),
                            double(hb.weights_bytes) / (1024.0 * 1024.0 * 1024.0),
                            double(hb.kv_fix_bytes) / (1024.0 * 1024.0 * 1024.0),
                            double(hb.synapse_free_bytes) / (1024.0 * 1024.0 * 1024.0),
                            double(hb.synapse_total_bytes) / (1024.0 * 1024.0 * 1024.0));
            }
        }
        if (coord) coord->barrier();
        std::fflush(stdout);
        return 0;
    };

    try {
        if (modules.size() == 1u) {
            return run_rank(0, 1, modules[0], nullptr);
        }
        const std::string shm_name = "/g2m_m5_test_" + std::to_string(::getpid());
        return run_multi_rank(modules, shm_name,
                              [&](int rank, int world_size, int mod_id, const std::string& shm) -> int {
                                  ShmCoord coord(shm, world_size, /*owner=*/false);
                                  try {
                                      return run_rank(rank, world_size, mod_id, &coord);
                                  } catch (const std::exception& e) {
                                      std::fprintf(stderr, "[m5_test][rank %d mod %d] FATAL: %s\n", rank, mod_id, e.what());
                                      coord.signal_error();
                                      return 1;
                                  }
                              });
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[m5_test] FATAL: %s\n", e.what());
        return 1;
    }
}
