#!/usr/bin/env python3
"""RL-P2-1 static machine gate for Route 2A Layer-2 StepFrame control plane & <=800-LOC ceiling."""

from __future__ import annotations

import argparse
import glob
import re
import sys
import tempfile
from pathlib import Path

MAX_LOC = 800
MIN_MODULE_COUNT = 12

REQUIRED_INTERNAL_PATTERNS = [
    (r"\bStepFrameControl\s+ctrl\b", "missing `StepFrameControl ctrl` in g2m_server_internal.hpp"),
    (r"\bStepFrameResult\s+res\b", "missing `StepFrameResult res` in g2m_server_internal.hpp"),
    (r"\bRpcDataArena\s+arena\b", "missing `RpcDataArena arena` in g2m_server_internal.hpp"),
    (r"\bRpcTelemetryBoard\s+telemetry\b", "missing `RpcTelemetryBoard telemetry` in g2m_server_internal.hpp"),
    (
        r"static_assert\s*\(\s*std::is_trivially_copyable_v\s*<\s*g2m::StepFrameControl\s*>\s*\)",
        "missing static_assert(is_trivially_copyable_v<g2m::StepFrameControl>)",
    ),
    (
        r"static_assert\s*\(\s*sizeof\s*\(\s*g2m::StepFrameControl\s*\)\s*<=\s*g2m::kStepFrameControlMaxBytes\s*\)",
        "missing static_assert(sizeof(g2m::StepFrameControl) <= g2m::kStepFrameControlMaxBytes)",
    ),
]

LEGACY_FORBIDDEN_PATTERNS = [
    (re.compile(r"\benum\s+RpcCmd\b"), "legacy `enum RpcCmd`"),
    (re.compile(r"\bCMD_PREFILL_SINGLE\b"), "legacy `CMD_PREFILL_SINGLE`"),
    (re.compile(r"\bCMD_DSPARK_DP\b"), "legacy `CMD_DSPARK_DP`"),
]

MODEL_LEAK_PAT = re.compile(r"(dsv41|engram|mistral5)", re.IGNORECASE)


def count_lines(path: Path) -> int:
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        return sum(1 for _ in fh)


def strip_line_comments(text: str) -> str:
    return "\n".join(re.sub(r"//.*", "", line) for line in text.splitlines())


def audit_repo(root: Path) -> tuple[list[str], list[tuple[str, int]]]:
    errors: list[str] = []
    loc_table: list[tuple[str, int]] = []

    # 1. Retired monolith & legacy app-layer scheduler split MUST NOT exist (Route 2A).
    for retired in (
        root / "apps" / "g2m_server_sched.cpp",
        root / "apps" / "g2m_server_state.hpp",
    ):
        if retired.exists():
            errors.append(f"retired legacy file still exists: {retired.relative_to(root)}")
    for pat in ("apps/g2m_server_sched_*.hpp", "apps/g2m_server_sched_*.cpp"):
        for m in sorted(glob.glob(str(root / pat))):
            rel = str(Path(m).relative_to(root)).replace("\\", "/")
            errors.append(f"retired legacy app-layer scheduler still exists: {rel}")

    # 2. Layer-2 control-plane headers + modular cluster scheduler files (each <= 800 LOC, 0 model leaks).
    targets: list[Path] = []
    for rel in ("include/g2m/step_frame.hpp", "include/g2m/serving_control_plane.hpp"):
        p = root / rel
        if p.exists():
            targets.append(p)
        else:
            errors.append(f"missing required control-plane header: {rel}")

    cluster_files: list[Path] = []
    for pat in ("src/serving_cluster_*.hpp", "src/serving_cluster_*.cpp"):
        for m in sorted(glob.glob(str(root / pat))):
            p = Path(m)
            targets.append(p)
            cluster_files.append(p)

    if len(targets) < MIN_MODULE_COUNT:
        errors.append(f"expected >= {MIN_MODULE_COUNT} modular Layer-2 control-plane files, found {len(targets)}")

    for p in targets:
        loc = count_lines(p)
        rel = str(p.relative_to(root)).replace("\\", "/")
        loc_table.append((rel, loc))
        if loc > MAX_LOC:
            errors.append(f"LOC limit exceeded: {rel} has {loc} lines (> {MAX_LOC})")

    for p in cluster_files:
        rel = str(p.relative_to(root)).replace("\\", "/")
        code_txt = strip_line_comments(p.read_text(encoding="utf-8", errors="replace"))
        m_leak = MODEL_LEAK_PAT.search(code_txt)
        if m_leak:
            errors.append(f"{rel}: model-specific symbol leak `{m_leak.group(0)}` in Layer-2 cluster scheduler")
        for rx, label in LEGACY_FORBIDDEN_PATTERNS:
            if rx.search(code_txt):
                errors.append(f"{rel}: forbidden {label}")

    # 3. Compact StepFrameControl & ServerRpcBoard invariants.
    internal_hpp = root / "apps" / "g2m_server_internal.hpp"
    if not internal_hpp.exists():
        errors.append("missing apps/g2m_server_internal.hpp")
    else:
        txt = internal_hpp.read_text(encoding="utf-8", errors="replace")
        for pat, msg in REQUIRED_INTERNAL_PATTERNS:
            if not re.search(pat, txt):
                errors.append(msg)

    for pat in ("apps/g2m_server*.hpp", "apps/g2m_server*.cpp"):
        for m in sorted(glob.glob(str(root / pat))):
            p = Path(m)
            rel = str(p.relative_to(root)).replace("\\", "/")
            txt = p.read_text(encoding="utf-8", errors="replace")
            for rx, label in LEGACY_FORBIDDEN_PATTERNS:
                if rx.search(txt):
                    errors.append(f"{rel}: forbidden {label}")

    # 4. Control-flow & unified-admission invariants in Layer-2 src/serving_cluster_*.cpp.
    step_frame_hpp = root / "include" / "g2m" / "step_frame.hpp"
    if step_frame_hpp.exists():
        sftxt = strip_line_comments(step_frame_hpp.read_text(encoding="utf-8", errors="replace"))
        if re.search(r"\bclass\s+IClusterFrameExecutor\b", sftxt):
            errors.append(
                "include/g2m/step_frame.hpp: dead interface `class IClusterFrameExecutor` must not exist"
            )

    for rel in ("src/serving_cluster_core.hpp", "src/serving_cluster_delivery.cpp"):
        fp = root / rel
        if fp.exists():
            ctxt = strip_line_comments(fp.read_text(encoding="utf-8", errors="replace"))
            if "(void)submit_frame_capture(" in ctxt:
                errors.append(
                    f"{rel}: void submit_frame() must not call (void)submit_frame_capture() (60 KB copy)"
                )

    rpc_cpp = root / "apps" / "g2m_server_rpc.cpp"
    if rpc_cpp.exists():
        rtxt = strip_line_comments(rpc_cpp.read_text(encoding="utf-8", errors="replace"))
        if "may_rep_c1" in rtxt:
            errors.append(
                "apps/g2m_server_rpc.cpp: forbidden heuristic `may_rep_c1` (dummy_sink_frame is strictly dp_mode=true only)"
            )

    loop_cpp = root / "src" / "serving_cluster_loop.cpp"
    if loop_cpp.exists():
        ltxt = strip_line_comments(loop_cpp.read_text(encoding="utf-8", errors="replace"))
        if "run_hybrid_parallel_admit()" not in ltxt:
            errors.append("src/serving_cluster_loop.cpp: missing unconditional run_hybrid_parallel_admit() call")
        if "maybe_reset_cl1_idle()" not in ltxt:
            errors.append("src/serving_cluster_loop.cpp: missing maybe_reset_cl1_idle() call")
        if not re.search(r"lazy_parks\[(?:size_t\(r\)|r)\]\.init\(\s*slots_per_rank\s*,\s*throughput_profile\s*\)", ltxt):
            errors.append(
                "src/serving_cluster_loop.cpp: missing throughput_profile in lazy_parks[r].init(slots_per_rank, throughput_profile)"
            )
        if "while (!any_active_prefill() && dp_vote_r1_pass" not in ltxt:
            errors.append(
                "src/serving_cluster_loop.cpp: missing admission loop `while (!any_active_prefill() && dp_vote_r1_pass`"
            )

    for rel in (
        "src/serving_cluster_admit.cpp",
        "src/serving_cluster_loop.cpp",
        "src/serving_cluster_hol_bypass.cpp",
    ):
        fp = root / rel
        if fp.exists():
            txt = strip_line_comments(fp.read_text(encoding="utf-8", errors="replace"))
            if "evaluate_unified_admission(" not in txt:
                errors.append(f"{rel}: missing unified admission guard call `evaluate_unified_admission(`")

    pf_launch_cpp = root / "src" / "serving_cluster_pf_launch.cpp"
    if pf_launch_cpp.exists():
        ptxt = pf_launch_cpp.read_text(encoding="utf-8", errors="replace")
        if re.search(r"^\s*commit_dp_vote_round2\s*\(\s*\)\s*;", ptxt, re.MULTILINE):
            errors.append("src/serving_cluster_pf_launch.cpp: duplicate commit_dp_vote_round2(); call inside trailing path")

    dp_step_cpp = root / "src" / "serving_cluster_dp_step.cpp"
    if dp_step_cpp.exists():
        dtxt = strip_line_comments(dp_step_cpp.read_text(encoding="utf-8", errors="replace"))
        for tok in ("decode_budget_ms", "max_burst_iters", "++ap_hybrid_defer_streak", "prompt_total"):
            if tok not in dtxt:
                errors.append(f"src/serving_cluster_dp_step.cpp: missing required token `{tok}`")

    pf_wave_cpp = root / "src" / "serving_cluster_pf_wave.cpp"
    if pf_wave_cpp.exists():
        wtxt = strip_line_comments(pf_wave_cpp.read_text(encoding="utf-8", errors="replace"))
        if "launch_single_placed(" not in wtxt:
            errors.append("src/serving_cluster_pf_wave.cpp: missing launch_single_placed( call")
        if "trailing.push_back(" in wtxt:
            errors.append("src/serving_cluster_pf_wave.cpp: forbidden trailing.push_back( (breaks dp_wave=1 continuation)")

    stale_res_rx = re.compile(
        r"\brpc->res\.(?:out_count|out_multi|out_multi_logprobs|out_tokens|out_logprobs|"
        r"out_rmin|hyb_pf_out_tok|hyb_pf_out_lp|out_verify_len|out_draft_avail|"
        r"out_conf_[A-Za-z0-9_]*|out_used_batch_tree|rank_fb128_f2)\b"
    )
    for rel in (
        "src/serving_cluster_dp_step.cpp",
        "src/serving_cluster_pf_wave.cpp",
        "src/serving_cluster_ap.cpp",
        "src/serving_cluster_pf_launch.cpp",
        "src/serving_cluster_oom_c1.cpp",
        "src/serving_cluster_hol_bypass.cpp",
    ):
        fp = root / rel
        if not fp.exists():
            continue
        code_txt = strip_line_comments(fp.read_text(encoding="utf-8", errors="replace"))
        if "submit_frame_capture(" not in code_txt:
            errors.append(f"{rel}: missing submit_frame_capture() call")
        m_stale = stale_res_rx.search(code_txt)
        if m_stale:
            errors.append(f"{rel}: forbidden direct read of `{m_stale.group(0)}` (must use captured StepFrameResult)")

    # 5. Worker immutability of rpc->ctrl in apps/g2m_server_rpc.cpp.
    rpc_cpp = root / "apps" / "g2m_server_rpc.cpp"
    if rpc_cpp.exists():
        rtxt = strip_line_comments(rpc_cpp.read_text(encoding="utf-8", errors="replace"))
        if "const g2m::StepFrameControl& ctrl = rpc->ctrl;" not in rtxt:
            errors.append(
                "apps/g2m_server_rpc.cpp: execute_rpc_command must bind `const g2m::StepFrameControl& ctrl = rpc->ctrl;`"
            )
        if re.search(r"\brpc->ctrl\.", rtxt):
            errors.append(
                "apps/g2m_server_rpc.cpp: forbidden direct `rpc->ctrl.` access inside execute_rpc_command (use const ctrl ref)"
            )
        m_ps = re.search(
            r"else\s+if\s*\(\s*kind\s*==\s*g2m::StepFrameKind::PrefillSlice\s*\)\s*\{(.*?)\n\s*\}\s*else\s+if\s*\(",
            rtxt,
            re.DOTALL,
        )
        if not m_ps or "rpc->res.out_rmin[" not in m_ps.group(1):
            errors.append(
                "apps/g2m_server_rpc.cpp: PrefillSlice handler must write bounds-guarded rpc->res.out_rmin["
            )

    # 6. Gate #1 `--comm-backend` single pure-function SSOT guard:
    #    - include/g2m/serving_frontend.hpp owns `CommAutoModel` + `resolve_comm_backend_is_native`
    #      (world_size <= 1 -> false; explicit native|native-arc|native-host -> true; hcl -> false;
    #       auto: Dsv41 -> world_size == 4 || world_size == 8; Mistral5 -> world_size == 4 && tp_size == 4;
    #       unknown/empty/uppercase -> fail-closed false).
    #    - resolve_dsv41_comm_backend_is_native, apps/g2m_server_mistral5.cpp::m5_comm_opts, and
    #      src/mistral5_backend.cpp::run_m5_worker_rank must delegate to it (zero inline duplication).
    fe_hpp = root / "include" / "g2m" / "serving_frontend.hpp"
    if not fe_hpp.exists():
        errors.append("missing include/g2m/serving_frontend.hpp")
    else:
        ftxt = strip_line_comments(fe_hpp.read_text(encoding="utf-8", errors="replace"))
        if not re.search(
            r"enum\s+class\s+CommAutoModel\s*:\s*uint8_t\s*\{\s*Dsv41\s*=\s*0\s*,\s*Mistral5\s*=\s*1\s*\}\s*;",
            ftxt,
        ):
            errors.append(
                "include/g2m/serving_frontend.hpp: missing `enum class CommAutoModel : uint8_t { Dsv41 = 0, Mistral5 = 1 };`"
            )
        m_ssot = re.search(
            r"resolve_comm_backend_is_native\s*\(\s*std::string_view\s+comm_backend\s*,[^)]*int\s+world_size\s*,"
            r"[^)]*CommAutoModel\s+model[^)]*int\s+tp_size[^)]*\)\s*(?:noexcept\s*)?\{(.*?)\n\}",
            ftxt,
            re.DOTALL,
        )
        if not m_ssot:
            errors.append(
                "include/g2m/serving_frontend.hpp: missing Gate #1 SSOT "
                "`resolve_comm_backend_is_native(std::string_view comm_backend, int world_size, CommAutoModel model, int tp_size)`"
            )
        else:
            body = re.sub(r"\s+", "", m_ssot.group(1))
            if "if(world_size<=1)returnfalse;" not in body:
                errors.append(
                    "include/g2m/serving_frontend.hpp: resolve_comm_backend_is_native must guard `if (world_size <= 1) return false;`"
                )
            if not (
                'if(comm_backend=="native"||comm_backend=="native-arc"||comm_backend=="native-host")returntrue;'
                in body
                or "if(is_explicit_native_comm_backend(comm_backend))returntrue;" in body
            ):
                errors.append(
                    "include/g2m/serving_frontend.hpp: resolve_comm_backend_is_native must route explicit "
                    "native|native-arc|native-host to native for world_size > 1"
                )
            if 'if(comm_backend=="hcl")returnfalse;' not in body:
                errors.append(
                    'include/g2m/serving_frontend.hpp: resolve_comm_backend_is_native must keep `--comm-backend hcl` as an unconditional HCL escape hatch'
                )
            if "if(model==CommAutoModel::Dsv41){return(world_size==4||world_size==8);}" not in body:
                errors.append(
                    "include/g2m/serving_frontend.hpp: Gate #1 Dsv41 auto route must be exact "
                    "`if (model == CommAutoModel::Dsv41) { return (world_size == 4 || world_size == 8); }`"
                )
            if "if(model==CommAutoModel::Mistral5){return(world_size==4&&tp_size==4);}" not in body:
                errors.append(
                    "include/g2m/serving_frontend.hpp: Gate #1 Mistral5 auto route must be exact "
                    "`if (model == CommAutoModel::Mistral5) { return (world_size == 4 && tp_size == 4); }`"
                )
            if body.count("returntrue") != 1:
                errors.append(
                    "include/g2m/serving_frontend.hpp: resolve_comm_backend_is_native may only promote to native in the explicit-native branch"
                )
            if not body.endswith("returnfalse;"):
                errors.append(
                    "include/g2m/serving_frontend.hpp: resolve_comm_backend_is_native must fail closed (`return false;`) for unknown/empty/uppercase strings"
                )

        m_dsv = re.search(
            r"resolve_dsv41_comm_backend_is_native\s*\([^)]*int\s+world_size[^)]*\)\s*(?:noexcept\s*)?\{(.*?)\n\}",
            ftxt,
            re.DOTALL,
        )
        if not m_dsv:
            errors.append(
                "include/g2m/serving_frontend.hpp: resolve_dsv41_comm_backend_is_native must take `int world_size`"
            )
        else:
            dsv_body = re.sub(r"\s+", "", m_dsv.group(1))
            if "returnresolve_comm_backend_is_native(comm_backend,world_size,CommAutoModel::Dsv41);" not in dsv_body:
                errors.append(
                    "include/g2m/serving_frontend.hpp: resolve_dsv41_comm_backend_is_native must delegate to "
                    "resolve_comm_backend_is_native(comm_backend, world_size, CommAutoModel::Dsv41)"
                )
        if re.search(r'\bif\s*\(\s*comm_backend\s*==\s*"auto"\s*\)\s*return\s+\(?\s*world_size\s*==\s*4\s*\)?\s*;', ftxt):
            errors.append(
                "include/g2m/serving_frontend.hpp: legacy inline Dsv41 auto route `if (comm_backend == \"auto\") return (world_size == 4);` is forbidden (must use Gate #1 SSOT)"
            )

    ep_comm_hpp = root / "include" / "g2m" / "ep_comm.hpp"
    if ep_comm_hpp.exists():
        etxt = strip_line_comments(ep_comm_hpp.read_text(encoding="utf-8", errors="replace"))
        if "resolve_comm_backend_is_native" in etxt or re.search(r"\bCommAutoModel\b", etxt):
            errors.append(
                "include/g2m/ep_comm.hpp: duplicate Gate #1 SSOT forbidden; policy lives only in include/g2m/serving_frontend.hpp"
            )
        m_exp = re.search(
            r"is_explicit_native_comm_backend\s*\([^)]*std::string_view\s+comm_backend[^)]*\)\s*(?:noexcept\s*)?\{(.*?)\n\}",
            etxt,
            re.DOTALL,
        )
        if not m_exp:
            errors.append("include/g2m/ep_comm.hpp: missing is_explicit_native_comm_backend(std::string_view)")
        else:
            exp_body = re.sub(r"\s+", "", m_exp.group(1))
            for tok in ('comm_backend=="native"', 'comm_backend=="native-arc"', 'comm_backend=="native-host"'):
                if tok not in exp_body:
                    errors.append(
                        "include/g2m/ep_comm.hpp: is_explicit_native_comm_backend must stay in sync with Gate #1 SSOT "
                        f"explicit-native tokens (missing `{tok}`)"
                    )
        m_tr = re.search(
            r"resolve_native_transport_kind\s*\([^)]*std::string_view\s+comm_backend[^)]*\)\s*(?:noexcept\s*)?\{(.*?)\n\}",
            etxt,
            re.DOTALL,
        )
        if not m_tr or 'if(comm_backend=="native-host")returnNativeTransportKind::HostWqe;' not in re.sub(
            r"\s+", "", m_tr.group(1)
        ):
            errors.append(
                "include/g2m/ep_comm.hpp: resolve_native_transport_kind must map native-host -> HostWqe"
            )

    worker_cpp = root / "apps" / "g2m_server_dsv41_worker.cpp"
    if worker_cpp.exists():
        wtxt = strip_line_comments(worker_cpp.read_text(encoding="utf-8", errors="replace"))
        if not re.search(
            r"comm_kind\s*=\s*resolve_dsv41_comm_backend_is_native\s*\(\s*args\.comm_backend\s*,\s*world_size\s*\)\s*\?\s*CommBackendKind::Native\s*:\s*CommBackendKind::Hcl\s*;",
            wtxt,
            re.DOTALL,
        ):
            errors.append(
                "apps/g2m_server_dsv41_worker.cpp: must assign comm_kind from resolve_dsv41_comm_backend_is_native(args.comm_backend, world_size)"
            )

    m5_srv_cpp = root / "apps" / "g2m_server_mistral5.cpp"
    if not m5_srv_cpp.exists():
        errors.append("missing apps/g2m_server_mistral5.cpp")
    else:
        mtxt = strip_line_comments(m5_srv_cpp.read_text(encoding="utf-8", errors="replace"))
        m_m5 = re.search(
            r"CommOptions\s+m5_comm_opts\s*\(\s*const\s+ServerArgs\s*&\s*args\s*,\s*int\s+tp_size\s*\)\s*\{(.*?)\n\}",
            mtxt,
            re.DOTALL,
        )
        if not m_m5:
            errors.append(
                "apps/g2m_server_mistral5.cpp: m5_comm_opts must take `(const ServerArgs& args, int tp_size)`"
            )
        else:
            m5_body = re.sub(r"\s+", "", m_m5.group(1))
            if "resolve_comm_backend_is_native(" not in m5_body or "CommAutoModel::Mistral5" not in m5_body:
                errors.append(
                    "apps/g2m_server_mistral5.cpp: m5_comm_opts must delegate to "
                    "resolve_comm_backend_is_native(..., CommAutoModel::Mistral5, tp_size)"
                )
            if "is_explicit_native_comm_backend" in m5_body:
                errors.append(
                    "apps/g2m_server_mistral5.cpp: m5_comm_opts must not bypass the Gate #1 SSOT via is_explicit_native_comm_backend"
                )
        if re.search(r"m5_comm_opts\s*\(\s*(?:args|ra)\s*\)", mtxt):
            errors.append(
                "apps/g2m_server_mistral5.cpp: m5_comm_opts(args) call without tp_size is forbidden (must pass explicit tp_size)"
            )

    m5_be_cpp = root / "src" / "mistral5_backend.cpp"
    if not m5_be_cpp.exists():
        errors.append("missing src/mistral5_backend.cpp")
    else:
        btxt = strip_line_comments(m5_be_cpp.read_text(encoding="utf-8", errors="replace"))
        m_w = re.search(r"int\s+run_m5_worker_rank\s*\(", btxt)
        m_mc = re.search(r"const\s+CommOptions\s+comm_opts\s*=\s*make_comm_options\s*\(", btxt)
        if not m_w or not m_mc or m_mc.start() < m_w.start():
            errors.append(
                "src/mistral5_backend.cpp: run_m5_worker_rank must build CommOptions via make_comm_options()"
            )
        else:
            seg = btxt[max(0, m_mc.start() - 500) : m_mc.start() + 900]
            if "resolve_comm_backend_is_native(" not in seg or "CommAutoModel::Mistral5" not in seg:
                errors.append(
                    "src/mistral5_backend.cpp: run_m5_worker_rank must delegate to "
                    "resolve_comm_backend_is_native(args.comm_backend, int(args.modules.size()), CommAutoModel::Mistral5, world_size)"
                )
        if "is_explicit_native_comm_backend" in btxt:
            errors.append(
                "src/mistral5_backend.cpp: forbidden direct is_explicit_native_comm_backend bypass of the Gate #1 SSOT"
            )

    return errors, loc_table


CLEAN_FRONTEND_HPP = (
    "enum class CommAutoModel : uint8_t { Dsv41 = 0, Mistral5 = 1 };\n"
    "inline bool resolve_comm_backend_is_native(std::string_view comm_backend, int world_size,\n"
    "                                           CommAutoModel model = CommAutoModel::Dsv41,\n"
    "                                           int tp_size = 0) noexcept {\n"
    "  if (world_size <= 1) return false;\n"
    "  if (comm_backend == \"native\" || comm_backend == \"native-arc\" ||\n"
    "      comm_backend == \"native-host\") return true;\n"
    "  if (comm_backend == \"hcl\") return false;\n"
    "  if (comm_backend == \"auto\") {\n"
    "    if (model == CommAutoModel::Dsv41) {\n"
    "      return (world_size == 4 || world_size == 8);\n"
    "    }\n"
    "    if (model == CommAutoModel::Mistral5) {\n"
    "      return (world_size == 4 && tp_size == 4);\n"
    "    }\n"
    "  }\n"
    "  return false;\n"
    "}\n"
    "inline bool resolve_dsv41_comm_backend_is_native(std::string_view comm_backend, int world_size) noexcept {\n"
    "  return resolve_comm_backend_is_native(comm_backend, world_size, CommAutoModel::Dsv41);\n"
    "}\n"
)

CLEAN_EP_COMM_HPP = (
    "enum class NativeTransportKind : uint8_t { ScaleUpArc = 0, HostWqe = 1 };\n"
    "inline bool is_explicit_native_comm_backend(std::string_view comm_backend) noexcept {\n"
    "  return comm_backend == \"native\" || comm_backend == \"native-arc\" ||\n"
    "         comm_backend == \"native-host\";\n"
    "}\n"
    "inline NativeTransportKind resolve_native_transport_kind(std::string_view comm_backend) noexcept {\n"
    "  if (comm_backend == \"native-host\") return NativeTransportKind::HostWqe;\n"
    "  return NativeTransportKind::ScaleUpArc;\n"
    "}\n"
)

CLEAN_M5_SERVER_CPP = (
    "CommOptions m5_comm_opts(const ServerArgs& args, int tp_size) {\n"
    "  const bool use_native = resolve_comm_backend_is_native(\n"
    "      args.comm_backend, int(args.modules.size()), CommAutoModel::Mistral5, tp_size);\n"
    "  return make_comm_options(use_native ? CommBackendKind::Native : CommBackendKind::Hcl,\n"
    "                           args.modules, resolve_native_transport_kind(args.comm_backend));\n"
    "}\n"
)

CLEAN_M5_BACKEND_CPP = (
    "int run_m5_worker_rank(ServerArgs& args, int rank, int world_size) {\n"
    "  const bool comm_is_native = resolve_comm_backend_is_native(\n"
    "      args.comm_backend, int(args.modules.size()), CommAutoModel::Mistral5, world_size);\n"
    "  const CommOptions comm_opts = make_comm_options(\n"
    "      comm_is_native ? CommBackendKind::Native : CommBackendKind::Hcl,\n"
    "      args.modules, resolve_native_transport_kind(args.comm_backend));\n"
    "  return 0;\n"
    "}\n"
)


def make_clean_fixture(root: Path) -> None:
    (root / "include" / "g2m").mkdir(parents=True, exist_ok=True)
    (root / "src").mkdir(parents=True, exist_ok=True)
    (root / "apps").mkdir(parents=True, exist_ok=True)
    (root / "include" / "g2m" / "step_frame.hpp").write_text("// ok\n", encoding="utf-8")
    (root / "include" / "g2m" / "serving_control_plane.hpp").write_text("// ok\n", encoding="utf-8")
    for i in range(4):
        (root / "src" / f"serving_cluster_m{i}.cpp").write_text("// ok\n", encoding="utf-8")
    (root / "src" / "serving_cluster_admit.cpp").write_text(
        "void f() { evaluate_unified_admission(in, b); }\n", encoding="utf-8"
    )
    (root / "src" / "serving_cluster_loop.cpp").write_text(
        "void run_loop() {\n"
        "  lazy_parks[r].init(slots_per_rank, throughput_profile);\n"
        "  while (!any_active_prefill() && dp_vote_r1_pass && !stop) {}\n"
        "  evaluate_unified_admission(in, b);\n"
        "  run_hybrid_parallel_admit();\n"
        "  maybe_reset_cl1_idle();\n"
        "}\n",
        encoding="utf-8",
    )
    (root / "src" / "serving_cluster_pf_launch.cpp").write_text(
        "void f() { auto r = submit_frame_capture(); (void)r; }\n", encoding="utf-8"
    )
    (root / "src" / "serving_cluster_pf_wave.cpp").write_text(
        "void f() { auto r = submit_frame_capture(); (void)r; launch_single_placed(p, d, 0); }\n",
        encoding="utf-8",
    )
    (root / "src" / "serving_cluster_ap.cpp").write_text(
        "void f() { auto r = submit_frame_capture(); (void)r; }\n", encoding="utf-8"
    )
    (root / "src" / "serving_cluster_oom_c1.cpp").write_text(
        "void f() { auto r = submit_frame_capture(); (void)r; }\n", encoding="utf-8"
    )
    (root / "src" / "serving_cluster_hol_bypass.cpp").write_text(
        "void f() { evaluate_unified_admission(in, b); auto r = submit_frame_capture(); (void)r; }\n",
        encoding="utf-8",
    )
    (root / "src" / "serving_cluster_dp_step.cpp").write_text(
        "void f() { auto r = submit_frame_capture(); (void)r; }\n"
        "double decode_budget_ms = 0.0; int max_burst_iters = 1; ++ap_hybrid_defer_streak[0];\n"
        "st.prompt_total = 4096;\n",
        encoding="utf-8",
    )
    (root / "apps" / "g2m_server_rpc.cpp").write_text(
        "void execute_rpc_command() {\n"
        "  const g2m::StepFrameControl& ctrl = rpc->ctrl;\n"
        "  if (0) {\n"
        "  } else if (kind == g2m::StepFrameKind::PrefillSlice) {\n"
        "    if (pf.target_rank >= 0) rpc->res.out_rmin[pf.target_rank][pf.target_slot] = rmin;\n"
        "  } else if (kind == g2m::StepFrameKind::PrefixSave) {\n"
        "  }\n"
        "}\n",
        encoding="utf-8",
    )
    (root / "apps" / "g2m_server_internal.hpp").write_text(
        "struct ServerRpcBoard {\n"
        "  g2m::StepFrameControl ctrl{};\n"
        "  g2m::StepFrameResult res{};\n"
        "  RpcDataArena arena{};\n"
        "  RpcTelemetryBoard telemetry{};\n"
        "};\n"
        "static_assert(std::is_trivially_copyable_v<g2m::StepFrameControl>);\n"
        "static_assert(sizeof(g2m::StepFrameControl) <= g2m::kStepFrameControlMaxBytes);\n",
        encoding="utf-8",
    )
    (root / "include" / "g2m" / "serving_frontend.hpp").write_text(CLEAN_FRONTEND_HPP, encoding="utf-8")
    (root / "include" / "g2m" / "ep_comm.hpp").write_text(CLEAN_EP_COMM_HPP, encoding="utf-8")
    (root / "apps" / "g2m_server_dsv41_worker.cpp").write_text(
        "void f(int world_size) {\n"
        "  const auto comm_kind = resolve_dsv41_comm_backend_is_native(args.comm_backend, world_size)\n"
        "      ? CommBackendKind::Native : CommBackendKind::Hcl;\n"
        "}\n",
        encoding="utf-8",
    )
    (root / "apps" / "g2m_server_mistral5.cpp").write_text(CLEAN_M5_SERVER_CPP, encoding="utf-8")
    (root / "src" / "mistral5_backend.cpp").write_text(CLEAN_M5_BACKEND_CPP, encoding="utf-8")


def run_self_test() -> int:
    failures = 0

    def expect_red(name: str, mutate_fn, substr: str) -> None:
        nonlocal failures
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            make_clean_fixture(root)
            mutate_fn(root)
            errs, _ = audit_repo(root)
            ok = any(substr in e for e in errs)
            status = "PASS (RED caught)" if ok else "FAIL (MISSED)"
            print(f"[self-test] {name:30s}: {status} | errs={errs}")
            if not ok:
                failures += 1

    expect_red(
        "loc_over_800",
        lambda r: (r / "src" / "serving_cluster_m0.cpp").write_text("// x\n" * 801, encoding="utf-8"),
        "LOC limit exceeded",
    )
    expect_red(
        "monolith_resurrected",
        lambda r: (r / "apps" / "g2m_server_sched.cpp").write_text("// back\n", encoding="utf-8"),
        "retired legacy file still exists",
    )
    expect_red(
        "legacy_app_sched_resurrected",
        lambda r: (r / "apps" / "g2m_server_sched_loop.cpp").write_text("// back\n", encoding="utf-8"),
        "retired legacy app-layer scheduler",
    )
    expect_red(
        "layer2_model_leak",
        lambda r: (r / "src" / "serving_cluster_m1.cpp").write_text("int dsv41_bad = 1;\n", encoding="utf-8"),
        "model-specific symbol leak",
    )
    expect_red(
        "legacy_cmd_token",
        lambda r: (r / "src" / "serving_cluster_m1.cpp").write_text("int x = CMD_PREFILL_SINGLE;\n", encoding="utf-8"),
        "CMD_PREFILL_SINGLE",
    )
    expect_red(
        "missing_size_static_assert",
        lambda r: (r / "apps" / "g2m_server_internal.hpp").write_text(
            "g2m::StepFrameControl ctrl; g2m::StepFrameResult res; RpcDataArena arena; RpcTelemetryBoard telemetry;\n"
            "static_assert(std::is_trivially_copyable_v<g2m::StepFrameControl>);\n",
            encoding="utf-8",
        ),
        "kStepFrameControlMaxBytes",
    )
    expect_red(
        "missing_unified_admit_hol",
        lambda r: (r / "src" / "serving_cluster_hol_bypass.cpp").write_text(
            "void f() { auto r = submit_frame_capture(); (void)r; }\n", encoding="utf-8"
        ),
        "evaluate_unified_admission(",
    )
    expect_red(
        "worker_mutates_rpc_ctrl",
        lambda r: (r / "apps" / "g2m_server_rpc.cpp").write_text(
            "void execute_rpc_command() {\n"
            "  const g2m::StepFrameControl& ctrl = rpc->ctrl;\n"
            "  rpc->ctrl.body.pf_slice.replay_min_pos = 1;\n"
            "  if (0) {\n"
            "  } else if (kind == g2m::StepFrameKind::PrefillSlice) {\n"
            "    rpc->res.out_rmin[0][0] = 0;\n"
            "  } else if (kind == g2m::StepFrameKind::PrefixSave) {\n"
            "  }\n"
            "}\n",
            encoding="utf-8",
        ),
        "forbidden direct `rpc->ctrl.`",
    )
    expect_red(
        "missing_const_ctrl_ref",
        lambda r: (r / "apps" / "g2m_server_rpc.cpp").write_text(
            "void execute_rpc_command() {\n"
            "  if (0) {\n"
            "  } else if (kind == g2m::StepFrameKind::PrefillSlice) {\n"
            "    rpc->res.out_rmin[0][0] = 0;\n"
            "  } else if (kind == g2m::StepFrameKind::PrefixSave) {\n"
            "  }\n"
            "}\n",
            encoding="utf-8",
        ),
        "const g2m::StepFrameControl& ctrl = rpc->ctrl;",
    )
    expect_red(
        "missing_yoco_prompt_total",
        lambda r: (r / "src" / "serving_cluster_dp_step.cpp").write_text(
            "void f() { auto r = submit_frame_capture(); (void)r; }\n"
            "double decode_budget_ms = 0.0; int max_burst_iters = 1; ++ap_hybrid_defer_streak[0];\n",
            encoding="utf-8",
        ),
        "prompt_total",
    )
    expect_red(
        "stale_rpc_res_read",
        lambda r: (r / "src" / "serving_cluster_dp_step.cpp").write_text(
            "void f() { auto r = submit_frame_capture(); int n = rpc->res.out_count[0][0]; (void)n; }\n"
            "double decode_budget_ms = 0.0; int max_burst_iters = 1; ++ap_hybrid_defer_streak[0];\n"
            "st.prompt_total = 4096;\n",
            encoding="utf-8",
        ),
        "rpc->res.out_count",
    )
    expect_red(
        "missing_submit_frame_capture",
        lambda r: (r / "src" / "serving_cluster_ap.cpp").write_text("void f() {}\n", encoding="utf-8"),
        "missing submit_frame_capture()",
    )
    expect_red(
        "dead_icluster_executor",
        lambda r: (r / "include" / "g2m" / "step_frame.hpp").write_text(
            "class IClusterFrameExecutor { public: virtual ~IClusterFrameExecutor() = default; };\n",
            encoding="utf-8",
        ),
        "dead interface `class IClusterFrameExecutor`",
    )
    expect_red(
        "void_submit_frame_60kb_copy",
        lambda r: (r / "src" / "serving_cluster_core.hpp").write_text(
            "struct R { void submit_frame() { (void)submit_frame_capture(); } };\n",
            encoding="utf-8",
        ),
        "must not call (void)submit_frame_capture()",
    )
    expect_red(
        "void_submit_frame_60kb_copy_cpp",
        lambda r: (r / "src" / "serving_cluster_delivery.cpp").write_text(
            "void R::submit_frame() { (void)submit_frame_capture(); }\n",
            encoding="utf-8",
        ),
        "must not call (void)submit_frame_capture()",
    )
    expect_red(
        "rpc_may_rep_c1_heuristic",
        lambda r: (
            (r / "apps").mkdir(parents=True, exist_ok=True),
            (r / "apps" / "g2m_server_rpc.cpp").write_text(
                "void execute_rpc_command() {\n"
                "  const g2m::StepFrameControl& ctrl = rpc->ctrl;\n"
                "  bool may_rep_c1 = true;\n"
                "  rpc->res.out_rmin[pf.target_rank][pf.target_slot] = rmin;\n"
                "}\n",
                encoding="utf-8",
            ),
        ),
        "forbidden heuristic `may_rep_c1`",
    )
    expect_red(
        "comm_auto_dsv41_8c_missing",
        lambda r: (r / "include" / "g2m" / "serving_frontend.hpp").write_text(
            CLEAN_FRONTEND_HPP.replace(
                "return (world_size == 4 || world_size == 8);", "return (world_size == 4);"
            ),
            encoding="utf-8",
        ),
        "Dsv41 auto route",
    )
    expect_red(
        "comm_auto_dsv41_extra_width",
        lambda r: (r / "include" / "g2m" / "serving_frontend.hpp").write_text(
            CLEAN_FRONTEND_HPP.replace(
                "return (world_size == 4 || world_size == 8);",
                "return (world_size == 4 || world_size == 8 || world_size == 2);",
            ),
            encoding="utf-8",
        ),
        "Dsv41 auto route",
    )
    expect_red(
        "comm_auto_m5_tp_unbounded",
        lambda r: (r / "include" / "g2m" / "serving_frontend.hpp").write_text(
            CLEAN_FRONTEND_HPP.replace(
                "return (world_size == 4 && tp_size == 4);", "return (world_size == 4);"
            ),
            encoding="utf-8",
        ),
        "Mistral5 auto route",
    )
    expect_red(
        "comm_auto_m5_wrong_tp",
        lambda r: (r / "include" / "g2m" / "serving_frontend.hpp").write_text(
            CLEAN_FRONTEND_HPP.replace(
                "return (world_size == 4 && tp_size == 4);", "return (world_size == 4 && tp_size == 2);"
            ),
            encoding="utf-8",
        ),
        "Mistral5 auto route",
    )
    expect_red(
        "comm_ssot_missing_w1_guard",
        lambda r: (r / "include" / "g2m" / "serving_frontend.hpp").write_text(
            CLEAN_FRONTEND_HPP.replace("  if (world_size <= 1) return false;\n", ""),
            encoding="utf-8",
        ),
        "world_size <= 1",
    )
    expect_red(
        "comm_ssot_unknown_not_fail_closed",
        lambda r: (r / "include" / "g2m" / "serving_frontend.hpp").write_text(
            CLEAN_FRONTEND_HPP.replace(
                "  return false;\n}\ninline bool resolve_dsv41",
                "  return true;\n}\ninline bool resolve_dsv41",
            ),
            encoding="utf-8",
        ),
        "must fail closed",
    )
    expect_red(
        "comm_ssot_no_hcl_escape_hatch",
        lambda r: (r / "include" / "g2m" / "serving_frontend.hpp").write_text(
            CLEAN_FRONTEND_HPP.replace('  if (comm_backend == "hcl") return false;\n', ""),
            encoding="utf-8",
        ),
        "--comm-backend hcl",
    )
    expect_red(
        "comm_dsv41_wrapper_inlines_policy",
        lambda r: (r / "include" / "g2m" / "serving_frontend.hpp").write_text(
            CLEAN_FRONTEND_HPP.replace(
                "return resolve_comm_backend_is_native(comm_backend, world_size, CommAutoModel::Dsv41);",
                'if (world_size <= 1) return false; if (comm_backend == "hcl") return false; '
                'return comm_backend == "native" || comm_backend == "auto";',
            ),
            encoding="utf-8",
        ),
        "resolve_dsv41_comm_backend_is_native must delegate",
    )
    expect_red(
        "comm_ep_comm_token_drift",
        lambda r: (r / "include" / "g2m" / "ep_comm.hpp").write_text(
            CLEAN_EP_COMM_HPP.replace(' ||\n         comm_backend == "native-host"', ""),
            encoding="utf-8",
        ),
        "is_explicit_native_comm_backend must stay in sync",
    )
    expect_red(
        "comm_ep_comm_duplicate_ssot",
        lambda r: (r / "include" / "g2m" / "ep_comm.hpp").write_text(
            CLEAN_EP_COMM_HPP + "inline bool resolve_comm_backend_is_native(int world_size) noexcept { return true; }\n",
            encoding="utf-8",
        ),
        "duplicate Gate #1 SSOT forbidden",
    )
    expect_red(
        "comm_m5_comm_opts_missing_tp_size",
        lambda r: (r / "apps" / "g2m_server_mistral5.cpp").write_text(
            "CommOptions m5_comm_opts(const ServerArgs& args) {\n"
            "  return make_comm_options(CommBackendKind::Hcl, args.modules, resolve_native_transport_kind(args.comm_backend));\n"
            "}\n",
            encoding="utf-8",
        ),
        "m5_comm_opts must take",
    )
    expect_red(
        "comm_m5_comm_opts_bypasses_ssot",
        lambda r: (r / "apps" / "g2m_server_mistral5.cpp").write_text(
            "CommOptions m5_comm_opts(const ServerArgs& args, int tp_size) {\n"
            "  (void)tp_size;\n"
            "  return make_comm_options(is_explicit_native_comm_backend(args.comm_backend) ? CommBackendKind::Native : CommBackendKind::Hcl, args.modules, resolve_native_transport_kind(args.comm_backend));\n"
            "}\n",
            encoding="utf-8",
        ),
        "m5_comm_opts must delegate",
    )
    expect_red(
        "comm_m5_worker_bypasses_ssot",
        lambda r: (r / "src" / "mistral5_backend.cpp").write_text(
            "int run_m5_worker_rank(ServerArgs& args, int rank, int world_size) {\n"
            "  const CommOptions comm_opts = make_comm_options(\n"
            "      is_explicit_native_comm_backend(args.comm_backend) ? CommBackendKind::Native : CommBackendKind::Hcl,\n"
            "      args.modules, resolve_native_transport_kind(args.comm_backend));\n"
            "  return 0;\n"
            "}\n",
            encoding="utf-8",
        ),
        "run_m5_worker_rank must delegate",
    )
    expect_red(
        "comm_worker_discards_result",
        lambda r: (r / "apps" / "g2m_server_dsv41_worker.cpp").write_text(
            "void f(int world_size) { (void)resolve_dsv41_comm_backend_is_native(args.comm_backend, world_size); }\n",
            encoding="utf-8",
        ),
        "must assign comm_kind from resolve_dsv41_comm_backend_is_native",
    )
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        make_clean_fixture(root)
        errs, _ = audit_repo(root)
        if errs:
            print(f"[self-test] clean_fixture                : FAIL | errs={errs}")
            failures += 1
        else:
            print("[self-test] clean_fixture                : PASS (GREEN)")
    return 0 if failures == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    root = Path(args.root).resolve()
    errors, loc_table = audit_repo(root)
    print("=== RL-P2-1 Route 2A Layer-2 Control-Plane LOC Table ===")
    total_loc = 0
    for rel, loc in loc_table:
        total_loc += loc
        mark = "OK" if loc <= MAX_LOC else "FAIL"
        print(f"  [{mark}] {loc:4d}  {rel}")
    print(f"  TOTAL: {total_loc} lines across {len(loc_table)} files (cap={MAX_LOC}/file)")

    if errors:
        print("\n[FAIL] RL-P2-1 control-plane guard violations:")
        for e in errors:
            print(f"  - {e}")
        return 1
    print("\n[PASS] RL-P2-1 Route 2A Layer-2 StepFrame control-plane, legacy retirement, and <=800-LOC gate passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
