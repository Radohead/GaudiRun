#!/usr/bin/env python3
"""G2M-V2 Pareto Harness (pure Python 3 stdlib, zero third-party deps).

Single entry point for the Wave P5-aligned L0 / L1 / L2 + DSV4.1 Track C
regression ladder:

  preflight  Read-only pre-flight (prod /health, hl-smi idle check, env gate)
  l0         Build + unit binaries + static/direct-kernel/isolation/OSS gates
  l1         Mistral 5 micro benchmarks + 50 MHz DEVICE_TICK profiler + floor diff
  l2         Isolated g2m_server sessions (TP4 / DP4 / DP2xTP2 / DSV4.1 Track C)
  compare    Absolute floor comparator + optional perf_atlas record

Safety guardrails (fail-closed, exit code 2 on violation):
  * `--modules` must be a non-empty subset of {0,1,2,3}; modules 4..7 are forbidden.
  * `--port` / `--dsv41-port` must never be a protected production port
    (8081, 8091, 8086); isolated defaults are 18082 / 18081.
  * Linux silicon subprocesses run under `numactl --physcpubind=0-31 --localalloc`
    when numactl is available, with `HABANA_VISIBLE_MODULES` pinned to the
    validated module list.
  * Spawned servers are stopped via graceful SIGTERM + bounded wait + SIGKILL
    fallback on the owned process group only (never `pkill -f`).

No relative-ratio pass gates are implemented anywhere: every comparator in this
harness is an absolute floor expression (latency ceilings, t/s floors, PPL
ceilings, HBM/code_pool byte budgets).
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import csv
import datetime as dt
import json
import math
import os
import pathlib
import re
import shlex
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Callable, NoReturn, Sequence

# ---------------------------------------------------------------------------
# Constants & safety guardrails
# ---------------------------------------------------------------------------

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

ALLOWED_MODULES: tuple[int, ...] = (0, 1, 2, 3)
FORBIDDEN_MODULES: tuple[int, ...] = (4, 5, 6, 7)
ALLOWED_MODULE_SET = frozenset(ALLOWED_MODULES)
FORBIDDEN_PORTS: tuple[int, ...] = (8081, 8091, 8086)

DEFAULT_MODULES = "0,1,2,3"
DEFAULT_PORT = 18082
DEFAULT_DSV41_PORT = 18081
DEFAULT_FLOOR = "docs/g2m_v2_wave_p5_floor.json"
DEFAULT_PROD_HEALTH_URL = "http://127.0.0.1:8081/health"
DEFAULT_L1_WORK_DIR = "/tmp/g2m_pareto_l1"
L0_WORK_DIR = "/tmp/g2m_pareto_l0"
L2_WORK_DIR = "/tmp/g2m_pareto_l2"
PREFLIGHT_ENV_OUT = "/tmp/g2m_pareto_preflight_env.json"

NUMA_WRAP: tuple[str, ...] = ("numactl", "--physcpubind=0-31", "--localalloc")

def _load_topology_caps(repo_root: pathlib.Path) -> dict[str, Any]:
    caps_path = repo_root / "docs" / "perf_atlas" / "topology_caps.json"
    if caps_path.is_file():
        try:
            data = json.loads(caps_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("topologies"), dict):
                return data["topologies"]
        except Exception:
            pass
    return {}


_TOPOLOGY_CAPS = _load_topology_caps(pathlib.Path(__file__).resolve().parent.parent)
_TRACK_C_CAPS = _TOPOLOGY_CAPS.get("track_c_4c", {})
CODE_POOL_SOFT_MIB = float(_TRACK_C_CAPS.get("code_pool_soft_mib", 65.0))
CODE_POOL_HARD_MIB = float(_TRACK_C_CAPS.get("code_pool_hard_mib", 75.0))
M5_RULER_DECODE_TF_DLP_MAX = 0.025
M5_RULER_DECODE_TF_OFF_PCT_MAX = 2.5
M5_RULER_LONG_TF_DLP_MAX = 0.045
M5_RULER_LONG_TF_OFF_PCT_MAX = 7.0
M5_RULER_TF_MAX_GAP_MAX = 2.0
IDLE_HL_SMI_MEM_MIB_MAX = 1024
DEFAULT_TICK_MHZ = 49.97681
SERVER_SIGTERM_GRACE_S = 30.0
SERVER_STARTUP_TIMEOUT_M5_S = 600.0
SERVER_STARTUP_TIMEOUT_DSV41_S = 900.0

L0_TEST_BINARIES: tuple[str, ...] = (
    "test_sram_layout",
    "test_safety_guards",
    "test_prompt_lookup",
    "test_guided_decoding",
    "test_runtime_serving_isolation",
    "test_mistral5_prefix_cache",
    "test_mistral5_vision_img",
    "test_sync_manager",
    "test_mme_synth",
    "test_hazard_engine",
    "test_plan_cache",
    "test_kv_pages",
    "test_prefix_cache",
    "test_vision_pipeline",
    "test_serving_engine",
    "test_native_comm",
    "test_vliw_codegen",
    "test_op_plans",
)

REQUIRED_TOOLS: tuple[str, ...] = (
    "tools/preflight_env_check.py",
    "tools/check_direct_kernels.sh",
    "tools/check_tpc_abi.py",
    "tools/check_static_guards.py",
    "tools/check_sram_code_pool_guard.py",
    "tools/check_layer_isolation.py",
    "tools/check_oss_hygiene.py",
    "tools/eval_mistral5_ppl_logprob.py",
    "tools/eval_longctx_needle.py",
    "tools/eval_llm_speedtest.py",
    "tools/eval_ppl_logprob.py",
    "tools/eval_c64_serving.py",
)
OPTIONAL_TOOLS: tuple[str, ...] = ("tools/perf_atlas.py",)

L1_CASE_SPECS: dict[str, dict[str, int]] = {
    "tp4_4k": {"world": 4, "kv_cap": 32768, "profile_pos": 4096},
    "tp4_64k": {"world": 4, "kv_cap": 73728, "profile_pos": 65536},
    "tp1_64k": {"world": 1, "kv_cap": 73728, "profile_pos": 65536},
    "tp1_4k": {"world": 1, "kv_cap": 32768, "profile_pos": 4096},
}

L2_SESSIONS: tuple[str, ...] = ("tp4", "dp4", "dp2tp2", "track_c")
ATLAS_VERDICTS: tuple[str, ...] = ("KEEP", "REVERTED", "KILLED", "INFRA")

OP_FAMILIES: tuple[str, ...] = (
    "idx_wq",
    "idx_sc",
    "idx_score",
    "idx_topk_pf1a",
    "idx_topk_pf1b",
    "idx_topk_pf2",
    "idx_topk_pf_sqz",
    "idx_topk_dec_radix",
    "idx_topk_dec_bm",
    "idx_topk_dec_emit",
    "idx_topk_dec_legacy",
    "mqa_gather_kv",
    "mqa_qk",
    "mqa_softmax",
    "mqa_pv",
    "mqa_commit_ln",
    "gdp_conv",
    "gdp_prep_qkv",
    "gdp_recur_pf_f32",
    "gdp_recur_dec",
    "gdp_y_transpose",
    "gdp_onorm",
    "wide_rw",
    "moe_deq_sram",
    "moe_sram_w1",
    "moe_sram_w2",
    "moe_pf_gather",
    "moe_pf_scatter",
    "moe_mxfp4_dec",
    "moe_glue_other",
    "tp_ag",
    "embed",
    "lmhead_arg",
)

# ---------------------------------------------------------------------------
# Small shared helpers
# ---------------------------------------------------------------------------


def now_utc() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def eprint(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def fatal(msg: str, code: int = 2) -> NoReturn:
    eprint(f"[g2m_pareto_harness][ERROR] {msg}")
    raise SystemExit(code)


def format_cmd(cmd: Sequence[Any]) -> str:
    return " ".join(shlex.quote(str(c)) for c in cmd)


def py_exe() -> str:
    """Prefer python3 on POSIX; fall back to the running interpreter (e.g. Windows)."""
    cand = shutil.which("python3")
    return cand if cand else sys.executable


def resolve_existing_path(path_str: str) -> pathlib.Path:
    p = pathlib.Path(path_str)
    if p.is_file():
        return p
    alt = REPO_ROOT / path_str
    if alt.is_file():
        return alt
    return p


def load_json_file(path_str: str) -> Any:
    p = resolve_existing_path(path_str)
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def load_json_if(path_str: str | pathlib.Path | None) -> Any | None:
    if not path_str:
        return None
    p = pathlib.Path(path_str)
    if not p.is_file():
        return None
    try:
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def write_json(path_str: str | None, obj: Any) -> None:
    if not path_str:
        return
    p = pathlib.Path(path_str)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
        f.write("\n")


def resolve_binary(build_dir: pathlib.Path, name: str) -> pathlib.Path | None:
    cands = [build_dir / name]
    if os.name == "nt":
        cands.insert(0, build_dir / f"{name}.exe")
    for c in cands:
        if c.is_file():
            return c
    return None


# ---------------------------------------------------------------------------
# Guardrail validation
# ---------------------------------------------------------------------------


def validate_modules(raw: str) -> tuple[list[int], str]:
    tokens = [t.strip() for t in str(raw).split(",") if t.strip() != ""]
    if not tokens:
        fatal(f"refusing empty --modules {raw!r}: must be a non-empty subset of {{0,1,2,3}}")
    mods: list[int] = []
    for tok in tokens:
        try:
            m = int(tok, 10)
        except ValueError:
            fatal(f"refusing --modules {raw!r}: token {tok!r} is not an integer")
        if m in FORBIDDEN_MODULES or m not in ALLOWED_MODULE_SET:
            fatal(
                f"refusing --modules {raw!r}: module {m} is forbidden (allowed dev modules: "
                f"{{0,1,2,3}}; production modules {{4,5,6,7}} are never permitted)"
            )
        if m not in mods:
            mods.append(m)
    if not mods:
        fatal(f"refusing --modules {raw!r}: parsed empty module set")
    return mods, ",".join(str(m) for m in mods)


def validate_port(flag: str, port: int) -> int:
    if port in FORBIDDEN_PORTS:
        fatal(
            f"refusing {flag} {port}: protected production ports "
            f"({', '.join(str(p) for p in FORBIDDEN_PORTS)}) must never be touched"
        )
    if port < 1 or port > 65535:
        fatal(f"invalid {flag} {port}: must be in [1, 65535]")
    return port


def validate_guardrails(args: argparse.Namespace) -> dict[str, Any]:
    mods, mod_csv = validate_modules(args.modules)
    port = validate_port("--port", int(args.port))
    dsv41_port = validate_port("--dsv41-port", int(args.dsv41_port))
    if port == dsv41_port:
        fatal(f"--port and --dsv41-port must differ (both {port}) to keep sessions isolated")
    return {
        "modules": mods,
        "modules_csv": mod_csv,
        "port": port,
        "dsv41_port": dsv41_port,
    }


# ---------------------------------------------------------------------------
# Subprocess / environment helpers
# ---------------------------------------------------------------------------


def provenance_env(modules_csv: str, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env["HABANA_VISIBLE_MODULES"] = modules_csv
    if extra:
        env.update(extra)
    return env


def silicon_prefix(cmd: Sequence[Any]) -> list[str]:
    out = [str(c) for c in cmd]
    if shutil.which("numactl"):
        out = list(NUMA_WRAP) + out
    return out


def run_subprocess(
    cmd: Sequence[Any],
    *,
    env: dict[str, str] | None = None,
    cwd: pathlib.Path | None = None,
    timeout: float | None = None,
    log_path: pathlib.Path | None = None,
    line_cb: Callable[[str], None] | None = None,
    echo: bool = False,
    capture_limit: int = 8_000_000,
) -> dict[str, Any]:
    cmd_list = [str(c) for c in cmd]
    t0 = time.perf_counter()
    tail: collections.deque[str] = collections.deque(maxlen=400)
    captured: list[str] = []
    captured_len = 0
    res: dict[str, Any] = {
        "cmd": cmd_list,
        "cmd_line": format_cmd(cmd_list),
        "rc": None,
        "seconds": 0.0,
        "output": "",
        "tail": [],
        "error": None,
        "timed_out": False,
        "log_path": str(log_path) if log_path else None,
    }
    log_f = None
    if log_path is not None:
        log_path = pathlib.Path(log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_f = open(log_path, "w", encoding="utf-8", newline="\n")
    try:
        proc = subprocess.Popen(
            cmd_list,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            cwd=str(cwd) if cwd is not None else None,
            env=env,
        )
    except FileNotFoundError:
        if log_f:
            log_f.close()
        res["rc"] = 127
        res["error"] = f"executable not found: {cmd_list[0]}"
        res["seconds"] = round(time.perf_counter() - t0, 3)
        return res
    except OSError as exc:
        if log_f:
            log_f.close()
        res["rc"] = 126
        res["error"] = f"exec error: {exc}"
        res["seconds"] = round(time.perf_counter() - t0, 3)
        return res

    timed_out = {"flag": False}

    def _kill() -> None:
        timed_out["flag"] = True
        try:
            proc.kill()
        except Exception:
            pass

    timer = threading.Timer(timeout, _kill) if timeout else None
    if timer is not None:
        timer.daemon = True
        timer.start()
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            tail.append(line.rstrip("\n"))
            if log_f is not None:
                log_f.write(line)
                log_f.flush()
            if captured_len < capture_limit:
                captured.append(line)
                captured_len += len(line)
            if line_cb is not None:
                line_cb(line)
            if echo:
                sys.stdout.write(line)
                sys.stdout.flush()
        rc = proc.wait()
        if timed_out["flag"]:
            rc = -9
            res["timed_out"] = True
            res["error"] = f"timeout after {timeout}s"
        res["rc"] = rc
    except Exception as exc:
        try:
            proc.kill()
            proc.wait(timeout=5.0)
        except Exception:
            pass
        res["rc"] = -1
        res["error"] = f"stream error: {exc!r}"
    finally:
        if timer is not None:
            timer.cancel()
        if log_f is not None:
            log_f.close()
    res["seconds"] = round(time.perf_counter() - t0, 3)
    res["output"] = "".join(captured)
    res["tail"] = list(tail)
    return res


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------


def http_get_json_url(url: str, timeout: float = 5.0) -> dict[str, Any]:
    req = urllib.request.Request(url, method="GET")
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            status = int(resp.status)
        try:
            body: Any = json.loads(raw)
        except json.JSONDecodeError:
            body = None
        return {
            "url": url,
            "ok": True,
            "status": status,
            "json": body,
            "seconds": round(time.perf_counter() - t0, 3),
            "error": None,
        }
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")[:300]
        return {
            "url": url,
            "ok": False,
            "status": int(exc.code),
            "json": None,
            "seconds": round(time.perf_counter() - t0, 3),
            "error": f"HTTP {exc.code}: {raw}",
        }
    except Exception as exc:
        return {
            "url": url,
            "ok": False,
            "status": None,
            "json": None,
            "seconds": round(time.perf_counter() - t0, 3),
            "error": repr(exc),
        }


def http_post_json(url: str, payload: dict[str, Any], timeout: float = 30.0) -> dict[str, Any]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return {"ok": True, "status": int(resp.status), "json": json.loads(raw), "error": None}
    except Exception as exc:
        return {"ok": False, "status": None, "json": None, "error": repr(exc)}


def fetch_model_name(base_url: str) -> str:
    r = http_get_json_url(base_url.rstrip("/") + "/v1/models", timeout=10.0)
    try:
        if r["ok"] and isinstance(r["json"], dict):
            return str(r["json"]["data"][0]["id"])
    except Exception:
        pass
    h = http_get_json_url(base_url.rstrip("/") + "/health", timeout=10.0)
    if h["ok"] and isinstance(h["json"], dict) and h["json"].get("model"):
        return str(h["json"]["model"])
    return "default"


def extract_health_metrics(h: dict[str, Any] | None) -> dict[str, Any]:
    """Tolerantly extract HBM / code_pool / KV telemetry from /health JSON."""
    if not isinstance(h, dict):
        return {}
    out: dict[str, Any] = {}
    hb = h.get("hbm_breakdown") if isinstance(h.get("hbm_breakdown"), dict) else {}

    free_mib: float | None = None
    if isinstance(h.get("hbm_free_mib"), (int, float)):
        free_mib = float(h["hbm_free_mib"])
    elif isinstance(hb.get("synapse_free_bytes"), (int, float)):
        free_mib = float(hb["synapse_free_bytes"]) / (1024.0 * 1024.0)
    if free_mib is not None:
        out["free_mib_per_card"] = round(free_mib, 2)
        out["synapse_free_gib"] = round(free_mib / 1024.0, 4)

    cp_mib: float | None = None
    if isinstance(h.get("code_pool_used_mib"), (int, float)):
        cp_mib = float(h["code_pool_used_mib"])
    elif isinstance(h.get("code_pool_mib"), (int, float)):
        cp_mib = float(h["code_pool_mib"])
    elif isinstance(hb.get("code_pool_used_bytes"), (int, float)):
        cp_mib = float(hb["code_pool_used_bytes"]) / (1024.0 * 1024.0)
    if cp_mib is not None:
        out["code_pool_mib"] = round(cp_mib, 2)

    kv_frames = h.get("kv_pool_total_frames")
    if kv_frames is None and isinstance(hb.get("ranks"), list) and hb["ranks"]:
        r0 = hb["ranks"][0]
        if isinstance(r0, dict):
            kv_frames = r0.get("kv_pool_total_frames")
    if kv_frames is not None:
        out["kv_pool_total_frames"] = int(kv_frames)

    ev = h.get("code_pool_evictions_total")
    if ev is None:
        ev = hb.get("code_pool_evictions")
    if ev is not None:
        out["code_pool_evictions"] = int(ev)

    for k in ("status", "topology", "model", "max_concurrency", "max_seq_len", "avg_tok_per_step"):
        if k in h:
            out[k] = h[k]
    return out


# ---------------------------------------------------------------------------
# Floor JSON validation
# ---------------------------------------------------------------------------


class FloorError(ValueError):
    pass


def load_floor(path_str: str) -> dict[str, Any]:
    p = resolve_existing_path(path_str)
    if not p.is_file():
        raise FloorError(f"floor JSON not found: {path_str}")
    try:
        obj = load_json_file(str(p))
    except Exception as exc:
        raise FloorError(f"floor JSON unreadable ({path_str}): {exc}") from exc
    if not isinstance(obj, dict):
        raise FloorError(f"floor JSON root must be an object: {path_str}")
    for key in ("schema_version", "invariants", "mistral5", "dsv41_track_c"):
        if key not in obj:
            raise FloorError(f"floor JSON missing required key {key!r}")
    inv = obj["invariants"]
    if not isinstance(inv, dict):
        raise FloorError("floor JSON 'invariants' must be an object")
    for key in (
        "build_warnings_non_unroll",
        "code_pool_soft_mib",
        "code_pool_hard_mib",
        "tpc_direct_kernels",
        "tpc_abi_call_sites",
        "tpc_abi_mismatches",
        "layer_isolation_leaks",
        "nm_m5_dsv41_engram",
        "oss_hygiene_issues",
    ):
        if key not in inv or not isinstance(inv[key], (int, float)):
            raise FloorError(f"floor JSON invariants.{key} missing or non-numeric")
    m5 = obj["mistral5"]
    if not isinstance(m5, dict):
        raise FloorError("floor JSON 'mistral5' must be an object")
    for key in ("l1_micro", "l1_50mhz", "l2_fidelity", "l2_serving"):
        if key not in m5 or not isinstance(m5[key], dict):
            raise FloorError(f"floor JSON mistral5.{key} missing or non-object")
    for fkey in ("bench_batch_tp1", "bench_batch_tp4"):
        if not isinstance(m5["l1_micro"].get(fkey), dict):
            raise FloorError(f"floor JSON mistral5.l1_micro.{fkey} missing or non-object")
    if not m5["l1_50mhz"]:
        raise FloorError("floor JSON mistral5.l1_50mhz is empty")
    for case, cobj in m5["l1_50mhz"].items():
        if not isinstance(cobj, dict) or not isinstance(cobj.get("traces"), dict):
            raise FloorError(f"floor JSON mistral5.l1_50mhz.{case}.traces missing or non-object")
    for skey in ("tp4_interactive", "dp4_throughput", "dp2tp2_smoke"):
        if not isinstance(m5["l2_serving"].get(skey), dict):
            raise FloorError(f"floor JSON mistral5.l2_serving.{skey} missing or non-object")
    tc = obj["dsv41_track_c"]
    if not isinstance(tc, dict):
        raise FloorError("floor JSON 'dsv41_track_c' must be an object")
    for key in ("synapse_free_gib", "kv_pool_total_frames", "code_pool_peak_mib", "ppl"):
        if key not in tc or not isinstance(tc[key], (int, float)):
            raise FloorError(f"floor JSON dsv41_track_c.{key} missing or non-numeric")
    return obj


def load_floor_or_die(path_str: str) -> dict[str, Any]:
    try:
        return load_floor(path_str)
    except FloorError as exc:
        fatal(str(exc), 2)


# ---------------------------------------------------------------------------
# Tool presence verification
# ---------------------------------------------------------------------------


def check_tool_presence() -> tuple[list[dict[str, Any]], list[str]]:
    entries: list[dict[str, Any]] = []
    missing_required: list[str] = []
    for rel in REQUIRED_TOOLS:
        present = (REPO_ROOT / rel).is_file()
        entries.append({"path": rel, "present": present, "required": True})
        if not present:
            missing_required.append(rel)
    for rel in OPTIONAL_TOOLS:
        present = (REPO_ROOT / rel).is_file()
        entries.append({"path": rel, "present": present, "required": False})
    return entries, missing_required


def print_tool_table(entries: list[dict[str, Any]]) -> None:
    print("[tools] referenced scripts under tools/:")
    for e in entries:
        tag = "required" if e["required"] else "optional"
        state = "present" if e["present"] else "ABSENT"
        print(f"  - {e['path']:38s} [{tag:8s}] {state}")


def verify_required_tools_or_die() -> list[dict[str, Any]]:
    entries, missing = check_tool_presence()
    if missing:
        fatal(f"missing required tool scripts under tools/: {', '.join(missing)}", 2)
    return entries


# ---------------------------------------------------------------------------
# 50 MHz DEVICE_TICK CSV parser (mirrors print_m5_gantt in apps/g2m_mistral5_test.cpp)
# ---------------------------------------------------------------------------


def _s32(x: int) -> int:
    x &= 0xFFFFFFFF
    if x >= 0x80000000:
        return x - 0x100000000
    return x


def _tokstr(text: str) -> str:
    toks = [t for t in re.split(r"[^a-z0-9]+", text.lower()) if t]
    return (" " + " ".join(toks) + " ") if toks else " "


def _has_seq(tokstr: str, seq: str) -> bool:
    return f" {seq} " in tokstr


def _has_tok(tokstr: str, tok: str) -> bool:
    return f" {tok} " in tokstr


def _family_flags(op_name: str, plan_tag: str) -> frozenset[str]:
    toks = _tokstr(op_name)
    tag = _tokstr(plan_tag)

    def has(seq: str) -> bool:
        return _has_seq(toks, seq)

    def tok(t: str) -> bool:
        return _has_tok(toks, t)

    fams: set[str] = set()
    if has("idx wq"):
        fams.add("idx_wq")
    if has("idx sc"):
        fams.add("idx_sc")
    if has("idx score"):
        fams.add("idx_score")

    if has("idx topk2048 pf1") or has("idx topk pf1") or tok("pf1"):
        if tok("pf1b") or has("idx topk2048 pf1b"):
            fams.add("idx_topk_pf1b")
        else:
            fams.add("idx_topk_pf1a")
    if tok("pf1b"):
        fams.add("idx_topk_pf1b")
    if has("idx topk2048 pf2") or has("idx topk pf2") or tok("pf2"):
        fams.add("idx_topk_pf2")
    if has("idx topk2048 pf sqz") or has("idx topk pf sqz"):
        fams.add("idx_topk_pf_sqz")

    if tok("topk2048") or tok("topk"):
        is_radix = tok("radix")
        is_bm = tok("bm") or tok("bitmap")
        is_emit = tok("emit")
        is_pf = tok("pf1") or tok("pf1b") or tok("pf2") or tok("sqz") or has("idx topk")
        if is_radix:
            fams.add("idx_topk_dec_radix")
        if is_bm:
            fams.add("idx_topk_dec_bm")
        if is_emit:
            fams.add("idx_topk_dec_emit")
        if not (is_radix or is_bm or is_emit or is_pf):
            fams.add("idx_topk_dec_legacy")

    if has("mqa gather kv"):
        fams.add("mqa_gather_kv")
    if has("mqa qk") or has("mqa pf qk"):
        fams.add("mqa_qk")
    if has("mqa softmax"):
        fams.add("mqa_softmax")
    if has("mqa pv") or has("mqa pf pv"):
        fams.add("mqa_pv")
    if has("mqa qkv commit") or tok("layernorm"):
        fams.add("mqa_commit_ln")

    if has("gdp conv silu") or has("gdp conv batch"):
        fams.add("gdp_conv")
    if has("gdp prep qkv"):
        fams.add("gdp_prep_qkv")
    if has("gdp recur pf f32") or has("pf gdp seq1"):
        fams.add("gdp_recur_pf_f32")
    if tok("gdp") and tok("recur") and not tok("pf"):
        fams.add("gdp_recur_dec")
    if has("gdp y transpose"):
        fams.add("gdp_y_transpose")
    if has("gdp onorm"):
        fams.add("gdp_onorm")

    if has("wide read norm") or has("wide write"):
        fams.add("wide_rw")

    if has("moe deq sram"):
        fams.add("moe_deq_sram")
    if has("moe sram w1"):
        fams.add("moe_sram_w1")
    if has("moe sram w2"):
        fams.add("moe_sram_w2")
    if has("moe pf gather"):
        fams.add("moe_pf_gather")
    if has("moe pf scatter"):
        fams.add("moe_pf_scatter")
    if (
        has("moe up mxfp4")
        or has("moe dn mxfp4")
        or has("moe vup mxfp4")
        or has("moe vdn mxfp4")
    ):
        fams.add("moe_mxfp4_dec")
    if (
        tok("route512")
        or has("moe plan")
        or has("moe combine norm")
        or has("moe pack ar")
        or has("moe unpack norm")
        or has("bf16 add")
        or (has("clamped relu2") and ("_moe" in plan_tag or "pf clamped relu2" in tag))
    ):
        fams.add("moe_glue_other")

    if has("tp ag reduce") or has("tp ag wide write"):
        fams.add("tp_ag")
    if tok("embed") or _has_tok(tag, "embed"):
        fams.add("embed")
    if (
        tok("lmhead")
        or _has_tok(tag, "lmhead")
        or tok("argmax")
        or _has_tok(tag, "argmax")
    ):
        fams.add("lmhead_arg")
    return frozenset(fams)


def _union_us(ivs: list[tuple[float, float]]) -> float:
    clean = [(s, t) for (s, t) in ivs if t > s]
    if not clean:
        return 0.0
    clean.sort()
    total = 0.0
    cs, ce = clean[0]
    for s, t in clean[1:]:
        if s <= ce:
            if t > ce:
                ce = t
        else:
            total += ce - cs
            cs, ce = s, t
    total += ce - cs
    return total


def _empty_trace_metrics() -> dict[str, Any]:
    return {
        "events": 0,
        "host_ms": 0.0,
        "span_ms": 0.0,
        "host_outside_ms": 0.0,
        "active_ms": 0.0,
        "mme_ms": 0.0,
        "tpc_ms": 0.0,
        "overlap_ms": 0.0,
        "comm_gap_ms": 0.0,
        "comm_n": 0,
        "other_gap_ms": 0.0,
        "ops_union_ms": {f: 0.0 for f in OP_FAMILIES},
        "ops_sum_ms": {f: 0.0 for f in OP_FAMILIES},
        "ops_cnt": {f: 0 for f in OP_FAMILIES},
        "has_core_metrics": False,
        "tpc_avg_cores": None,
        "mme_avg_cores": None,
        "ops_alone_ms": {f: 0.0 for f in OP_FAMILIES},
        "ops_avg_cores": {f: None for f in OP_FAMILIES},
        "gap_stats": {"count": 0, "mean_us": 0.0, "max_us": 0.0, "p95_us": 0.0},
    }


def parse_tick_csv_text(text: str) -> dict[str, Any]:
    reader = csv.DictReader(text.splitlines())
    fieldnames = [(h or "").strip() for h in (reader.fieldnames or [])]
    has_core_columns = "sum_core_us" in fieldnames or "avg_cores" in fieldnames
    events: list[dict[str, Any]] = []
    for raw_row in reader:
        if raw_row is None:
            continue
        row = {k.strip(): v for k, v in raw_row.items() if k is not None}

        def inum(key: str, default: int = 0) -> int:
            try:
                return int(float(row.get(key) or default))
            except (TypeError, ValueError):
                return default

        def fnum(key: str, default: float = 0.0) -> float:
            try:
                return float(row.get(key) or default)
            except (TypeError, ValueError):
                return default

        def fnum_opt(key: str) -> float | None:
            raw = row.get(key)
            cell = "" if raw is None else str(raw).strip()
            if not cell:
                return None
            try:
                value = float(cell)
            except (TypeError, ValueError):
                return None
            return value if math.isfinite(value) else None

        events.append(
            {
                "rank": inum("rank"),
                "mhz": fnum("mhz"),
                "host_ms": fnum("host_ms"),
                "slot": inum("slot"),
                "plan_tag": str(row.get("plan_tag") or "").strip(),
                "op_name": str(row.get("op_name") or "").strip(),
                "is_mme": inum("is_mme") != 0,
                "is_dyn": inum("is_dyn") != 0,
                "has_end": inum("has_end") != 0,
                "t_start_min": inum("t_start_min") & 0xFFFFFFFF,
                "t_end_max": inum("t_end_max") & 0xFFFFFFFF,
                "dur_us": fnum("dur_us"),
                "sum_core_us": fnum_opt("sum_core_us"),
                "avg_cores": fnum_opt("avg_cores"),
            }
        )

    if not events:
        return _empty_trace_metrics()

    mhz = events[0]["mhz"] if events[0]["mhz"] > 1.0 else DEFAULT_TICK_MHZ
    host_ms = events[0]["host_ms"]

    t0 = events[0]["t_start_min"]
    for e in events:
        if _s32(e["t_start_min"] - t0) < 0:
            t0 = e["t_start_min"]

    def rel_s(e: dict[str, Any]) -> float:
        return float(_s32(e["t_start_min"] - t0)) / mhz

    def rel_e(e: dict[str, Any]) -> float:
        s = rel_s(e)
        if not e["has_end"]:
            return s
        t = float(_s32(e["t_end_max"] - t0)) / mhz
        return t if t > s else s

    fam_cache: dict[tuple[str, str], frozenset[str]] = {}
    ivs_by_fam: dict[str, list[tuple[float, float]]] = {f: [] for f in OP_FAMILIES}
    events_by_fam: dict[str, list[dict[str, Any]]] = {f: [] for f in OP_FAMILIES}
    ops_sum_us: dict[str, float] = {f: 0.0 for f in OP_FAMILIES}
    ops_cnt: dict[str, int] = {f: 0 for f in OP_FAMILIES}
    all_ivs: list[tuple[float, float]] = []
    mme_ivs: list[tuple[float, float]] = []
    tpc_ivs: list[tuple[float, float]] = []
    gap_ivs: list[tuple[float, float, dict[str, Any]]] = []

    max_end_us = 0.0
    for e in events:
        s = rel_s(e)
        t = rel_e(e)
        e["_s"] = s
        e["_e"] = t
        dur = max(0.0, t - s)
        core_us = e["sum_core_us"]
        if core_us is None:
            avg_cores = e["avg_cores"]
            if avg_cores is not None:
                row_dur = e["dur_us"] if e["dur_us"] > 0.0 else dur
                if row_dur > 0.0:
                    core_us = avg_cores * row_dur
        e["_core_us"] = core_us
        if t > max_end_us:
            max_end_us = t
        all_ivs.append((s, t))
        if e["is_mme"]:
            mme_ivs.append((s, t))
        else:
            tpc_ivs.append((s, t))
        gap_ivs.append((s, t, e))
        cache_key = (e["op_name"], e["plan_tag"])
        fams = fam_cache.get(cache_key)
        if fams is None:
            fams = _family_flags(e["op_name"], e["plan_tag"])
            fam_cache[cache_key] = fams
        e["_fams"] = fams
        for f in fams:
            ivs_by_fam[f].append((s, t))
            events_by_fam[f].append(e)
            ops_sum_us[f] += dur
            ops_cnt[f] += 1

    span_ms = max_end_us / 1000.0
    host_outside_ms = host_ms - span_ms
    active_ms = _union_us(all_ivs) / 1000.0
    mme_ms = _union_us(mme_ivs) / 1000.0
    tpc_ms = _union_us(tpc_ivs) / 1000.0
    overlap_ms = (mme_ms + tpc_ms) - active_ms

    gap_ivs.sort(key=lambda x: (x[0], x[1]))
    comm_gap_us = 0.0
    other_gap_us = 0.0
    comm_n = 0
    if len(gap_ivs) >= 2:
        cur_end = gap_ivs[0][1]
        for s, t, ev in gap_ivs[1:]:
            if s > cur_end:
                g = s - cur_end
                is_comm = ev["plan_tag"].endswith("_post_ar") or (
                    "tp_ag_reduce" in ev["op_name"] or "tp_ag_wide_write" in ev["op_name"]
                )
                if is_comm:
                    comm_gap_us += g
                    comm_n += 1
                else:
                    other_gap_us += g
                cur_end = t
            elif t > cur_end:
                cur_end = t

    # --- alone time per op family (yage activity.py semantics) ---
    def _has_valid_core(ev: dict[str, Any]) -> bool:
        return (
            bool(ev["has_end"])
            and ev["_e"] > ev["_s"]
            and ev["_core_us"] is not None
            and ev["_core_us"] > 0.0
        )

    active_union_us = _union_us(list(all_ivs))
    mme_union_us = _union_us(mme_ivs)
    tpc_union_us = _union_us(tpc_ivs)
    ops_alone_ms: dict[str, float] = {}
    for f in OP_FAMILIES:
        fam_evs = [e for e in events_by_fam[f] if e["_e"] > e["_s"]]
        if not fam_evs:
            ops_alone_ms[f] = 0.0
            continue
        fam_ivs = [(e["_s"], e["_e"]) for e in fam_evs]
        fam_has_mme = any(e["is_mme"] for e in fam_evs)
        fam_has_tpc = any(not e["is_mme"] for e in fam_evs)
        if fam_has_tpc and not fam_has_mme:
            alone_us = max(0.0, _union_us(fam_ivs + mme_ivs) - mme_union_us)
        elif fam_has_mme and not fam_has_tpc:
            alone_us = max(0.0, _union_us(fam_ivs + tpc_ivs) - tpc_union_us)
        else:
            other_ivs = [(e["_s"], e["_e"]) for e in events if f not in e["_fams"]]
            alone_us = max(0.0, active_union_us - _union_us(other_ivs))
        ops_alone_ms[f] = round(alone_us / 1000.0, 3)

    # --- core accounting (sum_core_us / avg_cores; None when columns absent) ---
    tpc_avg_cores: float | None = None
    mme_avg_cores: float | None = None
    ops_avg_cores: dict[str, float | None] = {f: None for f in OP_FAMILIES}
    if has_core_columns:
        tpc_core_sum = 0.0
        tpc_core_ivs: list[tuple[float, float]] = []
        mme_core_sum = 0.0
        mme_core_ivs: list[tuple[float, float]] = []
        for e in events:
            if not _has_valid_core(e):
                continue
            core_us = float(e["_core_us"])
            if e["is_mme"]:
                mme_core_sum += core_us
                mme_core_ivs.append((e["_s"], e["_e"]))
            else:
                tpc_core_sum += core_us
                tpc_core_ivs.append((e["_s"], e["_e"]))
        tpc_core_union = _union_us(tpc_core_ivs)
        if tpc_core_union > 0.0:
            tpc_avg_cores = round(tpc_core_sum / tpc_core_union, 3)
        mme_core_union = _union_us(mme_core_ivs)
        if mme_core_union > 0.0:
            mme_avg_cores = round(mme_core_sum / mme_core_union, 3)
        for f in OP_FAMILIES:
            # Mixed-engine families account every valid row: TPC rows are preferred,
            # and MME rows of the same family still contribute when both engines feed it.
            pool = [e for e in events_by_fam[f] if _has_valid_core(e)]
            if not pool:
                continue
            c_sum = sum(float(e["_core_us"]) for e in pool)
            c_union = _union_us([(e["_s"], e["_e"]) for e in pool])
            if c_union > 0.0:
                ops_avg_cores[f] = round(c_sum / c_union, 3)

    # --- gap distribution over merged busy intervals (nearest-rank p95) ---
    busy_ivs = sorted((s, t) for (s, t) in all_ivs if t > s)
    gap_list: list[float] = []
    if busy_ivs:
        cur_end = busy_ivs[0][1]
        for s, t in busy_ivs[1:]:
            if s > cur_end:
                gap_list.append(s - cur_end)
                cur_end = t
            elif t > cur_end:
                cur_end = t
    gap_count = len(gap_list)
    if gap_count:
        sorted_gaps = sorted(gap_list)
        gap_mean_us = round(sum(gap_list) / gap_count, 3)
        gap_max_us = round(sorted_gaps[-1], 3)
        gap_p95_us = round(sorted_gaps[min(gap_count - 1, math.ceil(0.95 * gap_count) - 1)], 3)
    else:
        gap_mean_us = 0.0
        gap_max_us = 0.0
        gap_p95_us = 0.0
    gap_stats = {
        "count": gap_count,
        "mean_us": gap_mean_us,
        "max_us": gap_max_us,
        "p95_us": gap_p95_us,
    }

    return {
        "events": len(events),
        "host_ms": round(host_ms, 3),
        "span_ms": round(span_ms, 3),
        "host_outside_ms": round(host_outside_ms, 3),
        "active_ms": round(active_ms, 3),
        "mme_ms": round(mme_ms, 3),
        "tpc_ms": round(tpc_ms, 3),
        "overlap_ms": round(overlap_ms, 3),
        "comm_gap_ms": round(comm_gap_us / 1000.0, 3),
        "comm_n": int(comm_n),
        "other_gap_ms": round(other_gap_us / 1000.0, 3),
        "ops_union_ms": {f: round(_union_us(ivs_by_fam[f]) / 1000.0, 3) for f in OP_FAMILIES},
        "ops_sum_ms": {f: round(ops_sum_us[f] / 1000.0, 3) for f in OP_FAMILIES},
        "ops_cnt": {f: int(ops_cnt[f]) for f in OP_FAMILIES},
        "has_core_metrics": bool(has_core_columns),
        "tpc_avg_cores": tpc_avg_cores,
        "mme_avg_cores": mme_avg_cores,
        "ops_alone_ms": ops_alone_ms,
        "ops_avg_cores": ops_avg_cores,
        "gap_stats": gap_stats,
    }


def parse_tick_csv(path: pathlib.Path) -> dict[str, Any]:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        out = _empty_trace_metrics()
        out["error"] = repr(exc)
        return out
    return parse_tick_csv_text(text)


# ---------------------------------------------------------------------------
# Mistral 5 stdout parsers (micro / bench / 50 MHz prof)
# ---------------------------------------------------------------------------

RE_BENCH_FULL = re.compile(
    r"^\s*B=(\d+):\s*([0-9.]+)\s*ms/step\s*\|\s*([0-9.]+)\s*tok/s/usr\s*\|\s*([0-9.]+)\s*tok/s\s*agg\b"
)
RE_BENCH_SHORT = re.compile(r"^\s*B=(\d+):\s*([0-9.]+)\s*ms(?:\s*\(([0-9.]+)\s*t/s(?:\s*agg)?\))?")
RE_POST_BENCH = re.compile(
    r"post-bench:\s*code_pool=([0-9.]+)\s*MiB\s*\|\s*weights=([0-9.]+)\s*GiB\s*\|\s*kv=([0-9.]+)\s*GiB\s*\|\s*free=([0-9.]+)/([0-9.]+)\s*GiB"
)
RE_M5_DSA_PROF_DONE = re.compile(
    r"\[M5_DSA_PROF_DONE\]\s+total_dropped=(\d+)\s*\|\s*code_pool=([0-9.]+)\s*MiB\s*\|\s*free=([0-9.]+)/([0-9.]+)\s*GiB"
)
RE_M5_PROF_DONE = re.compile(
    r"\[M5_PROF_DONE\]\s+total_dropped=(\d+)\s*\|\s*code_pool=([0-9.]+)\s*MiB\s*\|.*?free=([0-9.]+)/([0-9.]+)\s*GiB"
)
RE_M5_MTP3 = re.compile(
    r"\[M5_DSA_MTP3_pos(\d+)\]\s+draft_ms=([0-9.]+)\s+verify_ms=([0-9.]+)\s+kvsync_ms=([0-9.]+)\s+step_ms=([0-9.]+)"
    r"(?:\s+accepted=(\d+)\s+drafted=(\d+)\s+dropped=(\d+))?"
)
RE_TOPK_SUMMARY = re.compile(r"\[test_topk\]\s+SUMMARY:\s+pass=(\d+)\s+fail=(\d+)")
RE_GDP_WY_OVERALL = re.compile(r"\[test_gdp_wy\]\s+OVERALL=(PASS|FAIL)\s+code_pool=([0-9.]+)\s+MiB")
RE_GDP_WY_LINE = re.compile(
    r"\[test_gdp_wy\]\s+tp=(\d+)\s+T=(\d+)\s+b=(\d+):\s+cos_y=([0-9.]+)\b.*?ref=([0-9.]+)\s*us\s+wy=([0-9.]+)\s*us"
)
RE_SRAM_MOE_BENCH = re.compile(
    r"\[TEST_SRAM_MOE_BENCH\]\s+tp=(\d+)\s+T=128\s+grouped_tpc=([0-9.]+)\s*ms/layer\s+vs\s+rolling_sram=([0-9.]+)\s*ms/layer.*?code_pool=([0-9.]+)\s*MiB"
)
RE_SRAM_MOE_OVERALL = re.compile(r"\[TEST_SRAM_MOE\]\s+OVERALL=(PASS|FAIL)")


def parse_topk_result(text: str) -> dict[str, Any]:
    m = None
    for m in RE_TOPK_SUMMARY.finditer(text):
        pass
    if not m:
        return {}
    return {"pass": int(m.group(1)), "fail": int(m.group(2))}


def parse_gdp_wy_result(text: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    m_overall = None
    for m_overall in RE_GDP_WY_OVERALL.finditer(text):
        pass
    if m_overall:
        out["overall"] = m_overall.group(1)
        out["code_pool_mib"] = round(float(m_overall.group(2)), 2)
    refs: dict[int, dict[int, float]] = {}
    wys: dict[int, dict[int, float]] = {}
    cos_vals: list[float] = []
    for m in RE_GDP_WY_LINE.finditer(text):
        t_val = int(m.group(2))
        b_val = int(m.group(3))
        cos_vals.append(float(m.group(4)))
        refs.setdefault(t_val, {})[b_val] = float(m.group(5))
        wys.setdefault(t_val, {})[b_val] = float(m.group(6))
    for t_val, bm in refs.items():
        out[f"t{t_val}_ref_us"] = [bm[b] for b in sorted(bm)]
    for t_val, bm in wys.items():
        out[f"t{t_val}_wy_us"] = [bm[b] for b in sorted(bm)]
    if cos_vals:
        out["cos_y_min"] = min(cos_vals)
    return out


def parse_sram_moe_result(text: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    m_overall = None
    for m_overall in RE_SRAM_MOE_OVERALL.finditer(text):
        pass
    if m_overall:
        out["overall"] = m_overall.group(1)
    for m in RE_SRAM_MOE_BENCH.finditer(text):
        tp = int(m.group(1))
        prefix = f"tp{tp}"
        out[f"{prefix}_grouped_ms_per_layer"] = float(m.group(2))
        out[f"{prefix}_ms_per_layer"] = float(m.group(3))
        out[f"{prefix}_code_pool_mib"] = float(m.group(4))
    return out


def parse_bench_batch_result(text: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for line in text.splitlines():
        m = RE_BENCH_FULL.search(line)
        if m:
            b = int(m.group(1))
            out[f"b{b}_ms"] = round(float(m.group(2)), 3)
            out[f"b{b}_usr_tps"] = round(float(m.group(3)), 2)
            out[f"b{b}_tps"] = round(float(m.group(4)), 2)
            continue
        ms = RE_BENCH_SHORT.search(line)
        if ms:
            b = int(ms.group(1))
            if f"b{b}_ms" in out:
                continue
            ms_v = round(float(ms.group(2)), 3)
            out[f"b{b}_ms"] = ms_v
            if ms.group(3):
                tps = round(float(ms.group(3)), 2)
                out[f"b{b}_tps"] = tps
                if b > 0:
                    out[f"b{b}_usr_tps"] = round(tps / b, 2)
    mb = None
    for mb in RE_POST_BENCH.finditer(text):
        pass
    if mb:
        out["code_pool_mib"] = float(mb.group(1))
        out["weights_gib"] = float(mb.group(2))
        out["kv_gib"] = float(mb.group(3))
        out["free_gib"] = float(mb.group(4))
        out["free_total_gib"] = float(mb.group(5))
    return out


def parse_m5_prof_done(text: str) -> dict[str, Any]:
    for rx in (RE_M5_DSA_PROF_DONE, RE_M5_PROF_DONE):
        ms = list(rx.finditer(text))
        if ms:
            m = ms[-1]
            return {
                "total_dropped": int(m.group(1)),
                "code_pool_mib": float(m.group(2)),
                "free_gib": float(m.group(3)),
                "free_total_gib": float(m.group(4)),
            }
    return {}


def parse_m5_mtp3(text: str) -> dict[str, Any]:
    ms = list(RE_M5_MTP3.finditer(text))
    if not ms:
        return {}
    m = ms[-1]
    out: dict[str, Any] = {
        "pos": int(m.group(1)),
        "draft_ms": float(m.group(2)),
        "verify_ms": float(m.group(3)),
        "kvsync_ms": float(m.group(4)),
        "step_ms": float(m.group(5)),
    }
    if m.group(6) is not None:
        out["accepted"] = int(m.group(6))
        out["drafted"] = int(m.group(7))
        out["dropped"] = int(m.group(8))
    return out


# ---------------------------------------------------------------------------
# Generic diff helpers (absolute floor comparisons)
# ---------------------------------------------------------------------------


def _diff_entry(floor_v: Any, actual_v: Any) -> dict[str, Any]:
    out: dict[str, Any] = {"floor": floor_v, "actual": actual_v}
    if isinstance(floor_v, (int, float)) and isinstance(actual_v, (int, float)):
        out["delta"] = round(float(actual_v) - float(floor_v), 6)
        if float(floor_v) != 0.0:
            out["delta_pct"] = round(100.0 * (float(actual_v) - float(floor_v)) / abs(float(floor_v)), 3)
    return out


def compare_l1_to_floor(summary: dict[str, Any], floor: dict[str, Any]) -> dict[str, Any]:
    f_m5 = floor.get("mistral5", {})
    f50 = f_m5.get("l1_50mhz", {})
    fmicro = f_m5.get("l1_micro", {})
    diff: dict[str, Any] = {
        "floor_source_tag": floor.get("source_tag"),
        "cases": {},
        "bench_batch": {},
        "micro": {},
    }
    run_cases = summary.get("cases") or {}
    for case, fcase in f50.items():
        acase = run_cases.get(case)
        if not isinstance(acase, dict):
            acase = summary.get(case) if isinstance(summary.get(case), dict) else None
        if not isinstance(acase, dict):
            continue
        cfields: dict[str, Any] = {}
        for k in ("code_pool_mib", "free_gib", "total_dropped"):
            if k in fcase and acase.get(k) is not None:
                cfields[k] = _diff_entry(fcase[k], acase[k])
        tdiff: dict[str, Any] = {}
        for tkey, ftr in (fcase.get("traces") or {}).items():
            atr = (acase.get("traces") or {}).get(tkey)
            if not isinstance(atr, dict):
                continue
            td: dict[str, Any] = {}
            for mk, mv in ftr.items():
                if mk in atr and atr[mk] is not None:
                    td[mk] = _diff_entry(mv, atr[mk])
            if td:
                tdiff[tkey] = td
        entry: dict[str, Any] = {"fields": cfields, "traces": tdiff}
        fmtp = fcase.get("mtp3") or {}
        amtp = acase.get("mtp3") or {}
        if fmtp and amtp:
            mtd: dict[str, Any] = {}
            for k, v in fmtp.items():
                if k in amtp and amtp[k] is not None:
                    mtd[k] = _diff_entry(v, amtp[k])
            if mtd:
                entry["mtp3"] = mtd
        diff["cases"][case] = entry

    for tp_key, fkey in (("tp1", "bench_batch_tp1"), ("tp4", "bench_batch_tp4")):
        fb = fmicro.get(fkey) or {}
        ab = (summary.get("bench_batch") or {}).get(tp_key) or {}
        bd = {
            k: _diff_entry(v, ab[k])
            for k, v in fb.items()
            if k in ab and ab[k] is not None
        }
        if bd:
            diff["bench_batch"][tp_key] = bd

    run_micro = summary.get("micro") or {}
    f_tb = fmicro.get("topk_tp1") or {}
    a_tb = run_micro.get("topk_tp1") or {}
    if f_tb and a_tb:
        md = {k: _diff_entry(v, a_tb[k]) for k, v in f_tb.items() if k in a_tb and a_tb[k] is not None}
        if md:
            diff["micro"]["topk_tp1"] = md
    f_wy = fmicro.get("gdp_wy_tp4") or {}
    a_wy = run_micro.get("gdp_wy_tp4") or {}
    if f_wy and a_wy:
        wd: dict[str, Any] = {}
        for k, v in f_wy.items():
            if isinstance(v, list):
                av = a_wy.get(k)
                if isinstance(av, list):
                    for i, item in enumerate(v):
                        if i < len(av) and isinstance(av[i], (int, float)):
                            wd[f"{k}[{i}]"] = _diff_entry(item, av[i])
            elif k in a_wy and a_wy[k] is not None:
                wd[k] = _diff_entry(v, a_wy[k])
        if wd:
            diff["micro"]["gdp_wy_tp4"] = wd
    f_sm = fmicro.get("sram_moe_t128") or {}
    a_sm = run_micro.get("sram_moe_t128") or {}
    if f_sm and a_sm:
        sd = {k: _diff_entry(v, a_sm[k]) for k, v in f_sm.items() if k in a_sm and a_sm[k] is not None}
        if sd:
            diff["micro"]["sram_moe_t128"] = sd
    return diff


def _extract_baseline_cases(obj: Any) -> dict[str, Any]:
    if not isinstance(obj, dict):
        return {}
    m5 = obj.get("mistral5")
    if isinstance(m5, dict) and isinstance(m5.get("l1_50mhz"), dict):
        return m5["l1_50mhz"]
    if isinstance(obj.get("cases"), dict):
        return obj["cases"]
    if isinstance(obj.get("l1_50mhz"), dict):
        return obj["l1_50mhz"]
    return obj


def compare_l1_to_baseline(summary: dict[str, Any], baseline_obj: Any, baseline_path: str) -> dict[str, Any]:
    base_cases = _extract_baseline_cases(baseline_obj)
    out: dict[str, Any] = {"baseline_path": baseline_path, "cases": {}}
    run_cases = summary.get("cases") or {}
    for case, bcase in base_cases.items():
        if not isinstance(bcase, dict):
            continue
        acase = run_cases.get(case)
        if not isinstance(acase, dict):
            continue
        fields: dict[str, Any] = {}
        for k in ("code_pool_mib", "free_gib", "total_dropped"):
            if k in bcase and acase.get(k) is not None:
                fields[k] = _diff_entry(bcase[k], acase[k])
        traces: dict[str, Any] = {}
        for tkey, btr in (bcase.get("traces") or {}).items():
            if not isinstance(btr, dict):
                continue
            atr = (acase.get("traces") or {}).get(tkey)
            if not isinstance(atr, dict):
                continue
            td = {k: _diff_entry(v, atr[k]) for k, v in btr.items() if k in atr and atr[k] is not None}
            if td:
                traces[tkey] = td
        out["cases"][case] = {"fields": fields, "traces": traces}
    return out


# ---------------------------------------------------------------------------
# Subcommand: preflight
# ---------------------------------------------------------------------------


def parse_hl_smi_csv(text: str) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        parts = [p.strip().strip('"') for p in s.split(",")]
        if len(parts) < 4:
            continue

        def num(x: str) -> float | None:
            m = re.search(r"-?\d+(?:\.\d+)?", x)
            return float(m.group(0)) if m else None

        idx = num(parts[0])
        mod = num(parts[1])
        mem = num(parts[2])
        util = num(parts[3])
        if idx is None or mod is None:
            continue
        out[int(mod)] = {
            "index": int(idx),
            "module_id": int(mod),
            "memory_used_mib": int(mem) if mem is not None else -1,
            "utilization_aip_pct": int(util) if util is not None else -1,
        }
    return out


def cmd_preflight(args: argparse.Namespace) -> int:
    guard = validate_guardrails(args)
    load_floor_or_die(args.floor)
    verify_required_tools_or_die()
    mods: list[int] = guard["modules"]
    mod_csv: str = guard["modules_csv"]
    env_path = pathlib.Path(PREFLIGHT_ENV_OUT)
    env_check_cmd = silicon_prefix(
        [
            py_exe(),
            "tools/preflight_env_check.py",
            "--local",
            "--group",
            "4a",
            "--allow-peer-idle",
            "--out",
            str(env_path),
        ]
    )
    hl_smi_cmd = ["hl-smi", "-Q", "index,module_id,memory.used,utilization.aip", "-f", "csv,noheader"]

    if args.dry_run:
        print("\n=== [dry-run] preflight ===")
        print(f"  GET (read-only) {args.prod_health_url}  -> require status == 'ok'")
        print(f"  $ {format_cmd(hl_smi_cmd)}")
        print(
            f"    verify modules {mods} idle: memory_used_mib <= {IDLE_HL_SMI_MEM_MIB_MAX} "
            f"and utilization_aip_pct == 0"
        )
        if args.run_env_check:
            print(f"  HABANA_VISIBLE_MODULES={mod_csv}")
            print(f"  $ {format_cmd(env_check_cmd)}")
        else:
            print("  (--run-env-check not set: preflight_env_check.py would be skipped)")
        if args.out:
            print(f"  JSON snapshot -> {args.out}")
        return 0

    checks: list[dict[str, Any]] = []
    snapshot: dict[str, Any] = {
        "schema": "g2m_preflight_snapshot_v1",
        "timestamp_utc": now_utc(),
        "modules": mods,
        "modules_csv": mod_csv,
        "prod_health_url": args.prod_health_url,
        "checks": checks,
    }

    # 1. Read-only production /health probe.
    ph = http_get_json_url(args.prod_health_url, timeout=5.0)
    ph_json = ph.get("json")
    status_ok = bool(
        ph["ok"]
        and isinstance(ph_json, dict)
        and ph_json.get("status") == "ok"
    )
    checks.append(
        {
            "name": "prod_health",
            "status": "PASS" if status_ok else "FAIL",
            "detail": (
                f"{args.prod_health_url} status={ph.get('status')} json_status="
                f"{ph_json.get('status') if isinstance(ph_json, dict) else None} err={ph.get('error')}"
            ),
        }
    )
    snapshot["prod_health"] = {
        "url": args.prod_health_url,
        "ok": ph["ok"],
        "http_status": ph.get("status"),
        "json_status": ph_json.get("status") if isinstance(ph_json, dict) else None,
        "seconds": ph.get("seconds"),
        "error": ph.get("error"),
    }

    # 2. hl-smi idle verification of requested modules.
    hl_res = run_subprocess(hl_smi_cmd)
    cards = parse_hl_smi_csv(hl_res.get("output") or "") if hl_res["rc"] == 0 else {}
    by_index = {c["index"]: c for c in cards.values()}
    mod_rows: list[dict[str, Any]] = []
    all_idle = True
    hl_error: str | None = hl_res.get("error")
    if hl_res["rc"] != 0:
        all_idle = False
        if not hl_error:
            hl_error = f"hl-smi rc={hl_res['rc']} tail={hl_res.get('tail', [])[-3:]}"
    for m in mods:
        row = cards.get(m)
        if row is None:
            row = by_index.get(m)
        if row is None:
            all_idle = False
            mod_rows.append(
                {
                    "module_id": m,
                    "present": False,
                    "idle": False,
                    "detail": "module not reported by hl-smi",
                }
            )
            continue
        mem = row["memory_used_mib"]
        util = row["utilization_aip_pct"]
        idle = (0 <= mem <= IDLE_HL_SMI_MEM_MIB_MAX) and (util == 0)
        if not idle:
            all_idle = False
        mod_rows.append(
            {
                "module_id": m,
                "present": True,
                "memory_used_mib": mem,
                "utilization_aip_pct": util,
                "idle": idle,
            }
        )
    checks.append(
        {
            "name": "hl_smi_idle",
            "status": "PASS" if all_idle else "FAIL",
            "detail": (
                "; ".join(
                    f"m{r['module_id']}="
                    f"{r.get('memory_used_mib', '?')}MiB/{r.get('utilization_aip_pct', '?')}%"
                    for r in mod_rows
                )
                + (f" err={hl_error}" if hl_error else "")
            ),
        }
    )
    snapshot["hl_smi"] = {
        "cmd": hl_smi_cmd,
        "rc": hl_res["rc"],
        "error": hl_error,
        "modules": mod_rows,
        "all_idle": all_idle,
        "cards": list(cards.values()),
    }

    # 3. Optional host/hardware environment gate.
    env_check_res: dict[str, Any] | None = None
    if args.run_env_check:
        print(f"[preflight] $ {format_cmd(env_check_cmd)}", flush=True)
        env_run = run_subprocess(
            env_check_cmd,
            env=provenance_env(mod_csv),
            cwd=REPO_ROOT,
            echo=True,
        )
        fp_obj = load_json_if(env_path)
        passed_env = env_run["rc"] == 0 and (
            not isinstance(fp_obj, dict) or fp_obj.get("passed", True) is True
        )
        env_check_res = {
            "cmd": env_check_cmd,
            "rc": env_run["rc"],
            "seconds": env_run["seconds"],
            "out": str(env_path),
            "passed": passed_env,
            "error": env_run.get("error"),
        }
        checks.append(
            {
                "name": "preflight_env_check",
                "status": "PASS" if passed_env else "FAIL",
                "detail": f"rc={env_run['rc']} out={env_path}",
            }
        )
    snapshot["env_check"] = env_check_res
    snapshot["passed"] = all(c["status"] == "PASS" for c in checks)

    print(f"=== Pre-flight (modules={mod_csv}) ===")
    for c in checks:
        print(f"  [{c['status']:4s}] {c['name']:20s}: {c['detail']}")
    print(f"=== PREFLIGHT RESULT: {'PASS' if snapshot['passed'] else 'FAIL'} ===")
    write_json(args.out, snapshot)
    if args.out:
        print(f"[preflight] snapshot -> {args.out}")
    return 0 if snapshot["passed"] else 1


# ---------------------------------------------------------------------------
# Subcommand: l0
# ---------------------------------------------------------------------------

RE_WARNING_LINE = re.compile(r"\bwarning\s*:", re.IGNORECASE)


def cmd_l0(args: argparse.Namespace) -> int:
    guard = validate_guardrails(args)
    floor = load_floor_or_die(args.floor)
    verify_required_tools_or_die()
    mod_csv: str = guard["modules_csv"]
    build_dir = pathlib.Path(args.build_dir)
    work_dir = pathlib.Path(L0_WORK_DIR)
    jobs = max(1, int(args.jobs))

    build_cmd = silicon_prefix(["cmake", "--build", str(build_dir), f"-j{jobs}"])
    bash_exe = shutil.which("bash")
    direct_cmd = silicon_prefix(
        [bash_exe or "bash", "tools/check_direct_kernels.sh", str(build_dir / "tpc")]
    )
    tpc_abi_cmd = silicon_prefix([py_exe(), "tools/check_tpc_abi.py"])
    static_guard_cmd = silicon_prefix([py_exe(), "tools/check_static_guards.py"])
    layer_iso_cmd = silicon_prefix(
        [py_exe(), "tools/check_layer_isolation.py", "--build-dir", str(build_dir)]
    )
    hygiene_cmd = silicon_prefix([py_exe(), "tools/check_oss_hygiene.py"])

    if args.dry_run:
        print("\n=== [dry-run] l0 ===")
        if args.skip_build:
            print("  (a) build: skipped (--skip-build)")
        else:
            print(f"  HABANA_VISIBLE_MODULES={mod_csv}")
            print(f"  (a) $ {format_cmd(build_cmd)}")
            print("      count warnings (excluding machine_unroll), assert BUILD_WARNINGS_NON_UNROLL == 0")
        print("  (b) unit test binaries (present ones execute; absent ones recorded as skipped):")
        for name in L0_TEST_BINARIES:
            b = resolve_binary(build_dir, name)
            print(f"      - {name:34s} {'PRESENT ' + str(b) if b else 'absent -> skipped'}")
        print(f"  (c) $ {format_cmd(direct_cmd)}")
        print(f"  (d) $ {format_cmd(tpc_abi_cmd)}")
        print(f"  (e) $ {format_cmd(static_guard_cmd)}")
        print(f"  (f) $ {format_cmd(layer_iso_cmd)}")
        print(
            f"  (g) nm -C {build_dir}/CMakeFiles/*/src/mistral5*.cpp.o  "
            "-> counting dsv41|engram symbols (assert NM_M5_DSV41_ENGRAM == 0)"
        )
        print(f"  (h) $ {format_cmd(hygiene_cmd)}")
        print(
            f"  floor: {args.floor} (source_tag={floor.get('source_tag')}), "
            f"invariants: build_warnings_non_unroll={floor['invariants']['build_warnings_non_unroll']} "
            f"nm_m5_dsv41_engram={floor['invariants']['nm_m5_dsv41_engram']}"
        )
        if args.out:
            print(f"  JSON report -> {args.out}")
        return 0

    work_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "schema": "g2m_l0_report_v1",
        "timestamp_utc": now_utc(),
        "build_dir": str(build_dir),
        "modules": mod_csv,
        "floor_source_tag": floor.get("source_tag"),
        "build": {},
        "tests": {},
        "checks": {},
        "invariants": {},
    }
    env = provenance_env(mod_csv)
    warnings_total = 0
    warnings_unroll = 0

    # (a) Build + warning count.
    if args.skip_build:
        report["build"] = {
            "skipped": True,
            "passed": True,
            "warnings_total": None,
            "warnings_machine_unroll": None,
            "warnings_non_unroll": None,
        }
    else:
        print(f"[l0] (a) $ {format_cmd(build_cmd)}", flush=True)
        warn_state = {"total": 0, "unroll": 0}

        def _warn_cb(line: str) -> None:
            if RE_WARNING_LINE.search(line):
                warn_state["total"] += 1
                if "machine_unroll" in line.lower():
                    warn_state["unroll"] += 1

        bres = run_subprocess(
            build_cmd,
            env=env,
            cwd=REPO_ROOT,
            log_path=work_dir / "build.log",
            line_cb=_warn_cb,
            echo=False,
            capture_limit=256_000,
        )
        warnings_total = warn_state["total"]
        warnings_unroll = warn_state["unroll"]
        warnings_non_unroll = warnings_total - warnings_unroll
        build_passed = bres["rc"] == 0 and warnings_non_unroll == 0
        report["build"] = {
            "skipped": False,
            "passed": build_passed,
            "rc": bres["rc"],
            "seconds": bres["seconds"],
            "warnings_total": warnings_total,
            "warnings_machine_unroll": warnings_unroll,
            "warnings_non_unroll": warnings_non_unroll,
            "log": str(work_dir / "build.log"),
            "error": bres.get("error"),
        }
        print(
            f"[l0] build rc={bres['rc']} warnings_total={warnings_total} "
            f"warnings_non_unroll={warnings_non_unroll} -> {'PASS' if build_passed else 'FAIL'}",
            flush=True,
        )

    # (b) Unit test binaries present in build dir.
    for name in L0_TEST_BINARIES:
        binary = resolve_binary(build_dir, name)
        if binary is None:
            report["tests"][name] = {
                "status": "skipped",
                "reason": "binary not present in build dir",
                "binary": None,
            }
            print(f"[l0] (b) {name:34s} SKIP (absent)")
            continue
        tcmd = silicon_prefix([str(binary)])
        print(f"[l0] (b) $ {format_cmd(tcmd)}", flush=True)
        tres = run_subprocess(
            tcmd,
            env=env,
            cwd=REPO_ROOT,
            log_path=work_dir / f"{name}.log",
            echo=False,
        )
        status = "pass" if tres["rc"] == 0 else "fail"
        report["tests"][name] = {
            "status": status,
            "rc": tres["rc"],
            "seconds": tres["seconds"],
            "binary": str(binary),
            "log": str(work_dir / f"{name}.log"),
            "error": tres.get("error"),
        }
        print(f"[l0] (b) {name:34s} {status.upper()} rc={tres['rc']} ({tres['seconds']}s)", flush=True)

    # (c) Direct TPC kernel safety gate.
    if not bash_exe:
        report["checks"]["check_direct_kernels"] = {
            "status": "fail",
            "rc": 127,
            "error": "bash not found in PATH",
        }
        print("[l0] (c) check_direct_kernels FAIL (bash not found)", flush=True)
    else:
        print(f"[l0] (c) $ {format_cmd(direct_cmd)}", flush=True)
        dres = run_subprocess(
            direct_cmd,
            env=env,
            cwd=REPO_ROOT,
            log_path=work_dir / "check_direct_kernels.log",
            echo=False,
        )
        parsed_direct: dict[str, Any] = {}
        m = re.search(r"PASS:\s*all\s+(\d+)\s+direct TPC kernels", dres.get("output") or "")
        if m:
            parsed_direct["direct_kernels"] = int(m.group(1))
        status = "pass" if dres["rc"] == 0 else "fail"
        report["checks"]["check_direct_kernels"] = {
            "status": status,
            "rc": dres["rc"],
            "seconds": dres["seconds"],
            "log": str(work_dir / "check_direct_kernels.log"),
            "parsed": parsed_direct,
            "error": dres.get("error"),
        }
        print(f"[l0] (c) check_direct_kernels {status.upper()} rc={dres['rc']}", flush=True)

    # (d) TPC ABI static guard.
    print(f"[l0] (d) $ {format_cmd(tpc_abi_cmd)}", flush=True)
    ares = run_subprocess(
        tpc_abi_cmd,
        env=env,
        cwd=REPO_ROOT,
        log_path=work_dir / "check_tpc_abi.log",
        echo=False,
    )
    parsed_abi: dict[str, Any] = {}
    m = re.search(
        r"checked\s+(\d+)\s+call sites across\s+(\d+)\s+kernels", ares.get("output") or ""
    )
    if m:
        parsed_abi["call_sites"] = int(m.group(1))
        parsed_abi["kernels"] = int(m.group(2))
    status = "pass" if ares["rc"] == 0 else "fail"
    report["checks"]["check_tpc_abi"] = {
        "status": status,
        "rc": ares["rc"],
        "seconds": ares["seconds"],
        "log": str(work_dir / "check_tpc_abi.log"),
        "parsed": parsed_abi,
        "error": ares.get("error"),
    }
    print(f"[l0] (d) check_tpc_abi {status.upper()} rc={ares['rc']} parsed={parsed_abi}", flush=True)

    # (e) Phase 4A static guards.
    print(f"[l0] (e) $ {format_cmd(static_guard_cmd)}", flush=True)
    sres = run_subprocess(
        static_guard_cmd,
        env=env,
        cwd=REPO_ROOT,
        log_path=work_dir / "check_static_guards.log",
        echo=False,
    )
    status = "pass" if sres["rc"] == 0 else "fail"
    report["checks"]["check_static_guards"] = {
        "status": status,
        "rc": sres["rc"],
        "seconds": sres["seconds"],
        "log": str(work_dir / "check_static_guards.log"),
        "error": sres.get("error"),
    }
    print(f"[l0] (e) check_static_guards {status.upper()} rc={sres['rc']}", flush=True)

    # (f) Archive-level layer isolation.
    print(f"[l0] (f) $ {format_cmd(layer_iso_cmd)}", flush=True)
    lres = run_subprocess(
        layer_iso_cmd,
        env=env,
        cwd=REPO_ROOT,
        log_path=work_dir / "check_layer_isolation.log",
        echo=False,
    )
    status = "pass" if lres["rc"] == 0 else "fail"
    report["checks"]["check_layer_isolation"] = {
        "status": status,
        "rc": lres["rc"],
        "seconds": lres["seconds"],
        "log": str(work_dir / "check_layer_isolation.log"),
        "error": lres.get("error"),
    }
    print(f"[l0] (f) check_layer_isolation {status.upper()} rc={lres['rc']}", flush=True)

    # (g) Cross-symbol check: nm -C across mistral5 objects must have 0 dsv41|engram symbols.
    nm_res = nm_m5_cross_symbol_check(build_dir)
    report["checks"]["nm_m5_dsv41_engram"] = nm_res
    print(
        f"[l0] (g) nm_m5_dsv41_engram {'PASS' if nm_res['passed'] else 'FAIL'} "
        f"count={nm_res.get('count')} objects={nm_res.get('objects')}",
        flush=True,
    )

    # (h) OSS hygiene gate.
    print(f"[l0] (h) $ {format_cmd(hygiene_cmd)}", flush=True)
    hres = run_subprocess(
        hygiene_cmd,
        env=env,
        cwd=REPO_ROOT,
        log_path=work_dir / "check_oss_hygiene.log",
        echo=False,
    )
    status = "pass" if hres["rc"] == 0 else "fail"
    report["checks"]["check_oss_hygiene"] = {
        "status": status,
        "rc": hres["rc"],
        "seconds": hres["seconds"],
        "log": str(work_dir / "check_oss_hygiene.log"),
        "error": hres.get("error"),
    }
    print(f"[l0] (h) check_oss_hygiene {status.upper()} rc={hres['rc']}", flush=True)

    tests_ok = all(t["status"] in ("pass", "skipped") for t in report["tests"].values())
    checks_ok = all(c.get("status") == "pass" for c in report["checks"].values())
    build_ok = bool(report["build"].get("passed", False))
    inv = floor.get("invariants", {})
    report["invariants"] = {
        "BUILD_WARNINGS_NON_UNROLL": (
            report["build"].get("warnings_non_unroll")
            if not report["build"].get("skipped")
            else 0
        ),
        "BUILD_WARNINGS_TOTAL": (
            report["build"].get("warnings_total") if not report["build"].get("skipped") else 0
        ),
        "NM_M5_DSV41_ENGRAM": nm_res.get("count"),
        "TPC_DIRECT_KERNELS": (
            report["checks"].get("check_direct_kernels", {}).get("parsed", {}).get("direct_kernels")
        ),
        "TPC_ABI_CALL_SITES": (
            report["checks"].get("check_tpc_abi", {}).get("parsed", {}).get("call_sites")
        ),
        "TPC_ABI_MISMATCHES": (
            0 if report["checks"]["check_tpc_abi"]["status"] == "pass" else None
        ),
        "LAYER_ISOLATION_LEAKS": (
            0 if report["checks"]["check_layer_isolation"]["status"] == "pass" else None
        ),
        "OSS_HYGIENE_ISSUES": (
            0 if report["checks"]["check_oss_hygiene"]["status"] == "pass" else None
        ),
        "floor_build_warnings_non_unroll": inv.get("build_warnings_non_unroll"),
        "floor_nm_m5_dsv41_engram": inv.get("nm_m5_dsv41_engram"),
    }
    report["passed"] = bool(build_ok and tests_ok and checks_ok)
    print(f"=== L0 RESULT: {'PASS' if report['passed'] else 'FAIL'} ===")
    write_json(args.out, report)
    if args.out:
        print(f"[l0] report -> {args.out}")
    return 0 if report["passed"] else 1


def nm_m5_cross_symbol_check(build_dir: pathlib.Path) -> dict[str, Any]:
    objs = sorted(build_dir.glob("CMakeFiles/*/src/mistral5*.cpp.o"))
    if not objs:
        return {
            "status": "fail",
            "passed": False,
            "count": None,
            "objects": 0,
            "hits": [],
            "error": f"no objects matched {build_dir}/CMakeFiles/*/src/mistral5*.cpp.o",
        }
    nm_exe = shutil.which("nm")
    if not nm_exe:
        return {
            "status": "fail",
            "passed": False,
            "count": None,
            "objects": len(objs),
            "hits": [],
            "error": "nm not found in PATH",
        }
    pat = re.compile(r"dsv41|engram", re.IGNORECASE)
    hits: list[str] = []
    symbol_lines = 0
    for obj in objs:
        r = run_subprocess([nm_exe, "-C", str(obj)])
        if r["rc"] != 0:
            return {
                "status": "fail",
                "passed": False,
                "count": None,
                "objects": len(objs),
                "hits": hits[:50],
                "error": f"nm failed on {obj}: rc={r['rc']} {r.get('error') or ''}",
            }
        for ln in (r.get("output") or "").splitlines():
            symbol_lines += 1
            if pat.search(ln):
                hits.append(f"{obj.name}: {ln.strip()}")
    count = len(hits)
    return {
        "status": "pass" if count == 0 else "fail",
        "passed": count == 0,
        "count": count,
        "objects": len(objs),
        "symbol_lines": symbol_lines,
        "hits": hits[:50],
        "error": None,
    }


# ---------------------------------------------------------------------------
# Subcommand: l1
# ---------------------------------------------------------------------------


def parse_l1_cases(raw: str) -> list[str]:
    cases = [c.strip() for c in str(raw).split(",") if c.strip()]
    if not cases:
        fatal("--cases must not be empty")
    bad = [c for c in cases if c not in L1_CASE_SPECS]
    if bad:
        fatal(f"unknown --cases entries {bad}; valid cases: {', '.join(L1_CASE_SPECS)}")
    return cases


def build_l1_plan(args: argparse.Namespace, guard: dict[str, Any]) -> dict[str, Any]:
    mod_csv: str = guard["modules_csv"]
    build_dir = pathlib.Path(args.build_dir)
    binary = resolve_binary(build_dir, "g2m_mistral5_test") or (build_dir / "g2m_mistral5_test")
    g2w = args.g2w or "<G2W_PATH>"
    tekken = args.tekken or "<TEKKEN_JSON>"
    mme_desc = args.mme_desc or "./mme_descs_m5"
    work_dir = pathlib.Path(args.work_dir)
    base = [
        str(binary),
        "--g2w",
        g2w,
        "--tekken",
        tekken,
        "--mme-desc",
        mme_desc,
    ]
    tp1_mod = ["--module", "0"]
    tp4_mod = ["--modules", mod_csv]

    steps: list[dict[str, Any]] = []

    def add_micro(name: str, mod_args: list[str], flag: str) -> None:
        steps.append(
            {
                "name": name,
                "kind": "micro",
                "parse": name,
                "cmd": base + mod_args + ["--kv-cap", "4096", flag],
                "log": str(work_dir / f"{name}.log"),
            }
        )

    def add_bench(name: str, mod_args: list[str]) -> None:
        steps.append(
            {
                "name": name,
                "kind": "bench",
                "parse": name,
                "cmd": base
                + mod_args
                + ["--kv-cap", "4096", "--bench-batch", "1,2,4,8", "--steps", "20"],
                "log": str(work_dir / f"{name}.log"),
            }
        )

    if args.quick:
        cases = ["tp4_4k"]
        add_bench("bench_tp4", tp4_mod)
    else:
        cases = parse_l1_cases(args.cases)
        add_micro("topk_tp1", tp1_mod, "--test-topk")
        add_micro("gdp_wy_tp4", tp4_mod, "--test-gdp-wy")
        add_micro("sram_moe_tp1", tp1_mod, "--test-sram-moe")
        add_micro("sram_moe_tp4", tp4_mod, "--test-sram-moe")
        add_bench("bench_tp1", tp1_mod)
        add_bench("bench_tp4", tp4_mod)

    for case in cases:
        spec = L1_CASE_SPECS[case]
        mod_args = tp4_mod if spec["world"] == 4 else tp1_mod
        case_dir = work_dir / case
        prefix = str(case_dir / case)
        cmd = (
            base
            + mod_args
            + [
                "--mtp",
                "--profile-m5",
                "--profile-dsa-only",
                "--profile-out",
                prefix,
                "--kv-cap",
                str(spec["kv_cap"]),
                "--profile-pos",
                str(spec["profile_pos"]),
            ]
        )
        steps.append(
            {
                "name": f"profile_{case}",
                "kind": "profile",
                "case": case,
                "cmd": cmd,
                "profile_prefix": prefix,
                "kv_cap": spec["kv_cap"],
                "profile_pos": spec["profile_pos"],
                "log": str(case_dir / "stdout.log"),
            }
        )
    return {
        "binary": binary,
        "cases": cases,
        "work_dir": work_dir,
        "steps": steps,
        "base": base,
        "tp1_mod": tp1_mod,
        "tp4_mod": tp4_mod,
    }


def print_l1_plan(args: argparse.Namespace, guard: dict[str, Any], floor: dict[str, Any]) -> None:
    plan = build_l1_plan(args, guard)
    mod_csv: str = guard["modules_csv"]
    print("\n=== [dry-run] l1 ===")
    print(f"  binary: {plan['binary']} ({'present' if plan['binary'].is_file() else 'absent'})")
    print(f"  floor: {args.floor} (source_tag={floor.get('source_tag')})")
    print(f"  work_dir: {plan['work_dir']}")
    print(f"  cases: {', '.join(plan['cases'])}  quick={bool(args.quick)}")
    print(
        "  read-only pre/post prod health check: GET "
        f"{DEFAULT_PROD_HEALTH_URL} (never sends anything else to :8081)"
    )
    for st in plan["steps"]:
        full = silicon_prefix(st["cmd"])
        print(f"  [{st['name']}] HABANA_VISIBLE_MODULES={mod_csv}")
        print(f"    $ {format_cmd(full)}")
        if st["kind"] == "profile":
            print(
                f"    -> parses {st['profile_prefix']}_*_r0.csv  "
                f"(kv_cap={st['kv_cap']} profile_pos={st['profile_pos']})"
            )
    if args.baseline_50mhz:
        print(f"  baseline-50mhz diff -> {args.baseline_50mhz}")
    if args.out:
        print(f"  JSON report -> {args.out}")


def collect_case_traces(prefix: pathlib.Path) -> tuple[dict[str, Any], list[str]]:
    traces: dict[str, Any] = {}
    files: list[str] = []
    parent = prefix.parent
    name = prefix.name
    if not parent.is_dir():
        return traces, files
    suffix = "_r0.csv"
    for p in sorted(parent.glob(f"{name}_*_r0.csv")):
        if not p.name.endswith(suffix):
            continue
        stem = p.name[len(name) + 1 : -len(suffix)]
        if not stem:
            continue
        traces[stem] = parse_tick_csv(p)
        files.append(str(p))
    rank_files = sorted(str(x) for x in parent.glob(f"{name}_*_r*.csv"))
    return traces, rank_files


def cmd_l1(args: argparse.Namespace) -> int:
    guard = validate_guardrails(args)
    floor = load_floor_or_die(args.floor)
    verify_required_tools_or_die()
    mod_csv: str = guard["modules_csv"]

    if args.dry_run:
        print_l1_plan(args, guard, floor)
        return 0

    plan = build_l1_plan(args, guard)
    if not args.g2w or not args.tekken:
        fatal("l1 requires --g2w PATH and --tekken PATH for real runs", 2)
    if not plan["binary"].is_file():
        fatal(f"l1 binary not found: {plan['binary']} (build with `l0` first)", 2)

    work_dir: pathlib.Path = plan["work_dir"]
    work_dir.mkdir(parents=True, exist_ok=True)
    env = provenance_env(mod_csv)

    # Read-only production health checks (never write to :8081).
    prod_pre = http_get_json_url(DEFAULT_PROD_HEALTH_URL, timeout=4.0)
    prod_post: dict[str, Any] = {}

    micro: dict[str, Any] = {}
    sram_moe_acc: dict[str, Any] = {}
    bench_batch: dict[str, Any] = {}
    cases_out: dict[str, Any] = {}
    step_records: list[dict[str, Any]] = []
    all_steps_ok = True

    for st in plan["steps"]:
        full_cmd = silicon_prefix(st["cmd"])
        print(f"[l1][{st['name']}] $ {format_cmd(full_cmd)}", flush=True)
        if st["kind"] == "profile":
            prefix = pathlib.Path(st["profile_prefix"])
            prefix.parent.mkdir(parents=True, exist_ok=True)
            # Clear stale rank CSVs from any previous run so parsing is deterministic.
            for old in prefix.parent.glob(f"{prefix.name}_*_r*.csv"):
                try:
                    old.unlink()
                except OSError:
                    pass
        log_path = pathlib.Path(st["log"])
        log_path.parent.mkdir(parents=True, exist_ok=True)
        res = run_subprocess(
            full_cmd,
            env=env,
            cwd=REPO_ROOT,
            log_path=log_path,
            echo=True,
            capture_limit=16_000_000,
        )
        output = res.get("output") or ""
        step_ok = res["rc"] == 0
        all_steps_ok = all_steps_ok and step_ok
        step_records.append(
            {
                "name": st["name"],
                "kind": st["kind"],
                "rc": res["rc"],
                "seconds": res["seconds"],
                "passed": step_ok,
                "log": str(log_path),
                "error": res.get("error"),
            }
        )
        if not step_ok:
            eprint(
                f"[l1][WARN] step {st['name']} failed rc={res['rc']} "
                f"error={res.get('error')} log={log_path}"
            )

        if st["kind"] == "micro":
            name = st["name"]
            if name == "topk_tp1":
                micro["topk_tp1"] = parse_topk_result(output)
            elif name == "gdp_wy_tp4":
                micro["gdp_wy_tp4"] = parse_gdp_wy_result(output)
            elif name == "sram_moe_tp1":
                sram_moe_acc.update(parse_sram_moe_result(output))
                micro["sram_moe_t128"] = dict(sram_moe_acc)
            elif name == "sram_moe_tp4":
                sram_moe_acc.update(parse_sram_moe_result(output))
                micro["sram_moe_t128"] = dict(sram_moe_acc)
        elif st["kind"] == "bench":
            tp_key = "tp1" if st["name"] == "bench_tp1" else "tp4"
            bench_batch[tp_key] = parse_bench_batch_result(output)
        elif st["kind"] == "profile":
            case = st["case"]
            prefix = pathlib.Path(st["profile_prefix"])
            traces, rank_files = collect_case_traces(prefix)
            prof = parse_m5_prof_done(output)
            mtp3 = parse_m5_mtp3(output)
            case_obj: dict[str, Any] = {
                "case": case,
                "returncode": res["rc"],
                "seconds": res["seconds"],
                "log": str(log_path),
                "profile_prefix": str(prefix),
                "rank_files": rank_files,
                "total_dropped": prof.get("total_dropped"),
                "code_pool_mib": prof.get("code_pool_mib"),
                "free_gib": prof.get("free_gib"),
                "free_total_gib": prof.get("free_total_gib"),
                "traces": traces,
                "mtp3": mtp3,
            }
            cases_out[case] = case_obj
            print(
                f"[l1][{case}] traces={sorted(traces.keys())} "
                f"total_dropped={case_obj['total_dropped']} "
                f"code_pool_mib={case_obj['code_pool_mib']} free_gib={case_obj['free_gib']}",
                flush=True,
            )

    prod_post = http_get_json_url(DEFAULT_PROD_HEALTH_URL, timeout=4.0)

    summary: dict[str, Any] = {
        "schema": "g2m_l1_summary_v1",
        "timestamp_utc": now_utc(),
        "build_dir": str(args.build_dir),
        "modules": mod_csv,
        "quick": bool(args.quick),
        "work_dir": str(work_dir),
        "floor_path": args.floor,
        "prod_health_pre": {
            "url": prod_pre["url"],
            "ok": prod_pre["ok"],
            "status": prod_pre.get("status"),
            "error": prod_pre.get("error"),
        },
        "prod_health_post": {
            "url": prod_post["url"],
            "ok": prod_post["ok"],
            "status": prod_post.get("status"),
            "error": prod_post.get("error"),
        },
        "steps": step_records,
        "cases": cases_out,
        "bench_batch": bench_batch,
        "micro": micro,
        "passed": bool(all_steps_ok),
    }
    summary["floor_diff"] = compare_l1_to_floor(summary, floor)
    if args.baseline_50mhz:
        base_obj = load_json_if(args.baseline_50mhz)
        if base_obj is None:
            eprint(f"[l1][WARN] --baseline-50mhz unreadable: {args.baseline_50mhz}")
            summary["baseline_diff"] = {"baseline_path": args.baseline_50mhz, "error": "unreadable"}
        else:
            summary["baseline_diff"] = compare_l1_to_baseline(
                summary, base_obj, args.baseline_50mhz
            )
    # Mirror case keys directly at top level for convenience/compatibility.
    for case_key, case_val in cases_out.items():
        summary[case_key] = case_val

    write_json(args.out, summary)
    if args.out:
        print(f"[l1] summary -> {args.out}")
    print(f"=== L1 RESULT: {'PASS' if summary['passed'] else 'FAIL'} ===")
    return 0 if summary["passed"] else 1


# ---------------------------------------------------------------------------
# Server lifecycle + SSE helpers (used by l2)
# ---------------------------------------------------------------------------


def launch_server(cmd: Sequence[str], env: dict[str, str], log_path: pathlib.Path) -> tuple[subprocess.Popen[Any], Any]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_f = open(log_path, "w", encoding="utf-8", newline="\n")
    kwargs: dict[str, Any] = {
        "stdout": log_f,
        "stderr": subprocess.STDOUT,
        "cwd": str(REPO_ROOT),
        "env": env,
    }
    if hasattr(os, "setsid"):
        kwargs["preexec_fn"] = os.setsid
    try:
        proc = subprocess.Popen([str(c) for c in cmd], **kwargs)
    except Exception:
        log_f.close()
        raise
    return proc, log_f


def wait_ready(
    base_url: str,
    proc: subprocess.Popen[Any],
    timeout_s: float,
) -> dict[str, Any]:
    health_url = base_url.rstrip("/") + "/health"
    deadline = time.time() + timeout_s
    last_err = "no response yet"
    while time.time() < deadline:
        rc = proc.poll()
        if rc is not None:
            raise RuntimeError(f"server exited prematurely with rc={rc}")
        r = http_get_json_url(health_url, timeout=3.0)
        if r["ok"] and isinstance(r["json"], dict) and r["json"].get("status", "ok") == "ok":
            return r["json"]
        last_err = str(r.get("error"))
        time.sleep(1.0)
    raise TimeoutError(f"server not healthy at {health_url} within {timeout_s:.0f}s ({last_err})")


def stop_server(proc: subprocess.Popen[Any] | None, grace_s: float = SERVER_SIGTERM_GRACE_S) -> dict[str, Any]:
    """Gracefully SIGTERM the owned process group, wait up to grace_s, then SIGKILL.

    Never uses `pkill -f`; only signals the exact process/group this harness spawned.
    """
    if proc is None:
        return {"rc": None, "seconds": 0.0, "sigterm_sent": False, "sigkill_fallback": False}
    if proc.poll() is not None:
        return {
            "rc": proc.returncode,
            "seconds": 0.0,
            "sigterm_sent": False,
            "sigkill_fallback": False,
            "already_exited": True,
        }
    pgid: int | None = None
    try:
        if hasattr(os, "getpgid"):
            pgid = os.getpgid(proc.pid)
    except Exception:
        pgid = None
    t0 = time.perf_counter()
    sigterm_sent = False
    try:
        if pgid is not None and hasattr(os, "killpg"):
            os.killpg(pgid, signal.SIGTERM)
        else:
            proc.terminate()
        sigterm_sent = True
    except ProcessLookupError:
        pass
    except Exception:
        pass
    deadline = time.time() + grace_s
    while time.time() < deadline:
        if proc.poll() is not None:
            break
        time.sleep(0.2)
    forced = False
    if proc.poll() is None:
        forced = True
        try:
            if pgid is not None and hasattr(os, "killpg"):
                os.killpg(pgid, signal.SIGKILL)
            else:
                proc.kill()
        except Exception:
            pass
        try:
            proc.wait(timeout=5.0)
        except Exception:
            pass
    return {
        "rc": proc.poll(),
        "seconds": round(time.perf_counter() - t0, 3),
        "sigterm_sent": sigterm_sent,
        "sigkill_fallback": forced,
    }


SSE_DRAIN_PROMPT = (
    "Write a detailed 500-word technical essay explaining continuous batching, paged KV cache "
    "management, and speculative decoding verification in modern LLM inference servers."
)


def active_sse_sigterm_drain(
    proc: subprocess.Popen[Any],
    base_url: str,
    model: str,
    *,
    max_tokens: int = 512,
    grace_s: float = SERVER_SIGTERM_GRACE_S,
) -> dict[str, Any]:
    """Open an active SSE stream, send SIGTERM to the server, and verify graceful drain."""
    state: dict[str, Any] = {
        "bytes": 0,
        "data_chunks": 0,
        "first_token_ms": None,
        "finish_reason": None,
        "error": None,
        "sigterm_rc": None,
        "stop_seconds": None,
        "sigkill_fallback": False,
        "drained": False,
    }
    first_evt = threading.Event()
    done_evt = threading.Event()
    t_start = time.perf_counter()

    def _worker() -> None:
        url = base_url.rstrip("/") + "/v1/chat/completions"
        body = {
            "model": model,
            "messages": [{"role": "user", "content": SSE_DRAIN_PROMPT}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": True,
        }
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            url, data=data, headers={"Content-Type": "application/json"}, method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=180.0) as resp:
                while True:
                    raw = resp.readline()
                    if not raw:
                        break
                    state["bytes"] += len(raw)
                    line = raw.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    try:
                        ev = json.loads(payload)
                    except json.JSONDecodeError:
                        continue
                    ch0 = (ev.get("choices") or [{}])[0]
                    if ch0.get("finish_reason") is not None:
                        state["finish_reason"] = ch0.get("finish_reason")
                    delta = ch0.get("delta") or {}
                    txt = delta.get("content") or delta.get("reasoning_content") or ""
                    if txt:
                        state["data_chunks"] += 1
                        if state["first_token_ms"] is None:
                            state["first_token_ms"] = round((time.perf_counter() - t_start) * 1000.0, 1)
                        first_evt.set()
        except Exception as exc:
            state["error"] = repr(exc)
        finally:
            done_evt.set()

    worker = threading.Thread(target=_worker, daemon=True, name="g2m-sse-drain")
    worker.start()

    # Wait (bounded) until the stream is actively emitting tokens.
    wait_deadline = time.time() + 45.0
    while time.time() < wait_deadline and not first_evt.is_set() and not done_evt.is_set():
        time.sleep(0.05)
    time.sleep(0.2)

    stop_info = stop_server(proc, grace_s=grace_s)
    state["sigterm_rc"] = stop_info.get("rc")
    state["stop_seconds"] = stop_info.get("seconds")
    state["sigkill_fallback"] = stop_info.get("sigkill_fallback", False)
    worker.join(timeout=grace_s + 5.0)
    state["drained"] = not worker.is_alive()
    return state


# ---------------------------------------------------------------------------
# Lightweight stdlib SSE benchmark (DP4 / DP2xTP2 sessions)
# ---------------------------------------------------------------------------

SSE_BENCH_TOPICS: tuple[str, ...] = (
    "distributed consensus and Raft log replication",
    "PCIe peer-to-peer DMA ring buffer scheduling",
    "lock-free multi-producer concurrent queues",
    "HBM channel interleaving and bank conflicts",
    "speculative tree attention verification",
    "RoPE positional embedding scaling",
    "FP8 block-quantized GEMM pipelines",
    "continuous batching KV slot management",
)


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return float(s[0])
    k = (len(s) - 1) * (pct / 100.0)
    f = int(math.floor(k))
    c = min(f + 1, len(s) - 1)
    if f == c:
        return float(s[f])
    return float(s[f] * (c - k) + s[c] * (k - f))


def _sse_bench_one(
    base_url: str, model: str, prompt: str, max_tokens: int, timeout: float
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
    }
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    t0 = time.perf_counter()
    first_t: float | None = None
    chunk_times: list[float] = []
    chunks = 0
    finish: str | None = None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    ev = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                ch0 = (ev.get("choices") or [{}])[0]
                if ch0.get("finish_reason") is not None:
                    finish = str(ch0.get("finish_reason"))
                delta = ch0.get("delta") or {}
                txt = delta.get("content") or delta.get("reasoning_content") or ""
                if txt:
                    now = time.perf_counter()
                    if first_t is None:
                        first_t = now
                    chunk_times.append(now)
                    chunks += 1
        t_end = time.perf_counter()
        if first_t is None:
            first_t = t_end
        itls_ms = [
            (chunk_times[i] - chunk_times[i - 1]) * 1000.0 for i in range(1, len(chunk_times))
        ]
        return {
            "ok": True,
            "t_start": t0,
            "t_first": first_t,
            "t_end": t_end,
            "chunks": chunks,
            "finish_reason": finish,
            "ttft_ms": (first_t - t0) * 1000.0,
            "itls_ms": itls_ms,
        }
    except Exception as exc:
        t_end = time.perf_counter()
        return {
            "ok": False,
            "t_start": t0,
            "t_first": t_end,
            "t_end": t_end,
            "chunks": 0,
            "finish_reason": None,
            "ttft_ms": (t_end - t0) * 1000.0,
            "itls_ms": [],
            "error": repr(exc),
        }


def run_sse_bench(
    base_url: str,
    model: str,
    concurrency: int,
    *,
    max_tokens: int = 128,
    timeout: float = 600.0,
) -> dict[str, Any]:
    health0 = http_get_json_url(base_url.rstrip("/") + "/health", timeout=10.0)
    tok0 = 0
    if health0["ok"] and isinstance(health0["json"], dict):
        tok0 = int(health0["json"].get("total_gen_tokens", 0) or 0)
    prompts = [
        f"[Stream #{i:02d}] Write a detailed technical note on "
        f"{SSE_BENCH_TOPICS[i % len(SSE_BENCH_TOPICS)]}, scenario variant #{i}."
        for i in range(concurrency)
    ]
    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        futs = [
            pool.submit(_sse_bench_one, base_url, model, prompts[i], max_tokens, timeout)
            for i in range(concurrency)
        ]
        for fut in concurrent.futures.as_completed(futs):
            results.append(fut.result())
    wall = time.perf_counter() - t0
    health1 = http_get_json_url(base_url.rstrip("/") + "/health", timeout=10.0)
    tok_delta = 0
    if health1["ok"] and isinstance(health1["json"], dict):
        tok_delta = int(health1["json"].get("total_gen_tokens", 0) or 0) - tok0
    ok_results = [r for r in results if r.get("ok")]
    chunks_sum = sum(int(r.get("chunks", 0)) for r in ok_results)
    total_tokens = tok_delta if tok_delta > 0 else chunks_sum
    e2e_tps = total_tokens / max(wall, 1e-3)
    ttfts = [float(r["ttft_ms"]) for r in ok_results]
    itls = [x for r in ok_results for x in r.get("itls_ms", [])]
    return {
        "concurrency": concurrency,
        "ok": len(ok_results),
        "total": concurrency,
        "token_source": "health" if tok_delta > 0 else "sse_chunks",
        "total_tokens": int(total_tokens),
        "wall_s": round(wall, 3),
        "e2e_tps": round(e2e_tps, 2),
        "usr_tps": round(e2e_tps / max(1, concurrency), 2),
        "ttft_p50_ms": round(_percentile(ttfts, 50.0), 1),
        "ttft_p99_ms": round(_percentile(ttfts, 99.0), 1),
        "itl_p50_ms": round(_percentile(itls, 50.0), 2),
        "itl_p99_ms": round(_percentile(itls, 99.0), 2),
        "finish_reasons": sorted({str(r.get("finish_reason")) for r in ok_results}),
        "errors": [r.get("error") for r in results if not r.get("ok")][:3],
    }


# ---------------------------------------------------------------------------
# Subcommand: l2
# ---------------------------------------------------------------------------


def parse_l2_sessions(raw: str) -> list[str]:
    sessions = [s.strip() for s in str(raw).split(",") if s.strip()]
    if not sessions:
        fatal("--sessions must not be empty")
    bad = [s for s in sessions if s not in L2_SESSIONS]
    if bad:
        fatal(f"unknown --sessions entries {bad}; valid sessions: {', '.join(L2_SESSIONS)}")
    out: list[str] = []
    for s in sessions:
        if s not in out:
            out.append(s)
    return out


def mistral5_server_cmd(
    args: argparse.Namespace,
    guard: dict[str, Any],
    profile: str,
    max_seq_len: int,
    binary: pathlib.Path,
) -> list[str]:
    cmd = [
        str(binary),
        "--arch",
        "mistral5",
        "--modules",
        guard["modules_csv"],
        "--weights",
        args.weights or "<WEIGHTS_G2W>",
        "--ckpt",
        args.ckpt or "<CKPT_DIR>",
        "--mme-desc",
        args.mme_desc or "./mme_descs_m5",
        "--host",
        "127.0.0.1",
        "--port",
        str(guard["port"]),
        "--profile",
        profile,
        "--max-slots",
        "8",
        "--max-seq-len",
        str(max_seq_len),
    ]
    return cmd


def dsv41_server_cmd(
    args: argparse.Namespace,
    guard: dict[str, Any],
    binary: pathlib.Path,
) -> list[str]:
    cmd = [
        str(binary),
        "--arch",
        "dsv41",
        "--modules",
        guard["modules_csv"],
        "--weights",
        args.dsv41_weights or "<DSV41_WEIGHTS>",
        "--ckpt",
        args.dsv41_ckpt or "<DSV41_CKPT>",
        "--mme-desc",
        args.dsv41_mme_desc or "./mme_descs",
        "--scal-cfg",
        args.dsv41_scal_cfg or "tools/scal-g2m.json",
        "--host",
        "127.0.0.1",
        "--port",
        str(guard["dsv41_port"]),
        # Track C production alignment: 4c TP4xEP4, 1M C64 interactive + kv-paged 1 (R_dec=32768, 3539 frames).
        "--profile",
        "interactive",
        "--kv-paged",
        "1",
        "--max-slots",
        "64",
        "--max-seq-len",
        "1048576",
    ]
    if args.dsv41_engram_meta:
        cmd += ["--engram-meta", args.dsv41_engram_meta]
    else:
        cmd += ["--engram-meta", "<DSV41_ENGRAM_META>"]
    return cmd


def summarize_ppl_report(rep: Any) -> dict[str, Any]:
    if not isinstance(rep, dict):
        return {}
    ppl = rep.get("ppl") if isinstance(rep.get("ppl"), dict) else {}
    dtf = rep.get("decode_tf") if isinstance(rep.get("decode_tf"), dict) else {}
    ltf = rep.get("long_tf") if isinstance(rep.get("long_tf"), dict) else {}
    vs = ppl.get("vs_oracle") if isinstance(ppl.get("vs_oracle"), dict) else {}
    vs_bf16 = ppl.get("vs_bf16_oracle") if isinstance(ppl.get("vs_bf16_oracle"), dict) else {}
    primary = vs if vs else vs_bf16
    server_ppl = ppl.get("server_ppl")
    if server_ppl is None:
        server_ppl = primary.get("server_ppl")
    out: dict[str, Any] = {
        "passed": rep.get("passed"),
        "ppl": server_ppl,
        "oracle_ppl": primary.get("oracle_ppl"),
        "ppl_delta": primary.get("delta_ppl"),
        "decode_tf_mean_abs_dlp": dtf.get("mean_abs_dlp"),
        "decode_tf_off_argmax": (
            f"{dtf.get('off_argmax_count')}/{dtf.get('tokens')}" if dtf else None
        ),
        "decode_tf_off_argmax_pct": dtf.get("off_argmax_pct"),
        "decode_tf_max_gap": dtf.get("max_gap"),
        "long_tf_mean_abs_dlp": ltf.get("mean_abs_dlp"),
        "long_tf_off_argmax": (
            f"{ltf.get('off_argmax_count')}/{ltf.get('tokens')}" if ltf else None
        ),
        "long_tf_off_argmax_pct": ltf.get("off_argmax_pct"),
        "long_tf_max_gap": ltf.get("max_gap"),
    }
    return out


def _run_eval_tool(
    cmd: Sequence[Any],
    *,
    env: dict[str, str],
    log_path: pathlib.Path,
    echo: bool = True,
) -> dict[str, Any]:
    full = [str(c) for c in cmd]
    print(f"[eval] $ {format_cmd(full)}", flush=True)
    return run_subprocess(
        full,
        env=env,
        cwd=REPO_ROOT,
        log_path=log_path,
        echo=echo,
        capture_limit=4_000_000,
    )


def _sample_health(base_url: str) -> dict[str, Any]:
    r = http_get_json_url(base_url.rstrip("/") + "/health", timeout=10.0)
    return extract_health_metrics(r.get("json") if r["ok"] else None)


def run_session_tp4(
    args: argparse.Namespace,
    guard: dict[str, Any],
    floor: dict[str, Any],
    work_dir: pathlib.Path,
    binary: pathlib.Path,
) -> dict[str, Any]:
    sess_dir = work_dir / "tp4"
    sess_dir.mkdir(parents=True, exist_ok=True)
    mod_csv: str = guard["modules_csv"]
    env = provenance_env(mod_csv)
    base_url = f"http://127.0.0.1:{guard['port']}"
    cmd = mistral5_server_cmd(args, guard, "interactive", 262144, binary)
    full_cmd = silicon_prefix(cmd)
    report: dict[str, Any] = {
        "session": "tp4",
        "profile": "interactive",
        "max_slots": 8,
        "max_seq_len": 262144,
        "port": guard["port"],
        "cmd": cmd,
        "cmd_line": format_cmd(full_cmd),
        "env": {"HABANA_VISIBLE_MODULES": mod_csv},
        "evals": {},
        "metrics": {},
        "passed": False,
    }
    proc: subprocess.Popen[Any] | None = None
    log_f = None
    code_pool_max = 0.0
    free_mib_obs: float | None = None

    def _track_health(h: dict[str, Any]) -> None:
        nonlocal code_pool_max, free_mib_obs
        if isinstance(h.get("code_pool_mib"), (int, float)):
            code_pool_max = max(code_pool_max, float(h["code_pool_mib"]))
        if isinstance(h.get("free_mib_per_card"), (int, float)):
            free_mib_obs = float(h["free_mib_per_card"])

    try:
        print(f"[l2][tp4] $ {format_cmd(full_cmd)}", flush=True)
        proc, log_f = launch_server(full_cmd, env, sess_dir / "server.log")
        health0 = wait_ready(base_url, proc, SERVER_STARTUP_TIMEOUT_M5_S)
        report["health"] = health0
        hm0 = extract_health_metrics(health0)
        report["health_metrics"] = hm0
        _track_health(hm0)
        model = str(health0.get("model") or fetch_model_name(base_url))

        # 1) Mistral 5 continuous fidelity ruler.
        ppl_out = sess_dir / "eval_mistral5_ppl.json"
        r = _run_eval_tool(
            [
                py_exe(),
                "tools/eval_mistral5_ppl_logprob.py",
                "--url",
                base_url,
                "--out",
                str(ppl_out),
            ],
            env=env,
            log_path=sess_dir / "eval_mistral5_ppl.log",
        )
        ppl_rep = load_json_if(ppl_out)
        report["evals"]["mistral5_ppl"] = {
            "rc": r["rc"],
            "seconds": r["seconds"],
            "passed": bool(ppl_rep.get("passed")) if isinstance(ppl_rep, dict) else False,
            "out": str(ppl_out),
            "log": str(sess_dir / "eval_mistral5_ppl.log"),
        }
        report["ppl_summary"] = summarize_ppl_report(ppl_rep)
        _track_health(_sample_health(base_url))

        # 2) Optional standardized speedtest wrapper.
        if args.run_speedtest:
            st_dir = sess_dir / "speedtest"
            r = _run_eval_tool(
                [
                    py_exe(),
                    "tools/eval_llm_speedtest.py",
                    "--api-url",
                    base_url + "/v1",
                    "--preset",
                    "m5_512_256k",
                    "--out-dir",
                    str(st_dir),
                ],
                env=env,
                log_path=sess_dir / "eval_llm_speedtest.log",
            )
            report["evals"]["speedtest"] = {
                "rc": r["rc"],
                "seconds": r["seconds"],
                "passed": r["rc"] == 0,
                "out_dir": str(st_dir),
                "log": str(sess_dir / "eval_llm_speedtest.log"),
            }
            _track_health(_sample_health(base_url))

        # 3) Needle-in-a-haystack 64K & 256K.
        needle_summary: dict[str, str] = {}
        for tag, ctx in (("64k", 64000), ("256k", 256000)):
            nout = sess_dir / f"needle_{tag}.json"
            r = _run_eval_tool(
                [
                    py_exe(),
                    "tools/eval_longctx_needle.py",
                    "--url",
                    base_url,
                    "--min-ctx",
                    str(ctx),
                    "--max-ctx",
                    str(ctx),
                    "--max-tokens",
                    "1024",
                    "--out",
                    str(nout),
                ],
                env=env,
                log_path=sess_dir / f"needle_{tag}.log",
            )
            nrep = load_json_if(nout)
            passed_cnt = nrep.get("passed_count") if isinstance(nrep, dict) else None
            total_cnt = nrep.get("total") if isinstance(nrep, dict) else None
            report["evals"][f"needle_{tag}"] = {
                "rc": r["rc"],
                "seconds": r["seconds"],
                "passed": bool(r["rc"] == 0 and isinstance(nrep, dict) and nrep.get("all_pass")),
                "passed_count": passed_cnt,
                "total": total_cnt,
                "out": str(nout),
                "log": str(sess_dir / f"needle_{tag}.log"),
            }
            if passed_cnt is not None and total_cnt is not None:
                needle_summary[f"needle_{tag}"] = f"{passed_cnt}/{total_cnt}"
            _track_health(_sample_health(base_url))

        # 4) Active SSE graceful SIGTERM drain (also stops the server).
        drain = active_sse_sigterm_drain(proc, base_url, model)
        report["sse_sigterm"] = drain
        proc = None  # stopped inside drain

        ppl_sum = report.get("ppl_summary") or {}
        metrics: dict[str, Any] = {
            "ppl": ppl_sum.get("ppl"),
            "oracle_ppl": ppl_sum.get("oracle_ppl"),
            "ppl_delta": ppl_sum.get("ppl_delta"),
            "decode_tf_mean_abs_dlp": ppl_sum.get("decode_tf_mean_abs_dlp"),
            "decode_tf_off_argmax": ppl_sum.get("decode_tf_off_argmax"),
            "decode_tf_off_argmax_pct": ppl_sum.get("decode_tf_off_argmax_pct"),
            "decode_tf_max_gap": ppl_sum.get("decode_tf_max_gap"),
            "long_tf_mean_abs_dlp": ppl_sum.get("long_tf_mean_abs_dlp"),
            "long_tf_off_argmax": ppl_sum.get("long_tf_off_argmax"),
            "long_tf_off_argmax_pct": ppl_sum.get("long_tf_off_argmax_pct"),
            "long_tf_max_gap": ppl_sum.get("long_tf_max_gap"),
            "code_pool_max_mib": round(code_pool_max, 2) if code_pool_max > 0 else None,
            "free_mib_per_card": round(free_mib_obs, 2) if free_mib_obs is not None else None,
            "sse_sigterm_rc": drain.get("sigterm_rc"),
        }
        metrics.update(needle_summary)
        report["metrics"] = metrics
        eval_ok = all(ev.get("passed") for ev in report["evals"].values())
        report["passed"] = bool(eval_ok and drain.get("sigterm_rc") == 0)
    except Exception as exc:
        report["error"] = repr(exc)
        report["passed"] = False
        eprint(f"[l2][tp4] error: {exc!r}")
    finally:
        if proc is not None:
            report["finally_stop"] = stop_server(proc)
        if log_f is not None:
            try:
                log_f.close()
            except Exception:
                pass
    return report


def run_session_dp4(
    args: argparse.Namespace,
    guard: dict[str, Any],
    work_dir: pathlib.Path,
    binary: pathlib.Path,
) -> dict[str, Any]:
    sess_dir = work_dir / "dp4"
    sess_dir.mkdir(parents=True, exist_ok=True)
    mod_csv: str = guard["modules_csv"]
    env = provenance_env(mod_csv)
    base_url = f"http://127.0.0.1:{guard['port']}"
    cmd = mistral5_server_cmd(args, guard, "throughput", 262144, binary)
    full_cmd = silicon_prefix(cmd)
    report: dict[str, Any] = {
        "session": "dp4",
        "profile": "throughput",
        "max_slots": 8,
        "max_seq_len": 262144,
        "port": guard["port"],
        "cmd": cmd,
        "cmd_line": format_cmd(full_cmd),
        "env": {"HABANA_VISIBLE_MODULES": mod_csv},
        "bench": {},
        "metrics": {},
        "passed": False,
    }
    proc: subprocess.Popen[Any] | None = None
    log_f = None
    code_pool_max = 0.0
    free_mib_obs: float | None = None

    def _track_health(h: dict[str, Any]) -> None:
        nonlocal code_pool_max, free_mib_obs
        if isinstance(h.get("code_pool_mib"), (int, float)):
            code_pool_max = max(code_pool_max, float(h["code_pool_mib"]))
        if isinstance(h.get("free_mib_per_card"), (int, float)):
            free_mib_obs = float(h["free_mib_per_card"])

    try:
        print(f"[l2][dp4] $ {format_cmd(full_cmd)}", flush=True)
        proc, log_f = launch_server(full_cmd, env, sess_dir / "server.log")
        health0 = wait_ready(base_url, proc, SERVER_STARTUP_TIMEOUT_M5_S)
        report["health"] = health0
        hm0 = extract_health_metrics(health0)
        report["health_metrics"] = hm0
        _track_health(hm0)
        model = str(health0.get("model") or fetch_model_name(base_url))

        all_ok = True
        # Warm up all 4 DP groups so C=1 does not include first-request DirectPlan compile TTFT.
        _ = run_sse_bench(base_url, model, 4, max_tokens=8)
        for conc in (1, 4, 16, 32):
            res = run_sse_bench(base_url, model, conc, max_tokens=128)
            report["bench"][f"c{conc}"] = res
            _track_health(_sample_health(base_url))
            if res["ok"] != conc:
                all_ok = False
            print(
                f"[l2][dp4] C={conc}: ok={res['ok']}/{conc} e2e={res['e2e_tps']} t/s "
                f"usr={res['usr_tps']} t/s ttft_p50={res['ttft_p50_ms']}ms",
                flush=True,
            )

        stop_info = stop_server(proc)
        report["server_stop"] = stop_info
        proc = None

        bench = report["bench"]
        report["metrics"] = {
            "c1_t0": bench.get("c1", {}).get("e2e_tps"),
            "c4_t0": bench.get("c4", {}).get("e2e_tps"),
            "c16_t0": bench.get("c16", {}).get("e2e_tps"),
            "c32_t0_max128": bench.get("c32", {}).get("e2e_tps"),
            "c32_usr_tps": bench.get("c32", {}).get("usr_tps"),
            "code_pool_max_mib": round(code_pool_max, 2) if code_pool_max > 0 else None,
            "free_mib_per_card": round(free_mib_obs, 2) if free_mib_obs is not None else None,
            "sse_sigterm_rc": stop_info.get("rc"),
        }
        report["passed"] = bool(all_ok and stop_info.get("rc") == 0)
    except Exception as exc:
        report["error"] = repr(exc)
        report["passed"] = False
        eprint(f"[l2][dp4] error: {exc!r}")
    finally:
        if proc is not None:
            report["finally_stop"] = stop_server(proc)
        if log_f is not None:
            try:
                log_f.close()
            except Exception:
                pass
    return report


def run_session_dp2tp2(
    args: argparse.Namespace,
    guard: dict[str, Any],
    work_dir: pathlib.Path,
    binary: pathlib.Path,
) -> dict[str, Any]:
    sess_dir = work_dir / "dp2tp2"
    sess_dir.mkdir(parents=True, exist_ok=True)
    mod_csv: str = guard["modules_csv"]
    env = provenance_env(mod_csv)
    base_url = f"http://127.0.0.1:{guard['port']}"
    cmd = mistral5_server_cmd(args, guard, "throughput", 524288, binary)
    full_cmd = silicon_prefix(cmd)
    report: dict[str, Any] = {
        "session": "dp2tp2",
        "profile": "throughput",
        "max_slots": 8,
        "max_seq_len": 524288,
        "port": guard["port"],
        "cmd": cmd,
        "cmd_line": format_cmd(full_cmd),
        "env": {"HABANA_VISIBLE_MODULES": mod_csv},
        "smoke": {},
        "metrics": {},
        "passed": False,
    }
    proc: subprocess.Popen[Any] | None = None
    log_f = None
    code_pool_max = 0.0
    free_mib_obs: float | None = None

    def _track_health(h: dict[str, Any]) -> None:
        nonlocal code_pool_max, free_mib_obs
        if isinstance(h.get("code_pool_mib"), (int, float)):
            code_pool_max = max(code_pool_max, float(h["code_pool_mib"]))
        if isinstance(h.get("free_mib_per_card"), (int, float)):
            free_mib_obs = float(h["free_mib_per_card"])

    try:
        print(f"[l2][dp2tp2] $ {format_cmd(full_cmd)}", flush=True)
        proc, log_f = launch_server(full_cmd, env, sess_dir / "server.log")
        health0 = wait_ready(base_url, proc, SERVER_STARTUP_TIMEOUT_M5_S)
        report["health"] = health0
        hm0 = extract_health_metrics(health0)
        report["health_metrics"] = hm0
        _track_health(hm0)
        model = str(health0.get("model") or fetch_model_name(base_url))

        smoke = run_sse_bench(base_url, model, 8, max_tokens=128)
        report["smoke"] = smoke
        _track_health(_sample_health(base_url))
        print(
            f"[l2][dp2tp2] C=8 smoke: ok={smoke['ok']}/8 e2e={smoke['e2e_tps']} t/s "
            f"ttft_p50={smoke['ttft_p50_ms']}ms",
            flush=True,
        )
        stop_info = stop_server(proc)
        report["server_stop"] = stop_info
        proc = None

        report["metrics"] = {
            "c8_t0_e2e_tps": smoke.get("e2e_tps"),
            "c8_usr_tps": smoke.get("usr_tps"),
            "code_pool_mib": round(code_pool_max, 2) if code_pool_max > 0 else None,
            "free_mib_per_card": round(free_mib_obs, 2) if free_mib_obs is not None else None,
            "sse_sigterm_rc": stop_info.get("rc"),
        }
        report["passed"] = bool(smoke.get("ok") == 8 and stop_info.get("rc") == 0)
    except Exception as exc:
        report["error"] = repr(exc)
        report["passed"] = False
        eprint(f"[l2][dp2tp2] error: {exc!r}")
    finally:
        if proc is not None:
            report["finally_stop"] = stop_server(proc)
        if log_f is not None:
            try:
                log_f.close()
            except Exception:
                pass
    return report


def run_session_track_c(
    args: argparse.Namespace,
    guard: dict[str, Any],
    floor: dict[str, Any],
    work_dir: pathlib.Path,
    binary: pathlib.Path,
) -> dict[str, Any]:
    sess_dir = work_dir / "track_c"
    sess_dir.mkdir(parents=True, exist_ok=True)
    mod_csv: str = guard["modules_csv"]
    env = provenance_env(mod_csv)
    base_url = f"http://127.0.0.1:{guard['dsv41_port']}"
    cmd = dsv41_server_cmd(args, guard, binary)
    full_cmd = silicon_prefix(cmd)
    floor_free = float(floor["dsv41_track_c"]["synapse_free_gib"])
    report: dict[str, Any] = {
        "session": "track_c",
        "arch": "dsv41",
        "port": guard["dsv41_port"],
        "cmd": cmd,
        "cmd_line": format_cmd(full_cmd),
        "env": {"HABANA_VISIBLE_MODULES": mod_csv},
        "evals": {},
        "health_check": {},
        "metrics": {},
        "passed": False,
    }
    proc: subprocess.Popen[Any] | None = None
    log_f = None
    code_pool_peak = 0.0
    evictions_peak = 0
    kv_frames_obs: int | None = None
    free_gib_obs: float | None = None

    def _track_health(h: dict[str, Any]) -> None:
        nonlocal code_pool_peak, evictions_peak, kv_frames_obs, free_gib_obs
        if isinstance(h.get("code_pool_mib"), (int, float)):
            code_pool_peak = max(code_pool_peak, float(h["code_pool_mib"]))
        if isinstance(h.get("code_pool_evictions"), (int, float)):
            evictions_peak = max(evictions_peak, int(h["code_pool_evictions"]))
        if isinstance(h.get("kv_pool_total_frames"), (int, float)):
            kv_frames_obs = int(h["kv_pool_total_frames"])
        if isinstance(h.get("synapse_free_gib"), (int, float)):
            free_gib_obs = float(h["synapse_free_gib"])

    try:
        print(f"[l2][track_c] $ {format_cmd(full_cmd)}", flush=True)
        proc, log_f = launch_server(full_cmd, env, sess_dir / "server.log")
        health0 = wait_ready(base_url, proc, SERVER_STARTUP_TIMEOUT_DSV41_S)
        report["health"] = health0
        hm0 = extract_health_metrics(health0)
        report["health_metrics"] = hm0
        _track_health(hm0)
        model = str(health0.get("model") or fetch_model_name(base_url))

        hc = {
            "synapse_free_gib": hm0.get("synapse_free_gib"),
            "code_pool_mib": hm0.get("code_pool_mib"),
            "kv_pool_total_frames": hm0.get("kv_pool_total_frames"),
        }
        hc["code_pool_lt_hard_ceiling"] = bool(
            isinstance(hc["code_pool_mib"], (int, float)) and hc["code_pool_mib"] < CODE_POOL_HARD_MIB
        )
        hc["synapse_free_ok"] = bool(
            isinstance(hc["synapse_free_gib"], (int, float))
            and hc["synapse_free_gib"] >= floor_free - 1e-4
        )
        hc["passed"] = bool(
            hc["code_pool_lt_hard_ceiling"]
            and hc["synapse_free_ok"]
            and hc["kv_pool_total_frames"] is not None
        )
        report["health_check"] = hc
        print(
            f"[l2][track_c] /health: synapse_free_gib={hc['synapse_free_gib']} "
            f"code_pool_mib={hc['code_pool_mib']} kv_pool_total_frames={hc['kv_pool_total_frames']} "
            f"-> {'PASS' if hc['passed'] else 'FAIL'}",
            flush=True,
        )

        # 1) DSV4.1 PPL / decode-TF / long-TF ruler.
        ppl_out = sess_dir / "eval_ppl.json"
        r = _run_eval_tool(
            [
                py_exe(),
                "tools/eval_ppl_logprob.py",
                "--url",
                base_url,
                "--out",
                str(ppl_out),
            ],
            env=env,
            log_path=sess_dir / "eval_ppl.log",
        )
        ppl_rep = load_json_if(ppl_out)
        report["evals"]["ppl"] = {
            "rc": r["rc"],
            "seconds": r["seconds"],
            "passed": bool(ppl_rep.get("passed")) if isinstance(ppl_rep, dict) else False,
            "out": str(ppl_out),
            "log": str(sess_dir / "eval_ppl.log"),
        }
        report["ppl_summary"] = summarize_ppl_report(ppl_rep)
        _track_health(_sample_health(base_url))

        # 2) C1 + C64 serving gate (max_tokens=160).
        c64_out = sess_dir / "eval_c64.json"
        r = _run_eval_tool(
            [
                py_exe(),
                "tools/eval_c64_serving.py",
                "--url",
                base_url,
                "--concurrencies",
                "1,64",
                "--max-tokens",
                "160",
                "--out",
                str(c64_out),
            ],
            env=env,
            log_path=sess_dir / "eval_c64.log",
        )
        c64_rep = load_json_if(c64_out)
        report["evals"]["c64_serving"] = {
            "rc": r["rc"],
            "seconds": r["seconds"],
            "passed": bool(c64_rep.get("all_pass")) if isinstance(c64_rep, dict) else False,
            "out": str(c64_out),
            "log": str(sess_dir / "eval_c64.log"),
        }
        report["c64_summary"] = summarize_c64_report(c64_rep)
        _track_health(_sample_health(base_url))

        # 3) Active SSE graceful SIGTERM drain (also stops the server).
        drain = active_sse_sigterm_drain(proc, base_url, model)
        report["sse_sigterm"] = drain
        proc = None

        ppl_sum = report.get("ppl_summary") or {}
        c64_sum = report.get("c64_summary") or {}
        metrics: dict[str, Any] = {
            "synapse_free_gib": free_gib_obs,
            "kv_pool_total_frames": kv_frames_obs,
            "code_pool_peak_mib": round(code_pool_peak, 2) if code_pool_peak > 0 else None,
            "code_pool_evictions": evictions_peak,
            "ppl": ppl_sum.get("ppl"),
            "oracle_ppl": ppl_sum.get("oracle_ppl"),
            "ppl_delta": ppl_sum.get("ppl_delta"),
            "decode_tf_mean_abs_dlp": ppl_sum.get("decode_tf_mean_abs_dlp"),
            "decode_tf_off_argmax": ppl_sum.get("decode_tf_off_argmax"),
            "long_tf_mean_abs_dlp": ppl_sum.get("long_tf_mean_abs_dlp"),
            "long_tf_off_argmax": ppl_sum.get("long_tf_off_argmax"),
            "c1_e2e_tps": c64_sum.get("c1_e2e_tps"),
            "c1_decode_steady_tps": c64_sum.get("c1_decode_steady_tps"),
            "c1_tok_per_step": c64_sum.get("c1_tok_per_step"),
            "c64_e2e_tps": c64_sum.get("c64_e2e_tps"),
            "c64_decode_steady_tps": c64_sum.get("c64_decode_steady_tps"),
            "c64_tok_per_step": c64_sum.get("c64_tok_per_step"),
            "c64_loops": c64_sum.get("c64_loops"),
            "sse_sigterm_rc": drain.get("sigterm_rc"),
        }
        report["metrics"] = metrics
        report["dsv41_track_c"] = metrics
        evals_ok = all(ev.get("passed") for ev in report["evals"].values())
        report["passed"] = bool(hc["passed"] and evals_ok and drain.get("sigterm_rc") == 0)
    except Exception as exc:
        report["error"] = repr(exc)
        report["passed"] = False
        eprint(f"[l2][track_c] error: {exc!r}")
    finally:
        if proc is not None:
            report["finally_stop"] = stop_server(proc)
        if log_f is not None:
            try:
                log_f.close()
            except Exception:
                pass
    return report


def summarize_c64_report(rep: Any) -> dict[str, Any]:
    if not isinstance(rep, dict):
        return {}
    spectrum = rep.get("spectrum") if isinstance(rep.get("spectrum"), list) else []
    out: dict[str, Any] = {}
    for entry in spectrum:
        if not isinstance(entry, dict):
            continue
        conc = int(entry.get("concurrency", 0) or 0)
        thr = entry.get("throughput") if isinstance(entry.get("throughput"), dict) else {}
        if conc == 1:
            out["c1_e2e_tps"] = thr.get("agg_tok_per_s")
            out["c1_decode_steady_tps"] = thr.get("agg_decode_tok_per_s")
            out["c1_tok_per_step"] = thr.get("avg_tok_per_step")
        elif conc == 64:
            out["c64_e2e_tps"] = thr.get("agg_tok_per_s")
            out["c64_decode_steady_tps"] = thr.get("agg_decode_tok_per_s")
            out["c64_tok_per_step"] = thr.get("avg_tok_per_step")
            out["c64_loops"] = thr.get("rep_loops")
    if "evictions_delta" in rep:
        out["code_pool_evictions"] = rep.get("evictions_delta")
    ta = rep.get("telemetry_after") if isinstance(rep.get("telemetry_after"), dict) else {}
    if "kv_pool_total_frames" in ta:
        out["kv_pool_total_frames"] = ta.get("kv_pool_total_frames")
    out["all_pass"] = rep.get("all_pass")
    return out


def validate_l2_runtime_args(args: argparse.Namespace, sessions: Sequence[str]) -> None:
    needs_m5 = any(s in ("tp4", "dp4", "dp2tp2") for s in sessions)
    if needs_m5:
        if not args.weights or not args.ckpt:
            fatal(
                "l2 sessions tp4/dp4/dp2tp2 require --weights PATH and --ckpt DIR "
                f"(requested sessions: {', '.join(sessions)})",
                2,
            )
    if "track_c" in sessions:
        if not args.dsv41_weights or not args.dsv41_ckpt:
            fatal(
                "l2 session track_c requires --dsv41-weights PATH and --dsv41-ckpt DIR",
                2,
            )


def print_l2_plan(
    args: argparse.Namespace,
    guard: dict[str, Any],
    sessions: Sequence[str],
    build_dir: pathlib.Path,
    work_dir: pathlib.Path,
) -> None:
    binary = resolve_binary(build_dir, "g2m_server") or (build_dir / "g2m_server")
    mod_csv: str = guard["modules_csv"]
    print("\n=== [dry-run] l2 ===")
    print(f"  binary: {binary} ({'present' if binary.is_file() else 'absent'})")
    print(f"  sessions: {', '.join(sessions)}")
    print(
        f"  ports: mistral5={guard['port']} dsv41={guard['dsv41_port']} "
        f"(forbidden production ports: {', '.join(str(p) for p in FORBIDDEN_PORTS)})"
    )
    print(f"  env HABANA_VISIBLE_MODULES={mod_csv}; work_dir={work_dir}")
    for s in sessions:
        if s == "tp4":
            cmd = mistral5_server_cmd(args, guard, "interactive", 262144, binary)
            base = f"http://127.0.0.1:{guard['port']}"
            print(f"\n  [session tp4] (profile=interactive, max-slots=8, max-seq-len=262144)")
            print(f"    $ {format_cmd(silicon_prefix(cmd))}")
            print(f"    $ {format_cmd([py_exe(), 'tools/eval_mistral5_ppl_logprob.py', '--url', base, '--out', '<work>/tp4/eval_mistral5_ppl.json'])}")
            if args.run_speedtest:
                print(
                    f"    $ {format_cmd([py_exe(), 'tools/eval_llm_speedtest.py', '--api-url', base + '/v1', '--preset', 'm5_512_256k', '--out-dir', '<work>/tp4/speedtest'])}"
                )
            print(
                f"    $ {format_cmd([py_exe(), 'tools/eval_longctx_needle.py', '--url', base, '--min-ctx', '64000', '--max-ctx', '64000', '--max-tokens', '1024', '--out', '<work>/tp4/needle_64k.json'])}"
            )
            print(
                f"    $ {format_cmd([py_exe(), 'tools/eval_longctx_needle.py', '--url', base, '--min-ctx', '256000', '--max-ctx', '256000', '--max-tokens', '1024', '--out', '<work>/tp4/needle_256k.json'])}"
            )
            print("    -> active SSE stream + SIGTERM graceful drain (wait up to 30s, then SIGKILL fallback)")
        elif s == "dp4":
            cmd = mistral5_server_cmd(args, guard, "throughput", 262144, binary)
            print(f"\n  [session dp4] (profile=throughput, max-slots=8, max-seq-len=262144)")
            print(f"    $ {format_cmd(silicon_prefix(cmd))}")
            print("    -> built-in stdlib SSE concurrency benchmark C=1,4,16,32 (max_tokens=128)")
            print("    -> graceful SIGTERM stop (wait up to 30s)")
        elif s == "dp2tp2":
            cmd = mistral5_server_cmd(args, guard, "throughput", 524288, binary)
            print(f"\n  [session dp2tp2] (profile=throughput, max-slots=8, max-seq-len=524288)")
            print(f"    $ {format_cmd(silicon_prefix(cmd))}")
            print("    -> built-in stdlib SSE C=8 smoke (max_tokens=128) + graceful SIGTERM stop")
        elif s == "track_c":
            cmd = dsv41_server_cmd(args, guard, binary)
            base = f"http://127.0.0.1:{guard['dsv41_port']}"
            print(
                f"\n  [session track_c] DSV4.1 4c Track C (profile=throughput, max-slots=64, max-seq-len=1048576)"
            )
            print(f"    $ {format_cmd(silicon_prefix(cmd))}")
            print(
                "    -> GET /health check: synapse_free_gib >= 1.5316, "
                "code_pool_mib < 75.0, kv_pool_total_frames present"
            )
            print(
                f"    $ {format_cmd([py_exe(), 'tools/eval_ppl_logprob.py', '--url', base, '--out', '<work>/track_c/eval_ppl.json'])}"
            )
            print(
                f"    $ {format_cmd([py_exe(), 'tools/eval_c64_serving.py', '--url', base, '--concurrencies', '1,64', '--max-tokens', '160', '--out', '<work>/track_c/eval_c64.json'])}"
            )
            print("    -> active SSE stream + SIGTERM graceful drain")
    if args.out:
        print(f"\n  JSON report -> {args.out}")


def cmd_l2(args: argparse.Namespace) -> int:
    guard = validate_guardrails(args)
    floor = load_floor_or_die(args.floor)
    verify_required_tools_or_die()
    sessions = parse_l2_sessions(args.sessions)
    build_dir = pathlib.Path(args.build_dir)
    work_dir = pathlib.Path(L2_WORK_DIR)

    if args.dry_run:
        print_l2_plan(args, guard, sessions, build_dir, work_dir)
        return 0

    binary = resolve_binary(build_dir, "g2m_server")
    if binary is None:
        fatal(f"l2 binary not found: {build_dir}/g2m_server (build with `l0` first)", 2)
    validate_l2_runtime_args(args, sessions)
    work_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, Any] = {}
    for s in sessions:
        print(f"\n[l2] === session {s} ===", flush=True)
        try:
            if s == "tp4":
                results[s] = run_session_tp4(args, guard, floor, work_dir, binary)
            elif s == "dp4":
                results[s] = run_session_dp4(args, guard, work_dir, binary)
            elif s == "dp2tp2":
                results[s] = run_session_dp2tp2(args, guard, work_dir, binary)
            elif s == "track_c":
                results[s] = run_session_track_c(args, guard, floor, work_dir, binary)
        except Exception as exc:
            results[s] = {"session": s, "passed": False, "error": repr(exc)}
            eprint(f"[l2][ERROR] session {s} crashed: {exc!r}")

    overall = bool(results) and all(bool(r.get("passed")) for r in results.values())
    report: dict[str, Any] = {
        "schema": "g2m_l2_summary_v1",
        "timestamp_utc": now_utc(),
        "build_dir": str(build_dir),
        "modules": guard["modules_csv"],
        "port": guard["port"],
        "dsv41_port": guard["dsv41_port"],
        "floor_source_tag": floor.get("source_tag"),
        "sessions": results,
        "passed": overall,
    }
    write_json(args.out, report)
    if args.out:
        print(f"[l2] summary -> {args.out}")
    print("=== L2 SUMMARY ===")
    for s, r in results.items():
        print(f"  [{'PASS' if r.get('passed') else 'FAIL'}] {s}")
    print(f"=== L2 RESULT: {'PASS' if overall else 'FAIL'} ===")
    return 0 if overall else 1


# ---------------------------------------------------------------------------
# Subcommand: compare
# ---------------------------------------------------------------------------


def _parse_ratio(val: Any) -> tuple[int, int] | None:
    if isinstance(val, str) and "/" in val:
        a, b = val.split("/", 1)
        try:
            return int(a), int(b)
        except ValueError:
            return None
    return None


def _add_check(
    checks: list[dict[str, Any]],
    group: str,
    name: str,
    actual: Any,
    op: str,
    limit: Any,
    floor_val: Any = None,
) -> bool:
    ok = False
    if actual is not None and limit is not None:
        try:
            if op == ">=":
                ok = float(actual) >= float(limit)
            elif op == "<=":
                ok = float(actual) <= float(limit)
            elif op == "<":
                ok = float(actual) < float(limit)
            elif op == ">":
                ok = float(actual) > float(limit)
            elif op == "==":
                ok = float(actual) == float(limit)
        except (TypeError, ValueError):
            ok = False
    entry: dict[str, Any] = {
        "group": group,
        "name": name,
        "actual": actual,
        "op": op,
        "limit": round(limit, 6) if isinstance(limit, float) else limit,
        "passed": bool(ok),
    }
    if floor_val is not None:
        entry["floor"] = floor_val
        if isinstance(floor_val, (int, float)) and isinstance(actual, (int, float)):
            entry["delta"] = round(float(actual) - float(floor_val), 6)
    checks.append(entry)
    return ok


def evaluate_l1_checks(
    run: dict[str, Any],
    floor: dict[str, Any],
    tol_pct: float,
    checks: list[dict[str, Any]],
) -> None:
    f_m5 = floor["mistral5"]
    f50 = f_m5["l1_50mhz"]
    fmicro = f_m5["l1_micro"]
    tol = tol_pct / 100.0
    hard_cp = float(floor["invariants"].get("code_pool_hard_mib", CODE_POOL_HARD_MIB))

    run_cases = run.get("cases") if isinstance(run.get("cases"), dict) else {}
    for case, fcase in f50.items():
        acase = run_cases.get(case)
        if not isinstance(acase, dict):
            acase = run.get(case) if isinstance(run.get(case), dict) else None
        if not isinstance(acase, dict):
            continue
        cp = acase.get("code_pool_mib")
        if isinstance(cp, (int, float)):
            _add_check(checks, f"l1.{case}", "code_pool_mib", cp, "<", hard_cp, fcase.get("code_pool_mib"))
        td = acase.get("total_dropped")
        if isinstance(td, (int, float)):
            _add_check(checks, f"l1.{case}", "total_dropped", td, "<=", 0, fcase.get("total_dropped"))
        fg = acase.get("free_gib")
        ffg = fcase.get("free_gib")
        if isinstance(fg, (int, float)) and isinstance(ffg, (int, float)):
            _add_check(checks, f"l1.{case}", "free_gib", fg, ">=", ffg * (1.0 - tol), ffg)
        atrs = acase.get("traces") if isinstance(acase.get("traces"), dict) else {}
        for tkey, ftr in (fcase.get("traces") or {}).items():
            atr = atrs.get(tkey)
            if not isinstance(atr, dict):
                continue
            for mk in (
                "host_ms",
                "span_ms",
                "active_ms",
                "mme_ms",
                "tpc_ms",
                "comm_gap_ms",
                "other_gap_ms",
            ):
                fv = ftr.get(mk)
                av = atr.get(mk)
                if isinstance(fv, (int, float)) and isinstance(av, (int, float)):
                    lim = float(fv) * (1.0 + tol) if float(fv) > 0.0 else 1e-6
                    _add_check(checks, f"l1.{case}.{tkey}", mk, av, "<=", lim, fv)
        fmtp = fcase.get("mtp3") if isinstance(fcase.get("mtp3"), dict) else {}
        amtp = acase.get("mtp3") if isinstance(acase.get("mtp3"), dict) else {}
        for mk in ("draft_ms", "verify_ms", "kvsync_ms", "step_ms"):
            fv = fmtp.get(mk)
            av = amtp.get(mk)
            if isinstance(fv, (int, float)) and isinstance(av, (int, float)):
                _add_check(checks, f"l1.{case}.mtp3", mk, av, "<=", float(fv) * (1.0 + tol), fv)

    abb = run.get("bench_batch") if isinstance(run.get("bench_batch"), dict) else {}
    for tp_key, fkey in (("tp1", "bench_batch_tp1"), ("tp4", "bench_batch_tp4")):
        fb = fmicro.get(fkey) or {}
        ab = abb.get(tp_key) if isinstance(abb.get(tp_key), dict) else {}
        for k, fv in fb.items():
            av = ab.get(k)
            if not isinstance(av, (int, float)) or not isinstance(fv, (int, float)):
                continue
            if k.endswith("_ms"):
                _add_check(checks, f"l1.bench_{tp_key}", k, av, "<=", fv * (1.0 + tol), fv)
            elif k.endswith("_tps"):
                _add_check(checks, f"l1.bench_{tp_key}", k, av, ">=", fv * (1.0 - tol), fv)
            elif k == "code_pool_mib":
                _add_check(checks, f"l1.bench_{tp_key}", k, av, "<", hard_cp, fv)
            elif k == "free_gib":
                _add_check(checks, f"l1.bench_{tp_key}", k, av, ">=", fv * (1.0 - tol), fv)

    micro = run.get("micro") if isinstance(run.get("micro"), dict) else {}
    f_tb = fmicro.get("topk_tp1") or {}
    a_tb = micro.get("topk_tp1") if isinstance(micro.get("topk_tp1"), dict) else {}
    if "fail" in a_tb:
        _add_check(checks, "l1.micro", "topk_fail", a_tb["fail"], "==", 0, 0)
    if "pass" in a_tb and isinstance(f_tb.get("pass"), (int, float)):
        _add_check(checks, "l1.micro", "topk_pass", a_tb["pass"], ">=", f_tb["pass"], f_tb["pass"])
    f_wy = fmicro.get("gdp_wy_tp4") or {}
    a_wy = micro.get("gdp_wy_tp4") if isinstance(micro.get("gdp_wy_tp4"), dict) else {}
    if isinstance(a_wy.get("cos_y_min"), (int, float)):
        _add_check(
            checks,
            "l1.micro",
            "gdp_wy_cos_y_min",
            a_wy["cos_y_min"],
            ">=",
            0.9999,
            f_wy.get("cos_y_min"),
        )
    for k, fv in f_wy.items():
        if k.endswith("_us") and isinstance(fv, list):
            avs = a_wy.get(k)
            if isinstance(avs, list):
                for i, item in enumerate(fv):
                    if i < len(avs) and isinstance(avs[i], (int, float)) and isinstance(item, (int, float)):
                        _add_check(
                            checks,
                            "l1.micro",
                            f"gdp_wy_{k}[{i}]",
                            avs[i],
                            "<=",
                            float(item) * (1.0 + tol),
                            item,
                        )
        elif k == "code_pool_mib" and isinstance(a_wy.get(k), (int, float)):
            _add_check(checks, "l1.micro", "gdp_wy_code_pool_mib", a_wy[k], "<", hard_cp, fv)
    f_sm = fmicro.get("sram_moe_t128") or {}
    a_sm = micro.get("sram_moe_t128") if isinstance(micro.get("sram_moe_t128"), dict) else {}
    for k, fv in f_sm.items():
        av = a_sm.get(k)
        if not isinstance(av, (int, float)) or not isinstance(fv, (int, float)):
            continue
        if k.endswith("_ms_per_layer"):
            _add_check(checks, "l1.micro", f"sram_moe_{k}", av, "<=", fv * (1.0 + tol), fv)
        elif k.endswith("_mib"):
            _add_check(checks, "l1.micro", f"sram_moe_{k}", av, "<", hard_cp, fv)


def evaluate_l2_checks(
    run: dict[str, Any],
    floor: dict[str, Any],
    tol_pct: float,
    ppl_tol: float,
    checks: list[dict[str, Any]],
) -> None:
    tol = tol_pct / 100.0
    hard_cp = float(floor["invariants"].get("code_pool_hard_mib", CODE_POOL_HARD_MIB))
    f_fid = floor["mistral5"]["l2_fidelity"]
    f_srv = floor["mistral5"]["l2_serving"]
    f_tc = floor["dsv41_track_c"]

    sessions = run.get("sessions") if isinstance(run.get("sessions"), dict) else {}

    tp4 = sessions.get("tp4") if isinstance(sessions.get("tp4"), dict) else None
    if tp4:
        m = tp4.get("metrics") if isinstance(tp4.get("metrics"), dict) else {}
        if isinstance(m.get("ppl"), (int, float)):
            _add_check(checks, "l2.mistral5", "ppl", m["ppl"], "<=", float(f_fid["ppl"]) + ppl_tol, f_fid["ppl"])
        if isinstance(m.get("decode_tf_mean_abs_dlp"), (int, float)):
            _add_check(
                checks,
                "l2.mistral5",
                "decode_tf_mean_abs_dlp",
                m["decode_tf_mean_abs_dlp"],
                "<=",
                M5_RULER_DECODE_TF_DLP_MAX,
                f_fid.get("decode_tf_mean_abs_dlp"),
            )
        if isinstance(m.get("decode_tf_off_argmax_pct"), (int, float)):
            _add_check(
                checks,
                "l2.mistral5",
                "decode_tf_off_argmax_pct",
                m["decode_tf_off_argmax_pct"],
                "<=",
                M5_RULER_DECODE_TF_OFF_PCT_MAX,
                f_fid.get("decode_tf_off_argmax_pct"),
            )
        if isinstance(m.get("decode_tf_max_gap"), (int, float)):
            _add_check(
                checks,
                "l2.mistral5",
                "decode_tf_max_gap",
                m["decode_tf_max_gap"],
                "<=",
                M5_RULER_TF_MAX_GAP_MAX,
                f_fid.get("decode_tf_max_gap"),
            )
        if isinstance(m.get("long_tf_mean_abs_dlp"), (int, float)):
            _add_check(
                checks,
                "l2.mistral5",
                "long_tf_mean_abs_dlp",
                m["long_tf_mean_abs_dlp"],
                "<=",
                M5_RULER_LONG_TF_DLP_MAX,
                f_fid.get("long_tf_mean_abs_dlp"),
            )
        long_off_pct = m.get("long_tf_off_argmax_pct")
        if not isinstance(long_off_pct, (int, float)):
            lr = _parse_ratio(m.get("long_tf_off_argmax"))
            if lr is not None and lr[1] > 0:
                long_off_pct = round(100.0 * lr[0] / lr[1], 4)
        if isinstance(long_off_pct, (int, float)):
            _add_check(
                checks,
                "l2.mistral5",
                "long_tf_off_argmax_pct",
                long_off_pct,
                "<=",
                M5_RULER_LONG_TF_OFF_PCT_MAX,
                f_fid.get("long_tf_off_argmax_pct"),
            )
        if isinstance(m.get("long_tf_max_gap"), (int, float)):
            _add_check(
                checks,
                "l2.mistral5",
                "long_tf_max_gap",
                m["long_tf_max_gap"],
                "<=",
                M5_RULER_TF_MAX_GAP_MAX,
                f_fid.get("long_tf_max_gap"),
            )
        for k in ("needle_64k", "needle_256k", "needle_1m"):
            if k in m and k in f_fid:
                ar = _parse_ratio(m[k])
                fr = _parse_ratio(f_fid[k])
                if ar is not None:
                    need_p = fr[0] if fr is not None else ar[1]
                    _add_check(checks, "l2.mistral5", f"{k}_passed", ar[0], ">=", need_p)
        if isinstance(m.get("code_pool_max_mib"), (int, float)):
            _add_check(
                checks,
                "l2.mistral5",
                "code_pool_max_mib",
                m["code_pool_max_mib"],
                "<",
                hard_cp,
                (f_srv.get("tp4_interactive") or {}).get("code_pool_max_mib"),
            )
        if m.get("sse_sigterm_rc") is not None:
            _add_check(checks, "l2.mistral5", "sse_sigterm_rc", m["sse_sigterm_rc"], "==", 0, f_srv.get("sse_sigterm_rc"))

    dp4 = sessions.get("dp4") if isinstance(sessions.get("dp4"), dict) else None
    if dp4:
        m = dp4.get("metrics") if isinstance(dp4.get("metrics"), dict) else {}
        f_dp = f_srv.get("dp4_throughput") or {}
        for k in ("c1_t0", "c4_t0", "c16_t0", "c32_t0_max128"):
            if isinstance(m.get(k), (int, float)) and isinstance(f_dp.get(k), (int, float)):
                _add_check(checks, "l2.dp4", k, m[k], ">=", float(f_dp[k]) * (1.0 - tol), f_dp[k])
        if isinstance(m.get("code_pool_max_mib"), (int, float)):
            _add_check(checks, "l2.dp4", "code_pool_max_mib", m["code_pool_max_mib"], "<", hard_cp, f_dp.get("code_pool_max_mib"))
        if m.get("sse_sigterm_rc") is not None:
            _add_check(checks, "l2.dp4", "sse_sigterm_rc", m["sse_sigterm_rc"], "==", 0, f_srv.get("sse_sigterm_rc"))

    dp2 = sessions.get("dp2tp2") if isinstance(sessions.get("dp2tp2"), dict) else None
    if dp2:
        m = dp2.get("metrics") if isinstance(dp2.get("metrics"), dict) else {}
        f_d2 = f_srv.get("dp2tp2_smoke") or {}
        if isinstance(m.get("c8_t0_e2e_tps"), (int, float)) and isinstance(f_d2.get("c8_t0_e2e_tps"), (int, float)):
            _add_check(
                checks,
                "l2.dp2tp2",
                "c8_t0_e2e_tps",
                m["c8_t0_e2e_tps"],
                ">=",
                float(f_d2["c8_t0_e2e_tps"]) * (1.0 - tol),
                f_d2["c8_t0_e2e_tps"],
            )
        if isinstance(m.get("code_pool_mib"), (int, float)):
            _add_check(checks, "l2.dp2tp2", "code_pool_mib", m["code_pool_mib"], "<", hard_cp, f_d2.get("code_pool_mib"))
        if m.get("sse_sigterm_rc") is not None:
            _add_check(checks, "l2.dp2tp2", "sse_sigterm_rc", m["sse_sigterm_rc"], "==", 0, f_srv.get("sse_sigterm_rc"))

    tc = sessions.get("track_c") if isinstance(sessions.get("track_c"), dict) else None
    if tc:
        m = tc.get("metrics") if isinstance(tc.get("metrics"), dict) else {}
        if isinstance(m.get("synapse_free_gib"), (int, float)):
            _add_check(
                checks,
                "l2.track_c",
                "synapse_free_gib",
                m["synapse_free_gib"],
                ">=",
                float(f_tc["synapse_free_gib"]) - 1e-4,
                f_tc["synapse_free_gib"],
            )
        cpv = m.get("code_pool_peak_mib", m.get("code_pool_mib"))
        if isinstance(cpv, (int, float)):
            _add_check(checks, "l2.track_c", "code_pool_peak_mib", cpv, "<", hard_cp, f_tc.get("code_pool_peak_mib"))
        if isinstance(m.get("ppl"), (int, float)):
            _add_check(checks, "l2.track_c", "ppl", m["ppl"], "<=", float(f_tc["ppl"]) + ppl_tol, f_tc["ppl"])
        for k in ("c1_e2e_tps", "c64_e2e_tps"):
            if isinstance(m.get(k), (int, float)) and isinstance(f_tc.get(k), (int, float)):
                _add_check(checks, "l2.track_c", k, m[k], ">=", float(f_tc[k]) * (1.0 - tol), f_tc[k])
        if isinstance(m.get("kv_pool_total_frames"), (int, float)):
            _add_check(
                checks,
                "l2.track_c",
                "kv_pool_total_frames",
                m["kv_pool_total_frames"],
                ">=",
                f_tc["kv_pool_total_frames"],
                f_tc["kv_pool_total_frames"],
            )
        if m.get("sse_sigterm_rc") is not None:
            _add_check(checks, "l2.track_c", "sse_sigterm_rc", m["sse_sigterm_rc"], "==", 0, f_tc.get("sse_sigterm_rc"))


def _run_detect(kind: str) -> str:
    if kind == "l1":
        return "g2m_l1_summary_v1"
    if kind == "l2":
        return "g2m_l2_summary_v1"
    return "unknown"


def detect_run_kind(run: dict[str, Any]) -> str:
    schema = str(run.get("schema") or "")
    if schema == "g2m_l1_summary_v1":
        return "l1"
    if schema == "g2m_l2_summary_v1":
        return "l2"
    if "cases" in run and "bench_batch" in run:
        return "l1"
    if "sessions" in run and isinstance(run.get("sessions"), dict):
        return "l2"
    if "dsv41_track_c" in run:
        return "l2"
    return "l1"


def cmd_compare(args: argparse.Namespace) -> int:
    guard = validate_guardrails(args)
    floor = load_floor_or_die(args.floor)
    verify_required_tools_or_die()
    if args.atlas_verdict not in ATLAS_VERDICTS:
        fatal(f"invalid --atlas-verdict {args.atlas_verdict!r}; expected one of {ATLAS_VERDICTS}")
    tol_pct = float(args.tol_pct)
    ppl_tol = float(args.ppl_tol)
    if tol_pct < 0.0:
        fatal("--tol-pct must be >= 0")
    if ppl_tol < 0.0:
        fatal("--ppl-tol must be >= 0")

    if args.dry_run:
        print("\n=== [dry-run] compare ===")
        print(f"  run JSON: {args.run or '<RUN_JSON>'}")
        print(f"  floor: {args.floor} (source_tag={floor.get('source_tag')})")
        print(f"  tol-pct={tol_pct} ppl-tol={ppl_tol}")
        print(
            "  absolute checks: decode/micro t/s >= floor * (1 - tol_pct/100), "
            "latency <= floor * (1 + tol_pct/100), code_pool_mib < "
            f"{floor['invariants'].get('code_pool_hard_mib', CODE_POOL_HARD_MIB)}, "
            f"DSV4.1 synapse_free_gib >= {floor['dsv41_track_c']['synapse_free_gib']}, "
            "PPL <= floor + ppl_tol"
        )
        if args.record_atlas:
            atlas_script = REPO_ROOT / "tools" / "perf_atlas.py"
            atlas_cmd = [
                py_exe(),
                "tools/perf_atlas.py",
                "record",
                "--id",
                args.atlas_id or "auto-<timestamp>",
                "--model",
                "multi",
                "--wave",
                args.atlas_wave or "unknown",
                "--commit",
                args.atlas_commit or "HEAD",
                "--verdict",
                args.atlas_verdict,
                "--bucket",
                "T_device_local",
                "--change",
                args.atlas_change or "pareto harness compare",
                "--delta",
                "<computed summary>",
                "--caught-by",
                "g2m_pareto_harness",
                "--evidence",
                str(args.run or "<RUN_JSON>"),
            ]
            print(f"  perf_atlas.py present: {atlas_script.is_file()}")
            print(f"  $ {format_cmd(atlas_cmd)}")
        if args.out:
            print(f"  JSON report -> {args.out}")
        return 0

    if not args.run:
        fatal("compare requires --run <json>", 2)
    run_path = pathlib.Path(args.run)
    if not run_path.is_file():
        fatal(f"compare --run file not found: {args.run}", 2)
    run_obj = load_json_if(args.run)
    if not isinstance(run_obj, dict):
        fatal(f"compare --run is not a JSON object: {args.run}", 2)

    kind = detect_run_kind(run_obj)
    checks: list[dict[str, Any]] = []
    if kind == "l2":
        evaluate_l2_checks(run_obj, floor, tol_pct, ppl_tol, checks)
    else:
        evaluate_l1_checks(run_obj, floor, tol_pct, checks)

    failed = [c for c in checks if not c["passed"]]
    checks_ok = len(checks) > 0 and len(failed) == 0
    report: dict[str, Any] = {
        "schema": "g2m_pareto_compare_v1",
        "timestamp_utc": now_utc(),
        "run": str(args.run),
        "run_kind": kind,
        "floor": args.floor,
        "floor_source_tag": floor.get("source_tag"),
        "tol_pct": tol_pct,
        "ppl_tol": ppl_tol,
        "summary": {
            "total": len(checks),
            "passed": len(checks) - len(failed),
            "failed": len(failed),
        },
        "checks": checks,
        "failed": failed,
        "passed": bool(checks_ok),
    }

    print(f"=== Pareto Floor Compare (run={args.run}, kind={kind}) ===")
    for c in checks:
        tag = "PASS" if c["passed"] else "FAIL"
        fl = f" floor={c['floor']}" if "floor" in c else ""
        print(
            f"  [{tag}] {c['group']}.{c['name']}: actual={c['actual']} "
            f"{c['op']} limit={c['limit']}{fl}"
        )
    if not checks:
        eprint("[compare] no comparable metrics found in run JSON -> FAIL (fail-closed)")
    print(
        f"=== COMPARE RESULT: {'PASS' if report['passed'] else 'FAIL'} "
        f"({report['summary']['passed']}/{report['summary']['total']} checks) ==="
    )

    overall = bool(report["passed"])
    if args.record_atlas:
        atlas_script = REPO_ROOT / "tools" / "perf_atlas.py"
        if not atlas_script.is_file():
            fatal(
                "--record-atlas requires tools/perf_atlas.py, which is not present in this checkout",
                2,
            )
        delta_summary = {
            "run": str(args.run),
            "run_kind": kind,
            "floor": args.floor,
            "floor_source_tag": floor.get("source_tag"),
            "tol_pct": tol_pct,
            "ppl_tol": ppl_tol,
            "passed": bool(report["passed"]),
            "checks_total": len(checks),
            "checks_passed": len(checks) - len(failed),
            "checks_failed": len(failed),
            "failed": failed,
            "checks": checks,
        }
        aid = args.atlas_id or f"auto-{dt.datetime.now().strftime('%Y%m%d-%H%M%S')}"
        delta_text = (
            f"{kind} compare {'PASS' if report['passed'] else 'FAIL'} "
            f"({report['summary']['passed']}/{report['summary']['total']} checks vs "
            f"{floor.get('source_tag', 'floor')})"
        )
        atlas_cmd = [
            py_exe(),
            "tools/perf_atlas.py",
            "record",
            "--id",
            aid,
            "--model",
            "multi",
            "--wave",
            args.atlas_wave or "unknown",
            "--commit",
            args.atlas_commit or "HEAD",
            "--verdict",
            args.atlas_verdict,
            "--bucket",
            "T_device_local",
            "--change",
            args.atlas_change or f"pareto harness {kind} compare",
            "--delta",
            delta_text,
            "--caught-by",
            "g2m_pareto_harness",
            "--evidence",
            str(args.run),
        ]
        print(f"[compare] $ {format_cmd(atlas_cmd)}")
        ares = run_subprocess(atlas_cmd, cwd=REPO_ROOT, echo=True)
        report["atlas_record"] = {
            "cmd": atlas_cmd,
            "rc": ares["rc"],
            "seconds": ares["seconds"],
            "error": ares.get("error"),
        }
        if ares["rc"] != 0:
            overall = False
            eprint(f"[compare] perf_atlas record failed rc={ares['rc']} err={ares.get('error')}")

    report["passed"] = overall
    write_json(args.out, report)
    if args.out:
        print(f"[compare] report -> {args.out}")
    return 0 if overall else 1


# ---------------------------------------------------------------------------
# Dry-run orchestration (all subcommands)
# ---------------------------------------------------------------------------


def print_common_dry_run_header(args: argparse.Namespace, guard: dict[str, Any], floor: dict[str, Any]) -> list[dict[str, Any]]:
    entries, _ = check_tool_presence()
    print("=== g2m_pareto_harness dry-run ===")
    print(
        f"floor: {args.floor} | source_tag={floor.get('source_tag')} | "
        f"schema_version={floor.get('schema_version')} | commit={floor.get('source_commit')}"
    )
    print(
        f"safety guardrails: modules={guard['modules_csv']} (allowed {{0,1,2,3}}; "
        f"forbidden {{{','.join(str(m) for m in FORBIDDEN_MODULES)}}}), "
        f"port={guard['port']}, dsv41_port={guard['dsv41_port']} "
        f"(forbidden ports {', '.join(str(p) for p in FORBIDDEN_PORTS)})"
    )
    numactl = shutil.which("numactl")
    print(f"numactl: {numactl if numactl else 'not found on this host (silicon cmds run unwrapped)'}")
    print(f"python helper: {py_exe()} | HABANA_VISIBLE_MODULES={guard['modules_csv']}")
    print_tool_table(entries)
    return entries


def dry_run_all(args: argparse.Namespace) -> int:
    _defaults: dict[str, Any] = {
        "prod_health_url": DEFAULT_PROD_HEALTH_URL,
        "run_env_check": False,
        "skip_build": False,
        "jobs": 16,
        "g2w": None,
        "tekken": None,
        "mme_desc": "./mme_descs_m5",
        "cases": "tp4_4k,tp4_64k,tp1_64k",
        "quick": False,
        "baseline_50mhz": None,
        "work_dir": DEFAULT_L1_WORK_DIR,
        "ckpt": None,
        "weights": None,
        "dsv41_weights": None,
        "dsv41_ckpt": None,
        "dsv41_engram_meta": None,
        "dsv41_mme_desc": "./mme_descs",
        "dsv41_scal_cfg": "tools/scal-g2m.json",
        "sessions": "tp4,dp4,dp2tp2,track_c",
        "run_speedtest": False,
        "run": None,
        "tol_pct": 2.0,
        "ppl_tol": 0.0001,
        "record_atlas": False,
        "atlas_id": "",
        "atlas_wave": "",
        "atlas_commit": "",
        "atlas_verdict": "KEEP",
        "atlas_change": "",
    }
    for _k, _v in _defaults.items():
        if not hasattr(args, _k):
            setattr(args, _k, _v)
    guard = validate_guardrails(args)
    floor = load_floor_or_die(args.floor)
    entries, missing = check_tool_presence()
    print_common_dry_run_header(args, guard, floor)
    if missing:
        fatal(f"missing required tool scripts under tools/: {', '.join(missing)}", 2)

    # 1. preflight plan
    env_check_cmd = silicon_prefix(
        [
            py_exe(),
            "tools/preflight_env_check.py",
            "--local",
            "--group",
            "4a",
            "--allow-peer-idle",
            "--out",
            PREFLIGHT_ENV_OUT,
        ]
    )
    print("\n=== [dry-run] preflight ===")
    print(f"  GET (read-only) {getattr(args, 'prod_health_url', DEFAULT_PROD_HEALTH_URL)}  -> require status == 'ok'")
    print(
        "  $ hl-smi -Q index,module_id,memory.used,utilization.aip -f csv,noheader  "
        f"(modules {guard['modules_csv']} idle: <= {IDLE_HL_SMI_MEM_MIB_MAX} MiB, 0% util)"
    )
    if getattr(args, "run_env_check", False):
        print(f"  $ {format_cmd(env_check_cmd)}")

    # 2. l0 plan
    build_dir = pathlib.Path(args.build_dir)
    l0_work = pathlib.Path(L0_WORK_DIR)
    print("\n=== [dry-run] l0 ===")
    jobs = getattr(args, "jobs", 16)
    print(
        f"  (a) $ {format_cmd(silicon_prefix(['cmake', '--build', str(build_dir), f'-j{jobs}']))}"
    )
    present_tests = [n for n in L0_TEST_BINARIES if resolve_binary(build_dir, n) is not None]
    print(
        f"  (b) unit tests present: {', '.join(present_tests) if present_tests else '(none in build dir -> all skipped)'}"
    )
    print(
        f"  (c) $ {format_cmd(silicon_prefix([shutil.which('bash') or 'bash', 'tools/check_direct_kernels.sh', str(build_dir / 'tpc')]))}"
    )
    print(f"  (d) $ {format_cmd(silicon_prefix([py_exe(), 'tools/check_tpc_abi.py']))}")
    print(f"  (e) $ {format_cmd(silicon_prefix([py_exe(), 'tools/check_static_guards.py']))}")
    print(
        f"  (f) $ {format_cmd(silicon_prefix([py_exe(), 'tools/check_layer_isolation.py', '--build-dir', str(build_dir)]))}"
    )
    print(
        f"  (g) nm -C {build_dir}/CMakeFiles/*/src/mistral5*.cpp.o -> assert NM_M5_DSV41_ENGRAM == 0"
    )
    print(f"  (h) $ {format_cmd(silicon_prefix([py_exe(), 'tools/check_oss_hygiene.py']))}")
    print(f"  logs: {l0_work}")

    # 3. l1 plan
    print_l1_plan(args, guard, floor)

    # 4. l2 plan
    build_dir = pathlib.Path(args.build_dir)
    work_dir = pathlib.Path(L2_WORK_DIR)
    sessions = list(L2_SESSIONS)
    print("\n=== [dry-run] l2 ===")
    binary = resolve_binary(build_dir, "g2m_server") or (build_dir / "g2m_server")
    print(f"  binary: {binary} ({'present' if binary.is_file() else 'absent'})")
    print(f"  sessions: {', '.join(sessions)}")
    print(
        f"  ports: mistral5={guard['port']} dsv41={guard['dsv41_port']} "
        f"(forbidden production ports: {', '.join(str(p) for p in FORBIDDEN_PORTS)})"
    )
    print(f"  env HABANA_VISIBLE_MODULES={guard['modules_csv']}; work_dir={work_dir}")
    for s in sessions:
        if s == "tp4":
            cmd = mistral5_server_cmd(args, guard, "interactive", 262144, binary)
            print(f"  [tp4] $ {format_cmd(silicon_prefix(cmd))}")
            print(
                f"       -> eval_mistral5_ppl_logprob.py, eval_longctx_needle.py (64K/256K), "
                "active SSE SIGTERM drain"
            )
            if getattr(args, "run_speedtest", False):
                print("       -> eval_llm_speedtest.py --preset m5_512_256k")
        elif s == "dp4":
            cmd = mistral5_server_cmd(args, guard, "throughput", 262144, binary)
            print(f"  [dp4] $ {format_cmd(silicon_prefix(cmd))}")
            print("       -> built-in stdlib SSE concurrency benchmark C=1,4,16,32; graceful SIGTERM")
        elif s == "dp2tp2":
            cmd = mistral5_server_cmd(args, guard, "throughput", 524288, binary)
            print(f"  [dp2tp2] $ {format_cmd(silicon_prefix(cmd))}")
            print("       -> built-in stdlib SSE C=8 smoke; graceful SIGTERM")
        elif s == "track_c":
            cmd = dsv41_server_cmd(args, guard, binary)
            print(f"  [track_c] $ {format_cmd(silicon_prefix(cmd))}")
            print(
                "       -> /health check (synapse_free_gib/code_pool/kv_pool_total_frames), "
                "eval_ppl_logprob.py, eval_c64_serving.py --concurrencies 1,64 --max-tokens 160, "
                "active SSE SIGTERM drain"
            )

    # 5. compare plan
    atlas_script = REPO_ROOT / "tools" / "perf_atlas.py"
    print("\n=== [dry-run] compare ===")
    tol_pct = getattr(args, "tol_pct", 2.0)
    ppl_tol = getattr(args, "ppl_tol", 0.0001)
    print(f"  run JSON: {getattr(args, 'run', None) or '<RUN_JSON>'}")
    print(
        f"  absolute gate: t/s >= floor * (1 - {tol_pct}/100), latency <= floor * "
        f"(1 + {tol_pct}/100), code_pool_mib < {floor['invariants'].get('code_pool_hard_mib', CODE_POOL_HARD_MIB)}, "
        f"DSV4.1 synapse_free_gib >= {floor['dsv41_track_c']['synapse_free_gib']}, PPL <= floor + {ppl_tol}"
    )
    if getattr(args, "record_atlas", False):
        print(
            f"  $ {format_cmd([py_exe(), 'tools/perf_atlas.py', 'record', '--id', getattr(args, 'atlas_id', '') or 'auto-<timestamp>', '--wave', getattr(args, 'atlas_wave', '') or 'unknown', '--commit', getattr(args, 'atlas_commit', '') or 'HEAD', '--verdict', getattr(args, 'atlas_verdict', 'KEEP'), '--change', getattr(args, 'atlas_change', '') or 'pareto harness compare', '--delta', '<computed summary>'])}"
        )
        print(f"  tools/perf_atlas.py present: {atlas_script.is_file()}")
    print("\n[dry-run] all subcommands validated; nothing executed on silicon.")
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def add_common_options(p: argparse.ArgumentParser, suppress: bool) -> None:
    if suppress:
        p.add_argument("--dry-run", action="store_true", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
        p.add_argument("--floor", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
        p.add_argument("--modules", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
        p.add_argument("--port", type=int, default=argparse.SUPPRESS, help=argparse.SUPPRESS)
        p.add_argument("--dsv41-port", type=int, default=argparse.SUPPRESS, help=argparse.SUPPRESS)
        p.add_argument("--build-dir", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
        p.add_argument("--out", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    else:
        p.add_argument(
            "--dry-run",
            action="store_true",
            help="Validate floor JSON + safety guardrails + tool presence and print the command plan",
        )
        p.add_argument("--floor", default=DEFAULT_FLOOR, help=f"Golden floor JSON (default: {DEFAULT_FLOOR})")
        p.add_argument(
            "--modules",
            default=DEFAULT_MODULES,
            help="Gaudi2 dev module subset of {0,1,2,3} (default: 0,1,2,3; 4..7 forbidden)",
        )
        p.add_argument(
            "--port",
            type=int,
            default=DEFAULT_PORT,
            help=f"Isolated Mistral 5 server port (default: {DEFAULT_PORT}; production ports forbidden)",
        )
        p.add_argument(
            "--dsv41-port",
            type=int,
            default=DEFAULT_DSV41_PORT,
            help=f"Isolated DSV4.1 server port (default: {DEFAULT_DSV41_PORT}; production ports forbidden)",
        )
        p.add_argument("--build-dir", default="build", help="CMake build directory (default: build)")
        p.add_argument("--out", default=None, help="Write JSON report to this path")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="g2m_pareto_harness.py",
        description=(
            "G2M-V2 L0/L1/L2 + DSV4.1 Track C Pareto harness with absolute floor gates "
            "and fail-closed module/port safety guardrails."
        ),
    )
    add_common_options(parser, suppress=False)

    common_sup = argparse.ArgumentParser(add_help=False)
    add_common_options(common_sup, suppress=True)
    sub = parser.add_subparsers(dest="cmd", metavar="{preflight,l0,l1,l2,compare}")

    p_pre = sub.add_parser(
        "preflight",
        parents=[common_sup],
        help="Read-only preflight: prod /health, hl-smi idle check, optional env gate",
    )
    p_pre.add_argument("--prod-health-url", default=DEFAULT_PROD_HEALTH_URL)
    p_pre.add_argument("--run-env-check", action="store_true")
    p_pre.set_defaults(func=cmd_preflight)

    p_l0 = sub.add_parser(
        "l0",
        parents=[common_sup],
        help="Build + unit binaries + direct-kernel/ABI/static/layer/OSS gates",
    )
    p_l0.add_argument("--skip-build", action="store_true")
    p_l0.add_argument("--jobs", type=int, default=16)
    p_l0.set_defaults(func=cmd_l0)

    p_l1 = sub.add_parser(
        "l1",
        parents=[common_sup],
        help="Mistral 5 micro benchmarks + 50 MHz DEVICE_TICK profiler + floor diff",
    )
    p_l1.add_argument("--g2w", default=None)
    p_l1.add_argument("--tekken", default=None)
    p_l1.add_argument("--mme-desc", default="./mme_descs_m5")
    p_l1.add_argument("--cases", default="tp4_4k,tp4_64k,tp1_64k")
    p_l1.add_argument("--quick", action="store_true")
    p_l1.add_argument("--baseline-50mhz", default=None)
    p_l1.add_argument("--work-dir", default=DEFAULT_L1_WORK_DIR)
    p_l1.set_defaults(func=cmd_l1)

    p_l2 = sub.add_parser(
        "l2",
        parents=[common_sup],
        help="Isolated g2m_server sessions (TP4/DP4/DP2xTP2/DSV4.1 Track C)",
    )
    p_l2.add_argument("--ckpt", default=None)
    p_l2.add_argument("--weights", default=None)
    p_l2.add_argument("--mme-desc", default="./mme_descs_m5")
    p_l2.add_argument("--dsv41-weights", default=None)
    p_l2.add_argument("--dsv41-ckpt", default=None)
    p_l2.add_argument("--dsv41-engram-meta", default=None)
    p_l2.add_argument("--dsv41-mme-desc", default="./mme_descs")
    p_l2.add_argument("--dsv41-scal-cfg", default="tools/scal-g2m.json")
    p_l2.add_argument("--sessions", default="tp4,dp4,dp2tp2,track_c")
    p_l2.add_argument("--run-speedtest", action="store_true")
    p_l2.set_defaults(func=cmd_l2)

    p_cmp = sub.add_parser(
        "compare",
        parents=[common_sup],
        help="Compare a run JSON against the absolute floor (+ optional perf_atlas record)",
    )
    p_cmp.add_argument("--run", default=None)
    p_cmp.add_argument("--tol-pct", type=float, default=2.0)
    p_cmp.add_argument("--ppl-tol", type=float, default=0.0001)
    p_cmp.add_argument("--record-atlas", action="store_true")
    p_cmp.add_argument("--atlas-id", default="")
    p_cmp.add_argument("--atlas-wave", default="")
    p_cmp.add_argument("--atlas-commit", default="")
    p_cmp.add_argument("--atlas-verdict", default="KEEP")
    p_cmp.add_argument("--atlas-change", default="")
    p_cmp.set_defaults(func=cmd_compare)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "cmd", None) is None:
        if getattr(args, "dry_run", False):
            return dry_run_all(args)
        parser.print_help(sys.stderr)
        fatal("no subcommand given (use preflight|l0|l1|l2|compare, or --dry-run for a full plan)", 2)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
