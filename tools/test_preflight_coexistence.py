#!/usr/bin/env python3
"""Offline mock unit tests for Multi-Group Host Coexistence Gate.

Verifies:
  1. `tools/preflight_env_check.py`:
     - CLI `--allow-peer-external` default & independence from `--allow-peer-idle`
     - Complete 4-state peer gate (`healthy`, `stopped_idle`, `external_active`,
       `unhealthy_degraded`) across all 4 flag combinations & strict orthogonality
     - Fail-closed guarantees for `unhealthy_degraded`, incomplete/negative card
       telemetry, and target Group-A (`Modules 0..3`) HBM/util/external-holder occupancy
     - Read-only Group-B external holder `Cpus_allowed_list` overlap advisory (`WARN`)
     - NUMA Node 0 (`mem_free_mb`), `MemAvailable`, and `/dev/shm` (`shm_free_gib`)
       exact WARN/FAIL boundaries & missing-telemetry fail-closed when `external_active`
     - Real `REMOTE_COLLECTOR_PY` `collect_accel_holders()` mapping `/sys/class/accel/accel*/device`
       PCI BDF -> `module_id` (non-identity `8x HL-225` permutation), ignoring `accel_controlD*`,
       handling `PermissionError`/`FileNotFoundError` into `fd_scan_unreadable_pids`,
       and excluding `g2m_processes` & kernel threads
     - Backward compatibility with legacy `docs/phase4a_w1_env_fingerprint.json`
  2. `tools/launch_g2m_4a.sh`:
     - `bash -n` syntax check
     - End-to-end shell execution tests with mocked PATH binaries verifying
       `--allow-peer-external` parsing before `<cmd>` and after `start`/`exec` before `--`,
       deduplication, strict non-leakage into `g2m_server "$@"`, preservation of
       `HABANA_VISIBLE_MODULES="0,1,2,3"`, `numactl --cpunodebind=0 --membind=0`,
       `flock -x /tmp/g2m_gaudi4_a.lock`, and fail-closed abort when preflight fails
"""
from __future__ import annotations

import copy
import glob
import io
import json
import os
import pathlib
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from typing import Any
from unittest import mock

TOOLS_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import preflight_env_check as pf  # noqa: E402


# Example 8x HL-225 bus_id -> module_id permutation from multi-card topology
SAMPLE_8C_CARDS: list[tuple[int, int, str]] = [
    (0, 6, "0000:01:00.0"),
    (1, 4, "0000:03:00.0"),
    (2, 7, "0000:02:00.0"),
    (3, 2, "0000:05:00.0"),
    (4, 5, "0000:04:00.0"),
    (5, 1, "0000:08:00.0"),
    (6, 0, "0000:07:00.0"),
    (7, 3, "0000:06:00.0"),
]


def make_base_telemetry() -> dict[str, Any]:
    """Return a clean, all-idle baseline telemetry snapshot modeled on 8x HL-225."""
    cards = [
        {
            "index": idx,
            "module_id": mod,
            "bus_id": bdf,
            "memory_used_mib": 768,
            "memory_total_mib": 98304,
            "utilization_aip_pct": 0,
            "clocks_current_soc_mhz": 1650,
            "temperature_aip_c": 27,
        }
        for idx, mod, bdf in SAMPLE_8C_CARDS
    ]
    hbl_devs = [
        {
            "device": f"hbl_{idx}",
            "bus_id": bdf,
            "module_id": mod,
            "group": "4a" if mod in (0, 1, 2, 3) else "4b",
            "active_count": 21,
            "down_ports": [{"port": 9, "state": "DOWN", "physical_state": "DISABLED"}],
            "port9_state": "DOWN/DISABLED",
        }
        for idx, mod, bdf in SAMPLE_8C_CARDS
    ]
    return {
        "timestamp_utc": "2026-12-08T18:00:00Z",
        "hostname": "gaudi2-node",
        "kernel": "6.8.0-151-generic",
        "uptime_s": 30000.0,
        "boot_time_utc": "2026-12-08T09:45:00Z",
        "hl_smi_rc": 0,
        "hl_smi_err": "",
        "cards": cards,
        "numa": {
            "numactl_path": "/usr/bin/numactl",
            "nodes": {
                "0": {
                    "cpu_count": 64,
                    "cpu_min": 0,
                    "cpu_max": 63,
                    "mem_size_mb": 483659,
                    "mem_free_mb": 146345,
                },
                "1": {
                    "cpu_count": 64,
                    "cpu_min": 64,
                    "cpu_max": 127,
                    "mem_size_mb": 483810,
                    "mem_free_mb": 65536,
                },
            },
            "g2m_processes": [],
        },
        "accel_to_module": {f"accel{idx}": mod for idx, mod, _ in SAMPLE_8C_CARDS},
        "external_accel_holders": [],
        "fd_scan_unreadable_pids": [],
        "cpu_freq": {
            "cpufreq_available": False,
            "scaling_governors": ["unavailable_fixed_no_cpufreq"],
            "intel_pstate_present": False,
            "cpu_count": 128,
            "mhz_min": 2900.0,
            "mhz_avg": 2900.0,
            "mhz_max": 2900.0,
        },
        "roce": {
            "nic_auto_neg_mask": 0xFFFDFF,
            "nic_auto_neg_mask_hex": "0xfffdff",
            "nic_ports_mask_hex": "0xffffff",
            "nic_ports_ext_mask_hex": "0xffffff",
            "port9_autoneg_deviation": False,
            "port9_expected_mask_hex": "0xfffdff",
            "rdma_rc": 0,
            "devices": hbl_devs,
        },
        "ports": {
            "8081": {"reachable": False, "status": None, "error": "Connection refused"},
            "8082": {"reachable": False, "status": None, "error": "Connection refused"},
        },
        "host_mem": {
            "ram_gib": {
                "MemTotal": 944.8,
                "MemAvailable": 637.84,
                "Buffers": 5.6,
                "Cached": 781.42,
            },
            "shm_total_gib": 472.4,
            "shm_free_gib": 178.42,
            "shm_g2m_assets_bytes": {k: 1024 for k in pf.REQUIRED_SHM_ASSETS},
        },
    }


def set_card(raw: dict[str, Any], mod_id: int, mem_mib: int, util_pct: int) -> None:
    for c in raw["cards"]:
        if c["module_id"] == mod_id:
            c["memory_used_mib"] = mem_mib
            c["utilization_aip_pct"] = util_pct
            return
    raise KeyError(f"module_id {mod_id} not found")


def get_check(fp: dict[str, Any], name: str) -> dict[str, str]:
    for chk in fp["checks"]:
        if chk["name"] == name:
            return chk
    raise KeyError(f"check {name!r} not in {[c['name'] for c in fp['checks']]}")


def has_check(fp: dict[str, Any], name: str) -> bool:
    return any(chk["name"] == name for chk in fp["checks"])


def load_collector_helpers() -> dict[str, Any]:
    """Extract and compile the real collector helpers from REMOTE_COLLECTOR_PY."""
    compile(pf.REMOTE_COLLECTOR_PY, "<REMOTE_COLLECTOR_PY>", "exec")
    m_rt = re.search(
        r"(def read_text\(path\):.*?\n        return None\n)",
        pf.REMOTE_COLLECTOR_PY,
        re.S,
    )
    m_block = re.search(
        r"(# 2a\. Read-only /sys/class/accel.*?\n    return accel_to_mod, external_holders, sorted\(unreadable_pids\)\n)",
        pf.REMOTE_COLLECTOR_PY,
        re.S,
    )
    assert m_rt is not None and m_block is not None, "Could not locate collector helpers in REMOTE_COLLECTOR_PY"
    ns: dict[str, Any] = {"glob": glob, "os": os, "re": re, "stat": stat}
    exec(m_rt.group(1) + "\n" + m_block.group(1), ns)
    return ns


def load_collect_accel_holders_fn():
    """Extract and compile the real `collect_accel_holders` helper from REMOTE_COLLECTOR_PY."""
    return load_collector_helpers()["collect_accel_holders"]


def find_bash_executable() -> str | None:
    candidates = [
        shutil.which("bash"),
        r"C:\Program Files\Git\bin\bash.exe",
        r"C:\Program Files\Git\usr\bin\bash.exe",
    ]
    for cand in candidates:
        if cand and os.path.isfile(cand):
            return cand
    return None


class TestPreflightPeer4StateMachine(unittest.TestCase):
    def test_remote_collector_syntax_valid(self) -> None:
        compile(pf.REMOTE_COLLECTOR_PY, "<REMOTE_COLLECTOR_PY>", "exec")

    def test_state1_healthy_all_flag_combos(self) -> None:
        raw = make_base_telemetry()
        raw["ports"]["8082"] = {"reachable": True, "status": 200, "body": {"ok": True}}
        for m in (4, 5, 6, 7):
            set_card(raw, m, 80000, 12)
        for allow_idle in (False, True):
            for allow_ext in (False, True):
                fp = pf.evaluate_fingerprint(
                    raw, "4a", False, allow_idle, True, 900, allow_peer_external=allow_ext
                )
                self.assertEqual(fp["peer_state"], "healthy")
                self.assertEqual(get_check(fp, "peer_4b_isolation")["status"], "PASS")
                self.assertTrue(fp["passed"])
                self.assertFalse(has_check(fp, "numa_node0_shm_headroom"))

    def test_state2_stopped_idle_orthogonality(self) -> None:
        raw = make_base_telemetry()
        cases = [
            (False, False, "FAIL", False),
            (False, True, "FAIL", False),  # --allow-peer-external MUST NOT permit stopped_idle
            (True, False, "WARN", True),
            (True, True, "WARN", True),
        ]
        for allow_idle, allow_ext, exp_st, exp_pass in cases:
            with self.subTest(allow_idle=allow_idle, allow_ext=allow_ext):
                fp = pf.evaluate_fingerprint(
                    raw, "4a", False, allow_idle, True, 900, allow_peer_external=allow_ext
                )
                self.assertEqual(fp["peer_state"], "stopped_idle")
                self.assertEqual(get_check(fp, "peer_4b_isolation")["status"], exp_st)
                self.assertEqual(fp["passed"], exp_pass)
                self.assertFalse(has_check(fp, "numa_node0_shm_headroom"))

    def test_state3_external_active_orthogonality_and_variants(self) -> None:
        # Variant A: external job occupying all 4 Group-B cards (m4..7)
        raw_full = make_base_telemetry()
        for m in (4, 5, 6, 7):
            set_card(raw_full, m, 45000, 78)

        # Variant B: single peer card over idle_mib_max (901 MiB / 0%)
        raw_mem_only = make_base_telemetry()
        set_card(raw_mem_only, 6, 901, 0)

        # Variant C: single peer card non-zero AIP util (768 MiB / 5%)
        raw_util_only = make_base_telemetry()
        set_card(raw_util_only, 5, 768, 5)

        for label, raw in [("full_ext", raw_full), ("mem_901", raw_mem_only), ("util_5pct", raw_util_only)]:
            cases = [
                (False, False, "FAIL", False),
                (True, False, "FAIL", False),  # --allow-peer-idle MUST NOT permit external_active
                (False, True, "WARN", True),
                (True, True, "WARN", True),
            ]
            for allow_idle, allow_ext, exp_st, exp_pass in cases:
                with self.subTest(variant=label, allow_idle=allow_idle, allow_ext=allow_ext):
                    fp = pf.evaluate_fingerprint(
                        raw, "4a", False, allow_idle, True, 900, allow_peer_external=allow_ext
                    )
                    self.assertEqual(fp["peer_state"], "external_active")
                    self.assertEqual(get_check(fp, "peer_4b_isolation")["status"], exp_st)
                    self.assertEqual(get_check(fp, "numa_node0_shm_headroom")["status"], "PASS")
                    self.assertEqual(fp["passed"], exp_pass)

    def test_state4_unhealthy_degraded_always_fails_closed(self) -> None:
        peer_proc_variants = [
            {
                "pid": 4242,
                "ppid": 1,
                "cmdline": "/opt/g2m/build/g2m_server --modules 4,5,6,7 --port 8082",
                "habana_visible_modules": "4,5,6,7",
                "cpus_allowed_list": "64-127",
                "mems_allowed_list": "1",
            },
            {
                # Cross-UID g2m_server with unreadable environ (empty vis_mods) & '=' CLI style
                "pid": 4243,
                "ppid": 1,
                "cmdline": "/opt/g2m/build/g2m_server --modules=4,5,6,7 --port=8082",
                "habana_visible_modules": "",
                "cpus_allowed_list": "64-127",
                "mems_allowed_list": "1",
            },
            {
                # Partial-subset g2m_dsv41_test on Group-B modules 4,5
                "pid": 4244,
                "ppid": 1,
                "cmdline": "/opt/g2m/build/g2m_dsv41_test --modules 4,5",
                "habana_visible_modules": "",
                "cpus_allowed_list": "64-127",
                "mems_allowed_list": "1",
            },
        ]
        for card_active in (True, False):
            for proc in peer_proc_variants:
                raw = make_base_telemetry()
                if card_active:
                    for m in (4, 5, 6, 7):
                        set_card(raw, m, 65000, 10)
                raw["numa"]["g2m_processes"] = [proc]
                for allow_idle in (False, True):
                    for allow_ext in (False, True):
                        with self.subTest(
                            card_active=card_active,
                            pid=proc["pid"],
                            allow_idle=allow_idle,
                            allow_ext=allow_ext,
                        ):
                            fp = pf.evaluate_fingerprint(
                                raw, "4a", False, allow_idle, True, 900, allow_peer_external=allow_ext
                            )
                            self.assertEqual(fp["peer_state"], "unhealthy_degraded")
                            self.assertEqual(get_check(fp, "peer_4b_isolation")["status"], "FAIL")
                            self.assertFalse(fp["passed"])

    def test_incomplete_or_negative_peer_card_telemetry_fails_closed(self) -> None:
        # Missing peer card
        raw_missing = make_base_telemetry()
        raw_missing["cards"] = [c for c in raw_missing["cards"] if c["module_id"] != 7]
        fp = pf.evaluate_fingerprint(raw_missing, "4a", False, True, True, 900, allow_peer_external=True)
        self.assertEqual(fp["peer_state"], "unhealthy_degraded")
        self.assertEqual(get_check(fp, "peer_4b_isolation")["status"], "FAIL")
        self.assertFalse(fp["passed"])

        # Negative parse error in peer card telemetry
        raw_neg = make_base_telemetry()
        set_card(raw_neg, 4, -1, 0)
        fp2 = pf.evaluate_fingerprint(raw_neg, "4a", False, True, True, 900, allow_peer_external=True)
        self.assertEqual(fp2["peer_state"], "unhealthy_degraded")
        self.assertEqual(get_check(fp2, "peer_4b_isolation")["status"], "FAIL")
        self.assertFalse(fp2["passed"])

    def test_unattributed_g2m_process_fails_closed_even_with_all_flags(self) -> None:
        # Cross-UID g2m_dsv41_test with unreadable environ & fd and no --modules/--port
        unattr_proc = {
            "pid": 4300,
            "ppid": 1,
            "comm": "g2m_dsv41_test",
            "cmdline": "/opt/g2m/build/g2m_dsv41_test --weights /dev/shm/g2m/dsv41_ep8",
            "habana_visible_modules": "",
            "held_modules": [],
            "cpus_allowed_list": "64-127",
            "mems_allowed_list": "1",
        }
        for card_active in (True, False):
            raw = make_base_telemetry()
            if card_active:
                for m in (4, 5, 6, 7):
                    set_card(raw, m, 50000, 30)
            raw["numa"]["g2m_processes"] = [unattr_proc]
            for allow_idle in (False, True):
                for allow_ext in (False, True):
                    with self.subTest(card_active=card_active, allow_idle=allow_idle, allow_ext=allow_ext):
                        fp = pf.evaluate_fingerprint(
                            raw, "4a", False, allow_idle, True, 900, allow_peer_external=allow_ext
                        )
                        self.assertEqual(fp["peer_state"], "unhealthy_degraded")
                        self.assertEqual(get_check(fp, "peer_4b_isolation")["status"], "FAIL")
                        self.assertFalse(fp["passed"])

    def test_g2m_process_attributed_by_held_modules_and_long_cmdline(self) -> None:
        # Long (>240 char) g2m_server cmdline with --port 8082 at the tail must match peer_procs
        long_cmd = (
            "/opt/gaudirun-server/build/g2m_server "
            "--weights /dev/shm/g2m/dsv41_ep8 "
            "--ckpt /mnt/dsv41/DeepSeek-V4.1-Flash "
            "--engram-meta /dev/shm/g2m/engram_meta.bin "
            "--mme-desc /opt/gaudirun-server/mme_descs "
            "--scal-cfg /opt/gaudirun-server/tools/scal-g2m.json "
            "--host 0.0.0.0 --port 8082"
        )
        self.assertGreater(len(long_cmd), 240)
        raw_long = make_base_telemetry()
        for m in (4, 5, 6, 7):
            set_card(raw_long, m, 65000, 10)
        raw_long["numa"]["g2m_processes"] = [
            {
                "pid": 4301,
                "ppid": 1,
                "cmdline": long_cmd,
                "habana_visible_modules": "",
                "cpus_allowed_list": "64-127",
                "mems_allowed_list": "1",
            }
        ]
        fp_long = pf.evaluate_fingerprint(raw_long, "4a", False, True, True, 900, allow_peer_external=True)
        self.assertEqual(fp_long["peer_state"], "unhealthy_degraded")
        self.assertFalse(fp_long["passed"])

        # Same-UID g2m_dsv41_test on 4a attributed purely via held_modules (no --modules/env)
        # must NOT block external_active on 4b when --allow-target-active --allow-peer-external
        raw_held = make_base_telemetry()
        for m in (0, 1, 2, 3):
            set_card(raw_held, m, 30000, 20)
        for m in (4, 5, 6, 7):
            set_card(raw_held, m, 45000, 60)
        raw_held["numa"]["g2m_processes"] = [
            {
                "pid": 4302,
                "ppid": 1,
                "cmdline": "/opt/gaudirun-server/build/g2m_dsv41_test --smoke",
                "habana_visible_modules": "",
                "held_modules": [0, 1, 2, 3],
                "cpus_allowed_list": "0-63",
                "mems_allowed_list": "0",
            }
        ]
        fp_held = pf.evaluate_fingerprint(raw_held, "4a", True, False, True, 900, allow_peer_external=True)
        self.assertEqual(fp_held["peer_state"], "external_active")
        self.assertEqual(get_check(fp_held, "target_4a_numa_pin")["status"], "PASS")
        self.assertTrue(fp_held["passed"])

    def test_peer_g2m_on_alt_port_8081_attributed_by_modules_not_port(self) -> None:
        # Peer g2m_server bound to --modules 4,5,6,7 but listening on --port 8081 (target's default port).
        # Explicit module binding must win over --port so the process is attributed to peer 4b, not target 4a.
        peer_proc = {
            "pid": 4401,
            "ppid": 1,
            "comm": "g2m_server",
            "cmdline": "/opt/g2m/build/g2m_server --modules 4,5,6,7 --port 8081",
            "habana_visible_modules": "",
            "held_modules": [],
            "cpus_allowed_list": "64-127",
            "mems_allowed_list": "1",
        }
        self.assertFalse(pf._proc_matches_group(peer_proc, [0, 1, 2, 3], 8081))
        self.assertTrue(pf._proc_matches_group(peer_proc, [4, 5, 6, 7], 8081))

        raw = make_base_telemetry()
        raw["ports"]["8081"] = {"reachable": True, "status": 200, "body": {"status": "ok"}}
        raw["numa"]["g2m_processes"] = [peer_proc]
        fp = pf.evaluate_fingerprint(
            raw,
            "4a",
            False,
            False,
            True,
            900,
            allow_peer_external=False,
            target_port=18082,
            peer_port=8081,
        )
        self.assertEqual(fp["peer_state"], "healthy")
        self.assertEqual(get_check(fp, "peer_4b_isolation")["status"], "PASS")
        self.assertEqual(get_check(fp, "target_4a_numa_pin")["status"], "PASS")
        self.assertTrue(fp["passed"])

    def test_cli_main_allow_peer_external_wiring_and_empty_out(self) -> None:
        raw_ext = make_base_telemetry()
        for m in (4, 5, 6, 7):
            set_card(raw_ext, m, 45000, 65)

        # Default (no --allow-peer-external): must exit 1
        with (
            mock.patch.object(pf, "collect_telemetry", return_value=raw_ext),
            mock.patch.object(
                sys,
                "argv",
                ["preflight_env_check.py", "--group", "4a", "--allow-peer-idle", "--require-shm-weights", "--out", ""],
            ),
        ):
            rc_fail = pf.main()
        self.assertEqual(rc_fail, 1)

        # With --allow-peer-external and --out "": must exit 0
        with (
            mock.patch.object(pf, "collect_telemetry", return_value=raw_ext),
            mock.patch.object(
                sys,
                "argv",
                [
                    "preflight_env_check.py",
                    "--group",
                    "4a",
                    "--allow-peer-external",
                    "--require-shm-weights",
                    "--out",
                    "",
                ],
            ),
        ):
            rc_ok = pf.main()
        self.assertEqual(rc_ok, 0)


class TestTargetIsolationAndExternalHolders(unittest.TestCase):
    def test_target_4a_non_idle_always_fails_even_with_peer_flags(self) -> None:
        for mod, mem, util in [(0, 901, 0), (3, 768, 1), (1, -1, 0)]:
            with self.subTest(mod=mod, mem=mem, util=util):
                raw = make_base_telemetry()
                set_card(raw, mod, mem, util)
                for m in (4, 5, 6, 7):
                    set_card(raw, m, 45000, 50)
                fp = pf.evaluate_fingerprint(raw, "4a", False, True, True, 900, allow_peer_external=True)
                self.assertEqual(get_check(fp, "target_4a_idle")["status"], "FAIL")
                self.assertFalse(fp["passed"])

    def test_readable_external_holder_on_target_module_fails_closed(self) -> None:
        # Even when hl-smi still shows 768 MiB / 0% (e.g. fd opened before HBM alloc)
        raw = make_base_telemetry()
        for m in (4, 5, 6, 7):
            set_card(raw, m, 45000, 50)
        raw["external_accel_holders"] = [
            {
                "pid": 9001,
                "comm": "python3",
                "modules": [2],
                "cpus_allowed_list": "0-63",
                "mems_allowed_list": "0",
            }
        ]
        fp = pf.evaluate_fingerprint(raw, "4a", False, True, True, 900, allow_peer_external=True)
        self.assertEqual(get_check(fp, "target_4a_external_holders")["status"], "FAIL")
        self.assertFalse(fp["passed"])

    def test_external_holder_straddling_target_and_peer_fails_closed(self) -> None:
        raw = make_base_telemetry()
        for m in (4, 5, 6, 7):
            set_card(raw, m, 45000, 50)
        raw["external_accel_holders"] = [
            {
                "pid": 9002,
                "comm": "rogue_job",
                "modules": [0, 4],
                "cpus_allowed_list": "0-127",
                "mems_allowed_list": "0-1",
            }
        ]
        fp = pf.evaluate_fingerprint(raw, "4a", False, True, True, 900, allow_peer_external=True)
        self.assertEqual(get_check(fp, "target_4a_external_holders")["status"], "FAIL")
        self.assertEqual(get_check(fp, "peer_4b_external_cpu_overlap")["status"], "WARN")
        self.assertFalse(fp["passed"])

    def test_peer_external_holder_cpu_overlap_warn_vs_clean_pass(self) -> None:
        # Cleanly isolated on Node 1 (64-127)
        raw_clean = make_base_telemetry()
        for m in (4, 5, 6, 7):
            set_card(raw_clean, m, 45000, 50)
        raw_clean["external_accel_holders"] = [
            {
                "pid": 7777,
                "comm": "ext_job",
                "modules": [4, 5, 6, 7],
                "cpus_allowed_list": "64-127",
                "mems_allowed_list": "1",
            }
        ]
        fp_clean = pf.evaluate_fingerprint(raw_clean, "4a", False, False, True, 900, allow_peer_external=True)
        self.assertEqual(get_check(fp_clean, "target_4a_external_holders")["status"], "PASS")
        self.assertEqual(get_check(fp_clean, "peer_4b_external_cpu_overlap")["status"], "PASS")
        self.assertTrue(fp_clean["passed"])

        # Overlapping into Node 0 CPUs (0-63), including 1-CPU boundary overlap (CPU 63) & capitalized key
        for cpus_key, cpus_val in [
            ("cpus_allowed_list", "0-127"),
            ("cpus_allowed_list", "63,64-127"),
            ("Cpus_allowed_list", "0-7,64-127"),
        ]:
            with self.subTest(cpus_key=cpus_key, cpus_val=cpus_val):
                raw_ov = make_base_telemetry()
                for m in (4, 5, 6, 7):
                    set_card(raw_ov, m, 45000, 50)
                raw_ov["external_accel_holders"] = [
                    {
                        "pid": 7778,
                        "comm": "ext_job",
                        "modules": [4, 5, 6, 7],
                        cpus_key: cpus_val,
                    }
                ]
                fp_ov = pf.evaluate_fingerprint(raw_ov, "4a", False, False, True, 900, allow_peer_external=True)
                self.assertEqual(get_check(fp_ov, "target_4a_external_holders")["status"], "PASS")
                self.assertEqual(get_check(fp_ov, "peer_4b_external_cpu_overlap")["status"], "WARN")
                self.assertTrue(fp_ov["passed"])

    def test_peer_external_holder_unknown_cpu_affinity_warns_not_passes(self) -> None:
        for bad_cpus in ("", "invalid", "63-0"):
            with self.subTest(cpus=bad_cpus):
                raw = make_base_telemetry()
                for m in (4, 5, 6, 7):
                    set_card(raw, m, 45000, 50)
                raw["external_accel_holders"] = [
                    {
                        "pid": 7779,
                        "comm": "ext_job",
                        "modules": [4, 5, 6, 7],
                        "cpus_allowed_list": bad_cpus,
                    }
                ]
                fp = pf.evaluate_fingerprint(raw, "4a", False, False, True, 900, allow_peer_external=True)
                self.assertEqual(get_check(fp, "peer_4b_external_cpu_overlap")["status"], "WARN")
                self.assertTrue(fp["passed"])

    def test_peer_external_holder_before_hbm_alloc_classified_external_active(self) -> None:
        # External process opened /dev/accel on Group-B before HBM exceeded 900 MiB
        raw = make_base_telemetry()
        raw["external_accel_holders"] = [
            {
                "pid": 7780,
                "comm": "ext_init",
                "modules": [4, 5, 6, 7],
                "cpus_allowed_list": "64-127",
                "mems_allowed_list": "1",
            }
        ]
        # --allow-peer-idle alone must NOT permit it
        fp_deny = pf.evaluate_fingerprint(raw, "4a", False, True, True, 900, allow_peer_external=False)
        self.assertEqual(fp_deny["peer_state"], "external_active")
        self.assertEqual(get_check(fp_deny, "peer_4b_isolation")["status"], "FAIL")
        self.assertFalse(fp_deny["passed"])

        # --allow-peer-external permits it & activates NUMA/shm guardrail
        fp_ok = pf.evaluate_fingerprint(raw, "4a", False, False, True, 900, allow_peer_external=True)
        self.assertEqual(fp_ok["peer_state"], "external_active")
        self.assertEqual(get_check(fp_ok, "peer_4b_isolation")["status"], "WARN")
        self.assertEqual(get_check(fp_ok, "numa_node0_shm_headroom")["status"], "PASS")
        self.assertTrue(fp_ok["passed"])

    def test_target_negative_card_telemetry_fails_even_with_allow_target_active(self) -> None:
        raw = make_base_telemetry()
        set_card(raw, 0, -1, 0)
        fp = pf.evaluate_fingerprint(raw, "4a", True, True, True, 900, allow_peer_external=True)
        self.assertEqual(get_check(fp, "target_4a_idle")["status"], "FAIL")
        self.assertFalse(fp["passed"])

    def test_unreadable_pids_does_not_falsely_fail(self) -> None:
        raw = make_base_telemetry()
        for m in (4, 5, 6, 7):
            set_card(raw, m, 45000, 50)
        raw["fd_scan_unreadable_pids"] = [1, 100, 200]
        fp = pf.evaluate_fingerprint(raw, "4a", False, False, True, 900, allow_peer_external=True)
        chk = get_check(fp, "target_4a_external_holders")
        self.assertEqual(chk["status"], "PASS")
        self.assertIn("fd_scan_unreadable_pids=3", chk["detail"])
        self.assertTrue(fp["passed"])


class TestNumaAndShmGuardrails(unittest.TestCase):
    def _eval_ext(
        self,
        node0_mb: Any = 65536,
        mem_avail_gib: Any = 200.0,
        shm_free_gib: Any = 50.0,
    ) -> dict[str, Any]:
        raw = make_base_telemetry()
        for m in (4, 5, 6, 7):
            set_card(raw, m, 45000, 60)
        if node0_mb is None:
            raw["numa"]["nodes"]["0"].pop("mem_free_mb", None)
        else:
            raw["numa"]["nodes"]["0"]["mem_free_mb"] = node0_mb
        if mem_avail_gib is None:
            raw["host_mem"]["ram_gib"].pop("MemAvailable", None)
        else:
            raw["host_mem"]["ram_gib"]["MemAvailable"] = mem_avail_gib
        if shm_free_gib is None:
            raw["host_mem"].pop("shm_free_gib", None)
        else:
            raw["host_mem"]["shm_free_gib"] = shm_free_gib
        return pf.evaluate_fingerprint(raw, "4a", False, False, True, 900, allow_peer_external=True)

    def test_exact_thresholds(self) -> None:
        cases = [
            # Exact PASS floor
            (32768, 64.0, 8.0, "PASS", True),
            # Node 0 WARN band [16384, 32768)
            (32767, 64.0, 8.0, "WARN", True),
            (16384, 64.0, 8.0, "WARN", True),
            # Node 0 FAIL (< 16384) including 0
            (16383, 64.0, 8.0, "FAIL", False),
            (0, 200.0, 50.0, "FAIL", False),
            # MemAvailable FAIL (< 64 GiB)
            (32768, 63.99, 8.0, "FAIL", False),
            (32768, 0.0, 8.0, "FAIL", False),
            # /dev/shm WARN band [2, 8)
            (32768, 64.0, 7.99, "WARN", True),
            (32768, 64.0, 2.0, "WARN", True),
            # /dev/shm FAIL (< 2 GiB)
            (32768, 64.0, 1.99, "FAIL", False),
            (32768, 64.0, 0.0, "FAIL", False),
            # Combined WARN + FAIL -> FAIL wins
            (20000, 64.0, 1.5, "FAIL", False),
            # Missing telemetry -> fail-closed
            (None, 200.0, 50.0, "FAIL", False),
            (65536, None, 50.0, "FAIL", False),
            (65536, 200.0, None, "FAIL", False),
            # NaN / Inf / bool telemetry -> fail-closed (never false-PASS!)
            (float("nan"), 200.0, 50.0, "FAIL", False),
            (65536, float("nan"), 50.0, "FAIL", False),
            (65536, 200.0, float("nan"), "FAIL", False),
            (float("inf"), 200.0, 50.0, "FAIL", False),
            (True, 200.0, 50.0, "FAIL", False),
        ]
        for n0, ma, shm, exp_st, exp_pass in cases:
            with self.subTest(node0_mb=n0, mem_avail_gib=ma, shm_free_gib=shm):
                fp = self._eval_ext(node0_mb=n0, mem_avail_gib=ma, shm_free_gib=shm)
                self.assertEqual(fp["peer_state"], "external_active")
                self.assertEqual(get_check(fp, "numa_node0_shm_headroom")["status"], exp_st)
                self.assertEqual(fp["passed"], exp_pass)

    def test_legacy_w1_fingerprint_backward_compat(self) -> None:
        w1_path = REPO_ROOT / "docs" / "phase4a_w1_env_fingerprint.json"
        if not w1_path.is_file():
            self.skipTest("docs/phase4a_w1_env_fingerprint.json not present")
        raw = json.loads(w1_path.read_text(encoding="utf-8"))["telemetry"]
        fp_ok = pf.evaluate_fingerprint(raw, "4a", False, True, True, 900, allow_peer_external=False)
        self.assertEqual(fp_ok["peer_state"], "stopped_idle")
        self.assertTrue(fp_ok["passed"])

        fp_deny = pf.evaluate_fingerprint(raw, "4a", False, False, True, 900, allow_peer_external=True)
        self.assertEqual(fp_deny["peer_state"], "stopped_idle")
        self.assertFalse(fp_deny["passed"])

    def test_symmetric_group_4b_external_peer_guardrails(self) -> None:
        raw = make_base_telemetry()
        for m in (0, 1, 2, 3):
            set_card(raw, m, 45000, 60)
        raw["external_accel_holders"] = [
            {"pid": 5555, "comm": "ext_a", "modules": [0, 1], "cpus_allowed_list": "0-64"}
        ]
        raw["numa"]["nodes"]["1"]["mem_free_mb"] = 20000  # WARN band for node 1
        fp = pf.evaluate_fingerprint(raw, "4b", False, False, True, 900, allow_peer_external=True)
        self.assertEqual(fp["peer_state"], "external_active")
        self.assertEqual(get_check(fp, "peer_4a_external_cpu_overlap")["status"], "WARN")
        self.assertEqual(get_check(fp, "numa_node1_shm_headroom")["status"], "WARN")
        self.assertTrue(fp["passed"])


class TestRemoteCollectorAccelHolderScan(unittest.TestCase):
    def test_collect_accel_holders_bdf_mapping_and_errors(self) -> None:
        collect_fn = load_collect_accel_holders_fn()

        bdf_to_mod = {
            "0000:01:00.0": 6,  # accel0 -> mod 6 (Group-B)
            "0000:05:00.0": 2,  # accel3 -> mod 2 (Group-A)
            "0000:0A:00.0": 0,  # accel6 -> mod 0 (Group-A, uppercase hex BDF test)
        }
        sys_links = {
            "/fake/sys/accel0/device": "/sys/devices/pci0000:00/0000:01:00.0",
            "/fake/sys/accel3/device": "/sys/devices/pci0000:00/0000:05:00.0",
            "/fake/sys/accel6/device": "/sys/devices/pci0000:00/0000:0a:00.0",
            "/fake/sys/accel_controlD0/device": "/sys/devices/virtual/accel/accel_controlD0",
        }

        # Synthetic /proc entries:
        #   2    : kernel thread (empty cmdline) -> skipped
        #   100  : root container process -> listdir(fd) PermissionError -> unreadable_pids
        #   101  : vanished process -> listdir(fd) FileNotFoundError -> unreadable_pids
        #   200  : g2m_server (in g2m_pid_set) holding accel6 -> excluded from external_holders
        #   300  : monitor holding accel_controlD6 + /tmp/dev/accel/accel6 -> NOT a holder
        #   400  : external worker holding accel0 (mod 6) + one vanished fd -> holder + unreadable
        #   500  : external rogue holding accel3 (mod 2) & accel6 (mod 0) -> holder [0, 2]
        #   999  : self_pid -> excluded
        proc_pids = ["2", "100", "101", "200", "300", "400", "500", "999", "self"]
        cmdlines = {
            "2": b"",
            "100": b"python3\x00ext_job.py\x00",
            "101": b"python3\x00transient.py\x00",
            "200": b"/opt/g2m/build/g2m_server\x00--modules\x000,1,2,3\x00",
            "300": b"hl-smi\x00-l\x00",
            "400": b"python3\x00ext_worker.py\x00",
            "500": b"python3\x00rogue_4a.py\x00",
            "999": b"python3\x00collector\x00",
        }
        comms = {"400": "ext_worker", "500": "rogue_4a"}
        statuses = {
            "400": "Name:\text_worker\nCpus_allowed_list:\t64-127\nMems_allowed_list:\t1\n",
            "500": "Name:\trogue_4a\nCpus_allowed_list:\t0-63\nMems_allowed_list:\t0\n",
        }
        fd_map: dict[str, Any] = {
            "100": PermissionError("EACCES"),
            "101": FileNotFoundError("ESRCH"),
            "200": {"3": "/dev/accel/accel6"},
            "300": {"3": "/dev/accel/accel_controlD6", "4": "/tmp/dev/accel/accel6"},
            "400": {"3": "/dev/accel/accel0", "4": FileNotFoundError("closed"), "5": "/dev/null"},
            "500": {"3": "/dev/accel/accel3", "4": "/dev/accel/accel6 (deleted)"},
        }

        def norm_path(p: str) -> str:
            return p.replace("\\", "/")

        def fake_glob(pattern: str):
            self.assertIn("accel*", norm_path(pattern))
            return list(sys_links.keys())

        def fake_realpath(path: str) -> str:
            return sys_links[norm_path(path)]

        def fake_listdir(path: str):
            np = norm_path(path)
            if np == "/fake/proc":
                return proc_pids
            m = re.fullmatch(r"/fake/proc/(\d+)/fd", np)
            if m:
                entry = fd_map[m.group(1)]
                if isinstance(entry, Exception):
                    raise entry
                return list(entry.keys())
            raise FileNotFoundError(path)

        def fake_readlink(path: str) -> str:
            np = norm_path(path)
            m = re.fullmatch(r"/fake/proc/(\d+)/fd/(\d+)", np)
            assert m is not None
            val = fd_map[m.group(1)][m.group(2)]
            if isinstance(val, Exception):
                raise val
            return val

        real_open = open

        def fake_open(path, mode="r", *args, **kwargs):
            np = norm_path(str(path))
            m = re.fullmatch(r"/fake/proc/(\d+)/(cmdline|comm|status)", np)
            if m:
                pid_s, field = m.group(1), m.group(2)
                if field == "cmdline":
                    return io.BytesIO(cmdlines[pid_s])
                if field == "comm":
                    return io.StringIO(comms.get(pid_s, ""))
                if field == "status":
                    return io.StringIO(statuses.get(pid_s, ""))
            return real_open(path, mode, *args, **kwargs)

        with (
            mock.patch.object(glob, "glob", side_effect=fake_glob),
            mock.patch.object(os.path, "realpath", side_effect=fake_realpath),
            mock.patch.object(os, "listdir", side_effect=fake_listdir),
            mock.patch.object(os, "readlink", side_effect=fake_readlink),
            mock.patch("builtins.open", side_effect=fake_open),
        ):
            accel_to_mod, holders, unreadable = collect_fn(
                bdf_to_mod,
                g2m_pid_set={200},
                sys_accel_dir="/fake/sys",
                proc_dir="/fake/proc",
                self_pid=999,
            )

        self.assertEqual(accel_to_mod, {"accel0": 6, "accel3": 2, "accel6": 0})
        self.assertEqual(unreadable, [100, 101, 400])
        self.assertEqual([h["pid"] for h in holders], [400, 500])

        h400, h500 = holders
        self.assertEqual(h400["comm"], "ext_worker")
        self.assertEqual(h400["modules"], [6])
        self.assertEqual(h400["accel_devices"], ["accel0"])
        self.assertEqual(h400["cpus_allowed_list"], "64-127")
        self.assertEqual(h400["mems_allowed_list"], "1")

        self.assertEqual(h500["comm"], "rogue_4a")
        self.assertEqual(h500["modules"], [0, 2])
        self.assertEqual(h500["accel_devices"], ["accel3", "accel6"])
        self.assertEqual(h500["cpus_allowed_list"], "0-63")

    def test_collect_g2m_processes_ignores_wrapper_shells_and_preserves_long_cmdline(self) -> None:
        helpers = load_collector_helpers()
        collect_g2m = helpers["collect_g2m_processes"]
        collect_ext = helpers["collect_accel_holders"]

        bdf_to_mod = {
            "0000:01:00.0": 6,  # accel0 -> mod 6 (4b)
            "0000:07:00.0": 0,  # accel6 -> mod 0 (4a)
        }
        sys_links = {
            "/fake/sys/accel0/device": "/sys/devices/pci0000:00/0000:01:00.0",
            "/fake/sys/accel6/device": "/sys/devices/pci0000:00/0000:07:00.0",
        }
        long_srv_cmd = (
            b"/opt/gaudirun-server/build/g2m_server\x00"
            b"--weights\x00/dev/shm/g2m/dsv41_ep8\x00"
            b"--ckpt\x00/mnt/dsv41/DeepSeek-V4.1-Flash\x00"
            b"--engram-meta\x00/dev/shm/g2m/engram_meta.bin\x00"
            b"--mme-desc\x00/opt/gaudirun-server/mme_descs\x00"
            b"--scal-cfg\x00/opt/gaudirun-server/tools/scal-g2m.json\x00"
            b"--host\x000.0.0.0\x00--port\x008082\x00"
        )
        # PIDs:
        #  10: bash tools/launch_g2m_4a.sh exec -- ./build/g2m_dsv41_test --modules 0,1,2,3 -> wrapper, NOT g2m!
        #  11: flock -x /tmp/g2m_gaudi4_a.lock numactl ... ./build/g2m_dsv41_test --modules 0,1,2,3 -> wrapper, NOT g2m!
        #  12: python3 benchmark_vs_g2m_server.py holding /dev/accel/accel6 -> EXTERNAL holder (NOT g2m!)
        #  20: real g2m_server with >240-char cmdline and --port 8082 at the tail -> g2m_proc!
        #  21: real g2m_dsv41_test with no flags/env holding /dev/accel/accel0 -> g2m_proc with held_modules=[6]!
        proc_pids = ["10", "11", "12", "20", "21"]
        cmdlines = {
            "10": b"bash\x00tools/launch_g2m_4a.sh\x00exec\x00--\x00./build/g2m_dsv41_test\x00--modules\x000,1,2,3\x00",
            "11": b"flock\x00-x\x00/tmp/g2m_gaudi4_a.lock\x00numactl\x00./build/g2m_dsv41_test\x00--modules\x000,1,2,3\x00",
            "12": b"python3\x00benchmark_vs_g2m_server.py\x00",
            "20": long_srv_cmd,
            "21": b"/opt/gaudirun-server/build/g2m_dsv41_test\x00--smoke\x00",
        }
        comms = {
            "10": "bash",
            "11": "flock",
            "12": "python3",
            "20": "g2m_server",
            "21": "g2m_dsv41_test",
        }
        statuses = {
            "10": "PPid:\t1\nCpus_allowed_list:\t0-127\nMems_allowed_list:\t0-1\n",
            "11": "PPid:\t10\nCpus_allowed_list:\t0-127\nMems_allowed_list:\t0-1\n",
            "12": "PPid:\t1\nCpus_allowed_list:\t0-63\nMems_allowed_list:\t0\n",
            "20": "PPid:\t1\nCpus_allowed_list:\t64-127\nMems_allowed_list:\t1\n",
            "21": "PPid:\t1\nCpus_allowed_list:\t64-127\nMems_allowed_list:\t1\n",
        }
        fd_map: dict[str, Any] = {
            "10": {},
            "11": {},
            "12": {"3": "/dev/accel/accel6"},
            "20": PermissionError("EACCES"),
            "21": {"3": "/dev/accel/accel0"},
        }

        def norm_path(p: str) -> str:
            return p.replace("\\", "/")

        def fake_glob(pattern: str):
            return list(sys_links.keys())

        def fake_realpath(path: str) -> str:
            return sys_links[norm_path(path)]

        def fake_listdir(path: str):
            np = norm_path(path)
            if np == "/fake/proc":
                return proc_pids
            m = re.fullmatch(r"/fake/proc/(\d+)/fd", np)
            if m:
                entry = fd_map[m.group(1)]
                if isinstance(entry, Exception):
                    raise entry
                return list(entry.keys())
            raise FileNotFoundError(path)

        def fake_readlink(path: str) -> str:
            np = norm_path(path)
            m = re.fullmatch(r"/fake/proc/(\d+)/fd/(\d+)", np)
            assert m is not None
            return fd_map[m.group(1)][m.group(2)]

        real_open = open

        def fake_open(path, mode="r", *args, **kwargs):
            np = norm_path(str(path))
            m = re.fullmatch(r"/fake/proc/(\d+)/(cmdline|comm|status|environ)", np)
            if m:
                pid_s, field = m.group(1), m.group(2)
                if field == "cmdline":
                    return io.BytesIO(cmdlines[pid_s])
                if field == "comm":
                    return io.StringIO(comms.get(pid_s, ""))
                if field == "status":
                    return io.StringIO(statuses.get(pid_s, ""))
                if field == "environ":
                    return io.StringIO("")
            if np.endswith("/dev"):
                raise FileNotFoundError(path)
            return real_open(path, mode, *args, **kwargs)

        with (
            mock.patch.object(glob, "glob", side_effect=fake_glob),
            mock.patch.object(os.path, "realpath", side_effect=fake_realpath),
            mock.patch.object(os, "listdir", side_effect=fake_listdir),
            mock.patch.object(os, "readlink", side_effect=fake_readlink),
            mock.patch("builtins.open", side_effect=fake_open),
        ):
            accel_to_mod, rdev_to_accel = helpers["build_accel_maps"](bdf_to_mod, sys_accel_dir="/fake/sys")
            g2m_procs = collect_g2m(accel_to_mod, rdev_to_accel, proc_dir="/fake/proc", self_pid=999)
            _, ext_holders, _ = collect_ext(
                bdf_to_mod,
                g2m_pid_set={p["pid"] for p in g2m_procs},
                sys_accel_dir="/fake/sys",
                proc_dir="/fake/proc",
                self_pid=999,
            )

        # Wrappers (10, 11) and python script (12) MUST NOT be classified as g2m_procs
        self.assertEqual([p["pid"] for p in g2m_procs], [20, 21])
        p20, p21 = g2m_procs
        self.assertGreater(len(p20["cmdline"]), 240)
        self.assertIn("--port 8082", p20["cmdline"])
        self.assertTrue(pf._proc_matches_group(p20, [4, 5, 6, 7], 8082))
        self.assertEqual(p21["held_modules"], [6])
        self.assertTrue(pf._proc_matches_group(p21, [4, 5, 6, 7], 8082))

        # python3 script mentioning g2m_server in argv MUST be caught as an external holder on mod 0!
        self.assertEqual([h["pid"] for h in ext_holders], [12])
        self.assertEqual(ext_holders[0]["modules"], [0])

    def test_collect_accel_holders_rdev_fallback_for_renamed_container_dev(self) -> None:
        helpers = load_collector_helpers()
        collect_ext = helpers["collect_accel_holders"]
        bdf_to_mod = {"0000:01:00.0": 6}
        sys_links = {"/fake/sys/accel0/device": "/sys/devices/pci0000:00/0000:01:00.0"}

        class FakeStat:
            def __init__(self, mode: int, rdev: int):
                self.st_mode = mode
                self.st_rdev = rdev

        fd_targets = {"3": "/dev/hl0", "4": "/dev/accel/accel_controlD0"}
        fd_stats = {
            "/fake/proc/600/fd/3": FakeStat(stat.S_IFCHR | 0o666, (261 << 16) | 0),
            "/fake/proc/600/fd/4": FakeStat(stat.S_IFCHR | 0o666, (238 << 16) | 0),
        }

        def norm_path(p: str) -> str:
            return p.replace("\\", "/")

        real_open = open

        def fake_open(path, mode="r", *args, **kwargs):
            np = norm_path(str(path))
            if np == "/fake/sys/accel0/dev":
                return io.StringIO("261:0\n")
            if np == "/fake/proc/600/cmdline":
                return io.BytesIO(b"python3\x00container_job.py\x00")
            if np == "/fake/proc/600/comm":
                return io.StringIO("container_job\n")
            if np == "/fake/proc/600/status":
                return io.StringIO("Cpus_allowed_list:\t64-127\nMems_allowed_list:\t1\n")
            return real_open(path, mode, *args, **kwargs)

        with (
            mock.patch.object(glob, "glob", return_value=list(sys_links.keys())),
            mock.patch.object(os.path, "realpath", side_effect=lambda p: sys_links[norm_path(p)]),
            mock.patch.object(
                os,
                "listdir",
                side_effect=lambda p: ["600"] if norm_path(p) == "/fake/proc" else list(fd_targets.keys()),
            ),
            mock.patch.object(os, "readlink", side_effect=lambda p: fd_targets[os.path.basename(p)]),
            mock.patch.object(os, "stat", side_effect=lambda p: fd_stats[norm_path(p)]),
            mock.patch.object(os, "major", create=True, side_effect=lambda r: (r >> 16) & 0xFFFF),
            mock.patch.object(os, "minor", create=True, side_effect=lambda r: r & 0xFFFF),
            mock.patch("builtins.open", side_effect=fake_open),
        ):
            _, holders, _ = collect_ext(
                bdf_to_mod, g2m_pid_set=set(), sys_accel_dir="/fake/sys", proc_dir="/fake/proc", self_pid=999
            )

        self.assertEqual(len(holders), 1)
        self.assertEqual(holders[0]["pid"], 600)
        self.assertEqual(holders[0]["modules"], [6])
        self.assertEqual(holders[0]["accel_devices"], ["accel0"])


class TestLaunchScriptArgStripping(unittest.TestCase):
    def setUp(self) -> None:
        self.bash = find_bash_executable()
        if not self.bash:
            self.skipTest("bash executable not found")
        self.launch_sh = TOOLS_DIR / "launch_g2m_4a.sh"

    def _run_launch_mocked(
        self,
        cli_args: list[str],
        *,
        preflight_rc: int = 0,
        extra_env: dict[str, str] | None = None,
    ) -> tuple[int, str, str, dict[str, Any]]:
        """Run the REAL tools/launch_g2m_4a.sh with mocked python3/setsid/numactl/flock/g2m_server."""
        with tempfile.TemporaryDirectory() as td:
            td_path = pathlib.Path(td)
            mock_bin = td_path / "bin"
            mock_root = td_path / "root"
            mock_build = mock_root / "build"
            mock_bin.mkdir()
            mock_build.mkdir(parents=True)
            log_dir = td_path / "logs"
            log_dir.mkdir()

            def write_lf(path: pathlib.Path, text: str) -> None:
                path.write_bytes(text.replace("\r\n", "\n").encode("utf-8"))
                os.chmod(path, 0o755)

            write_lf(
                mock_bin / "python3",
                f"""#!/usr/bin/env bash
printf '%s\\n' "$@" > "{log_dir.as_posix()}/preflight_args.txt"
exit {preflight_rc}
""",
            )
            write_lf(
                mock_bin / "setsid",
                """#!/usr/bin/env bash
exec "$@"
""",
            )
            write_lf(
                mock_bin / "numactl",
                f"""#!/usr/bin/env bash
printf '%s\\n' "$1" "$2" > "{log_dir.as_posix()}/numactl_flags.txt"
printf '%s\\n' "${{HABANA_VISIBLE_MODULES:-}}" > "{log_dir.as_posix()}/habana_env.txt"
shift 2
exec "$@"
""",
            )
            write_lf(
                mock_bin / "flock",
                f"""#!/usr/bin/env bash
printf '%s\\n' "$1" "$2" > "{log_dir.as_posix()}/flock_flags.txt"
shift 2
exec "$@"
""",
            )
            write_lf(
                mock_build / "g2m_server",
                f"""#!/usr/bin/env bash
printf '%s\\n' "$@" > "{log_dir.as_posix()}/server_args.txt"
exit 0
""",
            )
            write_lf(
                mock_bin / "mock_exec_cmd",
                f"""#!/usr/bin/env bash
printf '%s\\n' "$@" > "{log_dir.as_posix()}/exec_cmd_args.txt"
exit 0
""",
            )

            # Use posix path conversion for Git Bash compatibility on Windows
            def to_bash_path(p: pathlib.Path) -> str:
                s = p.as_posix()
                if len(s) >= 2 and s[1] == ":":
                    return f"/{s[0].lower()}{s[2:]}"
                return s

            env = os.environ.copy()
            env["PATH"] = f"{to_bash_path(mock_bin)}:/usr/bin:/bin"
            env["G2M_4A_ROOT"] = to_bash_path(mock_root)
            env["G2M_4A_PIDFILE"] = to_bash_path(td_path / "server.pid")
            env["G2M_4A_LOGFILE"] = to_bash_path(td_path / "server.log")
            env["G2M_4A_FINGERPRINT"] = to_bash_path(td_path / "fp.json")
            env.pop("G2M_PREFLIGHT_FLAGS", None)
            if extra_env:
                env.update(extra_env)

            # For `start`, g2m_server runs in background; wait briefly inside bash after launch
            script_posix = to_bash_path(self.launch_sh)
            # Pass CLI args safely via positional args to bash -c
            wrapper_cmd = (
                'bash "$1" "${@:2}"; rc=$?; '
                'if [ -f "$G2M_4A_PIDFILE" ]; then '
                '  p=$(cat "$G2M_4A_PIDFILE" 2>/dev/null || true); '
                '  if [ -n "$p" ]; then wait "$p" 2>/dev/null || true; fi; '
                'fi; '
                'sleep 0.15; exit "$rc"'
            )
            p = subprocess.run(
                [self.bash, "-c", wrapper_cmd, "test_wrapper", script_posix, *cli_args],
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
            )

            def read_lines(fname: str) -> list[str] | None:
                f = log_dir / fname
                if not f.is_file():
                    return None
                txt = f.read_text(encoding="utf-8")
                return txt.splitlines()

            captured = {
                "preflight_args": read_lines("preflight_args.txt"),
                "server_args": read_lines("server_args.txt"),
                "exec_cmd_args": read_lines("exec_cmd_args.txt"),
                "numactl_flags": read_lines("numactl_flags.txt"),
                "flock_flags": read_lines("flock_flags.txt"),
                "habana_env": read_lines("habana_env.txt"),
            }
            return p.returncode, p.stdout, p.stderr, captured

    def test_bash_syntax_check(self) -> None:
        raw_bytes = self.launch_sh.read_bytes()
        self.assertEqual(raw_bytes.count(b"\r\n"), 0, "launch_g2m_4a.sh must use pure LF line endings")
        p = subprocess.run([self.bash, "-n", str(self.launch_sh)], capture_output=True, text=True, timeout=10)
        self.assertEqual(p.returncode, 0, f"bash -n failed: {p.stderr}")

    def test_start_default_without_external_flag(self) -> None:
        rc, _, err, cap = self._run_launch_mocked(["start", "--", "--max-slots", "16"])
        self.assertEqual(rc, 0, err)
        self.assertIn("--allow-peer-idle", cap["preflight_args"])
        self.assertNotIn("--allow-peer-external", cap["preflight_args"])
        self.assertNotIn("--allow-peer-external", cap["server_args"])
        self.assertEqual(cap["server_args"][-2:], ["--max-slots", "16"])
        self.assertEqual(cap["numactl_flags"], ["--cpunodebind=0", "--membind=0"])
        self.assertEqual(cap["habana_env"], ["0,1,2,3"])

    def test_start_allow_peer_external_before_cmd_never_leaks(self) -> None:
        rc, _, err, cap = self._run_launch_mocked(
            ["--allow-peer-external", "start", "--", "--max-slots", "16", "--tag", "hello world"]
        )
        self.assertEqual(rc, 0, err)
        self.assertIn("--allow-peer-idle", cap["preflight_args"])
        self.assertEqual(cap["preflight_args"].count("--allow-peer-external"), 1)
        self.assertNotIn("--allow-peer-external", cap["server_args"])
        self.assertEqual(cap["server_args"][-4:], ["--max-slots", "16", "--tag", "hello world"])
        self.assertEqual(cap["habana_env"], ["0,1,2,3"])

    def test_start_allow_peer_external_after_start_before_dashdash_never_leaks(self) -> None:
        for argv, exp_tail in [
            (["start", "--allow-peer-external", "--", "--max-slots", "16"], ["--max-slots", "16"]),
            (["start", "--allow-peer-external"], ["--port", "8081"]),
            (["start", "--allow-peer-external", "--max-slots", "16"], ["--max-slots", "16"]),
            (
                ["--allow-peer-external", "start", "--allow-peer-external", "--", "--max-slots", "16"],
                ["--max-slots", "16"],
            ),
        ]:
            with self.subTest(argv=argv):
                rc, _, err, cap = self._run_launch_mocked(argv)
                self.assertEqual(rc, 0, err)
                self.assertIn("--allow-peer-idle", cap["preflight_args"])
                self.assertEqual(cap["preflight_args"].count("--allow-peer-external"), 1)
                self.assertNotIn("--allow-peer-external", cap["server_args"])
                self.assertEqual(cap["server_args"][-len(exp_tail):], exp_tail)
                self.assertIn("0,1,2,3", cap["server_args"])
                self.assertNotIn("4,5,6,7", " ".join(cap["server_args"]))

    def test_start_rejects_external_flag_after_dashdash_or_server_args(self) -> None:
        for argv in [
            ["start", "--", "--allow-peer-external"],
            ["start", "--max-slots", "16", "--allow-peer-external"],
            ["start", "--", "--max-slots", "16", "--allow-peer-external"],
        ]:
            with self.subTest(argv=argv):
                rc, _, err, cap = self._run_launch_mocked(argv)
                self.assertEqual(rc, 2)
                self.assertIn("never forwarded to g2m_server", err)
                self.assertIsNone(cap["preflight_args"])
                self.assertIsNone(cap["server_args"])

    def test_exec_allow_peer_external_positions_and_isolation(self) -> None:
        for argv in [
            ["--allow-peer-external", "exec", "--", "mock_exec_cmd", "--arg1", "val1"],
            ["exec", "--allow-peer-external", "--", "mock_exec_cmd", "--arg1", "val1"],
            ["exec", "--allow-peer-external", "mock_exec_cmd", "--arg1", "val1"],
        ]:
            with self.subTest(argv=argv):
                rc, _, err, cap = self._run_launch_mocked(argv)
                self.assertEqual(rc, 0, err)
                self.assertIn("--allow-peer-idle", cap["preflight_args"])
                self.assertEqual(cap["preflight_args"].count("--allow-peer-external"), 1)
                self.assertEqual(cap["exec_cmd_args"], ["--arg1", "val1"])
                self.assertEqual(cap["flock_flags"], ["-x", "/tmp/g2m_gaudi4_a.lock"])
                self.assertEqual(cap["numactl_flags"], ["--cpunodebind=0", "--membind=0"])
                self.assertEqual(cap["habana_env"], ["0,1,2,3"])

        # After `--` in `exec`, `--allow-peer-external` belongs strictly to the child command
        rc, _, err, cap = self._run_launch_mocked(
            ["exec", "--", "mock_exec_cmd", "--allow-peer-external"]
        )
        self.assertEqual(rc, 0, err)
        self.assertIn("--allow-peer-idle", cap["preflight_args"])
        self.assertNotIn("--allow-peer-external", cap["preflight_args"])
        self.assertEqual(cap["exec_cmd_args"], ["--allow-peer-external"])

    def test_preflight_failure_aborts_before_launch(self) -> None:
        for argv in [
            ["--allow-peer-external", "start"],
            ["--allow-peer-external", "exec", "--", "mock_exec_cmd", "hi"],
        ]:
            with self.subTest(argv=argv):
                rc, _, _, cap = self._run_launch_mocked(argv, preflight_rc=1)
                self.assertEqual(rc, 1)
                self.assertIsNotNone(cap["preflight_args"])
                self.assertIsNone(cap["server_args"])
                self.assertIsNone(cap["exec_cmd_args"])

    def test_env_preflight_flags_empty_tabs_and_no_globbing(self) -> None:
        # Empty G2M_PREFLIGHT_FLAGS="" must NOT silently re-inject --allow-peer-idle
        rc, _, err, cap = self._run_launch_mocked(
            ["--allow-peer-external", "start"],
            extra_env={"G2M_PREFLIGHT_FLAGS": ""},
        )
        self.assertEqual(rc, 0, err)
        self.assertNotIn("--allow-peer-idle", cap["preflight_args"])
        self.assertEqual(cap["preflight_args"].count("--allow-peer-external"), 1)
        self.assertNotIn("--allow-peer-external", cap["server_args"])

        # Tab-separated G2M_PREFLIGHT_FLAGS must still deduplicate --allow-peer-external cleanly
        rc2, _, err2, cap2 = self._run_launch_mocked(
            ["start", "--allow-peer-external"],
            extra_env={"G2M_PREFLIGHT_FLAGS": "--allow-peer-idle\t--allow-peer-external"},
        )
        self.assertEqual(rc2, 0, err2)
        self.assertIn("--allow-peer-idle", cap2["preflight_args"])
        self.assertEqual(cap2["preflight_args"].count("--allow-peer-external"), 1)

        # Wildcards in G2M_PREFLIGHT_FLAGS must NOT glob-expand into files in CWD
        rc3, _, err3, cap3 = self._run_launch_mocked(
            ["start"],
            extra_env={"G2M_PREFLIGHT_FLAGS": "--allow-peer-idle --ssh-host *"},
        )
        self.assertEqual(rc3, 0, err3)
        self.assertIn("*", cap3["preflight_args"])
        self.assertNotIn("tools", cap3["preflight_args"])

        # Missing command after --allow-peer-external must exit 2
        rc4, _, _, cap4 = self._run_launch_mocked(["--allow-peer-external"])
        self.assertEqual(rc4, 2)
        self.assertIsNone(cap4["preflight_args"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
