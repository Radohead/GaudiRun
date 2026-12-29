#!/usr/bin/env python3
"""Pre-flight Host/Hardware Environment Health Gate.

Read-only fail-closed verifier for an 8x Intel Gaudi2 HL-225 dual-socket NUMA host:
  1) Target group hl-smi idle check (4a = Modules 0..3 -> ~768 MiB, 0% util unless --allow-target-active);
  2) NUMA topology & binding audit (4a: CPUs 0-63 / node 0; 4b: CPUs 64-127 / node 1; numactl present;
     running target process Cpus_allowed_list containment check; read-only peer Cpus_allowed_list check);
  3) CPU scaling_governor & per-core MHz stability check;
  4) RoCE / RDMA link & habanalabs nic_auto_neg_mask audit (explicitly annotating Port-9 deviation);
  5) Peer production group isolation check (for target 4a: read-only /health & Modules 4..7 check on 4b:8082;
     4-state gate: healthy / stopped_idle / external_active / unhealthy_degraded;
     read-only /sys/class/accel + /proc/<pid>/fd external device holder audit;
     NUMA node 0 & /dev/shm headroom guardrails when peer is external_active;
     NEVER touches, starts, or restarts 4b);
  6) /dev/shm/g2m weight & oracle availability and host RAM headroom snapshot.

Outputs `env_fingerprint.json` (even on FAIL) and exits 0 only if all required checks pass.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import pathlib
import re
import shutil
import subprocess
import sys
import urllib.request
from typing import Any

GROUP_SPEC: dict[str, dict[str, Any]] = {
    "4a": {
        "modules": [0, 1, 2, 3],
        "numa_node": 0,
        "cpu_range": (0, 63),
        "cpu_list_str": "0-63",
        "port": 8081,
        "peer": "4b",
    },
    "4b": {
        "modules": [4, 5, 6, 7],
        "numa_node": 1,
        "cpu_range": (64, 127),
        "cpu_list_str": "64-127",
        "port": 8082,
        "peer": "4a",
    },
}

REMOTE_COLLECTOR_PY = r"""
import datetime as dt
import glob
import json
import os
import re
import shutil
import socket
import stat
import subprocess
import sys
import urllib.request

def run_cmd(cmd, timeout=15):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout, p.stderr
    except Exception as e:
        return -1, "", str(e)

def read_text(path):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read().strip()
    except Exception:
        return None

out = {}
out["timestamp_utc"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
out["hostname"] = socket.gethostname()
rc, uname_s, _ = run_cmd(["uname", "-r"])
out["kernel"] = uname_s.strip() if rc == 0 else ""

up_raw = read_text("/proc/uptime")
if up_raw:
    up_s = float(up_raw.split()[0])
    out["uptime_s"] = round(up_s, 1)
    boot_t = dt.datetime.now(dt.timezone.utc) - dt.timedelta(seconds=up_s)
    out["boot_time_utc"] = boot_t.strftime("%Y-%m-%dT%H:%M:%SZ")
else:
    out["uptime_s"] = None
    out["boot_time_utc"] = None

# 1. hl-smi
cards = []
rc, csv_out, csv_err = run_cmd([
    "hl-smi",
    "-Q", "index,module_id,bus_id,memory.used,memory.total,utilization.aip,clocks.current.soc,temperature.aip",
    "-f", "csv",
])
out["hl_smi_rc"] = rc
out["hl_smi_err"] = csv_err.strip()
if rc == 0:
    lines = [ln.strip() for ln in csv_out.splitlines() if ln.strip()]
    for ln in lines[1:]:
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) < 8:
            continue
        def parse_num(s):
            m = re.search(r"-?\d+(?:\.\d+)?", s)
            return float(m.group(0)) if m else None
        cards.append({
            "index": int(parse_num(parts[0])) if parse_num(parts[0]) is not None else -1,
            "module_id": int(parse_num(parts[1])) if parse_num(parts[1]) is not None else -1,
            "bus_id": parts[2],
            "memory_used_mib": int(parse_num(parts[3])) if parse_num(parts[3]) is not None else -1,
            "memory_total_mib": int(parse_num(parts[4])) if parse_num(parts[4]) is not None else -1,
            "utilization_aip_pct": int(parse_num(parts[5])) if parse_num(parts[5]) is not None else -1,
            "clocks_current_soc_mhz": int(parse_num(parts[6])) if parse_num(parts[6]) is not None else -1,
            "temperature_aip_c": int(parse_num(parts[7])) if parse_num(parts[7]) is not None else -1,
        })
out["cards"] = cards
bdf_to_mod = {c["bus_id"]: c["module_id"] for c in cards}

# 2. NUMA topology & running g2m processes (read-only)
rc_n, numa_out, _ = run_cmd(["numactl", "--hardware"])
numa_nodes = {}
if rc_n == 0:
    for ln in numa_out.splitlines():
        m = re.match(r"node\s+(\d+)\s+cpus:\s*(.*)", ln.strip())
        if m:
            nid = int(m.group(1))
            cpus = [int(x) for x in m.group(2).split() if x.isdigit()]
            numa_nodes.setdefault(str(nid), {})["cpu_count"] = len(cpus)
            numa_nodes[str(nid)]["cpu_min"] = min(cpus) if cpus else None
            numa_nodes[str(nid)]["cpu_max"] = max(cpus) if cpus else None
        m2 = re.match(r"node\s+(\d+)\s+(size|free):\s*(\d+)\s*MB", ln.strip())
        if m2:
            nid = int(m2.group(1))
            numa_nodes.setdefault(str(nid), {})[f"mem_{m2.group(2)}_mb"] = int(m2.group(3))

# 2a. Read-only /sys/class/accel -> module_id mapping & fd scanner helpers
G2M_BIN_NAMES = ("g2m_server", "g2m_dsv41_test", "g2m_mistral5_test")
SKIP_STAT_DEV_PREFIXES = (
    "/dev/null",
    "/dev/zero",
    "/dev/pts/",
    "/dev/tty",
    "/dev/urandom",
    "/dev/random",
)

def build_accel_maps(bdf_to_mod_map, sys_accel_dir="/sys/class/accel"):
    bdf_to_mod_norm = {}
    for k, v in bdf_to_mod_map.items():
        if v is None or isinstance(v, bool):
            continue
        try:
            iv = int(v)
        except (TypeError, ValueError):
            continue
        if iv >= 0:
            bdf_to_mod_norm[str(k).strip().lower()] = iv

    accel_to_mod = {}
    rdev_to_accel = {}
    for dev_link in sorted(glob.glob(os.path.join(sys_accel_dir, "accel*", "device"))):
        accel_dir = os.path.dirname(dev_link)
        accel_name = os.path.basename(accel_dir)
        if not re.fullmatch(r"accel\d+", accel_name):
            continue
        try:
            bdf = os.path.basename(os.path.realpath(dev_link))
        except OSError:
            continue
        mod_id = bdf_to_mod_norm.get(bdf.strip().lower())
        if mod_id is not None and mod_id >= 0:
            accel_to_mod[accel_name] = mod_id
            dev_nums = read_text(os.path.join(accel_dir, "dev"))
            if dev_nums and ":" in dev_nums:
                maj_s, min_s = dev_nums.split(":", 1)
                if maj_s.strip().isdigit() and min_s.strip().isdigit():
                    rdev_to_accel[(int(maj_s), int(min_s))] = accel_name
    return accel_to_mod, rdev_to_accel

def scan_pid_accel_fds(pid_path, accel_to_mod, rdev_to_accel):
    fd_dir = os.path.join(pid_path, "fd")
    try:
        fd_names = os.listdir(fd_dir)
    except (PermissionError, FileNotFoundError, ProcessLookupError, OSError):
        return set(), set(), True

    held_mods = set()
    held_accels = set()
    had_err = False
    can_rdev = bool(rdev_to_accel) and hasattr(os, "major") and hasattr(os, "minor")
    for fd_name in fd_names:
        fd_path = os.path.join(fd_dir, fd_name)
        try:
            target = os.readlink(fd_path)
        except (PermissionError, FileNotFoundError, ProcessLookupError, OSError):
            had_err = True
            continue
        aname = None
        m_acc = re.match(r"^/dev/accel/(accel\d+)(?:\s|$)", target)
        if m_acc:
            aname = m_acc.group(1)
        elif can_rdev and target.startswith("/dev/") and not target.startswith(SKIP_STAT_DEV_PREFIXES):
            try:
                st = os.stat(fd_path)
                if stat.S_ISCHR(st.st_mode):
                    aname = rdev_to_accel.get((os.major(st.st_rdev), os.minor(st.st_rdev)))
            except (PermissionError, FileNotFoundError, ProcessLookupError, OSError):
                pass
        if aname and aname in accel_to_mod:
            held_accels.add(aname)
            held_mods.add(accel_to_mod[aname])
    return held_mods, held_accels, had_err

def collect_g2m_processes(accel_to_mod, rdev_to_accel=None, proc_dir="/proc", self_pid=None):
    if self_pid is None:
        self_pid = os.getpid()
    if rdev_to_accel is None:
        rdev_to_accel = {}
    g2m_procs = []
    try:
        proc_entries = os.listdir(proc_dir)
    except OSError:
        proc_entries = []

    for pid_s in proc_entries:
        if not pid_s.isdigit():
            continue
        pid_int = int(pid_s)
        if pid_int == self_pid:
            continue
        pid_path = os.path.join(proc_dir, pid_s)
        try:
            with open(os.path.join(pid_path, "cmdline"), "rb") as f:
                cmdline_bytes = f.read()
        except (PermissionError, FileNotFoundError, ProcessLookupError, OSError):
            continue
        if not cmdline_bytes:
            continue
        argv0 = cmdline_bytes.split(b"\x00", 1)[0].decode("utf-8", errors="replace").strip()
        exe_base = os.path.basename(argv0)
        comm = read_text(os.path.join(pid_path, "comm")) or ""
        if exe_base not in G2M_BIN_NAMES and comm not in G2M_BIN_NAMES:
            continue
        cmd = cmdline_bytes.decode("utf-8", errors="replace").replace("\x00", " ").strip()
        status_raw = read_text(os.path.join(pid_path, "status")) or ""
        cpus_allowed = ""
        mems_allowed = ""
        ppid = -1
        for ln in status_raw.splitlines():
            if ln.startswith("Cpus_allowed_list:"):
                cpus_allowed = ln.split(":", 1)[1].strip()
            elif ln.startswith("Mems_allowed_list:"):
                mems_allowed = ln.split(":", 1)[1].strip()
            elif ln.startswith("PPid:"):
                try:
                    ppid = int(ln.split(":", 1)[1].strip())
                except ValueError:
                    ppid = -1
        env_raw = read_text(os.path.join(pid_path, "environ")) or ""
        vis_mods = ""
        for item in env_raw.split("\x00"):
            if item.startswith("HABANA_VISIBLE_MODULES="):
                vis_mods = item.split("=", 1)[1]
                break
        held_mods, _, _ = scan_pid_accel_fds(pid_path, accel_to_mod, rdev_to_accel)
        g2m_procs.append({
            "pid": pid_int,
            "ppid": ppid,
            "comm": comm or exe_base,
            "cmdline": cmd[:4096],
            "habana_visible_modules": vis_mods,
            "held_modules": sorted(held_mods),
            "cpus_allowed_list": cpus_allowed,
            "mems_allowed_list": mems_allowed,
        })
    g2m_procs.sort(key=lambda x: x["pid"])
    return g2m_procs

# 2b. Read-only /sys/class/accel -> module_id mapping & best-effort external holder scan
def collect_accel_holders(
    bdf_to_mod_map,
    g2m_pid_set,
    sys_accel_dir="/sys/class/accel",
    proc_dir="/proc",
    self_pid=None,
    prebuilt_maps=None,
):
    if self_pid is None:
        self_pid = os.getpid()
    if prebuilt_maps is not None:
        accel_to_mod, rdev_to_accel = prebuilt_maps
    else:
        accel_to_mod, rdev_to_accel = build_accel_maps(bdf_to_mod_map, sys_accel_dir=sys_accel_dir)

    external_holders = []
    unreadable_pids = set()
    try:
        proc_entries = os.listdir(proc_dir)
    except OSError:
        proc_entries = []

    for pid_s in proc_entries:
        if not pid_s.isdigit():
            continue
        pid_int = int(pid_s)
        if pid_int == self_pid or pid_int in g2m_pid_set:
            continue
        pid_path = os.path.join(proc_dir, pid_s)
        try:
            with open(os.path.join(pid_path, "cmdline"), "rb") as f:
                cmdline_bytes = f.read()
        except (PermissionError, FileNotFoundError, ProcessLookupError, OSError):
            unreadable_pids.add(pid_int)
            continue
        if not cmdline_bytes:
            # Kernel thread or zombie with empty argv — cannot hold user /dev/accel fds
            continue

        held_mods, held_accels, pid_fd_err = scan_pid_accel_fds(pid_path, accel_to_mod, rdev_to_accel)
        if pid_fd_err:
            unreadable_pids.add(pid_int)
        if held_mods:
            comm = read_text(os.path.join(pid_path, "comm")) or ""
            status_raw = read_text(os.path.join(pid_path, "status")) or ""
            cpus_allowed = ""
            mems_allowed = ""
            for ln in status_raw.splitlines():
                if ln.startswith("Cpus_allowed_list:"):
                    cpus_allowed = ln.split(":", 1)[1].strip()
                elif ln.startswith("Mems_allowed_list:"):
                    mems_allowed = ln.split(":", 1)[1].strip()
            cmd = cmdline_bytes.decode("utf-8", errors="replace").replace("\x00", " ").strip()
            external_holders.append({
                "pid": pid_int,
                "comm": comm,
                "cmdline": cmd[:240],
                "modules": sorted(held_mods),
                "accel_devices": sorted(held_accels),
                "cpus_allowed_list": cpus_allowed,
                "mems_allowed_list": mems_allowed,
            })

    external_holders.sort(key=lambda x: x["pid"])
    return accel_to_mod, external_holders, sorted(unreadable_pids)

accel_to_mod, rdev_to_accel = build_accel_maps(bdf_to_mod)
g2m_procs = collect_g2m_processes(accel_to_mod, rdev_to_accel)

out["numa"] = {
    "numactl_path": shutil.which("numactl") or "",
    "nodes": numa_nodes,
    "g2m_processes": g2m_procs,
}

g2m_pid_set = {p["pid"] for p in g2m_procs}
accel_to_mod, external_accel_holders, fd_scan_unreadable_pids = collect_accel_holders(
    bdf_to_mod, g2m_pid_set, prebuilt_maps=(accel_to_mod, rdev_to_accel)
)
out["accel_to_module"] = accel_to_mod
out["external_accel_holders"] = external_accel_holders
out["fd_scan_unreadable_pids"] = fd_scan_unreadable_pids

# 3. CPU frequency & governor
govs = sorted({
    v for p in glob.glob("/sys/devices/system/cpu/cpu*/cpufreq/scaling_governor")
    if (v := read_text(p)) is not None
})
pstate_present = os.path.isdir("/sys/devices/system/cpu/intel_pstate")
cpuinfo = read_text("/proc/cpuinfo") or ""
mhz_vals = [float(m.group(1)) for m in re.finditer(r"cpu MHz\s*:\s*([0-9.]+)", cpuinfo)]
out["cpu_freq"] = {
    "cpufreq_available": bool(govs),
    "scaling_governors": govs if govs else ["unavailable_fixed_no_cpufreq"],
    "intel_pstate_present": pstate_present,
    "cpu_count": len(mhz_vals),
    "mhz_min": round(min(mhz_vals), 1) if mhz_vals else None,
    "mhz_avg": round(sum(mhz_vals) / len(mhz_vals), 1) if mhz_vals else None,
    "mhz_max": round(max(mhz_vals), 1) if mhz_vals else None,
}

# 4. RoCE / RDMA links & habanalabs NIC masks
def parse_param_int(path):
    s = read_text(path)
    if s is None:
        return None
    try:
        return int(s, 0)
    except Exception:
        return None

nic_an_mask = parse_param_int("/sys/module/habanalabs/parameters/nic_auto_neg_mask")
nic_ports_mask = parse_param_int("/sys/module/habanalabs/parameters/nic_ports_mask")
nic_ext_mask = parse_param_int("/sys/module/habanalabs/parameters/nic_ports_ext_mask")
rc_rdma, rdma_out, _ = run_cmd(["rdma", "link"])
hbl_links = []
for d in sorted(glob.glob("/sys/class/infiniband/hbl_*")):
    hname = os.path.basename(d)
    bdf = os.path.basename(os.path.realpath(os.path.join(d, "device")))
    mod_id = bdf_to_mod.get(bdf, -1)
    grp = "4a" if mod_id in (0, 1, 2, 3) else ("4b" if mod_id in (4, 5, 6, 7) else "unknown")
    active_ports = []
    down_ports = []
    port9_state = "UNKNOWN"
    if rc_rdma == 0:
        for ln in rdma_out.splitlines():
            if not ln.startswith(f"link {hname}/"):
                continue
            toks = ln.split()
            port_s = toks[1].split("/", 1)[1]
            m_st = re.search(r"\bstate\s+(\S+)", ln)
            m_ph = re.search(r"\bphysical_state\s+(\S+)", ln)
            st_s = m_st.group(1) if m_st else "?"
            ph_s = m_ph.group(1) if m_ph else "?"
            if port_s == "9":
                port9_state = f"{st_s}/{ph_s}"
            if st_s == "ACTIVE":
                active_ports.append(int(port_s))
            else:
                down_ports.append({"port": int(port_s), "state": st_s, "physical_state": ph_s})
    hbl_links.append({
        "device": hname,
        "bus_id": bdf,
        "module_id": mod_id,
        "group": grp,
        "active_count": len(active_ports),
        "down_ports": down_ports,
        "port9_state": port9_state,
    })

out["roce"] = {
    "nic_auto_neg_mask": nic_an_mask,
    "nic_auto_neg_mask_hex": hex(nic_an_mask) if nic_an_mask is not None else None,
    "nic_ports_mask_hex": hex(nic_ports_mask) if nic_ports_mask is not None else None,
    "nic_ports_ext_mask_hex": hex(nic_ext_mask) if nic_ext_mask is not None else None,
    "port9_autoneg_deviation": (nic_an_mask is not None and nic_an_mask != 0xFFFDFF),
    "port9_expected_mask_hex": "0xfffdff",
    "rdma_rc": rc_rdma,
    "devices": hbl_links,
}

# 5. Generic port health probes (read-only GET /health on default group ports + configured overrides)
def probe_health(port):
    url = f"http://127.0.0.1:{port}/health"
    try:
        with urllib.request.urlopen(url, timeout=2.5) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                body = json.loads(raw)
            except Exception:
                body = raw[:200]
            return {"reachable": True, "status": resp.status, "body": body}
    except Exception as e:
        return {"reachable": False, "status": None, "error": str(e)[:160]}

out["ports"] = {}
extra_ports = set()
for _arg in sys.argv[1:]:
    for _tok in str(_arg).split(","):
        _tok = _tok.strip()
        if _tok.isdigit():
            extra_ports.add(int(_tok))
for _port in sorted({8081, 8082} | extra_ports):
    out["ports"][str(_port)] = probe_health(_port)

# 6. Host RAM & /dev/shm/g2m assets (read-only)
meminfo = read_text("/proc/meminfo") or ""
mem_kv = {}
for key in ("MemTotal", "MemAvailable", "Buffers", "Cached"):
    m = re.search(rf"^{key}:\s*(\d+)\s*kB", meminfo, re.M)
    if m:
        mem_kv[key] = round(int(m.group(1)) / (1024.0 * 1024.0), 2)
shm_stat = os.statvfs("/dev/shm")
shm_total_gib = round((shm_stat.f_blocks * shm_stat.f_frsize) / (1 << 30), 2)
shm_free_gib = round((shm_stat.f_bavail * shm_stat.f_frsize) / (1 << 30), 2)
assets = {}
for rel in ("dsv41_ep8/dsv41_shared.g2w", "dsv41_ep8/dsv41_ep8_r7.g2w",
            "dfly2_ep8/dfly2_shared.g2w", "engram_meta.bin",
            "oracle_bf16_raw/step0_logits.bin"):
    p = os.path.join("/dev/shm/g2m", rel)
    assets[rel] = os.path.getsize(p) if os.path.isfile(p) else 0
out["host_mem"] = {
    "ram_gib": mem_kv,
    "shm_total_gib": shm_total_gib,
    "shm_free_gib": shm_free_gib,
    "shm_g2m_assets_bytes": assets,
}

print(json.dumps(out))
"""


REQUIRED_SHM_ASSETS = (
    "dsv41_ep8/dsv41_shared.g2w",
    "dsv41_ep8/dsv41_ep8_r7.g2w",
    "dfly2_ep8/dfly2_shared.g2w",
    "engram_meta.bin",
    "oracle_bf16_raw/step0_logits.bin",
)

EXT_NODE_FREE_WARN_MB = 32768
EXT_NODE_FREE_FAIL_MB = 16384
EXT_MEM_AVAIL_FAIL_GIB = 64.0
EXT_SHM_FREE_WARN_GIB = 8.0
EXT_SHM_FREE_FAIL_GIB = 2.0


def _is_finite_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def _parse_int_set(vals: Any) -> set[int]:
    out_set: set[int] = set()
    if not isinstance(vals, (list, tuple, set)):
        return out_set
    for item in vals:
        if isinstance(item, bool):
            continue
        if isinstance(item, int):
            out_set.add(item)
        elif isinstance(item, str) and item.strip().isdigit():
            out_set.add(int(item.strip()))
    return out_set


def _parse_mod_csv(s: str) -> set[int]:
    mods: set[int] = set()
    if not isinstance(s, str):
        return mods
    for tok in s.split(","):
        tok = tok.strip()
        if tok.isdigit():
            mods.add(int(tok))
    return mods


def _proc_matches_group(pr: dict[str, Any], group_modules: list[int], port: int) -> bool:
    mod_set = set(group_modules)
    vm = pr.get("habana_visible_modules") or ""
    vm_mods = _parse_mod_csv(vm) if isinstance(vm, str) else set()
    cmd = pr.get("cmdline") or ""
    cmd_mods: set[int] = set()
    if isinstance(cmd, str) and cmd:
        for m_mods in re.finditer(r"(?:^|\s)--modules(?:=|\s+)([0-9,]+)(?=\s|$)", cmd):
            cmd_mods |= _parse_mod_csv(m_mods.group(1))
    held_mods = _parse_int_set(pr.get("held_modules"))
    if vm_mods or cmd_mods or held_mods:
        # Explicit module binding wins: never fall through to --port matching.
        return bool((vm_mods | cmd_mods | held_mods) & mod_set)
    if isinstance(cmd, str) and cmd:
        if re.search(rf"(?:^|\s)--port(?:=|\s+){port}(?=\s|$)", cmd):
            return True
    return False


def parse_cpu_list(spec: str) -> set[int]:
    cpus: set[int] = set()
    if not isinstance(spec, str):
        return cpus
    try:
        for part in spec.split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                lo_s, hi_s = part.split("-", 1)
                lo, hi = int(lo_s), int(hi_s)
                if lo < 0 or hi < lo or hi > 65535:
                    return set()
                cpus.update(range(lo, hi + 1))
            else:
                val = int(part)
                if val < 0 or val > 65535:
                    return set()
                cpus.add(val)
    except ValueError:
        return set()
    return cpus


def collect_telemetry(local: bool, ssh_host: str, extra_ports: list[int] | None = None) -> dict[str, Any]:
    extra_args: list[str] = []
    cleaned_ports: set[int] = set()
    for p in extra_ports or []:
        if isinstance(p, bool):
            continue
        try:
            iv = int(p)
        except (TypeError, ValueError):
            continue
        if 0 < iv < 65536:
            cleaned_ports.add(iv)
    if cleaned_ports:
        extra_args = [",".join(str(p) for p in sorted(cleaned_ports))]
    if local:
        p = subprocess.run(
            [sys.executable, "-c", REMOTE_COLLECTOR_PY, *extra_args],
            capture_output=True, text=True, timeout=30,
        )
    else:
        p = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", ssh_host, "python3", "-", *extra_args],
            input=REMOTE_COLLECTOR_PY,
            capture_output=True,
            text=True,
            timeout=35,
        )
    if p.returncode != 0:
        raise RuntimeError(f"Telemetry collector failed (rc={p.returncode}): {p.stderr.strip()}")
    return json.loads(p.stdout)


def evaluate_fingerprint(
    raw: dict[str, Any],
    group: str,
    allow_target_active: bool,
    allow_peer_idle: bool,
    require_shm_weights: bool,
    idle_mib_max: int,
    allow_peer_external: bool = False,
    target_port: int | None = None,
    peer_port: int | None = None,
) -> dict[str, Any]:
    spec = GROUP_SPEC[group]
    peer_name = spec["peer"]
    peer_spec = GROUP_SPEC[peer_name]
    if target_port is None:
        target_port = spec["port"]
    if peer_port is None:
        peer_port = peer_spec["port"]

    checks: list[dict[str, str]] = []
    fatal_fail = False

    def add_check(name: str, status: str, detail: str) -> None:
        nonlocal fatal_fail
        checks.append({"name": name, "status": status, "detail": detail})
        if status == "FAIL":
            fatal_fail = True

    cards = raw.get("cards", [])
    by_mod = {int(c["module_id"]): c for c in cards if c.get("module_id", -1) >= 0}
    if raw.get("hl_smi_rc") != 0 or len(by_mod) < 8:
        add_check("hl_smi_inventory", "FAIL", f"hl-smi rc={raw.get('hl_smi_rc')}, detected {len(by_mod)}/8 modules")
    else:
        add_check("hl_smi_inventory", "PASS", f"8/8 Gaudi2 HL-225 modules visible")

    # Target group cards idle check
    def _card_valid(c: dict[str, Any]) -> bool:
        mem = c.get("memory_used_mib")
        util = c.get("utilization_aip_pct")
        return _is_finite_num(mem) and mem >= 0 and _is_finite_num(util) and util >= 0

    tgt_cards = [by_mod[m] for m in spec["modules"] if m in by_mod]
    tgt_cards_valid = len(tgt_cards) == 4 and all(_card_valid(c) for c in tgt_cards)
    tgt_idle = [
        c for c in tgt_cards
        if _card_valid(c) and c["memory_used_mib"] <= idle_mib_max and c["utilization_aip_pct"] == 0
    ]
    tgt_desc = ", ".join(
        f"m{c['module_id']}={c.get('memory_used_mib')}MiB/{c.get('utilization_aip_pct')}%" for c in tgt_cards
    )
    if len(tgt_cards) != 4:
        add_check(f"target_{group}_cards", "FAIL", f"Missing target modules: found {len(tgt_cards)}/4 ({tgt_desc})")
    elif not tgt_cards_valid:
        add_check(
            f"target_{group}_idle",
            "FAIL",
            f"Target group {group} telemetry invalid/negative (fail-closed): {tgt_desc}",
        )
    elif len(tgt_idle) == 4:
        add_check(f"target_{group}_idle", "PASS", f"4/4 idle ({tgt_desc})")
    elif allow_target_active:
        add_check(f"target_{group}_active", "PASS", f"Active permitted by --allow-target-active ({tgt_desc})")
    else:
        add_check(
            f"target_{group}_idle",
            "FAIL",
            f"Target group {group} not 4/4 idle (threshold <= {idle_mib_max} MiB, 0%): {tgt_desc}",
        )

    # NUMA topology & process CPU affinity check
    numa = raw.get("numa", {})
    nodes = numa.get("nodes", {})
    n0 = nodes.get("0", {})
    n1 = nodes.get("1", {})
    numactl_ok = bool(numa.get("numactl_path"))
    topo_ok = (
        n0.get("cpu_min") == 0 and n0.get("cpu_max") == 63
        and n1.get("cpu_min") == 64 and n1.get("cpu_max") == 127
    )
    if numactl_ok and topo_ok:
        add_check(
            "numa_topology",
            "PASS",
            f"numactl={numa['numactl_path']}, node0=0-63 ({n0.get('mem_free_mb')} MB free), "
            f"node1=64-127 ({n1.get('mem_free_mb')} MB free)",
        )
    else:
        add_check("numa_topology", "FAIL", f"numactl={numa.get('numactl_path')!r}, nodes={nodes}")

    lo_cpu, hi_cpu = spec["cpu_range"]
    allowed_set = set(range(lo_cpu, hi_cpu + 1))
    tgt_mod_csv = ",".join(str(m) for m in spec["modules"])
    peer_mod_csv = ",".join(str(m) for m in peer_spec["modules"])
    tgt_procs = []
    peer_procs = []
    unattributed_g2m_procs = []
    for pr in numa.get("g2m_processes", []):
        if not isinstance(pr, dict):
            continue
        matched_tgt = _proc_matches_group(pr, spec["modules"], target_port)
        matched_peer = _proc_matches_group(pr, peer_spec["modules"], peer_port)
        if matched_tgt:
            tgt_procs.append(pr)
        if matched_peer:
            peer_procs.append(pr)
        if not matched_tgt and not matched_peer:
            unattributed_g2m_procs.append(pr)

    bad_pin = []
    for pr in tgt_procs:
        cset = parse_cpu_list(pr.get("cpus_allowed_list", ""))
        if not cset or not cset.issubset(allowed_set):
            bad_pin.append(f"pid={pr['pid']} cpus={pr.get('cpus_allowed_list')}")
    if bad_pin:
        add_check(
            f"target_{group}_numa_pin",
            "FAIL",
            f"Target {group} process not pinned to {spec['cpu_list_str']}: {'; '.join(bad_pin)}",
        )
    elif tgt_procs:
        add_check(
            f"target_{group}_numa_pin",
            "PASS",
            f"{len(tgt_procs)} target {group} process(es) cleanly pinned within {spec['cpu_list_str']}",
        )
    else:
        add_check(
            f"target_{group}_numa_pin",
            "PASS",
            f"No active target {group} process (launch wrapper must bind node {spec['numa_node']} / CPUs {spec['cpu_list_str']})",
        )

    # Read-only peer CPU affinity observation (never fail or restart peer)
    if peer_procs:
        peer_cpu_obs = ", ".join(f"pid={p['pid']}:{p.get('cpus_allowed_list')}" for p in peer_procs[:6])
        add_check(f"peer_{peer_name}_numa_obs", "PASS", f"Read-only peer affinity observation: {peer_cpu_obs}")

    # CPU governor & frequency check
    cf = raw.get("cpu_freq", {})
    govs = cf.get("scaling_governors", [])
    mhz_min, mhz_avg, mhz_max = cf.get("mhz_min"), cf.get("mhz_avg"), cf.get("mhz_max")
    if cf.get("cpufreq_available"):
        if govs == ["performance"]:
            add_check("cpu_governor", "PASS", f"governor=performance, MHz={mhz_min}/{mhz_avg}/{mhz_max}")
        else:
            add_check("cpu_governor", "WARN", f"governor={govs} (non-performance), MHz={mhz_min}/{mhz_avg}/{mhz_max}")
    else:
        spread = (mhz_max - mhz_min) if (mhz_min is not None and mhz_max is not None) else 999.0
        st = "PASS" if (mhz_min is not None and mhz_min >= 2000.0 and spread <= 100.0) else "WARN"
        add_check(
            "cpu_governor",
            st,
            f"cpufreq sysfs absent (fixed ACPI/BIOS), {cf.get('cpu_count')} CPUs @ "
            f"min/avg/max={mhz_min}/{mhz_avg}/{mhz_max} MHz",
        )

    # RoCE port negotiation check (explicitly annotate Port-9 deviation)
    roce = raw.get("roce", {})
    devs = roce.get("devices", [])
    min_active = min((d["active_count"] for d in devs), default=0)
    if roce.get("rdma_rc") != 0 or len(devs) < 8 or min_active < 21:
        add_check(
            "roce_internal_links",
            "FAIL",
            f"rdma_rc={roce.get('rdma_rc')}, devices={len(devs)}/8, min_active_ports={min_active} (<21)",
        )
    else:
        add_check(
            "roce_internal_links",
            "PASS",
            f"8/8 hbl devices have >= {min_active}/24 ACTIVE internal RoCE links",
        )

    nic_an_mask = roce.get("nic_auto_neg_mask")
    if nic_an_mask is None:
        add_check(
            "roce_port9_autoneg",
            "FAIL",
            "nic_auto_neg_mask is unreadable (None); fail-closed (verify habanalabs sysfs/module permissions)",
        )
    elif roce.get("port9_autoneg_deviation") or nic_an_mask != 0xFFFDFF:
        add_check(
            "roce_port9_autoneg",
            "WARN",
            f"PORT-9 DEVIATION ACTIVE: nic_auto_neg_mask={roce.get('nic_auto_neg_mask_hex') or hex(int(nic_an_mask))} "
            f"(expected {roce.get('port9_expected_mask_hex', '0xfffdff')}); keep A/B comparisons within the same card group",
        )
    else:
        add_check(
            "roce_port9_autoneg",
            "PASS",
            f"nic_auto_neg_mask={roce.get('nic_auto_neg_mask_hex') or hex(int(nic_an_mask))} (Port-9 clean)",
        )

    # Read-only external accel device holder audit (best-effort; hl-smi remains authoritative hard gate)
    tgt_mod_set = set(spec["modules"])
    peer_mod_set = set(peer_spec["modules"])
    ext_holders_raw = raw.get("external_accel_holders")
    ext_holders = ext_holders_raw if isinstance(ext_holders_raw, list) else []
    unreadable_raw = raw.get("fd_scan_unreadable_pids", [])
    if isinstance(unreadable_raw, int) and not isinstance(unreadable_raw, bool):
        unreadable_count = unreadable_raw
    elif isinstance(unreadable_raw, (list, tuple, set)):
        unreadable_count = len(unreadable_raw)
    else:
        unreadable_count = 0

    tgt_ext_holders: list[dict[str, Any]] = []
    peer_ext_holders: list[dict[str, Any]] = []
    for h in ext_holders:
        if not isinstance(h, dict):
            continue
        h_mods = _parse_int_set(h.get("modules"))
        if not h_mods:
            continue
        tgt_ov = sorted(h_mods & tgt_mod_set)
        peer_ov = sorted(h_mods & peer_mod_set)
        if tgt_ov:
            tgt_ext_holders.append({**h, "_overlap_mods": tgt_ov})
        if peer_ov:
            peer_ext_holders.append({**h, "_overlap_mods": peer_ov})

    if tgt_ext_holders:
        holder_desc = "; ".join(
            f"pid={h.get('pid')}({h.get('comm', '?')}) mods={h['_overlap_mods']} "
            f"cpus={h.get('cpus_allowed_list') or h.get('Cpus_allowed_list') or '?'}"
            for h in tgt_ext_holders[:8]
        )
        add_check(
            f"target_{group}_external_holders",
            "FAIL",
            f"Readable external process(es) hold target {group} modules ({tgt_mod_csv}): {holder_desc}",
        )
    else:
        unreadable_note = (
            f"; fd_scan_unreadable_pids={unreadable_count} (hl-smi hardware gate remains authoritative)"
            if unreadable_count > 0
            else ""
        )
        add_check(
            f"target_{group}_external_holders",
            "PASS",
            f"0 readable external processes holding target {group} modules ({tgt_mod_csv}){unreadable_note}",
        )

    if peer_ext_holders:
        cpu_overlap_desc: list[str] = []
        cpu_unknown_desc: list[str] = []
        peer_obs_desc: list[str] = []
        for h in peer_ext_holders:
            cpus_raw = h.get("cpus_allowed_list") or h.get("Cpus_allowed_list") or ""
            cset = parse_cpu_list(cpus_raw)
            peer_obs_desc.append(
                f"pid={h.get('pid')}({h.get('comm', '?')}) mods={h['_overlap_mods']} cpus={cpus_raw or '?'}"
            )
            if not cset:
                cpu_unknown_desc.append(
                    f"pid={h.get('pid')}({h.get('comm', '?')}) mods={h['_overlap_mods']} cpus={cpus_raw or '?'}"
                )
            elif cset & allowed_set:
                cpu_overlap_desc.append(
                    f"pid={h.get('pid')}({h.get('comm', '?')}) mods={h['_overlap_mods']} cpus={cpus_raw}"
                )
        if cpu_overlap_desc or cpu_unknown_desc:
            warn_parts: list[str] = []
            if cpu_overlap_desc:
                warn_parts.append(
                    f"overlaps target {group} CPUs {spec['cpu_list_str']}: {'; '.join(cpu_overlap_desc[:8])}"
                )
            if cpu_unknown_desc:
                warn_parts.append(
                    f"Cpus_allowed_list unreadable/unknown (cannot confirm outside {spec['cpu_list_str']}): "
                    f"{'; '.join(cpu_unknown_desc[:8])}"
                )
            add_check(
                f"peer_{peer_name}_external_cpu_overlap",
                "WARN",
                f"Peer {peer_name} external process CPU affinity advisory "
                f"(node {spec['numa_node']} noise advisory; NEVER touch peer): {'; '.join(warn_parts)}",
            )
        else:
            add_check(
                f"peer_{peer_name}_external_cpu_overlap",
                "PASS",
                f"Read-only peer {peer_name} external holder(s) cleanly outside target CPUs "
                f"{spec['cpu_list_str']}: {'; '.join(peer_obs_desc[:8])}",
            )

    # Peer production group isolation check (read-only 4-state fail-closed gate!)
    peer_cards = [by_mod[m] for m in peer_spec["modules"] if m in by_mod]
    peer_cards_valid = len(peer_cards) == 4 and all(_card_valid(c) for c in peer_cards)
    peer_all_idle = (
        peer_cards_valid
        and all(c["memory_used_mib"] <= idle_mib_max and c["utilization_aip_pct"] == 0 for c in peer_cards)
    )
    peer_port_key = str(peer_port)
    peer_health = raw.get("ports", {}).get(peer_port_key, {})
    peer_health_ok = bool(peer_health.get("reachable") and peer_health.get("status") == 200)
    peer_desc = ", ".join(
        f"m{c['module_id']}={c.get('memory_used_mib')}MiB/{c.get('utilization_aip_pct')}%" for c in peer_cards
    )
    peer_has_g2m_risk = bool(peer_procs) or bool(unattributed_g2m_procs)
    if peer_health_ok:
        peer_state = "healthy"
        add_check(
            f"peer_{peer_name}_isolation",
            "PASS",
            f"{peer_name}:{peer_port_key} /health HTTP 200 OK (untouched; {peer_desc})",
        )
    elif (not peer_has_g2m_risk) and peer_all_idle and (not peer_ext_holders):
        peer_state = "stopped_idle"
        if allow_peer_idle:
            add_check(
                f"peer_{peer_name}_isolation",
                "WARN",
                f"{peer_name}:{peer_port_key} is stopped_idle post-reboot (4/4 idle: {peer_desc}; "
                f"permitted via --allow-peer-idle; NEVER start/touch {peer_name})",
            )
        else:
            add_check(
                f"peer_{peer_name}_isolation",
                "FAIL",
                f"{peer_name}:{peer_port_key} /health unreachable (peer is stopped_idle: {peer_desc}); "
                f"fail-closed unless --allow-peer-idle is explicitly passed",
            )
    elif (not peer_has_g2m_risk) and peer_cards_valid and ((not peer_all_idle) or bool(peer_ext_holders)):
        peer_state = "external_active"
        holder_summary = (
            ", ".join(
                f"pid={h.get('pid')}({h.get('comm', '?')}):mods={h['_overlap_mods']}"
                for h in peer_ext_holders[:4]
            )
            if peer_ext_holders
            else f"none readable (fd_scan_unreadable_pids={unreadable_count})"
        )
        if allow_peer_external:
            add_check(
                f"peer_{peer_name}_isolation",
                "WARN",
                f"{peer_name}:{peer_port_key} is external_active (non-g2m workload on peer modules: "
                f"{peer_desc}; holders={holder_summary}; permitted via --allow-peer-external; "
                f"NEVER start/touch {peer_name})",
            )
        else:
            add_check(
                f"peer_{peer_name}_isolation",
                "FAIL",
                f"{peer_name}:{peer_port_key} /health unreachable with active peer cards/holders & 0 g2m procs "
                f"(external_active: {peer_desc}; holders={holder_summary}); "
                f"fail-closed unless --allow-peer-external is explicitly passed",
            )
    else:
        peer_state = "unhealthy_degraded"
        if peer_procs:
            reason = "g2m peer_procs alive"
        elif unattributed_g2m_procs:
            unattr_pids = ",".join(str(p.get("pid", "?")) for p in unattributed_g2m_procs[:6])
            reason = f"unattributed g2m process(es) alive (pids={unattr_pids}; cannot confirm 0 peer g2m procs)"
        else:
            reason = "peer card telemetry incomplete/invalid"
        add_check(
            f"peer_{peer_name}_isolation",
            "FAIL",
            f"Peer {peer_name}:{peer_port_key} unhealthy/degraded! /health unreachable yet {reason} "
            f"({peer_desc}, peer_procs={len(peer_procs)}, unattributed_g2m={len(unattributed_g2m_procs)}); "
            f"fail-closed (never permitted by flags)",
        )

    # Strict target NUMA node & /dev/shm headroom guardrail when peer runs an external workload
    if peer_state == "external_active":
        tgt_node_id = spec["numa_node"]
        tgt_node_info = nodes.get(str(tgt_node_id))
        tgt_node_free_mb = (
            tgt_node_info.get("mem_free_mb") if isinstance(tgt_node_info, dict) else None
        )
        host_mem = raw.get("host_mem") if isinstance(raw.get("host_mem"), dict) else {}
        ram_gib = host_mem.get("ram_gib") if isinstance(host_mem.get("ram_gib"), dict) else {}
        mem_avail_gib = ram_gib.get("MemAvailable")
        shm_free_gib = host_mem.get("shm_free_gib")

        fail_reasons: list[str] = []
        warn_reasons: list[str] = []

        if not _is_finite_num(tgt_node_free_mb):
            fail_reasons.append(f"node{tgt_node_id}_free_mb={tgt_node_free_mb!r} (missing/invalid)")
        elif tgt_node_free_mb < EXT_NODE_FREE_FAIL_MB:
            fail_reasons.append(f"node{tgt_node_id}_free_mb={tgt_node_free_mb} MB < {EXT_NODE_FREE_FAIL_MB} MB")
        elif tgt_node_free_mb < EXT_NODE_FREE_WARN_MB:
            warn_reasons.append(f"node{tgt_node_id}_free_mb={tgt_node_free_mb} MB < {EXT_NODE_FREE_WARN_MB} MB")

        if not _is_finite_num(mem_avail_gib):
            fail_reasons.append(f"MemAvailable={mem_avail_gib!r} (missing/invalid)")
        elif mem_avail_gib < EXT_MEM_AVAIL_FAIL_GIB:
            fail_reasons.append(f"MemAvailable={mem_avail_gib} GiB < {EXT_MEM_AVAIL_FAIL_GIB:g} GiB")

        if not _is_finite_num(shm_free_gib):
            fail_reasons.append(f"shm_free_gib={shm_free_gib!r} (missing/invalid)")
        elif shm_free_gib < EXT_SHM_FREE_FAIL_GIB:
            fail_reasons.append(f"shm_free_gib={shm_free_gib} GiB < {EXT_SHM_FREE_FAIL_GIB:g} GiB")
        elif shm_free_gib < EXT_SHM_FREE_WARN_GIB:
            warn_reasons.append(f"shm_free_gib={shm_free_gib} GiB < {EXT_SHM_FREE_WARN_GIB:g} GiB")

        headroom_summary = (
            f"node{tgt_node_id}_free={tgt_node_free_mb} MB, "
            f"MemAvailable={mem_avail_gib} GiB, shm_free={shm_free_gib} GiB"
        )
        if fail_reasons:
            add_check(
                f"numa_node{tgt_node_id}_shm_headroom",
                "FAIL",
                f"External peer active & host headroom below fail floor "
                f"({'; '.join(fail_reasons)}; {headroom_summary})",
            )
        elif warn_reasons:
            add_check(
                f"numa_node{tgt_node_id}_shm_headroom",
                "WARN",
                f"External peer active & host headroom tight "
                f"({'; '.join(warn_reasons)}; {headroom_summary})",
            )
        else:
            add_check(
                f"numa_node{tgt_node_id}_shm_headroom",
                "PASS",
                f"External peer active; host headroom healthy ({headroom_summary})",
            )

    # Optional /dev/shm/g2m weights readiness check (fail-closed on missing keys or empty dict)
    assets = raw.get("host_mem", {}).get("shm_g2m_assets_bytes")
    if not isinstance(assets, dict) or not assets:
        missing_assets = list(REQUIRED_SHM_ASSETS)
    else:
        missing_assets = [k for k in REQUIRED_SHM_ASSETS if int(assets.get(k, 0) or 0) <= 0]
        for k, sz in assets.items():
            if k not in REQUIRED_SHM_ASSETS and int(sz or 0) <= 0:
                missing_assets.append(k)
    if missing_assets:
        add_check(
            "shm_g2m_weights",
            "FAIL" if require_shm_weights else "WARN",
            f"Missing /dev/shm/g2m assets: {', '.join(missing_assets)}",
        )
    else:
        add_check("shm_g2m_weights", "PASS", "All /dev/shm/g2m EP8 + DFly2 + Engram + Oracle assets present")

    return {
        "schema": "g2m_env_fingerprint_v1",
        "target_group": group,
        "peer_group": peer_name,
        "target_modules": spec["modules"],
        "target_numa_node": spec["numa_node"],
        "target_cpu_list": spec["cpu_list_str"],
        "target_port": target_port,
        "peer_port": peer_port,
        "peer_state": peer_state,
        "passed": not fatal_fail,
        "checks": checks,
        "telemetry": raw,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Pre-flight Host/Hardware Environment Health Gate")
    ap.add_argument("--group", choices=["4a", "4b"], default="4a", help="Target Gaudi2 4-card group (default: 4a)")
    ap.add_argument("--local", action="store_true", help="Run directly on the local Gaudi2 host without SSH")
    ap.add_argument("--ssh-host", default="127.0.0.1", help="SSH host when running remotely (default: 127.0.0.1)")
    ap.add_argument("--allow-target-active", action="store_true", help="Permit target group cards to be active")
    ap.add_argument("--allow-peer-idle", action="store_true",
                    help="Explicitly permit peer group (4b) to be cleanly stopped_idle (e.g. post-reboot)")
    ap.add_argument("--allow-peer-external", action="store_true", default=False,
                    help="Explicitly permit peer group (4b) to be actively used by an external non-g2m workload "
                         "(e.g. another framework or container) when peer /health is unreachable and 0 peer g2m procs exist "
                         "(orthogonal to --allow-peer-idle; never permits unhealthy_degraded)")
    ap.add_argument("--require-shm-weights", action="store_true",
                    help="Fail-closed if /dev/shm/g2m weights/engram/oracle are missing")
    ap.add_argument("--idle-mib-max", type=int, default=900, help="Idle memory threshold in MiB (default: 900)")
    ap.add_argument("--target-port", type=int, default=None,
                    help="Override target group HTTP port (default: GROUP_SPEC[group]['port'])")
    ap.add_argument("--peer-port", type=int, default=None,
                    help="Override peer group HTTP port (default: GROUP_SPEC[peer]['port'])")
    ap.add_argument("--out", default="env_fingerprint.json", help="Output JSON fingerprint path")
    args = ap.parse_args()

    run_local = args.local or (os.name != "nt" and shutil.which("hl-smi") is not None)
    extra_ports = [p for p in (args.target_port, args.peer_port) if p is not None]
    try:
        raw = collect_telemetry(run_local, args.ssh_host, extra_ports=extra_ports or None)
    except Exception as e:
        err_fp = {
            "schema": "g2m_env_fingerprint_v1",
            "target_group": args.group,
            "passed": False,
            "error": str(e),
            "checks": [{"name": "telemetry_collect", "status": "FAIL", "detail": str(e)}],
        }
        if args.out:
            p = pathlib.Path(args.out)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(err_fp, indent=2) + "\n", encoding="utf-8")
        print(f"[PREFLIGHT FAIL] telemetry collection failed: {e}", file=sys.stderr)
        return 1

    fp = evaluate_fingerprint(
        raw,
        group=args.group,
        allow_target_active=args.allow_target_active,
        allow_peer_idle=args.allow_peer_idle,
        require_shm_weights=args.require_shm_weights,
        idle_mib_max=args.idle_mib_max,
        allow_peer_external=args.allow_peer_external,
        target_port=args.target_port,
        peer_port=args.peer_port,
    )
    if args.out:
        p = pathlib.Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(fp, indent=2) + "\n", encoding="utf-8")

    print(f"=== Pre-flight Environment Gate (target={args.group}, host={raw.get('hostname')}) ===", flush=True)
    for chk in fp["checks"]:
        print(f"  [{chk['status']:4s}] {chk['name']:28s}: {chk['detail']}", flush=True)
    save_note = f"saved -> {args.out}" if args.out else "not saved"
    print(f"=== PREFLIGHT RESULT: {'PASS' if fp['passed'] else 'FAIL'} ({save_note}) ===", flush=True)
    return 0 if fp["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
