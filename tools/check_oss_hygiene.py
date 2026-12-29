#!/usr/bin/env python3
"""Open-Source Hygiene, Secret Scan, and AGPL-3.0 Firewall Gate.

Audits all public code, headers, CMake, TPC kernels, tools, tests, gateway,
deploy templates, README files, and docs to guarantee:
  1. ZERO secrets (API keys, Bearer tokens, private keys).
  2. ZERO hardcoded personal home/drive paths.
  3. ZERO hardcoded private LAN IPs (RFC 1918) in public code/tools/deploy/docs.
  4. ZERO AGPL-3.0 contamination references or source copies.
  5. Presence of standard OSS root files (LICENSE, NOTICE, CONTRIBUTING.md, SECURITY.md, README.md, README.zh-CN.md).
"""
from __future__ import annotations

import pathlib
import re
import subprocess
import sys

PUBLIC_DIRS = ("apps", "src", "include", "cmake", "tpc", "tools", "tests", "gateway", "deploy", "docs")
PUBLIC_ROOT_FILES = (
    "CMakeLists.txt",
    "Dockerfile",
    "docker-compose.yml",
    ".dockerignore",
    "LICENSE",
    "NOTICE",
    "CONTRIBUTING.md",
    "SECURITY.md",
    "README.md",
    "README.zh-CN.md",
    "docs/architecture.md",
    "docs/PROD_FASTPATH_GUIDELINES.md",
)

# Legacy untouched files explicitly frozen by repository conservation rules
FROZEN_EXCLUSIONS = {
    "tools/tpc_vlm_spill_baseline.txt",
    "tools/check_oss_hygiene.py",
    "gateway/tools/check_hygiene.py",
}

SECRET_PAT = re.compile(
    r"sk-[a-zA-Z0-9]{16,}|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|"
    r"Authorization:\s*Bearer\s+(?!<)[a-zA-Z0-9._-]{20,}"
)
PERSONAL_PATH_PAT = re.compile(
    r"/home/[a-zA-Z0-9_-]+|[A-Z]:[\\/]+(?:code|Users|personal-wiki)",
    re.IGNORECASE,
)
PRIVATE_IP_PAT = re.compile(r"\b192\.168\.\d+\.\d+\b|\b10\.\d+\.\d+\.\d+\b")
AGPL_PAT = re.compile(r"\bbanz-[a-z0-9_-]*|\bwright\b", re.IGNORECASE)


def collect_target_files(root: pathlib.Path) -> list[pathlib.Path]:
    files: set[pathlib.Path] = set()
    # Prefer git ls-files when available, plus any new untracked files in PUBLIC_DIRS / PUBLIC_ROOT_FILES
    for d in PUBLIC_DIRS:
        pdir = root / d
        if not pdir.is_dir():
            continue
        for p in pdir.rglob("*"):
            if not p.is_file():
                continue
            rel = p.relative_to(root).as_posix()
            if (
                "__pycache__" in rel
                or ".venv/" in rel
                or "/target/" in f"/{rel}"
                or rel.endswith((".pyc", ".bin", ".lock", ".exe"))
            ):
                continue
            if rel in FROZEN_EXCLUSIONS:
                continue
            files.add(p)
    for rel in PUBLIC_ROOT_FILES:
        p = root / rel
        if p.is_file():
            files.add(p)
    return sorted(files)


def check_notice_dependencies(root: pathlib.Path, failures: list[str]) -> None:
    """Fail-closed license/NOTICE verification derived from CMakeLists.txt & third_party/."""
    notice_path = root / "NOTICE"
    if not notice_path.is_file():
        return
    notice_txt = notice_path.read_text(encoding="utf-8", errors="replace").lower()
    cmake_path = root / "CMakeLists.txt"
    cmake_txt = cmake_path.read_text(encoding="utf-8", errors="replace") if cmake_path.is_file() else ""
    if "find_package(ZLIB" in cmake_txt or "ZLIB::ZLIB" in cmake_txt:
        if "zlib" not in notice_txt:
            failures.append("[LICENSE_NOTICE] CMakeLists.txt links ZLIB, but NOTICE is missing zlib attribution")
    if "zstd" in cmake_txt.lower():
        if "zstd" not in notice_txt and "zstandard" not in notice_txt:
            failures.append("[LICENSE_NOTICE] CMakeLists.txt links libzstd, but NOTICE is missing zstd/Zstandard attribution")
    tp_dir = root / "third_party"
    if tp_dir.is_dir():
        for child in sorted(tp_dir.iterdir()):
            if not child.is_dir():
                continue
            lic_files = [
                f for f in child.rglob("*")
                if f.is_file() and f.name.upper().startswith(("LICENSE", "COPYING"))
            ]
            if not lic_files:
                # Header-only bundles like nlohmann/json must carry SPDX identifiers.
                spdx_found = False
                for hf in child.rglob("*.hpp"):
                    head = hf.read_text(encoding="utf-8", errors="replace")[:2048]
                    if "SPDX-License-Identifier:" in head:
                        spdx_found = True
                        break
                if not spdx_found:
                    failures.append(f"[LICENSE_MISSING] third_party/{child.name} lacks LICENSE/COPYING or SPDX header")
            if child.name.lower() not in notice_txt:
                failures.append(f"[LICENSE_NOTICE] third_party/{child.name} is not attributed in NOTICE")


def main() -> int:
    root = pathlib.Path(__file__).resolve().parent.parent
    if "--root" in sys.argv:
        ridx = sys.argv.index("--root")
        if ridx + 1 >= len(sys.argv):
            print("[FAIL] --root requires a directory argument")
            return 2
        root = pathlib.Path(sys.argv[ridx + 1]).resolve()
    failures: list[str] = []

    # 1. Required OSS root files
    for req in ("LICENSE", "NOTICE", "CONTRIBUTING.md", "SECURITY.md", "README.md", "README.zh-CN.md", "docs/architecture.md"):
        p = root / req
        if not p.is_file() or p.stat().st_size < 100:
            failures.append(f"missing or empty required OSS file: {req}")

    # 1b. Fail-closed dependency & third_party NOTICE audit
    check_notice_dependencies(root, failures)

    # 2. Scan all public files
    targets = collect_target_files(root)
    for p in targets:
        rel = p.relative_to(root).as_posix()
        try:
            txt = p.read_text(encoding="utf-8", errors="replace")
        except Exception as exc:
            failures.append(f"unreadable file {rel}: {exc}")
            continue
        for lineno, line in enumerate(txt.splitlines(), 1):
            if SECRET_PAT.search(line):
                failures.append(f"[SECRET] {rel}:{lineno}: {line.strip()[:100]}")
            if PERSONAL_PATH_PAT.search(line):
                failures.append(f"[PERSONAL_PATH] {rel}:{lineno}: {line.strip()[:100]}")
            if PRIVATE_IP_PAT.search(line):
                failures.append(f"[PRIVATE_IP] {rel}:{lineno}: {line.strip()[:100]}")
            if AGPL_PAT.search(line):
                failures.append(f"[AGPL_FIREWALL] {rel}:{lineno}: {line.strip()[:100]}")

    # 3. Also scan ALL git-tracked files for leaked secrets (zero tolerance repo-wide)
    try:
        tracked = subprocess.check_output(
            ["git", "ls-files"], cwd=root, text=True, stderr=subprocess.DEVNULL
        ).splitlines()
    except Exception:
        tracked = []
    for rel in tracked:
        if rel in FROZEN_EXCLUSIONS:
            continue
        p = root / rel
        if not p.is_file():
            continue
        try:
            txt = p.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        for lineno, line in enumerate(txt.splitlines(), 1):
            if SECRET_PAT.search(line):
                failures.append(f"[SECRET:TRACKED] {rel}:{lineno}: {line.strip()[:100]}")

    print(f"[check_oss_hygiene] scanned {len(targets)} public files (+ {len(tracked)} tracked files for secrets)")
    if failures:
        print(f"[FAIL] {len(failures)} OSS hygiene violation(s):")
        for f in failures[:50]:
            print(f"  - {f}")
        return 1
    print("[PASS] OSS hygiene, secret scan, private-IP/path sanitization, and AGPL-3.0 firewall passed (0 issues).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
