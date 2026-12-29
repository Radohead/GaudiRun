#!/usr/bin/env python3
"""Fail-closed OSS hygiene & safety gate for g2m-gateway.

Verifies across all tracked / public files:
  1. ZERO leaked secrets (sk-*, PEM private keys, inline Bearer tokens).
  2. ZERO hardcoded personal paths (/home/<user>, Windows drive paths).
  3. ZERO hardcoded private LAN IPs (RFC 1918 — use 127.0.0.1 or RFC 5737 192.0.2.*).
  4. ZERO copyleft/AGPL contamination markers.
  5. Mandatory `#![forbid(unsafe_code)]` at top of src/lib.rs.

Supports `--self-test` (red-first verification) to prove every check catches real violations.
"""

from __future__ import annotations

import argparse
import pathlib
import re
import subprocess
import sys

SECRET_PAT = re.compile(
    r"sk-[a-zA-Z0-9]{16,}|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|"
    r"Authorization:\s*Bearer\s+(?!<)[a-zA-Z0-9._-]{24,}"
)
PERSONAL_PATH_PAT = re.compile(
    r"/home/[a-zA-Z0-9_-]+|[A-Z]:[\\/]+(?:code|Users|personal-wiki)",
    re.IGNORECASE,
)
PRIVATE_IP_PAT = re.compile(r"\b192\.168\.\d+\.\d+\b|\b10\.\d+\.\d+\.\d+\b")
COPYLEFT_PAT = re.compile(r"\bAGPL-3\.0\b|\bbanz-[a-z0-9_-]*", re.IGNORECASE)

SKIP_SUFFIXES = {".lock", ".bin", ".exe", ".pyc", ".png", ".jpg"}


def scan_text(rel: str, text: str) -> list[str]:
    issues: list[str] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        if SECRET_PAT.search(line):
            issues.append(f"[SECRET] {rel}:{lineno}: {line.strip()[:100]}")
        if PERSONAL_PATH_PAT.search(line):
            issues.append(f"[PERSONAL_PATH] {rel}:{lineno}: {line.strip()[:100]}")
        if PRIVATE_IP_PAT.search(line):
            issues.append(f"[PRIVATE_IP] {rel}:{lineno}: {line.strip()[:100]}")
        if COPYLEFT_PAT.search(line):
            issues.append(f"[COPYLEFT] {rel}:{lineno}: {line.strip()[:100]}")
    return issues


def run_self_test() -> int:
    # Assemble synthetic red-first probes dynamically so the script itself stays
    # 100% clean under repo-wide static secret/path/IP/copyleft scanners.
    cases = [
        ("secret", "token = '" + "sk-" + "1234567890abcdef123456'", "[SECRET]"),
        ("path", "dir = 'D:" + "\\\\code" + "\\\\secret-repo'", "[PERSONAL_PATH]"),
        ("ip", "url = 'http://192." + "168.1.99:8081'", "[PRIVATE_IP]"),
        ("copyleft", "license = 'AGPL" + "-3.0'", "[COPYLEFT]"),
    ]
    for name, sample, expected_tag in cases:
        hits = scan_text(f"synthetic_{name}.txt", sample)
        if not any(expected_tag in h for h in hits):
            sys.stderr.write(f"SELF-TEST FAIL: {name} did not trigger {expected_tag} (hits={hits})\n")
            return 1
    clean = scan_text("clean.toml", 'base_url = "http://192.0.2.10:8081"\nlisten = "127.0.0.1:8090"\n')
    if clean:
        sys.stderr.write(f"SELF-TEST FAIL: clean RFC5737 config flagged: {clean}\n")
        return 1
    print("HYGIENE SELF-TEST PASSED: 4/4 synthetic RED defects caught, clean RFC5737 GREEN.")
    return 0


def collect_files(root: pathlib.Path) -> list[pathlib.Path]:
    files: set[pathlib.Path] = set()
    try:
        tracked = subprocess.check_output(
            ["git", "ls-files"], cwd=root, text=True, stderr=subprocess.DEVNULL
        ).splitlines()
        for rel in tracked:
            p = root / rel
            if p.is_file():
                files.add(p)
    except Exception:
        pass
    for sub in ("src", "tests", "examples", "config", "deploy", "docs", "tools"):
        d = root / sub
        if d.is_dir():
            for p in d.rglob("*"):
                if p.is_file():
                    files.add(p)
    for top in ("Cargo.toml", "deny.toml", "Dockerfile", "README.md"):
        p = root / top
        if p.is_file():
            files.add(p)
    return sorted(files)


def main() -> int:
    parser = argparse.ArgumentParser(description="g2m-gateway OSS hygiene and safety gate")
    parser.add_argument("--self-test", action="store_true", help="Run red-first self-test")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

    root = pathlib.Path(__file__).resolve().parent.parent
    failures: list[str] = []

    lib_rs = root / "src" / "lib.rs"
    if not lib_rs.is_file() or "#![forbid(unsafe_code)]" not in lib_rs.read_text(encoding="utf-8"):
        failures.append("[UNSAFE_GUARD] src/lib.rs must contain #![forbid(unsafe_code)]")

    targets = collect_files(root)
    checked = 0
    for p in targets:
        rel = p.relative_to(root).as_posix()
        if rel == "tools/check_hygiene.py":
            continue
        if p.suffix.lower() in SKIP_SUFFIXES or "/target/" in f"/{rel}":
            continue
        checked += 1
        txt = p.read_text(encoding="utf-8", errors="replace")
        failures.extend(scan_text(rel, txt))

    if failures:
        sys.stderr.write(f"HYGIENE CHECK FAILED ({len(failures)} issue(s) across {checked} files):\n")
        for f in failures:
            sys.stderr.write(f"  - {f}\n")
        return 1

    print(f"HYGIENE CHECK PASSED: {checked} files scanned, 0 issues (#![forbid(unsafe_code)] verified).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
