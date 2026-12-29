#!/usr/bin/env python3
"""Fail-closed SPDX license checker over `cargo metadata --format-version 1`.

Zero external dependencies. Evaluates SPDX expressions with parentheses, OR, and AND.
Supports `--metadata-json <path>` for deterministic red->green self-tests.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ALLOWED_LICENSES = frozenset(
    {
        "Apache-2.0",
        "Apache-2.0 WITH LLVM-exception",
        "MIT",
        "MIT-0",
        "ISC",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "Unicode-3.0",
        "Unicode-DFS-2016",
        "Zlib",
        "CC0-1.0",
        "BSL-1.0",  # Boost Software License is permissive, distinct from Business Source License
    }
)

FORBIDDEN_SUBSTRINGS = (
    "GPL",
    "AGPL",
    "LGPL",
    "SSPL",
    "BUSL",
    "MPL",
)

TOKEN_RE = re.compile(r"\(|\)|[^\s()]+")


def tokenize(expr: str) -> list[str]:
    # Normalize legacy "/" used by some crates as SPDX OR (e.g. "MIT/Apache-2.0")
    normalized = expr.replace("/", " OR ")
    return TOKEN_RE.findall(normalized)


class SpdxParser:
    def __init__(self, tokens: list[str]) -> None:
        self.tokens = tokens
        self.pos = 0

    def peek(self) -> str | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def consume(self) -> str:
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def parse(self) -> bool:
        if not self.tokens:
            return False
        res = self.parse_or()
        if self.pos != len(self.tokens):
            raise ValueError(f"unexpected trailing token: {self.tokens[self.pos]!r}")
        return res

    def parse_or(self) -> bool:
        left = self.parse_and()
        while self.peek() and self.peek().upper() == "OR":
            self.consume()
            right = self.parse_and()
            left = left or right
        return left

    def parse_and(self) -> bool:
        left = self.parse_primary()
        while self.peek() and self.peek().upper() == "AND":
            self.consume()
            right = self.parse_primary()
            left = left and right
        return left

    def parse_primary(self) -> bool:
        tok = self.peek()
        if tok is None:
            raise ValueError("unexpected end of SPDX expression")
        if tok == "(":
            self.consume()
            val = self.parse_or()
            if self.peek() != ")":
                raise ValueError("missing closing parenthesis")
            self.consume()
            return val
        if tok == ")":
            raise ValueError("unexpected closing parenthesis")
        ident = self.consume()
        # Handle "Apache-2.0 WITH LLVM-exception"
        if self.peek() and self.peek().upper() == "WITH":
            self.consume()
            exc = self.consume()
            full = f"{ident} WITH {exc}"
            return full in ALLOWED_LICENSES
        return ident in ALLOWED_LICENSES


def is_expression_allowed(expr: str | None) -> bool:
    if not expr or not expr.strip():
        return False
    try:
        return SpdxParser(tokenize(expr.strip())).parse()
    except ValueError:
        return False


def has_only_forbidden(expr: str | None) -> bool:
    if not expr:
        return True
    upper = expr.upper()
    return any(tok in upper for tok in FORBIDDEN_SUBSTRINGS) and not is_expression_allowed(expr)


def load_metadata(path: Path | None, manifest_dir: Path) -> dict[str, Any]:
    if path is not None:
        return json.loads(path.read_text(encoding="utf-8"))
    proc = subprocess.run(
        ["cargo", "metadata", "--format-version", "1"],
        cwd=manifest_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        sys.stderr.write(f"cargo metadata failed (rc={proc.returncode}):\n{proc.stderr}\n")
        sys.exit(2)
    return json.loads(proc.stdout)


def main() -> int:
    parser = argparse.ArgumentParser(description="Check Cargo dependency licenses against permissive allowlist")
    parser.add_argument("--metadata-json", type=Path, default=None, help="Read pre-generated cargo metadata JSON")
    parser.add_argument("--manifest-dir", type=Path, default=Path(__file__).resolve().parent.parent)
    args = parser.parse_args()

    meta = load_metadata(args.metadata_json, args.manifest_dir)
    packages = meta.get("packages", [])
    if not packages:
        sys.stderr.write("ERROR: cargo metadata returned zero packages\n")
        return 1

    violations: list[str] = []
    counts: Counter[str] = Counter()

    for pkg in packages:
        name = pkg.get("name", "<unknown>")
        version = pkg.get("version", "<unknown>")
        lic = pkg.get("license")
        lic_file = pkg.get("license_file")
        if is_expression_allowed(lic):
            counts[str(lic)] += 1
            continue
        if lic is None and lic_file:
            # Explicit license file without SPDX tag fails closed unless manually audited
            violations.append(f"{name} {version}: missing SPDX license (license_file={lic_file})")
            continue
        reason = "forbidden/copyleft" if has_only_forbidden(lic) else "unrecognized/non-allowlisted"
        violations.append(f"{name} {version}: license={lic!r} ({reason})")

    print(f"Checked {len(packages)} packages across {len(counts)} distinct SPDX expressions.")
    for expr, cnt in counts.most_common():
        print(f"  {cnt:3d}  {expr}")

    if violations:
        sys.stderr.write(f"\nLICENSE CHECK FAILED ({len(violations)} violation(s)):\n")
        for v in violations:
            sys.stderr.write(f"  - {v}\n")
        return 1

    print("LICENSE CHECK PASSED: 0 violations (all packages strictly permissive).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
