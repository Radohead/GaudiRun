#!/usr/bin/env python3
"""W10-A static C++20 safety hardening gate with --self-test mutation verification.

Guards:
  1. Zero <regex> / std::regex / std::wregex / std::regex_search / std::regex_match /
     std::regex_replace / std::sregex_iterator in src/, include/, apps/ (excluding third_party/).
  2. include/g2m/expected.hpp exists, has no <string> or std::string, and asserts trivially_copyable.
  3. include/g2m/shm_coord.hpp excludes #include <hccl_types.h>.
  4. [[nodiscard]] coverage on high-risk control-plane and credit-returning declarations.
  5. Targeted legacy C/C++ hazard removals (sscanf, atoi, <regex> in direct_mme_internal.hpp).
  6. CMakeLists.txt exposes G2M_CPU_ONLY, G2M_SANITIZER, g2m_ops_core, and cpu_l0;
     tools/run_cpu_sanitizer_ci.sh exists.
  7. Optional --with-oss-hygiene delegates to tools/check_oss_hygiene.py --root <dir>.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

CPP_EXTS = {".h", ".hpp", ".hh", ".hxx", ".c", ".cc", ".cpp", ".cxx", ".ipp"}

FORBIDDEN_REGEX_RX = re.compile(
    r"<\s*regex\s*>|\bstd::(?:w?regex|regex_search|regex_match|regex_replace|sregex_iterator)\b"
)
STD_STRING_RX = re.compile(r"\bstd::string\b")
TRIVIALLY_COPYABLE_ASSERT_RX = re.compile(
    r"\bstatic_assert\s*\([^;]*trivially_copyable"
)
HCCL_TYPES_INCLUDE_RX = re.compile(r'#\s*include\s*[<"]hccl_types\.h[>"]')
REGEX_INCLUDE_RX = re.compile(r'#\s*include\s*[<"]regex[>"]')
SSCANF_RX = re.compile(r"\b(?:std::)?sscanf\b")
ATOI_RX = re.compile(r"\b(?:std::)?atoi\b")

REQUIRED_NODISCARD_FUNCS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "include/g2m/direct_mme.hpp",
        (
            "submit_pdma_d2h_devva_scatter",
            "submit_pdma_h2d_devva_scatter",
            "map_host_pcie",
        ),
    ),
    (
        "include/g2m/kv_pages.hpp",
        (
            "reserve_slot",
            "plan_ensure_slot",
            "page_of",
        ),
    ),
    (
        "include/g2m/kv_cache.hpp",
        (
            "borrow_prefill_stage",
            "borrow_solo_region",
        ),
    ),
    (
        "include/g2m/host_kv_storage.hpp",
        ("ensure_chunk_pcie_mapped",),
    ),
    (
        "include/g2m/ops/codegen.hpp",
        ("compile_codegen_vliw",),
    ),
    (
        "include/g2m/ops/kernel_cache.hpp",
        ("compile_or_get",),
    ),
)

REQUIRED_CMAKE_TOKENS: tuple[tuple[str, str], ...] = (
    ("G2M_CPU_ONLY", "option/variable G2M_CPU_ONLY"),
    ("G2M_SANITIZER", "option/variable G2M_SANITIZER"),
    ("g2m_ops_core", "pure-host target g2m_ops_core"),
    ("cpu_l0", "ctest label cpu_l0"),
)


def strip_cpp_comments(text: str) -> str:
    """Strip C/C++ line and block comments while preserving newlines and string literals."""
    out: list[str] = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        # Raw string literal: R"delim(...)delim"
        if ch == "R" and nxt == '"' and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")):
            j = text.find("(", i + 2)
            if j != -1:
                delim = text[i + 2 : j]
                if len(delim) <= 16 and not any(c in delim for c in " \t\r\n\\)"):
                    end_tok = ")" + delim + '"'
                    k = text.find(end_tok, j + 1)
                    if k != -1:
                        out.append(text[i : k + len(end_tok)])
                        i = k + len(end_tok)
                        continue
        # Line comment
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and text[i] != "\n":
                i += 1
            continue
        # Block comment
        if ch == "/" and nxt == "*":
            i += 2
            while i < n and not (text[i] == "*" and i + 1 < n and text[i + 1] == "/"):
                if text[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2 if i < n else 0
            continue
        # Regular string or char literal
        if ch in ('"', "'"):
            quote = ch
            out.append(ch)
            i += 1
            while i < n:
                c = text[i]
                out.append(c)
                if c == "\\" and i + 1 < n:
                    out.append(text[i + 1])
                    i += 2
                    continue
                i += 1
                if c == quote:
                    break
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def strip_cmake_comments(text: str) -> str:
    """Strip CMake '#' comments outside double-quoted strings."""
    lines: list[str] = []
    for line in text.splitlines():
        in_q = False
        buf: list[str] = []
        i = 0
        while i < len(line):
            c = line[i]
            if c == "\\" and in_q and i + 1 < len(line):
                buf.append(c)
                buf.append(line[i + 1])
                i += 2
                continue
            if c == '"':
                in_q = not in_q
                buf.append(c)
            elif c == "#" and not in_q:
                break
            else:
                buf.append(c)
            i += 1
        lines.append("".join(buf))
    return "\n".join(lines)


def _line_no(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def _find_nodiscard_missing(code: str, fn_name: str) -> tuple[int, list[int]]:
    """Return (decl_count, missing_line_numbers) for member/free declarations of fn_name."""
    lines = code.splitlines()
    # Match declarations at line start (optional access specifier prefix), rejecting calls/returns/assignments.
    decl_rx = re.compile(
        rf"^\s*(?:(?:public|private|protected)\s*:\s*)?"
        rf"(?P<prefix>(?:(?!\breturn\b)[^;={{}}()])*?)"
        rf"(?<![A-Za-z0-9_.:>])"
        rf"{re.escape(fn_name)}\s*\("
    )
    decl_count = 0
    missing: list[int] = []
    for idx, line in enumerate(lines):
        m = decl_rx.match(line)
        if not m:
            continue
        prefix = m.group("prefix").strip()
        if not prefix:
            # Bare call like `fn_name(x);` or constructor/destructor.
            continue
        if prefix.endswith((",", "!", "&&", "||", "+", "-", "*", "/", "?", ":")):
            # Pointer/reference return types like `int* fn(` end with `*` or `&` after a type name.
            if not re.search(r"[A-Za-z0-9_>]\s*[*&]+\s*$", prefix):
                continue
        if re.search(r"\b(?:if|while|for|switch|else|return|throw|sizeof|decltype)\b", prefix):
            continue
        if re.search(r"[A-Za-z0-9_>]\s*\.\s*$", prefix) or "->" in prefix:
            continue
        if not re.search(r"[A-Za-z0-9_>]", prefix):
            continue
        # Reject definitions/declarations whose line ends with ':' (label/bitfield) or bare `using`.
        if re.match(r"^(?:using|typedef|friend\s+class|class|struct)\b", prefix):
            continue
        decl_count += 1
        # Accept [[nodiscard]] or [[nodiscard("reason")]] on same line or immediately preceding attribute line(s).
        has_nd = "[[nodiscard" in prefix
        if not has_nd:
            attr_or_qual_rx = re.compile(
                r"^(?:\[\[[^\]]*\]\]|static|inline|virtual|constexpr|consteval|explicit|friend|template\s*<[^>]*>|\s)+$"
            )
            j = idx - 1
            while j >= 0:
                prev = lines[j].strip()
                if not prev:
                    j -= 1
                    continue
                if not attr_or_qual_rx.fullmatch(prev):
                    break
                if "[[nodiscard" in prev:
                    has_nd = True
                    break
                j -= 1
        if not has_nd:
            missing.append(idx + 1)
    return decl_count, missing


def iter_cpp_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for top in ("src", "include", "apps"):
        base = root / top
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            if not p.is_file() or p.suffix not in CPP_EXTS:
                continue
            rel_parts = p.relative_to(root).parts
            if "third_party" in rel_parts:
                continue
            files.append(p)
    return files


def audit_repo(root: Path, with_oss_hygiene: bool = False) -> list[str]:
    errors: list[str] = []

    # 1. Ban <regex> and std::regex family across src/, include/, apps/ (excluding third_party/).
    for p in iter_cpp_files(root):
        rel = p.relative_to(root).as_posix()
        code = strip_cpp_comments(p.read_text(encoding="utf-8", errors="replace"))
        for m in FORBIDDEN_REGEX_RX.finditer(code):
            errors.append(f"[guard1:regex] {rel}:{_line_no(code, m.start())}: forbidden `{m.group(0)}`")

    # 2. include/g2m/expected.hpp contract.
    exp_path = root / "include" / "g2m" / "expected.hpp"
    if not exp_path.is_file():
        errors.append("[guard2:expected] missing include/g2m/expected.hpp")
    else:
        exp_code = strip_cpp_comments(exp_path.read_text(encoding="utf-8", errors="replace"))
        if re.search(r"<\s*string\s*>", exp_code):
            errors.append("[guard2:expected] include/g2m/expected.hpp must not include <string>")
        if STD_STRING_RX.search(exp_code):
            errors.append("[guard2:expected] include/g2m/expected.hpp must not reference std::string")
        if not TRIVIALLY_COPYABLE_ASSERT_RX.search(exp_code):
            errors.append("[guard2:expected] include/g2m/expected.hpp missing trivially_copyable static_assert")

    # 3. include/g2m/shm_coord.hpp must not include <hccl_types.h>.
    shm_path = root / "include" / "g2m" / "shm_coord.hpp"
    if not shm_path.is_file():
        errors.append("[guard3:shm_coord] missing include/g2m/shm_coord.hpp")
    else:
        shm_code = strip_cpp_comments(shm_path.read_text(encoding="utf-8", errors="replace"))
        if HCCL_TYPES_INCLUDE_RX.search(shm_code):
            errors.append("[guard3:shm_coord] include/g2m/shm_coord.hpp must not #include <hccl_types.h>")

    # 4. [[nodiscard]] coverage on high-risk control-plane / credit declarations.
    for rel, funcs in REQUIRED_NODISCARD_FUNCS:
        fpath = root / rel
        if not fpath.is_file():
            errors.append(f"[guard4:nodiscard] missing {rel}")
            continue
        code = strip_cpp_comments(fpath.read_text(encoding="utf-8", errors="replace"))
        for fn in funcs:
            count, missing_lines = _find_nodiscard_missing(code, fn)
            if count == 0:
                errors.append(f"[guard4:nodiscard] {rel}: declaration for `{fn}` not found")
            elif missing_lines:
                lstr = ",".join(str(x) for x in missing_lines)
                errors.append(f"[guard4:nodiscard] {rel}:{lstr}: `{fn}` missing [[nodiscard]]")

    # 5. Targeted legacy C/C++ hazard removals.
    htr_path = root / "src" / "host_table_residency.cpp"
    if not htr_path.is_file():
        errors.append("[guard5:sscanf] missing src/host_table_residency.cpp")
    else:
        code = strip_cpp_comments(htr_path.read_text(encoding="utf-8", errors="replace"))
        for m in SSCANF_RX.finditer(code):
            errors.append(f"[guard5:sscanf] src/host_table_residency.cpp:{_line_no(code, m.start())}: forbidden `{m.group(0)}`")

    for rel in ("include/g2m/vision_client.hpp", "src/vision_img.cpp"):
        vp = root / rel
        if not vp.is_file():
            errors.append(f"[guard5:atoi] missing {rel}")
            continue
        code = strip_cpp_comments(vp.read_text(encoding="utf-8", errors="replace"))
        for m in ATOI_RX.finditer(code):
            errors.append(f"[guard5:atoi] {rel}:{_line_no(code, m.start())}: forbidden `{m.group(0)}`")

    dmi_path = root / "src" / "direct_mme_internal.hpp"
    if not dmi_path.is_file():
        errors.append("[guard5:regex_hdr] missing src/direct_mme_internal.hpp")
    else:
        code = strip_cpp_comments(dmi_path.read_text(encoding="utf-8", errors="replace"))
        if REGEX_INCLUDE_RX.search(code):
            errors.append("[guard5:regex_hdr] src/direct_mme_internal.hpp must not #include <regex>")

    # 6. CMake CPU-only / Sanitizer targets & CI script.
    cmake_path = root / "CMakeLists.txt"
    if not cmake_path.is_file():
        errors.append("[guard6:cmake] missing CMakeLists.txt")
    else:
        ccode = strip_cmake_comments(cmake_path.read_text(encoding="utf-8", errors="replace"))
        for tok, desc in REQUIRED_CMAKE_TOKENS:
            if not re.search(rf"\b{re.escape(tok)}\b", ccode):
                errors.append(f"[guard6:cmake] CMakeLists.txt missing {desc} (`{tok}`)")

    ci_script = root / "tools" / "run_cpu_sanitizer_ci.sh"
    if not ci_script.is_file() or ci_script.stat().st_size == 0:
        errors.append("[guard6:ci_script] missing or empty tools/run_cpu_sanitizer_ci.sh")

    # 7. Optional OSS hygiene gate delegation.
    if with_oss_hygiene:
        hyg = root / "tools" / "check_oss_hygiene.py"
        if not hyg.is_file():
            errors.append("[guard7:oss_hygiene] missing tools/check_oss_hygiene.py")
        else:
            res = subprocess.run(
                [sys.executable, str(hyg), "--root", str(root)],
                capture_output=True,
                text=True,
            )
            if res.returncode != 0:
                detail = (res.stdout + "\n" + res.stderr).strip().splitlines()
                tail = " | ".join(detail[-4:]) if detail else f"rc={res.returncode}"
                errors.append(f"[guard7:oss_hygiene] check_oss_hygiene.py failed: {tail}")

    return errors


def make_clean_fixture(root: Path) -> None:
    for d in ("include/g2m/ops", "src/third_party", "apps", "tools"):
        (root / d).mkdir(parents=True, exist_ok=True)

    (root / "include/g2m/expected.hpp").write_text(
        "#pragma once\n"
        "#include <string_view>\n"
        "#include <type_traits>\n"
        "// std::string and <string> in comments must be ignored.\n"
        "struct Error { int code; const char* ctx; std::string_view tag() const noexcept { return {}; } };\n"
        "static_assert(std::is_trivially_copyable_v<Error>);\n",
        encoding="utf-8",
    )
    (root / "include/g2m/shm_coord.hpp").write_text(
        "#pragma once\n"
        "/* #include <hccl_types.h> must be ignored in block comment */\n"
        "struct OpaqueHcclUid { unsigned char bytes[128]; };\n",
        encoding="utf-8",
    )
    (root / "include/g2m/direct_mme.hpp").write_text(
        "#pragma once\n"
        "struct DirectRuntime {\n"
        "  [[nodiscard]] uint32_t submit_pdma_d2h_devva_scatter(int x);\n"
        '  [[nodiscard("collect credits")]]\n'
        "  uint32_t submit_pdma_h2d_devva_scatter(int x);\n"
        "  [[nodiscard]] uint64_t map_host_pcie(void* p, size_t n);\n"
        "};\n",
        encoding="utf-8",
    )
    (root / "include/g2m/kv_pages.hpp").write_text(
        "#pragma once\n"
        "struct IdxPagePool {\n"
        "  [[nodiscard]] int32_t page_of(int s, int sl, int p) const noexcept;\n"
        "  [[nodiscard]] bool reserve_slot(int slot, int total_tokens) noexcept;\n"
        "  bool reserve(int slot, int total_tokens) noexcept { return reserve_slot(slot, total_tokens); }\n"
        "};\n"
        "struct PagedKvBlockPool {\n"
        "  [[nodiscard]] bool plan_ensure_slot(uint32_t s, uint32_t m, uint32_t g, int& out) const;\n"
        "  [[nodiscard]] bool reserve_slot(uint32_t slot, uint32_t total_tokens) noexcept;\n"
        "};\n",
        encoding="utf-8",
    )
    (root / "include/g2m/kv_cache.hpp").write_text(
        "#pragma once\n"
        "struct CompressedKvCache {\n"
        "  [[nodiscard]] bool borrow_prefill_stage(int rt, int st, int n, int s = -1);\n"
        "  [[nodiscard]]\n"
        "  bool borrow_solo_region(int rt, int st, int n = 1);\n"
        "};\n",
        encoding="utf-8",
    )
    (root / "include/g2m/host_kv_storage.hpp").write_text(
        "#pragma once\n"
        "struct HostKvChunkStorage {\n"
        "  [[nodiscard]] uint64_t ensure_chunk_pcie_mapped(int ci) { return 0; }\n"
        "};\n",
        encoding="utf-8",
    )
    (root / "include/g2m/ops/codegen.hpp").write_text(
        "#pragma once\n"
        "[[nodiscard]] std::vector<uint8_t> compile_codegen_vliw(int spec);\n",
        encoding="utf-8",
    )
    (root / "include/g2m/ops/kernel_cache.hpp").write_text(
        "#pragma once\n"
        "struct VliwKernelCache {\n"
        "  [[nodiscard]] uint64_t compile_or_get(int spec);\n"
        "};\n",
        encoding="utf-8",
    )
    (root / "src/direct_mme_internal.hpp").write_text(
        "#pragma once\n"
        "// #include <regex> removed\n"
        "/* std::regex_search in comment is ignored */\n"
        "int ok = 1;\n",
        encoding="utf-8",
    )
    (root / "src/host_table_residency.cpp").write_text(
        "// std::sscanf replaced with std::from_chars\n"
        "int parse_ok() { return 0; }\n",
        encoding="utf-8",
    )
    (root / "include/g2m/vision_client.hpp").write_text(
        "// std::atoi replaced with std::from_chars\n"
        "inline int status_ok() { return 200; }\n",
        encoding="utf-8",
    )
    (root / "src/vision_img.cpp").write_text(
        "/* std::atoi removed */\n"
        "int img_ok() { return 1; }\n",
        encoding="utf-8",
    )
    (root / "apps/server.cpp").write_text(
        'const char* msg = "http://example.invalid /* not comment */";\n'
        "int main() { return 0; }\n",
        encoding="utf-8",
    )
    (root / "src/third_party/vendored.cpp").write_text(
        "#include <regex>\n"
        "std::regex vendored_re;\n",
        encoding="utf-8",
    )
    (root / "CMakeLists.txt").write_text(
        "option(G2M_CPU_ONLY \"cpu\" OFF)\n"
        "set(G2M_SANITIZER \"OFF\" CACHE STRING \"san\")\n"
        "add_library(g2m_ops_core STATIC foo.cpp)\n"
        "set_tests_properties(t1 PROPERTIES LABELS \"cpu_l0\")\n",
        encoding="utf-8",
    )
    (root / "tools/run_cpu_sanitizer_ci.sh").write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")


def _replace_once(path: Path, old: str, new: str) -> None:
    txt = path.read_text(encoding="utf-8")
    assert old in txt, f"fixture missing {old!r} in {path}"
    path.write_text(txt.replace(old, new, 1), encoding="utf-8")


def run_self_test() -> int:
    failures = 0

    def expect_green(name: str, mutate_fn=None) -> None:
        nonlocal failures
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            make_clean_fixture(root)
            if mutate_fn is not None:
                mutate_fn(root)
            errs = audit_repo(root)
            ok = len(errs) == 0
            status = "PASS (GREEN)" if ok else "FAIL (FALSE RED)"
            print(f"[self-test] {name:36s}: {status}" + ("" if ok else f" | errs={errs}"))
            if not ok:
                failures += 1

    def expect_red(name: str, mutate_fn, substr: str) -> None:
        nonlocal failures
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            make_clean_fixture(root)
            mutate_fn(root)
            errs = audit_repo(root)
            ok = any(substr in e for e in errs)
            status = "PASS (RED caught)" if ok else "FAIL (MISSED)"
            print(f"[self-test] {name:36s}: {status} | errs={errs}")
            if not ok:
                failures += 1

    expect_green("clean_fixture_and_third_party")
    expect_green(
        "comments_and_raw_strings_ignored",
        lambda r: (r / "src/clean_comment.cpp").write_text(
            '// std::regex_match\n/* #include <regex> */\nconst char* r = R"tag(// std::sscanf)tag";\n',
            encoding="utf-8",
        ),
    )

    expect_red(
        "regex_include_src",
        lambda r: (r / "src/bad.cpp").write_text("#include <regex>\n", encoding="utf-8"),
        "[guard1:regex] src/bad.cpp",
    )
    expect_red(
        "regex_search_include",
        lambda r: (r / "include/g2m/bad.hpp").write_text("void f() { std::regex_search(a, b, c); }\n", encoding="utf-8"),
        "std::regex_search",
    )
    expect_red(
        "wregex_and_sregex_iterator_apps",
        lambda r: (r / "apps/bad.cpp").write_text("std::wregex w; std::sregex_iterator it;\n", encoding="utf-8"),
        "std::wregex",
    )
    expect_red(
        "regex_match_replace_src",
        lambda r: (r / "src/bad2.cpp").write_text("void f() { std::regex_match(x, y); std::regex_replace(a, b, c); }\n", encoding="utf-8"),
        "std::regex_replace",
    )
    expect_red(
        "expected_missing",
        lambda r: (r / "include/g2m/expected.hpp").unlink(),
        "missing include/g2m/expected.hpp",
    )
    expect_red(
        "expected_includes_string",
        lambda r: _replace_once(r / "include/g2m/expected.hpp", "#include <string_view>", "#include <string>"),
        "must not include <string>",
    )
    expect_red(
        "expected_uses_std_string",
        lambda r: _replace_once(r / "include/g2m/expected.hpp", "const char* ctx;", "std::string ctx;"),
        "must not reference std::string",
    )
    expect_red(
        "expected_missing_trivially_copyable",
        lambda r: _replace_once(
            r / "include/g2m/expected.hpp",
            "static_assert(std::is_trivially_copyable_v<Error>);",
            "",
        ),
        "missing trivially_copyable static_assert",
    )
    expect_red(
        "shm_coord_hccl_include",
        lambda r: _replace_once(
            r / "include/g2m/shm_coord.hpp",
            "#pragma once",
            "#pragma once\n#include <hccl_types.h>",
        ),
        "must not #include <hccl_types.h>",
    )
    expect_red(
        "nodiscard_d2h_scatter",
        lambda r: _replace_once(
            r / "include/g2m/direct_mme.hpp",
            "[[nodiscard]] uint32_t submit_pdma_d2h_devva_scatter",
            "uint32_t submit_pdma_d2h_devva_scatter",
        ),
        "submit_pdma_d2h_devva_scatter",
    )
    expect_red(
        "nodiscard_h2d_scatter",
        lambda r: _replace_once(
            r / "include/g2m/direct_mme.hpp",
            '[[nodiscard("collect credits")]]\n',
            "",
        ),
        "submit_pdma_h2d_devva_scatter",
    )
    expect_red(
        "nodiscard_map_host_pcie",
        lambda r: _replace_once(
            r / "include/g2m/direct_mme.hpp",
            "[[nodiscard]] uint64_t map_host_pcie",
            "uint64_t map_host_pcie",
        ),
        "map_host_pcie",
    )
    expect_red(
        "nodiscard_kv_pages_second_reserve",
        lambda r: _replace_once(
            r / "include/g2m/kv_pages.hpp",
            "[[nodiscard]] bool reserve_slot(uint32_t",
            "bool reserve_slot(uint32_t",
        ),
        "kv_pages.hpp:9: `reserve_slot` missing [[nodiscard]]",
    )
    expect_red(
        "nodiscard_kv_pages_plan_ensure_slot",
        lambda r: _replace_once(
            r / "include/g2m/kv_pages.hpp",
            "[[nodiscard]] bool plan_ensure_slot",
            "bool plan_ensure_slot",
        ),
        "plan_ensure_slot",
    )
    expect_red(
        "nodiscard_kv_pages_page_of",
        lambda r: _replace_once(
            r / "include/g2m/kv_pages.hpp",
            "[[nodiscard]] int32_t page_of",
            "int32_t page_of",
        ),
        "page_of",
    )
    expect_red(
        "nodiscard_borrow_prefill_stage",
        lambda r: _replace_once(
            r / "include/g2m/kv_cache.hpp",
            "[[nodiscard]] bool borrow_prefill_stage",
            "bool borrow_prefill_stage",
        ),
        "borrow_prefill_stage",
    )
    expect_red(
        "nodiscard_borrow_solo_region",
        lambda r: _replace_once(
            r / "include/g2m/kv_cache.hpp",
            "[[nodiscard]]\n  bool borrow_solo_region",
            "bool borrow_solo_region",
        ),
        "borrow_solo_region",
    )
    expect_red(
        "nodiscard_ensure_chunk_pcie_mapped",
        lambda r: _replace_once(
            r / "include/g2m/host_kv_storage.hpp",
            "[[nodiscard]] uint64_t ensure_chunk_pcie_mapped",
            "uint64_t ensure_chunk_pcie_mapped",
        ),
        "ensure_chunk_pcie_mapped",
    )
    expect_red(
        "nodiscard_compile_codegen_vliw",
        lambda r: _replace_once(
            r / "include/g2m/ops/codegen.hpp",
            "[[nodiscard]] std::vector<uint8_t> compile_codegen_vliw",
            "std::vector<uint8_t> compile_codegen_vliw",
        ),
        "compile_codegen_vliw",
    )
    expect_red(
        "nodiscard_compile_or_get",
        lambda r: _replace_once(
            r / "include/g2m/ops/kernel_cache.hpp",
            "[[nodiscard]] uint64_t compile_or_get",
            "uint64_t compile_or_get",
        ),
        "compile_or_get",
    )
    expect_red(
        "host_table_residency_sscanf",
        lambda r: (r / "src/host_table_residency.cpp").write_text("int f() { return std::sscanf(a, b); }\n", encoding="utf-8"),
        "[guard5:sscanf]",
    )
    expect_red(
        "vision_client_atoi",
        lambda r: (r / "include/g2m/vision_client.hpp").write_text("int f() { return std::atoi(s); }\n", encoding="utf-8"),
        "[guard5:atoi] include/g2m/vision_client.hpp",
    )
    expect_red(
        "vision_img_atoi",
        lambda r: (r / "src/vision_img.cpp").write_text("int f() { return std::atoi(s); }\n", encoding="utf-8"),
        "[guard5:atoi] src/vision_img.cpp",
    )
    expect_red(
        "direct_mme_internal_regex",
        lambda r: (r / "src/direct_mme_internal.hpp").write_text("#include <regex>\n", encoding="utf-8"),
        "[guard5:regex_hdr]",
    )
    expect_red(
        "cmake_missing_cpu_only",
        lambda r: _replace_once(r / "CMakeLists.txt", "G2M_CPU_ONLY", "G2M_OTHER"),
        "missing option/variable G2M_CPU_ONLY",
    )
    expect_red(
        "cmake_missing_sanitizer",
        lambda r: _replace_once(r / "CMakeLists.txt", "G2M_SANITIZER", "G2M_SAN_X"),
        "missing option/variable G2M_SANITIZER",
    )
    expect_red(
        "cmake_missing_ops_core",
        lambda r: _replace_once(r / "CMakeLists.txt", "g2m_ops_core", "g2m_ops_other"),
        "missing pure-host target g2m_ops_core",
    )
    expect_red(
        "cmake_missing_cpu_l0",
        lambda r: _replace_once(r / "CMakeLists.txt", "cpu_l0", "other_label"),
        "missing ctest label cpu_l0",
    )
    expect_red(
        "cmake_token_in_comment_only",
        lambda r: _replace_once(r / "CMakeLists.txt", 'option(G2M_CPU_ONLY "cpu" OFF)', '# G2M_CPU_ONLY'),
        "missing option/variable G2M_CPU_ONLY",
    )
    expect_red(
        "missing_ci_script",
        lambda r: (r / "tools/run_cpu_sanitizer_ci.sh").unlink(),
        "missing or empty tools/run_cpu_sanitizer_ci.sh",
    )

    print(f"[self-test] summary: failures={failures}")
    return 0 if failures == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="W10-A C++20 safety hardening static guard")
    ap.add_argument("--root", default=".", help="Repository root directory")
    ap.add_argument("--self-test", action="store_true", help="Run red-then-green mutation self-test")
    ap.add_argument(
        "--with-oss-hygiene",
        action="store_true",
        help="Also run tools/check_oss_hygiene.py --root <dir>",
    )
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    root = Path(args.root).resolve()
    errors = audit_repo(root, with_oss_hygiene=args.with_oss_hygiene)
    if errors:
        print(f"[FAIL] W10-A safety guard violations ({len(errors)}):")
        for e in errors:
            print(f"  - {e}")
        return 1
    print("[PASS] W10-A C++20 safety guards passed (0 violations).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
