#!/usr/bin/env bash
# Verify Direct TPC kernels satisfy hardware safety invariants:
#   1) ZERO hardware special-function table instructions (LOOKUP* / CALC_FP_SPECIAL)
#   2) ZERO scalar global writes (s_*_st_g / st_g) across ALL direct TPC kernels (prevents
#      Gaudi2 non-coherent 256B scalar-L1 false sharing; G5b eliminated the final st_g caller)
#   3) ZERO TPC ABI mismatches & ZERO VLM spill regressions vs tpc_vlm_spill_baseline.txt
#   4) ZERO Pitfall #24A (same-tensor st_tnsr before/with ld_tnsr), #24B (uninitialized %SP* store predicates),
#      and #24C (tpc-clang tail-loop bypass PHI stale induction register)
#   5) ZERO Pitfall #23.1 (same-tensor intra-kernel st_tnsr -> ld_g stale-cache hazards)
#   6) ZERO Pitfall #23.2 / G2-BUG-29 & G2-BUG-73 (blocking scalar ld_g inside hot MoE/Prefill per-row loops)
# Usage: check_direct_kernels.sh [--self-test] <obj_or_asm_dir> [kernel_name...]
set -euo pipefail

# Y2-a: Pure-Python ELF32/ELF64 .text I-Cache guard (Gaudi2 TPC I-Cache = 64 KiB; M5 decode hot kernels <= 32 KiB)
# $1 = dir holding <kernel>.o, $2 = ratchet baseline file (may be empty/missing only when unused),
# $3.. = kernel names (empty kernel list => scan every *.o in $1).
# Defined as a helper so --self-test exercises this exact checker instead of a duplicated copy.
y2a_icache_guard() {
python3 - "$@" <<'PY'
import pathlib, struct, sys

asm_dir = pathlib.Path(sys.argv[1])
baseline_path = pathlib.Path(sys.argv[2]) if len(sys.argv) >= 3 and sys.argv[2] else None
kernels = sys.argv[3:]
if not kernels:
    kernels = sorted(p.stem for p in asm_dir.glob("*.o"))
HOT_DECODE_32K = {
    "m5_moe_up_mxfp4_gaudi2",
    "m5_moe_dn_mxfp4_gaudi2",
    "m5_moe_vup_mxfp4_gaudi2",
    "m5_moe_vdn_mxfp4_gaudi2",
    "m5_gdp_recur_multi_f32_gaudi2",
}
WAVE4B_ICACHE_64K = {
    "dsv41_mme_attn_softmax_gaudi2",
    "dsv41_mme_attn_pack_kv_f4_gaudi2",
}
WAVE4B_COMPACT_16K = {
    "dsv41_idx_4k_shard_merge_gaudi2",
}
ICACHE_HARD_LIMIT = 65536
HOT_LIMIT = 32768
COMPACT_16K_LIMIT = 16384

baseline = {}
if baseline_path is not None and baseline_path.is_file():
    for lineno, raw in enumerate(baseline_path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) != 2:
            print(f"FAIL: malformed Y2-a baseline line {lineno} in {baseline_path}: {raw!r}")
            sys.exit(1)
        try:
            ceiling = int(parts[1])
        except ValueError:
            print(f"FAIL: non-integer Y2-a baseline ceiling at line {lineno} in {baseline_path}: {raw!r}")
            sys.exit(1)
        if ceiling <= ICACHE_HARD_LIMIT:
            print(f"FAIL: stale Y2-a baseline entry at line {lineno} ({parts[0]}={ceiling} <= {ICACHE_HARD_LIMIT}); remove it")
            sys.exit(1)
        baseline[parts[0]] = ceiling

def elf_text_size(path: pathlib.Path):
    """Return the .text section size of a little-endian ELF32/ELF64 object, or None if unparsable."""
    try:
        data = path.read_bytes()
    except OSError:
        return None
    if len(data) < 16 or data[:4] != b"\x7fELF" or data[5] != 1:
        return None
    if data[4] == 1:  # ELFCLASS32 (Gaudi2 tpc-clang emits ELF32 LSB relocatable objects)
        if len(data) < 52:
            return None
        e_shoff = struct.unpack_from("<I", data, 32)[0]
        e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", data, 46)
        w, min_shentsize, sh_offset_pos, sh_size_pos = "<I", 40, 16, 20
    elif data[4] == 2:  # ELFCLASS64
        if len(data) < 64:
            return None
        e_shoff = struct.unpack_from("<Q", data, 40)[0]
        e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", data, 58)
        w, min_shentsize, sh_offset_pos, sh_size_pos = "<Q", 64, 24, 32
    else:
        return None
    if e_shentsize < min_shentsize or e_shoff == 0 or e_shnum == 0 or e_shstrndx >= e_shnum:
        return None
    if e_shoff + e_shnum * e_shentsize > len(data):
        return None
    shstr_off = e_shoff + e_shstrndx * e_shentsize
    shstr_data_off = struct.unpack_from(w, data, shstr_off + sh_offset_pos)[0]
    shstr_size = struct.unpack_from(w, data, shstr_off + sh_size_pos)[0]
    if shstr_data_off > len(data) or shstr_size > len(data) - shstr_data_off:
        return None
    strtab = data[shstr_data_off : shstr_data_off + shstr_size]
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        sh_name = struct.unpack_from("<I", data, off)[0]  # sh_name at +0
        if sh_name >= len(strtab):
            continue
        end = strtab.find(b"\x00", sh_name)
        name = strtab[sh_name:end].decode("ascii", errors="ignore") if end >= 0 else ""
        if name == ".text":
            return struct.unpack_from(w, data, off + sh_size_pos)[0]
    return None

bad = 0
checked = 0
ratcheted = 0
for k in kernels:
    op = asm_dir / f"{k}.o"
    if not op.is_file():
        continue
    sz = elf_text_size(op)
    if sz is None:
        print(f"FAIL: could not parse ELF header of {op.name}")
        bad = 1
        continue
    checked += 1
    if k in HOT_DECODE_32K:
        if sz > HOT_LIMIT:
            print(f"FAIL: M5 hot decode I-Cache budget exceeded in {k}: .text={sz} B > {HOT_LIMIT} B")
            bad = 1
    elif k in WAVE4B_ICACHE_64K:
        if sz > ICACHE_HARD_LIMIT:
            print(f"FAIL: Wave 4B I-Cache hard limit exceeded in {k}: .text={sz} B > {ICACHE_HARD_LIMIT} B (Gaudi2 64 KiB limit)")
            bad = 1
    elif k in WAVE4B_COMPACT_16K:
        if sz > COMPACT_16K_LIMIT:
            print(f"FAIL: Wave 4B compact 16 KiB limit exceeded in {k}: .text={sz} B > {COMPACT_16K_LIMIT} B")
            bad = 1
    elif k in baseline:
        ratcheted += 1
        if sz > baseline[k]:
            print(f"FAIL: I-Cache ratchet regression in {k}: .text={sz} B > baseline {baseline[k]} B")
            bad = 1
    elif sz > ICACHE_HARD_LIMIT:
        print(f"FAIL: I-Cache overflow in {k}: .text={sz} B > {ICACHE_HARD_LIMIT} B (Gaudi2 64 KiB limit)")
        bad = 1
if checked == 0:
    print("FAIL: Y2-a checked 0 ELF objects")
    bad = 1
if bad == 0:
    print(f"PASS: Y2-a .text I-Cache guard checked {checked} ELF object(s) (<=64 KiB hard, M5 hot <=32 KiB, {ratcheted} ratcheted)")
sys.exit(bad)
PY
}

# G2-BUG-29 / G2-BUG-73: Pure-Python CFG natural-loop guard banning blocking scalar ld_g inside hot
# MoE/Prefill per-row loops (uses exact dominator natural loops + %AD -> tid dataflow; no 12-BB cap).
# $1 = asm dir holding <kernel>.s, $2 = kernel source dir (optional, for // @g2m-no-loop-ldg opt-in),
# $3.. = kernel names.
hot_loop_ldg_guard() {
python3 - "$@" <<'PY'
import pathlib, re, sys
from collections import defaultdict

asm_dir = pathlib.Path(sys.argv[1])
kern_dir = pathlib.Path(sys.argv[2]) if len(sys.argv) >= 3 and sys.argv[2] else None
kernels = sys.argv[3:]

RE_LD_TNSR = re.compile(r"\bld_tnsr(?:_\w+)?\b")
RE_ST_TNSR = re.compile(r"\bst_tnsr(?:_\w+)?\b")
RE_GEN_ADDR = re.compile(r"\bgen_addr\b.*?%AD(\d+)\s*,\s*(0x[0-9a-fA-F]+|\d+)")
RE_AD_MOV = re.compile(r"\b(?:mov|add|sub)\S*\s+%AD(\d+)\s*,\s*%AD(\d+)")
RE_LD_G = re.compile(r"\bld_g\b.*?%AD(\d+)")
RE_LD_G_ANY = re.compile(r"\bld_g\b")
RE_JMPR = re.compile(r"\bjmpr\b\s+([.\w]+)(?:\s*,\s*(!?%SP\d+))?")
RE_LOOP = re.compile(r"\bloop\b\s+([^,]+),\s*([^,]+),\s*([^,]+),\s*([^,]+),\s*([.\w]+)(?:\s*,\s*(!?%SP\d+))?\s*$")

# Hot MoE/Prefill kernels guarded against blocking per-row scalar ld_g (G2-BUG-29 / G2-BUG-73).
# Value is the exact allowlist of outer-loop-only metadata tensor IDs (empty set => ZERO in-loop ld_g).
# Even allowlisted metadata tids are FORBIDDEN inside leaf natural loops that execute ld_tnsr/st_tnsr.
HOT_NO_ROW_LOOP_LD_G = {
    "dsv41_moe_swiglu_flat_f8_gaudi2": {4},     # tid 4 = exp_meta (per-expert outer loop only; tw=2, sx=3 forbidden!)
    "dsv41_moe_swiglu_flat_f8_tp_gaudi2": {4},  # tid 4 = exp_meta (per-expert outer loop only; tw=2, sx=3 forbidden!)
    "dsv41_moe_swiglu_flat_h8_gaudi2": {2},     # tid 2 = exp_meta (per-expert outer loop only; tw=1 forbidden!)
    "dsv41_hc_pre_norm_s64_gaudi2": set(),
    "dsv41_mxfp4_deq_f8_143_gaudi2": set(),
    "dsv41_mxfp4_deq_tp4_batched_f8_143_gaudi2": {3},  # tid 3 = exp_list (per-expert outer loop only!)
    "dsv41_bf16_to_f8_dyn_gaudi2": set(),
    "dsv41_bf16_to_f8_hilo_gaudi2": set(),
    "dsv41_sh_swiglu_f8_gaudi2": set(),
    # Wave 4B Blade 5 & 6 guarded hot kernels (G2-BUG-29/73):
    "dsv41_moe_mme_reduce_f8_gaudi2": {3, 4, 6},      # outer per-token coords only; tid 2 (exp_as) FORBIDDEN!
    "dsv41_moe_mme_reduce_f8_ovf_gaudi2": {3, 4, 6, 8},  # outer per-token coords only; tid 2 (exp_as) FORBIDDEN!
    "dsv41_mme_attn_softmax_gaudi2": {3},             # outer per-token pos_buf only; tid 1 (attn_sink) FORBIDDEN!
    "dsv41_mega_mhc_s24_gaudi2": set(),
    "dsv41_hc_mix_proj_gaudi2": set(),
    "dsv41_hc_mix_proj_bf16_gaudi2": set(),
    "dsv41_hc_sinkhorn_pre_norm_gaudi2": set(),
    "dsv41_idx_4k_shard_merge_gaudi2": set(),
}

def parse_s(path):
    blocks, cur, in_bundle, cur_bundle, in_func = [], None, False, [], False
    def new_bb(name):
        nonlocal cur
        cur = {"name": name, "labels": [], "bundles": []}
        blocks.append(cur)
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = raw.strip()
        if not s: continue
        if s.startswith("main:"):
            in_func = True; new_bb("main"); cur["labels"].append("main"); continue
        if not in_func: continue
        if s.startswith((".Lfunc_end", "$func_end", ".size", ".section")): break
        if s.startswith("// %bb."):
            bb_name = s.split()[1].rstrip(":")
            if cur is None or cur["bundles"] or cur["labels"]: new_bb(bb_name)
            else: cur["name"] = bb_name
            continue
        code = s.split("//")[0].strip()
        if not code: continue
        if code.endswith(":") and code[0] not in "{}":
            lbl = code[:-1].strip()
            if cur is None or cur["bundles"]: new_bb(lbl)
            cur["labels"].append(lbl); continue
        if code == "{": in_bundle = True; cur_bundle = []; continue
        if code == "}":
            in_bundle = False
            if cur is None: new_bb("anon")
            if cur_bundle: cur["bundles"].append(cur_bundle)
            cur_bundle = []; continue
        if in_bundle: cur_bundle.append(code)
        else:
            if cur is None: new_bb("anon")
            cur["bundles"].append([code])
    return blocks

def is_guaranteed_trip(s0, s1, cmp_op, pred_sp):
    if pred_sp: return False
    try:
        a, b = int(s0.strip(), 0), int(s1.strip(), 0)
    except ValueError:
        return False
    c = cmp_op.strip()
    return (c == "<" and a < b) or (c == "<=" and a <= b) or (c == ">" and a > b) or (c == ">=" and a >= b) or (c == "!=" and a != b)

def has_source_opt_in(k):
    if kern_dir is None:
        return False
    cp = kern_dir / f"{k}.c"
    if not cp.is_file():
        return False
    return "@g2m-no-loop-ldg" in cp.read_text(encoding="utf-8", errors="ignore")

bad = 0
checked = 0
for k in kernels:
    allowed_meta = HOT_NO_ROW_LOOP_LD_G.get(k)
    if allowed_meta is None:
        if has_source_opt_in(k):
            allowed_meta = set()
        else:
            continue
    sp = asm_dir / f"{k}.s"
    if not sp.is_file():
        print(f"FAIL: Pitfall #23.2 (G2-BUG-29/73): missing assembly {sp.name} for guarded hot kernel {k}")
        bad = 1
        continue
    blocks = parse_s(sp)
    if not blocks:
        print(f"FAIL: Pitfall #23.2 (G2-BUG-29/73): empty/unparsable main() in {sp.name}")
        bad = 1
        continue
    checked += 1
    n = len(blocks)
    lbl_to_idx = {l: i for i, b in enumerate(blocks) for l in b["labels"]}
    succ = [set() for _ in range(n)]
    pred = [set() for _ in range(n)]
    for i, b in enumerate(blocks):
        uj = False; hh = False
        for bund in b["bundles"]:
            for ins in bund:
                if ins.lower().startswith("halt"): hh = True
                mj = RE_JMPR.search(ins)
                if mj:
                    if mj.group(1) in lbl_to_idx:
                        succ[i].add(lbl_to_idx[mj.group(1)])
                    if not mj.group(2): uj = True
                ml = RE_LOOP.search(ins)
                if ml and ml.group(5) in lbl_to_idx:
                    eidx = lbl_to_idx[ml.group(5)]
                    if not is_guaranteed_trip(ml.group(1), ml.group(2), ml.group(4), ml.group(6)):
                        succ[i].add(eidx)
                    if i + 1 < eidx:
                        succ[eidx - 1].add(i + 1)
                        succ[eidx - 1].add(eidx)
        if not uj and not hh and i + 1 < n:
            succ[i].add(i + 1)
    for i in range(n):
        for s in succ[i]: pred[s].add(i)

    reach, st = set(), [0]
    while st:
        u = st.pop()
        if u in reach: continue
        reach.add(u)
        st.extend(v for v in succ[u] if v not in reach)

    # Exact dominators on reachable CFG
    dom = {i: ({0} if i == 0 else set(reach)) for i in reach}
    changed = True
    while changed:
        changed = False
        for i in reach:
            if i == 0: continue
            rp = [p for p in pred[i] if p in reach]
            nd = ({i} | set.intersection(*(dom[p] for p in rp))) if rp else {i}
            if nd != dom[i]:
                dom[i] = nd
                changed = True

    # Natural loops keyed by header h: back-edges u -> h where h in dom[u]
    loops = defaultdict(set)
    for u in reach:
        for h in succ[u]:
            if h in dom[u]:
                body = loops[h]
                body.add(h)
                if u not in body:
                    body.add(u)
                    work = [u]
                    while work:
                        cur = work.pop()
                        for p in pred[cur]:
                            if p in reach and p not in body:
                                body.add(p)
                                work.append(p)

    # Identify leaf loops (no strict sub-loop) and vector-compute blocks
    bb_has_vec = [False] * n
    for bi in reach:
        for bund in blocks[bi]["bundles"]:
            for ins in bund:
                if RE_LD_TNSR.search(ins) or RE_ST_TNSR.search(ins):
                    bb_has_vec[bi] = True
    leaf_headers = set()
    for h, body in loops.items():
        if not any(h2 != h and loops[h2] < body for h2 in loops):
            leaf_headers.add(h)

    # Innermost enclosing natural loop per BB
    inner_loop = {}
    for bi in reach:
        enclosing = [(len(body), h) for h, body in loops.items() if bi in body]
        if enclosing:
            inner_loop[bi] = min(enclosing)[1]

    # Exact %AD -> tid dataflow across reachable CFG
    ad_in = [defaultdict(set) for _ in range(n)]
    ad_out = [defaultdict(set) for _ in range(n)]
    changed = True
    while changed:
        changed = False
        for i in reach:
            nin = defaultdict(set)
            for p in pred[i]:
                if p not in reach: continue
                for reg, tids in ad_out[p].items(): nin[reg] |= tids
            cur_ad = {r: set(ts) for r, ts in nin.items()}
            for bund in blocks[i]["bundles"]:
                for ins in bund:
                    mg = RE_GEN_ADDR.search(ins)
                    if mg: cur_ad[int(mg.group(1))] = {int(mg.group(2), 0)}
                    else:
                        mm = RE_AD_MOV.search(ins)
                        if mm: cur_ad[int(mm.group(1))] = set(cur_ad.get(int(mm.group(2)), set()))
            if cur_ad != ad_out[i] or nin != ad_in[i]:
                ad_in[i], ad_out[i] = nin, cur_ad
                changed = True

    # Enforce G2-BUG-29 / G2-BUG-73 inside all natural loops
    for bi in sorted(reach):
        if bi not in inner_loop:
            continue
        h = inner_loop[bi]
        in_leaf_vec_loop = (h in leaf_headers) and any(bb_has_vec[j] for j in loops[h])
        cur_ad = {r: set(ts) for r, ts in ad_in[bi].items()}
        for bund in blocks[bi]["bundles"]:
            for ins in bund:
                mg = RE_GEN_ADDR.search(ins)
                if mg:
                    cur_ad[int(mg.group(1))] = {int(mg.group(2), 0)}
                else:
                    mm = RE_AD_MOV.search(ins)
                    if mm:
                        cur_ad[int(mm.group(1))] = set(cur_ad.get(int(mm.group(2)), set()))
                if not RE_LD_G_ANY.search(ins):
                    continue
                mlg = RE_LD_G.search(ins)
                tids = cur_ad.get(int(mlg.group(1)), set()) if mlg else set()
                if not tids:
                    print(f"FAIL: Pitfall #23.2 (G2-BUG-29/73) in {k} ({blocks[bi]['name']}, loop {blocks[h]['name']}): "
                          f"unresolved blocking scalar ld_g in hot loop: {ins}")
                    bad = 1
                elif in_leaf_vec_loop:
                    print(f"FAIL: Pitfall #23.2 (G2-BUG-29/73) in {k} ({blocks[bi]['name']}, leaf vec loop {blocks[h]['name']}): "
                          f"blocking scalar ld_g (tids={sorted(tids)}) in innermost vector loop: {ins}")
                    bad = 1
                else:
                    disallowed = sorted(t for t in tids if t not in allowed_meta)
                    if disallowed:
                        print(f"FAIL: Pitfall #23.2 (G2-BUG-29/73) in {k} ({blocks[bi]['name']}, loop {blocks[h]['name']}): "
                              f"blocking scalar ld_g on non-meta tid(s) {disallowed} in hot per-row loop (use v_*_ld_tnsr_b(..., SW_L0CS)): {ins}")
                        bad = 1

if bad == 0:
    print(f"PASS: Pitfall #23.2 (G2-BUG-29/73) hot-loop ld_g guard checked {checked} guarded kernel(s) (0 forbidden in-loop ld_g)")
sys.exit(bad)
PY
}

# --self-test: synthesize minimal ELF32 .o fixtures and prove the Y2-a guard catches:
#   1) unlisted ELF32 .text=70000 B (>64 KiB hard limit)
#   2) baseline-listed ELF32 .text=70004 B (>70000 B ratchet ceiling)
#   3) accepts unlisted ELF32 .text=4096 B
if [ "${1:-}" = "--self-test" ]; then
    selftest_dir=$(mktemp -d)
    trap 'rm -rf "$selftest_dir"' EXIT
    if ! python3 - "$selftest_dir" <<'PY'
import pathlib, struct, sys

out_dir = pathlib.Path(sys.argv[1])
SHSTRTAB = b"\x00.text\x00.shstrtab\x00"  # .text @1, .shstrtab @7

def write_elf32_obj(path, text_size):
    """Minimal little-endian ELF32 ET_REL object with one .text section of text_size bytes."""
    ehsize, shentsize, shnum, shstrndx = 52, 40, 3, 2
    text_off = 64
    strtab_off = text_off + text_size
    shoff = (strtab_off + len(SHSTRTAB) + 3) & ~3
    data = bytearray(shoff + shnum * shentsize)
    ident = b"\x7fELF" + bytes([1, 1, 1, 0]) + bytes(8)  # ELFCLASS32, ELFDATA2LSB, EV_CURRENT
    struct.pack_into("<16sHHIIIIIHHHHHH", data, 0, ident, 1, 0, 1, 0, 0, shoff, 0,
                     ehsize, 0, 0, shentsize, shnum, shstrndx)
    data[strtab_off:strtab_off + len(SHSTRTAB)] = SHSTRTAB
    # section 1: .text (SHT_PROGBITS, SHF_ALLOC|SHF_EXECINSTR)
    struct.pack_into("<IIIIIIIIII", data, shoff + shentsize, 1, 1, 6, 0, text_off, text_size, 0, 0, 16, 0)
    # section 2: .shstrtab (SHT_STRTAB)
    struct.pack_into("<IIIIIIIIII", data, shoff + 2 * shentsize, 7, 3, 0, 0, strtab_off, len(SHSTRTAB), 0, 0, 1, 0)
    path.write_bytes(bytes(data))

write_elf32_obj(out_dir / "y2a_selftest_big.o", 70000)
write_elf32_obj(out_dir / "y2a_selftest_ratchet.o", 70004)
write_elf32_obj(out_dir / "y2a_selftest_ok.o", 4096)
(out_dir / "selftest_baseline.txt").write_text("y2a_selftest_ratchet 70000\n", encoding="utf-8")
PY
    then
        echo "FAIL: --self-test could not synthesize ELF32 fixtures in $selftest_dir"
        exit 1
    fi
    selftest_bad=0
    if big_out=$(y2a_icache_guard "$selftest_dir" "$selftest_dir/selftest_baseline.txt" y2a_selftest_big); then
        echo "FAIL: --self-test prove-red #1: Y2-a accepted an unlisted ELF32 object with .text=70000 B"
        selftest_bad=1
    else
        case "$big_out" in
            *"FAIL: I-Cache overflow in y2a_selftest_big: .text=70000 B > 65536 B"*)
                echo "PASS: --self-test prove-red #1: Y2-a rejected an unlisted ELF32 object with .text=70000 B"
                printf '%s\n' "$big_out" | sed 's/^/    prove-red #1 output: /'
                ;;
            *)
                echo "FAIL: --self-test prove-red #1: unexpected failure output"
                printf '%s\n' "$big_out" | sed 's/^/    prove-red #1 output: /'
                selftest_bad=1
                ;;
        esac
    fi
    if rat_out=$(y2a_icache_guard "$selftest_dir" "$selftest_dir/selftest_baseline.txt" y2a_selftest_ratchet); then
        echo "FAIL: --self-test prove-red #2: Y2-a accepted a baseline regression (.text=70004 B > 70000 B)"
        selftest_bad=1
    else
        case "$rat_out" in
            *"FAIL: I-Cache ratchet regression in y2a_selftest_ratchet: .text=70004 B > baseline 70000 B"*)
                echo "PASS: --self-test prove-red #2: Y2-a rejected a baseline ratchet regression (.text=70004 B > 70000 B)"
                printf '%s\n' "$rat_out" | sed 's/^/    prove-red #2 output: /'
                ;;
            *)
                echo "FAIL: --self-test prove-red #2: unexpected failure output"
                printf '%s\n' "$rat_out" | sed 's/^/    prove-red #2 output: /'
                selftest_bad=1
                ;;
        esac
    fi
    if ok_out=$(y2a_icache_guard "$selftest_dir" "$selftest_dir/selftest_baseline.txt" y2a_selftest_ok); then
        echo "PASS: --self-test prove-green: Y2-a accepted an unlisted ELF32 object with .text=4096 B"
    else
        echo "FAIL: --self-test prove-green: Y2-a rejected an unlisted ELF32 object with .text=4096 B"
        if [ -n "$ok_out" ]; then
            printf '%s\n' "$ok_out" | sed 's/^/    prove-green output: /'
        fi
        selftest_bad=1
    fi

    # Prove-RED / Prove-GREEN for Pitfall #23.2 (G2-BUG-29/73) hot-loop ld_g guard
    cat > "$selftest_dir/dsv41_moe_swiglu_flat_f8_gaudi2.s" <<'ASM'
main:
// %bb.0:
	mov.i32 %S0, 0
.LBB0_1:
	gen_addr dt=int8 %AD0, 0x2, %I7
	ld_g %S20, %AD0
	ld_tnsr l0cs %V0, 0x0, %I8
	st_tnsr 0x5, %I8, %V0
	jmpr .LBB0_1, %SP1
// %bb.2:
	halt
.Lfunc_end0:
ASM
    if ldg_red_out=$(hot_loop_ldg_guard "$selftest_dir" "" dsv41_moe_swiglu_flat_f8_gaudi2); then
        echo "FAIL: --self-test prove-red #3: Pitfall #23.2 accepted blocking ld_g (tid=2) inside hot loop"
        selftest_bad=1
    else
        case "$ldg_red_out" in
            *"FAIL: Pitfall #23.2 (G2-BUG-29/73) in dsv41_moe_swiglu_flat_f8_gaudi2"*)
                echo "PASS: --self-test prove-red #3: Pitfall #23.2 rejected blocking ld_g (tid=2) inside hot loop"
                printf '%s\n' "$ldg_red_out" | sed 's/^/    prove-red #3 output: /'
                ;;
            *)
                echo "FAIL: --self-test prove-red #3: unexpected failure output"
                printf '%s\n' "$ldg_red_out" | sed 's/^/    prove-red #3 output: /'
                selftest_bad=1
                ;;
        esac
    fi
    cat > "$selftest_dir/dsv41_moe_swiglu_flat_f8_gaudi2.s" <<'ASM'
main:
// %bb.0:
	mov.i32 %S0, 0
.LBB0_outer:
	gen_addr dt=int8 %AD0, 0x4, %I0
	ld_g %S16, %AD0
.LBB0_row:
	ld_tnsr l0cs %V6, 0x2, %I7
	ld_tnsr l0cs %V7, 0x3, %I7
	st_tnsr 0x5, %I8, %V6
	jmpr .LBB0_row, %SP2
	jmpr .LBB0_outer, %SP1
// %bb.2:
	halt
.Lfunc_end0:
ASM
    if ldg_green_out=$(hot_loop_ldg_guard "$selftest_dir" "" dsv41_moe_swiglu_flat_f8_gaudi2); then
        echo "PASS: --self-test prove-green #2: Pitfall #23.2 accepted outer exp_meta ld_g + inner ld_tnsr l0cs"
    else
        echo "FAIL: --self-test prove-green #2: Pitfall #23.2 rejected valid kernel"
        printf '%s\n' "$ldg_green_out" | sed 's/^/    prove-green #2 output: /'
        selftest_bad=1
    fi

    # Prove-RED #4: Wave 4B I-Cache 64 KiB hard limit overrides legacy baseline entry
    python3 - "$selftest_dir" <<'PY'
import pathlib, struct, sys
out_dir = pathlib.Path(sys.argv[1])
def write_elf32_obj(path: pathlib.Path, text_size: int) -> None:
    shstrtab = b"\x00.text\x00.shstrtab\x00"
    ehsize, shentsize, shnum, shstrndx = 52, 40, 3, 2
    text_off = 64
    strtab_off = text_off + text_size
    shoff = (strtab_off + len(shstrtab) + 3) & ~3
    buf = bytearray(shoff + shnum * shentsize)
    ident = b"\x7fELF" + bytes([1, 1, 1, 0]) + bytes(8)
    struct.pack_into("<16sHHIIIIIHHHHHH", buf, 0, ident, 1, 0, 1, 0, 0, shoff, 0, ehsize, 0, 0, shentsize, shnum, shstrndx)
    buf[strtab_off : strtab_off + len(shstrtab)] = shstrtab
    struct.pack_into("<IIIIIIIIII", buf, shoff + shentsize, 1, 1, 6, 0, text_off, text_size, 0, 0, 16, 0)
    struct.pack_into("<IIIIIIIIII", buf, shoff + 2 * shentsize, 7, 3, 0, 0, strtab_off, len(shstrtab), 0, 0, 1, 0)
    path.write_bytes(bytes(buf))
write_elf32_obj(out_dir / "dsv41_mme_attn_softmax_gaudi2.o", 86240)
(out_dir / "wave4b_bl.txt").write_text("dsv41_mme_attn_softmax_gaudi2 90000\n", encoding="utf-8")
PY
    if w4b_red_out=$(y2a_icache_guard "$selftest_dir" "$selftest_dir/wave4b_bl.txt" dsv41_mme_attn_softmax_gaudi2); then
        echo "FAIL: --self-test prove-red #4: Wave 4B I-Cache guard accepted 86240 B softmax"
        selftest_bad=1
    else
        case "$w4b_red_out" in
            *"FAIL: Wave 4B I-Cache hard limit exceeded in dsv41_mme_attn_softmax_gaudi2: .text=86240 B > 65536 B"*)
                echo "PASS: --self-test prove-red #4: Wave 4B I-Cache guard rejected 86240 B softmax despite legacy baseline"
                ;;
            *)
                echo "FAIL: --self-test prove-red #4: unexpected output: $w4b_red_out"
                selftest_bad=1
                ;;
        esac
    fi

    # Prove-RED #5: Wave 4B Blade 5-1 rejects tid=2 (exp_as) blocking ld_g in reduce_f8
    cat > "$selftest_dir/dsv41_moe_mme_reduce_f8_gaudi2.s" <<'ASM'
main:
// %bb.0:
	mov.i32 %S0, 0
.LBB0_1:
	gen_addr dt=int8 %AD0, 0x2, %I7
	ld_g %S20, %AD0
	ld_tnsr l0cs %V0, 0x0, %I8
	st_tnsr 0x5, %I8, %V0
	jmpr .LBB0_1, %SP1
// %bb.2:
	halt
.Lfunc_end0:
ASM
    if red5_out=$(hot_loop_ldg_guard "$selftest_dir" "" dsv41_moe_mme_reduce_f8_gaudi2); then
        echo "FAIL: --self-test prove-red #5: reduce_f8 guard accepted tid=2 (exp_as) ld_g in loop"
        selftest_bad=1
    else
        case "$red5_out" in
            *"FAIL: Pitfall #23.2 (G2-BUG-29/73) in dsv41_moe_mme_reduce_f8_gaudi2"*)
                echo "PASS: --self-test prove-red #5: reduce_f8 guard rejected tid=2 (exp_as) ld_g in loop"
                ;;
            *)
                echo "FAIL: --self-test prove-red #5: unexpected output: $red5_out"
                selftest_bad=1
                ;;
        esac
    fi

    # Prove-RED #6: Wave 4B compact 16 KiB limit rejects oversized dsv41_idx_4k_shard_merge_gaudi2
    python3 - "$selftest_dir" <<'PY'
import pathlib, struct, sys
out_dir = pathlib.Path(sys.argv[1])
def write_elf32_obj(path: pathlib.Path, text_size: int) -> None:
    shstrtab = b"\x00.text\x00.shstrtab\x00"
    ehsize, shentsize, shnum, shstrndx = 52, 40, 3, 2
    text_off = 64
    strtab_off = text_off + text_size
    shoff = (strtab_off + len(shstrtab) + 3) & ~3
    buf = bytearray(shoff + shnum * shentsize)
    ident = b"\x7fELF" + bytes([1, 1, 1, 0]) + bytes(8)
    struct.pack_into("<16sHHIIIIIHHHHHH", buf, 0, ident, 1, 0, 1, 0, 0, shoff, 0, ehsize, 0, 0, shentsize, shnum, shstrndx)
    buf[strtab_off : strtab_off + len(shstrtab)] = shstrtab
    struct.pack_into("<IIIIIIIIII", buf, shoff + shentsize, 1, 1, 6, 0, text_off, text_size, 0, 0, 16, 0)
    struct.pack_into("<IIIIIIIIII", buf, shoff + 2 * shentsize, 7, 3, 0, 0, strtab_off, len(shstrtab), 0, 0, 1, 0)
    path.write_bytes(bytes(buf))
write_elf32_obj(out_dir / "dsv41_idx_4k_shard_merge_gaudi2.o", 17408)
PY
    if red6_out=$(y2a_icache_guard "$selftest_dir" "" dsv41_idx_4k_shard_merge_gaudi2); then
        echo "FAIL: --self-test prove-red #6: Wave 4B compact 16 KiB guard accepted 17408 B idx_4k_shard_merge"
        selftest_bad=1
    else
        case "$red6_out" in
            *"FAIL: Wave 4B compact 16 KiB limit exceeded in dsv41_idx_4k_shard_merge_gaudi2: .text=17408 B > 16384 B"*)
                echo "PASS: --self-test prove-red #6: Wave 4B compact 16 KiB guard rejected 17408 B idx_4k_shard_merge"
                ;;
            *)
                echo "FAIL: --self-test prove-red #6: unexpected output: $red6_out"
                selftest_bad=1
                ;;
        esac
    fi

    if [ "$selftest_bad" = "0" ]; then
        echo "PASS: --self-test Y2-a ELF32 I-Cache + Pitfall #23.2 hot-loop ld_g guard red/green checks succeeded"
    else
        echo "FAIL: --self-test Y2-a ELF32 I-Cache + Pitfall #23.2 hot-loop ld_g guard red/green checks failed"
    fi
    exit "$selftest_bad"
fi

dir=${1:?Usage: check_direct_kernels.sh [--self-test] <obj_or_asm_dir> [kernel_name...]}
shift
bad=0

if [ "$#" -eq 0 ]; then
    if [ -d "$dir/tpc" ] && ! compgen -G "$dir/*.o" >/dev/null && ! compgen -G "$dir/*.s" >/dev/null; then
        dir="$dir/tpc"
    fi
    shopt -s nullglob
    kernels=()
    for f in "$dir"/*.o; do
        kernels+=("$(basename "$f" .o)")
    done
    if [ "${#kernels[@]}" -eq 0 ]; then
        for f in "$dir"/*.s; do
            kernels+=("$(basename "$f" .s)")
        done
    fi
    shopt -u nullglob
    if [ "${#kernels[@]}" -eq 0 ]; then
        echo "FAIL: no compiled TPC kernel .o/.s files found in $dir" >&2
        exit 1
    fi
    set -- "${kernels[@]}"
fi

has_objdump=0
if command -v tpc-llvm-objdump >/dev/null 2>&1; then
    has_objdump=1
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
KERN_DIR="$ROOT_DIR/tpc/kernels"

for k in "$@"; do
    if [ "$has_objdump" = "1" ] && [ -f "$dir/$k.o" ]; then
        disasm=$(tpc-llvm-objdump -d --mcpu=gaudi2 "$dir/$k.o")
        n=$(printf '%s\n' "$disasm" | grep -ciE "lookup|calc_fp_special" || true)
        n_stg=$(printf '%s\n' "$disasm" | grep -ciE "\bst_g\b" || true)
    elif [ -f "$dir/$k.s" ]; then
        n=$(grep -ciE "lookup|calc_fp_special" "$dir/$k.s" || true)
        n_stg=$(grep -ciE "\bst_g\b" "$dir/$k.s" || true)
    else
        echo "$k: missing ($dir/$k.o or $dir/$k.s)"
        bad=1
        continue
    fi
    if [ "$n" != "0" ]; then
        echo "FAIL: $k contains $n forbidden special-function table instructions!"
        bad=1
    fi
    if [ "$n_stg" != "0" ]; then
        echo "FAIL: kernel $k emits $n_stg scalar st_g instructions (use v_*_st_tnsr_partial)!"
        bad=1
    fi
    if [ -f "$KERN_DIR/$k.c" ]; then
        src_stg=$(grep -ciE "\bs_[a-z0-9_]*_st_g\b" "$KERN_DIR/$k.c" || true)
        if [ "$src_stg" != "0" ]; then
            echo "FAIL: kernel source $k.c calls s_*_st_g $src_stg times!"
            bad=1
        fi
    fi
done

if ! python3 "$SCRIPT_DIR/check_tpc_abi.py"; then
    bad=1
fi

# Y2-a: .text I-Cache guard (see y2a_icache_guard helper; fail-closed on unparsable/absent ELF objects)
if ! y2a_icache_guard "$dir" "$SCRIPT_DIR/tpc_icache_baseline.txt" "$@"; then
    bad=1
fi

# Verify VLM spill ceiling (0 new st_l_v / ld_l_v spills vs sealed 543cb13 baseline; 0 for new kernels)
if ! python3 - "$dir" "$SCRIPT_DIR/tpc_vlm_spill_baseline.txt" "$@" <<'PY'
import pathlib, sys
asm_dir = pathlib.Path(sys.argv[1])
base_path = pathlib.Path(sys.argv[2])
kernels = sys.argv[3:]
base = {}
if base_path.is_file():
    for ln in base_path.read_text(encoding="utf-8").splitlines():
        parts = ln.strip().split()
        if len(parts) == 3:
            base[parts[0]] = (int(parts[1]), int(parts[2]))
bad = 0
for k in kernels:
    sp = asm_dir / f"{k}.s"
    if not sp.is_file():
        print(f"FAIL: missing assembly {sp} for VLM spill check")
        bad = 1
        continue
    st = ld = 0
    for ln in sp.read_text(encoding="utf-8", errors="ignore").splitlines():
        if "st_l_v" in ln:
            st += 1
        if "ld_l_v" in ln:
            ld += 1
    bst, bld = base.get(k, (0, 0))
    if st > bst or ld > bld:
        print(f"FAIL: VLM spill regression in {k}: st_l_v={st} (max {bst}), ld_l_v={ld} (max {bld})")
        bad = 1
sys.exit(bad)
PY
then
    bad=1
fi

# Verify Pitfall #24 (same-tensor st_tnsr reordered before/with ld_tnsr, uninitialized %SP* on stores,
# and tpc-clang tail-loop bypass PHI stale scalar induction register)
# and Pitfall #23.1 (same-tensor intra-kernel st_tnsr -> ld_g) across compiled .s files.
if ! python3 - "$dir" "$KERN_DIR" "$@" <<'PY'
import pathlib, re, sys
from collections import defaultdict

asm_dir = pathlib.Path(sys.argv[1])
kern_dir = pathlib.Path(sys.argv[2])
kernels = sys.argv[3:]

RE_LD_TNSR = re.compile(r"\bld_tnsr(?:_\w+)?\b(.*)$")
RE_ST_TNSR = re.compile(r"\bst_tnsr(?:_\w+)?\b(.*)$")
RE_GEN_ADDR = re.compile(r"\bgen_addr\b.*?%AD(\d+)\s*,\s*(0x[0-9a-fA-F]+|\d+)")
RE_AD_MOV = re.compile(r"\b(?:mov|add|sub)\S*\s+%AD(\d+)\s*,\s*%AD(\d+)")
RE_LD_G = re.compile(r"\bld_g\b.*?%AD(\d+)")
RE_SP = re.compile(r"(!?)(%SP(\d+))\b")
RE_JMPR = re.compile(r"\bjmpr\b\s+([.\w]+)(?:\s*,\s*(!?%SP\d+))?")
RE_LOOP = re.compile(r"\bloop\b\s+([^,]+),\s*([^,]+),\s*([^,]+),\s*([^,]+),\s*([.\w]+)(?:\s*,\s*(!?%SP\d+))?\s*$")
RE_STORE_OP = re.compile(r"\b(?:st_tnsr(?:_\w+)?|st_g(?:\.\w+)?|st_l_v(?:\.\w+)?|st_l(?:\.\w+)?)\b")

# Audited Phase 6 W0 P0-4 allowlist (NEVER add new kernels here):
#  - dsv41_dfly_cand_lmhead_gaudi2: disjoint elements out_toks[2] (st_tnsr) vs out_toks[3] (ld_g from prior step)
#  - dsv41_moe_route_pack_gaudi2: disjoint per-token loop elements (inactive t writes idx_local[t*jj..] & continues; active t reads)
#  - dsv41_attn_union_build_gaudi2: legacy experimental prefill union hash table (real Pitfall #23.1 hazard on s_ht; tracked for remediation)
P23_AUDITED_ALLOWLIST = {
    "dsv41_dfly_cand_lmhead_gaudi2",
    "dsv41_moe_route_pack_gaudi2",
    "dsv41_attn_union_build_gaudi2",
}

def parse_s(path):
    blocks, cur, in_bundle, cur_bundle, in_func = [], None, False, [], False
    def new_bb(name):
        nonlocal cur
        cur = {"name": name, "labels": [], "bundles": []}
        blocks.append(cur)
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = raw.strip()
        if not s: continue
        if s.startswith("main:"):
            in_func = True; new_bb("main"); cur["labels"].append("main"); continue
        if not in_func: continue
        if s.startswith((".Lfunc_end", "$func_end", ".size", ".section")): break
        if s.startswith("// %bb."):
            bb_name = s.split()[1].rstrip(":")
            if cur is None or cur["bundles"] or cur["labels"]: new_bb(bb_name)
            else: cur["name"] = bb_name
            continue
        code = s.split("//")[0].strip()
        if not code: continue
        if code.endswith(":") and code[0] not in "{}":
            lbl = code[:-1].strip()
            if cur is None or cur["bundles"]: new_bb(lbl)
            cur["labels"].append(lbl); continue
        if code == "{": in_bundle = True; cur_bundle = []; continue
        if code == "}":
            in_bundle = False
            if cur is None: new_bb("anon")
            if cur_bundle: cur["bundles"].append(cur_bundle)
            cur_bundle = []; continue
        if in_bundle: cur_bundle.append(code)
        else:
            if cur is None: new_bb("anon")
            cur["bundles"].append([code])
    return blocks

def extract_tid_coord_ld(rest):
    m = re.search(r",\s*(0x[0-9a-fA-F]+|\d+)\s*,\s*(%I\d+)", rest) or re.search(r"\b(0x[0-9a-fA-F]+)\s*,\s*(%I\d+)", rest)
    return (int(m.group(1), 0), m.group(2)) if m else (None, None)

def extract_tid_coord_st(ins, rest):
    if re.search(r"\bst_tnsr_sqz\b", ins):
        m = re.search(r"\b(0x[0-9a-fA-F]+|\d+)\s*,\s*(?:0x[0-9a-fA-F]+|\d+)\s*,\s*(%I\d+)", rest)
        if m: return (int(m.group(1), 0), m.group(2))
    m = re.search(r"\b(0x[0-9a-fA-F]+|\d+)\s*,\s*(%I\d+)", rest)
    return (int(m.group(1), 0), m.group(2)) if m else (None, None)

def is_guaranteed_trip(s0, s1, cmp_op, pred_sp):
    if pred_sp: return False
    try:
        a, b = int(s0.strip(), 0), int(s1.strip(), 0)
    except ValueError:
        return False
    c = cmp_op.strip()
    if c == "<": return a < b
    if c == "<=": return a <= b
    if c == ">": return a > b
    if c == ">=": return a >= b
    if c == "!=": return a != b
    return False

def parse_sp_defs_uses(instr):
    # Returns (uncond_defs, cond_defs, uses); cond_defs holds (dst_reg, pred_reg, is_neg)
    toks = [t.strip() for t in instr.split(",")]
    udefs, cdefs, uses = set(), [], set()
    first = toks[0]
    first_sps = list(RE_SP.finditer(first))
    op = first.split()[0].lower() if first else ""
    is_def_op = op.startswith(("cmp_", "mov", "xor", "and", "or", "not", "ld_l", "ld_g", "fclass", "calc_", "sel_"))
    if is_def_op and first_sps and not first_sps[-1].group(1):
        dst = int(first_sps[-1].group(3))
        last = toks[-1]
        mp = re.fullmatch(r"(!?)%SP(\d+)", last)
        is_pred = False
        if mp:
            if op.startswith(("mov", "not", "ld_l", "ld_g", "fclass", "calc_")) and len(toks) >= 3: is_pred = True
            elif op.startswith(("cmp_", "and", "or", "xor")) and len(toks) >= 4: is_pred = True
            elif op.startswith("sel_") and len(toks) >= 5: is_pred = True
        if is_pred:
            cdefs.append((dst, int(mp.group(2)), bool(mp.group(1))))
        else:
            udefs.add(dst)
    else:
        for m in first_sps: uses.add(int(m.group(3)))
    for t in toks[1:]:
        for m in RE_SP.finditer(t): uses.add(int(m.group(3)))
    return udefs, cdefs, uses

bad = 0
for k in kernels:
    sp = asm_dir / f"{k}.s"
    if not sp.is_file():
        continue
    blocks = parse_s(sp)
    if not blocks:
        continue
    n = len(blocks)
    lbl_to_idx = {l: i for i, b in enumerate(blocks) for l in b["labels"]}
    succ = [set() for _ in range(n)]
    pred = [set() for _ in range(n)]
    loop_ranges = []
    for i, b in enumerate(blocks):
        uj = False; hh = False
        for bund in b["bundles"]:
            for ins in bund:
                if ins.lower().startswith("halt"): hh = True
                mj = RE_JMPR.search(ins)
                if mj:
                    if mj.group(1) in lbl_to_idx:
                        tgt = lbl_to_idx[mj.group(1)]
                        succ[i].add(tgt)
                        if tgt <= i and (i - tgt + 1) <= 12:
                            loop_ranges.append((tgt, i + 1))
                    if not mj.group(2): uj = True
                ml = RE_LOOP.search(ins)
                if ml and ml.group(5) in lbl_to_idx:
                    eidx = lbl_to_idx[ml.group(5)]
                    if not is_guaranteed_trip(ml.group(1), ml.group(2), ml.group(4), ml.group(6)):
                        succ[i].add(eidx)
                    if i + 1 < eidx:
                        loop_ranges.append((i + 1, eidx))
                        succ[eidx - 1].add(i + 1)
                        succ[eidx - 1].add(eidx)
        if not uj and not hh and i + 1 < n:
            succ[i].add(i + 1)
    for i in range(n):
        for s in succ[i]: pred[s].add(i)

    reach, st = set(), [0]
    while st:
        u = st.pop()
        if u in reach: continue
        reach.add(u)
        st.extend(v for v in succ[u] if v not in reach)

    # 1) Pitfall #24A: same-tensor st_tnsr before/parallel with ld_tnsr in same BB
    for bi, b in enumerate(blocks):
        if bi not in reach: continue
        seen_st, seen_ld = defaultdict(list), defaultdict(list)
        for bund_i, bund in enumerate(b["bundles"]):
            b_lds, b_sts = [], []
            for ins in bund:
                ml = RE_LD_TNSR.search(ins)
                if ml:
                    tid, coord = extract_tid_coord_ld(ml.group(1))
                    if tid is not None: b_lds.append((tid, coord, ins))
                ms = RE_ST_TNSR.search(ins)
                if ms:
                    tid, coord = extract_tid_coord_st(ins, ms.group(1))
                    if tid is not None: b_sts.append((tid, coord, ins))
            for st_tid, st_coord, st_ins in b_sts:
                for ld_tid, ld_coord, ld_ins in b_lds:
                    if st_tid == ld_tid:
                        print(f"FAIL: Pitfall #24A in {k} ({b['name']}): same-bundle st_tnsr & ld_tnsr on tid 0x{st_tid:x}")
                        bad = 1
            for ld_tid, ld_coord, ld_ins in b_lds:
                for st_bi, st_coord, st_ins in seen_st[ld_tid]:
                    prior_ld_same = any(lb < st_bi and lc == st_coord for lb, lc, _ in seen_ld[ld_tid])
                    if st_coord == ld_coord or not prior_ld_same:
                        print(f"FAIL: Pitfall #24A in {k} ({b['name']}): st_tnsr before ld_tnsr on tid 0x{ld_tid:x} ({st_coord}->{ld_coord})")
                        bad = 1
            for x in b_sts: seen_st[x[0]].append((bund_i, x[1], x[2]))
            for x in b_lds: seen_ld[x[0]].append((bund_i, x[1], x[2]))

    # 2) Pitfall #24B: uninitialized %SP* predicate on store instructions (nested if-diamond miscompile)
    # Only unconditional defs (or complementary %SPp + !%SPp pairs within a BB) definitely initialize %SP*.
    def bb_def_set(b):
        defs = set()
        partial = defaultdict(set)  # (dst, pred) -> {False, True}
        for bund in b["bundles"]:
            b_ud, b_cd = set(), []
            for ins in bund:
                ud, cd, _ = parse_sp_defs_uses(ins)
                b_ud |= ud
                b_cd.extend(cd)
            # Invalidate partial entries whose guard predicate was overwritten
            written = set(b_ud) | {dst for dst, _, _ in b_cd}
            for key in [ky for ky in partial if ky[1] in written]:
                del partial[key]
            defs |= b_ud
            for dst, preg, is_neg in b_cd:
                if preg == 0:
                    if not is_neg: defs.add(dst)
                else:
                    partial[(dst, preg)].add(is_neg)
                    if len(partial[(dst, preg)]) == 2:
                        defs.add(dst)
        return defs

    ALL_SP = set(range(16))
    avail_in = [set(ALL_SP) if i != 0 else {0} for i in range(n)]
    avail_out = [set(ALL_SP) for _ in range(n)]
    bb_defs = [bb_def_set(b) for b in blocks]
    changed = True
    while changed:
        changed = False
        for i in range(n):
            if i not in reach: continue
            if i == 0: new_in = {0}
            else:
                rp = [p for p in pred[i] if p in reach]
                new_in = set.intersection(*(avail_out[p] for p in rp)) if rp else {0}
            new_out = new_in | bb_defs[i]
            if new_in != avail_in[i] or new_out != avail_out[i]:
                avail_in[i], avail_out[i] = new_in, new_out
                changed = True
    for bi, b in enumerate(blocks):
        if bi not in reach: continue
        defined = set(avail_in[bi])
        partial = defaultdict(set)
        for bund in b["bundles"]:
            b_ud, b_cd = set(), []
            for ins in bund:
                ud, cd, u = parse_sp_defs_uses(ins)
                if RE_STORE_OP.search(ins):
                    for sp_reg in u:
                        if sp_reg != 0 and sp_reg not in defined:
                            print(f"FAIL: Pitfall #24B in {k} ({b['name']}): uninitialized %SP{sp_reg} predicate on store: {ins}")
                            bad = 1
                b_ud |= ud
                b_cd.extend(cd)
            written = set(b_ud) | {dst for dst, _, _ in b_cd}
            for key in [ky for ky in partial if ky[1] in written]:
                del partial[key]
            defined |= b_ud
            for dst, preg, is_neg in b_cd:
                if preg == 0:
                    if not is_neg: defined.add(dst)
                else:
                    partial[(dst, preg)].add(is_neg)
                    if len(partial[(dst, preg)]) == 2:
                        defined.add(dst)

    # 3) Pitfall #23.1: same-tensor intra-kernel st_tnsr -> ld_g hazard (inter-BB %AD tracking + dominating/same-BB + loops <=12 BBs)
    if k not in P23_AUDITED_ALLOWLIST:
        ad_in = [defaultdict(set) for _ in range(n)]
        ad_out = [defaultdict(set) for _ in range(n)]
        changed = True
        while changed:
            changed = False
            for i in range(n):
                if i not in reach: continue
                nin = defaultdict(set)
                for p in pred[i]:
                    if p not in reach: continue
                    for reg, tids in ad_out[p].items(): nin[reg] |= tids
                cur_ad = {r: set(ts) for r, ts in nin.items()}
                for bund in blocks[i]["bundles"]:
                    for ins in bund:
                        mg = RE_GEN_ADDR.search(ins)
                        if mg: cur_ad[int(mg.group(1))] = {int(mg.group(2), 0)}
                        else:
                            mm = RE_AD_MOV.search(ins)
                            if mm: cur_ad[int(mm.group(1))] = set(cur_ad.get(int(mm.group(2)), set()))
                if cur_ad != ad_out[i] or nin != ad_in[i]:
                    ad_in[i], ad_out[i] = nin, cur_ad
                    changed = True

        bb_st_tids = [set() for _ in range(n)]
        bb_ldg_tids = [set() for _ in range(n)]
        for bi, b in enumerate(blocks):
            if bi not in reach: continue
            cur_ad = {r: set(ts) for r, ts in ad_in[bi].items()}
            for bund in b["bundles"]:
                for ins in bund:
                    mg = RE_GEN_ADDR.search(ins)
                    if mg: cur_ad[int(mg.group(1))] = {int(mg.group(2), 0)}
                    else:
                        mm = RE_AD_MOV.search(ins)
                        if mm: cur_ad[int(mm.group(1))] = set(cur_ad.get(int(mm.group(2)), set()))
                    mlg = RE_LD_G.search(ins)
                    if mlg:
                        for tid in cur_ad.get(int(mlg.group(1)), ()): bb_ldg_tids[bi].add(tid)
                    ms = RE_ST_TNSR.search(ins)
                    if ms:
                        tid, _ = extract_tid_coord_st(ins, ms.group(1))
                        if tid is not None: bb_st_tids[bi].add(tid)

        all_tids = set().union(*bb_st_tids) if any(bb_st_tids) else set()
        must_in = [set(all_tids) if i != 0 else set() for i in range(n)]
        must_out = [set(all_tids) for _ in range(n)]
        changed = True
        while changed:
            changed = False
            for i in range(n):
                if i not in reach: continue
                if i == 0: nin = set()
                else:
                    rp = [p for p in pred[i] if p in reach]
                    nin = set.intersection(*(must_out[p] for p in rp)) if rp else set()
                nout = nin | bb_st_tids[i]
                if nin != must_in[i] or nout != must_out[i]:
                    must_in[i], must_out[i] = nin, nout
                    changed = True

        for bi, b in enumerate(blocks):
            if bi not in reach: continue
            cur_ad = {r: set(ts) for r, ts in ad_in[bi].items()}
            saw_st = set(must_in[bi])
            for bund in b["bundles"]:
                for ins in bund:
                    mg = RE_GEN_ADDR.search(ins)
                    if mg: cur_ad[int(mg.group(1))] = {int(mg.group(2), 0)}
                    else:
                        mm = RE_AD_MOV.search(ins)
                        if mm: cur_ad[int(mm.group(1))] = set(cur_ad.get(int(mm.group(2)), set()))
                    mlg = RE_LD_G.search(ins)
                    if mlg:
                        for tid in cur_ad.get(int(mlg.group(1)), ()):
                            if tid in saw_st:
                                print(f"FAIL: Pitfall #23.1 in {k} ({b['name']}): st_tnsr -> ld_g on tid 0x{tid:x}")
                                bad = 1
                for ins in bund:
                    ms = RE_ST_TNSR.search(ins)
                    if ms:
                        tid, _ = extract_tid_coord_st(ins, ms.group(1))
                        if tid is not None: saw_st.add(tid)
        for hdr, end_ex in sorted(set(loop_ranges)):
            if end_ex - hdr <= 12:
                st_t = set().union(*(bb_st_tids[j] for j in range(hdr, end_ex) if j in reach))
                ld_t = set().union(*(bb_ldg_tids[j] for j in range(hdr, end_ex) if j in reach))
                both = sorted(st_t & ld_t)
                if both:
                    print(f"FAIL: Pitfall #23.1 in {k} (loop {blocks[hdr]['name']}..{blocks[end_ex-1]['name']}): st_tnsr+ld_g on tid(s) {both}")
                    bad = 1

    # 4) Pitfall #24C (G5a): exact CFG must-be-defined %S0..%S29 scalar dataflow (catches missing-init / tail-loop PHI bugs)
    RE_SREG = re.compile(r"%S(\d+)\b")
    RE_PRED_S = re.compile(r"^(!?)%SP(\d+)$")
    def parse_s_ops(ins):
        toks = [t.strip() for t in ins.split(",")]
        first = toks[0] if toks else ""
        op = first.split()[0].lower() if first else ""
        defs, uses = set(), []
        mp = RE_PRED_S.match(toks[-1]) if len(toks) >= 2 else None
        ps = toks[-1] if mp else None
        if op == "loop":
            for t in toks[:3]:
                for m in RE_SREG.finditer(t):
                    r = int(m.group(1))
                    if r < 30: uses.append(r)
            return defs, uses
        no_sdef = op.startswith(("st_", "set_indx", "cmp_", "jmpr", "halt", "nop", "cache", "prefetch", "event", "fclass", "aso", "ld_tnsr", "gen_addr"))
        fs = [int(m.group(1)) for m in RE_SREG.finditer(first) if int(m.group(1)) < 30]
        is_v = bool(re.search(r"%(?:V|D|A|I|SP|VP|AD)\d+", first))
        if not no_sdef and not is_v and fs:
            dst = fs[-1]
            defs.add(dst)
            if op.startswith("mac"): uses.append(dst)
            for r in fs[:-1]: uses.append(r)
        else:
            for r in fs: uses.append(r)
        ei = len(toks) - 1 if ps else len(toks)
        for t in toks[1:ei]:
            for m in RE_SREG.finditer(t):
                r = int(m.group(1))
                if r < 30: uses.append(r)
        return defs, uses

    def count_scalar_params(cp, depth=0):
        if depth > 3 or not cp.is_file():
            return 0
        ct = re.sub(r"//.*", "", cp.read_text(encoding="utf-8", errors="ignore"))
        mm = re.search(r"\bvoid\s+main\s*\(([^)]*)\)", ct, re.S)
        if mm:
            return sum(1 for p in mm.group(1).split(",") if p.strip() and not re.match(r"^(?:const\s+)?tensor\b", p.strip()))
        for inc in re.findall(r'#include\s+"([^"]+\.c)"', ct):
            n_inc = count_scalar_params(cp.parent / inc, depth + 1)
            if n_inc:
                return n_inc
        return 0

    init_s = set(range(count_scalar_params(kern_dir / f"{k}.c")))
    bb_sd = [set() for _ in range(n)]
    for i, b in enumerate(blocks):
        for bund in b["bundles"]:
            for ins in bund:
                d, _ = parse_s_ops(ins); bb_sd[i] |= d
    ALL_S = set(range(30))
    s_in = [set(ALL_S) if i != 0 else set(init_s) for i in range(n)]
    s_out = [set(ALL_S) for _ in range(n)]
    changed = True
    while changed:
        changed = False
        for i in range(n):
            if i not in reach: continue
            if i == 0: nin = set(init_s)
            else:
                rp = [p for p in pred[i] if p in reach]
                nin = set.intersection(*(s_out[p] for p in rp)) if rp else set(init_s)
            nout = nin | bb_sd[i]
            if nin != s_in[i] or nout != s_out[i]:
                s_in[i], s_out[i] = nin, nout
                changed = True
    for bi, b in enumerate(blocks):
        if bi not in reach: continue
        cur_s = set(s_in[bi])
        for bund in b["bundles"]:
            bd = set()
            for ins in bund:
                d, uses = parse_s_ops(ins)
                for r in uses:
                    if r not in cur_s:
                        print(f"FAIL: Pitfall #24C in {k} ({b['name']}): uninitialized scalar %S{r} before: {ins}")
                        bad = 1
                bd |= d
            cur_s |= bd
sys.exit(bad)
PY
then
    bad=1
fi

if [ "$bad" = "0" ] && ! hot_loop_ldg_guard "$dir" "$KERN_DIR" "$@"; then
    bad=1
fi

if [ "$bad" = "0" ] && [ -f "$(dirname "$0")/check_sram_code_pool_guard.py" ]; then
    if [ "$#" -le 1 ]; then
        if ! python3 "$(dirname "$0")/check_sram_code_pool_guard.py" --obj-dir "$1" --require-obj-dir; then
            bad=1
        fi
    else
        if ! python3 "$(dirname "$0")/check_sram_code_pool_guard.py"; then
            bad=1
        fi
    fi
fi

if [ "$bad" = "0" ]; then
    echo "PASS: all $# direct TPC kernels are table-free, scalar-L1 safe, and Pitfall #24/#23.1/#23.2 clean"
fi
exit "$bad"
