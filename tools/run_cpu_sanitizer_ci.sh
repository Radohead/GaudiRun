#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Serial pure-CPU sanitizer CI runner (ASan+UBSan+LSan, then TSan).
# Zero SynapseAI / zero Gaudi2 hardware required.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

BUILD_ROOT="${REPO_ROOT}/build-sanitizers"
JOBS=4
MODE="all"

usage() {
  cat <<'EOF'
Usage: tools/run_cpu_sanitizer_ci.sh [options]

Options:
  --build-root <dir>  Root directory holding asan_ubsan/ and tsan/ build trees
                      (default: <repo>/build-sanitizers)
  --jobs <N>          Parallel compile jobs (default: 4)
  --only <mode>       Run only: asan_ubsan | tsan | all (default: all)
  --skip-tsan         Alias for --only asan_ubsan
  -h, --help          Show this help text
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --build-root)
      [[ $# -ge 2 ]] || { echo "[ERROR] --build-root requires a value" >&2; exit 2; }
      BUILD_ROOT="$2"
      shift 2
      ;;
    --jobs)
      [[ $# -ge 2 ]] || { echo "[ERROR] --jobs requires a positive integer" >&2; exit 2; }
      JOBS="$2"
      shift 2
      ;;
    --only)
      [[ $# -ge 2 ]] || { echo "[ERROR] --only requires one of: asan_ubsan, tsan, all" >&2; exit 2; }
      MODE="$2"
      shift 2
      ;;
    --skip-tsan)
      MODE="asan_ubsan"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[ERROR] Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

case "${MODE}" in
  asan_ubsan|tsan|all) ;;
  *)
    echo "[ERROR] Invalid --only '${MODE}'. Expected: asan_ubsan | tsan | all" >&2
    exit 2
    ;;
esac

if ! [[ "${JOBS}" =~ ^[1-9][0-9]*$ ]]; then
  echo "[ERROR] Invalid --jobs '${JOBS}'. Expected a positive integer." >&2
  exit 2
fi

SHM_SNAPSHOT="$(mktemp "${TMPDIR:-/tmp}/g2m_san_shm_before.XXXXXX")"
snapshot_shm() {
  if [[ -d /dev/shm ]]; then
    find /dev/shm -maxdepth 1 -mindepth 1 -name 'g2m_*' -printf '%f\n' | sort > "${SHM_SNAPSHOT}" || true
  else
    : > "${SHM_SNAPSHOT}"
  fi
}

cleanup_new_test_shm() {
  if [[ -d /dev/shm && -f "${SHM_SNAPSHOT}" ]]; then
    while IFS= read -r name; do
      [[ -z "${name}" ]] && continue
      # Strictly match unit-test prefixes only; never touch production coordinator shm segments.
      case "${name}" in
        g2m_test_*|g2m_pfx_test_*|g2m_pfx_unit_*|g2m_pfx_ut_*|g2m_pfx_m1*|g2m_ov1_*|g2m_ov2_*|g2m_v2_rc_*|g2m_vis_cli_*|g2m_srv_m1iso_*)
          if ! grep -Fxq "${name}" "${SHM_SNAPSHOT}"; then
            rm -f -- "/dev/shm/${name}" || true
          fi
          ;;
      esac
    done < <(find /dev/shm -maxdepth 1 -mindepth 1 -name 'g2m_*' -printf '%f\n' 2>/dev/null | sort)
  fi
  rm -f -- "${SHM_SNAPSHOT}"
}

snapshot_shm
trap cleanup_new_test_shm EXIT

HAS_AVX512=0
if [[ -r /proc/cpuinfo ]] && grep -qw 'avx512f' /proc/cpuinfo; then
  HAS_AVX512=1
fi

run_stage() {
  local preset="$1"
  local bdir="${BUILD_ROOT}/${preset}"
  local cmake_args=(
    -S "${REPO_ROOT}"
    -B "${bdir}"
    -DCMAKE_BUILD_TYPE=Debug
    -DG2M_CPU_ONLY=ON
    -DG2M_SANITIZER="${preset}"
  )
  if command -v ninja >/dev/null 2>&1; then
    cmake_args+=(-G Ninja)
  fi

  echo "================================================================"
  echo "[sanitizer-ci] Stage: ${preset} | build_dir=${bdir} | jobs=${JOBS}"
  echo "================================================================"
  cmake "${cmake_args[@]}"
  cmake --build "${bdir}" -j "${JOBS}"

  local -a excluded=()
  local -a reasons=()

  if [[ "${preset}" == "tsan" ]]; then
    # io_uring writes directly from kernel space into user buffers without triggering TSan
    # interceptors, producing known false-positive race reports on completion reads.
    excluded+=("test_uring_batch_reader")
    reasons+=("io_uring kernel DMA writes bypass TSan interceptors (known false positive)")
  fi

  if [[ "${HAS_AVX512}" -eq 0 ]]; then
    excluded+=("test_engram_pack_and_avx512")
    reasons+=("host CPU lacks avx512f in /proc/cpuinfo")
  fi

  local exclude_regex=""
  if [[ ${#excluded[@]} -gt 0 ]]; then
    exclude_regex="$(IFS='|'; printf '%s' "${excluded[*]}")"
    for i in "${!excluded[@]}"; do
      echo "[sanitizer-ci] [${preset}] EXCLUDED: ${excluded[$i]} (${reasons[$i]})"
    done
  else
    echo "[sanitizer-ci] [${preset}] EXCLUDED: none"
  fi

  local -a ctest_args=(--test-dir "${bdir}" -L cpu_l0 --output-on-failure)
  if [[ -n "${exclude_regex}" ]]; then
    ctest_args+=(-E "^(${exclude_regex})$")
  fi

  local total_listed
  total_listed="$(ctest "${ctest_args[@]}" -N | awk '/Total Tests:/ {print $3}')"
  echo "[sanitizer-ci] [${preset}] Running ${total_listed:-0} test(s) (label=cpu_l0)"

  if [[ "${preset}" == "asan_ubsan" ]]; then
    ASAN_OPTIONS="detect_leaks=1:halt_on_error=1:abort_on_error=1" \
    UBSAN_OPTIONS="print_stacktrace=1:halt_on_error=1" \
    ctest "${ctest_args[@]}"
  elif [[ "${preset}" == "tsan" ]]; then
    # GCC 13 libtsan rejects high-entropy ASLR mappings on Linux 6.8+ (vm.mmap_rnd_bits=32);
    # disable ASLR per-process via setarch -R (inherited by child processes, zero host sysctl changes).
    if command -v setarch >/dev/null 2>&1; then
      TSAN_OPTIONS="halt_on_error=1:second_deadlock_stack=1" \
      setarch "$(uname -m)" -R ctest "${ctest_args[@]}"
    else
      TSAN_OPTIONS="halt_on_error=1:second_deadlock_stack=1" \
      ctest "${ctest_args[@]}"
    fi
  fi
  echo "[sanitizer-ci] [${preset}] PASS (${total_listed:-0} test(s) executed)"
}

if [[ "${MODE}" == "asan_ubsan" || "${MODE}" == "all" ]]; then
  run_stage "asan_ubsan"
fi

if [[ "${MODE}" == "tsan" || "${MODE}" == "all" ]]; then
  run_stage "tsan"
fi

echo "[sanitizer-ci] ALL REQUESTED STAGES PASSED (mode=${MODE})"
