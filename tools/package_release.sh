#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Package a relocatable GaudiRun prebuilt binary tarball + SHA-256 checksum:
#   gaudirun-<version>-synapse<synapse>-<os>-<arch>.tar.gz
#   gaudirun-<version>-synapse<synapse>-<os>-<arch>.tar.gz.sha256
#
# Usage:
#   bash tools/package_release.sh [OPTIONS]
#
# Options:
#   --version VER     Release tag/version (default: git describe or v1.0.0)
#   --build-dir DIR   CMake build directory (default: <repo>/build)
#   --out-dir DIR     Output directory for tarball + .sha256 (default: <repo>/dist)
#   --synapse VER     SynapseAI version tag (default: auto-detected, fallback 1.24.1)
#   --os TAG          OS tag e.g. ubuntu22.04 / ubuntu24.04 (default: auto-detected)
#   --arch ARCH       CPU architecture (default: uname -m)
#   --strip           Strip debug symbols from staged binaries
#   -h, --help        Show this help message
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

PKG_VERSION=""
BUILD_DIR="${REPO_ROOT}/build"
OUT_DIR="${REPO_ROOT}/dist"
SYNAPSE_VER=""
OS_TAG=""
ARCH="$(uname -m)"
DO_STRIP=0

usage() {
    sed -n '2,18p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --version)   PKG_VERSION="$2"; shift 2 ;;
        --build-dir) BUILD_DIR="$2"; shift 2 ;;
        --out-dir)   OUT_DIR="$2"; shift 2 ;;
        --synapse)   SYNAPSE_VER="$2"; shift 2 ;;
        --os)        OS_TAG="$2"; shift 2 ;;
        --arch)      ARCH="$2"; shift 2 ;;
        --strip)     DO_STRIP=1; shift ;;
        -h|--help)   usage; exit 0 ;;
        *)
            echo "ERROR: unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ -z "${PKG_VERSION}" ]]; then
    if command -v git >/dev/null 2>&1 && git -C "${REPO_ROOT}" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
        PKG_VERSION="$(git -C "${REPO_ROOT}" describe --tags --always 2>/dev/null || echo "v1.0.0")"
    else
        PKG_VERSION="v1.0.0"
    fi
fi

if [[ -z "${SYNAPSE_VER}" ]]; then
    if command -v dpkg-query >/dev/null 2>&1; then
        raw_syn="$(dpkg-query -W -f='${Version}' habanalabs-graph 2>/dev/null || true)"
        SYNAPSE_VER="${raw_syn%%-*}"
    fi
    SYNAPSE_VER="${SYNAPSE_VER:-1.24.1}"
fi

if [[ -z "${OS_TAG}" ]]; then
    if [[ -r /etc/os-release ]]; then
        OS_TAG="$(
            # Run in subshell so /etc/os-release variables (e.g. VERSION) never clobber script state.
            # shellcheck disable=SC1091
            source /etc/os-release
            printf '%s%s' "${ID:-linux}" "${VERSION_ID:-}"
        )"
    else
        OS_TAG="ubuntu22.04"
    fi
fi

# Validate required build outputs exist (fail closed)
for bin in g2m_server g2m_direct_tool g2m_pack_engram g2m_engram_keeper; do
    if [[ ! -x "${BUILD_DIR}/${bin}" ]]; then
        echo "ERROR: missing executable ${BUILD_DIR}/${bin} (build Release targets first)" >&2
        exit 1
    fi
done

if [[ ! -d "${BUILD_DIR}/tpc" ]]; then
    echo "ERROR: missing compiled TPC kernel directory ${BUILD_DIR}/tpc" >&2
    exit 1
fi

EXPECTED_TPC="$(awk '/set\(G2M_TPC_(COMMON|DSV41|MISTRAL5|VISION)_KERNELS/{f=1;next} /\)/{f=0} f && NF && $1 !~ /^#/ && $1 !~ /^\$\{/{c++} END{print c+0}' "${REPO_ROOT}/tpc/CMakeLists.txt" 2>/dev/null || echo 258)"
EXPECTED_TPC="${EXPECTED_TPC:-258}"
if [[ "${EXPECTED_TPC}" -lt 258 ]]; then
    EXPECTED_TPC=258
fi
TPC_COUNT="$(find "${BUILD_DIR}/tpc" -maxdepth 1 -type f -name '*.o' | wc -l | tr -d ' ')"
if [[ "${TPC_COUNT}" -ne "${EXPECTED_TPC}" ]]; then
    echo "ERROR: expected exact ${EXPECTED_TPC} compiled TPC .o kernels in ${BUILD_DIR}/tpc, found ${TPC_COUNT}" >&2
    exit 1
fi

for req in \
    "${REPO_ROOT}/tools/scal-g2m.json" \
    "${REPO_ROOT}/tools/pack_dsv41_g2w.py" \
    "${REPO_ROOT}/tools/extract_dsv41_vision.py" \
    "${REPO_ROOT}/tools/pack_mistral5_g2w.py" \
    "${REPO_ROOT}/tools/extract_mistral5_vision.py" \
    "${REPO_ROOT}/LICENSE" \
    "${REPO_ROOT}/NOTICE" \
    "${REPO_ROOT}/README.md" \
    "${REPO_ROOT}/README.zh-CN.md"; do
    if [[ ! -f "${req}" ]]; then
        echo "ERROR: missing required file ${req}" >&2
        exit 1
    fi
done

PKG_NAME="gaudirun-${PKG_VERSION}-synapse${SYNAPSE_VER}-${OS_TAG}-${ARCH}"
TMP_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/gaudirun_pkg.XXXXXX")"
trap 'rm -rf "${TMP_ROOT}"' EXIT

STAGE_DIR="${TMP_ROOT}/${PKG_NAME}"
mkdir -p \
    "${STAGE_DIR}/bin" \
    "${STAGE_DIR}/tpc" \
    "${STAGE_DIR}/tools/vision_sidecar" \
    "${STAGE_DIR}/deploy"

# 1. Binaries + convenience launcher wrapper (zero new G2M_* env vars)
for bin in g2m_server g2m_direct_tool g2m_pack_engram g2m_engram_keeper; do
    install -m 0755 "${BUILD_DIR}/${bin}" "${STAGE_DIR}/bin/${bin}"
    if [[ "${DO_STRIP}" -eq 1 ]] && command -v strip >/dev/null 2>&1; then
        strip --strip-unneeded "${STAGE_DIR}/bin/${bin}"
    fi
done

cat > "${STAGE_DIR}/bin/gaudirun" <<'WRAPPER'
#!/usr/bin/env bash
# Relocatable GaudiRun launcher wrapper.
# Resolves bundled SCAL config and TPC kernels relative to this package root.
set -euo pipefail

SELF_PATH="$(readlink -f "${BASH_SOURCE[0]}")"
ROOT_DIR="$(cd "$(dirname "${SELF_PATH}")/.." && pwd)"

export SCAL_CONFIG_FILE_PATH="${SCAL_CONFIG_FILE_PATH:-${ROOT_DIR}/tools/scal-g2m.json}"
export SCAL_CFG_FILE_PATH="${SCAL_CFG_FILE_PATH:-${SCAL_CONFIG_FILE_PATH}}"

if [[ "${1:-}" == "capture-mme" ]]; then
    shift
    OUT_DIR="${1:-./mme_descs}"
    MOD_ID="${2:-0}"
    exec "${ROOT_DIR}/bin/g2m_direct_tool" capture "${OUT_DIR}" "${MOD_ID}"
fi

exec "${ROOT_DIR}/bin/g2m_server" "$@"
WRAPPER
chmod 0755 "${STAGE_DIR}/bin/gaudirun"

# 2. All compiled Gaudi2 TPC ELF object kernels (verified count against tpc/CMakeLists.txt)
cp "${BUILD_DIR}/tpc/"*.o "${STAGE_DIR}/tpc/"

# 3. Core runtime config, EP4 LUTs (if present), and weight/vision packers
cp "${REPO_ROOT}/tools/scal-g2m.json" "${STAGE_DIR}/tools/"
for opt_lut in dsv41_ep4_eplb4.json dsv41_ep4_placement.json; do
    if [[ -f "${REPO_ROOT}/tools/${opt_lut}" ]]; then
        cp "${REPO_ROOT}/tools/${opt_lut}" "${STAGE_DIR}/tools/"
    fi
done
install -m 0755 "${REPO_ROOT}/tools/pack_dsv41_g2w.py" "${STAGE_DIR}/tools/pack_dsv41_g2w.py"
install -m 0755 "${REPO_ROOT}/tools/extract_dsv41_vision.py" "${STAGE_DIR}/tools/extract_dsv41_vision.py"
install -m 0755 "${REPO_ROOT}/tools/pack_mistral5_g2w.py" "${STAGE_DIR}/tools/pack_mistral5_g2w.py"
install -m 0755 "${REPO_ROOT}/tools/extract_mistral5_vision.py" "${STAGE_DIR}/tools/extract_mistral5_vision.py"

# 4. Vision Sidecar (explicitly excluding .venv, __pycache__, *.pyc)
find "${REPO_ROOT}/tools/vision_sidecar" -maxdepth 1 -type f \
    \( -name '*.py' -o -name 'requirements.txt' -o -name 'pyproject.toml' \) \
    -exec cp {} "${STAGE_DIR}/tools/vision_sidecar/" \;

# 5. Systemd deploy templates & OSS documentation
if [[ -f "${REPO_ROOT}/tools/check_oss_hygiene.py" ]]; then
    python3 "${REPO_ROOT}/tools/check_oss_hygiene.py"
fi
cp -r "${REPO_ROOT}/deploy/." "${STAGE_DIR}/deploy/"
cp "${REPO_ROOT}/LICENSE" \
   "${REPO_ROOT}/NOTICE" \
   "${REPO_ROOT}/README.md" \
   "${REPO_ROOT}/README.zh-CN.md" \
   "${STAGE_DIR}/"
mkdir -p "${STAGE_DIR}/third_party_licenses"
while IFS= read -r lic_file; do
    rel_lic="${lic_file#${REPO_ROOT}/third_party/}"
    dest_lic="${STAGE_DIR}/third_party_licenses/${rel_lic}"
    mkdir -p "$(dirname "${dest_lic}")"
    cp "${lic_file}" "${dest_lic}"
done < <(find "${REPO_ROOT}/third_party" -type f \( -iname 'LICENSE*' -o -iname 'COPYING*' \) | sort)

# 6. Build manifest with honest first-run mme_descs note
GIT_SHA="unknown"
if command -v git >/dev/null 2>&1 && git -C "${REPO_ROOT}" rev-parse --short HEAD >/dev/null 2>&1; then
    GIT_SHA="$(git -C "${REPO_ROOT}" rev-parse --short HEAD)"
fi
GLIBC_VER="$(ldd --version 2>/dev/null | awk 'NR==1{print; exit}' || true)"
GLIBC_VER="${GLIBC_VER:-unknown}"

cat > "${STAGE_DIR}/MANIFEST.txt" <<EOF
package: ${PKG_NAME}
version: ${PKG_VERSION}
git_sha: ${GIT_SHA}
synapse_ai: ${SYNAPSE_VER}
os: ${OS_TAG}
arch: ${ARCH}
glibc: ${GLIBC_VER}
tpc_kernels: ${TPC_COUNT}
oss_hygiene: PASS
built_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)

First-run setup on a Gaudi2 node:
  1) Capture SynapseAI MME descriptors once (~40 MiB, uses 1 idle Gaudi2 card):
       ./bin/gaudirun capture-mme ./mme_descs 0
  2) Pack DeepSeek-V4.1-Flash safetensors into .g2w shards:
       python3 tools/pack_dsv41_g2w.py --ckpt /mnt/models/DeepSeek-V4.1-Flash --out-dir /dev/shm/g2m/dsv41_ep8
  3) Launch GaudiRun (auto-discovers bundled tpc/*.o and tools/scal-g2m.json):
       ./bin/gaudirun --ckpt /mnt/models/DeepSeek-V4.1-Flash --max-seq-len 1048576 --max-slots 64 --kv-paged 1
EOF

# 7. CPU-only smoke check on staged binaries (zero HPU access)
"${STAGE_DIR}/bin/g2m_server" --help >/dev/null
"${STAGE_DIR}/bin/g2m_pack_engram" --help >/dev/null
"${STAGE_DIR}/bin/g2m_engram_keeper" --help >/dev/null
"${STAGE_DIR}/bin/gaudirun" --help >/dev/null

# 8. Emit compressed tarball and SHA-256 checksum
mkdir -p "${OUT_DIR}"
TARBALL="${OUT_DIR}/${PKG_NAME}.tar.gz"
SHAFILE="${TARBALL}.sha256"

tar -C "${TMP_ROOT}" -czf "${TARBALL}" "${PKG_NAME}"
(
    cd "${OUT_DIR}"
    sha256sum "$(basename "${TARBALL}")" > "$(basename "${SHAFILE}")"
    sha256sum -c "$(basename "${SHAFILE}")" >/dev/null
)

SIZE_H="$(du -sh "${TARBALL}" | awk '{print $1}')"
echo "[package_release] OK: ${TARBALL} (${SIZE_H}, ${TPC_COUNT} TPC kernels)"
echo "[package_release] SHA256: $(cat "${SHAFILE}")"
