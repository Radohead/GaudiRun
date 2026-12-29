# SPDX-License-Identifier: Apache-2.0
#
# GaudiRun multi-stage container build for 1x-8x Intel Gaudi2 (HL-225).
#
# Targets:
#   - runtime (default): PyTorch-free slim Ubuntu 24.04 container with compiled
#       g2m_server, g2m_direct_tool, g2m_pack_engram, g2m_engram_keeper, all compiled
#       Gaudi2 TPC .o kernels, weight/vision packing tools (DeepSeek-V4.1 + Mistral 5),
#       and ONLY the minimal SynapseAI 1.24.1 runtime libraries + SCAL firmware +
#       Gaudi2 RDMA libs (zero PyTorch, zero compiler toolchain).
#       Pass --build-arg BUILD_VISION=1 to also install vision_sidecar/.venv inside
#       the runtime image; otherwise keep core text-only serving lean and run the
#       separate `vision-sidecar` target (`docker compose --profile vision up -d`).
#   - vision-sidecar: CPU-only Python 3.12 container for zero-HBM image & video
#       encoding (no SynapseAI base image or HPU devices required).
#
# Note on mme_descs (~40 MiB, 500 GEMM shapes, 4,478 text descriptor dumps):
#   MME hardware descriptors are dumped by SynapseAI on a live Gaudi2 card via:
#     docker run --rm --runtime=habana -e HABANA_VISIBLE_MODULES=0 \
#       -v "$PWD/mme_descs:/out" --entrypoint /opt/gaudirun/bin/g2m_direct_tool \
#       gaudirun:latest capture /out 0
#   Because `docker build` has no /dev/accel HPU access, generate ./mme_descs once
#   per Gaudi2 node and mount it read-only at /opt/gaudirun/mme_descs.
#   (Mistral 5 synthesizes all 555 text + 40 vision MME templates on host — zero capture required.)

ARG BASE_IMAGE=vault.habana.ai/gaudi-docker/1.24.1/ubuntu24.04/habanalabs/pytorch-installer-2.11.0:latest
ARG RUNTIME_IMAGE=ubuntu:24.04
ARG VISION_BASE_IMAGE=python:3.12-slim

# ---------------------------------------------------------------------------
# Stage 1: Build C++20 server, MME capture tool, Engram tools, and all Gaudi2 TPC kernels
# ---------------------------------------------------------------------------
FROM ${BASE_IMAGE} AS builder

ARG BUILD_JOBS=0
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        cmake \
        curl \
        libzstd-dev \
        ninja-build \
        zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src

COPY CMakeLists.txt LICENSE NOTICE README.md README.zh-CN.md ./
COPY cmake/ ./cmake/
COPY include/ ./include/
COPY src/ ./src/
COPY apps/ ./apps/
COPY tpc/ ./tpc/
COPY third_party/ ./third_party/
COPY deploy/ ./deploy/
COPY tests/ ./tests/
COPY tools/scal-g2m.json \
     tools/scal-g2m-sram-code.json \
     tools/dsv41_ep4_eplb4.json \
     tools/dsv41_ep4_placement.json \
     tools/pack_dsv41_g2w.py \
     tools/extract_dsv41_vision.py \
     tools/pack_mistral5_g2w.py \
     tools/extract_mistral5_vision.py \
     ./tools/
COPY tools/test_*.cpp \
     tools/bench_engram_io.cpp \
     tools/g2m_canon_v2_cli.cpp \
     tools/probe_scaleup_rdv.cpp \
     tools/tpc_sim_check.cpp \
     tools/kv_abi_v2_suites.hpp \
     tools/check_direct_kernels.sh \
     tools/tpc_vlm_spill_baseline.txt \
     ./tools/
COPY tools/vision_sidecar/ ./tools/vision_sidecar/

RUN JOBS="${BUILD_JOBS}"; \
    if [ "${JOBS}" = "0" ] || [ -z "${JOBS}" ]; then JOBS="$(nproc)"; fi; \
    cmake -S /src -B /src/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
    && cmake --build /src/build --target g2m_server g2m_direct_tool g2m_pack_engram g2m_engram_keeper g2m_tpc_objects -j"${JOBS}"

RUN mkdir -p /opt/gaudirun/bin /opt/gaudirun/tpc /opt/gaudirun/tools/vision_sidecar /opt/gaudirun/deploy \
    && install -m 0755 /src/build/g2m_server /opt/gaudirun/bin/g2m_server \
    && install -m 0755 /src/build/g2m_direct_tool /opt/gaudirun/bin/g2m_direct_tool \
    && install -m 0755 /src/build/g2m_pack_engram /opt/gaudirun/bin/g2m_pack_engram \
    && install -m 0755 /src/build/g2m_engram_keeper /opt/gaudirun/bin/g2m_engram_keeper \
    && cp /src/build/tpc/*.o /opt/gaudirun/tpc/ \
    && EXPECTED_TPC="$(awk '/set\(G2M_TPC_(COMMON|DSV41|MISTRAL5|VISION)_KERNELS/{f=1;next} /\)/{f=0} f && NF && $1 !~ /^#/ && $1 !~ /^\$\{/{c++} END{print c+0}' /src/tpc/CMakeLists.txt)" \
    && ACTUAL_TPC="$(find /opt/gaudirun/tpc -maxdepth 1 -type f -name '*.o' | wc -l | tr -d ' ')" \
    && test "${EXPECTED_TPC}" -gt 0 -a "${ACTUAL_TPC}" -eq "${EXPECTED_TPC}" \
    && cp /src/tools/scal-g2m.json \
          /src/tools/scal-g2m-sram-code.json \
          /src/tools/dsv41_ep4_eplb4.json \
          /src/tools/dsv41_ep4_placement.json \
          /opt/gaudirun/tools/ \
    && install -m 0755 /src/tools/pack_dsv41_g2w.py /opt/gaudirun/tools/pack_dsv41_g2w.py \
    && install -m 0755 /src/tools/extract_dsv41_vision.py /opt/gaudirun/tools/extract_dsv41_vision.py \
    && install -m 0755 /src/tools/pack_mistral5_g2w.py /opt/gaudirun/tools/pack_mistral5_g2w.py \
    && install -m 0755 /src/tools/extract_mistral5_vision.py /opt/gaudirun/tools/extract_mistral5_vision.py \
    && cp /src/tools/vision_sidecar/*.py \
          /src/tools/vision_sidecar/requirements.txt \
          /src/tools/vision_sidecar/pyproject.toml \
          /opt/gaudirun/tools/vision_sidecar/ \
    && cp -r /src/deploy/. /opt/gaudirun/deploy/ \
    && cp /src/LICENSE /src/NOTICE /src/README.md /src/README.zh-CN.md /opt/gaudirun/ \
    && /opt/gaudirun/bin/g2m_server --help >/dev/null

# Stage ONLY the minimal SynapseAI 1.24.1 runtime libs, SCAL engine firmware, and Gaudi2 RDMA libs
# (excludes PyTorch, Python wheels, compilers, and simulators).
# `libtpc_kernels.so` is staged separately so it becomes its own reusable registry layer.
RUN mkdir -p \
        /opt/habana-tpc-kernels/usr/lib/habanalabs \
        /opt/habana-runtime/usr/lib/habanalabs \
        /opt/habana-runtime/opt/habanalabs/engines_fw \
        /opt/habana-runtime/opt/habanalabs/rdma-core/lib \
    && cp -a /usr/lib/habanalabs/libtpc_kernels.so /opt/habana-tpc-kernels/usr/lib/habanalabs/ \
    && for lib in \
        libSynapse.so \
        libhcl.so \
        libscal.so \
        libSynapseMme.so \
        libTpcElfReader.so \
        libTPCFuser.so \
        libComplexGuid.so \
        libtpcOpsValidation.so \
        libhl_logger.so \
        libhl_gcfg.so \
        libhl-thunk.so \
        libhlml.so \
        libhl_shim.so \
        libhl_shim_sdk.so \
        libswtools_sdk.so \
        libsynapse_utils.so; do \
            cp -a "/usr/lib/habanalabs/${lib}"* /opt/habana-runtime/usr/lib/habanalabs/; \
        done \
    && cp -a /opt/habanalabs/engines_fw/*.bin /opt/habana-runtime/opt/habanalabs/engines_fw/ \
    && cp -a /opt/habanalabs/rdma-core/lib/libibverbshl.so* \
             /opt/habanalabs/rdma-core/lib/libhbl.so* \
             /opt/habana-runtime/opt/habanalabs/rdma-core/lib/ \
    && ln -sf libhbl.so.1 /opt/habana-runtime/opt/habanalabs/rdma-core/lib/libhbl.so \
    && ln -sf libibverbshl.so.1 /opt/habana-runtime/opt/habanalabs/rdma-core/lib/libibverbshl.so

# ---------------------------------------------------------------------------
# Stage 2: Lean CPU-only Host Vision & Video Sidecar (zero HPU / zero HBM)
# ---------------------------------------------------------------------------
FROM ${VISION_BASE_IMAGE} AS vision-sidecar

LABEL org.opencontainers.image.source="https://github.com/Radohead/GaudiRun" \
      org.opencontainers.image.title="GaudiRun Vision Sidecar" \
      org.opencontainers.image.description="Zero-HBM CPU-only image and video sidecar for GaudiRun" \
      org.opencontainers.image.licenses="Apache-2.0"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/gaudirun

COPY tools/vision_sidecar/requirements.txt \
     tools/vision_sidecar/pyproject.toml \
     ./tools/vision_sidecar/

RUN pip install --no-cache-dir -r /opt/gaudirun/tools/vision_sidecar/requirements.txt

COPY tools/vision_sidecar/*.py ./tools/vision_sidecar/

EXPOSE 8091

HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${VISION_PORT:-8091}/health" || exit 1

STOPSIGNAL SIGTERM

ENTRYPOINT ["python3", "/opt/gaudirun/tools/vision_sidecar/server.py"]
CMD ["--unix-socket", "/tmp/g2m_vision.sock", "--host", "127.0.0.1", "--port", "8091"]

# ---------------------------------------------------------------------------
# Stage 3: Slim PyTorch-Free Runtime Image (Ubuntu 24.04 + minimal SynapseAI 1.24.1 libs)
# ---------------------------------------------------------------------------
FROM ${RUNTIME_IMAGE} AS runtime

LABEL org.opencontainers.image.source="https://github.com/Radohead/GaudiRun" \
      org.opencontainers.image.title="GaudiRun" \
      org.opencontainers.image.description="Standalone multi-model C++20 inference engine for DeepSeek-V4.1-Flash and Mistral 5 on Intel Gaudi2 (zero PyTorch)" \
      org.opencontainers.image.licenses="Apache-2.0"

ARG BUILD_VISION=0
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/gaudirun/bin:${PATH}" \
    LD_LIBRARY_PATH="/usr/lib/habanalabs:/opt/habanalabs/rdma-core/lib" \
    HABANA_SCAL_BIN_PATH="/opt/habanalabs/engines_fw" \
    HABANA_LOGS="/var/log/habana_logs/" \
    RDMAV_FORK_SAFE="1" \
    RDMA_CORE_LIB="/opt/habanalabs/rdma-core/lib" \
    SCAL_CONFIG_FILE_PATH="/opt/gaudirun/tools/scal-g2m.json" \
    SCAL_CFG_FILE_PATH="/opt/gaudirun/tools/scal-g2m.json"

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        libgomp1 \
        libgoogle-perftools4t64 \
        liblzma5 \
        libnl-3-200 \
        libnl-route-3-200 \
        libunwind8 \
        libzstd1 \
        python3 \
        python3-numpy \
        zlib1g \
    && if [ "${BUILD_VISION}" = "1" ]; then \
        apt-get install -y --no-install-recommends python3-venv; \
    fi \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /var/log/habana_logs

COPY --from=builder /opt/habana-tpc-kernels/ /
COPY --from=builder /opt/habana-runtime/ /
COPY --from=builder /opt/gaudirun /opt/gaudirun

RUN printf '/usr/lib/habanalabs\n/opt/habanalabs/rdma-core/lib\n' > /etc/ld.so.conf.d/habanalabs.conf \
    && ldconfig \
    && if [ "${BUILD_VISION}" = "1" ]; then \
        python3 -m venv /opt/gaudirun/tools/vision_sidecar/.venv \
        && /opt/gaudirun/tools/vision_sidecar/.venv/bin/pip install --no-cache-dir \
            -r /opt/gaudirun/tools/vision_sidecar/requirements.txt; \
    fi \
    && ! ldd /opt/gaudirun/bin/g2m_server | grep -q 'not found' \
    && ! ldd /opt/gaudirun/bin/g2m_direct_tool | grep -q 'not found' \
    && ! ldd /opt/habanalabs/rdma-core/lib/libibverbshl.so.1 | grep -q 'not found' \
    && ! ldd /opt/habanalabs/rdma-core/lib/libhbl.so.1 | grep -q 'not found' \
    && ! ldd /usr/lib/habanalabs/libhl_shim.so | grep -q 'not found' \
    && /opt/gaudirun/bin/g2m_server --help >/dev/null

ENV GC_KERNEL_PATH="/usr/lib/habanalabs/libtpc_kernels.so"

WORKDIR /opt/gaudirun

EXPOSE 8080

HEALTHCHECK --interval=15s --timeout=5s --start-period=180s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${G2M_PORT:-8080}/health" || exit 1

STOPSIGNAL SIGTERM

ENTRYPOINT ["/opt/gaudirun/bin/g2m_server"]
CMD ["--help"]
