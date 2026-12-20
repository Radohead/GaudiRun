# SPDX-License-Identifier: Apache-2.0
#
# GaudiRun multi-stage container build for 4x / 8x Intel Gaudi2 (HL-225).
#
# Targets:
#   - runtime (default): Lean SynapseAI 1.24.1 container with compiled g2m_server,
#       g2m_direct_tool, all 181 Gaudi2 TPC .o kernels, and weight packing tools.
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

ARG BASE_IMAGE=vault.habana.ai/gaudi-docker/1.24.1/ubuntu24.04/habanalabs/pytorch-installer-2.11.0:latest
ARG RUNTIME_IMAGE=${BASE_IMAGE}
ARG VISION_BASE_IMAGE=python:3.12-slim

# ---------------------------------------------------------------------------
# Stage 1: Build C++20 server, MME capture tool, and all 181 Gaudi2 TPC kernels
# ---------------------------------------------------------------------------
FROM ${BASE_IMAGE} AS builder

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
COPY tools/scal-g2m.json \
     tools/dsv41_ep4_eplb4.json \
     tools/dsv41_ep4_placement.json \
     tools/pack_dsv41_g2w.py \
     tools/extract_dsv41_vision.py \
     ./tools/
COPY tools/test_*.cpp \
     tools/bench_engram_io.cpp \
     tools/tpc_sim_check.cpp \
     tools/kv_abi_v2_suites.hpp \
     tools/check_direct_kernels.sh \
     tools/tpc_vlm_spill_baseline.txt \
     ./tools/
COPY tools/vision_sidecar/ ./tools/vision_sidecar/

RUN cmake -S /src -B /src/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
    && cmake --build /src/build --target g2m_server g2m_direct_tool g2m_pack_engram g2m_engram_keeper g2m_tpc_objects -j"$(nproc)"

RUN mkdir -p /opt/gaudirun/bin /opt/gaudirun/tpc /opt/gaudirun/tools/vision_sidecar /opt/gaudirun/deploy \
    && install -m 0755 /src/build/g2m_server /opt/gaudirun/bin/g2m_server \
    && install -m 0755 /src/build/g2m_direct_tool /opt/gaudirun/bin/g2m_direct_tool \
    && install -m 0755 /src/build/g2m_pack_engram /opt/gaudirun/bin/g2m_pack_engram \
    && install -m 0755 /src/build/g2m_engram_keeper /opt/gaudirun/bin/g2m_engram_keeper \
    && cp /src/build/tpc/*.o /opt/gaudirun/tpc/ \
    && test "$(find /opt/gaudirun/tpc -maxdepth 1 -name '*.o' | wc -l)" -ge 181 \
    && cp /src/tools/scal-g2m.json \
          /src/tools/dsv41_ep4_eplb4.json \
          /src/tools/dsv41_ep4_placement.json \
          /opt/gaudirun/tools/ \
    && install -m 0755 /src/tools/pack_dsv41_g2w.py /opt/gaudirun/tools/pack_dsv41_g2w.py \
    && install -m 0755 /src/tools/extract_dsv41_vision.py /opt/gaudirun/tools/extract_dsv41_vision.py \
    && cp /src/tools/vision_sidecar/*.py \
          /src/tools/vision_sidecar/requirements.txt \
          /src/tools/vision_sidecar/pyproject.toml \
          /opt/gaudirun/tools/vision_sidecar/ \
    && cp -r /src/deploy/. /opt/gaudirun/deploy/ \
    && cp /src/LICENSE /src/NOTICE /src/README.md /src/README.zh-CN.md /opt/gaudirun/ \
    && /opt/gaudirun/bin/g2m_server --help >/dev/null

# ---------------------------------------------------------------------------
# Stage 2: Lean CPU-only Host Vision & Video Sidecar (zero HPU / zero HBM)
# ---------------------------------------------------------------------------
FROM ${VISION_BASE_IMAGE} AS vision-sidecar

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
# Stage 3: Default Runtime Image (Text-only by default; optional BUILD_VISION=1)
# ---------------------------------------------------------------------------
FROM ${RUNTIME_IMAGE} AS runtime

ARG BUILD_VISION=0
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/gaudirun/bin:${PATH}" \
    SCAL_CONFIG_FILE_PATH="/opt/gaudirun/tools/scal-g2m.json" \
    SCAL_CFG_FILE_PATH="/opt/gaudirun/tools/scal-g2m.json"

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        libzstd1 \
        zlib1g \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/gaudirun

COPY --from=builder /opt/gaudirun /opt/gaudirun

RUN if [ "${BUILD_VISION}" = "1" ]; then \
        python3 -m venv /opt/gaudirun/tools/vision_sidecar/.venv \
        && /opt/gaudirun/tools/vision_sidecar/.venv/bin/pip install --no-cache-dir \
            -r /opt/gaudirun/tools/vision_sidecar/requirements.txt; \
    fi

EXPOSE 8080

HEALTHCHECK --interval=15s --timeout=5s --start-period=180s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${G2M_PORT:-8080}/health" || exit 1

STOPSIGNAL SIGTERM

ENTRYPOINT ["/opt/gaudirun/bin/g2m_server"]
CMD ["--help"]
