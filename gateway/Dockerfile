# SPDX-License-Identifier: Apache-2.0
#
# Optional standalone Rust/Axum L7 sidecar gateway for GaudiRun (zero CMake/HPU coupling).

ARG RUST_IMAGE=rust:1-slim-bookworm
ARG RUNTIME_IMAGE=debian:bookworm-slim

# ---------------------------------------------------------------------------
# Stage 1: Compile release binary with locked dependencies
# ---------------------------------------------------------------------------
FROM ${RUST_IMAGE} AS builder

WORKDIR /src

COPY Cargo.toml Cargo.lock ./
COPY src/ ./src/

RUN cargo build --release --locked --bin g2m-gateway

# ---------------------------------------------------------------------------
# Stage 2: Minimal runtime image (non-root, zero build toolchain)
# ---------------------------------------------------------------------------
FROM ${RUNTIME_IMAGE} AS runtime

LABEL org.opencontainers.image.source="https://github.com/Radohead/GaudiRun" \
      org.opencontainers.image.title="GaudiRun Gateway" \
      org.opencontainers.image.description="Optional standalone Rust/Axum L7 prefix-aware sidecar gateway for GaudiRun" \
      org.opencontainers.image.licenses="Apache-2.0"

ENV DEBIAN_FRONTEND=noninteractive \
    RUST_LOG="info"

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --uid 10001 --no-create-home --shell /usr/sbin/nologin g2m-gateway \
    && mkdir -p /etc/g2m-gateway

COPY --from=builder /src/target/release/g2m-gateway /usr/local/bin/g2m-gateway
COPY config/gateway.example.toml /etc/g2m-gateway/gateway.example.toml

USER g2m-gateway

EXPOSE 8090

HEALTHCHECK --interval=15s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${GATEWAY_PORT:-8090}/health" || exit 1

STOPSIGNAL SIGTERM

ENTRYPOINT ["/usr/local/bin/g2m-gateway"]
CMD ["--config", "/etc/g2m-gateway/gateway.example.toml"]
