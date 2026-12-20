<div align="center">

# GaudiRun

Standalone C++20 inference engine for **DeepSeek-V4.1-Flash** on 4x and 8x Intel Gaudi2 (HL-225)

[![Model](https://img.shields.io/badge/Model-DeepSeek--V4.1--Flash-4F46E5.svg)](#benchmarks)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C.svg)](CMakeLists.txt)
[![Hardware](https://img.shields.io/badge/Intel_Gaudi2-4x_%2F_8x_HL--225-0071C5.svg)](#quick-start)
[![Context](https://img.shields.io/badge/Context-1M_Tokens-2E8B57.svg)](#cold-prefill-16k-to-1m-and-persistent-nvme-cache)
[![Multimodal](https://img.shields.io/badge/Vision_%26_Video-0_B_HBM-FF6F00.svg)](#host-cpu-image-and-video-understanding)

**English** | [简体中文](README.zh-CN.md)

<p>
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#host-cpu-image-and-video-understanding">Vision &amp; Video</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#architecture-and-design-choices">Architecture</a> ·
  <a href="#acknowledgements-and-license">Acknowledgements</a> ·
  <a href="https://www.bilibili.com/video/BV1yJULzsE8J/">Demo Video</a>
</p>

</div>

---

**GaudiRun** is a standalone, OpenAI-compatible C++20 inference engine built primarily for **DeepSeek-V4.1-Flash** (384-expert MoE, 40 layers, 1M context, native vision and video) on 4x and 8x Intel Gaudi2 (HL-225), with no PyTorch, vLLM, or runtime graph compilation. It submits pre-built static Direct-SCAL command buffers straight to Gaudi2 hardware queues, fits a full 1M-token context window even on 4 cards through compressed KV paging and host-RAM offload, and runs the DeepSeek-V4.1-Flash vision tower on the host CPU with zero accelerator HBM overhead. Underneath the flagship `DeepSeek-V4.1-Flash` backend, the runtime, KV paging, prefix caching, adaptive speculation, and serving layers remain strictly model-agnostic so additional MoE and dense architectures can plug in cleanly.

Measured on **DeepSeek-V4.1-Flash** across three operating modes from one server binary:

| Operating Mode | Hardware Layout | Best Suited For | Verified DeepSeek-V4.1-Flash Highlights (Cold, Prefix Cache Off) |
|---|---|---|---|
| 8-card low-latency | 8x HL-225 (`DP2xTP4`) | Interactive chat, coding agents, multimodal, 1M context | `236.8 tok/s` at C=1 4K (`15.7 ms/step`), `544-568 tok/s` with Prompt Lookup, `0` stalls under 125K prefill |
| 8-card high-throughput | 8x HL-225 (`DP8xEP8`) | High-concurrency serving (`C=32` to `128`), fast prefill | `4,037-4,094 tok/s` at C=64 (4K/16K), up to `6,133 tok/s` at C=128, `35.8K tok/s` cold prefill (128K) |
| 4-card compact | 4x HL-225 (`TP4xEP4`) | Half-node 1M-context serving (up to `C=64`) | `184.5 tok/s` at C=1 4K (`20.1 ms/step`), `140.9 tok/s` at 120K offload, `1,324 tok/s` at 1M C=64 (`1.53 GiB` free HBM) |

All measurements below were collected on 4x or 8x Intel Gaudi2 HL-225 (`94.97 GiB` usable HBM per card, dual-socket Intel Xeon Platinum 8375C host, SynapseAI 1.24.1) running DeepSeek-V4.1-Flash (384-expert MoE, 40 layers, 1M context, native vision tower). Unless explicitly labeled as warm cache hits, benchmarks run cold with prefix caching disabled (`n = 3` to `5`).

---

## Benchmarks

> **Flagship Target**: `DeepSeek-V4.1-Flash` (384-expert MoE, 40 layers, 1M native context, multimodal vision and video) on 4x and 8x Intel Gaudi2 HL-225.

### Decode Scaling (Single Stream to 128 Streams, 4K to 1M)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/decode-scaling-dark.svg">
    <img src="docs/images/decode-scaling-light.svg" alt="GaudiRun decode performance from single stream to 128 streams across 4K to 1M context on 4x and 8x Intel Gaudi2" width="960">
  </picture>
</p>

At single-stream (`C=1`), 8-card low-latency mode averages `236.8 tok/s` (`15.7 ms/step`) across four domains at 4K context (peaking at `290.0 tok/s` on Chinese prose) and holds `179.8 tok/s` (`18.7 ms/step`) at 120K context. Four-card compact mode reaches `184.5 tok/s` (`20.1 ms/step`) at 4K (`186.5 tok/s` with fixed 6-token drafting) and `140.9 tok/s` (`23.5 ms/step`) at 120K with 64-slot host-RAM offload, or `156.8 tok/s` (`22.2 ms/step`) when keeping 8 slots entirely in HBM.

Under multi-stream load, 8-card high-throughput mode sustains `4,037 tok/s` (4K) and `4,094 tok/s` (16K) at `C=64`, scales to `4,839 tok/s` on short-prompt serving at `C=128` (peaking at `6,133 tok/s` on low-entropy prompts), and runs `32` concurrent `1M`-token streams purely in HBM at `88.3 ms/step` with zero host offload. Configured for 1M context across 64 slots on 4 cards, aggregate throughput reaches `1,324 tok/s` while keeping exact `1,644,550,176 B` (`1.53 GiB`) free HBM and zero command-pool evictions.

Interactive coding and agent workloads benefit from three features enabled by default:
- Suffix-matching Prompt Lookup accelerates code editing and RAG from `332-336 tok/s` to `544-568 tok/s` on 8 cards (`1.64x-1.71x`) and from `254-265 tok/s` to `289-345 tok/s` on 4 cards (`1.14x-1.30x`), bit-exact at greedy decoding and lossless at `T=0.7`.
- Guided structured output (`json_object`, `json_schema`, and tool calling) passes `100%` of single-stream and `C=32` schema checks with `99.66%` fast-accept tokens (no device-to-host round-trip) and `0.00%` overhead on unconstrained requests (`0 B` extra HBM).
- In the 125K concurrent prefill anti-stall test, 512-token prefill slicing holds an active chat stream at `ITL P50 = 26.9 ms`, `ITL P99 = 184-187 ms`, and `0` stalls while ingesting a cold 125,000-token prompt in the background.

### Cold Prefill (16K to 1M) and Persistent NVMe Cache

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/prefill-and-cache-dark.svg">
    <img src="docs/images/prefill-and-cache-light.svg" alt="GaudiRun cold prefill throughput from 16K to 1M tokens and post-restart persistent NVMe KV cache speedup" width="960">
  </picture>
</p>

With prefix caching disabled, 8-card high-throughput mode prefills at `30.0K tok/s` at 16K (`0.54 s`), `34.5K tok/s` at 32K (`0.95 s`), `35.8K tok/s` at 128K (`3.66 s`), and `25.6K tok/s` at 1M (`40.95 s`) on direct hardware benchmarks. HTTP end-to-end prefill matches closely (`30.1K`, `34.1K`, `35.6K`, and `25.8K tok/s`, passing `3/3` needle-in-a-haystack checks at 1M). Eight-card low-latency mode runs at `18.0K-20.2K tok/s` through 128K and `16.6K tok/s` at 1M (`62.98 s`).

For repeated codebases and system prompts, GaudiRun pairs an in-RAM `/dev/shm` radix prefix cache (cutting 1M TTFT from `41.2 s` to `1.48 s`, `27.8x`) with optional persistent NVMe storage (`--prefix-disk-dir`). Even after a full server restart with the RAM cache empty, NVMe persistence restores raw compressed KV blocks (`890 B/tok`) to drop 16K repository TTFT from `1.28 s` to `0.145 s` (`8.8x`), 100K repository TTFT from `6.64 s` to `0.288 s` (`23.1x`), and cached multimodal image TTFT from `2.33 s` to `0.090 s` (`25.8x`). Every restored block is guarded by IEEE CRC32 checksums, a 128-bit model fingerprint, `SIGKILL` crash safety, and per-image SHA-256 hash salting (`0%` cross-image collisions, `100%` greedy bit-exact).

### Adaptive Speculation at High Concurrency

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/adaptive-speculation-dark.svg">
    <img src="docs/images/adaptive-speculation-light.svg" alt="GaudiRun adaptive speculation via physical bucket shrinking vs fixed 6-token speculation at C=128" width="960">
  </picture>
</p>

Fixed 6-token speculation works well at low concurrency or predictable outputs, yet at `C=128` under creative prompts or higher sampling temperatures (`T=0.7-1.2`), average acceptance drops below two tokens while verification still pays for six candidates per stream. Naive token masking inside the same batch makes `C=128` `19.7%-24.1%` slower because dense projections, attention, indexing, and collectives still run at full batch width.

With adaptive speculation (`--smart-dyn-k auto`, on by default), GaudiRun tracks online acceptance and physically rebinds verification onto smaller pre-compiled batch buckets (`K=3`), or bypasses drafting completely (`K=1`, `0 ms` draft time) when entropy stays high. At `C=128`, physical bucket shrinking lifts throughput by `+18.1%` to `+44.9%` and reduces median per-token latency (`ITL P50`) by `32.4%` to `36.6%` (`+14.7%` to `+19.8%` at `C=64` and `+8.3%` to `+20.7%` on 4-card `C=16`) with `0 B` extra HBM. Output distributions remain lossless: `240/240` bit-exact on BF16-dense topologies and statistically indistinguishable at `T=0.7` (`JSD <= 0.00019 nats`).

In accuracy checks, 8-card low-latency perplexity matches the BF16 oracle (`1.656315` vs `1.656263`), batch invariance holds `0` argmax flips from `C=3` to `128`, and `215+` arbitrary speculative tree topologies match exact logits (`0/129,280` mismatches).

---

## Host-CPU Image and Video Understanding

Placing a 32-layer vision encoder inside Gaudi2 HBM permanently claims memory that LLM weights and long-context KV caches need, adding fragmentation and OOM risk even when most requests are text-only. GaudiRun runs the `926 MiB` BF16 vision tower out-of-process on the host's dual-socket Intel Xeon Platinum 8375C (AVX-512), using `0 B` of Gaudi2 HBM for the encoder. Only a `60 KiB` routing bias table loads onto the accelerator when vision is enabled.

The isolated Python sidecar (`tools/vision_sidecar/server.py`) launches 8 pre-warmed worker processes pinned to 64 host cores disjoint from the accelerator driver cores. Embeddings cross to the C++ server over a local Unix domain socket via zero-copy `/dev/shm` leases with automatic orphan reclamation and a `512 MiB` SHA-256 embedding cache (`8-11 ms` on repeat images). Native video (`video_url`) decodes purely in memory through PyAV (`av.open(io.BytesIO(...))`) using uniform temporal anchors plus scene-cut sampling (up to 32 frames, 10 minutes, or 128 MiB), creating zero temporary files on disk. Built-in request defenses handle streaming `gzip`/`zstd` decompression and block zip-bombs, 32M-pixel image bombs, SSRF redirect chains, and image-placeholder injection.

| Multimodal Workload | Measured Latency | Accuracy and Resource Audit |
|---|---|---|
| Single image OCR / counting | `~2.01 s` HTTP end-to-end | `18/18` golden logits argmax exact; `< 1.3%` impact on concurrent `C=1` HPU decode |
| 8-image concurrent cold OCR | `3.75-4.41 s` sidecar (`5.27-6.56 s` HTTP E2E) | `8/8` exact on 8-card and 4-card (`8-11 ms` on repeat cache hit) |
| 15s / 60s / 5min MP4 video | `6.45-7.78 s` / `7.37-9.02 s` / `9.86-12.41 s` (8c) | `3/3` temporal QA exact (4c: `6.47 / 7.29 / 10.16 s`), `0` temp files, `0` FD/SHM leaks |

Running vision on host AVX-512 cores works smoothly for interactive single-image and video requests, adding `< 1.3%` overhead to concurrent single-stream HPU decode. Under simultaneous 8-image cold bursts, however, all 64 worker cores saturate for `3.8-4.4 s`, and AVX-512 power throttling or virtualized KVM contention can temporarily slow concurrent HPU decode. Deployments with heavy parallel image traffic can host the same sidecar on a remote GPU (`--backend remote-gpu`) via `--vision-endpoint http://<gpu-host>:8091` while keeping `--vision-fallback-endpoint unix:///tmp/g2m_vision.sock` for automatic local CPU fallback.

---

## Quick Start

### Prerequisites

- **Accelerators and OS**: 4x or 8x Intel Gaudi2 HL-225 (`96 GiB` HBM/card), Ubuntu 22.04 or 24.04 with Intel SynapseAI 1.24.1 (`habanalabs-graph`, `habanalabs-dkms`, `/opt/habanalabs/bin/tpc-clang`). Source builds also need GCC 13+ (C++20), CMake 3.20+, Ninja, `zlib`, and `libzstd`.
- **Host RAM, Residency Protection, and Low-RAM NVMe Engram Tiering**:
  - `64 GiB` minimum (`16–64 GiB` Engram cache): Pack the `~203 GiB` Engram tables once into a `188.83 GiB` single-file `G2EP0001` archive (`g2m_pack_engram`) and stream misses from local NVMe through a `MAP_SHARED` TinyLFU row cache + cross-rank singleflight + `io_uring` `ReadFixed` `512 B` `O_DIRECT` (halving NVMe reads per miss, zero duplicate TP4 reads).
  - `128–256 GiB` recommended (NVMe sweet spot): `--engram-cache-gb 128` automatically promotes the full L1 table (`94.42 GiB`) into RAM and dedicates `33.58 GiB` (`127.7M` packed 264B rows) to L14 `O_DIRECT` caching, keeping Decode within `99.6%` of full-RAM speed (`C1 135.6` vs `136.1 tok/s`) with exact PPL.
  - `512 GiB+` optimal (zero-degradation RAM residency): Default `--engram-residency auto` prewarms and locks 2 MiB chunks while preserving `--engram-residency-reserve-gb 32` headroom, monitored by a background `mincore()` watchdog; optional `g2m_engram_keeper` keeps tables pinned across restarts for `0s` re-prewarm.
- **KV Accuracy**: Hardware-native block-wise `MXFP4` (`V41-FP4`) KV compression matches the BF16 oracle within `+0.000052` perplexity (`PPL 1.656315` vs `1.656263`, `0` argmax flips across `C=3` to `128`).
- **One-Time MME Descriptors (`mme_descs/`)**: The `~40 MiB` directory (`500` GEMM shapes, `4,478` SynapseAI text dumps) is not committed to git and cannot be generated during `docker build` (it requires 1 live Gaudi2 card). Generate it once per Gaudi2 node via `g2m_direct_tool capture ./mme_descs 0`, then keep it at `./mme_descs` or mount it read-only into Docker.

### Install and Prepare Weights

#### Option 1: Docker Compose (Recommended)

```bash
# 1. Build the core text-only GaudiRun image (SynapseAI 1.24.1)
docker compose build gaudirun

# 2. One-time per node: capture MME descriptors using 1 idle Gaudi2 card (~40 MiB)
mkdir -p ./mme_descs
docker run --rm --runtime=habana -e HABANA_VISIBLE_MODULES=0 \
  -v "$PWD/mme_descs:/out" --entrypoint /opt/gaudirun/bin/g2m_direct_tool \
  gaudirun:latest capture /out 0

# 3. Pack model safetensors into .g2w shards (use an NVMe path on 64 GiB RAM hosts)
python3 tools/pack_dsv41_g2w.py \
  --ckpt ./models/DeepSeek-V4.1-Flash \
  --out-dir /dev/shm/g2m/dsv41_ep8

# 4. Launch text-only serving on port 8080
docker compose up -d

# Or launch with the lean CPU-only image & video sidecar (shares /tmp and /dev/shm)
G2M_VISION_ENDPOINT=unix:///tmp/g2m_vision.sock docker compose --profile vision up -d
```

Set `HOST_MODELS_DIR`, `HOST_WEIGHTS_DIR`, `HABANA_VISIBLE_MODULES`, or `G2M_PROFILE=throughput` in `.env` or your shell to customize paths and presets. Pass `--build-arg BUILD_VISION=1` if you prefer bundling the vision venv inside the main container image.

#### Option 2: Prebuilt Release Tarball

Download `gaudirun-<version>-synapse1.24.1-ubuntu24.04-x86_64.tar.gz` (or `ubuntu22.04`) and its `.sha256` from GitHub Releases (or build your own with `bash tools/package_release.sh`):

```bash
sha256sum -c gaudirun-<version>-synapse1.24.1-ubuntu24.04-x86_64.tar.gz.sha256
tar -xzf gaudirun-<version>-synapse1.24.1-ubuntu24.04-x86_64.tar.gz
cd gaudirun-<version>-synapse1.24.1-ubuntu24.04-x86_64

# One-time MME capture (1 idle Gaudi2 card) + weight packing
./bin/gaudirun capture-mme ./mme_descs 0
python3 tools/pack_dsv41_g2w.py \
  --ckpt /mnt/models/DeepSeek-V4.1-Flash \
  --out-dir /dev/shm/g2m/dsv41_ep8

# Bundled tpc/*.o (181 kernels) and tools/scal-g2m.json are auto-discovered relative to bin/
./bin/gaudirun --ckpt /mnt/models/DeepSeek-V4.1-Flash --max-seq-len 1048576 --max-slots 64 --kv-paged 1
```

#### Option 3: Build from Source

```bash
# Build C++20 runtime, g2m_server, g2m_direct_tool, and all 181 TPC .o kernels
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# One-time per node: capture MME descriptors using 1 idle Gaudi2 card
./build/g2m_direct_tool capture ./mme_descs 0

# Pack safetensors into read-only EP8 .g2w shards
python3 tools/pack_dsv41_g2w.py \
  --ckpt /mnt/models/DeepSeek-V4.1-Flash \
  --out-dir /dev/shm/g2m/dsv41_ep8

# Optional: one-command Vision Sidecar dependencies + zero-HBM vision bundle
python3 -m venv tools/vision_sidecar/.venv && \
  tools/vision_sidecar/.venv/bin/pip install -r tools/vision_sidecar/requirements.txt
# Or with uv: uv sync --directory tools/vision_sidecar
python3 tools/extract_dsv41_vision.py \
  --ckpt /mnt/models/DeepSeek-V4.1-Flash \
  --out-dir /var/lib/g2m/vision \
  --shm-dir /dev/shm/g2m/vision
```

### Best-Practice Launch Presets

Built-in defaults already enable port `8080`, model name `DeepSeek-V4.1-Flash`, 32 GiB in-RAM prefix caching, adaptive speculation (`--smart-dyn-k auto`), Prompt Lookup, Guided JSON, automatic `bias_vl.bin` loading, and bounded 30-second graceful shutdown, so each preset only sets what changes per workload.

#### 1. 8-Card Daily Interactive + Image/Video + 1M Context

```bash
# Start host-CPU vision & video sidecar (defaults to unix:///tmp/g2m_vision.sock)
./tools/vision_sidecar/.venv/bin/python tools/vision_sidecar/server.py &

# Start GaudiRun (8-card low-latency mode, 1M context, 512-token anti-stall slicing, NVMe cache)
./build/g2m_server \
  --ckpt /mnt/models/DeepSeek-V4.1-Flash \
  --max-seq-len 1048576 --max-slots 64 --kv-paged 1 \
  --vision-endpoint unix:///tmp/g2m_vision.sock \
  --prefix-disk-dir /var/cache/g2m/prefix_cache
```

For remote GPU vision with local CPU fallback, replace `--vision-endpoint` with `--vision-endpoint http://<gpu-host>:8091 --vision-fallback-endpoint unix:///tmp/g2m_vision.sock`.

#### 2. 8-Card High-Concurrency Serving (`C=32` to `128`)

```bash
./build/g2m_server \
  --ckpt /mnt/models/DeepSeek-V4.1-Flash \
  --profile throughput \
  --max-seq-len 131072 --max-slots 16 --kv-paged 0
```

For zero-offload pure-HBM `32x1M` serving on 8 cards, pass `--max-seq-len 1048576 --max-slots 4 --kv-paged 0`. Add `--hcl-fp32` if your workload requires bit-exact parity across dynamic hot-replica swaps.

#### 3. 4-Card Compact 1M Context (`64` Slots, Host-RAM KV Offload)

```bash
export HABANA_VISIBLE_MODULES="0,1,2,3"
./build/g2m_server \
  --modules 0,1,2,3 \
  --ckpt /mnt/models/DeepSeek-V4.1-Flash \
  --max-seq-len 1048576 --max-slots 64 --kv-paged 1
```

For lower-latency 4-card interactive serving up to 128K with more MoE layers kept in HBM, change `--max-seq-len` to `131072`.

### Engram RAM Residency & Low-RAM NVMe Tiered Cache

For low-RAM hosts that cannot hold all `~203 GiB` of Engram tables in RAM, pack the raw `safetensors` tables once into a compact `188.83 GiB` `G2EP0001` archive (fusing each 256B INT8 weight + 8B FP16 scale into a single 264B row, halving NVMe reads per miss with 0-bit-diff AVX-512 dequantization):

```bash
./build/g2m_pack_engram \
  --ckpt /mnt/models/DeepSeek-V4.1-Flash \
  --engram-meta /dev/shm/g2m/engram_meta.bin \
  --out /mnt/nvme/dsv41_engram.g2ep
```

Then append the flags matching your available host RAM to any launch preset above:

| Available Host RAM | Recommended Flags | Behavior |
| :--- | :--- | :--- |
| **>= 512 GiB** (full RAM) | *(default)* `--engram-residency auto` | Auto-prewarms and 2 MiB-`mlock`s tables (keeps `32 GiB` reserve) with background `mincore()` rewarm watchdog. Run `./build/g2m_engram_keeper --ckpt ... --engram-meta ...` as a daemon for `0s` re-prewarm across restarts. |
| **~128 GiB Engram budget** (NVMe sweet spot) | `--engram-pack /mnt/nvme/dsv41_engram.g2ep --engram-cache-gb 128 --engram-residency prewarm --engram-io-qd 0` | Automatically promotes full **L1** (`94.42 GiB`) into RAM and dedicates **`33.58 GiB`** (`127.7M` 264B rows) exclusively to **L14** (`MAP_SHARED` TinyLFU + cross-rank singleflight + `io_uring` `ReadFixed` `512 B` `O_DIRECT`). |
| **16–64 GiB Engram budget** (small RAM) | `--engram-pack /mnt/nvme/dsv41_engram.g2ep --engram-cache-gb 64 --engram-residency off --engram-io-qd 0` | Adjust `--engram-cache-gb` (`16`–`64`) to fit free RAM; `--engram-io-qd 0` auto-aligns per-rank queue depth to the NVMe device `nr_requests` (e.g. `256`). |

**Verified 8-card Gaudi2 silicon results** (`O_DIRECT`, prefix cache disabled, `0` I/O errors, `0` singleflight timeouts):

| Configuration | Track B Decode (`C1` / `C64`) | Track B HTTP 32K Prefill (`empty` → `warmed unseen` → `repeat`) | Track A Decode (`C1` / `C64`) | Accuracy & HBM |
| :--- | :---: | :---: | :---: | :---: |
| **Full RAM hot baseline** | `136.1` / `3,220.2 tok/s` | `31.8K tok/s` | `168.7` / `1,811.5 tok/s` | `PPL 1.656315` |
| **128 GiB NVMe** (`L1` RAM + `L14` `33.6G` `O_DIRECT`) | **`135.6`** (`99.6%`) / **`2,196.4 tok/s`** | `3.46K` → `10.8K` (light warmup)* → **`32.5K`** (`102.1%`) | **`169.3`** (`100.4%`) / **`1,707.7`** (`94.3%`) | `PPL 1.656315` (`+0.000052`), 4c 1M `C64` HBM `+0 B` (`1.53 GiB` free) |
| **64 GiB NVMe** (full-cold `O_DIRECT`) | **`125.8`** (`92.4%`) / **`1,305.7 tok/s`** | `1.88K` → — → **`32.2K`** (`101.4%`) | — | `0` I/O errors, `0` timeouts |

> *In the 8-card HTTP E2E run, `10.8K tok/s` used only `62.6K` warmup tokens before feeding a brand-new unseen `32K` prompt; in CPU-only `bench_engram_io` after a `6M`-token warmup (`8` ranks `SP8`, `O_DIRECT`), unseen `32K` reached `40.7K tok/s` (`41.93 MiB` disk read). Cross-rank singleflight eliminates `4×` duplicate TP4 NVMe reads (`1.00×` actual I/O). `/health` and `/metrics` expose `resident_ratio`, cache hit rate, `sf_coalesced`, and `io_uring` counters. See [`docs/engram_residency_nvme_empirical_report.md`](docs/engram_residency_nvme_empirical_report.md) for the full methodology and breakdown.

### OpenAI-Compatible API Examples

```bash
# Text chat completion
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "DeepSeek-V4.1-Flash",
    "messages": [{"role": "user", "content": "Summarize how static command buffers avoid runtime compilation."}],
    "max_tokens": 128,
    "temperature": 0.0
  }'

# Image or video input (replace image_url with video_url and data:video/mp4;base64,... for MP4)
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "DeepSeek-V4.1-Flash",
    "messages": [{
      "role": "user",
      "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,<BASE64_PNG>"}},
        {"type": "text", "text": "Read the invoice number and total amount."}
      ]
    }],
    "max_tokens": 128
  }'

# Per-rank HBM, rolling ITL quantiles, and RoCEv2 NIC health
curl -s http://127.0.0.1:8080/health | jq '{status, topology, itl, roce}'
curl -s http://127.0.0.1:8080/metrics | head -n 20
```

For systemd service templates, see [`deploy/README.md`](deploy/README.md). For advanced options, internal module boundaries, verification commands, and adding new model backends, see [`docs/architecture.md`](docs/architecture.md).

---

## Architecture and Design Choices

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/architecture-overview-dark.svg">
    <img src="docs/images/architecture-overview-light.svg" alt="GaudiRun high-level architecture: OpenAI C++20 gateway, host-CPU vision sidecar, adaptive control plane, and Direct-SCAL bare-metal engine" width="960">
  </picture>
</p>

Two architectural choices shape GaudiRun. First, execution bypasses Synapse runtime graph compilation by assembling static Direct-SCAL engine command buffers once, patching a few address and position fields via PDMA each step, and driving Gaudi2's MME, 24 TPC cores, 48 MiB on-chip SRAM, and RoCEv2 collectives directly on stock SynapseAI 1.24.1. Second, multimodal encoding stays out of process on host CPU cores over `/dev/shm`, keeping accelerator HBM dedicated to model weights and KV cache.

Beyond those route choices, two mechanisms are original to GaudiRun:
1. Fitting a 384-expert MoE, 1M context, and 64 slots into 4x96 GiB cards: GaudiRun combines hardware-native `288 B/row` compressed `V41-FP4` KV blocks, a unified `544 KiB` elastic page pool, and selective host-RAM offload that keeps Indexer keys resident in HBM while streaming cold KV rows over PCIe PDMA, holding exact `1,644,550,176 B` free HBM with zero command-pool evictions.
2. Physical bucket shrinking for adaptive speculation: rather than masking tokens inside an oversized verification batch, `--smart-dyn-k auto` dynamically rebinds verification onto smaller already-compiled batch buckets (`B16 -> B8` at `K=3`, or `B16 -> B4` with a `0 ms` draft bypass at `K=1`), raising throughput by `+18%` to `+45%` and cutting `ITL P50` by `32%` to `37%` at `C=128` with `0 B` extra HBM.

Three hardware limits shape deployment choices:
- Slicing a background 125K cold prefill into 512-token chunks keeps interactive chat streams responsive (`ITL P99 = 184-187 ms`, `0` stalls) while spreading that background prefill over `~76 s`; batch-focused deployments should run `--profile throughput`.
- On 4 cards with host-RAM KV offload, single-stream decode stays at `140.9-184.5 tok/s`, while multi-stream long-context decode becomes PCIe-bandwidth-bound once active contexts exceed the on-HBM decode window; use 8-card pure-HBM `32x1M` mode when offload-free concurrency is needed.
- Eight-card high-throughput mode defaults to BF16 collectives for peak speed (`Oracle 4/4` match); pass `--hcl-fp32` (~`2.9%` short-prompt cost) when bit-exact parity across dynamic hot-replica swaps is required.

On the operations side, `/health` and Prometheus `/metrics` report per-rank HBM, rolling per-token latency quantiles, and non-blocking RoCEv2 counters across 192 ports, and `SIGINT`/`SIGTERM` cleanly drains active SSE streams before releasing `/dev/accel` handles.

### Model-Agnostic Foundation and Adding New Models

Although `DeepSeek-V4.1-Flash` is the first production backend, GaudiRun is built as a reusable multi-model Gaudi2 inference foundation rather than a one-off hardcoded engine. Its core libraries (`g2m_runtime`, `g2m_serving`, and `g2m_text`) are verified by a standalone link-isolation binary to contain `0` model-specific symbols. Any new MoE or dense model can plug in by implementing [`include/g2m/model_backend.hpp`](include/g2m/model_backend.hpp) and its layer execution plans, inheriting the rest of the stack out of the box:

- Direct-SCAL static command buffers and 4-card / 8-card multi-card collectives.
- Paged KV pool, host-RAM offload, and in-RAM plus persistent NVMe prefix caching.
- Adaptive speculative decoding (`--smart-dyn-k auto`), Prompt Lookup, and Guided JSON / tool calling.
- OpenAI HTTP/SSE gateway, host-CPU multimodal vision and video sidecar, Prometheus `/metrics`, and graceful teardown.

See [`docs/architecture.md`](docs/architecture.md) for the step-by-step guide to onboarding new models such as Qwen3 / Qwen-MoE, GLM, and DeepSeek-V5, and see [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`SECURITY.md`](SECURITY.md) for contribution and security policies.

---

## Acknowledgements and License

GaudiRun stands on the shoulders of the Intel Gaudi2 open-source community, and we owe special thanks to three representative pioneers:

1. [`1CatAI/1Cat-vLLM-Gaudi`](https://github.com/1CatAI/1Cat-vLLM-Gaudi) (Apache-2.0): Pioneer of modern model adaptation and open community exploration on Intel Gaudi2, whose engineering work and public studies lit the trail for everyone else.
2. [`JChen-318/GaudiInfer`](https://github.com/JChen-318/GaudiInfer) (Apache-2.0): Pioneer of bare-metal C++20 Direct-SCAL single-card inference on Gaudi2, setting a high engineering bar for native execution.
3. [`tracycam/GaudiRT`](https://github.com/tracycam/GaudiRT) (Apache-2.0): Pioneer of low-level Gaudi2 runtime and kernel tooling, pushing bare-metal hardware abstractions to a new level.

We also gratefully build upon foundational MIT and Apache-2.0 components from [`HabanaAI/synapseai-core`](https://github.com/HabanaAI/synapseai-core), [`HabanaAI/hcl`](https://github.com/HabanaAI/hcl), [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp), [`yhirose/cpp-httplib`](https://github.com/yhirose/cpp-httplib), and [`nlohmann/json`](https://github.com/nlohmann/json); see [`NOTICE`](NOTICE) for full third-party attribution and license details.

Finally, a warm shout-out to **Gemini (Neon)** for staying up through countless late nights untangling hardware specs, tuning kernels, and writing code together.

Licensed under the **Apache License, Version 2.0**. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
