<div align="center">

# GaudiRun

Standalone multi-model C++20 inference engine for **DeepSeek-V4.1-Flash** & **Mistral 5** on 1x–8x Intel Gaudi2 (HL-225)

[![Models](https://img.shields.io/badge/Models-DeepSeek--V4.1--Flash_%7C_Mistral_5-4F46E5.svg)](#benchmarks)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C.svg)](CMakeLists.txt)
[![Hardware](https://img.shields.io/badge/Intel_Gaudi2-1x--8x_HL--225-0071C5.svg)](#quick-start)
[![Prefill](https://img.shields.io/badge/Cold_Prefill-Up_to_35.8K_tok%2Fs-0EA5E9.svg)](#cold-prefill-16k-to-1m-and-persistent-nvme-cache)
[![Context](https://img.shields.io/badge/Context-1M_Tokens-2E8B57.svg)](#cold-prefill-16k-to-1m-and-persistent-nvme-cache)
[![Multimodal](https://img.shields.io/badge/Vision_%26_Video-0_B_HBM-FF6F00.svg)](#host-cpu-and-hpu-streaming-vision-and-video)

**English** | [简体中文](README.zh-CN.md)

<p>
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#host-cpu-and-hpu-streaming-vision-and-video">Vision &amp; Video</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#optional-rust-async-sidecar-gateway-gateway">Rust Gateway</a> ·
  <a href="#architecture-and-key-ideas">Architecture</a> ·
  <a href="#whats-new-in-v210-ranked-by-impact">What's New</a> ·
  <a href="docs/RELEASE_NOTES_v2.1.1.md">Release Notes (v2.1.1)</a> ·
  <a href="#acknowledgements-and-license">Acknowledgements</a> ·
  <a href="https://www.bilibili.com/video/BV1yJULzsE8J/">Demo Video</a>
</p>

</div>

---

**GaudiRun** is a standalone, OpenAI-compatible C++20 inference engine for **1x–8x Intel Gaudi2 (HL-225)** with no PyTorch, vLLM, or runtime graph compilation. A single `g2m_server` binary (`--arch auto | dsv41 | mistral5`) runs both **DeepSeek-V4.1-Flash** (384-expert MoE, 1M context, zero-HBM host-CPU / streaming HPU vision & video) and **Mistral 5 (`NemoChonk-Nano-95B-A7B-Preview`)** (512-expert MXFP4 MoE, MTP-3, on-HPU Pixtral Vision, zero Synapse MME capture, native RoCEv2). Driven by static Direct-SCAL command buffers, GaudiRun delivers standout **long-context prefill**: up to **`35.8K tok/s` cold** (`128K` in `3.66 s`, `1M` in `40.95 s`), **`27.8x` warm Radix hits** (`1M` in `1.48 s`), **`23.1x` post-restart NVMe hits** (`100K` in `0.288 s`), and **`34x–103x` partial prefix hits beyond 64K** (`750K` in `0.46–1.40 s`).

**v2.1.0** is proven across a **`12h30m+`** continuous 4-card 1M production soak (`2,230` requests, `5.60M` generated tokens, `0` crashes, `0` code-pool evictions, `0` idle KV frame audit violations, `100%` native collective fast path), introducing ScaleUpArc native RDMA collectives, dynamic multi-stream scheduling & memory hardening, zero-HBM streaming HPU vision & LGPL video for DeepSeek-V4.1-Flash, an optional standalone Rust/Axum L7 sidecar gateway, C++20 safety hardening, and a slim PyTorch-free Docker runtime.

| Model & Mode | Layout | Best For | Prefill & Prefix Reuse Highlights | Cold Decode Highlights |
| :--- | :--- | :--- | :--- | :--- |
| **DeepSeek-V4.1-Flash** · 8c interactive | 8x HL-225 (`DP2xTP4`) | Chat, coding agents, vision/video, 1M | `18.0K–20.2K tok/s` cold; `750K` partial hit `0.46–1.40 s` | `236.8 tok/s` C=1 4K, `544–568` Prompt Lookup |
| **DeepSeek-V4.1-Flash** · 8c throughput | 8x HL-225 (`DP8xEP8`) | High concurrency (`C=32–128`), fast prefill | **`30.0K–35.8K tok/s` cold** (`1M 40.95 s`); `1M` Radix `1.48 s` | `4,037–4,094 tok/s` C=64, peak `6,133` C=128, `32x1M` HBM |
| **DeepSeek-V4.1-Flash** · 4c compact | 4x HL-225 (`TP4xEP4`) | Half-node 1M serving (up to `C=64`) | `1M` paged + host offload; `120K` Needle **`25.9K–27.7K`**; `3,855` KV cap | `184.5 tok/s` C=1 4K (`-16.9%` step), `140.9` 120K, `1,324` 1M C=64 |
| **Mistral 5** (`NemoChonk-Nano-95B`) | 1x / 2x / 4x HL-225 | Flexible 1–4 card serving, HPU vision | `2c TP2` 64K `4.53K`; `4c TP4` 64K **`4.72K–7.48K`**, `9/9` Needle | `DP4` `C=32 1,284–1,293`; `TP2` `C=1 192.8/228.9` |

Measured on 1x–8x HL-225 (`94.97 GiB` usable HBM/card, dual-socket Xeon Platinum 8375C, SynapseAI 1.24.1). Unless marked as cache hits, benchmarks run cold with prefix caching disabled.

---

## Benchmarks

> *Note: The four benchmark charts below retain the verified `v2.0` baseline curves; the accompanying prose highlights incremental `v2.1.0` real-silicon gains.*

### Decode Scaling (Single Stream to 128 Streams, 4K to 1M)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/decode-scaling-dark.svg">
    <img src="docs/images/decode-scaling-light.svg" alt="GaudiRun decode performance from single stream to 128 streams across 4K to 1M context on 4x and 8x Intel Gaudi2" width="960">
  </picture>
</p>

On **DeepSeek-V4.1-Flash**, 8-card low-latency averages `236.8 tok/s` (`15.7 ms/step`) at C=1 4K (peaking at `290.0 tok/s`) and holds `179.8 tok/s` at 120K; 4-card compact reaches `184.5 tok/s` at 4K (with v2.1.0 cutting 50 MHz HW step span `-16.9%` to `16.79 ms` and 120K verify `-16.1%` to `20.66 ms`) and `140.9 tok/s` at 120K with 64-slot offload (`156.8 tok/s` pure HBM). At high concurrency, 8-card throughput sustains `4,037 / 4,094 tok/s` at C=64 (4K/16K), peaks at `6,133 tok/s` at C=128, and runs `32x1M` purely in HBM (`88.3 ms/step`); 4-card 1M hits `1,324 tok/s` at C=64, while ScaleUpArc native RDMA expands KV capacity to the full `3,855/3,855` frame ceiling (`+125–127` frames) plus `+197.5 MiB/card` spare HBM with zero command-pool evictions.

- **Prompt Lookup**: lifts code editing / RAG from `332–336` to `544–568 tok/s` on 8c (`289–345` on 4c), greedy bit-exact.
- **Guided JSON & code quality**: `100%` valid tool-calling JSON (`>90%` Guided fast-accept, `0.00%` unconstrained overhead); HumanEval 164 (`T=0.0`) achieves **`160/164 (97.56%)`** with `0` `SyntaxError` and `0` `IndentationError`.
- **Concurrent prefill anti-stall**: 512-token slicing keeps active chat at `ITL P50 = 26.9 ms`, `P99 = 184–187 ms`, `0` stalls; v2.1.0 cuts multi-stream short-request queue wait p95 by **`5.0x–5.1x`** (`7.72 s` -> `1.52–1.55 s`).

### Cold Prefill (16K to 1M) and Persistent NVMe Cache

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/prefill-and-cache-dark.svg">
    <img src="docs/images/prefill-and-cache-light.svg" alt="GaudiRun cold prefill throughput from 16K to 1M tokens and post-restart persistent NVMe KV cache speedup" width="960">
  </picture>
</p>

Cold prefill in 8-card throughput mode reaches `30.0K tok/s` at 16K (`0.54 s`), `34.5K` at 32K (`0.95 s`), **`35.8K` at 128K (`3.66 s`)**, and **`25.6K` at 1M (`40.95 s`)** — matching HTTP E2E (`30.1K–35.6K`, `1M 25.8K`, `3/3` Needle). Eight-card interactive holds `18.0K–20.2K tok/s` (`1M 16.6K`), and 4-card 1M 120K Needle reaches **`25.9K–27.7K tok/s`** (`+57.8%`, `8/8` PASS).

For repeated prompts, in-RAM Radix caching cuts 1M TTFT from `41.2 s` to **`1.48 s` (`27.8x`)**. With optional NVMe persistence (`--prefix-disk-dir`), even a cold restart drops 16K TTFT to `0.145 s` (`8.8x`), 100K to **`0.288 s` (`23.1x`)**, and cached images to `0.090 s` (`25.8x`) — guarded by CRC32, model fingerprints, crash safety, and per-image SHA-256 salting. Beyond 64K, partial prefix hits avoid TTFT cliffs (`750K` cold `47.6 s` → **`0.46–1.40 s`**, `34x–103x`); under concurrent 4-card 1M multi-turn bursts, non-256-aligned cache-hit tail prefill sustains **`16.5K tok/s`** (`3.1x–3.3x` faster with `--chunk-active-slice-toks 4096`).

### Adaptive Speculation at High Concurrency

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/adaptive-speculation-dark.svg">
    <img src="docs/images/adaptive-speculation-light.svg" alt="GaudiRun adaptive speculation via physical bucket shrinking vs fixed 6-token speculation at C=128" width="960">
  </picture>
</p>

Naive masking inside fixed 6-token verification wastes static compute and slows C=128 by `19.7%–24.1%`. Enabled by default (`--smart-dyn-k auto`), GaudiRun physically rebinds high-entropy requests onto smaller pre-compiled buckets (`K=3`) or bypasses drafting (`K=1`, `0 ms` draft), gaining **`+18.1%` to `+44.9%` throughput** and **`-32.4%` to `-36.6%` `ITL P50`** at C=128 with `0 B` extra HBM. Four-card 1M Gold Oracle accuracy passes `6/6` suites (`PPL 1.657466` vs `1.663207` BF16 oracle) with `0` argmax flips across `C=3–128`.

### Mistral 5 (`NemoChonk-Nano-95B`): Best 1-Card, 2-Card & 4-Card Regimes

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/mistral5-benchmarks-dark.svg">
    <img src="docs/images/mistral5-benchmarks-light.svg" alt="Mistral 5 best 1-card, 2-card TP2, and 4-card TP4/DP2xTP2/DP4 decode and prefill regimes on Intel Gaudi2" width="960">
  </picture>
</p>

- **1-Card (`262K`)**: fits on one 96 GiB HL-225 (`17.2 GiB` free), `~3.7K tok/s` 64K prefill, `113.4` (`B=1`) / `363.5 tok/s` (`B=8`) raw decode; scales cleanly to `4c DP4`.
- **2-Card `TP2` (`262K`, best 2c interactive & prefill)**: `42.4 GiB` free, `62K` cold prefill `4.53K tok/s` (`13.7 s`, `64K 3/3` Needle), `C=1 192.8 E2E / 228.9 steady` (`13.9 ms` ITL, short-prompt), `C=8 438.3 / 519.0 steady`.
- **4-Card (`TP4` 1M / `DP2xTP2` 512K / `DP4` 262K)**: `TP4` keeps `57.9 GiB` free, 64K prefill **`4.72K–7.48K tok/s`**, `64K/256K/1M 9/9` Needle, `C=1 160–163` multi-domain (`64K 178.9`, `1M 106.9`), `C=8 489.5`; `--profile throughput` hits `C=8 546–572` (`DP2xTP2`, 512K) or **`C=32 1,284–1,293 tok/s`** (`DP4`, 262K).

> All `555` text + `40` Pixtral vision MME templates synthesize natively on host (zero Synapse capture). On-HPU Pixtral Vision uses `~3.3 GiB` HBM on Rank 0 (images supported, `4/4` FP32 parity, `120.5 ms` smoke TTFT, `1024 MiB` host-RAM LRU cache); `video_url` video and remote URLs use the optional CPU sidecar via `--vision-fallback-endpoint`. (Zero-HBM `--vision-hpu-mode stream` and native `--video-decoder libav` apply to DeepSeek-V4.1-Flash.)

---

## Host-CPU and HPU Streaming Vision and Video

For **DeepSeek-V4.1-Flash**, GaudiRun supports two zero-permanent-HBM multimodal paths:
- **Host AVX-512 Sidecar**: runs the `926 MiB` BF16 vision tower out-of-process (`tools/vision_sidecar/server.py`, 8 workers, `/dev/shm` zero-copy, `1024 MiB` SHA-256 LRU cache), leaving **`100%` of HBM** for weights and KV (only a `60 KiB` routing bias on HPU), with built-in decompression/pixel-bomb and SSRF defenses.
- **Native On-HPU Streaming Vision & LGPL Video (v2.1.0, DeepSeek-V4.1-Flash)**: pass `--vision-hpu-mode stream` for zero-permanent-HBM native HPU vision encoding (`cos >= 0.9989`), paired with two-stage metadata caching (`--vision-meta-cache-mb 16`, Issue #9) and dynamic `dlopen` LGPL FFmpeg in-memory video decoding (`--video-decoder libav`, strictly rejecting GPL builds).

| Workload | Measured Latency | Parity & Overhead |
| :--- | :--- | :--- |
| Single image OCR / VQA | `~2.01 s` HTTP E2E | `18/18` argmax exact; `< 1.3%` impact on concurrent HPU decode |
| 8-image cold burst OCR | `3.75–4.41 s` sidecar (`5.27–6.56 s` E2E) | `8/8` exact (`8–11 ms` on cache hit) |
| 15s / 60s / 5min MP4 video | `6.45–7.78` / `7.37–9.02` / `9.86–12.41 s` (8c) | `3/3` temporal QA exact, `0` temp files, `0` leaks |

Under heavy parallel image bursts, deploy the same sidecar remotely with `--vision-endpoint http://<gpu-host>:8091 --vision-fallback-endpoint unix:///tmp/g2m_vision.sock` for automatic local CPU fallback.

---

## Quick Start

### Prerequisites

- **Hardware & OS**: 1x–8x Intel Gaudi2 HL-225 (`96 GiB` HBM/card), Ubuntu 22.04/24.04 with SynapseAI 1.24.1 (`tpc-clang`). Source builds need GCC 13+ (C++20), CMake 3.20+, Ninja, `zlib`, `libzstd` (optional Rust gateway needs Rust 1.80+).
- **Host RAM (DeepSeek-V4.1-Flash)**: `64 GiB` minimum (NVMe Engram tiering), `128–256 GiB` sweet spot (`99.6%` decode speed), `512 GiB+` full-RAM residency.
- **MME Descriptors**: DeepSeek-V4.1-Flash requires a one-time `~40 MiB` capture per node (`g2m_direct_tool capture ./mme_descs 0` on 1 idle card). **Mistral 5 requires zero MME capture.**
- **KV Accuracy**: Native `MXFP4` KV passes 4-card 1M Gold Oracle (`PPL 1.657466` vs `1.663207` BF16 oracle, `6/6` PASS, `0` argmax flips across `C=3–128`).

### Install

#### Option 1: Docker Compose (Recommended)

```bash
# Build the PyTorch-free slim Ubuntu 24.04 runtime image locally (gaudirun:latest):
docker compose build gaudirun

# DeepSeek-V4.1-Flash: one-time MME capture (1 idle card) + weight packing
mkdir -p ./mme_descs ./weights
docker run --rm --runtime=habana -e HABANA_VISIBLE_MODULES=0 \
  -v "$PWD/mme_descs:/out" --entrypoint /opt/gaudirun/bin/g2m_direct_tool \
  gaudirun:latest capture /out 0
python3 tools/pack_dsv41_g2w.py --ckpt ./models/DeepSeek-V4.1-Flash --out-dir ./weights/dsv41_ep8

docker compose up -d                                                                     # pure engine (:8080, 100% unchanged)
docker compose --profile gateway up -d                                                   # optional: + Rust L7 gateway (:8090)
G2M_VISION_ENDPOINT=unix:///tmp/g2m_vision.sock docker compose --profile vision up -d   # + CPU vision/video sidecar
M5_MODULES=0,1 docker compose --profile mistral5 up -d                                   # Mistral 5 (no MME capture!)
```

Customize `HOST_MODELS_DIR` (default `./models`), `HOST_WEIGHTS_DIR` (default `./weights`; set `/dev/shm/g2m` on 512 GiB+ hosts for faster load), `HOST_PREFIX_CACHE_DIR` (default `./cache/g2m`), `HABANA_VISIBLE_MODULES`, `G2M_PROFILE`, or `M5_MODULES` (`0` / `0,1` / `0,1,2,3`) via shell or `.env`. Pass `--build-arg BUILD_VISION=1` to bundle the vision venv inside the main image.

#### Option 2: Prebuilt Release Tarball

Download `gaudirun-<version>-synapse1.24.1-ubuntu24.04-x86_64.tar.gz` (or build with `bash tools/package_release.sh`), verify `.sha256`, extract, run `./bin/gaudirun capture-mme ./mme_descs 0` (DSV4.1 only), pack weights, and launch `./bin/gaudirun` (`tpc/*.o` and `scal-g2m.json` are auto-discovered).

#### Option 3: Build from Source

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
./build/g2m_direct_tool capture ./mme_descs 0   # DSV4.1 only, one-time per node
python3 tools/pack_dsv41_g2w.py --ckpt /path/to/DeepSeek-V4.1-Flash --out-dir ./weights/dsv41_ep8
```

### Recommended Launch Presets

Replace `/path/to/...` with your local checkpoint directory (storing packed `./weights/...` on fast NVMe persists across reboots and avoids filling `/dev/shm` on `<= 256 GiB` hosts; `512 GiB+` hosts may optionally pack into `/dev/shm/g2m/...` for faster cold starts). Defaults already enable port `8080`, 32 GiB proportionally planned `/dev/shm` prefix cache, adaptive speculation (`--smart-dyn-k auto`), Prompt Lookup, Guided JSON, 30 s graceful shutdown, and native ScaleUpArc RDMA collectives (`--comm-backend auto` -> `native` on 4c/8c DSV4.1 and TP4 Mistral 5; pass `--comm-backend hcl` to override). On 8-card EP8 topologies, FP32 MoE collectives (`--comm-rs-fp32 1`) are enabled by default (`--comm-rs-fp32 0` to opt out).

**DeepSeek-V4.1-Flash:**

- **8-card interactive + multimodal + 1M** (start `tools/vision_sidecar/server.py &` first if using the CPU sidecar):
  ```bash
  ./build/g2m_server --ckpt /path/to/DeepSeek-V4.1-Flash --weights ./weights/dsv41_ep8 \
    --max-seq-len 1048576 --max-slots 64 --kv-paged 1 \
    --vision-endpoint unix:///tmp/g2m_vision.sock --prefix-disk-dir ./cache/prefix_cache
  ```
- **8-card high-concurrency (`C=32–128`)** — add `--max-seq-len 1048576 --max-slots 4 --kv-paged 0` for pure-HBM `32x1M`:
  ```bash
  ./build/g2m_server --ckpt /path/to/DeepSeek-V4.1-Flash --weights ./weights/dsv41_ep8 \
    --profile throughput --max-seq-len 131072 --max-slots 16 --kv-paged 0
  ```
- **4-card compact 1M** (host-RAM KV offload; recommended `--chunk-active-slice-toks 4096` sustains `16.5K tok/s` unaligned cache-hit tail prefill; use `--max-seq-len 131072` for lower-latency short-context):
  ```bash
  HABANA_VISIBLE_MODULES=0,1,2,3 ./build/g2m_server --modules 0,1,2,3 \
    --ckpt /path/to/DeepSeek-V4.1-Flash --weights ./weights/dsv41_ep8 \
    --max-seq-len 1048576 --max-slots 64 --kv-paged 1 --chunk-active-slice-toks 4096
  ```

**Mistral 5 (`NemoChonk-Nano-95B-A7B-Preview`) — zero MME capture:**

```bash
python3 tools/pack_mistral5_g2w.py --model-dir /path/to/NemoChonk-Nano-95B-A7B-Preview --out ./weights/mistral5_nano.g2w
# Optional on-HPU Pixtral vision bundle:
python3 tools/extract_mistral5_vision.py --ckpt /path/to/NemoChonk-Nano-95B-A7B-Preview --out-dir ./weights/vision --shm-dir ./weights/vision

./build/g2m_server --arch mistral5 --modules 0,1 \
  --ckpt /path/to/NemoChonk-Nano-95B-A7B-Preview --weights ./weights/mistral5_nano.g2w \
  --port 8082 --max-seq-len 262144 --prefix-cache-mb 16384
```

Best parameters by card count:
- **1-card (`262K`)**: `--modules 0 --max-seq-len 262144`
- **2-card `TP2` (`262K`, best 2c interactive & prefill)**: `--modules 0,1 --max-seq-len 262144`
- **4-card `TP4` (`1M`, best long-context)**: `--modules 0,1,2,3 --max-seq-len 1048576`
- **4-card throughput**: add `--profile throughput` (auto-picks `DP4` at `262K` or `DP2xTP2` at `512K`)
- **Optional**: add `--vision-endpoint hpu://./weights/vision/mistral5_vision.bin` (or an absolute `hpu:///path/to/mistral5_vision.bin`) for on-HPU Pixtral images (pair with `--vision-fallback-endpoint unix:///tmp/g2m_vision.sock` for video/remote URLs; `--vision-hpu-mode stream` and `--video-decoder libav` are DeepSeek-V4.1-only). TP4 defaults to native ScaleUpArc RDMA via `--comm-backend auto`.

### Optional Rust Async Sidecar Gateway (`gateway/`)

v2.1.0 ships an optional, standalone Rust/Axum asynchronous L7 gateway in [`gateway/`](gateway/README.md) with **zero coupling** to the C++ engine (independent Cargo workspace, zero CMake/FFI dependency, `#![forbid(unsafe_code)]`, strictly permissive crate licenses):

- **Progress-aware streaming timeouts**: separates prefill TTFT (`300s`) from per-token streaming stall detection (`120s`, reset only on substantive SSE `data:` chunks).
- **Unified `/v1/radix_digest` v2 global prefix routing & `KV >= 90%` overflow**: tokenizer-free canonical hashing shared with the C++ engine via a single cross-language vector fixture (`tests/fixtures/radix_canon_v2_vectors.json`), automatic overflow away from saturated or unhealthy backends, and `X-G2M-Tenant` isolation.
- **Multi-protocol translation**: lossless streaming/non-streaming translation for Anthropic Messages (`/v1/messages`) and OpenAI Responses (`/v1/responses`), plus 3-level DRR backpressure queuing.

Direct `docker compose up -d` remains 100% pure-engine; opt in with `docker compose --profile gateway up -d`. See [`gateway/README.md`](gateway/README.md) and [`gateway/docs/radix_digest_contract.md`](gateway/docs/radix_digest_contract.md).

### Engram RAM Residency & Low-RAM NVMe Tiering

On hosts below 512 GiB RAM, pack DeepSeek-V4.1's `~203 GiB` Engram tables once into a `188.83 GiB` single-file archive (`./build/g2m_pack_engram --ckpt ... --engram-meta ... --out /path/to/dsv41_engram.g2ep`). At runtime, shared TinyLFU caching + cross-rank singleflight + `io_uring` `O_DIRECT` eliminate duplicate TP4 reads and cut miss I/O in half:

- **`>= 512 GiB` (default)**: `--engram-residency auto` prewarms and 2 MiB-locks tables while budgeting `--prefix-cache-mb` headroom (plus `32 GiB` reserve), with background rewarm monitoring and optional `g2m_engram_keeper` for `0 s` restart reuse.
- **`~128 GiB` budget (sweet spot)**: append `--engram-pack /path/to/dsv41_engram.g2ep --engram-cache-gb 128 --engram-residency prewarm --engram-io-qd 0` — pins full L1 in RAM and caches L14 on NVMe, holding **`99.6%` of full-RAM C=1 decode** (`135.6` vs `136.1 tok/s`, exact PPL, `+0 B` HBM).
- **`16–64 GiB` budget**: same flags with `--engram-cache-gb 64 --engram-residency off` (`92.4%` C=1 decode, `0` I/O errors). Full architecture: [`docs/architecture.md`](docs/architecture.md).

### Beyond-64K Partial Prefix Recovery (Issue #5)

To eliminate partial prefix-cache TTFT cliffs above 64K and expose per-phase timings via `usage.prompt_cache_timing` (`cache_source`, `prefill_stage_used`, `restore_ms`, `stage_upload_ms`, `tail_prefill_ms`):

- **Radix-over-parked routing + overlapped 256-token prefill** keep warm hits on the fast path while respecting SWA bounds.
- **Stack-local 8K MME Streaming Indexer & 4K/8K chunked tiles** speed up dynamic tails and 4-card 140K indexing (`-33%` to `-43%`) with `+0 B` permanent HBM.
- **Native multi-DP parked-slot promotion** routes `delta > 16` tails onto full-cluster prefill staging even when `--prefix-cache-mb 0`, with zero `/dev/shm` leaks.
- **Headline 8-card result**: `750K` cold `47.6 s` → **`0.46–1.40 s`** (`34x–103x`); with `--prefix-cache-mb 0`, `512K + 1038` completes in `1.82 s` vs `30.7 s` cold (`4/4` exact parity).

### OpenAI API & Sampling Defaults

Both models default to **`temperature = 1.0`, `top_p = 1.0`** when omitted (matching OpenAI and avoiding greedy loops on DeepSeek-V4.1); override with `G2M_DEFAULT_TEMPERATURE` / `G2M_DEFAULT_TOP_P`. Requests also accept `min_p`, `repetition_penalty` (or `repeat_penalty`), `top_k`, `presence_penalty`, `frequency_penalty`, and `seed`. Pass `"temperature": 0.0` for deterministic evals.

> **Sampling throughput note (Issue #10, `Refs #10`)**: **v2.1.1** ships an interim hotfix (`+0 B` HBM, zero new env vars) that raises 4-card 1M DeepSeek-V4.1-Flash `C16 (1×520K + 15×4K)` stochastic (`temperature = 1.0`) decode throughput from `~51%` to **`~93.7%`** of greedy (`temperature = 0.0`) (`95.0%` on `16×4K`) via HPU-parallel batched stochastic drafting (`B <= 16`), isolated greedy/stochastic `SmartDynK` calibration, mixed-context latency modeling, minimal-span TP4 fallback gathers, and persistent multi-threaded CPU verification — while also fixing an empty proposal-table edge case in lossless verification. **Issue #10 remains open** for the long-term root fix (widening single-pass batched stochastic drafting to `B = 64/128` and moving exact on-chip normalizer `Z`, target sampling, and lossless Eq.11 verification fully onto the HPU); see [`docs/RELEASE_NOTES_v2.1.1.md`](docs/RELEASE_NOTES_v2.1.1.md). Use `--smart-dyn-k fixed3` / `fixed6` for fixed-depth A/B benchmarks.

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"DeepSeek-V4.1-Flash","messages":[{"role":"user","content":"Compute 17 * 23."}],"max_tokens":64,"temperature":0.0}'

# Multimodal (replace image_url with video_url + data:video/mp4;base64,... for MP4)
curl -s http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"DeepSeek-V4.1-Flash","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,<BASE64>"}},{"type":"text","text":"Read the total."}]}],"max_tokens":128}'

curl -s http://127.0.0.1:8080/health | jq '{status, topology, itl, roce}'
```

For systemd templates, CLI flags, and onboarding new models, see [`deploy/README.md`](deploy/README.md) and [`docs/architecture.md`](docs/architecture.md).

---

## Architecture and Key Ideas

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/architecture-overview-dark.svg">
    <img src="docs/images/architecture-overview-light.svg" alt="GaudiRun high-level architecture: OpenAI C++20 gateway, host-CPU vision sidecar, adaptive control plane, and Direct-SCAL bare-metal engine" width="960">
  </picture>
</p>

- **Static Direct-SCAL execution**: pre-built command buffers patched in place each step bypass runtime graph compilation, driving MME, 24 hardware TPC cores (258 direct TPC VLIW kernels), 48 MiB SRAM (with optional 2.5 MiB unified code pool), and RoCEv2 directly on stock SynapseAI 1.24.1 (with Mistral 5 synthesizing all MME templates natively on host).
- **ScaleUpArc native RDMA collectives**: `--comm-backend auto` defaults to `native` on 4c/8c DeepSeek-V4.1 and TP4 Mistral 5 (preserving `--comm-backend hcl`), freeing `+125–127` KV frames (`3,855/3,855` ceiling) and `+197.5 MiB/card` HBM on 4c 1M with 100% TPC collective fast paths.
- **4-card 1M MoE + 64 slots**: compressed `288 B/row` MXFP4 KV, a unified `544 KiB` elastic page pool, selective host-RAM offload, continuous idle KV auditing, and 2 MiB THP Host PMMU recovery keep Indexer keys in HBM with zero code-pool evictions.
- **Zero-HBM physical bucket shrinking**: adaptive speculation switches low-acceptance batches into smaller compiled buckets (`K=3` or `K=1`) rather than masking tokens inside oversized kernels.
- **Model-agnostic multi-model base + optional Rust sidecar**: six core static libraries carry `0` model-specific symbols (`dsv41`, `engram`, `mistral5`), letting new MoE or dense models (Qwen3/MoE, GLM, DeepSeek-V5) plug in while reusing serving, paged KV, prefix cache, vision, telemetry, and the optional Rust/Axum gateway.
- **Honest trade-offs & ops**: 512-token interactive slicing protects foreground latency while stretching a background 125K cold prefill to `~76 s` (use `--profile throughput` for batch jobs); 4c long-context offload is PCIe-bound beyond the HBM hot window (use 8c `32x1M` for pure HBM); `/health`, `/ready`, `/v1/radix_digest`, Prometheus `/metrics`, and graceful `SIGTERM` draining ship built-in with zero `<regex>` in runtime/serving and a slim PyTorch-free Ubuntu 24.04 container.

---

## What's New in v2.1.0 (Ranked by Impact)

Release notes and upgrade guides: **[`v2.1.1` Hotfix Notes](docs/RELEASE_NOTES_v2.1.1.md)** (`Refs #10`) · [`v2.1.0` Release Notes](docs/RELEASE_NOTES_v2.1.md).

### v2.1.1 Hotfix Highlights (Interim Fix — Refs #10)
- **Near-greedy concurrent `T = 1.0` decode (`+0 B` HBM)**: lifts 4-card 1M DeepSeek-V4.1-Flash `C16 (1×520K + 15×4K)` stochastic decode throughput from `~51%` to **`93.7%`** of greedy (`95.0%` on `16×4K`, `87.0%` on `1×4K`), while keeping Gold Oracle `PPL` (`6/6 PASS + COVERED`) and `128K` Needle (`8/8 PASS`) intact.
- **Zero-pollution temperature switching & minimal-span TP4 fallback**: isolates `T = 0` vs `T > 0` `SmartDynK` calibration so switching back to greedy recovers full speed (`104.0%` of cold `T = 0.0`) on step 1, cuts TP4 sparse-miss gather traffic by **`92.6%`**, and adds `/health` & `/metrics` sparse-verification telemetry.
- **Lossless verification edge-case hardening & open roadmap**: fixes empty sparse proposal-table degradation in lossless residual verification; Issue #10 stays open while we complete `B = 64/128` batch drafting and full on-HPU `T > 0` verification ([details](docs/RELEASE_NOTES_v2.1.1.md#4-known-boundaries-and-long-term-root-fix-roadmap)).

### v2.1.0 Foundation Highlights

1. **12h+ Production Soak Reliability**: continuously validated for `12h30m+` on 4-card 1M real coding-agent traffic (`2,230` requests, `5.60M` output tokens, `0` crashes, `0` code-pool evictions, `0` idle KV audit violations, `100%` native collective fast path).
2. **ScaleUpArc Native RDMA Collectives**: `--comm-backend auto` now defaults to `native` on 4c/8c DeepSeek-V4.1 and TP4 Mistral 5 (`--comm-backend hcl` preserved), freeing `+125–127` KV frames (`3,855/3,855`) and `+197.5 MiB/card` HBM (`+265 MiB/card` total) on 4c 1M while reaching `160/164 (97.56%)` on HumanEval 164 with `0` `SyntaxError`.
3. **Dynamic Multi-Stream Scheduling & Long-Context Speedups**:
   - Modularized the continuous-batching scheduler into 12 model-agnostic control-plane modules, cutting short-request queue wait p95 by `5.0x–5.1x` (`7.72 s` -> `1.52–1.55 s`).
   - Restored full 4-card prefill on non-256-aligned cache hits (`16.5K tok/s`, `3.1x–3.3x` faster with `--chunk-active-slice-toks 4096`) and raised 4-card 120K Needle cold prefill to `25.9K–27.7K tok/s` (`+57.8%`).
   - Reduced 4-card decode step latency by `-16.9%` at 4K (`16.79 ms`) and `-16.1%` at 120K (`20.66 ms` verify).
4. **1M Paged KV, Host Memory & Multi-Card Precision Hardening**:
   - Added continuous idle KV-frame auditing and automatic 2 MiB THP Host PMMU recovery with `/health` collapse telemetry.
   - Replaced fixed `/dev/shm` checkpoint over-allocation with proportional slot budgeting (saving up to `29.66 GiB` host RAM).
   - Enabled FP32 MoE collectives by default on 8-card EP8 topologies (`--comm-rs-fp32 1`) and adaptive `64 -> 256 MiB` FP8 prefill KV scratch above 256K (`+0 B` on 4c 1M multi-slot).
5. **Native Zero-HBM HPU Streaming Vision & LGPL Video (DeepSeek-V4.1)**: added `--vision-hpu-mode stream` (`cos >= 0.9989`), two-stage on-demand metadata caching (`--vision-meta-cache-mb 16`, closes #9), and dynamic `dlopen` LGPL `libav` video decoding (`--video-decoder libav`, rejecting GPL builds).
6. **Optional Rust/Axum Async Sidecar Gateway (`gateway/`) & Unified `/v1/radix_digest` v2**: zero-coupling L7 sidecar (`#![forbid(unsafe_code)]`) with progress-aware timeouts (`300s / 120s`), 3-level DRR backpressure, `/v1/radix_digest` v2 global prefix routing + `KV >= 90%` overflow protection, Anthropic `/v1/messages` & OpenAI `/v1/responses` translation, and additive `docker compose --profile gateway up -d`.
7. **C++20 Safety Hardening & Slim PyTorch-Free Docker**: removed `<regex>` and unsafe C parsers from runtime/serving, added pure-CPU ASan/UBSan/LSan + TSan CI, `258` direct TPC VLIW kernels, `0` GCC warnings, `6/6` zero-leak core archives, and a slim multi-stage Ubuntu 24.04 container runtime.

### Notable Fixes
- Fixed a consecutive-image deadlock in DeepSeek-V4.1 streaming HPU vision mode by isolating vision PDMA and chain completion waits from pending LLM host credits on the shared runtime.
- Eliminated fixed `8,192`-checkpoint `/dev/shm` over-allocation (saving up to `29.66 GiB` host RAM) while unconditionally enforcing SIGBUS-safe `avail / 3` headroom in constrained containers.
- Promoted FP32 MoE collectives by default on 8-card EP8 topologies and adaptively scaled FP8 prefill KV scratch above 256K to prevent long-context precision and unpack cliffs.
- Fixed non-256-aligned cache-hit prefill falling back to single-card prefill under active decode, and eliminated transient idle KV-frame leaks via continuous idle auditing.
- Added automatic 2 MiB THP Host PMMU recovery and `/health` collapse telemetry to prevent silent 4 KiB PMMU fallback stalls.

---

## Acknowledgements and License

GaudiRun builds on the Intel Gaudi2 open-source community, with special thanks to:
1. [`1CatAI/1Cat-vLLM-Gaudi`](https://github.com/1CatAI/1Cat-vLLM-Gaudi) (Apache-2.0) — pioneer of modern model adaptation on Intel Gaudi2.
2. [`JChen-318/GaudiInfer`](https://github.com/JChen-318/GaudiInfer) (Apache-2.0) — pioneer of bare-metal C++20 Direct-SCAL inference on Gaudi2.
3. [`tracycam/GaudiRT`](https://github.com/tracycam/GaudiRT) (Apache-2.0) — pioneer of low-level Gaudi2 runtime and kernel tooling.

We also rely on [`HabanaAI/synapseai-core`](https://github.com/HabanaAI/synapseai-core), [`HabanaAI/hcl`](https://github.com/HabanaAI/hcl), [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp), [`yhirose/cpp-httplib`](https://github.com/yhirose/cpp-httplib), and [`nlohmann/json`](https://github.com/nlohmann/json); see [`NOTICE`](NOTICE) for full attributions.

Licensed under the **Apache License, Version 2.0**. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
