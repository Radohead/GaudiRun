# DeepSeek-V4.1-Flash Engram RAM 驻留防退化 + 高性能 NVMe 分级存储实证报告

- **分支 / 基线**：`feat/engram-residency-nvme`（worktree `D:/code/Guadi-dev-engram`，基于封板点 `e3b9a0f` `wave-p4-m5-vision-prefix-profiles-sealed`）
- **提交记录**：
  - Stage 1：`ba6eb08` — `HostTableResidency` + `g2m_engram_keeper` + 父进程 `mlock` + `/health` & `/metrics` + Wave 0 `bench_engram_io`
  - Stage 2：本报告随 Stage 2 提交 — `G2EP0001` (`P1 dense264` + `P2 block4k`) + `g2m_pack_engram` + 批内去重 + 运行时 AVX-512 bit-exact 解量化 + 64 分片 `MAP_SHARED` `TinyLfuRowCache` + 零依赖 `UringBatchReader` (`io_uring` + `O_DIRECT`)
- **测试主机**：`.104`（双路 Xeon Platinum 8375C 128T，AVX-512F/BW/VL，944 GiB RAM，Linux 6.8.0-155，`/mnt/dsv41` ext4 `logical_block_size=512 B`, `nr_requests=256`, `[none]`）
- **实测边界声明**：全部 `[实测]` 均在 8× Intel Gaudi2 HL-225 + 2× Xeon Platinum 8375C + 本地 NVMe 测试节点真实执行并落盘；已完成 **4 卡 Track C** 与 **8 卡全卡（Track A / Track B / Scenario A / Scenario B）** 硅片回归。

---

## 1. 交付架构总览

- **Layer 2 (`libg2m_serving.a`，0 模型专属符号)**：
  - `include/g2m/host_table_residency.hpp` / `src/host_table_residency.cpp`：2 MiB 粗粒度 `mlock`、`/proc/*/maps+smaps` (`"r--s"` + `lo` + `Rss==Size`) 已锁页复用审计、cgroup v2 / `MemAvailable` 准入、4 线程非冗余顺序缓冲预热、后台 `mincore()` 巡检 + 冷却重预热（`sysconf(_SC_PAGESIZE)`、零 `MADV_HUGEPAGE`）。
  - `include/g2m/tinylfu_row_cache.hpp` / `src/tinylfu_row_cache.cpp`：64 分片、4-lane 4-bit CMS（半衰衰减）+ 全行号 2-bit Witness + 有界 Clock（最多 128 探针，严格 `freq > victim`）、支持 `MAP_SHARED | MAP_ANONYMOUS` 跨 `fork()` 共享、两阶段分片批处理（零持锁 I/O）。
  - `include/g2m/uring_batch_reader.hpp` / `src/uring_batch_reader.cpp`：零依赖 Linux `<linux/io_uring.h>` 批读 + 4K 对齐 8 KiB 弹跳池 + `O_DIRECT` 自动探测与 `tmpfs`/`ENOSYS` 优雅降级 `pread`。
- **独立工具（零 SynapseAI 依赖）**：
  - `apps/g2m_engram_keeper.cpp`：常驻锁页守护进程（`boot_id` + `starttime` 防 PID 复用、原子写 `ready.json`、`NOTIFY_SOCKET` `READY=1`）。
  - `apps/g2m_pack_engram.cpp`：流式离线紧凑打包器（`safetensors` → `G2EP0001` 单文件，`P1 dense264` 默认 + `P2 block4k` 兼容 + `--verify` 随机抽检）。
  - `tools/bench_engram_io.cpp`：CPU-only 存储与 `EngramTable` 基准工具。
- **Layer 3 (`libg2m_dsv41.a` + `g2m_server` + `g2m_dsv41_test`)**：
  - `include/g2m/engram.hpp` / `src/engram.cpp`：兼容 raw safetensors & `G2EP0001`、批内去重（保留 multiplicity）、运行时分派 AVX-512 bit-exact 解量化、双路径分离（Scenario A `--engram-cache-gb 0` vs Scenario B `--engram-cache-gb > 0`）。
  - `apps/g2m_server_dsv41.cpp`：父进程 `fork()` 前单一持有 `HostTableResidency` 与 `MAP_SHARED` `TinyLfuRowCache[2]`；`/health` 新增 `"engram"` 对象、`/metrics` 导出 `g2m_engram_*`。

---

## 2. Wave 0 实测基线（本地 NVMe `O_DIRECT`，零驱逐 Page Cache） `[实测]`

- **顺序 `O_DIRECT` (4 MiB 块)**：`1T = 2.21 GiB/s`，`4T = 2.36 GiB/s`。
- **随机读 IOPS / 延迟对比**：
  | 块大小 | `pread 1T` | `pread 8T` | `io_uring QD=8` | `io_uring QD=64` | `io_uring QD=256` |
  |---|---:|---:|---:|---:|---:|
  | **512 B** | 3,753 IOPS (p50 272 µs) | 39,417 IOPS (p50 198 µs) | 28,684 IOPS | **116,428 IOPS** (p50 520 µs) | **151,174 IOPS** (p99 3,166 µs) |
  | **4096 B** | 3,649 IOPS (p50 278 µs) | 38,815 IOPS (p50 197 µs) | 28,080 IOPS | 113,190 IOPS (p50 550 µs) | 131,887 IOPS (p99 8,312 µs) |
- **生产 Page Cache 静默衰减实证**：`model-00047/00048` 在约 20 分钟内从 `98.32% / 99.54%` → `97.35% / 99.25%` → **`95.43% / 97.19%`**，直接导致未锁页尾延迟毛刺（`c1_decode_zipf` p50 `214 us` → p95 `708 us`；`prefill_256_zipf_8k` p50 `4.28 ms` → p95 `12.46 ms`）。

---

## 3. Stage 2 实测对比矩阵（`.104` `bench_engram_io`，`O_DIRECT` 硬绕过 OS Page Cache） `[实测]`

> 离线打包产物：`/mnt/dsv41/dsv41_engram.g2ep`（**`188.83 GiB`**，`P1 dense264`，耗时 `350.5 s`，`16,384` 随机+边界行/层逐字节校验 **PASS**，`/mnt/dsv41` 剩余 `146 GiB`）。

### 场景 B（冷盘 / 限 RAM，`O_DIRECT` 真实盘读）

| 配置 | C1 Decode (512 步) | C64 Decode (64 步) | Cold 8K Prefill (32×256) | Multi-Turn Repeat 8K | 盘读 IO (`prefill_8k` / 总量) |
|---|---:|---:|---:|---:|---:|
| Wave 0 raw + `pread` + 32M `[512B]` | 25,453 µs (**39.3 tok/s**) | — | 663,166 µs (**386.0 tok/s**) | — | `396.4 MiB/1K tok (4K)` |
| `G2EP` + `pread` + TinyLFU 16G | 12,244 µs (81.7 tok/s) | 173,111 µs (369.7 tok/s) | 619,530 µs (413.2 tok/s) | 25,794 µs (9,907 tok/s) | 1,450.2 MiB / 192.5 MiB |
| `RAW` + `uring` + TinyLFU 16G QD64 | 1,741 µs (574.3 tok/s) | 45,334 µs (1,411.2 tok/s) | 159,661 µs (1,603.0 tok/s) | 9,326 µs (27,334 tok/s) | **2,817.3 MiB** / 1,528,942 ops |
| **`G2EP` + `uring` + TinyLFU 4G QD64** | **1,185.5 µs (843.3 tok/s)** | **20,990 µs (3,047.6 tok/s)** | **78,127 µs (3,274.8 tok/s)** | 14,303 µs (17,849 tok/s) | **1,451.9 MiB** / 808,153 ops |
| `G2EP` + `uring` + TinyLFU 4G QD256 | 1,204.3 µs (830.1 tok/s) | 22,799 µs (2,805.9 tok/s) | 145,279 µs (1,761.6 tok/s) | 12,484 µs (20,442 tok/s) | 1,451.9 MiB（4×256 > `nr_requests=256`） |
| **`G2EP` + `uring` + TinyLFU 16G QD64** | 1,310.2 µs (763.0 tok/s) | 23,587 µs (2,712.1 tok/s) | 85,054 µs (3,008.3 tok/s) | **6,610.5 µs (38,497 tok/s)** | **48.2 MiB (repeat)** |

**关键实测加速比**：
- 冷 C1 Decode：`25.45 ms` → **`1.19 ms`**（**`21.5×`** 加速；相比 `pread` `10.3×`；相比 raw `uring` 少 `1.94×` 字节 IO）。
- 冷 8K Prefill：`663.2 ms/chunk` → **`78.1 ms/chunk`**（**`8.49×`** 加速；相比 `pread` `7.93×`；QD=64×4=256 精确对齐 `nr_requests=256`，比 QD=256 快 `1.86×`）。
- 多轮重复 8K Prefill：`6,610.5 µs/chunk`（**`38,497 tok/s`**，仅 `48.2 MiB` 盘读）。

### 场景 A（热态锁页 RAM：`G2EP0001 + Keeper mlock + 去重 + AVX-512` vs Wave 0 raw 基线） `[实测]`

| 负载 | Wave 0 raw 基线 (mean / p99) | Stage 2 热锁 `G2EP` (mean / p99) | 提升 | OS `read_bytes` |
|---|---:|---:|---:|---:|
| C1 Decode (512 步) | 323.0 / 769.9 µs (`3,091 tok/s`) | **129.5 / 277.7 µs (`7,701 tok/s`)** | **`2.49×` / p99 `-63.9%`** | **`0.00 MiB`** |
| C64 Decode (64 步) | 3,158.3 / 4,170.5 µs (`20,201 tok/s`) | **1,537.1 / 1,936.0 µs (`41,373 tok/s`)** | **`2.05×` / p99 `-53.6%`** | **`0.00 MiB`** |
| Prefill 256 8K | 8,030.7 / 12,864.7 µs (`31,723 tok/s`) | **5,721.3 / 6,815.2 µs (`44,440 tok/s`)** | **`1.40×` / p99 `-47.0%`** | **`0.00 MiB`** |

---

## 4. 静态门禁、L0 单测与 4c Track C (`1M C64 AUTO`) E2E 硅测 `[实测]`

| 门禁 | 结果 |
|---|---|
| 编译（`-O3 -DNDEBUG -Wall -Wextra`） | **PASS（0 warnings）** |
| `check_layer_isolation.py --build-dir build --self-test` | **PASS（4/4 静态库 0 符号泄露）** |
| `check_phase4a_static_guards.py` | **PASS（`G2M_*` env: engine=16/new=0, server=18/new=0）** |
| `test_runtime_serving_isolation` | **PASS** |
| `test_host_table_residency` | **PASS（6/6：mlock、smaps keeper 复用、DONTNEED 自动重预热、strict fail-closed、快速启停）** |
| `test_tinylfu_row_cache` | **PASS（1M 冷扫描热集 `1024/1024 = 100.00%`, `cold_skips=1,000,000`, `evictions=0`；4 进程 `fork()` `MAP_SHARED` PASS）** |
| `test_uring_batch_reader` | **PASS（5/5 含 4K 跨页、EOF 短尾、`/dev/shm` tmpfs 回退，`errors=0`）** |
| `test_engram_pack_and_avx512` | **PASS（65,536 组合 `avx512_active=1` 0 bit 差；raw/P1/P2 + `DEAD=129264` 0 bit 差）** |
| `test_engram_tiered` | **PASS（16/16 全组合矩阵 0 bit 差，含 4 进程 `fork()` `MAP_SHARED`）** |
| **4c Track C Scenario A**（`G2EP0001` + Keeper `mlock-strict` + `--engram-residency auto`，`m0..m3` `:18091`） | **PASS**：`VMA=2`, `smaps lo=2`, `keeper_detected=true`, `resident_ratio=1.0`, **`synapse_free_bytes = 1,644,550,176 B (+0 B, 4/4 ranks)`**, **`eval_ppl_logprob = 1.656427 / 0.021395 / 0.035849 PASS`**, **`eval_c64_serving`: C1=`128.6` / C64=`1,302.8 tok/s` (`ev=0, loops=0`) PASS**, `SIGTERM rc=0`（Keeper `ready.json` 自动清理） |
| **4c Track C Scenario B**（`G2EP0001` + `TinyLFU 16G MAP_SHARED` + `io_uring` + `O_DIRECT`，`m0..m3` `:18091`） | **PASS**：`61,273,216` 槽（`264B`）, **`synapse_free_bytes = 1,644,550,176 B (+0 B, 4/4 ranks)`**, **`eval_ppl_logprob = 1.656427 / 0.021395 / 0.035849 PASS`**, 命中率 **`49.7%`** (`hits=518,462 / misses=524,454 / cold_skips=124,528 / dedup_saved=66,535 / io_reads=130,944 / io_errors=0`), `SIGTERM rc=0`, `m0..m3` 0 残留 fd |
| 红线审计 | `git diff e3b9a0f -- src/dsv41_dspark*.cpp` 为空；新增 `MADV_HUGEPAGE` 为 0 行 |
| 8 卡全卡 E2E（Prefill / Decode / Track A / Scenario B） | **PASS**：详见 §5 全卡实测明细 |

---

## 5. 8 卡全卡硅片回归实证（`.104` `m0..m7`，`3478702`） `[实测]`

> 本组测试使用 `build/` 在独立 8 卡空闲窗口完成以下全部验证。

### 5.1 场景 A：独立 Keeper 跨重启零重预热锁页（`P1 188.83 GiB`, `mlock-strict`）

- Keeper（`PID=668525`）：预热 `83.71 s`，`locked_bytes = 202,758,033,408 B`（`resident_ratio = 1.0`），在 Track B 与 Track A 两轮 `g2m_server` 重启间持续复用（两次 `/health` 均上报 `keeper_detected=true, reused_locked_bytes=202,758,033,408, prewarm_seconds=0.0, avx512_dequant=true, mlock_failures=0, rewarm_count=0`）；测试结束 `SIGTERM` 退出并自动清理 `ready.json`。

| 轨道 / 门禁 | 关键指标 `[实测]` | 对比 Phase 9B / P10-C 基线 | 结论 |
|---|---|---|---|
| **Track B Direct (`DP8×EP8`)** | `Oracle 4/4 MATCH`（`Engram hashes diff=0/240`, `L1 engram_emb cos=1.000000 max_abs=0`）；`Fast-Gate 16/16 MATCH`（`cos=0.99604650`, `mean\|dlogprob\|=0.000001`）；C1 `p50=12.21 ms`（`mean=12.16 ms`）；`code_pool=37.35 MiB` | `Oracle 4/4` / `Fast-Gate 16/16` / C1 `12.29–12.36 ms` | **PASS** |
| **Track B Direct 冷预填充 (`PFX=0`)** | `16K`: **`29,623.7 tok/s`** (`553.07 ms`)；`32K`: **`35,641.4 tok/s`** (`919.38 ms`)；`128K`: **`37,037.8 tok/s`** (`3,538.87 ms`) | 9B `30.0K / 34.5K / 35.8K`；P10-C `29.8K / — / 37.2K` | **PASS** |
| **Track B HTTP 冷预填充 (`active_slice=4096, paged=1, offload=1, PFX=0, n=3`)** | `16K`: `27,256.1 ± 2,884.1`（服务端 `ttft=0.57–0.63 s`, run3 `28,422.2`）；`32K`: `31,793.9 ± 709.6`（`ttft=1.01–1.03 s`）；`120K`: `33,335.5 ± 226.9`（`ttft=3.65–3.67 s`）；`park_delta=0, io_errors=0` | 与 Direct 差值源于 `g2m_server` 默认 `active_slice=4096` + `offload=1` staging（非 Engram 退化） | **PASS（口径已核明）** |
| **Track B HTTP `eval_c64_serving` (`C=1,8,32,64,128`)** | 稳态解码：`C1=136.1` / `C8=712.5` / `C32=1,941.3` / `C64=3,220.2` / `C128=4,891.9 tok/s`（`C128 E2E=3,851.0 tok/s`，`loops=0, rec=True`）；`dedup_saved=118,345`, `gather p50=427.1 us / p99=899.5 us`, `io_errors=0`, `SIGTERM rc=0` | 9B `137.7 / 679.2 / 1,792.3 / 2,806.3 / 3,126.0`（C8–C128 `+4.9% ~ +56.5%`） | **PASS** |
| **Track A (`DP2×TP4×EP8`) `eval_ppl_logprob`** | **`PPL=1.656315 (+0.000052)`** / **`DECODE-TF=0.019189` (`21/1075, max_gap=1.0774`)** / **`LONG-TF(540..700)=0.029050` (`3/160, max_gap=0.2099`)** | **与 9B / P10-C 6 位逐位恒等** | **PASS** |
| **Track A `eval_batch_invariance --require-c1-parity`** | `C=3,4,7,8,15,16` + `tail_vs_full` + `swiss_cheese C=16` 全 `0 off_argmax, max_gap=0.0000, c1_prefix=96/96 & 160/160` | 0 off_argmax, max_gap=0.0000 | **PASS** |
| **Track A `eval_c64_serving` (`C=1,8,32,64,128`)** | 稳态解码：`C1=168.7` / `C8=554.2` / `C32=1,421.2` / `C64=1,811.5` / `C128=2,141.0 tok/s`（`loops=0, rec=True`）；`dedup_saved=657,444`, `gather p50=479.6 us / p99=1,812.1 us`, `io_errors=0`, `SIGTERM rc=0` | 9B `175.5 / 534.5 / 1,071.0 / 1,806.8 / 2,123.3` | **PASS** |

### 5.2 场景 B：8 进程共享有限 RAM（`G2EP + TinyLFU 16G MAP_SHARED + io_uring + O_DIRECT`，启动前驱逐 Page Cache）

| 子项 | 关键指标 `[实测]` | 结论 |
|---|---|---|
| **5A Track A 精度（8 进程共享 `16.00 GiB` / `61,273,216` 槽）** | **`PPL=1.656315 (+0.000052)` / `DECODE-TF=0.019189` / `LONG-TF=0.029050`**（6 位逐位恒等）；`cache_hits=1,012,042 / misses=863,158`（**`53.97%` 命中**），`cold_skips=135,226`, `admissions=141,201`, `evictions=0`, `dedup_saved=52,254`, `io_reads=104,076` (`26.20 MiB`), `io_errors=0`, `SIGTERM rc=0` | **PASS** |
| **5B Track B 冷→二遍预填充（`16G`, `O_DIRECT`, `QD=64/rank`）** | `16K`: run1 `1,299.2` → run2 **`1,419.8 tok/s`**；`32K`: run1 `1,381.8` → run2 **`1,415.8 tok/s`**（注：8 rank 并发 `QD=64` 超单盘 `nr_requests=256`，且 TinyLFU 首遍 `cold_skips=3,477,648` 挡冷扫、二遍准入 `2,210,445` 行） | **PASS（真实冷盘行为）** |
| **5B Track B `eval_c64_serving` (`C=1,64`)** | `C1`: **`62.6 tok/s`** (`E2E=54.6`, `avg_ttft=0.60 s`)；`C64`: **`834.9 tok/s`** (`E2E=779.8`, `avg_ttft=1.17 s`)；`loops=0, rec=True`, `io_errors=0`, `SIGTERM rc=0`, 8 卡 0 残留 fd | **PASS** |

---

## 6. 新增 CLI 参数速查（0 新增 `G2M_*` 环境变量）

```text
--engram-pack PATH              可选 G2EP0001 单文件路径（空则回退原始 safetensors）
--engram-residency MODE         auto|off|prewarm|mlock|mlock-strict（默认 auto）
--engram-residency-reserve-gb N 驻留准入预留 RAM 余量 GiB（默认 32）
--engram-min-residency F        后台 mincore() 重预热阈值（默认 0.95）
--engram-cache-gb F             场景 B TinyLFU 紧凑缓存主机总预算 GiB（默认 0 = 场景 A）
--engram-cache-share 0|1        多 rank 通过 MAP_SHARED 共享缓存（默认 1）
--engram-io-engine MODE         auto|uring|pread（默认 auto）
--engram-direct-io MODE         auto|on|off（默认 auto，cache_gb > 0 时自动开启 O_DIRECT）
--engram-io-qd N                单 worker io_uring 队列深度 [0..256]（默认 0 = 按 rank/worker 自动对齐 nr_requests=256）
```

---

## 7. Phase A vs Phase B：5 项根因优化前后实测对比（CPU-only `O_DIRECT` + 真实语料） `[实测]`

> **测试口径**：完全不触碰 `/dev/accel/*`。使用与预热语料严格零文件重叠的真实 tokenize 语料（`6,000,000` tok 预热语料、`32,768` tok `EN_CODE` 与 `ZH_TECH` 未见测试集）。`G2EP` 理论 2/3/4-gram 覆盖上限（`6M` warm vs `32K` unseen）：`EN_CODE` **`68.92%`**（`2g=87.62% / 3g=67.59% / 4g=51.54%`，双层去重唯一行 **`50,403,157`** ≈ `12.4 GiB` 紧凑行）、`ZH_TECH` **`67.01%`**（`2g=87.03% / 3g=66.10% / 4g=47.91%`）。预热阶段使用 `--warm-fast`（仅用于构建缓存状态），全部测试阶段严格 **`O_DIRECT`** 绕过 OS Page Cache；Phase B 结束后已对 `dsv41_engram.g2ep` 执行 `POSIX_FADV_DONTNEED` 清理。

### 7.1 5 项根因修复清单 `[源码]`
1. **`#1` 多 Rank 自动 QD 对齐**（`io_qd=0` 默认）：按 `io_world_size` 对齐 `/dev/sdb` `nr_requests=256`（`ws>=4` 时 `io_threads=2, eff_qd=clamp(256/(ws*2), 4, 256)`；单进程 `io_threads=4, eff_qd=64`）。
2. **`#3` 空槽先填满（`fill_empty_slots=true`）**：受 `sglang-sm120` 启发，分片未满时首见行直接落槽（`freq=1` 置 `meta=0` 供热行优先驱逐）；分片满载后恢复严格 TinyLFU 准入（挡住冷扫污染，单测 `1M` 冷扫热集存活率 `1024/1024 = 100.00%`）。
3. **`#4` Sketch/Witness 容量 8×–16× 扩容**：适配 `64G / 128G` 大缓存（`sketch_width_` 上限 `1<<18 → 1<<22`，`witness_cap_` 上限 `1<<16 → 1<<20`），避免哈希碰撞误伤。
4. **`#5` `512 B` `O_DIRECT` 探测修复（消除 `5.6×` 读放大 Bug）**：`src/uring_batch_reader.cpp` 原先对 ext4 常规文件调 `ioctl(BLKSSZGET)` 返回 `ENOTTY` 后静默回退 `4096 B` 对齐读（`4,351 B/read`）；修复为先探测 `512 B pread()`，实测 `align=512 B`、`~775 B/read`、`0` 错误。
5. **`#6` 批量 `io_uring_enter` `min_complete`**：当 `in_flight>=8 && remaining>=8` 时取 `min(16, max(1, in_flight/4))`，削减 `8–16×` 系统调用次数。

### 7.2 B1：冷空缓存首遍 / 次遍（`EN_CODE`, `chunk=256`, `O_DIRECT`） `[实测]`

| 缓存 | 长度/遍次 | Phase A (`QD=64, 4K`) 命中 / OS 盘读 / tok/s | Phase B (`QD=0, 512B`) 命中 / OS 盘读 / tok/s | Phase B (`QD=32, 512B`) 命中 / OS 盘读 / tok/s | 盘读降幅 | 吞吐变化 (B32 vs A) |
|---|---|---:|---:|---:|---:|---:|
| **16G** | `16K` p1 | 43.95% / 1,086.82 MiB / `7,553.8` | 53.84% / **158.12 MiB** / `7,843.6` | 53.84% / **158.12 MiB** / **`9,602.8`** | **`6.87×`** | **`+27.1%`** |
| **16G** | `16K` p2 | 71.10% / 560.43 MiB / `14,137.2` | **100.00%** / **0.00 MiB** / `86,897.3` | **100.00%** / **0.00 MiB** / **`130,252.5`** | **`∞`** | **`9.21×`** |
| **16G** | `32K` p1 | 63.84% / 1,452.64 MiB / `11,639.5` | 69.88% / **213.36 MiB** / `13,250.4` | 69.88% / **213.36 MiB** / **`17,014.9`** | **`6.81×`** | **`+46.2%`** |
| **16G** | `32K` p2 | 80.50% / 783.84 MiB / `19,001.8` | **100.00%** / **0.00 MiB** / `78,173.4` | **100.00%** / **0.00 MiB** / **`114,278.1`** | **`∞`** | **`6.01×`** |
| **64G** | `16K` p1 | 43.95% / 1,086.82 MiB / `6,951.4` | 53.84% / **158.12 MiB** / `5,712.9` | 53.84% / **158.12 MiB** / **`7,255.2`** | **`6.87×`** | `+4.4%` |
| **64G** | `16K` p2 | 71.10% / 560.43 MiB / `12,512.6` | **100.00%** / **0.00 MiB** / `107,215.7` | **100.00%** / **0.00 MiB** / **`121,223.5`** | **`∞`** | **`9.69×`** |
| **64G** | `32K` p1 | 63.84% / 1,452.64 MiB / `11,291.4` | 69.88% / **213.36 MiB** / `13,474.2` | 69.88% / **213.36 MiB** / **`15,922.2`** | **`6.81×`** | **`+41.0%`** |
| **64G** | `32K` p2 | 80.50% / 783.84 MiB / `18,573.2` | **100.00%** / **0.00 MiB** / `104,561.4` | **100.00%** / **0.00 MiB** / **`109,423.9`** | **`∞`** | **`5.89×`** |
| **128G** | `16K` p1 | 43.95% / 1,086.82 MiB / `6,826.4` | 53.84% / **158.12 MiB** / `4,436.3`* | 53.84% / **158.12 MiB** / `5,846.6`* | **`6.87×`** | `-14.4%`* |
| **128G** | `16K` p2 | 71.10% / 560.43 MiB / `11,451.5` | **100.00%** / **0.00 MiB** / `100,085.5` | **100.00%** / **0.00 MiB** / **`108,717.5`** | **`∞`** | **`9.49×`** |
| **128G** | `32K` p1 | 63.84% / 1,452.64 MiB / `10,630.4` | 69.88% / **213.36 MiB** / `11,071.0` | 69.88% / **213.36 MiB** / **`13,426.8`** | **`6.81×`** | **`+26.3%`** |
| **128G** | `32K` p2 | 80.50% / 783.84 MiB / `17,079.1` | **100.00%** / **0.00 MiB** / `89,826.0` | **100.00%** / **0.00 MiB** / **`101,138.2`** | **`∞`** | **`5.92×`** |

> \*`128G` 空缓存首遍 p1（`chunk=256`）因 `#3` 立即写入 `215,751` 新行触发匿名大虚拟空间首次缺页（`[物理推导]`），导致 p1 短暂偏慢；次遍（`108.7K tok/s`）与预热稳态（`28.6K tok/s`）完全消除。另据 **B2 QD 扫描**（`64G, chunk=1024, L=32K, 冷空`），`QD=16/32/64/128` 实测为 **`6,691.9 / 7,963.4 / 7,048.4 / 4,696.6 tok/s`**，`QD=32` 为单进程 4 线程（`4×32=128`）最优。

### 7.3 B3：稳态热缓存（`6M` 语料预热）→ 全新未见冷文档（`chunk=256`, 严格 `O_DIRECT`） `[实测]`

> 预热后 `used_slots` 从 Phase A 锁死上限 **`17,548,413`**（`cold_skips=82,956,209`，`64G` 仅用 `7.1%` / `128G` 仅用 `3.6%`）跃升至 **`50,403,157`**（**`2.87×`**，`cold_skips=0`，完全装下双层全量唯一行，且 `wp=1` 即可达成 `wp=2` 同样覆盖率）。

| 缓存 / 语料 | 长度 | Phase A (`wp=2, QD=64, 4K`) 命中 / OS 盘读 / tok/s | Phase B (`wp=1, QD=32, 512B`) 命中 / OS 盘读 / tok/s | Phase B (`wp=2, QD=32, 512B`) 命中 / OS 盘读 / tok/s | 盘读降幅 | 吞吐提升 (B2 vs A) |
|---|---|---:|---:|---:|---:|---:|
| **16G `EN_CODE`** | `16K` | 69.79% / 585.94 MiB / `13,438.6` | 79.17% / **71.41 MiB** / `18,517.0` | **79.17%** / **71.41 MiB** / **`19,336.3`** | **`8.20×`** | **`+43.9%`** |
| **16G `EN_CODE`** | `32K` | 74.40% / 1,029.18 MiB / `14,862.4` | 88.17% / **83.92 MiB** / `25,792.8` | **88.17%** / **83.92 MiB** / **`26,979.2`** | **`12.26×`** | **`+81.5%`** |
| **16G `ZH_TECH`** | `16K` | 54.09% / 1,339.29 MiB / `6,455.6` | 66.01% / **174.90 MiB** / **`8,438.7`** | **66.01%** / **174.90 MiB** / `8,361.5` | **`7.66×`** | **`+29.5%`** |
| **16G `ZH_TECH`** | `32K` | 61.58% / 2,227.31 MiB / `7,490.1` | 85.19% / **151.49 MiB** / **`15,439.8`** | **85.19%** / **151.49 MiB** / `14,982.8` | **`14.70×`** | **`+100.0%` (`2.00×`)** |
| **64G `EN_CODE`** | `16K` | 69.79% / 585.94 MiB / `14,030.8` | 79.17% / **71.41 MiB** / `19,909.6` | **79.17%** / **71.41 MiB** / **`20,166.3`** | **`8.20×`** | **`+43.7%`** |
| **64G `EN_CODE`** | `32K` | 74.40% / 1,029.18 MiB / `15,309.1` | 88.17% / **83.92 MiB** / `28,124.5` | **88.17%** / **83.92 MiB** / **`28,346.5`** | **`12.26×`** | **`+85.2%`** |
| **64G `ZH_TECH`** | `16K` | 54.09% / 1,339.29 MiB / `6,564.1` | 66.01% / **174.90 MiB** / `8,999.1` | **66.01%** / **174.90 MiB** / **`9,331.7`** | **`7.66×`** | **`+42.2%`** |
| **64G `ZH_TECH`** | `32K` | 61.58% / 2,227.31 MiB / `7,542.9` | 85.19% / **151.49 MiB** / `17,353.3` | **85.19%** / **151.49 MiB** / **`17,633.7`** | **`14.70×`** | **`+133.8%` (`2.34×`)** |
| **128G `EN_CODE`** | `16K` | 69.79% / 585.94 MiB / `13,928.2` | 79.17% / **71.41 MiB** / **`20,432.0`** | **79.17%** / **71.41 MiB** / `19,921.6` | **`8.20×`** | **`+43.0%`** |
| **128G `EN_CODE`** | `32K` | 74.40% / 1,029.18 MiB / `15,474.6` | 88.17% / **83.92 MiB** / **`28,621.7`** | **88.17%** / **83.92 MiB** / `28,146.6` | **`12.26×`** | **`+81.9%`** |
| **128G `ZH_TECH`** | `16K` | 54.09% / 1,339.29 MiB / `6,627.4` | 66.01% / **174.90 MiB** / `8,250.7` | **66.01%** / **174.90 MiB** / **`9,499.2`** | **`7.66×`** | **`+43.3%`** |
| **128G `ZH_TECH`** | `32K` | 61.58% / 2,227.31 MiB / `7,637.7` | 85.19% / **151.49 MiB** / `17,042.3` | **85.19%** / **151.49 MiB** / **`17,388.6`** | **`14.70×`** | **`+127.7%` (`2.28×`)** |

> 同 `QD=64` 严格同口径（`64G wp=2`）：`EN_CODE` `L16K = 18,536.9` / `L32K = 27,337.2 tok/s`（对比 Phase A `14,030.8 / 15,309.1`，提升 **`+32.1% / +78.6%`**）；`ZH_TECH` `L16K = 8,064.8` / `L32K = 15,275.6 tok/s`（提升 **`+22.9% / +102.5%`**）。

### 7.4 B4：模拟 8-Rank SP8（`64G`, `chunk=1024`, `MAP_SHARED`） `[实测]`

| 状态 | 配置 | `L=16K` 命中 / OS 盘读 / tok/s | `L=32K` 命中 / OS 盘读 / tok/s | 提升 (vs A `QD=64`) |
|---|---|---:|---:|---:|
| **冷空缓存** | B `QD=64` | 7.71% / 224.70 MiB / `3,832.1` | 54.01% / 243.37 MiB / `7,572.8` | — |
| **冷空缓存** | B `QD=8` | 6.37% / 227.96 MiB / `4,695.6` | 54.44% / 241.07 MiB / `8,164.0` | — |
| **冷空缓存** | **B `QD=0 (auto)`** | 6.36% / 227.97 MiB / **`5,609.0`** | 54.27% / 242.00 MiB / **`9,790.8`** | — |
| **预热 `6M×2`** | Phase A `QD=64` | 50.77% / 679.60 MiB / `7,491.8` | 66.91% / 993.78 MiB / `8,869.2` | 基线 |
| **预热 `6M×2`** | Phase A `QD=8` | 51.07% / 675.40 MiB / `9,125.7` | 66.72% / 999.28 MiB / `12,401.4` | `+21.8% / +39.8%` |
| **预热 `6M×2`** | B `QD=64` | 60.30% / 96.82 MiB / `7,698.9` | 82.61% / 92.15 MiB / `14,303.5` | `+2.8% / +61.3%` |
| **预热 `6M×2`** | B `QD=8` | 60.34% / 96.73 MiB / `12,071.3` | 82.61% / 92.15 MiB / `21,550.7` | `+61.1% / +143.0%` |
| **预热 `6M×2`** | **B `QD=0 (auto)`** | **60.30%** / **96.82 MiB** / **`12,935.9`** | **82.79%** / **91.17 MiB** / **`23,552.3`** | **`+72.7% / +165.5%` (`2.66×`)** |

### 7.5 B5：模拟 4-Rank TP4 复制基线（**跨 Rank 单飞去重之前**，`64G, chunk=256, QD=0`） `[实测]`

> 在 TP4 复制语义下，4 个 rank 在同一 macro-step 读取**完全相同的 token chunk**。无跨 rank 去重时实测出现精确 **`4.000×` 重复物理盘读**，将有效吞吐压低约 `3.8×–4.1×`：

| 负载 | `admits`（唯一缺失行） | `io_reads`（实际盘读） | 放大倍数 | OS 盘读 | 4-Rank 复制 `tok/s` | 单 Rank 参照 `tok/s` | 单飞去重理论潜力 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 冷空 `EN_CODE` `L=16K` | 215,751 | **862,925** | **`4.000×`** | 632.42 MiB | **`1,975.0`** | `7,843.6` | **`~3.97×`** |
| 冷空 `EN_CODE` `L=32K` | 291,782 | **1,167,128** | **`4.000×`** | 853.46 MiB | **`3,230.4`** | `13,250.4` | **`~4.10×`** |
| 预热 `EN_CODE` `L=16K` | 97,374 | **389,405** | **`3.999×`** | 285.56 MiB | **`4,304.7`** | `19,909.6` | **`~4.62×`** |
| 预热 `EN_CODE` `L=32K` | 114,596 | **458,384** | **`4.000×`** | 335.68 MiB | **`6,845.3`** | `28,124.5` | **`~4.11×`** |
| 预热 `ZH_TECH` `L=16K` | 238,965 | **955,860** | **`4.000×`** | 699.58 MiB | **`1,906.6`** | `8,999.1` | **`~4.72×`** |
| 预热 `ZH_TECH` `L=32K` | 206,887 | **827,548** | **`4.000×`** | 605.95 MiB | **`4,107.7`** | `17,353.3` | **`~4.22×`** |

> 下一阶段重点方向：① **跨 Rank 单飞去重 / 合并批处理 + `Post-Signal` 延迟 `admit_batch`**（消除 TP4 `4.000×` 重复 I/O）；② **128G 整表贪心晋升**（参考 `hyperflare-inference`，L1 全常驻 `~94.4 GiB` + L14 独享剩余 `~33.6 GiB`）；③ `io_uring` `ReadFixed` 预注册缓冲/文件 + Advisory `PINNED` 预取保护位。

---

## 8. Phase C：P0 三件套实测对比（跨 Rank 单飞去重 + `Post-Signal` 延迟落盘 + `128G` 整表晋升） `[实测]`

> **测试口径**：完全 CPU-only，零触碰 `/dev/accel/*`。沿用 §7 完全相同的真实零重叠语料（`6M` warm / `32K` unseen `EN_CODE` & `ZH_TECH`）与严格 `O_DIRECT`（非晋升分片均 `align=512 B`）。Phase C 结束后已执行 `POSIX_FADV_DONTNEED` 清理 `dsv41_engram.g2ep` 页缓存。
> **L0 门禁全绿**：GCC 13 `-Wall -Wextra` **0 警告**、`G2M_*` **0 新增**、4 静态库 **0 泄露**；`test_tinylfu_row_cache` **7/7**（含 4 进程单飞去重 `claims=2048, waits=6144, sf_coalesced=6144, sf_timeouts=0`、`SIGKILL` 崩溃恢复 **`19 ms`**）；`test_engram_tiered` **18/18 0-bit-diff**（含 `whole_table_promote_l1` 与 4 进程复制单飞 + `async_admit`）。

### 8.1 C1（P0-1）：4-Rank TP4 复制基线 + 跨 Rank `MAP_SHARED` 单飞去重（`64G, c=256, QD=0`） `[实测]`

| 负载 | Phase B（无单飞）`io_reads` / OS 盘读 / `tok/s` | Phase C（**P0-1 单飞**）`io_reads` / OS 盘读 / `sf_coalesced(to)` / `tok/s` | 盘读降幅 | 吞吐加速 |
|---|---:|---:|---:|---:|
| **冷空 `EN_CODE` `16K`** | 862,925 / 632.42 MiB / `1,975.0` | **215,751 / 158.12 MiB** / `647,253(0)` / **`6,243.0`** | **`4.00×`** | **`3.16×`** |
| **冷空 `EN_CODE` `32K`** | 1,167,128 / 853.46 MiB / `3,230.4` | **291,782 / 213.36 MiB** / `875,346(0)` / **`10,700.4`** | **`4.00×`** | **`3.31×`** |
| **预热 `EN_CODE` `16K`** | 389,405 / 285.56 MiB / `4,304.7` | **97,374 / 71.41 MiB** / `292,122(0)` / **`11,356.4`** | **`4.00×`** | **`2.64×`** |
| **预热 `EN_CODE` `32K`** | 458,384 / 335.68 MiB / `6,845.3` | **114,596 / 83.92 MiB** / `343,788(0)` / **`17,257.0`** | **`4.00×`** | **`2.52×`** |
| **预热 `ZH_TECH` `16K`** | 955,860 / 699.58 MiB / `1,906.6` | **238,965 / 174.90 MiB** / `716,895(0)` / **`6,288.2`** | **`4.00×`** | **`3.30×`** |
| **预热 `ZH_TECH` `32K`** | 827,548 / 605.95 MiB / `4,107.7` | **206,887 / 151.49 MiB** / `620,661(0)` / **`12,666.5`** | **`4.00×`** | **`3.08×`** |

> 物理盘读精确从 **`4.000×`** 压降至 **`1.0000×`**，全部 6 组 **`sf_timeouts=0, io_errors=0`**。

### 8.2 C2（P0-2）：`Post-Signal` 后台延迟 `admit_batch` A/B（单 Rank `64G, c=256, QD=32`） `[实测]`

| 负载 | `async_admit=0` (`tok/s` / `p99`) | `async_admit=1` (`tok/s` / `p99`) | 变化 |
|---|---:|---:|---:|
| 冷空 `EN_CODE` `16K` p1 / p2 | `7,086.1` (`191.5 ms`) / `116,387.6` (`4.37 ms`) | `6,101.5` (`237.2 ms`) / **`120,156.7`** (`4.23 ms`) | p1 首次大分配抖动 / p2 **`+3.2%`** |
| 冷空 `EN_CODE` `32K` p1 / p2 | `14,571.4` (`59.0 ms`) / `103,625.2` (`4.14 ms`) | **`14,910.9`** (`54.7 ms`) / **`107,614.3`** (`3.87 ms`) | **`+2.3%` (`p99 -7.4%`) / `+3.8%`** |
| 预热 `EN_CODE` `16K` | `19,087.2` (`47.6 ms`) | **`20,804.5`** (`42.5 ms`) | **`+9.0%` (`p99 -10.8%`)** |
| 预热 `EN_CODE` `32K` | `28,940.0` (`30.2 ms`) | **`29,832.8`** (`28.5 ms`) | **`+3.1%` (`p99 -5.6%`)** |
| 预热 `ZH_TECH` `16K` / `32K` | `8,816.2` / `16,753.5` | `8,831.9` / `16,514.3` | 持平（受盘读主导） |

### 8.3 C3（P0-3）：`128G` 整表贪心晋升（`L1 94.42 GiB RAM + L14 33.58 GiB O_DIRECT`） `[实测]`

> 对照 `promote=0`（平分 `64G+64G` 行缓存）vs `promote=1`（L1 整表 `mmap` 常驻、0 盘读，剩余 `33.58 GiB` / `127.7M` 槽独享给 L14 `O_DIRECT` 行缓存）：

| 单 Rank 负载 (`128G, c=256, QD=32`) | `promote=0` (`[0,0]`) OS 盘读 / `p99` / `tok/s` | **`promote=1` (`[1,0]`)** OS 盘读 / `p99` / `tok/s` | 吞吐提升 |
|---|---:|---:|---:|
| **冷空 `EN_CODE` `16K` p1 / p2** | 158.12 MiB / `252.0 ms` / `4,811.2` (`p2 99,117`) | **79.08 MiB** / `118.6 ms` / **`11,663.1`** (**`p2 187,997`**) | **`2.42×` / `1.90×`** |
| **冷空 `EN_CODE` `32K` p1 / p2** | 213.36 MiB / `67.9 ms` / `12,399.9` (`p2 87,132`) | **106.62 MiB** / **`29.8 ms`** / **`27,386.9`** (**`p2 161,890`**) | **`2.21×` / `1.86×`** |
| **预热 `EN_CODE` `16K`** | 71.41 MiB / `46.6 ms` / `18,900.1` | **35.72 MiB** / **`29.9 ms`** / **`30,315.4`** | **`1.60×`** |
| **预热 `EN_CODE` `32K`** | 83.92 MiB / `30.2 ms` / `27,432.5` | **41.93 MiB** / **`17.9 ms`** / **`45,557.8`** | **`1.66×`** |
| **预热 `ZH_TECH` `16K`** | 174.90 MiB / `40.1 ms` / `8,700.9` | **87.37 MiB** / **`25.5 ms`** / **`14,255.9`** | **`1.64×`** |
| **预热 `ZH_TECH` `32K`** | 151.49 MiB / `32.6 ms` / `17,039.8` | **75.72 MiB** / **`18.5 ms`** / **`29,529.1`** | **`1.73×`** |

**多 Rank `128G` 整表晋升 + 单飞去重（`QD=0 auto`） `[实测]`**：

| 拓扑 / 负载 | `io_reads` / OS 盘读 | `sf_coalesced(to)` | `tok/s` | 对比基线提升 |
|---|---:|---:|---:|---:|
| **4-Rank TP4 复制** 冷空 `EN_CODE` `16K` / `32K` | 107,879 (79.1 MiB) / 145,886 (106.6 MiB) | `323,637(0)` / `437,658(0)` | **`10,888.8` / `19,835.4`** | vs Phase B `64G`: **`5.51×` / `6.14×`** |
| **4-Rank TP4 复制** 预热 `EN_CODE` `16K` / `32K` | 48,743 (35.7 MiB) / 57,314 (41.9 MiB) | `146,229(0)` / `171,942(0)` | **`19,298.9` / `25,319.2`** | vs Phase B `64G`: **`4.48×` / `3.70×`** |
| **4-Rank TP4 复制** 预热 `ZH_TECH` `16K` / `32K` | 119,466 (87.4 MiB) / 103,425 (75.7 MiB) | `358,398(0)` / `310,275(0)` | **`9,221.5` / `16,636.2`** | vs Phase B `64G`: **`4.84×` / `4.05×`** |
| **8-Rank SP8** 冷空 `EN_CODE` `16K` / `32K` | 108,732 (79.7 MiB) / 146,093 (106.8 MiB) | `50,204(0)` / `20,676(0)` | **`14,213.9` / `20,533.5`** | vs Phase B `64G`: **`2.53×` / `2.10×`** |
| **8-Rank SP8** 预热 `EN_CODE` `16K` / `32K` | 48,743 (35.7 MiB) / 57,314 (41.9 MiB) | `18,402(0)` / `5,640(0)` | **`31,134.8` / `40,679.9`** | vs Phase A `QD=64`: **`4.16×` / `4.59×`** |

> **关键结论**：在 `128G` 预算下启用 P0 三件套后，**8-Rank SP8 未见冷 `EN_CODE` `32K` 达到 `40,679.9 tok/s`（`41.93 MiB` 盘读，且 L14 享有 13 层计算掩护）**，已超过 HPU 热 RAM 端到端预填充上限（`35–37K tok/s`）。下一步推进 **P1-1（`io_uring` `ReadFixed` 预注册缓冲/文件 + 相邻扇区合并）** 与可选硅片 E2E 终验。

---

## 9. Phase D：P1-1（`ReadFixed` + `FIXED_FILE` + 相邻扇区合并）& 4 卡/8 卡真实硅片 E2E 终验 `[实测]`

### 9.1 P1-1 实现与 L0 / CPU-only 核验 `[实测]`

- **改造范围**：纯 Layer 2 `UringBatchReader`（`slot_bytes` 扩至 `16 KiB`、`IORING_REGISTER_BUFFERS` + `IORING_REGISTER_FILES` 优雅降级、热路径 `IORING_OP_READ_FIXED` + `IOSQE_FIXED_FILE`、有序相邻/同 `512 B` 扇区合并上限 `16 KiB`），并在 `/health` 导出 `fixed_buffers / fixed_files / io_coalesced_reqs`。
- **L0 门禁全绿**：GCC 13 `-Wall -Wextra` **0 警告**、`G2M_*` **0 新增**、4 静态库 **0 泄露**；`test_uring_batch_reader` 全部 PASS（`tmp_uring_direct_auto`: `fbuf=1, ffile=1, coal=1598, errors=0`；`test_coalescing_same_sector`: 256 笔连续 `264 B` 读合并为 **`9` 笔** `ReadFixed + FIXED_FILE` SQE，`coal=247, errors=0`）；`test_tinylfu_row_cache` **7/7**；`test_engram_tiered` **18/18 0-bit-diff**。
- **CPU-only `O_DIRECT` 快速核验**：确认 `fbuf=1, ffile=1, errors=0, sf_timeouts=0` 零回退（`64G` 冷空 `32K = 14,665.1 tok/s`；`4R TP4` 冷空 `32K = 10,778.4 tok/s`；`8R SP8 128G` 冷空 `32K = 19,114.5 tok/s`；因 `.104` 虚拟 NVMe 受物理 IOPS 封顶，与 Phase C 持平，主要节省内核态 `pin_user_pages` 与 `fget/fput` 开销）。

### 9.2 4 卡 / 8 卡真实 Gaudi2 硅片 E2E 终验（`m0..m7`, `P1-1 + P0 三件套`） `[实测]`

> **测试口径**：在独立 8 卡空闲窗口执行；全部 4 组实验均 `exit_code=0`、`io_errors=0`、`sf_timeouts=0`、`loops=0`、`fixed_buffers=true`、`fixed_files=true`、`direct_align=512 B`。测试结束后已清理 `dsv41_engram.g2ep` 页缓存并确认全部加速卡归零无残留句柄。

| 组别 / 拓扑 / 配置 | 精度 / HBM 守恒 | 冷启动 / 次遍 HTTP Prefill (`PFX=0`) | C1 / C64 稳态解码 | Engram 关键遥测 |
|---|---|---|---|---|
| **S1 · 4c Track C (`1M C64 AUTO`, `m0..m3`, `128G` 晋升 `[1,0]`, `QD=0→32×2`)** | **`PPL=1.656427` / `DECODE-TF=0.021395` / `LONG-TF=0.035849` PASS**；`hbm_post_init`: `free=1.5316 GiB`, `paged_idx=1(frames=3539)`, `KV=4.82 GiB` | — | — | `prewarm=41.44s` (`L1=1.0, L14=0.0`)；`TinyLFU=33.58 GiB / 127.7M 槽`；`hit=49.76%`；**`sf_coalesced=196,435 (to=0)`**；`io_reads=13,639 (3.43 MiB)`；`gather_p50=1.00 ms` |
| **S2 · 8c Track A (`DP2×TP4×EP8`, `m0..m7`, `128G` 晋升 `[1,0]`, `QD=0→16×2`)** | **`PPL=1.656315 (+0.000052)` / `DECODE-TF=0.019189` / `LONG-TF=0.029050`**（**6 位逐位恒等 PASS**） | `16K`: `3,166.8 →` **`18,035.3 tok/s`**<br>`32K`: `3,321.4 →` **`19,630.6 tok/s`** | `C1`: **`169.3 tok/s`**（热 RAM `168.7`，`+0.4%`）<br>`C64`: **`1,707.7 tok/s`**（热 RAM `1,811.5`，`94.3%`） | **`sf_coalesced=1,517,895 (to=0)`**；`io_reads=208,686 (52.54 MiB)`；`io_coalesced=50`；`gather_p50=1.54 ms / p99=31.1 ms` |
| **S3-A · 8c Track B (`DP8×EP8`, `m0..m7`, `64G` 全冷 `O_DIRECT`, `QD=0→16×2`)** | `io_errors=0, park_delta=0` | `16K`: **`1,756.8 → 28,050.2 tok/s`**<br>`32K`: **`1,875.2 → 32,229.5 tok/s`** | `C1`: **`125.8 tok/s`**（5B `62.6`，**`2.01×`**）<br>`C64`: **`1,305.7 tok/s`**（5B `834.9`，**`+56.4%`**） | `slots=243.0M`；`hit=48.10%`；**`sf_coalesced=258,970 (to=0)`**；`io_reads=412,926 (103.96 MiB)`；`io_coalesced=90` |
| **S3-B · 8c Track B (`DP8×EP8`, `m0..m7`, `128G` 晋升 `[1,0]`, `QD=0→16×2`)** | `io_errors=0, park_delta=0` | `16K`: **`3,177.4 → 28,677.7 tok/s`**<br>`32K`: **`3,455.7 → 32,450.2 tok/s`**<br>仅 `62.6K` 预热→新未见：<br>`16K`: **`8,126.5`** / `32K`: **`10,846.8 tok/s`** | `C1`: **`135.6 tok/s`**（热 RAM `136.1`，**`99.6%`**）<br>`C64`: **`2,196.4 tok/s`**（5B `834.9`，**`2.63×`**，`ttft 0.61s`） | `prewarm=42.00s` (`L1=1.0, L14=0.0`)；`hit=45.32%`；**`sf_coalesced=679,901 (to=0)`**；`io_reads=341,830 (86.06 MiB)`；`io_coalesced=73` |

### 9.3 端到端演进总览（8c Track B 场景 B 真实硅片 `m0..m7`，`O_DIRECT` 冷启动） `[实测]`

| 指标 | Stage 2 5B (`16G, QD=64, 4K`) | S3-A (`64G, P0+P1-1`) | S3-B (`128G 晋升, P0+P1-1`) | 热 RAM HTTP 基线 (Stage 2) |
|---|---:|---:|---:|---:|
| 冷 `16K` run1 / run2 | `1,299.2` / `1,419.8 tok/s` | `1,756.8` / **`28,050.2 tok/s`** | **`3,177.4`** / **`28,677.7 tok/s`** (`105.2%`) | `27,256.1 ± 2,884.1 tok/s` |
| 冷 `32K` run1 / run2 | `1,381.8` / `1,415.8 tok/s` | `1,875.2` / **`32,229.5 tok/s`** | **`3,455.7`** / **`32,450.2 tok/s`** (`102.1%`) | `31,793.9 ± 709.6 tok/s` |
| `C1` 稳态解码 | `62.6 tok/s` | **`125.8 tok/s`** (`2.01×`) | **`135.6 tok/s`** (**`99.6%`**) | `136.1 tok/s` |
| `C64` 稳态解码 | `834.9 tok/s` | **`1,305.7 tok/s`** (`+56.4%`) | **`2,196.4 tok/s`** (**`2.63×`**) | `3,220.2 tok/s` |
