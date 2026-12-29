# Issue #002: `http_batch_prefill` 跳过 Guided 与短尾 Radix / `ResumeParked` 请求导致的伪并发排队

- **ID**: `#002`
- **严重度**: `High`（多轮 Agent 高并发场景下约 85%–91% 流量被迫回落串行单通道 `active_prefill`，呈现「2 运行、5–6 排队」伪并发与 200+ ms ITL 尾延迟抖动）
- **影响范围**: `apps/g2m_server_sched.cpp`、`apps/g2m_server_rpc.cpp`、`apps/g2m_server_internal.hpp`、`include/g2m/dsv41_engine.hpp`、`src/dsv41_engine.cpp`、`src/dsv41_prefix.cpp`、`src/dsv41_dspark_batch.cpp`、`tools/test_s2_batch_prefill.py`
- **环境**: `4x Intel Gaudi2 HL-225` (`TP4xEP4`), `SynapseAI 1.24.1`, `DeepSeek-V4.1-Flash`, `--profile interactive --chunk-active-slice-toks 4096 --max-seq-len 1048576 --kv-paged 1 --max-slots 64`, `G2M_PREFILL_SHARE_PCT=75`
- **状态**: **已修复并通过 4×Gaudi2 实卡精度 / 并批不变性 / Guided G1–G4 / C=8 多轮 Agent 并发对比、静态与 OSS 门禁及容器镜像验证**

---

## 1. 问题现象与背景

1. **线上多轮 Agent 流量严重退化为串行准入**：
   - 在 4 卡 `TP4xEP4`（`dp_groups=1`）线上流量中，实测 `guided_requests_total=230/269`、`prefix_cache_token_hit_rate=91.4%`。
   - 原 `http_batch_prefill`（`apps/g2m_server_sched.cpp:1597-1629`，`batch_pf_max_len=128`）硬排除两类最主流的 Agent 请求：
     1. 携带 `guided_wire_spec`（`tools` / JSON Schema）的请求；
     2. `probe_hit_len > 0`（Radix 前缀命中）或 `resumed_from_park` 的短尾续写请求。
   - 结果约 85%–91% 的请求无法并批，被迫回落到单通道 `active_prefill` 逐条排队执行，用户在 `C=8` 突发下明显感知「2 运行、5–6 排队」。
2. **演进约束**：
   - 长期终局架构为方案 4（Ragged Continuous Batching），因此本轮方案 2 保持手术刀式最小变更（7 个 C++ 文件 `+386 / -45` 行），**净新增 `G2M_*` 环境变量 = 0**、**HBM 增量 = +0 B**，且不引入难以拆解的历史包袱。

---

## 2. 根因分析与潜在坑位

1. **准入层硬排除**：`http_batch_prefill` 准入循环直接 `continue` 了 `pl.resumed_from_park`、`!pl.req->guided_wire_spec.empty()` 以及 `probe_hit_len(prompt_ids) > 0`。
2. **`dp_pf_reset` 误清 Guided FSM 与 `can_lazy_park` 旧状态残留**：
   - `CMD_DSPARK_DP` 在 `dp_pf_reset=1` 时会同时清空 `engine.reset_slot(s)`、`slot_hist[s]` 与 `guided_ctx->clear_slot(s)`；若提前绑定 FSM 会被首步 verify 误清。
   - `free_slot` 的 `can_lazy_park` 分支跳过 `CMD_SLOT_RELEASE`，若不显式清理 `slot_guided[s]`，后续 `ResumeParked` 会串用上一请求的 FSM。
3. **TP4 logit-gather fixup 块未区分 prefill slot**：
   - `CMD_DSPARK_DP` 的对称 TP4 fixup 块原本假设违例 slot 为 decode slot（写入 `out_multi` 与 `out_count = n_ok + 1`），若 `dp_pf_final` 违例延迟修正落入该分支会写坏输出语义。
4. **并批 commit 缺失 `host_kv_` 截断 & `ResumeParked` 超前投机行残留**：
   - `dspark_commit_batch` 与 `dspark_commit_batch_gen_tree` 原本仅裁剪了 `comp_hist_` 与 `slot_kv_seq_len_`，漏掉了 `dspark_commit_c1` 已有的 `host_kv_.truncate_slot_valid_len(kv_b, npos[b])`。短尾 `take < k_ver` 时 padding lane 的 `pos_flat >= 0` 会向 `host_kv_` 写入无效行。
   - In-place `ResumeParked` 可能残留最多 6 行 speculative over-commit 行，而 `CMD_DSPARK_DP` 不经过 `prefill_slot_range`，必须主动截断。
5. **多 DP 单 rank `CMD_PREFIX_LOAD` 隔离与死锁防护**：
   - `CMD_PREFIX_LOAD` 原未按 `pfx_owner_rank` 过滤；且 `restore_kv_radix` 在非 paged / 非 offload 模式下会触发全卡 `all_gather`，单 DP rank 靶向调用必须禁用 `use_sharded_ag`。

---

## 3. 修订方案与过程简介

### 3.1 Commit / Truncate / SHM 隔离基础加固
- **`include/g2m/dsv41_engine.hpp` & `src/dsv41_engine.cpp`**：新增 `Dsv41Engine::truncate_slot_for_resume(int slot, int start_off)`（drain C1 commit/lookahead、清 `c1_deferred_ingest_pending_` / `idx_mirror_slot_` / `c6_journal_`、`host_kv_.truncate_slot_valid_len`、裁剪 `comp_hist_` 与 `slot_kv_seq_len_`）。
- **`src/dsv41_prefix.cpp`**：为 `restore_kv_radix` 新增默认参数 `bool allow_sharded_ag = true`，门控 `use_sharded_ag`。
- **`src/dsv41_dspark_batch.cpp`**：在 `dspark_commit_batch` 与 `dspark_commit_batch_gen_tree` 的 `committed[b] > 0` 分支补齐 `if (host_kv_.enabled()) host_kv_.truncate_slot_valid_len(..., npos[b]);`。

### 3.2 2A：为 `http_batch_prefill` 解锁 Guided Decoding
- **`apps/g2m_server_internal.hpp`**：新增 `CMD_SLOT_PREPARE = 16` 与 `dp_guided_need_tok0[kMaxRanks][kMaxSlotsPerRank]`（512 B host mmap，**+0 B HBM**）。
- **`apps/g2m_server_rpc.cpp`**：
  - 新增 `CMD_SLOT_PREPARE` 处理（按 `pf_target_rank` 过滤执行 `reset_slot` 或 `truncate_slot_for_resume`、用全量 `pf_tokens` 重置 `slot_hist[s]`，并在 DP leader 绑定/清空 `slot_guided[s]`）。
  - 在 `CMD_DSPARK_DP`（线性与 `use_batch_tree` 双分支）的 `dp_pf_final` 实现与主路径一致的 Token-0 guided 校验：
    - 非 greedy / 惩罚 / logprobs：下载 logits 后走 `sample_logits(..., gd, &gs)` + `gd->advance(nt)` + shadow prefetch；
    - greedy：若 `!dp_guided_need_tok0 || is_unconstrained || is_token_allowed` 则走 fast-accept（**0 D2H / 0 TP4 gather**）；否则单 rank / 已 gather 时立刻 `argmax_allowed_logits`，TP4 未 gather 时置 `dp_g_fix_slot[i]` 与 `dp_guided_need_gather[eff_r]=1`；
    - TP4 fixup 循环按 `if (rpc->dp_is_prefill[eff_r][s])` 分流写回 `out_tokens` / `out_logprobs` / `slot_hist` 并保持 `out_count = 0`。
- **`apps/g2m_server_sched.cpp`**：
  - 移除 `guided_wire_spec` 一刀切排除；冷启动 guided / 含采样惩罚短请求准入时先走 `CMD_SLOT_PREPARE(reset=1, guided_bind=1)` 并置 `pf_need_reset = false`（防止首步 verify 误清 FSM）。
  - 在 `free_slot`（`can_lazy_park` 与 hard-release）及 `abort_req_cleanup` 全路径清理 `slot_guided[s]`。

### 3.3 2B：为 `http_batch_prefill` 解锁 Radix `full_40l` 命中与 `ResumeParked` 短尾
- **`apps/g2m_server_sched.cpp`**：
  - 仅放开非 VL、无 `prompt_logprobs`、满足 `int(plen) + kVerifyBlockK <= gen_seq_cap` 且已预留足够 KV pages、且短尾 `0 < plen - start_off <= batch_pf_max_len` 的请求。
  - **`ResumeParked` 路径**（就地复用及 multi-way `CMD_COPY_SLOT` 分叉）：严格校验 `rmin == 0 || start_off - rmin >= 128`，经 `CMD_SLOT_PREPARE(reset=0, start_off=start_off, guided_bind=1)` 0 ms 完成截断、`slot_hist` 重置与 guided 绑定，`pf_off = start_off`、`pf_need_reset = false`。
  - **Radix 前缀命中路径**：严格校验 `full_40l && ckpt_slot >= 0 && ckpt_bytes > 0 && !block_slots.empty() && (rmin == 0 || start_off - rmin >= 128)`，否则 fail-closed 回退单通道；命中后先取 lease + soft pin，再经增强版 `CMD_PREFIX_LOAD`（按 `pfx_owner_rank` 隔离、禁用单 rank `use_sharded_ag`、同步重置 `slot_hist` 与绑定 guided）直接恢复至目标 slot `pl.s`。
  - 原 `active_prefill` 的 `CMD_PREFIX_LOAD` 显式清零 `pfx_owner_rank=-1`、`pf_guided_bind=0`、`pf_guided_len=0`，杜绝字段残留。
  - `deliver_first_token_async` 增加 `defer_free`，在 `flush_deliveries` 唤醒客户端后再按 `strict_prompt_save_pos(plen)` + `rmin` 护栏执行延迟 Radix 保存（半成品 prefill 绝不写回）。

### 3.4 专项测试与压测工具
- 新增 `tools/test_s2_batch_prefill.py`：包含 Guided G1–G4 专项测试与 `C=8` 多轮 Agent 混合流量并发基准（无 `speedup >=` 门禁），并在测试过程中修正了夹具对齐（G1 长 JSON 答复 `max_tokens=160`；G3 与 `C=8` bench 在 Turn 1 同步携带 `tools` / `response_format` 以匹配聊天模板对 `system[0]` 的渲染）。

---

## 4. 实测验收证据（`4x HL-225`, `TP4xEP4`, 隔离端口验证）

### 4.1 静态门禁、L0 单测、HBM 与精度 / 不变性

| 检查项 | 结果 | 关键实测指标 |
| :--- | :--- | :--- |
| `tools/check_static_guards.py` | **PASS** | `0 violations`；`engine/src=16 (new=0)`, `g2m_server=18 (new=0)` |
| `tools/check_oss_hygiene.py` | **PASS** | `0 issues` |
| `test_safety_guards` | **PASS** | `failures=0` |
| `test_guided_decoding` | **PASS** | `129,280` 词表穷举 PDA `0` mismatch；all unit tests passed |
| HBM `synapse_free_bytes`（Before vs After） | **PASS** | `1,644,550,176 B` → `1,644,550,176 B`（**增量 `+0 B`**） |
| `code_pool_evictions_total` | **PASS** | 全程 **`0`**（测后 `code_pool_used_bytes = 58,624,256 B`） |
| `eval_ppl_logprob.py`（当前 BF16 oracle） | **PASS** | `PPL=1.656427 vs 1.656263 (delta=+0.000163, argmax_off=22/1535 [1.4332%])`；`DECODE-TF max_gap=1.2700`；`LONG-TF max_gap=0.3919` |
| `eval_ppl_logprob.py --compare`（vs 基线） | **PASS** | `delta_ppl=0.0`, `mean\|dlp\|=0.0`, `max\|dlp\|=0.0`, `argmax_agree=1535/1535 (100.0%)` |
| `eval_batch_invariance.py`（C=3..16 & Swiss Cheese） | **PASS** | 全档 `unique_seqs=1/C`、`tail_vs_full`/`tail_vs_c16` `exact=True`、`swiss_cheese C=16 max_gap=0.1881` |

### 4.2 Guided 专项测试（G1–G4）

- **G1（6 并发 JSON Schema，greedy + stochastic，含对抗文本诱导）**：**PASS**（`6/6 valid JSON`, `fast_accepts=189`, `interventions=7`, `pending_max=0`, `wall=1817.6 ms`）
- **G2（4 并发 DSML `tools`，`auto` vs `required`）**：**PASS**（`auto=plain 2/2`, `required=valid tool_calls 2/2`, `pending_max=0`, `wall=1514.4 ms`）
- **G3（4 并发 Radix + `ResumeParked` 短尾 + JSON/tools）**：**PASS**（`4/4 valid`, `cached=[1802,1802,2086,2086]`, `tails=[15,22,27,18]`, `pfx_hits=4`, `park_resumes=4`, `wall=642.2 ms`）
- **G4（6 并发跨请求清理，含原 guided slot 续写与取消后）**：**PASS**（`6/6 clean plain 'HELLO:'`，`0` JSON/DSML 残留串状态，`wall=844.9 ms`）

### 4.3 `C=8` 多轮 Agent 混合流量并发基准（同口径 Before vs After）

负载：每轮 8 路并发流式 `max_tokens=48`（3× `tools/auto` + 2× `json_schema` + 2× `tools/required` + 1× cold unguided；`tails=[18, 18, 18, 21, 21, 26, 26, 22]`，`hits=21 / misses=3`，`saved_tokens=41,760 / 42,270` [98.8%]）：

| 指标 | Before（基线） | After（方案 2） | 变化 |
| :--- | ---: | ---: | ---: |
| **Round 0（含 `ResumeParked` + fork，`resumes=5–6`）** | | | |
| `pending_requests` mean / `>0` 采样 | `1.39`（`29/66`） | **`0.15`（`1/40`）** | **-89.2%** |
| `wall_ms` / `agg_tok_per_s` | `1683.3 ms` / `150.3 tok/s` | **`1014.0 ms` / `249.5 tok/s`** | **-39.8% / +66.0%** |
| `TTFT` p50 / p95 / max | `665.4 / 906.4 / 929.5 ms` | **`423.2 / 533.2 / 533.5 ms`** | **-36.4% / -41.2% / -42.6%** |
| `ITL` p50 / p95 / p99 | `65.5 / 204.6 / 245.3 ms` | **`48.8 / 95.4 / 99.9 ms`** | **-25.5% / -53.4% / -59.3%** |
| **Measured Rounds 1–2（Radix `full_40l` 短尾 `hits=7/7`）** | | | |
| `pending_requests` mean / `>0` 采样 | `1.566`（`27/56–57`） | **`0.345`（`3/43–44`）** | **-78.0%** |
| `avg_wall_ms` / `avg_agg_tok_per_s` | `1447.59 ms` / `171.66 tok/s` | **`1108.17 ms` / `225.16 tok/s`** | **-23.4% / +31.2%** |
| `TTFT` min / p50 / p95 / max | `317.4 / 601.2 / 863.6 / 864.7 ms` | **`282.3 / 485.6 / 578.9 / 579.3 ms`** | **-19.2% p50 / -33.0% p95** |
| `ITL` p50 / p95 / p99 | `57.73 / 160.02 / 201.52 ms` | **`47.47 / 85.82 / 102.79 ms`** | **-17.8% p50 / -46.4% p95 / -49.0% p99** |
| `valid_errors` / `code_pool_evictions` | `0/24` / `0` | **`0/24` / `0`** | 无回归 |

---

## 5. Docker 评估

- `Dockerfile` 与 `docker-compose.yml` 无需配置修改（净新增 `G2M_*` 环境变量 = 0，无新增 CLI 参数或依赖）。
- 基于同步后的 `public-main` 重新构建并冒烟验证 `gaudirun:<sha>` 与 `gaudirun:latest` 运行时镜像。
