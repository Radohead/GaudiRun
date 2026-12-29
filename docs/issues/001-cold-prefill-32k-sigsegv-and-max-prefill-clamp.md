# Issue #001: 32K/64K 冷启动 Prefill `SIGSEGV (exit=139)` 与 `--max-prefill` 挤压 Decode HBM 预算

- **ID**: `#001`
- **严重度**: `Blocker`（单条恶意或无标点长请求可远程触发服务崩溃 / DoS；误配 `--max-prefill` 挤压 decode HBM）
- **影响范围**: `g2m_text`（`third_party/llama/unicode.cpp`、`src/tokenizer.cpp`）、`g2m_dsv41`（`include/g2m/phase4a_control_laws.hpp` / 开发分支 `dsv41_control_laws.hpp`、`src/dsv41_engine.cpp`）、`apps/g2m_server_cli.cpp`、`docker-compose.yml`
- **环境**: `4x Intel Gaudi2 HL-225`, `SynapseAI 1.24.1`, `DeepSeek-V4.1-Flash`（`/models/DeepSeek-V4.1-Flash`），GCC 13.3.0 Release，默认线程栈 `ulimit -s 8192`
- **状态**: **已修复并通过 4×Gaudi2 实卡冷启动、逐 Token 对拍、静态门禁与容器镜像验证**

---

## 1. 故障现象与复现

1. **32K / 64K 冷启动请求必现崩溃**：
   - 在 `--max-prefill 4096` 与 `--max-prefill 8192` 两套配置下发送冷启动长 prompt，客户端均立即收到 `RemoteDisconnected`。
   - `docker inspect` 显示 `status=exited`、`exit=139`（`SIGSEGV`）、`oom=false`，服务端日志中**无对应 `[req #N]` 请求行**。
   - 补测 64K 冷 prompt 同样在 `0.26 s` 左右 `RemoteDisconnected`，随后 `/health` 连接拒绝。
2. **`--max-prefill 8192` 相对 `4096` 无增益且挤压 decode 资源**：
   - 在旧权重布局下，增大 `--max-prefill` 会使 scratch buffer 膨胀，迫使自适应 HBM 预算求解器将 `R_dec` 从 `16384` 压缩到 `4096`、`hbmL` 从 `4/40` 压缩到 `3/40`，吞吐与长上下文并发显著受损。

复现特征输入（无需 HPU，仅调用 tokenizer 即可在默认 `8 MiB` 栈上复现）：
- 任意长度 `>= ~27K` 的连续无标点/无分段字符序列（例如连续汉字 `"字" * 32768`、Base64 载荷、压缩 JSON、长日志行、长分隔符）。

---

## 2. 定位与 4×Gaudi2 实卡证伪过程

### 2.1 日志定位
崩溃发生在打印 `[req #N]` 之前，说明故障位于 HTTP 路由解析与 **tokenizer 预分词阶段**，尚未进入 HPU prefill 执行流。

### 2.2 未修复版本的 4×Gaudi2 实卡对照（排除第二崩溃点）
为验证 HPU / `PrefillStage` 在 32K/64K 冷启动下是否存在第二个独立崩溃 Bug，使用**未修复二进制**在空闲 4×Gaudi2 上（`--max-prefill 4096`、`ulimit -s 8192`、关闭 prefix cache `G2M_PREFIX_CACHE_MB=0`）直接跑对照压测：

| 测试用例 | Prompt Tokens | 结果 | 耗时 / 吞吐 |
| :--- | ---: | :--- | :--- |
| 含标点中文 32K | `36,264` | **HTTP 200 OK** | `wall=3.046 s`, `TTFT=2.91 s`, `p_tps=11,904.0 tok/s`, `dec=127.1 tok/s` |
| 含标点中文 64K | `72,429` | **HTTP 200 OK** | `wall=4.906 s`, `TTFT=4.80 s`, `p_tps=14,764.4 tok/s`, `dec=205.8 tok/s` |
| 对照：无标点 32K 汉字 | `~32,791` | **FAIL (`RemoteDisconnected`)** | `1.340 s` 崩溃，日志无 `[req #3]` |

**关键结论**：
1. 4×Gaudi2 引擎与 HPU 侧的 32K/64K 冷启动 prefill 路径本身**不存在第二个崩溃 Bug**。
2. `exit=139` 纯粹由 tokenizer 在超长无分段连续字符上触发栈溢出引起。
3. 仅靠“含标点 32K/64K 压测通过”不能替代治本修复：线上任意一条 Base64、压缩 JSON、长日志或长无标点请求仍可单点打挂整个服务。

### 2.3 双根因汇总
- **根因 A（`SIGSEGV` + 复杂度退化）**：
  - `DeepSeek-V4.1-Flash` 的 `tokenizer.json` 中 3 条 Split 正则均未命中 `third_party/llama/unicode.cpp` 的 `unicode_regex_split_custom()` 快速路径，全部回退至 `libstdc++` 的 `std::regex` / `std::wregex` 递归回溯引擎。
  - 在默认 `8 MiB` 线程栈上，连续 `>= ~27K` 未分段字符触发递归栈溢出（`SIGSEGV`, `exit=139`）。
  - 同时，原 `Tokenizer::bpe()` 采用朴素 `O(N^2)` 扫描合并，面对超长词块时 CPU 耗时与缓存内存开销急剧放大。
- **根因 B（`--max-prefill` 虚增 scratch 挤压 decode HBM）**：
  - DeepSeek-V4.1 SP4 预填宏步长固定为每卡 `2048`（全局 `8192`），CLI 传入 `4096` 或 `8192` 对预填吞吐无额外增益，反而虚增 scratch 分配，挤压 decode 侧的 `R_dec` 与 `hbmL` 预算。

---

## 3. 治本 + 治标修复方案

### 3.1 治本 1：消除正则爆栈并补齐 DeepSeek-V4.1 线性预分词（`third_party/llama/unicode.cpp`）
1. **3 个非递归 `O(N)` 自定义切分器**（接入 `unicode_regex_split_custom()`）：
   - `unicode_regex_split_custom_digits_1_3`：精确匹配 `\p{N}{1,3}`。
   - `unicode_regex_split_custom_deepseek_cjk`：匹配 UTF-8 范围 `U+4E00..U+9FA5`（精确至 `龥 = U+9FA5`，而非 `U+9FFF`）、平假名 `U+3040..U+309F`、片假名 `U+30A0..U+30FF`。
   - `unicode_regex_split_custom_deepseek_v4`：按原始 6 分支优先级顺序实现 DeepSeek-V4.1 预分词，同时兼容 `tokenizer.json` 解码后的**字面量 `CR`/`LF`（`0x0D`/`0x0A`）**与转义 `\r\n` 形式，并合并未匹配间隙。
2. **通用 STL fallback 安全分段**：
   - 在 `unicode_regex_split_stl()` 内新增 `kMaxStlSliceCpts = 4096` 切片保护，超长输入优先在空白或字符类别边界切分（兜底硬切 4096 码点），确保未来任意未知模型正则回退至 `std::regex` / `std::wregex` 时也不会爆 `8 MiB` 栈。

### 3.2 治本 2：`Tokenizer::bpe()` 升级为等价 `O(N log N)`（`src/tokenizer.cpp`）
- 将原 `O(N^2)` 逐轮全扫描升级为 **wave-based 最小堆 + 双向链表** 实现（`#include <queue>`）：
  - 每波一次性弹出并合并所有 `rank == best_rank` 的相邻对（按 `left` 升序），再重新评分受影响的邻居对入堆。
  - 严格保持与原实现及 HuggingFace BPE 完全一致的合并次序（例如 `"aaaa" -> ["aa", "aa"]`）。
- 仅在 `word.size() <= 256` 时写入 `cache_`，避免超长连续串污染与膨胀分词缓存。

### 3.3 治本 3：`--max-prefill` 钳位保护与 CLI 校验
- 文件位置：
  - `include/g2m/phase4a_control_laws.hpp`（`public-main` / `feat/post9-l6-s2-oss-ready`；开发分支已重命名为 `include/g2m/dsv41_control_laws.hpp`）
  - `src/dsv41_engine.cpp`
  - `apps/g2m_server_cli.cpp`
- 新增 `Dsv41MaxPrefillNorm`、`kDsv41MinPrefillTokens = 2`、`kDsv41MaxPrefillTokens = 256` 与 `constexpr normalize_dsv41_max_prefill_tokens(int)`：
  - 在 `Dsv41Engine::Dsv41Engine()` 顶部（`pf_macro_T_` 选择与 `init_scratch_impl()` 之前）执行钳位，发生钳位时在 rank 0 打印 `[dsv41][WARN] --max-prefill=%d clamped -> %d (...)`。
  - CLI `--help` 补充 `[2..256]` 说明（SP4 自动扩展至每卡 `2048`）；对缺失参数或 `< 1` 的非法值直接打印 `FATAL` 并以退出码 `2` 退出，同时向后兼容旧启动脚本传入的正整数 `4096`/`8192`。

### 3.4 治标：容器有限栈纵深兜底（`docker-compose.yml`）
- 在 `gaudirun` 服务的 `ulimits` 中配置**有限 `32 MiB` 栈**：
  ```yaml
  stack:
    soft: 33554432
    hard: 33554432
  ```
- **严禁设为 `-1` / `unlimited`**：glibc `pthread_create` 在 `RLIM_INFINITY` 下会静默回退至 `2 MiB` 默认线程栈，反而更容易爆栈。

### 3.5 回归单测
- `tools/test_safety_guards.cpp`：新增 `test_dsv41_max_prefill_clamp_and_hbm_budget()`，覆盖 `{-1, 0, 1, 2, 128, 256, 2048, 4096, 8192}` 钳位与 `solve_adaptive_hbm_budget()` 预算推导。
- 隔离 / 词表回归单测：
  - 开发分支 `tools/test_tekken_and_m5_pack.cpp`：新增合成与 `--deepseek <tokenizer.json>` 压测。
  - `public-main` / `feat/post9-l6-s2-oss-ready` 的 `tools/test_runtime_serving_isolation.cpp`：新增纯 `g2m_text`（零 `dsv41`/`engram` 符号）的 `test_tokenizer_linear_bpe_and_stl_fallback()`，覆盖严格波次 BPE、`U+9FA5|U+9FA6` 边界、32K/64K/128K 连续各类字符往返与延迟、以及未加速 `"[a-z]+"` STL fallback 对 `65,536` 字符的处理。

---

## 4. 实测验收证据

### 4.1 4×Gaudi2 实卡冷启动对照（`ulimit -s 8192`，关闭 prefix cache）

| 指标 | 修复前（旧二进制，`--max-prefill 4096`） | 修复后（开发分支实卡验证，显式传 `--max-prefill 8192`） |
| :--- | :--- | :--- |
| 启动钳位与 `scratch` | `T=4096`, `scratch=2751.24 MiB` | `WARN: 8192 -> 256`, `macro_T=2048 (SP4=8192)`, `scratch=1654.32 MiB`（**-1097 MiB/卡**） |
| HBM decode 预算 | `R_dec=16384`, `hbmL=4/40`, `free=1.5314 GiB` | `R_dec=65536`, `hbmL=4/40`, `free=2.1356 GiB`（见下注） |
| `punct_zh_32k`（~36.3K tok） | **200 OK**（`wall=3.046 s`, `TTFT=2.91 s`, `11,904.0 tok/s`） | **200 OK**（`wall=3.136 s`, `TTFT=2.94 s`, `11,563.7 tok/s`） |
| `punct_zh_64k`（~72.4K tok） | **200 OK**（`wall=4.906 s`, `TTFT=4.80 s`, `14,764.4 tok/s`） | **200 OK**（`wall=4.898 s`, `TTFT=4.78 s`, `14,786.4 tok/s`） |
| `unpunct_zh_32k`（~32.8K tok） | **FAIL `1.340 s` (`RemoteDisconnected`)** | **200 OK**（`wall=2.278 s`, `TTFT=2.10 s`, `14,394.5 tok/s`） |
| `unpunct_zh_64k`（~65.6K tok） | 必然崩溃 | **200 OK**（`wall=4.322 s`, `TTFT=4.11 s`, `15,170.8 tok/s`） |

> 注：上述修复后开发分支构建的权重占用为 `85480.65 MiB`（对比旧二进制 `88607.03 MiB` 另省约 `3.05 GiB`/卡），故实测 `R_dec` 达到 `65536`。在旧权重占用模型下，`test_safety_guards` 单测已实证钳位至 `256` 对应 `R_dec=32768, hbmL=4/40`（对比未钳位 `4096` 为 `16384/4`、`8192` 为 `4096/3`）。

### 4.2 逐 Token 一致性对拍与极限词表压测（GCC 13.3.0 Release，`ulimit -s 8192`）

- **新 vs 旧 `libg2m_text.a`（真实 `DeepSeek-V4.1-Flash/tokenizer.json`，词表 `129,280`）**：
  - **`145 / 145` 样例 `mismatches = 0`**（覆盖 25 组边界串 `U+4DFF..U+9FA6`、平/片假名、缩略词、数字、代码、CRLF/空白、emoji、组合重音、控制字符、DSML 标签、4K 重复串 + 120 组确定性随机混合串）。
  - *诚实说明：目标机系统 Python 未安装 HuggingFace `tokenizers` 包，未跑第三源对照，以旧版库作为严格基线。*
- **极限长度往返与耗时（开发分支 `test_tekken_and_m5_pack --deepseek` 实测）**：
  - `cjk_32k`: `21.3 ms` (`32,768` tok)
  - `cjk_64k`: `44.8 ms` (`65,536` tok)
  - `cjk_128k`: `94.2 ms` (`131,072` tok)
  - `ascii_a_64k`: `17.3 ms` | `space_64k`: `20.3 ms` | `punct_64k`: `17.0 ms` | `digit_64k`: `4.1 ms`
  - `cjk_cycle_32k`（32K 不重复汉字）: `34.6 ms`
  - 通用 STL fallback `"[a-z]+"` 对 `65,536` 字符：`13.6 ms` 通过
- **静态与隔离门禁**：
  - `check_static_guards.py`：PASS（`0` 新增 `G2M_*`）
  - `check_oss_hygiene.py`：PASS（`0` 违规）
  - `test_guided_decoding`（`129,280` 词表穷举 PDA）：PASS（`0` mismatch）
  - `test_safety_guards`、`test_runtime_serving_isolation`（`nm` 校验 `0` `dsv41`/`engram` 符号泄漏）：PASS
  - `gaudirun:latest` 容器镜像重建并验证 `--help` `--max-prefill [2..256]`、`--max-prefill 0` 返回退出码 `2`、`>= 181` TPC `.o` 与内置钳位符号。
