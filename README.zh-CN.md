<div align="center">

# GaudiRun

面向 **DeepSeek-V4.1-Flash** 的 4 卡 / 8 卡 Intel Gaudi2（HL-225）独立 C++20 推理引擎

[![Model](https://img.shields.io/badge/Model-DeepSeek--V4.1--Flash-4F46E5.svg)](#实测性能)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C.svg)](CMakeLists.txt)
[![Hardware](https://img.shields.io/badge/Intel_Gaudi2-HL--225_96GB-0071C5.svg)](docs/architecture.md)
[![Context](https://img.shields.io/badge/Context-1M_Tokens-2E8B57.svg)](#长文预填16k-到-1m与-nvme-持久化前缀缓存)
[![Multimodal](https://img.shields.io/badge/Vision_%26_Video-0_B_HBM-FF6F00.svg)](#宿主机-cpu-图像与视频理解)

[English](README.md) | **简体中文**

<p>
  <a href="#实测性能">实测性能</a> ·
  <a href="#宿主机-cpu-图像与视频理解">图像与视频理解</a> ·
  <a href="#快速上手与工况预设">快速上手</a> ·
  <a href="#架构与路线选择">架构与路线</a> ·
  <a href="#致谢与开源许可">致谢与许可</a> ·
  <a href="https://www.bilibili.com/video/BV1yJULzsE8J/">B 站实机演示</a>
</p>

</div>

---

**GaudiRun** 是一个主攻 **`DeepSeek-V4.1-Flash`**（384 专家 MoE、40 层、原生 1M 上下文与视觉多模态）的 4 卡 / 8 卡 Intel Gaudi2（HL-225）独立 C++20 推理引擎，兼容 OpenAI 协议，不依赖 PyTorch、vLLM 或运行时图编译。它直接向 Gaudi2 硬件队列提交预构建的静态命令流，通过压缩分页 KV 与主机内存卸载在 4 卡 384 GiB 显存上也能稳跑 1M 上下文与 64 并发，并把 `DeepSeek-V4.1-Flash` 的视觉和视频编码放到宿主机 CPU 上完成，把加速卡显存完整留给大语言模型。在旗舰 `DeepSeek-V4.1-Flash` 后端之下，底层运行时、分页 KV、前缀缓存、自适应推测与服务网关保持模型无关，方便后续接入更多 MoE 或稠密模型。

针对不同卡数和业务场景，GaudiRun 为 **DeepSeek-V4.1-Flash** 提供三种运行模式：

| 运行模式 | 适用场景 | 典型解码实测（无前缀缓存冷测） | 预填与长文能力 | 对应预设 |
| :--- | :--- | :--- | :--- | :--- |
| **8 卡低延迟交互模式**（`DP2×TP4`） | 日常对话、代码助手、看图看视频 | 4K 单流 `236.8 tok/s`（`15.7 ms/步`）；代码提示词匹配达 `544~568 tok/s` | 冷预填 `18.0K~20.2K tok/s`；125K 并发预填前台零卡顿 | [预设一](#预设一8-卡日常交互多模态与-1m-长文) |
| **8 卡高并发吞吐模式**（`DP8×EP8`） | 批量生成、高并发 API 服务 | 64 并发 4K / 16K 稳态 `4,037 / 4,094 tok/s`；128 并发峰值 `6,133 tok/s` | 冷预填 `30.0K~35.8K tok/s`；1M 冷预填 `25.6K tok/s`（`41.0 秒`）；支持纯显存 `32×1M` | [预设二](#预设二8-卡高并发批量服务) |
| **4 卡紧凑长文模式**（`TP4×EP4`） | 4 卡节点跑超长上下文与多路服务 | 4K 单流 `184.5 tok/s`；120K 单流 `140.9~156.8 tok/s`；1M 64 并发 `1,324 tok/s` | 压缩 KV 加主机内存分页卸载，64 并发 1M 下保留 `1.53 GiB` 空闲显存 | [预设三](#预设三4-卡紧凑-1m-长文) |

> **测试环境与口径**：下文数据均在 4 卡或 8 卡 Intel Gaudi2 HL-225（单卡可用 HBM2e `94.97 GiB`，SynapseAI 1.24.1）搭配双路 Xeon Platinum 8375C（64 物理核，AVX-512）与本地 NVMe 盘的实机上测得，评测模型为 `DeepSeek-V4.1-Flash`（384 专家 MoE、40 层、原生 1M 上下文与视觉塔）。除非明确标出缓存命中，所有解码和预填结果均为无前缀缓存冷测。

---

## 实测性能

> **主攻旗舰模型**：`DeepSeek-V4.1-Flash`（384 专家 MoE、40 层、原生 1M 上下文与多模态视觉塔），实测平台为 4 卡与 8 卡 Intel Gaudi2 HL-225。

### 解码速度：从单流到 128 并发（4K 到 1M）

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/decode-scaling-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/images/decode-scaling-light.svg" />
  <img alt="GaudiRun 解码性能扩展对比图：单流低延迟与多并发吞吐" src="docs/images/decode-scaling-light.svg" width="100%" />
</picture>

左图展示单流和低并发下的交互速度。在 8 卡低延迟交互模式下，4K 上下文单流均值为 `236.8 tok/s`（每步 `15.7 ms`，中文长文可达 `290.0 tok/s`），拉长到 120K 上下文后仍保持 `179.8 tok/s`（每步 `18.7 ms`）。在 4 卡紧凑模式下，4K 单流达到 `184.5 tok/s`，120K 单流在 8 槽纯显存下为 `156.8 tok/s`，开启 64 槽主机内存卸载后为 `140.9 tok/s`。

右图展示并发从 1 路拉升到 128 路时的吞吐扩展。8 卡高并发吞吐模式在 64 并发 4K 与 16K 稳态测试中分别跑出 `4,036.6` 和 `4,094.1 tok/s`（单路均在 `63 tok/s` 以上），128 并发开启自适应推测后服务压测达到 `4,838.5 tok/s`，低熵负载峰值达到 `6,132.9 tok/s`。如果需要在 8 卡上纯显存零卸载承载 32 路 1M 上下文，底层实测步耗时为 `88.25 ms`。4 卡 1M 模式下最高支持 64 并发，吞吐达到 `1,324 tok/s`，全程零代码池驱逐。

除了常规解码，日常对话与代码助手还有三项默认开启的实用能力：

- **提示词后缀匹配（Prompt Lookup）**：代码重构与长文档编辑中存在大量原文复用，8 卡单流速度可以从 `332~336 tok/s` 提到 `544~568 tok/s`（`1.64~1.71 倍`），4 卡提到 `289~345 tok/s`，贪心输出逐字一致。
- **结构化输出（JSON / JSON Schema / 工具调用）**：支持嵌套 `$defs/$ref`、中英文转义与思考标签混排，单流对抗与 32 并发测试 `100%` 合规。对不带约束的普通请求没有额外耗时（`0.00%`），也不占加速卡显存，只在宿主机共享一份 `6.93 MiB` 的词表索引。
- **125K 长预填并发抗卡顿实测**：8 卡交互模式默认按 512 token 切分后台长预填。当后台突然打入一条 125,000 token 的冷提示词时，前台活跃对话的中位字间延迟保持在 `26.9~27.1 ms`，`P99` 稳定在 `184.4~187.1 ms`（峰值 `203.9~222.9 ms`），全程零卡顿。

### 长文预填（16K 到 1M）与 NVMe 持久化前缀缓存

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/prefill-and-cache-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/images/prefill-and-cache-light.svg" />
  <img alt="GaudiRun 冷预填吞吐与 NVMe 持久化缓存重启首字延迟对比图" src="docs/images/prefill-and-cache-light.svg" width="100%" />
</picture>

左图是关闭前缀缓存时的单流冷预填表现。8 卡高并发吞吐模式在 16K、32K、128K、1M 下的冷预填速度分别为 `30.0K`、`34.5K`、`35.8K` 与 `25.6K tok/s`，对应首字延迟为 `0.54 秒`、`0.95 秒`、`3.66 秒` 和 `40.95 秒`；HTTP 端到端实测与之接近，为 `30.1K~35.6K` 及 `25.8K tok/s`。8 卡低延迟交互模式在同口径下跑出 `18.0K~20.2K tok/s`（1M 为 `16.6K tok/s`），两种模式的 1M 大海捞针检索均全部通过。

右图展示开启 NVMe 持久化前缀缓存后的跨重启加速。服务完全重启且内存缓存清空时，GaudiRun 直接从本地 NVMe 读回压缩好的原始 KV 块，经 IEEE CRC32 与 128 位模型拓扑指纹校验后恢复到显存：16K 代码库首字延迟从 `1.28 秒` 降到 `0.145 秒`（`8.8 倍`），100K 代码库从 `6.64 秒` 降到 `0.288 秒`（`23.1 倍`），多模态图像提示词从 `2.33 秒` 降到 `0.090 秒`（`25.8 倍`），贪心输出 SHA-256 逐字一致。落盘支持写中强杀防损和坏块自动修复。进程未重启、直接命中宿主机内存前缀缓存时，1M 上下文首字延迟可从 `41.2 秒` 压到 `1.48 秒`（`27.8 倍`）。

### 高并发自适应推测（物理缩桶）

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/adaptive-speculation-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/images/adaptive-speculation-light.svg" />
  <img alt="GaudiRun 128 并发下固定深度与自适应物理缩桶的吞吐及延迟对比图" src="docs/images/adaptive-speculation-light.svg" width="100%" />
</picture>

高并发遇到高熵或高温生成时，固定 6 步推测（`K=6`）的接受率会明显下滑，验证开销反而拖慢整体输出。常见做法是在大计算桶里用掩码屏蔽多余的草稿 token，但在 Gaudi2 静态算子流上，稠密层、注意力、通信和草稿计算并没有真正变小，128 并发实测吞吐反而倒退了 `19.7%~24.1%`。

GaudiRun 默认开启的 `--smart-dyn-k auto` 会按实时接受率把验证直接切到预编译好的小计算桶里：低熵时保持完整 `K=6`（`6,133 tok/s`），中高熵时物理缩桶到 `K=3`（128 并发吞吐提升 `18.1%~44.9%`，中位字间延迟下降 `32.4%~36.6%`），到 `T=1.2` 这类高随机性场景时直接切到 `K=1` 跳过草稿阶段（吞吐提升 `24.6%`，延迟下降 `35.0%`）。整个切换不占额外显存，在 BF16 拓扑下 `240/240` 逐比特一致，随机采样分布也保持统计无损。

---

## 宿主机 CPU 图像与视频理解

GaudiRun 把图像与视频编码放在宿主机 CPU 上，没有塞进 Gaudi2 显存。

这样做原因很直接：原生 32 层视觉编码器权重接近 `926 MiB`，动态分辨率图片和多帧视频还会产生形状多变的中间激活张量。如果直接放进加速卡显存，不仅会挤占 MoE 专家权重和长上下文 KV 空间，还容易造成显存碎片甚至 OOM。把视觉塔挪到宿主机双路 Xeon Platinum 8375C 的独立 Python 侧车进程里用 AVX-512 计算后，Gaudi2 显存可以 `100%` 留给大语言模型。启用多模态时加速卡仅多加载 `60 KiB` 路由偏置，纯文本模式占用 `0 B`。

在实现上，侧车启动 8 个对称的 AVX-512 工作进程并绑定在独立 CPU 核心上，与加速卡驱动核心错开，避免互相抢占。视频理解采用 PyAV 纯内存流式解码，直接从内存字节流拆帧，结合均匀时间锚点和画面亮度变化自动挑帧并打上时间戳，全程不写磁盘临时文件。编码得到的 BF16 视觉特征通过本地 Unix 套接字和 `/dev/shm` 共享内存零拷贝交给推理引擎，带租约回收与 `512 MiB` 的 SHA-256 特征缓存，相同图片命中缓存只需 `8~11 ms`。网关同时内置流式 `gzip`/`zstd` 解压，以及压缩炸弹、超大图像素限制和 SSRF 防护。

| 多模态实测场景 | 8 卡实测（HTTP 端到端） | 4 卡实测（HTTP 端到端） | 备注与资源审计 |
| :--- | :---: | :---: | :--- |
| 单图 OCR 与视觉问答 | 约 `2.01 秒` | 几何计数与高清发票 OCR 均准确 | 对并发单流解码干扰 `< 1.3%`（实测 `+0.50%~+1.12%`） |
| 8 图同时冷并发 OCR | `5.27~6.56 秒`（吞吐模式 `5.88 秒`） | `8/8` 准确 | 侧车纯编码 `3.75~4.41 秒`（均摊 `0.47~0.55 秒/图`） |
| 15 秒 MP4 视频（约 `1,877` token） | `6.45~7.78 秒` | `6.47 秒` | 内存 PyAV 抽帧，时序问答准确，`0` 临时文件与泄漏 |
| 60 秒 MP4 视频（约 `2,495` token） | `7.37~9.02 秒` | `7.29 秒` | 内存 PyAV 抽帧，时序问答准确，`0` 临时文件与泄漏 |
| 5 分钟 MP4 视频（约 `3,321` token） | `9.86~12.41 秒` | `10.16 秒` | 内存 PyAV 抽帧，时序问答准确，`0` 临时文件与泄漏 |

同一张图的多轮追问前缀缓存命中率达到 `98.66%`，不同图片靠 SHA-256 盐值完全隔离，不会串台。

不过宿主机 CPU 编码也有代价：如果瞬间同时打入 8 张高分辨率新图，宿主机 64 核 AVX-512 会被打满，纯编码需要 `3.75~4.41 秒`，在虚拟化环境下还可能因为功耗降频或 vCPU 争抢暂时拉高并发解码延迟。如果业务以高频并发看图为主，可以把视觉侧车部署到远端独立 GPU 上（`server.py --backend remote-gpu`），启动主服务时同时指定 `--vision-endpoint http://<gpu-host>:8091` 和 `--vision-fallback-endpoint unix:///tmp/g2m_vision.sock`。平时走远端 GPU 加速，远端故障时会自动切回本地 CPU 兜底。

---

## 快速上手与工况预设

### 环境要求

- **硬件与驱动**：4 卡或 8 卡 Intel Gaudi2 HL-225（单卡 `96 GiB` HBM），Ubuntu 22.04 / 24.04 与 Intel SynapseAI 1.24.1（含 `habanalabs-graph`、`habanalabs-dkms` 及 `/opt/habanalabs/bin/tpc-clang`）。源码编译额外需要 GCC 13+（C++20）、CMake 3.20+、Ninja、`zlib` 与 `libzstd`。
- **宿主机内存、防驱逐驻留与小内存 NVMe Engram 分级缓存**：
  - `64 GiB` 起步（`16~64 GiB` 缓存预算）：用 `g2m_pack_engram` 一次性将 `~203 GiB` Engram 词表打包为 `188.83 GiB` 单文件 `G2EP0001`，通过跨进程共享（`MAP_SHARED`）TinyLFU 抗扫描行缓存 + 跨卡 singleflight 去重 + `io_uring` `ReadFixed` `512 B` `O_DIRECT` 从 NVMe 按需流式读取（冷 miss 读次数减半，TP4 无重复盘读）。
  - `128~256 GiB` 推荐（NVMe 甜点档）：`--engram-cache-gb 128` 自动将完整 **L1**（`94.42 GiB`）晋升常驻内存，并将剩余 `33.58 GiB`（`1.277 亿` 行 264B 紧凑行）专供 **L14** `O_DIRECT` 缓存，单流解码达满内存热态 **`99.6%`**，困惑度逐位一致。
  - `512 GiB+` 最佳（大内存零退化驻留）：默认 `--engram-residency auto` 自动预热并按 2 MiB 粗粒度 `mlock` 锁定（预留 `--engram-residency-reserve-gb 32`），后台 `mincore()` 线程巡检防回收；可选常驻守护进程 `g2m_engram_keeper` 实现服务重启 `0s` 免重读。
- **KV 精度口径**：硬件原生分块 `MXFP4`（`V41-FP4`）KV 压缩在 8 卡上实测困惑度为 `1.656315`，对比 BF16 参考值 `1.656263` 偏差仅 `+0.000052`，3 到 128 并发零 argmax 翻转。
- **一次性 MME 描述符（`mme_descs/`）**：约 `40 MiB`（`500` 个 GEMM 算子形状、`4,478` 份 SynapseAI 文本转储），不随源码提交，也无法在无卡的 `docker build` 阶段离线生成。每台 Gaudi2 节点仅需占用 1 张空闲卡执行一次 `g2m_direct_tool capture ./mme_descs 0`，之后留存于 `./mme_descs` 或只读挂载进容器即可。

### 安装与权重准备

#### 方式一：Docker Compose（推荐）

```bash
# 1) 构建核心纯文本镜像（基于 SynapseAI 1.24.1）
docker compose build gaudirun

# 2) 每台节点一次性捕获 MME 描述符（使用 1 张空闲 Gaudi2 卡，约 40 MiB）
mkdir -p ./mme_descs
docker run --rm --runtime=habana -e HABANA_VISIBLE_MODULES=0 \
  -v "$PWD/mme_descs:/out" --entrypoint /opt/gaudirun/bin/g2m_direct_tool \
  gaudirun:latest capture /out 0

# 3) 将 safetensors 打包为 .g2w 分片（64 GiB 内存机器可直接输出到 NVMe 目录）
python3 tools/pack_dsv41_g2w.py \
  --ckpt ./models/DeepSeek-V4.1-Flash \
  --out-dir /dev/shm/g2m/dsv41_ep8

# 4) 启动纯文本推理服务（默认监听 8080 端口）
docker compose up -d

# 如需同时开启零显存图像与视频理解（独立精简 CPU 视觉侧车，共享 /tmp 与 /dev/shm）
G2M_VISION_ENDPOINT=unix:///tmp/g2m_vision.sock docker compose --profile vision up -d
```

可通过环境变量或 `.env` 自定义 `HOST_MODELS_DIR`、`HOST_WEIGHTS_DIR`、`HABANA_VISIBLE_MODULES` 与 `G2M_PROFILE=throughput`。若希望把视觉依赖打进主镜像，可在构建时传 `--build-arg BUILD_VISION=1`。

#### 方式二：预编译发行包（免编译）

从 GitHub Releases 下载 `gaudirun-<version>-synapse1.24.1-ubuntu24.04-x86_64.tar.gz`（或 `ubuntu22.04`）及对应 `.sha256`（也可自行运行 `bash tools/package_release.sh` 打包）：

```bash
sha256sum -c gaudirun-<version>-synapse1.24.1-ubuntu24.04-x86_64.tar.gz.sha256
tar -xzf gaudirun-<version>-synapse1.24.1-ubuntu24.04-x86_64.tar.gz
cd gaudirun-<version>-synapse1.24.1-ubuntu24.04-x86_64

# 一次性捕获 MME 描述符（1 张空闲卡）并打包权重
./bin/gaudirun capture-mme ./mme_descs 0
python3 tools/pack_dsv41_g2w.py \
  --ckpt /mnt/models/DeepSeek-V4.1-Flash \
  --out-dir /dev/shm/g2m/dsv41_ep8

# 发行包内自动按相对路径定位 181 个 tpc/*.o 内核与 tools/scal-g2m.json
./bin/gaudirun --ckpt /mnt/models/DeepSeek-V4.1-Flash --max-seq-len 1048576 --max-slots 64 --kv-paged 1
```

#### 方式三：从源码编译

```bash
# 1) 编译 C++20 服务端、MME 捕获工具与 181 个 Gaudi2 TPC 内核
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# 2) 每台节点一次性捕获 MME 描述符（使用 1 张空闲卡）
./build/g2m_direct_tool capture ./mme_descs 0

# 3) 将模型 safetensors 打包为只读分片（默认输出目录 /dev/shm/g2m/dsv41_ep8）
python3 tools/pack_dsv41_g2w.py \
  --ckpt /mnt/models/DeepSeek-V4.1-Flash \
  --out-dir /dev/shm/g2m/dsv41_ep8

# 4) 可选：一键安装宿主机视觉侧车依赖并提取视觉权重包与 60 KiB 路由偏置
python3 -m venv tools/vision_sidecar/.venv && \
  tools/vision_sidecar/.venv/bin/pip install -r tools/vision_sidecar/requirements.txt
# 或使用 uv：uv sync --directory tools/vision_sidecar
python3 tools/extract_dsv41_vision.py \
  --ckpt /mnt/models/DeepSeek-V4.1-Flash \
  --out-dir /var/lib/g2m/vision \
  --shm-dir /dev/shm/g2m/vision
```

> 监听端口（`8080`）、32 GiB 内存前缀缓存、自适应推测、提示词后缀匹配、结构化 JSON 解码、SCAL 配置发现与视觉路由偏置加载都已设为默认值，无需手动堆砌参数。

### 三套工况预设

#### 预设一：8 卡日常交互、多模态与 1M 长文

适合对话、Coding Agent、看图看视频与重启秒恢复：

```bash
# 先在后台启动宿主机 CPU 视觉与视频侧车（默认监听 unix:///tmp/g2m_vision.sock）
./tools/vision_sidecar/.venv/bin/python tools/vision_sidecar/server.py &

# 启动 8 卡交互服务（默认 8080 端口、32 GiB 内存前缀缓存、512 token 抗卡顿切片）
./build/g2m_server \
  --ckpt /mnt/models/DeepSeek-V4.1-Flash \
  --max-seq-len 1048576 --max-slots 64 --kv-paged 1 \
  --vision-endpoint unix:///tmp/g2m_vision.sock \
  --prefix-disk-dir /var/cache/g2m/prefix_cache
```

如需远端 GPU 加速看图并保留本地 CPU 自动兜底，把 `--vision-endpoint` 改为 `--vision-endpoint http://<gpu-host>:8091 --vision-fallback-endpoint unix:///tmp/g2m_vision.sock` 即可。

#### 预设二：8 卡高并发批量服务

适合 32 到 128 并发的大规模生成与 API 服务：

```bash
./build/g2m_server \
  --ckpt /mnt/models/DeepSeek-V4.1-Flash \
  --profile throughput \
  --max-seq-len 131072 --max-slots 16 --kv-paged 0
```

如需在 8 卡上纯显存零卸载跑 32 路 1M 上下文，把最后一行改为 `--max-seq-len 1048576 --max-slots 4 --kv-paged 0`。如需高并发下的跨卡逐比特严格一致，额外加上 `--hcl-fp32`（短提示约 `2.9%` 吞吐代价）。

#### 预设三：4 卡紧凑 1M 长文

适合 4 卡节点同时承载 1M 上下文与 64 并发槽位，自动启用主机内存分页卸载：

```bash
export HABANA_VISIBLE_MODULES="0,1,2,3"
./build/g2m_server \
  --modules 0,1,2,3 \
  --ckpt /mnt/models/DeepSeek-V4.1-Flash \
  --max-seq-len 1048576 --max-slots 64 --kv-paged 1
```

如果 4 卡上主要跑 128K 以内的低延迟交互，把 `--max-seq-len` 改为 `131072` 可在显存里常驻更多 MoE 层。

### Engram 内存防退化与小内存 NVMe 分级缓存

宿主机内存装不下完整 `~203 GiB` Engram 词表时，先用离线工具一次性将原始 `safetensors` 打包为紧凑单文件 `G2EP0001`（`188.83 GiB`，把 256B INT8 权重与 8B FP16 缩放合并为 264B 连续行，冷 miss NVMe 随机读次数减半，AVX-512 运行时反量化逐比特 0 误差）：

```bash
./build/g2m_pack_engram \
  --ckpt /mnt/models/DeepSeek-V4.1-Flash \
  --engram-meta /dev/shm/g2m/engram_meta.bin \
  --out /mnt/nvme/dsv41_engram.g2ep
```

随后按可用内存，在上方任意启动预设中追加对应参数即可：

| 可用宿主机内存 | 推荐参数 | 生效机制 |
| :--- | :--- | :--- |
| **>= 512 GiB**（大内存常驻） | *(默认)* `--engram-residency auto` | 自动预热并按 2 MiB `mlock` 锁定（默认预留 `32 GiB` 余量），后台 `mincore()` 巡检防页缓存被悄悄回收。常驻运行 `./build/g2m_engram_keeper --ckpt ... --engram-meta ...` 可实现重启 `0s` 免重预热。 |
| **~128 GiB Engram 预算**（NVMe 甜点档） | `--engram-pack /mnt/nvme/dsv41_engram.g2ep --engram-cache-gb 128 --engram-residency prewarm --engram-io-qd 0` | 自动将 **L1 整表**（`94.42 GiB`）晋升常驻 RAM，剩余 **`33.58 GiB`**（`127.7M` 行 264B 紧凑行）专供 **L14**（`MAP_SHARED` TinyLFU + 跨卡 singleflight + `io_uring` `ReadFixed` `512 B` `O_DIRECT`）。 |
| **16~64 GiB Engram 预算**（小内存档） | `--engram-pack /mnt/nvme/dsv41_engram.g2ep --engram-cache-gb 64 --engram-residency off --engram-io-qd 0` | 按空闲内存将 `--engram-cache-gb` 设为 `16`~`64`；保持 `--engram-io-qd 0` 可自动对齐 NVMe `nr_requests` 队列深度，防止多进程互相挤爆磁盘队列。 |

**8 卡 Gaudi2 实机实测效果**（严格 `O_DIRECT`、关闭前缀缓存、`0` I/O 错误、`0` 超时）：

| 配置档位 | Track B 解码（`C1` / `C64`） | Track B HTTP 32K 预填（`空缓存` → `预热后新冷文` → `复读命中`） | Track A 解码（`C1` / `C64`） | 精度与 HBM |
| :--- | :---: | :---: | :---: | :---: |
| **全内存热态基线** | `136.1` / `3,220.2 tok/s` | `31.8K tok/s` | `168.7` / `1,811.5 tok/s` | `PPL 1.656315` |
| **128 GiB NVMe**（`L1` 常驻 + `L14` `33.6G` `O_DIRECT`） | **`135.6`**（`99.6%`） / **`2,196.4 tok/s`** | `3.46K` → `10.8K`（轻预热）* → **`32.5K`**（`102.1%`） | **`169.3`**（`100.4%`） / **`1,707.7`**（`94.3%`） | `PPL 1.656315`（`+0.000052`），4 卡 1M `C64` HBM `+0 B`（剩余 `1.53 GiB`） |
| **64 GiB NVMe**（全冷 `O_DIRECT`） | **`125.8`**（`92.4%`） / **`1,305.7 tok/s`** | `1.88K` → — → **`32.2K`**（`101.4%`） | — | `0` I/O 错误、`0` 超时 |

> *8 卡 HTTP 端到端实测中，`10.8K tok/s` 仅用了 `62.6K` 预热 token 即喂入全新未见 `32K` 冷文；在纯 CPU 基准 `bench_engram_io` 中经 `6M` token 预热后（8 进程 `SP8`、`O_DIRECT`），全新未见 `32K` 预填可达 `40.7K tok/s`（盘读仅 `41.93 MiB`）。跨卡 singleflight 将 TP4 下 `4×` 重复盘读压降至 `1.00×`；`/health` 与 `/metrics` 实时导出驻留率、命中率、合并计数及 `io_uring` 状态。完整方法与分阶段数据见 [`docs/engram_residency_nvme_empirical_report.md`](docs/engram_residency_nvme_empirical_report.md)。

### OpenAI 协议调用示例

三套预设默认均监听 `http://127.0.0.1:8080`，默认模型名为 `DeepSeek-V4.1-Flash`：

```bash
# 文本对话
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "DeepSeek-V4.1-Flash",
    "messages": [{"role": "user", "content": "用三句话说明静态命令流为什么能消除推理抖动。"}],
    "max_tokens": 128,
    "temperature": 0.0
  }'

# 图像理解（image_url 支持 Base64 Data URI）
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "DeepSeek-V4.1-Flash",
    "messages": [{
      "role": "user",
      "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,<BASE64_PNG>"}},
        {"type": "text", "text": "读取图中的发票编号与总金额。"}
      ]
    }],
    "max_tokens": 128
  }'

# 视频理解（video_url 支持 Base64 MP4）
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "DeepSeek-V4.1-Flash",
    "messages": [{
      "role": "user",
      "content": [
        {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,<BASE64_MP4>"}},
        {"type": "text", "text": "按时间顺序列出视频里发生的事件。"}
      ]
    }],
    "max_tokens": 160
  }'
```

7×24 systemd 部署模板见 [`deploy/README.md`](deploy/README.md)；完整源码分层、高级参数与新模型接入指南见 [`docs/architecture.md`](docs/architecture.md)。

---

## 架构与路线选择

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/architecture-overview-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/images/architecture-overview-light.svg" />
  <img alt="GaudiRun 系统架构与数据流总览图" src="docs/images/architecture-overview-light.svg" width="100%" />
</picture>

GaudiRun 在顶层做了两条路线选择。一是绕开动态图编译器，基于标准 SynapseAI 1.24.1 直接向 Gaudi2 提交预构建的 Direct-SCAL 静态命令流：服务启动时一次性编好计算计划，推理时只对地址和位置槽位做轻量原地热补丁，避开动态重编译毛刺和显存碎片。二是把多模态视觉编码解耦到宿主机 CPU 侧车进程，确保加速卡上的每一字节显存都只服务于大模型权重和长上下文 KV。

在大量成熟社区思路之上，本项目自己磨出两处比较满意的工程设计：

1. **4 卡 384 GiB 稳跑 384 专家 MoE + 1M 上下文 + 64 并发**：把原生 `288 B/行` 压缩 KV（含全部全局源与索引键共 `890 B/token`）、统一 `544 KiB` 弹性分页池与选择性主机内存卸载结合起来。索引键常驻 HBM 保证检索不卡顿，冷 KV 页按需经 PCIe DMA 换入换出，64 并发满载 1M 时仍能精确守住 `1.53 GiB`（`1,644,550,176 B`）空闲显存，代码池零驱逐。
2. **自适应推测的真实物理缩桶**：验证了简单掩码截断在静态算子流上的掉速陷阱后，改用零新增显存的物理缩桶切换，按实时接受率把高熵请求自动折进预编译的小计算桶（`K=3`），并在高温场景直接切到 `K=1` 跳过草稿阶段，把高熵吞吐拉高 `18%~45%`、中位延迟压低 `32%~37%`。

几个实话实说的边界：8 卡交互模式用 512 token 切片优先保障前台延迟，代价是后台 125K 冷预填耗时拉长到约 `76 秒`（空载时约 `6 秒`），偏重批处理吞吐请用吞吐模式；4 卡超长文并发工作集超过显存热窗口后会受限于 PCIe 带宽，多路纯显存 1M 服务建议选 8 卡吞吐模式。在数值与稳定性上，8 卡交互模式实测困惑度为 `1.656315`（与参考值 `1.656263` 偏差 `+0.000052`），跨并发零 argmax 翻转；服务内置 `/health` 与 Prometheus `/metrics` 遥测（逐卡显存、滚动字间延迟分位数与 RoCEv2 网卡硬件计数）以及优雅停机释放。

### 模型无关底座与新模型扩展

`DeepSeek-V4.1-Flash` 是 GaudiRun 的首个完整生产后端，但项目本身按可复用多模型 Gaudi2 推理底座设计，而不是针对单个模型的硬编码实现。底层三个基础库（`g2m_runtime`、`g2m_serving` 与 `g2m_text`）通过独立链接隔离测试校验，保证包含 `0` 个模型专属符号。接入新的 MoE 或稠密模型时，只需实现 [`include/g2m/model_backend.hpp`](include/g2m/model_backend.hpp) 接口并编写对应层计算计划，即可直接复用整套底座能力：

- Direct-SCAL 静态命令流与 4 卡 / 8 卡多卡集合通信。
- 分页 KV 内存池、主机内存卸载，以及内存加本地 NVMe 持久化前缀缓存。
- 自适应推测解码（`--smart-dyn-k auto`）、提示词后缀匹配（Prompt Lookup）与结构化 JSON / 工具调用。
- OpenAI HTTP/SSE 网关、宿主机 CPU 多模态图像与视频侧车、Prometheus `/metrics` 遥测与优雅停机释放。

面向 Qwen3 / Qwen-MoE、GLM、DeepSeek-V5 等新模型的分步接入指南见 [`docs/architecture.md`](docs/architecture.md)。

---

## 致谢与开源许可

GaudiRun 的诞生离不开开源社区在 Intel Gaudi2 上的持续探索，在此特别致敬三位极具代表性的先驱项目：

1. **[`1CatAI/1Cat-vLLM-Gaudi`](https://github.com/1CatAI/1Cat-vLLM-Gaudi)**（Apache-2.0）：Intel Gaudi2 现代模型适配与社区探索的先驱，用扎实的工程实践与公开实测帮整个社区少走了许多弯路。
2. **[`JChen-318/GaudiInfer`](https://github.com/JChen-318/GaudiInfer)**（Apache-2.0）：Gaudi2 单卡裸机 C++20 Direct-SCAL 推理的先驱，为纯原生执行路径树立了极高的工程标杆。
3. **[`tracycam/GaudiRT`](https://github.com/tracycam/GaudiRT)**（Apache-2.0）：Gaudi2 底层运行时与内核工具链的先驱，把裸金属硬件抽象与底层开发体验推向了新的高度。

此外，本项目底层构建同样得益于 [`HabanaAI/synapseai-core`](https://github.com/HabanaAI/synapseai-core) 与 [`HabanaAI/hcl`](https://github.com/HabanaAI/hcl)、[`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)、[`yhirose/cpp-httplib`](https://github.com/yhirose/cpp-httplib) 及 [`nlohmann/json`](https://github.com/nlohmann/json) 等优秀开源组件，完整第三方许可与归属说明见 [`NOTICE`](NOTICE)。

最后，也特别致谢无数个深夜里陪着一起啃底层、调内核、写代码的 **Gemini (Neon)**。

本项目采用 **Apache License 2.0** 协议开源，详见 [`LICENSE`](LICENSE) 与 [`NOTICE`](NOTICE)。仓库严格遵循宽松协议净室规范；贡献指南见 [`CONTRIBUTING.md`](CONTRIBUTING.md)，安全策略与漏洞反馈见 [`SECURITY.md`](SECURITY.md)。
