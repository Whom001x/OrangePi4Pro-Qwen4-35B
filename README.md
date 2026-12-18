**简体中文** · [English](README.en.md)

# 4 GB 内存 + 16 GB 傲腾跑 35B，v7.1 软硬压榨实测 7.20 token/s（峰值 9.91）

![Orange Pi 4 Pro 上运行 Qwen4-35B-A3B，4 GB 内存和 16 GB Intel 傲腾，v7.1 + LPDDR5 超频实测均速 7.20 token/s、峰值 9.91 token/s](docs/orange-pi.svg)

<p align="center">
  <a href="#实测速度对比">实测速度</a> ·
  <a href="#带宽与超频实测">带宽与超频</a> ·
  <a href="#思考模式">思考模式</a> ·
  <a href="#傲腾怎么用">傲腾存储</a> ·
  <a href="#优化进展与硬件瓶颈演进">全栈优化</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="docs/voice.md">离线语音</a> ·
  <a href="bench/README.md">性能分析</a> ·
  <a href="accelerator/README.md">GPU 与 NPU</a> ·
  <a href="LICENSE">MIT</a>
</p>

一块 **4 GB 的香橙派 4 Pro（全志 A733）**，搭配 **16 GB Intel 傲腾 NVMe** 和一张 SD 卡，离线运行 **Qwen4-35B-A3B**。常用权重常驻内存，冷专家按需通过 `io_uring` 从傲腾流式读入；支持浏览器 WebUI、命令行和兼容 OpenAI 的流式 API（**64K 上下文 / 最高 64K 输出**）。

> [!IMPORTANT]
> **核心亮点（v7.1 软件算子/调度 + A733 全链路超频，外置散热满载 33–36 °C）：**
> - **端到端生成速度**：三芯协同（`plan=3`）`handoff` 三轮均速 **`7.20 token/s`**（单轮峰值 **`9.91 token/s`**，千字长输出均速 **`7.56 token/s`**）；纯 CPU 极速模式（`LPDDR5-5568`）`brief` 三轮均速 **`6.38 token/s`**（单轮硬件耗时仅 **`572 ms`**，`VmSwap=0`）。
> - **内存与缓存带宽突破**：实测确认板载颗粒为 **LPDDR5**（`dram_type=9`，原厂 Boot0 严重降频至 `3600 MT/s`），解锁至 **`5568 MT/s`（+54.7%，2 GB 位精确校验 0 报错）** + **DSU (L3) `1820 MHz`（2.33×）** 后，**DRAM 双核 A76 带宽 `9.51 → 13.76 GB/s`（+44.7%）**、**4 核 `8.63 → 12.49 GB/s`（+44.7%）**、**7 核 `7.44 → 11.22 GB/s`（+50.8%）**，**L3 带宽提升 `+70%–84%`**（峰值流读达 **`65.2 GB/s`**）。
> - **默频与严格档**：原厂默频下 Turbo 均速 **5.21 token/s**、严格 `quality` 档 **4.12–4.61 token/s**（无剪枝/无 INT8 近似）、深度思考 `high` 在超频下实测 **`5.15–5.83 token/s`**。
> - **开箱能力**：默认 `64K` 上下文、`max_tokens` 默认 `16,384`（最高可调 **`65,536 / 64K`**），自动保存 `logs/live_stream.txt` 与 `logs/chat_history.jsonl`。

## 实测速度对比

### 最新版本（v7.1 算子与调度优化 + A733 全链路超频）

在同台 Orange Pi 4 Pro 4 GB + 16 GB Intel 傲腾 + 外置主动散热（满载 33–36 °C）上实测：

| 版本与硬件配置 | 场景（除注明外均 `effort=off`） | 三轮 / 均速 | 峰值 / 单轮拆解与验收 |
| :--- | :--- | ---: | :--- |
| **v7.1 · `LPDDR5-5568` + `DSU 1820` + `A76 2236` + `A55 2158` + `NSI 800`**（纯 CPU `peak=5`） | `brief` 三轮短答 | **6.38 token/s**（`5.41/6.86/6.88`，加权可见 **6.05**） | **`572 ms/轮`**（`moe 249–263 / dense 237–265 / head 24`），`VmSwap=0`，3/3 自然结束 |
| **v7.1 · `LPDDR5-5568` + `DSU 1820` + `A76 2236` + `A55 2158` + `NSI 800`**（纯 CPU `peak=5`） | `handoff` 三轮展开（874 tok） | **6.09 token/s**（`5.00/6.02/7.25`，加权可见 **6.10**） | 峰值 **7.25 token/s**，3/3 自然结束，满载 34–36 °C |
| **v7.1 · `LPDDR5-5376` + `DSU 1768` + `A76 2236` + `A55 2106`**（三芯 `plan=3`） | `handoff` 三轮展开（800 tok） | **7.20 token/s**（`5.34/6.36/9.91`，加权可见 **6.70**） | 单轮峰值 **`9.91 token/s`**（`acc=100%`），3/3 自然结束，满载 33–34 °C |
| **v7.1 · `LPDDR5-5376` + `DSU 1768` + `A76 2236` + `A55 2106`**（三芯 `plan=3`） | `brief` 三轮短答 | **5.95–6.20 token/s**（峰值 **7.47**） | 同频较 v6（5.25）纯软件提速 **+13%–18%**，比特级等价 |
| **v7.1 · `LPDDR5-5568` + `DSU 1820`**（深度思考 `effort=high`） | 实际中文问答（326 / 68 tok） | **5.15–5.83 token/s** | 较默频 `high`（3.85–4.30）提升 **+25%–35%**，`retry=0` |
| **v6 默频 · `LPDDR5-3600` + `DSU 780` + `A76 2002` + `A55 1794`**（三芯 `plan=3`） | Turbo / 严格 `quality` / 思考 | **5.21** / **4.12–4.61** / **3.85–4.30 token/s** | Python LRU 5/5 单测通过；单轮 `776–809 ms`（初始基线 `908 ms`） |

## 带宽与超频实测

### 1. 内存与 L3 缓存带宽提升（同机实测）

| 带宽测试项 | 原厂默频（`LPDDR5-3600 / DSU 780`） | 超频档一（`LPDDR5-5376 / DSU 1768`） | 超频档二（`LPDDR5-5568 / DSU 1820`） | 累计提升 |
| :--- | ---: | ---: | ---: | ---: |
| **DRAM 读带宽（2×A76）** | `9.51 GB/s` | `13.72 GB/s`（`+44.3%`） | **`13.76 GB/s`** | **`+44.7%`** |
| **DRAM 读带宽（4 核）** | `8.63 GB/s` | `11.90 GB/s`（`+37.9%`） | **`12.49 GB/s`** | **`+44.7%`** |
| **DRAM 读带宽（7 核）** | `7.44 GB/s` | `10.37 GB/s`（`+39.4%`） | **`11.22 GB/s`** | **`+50.8%`** |
| **L3 读带宽（2×A76，同口径）** | `18.34 GB/s` | **`33.74 GB/s`** | 流读峰值 `50.2–54.8 GB/s` | **`+84.0%+`** |
| **L3 读带宽（7 核，同口径）** | `26.54 GB/s` | **`45.00 GB/s`** | 流读峰值 **`59.5–65.2 GB/s`** | **`+69.6%+`** |
| **2 GB 内存位精确校验** | 通过 | 0 报错 | **0 报错（0.93s）** | **100% 稳定** |

> **关键发现（为什么光超内存不够，必须配 v7.1 软件调度）：**
> 实测发现双核 A76 单独流读即可跑满 **`13.76 GB/s`**，而让 5 颗 A55 一起抢占大矩阵（≥4 MiB LM8）访存反而会把聚合带宽拉低到 `10.3–11.2 GB/s`（掉速 20%+）。v7.1 在 `B≤4` 时自动限流仅用 2×A76 吃满带宽（大 LM8 面板直降 **15%–27%**），在 `B≥8` 宽验证转为算力瓶颈时再释放全部 7 核（提速 **7%–12%**），同时用 `B=5..8` 零溢出 2-row NEON 宽核补齐 MoE 解包瓶颈。

### 2. 全志 A733 已验证安全超频参数（外置主动散热）

| 子系统 | 原厂频率 | 已验证稳定频率与电压 | 提升幅度 | 调频方式与安全说明 |
| :--- | ---: | ---: | ---: | :--- |
| **LPDDR5 内存** | `3600 MT/s` (`1800 MHz`) | **`5568 MT/s`** (`2784 MHz`, `dram0=696`) | **`+54.7%`** | Boot0 `eGON.BT0` 四处 `dram_clk` 补丁 + 校验和重算 |
| **DSU (L3 缓存)** | `780 MHz` | **`1820 MHz`** @ `1.18 V` (`dcdc5`) | **`2.33×`** | [a733_tune.c](tools/a733_tune/a733_tune.c)（实测 `1872 MHz` 出现 1 bit 错，锁定 `1820` 留足余量） |
| **Cortex-A76 ×2** | `2002 MHz` | **`2236 MHz`** @ `1.18 V` (`dcdc3`) | **`+11.7%`** | `dev_pm_opp_add` 保留调压投票（硬件 PLL 上限） |
| **Cortex-A55 ×6** | `1794 MHz` | **`2158 MHz`** @ `1.18 V` (`dcdc5`) | **`+20.3%`** | `dev_pm_opp_add`（与 DSU 共轨，8 核压力 0 报错） |
| **NSI 总线** | `600 MHz` | **`800 MHz`** (`pll-peri0-800m`) | **`+33.3%`** | `clk_set_parent` 切换至 800 MHz 源 |
| **PowerVR GPU** | 动态降频 | **`1008 MHz`** (`performance`) | 满频锁定 | 原厂最高 OPP 档位 |
| **VIP9000 NPU** | `852 MHz` | **`852 MHz`**（保持原厂） | — | **严禁超频 NPU 或动 `dcdc2`**（`vf0400` 缺 1008 OPP 且与 HDMI0 共轨） |

> 提示：请通过只读 `/proc/a733_clocks` 查看实时频率，**不要读取 `cpufreq/cpuinfo_cur_freq`**（内核检测到高于 `policy->max` 会立刻将 CPU 强制降回默频）。

### 历史基线归档（`bench/reference.json`，三轮中文对话）

先让模型写取件提醒，第二轮改地点和时间，第三轮换人去取。每轮都带上前面的真实回答，保留原始基线用于 `bench/dialog.py --reference` 离线核对。

| Turbo 历史基线 | 可见输出 | 生成用时 | 输出速度 | 三轮首段等待（秒） | 自然结束 |
| :--- | ---: | ---: | ---: | :--- | ---: |
| 展开回答 | 357 token | 90.37 秒 | **3.95 token/s** | 7.82 / 5.75 / 5.07 | 3/3 |
| 限一句话 | 61 token | 15.90 秒 | **3.84 token/s** | 8.43 / 6.75 / 6.47 | 3/3 |

<details>
<summary><strong>展开看历史说明与三轮原话</strong> · 从一楼前台改到二楼资料室，第三轮还记得吗？</summary>

三轮收到首段文字后，共输出 357 个可见 token，用时 90.37 秒。首段等待单列，停止标记和被拒绝的草稿不计入。板上启用了 [加速插件和预处理缓存](accelerator/README.md)。仓库尚未提供 MTP 计算图 `hidden2048.nb` 的完整生成流程，默认 CPU 构建需要单独测速。

**第一轮**　只写一条微信消息，限一句话。告诉小周，包裹在一楼前台，周五下班前取，记得带工牌。

> 小周，包裹在一楼前台，周五下班前记得取，记得带工牌。

**第二轮**　改到二楼资料室，最晚周四中午去取。重写成一句话，保留其他要求。

> 小周，包裹在二楼资料室，最晚周四中午去取，记得带工牌。

**第三轮**　现在换成我替小周去取。只用第一人称写一句话，包含最新地点、时间和要带的东西。

> 我替小周去取包裹，地点在二楼资料室，最晚周四中午，记得带工牌。

</details>

[查看两组原始回答和计时](bench/reference.json) · [查看测试题](bench/prompts.json) · [复算方法与对照实验](bench/README.md)

## 思考模式

网页和聊天 API 默认使用 **`high`**。在输入框上方选择强度，下一条消息就会生效。切换强度无需重启，可能需要重新处理对话历史。推理速度档和思考强度可以分别选择。

| 关闭 | 轻度 | 深度（默认） | 极深 |
| --- | --- | --- | --- |
| `off` | `low` | `high` | `xhigh` |

点每条回答上的 **思考中** 或 **思考过程** 就能展开和收起。收起只影响显示。思考和正文共用 `max_tokens`（默认 `16,384`，最高可调 **`65,536 / 64K`**），思考耗时计入正文首字等待。正文速度扣除思考和首段文字。剩余正文不足 2 个 token，或测速窗口短于 100 毫秒时，网页会显示「短答未计速」。

API 请求可传 `"reasoning_effort":"low"` 等四档值。流式响应把思考放在 `delta.reasoning_content`，正文放在 `delta.content`。非流式响应使用 `message.reasoning_content` 和 `message.content`。多轮对话建议把完整的助手消息传回，便于复用上下文。达到长度上限时，如果思考还没结束，正文会留空。

## 傲腾怎么用

这块 **Intel 傲腾 16 GB**（`MEMPEK1J016GA`）通过 PCIe 3.0 ×1 连接到板子，文件系统为 ext4。Linux 识别到的设备容量约为 13.4 GiB。整套模型分开放，具体布局已在板上核对。

| 位置 | 实际存放的内容 |
| --- | --- |
| **4 GB 内存** | 推理时用的常驻权重、激活值和缓存。Turbo 档配合 Bucket-10 验证释放 149 MiB 后可给压缩专家缓存分到 **512 MiB**（严格档默认 384 MiB），KV 内存池 96 MiB |
| **16 GB 傲腾** | 40 层的全部冷专家文件，共 **9,596 个索引项、9.20 GB**，另存 LM8、panel 和 quad 预处理缓存 |
| **SD 卡** | 模型目录、各层元数据和打包权重。目录中的 40 个冷专家文件通过符号链接指向傲腾 |

路由选中某个专家时，CPU 可以先算内存里已有的部分。缺的权重由 [异步读取队列](src/direct_io.cpp) 从傲腾读入对齐的内存缓冲区，读完就能参与计算。`O_DIRECT` 绕过文件页缓存，数据仍然经过内存。

**傲腾能读多快？** 历史只读测试用约 795 KB 的请求，单个请求在途时约 **628 MB/s**，同时有 4–8 个请求时约 **690 MB/s**。另一次真实解码采样平均读了 **238 MB/s**。推理时每层按需发起读取，偶尔仍会等盘。[查看计时和对照实验](bench/README.md#傲腾读取)

复现时可用支持直接 I/O 的其他本地 NVMe。上面的速度只对应实测设备。`9.20 GB` 只统计冷专家文件，完整模型和缓存另需存储空间。

## 优化进展与硬件瓶颈演进

在初始版本（`reference.json`，Turbo 3.95 / 严格档 3.16 token/s）基础上，当前代码合入了以下全栈优化：

| 方向 | 已落地优化 | 实测效果 |
| --- | --- | --- |
| **三芯统一协同** | [tri.cpp](tri.cpp) + [src/lanes.hpp](src/lanes.hpp) + [src/flow.hpp](src/flow.hpp)：GPU 路由预测与 NPU（40× 共享专家 + 40× 最热专家 + 精确 DFP16 MTP）统一驻留 `cpu0` 异步线程，原子无阻塞回收，A76 零阻塞；CPU 同步计算 256-entry 缓存的 `fc_embedding` | 单轮硬件耗时 `908 ms → 776–809 ms`；Draft `90 → 70–74 ms` |
| **ARM NEON 算子** | [src/sdot_pairs.hpp](src/sdot_pairs.hpp) / [src/directdot.hpp](src/directdot.hpp) 双累加器 2-row RTR2/RTR3 MoE 核；[src/panel.hpp](src/panel.hpp) / [src/panel.cpp](src/panel.cpp) / [src/splitdot.hpp](src/splitdot.hpp) LM5/LM6/LM8 预取与分流；[src/lamq_kernels.cpp](src/lamq_kernels.cpp) 流水线 NEON 倒数与 A76 尾块保留 | MoE `400 → 325–350 ms`，Dense `325 → 305–313 ms`（比特级等价） |
| **带宽与内存预算** | [src/qwen4_spec.cpp](src/qwen4_spec.cpp) 零 malloc TLS 缓冲、Turbo 验证跳过尾部 Bucket 11（释放 149 MiB 给 `--cold-cache-mb 512`，4 GB 板上保住 2.48 GB 常驻 mmap 零驱逐）、放宽 Turbo 弹性草稿上限 | Head `54 → 31 ms`；默频 Turbo **5.21 token/s**，严格档 **4.12–4.61 token/s** |
| **v7.1 宽核与面板调度** | [src/directdot.hpp](src/directdot.hpp) 新增 `B=5..8` 零溢出 2-row 宽核 + `vpaddq_s32` 归约；[src/lamq_kernels.cpp](src/lamq_kernels.cpp) A76 `B=1` / A55 `B≥6` RTR3 路由；[src/qwen4_spec.cpp](src/qwen4_spec.cpp) & [src/qwen4_engine.cpp](src/qwen4_engine.cpp) 自适应双核 A76 优先面板限流（`B≤4` 仅 2×A76 跑满 `13.76 GB/s`，`B≥8` 释放全 7 核）；[src/rankpack.hpp](src/rankpack.hpp) 扩充至 128 槽上限 | 同频 `brief` 纯软件再提速 **+13%–18%**（`5.25 → 5.95–6.20`），大 LM8 面板直降 **15%–27%**，100% 比特级等价 |
| **A733 超频与带宽释放** | [tools/a733_tune/a733_tune.c](tools/a733_tune/a733_tune.c)：OPP 调压调频（A76 2236 / A55 2158 / DSU 1820 / NSI 800）+ 只读 `/proc/a733_clocks`；Boot0 解锁原厂降频的 LPDDR5（`3600 → 5568 MT/s`） | DRAM 7 核 `7.44 → 11.22 GB/s`（**+50.8%**），双核 A76 `9.51 → 13.76 GB/s`（**+44.7%**），L3 `+70%–84%`；单轮降至 **`572 ms`** |
| **服务与日志** | [server.py](server.py) 默认 `max_tokens=16384`（最高 **65,536 / 64K**），`MALLOC_MMAP_THRESHOLD_=16 MiB`，自动记录 `logs/live_stream.txt` 与 `logs/chat_history.jsonl` | 长思考与 64K 长输出可完整留档复盘 |

早期默频阶段，全志 A733 受限于原厂降频的共享 LPDDR 总线（有效带宽约 `8.5 GB/s`）；将 LPDDR5 解锁到 `5568 MT/s`、DSU 拉至 `1820 MHz` 并叠加 v7.1 自适应面板调度后，系统瓶颈已成功前移至 **MoE 2/3-bit CPU 解包算力（A76 硬件 PLL 上限 `2236 MHz`）** 与 **PCIe 3.0 ×1 傲腾冷专家读盘等待（`~40–60 ms/轮`）**。[查看完整性能分析与负结果对照](bench/README.md#不值得重复踩的坑)

**欢迎带着实测继续挑战这组数字。** 同一套题跑一遍改动前后，贴上生成速度、首段等待和完整回答，方便大家一起看速度和质量。

[提想法或发实测](https://github.com/Whom001x/OrangePi4Pro-Qwen4-35B/issues/new) · [提交 PR 前看这里](CONTRIBUTING.md)

## 快速开始

目标系统为 64 位 Linux，ARMv8.2-A，支持 FP16 和点积指令。实测板为全志 A733，2 个 Cortex-A76 和 6 个 Cortex-A55。内核需要可用的 io_uring，建议把冷专家放在支持直接 I/O 的本地 ext4 NVMe 分区上。4 GB 指设备内存，模型和缓存另占磁盘。

### 1. 编译 CPU 引擎

在板上使用支持 C++20 的 GCC 和 libstdc++。以下以 Debian 系发行版为例。

```sh
git clone https://github.com/Whom001x/OrangePi4Pro-Qwen4-35B.git
cd OrangePi4Pro-Qwen4-35B
sudo apt-get install build-essential liburing-dev nlohmann-json3-dev python3
make -j1
make check-rankpack
```

内存紧张时保留单任务构建。上面的自检使用合成输入，无需下载模型。

### 2. 准备权重

准备下列两个模型目录。仓库只分发代码和测试样本。下载和使用权重请遵守各自模型页面的条款。

| 目录示例 | 格式来源 |
| --- | --- |
| `$HOME/qwen4-3.5gb` | [Qwen4-35B-A3B LookAtMyQuant 3.5+17.1 GB 分层版](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-17.1GB) |
| `$HOME/qwen4-mtp` | [原生 MTP 预测头](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-mtp)，可选 |

主目录应能直接访问 40 层的元数据、打包权重、冷专家文件、分词器和 PLE 表。冷文件可通过符号链接指向另一块盘。实测机的文件布局见[傲腾怎么用](#傲腾怎么用)。检查程序会读取配置和文件大小，不会把整套模型加载进内存。本项目接受上述分层布局，不支持直接传入 GGUF 或普通 BF16 整模。

```sh
MODEL="$HOME/qwen4-3.5gb"
MTP="$HOME/qwen4-mtp"
python3 tools/check_model.py "$MODEL" --mtp "$MTP"
```

如果暂时没有预测头，检查时省略 `--mtp "$MTP"`，启动时显式传 `--mtp-dir ""`。这会关闭草稿解码。

### 3. 启动本地对话

```sh
mkdir -p "$HOME/.cache/lamq-opi"
python3 server.py --model "$MODEL" --mtp-dir "$MTP" \
  --host 127.0.0.1 --port 8080 --threads 7 --speed-profile quality \
  --cold-cache-mb 512 --kv-cache-mb 96 --max-tokens 16384 \
  --kv-swap-path "$HOME/.cache/lamq-opi/kv.bin"
```

用浏览器打开 [本地对话](http://127.0.0.1:8080/)。从电脑访问可使用 SSH 本地端口转发。服务没有账号认证，公开版默认只监听回环地址。KV 交换文件的父目录需可写，使用 SSD 时可把路径换到该挂载点。每次对话会实时写入 `logs/live_stream.txt`，结束后追加完整记录（含思考、正文与硬件计时）到 `logs/chat_history.jsonl`。

```sh
curl http://127.0.0.1:8080/api/device
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b-lamq","messages":[{"role":"user","content":"一句话介绍你自己。"}],"reasoning_effort":"high","max_tokens":1024,"stream":true}'
```

- `quality` 使用全专家验证和严格匹配。这里的严格是相对当前量化引擎而言。
- `turbo` 允许专家剪枝和近似接受，可以在网页切换。切换后可能需要重新处理历史消息。
- `/api/device` 返回实际激活的加速路径、缓存、温度和回退状态。首次运行建议先确认 CPU 路径正常。

### 4. 复测与开发

```sh
python3 bench/dialog.py --reference
python3 bench/dialog.py brief
python3 bench/dialog.py handoff
```

第一条离线重算已发布记录。后两条向本机服务发起关闭思考的真实对话。上面的启动命令默认使用严格档，复测 Turbo 时需先在网页中切换，并核对实际启用的加速器和缓存。请分别记录首字等待、输出速度、自然结束和回答内容。比较版本时保持模型、缓存、档位及输入历史一致。

| 入口 | 内容 |
| --- | --- |
| [tri.cpp](tri.cpp) | 统一三芯协同插件（异步 GPU 路由预测 + NPU 共享/热专家 + DFP16 MTP） |
| [src/direct_io.cpp](src/direct_io.cpp) | 异步冷专家读取、缓存准入和 KV 分页 |
| [src/qwen4_spec.cpp](src/qwen4_spec.cpp) | 草稿预测、主模型批量验证、Bucket-10 裁剪和回退 |
| [src/flow.hpp](src/flow.hpp) | 执行已就绪的专家，原子回收 NPU 热专家并重叠读盘 |
| [src/dispatch.hpp](src/dispatch.hpp) | 按预测命中率和等待时间调整预取 |
| [src/lamq_kernels.cpp](src/lamq_kernels.cpp) | 低比特查表、ARM NEON 点积、A76 尾块调度和线程池 |
| [server.py](server.py) | Python 标准库 WebUI、流式接口与对话日志留档 |

## 许可与来源

本仓库独立维护，代码采用 [MIT](LICENSE)。模型布局与量化算法参考 [LookAtMyQuant](https://github.com/ShinMegamiBoson/lookatmyquant)，保留原作者版权声明。模型、厂商 SDK、驱动和编译图不在本仓库的授权范围内。详细信息见 [NOTICE](NOTICE.md)。
