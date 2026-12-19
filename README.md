**简体中文** · [English](README.en.md)

# 4 GB 内存 + 16 GB 傲腾跑 35B，v7.1 软硬极限压榨实测 7.32 token/s（峰值 10.36）

![Orange Pi 4 Pro 上运行 Qwen4-35B-A3B，4 GB 内存和 16 GB Intel 傲腾，v7.1 + LPDDR5-5568 + MBUS-696 实测均速 7.32 token/s、峰值 10.36 token/s](docs/orange-pi.svg)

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
> **核心亮点（v7.1 软件算子/调度 + A733 全子系统铁稳极限，外置散热满载 40–54 °C）：**
> - **端到端生成速度（正式破 10）**：三芯协同（`plan=3`）多轮 `handoff` 三轮均速 **`7.32 token/s`**（`6.16 / 7.97 / 7.83`，3/3 自然结束）；高命中复述 `ECHO-2`（`acc=100%`、`13.21 tok/轮`）实测峰值 **`10.36 token/s`**（旧 `9.91`）；日常全新生成（短答 / 长文 / 代码）**`5.4–6.1 token/s`**；纯 CPU 极速模式（`LPDDR5-5568`）`brief` 三轮均速 **`6.38 token/s`**（单轮 **`572 ms`**，`VmSwap=0`）。
> - **内存、缓存与傲腾全链路压榨**：实测板载颗粒为 **LPDDR5**（`dram_type=9`，原厂 `3600 MT/s`），解锁至 **`5568 MT/s`（+54.7%，200 GB 多线程 PRNG 0 误码）** + **DSU (L3) `1820 MHz`（2.33×）** + **`MBUS 696 MHz`（`pll-ddr/4`，零加压）** 后，**DRAM 双核 A76 `9.51 → 14.76–14.98 GB/s`（+55%–57%）**、**7 核 `7.44 → 10.82–11.19 GB/s`（+45%–50%）**、**L3 `18.34/26.54 → 40.9–48.1 / 43.5 GB/s`**、**傲腾 `O_DIRECT` 并发读 `689.4 → 790.5 MB/s`（+14.7%）**，`B=15` 下冷专家等待从 `86 ms` 直降至 **`30 ms`（-65.1%）**。
> - **默频与长稳验证**：原厂默频 Turbo **5.21 token/s**、严格 `quality` **4.12–4.61 token/s**、深度思考 `high` 超频 **`5.15–5.83 token/s`**；已完成 **2.45 小时（8,809 s / 65,489 tok，均速 `7.43 token/s`）** 满载烤机零崩溃、零 OOM。
> - **开箱能力**：默认 `64K` 上下文、`max_tokens` 默认 **`65,536 / 64K`**，内置模糊复读熔断（`SIGUSR1 → </think> →` 100% KV 复用续写），自动保存 `logs/live_stream.txt` 与 `logs/chat_history.jsonl`。

## 实测速度对比

### 最新版本（v7.1 算子与调度优化 + A733 全子系统极限）

在同台 Orange Pi 4 Pro 4 GB + 16 GB Intel 傲腾 + 外置主动散热上实测：

| 版本与硬件配置 | 场景（除注明外均 `effort=off`） | 三轮 / 均速 | 峰值 / 单轮拆解与验收 |
| :--- | :--- | ---: | :--- |
| **v7.1 终版 · `5568` + `DSU 1820` + `A76 2236` + `A55 2210` + `MBUS 696`**（三芯 `plan=3`） | **`ECHO-2` 原样复述（`acc=100%`）** | **`10.36 token/s`**（`vis=10.357`） | `383t/29r`（`13.21 t/r`），`moe 472 / d 616 / h 56 / dr 13 / `**`w 30 ms`**（旧 `9.91` 下 `w=86 ms`） |
| **v7.1 终版 · `5568` + `DSU 1820` + `A76 2236` + `A55 2210` + `MBUS 696`**（三芯 `plan=3`） | **`handoff` 三轮展开（732 tok）** | **`7.32 token/s`**（`6.16/7.97/7.83`） | 3/3 自然结束，满载 52–54 °C，刷新纪录（旧 `7.20`） |
| **v7.1 终版 · `5568` + `DSU 1820` + `A76 2236` + `A55 2210` + `MBUS 696`**（三芯 `plan=3`） | 日常全新生成（短答 / 长文 511t / 代码 511t） | **`5.37–6.05 token/s`** | `moe 254–333 / d 244–264 / h 23–28 / w 23–56 ms`；温度 51.8–52.1 °C |
| **v7.1 · `LPDDR5-5568` + `DSU 1820` + `A76 2236` + `A55 2158` + `NSI 800`**（2.45h 烤机） | 65,489 tok 连续长思考（`effort=high`） | **`7.43 token/s`**（8,809.3 s） | GPU `228K` + NPU `345K` 调用，KV 分页 `179K` 次，RSS `3289.9 MiB` 零崩溃 |
| **v7.1 · `LPDDR5-5568` + `DSU 1820` + `A76 2236` + `A55 2158`**（纯 CPU `peak=5`） | `brief` / `handoff` 三轮 | **6.38** / **6.09 token/s**（峰 `7.25`） | **`572 ms/轮`**，`VmSwap=0`，3/3 自然结束 |
| **v7.1 · `LPDDR5-5376` + `DSU 1768` + `A76 2236` + `A55 2106`**（三芯 `plan=3`） | `handoff`（800 tok）/ `brief` | **7.20**（峰 `9.91`）/ **5.95–6.20 token/s** | 历史对照组（同频较 v6 提速 **+13%–18%**，千字长输出均速 `7.56`） |
| **v7.1 · `LPDDR5-5568` + `DSU 1820`**（深度思考 `effort=high`） | 实际中文问答（326 / 68 tok） | **5.15–5.83 token/s** | 较默频 `high`（3.85–4.30）提升 **+25%–35%**，`retry=0` |
| **v6 默频 · `LPDDR5-3600` + `DSU 780` + `A76 2002` + `A55 1794`**（三芯 `plan=3`） | Turbo / 严格 `quality` / 思考 | **5.21** / **4.12–4.61** / **3.85–4.30 token/s** | Python LRU 5/5 单测通过；单轮 `776–809 ms`（初始基线 `908 ms`） |

## 带宽与超频实测

### 1. 内存、L3 缓存与傲腾 SSD 带宽提升（同机实测）

| 带宽测试项 | 原厂默频（`3600 / DSU 780 / MBUS 600`） | 历史档（`5376 / DSU 1768 / MBUS 600`） | 终版极限（`5568 / DSU 1820 / MBUS 696`） | 累计提升 |
| :--- | ---: | ---: | ---: | ---: |
| **DRAM 读带宽（2×A76）** | `9.51 GB/s` | `13.72 GB/s` | **`14.76–14.98 GB/s`** | **`+55.2%–57.5%`** |
| **DRAM 读带宽（4 核）** | `8.63 GB/s` | `11.90 GB/s` | **`12.41–12.93 GB/s`** | **`+43.8%–49.8%`** |
| **DRAM 读带宽（7 核）** | `7.44 GB/s` | `10.37 GB/s` | **`10.82–11.19 GB/s`** | **`+45.4%–50.4%`** |
| **L3 读带宽（2×A76）** | `18.34 GB/s` | `33.74 GB/s` | **`40.94–48.12 GB/s`** | **`+123%–162%`** |
| **L3 读带宽（7 核）** | `26.54 GB/s` | `45.00 GB/s` | **`43.46 GB/s`**（峰流读 `65.2 GB/s`） | **`+63.8%+`** |
| **傲腾 `O_DIRECT`（`QD=2/4`）** | `689.4 MB/s` | `689.4 MB/s` | **`790.5 MB/s`**（PCIe 3.0 ×1 ~80% 线速） | **`+14.7%`** |
| **傲腾 `wait`（`B=15` 峰值轮）** | — | `86 ms/轮` | **`30 ms/轮`** | **`-65.1%`** |
| **完整性校验** | 通过 | 2 GB 0 报错 | **200 GB PRNG + 1.5 GB `QD=4` 均 0 误码** | **100% 稳定** |

> **关键发现（为什么光超内存不够，必须配 v7.1 软件调度）：**
> 实测发现双核 A76 单独流读即可跑满 **`14.8–15.0 GB/s`**，而让 5 颗 A55 一起抢占大矩阵（≥4 MiB LM8）访存反而会把聚合带宽拉低到 `10.8–11.2 GB/s`（掉速 20%+）。v7.1 在 `B≤4` 时自动限流仅用 2×A76 吃满带宽（大 LM8 面板直降 **15%–27%**），在 `B≥8` 宽验证转为算力瓶颈时再释放全部 7 核（提速 **7%–12%**），同时用 `B=5..8` 零溢出 2-row NEON 宽核补齐 MoE 解包瓶颈。

### 2. 全志 A733 物理极限与零误码稳态表（`vf0400` · 外置主动散热）

| 子系统 | 原厂频率 | 终版铁稳频率与电压 | 幅度 | 触墙边界与安全说明 |
| :--- | ---: | ---: | ---: | :--- |
| **LPDDR5 内存** | `3600 MT/s` (`1800 MHz`) | **`5568 MT/s`** (`2784 MHz`) | **`+54.7%`** | Boot0 补丁；**200 GB PRNG `errs=0`**。`5760/5952/6144` 在 Byte 6 bit 54/55 翻转，`6336` 不开机 |
| **DSU (L3 缓存)** | `780 MHz` | **`1820 MHz`** @ `1.22 V` (`dcdc5`) | **`2.33×`** | [a733_tune.c](tools/a733_tune/a733_tune.c)（`16s SDOT8c + 105 GB PRNG errs=0`）；`1872 MHz` 合成 `errs=2` |
| **Cortex-A76 ×2** | `2002 MHz` (`1.05 V`) | **`2236 MHz`** @ `1.18 V` (`dcdc3`) | **`+11.7%`** | 已解锁软件 `.n.max=86`（纯合成可达 `2548`），但真实三芯+DMA 下 `2392@1.22V` 断连、`2444` 诱发 Optane `D3cold`（且 `2236→2392` 几乎 0 提速） |
| **Cortex-A55 ×6** | `1794 MHz` (`1.00 V`) | **`2210 MHz`** @ `1.22 V` (`dcdc5`) | **`+23.2%`** | 与 DSU 共轨，`16s SDOT8c + 30 GB PRNG errs=0`；`2314@1.24V` 8 核 `errs=4` |
| **MBUS 总线** | `600 MHz` | **`696 MHz`** (`pll-ddr/4`, 零加压) | **`+16.0%`** | Optane 实际瓶颈（`689.4→790.5 MB/s`），`QD=4 1.5 GB bad=0`；`852 MHz` (`pll-npu/1`) 在 `vdd_sys=0.90V` 断连 |
| **Intel Optane** | `689.4 MB/s` | **`790.5 MB/s`** (`QD=2/4`) | **`+14.7%`** | 槽位物理 PCIe 3.0 ×1；`MPS=256B` 报 `NonFatalErr+` 且无提速，`MRRS=4K` 无提速；内核建议加 `nvme_core.default_ps_max_latency_us=0 pcie_aspm=off pcie_port_pm=off` 防 `D3cold` |
| **NSI 总线** | `600 MHz` | **`600 MHz`**（保持原厂） | — | 实测 `NSI=800` 对 Optane **+0%** 且触发 Root Port `NonFatalErr+` |
| **PowerVR GPU** | 动态降频 | **`1008 MHz`** (`performance`) | 满频锁定 | 原厂最高 OPP 档位 |
| **VIP9000 NPU** | `852 MHz` | **`852 MHz`**（保持原厂） | — | **严禁超频 NPU 或动 `dcdc2`**（`vf0400` 缺 1008 OPP 且与 HDMI0 共轨） |

> 提示：请通过只读 `/proc/a733_clocks` 查看实时频率，**不要读取 `cpufreq/cpuinfo_cur_freq`**（内核检测到高于 `policy->max` 会立刻将 CPU 强制降回默频）。写 `cpub/cpul/dsu` 前请先将 `cpufreq` 切为 `performance`，并使用 [a733_tune.c](tools/a733_tune/a733_tune.c) 的 `/proc/a733_ctl` 电压回读硬保护接口。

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

点每条回答上的 **思考中** 或 **思考过程** 就能展开和收起。收起只影响显示。思考和正文共用 `max_tokens`（默认即 **`65,536 / 64K`**），思考耗时计入正文首字等待。正文速度扣除思考和首段文字。剩余正文不足 2 个 token，或测速窗口短于 100 毫秒时，网页会显示「短答未计速」。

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
| **A733 全子系统超频与带宽** | [tools/a733_tune/a733_tune.c](tools/a733_tune/a733_tune.c)：实时 `/proc/a733_ctl` + 电压回读硬保护（A76 2236 / A55 2210 / DSU 1820 / MBUS 696 / NSI 600）+ 只读 `/proc/a733_clocks`；Boot0 解锁 LPDDR5（`3600 → 5568 MT/s`，200 GB 0 误码） | DRAM 2×A76 `9.51 → 14.98 GB/s`，7 核 `7.44 → 11.19 GB/s`，傲腾 `689.4 → 790.5 MB/s`（**+14.7%**），`B=15` 等待 `86 → 30 ms`（**-65.1%**） |
| **服务与日志** | [server.py](server.py) 默认 `max_tokens=65536`（64K）+ 模糊复读熔断（`SIGUSR1 → </think> →` KV 复用续写），自动记录 `logs/live_stream.txt` 与 `logs/chat_history.jsonl` | 长思考防循环且 64K 长输出可完整留档复盘 |

早期默频阶段，全志 A733 受限于原厂降频的共享 LPDDR 总线（约 `8.5 GB/s`）；将 LPDDR5 锁稳在 `5568 MT/s`、DSU 拉至 `1820 MHz`、`MBUS` 提至 `696 MHz` 并叠加 v7.1 调度后，整机各物理子系统已基本触顶：日常全新输出稳跑 **`5.4–6.1 token/s`**，多轮改写均速 **`7.32 token/s`**，高命中复述峰值突破 **`10.36 token/s`**。[查看完整性能分析与负结果对照](bench/README.md#不值得重复踩的坑)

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
  --cold-cache-mb 512 --kv-cache-mb 96 --max-tokens 65536 \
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
