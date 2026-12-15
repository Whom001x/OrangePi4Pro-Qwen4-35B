# Orange Pi 4 Pro 上的 Qwen4-35B-A3B

在 **4 GB 香橙派 4 Pro** 上离线运行 Qwen4-35B-A3B。用 C++20 和 ARM NEON 计算压缩权重，把常用专家留在内存，其他专家按路由结果从 NVMe 读取。提供命令行、浏览器对话和流式 API。

An independent ARM64 inference runtime for the split LookAtMyQuant checkpoint. The CPU path does not require a GPU or NPU SDK. See [English quick start](docs/quickstart-en.md).

[快速开始](#快速开始) · [复测数据](bench/README.md) · [GPU 和 NPU](accelerator/README.md) · [接手开发](CONTRIBUTING.md) · [MIT](LICENSE)

## 这块板跑到了多快

同一台板上，极速档完成了两组连续中文对话。每轮都带上模型上一轮的真实回答，第三轮需要记住已经改过的地点和时间。

| 三轮对话 | 可见输出 | 首段文字后的总时间 | 输出速度 | 每轮首段等待 | 自然结束 |
| --- | ---: | ---: | ---: | --- | ---: |
| 限一句话的取件提醒 | 61 token | 15.90 秒 | **3.84 token/s** | 8.43 / 6.75 / 6.47 秒 | 3/3 |
| 允许展开回答的取件提醒 | 357 token | 90.37 秒 | **3.95 token/s** | 7.82 / 5.75 / 5.07 秒 | 3/3 |

以上是有加速插件和预处理缓存的历史实测。两组各一次，提示不同。极速档会剪枝并放宽部分草稿的接受条件。实际文字和停顿见 [逐轮记录](bench/reference.json)，可以直接用 Python 重算。新装的 CPU 路径需要单独测速。

> 我替小周去取包裹，地点在二楼资料室，最晚周四中午，记得带工牌。

这是短对话最后一轮的原始输出。长对话能记住要求，也会给出多份相似文案。自然结束只说明没有被截断。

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

主目录应能直接访问 40 层的元数据、打包权重、冷专家文件、分词器和 PLE 表。冷文件可通过符号链接指向另一块盘。检查程序会读取配置和文件大小，不会把整套模型加载进内存。本项目接受上述分层布局，不支持直接传入 GGUF 或普通 BF16 整模。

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
  --cold-cache-mb 384 --kv-cache-mb 96 \
  --kv-swap-path "$HOME/.cache/lamq-opi/kv.bin"
```

用浏览器打开 [本地对话](http://127.0.0.1:8080/)。从电脑访问可使用 SSH 本地端口转发。服务没有账号认证，公开版默认只监听回环地址。KV 交换文件的父目录需可写，使用 SSD 时可把路径换到该挂载点。

```sh
curl http://127.0.0.1:8080/api/device
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b-lamq","messages":[{"role":"user","content":"一句话介绍你自己。"}],"max_tokens":80,"stream":true}'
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

第一条离线重算已发布记录。后两条向本机服务发起真实对话。请分别记录首字等待、输出速度、自然结束和回答内容。比较版本时保持模型、缓存、档位及输入历史一致。

| 入口 | 内容 |
| --- | --- |
| [src/direct_io.cpp](src/direct_io.cpp) | 异步冷专家读取、缓存准入和 KV 分页 |
| [src/qwen4_spec.cpp](src/qwen4_spec.cpp) | 草稿预测、主模型批量验证和回退 |
| [src/flow.hpp](src/flow.hpp) | 执行已就绪的专家，把读取和计算重叠 |
| [src/dispatch.hpp](src/dispatch.hpp) | 按预测命中率和等待时间调整预取 |
| [src/lamq_kernels.cpp](src/lamq_kernels.cpp) | 低比特查表、NEON 点积和线程池 |
| [server.py](server.py) | Python 标准库 WebUI 和流式接口 |

## 许可与来源

本仓库独立维护，代码采用 [MIT](LICENSE)。模型布局与量化算法参考 [LookAtMyQuant](https://github.com/ShinMegamiBoson/lookatmyquant)，保留原作者版权声明。模型、厂商 SDK、驱动和编译图不在本仓库的授权范围内。详细信息见 [NOTICE](NOTICE.md)。
