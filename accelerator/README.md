**简体中文** · [English](README.en.md)

# 预处理缓存与可选加速插件

先确认 CPU 路径和模型格式可用。以下步骤只供在同类 A733 设备上继续开发。默认 `make` 完全独立于厂商 SDK。

## CPU 缓存

在仓库根目录运行。脚本会写入可重建的派生缓存，占用额外存储。准备前请检查磁盘空间。模型位置或修改时间变化后应重新生成。

```sh
MODEL="$HOME/qwen4-3.5gb"
python3 prepare_lm8.py "$MODEL"
make build/pack_panel.so
python3 prepare_panel.py "$MODEL"
# 可选，需要 NumPy
python3 prepare_quad.py "$MODEL" build/lanes/quad
```

LM8 缓存保留按行量化值，panel 缓存改变矩阵布局以便 ARM 点积读取。加载过程会校验相应的模型文件。quad 缓存供 Web 服务在目录存在时选择。

## 板端插件

- `lanes.cpp` 通过 PowerVR OpenCL 预测下一层可能需要的冷专家，结果仅用来预读。真实路由由模型计算。共享专家的门控和上投影可由 VIPLite 执行（匹配 `sharednets` / `wide` 的 DFP16 图）。
- `tri.cpp`（`make tri`）是统一三芯协同插件：将 PowerVR GPU 路由预测与 VIP9000 NPU（40× INT8 共享专家 + 40× INT8 最热专家 + 精确 DFP16 MTP `hidden2048.nb`）统一封装在 `cpu0` 异步线程中，配合原子无阻塞回收（`tri_ready`）消除 A76 主核等待；当 `build/lanes/i8` 存在时由 `server.py` 自动启用 `LAMQ_TRI=1`。
- `fuse_mtp.cpp` 实现草稿层投影接口。主模型仍验证 MTP 生成的候选。
- `mknbg.c` 在配套 OpenVX 编译环境中构建 NBG。不同设备及 SDK 生成的图未必兼容。仓库不附带 SDK、设备库、图或模型派生权重。

准备 `CL/cl.h`、`vip_lite.h`、OpenSSL 开发文件及设备匹配的 PVROCL、NBGlinker、VIPhal 库。Makefile 在 `build/lanes/vnd/usr/lib` 与 `build/accel/vnd/usr/lib` 查找对应厂商库。可用 `CPPFLAGS` 指定头文件目录。

```sh
make lanes      # 标准 DFP16 sharednets/wide 插件
# 或在具备 build/lanes/i8 时构建统一三芯插件：
make tri
make mtp-plugin
python3 accelerator/extract_shared.py "$MODEL" sharedinput
```

将 `sharedinput` 作为模型派生数据保留在本地。在配套编译环境里，使用其 OpenVX 头文件和库构建 `accelerator/mknbg.c`，再运行以下脚本。它按模型校验每一层的原始数据和已生成图的 SHA-256。已生成 NBG 时可以省略 `--compiler`，只重建清单。

```sh
python3 compile_shared.py sharedinput build/lanes/sharednets --width 6 --compiler ./mknbg
python3 compile_shared.py sharedinput build/lanes/wide --width 8 --compiler ./mknbg
```

## 启用条件

历史板端协同档还使用与 MTP 隐藏投影匹配的 `build/accel/hidden2048.nb`。该图的完整生成流程尚未随仓库提供。不要把任意图重命名为该文件。默认 Web 端需要完整的依赖组合才会显示 pipeline 选项。

| 位置 | 用途 |
| --- | --- |
| `build/accel/libmtp_fusion.so` 和 `build/accel/hidden2048.nb` | 原生 MTP 插件检测 |
| `build/lanes/lanes.so` 和 `build/lanes/sharednets/manifest` | 协同插件和基础图清单 |
| `build/lanes/wide/manifest` | 可选的宽批量图 |
| `/dev/vipcore` 和 `/dev/dri/renderD128` | 板端运行用户需要相应的设备访问权限 |

检查 `/api/device` 的 `engine.accelerator`、`engine.accel_fallback` 和 `engine.last_accel`。插件编译成功不代表设备实际参与推理。可用性确认后，可以通过网页选择加速档。启动时未提供本地 `startup_accel.txt` 将使用 CPU。
