**简体中文** · [English](#english)

# 接手开发

欢迎提交可复现的问题、测试用例和小范围改动。先跑一次无模型自检，再按 [基准说明](bench/README.md) 复测真实对话。没有开发板时也能离线核对统计和测试对话客户端。

```sh
python3 -m unittest discover -s tests
python3 bench/dialog.py --reference
# 以下在 ARM64 开发板运行
make -j1
make check-rankpack
make check-dense
```

## 值得先做的三件事

1. **一次读权重，多算几个位置。** 从 `src/sdot_tile.hpp` 和 `src/rankpack.hpp` 入手，记录同一专家被几个位置复用。把解包与点积一起计时，同时覆盖缓存未命中。可以先用 `make check-tile` 检查数值误差。
2. **控制草稿验证成本。** 在 `src/qwen4_spec.cpp` 里比较每轮新增的专家数、通过的 token 数和总耗时。多通过一个草稿，未必抵得过新增专家带来的读盘和计算。
3. **为严格档增加回归用例。** 用固定分词输入和相同设置对照接受前缀、回退后的状态与最终 token。再用中文多轮任务单独检查近似档的质量损失。

## 拉取请求应提供的证据

- 给出设备、系统、编译器、模型布局、启动参数、实际加速路径和缓存初态。先确认对照组没有触发意外回退。
- 用同一组提示对照，注明是否复用上下文。分别给出首段等待、输出 token 数、输出秒数、自然结束次数和至少一段可以公开的完整回答。
- 调整量化、剪枝或预测时说明准确度变化。保留严格档，避免将近似结果当作严格加速。
- 权重、SDK、登录信息、用户对话、网络地址和本地部署脚本请留在自己的机器上。构建产物放在 `build/`。

## English

[Project overview](README.en.md) · [Measurement guide](bench/README.en.md) · [Optane layout](README.en.md#how-optane-fits-in) · [GPU and NPU setup](accelerator/README.en.md)

You can check the conversation client and archived results without a board or model.

```sh
python3 -m unittest discover -s tests
python3 bench/dialog.py --reference
```

On ARM64, run `make -j1`, `make check-rankpack` and `make check-dense`. Test live conversations with `python3 bench/dialog.py brief` and `python3 bench/dialog.py handoff`.

### Where to start

1. **Reuse low-bit weights.** In [sdot_tile.hpp](src/sdot_tile.hpp) and [rankpack.hpp](src/rankpack.hpp), measure how often the same expert serves multiple positions. Time unpacking and dot products together, including cache misses. Check numerical error with `make check-tile`.
2. **Measure the cost of accepting one more token.** In [qwen4_spec.cpp](src/qwen4_spec.cpp), log extra experts fetched, accepted drafts and total time per round. Check whether extra reads from the SSD cancel out the benefit.
3. **Protect strict decoding.** Use identical token IDs and settings to compare accepted prefixes, state after rollback and final tokens. Test quality separately on the approximate path with multi-turn prompts.

### What to include in a PR

Small, reproducible pull requests are welcome. Include the hardware, compiler, exact flags, cache state, baseline and candidate runs. Report time to first text separately from decode throughput. Include natural stops and a shareable output example. Distinguish approximate decoding from strict verification. Never commit model data, SDKs, credentials or private prompts.
