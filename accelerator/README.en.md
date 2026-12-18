[简体中文](README.md) · **English** · [Project README](../README.en.md)

# Caches and optional accelerators

Start with the [CPU build and model check](../README.en.md#quick-start). The default build has no vendor SDK dependency. These optional steps target developers working on A733 boards.

> [!IMPORTANT]
> The original accelerated runs used a board-specific MTP graph, `build/accel/hidden2048.nb`. Its full generation procedure is still missing from this release. Building the shared-expert graphs alone will not reproduce the archived Turbo setup. We welcome a reproducible build procedure for that graph.

## CPU caches

Run from the repository root. The generated caches consume additional storage. Check free space first and regenerate them if model files move or their modification times change.

```sh
MODEL="$HOME/qwen4-3.5gb"
python3 prepare_lm8.py "$MODEL"
make build/pack_panel.so
python3 prepare_panel.py "$MODEL"
# Optional, requires NumPy
python3 prepare_quad.py "$MODEL" build/lanes/quad
```

The LM8 cache holds row-quantized values. The panel cache lays out matrices for ARM dot products. The loader validates the corresponding model files. The web service can select the quad cache when its directory is present. The test board stored these caches on [Intel Optane](../README.en.md#how-optane-fits-in).

## Device plugins

- [lanes.cpp](../lanes.cpp) (`make lanes`) uses PowerVR OpenCL to predict cold experts for the next layer. Predictions drive prefetch only. The model still computes the actual routing decisions. VIPLite runs the shared expert's gate and up projections using DFP16 `sharednets`/`wide` graphs.
- [tri.cpp](../tri.cpp) (`make tri`) is the unified 3-chip runtime: it pins async PowerVR GPU router forecasting and VIP9000 NPU execution (40× INT8 shared + 40× INT8 top-hot experts + exact DFP16 MTP `hidden2048.nb`) to `cpu0` with lock-free atomic harvest (`tri_ready`) so Cortex-A76 threads never block. `server.py` enables `LAMQ_TRI=1` automatically when `build/lanes/i8` is present.
- [fuse_mtp.cpp](fuse_mtp.cpp) provides the draft layer projection interface. The main model verifies the resulting candidate tokens.
- [mknbg.c](mknbg.c) builds NBG graphs in a matching OpenVX development environment. Device and SDK versions affect graph compatibility.

You will need `CL/cl.h`, `vip_lite.h`, OpenSSL development files, and compatible PVROCL, NBGlinker and VIPhal libraries. The [Makefile](../Makefile) looks for vendor libraries in `build/lanes/vnd/usr/lib` and `build/accel/vnd/usr/lib`. Use `CPPFLAGS` for additional header paths. The repository excludes SDKs, device libraries, compiled graphs and derived weights.

```sh
make lanes      # Standard DFP16 sharednets/wide plugin
# Or build the unified 3-chip plugin when build/lanes/i8 is available:
make tri
make mtp-plugin
python3 accelerator/extract_shared.py "$MODEL" sharedinput
```

Keep `sharedinput` local because it contains data derived from the model. Build `accelerator/mknbg.c` with your matching OpenVX headers and libraries. Then generate the shared graphs and their manifests.

```sh
python3 compile_shared.py sharedinput build/lanes/sharednets --width 6 --compiler ./mknbg
python3 compile_shared.py sharedinput build/lanes/wide --width 8 --compiler ./mknbg
```

The script checks per-layer inputs against the model and records SHA-256 hashes for compiled graphs. If you have compatible NBG files, omit `--compiler` to rebuild the manifest.

## Runtime checks

| Location | Purpose |
| --- | --- |
| `build/accel/libmtp_fusion.so` and `build/accel/hidden2048.nb` | Native MTP plugin and matching hidden projection graph |
| `build/lanes/lanes.so` and `build/lanes/sharednets/manifest` | Scheduling plugin and base graph manifest |
| `build/lanes/wide/manifest` | Optional wider batches |
| `/dev/vipcore` and `/dev/dri/renderD128` | Device access for the account running inference |

The web UI exposes the pipeline when the required components are present. Use only a graph compiled for the correct projection. The server defaults to the CPU path without a local `startup_accel.txt`.

After selecting the accelerator in the web UI, inspect `engine.accelerator`, `engine.accel_fallback` and `engine.last_accel` at `/api/device`. A successful build alone cannot confirm which device ran a request. Include the observed path with your [benchmark results](../bench/README.en.md).
