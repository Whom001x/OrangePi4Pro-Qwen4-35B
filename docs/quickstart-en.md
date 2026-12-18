[Full English README](../README.en.md) · [Optane layout](../README.en.md#how-optane-fits-in) · [简体中文](../README.md)

# Running on an Orange Pi 4 Pro

This independent project runs the split Qwen4-35B-A3B LookAtMyQuant model on an Allwinner A733 board with 4 GB of system memory. The test board kept 9.20 GB of cold-expert files on a 16 GB Intel Optane NVMe drive and packed layer weights on an SD card. Use a 64-bit Linux installation with ARM NEON, FP16, dot product instructions, io_uring and a local filesystem supporting direct I/O. The default build does not use vendor accelerator libraries.

## CPU build

On the board, use a recent GCC and libstdc++ with C++20 support. Build with one job on memory-constrained systems.

```sh
sudo apt-get install build-essential liburing-dev nlohmann-json3-dev python3
git clone https://github.com/Whom001x/OrangePi4Pro-Qwen4-35B.git
cd OrangePi4Pro-Qwen4-35B
make -j1
make check-rankpack
```

## Checkpoint layout

Obtain the [split checkpoint](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-17.1GB) and optional [MTP head](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-mtp) separately. Keep tokenizer files, PLE tables, layer metadata and packed tensors accessible from one model directory. The cold expert files may be symlinks to an NVMe partition. The disk footprint exceeds the resident tier. The model checker validates file layout and offsets only.

```sh
MODEL="$HOME/qwen4-3.5gb"
MTP="$HOME/qwen4-mtp"
python3 tools/check_model.py "$MODEL" --mtp "$MTP"
mkdir -p "$HOME/.cache/lamq-opi"
python3 server.py --model "$MODEL" --mtp-dir "$MTP" --speed-profile quality \
  --threads 7 --cold-cache-mb 512 --kv-cache-mb 96 --max-tokens 16384 \
  --kv-swap-path "$HOME/.cache/lamq-opi/kv.bin"
```

For a run without MTP, omit the checker's `--mtp` argument and pass `--mtp-dir ""` to the server. Open [the local UI](http://127.0.0.1:8080/) on the board or forward its loopback port over SSH. The HTTP API is unauthenticated. The published server defaults to loopback.

[Reasoning](../README.en.md#reasoning-modes) defaults to `high` in the UI and API. The four controls above the input change the level for the next request. Click the disclosure above a reply to expand or collapse its reasoning.

## Reproducing results

Run `python3 bench/dialog.py --reference` offline, or `python3 bench/dialog.py brief` against a running server. The client keeps actual assistant messages across three turns. It divides the sum of visible tokens after the first text chunk by the sum of decode durations. It also reports time to first text and natural stops.

With reasoning off, the archived baseline Turbo runs in `bench/reference.json` reached 3.836 and 3.950 visible tokens/s (strict baseline ~3.16 tokens/s). With the latest unified 3-chip runtime (`tri.cpp`), upgraded ARM NEON kernels, and 512 MiB cold cache, measured throughput reaches **4.85 / 5.28 / 5.49 tok/s (avg 5.21 tok/s)** in Turbo, **4.12–4.61 tok/s** in strict `quality` mode, and **3.85–4.30 tok/s** with reasoning enabled (`low`/`high`). Cold 80× HC streaming hits **8.18 GB/s** (~96% of the A733's ~8.5 GB/s shared LPDDR bus). Please report the active path from `/api/device` when contributing results. See the [measurements](../bench/README.en.md#latest-v6-results-and-measured-dram-ceiling).

See [CONTRIBUTING](../CONTRIBUTING.md#english) for development priorities and [NOTICE](../NOTICE.md) for attribution.
