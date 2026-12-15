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
  --threads 7 --cold-cache-mb 384 --kv-cache-mb 96 \
  --kv-swap-path "$HOME/.cache/lamq-opi/kv.bin"
```

For a run without MTP, omit the checker's `--mtp` argument and pass `--mtp-dir ""` to the server. Open [the local UI](http://127.0.0.1:8080/) on the board or forward its loopback port over SSH. The HTTP API is unauthenticated. The published server defaults to loopback.

[Reasoning](../README.en.md#reasoning-modes) defaults to `high` in the UI and API. The four controls above the input change the level for the next request. Click the disclosure above a reply to expand or collapse its reasoning.

## Reproducing results

Run `python3 bench/dialog.py --reference` offline, or `python3 bench/dialog.py brief` against a running server. The client keeps actual assistant messages across three turns. It divides the sum of visible tokens after the first text chunk by the sum of decode durations. It also reports time to first text and natural stops.

With reasoning off, the archived Turbo runs reached 3.836 and 3.950 visible tokens/s on two sets of prompts with optional GPU/NPU plugins and precomputed caches. These are historical single runs. The strict profile uses full expert verification. Turbo includes approximate draft acceptance and expert pruning. Please report the active path from `/api/device` when contributing results.

The board still has idle GPU and NPU time. A separate, earlier profiling run measured 8.91% average GPU load and 1.054 seconds of NPU execution in a 41.83-second decode window. These metrics cannot establish a DRAM bandwidth limit or predict a speedup. A separate strict run reached about 3.16 tokens/s. The goals of 4 tokens/s in strict mode and 8 in Turbo remain open. See the [measurements](../bench/README.en.md#hardware-profile).

See [CONTRIBUTING](../CONTRIBUTING.md#english) for development priorities and [NOTICE](../NOTICE.md) for attribution.
