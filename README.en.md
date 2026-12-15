[简体中文](README.md) · **English**

# Running a 35B model on 4 GB of RAM and 16 GB of Intel Optane

![Orange Pi 4 Pro running Qwen4-35B-A3B with 4 GB of RAM and 16 GB of Intel Optane. A three-turn Turbo run reached 3.95 tokens per second.](docs/orange-pi.svg)

<p align="center">
  <a href="docs/voice.md#installation">Offline voice</a> ·
  <a href="#reasoning-modes">Reasoning</a> ·
  <a href="#three-turn-benchmarks">Results</a> ·
  <a href="#how-optane-fits-in">Storage layout</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="bench/README.en.md">Benchmarks</a> ·
  <a href="accelerator/README.en.md">GPU and NPU</a> ·
  <a href="#where-to-help">Contribute</a>
</p>

**Qwen4-35B-A3B runs offline on an Orange Pi 4 Pro.** The board keeps frequently used experts in RAM and fetches other experts from a 16 GB Intel Optane NVMe drive. An SD card holds the rest of the model files. All inference runs on the board. You can use a browser, the command line or a streaming HTTP API.

> [!IMPORTANT]
> **There is still room to improve.** We measured **3.95 tokens/s** in one three-turn conversation using approximate Turbo decoding with reasoning off. A separate strict run reached **3.16 tokens/s**. The GPU and NPU still spend time idle. Help us reach **4 tokens/s in strict mode** and **8 tokens/s in Turbo** while keeping multi-turn replies coherent.

## Reasoning modes

The web UI and chat API default to **`high`**. Pick a level above the chat input. The next message uses it without restarting the engine. Switching levels can trigger a fresh prefill of the conversation. The speed profile is independent of this setting.

| Off | Light | Deep (default) | Extra deep |
| --- | --- | --- | --- |
| `off` | `low` | `high` | `xhigh` |

Click the disclosure above a reply to expand or collapse reasoning during and after generation. Collapsing it only changes what you see. Reasoning and the answer share `max_tokens`. Time to first answer includes reasoning. Answer throughput excludes reasoning and the first visible answer chunk. The UI skips speed estimates for fewer than two remaining answer tokens or a measurement window under 100 ms.

Set `"reasoning_effort":"low"` or another level in a request to override the default. Streaming responses use `delta.reasoning_content` for reasoning and `delta.content` for the answer. Non-streaming responses use `message.reasoning_content` and `message.content`. Send the complete assistant message back on the next turn for context reuse. If the token limit interrupts reasoning, the answer remains empty.

**The historical benchmarks below used `off`.** The benchmark client requests it explicitly to keep the workload comparable.

## Three-turn benchmarks

We asked for a parcel pickup reminder, changed the location and deadline, then changed who would collect it. Each request included the model’s actual earlier replies. We ran each set of Chinese prompts once.

| Turbo workload | Visible tokens | Decode time | Tokens/s | Time to first text per turn (s) | Natural stops |
| :--- | ---: | ---: | ---: | :--- | ---: |
| Open-ended (`handoff`) | 357 | 90.37 s | **3.95** | 7.82 / 5.75 / 5.07 | 3/3 |
| One sentence (`brief`) | 61 | 15.90 s | **3.84** | 8.43 / 6.75 / 6.47 | 3/3 |

The longer run produced **357 visible tokens in 90.37 seconds** after the first chunk of each turn. We count time to first text separately and exclude the first chunk, stop tokens and rejected drafts. The figures describe decode throughput on these specific runs.

Both runs used [precomputed caches and optional accelerator plugins](accelerator/README.en.md). The public CPU build needs its own benchmark. The repository does not yet include the full build procedure for one of the MTP graphs, `hidden2048.nb`.

<details>
<summary><strong>Read the short conversation</strong> · Original replies with English translations</summary>

**Turn 1** · Write a one-sentence WeChat reminder for Xiao Zhou. The parcel is at the first-floor front desk. Pick it up by the end of work on Friday and bring an employee badge.

> 小周，包裹在一楼前台，周五下班前记得取，记得带工牌。
>
> Xiao Zhou, your parcel is at the first-floor front desk. Remember to collect it before you leave work on Friday and bring your badge.

**Turn 2** · Change the location to the second-floor records room and the deadline to noon on Thursday. Keep the other requirements.

> 小周，包裹在二楼资料室，最晚周四中午去取，记得带工牌。
>
> Xiao Zhou, your parcel is in the second-floor records room. Pick it up by noon on Thursday and remember your badge.

**Turn 3** · I’m picking it up for Xiao Zhou now. Write one sentence in the first person with the latest place, deadline and item to bring.

> 我替小周去取包裹，地点在二楼资料室，最晚周四中午，记得带工牌。
>
> I’m picking up the parcel for Xiao Zhou in the second-floor records room by noon on Thursday, and I need to remember my badge.

The prompts above are paraphrased in English. The Chinese replies are verbatim. The longer run also retained the changes but repeated similar suggestions. A natural stop only means the reply finished without hitting the length limit. We have yet to quantify Turbo’s quality loss.

</details>

[Exact prompts](bench/prompts.json) · [Raw replies and timings](bench/reference.json) · [Measurement method](bench/README.en.md)

## How Optane fits in

The test board uses an **Intel Optane 16 GB** module (`MEMPEK1J016GA`) on a PCIe 3.0 ×1 link. Linux reports a 13.4 GiB block device. The NVMe partition uses ext4.

| Tier | What lives there |
| --- | --- |
| **4 GB RAM** | Resident weights, activations and caches. The measured runs used a 384 MiB compressed expert cache and a 96 MiB in-memory KV pool. |
| **16 GB Intel Optane** | All 40 cold-expert files (**9.20 GB** on disk, **9,596 indexed entries**), plus LM8, panel and quad caches. |
| **SD card** | The model directory, layer metadata and packed layer weights. Each of the 40 cold files is a symlink to the NVMe partition. |

A mixture-of-experts model uses a subset of experts at each step. When the router selects an expert, the runtime can start work on cache hits while [`io_uring` reads](src/direct_io.cpp) fetch missing weights into aligned RAM buffers. [Ready experts](src/flow.hpp) can run as reads complete. `O_DIRECT` bypasses the filesystem page cache. The SSD still transfers data into system memory.

**What does the drive deliver?** A read-only test on the cold files reached about **628 MB/s** at queue depth 1 and **690 MB/s** at depths 4–8. A separate decode trace averaged **238 MB/s**. Layer dependencies make demand bursty, so individual reads can still delay a token. [See the storage measurements](bench/README.en.md#optane-reads).

Other local NVMe drives with direct I/O support can be used. The 9.20 GB figure covers the cold files on this particular board. Budget additional storage for the other weights, caches and KV backing file.

## Where to help

An early, separate trace measured **8.9% average GPU load** and **2.5% of the decode window spent executing NPU graphs**, using different counters. In a paired test, a larger GPU batch and more INT8 offload moved throughput from 3.84 to 3.85 tokens/s. We have yet to establish whether DRAM bandwidth is saturated. [Profiling notes and negative results](bench/README.en.md#hardware-profile)

| Area | Current behavior | An experiment worth trying |
| --- | --- | --- |
| CPU and memory | ARM NEON kernels unpack low-bit weights and compute dot products. | [Reuse one weight load across more token positions.](src/sdot_tile.hpp) |
| GPU and NPU | The GPU predicts experts to prefetch. The NPU handles shared-expert gate and up projections. | [Measure whether earlier prefetch hides enough I/O to justify synchronization.](lanes.cpp) |
| Optane | The scheduler runs ready experts while reads are in flight. | [Track useful prefetches, bytes read and stalls per visible token.](src/dispatch.hpp) |
| Multi-token prediction (MTP) | The model drafts several tokens, then verifies them together. | [Measure extra experts fetched per accepted draft token.](src/qwen4_spec.cpp) |

**We welcome hardware measurements and small, reproducible PRs.** Run the same prompts before and after the change. Share the configuration, time to first text, visible throughput, natural stops and at least one complete public reply. No board handy? You can [check the benchmark math offline](#reproduce-the-results) or add tests for strict decoding.

[Open an issue](https://github.com/Whom001x/OrangePi4Pro-Qwen4-35B/issues/new) · [Contribution guide](CONTRIBUTING.md#english) · [Accelerator setup](accelerator/README.en.md)

## Quick start

The reference board uses an Allwinner A733 with two Cortex-A76 cores and six Cortex-A55 cores. Use 64-bit Linux with ARMv8.2-A, FP16 and dot-product instructions, a kernel with `io_uring` enabled, and local storage supporting direct I/O. The CPU build works without vendor GPU or NPU SDKs.

### 1. Build the CPU engine

On a Debian-based board with a C++20-capable GCC and libstdc++, run the following commands. A single build job keeps peak memory down. The synthetic self-test needs no model files.

```sh
git clone https://github.com/Whom001x/OrangePi4Pro-Qwen4-35B.git
cd OrangePi4Pro-Qwen4-35B
sudo apt-get install build-essential liburing-dev nlohmann-json3-dev python3
make -j1
make check-rankpack
```

### 2. Prepare the weights

Download the checkpoint separately and follow its license. This runtime expects the split LookAtMyQuant layout. It cannot load a GGUF file or a standard BF16 checkpoint directly.

| Example location | Model files |
| --- | --- |
| `$HOME/qwen4-3.5gb` | [Qwen4-35B-A3B LookAtMyQuant 3.5+17.1 GB split checkpoint](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-17.1GB) |
| `$HOME/qwen4-mtp` | [Native MTP head](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-mtp), optional |

The model directory must expose all 40 layers’ metadata, packed weights, cold files, tokenizer files and PLE tables. You can symlink cold files to the SSD as described in the [storage layout](#how-optane-fits-in). The checker validates metadata, file sizes and index ranges without loading all weights.

```sh
MODEL="$HOME/qwen4-3.5gb"
MTP="$HOME/qwen4-mtp"
python3 tools/check_model.py "$MODEL" --mtp "$MTP"
```

Without an MTP head, omit `--mtp "$MTP"` from the check and pass `--mtp-dir ""` to the server to disable drafting.

### 3. Start a local chat

```sh
mkdir -p "$HOME/.cache/lamq-opi"
python3 server.py --model "$MODEL" --mtp-dir "$MTP" \
  --host 127.0.0.1 --port 8080 --threads 7 --speed-profile quality \
  --cold-cache-mb 384 --kv-cache-mb 96 \
  --kv-swap-path "$HOME/.cache/lamq-opi/kv.bin"
```

Open the [local chat UI](http://127.0.0.1:8080/) on the board or forward the loopback port over SSH. The server has no built-in authentication and listens on loopback by default. The KV backing file needs a writable parent directory. To use NVMe for KV, point `--kv-swap-path` to a writable location on that drive.

From a second terminal on the board, check the active engine and stream a reply.

```sh
curl http://127.0.0.1:8080/api/device
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b-lamq","messages":[{"role":"user","content":"Introduce yourself in one sentence."}],"reasoning_effort":"high","max_tokens":1024,"stream":true}'
```

- `quality` uses full expert verification and strict draft matching against this quantized engine.
- `turbo` allows expert pruning and approximate draft acceptance. Switching profiles in the UI can require reprocessing the conversation.
- `/api/device` reports the active accelerator, fallbacks, caches and temperature. Verify the CPU path before adding plugins.

## Reproduce the results

```sh
python3 bench/dialog.py --reference
python3 bench/dialog.py brief
python3 bench/dialog.py handoff
```

The first command recalculates the archived numbers offline. The other two send real three-turn conversations to the local server with reasoning explicitly off. The example server starts in strict mode. To compare with the archived Turbo data, select Turbo and check which accelerators and caches are active. Keep prompts, history, hardware and cache state matched across builds.

| Source | Responsibility |
| --- | --- |
| [src/direct_io.cpp](src/direct_io.cpp) | Asynchronous reads, cache admission and KV paging |
| [src/qwen4_spec.cpp](src/qwen4_spec.cpp) | Draft generation, batched verification and rollback |
| [src/flow.hpp](src/flow.hpp) | Overlap ready experts with storage reads |
| [src/dispatch.hpp](src/dispatch.hpp) | Adapt prefetching to hit rates and wait time |
| [src/lamq_kernels.cpp](src/lamq_kernels.cpp) | Low-bit lookup tables, NEON dot products and thread pool |
| [server.py](server.py) | Web UI and streaming API built with the Python standard library |

## License and attribution

This independent project is released under the [MIT license](LICENSE). The tensor layout and quantization code build on [LookAtMyQuant](https://github.com/ShinMegamiBoson/lookatmyquant). The original copyright notice is preserved. Weights, vendor SDKs, drivers and compiled graphs have separate terms. See [NOTICE](NOTICE.md).
