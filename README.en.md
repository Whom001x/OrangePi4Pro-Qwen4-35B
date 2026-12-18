[简体中文](README.md) · **English**

# Running a 35B model on 4 GB RAM and 16 GB Intel Optane at 7.20 tok/s (9.91 peak)

![Orange Pi 4 Pro running Qwen4-35B-A3B with 4 GB of RAM and 16 GB of Intel Optane. v7.1 + LPDDR5 overclock reached 7.20 tok/s avg (9.91 tok/s peak).](docs/orange-pi.svg)

<p align="center">
  <a href="docs/voice.md#installation">Offline voice</a> ·
  <a href="#reasoning-modes">Reasoning</a> ·
  <a href="#measured-benchmarks">Results</a> ·
  <a href="#how-optane-fits-in">Storage layout</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="bench/README.en.md">Benchmarks</a> ·
  <a href="accelerator/README.en.md">GPU and NPU</a> ·
  <a href="#optimization-progress-and-hardware-limits">Hardware limits</a>
</p>

**Qwen4-35B-A3B runs offline on an Orange Pi 4 Pro.** The board keeps frequently used experts in RAM and fetches other experts from a 16 GB Intel Optane NVMe drive. An SD card holds the rest of the model files. All inference runs on the board. You can use a browser, the command line or a streaming HTTP API.

> [!IMPORTANT]
> **Latest measured throughput (v7.1 2-row wide NEON + A76-first adaptive panel dispatch + LPDDR5/DSU/CPU overclock with active cooling @ 33–36 °C):**
> - **v7.1 + LPDDR5-5376 + DSU 1768 (3-chip `plan=3`)**: 3-turn `handoff` avg **`7.20 tok/s`** (`5.34 / 6.36 / 9.91`, weighted visible **`6.70 tok/s`**, 3/3 natural stops); 3-turn `brief` **`5.95–6.20 tok/s`** (peak `7.47 tok/s`); long 1,149-tok run **`7.56 tok/s` avg** (`7.81` peak).
> - **v7.1 + LPDDR5-5568 (+54.7%) + DSU 1820 + A76 2236 + A55 2158 + NSI 800 (CPU-only `peak=5`)**: 3-turn `brief` avg **`6.38 tok/s`** (`5.41 / 6.86 / 6.88`, weighted visible **`6.05 tok/s`**, **`572 ms/round`**, `VmSwap=0`); 3-turn `handoff` **`6.09 tok/s` avg** (`7.25` peak, 3/3 natural stops). Passed 2 GB bit-exact RAM verify (**0 errors**); L3 reaches **`65.2 GB/s`**, 7-core DRAM **`11.22 GB/s` (+50.8%)**, 2×A76 DRAM **`13.8 GB/s` (+45%)**.
> - **Stock-clock baseline (v6, `LPDDR5-3600 / DSU 780 / A76 2002`)**: Turbo 3-turn avg **5.21 tok/s**, strict `quality` **4.12–4.61 tok/s**, reasoning (`low`/`high`) **3.85–4.30 tok/s**; default `max_tokens=16,384` (up to **65,536 / 64K**), logged automatically to `logs/live_stream.txt` and `logs/chat_history.jsonl`.

## Reasoning modes

The web UI and chat API default to **`high`**. Pick a level above the chat input. The next message uses it without restarting the engine. Switching levels can trigger a fresh prefill of the conversation. The speed profile is independent of this setting.

| Off | Light | Deep (default) | Extra deep |
| --- | --- | --- | --- |
| `off` | `low` | `high` | `xhigh` |

Click the disclosure above a reply to expand or collapse reasoning during and after generation. Collapsing it only changes what you see. Reasoning and the answer share `max_tokens`. Time to first answer includes reasoning. Answer throughput excludes reasoning and the first visible answer chunk. The UI skips speed estimates for fewer than two remaining answer tokens or a measurement window under 100 ms.

Set `"reasoning_effort":"low"` or another level in a request to override the default. Streaming responses use `delta.reasoning_content` for reasoning and `delta.content` for the answer. Non-streaming responses use `message.reasoning_content` and `message.content`. Send the complete assistant message back on the next turn for context reuse. If the token limit interrupts reasoning, the answer remains empty.

**The historical benchmarks below used `off`.** The benchmark client requests it explicitly to keep the workload comparable.

## Measured benchmarks

### Latest build (v7.1 kernel & dispatch tuning + A733 full-stack overclock)

Measured on the same Orange Pi 4 Pro 4 GB (on-board **LPDDR5**, `dram_type=9`) + 16 GB Intel Optane with active cooling (33–36 °C full load):

| Build & Clock Config | Workload (`reasoning_effort=off`) | 3-Turn / Avg Throughput | Peak / Breakdown & Checks |
| :--- | :--- | ---: | :--- |
| **v7.1 · `LPDDR5-5568` + `DSU 1820` + `A76 2236` + `A55 2158` + `NSI 800`** (CPU-only `peak=5`) | `brief` 3-turn | **6.38 tok/s** (`5.41/6.86/6.88`, vis **6.05**) | **`572 ms/rnd`** (`moe 249–263 / dense 237–265 / head 24`), `VmSwap=0`, 3/3 natural stops |
| **v7.1 · `LPDDR5-5568` + `DSU 1820` + `A76 2236` + `A55 2158` + `NSI 800`** (CPU-only `peak=5`) | `handoff` 3-turn (874 tok) | **6.09 tok/s** (`5.00/6.02/7.25`, vis **6.10**) | **7.25 tok/s** peak, 3/3 natural stops, 34–36 °C load |
| **v7.1 · `LPDDR5-5376` + `DSU 1768` + `A76 2236` + `A55 2106`** (3-chip `plan=3`) | `handoff` 3-turn (800 tok) | **7.20 tok/s** (`5.34/6.36/9.91`, vis **6.70**) | **`9.91 tok/s`** peak (`acc=100%`), 3/3 natural stops, 33–34 °C load |
| **v7.1 · `LPDDR5-5376` + `DSU 1768` + `A76 2236` + `A55 2106`** (3-chip `plan=3`) | `brief` 3-turn | **5.95–6.20 tok/s** (peak **7.47**) | **+13%–18%** pure software speedup over same-clock v6 (5.25), bit-exact |
| **v6 stock · `LPDDR5-3600` + `DSU 780` + `A76 2002` + `A55 1794`** (3-chip `plan=3`) | Turbo 3-turn / strict `quality` / reasoning | **5.21** / **4.12–4.61** / **3.85–4.30 tok/s** | Python LRU 5/5 tests PASS; `776–809 ms/rnd` (baseline `908 ms`) |

> Note: The A733 live clock/voltage kernel module is included in [tools/a733_tune/a733_tune.c](tools/a733_tune/a733_tune.c) (uses `dev_pm_opp_add` to retain regulator votes and exposes read-only `/proc/a733_clocks`. **Never overclock the NPU or touch `dcdc2`** — the `vf0400` silicon bin omits the 1008 MHz OPP and shares `dcdc2` with HDMI0).

### Archived baseline (`bench/reference.json`, three-turn dialog)

We asked for a parcel pickup reminder, changed the location and deadline, then changed who would collect it. Each request included the model’s actual earlier replies. These archived baseline logs remain unchanged for offline verification via `bench/dialog.py --reference`.

| Archived Turbo baseline | Visible tokens | Decode time | Tokens/s | Time to first text per turn (s) | Natural stops |
| :--- | ---: | ---: | ---: | :--- | ---: |
| Open-ended (`handoff`) | 357 | 90.37 s | **3.95** | 7.82 / 5.75 / 5.07 | 3/3 |
| One sentence (`brief`) | 61 | 15.90 s | **3.84** | 8.43 / 6.75 / 6.47 | 3/3 |

The archived longer run produced **357 visible tokens in 90.37 seconds** after the first chunk of each turn. We count time to first text separately and exclude the first chunk, stop tokens and rejected drafts. The figures describe decode throughput on those original runs.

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
| **4 GB RAM** | Resident weights, activations and caches. Turbo with Bucket-10 verify frees 149 MiB to support a **512 MiB** compressed expert cache (384 MiB default in strict mode) plus a 96 MiB in-memory KV pool. |
| **16 GB Intel Optane** | All 40 cold-expert files (**9.20 GB** on disk, **9,596 indexed entries**), plus LM8, panel and quad caches. |
| **SD card** | The model directory, layer metadata and packed layer weights. Each of the 40 cold files is a symlink to the NVMe partition. |

A mixture-of-experts model uses a subset of experts at each step. When the router selects an expert, the runtime can start work on cache hits while [`io_uring` reads](src/direct_io.cpp) fetch missing weights into aligned RAM buffers. [Ready experts](src/flow.hpp) can run as reads complete. `O_DIRECT` bypasses the filesystem page cache. The SSD still transfers data into system memory.

**What does the drive deliver?** A read-only test on the cold files reached about **628 MB/s** at queue depth 1 and **690 MB/s** at depths 4–8. A separate decode trace averaged **238 MB/s**. Layer dependencies make demand bursty, so individual reads can still delay a token. [See the storage measurements](bench/README.en.md#optane-reads).

Other local NVMe drives with direct I/O support can be used. The 9.20 GB figure covers the cold files on this particular board. Budget additional storage for the other weights, caches and KV backing file.

## Optimization progress and hardware limits

Building on the archived baseline (`reference.json`, 3.95 tok/s Turbo / 3.16 tok/s strict), this release includes:

| Area | Implemented changes | Measured impact |
| --- | --- | --- |
| **Unified 3-chip runtime** | [tri.cpp](tri.cpp), [src/lanes.hpp](src/lanes.hpp), [src/flow.hpp](src/flow.hpp): dedicated async `cpu0` worker threads for PowerVR GPU router forecasting and VIP9000 NPU (40× shared + 40× top-hot INT8 experts + exact DFP16 MTP `fc_hidden`), lock-free atomic harvest (`tri_ready`), and 256-entry cached CPU `fc_embedding` | Per-round hardware time `908 ms → 776–809 ms`; Draft `90 → 70–74 ms` |
| **Bit-exact ARM NEON** | [src/sdot_pairs.hpp](src/sdot_pairs.hpp) / [src/directdot.hpp](src/directdot.hpp) 2-row dual-accumulator RTR2/RTR3 MoE kernels; [src/panel.hpp](src/panel.hpp) / [src/panel.cpp](src/panel.cpp) / [src/splitdot.hpp](src/splitdot.hpp) LM5/LM6/LM8 prefetch & `splitdot` dispatch; [src/lamq_kernels.cpp](src/lamq_kernels.cpp) pipelined `vrecpeq`+NR reciprocal and A76 tail-reserve | MoE `400 → 325–350 ms`, Dense `325 → 305–313 ms` (bit-exact) |
| **Memory & bandwidth tuning** | [src/qwen4_spec.cpp](src/qwen4_spec.cpp) 4-thread cold-DDR cap for HC LM8 panels (8.18 GB/s peak), zero-malloc TLS scratch, Bucket-10 Turbo verify (freeing 149 MiB for `--cold-cache-mb 512`), and relaxed elastic Turbo drafts up to 7–8 tokens/round | Head `54 → 31 ms`; Turbo 3-turn avg **5.21 tok/s**, strict `quality` **4.12–4.61 tok/s** |
| **v7.1 NEON & panel dispatch** | [src/directdot.hpp](src/directdot.hpp) zero-spill 2-row wide `B=5..8` MoE kernel + `vpaddq_s32` reduction; [src/lamq_kernels.cpp](src/lamq_kernels.cpp) A76 `B=1` / A55 `B≥6` RTR3 routing; [src/qwen4_spec.cpp](src/qwen4_spec.cpp) & [src/qwen4_engine.cpp](src/qwen4_engine.cpp) adaptive A76-first panel thread limits (2×A76 saturates 13.8 GB/s for `B≤4`, all 7 threads for `B≥8`); [src/rankpack.hpp](src/rankpack.hpp) 128-slot cap | **+13%–18%** same-clock `brief` speedup (`5.25 → 5.95–6.20`), up to **-27%** on large LM8 panels, bit-exact |
| **A733 overclocking module** | [tools/a733_tune/a733_tune.c](tools/a733_tune/a733_tune.c): OPP clock/voltage tuner (A76 2236 / A55 2158 / DSU 1820 / NSI 800) + read-only `/proc/a733_clocks` (avoids `cpuinfo_cur_freq` downclock trigger); paired with Boot0 LPDDR5 tuning from stock 3600 MT/s to **5568 MT/s (+54.7%)** | 7-core DRAM `7.44 → 11.22 GB/s` (+50.8%), 2×A76 DRAM `9.51 → 13.8 GB/s` (+45%), L3 `26.5 → 65.2 GB/s`; **`572 ms/round`** |
| **Server & logging** | [server.py](server.py) default `max_tokens=16384` (up to 65,536 / 64K), `MALLOC_MMAP_THRESHOLD_=16 MiB`, live streaming (`logs/live_stream.txt`) and persistent JSONL (`logs/chat_history.jsonl`) recording | Long reasoning runs and multi-turn metrics saved automatically |

While an early trace showed low standalone GPU (8.9%) and NPU (2.5%) utilization, current microbenchmarks show the Allwinner A733 is fundamentally bound by its **~8.5 GB/s shared LPDDR bus** (cold 80× HC already reaches **8.18 GB/s ≈ 96%**) and the **PCIe 3.0 ×1 Optane link (~629 MB/s)**. Further large gains require higher arithmetic intensity per byte read, longer accepted MTP bursts, or wider memory buses. [Historical profiling notes and negative results](bench/README.en.md#hardware-profile)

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
  --cold-cache-mb 512 --kv-cache-mb 96 --max-tokens 16384 \
  --kv-swap-path "$HOME/.cache/lamq-opi/kv.bin"
```

Open the [local chat UI](http://127.0.0.1:8080/) on the board or forward the loopback port over SSH. The server has no built-in authentication and listens on loopback by default. The KV backing file needs a writable parent directory. To use NVMe for KV, point `--kv-swap-path` to a writable location on that drive. Each request streams live output to `logs/live_stream.txt` and appends full prompts, reasoning, answers, and hardware stats to `logs/chat_history.jsonl`.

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
| [tri.cpp](tri.cpp) | Unified 3-chip plugin (async GPU router + NPU shared/hot experts + DFP16 MTP) |
| [src/direct_io.cpp](src/direct_io.cpp) | Asynchronous reads, cache admission and KV paging |
| [src/qwen4_spec.cpp](src/qwen4_spec.cpp) | Draft generation, batched verification, Bucket-10 Turbo verify and rollback |
| [src/flow.hpp](src/flow.hpp) | Overlap ready experts and atomic NPU hot-expert harvest with storage reads |
| [src/dispatch.hpp](src/dispatch.hpp) | Adapt prefetching to hit rates and wait time |
| [src/lamq_kernels.cpp](src/lamq_kernels.cpp) | Low-bit lookup tables, ARM NEON dot products, A76 tail-reserve and thread pool |
| [server.py](server.py) | Web UI, streaming API and JSONL session logger built with the Python standard library |

## License and attribution

This independent project is released under the [MIT license](LICENSE). The tensor layout and quantization code build on [LookAtMyQuant](https://github.com/ShinMegamiBoson/lookatmyquant). The original copyright notice is preserved. Weights, vendor SDKs, drivers and compiled graphs have separate terms. See [NOTICE](NOTICE.md).
