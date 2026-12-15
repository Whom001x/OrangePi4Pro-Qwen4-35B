# 本地语音输入 / Offline Mandarin dictation

[中文主页](../README.md) · [English README](../README.en.md)

输入框上方选择麦克风，点「说话」开始一次录音。停顿约 1 秒后结束，也能点「取消」。关闭「说完发送」可先校对文字。如果输入框里已有草稿，识别结果会追加到后面，保留草稿等待确认。界面中的「本机」指打开浏览器的那台设备。

- **电脑**　推荐使用下面的 SSH 本地转发。浏览器直接用麦克风需要安全上下文和用户授权。
- **手机**　可通过可信 HTTPS 页面使用麦克风。普通局域网 HTTP 页面提供录音文件入口，浏览器能否直接录音取决于系统文件选择器。
- **板载麦克风**　只在香橙派本地或 SSH 本地转发入口提供。点选后调用 `arecord` 读取 ES8389。请确认周围的人同意录音。服务启动和打开网页都不会启动麦克风。
- **运行方式**　单次上限 30 秒，静音约 7 秒放弃。音频直接在内存处理，识别子进程空闲 60 秒后退出。自动发送时，文字会进入当前对话历史。轻量模型可能误识别专有名词或同音词。

## Installation

The UI detects the optional runtime via `GET /api/voice`. The original 35B engine and its caches are independent of this feature. These instructions assume the board has Python 3 with NumPy, a matching ARM64 wheel and a writable home directory for the account running the web service. Use [Sherpa-ONNX](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/online-transducer/zipformer-transducer-models.html) with the [14M Mandarin checkpoint](https://huggingface.co/csukuangfj/sherpa-onnx-streaming-zipformer-zh-14M-2023-02-23). Check the upstream terms for the weights. Run from the repository root.

```sh
export LAMQ_VOICE_DIR="$HOME/.local/share/lamq-voice"
mkdir -p "$LAMQ_VOICE_DIR/model"
python3 -m pip install --only-binary=:all: --target "$LAMQ_VOICE_DIR/runtime" sherpa-onnx==2.0.4
base="https://huggingface.co/csukuangfj/sherpa-onnx-streaming-zipformer-zh-14M-2023-02-23/resolve/204ad334e2e683fd295359930cc16fc0432a23ac"
for name in tokens.txt encoder-epoch-99-avg-1.int8.onnx decoder-epoch-99-avg-1.int8.onnx joiner-epoch-99-avg-1.int8.onnx
do
  curl -fL "$base/$name" -o "$LAMQ_VOICE_DIR/model/$name" || exit 1
done
# Optional native endpoint detector. A Python fallback is included.
cc -O2 -fPIC -shared voice_endpoint.c -o "$LAMQ_VOICE_DIR/libendpoint.so"
```

Keep `voice.py` and `voice.js` next to `server.py`. With the default location the server finds the runtime automatically. For the board microphone install `alsa-utils` and check that the service account can access `plughw:CARD=sndi2s4,DEV=0`.

To use a desktop browser, forward the board’s loopback port. Keep this command running and open [the local chat](http://127.0.0.1:18080/). Replace `BOARD` with your SSH host.

```sh
ssh -N -L 127.0.0.1:18080:127.0.0.1:8080 orangepi@BOARD
```

Choose the browser microphone, the board microphone or an audio file. Click the microphone once per utterance. Disable auto-send to edit the transcript first. Capture ends after roughly a second of quiet or at 30 seconds. Audio stays in memory. The board runs the recognizer on A55 cores 3 and 4 and releases its worker after 60 idle seconds. A public or shared reverse proxy must not forward the loopback-only board microphone controls.

## RISC-V status

The browser detects silence for its own microphone. The board uses the ARM build of [voice_endpoint.c](../voice_endpoint.c) for its microphone, with a Python fallback. It measures signal level in 20 ms frames. Background noise can trigger it. There is no background listening or wake-word engine.

The freestanding detector can also be built for RV32E. The object contains one function with no device drivers or boot code. On the tested board, the vendor remoteproc and RPMsg drivers were disabled. Integrating with the E902 still requires compatible system firmware and an audio transport. The RV32E test ran in an emulator. The live E902 firmware was left untouched.

```sh
riscv64-unknown-elf-gcc -c -Os -march=rv32e -mabi=ilp32e -ffreestanding -fno-builtin voice_endpoint.c -o voice_endpoint.rv32e.o
riscv64-unknown-elf-size voice_endpoint.rv32e.o
```
