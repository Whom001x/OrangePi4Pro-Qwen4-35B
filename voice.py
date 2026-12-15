"""Optional local Mandarin dictation. Audio is held in memory only."""
import array
import ctypes
import json
import os
from pathlib import Path
import select
import shutil
import subprocess
import sys
import threading
import time
from urllib.parse import urlsplit

ROOT = Path(os.environ.get("LAMQ_VOICE_DIR", Path.home() / ".local/share/lamq-voice"))
MODEL = ROOT / "model"
NETS = {k: MODEL / f"{k}-epoch-99-avg-1.int8.onnx" for k in ("encoder", "decoder", "joiner")}
RATE = 16000
MAX_SECONDS = 30
MAX_BYTES = MAX_SECONDS * RATE * 2
IDLE_SECONDS = 60


class VoiceError(Exception):
    pass


def run_worker():
    # Keep the main model independent of the ASR runtime and free all of the
    # latter's native allocations after the last utterance.
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    small = os.sched_getaffinity(0) & {3, 4} if hasattr(os, "sched_getaffinity") else set()
    sys.path.insert(0, str(ROOT / "runtime"))
    import numpy as np
    import sherpa_onnx

    if small:
        os.sched_setaffinity(0, small)
    rec = sherpa_onnx.OnlineRecognizer.from_transducer(
        **{k: str(p) for k, p in NETS.items()}, tokens=str(MODEL / "tokens.txt"),
        num_threads=2, sample_rate=RATE, feature_dim=80, decoding_method="greedy_search")
    padding = np.zeros(RATE // 2, dtype=np.float32)
    pipe = sys.stdin.buffer
    while True:
        header = pipe.readline(16)
        if not header:
            return
        size = int(header)
        if size < 2 or size > MAX_BYTES or size % 2:
            return
        pcm = pipe.read(size)
        if len(pcm) != size:
            return
        start = time.monotonic()
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        stream = rec.create_stream()
        stream.accept_waveform(RATE, samples)
        stream.accept_waveform(RATE, padding)
        stream.input_finished()
        while rec.is_ready(stream):
            rec.decode_stream(stream)
        result = rec.get_result(stream).strip()
        print(json.dumps({"text": result, "audio_ms": round(size / 32),
                          "recognition_ms": round((time.monotonic() - start) * 1000)}), flush=True)
        del pcm, samples, stream, result


class Recognizer:
    def __init__(self):
        self.proc = None
        self.timer = None
        self.lock = threading.RLock()

    def _start(self):
        if self.proc is None or self.proc.poll() is not None:
            self._close()
            self.proc = subprocess.Popen(
                [sys.executable, "-B", str(Path(__file__).resolve()), "--worker"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=-1)
        if self.timer:
            self.timer.cancel()
            self.timer = None

    def _idle(self):
        def release():
            with self.lock:
                if self.timer is threading.current_thread():
                    self._close()
        self.timer = threading.Timer(IDLE_SECONDS, release)
        self.timer.daemon = True
        self.timer.start()

    def warm(self):
        with self.lock:
            self._start()
            self._idle()

    def _close(self):
        if self.timer:
            self.timer.cancel()
            self.timer = None
        p, self.proc = self.proc, None
        if p is not None:
            if p.poll() is None:
                p.kill()
            p.wait()
            p.stdin.close()
            p.stdout.close()

    def close(self):
        with self.lock:
            self._close()

    def recognize(self, pcm):
        if not 3200 <= len(pcm) <= MAX_BYTES or len(pcm) % 2:
            raise VoiceError("请提供 0.1 至 30 秒的单声道 16 kHz PCM16 音频")
        with self.lock:
            self._start()
            try:
                self.proc.stdin.write(f"{len(pcm)}\n".encode("ascii"))
                self.proc.stdin.write(pcm)
                self.proc.stdin.flush()
                out = self.proc.stdout
                if not select.select([out], [], [], 45)[0]:
                    raise VoiceError("语音识别超时，请重试")
                result = json.loads(out.readline(65536))
            except Exception:
                self._close()
                raise
            self._idle()
        if not result["text"]:
            raise VoiceError("没听清，请靠近麦克风再试一次")
        return result


def native_endpoint():
    # Optional board-local build of the same freestanding detector.
    try:
        fn = ctypes.CDLL(str(ROOT / "libendpoint.so")).lamq_endpoint
        fn.argtypes = [ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_short)]
        fn.restype = ctypes.c_int
        return fn
    except (OSError, AttributeError):
        return None


class Endpoint:
    """20 ms signed PCM16 frames, with a short lead-in retained by the caller."""
    def __init__(self):
        self.native = native_endpoint()
        self.state = (ctypes.c_uint * 3)()
        self.frames = self.speech = self.quiet = 0

    def accept(self, frame):
        if len(frame) != 640:
            raise VoiceError("音频帧长度异常")
        if self.native is not None and sys.byteorder == "little":
            code = self.native(self.state, (ctypes.c_short * 320).from_buffer_copy(frame))
            self.frames, self.speech, self.quiet = self.state
            if code == 2:
                raise VoiceError("没有检测到说话声，请检查麦克风")
            return bool(code)
        values = array.array("h", frame)
        if sys.byteorder != "little":
            values.byteswap()
        level = sum(map(abs, values))
        self.frames += 1
        if level >= 320 * 210:
            self.speech += 1
            self.quiet = 0
        else:
            self.quiet += 1
        if self.frames >= 350 and self.speech < 8:
            raise VoiceError("没有检测到说话声，请检查麦克风")
        return (self.speech >= 8 and self.quiet >= 55) or self.frames >= MAX_SECONDS * 50


def capture_board(cancel, disconnected):
    # Only a local, explicit browser action can enter this function. No file,
    # no background listening, and a hard recording limit in arecord itself.
    detector = Endpoint()
    args = ["arecord", "-q", "-D", "plughw:CARD=sndi2s4,DEV=0", "-t", "raw",
            "-f", "S16_LE", "-r", str(RATE), "-c", "1", "-d", str(MAX_SECONDS)]
    buf = bytearray()
    pending = bytearray()
    deadline = time.monotonic() + MAX_SECONDS + 2
    with subprocess.Popen(args, stdout=subprocess.PIPE, bufsize=0) as p:
        try:
            while time.monotonic() < deadline:
                if cancel.is_set() or disconnected():
                    raise VoiceError("录音已取消")
                if not select.select([p.stdout], [], [], 0.1)[0]:
                    continue
                part = os.read(p.stdout.fileno(), 4096)
                if not part:
                    raise VoiceError("无法读取板载麦克风，请检查声卡或是否被占用")
                pending.extend(part)
                while len(pending) >= 640:
                    frame = pending[:640]
                    del pending[:640]
                    buf.extend(frame)
                    if detector.accept(frame):
                        return bytes(buf)
            raise VoiceError("录音超时")
        finally:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    p.kill()


def is_local(handler):
    # Never give another LAN client access to the room microphone, even if
    # they supply a forged Host header. SSH local forwarding uses loopback.
    return (handler.client_address[0] in ("127.0.0.1", "::1") and
            urlsplit("//" + handler.headers.get("Host", "")).hostname in ("localhost", "127.0.0.1", "::1"))


def same_origin(handler):
    origin = handler.headers.get("Origin")
    host = handler.headers.get("Host", "")
    return (handler.headers.get("X-Lamq-Voice") == "1" and
            origin in ("http://" + host, "https://" + host))


class VoiceInput:
    def __init__(self):
        self.asr = Recognizer()
        self.gate = threading.Lock()
        self.cancel = threading.Event()

    def status(self, h):
        enabled = (MODEL / "tokens.txt").is_file() and all(p.is_file() for p in NETS.values())
        board = (enabled and is_local(h) and bool(shutil.which("arecord")) and
                 Path("/dev/snd/pcmC0D0c").exists())
        return {"enabled": enabled, "board": board, "max_seconds": MAX_SECONDS}

    def post(self, h, path, rt):
        h.close_connection = True
        if not same_origin(h):
            return h._send_json(403, {"error": "请从本机聊天页面操作"})
        status = self.status(h)
        if not status["enabled"]:
            return h._send_json(503, {"error": "离线语音模型尚未安装"})
        if path in ("/api/voice/board", "/api/voice/cancel"):
            if not status["board"]:
                return h._send_json(403, {"error": "板载麦克风仅在本机入口开放"})
            if path.endswith("/cancel"):
                self.cancel.set()
                return h._send_json(200, {"ok": True})
        elif path not in ("/api/voice/warm", "/api/voice/pcm"):
            return h._send_json(404, {"error": "Unknown voice action"})
        if rt.busy or not self.gate.acquire(blocking=False):
            return h._send_json(409, {"error": "设备正忙，请稍后再试"})
        try:
            if path.endswith("/warm"):
                self.asr.warm()
                return h._send_json(200, {"ok": True})
            if path.endswith("/board"):
                self.cancel.clear()
                self.asr.warm()
                def gone():
                    return bool(select.select([h.connection], [], [], 0)[0])
                pcm = capture_board(self.cancel, gone)
            else:
                length = h.headers.get("Content-Length", "")
                if not length.isdecimal() or len(length) > 7 or not 3200 <= int(length) <= MAX_BYTES:
                    return h._send_json(413, {"error": "音频应在 0.1 至 30 秒之间"})
                if h.headers.get_content_type() != "application/octet-stream" or int(length) % 2:
                    return h._send_json(400, {"error": "需要 16 kHz 单声道 PCM16"})
                h.connection.settimeout(12)
                pcm = h.rfile.read(int(length))
                if len(pcm) != int(length):
                    raise VoiceError("录音传输不完整")
            result = self.asr.recognize(pcm)
            return h._send_json(200, result)
        except VoiceError as exc:
            return h._send_json(422, {"error": str(exc)})
        except (ValueError, OSError, subprocess.SubprocessError):
            return h._send_json(503, {"error": "离线识别未就绪，请检查语音运行库"})
        finally:
            self.gate.release()


if __name__ == "__main__" and sys.argv[1:] == ["--worker"]:
    run_worker()
