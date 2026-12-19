#!/usr/bin/env python3
"""Zero-dependency HTTP + SSE streaming server for lamq_opi on Orange Pi 4 Pro.

Serves:
  GET  /              -> Split-pane (left device/telemetry, right chat) + responsive
                         stacked (top device, bottom chat) browser UI
  GET  /api/device    -> Live A733 CPU freq/temp, RAM/Swap, Optane usage, engine config
  POST /api/config    -> Restart/update engine parameters (router_mode, draft_steps,
                         verify_top_k, cold_cache_mb, threads, max_tokens)
  GET  /v1/models     -> OpenAI-compatible model list
  POST /v1/chat/completions -> OpenAI-compatible streaming (SSE) & non-streaming chat
"""
import argparse
import codecs
import glob
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chat_opi import LightQwenTokenizer  # noqa: E402
from voice import VoiceInput

voice = VoiceInput()

# The API and web presets use the same profile definitions. The configured
# 65K context, model, storage paths and output limit are shared by both.
PROFILES = {
    "quality": dict(router_mode="fast", draft_steps=5, verify_top_k=8, verify_min_prob=0.0,
                    verify_min_k=4, verify_keep_cached=True, draft_slack=0.0),
    "turbo": dict(router_mode="fast", draft_steps=5, verify_top_k=8, verify_min_prob=0.14,
                  verify_min_k=3, verify_keep_cached=True, draft_slack=3.5),
}

REASONING_EFFORTS = ("off", "low", "high", "xhigh")
DEFAULT_EFFORT = "high"


def reasoning_effort(data):
    """Resolve the template's switches for this request, independently of speed presets."""
    enabled = data.get("enable_thinking")
    if enabled is not None and not isinstance(enabled, bool):
        raise ValueError("enable_thinking must be a boolean")
    effort = data.get("reasoning_effort")
    if effort is None:
        return "off" if enabled is False else DEFAULT_EFFORT
    if effort not in REASONING_EFFORTS:
        raise ValueError("reasoning_effort must be off, low, high or xhigh")
    if enabled is not None and enabled != (effort != "off"):
        raise ValueError("conflicting reasoning_effort and enable_thinking")
    return effort


class ReplyDecoder:
    """The prompt already contains <think>. Only tokenizer control IDs switch channels."""

    def __init__(self, rt, effort):
        self.rt = rt
        self.open_id = rt.tok.special["<think>"]
        self.close_id = rt.tok.special["</think>"]
        self.thinking = effort != "off"
        self.ids = []
        self.parts = {"reasoning_content": [], "content": []}
        self.counts = dict.fromkeys(self.parts, 0)
        self.decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self.reasoning_end = None

    def feed(self, tid):
        field = "reasoning_content" if self.thinking else "content"
        if tid is not None:
            self.ids.append(tid)
        if tid is None or tid == self.close_id or tid == self.open_id:
            piece = self.decoder.decode(b"", final=True)
            self.decoder.reset()
            if tid == self.close_id and self.thinking:
                self.reasoning_end = time.perf_counter()
                self.thinking = False
        else:
            self.counts[field] += 1
            piece = self.decoder.decode(self.rt.token_to_bytes(tid))
        if piece:
            self.parts[field].append(piece)
        return field, piece

    def message(self):
        msg = {"role": "assistant", "content": "".join(self.parts["content"])}
        if self.parts["reasoning_content"]:
            msg["reasoning_content"] = "".join(self.parts["reasoning_content"])
        return msg

def _norm_loop_text(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _alnum_count(s: str) -> int:
    return sum(1 for ch in s if ch.isalnum())


def _char_shingles(s: str, k: int = 4) -> frozenset:
    low = s.lower()
    if len(low) < k:
        return frozenset((low,))
    return frozenset(low[i:i + k] for i in range(len(low) - k + 1))


def _jaccard(a: frozenset, b: frozenset) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / (len(a) + len(b) - inter)


class ReasoningLoopDetector:
    """Detect repetitive loops inside <think> reasoning with minimal false positives."""

    def __init__(self, min_chars: int = 1200, sim_threshold: float = 0.83):
        self.min_chars = min_chars
        self.sim_threshold = sim_threshold
        self.total_chars = 0
        self.pending = ""
        self.canon_counts = {}
        self.canon_shingles = {}
        self.canon_order = []
        self.recent_lines = []
        self.consec_dup = 0
        self.tail = ""
        self.last_stutter_check = 0
        self.norm_hist = ""
        self.norm_pend = ""
        self.last_block_check = 0

    def _canonicalize_line(self, ln: str) -> str:
        if ln in self.canon_counts:
            return ln
        sh = _char_shingles(ln)
        for prev in reversed(self.canon_order[-48:]):
            if _jaccard(sh, self.canon_shingles[prev]) >= self.sim_threshold:
                return prev
        self.canon_shingles[ln] = sh
        self.canon_order.append(ln)
        if len(self.canon_order) > 256:
            old = self.canon_order.pop(0)
            self.canon_shingles.pop(old, None)
            self.canon_counts.pop(old, None)
        return ln

    def feed(self, piece: str):
        if not piece:
            return None
        self.total_chars += len(piece)
        self.tail = (self.tail + piece)[-1000:]

        # 1) Short exact substring stutter (catches tight token/phrase loops quickly).
        if self.total_chars >= 300 and self.total_chars - self.last_stutter_check >= 80:
            self.last_stutter_check = self.total_chars
            tail = self.tail[-800:]
            for w in (36, 64, 120):
                if len(tail) >= w * 4:
                    pat = tail[-w:]
                    if _alnum_count(pat) >= 16 and tail.count(pat) >= 4:
                        return f"stutter_{w}"

        # 2) Line-level repetition with 4-gram Jaccard fuzzy clustering
        #    (resilient to 1-token drift under relaxed turbo draft acceptance).
        self.pending += piece
        while "\n" in self.pending:
            raw, self.pending = self.pending.split("\n", 1)
            ln = _norm_loop_text(raw)
            if len(ln) < 28 or _alnum_count(ln) < 12:
                continue
            key = self._canonicalize_line(ln)
            c = self.canon_counts.get(key, 0) + 1
            self.canon_counts[key] = c
            self.recent_lines.append((key, c))
            if len(self.recent_lines) > 120:
                self.recent_lines.pop(0)
            if c >= 2:
                self.consec_dup += 1
            else:
                self.consec_dup = 0
            if self.total_chars < self.min_chars:
                continue
            if self.consec_dup >= 6:
                return f"consec_dup_{self.consec_dup}"
            if len(self.recent_lines) >= 20:
                win = self.recent_lines[-100:]
                dup_total = sum(1 for _, cnt in win if cnt >= 2)
                dup_lines = {l for l, cnt in win if cnt >= 2}
                max_cnt = max(cnt for _, cnt in win)
                if (max_cnt >= 3 and len(dup_lines) >= 3) or (dup_total >= 12 and len(dup_lines) >= 5):
                    return f"line_loop_m{max_cnt}_d{len(dup_lines)}_t{dup_total}"

        # 3) Phase-independent macro-block loop (catches no-newline prose loops).
        self.norm_pend += piece
        if len(self.norm_pend) >= 80:
            chunk = _norm_loop_text(self.norm_pend)
            self.norm_pend = ""
            if chunk:
                self.norm_hist = (self.norm_hist + " " + chunk)[-40000:]
        if self.total_chars >= self.min_chars and self.total_chars - self.last_block_check >= 100:
            self.last_block_check = self.total_chars
            if len(self.norm_hist) >= 540:
                pat = self.norm_hist[-180:]
                if _alnum_count(pat) >= 80 and self.norm_hist[:-180].count(pat) >= 2:
                    return "block_loop_3x"
        return None


def _extract_hw_stats(kv: dict) -> dict:
    hw = {key: int(kv.get(key, 0)) for key in (
        "gpu_calls", "npu_calls", "fc_fallback", "npu_z", "gpu_hint",
        "npu_shared", "lane_retry", "hint_reads", "hint_hits", "npu_trunk",
        "pack_hits", "pack_made", "pack_eligible", "wide_rounds", "peak_draft",
    )}
    hw.update({k: float(kv.get(k, 0)) for k in (
        "hint_ms", "shared_ms", "trunk_wait_ms", "draft_ms", "verify_ms",
        "moe_ms", "dense_ms", "head_ms", "expert_wait_ms",
    )})
    hw["gpu_calls"] += hw["gpu_hint"]
    hw["npu_calls"] += hw["npu_shared"] + hw["npu_trunk"]
    hw["fc_fallback"] += hw["lane_retry"]
    return hw


def _merge_hw_stats(a: dict, b: dict) -> dict:
    out = {}
    for k in b:
        if k == "peak_draft":
            out[k] = max(a.get(k, 0), b.get(k, 0))
        else:
            out[k] = a.get(k, 0) + b.get(k, 0)
    return out



def profile_name(cfg):
    for name, values in PROFILES.items():
        if all(cfg.get(k, 0) == v for k,v in values.items()):
            return name
    return "custom"

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>lamq-opi · Orange Pi 4 Pro 35B 控制台</title>
<style>
  :root {
    --bg: #0b0f17;
    --panel: #111827;
    --panel-2: #161f33;
    --border: #243049;
    --text: #e5e7eb;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --accent-2: #22c55e;
    --warn: #f59e0b;
    --danger: #ef4444;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang SC", "Microsoft YaHei", sans-serif;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0; height: 100%;
    background: var(--bg); color: var(--text); font-family: var(--sans);
  }
  /* Default: Left Device Panel + Right Chat Pane */
  .app {
    display: grid;
    grid-template-columns: 360px minmax(0, 1fr);
    height: 100vh;
    width: 100vw;
    overflow: hidden;
  }
  /* Stacked mode: Top Device Panel + Bottom Chat Pane */
  .app.stacked {
    grid-template-columns: minmax(0, 1fr);
    grid-template-rows: auto minmax(0, 1fr);
  }
  @media (max-width: 900px) {
    .app {
      grid-template-columns: minmax(0, 1fr);
      grid-template-rows: auto minmax(0, 1fr);
    }
  }

  .device-pane {
    background: var(--panel);
    border-right: 1px solid var(--border);
    padding: 14px;
    overflow-y: auto;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }
  .app.stacked .device-pane {
    border-right: none;
    border-bottom: 1px solid var(--border);
    max-height: 44vh;
  }
  @media (max-width: 900px) {
    .device-pane {
      border-right: none;
      border-bottom: 1px solid var(--border);
      max-height: 44vh;
    }
  }

  .pane-header {
    display: flex; align-items: center; justify-content: space-between; gap: 8px;
  }
  .brand { font-weight: 700; font-size: 15px; letter-spacing: 0.2px; }
  .badge {
    font-size: 11px; padding: 2px 8px; border-radius: 999px;
    background: rgba(56, 189, 248, 0.14); color: var(--accent); border: 1px solid rgba(56, 189, 248, 0.35);
    font-family: var(--mono);
  }
  .btn {
    background: var(--panel-2); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 6px 10px; font-size: 12px; cursor: pointer;
    transition: border-color 0.15s, background 0.15s;
  }
  .btn:hover { border-color: var(--accent); background: #1c2842; }
  .btn.primary {
    background: var(--accent); color: #06101c; border-color: var(--accent); font-weight: 600;
  }
  .btn.primary:hover { background: #5cc8fa; }
  .btn.danger { border-color: rgba(239, 68, 68, 0.5); color: #fca5a5; }

  .card {
    background: var(--panel-2); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px;
  }
  .card-title {
    font-size: 11px; text-transform: uppercase; letter-spacing: 0.6px; color: var(--muted);
    margin-bottom: 8px; display: flex; justify-content: space-between; align-items: center;
  }
  .kv-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
  .kv { background: rgba(11, 15, 23, 0.55); border: 1px solid rgba(36, 48, 73, 0.7); border-radius: 8px; padding: 7px 9px; }
  .kv .k { font-size: 11px; color: var(--muted); }
  .kv .v { font-family: var(--mono); font-size: 13px; font-weight: 600; margin-top: 2px; }
  .bar { height: 6px; background: #0b0f17; border-radius: 999px; overflow: hidden; margin-top: 5px; }
  .bar > i { display: block; height: 100%; background: linear-gradient(90deg, var(--accent), var(--accent-2)); width: 0%; transition: width 0.25s; }

  .ctrl-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
  .ctrl label { display: block; font-size: 11px; color: var(--muted); margin-bottom: 3px; }
  .ctrl select, .ctrl input {
    width: 100%; background: var(--bg); color: var(--text); border: 1px solid var(--border);
    border-radius: 7px; padding: 5px 7px; font-size: 12px; font-family: var(--mono);
  }
  .ctrl-actions { display: flex; gap: 8px; margin-top: 10px; align-items: center; flex-wrap: wrap; }
  .status-msg { font-size: 11px; color: var(--muted); font-family: var(--mono); }

  .log-box {
    font-family: var(--mono); font-size: 11px; line-height: 1.45; color: #cbd5e1;
    background: var(--bg); border: 1px solid var(--border); border-radius: 8px;
    padding: 8px; max-height: 160px; overflow-y: auto; white-space: pre-wrap; word-break: break-all;
  }

  /* Chat Pane */
  .chat-pane {
    display: flex; flex-direction: column; height: 100%; min-height: 0; background: var(--bg);
  }
  .chat-topbar {
    display: flex; align-items: center; justify-content: space-between; gap: 10px;
    padding: 10px 16px; border-bottom: 1px solid var(--border); background: var(--panel);
  }
  .metrics-strip {
    display: flex; gap: 14px; flex-wrap: wrap; font-family: var(--mono); font-size: 12px; color: var(--muted);
  }
  .metrics-strip b { color: var(--accent-2); font-weight: 600; }

  .messages {
    flex: 1; overflow-y: auto; padding: 18px; display: flex; flex-direction: column; gap: 14px;
  }
  .msg { max-width: 860px; width: 100%; padding: 12px 15px; border-radius: 12px; line-height: 1.65; font-size: 14px; white-space: pre-wrap; word-break: break-word; }
  .msg.user { align-self: flex-end; background: #1d3557; border: 1px solid #2b4c7e; }
  .msg.assistant { align-self: flex-start; background: var(--panel); border: 1px solid var(--border); }
  .msg.system { align-self: center; background: rgba(245, 158, 11, 0.1); border: 1px solid rgba(245, 158, 11, 0.35); color: #fcd34d; font-size: 12px; }
  .msg-meta { font-family: var(--mono); font-size: 11px; color: var(--muted); margin-top: 6px; }

  .composer {
    background: var(--panel); padding: 10px 16px 12px;
    display: flex; gap: 10px; align-items: flex-end;
  }
  .composer textarea {
    flex: 1; resize: none; min-height: 44px; max-height: 150px;
    background: var(--bg); color: var(--text); border: 1px solid var(--border);
    border-radius: 10px; padding: 10px 12px; font-size: 14px; font-family: var(--sans); line-height: 1.45;
  }
  .composer textarea:focus, .ctrl select:focus, .ctrl input:focus { outline: none; border-color: var(--accent); }
  .effort-bar {
    display: flex; align-items: center; gap: 12px; flex-wrap: wrap;
    padding: 10px 16px 0; border-top: 1px solid var(--border); background: var(--panel);
  }
  .effort-bar > span { color: var(--muted); font-size: 13px; }
  .efforts { display: flex; gap: 4px; padding: 3px; border-radius: 10px; background: var(--bg); }
  .efforts label { position: relative; cursor: pointer; }
  .efforts input { position: absolute; margin: 0; opacity: 0; inset: 0; width: 100%; height: 100%; cursor: pointer; }
  .efforts label span {
    display: block; padding: 6px 11px; border-radius: 7px; font-size: 13px; color: #b5c4da;
  }
  .efforts small { font-family: var(--mono); font-size: 11px; }
  .efforts input:checked + span { color: #a0e5ff; background: #123853; box-shadow: inset 0 0 0 1px #2878a3; }
  .efforts input:focus-visible + span { outline: 2px solid var(--accent); outline-offset: 1px; }
  .efforts input:disabled { cursor: default; }
  .efforts input:disabled:not(:checked) + span { opacity: .55; }
  .reasoning { margin-bottom: 8px; color: #bac8db; font-size: 13px; }
  .reasoning summary { color: #86d5fa; width: fit-content; cursor: pointer; font-weight: 600; }
  .reasoning summary:focus-visible { outline: 2px solid var(--accent); outline-offset: 3px; }
  .reasoning-body {
    margin-top: 8px; padding: 4px 0 4px 12px; border-left: 2px solid #375676;
    white-space: pre-wrap; overflow-wrap: anywhere; max-height: 32vh; overflow-y: auto; line-height: 1.7;
  }
  @media (max-width: 610px) {
    .app { height: 100dvh; }
    .app .device-pane { max-height: 24dvh; }
    .chat-topbar { flex-wrap: wrap; padding: 8px 12px; gap: 6px; }
    .metrics-strip { gap: 5px 10px; font-size: 11px; }
    .messages { padding: 12px; }
    .effort-bar { padding: 8px 12px 0; gap: 6px; }
    .effort-bar > span { position: absolute; overflow: hidden; width: 1px; height: 1px; }
    .efforts { flex: 1; }
    .efforts label { flex: 1; text-align: center; }
    .efforts label span { padding: 7px 2px; font-size: 12px; }
    .efforts small { display: block; }
    .composer textarea { min-width: 0; }
  }
  .voice-panel:not([hidden]) {
    display: flex; align-items: center; gap: 8px 14px; flex-wrap: wrap;
    background: var(--panel); padding: 9px 16px 0; color: #b9c9dd; font-size: 12px;
  }
  .voice-tools, .voice-auto, .voice-btn { display: flex; align-items: center; gap: 8px; }
  .voice-tools { flex-wrap: wrap; }
  .voice-tools [hidden] { display: none; }
  .voice-btn { font-weight: 600; border-color: #327765; color: #84efca; background: #123731; }
  .voice-btn.recording { border-color: #e57979; color: #ffd3d3; background: #552130; }
  .voice-tools select { padding: 6px; color: var(--text); background: var(--bg); border: 1px solid #42577a; border-radius: 7px; }
  .voice-auto { cursor: pointer; gap: 5px; min-height: 30px; }
  .voice-auto input { accent-color: var(--accent); margin: 0; }
  #voiceStatus { overflow-wrap: anywhere; }
  .voice-panel.active #voiceStatus { color: #8ddcfe; }
  @media (max-width: 610px) {
    .app .device-pane { max-height: 19dvh; }
    .voice-panel:not([hidden]) { padding: 6px 12px 0; gap: 4px; }
    .voice-tools { gap: 5px; }
    .voice-tools select { font-size: 12px; }
    #voiceStatus { font-size: 11px; }
  }
</style>
</head>
<body>
<div class="app" id="appRoot">
  <aside class="device-pane">
    <div class="pane-header">
      <div>
        <div class="brand">Orange Pi 4 Pro · 35B</div>
        <div class="status-msg" id="hostInfo">Allwinner A733 · 8C</div>
      </div>
      <button class="btn" id="layoutBtn" title="切换左右分栏 / 上下堆叠">布局: 左右</button>
    </div>

    <div class="card">
      <div class="card-title"><span>算力与温度</span><span id="tempBadge" class="badge">--°C</span></div>
      <div class="kv-grid">
        <div class="kv"><div class="k">A76 大核 (cpu6-7)</div><div class="v" id="a76Freq">-- MHz</div></div>
        <div class="kv"><div class="k">A55 小核 (cpu0-5)</div><div class="v" id="a55Freq">-- MHz</div></div>
        <div class="kv"><div class="k">CPUB / CPUL</div><div class="v" id="cpuTemps">-- / --°C</div></div>
        <div class="kv"><div class="k">DDR / NPU</div><div class="v" id="ddrNpuTemps">-- / --°C</div></div>
      </div>
    </div>

    <div class="card">
      <div class="card-title"><span>内存与傲腾存储</span><span id="swapInfo" class="status-msg">Swap --</span></div>
      <div class="kv">
        <div class="k">系统内存 (可用 / 总量)</div>
        <div class="v" id="memText">-- / -- GiB</div>
        <div class="bar"><i id="memBar"></i></div>
      </div>
      <div style="height:8px"></div>
      <div class="kv">
        <div class="k">傲腾 /mnt/optane (可用 / 总量)</div>
        <div class="v" id="optaneText">-- / -- GiB</div>
        <div class="bar"><i id="optaneBar"></i></div>
      </div>
    </div>

    <div class="card">
      <div class="card-title"><span>引擎参数与重载</span><span id="engState" class="badge">READY</span></div>
      <div class="ctrl-grid">
        <div class="ctrl">
          <label>Router 档位</label>
          <select id="cfgRouter">
            <option value="fast">fast</option>
            <option value="balanced">balanced</option>
            <option value="stock">stock</option>
          </select>
        </div>
        <div class="ctrl">
          <label>预测步数上限 (K)</label>
          <select id="cfgK">
            <option value="4">最多 4 步 · 自适应</option>
            <option value="5">最多 5 步 · 自适应</option>
            <option value="2">K=2 (B=3)</option>
            <option value="3">K=3 (B=4)</option>
            <option value="1">K=1 (B=2)</option>
            <option value="0">0 (单步无 MTP)</option>
          </select>
        </div>
        <div class="ctrl">
          <label>Verify Top-K</label>
          <select id="cfgTopK">
            <option value="8">最多 8 位专家</option>
            <option value="6">最多 6 位专家</option>
            <option value="5">最多 5 位专家</option>
          </select>
        </div>
        <div class="ctrl">
          <label>动态剪枝 Min-Prob</label>
          <select id="cfgMinProb">
            <option value="0">0.00 (关闭/无损)</option>
            <option value="0.09">0.09 (轻度动态)</option>
            <option value="0.11">0.11 (动态)</option>
            <option value="0.13">0.13</option>
            <option value="0.14">0.14 (加速档)</option>
            <option value="0.15">0.15 (更强剪枝)</option>
          </select>
        </div>
        <div class="ctrl">
          <label>保底专家 / 缓存保真</label>
          <select id="cfgKeepCached">
            <option value="1">保留热缓存</option>
            <option value="0">纯阈值裁剪</option>
          </select>
        </div>
        <div class="ctrl">
          <label>每个词至少启用的专家数</label>
          <input id="cfgMinK" type="number" value="4" min="2" max="8" step="1" />
        </div>
        <div class="ctrl">
          <label>预测容差（0 为严格匹配）</label>
          <input id="cfgSlack" type="number" value="0" min="0" max="10" step="0.5" />
        </div>
        <div class="ctrl">
          <label>2-Hit LRU (MB)</label>
          <input type="number" id="cfgLru" min="64" max="768" step="32" value="384" />
        </div>
        <div class="ctrl">
          <label for="cfgAccel">计算分工</label>
          <select id="cfgAccel" title="切换设备会重新加载引擎，下一条消息会重新处理历史对话">
            <option value="cpu">CPU</option>
            <option value="npu">CPU + NPU</option>
            <option value="fusion">三芯协同 · 预测层</option>
            <option value="pipeline">三芯协同 · 主模型</option>
          </select>
        </div>
        <div class="ctrl">
          <label>计算线程数</label>
          <select id="cfgThreads">
            <option value="7">7 (独占 cpu0 给 I/O⭐)</option>
            <option value="8">8 (2×A76 + 6×A55)</option>
          </select>
        </div>
        <div class="ctrl">
          <label>单次最大生成 Tokens</label>
          <input type="number" id="cfgMaxTok" min="16" max="65536" step="64" value="65536" />
        </div>
      </div>
      <div class="ctrl-actions">
        <button class="btn primary" id="applyCfgBtn">应用参数</button>
        <button class="btn" id="presetSpeed" title="自适应预测，保留至少 3 个专家，允许近似匹配">加速（近似）</button>
        <button class="btn" id="presetLossless" title="自适应预测，8 个专家，全词表严格匹配">全量（严格）</button>
        <button class="btn" id="presetDynTurbo" title="K=3, topk=8, min_prob=0.11, keep_cached=1, threads=7">动态极速</button>
        <button class="btn" id="presetTurbo" title="K=3, topk=6, min_prob=0, threads=7">Top-6极速</button>
      </div>
      <div style="margin-top:6px" class="status-msg" id="cfgStatus">常驻守护: 就绪</div>
    </div>

    <div class="card">
      <div class="card-title"><span>引擎诊断日志</span><button class="btn" id="clearLogBtn" style="padding:2px 7px;font-size:11px">清空</button></div>
      <div class="log-box" id="logBox">等待请求...</div>
    </div>
  </aside>

  <main class="chat-pane">
    <div class="chat-topbar">
      <div class="metrics-strip">
        <span title="含思考用时">正文首字 <b id="mTtft">-- ms</b></span>
        <span>KV复用: <b id="mReuse">--</b></span>
        <span>上下文: <b id="mCtx">0/65536</b></span>
        <span>KV池: <b id="mKvPool">--</b></span>
        <span title="从首段正文到结束，扣除思考、首段和结束符">输出速度 <b id="mDecode">-- tok/s</b></span>
        <span>接受率: <b id="mAccept">--%</b></span>
        <span>Peak RSS: <b id="mRss">-- MiB</b></span>
      </div>
      <div style="display:flex;gap:8px">
        <button class="btn danger" id="stopBtn" disabled>停止</button>
        <button class="btn" id="clearChatBtn">清空对话</button>
      </div>
    </div>

    <div class="messages" id="messages">
      <div class="msg system">已连接香橙派 4 Pro · Qwen4-35B-A3B 推理服务。加速档可能降低准确度，重要计算和代码可切换到全量档。</div>
    </div>

    <div class="effort-bar">
      <span id="effortLabel">思考强度</span>
      <div class="efforts" role="radiogroup" aria-labelledby="effortLabel">
        <label><input type="radio" name="effort" value="off"><span>关闭 <small>off</small></span></label>
        <label><input type="radio" name="effort" value="low"><span>轻度 <small>low</small></span></label>
        <label><input type="radio" name="effort" value="high" checked><span>深度 <small>high</small></span></label>
        <label><input type="radio" name="effort" value="xhigh"><span>极深 <small>xhigh</small></span></label>
      </div>
    </div>
    <div id="voicePanel" class="voice-panel" hidden>
      <div class="voice-tools">
        <button id="voiceBtn" class="btn voice-btn" type="button">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true">
            <rect x="9" y="2" width="6" height="12" rx="3"/><path d="M5 10a7 7 0 0 0 14 0M12 17v5M8 22h8"/>
          </svg><span id="voiceLabel">说话</span>
        </button>
        <select id="voiceSource" aria-label="语音来源">
          <option value="web">本机麦克风</option>
          <option value="board">板载麦克风</option>
          <option value="file">录音文件</option>
        </select>
        <label class="voice-auto"><input type="checkbox" id="voiceAuto" checked>说完发送</label>
        <button id="voiceCancel" type="button" class="btn danger" hidden>取消</button>
        <input id="voiceFile" type="file" accept="audio/*" capture hidden>
      </div>
      <span id="voiceStatus" role="status" aria-live="polite"></span>
    </div>
    <div class="composer">
      <textarea id="promptInput" rows="2" placeholder="输入问题（Enter 发送，Shift+Enter 换行）..."></textarea>
      <button class="btn primary" id="sendBtn" style="height:44px;padding:0 18px">发送</button>
    </div>
  </main>
</div>

<script>
const appRoot = document.getElementById("appRoot");
const layoutBtn = document.getElementById("layoutBtn");
let isStacked = false;
layoutBtn.onclick = () => {
  isStacked = !isStacked;
  appRoot.classList.toggle("stacked", isStacked);
  layoutBtn.textContent = isStacked ? "布局: 上下" : "布局: 左右";
};

const messagesEl = document.getElementById("messages");
const promptInput = document.getElementById("promptInput");
const efforts = document.querySelectorAll('input[name="effort"]');
const sendBtn = document.getElementById("sendBtn");
const stopBtn = document.getElementById("stopBtn");
const logBox = document.getElementById("logBox");

let history = [];
let abortCtrl = null;
let cfgInitialized = false;

function appendLog(txt) {
  if (!txt) return;
  logBox.textContent += (logBox.textContent === "等待请求..." ? "" : "\n") + txt;
  logBox.scrollTop = logBox.scrollHeight;
}
document.getElementById("clearLogBtn").onclick = () => { logBox.textContent = ""; };
document.getElementById("clearChatBtn").onclick = async () => {
  history = [];
  messagesEl.innerHTML = '<div class="msg system">已清空对话，保留专家缓存。</div>';
  try { await fetch("/api/reset", { method: "POST" }); } catch (_) {}
  pollDevice();
};

async function pollDevice() {
  try {
    const r = await fetch("/api/device", { cache: "no-store" });
    const d = await r.json();
    document.getElementById("hostInfo").textContent = `${d.hostname || "orangepi"} · A733`;
    document.getElementById("a76Freq").textContent = d.a76_mhz ? `${d.a76_mhz} MHz` : "--";
    document.getElementById("a55Freq").textContent = d.a55_mhz ? `${d.a55_mhz} MHz` : "--";
    const cpub = d.temps?.cpub ?? "--";
    const cpul = d.temps?.cpul ?? "--";
    const ddr  = d.temps?.ddr ?? "--";
    const npu  = d.temps?.npu ?? "--";
    document.getElementById("tempBadge").textContent = `${cpub}°C`;
    document.getElementById("cpuTemps").textContent = `${cpub} / ${cpul}°C`;
    document.getElementById("ddrNpuTemps").textContent = `${ddr} / ${npu}°C`;

    if (d.mem) {
      const pct = Math.min(100, Math.max(0, (1 - d.mem.avail_gib / Math.max(0.1, d.mem.total_gib)) * 100));
      document.getElementById("memText").textContent = `${d.mem.avail_gib.toFixed(2)} / ${d.mem.total_gib.toFixed(1)} GiB`;
      document.getElementById("memBar").style.width = pct.toFixed(1) + "%";
      document.getElementById("swapInfo").textContent = `Swap ${d.mem.swap_used_mib.toFixed(0)} MiB`;
    }
    if (d.optane) {
      const opct = Math.min(100, Math.max(0, (1 - d.optane.avail_gib / Math.max(0.1, d.optane.total_gib)) * 100));
      document.getElementById("optaneText").textContent = `${d.optane.avail_gib.toFixed(1)} / ${d.optane.total_gib.toFixed(0)} GiB`;
      document.getElementById("optaneBar").style.width = opct.toFixed(1) + "%";
    }
    if (d.engine) {
      const e = d.engine;
      document.getElementById("engState").textContent = d.busy ? "BUSY" : "DAEMON";
      const mpStr = (e.verify_min_prob && e.verify_min_prob > 0) ? ` mp=${Number(e.verify_min_prob).toFixed(2)}` : "";
      const maxSeq = e.max_seq ?? 65536;
      const kvTot = (e.kv_hits ?? 0) + (e.kv_misses ?? 0);
      const kvHitStr = kvTot > 0 ? `${((e.kv_hits / kvTot) * 100).toFixed(1)}%` : "100%";
      const kvMode = e.kv_swap ? "Optane" : "RAM";
      document.getElementById("mCtx").textContent = `${e.cached_tokens ?? 0}/${maxSeq}`;
      document.getElementById("mKvPool").textContent = `${e.kv_used ?? 0}/${e.kv_slots ?? 0} (${kvHitStr}·${kvMode})`;
      const pace = e.profile === "turbo" ? "加速 · 近似" : e.profile === "quality" ? "全量 · 严格" : e.draft_slack > 0 ? "自定义 · 近似" : "自定义";
      const active = ({pipeline:"CPU + GPU + NPU · 主模型",gpu:"CPU + GPU",fusion:"CPU + GPU + NPU · 预测层",npu:"CPU + NPU",cpu:"CPU"})[e.accelerator] || "CPU";
      const warning = e.accel_fallback ? " · 已回退" : "";
      document.getElementById("cfgStatus").textContent = `${active}${warning} · ${pace} · K=${e.draft_steps} topk=${e.verify_top_k}${mpStr} ${e.router_mode} LRU=${e.cold_cache_mb}M · KV=${e.cached_tokens ?? 0}/${maxSeq}`;
      if (!cfgInitialized) {
        document.getElementById("cfgAccel").value = e.requested_accelerator || e.accelerator || "cpu";
        for (const opt of document.getElementById("cfgAccel").options) opt.disabled = !!e.accel_options && !e.accel_options.includes(opt.value);
        document.getElementById("cfgMinK").value = e.verify_min_k;
        document.getElementById("cfgSlack").value = e.draft_slack;
        document.getElementById("cfgRouter").value = e.router_mode;
        document.getElementById("cfgK").value = String(e.draft_steps);
        document.getElementById("cfgTopK").value = String(e.verify_top_k);
        document.getElementById("cfgMinProb").value = (e.verify_min_prob && e.verify_min_prob > 0) ? String(Number(e.verify_min_prob)) : "0";
        document.getElementById("cfgKeepCached").value = String(e.verify_keep_cached ? 1 : 0);
        document.getElementById("cfgLru").value = String(e.cold_cache_mb);
        document.getElementById("cfgThreads").value = String(e.threads);
        document.getElementById("cfgMaxTok").value = String(e.max_tokens);
        cfgInitialized = true;
      }
    }
  } catch (_) {}
}
pollDevice();
setInterval(pollDevice, 2000);

async function applyConfig(payload) {
  document.getElementById("cfgStatus").textContent = "应用配置中...";
  const r = await fetch("/api/config", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const res = await r.json();
  if (res.ok) cfgInitialized = false;
  const mpTag = (res.ok && res.engine.verify_min_prob > 0) ? ` mp=${Number(res.engine.verify_min_prob).toFixed(2)}` : "";
  document.getElementById("cfgStatus").textContent = res.ok
    ? `已生效(${res.restarted ? "重启" : "热更新"}): K=${res.engine.draft_steps} topk=${res.engine.verify_top_k}${mpTag} ${res.engine.router_mode}`
    : `失败: ${res.error || "未知错误"}`;
  pollDevice();
}

document.getElementById("applyCfgBtn").onclick = () => applyConfig({
  accelerator: document.getElementById("cfgAccel").value,
  router_mode: document.getElementById("cfgRouter").value,
  draft_steps: parseInt(document.getElementById("cfgK").value, 10),
  verify_top_k: parseInt(document.getElementById("cfgTopK").value, 10),
  verify_min_prob: parseFloat(document.getElementById("cfgMinProb").value) || 0.0,
  verify_min_k: Number(document.getElementById("cfgMinK").value),
  draft_slack: Number(document.getElementById("cfgSlack").value),
  verify_keep_cached: parseInt(document.getElementById("cfgKeepCached").value, 10) !== 0,
  cold_cache_mb: parseInt(document.getElementById("cfgLru").value, 10),
  threads: parseInt(document.getElementById("cfgThreads").value, 10),
  max_tokens: parseInt(document.getElementById("cfgMaxTok").value, 10),
});
document.getElementById("presetSpeed").onclick = () => applyConfig({profile: "turbo"});
document.getElementById("presetLossless").onclick = () => applyConfig({profile: "quality"});
document.getElementById("presetDynTurbo").onclick = () => {
  document.getElementById("cfgRouter").value = "fast";
  document.getElementById("cfgMinK").value = "4";
  document.getElementById("cfgSlack").value = "0";
  document.getElementById("cfgK").value = "3";
  document.getElementById("cfgTopK").value = "8";
  document.getElementById("cfgMinProb").value = "0.11";
  document.getElementById("cfgKeepCached").value = "1";
  document.getElementById("cfgThreads").value = "7";
  document.getElementById("applyCfgBtn").click();
};
document.getElementById("presetTurbo").onclick = () => {
  document.getElementById("cfgRouter").value = "fast";
  document.getElementById("cfgMinK").value = "4";
  document.getElementById("cfgSlack").value = "0";
  document.getElementById("cfgK").value = "3";
  document.getElementById("cfgTopK").value = "6";
  document.getElementById("cfgMinProb").value = "0";
  document.getElementById("cfgKeepCached").value = "1";
  document.getElementById("cfgThreads").value = "7";
  document.getElementById("applyCfgBtn").click();
};

function addBubble(role, text) {
  const div = document.createElement("div");
  div.className = `msg ${role}`;
  div.textContent = text;
  messagesEl.appendChild(div);
  messagesEl.scrollTop = messagesEl.scrollHeight;
  return div;
}

async function sendChat() {
  const q = promptInput.value.trim();
  if (!q || sendBtn.disabled) return;
  promptInput.value = "";
  addBubble("user", q);
  const userMessage = { role: "user", content: q };

  const effort = document.querySelector('input[name="effort"]:checked').value;
  const botDiv = addBubble("assistant", "");
  const reasoning = document.createElement("details");
  reasoning.className = "reasoning";
  reasoning.hidden = true;
  const summary = document.createElement("summary");
  const trace = document.createElement("div");
  trace.className = "reasoning-body";
  const answer = document.createElement("div");
  answer.className = "answer";
  const metaEl = document.createElement("div");
  metaEl.className = "msg-meta";
  metaEl.textContent = "正在读取上下文…";
  reasoning.append(summary, trace);
  botDiv.append(reasoning, answer, metaEl);
  messagesEl.scrollTop = messagesEl.scrollHeight;

  sendBtn.disabled = true;
  document.getElementById("clearChatBtn").disabled = true;
  for (const radio of efforts) radio.disabled = true;
  stopBtn.disabled = false;
  abortCtrl = new AbortController();
  document.getElementById("mTtft").textContent = "-- ms";
  document.getElementById("mDecode").textContent = "-- tok/s";
  let fullText = "";
  let reasoningText = "";
  let receivedDone = false;
  let finalStats = null;
  try {
    const resp = await fetch("/v1/chat/completions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: abortCtrl.signal,
      body: JSON.stringify({
        model: "qwen4-35b-a3b-lamq",
        messages: [...history, userMessage],
        reasoning_effort: effort,
        stream: true,
        max_tokens: parseInt(document.getElementById("cfgMaxTok").value, 10) || 65536,
      }),
    });
    if (!resp.ok) {
      const problem = await resp.json().catch(() => ({}));
      throw new Error(problem.error?.message || problem.error || "HTTP " + resp.status);
    }
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      const parts = buf.split("\n\n");
      buf = parts.pop();
      for (const pkt of parts) {
        for (const line of pkt.split("\n")) {
          if (!line.startsWith("data: ")) continue;
          const payload = line.slice(6).trim();
          if (payload === "[DONE]") { receivedDone = true; continue; }
          const obj = JSON.parse(payload);
          if (obj.error) throw new Error(obj.error.message || obj.error);
          const delta = obj.choices?.[0]?.delta;
          if (delta?.reasoning_content || delta?.content) {
            const follow = messagesEl.scrollHeight - messagesEl.scrollTop - messagesEl.clientHeight < 64;
            if (delta.reasoning_content) {
              const followTrace = trace.scrollHeight - trace.scrollTop - trace.clientHeight < 40;
              reasoningText += delta.reasoning_content;
              reasoning.hidden = false;
              trace.append(delta.reasoning_content);
              summary.textContent = `思考中 · ${effort} · ${reasoningText.length} 字符`;
              if (followTrace && reasoning.open) trace.scrollTop = trace.scrollHeight;
            }
            if (delta.content) {
              if (!fullText) {
                if (reasoningText) summary.textContent = `思考过程 · ${effort}`;
                metaEl.textContent = "正在回答…";
              }
              fullText += delta.content;
              answer.append(delta.content);
            }
            if (follow) messagesEl.scrollTop = messagesEl.scrollHeight;
          }
          if (obj.lamq_stats) {
            const s = obj.lamq_stats;
            if (s.reused_tokens != null && s.delta_tokens != null) {
              document.getElementById("mReuse").textContent = `${s.reused_tokens} 复用 / +${s.delta_tokens}`;
            }
            if (s.decode_tok_s != null) {
              const follow = messagesEl.scrollHeight - messagesEl.scrollTop - messagesEl.clientHeight < 64;
              finalStats = s;
              const speed = s.visible_decode_tok_s == null
                ? (s.answer_tokens ? "短答未计速" : "未计速")
                : s.visible_decode_tok_s.toFixed(2) + " tok/s";
              const ttft = s.first_text_ms == null ? "--" : s.first_text_ms.toFixed(0);
              document.getElementById("mTtft").textContent = ttft + " ms";
              document.getElementById("mDecode").textContent = speed;
              if (reasoningText) {
                const label = s.reasoning_loop_broken ? "思考已熔断" : (s.reasoning_finished ? "思考过程" : "思考未完成");
                summary.textContent = `${label} · ${effort} · ${s.reasoning_tokens} token · ${(s.reasoning_ms / 1000).toFixed(1)} 秒`;
              }
              if (!fullText && !s.cancelled) {
                answer.textContent = s.reasoning_finished
                  ? "本轮未生成正文。"
                  : "思考尚未结束，未生成正文。可提高生成上限或调低思考强度。";
              }
              metaEl.textContent = `正文首字 ${ttft} ms · ${speed} · KV 复用 ${s.reused_tokens ?? 0} · 最长间隔 ${Math.round(s.max_text_gap_ms ?? 0)} ms · 接受率 ${s.accept_pct ?? "--"}%${s.draft_slack > 0 ? " · 近似 " + s.relaxed_tokens + " 个" : ""} · RSS ${s.peak_rss_mib ?? "--"} MiB`;
              if (s.gpu_calls || s.npu_calls) metaEl.textContent += ` · GPU ${s.gpu_calls} 次 · NPU ${s.npu_calls} 次`;
              if (s.fc_fallback) metaEl.textContent += ` · CPU 回退 ${s.fc_fallback} 次`;
              if (s.reasoning_loop_broken) metaEl.textContent += ` · 复读熔断(${s.loop_break_tokens ?? 0} tok)`;
              if (follow) messagesEl.scrollTop = messagesEl.scrollHeight;
            } else if (s.prefill_ms != null) {
              metaEl.textContent = effort === "off" ? "正在生成…" : "正在思考…";
            }
            if (s.accept_pct != null) document.getElementById("mAccept").textContent = `${s.accept_pct}%`;
            if (s.peak_rss_mib != null) document.getElementById("mRss").textContent = `${s.peak_rss_mib} MiB`;
            if (obj.choices?.[0]?.finish_reason === "length") metaEl.textContent += " · 达到长度上限";
            if (s.cancelled) metaEl.textContent += " · 已停止";
            if (s.log_line) appendLog(s.log_line);
          }
        }
      }
    }
    if (!receivedDone || !finalStats) throw new Error("连接提前结束，请重试");
    if (fullText && !finalStats.cancelled) {
      const assistantMessage = { role: "assistant", content: fullText };
      if (reasoningText) assistantMessage.reasoning_content = reasoningText;
      history.push(userMessage, assistantMessage);
    }
  } catch (err) {
    if (reasoningText && !fullText) summary.textContent = "思考已中断 · " + effort;
    if (err.name !== "AbortError") {
      metaEl.textContent = `错误: ${err.message}`;
    } else {
      metaEl.textContent = "已手动停止";
    }
  } finally {
    document.getElementById("clearChatBtn").disabled = false;
    for (const radio of efforts) radio.disabled = false;
    sendBtn.disabled = false;
    stopBtn.disabled = true;
    abortCtrl = null;
  }
}

sendBtn.onclick = sendChat;
stopBtn.onclick = () => {
  fetch("/api/stop", { method: "POST" }).catch(() => {});
  if (abortCtrl) abortCtrl.abort();
};
promptInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    sendChat();
  }
});
</script>
</body>
</html>
"""


with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "voice.js"), encoding="utf8") as _js:
    HTML_PAGE = HTML_PAGE.replace("</script>", "\n" + _js.read() + "\n</script>")


def read_device_telemetry(eng_cfg: dict, busy: bool) -> dict:
    info = {
        "hostname": os.uname().nodename if hasattr(os, "uname") else "orangepi",
        "busy": busy,
        "engine": eng_cfg,
        "a76_mhz": None,
        "a55_mhz": None,
        "temps": {},
        "mem": None,
        "optane": None,
    }
    try:
        with open("/sys/devices/system/cpu/cpu6/cpufreq/scaling_cur_freq") as f:
            info["a76_mhz"] = int(f.read().strip()) // 1000
    except Exception:
        pass
    try:
        with open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq") as f:
            info["a55_mhz"] = int(f.read().strip()) // 1000
    except Exception:
        pass

    temps = {}
    for tz in glob.glob("/sys/class/thermal/thermal_zone*"):
        try:
            tname = open(os.path.join(tz, "type")).read().strip().lower()
            raw = int(open(os.path.join(tz, "temp")).read().strip())
            c = round(raw / 1000.0, 1)
            if "cpub" in tname:
                temps["cpub"] = c
            elif "cpul" in tname:
                temps["cpul"] = c
            elif "ddr" in tname:
                temps["ddr"] = c
            elif "npu" in tname:
                temps["npu"] = c
        except Exception:
            pass
    info["temps"] = temps

    try:
        kv = {}
        with open("/proc/meminfo") as f:
            for line in f:
                parts = line.split(":")
                if len(parts) == 2:
                    kv[parts[0].strip()] = int(parts[1].strip().split()[0])
        tot_gib = kv.get("MemTotal", 0) / (1024 * 1024)
        avail_gib = kv.get("MemAvailable", 0) / (1024 * 1024)
        swap_tot = kv.get("SwapTotal", 0)
        swap_free = kv.get("SwapFree", 0)
        swap_used_mib = max(0.0, (swap_tot - swap_free) / 1024.0)
        info["mem"] = {
            "total_gib": round(tot_gib, 2),
            "avail_gib": round(avail_gib, 2),
            "swap_used_mib": round(swap_used_mib, 1),
        }
    except Exception:
        pass

    try:
        st = os.statvfs("/mnt/optane")
        tot_gib = (st.f_blocks * st.f_frsize) / (1024 ** 3)
        avail_gib = (st.f_bavail * st.f_frsize) / (1024 ** 3)
        info["optane"] = {"total_gib": round(tot_gib, 1), "avail_gib": round(avail_gib, 1)}
    except Exception:
        pass

    return info


def _parse_kv_line(line: str) -> dict:
    out = {}
    for tok in line.split()[1:]:
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = v
    return out


ACCEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "build", "accel")
LANES_DIR = os.path.join(os.path.dirname(ACCEL_DIR), "lanes")

def active_path(kv):
    mask = int(kv.get("plan", 0))
    mtp = int(kv.get("accel", 0))
    if mask & 1:
        return "pipeline" if mask & 2 or mtp & 2 else "gpu"
    return "fusion" if mtp == 3 else "npu" if mask & 2 or mtp & 2 else "cpu"

def acceleration_options():
    options = ["cpu"]
    if all(os.path.isfile(os.path.join(ACCEL_DIR, key)) for key in ("libmtp_fusion.so", "hidden2048.nb")) and os.access("/dev/vipcore", os.R_OK | os.W_OK):
        options.append("npu")
        if os.access("/dev/dri/renderD128", os.R_OK | os.W_OK):
            options.append("fusion")
            if all(os.path.isfile(os.path.join(LANES_DIR, f)) for f in ("lanes.so", "sharednets/manifest")):
                options.append("pipeline")
    return options

def startup_accel():
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "startup_accel.txt"), encoding="utf8") as f:
            name = f.read().strip()
        return name if name in ("cpu", "npu", "fusion", "pipeline") else "cpu"
    except OSError:
        return "cpu"

class LamqRuntime:
    def __init__(self, cfg: dict):
        self.cfg = dict(cfg)
        self.lock = threading.Lock()
        self.busy = False
        self.tok = LightQwenTokenizer(self.cfg["model_dir"])
        self.eos_id = self.tok.special.get("<|im_end|>", 248046)
        self.stop_ids = {self.eos_id, self.tok.special.get("<|endoftext|>", 248044)}
        self.proc = None
        self.cached_tokens = 0
        self.kv_stats = {"used": 0, "slots": 0, "hits": 0, "misses": 0, "written": 0, "swap": False}
        self.stderr_tail = []
        self.assistant_tok_cache = {}
        self._start_daemon()

    def _build_daemon_cmd(self) -> list:
        c = self.cfg
        cmd = [
            c["bin_path"],
            "--daemon",
            "--model", c["model_dir"],
            "--router-mode", c["router_mode"],
            "--threads", str(c["threads"]),
            "--max-seq", str(c.get("max_seq", 65536)),
            "--cold-cache-mb", str(c["cold_cache_mb"]),
            "--kv-cache-mb", str(c.get("kv_cache_mb", 96)),
            "--kv-swap-path", str(c.get("kv_swap_path", "/mnt/optane/lamq_kv_swap.bin")),
            "--ple-ram-mb", "16",
            "--sdot", "1",
            "--prefill-batch", str(c.get("prefill_batch", 16)),
            "--draft-slack", str(c.get("draft_slack", 0)),
            "--verify-top-k", str(c["verify_top_k"]),
            "--verify-min-prob", f"{float(c.get('verify_min_prob', 0.0)):.3f}",
            "--verify-min-k", str(int(c.get("verify_min_k", 4))),
            "--verify-keep-cached", "1" if c.get("verify_keep_cached", True) else "0",
            "--max-tokens", str(c["max_tokens"]),
        ]
        if c.get("mtp_dir"):
            cmd += ["--mtp-dir", c["mtp_dir"], "--draft-steps", str(c["draft_steps"]), "--mtp-max-bucket", "10"]
        return cmd

    def _stop_daemon(self):
        p = self.proc
        self.proc = None
        if p is None:
            return
        try:
            if p.poll() is None:
                p.stdin.write("QUIT\n")
                p.stdin.flush()
                p.wait(timeout=6)
        except Exception:
            try:
                p.kill()
                p.wait(timeout=2)
            except Exception:
                pass
        self.cached_tokens = 0

    def _start_daemon(self):
        self._stop_daemon()
        cmd = self._build_daemon_cmd()
        env = dict(os.environ)
        for key in ("LAMQ_MTP_PLUGIN","LAMQ_MTP_NET","LAMQ_GR","LAMQ_NR","LAMQ_Z_DIR","LAMQ_PLAN","LAMQ_PLAN_MASK","LAMQ_PLAN_AUDIT","LAMQ_WIDE","LAMQ_ELASTIC","LAMQ_DRAFT_BLOCKS","LAMQ_TRUNK","LAMQ_PACK_MB","LAMQ_HISTORY","LAMQ_SHARE_FROM","LAMQ_ASYNC_GATE","LAMQ_TRI","LAMQ_COVERAGE_OFFSET","LAMQ_VERIFY_MAX_BUCKET"):
            env.pop(key, None)
        quad = os.path.join(LANES_DIR, "quad")
        if os.path.isdir(quad):
            env["LAMQ_QUAD"] = quad
        target = self.cfg.get("accelerator", "cpu")
        available = acceleration_options()
        if target == "pipeline" and target in available:
            # The strict profile only uses the NPU in proposal generation.
            # Both modes use GPU forecasts exclusively for speculative reads.
            strict = not (self.cfg.get("draft_slack", 0) > 0)
            env.update(LAMQ_PLAN=LANES_DIR, LAMQ_PLAN_MASK="1" if strict else "3",
                       LAMQ_WIDE="1" if not strict else "0", LAMQ_PACK_MB="64",
                       LAMQ_DRAFT_BLOCKS="160" if strict else "184", LAMQ_ELASTIC="1",
                       LAMQ_HISTORY="7" if strict else "15", LAMQ_SHARE_FROM="16" if strict else "2",
                       LAMQ_COVERAGE_OFFSET="0" if strict else "-0.04",
                       LAMQ_VERIFY_MAX_BUCKET="-1" if strict else "10",
                       LAMQ_ASYNC_GATE="0" if strict else "1")
            env["MALLOC_MMAP_THRESHOLD_"] = "16777216"
            env["MALLOC_TRIM_THRESHOLD_"] = "-1"
            # Only the validated turbo pipeline defaults to unified dispatch.
            # Explicit service-level overrides remain available for A/B checks.
            if not strict:
                env.setdefault("LAMQ_UNIFIED", "1")
                if os.path.isdir(os.path.join(LANES_DIR, "i8")):
                    env["LAMQ_TRI"] = "1"
                # LAMQ_TRUNK disabled: A/B measured +20ms/rnd DDR regression & 7.6x more majflt
            target = "npu" if strict else "cpu"
        if target in ("npu", "fusion") and target in available and self.cfg.get("mtp_dir"):
            env.update(LAMQ_MTP_PLUGIN=os.path.join(ACCEL_DIR, "libmtp_fusion.so"),
                       LAMQ_MTP_NET=os.path.join(ACCEL_DIR, "hidden2048.nb"),
                       LAMQ_GR="128" if target == "fusion" else "0", LAMQ_NR="2048")
        p = subprocess.Popen(
            cmd, env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

        def drain_err(proc_ref):
            for l in proc_ref.stderr:
                s = l.rstrip("\r\n")
                self.stderr_tail.append(s)
                if len(self.stderr_tail) > 80:
                    self.stderr_tail = self.stderr_tail[-80:]

        threading.Thread(target=drain_err, args=(p,), daemon=True).start()
        ready = p.stdout.readline()
        if not ready or not ready.startswith("READY"):
            p.kill()
            raise RuntimeError(f"lamq_opi --daemon failed to start: {ready!r} stderr={self.stderr_tail[-5:]}")
        self.proc = p
        self.cached_tokens = 0
        rkv = _parse_kv_line(ready.strip())
        self.active_accel = active_path(rkv)
        self.last_hw = {"gpu_calls": 0, "npu_calls": 0, "fc_fallback": 0}
        self.kv_stats = {
            "used": 0,
            "slots": int(rkv.get("kv_slots", 0)),
            "hits": 0,
            "misses": 0,
            "written": 0,
            "swap": (rkv.get("kv_swap", "0") == "1"),
        }
        print(f"[lamq-web] Daemon up: {ready.strip()}", flush=True)

    def ensure_daemon(self):
        if self.proc is None or self.proc.poll() is not None:
            self._start_daemon()

    def get_public_cfg(self) -> dict:
        return {
            "router_mode": self.cfg["router_mode"],
            "profile": profile_name(self.cfg),
            "reasoning_effort": DEFAULT_EFFORT,
            "reasoning_efforts": REASONING_EFFORTS,
            "accelerator": self.active_accel,
            "requested_accelerator": self.cfg.get("accelerator", "cpu"),
            "accel_fallback": self.cfg.get("accelerator","cpu") != self.active_accel,
            "accel_options": acceleration_options(),
            "last_accel": dict(self.last_hw),
            "draft_slack": self.cfg.get("draft_slack", 0.0),
            "draft_steps": self.cfg["draft_steps"],
            "prefill_batch": self.cfg.get("prefill_batch", 16),
            "verify_top_k": self.cfg["verify_top_k"],
            "verify_min_prob": round(float(self.cfg.get("verify_min_prob", 0.0)), 3),
            "verify_min_k": int(self.cfg.get("verify_min_k", 4)),
            "verify_keep_cached": bool(self.cfg.get("verify_keep_cached", True)),
            "cold_cache_mb": self.cfg["cold_cache_mb"],
            "kv_cache_mb": self.cfg.get("kv_cache_mb", 96),
            "max_seq": self.cfg.get("max_seq", 65536),
            "threads": self.cfg["threads"],
            "max_tokens": self.cfg["max_tokens"],
            "mtp_enabled": bool(self.cfg.get("mtp_dir")),
            "cached_tokens": self.cached_tokens,
            "kv_used": self.kv_stats["used"],
            "kv_slots": self.kv_stats["slots"],
            "kv_hits": self.kv_stats["hits"],
            "kv_misses": self.kv_stats["misses"],
            "kv_written": self.kv_stats["written"],
            "kv_swap": self.kv_stats["swap"],
        }

    def cancel_current(self):
        p = self.proc
        if p is not None and p.poll() is None:
            try:
                os.kill(p.pid, signal.SIGUSR1)
            except Exception:
                pass

    def reset_context(self):
        with self.lock:
            self.ensure_daemon()
            self.proc.stdin.write("RESET\n")
            self.proc.stdin.flush()
            self.proc.stdout.readline()
            self.cached_tokens = 0
            self.kv_stats["used"] = 0
            self.assistant_tok_cache.clear()

    def update_cfg(self, patch: dict) -> tuple:
        with self.lock:
            need_restart = False
            if "accelerator" in patch and (self.cfg.get("accelerator") != patch["accelerator"] or self.active_accel != patch["accelerator"]):
                self.cfg["accelerator"] = patch["accelerator"]
                need_restart = True
            if "profile" in patch:
                patch = {**PROFILES[patch["profile"]], **patch}
            if "draft_slack" in patch:
                new_slack = max(0.0, min(10.0, float(patch["draft_slack"])))
                if self.cfg["accelerator"] == "pipeline" and (new_slack > 0) != (self.cfg.get("draft_slack",0) > 0):
                    need_restart = True
                self.cfg["draft_slack"] = new_slack
            if "router_mode" in patch and patch["router_mode"] in ("fast", "balanced", "stock"):
                self.cfg["router_mode"] = patch["router_mode"]
            if "draft_steps" in patch:
                self.cfg["draft_steps"] = max(0, min(5, int(patch["draft_steps"])))
            if "verify_top_k" in patch and int(patch["verify_top_k"]) in (5, 6, 8):
                self.cfg["verify_top_k"] = int(patch["verify_top_k"])
            if "verify_min_prob" in patch:
                v = float(patch["verify_min_prob"])
                self.cfg["verify_min_prob"] = max(0.0, min(0.15, v))
            if "verify_min_k" in patch:
                self.cfg["verify_min_k"] = max(2, min(8, int(patch["verify_min_k"])))
            if "verify_keep_cached" in patch:
                self.cfg["verify_keep_cached"] = bool(patch["verify_keep_cached"])
            if "cold_cache_mb" in patch:
                v = max(64, min(768, int(patch["cold_cache_mb"])))
                if v != self.cfg["cold_cache_mb"]:
                    self.cfg["cold_cache_mb"] = v
                    need_restart = True
            if "threads" in patch and int(patch["threads"]) in (4, 6, 7, 8):
                v = int(patch["threads"])
                if v != self.cfg["threads"]:
                    self.cfg["threads"] = v
                    need_restart = True
            if "max_tokens" in patch:
                self.cfg["max_tokens"] = max(1, min(65536, int(patch["max_tokens"])))

            if need_restart or self.proc is None or self.proc.poll() is not None:
                self._start_daemon()
                return self.get_public_cfg(), True

            cmd = (
                f"CONFIG router_mode={self.cfg['router_mode']} "
                f"draft_steps={self.cfg['draft_steps']} "
                f"draft_slack={self.cfg.get('draft_slack', 0.0)} "
                f"verify_top_k={self.cfg['verify_top_k']} "
                f"verify_min_prob={float(self.cfg.get('verify_min_prob', 0.0)):.3f} "
                f"verify_min_k={int(self.cfg.get('verify_min_k', 4))} "
                f"verify_keep_cached={1 if self.cfg.get('verify_keep_cached', True) else 0}\n"
            )
            self.proc.stdin.write(cmd)
            self.proc.stdin.flush()
            resp = self.proc.stdout.readline().strip()
            kv = _parse_kv_line(resp)
            if not resp.startswith("OK CONFIG"):
                raise RuntimeError("daemon rejected configuration")
            if "cached" in kv:
                self.cached_tokens = int(kv["cached"])
                if not self.cached_tokens:
                    self.kv_stats["used"] = 0
            return self.get_public_cfg(), False

    def token_to_bytes(self, tid: int) -> bytes:
        s = self.tok.decoder.get(tid, "")
        if s in self.tok.special:
            return s.encode("utf-8")
        return bytes(self.tok.u2b[c] for c in s if c in self.tok.u2b)

    def build_prompt_ids(self, messages: list, effort=DEFAULT_EFFORT) -> list:
        # Mirror the model's text-only chat_template.jinja. Encode message text
        # without special tokens so literal tags cannot change channels.
        tok = self.tok
        start = tok.special["<|im_start|>"]
        end = tok.special["<|im_end|>"]
        close = tok.special["</think>"]
        nl = tok.encode_text("\n")
        assistant = [start] + tok.encode_text("assistant\n") + [tok.special["<think>"]]
        ids = [start] + tok.encode_text(f"system\nReasoning effort is set to {effort}.") + [end] + nl

        def text(value):
            if value is None:
                return ""
            if isinstance(value, list):
                return "".join(x if isinstance(x, str) else (x.get("text") or "") for x in value)
            return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)

        for m in messages:
            role = m.get("role", "user")
            if role == "developer":
                role = "system"
            content = text(m.get("content"))
            if role == "assistant":
                ids.extend(assistant)
                reasoning = text(m.get("reasoning_content", m.get("reasoning")))
                cached = self.assistant_tok_cache.get((reasoning, content))
                if cached is not None:
                    ids.extend(cached)
                else:
                    ids.extend(tok.encode_text(reasoning.strip()))
                    ids.append(close)
                    ids.extend(tok.encode_text(content.strip()))
            else:
                ids.append(start)
                ids.extend(tok.encode_text(role + "\n" + content + ("\n" if role == "tool" else "")))
            ids.append(end)
            ids.extend(nl)
        ids.extend(assistant)
        if effort == "off":
            ids.append(close)
        return ids


def make_handler(rt: LamqRuntime):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            return

        def _send_json(self, code: int, obj: dict):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.end_headers()

        def do_GET(self):
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/api/voice":
                self._send_json(200, voice.status(self))
            elif path == "/api/device":
                self._send_json(200, read_device_telemetry(rt.get_public_cfg(), rt.busy))
            elif path == "/v1/models":
                self._send_json(200, {
                    "object": "list",
                    "data": [{"id": "qwen4-35b-a3b-lamq", "object": "model", "owned_by": "lamq-opi"}],
                })
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self):
            path = urlparse(self.path).path
            if path.startswith("/api/voice/"):
                voice.post(self, path, rt)
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                data = json.loads(raw.decode("utf-8"))
            except Exception as e:
                self._send_json(400, {"error": f"invalid json: {e}"})
                return

            if path == "/api/stop":
                rt.cancel_current()
                self._send_json(200, {"ok": True})
                return

            if path == "/api/reset":
                if rt.busy:
                    rt.cancel_current()
                rt.reset_context()
                self._send_json(200, {"ok": True, "engine": rt.get_public_cfg()})
                return

            if path == "/api/config":
                if "accelerator" in data and data["accelerator"] not in acceleration_options():
                    self._send_json(400, {"ok":False,"error":"计算设备未就绪"})
                    return
                if "profile" in data and data["profile"] not in ("quality", "turbo"):
                    self._send_json(400, {"ok": False, "error": "unknown speed profile"})
                    return
                pub, restarted = rt.update_cfg(data)
                self._send_json(200, {"ok": True, "restarted": restarted, "engine": pub})
                return

            if path != "/v1/chat/completions":
                self._send_json(404, {"error": "not found"})
                return

            if not rt.lock.acquire(blocking=False):
                self._send_json(429, {"error": "engine is currently busy with another request"})
                return

            rt.busy = True
            try:
                stream = bool(data.get("stream", True))
                if not isinstance(data.get("messages"),list) or not data["messages"]:
                    raise ValueError("messages must be a nonempty list")
                if not all(isinstance(m,dict) and isinstance(m.get("role"),str) for m in data["messages"]):
                    raise ValueError("invalid message")
                effort = reasoning_effort(data)
                max_tok = int(data.get("max_tokens", rt.cfg["max_tokens"]))
                max_tok = max(1, min(65536, max_tok))
                messages = list(data.get("messages", []))
                prompt_ids = rt.build_prompt_ids(messages, effort)
                max_seq = int(rt.cfg.get("max_seq", 65536))
                # Auto sliding-window trim if approaching max_seq (preserves system prompt if present)
                while len(prompt_ids) + max_tok + 16 >= max_seq and len(messages) > 1:
                    drop_idx = 1 if (messages[0].get("role") == "system" and len(messages) > 2) else 0
                    messages.pop(drop_idx)
                    prompt_ids = rt.build_prompt_ids(messages, effort)
                if len(prompt_ids)+16 >= max_seq:
                    raise ValueError("prompt exceeds context size")
                max_tok=min(max_tok, max_seq-len(prompt_ids)-16)
            except Exception as e:
                rt.busy=False
                rt.lock.release()
                self._send_json(400, {"error": str(e)})
                return
            req_id = f"chatcmpl-{int(time.time() * 1000)}"
            created = int(time.time())

            def write_sse(chunk_obj):
                out = f"data: {json.dumps(chunk_obj, ensure_ascii=False)}\n\n".encode("utf-8")
                self.wfile.write(out)
                self.wfile.flush()

            stream_started = False
            client_disconnected = False
            live_f = None
            try:
                rt.ensure_daemon()
                p = rt.proc
                request_start = time.perf_counter()
                first_reasoning_at = first_text_at = last_text_at = None
                first_chunk_tokens = 0
                max_gap = 0.0
                ids_csv = ",".join(map(str, prompt_ids))
                p.stdin.write(f"GEN {max_tok} {ids_csv}\n")
                p.stdin.flush()

                stats = {"reasoning_effort": effort, "profile": profile_name(rt.cfg), "draft_slack": rt.cfg.get("draft_slack", 0)}
                reply = ReplyDecoder(rt, effort)
                saw_eos = False
                loop_breaker_on = os.environ.get("LAMQ_LOOP_BREAKER", "1") != "0" and effort != "off"
                loop_detector = ReasoningLoopDetector() if loop_breaker_on else None
                loop_reason = None
                loop_broken = False
                cancel_sent = False
                pass1_kv = None
                pass1_hw = None
                injected_close_count = 0
                log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
                live_field = None
                try:
                    os.makedirs(log_dir, exist_ok=True)
                    live_f = open(os.path.join(log_dir, "live_stream.txt"), "w", encoding="utf-8", buffering=1)
                    last_u = next((m.get("content", "") for m in reversed(messages) if m.get("role") == "user"), "")
                    live_f.write(f"=== {time.strftime('%Y-%m-%d %H:%M:%S')} | {req_id} | profile={stats['profile']} effort={effort} max_tok={max_tok} prompt_tok={len(prompt_ids)} ===\n[USER] {last_u}\n")
                except Exception:
                    live_f = None

                def emit_token(tid):
                    nonlocal first_text_at, first_chunk_tokens, last_text_at, max_gap
                    nonlocal first_reasoning_at, client_disconnected, live_field
                    field, piece = reply.feed(tid)
                    if not piece:
                        return
                    now = time.perf_counter()
                    if field == "content":
                        if first_text_at is None:
                            first_text_at = now
                            first_chunk_tokens = reply.counts["content"]
                        if last_text_at is not None:
                            max_gap = max(max_gap, now - last_text_at)
                        last_text_at = now
                    elif first_reasoning_at is None:
                        first_reasoning_at = now
                    if live_f is not None:
                        try:
                            if field != live_field:
                                live_f.write(f"\n[{'THINK' if field == 'reasoning_content' else 'ANSWER'}]\n")
                                live_field = field
                            live_f.write(piece)
                        except Exception:
                            pass
                    if stream and not client_disconnected:
                        try:
                            write_sse({
                                "id": req_id, "object": "chat.completion.chunk", "created": created,
                                "model": "qwen4-35b-a3b-lamq",
                                "choices": [{"index": 0, "delta": {field: piece}, "finish_reason": None}],
                            })
                        except OSError:
                            client_disconnected = True
                            rt.cancel_current()

                if stream:
                    self.close_connection = True
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    stream_started = True
                    write_sse({
                        "id": req_id, "object": "chat.completion.chunk", "created": created,
                        "model": "qwen4-35b-a3b-lamq",
                        "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
                    })

                while True:
                    line = p.stdout.readline()
                    if not line:
                        # Daemon crashed unexpectedly; respawn on next request
                        rt.proc = None
                        rt.cached_tokens = 0
                        raise RuntimeError("inference daemon exited before DONE")
                    s = line.strip()
                    if s.startswith("ERR"):
                        raise RuntimeError(s)
                    if s.startswith("PREFILL "):
                        kv = _parse_kv_line(s)
                        if pass1_kv is not None:
                            stats["loop_bridge_prefill_ms"] = float(kv.get("ms", 0.0))
                            continue
                        stats["reused_tokens"] = int(kv.get("reused", 0))
                        stats["delta_tokens"] = int(kv.get("delta", 0))
                        stats["prefill_ms"] = float(kv.get("ms", 0.0))
                        stats["prefill_tok_s"] = float(kv.get("tok_s", 0.0))
                        stats["peak_rss_mib"] = float(kv.get("rss", 0.0))
                        if stream and not client_disconnected:
                            try:
                                write_sse({
                                    "id": req_id, "object": "chat.completion.chunk", "created": created,
                                    "model": "qwen4-35b-a3b-lamq",
                                    "choices": [{"index": 0, "delta": {}, "finish_reason": None}],
                                    "lamq_stats": dict(stats),
                                })
                            except Exception:
                                client_disconnected = True
                                rt.cancel_current()
                    elif s.startswith("TOK:"):
                        tid = int(s[4:])
                        if tid in rt.stop_ids:
                            saw_eos = True
                            continue
                        if saw_eos:
                            continue
                        prev_thinking = reply.thinking
                        prev_rc_len = len(reply.parts["reasoning_content"])
                        emit_token(tid)
                        if (loop_detector is not None and not cancel_sent
                                and prev_thinking and reply.thinking
                                and len(reply.parts["reasoning_content"]) > prev_rc_len):
                            hit = loop_detector.feed(reply.parts["reasoning_content"][-1])
                            if hit:
                                loop_reason = hit
                                cancel_sent = True
                                rt.cancel_current()
                    elif s.startswith("DONE "):
                        emit_token(None)
                        kv = _parse_kv_line(s)
                        cur_hw = _extract_hw_stats(kv)
                        if (pass1_kv is None and loop_reason is not None
                                and not saw_eos and not client_disconnected):
                            p1_tok_expected = int(kv.get("tokens", 0)) + 1
                            if p1_tok_expected != len(reply.ids):
                                raise RuntimeError("incomplete token stream")
                            close_ids = []
                            if reply.thinking:
                                bridge_text = "\n\nI have repeated myself enough. Let me stop thinking and output the final answer now.\n"
                                close_ids = rt.tok.encode_text(bridge_text) + [rt.tok.special["</think>"]]
                                for cid in close_ids:
                                    emit_token(cid)
                                emit_token(None)
                            rem_max_tok = min(max_tok - len(reply.ids), max_seq - len(prompt_ids) - len(reply.ids) - 16)
                            if rem_max_tok >= 32 and not client_disconnected:
                                pass1_kv = kv
                                pass1_hw = cur_hw
                                injected_close_count = len(close_ids)
                                loop_broken = True
                                loop_detector = None
                                p2_csv = ",".join(map(str, prompt_ids + reply.ids))
                                p.stdin.write(f"GEN {rem_max_tok} {p2_csv}\n")
                                p.stdin.flush()
                                continue
                        finished_at = time.perf_counter()
                        rt.active_accel = active_path(kv)
                        rt.last_hw = _merge_hw_stats(pass1_hw, cur_hw) if pass1_hw is not None else cur_hw
                        stats.update(rt.last_hw)
                        stats["accelerator"] = rt.active_accel
                        p2_dec = int(kv.get("tokens", 0))
                        p2_tps = float(kv.get("tok_s", 0.0))
                        p2_dr = int(kv.get("drafted", 0))
                        p2_acc = float(kv.get("accept", 0.0))
                        p2_cold = float(kv.get("cold_mb_tok", 0.0))
                        if pass1_kv is not None:
                            p1_dec = int(pass1_kv.get("tokens", 0))
                            p1_tps = float(pass1_kv.get("tok_s", 0.0))
                            p1_dr = int(pass1_kv.get("drafted", 0))
                            p1_acc = float(pass1_kv.get("accept", 0.0))
                            p1_cold = float(pass1_kv.get("cold_mb_tok", 0.0))
                            merged_dec = p1_dec + p2_dec
                            t1 = (p1_dec / p1_tps) if p1_dec > 0 and p1_tps > 0 else 0.0
                            t2 = (p2_dec / p2_tps) if p2_dec > 0 and p2_tps > 0 else 0.0
                            stats["decode_tokens"] = merged_dec
                            stats["decode_tok_s"] = round(merged_dec / (t1 + t2), 2) if (t1 + t2) > 0 else 0.0
                            stats["drafted_tokens"] = p1_dr + p2_dr
                            stats["accept_pct"] = round((p1_acc * p1_dr + p2_acc * p2_dr) / (p1_dr + p2_dr), 1) if (p1_dr + p2_dr) > 0 else 0.0
                            stats["relaxed_tokens"] = int(pass1_kv.get("relaxed", 0)) + int(kv.get("relaxed", 0))
                            stats["rounds"] = int(pass1_kv.get("rounds", 0)) + int(kv.get("rounds", 0))
                            stats["cold_mb_tok"] = round((p1_cold * p1_dec + p2_cold * p2_dec) / merged_dec, 1) if merged_dec > 0 else 0.0
                            stats["peak_rss_mib"] = max(float(pass1_kv.get("rss", 0.0)), float(kv.get("rss", 0.0)))
                            stats["prefill_ms"] = float(pass1_kv.get("prefill_ms", stats.get("prefill_ms", 0.0)))
                            stats["prefill_tok_s"] = float(pass1_kv.get("prefill_tok_s", stats.get("prefill_tok_s", 0.0)))
                            stats["reused_tokens"] = int(pass1_kv.get("reused", stats.get("reused_tokens", 0)))
                            stats["delta_tokens"] = int(pass1_kv.get("delta", stats.get("delta_tokens", 0)))
                            stats["reasoning_loop_broken"] = True
                            stats["loop_break_reason"] = loop_reason
                            stats["loop_break_tokens"] = p1_dec + 1
                            expected_total = (p1_dec + 1) + injected_close_count + (p2_dec + 1)
                        else:
                            stats["decode_tok_s"] = p2_tps
                            stats["accept_pct"] = p2_acc
                            stats["relaxed_tokens"] = int(kv.get("relaxed", 0))
                            stats["drafted_tokens"] = p2_dr
                            stats["decode_tokens"] = p2_dec
                            stats["rounds"] = int(kv.get("rounds", 0))
                            stats["cold_mb_tok"] = p2_cold
                            stats["peak_rss_mib"] = float(kv.get("rss", stats.get("peak_rss_mib", 0.0)))
                            stats["prefill_ms"] = float(kv.get("prefill_ms", stats.get("prefill_ms", 0.0)))
                            stats["prefill_tok_s"] = float(kv.get("prefill_tok_s", stats.get("prefill_tok_s", 0.0)))
                            stats["reused_tokens"] = int(kv.get("reused", stats.get("reused_tokens", 0)))
                            stats["delta_tokens"] = int(kv.get("delta", stats.get("delta_tokens", 0)))
                            expected_total = p2_dec + 1
                        stats["completion_tokens"] = len(reply.ids)
                        stats["reasoning_tokens"] = reply.counts["reasoning_content"]
                        stats["answer_tokens"] = reply.counts["content"]
                        stats["reasoning_finished"] = not reply.thinking
                        stats["first_reasoning_ms"] = (
                            round((first_reasoning_at - request_start) * 1000, 1)
                            if first_reasoning_at is not None else None
                        )
                        stats["reasoning_ms"] = (
                            round(((reply.reasoning_end or finished_at) - first_reasoning_at) * 1000, 1)
                            if first_reasoning_at is not None else 0.0
                        )
                        # Only final-answer text after the first decodable chunk
                        # contributes to the archived visible throughput metric.
                        visible = reply.counts["content"] - first_chunk_tokens if first_text_at is not None else 0
                        elapsed = finished_at - first_text_at if first_text_at is not None else 0.0
                        stats["visible_decode_tokens"] = visible
                        stats["visible_decode_ms"] = round(elapsed * 1000, 3)
                        # MTP can flush a whole short answer and EOS together.
                        # A sub-100 ms window mostly measures pipe/HTTP overhead.
                        stats["visible_decode_tok_s"] = (
                            round(visible / elapsed, 3) if visible >= 2 and elapsed >= 0.1 else None
                        )
                        stats["first_text_ms"] = round((first_text_at-request_start)*1000, 1) if first_text_at else None
                        stats["max_text_gap_ms"] = round(max_gap*1000, 1)
                        stats["generation_ms"] = round((finished_at-request_start)*1000, 1)
                        stats["eos"] = saw_eos
                        stats["cancelled"] = bool(int(kv.get("cancelled", 0)))
                        if expected_total != len(reply.ids) + int(saw_eos):
                            raise RuntimeError("incomplete token stream")
                        rt.cached_tokens = int(kv.get("cached", rt.cached_tokens))
                        stats["cached_tokens"] = rt.cached_tokens
                        rt.kv_stats["used"] = int(kv.get("kv_used", rt.kv_stats["used"]))
                        rt.kv_stats["slots"] = int(kv.get("kv_slots", rt.kv_stats["slots"]))
                        rt.kv_stats["hits"] = int(kv.get("kv_hits", rt.kv_stats["hits"]))
                        rt.kv_stats["misses"] = int(kv.get("kv_misses", rt.kv_stats["misses"]))
                        rt.kv_stats["written"] = int(kv.get("kv_written", rt.kv_stats["written"]))
                        stats["kv_used"] = rt.kv_stats["used"]
                        stats["kv_slots"] = rt.kv_stats["slots"]
                        stats["kv_hits"] = rt.kv_stats["hits"]
                        stats["kv_misses"] = rt.kv_stats["misses"]
                        stats["kv_written"] = rt.kv_stats["written"]
                        loop_tag = f" | loop_break={loop_reason}@{stats.get('loop_break_tokens', 0)}" if loop_broken else ""
                        stats["log_line"] = (
                            f"[DONE] {stats['decode_tokens']} tok ({stats['rounds']} rnd) | "
                            f"{stats['decode_tok_s']:.2f} tok/s | acc={stats['accept_pct']:.1f}% | "
                            f"effort={effort} thought={stats['reasoning_tokens']} answer={stats['answer_tokens']} | "
                            f"prefill={stats['prefill_ms']:.0f}ms (reuse={stats['reused_tokens']}+d={stats['delta_tokens']}) | "
                            f"KV={rt.kv_stats['used']}/{rt.kv_stats['slots']}p(m={rt.kv_stats['misses']},w={rt.kv_stats['written']}) | "
                            f"cold={stats['cold_mb_tok']:.1f}MB/tok | RSS={stats['peak_rss_mib']:.0f}MiB{loop_tag}"
                        )
                        break

                finish_reason = "stop" if saw_eos or stats["cancelled"] else "length"
                message = reply.message()
                try:
                    if live_f is not None:
                        live_f.write(f"\n\n{stats.get('log_line', '')}\n")
                        live_f.close()
                        live_f = None
                    last_u = next((m.get("content", "") for m in reversed(messages) if m.get("role") == "user"), "")
                    rec = {
                        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "req_id": req_id,
                        "finish_reason": finish_reason,
                        "profile": stats.get("profile"),
                        "effort": effort,
                        "max_tokens": max_tok,
                        "prompt_tokens": len(prompt_ids),
                        "user_prompt": last_u,
                        "reasoning_content": message.get("reasoning_content", ""),
                        "content": message.get("content", ""),
                        "stats": stats,
                        "accel": dict(rt.last_hw),
                    }
                    with open(os.path.join(log_dir, "chat_history.jsonl"), "a", encoding="utf-8") as hf:
                        hf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    if stats.get("log_line"):
                        print(f"[lamq-web] {stats['log_line']}", flush=True)
                except Exception:
                    pass
                if message["content"] and not reply.thinking and not stats["cancelled"]:
                    # Reproduce the exact assistant prefix, including the original
                    # boundary ID. Two identical answers may have different traces.
                    key = (message.get("reasoning_content", ""), message["content"])
                    prefix = [rt.tok.special["</think>"]] if effort == "off" else []
                    rt.assistant_tok_cache[key] = prefix + reply.ids
                    if len(rt.assistant_tok_cache) > 32:
                        rt.assistant_tok_cache.pop(next(iter(rt.assistant_tok_cache)))

                if stream:
                    if not client_disconnected:
                        write_sse({
                            "id": req_id, "object": "chat.completion.chunk", "created": created,
                            "model": "qwen4-35b-a3b-lamq",
                            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                            "lamq_stats": stats,
                        })
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                else:
                    self._send_json(200, {
                        "id": req_id, "object": "chat.completion", "created": created,
                        "model": "qwen4-35b-a3b-lamq",
                        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
                        "lamq_stats": stats,
                    })
            except Exception as e:
                # A broken pipe during the initial SSE headers otherwise leaves
                # unread token records for the next request.
                if rt.proc is not None:
                    rt.cancel_current()
                    rt._stop_daemon()
                if not stream_started:
                    self._send_json(500, {"error": str(e)})
                elif not client_disconnected:
                    try:
                        write_sse({"error": {"message": str(e), "type": "inference_error"}})
                    except OSError:
                        pass
            finally:
                if live_f is not None:
                    try:
                        live_f.close()
                    except Exception:
                        pass
                rt.busy = False
                rt.lock.release()

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--model", default=os.path.expanduser("~/qwen4-3.5gb"))
    ap.add_argument("--mtp-dir", default=os.path.expanduser("~/qwen4-mtp"))
    ap.add_argument("--router-mode", default="fast", choices=["fast", "balanced", "stock"])
    ap.add_argument("--draft-steps", type=int, default=2)
    ap.add_argument("--prefill-batch", type=int, choices=range(1, 17), default=16)
    ap.add_argument("--verify-top-k", type=int, default=8)
    ap.add_argument("--verify-min-prob", type=float, default=0.0)
    ap.add_argument("--verify-min-k", type=int, default=4)
    ap.add_argument("--verify-keep-cached", type=int, default=1)
    ap.add_argument("--max-seq", type=int, default=65536)
    ap.add_argument("--kv-cache-mb", type=int, default=96)
    ap.add_argument("--kv-swap-path", default="/mnt/optane/lamq_kv_swap.bin")
    ap.add_argument("--cold-cache-mb", type=int, default=384)
    ap.add_argument("--threads", type=int, default=7)
    ap.add_argument("--max-tokens", type=int, default=65536)
    ap.add_argument("--speed-profile", choices=("turbo", "quality", "custom"))
    args = ap.parse_args()
    if not args.speed_profile:
        try:
            with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "startup_profile.txt"), encoding="utf8") as f:
                args.speed_profile = f.read().strip()
        except FileNotFoundError:
            pass

    mtp_dir = args.mtp_dir if (args.mtp_dir and os.path.isdir(args.mtp_dir)) else ""
    rt = LamqRuntime({
        "bin_path": os.path.join(os.path.dirname(os.path.abspath(__file__)), "build", "lamq_opi"),
        "model_dir": args.model,
        "accelerator": startup_accel(),
        "mtp_dir": mtp_dir,
        "router_mode": args.router_mode,
        "draft_steps": args.draft_steps,
        "prefill_batch": args.prefill_batch,
        "verify_top_k": args.verify_top_k,
        "verify_min_prob": args.verify_min_prob,
        "verify_min_k": args.verify_min_k,
        "verify_keep_cached": (args.verify_keep_cached != 0),
        "max_seq": args.max_seq,
        "kv_cache_mb": args.kv_cache_mb,
        "kv_swap_path": args.kv_swap_path,
        "cold_cache_mb": args.cold_cache_mb,
        "threads": args.threads,
        "max_tokens": args.max_tokens,
        **(PROFILES.get(args.speed_profile, {}) if mtp_dir else {}),
    })

    httpd = ThreadingHTTPServer((args.host, args.port), make_handler(rt))

    def _graceful_exit(signum, _frame):
        print(f"[lamq-web] Received signal {signum}, shutting down daemon...", flush=True)
        try:
            rt._stop_daemon()
        except Exception:
            pass
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _graceful_exit)
    signal.signal(signal.SIGINT, _graceful_exit)

    print(
        f"[lamq-web] Listening on http://{args.host}:{args.port} | "
        f"max_seq={args.max_seq} kv_pool={args.kv_cache_mb}MB K={rt.cfg['draft_steps']} "
        f"topk={rt.cfg['verify_top_k']} mp={rt.cfg['verify_min_prob']:.2f} profile={profile_name(rt.cfg)} router={rt.cfg['router_mode']} LRU={args.cold_cache_mb}MB",
        flush=True,
    )
    try:
        httpd.serve_forever()
    finally:
        httpd.server_close()
        voice.asr.close()
        rt._stop_daemon()


if __name__ == "__main__":
    main()
