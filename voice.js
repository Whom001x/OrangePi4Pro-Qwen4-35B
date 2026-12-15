// A single click starts one utterance. Never request microphone access on page load.
(() => {
  const el = id => document.getElementById(id);
  const panel = el("voicePanel"), btn = el("voiceBtn"), label = el("voiceLabel");
  const source = el("voiceSource"), auto = el("voiceAuto"), file = el("voiceFile");
  const status = el("voiceStatus"), cancel = el("voiceCancel");
  const rate = 16000, limit = 30;
  let active = null;
  const canSpeak = window.isSecureContext && !!navigator.mediaDevices?.getUserMedia &&
                    !!window.AudioWorkletNode;

  function controls() {
    btn.disabled = active ? !active.finish : sendBtn.disabled;
    cancel.hidden = !active;
    source.disabled = !!active || sendBtn.disabled;
    panel.classList.toggle("active", !!active);
    btn.classList.toggle("recording", !!active?.recording);
    label.textContent = active ? (active.finish ? "说完了" : active.recording ? "录音中" : "处理中")
                              : source.value === "file" ? "选录音" : "说话";
  }
  function hint() {
    status.textContent = source.value === "board" ? "使用香橙派麦克风，停顿后结束"
      : source.value === "file" ? (canSpeak ? "支持 30 秒内的录音" : "可选录音，直接说话请用本机入口或 HTTPS")
      : "板上离线识别 · 最长 30 秒";
    controls();
  }
  async function post(action, signal, body) {
    const resp = await fetch("/api/voice/" + action, {
      method: "POST", signal, body, cache: "no-store",
      headers: {"Content-Type": "application/octet-stream", "X-Lamq-Voice": "1"}
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || "语音请求失败");
    return data;
  }

  // An AudioWorklet transfers mono samples in blocks. The main thread
  // detects speech in 20 ms windows and collects only this utterance.
  const worklet = `class Mono extends AudioWorkletProcessor {
    constructor() { super(); this.buf = new Float32Array(2048); this.used = 0; }
    process(inputs) {
      const a = inputs[0]?.[0];
      if (!a) return true;
      for (let i = 0; i < a.length; ++i) {
        this.buf[this.used++] = a[i];
        if (this.used === this.buf.length) {
          this.port.postMessage(this.buf);
          this.used = 0;
        }
      }
      return true;
    }
  }
  registerProcessor("lamq-mono", Mono);`;

  async function capture(job) {
    const ctx = new AudioContext();
    let mic, node, timer, url;
    const signal = job.ctrl.signal;
    const stop = () => {
      clearTimeout(timer);
      mic?.getTracks().forEach(t => t.stop());
      if (node) { node.port.onmessage = null; node.disconnect(); }
      if (url) URL.revokeObjectURL(url);
      if (ctx.state !== "closed") ctx.close().catch(() => {});
    };
    signal.addEventListener("abort", stop, {once: true});
    try {
      await ctx.resume();
      signal.throwIfAborted();
      mic = await navigator.mediaDevices.getUserMedia({
        audio: {channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true}
      });
      signal.throwIfAborted();
      url = URL.createObjectURL(new Blob([worklet], {type: "text/javascript"}));
      await ctx.audioWorklet.addModule(url);
      signal.throwIfAborted();
      node = new AudioWorkletNode(ctx, "lamq-mono", {numberOfOutputs: 1, outputChannelCount: [1]});
      const input = ctx.createMediaStreamSource(mic);
      input.connect(node);
      node.connect(ctx.destination); // output is silent
      const hz = ctx.sampleRate, frame = Math.round(hz * .02);
      const data = new Float32Array(hz * limit);
      let count = 0, offset = 0, voiced = 0, quiet = 0;
      job.recording = true;
      status.textContent = "正在聆听，停顿约 1 秒后结束";
      post("warm", signal).catch(() => {});
      return await new Promise((resolve, reject) => {
        job.finish = () => {
          if (voiced < 8) return reject(new Error("没有检测到说话声，请再试一次"));
          resolve({samples: data.subarray(0, count), hz});
        };
        controls();
        signal.addEventListener("abort", () => reject(signal.reason), {once: true});
        timer = setTimeout(job.finish, (limit + 1) * 1000);
        node.port.onmessage = e => {
          const a = e.data.subarray(0, data.length - count);
          data.set(a, count);
          count += a.length;
          while (offset + frame <= count) {
            let energy = 0;
            for (let j = offset; j < offset + frame; ++j) energy += data[j] * data[j];
            offset += frame;
            if (energy / frame > .000084) { ++voiced; quiet = 0; }
            else ++quiet;
            if (voiced >= 8 && quiet >= 55) return job.finish();
          }
          if (count >= data.length || (count >= 7 * hz && voiced < 8)) return job.finish();
        };
      });
    } finally {
      signal.removeEventListener("abort", stop);
      stop();
    }
  }
  async function readFile(f) {
    if (f.size > 12 * 1024 * 1024) throw new Error("请选择 12 MB 以内的录音");
    const ctx = new AudioContext();
    try {
      const b = await ctx.decodeAudioData(await f.arrayBuffer());
      if (b.duration > limit) throw new Error("请选择 30 秒内的录音");
      return {samples: b.getChannelData(0), hz: b.sampleRate};
    } finally {
      await ctx.close();
    }
  }
  async function pcm16({samples, hz}) {
    const n = Math.min(rate * limit, Math.round(samples.length * rate / hz));
    if (n < rate / 10) throw new Error("录音太短");
    const ctx = new OfflineAudioContext(1, n, rate);
    const src = ctx.createBufferSource();
    src.buffer = ctx.createBuffer(1, samples.length, hz);
    src.buffer.copyToChannel(samples, 0);
    src.connect(ctx.destination);
    src.start();
    const x = (await ctx.startRendering()).getChannelData(0);
    const dst = new DataView(new ArrayBuffer(n * 2));
    for (let i = 0; i < n; ++i) dst.setInt16(i * 2, Math.round(Math.min(1, Math.max(-1, x[i])) * 32767), true);
    return dst.buffer;
  }

  async function start(f) {
    if (active || sendBtn.disabled) return;
    const job = {ctrl: new AbortController(), mode: source.value};
    active = job;
    const signal = job.ctrl.signal;
    sendBtn.disabled = true;
    el("clearChatBtn").disabled = true;
    status.textContent = f ? "正在读取录音…" : "正在打开麦克风…";
    controls();
    let submit = false;
    try {
      let result;
      if (job.mode === "board") {
        job.recording = true;
        status.textContent = "板载麦克风正在聆听 · 停顿后识别";
        controls();
        result = await post("board", signal);
      } else {
        const audio = f ? await readFile(f) : await capture(job);
        signal.throwIfAborted();
        job.finish = null;
        job.recording = false;
        controls();
        status.textContent = "香橙派正在识别…";
        result = await post("pcm", signal, await pcm16(audio));
      }
      signal.throwIfAborted();
      const text = result.text.trim();
      if (!text) throw new Error("没听清，请重试");
      const draft = promptInput.value;
      submit = auto.checked && !draft.trim();
      promptInput.value = draft.trim() ? draft + " " + text : text;
      status.textContent = "录音 " + (result.audio_ms / 1000).toFixed(1) + " 秒 · 识别 " +
        (result.recognition_ms / 1000).toFixed(2) + " 秒" + (submit ? " · 已发送" : " · 可编辑");
    } catch (e) {
      if (active === job) status.textContent = signal.aborted ? "已取消"
        : e.name === "NotAllowedError" ? "未获麦克风权限，可改用录音文件"
        : e.name === "NotFoundError" ? "未找到麦克风" : e.message || "语音输入失败";
    } finally {
      if (active === job) {
        active = null;
        sendBtn.disabled = false;
        el("clearChatBtn").disabled = false;
        controls();
        if (submit) sendChat();
      }
    }
  }

  function abort() {
    if (!active) return;
    if (active.mode === "board") {
      fetch("/api/voice/cancel", {method:"POST", headers:{"X-Lamq-Voice":"1"}, keepalive:true}).catch(() => {});
    }
    active.ctrl.abort();
    active = null;
    status.textContent = "已取消";
    sendBtn.disabled = false;
    el("clearChatBtn").disabled = false;
    controls();
  }
  btn.onclick = () => {
    if (active) return active.finish?.();
    if (source.value === "file") { file.value = ""; file.click(); }
    else start();
  };
  file.onchange = () => { if (file.files.length) start(file.files[0]); };
  source.onchange = hint;
  cancel.onclick = abort;
  window.addEventListener("pagehide", abort);
  document.addEventListener("visibilitychange", () => {
    if (document.hidden && active?.recording) abort();
  });
  new MutationObserver(controls).observe(sendBtn, {attributes: true, attributeFilter: ["disabled"]});
  fetch("/api/voice", {cache: "no-store"}).then(r => r.json()).then(conf => {
    if (!conf.enabled) return;
    if (!canSpeak) source.querySelector('[value="web"]').remove();
    if (!conf.board) source.querySelector('[value="board"]').remove();
    panel.hidden = false;
    hint();
  }).catch(() => {});
})();
