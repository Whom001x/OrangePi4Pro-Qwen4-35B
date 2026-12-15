#!/usr/bin/env python3
"""Zero-PyTorch lightweight BPE chat wrapper for lamq_opi on Orange Pi 4 Pro."""
import json
import heapq
import unicodedata
import os
import re
import subprocess
import sys


def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


class LightQwenTokenizer:
    def __init__(self, model_dir):
        with open(os.path.join(model_dir, "vocab.json"), "r", encoding="utf-8") as f:
            self.encoder = json.load(f)
        self.decoder = {v: k for k, v in self.encoder.items()}
        self.b2u = bytes_to_unicode()
        self.u2b = {v: k for k, v in self.b2u.items()}
        self.bpe_ranks = {}
        with open(os.path.join(model_dir, "merges.txt"), "r", encoding="utf-8") as f:
            lines = [l.rstrip("\n") for l in f if l.strip() and not l.startswith("#version:")]
        for i, l in enumerate(lines):
            parts = l.split(" ")
            if len(parts) == 2:
                self.bpe_ranks[(parts[0], parts[1])] = i
        self.special = {}
        cfg_path = os.path.join(model_dir, "tokenizer_config.json")
        if os.path.exists(cfg_path):
            cfg = json.load(open(cfg_path, encoding="utf-8"))
            for tid, info in cfg.get("added_tokens_decoder", {}).items():
                self.special[info["content"]] = int(tid)
                self.decoder[int(tid)] = info["content"]
        # Same boundaries as the Qwen4 tokenizer.json Split expression.
        # Carry Unicode classes through a same-length shadow of the input.
        self.pat = re.compile(r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\nA-Za-z0-9]?[A-Za-z@]+|[0-9]| ?[^\sA-Za-z@0-9]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
        self.special_re = re.compile("(" + "|".join(re.escape(k) for k in sorted(self.special, key=len, reverse=True)) + ")") if self.special else None

    @staticmethod
    def _mark(c):
        if c.isascii() and (c.isalnum() or c=="'"):
            return c
        if c.isspace():
            return c
        return {"L": "A", "M": "@", "N": "0"}.get(unicodedata.category(c)[0], "!")

    def _bpe(self, token):
        # Each merge can change only the adjacent two pairs. Heap priority
        # is merge rank and left position, just like the reference encoder.
        n = len(token)
        if n <= 1: return token
        words = list(token)
        nxt = list(range(1,n+1))
        prev = list(range(-1,n-1))
        queue = []
        def offer(i):
            if i < 0 or nxt[i] >= n: return
            j = nxt[i]
            rank = self.bpe_ranks.get((words[i],words[j]))
            if rank is not None: heapq.heappush(queue,(rank,i,j))
        for i in range(n-1): offer(i)
        while queue:
            rank,i,j = heapq.heappop(queue)
            if not words[i] or nxt[i] != j or self.bpe_ranks.get((words[i],words[j]))!=rank:
                continue
            words[i] += words[j]
            words[j] = None
            nxt[i] = nxt[j]
            if nxt[i] < n: prev[nxt[i]] = i
            offer(prev[i])
            offer(i)
        return [w for w in words if w]

    def encode_text(self,text):
        ids = []
        shadow = "".join(map(self._mark,text))
        for m in self.pat.finditer(shadow):
            raw = text[m.start():m.end()]
            tok = "".join(self.b2u[b] for b in raw.encode("utf-8"))
            ids.extend(self.encoder[w] for w in self._bpe(tok))
        return ids

    def encode(self, text):
        if not self.special_re: return self.encode_text(text)
        ids = []
        for ch in self.special_re.split(text):
            if ch in self.special:
                ids.append(self.special[ch])
            elif ch:
                ids.extend(self.encode_text(ch))
        return ids

    def decode_token(self, tid):
        s = self.decoder.get(tid, "")
        if s in self.special:
            return s
        bs = bytes(self.u2b[c] for c in s if c in self.u2b)
        return bs.decode("utf-8", errors="replace")


def main():
    model_dir = os.path.expanduser("~/qwen4-3.5gb")
    prompt = "你好，请用一句话介绍自己。"
    router_mode = "stock"
    max_tokens = "32"
    extra = []
    args = sys.argv[1:]
    i = 0
    while i < len(args):
        if args[i] == "-p" and i + 1 < len(args):
            prompt = args[i + 1]; i += 2
        elif args[i] == "--model" and i + 1 < len(args):
            model_dir = args[i + 1]; i += 2
        elif args[i] == "--router-mode" and i + 1 < len(args):
            router_mode = args[i + 1]; i += 2
        elif args[i] == "--max-tokens" and i + 1 < len(args):
            max_tokens = args[i + 1]; i += 2
        else:
            extra.append(args[i]); i += 1

    tok = LightQwenTokenizer(model_dir)
    chat = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n"
    ids = tok.encode(chat)
    print(f"[chat_opi] Prompt ({len(ids)} tokens): {prompt}", file=sys.stderr)

    bin_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "build", "lamq_opi")
    cmd = [bin_path, "--model", model_dir, "--router-mode", router_mode,
           "--max-tokens", max_tokens, "--prompt-ids", ",".join(map(str, ids))] + extra
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True)
    for line in proc.stdout:
        line = line.strip()
        if line.startswith("TOK:"):
            tid = int(line[4:])
            sys.stdout.write(tok.decode_token(tid))
            sys.stdout.flush()
    code = proc.wait()
    print()
    if code:
        raise SystemExit(code)


if __name__ == "__main__":
    main()
