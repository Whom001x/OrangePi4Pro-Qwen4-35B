"""Three-turn streaming check. Only Python's standard library is required."""
import argparse
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def turn(base, history, limit, number):
    body = json.dumps({
        "model": "qwen4-35b-a3b-lamq", "stream": True, "max_tokens": limit,
        # The archived throughput runs used the no-thinking template.
        "messages": history, "reasoning_effort": "off",
    }, ensure_ascii=False).encode("utf-8")
    req = Request(base + "/v1/chat/completions", body, {"Content-Type": "application/json"})
    texts, times, stats = [], [], {}
    finish, done = None, False
    start = time.perf_counter()
    with urlopen(req, timeout=240) as res:
        for line in res:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            obj = json.loads(data)
            if obj.get("error"):
                raise RuntimeError(str(obj["error"]))
            stats = obj.get("lamq_stats") or stats
            for choice in obj.get("choices", []):
                text = choice.get("delta", {}).get("content")
                if text:
                    texts.append(text)
                    times.append(time.perf_counter() - start)
                finish = choice.get("finish_reason") or finish
    elapsed = time.perf_counter() - start
    if stats.get("reasoning_effort", "off") != "off" or stats.get("reasoning_tokens", 0):
        raise RuntimeError("Reference workload requires reasoning_effort=off")
    if not done or not texts or "visible_decode_tokens" not in stats:
        raise RuntimeError("No complete LAMQ stream, text or visible token count")
    return {
        "turn": number, "answer": "".join(texts), "finish": finish,
        "visible_tokens": stats["visible_decode_tokens"], "decode_s": elapsed - times[0],
        "first_text_s": times[0], "gap_s": max((b-a for a, b in zip(times, times[1:])), default=0),
        **{k: stats.get(k) for k in ("profile", "accelerator", "reasoning_effort", "reused_tokens",
                                      "drafted_tokens", "rounds", "relaxed_tokens")},
    }


def summary(rows):
    count = sum(r["visible_tokens"] for r in rows)
    decode = sum(r["decode_s"] for r in rows)
    if not rows or decode <= 0:
        raise ValueError("Empty sample")
    return {"visible_tokens": count, "decode_s": round(decode, 4),
            "visible_tok_s": round(count / decode, 3),
            "natural_stops": sum(r["finish"] == "stop" for r in rows),
            "first_text_s": [round(r["first_text_s"], 2) for r in rows],
            "max_gap_s": round(max(r["gap_s"] for r in rows), 3)}


def main():
    prompts = read("prompts.json")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=sorted(prompts), nargs="?", default="brief")
    parser.add_argument("--base", default="http://127.0.0.1:8080")
    parser.add_argument("--reference", action="store_true", help="Recalculate saved results offline")
    args = parser.parse_args()
    if args.reference:
        for name, rows in read("reference.json").items():
            print(name, json.dumps(summary(rows), ensure_ascii=False))
        return
    base = args.base.rstrip("/")
    with urlopen(base + "/api/device", timeout=10) as f:
        state = json.load(f)
    if state["busy"]:
        raise SystemExit("Inference server is busy")
    engine = state["engine"]
    print(json.dumps({k: engine.get(k) for k in (
        "profile", "accelerator", "accel_fallback", "threads", "cold_cache_mb",
        "kv_cache_mb", "mtp_enabled", "cached_tokens")}), flush=True)
    history, rows = [], []
    case = prompts[args.case]
    for i, prompt in enumerate(case["messages"], 1):
        history.append({"role": "user", "content": prompt})
        row = turn(base, history, case["max_tokens"], i)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        history.append({"role": "assistant", "content": row["answer"]})
        rows.append(row)
    result = summary(rows)
    print(json.dumps(result, ensure_ascii=False))
    if result["natural_stops"] != len(rows):
        raise SystemExit("At least one reply did not finish naturally")


if __name__ == "__main__":
    main()
