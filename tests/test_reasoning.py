"""Exercise Qwen4 prompt and channel boundaries without model files or a daemon."""
import io
import json
import sys
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from server import LamqRuntime, ReasoningLoopDetector, ReplyDecoder, make_handler, reasoning_effort


class ByteTokenizer:
    special = {"<|im_start|>": 256, "<|im_end|>": 257, "<think>": 258, "</think>": 259}

    def encode_text(self, value):
        return list(value.encode("utf8"))


class ReasoningTests(unittest.TestCase):
    def setUp(self):
        self.rt = LamqRuntime.__new__(LamqRuntime)
        self.rt.tok = ByteTokenizer()
        self.rt.assistant_tok_cache = {}
        self.rt.token_to_bytes = lambda tid: bytes([tid])
        self.user = {"role": "user", "content": "2+2?"}

    def test_effort_defaults_and_validation(self):
        self.assertEqual(reasoning_effort({}), "high")
        self.assertEqual(reasoning_effort({"enable_thinking": False}), "off")
        self.assertEqual(reasoning_effort({"enable_thinking": True}), "high")
        for invalid in ({"reasoning_effort": "medium"}, {"reasoning_effort": 5},
                        {"enable_thinking": "false"},
                        {"enable_thinking": False, "reasoning_effort": "high"},
                        {"enable_thinking": True, "reasoning_effort": "off"}):
            with self.assertRaises(ValueError):
                reasoning_effort(invalid)

    def test_native_generation_prefix_for_every_effort(self):
        for level in ("off", "low", "high", "xhigh"):
            effort = reasoning_effort({"reasoning_effort": level})
            ids = self.rt.build_prompt_ids([self.user], effort)
            expected = (
                [256] + list(f"system\nReasoning effort is set to {level}.".encode())
                + [257, 10, 256] + list(b"user\n2+2?") + [257, 10, 256]
                + list(b"assistant\n") + [258] + ([259] if level == "off" else [])
            )
            self.assertEqual(ids, expected)
        self.assertEqual(self.rt.build_prompt_ids([self.user])[-1], 258)

    def test_literal_tags_are_text(self):
        ids = self.rt.build_prompt_ids([{"role": "user", "content": "<think></think>"}])
        self.assertEqual(ids.count(258), 1)
        self.assertNotIn(259, ids)

    def test_utf8_stream_and_message_agree(self):
        decoder = ReplyDecoder(self.rt, "high")
        thought, answer = "测试片段", "答案"
        tokens = list(thought.encode()) + [259] + list(answer.encode())
        pieces = [decoder.feed(tid) for tid in tokens + [None]]
        for field, value in (("reasoning_content", thought), ("content", answer)):
            self.assertEqual("".join(v for k, v in pieces if k == field), value)
            self.assertEqual(decoder.message()[field], value)
            self.assertEqual(decoder.counts[field], len(value.encode()))
        self.assertFalse(decoder.thinking)
        self.assertEqual(decoder.ids, tokens)

    def test_short_output_never_promotes_thought_to_answer(self):
        reply = ReplyDecoder(self.rt, "xhigh")
        reply.feed(65)
        reply.feed(None)
        self.assertTrue(reply.thinking)
        self.assertEqual(reply.message(), {"role": "assistant", "content": "", "reasoning_content": "A"})

    def test_off_is_direct_and_empty_reasoning_is_allowed(self):
        for effort in ("off", "low"):
            reply = ReplyDecoder(self.rt, effort)
            if effort != "off":
                reply.feed(259)
            reply.feed(66)
            self.assertEqual(reply.message(), {"role": "assistant", "content": "B"})

    def test_history_cache_is_scoped_to_both_parts(self):
        self.rt.assistant_tok_cache[("a", "4")] = [301, 259, 302]
        for reasoning, expected in (("a", [301, 259, 302]), ("b", [98, 259, 52]), ("", [259, 52])):
            previous = {"role": "assistant", "content": "4", "reasoning_content": reasoning}
            ids = self.rt.build_prompt_ids([self.user, previous, self.user], "low")
            start = ids.index(258) + 1
            self.assertEqual(ids[start:ids.index(257, start)], expected)
            self.assertEqual(ids[-1], 258)


class LoopBreakerTests(unittest.TestCase):
    def test_normal_reasoning_and_separators_never_trigger(self):
        det = ReasoningLoopDetector()
        normal = (
            "The user wants a concise Python LRU cache without OrderedDict.\n"
            "I will use a dict mapping keys to doubly-linked list nodes.\n"
            + ("=" * 40 + "\n") * 10
            + ("-" * 40 + "\n") * 10
            + "Left wheel: circle centered at (150,400), radius 60.\n"
            + "Right wheel: circle centered at (450,400), radius 60.\n"
            + "Top tube: from (150,300) to (470,300).\n"
            + "Down tube: from (470,300) to (250,430).\n"
            + "Let me double-check get() and put() edge cases when capacity is 1.\n"
            + "Everything looks solid; let me write the final implementation.\n"
        )
        for i in range(0, len(normal), 12):
            self.assertIsNone(det.feed(normal[i:i + 12]))

    def test_short_stutter_loop_triggers(self):
        det = ReasoningLoopDetector()
        loop = "Checking the pelican bicycle frame coordinates again. " * 12
        hit = None
        for i in range(0, len(loop), 8):
            hit = det.feed(loop[i:i + 8])
            if hit:
                break
        self.assertIsNotNone(hit)
        self.assertTrue(hit.startswith("stutter_"))

    def test_fuzzy_turbo_jittered_lines_trigger(self):
        det = ReasoningLoopDetector()
        lines = [
            "Planning the pelican riding a bicycle SVG drawing carefully before coding it.",
            "I will place the rear wheel, front wheel, frame tubes, crank, and bird cleanly.",
            "Checking the pelican bicycle frame coordinates from (150,300) to (250,430).",
            "Checking the pelisan bicycle frame coordinates from (150,300) to (250,431).",
            "Checking the pelican bicycle frame coordinates (150,300) to (250,432).",
            "Checking the pelican bicycle frame coordinates from (15,300) to (250,433).",
            "Checking the pelican bicycle frame coordinates from (150,30) to (250,434).",
            "Checking the pelvic bicycle frame coordinates from (150,300) to (250,435).",
            "Checking the pelican bicycle frame coordinates from (150,300) to 250,436.",
        ] * 4
        text = "\n".join(lines) + "\n"
        hit = None
        for line in lines:
            hit = det.feed(line + "\n")
            if hit:
                break
        self.assertIsNotNone(hit)
        self.assertTrue(hit.startswith(("consec_dup_", "line_loop_")), f"unexpected trigger: {hit}")

    def test_no_newline_macro_block_loop_triggers(self):
        det = ReasoningLoopDetector()
        para = (
            "First let me reconsider the pelican posture and neck curve relative to the "
            "handlebars while ensuring the beak pouch fits above the front tire clearance "
            "and the tail feathers balance over the rear rack cleanly without overlap. "
        )
        text = para * 4
        hit = None
        for i in range(0, len(text), 16):
            hit = det.feed(text[i:i + 16])
            if hit:
                break
        self.assertIsNotNone(hit)

    def test_two_pass_handler_closes_think_and_streams_answer(self):
        loop_chunk = "Checking the pelican bicycle frame coordinates again. " * 10
        answer_text = "<svg></svg>"
        close_id = 259
        eos_id = 257

        class FakeProc:
            def __init__(self, rt):
                self.rt = rt
                self.gen_calls = []
                self.out_lines = []
                self.cancelled = False
                self.stdin = self
                self.stdout = self

            def poll(self):
                return None

            def write(self, data):
                if data.startswith("GEN "):
                    _, max_t, csv_ids = data.strip().split(" ", 2)
                    ids = [int(x) for x in csv_ids.split(",")]
                    self.gen_calls.append((int(max_t), ids))
                    if len(self.gen_calls) == 1:
                        emitted = list(loop_chunk.encode("utf8"))
                        self.out_lines = ["PREFILL reused=0 delta=10 ms=5.0 tok_s=2000.0 rss=100.0\n"]
                        self.out_lines += [f"TOK:{t}\n" for t in emitted]
                        self.out_lines.append(
                            f"DONE tokens={len(emitted)-1} rounds=5 tok_s=7.0 accept=95.0 relaxed=0 drafted=20 "
                            f"prefill_ms=5.0 prefill_tok_s=2000.0 reused=0 delta=10 cold_mb_tok=20.0 rss=100.0 "
                            f"cached={len(ids)+len(emitted)-1} cancelled=1 kv_used=10 kv_slots=24576 kv_hits=1 "
                            f"kv_misses=0 kv_written=0 gpu_calls=5 npu_calls=5\n"
                        )
                    else:
                        emitted = list(answer_text.encode("utf8")) + [eos_id]
                        self.out_lines = [f"PREFILL reused={len(ids)-5} delta=5 ms=1.0 tok_s=5000.0 rss=100.0\n"]
                        self.out_lines += [f"TOK:{t}\n" for t in emitted]
                        self.out_lines.append(
                            f"DONE tokens={len(emitted)-1} rounds=2 tok_s=6.5 accept=90.0 relaxed=0 drafted=10 "
                            f"prefill_ms=1.0 prefill_tok_s=5000.0 reused={len(ids)-5} delta=5 cold_mb_tok=18.0 rss=102.0 "
                            f"cached={len(ids)+len(emitted)-2} cancelled=0 kv_used=12 kv_slots=24576 kv_hits=2 "
                            f"kv_misses=0 kv_written=0 gpu_calls=2 npu_calls=2\n"
                        )
                return len(data)

            def flush(self):
                pass

            def readline(self):
                return self.out_lines.pop(0) if self.out_lines else ""

        rt = LamqRuntime.__new__(LamqRuntime)
        rt.tok = ByteTokenizer()
        rt.stop_ids = {eos_id}
        rt.assistant_tok_cache = {}
        rt.token_to_bytes = lambda tid: bytes([tid])
        rt.lock = threading.Lock()
        rt.busy = False
        rt.cfg = {"router_mode": "fast", "draft_steps": 5, "verify_top_k": 8, "verify_min_prob": 0.14,
                  "verify_min_k": 3, "verify_keep_cached": True, "draft_slack": 3.5, "max_seq": 4096, "max_tokens": 2048}
        rt.cached_tokens = 0
        rt.kv_stats = {"used": 0, "slots": 24576, "hits": 0, "misses": 0, "written": 0, "swap": True}
        rt.active_accel = "pipeline"
        rt.last_hw = {}
        rt.proc = FakeProc(rt)
        rt.ensure_daemon = lambda: None
        rt.cancel_current = lambda: setattr(rt.proc, "cancelled", True)

        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(rt))
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            body = json.dumps({
                "model": "qwen4-35b-a3b-lamq",
                "messages": [{"role": "user", "content": "draw pelican"}],
                "reasoning_effort": "high",
                "max_tokens": 2048,
                "stream": False,
            }).encode("utf8")
            req = Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
            with urlopen(req, timeout=5) as resp:
                result = json.loads(resp.read().decode("utf8"))
        finally:
            server.shutdown()
            server.server_close()

        self.assertTrue(rt.proc.cancelled)
        self.assertEqual(len(rt.proc.gen_calls), 2)
        p1_ids = rt.proc.gen_calls[0][1]
        p2_ids = rt.proc.gen_calls[1][1]
        # Pass 2 preserves exact Pass 1 prompt prefix and ends with injected </think>.
        self.assertEqual(p2_ids[:len(p1_ids)], p1_ids)
        self.assertEqual(p2_ids[-1], close_id)
        self.assertEqual(result["choices"][0]["finish_reason"], "stop")
        self.assertEqual(result["choices"][0]["message"]["content"], answer_text)
        st = result["lamq_stats"]
        self.assertTrue(st["reasoning_loop_broken"])
        self.assertTrue(st["reasoning_finished"])
        self.assertFalse(st["cancelled"])
        self.assertEqual(st["gpu_calls"], 7)
        self.assertEqual(st["npu_calls"], 7)
        self.assertEqual(st["rounds"], 7)
        # Multi-turn cache stores the exact combined token IDs.
        msg = result["choices"][0]["message"]
        self.assertIn((msg["reasoning_content"], answer_text), rt.assistant_tok_cache)


if __name__ == "__main__":
    unittest.main()
