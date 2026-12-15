"""Exercise Qwen4 prompt and channel boundaries without model files or a daemon."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from server import LamqRuntime, ReplyDecoder, reasoning_effort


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


if __name__ == "__main__":
    unittest.main()
