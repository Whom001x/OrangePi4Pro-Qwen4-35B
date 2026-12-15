"""Offline checks for the public artifacts. No model or network access."""
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench import dialog
from tools.check_model import check


class ConversationTests(unittest.TestCase):
    def test_reference_measurements(self):
        cases = dialog.read("prompts.json")
        rows = dialog.read("reference.json")
        for key, rate in (("brief", 3.836), ("handoff", 3.950)):
            self.assertEqual(len(cases[key]["messages"]), len(rows[key]))
            self.assertTrue(all(t["answer"] for t in rows[key]))
            result = dialog.summary(rows[key])
            self.assertEqual(result["visible_tok_s"], rate)
            self.assertEqual(result["natural_stops"], 3)

    def test_response_is_streamed_and_measured(self):
        events = [
            {"choices": [{"delta": {"content": "你"}}]},
            {"choices": [{"delta": {"content": "好"}}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}],
             "lamq_stats": {"visible_decode_tokens": 1}},
        ]
        stream = "".join("data: " + json.dumps(e) + "\n\n" for e in events)
        with patch.object(dialog, "urlopen", return_value=io.BytesIO((stream + "data: [DONE]\n").encode())) as send, \
             patch.object(dialog.time, "perf_counter", side_effect=[0., 1., 1.25, 1.5]):
            result = dialog.turn("http://127.0.0.1", [], 10, 1)
        self.assertEqual(json.loads(send.call_args[0][0].data)["reasoning_effort"], "off")
        self.assertEqual(result["answer"], "你好")
        self.assertEqual(result["decode_s"], 0.5)
        self.assertEqual(result["gap_s"], 0.25)
        self.assertEqual(dialog.summary([result])["visible_tok_s"], 2.)

    def test_partial_stream_is_rejected(self):
        with patch.object(dialog, "urlopen", return_value=io.BytesIO(b"data: [DONE]\n")):
            with self.assertRaises(RuntimeError):
                dialog.turn("http://127.0.0.1", [], 10, 1)

    def test_absent_model_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(SystemExit, "missing or incompatible"):
                check(Path(d))


if __name__ == "__main__":
    unittest.main()
