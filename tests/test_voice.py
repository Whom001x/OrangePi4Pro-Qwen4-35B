"""Offline voice tests. Never request recording access or connect to a server."""
import array
import sys
import unittest
from email.message import Message
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import voice


class VoiceTests(unittest.TestCase):
    def setUp(self):
        self.gate = voice.Endpoint()
        self.gate.native = None
        self.quiet = bytes(640)
        self.loud = array.array("h", [1500, -1500] * 160).tobytes()

    def test_single_click_and_silence_do_not_submit(self):
        self.assertFalse(self.gate.accept(self.loud))
        for _ in range(348):
            self.assertFalse(self.gate.accept(self.quiet))
        with self.assertRaises(voice.VoiceError):
            self.gate.accept(self.quiet)

    def test_pause_then_finish(self):
        for frame in [self.loud]*10 + [self.quiet]*45 + [self.loud]*12 + [self.quiet]*54:
            self.assertFalse(self.gate.accept(frame))
        self.assertTrue(self.gate.accept(self.quiet))

    def test_limit_and_invalid_input(self):
        for _ in range(1499):
            self.assertFalse(self.gate.accept(self.loud))
        self.assertTrue(self.gate.accept(self.loud))
        with self.assertRaises(voice.VoiceError):
            self.gate.accept(b"")
        for bad in [bytes(2), bytes(3201), bytes(voice.MAX_BYTES + 2)]:
            with self.assertRaises(voice.VoiceError):
                voice.Recognizer().recognize(bad)

    def handler(self, ip="127.0.0.1", origin="http://127.0.0.1:18080"):
        h = SimpleNamespace(headers=Message(), client_address=(ip, 10000))
        h.headers["Host"] = "127.0.0.1:18080"
        h.headers["Origin"] = origin
        h.headers["X-Lamq-Voice"] = "1"
        h._send_json = lambda code, obj: code
        return h

    def test_only_loopback_is_eligible_for_board_mic(self):
        self.assertTrue(voice.is_local(self.handler()))
        self.assertFalse(voice.is_local(self.handler("192.0.2.1")))
        self.assertFalse(voice.same_origin(self.handler(origin="https://example.org")))

    def test_board_mic_requires_user_request_from_local_entry(self):
        service = voice.VoiceInput()
        with patch.object(voice, "capture_board") as capture, \
             patch.object(service, "status", return_value={"enabled": True, "board": False}):
            self.assertEqual(service.post(self.handler("192.0.2.1"), "/api/voice/board", None), 403)
            self.assertEqual(service.post(self.handler(origin="null"), "/api/voice/board", None), 403)
            capture.assert_not_called()

    def test_drop_busy_request_and_oversized_pcm(self):
        service = voice.VoiceInput()
        h = self.handler()
        h.headers["Content-Length"] = str(voice.MAX_BYTES + 2)
        with patch.object(service, "status", return_value={"enabled": True, "board": False}):
            self.assertEqual(service.post(h, "/api/voice/pcm", SimpleNamespace(busy=True)), 409)
            self.assertEqual(service.post(h, "/api/voice/pcm", SimpleNamespace(busy=False)), 413)


if __name__ == "__main__":
    unittest.main()
