import io
import json
import unittest
import urllib.error
from unittest import mock

from llm.client import LLMClient, LLMError


def _http_error(code):
    return urllib.error.HTTPError("http://x", code, "err", {}, io.BytesIO(b"{}"))


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


OK = json.dumps({"message": {"content": "hi"}, "prompt_eval_count": 1, "eval_count": 1}).encode()


class TestRetries(unittest.TestCase):
    def _run(self, side_effect):
        with mock.patch("urllib.request.urlopen", side_effect=side_effect) as op, \
                mock.patch("time.sleep") as sleep:
            try:
                return LLMClient("m").chat([{"role": "user", "content": "q"}]), op, sleep
            except LLMError as e:
                return e, op, sleep

    def test_rate_limit_waits_longer_than_normal_retries(self):
        out, op, sleep = self._run([_http_error(429)] * 5 + [_Resp(OK)])
        self.assertEqual((out, op.call_count), ("hi", 6))
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [2, 4, 8, 16, 30])

    def test_persistent_rate_limit_gives_up(self):
        out, op, _ = self._run([_http_error(429)] * 20)
        self.assertIsInstance(out, LLMError)
        self.assertEqual(op.call_count, 9)

    def test_server_error_uses_normal_budget(self):
        out, op, _ = self._run([_http_error(500)] * 5)
        self.assertIsInstance(out, LLMError)
        self.assertEqual(op.call_count, 4)

    def test_timeout_is_retried_immediately_and_logged(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d, \
                mock.patch("urllib.request.urlopen", side_effect=[TimeoutError("timed out"), _Resp(OK)]), \
                mock.patch("time.sleep") as sleep:
            llm = LLMClient("m", log_path=Path(d) / "log.jsonl")
            self.assertEqual(llm.chat([{"role": "user", "content": "q"}]), "hi")
            sleep.assert_not_called()
            rec = json.loads((Path(d) / "log.jsonl").read_text(encoding="utf-8"))
            self.assertEqual((rec["retries"], rec["rate_limited"]), (1, 0))

    def test_remote_disconnect_is_retried_immediately(self):
        import http.client
        out, op, sleep = self._run([http.client.RemoteDisconnected("closed"), _Resp(OK)])
        self.assertEqual((out, op.call_count), ("hi", 2))
        sleep.assert_not_called()

    def test_repeated_disconnects_become_llm_error(self):
        import http.client
        out, op, sleep = self._run([http.client.RemoteDisconnected("closed")] * 20)
        self.assertIsInstance(out, LLMError)
        self.assertEqual(op.call_count, 13)
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [2, 4, 8, 16] + [30] * 7)

    def test_ssl_eof_outage_backs_off_then_recovers(self):
        import ssl
        eof = urllib.error.URLError(ssl.SSLEOFError(8, "EOF occurred in violation of protocol"))
        out, op, sleep = self._run([eof] * 6 + [_Resp(OK)])
        self.assertEqual((out, op.call_count), ("hi", 7))
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [2, 4, 8, 16, 30])

    def test_client_error_not_retried(self):
        out, op, _ = self._run([_http_error(400)])
        self.assertIsInstance(out, LLMError)
        self.assertEqual(op.call_count, 1)


if __name__ == "__main__":
    unittest.main()
