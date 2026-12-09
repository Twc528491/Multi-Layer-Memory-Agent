"""检查脚本的离线/在线区分；这里的在线路径也只使用模拟响应。"""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from index.embedder import EmbeddingError
from scripts.check_embedding import main, run_check


class EmbeddingCheckTests(unittest.TestCase):
    @patch("scripts.check_embedding.Embedder")
    def test_default_offline_demo_never_constructs_api_client(self, client):
        report = run_check()
        client.assert_not_called()
        self.assertEqual(report["mode"], "offline_handwritten_vectors")
        self.assertFalse(report["formal_evaluation"])
        self.assertIsNone(report["usage"])
        self.assertIsNone(report["embedding_batch_ms"])
        self.assertEqual([row["entry_id"] for row in report["neighbors"]], [1, 2, 3])
        self.assertEqual(report["keyword_exact_apple"], [1, 2, 3])
        self.assertEqual(report["keyword_prefix_count"], [2, 4])

    @patch("scripts.check_embedding.Embedder")
    def test_explicit_online_mode_uses_default_client_and_reports_usage(self, client):
        instance = client.return_value
        instance.embed.return_value = [[1.0] + [0.0] * 4095 for _ in range(7)]
        instance.cache_key = ("https://api.siliconflow.cn/v1", "Qwen/Qwen3-Embedding-8B",
                              4096, "raw-text-v1")
        instance.usage.return_value = {"calls": 2, "total_tokens": 100}
        report = run_check(online=True, repeat=2)
        client.assert_called_once_with()
        self.assertEqual(instance.embed.call_count, 2)
        self.assertEqual(len(instance.embed.call_args.args[0]), 7)
        self.assertEqual(report["mode"], "online_api")
        self.assertEqual(report["dimensions"], 4096)
        self.assertEqual(len(report["embedding_batch_ms"]), 2)
        self.assertEqual(report["usage"]["total_tokens"], 100)
        self.assertFalse(report["formal_evaluation"])

    @patch("builtins.print")
    def test_cli_writes_report_with_explicit_mode(self, output):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "report.json"
            self.assertEqual(main(["--out", str(path)]), 0)
            data = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(data["mode"], "offline_handwritten_vectors")
        self.assertNotIn("SILICONFLOW_API_KEY", output.call_args.args[0])

    @patch("scripts.check_embedding.Embedder")
    def test_api_error_exits_without_a_success_report(self, client):
        client.return_value.embed.side_effect = EmbeddingError("missing key")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "report.json"
            with self.assertRaises(SystemExit) as caught:
                main(["--online", "--out", str(path)])
            self.assertEqual(caught.exception.code, 1)
            self.assertFalse(path.exists())

    def test_repeat_must_be_positive(self):
        with self.assertRaises(ValueError):
            run_check(repeat=0)


if __name__ == "__main__":
    unittest.main()
