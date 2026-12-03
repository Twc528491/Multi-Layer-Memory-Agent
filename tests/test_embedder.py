"""拦截网络请求验证 API 契约，不消耗真实 API 额度。"""
from copy import deepcopy
import io
import json
import os
import unittest
from unittest.mock import patch
import urllib.error

import numpy as np

from index.embedder import Embedder, EmbeddingError


def response(data):
    return io.BytesIO(json.dumps(data).encode("utf-8"))


def payload():
    return {
        "model": "Qwen/Qwen3-Embedding-8B",
        "data": [{"index": 1, "embedding": [0, 2]},
                 {"index": 0, "embedding": [3, 4]}],
        "usage": {"prompt_tokens": 5, "total_tokens": 5},
    }


class EmbedderTests(unittest.TestCase):
    def setUp(self):
        # 测试用低维向量；实际默认 4096 维。
        self.embedder = Embedder(dimensions=2)
        self.environment = patch.dict(os.environ, {"SILICONFLOW_API_KEY": "fake-test-key"})
        self.environment.start()
        self.addCleanup(self.environment.stop)

    @patch("index.embedder.urllib.request.urlopen")
    def test_request_contract_reordering_normalization_and_usage(self, urlopen):
        urlopen.return_value = response(payload())
        result = self.embedder.embed(["question A", "question B"])
        np.testing.assert_allclose(result, [[0.6, 0.8], [0, 1]])
        request = urlopen.call_args.args[0]
        body = json.loads(request.data)
        self.assertEqual(request.full_url, "https://api.siliconflow.cn/v1/embeddings")
        self.assertEqual(body, {"model": "Qwen/Qwen3-Embedding-8B",
                                "input": ["question A", "question B"],
                                "dimensions": 2, "encoding_format": "float"})
        self.assertEqual(request.get_header("Authorization"), "Bearer fake-test-key")
        self.assertEqual(urlopen.call_args.kwargs["timeout"], 30)
        self.assertEqual(self.embedder.usage()["total_tokens"], 5)
        self.assertEqual(self.embedder.usage()["calls"], 1)
        self.embedder.usage().clear()
        self.assertEqual(self.embedder.usage()["calls"], 1)

    @patch("index.embedder.urllib.request.urlopen")
    def test_batches_preserve_global_order(self, urlopen):
        embedder = Embedder(dimensions=2, batch_size=1)
        urlopen.side_effect = [response({"model": embedder.model_name,
                                         "data": [{"index": 0, "embedding": v}]})
                               for v in ([1, 0], [0, 1], [-1, 0])]
        self.assertEqual(embedder.embed(["a", "b", "c"]), [[1, 0], [0, 1], [-1, 0]])
        self.assertEqual(embedder.usage()["calls"], 3)

    @patch("index.embedder.urllib.request.urlopen")
    def test_missing_key_empty_batch_and_invalid_inputs_do_not_request(self, urlopen):
        with patch.dict(os.environ, {"SILICONFLOW_API_KEY": ""}):
            self.assertEqual(self.embedder.embed([]), [])
            with self.assertRaises(EmbeddingError):
                self.embedder.embed(["question"])
        for texts in ([""], ["   "], [None], ["valid", ""]):
            with self.assertRaises(ValueError):
                self.embedder.embed(texts)
        with self.assertRaises(TypeError):
            self.embedder.embed("question")
        urlopen.assert_not_called()

    @patch("index.embedder.urllib.request.urlopen")
    def test_invalid_response_is_not_converted_to_vectors(self, urlopen):
        examples = [None, {}, {"model": "another-model", "data": []}]
        for vector in ([0, 0], [1, 2, 3], [float("nan"), 1], [[1, 2]], None):
            data = payload()
            data["data"][0]["embedding"] = vector
            examples.append(data)
        for index in (0, -1, 2, True, "1"):
            data = payload()
            data["data"][0]["index"] = index
            examples.append(data)
        missing = payload()
        missing["data"].pop()
        examples.append(missing)
        for data in examples:
            with self.subTest(data=data):
                urlopen.return_value = response(deepcopy(data))
                with self.assertRaises(EmbeddingError):
                    self.embedder.embed(["a", "b"])

    @patch("index.embedder.urllib.request.urlopen")
    def test_http_errors_raise_without_leaking_key(self, urlopen):
        for code in (401, 429, 503):
            urlopen.side_effect = urllib.error.HTTPError("url", code, "error", {}, None)
            with self.assertRaises(EmbeddingError) as caught:
                self.embedder.embed(["question"])
            self.assertIn(str(code), str(caught.exception))
            self.assertNotIn("fake-test-key", str(caught.exception))
        self.assertEqual(self.embedder.usage()["calls"], 3)
        self.assertEqual(self.embedder.usage()["failed_calls"], 3)

    @patch("index.embedder.urllib.request.urlopen")
    def test_timeout_and_invalid_json_raise(self, urlopen):
        urlopen.side_effect = TimeoutError("timeout")
        with self.assertRaises(EmbeddingError):
            self.embedder.embed(["question"])
        urlopen.side_effect = None
        urlopen.return_value = io.BytesIO(b"not json")
        with self.assertRaises(EmbeddingError):
            self.embedder.embed(["question"])

    @patch("index.embedder.urllib.request.urlopen")
    def test_partial_batch_failure_does_not_return_partial_results(self, urlopen):
        self.embedder.batch_size = 1
        urlopen.side_effect = [response({"model": self.embedder.model_name,
                                         "data": [{"index": 0, "embedding": [1, 0]}]}),
                               TimeoutError("timeout")]
        with self.assertRaises(EmbeddingError):
            self.embedder.embed(["a", "b"])
        self.assertEqual(self.embedder.usage()["calls"], 2)
        self.assertEqual(self.embedder.usage()["failed_calls"], 1)

    def test_cache_identity_and_confirmed_defaults(self):
        default = Embedder()
        self.assertEqual(default.model_name, "Qwen/Qwen3-Embedding-8B")
        self.assertEqual(default.dimensions, 4096)
        self.assertNotEqual(default.cache_key, Embedder(dimensions=1024).cache_key)
        self.assertNotIn("fake-test-key", repr(default.cache_key))


if __name__ == "__main__":
    unittest.main()
