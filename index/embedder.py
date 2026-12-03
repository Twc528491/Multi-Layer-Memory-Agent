"""硅基流动在线 embedding；由 A 的 MemorySystem 统一调用。"""
from __future__ import annotations

import http.client
import json
import os
import time
import urllib.error
import urllib.request

import numpy as np


class EmbeddingError(RuntimeError):
    """请求失败或响应无效；不能用零向量代替失败结果。"""


class Embedder:
    """批量文本转归一化向量，不管理任务缓存、不调用聊天模型。

    密钥在请求时从 SILICONFLOW_API_KEY 读取，不写入源码或日志。
    网络失败直接抛错，由调用方决定重试，避免隐藏重复计费请求。
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-Embedding-8B",
        *,
        dimensions: int = 4096,
        base_url: str = "https://api.siliconflow.cn/v1",
        batch_size: int = 16,
        timeout: float = 30.0,
    ) -> None:
        for name, value in (("dimensions", dimensions), ("batch_size", batch_size)):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not model_name.strip() or not base_url.strip():
            raise ValueError("model_name and base_url must not be empty")
        if not np.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be finite and positive")
        self.model_name = model_name
        self.dimensions = dimensions
        self.base_url = base_url.rstrip("/")
        self.batch_size = batch_size
        self.timeout = timeout
        self._usage = {"calls": 0, "failed_calls": 0, "prompt_tokens": 0,
                       "total_tokens": 0, "seconds": 0.0}

    @property
    def cache_key(self) -> tuple[str, str, int, str]:
        """供 A 组成缓存键：还需附加原始文本，不含任何密钥。"""
        return (self.base_url, self.model_name, self.dimensions, "raw-text-v1")

    def usage(self) -> dict:
        """返回统计副本；token 数为收到响应中服务端报告的用量。"""
        return dict(self._usage)

    def embed(self, texts: list[str]) -> list[list[float]]:
        """保持输入顺序，返回归一化向量；空列表不发请求。

        分批中任一请求失败，整个调用抛错，不返回不完整的向量列表。
        先前已成功的批次仍会被记录在 usage 中。
        """
        if not isinstance(texts, list):
            raise TypeError("texts must be a list of strings")
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("each text must be a non-empty string")
        if not texts:
            return []
        key = os.environ.get("SILICONFLOW_API_KEY", "").strip()
        if not key:
            raise EmbeddingError("请先设置环境变量 SILICONFLOW_API_KEY")
        vectors = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start:start + self.batch_size]
            vectors.extend(self._request(batch, key))
        return vectors

    def _request(self, texts: list[str], key: str) -> list[list[float]]:
        request = urllib.request.Request(
            f"{self.base_url}/embeddings",
            data=json.dumps({"model": self.model_name, "input": texts,
                             "dimensions": self.dimensions,
                             "encoding_format": "float"}).encode("utf-8"),
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            method="POST",
        )
        start = time.perf_counter()
        self._usage["calls"] += 1
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
            if isinstance(payload, dict):
                usage = payload.get("usage") or {}
                for name in ("prompt_tokens", "total_tokens"):
                    count = usage.get(name, 0) if isinstance(usage, dict) else 0
                    if type(count) is int and count >= 0:
                        self._usage[name] += count
            return self._decode(payload, len(texts))
        except urllib.error.HTTPError as exc:
            self._usage["failed_calls"] += 1
            # 不附带请求头、输入文本或服务端原始错误体。
            raise EmbeddingError(f"embedding API returned HTTP {exc.code}") from None
        except (OSError, http.client.HTTPException, ValueError, TypeError,
                KeyError, EmbeddingError) as exc:
            self._usage["failed_calls"] += 1
            if isinstance(exc, EmbeddingError):
                raise
            raise EmbeddingError("embedding request failed or returned invalid data") from None
        finally:
            self._usage["seconds"] += time.perf_counter() - start

    def _decode(self, payload: dict, count: int) -> list[list[float]]:
        if not isinstance(payload, dict):
            raise EmbeddingError("embedding response must be an object")
        if payload.get("model") != self.model_name:
            raise EmbeddingError("embedding response model does not match configuration")
        data = payload.get("data")
        if not isinstance(data, list) or len(data) != count:
            raise EmbeddingError("embedding response has an incorrect result count")
        ordered = {}
        for item in data:
            if not isinstance(item, dict):
                raise EmbeddingError("embedding response contains an invalid result")
            index = item.get("index")
            if type(index) is not int or not 0 <= index < count or index in ordered:
                raise EmbeddingError("embedding response has invalid or duplicate indices")
            vector = np.asarray(item.get("embedding"), dtype=np.float64)
            if vector.shape != (self.dimensions,) or not np.all(np.isfinite(vector)):
                raise EmbeddingError("embedding vector has invalid dimensions or values")
            scale = float(np.max(np.abs(vector)))
            if scale == 0:
                raise EmbeddingError("embedding response contains a zero vector")
            vector = vector / scale
            ordered[index] = (vector / np.linalg.norm(vector)).tolist()
        return [ordered[index] for index in range(count)]
