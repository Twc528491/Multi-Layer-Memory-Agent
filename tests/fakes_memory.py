"""MemorySystem 测试用的假组件，不依赖 B 的实现。

为什么要注入：本分支上 index/knn.py、index/trie.py、index/consolidator.py 还是桩
（raise NotImplementedError），MemorySystem 内部创建它们会直接炸。
接口约定的做法是让 __init__ 支持注入 —— 假组件现在用，B 的代码合进来后不传参数即可。
"""
from __future__ import annotations

import math
import random
import zlib

from index.consolidator import ConsolidationReport


def cos(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return dot / (na * nb) if na and nb else 0.0


class FakeEmbedder:
    """table 里给了的文本用给定向量，其余的按文本哈希出确定性的单位向量。"""

    def __init__(self, table=None, dim: int = 2):
        self.table = dict(table or {})
        self.dim = len(next(iter(self.table.values()))) if self.table else dim
        self.calls: list[list[str]] = []

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        out = []
        for text in texts:
            if text in self.table:
                out.append(list(self.table[text]))
                continue
            rnd = random.Random(zlib.crc32(text.encode("utf-8")))
            vec = [rnd.uniform(-1, 1) for _ in range(self.dim)]
            norm = math.sqrt(sum(x * x for x in vec)) or 1.0
            out.append([x / norm for x in vec])
        return out


class FakeKNN:
    """暴力余弦 kNN，够用于测试。"""

    def __init__(self):
        self.items: dict[int, list[float]] = {}

    def insert(self, entry) -> None:
        self.items[entry.entry_id] = list(entry.embedding)

    def remove(self, entry_id: int) -> None:
        self.items.pop(entry_id, None)

    def knn(self, vec: list[float], k: int) -> list[tuple[int, float]]:
        scored = [(i, cos(vec, v)) for i, v in self.items.items()]
        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        return scored[:k]


class FakeTrie:
    def __init__(self):
        self.data: dict[str, set[int]] = {}

    def insert(self, word: str, entry_id: int) -> None:
        self.data.setdefault(word, set()).add(entry_id)

    def remove(self, word: str, entry_id: int) -> None:
        bucket = self.data.get(word)
        if not bucket:
            return
        bucket.discard(entry_id)
        if not bucket:
            del self.data[word]

    def search(self, word: str) -> set[int]:
        return set(self.data.get(word, ()))

    def prefix_search(self, prefix: str) -> set[int]:
        out: set[int] = set()
        for word, ids in self.data.items():
            if word.startswith(prefix):
                out |= ids
        return out


class FakeConsolidator:
    def __init__(self, report: ConsolidationReport | None = None):
        self.report = report
        self.runs: list[dict] = []

    def importance(self, entry) -> float:
        return entry.relevance

    def run(self, system, iteration, summarizer, env_desc, validator):
        self.runs.append({"system": system, "iteration": iteration,
                          "env_desc": env_desc, "validator": validator})
        return self.report
