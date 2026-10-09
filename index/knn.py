"""CosineKNN：暴力余弦 kNN（4.5），加分阶段换成同接口的 LSH。负责：B"""
from __future__ import annotations


class CosineKNN:
    def insert(self, entry) -> None:
        raise NotImplementedError

    def remove(self, entry_id: int) -> None:
        raise NotImplementedError

    def knn(self, vec: list[float], k: int) -> list[tuple[int, float]]:
        """返回 [(entry_id, 相似度)]，按相似度从高到低。"""
        raise NotImplementedError
