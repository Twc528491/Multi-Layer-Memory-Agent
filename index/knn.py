"""用 NumPy 矩阵乘法实现暴力余弦 kNN，不依赖具体环境。"""

from typing import Dict, List, Optional, Protocol, Sequence, Tuple

import numpy as np


class EmbeddingEntry(Protocol):
    """只读取这两个字段，A 的 MemoryEntry 可以直接传入。"""

    entry_id: int
    embedding: Sequence[float]


class CosineKNN:
    """相似度降序返回 (entry_id, similarity)，同分时 ID 升序。

    首次插入确定维度，之后即使删空也保持该维度。不硬编码 384，
    便于用低维假数据测试。内部保存归一化副本，不修改原始条目。
    """

    def __init__(self) -> None:
        self._vectors: Dict[int, np.ndarray] = {}
        self._dimension: Optional[int] = None
        self._matrix: Optional[np.ndarray] = None
        self._entry_ids: List[int] = []

    def __len__(self) -> int:
        return len(self._vectors)

    def _normalize(self, vec: Sequence[float]) -> np.ndarray:
        vector = np.array(vec, dtype=np.float64, copy=True)
        if vector.ndim != 1 or vector.size == 0:
            raise ValueError("vector must be a non-empty one-dimensional sequence")
        if not np.all(np.isfinite(vector)):
            raise ValueError("vector must contain only finite numbers")
        if self._dimension is not None and vector.size != self._dimension:
            raise ValueError(
                f"expected dimension {self._dimension}, got {vector.size}"
            )
        # 先缩放再求范数，避免极大或极小的有限向量溢出、下溢。
        scale = float(np.max(np.abs(vector)))
        if scale == 0:
            raise ValueError("zero vector has no cosine similarity")
        vector /= scale
        vector /= np.linalg.norm(vector)
        return vector

    def insert(self, entry: EmbeddingEntry) -> None:
        """新增或替换同一 ID 的向量；无效向量不会破坏已有索引。"""
        if isinstance(entry.entry_id, bool) or not isinstance(entry.entry_id, int):
            raise TypeError("entry_id must be an integer")
        vector = self._normalize(entry.embedding)
        self._vectors[entry.entry_id] = vector
        self._dimension = vector.size
        self._matrix = None

    def remove(self, entry_id: int) -> None:
        """按 ID 删除；不存在时不报错。"""
        if entry_id in self._vectors:
            del self._vectors[entry_id]
            self._matrix = None

    def knn(self, vec: Sequence[float], k: int) -> List[Tuple[int, float]]:
        """返回至多 k 条结果；k=0 或空索引返回 []。

        k 必须是非负整数。查询向量必须有效，空索引也执行此检查。
        """
        if isinstance(k, bool) or not isinstance(k, int):
            raise TypeError("k must be an integer")
        if k < 0:
            raise ValueError("k must be non-negative")
        query = self._normalize(vec)
        if k == 0 or not self._vectors:
            return []
        # 增删后第一次查询才重建矩阵；连续查询复用矩阵。
        if self._matrix is None:
            self._entry_ids = sorted(self._vectors)
            self._matrix = np.stack(
                [self._vectors[entry_id] for entry_id in self._entry_ids]
            )
        scores = np.clip(self._matrix @ query, -1.0, 1.0)
        # 行已按 ID 排好；稳定排序保证同分时按 ID 升序。
        order = np.argsort(-scores, kind="stable")[:k]
        return [(self._entry_ids[i], float(scores[i])) for i in order]
