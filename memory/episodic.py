"""EpisodicTable：情景记忆哈希表（4.3）。key 含 "|" 时同时登记粗 key。负责：A（内部接口由 A 决定，以下方法仅为建议）"""
from __future__ import annotations


class EpisodicTable:
    def add(self, task_type: str, entry_id: int) -> None:
        raise NotImplementedError

    def remove(self, task_type: str, entry_id: int) -> None:
        raise NotImplementedError

    def get(self, task_type: str) -> list[int]:
        """细 key 没有命中时退回粗 key。"""
        raise NotImplementedError

    def keys(self) -> list[str]:
        raise NotImplementedError
