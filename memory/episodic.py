"""EpisodicTable：情景记忆哈希表（4.3）。负责：A（内部接口由 A 决定，以下方法仅为建议）"""
from __future__ import annotations


class EpisodicTable:
    def __init__(self):
        self.items: dict[str, set[int]] = {}

    def add(self, task_type: str, entry_id: int) -> None:
        self._add_key(task_type, entry_id)
        if "|" in task_type:
            self._add_key(task_type.split("|", 1)[0], entry_id)

    def remove(self, task_type: str, entry_id: int) -> None:
        self._remove_key(task_type, entry_id)
        if "|" in task_type:
            self._remove_key(task_type.split("|", 1)[0], entry_id)

    def get(self, task_type: str) -> list[int]:
        """优先返回细 key，再补齐 '|' 前粗 key 下的同大类经验。"""
        fine = sorted(self.items.get(task_type, ()))
        if "|" not in task_type:
            return fine
        coarse = sorted(self.items.get(task_type.split("|", 1)[0], ()))
        return list(dict.fromkeys([*fine, *coarse]))

    def keys(self) -> list[str]:
        return list(self.items)

    # ---------- 内部工具：两级 key 的逻辑只写在这两个地方 ----------

    def _add_key(self, key: str, entry_id: int) -> None:
        self.items.setdefault(key, set()).add(entry_id)

    def _remove_key(self, key: str, entry_id: int) -> None:
        bucket = self.items.get(key)
        if not bucket:
            return
        bucket.discard(entry_id)
        if not bucket:              # 空桶直接删掉 key，keys() 才干净
            del self.items[key]