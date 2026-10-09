"""ListMemory：A、B 完成之前代替 MemorySystem 的简单列表记忆（第 7 节）。负责：C

只实现 Agent 用到的接口：经验存成列表，检索时优先取同类型的经验，再按新近程度补足。
不做巩固、不建图、不更新 relevance。传入 embed 函数时改为按余弦相似度检索。
"""
from __future__ import annotations

from typing import Callable

import numpy as np

import config
from memory.entry import MemoryEntry
from memory.system import Retrieval


class ListMemory:
    def __init__(self, env_name: str, embed: Callable[[list[str]], list[list[float]]] | None = None):
        self.env_name = env_name
        self.embed = embed
        self.entries: list[MemoryEntry] = []
        self._task = None
        self._stack: list = []
        self._frozen = False

    def begin_task(self, task) -> None:
        self._task = task
        self._stack.clear()

    def push(self, item) -> None:
        self._stack.append(item)

    def end_task(self, outcome: float, content: str, reflection: str | None = None) -> MemoryEntry | None:
        if self._frozen:
            return None
        t = self._task
        entry = MemoryEntry(
            entry_id=len(self.entries), kind="experience", env=self.env_name, task_id=t.task_id,
            task_text=t.text, task_type=t.task_type,
            embedding=self.embed([t.text])[0] if self.embed else [],
            content=content, outcome=outcome, reflection=reflection,
            keywords=list(t.keywords), created_at=len(self.entries))
        self.entries.append(entry)
        self._stack.clear()
        return entry

    def retrieve(self, task, k: int = config.RETRIEVE_K) -> Retrieval:
        if not self.entries or k <= 0:
            return Retrieval()
        if self.embed:
            q = np.asarray(self.embed([task.text])[0])
            sims = np.asarray([e.embedding for e in self.entries]) @ q
            order = np.argsort(-sims)[:k]
            return Retrieval(experiences=[self.entries[i] for i in order])
        same = [e for e in reversed(self.entries) if e.task_type == task.task_type]
        other = [e for e in reversed(self.entries) if e.task_type != task.task_type]
        return Retrieval(experiences=(same + other)[:k])

    def add_relation(self, a, b, name) -> None:
        pass

    def consolidate(self, iteration, env_desc, validator):
        return None

    def freeze(self, on: bool = True) -> None:
        self._frozen = on

    def size(self) -> dict:
        return {"experiences": len(self.entries), "rules": 0,
                "keys": len({e.task_type for e in self.entries})}
