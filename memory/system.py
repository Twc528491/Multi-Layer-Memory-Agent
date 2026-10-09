"""MemorySystem：记忆系统总入口（6.2），Agent 只调用这一层。负责：A"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import config
from memory.entry import MemoryEntry

# validator(rule_text, sources) -> bool，由 C 的 MemoryAgent.validate_rule 提供（4.7）
Validator = Callable[[str, list[MemoryEntry]], bool]


@dataclass
class Retrieval:
    experiences: list[MemoryEntry] = field(default_factory=list)
    rules: list[MemoryEntry] = field(default_factory=list)
    hints: list[str] = field(default_factory=list)      # 如 "apple 常见于 countertop、fridge"

    @property
    def ids(self) -> list[int]:
        return [e.entry_id for e in self.experiences + self.rules]


class MemorySystem:
    def __init__(self, embedder, summarizer, cfg=config):
        """summarizer 为 LLMClient，巩固时总结规则；kNN、Trie、Consolidator 在内部创建。"""
        raise NotImplementedError

    # ---------- Agent 使用 ----------

    def begin_task(self, task) -> None:
        """清空工作栈和本任务的命中记录，记录当前任务。"""
        raise NotImplementedError

    def push(self, item) -> None:
        raise NotImplementedError

    def end_task(self, outcome: float, content: str, reflection: str | None = None) -> MemoryEntry:
        """整体出栈，写入哈希表、图、索引；更新本任务命中条目的 relevance 和 access_count。"""
        raise NotImplementedError

    def add_relation(self, a: str, b: str, name: str) -> None:
        raise NotImplementedError

    def retrieve(self, task, k: int = config.RETRIEVE_K) -> Retrieval:
        """四路检索；经验阶段且在 begin_task 与 end_task 之间时记下命中的 entry_id。"""
        raise NotImplementedError

    def search_keyword(self, word: str, prefix: bool = False) -> list[MemoryEntry]:
        raise NotImplementedError

    def consolidate(self, iteration: int, env_desc: str, validator: Validator):
        """返回 ConsolidationReport。"""
        raise NotImplementedError

    def remove(self, entry_id: int) -> None:
        raise NotImplementedError

    def size(self) -> dict:
        """{"experiences": .., "rules": .., "keys": ..}"""
        raise NotImplementedError

    def export_graph(self) -> dict:
        raise NotImplementedError

    def freeze(self, on: bool = True) -> None:
        raise NotImplementedError

    # ---------- 供 Consolidator 使用；返回的条目只读，修改一律通过下面的方法 ----------

    def get(self, entry_id: int) -> MemoryEntry:
        raise NotImplementedError

    def entries(self, kind: str | None = None) -> list[MemoryEntry]:
        raise NotImplementedError

    def keys(self) -> list[str]:
        raise NotImplementedError

    def entries_by_key(self, key: str) -> list[MemoryEntry]:
        raise NotImplementedError

    def merge(self, keep_id: int, drop_ids: list[int]) -> None:
        raise NotImplementedError

    def add_rule(self, text: str, task_type: str, source_ids: list[int]) -> MemoryEntry:
        raise NotImplementedError

    def decay_relevance(self, factor: float) -> None:
        raise NotImplementedError
