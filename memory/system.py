"""MemorySystem：记忆系统总入口（6.2），Agent 只调用这一层。负责：A"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import config
from index.consolidator import Consolidator
from index.knn import CosineKNN
from index.trie import Trie
from memory.entry import MemoryEntry
from memory.episodic import EpisodicTable
from memory.graph import MemoryGraph
from memory.working import WorkingStack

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
    def __init__(self, embedder, summarizer, cfg=config, *,
                 env_name: str = "alfworld", knn=None, trie=None, consolidator=None):
        """summarizer 为 LLMClient，巩固时总结规则；kNN、Trie、Consolidator 可注入（测试用）。"""
        self._cfg = cfg
        self._embedder = embedder
        self._summarizer = summarizer
        self._env_name = env_name
        self._knn = knn if knn is not None else CosineKNN()
        self._trie = trie if trie is not None else Trie()
        self._consolidator = consolidator if consolidator is not None else Consolidator()

        self._entries: dict[int, MemoryEntry] = {}      # 单一真相源
        self._episodic = EpisodicTable()
        self._graph = MemoryGraph()
        self._stack = WorkingStack(capacity=cfg.ALFWORLD_MAX_STEPS)

        self._next_id = 0
        self._task_count = 0
        self._current_task = None
        self._hits: set[int] = set()                    # 本任务检索命中的条目
        self._frozen = False
        self._merged_task_ids: dict[int, list[str]] = {}

    # ---------- Agent 使用 ----------

    def begin_task(self, task) -> None:
        """清空工作栈和本任务的命中记录，记录当前任务。"""
        self._stack.clear()
        self._hits.clear()
        self._current_task = task

    def push(self, item) -> None:
        self._stack.push(item)

    def end_task(self, outcome: float, content: str, reflection: str | None = None):
        """整体出栈，写入哈希表、图、索引；更新本任务命中条目的 relevance 和 access_count。"""
        task = self._current_task
        if task is None:
            raise RuntimeError("end_task 之前必须先调用 begin_task")
        self._stack.pop_all()               # 整体出栈（文档 4.2）

        if self._frozen:                    # 测试阶段只读
            self._reset_task()
            return None

        self._task_count += 1
        entry = MemoryEntry(
            entry_id=self._next_id, kind="experience", env=self._env_name,
            task_id=getattr(task, "task_id", None),
            task_text=task.text, task_type=task.task_type,
            embedding=self._embedder.embed([task.text])[0],
            content=content, outcome=outcome, reflection=reflection,
            keywords=list(task.keywords), created_at=self._task_count,
        )
        self._next_id += 1

        self._entries[entry.entry_id] = entry
        self._episodic.add(entry.task_type, entry.entry_id)
        self._link_experience(entry)
        self._settle_hits(outcome)
        self._reset_task()
        return entry

    def add_relation(self, a: str, b: str, name: str) -> None:
        self._graph.add_relation(a, b, name)

    def retrieve(self, task, k: int | None = None) -> Retrieval:
        """四路检索：哈希表同类型 + kNN 相似 + Trie 关键词 + 图 1 跳。"""
        k = self._cfg.RETRIEVE_K if k is None else k
        if k <= 0:
            return Retrieval()

        query = self._embedder.embed([task.text])[0]
        sims = {eid: sim for eid, sim in self._knn.knn(query, max(k * 4, 10))}

        candidates: dict[int, MemoryEntry] = {}

        def take(entry_id) -> None:
            entry = self._entries.get(entry_id)
            if entry is not None and entry.kind == "experience":
                candidates.setdefault(entry_id, entry)

        for entry_id in self._episodic.get(task.task_type):      # 第 1 路：同类型
            take(entry_id)
        for entry_id in sims:                                    # 第 2 路：kNN
            take(entry_id)
        if self._cfg.USE_TRIE:                                   # 第 3 路：关键词
            for word in task.keywords:
                for entry_id in self._trie.prefix_search(word):
                    take(entry_id)
        if self._cfg.USE_GRAPH_HOP:                              # 第 4 路：fixed_by 修正经验
            for entry_id in list(candidates):
                for other in self._graph.neighbors(entry_id, "fixed_by"):
                    take(other)

        ranked = sorted(candidates.values(),
                        key=lambda e: (sims.get(e.entry_id, -1.0), e.relevance),
                        reverse=True)
        experiences = ranked[:k]

        rules: list[MemoryEntry] = []
        if self._cfg.USE_RULES and self._cfg.USE_GRAPH_HOP and experiences:
            selected = {e.entry_id for e in experiences}
            for rule in self.entries("rule"):
                sources = self._graph.neighbors(rule.entry_id, "derived_from")
                if any(src in selected for src in sources):
                    rules.append(rule)
            rules = rules[: self._cfg.PROMPT_MAX_RULES]

        hints: list[str] = []
        if self._cfg.USE_GRAPH_HOP:
            seen: set[str] = set()
            for word in task.keywords:
                if word in seen:
                    continue
                targets = [t for t in self._graph.neighbors(word, "relation") if isinstance(t, str)]
                if targets:
                    seen.add(word)
                    hints.append(f"{word} 常见于 {'、'.join(targets)}")

        if self._current_task is not None and not self._frozen:   # 只有经验阶段才记命中
            self._hits.update(e.entry_id for e in experiences)
            self._hits.update(r.entry_id for r in rules)

        return Retrieval(experiences=experiences, rules=rules, hints=hints)

    def search_keyword(self, word: str, prefix: bool = False) -> list[MemoryEntry]:
        ids = self._trie.prefix_search(word) if prefix else self._trie.search(word)
        return [self._entries[i] for i in sorted(ids) if i in self._entries]

    def consolidate(self, iteration: int, env_desc: str, validator: Validator):
        """返回 ConsolidationReport。"""
        return self._consolidator.run(self, iteration, self._summarizer, env_desc, validator)

    def remove(self, entry_id: int) -> None:
        """从所有结构中同步删除（文档 4.7 第 5 条）。"""
        entry = self._entries.pop(entry_id, None)
        if entry is None:
            return
        self._episodic.remove(entry.task_type, entry_id)
        for word in list(entry.keywords):
            self._trie.remove(word, entry_id)
        self._knn.remove(entry_id)
        self._graph.remove_node(entry_id)
        self._merged_task_ids.pop(entry_id, None)

    def size(self) -> dict:
        experiences = sum(1 for e in self._entries.values() if e.kind == "experience")
        return {"experiences": experiences,
                "rules": len(self._entries) - experiences,
                "keys": len(self._episodic.keys())}

    def export_graph(self) -> dict:
        return self._graph.export()

    def freeze(self, on: bool = True) -> None:
        self._frozen = on

    # ---------- 供 Consolidator 使用（接口约定第 4~6 节） ----------

    def get(self, entry_id: int) -> MemoryEntry | None:
        """不存在的条目返回 None，不抛异常（接口约定 5.2）。"""
        return self._entries.get(entry_id)

    def entries(self, kind: str | None = None) -> list[MemoryEntry]:
        return [e for e in self._entries.values() if kind is None or e.kind == kind]

    def keys(self) -> list[str]:
        return self._episodic.keys()

    def entries_by_key(self, key: str) -> list[MemoryEntry]:
        return [self._entries[i] for i in self._episodic.get(key) if i in self._entries]

    def merge(self, keep_id: int, drop_ids: list[int]) -> None:
        """合并去重（文档 4.7 第 1 条）。字段规则见《接口约定》第 4 节。"""
        keep = self._entries.get(keep_id)
        if keep is None:
            return
        tasks = self._merged_task_ids.setdefault(keep_id, [])
        for did in list(drop_ids):
            drop = self._entries.get(did)
            if drop is None or did == keep_id:
                continue

            keep.access_count += drop.access_count
            keep.relevance = max(keep.relevance, drop.relevance)
            if abs(drop.outcome) > abs(keep.outcome):
                keep.outcome = drop.outcome
            keep.reflection = _join_reflections(keep.reflection, drop.reflection)
            keep.source_ids.append(did)
            if drop.task_id is not None:
                tasks.append(drop.task_id)

            self._graph.redirect(did, keep_id)      # 边转接到保留的那条
            self._episodic.remove(drop.task_type, did)
            for word in list(drop.keywords):
                self._trie.remove(word, did)
            self._knn.remove(did)
            self._entries.pop(did, None)
            self._merged_task_ids.pop(did, None)

    def merged_task_ids(self, keep_id: int) -> list[str]:
        """合并时被并入的原始 task_id（接口约定 5.1）。"""
        return list(self._merged_task_ids.get(keep_id, ()))

    def add_rule(self, text: str, task_type: str, source_ids: list[int]) -> MemoryEntry:
        """规则由 A 全包：向量、平均 outcome、entries、derived_from 边；不进 Trie/kNN/哈希表。"""
        sources = [self._entries[i] for i in source_ids if i in self._entries]
        outcome = sum(s.outcome for s in sources) / len(sources) if sources else 0.0

        rule = MemoryEntry(
            entry_id=self._next_id, kind="rule",
            env=sources[0].env if sources else self._env_name,
            task_id=None, task_text=text, task_type=task_type,
            embedding=self._embedder.embed([text])[0],
            content=text, outcome=outcome, keywords=[],
            source_ids=list(source_ids), created_at=self._task_count,
        )
        self._next_id += 1

        self._entries[rule.entry_id] = rule
        self._graph.add_node(rule.entry_id, "rule")
        self._graph.add_node(task_type, "concept")
        self._graph.add_edge(rule.entry_id, task_type, "about")
        for source in sources:
            self._graph.add_edge(rule.entry_id, source.entry_id, "derived_from")
        return rule

    def decay_relevance(self, factor: float) -> None:
        for entry in self._entries.values():
            entry.relevance *= factor

    # ---------- 内部 ----------

    def _reset_task(self) -> None:
        self._stack.clear()
        self._hits.clear()
        self._current_task = None

    def _link_experience(self, entry: MemoryEntry) -> None:
        self._graph.add_node(entry.entry_id, "experience")
        for concept in dict.fromkeys([entry.task_type, *entry.keywords]):
            self._graph.add_node(concept, "concept")
            self._graph.add_edge(entry.entry_id, concept, "about")

        # similar：先查 kNN 再 insert，避免匹配到自己
        for eid, sim in self._knn.knn(entry.embedding, self._cfg.SIMILAR_EDGE_MAX + 1):
            if eid != entry.entry_id and sim >= self._cfg.SIMILAR_EDGE_THRESHOLD:
                self._graph.add_edge(entry.entry_id, eid, "similar")

        # fixed_by：成功经验 ← 同 key 下最近的失败经验
        if entry.outcome > 0:
            for failed in self._recent_failures(entry.task_type, entry.entry_id):
                self._graph.add_edge(failed.entry_id, entry.entry_id, "fixed_by")

        self._knn.insert(entry)
        for word in entry.keywords:
            self._trie.insert(word, entry.entry_id)

    def _recent_failures(self, task_type: str, exclude_id: int) -> list[MemoryEntry]:
        failed = []
        for entry_id in self._episodic.get(task_type):
            if entry_id == exclude_id:
                continue
            entry = self._entries.get(entry_id)
            if entry is not None and entry.kind == "experience" and entry.outcome < 0:
                failed.append(entry)
        failed.sort(key=lambda e: e.created_at, reverse=True)
        return failed[: self._cfg.FIXED_BY_MAX]

    def _settle_hits(self, outcome: float) -> None:
        delta = self._cfg.RELEVANCE_HIT_SUCCESS if outcome > 0 else self._cfg.RELEVANCE_HIT_FAIL
        for entry_id in self._hits:
            entry = self._entries.get(entry_id)
            if entry is None:
                continue
            entry.relevance += delta
            entry.access_count += 1


def _join_reflections(a: str | None, b: str | None) -> str | None:
    """去重后拼接，保持单 str 字段不变（接口约定 4.1）。"""
    if not a:
        return b
    if not b:
        return a
    parts = [p.strip() for p in a.split("；") if p.strip()]
    for part in b.split("；"):
        part = part.strip()
        if part and part not in parts:
            parts.append(part)
    return "；".join(parts)
