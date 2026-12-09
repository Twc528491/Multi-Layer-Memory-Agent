"""MemorySystem：记忆系统总入口（6.2），Agent 只调用这一层。负责：A"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from contextlib import contextmanager
from copy import deepcopy
import json
from typing import Callable

import numpy as np

import config
from index.consolidator import Consolidator
from index.cached_embedder import CachedEmbedder
from index.knn import CosineKNN
from index.lsh import CosineLSH
from index.trie import Trie


def _make_vector_index(cfg):
    """根据配置构建向量索引：USE_LSH=True 时使用 CosineLSH，否则使用精确 CosineKNN。"""
    if getattr(cfg, "USE_LSH", False):
        return CosineLSH(
            num_tables=getattr(cfg, "LSH_NUM_TABLES", 16),
            hash_bits=getattr(cfg, "LSH_HASH_BITS", 10),
            seed=getattr(cfg, "SEED", 0),
            multi_probe=getattr(cfg, "LSH_MULTI_PROBE", True),
        )
    return CosineKNN()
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
        self._embedder = embedder if isinstance(embedder, CachedEmbedder) else CachedEmbedder(embedder)
        self._summarizer = summarizer
        self._env_name = env_name
        self._knn = knn if knn is not None else _make_vector_index(cfg)
        self._trie = trie if trie is not None else Trie()
        self._consolidator = consolidator if consolidator is not None else Consolidator(cfg=cfg)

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
        if self._frozen:
            return
        self._stack.clear()
        self._hits.clear()
        self._current_task = task

    def push(self, item) -> None:
        if not self._frozen:
            self._stack.push(item)

    def end_task(self, outcome: float, content: str, reflection: str | None = None):
        """整体出栈，写入哈希表、图、索引；更新本任务命中条目的 relevance 和 access_count。"""
        if self._frozen:
            self._reset_task()
            return None
        task = self._current_task
        if task is None:
            raise RuntimeError("end_task 之前必须先调用 begin_task")
        self._stack.pop_all()               # 整体出栈（文档 4.2）

        embedding = self._embedder.embed([task.text])[0]
        self._task_count += 1
        entry = MemoryEntry(
            entry_id=self._next_id, kind="experience", env=self._env_name,
            task_id=getattr(task, "task_id", None),
            task_text=task.text, task_type=task.task_type,
            embedding=embedding,
            relevance=self._cfg.RELEVANCE_INIT,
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
        self._require_writable()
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

        coarse = task.task_type.split("|", 1)[0]

        def rank_key(e: MemoryEntry):
            tier = (2 if e.task_type == task.task_type
                    else 1 if e.task_type.split("|", 1)[0] == coarse
                    else 0)
            sim = sims.get(e.entry_id)
            if sim is None:
                sim = _cosine(query, e.embedding)
            return (tier, sim, e.relevance)

        ranked = sorted(candidates.values(), key=rank_key, reverse=True)
        experiences = ranked[:k]

        rules: list[MemoryEntry] = []
        if self._cfg.USE_RULES and self._cfg.USE_GRAPH_HOP:
            selected = {e.entry_id for e in experiences
                        if e.task_type.split("|", 1)[0] == coarse}
            task_keys = {task.task_type, coarse}
            matched = []
            for rule in self.entries("rule"):
                sources = self._graph.neighbors(rule.entry_id, "derived_from")
                about = set(self._graph.neighbors(rule.entry_id, "about"))
                if any(src in selected for src in sources) or (about & task_keys):
                    matched.append(rule)
            matched.sort(key=lambda r: (-r.relevance, r.entry_id))
            rules = matched[: self._cfg.PROMPT_MAX_RULES]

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

    def mark_used(self, entry_ids) -> None:
        """由 Agent 回传实际进入提示词的条目 ID，覆盖本局默认命中集。"""
        if self._current_task is not None and not self._frozen:
            self._hits = {eid for eid in entry_ids if eid in self._entries}

    def search_keyword(self, word: str, prefix: bool = False) -> list[MemoryEntry]:
        ids = self._trie.prefix_search(word) if prefix else self._trie.search(word)
        return [self._entries[i] for i in sorted(ids) if i in self._entries]

    def consolidate(self, iteration: int, env_desc: str, validator: Validator):
        """返回 ConsolidationReport。"""
        self._require_writable()
        return self._consolidator.run(self, iteration, self._summarizer, env_desc, validator)

    def remove(self, entry_id: int) -> None:
        """从所有结构中同步删除（文档 4.7 第 5 条）。"""
        self._require_writable()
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

    @property
    def frozen(self) -> bool:
        return self._frozen

    @contextmanager
    def read_only(self):
        previous = self._frozen
        self.freeze(True)
        try:
            yield self
        finally:
            self.freeze(previous)

    def _require_writable(self):
        if self._frozen:
            raise RuntimeError("memory is frozen")

    def export_state(self) -> dict:
        """任务边界快照：包含来源历史与巩固进度，索引由 entries 重建。"""
        if self._current_task is not None:
            raise RuntimeError("save memory only between tasks")
        return deepcopy({
            "version": 1, "env": self._env_name,
            "embedding_identity": list(self._embedder.cache_key),
            "entries": [asdict(e) for e in self.entries()],
            "graph": self.export_graph(),
            "next_id": self._next_id, "task_count": self._task_count,
            "merged_task_ids": {str(k): v for k, v in self._merged_task_ids.items()},
            "consolidator": self._consolidator.export_state(),
        })

    def restore_state(self, state: dict) -> None:
        """恢复同一 embedding 配置的快照，不调用模型重算向量。"""
        self._require_writable()
        if state.get("version") != 1 or state.get("env") != self._env_name:
            raise ValueError("incompatible memory snapshot")
        if json.dumps(state["embedding_identity"]) != json.dumps(self._embedder.cache_key):
            raise ValueError("embedding model/dimensions do not match snapshot")
        entries = [MemoryEntry(**deepcopy(e)) for e in state["entries"]]
        # 先构造成功再替换当前记忆，避免错误快照把内存清空。
        knn, trie, episodic = _make_vector_index(self._cfg), Trie(), EpisodicTable()
        for entry in entries:
            if entry.kind == "experience":
                knn.insert(entry)
                episodic.add(entry.task_type, entry.entry_id)
                for word in entry.keywords:
                    trie.insert(word, entry.entry_id)
        graph = MemoryGraph.from_export(state["graph"])
        consolidator = Consolidator(cfg=self._cfg)
        consolidator.restore_state(state["consolidator"])
        self._entries = {e.entry_id: e for e in entries}
        self._knn, self._trie, self._episodic, self._graph = knn, trie, episodic, graph
        self._consolidator = consolidator
        self._next_id, self._task_count = state["next_id"], state["task_count"]
        self._merged_task_ids = {int(k): list(v) for k, v in state["merged_task_ids"].items()}
        self._reset_task()

    def import_entry(self, entry: MemoryEntry) -> MemoryEntry | None:
        """从共享知识图谱导入一条记忆（如规则或经验），已存在相同语义条目时幂等跳过。"""
        self._require_writable()
        sig = (entry.kind, entry.task_id, entry.task_type, entry.content)
        for existing in self._entries.values():
            if (existing.kind, existing.task_id, existing.task_type, existing.content) == sig:
                return None
        copied = deepcopy(entry)
        copied.entry_id = self._next_id
        self._next_id += 1
        self._entries[copied.entry_id] = copied
        if copied.kind == "experience":
            self._episodic.add(copied.task_type, copied.entry_id)
            self._link_experience(copied)
        else:
            self._graph.add_node(copied.entry_id, copied.kind)
            self._graph.add_node(copied.task_type, "concept")
            self._graph.add_edge(copied.entry_id, copied.task_type, "about")
        return copied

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
        self._require_writable()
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
            keep.source_ids = list(dict.fromkeys([*keep.source_ids, did, *drop.source_ids]))
            original_tasks = ([drop.task_id] if drop.task_id is not None else [])
            tasks[:] = list(dict.fromkeys([*tasks, *original_tasks,
                                           *self._merged_task_ids.get(did, [])]))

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
        self._require_writable()
        sources = [self._entries[i] for i in source_ids if i in self._entries]
        outcome = sum(s.outcome for s in sources) / len(sources) if sources else 0.0

        rule = MemoryEntry(
            entry_id=self._next_id, kind="rule",
            env=sources[0].env if sources else self._env_name,
            task_id=None, task_text=text, task_type=task_type,
            embedding=self._embedder.embed([text])[0],
            content=text, outcome=outcome, keywords=[], relevance=self._cfg.RELEVANCE_INIT,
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
        self._require_writable()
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
        for eid, sim in self._knn.knn(entry.embedding, self._cfg.SIMILAR_EDGE_MAX):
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


def _cosine(a, b) -> float:
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    if va.ndim != 1 or vb.ndim != 1 or va.size == 0 or va.size != vb.size:
        return -1.0
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na == 0.0 or nb == 0.0:
        return -1.0
    return float(np.clip(np.dot(va, vb) / (na * nb), -1.0, 1.0))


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
