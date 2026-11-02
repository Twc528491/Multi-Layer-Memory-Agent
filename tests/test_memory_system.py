"""MemorySystem 测试（架构文档 6.2）。负责：A

用 tests/fakes_memory.py 的假组件，不依赖 B 的 kNN/Trie/Consolidator 实现。
运行：python -m pytest tests/test_memory_system.py -v
"""
from __future__ import annotations

import pytest

from envs.base import Task
from memory.system import MemorySystem
from tests.fakes_memory import FakeConsolidator, FakeEmbedder, FakeKNN, FakeTrie


def make_system(table=None):
    emb = FakeEmbedder(table or {"aa": [1.0, 0.0], "bb": [0.0, 1.0]})
    knn, trie, cons = FakeKNN(), FakeTrie(), FakeConsolidator()
    system = MemorySystem(embedder=emb, summarizer=None, knn=knn, trie=trie, consolidator=cons)
    return system, emb, knn, trie, cons


def task(text, task_type="heat|apple", keywords=("apple",), task_id="t"):
    return Task(task_id=task_id, text=text, task_type=task_type, keywords=list(keywords))


def edge_list(system, src=None, etype=None):
    return [e for e in system.export_graph()["edges"]
            if (src is None or e["src"] == src) and (etype is None or e["type"] == etype)]


# ---------- 基本流程 ----------

def test_new_system_is_empty():
    system, *_ = make_system()
    assert system.size() == {"experiences": 0, "rules": 0, "keys": 0}
    assert system.entries() == []
    assert system.get(0) is None


def test_end_task_without_begin_raises():
    system, *_ = make_system()
    with pytest.raises(RuntimeError):
        system.end_task(1.0, "content")


def test_creates_experience_entry():
    system, *_ = make_system()
    system.begin_task(task("aa"))
    system.push({"attempt": 1})
    entry = system.end_task(1.0, "content", reflection="算错了")

    assert entry.entry_id == 0
    assert entry.kind == "experience"
    assert entry.env == "alfworld"
    assert entry.task_text == "aa"
    assert entry.task_type == "heat|apple"
    assert entry.embedding == [1.0, 0.0]
    assert entry.outcome == 1.0
    assert entry.reflection == "算错了"
    assert entry.keywords == ["apple"]
    assert entry.created_at == 1


def test_writes_hash_table_both_levels():
    system, *_ = make_system()
    system.begin_task(task("aa"))
    system.end_task(1.0, "content")

    assert [e.entry_id for e in system.entries_by_key("heat|apple")] == [0]
    assert [e.entry_id for e in system.entries_by_key("heat")] == [0]
    assert system.size()["keys"] == 2


def test_about_edges_to_concepts():
    system, *_ = make_system()
    system.begin_task(task("aa"))
    system.end_task(1.0, "content")

    targets = {e["dst"] for e in edge_list(system, src=0, etype="about")}
    assert targets == {"heat|apple", "apple"}


def test_similar_edge_between_close_vectors():
    system, *_ = make_system({"aa": [1.0, 0.0], "ab": [0.99, 0.14]})
    system.begin_task(task("aa"))
    system.end_task(1.0, "ok")
    system.begin_task(task("ab", task_type="heat|bread"))
    system.end_task(1.0, "ok")

    assert 1 in {e["dst"] for e in edge_list(system, src=0, etype="similar")}
    assert 0 in {e["dst"] for e in edge_list(system, src=1, etype="similar")}


def test_fixed_by_from_failure_to_success():
    system, *_ = make_system()
    system.begin_task(task("aa"))
    system.end_task(-1.0, "fail")
    system.begin_task(task("bb"))
    system.end_task(1.0, "ok")

    assert {e["dst"] for e in edge_list(system, src=0, etype="fixed_by")} == {1}


# ---------- 检索 ----------

def test_retrieve_prefers_similar_experience():
    system, *_ = make_system()
    system.begin_task(task("aa", task_type="heat|apple"))
    system.end_task(1.0, "ok")
    system.begin_task(task("bb", task_type="heat|bread"))
    system.end_task(1.0, "ok")

    query = task("aa", task_type="heat|apple")
    system.begin_task(query)
    result = system.retrieve(query, k=2)

    assert result.experiences[0].entry_id == 0


def test_retrieve_updates_relevance_and_access_count():
    system, *_ = make_system()
    system.begin_task(task("aa"))
    system.end_task(1.0, "ok")

    query = task("aa")
    system.begin_task(query)
    system.retrieve(query, k=1)
    system.end_task(1.0, "ok")

    old = system.get(0)
    assert old.relevance == pytest.approx(1.1)
    assert old.access_count == 1


def test_retrieve_records_nothing_when_frozen():
    system, *_ = make_system()
    system.begin_task(task("aa"))
    system.end_task(1.0, "ok")

    system.freeze()
    query = task("aa")
    system.begin_task(query)
    system.retrieve(query, k=1)

    assert system.get(0).access_count == 0


def test_search_keyword_exact_and_prefix():
    system, *_ = make_system()
    system.begin_task(task("aa"))
    system.end_task(1.0, "ok")

    assert [e.entry_id for e in system.search_keyword("apple")] == [0]
    assert [e.entry_id for e in system.search_keyword("app", prefix=True)] == [0]


# ---------- 只读与删除 ----------

def test_freeze_blocks_write():
    system, *_ = make_system()
    system.freeze()
    system.begin_task(task("aa"))

    assert system.end_task(1.0, "ok") is None
    assert system.size()["experiences"] == 0


def test_remove_cleans_every_structure():
    system, emb, knn, trie, cons = make_system()
    system.begin_task(task("aa"))
    system.end_task(1.0, "ok")

    system.remove(0)

    assert system.size() == {"experiences": 0, "rules": 0, "keys": 0}
    assert knn.items == {}
    assert trie.data == {}
    assert 0 not in {n["id"] for n in system.export_graph()["nodes"]}
    assert system.export_graph()["edges"] == []


# ---------- 合并 ----------

def test_merge_combines_fields():
    system, *_ = make_system()
    system.begin_task(task("aa", task_id="t1"))
    system.end_task(1.0, "ok", reflection="r1")
    system.begin_task(task("bb", task_id="t2"))
    system.end_task(0.5, "ok", reflection="r2")

    keep = system.get(0)
    drop = system.get(1)
    keep.access_count = 1
    drop.access_count = 3
    rel_keep, rel_drop = keep.relevance, drop.relevance

    system.merge(0, [1])

    merged = system.get(0)
    assert system.size()["experiences"] == 1
    assert merged.access_count == 4
    assert merged.relevance == pytest.approx(max(rel_keep, rel_drop))
    assert "r1" in merged.reflection and "r2" in merged.reflection
    assert merged.source_ids == [1]
    assert "t2" in system.merged_task_ids(0)
    assert system.get(1) is None
    assert [e.entry_id for e in system.entries_by_key("heat")] == [0]


def test_merge_redirects_graph_edges():
    system, *_ = make_system({"aa": [1.0, 0.0], "ab": [1.0, 0.0], "ac": [1.0, 0.0]})
    for text in ("aa", "ab", "ac"):
        system.begin_task(task(text))
        system.end_task(1.0, "ok")

    system.merge(0, [1])

    neighbours = {e["dst"] for e in edge_list(system, src=2, etype="similar")}
    assert 1 not in neighbours


# ---------- 规则 ----------

def test_add_rule_averages_outcome_and_links_sources():
    system, *_ = make_system()
    system.begin_task(task("aa"))
    system.end_task(1.0, "ok")
    system.begin_task(task("bb", task_id="t2"))
    system.end_task(-1.0, "fail")

    rule = system.add_rule("先查台面", "heat|apple", [0, 1])

    assert rule.kind == "rule"
    assert rule.task_id is None
    assert rule.outcome == pytest.approx(0.0)
    assert rule.source_ids == [0, 1]
    assert rule.embedding, "规则向量由 A 生成"
    assert {e["dst"] for e in edge_list(system, src=rule.entry_id, etype="derived_from")} == {0, 1}


def test_rule_not_in_indexes():
    system, emb, knn, trie, cons = make_system()
    system.begin_task(task("aa"))
    system.end_task(1.0, "ok")
    rule = system.add_rule("先查台面", "heat|apple", [0])

    assert rule.entry_id not in knn.items
    assert rule.entry_id not in {i for ids in trie.data.values() for i in ids}
    assert [e.entry_id for e in system.entries_by_key("heat|apple")] == [0]
    assert system.size()["rules"] == 1


# ---------- 其他 ----------

def test_consolidate_delegates_to_consolidator():
    system, emb, knn, trie, cons = make_system()
    sentinel = object()
    cons.report = sentinel
    validator = lambda text, sources: True

    assert system.consolidate(50, "家事模拟环境", validator) is sentinel
    assert cons.runs[0]["iteration"] == 50
    assert cons.runs[0]["validator"] is validator
