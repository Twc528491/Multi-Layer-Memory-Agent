"""EpisodicTable 测试（架构文档 4.3）。负责：A

情景记忆哈希表：用 dict 实现，key 是任务类型，value 是这一类的经验 id 集合。
通用 key 规则：key 中含 "|" 时，同时登记 "|" 前面的粗 key；细 key 没命中时退回粗 key。

当前只做 ALFWorld，key 形如 "任务类型|目标物品"（heat|apple），粗 key 为 heat。
注意：粗 key 本身就是单级 key，所以下面「单级 key」那组测试仍然是粗 key 的底线，
不能因为不做 GSM8K 就删掉。

运行：python -m pytest tests/test_memory_episodic.py -v
"""
from __future__ import annotations

from memory.episodic import EpisodicTable


# ---------- 单级 key（粗 key 也走这条路径） ----------

def test_add_and_get():
    t = EpisodicTable()
    t.add("percent", 1)
    assert t.get("percent") == [1]


def test_many_ids_under_same_key():
    t = EpisodicTable()
    for eid in (1, 2, 3):
        t.add("percent", eid)
    assert set(t.get("percent")) == {1, 2, 3}


def test_get_unknown_key_returns_empty():
    t = EpisodicTable()
    assert t.get("nope") == []


def test_remove_one_of_many():
    t = EpisodicTable()
    t.add("percent", 1)
    t.add("percent", 2)
    t.remove("percent", 1)
    assert t.get("percent") == [2]


def test_remove_only_id():
    t = EpisodicTable()
    t.add("percent", 1)
    t.remove("percent", 1)
    assert t.get("percent") == []


def test_add_is_idempotent():
    """同一 (key, id) 重复登记不应产生重复项，否则 size() 和命中率都会算错。"""
    t = EpisodicTable()
    t.add("percent", 1)
    t.add("percent", 1)
    assert t.get("percent") == [1]


# ---------- 两级 key（ALFWorld） ----------

def test_fine_key_also_registers_coarse_key():
    t = EpisodicTable()
    t.add("heat|apple", 1)
    assert set(t.get("heat|apple")) == {1}
    assert set(t.get("heat")) == {1}, "粗细两级都要能查到"


def test_fine_key_miss_falls_back_to_coarse():
    """heat|pear 没登记过，应退回粗 key heat 的条目。"""
    t = EpisodicTable()
    t.add("heat|apple", 1)
    assert set(t.get("heat|pear")) == {1}


def test_two_objects_share_one_coarse_key():
    t = EpisodicTable()
    t.add("heat|apple", 1)
    t.add("heat|bread", 2)
    assert set(t.get("heat")) == {1, 2}
    assert set(t.get("heat|apple")) == {1}
    assert set(t.get("heat|bread")) == {2}


def test_remove_cleans_both_levels():
    """文档 4.7 第 5 条：删除要同步。细 key 删掉后，粗 key 里也不能残留。"""
    t = EpisodicTable()
    t.add("heat|apple", 1)
    t.remove("heat|apple", 1)
    assert t.get("heat|apple") == []
    assert t.get("heat") == []


def test_keys_lists_both_levels():
    t = EpisodicTable()
    t.add("heat|apple", 1)
    ks = set(t.keys())
    assert {"heat", "heat|apple"} <= ks


# ---------- 边界 ----------

def test_similarity_is_not_used_here():
    """哈希表只做精确查找；heat|apple 和 heat|bread 不因为前缀相同而互相命中。"""
    t = EpisodicTable()
    t.add("heat|apple", 1)
    t.add("heat|bread", 2)
    assert set(t.get("heat|apple")) == {1}
