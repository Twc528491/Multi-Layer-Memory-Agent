"""MemoryGraph 测试（架构文档 4.4）。负责：A

三类节点：经验、规则、概念（题型、物品、位置）
五类边：
  similar      经验 ↔ 经验   对称；写入时连向最相似的至多 3 条（余弦 ≥ 0.8）
  fixed_by     失败经验 → 成功经验
  derived_from 规则 → 经验
  about        经验 → 概念
  relation     概念 → 概念   权重累加，重复写入 +1

注：建边逻辑（找最相似、找同 key 失败经验）在 MemorySystem.end_task 里，
这里只测图本身。测试对 neighbors/export 的返回形状做了兼容处理，
避免替你把接口设计定死。

运行：python -m pytest tests/test_memory_graph.py -v
"""
from __future__ import annotations

from memory.graph import MemoryGraph


def _ids(items) -> list:
    """neighbors 返回 [id] 或 [(id, weight)] 都接受，统一成 id 列表。"""
    out = []
    for it in items:
        if isinstance(it, (tuple, list)):
            out.append(it[0])
        else:
            out.append(it)
    return out


def _node_ids(export: dict) -> set:
    """export()["nodes"] 里节点是 id 还是 dict 都接受。"""
    out = set()
    for n in export.get("nodes", []):
        out.add(n["id"] if isinstance(n, dict) else n)
    return out


# ---------- 节点 ----------

def test_new_graph_is_empty():
    g = MemoryGraph()
    assert _ids(g.neighbors(1)) == []
    assert _node_ids(g.export()) == set()


def test_add_nodes_of_three_kinds():
    g = MemoryGraph()
    g.add_node(1, "experience")
    g.add_node(2, "rule")
    g.add_node("apple", "concept")
    assert {1, 2, "apple"} <= _node_ids(g.export())


def test_neighbors_of_unknown_node_is_empty():
    g = MemoryGraph()
    assert _ids(g.neighbors(999)) == []


# ---------- 有向边 ----------

def test_derived_from_is_directed():
    """规则 → 经验：从规则能找到经验，反过来不行。"""
    g = MemoryGraph()
    g.add_node(10, "rule")
    g.add_node(1, "experience")
    g.add_edge(10, 1, "derived_from")

    assert _ids(g.neighbors(10, "derived_from")) == [1]
    assert _ids(g.neighbors(1, "derived_from")) == []


def test_fixed_by_is_directed():
    """失败经验 → 成功经验：找出「这类错误后来是怎么改对的」。"""
    g = MemoryGraph()
    g.add_node(1, "experience")
    g.add_node(2, "experience")
    g.add_edge(1, 2, "fixed_by")

    assert _ids(g.neighbors(1, "fixed_by")) == [2]
    assert _ids(g.neighbors(2, "fixed_by")) == []


def test_about_links_experience_to_concept():
    g = MemoryGraph()
    g.add_node(1, "experience")
    g.add_node("percent", "concept")
    g.add_edge(1, "percent", "about")
    assert _ids(g.neighbors(1, "about")) == ["percent"]


# ---------- 对称边 ----------

def test_similar_is_symmetric():
    """文档 4.4：「经验 ↔ 经验」，双向可达，否则 1 跳扩展会漏。"""
    g = MemoryGraph()
    g.add_node(1, "experience")
    g.add_node(2, "experience")
    g.add_edge(1, 2, "similar")

    assert _ids(g.neighbors(1, "similar")) == [2]
    assert _ids(g.neighbors(2, "similar")) == [1], "similar 必须双向"


# ---------- 过滤 ----------

def test_neighbors_filtered_by_edge_type():
    g = MemoryGraph()
    g.add_node(1, "experience")
    g.add_node(2, "experience")
    g.add_node("speed", "concept")
    g.add_edge(1, 2, "similar")
    g.add_edge(1, "speed", "about")

    assert _ids(g.neighbors(1)) == [2, "speed"] or set(_ids(g.neighbors(1))) == {2, "speed"}
    assert _ids(g.neighbors(1, "similar")) == [2]
    assert _ids(g.neighbors(1, "about")) == ["speed"]


def test_no_duplicate_neighbors():
    g = MemoryGraph()
    g.add_node(1, "experience")
    g.add_node(2, "experience")
    g.add_edge(1, 2, "similar")
    g.add_edge(1, 2, "similar")
    assert _ids(g.neighbors(1, "similar")) == [2]


# ---------- 概念关系：权重累加 ----------

def test_add_relation_weight_increments():
    """文档 4.4：relation 重复写入时权重 +1；邻居不应重复出现。"""
    g = MemoryGraph()
    g.add_relation("apple", "countertop", "found_at")
    g.add_relation("apple", "countertop", "found_at")

    assert _ids(g.neighbors("apple", "relation")) == ["countertop"]

    edges = [e for e in g.export().get("edges", [])
             if {e.get("src"), e.get("dst")} == {"apple", "countertop"}]
    assert edges, "export 里应能看到这条 relation 边"
    assert max(e.get("weight", 0) for e in edges) == 2, "重复写入两次后权重应为 2"


def test_add_relation_creates_concept_nodes():
    """关系两端的物品/位置应当自动成为概念节点，不需要调用方先 add_node。"""
    g = MemoryGraph()
    g.add_relation("apple", "fridge", "found_at")
    assert {"apple", "fridge"} <= _node_ids(g.export())


# ---------- 删除与重定向 ----------

def test_remove_node_drops_incident_edges():
    g = MemoryGraph()
    g.add_node(1, "experience")
    g.add_node(2, "experience")
    g.add_node(3, "experience")
    g.add_edge(1, 2, "similar")
    g.add_edge(1, 3, "similar")

    g.remove_node(1, )

    assert _ids(g.neighbors(2, "similar")) == []
    assert _ids(g.neighbors(3, "similar")) == []
    assert 1 not in _node_ids(g.export())


def test_redirect_moves_edges_to_new_node():
    """merge 时用：把 old 的边转接到 new（4.7 合并去重）。"""
    g = MemoryGraph()
    g.add_node(1, "experience")
    g.add_node(2, "experience")
    g.add_node(3, "experience")
    g.add_edge(2, 1, "similar")
    g.add_edge(1, 3, "similar")

    g.redirect(1, 2)

    assert set(_ids(g.neighbors(2, "similar"))) == {3}
    assert _ids(g.neighbors(3, "similar")) == [2], "反向边也要转接"
    assert 1 not in _node_ids(g.export())


# ---------- 导出 ----------

def test_export_shape():
    """文档 6.2：export_graph 供仪表盘使用；8.3 的 graph.json 就是它的快照。"""
    g = MemoryGraph()
    g.add_node(1, "experience")
    g.add_node(2, "experience")
    g.add_edge(1, 2, "similar")

    export = g.export()
    assert isinstance(export, dict)
    assert {"nodes", "edges"} <= set(export)
    edge = export["edges"][0]
    assert {"src", "dst", "type"} <= set(edge)
