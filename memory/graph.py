"""MemoryGraph：长期联想记忆（4.4）。负责：A（内部接口由 A 决定，以下方法仅为建议）

节点：经验、规则、概念；边：similar、fixed_by、derived_from、about、relation。
"""
from __future__ import annotations

# 对称边：塞一次，双向可见。其余四类都只朝一个方向。
SYMMETRIC_EDGES = frozenset({"similar"})


class MemoryGraph:
    def __init__(self):
        self._kind: dict = {}     # node_id -> "experience" / "rule" / "concept"
        self._adj: dict = {}      # node_id -> {edge_type -> {neighbor: weight}}
        self._labels: dict = {}   # (src, dst) -> 关系名，只有 relation 用

    # ---------- 节点 ----------

    def add_node(self, node_id, kind: str) -> None:
        self._kind[node_id] = kind
        self._adj.setdefault(node_id, {})

    def remove_node(self, node_id) -> None:
        if node_id not in self._adj and node_id not in self._kind:
            return
        self._kind.pop(node_id, None)
        self._adj.pop(node_id, None)                     # 自己的出边
        for edges in self._adj.values():                 # 别人指向它的入边
            for edge_type in list(edges):
                edges[edge_type].pop(node_id, None)
                if not edges[edge_type]:
                    del edges[edge_type]
        for pair in [p for p in self._labels if node_id in p]:
            del self._labels[pair]

    # ---------- 边 ----------

    def add_edge(self, src, dst, edge_type: str, weight: float = 1.0) -> None:
        self._link(src, dst, edge_type, weight)
        if edge_type in SYMMETRIC_EDGES:
            self._link(dst, src, edge_type, weight)

    def add_relation(self, a: str, b: str, name: str) -> None:
        """概念关系边，重复写入时权重 +1。关系名存 _labels，供导出和调试。"""
        self.add_node(a, "concept")
        self.add_node(b, "concept")
        bucket = self._adj[a].setdefault("relation", {})
        bucket[b] = bucket.get(b, 0.0) + 1.0
        self._labels[(a, b)] = name

    def neighbors(self, node_id, edge_type: str | None = None) -> list:
        edges = self._adj.get(node_id, {})
        if edge_type is not None:
            return list(edges.get(edge_type, {}))
        out = []
        for bucket in edges.values():
            out.extend(bucket)
        return out

    def redirect(self, old_id, new_id) -> None:
        """把 old_id 的边转接到 new_id（merge 时用）。指向自己的自环会被丢弃。"""
        if old_id == new_id:
            return
        kind = self._kind.get(new_id) or self._kind.get(old_id, "concept")
        self.add_node(new_id, kind)

        # ① 出边：old 的邻居现在归 new
        for edge_type, bucket in list(self._adj.get(old_id, {}).items()):
            for dst, weight in list(bucket.items()):
                if dst == new_id:          # 搬家后变成自环，丢掉
                    continue
                self._link(new_id, dst, edge_type, weight)
                if edge_type in SYMMETRIC_EDGES:
                    self._link(dst, new_id, edge_type, weight)

        # ② 入边：指向 old 的改指 new
        for src, edges in list(self._adj.items()):
            if src == old_id:
                continue
            for edge_type, bucket in list(edges.items()):
                if old_id not in bucket:
                    continue
                weight = bucket.pop(old_id)
                if src == new_id:          # 自家指向自家，同样丢弃
                    continue
                bucket[new_id] = weight
                if edge_type in SYMMETRIC_EDGES:
                    self._link(new_id, src, edge_type, weight)

        self.remove_node(old_id)

    def export(self) -> dict:
        edges = []
        for src, buckets in self._adj.items():
            for edge_type, bucket in buckets.items():
                for dst, weight in bucket.items():
                    edge = {"src": src, "dst": dst, "type": edge_type, "weight": weight}
                    label = self._labels.get((src, dst))
                    if label is not None:
                        edge["label"] = label
                    edges.append(edge)
        nodes = [{"id": n, "kind": k} for n, k in self._kind.items()]
        return {"nodes": nodes, "edges": edges}

    # ---------- 内部 ----------

    def _link(self, src, dst, edge_type: str, weight: float) -> None:
        self._adj.setdefault(src, {}).setdefault(edge_type, {})[dst] = weight

    @classmethod
    def from_export(cls, state: dict):
        graph = cls()
        for node in state["nodes"]:
            graph.add_node(node["id"], node["kind"])
        for edge in state["edges"]:
            graph._link(edge["src"], edge["dst"], edge["type"], edge["weight"])
            if "label" in edge:
                graph._labels[edge["src"], edge["dst"]] = edge["label"]
        return graph
