"""MemoryGraph：长期联想记忆（4.4）。负责：A（内部接口由 A 决定，以下方法仅为建议）

节点：经验、规则、概念；边：similar、fixed_by、derived_from、about、relation。
"""
from __future__ import annotations


class MemoryGraph:
    def add_node(self, node_id, kind: str) -> None:
        raise NotImplementedError

    def remove_node(self, node_id) -> None:
        raise NotImplementedError

    def add_edge(self, src, dst, edge_type: str, weight: float = 1.0) -> None:
        raise NotImplementedError

    def add_relation(self, a: str, b: str, name: str) -> None:
        """概念关系边，重复写入时权重 +1。"""
        raise NotImplementedError

    def neighbors(self, node_id, edge_type: str | None = None) -> list:
        raise NotImplementedError

    def redirect(self, old_id, new_id) -> None:
        """把 old_id 的边转接到 new_id（merge 时用）。"""
        raise NotImplementedError

    def export(self) -> dict:
        raise NotImplementedError
