"""Distributed memory primitives: VectorClock, PNCounter, and ORSet CRDTs."""
from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, Iterable, Literal, Set

ClockRelation = Literal["equal", "before", "after", "concurrent"]


class VectorClock:
    """Logical vector clock tracking causal ordering across agents."""

    def __init__(self, clocks: Dict[str, int] | None = None) -> None:
        self._clocks: Dict[str, int] = {
            str(k): int(v) for k, v in (clocks or {}).items() if int(v) > 0
        }

    def tick(self, agent_id: str) -> VectorClock:
        """Return a new VectorClock with agent_id incremented by 1."""
        nxt = dict(self._clocks)
        nxt[str(agent_id)] = nxt.get(str(agent_id), 0) + 1
        return VectorClock(nxt)

    def merge(self, other: VectorClock) -> VectorClock:
        """Return element-wise maximum of two vector clocks."""
        merged = dict(self._clocks)
        for agent_id, val in other._clocks.items():
            if val > merged.get(agent_id, 0):
                merged[agent_id] = val
        return VectorClock(merged)

    def compare(self, other: VectorClock) -> ClockRelation:
        """Compare causal order: equal, before (self < other), after (self > other), or concurrent."""
        keys = self._clocks.keys() | other._clocks.keys()
        has_less = False
        has_greater = False
        for key in keys:
            a = self._clocks.get(key, 0)
            b = other._clocks.get(key, 0)
            if a < b:
                has_less = True
            elif a > b:
                has_greater = True
            if has_less and has_greater:
                return "concurrent"
        if not has_less and not has_greater:
            return "equal"
        return "before" if has_less else "after"

    def copy(self) -> VectorClock:
        return VectorClock(self._clocks)

    def to_dict(self) -> Dict[str, int]:
        return dict(sorted(self._clocks.items()))

    @classmethod
    def from_dict(cls, data: Dict[str, int] | None) -> VectorClock:
        return cls(data)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, VectorClock):
            return NotImplemented
        return self._clocks == other._clocks

    def __repr__(self) -> str:
        return f"VectorClock({self.to_dict()})"


class PNCounter:
    """State-based Positive-Negative Counter CRDT for multi-agent evidence accumulation."""

    def __init__(
        self,
        pos: Dict[str, int] | None = None,
        neg: Dict[str, int] | None = None,
    ) -> None:
        self._pos: Dict[str, int] = {str(k): int(v) for k, v in (pos or {}).items() if int(v) > 0}
        self._neg: Dict[str, int] = {str(k): int(v) for k, v in (neg or {}).items() if int(v) > 0}

    def inc(self, agent_id: str, amount: int = 1) -> None:
        if isinstance(amount, bool) or not isinstance(amount, int) or amount < 0:
            raise ValueError("amount must be a non-negative integer")
        if amount == 0:
            return
        aid = str(agent_id)
        self._pos[aid] = self._pos.get(aid, 0) + amount

    def dec(self, agent_id: str, amount: int = 1) -> None:
        if isinstance(amount, bool) or not isinstance(amount, int) or amount < 0:
            raise ValueError("amount must be a non-negative integer")
        if amount == 0:
            return
        aid = str(agent_id)
        self._neg[aid] = self._neg.get(aid, 0) + amount

    @property
    def positive_total(self) -> int:
        return sum(self._pos.values())

    @property
    def negative_total(self) -> int:
        return sum(self._neg.values())

    @property
    def total(self) -> int:
        return self.positive_total + self.negative_total

    @property
    def value(self) -> int:
        return self.positive_total - self.negative_total

    @property
    def win_rate(self) -> float:
        tot = self.total
        return (self.positive_total / tot) if tot > 0 else 0.5

    def merge(self, other: PNCounter) -> PNCounter:
        """Lattice join: element-wise maximum over per-agent pos/neg vectors."""
        pos = dict(self._pos)
        for k, v in other._pos.items():
            if v > pos.get(k, 0):
                pos[k] = v
        neg = dict(self._neg)
        for k, v in other._neg.items():
            if v > neg.get(k, 0):
                neg[k] = v
        return PNCounter(pos, neg)

    def copy(self) -> PNCounter:
        return PNCounter(self._pos, self._neg)

    def to_dict(self) -> Dict[str, Dict[str, int]]:
        return {
            "pos": dict(sorted(self._pos.items())),
            "neg": dict(sorted(self._neg.items())),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Dict[str, int]] | None) -> PNCounter:
        data = data or {}
        return cls(data.get("pos"), data.get("neg"))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PNCounter):
            return NotImplemented
        return self._pos == other._pos and self._neg == other._neg

    def __repr__(self) -> str:
        return f"PNCounter(+{self.positive_total}/-{self.negative_total}, net={self.value})"


class ORSet:
    """State-based Observed-Remove Set CRDT for concurrent add/remove without lost updates."""

    def __init__(
        self,
        elements: Dict[Any, Set[str]] | None = None,
        tombstones: Iterable[str] | None = None,
    ) -> None:
        self._tombstones: Set[str] = {str(t) for t in (tombstones or ())}
        self._elements: Dict[Any, Set[str]] = {}
        if elements:
            for elem, tags in elements.items():
                live = {str(t) for t in tags} - self._tombstones
                if live:
                    self._elements[elem] = live

    def add(self, elem: Any, tag: str) -> None:
        tag_s = str(tag)
        if tag_s in self._tombstones:
            return
        self._elements.setdefault(elem, set()).add(tag_s)

    def remove(self, elem: Any) -> None:
        tags = self._elements.pop(elem, None)
        if tags:
            self._tombstones.update(tags)

    def values(self) -> Set[Any]:
        return set(self._elements.keys())

    def tags_for(self, elem: Any) -> Set[str]:
        return set(self._elements.get(elem, ()))

    def merge(self, other: ORSet) -> ORSet:
        """Commutative, associative, idempotent lattice join."""
        tombstones = self._tombstones | other._tombstones
        merged: Dict[Any, Set[str]] = {}
        for elem in self._elements.keys() | other._elements.keys():
            tags = (self._elements.get(elem, set()) | other._elements.get(elem, set())) - tombstones
            if tags:
                merged[elem] = tags
        return ORSet(merged, tombstones)

    def copy(self) -> ORSet:
        return ORSet(deepcopy(self._elements), set(self._tombstones))

    def __contains__(self, elem: object) -> bool:
        return elem in self._elements

    def __len__(self) -> int:
        return len(self._elements)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ORSet):
            return NotImplemented
        return self._elements == other._elements and self._tombstones == other._tombstones

    def to_dict(self) -> dict:
        return {
            "elements": {repr(k): sorted(v) for k, v in self._elements.items()},
            "tombstones": sorted(self._tombstones),
        }
