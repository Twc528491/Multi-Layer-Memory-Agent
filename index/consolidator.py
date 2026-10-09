"""Consolidator：堆 + LLM 总结规则的周期巩固（4.7）。负责：B"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ConsolidationReport:
    iteration: int
    before: int
    merged: int
    new_rules: int
    rejected_rules: int     # 被 validator 淘汰的规则数
    pruned: int
    after: int


class Consolidator:
    def importance(self, entry) -> float:
        """relevance × (0.2 + |outcome|) × (1 + ln(1 + access_count))"""
        raise NotImplementedError

    def run(self, system, iteration: int, summarizer, env_desc: str, validator) -> ConsolidationReport:
        raise NotImplementedError
