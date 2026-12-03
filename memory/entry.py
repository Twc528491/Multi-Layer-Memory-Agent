"""MemoryEntry（4.1）。字段由三人共同定稿，改动先在群里说明。"""
from __future__ import annotations

from dataclasses import dataclass, field

import config


@dataclass
class MemoryEntry:
    entry_id: int
    kind: str                       # "experience" 或 "rule"
    env: str                        # "gsm8k" 或 "alfworld"
    task_id: str | None             # 规则条目为 None
    task_text: str                  # context
    task_type: str                  # 哈希表 key
    embedding: list[float]          # config.EMBED_DIM 维，已归一化
    content: str                    # action：解题过程、动作轨迹或规则文本
    outcome: float                  # −1 ~ +1
    reflection: str | None = None
    relevance: float = config.RELEVANCE_INIT
    keywords: list[str] = field(default_factory=list)
    access_count: int = 0
    source_ids: list[int] = field(default_factory=list)
    created_at: int = 0             # 写入时是第几个任务
