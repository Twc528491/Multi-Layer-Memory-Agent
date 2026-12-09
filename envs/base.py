"""TaskEnv 接口（6.2）。环境相关的知识全部集中在这里的实现类中（6.1）。"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class Task:
    task_id: str
    text: str
    task_type: str            # 哈希表 key；含 "|" 时 A 同时登记粗 key
    keywords: list[str]
    meta: dict = field(default_factory=dict)


@dataclass
class StepResult:
    obs: str
    done: bool
    success: bool
    admissible_actions: list[str] = field(default_factory=list)


class TaskEnv(ABC):
    name: str = ""

    @abstractmethod
    def describe(self) -> str:
        """一句话环境描述，B 写进"总结规则"的提示词。"""

    @abstractmethod
    def reset(self, task_id: str) -> Task:
        ...

    @abstractmethod
    def step(self, action: str) -> StepResult:
        ...

    def check(self, answer: str) -> bool:
        """仅 GSM8K：和标准答案比对。"""
        raise NotImplementedError

    def relations(self) -> list[tuple[str, str, str]]:
        """本任务发现的概念关系 (a, b, 关系名)；没有就返回空列表。"""
        return []
