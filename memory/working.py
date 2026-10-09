"""WorkingStack：工作记忆（4.2），用 collections.deque 实现。负责：A（内部接口由 A 决定，以下方法仅为建议）"""
from __future__ import annotations


class WorkingStack:
    def __init__(self, capacity: int):
        raise NotImplementedError

    def push(self, item) -> None:
        raise NotImplementedError

    def pop_all(self) -> list:
        """全部出栈，按压栈顺序返回。"""
        raise NotImplementedError

    def clear(self) -> None:
        raise NotImplementedError

    def __len__(self) -> int:
        raise NotImplementedError
