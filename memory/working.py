"""WorkingStack：工作记忆（4.2），用 collections.deque 实现。负责：A（内部接口由 A 决定，以下方法仅为建议）"""
from __future__ import annotations
from collections import deque

class WorkingStack:
    def __init__(self, capacity: int):
        self.items = deque(maxlen=capacity)

    def push(self, item) -> None:
        self.items.append(item)

    def pop_all(self) -> list:
        """全部出栈，按压栈顺序返回。"""
        items = list(self.items)
        self.items.clear()
        return items

    def clear(self) -> None:
        self.items.clear()

    def __len__(self) -> int:
        return len(self.items)
