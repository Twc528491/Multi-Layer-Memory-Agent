"""WorkingStack 测试（架构文档 4.2）。负责：A

工作记忆：用 collections.deque 实现，保存**当前任务**进行中的内容，任务结束后整体出栈。

运行：python -m pytest tests/test_memory_working.py -v
"""
from __future__ import annotations

from memory.working import WorkingStack


def test_new_stack_is_empty():
    s = WorkingStack(capacity=3)
    assert len(s) == 0
    assert s.pop_all() == []


def test_push_and_len():
    s = WorkingStack(capacity=3)
    s.push("a")
    s.push("b")
    assert len(s) == 2


def test_pop_all_returns_in_push_order():
    """文档 4.2：pop_all「全部出栈，按压栈顺序返回」。"""
    s = WorkingStack(capacity=3)
    for x in ("a", "b", "c"):
        s.push(x)
    assert s.pop_all() == ["a", "b", "c"]


def test_pop_all_empties_stack():
    s = WorkingStack(capacity=3)
    s.push("a")
    s.push("b")
    s.pop_all()
    assert len(s) == 0
    assert s.pop_all() == []


def test_clear():
    s = WorkingStack(capacity=3)
    s.push("a")
    s.push("b")
    s.clear()
    assert len(s) == 0


def test_items_are_opaque():
    """文档 6.1：栈里每一项是什么由 C 决定，栈只负责存取，不解释内容。

    GSM8K 压一次尝试（dict），ALFWorld 压一步（观察和动作）。
    """
    s = WorkingStack(capacity=5)
    attempt = {"attempt": 1, "solution": "3+4=7", "correct": False, "reflection": None}
    s.push(attempt)
    assert s.pop_all() == [attempt]


def test_capacity_never_exceeded():
    """容量是硬上限（只做 ALFWorld 后为 50 步，见 config.ALFWORLD_MAX_STEPS）。

    已定：满了丢弃最旧的一条（deque(maxlen) 的标准行为），无需再和 C 确认。
    正常流程不会触发 —— C 的循环自己限步数，栈压不到溢出，这条路径只是防御。
    本测试只约束两条不变量：长度不超过容量，且保留下来的必须仍是
    按压栈顺序的一段连续序列。
    """
    cap = 3
    s = WorkingStack(capacity=cap)
    for i in range(10):
        s.push(i)

    assert len(s) == cap
    kept = s.pop_all()
    assert kept == list(range(kept[0], kept[0] + cap)), (
        f"保留下来的应是连续且按压栈顺序的一段，实际 {kept}"
    )


def test_capacity_one():
    s = WorkingStack(capacity=1)
    for i in range(5):
        s.push(i)
    kept = s.pop_all()
    assert len(kept) == 1
