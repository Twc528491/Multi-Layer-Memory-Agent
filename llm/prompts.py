"""提示词模板（5.3）。

结构：[系统说明] [相关规则] [相似经验] [位置提示] [当前任务]
总长度超过 PROMPT_MAX_TOKENS 时依次删减：最早的历史步、相似经验、规则。
"""
from __future__ import annotations

from typing import Sequence

import config

GSM8K_SYSTEM = (
    "You are solving a grade-school math word problem. Think step by step, "
    "then write the final numeric answer on the last line in the form \"#### <number>\"."
)

GSM8K_REFLECT_SYSTEM = (
    "Your solution to the math problem below was checked and found to be WRONG. "
    "In one sentence, state the most likely mistake and how to avoid it. "
    "Do not solve the problem again."
)


def estimate_tokens(text: str) -> int:
    """粗略估计（英文约 4 字符 / token），只用于控制提示词长度。"""
    return len(text) // 4 + 1


def format_rules(rules: Sequence) -> str:
    return "\n".join(f"- {r.content}" for r in rules)


def format_experience(e) -> str:
    if e.outcome > 0:
        return f"Problem: {e.task_text}\nSolution: {e.content}"
    return f"Problem: {e.task_text}\nMistake to avoid: {e.reflection or 'the previous attempt failed.'}"


def build_messages(system: str, current: str, rules: Sequence = (), experiences: Sequence = (),
                   hints: Sequence[str] = (), history: Sequence[str] = (),
                   max_tokens: int = config.PROMPT_MAX_TOKENS) -> list[dict]:
    """rules、experiences 为 MemoryEntry（只用 content、task_text、outcome、reflection 字段）；
    history 为 ALFWorld 的历史步，按时间顺序。"""
    rules = list(rules)[:config.PROMPT_MAX_RULES]
    experiences = list(experiences)[:config.PROMPT_MAX_EXPERIENCES]
    history = list(history)[-config.ALFWORLD_HISTORY_STEPS:]

    def render() -> str:
        parts = []
        if rules:
            parts.append("[Rules learned from past tasks]\n" + format_rules(rules))
        if experiences:
            parts.append("[Similar past tasks]\n" + "\n\n".join(map(format_experience, experiences)))
        if hints:
            parts.append("[Hints]\n" + "\n".join(f"- {h}" for h in hints))
        if history:
            parts.append("[Recent steps]\n" + "\n".join(history))
        parts.append("[Current task]\n" + current)
        return "\n\n".join(parts)

    budget = max_tokens - estimate_tokens(system)
    user = render()
    for pool in (history, experiences, rules):   # 删减顺序；history 删最早的，其余删排在最后的
        while pool and estimate_tokens(user) > budget:
            pool.pop(0 if pool is history else -1)
            user = render()
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def gsm8k_retry_note(previous: str, reflection: str) -> str:
    return (f"\n\n[Your previous attempt was wrong]\n{previous}\n"
            f"[Reflection]\n{reflection}\nSolve the problem again, avoiding that mistake.")


def gsm8k_reflect_messages(question: str, wrong_solution: str) -> list[dict]:
    # 只告诉模型做错了，不给标准答案，否则"反思后做对"就失去意义
    return [{"role": "system", "content": GSM8K_REFLECT_SYSTEM},
            {"role": "user", "content": f"Problem: {question}\n\nYour solution:\n{wrong_solution}"}]
