"""提示词模板（5.3）。

结构：[系统说明] [相关规则] [相似经验] [位置提示] [当前任务]
总长度超过 PROMPT_MAX_TOKENS 时依次删减：最早的历史步、相似经验、规则。
"""
from __future__ import annotations

import difflib
import re
from typing import Callable, Sequence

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
                   hints: Sequence[str] = (), history: Sequence[str] = (), working: str = "",
                   max_tokens: int = config.PROMPT_MAX_TOKENS,
                   max_experiences: int = config.PROMPT_MAX_EXPERIENCES,
                   experience_fmt: Callable = format_experience) -> list[dict]:
    """rules、experiences 为 MemoryEntry（只用 content、task_text、outcome、reflection 字段）；
    history 为 ALFWorld 的历史步，按时间顺序；working 为结构化工作记忆（已查过 / 未查过的位置），不参与删减。"""
    rules = list(rules)[:config.PROMPT_MAX_RULES]
    experiences = list(experiences)[:max_experiences]
    history = list(history)[-config.ALFWORLD_HISTORY_STEPS:]

    def render() -> str:
        parts = []
        if rules:
            parts.append("[Rules learned from past tasks]\n" + format_rules(rules))
        if experiences:
            parts.append("[Similar past tasks]\n" + "\n\n".join(map(experience_fmt, experiences)))
        if hints:
            parts.append("[Hints]\n" + "\n".join(f"- {h}" for h in hints))
        if working:
            parts.append("[Explored so far]\n" + working)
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


# ---------- ALFWorld（5.2） ----------

ALFWORLD_ACTION_RULES = (
    "You are an agent in a text-based household environment. Complete the task by issuing "
    "one command per turn, chosen exactly from the list of available commands. Containers such "
    "as fridges, drawers and cabinets must be opened before you can see or take what is inside."
)

ALFWORLD_SYSTEM = ALFWORLD_ACTION_RULES + (
    " You may first write one short sentence starting with \"Think:\". Then write the command on the "
    "last line in the form \"Action: <command>\"."
)

ALFWORLD_REFLECT_SYSTEM = (
    "You did not complete the household task below. Given your actions, state in one sentence "
    "the main reason you failed and what to do differently next time in a similar task."
)

# 输出里没有 "Action:"（多半是 Think 写太长被截断）时补问一次
ALFWORLD_ACTION_ONLY = "Reply with only one line: \"Action: <command>\", using a command from the list."

# Task-understanding pilot. Reuse only household/task constraints, not the conflicting
# Think/Action response-format instruction used by condition A.
ALFWORLD_TASK_MEMORY_SYSTEM = ALFWORLD_ACTION_RULES + (
    "\n\nReturn only one JSON object in this exact shape, with no markdown, Think text, "
    "Action prefix, or other surrounding text:\n"
    "{\"goal\":\"...\",\"subgoals\":[\"...\"],"
    "\"current_subgoal\":\"...\",\"facts\":{},\"unknowns\":[\"...\"],"
    "\"action\":\"...\"}\n"
    "Types: goal, current_subgoal, action and each unknown are strings; subgoals is an ordered "
    "array of strings; facts is an object mapping a short fact name to an object with a string "
    "value and integer evidence_step."
    "The first decision must set the goal, ordered subgoals, active current_subgoal, tracked "
    "facts and unknowns; every later decision updates that same state and chooses its action "
    "in this one response. Facts must be based only on task instructions or environment "
    "feedback already shown. Never record an attempted action as successful before feedback "
    "confirms it. The initial observation has index 0; each later environment response "
    "increments the index. Every evidence_step must be no greater than the current observation "
    "index. Keep uncertain information in unknowns, and keep the complete JSON within "
    "1200 characters. Choose exactly one command from the available list per turn."
)

ALFWORLD_REVISION_SYSTEM = (
    "You maintain a short task plan for a text-based household agent that appears stuck. "
    "Use only the task instructions and environment feedback already shown. Never turn an "
    "attempted action into a fact until its feedback confirms it. The initial observation is "
    "step 0; cite only evidence steps no greater than the current observation step. Return "
    "only one JSON object with keys missing_information (string), goal (string), subgoals "
    "(ordered string array), current_subgoal (one listed string), facts (object mapping short "
    "names to objects with string value and integer evidence_step), and unknowns (string array). "
    "Include the ordered plan and next active subgoal. Do not choose an environment action. "
    "Keep the complete JSON under 1200 characters and every string concise; add no markdown or "
    "surrounding text."
)

_SKIP_IN_SUMMARY = {"look", "inventory", "help"}


def compress_actions(actions: Sequence[str]) -> str:
    """压缩动作序列（5.2）：去掉 look、inventory，连续重复的动作合并为 "动作 (xN)"。"""
    out: list[list] = []
    for a in actions:
        if a in _SKIP_IN_SUMMARY:
            continue
        if out and out[-1][0] == a:
            out[-1][1] += 1
        else:
            out.append([a, 1])
    return " > ".join(a if n == 1 else f"{a} (x{n})" for a, n in out)


def format_trajectory(e) -> str:
    """ALFWorld 的经验：成功的给动作序列，失败的给反思。"""
    if e.outcome > 0:
        return f"Task: {e.task_text}\nActions that worked: {e.content}"
    return f"Task: {e.task_text}\nMistake to avoid: {e.reflection or 'the previous attempt failed.'}"


def alfworld_current(goal: str, room: str, obs: str, admissible: Sequence[str]) -> str:
    commands = "\n".join(f"- {c}" for c in admissible)
    return (f"Your task is to: {goal}\n{room}\n\nCurrent observation: {obs}\n\n"
            f"Available commands:\n{commands}")


def alfworld_task_memory_messages(goal: str, room: str, obs: str, admissible: Sequence[str],
                                 memory: str, history: Sequence[str],
                                 observation_step: int) -> list[dict]:
    current = (alfworld_current(goal, room, obs, admissible)
               + f"\n\nCurrent observation evidence_step: {observation_step}")
    return build_messages(ALFWORLD_TASK_MEMORY_SYSTEM, current, history=history, working=memory,
                          experience_fmt=format_trajectory)


def alfworld_revision_messages(goal: str, room: str, obs: str, admissible: Sequence[str],
                               memory: str, history: Sequence[str], observation_step: int,
                               trigger_reasons: Sequence[str], trigger_action: str | None,
                               trigger_obs: str | None) -> list[dict]:
    current = (alfworld_current(goal, room, obs, admissible)
               + f"\n\nCurrent observation evidence_step: {observation_step}\n"
               + f"Revision trigger: {', '.join(trigger_reasons)}\n")
    if trigger_action is not None:
        current += f"Repeated action: {trigger_action}\nRepeated feedback: {trigger_obs or ''}\n"
    current += "Return the revised task memory only; the next decision will choose an action."
    return build_messages(ALFWORLD_REVISION_SYSTEM, current, history=history, working=memory,
                          experience_fmt=format_trajectory)


def alfworld_history_line(action: str, obs: str) -> str:
    return f"> {action}\n{obs}"


_ACTION_RE = re.compile(r"^\s*(?:action\s*:)\s*(.+)$", re.IGNORECASE | re.MULTILINE)


def has_action(output: str) -> bool:
    return bool(_ACTION_RE.search(output))


def parse_action(output: str) -> str:
    """取最后一个 "Action:" 后的内容；没有时取最后一个非 Think 的非空行。"""
    m = _ACTION_RE.findall(output)
    if m:
        text = m[-1]
    else:
        lines = [l for l in output.strip().splitlines()
                 if l.strip() and not l.strip().lower().startswith("think")]
        text = lines[-1] if lines else ""
    return text.strip().strip("`\"'").lstrip("> ").rstrip(".").strip()


def match_action(text: str, admissible: Sequence[str]) -> tuple[str, bool]:
    """返回 (要执行的指令, 是否有效)。不在列表里时按最相近的指令执行，记为一次无效动作（5.2）。"""
    norm = " ".join(text.lower().split())
    for a in admissible:
        if a.lower() == norm:
            return a, True
    if not admissible:
        return norm, False
    best = difflib.get_close_matches(norm, list(admissible), n=1, cutoff=0.0)
    return (best[0] if best else admissible[0]), False


def alfworld_reflect_messages(goal: str, actions: Sequence[str], last_obs: str) -> list[dict]:
    return [{"role": "system", "content": ALFWORLD_REFLECT_SYSTEM},
            {"role": "user", "content": f"Task: {goal}\nYour actions: {compress_actions(actions)}\n"
                                        f"Last observation: {last_obs}"}]
