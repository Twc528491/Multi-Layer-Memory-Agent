"""MemoryAgent：检索 → 作答 → 判定 → 存入 → 巩固的闭环（第 3、5 节）。负责：C

memory 可以是 A 的 MemorySystem，也可以是 agent/list_memory.py 的 ListMemory
或 agent/baselines.py 中的对照组，只要实现 Agent 用到的那部分接口。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from types import SimpleNamespace

import config
from envs.base import Task, TaskEnv
from envs.gsm8k_env import extract_answer
from llm import prompts
from llm.client import LLMClient


@dataclass
class TaskResult:
    task_id: str
    env: str
    phase: str                  # "experience" 或 "test"
    success: bool
    outcome: float
    attempts: int
    steps: int
    tokens: int
    ms: int
    memory_size: int
    retrieved_ids: list[int] = field(default_factory=list)
    answer: float | None = None
    parsed_strict: bool = False


class MemoryAgent:
    def __init__(self, env: TaskEnv, llm: LLMClient, memory, use_reflection: bool = config.USE_REFLECTION,
                 consolidate_every: int = config.CONSOLIDATE_EVERY):
        self.env = env
        self.llm = llm
        self.memory = memory
        self.use_reflection = use_reflection
        self.consolidate_every = consolidate_every
        self.tasks_learned = 0
        self.consolidation_reports: list = []

    # ---------- 对外接口 ----------

    def solve(self, task: Task, learn: bool = True) -> TaskResult:
        if self.env.name != "gsm8k":
            raise NotImplementedError("ALFWorld 闭环第 5 周实现")
        tokens_before = self._tokens()
        start = time.perf_counter()

        if learn:
            self.memory.begin_task(task)
        retrieval = self.memory.retrieve(task)
        result = self._solve_gsm8k(task, retrieval, learn)

        if learn:
            self.tasks_learned += 1
            if self.consolidate_every and self.tasks_learned % self.consolidate_every == 0:
                report = self.memory.consolidate(self.tasks_learned, self.env.describe(),
                                                 self.validate_rule)
                if report is not None:
                    self.consolidation_reports.append(report)

        result.tokens = self._tokens() - tokens_before
        result.ms = round((time.perf_counter() - start) * 1000)
        size = self.memory.size()
        result.memory_size = size.get("experiences", 0) + size.get("rules", 0)
        result.retrieved_ids = retrieval.ids
        return result

    def validate_rule(self, rule_text: str, sources: list) -> bool:
        """4.7 第 3 步：在来源题目上带规则、不带规则各做一次，带规则做对的不能更少。

        只做单次尝试、不调用 begin_task / end_task，所以不写入记忆、不更新 relevance。
        """
        rule = SimpleNamespace(content=rule_text)
        with_rule = without_rule = 0
        task_ids = [s.task_id for s in sources if s.task_id][:config.VALIDATE_MAX_TASKS]
        for tid in task_ids:
            task = self.env.reset(tid)
            retrieval = self.memory.retrieve(task)
            without_rule += self._attempt(task, retrieval, extra_rules=[])[1]
            with_rule += self._attempt(task, retrieval, extra_rules=[rule])[1]
        return with_rule >= without_rule

    # ---------- GSM8K（5.1） ----------

    def _solve_gsm8k(self, task: Task, retrieval, learn: bool) -> TaskResult:
        max_attempts = config.GSM8K_MAX_ATTEMPTS if (learn and self.use_reflection) else 1
        retry_note = ""
        last_reflection = None
        for attempt in range(1, max_attempts + 1):
            output, ok = self._attempt(task, retrieval, extra_rules=[], retry_note=retry_note)
            reflection = None
            if not ok and learn and self.use_reflection:
                reflection = self.llm.chat(prompts.gsm8k_reflect_messages(task.text, output),
                                           max_tokens=128, tag="reflect")
                retry_note = prompts.gsm8k_retry_note(output, reflection)
                last_reflection = reflection
            if learn:
                self.memory.push({"attempt": attempt, "solution": output, "correct": ok,
                                  "reflection": reflection})
            if ok:
                break

        outcome = (1.0 if attempt == 1 else 0.5) if ok else -1.0
        if learn:
            # 内容为最终解答；失败过的话附上最后一次反思
            self.memory.end_task(outcome, content=output, reflection=last_reflection)
        answer, strict = extract_answer(output)
        return TaskResult(task_id=task.task_id, env=self.env.name,
                          phase="experience" if learn else "test", success=ok, outcome=outcome,
                          attempts=attempt, steps=0, tokens=0, ms=0, memory_size=0,
                          answer=answer, parsed_strict=strict)

    def _attempt(self, task: Task, retrieval, extra_rules: list, retry_note: str = "") -> tuple[str, bool]:
        # 去掉同一道题自己的经验：规则验证时重做的正是记忆里已有的题
        experiences = [e for e in retrieval.experiences if e.task_id != task.task_id]
        messages = prompts.build_messages(
            prompts.GSM8K_SYSTEM, task.text + retry_note,
            rules=extra_rules + list(retrieval.rules), experiences=experiences)
        output = self.llm.chat(messages, tag="solve")
        return output, self.env.check(output)

    def _tokens(self) -> int:
        u = self.llm.usage()
        return u["prompt_tokens"] + u["completion_tokens"]
