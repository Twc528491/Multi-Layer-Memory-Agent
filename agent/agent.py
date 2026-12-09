"""MemoryAgent：检索 → 作答 → 判定 → 存入 → 巩固的闭环（第 3、5 节）。负责：C

memory 可以是 A 的 MemorySystem，也可以是 agent/list_memory.py 的 ListMemory
或 agent/baselines.py 中的对照组，只要实现 Agent 用到的那部分接口。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from types import SimpleNamespace

import config
from agent.generic_working import GenericWorkingMemory
from envs.alfworld_env import ExplorationTracker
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
    invalid: int = 0            # ALFWorld：不在可用指令列表里的输出次数
    repeats: int = 0            # ALFWorld：(动作, 观察) 与之前某一步完全相同的步数，即原地打转
    trajectory: list = field(default_factory=list)   # ALFWorld 每一步的记录，不写进 tasks.csv


class MemoryAgent:
    def __init__(self, env: TaskEnv, llm: LLMClient, memory, use_reflection: bool = config.USE_REFLECTION,
                 consolidate_every: int = config.CONSOLIDATE_EVERY,
                 working_memory: str = config.WORKING_MEMORY,
                 validation_env_factory=None, strict_action_output: bool = False):
        self.env = env
        self.llm = llm
        self.memory = memory
        self.use_reflection = use_reflection
        # ALFWorld 工作记忆写进提示词："" 不用；"alfworld" 位置表（解析观察）；"generic" 动作 -> 观察的哈希表
        if working_memory not in ("", "alfworld", "generic"):
            raise ValueError(f"未知的工作记忆：{working_memory}")
        self.working_memory = working_memory
        self.consolidate_every = consolidate_every
        self.tasks_learned = 0
        self.consolidation_reports: list = []
        self.validation_env_factory = validation_env_factory
        self.validation_records: list = []
        self._rule_evaluator = None
        self.strict_action_output = strict_action_output

    # ---------- 对外接口 ----------

    def solve(self, task: Task, learn: bool = True) -> TaskResult:
        if self.env.name not in ("gsm8k", "alfworld"):
            raise NotImplementedError(f"未支持的环境：{self.env.name}")
        tokens_before = self._tokens()
        start = time.perf_counter()

        if learn:
            self.memory.begin_task(task)
        if self.env.name == "gsm8k":
            retrieval = self.memory.retrieve(task)
            result = self._solve_gsm8k(task, retrieval, learn)
            used_ids = retrieval.ids
        else:
            retrieval = self.memory.retrieve(task, k=config.ALFWORLD_RETRIEVE_K)
            result, used_ids = self._solve_alfworld(task, retrieval, learn)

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
        result.retrieved_ids = used_ids
        return result

    def validate_rule(self, rule_text: str, sources: list) -> bool:
        """4.7 第 3 步：在来源题目上带规则、不带规则各做一次，带规则做对的不能更少。

        只做单次尝试、不调用 begin_task / end_task，所以不写入记忆、不更新 relevance。
        """
        if self.env.name == "alfworld":
            from agent.alfworld_validation import validate_alfworld_rule
            return validate_alfworld_rule(self, rule_text, sources)
        rule = SimpleNamespace(content=rule_text)
        with_rule = without_rule = 0
        task_ids = [s.task_id for s in sources if s.task_id][:config.VALIDATE_MAX_TASKS]
        for tid in task_ids:
            task = self.env.reset(tid)
            retrieval = self.memory.retrieve(task)
            without_rule += self._attempt(task, retrieval, extra_rules=[])[1]
            with_rule += self._attempt(task, retrieval, extra_rules=[rule])[1]
        return with_rule >= without_rule

    def evaluate_rule(self, task_id: str, rule_text: str | None = None) -> bool:
        """独立重做一局训练任务；validate_rule 会共享同题的固定检索快照。"""
        if self.env.name != "alfworld":
            raise NotImplementedError("evaluate_rule is the ALFWorld validation executor")
        if self._rule_evaluator is not None:
            return self._rule_evaluator.evaluate(task_id, rule_text)
        from agent.alfworld_validation import RuleEvaluation
        with RuleEvaluation(self, [task_id], rule_text) as evaluator:
            return evaluator.evaluate(task_id, rule_text)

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

    # ---------- ALFWorld（5.2） ----------

    def _solve_alfworld(self, task: Task, retrieval, learn: bool, *,
                        candidate_rule: str | None = None, rule_budget_tokens: int = 0) -> tuple[TaskResult, list[int]]:
        # 优先展示高质量（步数少、outcome 高）的同类成功轨迹，避免 45~49 步漫游轨迹误导模型
        coarse = task.task_type.split("|", 1)[0]
        experiences = [e for e in retrieval.experiences
                       if e.task_id != task.task_id and e.task_type.split("|", 1)[0] == coarse]
        positives = sorted(
            [e for e in experiences if e.outcome > 0],
            key=lambda e: (-e.outcome, e.task_type != task.task_type, -e.relevance, e.entry_id),
        )
        clean_positives = [e for e in positives if e.outcome >= config.ALFWORLD_MIN_DEMO_OUTCOME]
        chosen_positives = (clean_positives or positives[:1])[:config.ALFWORLD_MAX_TRAJECTORIES]
        shown = chosen_positives + [e for e in experiences if e.outcome <= 0 and e.reflection][:1]
        rules = [r for r in retrieval.rules
                 if not r.task_type or r.task_type.split("|", 1)[0] == coarse][:config.PROMPT_MAX_RULES]
        used_ids = [e.entry_id for e in shown + rules]
        if learn and hasattr(self.memory, "mark_used"):
            self.memory.mark_used(used_ids)

        goal, room = task.text, task.meta["obs"]
        obs, admissible = room, task.meta["admissible"]
        history: list[str] = []
        actions: list[str] = []
        trajectory: list[dict] = []
        seen: set[tuple[str, str]] = set()
        invalid = repeats = 0
        success = False
        tracker = {"alfworld": lambda: ExplorationTracker(admissible), "generic": GenericWorkingMemory,
                   "": lambda: None}[self.working_memory]()
        for t in range(1, config.ALFWORLD_MAX_STEPS + 1):
            messages = prompts.build_messages(
                prompts.ALFWORLD_SYSTEM, prompts.alfworld_current(goal, room, obs, admissible),
                rules=rules, experiences=shown, hints=retrieval.hints, history=history,
                working=tracker.render(admissible) if tracker else "", experience_fmt=prompts.format_trajectory,
                max_tokens=config.PROMPT_MAX_TOKENS - rule_budget_tokens)
            if candidate_rule is not None:
                messages[0]["content"] += "\n[Candidate rule]\n" + candidate_rule
            output = self.llm.chat(messages, max_tokens=config.ALFWORLD_ACT_MAX_TOKENS, tag="act")
            if not prompts.has_action(output):
                output = self.llm.chat(
                    messages + [{"role": "assistant", "content": output},
                                {"role": "user", "content": prompts.ALFWORLD_ACTION_ONLY}],
                    max_tokens=32, tag="act_retry")
            if self.strict_action_output and (not prompts.has_action(output) or not prompts.parse_action(output)):
                raise ValueError("rule validation received malformed action output after retry")
            action, valid = prompts.match_action(prompts.parse_action(output), admissible)
            step = self.env.step(action)

            invalid += not valid
            repeats += (action, step.obs) in seen
            seen.add((action, step.obs))
            record = {"t": t, "output": output, "action": action, "valid": valid, "obs": step.obs}
            trajectory.append(record)
            if learn:
                self.memory.push(record)
            if tracker:
                tracker.update(action, step.obs)
            history.append(prompts.alfworld_history_line(action, step.obs))
            actions.append(action)
            obs, admissible = step.obs, step.admissible_actions
            if step.done:
                success = step.success
                break

        steps = len(actions)
        outcome = 1 - 0.5 * steps / config.ALFWORLD_MAX_STEPS if success else -1.0
        if learn:
            reflection = None
            if not success and self.use_reflection:
                reflection = self.llm.chat(prompts.alfworld_reflect_messages(goal, actions, obs),
                                           max_tokens=128, tag="reflect")
            self.memory.end_task(outcome, content=prompts.compress_actions(actions),
                                 reflection=reflection)
            for a, b, name in self.env.relations():
                self.memory.add_relation(a, b, name)
        result = TaskResult(task_id=task.task_id, env=self.env.name,
                            phase="experience" if learn else "test", success=success,
                            outcome=outcome, attempts=1, steps=steps, tokens=0, ms=0,
                            memory_size=0, invalid=invalid, repeats=repeats, trajectory=trajectory)
        return result, used_ids

    # ---------- 共用 ----------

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
