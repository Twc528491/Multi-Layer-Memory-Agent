"""C 的规则门禁：只重做训练来源，使用独立环境和冻结记忆。"""
from copy import deepcopy
from contextlib import nullcontext

import config
from envs.alfworld_env import ALFWorldEnv
from llm.prompts import estimate_tokens


class ValidationLLM:
    def __init__(self, llm):
        self.llm = llm

    def chat(self, messages, **kwargs):
        kwargs["tag"] = "validate_" + kwargs.get("tag", "")
        return self.llm.chat(messages, **kwargs)

    def usage(self):
        return self.llm.usage()


class RuleEvaluation:
    """一个候选的验证会话；白名单和每题检索快照只在该会话内有效。"""
    def __init__(self, agent, task_ids, candidate=None):
        self.agent = agent
        self.task_ids = set(task_ids)
        self.candidate = candidate
        self.snapshots = {}
        self.results = {}

    def __enter__(self):
        from agent.agent import MemoryAgent
        self.env = (self.agent.validation_env_factory or ALFWorldEnv)()
        if self.env is self.agent.env:
            raise ValueError("validation requires a separate environment")
        try:
            if not self.task_ids <= set(self.env.game_ids("train")):
                raise ValueError("rule validation accepts training sources only")
            self.worker = MemoryAgent(self.env, ValidationLLM(self.agent.llm), self.agent.memory,
                                      use_reflection=False, consolidate_every=0,
                                      working_memory=self.agent.working_memory, strict_action_output=True)
            self.guard = (self.agent.memory.read_only() if hasattr(self.agent.memory, "read_only")
                          else nullcontext())
            self.guard.__enter__()
        except Exception:
            self.env.close()
            raise
        return self

    def __exit__(self, *error):
        try:
            self.guard.__exit__(*error)
        finally:
            self.env.close()

    def evaluate(self, task_id, rule_text=None):
        if task_id not in self.task_ids:
            raise ValueError("task is outside the rule source whitelist")
        task = self.env.reset(task_id)
        if task_id not in self.snapshots:
            self.snapshots[task_id] = deepcopy(self.agent.memory.retrieve(task, k=config.ALFWORLD_RETRIEVE_K))
        # 为候选额外预留相同的提示词空间，保留两边相同的已有规则/经验。
        reserve = estimate_tokens("\n[Candidate rule]\n" + self.candidate) if self.candidate else 0
        result, _ = self.worker._solve_alfworld(
            task, deepcopy(self.snapshots[task_id]), learn=False,
            candidate_rule=rule_text, rule_budget_tokens=reserve)
        self.results[task_id, rule_text is not None] = {"success": result.success, "steps": result.steps}
        return result.success


def validate_alfworld_rule(agent, rule_text, sources):
    if not rule_text.strip():
        raise ValueError("empty candidate rule")
    task_ids = list(dict.fromkeys(s.task_id for s in sources if s.task_id))
    if not task_ids:
        raise ValueError("rule validation requires source tasks")
    # 验证白名单中所有来源的划分，再限量；B 已完成确定性抽样。
    with RuleEvaluation(agent, task_ids, rule_text) as evaluator:
        agent._rule_evaluator = evaluator
        try:
            totals = [0, 0]
            selected = task_ids[:config.VALIDATE_MAX_TASKS]
            for i, tid in enumerate(selected):
                for candidate in ((False, True) if i % 2 == 0 else (True, False)):
                    totals[int(candidate)] += int(agent.evaluate_rule(tid, rule_text if candidate else None))
            step_totals = [
                sum(evaluator.results[tid, False]["steps"] for tid in selected),
                sum(evaluator.results[tid, True]["steps"] for tid in selected),
            ]
            # Pareto gate: reject tied-success rules that increase total steps.
            passed = totals[1] > totals[0] or (totals[1] == totals[0] and step_totals[1] <= step_totals[0])
            records = [{"task_id": tid, "without_rule": evaluator.results[tid, False],
                        "with_rule": evaluator.results[tid, True]} for tid in selected]
            agent.validation_records.append({"rule": rule_text, "passed": passed, "tasks": records})
            return passed
        finally:
            agent._rule_evaluator = None
