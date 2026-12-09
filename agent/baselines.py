"""对照组（8.1）：无记忆、固定例题、专家示范。负责：C

都实现 Agent 用到的记忆接口，但什么都不记住，直接交给 MemoryAgent 使用。
"""
from __future__ import annotations

import random

import config
from envs.gsm8k_env import GSM8KEnv
from memory.entry import MemoryEntry
from memory.system import Retrieval


class NullMemory:
    """无记忆：检索永远为空，写入全部丢弃。"""

    def begin_task(self, task) -> None: pass
    def push(self, item) -> None: pass
    def end_task(self, outcome, content, reflection=None): return None
    def add_relation(self, a, b, name) -> None: pass
    def consolidate(self, iteration, env_desc, validator): return None
    def freeze(self, on=True) -> None: pass
    def size(self) -> dict: return {"experiences": 0, "rules": 0, "keys": 0}

    def retrieve(self, task, k=config.RETRIEVE_K) -> Retrieval:
        return Retrieval()


class FixedExamplesMemory(NullMemory):
    """固定例题：每题都附同样的 n 道事先随机挑好的训练题及标准解答。

    用来排除"提升只是因为提示词里多了例子"。
    """

    def __init__(self, env: GSM8KEnv, n: int = config.RETRIEVE_K, seed: int = config.SEED,
                 exclude: set[str] = frozenset()):
        """exclude 传入经验流的题号，避免例题与经验流重叠。"""
        pool = [t for t in env.stream_ids(n=10 ** 9, seed=seed) if t not in exclude]
        ids = random.Random(seed + 1).sample(pool, n)
        self._examples = [
            MemoryEntry(entry_id=-i - 1, kind="experience", env="gsm8k", task_id=tid,
                        task_text=env.reset(tid).text, task_type="", embedding=[],
                        content=env.solution(tid), outcome=1.0)
            for i, tid in enumerate(ids)
        ]

    def retrieve(self, task, k=config.RETRIEVE_K) -> Retrieval:
        # 例题的 entry_id 为负数，在 retrieved_ids 中与真正的记忆条目区分开
        return Retrieval(experiences=list(self._examples))


class ExpertDemoMemory(NullMemory):
    """专家示范（ALFWorld 诊断用）：每局给同类任务的专家轨迹，格式与自己积累的成功经验相同。

    专家轨迹来自 ALFWorld 自带的手写专家，是"经验质量最高"时的上限：如果连它都帮不上忙，
    说明小模型用不上整条轨迹，问题不在检索和记忆质量上。
    demos 为 ALFWorldEnv.expert_trajectory 的结果列表。
    """

    def __init__(self, demos: list[dict], n: int = config.ALFWORLD_MAX_TRAJECTORIES):
        from envs.alfworld_env import parse_game_dir
        from llm.prompts import compress_actions

        self.n = n
        self._demos = []
        for i, d in enumerate(x for x in demos if x["success"]):
            info = parse_game_dir(d["task_id"])
            self._demos.append(MemoryEntry(
                entry_id=-i - 1, kind="experience", env="alfworld", task_id=d["task_id"],
                task_text=d["goal"], task_type=f"{info['type']}|{info['object']}", embedding=[],
                content=compress_actions(d["actions"]), outcome=1.0))

    def retrieve(self, task, k=config.RETRIEVE_K) -> Retrieval:
        # 同一细 key（如 heat|apple）的示范优先，不够再取同一粗 key；示范池顺序固定，结果可复现
        coarse = task.task_type.split("|")[0]
        fine = [e for e in self._demos if e.task_type == task.task_type]
        same = [e for e in self._demos if e.task_type.split("|")[0] == coarse and e not in fine]
        return Retrieval(experiences=(fine + same)[:self.n])
