"""ALFWorld 环境（2.2），第 5 周接入。

ALFWorld 依赖的 TextWorld 只支持 Linux 和 macOS，这个模块需要在 WSL2 或 Mac 上运行。
出处：https://github.com/alfworld/alfworld
"""
from __future__ import annotations

from envs.base import StepResult, Task, TaskEnv

# 6 类任务，对应 task_type 的粗 key（4.3）
TASK_TYPES = ["pick", "look", "clean", "heat", "cool", "pick_two"]


class ALFWorldEnv(TaskEnv):
    name = "alfworld"

    def describe(self) -> str:
        return ("A text-based household simulator: read observations and issue commands "
                "such as 'go to fridge 1' or 'heat apple 1 with microwave 1'.")

    def reset(self, task_id: str) -> Task:
        # task_type 形如 "heat|apple"，keywords 为物品名和位置名
        raise NotImplementedError("第 5 周实现")

    def step(self, action: str) -> StepResult:
        raise NotImplementedError("第 5 周实现")

    def relations(self) -> list[tuple[str, str, str]]:
        # 本局中发现的 (物品, 位置, "found_at")
        raise NotImplementedError("第 5 周实现")
