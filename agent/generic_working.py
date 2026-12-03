"""通用工作记忆：工作栈 + 按动作索引的哈希表。负责：C（候选：以后并入 A 的 WorkingStack）

只处理字符串，不解析观察的格式，任何提供"观察 + 可用动作列表"的环境都能用（6.1）。
与 envs/alfworld_env.ExplorationTracker 对照：那个版本解析 ALFWorld 的句式，整理出位置 → 物品；
这个版本把动作原文当 key、观察原文当 value，用来衡量提升有多少来自环境专用的解析。
"""
from __future__ import annotations

from collections import deque

OBS_MAX_CHARS = 200          # 每条观察最多保留的字符数，避免提示词过长
UNTRIED_PER_GROUP = 30       # "还没试过"每组最多列出的动作数；ALFWorld 房间最多 27 个位置，要能全列出来


class GenericWorkingMemory:
    def __init__(self):
        self.steps: deque[tuple[str, str]] = deque()       # 原始轨迹：(动作, 观察)
        # 动作原文 -> 最近一次的观察、执行次数；dict 保留插入顺序，即首次尝试的顺序
        self.tried: dict[str, dict] = {}

    def update(self, action: str, obs: str) -> None:
        self.steps.append((action, obs))
        entry = self.tried.setdefault(action, {"obs": obs, "count": 0})
        entry["obs"] = obs                                  # 同一动作的结果可能变化，只留最近一次
        entry["count"] += 1

    def untried(self, admissible: list[str]) -> list[str]:
        return [a for a in admissible if a not in self.tried]

    def render(self, admissible: list[str]) -> str:
        lines = ["Tried so far:" if self.tried else "Tried so far: nothing yet"]
        for action, e in self.tried.items():
            obs = " ".join(e["obs"].split())
            if len(obs) > OBS_MAX_CHARS:
                obs = obs[:OBS_MAX_CHARS] + "..."
            lines.append(f"- {action} -> {obs}" + (f"  (x{e['count']})" if e["count"] > 1 else ""))
        # 还没试过的动作按第一个词分组，只是字符串处理，不依赖环境语义
        groups: dict[str, list[str]] = {}
        for a in self.untried(admissible):
            verb, _, rest = a.partition(" ")
            if verb == "go" and rest.startswith("to "):          # "go to X" 作为一组更易读
                verb, rest = "go to", rest[3:]
            groups.setdefault(verb, []).append(rest or verb)
        lines.append("Not tried yet:" if groups else "Not tried yet: none")
        for verb, objs in groups.items():
            more = f", ... (+{len(objs) - UNTRIED_PER_GROUP} more)" if len(objs) > UNTRIED_PER_GROUP else ""
            lines.append(f"- {verb}: {', '.join(objs[:UNTRIED_PER_GROUP])}{more}")
        return "\n".join(lines)
