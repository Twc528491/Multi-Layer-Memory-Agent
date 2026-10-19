"""ALFWorld 环境（2.2）：游戏列表、按 task_id 开局、执行指令、上报物品位置、专家轨迹。

ALFWorld 依赖的 TextWorld 只支持 Linux 和 macOS，这个模块需要在 WSL2 或 Mac 上运行。
出处：https://github.com/alfworld/alfworld
下载：alfworld-download --data-dir data/alfworld

task_id 为游戏目录相对 json_2.1.1/ 的路径，如
"valid_unseen/pick_heat_then_place_in_recep-Apple-None-CounterTop-10/trial_T2019..."。
"""
from __future__ import annotations

import json
import os
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Callable, Protocol

import config
from envs.base import StepResult, Task, TaskEnv

ALFWORLD_DIR = config.DATA_DIR / "alfworld"
GAMES_DIR = ALFWORLD_DIR / "json_2.1.1"
SPLITS = ("train", "valid_seen", "valid_unseen")

# 目录名前缀 -> task_type 的粗 key（4.3）
_TYPE_PREFIX = {
    "pick_and_place_simple": "pick",
    "look_at_obj_in_light": "look",
    "pick_clean_then_place_in_recep": "clean",
    "pick_heat_then_place_in_recep": "heat",
    "pick_cool_then_place_in_recep": "cool",
    "pick_two_obj_and_place": "pick_two",
}
TASK_TYPES = list(_TYPE_PREFIX.values())


def parse_game_dir(task_id: str) -> dict:
    """从目录名解析任务类型和物品，如 pick_heat_then_place_in_recep-Apple-None-CounterTop-10。"""
    name = task_id.split("/")[1]
    prefix, obj, mrecep, recep, _scene = name.split("-")
    return {"type": _TYPE_PREFIX[prefix], "object": obj.lower(),
            "mrecep": None if mrecep == "None" else mrecep.lower(), "recep": recep.lower()}


# ---------- 观察解析：物品 -> 位置（relations） ----------

_SEE_RES = [
    re.compile(r"(?:On|In) the ([a-z]+) \d+, you see (.+?)\."),
    re.compile(r"The ([a-z]+) \d+ is open\. In it, you see (.+?)\."),   # 也覆盖 "You open the ..."
]
_ITEM_RE = re.compile(r"(?:an? )?([a-z]+) \d+")


def objects_seen(obs: str) -> list[tuple[str, str]]:
    """返回观察中出现的 (物品类别, 位置类别)，去掉编号，如 ("apple", "countertop")。"""
    found = []
    for pattern in _SEE_RES:
        for recep, items in pattern.findall(obs):
            if items.strip() == "nothing":
                continue
            found.extend((obj, recep) for obj in _ITEM_RE.findall(items))
    return list(dict.fromkeys(found))


def task_goal(obs: str) -> str:
    m = re.search(r"Your task is to: (.+)", obs)
    return m.group(1).strip() if m else obs.strip()


def room_description(obs: str) -> str:
    """开局观察去掉欢迎语和任务句，只留房间描述。"""
    text = obs.split("Your task is to:")[0]
    text = text.replace("-= Welcome to TextWorld, ALFRED! =-", "")
    return " ".join(text.split())


# ---------- 游戏后端 ----------

class Game(Protocol):
    """一局游戏。reset / step 返回 dict：obs, won, admissible, expert（专家的下一步，可能为 None）。"""

    def reset(self) -> dict: ...
    def step(self, action: str) -> dict: ...
    def close(self) -> None: ...


class TextWorldGame:
    """用 TextWorld 加载单个 game.tw-pddl；expert=True 时同时给出手写专家的下一步。"""

    def __init__(self, gamefile: str | Path, expert: bool = False):
        os.environ.setdefault("ALFWORLD_DATA", str(ALFWORLD_DIR))
        import textworld
        from alfworld.agents.environment.alfred_tw_env import (
            AlfredDemangler, AlfredExpert, AlfredExpertType, AlfredInfos)

        infos = textworld.EnvInfos(won=True, admissible_commands=True, extras=["gamefile"])
        wrappers = [AlfredDemangler(), AlfredInfos]
        if expert:
            wrappers.append(AlfredExpert(AlfredExpertType.HANDCODED))
            infos.extras.append("expert_plan")
        self._expert = expert
        self._env = textworld.start(str(gamefile), request_infos=infos, wrappers=wrappers)

    def _state(self, s) -> dict:
        plan = s.get("extra.expert_plan") if self._expert else None
        return {"obs": s["feedback"], "won": bool(s["won"]),
                "admissible": list(s["admissible_commands"]),
                "expert": plan[0] if plan else None}

    def reset(self) -> dict:
        return self._state(self._env.reset())

    def step(self, action: str) -> dict:
        s, _score, _done = self._env.step(action)
        return self._state(s)

    def close(self) -> None:
        self._env.close()


def _default_factory(task_id: str, expert: bool) -> Game:
    return TextWorldGame(GAMES_DIR / task_id / "game.tw-pddl", expert=expert)


# ---------- 环境 ----------

def list_games(split: str) -> list[str]:
    """split 下全部可解的游戏，跳过 ALFWorld 不支持的 movable、Sliced（与 AlfredTWEnv 相同）。

    结果缓存在 data/alfworld/games_<split>.json，避免每次读几千个游戏文件。
    """
    cache = ALFWORLD_DIR / f"games_{split}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    root = GAMES_DIR / split
    if not root.exists():
        raise FileNotFoundError(f"{root} 不存在，先运行 alfworld-download --data-dir data/alfworld")
    ids = []
    for game in sorted(root.glob("*/*/game.tw-pddl")):
        rel = game.parent.relative_to(GAMES_DIR).as_posix()
        if "movable" in rel or "Sliced" in rel:
            continue
        if not json.loads(game.read_text(encoding="utf-8")).get("solvable", False):
            continue
        ids.append(rel)
    cache.write_text(json.dumps(ids, indent=0), encoding="utf-8")
    return ids


def stratified_sample(ids: list[str], n: int, seed: int = config.SEED) -> list[str]:
    """按 6 类任务均衡抽 n 个，顺序按种子打乱（类别轮流出现）。"""
    by_type: dict[str, list[str]] = defaultdict(list)
    for tid in ids:
        by_type[parse_game_dir(tid)["type"]].append(tid)
    rng = random.Random(seed)
    for pool in by_type.values():
        rng.shuffle(pool)
    out: list[str] = []
    while len(out) < n and any(by_type.values()):
        for t in TASK_TYPES:
            if by_type.get(t) and len(out) < n:
                out.append(by_type[t].pop())
    return out


class ALFWorldEnv(TaskEnv):
    name = "alfworld"

    def __init__(self, game_factory: Callable[[str, bool], Game] | None = None,
                 games: dict[str, list[str]] | None = None):
        """game_factory(task_id, expert) -> Game，测试时传入假游戏；games 可直接给出各 split 的 task_id。"""
        self._factory = game_factory or _default_factory
        self._games = games
        self._game: Game | None = None
        self._relations: list[tuple[str, str, str]] = []

    def describe(self) -> str:
        return ("A text-based household simulator: read observations and issue commands "
                "such as 'go to fridge 1' or 'heat apple 1 with microwave 1'.")

    def game_ids(self, split: str) -> list[str]:
        if self._games is not None:
            return list(self._games[split])
        return list_games(split)

    def reset(self, task_id: str) -> Task:
        self.close()
        self._game = self._factory(task_id, False)
        state = self._game.reset()
        self._relations = []
        self._record_relations(state["obs"])
        info = parse_game_dir(task_id)
        keywords = [info["object"], info["recep"]] + ([info["mrecep"]] if info["mrecep"] else [])
        return Task(task_id=task_id, text=task_goal(state["obs"]),
                    task_type=f"{info['type']}|{info['object']}", keywords=keywords,
                    meta={"split": task_id.split("/")[0], "obs": room_description(state["obs"]),
                          "admissible": state["admissible"], **info})

    def step(self, action: str) -> StepResult:
        state = self._game.step(action)
        self._record_relations(state["obs"])
        return StepResult(obs=state["obs"], done=state["won"], success=state["won"],
                          admissible_actions=state["admissible"])

    def relations(self) -> list[tuple[str, str, str]]:
        """本局中看到的 (物品, 位置, "found_at")，每对只报一次。"""
        return list(self._relations)

    def _record_relations(self, obs: str) -> None:
        for obj, recep in objects_seen(obs):
            rel = (obj, recep, "found_at")
            if rel not in self._relations:
                self._relations.append(rel)

    def close(self) -> None:
        if self._game is not None:
            self._game.close()
            self._game = None

    # ---------- 专家轨迹（"专家示范"对照组用） ----------

    def expert_trajectory(self, task_id: str, max_steps: int = config.ALFWORLD_MAX_STEPS) -> dict:
        """用 ALFWorld 自带的手写专家玩一局，返回 {task_id, goal, actions, success}。不调用 LLM。"""
        game = self._factory(task_id, True)
        try:
            state = game.reset()
            goal, actions = task_goal(state["obs"]), []
            while not state["won"] and len(actions) < max_steps and state["expert"]:
                actions.append(state["expert"])
                state = game.step(state["expert"])
            return {"task_id": task_id, "goal": goal, "actions": actions, "success": state["won"]}
        finally:
            game.close()
