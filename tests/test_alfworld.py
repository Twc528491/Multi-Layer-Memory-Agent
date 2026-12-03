"""ALFWorld 环境、闭环和对比实验的测试：用脚本化的假游戏，不需要数据集和 LLM。"""
import json
import tempfile
import unittest
from pathlib import Path

import config
from agent.agent import MemoryAgent
from agent.baselines import ExpertDemoMemory, NullMemory
from agent.list_memory import ListMemory
from envs.alfworld_env import (ALFWorldEnv, ExplorationTracker, objects_seen, parse_game_dir,
                               stratified_sample)
from experiments.alfworld_compare import classify_failure, drop_error_tests, summarize
from llm import prompts
from tests.fakes import FakeLLM

ADMISSIBLE = ["go to countertop 1", "go to fridge 1", "take apple 1 from countertop 1",
              "move apple 1 to fridge 1", "look", "inventory"]
OBS = {
    "go to countertop 1": "You arrive at countertop 1. On the countertop 1, you see a apple 1, and a bread 2.",
    "go to fridge 1": "You arrive at fridge 1. The fridge 1 is closed.",
    "take apple 1 from countertop 1": "You pick up the apple 1 from the countertop 1.",
    "move apple 1 to fridge 1": "You move the apple 1 to the fridge 1.",
}
WIN = ["go to countertop 1", "take apple 1 from countertop 1", "go to fridge 1", "move apple 1 to fridge 1"]
START = ("-= Welcome to TextWorld, ALFRED! =-\n\nYou are in the middle of a room. Looking quickly "
         "around you, you see a countertop 1, and a fridge 1.\n\nYour task is to: put some apple in fridge.")

PICK = "train/pick_and_place_simple-Apple-None-Fridge-1/trial_a"
PICK2 = "train/pick_and_place_simple-Bread-None-Fridge-1/trial_b"
HEAT = "valid_unseen/pick_heat_then_place_in_recep-Apple-None-GarbageCan-10/trial_c"


class FakeGame:
    """走完 WIN 的最后一步即成功；专家按 WIN 顺序给出下一步。"""

    def __init__(self, task_id, expert):
        self.expert = expert
        self.done_steps = 0

    def _state(self, obs, won):
        nxt = WIN[self.done_steps] if self.expert and self.done_steps < len(WIN) else None
        return {"obs": obs, "won": won, "admissible": list(ADMISSIBLE), "expert": nxt}

    def reset(self):
        self.done_steps = 0
        return self._state(START, False)

    def step(self, action):
        if self.done_steps < len(WIN) and action == WIN[self.done_steps]:
            self.done_steps += 1
        return self._state(OBS.get(action, "Nothing happens."), self.done_steps == len(WIN))

    def close(self):
        pass


def make_env():
    return ALFWorldEnv(game_factory=FakeGame,
                       games={"train": [PICK, PICK2], "valid_unseen": [HEAT]})


class TestEnv(unittest.TestCase):
    def test_reset_parses_task(self):
        task = make_env().reset(PICK)
        self.assertEqual(task.task_type, "pick|apple")
        self.assertEqual(task.keywords, ["apple", "fridge"])
        self.assertEqual(task.text, "put some apple in fridge.")
        self.assertTrue(task.meta["obs"].startswith("You are in the middle of a room."))
        self.assertNotIn("Your task", task.meta["obs"])
        self.assertEqual(task.meta["admissible"], ADMISSIBLE)

    def test_parse_game_dir(self):
        info = parse_game_dir(HEAT)
        self.assertEqual((info["type"], info["object"], info["recep"], info["mrecep"]),
                         ("heat", "apple", "garbagecan", None))
        info = parse_game_dir("train/look_at_obj_in_light-AlarmClock-None-DeskLamp-301/trial_x")
        self.assertEqual((info["type"], info["object"]), ("look", "alarmclock"))

    def test_step_and_relations(self):
        env = make_env()
        env.reset(PICK)
        r = env.step("go to countertop 1")
        self.assertFalse(r.done)
        env.step("go to countertop 1")                      # 同一关系只报一次
        self.assertEqual(env.relations(), [("apple", "countertop", "found_at"),
                                           ("bread", "countertop", "found_at")])
        env.reset(PICK)                                      # 新的一局清空
        self.assertEqual(env.relations(), [])

    def test_objects_seen_formats(self):
        self.assertEqual(objects_seen("You open the fridge 1. The fridge 1 is open. In it, you see a egg 1, "
                                      "and a lettuce 2."),
                         [("egg", "fridge"), ("lettuce", "fridge")])
        self.assertEqual(objects_seen("You arrive at drawer 1. On the drawer 1, you see nothing."), [])
        self.assertEqual(objects_seen("You arrive at shelf 2. On the shelf 2, you see a alarmclock 1."),
                         [("alarmclock", "shelf")])

    def test_expert_trajectory(self):
        d = make_env().expert_trajectory(PICK)
        self.assertEqual((d["success"], d["actions"], d["goal"]), (True, WIN, "put some apple in fridge."))

    def test_stratified_sample_balances_types(self):
        ids = [f"train/{p}-Apple-None-Fridge-1/trial_{i}" for p in
               ["pick_and_place_simple", "pick_heat_then_place_in_recep"] for i in range(5)]
        sample = stratified_sample(ids, 4, seed=0)
        self.assertEqual(sorted(parse_game_dir(t)["type"] for t in sample), ["heat", "heat", "pick", "pick"])
        self.assertEqual(sample, stratified_sample(ids, 4, seed=0))


class TestExplorationTracker(unittest.TestCase):
    def setUp(self):
        self.t = ExplorationTracker(["go to countertop 1", "go to fridge 1", "go to drawer 1",
                                     "go to cabinet 1", "look"])

    def test_initial(self):
        self.assertEqual(self.t.render(), "Checked: nothing yet\n"
                         "Not visited yet: countertop 1, fridge 1, drawer 1, cabinet 1\n"
                         "You are at: the starting point. Carrying: nothing.")

    def test_visits_open_and_carry(self):
        t = self.t
        t.update("go to countertop 1", "You arrive at countertop 1. On the countertop 1, you see a apple 1, and a bread 2.")
        t.update("go to fridge 1", "You arrive at fridge 1. The fridge 1 is closed.")
        t.update("go to drawer 1", "You arrive at drawer 1. The drawer 1 is open. In it, you see nothing.")
        out = t.render()
        self.assertIn("Checked: countertop 1 (apple 1, bread 2); drawer 1 (empty)", out)
        self.assertIn("Visited but still closed (open them to see inside): fridge 1", out)
        self.assertIn("Not visited yet: cabinet 1", out)
        t.update("open fridge 1", "You open the fridge 1. The fridge 1 is open. In it, you see a egg 1.")
        self.assertNotIn("still closed", t.render())
        self.assertIn("fridge 1 (egg 1)", t.render())
        t.update("go to countertop 1", "You arrive at countertop 1. On the countertop 1, you see a apple 1, and a bread 2.")
        t.update("take apple 1 from countertop 1", "You pick up the apple 1 from the countertop 1.")
        self.assertIn("countertop 1 (bread 2)", t.render())
        self.assertIn("You are at: countertop 1. Carrying: apple 1.", t.render())
        t.update("go to fridge 1", "You arrive at fridge 1. The fridge 1 is open. In it, you see a egg 1.")
        t.update("move apple 1 to fridge 1", "You move the apple 1 to the fridge 1.")
        self.assertIn("fridge 1 (egg 1, apple 1)", t.render())
        self.assertIn("Carrying: nothing.", t.render())

    def test_examine_output_and_failed_actions(self):
        self.t.update("examine cabinet 1", "On the cabinet 1, you see a cup 1.")
        self.t.update("take mug 1 from cabinet 1", "Nothing happens.")
        self.assertIn("cabinet 1 (cup 1)", self.t.render())
        self.assertIn("Carrying: nothing.", self.t.render())


class TestActionParsing(unittest.TestCase):
    def test_parse_action(self):
        self.assertEqual(prompts.parse_action("Think: apple is on the counter.\nAction: go to countertop 1"),
                         "go to countertop 1")
        self.assertEqual(prompts.parse_action("> take apple 1 from countertop 1."),
                         "take apple 1 from countertop 1")
        self.assertEqual(prompts.parse_action("Think: hmm\n`go to fridge 1`"), "go to fridge 1")

    def test_match_action(self):
        self.assertEqual(prompts.match_action("Go to  Fridge 1", ADMISSIBLE), ("go to fridge 1", True))
        self.assertEqual(prompts.match_action("goto fridge1", ADMISSIBLE), ("go to fridge 1", False))

    def test_compress_actions(self):
        self.assertEqual(prompts.compress_actions(["look", "go to a 1", "go to a 1", "open a 1", "inventory"]),
                         "go to a 1 (x2) > open a 1")


class TestAlfworldLoop(unittest.TestCase):
    def test_success_writes_compressed_trajectory_and_relations(self):
        env = make_env()
        relations = []

        class Spy(ListMemory):
            def add_relation(self, a, b, name):
                relations.append((a, b, name))

        mem = Spy("alfworld")
        llm = FakeLLM([f"Think: next.\nAction: {a}" for a in WIN])
        r = MemoryAgent(env, llm, mem, consolidate_every=0).solve(env.reset(PICK))
        self.assertEqual((r.success, r.steps, r.invalid, r.repeats), (True, 4, 0, 0))
        self.assertAlmostEqual(r.outcome, 1 - 0.5 * 4 / config.ALFWORLD_MAX_STEPS)
        self.assertEqual(mem.entries[0].content, " > ".join(WIN))
        self.assertIsNone(mem.entries[0].reflection)
        self.assertIn(("apple", "countertop", "found_at"), relations)
        self.assertEqual([t for t, _ in llm.calls], ["act"] * 4)
        self.assertEqual(len(r.trajectory), 4)

    def test_failure_counts_loops_invalid_and_reflects(self):
        env = make_env()
        mem = ListMemory("alfworld")
        llm = FakeLLM(["Action: fly to the moon"] + ["Action: look"] * 60)
        r = MemoryAgent(env, llm, mem, consolidate_every=0).solve(env.reset(PICK))
        self.assertEqual((r.success, r.steps, r.outcome), (False, config.ALFWORLD_MAX_STEPS, -1.0))
        self.assertEqual(r.invalid, 1)
        self.assertGreater(r.repeats, 40)
        self.assertEqual([t for t, _ in llm.calls].count("reflect"), 1)
        self.assertIsNotNone(mem.entries[0].reflection)

    def test_missing_action_line_is_asked_again(self):
        env = make_env()
        llm = FakeLLM(["Think: the apple might be somewhere, maybe on the", "Action: go to countertop 1"]
                      + [f"Action: {a}" for a in WIN[1:]])
        r = MemoryAgent(env, llm, NullMemory(), consolidate_every=0).solve(env.reset(PICK), learn=False)
        self.assertEqual((r.success, r.steps, r.invalid), (True, 4, 0))
        self.assertEqual([t for t, _ in llm.calls][:2], ["act", "act_retry"])
        self.assertEqual(llm.calls[1][1][-1]["content"], prompts.ALFWORLD_ACTION_ONLY)
        self.assertEqual(r.trajectory[0]["output"], "Action: go to countertop 1")

    def test_working_memory_section_by_kind(self):
        env = make_env()
        for kind in ("", "alfworld", "generic"):
            llm = FakeLLM([f"Action: {a}" for a in WIN])
            MemoryAgent(env, llm, NullMemory(), consolidate_every=0, working_memory=kind).solve(
                env.reset(PICK), learn=False)
            second = llm.calls[1][1][1]["content"]
            self.assertEqual("[Explored so far]" in second, bool(kind))
            if kind:
                self.assertLess(second.index("[Explored so far]"), second.index("[Current task]"))
            if kind == "alfworld":
                self.assertIn("Checked: countertop 1 (apple 1, bread 2)", second)
                self.assertIn("Not visited yet: fridge 1", second)
            if kind == "generic":
                self.assertIn("- go to countertop 1 -> You arrive at countertop 1. On the countertop 1, "
                              "you see a apple 1, and a bread 2.", second)
                self.assertIn("- go to: fridge 1", second)
                self.assertNotIn("Checked:", second)

    def test_unknown_working_memory_kind_rejected(self):
        with self.assertRaises(ValueError):
            MemoryAgent(make_env(), FakeLLM(["x"]), NullMemory(), working_memory="graph")

    def test_test_phase_does_not_write_or_reflect(self):
        env = make_env()
        mem = ListMemory("alfworld")
        mem.freeze(True)
        llm = FakeLLM(["Action: look"])
        r = MemoryAgent(env, llm, mem, consolidate_every=0).solve(env.reset(PICK), learn=False)
        self.assertEqual((r.phase, mem.entries), ("test", []))
        self.assertNotIn("reflect", [t for t, _ in llm.calls])

    def test_own_success_shown_in_next_prompt(self):
        env = make_env()
        mem = ListMemory("alfworld")
        agent = MemoryAgent(env, FakeLLM([f"Action: {a}" for a in WIN]), mem, consolidate_every=0)
        agent.solve(env.reset(PICK))
        llm = FakeLLM(["Action: look"])
        agent.llm = llm
        mem.freeze(True)
        r = agent.solve(env.reset(PICK2), learn=False)
        first_prompt = llm.calls[0][1][1]["content"]
        self.assertIn("Actions that worked: " + " > ".join(WIN), first_prompt)
        self.assertEqual(r.retrieved_ids, [0])

    def test_failed_experience_shows_only_reflection(self):
        env = make_env()
        mem = ListMemory("alfworld")
        agent = MemoryAgent(env, FakeLLM(["Action: look"] * 50 + ["Open the fridge first."]), mem,
                            consolidate_every=0)
        agent.solve(env.reset(PICK))
        llm = FakeLLM(["Action: look"])
        agent.llm = llm
        agent.solve(env.reset(PICK2), learn=False)
        first_prompt = llm.calls[0][1][1]["content"]
        self.assertIn("Mistake to avoid: Open the fridge first.", first_prompt)
        self.assertNotIn("Actions that worked", first_prompt)


class TestMemories(unittest.TestCase):
    def test_list_memory_prefers_fine_then_coarse_key(self):
        mem = ListMemory("alfworld")
        env = make_env()
        agent = MemoryAgent(env, FakeLLM(["Action: look"] * 50 + ["r"]), mem, consolidate_every=0,
                            use_reflection=False)
        agent.solve(env.reset(PICK))      # pick|apple
        agent.solve(env.reset(HEAT))      # heat|apple
        agent.solve(env.reset(PICK2))     # pick|bread
        got = [e.task_type for e in mem.retrieve(env.reset(PICK), k=3).experiences]
        self.assertEqual(got, ["pick|apple", "pick|bread", "heat|apple"])

    def test_expert_demo_memory(self):
        demos = [{"task_id": PICK2, "goal": "put some bread in fridge.", "actions": ["a", "b"], "success": True},
                 {"task_id": PICK, "goal": "put some apple in fridge.", "actions": ["c"], "success": True},
                 {"task_id": HEAT, "goal": "heat some apple.", "actions": ["d"], "success": True},
                 {"task_id": PICK, "goal": "failed", "actions": ["e"], "success": False}]
        mem = ExpertDemoMemory(demos, n=2)
        got = mem.retrieve(make_env().reset(PICK)).experiences
        self.assertEqual([e.content for e in got], ["c", "a > b"])    # 细 key 优先，失败的专家局不用
        self.assertTrue(all(e.entry_id < 0 for e in got))
        mem.freeze(True)
        self.assertIsNone(mem.end_task(1.0, "x"))


class TestCompare(unittest.TestCase):
    def _rec(self, success, actions, obs, invalid=0, repeats=0):
        traj = [{"action": a, "obs": o} for a, o in zip(actions, obs)]
        return {"success": success, "steps": len(traj), "invalid": invalid, "repeats": repeats,
                "trajectory": traj}

    def test_classify_failure(self):
        self.assertEqual(classify_failure(PICK, self._rec(True, ["x"], ["y"])), "success")
        self.assertEqual(classify_failure(PICK, self._rec(False, ["x"] * 10, ["y"] * 10, invalid=4)),
                         "invalid_actions")
        self.assertEqual(classify_failure(PICK, self._rec(False, ["x"] * 10, ["y"] * 10, repeats=9)),
                         "target_not_found")                          # 打转只是表现，按根因分类
        self.assertEqual(classify_failure(PICK, self._rec(False, ["go to a 1"], ["You see a bread 1."])),
                         "target_not_found")
        self.assertEqual(classify_failure(PICK, self._rec(False, ["go to a 1"], ["You see a apple 1."])),
                         "found_not_taken")
        self.assertEqual(classify_failure(PICK, self._rec(False, ["go to a 1", "take apple 1 from a 1"],
                                                          ["You see a apple 1.", "ok"])),
                         "wrong_procedure")

    def test_summarize(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            (out / "no_demo").mkdir()
            recs = [{"task_id": PICK, "task_type": "pick", "phase": "test", "success": True, "steps": 10,
                     "invalid": 1, "repeats": 0, "covered": False, "error": None, "failure": "success",
                     "trajectory": [{"action": "take apple 1 from a 1", "obs": "apple 1"}] * 10},
                    {"task_id": HEAT, "task_type": "heat", "phase": "test", "success": False, "steps": 50,
                     "invalid": 5, "repeats": 20, "covered": False, "error": None, "failure": "looping",
                     "trajectory": [{"action": "go to a 1", "obs": "You see a bread 1."}] * 50}]
            with (out / "no_demo" / "episodes.jsonl").open("w", encoding="utf-8") as f:
                f.writelines(json.dumps(r) + "\n" for r in recs)
            rows = summarize(out, ["no_demo", "expert_demo"])
            self.assertEqual(len(rows), 1)
            row = rows[0]
            self.assertEqual((row["n"], row["success"], row["steps_all"], row["steps_success"]), (2, 0.5, 30.0, 10.0))
            self.assertAlmostEqual(row["invalid_rate"], 0.1)
            self.assertEqual(row["by_type"], {"heat": "0/1", "pick": "1/1"})
            self.assertEqual(row["failures"], {"target_not_found": 1})     # 旧分类按轨迹重新分类
            self.assertIn("| no_demo | 2 | 50.0% |", (out / "summary.md").read_text(encoding="utf-8"))

    def test_drop_error_tests(self):
        with tempfile.TemporaryDirectory() as d:
            cdir = Path(d)
            recs = [{"task_id": PICK, "phase": "test", "error": None},
                    {"task_id": HEAT, "phase": "test", "error": "无法连接"},
                    {"task_id": HEAT, "phase": "experience", "error": "无法连接"}]   # 经验流的局不动
            with (cdir / "episodes.jsonl").open("w", encoding="utf-8") as f:
                f.writelines(json.dumps(r) + "\n" for r in recs)
            (cdir / "tasks.csv").write_text("task_id,phase,success\n" f"{PICK},test,1\n{HEAT},test,0\n",
                                            encoding="utf-8")
            self.assertEqual(drop_error_tests(cdir), 1)
            kept = [json.loads(l) for l in (cdir / "episodes.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(kept, [recs[0], recs[2]])
            self.assertEqual(json.loads((cdir / "episodes_errors.jsonl").read_text(encoding="utf-8")), recs[1])
            csv_text = (cdir / "tasks.csv").read_text(encoding="utf-8")
            self.assertIn(PICK, csv_text)
            self.assertNotIn(HEAT, csv_text)
            self.assertEqual(drop_error_tests(cdir), 0)


if __name__ == "__main__":
    unittest.main()
