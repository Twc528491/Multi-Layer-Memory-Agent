import tempfile
import unittest

from agent.agent import MemoryAgent
from agent.baselines import FixedExamplesMemory, NullMemory
from agent.list_memory import ListMemory
from experiments.metrics import MetricsTracker
from tests.fakes import FakeLLM, make_env


class TestGSM8KLoop(unittest.TestCase):
    def setUp(self):
        self.env = make_env()

    def test_first_try_correct(self):
        mem = ListMemory("gsm8k")
        agent = MemoryAgent(self.env, FakeLLM(["#### 7"]), mem, consolidate_every=0)
        r = agent.solve(self.env.reset("train-0"))
        self.assertEqual((r.success, r.outcome, r.attempts), (True, 1.0, 1))
        self.assertEqual(mem.entries[0].outcome, 1.0)
        self.assertIsNone(mem.entries[0].reflection)
        self.assertEqual(r.memory_size, 1)

    def test_reflect_then_correct(self):
        mem = ListMemory("gsm8k")
        llm = FakeLLM(["#### 8", "I added wrong.", "#### 7"])
        agent = MemoryAgent(self.env, llm, mem, consolidate_every=0)
        r = agent.solve(self.env.reset("train-0"))
        self.assertEqual((r.success, r.outcome, r.attempts), (True, 0.5, 2))
        self.assertEqual([tag for tag, _ in llm.calls], ["solve", "reflect", "solve"])
        self.assertIn("I added wrong.", llm.calls[2][1][1]["content"])     # 重做时带着反思
        self.assertEqual(mem.entries[0].reflection, "I added wrong.")
        self.assertEqual(mem.entries[0].content, "#### 7")

    def test_all_wrong(self):
        mem = ListMemory("gsm8k")
        agent = MemoryAgent(self.env, FakeLLM(["#### 1", "r1", "#### 2", "r2", "#### 3", "r3"]),
                            mem, consolidate_every=0)
        r = agent.solve(self.env.reset("train-0"))
        self.assertEqual((r.success, r.outcome, r.attempts), (False, -1.0, 3))
        self.assertEqual(mem.entries[0].reflection, "r3")

    def test_no_reflection_ablation(self):
        llm = FakeLLM(["#### 8"])
        agent = MemoryAgent(self.env, llm, ListMemory("gsm8k"), use_reflection=False,
                            consolidate_every=0)
        r = agent.solve(self.env.reset("train-0"))
        self.assertEqual((r.attempts, r.outcome), (1, -1.0))
        self.assertEqual(len(llm.calls), 1)

    def test_test_phase_is_read_only(self):
        mem = ListMemory("gsm8k")
        agent = MemoryAgent(self.env, FakeLLM(["#### 0"]), mem, consolidate_every=0)
        mem.freeze(True)
        r = agent.solve(self.env.reset("test-0"), learn=False)
        self.assertEqual((r.phase, r.attempts), ("test", 1))
        self.assertEqual(mem.entries, [])

    def test_retrieved_experience_in_prompt(self):
        mem = ListMemory("gsm8k")
        llm = FakeLLM(["#### 7"])
        agent = MemoryAgent(self.env, llm, mem, consolidate_every=0)
        agent.solve(self.env.reset("train-0"))
        r = agent.solve(self.env.reset("test-0"), learn=False)
        self.assertEqual(r.retrieved_ids, [0])
        self.assertIn("Tom has 3 apples", llm.calls[-1][1][1]["content"])

    def test_consolidate_called_with_validator(self):
        calls = []

        class SpyMemory(ListMemory):
            def consolidate(self, iteration, env_desc, validator):
                calls.append((iteration, validator))

        agent = MemoryAgent(self.env, FakeLLM(["#### 7"]), SpyMemory("gsm8k"), consolidate_every=2)
        for tid in ["train-0", "train-2", "train-3"]:
            agent.solve(self.env.reset(tid))
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], 2)
        self.assertEqual(calls[0][1], agent.validate_rule)


class TestValidateRule(unittest.TestCase):
    def setUp(self):
        self.env = make_env()
        self.mem = ListMemory("gsm8k")

    def _sources(self):
        agent = MemoryAgent(self.env, FakeLLM(["#### 7"]), self.mem, consolidate_every=0)
        agent.solve(self.env.reset("train-0"))
        return self.mem.entries

    def test_rule_that_hurts_is_rejected(self):
        sources = self._sources()
        # 不带规则做对，带规则做错
        agent = MemoryAgent(self.env, FakeLLM(["#### 7", "#### 99"]), self.mem, consolidate_every=0)
        self.assertFalse(agent.validate_rule("bad rule", sources))

    def test_rule_that_helps_is_kept_and_memory_untouched(self):
        sources = self._sources()
        llm = FakeLLM(["#### 99", "#### 7"])
        agent = MemoryAgent(self.env, llm, self.mem, consolidate_every=0)
        self.assertTrue(agent.validate_rule("good rule", sources))
        self.assertEqual(len(self.mem.entries), 1)                       # 没有写入新经验
        with_rule_prompt = llm.calls[1][1][1]["content"]
        self.assertIn("good rule", with_rule_prompt)
        self.assertNotIn("Tom has 3 apples and buys", with_rule_prompt.split("[Current task]")[0])


class TestBaselines(unittest.TestCase):
    def test_null_memory(self):
        env = make_env()
        r = MemoryAgent(env, FakeLLM(["#### 7"]), NullMemory()).solve(env.reset("test-0"), learn=False)
        self.assertEqual((r.success, r.retrieved_ids), (True, []))

    def test_fixed_examples_are_constant_and_outside_stream(self):
        env = make_env()
        mem = FixedExamplesMemory(env, n=2, exclude={"train-0"})
        a = mem.retrieve(env.reset("test-0")).experiences
        b = mem.retrieve(env.reset("test-2")).experiences
        self.assertEqual([e.task_id for e in a], [e.task_id for e in b])
        self.assertNotIn("train-0", [e.task_id for e in a])
        self.assertTrue(all(e.content.rstrip().split("####")[-1].strip() for e in a))


class TestMetrics(unittest.TestCase):
    def test_log_and_export_curve(self):
        env = make_env()
        with tempfile.TemporaryDirectory() as d:
            tracker = MetricsTracker(d, "list_memory", "fake")
            agent = MemoryAgent(env, FakeLLM(["#### 7"]), ListMemory("gsm8k"), consolidate_every=0)
            for tid in env.test_ids(None):
                tracker.log_task(agent.solve(env.reset(tid), learn=False))
            curve = tracker.export()
            self.assertEqual(len(curve), 1)
            self.assertEqual(curve[0]["n"], 3)
            self.assertAlmostEqual(curve[0]["accuracy"], 1 / 3, places=3)


if __name__ == "__main__":
    unittest.main()
