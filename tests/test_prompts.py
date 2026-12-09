import unittest

from llm.prompts import build_messages
from memory.entry import MemoryEntry


def entry(i, text, outcome=1.0, reflection=None):
    return MemoryEntry(entry_id=i, kind="experience", env="gsm8k", task_id=f"train-{i}",
                       task_text=text, task_type="other", embedding=[], content=f"solution {i}",
                       outcome=outcome, reflection=reflection)


class TestBuildMessages(unittest.TestCase):
    def test_sections_and_order(self):
        rule = entry(9, "")
        rule.content = "Always convert percents to decimals."
        msgs = build_messages("SYS", "QUESTION", rules=[rule],
                              experiences=[entry(1, "p1"), entry(2, "p2", -1.0, "forgot to subtract")])
        self.assertEqual(msgs[0], {"role": "system", "content": "SYS"})
        user = msgs[1]["content"]
        self.assertLess(user.index("[Rules"), user.index("[Similar"))
        self.assertLess(user.index("[Similar"), user.index("[Current task]"))
        self.assertIn("Solution: solution 1", user)
        self.assertIn("Mistake to avoid: forgot to subtract", user)
        self.assertNotIn("solution 2", user)          # 失败经验只给反思

    def test_limits(self):
        msgs = build_messages("S", "Q", experiences=[entry(i, f"p{i}") for i in range(10)])
        self.assertEqual(msgs[1]["content"].count("Problem:"), 3)

    def test_truncation_drops_experiences_before_rules(self):
        rule = entry(9, "")
        rule.content = "short rule"
        long = [entry(i, "x" * 2000) for i in range(3)]
        user = build_messages("S", "Q", rules=[rule], experiences=long, max_tokens=1200)[1]["content"]
        self.assertIn("short rule", user)
        self.assertLess(user.count("Problem:"), 3)
        self.assertIn("[Current task]\nQ", user)

    def test_truncation_drops_oldest_history_first(self):
        history = [f"step {i} " + "y" * 400 for i in range(15)]
        user = build_messages("S", "Q", experiences=[entry(1, "p1")], history=history,
                              max_tokens=1000)[1]["content"]
        self.assertIn("step 14", user)
        self.assertNotIn("step 0 ", user)
        self.assertIn("Problem: p1", user)


if __name__ == "__main__":
    unittest.main()
