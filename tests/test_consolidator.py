"""已确定的评分与总结契约；不调用真实模型，不代替环境验证。"""
from types import SimpleNamespace
import unittest

from index.consolidator import Consolidator


class ConsolidatorTests(unittest.TestCase):
    def setUp(self):
        self.consolidator = Consolidator()

    def test_known_importance_values(self):
        fresh = SimpleNamespace(relevance=1.0, outcome=1.0, access_count=0)
        slow_success = SimpleNamespace(relevance=1.0, outcome=0.56, access_count=0)
        failure = SimpleNamespace(relevance=1.0, outcome=-1.0, access_count=0)
        self.assertAlmostEqual(self.consolidator.importance(fresh), 1.2)
        self.assertAlmostEqual(self.consolidator.importance(slow_success), 0.76)
        self.assertAlmostEqual(self.consolidator.importance(failure), 0.5)
        self.assertGreater(self.consolidator.importance(fresh),
                           self.consolidator.importance(slow_success))
        self.assertGreater(self.consolidator.importance(slow_success),
                           self.consolidator.importance(failure))

    def test_usage_and_decay_affect_importance(self):
        item = SimpleNamespace(relevance=1.0, outcome=0.5, access_count=0)
        initial = self.consolidator.importance(item)
        item.access_count = 5
        used = self.consolidator.importance(item)
        self.assertGreater(used, initial)
        item.relevance *= 0.95
        self.assertAlmostEqual(self.consolidator.importance(item), used * 0.95)

    def test_invalid_scores_are_not_silently_accepted(self):
        for field, value in [("relevance", float("inf")), ("relevance", float("nan")),
                             ("outcome", 2), ("outcome", float("inf")),
                             ("access_count", -1), ("access_count", 1.5)]:
            item = SimpleNamespace(relevance=1, outcome=1, access_count=0)
            setattr(item, field, value)
            with self.subTest(field=field, value=value):
                with self.assertRaises(ValueError):
                    self.consolidator.importance(item)

    def test_summary_uses_c_client_contract_and_both_outcomes(self):
        sources = [
            SimpleNamespace(entry_id=1, task_text="A math question", content="wrong",
                            outcome=-1, reflection="Check the units"),
            SimpleNamespace(entry_id=2, task_text="A similar question", content="correct",
                            outcome=1, reflection=None),
        ]
        calls = []

        class Client:
            def chat(self, messages, *, max_tokens, tag):
                calls.append((messages, max_tokens, tag))
                return "  Convert quantities to the same units before calculating.  "

        result = self.consolidator._summarize_rule(sources, Client(), "小学数学应用题")
        self.assertEqual(result, "Convert quantities to the same units before calculating.")
        messages, max_tokens, tag = calls[0]
        self.assertEqual((max_tokens, tag), (256, "summarize"))
        for evidence in ("小学数学应用题", "Check the units", "wrong", "correct"):
            self.assertIn(evidence, messages[1]["content"])

    def test_summary_errors_propagate(self):
        source = SimpleNamespace(entry_id=1, task_text="task", content="action",
                                 outcome=1, reflection=None)

        class BrokenClient:
            def chat(self, *args, **kwargs):
                raise ConnectionError("network unavailable")

        with self.assertRaises(ConnectionError):
            self.consolidator._summarize_rule([source], BrokenClient(), "environment")
        with self.assertRaises(ValueError):
            self.consolidator._summarize_rule([], BrokenClient(), "environment")

    def test_empty_rule_is_not_accepted(self):
        source = SimpleNamespace(entry_id=1, task_text="task", content="action",
                                 outcome=1, reflection=None)

        class EmptyClient:
            def chat(self, *args, **kwargs):
                return "  "

        with self.assertRaises(ValueError):
            self.consolidator._summarize_rule([source], EmptyClient(), "environment")


if __name__ == "__main__":
    unittest.main()
