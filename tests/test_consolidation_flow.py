"""按 A 的公开接口模拟存储，验证 B 的完整流程；不代替 A/C 联调。"""
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
import unittest

from index.consolidator import ConsolidationConfig, Consolidator


def experience(entry_id, *, task_type="heat|apple", outcome=1.0,
               embedding=None, env="alfworld", task_id=None, **overrides):
    values = dict(entry_id=entry_id, kind="experience", env=env,
                  task_id=f"train-{entry_id}" if task_id is None else task_id,
                  task_text=f"task {entry_id}", task_type=task_type,
                  embedding=[1.0, 0.0] if embedding is None else embedding,
                  content=f"trajectory {entry_id}", outcome=outcome,
                  relevance=1.0, access_count=0, reflection=None,
                  source_ids=[], created_at=0)
    values.update(overrides)
    return SimpleNamespace(**values)


class MemoryDouble:
    """数据语义按 A 的确认实现，公开返回副本，防止 B 直接修改存储。"""

    def __init__(self, entries):
        self._entries = {e.entry_id: deepcopy(e) for e in entries}
        self._tasks = {e.entry_id: [e.task_id] if e.task_id else [] for e in entries}
        self.merges = []
        self.removes = []
        self.rules = []
        self.decays = []
        self._next_id = max(self._entries, default=0) + 1

    def entries(self, kind=None):
        return [deepcopy(e) for e in self._entries.values() if kind is None or e.kind == kind]

    def get(self, entry_id):
        return deepcopy(self._entries.get(entry_id))

    def merged_task_ids(self, keep_id):
        return list(self._tasks.get(keep_id, []))

    def merge(self, keep_id, drop_ids):
        self.merges.append((keep_id, list(drop_ids)))
        keep = self._entries[keep_id]
        for entry_id in drop_ids:
            drop = self._entries.pop(entry_id)
            keep.access_count += drop.access_count
            keep.relevance = max(keep.relevance, drop.relevance)
            keep.outcome = max((keep.outcome, drop.outcome), key=abs)
            keep.source_ids = sorted(set(keep.source_ids + [entry_id] + drop.source_ids))
            notes = [note for note in (keep.reflection, drop.reflection) if note]
            keep.reflection = "；".join(dict.fromkeys(notes)) or None
            self._tasks[keep_id] = sorted(set(self._tasks[keep_id] + self._tasks.pop(entry_id)))

    def add_rule(self, text, task_type, source_ids):
        live = [self._entries[i] for i in source_ids if i in self._entries]
        self.rules.append((text, task_type, list(source_ids)))
        rule = experience(self._next_id, kind="rule", task_id="",
                          task_type=task_type, source_ids=list(source_ids),
                          content=text, env=live[0].env if live else "alfworld",
                          outcome=sum(e.outcome for e in live) / len(live) if live else 0)
        self._entries[rule.entry_id] = rule
        self._next_id += 1
        return deepcopy(rule)

    def remove(self, entry_id):
        self.removes.append(entry_id)
        self._entries.pop(entry_id, None)
        self._tasks.pop(entry_id, None)

    def decay_relevance(self, factor):
        self.decays.append(factor)
        for entry in self._entries.values():
            entry.relevance *= factor


class Summarizer:
    def __init__(self):
        self.calls = []

    def chat(self, messages, *, max_tokens, tag):
        self.calls.append(messages)
        return "Check units before calculating."


def cfg(**changes):
    return replace(ConsolidationConfig(), PRUNE_KEEP_RATIO=1.0,
                   RELEVANCE_DECAY=1.0, **changes)


class ConsolidationFlowTests(unittest.TestCase):
    def test_merge_once_no_extra_remove_and_expanded_task_ids(self):
        memory = MemoryDouble([experience(i, access_count=i) for i in range(1, 4)])
        calls = []
        def validator(rule, sources):
            calls.append(sources)
            return True
        consolidator = Consolidator(cfg())
        report = consolidator.run(memory, 50, Summarizer(), "math", validator)
        self.assertEqual((report.before, report.merged, report.new_rules,
                          report.pruned, report.after), (3, 2, 1, 0, 2))
        self.assertEqual(len(memory.merges), 1)
        self.assertEqual(memory.merges[0][0], 3)
        self.assertEqual(set(memory.merges[0][1]), {1, 2})
        self.assertEqual(memory.removes, [])
        self.assertEqual({e.task_id for e in calls[0]}, {"train-1", "train-2", "train-3"})
        self.assertEqual(memory.rules[0][2], [3])
        self.assertEqual(memory.get(3).source_ids, [1, 2])
        self.assertIsNone(memory.get(1))

    def test_different_environments_fine_keys_and_opposite_signs_do_not_merge(self):
        entries = [experience(1, task_type="heat|apple"),
                   experience(2, task_type="heat|apple", outcome=0),
                   experience(3, task_type="heat|apple", outcome=-1),
                   experience(4, task_type="heat|pear"),
                   experience(5, task_type="heat|apple", env="another-test-env")]
        memory = MemoryDouble(entries)
        report = Consolidator(cfg(USE_RULES=False)).run(memory, 50, None, "")
        self.assertEqual(report.merged, 0)
        self.assertEqual(memory.merges, [])

    def test_same_sign_different_scores_merge_using_a_field_policy(self):
        # 较低分经验因访问次数较多而成为 keep；A 仍把 outcome 更新为 +1。
        entries = [experience(1, outcome=0.6, access_count=20, created_at=9),
                   experience(2, outcome=1.0, access_count=1, created_at=10)]
        memory = MemoryDouble(entries)
        report = Consolidator(cfg(USE_RULES=False)).run(memory, 50, None, "household tasks")
        self.assertEqual(report.merged, 1)
        self.assertEqual(memory.merges, [(1, [2])])
        keep = memory.get(1)
        self.assertEqual(keep.outcome, 1.0)
        self.assertEqual(keep.access_count, 21)
        self.assertEqual(keep.created_at, 9)
        self.assertEqual(memory.removes, [])

    def test_non_transitive_similarity_does_not_merge_entire_chain(self):
        import math
        entries = [experience(i + 1, embedding=[math.cos(math.radians(angle)),
                                                math.sin(math.radians(angle))])
                   for i, angle in enumerate([0, 12, 24])]
        memory = MemoryDouble(entries)
        report = Consolidator(cfg(USE_RULES=False)).run(memory, 50, None, "")
        self.assertEqual(report.merged, 1)
        self.assertEqual({e.entry_id for e in memory.entries()}, {1, 3})

    def test_choose_keep_by_importance_then_recency_then_id(self):
        entries = [experience(1, created_at=4), experience(2, created_at=5),
                   experience(3, created_at=5)]
        memory = MemoryDouble(entries)
        Consolidator(cfg(USE_RULES=False)).run(memory, 50, None, "")
        self.assertEqual(len(memory.merges), 1)
        self.assertEqual(memory.merges[0][0], 2)
        self.assertEqual(set(memory.merges[0][1]), {1, 3})

    def test_failure_priority_and_pending_categories_survive_next_run(self):
        entries = ([experience(i, task_type="success") for i in range(1, 4)] +
                   [experience(i, task_type="failure", outcome=-1) for i in range(4, 7)])
        memory = MemoryDouble(entries)
        consolidator = Consolidator(cfg(SUMMARIZE_MAX_CATEGORIES=1))
        consolidator.run(memory, 50, Summarizer(), "math", lambda *_: True)
        self.assertEqual([r[1] for r in memory.rules], ["failure"])
        consolidator.run(memory, 100, Summarizer(), "math", lambda *_: True)
        self.assertEqual([r[1] for r in memory.rules], ["failure", "success"])
        consolidator.run(memory, 150, Summarizer(), "math", lambda *_: True)
        self.assertEqual(len(memory.rules), 2)

    def test_sampling_is_deterministic_deduplicated_and_balanced(self):
        memory = MemoryDouble([experience(i, outcome=1 if i < 8 else -1) for i in range(1, 11)])
        consolidator = Consolidator(cfg())
        sources = memory.entries("experience")
        selected = consolidator._select_validation_sources(memory, sources, 50)
        repeated = consolidator._select_validation_sources(memory, sources[::-1], 50)
        self.assertEqual([s.task_id for s in selected], [s.task_id for s in repeated])
        self.assertEqual(len({e.task_id for e in selected}), 5)
        self.assertTrue(any(s.outcome > 0 for s in selected))
        self.assertTrue(any(s.outcome < 0 for s in selected))
        memory._tasks[1] = ["train-1", "train-1"]
        self.assertEqual(len(consolidator._select_validation_sources(
            memory, [sources[0], sources[0]], 50)), 1)

    def test_new_evaluator_pairs_each_task_and_rejects_regression(self):
        memory = MemoryDouble([experience(i) for i in range(1, 4)])
        calls = []
        def evaluator(task_id, rule):
            calls.append((task_id, rule))
            return rule is None
        report = Consolidator(cfg()).run(memory, 50, Summarizer(), "math", evaluator=evaluator)
        self.assertEqual((report.new_rules, report.rejected_rules), (0, 1))
        self.assertEqual(len(calls), 6)
        for baseline, candidate in zip(calls[::2], calls[1::2]):
            self.assertEqual(baseline[0], candidate[0])
            self.assertIsNone(baseline[1])
            self.assertIsInstance(candidate[1], str)
        self.assertEqual(memory.rules, [])

    def test_validation_error_propagates_without_pruning_or_consuming_category(self):
        memory = MemoryDouble([experience(i) for i in range(1, 4)])
        consolidator = Consolidator(cfg())
        def broken(*args):
            raise ConnectionError("network unavailable")
        with self.assertLogs("index.consolidator", level="WARNING") as logs:
            with self.assertRaises(ConnectionError):
                consolidator.run(memory, 50, Summarizer(), "math", broken)
        self.assertIn("pending_retry", logs.output[0])
        self.assertNotIn("network unavailable", logs.output[0])
        pending = consolidator.pending_validations()
        self.assertEqual(len(pending), 1)
        self.assertEqual(pending[0]["status"], "pending_retry")
        self.assertEqual(pending[0]["error_type"], "ConnectionError")
        self.assertEqual(set(pending[0]["task_ids"]), {"train-1", "train-2", "train-3"})
        pending[0]["task_ids"].clear()
        self.assertEqual(len(consolidator.pending_validations()[0]["task_ids"]), 3)
        self.assertEqual(memory.rules, [])
        self.assertEqual(memory.decays, [])
        self.assertEqual(memory.removes, [])
        report = consolidator.run(memory, 50, Summarizer(), "math", lambda *_: True)
        self.assertEqual(report.new_rules, 1)
        self.assertEqual(report.rejected_rules, 0)
        self.assertEqual(consolidator.pending_validations(), [])

    def test_non_boolean_validator_does_not_count_as_a_failure(self):
        memory = MemoryDouble([experience(i) for i in range(1, 4)])
        consolidator = Consolidator(cfg())
        with self.assertLogs("index.consolidator", level="WARNING"):
            with self.assertRaises(TypeError):
                consolidator.run(memory, 50, Summarizer(), "math", lambda *_: None)
        self.assertEqual(memory.rules, [])
        self.assertEqual(consolidator.pending_validations()[0]["error_type"], "TypeError")

    def test_missing_tasks_do_not_pass_zero_vs_zero(self):
        memory = MemoryDouble([experience(i, task_id="") for i in range(1, 4)])
        summarizer = Summarizer()
        consolidator = Consolidator(cfg())
        with self.assertLogs("index.consolidator", level="WARNING"):
            with self.assertRaisesRegex(ValueError, "no valid source tasks"):
                consolidator.run(memory, 50, summarizer, "math", lambda *_: True)
        self.assertEqual(consolidator.pending_validations()[0]["status"], "pending_retry")
        self.assertEqual(consolidator.export_state()["accounted_ids"], [])
        self.assertEqual(memory.decays, [])
        self.assertEqual(summarizer.calls, [])
        self.assertEqual(memory.rules, [])

    def test_get_none_after_validation_does_not_create_sourceless_rule(self):
        memory = MemoryDouble([experience(i) for i in range(1, 4)])
        def validator(*args):
            # 模拟来源已经被其他操作删除；实际 C 验证应只读。
            memory._entries.clear()
            return True
        consolidator = Consolidator(cfg())
        with self.assertLogs("index.consolidator", level="WARNING"):
            with self.assertRaisesRegex(ValueError, "all rule sources were removed"):
                consolidator.run(memory, 50, Summarizer(), "math", validator)
        self.assertEqual(consolidator.pending_validations()[0]["status"], "pending_retry")
        self.assertEqual(consolidator.export_state()["accounted_ids"], [])
        self.assertEqual(memory.rules, [])

    def test_c_rejects_illegal_training_source_with_value_error(self):
        memory = MemoryDouble([experience(i) for i in range(1, 4)])
        consolidator = Consolidator(cfg())
        def validator(rule, sources):
            raise ValueError("source is outside the training whitelist")
        with self.assertLogs("index.consolidator", level="WARNING"):
            with self.assertRaises(ValueError):
                consolidator.run(memory, 50, Summarizer(), "household tasks", validator)
        self.assertEqual(memory.rules, [])
        self.assertEqual(memory.decays, [])
        self.assertEqual(consolidator.export_state()["accounted_ids"], [])
        self.assertEqual(consolidator.pending_validations()[0]["error_type"], "ValueError")

    def test_pending_retry_followed_by_real_false_is_counted_as_rejection(self):
        memory = MemoryDouble([experience(i) for i in range(1, 4)])
        consolidator = Consolidator(cfg())
        def broken(*args):
            raise TimeoutError("temporary network problem")
        with self.assertLogs("index.consolidator", level="WARNING"):
            with self.assertRaises(TimeoutError):
                consolidator.run(memory, 50, Summarizer(), "household tasks", broken)
        report = consolidator.run(memory, 50, Summarizer(), "household tasks", lambda *_: False)
        self.assertEqual((report.new_rules, report.rejected_rules), (0, 1))
        self.assertEqual(consolidator.pending_validations(), [])
        self.assertEqual(memory.rules, [])

    def test_evaluator_exception_is_pending_not_a_completed_failed_comparison(self):
        memory = MemoryDouble([experience(i) for i in range(1, 4)])
        consolidator = Consolidator(cfg())
        def evaluator(task_id, rule):
            if rule is None:
                return True
            raise RuntimeError("environment or parsing error")
        with self.assertLogs("index.consolidator", level="WARNING"):
            with self.assertRaises(RuntimeError):
                consolidator.run(memory, 50, Summarizer(), "household tasks", evaluator=evaluator)
        self.assertEqual(memory.rules, [])
        self.assertEqual(memory.decays, [])
        self.assertEqual(consolidator.pending_validations()[0]["error_type"], "RuntimeError")

    def test_validator_and_evaluator_cannot_be_supplied_together(self):
        memory = MemoryDouble([experience(i) for i in range(1, 4)])
        with self.assertRaisesRegex(ValueError, "not both"):
            Consolidator(cfg()).run(memory, 50, Summarizer(), "household tasks",
                                    lambda *_: True, evaluator=lambda *_: True)
        self.assertEqual(memory.merges, [])

    def test_pruning_uses_latest_scores_and_preserves_valid_rules(self):
        entries = [experience(i, embedding=[float(j == i) for j in range(1, 6)],
                              relevance=i) for i in range(1, 6)]
        entries += [experience(10, kind="rule", relevance=0.3),
                    experience(11, kind="rule", relevance=0.8)]
        memory = MemoryDouble(entries)
        config = replace(ConsolidationConfig(), USE_RULES=False)
        report = Consolidator(config).run(memory, 50, None, "math")
        self.assertEqual(set(memory.removes), {1, 10})
        self.assertIsNotNone(memory.get(11))
        self.assertEqual(report.pruned, 2)
        self.assertEqual(report.before - report.merged + report.new_rules - report.pruned,
                         report.after)

    def test_capacity_counts_protected_rules(self):
        entries = [experience(i, embedding=[float(j == i) for j in range(1, 5)])
                   for i in range(1, 5)]
        entries.append(experience(10, kind="rule"))
        memory = MemoryDouble(entries)
        report = Consolidator(cfg(USE_RULES=False, MEMORY_CAPACITY=3)).run(memory, 50, None, "")
        self.assertEqual(report.after, 3)
        self.assertIsNotNone(memory.get(10))
        self.assertEqual(report.pruned, 2)

    def test_small_memory_rounds_keep_count_up(self):
        memory = MemoryDouble([experience(1)])
        report = Consolidator(replace(ConsolidationConfig(), USE_RULES=False)).run(
            memory, 50, None, "")
        self.assertEqual(report.after, 1)

    def test_validator_is_required_before_any_mutation(self):
        memory = MemoryDouble([experience(i) for i in range(1, 4)])
        with self.assertRaises(ValueError):
            Consolidator(cfg()).run(memory, 50, Summarizer(), "math")
        self.assertEqual(memory.merges, [])

    def test_restore_state_does_not_summarize_existing_experiences_again(self):
        memory = MemoryDouble([experience(i) for i in range(1, 4)])
        first = Consolidator(cfg())
        first.run(memory, 50, Summarizer(), "household tasks", lambda *_: True)
        state = first.export_state()
        restored = Consolidator(cfg())
        restored.restore_state(state)
        state["accounted_ids"].clear()
        report = restored.run(memory, 100, Summarizer(), "household tasks", lambda *_: True)
        self.assertEqual(report.new_rules, 0)
        self.assertEqual(len(memory.rules), 1)
        self.assertEqual(restored.export_state()["accounted_ids"], [1, 2, 3])

    def test_bad_state_does_not_replace_valid_state(self):
        consolidator = Consolidator(cfg())
        consolidator.restore_state({"version": 1, "accounted_ids": [1, 2]})
        for state in (None, {}, {"version": True, "accounted_ids": []},
                      {"version": 2, "accounted_ids": []},
                      {"version": 1, "accounted_ids": [True]},
                      {"version": 1, "accounted_ids": "1,2"}):
            with self.subTest(state=state):
                with self.assertRaises(ValueError):
                    consolidator.restore_state(state)
                self.assertEqual(consolidator.export_state()["accounted_ids"], [1, 2])

    def test_new_experiences_accumulate_across_merges_and_rounds(self):
        memory = MemoryDouble([experience(i) for i in range(1, 4)])
        consolidator = Consolidator(cfg())
        consolidator.run(memory, 50, Summarizer(), "household tasks", lambda *_: True)
        self.assertEqual(len(memory.rules), 1)
        for i in range(10, 13):
            memory._entries[i] = experience(i)
            memory._tasks[i] = [f"train-{i}"]
            memory._next_id = i + 1
            report = consolidator.run(memory, i * 50, Summarizer(), "household tasks",
                                      lambda *_: True)
            self.assertEqual(report.new_rules, 1 if i == 12 else 0)
        self.assertEqual(len(memory.rules), 2)

    def test_prompt_budget_raises_before_model_call_and_keeps_category_pending(self):
        memory = MemoryDouble([experience(i) for i in range(1, 4)])
        consolidator = Consolidator(cfg(), summary_max_chars=50)
        summarizer = Summarizer()
        with self.assertRaisesRegex(ValueError, "character budget"):
            consolidator.run(memory, 50, summarizer, "household tasks", lambda *_: True)
        self.assertEqual(summarizer.calls, [])
        self.assertEqual(memory.decays, [])
        self.assertEqual(consolidator.export_state()["accounted_ids"], [])
        consolidator.summary_max_chars = None
        report = consolidator.run(memory, 50, summarizer, "household tasks", lambda *_: True)
        self.assertEqual(report.new_rules, 1)

    def test_zero_summary_quota_can_consolidate_without_validation(self):
        memory = MemoryDouble([experience(i) for i in range(1, 4)])
        report = Consolidator(cfg(SUMMARIZE_MAX_CATEGORIES=0)).run(memory, 50, None, "")
        self.assertEqual(report.new_rules, 0)
        self.assertEqual(report.merged, 2)

    def test_missing_public_interface_fails_before_any_mutation(self):
        memory = MemoryDouble([experience(i) for i in range(1, 4)])
        memory.merged_task_ids = None
        with self.assertRaisesRegex(TypeError, "merged_task_ids"):
            Consolidator(cfg()).run(memory, 50, Summarizer(), "household tasks", lambda *_: True)
        self.assertEqual(memory.merges, [])
        self.assertEqual(memory.decays, [])

    def test_invalid_configuration_is_rejected(self):
        for change in ({"IMPORTANCE_OUTCOME_BIAS": float("nan")},
                       {"IMPORTANCE_OUTCOME_BIAS": -1},
                       {"RULE_MIN_RELEVANCE": float("inf")}, {"SEED": 1.5}):
            with self.subTest(change=change):
                with self.assertRaises(ValueError):
                    Consolidator(cfg(**change))
        with self.assertRaises(ValueError):
            Consolidator(cfg(), summary_max_chars=0)

    def test_coarse_category_summarizes_across_fine_keys_without_merging_them(self):
        entries = [
            experience(1, task_type="clean|plate", outcome=1.0),
            experience(2, task_type="clean|dishsponge", outcome=-1.0),
            experience(3, task_type="clean|bowl", outcome=-1.0),
        ]
        memory = MemoryDouble(entries)
        report = Consolidator(cfg()).run(memory, 50, Summarizer(), "household tasks", lambda *_: True)
        self.assertEqual(report.merged, 0)
        self.assertEqual(report.new_rules, 1)
        self.assertEqual(memory.rules[0][1], "clean")
        self.assertEqual(set(memory.rules[0][2]), {1, 2, 3})

    def test_prune_respects_min_threshold_and_protects_sole_category_success(self):
        entries = [
            experience(1, task_type="pick|apple", outcome=0.56, embedding=[1.0, 0.0, 0.0]),
            experience(2, task_type="pick|bread", outcome=-1.0, embedding=[0.0, 1.0, 0.0]),
            experience(3, task_type="pick|mug", outcome=-1.0, embedding=[0.0, 0.0, 1.0]),
        ]
        small = MemoryDouble(entries)
        report_small = Consolidator(replace(ConsolidationConfig(), USE_RULES=False, PRUNE_MIN_EXPERIENCES=5)).run(
            small, 50, None, "")
        self.assertEqual(report_small.pruned, 0)

        # 超过起剪门槛且唯一成功经验虽因低 relevance 分数最低，但在未超总容量时应被保底保留，改为剪掉失败经验。
        entries_protected = [
            experience(1, task_type="pick_two|soapbar", outcome=0.56, relevance=0.1, embedding=[1.0, 0.0, 0.0]),
            experience(2, task_type="pick_two|keychain", outcome=-1.0, relevance=1.0, embedding=[0.0, 1.0, 0.0]),
            experience(3, task_type="clean|plate", outcome=-1.0, relevance=1.0, embedding=[0.0, 0.0, 1.0]),
            experience(4, task_type="clean|bowl", outcome=1.0, relevance=1.0, embedding=[0.5, 0.5, 0.0]),
            experience(5, task_type="heat|apple", outcome=1.0, relevance=1.0, embedding=[0.5, 0.0, 0.5]),
        ]
        mem = MemoryDouble(entries_protected)
        report = Consolidator(replace(ConsolidationConfig(), USE_RULES=False, PRUNE_MIN_EXPERIENCES=5,
                                      PRUNE_KEEP_RATIO=0.8)).run(mem, 50, None, "")
        self.assertEqual(report.pruned, 1)
        self.assertIsNotNone(mem.get(1))
        self.assertIsNone(mem.get(2))

        # 超过硬容量上限 MEMORY_CAPACITY 时仍必须严格遵守容量限制。
        cap_mem = MemoryDouble(entries_protected[:3])
        cap_report = Consolidator(replace(ConsolidationConfig(), USE_RULES=False, MEMORY_CAPACITY=1)).run(
            cap_mem, 50, None, "")
        self.assertEqual(cap_report.after, 1)


if __name__ == "__main__":
    unittest.main()
