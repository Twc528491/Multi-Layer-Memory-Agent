"""Unit tests for the Pareto step-aware rule validation gate in validate_alfworld_rule."""
from types import SimpleNamespace

import pytest

import agent.alfworld_validation as val_mod


class _DummyEvaluator:
    def __init__(self, outcomes):
        # outcomes: dict[(task_id, has_rule)] -> (success, steps)
        self._outcomes = outcomes
        self.results = {}

    def __enter__(self):
        return self

    def __exit__(self, *error):
        return False


@pytest.mark.parametrize(
    "outcomes,expected",
    [
        # Tied wins (1 == 1) but strictly slower with rule (29 > 17 steps) -> reject
        (
            {("t1", False): (True, 17), ("t1", True): (True, 29)},
            False,
        ),
        # Tied wins (1 == 1) and strictly faster with rule (11 < 21 steps) -> accept
        (
            {("t1", False): (True, 21), ("t1", True): (True, 11)},
            True,
        ),
        # Tied wins (1 == 1) and equal steps (4 == 4) -> accept (non-regression)
        (
            {("t1", False): (True, 4), ("t1", True): (True, 4)},
            True,
        ),
        # Strictly more wins (2 > 1) even if steps increase -> accept
        (
            {
                ("t1", False): (True, 10),
                ("t1", True): (True, 15),
                ("t2", False): (False, 50),
                ("t2", True): (True, 40),
            },
            True,
        ),
        # Strictly fewer wins (0 < 1) -> reject
        (
            {("t1", False): (True, 10), ("t1", True): (False, 50)},
            False,
        ),
    ],
)
def test_validate_alfworld_rule_pareto_step_gate(monkeypatch, outcomes, expected):
    tids = sorted({tid for tid, _ in outcomes})
    sources = [SimpleNamespace(task_id=tid) for tid in tids]
    dummy = _DummyEvaluator(outcomes)

    class _DummyAgent:
        def __init__(self):
            self._rule_evaluator = None
            self.validation_records = []

        def evaluate_rule(self, task_id, rule_text=None):
            has_rule = rule_text is not None
            ok, steps = outcomes[task_id, has_rule]
            self._rule_evaluator.results[task_id, has_rule] = {"success": ok, "steps": steps}
            return ok

    monkeypatch.setattr(val_mod, "RuleEvaluation", lambda agent, task_ids, rule: dummy)
    ag = _DummyAgent()
    assert val_mod.validate_alfworld_rule(ag, "candidate rule", sources) is expected
    assert len(ag.validation_records) == 1
    assert ag.validation_records[0]["passed"] is expected
