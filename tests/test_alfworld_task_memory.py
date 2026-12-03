import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from agent.task_memory import (
    MAX_STATE_OUTPUT_CHARS,
    StructuredWorkingMemory,
    bound_visible_memory,
    parse_revision_output,
    parse_task_memory_output,
)
from envs.base import StepResult
from llm import prompts
from experiments.alfworld_task_memory import (
    EpisodeRunner,
    _write_run_metadata,
    eligible_task_ids,
    experiment_fingerprints,
    load_manifest,
)
from llm.client import LLMError


TASK_ID = "train/pick_and_place_simple-Apple-None-Fridge-1/trial_a"


def decision(action="look", *, goal="put apple away", subgoals=None, current_subgoal=None, facts=None,
             unknowns=None):
    subgoals = subgoals or ["find apple", "take apple", "place apple"]
    state = {"goal": goal, "subgoals": subgoals,
             "current_subgoal": current_subgoal or subgoals[0], "facts": facts or {},
             "unknowns": unknowns or [], "action": action}
    out = json.dumps(state)
    return out


def revision(*, evidence_step=None, missing="need location"):
    facts = {}
    if evidence_step is not None:
        facts = {"apple_seen": {"value": "apple at counter", "evidence_step": evidence_step}}
    return json.dumps({
        "missing_information": missing,
        "goal": "put apple away",
        "subgoals": ["check another location", "take apple", "place apple"],
        "current_subgoal": "check another location",
        "facts": facts,
        "unknowns": ["apple location"],
    })


class ToyEnv:
    name = "alfworld"

    def __init__(self, done_at=3, repeated=False, long_observation=0):
        self.done_at = done_at
        self.repeated = repeated
        self.long_observation = long_observation
        self.step_number = 0

    def reset(self, task_id):
        self.step_number = 0
        return SimpleNamespace(
            task_id=task_id,
            text="put some apple in fridge.",
            task_type="pick|apple",
            meta={"obs": "initial observation", "admissible": ["look", "go to counter"]},
        )

    def step(self, action):
        self.step_number += 1
        if self.repeated:
            obs = "Nothing changes."
        elif self.long_observation:
            obs = "observation " + str(self.step_number) + ": " + "x" * self.long_observation
        else:
            obs = f"observation-{self.step_number}"
        return StepResult(obs=obs, done=self.step_number >= self.done_at,
                          success=self.step_number >= self.done_at,
                          admissible_actions=["look", "go to counter"])


class ScriptedLLM:
    def __init__(self, actions=None, revisions=None, error=None):
        self.actions = list(actions or [])
        self.revisions = list(revisions or [])
        self.error = error
        self.calls = []
        self._usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "seconds": 0.0}

    def chat(self, messages, temperature=0, max_tokens=192, tag=""):
        self.calls.append({"tag": tag, "messages": messages, "max_tokens": max_tokens})
        if self.error is not None:
            raise self.error
        replies = self.revisions if tag == "revision" else self.actions
        output = replies.pop(0) if len(replies) > 1 else (replies[0] if replies else "Action: look")
        self._usage["calls"] += 1
        self._usage["prompt_tokens"] += 10
        self._usage["completion_tokens"] += 5
        return output

    def usage(self):
        return dict(self._usage)


class TestTaskMemoryParsing(unittest.TestCase):
    def test_stateful_prompt_uses_household_rules_without_conflicting_action_format(self):
        messages = prompts.alfworld_task_memory_messages(
            "put an object away", "room", "an object is here", ["look"],
            "No plan yet", [], 0,
        )
        system = messages[0]["content"]
        self.assertIn("Containers such as fridges", system)
        self.assertIn("Return only one JSON object", system)
        self.assertIn("subgoals", system)
        self.assertIn("evidence_step", system)
        self.assertNotIn("Think:", system)
        self.assertNotIn("Action:", system)

    def test_initial_update_and_future_evidence_rejected(self):
        action, state, audit = parse_task_memory_output(
            decision(facts={"apple": {"value": "seen", "evidence_step": 1}}),
            last_observed_step=0,
        )
        self.assertEqual(action, "look")
        self.assertIsNone(state)
        self.assertFalse(audit["accepted"])
        self.assertEqual(audit["reason"], "future_evidence")
        self.assertFalse(audit["evidence_semantics_checked"])

    def test_malformed_memory_keeps_action_recoverable(self):
        action, state, audit = parse_task_memory_output(
            "not json\nThink: continue\nAction: look", last_observed_step=0,
        )
        self.assertEqual(action, "")  # runner recovers the Action line with the shared parser
        self.assertIsNone(state)
        self.assertEqual(audit["reason"], "malformed_json")

    def test_stateful_output_rejects_duplicate_action_text(self):
        action, state, audit = parse_task_memory_output(
            decision() + "\nAction: look", last_observed_step=0,
        )
        self.assertEqual(action, "look")
        self.assertIsNone(state)
        self.assertEqual(audit["reason"], "non_json_output")

    def test_valid_state_and_revision_reference_bounds(self):
        action, state, audit = parse_task_memory_output(
            decision(facts={"apple": {"value": "at counter", "evidence_step": 0}}),
            last_observed_step=0,
        )
        self.assertEqual(action, "look")
        self.assertTrue(audit["accepted"])
        self.assertEqual(state["facts"]["apple"]["evidence_step"], 0)
        revised, missing, audit = parse_revision_output(revision(evidence_step=2), 1)
        self.assertIsNone(revised)
        self.assertEqual(missing, "need location")
        self.assertEqual(audit["reason"], "future_evidence")

    def test_memory_render_and_generic_clip_share_a_strict_character_cap(self):
        budget = 96
        structured = StructuredWorkingMemory(budget)
        large = {f"fact_{i}": {"value": "v" * 150, "evidence_step": 0} for i in range(2)}
        from agent.task_memory import validate_state_payload
        state, audit = validate_state_payload({"goal": "g" * 150,
                                               "subgoals": ["s" * 100],
                                               "current_subgoal": "s" * 100,
                                               "facts": large, "unknowns": ["u" * 150]}, 0)
        self.assertTrue(audit["accepted"])
        structured.accept(state)
        self.assertLessEqual(len(structured.render()), budget)
        self.assertLessEqual(len(bound_visible_memory("x" * 1000, budget)), budget)

    def test_state_character_cap_covers_plan_and_facts_together(self):
        facts = {f"fact_{i}": {"value": "v" * 150, "evidence_step": 0} for i in range(8)}
        _action, state, audit = parse_task_memory_output(
            decision(goal="goal " * 25, subgoals=["step " * 20] * 8,
                     current_subgoal="step " * 20, facts=facts),
            last_observed_step=0,
        )
        self.assertIsNone(state)
        self.assertEqual(audit["reason"], "state_payload_too_long")
        self.assertGreater(audit["state_payload_chars"], MAX_STATE_OUTPUT_CHARS)


class TestTaskMemoryRunner(unittest.TestCase):
    def test_action_only_responses_are_counted_as_rejected_memory_updates(self):
        llm = ScriptedLLM(actions=["Think: look around.\nAction: look"] * 2)
        result = EpisodeRunner(ToyEnv(done_at=2), llm, "understand", max_steps=2).run(TASK_ID)
        self.assertEqual(result["state_updates_attempted"], 2)
        self.assertEqual(result["state_updates_accepted"], 0)
        self.assertEqual(result["state_update_rejection_reasons"], {"malformed_json": 2})
        self.assertEqual(result["call_counts"], {"action": 2})
        self.assertTrue(all(step["structured_memory_after_decision"]["goal"] == ""
                            for step in result["trajectory"]))

    def test_malformed_structured_reply_retries_action_under_baseline_format_only(self):
        llm = ScriptedLLM(actions=["not json", "Action: look"])
        result = EpisodeRunner(ToyEnv(done_at=1), llm, "understand", max_steps=1).run(TASK_ID)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["call_counts"], {"action": 1, "action_retry": 1})
        retry_system = llm.calls[1]["messages"][0]["content"]
        self.assertIn("Action:", retry_system)
        self.assertEqual(result["state_updates_accepted"], 0)

    def test_understand_updates_from_observations_without_future_leakage_or_long_term_writes(self):
        class SpyEnv(ToyEnv):
            def __init__(self):
                super().__init__(done_at=3)
                self.long_term_writes = 0

            def push(self, *_args):
                self.long_term_writes += 1

            def end_task(self, *_args, **_kwargs):
                self.long_term_writes += 1

        llm = ScriptedLLM(actions=[
            decision(facts={"apple": {"value": "seen initially", "evidence_step": 0}}),
            decision(current_subgoal="take apple",
                     facts={"apple": {"value": "not observed yet", "evidence_step": 2}}),
            decision(current_subgoal="take apple",
                     facts={"apple": {"value": "confirmed", "evidence_step": 1}}),
            decision(current_subgoal="place apple",
                     facts={"apple": {"value": "confirmed", "evidence_step": 1}}),
        ])
        env = SpyEnv()
        env.done_at = 4
        result = EpisodeRunner(env, llm, "understand", max_steps=4).run(TASK_ID)
        self.assertEqual(result["status"], "completed")
        self.assertTrue(result["success"])
        self.assertTrue(result["trajectory"][0]["state_audit"]["accepted"])
        self.assertEqual(result["trajectory"][1]["state_audit"]["reason"], "future_evidence")
        self.assertTrue(result["trajectory"][2]["state_audit"]["accepted"])
        self.assertEqual(result["trajectory"][0]["structured_memory_after_decision"]["subgoals"],
                         ["find apple", "take apple", "place apple"])
        self.assertEqual(result["trajectory"][1]["structured_memory_after_decision"]["current_subgoal"],
                         "find apple")  # rejected update retains the previous state
        first_prompt = llm.calls[0]["messages"][1]["content"]
        self.assertIn("evidence_step: 0", first_prompt)
        self.assertNotIn("observation-1", first_prompt)
        second_prompt = llm.calls[1]["messages"][1]["content"]
        self.assertIn("Current observation evidence_step: 1", second_prompt)
        third_prompt = llm.calls[2]["messages"][1]["content"]
        self.assertIn("Current subgoal: find apple", second_prompt)
        self.assertIn("Observation step 1: Action issued: look", third_prompt)
        fourth_prompt = llm.calls[3]["messages"][1]["content"]
        self.assertIn("Current subgoal: take apple", fourth_prompt)
        self.assertEqual(env.long_term_writes, 0)
        self.assertEqual(result["input_tokens"], 40)
        self.assertEqual(result["output_tokens"], 20)

    def test_revision_pair_trigger_cooldown_cap_and_censored_progress(self):
        llm = ScriptedLLM(
            actions=[decision() for _ in range(7)],
            revisions=["malformed", revision(evidence_step=99)],
        )
        result = EpisodeRunner(ToyEnv(done_at=100, repeated=True), llm, "revise", max_steps=7).run(TASK_ID)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["revisions_attempted"], 2)
        self.assertEqual([r["step"] for r in result["revisions"]], [3, 6])
        self.assertEqual(result["call_counts"]["revision"], 2)
        self.assertTrue(all(call["max_tokens"] == 384 for call in result["call_records"]
                            if call["call_type"] == "action"))
        self.assertTrue(all(call["max_tokens"] == 256 for call in result["call_records"]
                            if call["call_type"] == "revision"))
        self.assertEqual([r["accepted"] for r in result["revisions"]], [False, False])
        self.assertEqual(result["revisions"][0]["audit"]["reason"], "malformed_json")
        self.assertEqual(result["revisions"][1]["audit"]["reason"], "future_evidence")
        first, second = [r["progress"] for r in result["revisions"]]
        self.assertEqual(len(first["steps"]), 4)
        self.assertEqual(len(second["steps"]), 1)
        self.assertTrue(first["censored"])
        self.assertTrue(second["censored"])
        self.assertTrue(first["trigger_pair_repeated"])
        self.assertTrue(second["trigger_pair_repeated"])
        self.assertEqual(first["invalid_action_count"], 0)

        success_llm = ScriptedLLM(
            actions=[decision() for _ in range(8)],
            revisions=[revision(), revision()],
        )
        success_result = EpisodeRunner(
            ToyEnv(done_at=8, repeated=True), success_llm, "revise", max_steps=8,
        ).run(TASK_ID)
        complete_window = success_result["revisions"][0]["progress"]
        self.assertEqual(len(complete_window["steps"]), 5)
        self.assertTrue(complete_window["success_within_window"])
        self.assertFalse(complete_window["censored"])

    def test_three_consecutive_raw_invalid_actions_trigger_revision(self):
        bad = decision("fly to moon")
        llm = ScriptedLLM(actions=[bad] * 4, revisions=[revision()])
        result = EpisodeRunner(ToyEnv(done_at=20), llm, "revise", max_steps=4).run(TASK_ID)
        self.assertEqual(result["raw_invalid_actions"], 4)
        self.assertEqual(result["revisions_attempted"], 1)
        self.assertEqual(result["revision_triggers"][0]["step"], 3)
        self.assertIn("three_consecutive_raw_invalid_actions",
                      result["revision_triggers"][0]["reasons"])
        self.assertEqual(result["revisions"][0]["progress"]["invalid_action_count"], 1)

    def test_visible_memory_budget_applies_to_generic_and_structured_conditions(self):
        budget = 100
        generic = EpisodeRunner(ToyEnv(done_at=2, long_observation=800),
                                ScriptedLLM(actions=["Action: look"] * 2),
                                "generic", max_steps=2, memory_budget_chars=budget).run(TASK_ID)
        understand = EpisodeRunner(
            ToyEnv(done_at=2, long_observation=800),
            ScriptedLLM(actions=[decision(goal="g" * 150), decision(goal="g" * 150)]),
            "understand", max_steps=2, memory_budget_chars=budget,
        ).run(TASK_ID)
        self.assertTrue(all(len(r["memory_visible_before_action"]) <= budget
                            for r in generic["trajectory"]))
        self.assertTrue(all(len(r["memory_visible_before_action"]) <= budget
                            for r in understand["trajectory"]))

    def test_formatting_recovery_is_separate_from_raw_invalid_actions(self):
        llm = ScriptedLLM(actions=["Think: I should inspect the room.",
                                   "Action: look", "Action: look"])
        result = EpisodeRunner(ToyEnv(done_at=2), llm, "generic", max_steps=2).run(TASK_ID)
        first = result["trajectory"][0]
        self.assertTrue(first["formatting_recovery"])
        self.assertIsNone(first["initial_raw_action"])
        self.assertEqual(first["retry_raw_action"], "look")
        self.assertTrue(first["retry_raw_action_valid"])
        self.assertFalse(first["decision_raw_invalid"])
        self.assertEqual(result["raw_invalid_actions"], 0)
        self.assertEqual(first["executed_action"], "look")
        self.assertTrue(all(c["max_tokens"] == 384 for c in result["call_records"]))

    def test_fake_environment_smoke_for_all_conditions(self):
        for condition in ("generic", "understand", "revise"):
            if condition == "generic":
                replies = ["Think: continue.\nAction: look"] * 2
            else:
                replies = [decision() for _ in range(2)]
            llm = ScriptedLLM(actions=replies)
            result = EpisodeRunner(ToyEnv(done_at=2), llm,
                                   condition, max_steps=2).run(TASK_ID)
            self.assertEqual(result["status"], "completed", condition)
            self.assertTrue(result["success"], condition)
            self.assertEqual(result["steps"], 2)
            self.assertEqual(result["total_tokens"], 30)
            self.assertTrue(all(c["max_tokens"] == 384 for c in result["call_records"]))
            second_prompt = llm.calls[1]["messages"][1]["content"]
            self.assertIn("Current observation evidence_step: 1", second_prompt)
            self.assertIn("Observation step 1: Action issued: look", second_prompt)

    def test_network_and_model_errors_are_distinct(self):
        network = EpisodeRunner(ToyEnv(), ScriptedLLM(error=LLMError("无法连接 endpoint")),
                                "generic").run(TASK_ID)
        model = EpisodeRunner(ToyEnv(), ScriptedLLM(error=LLMError("provider returned 400")),
                              "generic").run(TASK_ID)
        self.assertEqual(network["error_kind"], "network_error")
        self.assertEqual(model["error_kind"], "model_error")


class TestTaskMemoryRunnerFiles(unittest.TestCase):
    def test_manifest_validation_and_hash(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "manifest.json"
            path.write_text(json.dumps({"version": 1, "split": "train", "seed": 1,
                                        "task_ids": [TASK_ID], "counts": {}}), encoding="utf-8")
            manifest, digest = load_manifest(path)
            self.assertEqual(manifest["split"], "train")
            self.assertEqual(len(digest), 64)
            path.write_text(json.dumps({"version": 1, "split": "valid_seen",
                                        "task_ids": [TASK_ID]}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_manifest(path)

    def test_resume_retries_only_network_errors_and_skips_normal_failures(self):
        with tempfile.TemporaryDirectory() as temp:
            round_dir = Path(temp)
            task_ids = ["train/a", "train/b", "train/c", "train/d"]
            (round_dir / "episodes.jsonl").write_text(
                json.dumps({"task_id": "train/a", "status": "completed", "success": False}) + "\n",
                encoding="utf-8",
            )
            (round_dir / "errors.jsonl").write_text("\n".join([
                json.dumps({"task_id": "train/b", "error_kind": "network_error"}),
                json.dumps({"task_id": "train/c", "error_kind": "model_error"}),
            ]) + "\n", encoding="utf-8")
            self.assertEqual(eligible_task_ids(task_ids, round_dir, resume=True), ["train/b", "train/d"])
            self.assertEqual(eligible_task_ids(task_ids, round_dir, resume=False), task_ids)

    def test_resume_fingerprint_rejects_source_or_prompt_changes(self):
        manifest = {"split": "train", "task_ids": [TASK_ID], "version": 1}
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "run"
            out.mkdir()
            _write_run_metadata(out, manifest, "manifest-hash", "model", "ollama",
                                ["generic", "understand", "revise"], 3, 50, 1800, False)
            saved = json.loads((out / "run.json").read_text(encoding="utf-8"))
            self.assertIn("source", saved["fingerprints"])
            self.assertIn("prompts", saved["fingerprints"])
            self.assertEqual(saved["action_output_max_tokens"], 384)
            self.assertEqual(saved["revision_output_max_tokens"], 256)
            self.assertEqual(saved["state_output_max_chars"], MAX_STATE_OUTPUT_CHARS)
            _write_run_metadata(out, manifest, "manifest-hash", "model", "ollama",
                                ["generic", "understand", "revise"], 3, 50, 1800, True)
            saved["fingerprints"]["prompts"]["task_memory_system"] = "changed"
            (out / "run.json").write_text(json.dumps(saved), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "fingerprints"):
                _write_run_metadata(out, manifest, "manifest-hash", "model", "ollama",
                                    ["generic", "understand", "revise"], 3, 50, 1800, True)
            self.assertTrue(experiment_fingerprints()["source"])


if __name__ == "__main__":
    unittest.main()
