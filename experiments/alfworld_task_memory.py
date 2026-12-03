"""A/B/C task-memory pilot for ALFWorld (generic, understand, revise).

The runner is deliberately separate from MemoryAgent: it freezes long-term memory,
uses only within-episode working memory, and consumes a frozen protocol manifest.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import hashlib
import inspect
import json
import os
from pathlib import Path
import threading
import time
import traceback
from typing import Any

import config
from agent.generic_working import GenericWorkingMemory
from agent.task_memory import (
    MAX_STATE_OUTPUT_CHARS,
    VISIBLE_MEMORY_MAX_CHARS,
    StructuredWorkingMemory,
    bound_visible_memory,
    parse_revision_output,
    parse_task_memory_output,
)
from envs.alfworld_env import ALFWorldEnv, SPLITS
from envs.base import Task
from llm import prompts
from llm.client import LLMClient

CONFIGS = ("generic", "understand", "revise")
MAX_REVISION_ATTEMPTS = 2
REPEAT_TRIGGER_COUNT = 3
INVALID_TRIGGER_COUNT = 3
POST_REVISION_STEPS = 5
DEFAULT_MODEL = "Qwen/Qwen3.5-4B"
DEFAULT_PROVIDER = "siliconflow"
ACTION_OUTPUT_MAX_TOKENS = 384
REVISION_OUTPUT_MAX_TOKENS = 256
TERMINAL_ERROR_KINDS = {"model_error", "environment_error", "unexpected_error"}
_WORKER: dict[tuple, Any] = {}


class EpisodeCallError(RuntimeError):
    def __init__(self, error_kind: str, stage: str, message: str):
        super().__init__(message)
        self.error_kind = error_kind
        self.stage = stage


def _usage(llm) -> dict[str, float]:
    try:
        data = llm.usage()
    except (AttributeError, TypeError):
        data = {}
    return {
        "calls": data.get("calls", 0),
        "prompt_tokens": data.get("prompt_tokens", 0),
        "completion_tokens": data.get("completion_tokens", 0),
        "seconds": data.get("seconds", 0.0),
    }


def classify_llm_error(exc: BaseException) -> str:
    """Separate transport failures from provider/model/API failures."""
    text = f"{type(exc).__name__}: {exc}".lower()
    network_markers = (
        "timed out", "timeout", "connection", "remote end", "urlopen error",
        "ssl", "network", "broken pipe", "无法连接", "连接", "超时",
    )
    if isinstance(exc, (OSError, TimeoutError)) or any(x in text for x in network_markers):
        return "network_error"
    return "model_error"


def _state_copy(memory: StructuredWorkingMemory) -> dict:
    return json.loads(json.dumps(memory.state, ensure_ascii=False))


class EpisodeRunner:
    """Run one ALFWorld task with no access to cross-task/long-term memory."""

    def __init__(self, env, llm, condition: str, max_steps: int = config.ALFWORLD_MAX_STEPS,
                 memory_budget_chars: int = VISIBLE_MEMORY_MAX_CHARS):
        if condition not in CONFIGS:
            raise ValueError(f"unknown condition: {condition}")
        if not 1 <= max_steps <= config.ALFWORLD_MAX_STEPS:
            raise ValueError(f"max_steps must be between 1 and {config.ALFWORLD_MAX_STEPS}")
        if memory_budget_chars < 1:
            raise ValueError("memory_budget_chars must be positive")
        self.env = env
        self.llm = llm
        self.condition = condition
        self.max_steps = max_steps
        self.memory_budget_chars = memory_budget_chars
        self.call_records: list[dict] = []

    def _chat(self, call_type: str, messages: list[dict], max_tokens: int) -> str:
        before = _usage(self.llm)
        started = time.perf_counter()
        try:
            output = self.llm.chat(messages, max_tokens=max_tokens, tag=call_type)
        except Exception as exc:
            elapsed = time.perf_counter() - started
            after = _usage(self.llm)
            self.call_records.append({
                "call_type": call_type,
                "prompt_tokens": max(0, after["prompt_tokens"] - before["prompt_tokens"]),
                "completion_tokens": max(0, after["completion_tokens"] - before["completion_tokens"]),
                "seconds": elapsed,
                "max_tokens": max_tokens,
                "error": f"{type(exc).__name__}: {exc}",
                "error_kind": classify_llm_error(exc),
            })
            raise EpisodeCallError(classify_llm_error(exc), call_type, str(exc)) from exc
        elapsed = time.perf_counter() - started
        after = _usage(self.llm)
        self.call_records.append({
            "call_type": call_type,
            "prompt_tokens": max(0, after["prompt_tokens"] - before["prompt_tokens"]),
            "completion_tokens": max(0, after["completion_tokens"] - before["completion_tokens"]),
            "seconds": elapsed,
            "max_tokens": max_tokens,
            "error": None,
            "error_kind": None,
        })
        return output

    def _visible_memory(self, generic: GenericWorkingMemory | None,
                        structured: StructuredWorkingMemory | None,
                        admissible: list[str]) -> str:
        if generic is not None:
            return bound_visible_memory(generic.render(admissible), self.memory_budget_chars)
        if structured is not None:
            return bound_visible_memory(structured.render(), self.memory_budget_chars)
        return ""

    def _decision_messages(self, task: Task, obs: str, admissible: list[str],
                           history: list[str], memory_text: str, observed_step: int) -> list[dict]:
        room = task.meta["obs"]
        if self.condition in ("understand", "revise"):
            return prompts.alfworld_task_memory_messages(
                task.text, room, obs, admissible, memory_text, history, observed_step,
            )
        current = (prompts.alfworld_current(task.text, room, obs, admissible)
                   + f"\n\nCurrent observation evidence_step: {observed_step}")
        return prompts.build_messages(
            prompts.ALFWORLD_SYSTEM,
            current,
            history=history,
            working=memory_text,
            experience_fmt=prompts.format_trajectory,
        )

    @staticmethod
    def _history_line(step_number: int, action: str, obs: str) -> str:
        return (f"Observation step {step_number}: Action issued: {action}\n"
                f"Environment feedback: {obs}")

    @staticmethod
    def _finish_progress_windows(revisions: list[dict], pair: tuple[str, str], raw_invalid: bool,
                                 step_number: int, terminal: bool, success: bool) -> None:
        for revision in revisions:
            progress = revision.get("progress")
            if progress is None or progress["closed"]:
                continue
            progress["steps"].append(step_number)
            progress["invalid_action_count"] += int(raw_invalid)
            if pair == tuple(revision["trigger_pair"]):
                progress["trigger_pair_repeated"] = True
            if success:
                progress["success_within_window"] = True
            if len(progress["steps"]) >= POST_REVISION_STEPS:
                progress["closed"] = True
                progress["censored"] = False
            elif terminal:
                progress["closed"] = True
                progress["censored"] = True

    @staticmethod
    def _finalize_progress_windows(revisions: list[dict]) -> None:
        for revision in revisions:
            progress = revision.get("progress")
            if progress is not None and not progress["closed"]:
                progress["closed"] = True
                progress["censored"] = True

    def run(self, task_id: str, round_number: int = 1, split: str | None = None) -> dict:
        started = time.perf_counter()
        self.call_records = []
        result: dict[str, Any] = {
            "round": round_number,
            "config": self.condition,
            "split": split or task_id.split("/", 1)[0],
            "task_id": task_id,
            "status": "error",
            "success": None,
            "steps": 0,
            "raw_invalid_actions": 0,
            "repeated_action_observation_pairs": 0,
            "revisions_attempted": 0,
            "revision_triggers": [],
            "revisions": [],
            "trajectory": [],
            "observations": [],
            "call_records": self.call_records,
            "memory_budget_chars": self.memory_budget_chars,
            "state_output_max_chars": MAX_STATE_OUTPUT_CHARS,
            "state_updates_attempted": None if self.condition == "generic" else 0,
            "state_updates_accepted": None if self.condition == "generic" else 0,
            "state_update_rejection_reasons": {},
            "revision_state_updates_attempted": 0,
            "revision_state_updates_accepted": 0,
            "error_kind": None,
            "error_stage": None,
            "error": None,
        }
        generic = GenericWorkingMemory() if self.condition == "generic" else None
        structured = (StructuredWorkingMemory(self.memory_budget_chars)
                      if self.condition in ("understand", "revise") else None)
        try:
            task = self.env.reset(task_id)
            obs = task.meta["obs"]
            admissible = list(task.meta["admissible"])
            room = task.meta["obs"]
            history: list[str] = []
            result["goal"] = task.text
            result["task_type"] = task.task_type
            result["observations"].append({"step": 0, "text": obs})
            total_pair_counts: Counter[tuple[str, str]] = Counter()
            since_revision_pair_counts: Counter[tuple[str, str]] = Counter()
            invalid_streak = 0
            revisions = result["revisions"]
            success = False

            for step_number in range(1, self.max_steps + 1):
                visible_memory = self._visible_memory(generic, structured, admissible)
                messages = self._decision_messages(
                    task, obs, admissible, history, visible_memory, observed_step=step_number - 1,
                )
                raw_output = self._chat("action", messages, ACTION_OUTPUT_MAX_TOKENS)

                state_audit = None
                json_action = ""
                if structured is not None:
                    json_action, candidate, state_audit = parse_task_memory_output(
                        raw_output, last_observed_step=step_number - 1,
                    )
                    line_action = prompts.parse_action(raw_output) if prompts.has_action(raw_output) else ""
                    if (line_action and json_action
                            and " ".join(line_action.lower().split()) != " ".join(json_action.lower().split())):
                        candidate = None
                        state_audit.update(accepted=False, reason="action_mismatch",
                                           action_mismatch=True)
                    if candidate is not None:
                        structured.accept(candidate)
                    raw_action = line_action or json_action
                    action_source = "action_line" if line_action else ("json_field" if json_action else "missing")
                else:
                    raw_action = (prompts.parse_action(raw_output)
                                  if prompts.has_action(raw_output) else "")
                    action_source = "action_line" if raw_action else "missing"

                initial_raw_action = raw_action
                initial_raw_valid = (prompts.match_action(initial_raw_action, admissible)[1]
                                     if initial_raw_action else None)
                decision_raw_invalid = bool(initial_raw_action and not initial_raw_valid)
                raw_validity_source = "initial_action" if initial_raw_action else None

                retry_output = None
                retry_raw_action = ""
                retry_raw_valid = None
                formatting_recovery = not bool(raw_action)
                if not raw_action:
                    retry_messages = messages
                    if structured is not None:
                        # The state reply failed. Recover only the action under the baseline
                        # action-line format; never treat this retry as a memory update.
                        retry_messages = [{"role": "system", "content": prompts.ALFWORLD_SYSTEM},
                                          *messages[1:]]
                    retry_output = self._chat(
                        "action_retry",
                        retry_messages + [{"role": "assistant", "content": raw_output},
                                          {"role": "user", "content": prompts.ALFWORLD_ACTION_ONLY}],
                        ACTION_OUTPUT_MAX_TOKENS,
                    )
                    retry_raw_action = (prompts.parse_action(retry_output)
                                        if prompts.has_action(retry_output) else "")
                    if not retry_raw_action:
                        retry_raw_action = prompts.parse_action(retry_output)
                    retry_raw_valid = (prompts.match_action(retry_raw_action, admissible)[1]
                                       if retry_raw_action else None)
                    raw_action = retry_raw_action
                    action_source = ("retry_action_line" if prompts.has_action(retry_output)
                                     else "retry_fallback")
                    if not initial_raw_action and retry_raw_action:
                        decision_raw_invalid = not retry_raw_valid
                        raw_validity_source = "retry_action"

                executed_action, valid = prompts.match_action(raw_action, admissible)
                try:
                    step_result = self.env.step(executed_action)
                except Exception as exc:
                    raise EpisodeCallError("environment_error", "environment_step", str(exc)) from exc

                result["raw_invalid_actions"] += int(decision_raw_invalid)
                pair = (executed_action, step_result.obs)
                if total_pair_counts[pair]:
                    result["repeated_action_observation_pairs"] += 1
                total_pair_counts[pair] += 1
                since_revision_pair_counts[pair] += 1
                invalid_streak = invalid_streak + 1 if decision_raw_invalid else 0
                if generic is not None:
                    generic.update(executed_action, step_result.obs)

                trace = {
                    "step": step_number,
                    "observation_step_before_action": step_number - 1,
                    "raw_output": raw_output,
                    "retry_output": retry_output,
                    "formatting_recovery": formatting_recovery,
                    "action_source": action_source,
                    "initial_raw_action": initial_raw_action or None,
                    "initial_raw_action_valid": initial_raw_valid,
                    "retry_raw_action": retry_raw_action or None,
                    "retry_raw_action_valid": retry_raw_valid,
                    "decision_raw_invalid": decision_raw_invalid,
                    "decision_raw_valid": (not decision_raw_invalid
                                            if raw_validity_source is not None else None),
                    "raw_validity_source": raw_validity_source,
                    "raw_action": raw_action,
                    "executed_action": executed_action,
                    "executed_raw_action_valid": bool(valid),
                    "observation": step_result.obs,
                    "observation_step_after_action": step_number,
                    "memory_visible_before_action": visible_memory,
                    "state_audit": state_audit,
                    "structured_memory_after_decision": (_state_copy(structured)
                                                          if structured is not None else None),
                }
                result["trajectory"].append(trace)
                result["observations"].append({"step": step_number, "text": step_result.obs})
                result["steps"] = step_number
                history.append(self._history_line(step_number, executed_action, step_result.obs))
                obs, admissible = step_result.obs, list(step_result.admissible_actions)
                success = bool(step_result.success) if step_result.done else False

                self._finish_progress_windows(
                    revisions, pair, decision_raw_invalid, step_number,
                    terminal=bool(step_result.done) or step_number >= self.max_steps,
                    success=success,
                )

                if step_result.done:
                    break

                reasons = []
                if since_revision_pair_counts[pair] >= REPEAT_TRIGGER_COUNT:
                    reasons.append("repeated_action_observation_pair")
                if invalid_streak >= INVALID_TRIGGER_COUNT:
                    reasons.append("three_consecutive_raw_invalid_actions")

                if (self.condition == "revise" and reasons
                        and result["revisions_attempted"] < MAX_REVISION_ATTEMPTS
                        and step_number < self.max_steps):
                    attempt_number = result["revisions_attempted"] + 1
                    result["revisions_attempted"] = attempt_number
                    trigger_record = {
                        "attempt": attempt_number,
                        "step": step_number,
                        "reasons": reasons,
                        "trigger_pair": [executed_action, step_result.obs],
                        "output": None,
                        "audit": None,
                        "accepted": False,
                        "missing_information": "",
                        "progress": {
                            "steps": [],
                            "success_within_window": False,
                            "trigger_pair_repeated": False,
                            "invalid_action_count": 0,
                            "censored": None,
                            "closed": False,
                        },
                    }
                    revisions.append(trigger_record)
                    result["revision_triggers"].append({"step": step_number, "reasons": reasons})
                    revision_messages = prompts.alfworld_revision_messages(
                        task.text, room, obs, admissible,
                        self._visible_memory(None, structured, admissible), history,
                        observation_step=step_number,
                        trigger_reasons=reasons,
                        trigger_action=executed_action,
                        trigger_obs=step_result.obs,
                    )
                    # Attempts, including malformed or rejected replies, consume the two-call cap.
                    try:
                        revision_output = self._chat(
                            "revision", revision_messages, REVISION_OUTPUT_MAX_TOKENS,
                        )
                    except EpisodeCallError as exc:
                        trigger_record["error"] = str(exc)
                        trigger_record["error_kind"] = exc.error_kind
                        raise
                    trigger_record["output"] = revision_output
                    revised_state, missing, audit = parse_revision_output(
                        revision_output, last_observed_step=step_number,
                    )
                    accepted = structured.accept(revised_state)
                    trigger_record["audit"] = audit
                    trigger_record["accepted"] = accepted
                    trigger_record["missing_information"] = missing
                    # Every attempted revision starts a fresh trigger window, whether accepted or not.
                    since_revision_pair_counts.clear()
                    invalid_streak = 0

            self._finalize_progress_windows(revisions)
            result["status"] = "completed"
            result["success"] = success
        except EpisodeCallError as exc:
            self._finalize_progress_windows(result["revisions"])
            result["error_kind"] = exc.error_kind
            result["error_stage"] = exc.stage
            result["error"] = str(exc)
        except Exception as exc:
            self._finalize_progress_windows(result["revisions"])
            result["error_kind"] = "environment_error"
            result["error_stage"] = "episode"
            result["error"] = f"{type(exc).__name__}: {exc}"

        result["duration_seconds"] = time.perf_counter() - started
        result["call_counts"] = dict(Counter(c["call_type"] for c in self.call_records))
        result["input_tokens"] = sum(c["prompt_tokens"] for c in self.call_records)
        result["output_tokens"] = sum(c["completion_tokens"] for c in self.call_records)
        result["total_tokens"] = result["input_tokens"] + result["output_tokens"]
        result["llm_seconds"] = sum(c["seconds"] for c in self.call_records)
        if structured is not None:
            state_audits = [step["state_audit"] for step in result["trajectory"]
                            if step.get("state_audit") is not None]
            result["state_updates_attempted"] = len(state_audits)
            result["state_updates_accepted"] = sum(bool(audit["accepted"]) for audit in state_audits)
            result["state_update_rejection_reasons"] = dict(Counter(
                audit["reason"] for audit in state_audits if not audit["accepted"]
            ))
            result["revision_state_updates_attempted"] = result["revisions_attempted"]
            result["revision_state_updates_accepted"] = sum(
                bool(revision.get("accepted")) for revision in result["revisions"]
            )
        return result


def load_manifest(path: str | Path) -> tuple[dict, str]:
    path = Path(path)
    raw = path.read_bytes()
    manifest = json.loads(raw.decode("utf-8"))
    if not isinstance(manifest, dict) or manifest.get("version") != 1:
        raise ValueError("manifest must be an object with version=1")
    split = manifest.get("split")
    if split not in SPLITS:
        raise ValueError(f"manifest split must be one of {SPLITS}")
    task_ids = manifest.get("task_ids")
    if (not isinstance(task_ids, list) or not task_ids
            or any(not isinstance(t, str) or not t.startswith(split + "/") for t in task_ids)):
        raise ValueError("manifest task_ids must be a non-empty list belonging to its split")
    if len(set(task_ids)) != len(task_ids):
        raise ValueError("manifest task_ids must be unique")
    return manifest, hashlib.sha256(raw).hexdigest()


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def eligible_task_ids(task_ids: list[str], round_dir: Path, resume: bool) -> list[str]:
    if not resume:
        return list(task_ids)
    episodes = read_jsonl(round_dir / "episodes.jsonl")
    done = {r["task_id"] for r in episodes if r.get("status") == "completed"}
    latest_errors: dict[str, str] = {}
    for row in read_jsonl(round_dir / "errors.jsonl"):
        latest_errors[row["task_id"]] = row.get("error_kind", "unexpected_error")
    for task_id, error_kind in latest_errors.items():
        if error_kind in TERMINAL_ERROR_KINDS:
            done.add(task_id)
    # Only network failures are automatically retried. Normal game failures are completed episodes.
    return [task_id for task_id in task_ids if task_id not in done]


def summarize_round(round_dir: Path, configs: list[str]) -> dict:
    summary = {}
    for condition in configs:
        cdir = round_dir / condition
        episodes = read_jsonl(cdir / "episodes.jsonl")
        errors = read_jsonl(cdir / "errors.jsonl")
        completed = [r for r in episodes if r.get("status") == "completed"]
        calls: Counter[str] = Counter()
        for row in completed:
            calls.update(row.get("call_counts", {}))
        summary[condition] = {
            "completed": len(completed),
            "successes": sum(bool(r.get("success")) for r in completed),
            "ordinary_failures": sum(not bool(r.get("success")) for r in completed),
            "network_errors": sum(r.get("error_kind") == "network_error" for r in errors),
            "model_errors": sum(r.get("error_kind") == "model_error" for r in errors),
            "environment_errors": sum(r.get("error_kind") == "environment_error" for r in errors),
            "mean_steps": (sum(r["steps"] for r in completed) / len(completed) if completed else None),
            "mean_total_tokens": (sum(r["total_tokens"] for r in completed) / len(completed)
                                  if completed else None),
            "mean_duration_seconds": (sum(r["duration_seconds"] for r in completed) / len(completed)
                                      if completed else None),
            "completed_input_tokens": sum(r.get("input_tokens", 0) for r in completed),
            "completed_output_tokens": sum(r.get("output_tokens", 0) for r in completed),
            "network_error_tokens": sum(r.get("total_tokens", 0) for r in errors
                                         if r.get("error_kind") == "network_error"),
            "model_error_tokens": sum(r.get("total_tokens", 0) for r in errors
                                       if r.get("error_kind") == "model_error"),
            "network_error_seconds": sum(r.get("duration_seconds", 0) for r in errors
                                          if r.get("error_kind") == "network_error"),
            "model_error_seconds": sum(r.get("duration_seconds", 0) for r in errors
                                        if r.get("error_kind") == "model_error"),
            "calls_by_type": dict(calls),
            "revisions_attempted": sum(r.get("revisions_attempted", 0) for r in completed),
            "state_updates_attempted": sum(r.get("state_updates_attempted") or 0 for r in completed),
            "state_updates_accepted": sum(r.get("state_updates_accepted") or 0 for r in completed),
            "revision_state_updates_attempted": sum(
                r.get("revision_state_updates_attempted", 0) for r in completed
            ),
            "revision_state_updates_accepted": sum(
                r.get("revision_state_updates_accepted", 0) for r in completed
            ),
        }
        attempted = summary[condition]["state_updates_attempted"]
        summary[condition]["state_update_acceptance_rate"] = (
            summary[condition]["state_updates_accepted"] / attempted if attempted else None
        )
    return summary


def experiment_fingerprints() -> dict[str, dict[str, str]]:
    """Hash code and rendered prompt definitions so --resume cannot mix protocols."""
    root = Path(__file__).resolve().parents[1]
    source_paths = (
        "agent/generic_working.py",
        "agent/task_memory.py",
        "config.py",
        "envs/alfworld_env.py",
        "envs/base.py",
        "experiments/alfworld_task_memory.py",
        "llm/client.py",
        "llm/prompts.py",
    )
    source_hashes = {
        path: hashlib.sha256((root / path).read_bytes()).hexdigest()
        for path in source_paths
    }
    prompt_texts = {
        "alfworld_action_rules": prompts.ALFWORLD_ACTION_RULES,
        "alfworld_system": prompts.ALFWORLD_SYSTEM,
        "action_only": prompts.ALFWORLD_ACTION_ONLY,
        "task_memory_system": prompts.ALFWORLD_TASK_MEMORY_SYSTEM,
        "revision_system": prompts.ALFWORLD_REVISION_SYSTEM,
        "current_builder": inspect.getsource(prompts.alfworld_current),
        "task_memory_builder": inspect.getsource(prompts.alfworld_task_memory_messages),
        "revision_builder": inspect.getsource(prompts.alfworld_revision_messages),
        "history_builder": inspect.getsource(EpisodeRunner._history_line),
    }
    prompt_hashes = {
        name: hashlib.sha256(text.encode("utf-8")).hexdigest()
        for name, text in prompt_texts.items()
    }
    return {"source": source_hashes, "prompts": prompt_hashes}


def _exit_with_parent() -> None:
    parent_pid = os.getppid()

    def watch() -> None:
        while True:
            time.sleep(2)
            if os.getppid() != parent_pid:
                os._exit(1)

    threading.Thread(target=watch, daemon=True).start()


def _worker_episode(task_id: str, split: str, condition: str, model: str, provider: str,
                    cdir: str, max_steps: int, memory_budget_chars: int, round_number: int) -> dict:
    env_key = ("env",)
    if env_key not in _WORKER:
        _WORKER[env_key] = ALFWorldEnv()
    llm_key = ("llm", cdir, condition)
    if llm_key not in _WORKER:
        _WORKER[llm_key] = LLMClient(
            model=model,
            provider=provider,
            log_path=Path(cdir) / f"llm_calls_{os.getpid()}.jsonl",
            think=False,
        )
    return EpisodeRunner(_WORKER[env_key], _WORKER[llm_key], condition,
                         max_steps=max_steps,
                         memory_budget_chars=memory_budget_chars).run(
                             task_id, round_number=round_number, split=split,
                         )


def _write_run_metadata(out: Path, manifest: dict, digest: str, model: str, provider: str,
                        configs: list[str], rounds: int, max_steps: int,
                        memory_budget_chars: int, resume: bool) -> None:
    metadata_path = out / "run.json"
    expected = {
        "protocol": "alfworld_task_memory_v1",
        "manifest_sha256": digest,
        "split": manifest["split"],
        "task_ids": manifest["task_ids"],
        "model": model,
        "provider": provider,
        "thinking": False,
        "temperature": config.TEMPERATURE,
        "seed": manifest.get("seed"),
        "configs": configs,
        "rounds": rounds,
        "max_steps": max_steps,
        "memory_budget_chars": memory_budget_chars,
        "state_output_max_chars": MAX_STATE_OUTPUT_CHARS,
        "action_output_max_tokens": ACTION_OUTPUT_MAX_TOKENS,
        "revision_output_max_tokens": REVISION_OUTPUT_MAX_TOKENS,
        "fingerprints": experiment_fingerprints(),
    }
    if resume:
        if not metadata_path.exists():
            raise FileNotFoundError("--resume requires an existing run.json")
        existing = json.loads(metadata_path.read_text(encoding="utf-8"))
        keys = expected.keys()
        changed = [key for key in keys if existing.get(key) != expected[key]]
        if changed:
            raise ValueError(f"resume settings differ from original run: {', '.join(changed)}")
        return
    if metadata_path.exists() or any(out.iterdir()):
        raise FileExistsError(f"output directory is not empty; use --resume: {out}")
    out.mkdir(parents=True, exist_ok=True)
    expected["manifest"] = manifest
    (out / "run.json").write_text(json.dumps(expected, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8")


def run_experiment(manifest_path: str | Path, out: str | Path, *, model: str = DEFAULT_MODEL,
                   provider: str = DEFAULT_PROVIDER, configs: list[str] | None = None,
                   rounds: int = 1, workers: int = 4, max_steps: int = config.ALFWORLD_MAX_STEPS,
                   memory_budget_chars: int = VISIBLE_MEMORY_MAX_CHARS, resume: bool = False,
                   split: str | None = None) -> None:
    manifest, digest = load_manifest(manifest_path)
    if split is not None and split != manifest["split"]:
        raise ValueError(f"--split {split} disagrees with manifest split {manifest['split']}")
    configs = list(configs or CONFIGS)
    if not configs or len(set(configs)) != len(configs) or any(c not in CONFIGS for c in configs):
        raise ValueError(f"configs must be a unique non-empty subset of {CONFIGS}")
    if rounds < 1 or workers < 1:
        raise ValueError("rounds and workers must be positive")
    if not 1 <= max_steps <= config.ALFWORLD_MAX_STEPS:
        raise ValueError(f"max_steps must be between 1 and {config.ALFWORLD_MAX_STEPS}")
    if memory_budget_chars < 1:
        raise ValueError("memory_budget_chars must be positive")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    _write_run_metadata(out, manifest, digest, model, provider, configs, rounds,
                        max_steps, memory_budget_chars, resume)

    with ProcessPoolExecutor(max_workers=workers, initializer=_exit_with_parent) as pool:
        for round_number in range(1, rounds + 1):
            round_dir = out / f"round_{round_number}"
            for condition in configs:
                (round_dir / condition).mkdir(parents=True, exist_ok=True)
            pending = {}
            eligible = {
                condition: set(eligible_task_ids(
                    manifest["task_ids"], round_dir / condition, resume,
                ))
                for condition in configs
            }
            # Task-major submission interleaves all selected conditions for each frozen task.
            for task_id in manifest["task_ids"]:
                for condition in configs:
                    cdir = round_dir / condition
                    if task_id not in eligible[condition]:
                        continue
                    future = pool.submit(
                        _worker_episode,
                        task_id, manifest["split"], condition, model, provider, str(cdir),
                        max_steps, memory_budget_chars, round_number,
                    )
                    pending[future] = (condition, task_id, cdir)

            while pending:
                finished, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in finished:
                    condition, task_id, cdir = pending.pop(future)
                    try:
                        episode = future.result()
                    except Exception as exc:
                        episode = {
                            "round": round_number,
                            "config": condition,
                            "split": manifest["split"],
                            "task_id": task_id,
                            "status": "error",
                            "error_kind": "unexpected_error",
                            "error_stage": "worker",
                            "error": f"{type(exc).__name__}: {exc}",
                            "traceback": traceback.format_exc(),
                        }
                    if episode.get("status") == "completed":
                        append_jsonl(cdir / "episodes.jsonl", episode)
                        label = "成功" if episode["success"] else "失败"
                        print(f"[round {round_number}][{condition}] {task_id} {label} "
                              f"{episode['steps']} steps", flush=True)
                    else:
                        append_jsonl(cdir / "errors.jsonl", episode)
                        print(f"[round {round_number}][{condition}] {task_id} "
                              f"{episode.get('error_kind')} at {episode.get('error_stage')}", flush=True)
            summary = summarize_round(round_dir, configs)
            (round_dir / "summary.json").write_text(
                json.dumps({"round": round_number, "split": manifest["split"],
                            "manifest_sha256": digest, "conditions": summary},
                           ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True,
                        help="frozen JSON manifest containing split and task_ids")
    parser.add_argument("--split", choices=SPLITS,
                        help="optional assertion; must match the manifest")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--provider", choices=("ollama", *config.API_PROVIDERS.keys()),
                        default=DEFAULT_PROVIDER)
    parser.add_argument("--configs", nargs="+", choices=CONFIGS, default=list(CONFIGS))
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=config.ALFWORLD_MAX_STEPS)
    parser.add_argument("--memory-budget-chars", type=int, default=VISIBLE_MEMORY_MAX_CHARS)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run_experiment(
        args.manifest, args.out, model=args.model, provider=args.provider,
        configs=args.configs, rounds=args.rounds, workers=args.workers,
        max_steps=args.max_steps, memory_budget_chars=args.memory_budget_chars,
        resume=args.resume, split=args.split,
    )


if __name__ == "__main__":
    main()
