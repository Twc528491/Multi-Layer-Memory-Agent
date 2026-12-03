"""Bounded, audited task memory for the ALFWorld understanding/revision pilot."""
from __future__ import annotations

import json
from typing import Any


VISIBLE_MEMORY_MAX_CHARS = 1800
MAX_STATE_OUTPUT_CHARS = 1200
MAX_TEXT_CHARS = 180
MAX_SUBGOAL_CHARS = 120
MAX_SUBGOALS = 8
MAX_FACTS = 8
MAX_UNKNOWNS = 8
MAX_FACT_NAME_CHARS = 64


def empty_state() -> dict[str, Any]:
    return {"goal": "", "subgoals": [], "current_subgoal": "", "facts": {}, "unknowns": []}


def bound_visible_memory(text: str, budget: int = VISIBLE_MEMORY_MAX_CHARS) -> str:
    """Apply the shared visible-memory cap used by all pilot conditions."""
    if budget < 1:
        return ""
    if len(text) <= budget:
        return text
    if budget <= 3:
        return text[:budget]
    return text[:budget - 3].rstrip() + "..."


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Find the first decodable JSON object, tolerating fences and trailing Action text."""
    decoder = json.JSONDecoder()
    for index, char in enumerate(text):
        if char != "{":
            continue
        try:
            value, _end = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return None


def validate_state_payload(payload: Any, last_observed_step: int,
                           require_action: bool = False,
                           extra_fields: dict[str, Any] | None = None) -> tuple[dict[str, Any] | None, dict]:
    """Validate shape, size and evidence indexes; semantic truth is intentionally unaudited."""
    audit = {
        "accepted": False,
        "reason": None,
        "last_observed_step": last_observed_step,
        "valid_fact_refs": [],
        "evidence_semantics_checked": False,
    }
    if not isinstance(payload, dict):
        audit["reason"] = "not_object"
        return None, audit

    required = {"goal", "subgoals", "current_subgoal", "facts", "unknowns"}
    if require_action:
        required.add("action")
    if not required.issubset(payload):
        audit["reason"] = "missing_fields"
        audit["missing_fields"] = sorted(required - set(payload))
        return None, audit
    allowed = required
    if set(payload) != allowed:
        audit["reason"] = "unexpected_fields"
        audit["unexpected_fields"] = sorted(set(payload) - allowed)
        return None, audit

    for field in ("goal", "current_subgoal"):
        value = payload[field]
        maximum = MAX_TEXT_CHARS if field == "goal" else MAX_SUBGOAL_CHARS
        if not isinstance(value, str) or len(value) > maximum:
            audit["reason"] = f"invalid_{field}"
            return None, audit
    subgoals = payload["subgoals"]
    if (not isinstance(subgoals, list) or not 1 <= len(subgoals) <= MAX_SUBGOALS
            or any(not isinstance(item, str) or not item.strip()
                   or len(item) > MAX_SUBGOAL_CHARS for item in subgoals)):
        audit["reason"] = "invalid_subgoals"
        return None, audit
    normalized_subgoals = [item.strip() for item in subgoals]
    if payload["current_subgoal"].strip() not in normalized_subgoals:
        audit["reason"] = "current_subgoal_not_in_plan"
        return None, audit
    if require_action and (not isinstance(payload["action"], str)
                           or not payload["action"].strip()
                           or len(payload["action"]) > MAX_TEXT_CHARS):
        audit["reason"] = "invalid_action_field"
        return None, audit

    facts = payload["facts"]
    if not isinstance(facts, dict) or len(facts) > MAX_FACTS:
        audit["reason"] = "invalid_facts"
        return None, audit
    checked_facts: dict[str, dict[str, Any]] = {}
    for name, fact in facts.items():
        if (not isinstance(name, str) or not name.strip()
                or len(name) > MAX_FACT_NAME_CHARS or not isinstance(fact, dict)
                or set(fact) != {"value", "evidence_step"}):
            audit["reason"] = "invalid_fact_shape"
            return None, audit
        value = fact["value"]
        step = fact["evidence_step"]
        if not isinstance(value, str) or not value.strip() or len(value) > MAX_TEXT_CHARS:
            audit["reason"] = "invalid_fact_value"
            return None, audit
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            audit["reason"] = "invalid_evidence_step"
            audit["invalid_fact"] = name
            return None, audit
        if step > last_observed_step:
            audit["reason"] = "future_evidence"
            audit["invalid_fact"] = name
            audit["invalid_evidence_step"] = step
            return None, audit
        checked_facts[name] = {"value": value.strip(), "evidence_step": step}
        audit["valid_fact_refs"].append({"name": name, "evidence_step": step})

    unknowns = payload["unknowns"]
    if (not isinstance(unknowns, list) or len(unknowns) > MAX_UNKNOWNS
            or any(not isinstance(item, str) or not item.strip()
                   or len(item) > MAX_TEXT_CHARS for item in unknowns)):
        audit["reason"] = "invalid_unknowns"
        return None, audit

    state = {
        "goal": payload["goal"].strip(),
        "subgoals": normalized_subgoals,
        "current_subgoal": payload["current_subgoal"].strip(),
        "facts": checked_facts,
        "unknowns": [item.strip() for item in unknowns],
    }
    if require_action:
        state["action"] = payload["action"].strip()
    serialized_state = {**state, **(extra_fields or {})}
    audit["state_payload_chars"] = len(json.dumps(
        serialized_state, ensure_ascii=False, separators=(",", ":"),
    ))
    if audit["state_payload_chars"] > MAX_STATE_OUTPUT_CHARS:
        audit["reason"] = "state_payload_too_long"
        return None, audit
    audit["accepted"] = True
    audit["reason"] = "accepted"
    return state, audit


def parse_task_memory_output(output: str, last_observed_step: int) -> tuple[str, dict | None, dict]:
    """Parse a decision reply, retaining a usable action even when its memory is malformed."""
    payload = extract_json_object(output)
    if payload is None:
        return "", None, {
            "accepted": False,
            "reason": "malformed_json",
            "last_observed_step": last_observed_step,
            "valid_fact_refs": [],
            "evidence_semantics_checked": False,
        }

    action = payload.get("action") if isinstance(payload.get("action"), str) else ""
    try:
        strict_payload = json.loads(output)
    except json.JSONDecodeError:
        strict_payload = None
    if not isinstance(strict_payload, dict):
        return action, None, {
            "accepted": False,
            "reason": "non_json_output",
            "last_observed_step": last_observed_step,
            "valid_fact_refs": [],
            "evidence_semantics_checked": False,
            "action_recovered": bool(action),
        }
    if len(output.strip()) > MAX_STATE_OUTPUT_CHARS:
        return action, None, {
            "accepted": False,
            "reason": "state_payload_too_long",
            "last_observed_step": last_observed_step,
            "valid_fact_refs": [],
            "state_payload_chars": len(output.strip()),
            "evidence_semantics_checked": False,
            "action_recovered": bool(action),
        }
    state, audit = validate_state_payload(payload, last_observed_step, require_action=True)
    if state is not None:
        action = state.pop("action")
    audit["action_recovered"] = bool(action)
    return action, state, audit


def parse_revision_output(output: str, last_observed_step: int) -> tuple[dict | None, str, dict]:
    payload = extract_json_object(output)
    if payload is None:
        return None, "", {
            "accepted": False,
            "reason": "malformed_json",
            "last_observed_step": last_observed_step,
            "valid_fact_refs": [],
            "evidence_semantics_checked": False,
        }
    try:
        strict_payload = json.loads(output)
    except json.JSONDecodeError:
        strict_payload = None
    if not isinstance(strict_payload, dict):
        missing = payload.get("missing_information")
        return None, missing if isinstance(missing, str) else "", {
            "accepted": False,
            "reason": "non_json_output",
            "last_observed_step": last_observed_step,
            "valid_fact_refs": [],
            "evidence_semantics_checked": False,
        }
    if len(output.strip()) > MAX_STATE_OUTPUT_CHARS:
        return None, payload.get("missing_information", "") if isinstance(
            payload.get("missing_information"), str) else "", {
                "accepted": False,
                "reason": "state_payload_too_long",
                "last_observed_step": last_observed_step,
                "valid_fact_refs": [],
                "state_payload_chars": len(output.strip()),
                "evidence_semantics_checked": False,
            }
    missing = payload.get("missing_information")
    if (not isinstance(missing, str) or len(missing) > MAX_TEXT_CHARS
            or set(payload) != {"missing_information", "goal", "subgoals", "current_subgoal",
                                "facts", "unknowns"}):
        return None, missing if isinstance(missing, str) else "", {
            "accepted": False,
            "reason": "invalid_revision_shape",
            "last_observed_step": last_observed_step,
            "valid_fact_refs": [],
            "evidence_semantics_checked": False,
        }
    state, audit = validate_state_payload(
        {key: payload[key] for key in
         ("goal", "subgoals", "current_subgoal", "facts", "unknowns")},
        last_observed_step,
        extra_fields={"missing_information": missing},
    )
    audit["missing_information"] = missing.strip()
    return state, missing.strip(), audit


class StructuredWorkingMemory:
    """One bounded plan/state record. Rejected updates leave the previous state untouched."""

    def __init__(self, budget: int = VISIBLE_MEMORY_MAX_CHARS):
        self.state = empty_state()
        self.initialized = False
        self.budget = budget

    def accept(self, state: dict[str, Any] | None) -> bool:
        if state is None:
            return False
        self.state = {key: state[key] for key in
                      ("goal", "subgoals", "current_subgoal", "facts", "unknowns")}
        self.initialized = True
        return True

    def render(self) -> str:
        if not self.initialized:
            return bound_visible_memory("No plan or task facts recorded yet.", self.budget)
        state = self.state
        plan = " -> ".join(state["subgoals"])
        lines = [f"Goal: {state['goal'] or '(unknown)'}",
                 f"Subgoals: {plan or '(unknown)'}",
                 f"Current subgoal: {state['current_subgoal'] or '(unknown)'}",
                 "Facts:"]
        if state["facts"]:
            lines.extend(
                f"- {name}: {fact['value']} [evidence_step={fact['evidence_step']}]"
                for name, fact in state["facts"].items()
            )
        else:
            lines.append("- none")
        lines.append("Unknowns:")
        lines.extend(f"- {item}" for item in state["unknowns"])
        if not state["unknowns"]:
            lines.append("- none")
        return bound_visible_memory("\n".join(lines), self.budget)
