"""Compare weak vs strong summarizer model on frozen experiences during Consolidation.

Replays Consolidation (summarizer + validate_rule) on the frozen experience bank from
an existing alfworld_full checkpoint without modifying source modules or re-running streams.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from agent.agent import MemoryAgent
from envs.alfworld_env import ALFWorldEnv
from experiments.alfworld_full import atomic_json, cfg_values, source_hashes
from index.embedder import Embedder
from llm.client import LLMClient
from memory.system import MemorySystem


def _strip_rules_from_snapshot(mem_state: dict) -> dict:
    cleaned = deepcopy(mem_state)
    rule_ids = {e["entry_id"] for e in cleaned["entries"] if e.get("kind") == "rule"}
    cleaned["entries"] = [e for e in cleaned["entries"] if e.get("kind") != "rule"]
    graph = cleaned.get("graph", {})
    graph["nodes"] = [n for n in graph.get("nodes", []) if n.get("id") not in rule_ids]
    graph["edges"] = [
        ed for ed in graph.get("edges", [])
        if ed.get("src") not in rule_ids and ed.get("dst") not in rule_ids
    ]
    cleaned["graph"] = graph
    cleaned["consolidator"] = {
        "version": 1,
        "accounted_ids": [],
        "pending_validation": [],
    }
    return cleaned


def _summarize_validation(records: list[dict]) -> dict:
    passed = [r for r in records if r.get("passed")]
    step_deltas = []
    flips_to_pass = 0
    flips_to_fail = 0
    for r in records:
        for t in r.get("tasks", []):
            wo = t.get("without_rule", {})
            wi = t.get("with_rule", {})
            if wo.get("success") and not wi.get("success"):
                flips_to_fail += 1
            elif not wo.get("success") and wi.get("success"):
                flips_to_pass += 1
            step_deltas.append(int(wi.get("steps", 0)) - int(wo.get("steps", 0)))
    return {
        "total_candidates": len(records),
        "passed": len(passed),
        "rejected": len(records) - len(passed),
        "pass_rate": round(len(passed) / len(records), 4) if records else 0.0,
        "task_flips_to_pass": flips_to_pass,
        "task_flips_to_fail": flips_to_fail,
        "mean_step_delta": round(sum(step_deltas) / len(step_deltas), 2) if step_deltas else 0.0,
    }


class _BudgetedSummarizer:
    """Ensure reasoning-enabled summarizers have enough completion tokens for both reasoning and output."""

    def __init__(self, inner: LLMClient, min_max_tokens: int = 1024) -> None:
        self._inner = inner
        self._min_max_tokens = min_max_tokens

    def chat(self, messages, temperature=config.TEMPERATURE, max_tokens=config.MAX_TOKENS, tag=""):
        return self._inner.chat(
            messages,
            temperature=temperature,
            max_tokens=max(int(max_tokens), self._min_max_tokens),
            tag=tag,
        )

    def usage(self) -> dict:
        return self._inner.usage()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--source",
        type=Path,
        default=ROOT / "results" / "alfworld" / "abc18_qwen35_9b_20261202",
    )
    p.add_argument("--summarizer-model", default="deepseek-ai/DeepSeek-V4.1-Flash")
    p.add_argument("--summarizer-provider", default="siliconflow")
    p.add_argument("--summarizer-max-tokens", type=int, default=1024)
    p.add_argument("--validator-model", default="Qwen/Qwen3-8B")
    p.add_argument("--validator-provider", default="siliconflow")
    p.add_argument(
        "--out-exp",
        type=Path,
        default=ROOT / "results" / "alfworld" / "strong_consolidate_v41flash_20261202",
    )
    p.add_argument(
        "--out-report",
        type=Path,
        default=ROOT / "results" / "strong_consolidator_v41flash_20261202.json",
    )
    args = p.parse_args()

    src_cp = json.loads((args.source / "full_memory" / "checkpoint.json").read_text(encoding="utf-8"))
    src_run = json.loads((args.source / "run.json").read_text(encoding="utf-8"))
    src_args = src_run.get("args", {})

    base_mem_state = _strip_rules_from_snapshot(src_cp["memory"])
    settings = {**cfg_values(), **src_args.get("settings", {})}
    settings["USE_RULES"] = True

    args.out_exp.mkdir(parents=True, exist_ok=True)
    full_dir = args.out_exp / "full_memory"
    full_dir.mkdir(parents=True, exist_ok=True)

    summarizer = _BudgetedSummarizer(
        LLMClient(
            args.summarizer_model,
            args.summarizer_provider,
            log_path=full_dir / "summary_calls.jsonl",
        ),
        min_max_tokens=args.summarizer_max_tokens,
    )
    validator_llm = LLMClient(
        args.validator_model,
        args.validator_provider,
        log_path=full_dir / "validate_calls.jsonl",
    )
    memory = MemorySystem(
        Embedder(config.EMBED_MODEL, dimensions=config.EMBED_DIM),
        summarizer,
        cfg=SimpleNamespace(**settings),
        env_name="alfworld",
    )
    memory.restore_state(base_mem_state)

    env = ALFWorldEnv()
    agent = MemoryAgent(
        env,
        validator_llm,
        memory,
        consolidate_every=0,
        working_memory=src_args.get("working_memory", "generic"),
        use_reflection=bool(settings.get("USE_REFLECTION", True)),
    )
    try:
        iteration = len(src_cp.get("done", []))
        report = agent.memory.consolidate(iteration, agent.env.describe(), agent.validate_rule)
    finally:
        agent.env.close()

    # Save reusable ALFWorld checkpoint & manifest (compatible with alfworld_ablate)
    new_cp = {
        "version": 1,
        "done": list(src_cp.get("done", [])),
        "records": list(src_cp.get("records", [])),
        "reports": [asdict(report)],
        "validation": list(agent.validation_records),
        "pending_consolidation": False,
        "memory": agent.memory.export_state(),
    }
    atomic_json(full_dir / "checkpoint.json", new_cp)
    if (args.source / "own_memory" / "checkpoint.json").exists():
        atomic_json(
            args.out_exp / "own_memory" / "checkpoint.json",
            json.loads((args.source / "own_memory" / "checkpoint.json").read_text(encoding="utf-8")),
        )

    new_run = deepcopy(src_run)
    new_run["args"]["model"] = args.validator_model
    new_run["args"]["provider"] = args.validator_provider
    new_run["args"]["summarizer_model"] = args.summarizer_model
    new_run["args"]["summarizer_provider"] = args.summarizer_provider
    new_run["source_hashes"] = source_hashes()
    new_run["started"] = datetime.now().isoformat()
    atomic_json(args.out_exp / "run.json", new_run)

    baseline_val = src_cp.get("validation", [])
    strong_val = agent.validation_records
    comparison = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_experiment": str(args.source.resolve().relative_to(ROOT)),
        "baseline": {
            "summarizer_model": src_args.get("summarizer_model", src_args.get("model")),
            "validator_model": src_args.get("model"),
            "summary": _summarize_validation(baseline_val),
            "validation_records": baseline_val,
        },
        "strong_consolidator": {
            "summarizer_model": args.summarizer_model,
            "summarizer_provider": args.summarizer_provider,
            "validator_model": args.validator_model,
            "validator_provider": args.validator_provider,
            "consolidation_report": asdict(report),
            "summarizer_usage": summarizer.usage(),
            "validator_usage": validator_llm.usage(),
            "summary": _summarize_validation(strong_val),
            "validation_records": strong_val,
            "accepted_rules": [
                {"task_type": e.task_type, "content": e.content, "source_ids": e.source_ids}
                for e in agent.memory.entries("rule")
            ],
        },
    }
    atomic_json(args.out_report, comparison)

    print("=== Consolidation Comparison ===", flush=True)
    print("Baseline:", comparison["baseline"]["summarizer_model"], comparison["baseline"]["summary"], flush=True)
    print("Strong  :", args.summarizer_model, comparison["strong_consolidator"]["summary"], flush=True)
    for idx, rec in enumerate(strong_val, 1):
        tag = "PASS" if rec.get("passed") else "FAIL"
        print(f"  [{idx}] {tag}: {rec.get('rule')}", flush=True)
    print(f"Saved comparison report to {args.out_report}", flush=True)


if __name__ == "__main__":
    main()
