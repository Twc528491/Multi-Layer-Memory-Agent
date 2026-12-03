"""Read-only experiment scanner, metrics aggregator, and memory/replay loader for the Dashboard."""

from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path
from typing import Any


ALFWORLD_TASK_TYPES = ["clean", "cool", "heat", "look", "pick", "pick_two"]
EDGE_TYPES = ["about", "relation", "similar", "fixed_by", "derived_from"]


def _safe_read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _safe_read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    try:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    if isinstance(obj, dict):
                        rows.append(obj)
                except json.JSONDecodeError:
                    # Skip partially flushed lines from active runs.
                    continue
    except OSError:
        return rows
    return rows


def _strip_embeddings(obj: Any) -> Any:
    """Recursively remove any `embedding` keys to avoid transmitting 4096-dim arrays."""
    if isinstance(obj, dict):
        return {k: _strip_embeddings(v) for k, v in obj.items() if k != "embedding"}
    if isinstance(obj, list):
        return [_strip_embeddings(item) for item in obj]
    return obj


def _wilson_or_wald_ci95(successes: int, total: int) -> float:
    if total <= 0:
        return 0.0
    p = successes / total
    return round(1.96 * math.sqrt(p * (1.0 - p) / total), 4)


def _parse_ratio(value: Any) -> tuple[int, int]:
    if isinstance(value, str) and "/" in value:
        parts = value.split("/", 1)
        try:
            return int(parts[0]), int(parts[1])
        except ValueError:
            return 0, 0
    return 0, 0


def _parse_step_output(output: str | None) -> dict[str, str]:
    text = (output or "").strip()
    if not text:
        return {"think": "", "action": ""}
    m = re.search(r"(?:^|\n)\s*Action\s*:\s*(.+?)\s*$", text, flags=re.IGNORECASE | re.DOTALL)
    if not m:
        return {"think": text, "action": ""}
    action = m.group(1).strip().splitlines()[0].strip()
    think = text[: m.start()].strip()
    think = re.sub(r"^\s*Think\s*:\s*", "", think, flags=re.IGNORECASE).strip()
    return {"think": think, "action": action}


def _extract_prompt_sections(user_text: str) -> dict[str, Any]:
    """Extract [Rules learned...], [Similar past tasks], [Hints], [Current task] sections."""
    sections: dict[str, str] = {}
    pattern = re.compile(r"^\[([^\]]+)\]\s*$", flags=re.MULTILINE)
    matches = list(pattern.finditer(user_text))
    for idx, match in enumerate(matches):
        header = match.group(1).strip()
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(user_text)
        sections[header] = user_text[start:end].strip()

    rules_raw = sections.get("Rules learned from past tasks", "")
    rules = [
        line.lstrip("- ").strip()
        for line in rules_raw.splitlines()
        if line.strip()
    ]

    hints_raw = sections.get("Hints", "")
    hints = [
        line.lstrip("- ").strip()
        for line in hints_raw.splitlines()
        if line.strip()
    ]

    similar_raw = sections.get("Similar past tasks", "")
    similar_tasks = [blk.strip() for blk in re.split(r"\n\s*\n", similar_raw) if blk.strip()] if similar_raw else []

    current_task = sections.get("Current task", "")
    task_goal = ""
    goal_match = re.search(r"Your task is to:\s*(.+)", current_task)
    if goal_match:
        task_goal = goal_match.group(1).strip()

    return {
        "has_memory_prompt": bool(rules or similar_tasks or hints),
        "rules": rules,
        "similar_tasks": similar_tasks,
        "hints": hints,
        "task_goal": task_goal,
        "raw_memory_prompt": "\n\n".join(
            f"[{name}]\n{sections[name]}"
            for name in ("Rules learned from past tasks", "Similar past tasks", "Hints")
            if name in sections and sections[name]
        ),
    }


def _infer_category_from_task_id(task_id: str | None) -> str:
    if not task_id:
        return "unknown"
    lower = task_id.lower()
    if "clean" in lower:
        return "clean"
    if "cool" in lower:
        return "cool"
    if "heat" in lower:
        return "heat"
    if "look_at_obj" in lower:
        return "look"
    if "pick_two" in lower:
        return "pick_two"
    if "pick_and_place" in lower:
        return "pick"
    return "unknown"


class DashboardDataLoader:
    """Strictly read-only loader for ALFWorld, GSM8K, and extension experiment results."""

    def __init__(self, results_dir: Path | str):
        self.results_dir = Path(results_dir).resolve()
        self.project_root = self.results_dir.parent
        self._prompt_cache: dict[tuple[str, str], tuple[float, dict[str, dict[str, Any]]]] = {}
        self._memory_cache: dict[tuple[str, str], tuple[float, dict[str, Any]]] = {}
        self._stage_cache: dict[tuple[str, str], tuple[float, dict[str, Any]]] = {}

    def _safe_alfworld_dir(self, exp_id: str) -> Path:
        if not exp_id or "/" in exp_id or "\\" in exp_id or exp_id in (".", ".."):
            raise ValueError(f"Invalid experiment id: {exp_id}")
        exp_dir = (self.results_dir / "alfworld" / exp_id).resolve()
        alf_root = (self.results_dir / "alfworld").resolve()
        exp_dir.relative_to(alf_root)
        if not exp_dir.is_dir():
            raise FileNotFoundError(f"Experiment not found: {exp_id}")
        return exp_dir

    def _discover_configs(self, exp_dir: Path, run_data: dict[str, Any] | None) -> list[str]:
        configs: list[str] = []
        skip_dirs = {"trained_agents", "test_episodes"}
        if isinstance(run_data, dict):
            args = run_data.get("args") or {}
            args_cfgs = args.get("configs")
            if isinstance(args_cfgs, list):
                for c in args_cfgs:
                    name = str(c)
                    if name not in skip_dirs and name not in configs and (exp_dir / name).is_dir():
                        configs.append(name)
            args_arms = args.get("arms")
            if not args_cfgs and isinstance(args_arms, list):
                for arm in args_arms:
                    name = str(arm)
                    if name not in skip_dirs and name not in configs:
                        configs.append(name)
        for child in sorted(exp_dir.iterdir()):
            if not child.is_dir() or child.name in configs or child.name in skip_dirs:
                continue
            if any(
                (child / marker).exists()
                for marker in (
                    "episodes.jsonl",
                    "test_episodes",
                    "checkpoint.json",
                    "summary_calls.jsonl",
                    "validate_calls.jsonl",
                )
            ):
                configs.append(child.name)
        return configs

    def _load_config_episodes(self, exp_dir: Path, config: str) -> list[dict[str, Any]]:
        cfg_dir = exp_dir / config
        if not cfg_dir.is_dir():
            return []
        ep_file = cfg_dir / "episodes.jsonl"
        episodes = _safe_read_jsonl(ep_file) if ep_file.is_file() else []
        if episodes:
            return episodes

        test_dir = cfg_dir / "test_episodes"
        if test_dir.is_dir():
            loaded: list[dict[str, Any]] = []
            for p in sorted(test_dir.glob("*.json")):
                obj = _safe_read_json(p)
                if isinstance(obj, dict):
                    loaded.append(obj)
            return loaded
        return []

    def _resolve_checkpoint_path(
        self, exp_dir: Path, config: str, run_data: dict[str, Any] | None
    ) -> tuple[Path | None, str | None]:
        direct = exp_dir / config / "checkpoint.json"
        if direct.is_file():
            return direct, f"{exp_dir.name}/{config}"

        source = ((run_data or {}).get("args") or {}).get("source")
        if source:
            src_path = Path(source)
            if not src_path.is_absolute():
                src_path = (self.project_root / src_path).resolve()
            # Prefer matching config, fallback to full_memory in source experiment
            for candidate_cfg in (config, "full_memory"):
                cand = src_path / candidate_cfg / "checkpoint.json"
                if cand.is_file():
                    return cand, f"{src_path.name}/{candidate_cfg}"

        # Fallback: check full_memory or own_memory inside exp_dir if requested config didn't have one
        if config != "full_memory":
            alt = exp_dir / "full_memory" / "checkpoint.json"
            if alt.is_file():
                return alt, f"{exp_dir.name}/full_memory"
        return None, None

    def list_experiments(self) -> dict[str, Any]:
        alf_root = self.results_dir / "alfworld"
        alfworld_runs: list[dict[str, Any]] = []
        if alf_root.is_dir():
            for exp_dir in sorted(alf_root.iterdir(), key=lambda p: p.name, reverse=True):
                if not exp_dir.is_dir():
                    continue
                run_data = _safe_read_json(exp_dir / "run.json") or {}
                summary_data = _safe_read_json(exp_dir / "summary.json")
                ma_summary = _safe_read_json(exp_dir / "multi_agent_summary.json")
                if not summary_data and isinstance(ma_summary, dict):
                    ts = ma_summary.get("test_summary")
                    if isinstance(ts, list):
                        summary_data = ts
                    elif isinstance(ts, dict):
                        summary_data = [{"config": k, **v} for k, v in ts.items() if isinstance(v, dict)]
                args = run_data.get("args") if isinstance(run_data, dict) else {}
                args = args if isinstance(args, dict) else {}

                configs = self._discover_configs(exp_dir, run_data)
                target_test = len(run_data.get("test_ids") or []) or args.get("test") or 0
                target_stream = len(run_data.get("stream_ids") or []) or args.get("stream") or 0

                # Progress & memory availability
                completed_counts: dict[str, int] = {}
                mem_configs: list[str] = []
                for cfg in configs:
                    eps = self._load_config_episodes(exp_dir, cfg)
                    test_eps = [e for e in eps if e.get("phase") == "test"]
                    completed_counts[cfg] = len(test_eps)
                    if (exp_dir / cfg / "checkpoint.json").is_file():
                        mem_configs.append(cfg)

                ckpt_path, ckpt_source = self._resolve_checkpoint_path(exp_dir, "full_memory", run_data)
                has_summary = isinstance(summary_data, list) and len(summary_data) > 0
                if has_summary:
                    status = "completed"
                elif any(v > 0 for v in completed_counts.values()) or (exp_dir / "trained_agents").is_dir() or any(
                    (exp_dir / c / "validate_calls.jsonl").is_file() for c in configs
                ):
                    status = "running" if (target_test > 0 or target_stream > 0) else "partial"
                else:
                    status = "partial"

                best_success = None
                if has_summary:
                    rates = [row.get("success") for row in summary_data if isinstance(row.get("success"), (int, float))]
                    if rates:
                        best_success = max(rates)

                alfworld_runs.append(
                    {
                        "id": exp_dir.name,
                        "model": args.get("model") or "unknown",
                        "provider": args.get("provider") or "",
                        "started": run_data.get("started") or "",
                        "status": status,
                        "configs": configs,
                        "target_stream": target_stream,
                        "target_test": target_test,
                        "test_progress": completed_counts,
                        "has_summary": has_summary,
                        "has_memory": ckpt_path is not None,
                        "checkpoint_source": ckpt_source,
                        "memory_configs": mem_configs,
                        "source": args.get("source"),
                        "best_success": best_success,
                    }
                )

        # Recommend abc18_qwen35_9b_20261202 if present, else first completed with memory
        default_exp = None
        for preferred in ("abc18_qwen35_9b_20261202", "ablate30_qwen35_9b_20261202"):
            if any(r["id"] == preferred for r in alfworld_runs):
                default_exp = preferred
                break
        if not default_exp:
            completed = [r for r in alfworld_runs if r["status"] == "completed"]
            default_exp = completed[0]["id"] if completed else (alfworld_runs[0]["id"] if alfworld_runs else None)

        gsm8k_info = self.load_gsm8k()
        ext_info = self.load_extensions()

        return {
            "alfworld": alfworld_runs,
            "default_alfworld": default_exp,
            "gsm8k": [
                {
                    "id": r["id"],
                    "model": r["model"],
                    "configs": r["configs"],
                    "checkpoints": r["checkpoints"],
                    "n_points": len(r["curve"]),
                }
                for r in gsm8k_info.get("runs", [])
            ],
            "extensions_summary": {
                "lsh_count": len(ext_info.get("lsh", [])),
                "multi_agent_count": len(ext_info.get("multi_agent", [])),
            },
        }

    def _summarize_config(
        self,
        exp_dir: Path,
        config: str,
        summary_row: dict[str, Any] | None,
        target_test: int,
    ) -> dict[str, Any]:
        episodes = self._load_config_episodes(exp_dir, config)
        stream_eps = [e for e in episodes if e.get("phase") == "experience"]
        test_eps = [e for e in episodes if e.get("phase") == "test"]

        n = len(test_eps)
        success_eps = [e for e in test_eps if e.get("success")]
        n_success = len(success_eps)

        # Compute per-type breakdown from test episodes
        by_type: dict[str, dict[str, Any]] = {
            t: {"passed": 0, "total": 0, "rate": 0.0, "avg_steps": 0.0}
            for t in ALFWORLD_TASK_TYPES
        }
        type_steps: dict[str, list[int]] = {t: [] for t in ALFWORLD_TASK_TYPES}
        failures: dict[str, int] = {}

        total_steps = 0
        total_invalid = 0
        total_repeats = 0
        total_tokens = 0
        total_ms = 0
        covered_cnt = 0
        error_cnt = 0

        for ep in test_eps:
            tt = ep.get("task_type") or _infer_category_from_task_id(ep.get("task_id"))
            if tt not in by_type:
                by_type[tt] = {"passed": 0, "total": 0, "rate": 0.0, "avg_steps": 0.0}
                type_steps[tt] = []
            by_type[tt]["total"] += 1
            if ep.get("success"):
                by_type[tt]["passed"] += 1
            steps = int(ep.get("steps") or 0)
            type_steps[tt].append(steps)

            total_steps += steps
            total_invalid += int(ep.get("invalid") or 0)
            total_repeats += int(ep.get("repeats") or 0)
            total_tokens += int(ep.get("tokens") or 0)
            total_ms += int(ep.get("ms") or 0)
            if ep.get("covered"):
                covered_cnt += 1
            if ep.get("error"):
                error_cnt += 1

            fail_label = ep.get("failure") or ("success" if ep.get("success") else "unknown")
            failures[fail_label] = failures.get(fail_label, 0) + 1

        for tt, info in by_type.items():
            tot = info["total"]
            if tot > 0:
                info["rate"] = round(info["passed"] / tot, 4)
                info["avg_steps"] = round(sum(type_steps[tt]) / tot, 1)
            elif summary_row and isinstance(summary_row.get("by_type"), dict) and tt in summary_row["by_type"]:
                p, t = _parse_ratio(summary_row["by_type"][tt])
                info["passed"] = p
                info["total"] = t
                info["rate"] = round(p / t, 4) if t > 0 else 0.0

        success_rate = round(n_success / n, 4) if n > 0 else 0.0
        ci95 = _wilson_or_wald_ci95(n_success, n)
        steps_all = round(total_steps / n, 1) if n > 0 else 0.0
        steps_success = round(sum(int(e.get("steps") or 0) for e in success_eps) / n_success, 1) if n_success > 0 else 0.0
        invalid_rate = round(total_invalid / total_steps, 4) if total_steps > 0 else 0.0
        repeat_rate = round(total_repeats / total_steps, 4) if total_steps > 0 else 0.0
        covered_rate = round(covered_cnt / n, 4) if n > 0 else 0.0

        # Align headline summary metrics with summary.json when present
        if summary_row:
            n = int(summary_row.get("n", n))
            success_rate = float(summary_row.get("success", success_rate))
            ci95 = float(summary_row.get("ci95", ci95))
            steps_all = float(summary_row.get("steps_all", steps_all))
            steps_success = float(summary_row.get("steps_success", steps_success))
            invalid_rate = float(summary_row.get("invalid_rate", invalid_rate))
            repeat_rate = float(summary_row.get("repeat_rate", repeat_rate))
            covered_rate = float(summary_row.get("covered", covered_rate))
            error_cnt = int(summary_row.get("errors", error_cnt))

        # Stream learning curve
        stream_curve: list[dict[str, Any]] = []
        cum_ok = 0
        recent_outcomes: list[int] = []
        stream_tokens = 0
        for idx, ep in enumerate(stream_eps):
            ok = 1 if ep.get("success") else 0
            cum_ok += ok
            recent_outcomes.append(ok)
            if len(recent_outcomes) > 5:
                recent_outcomes.pop(0)
            stream_tokens += int(ep.get("tokens") or 0)
            stream_curve.append(
                {
                    "episode": idx + 1,
                    "task_id": ep.get("task_id"),
                    "task_type": ep.get("task_type") or _infer_category_from_task_id(ep.get("task_id")),
                    "success": bool(ok),
                    "steps": int(ep.get("steps") or 0),
                    "tokens": int(ep.get("tokens") or 0),
                    "cum_success_rate": round(cum_ok / (idx + 1), 4),
                    "rolling_success_rate": round(sum(recent_outcomes) / len(recent_outcomes), 4),
                }
            )

        return {
            "config": config,
            "n": n,
            "target_n": target_test or n,
            "n_success": n_success,
            "success": success_rate,
            "ci95": ci95,
            "steps_all": steps_all,
            "steps_success": steps_success,
            "invalid_rate": invalid_rate,
            "repeat_rate": repeat_rate,
            "covered": covered_rate,
            "errors": error_cnt,
            "total_tokens": total_tokens,
            "avg_tokens": round(total_tokens / n, 0) if n > 0 else 0,
            "avg_ms": round(total_ms / n, 0) if n > 0 else 0,
            "stream_n": len(stream_eps),
            "stream_success": (
                summary_row.get("stream_success")
                if summary_row and summary_row.get("stream_success") is not None
                else (f"{cum_ok}/{len(stream_eps)}" if stream_eps else None)
            ),
            "stream_tokens": stream_tokens,
            "by_type": by_type,
            "failures": failures,
            "stream_curve": stream_curve,
        }

    def load_alfworld_overview(self, exp_id: str) -> dict[str, Any]:
        exp_dir = self._safe_alfworld_dir(exp_id)
        raw_run = _safe_read_json(exp_dir / "run.json") or {}
        run_meta = {k: v for k, v in raw_run.items() if k != "source_hashes"} if isinstance(raw_run, dict) else {}
        args = run_meta.get("args") if isinstance(run_meta.get("args"), dict) else {}

        summary_list = _safe_read_json(exp_dir / "summary.json")
        if not summary_list:
            ma_summary = _safe_read_json(exp_dir / "multi_agent_summary.json")
            if isinstance(ma_summary, dict):
                ts = ma_summary.get("test_summary")
                if isinstance(ts, list):
                    summary_list = ts
                elif isinstance(ts, dict):
                    summary_list = [{"config": k, **v} for k, v in ts.items() if isinstance(v, dict)]
        summary_map: dict[str, dict[str, Any]] = {}
        if isinstance(summary_list, list):
            for row in summary_list:
                if isinstance(row, dict) and (row.get("config") or row.get("arm")):
                    key = str(row.get("config") or row.get("arm"))
                    summary_map[key] = row

        configs = self._discover_configs(exp_dir, run_meta)
        target_test = len(run_meta.get("test_ids") or []) or int(args.get("test") or 0)
        config_metrics = [
            self._summarize_config(exp_dir, cfg, summary_map.get(cfg), target_test)
            for cfg in configs
        ]

        # Cross-experiment comparison across ALFWorld directories with test data
        cross_comparison: list[dict[str, Any]] = []
        alf_root = self.results_dir / "alfworld"
        if alf_root.is_dir():
            for other_dir in sorted(alf_root.iterdir(), key=lambda p: p.name):
                if not other_dir.is_dir():
                    continue
                other_run = _safe_read_json(other_dir / "run.json") or {}
                other_args = other_run.get("args") if isinstance(other_run, dict) else {}
                other_args = other_args if isinstance(other_args, dict) else {}
                other_summary = _safe_read_json(other_dir / "summary.json")
                other_cfgs = self._discover_configs(other_dir, other_run)
                other_target = len(other_run.get("test_ids") or []) or int(other_args.get("test") or 0)
                other_sum_map = {
                    str(r["config"]): r
                    for r in (other_summary if isinstance(other_summary, list) else [])
                    if isinstance(r, dict) and r.get("config")
                }
                rows: list[dict[str, Any]] = []
                for cfg in other_cfgs:
                    s = self._summarize_config(other_dir, cfg, other_sum_map.get(cfg), other_target)
                    if s["n"] > 0:
                        rows.append(
                            {
                                "config": cfg,
                                "n": s["n"],
                                "target_n": s["target_n"],
                                "success": s["success"],
                                "ci95": s["ci95"],
                                "steps_all": s["steps_all"],
                                "steps_success": s["steps_success"],
                                "total_tokens": s["total_tokens"],
                                "covered": s["covered"],
                            }
                        )
                if rows:
                    cross_comparison.append(
                        {
                            "id": other_dir.name,
                            "model": other_args.get("model") or "unknown",
                            "status": "completed" if other_sum_map else "running",
                            "configs": rows,
                        }
                    )

        ckpt_path, ckpt_source = self._resolve_checkpoint_path(exp_dir, "full_memory", run_meta)

        return {
            "id": exp_id,
            "model": args.get("model") or "unknown",
            "provider": args.get("provider") or "",
            "started": run_meta.get("started") or "",
            "consolidate_every": args.get("consolidate_every") or (args.get("settings") or {}).get("CONSOLIDATE_EVERY"),
            "source": args.get("source"),
            "checkpoint_source": ckpt_source,
            "has_memory": ckpt_path is not None,
            "has_summary": bool(summary_map),
            "target_stream": len(run_meta.get("stream_ids") or []) or int(args.get("stream") or 0),
            "target_test": target_test,
            "configs": config_metrics,
            "cross_experiment_comparison": cross_comparison,
        }

    def load_memory_and_consolidation(self, exp_id: str, config: str = "full_memory") -> dict[str, Any]:
        exp_dir = self._safe_alfworld_dir(exp_id)
        run_data = _safe_read_json(exp_dir / "run.json") or {}
        args = run_data.get("args") if isinstance(run_data, dict) else {}
        args = args if isinstance(args, dict) else {}
        settings = args.get("settings") if isinstance(args.get("settings"), dict) else {}

        ckpt_path, ckpt_source = self._resolve_checkpoint_path(exp_dir, config, run_data)
        if ckpt_path is None:
            return {
                "id": exp_id,
                "config": config,
                "available": False,
                "checkpoint_source": None,
                "message": "No checkpoint.json found for this experiment or its source.",
                "entries": [],
                "graph": {"nodes": [], "edges": [], "edge_type_counts": {}, "node_kind_counts": {}},
                "reports": [],
                "validation": [],
                "trie_vocabulary": [],
            }

        mtime = ckpt_path.stat().st_mtime
        cache_key = (str(ckpt_path), config)
        cached = self._memory_cache.get(cache_key)
        if cached and cached[0] == mtime:
            result = dict(cached[1])
            result["id"] = exp_id
            result["requested_config"] = config
            result["checkpoint_source"] = ckpt_source
            return result

        ckpt_raw = _safe_read_json(ckpt_path)
        if not isinstance(ckpt_raw, dict):
            raise ValueError(f"Failed to parse checkpoint JSON: {ckpt_path}")

        bias = float(settings.get("IMPORTANCE_OUTCOME_BIAS", 0.2))
        fail_w = float(settings.get("FAILURE_OUTCOME_WEIGHT", 0.3))
        prune_min = int(settings.get("PRUNE_MIN_EXPERIENCES", 30))
        prune_keep = float(settings.get("PRUNE_KEEP_RATIO", 0.8))
        rule_min_rel = float(settings.get("RULE_MIN_RELEVANCE", 0.3))
        capacity = int(settings.get("MEMORY_CAPACITY", 3000))

        memory_obj = ckpt_raw.get("memory") or {}
        raw_entries = memory_obj.get("entries") or []

        entries: list[dict[str, Any]] = []
        entry_by_id: dict[str, dict[str, Any]] = {}
        category_best_success: dict[str, tuple[float, str]] = {}

        for raw_e in raw_entries:
            if not isinstance(raw_e, dict):
                continue
            # Strip 4096-dim embedding immediately
            e = {k: v for k, v in raw_e.items() if k != "embedding"}
            eid_str = str(e.get("entry_id"))
            outcome = float(e.get("outcome") or 0.0)
            relevance = float(e.get("relevance") or 0.0)
            access_count = int(e.get("access_count") or 0)
            outcome_term = outcome if outcome > 0 else fail_w * abs(outcome)
            access_factor = 1.0 + math.log(1.0 + access_count)
            importance = relevance * (bias + outcome_term) * access_factor
            major_cat = str(e.get("task_type") or "").split("|")[0] or _infer_category_from_task_id(e.get("task_id"))

            e["id_str"] = eid_str
            e["major_category"] = major_cat
            e["importance"] = round(importance, 6)
            e["importance_breakdown"] = {
                "relevance": round(relevance, 4),
                "outcome_term": round(outcome_term, 4),
                "bias": bias,
                "access_factor": round(access_factor, 4),
                "importance": round(importance, 6),
            }
            e["protected_reason"] = "rule" if e.get("kind") == "rule" else None
            entries.append(e)
            entry_by_id[eid_str] = e

            if e.get("kind") == "experience" and outcome > 0:
                prev = category_best_success.get(major_cat)
                if prev is None or importance > prev[0]:
                    category_best_success[major_cat] = (importance, eid_str)

        for _cat, (_imp, best_eid) in category_best_success.items():
            if best_eid in entry_by_id and not entry_by_id[best_eid]["protected_reason"]:
                entry_by_id[best_eid]["protected_reason"] = "category_best_success"

        # Graph enrichment
        raw_graph = memory_obj.get("graph") or {}
        raw_nodes = raw_graph.get("nodes") or []
        raw_edges = raw_graph.get("edges") or []

        edges: list[dict[str, Any]] = []
        edge_type_counts: dict[str, int] = {et: 0 for et in EDGE_TYPES}
        degree_map: dict[str, int] = {}
        weighted_degree_map: dict[str, float] = {}

        for ed in raw_edges:
            if not isinstance(ed, dict):
                continue
            src = str(ed.get("src"))
            dst = str(ed.get("dst"))
            etype = str(ed.get("type") or "unknown")
            weight = float(ed.get("weight") or 1.0)
            edges.append(
                {
                    "src": src,
                    "dst": dst,
                    "type": etype,
                    "weight": round(weight, 4),
                    "label": ed.get("label") or "",
                }
            )
            edge_type_counts[etype] = edge_type_counts.get(etype, 0) + 1
            degree_map[src] = degree_map.get(src, 0) + 1
            degree_map[dst] = degree_map.get(dst, 0) + 1
            weighted_degree_map[src] = weighted_degree_map.get(src, 0.0) + weight
            weighted_degree_map[dst] = weighted_degree_map.get(dst, 0.0) + weight

        nodes: list[dict[str, Any]] = []
        node_kind_counts: dict[str, int] = {}
        for nd in raw_nodes:
            if not isinstance(nd, dict):
                continue
            raw_id = nd.get("id")
            id_str = str(raw_id)
            kind = str(nd.get("kind") or "concept")
            entry = entry_by_id.get(id_str)
            if entry:
                if kind == "rule":
                    label = f"Rule #{id_str}: {entry.get('major_category', 'rule')}"
                else:
                    task_txt = str(entry.get("task_text") or "").strip()
                    label = f"#{id_str} {task_txt[:42]}" if task_txt else f"Exp #{id_str}"
                major_cat = entry["major_category"]
                outcome = float(entry.get("outcome") or 0.0)
                importance = entry["importance"]
                task_type = entry.get("task_type") or ""
            else:
                label = id_str
                major_cat = id_str.split("|")[0] if "|" in id_str else "concept"
                outcome = None
                importance = None
                task_type = ""

            sub_kind = kind
            if kind == "experience" and outcome is not None:
                sub_kind = "experience_success" if outcome > 0 else "experience_fail"
            node_kind_counts[sub_kind] = node_kind_counts.get(sub_kind, 0) + 1

            nodes.append(
                {
                    "id": id_str,
                    "raw_id": raw_id,
                    "kind": kind,
                    "sub_kind": sub_kind,
                    "label": label,
                    "task_type": task_type,
                    "major_category": major_cat,
                    "outcome": outcome,
                    "importance": importance,
                    "degree": degree_map.get(id_str, 0),
                    "weighted_degree": round(weighted_degree_map.get(id_str, 0.0), 2),
                }
            )

        # Build Trie vocabulary mapping token -> node IDs
        vocab_map: dict[str, set[str]] = {}
        node_id_set = {n["id"] for n in nodes}
        for n in nodes:
            if n["kind"] == "concept":
                term = n["id"].lower()
                vocab_map.setdefault(term, set()).add(n["id"])
                if "|" in term:
                    for part in term.split("|"):
                        if part:
                            vocab_map.setdefault(part, set()).add(n["id"])
        for e in entries:
            eid = e["id_str"]
            for kw in e.get("keywords") or []:
                kw_l = str(kw).lower().strip()
                if kw_l:
                    vocab_map.setdefault(kw_l, set()).add(eid)
                    if kw_l in node_id_set:
                        vocab_map[kw_l].add(kw_l)
            cat = e.get("major_category", "").lower()
            if cat:
                vocab_map.setdefault(cat, set()).add(eid)

        trie_vocabulary = [
            {"term": term, "node_ids": sorted(nids)}
            for term, nids in sorted(vocab_map.items())
        ]

        # Top weighted found_at relations for quick exploration
        top_relations = sorted(
            [ed for ed in edges if ed["type"] == "relation"],
            key=lambda x: (-x["weight"], x["src"], x["dst"]),
        )[:25]

        # Consolidation reports
        reports = ckpt_raw.get("reports") or []

        # Validation replay-gate audit
        raw_val = ckpt_raw.get("validation") or []
        validation: list[dict[str, Any]] = []
        for idx, item in enumerate(raw_val):
            if not isinstance(item, dict):
                continue
            tasks = item.get("tasks") or []
            without_ok = 0
            with_ok = 0
            without_steps = 0
            with_steps = 0
            task_rows: list[dict[str, Any]] = []
            for t in tasks:
                wo = t.get("without_rule") or {}
                wi = t.get("with_rule") or {}
                wo_s = bool(wo.get("success"))
                wi_s = bool(wi.get("success"))
                wo_st = int(wo.get("steps") or 0)
                wi_st = int(wi.get("steps") or 0)
                without_ok += int(wo_s)
                with_ok += int(wi_s)
                without_steps += wo_st
                with_steps += wi_st
                tid = str(t.get("task_id") or "")
                task_rows.append(
                    {
                        "task_id": tid,
                        "short_name": tid.split("/")[1] if "/" in tid else tid,
                        "category": _infer_category_from_task_id(tid),
                        "without_rule": {"success": wo_s, "steps": wo_st},
                        "with_rule": {"success": wi_s, "steps": wi_st},
                        "step_delta": wi_st - wo_st,
                    }
                )
            cat = task_rows[0]["category"] if task_rows else "unknown"
            step_delta = with_steps - without_steps
            reduction_pct = round(((without_steps - with_steps) / without_steps) * 100.0, 1) if without_steps > 0 else 0.0
            validation.append(
                {
                    "index": idx,
                    "rule": item.get("rule") or "",
                    "passed": bool(item.get("passed")),
                    "category": cat,
                    "n_tasks": len(task_rows),
                    "without_success": without_ok,
                    "with_success": with_ok,
                    "without_total_steps": without_steps,
                    "with_total_steps": with_steps,
                    "step_delta": step_delta,
                    "step_reduction_pct": reduction_pct,
                    "tasks": task_rows,
                }
            )

        payload = {
            "id": exp_id,
            "requested_config": config,
            "available": True,
            "checkpoint_source": ckpt_source,
            "formula_params": {
                "bias": bias,
                "failure_weight": fail_w,
                "prune_min_experiences": prune_min,
                "prune_keep_ratio": prune_keep,
                "rule_min_relevance": rule_min_rel,
                "capacity": capacity,
                "formula": "importance = relevance * (0.2 + (outcome if outcome > 0 else 0.3 * abs(outcome))) * (1 + ln(1 + access_count))",
            },
            "stats": {
                "total_entries": len(entries),
                "experience_count": sum(1 for e in entries if e.get("kind") == "experience"),
                "rule_count": sum(1 for e in entries if e.get("kind") == "rule"),
                "task_count": memory_obj.get("task_count", 0),
                "node_count": len(nodes),
                "edge_count": len(edges),
            },
            "entries": sorted(entries, key=lambda x: (-x["importance"], x["id_str"])),
            "graph": {
                "nodes": nodes,
                "edges": edges,
                "edge_type_counts": edge_type_counts,
                "node_kind_counts": node_kind_counts,
                "top_relations": top_relations,
            },
            "trie_vocabulary": trie_vocabulary,
            "reports": reports,
            "validation": validation,
        }
        self._memory_cache[cache_key] = (mtime, payload)
        out = dict(payload)
        out["stage_costs"] = self.load_stage_costs(exp_id, config)
        return out

    def load_stage_costs(self, exp_id: str, config: str = "full_memory") -> dict[str, Any]:
        """Compute 4-stage lifecycle cost breakdown (Train / Summarize / Validate / Test) & amortization."""
        exp_dir = self._safe_alfworld_dir(exp_id)
        run_data = _safe_read_json(exp_dir / "run.json") or {}
        ckpt_path, ckpt_source = self._resolve_checkpoint_path(exp_dir, config, run_data)
        ckpt_dir = ckpt_path.parent if ckpt_path else (exp_dir / config)

        # Gather mtimes for cache key
        watch_files: list[Path] = []
        if ckpt_path and ckpt_path.is_file():
            watch_files.append(ckpt_path)
        if ckpt_dir.is_dir():
            watch_files.extend(ckpt_dir.glob("summary_calls*.jsonl"))
            watch_files.extend(ckpt_dir.glob("validate_calls*.jsonl"))
            watch_files.extend(ckpt_dir.glob("llm_calls_*.jsonl"))
        test_cfg_dir = exp_dir / config
        if test_cfg_dir.is_dir():
            if (test_cfg_dir / "episodes.jsonl").is_file():
                watch_files.append(test_cfg_dir / "episodes.jsonl")
            if (test_cfg_dir / "test_episodes").is_dir():
                watch_files.extend((test_cfg_dir / "test_episodes").glob("*.json"))
        no_demo_dir = exp_dir / "no_demo"
        if no_demo_dir.is_dir() and (no_demo_dir / "episodes.jsonl").is_file():
            watch_files.append(no_demo_dir / "episodes.jsonl")

        max_mtime = max((p.stat().st_mtime for p in watch_files if p.exists()), default=0.0)
        cache_key = (exp_id, config)
        cached = self._stage_cache.get(cache_key)
        if cached and cached[0] == max_mtime:
            return cached[1]

        # 1. Train stage (from checkpoint records, or stream episodes)
        train_recs: list[dict[str, Any]] = []
        if ckpt_path and ckpt_path.is_file():
            ckpt_obj = _safe_read_json(ckpt_path)
            if isinstance(ckpt_obj, dict) and isinstance(ckpt_obj.get("records"), list):
                train_recs = ckpt_obj["records"]
        if not train_recs and ckpt_dir.is_dir():
            train_recs = [e for e in self._load_config_episodes(ckpt_dir.parent, ckpt_dir.name) if e.get("phase") == "experience"]

        train_tokens = sum(int(r.get("tokens") or 0) for r in train_recs)
        train_ms = sum(int(r.get("ms") or 0) for r in train_recs)
        train_steps = sum(int(r.get("steps") or 0) for r in train_recs)
        train_success = sum(1 for r in train_recs if r.get("success"))

        # 2. Consolidate: Summarize
        sum_calls = 0
        sum_tokens = 0
        sum_ms = 0
        sum_models: set[str] = set()
        if ckpt_dir.is_dir():
            for p in sorted(ckpt_dir.glob("summary_calls*.jsonl")):
                for rec in _safe_read_jsonl(p):
                    sum_calls += 1
                    sum_tokens += int(rec.get("prompt_tokens") or 0) + int(rec.get("completion_tokens") or 0)
                    sum_ms += int(rec.get("ms") or 0)
                    if rec.get("model"):
                        sum_models.add(str(rec["model"]))

        # 3. Consolidate: Validate (prefer dedicated validate_calls*.jsonl if present; else tag filter in llm_calls)
        val_calls = 0
        val_tokens = 0
        val_ms = 0
        val_retries = 0
        val_models: set[str] = set()
        reflect_calls = 0
        reflect_tokens = 0
        reflect_ms = 0

        if ckpt_dir.is_dir():
            val_files = sorted(ckpt_dir.glob("validate_calls*.jsonl"))
            if val_files:
                for p in val_files:
                    for rec in _safe_read_jsonl(p):
                        val_calls += 1
                        val_tokens += int(rec.get("prompt_tokens") or 0) + int(rec.get("completion_tokens") or 0)
                        val_ms += int(rec.get("ms") or 0)
                        val_retries += int(rec.get("retries") or 0)
                        if rec.get("model"):
                            val_models.add(str(rec["model"]))

            for p in sorted(ckpt_dir.glob("llm_calls*.jsonl")):
                for rec in _safe_read_jsonl(p):
                    tag = str(rec.get("tag") or "")
                    tok = int(rec.get("prompt_tokens") or 0) + int(rec.get("completion_tokens") or 0)
                    ms = int(rec.get("ms") or 0)
                    if tag == "reflect":
                        reflect_calls += 1
                        reflect_tokens += tok
                        reflect_ms += ms
                    elif not val_files and tag.startswith("validate_"):
                        val_calls += 1
                        val_tokens += tok
                        val_ms += ms
                        val_retries += int(rec.get("retries") or 0)
                        if rec.get("model"):
                            val_models.add(str(rec["model"]))

        # 4. Test stage (in current experiment)
        test_eps = [e for e in self._load_config_episodes(exp_dir, config) if e.get("phase") == "test"]
        test_tokens = sum(int(e.get("tokens") or 0) for e in test_eps)
        test_ms = sum(int(e.get("ms") or 0) for e in test_eps)
        test_steps = sum(int(e.get("steps") or 0) for e in test_eps)
        test_success = sum(1 for e in test_eps if e.get("success"))

        # Baseline (no_demo) in current experiment for amortization comparison
        base_eps = [e for e in self._load_config_episodes(exp_dir, "no_demo") if e.get("phase") == "test"]
        base_tokens = sum(int(e.get("tokens") or 0) for e in base_eps)
        base_steps = sum(int(e.get("steps") or 0) for e in base_eps)
        base_ms = sum(int(e.get("ms") or 0) for e in base_eps)

        total_tokens = train_tokens + sum_tokens + val_tokens + test_tokens
        total_ms = train_ms + sum_ms + val_ms + test_ms

        def _pct(part: int, whole: int) -> float:
            return round((part / whole) * 100.0, 1) if whole > 0 else 0.0

        stages = [
            {
                "key": "train",
                "label": "Train (Stream)",
                "episodes": len(train_recs),
                "success": train_success,
                "steps": train_steps,
                "calls": len(train_recs),
                "tokens": train_tokens,
                "ms": train_ms,
                "token_share_pct": _pct(train_tokens, total_tokens),
                "ms_share_pct": _pct(train_ms, total_ms),
                "extra": f"reflect: {reflect_calls} calls ({reflect_tokens} tok)",
            },
            {
                "key": "consolidate_summarize",
                "label": "Consolidate: Summarize",
                "episodes": 0,
                "success": 0,
                "steps": 0,
                "calls": sum_calls,
                "tokens": sum_tokens,
                "ms": sum_ms,
                "token_share_pct": _pct(sum_tokens, total_tokens),
                "ms_share_pct": _pct(sum_ms, total_ms),
                "models": sorted(sum_models),
                "extra": f"{sum_calls} summary calls",
            },
            {
                "key": "consolidate_validate",
                "label": "Consolidate: Validate Gate",
                "episodes": 0,
                "success": 0,
                "steps": 0,
                "calls": val_calls,
                "tokens": val_tokens,
                "ms": val_ms,
                "retries": val_retries,
                "token_share_pct": _pct(val_tokens, total_tokens),
                "ms_share_pct": _pct(val_ms, total_ms),
                "models": sorted(val_models),
                "extra": f"{val_calls} replay calls (single-thread gate)",
            },
            {
                "key": "test",
                "label": "Test (Eval)",
                "episodes": len(test_eps),
                "success": test_success,
                "steps": test_steps,
                "calls": len(test_eps),
                "tokens": test_tokens,
                "ms": test_ms,
                "token_share_pct": _pct(test_tokens, total_tokens),
                "ms_share_pct": _pct(test_ms, total_ms),
                "extra": f"{test_success}/{len(test_eps)} passed",
            },
        ]

        n_test = len(test_eps)
        n_base = len(base_eps)
        base_tok_per_task = (base_tokens / n_base) if n_base > 0 else 0.0
        test_tok_per_task = (test_tokens / n_test) if n_test > 0 else 0.0
        base_steps_per_task = (base_steps / n_base) if n_base > 0 else 0.0
        test_steps_per_task = (test_steps / n_test) if n_test > 0 else 0.0
        tokens_saved_per_task = round(base_tok_per_task - test_tok_per_task, 1) if (n_base and n_test) else 0.0
        steps_saved_per_task = round(base_steps_per_task - test_steps_per_task, 2) if (n_base and n_test) else 0.0
        consolidate_total_tokens = sum_tokens + val_tokens
        consolidate_total_ms = sum_ms + val_ms
        break_even_tasks = (
            math.ceil(consolidate_total_tokens / tokens_saved_per_task)
            if tokens_saved_per_task > 0 and consolidate_total_tokens > 0
            else None
        )

        result = {
            "id": exp_id,
            "config": config,
            "checkpoint_source": ckpt_source,
            "total_tokens": total_tokens,
            "total_ms": total_ms,
            "stages": stages,
            "amortization": {
                "baseline_config": "no_demo",
                "baseline_n": n_base,
                "test_n": n_test,
                "baseline_test_tokens": base_tokens,
                "test_tokens": test_tokens,
                "tokens_saved_total": base_tokens - test_tokens if (n_base and n_test) else 0,
                "tokens_saved_per_task": tokens_saved_per_task,
                "baseline_steps_per_task": round(base_steps_per_task, 1),
                "test_steps_per_task": round(test_steps_per_task, 1),
                "steps_saved_per_task": steps_saved_per_task,
                "baseline_test_ms": base_ms,
                "test_ms": test_ms,
                "consolidate_total_tokens": consolidate_total_tokens,
                "consolidate_total_ms": consolidate_total_ms,
                "break_even_test_tasks": break_even_tasks,
            },
        }
        self._stage_cache[cache_key] = (max_mtime, result)
        return result

    def list_episodes(self, exp_id: str) -> dict[str, Any]:
        exp_dir = self._safe_alfworld_dir(exp_id)
        run_data = _safe_read_json(exp_dir / "run.json") or {}
        configs = self._discover_configs(exp_dir, run_data)

        tasks_map: dict[str, dict[str, Any]] = {}
        for cfg in configs:
            for ep in self._load_config_episodes(exp_dir, cfg):
                tid = str(ep.get("task_id") or "")
                if not tid:
                    continue
                phase = str(ep.get("phase") or "test")
                key = f"{phase}::{tid}"
                if key not in tasks_map:
                    parts = tid.split("/")
                    short = parts[1] if len(parts) > 1 else tid
                    tasks_map[key] = {
                        "task_id": tid,
                        "short_name": short,
                        "phase": phase,
                        "task_type": ep.get("task_type") or _infer_category_from_task_id(tid),
                        "configs": {},
                    }
                tasks_map[key]["configs"][cfg] = {
                    "success": bool(ep.get("success")),
                    "steps": int(ep.get("steps") or 0),
                    "tokens": int(ep.get("tokens") or 0),
                    "ms": int(ep.get("ms") or 0),
                    "invalid": int(ep.get("invalid") or 0),
                    "repeats": int(ep.get("repeats") or 0),
                    "failure": ep.get("failure") or ("success" if ep.get("success") else "unknown"),
                    "covered": bool(ep.get("covered")),
                }

        episodes_list = list(tasks_map.values())
        for item in episodes_list:
            cfgs = item["configs"]
            base = cfgs.get("no_demo")
            full = cfgs.get("full_memory")
            step_diff = None
            outcome_improved = False
            if base and full:
                step_diff = base["steps"] - full["steps"]
                outcome_improved = (not base["success"]) and full["success"]
            item["step_diff"] = step_diff
            item["outcome_improved"] = outcome_improved

        # Put test tasks first, ordered with biggest positive improvements at the top
        episodes_list.sort(
            key=lambda x: (
                0 if x["phase"] == "test" else 1,
                0 if x["outcome_improved"] else 1,
                -(x["step_diff"] if x["step_diff"] is not None else -999),
                x["task_id"],
            )
        )

        return {
            "id": exp_id,
            "configs": configs,
            "episodes": episodes_list,
        }

    def _get_step1_prompts(self, exp_dir: Path, config: str) -> dict[str, dict[str, Any]]:
        cfg_dir = exp_dir / config
        if not cfg_dir.is_dir():
            return {}
        llm_files = sorted(cfg_dir.glob("llm_calls_*.jsonl"))
        if not llm_files:
            return {}

        max_mtime = max(p.stat().st_mtime for p in llm_files)
        cache_key = (str(exp_dir), config)
        cached = self._prompt_cache.get(cache_key)
        if cached and cached[0] == max_mtime:
            return cached[1]

        index: dict[str, dict[str, Any]] = {}
        for p in llm_files:
            for rec in _safe_read_jsonl(p):
                if rec.get("tag") != "act":
                    continue
                msgs = rec.get("messages") or []
                user_txt = "\n".join(
                    str(m.get("content") or "")
                    for m in msgs
                    if isinstance(m, dict) and m.get("role") == "user"
                )
                if "Tried so far: nothing yet" not in user_txt:
                    continue
                extracted = _extract_prompt_sections(user_txt)
                out_str = str(rec.get("output") or "").strip()
                if out_str:
                    index[f"out::{out_str}"] = extracted
                if extracted.get("task_goal"):
                    index.setdefault(f"goal::{extracted['task_goal'].lower()}", extracted)

        self._prompt_cache[cache_key] = (max_mtime, index)
        return index

    def _build_replay_side(
        self, exp_dir: Path, config: str, task_id: str, phase: str | None
    ) -> dict[str, Any] | None:
        eps = self._load_config_episodes(exp_dir, config)
        match = None
        for ep in eps:
            if ep.get("task_id") == task_id and (phase is None or ep.get("phase") == phase):
                match = ep
                break
        if match is None:
            return None

        traj = match.get("trajectory") or []
        parsed_traj: list[dict[str, Any]] = []
        for step in traj:
            parsed = _parse_step_output(step.get("output"))
            parsed_traj.append(
                {
                    "t": int(step.get("t") or len(parsed_traj) + 1),
                    "think": parsed["think"],
                    "action": step.get("action") or parsed["action"],
                    "valid": bool(step.get("valid", True)),
                    "obs": step.get("obs") or "",
                    "raw_output": step.get("output") or "",
                }
            )

        prompt_info: dict[str, Any] = {
            "has_memory_prompt": False,
            "rules": [],
            "similar_tasks": [],
            "hints": [],
            "task_goal": "",
            "raw_memory_prompt": "",
        }
        prompt_index = self._get_step1_prompts(exp_dir, config)
        if parsed_traj:
            first_out = parsed_traj[0]["raw_output"].strip()
            if first_out and f"out::{first_out}" in prompt_index:
                prompt_info = prompt_index[f"out::{first_out}"]
            elif parsed_traj[0].get("obs"):
                # Fallback match via "Your task is to: ..." in first observation
                m = re.search(r"Your task is to:\s*(.+)", parsed_traj[0]["obs"])
                if m:
                    goal_key = f"goal::{m.group(1).strip().lower()}"
                    if goal_key in prompt_index:
                        prompt_info = prompt_index[goal_key]

        return {
            "config": config,
            "task_id": task_id,
            "phase": match.get("phase") or "test",
            "task_type": match.get("task_type") or _infer_category_from_task_id(task_id),
            "success": bool(match.get("success")),
            "failure": match.get("failure") or ("success" if match.get("success") else "unknown"),
            "steps": int(match.get("steps") or len(parsed_traj)),
            "tokens": int(match.get("tokens") or 0),
            "ms": int(match.get("ms") or 0),
            "invalid": int(match.get("invalid") or 0),
            "repeats": int(match.get("repeats") or 0),
            "covered": bool(match.get("covered")),
            "shown": match.get("shown") or [],
            "step1_memory": prompt_info,
            "trajectory": parsed_traj,
        }

    def load_episode_replay(
        self,
        exp_id: str,
        task_id: str,
        left_cfg: str = "no_demo",
        right_cfg: str = "full_memory",
        phase: str | None = None,
    ) -> dict[str, Any]:
        exp_dir = self._safe_alfworld_dir(exp_id)
        left = self._build_replay_side(exp_dir, left_cfg, task_id, phase)
        right = self._build_replay_side(exp_dir, right_cfg, task_id, phase)
        if left is None and right is None:
            raise FileNotFoundError(f"Task {task_id} not found in {left_cfg} or {right_cfg}")
        return {
            "id": exp_id,
            "task_id": task_id,
            "left": left,
            "right": right,
        }

    def load_gsm8k(self) -> dict[str, Any]:
        gsm_root = self.results_dir / "gsm8k"
        runs: list[dict[str, Any]] = []
        if not gsm_root.is_dir():
            return {"runs": runs}

        for run_dir in sorted(gsm_root.iterdir(), key=lambda p: p.name):
            if not run_dir.is_dir():
                continue
            run_meta = _safe_read_json(run_dir / "run.json") or {}
            curve_raw = _safe_read_json(run_dir / "curve.json")
            tasks_csv = run_dir / "tasks.csv"

            # Parse tasks.csv for per-(config, checkpoint) token/latency stats or curve synthesis
            csv_stats: dict[tuple[str, int], dict[str, Any]] = {}
            if tasks_csv.is_file():
                try:
                    with tasks_csv.open("r", encoding="utf-8", newline="") as fh:
                        reader = csv.DictReader(fh)
                        for row in reader:
                            if row.get("phase") != "test":
                                continue
                            cfg = str(row.get("config") or "default")
                            ckpt = int(float(row.get("checkpoint") or 0))
                            key = (cfg, ckpt)
                            bucket = csv_stats.setdefault(
                                key,
                                {
                                    "config": cfg,
                                    "model": str(row.get("model") or ""),
                                    "checkpoint": ckpt,
                                    "n": 0,
                                    "ok": 0,
                                    "tokens": 0,
                                    "ms": 0,
                                    "attempts": 0,
                                    "memory_size": 0,
                                },
                            )
                            bucket["n"] += 1
                            bucket["ok"] += int(float(row.get("success") or 0) > 0)
                            bucket["tokens"] += int(float(row.get("tokens") or 0))
                            bucket["ms"] += int(float(row.get("ms") or 0))
                            bucket["attempts"] += int(float(row.get("attempts") or 0))
                            bucket["memory_size"] = max(bucket["memory_size"], int(float(row.get("memory_size") or 0)))
                except OSError:
                    pass

            curve: list[dict[str, Any]] = []
            if isinstance(curve_raw, list) and curve_raw:
                for pt in curve_raw:
                    if not isinstance(pt, dict):
                        continue
                    cfg = str(pt.get("config") or "default")
                    ckpt = int(pt.get("checkpoint") or 0)
                    extra = csv_stats.get((cfg, ckpt), {})
                    n = int(pt.get("n") or extra.get("n") or 0)
                    curve.append(
                        {
                            "config": cfg,
                            "model": pt.get("model") or extra.get("model") or "",
                            "checkpoint": ckpt,
                            "n": n,
                            "accuracy": float(pt.get("accuracy") or 0.0),
                            "ci95": float(pt.get("ci95") or 0.0),
                            "avg_tokens": round(extra["tokens"] / extra["n"], 0) if extra.get("n") else None,
                            "avg_ms": round(extra["ms"] / extra["n"], 0) if extra.get("n") else None,
                            "memory_size": extra.get("memory_size"),
                        }
                    )
            elif csv_stats:
                for (cfg, ckpt), bucket in sorted(csv_stats.items(), key=lambda x: (x[0][0], x[0][1])):
                    n = bucket["n"]
                    acc = round(bucket["ok"] / n, 4) if n > 0 else 0.0
                    curve.append(
                        {
                            "config": cfg,
                            "model": bucket["model"],
                            "checkpoint": ckpt,
                            "n": n,
                            "accuracy": acc,
                            "ci95": _wilson_or_wald_ci95(bucket["ok"], n),
                            "avg_tokens": round(bucket["tokens"] / n, 0) if n > 0 else None,
                            "avg_ms": round(bucket["ms"] / n, 0) if n > 0 else None,
                            "memory_size": bucket["memory_size"],
                        }
                    )

            if not curve:
                continue

            configs = sorted({c["config"] for c in curve})
            checkpoints = sorted({c["checkpoint"] for c in curve})
            model = curve[0].get("model") or ((run_meta.get("args") or {}).get("model") if isinstance(run_meta, dict) else "") or "unknown"

            runs.append(
                {
                    "id": run_dir.name,
                    "model": model,
                    "configs": configs,
                    "checkpoints": checkpoints,
                    "curve": curve,
                }
            )

        return {"runs": runs}

    def load_strong_consolidator(self) -> dict[str, Any]:
        """Load strong vs weak consolidator comparison, with live fallback if still running."""
        if not self.results_dir.is_dir():
            return {"status": "pending", "file": None, "data": None, "live_progress": None}

        candidates = sorted(self.results_dir.glob("strong_consolidator*.json"), reverse=True)
        for path in candidates:
            raw = _safe_read_json(path)
            if isinstance(raw, dict) and ("baseline" in raw or "strong_consolidator" in raw):
                return {
                    "status": "completed",
                    "file": path.name,
                    "data": _strip_embeddings(raw),
                    "live_progress": None,
                }

        # Check running ALFWorld directory strong_consolidate_*
        alf_root = self.results_dir / "alfworld"
        if alf_root.is_dir():
            for sc_dir in sorted(alf_root.glob("strong_consolidate*"), reverse=True):
                if not sc_dir.is_dir():
                    continue
                fm_dir = sc_dir / "full_memory"
                if not fm_dir.is_dir():
                    continue
                sum_calls = 0
                sum_tokens = 0
                sum_ms = 0
                sum_models: set[str] = set()
                for p in sorted(fm_dir.glob("summary_calls*.jsonl")):
                    for rec in _safe_read_jsonl(p):
                        sum_calls += 1
                        sum_tokens += int(rec.get("prompt_tokens") or 0) + int(rec.get("completion_tokens") or 0)
                        sum_ms += int(rec.get("ms") or 0)
                        if rec.get("model"):
                            sum_models.add(str(rec["model"]))

                val_calls = 0
                val_tokens = 0
                val_ms = 0
                val_models: set[str] = set()
                for p in sorted(fm_dir.glob("validate_calls*.jsonl")):
                    for rec in _safe_read_jsonl(p):
                        val_calls += 1
                        val_tokens += int(rec.get("prompt_tokens") or 0) + int(rec.get("completion_tokens") or 0)
                        val_ms += int(rec.get("ms") or 0)
                        if rec.get("model"):
                            val_models.add(str(rec["model"]))

                return {
                    "status": "running",
                    "file": None,
                    "dir": sc_dir.name,
                    "data": None,
                    "live_progress": {
                        "summary_calls": sum_calls,
                        "summary_tokens": sum_tokens,
                        "summary_ms": sum_ms,
                        "summarizer_models": sorted(sum_models),
                        "validate_calls": val_calls,
                        "validate_tokens": val_tokens,
                        "validate_ms": val_ms,
                        "validator_models": sorted(val_models),
                    },
                }

        return {"status": "pending", "file": None, "data": None, "live_progress": None}

    def load_extensions(self) -> dict[str, Any]:
        """Auto-discover Extra 1 (LSH), Extra 2 (Multi-Agent), and Strong Consolidator outputs."""
        lsh_items: list[dict[str, Any]] = []
        multi_agent_items: list[dict[str, Any]] = []
        lsh_benchmark: dict[str, Any] | None = None
        multi_agent_consensus: dict[str, Any] | None = None
        lsh_alfworld: list[dict[str, Any]] = []
        multi_agent_alfworld: list[dict[str, Any]] = []

        if not self.results_dir.is_dir():
            return {
                "lsh": lsh_items,
                "multi_agent": multi_agent_items,
                "lsh_benchmark": None,
                "lsh_alfworld": [],
                "multi_agent_consensus": None,
                "multi_agent_alfworld": [],
                "strong_consolidator": self.load_strong_consolidator(),
            }

        seen_paths: set[Path] = set()
        for path in sorted(self.results_dir.rglob("*.json")):
            try:
                rel = path.relative_to(self.results_dir)
            except ValueError:
                continue
            if len(rel.parts) > 3:
                continue
            name_l = path.name.lower()
            parent_l = "/".join(rel.parts[:-1]).lower()
            if name_l in ("checkpoint.json", "run.json", "summary.json", "curve.json", "pending_tests.json"):
                continue
            if "test_episodes" in rel.parts:
                continue

            is_lsh = "lsh" in name_l or "lsh" in parent_l
            is_ma = any(tok in name_l or tok in parent_l for tok in ("multi_agent", "multiagent", "conflict", "consensus"))
            if not (is_lsh or is_ma):
                continue
            if path in seen_paths:
                continue
            seen_paths.add(path)

            data = _safe_read_json(path)
            if data is None:
                continue
            clean = _strip_embeddings(data)
            entry = {
                "name": path.stem,
                "path": str(rel),
                "modified": path.stat().st_mtime,
                "data": clean,
            }
            if is_lsh:
                lsh_items.append(entry)
                if isinstance(clean, dict) and "scale_benchmark" in clean and lsh_benchmark is None:
                    lsh_benchmark = {"file": str(rel), **clean}
            if is_ma:
                multi_agent_items.append(entry)
                if isinstance(clean, dict) and "scenario_a_normal_parallel" in clean and multi_agent_consensus is None:
                    multi_agent_consensus = {"file": str(rel), **clean}

        # Scan ALFWorld LSH and Multi-Agent end-to-end experiments
        alf_root = self.results_dir / "alfworld"
        if alf_root.is_dir():
            for exp_dir in sorted(alf_root.iterdir(), key=lambda p: p.name, reverse=True):
                if not exp_dir.is_dir():
                    continue
                name_l = exp_dir.name.lower()
                if "lsh" in name_l:
                    ov = self.load_alfworld_overview(exp_dir.name)
                    if ov["configs"]:
                        lsh_alfworld.append(
                            {
                                "id": ov["id"],
                                "model": ov["model"],
                                "status": "completed" if ov["has_summary"] else "running",
                                "target_test": ov["target_test"],
                                "configs": [
                                    {
                                        "config": c["config"],
                                        "n": c["n"],
                                        "target_n": c["target_n"],
                                        "success": c["success"],
                                        "ci95": c["ci95"],
                                        "steps_all": c["steps_all"],
                                        "steps_success": c["steps_success"],
                                        "total_tokens": c["total_tokens"],
                                        "covered": c["covered"],
                                    }
                                    for c in ov["configs"]
                                    if c["n"] > 0
                                ],
                            }
                        )

                if name_l.startswith("multi_agent"):
                    run_data = _safe_read_json(exp_dir / "run.json") or {}
                    args = run_data.get("args") if isinstance(run_data, dict) else {}
                    args = args if isinstance(args, dict) else {}
                    arms = list(args.get("arms") or self._discover_configs(exp_dir, run_data))
                    ma_summary = _safe_read_json(exp_dir / "multi_agent_summary.json")
                    ov = self.load_alfworld_overview(exp_dir.name)

                    trained_agents: list[dict[str, Any]] = []
                    ta_dir = exp_dir / "trained_agents"
                    if ta_dir.is_dir():
                        for agent_dir in sorted(ta_dir.iterdir()):
                            if not agent_dir.is_dir():
                                continue
                            ckpt = _safe_read_json(agent_dir / "checkpoint.json")
                            entries = ((ckpt or {}).get("memory") or {}).get("entries") or []
                            reports = (ckpt or {}).get("reports") or []
                            val = (ckpt or {}).get("validation") or []
                            records = (ckpt or {}).get("records") or []
                            sum_calls = sum(len(_safe_read_jsonl(p)) for p in agent_dir.glob("summary_calls*.jsonl"))
                            llm_calls = sum(len(_safe_read_jsonl(p)) for p in agent_dir.glob("llm_calls*.jsonl"))
                            trained_agents.append(
                                {
                                    "name": agent_dir.name,
                                    "records": len(records),
                                    "entries": len(entries),
                                    "experiences": sum(1 for e in entries if e.get("kind") == "experience"),
                                    "rules": sum(1 for e in entries if e.get("kind") == "rule"),
                                    "reports": len(reports),
                                    "validations": len(val),
                                    "summary_calls": sum_calls,
                                    "llm_calls": llm_calls,
                                }
                            )

                    multi_agent_alfworld.append(
                        {
                            "id": exp_dir.name,
                            "model": args.get("model") or "unknown",
                            "status": "completed" if ma_summary or ov["has_summary"] else "running",
                            "arms": arms,
                            "target_test": ov["target_test"],
                            "configs": ov["configs"],
                            "trained_agents": trained_agents,
                            "multi_agent_summary": _strip_embeddings(ma_summary) if isinstance(ma_summary, dict) else None,
                        }
                    )

        return {
            "lsh": lsh_items,
            "multi_agent": multi_agent_items,
            "lsh_benchmark": lsh_benchmark,
            "lsh_alfworld": lsh_alfworld,
            "multi_agent_consensus": multi_agent_consensus,
            "multi_agent_alfworld": multi_agent_alfworld,
            "strong_consolidator": self.load_strong_consolidator(),
        }
