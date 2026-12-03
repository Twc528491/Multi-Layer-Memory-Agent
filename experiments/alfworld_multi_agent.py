"""Multi-Agent ALFWorld parallel memory accumulation, shared graph sync, and evaluation.

Compares parallel 3x6 multi-agent sharing (balanced & specialized sharding across
versioning_consensus, crdt, empirical) against single-agent 6-episode (same wall-clock)
and single-agent 18-episode (same data budget) baselines.

Examples:
  python -m experiments.alfworld_multi_agent --model Qwen/Qwen3-8B --provider siliconflow --stream 18 --test 12 --workers 6
  python -m experiments.alfworld_multi_agent --resume results/alfworld/multi_agent12_qwen3_8b_20261202 --workers 6
  python -m experiments.alfworld_multi_agent --eval-source results/alfworld/multi_agent12_qwen3_8b_20261202 --test 134 --workers 6
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime
import json
import os
from pathlib import Path
import random
import time
from types import SimpleNamespace
from typing import Dict, List, Sequence, Tuple

import config
from agent.agent import MemoryAgent
from agent.baselines import NullMemory
from envs.alfworld_env import ALFWorldEnv, parse_game_dir, stratified_sample
from experiments.alfworld_compare import _exit_with_parent, summarize
from experiments.alfworld_full import (
    apply_cfg,
    atomic_json,
    cfg_values,
    make_agent,
    memory_state,
    record_result,
    restore_memory,
    result_path,
    source_hashes,
)
from index.embedder import Embedder
from llm.client import LLMClient
from memory.entry import MemoryEntry
from memory.multi_agent import SharedKnowledgeGraph
from memory.system import MemorySystem

ALL_ARMS = [
    "no_demo",
    "single_balanced_6",
    "single_specialized_6",
    "single_agent_18",
    "multi_balanced_vc",
    "multi_balanced_crdt",
    "multi_balanced_emp",
    "multi_specialized_vc",
]
_WORKERS: dict = {}


class _IdentityEmbedder:
    """Offline embedder preserving snapshot cache_key when restoring pre-embedded entries."""

    def __init__(self, cache_key: Sequence) -> None:
        self.cache_key = tuple(cache_key)

    def embed(self, texts: List[str]) -> List[List[float]]:
        dim = self.cache_key[2] if len(self.cache_key) >= 3 else config.EMBED_DIM
        return [[0.0] * int(dim) for _ in texts]


class _NoOpSummarizer:
    def chat(self, *args, **kwargs) -> str:
        return ""


def split_balanced(stream_ids: Sequence[str], num_agents: int = 3) -> List[List[str]]:
    """Distribute each coarse ALFWorld task type round-robin so every agent sees all types."""
    if num_agents < 1:
        raise ValueError("num_agents must be >= 1")
    buckets: Dict[str, List[str]] = defaultdict(list)
    for tid in stream_ids:
        buckets[parse_game_dir(tid)["type"]].append(tid)
    shards: List[List[str]] = [[] for _ in range(num_agents)]
    for coarse in sorted(buckets):
        for idx, tid in enumerate(buckets[coarse]):
            shards[idx % num_agents].append(tid)
    return shards


def split_specialized(stream_ids: Sequence[str], num_agents: int = 3) -> List[List[str]]:
    """Partition coarse task types across agents so each agent specializes in disjoint domains."""
    if num_agents < 1:
        raise ValueError("num_agents must be >= 1")
    buckets: Dict[str, List[str]] = defaultdict(list)
    for tid in stream_ids:
        buckets[parse_game_dir(tid)["type"]].append(tid)
    types = sorted(buckets)
    shards: List[List[str]] = [[] for _ in range(num_agents)]
    n_types = max(1, len(types))
    for t_idx, coarse in enumerate(types):
        owner = (t_idx * num_agents) // n_types
        shards[owner].extend(buckets[coarse])
    return shards


def train_single_agent(args, train_name: str, cdir: Path, stream_ids: List[str]) -> dict:
    """Train one agent sequentially on `stream_ids` with resumable per-episode checkpoints."""
    cdir.mkdir(parents=True, exist_ok=True)
    path = cdir / "checkpoint.json"
    agent = make_agent(args, "full_memory", cdir)
    state = {
        "version": 1,
        "done": [],
        "records": [],
        "reports": [],
        "validation": [],
        "pending_consolidation": False,
        "train_seconds": 0.0,
    }
    t_start = time.perf_counter()
    try:
        if path.exists():
            state = json.loads(path.read_text(encoding="utf-8"))
            if state["done"] != stream_ids[: len(state["done"])]:
                raise ValueError(f"{train_name}: checkpoint does not match expected stream")
            restore_memory(agent.memory, state["memory"])
        agent.tasks_learned = len(state["done"])
        agent.validation_records = state.get("validation", [])

        def save() -> None:
            state["memory"] = memory_state(agent.memory)
            state["validation"] = agent.validation_records
            atomic_json(path, state)

        def consolidate_pending() -> None:
            if not state["pending_consolidation"]:
                return
            try:
                report = agent.memory.consolidate(
                    len(state["done"]), agent.env.describe(), agent.validate_rule
                )
            except Exception:
                save()
                raise
            state["reports"].append(asdict(report))
            state["pending_consolidation"] = False
            save()

        consolidate_pending()
        for tid in stream_ids[len(state["done"]) :]:
            ep_t0 = time.perf_counter()
            result = agent.solve(agent.env.reset(tid), learn=True)
            state["train_seconds"] = round(
                float(state.get("train_seconds", 0.0)) + (time.perf_counter() - ep_t0), 3
            )
            state["records"].append(record_result(agent, tid, result))
            state["done"].append(tid)
            n = len(state["done"])
            state["pending_consolidation"] = bool(
                args.consolidate_every and n % args.consolidate_every == 0
            )
            save()
            print(
                f"[train:{train_name}] 经验 {n}/{len(stream_ids)} "
                f"{'成功' if result.success else '失败'} {result.steps} 步",
                flush=True,
            )
            consolidate_pending()
        if not path.exists():
            save()
        return {
            "train_name": train_name,
            "episodes": len(state["done"]),
            "train_seconds": state.get("train_seconds", round(time.perf_counter() - t_start, 3)),
            "entries": len(state["memory"]["entries"]),
        }
    finally:
        agent.env.close()


def build_synced_checkpoint(
    agent_checkpoints: Dict[str, dict],
    strategy: str,
    *,
    env_name: str = "alfworld",
    cfg_dict: dict | None = None,
    seed: int = 0,
) -> Tuple[dict, dict]:
    """Merge multiple trained agent checkpoints via SharedKnowledgeGraph without API calls."""
    if not agent_checkpoints:
        raise ValueError("agent_checkpoints cannot be empty")

    first_cp = next(iter(agent_checkpoints.values()))
    emb_identity = first_cp["memory"]["embedding_identity"]
    settings = SimpleNamespace(**(cfg_dict or cfg_values()))
    graph = SharedKnowledgeGraph(strategy=strategy)

    all_done: List[str] = []
    all_records: List[dict] = []
    for aid in sorted(agent_checkpoints):
        cp = agent_checkpoints[aid]
        all_done.extend(cp.get("done", []))
        all_records.extend(cp.get("records", []))
        for raw_entry in cp["memory"]["entries"]:
            entry = MemoryEntry(**raw_entry)
            graph.publish(aid, entry)

    if strategy == "crdt":
        graph.sync_all()
    elif strategy == "empirical" and graph.open_disputes():
        rng = random.Random(seed)
        max_steps = max(12, len(graph.open_disputes()) * 12)
        for _ in range(max_steps):
            pick = graph.select_for_trial()
            if pick is None:
                break
            did, arm = pick
            p = max(0.15, min(0.95, 0.5 + 0.4 * float(arm.entry.outcome)))
            graph.submit_trial_outcome(did, arm.record_id, rng.random() < p)

    merged_mem = MemorySystem(
        _IdentityEmbedder(emb_identity),
        _NoOpSummarizer(),
        cfg=settings,
        env_name=env_name,
    )
    active = graph.active_entries()
    # Import experiences before rules so graph nodes/concepts are populated cleanly
    ordered_active = sorted(
        active, key=lambda r: (0 if r.entry.kind == "experience" else 1, r.created_seq)
    )
    imported_count = 0
    for rec in ordered_active:
        if merged_mem.import_entry(rec.entry) is not None:
            imported_count += 1

    mem_snapshot = merged_mem.export_state()
    mem_snapshot["task_count"] = sum(
        int(cp["memory"].get("task_count", len(cp.get("done", []))))
        for cp in agent_checkpoints.values()
    )

    synced_cp = {
        "version": 1,
        "done": all_done,
        "records": all_records,
        "reports": [],
        "validation": [],
        "pending_consolidation": False,
        "memory": mem_snapshot,
    }
    sync_info = {
        "strategy": strategy,
        "agents": sorted(agent_checkpoints),
        "active_shared": len(active),
        "imported_entries": imported_count,
        "conflicts": len(graph.conflicts()),
        "stats": graph.stats(),
    }
    return synced_cp, sync_info


def _make_eval_agent(args, name: str, cdir: Path) -> MemoryAgent:
    apply_cfg(args.settings)
    llm = LLMClient(args.model, args.provider, log_path=cdir / f"llm_calls_{os.getpid()}.jsonl")
    if name == "no_demo":
        memory = NullMemory()
    else:
        summary = LLMClient(
            args.summarizer_model,
            args.summarizer_provider,
            log_path=cdir / f"summary_calls_{os.getpid()}.jsonl",
        )
        memory = MemorySystem(
            Embedder(config.EMBED_MODEL, dimensions=config.EMBED_DIM),
            summary,
            cfg=SimpleNamespace(**args.settings),
        )
    return MemoryAgent(
        ALFWorldEnv(),
        llm,
        memory,
        consolidate_every=0,
        working_memory=args.working_memory,
        use_reflection=config.USE_REFLECTION,
    )


def evaluate_arm_episode(args, name: str, cdir: Path, task_id: str) -> dict:
    key = (str(cdir), name)
    if key not in _WORKERS:
        agent = _make_eval_agent(args, name, cdir)
        if name != "no_demo":
            state = json.loads((cdir / "checkpoint.json").read_text(encoding="utf-8"))
            if state.get("pending_consolidation"):
                raise RuntimeError(f"{name}: cannot evaluate while consolidation pending")
            restore_memory(agent.memory, state["memory"])
        agent.memory.freeze(True)
        _WORKERS[key] = agent
    agent = _WORKERS[key]
    try:
        result = agent.solve(agent.env.reset(task_id), learn=False)
        return record_result(agent, task_id, result)
    finally:
        agent.env.close()


def _load_checkpoints(base_dir: Path, names: Sequence[str]) -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    for n in names:
        cp_path = base_dir / n / "checkpoint.json"
        if not cp_path.exists():
            raise FileNotFoundError(f"missing trained checkpoint: {cp_path}")
        cp = json.loads(cp_path.read_text(encoding="utf-8"))
        if cp.get("pending_consolidation"):
            raise RuntimeError(f"checkpoint has pending consolidation: {cp_path}")
        out[n] = cp
    return out


def _prepare_eval_checkpoints(out: Path, train_dir: Path, arms: Sequence[str], cfg_dict: dict, seed: int) -> dict:
    """Materialize each evaluation arm's checkpoint.json from trained agent checkpoints."""
    sync_reports: dict = {}

    def load_if_needed(names: Sequence[str]) -> Dict[str, dict]:
        return _load_checkpoints(train_dir, names)

    arm_to_strategy = {
        "multi_balanced_vc": ("balanced", "versioning_consensus"),
        "multi_balanced_crdt": ("balanced", "crdt"),
        "multi_balanced_emp": ("balanced", "empirical"),
        "multi_specialized_vc": ("specialized", "versioning_consensus"),
    }

    for arm in arms:
        cdir = out / arm
        cdir.mkdir(parents=True, exist_ok=True)
        if arm == "no_demo":
            continue
        cp_target = cdir / "checkpoint.json"
        if arm == "single_balanced_6":
            cp = load_if_needed(["balanced_agent_0"])["balanced_agent_0"]
            atomic_json(cp_target, cp)
        elif arm == "single_specialized_6":
            cp = load_if_needed(["specialized_agent_0"])["specialized_agent_0"]
            atomic_json(cp_target, cp)
        elif arm == "single_agent_18":
            cp = load_if_needed(["single_agent_18"])["single_agent_18"]
            atomic_json(cp_target, cp)
        elif arm in arm_to_strategy:
            kind, strat = arm_to_strategy[arm]
            agent_names = [f"{kind}_agent_{i}" for i in range(3)]
            cps = load_if_needed(agent_names)
            synced_cp, info = build_synced_checkpoint(
                cps, strat, cfg_dict=cfg_dict, seed=seed
            )
            atomic_json(cp_target, synced_cp)
            sync_reports[arm] = info
    return sync_reports


def _collect_arm_results(out: Path, arms: Sequence[str], test_ids: Sequence[str]) -> None:
    for arm in arms:
        cdir = out / arm
        rows = []
        for tid in test_ids:
            p = result_path(cdir, tid)
            if p.exists():
                rows.append(json.loads(p.read_text(encoding="utf-8")))
        (cdir / "episodes.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
            encoding="utf-8",
        )
    summarize(out, list(arms))


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--model", default="Qwen/Qwen3-8B")
    p.add_argument("--provider", default="siliconflow")
    p.add_argument("--summarizer-model", default=None)
    p.add_argument("--summarizer-provider", default=None)
    p.add_argument("--arms", nargs="+", choices=ALL_ARMS, default=ALL_ARMS)
    p.add_argument("--working-memory", choices=["", "generic", "alfworld"], default="generic")
    p.add_argument("--stream", type=int, default=18)
    p.add_argument("--test", type=int, default=12)
    p.add_argument("--split", choices=["valid_seen", "valid_unseen"], default="valid_unseen")
    p.add_argument("--consolidate-every", type=int, default=6)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    p.add_argument("--resume", default=None)
    p.add_argument("--eval-source", default=None, help="复用已训练的多 Agent 目录，直接扩测")
    args = p.parse_args()

    if args.workers < 1 or args.test < 1 or args.stream < 3:
        p.error("workers/test must be positive and stream >= 3")

    if args.resume:
        out = Path(args.resume)
        manifest = json.loads((out / "run.json").read_text(encoding="utf-8"))
        if manifest.get("version") != 1 or manifest["source_hashes"] != source_hashes():
            raise ValueError("run source code changed; use a new output directory")
        workers = args.workers
        args = SimpleNamespace(**manifest["args"])
        args.workers = workers
        train_dir = Path(getattr(args, "eval_source", None) or out) / "trained_agents"
    else:
        out = Path(args.out or f"results/alfworld/multi_agent_{datetime.now():%Y%m%d-%H%M%S}")
        if (out / "run.json").exists():
            p.error("output already contains a run; use --resume")
        args.summarizer_model = args.summarizer_model or args.model
        args.summarizer_provider = args.summarizer_provider or args.provider
        args.settings = cfg_values()

        env = ALFWorldEnv()
        try:
            stream_ids = stratified_sample(env.game_ids("train"), args.stream, args.seed + 2)
            test_ids = stratified_sample(env.game_ids(args.split), args.test, args.seed)
        finally:
            env.close()

        balanced_shards = split_balanced(stream_ids, 3)
        specialized_shards = split_specialized(stream_ids, 3)

        manifest = {
            "version": 1,
            "args": vars(args),
            "stream_ids": stream_ids,
            "balanced_shards": balanced_shards,
            "specialized_shards": specialized_shards,
            "test_ids": test_ids,
            "source_hashes": source_hashes(),
            "started": datetime.now().isoformat(),
        }
        atomic_json(out / "run.json", manifest)
        train_dir = Path(args.eval_source) / "trained_agents" if args.eval_source else out / "trained_agents"

    # 1. Parallel experience stream training (unless reusing --eval-source)
    train_timings: dict = {}
    if not getattr(args, "eval_source", None):
        train_jobs: List[Tuple[str, List[str]]] = []
        if "single_agent_18" in args.arms:
            train_jobs.append(("single_agent_18", manifest["stream_ids"]))
        if any(a in args.arms for a in ("single_balanced_6", "multi_balanced_vc", "multi_balanced_crdt", "multi_balanced_emp")):
            for i, shard in enumerate(manifest["balanced_shards"]):
                train_jobs.append((f"balanced_agent_{i}", shard))
        if any(a in args.arms for a in ("single_specialized_6", "multi_specialized_vc")):
            for i, shard in enumerate(manifest["specialized_shards"]):
                train_jobs.append((f"specialized_agent_{i}", shard))

        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_exit_with_parent,
            initargs=(os.getpid(),),
        ) as pool:
            futs = {
                pool.submit(train_single_agent, args, tname, train_dir / tname, tids): tname
                for tname, tids in train_jobs
            }
            for fut in as_completed(futs):
                tname = futs[fut]
                train_timings[tname] = fut.result()

    # 2. Sync multi-agent graphs into frozen arm checkpoints
    sync_reports = _prepare_eval_checkpoints(out, train_dir, args.arms, args.settings, args.seed)

    # 3. Concurrent evaluation on unified test set
    errors = []
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_exit_with_parent,
        initargs=(os.getpid(),),
    ) as pool:
        futures = {}
        for tid in manifest["test_ids"]:
            for arm in args.arms:
                if not result_path(out / arm, tid).exists():
                    futures[pool.submit(evaluate_arm_episode, args, arm, out / arm, tid)] = (arm, tid)
        for fut in as_completed(futures):
            arm, tid = futures[fut]
            try:
                rec = fut.result()
            except Exception as err:
                errors.append({"config": arm, "task_id": tid, "error_type": type(err).__name__})
                print(f"[{arm}] 接口/执行异常 {type(err).__name__}，--resume 重跑", flush=True)
                continue
            atomic_json(result_path(out / arm, tid), rec)
            print(f"[{arm}] 测试 {'成功' if rec['success'] else rec['failure']} {rec['steps']} 步", flush=True)

    atomic_json(out / "pending_tests.json", errors)
    _collect_arm_results(out, args.arms, manifest["test_ids"])

    # 4. Save timing & multi-agent metadata summary
    bal_times = [train_timings[f"balanced_agent_{i}"]["train_seconds"] for i in range(3) if f"balanced_agent_{i}" in train_timings]
    spec_times = [train_timings[f"specialized_agent_{i}"]["train_seconds"] for i in range(3) if f"specialized_agent_{i}" in train_timings]
    s18_time = train_timings.get("single_agent_18", {}).get("train_seconds")
    bal_wall = max(bal_times) if bal_times else None
    spec_wall = max(spec_times) if spec_times else None
    ma_summary = {
        "model": args.model,
        "provider": args.provider,
        "stream_total": len(manifest["stream_ids"]),
        "test_total": len(manifest["test_ids"]),
        "arms": args.arms,
        "train_timings": train_timings,
        "wall_clock_summary": {
            "single_agent_18_s": s18_time,
            "balanced_3x6_parallel_wall_s": bal_wall,
            "specialized_3x6_parallel_wall_s": spec_wall,
            "balanced_parallel_speedup": round(s18_time / bal_wall, 2) if s18_time and bal_wall else None,
            "specialized_parallel_speedup": round(s18_time / spec_wall, 2) if s18_time and spec_wall else None,
        },
        "sync_reports": sync_reports,
        "test_summary": json.loads((out / "summary.json").read_text(encoding="utf-8")),
    }
    atomic_json(out / "multi_agent_summary.json", ma_summary)
    print((out / "summary.md").read_text(encoding="utf-8"))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
