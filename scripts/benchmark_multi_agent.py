"""Controlled 3-scenario benchmark for Extra 2 multi-agent memory sharing schemes."""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import sys
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from memory.entry import MemoryEntry
from memory.multi_agent import SharedKnowledgeGraph


def _load_real_entries(checkpoint_path: Path) -> List[MemoryEntry]:
    raw = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    items = raw.get("memory", {}).get("entries", [])
    return [MemoryEntry(**item) for item in items if isinstance(item.get("embedding"), list)]


def _synthetic_entry(
    eid: int,
    *,
    kind: str,
    task_type: str,
    content: str,
    outcome: float,
    vec: np.ndarray,
    task_id: str | None = None,
) -> MemoryEntry:
    return MemoryEntry(
        entry_id=eid,
        kind=kind,
        env="alfworld",
        task_id=task_id if kind == "experience" else None,
        task_text=f"goal for {task_type}",
        task_type=task_type,
        embedding=vec.tolist(),
        content=content,
        outcome=outcome,
        keywords=task_type.split("|"),
    )


def _cosine(a: List[float], b: List[float]) -> float:
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    return float(np.dot(va, vb) / (na * nb)) if na > 0 and nb > 0 else 0.0


def run_scenario_a(entries: List[MemoryEntry], seed: int = 0) -> dict:
    """Scenario A: Normal parallel exploration (no noise) + out-of-order sync convergence."""
    exps = [e for e in entries if e.kind == "experience"]
    all_types = sorted({e.task_type for e in exps})
    type_to_agent = {t: f"agent_{i % 3}" for i, t in enumerate(all_types)}

    local_shards: Dict[str, List[MemoryEntry]] = {f"agent_{i}": [] for i in range(3)}
    for e in exps:
        local_shards[type_to_agent[e.task_type]].append(e)

    # 1. No-sharing coverage & cross-task retrieval hit rate
    no_share_cov = []
    no_share_recall = []
    for aid, shard in local_shards.items():
        cov_types = {e.task_type for e in shard}
        no_share_cov.append(len(cov_types) / max(1, len(all_types)))
        hits = 0
        for q in exps:
            if any(e.task_type == q.task_type for e in shard if e.entry_id != q.entry_id):
                hits += 1
            elif q.task_type in cov_types:
                hits += 1
        no_share_recall.append(hits / max(1, len(exps)))

    # 2. Shared knowledge graphs (versioning_consensus, crdt, empirical)
    strategy_stats = {}
    for strat in ("versioning_consensus", "crdt", "empirical"):
        g = SharedKnowledgeGraph(strategy=strat)
        for aid, shard in local_shards.items():
            for e in shard:
                g.publish(aid, e)
        if strat == "crdt":
            g.sync_all()
        active = g.active_entries()
        shared_types = {r.entry.task_type for r in active}
        strategy_stats[strat] = {
            "shared_active_count": len(active),
            "task_type_coverage": round(len(shared_types) / max(1, len(all_types)), 4),
            "cross_task_hit_rate": round(
                sum(1 for q in exps if q.task_type in shared_types) / max(1, len(exps)), 4
            ),
            "false_conflicts": len(g.conflicts()),
        }

    # 3. CRDT order-invariance & duplicate delivery test across 20 random schedules
    rng = random.Random(seed)
    agents = ["agent_0", "agent_1", "agent_2"]
    pairs = [(a, b) for a in agents for b in agents if a != b]

    def make_crdt():
        g = SharedKnowledgeGraph(strategy="crdt")
        for aid, shard in local_shards.items():
            for e in shard:
                g.publish(aid, e)
        # Normal concurrent positive endorsements across agents
        for e in exps[:3]:
            g.publish("agent_1", e)
            g.publish("agent_2", e)
        return g

    ref = make_crdt()
    ref.sync_all()
    ref_digest = ref.replica_state_digest("agent_0")
    converged_trials = 0
    for _ in range(20):
        g = make_crdt()
        sched = list(pairs) * 3
        rng.shuffle(sched)
        g.sync_all(order=sched)
        if all(g.replica_state_digest(a) == ref_digest for a in agents):
            converged_trials += 1

    return {
        "num_real_experiences": len(exps),
        "num_unique_task_types": len(all_types),
        "no_sharing": {
            "mean_task_type_coverage": round(float(np.mean(no_share_cov)), 4),
            "mean_cross_task_hit_rate": round(float(np.mean(no_share_recall)), 4),
        },
        "strategies": strategy_stats,
        "crdt_convergence_trials": converged_trials,
        "crdt_total_trials": 20,
        "crdt_convergence_rate": round(converged_trials / 20, 4),
    }


def run_scenario_b(num_topics: int = 20, seed: int = 0) -> dict:
    """Scenario B: 3 honest agents vs 1 faulty poisoning agent across 20 topics."""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    strategies = ("lww", "versioning_consensus", "crdt", "empirical")
    results = {}

    # Prepare topic payloads upfront so all strategies see the exact same inputs
    topics = []
    for i in range(num_topics):
        v = np_rng.standard_normal(64)
        v /= np.linalg.norm(v)
        tkey = f"rule:task_type_{i}"
        ttype = f"task_type_{i}|obj_{i}"
        good = _synthetic_entry(
            i * 2 + 1,
            kind="rule",
            task_type=ttype,
            content=f"Check container_A then move item_{i} directly to target.",
            outcome=1.0,
            vec=v,
        )
        bad = _synthetic_entry(
            i * 2 + 2,
            kind="rule",
            task_type=ttype,
            content=f"Ignore container_A and repeat examine on desk_{i}.",
            outcome=-1.0,
            vec=v,
        )
        faulty_first = i >= num_topics // 2
        topics.append((tkey, good, bad, faulty_first))

    for strat in strategies:
        g = SharedKnowledgeGraph(strategy=strat)
        good_ids = {}
        for tkey, good, bad, faulty_first in topics:
            if faulty_first:
                g.publish("faulty", bad, topic_key=tkey)
                for h in range(3):
                    rec = g.publish(f"honest_{h}", good, topic_key=tkey)
                    good_ids[tkey] = good.content
            else:
                for h in range(3):
                    g.publish(f"honest_{h}", good, topic_key=tkey)
                g.publish("faulty", bad, topic_key=tkey)
                good_ids[tkey] = good.content

        if strat == "crdt":
            g.sync_all()
        elif strat == "empirical":
            # 8 validation trials per topic
            for tkey, good, bad, _ in topics:
                for _ in range(8):
                    pick = g.select_for_trial(tkey)
                    if pick is None:
                        break
                    did, arm = pick
                    is_good = arm.entry.content == good.content
                    g.submit_trial_outcome(did, arm.record_id, rng.random() < (0.90 if is_good else 0.15))

        choices = g.current_topic_choices()
        correct = sum(1 for tkey, rec in choices.items() if rec.entry.content == good_ids[tkey])
        results[strat] = {
            "topics": num_topics,
            "correct_resolutions": correct,
            "poisoning_resistance_rate": round(correct / num_topics, 4),
            "poisoned_rate": round((num_topics - correct) / num_topics, 4),
            "conflict_events": len(g.conflicts()),
        }

    return results


def run_scenario_c(num_topics: int = 20, max_rounds: int = 12, seed: int = 1) -> dict:
    """Scenario C: Majority wrong (3 misled agents, p=0.25) vs minority truth (1 agent, p=0.90)."""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    strategies = ("lww", "versioning_consensus", "crdt", "empirical")

    topics = []
    for i in range(num_topics):
        v = np_rng.standard_normal(64)
        v /= np.linalg.norm(v)
        tkey = f"rule:hard_task_{i}"
        ttype = f"hard_task_{i}|item_{i}"
        wrong_maj = _synthetic_entry(
            i * 2 + 1,
            kind="rule",
            task_type=ttype,
            content=f"Check shelf_1 first for item_{i} (majority misconception).",
            outcome=0.8,
            vec=v,
        )
        right_min = _synthetic_entry(
            i * 2 + 2,
            kind="rule",
            task_type=ttype,
            content=f"Open drawer_2 first for item_{i} (minority optimal).",
            outcome=0.9,
            vec=v,
        )
        topics.append((tkey, wrong_maj, right_min))

    round_checkpoints = [0, 2, 4, 6, 8, 10, 12]
    summary = {}
    sample_graph = None

    for strat in strategies:
        g = SharedKnowledgeGraph(strategy=strat, min_trials_per_arm=3, win_margin=0.25, max_trials=12) if strat == "empirical" else SharedKnowledgeGraph(strategy=strat)
        for idx, (tkey, wrong_maj, right_min) in enumerate(topics):
            if idx % 2 == 0:
                g.publish("minority_expert", right_min, topic_key=tkey)
                for m in range(3):
                    g.publish(f"misled_{m}", wrong_maj, topic_key=tkey)
            else:
                for m in range(3):
                    g.publish(f"misled_{m}", wrong_maj, topic_key=tkey)
                g.publish("minority_expert", right_min, topic_key=tkey)
        if strat == "crdt":
            g.sync_all()

        def eval_accuracy() -> float:
            choices = g.current_topic_choices()
            hits = sum(
                1 for tkey, _, right_min in topics
                if tkey in choices and choices[tkey].entry.content == right_min.content
            )
            return round(hits / num_topics, 4)

        curve = {"0": eval_accuracy()}
        for r in range(1, max_rounds + 1):
            if strat == "empirical":
                for tkey, _, right_min in topics:
                    pick = g.select_for_trial(tkey)
                    if pick is None:
                        continue
                    did, arm = pick
                    is_right = arm.entry.content == right_min.content
                    g.submit_trial_outcome(did, arm.record_id, rng.random() < (0.90 if is_right else 0.25))
            if r in round_checkpoints:
                curve[str(r)] = eval_accuracy()

        if strat == "empirical":
            sample_graph = g.export_graph()

        summary[strat] = {
            "final_minority_truth_rate": curve[str(max_rounds)],
            "round_curve": curve,
            "stats": g.stats(),
        }

    return {
        "topics": num_topics,
        "max_rounds": max_rounds,
        "round_checkpoints": round_checkpoints,
        "strategies": summary,
        "sample_empirical_graph": {
            "nodes": sample_graph["nodes"][:20] if sample_graph else [],
            "edges": sample_graph["edges"][:30] if sample_graph else [],
            "resolved_disputes": sum(1 for d in sample_graph["disputes"] if d["status"] == "resolved") if sample_graph else 0,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark multi-agent sharing & conflict resolution")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "results" / "alfworld" / "abc18_qwen35_9b_20261202" / "full_memory" / "checkpoint.json",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "results" / "multi_agent_consensus_20261202.json",
    )
    args = parser.parse_args()

    real_entries = _load_real_entries(args.checkpoint)
    scenario_a = run_scenario_a(real_entries, seed=config.SEED)
    scenario_b = run_scenario_b(num_topics=20, seed=config.SEED)
    scenario_c = run_scenario_c(num_topics=20, max_rounds=12, seed=config.SEED + 1)

    print("=== Scenario A: Normal Parallel Exploration & CRDT Convergence ===")
    print(f"No sharing: cov={scenario_a['no_sharing']['mean_task_type_coverage']:.3f}, hit={scenario_a['no_sharing']['mean_cross_task_hit_rate']:.3f}")
    for s, m in scenario_a["strategies"].items():
        print(f"  {s:20s}: cov={m['task_type_coverage']:.3f}, hit={m['cross_task_hit_rate']:.3f}, false_conflicts={m['false_conflicts']}")
    print(f"  CRDT 20-order convergence: {scenario_a['crdt_convergence_trials']}/{scenario_a['crdt_total_trials']} ({scenario_a['crdt_convergence_rate']:.3f})")

    print("\n=== Scenario B: Minority Noise Resistance (3 Honest + 1 Faulty) ===")
    for s, m in scenario_b.items():
        print(f"  {s:20s}: resist={m['poisoning_resistance_rate']:.3f} ({m['correct_resolutions']}/{m['topics']}), conflicts={m['conflict_events']}")

    print("\n=== Scenario C: Majority Wrong (3 Misled p=0.25 + 1 Truth p=0.90) ===")
    for s, m in scenario_c["strategies"].items():
        print(f"  {s:20s}: final={m['final_minority_truth_rate']:.3f}, curve={m['round_curve']}")

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "checkpoint_source": str(args.checkpoint.relative_to(ROOT)),
        "scenario_a_normal_parallel": scenario_a,
        "scenario_b_minority_noise": scenario_b,
        "scenario_c_majority_wrong": scenario_c,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved multi-agent benchmark to {args.out}")


if __name__ == "__main__":
    main()
