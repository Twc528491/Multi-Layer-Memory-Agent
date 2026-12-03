"""Benchmark CosineLSH vs brute-force CosineKNN on 4096-dim clustered and real ALFWorld embeddings."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import List, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from index.knn import CosineKNN
from index.lsh import CosineLSH


@dataclass
class BenchEntry:
    entry_id: int
    embedding: Sequence[float]


def _generate_clustered_vectors(
    n: int,
    dim: int,
    num_clusters: int,
    noise_std: float,
    num_queries: int,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((num_clusters, dim))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)

    scale = noise_std / np.sqrt(dim)
    db_cids = rng.integers(0, num_clusters, size=n)
    db_vecs = centers[db_cids] + scale * rng.standard_normal((n, dim))
    db_vecs /= np.linalg.norm(db_vecs, axis=1, keepdims=True)

    q_cids = rng.integers(0, num_clusters, size=num_queries)
    queries = centers[q_cids] + scale * rng.standard_normal((num_queries, dim))
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    return db_vecs, queries


def _benchmark_pair(
    db_vecs: np.ndarray,
    queries: np.ndarray,
    *,
    k: int,
    num_tables: int,
    hash_bits: int,
    multi_probe: bool,
    seed: int = 0,
) -> dict:
    n, dim = db_vecs.shape
    entries = [BenchEntry(i, db_vecs[i]) for i in range(n)]

    t0 = time.perf_counter()
    knn = CosineKNN()
    for e in entries:
        knn.insert(e)
    knn_build_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    lsh = CosineLSH(
        num_tables=num_tables,
        hash_bits=hash_bits,
        seed=seed,
        multi_probe=multi_probe,
    )
    for e in entries:
        lsh.insert(e)
    lsh_build_s = time.perf_counter() - t0

    # Warmup
    for q in queries[: min(5, len(queries))]:
        knn.knn(q, k)
        lsh.knn(q, k)

    # Reset query counters by timing measured queries freshly via a clean stats window.
    lsh._query_count = 0
    lsh._total_candidates = 0

    knn_times_ms: List[float] = []
    lsh_times_ms: List[float] = []
    recalls: List[float] = []

    for q in queries:
        t0 = time.perf_counter()
        gt_res = knn.knn(q, k)
        knn_times_ms.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        lsh_res = lsh.knn(q, k)
        lsh_times_ms.append((time.perf_counter() - t0) * 1000.0)

        gt_ids = {eid for eid, _ in gt_res}
        approx_ids = {eid for eid, _ in lsh_res}
        denom = max(1, len(gt_ids))
        recalls.append(len(gt_ids & approx_ids) / denom)

    knn_mean = float(np.mean(knn_times_ms))
    lsh_mean = float(np.mean(lsh_times_ms))
    stats = lsh.stats()
    return {
        "n": int(n),
        "dim": int(dim),
        "k": int(k),
        "num_queries": int(len(queries)),
        "num_tables": int(num_tables),
        "hash_bits": int(hash_bits),
        "multi_probe": bool(multi_probe),
        "knn_build_s": round(knn_build_s, 4),
        "lsh_build_s": round(lsh_build_s, 4),
        "knn_mean_ms": round(knn_mean, 4),
        "knn_p95_ms": round(float(np.percentile(knn_times_ms, 95)), 4),
        "lsh_mean_ms": round(lsh_mean, 4),
        "lsh_p95_ms": round(float(np.percentile(lsh_times_ms, 95)), 4),
        "speedup": round(knn_mean / lsh_mean, 2) if lsh_mean > 0 else 0.0,
        "recall_at_k": round(float(np.mean(recalls)), 4),
        "avg_candidates": round(stats["avg_candidates"], 2),
        "avg_candidate_ratio": round(stats["avg_candidate_ratio"], 4),
        "non_empty_buckets": stats["non_empty_buckets"],
        "avg_bucket_size": round(stats["avg_bucket_size"], 2),
    }


def _evaluate_real_checkpoint(checkpoint_path: Path, k_list: Sequence[int] = (3, 6)) -> dict:
    with checkpoint_path.open(encoding="utf-8") as f:
        payload = json.load(f)

    entries_raw = payload.get("memory", {}).get("entries", [])
    valid = [e for e in entries_raw if isinstance(e.get("embedding"), list) and len(e["embedding"]) > 0]
    if len(valid) < 2:
        return {"source": str(checkpoint_path), "num_entries": len(valid), "evaluations": []}

    vecs = np.asarray([e["embedding"] for e in valid], dtype=np.float64)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    vecs = vecs / np.where(norms == 0.0, 1.0, norms)
    sim_mat = vecs @ vecs.T
    mask = ~np.eye(len(valid), dtype=bool)
    off_diag = sim_mat[mask]

    same_type_sims: List[float] = []
    diff_type_sims: List[float] = []
    for i in range(len(valid)):
        for j in range(i + 1, len(valid)):
            if valid[i].get("task_type") == valid[j].get("task_type"):
                same_type_sims.append(float(sim_mat[i, j]))
            else:
                diff_type_sims.append(float(sim_mat[i, j]))

    configs = [
        {"num_tables": 16, "hash_bits": 8, "multi_probe": True},
        {"num_tables": 16, "hash_bits": 10, "multi_probe": True},
        {"num_tables": 24, "hash_bits": 8, "multi_probe": True},
    ]
    evals = []
    for cfg_item in configs:
        for k in k_list:
            k_eff = min(k, len(valid) - 1)
            recalls = []
            cand_ratios = []
            for hold_idx in range(len(valid)):
                knn = CosineKNN()
                lsh = CosineLSH(
                    num_tables=cfg_item["num_tables"],
                    hash_bits=cfg_item["hash_bits"],
                    seed=config.SEED,
                    multi_probe=cfg_item["multi_probe"],
                )
                for j, item in enumerate(valid):
                    if j == hold_idx:
                        continue
                    ent = BenchEntry(int(item["entry_id"]), item["embedding"])
                    knn.insert(ent)
                    lsh.insert(ent)
                q = valid[hold_idx]["embedding"]
                gt = {eid for eid, _ in knn.knn(q, k_eff)}
                approx = {eid for eid, _ in lsh.knn(q, k_eff)}
                recalls.append(len(gt & approx) / max(1, len(gt)))
                cand_ratios.append(lsh.stats()["avg_candidate_ratio"])
            evals.append({
                **cfg_item,
                "k": k_eff,
                "leave_one_out_recall": round(float(np.mean(recalls)), 4),
                "avg_candidate_ratio": round(float(np.mean(cand_ratios)), 4),
            })

    return {
        "source": str(checkpoint_path.relative_to(ROOT)),
        "num_entries": len(valid),
        "dim": int(vecs.shape[1]),
        "cosine_stats": {
            "off_diag_mean": round(float(np.mean(off_diag)), 4),
            "off_diag_min": round(float(np.min(off_diag)), 4),
            "off_diag_max": round(float(np.max(off_diag)), 4),
            "same_task_type_mean": round(float(np.mean(same_type_sims)), 4) if same_type_sims else None,
            "diff_task_type_mean": round(float(np.mean(diff_type_sims)), 4) if diff_type_sims else None,
        },
        "evaluations": evals,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark CosineLSH vs CosineKNN")
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "results" / "lsh_benchmark_20261202.json",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "results" / "alfworld" / "abc18_qwen35_9b_20261202" / "full_memory" / "checkpoint.json",
    )
    args = parser.parse_args()

    dim = config.EMBED_DIM
    k = config.ALFWORLD_RETRIEVE_K
    num_queries = 100
    noise_std = 0.45

    scale_results = []
    for n in (1000, 5000, 10000, 20000):
        db_vecs, queries = _generate_clustered_vectors(
            n=n, dim=dim, num_clusters=50, noise_std=noise_std, num_queries=num_queries, seed=config.SEED
        )
        row = _benchmark_pair(
            db_vecs,
            queries,
            k=k,
            num_tables=config.LSH_NUM_TABLES,
            hash_bits=config.LSH_HASH_BITS,
            multi_probe=config.LSH_MULTI_PROBE,
            seed=config.SEED,
        )
        scale_results.append(row)
        print(
            f"[scale N={n:5d}] KNN={row['knn_mean_ms']:.2f}ms  "
            f"LSH={row['lsh_mean_ms']:.2f}ms  speedup={row['speedup']:.2f}x  "
            f"recall@{k}={row['recall_at_k']:.3f}  cand_ratio={row['avg_candidate_ratio']:.3f}"
        )

    tradeoff_results = []
    db_vecs_10k, queries_10k = _generate_clustered_vectors(
        n=10000, dim=dim, num_clusters=50, noise_std=noise_std, num_queries=num_queries, seed=config.SEED
    )
    for num_tables, hash_bits, multi_probe in (
        (8, 10, True),
        (16, 10, False),
        (16, 10, True),
        (24, 10, True),
        (16, 8, True),
        (16, 12, True),
    ):
        row = _benchmark_pair(
            db_vecs_10k,
            queries_10k,
            k=k,
            num_tables=num_tables,
            hash_bits=hash_bits,
            multi_probe=multi_probe,
            seed=config.SEED,
        )
        tradeoff_results.append(row)
        print(
            f"[tradeoff L={num_tables:2d} b={hash_bits:2d} mp={str(multi_probe):5s}] "
            f"KNN={row['knn_mean_ms']:.2f}ms  LSH={row['lsh_mean_ms']:.2f}ms  "
            f"speedup={row['speedup']:.2f}x  recall@{k}={row['recall_at_k']:.3f}  "
            f"cand_ratio={row['avg_candidate_ratio']:.3f}"
        )

    real_eval = _evaluate_real_checkpoint(args.checkpoint) if args.checkpoint.exists() else None
    if real_eval:
        print(f"[real checkpoint] entries={real_eval['num_entries']} dim={real_eval['dim']} stats={real_eval['cosine_stats']}")
        for ev in real_eval["evaluations"]:
            print(
                f"  L={ev['num_tables']} b={ev['hash_bits']} k={ev['k']}: "
                f"LOO recall={ev['leave_one_out_recall']:.3f}, cand_ratio={ev['avg_candidate_ratio']:.3f}"
            )

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dim": dim,
        "k": k,
        "noise_std": noise_std,
        "num_clusters": 50,
        "default_lsh_config": {
            "num_tables": config.LSH_NUM_TABLES,
            "hash_bits": config.LSH_HASH_BITS,
            "multi_probe": config.LSH_MULTI_PROBE,
        },
        "scale_benchmark": scale_results,
        "tradeoff_benchmark": tradeoff_results,
        "real_embeddings_eval": real_eval,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved LSH benchmark to {args.out}")


if __name__ == "__main__":
    main()
