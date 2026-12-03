"""Unit and integration tests for CosineLSH and USE_LSH wiring in MemorySystem."""
from dataclasses import dataclass
from types import SimpleNamespace
from typing import List

import numpy as np
import pytest

import config
from envs.base import Task
from index.knn import CosineKNN
from index.lsh import CosineLSH
from memory.system import MemorySystem
from tests.fakes import FakeLLM


@dataclass
class DummyEntry:
    entry_id: int
    embedding: List[float]


class KeywordEmbedder:
    """Deterministic multi-dimensional embedder keyed on task keywords for MemorySystem tests."""

    cache_key = ("offline", "keyword-lsh-test", 16, "v1")

    def __init__(self, dim: int = 16):
        self.dim = dim

    def embed(self, texts):
        out = []
        for text in texts:
            vec = np.zeros(self.dim, dtype=np.float64)
            t = text.lower()
            if "apple" in t:
                vec[0] = 1.0
                vec[1] = 0.2
            elif "mug" in t:
                vec[4] = 1.0
                vec[5] = 0.2
            elif "bowl" in t:
                vec[8] = 1.0
                vec[9] = 0.2
            else:
                vec[12] = 1.0
            # Deterministic small variation based on length so multiple tasks stay in same cluster
            vec[-1] = 0.01 * ((len(t) % 7) + 1)
            out.append(vec.tolist())
        return out


def make_cfg(**changes):
    values = {k: v for k, v in vars(config).items() if k.isupper()}
    values.update(changes)
    return SimpleNamespace(**values)


def test_constructor_validation():
    with pytest.raises(TypeError):
        CosineLSH(num_tables=True)
    with pytest.raises(TypeError):
        CosineLSH(hash_bits=False)
    with pytest.raises(ValueError):
        CosineLSH(num_tables=0)
    with pytest.raises(ValueError):
        CosineLSH(hash_bits=0)
    with pytest.raises(ValueError):
        CosineLSH(hash_bits=63)
    with pytest.raises(TypeError):
        CosineLSH(max_probes_per_table=True)
    with pytest.raises(ValueError):
        CosineLSH(max_probes_per_table=-1)


def test_knn_contract_validation_and_empty_index():
    lsh = CosineLSH(num_tables=8, hash_bits=6, seed=0)
    assert len(lsh) == 0

    with pytest.raises(TypeError):
        lsh.knn([1.0, 0.0], k=True)
    with pytest.raises(TypeError):
        lsh.knn([1.0, 0.0], k=1.5)
    with pytest.raises(ValueError):
        lsh.knn([1.0, 0.0], k=-1)

    # Query vector validation runs even when k == 0 or index is empty.
    with pytest.raises(ValueError):
        lsh.knn([], k=0)
    with pytest.raises(ValueError):
        lsh.knn([0.0, 0.0], k=0)
    with pytest.raises(ValueError):
        lsh.knn([1.0, float("nan")], k=2)
    with pytest.raises(ValueError):
        lsh.knn([[1.0, 0.0]], k=1)

    assert lsh.knn([1.0, 0.0], k=0) == []
    assert lsh.knn([1.0, 0.0], k=5) == []


def test_insert_validation_upsert_and_dimension_checks():
    lsh = CosineLSH(num_tables=8, hash_bits=6, seed=1)

    with pytest.raises(TypeError):
        lsh.insert(DummyEntry(True, [1.0, 0.0, 0.0]))
    with pytest.raises(TypeError):
        lsh.insert(DummyEntry("1", [1.0, 0.0, 0.0]))
    with pytest.raises(ValueError):
        lsh.insert(DummyEntry(1, [0.0, 0.0, 0.0]))

    lsh.insert(DummyEntry(1, [1.0, 0.0, 0.0]))
    lsh.insert(DummyEntry(2, [0.0, 1.0, 0.0]))
    assert len(lsh) == 2

    # Invalid upsert must not corrupt existing entry or index dimension.
    with pytest.raises(ValueError):
        lsh.insert(DummyEntry(1, [1.0, 0.0]))
    with pytest.raises(ValueError):
        lsh.insert(DummyEntry(1, [float("inf"), 0.0, 0.0]))
    assert len(lsh) == 2
    assert lsh.knn([1.0, 0.0, 0.0], k=1) == [(1, pytest.approx(1.0))]

    # Valid upsert moves entry cleanly to its new direction.
    lsh.insert(DummyEntry(1, [0.0, 0.0, 1.0]))
    assert len(lsh) == 2
    assert lsh.knn([0.0, 0.0, 1.0], k=1) == [(1, pytest.approx(1.0))]
    old_hits = lsh.knn([1.0, 0.0, 0.0], k=5)
    assert all(eid != 1 or score < 0.01 for eid, score in old_hits)


def test_remove_swap_with_last_and_noop_missing():
    lsh = CosineLSH(num_tables=12, hash_bits=6, seed=2)
    for eid, vec in [
        (10, [1.0, 0.0, 0.0, 0.0]),
        (20, [0.0, 1.0, 0.0, 0.0]),
        (30, [0.0, 0.0, 1.0, 0.0]),
    ]:
        lsh.insert(DummyEntry(eid, vec))

    lsh.remove(999)  # missing entry_id -> no-op
    assert len(lsh) == 3

    lsh.remove(10)  # triggers swap-with-last (row 0 <- row 2, entry 30)
    assert len(lsh) == 2
    assert lsh.knn([0.0, 0.0, 1.0, 0.0], k=1) == [(30, pytest.approx(1.0))]
    assert lsh.knn([0.0, 1.0, 0.0, 0.0], k=1) == [(20, pytest.approx(1.0))]

    lsh.remove(20)
    lsh.remove(30)
    assert len(lsh) == 0
    assert lsh.knn([1.0, 0.0, 0.0, 0.0], k=3) == []


def test_tie_breaking_by_ascending_entry_id():
    lsh = CosineLSH(num_tables=8, hash_bits=4, seed=3)
    for eid in [30, 10, 20]:
        lsh.insert(DummyEntry(eid, [1.0, 0.0, 0.0]))
    res = lsh.knn([1.0, 0.0, 0.0], k=3)
    assert [eid for eid, _ in res] == [10, 20, 30]


def test_multi_probe_rescues_boundary_neighbor():
    # Find a deterministic 1-bit flip case where exact LSH misses but multi-probe finds the neighbor.
    rng = np.random.default_rng(7)
    base = rng.standard_normal(64)
    base /= np.linalg.norm(base)

    lsh_no_mp = CosineLSH(num_tables=1, hash_bits=8, seed=42, multi_probe=False)
    lsh_mp = CosineLSH(num_tables=1, hash_bits=8, seed=42, multi_probe=True, max_probes_per_table=8)
    lsh_no_mp.insert(DummyEntry(1, base))
    lsh_mp.insert(DummyEntry(1, base))

    rescued = False
    for step in np.linspace(0.05, 0.6, 30):
        noise = rng.standard_normal(64)
        noise -= noise.dot(base) * base
        noise /= np.linalg.norm(noise)
        q = base + step * noise
        no_mp_hits = lsh_no_mp.knn(q, k=1)
        mp_hits = lsh_mp.knn(q, k=1)
        if not no_mp_hits and mp_hits and mp_hits[0][0] == 1:
            rescued = True
            break

    assert rescued, "Expected multi-probe LSH to rescue a 1-bit boundary neighbor missed by exact LSH"


def test_high_dim_clustered_recall_and_candidate_pruning():
    rng = np.random.default_rng(123)
    dim = 512
    num_clusters = 20
    per_cluster = 30
    k = 5

    centers = rng.standard_normal((num_clusters, dim))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)

    knn = CosineKNN()
    lsh = CosineLSH(num_tables=16, hash_bits=10, seed=0, multi_probe=True)

    eid = 0
    noise_scale = 0.35 / np.sqrt(dim)
    for c in range(num_clusters):
        for _ in range(per_cluster):
            vec = centers[c] + noise_scale * rng.standard_normal(dim)
            entry = DummyEntry(eid, vec)
            knn.insert(entry)
            lsh.insert(entry)
            eid += 1

    recalls = []
    for c in range(num_clusters):
        q = centers[c] + noise_scale * rng.standard_normal(dim)
        gt = {idx for idx, _ in knn.knn(q, k)}
        approx = {idx for idx, _ in lsh.knn(q, k)}
        recalls.append(len(gt & approx) / k)

    mean_recall = sum(recalls) / len(recalls)
    stats = lsh.stats()
    assert mean_recall >= 0.90
    assert stats["avg_candidate_ratio"] < 0.30
    assert stats["num_entries"] == num_clusters * per_cluster
    assert stats["dim"] == dim
    assert stats["query_count"] == num_clusters


def test_memory_system_use_lsh_switch_and_restore():
    default_mem = MemorySystem(KeywordEmbedder(), FakeLLM(["tip"]), cfg=make_cfg())
    assert isinstance(default_mem._knn, CosineKNN)

    lsh_cfg = make_cfg(USE_LSH=True, LSH_NUM_TABLES=16, LSH_HASH_BITS=8, LSH_MULTI_PROBE=True)
    mem = MemorySystem(KeywordEmbedder(), FakeLLM(["Always check cabinet for apple."]), cfg=lsh_cfg)
    assert isinstance(mem._knn, CosineLSH)

    for i, item in enumerate(["apple", "mug", "bowl"]):
        t = Task(f"t_{i}", f"put {item} on table {i}", f"pick|{item}", [item])
        mem.begin_task(t)
        mem.retrieve(t)
        mem.end_task(1, f"done {item}")

    query = Task("q_apple", "find apple in kitchen", "pick|apple", ["apple"])
    mem.begin_task(query)
    res = mem.retrieve(query)
    assert res.experiences
    assert "apple" in res.experiences[0].task_text
    mem.end_task(1, "found apple")

    # Merge / remove / restore_state roundtrip preserves CosineLSH
    snap = mem.export_state()
    mem2 = MemorySystem(KeywordEmbedder(), FakeLLM(["Always check cabinet for apple."]), cfg=lsh_cfg)
    mem2.restore_state(snap)
    assert isinstance(mem2._knn, CosineLSH)
    assert len(mem2._knn) == len(mem._knn)

    mem2.begin_task(query)
    res2 = mem2.retrieve(query)
    assert res2.experiences
    assert "apple" in res2.experiences[0].task_text


def test_alfworld_ablate_full_lsh_arm():
    from experiments.alfworld_ablate import ABLATION_OVERRIDES, CONFIGS

    assert "full_lsh" in CONFIGS
    assert ABLATION_OVERRIDES["full_lsh"] == {"USE_LSH": True}

