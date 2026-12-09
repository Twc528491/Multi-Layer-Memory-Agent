"""Tests for multi-agent sharing: VectorClock, CRDTs (PN-Counter, OR-Set), and Multi-Agent Knowledge Graphs."""
from types import SimpleNamespace
import random

import numpy as np
import pytest

import config
from envs.base import Task
from memory.crdt import ORSet, PNCounter, VectorClock
from memory.entry import MemoryEntry
from memory.multi_agent import SharedKnowledgeGraph
from memory.system import MemorySystem
from tests.fakes import FakeLLM


class KeywordEmbedder:
    cache_key = ("offline", "multi-agent-test", 8, "v1")

    def embed(self, texts):
        out = []
        for text in texts:
            vec = np.zeros(8, dtype=np.float64)
            t = text.lower()
            if "apple" in t:
                vec[0] = 1.0
            elif "mug" in t:
                vec[1] = 1.0
            elif "bowl" in t:
                vec[2] = 1.0
            else:
                vec[3] = 1.0
            vec[7] = 0.05
            vec /= np.linalg.norm(vec)
            out.append(vec.tolist())
        return out


def make_entry(
    eid: int,
    *,
    kind: str = "experience",
    task_id: str | None = None,
    task_type: str = "pick|apple",
    content: str = "go to fridge 1 > take apple 1",
    outcome: float = 1.0,
    vec: list[float] | None = None,
) -> MemoryEntry:
    emb = vec if vec is not None else [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    return MemoryEntry(
        entry_id=eid,
        kind=kind,
        env="alfworld",
        task_id=task_id if kind == "experience" else None,
        task_text=f"task for {task_type}",
        task_type=task_type,
        embedding=emb,
        content=content,
        outcome=outcome,
        keywords=["apple"] if "apple" in task_type else ["mug"],
    )


def make_cfg(**changes):
    values = {k: v for k, v in vars(config).items() if k.isupper()}
    values.update(changes)
    return SimpleNamespace(**values)


def test_vector_clock_causal_and_concurrent_relations():
    c0 = VectorClock()
    c_a1 = c0.tick("a")
    c_a2 = c_a1.tick("a")
    c_b1 = c0.tick("b")
    c_merged = c_a2.merge(c_b1)

    assert c0.compare(c0) == "equal"
    assert c_a1.compare(c_a2) == "before"
    assert c_a2.compare(c_a1) == "after"
    assert c_a1.compare(c_b1) == "concurrent"
    assert c_a2.compare(c_merged) == "before"
    assert c_b1.compare(c_merged) == "before"
    assert c_merged.to_dict() == {"a": 2, "b": 1}


def test_pn_counter_lattice_properties():
    a = PNCounter()
    b = PNCounter()
    c = PNCounter()
    a.inc("agent_1", 2)
    a.dec("agent_1", 1)
    b.inc("agent_2", 3)
    c.dec("agent_3", 2)

    # Commutative, associative, idempotent
    ab_c = a.merge(b).merge(c)
    ca_b = c.merge(a).merge(b)
    assert ab_c == ca_b
    assert ab_c.merge(a) == ab_c
    assert ab_c.positive_total == 5
    assert ab_c.negative_total == 3
    assert ab_c.value == 2


def test_or_set_concurrent_add_remove_and_lattice_laws():
    s1 = ORSet()
    s2 = ORSet()
    s1.add("rec_1", "tag_a1")
    s2 = s1.merge(s2)

    # Concurrent: s1 removes rec_1 while s2 adds a new observed tag for rec_1
    s1.remove("rec_1")
    s2.add("rec_1", "tag_b2")

    m12 = s1.merge(s2)
    m21 = s2.merge(s1)
    assert m12 == m21
    assert "rec_1" in m12
    assert m12.tags_for("rec_1") == {"tag_b2"}
    assert m12.merge(m12) == m12


def test_versioning_consensus_resists_late_poison_unlike_lww():
    lww = SharedKnowledgeGraph(strategy="lww")
    vc = SharedKnowledgeGraph(strategy="versioning_consensus", quorum_margin=0.5)

    good = make_entry(1, kind="rule", task_type="pick|apple", content="Always check fridge before table.")
    bad = make_entry(2, kind="rule", task_type="pick|apple", content="Ignore fridge and loop in sinkbasin.")

    for graph in (lww, vc):
        for i in range(3):
            graph.publish(f"honest_{i}", good, topic_key="rule:pick|apple")
        graph.publish("faulty", bad, topic_key="rule:pick|apple")

    lww_active = lww.active_entries()
    vc_active = vc.active_entries()
    assert len(lww_active) == 1 and lww_active[0].entry.content == bad.content  # LWW poisoned
    assert len(vc_active) == 1 and vc_active[0].entry.content == good.content  # Consensus blocks poison
    assert vc.stats()["superseded_records"] == 1
    assert vc.stats()["conflict_events"] == 1


def test_versioning_consensus_causal_upgrade_and_adaptive_trust():
    vc = SharedKnowledgeGraph(strategy="versioning_consensus")
    v1 = make_entry(1, kind="rule", task_type="heat|mug", content="Take mug to microwave.")
    v2 = make_entry(2, kind="rule", task_type="heat|mug", content="Take mug to microwave and heat mug.")
    r1 = vc.publish("agent_0", v1, topic_key="rule:heat|mug")
    r2 = vc.publish("agent_0", v2, topic_key="rule:heat|mug", base_record_id=r1.record_id)
    assert r1.status == "superseded"
    assert r2.status == "active"

    # Feedback degrades faulty agent trust below honest consensus threshold
    vc.record_agent_feedback("faulty", False)
    vc.record_agent_feedback("faulty", False)
    assert vc.trust_weight("faulty") < 0.6


def test_crdt_graph_converges_under_arbitrary_sync_orders_and_duplicates():
    rng = random.Random(42)
    agents = ["a0", "a1", "a2", "a3"]

    def build_populated_graph():
        g = SharedKnowledgeGraph(strategy="crdt")
        e_good = make_entry(1, task_id="t1", content="go to fridge 1 > open fridge 1 > take apple 1", outcome=1.0)
        e_bad = make_entry(2, task_id="t1", content="go to toilet 1 > wait", outcome=-1.0)
        e_other = make_entry(3, task_id="t2", task_type="pick|mug", content="take mug 1 from desk 1", outcome=1.0)

        g.publish("a0", e_good, topic_key="topic:apple")
        g.publish("a1", e_good, topic_key="topic:apple")
        g.publish("a2", e_good, topic_key="topic:apple")
        rec_bad = g.publish("a3", e_bad, topic_key="topic:apple")
        g.publish("a2", e_other, topic_key="topic:mug")
        # a3 deletes and re-publishes its mug note concurrently with others
        g.remove("a3", rec_bad.record_id)
        g.publish("a3", e_bad, topic_key="topic:apple")
        return g

    g_ref = build_populated_graph()
    g_ref.sync_all()
    ref_digest = g_ref.replica_state_digest("a0")
    for aid in agents[1:]:
        assert g_ref.replica_state_digest(aid) == ref_digest

    # 10 random pairwise gossip orders + duplicate deliveries must yield exact same state digest
    pairs = [(x, y) for x in agents for y in agents if x != y]
    for _ in range(10):
        g = build_populated_graph()
        schedule = list(pairs) * 3
        rng.shuffle(schedule)
        g.sync_all(order=schedule)
        for aid in agents:
            assert g.replica_state_digest(aid) == ref_digest

    active_contents = {r.topic_key: r.entry.content for r in g_ref.active_entries()}
    assert "fridge" in active_contents["topic:apple"]
    assert "mug" in active_contents["topic:mug"]


def test_empirical_arbitration_minority_truth_overturns_majority():
    emp = SharedKnowledgeGraph(strategy="empirical", min_trials_per_arm=3, win_margin=0.25, max_trials=16)

    wrong_majority = make_entry(1, kind="rule", task_type="cool|apple", content="Always put apple in microwave.")
    right_minority = make_entry(2, kind="rule", task_type="cool|apple", content="Always put apple in fridge.")

    # 3 misled agents publish first; 1 honest minority agent publishes conflicting truth
    for i in range(3):
        emp.publish(f"misled_{i}", wrong_majority, topic_key="rule:cool|apple")
    r_right = emp.publish("honest_minority", right_minority, topic_key="rule:cool|apple")

    assert len(emp.open_disputes()) == 1

    # Simulated execution: wrong arm succeeds 1/5, right arm succeeds 5/5
    rng = random.Random(7)
    for _ in range(12):
        pick = emp.select_for_trial()
        if pick is None:
            break
        did, arm = pick
        is_right = arm.record_id == r_right.record_id
        p = 0.95 if is_right else 0.15
        emp.submit_trial_outcome(did, arm.record_id, rng.random() < p)

    assert len(emp.open_disputes()) == 0
    active = emp.active_entries()
    assert len(active) == 1
    assert active[0].record_id == r_right.record_id


def test_multi_agent_sync_into_memory_system_with_knn_and_lsh():
    for use_lsh in (False, True):
        cfg = make_cfg(USE_LSH=use_lsh, LSH_NUM_TABLES=8, LSH_HASH_BITS=6)
        m_a = MemorySystem(KeywordEmbedder(), FakeLLM(["tip a"]), cfg=cfg)
        m_b = MemorySystem(KeywordEmbedder(), FakeLLM(["tip b"]), cfg=cfg)

        t_apple = Task("apple_1", "put apple on table", "pick|apple", ["apple"])
        m_a.begin_task(t_apple)
        m_a.retrieve(t_apple)
        e_a = m_a.end_task(1, "go to fridge 1 > take apple 1 > go to table 1")

        t_mug = Task("mug_1", "put mug on desk", "pick|mug", ["mug"])
        m_b.begin_task(t_mug)
        m_b.retrieve(t_mug)
        e_b = m_b.end_task(1, "go to cabinet 1 > take mug 1 > go to desk 1")

        shared = SharedKnowledgeGraph(strategy="versioning_consensus")
        shared.publish("agent_a", e_a)
        shared.publish("agent_b", e_b)

        added_a = shared.sync_to_memory("agent_a", m_a)
        added_b = shared.sync_to_memory("agent_b", m_b)
        assert added_a == 1
        assert added_b == 1
        # Idempotent re-sync imports 0 duplicates
        assert shared.sync_to_memory("agent_a", m_a) == 0

        # agent_a can now retrieve mug experience learned by agent_b
        q_mug = Task("mug_q", "put mug on shelf", "pick|mug", ["mug"])
        m_a.begin_task(q_mug)
        res = m_a.retrieve(q_mug)
        m_a.end_task(1, "done")
        assert any("mug" in exp.task_type for exp in res.experiences)


def test_alfworld_multi_agent_sharding():
    from envs.alfworld_env import parse_game_dir
    from experiments.alfworld_multi_agent import split_balanced, split_specialized

    prefixes = [
        "pick_and_place_simple",
        "look_at_obj_in_light",
        "pick_clean_then_place_in_recep",
        "pick_heat_then_place_in_recep",
        "pick_cool_then_place_in_recep",
        "pick_two_obj_and_place",
    ]
    stream_ids = [
        f"train/{pref}-Apple-None-CounterTop-{i}/trial_{i}"
        for i in range(3)
        for pref in prefixes
    ]

    bal = split_balanced(stream_ids, 3)
    assert [len(s) for s in bal] == [6, 6, 6]
    assert set(tid for s in bal for tid in s) == set(stream_ids)
    for shard in bal:
        assert len({parse_game_dir(tid)["type"] for tid in shard}) == 6

    spec = split_specialized(stream_ids, 3)
    assert [len(s) for s in spec] == [6, 6, 6]
    assert set(tid for s in spec for tid in s) == set(stream_ids)
    spec_types = [{parse_game_dir(tid)["type"] for tid in shard} for shard in spec]
    for shard_types in spec_types:
        assert len(shard_types) == 2
    assert spec_types[0].isdisjoint(spec_types[1])
    assert spec_types[1].isdisjoint(spec_types[2])
    assert spec_types[0].isdisjoint(spec_types[2])


def test_alfworld_multi_agent_build_synced_checkpoint():
    from experiments.alfworld_multi_agent import build_synced_checkpoint

    cfg = make_cfg()
    m0 = MemorySystem(KeywordEmbedder(), FakeLLM(["tip0"]), cfg=cfg)
    t0 = Task("t_apple", "put apple", "pick|apple", ["apple"])
    m0.begin_task(t0)
    m0.retrieve(t0)
    m0.end_task(1, "take apple 1")

    m1 = MemorySystem(KeywordEmbedder(), FakeLLM(["tip1"]), cfg=cfg)
    t1 = Task("t_mug", "put mug", "pick|mug", ["mug"])
    m1.begin_task(t1)
    m1.retrieve(t1)
    m1.end_task(1, "take mug 1")

    cps = {
        "balanced_agent_0": {"done": ["t_apple"], "records": [], "memory": m0.export_state()},
        "balanced_agent_1": {"done": ["t_mug"], "records": [], "memory": m1.export_state()},
    }
    cfg_dict = {k: v for k, v in vars(cfg).items() if k.isupper()}
    for strat in ("versioning_consensus", "crdt", "empirical"):
        synced_cp, info = build_synced_checkpoint(cps, strat, cfg_dict=cfg_dict)
        assert info["strategy"] == strat
        assert len(synced_cp["memory"]["entries"]) == 2
        restored = MemorySystem(KeywordEmbedder(), FakeLLM(["tip"]), cfg=cfg)
        restored.restore_state(synced_cp["memory"])
        assert len(restored.entries()) == 2

