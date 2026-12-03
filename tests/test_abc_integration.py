"""真实 A/B 组件 + C 闭环的离线回归；仅替换模型和游戏 I/O。"""
from copy import deepcopy
from dataclasses import asdict
import json
from types import SimpleNamespace

import pytest

import config
from agent.agent import MemoryAgent
from envs.base import Task
from experiments.alfworld_full import train_group
from index.cached_embedder import CachedEmbedder
from index.embedder import Embedder
from memory.system import MemorySystem
from tests.fakes import FakeLLM
from tests.test_alfworld import make_env, PICK, PICK2, HEAT, WIN


class CountingEmbedder:
    cache_key = ("offline", "test-embedding", 3, "raw-text-v1")

    def __init__(self):
        self.calls = []

    def embed(self, texts):
        self.calls.append(list(texts))
        return [[1., 0., 0.] for _ in texts]


def cfg(**changes):
    values = {k: v for k, v in vars(config).items() if k.isupper()}
    values.update(changes)
    return SimpleNamespace(**values)


def memory(**changes):
    return MemorySystem(CountingEmbedder(), FakeLLM(["Search all unvisited places before revisiting."]),
                        cfg=cfg(**changes))


def add(mem, tid, outcome=1, task_type="pick|apple"):
    task = Task(tid, f"goal {tid}", task_type, ["apple"])
    mem.begin_task(task)
    mem.retrieve(task)
    return mem.end_task(outcome, "go to countertop 1", reflection="check" if outcome < 0 else None)


def actor(repeats=30):
    return FakeLLM(["Action: " + action for action in WIN] * repeats)


def test_shared_embedding_configuration():
    emb = Embedder(config.EMBED_MODEL, dimensions=config.EMBED_DIM)
    assert emb.cache_key[1:3] == ("Qwen/Qwen3-Embedding-8B", 4096)


def test_query_and_save_embed_task_once():
    m = memory()
    task = Task(PICK, "same raw text", "pick|apple", ["apple"])
    m.begin_task(task)
    m.retrieve(task)
    m.retrieve(task)
    e = m.end_task(1, "done")
    assert m._embedder.backend.calls == [[task.text]]
    assert e.embedding == [1., 0., 0.]


def test_cache_namespaces_deduplicates_batches_and_returns_copies():
    backend = CountingEmbedder()
    cache = CachedEmbedder(backend, capacity=1)
    result = cache.embed(["a", "a", "b"])
    result[0][0] = 9
    assert cache.embed(["b"]) == [[1., 0., 0.]]
    assert backend.calls == [["a", "b"]]
    backend.cache_key = ("offline", "different", 3, "raw-text-v1")
    cache.embed(["b"])
    assert backend.calls == [["a", "b"], ["b"]]


def test_custom_config_reaches_consolidator_and_changes_behavior():
    m = memory(USE_RULES=False, RELEVANCE_INIT=2., RELEVANCE_DECAY=0.25,
               IMPORTANCE_OUTCOME_BIAS=0.7, MEMORY_CAPACITY=1, PRUNE_KEEP_RATIO=1.)
    assert m._consolidator.cfg is m._cfg
    e = add(m, "train/a", task_type="pick|apple")
    assert m._consolidator.importance(e) == pytest.approx(3.4)
    add(m, "train/b", task_type="heat|apple")
    report = m.consolidate(2, "env", None)
    assert report.pruned == 1
    assert len(m.entries()) == 1
    assert m.entries()[0].relevance in (0.5, 0.525)


def test_transitive_merge_preserves_original_ids_and_tasks():
    m = memory()
    for tid in ["train/a", "train/b", "train/c", "train/d"]:
        add(m, tid)
    m.merge(1, [0])
    m.merge(3, [2])
    m.merge(3, [1, 1, 3])
    assert set(m.get(3).source_ids) == {0, 1, 2}
    assert set(m.merged_task_ids(3)) == {"train/a", "train/b", "train/c"}
    seen = []
    m.consolidate(4, "household", lambda rule, sources: seen.extend(s.task_id for s in sources) or True)
    assert set(seen) == {"train/a", "train/b", "train/c", "train/d"}
    # 第二次巩固不能把此前合并的原始任务再次计作新经验。
    assert m.consolidate(4, "household", lambda *_: pytest.fail("already summarized")).new_rules == 0


def test_frozen_graph_and_consolidation_are_read_only():
    m = memory()
    add(m, PICK)
    before = m.export_state()
    m.freeze()
    for operation in [lambda: m.add_relation("a", "b", "found_at"), lambda: m.remove(0),
                      lambda: m.merge(0, []), lambda: m.add_rule("rule", "pick", [0]),
                      lambda: m.decay_relevance(.9), lambda: m.consolidate(1, "env", None)]:
        with pytest.raises(RuntimeError, match="frozen"):
            operation()
    m.retrieve(Task(PICK2, "query", "pick|apple", ["apple"]))
    assert m.export_state() == before
    with m.read_only():
        pass
    assert m.frozen
    m.freeze(False)
    with pytest.raises(ValueError):
        with m.read_only():
            raise ValueError("test")
    assert not m.frozen


def test_snapshot_restores_graph_lineage_indexes_counters_without_api():
    m = memory()
    add(m, "train/a", -1)
    add(m, "train/b")
    add(m, "train/c")
    m.merge(2, [1])
    m.add_relation("apple", "fridge", "found_at")
    m.add_relation("apple", "fridge", "found_at")
    m.add_rule("check all places", "pick|apple", [0, 2])
    m._consolidator.restore_state({"version": 1, "accounted_ids": [0, 1, 2]})
    saved = json.loads(json.dumps(m.export_state()))
    restored = memory()
    restored.restore_state(saved)
    assert restored._embedder.backend.calls == []
    assert restored.export_state() == saved
    assert [e.entry_id for e in restored.search_keyword("app", prefix=True)] == [0, 2]
    task = Task("valid_unseen/a", "new goal", "pick|apple", ["apple"])
    assert restored.retrieve(task).ids == m.retrieve(task).ids
    assert restored.retrieve(task).hints == ["apple 常见于 fridge"]
    assert add(restored, "train/next").entry_id == saved["next_id"]
    assert restored._task_count == saved["task_count"] + 1


def test_snapshot_rejects_different_embedding_model():
    m = memory()
    add(m, PICK)
    saved = m.export_state()
    saved["embedding_identity"][1] = "old-384-model"
    before = m.export_state()
    with pytest.raises(ValueError, match="embedding"):
        m.restore_state(saved)
    assert m.export_state() == before


def test_agent_learns_retrieves_freezes_and_validates_separately():
    env = make_env()
    m = memory()
    a = MemoryAgent(env, actor(), m, consolidate_every=0, validation_env_factory=make_env)
    assert a.solve(env.reset(PICK)).success
    source = m.entries()[0]
    live_game = env._game
    before = m.export_state()
    assert a.validate_rule("check all places", [source, source])
    assert env._game is live_game
    assert m.export_state() == before
    assert len(a.validation_records[0]["tasks"]) == 1
    assert all(tag.startswith("validate_") for tag, _ in a.llm.calls[4:])
    m.freeze()
    assert a.solve(env.reset(PICK2), learn=False).success
    assert m.export_state() == before


@pytest.mark.parametrize("failure", ["invalid_source", "empty", "bad_output", "network"])
def test_validation_errors_propagate_and_restore_freeze(failure):
    m = memory()
    add(m, PICK)
    source = deepcopy(m.entries()[0])
    llm = actor()
    sources = [source]
    if failure == "invalid_source":
        source.task_id = HEAT
    elif failure == "empty":
        sources = []
    elif failure == "bad_output":
        llm = FakeLLM(["Think: unfinished"])
    else:
        def explode(*_, **__):
            raise ConnectionError("offline test")
        llm.chat = explode
    a = MemoryAgent(make_env(), llm, m, validation_env_factory=make_env)
    before = m.export_state()
    with pytest.raises((ValueError, ConnectionError)):
        a.validate_rule("rule", sources)
    assert not m.frozen
    assert m.export_state() == before
    assert a.validation_records == []


def test_candidate_does_not_replace_a_baseline_rule(monkeypatch):
    m = memory()
    add(m, PICK)
    m.add_rule("existing one", "pick|apple", [0])
    m.add_rule("existing two", "pick|apple", [0])
    a = MemoryAgent(make_env(), actor(), m, validation_env_factory=make_env)
    contexts = []
    original = MemoryAgent._solve_alfworld
    def observe(self, task, retrieval, learn, **kwargs):
        contexts.append(([r.content for r in retrieval.rules], kwargs["candidate_rule"]))
        return original(self, task, retrieval, learn, **kwargs)
    monkeypatch.setattr(MemoryAgent, "_solve_alfworld", observe)
    a.validate_rule("candidate", [m.get(0)])
    assert contexts == [(["existing one", "existing two"], None),
                        (["existing one", "existing two"], "candidate")]
    texts = [messages[0]["content"] for _, messages in a.llm.calls]
    assert all("[Candidate rule]" not in text for text in texts[:4])
    assert all("[Candidate rule]\ncandidate" in text for text in texts[4:])


def test_checkpoint_resume_retries_pending_consolidation_not_experience(tmp_path):
    args = SimpleNamespace(consolidate_every=1)
    created = []
    def builder(*_):
        a = MemoryAgent(make_env(), actor(), memory(SUMMARIZE_MIN_NEW=1),
                        consolidate_every=0, validation_env_factory=make_env)
        created.append(a)
        return a
    def failing_builder(*args):
        a = builder(*args)
        def fail(*_):
            raise ConnectionError("validation unavailable")
        a.validate_rule = fail
        return a
    with pytest.raises(ConnectionError):
        train_group(args, "full_memory", tmp_path, [PICK], failing_builder)
    saved = json.loads((tmp_path / "checkpoint.json").read_text())
    assert saved["done"] == [PICK]
    assert saved["pending_consolidation"]
    assert saved["memory"]["consolidator"]["pending_validation"]
    result = train_group(args, "full_memory", tmp_path, [PICK], builder)
    assert not result["pending_consolidation"]
    assert len(result["records"]) == 1
    assert result["reports"][0]["new_rules"] == 1
    assert all(tag.startswith("validate_") for tag, _ in created[-1].llm.calls)
    result2 = train_group(args, "full_memory", tmp_path, [PICK], builder)
    assert created[-1].llm.calls == []
    assert result2 == result


def test_frozen_task_entry_points_do_not_change_memory():
    m = memory()
    add(m, PICK)
    before = m.export_state()
    m.freeze()
    m.begin_task(Task(PICK2, "query", "pick|apple", ["apple"]))
    m.push({"step": 1})
    assert m.end_task(1, "should not be saved") is None
    assert m.export_state() == before


def test_single_task_evaluator_is_read_only():
    m = memory()
    add(m, PICK)
    a = MemoryAgent(make_env(), actor(), m, validation_env_factory=make_env)
    before = m.export_state()
    assert a.evaluate_rule(PICK, None)
    assert a.evaluate_rule(PICK, "search systematically")
    assert m.export_state() == before
    with pytest.raises(ValueError, match="training"):
        a.evaluate_rule(HEAT, None)


def test_frozen_worker_loads_snapshot_once_and_does_not_learn(tmp_path, monkeypatch):
    import experiments.alfworld_full as runner
    m = memory()
    add(m, PICK)
    runner.atomic_json(tmp_path / "checkpoint.json", {"memory": m.export_state(),
                                                      "pending_consolidation": False})
    built = []
    def builder(*_):
        a = MemoryAgent(make_env(), actor(), memory(), consolidate_every=0)
        built.append(a)
        return a
    monkeypatch.setattr(runner, "make_agent", builder)
    monkeypatch.setattr(runner, "_WORKERS", {})
    for tid in [PICK, PICK2]:
        result = runner.evaluate_one(SimpleNamespace(), "full_memory", tmp_path, tid)
        assert result["success"]
    assert len(built) == 1
    assert built[0].memory.frozen
    assert built[0].memory.export_state() == m.export_state()


def test_episodic_coarse_fallback_ranking_and_orphan_rule_retrieval():
    class VectorEmbedder:
        cache_key = ("offline", "vector-test", 3, "raw-text-v1")

        def embed(self, texts):
            out = []
            for text in texts:
                if "soapbar" in text:
                    out.append([1.0, 0.0, 0.0])
                elif "plate" in text:
                    out.append([0.6, 0.8, 0.0])
                else:
                    out.append([0.9, 0.1, 0.0])
            return out

    m = MemorySystem(VectorEmbedder(), FakeLLM(["Always clean in sinkbasin first."]), cfg=cfg())
    # 细类 clean|dishsponge 已有失败经验，但同大类 clean|plate 有成功经验；另有高文本相似的异类 pick|soapbar。
    for tid, ttype, outcome, text in [
        ("train/a", "clean|dishsponge", -1.0, "clean dishsponge"),
        ("train/b", "clean|plate", 1.0, "clean plate"),
        ("train/c", "pick|soapbar", 1.0, "pick soapbar"),
    ]:
        task = Task(tid, text, ttype, ["soapbar" if "soapbar" in text else "plate"])
        m.begin_task(task)
        m.retrieve(task)
        m.end_task(outcome, "go to sinkbasin 1", reflection="use sink" if outcome < 0 else None)

    query = Task("valid_unseen/q", "clean dishsponge and put it in cabinet", "clean|dishsponge", ["dishsponge"])
    ret = m.retrieve(query, k=2)
    # 细类优先，其次同大类 clean|plate，不会被异类 pick|soapbar 挤出前 2 名。
    assert [e.task_type for e in ret.experiences] == ["clean|dishsponge", "clean|plate"]

    # 规则挂在粗类 "clean" 上，即使来源经验全部被删，新任务仍能通过 about 边检索到该规则。
    m.add_rule("Wash the item in sinkbasin first.", "clean", [0, 1])
    m.remove(0)
    m.remove(1)
    ret2 = m.retrieve(Task("valid_unseen/q2", "clean mug", "clean|mug", ["mug"]), k=2)
    assert [r.content for r in ret2.rules] == ["Wash the item in sinkbasin first."]


def test_agent_filters_cross_type_trajectories_and_marks_used_only():
    m = memory()
    # 存入两条经验：一条不同大类 pick|apple（成功），一条同大类 heat|apple（失败无反思，不会被 shown 选中）。
    add(m, PICK, outcome=1.0, task_type="pick|apple")
    heat_fail = Task("train/heat_fail", "goal heat fail", "heat|apple", ["apple"])
    m.begin_task(heat_fail)
    m.retrieve(heat_fail)
    m.end_task(-1.0, "go to stoveburner 1", reflection=None)

    acc0_before, rel0_before = m.get(0).access_count, m.get(0).relevance
    acc1_before, rel1_before = m.get(1).access_count, m.get(1).relevance

    env = make_env()
    llm = actor()
    a = MemoryAgent(env, llm, m, consolidate_every=0, use_reflection=False)
    res = a.solve(env.reset(HEAT), learn=True)
    # 执行期间提示词不应出现异类成功轨迹 "Actions that worked:"
    first_prompt = llm.calls[0][1][1]["content"]
    assert "Actions that worked:" not in first_prompt
    # 未展示进提示词的经验（entry 0 和 entry 1）不应因本局成功而被结算 access_count 或 relevance 加分。
    assert res.retrieved_ids == []
    assert m.get(0).access_count == acc0_before
    assert m.get(0).relevance == pytest.approx(rel0_before)
    assert m.get(1).access_count == acc1_before
    assert m.get(1).relevance == pytest.approx(rel1_before)


def test_cross_type_rule_not_leaked_via_derived_from():
    m = memory()
    add(m, "train/clean_plate", outcome=1.0, task_type="clean|plate")
    m.add_rule("Wash in sinkbasin first.", "clean", [0])
    ret = m.retrieve(Task("valid_unseen/p2", "put two soapbar in garbagecan.", "pick_two|soapbar", ["soapbar"]))
    assert [e.entry_id for e in ret.experiences] == [0]
    assert ret.rules == []


def test_high_quality_demo_preferred_over_noisy_slow_success():
    m = memory()
    # 1) 同一细类 pick_two|soapbar 存一条 49 步噪声成功（outcome=0.51），另一细类 pick_two|keychain 存一条 12 步干净成功（outcome=0.88）
    t_noisy = Task("train/pt_soap", "put two soapbar in cabinet.", "pick_two|soapbar", ["soapbar"])
    m.begin_task(t_noisy)
    m.retrieve(t_noisy)
    m.end_task(0.51, "wandering noise")

    t_clean = Task("train/pt_key", "put two keychain in dresser.", "pick_two|keychain", ["keychain"])
    m.begin_task(t_clean)
    m.retrieve(t_clean)
    m.end_task(0.88, "clean trajectory")

    env = make_env()
    base_task = env.reset(PICK)
    query = Task("valid_unseen/pt_q", "put two soapbar in garbagecan.", "pick_two|soapbar", ["soapbar"],
                 meta=base_task.meta)
    llm = actor()
    a = MemoryAgent(env, llm, m, consolidate_every=0)
    m.freeze(True)
    a.solve(query, learn=False)
    prompt_text = llm.calls[0][1][1]["content"]
    assert "clean trajectory" in prompt_text
    assert "wandering noise" not in prompt_text

    # 2) 若大类下只有一条慢速成功轨迹（outcome=0.56），仍应兜底展示这 1 条
    m2 = memory()
    t_slow = Task("train/cool_slow", "cool cup in fridge.", "cool|cup", ["cup"])
    m2.begin_task(t_slow)
    m2.retrieve(t_slow)
    m2.end_task(0.56, "slow fallback trajectory")
    llm2 = actor()
    a2 = MemoryAgent(env, llm2, m2, consolidate_every=0)
    m2.freeze(True)
    a2.solve(Task("valid_unseen/cool_q", "cool mug in fridge.", "cool|mug", ["mug"], meta=base_task.meta),
             learn=False)
    assert "slow fallback trajectory" in llm2.calls[0][1][1]["content"]
