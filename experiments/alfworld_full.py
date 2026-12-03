"""A+B+C 集成入口：顺序经验流、规则验证、完整快照、交替并行测试。

python -m experiments.alfworld_full --stream 12 --test 12 --workers 4 --consolidate-every 6
python -m experiments.alfworld_full --resume results/alfworld/full_smoke --workers 4
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import config
from agent.agent import MemoryAgent
from agent.baselines import NullMemory
from agent.list_memory import ListMemory
from envs.alfworld_env import ALFWorldEnv, stratified_sample
from experiments.alfworld_compare import _exit_with_parent, _shown_pool, episode_record, summarize
from index.embedder import Embedder
from llm.client import LLMClient
from memory.entry import MemoryEntry
from memory.system import MemorySystem

CONFIGS = ["no_demo", "own_memory", "full_memory"]
_WORKERS = {}


def atomic_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def source_hashes():
    files = [Path("config.py")]
    for folder in ["agent", "memory", "index", "llm", "envs", "experiments"]:
        files.extend(Path(folder).glob("*.py"))
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}


def cfg_values():
    return {name: value for name, value in vars(config).items()
            if name.isupper() and isinstance(value, (str, int, float, bool, dict))}


def apply_cfg(values):
    for key, value in values.items():
        setattr(config, key, value)


def make_agent(args, name, cdir):
    apply_cfg(args.settings)
    llm = LLMClient(args.model, args.provider, log_path=cdir / f"llm_calls_{os.getpid()}.jsonl")
    if name == "full_memory":
        summary = LLMClient(args.summarizer_model, args.summarizer_provider,
                            log_path=cdir / f"summary_calls_{os.getpid()}.jsonl")
        memory = MemorySystem(Embedder(config.EMBED_MODEL, dimensions=config.EMBED_DIM), summary,
                              cfg=SimpleNamespace(**args.settings))
    else:
        memory = ListMemory("alfworld") if name == "own_memory" else NullMemory()
    return MemoryAgent(ALFWorldEnv(), llm, memory, consolidate_every=0,
                       working_memory=args.working_memory,
                       use_reflection=config.USE_REFLECTION)


def memory_state(memory):
    if isinstance(memory, MemorySystem):
        return memory.export_state()
    return {"entries": [asdict(e) for e in _shown_pool(memory)]}


def restore_memory(memory, state):
    if isinstance(memory, MemorySystem):
        memory.restore_state(state)
    elif isinstance(memory, ListMemory):
        memory.entries = [MemoryEntry(**e) for e in state["entries"]]


def record_result(agent, task_id, result):
    pool = {e.entry_id: e for e in _shown_pool(agent.memory)}
    return episode_record(task_id, result, [pool[i] for i in result.retrieved_ids if i in pool])


def train_group(args, name, cdir, stream_ids, builder=make_agent):
    """每局先保存，再执行巩固；巩固出错时保留 pending，恢复时先补巩固。"""
    cdir.mkdir(parents=True, exist_ok=True)
    path = cdir / "checkpoint.json"
    agent = builder(args, name, cdir)
    state = {"version": 1, "done": [], "records": [], "reports": [],
             "validation": [], "pending_consolidation": False}
    try:
        if path.exists():
            state = json.loads(path.read_text())
            if state["done"] != stream_ids[:len(state["done"])]:
                raise ValueError("checkpoint does not match the ordered experience stream")
            restore_memory(agent.memory, state["memory"])
        agent.tasks_learned = len(state["done"])
        agent.validation_records = state["validation"]

        def save():
            state["memory"] = memory_state(agent.memory)
            state["validation"] = agent.validation_records
            atomic_json(path, state)

        def consolidate_pending():
            if not state["pending_consolidation"]:
                return
            try:
                report = agent.memory.consolidate(len(state["done"]), agent.env.describe(), agent.validate_rule)
            except Exception:
                save()  # 已合并的条目和来源历史也保存，下次恢复后不会丢失。
                raise
            state["reports"].append(asdict(report))
            state["pending_consolidation"] = False
            save()

        consolidate_pending()
        for tid in stream_ids[len(state["done"]):]:
            result = agent.solve(agent.env.reset(tid), learn=True)
            state["records"].append(record_result(agent, tid, result))
            state["done"].append(tid)
            n = len(state["done"])
            state["pending_consolidation"] = bool(name == "full_memory" and args.consolidate_every
                                                    and n % args.consolidate_every == 0)
            save()
            print(f"[{name}] 经验 {n}/{len(stream_ids)} {'成功' if result.success else '失败'} {result.steps} 步", flush=True)
            consolidate_pending()
        if not path.exists():
            save()
        return state
    finally:
        agent.env.close()


def result_path(cdir, task_id):
    digest = hashlib.sha256(task_id.encode()).hexdigest()[:24]
    return cdir / "test_episodes" / f"{digest}.json"


def evaluate_one(args, name, cdir, task_id):
    key = (str(cdir), name)
    if key not in _WORKERS:
        agent = make_agent(args, name, cdir)
        if name != "no_demo":
            state = json.loads((cdir / "checkpoint.json").read_text())
            if state["pending_consolidation"]:
                raise RuntimeError("cannot evaluate while consolidation is pending")
            restore_memory(agent.memory, state["memory"])
        agent.memory.freeze(True)
        _WORKERS[key] = agent
    agent = _WORKERS[key]
    try:
        result = agent.solve(agent.env.reset(task_id), learn=False)
        return record_result(agent, task_id, result)
    finally:
        agent.env.close()


def collect_results(out, configs, test_ids):
    for name in configs:
        cdir = out / name
        checkpoint = cdir / "checkpoint.json"
        rows = json.loads(checkpoint.read_text())["records"] if checkpoint.exists() else []
        for tid in test_ids:
            path = result_path(cdir, tid)
            if path.exists():
                rows.append(json.loads(path.read_text()))
        (cdir / "episodes.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    summarize(out, configs)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen3.5-4B")
    p.add_argument("--provider", default="siliconflow")
    p.add_argument("--summarizer-model", default=None)
    p.add_argument("--summarizer-provider", default=None)
    p.add_argument("--configs", nargs="+", choices=CONFIGS, default=CONFIGS)
    p.add_argument("--working-memory", choices=["", "generic", "alfworld"], default="generic")
    p.add_argument("--stream", type=int, default=12)
    p.add_argument("--test", type=int, default=12)
    p.add_argument("--split", choices=["valid_seen", "valid_unseen"], default="valid_unseen")
    p.add_argument("--consolidate-every", type=int, default=6)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    p.add_argument("--resume", default=None)
    args = p.parse_args()
    if args.workers < 1 or min(args.stream, args.test, args.consolidate_every) < 0:
        p.error("workers must be positive; stream/test/consolidate-every must be nonnegative")
    if args.resume:
        out = Path(args.resume)
        manifest = json.loads((out / "run.json").read_text())
        if manifest.get("version") != 1 or manifest["source_hashes"] != source_hashes():
            raise ValueError("run source code changed; use a new output directory")
        workers = args.workers
        args = SimpleNamespace(**manifest["args"])
        args.workers = workers
    else:
        out = Path(args.out or f"results/alfworld/full_{datetime.now():%Y%m%d-%H%M%S}")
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
        manifest = {"version": 1, "args": vars(args), "stream_ids": stream_ids, "test_ids": test_ids,
                    "source_hashes": source_hashes(), "started": datetime.now().isoformat()}
        atomic_json(out / "run.json", manifest)
    for name in args.configs:
        (out / name).mkdir(parents=True, exist_ok=True)
        if name != "no_demo":
            train_group(args, name, out / name, manifest["stream_ids"])
    errors = []
    # 所有记忆组准备好后，再按同一题的不同配置交替提交，避免分时段对比。
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_exit_with_parent,
                             initargs=(os.getpid(),)) as pool:
        futures = {}
        for tid in manifest["test_ids"]:
            for name in args.configs:
                if not result_path(out / name, tid).exists():
                    futures[pool.submit(evaluate_one, args, name, out / name, tid)] = (name, tid)
        for future in as_completed(futures):
            name, tid = futures[future]
            try:
                rec = future.result()
            except Exception as error:
                errors.append({"config": name, "task_id": tid, "error_type": type(error).__name__})
                print(f"[{name}] 接口/执行异常 {type(error).__name__}，--resume 重跑", flush=True)
                continue
            atomic_json(result_path(out / name, tid), rec)
            print(f"[{name}] 测试 {'成功' if rec['success'] else rec['failure']} {rec['steps']} 步", flush=True)
    atomic_json(out / "pending_tests.json", errors)
    collect_results(out, args.configs, manifest["test_ids"])
    print((out / "summary.md").read_text())
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
