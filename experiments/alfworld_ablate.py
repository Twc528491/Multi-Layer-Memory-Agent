"""冻结记忆快照的消融与扩集评估：复用 alfworld_full 的经验流产物，免重训并发评估。

例：
  python -m experiments.alfworld_ablate --source results/alfworld/abc18_qwen35_9b_20261202 --test 30 --workers 4
  python -m experiments.alfworld_ablate --resume results/alfworld/ablate30_qwen35_9b_20261202 --workers 4
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import json
import os
from pathlib import Path
from types import SimpleNamespace

import config
from agent.agent import MemoryAgent
from agent.baselines import NullMemory
from agent.list_memory import ListMemory
from envs.alfworld_env import ALFWorldEnv, stratified_sample
from experiments.alfworld_compare import _exit_with_parent, summarize
from experiments.alfworld_full import (
    apply_cfg,
    atomic_json,
    cfg_values,
    record_result,
    restore_memory,
    result_path,
    source_hashes,
)
from index.embedder import Embedder
from llm.client import LLMClient
from memory.system import MemorySystem

ABLATION_OVERRIDES = {
    "full_no_graph": {"USE_GRAPH_HOP": False},
    "full_no_trie": {"USE_TRIE": False},
    "full_no_rules": {"USE_RULES": False},
    "full_memory": {},
    "full_lsh": {"USE_LSH": True},
}
CONFIGS = ["no_demo", "own_memory", "full_no_graph", "full_no_trie", "full_no_rules", "full_memory", "full_lsh"]
DEFAULT_CONFIGS = ["no_demo", "own_memory", "full_no_graph", "full_no_trie", "full_memory"]
_WORKERS = {}


def checkpoint_for(source: Path, name: str) -> Path:
    group = "own_memory" if name == "own_memory" else "full_memory"
    return source / group / "checkpoint.json"


def make_ablated_agent(args, name: str, cdir: Path) -> MemoryAgent:
    merged = {**args.settings, **ABLATION_OVERRIDES.get(name, {})}
    apply_cfg(merged)
    llm = LLMClient(args.model, args.provider, log_path=cdir / f"llm_calls_{os.getpid()}.jsonl")
    if name == "no_demo":
        memory = NullMemory()
    elif name == "own_memory":
        memory = ListMemory("alfworld")
    else:
        summary = LLMClient(
            args.summarizer_model,
            args.summarizer_provider,
            log_path=cdir / f"summary_calls_{os.getpid()}.jsonl",
        )
        memory = MemorySystem(
            Embedder(config.EMBED_MODEL, dimensions=config.EMBED_DIM),
            summary,
            cfg=SimpleNamespace(**merged),
        )
    return MemoryAgent(
        ALFWorldEnv(),
        llm,
        memory,
        consolidate_every=0,
        working_memory=args.working_memory,
        use_reflection=config.USE_REFLECTION,
    )


def evaluate_one(args, name: str, cdir: Path, task_id: str) -> dict:
    key = (str(cdir), name)
    if key not in _WORKERS:
        agent = make_ablated_agent(args, name, cdir)
        if name != "no_demo":
            state = json.loads(checkpoint_for(Path(args.source), name).read_text(encoding="utf-8"))
            if state.get("pending_consolidation"):
                raise RuntimeError(f"cannot evaluate {name}: source consolidation is pending")
            restore_memory(agent.memory, state["memory"])
        agent.memory.freeze(True)
        _WORKERS[key] = agent
    agent = _WORKERS[key]
    try:
        result = agent.solve(agent.env.reset(task_id), learn=False)
        return record_result(agent, task_id, result)
    finally:
        agent.env.close()


def collect_results(out: Path, configs: list[str], test_ids: list[str]) -> None:
    for name in configs:
        cdir = out / name
        rows = []
        for tid in test_ids:
            path = result_path(cdir, tid)
            if path.exists():
                rows.append(json.loads(path.read_text(encoding="utf-8")))
        (cdir / "episodes.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
            encoding="utf-8",
        )
    summarize(out, configs)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", default=None, help="已跑完经验流的 alfworld_full 实验目录")
    p.add_argument("--configs", nargs="+", choices=CONFIGS, default=DEFAULT_CONFIGS)
    p.add_argument("--test", type=int, default=30)
    p.add_argument("--split", choices=["valid_seen", "valid_unseen"], default="valid_unseen")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", default=None)
    p.add_argument("--resume", default=None)
    p.add_argument("--model", default=None, help="覆盖源实验的推理模型")
    p.add_argument("--provider", default=None, help="覆盖源实验的模型提供商")
    args = p.parse_args()
    if args.workers < 1 or args.test < 1:
        p.error("workers and test must be positive")

    if args.resume:
        out = Path(args.resume)
        manifest = json.loads((out / "run.json").read_text(encoding="utf-8"))
        if manifest.get("version") != 1 or manifest["source_hashes"] != source_hashes():
            raise ValueError("run source code changed; use a new output directory")
        workers = args.workers
        args = SimpleNamespace(**manifest["args"])
        args.workers = workers
    else:
        if not args.source:
            p.error("--source is required when starting a new ablation run")
        source = Path(args.source)
        src_manifest = json.loads((source / "run.json").read_text(encoding="utf-8"))
        src_args = src_manifest["args"]
        for name in args.configs:
            if name == "no_demo":
                continue
            cp_path = checkpoint_for(source, name)
            if not cp_path.exists():
                raise FileNotFoundError(f"missing source checkpoint for {name}: {cp_path}")
            cp = json.loads(cp_path.read_text(encoding="utf-8"))
            if cp.get("pending_consolidation"):
                raise RuntimeError(f"source checkpoint has pending consolidation: {cp_path}")

        out = Path(args.out or f"results/alfworld/ablate_{datetime.now():%Y%m%d-%H%M%S}")
        if (out / "run.json").exists():
            p.error("output already contains a run; use --resume")

        args.source = str(source)
        args.model = args.model or src_args["model"]
        args.provider = args.provider or src_args["provider"]
        args.summarizer_model = src_args.get("summarizer_model", args.model)
        args.summarizer_provider = src_args.get("summarizer_provider", args.provider)
        args.working_memory = src_args.get("working_memory", "generic")
        args.settings = {**cfg_values(), **src_args.get("settings", {})}

        env = ALFWorldEnv()
        try:
            test_ids = stratified_sample(env.game_ids(args.split), args.test, args.seed)
        finally:
            env.close()
        manifest = {
            "version": 1,
            "args": vars(args),
            "test_ids": test_ids,
            "source_hashes": source_hashes(),
            "started": datetime.now().isoformat(),
        }
        atomic_json(out / "run.json", manifest)

    for name in args.configs:
        (out / name).mkdir(parents=True, exist_ok=True)

    errors = []
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_exit_with_parent,
        initargs=(os.getpid(),),
    ) as pool:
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
    print((out / "summary.md").read_text(encoding="utf-8"))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
