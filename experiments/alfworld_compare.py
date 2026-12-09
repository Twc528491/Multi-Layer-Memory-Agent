"""ALFWorld 三组对比（诊断"加了记忆没有提升"）。负责：C

  no_demo      无记忆：只有任务和可用指令
  expert_demo  每局附同类任务的专家轨迹（ALFWorld 手写专家），"经验质量最高"时的上限
  own_memory   先在训练集上玩 --stream 局积累经验（ListMemory），再冻结记忆做测试
  working_memory  无长期记忆，但提示词附上本局"已查过 / 未查过的位置表"（解析 ALFWorld 观察）
  generic_working_memory  无长期记忆，提示词附上通用工作记忆：动作 -> 最近一次观察，以及还没试过的动作

三组用同一批测试局（valid_unseen 按 6 类均衡抽样）、同一个模型、同样的提示词格式，
经验都只给压缩后的动作序列，所以差别只来自"示范从哪来"。

例：
  python -m experiments.alfworld_compare --model Qwen/Qwen3.5-4B --provider siliconflow --workers 6
  python -m experiments.alfworld_compare --model qwen3.5:4b --test 12 --stream 12 --configs no_demo
  python -m experiments.alfworld_compare --resume results/alfworld/<目录>     # 没跑完的局和接口出错的局都会重跑

每组的结果在 <out>/<config>/：tasks.csv、episodes.jsonl（每局完整轨迹和失败分类）、
llm_calls_<进程号>.jsonl；own_memory 另有 memory.jsonl。全部跑完后写 summary.md 和 summary.json。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import config
from agent.agent import MemoryAgent, TaskResult
from agent.baselines import ExpertDemoMemory, NullMemory
from agent.list_memory import ListMemory
from envs.alfworld_env import ALFWORLD_DIR, ALFWorldEnv, TASK_TYPES, parse_game_dir, stratified_sample
from experiments.metrics import TASK_FIELDS, MetricsTracker, accuracy_with_ci
from llm.client import LLMClient, LLMError
from memory.entry import MemoryEntry

CONFIGS = ["no_demo", "expert_demo", "own_memory", "working_memory", "generic_working_memory"]
DEFAULT_CONFIGS = ["no_demo", "expert_demo", "own_memory"]
WORKING_MEMORY_KIND = {"working_memory": "alfworld", "generic_working_memory": "generic"}   # 其余配置不用
FAILURE_KINDS = ["invalid_actions", "target_not_found", "found_not_taken", "wrong_procedure"]


# ---------- 失败分类（启发式，供人工抽查时先分组） ----------

def classify_failure(task_id: str, rec: dict) -> str:
    """按根因判断：无效动作多 → 没找到目标物品 → 找到没拿 → 拿了但流程没做完。

    原地打转是这几类失败共同的表现（打转率单独统计），不作为一类。
    """
    if rec["success"]:
        return "success"
    steps = max(rec["steps"], 1)
    if rec["invalid"] / steps > 0.3:
        return "invalid_actions"
    obj = parse_game_dir(task_id)["object"]
    seen = re.compile(rf"\b{obj} \d+")
    if not any(seen.search(s["obs"]) for s in rec["trajectory"]):
        return "target_not_found"
    if not any(s["action"].startswith(f"take {obj} ") for s in rec["trajectory"]):
        return "found_not_taken"
    return "wrong_procedure"


def episode_record(task_id: str, r: TaskResult, shown: list[MemoryEntry], error: str | None = None) -> dict:
    coarse = parse_game_dir(task_id)["type"]
    rec = {"task_id": task_id, "task_type": coarse, "phase": r.phase, "success": r.success,
           "steps": r.steps, "invalid": r.invalid, "repeats": r.repeats, "tokens": r.tokens,
           "ms": r.ms, "error": error,
           "shown": [{"task_id": e.task_id, "task_type": e.task_type, "outcome": e.outcome}
                     for e in shown],
           # 是否拿到了至少一条同类任务的成功示范：衡量"记忆里有没有可用的东西"
           "covered": any(e.outcome > 0 and e.task_type.split("|")[0] == coarse for e in shown),
           "trajectory": r.trajectory}
    rec["failure"] = classify_failure(task_id, rec) if error is None else "error"
    return rec


# ---------- 运行一组配置 ----------

def _append_jsonl(path: Path, record: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def drop_error_tests(cdir: Path) -> int:
    """把接口出错（error 不为空）的测试局从 episodes.jsonl 和 tasks.csv 里移出，--resume 时重跑。

    移出的记录追加到 episodes_errors.jsonl 备查。返回移出的局数。
    """
    recs = _read_jsonl(cdir / "episodes.jsonl")
    bad = [r for r in recs if r["phase"] == "test" and r["error"] is not None]
    if not bad:
        return 0
    for r in bad:
        _append_jsonl(cdir / "episodes_errors.jsonl", r)
    bad_ids = {r["task_id"] for r in bad}
    with (cdir / "episodes.jsonl").open("w", encoding="utf-8") as f:
        for r in recs:
            if r not in bad:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    csv_path = cdir / "tasks.csv"
    if csv_path.exists():
        with csv_path.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=TASK_FIELDS, extrasaction="ignore")
            w.writeheader()
            w.writerows(r for r in rows if not (r["phase"] == "test" and r["task_id"] in bad_ids))
    return len(bad)


def play(agent: MemoryAgent, env: ALFWorldEnv, task_id: str, learn: bool) -> tuple[TaskResult, dict]:
    task = env.reset(task_id)
    try:
        r = agent.solve(task, learn=learn)
        error = None
    except LLMError as e:          # 接口出错时记一局失败，继续跑，避免几小时的实验中途停掉
        r = TaskResult(task_id=task_id, env=env.name, phase="experience" if learn else "test",
                       success=False, outcome=-1.0, attempts=1, steps=0, tokens=0, ms=0, memory_size=0)
        error = str(e)
    by_id = {e.entry_id: e for e in _shown_pool(agent.memory)}
    return r, episode_record(task_id, r, [by_id[i] for i in r.retrieved_ids if i in by_id], error)


def _shown_pool(memory) -> list[MemoryEntry]:
    if isinstance(memory, ListMemory):
        return memory.entries
    if isinstance(memory, ExpertDemoMemory):
        return memory._demos
    if callable(getattr(memory, "entries", None)):
        return memory.entries()
    return []


def expert_demos(env: ALFWorldEnv, per_type: int, seed: int) -> list[dict]:
    """训练集每类抽 per_type 局，用手写专家玩一遍；结果缓存，不调用 LLM。"""
    cache = ALFWORLD_DIR / f"expert_demos_n{per_type}_s{seed}.jsonl"
    if cache.exists():
        return _read_jsonl(cache)
    ids = stratified_sample(env.game_ids("train"), per_type * len(TASK_TYPES), seed=seed)
    demos = []
    for i, tid in enumerate(ids, 1):
        demos.append(env.expert_trajectory(tid))
        if i % 20 == 0:
            print(f"  专家轨迹 {i}/{len(ids)}", flush=True)
    for d in demos:
        _append_jsonl(cache, d)
    print(f"  专家成功 {sum(d['success'] for d in demos)}/{len(demos)} 局", flush=True)
    return demos


# ---------- 子进程：每个进程有自己的游戏实例和 LLM 客户端，LLM 日志按进程分文件 ----------

_WORKER: dict = {}


def _exit_with_parent(parent_pid: int) -> None:
    """子进程的 initializer：主进程被停掉后自动退出，不留孤儿进程继续调用接口。"""
    def watch():
        while os.getppid() == parent_pid:
            time.sleep(2)
        os._exit(1)
    threading.Thread(target=watch, daemon=True).start()


def _worker_agent(args, cdir: Path, memory, working: str = "") -> tuple[MemoryAgent, ALFWorldEnv]:
    env = _WORKER.setdefault("env", ALFWorldEnv())
    key = ("llm", str(cdir))
    if key not in _WORKER:
        _WORKER[key] = LLMClient(args.model, args.provider,
                                 log_path=cdir / f"llm_calls_{os.getpid()}.jsonl")
    return MemoryAgent(env, _WORKER[key], memory, consolidate_every=0, working_memory=working), env


def test_one(args, cdir: Path, memory, task_id: str, working: str = "") -> tuple[TaskResult, dict]:
    """测试阶段的一局：只读记忆，可以并行。"""
    agent, env = _worker_agent(args, cdir, memory, working)
    return play(agent, env, task_id, learn=False)


def learn_stream(args, cdir: Path) -> list[MemoryEntry]:
    """own_memory 的经验流：按顺序积累，必须串行；在一个子进程里跑完，返回全部经验。"""
    memory = ListMemory("alfworld")
    memory.entries = [MemoryEntry(**e) for e in _read_jsonl(cdir / "memory.jsonl")]
    agent, env = _worker_agent(args, cdir, memory)
    tracker = MetricsTracker(cdir, "own_memory", f"{args.provider}:{args.model}")
    done = {r["task_id"] for r in _read_jsonl(cdir / "episodes.jsonl") if r["phase"] == "experience"}
    stream = stratified_sample(env.game_ids("train"), args.stream, seed=args.seed + 2)
    start = time.time()
    for i, tid in enumerate(stream, 1):
        if tid in done:
            continue
        tracker.checkpoint = i
        n_before = len(memory.entries)
        r, rec = play(agent, env, tid, learn=True)
        tracker.log_task(r)
        _append_jsonl(cdir / "episodes.jsonl", rec)
        if len(memory.entries) > n_before:
            _append_jsonl(cdir / "memory.jsonl", asdict(memory.entries[-1]))
        print(f"  [own_memory] 经验 {i}/{len(stream)} {rec['task_type']:<8} "
              f"{'成功' if rec['success'] else '失败'} {rec['steps']} 步  "
              f"用时 {time.time() - start:.0f}s", flush=True)
    return memory.entries


# ---------- 主进程：分派任务、写结果 ----------

def run_all(args, env: ALFWorldEnv, test_ids: list[str], out: Path) -> None:
    cdirs = {name: out / name for name in args.configs}
    for d in cdirs.values():
        d.mkdir(parents=True, exist_ok=True)
    for name, d in cdirs.items():
        if n := drop_error_tests(d):
            print(f"  [{name}] {n} 局上次接口出错，重跑", flush=True)
    trackers = {name: MetricsTracker(d, name, f"{args.provider}:{args.model}") for name, d in cdirs.items()}
    done = {name: {r["task_id"] for r in _read_jsonl(d / "episodes.jsonl") if r["phase"] == "test"}
            for name, d in cdirs.items()}
    memories = {}
    for name in ("no_demo", *WORKING_MEMORY_KIND):
        if name in args.configs:
            memories[name] = NullMemory()
    if "expert_demo" in args.configs:
        memories["expert_demo"] = ExpertDemoMemory(expert_demos(env, args.demo_pool, args.seed + 1))
    for m in memories.values():
        m.freeze(True)

    start = time.time()
    counts = Counter()
    skipped = 0
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_exit_with_parent,
                             initargs=(os.getpid(),)) as pool:
        pending = {}
        if "own_memory" in args.configs:
            # 先提交经验流，让它尽早占住一个进程；其余测试局在剩下的进程里并行
            pending[pool.submit(learn_stream, args, cdirs["own_memory"])] = ("own_memory", None)

        def submit(name, tid):
            if tid not in done[name]:
                pending[pool.submit(test_one, args, cdirs[name], memories[name], tid,
                                    WORKING_MEMORY_KIND.get(name, ""))] = (name, tid)

        def submit_tests(name):
            for tid in test_ids:
                submit(name, tid)

        # 各配置交替提交（第 1 局的各配置、第 2 局的各配置……），让各组同时进行，避免先后跑带来的时段差异
        for tid in test_ids:
            for name in list(memories):
                submit(name, tid)
        while pending:
            finished, _ = wait(pending, return_when=FIRST_COMPLETED)
            for fut in finished:
                name, tid = pending.pop(fut)
                try:
                    result = fut.result()
                except Exception as e:                   # 一局出意外不停掉整个实验；没记录的局 --resume 时会重跑
                    skipped += 1
                    print(f"  [{name}] {'经验流' if tid is None else tid} 出错，已跳过：{e!r}", flush=True)
                    continue
                if tid is None:                          # 经验流结束：冻结记忆，提交 own_memory 的测试
                    mem = ListMemory("alfworld")
                    mem.entries = result
                    mem.freeze(True)
                    memories[name] = mem
                    submit_tests(name)
                    continue
                r, rec = result
                trackers[name].checkpoint = args.stream if name == "own_memory" else 0
                trackers[name].log_task(r)
                _append_jsonl(cdirs[name] / "episodes.jsonl", rec)
                counts[name] += 1
                print(f"  [{name}] 测试 {counts[name] + len(done[name])}/{len(test_ids)} "
                      f"{rec['task_type']:<8} {'成功' if rec['success'] else rec['failure']} "
                      f"{rec['steps']} 步  用时 {time.time() - start:.0f}s", flush=True)
            summarize(out, args.configs)
    if skipped:
        print(f"有 {skipped} 项出错被跳过，用 --resume {out} 重跑这些局", flush=True)


# ---------- 汇总 ----------

def summarize(out: Path, configs: list[str]) -> list[dict]:
    rows = []
    for name in configs:
        recs = [r for r in _read_jsonl(out / name / "episodes.jsonl") if r["phase"] == "test"]
        if not recs:
            continue
        for r in recs:                  # 按当前的分类规则重新分类，旧结果也适用
            if r["error"] is None and r.get("trajectory") is not None:
                r["failure"] = classify_failure(r["task_id"], r)
        n, wins = len(recs), sum(r["success"] for r in recs)
        acc, ci = accuracy_with_ci(wins, n)
        total_steps = sum(r["steps"] for r in recs) or 1
        by_type = defaultdict(list)
        for r in recs:
            by_type[r["task_type"]].append(r["success"])
        won_steps = [r["steps"] for r in recs if r["success"]]
        exp = [r for r in _read_jsonl(out / name / "episodes.jsonl") if r["phase"] == "experience"]
        rows.append({
            "config": name, "n": n, "success": round(acc, 4), "ci95": round(ci, 4),
            "steps_all": round(total_steps / n, 1),
            "steps_success": round(sum(won_steps) / len(won_steps), 1) if won_steps else None,
            "invalid_rate": round(sum(r["invalid"] for r in recs) / total_steps, 3),
            "repeat_rate": round(sum(r["repeats"] for r in recs) / total_steps, 3),
            "covered": round(sum(r["covered"] for r in recs) / n, 3),
            "errors": sum(r["error"] is not None for r in recs),
            "by_type": {t: f"{sum(v)}/{len(v)}" for t, v in sorted(by_type.items())},
            "failures": dict(Counter(r["failure"] for r in recs if not r["success"])),
            "stream_success": f"{sum(r['success'] for r in exp)}/{len(exp)}" if exp else None,
        })
    (out / "summary.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "summary.md").write_text(render_summary(rows), encoding="utf-8")
    return rows


def render_summary(rows: list[dict]) -> str:
    lines = ["| 配置 | 局数 | 成功率 | 95% CI | 平均步数 | 成功局步数 | 无效动作率 | 打转率 | 有同类成功示范 | 经验流成功 |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        lines.append(f"| {r['config']} | {r['n']} | {r['success']:.1%} | ±{r['ci95']:.1%} | "
                     f"{r['steps_all']} | {r['steps_success'] or '-'} | {r['invalid_rate']:.1%} | "
                     f"{r['repeat_rate']:.1%} | {r['covered']:.0%} | {r['stream_success'] or '-'} |")
    lines += ["", "**按任务类型的成功局数**", "",
              "| 配置 | " + " | ".join(TASK_TYPES) + " |", "| --- |" + " --- |" * len(TASK_TYPES)]
    for r in rows:
        lines.append(f"| {r['config']} | " + " | ".join(r["by_type"].get(t, "-") for t in TASK_TYPES) + " |")
    lines += ["", "**失败分类（启发式）**", "",
              "| 配置 | " + " | ".join(FAILURE_KINDS + ["error"]) + " |",
              "| --- |" + " --- |" * (len(FAILURE_KINDS) + 1)]
    for r in rows:
        lines.append(f"| {r['config']} | " + " | ".join(str(r["failures"].get(k, 0))
                                                     for k in FAILURE_KINDS + ["error"]) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=config.AGENT_MODEL)
    p.add_argument("--provider", default="ollama")
    p.add_argument("--configs", nargs="+", choices=CONFIGS, default=DEFAULT_CONFIGS)
    p.add_argument("--split", default="valid_unseen")
    p.add_argument("--test", type=int, default=30, help="测试局数，6 类均衡")
    p.add_argument("--stream", type=int, default=60, help="own_memory 的经验流局数")
    p.add_argument("--demo-pool", type=int, default=20, help="专家示范池每类局数")
    p.add_argument("--seed", type=int, default=config.SEED)
    p.add_argument("--workers", type=int, default=1, help="并行的进程数；云端模型可以开到 6～8")
    p.add_argument("--out", default=None)
    p.add_argument("--resume", default=None, help="继续一个中断的实验目录，沿用其中 run.json 的参数")
    args = p.parse_args()

    if args.resume:
        out = Path(args.resume)
        saved = json.loads((out / "run.json").read_text(encoding="utf-8"))
        for k in ("model", "provider", "configs", "split", "test", "stream", "demo_pool", "seed"):
            setattr(args, k, saved[k])
    else:
        tag = args.model.replace(":", "-").replace("/", "-")
        out = Path(args.out) if args.out else config.RESULTS_DIR / "alfworld" / f"{datetime.now():%Y%m%d-%H%M%S}_compare_{tag}"
        out.mkdir(parents=True, exist_ok=True)
        (out / "run.json").write_text(json.dumps({**vars(args), "started": datetime.now().isoformat()},
                                                 ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"结果目录：{out}")

    env = ALFWorldEnv()
    test_ids = stratified_sample(env.game_ids(args.split), args.test, seed=args.seed)
    run_all(args, env, test_ids, out)
    summarize(out, args.configs)
    print((out / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
