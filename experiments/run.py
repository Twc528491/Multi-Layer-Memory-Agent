"""实验主脚本：GSM8K 学习曲线（E1，8.2）。负责：C

例：
  python -m experiments.run --config no_memory --model qwen3.5:4b
  python -m experiments.run --config list_memory --model qwen3.5:4b --stream 200 --eval-every 100
  python -m experiments.run --config full --model qwen3.5:4b --seed 1 --final-full

配置：
  no_memory       无记忆（zero-shot）
  fixed_examples  每题附同样的 3 道例题
  list_memory     用简单列表代替记忆系统（A、B 完成之前开发和做 P1 用）
  full            完整记忆系统（需要 A、B 的模块）
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime

import config
from agent.agent import MemoryAgent
from agent.baselines import FixedExamplesMemory, NullMemory
from agent.list_memory import ListMemory
from envs.gsm8k_env import GSM8KEnv
from experiments.metrics import MetricsTracker
from llm.client import LLMClient

STATIC_CONFIGS = {"no_memory", "fixed_examples"}   # 不从经验中学习，只需评测一次


def build_memory(name: str, env: GSM8KEnv, llm: LLMClient, stream: list[str]):
    if name == "no_memory":
        return NullMemory()
    if name == "fixed_examples":
        return FixedExamplesMemory(env, exclude=set(stream))
    if name == "list_memory":
        return ListMemory(env.name)
    if name == "full":
        from index.embedder import Embedder
        from memory.system import MemorySystem
        return MemorySystem(Embedder(config.EMBED_MODEL, dimensions=config.EMBED_DIM),
                            summarizer=llm, env_name=env.name)
    raise ValueError(f"未知配置：{name}")


def evaluate(agent: MemoryAgent, env: GSM8KEnv, test_ids: list[str], tracker: MetricsTracker,
             phase: str = "test") -> float:
    agent.memory.freeze(True)
    correct = 0
    for tid in test_ids:
        r = agent.solve(env.reset(tid), learn=False)
        r.phase = phase
        tracker.log_task(r)
        correct += r.success
    agent.memory.freeze(False)
    acc = correct / len(test_ids)
    print(f"  [{phase} @ {tracker.checkpoint}] 准确率 {acc:.1%}（{correct}/{len(test_ids)}）", flush=True)
    return acc


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True,
                   choices=["no_memory", "fixed_examples", "list_memory", "full"])
    p.add_argument("--model", default=config.AGENT_MODEL)
    p.add_argument("--provider", default="ollama")
    p.add_argument("--stream", type=int, default=config.GSM8K_STREAM_SIZE, help="经验流题数")
    p.add_argument("--test", type=int, default=config.GSM8K_TEST_SIZE, help="中间评测点的测试题数")
    p.add_argument("--eval-every", type=int, default=config.GSM8K_EVAL_EVERY)
    p.add_argument("--seed", type=int, default=config.SEED, help="经验流的题目顺序")
    p.add_argument("--final-full", action="store_true", help="最后在全部 1319 道测试题上评测")
    p.add_argument("--no-reflection", action="store_true", help="消融：去掉反思")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    run_name = f"{datetime.now():%Y%m%d-%H%M%S}_{args.config}_{args.model.replace(':', '-').replace('/', '-')}_s{args.seed}"
    out_dir = config.RESULTS_DIR / "gsm8k" / run_name if args.out is None else args.out
    tracker = MetricsTracker(out_dir, args.config, f"{args.provider}:{args.model}")
    print(f"结果目录：{tracker.out_dir}")

    env = GSM8KEnv()
    llm = LLMClient(args.model, args.provider, log_path=tracker.out_dir / "llm_calls.jsonl")
    stream = [] if args.config in STATIC_CONFIGS else env.stream_ids(args.stream, seed=args.seed)
    test_ids = env.test_ids(args.test)      # 测试题固定，不随 --seed 变化
    memory = build_memory(args.config, env, llm, stream)
    agent = MemoryAgent(env, llm, memory, use_reflection=not args.no_reflection)

    meta = {**vars(args), "started": datetime.now().isoformat(), "stream_size": len(stream),
            "test_size": len(test_ids)}
    start = time.time()

    evaluate(agent, env, test_ids, tracker)
    n_reports = 0
    for i, tid in enumerate(stream, 1):
        tracker.checkpoint = i
        r = agent.solve(env.reset(tid), learn=True)
        tracker.log_task(r)
        for report in agent.consolidation_reports[n_reports:]:
            tracker.log_consolidation(report)
        n_reports = len(agent.consolidation_reports)
        if i % 10 == 0:
            print(f"经验 {i}/{len(stream)}  记忆 {r.memory_size} 条  用时 {time.time() - start:.0f}s", flush=True)
        if i % args.eval_every == 0 or i == len(stream):
            evaluate(agent, env, test_ids, tracker)
    if args.final_full:
        evaluate(agent, env, env.test_ids(None), tracker, phase="test_full")

    meta.update(finished=datetime.now().isoformat(), seconds=round(time.time() - start),
                llm_usage=llm.usage())
    (tracker.out_dir / "run.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                              encoding="utf-8")
    for row in tracker.export():
        print(row)


if __name__ == "__main__":
    main()
