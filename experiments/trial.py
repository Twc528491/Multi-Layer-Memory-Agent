"""第 1 周试跑（2.4）。负责：C

  python -m experiments.trial models --models qwen3.5:0.8b qwen3.5:2b qwen3.5:4b
  python -m experiments.trial models --provider siliconflow --models Qwen/Qwen3.5-9B
  python -m experiments.trial repro --model qwen3.5:4b
  python -m experiments.trial similarity --n 500

models      选模型 + 答案解析：每个模型在 100 道测试题上零样本作答，记录准确率、"#### 数字"解析成功率、每题耗时
repro       可复现性：同一批 20 题跑两次，比较输出是否一致
similarity  相似度分布：不调用 LLM，算题目两两之间的余弦相似度并画图，用于确定合并阈值和 similar 边阈值
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path

import config
from envs.gsm8k_env import GSM8KEnv, extract_answer
from experiments.metrics import accuracy_with_ci
from llm import prompts
from llm.client import LLMClient


def zero_shot(llm: LLMClient, env: GSM8KEnv, task_id: str) -> tuple[str, bool, bool, float]:
    """返回 (输出, 是否正确, 是否按严格格式解析, 秒)。"""
    task = env.reset(task_id)
    start = time.perf_counter()
    out = llm.chat(prompts.build_messages(prompts.GSM8K_SYSTEM, task.text), tag="trial")
    return out, env.check(out), extract_answer(out)[1], time.perf_counter() - start


def trial_models(args, env: GSM8KEnv, out_dir: Path) -> None:
    ids = env.test_ids(args.n)
    rows = []
    for model in args.models:
        llm = LLMClient(model, args.provider, log_path=out_dir / "llm_calls.jsonl")
        correct = strict = 0
        seconds = 0.0
        for i, tid in enumerate(ids, 1):
            _, ok, s, sec = zero_shot(llm, env, tid)
            correct += ok
            strict += s
            seconds += sec
            if i % 10 == 0:
                print(f"  {model}: {i}/{len(ids)}  准确率 {correct / i:.1%}", flush=True)
        acc, ci = accuracy_with_ci(correct, len(ids))
        u = llm.usage()
        rows.append({"provider": args.provider, "model": model, "n": len(ids),
                     "accuracy": round(acc, 4), "ci95": round(ci, 4),
                     "strict_parse_rate": round(strict / len(ids), 4),
                     "sec_per_task": round(seconds / len(ids), 2),
                     "tokens_per_task": round((u["prompt_tokens"] + u["completion_tokens"]) / len(ids))})
        print(rows[-1], flush=True)

    with (out_dir / "models.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("\n决策规则：选准确率在 40%~70% 之间的模型；都太高就换成 MATH 中等难度题。")
    for r in rows:
        mark = "✓" if 0.4 <= r["accuracy"] <= 0.7 else " "
        print(f"  {mark} {r['model']:<30} 准确率 {r['accuracy']:.1%} ±{r['ci95']:.1%}  "
              f"解析 {r['strict_parse_rate']:.0%}  {r['sec_per_task']}s/题")


def trial_repro(args, env: GSM8KEnv, out_dir: Path) -> None:
    llm = LLMClient(args.model, args.provider, log_path=out_dir / "llm_calls.jsonl")
    ids = env.test_ids(args.n)
    same_text = same_answer = 0
    for tid in ids:
        a, _, _, _ = zero_shot(llm, env, tid)
        b, _, _, _ = zero_shot(llm, env, tid)
        same_text += a == b
        same_answer += extract_answer(a)[0] == extract_answer(b)[0]
    result = {"model": args.model, "n": len(ids), "identical_output": same_text / len(ids),
              "identical_answer": same_answer / len(ids)}
    (out_dir / "repro.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(result)
    if same_text < len(ids):
        print("输出不完全一致：在报告中说明，关键实验多跑几次取平均。")


def trial_similarity(args, env: GSM8KEnv, out_dir: Path) -> None:
    import numpy as np
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        raise SystemExit("需要 sentence-transformers：pip install sentence-transformers")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tasks = [env.reset(t) for t in env.stream_ids(args.n)]
    model = SentenceTransformer(config.EMBED_MODEL)
    emb = model.encode([t.text for t in tasks], normalize_embeddings=True)
    sims = emb @ emb.T
    iu = np.triu_indices(len(tasks), k=1)
    all_sims = sims[iu]
    types = np.array([t.task_type for t in tasks])
    same_type = types[iu[0]] == types[iu[1]]

    pct = {f"p{q}": round(float(np.percentile(all_sims, q)), 4) for q in (50, 90, 99, 99.9)}
    result = {
        "n_tasks": len(tasks), "n_pairs": int(all_sims.size), **pct,
        "frac_ge_similar_edge": round(float((all_sims >= config.SIMILAR_EDGE_THRESHOLD).mean()), 5),
        "frac_ge_merge": round(float((all_sims >= config.MERGE_THRESHOLD).mean()), 6),
        "mean_same_type": round(float(all_sims[same_type].mean()), 4),
        "mean_diff_type": round(float(all_sims[~same_type].mean()), 4),
        # 每题最相似的另一题，决定 similar 边能连出多少条
        "nn_sim_median": round(float(np.median(np.sort(sims - np.eye(len(tasks)) * 2, axis=1)[:, -1])), 4),
    }
    (out_dir / "similarity.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(result)

    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(all_sims.min(), 1, 80)
    ax.hist(all_sims[~same_type], bins=bins, alpha=0.6, density=True, label="different task_type")
    ax.hist(all_sims[same_type], bins=bins, alpha=0.6, density=True, label="same task_type")
    for x, name in ((config.SIMILAR_EDGE_THRESHOLD, "similar edge"), (config.MERGE_THRESHOLD, "merge")):
        ax.axvline(x, color="k", linestyle="--", linewidth=1)
        ax.text(x, ax.get_ylim()[1] * 0.9, f" {name} {x}", fontsize=8)
    ax.set_xlabel("cosine similarity")
    ax.set_ylabel("density")
    ax.set_title(f"GSM8K pairwise similarity ({len(tasks)} problems)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "similarity.png", dpi=150)
    print(f"图：{out_dir / 'similarity.png'}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("models")
    m.add_argument("--models", nargs="+", required=True)
    m.add_argument("--provider", default="ollama")
    m.add_argument("--n", type=int, default=100)
    r = sub.add_parser("repro")
    r.add_argument("--model", default=config.AGENT_MODEL)
    r.add_argument("--provider", default="ollama")
    r.add_argument("--n", type=int, default=20)
    s = sub.add_parser("similarity")
    s.add_argument("--n", type=int, default=500)
    args = p.parse_args()

    out_dir = config.RESULTS_DIR / "trial" / f"{datetime.now():%Y%m%d-%H%M%S}_{args.cmd}"
    out_dir.mkdir(parents=True, exist_ok=True)
    env = GSM8KEnv()
    {"models": trial_models, "repro": trial_repro, "similarity": trial_similarity}[args.cmd](args, env, out_dir)


if __name__ == "__main__":
    main()
