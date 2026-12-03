"""多轮汇总：同一批测试局跑了多轮（alfworld_compare 的多个结果目录），按每局的成功次数比较配置。负责：C

云端接口在温度 0 加 seed 时输出仍然随机，单轮里一局的成败接近一次抽样，所以要重复多轮：
- 每个配置的成功率按局聚合，置信区间用"按局重抽样"的 bootstrap（同一局的多轮不是独立样本）
- 两个配置之间按局配对：d = 这一局 x 的成功次数 − y 的成功次数，
  用符号翻转的配对置换检验看平均差是否为 0，另附 d ≠ 0 的局上的符号检验

例：
  python -m experiments.alfworld_rounds results/alfworld/gwm30_qwen3.5-4b results/alfworld/gwm30_qwen3.5-4b_r2 \\
      results/alfworld/gwm30_qwen3.5-4b_r3 --out results/alfworld/gwm30_rounds.md
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from itertools import combinations
from math import comb
from pathlib import Path

from experiments.alfworld_compare import FAILURE_KINDS, classify_failure

ORDER = ["no_demo", "expert_demo", "own_memory", "working_memory", "generic_working_memory"]


def load_runs(run_dirs: list[Path]) -> dict[str, list[dict[str, dict]]]:
    """返回 {配置: [每轮的 {task_id: 记录}]}；只保留所有轮都有的配置。"""
    per_run = []
    for d in run_dirs:
        cfgs = {}
        for c in ORDER:
            p = d / c / "episodes.jsonl"
            if p.exists():
                with p.open(encoding="utf-8") as f:
                    cfgs[c] = {r["task_id"]: r for r in map(json.loads, f) if r["phase"] == "test"}
        per_run.append(cfgs)
    common = [c for c in ORDER if all(c in run for run in per_run)]
    return {c: [run[c] for run in per_run] for c in common}


def success_counts(rounds: list[dict[str, dict]], ids: list[str]) -> list[int]:
    return [sum(bool(r[t]["success"]) for r in rounds) for t in ids]


def bootstrap_ci(values: list[float], n_boot: int = 10000, seed: int = 0) -> tuple[float, float]:
    """按局重抽样的平均值 95% 置信区间。"""
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choice(values) for _ in range(n)) / n for _ in range(n_boot))
    return means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1]


def permutation_p(diffs: list[int], n_perm: int = 20000, seed: int = 0) -> float:
    """配对置换检验：随机翻转每局差值的符号，看平均差的绝对值不小于实际值的比例（双侧）。"""
    observed = abs(sum(diffs))
    nonzero = [d for d in diffs if d]
    if not nonzero:
        return 1.0
    rng = random.Random(seed)
    hits = sum(abs(sum(d if rng.random() < 0.5 else -d for d in nonzero)) >= observed for _ in range(n_perm))
    return (hits + 1) / (n_perm + 1)


def sign_test_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(max(wins, losses), n + 1)) / 2 ** n)


def analyze(data: dict[str, list[dict[str, dict]]]) -> dict:
    configs = list(data)
    common = set.intersection(*[set(r) for c in configs for r in data[c]])
    # 接口出错的局不是模型的成败；任何一轮任何一组出错，这一局整个不参与比较，保证仍然逐局配对
    errored = {t for c in configs for r in data[c] for t in common if r[t].get("error") is not None}
    ids = sorted(common - errored)
    n_rounds = len(next(iter(data.values())))
    rows = []
    for c in configs:
        k = success_counts(data[c], ids)
        rates = [x / n_rounds for x in k]
        lo, hi = bootstrap_ci(rates)
        fails = Counter(classify_failure(t, r[t]) for r in data[c] for t in ids if not r[t]["success"])
        rows.append({
            "config": c, "games": len(ids), "rounds": n_rounds,
            "success": sum(k), "total": len(ids) * n_rounds, "rate": sum(rates) / len(ids),
            "ci_low": lo, "ci_high": hi,
            "per_round": [sum(bool(r[t]["success"]) for t in ids) for r in data[c]],
            # 每轮结果都一样（全成功或全失败）的局数：衡量一局的成败有多稳定
            "consistent": sum(x in (0, n_rounds) for x in k),
            "always": sum(x == n_rounds for x in k), "never": sum(x == 0 for x in k),
            "failures": dict(fails),
        })
    pairs = []
    for x, y in combinations(configs, 2):
        if x == "no_demo":              # 无记忆放在右边：平均差为正表示有记忆的配置更好
            x, y = y, x
        kx, ky = success_counts(data[x], ids), success_counts(data[y], ids)
        diffs = [a - b for a, b in zip(kx, ky)]
        wins, losses = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
        pairs.append({"x": x, "y": y, "mean_diff": sum(diffs) / (len(ids) * n_rounds),
                      "wins": wins, "losses": losses, "ties": len(ids) - wins - losses,
                      "perm_p": permutation_p(diffs), "sign_p": sign_test_p(wins, losses)})
    return {"ids": ids, "rounds": n_rounds, "rows": rows, "pairs": pairs, "errored": sorted(errored),
            "per_game": {c: success_counts(data[c], ids) for c in configs}}


def render(result: dict) -> str:
    R = result["rounds"]
    head = f"**{len(result['ids'])} 局 × {R} 轮**"
    if result["errored"]:
        head += f"（另有 {len(result['errored'])} 局因接口出错未计入，用 alfworld_compare --resume 重跑）"
    lines = [head, "",
             "| 配置 | 成功 | 成功率 | 95% CI（按局 bootstrap） | 每轮成功数 | 每轮结果一致的局 | 总是成功 / 总是失败 |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in result["rows"]:
        lines.append(f"| {r['config']} | {r['success']}/{r['total']} | {r['rate']:.1%} | "
                     f"{r['ci_low']:.1%} ～ {r['ci_high']:.1%} | {' / '.join(map(str, r['per_round']))} | "
                     f"{r['consistent']}/{r['games']} | {r['always']} / {r['never']} |")
    lines += ["", "**按局配对**（d = 每局 x 的成功次数 − y 的成功次数）", "",
              "| x vs y | 平均差（成功率） | x 更好 / y 更好 / 持平的局 | 置换检验 p | 符号检验 p |",
              "| --- | --- | --- | --- | --- |"]
    for p in result["pairs"]:
        lines.append(f"| {p['x']} vs {p['y']} | {p['mean_diff']:+.1%} | {p['wins']} / {p['losses']} / {p['ties']} | "
                     f"{p['perm_p']:.3f} | {p['sign_p']:.3f} |")
    lines += ["", "**失败分类（所有轮合计）**", "",
              "| 配置 | " + " | ".join(FAILURE_KINDS) + " |", "| --- |" + " --- |" * len(FAILURE_KINDS)]
    for r in result["rows"]:
        lines.append(f"| {r['config']} | " + " | ".join(str(r["failures"].get(k, 0)) for k in FAILURE_KINDS) + " |")
    configs = [r["config"] for r in result["rows"]]
    lines += ["", f"**每局成功次数（满分 {R}）**", "", "| 局 | " + " | ".join(configs) + " |",
              "| --- |" + " --- |" * len(configs)]
    names = [t.split("/")[1] for t in result["ids"]]
    for i, t in enumerate(result["ids"]):
        # 同一个游戏目录下可能抽到多个 trial，重名时附上 trial 编号末尾几位以便区分
        name = names[i] + (f" ({t.split('/')[2][-6:]})" if names.count(names[i]) > 1 else "")
        lines.append(f"| {name} | " + " | ".join(str(result["per_game"][c][i]) for c in configs) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="alfworld_compare 的结果目录，每个目录算一轮")
    p.add_argument("--out", default=None, help="把汇总写成 Markdown 文件")
    args = p.parse_args()
    text = render(analyze(load_runs([Path(r) for r in args.runs])))
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
