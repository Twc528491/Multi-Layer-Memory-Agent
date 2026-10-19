"""MetricsTracker：逐行写 tasks.csv、consolidation.csv（8.3），导出学习曲线。负责：C

每条记录立即写盘，实验中途中断也不会丢失已跑完的结果。
"""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

TASK_FIELDS = ["task_id", "env", "phase", "config", "model", "checkpoint", "success", "outcome",
               "attempts", "steps", "invalid", "repeats", "tokens", "ms", "memory_size", "retrieved_ids",
               "parsed_strict"]
CONSOLIDATION_FIELDS = ["iteration", "before", "merged", "new_rules", "rejected_rules", "pruned", "after"]


def _append_row(path: Path, fields: list[str], row: dict) -> None:
    new = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def accuracy_with_ci(successes: int, n: int) -> tuple[float, float]:
    """准确率及 95% 置信区间半宽（正态近似）。"""
    if n == 0:
        return 0.0, 0.0
    p = successes / n
    return p, 1.96 * math.sqrt(p * (1 - p) / n)


class MetricsTracker:
    def __init__(self, out_dir: str | Path, config_name: str, model: str):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.config_name = config_name
        self.model = model
        self.checkpoint = 0           # 已经历的任务数，由实验脚本更新

    def log_task(self, result) -> None:
        row = asdict(result)
        row.update(config=self.config_name, model=self.model, checkpoint=self.checkpoint,
                   success=int(result.success), parsed_strict=int(result.parsed_strict),
                   retrieved_ids=" ".join(map(str, result.retrieved_ids)))
        _append_row(self.out_dir / "tasks.csv", TASK_FIELDS, row)

    def log_consolidation(self, report) -> None:
        _append_row(self.out_dir / "consolidation.csv", CONSOLIDATION_FIELDS, asdict(report))

    def export(self, out_dir: str | Path | None = None) -> list[dict]:
        """按 (phase, checkpoint) 汇总测试准确率，写出 curve.csv 和 curve.json。"""
        out = Path(out_dir) if out_dir else self.out_dir
        groups: dict[tuple[str, int], list[int]] = defaultdict(list)
        with (self.out_dir / "tasks.csv").open(encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                if r["phase"] != "experience":
                    groups[(r["phase"], int(r["checkpoint"]))].append(int(r["success"]))
        curve = []
        for (phase, cp), xs in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1])):
            acc, ci = accuracy_with_ci(sum(xs), len(xs))
            curve.append({"config": self.config_name, "model": self.model, "phase": phase,
                          "checkpoint": cp, "n": len(xs), "accuracy": round(acc, 4),
                          "ci95": round(ci, 4)})
        if curve:
            with (out / "curve.csv").open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(curve[0]))
                w.writeheader()
                w.writerows(curve)
        (out / "curve.json").write_text(json.dumps(curve, ensure_ascii=False, indent=2), encoding="utf-8")
        return curve
