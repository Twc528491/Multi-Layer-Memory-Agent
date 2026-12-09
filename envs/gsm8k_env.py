"""GSM8K 环境（2.1）：题目加载、答案解析与判分、题型分类、关键词提取。

数据来源：OpenAI grade-school-math（MIT 许可），https://github.com/openai/grade-school-math
下载：python -m envs.gsm8k_env download
"""
from __future__ import annotations

import json
import random
import re
import sys
import urllib.request

import config
from envs.base import StepResult, Task, TaskEnv

DATA_URL = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/{split}.jsonl"
GSM8K_DIR = config.DATA_DIR / "gsm8k"
SPLITS = ("train", "test")

# ---------- 答案解析 ----------

_NUM = r"-?\$?\s*\d[\d,]*(?:\.\d+)?|-?\$?\s*\.\d+"
_STRICT_RE = re.compile(r"####\s*(" + _NUM + ")")
_NUM_RE = re.compile(_NUM)


def _to_float(s: str) -> float | None:
    s = s.replace("$", "").replace(",", "").replace(" ", "")
    try:
        return float(s)
    except ValueError:
        return None


def extract_answer(text: str) -> tuple[float | None, bool]:
    """返回 (数值, 是否按 "#### 数字" 格式解析成功)。

    格式不对时退回取全文最后一个数字；2.4 试跑统计严格格式的成功率。
    """
    strict = _STRICT_RE.findall(text)
    if strict:
        return _to_float(strict[-1]), True
    nums = _NUM_RE.findall(text)
    return (_to_float(nums[-1]) if nums else None), False


def gold_answer(answer_field: str) -> float:
    return _to_float(answer_field.split("####")[-1].strip())


def answers_match(pred: float | None, gold: float) -> bool:
    return pred is not None and abs(pred - gold) < 1e-4


# ---------- 题型分类（4.3）：8 类，按优先级匹配，判断不了的归入 other ----------

TASK_TYPES = ["geometry", "travel", "work", "percent", "ratio", "time", "money", "other"]
# 几何、行程、工程、百分比、比例、时间、金钱、其他
_TYPE_RULES: list[tuple[str, re.Pattern]] = [
    ("geometry", re.compile(
        r"\b(area|perimeter|rectangle|rectangular|triangle|circle|radius|diameter|volume|"
        r"square (feet|foot|meters?|inch(es)?|yards?|miles?))\b")),
    ("travel", re.compile(
        r"\b(mph|km/h|speed|miles per hour|kilometers per hour|drives?|drove|driving|"
        r"travels?|traveled|distance|walks? at|runs? at)\b")),
    ("work", re.compile(
        r"\b(fill|fills|filled|filling|pump|pumps|tank|drain|drains|leak|leaks|assemble|"
        r"working together|work together|to finish the|to complete the)\b")),
    ("percent", re.compile(r"%|\bpercent")),
    ("ratio", re.compile(
        r"\b(ratio|proportion|fraction|times as (many|much|long|old|fast)|"
        r"twice as|half as|thrice as)\b")),
    ("time", re.compile(
        r"\b(how long|what time|how many (hours|minutes|seconds|days|weeks|months|years))\b|"
        r"\b(a\.m\.|p\.m\.|o'clock)")),
    ("money", re.compile(
        r"\$|\b(dollars?|cents?|cost|costs|price|pay|pays|paid|earn|earns|earned|"
        r"spend|spends|spent|profit|sell|sells|sold|buy|buys|bought)\b")),
]


def classify(question: str) -> str:
    q = question.lower()
    for name, pattern in _TYPE_RULES:
        if pattern.search(q):
            return name
    return "other"


# ---------- 关键词（4.6）：概念词，值为规范形式，供 Trie 检索 ----------

_KEYWORD_RULES: dict[str, re.Pattern] = {k: re.compile(p) for k, p in {
    "percent": r"%|\bpercent",
    "discount": r"\bdiscount",
    "profit": r"\bprofit",
    "interest": r"\binterest\b",
    "tax": r"\btax(es)?\b",
    "tip": r"\btips?\b",
    "ratio": r"\bratio",
    "fraction": r"\bfraction",
    "average": r"\baverage|\bmean\b",
    "speed": r"\bspeed|\bmph\b|\bper hour\b",
    "distance": r"\bdistance|\bmiles?\b|\bkilometers?\b",
    "price": r"\bprice|\bcosts?\b",
    "wage": r"\bwage|\bsalary|\bhourly\b",
    "area": r"\barea\b",
    "perimeter": r"\bperimeter",
    "volume": r"\bvolume\b",
    "rectangle": r"\brectang",
    "circle": r"\bcircle|\bradius|\bdiameter",
    "triangle": r"\btriang",
    "twice": r"\btwice\b|\bdouble",
    "half": r"\bhalf\b|\bhalves\b",
    "triple": r"\btriple|\bthrice\b",
    "remain": r"\bremain|\bleft over\b|\bleftover",
    "share": r"\bshare|\bsplit\b|\bequally\b",
    "age": r"\byears old\b|\bage\b|\bolder\b|\byounger\b",
    "rate": r"\brate\b",
}.items()}


def extract_keywords(question: str) -> list[str]:
    q = question.lower()
    return [k for k, p in _KEYWORD_RULES.items() if p.search(q)]


# ---------- 环境 ----------

def load_split(split: str) -> list[dict]:
    path = GSM8K_DIR / f"{split}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} 不存在，先运行 python -m envs.gsm8k_env download")
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


class GSM8KEnv(TaskEnv):
    name = "gsm8k"

    def __init__(self, data: dict[str, list[dict]] | None = None):
        """data 可直接传入 {"train": [...], "test": [...]}，测试时用；默认从磁盘读取。"""
        self._data = data if data is not None else {s: load_split(s) for s in SPLITS}
        self._current: dict | None = None

    def describe(self) -> str:
        return "Grade-school math word problems; the answer is a single number."

    def _record(self, task_id: str) -> dict:
        split, idx = task_id.rsplit("-", 1)
        return self._data[split][int(idx)]

    def reset(self, task_id: str) -> Task:
        self._current = self._record(task_id)
        q = self._current["question"]
        return Task(task_id=task_id, text=q, task_type=classify(q),
                    keywords=extract_keywords(q), meta={"split": task_id.rsplit("-", 1)[0]})

    def check(self, answer: str) -> bool:
        pred, _ = extract_answer(answer)
        return answers_match(pred, gold_answer(self._current["answer"]))

    def step(self, action: str) -> StepResult:
        ok = self.check(action)
        return StepResult(obs="correct" if ok else "wrong", done=True, success=ok)

    def solution(self, task_id: str) -> str:
        """标准解答，改写成提示词要求的 "#### 数字" 结尾；只供"固定例题"对照组使用。"""
        ans = self._record(task_id)["answer"]
        body, final = ans.rsplit("####", 1)
        body = re.sub(r"<<[^>]*>>", "", body).strip()   # 去掉计算器标注 <<2*3=6>>
        return f"{body}\n#### {final.strip()}"

    # ---------- 任务顺序（2.1） ----------

    def test_ids(self, n: int | None = config.GSM8K_TEST_SIZE, seed: int = config.SEED) -> list[str]:
        """固定的测试题；n=None 时返回全部 1319 题。"""
        ids = [f"test-{i}" for i in range(len(self._data["test"]))]
        if n is None or n >= len(ids):
            return ids
        return sorted(random.Random(seed).sample(ids, n), key=lambda t: int(t.split("-")[1]))

    def stream_ids(self, n: int = config.GSM8K_STREAM_SIZE, seed: int = config.SEED) -> list[str]:
        """经验流：训练集按种子打乱后取前 n 题，剔除与测试集题面相同的题。"""
        test_texts = {_normalize(r["question"]) for r in self._data["test"]}
        ids = [f"train-{i}" for i, r in enumerate(self._data["train"])
               if _normalize(r["question"]) not in test_texts]
        random.Random(seed).shuffle(ids)
        return ids[:n]


def download_data() -> None:
    GSM8K_DIR.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        dest = GSM8K_DIR / f"{split}.jsonl"
        print(f"下载 {split} -> {dest}")
        urllib.request.urlretrieve(DATA_URL.format(split=split), dest)
    print({s: len(load_split(s)) for s in SPLITS})


if __name__ == "__main__":
    if sys.argv[1:] == ["download"]:
        download_data()
    else:
        print("用法：python -m envs.gsm8k_env download")
