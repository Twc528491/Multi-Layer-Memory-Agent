"""默认离线演示；--online 才调用已确认的 embedding API。"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import time
from types import SimpleNamespace

import numpy as np

from index.embedder import Embedder, EmbeddingError
from index.knn import CosineKNN
from index.trie import Trie


# 人工编写的开发样例，不是 ALFWorld 数据集，也不是正式 E5 评测。
EXPERIENCES = [
    ("heat|apple", "Heat an apple with the microwave, then put it on the table.",
     ["apple", "microwave", "table"]),
    ("heat|apple", "Find an apple, heat it in a microwave and place it on a countertop.",
     ["apple", "microwave", "countertop"]),
    ("cool|apple", "Cool an apple in the fridge and put it on the table.",
     ["apple", "fridge", "table"]),
    ("clean|plate", "Wash a plate using the sink and place it on the countertop.",
     ["plate", "sink", "countertop"]),
    ("pick|mug", "Pick up a mug and put it on a shelf.", ["mug", "shelf"]),
    ("look|book", "Hold a book and examine it under a desk lamp.", ["book", "lamp"]),
]
QUERY = "Warm an apple in the microwave before putting it on the table."


def run_check(*, online: bool = False, repeat: int = 1) -> dict:
    if type(repeat) is not int or repeat < 1:
        raise ValueError("repeat must be a positive integer")
    embedder = Embedder() if online else None
    timings = []
    vectors = None
    texts = [item[1] for item in EXPERIENCES] + [QUERY]
    for _ in range(repeat):
        start = time.perf_counter()
        if online:
            vectors = embedder.embed(texts)
        else:
            # 手工向量只检查数据流，不能用于比较 embedding 模型效果。
            vectors = [[1, 0, 0], [0.8, 0.6, 0], [0, 1, 0],
                       [0, 0, 1], [0, -1, 0], [-1, 0, 0], [1, 0, 0]]
        timings.append((time.perf_counter() - start) * 1000)
    matrix = np.asarray(vectors, dtype=np.float64)
    if not np.allclose(np.linalg.norm(matrix, axis=1), 1.0):
        raise ValueError("check received vectors that are not normalized")
    index = CosineKNN()
    trie = Trie()
    for entry_id, (task_type, text, keywords) in enumerate(EXPERIENCES, 1):
        index.insert(SimpleNamespace(entry_id=entry_id, embedding=vectors[entry_id - 1]))
        for keyword in keywords:
            trie.insert(keyword, entry_id)
    start = time.perf_counter()
    neighbors = index.knn(vectors[-1], k=3)
    knn_ms = (time.perf_counter() - start) * 1000
    return {
        "mode": "online_api" if online else "offline_handwritten_vectors",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "formal_evaluation": False,
        "dataset": "six_handwritten_development_examples",
        "embedding_identity": list(embedder.cache_key) if online else None,
        "dimensions": matrix.shape[1],
        "repeat": repeat,
        "texts_per_repeat": len(texts),
        "embedding_batch_ms": timings if online else None,
        "mean_embedding_batch_ms": statistics.mean(timings) if online else None,
        "knn_ms": knn_ms,
        "query": QUERY,
        "neighbors": [
            {"entry_id": entry_id, "similarity": score,
             "task_type": EXPERIENCES[entry_id - 1][0],
             "text": EXPERIENCES[entry_id - 1][1]}
            for entry_id, score in neighbors
        ],
        "keyword_exact_apple": sorted(trie.search("apple")),
        "keyword_prefix_count": sorted(trie.prefix_search("count")),
        "usage": embedder.usage() if online else None,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--online", action="store_true", help="真实调用 API，需要配置密钥")
    parser.add_argument("--repeat", type=int, default=1,
                        help="批量编码重复次数；在线模式每次会重新请求并产生用量")
    parser.add_argument("--out", type=Path, help="保存 JSON 报告，不保存密钥或完整向量")
    args = parser.parse_args(argv)
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    try:
        report = run_check(online=args.online, repeat=args.repeat)
    except (EmbeddingError, ValueError) as exc:
        parser.exit(1, f"检查失败：{exc}\n")
    output = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(output + "\n", encoding="utf-8")
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
