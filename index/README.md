# Trie 和 KNN 使用说明

这两个模块由梁峻铭负责，接口沿用项目架构文档。项目兼容 Python 3.10+，三人协作建议使用 Python 3.12。

2026-11-02 对接更新：已确认使用硅基流动 `Qwen/Qwen3-Embedding-8B`（4096 维），在线 Embedder 已实现。KNN 不固定维度，无需为旧文档保留 384 维限制。合并与规则验证的已确认策略见[对接注意事项](../对接注意事项：Python、Embedding与规则验证.md)。本文检索示例仍使用三维假向量，方便手工检查结果。

## 安装与测试

在仓库根目录运行（已经有 `.venv` 就跳过创建）：

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -v
```

Trie 只用 Python 标准库；KNN 依赖 NumPy。测试不下载模型，不调用 API。

## 先看一个例子

在仓库根目录启动 Python，执行：

```python
from types import SimpleNamespace
from index.trie import Trie
from index.knn import CosineKNN

# 演示数据，实际对接时直接换成 A 的 MemoryEntry。
entries = [
    SimpleNamespace(entry_id=1, embedding=[1, 0, 0], keywords=["discount"]),
    SimpleNamespace(entry_id=2, embedding=[0.8, 0.6, 0], keywords=["discounted"]),
    SimpleNamespace(entry_id=3, embedding=[0, 1, 0], keywords=["speed"]),
]

trie = Trie()
knn = CosineKNN()
for entry in entries:
    knn.insert(entry)
    for word in entry.keywords:
        trie.insert(word, entry.entry_id)

print(trie.search("discount"))          # {1}
print(trie.prefix_search("discount"))   # {1, 2}
print(knn.knn([1, 0, 0], k=2))         # [(1, 1.0), (2, 0.8)]

# A 的 MemorySystem 删除条目时，需要同步清理两种索引。
knn.remove(entries[0].entry_id)
for word in entries[0].keywords:
    trie.remove(word, entries[0].entry_id)
```

## 对接约定

| 模块 | 行为 |
| --- | --- |
| Trie | 精确匹配原字符串，区分大小写。关键词清洗由调用方统一完成。 |
| Trie 插入 | 空词报错；同一词可以有多个 ID，重复插入同一关联没有影响。 |
| Trie 查询 | 返回 `set[int]`；查不到返回空集合。空前缀返回全部 ID，空词精确查询返回空集合。 |
| Trie 删除 | 仅移除指定词和 ID 的关联，不影响其他词；不存在时不报错。 |
| KNN 插入 | 只读取 `entry_id: int` 和 `embedding`；同 ID 再插入会更新向量。 |
| KNN 向量 | 内部复制并归一化；首次插入确定维度，不固定为 384。拒绝零向量、非有限值、非一维及维度不一致的向量。删空后仍保留原维度。 |
| KNN 查询 | 返回 `list[tuple[int, float]]`，相似度降序，同分时 ID 升序；`k=0` 或空索引返回空列表，`k` 超过总数就返回全部。负数或非整数 `k` 报错。 |
| KNN 删除 | 不存在时不报错；增删后会在下次查询重建矩阵。 |

检索返回的都是 ID，不返回完整记忆。A 根据 ID 取条目，并与哈希表、图的结果合并。
更新条目的关键词时，A 应先移除旧关键词关联，再插入新关键词关联。
这两个组件不会自动区分环境、任务类型或经验/规则，筛选策略由 MemorySystem 决定。
目前仓库没有 MemorySystem，因此这里只完成可独立运行的索引，尚未接入四路检索。

## 复杂度（报告可参考）

- Trie 插入、删除：O(m)，m 为词长。
- Trie 精确查询：O(m + r)，r 为返回 ID 数，包含复制结果的成本。
- Trie 前缀查询：O(p + v + a)，p 为前缀长度，v 为匹配子树节点数，a 为遍历到的 ID 关联总数。
- KNN 插入或更新：O(d)，d 为向量维度；删除平均 O(1)。
- KNN 查询：矩阵乘法 O(nd)，当前用完整排序选结果 O(n log n)，适用于文档中几千条记忆的规模。
- 增删后的第一次 KNN 查询额外重建缓存：O(nd + n log n)。向量及矩阵空间 O(nd)。

后续接入 Embedder 后，把示例中的手写向量换成模型生成的向量即可。

## 在线 Embedder 与密钥

密钥由运行者在自己的终端设置，无需发到聊天中。以下适用于 macOS zsh，输入不会显示：

```zsh
read -rs 'SILICONFLOW_API_KEY?请输入硅基流动 API Key：'
export SILICONFLOW_API_KEY
```

在同一个终端启动 Python 后：

```python
from index.embedder import Embedder

embedder = Embedder()  # 默认 8B、4096 维，调用此构造函数不会发请求
vectors = embedder.embed(["A math question", "Another math question"])
print(len(vectors), len(vectors[0]))  # 2 4096
print(embedder.usage())              # 请求次数、token 数、耗时等，不含密钥
```

该示例会真实请求 API；单元测试则完全模拟响应。当前尚未完成真实 API 请求验证。
环境变量只对当前终端及其后续子进程有效，不自动读取 `.env`。

对接 A 时，统一由 MemorySystem 创建和调用 Embedder：

```python
embedder = Embedder(model_name=cfg.EMBED_MODEL, dimensions=cfg.EMBED_DIM)
# 任务缓存由 A 管理，缓存键至少为：
key = (embedder.cache_key, task.text)
```

Embedder 保持输入顺序、校验响应并归一化，不保存任务缓存。分批中任何一个请求失败，整个 `embed()` 抛出 `EmbeddingError`，不会返回不完整的结果；成功批次的调用用量仍保留在统计中。当前不自动重试，请调用方显式处理异常。
