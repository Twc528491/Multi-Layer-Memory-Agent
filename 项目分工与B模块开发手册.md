# 项目分工与 B 模块开发手册

> 本文保留 B 在 2026-11-02 交付时的进度记录。2026-12-01 的本地 A/B/C 接入、来源留痕修正及 pending 状态持久化见 [ABC 集成说明](docs/ABC集成说明.md)。

更新：2026-11-02 · B：梁峻铭 · 开发分支：`trie和KNN`

本文合并原来的分工简明版、对接注意事项、B 模块使用说明和联调清单。以后这些内容统一在这里维护。**只想了解现在该做什么，先读前三节即可。**

- [项目目标与分工](#项目目标与分工)
- [当前进度](#当前进度)
- [下一步与队友对接什么](#下一步与队友对接什么)
- [本机运行与 API 配置](#本机运行与-api-配置)
- [A 与 B 的存储接口](#a-与-b-的存储接口)
- [B 与 C 的规则验证接口](#b-与-c-的规则验证接口)
- [B 模块接口与示例](#b-模块接口与示例)
- [复杂度与验证范围](#复杂度与验证范围)
- [文档来源与更新方式](#文档来源与更新方式)

## 项目目标与分工

做一个会“记住经验”的 AI：任务结束后存下做法和教训，下次找出相关经验给模型参考，观察成功率是否提高。模型本身不训练。

**当前只做 ALFWorld 文字家务任务，GSM8K 主线已经取消。** B 的组件仍然通用，代码中不判断具体环境；使用通用假数据测试不代表恢复 GSM8K 实验。

| 成员 | 简单理解 | 负责内容 | 目录 |
| --- | --- | --- | --- |
| A：王梓超 | 存好记忆、统一管理 | MemoryEntry、工作栈、哈希表、图、MemorySystem 总入口 | `memory/` |
| B：梁峻铭（你） | 找出有用记忆、整理旧记忆 | Embedder、KNN、Trie、堆调度、合并候选、规则总结与验证策略、剪枝 | `index/` |
| C：蔡良语 | 让 AI 做任务、检验效果 | 环境、模型调用、提示词、Agent 循环、验证执行、实验与出图 | `envs/`、`llm/`、`agent/`、`experiments/` |

一局任务的流程：**C 提供任务 → A 调 B 的工具检索记忆 → C 让模型执行动作并判定结果 → A 保存经验 → 定期调用 B 的巩固器整理记忆。**

两个边界：B 提供检索工具，A 合并四路检索结果；B 决定规则是否保留，C 执行实际任务验证。测试阶段只读记忆，不学习测试任务。

## 当前进度

| B 的工作 | 状态 |
| --- | --- |
| Trie | 已实现精确/前缀查询、插入删除和共享路径保护 |
| CosineKNN | 已实现余弦排序、同 ID 更新、删除、归一化与缓存重建 |
| 在线 Embedder | 已实现分批请求、响应检查、归一化、缓存标识和用量统计；真实 API 请求待测 |
| Consolidator | 已串起合并、类别大顶堆、总结与验证、衰减、小顶堆剪枝、报告 |
| 巩固计数 | 支持导出/恢复；需配合同一份记忆快照使用 |
| 开发工具 | 默认离线演示、显式在线检查与批量测速 |
| 测试 | Python 3.12.14 / NumPy 2.3.5 下 65 项测试通过；API、存储和环境使用模拟或测试替身 |

**尚未完成真实 API 请求、A/C 联调或正式 ALFWorld 实验。** 本手册与已实现的 B 模块随当前提交交付，具体版本以 `trie和KNN` 的 Git 记录为准。

已核对的队友版本：

- A：`feat/memory-a` / `8b605f6`，已有工作栈和《接口约定》，MemorySystem 仍是接口桩。
- C：`feat/skeleton-c` / `226a0cf`，已有 ALFWorld 环境与 Agent；ALFWorld 规则验证尚未实现。

以上是核对时的快照，不表示远程分支之后没有更新。C 当前主要使用临时 ListMemory，不能把它等同于完整记忆系统。

## 下一步与队友对接什么

| 负责人 | 下一步 |
| --- | --- |
| A | 实现并上传 merge、merged_task_ids、get、add_rule、remove、decay_relevance 等公开方法；统一调用 Embedder 并缓存；支持从经验反向查 derived_from 规则 |
| C | 按已确认方案保留 validate_rule 兼容入口，并提供底层 ALFWorld evaluate_rule；保证独立验证环境、固定检索快照、训练来源和只读 |
| 三人 | 公共配置同步为在线 8B、4096 维；确认被测模型对应的总结输入预算；集成时保留各成员真实实现，避免被骨架桩覆盖 |
| B | 配好密钥后做真实 API 检查；拿到真实训练数据后检查阈值、检索质量及正式 E5；补充实际联调结果 |

联调顺序：**保存经验 → 检索 → 合并 → 验证候选规则 → 规则入库 → 从图找到规则 → 剪枝 → 检查索引一致与测试只读。**

具体分五步推进：

1. **上传并固定版本**：B 推送 trie和KNN，A、C 上传各自实现，记录这三份代码的提交号。接口文档通过不等于接口代码已经上传。
2. **在专门的集成分支合并**：三人指定一人整合，不直接改 main。队友骨架中也有 index 文件，解决冲突时保留 B 的实际实现，不能用整目录覆盖。公共配置统一为 8B、4096 维，巩固器仍走 validator 兼容入口。
3. **先离线核对接口**：用假模型和假验证器连接真实 MemorySystem，运行各成员测试，检查增删、merge 留痕、规则不进经验索引、图反向查询和异常待重试。
4. **再小规模真实运行**：配置密钥，先跑一局真实训练任务；再用少量同类训练任务触发一次巩固，核对真实验证、规则入库和统计。冻结后重做评估，确认 entries、索引、命中次数和 relevance 均未改变。
5. **最后扩大实验**：小流程通过后再跑学习曲线、消融、阈值和检索质量检查；记录问题并修改负责模块，集成验证通过后再共同决定合入 main。

本轮获取远程后，A 的 MemorySystem 与 C 的 ALFWorld validator 仍未实现，因此可以先交付 B 版本、准备集成，暂不能把当前骨架合起来就称为端到端联调通过。

LSH 是可选加分项，基础联调完成后再考虑。

## 本机运行与 API 配置

### Python 与安装

项目兼容目标为 Python 3.10+，三人建议统一 Python 3.12，补丁版本不必相同。队友反馈使用 3.12.15，本机当前测试使用 3.12.14。

本机已准备 `.venv312`，复用应用附带的运行时包，旧 `.venv` 未覆盖。虚拟环境不上传 GitHub，其他成员不要复制此目录，在仓库根目录自行创建：

```bash
python3.12 -m venv .venv312
.venv312/bin/python -m pip install -r requirements.txt
```

已有环境先运行 `.venv312/bin/python --version` 确认，不需要重复创建。当前 B 的依赖为 NumPy；Trie、测试框架和 HTTP 请求使用标准库。

### 已确认的 embedding 配置

| 配置 | 值 |
| --- | --- |
| 服务商 | 硅基流动 |
| 请求接口 | `https://api.siliconflow.cn/v1/embeddings` |
| 模型 | `Qwen/Qwen3-Embedding-8B`，纯文本版 |
| 维度 | 4096，暂不降维 |
| 密钥环境变量 | `SILICONFLOW_API_KEY` |
| 实现默认值 | 每批 16 条、超时 30 秒，构造时可调整；并非平台限额 |

旧文档的本地 bge-small / 384 维已经被上述已确认配置替代，不要截取前 384 维来兼容旧说明。模型选择参考 [Qwen 官方说明](https://huggingface.co/Qwen/Qwen3-Embedding-8B)，请求格式参考[硅基流动官方接口](https://api-docs.siliconflow.cn/docs/api/embeddings-post)，资料于 2026-11-02 核对。尚未核对账号实际价格、限流或请求延迟。

### 密钥与执行命令

不需要把 API Key 发到聊天里或写进代码。macOS zsh 可运行以下命令，输入不会显示：

```zsh
read -rs 'SILICONFLOW_API_KEY?请输入硅基流动 API Key：'
export SILICONFLOW_API_KEY
```

随后在**同一个终端**启动程序。设置只对当前终端及后续子进程有效，已启动的其他进程不会自动获得密钥；代码不自动读取 `.env`。

以下命令都在仓库根目录运行：

```bash
# 全部测试：不请求真实 API
.venv312/bin/python -m unittest discover -s tests -v

# 手写向量演示：不访问网络
.venv312/bin/python -m scripts.check_embedding

# 只演示巩固流程的测试：存储、模型和验证都是测试替身
.venv312/bin/python -m unittest discover -s tests -p test_consolidation_flow.py -v

# 配好密钥后，显式调用真实 API
.venv312/bin/python -m scripts.check_embedding --online --out reports/b/embedding-check.json

# 可选测速：重新编码 3 次，每次都会产生 API 用量
.venv312/bin/python -m scripts.check_embedding --online --repeat 3 --out reports/b/embedding-timing.json
```

检查工具每次编码 7 条人工文本，报告标明离线/在线模式，记录维度、批量请求耗时、用量和前三条检索结果，不保存密钥或完整向量。失败返回非零退出码，不写新的成功报告。样例不是 ALFWorld 正式数据，不能当作正式 E5 成绩或模型效果证据。

## A 与 B 的存储接口

### Embedding 统一由 A 调用

B 提供 `Embedder`，C 只提供 `Task.text`；C 和 KNN 都不直接生成向量。沿用构造方式 `MemorySystem(embedder, summarizer, cfg)`：

| A 的入口 | 约定 |
| --- | --- |
| `retrieve(task)` | 生成任务向量并缓存 |
| `end_task(...)` | 复用该任务向量，不重复计算 |
| `add_rule(...)` | 为规则文本生成向量 |

缓存键为 `(embedder.cache_key, task.text)`；cache_key 包含接口、模型、维度和编码版本。当前编码使用原始文本，不自动增加查询指令。更换模型、维度或编码方式后要重算向量、重建索引，不能混用，即使维度相同也不行。

A 负责缓存，B 负责请求、校验、归一化和统计。请求失败明确抛出 `EmbeddingError`，不返回零向量、替代模型结果或不完整批次，也不自动重试；已成功批次的用量仍保留在 usage 中。

### 合并条件和字段处理

同一个 env、相同细分类 task_type、余弦相似度 ≥ 0.97、outcome 同号时才合并。成功和失败不混合，+0.6 和 +1 可以合并。零分不属于正常 ALFWorld 经验，若出现则单独分组。0.97 与图边阈值 0.8 都是待真实分布检验的初值。

B 选重要性最高的 keep；同分选更新的，再同分按 ID 升序。每个 drop 必须与 keep 直接达到阈值，不采用相似链传递合并。

| 字段 | A 的 merge 处理 |
| --- | --- |
| 题目、向量、做法及其余字段 | 保留 keep 的 |
| access_count | 求和 |
| relevance | 取最大 |
| outcome | 取绝对值较大的那个 |
| created_at | 保留 keep 的，不保证是最早出现的时间 |
| reflection | 去重后以 `；` 拼接，仍是字符串 |

**B 只调用 `system.merge(keep_id, drop_ids)`。图转接和索引同步全由 A 完成；B 不再对 drop ID 调 remove，也不自行操作索引。**普通低价值剪枝仍由 B 调 `system.remove(entry_id)`。

### 来源留痕与规则入库

- 合并后只保留 keep_id 这一条活记录。entry_id 应全局唯一，A 不能用当前条目数分配新 ID。
- 经验的 source_ids：被并入的经验 ID；规则的 source_ids：生成规则的来源经验 ID。必须按 kind 区分。这修订了原架构“经验 source_ids 为空”的约定。
- `merged_task_ids(keep_id) -> list[str]` 返回合并来源任务；跨多次合并应保留历史。
- `get(entry_id)` 对已删除或不存在的条目返回 None，B 必须判空。
- 验证通过后，B 才调用 `add_rule(text, task_type, source_ids)`。A 负责规则向量、尚存来源平均 outcome、写 entries 和建立 `rule → experience` 的 derived_from 边，不重复验证。
- **规则不进入 Trie、KNN、哈希表，只存 entries 和图。**从经验检索规则时，A 要支持 derived_from 的反向关联。
- add_rule 的来源若部分消失，只按尚存来源取平均；一条不剩时，A 按约定取 outcome=0.0 并记警告。B 正常流程会先过滤失效来源；若验证后全部消失，则不新建无来源规则。
- remove 要容忍条目不在某些索引里，并同步清理 entries、哈希表、图、KNN、Trie。

### 工作栈和只读约束

栈容量由 `config.ALFWORLD_MAX_STEPS`（50）提供，MemorySystem 构造时传入；不新增 WORKING_STACK_CAPACITY。满栈静默丢最旧记录，C 限制每局最多 50 步，A 的栈不判断环境。

`retrieve()` 返回去重排序后的 `Retrieval(experiences, rules, hints)`，遵守 USE_TRIE、USE_GRAPH_HOP、USE_RULES 开关。仅在 begin_task 与 end_task 之间、且未冻结时记录学习命中。`freeze(True)` 后检索仍可用，不更新 relevance/access_count，也不能触发巩固等写入。冻结后 end_task 返回 None 的口径仍待 A、C 最终确认。

## B 与 C 的规则验证接口

### 总结与执行分工

B 组织总结提示词，调用 C 的客户端；主实验由被测模型自己总结，不换成更强模型：

```python
rule_text = llm.chat(messages, max_tokens=256, tag="summarize")
```

C 已确认提供单任务评估能力，并在上层保留 validate_rule 兼容入口；这两项约定不代表其远程代码已经更新：

```python
def evaluate_rule(self, task_id: str, rule_text: str | None = None) -> bool:
    """独立重做训练来源任务；None 表示不加本次候选规则。"""
```

**正式集成继续调用 `run(system, iteration, llm, env_desc, validator)`，validator 为 C 的 validate_rule，不要求 A 改动巩固器调用方式。** C 的包装器分别调用 `evaluate_rule(task_id, None)` 和 `evaluate_rule(task_id, rule_text)`。None 不表示移除原有规则；两次都保留相同的原有经验、原有规则和配置。

B 已实现的显式 evaluator 参数仍可用于独立测试，不替代这次确认的正式入口，也不应与 validator 同时传入。正式的验证分工为：B 生成候选、准备来源并调用 validator，C 包装器执行对照并返回 bool，B 再决定调用 add_rule 或计入淘汰。

### 已确认的验证策略

1. 最多 5 个来源任务，按 task_id 去重；不足 5 个全用，超过则按种子与巩固轮次确定性抽样，尽量覆盖成功和失败两类。B 已传入选好的至多 5 个任务副本，C 再去重、限量，不另行换成白名单外的任务。
2. 每题带/不带候选规则各执行一次。C 每次使用独立验证环境，从头开局并清空局内工作记忆，每局最多 50 步，不打断正在执行的环境。
3. 带规则后的总成功数不低于基线则通过初筛，下降则拒绝；不是要求每题都成功。
4. C 校验 task_id 属于训练划分，非法来源抛 ValueError，并优先限制在本次 sources 的任务白名单内。使用固定检索快照进行公平对照；不写经验、不更新命中次数或 relevance、不增加关系、不反思、不巩固。工作记忆只在本次重做中临时更新，不把前一次轨迹带进下一次。
5. 网络、环境和解析流程异常均向上传递，不能算作 False；只有正常执行后任务失败或步数耗尽才返回 False。validate_rule 的来源为空时抛异常，不能以“0 比 0”默认通过。输出波动明显时，再协调重复次数并记录策略变化。

### B 的异常与待重试记录

验证异常、无可用来源或来源在验证后全部失效时，B 记录 `pending_retry`，保留异常向上传递：不调用 add_rule、不增加 rejected_rules，也不把对应新经验标记为已总结。本轮不会继续执行后面的衰减和剪枝，此前成功的 merge 不自动回滚。

`consolidator.pending_validations()` 可读取待重试类别及轮次、来源 ID、任务 ID、异常类型的副本；日志也记录状态，不记录异常原文或模型文本。该状态用于诊断，不自动发起重试、不在后台调用 API，也不包含在 export_state 的已总结计数中。持久日志如有需要由调用方保存。

只有 validator 正常返回 False 才计作规则淘汰；正常返回 True 且存在可用来源后才调用 add_rule。待重试类别在后续得到明确验证结果时移除其待重试记录。

### 兼容入口的数据语义

B 也支持 C 的 `validate_rule(rule_text, sources) -> bool`。传入 sources 是最多 5 个任务对应的经验副本：task_id 是原始训练任务，entry_id 仍是存活代表 ID，因此多个副本可能有相同 entry_id。不能按 entry_id 去重验证任务，也不能把副本存回记忆库。

最新确认保留的兼容入口由 C 包装器给出最终 bool；现有显式 evaluator 测试路径由 B 比较成功数。此前核对的 C 分支只实现了 GSM8K validator，**不能据此认为最新 ALFWorld 约定已实现，也不能因此跳过验证直接存规则。**真实联调需等待 C 对应代码。

## B 模块接口与示例

### Trie 和 KNN

| 模块 | 行为 |
| --- | --- |
| Trie.insert(word, id) | 非空词，同一词可关联多个 ID；重复插入不重复计数 |
| Trie.search(word) | 精确匹配，返回集合副本；空词/不存在返回空集合 |
| Trie.prefix_search(prefix) | 合并此前缀下的 ID；空前缀返回全部 ID |
| Trie.remove(word, id) | 只移除指定关联，不破坏共享路径；不存在不报错 |
| KNN.insert(entry) | 只读 entry_id 与 embedding；同 ID 更新，内部复制并归一化 |
| KNN.knn(vec, k) | 返回 `(ID, 相似度)` 列表，分数降序、同分 ID 升序 |
| KNN.remove(id) | 不存在不报错；增删后下次查询重建矩阵 |

Trie 按原字符串区分大小写和空格，清洗交给调用方。KNN 首次插入确定维度，删空后仍保留；拒绝零向量、非有限值、非一维及维度不一致的向量。k=0 或空索引返回空列表，k 超过总数返回已有条目；负数或非整数 k 报错。

两者返回 ID，A 再取完整记忆并组合检索。更新关键词时，A 先删除旧关联再插入新关联。下面用三维假向量，不发 API 请求：

```python
from types import SimpleNamespace
from index.trie import Trie
from index.knn import CosineKNN

trie, knn = Trie(), CosineKNN()
for entry_id, word, vector in [(1, "countertop 1", [1, 0, 0]),
                               (2, "countertop 2", [0.8, 0.6, 0])]:
    trie.insert(word, entry_id)
    knn.insert(SimpleNamespace(entry_id=entry_id, embedding=vector))
print(trie.prefix_search("count"))  # {1, 2}
print(knn.knn([1, 0, 0], k=2))      # [(1, 1.0), (2, 0.8)]
```

### Embedder 与巩固器

```python
from index.embedder import Embedder
from index.consolidator import Consolidator

# 默认配置为已确认的在线模型。构造不发请求，embed 才发请求。
embedder = Embedder()
# A 正式接入时：Embedder(model_name=cfg.EMBED_MODEL, dimensions=cfg.EMBED_DIM)
# vectors = embedder.embed([task.text])
# cache_key = (embedder.cache_key, task.text)
# stats = embedder.usage()

# 正式接入由 A 传共享配置并复用实例：
# consolidator = Consolidator(cfg=cfg)
# report = consolidator.run(system, iteration, llm, env_desc, validator)
# 或：consolidator.run(system, iteration, llm, env_desc, evaluator=agent.evaluate_rule)
```

Standalone 测试可用 ConsolidationConfig 的架构默认值；正式配置统一到公共 config。巩固器公开依赖为 `entries/get/merge/merged_task_ids/add_rule/decay_relevance/remove`，会在写入前检查必需方法和回调是否存在。

巩固实现：按 `(env, task_type)` 分组，累计尚未总结的原始经验，按“新经验数 × 其失败率”建类别大顶堆；每类至少 3 条新经验、每轮至多 5 类。未选类别留到下一轮，完成正常验证的类别才记为已总结。

衰减 relevance 后剪枝，经验保留数为 `ceil(n × 0.8)`，并受总容量 3000 约束；有效规则也计入容量。规则只在 relevance < 0.3 时删除。仅受保护规则就超容量时记录警告，不强删有效规则。参数可由共享配置调整。

输出 ConsolidationReport：iteration、before、merged、new_rules、rejected_rules、pruned、after。

同一 MemorySystem 应复用巩固器；重启时可将 `export_state()` 的结果和**同一份记忆快照**一起保存，再用 `restore_state(state)` 恢复，不能套用到重编号的记忆库。B 不自动读写快照。

总结默认包含类别内全部存活代表经验。`summary_max_chars` 可显式设置字符预算，默认 None 不限制；超限在模型调用前抛错，不截断轨迹、不删来源。字符不是 token，正式预算需按被测模型确认。

模型/验证异常不计作验证失败，也不把该类别标为已总结；此前已完成的 merge 等操作不自动回滚。

## 复杂度与验证范围

| 操作 | 复杂度 |
| --- | --- |
| Trie 插入、删除 | O(m)，m 为词长 |
| Trie 精确查询 | O(m+r)，r 为返回 ID 数，含结果复制 |
| Trie 前缀查询 | O(p+v+a)，p 为前缀长，v 为子树节点数，a 为遍历到的 ID 关联数 |
| KNN 插入/更新、删除 | O(d)、平均 O(1) |
| KNN 查询 | 矩阵乘法 O(nd)，完整排序 O(n log n)；增删后首次查询额外重建缓存 O(nd+n log n) |
| 同类别合并 | 最坏 O(n²d)，向量缓存空间 O(nd) |
| 类别堆调度 | 建堆 O(c)，选 q 类 O(q log c) |
| 剪枝堆 | 建堆 O(n)，弹出 p 条 O(p log n) |

存储、图更新、网络、模型和环境成本另计。当前 API 测试是模拟响应，完整流程测试用存储/验证替身；还做过 Python 3.10 语法检查，但没有在 Python 3.10 解释器实测。离线通过不能代替真实 API、ALFWorld 或联调结果。

## 文档来源与更新方式

- 原始设计：[Project 4 架构文档](./Project%204%20架构文档：LLM%20Agent%20记忆与进化系统.md)。保留原稿；其中双环境和 384 维等旧内容，以后来明确确认的调整为准。
- A 维护的[《接口约定》核对版本](https://github.com/Twc528491/Data_Structure_Memory_Agent/blob/8b605f6/docs/%E6%8E%A5%E5%8F%A3%E7%BA%A6%E5%AE%9A.md)。保留其维护责任，不复制成第二份权威原稿。该版本的 384 维和 ALFWorld 环境进度需按已确认配置、C 实际分支同步。
- 原先四个入口仅保留跳转，不再分别维护正文。接口变化先沟通，再同步本手册和代码；发现新冲突先确认，不自行选择。

本文区分已确认约定、已实现功能与待联调事项；队友分支更新后应重新核对并更新进度快照。
