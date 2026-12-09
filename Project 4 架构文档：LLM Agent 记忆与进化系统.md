# Project 4 架构文档：LLM Agent 记忆与进化系统

Oct 8, 2026 · @Alan

## 1. 项目目标与范围

我们做一个参数冻结的 LLM Agent：模型本身不训练，只依靠外部记忆系统积累经验——每做完一个任务就存下"任务、做法、结果、教训"，遇到新任务时检索相似经验写进提示词，并用 GSM8K 和 ALFWorld 两个测试集证明它越做越好。模型参数始终不变，所以准确率的提升只能来自记忆系统，这让实验结论非常干净。考核核心仍是记忆所用的数据结构。

**相关工作与定位**：思路上参考了 Reflexion（失败后写反思，下次参考）和 ExpeL（从多条经验中提炼通用规则）；Generative Agents 按新近程度、重要性、相关性给记忆打分并定期反思，MemGPT 把记忆分为上下文内的工作记忆和外部长期记忆，都和本项目的设计相近。带长期记忆的 AI 助手、会记住踩过的坑的编程 Agent，用的也是同一思路。我们把外部记忆定位为一种**轻量、即时**的适应方式：它与微调互补，而不是替代；实验要回答的是冻结模型仅靠记忆能提升多少、在哪里到达上限。

**范围**：主测试集是 GSM8K（单步问答）和 ALFWorld（多步决策），先做 GSM8K，再接 ALFWorld。直升机洞穴放在附录，作为可选的非 LLM 补充环境。加分项等 Base 跑通后再做。

**已和老师确认**：可以直接使用 dict、list 等内置结构和现成的库；允许使用开源项目作为测试环境（需注明出处）。

| 题目要求 | 我们的实现 | 负责 |
| --- | --- | --- |
| 多层记忆：栈 / 哈希表 / 图 | 栈 = 当前任务的尝试或动作轨迹；哈希表 = 按任务类型索引的情景记忆；图 = 经验、规则、概念之间的关联 | A |
| 每条记忆含 context、action、outcome、relevance | 记忆条目 MemoryEntry（第 4 节） | A |
| 用堆实现的优先队列做周期巩固，合并相似、剪除低价值 | 每处理 50 个任务巩固一次；相似经验由被测模型自己总结成一条规则 | B |
| 用 Trie 或平衡 BST 支持关键词检索 | Trie：按关键词和前缀召回经验，作为第四路检索 | B |
| 经验回放：相似度检索指导决策 | embedding 相似检索，结果写进提示词 | B 负责检索，C 负责提示词 |
| 量化追踪性能提升 | 两个测试集各自的学习曲线 + 对照组 | C |

## 2. 测试环境与模型

两个测试集一个负责"稳"、一个负责"亮点"：GSM8K 便宜、出结果快，先用它跑通整套系统；ALFWorld 是真正的多步 Agent 任务，在第 1 周试跑通过后接入。

### 2.1 GSM8K（主线一，单步问答）

- **内容**：小学数学应用题，训练集 7473 题，测试集 1319 题；答案是一个数字，可以自动判分
- **经验流**：从训练集按固定顺序取 1000 题。训练题带标准答案，可以判断对错并触发"反思后重做"（第 5 节）
- **测试集**：中间评测点用测试集中固定的 200 题；最终评测扩大到全部 1319 题（见 8.4）。测试时只读记忆、不写入，也不看答案
- **不重叠**：经验流和测试集来自数据集的不同划分，代码中检查同一道题不会同时出现在两边

### 2.2 ALFWorld（主线二，多步决策）

- **内容**：纯文字的家务模拟环境。Agent 读取文字观察，输出文字指令（如 `go to fridge 1`、`heat apple 1 with microwave 1`），环境自动判断成败
- **6 类任务**：拿取放置、在灯下查看、清洗后放置、加热后放置、冷却后放置、拿两个放置
- **数据规模**：训练集 3553 局；评测集分为 valid\_seen 140 局（房间布局在训练中出现过）和 valid\_unseen 134 局（房间全新）
- **经验流**：从训练集抽 200 局，6 类任务数量均衡；每局最多 50 步
- **测试集**：valid\_unseen 的 134 局，与文献报告的指标一致；如果跑得太慢，按任务类型分层抽 60 局
- **安装**：Python 3.9+；`pip install alfworld` 后运行 `alfworld-download` 下载游戏数据。我们只用文字版，可以先不装带 3D 画面依赖的 `[full]` 版本；缺依赖时再按报错补装。macOS、Linux 可以直接装，Windows 建议用 WSL2。文字环境不需要 GPU
- **出处**：[ALFWorld GitHub](https://github.com/alfworld/alfworld)，报告中注明

### 2.3 模型

| 角色 | 模型 | 运行方式 |
| --- | --- | --- |
| 被测 Agent（主） | Qwen3.5-2B 或 4B，关闭思考模式；由试跑结果决定 | 本地 Ollama（RTX 5060 8G 笔记本） |
| 被测 Agent（备选，主要用于 ALFWorld） | Qwen3.5-9B，或 DeepSeek V4 Flash | 云端 API（Qwen3.5-9B 可通过 SiliconFlow 等服务商调用），或 16G Mac 本地 |
| 写反思、总结规则 | **同一个被测模型** | 与被测 Agent 相同 |
| 消融对照：由强模型写规则 | DeepSeek V4 Flash | API，只在这组消融实验中使用 |
| 上限参照线 | DeepSeek V4 Flash，不带记忆 | API |
| embedding | 小型 embedding 模型，如 bge-small-en-v1.5（384 维） | 本地 |

**为什么让小模型自己写规则**：如果规则由更强的模型写，提升可能来自强模型"喂"进来的知识，而不是记忆机制本身。主实验全部由被测模型完成，保证"冻结模型、提升只来自记忆"的结论成立；由 DeepSeek 写规则只作为消融对照，用来衡量规则质量提高后能多涨多少。

**选模型的原则**：被测模型在该任务上的基线准确率要落在 40%\~70%，留出提升空间。DeepSeek V4 Flash 在 GSM8K 上接近满分，不适合作为 GSM8K 的被测模型。

**可复现性**：温度设为 0；固定模型版本和量化方式，并记录在实验日志里。本地模型优先，因为 API 模型可能被厂商悄悄更新；使用云端模型时固定一家服务商，记录服务商和模型名。温度为 0 也不一定完全可复现，需要在试跑中实测，不一致时多跑几次取平均。

### 2.4 第 1 周试跑（C 负责，结果决定后续方案）

| 试跑 | 做法 | 决策规则 |
| --- | --- | --- |
| GSM8K 选模型 | 抽 100 道测试题，用 Qwen3.5 的 0.8B、2B、4B 各跑一遍（关闭思考），再用云端 9B 跑一遍；记录准确率和每题耗时 | 选准确率在 40%\~70% 之间的模型；都太高就换成 MATH 中等难度题 |
| 答案解析 | 统计能正确提取出"#### 数字"的比例 | 解析失败率高就改提示词的格式要求，或放宽解析规则 |
| ALFWorld 可行性 | 先在 Mac 上装好并跑通一局；再用选定的本地模型和 DeepSeek V4 Flash 各跑 20 局，记录成功率、无效动作比例、平均步数、每局耗时 | 有模型成功率在 20%\~70% 且耗时可接受 → ALFWorld 作为主线；否则缩小为少量局数的展示 |
| 可复现性 | 同一批 20 道题跑两次，比较输出是否一致 | 不一致就在报告中说明，关键实验多跑几次取平均 |
| 相似度分布 | 不调用 LLM：算出几百道题两两之间的余弦相似度，画分布图 | 据此确定合并阈值（初值 0.97）和 `similar` 边阈值（初值 0.8） |

## 3. 系统架构与数据流

&#91;embedded content: 系统架构 · 三人模块与数据流\]

Agent 只调用 MemorySystem。一个任务进行中的尝试或动作先放在栈里，任务结束、结果确定后，才整理成一条经验写入哈希表和图，并登记到 B 的索引中。

**每个任务的处理流程**：

1. **取任务**：环境给出题目或 ALFWorld 任务，计算 embedding，判断任务类型，提取关键词
2. **检索**：`MemorySystem.retrieve()` 合并四路结果——哈希表中同类型的经验、kNN 找到的相似经验、Trie 按关键词召回的经验、图上 1 跳得到的规则和位置提示；经验阶段同时记下本任务命中了哪些条目
3. **作答**：按 5.3 的结构拼好提示词交给 LLM；GSM8K 一次给出答案，ALFWorld 逐步给出动作，每次尝试或每一步都压入栈
4. **判定**：环境判断对错或成败；经验阶段做错时写反思，GSM8K 还会重做
5. **存入**：任务结束，栈内全部出栈，整理成一条经验写入长期记忆，并按本任务的结果更新被命中条目的 relevance 和 access\_count（4.1）；测试阶段跳过这一步
6. **巩固**：每处理 50 个任务调用一次 `consolidate()`，传入 C 提供的规则验证函数（4.7）

## 4. 数据结构设计

每个结构封装成一个类，对外接口保持不变，内部直接用现成的库实现；报告中写明每个结构用了什么库，以及各操作的时间复杂度。下文数值都是初始值，统一放在 `config.py` 中，可以调整。

### 4.1 记忆条目 MemoryEntry（A）

长期记忆里有两种条目：**经验**（一个任务的完整记录）和**规则**（巩固时由多条经验总结而来）。

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `entry_id` | int | 全局唯一 |
| `kind` | str | `experience` 或 `rule` |
| `env` | str | `gsm8k` 或 `alfworld` |
| `task_id` | str | 数据集中的任务编号，规则验证时用它重做来源题目（4.7）；规则条目为空 |
| `task_text` | str | 题目或任务描述（即 context） |
| `task_type` | str | 题型或任务类型，用作哈希表的 key（4.3） |
| `embedding` | list\[float\] | `task_text` 的 384 维向量，已归一化 |
| `content` | str | 解题过程、动作轨迹或规则文本（即 action） |
| `outcome` | float | 结果，范围 −1 到 +1，规则见第 5 节；规则条目取来源经验的平均值 |
| `reflection` | str | 失败后 LLM 写的一句话反思，可以为空 |
| `relevance` | float | 初始 1.0；经验阶段被检索命中后，由 `end_task` 按所在任务的结果更新：outcome > 0 时 +0.1，否则 −0.05；每次巩固 × 0.95。测试阶段和规则验证时不更新 |
| `keywords` | list\[str\] | 供 Trie 检索 |
| `access_count` | int | 经验阶段被检索命中的次数，与 relevance 一起在 `end_task` 中更新 |
| `source_ids` | list\[int\] | 规则由哪些经验总结而来；经验为空 |
| `created_at` | int | 写入时是第几个任务 |

### 4.2 栈：工作记忆（A）

用 `collections.deque` 实现，保存**当前任务**进行中的内容，任务结束后整体出栈，整理成一条经验写入长期记忆。

| 环境 | 每次压栈的内容 | 容量 |
| --- | --- | --- |
| GSM8K | 一次解题尝试：解答、答案、是否正确、反思 | 3 次尝试 |
| ALFWorld | 一步：观察和动作 | 50 步 |

### 4.3 哈希表：情景记忆（A）

用 dict 实现，key 是任务类型，value 是这一类的经验 id 列表，一步找到"同一类任务"的全部历史经验。`task_type` 由 C 的 TaskEnv 给出，A 只负责存取。通用规则：key 中含 `|` 时，同时登记 `|` 前面的粗 key，细 key 没有命中时退回粗 key。两个环境的 key 分别是：

- **GSM8K**：题型，分 8 类——百分比、比例、行程、工程、金钱、时间、几何、其他。C 先用关键词规则分类，规则判断不了的归入"其他"
- **ALFWorld**：`任务类型|目标物品`，如 `heat|apple`，粗 key 为 `heat`

### 4.4 图：长期联想记忆（A）

用 dict 存邻接表（也可以用 networkx）。节点有三类：经验、规则、概念（题型、物品、位置）。

| 边 | 方向 | 何时建立 |
| --- | --- | --- |
| `similar` | 经验 ↔ 经验 | 写入时连向最相似的至多 3 条，余弦相似度 ≥ 0.8 |
| `fixed_by` | 失败经验 → 成功经验 | 写入一条成功经验时，连向同一 key 下最近的、尚未连接的失败经验，至多 3 条 |
| `derived_from` | 规则 → 经验 | 巩固时总结规则 |
| `about` | 经验 → 概念 | 写入时按 task\_type 和关键词连接 |
| `relation` | 概念 → 概念 | C 调用 `add_relation` 写入，关系名由 C 决定，重复写入时权重 +1；如 ALFWorld 的 apple → countertop（found\_at）。GSM8K 不使用 |

检索时从命中的经验出发走 1 跳：沿 `derived_from` 找到相关规则，沿 `fixed_by` 找到"这类错误后来是怎么改对的"；再从当前任务的关键词出发，沿 `relation` 边得到提示，如 ALFWorld 中"apple 常在 countertop、fridge"。

### 4.5 相似检索（B）

Base 版本用暴力余弦 kNN：embedding 已归一化，用 numpy 一次矩阵乘法就能算完。经验数在几千条以内时足够快。接口与 LSH 相同，加分阶段直接替换实现。

### 4.6 Trie：关键词索引（B）

用嵌套 dict 实现，保存"关键词 → entry\_id 集合"的映射，支持插入、删除、精确查找和前缀查找。Trie 是可以从经验条目重建的**派生索引**，它在系统中有两个作用：

- **第四路检索**：从新任务中提取关键词，用 Trie 精确查找或前缀查找，召回含有相同关键词的经验，再与哈希表、kNN、图的结果合并。前缀查找能处理同一个词的不同形式，例如用前缀 `discount` 同时匹配 discount、discounted、discounts，用 `countertop` 一次找到 countertop 1、countertop 2。它和 embedding 检索互补：embedding 看整体意思，容易被表面用词带偏；Trie 看关键概念是否出现，更精确
- **分析与展示**：按关键词列出相关记忆，用于调试和仪表盘筛选

每个关键词的查找耗时只取决于关键词长度，与记忆总数无关。关键词来源：

- **GSM8K**：概念词，如 `percent`、`ratio`、`speed`
- **ALFWorld**：物品名和位置名，如 `apple`、`countertop`、`fridge`；前缀查询 `count` 可以找到 `countertop`

### 4.7 堆与巩固（B）

用 `heapq` 实现。堆在巩固中有两个用途：

- **剪枝**：把经验按重要性建成小顶堆（`heapify` 为 O(n)），从堆顶依次弹出重要性最低的经验删除，不需要对全部记忆排序
- **决定先总结哪些类别**：总结规则需要调用 LLM，每次巩固最多处理 5 个类别。把积累了新经验的类别按"新经验数 × 失败率"放进大顶堆（以负值入堆），只取堆顶的前几个。每次只取出少数几个、而且不断有新任务加入，正是堆比完整排序更合适的场景

重要性会随使用次数和衰减而变化，堆里的旧分数会过期，所以每次巩固都按最新分数重新建堆。重要性评分：

```latex
\text{importance} = \text{relevance} \times (0.2 + |\text{outcome}|) \times \left(1 + \ln(1 + \text{access\_count})\right)
```

每处理 50 个任务执行一次巩固。Consolidator 不直接改动 A 的内部结构：读取条目用 `MemorySystem` 的只读接口（`entries`、`keys`、`entries_by_key`、`get`），修改一律通过 `merge`、`add_rule`、`decay_relevance`、`remove` 完成（6.2）。

1. **合并去重**：同一 key 下余弦相似度 ≥ 0.97 且结果相同的经验合并为一条：保留重要性最高的一条，access\_count 相加，被合并条目的边转接到保留的条目上（`merge`）
2. **总结规则**：从大顶堆中取出优先级最高的至多 5 个类别（每个类别至少积累了 3 条新经验），交给**被测模型自己**（即构造 `MemorySystem` 时注入的 summarizer）总结成一条不超过两句话的规则。提示词中同时给出成功和失败的经验，让模型对比差在哪里，并带上 TaskEnv 提供的环境描述（见 6.1）
3. **验证规则**：新规则交给 C 提供的 `validator(rule_text, sources) -> bool` 验证。C 的实现按来源经验的 `task_id` 重做来源题目（至多 `VALIDATE_MAX_TASKS` = 5 道），每道题带规则、不带规则各做一次，都以 `learn=False` 运行，不写入记忆；带规则做对的题数少于不带规则时返回 False，规则丢弃。通过的规则用 `add_rule` 写入，并建立 `derived_from` 边。B 只负责调用 validator 和统计，怎么重做题目由 C 决定，所以 B 的代码与环境无关
4. **剪枝**：先把所有条目的 relevance × 0.95（`decay_relevance`），再按最新分数用小顶堆找出重要性最低的经验删除，保留前 80%，总数上限 3000 条；规则只在 relevance < 0.3 时删除，也就是"用了就失败"的规则
5. **同步删除**：被删除的条目通过 `remove` 同时从哈希表、图、Trie 和相似检索索引中移除
6. **报告**：输出 ConsolidationReport，包括合并数、新增规则数、被验证淘汰的规则数、剪除数，以及巩固前后的数量

## 5. 两个环境中的经验循环

两个环境共用同一套记忆系统，区别只在于"一条经验怎么产生"和"结果怎么打分"。每个任务都分**经验阶段**（可以看答案、写入记忆）和**测试阶段**（只读记忆、不写入、不看答案）。

### 5.1 GSM8K：做错就反思重做

经验阶段，每道题最多尝试 3 次，每次尝试都压入栈：

1. 检索相关经验和规则，拼进提示词，让模型解题
2. 和标准答案比对；做错时让模型用一句话写出错误原因（反思），带着反思重做
3. 做对或用完 3 次后，栈内全部出栈，整理成一条经验写入长期记忆：内容为最终解答，失败过的话附上反思

| 情况 | outcome |
| --- | --- |
| 第 1 次就做对 | +1 |
| 反思后做对 | +0.5 |
| 3 次都做错 | −1 |

测试阶段每题只做 1 次。

### 5.2 ALFWorld：记录整局轨迹

1. **开局**：解析任务类型和目标物品，检索同类的成功轨迹（至多 2 条，只保留动作序列）、相关规则，以及目标物品的位置提示（来自 `relation` 边）
2. **每一步**：把观察、环境给出的可用指令列表和最近 15 步历史交给模型，让它从列表中选一条指令；输出不在列表里时，按最相近的指令执行并记为一次无效动作。每一步都压入栈
3. **结束**：栈内全部出栈，整理成一条经验，内容为压缩后的动作序列；失败时额外调用一次模型写反思。再把 `TaskEnv.relations()` 报告的"物品 → 位置"关系逐条交给 `add_relation`

| 情况 | outcome |
| --- | --- |
| 成功，用了 s 步 | 1 − 0.5 × s / 50（越快越高，范围 +0.5 \~ +1） |
| 失败或超过 50 步 | −1 |

### 5.3 提示词结构（两个环境通用）

```
[系统说明]  任务说明和输出格式（GSM8K 要求最后一行写 "#### 数字"）
[相关规则]  至多 2 条，来自巩固器
[相似经验]  至多 3 条：成功的给出题目和做法；失败的给出题目和反思
[位置提示]  仅 ALFWorld，例如 "apple 常见于 countertop、fridge"
[当前任务]  题目，或 ALFWorld 的当前观察和可用指令
```

提示词总长度控制在 4000 token 以内，超出时依次删减：最早的历史步、相似经验、规则。

## 6. 模块接口与目录结构

三人只通过下面这些接口协作：Agent 只调用 `MemorySystem`，`MemorySystem` 内部再调用 B 的检索和巩固模块；环境统一实现 `TaskEnv` 接口，所以接入第二个环境时，A、B 的代码不需要改动。接口在第 1 周由三人共同定稿，之后任何改动都先在群里说明。

### 6.1 通用性原则：A、B 写通用组件，环境知识全部由 C 提供

A 和 B 写的是与任务无关的通用记忆组件，只处理字符串（任务类型、关键词）、向量（embedding）和数字（outcome、relevance），代码里不出现 `if env == "gsm8k"` 这类判断。所有与具体测试集相关的知识都集中在 C 的环境适配层，由 C 算好后交给记忆系统：

| 两个环境的差别 | 由 C 在哪里提供 | 记忆系统收到的 |
| --- | --- | --- |
| 任务类型（哈希 key） | `TaskEnv.reset()` 返回的 Task | 字符串 `task_type`；含 `\|` 时，A 同时登记 `\|` 前面的粗 key |
| 关键词 | 同上 | 字符串列表 `keywords` |
| 栈里每一项是什么 | Agent 调用 `push(item)` | 不透明对象，栈只负责存取 |
| 结果怎么打分 | Agent 按第 5 节计算 | −1 到 +1 的数 `outcome` |
| 概念之间的关系（如物品在哪里） | `TaskEnv.relations()` | Agent 调用 `add_relation(a, b, 关系名)` |
| 环境背景 | `TaskEnv.describe()` | 一句话描述，B 写进"总结规则"的提示词 |
| 规则验证（重做来源题目） | `MemoryAgent.validate_rule` | 函数 `validator(rule_text, sources) -> bool`，B 在巩固时调用（4.7） |

判断标准很简单：两个环境都用得上的功能放进记忆系统，只有一个环境用得上的交给 C。"通用"不等于"过度抽象"，不需要设计插件框架，只要不把某个环境的逻辑写死即可。这样接入第三个环境（如附录的直升机）时，A、B 的代码一行都不用改；A、B 也不必等 C 的环境完成，可以先用手工编造的假数据开发和测试。

### 6.2 目录结构与接口

**目录结构**：

```
llm-memory-agent/
├── config.py              # 全部常量（三人共用）
├── envs/                  # C
│   ├── base.py            # TaskEnv 接口
│   ├── gsm8k_env.py
│   └── alfworld_env.py
├── llm/                   # C
│   ├── client.py          # LLMClient：Ollama 和 DeepSeek API 统一封装
│   └── prompts.py         # 提示词模板（5.3）
├── memory/                # A
│   ├── entry.py           # MemoryEntry
│   ├── working.py         # WorkingStack
│   ├── episodic.py        # EpisodicTable（哈希表）
│   ├── graph.py           # MemoryGraph
│   └── system.py          # MemorySystem（总入口）
├── index/                 # B
│   ├── embedder.py        # Embedder
│   ├── knn.py             # CosineKNN（加分阶段换成 LSH）
│   ├── trie.py            # Trie
│   └── consolidator.py    # Consolidator（堆 + LLM 总结）
├── agent/                 # C
│   ├── agent.py           # MemoryAgent
│   └── baselines.py       # 无记忆、固定例题
├── experiments/           # C
│   ├── run.py
│   └── metrics.py         # MetricsTracker
└── tests/                 # 每人写自己模块的测试
```

**主要接口**：

```python
# ===== C：envs/、llm/ =====
class TaskEnv:
    def describe(self) -> str                 # 一句话环境描述，如"小学数学应用题"
    def reset(self, task_id) -> Task          # Task: task_id, text, task_type, keywords, meta
    def step(self, action) -> StepResult      # obs, done, success, admissible_actions
    def check(self, answer) -> bool           # 仅 GSM8K：和标准答案比对
    def relations(self) -> list[tuple]        # 本任务发现的概念关系 (a, b, 关系名)；没有就返回空列表
class LLMClient:
    def chat(self, messages, temperature=0, max_tokens=512) -> str
    def usage(self) -> dict                   # 调用次数、token 数，记入日志

# ===== B：index/ =====
class Embedder:      # embed(texts) -> list[list[float]]   归一化后的 384 维向量
class CosineKNN:     # insert(entry) / remove(entry_id) / knn(vec, k) -> list[(entry_id, sim)]
class Trie:          # insert(word, entry_id) / remove(word, entry_id)
                     # search(word) -> set[int] / prefix_search(prefix) -> set[int]
class Consolidator:  # importance(entry) -> float
                     # run(system, iteration, summarizer: LLMClient, env_desc: str,
                     #     validator) -> ConsolidationReport
                     # validator(rule_text: str, sources: list[MemoryEntry]) -> bool，由 C 提供（4.7）

# ===== A：memory/system.py（Agent 只调用这一层）=====
class MemorySystem:
    def __init__(self, embedder, summarizer: LLMClient, cfg=config)
                                              # summarizer 用于巩固时总结规则；kNN、Trie、Consolidator 在内部创建
    def begin_task(self, task) -> None        # 清空工作栈和本任务的命中记录，记录当前任务
    def push(self, item) -> None              # 压入一项：GSM8K 的一次尝试，或 ALFWorld 的一步
    def end_task(self, outcome, content, reflection=None) -> MemoryEntry
                                              # 整体出栈，写入哈希表、图、索引；
                                              # 更新本任务命中条目的 relevance 和 access_count（4.1）
    def add_relation(self, a, b, name) -> None  # 概念关系边，重复写入时权重 +1
    def retrieve(self, task, k=3) -> Retrieval  # experiences, rules, hints（4.4、5.3）；
                                              # 经验阶段且在 begin_task 与 end_task 之间时记下命中的 entry_id
    def search_keyword(self, word, prefix=False) -> list[MemoryEntry]
    def consolidate(self, iteration, env_desc, validator) -> ConsolidationReport
    def remove(self, entry_id) -> None        # 从所有结构中同步删除
    def size(self) -> dict                    # {"experiences": .., "rules": .., "keys": ..}
    def export_graph(self) -> dict            # 供仪表盘使用
    def freeze(self, on=True) -> None         # 测试阶段只读

    # —— 供 Consolidator 使用；返回的条目只读，修改一律通过下面的方法 ——
    def get(self, entry_id) -> MemoryEntry
    def entries(self, kind=None) -> list[MemoryEntry]  # kind 可选 experience / rule
    def keys(self) -> list[str]               # 哈希表中的全部 key
    def entries_by_key(self, key) -> list[MemoryEntry]
    def merge(self, keep_id, drop_ids) -> None  # 合并重复经验：access_count 相加，边转接到 keep_id，删除 drop_ids
    def add_rule(self, text, task_type, source_ids) -> MemoryEntry
                                              # 写入规则条目，outcome 取来源平均值，建立 derived_from 边
    def decay_relevance(self, factor) -> None # 全部条目 relevance × factor

# ===== C：agent/、experiments/ =====
class MemoryAgent:    # solve(task, learn=True) -> TaskResult
                      # validate_rule(rule_text, sources) -> bool   作为 validator 传给 consolidate（4.7）
class MetricsTracker: # log_task(result) / log_consolidation(report) / export(out_dir)
```

**共同约定**：相似度统一用余弦相似度；任务顺序和随机数都从种子生成；每一次 LLM 调用都写入日志，便于复现和核对成本；模块之间不直接访问对方的内部数据。

## 7. 分工与任务清单

C 第 1 周先交付试跑结果和可运行的 GSM8K 环境，A、B 就能拿真实的题目和 embedding 测试自己的模块；在 A、B 完成之前，C 先用一个简单列表代替记忆库来开发 Agent。"用 LLM 把经验总结成规则"交给 B，让 C 专注于两个环境和实验。

| 角色 | 负责人 | 负责内容 |
| --- | --- | --- |
| A：记忆存储 | 王梓超 | MemoryEntry、工作栈、哈希表、图、MemorySystem 总入口 |
| B：检索与巩固 | 梁峻铭 | embedding、相似检索、Trie、堆、重要性评分、规则总结与验证 |
| C：环境、Agent 与实验 | 蔡良语 @Alan | 两个环境适配、LLM 调用、提示词、Agent 闭环、对照组、实验与出图 |

**A：记忆存储**

- [ ] 和 B、C 一起定稿 MemoryEntry 与 `config.py`
- [ ] WorkingStack 及测试
- [ ] EpisodicTable：两种 key 规则（含 ALFWorld 粗细两级 key），及测试
- [ ] MemoryGraph：三类节点、五类边、通用的 add\_relation、1 跳联想检索、导出，及测试
- [ ] MemorySystem：`begin_task`、`push`、`end_task`（含 relevance 和 access\_count 更新）、`retrieve` 的四路组合检索、`freeze`
- [ ] MemorySystem 中供巩固使用的接口：只读的 `get`、`entries`、`keys`、`entries_by_key`，以及 `merge`、`add_rule`、`decay_relevance`

**B：检索与巩固**

- [ ] Embedder：选定 embedding 模型并测速
- [ ] CosineKNN 及测试
- [ ] Trie 及测试，并接入 `retrieve` 作为第四路关键词召回
- [ ] Consolidator：importance、合并去重、剪枝、同步删除，以及用堆挑选要总结的类别
- [ ] 规则总结的提示词和流程；通过 validator 回调验证规则并统计淘汰数

**C：环境、Agent 与实验**

- [ ] 第 1 周试跑（2.4），给出模型选择和 ALFWorld 是否进入主线的结论
- [ ] LLMClient：本地 Ollama 与云端 API（Qwen、DeepSeek）统一封装、调用日志
- [ ] GSM8KEnv：题目加载、答案解析与判分、题型分类、关键词提取、环境描述
- [ ] MemoryAgent：GSM8K 反思重做闭环（5.1）、提示词模板（5.3）、规则验证 `validate_rule`（4.7）
- [ ] 前置实验 P1：检索数量 k 的敏感性（8.2）
- [ ] 对照组 Agent：无记忆、固定例题
- [ ] ALFWorldEnv（含 relations() 上报物品位置）与多步闭环（5.2）
- [ ] MetricsTracker 与实验脚本，跑实验并出图（第 8 节）

**三人共同**

- [ ] 第 1 周定稿第 6 节的接口
- [ ] 报告：各自模块的设计说明和复杂度分析
- [ ] 答辩材料

## 8. 实验设计与评估指标

实验要证明一件事：同一个冻结的模型，经历过的任务越多，在没见过的测试题上表现越好，而且这种提升来自记忆系统本身。由于公开数据集可能已经出现在模型的训练数据里，我们重点看"有记忆 vs 无记忆"的**相对提升**，而不是绝对分数。

### 8.1 对照组

| 配置 | 说明 |
| --- | --- |
| 无记忆 | 直接作答（zero-shot） |
| 固定例题 | 每题附同样的 3 道事先随机挑好的例题。完整系统要和它比，才能排除"提升只是因为提示词里多了例子" |
| 完整记忆系统 | 本项目方案，规则由被测模型自己总结 |
| 不总结规则 | 只用原始经验，巩固时不生成规则 |
| 由 DeepSeek 写规则 | 其余不变，只把写规则的模型换成 DeepSeek V4 Flash |
| 去掉反思 | 失败后不写反思，GSM8K 也不重做 |
| 去掉图的 1 跳扩展 | 检索时不沿图找规则、修正和位置提示 |
| 去掉 Trie 召回 | 检索时只用哈希表、kNN 和图三路 |
| 上限参照 | DeepSeek V4 Flash，无记忆 |

### 8.2 实验

| 实验 | 内容 | 产出 |
| --- | --- | --- |
| P1 检索数量（前置） | 同一批 100 道题，分别给 0、1、3、5 条相关经验；不需要完整记忆系统，第 2–3 周即可做 | 确定提示词中放几条经验（k），并验证小模型能否用好经验 |
| P2 相似度分布（前置） | 见 2.4，不调用 LLM | 确定合并和 `similar` 边的阈值 |
| E1 GSM8K 学习曲线 | 经验流 1000 题，每经历 200 题在 200 道测试题上评估一次（含第 0 题时的初始点）；终点用全部 1319 题 | 测试准确率随经历题数变化的曲线，各对照组画在同一张图上 |
| E2 ALFWorld 学习曲线 | 经验流 200 局，每 50 局在测试集上评估一次 | 测试成功率和平均步数随经历局数变化的曲线 |
| E3 巩固的作用 | 完整系统与"不总结规则"对比，并试 25、50、100 三种巩固频率 | 经验数、规则数、检索耗时随时间的变化，以及对准确率的影响 |
| E4 消融 | 8.1 中"不总结规则"到"去掉 Trie 召回"的各组 | 测试集最终分数对比表，量化每个组件的贡献 |
| E5 检索质量 | 检索到的经验与当前任务是否同一题型或任务类型；另人工抽查 20 条 | 前 3 条命中同类型的比例，对比只用 kNN 与四路合并 |

E1 的完整系统用 3 种不同的题目顺序各跑一遍，报告平均值和波动范围；其他配置先各跑一遍。

### 8.3 指标与日志

- **主指标**：GSM8K 准确率；ALFWorld 成功率
- **辅助指标**：ALFWorld 平均步数、每个任务的 token 数和耗时、长期记忆条目数和规则数、检索命中率

| 文件 | 每行内容 |
| --- | --- |
| `tasks.csv` | task\_id, env, phase, config, model, success, attempts, steps, tokens, ms, memory\_size, retrieved\_ids |
| `consolidation.csv` | iteration, before, merged, new\_rules, pruned, after |
| `llm_calls.jsonl` | 每次调用的模型、提示词、输出、token 数，用于复现和核对费用 |
| `graph.json` | 某一时刻的记忆图快照 |

### 8.4 预算控制

评估阶段的调用量最大：E1 中每个配置评估 6 次 × 200 题，约 1200 次调用。C 在试跑后按实测的每题耗时和 token 数估算全部实验的总量；如果单个配置超过几个小时，就减少评估点，或改用云端并发调用。

**统计上的注意**：200 道测试题、准确率 60% 时，95% 置信区间约为 ±7 个百分点，3\~5 个百分点的提升可能分辨不出来。所以中间评测点用 200 题看趋势，最终结论用全部 1319 题；试跑后先估算效果大小，再决定是否需要更多题目或更多种题目顺序。

### 8.5 待验证的关键假设

方案中有些前提不一定成立，需要尽早用实验确认。按出问题时的后果排序：

| 类别 | 假设 | 验证方式 | 不成立时 |
| --- | --- | --- | --- |
| 可行性（第 1 周） | 被测模型基线准确率在 40%\~70%；答案能稳定解析；ALFWorld 能装好、小模型能玩；耗时和费用可承受 | 2.4 的试跑 | 换模型、换数据集、缩小规模 |
| 核心假设 | embedding 能找到真正相关的经验 | E5、人工抽查 | 加强 Trie 召回和题型分类的权重 |
| 核心假设 | 小模型能用好提示词里的经验，不被干扰 | P1 | 减少经验条数，或提高相似度门槛 |
| 核心假设 | 经验越多效果越好 | E1 的快速版本（先跑 200 题） | 分析在哪里饱和，作为结论讨论 |
| 核心假设 | 小模型写的反思和规则有用 | E4 消融、人工阅读 20 条 | 加强规则验证，或在讨论中说明 |
| 参数 | 题型分类准确 | 抽 100 题人工标注 | 改由 LLM 分类 |
| 参数 | 阈值、剪枝比例、巩固频率合理 | P2、E3 | 按实验结果调整 |

## 9. 时间线、待确认事项与加分项

按 6 周规划，先保证 GSM8K 交付，再加 ALFWorld；截止日期确认后再换成具体日期。

1. **第 1 周**：定稿接口；C 完成 2.4 的全部试跑（含相似度分布）
2. **第 2–3 周**：A、B 实现各自的数据结构并写测试；C 完成 GSM8K 完整闭环和对照组，并用简单列表代替记忆系统先做 P1
3. **第 4 周**：集成，跑出 E1。到这一步项目已经可以交付
4. **第 5 周**：接入 ALFWorld，跑 E2；同时完成 E3、E4、E5。如果第 1 周试跑结果不理想，ALFWorld 缩小为少量局数的展示
5. **第 6 周**：报告和答辩

**要问老师**：

- [ ] 加分项各占多少分？选做几个？
- [ ] 提交哪些内容？截止日期是什么时候？
- [ ] "分布式"知识图谱是否需要真实的网络通信？

**组内要定**：

- [ ] Python 版本和代码仓库
- [ ] 云端 API（Qwen、DeepSeek）账号和总预算
- [ ] 被测模型跑在本地还是云端

**加分项**（Base 跑通之后再做）：

| 加分项 | 负责 | 做法 |
| --- | --- | --- |
| LSH 语义检索（ANN） | B | 384 维 embedding 正好适合随机超平面 LSH；实现与 CosineKNN 相同的接口，三处相似检索（回放、写入建边、巩固去重）一起受益。记忆只有几千条时暴力检索已经够快，所以另做规模实验：在 1 万、10 万条 embedding 下对比查询耗时和召回率随参数 k、L 的变化 |
| 多智能体共享记忆 | A | 两个 Agent（例如本地 Qwen 和 DeepSeek，或两种不同的提示词风格）共享同一个知识图谱。矛盾 = 同一个 key 下两条规则互相冲突，或同类经验的结果符号相反；对比"版本号新者胜"和"按成功次数加权投票"两种策略 |
| 交互式仪表盘 | C | 读取 tasks.csv、consolidation.csv、graph.json，展示学习曲线、记忆规模变化和记忆图，支持按 Trie 关键词筛选节点 |

## 附录：直升机洞穴（可选补充环境）

直升机洞穴游戏（开源项目 helicopter-rl，作者 Ross Ning）可以作为一个非 LLM 的补充环境，用来证明同一套记忆系统既能服务 LLM，也能服务数值控制任务。它跑得快、几乎零成本，在 LLM 实验出问题时也可以作为保底方案。是否加入，在第 4 周根据进度决定。

接入方式：实现一个新的 `TaskEnv` 适配层即可，A、B 的代码不需要改动。和 LLM 环境的主要区别：

| 项目 | 直升机洞穴 |
| --- | --- |
| 情境向量 | 5 维相对特征（飞机相对隧道中线的偏移、垂直速度、前方三处中线高度差），不需要 embedding |
| 决策方式 | 不调用 LLM，按相似记忆的 outcome 加权给两个动作打分 |
| 相似度 | 欧氏距离；加分项更适合低维的 KD-Tree |
| 环境改造 | 设置洞穴随机种子、最大 3000 帧、每 4 帧决策一次、无渲染模式 |

完整设计见上一版文档：[Project 4 架构文档：直升机洞穴 Agent 记忆系统](https://claude.ai/code/artifact/7b2e0a32-2bb6-4409-8a99-7de7a3a73e4d)。
