# A/B/C 集成记录

2026-12-01 · 本地分支 `feat/integrate-abc`

已连接 A 的 MemorySystem、B 的检索/巩固组件和 C 的 ALFWorld Agent。可以顺序积累经验、生成并验证规则、冻结后评估，以及从完整快照恢复。尚未运行使用真实云端模型的完整记忆效果实验。

## 版本与目录

- A：`feat/memory-a`，`e6dcc63a1263671115db57c7ced181d02457655f`。WorkingStack 从本地缓存分支取得；EpisodicTable、MemoryGraph、MemorySystem 从 GitHub 对应提交的补丁读取，写入后核对 Git blob 哈希分别为 `28a1b702…`、`56fc7a45…`、`abd0d9f5…`，再进行下述修正。
- B：`trie和KNN`，`2a8fc009564053ff9e576ac1ec9b43bd55c3b25b`。导入实际 index 实现、工具、测试及开发手册。
- C：`226a0cf` 加原工作目录中尚未提交的通用工作记忆、题型理解试验及其报告。原工作目录保持不变。
- 集成工作目录：`Data_Structure_Memory_Agent_integration`；`.venv`、`data` 复用原目录，结果写入本目录的 `results/`。

这是独立 worktree 内的源码集成，尚未创建 Git 合并提交、普通提交或推送。保留 C 的完整实现和 README，A/B 的实现替换各自的骨架桩；共用文件逐项对齐。A 新增的完整原始测试集尚未全部导入，本次实际运行的测试范围见下文。

## 修正内容

| 问题 | 处理 |
| --- | --- |
| 公共 embedding 配置陈旧 | `Qwen/Qwen3-Embedding-8B`，4096 维；更新字段说明及依赖 |
| 自定义巩固参数失效 | MemorySystem 内部创建 `Consolidator(cfg=cfg)`；初始 relevance 也使用传入配置 |
| 多轮合并来源丢失 | 递归合并、去重 `source_ids` 与原始 `task_id`；规则验证覆盖先前已被合并的任务 |
| 同一任务向量计算两次 | MemorySystem 包装 `CachedEmbedder`，键含接口/模型/维度/编码版本和原始文本；检索、保存复用 |
| 冻结后仍能写图/巩固 | 禁止修改关系、增删规则、合并、衰减、巩固；冻结后的任务写入丢弃，`end_task` 返回 None |
| similar 新建边超出上限 | 查询至多 `SIMILAR_EDGE_MAX` 个已有邻居；不再多取一条 |
| 快照仅有经验列表 | 保存条目、完整图、来源历史、自增 ID、任务计数、巩固计数与待重试诊断；恢复时重建哈希表、Trie、KNN，无需重新请求 embedding |

工作栈继续遵循 A/B 最新接口约定：由 `ALFWORLD_MAX_STEPS=50` 传入容量，满栈丢最旧记录。局内通用工作记忆仍是 C 的独立提示词模块；没有将其改名为跨任务 episodic memory。

## 规则验证

`MemoryAgent.validate_rule(rule_text, sources)` 保持 B 的兼容入口，内部调用 `evaluate_rule(task_id, rule_text=None)`。

- 来源按 task_id 去重，检查训练集及来源白名单，至多验证 5 题；空来源抛异常。
- 每题不带/带候选规则各运行一次，交替先后顺序。使用独立环境、同一检索快照、相同既有经验与规则，每次清空局内工作记忆。
- 候选规则作为额外提示，两边预留相同 token 空间，避免把既有规则替换掉；候选不会被普通规则数量上限截掉。
- 验证期间冻结长期记忆，不反思、不巩固、不写关系或命中计数。带候选的总成功数不低于基线时通过初筛。
- 网络、环境、最终动作格式异常向上传递，不计作普通失败；B 的 pending 状态与记忆一起保存。

这个门禁仍是少量训练来源上的初筛，不能替代独立测试集验证收益。独立调用两次 `evaluate_rule` 是两个会话；正式配对使用 `validate_rule` 来共享检索快照。

## 实验入口

```bash
# 离线回归，含 A 的 WorkingStack 测试、B/C 的既有测试及集成回归
.venv/bin/python -m pytest -q

# 真实 ALFWorld + 专家动作回放，向量/总结为固定替身，零云端请求
.venv/bin/python -m scripts.check_integration --out results/integration_smoke

# 后续云端小规模联调命令（本次尚未执行）
# 在已设置 SILICONFLOW_API_KEY 的终端中运行
.venv/bin/python -m experiments.alfworld_full \
  --model Qwen/Qwen3.5-4B --provider siliconflow \
  --configs no_demo own_memory full_memory --working-memory generic \
  --stream 12 --test 12 --consolidate-every 6 --workers 4 \
  --out results/alfworld/abc12

.venv/bin/python -m experiments.alfworld_full \
  --resume results/alfworld/abc12 --workers 4
```

`no_demo`、`own_memory`、`full_memory` 分别使用空长期记忆、原 ListMemory、完整 A+B 记忆。三组使用相同的局内工作记忆开关，因此 `no_demo + generic` 指无长期记忆，不是完全无记忆。总结默认使用被测模型；更强总结模型可通过独立参数显式设置。

经验流严格顺序；所有长期记忆准备好后，按同一测试任务的不同配置交替提交，测试并行。每局和每次巩固后原子保存 checkpoint。巩固异常时停在 pending，恢复后先补巩固；测试异常只进入待重跑清单，不作为失败成绩。固定任务清单、配置和源码哈希记录在 run.json；源码变化后需使用新实验目录。

输出：每组 `checkpoint.json`、逐局原子 `test_episodes/*.json`、汇总 `episodes.jsonl` 和模型调用日志；总目录有 `summary.md/json`、`pending_tests.json`。此入口没有沿用旧实验目录，也没有覆盖原结果。历史 GSM8K 相似度工具同步改用公共在线 Embedder，避免将 8B 模型误作本地 SentenceTransformer 下载；历史 full 构造入口显式传入环境名称。

## 本次检查结果

- `pytest -q`：**180 passed，36 subtests passed**。其中新增 **18 项集成回归**，覆盖四项队友反馈、规则验证隔离、冻结、快照和巩固恢复。A 上游 WorkingStack 8 项、B 65 项、C 89 项测试一并运行。
- `scripts.check_integration`：真实 ALFWorld 中 2 局专家动作回放成功，各 5 步；合并 1 条经验，保留 2 个原始来源，生成并验证入库 1 条规则。
- 恢复快照后，在 1 局 valid_unseen 中专家动作回放成功，6 步；冻结记忆快照前后完全相同。
- 原始产物：`results/integration_smoke_verified/checkpoint.json` 与 `smoke_summary.json`，不加入 Git。

以上属于代码与环境联调，动作来自专家脚本，向量和总结为替身。**真实云端 embedding 请求、Qwen 自主执行、完整架构的成功率及耗时收益尚未验证。** 之前的三组工作记忆实验结果仍按原报告解释。
