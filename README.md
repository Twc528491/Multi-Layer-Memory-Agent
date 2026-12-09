# LLM Agent 记忆与进化系统

设计见 [架构文档](Project%204%20架构文档：LLM%20Agent%20记忆与进化系统.md)。代码兼容 Python 3.10+，Windows、WSL2、macOS 均可运行（ALFWorld 除外，需要 WSL2 或 macOS）。

## 目录与负责人

| 目录 | 负责 | 状态 |
| --- | --- | --- |
| `config.py` | 三人共用 | 已写入文档中的全部初始值 |
| `memory/` | A | 工作栈、哈希表、图、MemorySystem 已接入；支持冻结与快照 |
| `index/` | B | 在线 Embedder、KNN、Trie、Consolidator 已接入 |
| `envs/`、`llm/`、`agent/`、`experiments/` | C | ALFWorld 闭环、规则验证、完整记忆对比与恢复入口已接入 |

`agent/list_memory.py` 保留为简单列表记忆对照。当前主线为 ALFWorld；GSM8K 历史代码仍保留。

本地 A/B/C 接入情况、验证范围和新命令见 [ABC 集成说明](docs/ABC集成说明.md)。

## 常用命令

```bash
pip install -r requirements.txt
python -m envs.gsm8k_env download              # 下载 GSM8K 到 data/gsm8k/
python -m pytest -q                          # 同时运行 pytest 与 unittest 测试（不请求 API）
python -m experiments.trial models --models qwen3.5:2b qwen3.5:4b   # 第 1 周试跑
python -m experiments.run --config no_memory --model qwen3.5:4b     # 实验
```

## ALFWorld

```bash
alfworld-download --data-dir data/alfworld     # 游戏数据约 2G，下载到 data/alfworld/
python -m experiments.alfworld_compare --model qwen3.5:4b --test 6 --stream 6 --demo-pool 5   # 小规模试跑
python -m experiments.alfworld_compare --model <模型名> --provider siliconflow    # 默认：测试 30 局、经验流 60 局
python -m experiments.alfworld_compare --resume results/alfworld/<目录>           # 中断后继续
```

`experiments/alfworld_compare.py` 对比三组：无示范、专家示范（ALFWorld 手写专家的轨迹）、自己积累的经验。
每组的结果在 `<out>/<config>/`，`episodes.jsonl` 里有每局完整轨迹和启发式失败分类，汇总在 `summary.md`。
4B 以上的模型用硅基流动的云端接口，运行前先设置环境变量 `SILICONFLOW_API_KEY`。

**macOS 安装**（Python 3.12，用 uv）。`pip install alfworld` 在 Mac 上会遇到三个问题，按下面的顺序装：

1. 命令行工具默认的 SDK 比链接器新时，编译 jericho、fast-downward 会报
   `libSystem.tbd: unknown architecture`。先指定一个旧一点的 SDK：
   `export SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk`（按 `ls /Library/Developer/CommandLineTools/SDKs/` 选一个）
2. TextWorld 1.7.0 的 `setup.sh` 会从 emshort.com 下载 Inform 7 的 Mac 安装包，经常失败。
   ALFWorld 用的是 PDDL 游戏，不需要 Inform 7：下载 `textworld==1.7.0` 的 sdist，把 `setup.sh`
   改成只 `echo` 一行，再 `uv pip install "<解压目录>[pddl]"`
3. 最后 `uv pip install jericho alfworld==0.4.2`

```bash
uv venv --python 3.12 .venv
export SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk
uv pip install --python .venv/bin/python -r requirements.txt fast-downward-textworld
uvx pip download textworld==1.7.0 --no-deps && tar xzf textworld-1.7.0.tar.gz   # 然后按第 2 步修改 setup.sh
uv pip install --python .venv/bin/python "./textworld-1.7.0[pddl]" jericho alfworld==0.4.2
```

## 约定

- 读写文件一律写明 `encoding="utf-8"`，路径用 `pathlib`
- 数据在 `data/`，实验结果在 `results/`，都不进仓库
- 云端 API key 放在环境变量中（`DEEPSEEK_API_KEY`、`SILICONFLOW_API_KEY`），不要写进代码
