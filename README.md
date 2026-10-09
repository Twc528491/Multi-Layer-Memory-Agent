# LLM Agent 记忆与进化系统

设计见 [架构文档](Project%204%20架构文档：LLM%20Agent%20记忆与进化系统.md)。代码兼容 Python 3.10+，Windows、WSL2、macOS 均可运行（ALFWorld 除外，需要 WSL2 或 macOS）。

## 目录与负责人

| 目录 | 负责 | 状态 |
| --- | --- | --- |
| `config.py` | 三人共用 | 已写入文档中的全部初始值 |
| `memory/` | A | `entry.py` 已定稿；其余为接口桩 |
| `index/` | B | 接口桩 |
| `envs/`、`llm/`、`agent/`、`experiments/` | C | GSM8K 部分可运行；ALFWorld 第 5 周接入 |

`agent/list_memory.py` 是 A、B 完成前代替 `MemorySystem` 的简单列表记忆。

## 常用命令

```bash
pip install -r requirements.txt
python -m envs.gsm8k_env download              # 下载 GSM8K 到 data/gsm8k/
python -m unittest discover -s tests -t .      # 运行测试（不需要数据集和 Ollama）
python -m experiments.trial models --models qwen3.5:2b qwen3.5:4b   # 第 1 周试跑
python -m experiments.run --config no_memory --model qwen3.5:4b     # 实验
```

## 约定

- 读写文件一律写明 `encoding="utf-8"`，路径用 `pathlib`
- 数据在 `data/`，实验结果在 `results/`，都不进仓库
- 云端 API key 放在环境变量中（`DEEPSEEK_API_KEY`、`SILICONFLOW_API_KEY`），不要写进代码
