# Multi-Layer Memory Agent

A frozen LLM agent that improves through memory consolidation and experience replay.

LLMs are inherently stateless: every episode starts from scratch, so they keep making the same mistakes. Prompting the model with past trajectories seems like an obvious fix, but on ALFWorld it yielded no improvement. LLMs need structured memory, not simple lists of previous experiences.

This is why we built a three-layer memory agent: a working stack, an episodic hash table, and a memory graph. With memory written by stronger models, it lifts Qwen3.5-4B above Qwen3.5-9B without memory, a model more than twice its size.

## Architecture

- **Working stack**: the trajectory of the current task. It is cleared at the start of each task.
- **Episodic hash table**: past experiences, indexed by task type.
- **Memory graph**: links among experiences, rules and concepts.

```mermaid
flowchart LR
    RET[Retrieval<br/>kNN, LSH, Trie] -->|context| LLM[Frozen LLM]
    LLM <--> ENV([ALFWorld])
    subgraph MEM[Memory]
        direction LR
        STK[Working stack] -->|episode ends| HT[Episodic hash table]
        HT -->|consolidate| GR[Memory graph]
    end
    LLM --> STK
    MEM --> RET
```

Retrieval returns experiences, rules and hints for the current task, using cosine kNN, cosine LSH and a trie. Consolidation uses an LLM summarizer to propose rules from experiences, and a validator that tests each rule before it is kept.

The full design is in the [architecture document](Project%204%20架构文档：LLM%20Agent%20记忆与进化系统.md) (Chinese).

## Results

All results are on ALFWorld `valid_unseen` (134 tasks, seed 0). The model weights are frozen; only the memory changes. The 95% confidence interval on each success rate is roughly ±7 to ±8 percentage points.

### Qwen3.5-4B and Qwen3.5-9B

Memory has two parts, and each can come from a different model. The bank is the set of experiences stored from a model's own play. Rules are lessons distilled from those experiences by a summarizer and kept only if a validator confirms they help.

```mermaid
flowchart LR
    A["Model A<br/>plays episodes"] -->|bank written by A| BK[Bank<br/>experiences]
    BK --> B["Model B<br/>summarizer + validator"]
    B -->|rules written by B| RU[Rules]
    BK --> M[Memory]
    RU --> M
    M --> C["Model C<br/>solves tasks"]
```

| Model | Memory | Success |
| --- | --- | --- |
| Qwen3.5-4B | none | 39.6% |
| Qwen3.5-4B | written by itself | 60.5% |
| Qwen3.5-4B | bank written by Qwen3.5-9B | 68.7% |
| Qwen3.5-4B | rules written by DeepSeek | 71.6% |
| Qwen3.5-9B | none | 56.0% |
| Qwen3.5-9B | written by itself (bank and rule) | 78.4% |

Qwen3.5-4B with the 9B-written bank beats Qwen3.5-9B without memory (McNemar exact test, p = 0.033). With DeepSeek-written rules, p = 0.0075.

### Ablation and rule source: Qwen3-8B

These two experiments use Qwen3-8B, not the Qwen3.5 models above.

Architecture ablation:

| Configuration | Success |
| --- | --- |
| No memory | 50.0% |
| List memory (past trajectories only) | 50.0% |
| Full memory without graph | 50.7% |
| Full memory without trie | 63.4% |
| Full memory without rules | 63.4% |
| Full memory | 62.7% |

Removing the graph costs 11.94 percentage points (p = 0.007).

Who writes the rules:

| Rule writer | Success |
| --- | --- |
| Qwen3-8B itself | 67.2% |
| Qwen3.5-9B | 62.7% |
| DeepSeek | 61.9% |

Stronger ≠ Better: a model's own rules outperformed rules written by stronger models. Qwen3-8B's own rules beat DeepSeek's by 5.22 percentage points (p = 0.065).

Full tables, per-episode trajectories and statistics are in `results/`.

## Repository layout

| Path | Contents |
| --- | --- |
| `memory/` | Working stack, episodic table, memory graph, `MemorySystem` |
| `index/` | Embedder, kNN, LSH, trie, consolidator |
| `agent/` | Agent loop and the list-memory baseline |
| `envs/`, `llm/` | ALFWorld environment and LLM clients |
| `experiments/` | Experiment runners and comparison scripts |
| `config.py` | Shared configuration |
| `results/` | Experiment outputs and summaries |

## Team

Three members split the work by module:

- **Member A**: `memory/`, the working stack, episodic hash table, memory graph and `MemorySystem`.
- **Member B**: `index/`, the embedder, kNN, LSH, trie and consolidator.
- **Member C**: `envs/`, `llm/`, `agent/` and `experiments/`, the ALFWorld loop, rule validation and all experiments.

Module interfaces are defined in [docs/接口约定.md](docs/%E6%8E%A5%E5%8F%A3%E7%BA%A6%E5%AE%9A.md) (Chinese).

## Quick start

Python 3.10 or newer. ALFWorld requires WSL2 or macOS.

```bash
pip install -r requirements.txt
python -m pytest -q    # tests; no API requests
```

Cloud API keys go in environment variables (`DEEPSEEK_API_KEY`, `SILICONFLOW_API_KEY`), never in code.

### Running ALFWorld

```bash
alfworld-download --data-dir data/alfworld     # about 2 GB
python -m experiments.alfworld_compare --model qwen3.5:4b --test 6 --stream 6 --demo-pool 5   # small trial run
python -m experiments.alfworld_compare --model <model> --provider siliconflow                 # default: 30 test episodes, 60 stream episodes
python -m experiments.alfworld_compare --resume results/alfworld/<run-directory>              # resume an interrupted run
```

Each configuration writes to `<out>/<config>/`: `episodes.jsonl` holds every episode's full trajectory with a heuristic failure label, and `summary.md` holds the aggregate. Models of 4B and above use the SiliconFlow cloud API, so set `SILICONFLOW_API_KEY` first.

### macOS installation

`pip install alfworld` fails on macOS in three ways. Install in this order:

1. If the command-line tools' SDK is newer than the linker, building jericho and fast-downward fails with `libSystem.tbd: unknown architecture`. Point `SDKROOT` at an older SDK (see `ls /Library/Developer/CommandLineTools/SDKs/`).
2. `setup.sh` in TextWorld 1.7.0 downloads an Inform 7 package from emshort.com, which often fails. ALFWorld uses PDDL games and does not need Inform 7: download the `textworld==1.7.0` sdist, change `setup.sh` to a single `echo`, and install from the extracted directory.
3. Finally, install `jericho` and `alfworld==0.4.2`.

```bash
uv venv --python 3.12 .venv
export SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk
uv pip install --python .venv/bin/python -r requirements.txt fast-downward-textworld
uvx pip download textworld==1.7.0 --no-deps && tar xzf textworld-1.7.0.tar.gz   # then edit setup.sh as in step 2
uv pip install --python .venv/bin/python "./textworld-1.7.0[pddl]" jericho alfworld==0.4.2
```

## Conventions

- Always pass `encoding="utf-8"` when reading or writing files, and use `pathlib` for paths.
- `data/` and `results/` raw outputs stay out of the repository.
