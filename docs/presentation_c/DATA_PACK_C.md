# Module C Presentation Data & Figure Pack (English Edition)

> Scope: Project 4 Final Defense — **Module C (Integration, Engineering Trade-offs, Full-Scale Evaluation, Extensions & Demo)**.  
> Evaluation Protocol: ALFWorld `valid_unseen` full split **N = 134**, `seed = 0`, `working_memory = "generic"`, **0 errors across every arm**, exact paired McNemar tests.

---

## 1. Slide-to-Figure Mapping

| Slide / Section | Figure Asset (`docs/presentation_c/figures/`) | Core Takeaway |
| --- | --- | --- |
| **Opening (C)** | Architecture overview diagram (A + B + C) | Stateless LLMs + naive `ListMemory` yield zero gain (`50.0%` vs `50.0%`); structured associative memory + evolution is required |
| **Integration & Benchmark Selection** | Tables 6.1 & 6.2 (Pilot timing & GSM8K) | Generic working memory + Pareto replay gate + read-only eval isolation; full N=134 ALFWorld provides tight CIs & true multi-step signal |
| **Finding 1: C1 Architecture Ablation** | `fig1_c1_architecture_ablation.png` | Removing the knowledge graph drops success from `62.7%` to `50.7%` (`p = 0.007`), proving the graph is the decisive structural component |
| **Finding 2: C2 Consolidation Alignment** | `fig2_c2_consolidation_alignment.png` | Rule usefulness depends on executor alignment: `Qwen3-8B` self-consolidated rules (4 rules) reach `67.2%` (`+17.2 pp, p = 0.001`) |
| **Finding 3: C5 + C6 Scaling & Transfer** | `fig3_c5_c6_cross_scale_transfer.png` + `fig4_per_task_type_heatmap.png` | Same-gen scaling holds (`9B 78.4% > 4B 68.7%, p = 0.0072`); cross-model memory + DS rules lift `4B` by `+32.1 pp` to `71.6%` |
| **Extra 1: Cosine LSH (C3)** | `fig5_c3_lsh_benchmark.png` | Up to `3.25×` speedup at `N=10k, dim=4096` (`99.5%–99.8%` Recall@6); `134/134` identical retrieved demos end-to-end (`p = 1.000`) |
| **Extra 2: Multi-Agent & Consensus (C4)** | `fig6_c4_multi_agent_consensus.png` | `3×6` parallel collection achieves `3.19×` speedup and restores `100%` coverage; Empirical Arbitration restores minority truth to `100%` in 6 rounds |
| **Live Demo (60s)** | Observatory Dashboard (`http://127.0.0.1:8765`) | Overview table, synchronized bare-vs-memory trajectory replay + graph view, LSH & Multi-Agent extension panels |

---

## 2. Master Cross-Scale & Memory-Transfer Comparison (N = 134)

| Model | Setting | Wins / N | Success Rate (±95% CI) | Mean Steps (All / Solved) | Invalid Rate | Repeat Rate | Demo Coverage | Source Group |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Qwen/Qwen3.5-4B` | `no_demo` (Bare) | 53 / 134 | 39.6% (±8.3%) | 38.4 / 20.6 | 9.0% | 51.7% | 0.0% | `c5_model_scale_4b_134_20261203` |
| `Qwen/Qwen3.5-4B` | `full_memory_4b_self` (Self 18-ep, 2 rules) | 81 / 134 | 60.5% (±8.3%) | 30.4 / 17.6 | 10.8% | 52.4% | 76.9% | `c5_model_scale_4b_134_20261203` |
| `Qwen/Qwen3.5-4B` | `full_memory_9b_bank` (9B bank + 1 rule) | 92 / 134 | 68.7% (±7.8%) | 27.1 / 16.6 | 11.7% | 46.5% | 100.0% | `c5_model_scale_4b_134_20261203` |
| `Qwen/Qwen3.5-4B` | `full_memory_official_ds_rules` (DS 3 rules) | **96 / 134** | **71.6%** (±7.6%) | 26.4 / 17.1 | 11.1% | 45.4% | 100.0% | `c5_model_scale_4b_134_20261203` |
| `Qwen/Qwen3-8B` | `no_demo` (Bare) | 67 / 134 | 50.0% (±8.5%) | 35.2 / 20.4 | 11.6% | 43.2% | 0.0% | `c1_architecture_ablation134_qwen3_8b_20261203` |
| `Qwen/Qwen3-8B` | `own_memory` (`ListMemory`) | 67 / 134 | 50.0% (±8.5%) | 34.6 / 19.1 | 9.1% | 52.2% | 84.3% | `c1_architecture_ablation134_qwen3_8b_20261203` |
| `Qwen/Qwen3-8B` | `full_no_graph` (No Graph) | 68 / 134 | 50.7% (±8.5%) | 32.7 / 15.9 | 8.1% | 53.6% | 100.0% | `c1_architecture_ablation134_qwen3_8b_20261203` |
| `Qwen/Qwen3-8B` | `full_memory` (9B bank + 1 rule) | 84 / 134 | 62.7% (±8.2%) | 27.1 / 13.4 | 7.4% | 55.8% | 100.0% | `c1_architecture_ablation134_qwen3_8b_20261203` |
| `Qwen/Qwen3-8B` | `full_memory_official_ds_rules` (DS 3 rules) | 83 / 134 | 61.9% (±8.2%) | 27.1 / 13.1 | 8.2% | 52.4% | 100.0% | `c2_consolidation_models134_qwen3_8b_20261203` |
| `Qwen/Qwen3-8B` | `full_memory_8b_self_rules` (8B self 4 rules) | **90 / 134** | **67.2%** (±8.0%) | 25.9 / 14.2 | 5.7% | 51.0% | 100.0% | `c2_consolidation_models134_qwen3_8b_20261203` |
| `Qwen/Qwen3.5-9B` | `no_demo` (Bare) | 75 / 134 | 56.0% (±8.4%) | 34.1 / 21.6 | 11.3% | 42.6% | 0.0% | `c6_qwen35_9b_full134_20261203` |
| `Qwen/Qwen3.5-9B` | `full_memory` (9B bank + 1 rule) | **105 / 134** | **78.4%** (±7.0%) | 24.3 / 17.3 | 9.0% | 43.1% | 100.0% | `c6_qwen35_9b_full134_20261203` |
| `Qwen/Qwen3.5-9B` | `full_memory_official_ds_rules` (DS 3 rules) | 104 / 134 | 77.6% (±7.1%) | 25.0 / 17.8 | 11.7% | 45.8% | 100.0% | `c6_qwen35_9b_full134_20261203` |

### Key Paired Exact McNemar Tests

| Comparison | Wins Pair | Delta | Discordant (`won / lost`) | `p`-value | Takeaway |
| --- | --- | --- | --- | --- | --- |
| `8B full_memory` vs. `8B full_no_graph` | 84 vs. 68 | `+11.94 pp` | `24 / 8` | `0.007000` | Knowledge graph is indispensable |
| `8B self_rules` vs. `8B no_demo` | 90 vs. 67 | `+17.16 pp` | `35 / 12` | `0.001089` | Executor-aligned rules maximize 8B accuracy |
| `8B self_rules` vs. `8B ds_rules` | 90 vs. 83 | `+5.22 pp` | `9 / 2` | `0.065430` | Self-distilled rules outperform mismatched stronger consolidator |
| `4B self` vs. `4B no_demo` | 81 vs. 53 | `+20.90 pp` | `39 / 11` | `0.000090` | Significant gains even from self-collected memory |
| `4B 9b_bank` vs. `4B no_demo` | 92 vs. 53 | `+29.10 pp` | `48 / 9` | `< 0.000001` | High-coverage bank overcomes weak exploration |
| `4B ds_rules` vs. `4B no_demo` | 96 vs. 53 | **`+32.09 pp`** | `49 / 6` | `< 0.000001` | Largest absolute gain across all experiments |
| `4B ds_rules` vs. `4B self` | 96 vs. 81 | `+11.19 pp` | `25 / 10` | `0.016674` | Cross-model memory transfer beats self-collection |
| `9B full_memory` vs. `9B no_demo` | 105 vs. 75 | `+22.39 pp` | `43 / 13` | `0.000073` | Strongest model still gains `+22.4 pp` |
| `9B ds_rules` vs. `9B no_demo` | 104 vs. 75 | `+21.64 pp` | `42 / 13` | `0.000114` | Both rule sets reach ~78% ceiling |
| `9B no_demo` vs. `4B no_demo` (same-gen) | 75 vs. 53 | `+16.42 pp` | `34 / 12` | `0.001641` | Base capability gap within Qwen3.5 family |
| `9B full_memory` vs. `4B 9b_bank` (same-gen) | 105 vs. 92 | `+9.70 pp` | `17 / 4` | `0.007197` | Monotonic same-gen scaling with identical bank |
| `9B ds_rules` vs. `4B ds_rules` (same-gen) | 104 vs. 96 | `+5.97 pp` | `21 / 13` | `0.229481` | DS rules compress the 4B–9B gap from 16.4 pp to 6.0 pp |

---

## 3. Architecture Ablation & Per-Task Breakdown

### Table 3.1 C1 Architecture Ablation (`Qwen/Qwen3-8B`, N = 134)

| Arm | Wins / 134 | Success | Steps (All / Solved) | Invalid Rate | Repeat Rate | Failures (`not_found` / `wrong_proc` / `not_taken` / `invalid`) |
| --- | --- | --- | --- | --- | --- | --- |
| `no_demo` | 67 / 134 | 50.0% | 35.2 / 20.4 | 11.6% | 43.2% | 21 / 25 / 12 / 9 |
| `own_memory` | 67 / 134 | 50.0% | 34.6 / 19.1 | 9.1% | 52.2% | 34 / 21 / 7 / 5 |
| `full_no_graph` | 68 / 134 | 50.7% | 32.7 / 15.9 | 8.1% | 53.6% | 42 / 13 / 6 / 5 |
| `full_no_trie` | 85 / 134 | 63.4% | 26.9 / 13.7 | 7.5% | 55.7% | 27 / 14 / 6 / 2 |
| `full_no_rules` | 85 / 134 | 63.4% | 27.2 / 14.0 | 5.7% | 55.4% | 30 / 12 / 6 / 1 |
| `full_memory` | 84 / 134 | 62.7% | 27.1 / 13.4 | 7.4% | 55.8% | 27 / 15 / 6 / 2 |

### Table 3.2 Per-Task Breakdown (`fig4_per_task_type_heatmap.png`)

| Arm | `pick` (24) | `look` (18) | `clean` (31) | `heat` (23) | `cool` (21) | `pick_two` (17) | Overall (134) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `4B Bare` | 22/24 (92%) | 6/18 (33%) | 9/31 (29%) | 4/23 (17%) | 9/21 (43%) | 3/17 (18%) | 53/134 (`39.6%`) |
| `4B + DS Rules` | 22/24 (92%) | 13/18 (72%) | 19/31 (61%) | 19/23 (83%) | 19/21 (90%) | 4/17 (24%) | 96/134 (`71.6%`) |
| `8B Bare` | 20/24 (83%) | 10/18 (56%) | 11/31 (35%) | 14/23 (61%) | 9/21 (43%) | 3/17 (18%) | 67/134 (`50.0%`) |
| `8B + Self Rules` | 19/24 (79%) | 15/18 (83%) | 21/31 (68%) | 16/23 (70%) | 14/21 (67%) | 5/17 (29%) | 90/134 (`67.2%`) |
| `9B Bare` | 24/24 (100%) | 12/18 (67%) | 13/31 (42%) | 7/23 (30%) | 8/21 (38%) | 11/17 (65%) | 75/134 (`56.0%`) |
| `9B Full Memory` | 22/24 (92%) | 18/18 (100%) | 20/31 (65%) | 21/23 (91%) | 18/21 (86%) | 6/17 (35%) | 105/134 (`78.4%`) |

---

## 4. Extra 1 (C3): Cosine LSH Scaling & End-to-End Parity

### Table 4.1 High-Dimensional Scaling Benchmark (`dim = 4096`, `k = 6`, `16T × 10b + Multi-Probe`)

| Index Size `N` | Exact KNN Mean | Cosine LSH Mean | Speedup | Recall@6 | Candidate Ratio | Non-Empty Buckets / Mean Size |
| --- | --- | --- | --- | --- | --- | --- |
| `1,000` | `0.461 ms` | `0.235 ms` | **`1.97×`** | `99.83%` | `6.63%` | 6,657 / 2.40 |
| `5,000` | `2.365 ms` | `0.808 ms` | **`2.93×`** | `99.83%` | `6.58%` | 11,857 / 6.75 |
| `10,000` | `4.713 ms` | `1.448 ms` | **`3.25×`** | `99.50%` | `6.70%` | 13,666 / 11.71 |
| `20,000` | `10.069 ms` | `3.967 ms` | **`2.54×`** | `99.67%` | `6.37%` | 14,908 / 21.46 |

### Table 4.2 Trade-off at `N = 10,000` (`fig5_c3_lsh_benchmark.png` Right)

| Config (`Tables × Bits`, `Multi-Probe`) | Exact KNN (ms) | LSH (ms) | Speedup | Recall@6 | Candidate Ratio |
| --- | --- | --- | --- | --- | --- |
| `16T × 8b + MP` | 5.270 | 3.820 | `1.38×` | `100.00%` | 19.65% |
| `24T × 10b + MP` | 4.569 | 1.718 | `2.66×` | `99.83%` | 8.78% |
| **`16T × 10b + MP` (Default)** | 4.997 | 1.473 | **`3.39×`** | **`99.50%`** | **6.70%** |
| `8T × 10b + MP` | 4.620 | 0.893 | `5.17×` | `96.00%` | 4.38% |
| `16T × 12b + MP` | 4.725 | 0.720 | `6.56×` | `98.33%` | 3.13% |
| `16T × 10b` (No Multi-Probe) | 4.768 | 0.751 | `6.35×` | `90.50%` | 3.34% |

- **ALFWorld N=134 End-to-End Parity (`c3_lsh_retrieval134_qwen3_8b_20261203`)**: `full_lsh` `63.4%` (85/134, 27.0 mean steps) vs. Exact KNN `62.7%` (84/134, 27.1 mean steps); **`134/134` identical retrieved demonstrations**, `131/134` identical episode outcomes (McNemar `won=2, lost=1, p=1.000000`).

---

## 5. Extra 2 (C4): Multi-Agent Parallel Sharing & Conflict Resolution

### Table 5.1 Real ALFWorld Collection & Test Performance (`multi_agent134_qwen3_8b_20261202`, `Qwen3-8B`, N = 134)

| Arm | Collection Setup | Wall-Clock Time | Speedup | Active Shared | Coverage | Wins / 134 | Mean Steps |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `no_demo` | Zero memory baseline | - | - | - | 0.0% | 67/134 (`50.0%`) | 35.2 |
| `single_agent_18` | Sequential 18 ep | `1608.38s` | `1.00×` | 22 (4/6 types) | 64.2% | 71/134 (`53.0%`) | 31.4 |
| `multi_balanced_vc` | 3×6 Balanced + VC | **`504.32s`** | **`3.19×`** | 16 (1 conflict) | **100.0%** | **77/134 (`57.5%`)** | **30.7** |
| `multi_balanced_emp` | 3×6 Balanced + Empirical | **`504.32s`** | **`3.19×`** | 17 (1 resolved) | **100.0%** | 73/134 (`54.5%`) | 30.9 |
| `multi_specialized_vc` | 3×6 Specialized + VC | `538.38s` | `2.99×` | 22 (1 conflict) | 87.3% | 69/134 (`51.5%`) | 33.8 |

### Table 5.2 Adversarial Consensus Benchmark (`multi_agent_consensus_20261202.json`)

| Scenario | Key Metric | `LWW` | `Vector Clock` | `CRDT` | `Empirical Arbitration` |
| --- | --- | --- | --- | --- | --- |
| **A: Normal Parallel Merge** | Task-type coverage (no-sharing `33.3%`) | - | **100.0%** | **100.0%** (`20/20` out-of-order convergence) | **100.0%** |
| **B: Minority Noise Poisoning** | Poisoning resistance (20 topics) | 50.0% (10/20) | **100.0%** (20/20) | **100.0%** (20/20) | **100.0%** (20/20) |
| **C: Majority-Wrong (1 vs. 3)** | Minority truth retention (R0 → R2 → R4 → R6 → R12) | `50% → 50%` | `0% → 0%` | `0% → 0%` | **`0% → 60% → 90% → 100% → 100%`** |

---

## 6. Reference Costs & Pilot Context

1. **18-Episode Experience Stream & Inference Latency (`abc18_qwen35_9b_20261202`)**:
   - `Qwen3.5-9B` 18-episode collection took **`1834.3s` (30.6 min)**, consuming `1,191,225` tokens (`13/18` stream wins).
   - Across the paired 12-episode pilot (`valid_unseen`), structured memory reduced mean inference latency per episode from **`152.1s` (`no_demo`) to `81.7s` (`full_memory`)** while raising success from `50.0%` (6/12) to `83.3%` (10/12).
2. **Why GSM8K Served Only as a Diagnostic Pilot (`results/gsm8k/local_20261202_list`)**:
   - Model: `ollama:qwen3.5-0.8b-q8-local`, `list_memory` (`n = 50`): Checkpoint 0 `46.0%` (±`13.81%`), Checkpoint 30 `56.0%` (±`13.76%`), Checkpoint 60 `52.0%` (±`13.85%`).
   - Wide ~`±14%` confidence intervals and single-step arithmetic cannot meaningfully separate graph/procedural memory from stateless reasoning, motivating our shift to full-134 ALFWorld.
