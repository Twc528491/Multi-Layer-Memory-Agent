# Project 4 Full-134 Valid-Unseen ALFWorld & Algorithm Benchmarks — Master Final Report

Generated: 2026-12-04 (`valid_unseen` full N=134, `seed=0`, `working_memory="generic"`, **0 errors across every arm**).

---

## 1. Three-Model Cross-Scale & Memory-Transfer Comparison (N=134)

| Model | Setting | Wins / N | Success Rate (95% CI) | Avg Steps (Win Steps) | Repeat Rate | Demo Coverage | Source Group |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `Qwen/Qwen3.5-4B` | `no_demo` (Bare) | 53 / 134 | 39.6% (±8.3%) | 38.4 (20.6) | 51.7% | 0.0% | `c5_model_scale_4b_134_20261203` |
| `Qwen/Qwen3.5-4B` | `full_memory_4b_self` (Self 18-ep stream, 2 rules) | 81 / 134 | 60.5% (±8.3%) | 30.4 (17.6) | 52.4% | 76.9% | `c5_model_scale_4b_134_20261203` |
| `Qwen/Qwen3.5-4B` | `full_memory_9b_bank` (9B bank + 1 rule) | 92 / 134 | 68.7% (±7.8%) | 27.1 (16.6) | 46.5% | 100.0% | `c5_model_scale_4b_134_20261203` |
| `Qwen/Qwen3.5-4B` | `full_memory_official_ds_rules` (DS 3 rules) | **96 / 134** | **71.6%** (±7.6%) | 26.4 (17.1) | 45.4% | 100.0% | `c5_model_scale_4b_134_20261203` |
| `Qwen/Qwen3-8B` | `no_demo` (Bare) | 67 / 134 | 50.0% (±8.5%) | 35.2 (20.4) | 43.2% | 0.0% | `c1_architecture_ablation134_qwen3_8b_20261203` |
| `Qwen/Qwen3-8B` | `own_memory` (ListMemory, no graph/rules) | 67 / 134 | 50.0% (±8.5%) | 34.6 (19.1) | 52.2% | 84.3% | `c1_architecture_ablation134_qwen3_8b_20261203` |
| `Qwen/Qwen3-8B` | `full_no_graph` (A+B minus Graph) | 68 / 134 | 50.7% (±8.5%) | 32.7 (15.9) | 53.6% | 100.0% | `c1_architecture_ablation134_qwen3_8b_20261203` |
| `Qwen/Qwen3-8B` | `full_memory` (9B bank + 1 rule) | 84 / 134 | 62.7% (±8.2%) | 27.1 (13.4) | 55.8% | 100.0% | `c1_architecture_ablation134_qwen3_8b_20261203` |
| `Qwen/Qwen3-8B` | `full_memory_official_ds_rules` (DS 3 rules) | 83 / 134 | 61.9% (±8.2%) | 27.1 (13.1) | 52.4% | 100.0% | `c2_consolidation_models134_qwen3_8b_20261203` |
| `Qwen/Qwen3-8B` | `full_memory_8b_self_rules` (8B self 4 rules) | **90 / 134** | **67.2%** (±8.0%) | 25.9 (14.2) | 51.0% | 100.0% | `c2_consolidation_models134_qwen3_8b_20261203` |
| `Qwen/Qwen3.5-9B` | `no_demo` (Bare) | 75 / 134 | 56.0% (±8.4%) | 34.1 (21.6) | 42.6% | 0.0% | `c6_qwen35_9b_full134_20261203` |
| `Qwen/Qwen3.5-9B` | `full_memory` (9B bank + 1 rule) | **105 / 134** | **78.4%** (±7.0%) | 24.3 (17.3) | 43.1% | 100.0% | `c6_qwen35_9b_full134_20261203` |
| `Qwen/Qwen3.5-9B` | `full_memory_official_ds_rules` (DS 3 rules) | 104 / 134 | 77.6% (±7.1%) | 25.0 (17.8) | 45.8% | 100.0% | `c6_qwen35_9b_full134_20261203` |

### Key Cross-Model McNemar Significance Tests
- **Memory gains within every model**:
  - `4B self` vs `4B no_demo`: 81 vs 53 (`+20.90 pp`, won=39, lost=11, `p=0.000090`)
  - `4B 9B-bank` vs `4B no_demo`: 92 vs 53 (`+29.10 pp`, won=48, lost=9, `p<0.000001`)
  - `4B DS-rules` vs `4B no_demo`: 96 vs 53 (`+32.09 pp`, won=49, lost=6, `p<0.000001`)
  - `8B self-rules` vs `8B no_demo`: 90 vs 67 (`+17.16 pp`, won=35, lost=12, `p=0.001089`)
  - `9B full_memory` vs `9B no_demo`: 105 vs 75 (`+22.39 pp`, won=43, lost=13, `p=0.000073`)
  - `9B DS-rules` vs `9B no_demo`: 104 vs 75 (`+21.64 pp`, won=42, lost=13, `p=0.000114`)
- **Same-generation scaling (`Qwen3.5-9B` vs `Qwen3.5-4B`) strictly holds**:
  - `no_demo`: 75 vs 53 (`+16.42 pp`, won=34, lost=12, `p=0.001641`)
  - `full_memory` (same 9B bank): 105 vs 92 (`+9.70 pp`, won=17, lost=4, `p=0.007197`)
  - `official_ds_rules`: 104 vs 96 (`+5.97 pp`, won=21, lost=13, `p=0.229481`) — DeepSeek rules narrow the 4B-to-9B gap from +16.4 pp bare to +6.0 pp!
- **Cross-generation transfer**: `Qwen3.5-4B + DS rules` (`71.6%`, 96/134) outperforms `Qwen3-8B` bare (`50.0%`), `Qwen3-8B + DS rules` (`61.9%`, +9.70 pp, `p=0.0725`), and numerically edges `Qwen3-8B + 8B self rules` (`67.2%`).

---

## 2. Summary of All 6 Conclusion Groups (`C1`–`C6`)

1. **C1 (`c1_architecture_ablation134_qwen3_8b_20261203`, N=134, `Qwen3-8B`)**:
   - Naive `own_memory` (`ListMemory`: 67/134, `50.0%`) provides zero gain over `no_demo` (`50.0%`).
   - Disabling Graph (`full_no_graph`: 68/134, `50.7%`) collapses accuracy back to baseline (`full_memory` 62.7% vs `full_no_graph` 50.7%: `+11.94 pp`, won=24, lost=8, `p=0.007000`), proving the knowledge graph is the decisive structural component.
   - `full_no_trie` (`63.4%`) and `full_no_rules` (`63.4%`) show that at 18-episode scale, graph + cosine retrieval dominate while Trie/rules do not show bottleneck saturation until scale grows or executor/consolidator alignment is right.
2. **C2 (`c2_consolidation_models134_qwen3_8b_20261203`, N=134, `Qwen3-8B`)**:
   - Consolidation effectiveness depends on executor alignment: on `Qwen3-8B`, 8B self-consolidation (4 rules, `67.2%`) beats 9B (1 rule, `62.7%`) and official DeepSeek Flash (3 rules, `61.9%`, `+5.22 pp`, won=9, lost=2, `p=0.065430`).
3. **C3 (`c3_lsh_retrieval134_qwen3_8b_20261203` + `lsh_benchmark_20261202.json`)**:
   - At 1k–20k 4096-dim vectors, Cosine LSH (16 tables, 10 bits, Multi-Probe) achieves **`99.5%–99.8%` Recall@6** while scanning only **`6.4%–6.7%`** candidates (`1.97×–3.25×` speedup).
   - End-to-end on N=134 ALFWorld: `full_lsh` `63.4%` (85/134) vs exact KNN `62.7%` (84/134), **`134/134` identical demonstrations shown**, `131/134` identical outcomes (McNemar `p=1.000`).
4. **C4 (`multi_agent134_qwen3_8b_20261202` + `multi_agent_consensus_20261202.json`)**:
   - 3×6 balanced parallel collection achieves **`3.19×` wall-clock speedup** (`504.3s` vs `1608.4s`) and raises type coverage from `64.2%` (`single_agent_18`: `53.0%`) to `100.0%` (`multi_balanced_vc`: `57.5%`).
   - Synthetic adversarial consensus benchmark: CRDT converges `20/20` (100%) out-of-order; VC/CRDT/Empirical achieve `100%` noise-poisoning resistance vs `50%` for LWW; under majority-wrong adversarial consensus (1 expert vs 3 misled), pure voting (`VC`/`CRDT`) drops to `0%` while **Empirical Arbitration** restores minority truth to **`100%`** within 6 verification rounds.
5. **C5 (`c5_model_scale_4b_134_20261203`, N=134, `Qwen3.5-4B`)**:
   - Full 4-arm evaluation: `no_demo` `39.6%` -> `full_memory_4b_self` `60.5%` (2 Pareto-validated rules) -> `full_memory_9b_bank` `68.7%` -> `full_memory_official_ds_rules` **`71.6%`**.
   - High-quality structured memory bridges weak self-generation bottlenecks (`+11.19 pp` from 4B self bank to DS rules, `p=0.016674`).
6. **C6 (`c6_qwen35_9b_full134_20261203`, N=134, `Qwen3.5-9B`)**:
   - Highest overall performance across the project: `no_demo` `56.0%` (75/134) -> `full_memory` **`78.4%`** (105/134, `p=0.000073`) and `full_memory_official_ds_rules` `77.6%` (104/134, `p=0.000114`).
