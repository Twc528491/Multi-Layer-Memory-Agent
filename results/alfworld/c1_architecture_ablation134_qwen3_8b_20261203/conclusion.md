# Conclusion 1: Memory Graph + Structure Ablation (Qwen/Qwen3-8B, N=134 valid_unseen, seed=0)

- `no_demo`: 67/134 (50.0% +- 8.5%)
- `own_memory`: 67/134 (50.0% +- 8.5%)
- `full_no_graph`: 68/134 (50.7% +- 8.5%)
- `full_no_trie`: 85/134 (63.4% +- 8.2%)
- `full_no_rules`: 85/134 (63.4% +- 8.2%)
- `full_memory`: 84/134 (62.7% +- 8.2%)
- Key finding: Removing the memory graph (`full_no_graph`) drops success by -11.94 pp (`full_memory` vs `full_no_graph`: won=24, lost=8, McNemar p=0.007000 **).
