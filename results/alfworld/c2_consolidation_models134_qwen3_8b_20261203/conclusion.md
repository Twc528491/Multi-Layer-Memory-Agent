# Conclusion 2: Consolidation Model Specialization (Qwen/Qwen3-8B, N=134 valid_unseen, seed=0)

- `no_demo`: 67/134 (50.0% +- 8.5%)
- `full_no_rules`: 85/134 (63.4% +- 8.2%)
- `full_memory_9b_rules`: 84/134 (62.7% +- 8.2%, 1 rule)
- `full_memory_official_ds_rules`: 83/134 (61.9% +- 8.2%, 3 rules)
- `full_memory_8b_self_rules`: 90/134 (67.2% +- 8.0%, 4 rules)
- Key finding: `Qwen/Qwen3-8B` self-consolidated rules reach 67.2% (+17.16 pp vs `no_demo`, McNemar won=35, lost=12, p=0.001089 **; +5.22 pp vs `full_memory_official_ds_rules`, won=9, lost=2, p=0.065430).
