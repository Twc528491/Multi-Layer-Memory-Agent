# Conclusion 3: Cosine LSH Retrieval Parity vs Exact KNN (Qwen/Qwen3-8B, N=134 valid_unseen, seed=0)

- `no_demo`: 67/134 (50.0% +- 8.5%)
- `full_memory`: 84/134 (62.7% +- 8.2%)
- `full_lsh`: 85/134 (63.4% +- 8.2%)
- Key finding: LSH matches exact KNN demonstrations 134/134 (`same_shown=134/134`), achieves 131/134 identical outcomes (McNemar +0.74 pp, won=2, lost=1, p=1.000000).
