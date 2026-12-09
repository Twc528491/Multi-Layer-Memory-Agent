# Conclusion 6: Qwen/Qwen3.5-9B Full-134 Valid-Unseen Evaluation (N=134, seed=0)

All 3 arms evaluated on the exact 134 `valid_unseen` episodes with 0 errors:

| 配置 | 局数 | 成功率 | 95% CI | 平均步数 | 成功局步数 | 无效动作率 | 打转率 | 有同类成功示范 | 经验流成功 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| no_demo | 134 | 56.0% | ±8.4% | 34.1 | 21.6 | 11.3% | 42.6% | 0% | - |
| full_memory | 134 | 78.4% | ±7.0% | 24.3 | 17.3 | 9.0% | 43.1% | 100% | - |
| full_memory_official_ds_rules | 134 | 77.6% | ±7.1% | 25.0 | 17.8 | 11.7% | 45.8% | 100% | - |

**按任务类型的成功局数**

| 配置 | pick | look | clean | heat | cool | pick_two |
| --- | --- | --- | --- | --- | --- | --- |
| no_demo | 24/24 | 12/18 | 13/31 | 7/23 | 8/21 | 11/17 |
| full_memory | 22/24 | 18/18 | 20/31 | 21/23 | 18/21 | 6/17 |
| full_memory_official_ds_rules | 22/24 | 18/18 | 20/31 | 20/23 | 17/21 | 7/17 |

**失败分类（启发式）**

| 配置 | invalid_actions | target_not_found | found_not_taken | wrong_procedure | error |
| --- | --- | --- | --- | --- | --- |
| no_demo | 3 | 12 | 7 | 37 | 0 |
| full_memory | 1 | 6 | 2 | 20 | 0 |
| full_memory_official_ds_rules | 3 | 6 | 3 | 18 | 0 |


## Exact Paired McNemar Tests

- **9B full_memory vs 9B no_demo**: 105/134 vs 75/134 (`+22.39 pp`, won=43, lost=13, `p=0.000073`)
- **9B official_ds_rules vs 9B no_demo**: 104/134 vs 75/134 (`+21.64 pp`, won=42, lost=13, `p=0.000114`)
- **9B full_memory vs 9B official_ds_rules**: 105/134 vs 104/134 (`+0.75 pp`, won=10, lost=9, `p=1.000000`)
- **9B no_demo vs 8B no_demo**: 75/134 vs 67/134 (`+5.97 pp`, won=29, lost=21, `p=0.322236`)
- **9B full_memory vs 8B full_memory (same 9B bank)**: 105/134 vs 84/134 (`+15.67 pp`, won=29, lost=8, `p=0.000753`)
- **9B official_ds_rules vs 8B official_ds_rules (same DS bank)**: 104/134 vs 83/134 (`+15.67 pp`, won=30, lost=9, `p=0.001065`)
- **9B full_memory vs 4B full_memory_9b_bank (same-gen Qwen3.5)**: 105/134 vs 92/134 (`+9.70 pp`, won=17, lost=4, `p=0.007197`)
- **9B official_ds_rules vs 4B official_ds_rules (same-gen Qwen3.5)**: 104/134 vs 96/134 (`+5.97 pp`, won=21, lost=13, `p=0.229481`)
