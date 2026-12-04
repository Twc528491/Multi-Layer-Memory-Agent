# Conclusion 5: Cross-Model Scale & Memory Transfer (`Qwen/Qwen3.5-4B`, N=134, seed=0)

- 4B self-consolidation: validated 5 candidate rules across 3 cycles, Pareto gate kept **2** rules.

| 配置 | 局数 | 成功率 | 95% CI | 平均步数 | 成功局步数 | 无效动作率 | 打转率 | 有同类成功示范 | 经验流成功 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| no_demo | 134 | 39.6% | ±8.3% | 38.4 | 20.6 | 9.0% | 51.7% | 0% | - |
| full_memory_4b_self | 134 | 60.5% | ±8.3% | 30.4 | 17.6 | 10.8% | 52.4% | 77% | 8/18 |
| full_memory_9b_bank | 134 | 68.7% | ±7.8% | 27.1 | 16.6 | 11.7% | 46.5% | 100% | - |
| full_memory_official_ds_rules | 134 | 71.6% | ±7.6% | 26.4 | 17.1 | 11.1% | 45.4% | 100% | - |

**按任务类型的成功局数**

| 配置 | pick | look | clean | heat | cool | pick_two |
| --- | --- | --- | --- | --- | --- | --- |
| no_demo | 22/24 | 6/18 | 9/31 | 4/23 | 9/21 | 3/17 |
| full_memory_4b_self | 22/24 | 6/18 | 16/31 | 14/23 | 20/21 | 3/17 |
| full_memory_9b_bank | 23/24 | 13/18 | 18/31 | 19/23 | 17/21 | 2/17 |
| full_memory_official_ds_rules | 22/24 | 13/18 | 19/31 | 19/23 | 19/21 | 4/17 |

**失败分类（启发式）**

| 配置 | invalid_actions | target_not_found | found_not_taken | wrong_procedure | error |
| --- | --- | --- | --- | --- | --- |
| no_demo | 5 | 23 | 13 | 40 | 0 |
| full_memory_4b_self | 3 | 11 | 8 | 31 | 0 |
| full_memory_9b_bank | 3 | 7 | 6 | 26 | 0 |
| full_memory_official_ds_rules | 3 | 7 | 4 | 24 | 0 |


## Exact Paired McNemar Tests

- **4B self vs 4B no_demo**: 81/134 vs 53/134 (`+20.90 pp`, won=39, lost=11, `p=0.000090`)
- **4B 9b_bank vs 4B no_demo**: 92/134 vs 53/134 (`+29.10 pp`, won=48, lost=9, `p=0.000000`)
- **4B official_ds_rules vs 4B no_demo**: 96/134 vs 53/134 (`+32.09 pp`, won=49, lost=6, `p=0.000000`)
- **4B 9b_bank vs 4B self**: 92/134 vs 81/134 (`+8.21 pp`, won=21, lost=10, `p=0.070756`)
- **4B official_ds_rules vs 4B self**: 96/134 vs 81/134 (`+11.19 pp`, won=25, lost=10, `p=0.016674`)
- **4B official_ds_rules vs 4B 9b_bank**: 96/134 vs 92/134 (`+2.99 pp`, won=13, lost=9, `p=0.523467`)
- **4B official_ds_rules vs 8B official_ds_rules (cross-gen)**: 96/134 vs 83/134 (`+9.70 pp`, won=29, lost=16, `p=0.072454`)
- **4B official_ds_rules vs 8B 8b_self_rules (4B+DS vs best 8B)**: 96/134 vs 90/134 (`+4.48 pp`, won=26, lost=20, `p=0.461391`)
- **9B no_demo vs 4B no_demo (same-gen Qwen3.5)**: 75/134 vs 53/134 (`+16.42 pp`, won=34, lost=12, `p=0.001641`)
- **9B full_memory vs 4B 9b_bank (same-gen Qwen3.5)**: 105/134 vs 92/134 (`+9.70 pp`, won=17, lost=4, `p=0.007197`)
- **9B official_ds_rules vs 4B official_ds_rules (same-gen Qwen3.5)**: 104/134 vs 96/134 (`+5.97 pp`, won=21, lost=13, `p=0.229481`)
