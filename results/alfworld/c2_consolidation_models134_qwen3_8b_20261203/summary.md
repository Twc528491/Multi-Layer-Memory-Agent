| 配置 | 局数 | 成功率 | 95% CI | 平均步数 | 成功局步数 | 无效动作率 | 打转率 | 有同类成功示范 | 经验流成功 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| no_demo | 134 | 50.0% | ±8.5% | 35.2 | 20.4 | 11.6% | 43.2% | 0% | - |
| full_no_rules | 134 | 63.4% | ±8.2% | 27.2 | 14.0 | 5.7% | 55.4% | 100% | - |
| full_memory_9b_rules | 134 | 62.7% | ±8.2% | 27.1 | 13.4 | 7.4% | 55.8% | 100% | - |
| full_memory_official_ds_rules | 134 | 61.9% | ±8.2% | 27.1 | 13.1 | 8.2% | 52.4% | 100% | - |
| full_memory_8b_self_rules | 134 | 67.2% | ±8.0% | 25.9 | 14.2 | 5.7% | 51.0% | 100% | - |

**按任务类型的成功局数**

| 配置 | pick | look | clean | heat | cool | pick_two |
| --- | --- | --- | --- | --- | --- | --- |
| no_demo | 20/24 | 10/18 | 11/31 | 14/23 | 9/21 | 3/17 |
| full_no_rules | 20/24 | 15/18 | 20/31 | 15/23 | 13/21 | 2/17 |
| full_memory_9b_rules | 20/24 | 15/18 | 20/31 | 15/23 | 13/21 | 1/17 |
| full_memory_official_ds_rules | 19/24 | 15/18 | 19/31 | 15/23 | 13/21 | 2/17 |
| full_memory_8b_self_rules | 19/24 | 15/18 | 21/31 | 16/23 | 14/21 | 5/17 |

**失败分类（启发式）**

| 配置 | invalid_actions | target_not_found | found_not_taken | wrong_procedure | error |
| --- | --- | --- | --- | --- | --- |
| no_demo | 9 | 21 | 12 | 25 | 0 |
| full_no_rules | 1 | 30 | 6 | 12 | 0 |
| full_memory_9b_rules | 2 | 27 | 6 | 15 | 0 |
| full_memory_official_ds_rules | 3 | 29 | 4 | 15 | 0 |
| full_memory_8b_self_rules | 0 | 30 | 4 | 10 | 0 |
