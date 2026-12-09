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
