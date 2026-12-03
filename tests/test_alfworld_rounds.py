import json
import tempfile
import unittest
from pathlib import Path

from experiments.alfworld_rounds import analyze, load_runs, permutation_p, render, sign_test_p

IDS = [f"valid_unseen/pick_and_place_simple-Apple-None-Fridge-{i}/trial_x" for i in range(4)]


def write_run(root: Path, results: dict[str, list[bool | None]]) -> Path:
    """None 表示这一局接口出错。"""
    for cfg, wins in results.items():
        (root / cfg).mkdir(parents=True)
        with (root / cfg / "episodes.jsonl").open("w", encoding="utf-8") as f:
            for tid, ok in zip(IDS, wins):
                f.write(json.dumps({"task_id": tid, "phase": "test", "success": bool(ok), "steps": 10 if ok else 50,
                                    "invalid": 0, "repeats": 0, "error": "无法连接" if ok is None else None,
                                    "trajectory": [{"action": "go to a 1", "obs": "nothing"}]}) + "\n")
    return root


class TestRounds(unittest.TestCase):
    def test_counts_and_pairs(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            r1 = write_run(d / "r1", {"no_demo": [True, False, False, False], "working_memory": [True, True, False, True]})
            r2 = write_run(d / "r2", {"no_demo": [True, False, True, False], "working_memory": [True, True, False, False],
                                      "generic_working_memory": [False] * 4})     # 只有一轮有的配置不参与
            res = analyze(load_runs([r1, r2]))
            rows = {r["config"]: r for r in res["rows"]}
            self.assertEqual(set(rows), {"no_demo", "working_memory"})
            self.assertEqual((rows["no_demo"]["success"], rows["no_demo"]["total"]), (3, 8))
            self.assertEqual(rows["working_memory"]["per_round"], [3, 2])
            self.assertEqual(res["per_game"]["no_demo"], [2, 0, 1, 0])
            self.assertEqual(res["per_game"]["working_memory"], [2, 2, 0, 1])
            self.assertEqual((rows["no_demo"]["consistent"], rows["no_demo"]["always"], rows["no_demo"]["never"]), (3, 1, 2))
            pair = res["pairs"][0]
            self.assertEqual((pair["x"], pair["y"]), ("working_memory", "no_demo"))
            self.assertEqual((pair["wins"], pair["losses"], pair["ties"]), (2, 1, 1))
            self.assertAlmostEqual(pair["mean_diff"], (5 - 3) / 8)
            self.assertEqual(rows["no_demo"]["failures"], {"target_not_found": 5})
            text = render(res)
            self.assertIn("| no_demo | 3/8 | 37.5% |", text)
            self.assertIn("**4 局 × 2 轮**", text)

    def test_errored_games_excluded_from_all_configs(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            r1 = write_run(d / "r1", {"no_demo": [True, False, None, False], "working_memory": [True, True, True, True]})
            r2 = write_run(d / "r2", {"no_demo": [True, False, True, False], "working_memory": [True, True, True, False]})
            res = analyze(load_runs([r1, r2]))
            self.assertEqual(res["errored"], [IDS[2]])
            self.assertEqual(res["ids"], [IDS[0], IDS[1], IDS[3]])
            self.assertEqual(res["per_game"]["working_memory"], [2, 2, 1])
            self.assertIn("另有 1 局因接口出错未计入", render(res))

    def test_stats(self):
        self.assertEqual(permutation_p([0, 0, 0]), 1.0)
        self.assertLess(permutation_p([2] * 12), 0.01)
        self.assertGreater(permutation_p([1, -1, 1, -1]), 0.5)
        self.assertAlmostEqual(sign_test_p(9, 1), 22 / 1024)
        self.assertEqual(sign_test_p(0, 0), 1.0)


if __name__ == "__main__":
    unittest.main()
