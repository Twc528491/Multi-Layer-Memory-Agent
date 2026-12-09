"""Automated tests for Memory Agent Observatory dashboard (read-only against results/)."""

from __future__ import annotations

import json
import math
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

from data_loader import DashboardDataLoader
from server import create_server


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"

# 逐局结果在 git 中被忽略，只有本机完整跑过实验时才存在；缺失时跳过依赖它们的用例。
RAW_RESULTS_REQUIRED = [
    ("abc18_qwen35_9b_20261202", "full_memory"),
    ("ablate30_qwen35_9b_20261202", "full_memory"),
    ("c2_consolidation_models134_qwen3_8b_20261203", "full_memory_8b_self_rules"),
    ("multi_agent134_qwen3_8b_20261202", "single_agent_18"),
]
requires_raw_results = unittest.skipUnless(
    all((RESULTS_DIR / "alfworld" / exp / cfg).is_dir() for exp, cfg in RAW_RESULTS_REQUIRED),
    "需要 git 忽略的逐局结果（results/alfworld/<实验>/<配置>/），干净克隆中跳过",
)


class DashboardDataLoaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.loader = DashboardDataLoader(RESULTS_DIR)

    def test_list_experiments_discovers_alfworld_and_gsm8k(self) -> None:
        data = self.loader.list_experiments()
        alf_ids = {r["id"] for r in data["alfworld"]}
        self.assertIn("abc18_qwen35_9b_20261202", alf_ids)
        self.assertIn("ablate30_qwen35_9b_20261202", alf_ids)
        self.assertIn("c1_architecture_ablation134_qwen3_8b_20261203", alf_ids)
        self.assertIn("c2_consolidation_models134_qwen3_8b_20261203", alf_ids)
        self.assertIn("c3_lsh_retrieval134_qwen3_8b_20261203", alf_ids)
        self.assertIn("multi_agent134_qwen3_8b_20261202", alf_ids)

        gsm_ids = {r["id"] for r in data["gsm8k"]}
        self.assertIn("local_20261202_list", gsm_ids)

    @requires_raw_results
    def test_abc18_overview_metrics(self) -> None:
        ov = self.loader.load_alfworld_overview("abc18_qwen35_9b_20261202")
        by_cfg = {c["config"]: c for c in ov["configs"]}
        self.assertAlmostEqual(by_cfg["no_demo"]["success"], 0.5, places=3)
        self.assertAlmostEqual(by_cfg["own_memory"]["success"], 0.8333, places=3)
        self.assertAlmostEqual(by_cfg["full_memory"]["success"], 0.8333, places=3)
        self.assertAlmostEqual(by_cfg["full_memory"]["steps_all"], 19.1, places=1)
        self.assertEqual(len(by_cfg["full_memory"]["stream_curve"]), 18)

    @requires_raw_results
    def test_abc18_memory_strips_embeddings_and_matches_counts(self) -> None:
        mem = self.loader.load_memory_and_consolidation("abc18_qwen35_9b_20261202", "full_memory")
        self.assertTrue(mem["available"])
        self.assertEqual(mem["stats"]["total_entries"], 18)
        self.assertEqual(mem["stats"]["experience_count"], 17)
        self.assertEqual(mem["stats"]["rule_count"], 1)
        self.assertEqual(mem["stats"]["node_count"], 102)
        self.assertEqual(mem["stats"]["edge_count"], 197)

        edge_counts = mem["graph"]["edge_type_counts"]
        self.assertEqual(edge_counts["about"], 52)
        self.assertEqual(edge_counts["relation"], 133)
        self.assertEqual(edge_counts["similar"], 6)
        self.assertEqual(edge_counts["fixed_by"], 3)
        self.assertEqual(edge_counts["derived_from"], 3)

        # Verify zero embedding arrays remain
        serialized = json.dumps(mem)
        self.assertNotIn('"embedding"', serialized)
        self.assertLess(len(serialized), 300_000)

        # Verify exact importance formula on entry_id=0 and entry_id=2
        by_id = {e["id_str"]: e for e in mem["entries"]}
        e0 = by_id["0"]
        expected0 = e0["relevance"] * (0.2 + e0["outcome"]) * (1.0 + math.log(1.0 + e0["access_count"]))
        self.assertAlmostEqual(e0["importance"], expected0, places=5)

        e2 = by_id["2"]
        expected2 = e2["relevance"] * (0.2 + 0.3 * abs(e2["outcome"])) * (1.0 + math.log(1.0 + e2["access_count"]))
        self.assertAlmostEqual(e2["importance"], expected2, places=5)

        # Consolidation & validation counts
        self.assertEqual(len(mem["reports"]), 3)
        self.assertEqual(len(mem["validation"]), 5)
        passed = [v for v in mem["validation"] if v["passed"]]
        rejected = [v for v in mem["validation"] if not v["passed"]]
        self.assertEqual(len(passed), 1)
        self.assertEqual(len(rejected), 4)
        self.assertEqual(passed[0]["without_total_steps"], 94)
        self.assertEqual(passed[0]["with_total_steps"], 36)

    @requires_raw_results
    def test_ablate30_and_c2_and_partial_dirs_load_safely(self) -> None:
        ab_ov = self.loader.load_alfworld_overview("ablate30_qwen35_9b_20261202")
        self.assertEqual(len(ab_ov["configs"]), 5)

        ab_mem = self.loader.load_memory_and_consolidation("ablate30_qwen35_9b_20261202", "full_memory")
        self.assertTrue(ab_mem["available"])
        self.assertIn("abc18_qwen35_9b_20261202", ab_mem["checkpoint_source"] or "")

        c2_mem = self.loader.load_memory_and_consolidation(
            "c2_consolidation_models134_qwen3_8b_20261203", "full_memory_8b_self_rules"
        )
        self.assertTrue(c2_mem["available"])
        self.assertEqual(c2_mem["stats"]["rule_count"], 4)

        # Partial directory without full_memory should not raise
        with tempfile.TemporaryDirectory() as tmp:
            tmp_res = Path(tmp) / "results"
            partial_dir = tmp_res / "alfworld" / "partial_tmp"
            (partial_dir / "no_demo").mkdir(parents=True)
            (partial_dir / "run.json").write_text(
                json.dumps({"version": 1, "args": {"configs": ["no_demo"], "test": 12}}),
                encoding="utf-8",
            )
            partial_loader = DashboardDataLoader(tmp_res)
            partial_mem = partial_loader.load_memory_and_consolidation("partial_tmp", "full_memory")
            self.assertFalse(partial_mem["available"])

    @requires_raw_results
    def test_replay_extracts_step1_memory_prompts(self) -> None:
        eps = self.loader.list_episodes("abc18_qwen35_9b_20261202")
        test_eps = [e for e in eps["episodes"] if e["phase"] == "test"]
        self.assertEqual(len(test_eps), 12)

        # Pick a test task where full_memory had memory injected
        found_prompt = False
        for ep in test_eps:
            rep = self.loader.load_episode_replay(
                "abc18_qwen35_9b_20261202", ep["task_id"], "no_demo", "full_memory", "test"
            )
            self.assertIsNotNone(rep["left"])
            self.assertIsNotNone(rep["right"])
            mem_p = rep["right"]["step1_memory"]
            if mem_p.get("has_memory_prompt"):
                found_prompt = True
                break
        self.assertTrue(found_prompt)

    def test_gsm8k_synthesizes_full_run_from_tasks_csv(self) -> None:
        gsm = self.loader.load_gsm8k()
        by_id = {r["id"]: r for r in gsm["runs"]}
        self.assertIn("local_20261202_list", by_id)
        self.assertEqual(by_id["local_20261202_list"]["checkpoints"], [0, 30, 60])

        with tempfile.TemporaryDirectory() as tmp:
            tmp_res = Path(tmp) / "results"
            synth_dir = tmp_res / "gsm8k" / "synth_full"
            synth_dir.mkdir(parents=True)
            (synth_dir / "tasks.csv").write_text(
                "\n".join([
                    "task_id,env,phase,config,model,checkpoint,success,outcome,attempts,steps,invalid,repeats,tokens,ms,memory_size,retrieved_ids,parsed_strict",
                    "test-1,gsm8k,test,full,ollama:qwen3.5-0.8b-q8-local:latest,0,0,-1.0,1,0,0,0,300,5000,0,,1",
                    "test-1,gsm8k,test,full,ollama:qwen3.5-0.8b-q8-local:latest,30,1,1.0,1,0,0,0,250,4000,15,1,1",
                ]) + "\n",
                encoding="utf-8",
            )
            synth_gsm = DashboardDataLoader(tmp_res).load_gsm8k()
            synth_by_id = {r["id"]: r for r in synth_gsm["runs"]}
            self.assertIn("synth_full", synth_by_id)
            self.assertEqual(synth_by_id["synth_full"]["checkpoints"], [0, 30])

    @requires_raw_results
    def test_stage_costs_four_phase_breakdown(self) -> None:
        sc = self.loader.load_stage_costs("abc18_qwen35_9b_20261202", "full_memory")
        by_key = {s["key"]: s for s in sc["stages"]}
        self.assertEqual(set(by_key.keys()), {"train", "consolidate_summarize", "consolidate_validate", "test"})
        self.assertEqual(by_key["train"]["episodes"], 18)
        self.assertGreater(by_key["consolidate_summarize"]["calls"], 0)
        self.assertGreater(by_key["consolidate_validate"]["calls"], 0)
        self.assertEqual(by_key["test"]["episodes"], 12)
        self.assertGreater(sc["amortization"]["tokens_saved_per_task"], 0)
        self.assertIsNotNone(sc["amortization"]["break_even_test_tasks"])

    @requires_raw_results
    def test_multi_agent134_arms_and_extensions_discovery(self) -> None:
        ma_ov = self.loader.load_alfworld_overview("multi_agent134_qwen3_8b_20261202")
        cfg_names = [c["config"] for c in ma_ov["configs"]]
        self.assertEqual(len(cfg_names), 5)
        self.assertIn("multi_balanced_vc", cfg_names)
        self.assertNotIn("trained_agents", cfg_names)

        ext = self.loader.load_extensions()
        self.assertIsNotNone(ext["lsh_benchmark"])
        self.assertEqual(len(ext["lsh_benchmark"]["scale_benchmark"]), 4)
        self.assertGreaterEqual(len(ext["lsh_alfworld"]), 1)
        self.assertIn("c3_lsh_retrieval134_qwen3_8b_20261203", [x["id"] for x in ext["lsh_alfworld"]])
        self.assertIsNotNone(ext["multi_agent_consensus"])
        self.assertGreaterEqual(len(ext["multi_agent_alfworld"]), 1)
        self.assertIn("multi_agent134_qwen3_8b_20261202", [x["id"] for x in ext["multi_agent_alfworld"]])
        self.assertIn(ext["strong_consolidator"]["status"], ("running", "completed", "pending"))


class DashboardHttpServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.httpd = create_server(host="127.0.0.1", port=0, results_dir=RESULTS_DIR)
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def _get_json(self, route: str) -> dict:
        with urlopen(f"http://127.0.0.1:{self.port}{route}", timeout=10) as resp:
            self.assertEqual(resp.status, 200)
            return json.loads(resp.read().decode("utf-8"))

    @requires_raw_results
    def test_static_and_api_routes(self) -> None:
        for asset in ("/", "/static/styles.css", "/static/i18n.js", "/static/charts.js", "/static/graph.js", "/static/app.js"):
            with urlopen(f"http://127.0.0.1:{self.port}{asset}", timeout=5) as resp:
                self.assertEqual(resp.status, 200)

        self.assertTrue(self._get_json("/api/health")["ok"])
        exps = self._get_json("/api/experiments")
        self.assertIn("alfworld", exps)

        ov = self._get_json("/api/alfworld/abc18_qwen35_9b_20261202/overview")
        self.assertEqual(len(ov["configs"]), 3)

        mem = self._get_json("/api/alfworld/abc18_qwen35_9b_20261202/memory?config=full_memory")
        self.assertEqual(mem["stats"]["node_count"], 102)

        eps = self._get_json("/api/alfworld/abc18_qwen35_9b_20261202/episodes")
        first_tid = eps["episodes"][0]["task_id"]
        rep = self._get_json(
            f"/api/alfworld/abc18_qwen35_9b_20261202/replay?task_id={quote(first_tid, safe='')}&left=no_demo&right=full_memory"
        )
        self.assertIn("left", rep)
        self.assertIn("right", rep)

        gsm = self._get_json("/api/gsm8k")
        self.assertGreaterEqual(len(gsm["runs"]), 1)

        ext = self._get_json("/api/extensions")
        self.assertIn("lsh", ext)
        self.assertIn("multi_agent", ext)
        self.assertIsNotNone(ext["lsh_benchmark"])
        self.assertIsNotNone(ext["multi_agent_consensus"])

        stages = self._get_json("/api/alfworld/abc18_qwen35_9b_20261202/stages?config=full_memory")
        self.assertEqual(len(stages["stages"]), 4)

        sc = self._get_json("/api/strong-consolidator")
        self.assertIn(sc["status"], ("running", "completed", "pending"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
