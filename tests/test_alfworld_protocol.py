import json
import tempfile
import unittest
from pathlib import Path
from experiments.alfworld_protocol import historical_ids, manifest
from envs.alfworld_env import TASK_TYPES

PREFIXES = ['pick_and_place_simple', 'look_at_obj_in_light', 'pick_clean_then_place_in_recep', 'pick_heat_then_place_in_recep', 'pick_cool_then_place_in_recep', 'pick_two_obj_and_place']

class TestProtocol(unittest.TestCase):
    def test_balanced_exclusion_and_repeatability(self):
        ids = [f'train/{p}-Apple-None-Cabinet-1/trial_{i}' for p in PREFIXES for i in range(4)]
        excluded = set(ids[:2])
        result = manifest(ids, 'train', 12, 17, excluded)
        self.assertEqual(result, manifest(ids, 'train', 12, 17, excluded))
        self.assertFalse(set(result['task_ids']) & excluded)
        self.assertEqual(result['counts'], {t: 2 for t in TASK_TYPES})
        with self.assertRaises(ValueError):
            manifest(ids, 'train', 24, 17, excluded)

    def test_history_covers_failed_and_scheduled_tasks(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/'episodes.jsonl').write_text(json.dumps({'task_id': 'old', 'error': 'network'})+'\n', encoding='utf-8')
            (root/'run.json').write_text(json.dumps({'test_ids': ['scheduled']}), encoding='utf-8')
            self.assertEqual(historical_ids(root), {'old', 'scheduled'})
