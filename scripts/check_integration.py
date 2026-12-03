"""离线联调检查：真实 ALFWorld + 专家动作回放；总结/向量为固定替身，不调用 API。"""
import json
from pathlib import Path
from types import SimpleNamespace
from collections import defaultdict
from dataclasses import asdict
import config
from agent.agent import MemoryAgent
from envs.alfworld_env import ALFWorldEnv, parse_game_dir
from experiments.alfworld_full import train_group, atomic_json
from memory.system import MemorySystem

import argparse

class CountingEmbedder:
    cache_key = ("offline", "scripted-smoke", 3, "v1")
    def embed(self, texts):
        return [[1., 0., 0.] for _ in texts]

class ScriptedSummarizer:
    def chat(self, messages, **kwargs):
        return "Check unvisited locations systematically."

def cfg(**changes):
    values = {k: v for k, v in vars(config).items() if k.isupper()}
    values.update(changes)
    return SimpleNamespace(**values)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/integration_smoke")
    args_cli = parser.parse_args()
    out = Path(args_cli.out)
    groups = defaultdict(list)
    probe = ALFWorldEnv()
    try:
        for tid in probe.game_ids("train"):
            info = parse_game_dir(tid)
            if info["type"] == "pick":
                groups[info["object"]].append(tid)
        candidates = next(items for items in groups.values() if len(items) >= 2)
        selected = []
        for tid in candidates:
            demo = probe.expert_trajectory(tid)
            if demo["success"]:
                selected.append(demo)
            if len(selected) == 2:
                break
        if len(selected) != 2:
            raise RuntimeError("two successful expert trajectories are required")
    finally:
        probe.close()
    plans={r['task_id']:r['actions'] for r in selected}
    active={}
    class ReplayEnv(ALFWorldEnv):
        def reset(self, tid):
            task=super().reset(tid)
            active['actions']=iter(plans[tid])
            return task
    class ReplayLLM:
        def __init__(self): self.calls=0
        def chat(self, messages, **kwargs):
            self.calls+=1
            return 'Action: '+next(active['actions'])
        def usage(self): return {'calls': self.calls,'prompt_tokens':0,'completion_tokens':0}
    def builder(*_):
        m=MemorySystem(CountingEmbedder(),ScriptedSummarizer(),
                       cfg=cfg(SUMMARIZE_MIN_NEW=2, PRUNE_KEEP_RATIO=1.))
        return MemoryAgent(ReplayEnv(),ReplayLLM(),m,consolidate_every=0,
                           working_memory='generic',validation_env_factory=ReplayEnv)
    args=SimpleNamespace(consolidate_every=2)
    state=train_group(args,'full_memory',out,[r['task_id'] for r in selected],builder)
    assert len(state['done'])==2 and state['reports'][0]['new_rules']==1
    assert len(state['validation'][0]['tasks'])==2
    restored=builder()
    restored.memory.restore_state(state['memory'])
    restored.memory.freeze()
    before=restored.memory.export_state()
    probe=ALFWorldEnv()
    try:
        for tid in probe.game_ids('valid_unseen'):
            if parse_game_dir(tid)['type']=='pick':
                demo=probe.expert_trajectory(tid)
                if demo['success']:
                    plans[tid]=demo['actions']
                    test_id=tid
                    break
    finally: probe.close()
    try:
        result=restored.solve(restored.env.reset(test_id),learn=False)
        assert result.success and restored.memory.export_state()==before
    finally: restored.env.close()
    summary={'kind':'offline wiring smoke, not LLM evaluation', 'cloud_calls':0,
             'train_tasks':state['done'], 'train_success':sum(r['success'] for r in state['records']),
             'consolidation':state['reports'], 'validation':state['validation'],
             'frozen_test':asdict(result), 'memory_unchanged_during_test':True}
    atomic_json(out/'smoke_summary.json',summary)
    print(json.dumps({k:v for k,v in summary.items() if k not in ['validation','frozen_test']},ensure_ascii=False,indent=2))
    print('frozen_test:',result.success,result.steps,'steps')


if __name__ == "__main__":
    main()
