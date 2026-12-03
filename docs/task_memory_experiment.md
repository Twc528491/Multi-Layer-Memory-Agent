# Task understanding and on-demand memory revision: pilot protocol

Implementation pilot, 2026-11-02. Actor: SiliconFlow Qwen/Qwen3.5-4B, thinking disabled, at most 50 environment steps per episode. Long-term memory stays frozen; no training or rule consolidation occurs.

## Conditions

- A / generic: current action-to-latest-observation map and execution counts.
- B / understand: first actor response chooses goal, subgoals and tracked facts. Later actor responses update these in the same call that chooses the next action.
- C / revise: B plus at most two additional revision calls. Trigger after the same executed action/observation pair occurs three times since the last revision, or after three consecutive raw invalid actions. Reset counters after revision. Record failed revision attempts against the cap too.

All conditions share action instructions, environment observations, visible-memory length limit and step cap. B/C need a different output schema; therefore B versus A measures the complete state-memory intervention, not only the initial plan. C versus B isolates the added revision policy more closely.

Facts must reference an observation already received (initial observation is step 0). Parsing and evidence-step checks do not prove semantic correctness. Audit training traces for unsupported facts, prematurely completed subgoals, and lost facts. Unknown information should remain unknown.

## Data freeze

`python -m experiments.alfworld_protocol --out data/alfworld/task_memory_protocol_20261102`

The frozen manifests contain 12 train-debug episodes (2 per class), and 30 valid_unseen evaluation episodes (5 per class). Exclude task IDs in existing local episode logs and scheduled test IDs in run.json, including API-error episodes. Record the exclusion set and its digest. These manifests establish episode-level separation, not guaranteed separation by room or task template.

The initial scan excluded 42 historical IDs. Review only train-debug traces while tuning. Freeze prompts, code revision and budgets before any evaluation actor calls. Use identical evaluation manifests across conditions and all three rounds; interleave conditions within each task.

## Measurements

Primary: episode success, environment steps, total input/output tokens and wall-clock time. Separate ordinary action, formatting retry and revision calls. Record raw-invalid actions, repeated action/observation pairs, trigger reasons, revision attempts and accepted state updates.

For each revision inspect the next five executed steps (or until termination): success, recurrence of the triggering pair, and invalid-action counts. These are behavioral indicators, not proof of genuine task progress. Report short/censored windows explicitly.

Compare three-round success counts per task (0–3). The independent evaluation units are 30 tasks, not 90 calls or episode repetitions. Report B–A and C–B as planned comparisons, paired effect estimates and uncertainty, and cost per additional success where meaningful. Keep model failures distinct from network errors; archive and rerun network-error episodes without selectively rerunning ordinary failures.

## Execution gates

1. Unit tests and scripted fake-environment runs; no cloud usage required.
2. Run training-debug manifest, inspect update accuracy, malformed-output rate, trigger behavior and cost. Tune only here.
3. Save a frozen protocol/configuration snapshot; then run 30 evaluation tasks × 3 conditions × 3 rounds.
4. Teacher-assisted understanding/revision and cross-task consolidation are follow-up experiments, not part of this pilot.

## Commands

```bash
# Training-only debugging: 12 episodes × three conditions, one round.
python -m experiments.alfworld_task_memory \
  --manifest data/alfworld/task_memory_protocol_20261102/debug.json \
  --out results/alfworld/task_memory_debug_20261102 \
  --configs generic understand revise --rounds 1 --workers 4

# After trace review and protocol freeze only: 30 unseen episodes × three conditions × three rounds.
python -m experiments.alfworld_task_memory \
  --manifest data/alfworld/task_memory_protocol_20261102/evaluation.json \
  --out results/alfworld/task_memory_eval_20261102 \
  --configs generic understand revise --rounds 3 --workers 4
```

Use `--resume` with otherwise identical arguments after an interrupted run. Both model-generated states and raw actor responses are saved for review. The manifest directory and experiment results are gitignored; reproduce the selection using the builder and archive the manifests with the experimental records.
