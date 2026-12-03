"""Freeze train-debug and unseen evaluation IDs before task-memory experiments."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from envs.alfworld_env import TASK_TYPES, list_games, parse_game_dir, stratified_sample


def historical_ids(root: Path) -> set[str]:
    """Conservatively exclude every task recorded by earlier local experiments."""
    found: set[str] = set()
    for path in root.rglob('*.jsonl'):
        for line in path.read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f'Cannot audit malformed history: {path}') from exc
            if isinstance(rec, dict) and isinstance(rec.get('task_id'), str):
                found.add(rec['task_id'])
    for path in root.rglob('run.json'):
        rec = json.loads(path.read_text(encoding='utf-8'))
        found.update(t for t in rec.get('test_ids', []) if isinstance(t, str))
    return found


def manifest(ids: list[str], split: str, n: int, seed: int, excluded: set[str]) -> dict:
    selected = stratified_sample([t for t in ids if t not in excluded], n, seed)
    counts = Counter(parse_game_dir(t)['type'] for t in selected)
    if n % len(TASK_TYPES) or len(selected) != n or any(counts[t] != n // len(TASK_TYPES) for t in TASK_TYPES):
        raise ValueError(f'Insufficient balanced tasks for {split}: {dict(counts)}')
    return {'version': 1, 'split': split, 'seed': seed, 'task_ids': selected,
            'counts': dict(counts), 'excluded_count': len(excluded),
            'excluded_sha256': hashlib.sha256('\n'.join(sorted(excluded)).encode()).hexdigest()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--history', type=Path, default=Path('results/alfworld'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--seed', type=int, default=20261102)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(f'Refusing to replace frozen manifests: {args.out}')
    excluded = historical_ids(args.history)
    debug = manifest(list_games('train'), 'train', 12, args.seed, excluded)
    evaluation = manifest(list_games('valid_unseen'), 'valid_unseen', 30, args.seed + 1, excluded)
    args.out.mkdir(parents=True)
    for name, rec in [('debug', debug), ('evaluation', evaluation)]:
        (args.out / f'{name}.json').write_text(json.dumps(rec, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    (args.out / 'exclusions.json').write_text(json.dumps(sorted(excluded), indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'debug': debug['counts'], 'evaluation': evaluation['counts'], 'excluded': len(excluded)}))

if __name__ == '__main__':
    main()
