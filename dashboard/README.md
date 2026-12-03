# Memory Agent Observatory (Extra 3 Dashboard)

Interactive, zero-dependency visualization and analysis dashboard for the **Graph Memory & Consolidation Agent**.

## Quick Launch

Run from `Data_Structure_Memory_Agent_integration/` using the project virtual environment:

```bash
.venv/bin/python dashboard/server.py --port 8765
```

Then open: `http://127.0.0.1:8765`

## Implemented Views

1. **Performance & Ablation**:
   - Success rate with 95% CI error bars across configurations (`no_demo`, `own_memory`, `full_no_graph`, `full_no_trie`, `full_memory`)
   - Step efficiency, total test tokens, and invalid/repeat rates
   - 6 task-type matrix (`clean`, `cool`, `heat`, `look`, `pick`, `pick_two`) & failure attribution stacked bars
   - ALFWorld stream learning trajectory & GSM8K cross-environment learning curves (`0 → 30 → 60`)
   - Cross-experiment comparison table (including live progress tracking for `ablate30_qwen35_9b_20261202`)
2. **Memory Graph Explorer**:
   - Force-directed HTML5 Canvas explorer with `experience` (success/fail), `rule`, and `concept` nodes
   - Toggle all 5 edge types (`about`, `relation (found_at)`, `similar`, `fixed_by`, `derived_from`) and filter by edge weight
   - Real-time client-side **Trie Prefix Search** highlighting prefix path and 1-hop / 2-hop graph neighborhoods
   - Node inspector showing reflections, importance breakdown, action trajectory chips, and clickable neighbors
3. **Consolidation & Gating**:
   - Per-iteration consolidation funnel (`before / merged / new_rules / rejected_rules / pruned / after`)
   - Entry importance distribution with interactive **Simulate Prune** threshold & keep-ratio slider
   - Replay-gated rule validation audit cards (`without_rule` vs `with_rule` per source task)
4. **Episode Replay**:
   - Side-by-side trajectory comparison between any two configurations
   - Step-1 injected `[Rules]`, `[Similar past tasks]`, and `[Hints]` extracted from `llm_calls_*.jsonl`
   - Synchronized step scrubber & playback controls
5. **Extensions (Extra 1 & Extra 2 Auto-Discovery)**:
   - Automatically discovers any `*lsh*.json`, `*multi_agent*.json`, or `*conflict*.json` placed under `results/` (depth ≤ 3).

## Isolation Guarantee

- All data access in `dashboard/` is strictly **read-only** against `results/`.
- No files outside `dashboard/` are modified, preserving `source_hashes()` for active experiments.
