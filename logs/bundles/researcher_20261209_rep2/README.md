# Researcher-skill repeat 2 — 2026-12-09

1,722 of 1,723 episodes completed across eight conditions, with seed 0.
Reported episode cost: $9.893054 (shared ceiling: $12).

| Experiment | Model | Set / framing | n | Normalized regret [95% CI] |
| --- | --- | --- | ---: | --- |
| A1 | claude-haiku-5.5 | eval_test300 | 323 | 0.076 [0.042, 0.121] |
| A1 | claude-haiku-5.5 | eval_hard200 | 200 | 0.540 [0.387, 0.718] |
| A2 | claude-haiku-5.5 | eval_hard200 / abstract | 200 | 0.371 [0.304, 0.447] |
| A3 | deepseek-v4.1-flash-1017 | eval_hard200 | 200 | 0.175 [0.053, 0.381] |
| A3 | gpt-6-luna | eval_hard200 | 200 | 0.097 [0.067, 0.132] |
| A3 | qwen4-35b-a3b | eval_hard200 | 200 | 0.746 [0.514, 1.051] |
| A4 | kimi-k3.1-pro | eval_hard200 | 200 | 0.511 [0.351, 0.718] |
| A5 | claude-sonnet-5.5 | eval_hard200 | 200 | 0.300 [0.256, 0.348] |

Regret is measured against the exact oracle in common mmol/g units; lower is better.
Intervals use 2,000 bootstrap resamples of whole task groups, seed 0.
`eval_test300` contains 323 tasks because linked groups are kept together.

## Scope and limitations

- This bundle contains one repeat per condition; other repeats are stored separately.
- No new no-skill controls were run; absolute scores alone do not establish skill gains.
- A2 abstracts task wording and labels; the shared measure tool description still mentions CO2 uptake.
- Incomplete episodes retain their failure regret; completed episodes may contain recovered errors.

The runs use the same harness source as v2b (`87df716`), frozen at the source commit
recorded in `provenance.json`, with NumPy 2.3.5 and SciPy 1.17.1. Tools remain enabled,
with persistent Python, medium reasoning, 16,384 output tokens and a 900-second episode limit.

Account usage delta is recorded separately: it can include unsaved requests or other shared-key activity
and is not attributed entirely to this study. No credentials or account balances are included.

## Files and verification

`episodes.jsonl.gz` preserves actions, observations, resource usage and recovered-error telemetry
for rescoring. Full transcripts and duplicate skill text are not included.
`provenance.json` records hashes, model IDs, settings and library versions.

These records are read by `analysis/skill_table.py`, `analysis/skill_grid_all_models.py`,
`analysis/skill_grid_mean.py` and `analysis/form_table.py` (default `--bundle` paths).
