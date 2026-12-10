# Researcher-skill runs — 8 December 2026

All 1,723 episodes completed across eight conditions, with one run per condition and seed 0.
Reported episode cost: $9.382216 (shared ceiling: $22).

| Experiment | Model | Set / framing | n | Normalized regret [95% CI] |
| --- | --- | --- | ---: | --- |
| A1 | claude-haiku-5.5 | eval_test300 | 323 | 0.136 [0.066, 0.233] |
| A1 | claude-haiku-5.5 | eval_hard200 | 200 | 0.424 [0.317, 0.542] |
| A2 | claude-haiku-5.5 | eval_hard200 / abstract | 200 | 0.350 [0.288, 0.414] |
| A3 | deepseek-v4.1-flash-1017 | eval_hard200 | 200 | 0.094 [0.049, 0.156] |
| A3 | gpt-6-luna | eval_hard200 | 200 | 0.222 [0.101, 0.378] |
| A3 | qwen4-35b-a3b | eval_hard200 | 200 | 0.683 [0.499, 0.901] |
| A4 | kimi-k3.1-pro | eval_hard200 | 200 | 0.296 [0.232, 0.376] |
| A5 | claude-sonnet-5.5 | eval_hard200 | 200 | 0.299 [0.257, 0.347] |

Regret is measured against the exact oracle in common mmol/g units; lower is better.
Intervals use 2,000 bootstrap resamples of whole task groups, seed 0.
`eval_test300` contains 323 tasks because linked groups are kept together.

## Scope and limitations

- One run per unique condition; requested extra repeats were cancelled before execution.
- No new no-skill controls were run; absolute scores alone do not establish skill gains.
- A2 abstracts task wording and labels; the shared measure tool description still mentions CO2 uptake.
- Completed episodes can contain recovered Python, validation or environment errors.

The runs use the same harness source as v2b (`87df716`), frozen at the source commit
recorded in `provenance.json`, with NumPy 2.3.5 and SciPy 1.17.1. Tools remain enabled,
with persistent Python, medium reasoning, 16,384 output tokens and a 900-second episode limit.

Account usage increased by slightly more than the sum of saved-episode charges; the delta is
recorded separately and can include interrupted requests. No credentials or account balances are included.

## Files and verification

`episodes.jsonl.gz` preserves actions, observations, resource usage and recovered-error telemetry
for rescoring. Full transcripts and duplicate skill text are not included.
`provenance.json` records hashes, model IDs, settings and library versions.

These records are read by `analysis/skill_table.py`, `analysis/skill_grid_all_models.py`,
`analysis/skill_grid_mean.py` and `analysis/form_table.py` (default `--bundle` paths).
