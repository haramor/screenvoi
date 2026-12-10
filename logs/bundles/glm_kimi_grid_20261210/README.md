# GLM/Kimi missing-skill results

One run per condition on all 200 hard tasks: 11 GLM-5.4 skills and 5 Kimi K3.1 Pro skills.
3,200 attempted; 3,171 completed; reported episode charges $46.902222 (shared cap $48).

| Model | Skill | Regret | Completed | Reported USD |
| --- | --- | ---: | ---: | ---: |
| z-ai/glm-5.4 | placebo | 0.512 | 198/200 | 1.911 |
| moonshotai/kimi-k3.1-pro | model_claude-sonnet-5.5 | 0.388 | 199/200 | 3.453 |
| z-ai/glm-5.4 | textbook | 0.418 | 198/200 | 2.525 |
| moonshotai/kimi-k3.1-pro | model_gemini-4-hydrogen | 0.327 | 200/200 | 3.765 |
| z-ai/glm-5.4 | model_gpt-6.2-sol | 0.307 | 200/200 | 2.431 |
| moonshotai/kimi-k3.1-pro | learned_feedback_r3 | 0.220 | 199/200 | 4.699 |
| z-ai/glm-5.4 | model_claude-sonnet-5.5 | 0.334 | 199/200 | 2.443 |
| moonshotai/kimi-k3.1-pro | learned_nofeedback_r3 | 0.312 | 198/200 | 3.593 |
| z-ai/glm-5.4 | model_gemini-4-hydrogen | 0.389 | 199/200 | 2.268 |
| moonshotai/kimi-k3.1-pro | learned_tasksonly_r3 | 0.247 | 199/200 | 3.853 |
| z-ai/glm-5.4 | agent_specific | 0.549 | 198/200 | 2.196 |
| z-ai/glm-5.4 | expert_procedure | 0.471 | 196/200 | 2.961 |
| z-ai/glm-5.4 | learned_feedback_r3 | 0.502 | 196/200 | 3.162 |
| z-ai/glm-5.4 | learned_nofeedback_r3 | 0.493 | 197/200 | 2.664 |
| z-ai/glm-5.4 | learned_tasksonly_r3 | 0.396 | 198/200 | 3.080 |
| z-ai/glm-5.4 | researcher | 0.669 | 197/200 | 1.896 |

Lower regret is better. Individual-score intervals in `summary.csv` resample whole task groups 2,000 times, seed 0.
These intervals are not paired skill-versus-baseline intervals.

- All failed episodes retained; no failed task was replaced.
- Failures: 20 API errors, 7 budget interruptions, 2 turn limits. Infrastructure failures confound skill-effect interpretation.
- Request pacing and concurrency changed during execution. Settings record initial dispatch; actual capacity ranged from 1 to 8 episodes.
- Budget accounting was reconciled to personal-key actual usage after failed-request reservations overstated spend. Known 429 reservations were subsequently released.
- Reported episode charges exclude unsaved interrupted calls; historical estimated_cost_usd is not actual billing.
- No new no-skill controls: the LaTeX table uses existing references across configurations; differences are descriptive and have no new paired significance tests.

Compact episodes preserve actions, usage and errors for offline rescoring. Full transcripts and credentials are excluded.
The harness source was frozen from the v2b researcher snapshot; every cell records the exact source and skill hashes.
The comparison table is `skill_results_updated.tex` at repository root.

Verify offline:

```sh
python analysis/glm_kimi_results.py --verify
```
