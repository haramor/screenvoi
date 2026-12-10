# Follow-on 2: placebo-teacher control and seeds (approved Dec 9; written BEFORE any of these runs)

Recipe = the 36-step follow-on (configs/distill/opd_skill_s36.json): LoRA r32, lr 1e-4, kl_coef 1, batch 32, 36 steps,
validation every 4 steps on the same 107 validation tasks (no skill), keep_best_only. New: rollout_seed_from_seed
(training rollouts sample with the run's seed; validation sampling unchanged).

Runs (configs/distill/<name>.json):
- opd_placebo_s36_seed0: teacher = frozen base with skills/blind/placebo/skill.md (sha256 1b75dcf0..., the skill-grid
  placebo) in its prompt; student without skill. Seed 0.
- opd_lfr3_s36_seed1, opd_lfr3_s36_seed2: distilled run (learned_feedback_r3 teacher), seeds 1 and 2.
  Seed 0 of the distilled run = the existing opd_lfr3_s36 (step 28).
- opd_placebo_s36_seed1/seed2 ONLY if budget allows: after the three runs above and their evaluations, run them if
  remaining budget >= 1.2 x 2 x (measured placebo run cost + its evaluation cost). Budget: $70 additional Tinker spend.

Selection: per run, lowest validation NR among steps 4..36 (ties -> earlier); frozen in a commit before any test eval.
Evaluation: selected checkpoints, no skill in prompt, on the frozen pilot test set (247), Hard200 (200, existing set)
and the held-out kinds (228), same harness and scoring as before.
Analysis (paired group bootstrap, 2000 resamples, with measure / stop / choice / fail components):
- per seed and pooled over seeds (per-task mean over seeds; groups resampled): distilled vs base no skill,
  distilled vs placebo teacher, placebo teacher vs base no skill (and vs skill in prompt for reference);
- seed-to-seed spread: NR per seed, range and SD across seeds, per set.
The earlier no-skill-teacher control (a no-op by construction: zero gradient) stays in the tables as reported.
