# Follow-on analyses (approved Dec 9, written BEFORE running any of them)

The pre-registered main analysis (results/test_summary, commit c6c2439) is unchanged. These are additional, labeled follow-ons.

1. Held-out task kinds (families excluded from all pilot data): heldout_kinds.jsonl.gz = all of data/eval_isoreal109
   (109 iso_real) + 119 invariance tasks (whole linked clusters, seed 20261212) from the repo's data/test.jsonl.gz;
   zero exact/core/group/id overlap with pilot train/val/test (heldout_kinds_manifest.json; roster sha256 aa73b5e0...).
   Arms: base_none, base_lfr3, distilled_none, control_none with the ORIGINAL selected checkpoints
   (selected_checkpoints.json). Same scoring, paired group bootstrap (2000), reported overall and per family.
2. Longer training: configs/distill/opd_{skill,control}_s36.json = the same configs run from scratch to 36 steps
   (the 12-step runs cannot be continued: only sampler weights were saved), validation every 4 steps on the same
   107 validation tasks. Selection rule (same as before): lowest validation NR among steps 4..36 (ties -> earlier step),
   per run. The newly selected checkpoints are then evaluated on the frozen test set and Hard200 (and held-out kinds)
   with no skill in the prompt, compared against the existing base arms.
3. Big-model reference: Claude Haiku 5.5 via OpenRouter on the frozen pilot test set, no skill and learned_feedback_r3
   (skills/blind/learned_feedback_r3/skill.md, sha256 ada2dd1f...), 1 run each, grid settings (zero_shot, 16384 max
   tokens, 20 turns, 900 s, reasoning effort medium, 6 workers), harness from this branch. Cap $1.80 per condition.
   Hard200 Haiku/Sonnet numbers are taken from the committed skill tables (not rerun).
Budget: stop at $75 total pilot spend (Tinker list price, prefill counted without cache discount).

Amendment (same day, before any follow-on training step ran): Tinker's free checkpoint storage was full (402 on
creating a training client; ~8.4 GB per sampler checkpoint). The six unselected pilot checkpoints (debug step 1 x2,
opd_lfr3 steps 4/8, control steps 8/12; their validation results are recorded) were deleted; the two selected ones
are kept. The 36-step runs do not save training state and use keep_best_only: after each validation, every checkpoint
except the current pick of the selection rule (lowest validation NR, ties -> earlier) is deleted, so the final kept
checkpoint is exactly the one the rule selects. Other (non-pilot) checkpoints on the account were not touched.
