#!/bin/bash
#SBATCH --job-name=td-eval
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/runs/tinker_distill/logs/%x-%j.out
# Run several eval arms (Tinker sampling; the local process only runs the harness and the Python tool).
# Env: OUTDIR (arms go to $OUTDIR/<arm>/<set>.jsonl), SET (name), TASKS (file), ROSTER (file), WORKERS,
#      ARMS: space-separated "<arm>|<skill path or none>|<model path or base>" entries, run in parallel.
set -uo pipefail
# Submit from the repository root. PYTHON: a python with the harness and the tinker packages installed.
PY=${PYTHON:-python}
CONFIG=${CONFIG:-configs/distill/inference.json}
for spec in $ARMS; do
  IFS='|' read -r arm skill mpath <<<"$spec"
  args=(--config "$CONFIG" --tasks "$TASKS" --task-ids-file "$ROSTER" --out "$OUTDIR/$arm/$SET.jsonl" --workers "${WORKERS:-12}")
  [ "$skill" != none ] && args+=(--skill "$skill")
  [ "$mpath" != base ] && args+=(--model-path "$mpath")
  echo "== $arm skill=$skill model=$mpath $(date)"
  $PY scripts/distill/run_eval.py "${args[@]}" > "$OUTDIR/$arm.$SET.log" 2>&1 &
done
wait
echo "all done $(date)"
