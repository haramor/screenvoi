#!/bin/bash
#SBATCH --job-name=td-train
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=06:00:00
#SBATCH --output=logs/runs/tinker_distill/logs/%x-%j.out
# On-policy distillation driver (training and sampling run on Tinker). Arg: CONFIG json
set -euo pipefail
# Submit from the repository root. PYTHON: a python with the harness and the tinker packages installed.
PY=${PYTHON:-python}
$PY scripts/distill/train_opd.py --config "$1"
