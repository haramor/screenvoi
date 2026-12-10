#!/bin/bash
#SBATCH --job-name=td-data
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/runs/tinker_distill/logs/%x-%j.out
# Fresh distillation-pilot tasks (local CPU only, no API calls). Args: OUT [extra make_data.py args]
set -euo pipefail
# Submit from the repository root. PYTHON: a python with the harness and the tinker packages installed.
PY=${PYTHON:-python}
$PY scripts/distill/make_data.py --out "$1" "${@:2}"
