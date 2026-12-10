#!/bin/bash
# Run the LLM agent harness against a hosted model through an OpenAI-compatible API (OpenRouter by default),
# with the settings used for every agent run in the paper.
#
# Usage: OPENROUTER_API_KEY=... bash scripts/openrouter_run.sh <code dir> <model> <usd/M input> <usd/M output> <max usd> [task files...]
#   e.g. TAG=claude-haiku-5.5/expert_procedure EXTRA="--skill skills/blind/expert_procedure/skill.md" \
#        bash scripts/openrouter_run.sh . anthropic/claude-haiku-5.5 0.1 0.5 1.2 data/eval_hard200.jsonl.gz
#
# Env:  OPENROUTER_API_KEY  API key (never printed)
#       BASE_URL            endpoint                                       default https://openrouter.ai/api/v1
#       PYTHON              python with the harness installed               default python
#       RUNROOT             output root; output goes to $RUNROOT/or/$TAG    default logs/runs/llm
#       TAG                 output subdirectory                             default <model>-<effort>
#       EFFORT              reasoning effort                                default medium
#       WORKERS             parallel episodes                               default 16
#       EXTRA               extra arguments for voi_bench.run, e.g. --skill <file>
# --max-usd is enforced by the harness from the given token prices. It reserves max_tokens x output price for every
# request in flight, so leave headroom of about workers x 16384 x output price above the expected spend.
set -euo pipefail
[ $# -ge 5 ] || { sed -n 2,8p "$0"; exit 2; }
CODE=$1; MODEL=$2; PIN=$3; POUT=$4; MAXUSD=$5; shift 5
SETS=${*:-"data/dev.jsonl.gz"}
PY=${PYTHON:-python}
RUNROOT=$(realpath -m "${RUNROOT:-logs/runs/llm}")
TAG=${TAG:-$(basename "$MODEL")-${EFFORT:-medium}}
OUT=$RUNROOT/or/$TAG; mkdir -p "$OUT"
: "${OPENROUTER_API_KEY:?set OPENROUTER_API_KEY}"
export OPENAI_BASE_URL=${BASE_URL:-https://openrouter.ai/api/v1}
export OPENAI_API_KEY=$OPENROUTER_API_KEY
unset ANTHROPIC_API_KEY
cd "$CODE"
for s in $SETS; do
  name=$(basename "$s" .jsonl.gz); name=$(basename "$name" .jsonl)
  start=$(date +%s)
  # OpenRouter sometimes answers 402 while a prepaid balance is being topped up; the harness treats that as fatal.
  # Those episodes are infrastructure failures, not model behaviour: drop them (kept in $name.jsonl.402) and
  # resume after a pause, up to 5 times.
  for attempt in 1 2 3 4 5 6; do
    PYTHONPATH=$CODE $PY -m voi_bench.run --provider openai --model "$MODEL" --tasks "$s" --out "$OUT/$name.jsonl" \
      --system-role system --max-tokens 16384 --time-limit 900 --request-timeout 600 --retries 3 \
      --max-workers "${WORKERS:-16}" --reasoning-effort "${EFFORT:-medium}" \
      --prices "{\"input\":$PIN,\"output\":$POUT}" --max-usd "$MAXUSD" --resume ${EXTRA:-} || echo "run on $s exited with $?"
    n402=$($PY - "$OUT/$name.jsonl" <<'PY'
import json, sys
p = sys.argv[1]; keep, drop = [], []
for line in open(p):
    g = json.loads(line)
    bad = g["status"] == "api_error" and any(e.get("status_code") == 402 for e in g.get("errors") or [])
    (drop if bad else keep).append(line)
if drop:
    open(p + ".402", "a").writelines(drop)
    open(p, "w").writelines(keep)
print(len(drop))
PY
)
    [ "$n402" = 0 ] && break
    echo "dropped $n402 episodes that failed with 402; resuming in 120 s (attempt $attempt)"; sleep 120
  done
  echo "$s: $(( $(date +%s) - start )) s"
  PYTHONPATH=$CODE $PY -m voi_bench.evaluate "$OUT/$name.jsonl" --tasks "$s" --out "$OUT/$name.report.json" \
    || echo "evaluate on $s exited with $?"
done
