#!/usr/bin/env bash
# Train (or continue) the multi-voice base model until it reaches --steps.
#   scripts/train_uk.sh RUN_NAME --steps N [other arguments of `python -m liltts train`]
# The same arguments must be given every time (the trainer checks the recipe on resume).
# Data: data/annotations and data/manifests/config.json (scripts/build_uk_dataset.py -> prepare -> annotate).
set -euo pipefail
cd "$(dirname "$0")/.."
run="runs/${1:?run name}"; shift
steps=$(printf '%s\n' "$@" | grep -A1 -x -- '--steps' | tail -1)
export LILTTS_AUTO_STRESS=0
args=(--train data/annotations/train.jsonl --validation data/annotations/validation.jsonl
      --config data/manifests/config.json --time-limit 36000 "$@")
last_step() { python -c "import json,sys; print(json.loads(open(sys.argv[1]).read().splitlines()[-1])['step'])" "$run/metrics.jsonl" 2>/dev/null || echo 0; }
while [ "$(last_step)" != "$steps" ]; do
  if [ -f "$run/last.pt" ]; then
    python -m liltts train --output "$run" --resume "$run/last.pt" "${args[@]}"
  else
    python -m liltts train --output "$run" "${args[@]}"
  fi
done
echo "finished $run at step $steps"
