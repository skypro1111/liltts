#!/usr/bin/env bash
# Train the acoustic model on the voice with style tags and laughter (data of scripts/build_emotion_data.sh), or
# continue such a run until it reaches STEPS.
#
#   scripts/train_emotion.sh runs/NAME data/emotion STEPS --start-from runs/BASE/last.pt [--other-data --new-voices-from VOICE]
#
# STEPS is the step to stop at, counted from the start of the base model (the released weights: a base of 104000
# steps and 104000 more on the tagged voice). The arguments after STEPS are given to the first start only:
#   --start-from       checkpoint of the model to grow from
#   --other-data       it was trained on other recordings (always so for a base without the tagged voice)
#   --new-voices-from  an old voice the new one starts from
# GAN_START (8000) is the step the adversarial part starts at; a step that is never reached (999999999) trains
# without it, about three times as fast. Give the same value at every start of a run.
# The recipe is the one the released model ended with: tags at the strength of each recording, focus word, loudness
# fitted with its local spread, the recordings with written laughter drawn six times as often.
set -euo pipefail
cd "$(dirname "$0")/.."
run=${1:?run folder}; data=${2:?data folder}; steps=${3:?step to stop at}; shift 3
export LILTTS_AUTO_STRESS=0
recipe=(--train "$data/annotations/train.jsonl" --validation "$data/annotations/validation.jsonl" --config "$data/config.json"
        --styles "$data/styles.json" --focus "$data/focus.json" --strengths "$data/strengths.json" --steps "$steps"
        --adversarial-from "${GAN_START:-8000}" --adversarial-share 0.7 --recorded-share-final 0 --loss-weights '{"loudness_variation": 2}' --oversample '{"laughw_": 6}'
        --time-limit "${MAX_SECONDS:-172800}" --checkpoint-every "${SAVE_EVERY:-500}" --milestone-every 4000)
last_step() { python -c "import json,sys; print(json.loads(open(sys.argv[1]).read().splitlines()[-1])['step'])" "$run/metrics.jsonl" 2>/dev/null || echo 0; }
fails=0
while [ "$(last_step)" != "$steps" ]; do
  [ $fails -lt 3 ] || { echo "training fails at start" >&2; exit 1; }
  before=$(last_step)
  if [ -f "$run/last.pt" ]; then
    python -m liltts train --output "$run" --resume "$run/last.pt" "${recipe[@]}" || true
  else
    python -m liltts train --output "$run" "${recipe[@]}" "$@" || true
  fi
  [ "$(last_step)" != "$before" ] && fails=0 || fails=$((fails + 1))
done
echo "finished $run at step $steps"
