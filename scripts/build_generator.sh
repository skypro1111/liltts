#!/usr/bin/env bash
# The neural generator of a trained acoustic model, and the finished model with it.
#
#   VOCODER=runs/vocoder-384x8/vocoder-1000000.pt CRITICS=runs/vocoder-384x8/last.pt \
#       bash scripts/build_generator.sh runs/emotion data/emotion runs/emotion-neural
#
# <run>    folder of the acoustic model (its inference.pt), as scripts/train_emotion.sh leaves it
# <data>   folder of scripts/build_emotion_data.sh
# <out>    gets head/ and generator/ (training state) and inference.pt, the whole model
#
# VOCODER  the vocoder trained on recordings: a milestone of scripts/vocoder_train.py
#          (training/vocoder-pretrained.pt of the released weights)
# CRITICS  its discriminators: last.pt of the same run (training/vocoder-critics.pt of the released weights)
# HEAD     a head.pt to start the joint fine-tune from; the head is then not trained from scratch.
#          With HEAD and VOCODER of an earlier model (training/head.pt, training/vocoder.pt of the released weights)
#          this continues that model's generator after its acoustic model changed, as every stage of ours did:
#          a few thousand STEPS are enough then.
# VOICE    the voice of the test clips saved during the fine-tune (Siren)
# TAGS     the tags of those clips besides the untagged one ("angry whispers laughing"); TAGS= for a model without tags
# SEED     seed of both training steps (not fixed when empty)
# CACHE_STATES=1  the frozen acoustic model's states are computed once for every recording, not at every step
# HEAD_STEPS (20000), STEPS (20000), SAVE_EVERY (5000), KIND (384x8), DEVICE (cuda)
# WEB      folder for the browser files (config.json, model.onnx, stress.bin.gz); not built when empty
#
# Steps, each skipped when its result is there already:
#   1  mel head alone on the frozen acoustic model                      scripts/train_mel_head.py
#   2  head and vocoder together on the spectrograms the model draws,   scripts/finetune_generator.py
#      with the structure and texture terms of GrainSpeech
#   3  the three parts in one inference.pt                              scripts/attach_generator.py
#   4  one ONNX graph and the stress dictionary for the browser         python -m liltts export-web
set -euo pipefail
cd "$(dirname "$0")/.."
RUN=${1:?folder of the acoustic model}; DATA=${2:?data folder}; OUT=${3:?output folder}
: "${VOCODER:?}" "${CRITICS:?}"
KIND=${KIND:-384x8}; DEVICE=${DEVICE:-cuda}; HEAD=${HEAD:-}; WEB=${WEB:-}
VOICE=${VOICE:-Siren}; TAGS=${TAGS-angry whispers laughing}
STRENGTHS=(); [ -e "$DATA/strengths.json" ] && STRENGTHS=(--strengths "$DATA/strengths.json")
EXTRA=(); [ -n "${SEED:-}" ] && EXTRA+=(--seed "$SEED"); [ "${CACHE_STATES:-}" = 1 ] && EXTRA+=(--cache-states)
mkdir -p "$OUT"

if [ -z "$HEAD" ]; then
  HEAD=$OUT/head/head.pt
  if [ ! -e "$OUT/head/done" ]; then
    python scripts/train_mel_head.py "$RUN/inference.pt" "$DATA" "$OUT/head" --vocoder "$VOCODER" --steps "${HEAD_STEPS:-20000}" \
        --device "$DEVICE" ${STRENGTHS[@]+"${STRENGTHS[@]}"} ${EXTRA[@]+"${EXTRA[@]}"} | tee "$OUT/head.log"
    touch "$OUT/head/done"
  fi
fi
if [ ! -e "$OUT/generator/done" ]; then
  python scripts/finetune_generator.py "$RUN/inference.pt" "$DATA" "$OUT/generator" --head "$HEAD" --vocoder "$KIND" \
      --vocoder-init "$VOCODER" --critics "$CRITICS" --mrd 0.1 --ssim 1 --gvar 0.5 --lr 1e-4 --steps "${STEPS:-20000}" \
      --checkpoint-every "${SAVE_EVERY:-5000}" --device "$DEVICE" --voice "$VOICE" --tags "" $TAGS ${STRENGTHS[@]+"${STRENGTHS[@]}"} ${EXTRA[@]+"${EXTRA[@]}"} | tee "$OUT/generator.log"
  touch "$OUT/generator/done"
fi
python scripts/attach_generator.py --model "$RUN/inference.pt" --head "$OUT/generator/head.pt" --vocoder "$OUT/generator/vocoder.pt" \
    --output "$OUT/inference.pt"
if [ -n "$WEB" ]; then
  python -m liltts export-web --checkpoint "$OUT/inference.pt" --output "$WEB" --stress-corpus "$DATA/annotations/train.jsonl"
fi
