#!/usr/bin/env bash
# A model with two tagged voices and nothing else, from the published base, vocoder and critics.
#
#   CUDA_VISIBLE_DEVICES=2 COMMIT=$(git rev-parse --short HEAD) bash scripts/two_voices/run.sh <stage>
#
# Stages (each is skipped or continued when its result is there):
#   data       each voice's data with the same limits and the same held-out texts, then one folder   -> DATA
#   acoustic   both voices from the base, without the adversarial part                               -> RUN/acoustic
#              (GAN_START=8000, the released recipe, trains with it: the control run, RUN=runs/two-gan)
#   voices     the base voices leave the model; the states of held-out lines must stay as they were   -> RUN/model
#   generator  mel head, then head and vocoder together; seeded, frozen states computed once          -> RUN/generator
#   sums       sha256 of the inputs and of what was made                                              -> RUN/SHA256SUMS
#   all        the five in turn
set -euo pipefail
cd "$(dirname "$0")/../.."
BASE=${BASE:-runs/uk5-full}; VOCODER=${VOCODER:-runs/vocoder-384x8/vocoder-1000000.pt}; CRITICS=${CRITICS:-runs/vocoder-384x8/last.pt}
DATA=${DATA:-data/two}; RUN=${RUN:-runs/two}
STEPS=${STEPS:-208000}; HEAD_STEPS=${HEAD_STEPS:-20000}; GEN_STEPS=${GEN_STEPS:-20000}
# voice : recordings of the tagged lines : recordings of the written laughter : base voice it starts from
VOICES_TABLE=${VOICES_TABLE:-"Siren:data/emotion-audio:data/laugh-written:Alice Boyd:data/male-emotion-audio:data/male-laugh-written:Daniel"}
NAMES=$(for v in $VOICES_TABLE; do echo "${v%%:*}"; done | paste -sd, -)
FROM=$(for v in $VOICES_TABLE; do echo "${v##*:}"; done | paste -sd, -)
# The tags in the order of the released model, so that every style keeps its number.
export TAG_ORDER=excited,angry,happy,annoyed,sad,surprised,thoughtful,neutral,curious,whispers,shouting,sarcastic,laughing
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
mkdir -p "$RUN"
echo "== $1  commit ${COMMIT:-unknown}  $(date -u +%FT%TZ)  voices $NAMES from $FROM  base $BASE"
case $1 in
  data)
    for v in $VOICES_TABLE; do
      IFS=: read -r name audio laugh _ <<< "$v"
      # One set of limits for every voice: those of the released data for the tagged recordings; for the written
      # laughter a phone may be as long as there (160 frames), and laughter without a voiced burst is kept and
      # written as it sounds.
      VOICE=$name VOICES=$NAMES SPLIT_BY_TABLE=1 AUDIO=$audio LAUGH_AUDIO=$laugh BASE_CONFIG=$BASE/config.json \
          LAUGH_ALIGN_OPTIONS="--longest-sound-frames 160" ALL_BREATH=1 \
          bash scripts/build_emotion_data.sh "$DATA-$name" > "$DATA-$name.log" 2>&1 || { tail -n 20 "$DATA-$name.log"; exit 1; }
      tail -n 4 "$DATA-$name.log"
    done
    # OWN_TAGS=1: every voice after the first gets its own tag vectors (see merge_voices.py)
    python scripts/merge_voices.py "$DATA" $(for v in $VOICES_TABLE; do echo "$DATA-${v%%:*}"; done) ${OWN_TAGS:+--own-tags} ;;
  acoustic)
    # The step the adversarial part starts at: never (999999999) in the experiment; 8000, as in the released recipe,
    # in the control run. A run keeps the value it was started with.
    GAN_START=${GAN_START:-999999999}
    if [ -f "$RUN/acoustic/recipe.json" ]; then
      was=$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['adversarial_from'])" "$RUN/acoustic/recipe.json")
      [ "$was" = "$GAN_START" ] || { echo "$RUN/acoustic was started with GAN_START=$was, now asked $GAN_START" >&2; exit 1; }
    fi
    GAN_START=$GAN_START bash scripts/train_emotion.sh "$RUN/acoustic" "$DATA" "$STEPS" \
        --start-from "$BASE/last.pt" --other-data --new-voices-from "$FROM" ;;
  voices)
    python scripts/keep_voices.py "$RUN/acoustic/inference.pt" "$RUN/model/inference.pt" --voices ${NAMES//,/ }
    python scripts/two_voices/same_states.py "$RUN/acoustic/inference.pt" "$RUN/model/inference.pt" "$DATA" ;;
  generator)
    VOCODER=$VOCODER CRITICS=$CRITICS VOICE=${NAMES%%,*} SEED=${SEED:-1} CACHE_STATES=1 HEAD_STEPS=$HEAD_STEPS STEPS=$GEN_STEPS \
        bash scripts/build_generator.sh "$RUN/model" "$DATA" "$RUN/generator" ;;
  sums)
    { sha256sum "$BASE/last.pt" "$BASE/config.json" "$VOCODER" "$CRITICS" "$DATA"/annotations/*.jsonl "$DATA"/*.json
      sha256sum "$RUN/acoustic/inference.pt" "$RUN/model/inference.pt" "$RUN"/generator/head/head.pt "$RUN"/generator/generator/head.pt \
                "$RUN"/generator/generator/vocoder.pt "$RUN/generator/inference.pt"; } | tee "$RUN/SHA256SUMS" ;;
  all)
    for stage in data acoustic voices generator sums; do bash "$0" $stage; done ;;
  *) echo "unknown stage $1"; exit 2 ;;
esac
