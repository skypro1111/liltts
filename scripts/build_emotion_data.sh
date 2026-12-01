#!/usr/bin/env bash
# Training data of the voice with style tags and laughter, from the audio the speech service returned.
#
#   AUDIO=data/emotion-audio LAUGH_AUDIO=data/laugh-written BASE_CONFIG=runs/BASE/config.json \
#       bash scripts/build_emotion_data.sh data/emotion
#
# AUDIO        folder with the recordings of texts/emotion.tsv (the tagged lines): audio/<id>.wav, meta/<id>.json
#              and manifest.jsonl (README, "A tagged voice, written laughter, several voices")
# LAUGH_AUDIO  the same for texts/laughter.tsv (lines with laughter written in them, sent with "[laughing] " in front)
# BASE_CONFIG  config.json of the multi-voice model the tagged voice is added to
# VOICE        name of the new voice (default Siren); WORKERS (default 16); DEVICE for the aligner (default cuda)
# ALIGN_OPTIONS  further options of `liltts annotate` for the tagged recordings, given after the limits below
# LAUGH_ALIGN_OPTIONS  the same for the recordings with written laughter (given after the script's own limits)
# ALL_BREATH=1 keeps the written-laughter recordings where no burst has voice; their laughter is written "х-х-х"
#              (scripts/laughter/written_rows.py). For a voice that laughs in breaths.
# VOICES       comma-separated new voices of the model when it gets several (each voice is built on its own with the
#              same list; scripts/merge_voices.py joins the results). SPLIT_BY_TABLE=1 then holds out the same texts for
#              every voice: the held-out lines are chosen from the tables, not from the recordings that were kept.
# TAG_ORDER    comma-separated tags, "neutral" too: the order of the styles in the configuration. Without it they come
#              in the order of voicing; give the order of another voice's data to get the same style numbers.
#
# Writes <out>/{annotations,config.json,styles.json,focus.json,strengths.json}: what `liltts train` takes with
# --train/--validation, --config, --styles, --focus and --strengths. Everything in between stays in <out>-build
# (features of the recordings live there, so keep it).
#
# The features of the recordings and the aligner's journal are computed once: to build again with other limits
# (ALIGN_OPTIONS, LAUGH_ALIGN_OPTIONS, ALL_BREATH), delete <out>, keep <out>-build and run the script again. Only the
# choice of rows and the laughter steps are then redone. One <out>-build serves one <out> at a time.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${1:?output data folder}; W=$OUT-build
: "${AUDIO:?}" "${LAUGH_AUDIO:?}" "${BASE_CONFIG:?}"
VOICE=${VOICE:-Siren}; WORKERS=${WORKERS:-16}; DEVICE=${DEVICE:-cuda}
TEXTS=${TEXTS:-texts/emotion.tsv}; LAUGH_TEXTS=${LAUGH_TEXTS:-texts/laughter.tsv}
export LILTTS_AUTO_STRESS=0 WORKERS          # the tables carry their own stress marks
mkdir -p "$W"
step() { [ -e "$1" ] && { echo "have $1"; return 1; }; echo "== $1"; }
if [ -e "$OUT/annotations/train.jsonl" ]; then echo "have $OUT"; wc -l "$OUT"/annotations/*.jsonl; exit 0; fi

# 1. The tagged recordings: manifests, features, alignment. With --resume the features and the aligner's journal that
#    are there already are kept, and only the limits are applied again. The limits are those the released data was
#    chosen with (expressive speech aligns less surely than read speech, and wordless laughter stretches a phone):
#    the aligner's own defaults (70 frames, 0.5, 0.25) reject three times as many recordings.
if true; then
  echo "== $W/main"
  python scripts/build_emotion_dataset.py --audio "$AUDIO" --texts "$TEXTS" --voice "$VOICE" --base-config "$BASE_CONFIG" \
      --output "$W/main" --twin-tags whispers --unvoiced-tags whispers --focus --min-rate 3.5 ${TAG_ORDER:+--tag-order "$TAG_ORDER"} \
      ${VOICES:+--voices "$VOICES"} ${SPLIT_BY_TABLE:+--split-by-table}
  for split in validation test train; do
    python -m liltts prepare --inputs "$W/main/manifests/$split.jsonl" --split $split --output "$W/main/features" \
        --config "$W/main/config.json" --workers "$WORKERS" --resume
  done
  python -m liltts annotate --features "$W/main/features" --output "$W/main/annotations" --source-revision emotion-main \
      --config "$W/main/config.json" --device "$DEVICE" --lowest-vowel-voicing 0 --longest-sound-frames 160 --lowest-symbol-probability 0.42 \
      --weak-sound-share-limit 0.32 --resume ${ALIGN_OPTIONS:-}
fi

# 2. The recordings with laughter written in their text. Kept: those where the voice gave every written "ха" a burst
#    of its own. The aligner is given wider limits here; inside laughter its frames are replaced in step 4 anyway.
if true; then
  echo "== $W/written"
  [ -e "$W/bursts.txt" ] || { python scripts/laughter/count_bursts.py "$LAUGH_AUDIO" > "$W/bursts.tmp" && mv "$W/bursts.tmp" "$W/bursts.txt"; }
  python scripts/laughter/written_manifest.py "$LAUGH_AUDIO" "$LAUGH_TEXTS" "$W/bursts.txt" "$W/main" "$W/written"
  for split in validation test train; do
    python -m liltts prepare --inputs "$W/written/manifests/$split.jsonl" --split $split --output "$W/written/features" \
        --config "$W/written/config.json" --workers "$WORKERS" --resume
  done
  python -m liltts annotate --features "$W/written/features" --output "$W/written/annotations" --source-revision emotion-laughter \
      --config "$W/written/config.json" --device "$DEVICE" --lowest-vowel-voicing 0 --weak-sound-share-limit 0.45 \
      --lowest-symbol-probability 0.35 --longest-sound-frames 90 --resume ${LAUGH_ALIGN_OPTIONS:-}
fi

# 3. Pitch and voicing of the laughing recordings under the tracker setting that hears breathy laughter.
#    A recording tracked before is not tracked again; which recordings there are depends on the limits above.
python scripts/laughter/voice.py "$W/main" annotations "$W/voice"
python scripts/laughter/voice.py "$W/written" annotations "$W/voice"

# 4. Laughter gets its own syllables and frames.
#    a  wordless laughter of the tagged recordings is written into their text ("хе" below), burst by burst
#    b  half of the recordings that start with laughter lose it, so the tag is also heard on a line that starts with a word
#    written/rows  frames for the laughter that was written in the text sent to the service ("ха")
if step "$OUT/annotations/train.jsonl"; then
  rm -rf "$W/a" "$W/b" "$W/whole" "$W/merged" "$W/respelled"
  QUIET=25 MIN_FRAMES=10 VOICE="$W/voice" python scripts/laughter/unwritten_rows.py "$W/main" "$W/a"
  python scripts/laughter/crop_start.py "$W/a" "$W/b"
  python scripts/laughter/written_rows.py "$W/written" annotations "$LAUGH_AUDIO" "$W/voice" "$W/main" "$W/written/rows"
  # Tag strengths are measured on whole recordings; rows cut from a recording take its strength.
  python scripts/laughter/merge.py "$W/b" "$W/written/rows" "$W/whole" --whole
  python scripts/laughter/merge.py "$W/b" "$W/written/rows" "$W/merged"
  python scripts/build_style_strengths.py --data "$W/whole"
  python scripts/laughter/strengths.py "$W/whole" "$W/merged"
  python scripts/build_focus_labels.py --annotations "$W/merged/annotations" --output "$W/merged/focus.json"
  # The quiet chuckles of the tagged recordings are spelled "хе", the loud written laughter stays "ха".
  python scripts/laughter/respell.py "$W/merged" "$W/respelled"
  # The service voices the tag itself in front of the first word; that is cut from the written-laughter recordings.
  python scripts/laughter/cut_tag_laugh.py "$W/respelled" "$OUT" "$LAUGH_AUDIO"
fi
wc -l "$OUT"/annotations/*.jsonl
