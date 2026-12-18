#!/usr/bin/env bash
# Train liltts v2 (Siren + Boyd) from scratch:
#   Stage 0/4: Acoustic model (100k steps, Looped Transformer text_loops=3 & prosody_loops=3,
#              style_film=true, prosody_focus=true, acoustic_voices=true, laughw_:6)
#   Stage 0.5: Optional text-only logical focus scorer on clean Ukrainian *word* sentences
#   Stage 1/4: L1 MelStage (256x4, 15k steps, --head-prosody own, --bf16) -> coarse hint mu
#   Stage 2/4: SmallFlowDecoder (--small, ~2.58M, 40k steps, --head-prosody own, --bf16)
#   Stage 3/4: Vocos 384x8 GAN fine-tune on frozen SmallFlow mels (15k steps, --mrd 0.5, NO gvar/ssim)
#   Stage 4/4: Attach generator + subset voices -> RUN/inference.pt
#
#   CUDA_VISIBLE_DEVICES=0 bash scripts/two_voices/run_v2.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export LILTTS_AUTO_STRESS=0

PY=${PY:-python}
DATA=${DATA:-data/two}
RUN=${RUN:-runs/two-v2}
VOCODER=${VOCODER:-runs/vocoder-384x8/vocoder-1000000.pt}
CRITICS=${CRITICS:-runs/vocoder-384x8/last.pt}
TEXT_FOCUS=${TEXT_FOCUS:-data/text_focus_uk.jsonl}
VOICES=${VOICES:-"Siren Boyd"}
ACOUSTIC_STEPS=${ACOUSTIC_STEPS:-100000}
HEAD_STEPS=${HEAD_STEPS:-15000}
FLOW_STEPS=${FLOW_STEPS:-40000}
GAN_STEPS=${GAN_STEPS:-15000}

mkdir -p "$RUN"

if [ ! -f "$RUN/config.json" ]; then
    "$PY" -c '
import json, pathlib, sys
cfg = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
cfg.update({
    "text_loops": 3,
    "prosody_loops": 3,
    "style_film": True,
    "has_focus_word": True,
    "prosody_focus": True,
    "acoustic_voices": True,
})
pathlib.Path(sys.argv[2]).write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
' "$DATA/config.json" "$RUN/config.json"
fi

if [ ! -e "$RUN/acoustic/done" ]; then
    echo "=== [0/4] Train Looped v2 Acoustic Model (${ACOUSTIC_STEPS} steps, --bf16) ==="
    RESUME_ARGS=()
    [ -f "$RUN/acoustic/last.pt" ] && RESUME_ARGS=(--resume "$RUN/acoustic/last.pt")
    "$PY" -u -m liltts train \
        --train "$DATA/annotations/train.jsonl" \
        --validation "$DATA/annotations/validation.jsonl" \
        --config "$RUN/config.json" \
        --output "$RUN/acoustic" \
        --styles "$DATA/styles.json" \
        --focus "$DATA/focus.json" \
        --strengths "$DATA/strengths.json" \
        --oversample '{"laughw_": 6}' \
        --frames-per-batch 20000 \
        --batch-rows-limit 64 \
        --learning-rate 4e-4 \
        --steps "$ACOUSTIC_STEPS" \
        --checkpoint-every 5000 \
        --milestone-every 20000 \
        --report-every 50 \
        --time-limit 86400 \
        --max-parameters 6000000 \
        --bf16 \
        --lazy-checks \
        --seed 42 \
        "${RESUME_ARGS[@]}" | tee -a "$RUN/acoustic.log"
    touch "$RUN/acoustic/done"
fi

BASE_MODEL="$RUN/acoustic/inference.pt"
if [ -f "$TEXT_FOCUS" ] && [ ! -e "$RUN/acoustic/focus.done" ]; then
    echo "=== [0.5/4] Train text-only focus scorer on $TEXT_FOCUS ==="
    "$PY" -u scripts/train_focus_scorer.py \
        "$RUN/acoustic/inference.pt" "$TEXT_FOCUS" \
        --output "$RUN/acoustic/inference-focus.pt" \
        --epochs 15 | tee "$RUN/focus.log"
    touch "$RUN/acoustic/focus.done"
fi
[ -f "$RUN/acoustic/inference-focus.pt" ] && BASE_MODEL="$RUN/acoustic/inference-focus.pt"

if [ ! -e "$RUN/head/done" ]; then
    echo "=== [1/4] Train MelStage (${HEAD_STEPS} steps, --head-prosody own, --bf16) ==="
    "$PY" -u scripts/train_mel_head.py \
        "$BASE_MODEL" "$DATA" "$RUN/head" \
        --head 256x4 \
        --vocoder "$VOCODER" \
        --strengths "$DATA/strengths.json" \
        --head-prosody own \
        --batch-frames 18000 \
        --max-batch 64 \
        --eval-limit 200 \
        --bf16 \
        --steps "$HEAD_STEPS" \
        --seed 42 | tee "$RUN/head.log"
    touch "$RUN/head/done"
fi

if [ ! -e "$RUN/flow/done" ]; then
    echo "=== [2/4] Train SmallFlowDecoder (${FLOW_STEPS} steps, --small, --head-prosody own, --bf16) ==="
    "$PY" -u scripts/train_flow_head.py \
        "$BASE_MODEL" "$DATA" "$RUN/flow" \
        --mu "$RUN/head/head.pt" \
        --small \
        --strengths "$DATA/strengths.json" \
        --head-prosody own \
        --batch-frames 18000 \
        --max-batch 64 \
        --eval-limit 128 \
        --bf16 \
        --steps "$FLOW_STEPS" \
        --seed 42 | tee "$RUN/flow.log"
    touch "$RUN/flow/done"
fi

if [ ! -e "$RUN/vocoder_gan/done" ]; then
    echo "=== [3/4] Fine-tune Vocos 384x8 GAN on frozen SmallFlow mels (${GAN_STEPS} steps, --mrd 0.5) ==="
    "$PY" -u scripts/finetune_generator.py \
        "$BASE_MODEL" "$DATA" "$RUN/vocoder_gan" \
        --flow "$RUN/flow/flow.pt" \
        --flow-steps 10 \
        --vocoder 384x8 \
        --vocoder-init "$VOCODER" \
        --critics "$CRITICS" \
        --strengths "$DATA/strengths.json" \
        --head-prosody own \
        --batch-frames 12000 \
        --max-batch 32 \
        --eval-limit 200 \
        --mrd 0.5 \
        --ssim 0 \
        --gvar 0 \
        --lr 1e-4 \
        --steps "$GAN_STEPS" \
        --checkpoint-every 5000 \
        --bf16 \
        --voice Siren \
        --tags "" angry whispers laughing \
        --seed 42 | tee "$RUN/vocoder_gan.log"
    touch "$RUN/vocoder_gan/done"
fi

echo "=== [4/4] Attach SmallFlow + Vocos GAN and subset voices -> $RUN/inference.pt ==="
"$PY" -u scripts/attach_generator.py \
    --model "$BASE_MODEL" \
    --flow "$RUN/flow/flow.pt" \
    --vocoder "$RUN/vocoder_gan/vocoder.pt" \
    --output "$RUN/inference-all-voices.pt"
"$PY" -u scripts/keep_voices.py "$RUN/inference-all-voices.pt" "$RUN/inference.pt" --voices $VOICES
rm -f "$RUN/inference-all-voices.pt"
echo "DONE: $RUN/inference.pt"
