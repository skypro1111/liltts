# liltts

**English** | [Українська](README.uk.md)

A small Ukrainian text-to-speech model with emotions: two voices, twelve style tags (and
continuous emotion mixing), explicit and automatic logical stress, and laughter written into
the text. About 16.8 million parameters with the flow-matching head and vocoder (~65 MB); it
speaks ~30× faster than real time on a CPU (ONNX Runtime) and runs entirely in the browser.

- **Demo** (runs in your browser, nothing is sent anywhere): https://tts.skravchenko.dev
- **Model weights:** https://huggingface.co/skypro1111/liltts
- **Dataset** the tagged voices were trained on: https://huggingface.co/datasets/skypro1111/ukrainian_emotional_dataset
- **Code:** https://github.com/skypro1111/liltts

This repository holds everything around the model: speaking from the command line and from
Python, export to ONNX and to a static browser page, preparation of recordings, and training.

The model turns text into symbols (rule-based grapheme-to-phoneme conversion with automatic
stress), encodes them with a looped transformer (3 recurrent passes), predicts how many frames
each symbol lasts, predicts pitch, voicing and energy with frame-level logical focus and FiLM
style conditioning, refines log-mel spectrograms via a compact 2.6M flow-matching decoder
(`SmallFlowDecoder`), and renders the 24 kHz mono waveform with a fine-tuned Vocos GAN vocoder.

### What's new in v2

- **No metallic reverb on whispers, laughter, or loud speech:** a compact 2.6M ConvNeXt
  conditional flow-matching stage (`SmallFlowDecoder`, 10 Euler steps) sits between the coarse
  mel head and Vocos, followed by Vocos 384×8 GAN fine-tuning (`--mrd 0.5`, no `--gvar`).
- **Looped Transformer prosody:** `text_loops=3` (4×3=12 effective encoder depth) and
  `prosody_loops=3` (2×3=6 effective prosody depth) with input injection and loop-step
  embeddings (+224K params total) for smoother phrasing and natural sentence endings.
- **Stronger & mixable emotions (`style_film`):** FiLM conditioning across prosody and acoustic
  stages, plus continuous emotion vector mixing (positive and negative weights) and clean
  high-intensity delivery (`--style-strength` up to `1.5–2.0`).
- **Logical sentence stress (`*word*` + text-trained scorer):** `prosody_focus` adds explicit
  pre-focal / focused / post-focal modulation, and the focus scorer is fine-tuned on clean
  Ukrainian text so automatic emphasis works even without `*...*` markers.
- **v1 weights preserved:** the original 14M v1 release remains available on Hugging Face under
  the `v1` tag (`hf download skypro1111/liltts liltts.pt --revision v1`).

liltts was inspired by [tiny-voca](https://github.com/n4ze3m/tiny-voca), FastSpeech, Vocos and
other work that we took as examples; see [Licence and credits](#licence-and-credits).

## Quick start

```
git clone https://github.com/skypro1111/liltts && cd liltts
pip install -e .
pip install huggingface_hub
hf download skypro1111/liltts liltts.pt --local-dir .      # or download the file from the model page

liltts speak --checkpoint liltts.pt --text "Добрий вечір! Як справи?" --output hello.wav
liltts speak --checkpoint liltts.pt --text "Я так довго на це чекала!" --voice Siren --style happy --output happy.wav
liltts speak --checkpoint liltts.pt --text "Послухай мене уважно. Ти дуже пошкодуєш." --voice Siren --style "angry:0.9,whispers:0.9" --style-strength 1.4 --output mix.wav
liltts speak --checkpoint liltts.pt --text "Я *вчора* купила нову машину, а не сьогодні." --voice Siren --output focus.wav
liltts speak --checkpoint liltts.pt --text "Ха-ха-ха! Оце так новина." --voice Boyd --style laughing --output laugh.wav
```

Voices of the published model: `Siren` (female), `Boyd` (male). Styles: `excited`, `angry`,
`happy`, `annoyed`, `sad`, `surprised`, `thoughtful`, `curious`, `whispers`, `shouting`,
`sarcastic`, `laughing`; without `--style` the voice is neutral.

## Install

```
pip install -e .            # torch, numpy, soundfile, num2words, ukrainian-word-stress
pip install -e ".[export]"  # adds onnx and onnxruntime for the exports
pip install -e ".[data]"    # adds what preparing training data needs (see below)
pip install -e ".[vocoder]" # adds vocos, for the scripts that train the mel and wave stages (see below)
pip install -e ".[test]"    # adds pytest and everything the tests use
```

## Speak

```
liltts speak --checkpoint liltts.pt --text "Добрий вечір! Як справи?" --output out.wav
liltts speak --checkpoint liltts.pt --text-file story.txt --output out.wav \
    --voice Boyd --style happy --style-strength 1.2 --speed 1.1 --pitch-offset 0.06 --pitch-span 1.2
liltts speak --checkpoint liltts.pt --text . --output . --list-voices
```

- Text of any length is cut into sentences; each is spoken as one utterance and the pieces are joined.
- Numbers, dates and common abbreviations are read out; stress is placed automatically.
- A stress mark `ˈ` (or a combining acute, `за́мок`) after a vowel fixes the stress of that word;
  `--no-auto-stress` (or `LILTTS_AUTO_STRESS=0`) keeps only such marks.
- `--style`: a single style name (`angry`) or a weighted mix (`"angry:0.9,whispers:0.9"`,
  negative weights such as `"happy:0.9,excited:-0.5"` are also supported).
- `--style-strength`: 1 is how the tag sounds in the recordings, less is calmer, more is stronger
  (in v2, `1.3–1.5` already delivers strong emotion cleanly without metallic artifacts).
- Logical sentence stress: wrap a word in `*asterisks*` (`Я *вчора* купила нову машину.`) to
  emphasise it explicitly, or leave them out for automatic focus prediction (`--focus-strength`
  scales emphasis; defaults to `1.0` automatic, `1.5` with `*word*`).
- Laughter is written in the text: `ха-ха-ха` aloud, `хе-хе` a chuckle, `х-х` a breath without voice.
- `--speed` is a factor, `--pitch-offset` is in natural-log frequency units (about 0.058 per
  semitone), `--pitch-span` widens or narrows the melody. `python -m liltts` works like `liltts`.
- Speed can change inside the text (the browser page has a button that writes the tag): `Це звичайно, [speed=0.7]а це повільно[/speed], і знову звичайно.`
  The factor of a tag multiplies `--speed` for the words it encloses, also across sentence ends; tags
  may be nested, and a tag takes effect from the next word. The frames the model predicts for every
  sound are divided by its factor, so pitch and timbre stay as they are.

From Python:

```python
import soundfile as sf
from liltts.checkpoint import load_checkpoint
from liltts.speak import speak

model = load_checkpoint("liltts.pt")                     # device="cuda" for a GPU
samples, utterances = speak(model, "Добрий вечір! Як справи?", "Siren")
sf.write("hello.wav", samples, model.config.sampling_rate_hz)

samples, _ = speak(model, "Не може бути. Невже це правда?", "Boyd", style="surprised",
                   style_strength=1.2, speed=1.05)
sf.write("surprised.wav", samples, model.config.sampling_rate_hz)
# float32 samples, peak-limited to 0.99; model.config.voice_names and .style_names list the choices

samples, _ = speak(model, "Слухай уважно: [speed=0.7]двері зачиняються о шостій[/speed]. Не спізнись!", "Siren")

# Continuous emotion mixing (positive and negative weights) and explicit *word* logical focus:
samples, _ = speak(model, "Послухай мене уважно. Ти дуже пошкодуєш.", "Siren",
                   style={"angry": 0.9, "whispers": 0.9}, style_strength=1.4)
samples, _ = speak(model, "Я *вчора* купила нову машину, а не сьогодні.", "Siren")
```

`synthesize(model, phonemes, voice, speed=[...])` takes a factor for every symbol of one utterance.

With ONNX Runtime, without PyTorch at synthesis time (the text front end is still this package):

```python
import json, numpy as np, onnxruntime as ort, soundfile as sf
from liltts.text import phonemize

session = ort.InferenceSession("build/model.onnx")       # liltts export-onnx --checkpoint liltts.pt --output build/model.onnx
meta = json.load(open("build/model.json"))
symbols = phonemize("Добрий вечір!")
one = lambda value: np.array([value], dtype=np.float32)
audio = session.run(["audio"], {
    "tokens": np.array([symbols.ids], dtype=np.int64), "stress": np.array([symbols.stress], dtype=np.int64),
    "voice": np.array([meta["voices"].index("Siren")], dtype=np.int64), "speed": one(1.0),
    "pitch_shift": one(0.0), "pitch_range": one(1.0),
    "style": np.array([meta["styles"].index("happy") + 1], dtype=np.int64),      # 0 is no style
    "style_strength": one(1.0)})[0][0]
sf.write("onnx.wav", audio / max(1.0, np.abs(audio).max() / 0.99), meta["sample_rate"])
```

The input `speed` holds one value, or one value for every symbol of `tokens`.

## Export

```
liltts export-onnx --checkpoint liltts.pt --output build/model.onnx
liltts export-web  --checkpoint liltts.pt --output site/ [--stress-corpus texts.jsonl] [--rebuild-stress]
liltts subset-voices liltts.pt one-voice.pt --voices Siren
```

`export-onnx` writes a graph that speaks one utterance (inputs `tokens`, `stress`, `voice`,
`speed`, `pitch_shift`, `pitch_range` and, for a model with styles, `style`, `style_strength`;
outputs `audio`, `durations`) and a `.json` file with the symbol inventory, voices and limits.
The graph does no validation: the caller keeps to `max_tokens` and limits the peak.

`export-web` writes `model.onnx`, `config.json`, the packed stress dictionary
(`stress.bin.xz`, `stress.bin.gz`) and `phonemizer.zip`, and checks the graph with ONNX Runtime.
The dictionary is built once (about a minute) and reused by later exports.

## Browser page

`web/` is a static page that runs the exported graph in the visitor's browser (ONNX Runtime Web,
WebAssembly): `index.html` (markup, styles and script), `worker.js` (loading and synthesis),
`player.js` (plays the chunks as they are made), `uk-frontend.js` (the Ukrainian front end in
JavaScript) and `404.html`. The text never leaves the browser.

```
liltts export-web --checkpoint liltts.pt --output build/web-model  # config.json, model.onnx, stress.bin.gz, ...
web/fetch_assets.sh build/web-model                               # or an http(s) address that holds the three files
python web/serve.py 8000                                          # then open http://localhost:8000/
```

`fetch_assets.sh` downloads ONNX Runtime Web 1.20.1 into `web/vendor/ort-1.20.1/` (three files,
checked against their SHA-256) and copies `config.json`, `model.onnx` and `stress.bin.gz` into
`web/model/`; neither folder is kept in git. To deploy, put the contents of `web/` (without
`tests/`, `serve.py` and `fetch_assets.sh`) on any static host. `serve.py` adds the
`Cross-Origin-Opener-Policy` and `Cross-Origin-Embedder-Policy` headers that let the runtime use
several threads; without them the page works on one thread. Use `localhost` or HTTPS: browsers
give other plain-HTTP addresses neither cache storage nor isolation. `?threads=1` on the page
address forces one thread.

## Preparing data

Training data are made in two steps, each resumable: acoustic features of the recordings, then
symbols with the number of frames each one lasts.

```
pip install -e ".[data]"    # librosa 0.11.0, scipy, pyarrow, torchaudio, transformers

# 1. Features: once per split, into one directory. Inputs are .jsonl or .parquet files with the
#    rows id, text, voice_id, audio (a path relative to the file, or embedded bytes), 24 kHz audio.
liltts prepare --inputs data/train.jsonl      --output features --split train      --config data/config.json --workers 16
liltts prepare --inputs data/validation.jsonl --output features --split validation --config data/config.json
liltts prepare --inputs data/test.jsonl       --output features --split test       --config data/config.json

# 2. Annotation: aligns every transcript to its recording and keeps the rows that pass the checks.
#    The recogniser facebook/wav2vec2-lv-60-espeak-cv-ft must already be in the Hugging Face cache.
liltts annotate --features features --output data/annotations --source-revision v1 --config data/config.json

# Other acceptance limits: nothing is aligned again, the rules are re-applied to the journal.
liltts annotate --features features --output data/annotations --source-revision v1 --config data/config.json \
    --resume --longest-sound-frames 90
```

`config.json` is a JSON object with at least `voice_names`; every other key has a default
(`src/liltts/config.py`). `prepare` writes `features/<split>.jsonl`, `<split>.rejected.jsonl` (each
refused row with its reason) and one tensor file per recording; `--resume` continues an
interrupted run. `annotate` writes `<split>.jsonl` (what training reads), `<split>.rejected.jsonl`,
`summary.json` and `annotations.json`; the directory is complete, and usable for training, only
after a run over all three splits without `--limit`. Transcripts carry their own stress marks:
automatic stress is off here.

From Python, a trainer opens the data and draws batches like this:

```python
from liltts.batching import open_training_data
from liltts.config import data_config

data = open_training_data(data_config("data/config.json"), "data/annotations/train.jsonl",
                          "data/annotations/validation.jsonl", frames_per_batch=9000, batch_rows_limit=32)
batch = data.next_batch(device="cuda")      # symbol_ids, frame_counts, mel_frames, prosody_frames, waveform, ...
```

Two reports:

```
liltts parameters --config data/config.json     # values per part of a freshly built model
liltts evaluate --checkpoint model.pt --annotations data/annotations --output report --label v1 --no-recogniser
```

`evaluate` speaks a few sentences of every split and some new ones, writes them next to the
recordings under `report/audio/` and compares them in `report/report.json`; without
`--no-recogniser` it also transcribes them (`pip install -e ".[evaluation]"`).

## Training

`liltts train` fits the acoustic model (text, timing, prosody and acoustic stages) to annotated
recordings. During training the audio is made by a source-filter stage (a pulse train and noise,
each shaped by a filter the model predicts), compared with the recording by spectral distances
and, from `--adversarial-from` on, judged by critics.

```
# 1. A run from nothing. config.json names the voices; with style_names it needs --styles (and
#    optionally --strengths), with has_focus_word it needs --focus (side files keyed by row id).
liltts train --train data/annotations/train.jsonl --validation data/annotations/validation.jsonl \
    --config data/config.json --output runs/base --steps 104000 --loss-weights '{"loudness_variation": 2}'

# 2. The command stops at --steps, after --time-limit (an hour by default), at the deadline of
#    --budget-file or when --halt-file appears, always with a saved state. Continue with the same
#    flags and --resume until the last line of runs/base/metrics.jsonl carries the last step.
liltts train --train ... --validation ... --config data/config.json --output runs/base --steps 104000 \
    --loss-weights '{"loudness_variation": 2}' --resume runs/base/last.pt

# 3. A new run from another run's checkpoint: another recipe, other recordings (--other-data), more
#    voices (after the old ones in voice_names, started from an old voice), styles, the focus stage.
liltts train --train tagged/train.jsonl --validation tagged/validation.jsonl --config tagged/config.json \
    --styles tagged/styles.json --focus tagged/focus.json --output runs/tagged --steps 208000 \
    --start-from runs/base/last.pt --other-data --new-voices-from F2

# 4. Listen to the model, or export it. inference.pt is written at every save; `container` makes
#    the same file from any training checkpoint.
liltts container --checkpoint runs/base/step-00008000.pt --output before-critics.pt
liltts speak --checkpoint runs/base/inference.pt --text "Добрий вечір!" --output out.wav
liltts export-onnx --checkpoint runs/base/inference.pt --output build/acoustic.onnx [--noise-input]
```

A run directory holds `config.json`, `recipe.json` (the flags that define the run, compared on
`--resume`), `metrics.jsonl` (one line per `--report-every` steps, with validation numbers at
every save), `last.pt` (everything needed to continue), numbered copies `step-<8 digits>.pt`
(every `--milestone-every` steps and at the adversarial start) and `inference.pt`. Use
`--device cpu` for a trial; `--adversarial-from 999999999` trains without critics, about three
times as fast. On a CPU a resumed run gives the same tensors, bit for bit, as an uninterrupted
one that saved at the same steps. A model trained here speaks through its source-filter stage:
`speak` and `export-onnx` take `inference.pt` as it is (the noise of a call is seeded; an
exported graph draws its own, or takes it as the input `noise` with `--noise-input`).

## A tagged voice, written laughter, several voices

`texts/emotion.tsv` holds lines with a style tag, `texts/laughter.tsv` lines with laughter written
in them (columns: id, tag, text, text with stress marks). A voice records them,
`scripts/build_emotion_data.sh` makes the data folder of one voice from the recordings, and
`scripts/merge_voices.py` joins the folders of several voices.

```
pip install -e ".[data]"

# 1. The recordings of both tables, one folder each (data/Siren-audio, data/Siren-laugh):
#      audio/<id>.wav    mono 24 kHz
#      manifest.jsonl    one row per recording: id, tag, text, audio_file, seconds and, when known,
#                        words (words heard) and words_in_text
#      meta/<id>.json    id, audio_file, sent_text (the text as the voice was given it) and words: a list
#                        of {text, start, end} in seconds (read by the laughter steps)
#    The published dataset has the audio and the texts of the two voices of the released model.

# 2. The data folder of the voice: manifests, features, alignment, laughter written into text and
#    frames, tag strengths, focus words. BASE_CONFIG: config.json of the model the voice is added to.
AUDIO=data/Siren-audio LAUGH_AUDIO=data/Siren-laugh BASE_CONFIG=runs/base/config.json VOICE=Siren \
    bash scripts/build_emotion_data.sh data/Siren

# 3. Several voices: build each with the same VOICES, TAG_ORDER and SPLIT_BY_TABLE=1, then merge.
TAGS=neutral,excited,angry,happy,annoyed,sad,surprised,thoughtful,curious,whispers,shouting,sarcastic,laughing
for voice in Siren Boyd; do
  AUDIO=data/$voice-audio LAUGH_AUDIO=data/$voice-laugh BASE_CONFIG=runs/base/config.json VOICE=$voice \
  VOICES=Siren,Boyd TAG_ORDER=$TAGS SPLIT_BY_TABLE=1 bash scripts/build_emotion_data.sh data/$voice
done
python scripts/merge_voices.py data/tagged data/Siren data/Boyd      # --own-tags: "angry@Boyd" beside "angry"

# 4. Train on the folder (third example of Training).
liltts train --train data/tagged/annotations/train.jsonl --validation data/tagged/annotations/validation.jsonl \
    --config data/tagged/config.json --styles data/tagged/styles.json --focus data/tagged/focus.json \
    --strengths data/tagged/strengths.json --output runs/tagged --steps 208000 \
    --start-from runs/base/last.pt --other-data --new-voices-from F2
```

The build script calls `python`, which must have this package installed. It takes `WORKERS`
(16) and `DEVICE` (`cuda`, for the recogniser) from the environment and writes
`<out>/{annotations,config.json,styles.json,focus.json,strengths.json}`; features and the
aligner's journal stay in `<out>-build`. To build again with other limits (`ALIGN_OPTIONS`,
`LAUGH_ALIGN_OPTIONS`, `ALL_BREATH=1`) delete `<out>`, keep `<out>-build` and run the script
again: nothing is analysed or aligned twice. `merge_voices.py` writes `strengths.json` only when
a voice has measured strengths (a tag needs 50 measurable training recordings).

Other scripts: `build_uk_dataset.py` (input manifests of the read corpus),
`build_focus_labels.py` and `build_style_strengths.py` (the side files, also run by the build
script), `style_classifier.py` (can the tag be told from the sound of the recordings and of a
checkpoint's speech), `fit_aligner_labels.py` (which recogniser label fits each sound).

## Generator stage and the two-voice chain

`liltts train` leaves an acoustic model that speaks through its source-filter stage. The scripts
under `scripts/` train the mel stage ("head") and the wave stage ("vocoder") for it and put the
three into one container that `speak` and the exports take. They are run from the repository
root and need `pip install -e ".[vocoder]"`.

```
# 1. A vocoder trained on recordings alone; one serves every model. The run can be killed and
#    started again with the same command (last.pt); vocoder-<step>.pt are its milestones.
python scripts/vocoder_pack.py <corpus root> data/vocoder --held data/manifests/validation.jsonl data/manifests/test.jsonl
python scripts/vocoder_train.py data/vocoder runs/vocoder-384x8 --kind 384x8 --steps 1000000

# 2. The head on the frozen acoustic model, then head and vocoder together, then one container.
#    The data folder holds annotations/ and, for a tagged model, styles.json, focus.json, strengths.json.
python scripts/train_mel_head.py runs/emotion/inference.pt data/emotion runs/emotion-head \
    --vocoder runs/vocoder-384x8/vocoder-1000000.pt --steps 20000 --strengths data/emotion/strengths.json
python scripts/finetune_generator.py runs/emotion/inference.pt data/emotion runs/emotion-generator \
    --head runs/emotion-head/head.pt --vocoder 384x8 --vocoder-init runs/vocoder-384x8/vocoder-1000000.pt \
    --critics runs/vocoder-384x8/last.pt --mrd 0.1 --ssim 1 --gvar 0.5 --lr 1e-4 --steps 20000 \
    --strengths data/emotion/strengths.json
python scripts/attach_generator.py --model runs/emotion/inference.pt --head runs/emotion-generator/head.pt \
    --vocoder runs/emotion-generator/vocoder.pt --output runs/emotion-neural/inference.pt
liltts speak --checkpoint runs/emotion-neural/inference.pt --text "Добрий вечір!" --output out.wav

# The three commands of step 2 in one, each skipped when its result is there; WEB also builds the browser files.
VOCODER=runs/vocoder-384x8/vocoder-1000000.pt CRITICS=runs/vocoder-384x8/last.pt [SEED=1 CACHE_STATES=1 WEB=site/] \
    bash scripts/build_generator.sh runs/emotion data/emotion runs/emotion-neural

# Wrappers that start or continue a training until it reaches its last step.
scripts/train_uk.sh base --steps 104000
scripts/train_emotion.sh runs/emotion data/emotion 208000 --start-from runs/base/last.pt --other-data --new-voices-from Alice

# Full v2 pipeline from scratch (Looped Transformer + style_film + prosody_focus + text focus scorer
# + L1 MelStage + SmallFlowDecoder + Vocos 384x8 GAN + subset-voices):
VOCODER=runs/vocoder-384x8/vocoder-1000000.pt CRITICS=runs/vocoder-384x8/last.pt \
    bash scripts/two_voices/run_v2.sh

# Individual v2 generator / focus steps:
python scripts/train_focus_scorer.py runs/two-v2/acoustic/inference.pt data/text_focus_uk.jsonl \
    --output runs/two-v2/acoustic/inference-focus.pt --epochs 15
python scripts/train_mel_head.py runs/two-v2/acoustic/inference-focus.pt data/two runs/two-v2/head \
    --head 256x4 --vocoder runs/vocoder-384x8/vocoder-1000000.pt --head-prosody own --steps 15000 --bf16
python scripts/train_flow_head.py runs/two-v2/acoustic/inference-focus.pt data/two runs/two-v2/flow \
    --mu runs/two-v2/head/head.pt --small --head-prosody own --steps 40000 --bf16
python scripts/finetune_generator.py runs/two-v2/acoustic/inference-focus.pt data/two runs/two-v2/vocoder_gan \
    --flow runs/two-v2/flow/flow.pt --flow-steps 10 --vocoder 384x8 \
    --vocoder-init runs/vocoder-384x8/vocoder-1000000.pt --critics runs/vocoder-384x8/last.pt \
    --head-prosody own --mrd 0.5 --ssim 0 --gvar 0 --lr 1e-4 --steps 15000 --bf16
python scripts/attach_generator.py --model runs/two-v2/acoustic/inference-focus.pt \
    --flow runs/two-v2/flow/flow.pt --vocoder runs/two-v2/vocoder_gan/vocoder.pt \
    --output runs/two-v2/inference.pt

# v1 two-voice pipeline from a base model (kept for reference):
# Two tagged voices from a base model, stage by stage or in one go (BASE, VOCODER, CRITICS, DATA, RUN,
# VOICES_TABLE, STEPS, ... are environment variables; see the head of the script).
bash scripts/two_voices/run.sh data        # each voice's data, then one folder
bash scripts/two_voices/run.sh acoustic    # both voices from the base (scripts/train_emotion.sh)
bash scripts/two_voices/run.sh voices      # the base voices leave the model; the kept ones must not change
bash scripts/two_voices/run.sh generator   # scripts/build_generator.sh, seeded
bash scripts/two_voices/run.sh sums        # sha256 of the inputs and of what was made
bash scripts/two_voices/run.sh all
```

Smaller tools: `scripts/keep_voices.py` (the same file as `liltts subset-voices`),
`scripts/two_voices/same_states.py` (are the acoustic states of held-out lines equal, to the bit, in two
containers), `scripts/select_voice.py` (a data folder with the rows of some voices) and
`scripts/two_voices/pitch_check.py` (heard against asked pitch).
`head.pt` is the state of a mel stage, a vocoder file holds `{"vocoder": state of a wave stage}`;
`--cache-states` computes the frozen model's acoustic states once (`scripts/frozen_states.py`).

## Tests

```
pytest
node --test web/tests/                           # page, worker, player (node 22, no packages)
python tools/check_js_frontend.py <texts.txt>    # JavaScript front end against the Python one
```

The tests of `scripts/` run every script on synthetic recordings; without the `vocos` package they
use the stand-in under `tests/standins/`.
The worker tests read the stress dictionary of a web export from `web/model/`, `local/web/model/`
or the folder named by `LILTTS_WEB_MODEL`, and are skipped when none is there.
`check_js_frontend.py` runs every line of a text file through both front ends, with the packed
dictionary (`--dictionary stress.bin.gz`, default `local/web/model/stress.bin.gz`) and without
one, and exits with status 1 when any line differs.

## Licence and credits

The code is under the Apache License 2.0 (`LICENSE`). The trained weights
(https://huggingface.co/skypro1111/liltts) are published separately under the MIT licence, and the
dataset (https://huggingface.co/datasets/skypro1111/ukrainian_emotional_dataset) under
CC BY 4.0.

liltts was inspired by the work of others, which we took as examples:
[tiny-voca](https://github.com/n4ze3m/tiny-voca) (a small text-to-speech model in the browser),
FastSpeech and FastSpeech 2 (non-autoregressive synthesis with predicted durations, pitch and
energy), Vocos (the wave stage follows its architecture; the generator scripts use its
discriminators and losses), GrainSpeech (structure and texture terms of the fine-tuning), HiFi-GAN
and UnivNet (the critics of the acoustic model's training), the Neural Homomorphic Vocoder (the
source-filter stage used during training). The pronunciation rules follow Wiktionary's uk-pron
module, stress comes from ukrainian-word-stress, the browser's number rules follow num2words, and
the exported graph runs on ONNX Runtime. `NOTICE` has the list.
