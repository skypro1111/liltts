# liltts

[English](README.md) | **Українська**

Невелика модель синтезу українського мовлення з емоціями: два голоси, дванадцять тегів
стилю (плюс плавне міксування емоцій), явний та автоматичний логічний наголос і сміх,
записаний просто в тексті. Близько 16,8 мільйонів параметрів разом із flow-matching головою
та вокодером (~65 МБ); на процесорі говорить у ~30× швидше за реальний час (ONNX Runtime)
і повністю працює в браузері.

- **Демо** (працює у вашому браузері, текст нікуди не надсилається): https://tts.skravchenko.dev
- **Ваги моделі:** https://huggingface.co/skypro1111/liltts
- **Датасет**, на якому навчено голоси з тегами: https://huggingface.co/datasets/skypro1111/ukrainian_emotional_dataset
- **Код:** https://github.com/skypro1111/liltts

У цьому репозиторії все довкола моделі: озвучення з командного рядка та з Python, експорт в
ONNX і в статичну сторінку для браузера, підготовка записів і навчання.

Модель перетворює текст на символи (правила вимови з автоматичним наголосом), кодує їх
зацикленим трансформером (Looped Transformer, 3 проходи), передбачає тривалості, висоту тону,
дзвінкість і гучність із логічним фокусом та FiLM-модуляцією емоцій, деталізує мел-спектрограму
компактним flow-matching декодером (`SmallFlowDecoder`, 2,6 млн) і будує моно-звук 24 кГц
донавчаним вокодером Vocos GAN.

### Що нового у v2

- **Прибрано металевий реверб на шепоті, сміху й гучних емоціях:** між мел-головою та Vocos
  додано компактний 2,6M ConvNeXt flow-matching (`SmallFlowDecoder`, 10 кроків Ейлера), а
  вокодер `Vocos 384×8` донавчено GAN-ом прямо на його виходах (`--mrd 0.5`, без `--gvar`).
- **Краща просодія через Looped Transformer:** `text_loops=3` (ефективна глибина 4×3=12) та
  `prosody_loops=3` (2×3=6) з input injection і loop-step ембедінгами (+224 тис. параметрів).
- **Виразніші емоції та мікси (`style_film`):** FiLM-модуляція просодії й акустики + вільне
  міксування емоцій із додатними й від'ємними вагами (`"angry:0.9,whispers:0.9"`).
- **Логічний наголос у реченні (`*слово*` і авто-фокус):** `prosody_focus` додає акцентування
  фокусного слова й пост-фокальне стиснення, а текстовий `focus_score` донавчено на чистих
  українських реченнях.
- **Ваги v1 збережено:** попередній реліз 14M лишається доступним на Hugging Face під тегом
  `v1` (`hf download skypro1111/liltts liltts.pt --revision v1`).

liltts надихався роботами [tiny-voca](https://github.com/n4ze3m/tiny-voca), FastSpeech, Vocos
та інших, які ми взяли за приклад; див. [Ліцензія та подяки](#ліцензія-та-подяки).

## Швидкий старт

```
git clone https://github.com/skypro1111/liltts && cd liltts
pip install -e .
pip install huggingface_hub
hf download skypro1111/liltts liltts.pt --local-dir .      # або завантажте файл зі сторінки моделі

liltts speak --checkpoint liltts.pt --text "Добрий вечір! Як справи?" --output hello.wav
liltts speak --checkpoint liltts.pt --text "Я так довго на це чекала!" --voice Siren --style happy --output happy.wav
liltts speak --checkpoint liltts.pt --text "Послухай мене уважно. Ти дуже пошкодуєш." --voice Siren --style "angry:0.9,whispers:0.9" --style-strength 1.4 --output mix.wav
liltts speak --checkpoint liltts.pt --text "Я *вчора* купила нову машину, а не сьогодні." --voice Siren --output focus.wav
liltts speak --checkpoint liltts.pt --text "Ха-ха-ха! Оце так новина." --voice Boyd --style laughing --output laugh.wav
```

Голоси опублікованої моделі: `Siren` (жіночий), `Boyd` (чоловічий). Стилі: `excited`
(захоплення), `angry` (злість), `happy` (радість), `annoyed` (роздратування), `sad` (сум),
`surprised` (подив), `thoughtful` (задума), `curious` (цікавість), `whispers` (шепіт),
`shouting` (крик), `sarcastic` (сарказм), `laughing` (сміх); без `--style` голос нейтральний.

## Встановлення

```
pip install -e .            # torch, numpy, soundfile, num2words, ukrainian-word-stress
pip install -e ".[export]"  # onnx та onnxruntime для експорту
pip install -e ".[data]"    # усе для підготовки навчальних даних
pip install -e ".[vocoder]" # vocos — для скриптів, що навчають мел-голову та вокодер
pip install -e ".[test]"    # pytest і все, що потрібне тестам
```

## Озвучення

```
liltts speak --checkpoint liltts.pt --text "Добрий вечір! Як справи?" --output out.wav
liltts speak --checkpoint liltts.pt --text-file story.txt --output out.wav \
    --voice Boyd --style happy --style-strength 1.2 --speed 1.1 --pitch-offset 0.06 --pitch-span 1.2
liltts speak --checkpoint liltts.pt --text . --output . --list-voices
```

- Текст будь-якої довжини ділиться на речення; кожне озвучується окремо, шматки з'єднуються.
- Числа, дати й поширені скорочення читаються словами; наголос ставиться автоматично.
- Знак наголосу `ˈ` (або комбінований акут, `за́мок`) після голосної фіксує наголос у слові;
  `--no-auto-stress` (або `LILTTS_AUTO_STRESS=0`) лишає тільки такі позначки.
- `--style`: назва одного стилю (`angry`) або мікс із вагами (`"angry:0.9,whispers:0.9"`,
  працюють і від'ємні ваги, наприклад `"happy:0.9,excited:-0.5"`).
- `--style-strength`: 1 — як тег звучить у записах, менше — стриманіше, більше — виразніше
  (у v2 `1,3–1,5` уже дає сильну виразність чисто й без металу).
- Логічний наголос у реченні: обгорніть слово зірочками (`Я *вчора* купила нову машину.`), або
  залиште без зірочок для автоматичного вибору (`--focus-strength` масштабує силу акценту).
- Сміх пишеться в тексті: `ха-ха-ха` — уголос, `хе-хе` — смішок, `х-х` — видих без голосу.
- `--speed` — множник швидкості, `--pitch-offset` — зсув висоти в натуральних логарифмах частоти
  (близько 0,058 на півтон), `--pitch-span` розширює або звужує мелодику.
  `python -m liltts` працює так само, як `liltts`.
- Швидкість можна міняти всередині тексту: `Це звичайно, [speed=0.7]а це повільно[/speed], і знову звичайно.`
  Множник тегу перемножується з `--speed` для слів усередині, зокрема й через межі речень; теги
  можна вкладати, тег діє з наступного слова. Кількість кадрів, яку модель передбачила для кожного
  звука, ділиться на його множник, тож висота тону й тембр не змінюються.

З Python:

```python
import soundfile as sf
from liltts.checkpoint import load_checkpoint
from liltts.speak import speak

model = load_checkpoint("liltts.pt")                     # device="cuda" для відеокарти
samples, utterances = speak(model, "Добрий вечір! Як справи?", "Siren")
sf.write("hello.wav", samples, model.config.sampling_rate_hz)

samples, _ = speak(model, "Не може бути. Невже це правда?", "Boyd", style="surprised",
                   style_strength=1.2, speed=1.05)
sf.write("surprised.wav", samples, model.config.sampling_rate_hz)
# відліки float32 з обмеженням піку 0,99; model.config.voice_names і .style_names — доступні голоси та стилі

samples, _ = speak(model, "Слухай уважно: [speed=0.7]двері зачиняються о шостій[/speed]. Не спізнись!", "Siren")

# Міксування емоцій (додатні й від'ємні ваги) та явний логічний наголос *слово*:
samples, _ = speak(model, "Послухай мене уважно. Ти дуже пошкодуєш.", "Siren",
                   style={"angry": 0.9, "whispers": 0.9}, style_strength=1.4)
samples, _ = speak(model, "Я *вчора* купила нову машину, а не сьогодні.", "Siren")
```

`synthesize(model, phonemes, voice, speed=[...])` приймає множник для кожного символу одного висловлювання.

Через ONNX Runtime, без PyTorch під час синтезу (текст на символи перетворює цей самий пакет):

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
    "style": np.array([meta["styles"].index("happy") + 1], dtype=np.int64),      # 0 — без стилю
    "style_strength": one(1.0)})[0][0]
sf.write("onnx.wav", audio / max(1.0, np.abs(audio).max() / 0.99), meta["sample_rate"])
```

Вхід `speed` містить одне значення або по одному на кожен символ `tokens`.

## Експорт

```
liltts export-onnx --checkpoint liltts.pt --output build/model.onnx
liltts export-web  --checkpoint liltts.pt --output site/ [--stress-corpus texts.jsonl] [--rebuild-stress]
liltts subset-voices liltts.pt one-voice.pt --voices Siren
```

`export-onnx` пише граф, що озвучує одне висловлювання (входи `tokens`, `stress`, `voice`,
`speed`, `pitch_shift`, `pitch_range` і, для моделі зі стилями, `style`, `style_strength`;
виходи `audio`, `durations`), та файл `.json` з набором символів, голосами й обмеженнями.
Граф нічого не перевіряє: довжину (`max_tokens`) і пік звуку контролює той, хто його викликає.

`export-web` пише `model.onnx`, `config.json`, стиснутий словник наголосів (`stress.bin.xz`,
`stress.bin.gz`) і `phonemizer.zip` та перевіряє граф в ONNX Runtime. Словник будується один
раз (близько хвилини) і використовується наступними експортами.

## Сторінка для браузера

`web/` — статична сторінка, що виконує експортований граф у браузері відвідувача (ONNX Runtime
Web, WebAssembly): `index.html` (розмітка, стилі, скрипт), `worker.js` (завантаження й синтез),
`player.js` (відтворення шматків у міру готовності), `uk-frontend.js` (українські правила тексту
на JavaScript) і `404.html`. Текст не залишає браузер.

```
liltts export-web --checkpoint liltts.pt --output build/web-model  # config.json, model.onnx, stress.bin.gz, ...
web/fetch_assets.sh build/web-model                                # або адреса http(s), де лежать ці три файли
python web/serve.py 8000                                           # і відкрийте http://localhost:8000/
```

`fetch_assets.sh` завантажує ONNX Runtime Web 1.20.1 у `web/vendor/ort-1.20.1/` (три файли з
перевіркою SHA-256) і копіює `config.json`, `model.onnx` та `stress.bin.gz` у `web/model/`; обидві
теки не зберігаються в git. Для розгортання покладіть вміст `web/` (без `tests/`, `serve.py` і
`fetch_assets.sh`) на будь-який статичний хостинг. `serve.py` додає заголовки
`Cross-Origin-Opener-Policy` і `Cross-Origin-Embedder-Policy`, з якими рушій працює в кілька
потоків; без них сторінка працює в один потік. Потрібен `localhost` або HTTPS. `?threads=1` в
адресі сторінки вмикає один потік примусово.

## Підготовка даних

Навчальні дані робляться у два кроки, кожен можна продовжити після зупинки: акустичні ознаки
записів, потім символи з кількістю кадрів на кожен.

```
pip install -e ".[data]"    # librosa 0.11.0, scipy, pyarrow, torchaudio, transformers

# 1. Ознаки: раз на кожну частину, в одну теку. Входи — файли .jsonl або .parquet з полями
#    id, text, voice_id, audio (шлях відносно файлу або вбудовані байти), звук 24 кГц.
liltts prepare --inputs data/train.jsonl      --output features --split train      --config data/config.json --workers 16
liltts prepare --inputs data/validation.jsonl --output features --split validation --config data/config.json
liltts prepare --inputs data/test.jsonl       --output features --split test       --config data/config.json

# 2. Розмітка: вирівнює кожен текст із записом і лишає рядки, що пройшли перевірки.
#    Розпізнавач facebook/wav2vec2-lv-60-espeak-cv-ft має вже бути в кеші Hugging Face.
liltts annotate --features features --output data/annotations --source-revision v1 --config data/config.json

# Інші пороги відбору: нічого не вирівнюється заново, правила застосовуються до журналу.
liltts annotate --features features --output data/annotations --source-revision v1 --config data/config.json \
    --resume --longest-sound-frames 90
```

`config.json` — об'єкт JSON щонайменше з `voice_names`; решта ключів мають типові значення
(`src/liltts/config.py`). Тека розмітки придатна для навчання лише після проходу всіх трьох
частин без `--limit`. Тексти несуть власні позначки наголосу: автоматичний наголос тут вимкнено.

Два звіти:

```
liltts parameters --config data/config.json     # кількість значень у кожній частині щойно створеної моделі
liltts evaluate --checkpoint liltts.pt --annotations data/annotations --output report --label v1 --no-recogniser
```

## Навчання

`liltts train` навчає акустичну модель (текст, тривалості, просодія, акустичні стани) на
розмічених записах. Під час навчання звук робить стадія «джерело — фільтр» (імпульси й шум,
сформовані фільтром, який передбачає модель); він порівнюється із записом спектральними
відстанями, а з кроку `--adversarial-from` його ще й оцінюють дискримінатори.

```
# 1. Запуск із нуля. config.json називає голоси; зі style_names потрібен --styles (і, за бажанням,
#    --strengths), з has_focus_word — --focus (додаткові файли з ключами-ідентифікаторами рядків).
liltts train --train data/annotations/train.jsonl --validation data/annotations/validation.jsonl \
    --config data/config.json --output runs/base --steps 104000 --loss-weights '{"loudness_variation": 2}'

# 2. Команда зупиняється на --steps, після --time-limit (типово година), у термін із --budget-file
#    або коли з'являється --halt-file, завжди зі збереженим станом. Продовжуйте тими самими
#    прапорцями з --resume, доки останній рядок runs/base/metrics.jsonl не матиме останнього кроку.
liltts train --train ... --validation ... --config data/config.json --output runs/base --steps 104000 \
    --loss-weights '{"loudness_variation": 2}' --resume runs/base/last.pt

# 3. Новий запуск від стану іншого: інший рецепт, інші записи (--other-data), нові голоси
#    (після старих у voice_names, стартують від старого голосу), стилі, наголошене слово.
liltts train --train tagged/train.jsonl --validation tagged/validation.jsonl --config tagged/config.json \
    --styles tagged/styles.json --focus tagged/focus.json --output runs/tagged --steps 208000 \
    --start-from runs/base/last.pt --other-data --new-voices-from F2

# 4. Послухати модель або експортувати її. inference.pt пишеться при кожному збереженні.
liltts container --checkpoint runs/base/step-00008000.pt --output before-critics.pt
liltts speak --checkpoint runs/base/inference.pt --text "Добрий вечір!" --output out.wav
liltts export-onnx --checkpoint runs/base/inference.pt --output build/acoustic.onnx [--noise-input]
```

Тека запуску містить `config.json`, `recipe.json` (прапорці, що визначають запуск; звіряються
при `--resume`), `metrics.jsonl`, `last.pt` (усе для продовження), нумеровані копії
`step-<8 цифр>.pt` та `inference.pt`. Для проби — `--device cpu`; `--adversarial-from 999999999`
навчає без дискримінаторів, приблизно втричі швидше.

## Голос із тегами, сміх, кілька голосів

`texts/emotion.tsv` містить репліки з тегом стилю, `texts/laughter.tsv` — репліки з написаним
сміхом (стовпці: id, тег, текст, текст із наголосами). Голос начитує їх,
`scripts/build_emotion_data.sh` збирає із записів теку даних одного голосу, а
`scripts/merge_voices.py` зливає теки кількох голосів.

```
pip install -e ".[data]"

# 1. Записи обох таблиць, по теці на кожну (data/Siren-audio, data/Siren-laugh):
#      audio/<id>.wav    моно, 24 кГц
#      manifest.jsonl    рядок на запис: id, tag, text, audio_file, seconds і, якщо відомо,
#                        words (скільки слів чути) та words_in_text
#      meta/<id>.json    id, audio_file, sent_text (текст, як його дали голосу) і words: список
#                        {text, start, end} у секундах (потрібен крокам зі сміхом)
#    В опублікованому датасеті є звук і тексти двох голосів випущеної моделі.

# 2. Тека даних голосу. BASE_CONFIG — config.json моделі, до якої додається голос.
AUDIO=data/Siren-audio LAUGH_AUDIO=data/Siren-laugh BASE_CONFIG=runs/base/config.json VOICE=Siren \
    bash scripts/build_emotion_data.sh data/Siren

# 3. Кілька голосів: кожен збирається з тими самими VOICES, TAG_ORDER і SPLIT_BY_TABLE=1, потім злиття.
TAGS=neutral,excited,angry,happy,annoyed,sad,surprised,thoughtful,curious,whispers,shouting,sarcastic,laughing
for voice in Siren Boyd; do
  AUDIO=data/$voice-audio LAUGH_AUDIO=data/$voice-laugh BASE_CONFIG=runs/base/config.json VOICE=$voice \
  VOICES=Siren,Boyd TAG_ORDER=$TAGS SPLIT_BY_TABLE=1 bash scripts/build_emotion_data.sh data/$voice
done
python scripts/merge_voices.py data/tagged data/Siren data/Boyd

# 4. Навчання на цій теці (третій приклад розділу «Навчання»).
liltts train --train data/tagged/annotations/train.jsonl --validation data/tagged/annotations/validation.jsonl \
    --config data/tagged/config.json --styles data/tagged/styles.json --focus data/tagged/focus.json \
    --strengths data/tagged/strengths.json --output runs/tagged --steps 208000 \
    --start-from runs/base/last.pt --other-data --new-voices-from F2
```

Ознаки записів і журнал вирівнювання лишаються в `<out>-build`: щоб зібрати дані знову з
іншими порогами, видаліть `<out>`, залиште `<out>-build` і запустіть скрипт ще раз.

## Генератор і ланцюжок двох голосів

`liltts train` дає акустичну модель, що говорить через стадію «джерело — фільтр». Скрипти в
`scripts/` навчають для неї мел-голову і вокодер та складають усе в один файл, який беруть
`speak` і експорти. Запускаються з кореня репозиторію, потрібен `pip install -e ".[vocoder]"`.

```
# 1. Вокодер, навчений на самих записах; один на всі моделі.
python scripts/vocoder_pack.py <корінь корпусу> data/vocoder --held data/manifests/validation.jsonl data/manifests/test.jsonl
python scripts/vocoder_train.py data/vocoder runs/vocoder-384x8 --kind 384x8 --steps 1000000

# 2. Голова на замороженій акустичній моделі, потім голова з вокодером разом, потім один файл —
#    усе однією командою; кожен крок пропускається, якщо його результат уже є.
VOCODER=runs/vocoder-384x8/vocoder-1000000.pt CRITICS=runs/vocoder-384x8/last.pt [SEED=1 CACHE_STATES=1 WEB=site/] \
    bash scripts/build_generator.sh runs/emotion data/emotion runs/emotion-neural
liltts speak --checkpoint runs/emotion-neural/inference.pt --text "Добрий вечір!" --output out.wav

# Обгортки, що запускають або продовжують навчання до останнього кроку.
scripts/train_uk.sh base --steps 104000
scripts/train_emotion.sh runs/emotion data/emotion 208000 --start-from runs/base/last.pt --other-data --new-voices-from Alice

# Повний ланцюжок v2 з нуля (Looped Transformer + style_film + prosody_focus + текстовий focus_score
# + MelStage + SmallFlowDecoder + Vocos 384x8 GAN + subset-voices):
VOCODER=runs/vocoder-384x8/vocoder-1000000.pt CRITICS=runs/vocoder-384x8/last.pt \
    bash scripts/two_voices/run_v2.sh

# Окремі кроки генератора та фокусу для v2:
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

# Попередній ланцюжок v1 від базової моделі (по етапах або одразу):
bash scripts/two_voices/run.sh data        # дані кожного голосу, потім одна тека
bash scripts/two_voices/run.sh acoustic    # обидва голоси від бази
bash scripts/two_voices/run.sh voices      # голоси бази видаляються з моделі
bash scripts/two_voices/run.sh generator   # scripts/build_generator.sh, із зерном
bash scripts/two_voices/run.sh sums        # sha256 входів і результатів
bash scripts/two_voices/run.sh all
```

Докладний опис кроків v1/v2 (`train_focus_scorer.py`, `train_mel_head.py`, `train_flow_head.py`,
`finetune_generator.py`, `attach_generator.py`) і менших інструментів — в
[англійському README](README.md#generator-stage-and-the-two-voice-chain).

## Тести

```
pytest
node --test web/tests/                           # сторінка, воркер, плеєр (node 22, без пакетів)
python tools/check_js_frontend.py <texts.txt>    # правила тексту на JavaScript проти Python
```

## Ліцензія та подяки

Код — під ліцензією Apache License 2.0 (`LICENSE`). Навчені ваги
(https://huggingface.co/skypro1111/liltts) публікуються окремо під ліцензією MIT, а датасет
(https://huggingface.co/datasets/skypro1111/ukrainian_emotional_dataset) — під
CC BY 4.0.

liltts надихався роботами інших, які ми взяли за приклад:
[tiny-voca](https://github.com/n4ze3m/tiny-voca) (невелика модель синтезу мовлення в браузері),
FastSpeech і FastSpeech 2 (неавторегресивний синтез із передбаченням тривалостей, висоти тону й
гучності), Vocos (вокодер повторює його архітектуру; скрипти генератора використовують його
дискримінатори і втрати), GrainSpeech (складники структури й текстури в донавчанні), HiFi-GAN та
UnivNet (дискримінатори в навчанні акустичної моделі), Neural Homomorphic Vocoder (стадія
«джерело — фільтр» під час навчання). Правила вимови зроблено за модулем uk-pron із Вікісловника,
наголос — із пакета ukrainian-word-stress, правила читання чисел у браузері — за num2words, а
експортований граф виконує ONNX Runtime. Повний перелік — у `NOTICE`.
