import json
import math

import numpy as np
import pytest
import torch

import datakit
from liltts import recogniser as recogniser_module
from liltts.alignment import (ENERGY_WINDOW, VOICELESS_IDS, FRICATIVE_IDS, align, best_path_spans, emission_spans,
                             frame_counts, frame_levels, library_spans, method_record, quality, silence_threshold)
from liltts.recogniser import SYMBOL_LABEL, label_ids, posteriors
from liltts.text import SOUNDING_IDS, SYMBOL_ID, SYMBOLS, phonemize

SHIFT, RATE = 256, 24000


def ids_of(symbols):
    return [SYMBOL_ID[symbol] for symbol in symbols.split()]


def silent_frames(frames, *ranges):
    flags = np.zeros(frames, dtype=bool)
    for first, last in ranges:
        flags[first:last + 1] = True
    return flags


# --- label table -------------------------------------------------------------------------------

# The whole table, written out: recogniser label -> inventory symbols.
TABLE = """
p: p pː | pʲ: pʲ pʲː | b: b bː | bʲ: bʲ bʲː | t: t tː | tʲ: tʲ tʲː | d: d dː | dʲ: dʲ dʲː | k: k kː | kʲ: kʲ kʲː
ɡ: ɡ ɡʲ ɡː ɡʲː | f: f fʲ fː fʲː | s: s sʲ sː sʲː | z: z zʲ zː zʲː d͡z d͡zː | ʃ: ʃ ʃː | ɕ: ʃʲ ʃʲː
ʒ: ʒ ʒʲ ʒː ʒʲː d͡ʒ d͡ʒː | x: x xʲ xː xʲː | h: ɦ ɦʲ ɦː ɦʲː | m: m mː | mʲ: mʲ mʲː | n: n nː | nʲ: nʲ nʲː
ɭ: l lː | ɭʲ: lʲ lʲː | r: r rː | rʲ: rʲ rʲː | v: ʋ ʋː w ʍ u̯ | vʲ: ʋʲ ʋʲː | ts: t͡s t͡sʲ t͡sː t͡sʲː d͡zʲ d͡zʲː
tʃ: t͡ʃ t͡ʃː | tʃʲ: t͡ʃʲ t͡ʃʲː | dʒ: d͡ʒʲ d͡ʒʲː | j: j jː | a: ɑ | e: ɛ | i: i ɪ | u: u | o: ɔ | <unk>: <unk>
"""


def test_label_table():
    expected = {}
    for entry in TABLE.replace("\n", " | ").split(" | "):
        if entry.strip():
            label, symbols = entry.strip().split(": ")
            for symbol in symbols.split():
                assert symbol not in expected
                expected[symbol] = label
    assert SYMBOL_LABEL == expected
    assert {SYMBOL_ID[symbol] for symbol in expected} == SOUNDING_IDS and len(expected) == 100
    assert len(set(expected.values())) == 40
    assert [ord(c) for c in SYMBOL_LABEL["ɡ"] + SYMBOL_LABEL["l"] + SYMBOL_LABEL["ʃʲ"]] == [0x261, 0x26D, 0x255]
    assert SYMBOL_LABEL["t͡s"] == "ts" and SYMBOL_LABEL["d͡ʒʲ"] == "dʒ"       # two letters, no tie

    vocabulary = {label: n for n, label in enumerate(["<pad>"] + sorted(set(expected.values())))}
    labels = label_ids(vocabulary)
    assert set(labels) == SOUNDING_IDS and labels[SYMBOL_ID["ɪ"]] == labels[SYMBOL_ID["i"]] == vocabulary["i"]
    del vocabulary["ɕ"], vocabulary["a"]
    with pytest.raises(ValueError, match="no label for: ʃʲ ʃʲː ɑ$"):
        label_ids(vocabulary)


def test_symbol_classes():
    assert sorted(VOICELESS_IDS) == [*range(17, 21), *range(25, 29), *range(33, 37), *range(41, 49), *range(53, 57),
                                     *range(61, 65), *range(89, 93), *range(97, 101), 108]
    assert sorted(FRICATIVE_IDS) == [*range(41, 49), *range(53, 57), *range(61, 65)]
    assert list(method_record(9).items()) == [
        ("alignment_version", 2), ("aligner", "facebook/wav2vec2-lv-60-espeak-cv-ft"),
        ("onset_offset_seconds", -0.019), ("min_pause_frames", 9), ("silence_below_peak_db", 45.0),
        ("silence_above_floor_db", 8.0), ("silence_ceiling_below_peak_db", 30.0), ("energy_window", 512)]


# --- posteriors ----------------------------------------------------------------------------------

def test_posteriors_prepare_the_signal():
    seen = {}

    class Probe:
        def logits(self, samples):
            seen["samples"] = samples
            return torch.arange(12.0).reshape(3, 4)

    wave = datakit.render("так, так.", "Anna") + 0.25
    scores = posteriors(Probe(), wave, RATE)
    samples = seen["samples"]
    assert samples.dtype == np.float32 and len(samples) == math.ceil(len(wave) * 2 / 3)       # 24 kHz -> 16 kHz
    assert abs(samples.mean()) < 1e-6 and abs(samples.std() - 1) < 1e-5
    assert scores.dtype == torch.float32 and scores.shape == (3, 4)
    assert torch.allclose(scores.exp().sum(1), torch.ones(3))
    posteriors(Probe(), wave[::3], 8000)
    assert len(seen["samples"]) == 2 * len(wave[::3])


def test_recogniser_from_a_local_cache(tmp_path, monkeypatch):
    """The wrapper against a tiny random model laid out like the hub cache; nothing is downloaded."""
    transformers = pytest.importorskip("transformers")
    revision = "0123456789abcdef0123456789abcdef01234567"
    repository = tmp_path / "models--facebook--wav2vec2-lv-60-espeak-cv-ft"
    snapshot = repository / "snapshots" / revision
    snapshot.mkdir(parents=True)
    (repository / "refs").mkdir()
    (repository / "refs" / "main").write_text(revision)
    labels = ["<pad>", "<s>", "</s>", "<unk>"] + sorted(set(SYMBOL_LABEL.values()) - {"<unk>"})
    (snapshot / "vocab.json").write_text(json.dumps({label: n for n, label in enumerate(labels)}), encoding="utf-8")
    torch.manual_seed(0)
    transformers.Wav2Vec2ForCTC(transformers.Wav2Vec2Config(
        vocab_size=len(labels), hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32,
        conv_dim=(8,) * 7, num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=2, pad_token_id=0,
        feat_extract_norm="layer", do_stable_layer_norm=True)).save_pretrained(snapshot)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    recogniser = recogniser_module.Recogniser(recogniser_module.NAME, "cpu", cache_dir=tmp_path)
    assert recogniser.revision == revision and recogniser.blank == 0 and recogniser._model is None
    assert set(label_ids(recogniser.vocabulary)) == SOUNDING_IDS
    wave = datakit.render("так, так.", "Borys")
    scores = posteriors(recogniser, wave, RATE)
    resampled = math.ceil(len(wave) * 2 / 3)
    assert scores.shape == ((resampled - 400) // 320 + 1, len(labels)) and scores.dtype == torch.float32
    assert torch.allclose(scores.exp().sum(1), torch.ones(len(scores)), atol=1e-5)
    assert torch.equal(scores, posteriors(recogniser, wave, RATE))
    recogniser.release()
    assert recogniser._model is None


# --- best path -------------------------------------------------------------------------------------

def sharp(frames, labels_per_frame, size=6, other=-20.0):
    scores = np.full((frames, size), other)
    for frame, label in enumerate(labels_per_frame):
        scores[frame, label] = 0.0
    return scores


def test_best_path():
    #                    frame: 0  1  2  3  4  5  6  7  8
    scores = sharp(9, [0, 2, 2, 0, 2, 3, 3, 0, 0])
    for spans in (best_path_spans, library_spans, emission_spans):
        assert spans(scores, [2, 2, 3]) == [(1, 2), (4, 4), (5, 6)]
    # Equal neighbours need a blank between them: two frames cannot hold them.
    for spans in (best_path_spans, library_spans):
        with pytest.raises(ValueError, match="^audio is too short for this phoneme sequence$"):
            spans(sharp(2, [2, 2]), [2, 2])
        with pytest.raises(ValueError, match="too short"):
            spans(sharp(2, [1, 2]), [1, 2, 3])
        assert spans(sharp(3, [2, 0, 2]), [2, 2]) == [(0, 0), (2, 2)]
        assert spans(sharp(2, [1, 2]), [1, 2]) == [(0, 0), (1, 1)]


def test_best_path_ties():
    """All scores equal: the path ends in the final blank, and of equal predecessors the same
    state is taken before an earlier one, so every label is left as early as it can be."""
    flat = np.zeros((6, 4))
    assert best_path_spans(flat, [1, 2]) == [(0, 0), (1, 1)]
    assert best_path_spans(flat, [1, 1]) == [(0, 0), (2, 2)]
    assert best_path_spans(flat, [1]) == [(0, 0)]
    with pytest.raises(ValueError, match="too short"):
        best_path_spans(np.full((3, 3), -np.inf), [1])


def test_own_programme_agrees_with_the_library():
    rng = np.random.default_rng(5)
    for _ in range(300):
        size, count = int(rng.integers(4, 41)), int(rng.integers(1, 25))
        frames = int(rng.integers(count, 4 * count + 8))
        labels = rng.integers(1, size, count).tolist()
        scores = torch.log_softmax(torch.from_numpy(rng.normal(size=(frames, size)) * rng.choice([0.5, 2, 6])), -1)
        outcomes = []
        for spans in (best_path_spans, library_spans):
            try:
                outcomes.append(spans(scores.float(), labels))
            except ValueError as error:
                outcomes.append(str(error))
        if outcomes[0] != outcomes[1]:      # only a near-tie within single precision may fall the other way
            assert abs(path_score(scores, labels, outcomes[0]) - path_score(scores, labels, outcomes[1])) < 1e-4


def path_score(scores, labels, spans):
    chosen = np.zeros(len(scores), dtype=int)
    for (first, last), label in zip(spans, labels):
        chosen[first:last + 1] = label
    return float(scores.double().numpy()[np.arange(len(scores)), chosen].sum())


# --- level and silence -------------------------------------------------------------------------------

def test_levels_and_threshold():
    rng = np.random.default_rng(1)
    frames = 120
    wave = (rng.standard_normal(frames * SHIFT) * np.repeat(rng.choice([1e-4, 0.03, 0.3], frames), SHIFT))
    wave = wave.astype(np.float32)
    levels = frame_levels(wave, frames, SHIFT)
    padded = np.concatenate([np.zeros(256), wave.astype(np.float64), np.zeros(256)])
    direct = np.array([10 * np.log10(max(np.mean(padded[i * SHIFT:i * SHIFT + ENERGY_WINDOW] ** 2), 1e-12))
                       for i in range(frames)])
    assert levels.dtype == np.float64 and np.abs(levels - direct).max() < 1e-4
    running = np.cumsum(np.concatenate([[0.0], padded ** 2]))          # the prescribed order of the additions
    assert np.array_equal(levels, 10 * np.log10(np.maximum((running[np.arange(frames) * SHIFT + 512]
                                                            - running[np.arange(frames) * SHIFT]) / 512, 1e-12)))
    assert frame_levels(np.zeros(4 * SHIFT, dtype=np.float32), 4, SHIFT).tolist() == [-120.0] * 4

    ordered = np.sort(levels)

    def percentile(p):
        position = p / 100 * (frames - 1)
        low = int(position)
        return ordered[low] + (ordered[min(low + 1, frames - 1)] - ordered[low]) * (position - low)

    expected = min(percentile(95) - 30, max(percentile(95) - 45, percentile(2) + 8))
    assert silence_threshold(levels) == pytest.approx(expected, abs=1e-9)
    # A clean recording: 45 dB below the loud parts. A noisy one: 8 dB above its floor, at most 30 dB below.
    assert silence_threshold(np.array([-80.0] * 10 + [-10.0] * 90)) == pytest.approx(-55.0)
    assert silence_threshold(np.array([-50.0] * 10 + [-10.0] * 90)) == pytest.approx(-42.0)
    assert silence_threshold(np.array([-20.0] * 10 + [-10.0] * 90)) == pytest.approx(-40.0)


# --- frame counts ---------------------------------------------------------------------------------------

EXAMPLE = ids_of("<bos> m ɑ , <sp> t ɔ <sp> s i ? <eos>")
EXAMPLE_SILENCE = [(0, 19), (45, 94), (128, 131), (175, 199)]


def test_worked_example():
    counts = frame_counts(EXAMPLE, [12, 18, 60, 66, 72, 80], silent_frames(200, *EXAMPLE_SILENCE), SHIFT, RATE)
    assert counts == [20, 12, 13, 50, 0, 27, 12, 0, 15, 26, 0, 25]
    assert all(type(count) is int for count in counts)


def test_pause_rules():
    def counts(symbols, emissions, *silence, frames=200, pause=7):
        return frame_counts(ids_of(symbols), emissions, silent_frames(frames, *silence), SHIFT, RATE, pause)

    # No silence anywhere: sounds only, each from its onset to the next one's.
    assert counts("<bos> m ɑ <sp> t ɔ <eos>", [12, 18, 60, 66]) == [0, 32, 79, 0, 11, 78, 0]
    # A pause goes to the first pause mark of the group, wherever it stands in it...
    assert counts("<bos> m <sp> ( , . t <eos>", [10, 60], (40, 60))[2:6] == [0, 0, 21, 0]
    # ...else to the first other mark, else to the word gap, else to whatever comes first.
    assert counts("<bos> m <sp> ( \" t <eos>", [10, 60], (40, 60))[2:5] == [0, 21, 0]
    assert counts("<bos> m <sp> t <eos>", [10, 60], (40, 60))[2] == 21
    assert counts("<bos> m <eos> <bos> t <eos>", [10, 60], (40, 60))[2:4] == [21, 0]
    # Non-silent frames between the first and the last silent one belong to the pause too,
    # and what the pause does not take stays with the sound on its side.
    split = counts("<bos> m , t <eos>", [10, 60], (40, 43), (57, 59))
    assert split == [0, 40, 20, 140, 0]
    # Silent frames are counted over the interval, not as one run: 4 + 3 make a pause of 7...
    assert counts("<bos> m , t <eos>", [10, 60], (40, 43), (57, 59), pause=8) == [0, 111, 0, 89, 0]
    # ...and without a symbol between two sounds there is never a pause, whatever the signal does.
    assert counts("<bos> m t <eos>", [10, 60], (40, 90)) == [0, 111, 89, 0]
    # Leading: everything up to the LAST silent frame before the first anchor, silent or not.
    assert counts("<bos> m t <eos>", [10, 60], (2, 3), (8, 9))[:2] == [10, 101]
    # Trailing: from the FIRST silent frame after the last anchor.
    assert counts("<bos> m t <eos>", [10, 60], (150, 151), (190, 199)) == [0, 111, 39, 50]
    # The anchor frame of a sound is never given away, even inside silence.
    assert counts("<bos> m , t <eos>", [10, 60], (0, 199)) == [20, 1, 93, 1, 85]


def test_crowded_and_failing_alignments():
    silence = np.zeros(40, dtype=bool)
    # Sounds emitted in the same or the next recogniser frame are pushed one acoustic frame apart.
    assert frame_counts(ids_of("<bos> m ɑ t <eos>"), [5, 5, 5], silence, SHIFT, RATE) == [0, 12, 1, 27, 0]
    with pytest.raises(ValueError, match="^audio is too short for this phoneme sequence$"):
        frame_counts(ids_of("<bos> m ɑ t <eos>"), [20, 20, 21], silence, SHIFT, RATE)
    for emissions in ([], [3], [3, 4, 5, 6]):
        with pytest.raises(ValueError, match="^phoneme count differs from alignment$"):
            frame_counts(ids_of("<bos> m ɑ t <eos>"), emissions, silence, SHIFT, RATE)
    with pytest.raises(ValueError, match="phoneme count differs"):
        frame_counts(ids_of("<bos> , <eos>"), [], silence, SHIFT, RATE)


def test_frame_counts_keep_their_promises():
    rng = np.random.default_rng(11)
    symbols = ["<sp>", ",", ".", "?", "—", "(", "m", "ɑ", "t", "s", "i", "ɔ", "k"]
    for _ in range(300):
        middle = [str(rng.choice(symbols)) for _ in range(int(rng.integers(1, 30)))]
        ids = ids_of(" ".join(["<bos>", "m"] + middle + ["<eos>"]))
        sounds = sum(n in SOUNDING_IDS for n in ids)
        frames = int(rng.integers(40, 400))
        emissions = np.sort(rng.integers(0, int(frames * SHIFT / RATE / 0.02), sounds)).tolist()
        silence = rng.random(frames) < rng.choice([0.0, 0.2, 0.7])
        try:
            counts = frame_counts(ids, emissions, silence, SHIFT, RATE)
        except ValueError as error:
            assert str(error) == "audio is too short for this phoneme sequence"
            continue
        assert sum(counts) == frames and min(counts) >= 0
        assert all(count >= 1 for n, count in zip(ids, counts) if n in SOUNDING_IDS)


# --- quality measures ------------------------------------------------------------------------------------

def test_quality_measures():
    ids = ids_of("<bos> s ɑ , t i <eos>")
    counts = [3, 4, 162, 5, 1, 2, 13]
    frames = sum(counts)
    spans, labels = [(2, 3), (5, 5), (9, 12), (14, 14)], [1, 2, 3, 2]
    scores = np.log(np.full((20, 4), 1e-3, dtype=np.float32))
    scores[2:4, 1], scores[5, 2], scores[9:13, 3], scores[14, 2] = np.log([0.9, 0.5]), np.log(0.05), np.log(0.8), np.log(0.09)
    voiced = np.zeros(frames, dtype=bool)
    voiced[20] = True                   # one of the 160 inner frames of the long vowel
    voiced[4] = True                    # one of the two inner frames of s; t and i have no inner frames
    voiced[1] = voiced[170] = True      # two pause frames
    levels = np.linspace(-80.0, -10.0, frames)
    qc = quality(ids, counts, spans, scores, labels, voiced, levels, -47.26, SHIFT, RATE)
    assert list(qc) == ["token_probability_mean", "weak_phone_fraction", "max_phone_frames",
                        "one_frame_phone_fraction", "phones_per_second", "pause_frames", "leading_frames",
                        "trailing_frames", "vowel_voiced", "voiceless_voiced", "pause_voiced", "pause_level_db",
                        "speech_level_db", "silence_threshold_db"]
    pause = np.r_[0:3, 169:174, 177:190]
    assert qc == {
        "token_probability_mean": 0.41, "weak_phone_fraction": 0.5,         # (0.7 + 0.05 + 0.8 + 0.09) / 4
        "max_phone_frames": 162, "one_frame_phone_fraction": 0.25,
        "phones_per_second": round(4 / (169 * 256 / 24000), 2), "pause_frames": 21, "leading_frames": 3,
        "trailing_frames": 13,
        # 1/160 = 0.00625 is rounded numpy's way here (0.0062), where decimal rounding gives 0.0063.
        "vowel_voiced": 0.0062, "voiceless_voiced": 0.5,
        "pause_voiced": round(2 / 21, 4), "pause_level_db": round(float(levels[pause].mean()), 1),
        "speech_level_db": round(float(np.percentile(np.delete(levels, pause), 95)), 1),
        "silence_threshold_db": -47.3}
    assert round(1 / 160, 4) == 0.0063
    assert all(type(value) in (int, float) for value in qc.values())
    assert json.dumps(qc).startswith('{"token_probability_mean": 0.41, "weak_phone_fraction": 0.5, "max_phone_frames": 162,')

    alone = quality(ids_of("<bos> ɑ <eos>"), [0, 162, 0], [(0, 0)], scores, [1], voiced[:162], levels[:162], -50,
                    SHIFT, RATE)
    assert alone["voiceless_voiced"] is None and alone["pause_voiced"] is None and alone["pause_level_db"] is None
    assert alone["pause_frames"] == 0 and alone["phones_per_second"] == round(1 / (162 * 256 / 24000), 2)
    short = quality(ids_of("<bos> ɑ t <eos>"), [0, 2, 2, 0], [(0, 0), (1, 1)], scores, [1, 1], voiced[:4],
                    levels[:4], -50, SHIFT, RATE)
    assert short["vowel_voiced"] is None and short["voiceless_voiced"] is None      # no symbol of three frames


# --- one recording ------------------------------------------------------------------------------------------

def test_align_a_recording(corpus):
    text = "тато тут, а ми там."
    ids, planned = datakit.plan(text)
    wave = datakit.render(text, "Anna", seed=2)
    frames = len(wave) // SHIFT
    voiced = np.repeat([n in SOUNDING_IDS and n not in VOICELESS_IDS for n in ids], planned).astype(np.float32)
    labels = label_ids(corpus.recogniser.vocabulary)
    counts, qc = align(corpus.recogniser, labels, ids, frames, wave, voiced, corpus.config)
    assert sum(counts) == frames and len(counts) == len(ids)
    assert np.abs(np.cumsum(counts) - np.cumsum(planned)).max() <= 1      # every boundary within a frame of the truth
    comma = ids.index(SYMBOL_ID[","])
    assert counts[comma] == planned[comma] - 1 and counts[0] == planned[0]
    assert all(count == 0 for n, count in zip(ids, counts) if SYMBOLS[n] in ("<sp>", "."))
    assert qc["token_probability_mean"] > 0.99 and qc["weak_phone_fraction"] == 0.0
    assert qc["pause_frames"] == counts[0] + counts[comma] + counts[-1]
    assert qc["vowel_voiced"] == 1.0 and qc["pause_voiced"] == 0.0 and qc["pause_level_db"] < -70
    assert -20 < qc["speech_level_db"] < -10 and qc["silence_threshold_db"] == round(qc["silence_threshold_db"], 1)

    for bad_wave, bad_voiced in ((wave[:-1], voiced), (wave, voiced[:-1])):
        with pytest.raises(ValueError, match="^waveform length must be frames \\* hop$"):
            align(corpus.recogniser, labels, ids, frames, bad_wave, bad_voiced, corpus.config)
    long_text = phonemize("тато тут, а ми там, і мама тут, і всі ми там разом.", auto_stress=False).ids
    with pytest.raises(ValueError, match="^audio is too short for this phoneme sequence$"):
        align(corpus.recogniser, labels, long_text, 32, wave[:32 * SHIFT], voiced[:32], corpus.config)
