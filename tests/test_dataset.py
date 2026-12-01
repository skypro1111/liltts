import argparse
import json
import shutil

import numpy as np
import pytest
import torch

from liltts.annotate import EARLIER_FRONTEND
from liltts.batching import (LengthGroupedSampler, add_data_flags, assemble, open_training_data, oversampled,
                            round_robin, training_pool)
from liltts.config import Config
from liltts.dataset import SpeechDataset, clean_pitch
from liltts.records import file_hash, read_record, read_records, write_record
from liltts.text import SOUNDING_IDS, VOWEL_IDS

STYLES = dict(style_names=("happy", "whispers"), voiceless_style_names=("whispers",))


def styled(config, **changes):
    return Config(voice_names=config.voice_names, frame_limit=config.frame_limit, any_waveform_method=True,
                  **{**STYLES, **changes})


def rewritten(annotations, tmp_path, change, split="train"):
    """A copy of the annotation directory whose rows of one split went through ``change(rows)``."""
    folder = tmp_path / "annotations"
    if folder.exists():
        shutil.rmtree(folder)
    shutil.copytree(annotations, folder)
    rows = read_records(folder / f"{split}.jsonl")
    changed = change(rows)      # edits the rows in place, or returns other rows
    if isinstance(changed, list) and all(isinstance(row, dict) for row in changed):
        rows = changed
    (folder / f"{split}.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                                           encoding="utf-8")
    return folder / f"{split}.jsonl"


# --- pitch cleaning -----------------------------------------------------------------------------

def test_clean_pitch_example():
    pitch = np.array([0, 0, .1, .1, .8, .2, .2, 0, 0, .5, .5, .5, 0], dtype=np.float32)
    voiced = np.array([0, 0, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 0], dtype=np.float32)
    curve, reliable = clean_pitch(pitch, voiced)
    assert curve.dtype == reliable.dtype == np.float32
    assert reliable.tolist() == [0, 0, 1, 1, 0, 1, 1, 0, 0, 1, 1, 1, 0]
    assert np.allclose(curve, [.1, .1, .1, .1, .15, .2, .2, .3, .4, .5, .5, .5, .5], atol=1e-7)
    assert np.array_equal(curve[reliable > 0], pitch[reliable > 0])         # reliable frames keep their value


def test_clean_pitch_rules():
    # Fewer than three voiced frames: no median test, whatever the values.
    curve, reliable = clean_pitch(np.array([0, .1, 2.0, 0], dtype=np.float32), [0, 1, 1, 0])
    assert reliable.tolist() == [0, 1, 1, 0] and np.allclose(curve, [.1, .1, 2.0, 2.0])
    # Nothing voiced: a flat zero curve.
    curve, reliable = clean_pitch(np.array([.3, .4], dtype=np.float32), [0, 0.5])
    assert curve.tolist() == [0, 0] and reliable.tolist() == [0, 0]
    # The median runs over the voiced frames only, closed up, with the edges repeated: the
    # jump at the start is seen against (.9 .9 .9 .1 .1) and stays, the single .9 later goes.
    pitch = np.array([.9, 0, 0, .1, .1, .1, .9, .1, .1], dtype=np.float32)
    curve, reliable = clean_pitch(pitch, [1, 0, 0, 1, 1, 1, 1, 1, 1])
    assert reliable.tolist() == [1, 0, 0, 1, 1, 1, 0, 1, 1]
    assert np.allclose(curve, [.9, .9 - .8 / 3, .9 - 1.6 / 3, .1, .1, .1, .1, .1, .1], atol=1e-6)
    # Exactly at the limit is not beyond it (compared in single precision).
    pitch = np.array([0, 0, 0, .45, 0], dtype=np.float32)
    assert clean_pitch(pitch, np.ones(5))[1].tolist() == [1, 1, 1, 1, 1]
    pitch[3] = np.nextafter(np.float32(.45), np.float32(1))
    assert clean_pitch(pitch, np.ones(5))[1].tolist() == [1, 1, 1, 0, 1]
    # All frames dropped cannot happen (the median is one of the values), a lone survivor holds the curve flat.
    curve, reliable = clean_pitch(np.array([.2, 0, 0], dtype=np.float32), [1, 0, 0])
    assert curve.tolist() == [np.float32(.2)] * 3 and reliable.tolist() == [1, 0, 0]


# --- opening a manifest ----------------------------------------------------------------------------

def test_open_and_read(corpus, features, annotations):
    config = corpus.config
    dataset = SpeechDataset(annotations / "train.jsonl", config)
    rows = read_records(annotations / "train.jsonl")
    assert len(dataset) == 8 and dataset.ids == [row["id"] for row in rows]
    assert dataset.frames == [row["frames"] for row in rows]
    assert dataset.dataset_fingerprint == file_hash(annotations / "train.jsonl")
    assert dataset.annotation_fingerprint == read_record(annotations / "annotations.json")["fingerprint"]

    exact = SpeechDataset(annotations / "train.jsonl", config, keep_in_memory=False)
    for index, row in enumerate(rows):
        stored = torch.load(features / row["path"], weights_only=True)
        example = exact[index]
        assert list(example) == ["symbol_ids", "stress_ids", "frame_counts", "voice_id", "waveform", "mel_frames",
                                 "prosody_frames", "pitch_reliable"]
        frames, symbols = row["frames"], len(row["tokens"])
        for name, source in (("symbol_ids", "tokens"), ("stress_ids", "stress"), ("frame_counts", "durations")):
            assert example[name].dtype == torch.int64 and example[name].tolist() == row[source]
        assert example["frame_counts"].sum() == frames and example["symbol_ids"].shape == (symbols,)
        assert example["voice_id"] == config.voice_names.index(row["speaker"]) and type(example["voice_id"]) is int
        assert torch.equal(example["waveform"], stored["wave"]) and example["waveform"].shape == (frames * 256,)
        assert torch.equal(example["mel_frames"], stored["mel"]) and example["mel_frames"].shape == (frames, 80)
        prosody, reliable = example["prosody_frames"], example["pitch_reliable"]
        assert prosody.dtype == reliable.dtype == torch.float32
        assert prosody.shape == (frames, 3) and reliable.shape == (frames,)
        assert torch.equal(prosody[:, 1], stored["prosody"][:, 1])                  # the recorded flag
        assert torch.equal(prosody[:, 2], (stored["prosody"][:, 2] + 4.0) / 2.0)    # (ln RMS + 4) / 2
        curve, mask = clean_pitch(stored["prosody"][:, 0].numpy(), stored["prosody"][:, 1].numpy())
        assert np.array_equal(prosody[:, 0].numpy(), curve) and np.array_equal(reliable.numpy(), mask)
        trusted = reliable > 0
        assert torch.equal(prosody[trusted, 0], stored["prosody"][trusted, 0])
        assert bool((stored["prosody"][trusted, 1] == 1).all()) and 0 < int(trusted.sum()) < frames
        assert bool((prosody[~trusted, 0] != 0).all())      # continuous through the unvoiced frames
        assert torch.equal(exact[index]["waveform"], stored["wave"])    # every read comes from the file


def test_memory_cache(corpus, features, annotations):
    dataset = SpeechDataset(annotations / "test.jsonl", corpus.config)
    stored = torch.load(features / dataset.rows[1]["path"], weights_only=True)
    first, second, third = dataset[1], dataset[1], dataset[1]
    assert torch.equal(first["waveform"], stored["wave"]) and torch.equal(first["mel_frames"], stored["mel"])
    for later in (second, third):
        assert later["waveform"].dtype == later["mel_frames"].dtype == torch.float32
        assert torch.equal(later["waveform"], stored["wave"].half().float())    # the half-precision round trip
        assert torch.equal(later["mel_frames"], stored["mel"].half().float())
        assert not torch.equal(later["mel_frames"], stored["mel"])
        assert (later["waveform"] - stored["wave"]).abs().max() < 2e-4
        assert (later["mel_frames"] - stored["mel"]).abs().max() < 4e-3
        for name in ("prosody_frames", "pitch_reliable", "symbol_ids", "frame_counts", "stress_ids"):
            assert torch.equal(later[name], first[name])

    warm = SpeechDataset(annotations / "test.jsonl", corpus.config)
    warm.warm_up([0, 1, 2, 3, 1])
    assert torch.equal(warm[1]["mel_frames"], second["mel_frames"])     # training sees only the round trip
    assert torch.equal(warm[-1]["waveform"], warm[3]["waveform"])
    wider = SpeechDataset(annotations / "test.jsonl", corpus.config)
    wider.warm_up(range(len(wider)), threads=2)                         # the number of readers is the caller's
    assert all(torch.equal(wider[index]["waveform"], warm[index]["waveform"]) for index in (1, 3))


def test_vowel_voicing(corpus, features, annotations, tmp_path):
    rows = read_records(annotations / "train.jsonl")
    root = tmp_path / "root"
    shutil.copytree(features, root)
    for row in rows[:3]:        # recordings in which the tracker heard no voice at all
        stored = torch.load(root / row["path"], weights_only=True)
        stored["prosody"][:, :2] = 0.0
        torch.save(stored, root / row["path"])
    styles = tmp_path / "styles.json"
    styles.write_text(json.dumps({rows[0]["id"]: "whispers", rows[1]["id"]: "happy", "elsewhere": "happy"}))
    recorded = SpeechDataset(annotations / "train.jsonl", corpus.config, feature_root=root, keep_in_memory=False)
    forced = SpeechDataset(annotations / "train.jsonl", styled(corpus.config), feature_root=root,
                           keep_in_memory=False, force_vowel_voicing=True, style_file=styles)
    assert [forced[index]["style_id"] for index in range(3)] == [2, 1, 0]
    assert forced.voiceless_styled(0) and not forced.voiceless_styled(1) and not forced.voiceless_styled(2)
    for index in range(4):
        row, plain, example = rows[index], recorded[index], forced[index]
        vowel = torch.repeat_interleave(torch.tensor([n in VOWEL_IDS for n in row["tokens"]]),
                                        torch.tensor(row["durations"]))
        flag, was = example["prosody_frames"][:, 1], plain["prosody_frames"][:, 1]
        if index == 0:      # a whispered row keeps what was recorded
            assert not flag.any()
        else:
            assert bool((flag[vowel] == 1).all()) and torch.equal(flag[~vowel], was[~vowel])
        if index < 3:
            assert not was.any()
            # The curve and the mask stay those of the recording: nothing was measured on these frames.
            assert not example["prosody_frames"][:, 0].any() and not example["pitch_reliable"].any()
        assert torch.equal(example["prosody_frames"][:, 0], plain["prosody_frames"][:, 0])
        assert torch.equal(example["pitch_reliable"], plain["pitch_reliable"])
        assert torch.equal(example["prosody_frames"][:, 2], plain["prosody_frames"][:, 2])
    no_styles = SpeechDataset(annotations / "train.jsonl", corpus.config, feature_root=root, keep_in_memory=False,
                              force_vowel_voicing=True)
    assert "style_id" not in no_styles[0] and not no_styles.voiceless_styled(0)
    assert no_styles[0]["prosody_frames"][:, 1].sum() > 0       # without a style file no row is exempt


def test_side_files(corpus, annotations, tmp_path):
    rows = read_records(annotations / "train.jsonl")
    ids = [row["id"] for row in rows]
    manifest, config = annotations / "train.jsonl", styled(corpus.config)

    def write(name, value):
        (tmp_path / name).write_text(json.dumps(value))
        return tmp_path / name

    styles = write("styles.json", {ids[0]: "whispers", ids[3]: "happy", "another-split-row": "happy"})
    strengths = write("strengths.json", {ids[3]: 2, ids[1]: 0.5, "another-split-row": 99})
    first_word = [position for position, n in enumerate(rows[2]["tokens"]) if n in SOUNDING_IDS][:3]
    focus = write("focus.json", {ids[2]: [[first_word[0], first_word[0] + 2]], ids[5]: [], "another-split-row": [[0, 1]]})
    dataset = SpeechDataset(manifest, config, style_file=styles, strength_file=strengths, focus_file=focus)
    for _ in range(2):      # attached after the cache, on every read
        examples = [dataset[index] for index in range(len(dataset))]
        assert [example["style_id"] for example in examples] == [2, 0, 0, 1, 0, 0, 0, 0]
        assert [example["strength_of_style"] for example in examples] == [1.0, 0.5, 1.0, 2.0, 1.0, 1.0, 1.0, 1.0]
        assert all(type(example["strength_of_style"]) is float for example in examples)
        marks = examples[2]["focus_marks"]
        assert marks.dtype == torch.int64 and marks.shape == examples[2]["symbol_ids"].shape
        assert marks.nonzero().flatten().tolist() == [first_word[0], first_word[0] + 1]
        assert not examples[5]["focus_marks"].any() and not examples[0]["focus_marks"].any()
        assert list(examples[0])[-3:] == ["style_id", "strength_of_style", "focus_marks"]
    only_styles = SpeechDataset(manifest, config, style_file=styles)[0]
    assert "style_id" in only_styles and "strength_of_style" not in only_styles and "focus_marks" not in only_styles

    def refused(match, **files):
        with pytest.raises(ValueError, match=match):
            SpeechDataset(manifest, config, **files)

    # A style the configuration does not know is refused even on a row of another manifest.
    refused("unknown styles: gloomy, loud", style_file=write("bad.json", {"elsewhere": "loud", ids[0]: "gloomy"}))
    with pytest.raises(ValueError, match="unknown styles: happy, whispers"):
        SpeechDataset(manifest, corpus.config, style_file=styles)
    refused("needs a style file", strength_file=strengths)
    for bad in (0, -1, 4.01):
        refused("strength of row", style_file=styles, strength_file=write("bad.json", {ids[1]: bad}))
    SpeechDataset(manifest, config, style_file=styles, strength_file=write("edge.json", {ids[1]: 4, ids[2]: 1e-9}))
    symbols = len(rows[2]["tokens"])
    gap = rows[2]["tokens"].index(3) if 3 in rows[2]["tokens"] else 0
    for pair in ([first_word[0], first_word[0]], [-1, 2], [symbols - 2, symbols + 1], [0, 2], [gap - 1, gap + 1],
                 [3, 2]):
        refused(f"row '{ids[2]}'", focus_file=write("bad.json", {ids[2]: [pair]}))
    refused("JSON object", focus_file=write("bad.json", [1, 2]))


def test_what_a_manifest_must_hold(corpus, annotations, tmp_path):
    config = corpus.config

    def refused(match, change, **options):
        with pytest.raises(ValueError, match=match):
            SpeechDataset(rewritten(annotations, tmp_path, change), options.pop("config", config), **options)

    def edit(position, **members):
        return lambda rows: rows[position].update(members)

    refused("no frame counts", lambda rows: rows[0].pop("durations"))
    refused("another text front end", edit(1, frontend="0" * 64))
    refused("other acoustic settings", edit(0, acoustic="0" * 64))
    refused("other acoustic settings", lambda rows: None,
            config=Config(voice_names=config.voice_names, analysis_mel_bands=64, any_waveform_method=True))
    refused("another annotation", edit(2, annotation="0" * 64))
    refused("differ in length", lambda rows: rows[0]["stress"].append(0))
    refused("do not sum", lambda rows: rows[0].update(frames=rows[0]["frames"] + 1))
    refused("negative", lambda rows: rows[0]["durations"].__setitem__(slice(0, 2), [-1, rows[0]["durations"][1]
                                                                                 + rows[0]["durations"][0] + 1]))
    refused("a sound without a frame", lambda rows: rows[0]["durations"].__setitem__(
        slice(0, 2), [rows[0]["durations"][0] + rows[0]["durations"][1], 0]))
    refused("too many symbols or frames", lambda rows: None,
            config=Config(voice_names=config.voice_names, frame_limit=100, any_waveform_method=True))
    refused("too many symbols or frames", lambda rows: None,
            config=Config(voice_names=config.voice_names, symbol_limit=12, any_waveform_method=True))
    refused("outside the inventory", lambda rows: rows[0]["tokens"].__setitem__(-1, 0))        # the padding id
    refused("outside the inventory", lambda rows: rows[0]["tokens"].__setitem__(-1, 116))
    refused("unknown voice", lambda rows: None,
            config=Config(voice_names=("Anna",), frame_limit=600, any_waveform_method=True))
    refused("not unique", lambda rows: rows[3].update(id=rows[0]["id"]))
    refused("no rows", lambda rows: [])
    refused("lacks a member", lambda rows: rows[0].pop("tokens"))

    # What the loader does not look at may be anything: other tools rewrite these members.
    def rewrite(rows):
        for row in rows:
            row.update(frontend=EARLIER_FRONTEND, text="інший текст", symbols="?", split="other", qc=None,
                       provenance=[], unknown=["x"])
            del row["text_hash"]
    manifest = rewritten(annotations, tmp_path, rewrite)
    status = read_record(manifest.parent / "annotations.json")
    write_record(manifest.parent / "annotations.json", {name: status[name] for name in
                                                        ("fingerprint", "complete", "acoustic_root")})
    assert len(SpeechDataset(manifest, config)) == 8

    write_record(manifest.parent / "annotations.json", {**status, "complete": False})
    with pytest.raises(ValueError, match="not complete"):
        SpeechDataset(manifest, config)
    (manifest.parent / "annotations.json").unlink()
    with pytest.raises(ValueError, match="not an annotation manifest"):
        SpeechDataset(manifest, config)


def test_what_a_feature_file_must_hold(corpus, features, annotations, tmp_path):
    root = tmp_path / "root"
    shutil.copytree(features, root)
    dataset = SpeechDataset(annotations / "validation.jsonl", corpus.config, feature_root=root, keep_in_memory=False)
    path = root / dataset.rows[0]["path"]
    stored = torch.load(path, weights_only=True)
    assert torch.equal(dataset[0]["waveform"], stored["wave"])          # the override of the recorded root

    def refused(match, **changes):
        torch.save({**stored, **changes}, path)
        with pytest.raises(ValueError, match=match):
            dataset[0]
        torch.save(stored, path)

    refused("mel must be", mel=stored["mel"][:-1])
    refused("mel must be", mel=stored["mel"][:, :40])
    refused("prosody must be", prosody=stored["prosody"][:, :2])
    refused("wave must be", wave=stored["wave"][:-256])
    refused("wave must be", wave=torch.where(torch.arange(len(stored["wave"])) == 5, torch.nan, stored["wave"]))
    refused("mel must be", mel=torch.full_like(stored["mel"], float("inf")))
    torch.save({key: stored[key] for key in ("wave", "mel", "prosody")} | {"tokens": [1, 2]}, path)
    assert torch.equal(dataset[0]["mel_frames"], stored["mel"])         # no speaker needed, old keys ignored
    torch.save({key: stored[key] for key in ("wave", "mel")}, path)
    with pytest.raises(ValueError, match="prosody must be"):
        dataset[0]

    # A path must not lead out of the feature root, directly or through a link.
    outside = tmp_path / "outside.pt"
    torch.save(stored, outside)
    (root / "validation" / "link.pt").symlink_to(outside)
    for escape in ("../outside.pt", "validation/link.pt", str(outside)):
        manifest = rewritten(annotations, tmp_path, lambda rows: rows[0].update(path=escape), split="validation")
        escaped = SpeechDataset(manifest, corpus.config, feature_root=root)
        with pytest.raises(ValueError, match="outside"):
            escaped[0]
        assert escaped[1]["voice_id"] == 1


# --- batches -------------------------------------------------------------------------------------------

def test_assemble(corpus, annotations, tmp_path):
    dataset = SpeechDataset(annotations / "train.jsonl", corpus.config, keep_in_memory=False)
    examples = [dataset[index] for index in (5, 0, 3)]       # the order given is kept: no sorting by length
    batch = assemble(examples)
    assert list(batch) == ["symbol_ids", "stress_ids", "frame_counts", "mel_frames", "prosody_frames",
                           "pitch_reliable", "waveform", "symbols_per_row", "frames_per_row", "voice_ids"]
    symbols, frames = [len(e["symbol_ids"]) for e in examples], [len(e["mel_frames"]) for e in examples]
    longest, most = max(frames), max(symbols)
    shapes = {"symbol_ids": (3, most), "stress_ids": (3, most), "frame_counts": (3, most),
              "mel_frames": (3, longest, 80), "prosody_frames": (3, longest, 3), "pitch_reliable": (3, longest),
              "waveform": (3, longest * 256), "symbols_per_row": (3,), "frames_per_row": (3,), "voice_ids": (3,)}
    integers = ("symbol_ids", "stress_ids", "frame_counts", "symbols_per_row", "frames_per_row", "voice_ids")
    for name, tensor in batch.items():
        assert tuple(tensor.shape) == shapes[name]
        assert tensor.dtype == (torch.int64 if name in integers else torch.float32)
    assert batch["symbols_per_row"].tolist() == symbols and batch["frames_per_row"].tolist() == frames
    assert batch["voice_ids"].tolist() == [e["voice_id"] for e in examples] == [1, 0, 1]
    for row, example in enumerate(examples):
        n, f = symbols[row], frames[row]
        for name in ("symbol_ids", "stress_ids", "frame_counts"):
            assert torch.equal(batch[name][row, :n], example[name]) and not batch[name][row, n:].any()
        for name in ("mel_frames", "prosody_frames", "pitch_reliable"):
            assert torch.equal(batch[name][row, :f], example[name]) and not batch[name][row, f:].any()
        assert torch.equal(batch["waveform"][row, :f * 256], example["waveform"])
        assert not batch["waveform"][row, f * 256:].any()
    assert torch.equal(batch["frame_counts"].sum(1), batch["frames_per_row"])
    assert assemble(examples[:1])["mel_frames"].shape == (1, frames[0], 80)
    assert assemble(examples, device="cpu")["waveform"].device.type == "cpu"

    ids = dataset.ids
    (tmp_path / "styles.json").write_text(json.dumps({ids[0]: "happy"}))
    (tmp_path / "strengths.json").write_text(json.dumps({ids[0]: 1.5}))
    (tmp_path / "focus.json").write_text(json.dumps({ids[3]: [[1, 3]]}))
    full = SpeechDataset(annotations / "train.jsonl", styled(corpus.config), style_file=tmp_path / "styles.json",
                         strength_file=tmp_path / "strengths.json", focus_file=tmp_path / "focus.json")
    batch = assemble([full[index] for index in (5, 0, 3)])
    assert list(batch)[-3:] == ["voice_ids", "style_ids", "style_strengths"] and "focus_marks" in batch
    assert batch["style_ids"].tolist() == [0, 1, 0] and batch["style_ids"].dtype == torch.int64
    assert batch["style_strengths"].tolist() == [1.0, 1.5, 1.0] and batch["style_strengths"].dtype == torch.float32
    assert batch["focus_marks"].dtype == torch.int64 and batch["focus_marks"].shape == (3, most)
    assert batch["focus_marks"].nonzero().tolist() == [[2, 1], [2, 2]]
    # The first example decides whether the optional fields exist.
    assert "style_ids" not in assemble([dataset[5], full[0]])


def expected_batches(lengths, budget, largest, generator):
    """One refill, written out step by step, independently of the sampler's code."""
    drawn = torch.randint(len(lengths), (256,), generator=generator).tolist()
    drawn = [position for _, _, position in sorted((lengths[p], order, p) for order, p in enumerate(drawn))]
    batches, current = [], []
    for position in drawn:
        if current and (len(current) >= largest or (len(current) + 1) * lengths[position] > budget):
            batches.append(current)
            current = []
        current.append(position)
    batches.append(current)
    return [batches[n] for n in torch.randperm(len(batches), generator=generator).tolist()]


def test_sampler():
    rng = np.random.default_rng(0)
    lengths = rng.integers(40, 900, 300).tolist() + [9500]      # one example longer than the budget
    sampler = LengthGroupedSampler(lengths, frame_budget=9000, largest_batch=32, seed=20261113)
    generator = torch.Generator().manual_seed(20261113)
    seen = []
    for _ in range(3):
        pending = expected_batches(lengths, 9000, 32, generator)
        for expected in reversed(pending):                      # handed out from the end of the pending list
            batch = next(sampler)
            assert batch == expected
            seen.append(batch)
    for batch in seen:
        longest = max(lengths[position] for position in batch)
        assert 1 <= len(batch) <= 32 and (len(batch) * longest <= 9000 or batch == [300])
        assert [lengths[position] for position in batch] == sorted(lengths[position] for position in batch)
    assert sum(map(len, seen)) == 3 * 256 and all(0 <= position <= 300 for batch in seen for position in batch)

    # The same seed gives the same batches; another seed, other batches.
    def take(sampler, count):
        return [next(sampler) for _ in range(count)]

    first = take(LengthGroupedSampler(lengths, seed=7), 100)
    assert take(LengthGroupedSampler(lengths, seed=7), 100) == first
    assert take(LengthGroupedSampler(lengths, seed=8), 100) != first
    small = take(LengthGroupedSampler(lengths[:-1], frame_budget=2000, largest_batch=3, seed=7), 200)
    assert max(map(len, small)) == 3
    assert all(len(batch) * max(lengths[p] for p in batch) <= 2000 for batch in small)

    # Saved in the middle of a refill and restored into a fresh sampler, the sequence continues exactly.
    sampler = LengthGroupedSampler(lengths, seed=7)
    take(sampler, 5)
    state = json.loads(json.dumps(sampler.state()["pending"])), sampler.state()["generator"].clone()
    following = take(sampler, 120)
    restored = LengthGroupedSampler(lengths, seed=999)
    restored.restore({"pending": state[0], "generator": state[1]})
    assert take(restored, 120) == following
    assert sampler.state()["generator"].dtype == torch.uint8
    assert iter(sampler) is sampler


def test_round_robin():
    voices = ["B"] * 5 + ["A"] * 3
    assert round_robin(voices, 5) == [5, 0, 6, 1, 7]
    assert round_robin(voices, 1) == [5, 0]                     # raised to the number of voices
    assert round_robin(voices, 99) == [5, 0, 6, 1, 7, 2, 3, 4]
    assert round_robin(voices, 6) == [5, 0, 6, 1, 7, 2]
    assert round_robin(["x", "a", "ї", "x", "a"], 4) == [1, 0, 2, 4]    # voices in code-point order
    assert round_robin(["only"] * 3, 0) == [0]


def test_pool(corpus, annotations):
    ids = ["laughw_1", "plain", "laughw_2", "la", "other_laughw_"]
    assert oversampled([0, 1, 2, 3, 4], ids, {"laughw_": 6}) == [0, 1, 2, 3, 4] + [0] * 5 + [2] * 5
    # Every matching prefix adds its copies, in the order of the object; 1 or less adds nothing.
    assert oversampled([2, 0, 1], ids, {"la": 2, "laughw_": 3.9, "plain": 1, "p": 0.5, "other": -3}) \
        == [2, 0, 1, 2, 2, 2, 0, 0, 0]
    assert oversampled([4, 4], ids, {"other": 2}) == [4, 4, 4, 4]

    dataset = SpeechDataset(annotations / "train.jsonl", corpus.config)
    assert training_pool(dataset) == list(range(8))
    assert training_pool(dataset, balanced_rows=3) == [0, 1, 2]    # Anna, Borys, Anna
    assert training_pool(dataset, balanced_rows=3, oversample={"train-Anna": 2, "train-Borys-0": 3}) \
        == [0, 1, 2, 0, 1, 1, 2]


def test_hand_over(corpus, annotations, tmp_path):
    parser = argparse.ArgumentParser()
    add_data_flags(parser)
    args = parser.parse_args(["--train", str(annotations / "train.jsonl"), "--validation",
                              str(annotations / "validation.jsonl"), "--oversample", '{"train-Borys": 2}',
                              "--frames-per-batch", "300", "--batch-rows-limit", "3", "--validation-rows", "3"])
    assert (args.seed, args.balanced_rows, args.keep_recorded_voicing, args.lazy_read) == (20261113, None, False, False)
    assert parser.parse_args(["--train", "a", "--validation", "b"]).frames_per_batch == 9000
    assert {action.dest for action in parser._actions} >= {
        "train", "validation", "config", "styles", "focus", "strengths", "balanced_rows", "oversample",
        "frames_per_batch", "batch_rows_limit", "validation_rows", "seed", "keep_recorded_voicing", "lazy_read"}
    data = open_training_data(corpus.config, args.train, args.validation, oversample=args.oversample,
                              frames_per_batch=args.frames_per_batch, batch_rows_limit=args.batch_rows_limit,
                              validation_rows=args.validation_rows, seed=args.seed)
    assert data.pool == list(range(8)) + [1, 3, 5, 7] and data.validation_subset == [0, 1, 2]
    assert data.train.force_vowel_voicing and data.validation.force_vowel_voicing
    assert len(data.train._kept) == 8 and sorted(data.validation._kept) == [0, 1, 2]       # warmed up
    reference = LengthGroupedSampler([data.train.frames[index] for index in data.pool], 300, 3, 20261113)
    for _ in range(20):
        positions = next(reference)
        batch = data.next_batch()
        assert batch["frames_per_row"].tolist() == [data.train.frames[data.pool[p]] for p in positions]
        assert len(positions) * max(batch["frames_per_row"]) <= 300
    groups = list(data.validation_batches())
    assert [len(group["voice_ids"]) for group in groups] == [3]
    assert groups[0]["frames_per_row"].tolist() == sorted(data.validation.frames[:3])
    assert data.record == {
        "train": file_hash(annotations / "train.jsonl"), "validation": file_hash(annotations / "validation.jsonl"),
        "side_files": {"styles": None, "strengths": None, "focus": None}, "oversample": {"train-Borys": 2},
        "balanced_rows": None,
        "sampler": {"frames_per_batch": 300, "batch_rows_limit": 3, "seed": 20261113, "draw": 256},
        "force_vowel_voicing": True}

    quiet = open_training_data(corpus.config, args.train, args.validation, keep_recorded_voicing=True, preload=False,
                               balanced_rows=4)
    assert not quiet.train.force_vowel_voicing and not quiet.train._kept and quiet.pool == [0, 1, 2, 3]

    def refused(match, config=corpus.config, train=args.train, validation=args.validation, **options):
        with pytest.raises(ValueError, match=match):
            open_training_data(config, train, validation, preload=False, **options)

    side = tmp_path / "side.json"
    side.write_text("{}")
    refused("needs --styles", config=styled(corpus.config))
    refused("needs --styles", styles=side)
    refused("needs --focus", config=styled(corpus.config, has_focus_word=True), styles=side)
    refused("needs --focus", focus=side)
    refused("--strengths needs --styles", strengths=side)
    refused("also occur in the training manifest", validation=args.train)
    leaking = rewritten(annotations, tmp_path, lambda rows: rows[0].update(
        text_hash=read_records(annotations / "train.jsonl")[0]["text_hash"]), split="validation")
    refused("1 validation rows also occur", train=leaking.parent / "train.jsonl", validation=leaking)
    other = rewritten(annotations, tmp_path, lambda rows: [row.update(annotation="1" * 64) for row in rows] and None,
                      split="validation")
    status = read_record(other.parent / "annotations.json")
    write_record(other.parent / "annotations.json", {**status, "fingerprint": "1" * 64})
    refused("different annotations", validation=other)
    with_styles = open_training_data(styled(corpus.config, has_focus_word=True), args.train, args.validation,
                                     styles=side, focus=side, strengths=side, preload=False)
    assert with_styles.record["side_files"] == dict.fromkeys(["styles", "strengths", "focus"], file_hash(side))
    assert {"style_ids", "style_strengths", "focus_marks"} <= set(with_styles.next_batch())
