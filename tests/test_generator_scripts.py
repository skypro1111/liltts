"""The scripts under scripts/, each run end to end as its command line on small synthetic material:
the recordings of the data tests, a randomly initialised acoustic model and small mel and wave stages."""

import contextlib
import importlib.util
import io
import json
import os
import re
import runpy
import shutil
import signal
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile
import torch

import datakit
from trainkit import ON_RECORDINGS, lively, write_side_files
from liltts import cli
from liltts.batching import assemble
from liltts.checkpoint import VOICE_TABLES, load_checkpoint, read_container, write_container
from liltts.config import Config
from liltts.dataset import SpeechDataset
from liltts.network import MelStage, Network, WaveStage, conditioning, frame_layout
from liltts.objective import ModelSide

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
STAND_INS = Path(__file__).parent / "standins"
REAL_VOCOS = importlib.util.find_spec("vocos") is not None
if not REAL_VOCOS:
    sys.path.append(str(STAND_INS))     # the scripts meet the stand-in of tests/standins/vocos
sys.path.insert(0, str(SCRIPTS))        # what `python scripts/<name>.py` puts first

import frozen_states  # noqa: E402
import generator_parts  # noqa: E402

VOICES = ["Vira", "Anna", "Borys"]      # the acoustic model has a voice without recordings; it leaves later
KEPT = ["Borys", "Anna"]
HEAD, KIND = "12x2", "16x1"


def run_script(name, *arguments):
    """Run a script as its command line would, from the repository root -> (printed lines, exit status)."""
    argv, folder = sys.argv, os.getcwd()
    handlers = {number: signal.getsignal(number) for number in (signal.SIGINT, signal.SIGTERM)}
    stress = os.environ.get("LILTTS_AUTO_STRESS")
    sys.argv = [str(SCRIPTS / name), *map(str, arguments)]
    os.chdir(ROOT)
    os.environ["LILTTS_AUTO_STRESS"] = "0"      # the test sentence is spoken without the stress dictionary
    printed, status = io.StringIO(), 0
    try:
        with contextlib.redirect_stdout(printed):
            runpy.run_path(sys.argv[0], run_name="__main__")
    except SystemExit as stop:
        status = 0 if stop.code is None else stop.code
    finally:
        sys.argv = argv
        os.chdir(folder)
        for number, handler in handlers.items():
            signal.signal(number, handler)
        if stress is None:
            del os.environ["LILTTS_AUTO_STRESS"]
        else:
            os.environ["LILTTS_AUTO_STRESS"] = stress
    return printed.getvalue().splitlines(), status


def records(lines):
    return [json.loads(line) for line in lines if line.startswith("{")]


def stored(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def same_tensors(first, second):
    return list(first) == list(second) and all(torch.equal(first[name], second[name]) for name in first)


# --- the material ------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def site(corpus, annotations, tmp_path_factory):
    """A data folder as the scripts expect it and the inference container of an acoustic model."""
    folder = tmp_path_factory.mktemp("generator")
    values = {**corpus.config.to_dict(), **ON_RECORDINGS, "voice_names": VOICES}
    config = Config(**values)
    data = folder / "data"
    lines, status = run_script("select_voice.py", annotations, data, "--voices", "Anna", "Borys")
    assert status == 0 and [line.split(":")[0] for line in lines] == ["train", "validation", "test"]
    side = write_side_files(data, annotations, config)
    torch.manual_seed(5)
    acoustic = folder / "acoustic" / "inference.pt"
    acoustic.parent.mkdir()
    write_container(acoustic, lively(ModelSide(config), 5).model, step=7, annotation="synthetic")
    return SimpleNamespace(folder=folder, data=data, side=side, config=config, acoustic=acoustic,
                           annotations=annotations)


@pytest.fixture(scope="module")
def kept(site):
    """The model after the voice without recordings left it (scripts/keep_voices.py)."""
    path = site.folder / "model" / "inference.pt"
    lines, status = run_script("keep_voices.py", site.acoustic, path, "--voices", *KEPT)
    assert status == 0
    return SimpleNamespace(path=path, lines=lines)


@pytest.fixture(scope="module")
def packed(site, tmp_path_factory):
    """A corpus of clips listed in one text file, packed by scripts/vocoder_pack.py."""
    root, output = tmp_path_factory.mktemp("clips"), site.folder / "packed"
    listed, generator = [], np.random.default_rng(0)
    for voice in ("Anna", "Borys"):
        (root / voice).mkdir()
        for number, text in enumerate(datakit.TEXTS["train"] + datakit.TEXTS["validation"]):
            name = f"{voice}/clip_{number:04d}.wav"
            soundfile.write(str(root / name), datakit.render(text, voice, seed=number), datakit.RATE)
            listed.append(f"{name}|{text}")
    (root / "Mark").mkdir()         # a voice the vocoder trainer writes listening clips for, with one long held-out clip
    time = np.arange(int(6.5 * datakit.RATE)) / datakit.RATE
    long_clip = 0.2 * np.sin(2 * np.pi * 140.0 * time) + 0.01 * generator.standard_normal(len(time))
    soundfile.write(str(root / "Mark" / "take_0007.wav"), long_clip.astype(np.float32), datakit.RATE)
    soundfile.write(str(root / "Mark" / "take_0008.wav"), long_clip[:30000].astype(np.float32), 16000)   # another rate
    listed += ["Mark/take_0007.wav|long", "Mark/take_0008.wav|other rate", "Mark/take_0009.wav|missing"]
    (root / "list.txt").write_text("".join(line + "\n" for line in listed), encoding="utf-8")
    held = root / "held.jsonl"
    held.write_text("".join(json.dumps({"id": name}) + "\n" for name in ("Mark_r2_0007", "Anna_r2_0004", "Borys_r2_0005")))
    lines, status = run_script("vocoder_pack.py", root, output, "--source", "list.txt", "--held", held)
    assert status == 0
    return SimpleNamespace(root=root, folder=output, lines=lines, clips=len(listed) - 2)


VOCODER_FLAGS = ["--kind", KIND, "--steps", "3", "--batch", "2", "--checkpoint-every", "2", "--evaluate-every", "2",
                 "--milestone-every", "2", "--device", "cpu"]


@pytest.fixture(scope="module")
def vocoder_run(site, packed):
    """Three steps of scripts/vocoder_train.py."""
    output = site.folder / "vocoder"
    lines, status = run_script("vocoder_train.py", packed.folder, output, *VOCODER_FLAGS)
    assert status == 0
    return SimpleNamespace(folder=output, lines=lines, vocoder=output / "vocoder-0000003.pt", critics=output / "last.pt")


def head_flags(site, kept, vocoder_run, output, *more):
    return [kept.path, site.data, output, "--vocoder", vocoder_run.vocoder, "--head", HEAD, "--device", "cpu",
            "--workers", "2", "--strengths", site.side["strengths"], "--seed", "3", *more]


@pytest.fixture(scope="module")
def head_run(site, kept, vocoder_run):
    """Four steps of scripts/train_mel_head.py on the frozen model."""
    output = site.folder / "head"
    lines, status = run_script("train_mel_head.py", *head_flags(site, kept, vocoder_run, output, "--steps", "4"))
    assert status == 0
    return SimpleNamespace(folder=output, lines=lines, head=output / "head.pt")


@pytest.fixture(scope="module")
def generator_run(site, kept, vocoder_run, head_run):
    """Three steps of scripts/finetune_generator.py, as scripts/build_generator.sh calls it."""
    output = site.folder / "joint"
    lines, status = run_script(
        "finetune_generator.py", kept.path, site.data, output, "--head", head_run.head, "--head-width", "12",
        "--head-layers", "2", "--vocoder", KIND, "--vocoder-init", vocoder_run.vocoder, "--critics", vocoder_run.critics,
        "--mrd", "0.1", "--ssim", "1", "--gvar", "0.5", "--lr", "1e-4", "--steps", "3", "--checkpoint-every", "2",
        "--device", "cpu", "--voice", "Anna", "--tags", "", "happy", "--strengths", site.side["strengths"],
        "--seed", "1", "--cache-states")
    assert status == 0
    return SimpleNamespace(folder=output, lines=lines)


@pytest.fixture(scope="module")
def attached(site, kept, generator_run):
    """The whole model: scripts/attach_generator.py."""
    path = site.folder / "neural" / "inference.pt"
    lines, status = run_script("attach_generator.py", "--model", kept.path, "--head", generator_run.folder / "head.pt",
                               "--vocoder", generator_run.folder / "vocoder.pt", "--output", path)
    assert status == 0
    return SimpleNamespace(path=path, lines=lines)


def held_out(site, model, split="validation"):
    return SpeechDataset(site.data / "annotations" / f"{split}.jsonl", model.config, keep_in_memory=False,
                         force_vowel_voicing=True, style_file=site.side["styles"], focus_file=site.side["focus"],
                         strength_file=site.side["strengths"])


# --- voices --------------------------------------------------------------------------------------------------------

def test_select_voice(site, tmp_path, capsys):
    source = site.annotations
    for part in ("train", "validation", "test"):        # the folder of the fixture holds both voices: every row
        assert (site.data / "annotations" / f"{part}.jsonl").read_text() == (source / f"{part}.jsonl").read_text()
    metadata = json.loads((site.data / "annotations" / "annotations.json").read_text())
    assert metadata == {**json.loads((source / "annotations.json").read_text()),
                        "acoustic_root": str(Path(metadata["acoustic_root"]).resolve())}

    # One voice, taken from a data folder that has the annotations as a sub-folder.
    lines, status = run_script("select_voice.py", site.data, tmp_path / "anna", "--voices", "Anna")
    assert status == 0 and re.fullmatch(r"train: 4 rows, \d\.\d\d h", lines[0]) and len(lines) == 3
    rows = [json.loads(line) for line in (tmp_path / "anna" / "annotations" / "train.jsonl").read_text().splitlines()]
    assert len(rows) == 4 and {row["speaker"] for row in rows} == {"Anna"}
    data = SpeechDataset(tmp_path / "anna" / "annotations" / "validation.jsonl", site.config)   # the features are found
    assert len(data) == 2 and data[0]["waveform"].shape[0] == data.frames[0] * 256
    lines, status = run_script("select_voice.py", site.data, tmp_path / "nobody", "--voices", "Vira")
    assert status == "no rows of ['Vira'] in train"


def test_keep_voices(site, kept, tmp_path):
    full, small = read_container(site.acoustic), read_container(kept.path)
    assert small["config"] == {**full["config"], "voice_names": KEPT}
    rows = [VOICES.index(name) for name in KEPT]
    for name, tensor in full["model"].items():
        assert torch.equal(small["model"][name], tensor[rows] if name in VOICE_TABLES else tensor)
    assert {key: small[key] for key in small if key not in ("config", "model")} \
        == {key: full[key] for key in full if key not in ("config", "model")}
    count = sum(tensor.numel() for tensor in small["model"].values())
    assert kept.lines == [f"{site.acoustic} (3 voices: {VOICES}) -> {kept.path} ({KEPT}); {count:,} parameters"]

    # The package's own command writes the same file.
    assert cli.main(["subset-voices", str(site.acoustic), str(tmp_path / "subset.pt"), "--voices", *KEPT]) == 0
    other = read_container(tmp_path / "subset.pt")
    assert other["config"] == small["config"] and same_tensors(other["model"], small["model"])

    for voices in (["Anna", "Anna"], ["Anna", "Olha"]):
        lines, status = run_script("keep_voices.py", site.acoustic, tmp_path / "no.pt", "--voices", *voices)
        assert status == f"--voices must be distinct voices of {VOICES}" and not (tmp_path / "no.pt").exists()


def test_states_of_the_kept_voices_are_unchanged(site, kept, tmp_path):
    lines, status = run_script("two_voices/same_states.py", site.acoustic, kept.path, site.data, "--device", "cpu")
    assert status == 0
    assert lines == ["held-out lines compared: 4 (voices ['validation-Anna-0', 'validation-Anna-1', "
                     "'validation-Borys-0', 'validation-Borys-1']); with different states: 0"]
    # The same by hand, on every held-out row: equal to the bit, with other voice numbers.
    from train_mel_head import states
    full, small = load_checkpoint(site.acoustic), load_checkpoint(kept.path)
    for index in range(4):
        before, after = assemble([held_out(site, full)[index]]), assemble([held_out(site, small)[index]])
        assert int(before["voice_ids"]) == VOICES.index(KEPT[int(after["voice_ids"])])
        with torch.no_grad():
            assert torch.equal(states(full, before)[0], states(small, after)[0])

    # A model that differs anywhere else is found out; --rows takes every n-th line.
    changed = read_container(kept.path)
    changed["model"]["acoustic_stage.condition_projection.bias"] += 1e-3
    torch.save(changed, tmp_path / "changed.pt")
    lines, status = run_script("two_voices/same_states.py", site.acoustic, tmp_path / "changed.pt", site.data,
                               "--device", "cpu", "--rows", "2")
    assert status == 1 and lines[0].startswith("held-out lines compared: 2 ") and lines[0].endswith("states: 2")


# --- frozen states ---------------------------------------------------------------------------------------------------

def test_frozen_states_against_a_direct_computation(site, kept):
    from train_mel_head import states
    model = load_checkpoint(kept.path)
    data = SpeechDataset(site.data / "annotations" / "train.jsonl", model.config, force_vowel_voicing=True,
                         style_file=site.side["styles"], focus_file=site.side["focus"],
                         strength_file=site.side["strengths"])

    def direct(example):
        """The stages one by one for a single recording: its own frame counts, focus marks, style and strength;
        the acoustic stage on the model's own prediction, clamped and thresholded as at synthesis."""
        ids, voice = example["symbol_ids"][None], torch.tensor([example["voice_id"]])
        style, strength = torch.tensor([example["style_id"]]), example["strength_of_style"]
        h = model.text_stage(ids, example["stress_ids"][None], voice, style, strength)
        h = model.focus_stage(h, example["focus_marks"][None])
        counts = example["frame_counts"][None]
        ends, source, _ = frame_layout(counts)
        e = model.frame_stage(h, counts, ends, source, voice, style, strength)
        g, prosody = model.prosody_stage(e)
        return model.acoustic_stage(g, conditioning(prosody, 0.0)[0])[0]

    with torch.no_grad():
        kept_states = frozen_states.cache_states(states, model, data, assemble, "cpu", frames=200, most=3)
        assert len(kept_states) == len(data) == 8
        for index, tensor in enumerate(kept_states):
            assert tensor.shape == (data.frames[index], model.config.model_width) and tensor.dtype == torch.float32
            assert torch.allclose(tensor, direct(data[index]), atol=2e-5)
        # The recorded prosody plays no part, and the model is left in evaluation mode.
        example = data[0]
        other = {**example, "prosody_frames": example["prosody_frames"] + 1.0}
        assert torch.equal(states(model, assemble([example]))[0], states(model, assemble([other]))[0])
        assert not model.training

        indices = [5, 0, 3]
        batch = assemble([data[i] for i in indices])
        acoustic, mask = states(model, batch)
        assert torch.equal(mask, frozen_states.frame_mask(batch)) and mask.dtype == torch.bool
        assert mask.sum(1).tolist() == [data.frames[i] for i in indices]
        cached = frozen_states.batch_states(kept_states, indices, mask)
        assert cached.shape == acoustic.shape and torch.allclose(cached * mask[..., None], acoustic, atol=2e-5)
        assert not (cached * ~mask[..., None]).any()
        report = frozen_states.compare(states, model, kept_states, data, assemble, [indices, [1, 2]], "cpu")
        assert list(report) == ["largest_difference", "largest_value_beyond_the_end", "largest_state"]
        assert report["largest_difference"] < 2e-5 and report["largest_value_beyond_the_end"] == 0.0
        assert report["largest_state"] == pytest.approx(float(acoustic.abs().max()), rel=0.5)


# --- vocoder ---------------------------------------------------------------------------------------------------------

def test_vocoder_pack(packed):
    index, about = np.load(packed.folder / "index.npz"), json.loads((packed.folder / "index.json").read_text())
    assert list(index) == ["offset", "length", "voice", "peak", "held"]
    assert about["voices"] == ["Anna", "Borys", "Mark"] and about["rate"] == 24000
    assert [problem for _, problem in about["skipped"]][0] == "rate 16000, samples 30000" and len(about["skipped"]) == 2
    assert len(index["offset"]) == packed.clips == 13 and index["held"].sum() == 3
    audio = np.fromfile(packed.folder / "audio.int16", dtype=np.int16)
    assert len(audio) == about["samples"] == index["length"].sum()
    assert index["offset"].tolist() == [0] + index["length"].cumsum().tolist()[:-1]
    first, _ = soundfile.read(str(packed.root / "Anna" / "clip_0000.wav"), dtype="int16")
    assert np.array_equal(audio[:index["length"][0]], first)
    assert index["peak"][0] == pytest.approx(np.abs(first.astype(np.int32)).max() / 32768)
    assert index["voice"].tolist() == [0] * 6 + [1] * 6 + [2] and index["held"].tolist()[4] and index["held"][-1]
    summary = json.loads(packed.lines[-2])
    assert packed.lines[-1] == "done" and summary["clips"] == 13 and summary["held"] == 3 and summary["skipped"] == 2

    # --every keeps the held-out clips whatever their number.
    lines, status = run_script("vocoder_pack.py", packed.root, packed.folder.parent / "thinned", "--source", "list.txt",
                               "--held", packed.root / "held.jsonl", "--every", "5")
    assert status == 0 and json.loads(lines[-2])["clips"] == 6 and json.loads(lines[-2])["held"] == 3


def test_vocoder_training(site, packed, vocoder_run):
    run, lines = vocoder_run.folder, records(vocoder_run.lines)
    recipe = {"kind": KIND, "steps": 3, "batch": 2, "lr": 5e-4, "mrd": 0.1, "mel": 45.0, "seed": 7}
    assert list(lines[0]) == ["vocoder_parameters", "critic_parameters", "recipe", "train_clips", "train_hours",
                              "held_clips"]
    stage = generator_parts.new_vocoder(KIND)
    assert lines[0]["vocoder_parameters"] == sum(p.numel() for p in stage.parameters())
    assert lines[0]["recipe"] == recipe and lines[0]["train_clips"] == 10 and lines[0]["held_clips"] == 3
    assert lines[1]["step"] == 0 and set(lines[1]["held_out_mel"]) == {"all", "Anna", "Borys", "Mark"}
    assert [line["step"] for line in lines[2:]] == [2, 3] and vocoder_run.lines[-1] == "done"
    logged = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert [list(line) for line in logged] == [["step", "held_out_mel", "critic", "adversarial", "matching", "mel"]] * 2
    assert all(np.isfinite(line[key]) for line in logged for key in ("critic", "adversarial", "matching", "mel"))

    # last.pt continues the run, prev.pt is the save before it; milestones hold the wave stage alone.
    last, previous = stored(run / "last.pt"), stored(run / "prev.pt")
    assert list(last) == ["vocoder", "periods", "resolutions", "optimizer", "critic_optimizer", "step", "restarts",
                          "recipe", "vocoder_kind"]
    assert (last["step"], previous["step"], last["restarts"], last["recipe"], last["vocoder_kind"]) \
        == (3, 2, 0, recipe, KIND)
    assert list(last["vocoder"]) == list(stage.state_dict()) and "window" not in last["vocoder"]
    milestone = stored(vocoder_run.vocoder)
    assert list(milestone) == ["vocoder", "step", "vocoder_kind"] and milestone["step"] == 3
    assert same_tensors(milestone["vocoder"], last["vocoder"])
    assert not same_tensors(stored(run / "vocoder-0000002.pt")["vocoder"], last["vocoder"])      # it learns
    assert len(last["optimizer"]["state"]) == len(list(stage.parameters()))
    for folder in ("clips-0000002", "clips-0000003"):
        wave, rate = soundfile.read(str(run / folder / "Mark_vocoder.wav"))
        assert rate == 24000 and len(wave) == 156000 // 256 * 256 and np.abs(wave).max() <= 1.0
    recording, _ = soundfile.read(str(run / "Mark_recording.wav"))
    assert len(recording) == 156000 and not list(run.glob("Anna_*"))

    # The same command again continues from last.pt (here: nothing is left to do); another recipe is refused.
    lines, status = run_script("vocoder_train.py", packed.folder, run, *VOCODER_FLAGS)
    assert status == 0 and lines == ['{"resumed_from": "last.pt", "step": 3, "restarts": 1}', "done"]
    lines, status = run_script("vocoder_train.py", packed.folder, run, *VOCODER_FLAGS, "--lr", "1e-4")
    assert isinstance(status, str) and status.startswith("last.pt was trained with") and "refusing to mix" in status
    # An unreadable last.pt: the run goes on from prev.pt; milestones without either are not built upon.
    broken = site.folder / "vocoder-broken"
    shutil.copytree(run, broken)
    (broken / "last.pt").write_bytes(b"cut short")
    lines, status = run_script("vocoder_train.py", packed.folder, broken, *VOCODER_FLAGS)
    assert status == 0 and list(json.loads(lines[0])) == ["unreadable", "error"]
    assert json.loads(lines[1]) == {"resumed_from": "prev.pt", "step": 2, "restarts": 1} and lines[-1] == "done"
    assert stored(broken / "last.pt")["step"] == 3 and stored(broken / "last.pt")["restarts"] == 1
    (broken / "last.pt").unlink(), (broken / "prev.pt").unlink()
    lines, status = run_script("vocoder_train.py", packed.folder, broken, *VOCODER_FLAGS)
    assert isinstance(status, str) and status.startswith("milestones exist")


def test_a_fresh_vocoder_and_the_names_of_a_vocos_model():
    torch.manual_seed(0)
    stage = generator_parts.new_vocoder("32x3")
    assert isinstance(stage, WaveStage) and len(stage.layers) == 3 and stage.fft_size == 1024 and stage.shift == 256
    assert stage.input_conv.weight.shape == (32, 100, 7) and stage.bin_projection.weight.shape == (1026, 32)
    for layer in stage.layers:
        assert torch.equal(layer.branch_gain, torch.full((32,), 1 / 3))
    drawn = [stage.input_conv] + [m for layer in stage.layers for m in (layer.time_conv, layer.feed_in, layer.feed_out)]
    assert all(not module.bias.any() for module in drawn)
    assert all(float(module.weight.detach().std()) == pytest.approx(0.02, rel=0.1) for module in drawn[:1] + drawn[2:])
    assert stage.bin_projection.bias.any()
    assert generator_parts.vocoder_sizes(stage.state_dict()) == {
        "mel_band_count": 100, "wave_fft_size": 1024, "wave_stage_width": 32, "wave_stage_blocks": 3}

    # A model of the layout of the vocos package, tensor for tensor under the names of the wave stage: same audio.
    layout = runpy.run_path(str(STAND_INS / "vocos" / "pretrained.py"))["Vocos"]
    source = layout(dim=20, num_layers=3)
    with torch.no_grad():
        for tensor in source.parameters():
            tensor.add_(0.05 * torch.randn(tensor.shape))
    named = {f"{part}.{name}": tensor for part in ("backbone", "head")
             for name, tensor in getattr(source, part).state_dict().items()}
    assert "head.istft.window" in named and "backbone.convnext.2.gamma" in named
    renamed = generator_parts.from_vocos(named)
    stage = generator_parts.stored_vocoder(renamed)
    assert list(renamed) == list(stage.state_dict()) and len(renamed) == len(named) - 1
    assert [tuple(t.shape) for t in renamed.values()] == [tuple(t.shape) for n, t in named.items() if "window" not in n]
    mel = torch.randn(2, 9, 100)
    with torch.no_grad():
        assert torch.allclose(stage.waveforms(mel), source.decode(mel.transpose(1, 2)), atol=1e-5)


# --- mel stage -------------------------------------------------------------------------------------------------------

def test_mel_head_training(site, kept, vocoder_run, head_run):
    lines = records(head_run.lines)
    head = stored(head_run.head)
    model = load_checkpoint(kept.path)
    fresh = generator_parts.new_head(model.config, 12, 2)
    assert isinstance(fresh, MelStage) and list(head) == list(fresh.state_dict())
    assert generator_parts.head_sizes(head) == {"mel_stage_width": 12, "mel_stage_blocks": 2, "mel_band_count": 100}
    assert head["input_projection.weight"].shape == (12, model.config.model_width + 3)
    assert list(lines[0]) == ["step", "head_parameters", "held_out"] and lines[0]["step"] == 0
    assert lines[0]["head_parameters"] == sum(tensor.numel() for tensor in head.values())
    # Held-out by tag: the rows of validation and test with their style, the others as "neutral".
    groups = {"all", "happy", "whispers", "neutral"}
    assert set(lines[0]["held_out"]) == {f"{group}/{name}" for group in groups for name in ("head", "vocoder")}
    assert lines[1]["step"] == 4 and set(lines[1]["held_out"]) == {f"{group}/head" for group in groups}
    assert head_run.lines[-1] == "done"

    # The held-out numbers by hand: before, the untrained head of the same seed on the states of the frozen model;
    # after, the head that was saved.
    from train_mel_head import states
    from vocos.feature_extractors import MelSpectrogramFeatures
    feature = MelSpectrogramFeatures(sample_rate=24000, n_fft=1024, hop_length=256, n_mels=100, padding="center")
    torch.manual_seed(3)
    model = load_checkpoint(kept.path)
    untrained = generator_parts.new_head(model.config, 12, 2)
    assert not same_tensors(untrained.state_dict(), head)       # it has learned something

    def held_out_error(stage):
        errors = []
        with torch.no_grad():
            for split in ("validation", "test"):
                data = held_out(site, model, split)
                for index in range(len(data)):
                    batch = assemble([data[index]])
                    acoustic, mask = states(model, batch)
                    target = feature(batch["waveform"])[..., :mask.shape[1]].transpose(1, 2)
                    errors.append(float((stage(acoustic, batch["prosody_frames"], mask) - target).abs().mean()))
        return sum(errors) / len(errors)

    assert lines[0]["held_out"]["all/head"] == pytest.approx(held_out_error(untrained), abs=1e-4)
    untrained.load_state_dict(head)
    assert lines[1]["held_out"]["all/head"] == pytest.approx(held_out_error(untrained), abs=1e-4)

    # The same seed gives the same head; with the states computed once it differs by rounding only.
    again = site.folder / "head-again"
    cached_lines, status = run_script("train_mel_head.py", *head_flags(site, kept, vocoder_run, again, "--steps", "4",
                                                                       "--cache-states"))
    assert status == 0
    report = records(cached_lines)[1]
    assert list(report) == ["cached_states", "largest_difference", "largest_value_beyond_the_end", "largest_state"]
    assert report["cached_states"] == 8 and report["largest_difference"] < 2e-5
    assert all(torch.allclose(tensor, head[name], atol=1e-4) for name, tensor in stored(again / "head.pt").items())
    assert records(cached_lines)[0] == lines[0]

    # --init continues a head, whatever --head says.
    lines, status = run_script("train_mel_head.py", *head_flags(site, kept, vocoder_run, site.folder / "head-more",
                                                                "--steps", "2", "--init", head_run.head, "--head", "9x1"))
    start = records(lines)[0]
    assert status == 0 and start["head_parameters"] == sum(tensor.numel() for tensor in head.values())
    assert start["held_out"]["all/head"] == records(head_run.lines)[1]["held_out"]["all/head"]


# --- joint fine-tuning, attaching, speaking ---------------------------------------------------------------------------

def test_joint_fine_tuning(site, kept, vocoder_run, head_run, generator_run):
    run, lines = generator_run.folder, records(generator_run.lines)
    model = load_checkpoint(kept.path)
    head, vocoder = stored(head_run.head), stored(vocoder_run.vocoder)["vocoder"]
    count = lambda tensors: sum(tensor.numel() for tensor in tensors.values())
    acoustic = sum(p.numel() for name, p in model.named_parameters() if not name.startswith("source_filter_stage."))
    assert lines[0] == {"acoustic": acoustic, "head": count(head), "vocoder": count(vocoder),
                        "total_inference": acoustic + count(head) + count(vocoder)}
    assert [list(line) for line in lines[1:]] == [
        ["held_out_head"], ["step", "held_out_mel"],
        ["cached_states", "largest_difference", "largest_value_beyond_the_end", "largest_state"],
        ["held_out_head"], ["step", "held_out_mel"], ["held_out_head"], ["step", "held_out_mel"]]
    assert [line["step"] for line in lines if "step" in line] == [0, 2, 3] and generator_run.lines[-1] == "done"
    assert list(lines[1]["held_out_head"]) == ["l1", "structure", "texture"]
    assert lines[3]["cached_states"] == 8 and lines[3]["largest_difference"] < 2e-5

    last = stored(run / "last.pt")
    assert list(last) == ["head", "vocoder", "step", "vocoder_kind", "head_width", "head_layers"]
    assert (last["step"], last["vocoder_kind"], last["head_width"], last["head_layers"]) == (3, KIND, 12, 2)
    new_head, new_vocoder = stored(run / "head.pt"), stored(run / "vocoder.pt")
    assert list(new_vocoder) == ["vocoder", "step"] and new_vocoder["step"] == 3
    assert same_tensors(new_head, last["head"]) and same_tensors(new_vocoder["vocoder"], last["vocoder"])
    assert list(new_head) == list(head) and list(new_vocoder["vocoder"]) == list(vocoder)
    # With the critics of the vocoder's own training the generator moves from the first step on: both parts change.
    assert not same_tensors(new_head, head) and not same_tensors(new_vocoder["vocoder"], vocoder)
    for folder in ("clips-000002", "clips-000003"):
        assert sorted(path.name for path in (run / folder).iterdir()) == ["happy.wav", "none.wav"]
        wave, rate = soundfile.read(str(run / folder / "none.wav"))
        assert rate == 24000 and len(wave) > 24000 and np.isfinite(wave).all() and np.abs(wave).max() <= 0.981

    # The held-out number of the start by hand: the whole chain on recorded frame counts against the recording.
    from train_mel_head import states
    from vocos.loss import MelSpecReconstructionLoss
    mel_loss = MelSpecReconstructionLoss(sample_rate=24000)
    stage, wave_stage, data, total = generator_parts.new_head(model.config, 12, 2), generator_parts.stored_vocoder(vocoder), \
        held_out(site, model), 0.0
    stage.load_state_dict(head)
    with torch.no_grad():
        for index in range(len(data)):
            batch = assemble([data[index]])
            acoustic, mask = states(model, batch)
            fake = wave_stage.render(stage(acoustic, batch["prosody_frames"], mask)[0])[None]
            total += float(mel_loss(fake, batch["waveform"][:, :fake.shape[1]]))
    assert lines[2] == {"step": 0, "held_out_mel": pytest.approx(total / len(data), abs=2e-4)}


def test_fine_tuning_without_given_critics_and_from_the_pretrained_vocoder(site, kept, head_run):
    """Fresh critics train alone for --disc-warmup steps; "pretrained" takes the model the vocos package hands out."""
    if REAL_VOCOS:
        pytest.skip("with the real package this would download the pretrained model")
    output = site.folder / "joint-pretrained"
    lines, status = run_script(
        "finetune_generator.py", kept.path, site.data, output, "--head", head_run.head, "--head-width", "12",
        "--head-layers", "2", "--steps", "3", "--disc-warmup", "2", "--checkpoint-every", "3", "--device", "cpu",
        "--voice", "Borys", "--tags", "--strengths", site.side["strengths"], "--lr", "1e-3")
    assert status == 0 and lines[-1] == "done"
    last = stored(output / "last.pt")
    assert last["vocoder_kind"] == "pretrained" and last["vocoder"]["input_conv.weight"].shape == (12, 100, 7)
    assert generator_parts.vocoder_sizes(last["vocoder"])["wave_stage_blocks"] == 2
    assert not same_tensors(last["head"], stored(head_run.head))        # one generator step after the warm-up
    assert not list(output.glob("clips-*/*.wav")) and (output / "clips-000003").is_dir()    # no tags: no clips


def test_attach_and_speak(site, kept, generator_run, attached, tmp_path, capsys):
    acoustic, whole = read_container(kept.path), read_container(attached.path)
    head, vocoder = stored(generator_run.folder / "head.pt"), stored(generator_run.folder / "vocoder.pt")["vocoder"]
    sizes = {"waveform_method": "neural", "mel_stage_width": 12, "mel_stage_blocks": 2, "mel_band_count": 100,
             "wave_fft_size": 1024, "wave_stage_width": 16, "wave_stage_blocks": 1}
    assert whole["config"] == {**acoustic["config"], **sizes}
    assert {key: whole[key] for key in whole if key not in ("config", "model")} \
        == {key: acoustic[key] for key in acoustic if key not in ("config", "model")}
    expected = {name: tensor for name, tensor in acoustic["model"].items() if not name.startswith("source_filter_stage.")}
    assert len(expected) == len(acoustic["model"]) - 4
    expected.update({f"mel_stage.{name}": tensor for name, tensor in head.items()})
    expected.update({f"wave_stage.{name}": tensor for name, tensor in vocoder.items()})
    assert same_tensors(whole["model"], expected)
    assert list(whole["model"]) == list(Network(Config.from_dict(whole["config"])).state_dict())
    count = sum(tensor.numel() for tensor in whole["model"].values())
    assert attached.lines == [f"wrote {attached.path}: {count:,} parameters, step 7"]

    # The result speaks, and what it says is the head and the vocoder on the acoustic model's own states.
    wav = tmp_path / "said.wav"
    capsys.readouterr()
    assert cli.main(["speak", "--checkpoint", str(attached.path), "--text", "Так, так. Добре!", "--voice", "Borys",
                     "--style", "happy", "--no-auto-stress", "--output", str(wav)]) == 0
    assert "2 utterances" in capsys.readouterr().out
    samples, rate = soundfile.read(str(wav), dtype="float32")
    assert rate == 24000 and len(samples) > 2400 and np.isfinite(samples).all() and np.abs(samples).max() > 0

    from liltts.speak import synthesize_text
    model, source = load_checkpoint(attached.path), load_checkpoint(kept.path)
    caught = {}
    source.acoustic_stage.register_forward_hook(lambda module, inputs, output: caught.update(acoustic=output))
    wave, _, _ = synthesize_text(model, "так, так.", "Anna", auto_stress=False, style="whispers")
    _, diagnostics, _ = synthesize_text(source, "так, так.", "Anna", auto_stress=False, style="whispers")
    stage, wave_stage = generator_parts.new_head(source.config, 12, 2), generator_parts.stored_vocoder(vocoder)
    stage.load_state_dict(head)
    with torch.no_grad():
        mel = stage(caught["acoustic"], conditioning(diagnostics.prosody, 0.0)[1], diagnostics.frame_mask)
        by_hand = wave_stage.waveforms(mel)[0].numpy()
    assert wave.shape == by_hand.shape and np.allclose(wave, by_hand, atol=1e-6)

    # A model that has the two stages already is refused.
    with pytest.raises(ValueError, match="already has a neural generator"):
        run_script("attach_generator.py", "--model", attached.path, "--head", generator_run.folder / "head.pt",
                   "--vocoder", generator_run.folder / "vocoder.pt", "--output", tmp_path / "twice.pt")
    # A head of other bands than the vocoder's does not fit.
    wrong = {**head, "band_projection.weight": head["band_projection.weight"][:80], "band_projection.bias":
             head["band_projection.bias"][:80]}
    torch.save(wrong, tmp_path / "wrong.pt")
    with pytest.raises(RuntimeError, match="size mismatch"):
        run_script("attach_generator.py", "--model", kept.path, "--head", tmp_path / "wrong.pt",
                   "--vocoder", generator_run.folder / "vocoder.pt", "--output", tmp_path / "wrong-model.pt")
    assert not (tmp_path / "twice.pt").exists() and not (tmp_path / "wrong-model.pt").exists()


def test_attaching_the_stages_of_a_trained_model_gives_that_model(tmp_path):
    """On released weights, when they are at hand: the two stages taken out and attached to the acoustic model."""
    released = ROOT / "local" / "two-voices.pt"
    if not released.exists():
        pytest.skip("no released container under local/")
    whole = read_container(released)
    config = Config.from_dict(whole["config"])
    parts = {prefix: {name[len(prefix):]: tensor for name, tensor in whole["model"].items() if name.startswith(prefix)}
             for prefix in ("mel_stage.", "wave_stage.")}
    torch.save(parts["mel_stage."], tmp_path / "head.pt")
    torch.save({"vocoder": parts["wave_stage."], "step": 1}, tmp_path / "vocoder.pt")
    # The acoustic model as a trainer leaves it: no trace of the other method, a source-filter stage of its own.
    plain = {key: value for key, value in whole["config"].items()
             if key not in ("waveform_method", "mel_stage_width", "mel_stage_blocks", "mel_band_count",
                            "wave_fft_size", "wave_stage_width", "wave_stage_blocks")}
    acoustic = Network(Config.from_dict(plain))
    acoustic.load_state_dict({name: tensor for name, tensor in whole["model"].items()
                              if not name.startswith(("mel_stage.", "wave_stage."))}, strict=False)
    write_container(tmp_path / "acoustic.pt", acoustic, step=whole["step"], annotation=whole["annotation"])
    lines, status = run_script("attach_generator.py", "--model", tmp_path / "acoustic.pt", "--head", tmp_path / "head.pt",
                               "--vocoder", tmp_path / "vocoder.pt", "--output", tmp_path / "whole.pt")
    again = read_container(tmp_path / "whole.pt")
    assert status == 0 and Config.from_dict(again["config"]) == config and again["step"] == whole["step"]
    assert set(again["model"]) == set(whole["model"])
    assert all(torch.equal(tensor, whole["model"][name]) for name, tensor in again["model"].items())


# --- mel detail ---------------------------------------------------------------------------------------------------------

LONG_TEXTS = {
    "train": ["мама мила раму, тато тут, а ми там, добре, ходімо, так, так, сонце світить, кіт спить.",
              "пес не спить, ні, а кіт спить, мама мила раму, тато тут, сонце світить, добре, ходімо, так."],
    "validation": ["сонце світить, а ми там, так, так, добре, ходімо, тато тут, мама мила раму, кіт спить, ні."],
    "test": ["кіт спить, а пес не спить, ні."],
}


def test_pitch_check(site, attached, tmp_path):
    """The check reads one wav per held-out row and arm, and the test clips of the fine-tune; here every arm is the
    recording itself, and the two clips are one text in the two voices (tones of 190 and 110 Hz)."""
    model = load_checkpoint(attached.path)
    free, joint, rows = tmp_path / "free", tmp_path / "joint", 0
    free.mkdir()
    for split in ("validation", "test"):
        data = SpeechDataset(site.data / "annotations" / f"{split}.jsonl", model.config, keep_in_memory=False)
        for index, row in enumerate(data.rows):
            for arm in "VBG":
                soundfile.write(str(free / f"{row['id']}_{arm}.wav"), data[index]["waveform"].numpy(), 24000)
            rows += 1
    for number, voice in enumerate(("Anna", "Borys")):
        (joint / f"clips-00000{number + 2}").mkdir(parents=True)
        soundfile.write(str(joint / f"clips-00000{number + 2}" / "none.wav"), datakit.render("мама мила раму?", voice),
                        24000)
    lines, status = run_script("two_voices/pitch_check.py", attached.path, site.data, free, joint, "cpu")
    assert status == 0 and rows == 8
    assert lines[0].startswith("pitch column, asked: median ")
    for number, arm in enumerate("VBG"):
        assert re.match(rf"{arm} frames \d+  signed mean [+-]\d+\.\d{{3}} st  median ", lines[1 + 2 * number])
        shifts = lines[2 + 2 * number].split(":")[1].split()
        assert lines[2 + 2 * number].startswith("   per-row median shift:") and len(shifts) == rows
    assert lines[1][1:] == lines[3][1:] == lines[5][1:]         # the three arms heard the same audio
    assert lines[7].startswith("test clip of the fine-tune")
    assert [line.split()[0] for line in lines[8:]] == ["clips-000002", "clips-000003"]
    assert re.fullmatch(r"   clips-000002 voiced \d+  median \+0\.000 st", lines[8])    # the first clip is the reference
    shift = float(re.fullmatch(r"   clips-000003 voiced \d+  median (\S+) st", lines[9]).group(1))
    assert shift == pytest.approx(12 * np.log2(110 / 190), abs=0.25)       # the tracker's grid is 0.2 semitones


# --- shell scripts ----------------------------------------------------------------------------------------------------

SHELL_SCRIPTS = ["build_generator.sh", "train_emotion.sh", "train_uk.sh", "two_voices/run.sh"]
# Scripts of the data side: they are called by name and live beside these.
DATA_SIDE = {"scripts/build_emotion_data.sh", "scripts/merge_voices.py", "scripts/build_uk_dataset.py"}


def commands(text):
    """The command lines of a shell script: comments dropped, continued lines joined."""
    lines = [line for line in text.splitlines() if not line.lstrip().startswith("#")]
    return re.sub(r"\\\n", " ", "\n".join(lines)).splitlines()


def options(parser):
    return {option for action in parser._actions for option in action.option_strings}


def subcommands():
    parser = cli.build_parser()
    return next(action for action in parser._actions if hasattr(action, "choices") and action.choices).choices


@pytest.mark.parametrize("name", SHELL_SCRIPTS)
def test_shell_scripts_parse_and_call_what_exists(name):
    path = SCRIPTS / name
    assert subprocess.run(["bash", "-n", str(path)], capture_output=True, text=True).returncode == 0
    assert os.access(path, os.X_OK) and path.read_text().startswith("#!/usr/bin/env bash\n")
    assert 'cd "$(dirname "$0")/' + "../" * name.count("/") + '.."' in path.read_text()     # run from the root
    called = 0
    for line in commands(path.read_text()):
        for kind, target in re.findall(r"\b(python|bash) (scripts/[\w/.]+)", line):
            called += 1
            assert target in DATA_SIDE or (ROOT / target).is_file(), f"{name} calls {target}"
            if target in DATA_SIDE or kind == "bash":
                continue
            # Every flag given to a script is one its command line defines.
            arguments = line.split(target, 1)[1].split("|")[0]
            source = (ROOT / target).read_text()
            for flag in re.findall(r"(?<![\w-])--[a-z][a-z-]*", arguments):
                assert f'"{flag}"' in source, f"{name} gives {flag} to {target}"
        for command in re.findall(r"python -m liltts ([\w-]+)", line):
            called += 1
            assert command in subcommands(), f"{name} calls liltts {command}"
            known = options(subcommands()[command])
            arguments = line.split(f"python -m liltts {command}", 1)[1]
            assert set(re.findall(r"(?<![\w-])--[a-z][a-z-]*", arguments)) <= known
    assert called >= 2
    if name == "build_generator.sh":        # the flags it keeps in arrays go to both trainers
        for target in ("train_mel_head.py", "finetune_generator.py"):
            assert all(f'"{flag}"' in (SCRIPTS / target).read_text() for flag in ("--strengths", "--seed", "--cache-states"))


def test_flags_the_training_wrappers_give_the_trainer():
    known = options(subcommands()["train"])
    for name in ("train_emotion.sh", "train_uk.sh"):
        text = "\n".join(commands((SCRIPTS / name).read_text()))
        flags = set(re.findall(r"(?<![\w-])--[a-z][a-z-]*", text))
        assert flags and flags <= known, f"{name}: {sorted(flags - known)}"
        assert "export LILTTS_AUTO_STRESS=0" in text and '--resume "$run/last.pt"' in text
    # The two-voice chain: what it hands on to the wrapper and to the annotation of the laughter.
    text = "\n".join(commands((SCRIPTS / "two_voices" / "run.sh").read_text()))
    assert {"--start-from", "--other-data", "--new-voices-from"} <= known and "--start-from" in text
    assert "--longest-sound-frames" in options(subcommands()["annotate"]) and "--longest-sound-frames 160" in text
    stages = re.findall(r"^  (\w+)\)$", text, flags=re.MULTILINE)
    assert stages == ["data", "acoustic", "voices", "generator", "sums", "all"]
    assert "for stage in data acoustic voices generator sums; do" in text


def shell_environment(folder, **variables):
    """The environment of a shell script under test: ``python`` is this interpreter and finds the package."""
    shim = folder / "bin"
    shim.mkdir()
    (shim / "python").write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    (shim / "python").chmod(0o755)
    path = [str(ROOT / "src")] + ([] if REAL_VOCOS else [str(STAND_INS)])
    environment = {**os.environ, "PATH": f"{shim}{os.pathsep}{os.environ['PATH']}", "PYTHONPATH": os.pathsep.join(path)}
    for name in ("HEAD", "WEB", "SEED", "CACHE_STATES", "STEPS", "VOICE", "GAN_START", "MAX_SECONDS", "BASE"):
        environment.pop(name, None)     # what the scripts read and the test does not set
    return {**environment, **{name: str(value) for name, value in variables.items()}}


def test_the_training_wrapper_runs_to_its_last_step(site, tmp_path):
    """scripts/train_emotion.sh on a data folder with its configuration and side files: the first start gets the
    arguments after the step, the run ends at that step, and a second call finds nothing to do."""
    config = {**site.config.to_dict(), "voice_names": ["Anna", "Borys"]}
    (site.data / "config.json").write_text(json.dumps(config))
    run = tmp_path / "run"
    command = ["bash", str(SCRIPTS / "train_emotion.sh"), str(run), str(site.data), "2", "--device", "cpu",
               "--frames-per-batch", "260", "--batch-rows-limit", "4", "--validation-rows", "3", "--max-parameters",
               "50000"]
    environment = shell_environment(tmp_path, GAN_START=999999999, SAVE_EVERY=1)
    done = subprocess.run(command, env=environment, capture_output=True, text=True, cwd=tmp_path)
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.splitlines()[-1] == f"finished {run} at step 2"
    logged = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert [line["step"] for line in logged] == [1, 2] and "validation_timing" in logged[0]
    recipe = json.loads((run / "recipe.json").read_text())
    assert (recipe["adversarial_from"], recipe["adversarial_share"], recipe["recorded_share_final"]) \
        == (999999999, 0.7, 0.0)
    assert recipe["loss_weights"]["loudness_variation"] == 2.0 and recipe["oversample"] == {"laughw_": 6}
    assert all(name in recipe for name in ("styles", "focus", "strengths"))
    container = read_container(run / "inference.pt")
    assert container["step"] == 2 and container["config"]["style_names"] == ["happy", "whispers"]
    again = subprocess.run(command, env=environment, capture_output=True, text=True, cwd=tmp_path)
    assert again.returncode == 0 and again.stdout.splitlines() == [f"finished {run} at step 2"]


def test_the_generator_stage_of_the_two_voice_chain(site, kept, vocoder_run, tmp_path):
    """scripts/two_voices/run.sh generator -> scripts/build_generator.sh -> the three Python scripts, each in a
    process of its own, with the sizes those scripts choose themselves; then the result speaks."""
    run = tmp_path / "two"
    (run / "model").mkdir(parents=True)
    shutil.copy(kept.path, run / "model" / "inference.pt")
    environment = shell_environment(
        tmp_path, LILTTS_AUTO_STRESS="0", RUN=run, DATA=site.data, VOCODER=vocoder_run.vocoder,
        CRITICS=vocoder_run.critics, VOICES_TABLE="Borys:a:b:Vira Anna:c:d:Vira", HEAD_STEPS=2, GEN_STEPS=2,
        SAVE_EVERY=2, KIND=KIND, DEVICE="cpu", TAGS="happy", COMMIT="test")
    done = subprocess.run(["bash", str(SCRIPTS / "two_voices" / "run.sh"), "generator"], env=environment,
                          capture_output=True, text=True, cwd=tmp_path)
    assert done.returncode == 0, done.stderr[-2000:]
    printed = done.stdout.splitlines()
    assert re.fullmatch(r"== generator  commit test  \S+  voices Borys,Anna from Vira,Vira  base runs/uk5-full", printed[0])
    out = run / "generator"
    assert printed[-1].startswith(f"wrote {out / 'inference.pt'}: ") and printed.count("done") == 2
    assert sorted(path.name for path in out.iterdir()) == ["generator", "generator.log", "head", "head.log", "inference.pt"]
    assert (out / "head" / "done").exists() and (out / "generator" / "done").exists()
    head_lines, joint_lines = (records((out / name).read_text().splitlines()) for name in ("head.log", "generator.log"))
    # Seeded and with the states computed once, as the stage asks; the head has the size the script defaults to.
    assert list(head_lines[1])[0] == "cached_states" and head_lines[-1]["step"] == 2
    assert generator_parts.head_sizes(stored(out / "head" / "head.pt")) == {
        "mel_stage_width": 256, "mel_stage_blocks": 4, "mel_band_count": 100}
    assert joint_lines[-1]["step"] == 2 and sorted(p.name for p in (out / "generator" / "clips-000002").iterdir()) \
        == ["happy.wav", "none.wav"]
    whole = read_container(out / "inference.pt")
    assert whole["config"]["waveform_method"] == "neural" and whole["config"]["voice_names"] == KEPT
    assert same_tensors({name[len("mel_stage."):]: tensor for name, tensor in whole["model"].items()
                         if name.startswith("mel_stage.")}, stored(out / "generator" / "head.pt"))

    # A second call finds both trainings done and only attaches again; the result speaks.
    again = subprocess.run(["bash", str(SCRIPTS / "two_voices" / "run.sh"), "generator"], env=environment,
                           capture_output=True, text=True, cwd=tmp_path)
    assert again.returncode == 0 and len(again.stdout.splitlines()) == 2
    assert cli.main(["speak", "--checkpoint", str(out / "inference.pt"), "--text", "так, так.", "--no-auto-stress",
                     "--output", str(tmp_path / "said.wav")]) == 0
    samples, rate = soundfile.read(str(tmp_path / "said.wav"))
    assert rate == 24000 and len(samples) > 2400 and np.isfinite(samples).all()
    unknown = subprocess.run(["bash", str(SCRIPTS / "two_voices" / "run.sh"), "clips"], env=environment,
                             capture_output=True, text=True, cwd=tmp_path)
    assert unknown.returncode == 2 and unknown.stdout.splitlines()[-1] == "unknown stage clips"
