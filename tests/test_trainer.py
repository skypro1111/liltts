import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from trainkit import ON_RECORDINGS, lively, small_config, synthetic_batch, write_side_files
from liltts import cli, trainer as training
from liltts.batching import open_training_data
from liltts.checkpoint import load_checkpoint
from liltts.config import Config
from liltts.objective import DEFAULT_WEIGHTS, Draws
from liltts.records import file_hash
from liltts.text import FRONTEND_IDENTITY, frontend_fingerprint
from liltts.trainer import (Deadline, Trainer, adversarial_fade_in, branch, build_recipe, excerpt_index,
                           excerpt_positions, inference_container, learning_rate, load_tolerantly, plain,
                           read_training_checkpoint, recorded_share, resume, training_checkpoint, validate)

TERMS = ["timing", "pause_presence", "pitch_contour", "pitch_variation", "voiced_flag", "loudness",
         "loudness_variation", "auxiliary_mel", "spectrum", "mel_bands", "focus"]
MONITORS = ["base_loss", "recorded_share", "focus_accuracy", "pitch_miss_semitones", "pitch_variation_ratio",
            "loudness_variation_ratio", "voiced_flag_accuracy", "pause_presence_accuracy", "pause_frames_ratio",
            "total_frames_ratio", "total_frames_miss"]
ADVERSARIAL = ["critic_loss", "adversarial", "feature_distance", "adversarial_factor"]
VALIDATION = ["validation_given_prosody_mel_bands", "validation_given_prosody_spectrum",
              "validation_predicted_mel_bands", "validation_predicted_spectrum", "validation_timing",
              "validation_pause_presence_accuracy", "validation_pause_frames_ratio",
              "validation_pitch_miss_semitones", "validation_pitch_variation_ratio",
              "validation_loudness_variation_ratio", "validation_voiced_flag_accuracy",
              "validation_total_frames_ratio", "validation_total_frames_miss", "validation_focus_accuracy"]
RECIPE_KEYS = ["frames_per_batch", "batch_rows_limit", "learning_rate", "warmup_steps", "rate_half_life",
               "gradient_limit", "adversarial_from", "adversarial_share", "adversarial_fade_in", "matching_weight",
               "adversarial_factor_limit", "excerpt_samples", "excerpts_per_row", "recorded_only_steps",
               "recorded_fade_steps", "recorded_share_final", "balanced_rows", "validation_rows", "seed",
               "vowels_forced_voiced"]


def parse(*flags):
    return cli.build_parser().parse_args(["train", "--train", "t", "--validation", "v", "--output", "o", *flags])


def recipe_for(*flags):
    return build_recipe(parse(*flags))


def small_trainer(*flags, seed=0, **changes):
    torch.manual_seed(seed)
    trainer = Trainer(small_config(**changes), recipe_for(*flags))
    lively(trainer.side, seed)
    return trainer


# --- schedules ------------------------------------------------------------------------------------------

def test_schedules():
    assert learning_rate(0, 1e-3, 10, 1000) == pytest.approx(1e-4, rel=1e-12)
    assert learning_rate(1000, 1e-3, 10, 1000) == pytest.approx(5e-4, rel=1e-12)
    assert learning_rate(1000, 1e-3, 10, 1000, started_at=1000) == pytest.approx(5e-5, rel=1e-12)
    assert learning_rate(9, 1e-3, 10, 1000) == 1e-3 * 1.0 * 0.5 ** 0.009
    assert learning_rate(5, 3e-4, 0, 100000) == 3e-4 * 0.5 ** 5e-5 == learning_rate(5, 3e-4, 1, 100000)
    assert recorded_share(0, 100, 200, 0.5) == 1.0 and recorded_share(99, 100, 200, 0.5) == 1.0
    assert recorded_share(200, 100, 200, 0.5) == 0.75 and recorded_share(10000, 100, 200, 0.5) == 0.5
    assert recorded_share(100, 100, 200, 0.5) == 1.0 and recorded_share(5, 0, 0, 0.0) == 0.0
    assert adversarial_fade_in(8000, 8000, 3000) == 1 / 3000 and adversarial_fade_in(10000, 8000, 3000) == 0.667
    assert adversarial_fade_in(10999, 8000, 3000) == 1.0 == adversarial_fade_in(50000, 8000, 3000)
    assert adversarial_fade_in(7, 7, 0) == 1.0


def test_excerpt_positions():
    samples = torch.tensor([1000, 640, 520])
    uniform = torch.tensor([[0.0, 0.999], [0.5, 0.5], [0.25, 0.9999]])
    starts, index = excerpt_positions(samples, 512, 2, uniform)
    assert starts.tolist() == [[0, 488], [64, 64], [2, 8]] and starts.dtype == torch.int64
    assert index.shape == (3, 1024) and index[0, :3].tolist() == [0, 1, 2]
    assert index[0, 512:515].tolist() == [488, 489, 490]
    assert torch.equal(index, excerpt_index(starts, 512)) and int(index[2].max()) == 519
    assert torch.equal(index[1, :512], index[1, 512:])              # excerpts of one row may coincide
    # Drawn positions cover every valid start and nothing else.
    torch.manual_seed(0)
    drawn, index = excerpt_positions(torch.tensor([515, 2000]), 512, 400)
    assert sorted(set(drawn[0].tolist())) == [0, 1, 2, 3] and int(drawn[1].min()) >= 0 and int(drawn[1].max()) <= 1488
    assert index.shape == (2, 400 * 512) and len(set(drawn[1].tolist())) > 300


# --- command line and recipe ------------------------------------------------------------------------------

def test_flags_and_defaults():
    # The flag names are an interface: wrappers pass them and the recipe keys are derived from them.
    flags = """--train --validation --output --config --device --steps --frames-per-batch --batch-rows-limit
        --learning-rate --warmup-steps --rate-half-life --gradient-limit --loss-weights --adversarial-from
        --adversarial-share --adversarial-fade-in --matching-weight --adversarial-factor-limit --excerpt-samples
        --excerpts-per-row --recorded-only-steps --recorded-fade-steps --recorded-share-final --balanced-rows
        --oversample --validation-rows --checkpoint-every --milestone-every --report-every --seed --time-limit
        --budget-file --budget-margin --resume --start-from --other-data --styles --focus --strengths
        --new-voices-from --halt-file --keep-recorded-voicing --lazy-read --bf16 --compile --lazy-checks
        --max-parameters""".split()
    commands = next(action for action in cli.build_parser()._actions if getattr(action, "choices", None))
    assert set(commands.choices["train"]._option_string_actions) == set(flags) | {"-h", "--help"} and len(flags) == 47
    assert set(commands.choices["container"]._option_string_actions) == {"-h", "--help", "--checkpoint", "--output"}
    assert "--noise-input" in commands.choices["export-onnx"]._option_string_actions
    args = parse()
    assert (args.device, args.steps, args.frames_per_batch, args.batch_rows_limit) == ("cuda", 100000, 9000, 32)
    assert (args.learning_rate, args.warmup_steps, args.gradient_limit) == (3e-4, 1000, 10.0)
    assert args.rate_half_life == 100000 and type(args.rate_half_life) is int
    assert (args.adversarial_from, args.adversarial_share, args.adversarial_fade_in, args.matching_weight,
            args.adversarial_factor_limit) == (8000, 0.7, 3000, 30.0, 2000.0)
    assert (args.excerpt_samples, args.excerpts_per_row, args.recorded_only_steps, args.recorded_fade_steps,
            args.recorded_share_final) == (8192, 2, 3000, 7000, 0.0)
    assert (args.balanced_rows, args.validation_rows, args.checkpoint_every, args.milestone_every,
            args.report_every) == (None, 32, 1000, 10000, 10)
    assert (args.seed, args.time_limit, args.budget_margin, args.max_parameters) == (20261113, 3600, 300, 5000000)
    assert args.loss_weights == {} and not args.oversample
    for name in ("config", "budget_file", "resume", "start_from", "styles", "focus", "strengths", "new_voices_from",
                 "halt_file"):
        assert getattr(args, name) is None
    for name in ("other_data", "keep_recorded_voicing", "lazy_read", "bf16", "compile", "lazy_checks"):
        assert getattr(args, name) is False
    everything = parse("--config", "c", "--device", "cpu", "--budget-file", "d", "--resume", "r", "--other-data",
                       "--new-voices-from", "a, b", "--halt-file", "s", "--keep-recorded-voicing", "--lazy-read",
                       "--bf16", "--compile", "--lazy-checks", "--max-parameters", "9", "--budget-margin", "1.5",
                       "--rate-half-life", "5000", "--balanced-rows", "7")
    assert everything.new_voices_from == "a, b" and type(everything.rate_half_life) is float


@pytest.mark.parametrize("flags", [
    ["--steps", "0"], ["--frames-per-batch", "0"], ["--batch-rows-limit", "0"], ["--checkpoint-every", "0"],
    ["--milestone-every", "0"], ["--report-every", "0"], ["--excerpts-per-row", "0"], ["--adversarial-fade-in", "0"],
    ["--time-limit", "0"], ["--learning-rate", "0"], ["--rate-half-life", "-1"], ["--recorded-share-final", "1.5"],
    ["--recorded-share-final", "-0.1"], ["--loss-weights", '{"volume": 1}'], ["--loss-weights", "[1]"],
    ["--adversarial-share", "-1"], ["--matching-weight", "-1"], ["--adversarial-factor-limit", "-0.5"],
    ["--resume", "a", "--start-from", "b"], ["--loss-weights", "{not json"],
])
def test_usage_errors(flags, capsys):
    with pytest.raises(SystemExit) as stop:
        cli.main(["train", "--train", "t", "--validation", "v", "--output", "o", *flags])
    assert stop.value.code == 2 and "usage" in capsys.readouterr().err
    # What is deliberately not checked passes the parser.
    training.check_arguments(parse("--warmup-steps", "-5", "--recorded-only-steps", "-1", "--recorded-fade-steps", "0",
                                   "--adversarial-from", "-3", "--excerpt-samples", "0", "--gradient-limit", "-1",
                                   "--validation-rows", "0", "--balanced-rows", "-2", "--budget-margin", "-9",
                                   "--other-data", "--new-voices-from", "x", "--loss-weights",
                                   '{"focus": 0, "mel_bands": 3}'), None)


def test_recipe_record(tmp_path):
    recipe = recipe_for()
    assert list(recipe) == RECIPE_KEYS + ["loss_weights", "started_from"]
    assert json.dumps(recipe, indent=2).splitlines()[1:7] == [
        '  "frames_per_batch": 9000,', '  "batch_rows_limit": 32,', '  "learning_rate": 0.0003,',
        '  "warmup_steps": 1000,', '  "rate_half_life": 100000,', '  "gradient_limit": 10.0,']
    assert recipe["recorded_share_final"] == 0.0 and type(recipe["recorded_share_final"]) is float
    assert recipe["balanced_rows"] is None
    assert recipe["vowels_forced_voiced"] is True and recipe["started_from"] is None
    assert recipe["loss_weights"] == DEFAULT_WEIGHTS and list(recipe["loss_weights"]) == TERMS[:10]

    side = {}
    for name in ("styles", "focus", "strengths"):
        side[name] = tmp_path / f"{name}.json"
        side[name].write_text(json.dumps({name: 1}))
    full = recipe_for("--recorded-share-final", "0", "--rate-half-life", "5000", "--loss-weights",
                      '{"loudness_variation": 2, "focus": 0}', "--oversample", '{"laughw_": 6.9, "x": 2}', "--bf16",
                      "--keep-recorded-voicing", "--balanced-rows", "40",
                      *(part for name in side for part in (f"--{name}", str(side[name]))))
    assert list(full) == RECIPE_KEYS + ["oversample", "bf16", "styles", "focus", "strengths", "loss_weights",
                                         "started_from"]
    assert full["oversample"] == {"laughw_": 6, "x": 2} and full["bf16"] is True and full["balanced_rows"] == 40
    assert full["vowels_forced_voiced"] is False and '"rate_half_life": 5000.0' in json.dumps(full)
    assert all(full[name] == file_hash(side[name]) and len(full[name]) == 64 for name in side)
    assert list(full["loss_weights"]) == TERMS and full["loss_weights"]["focus"] == 0.0
    assert full["loss_weights"]["loudness_variation"] == 2.0
    assert all(type(value) is float for value in full["loss_weights"].values())


# --- one update -----------------------------------------------------------------------------------------------

def test_optimisers():
    trainer = small_trainer()
    for optimizer, tensors, decay in ((trainer.optimizer, [tensor for _, tensor in trainer.side.ordered()], 0.01),
                                      (trainer.critic_optimizer, list(trainer.critics.parameters()), 0.0)):
        assert type(optimizer) is torch.optim.AdamW and len(optimizer.param_groups) == 1
        group = optimizer.param_groups[0]
        assert (group["betas"], group["eps"], group["weight_decay"], group["amsgrad"]) == ((0.8, 0.99), 1e-8, decay,
                                                                                         False)
        assert len(group["params"]) == len(tensors) and all(a is b for a, b in zip(group["params"], tensors))
    assert len(trainer.critic_optimizer.param_groups[0]["params"]) == 129


def test_update_before_the_adversarial_start():
    trainer = small_trainer("--adversarial-from", "5", "--warmup-steps", "4", "--learning-rate", "1e-3",
                            "--recorded-only-steps", "0", "--recorded-fade-steps", "4")
    trainer.side.train()
    batch = synthetic_batch(trainer.config)
    before = {name: tensor.detach().clone() for name, tensor in trainer.side.ordered()}
    critics = {name: tensor.detach().clone() for name, tensor in trainer.critics.named_parameters()}
    trace = {}
    result = trainer.update(batch, trace=trace)
    assert list(result) == TERMS + MONITORS + ["loss", "gradient_norm", "frames_seen", "rows_seen"]
    numbers = plain(result)
    assert numbers["frames_seen"] == int(batch["frames_per_row"].sum()) and numbers["rows_seen"] == 3
    assert type(numbers["frames_seen"]) is int
    assert all(type(numbers[key]) is float for key in TERMS + ["loss", "gradient_norm"])
    assert numbers["loss"] == numbers["base_loss"] and trainer.step == 1 and trainer.side.training
    assert trace["learning_rate"] == 1e-3 * 0.25 * 0.5 ** 0 and trace["critic_learning_rate"] == 1e-3
    assert trainer.optimizer.param_groups[0]["lr"] == trace["learning_rate"] and trace["recorded_share"] == 1.0
    assert trainer.critic_optimizer.param_groups[0]["lr"] == 1e-3

    # Every model-side tensor moved, by about the rate at most; the critics did not, and have no moments yet.
    after = dict(trainer.side.ordered())
    assert all(not torch.equal(after[name], before[name]) for name in before)
    assert max(float((after[name].detach() - before[name]).abs().max()) for name in before) < 2.7e-4
    assert all(torch.equal(tensor, critics[name]) for name, tensor in trainer.critics.named_parameters())
    assert trainer.critic_optimizer.state_dict()["state"] == {}
    assert len(trainer.optimizer.state_dict()["state"]) == len(before)
    # The gradient was clipped to the limit; the reported norm is the one before clipping.
    clipped = math.sqrt(sum(float(tensor.grad.pow(2).sum()) for tensor in after.values()))
    assert clipped == pytest.approx(min(numbers["gradient_norm"], 10.0), rel=1e-4)
    # Rows that never take a gradient stay exactly zero; weight decay keeps a zero at zero.
    for name in ("model.text_stage.symbol_table.weight", "model.text_stage.style_table.weight",
                 "model.frame_stage.style_table.weight", "model.focus_stage.mark_table.weight"):
        assert not after[name][0].any()
    second = plain(trainer.update(batch))
    assert 0.0 <= second["recorded_share"] <= 1.0 and trainer.step == 2
    assert trainer.optimizer.param_groups[0]["lr"] == 1e-3 * 0.5 * 0.5 ** (1 / 100000)


def test_a_tensor_without_gradient_is_left_alone():
    trainer = small_trainer()
    batch = synthetic_batch(trainer.config, styles=False)
    tables = {name: tensor.detach().clone() for name, tensor in trainer.side.ordered() if "style_table" in name}
    trainer.update(batch)
    after = dict(trainer.side.ordered())
    assert len(tables) == 2 and all(torch.equal(after[name], tensor) for name, tensor in tables.items())
    positions = [position for position, (name, _) in enumerate(trainer.side.ordered()) if "style_table" in name]
    assert not set(positions) & set(trainer.optimizer.state_dict()["state"])       # no decay, no counter, no moments

    # A weight of zero leaves the term in the sum: its tensors get a zero gradient and are still decayed.
    trainer = small_trainer("--loss-weights", '{"focus": 0}', "--warmup-steps", "1", "--learning-rate", "0.01")
    scorer = trainer.side.model.focus_stage.scorer_hidden.weight
    before = scorer.detach().clone()
    rate = trainer.rates()[0]
    trainer.update(synthetic_batch(trainer.config))
    assert not scorer.grad.any() and torch.allclose(scorer, before * (1 - rate * 0.01), rtol=0, atol=1e-8)
    assert not torch.equal(scorer, before)


def test_non_finite_gradient():
    trainer = small_trainer()
    batch = synthetic_batch(trainer.config)
    with torch.no_grad():
        trainer.side.model.acoustic_stage.condition_projection.bias[0] = math.nan
    with pytest.raises(RuntimeError):
        trainer.update(batch)
    lazy = small_trainer()
    lazy.tests = False
    with torch.no_grad():
        lazy.side.model.acoustic_stage.condition_projection.bias[0] = math.nan
    assert math.isnan(plain(lazy.update(batch))["gradient_norm"])      # noticed at the next log line instead


def test_update_in_the_adversarial_phase():
    flags = ("--adversarial-from", "0", "--adversarial-fade-in", "1", "--excerpt-samples", "1024",
             "--excerpts-per-row", "2", "--adversarial-share", "0.7")
    trainer = small_trainer(*flags)
    batch = synthetic_batch(trainer.config, frames=[38, 21, 30])
    critics = {name: tensor.detach().clone() for name, tensor in trainer.critics.named_parameters()}
    trace = {}
    result = trainer.update(batch, trace=trace)
    assert list(result) == TERMS + MONITORS + ADVERSARIAL + ["loss", "gradient_norm", "frames_seen", "rows_seen"]
    numbers = plain(result)

    # Excerpts: the same positions in both signals, inside every row.
    assert trace["excerpt_length"] == 1024 and trace["excerpt_starts"].shape == (3, 2)
    index = trace["excerpt_index"]
    assert index.shape == (3, 2048) and bool((index.max(1).values < batch["frames_per_row"] * 64).all())
    assert torch.equal(trace["recorded_excerpts"], batch["waveform"].gather(1, index).view(6, 1024))
    assert torch.equal(trace["generated_excerpts"], trace["outcome"].waveform.detach().gather(1, index).view(6, 1024))

    # The critics moved (all of them), by their own rate without warm-up; their loss is the one before the step.
    assert all(not torch.equal(tensor, critics[name]) for name, tensor in trainer.critics.named_parameters())
    assert len(trainer.critic_optimizer.state_dict()["state"]) == 129
    assert trace["critic_learning_rate"] == 3e-4 and trace["learning_rate"] == pytest.approx(3e-7, rel=1e-12)
    assert all(tensor.requires_grad for tensor in trainer.critics.parameters())

    # The factor gives the adversarial term a fixed share of the reconstruction gradient inside the excerpts.
    assert trace["adversarial_fade_in"] == 1.0
    pull, push = float(trace["reconstruction_gradient_norm"]), float(trace["adversarial_gradient_norm"])
    ratio = numbers["adversarial_factor"] * push / pull
    assert ratio == pytest.approx(0.7, abs=1e-4)
    part = numbers["adversarial"] + 30.0 * numbers["feature_distance"]
    assert float(trace["adversarial_part"]) == pytest.approx(part, rel=1e-5)
    assert numbers["loss"] == pytest.approx(numbers["base_loss"] + numbers["adversarial_factor"] * part, rel=1e-5)
    assert numbers["critic_loss"] > 0 and numbers["adversarial"] > 0 and numbers["feature_distance"] > 0

    # The cap, the fade-in, short rows and given starts.
    capped = small_trainer(*flags, "--adversarial-factor-limit", "0.01")
    assert plain(capped.update(batch))["adversarial_factor"] == pytest.approx(0.01)
    slow = small_trainer("--adversarial-from", "0", "--adversarial-fade-in", "4", "--excerpt-samples", "1024",
                         "--adversarial-share", "0.7")
    trace = {}
    scale = plain(slow.update(batch, trace=trace))["adversarial_factor"]
    assert trace["adversarial_fade_in"] == 0.25
    assert scale * float(trace["adversarial_gradient_norm"]) / float(trace["reconstruction_gradient_norm"]) == \
        pytest.approx(0.7 * 0.25, abs=1e-4)
    wide = small_trainer("--adversarial-from", "0", "--excerpt-samples", "8192", "--excerpts-per-row", "3")
    trace = {}
    starts = torch.tensor([[0, 5, 1088], [0, 0, 0], [576, 1, 2]])
    wide.update(batch, Draws(excerpt_starts=starts), trace=trace)
    assert trace["excerpt_length"] == 21 * 64 and trace["generated_excerpts"].shape == (9, 21 * 64)
    assert torch.equal(trace["excerpt_starts"], starts) and trace["excerpt_index"][0, 2 * 1344].item() == 1088


def test_state_round_trip_repeats_the_next_update():
    flags = ("--adversarial-from", "2", "--excerpt-samples", "1024")
    trainer = small_trainer(*flags)
    trainer.side.train()
    batch = synthetic_batch(trainer.config)
    for _ in range(3):
        trainer.update(batch)
    state = trainer.state()
    assert list(state) == ["config", "step", "recipe", "model_side_tensors", "critic_tensors",
                           "model_side_optimizer_state", "critic_optimizer_state"]
    assert state["step"] == 3 and list(state["model_side_tensors"]) == [name for name, _ in trainer.side.ordered()]
    record = state["model_side_optimizer_state"]["state"][0]
    assert set(record) == {"step", "exp_avg", "exp_avg_sq"} and float(record["step"]) == 3.0
    assert float(state["critic_optimizer_state"]["state"][0]["step"]) == 1.0
    positions = state["model_side_optimizer_state"]["param_groups"][0]["params"]
    assert positions == list(range(len(state["model_side_tensors"])))

    torch.manual_seed(11)
    expected = plain(trainer.update(batch))
    after = {name: tensor.detach().clone() for name, tensor in trainer.side.ordered()}
    # The state is a snapshot: the update that followed did not reach into it.
    assert float(state["model_side_optimizer_state"]["state"][0]["step"]) == 3.0

    other = small_trainer(*flags, seed=5)
    other.side.train()
    other.restore(state)
    assert other.step == 3
    torch.manual_seed(11)
    assert plain(other.update(batch)) == expected
    assert all(torch.equal(tensor, after[name]) for name, tensor in other.side.ordered())
    assert all(torch.equal(a, b) for a, b in zip(other.critics.parameters(), trainer.critics.parameters()))
    # Restoring twice from the same state is harmless: nothing it holds is shared with a trainer.
    other.restore(state)
    torch.manual_seed(11)
    assert plain(other.update(batch)) == expected

    different = Trainer(small_config(voice_names=["Anna"]), recipe_for(*flags))
    with pytest.raises(ValueError, match="do not fit"):
        different.restore(state)


def test_load_tolerantly():
    torch.manual_seed(0)
    old = Trainer(small_config(style_names=[], voiceless_style_names=[], has_focus_word=False), recipe_for())
    stored = {name: tensor.detach().clone() for name, tensor in old.side.ordered()}
    stored["model.gone.weight"] = torch.zeros(2)
    stored["a.gone.bias"] = torch.zeros(2)
    new = Trainer(small_config(voice_names=["Anna", "Borys", "Vira"]), recipe_for())
    fresh = {name: tensor.detach().clone() for name, tensor in new.side.ordered()}
    report = load_tolerantly(new.side, stored)
    assert report == {
        "grown": ["model.text_stage.voice_table.weight", "model.frame_stage.voice_table.weight"],
        "new": ["model.text_stage.style_table.weight", "model.frame_stage.style_table.weight",
                "model.focus_stage.mark_table.weight", "model.focus_stage.scorer_hidden.weight",
                "model.focus_stage.scorer_hidden.bias", "model.focus_stage.scorer_output.weight",
                "model.focus_stage.scorer_output.bias"],
        "dropped": ["a.gone.bias", "model.gone.weight"]}
    now = dict(new.side.ordered())
    for name in report["grown"]:        # the old block is copied, what lies outside keeps its fresh values
        assert torch.equal(now[name][:2], stored[name]) and torch.equal(now[name][2], fresh[name][2])
    for name in report["new"]:
        assert torch.equal(now[name], fresh[name])
    assert all(torch.equal(now[name], stored[name]) for name in now if name not in report["grown"] + report["new"])
    assert not now["model.text_stage.style_table.weight"].any() and not now["model.focus_stage.mark_table.weight"].any()

    smaller = Trainer(small_config(voice_names=["Anna"]), recipe_for())
    with pytest.raises(ValueError, match="voice_table"):
        load_tolerantly(smaller.side, stored)


def test_deadline(tmp_path, monkeypatch):
    from types import SimpleNamespace

    clock = {"wall": 1000.0, "steady": 50.0}
    stand_in = SimpleNamespace(time=lambda: clock["wall"], monotonic=lambda: clock["steady"])
    monkeypatch.setattr(training, "time", stand_in)
    assert Deadline(None, 300).passed() is False
    path = tmp_path / "deadline.json"
    path.write_text(json.dumps({"deadline": 1500.0}))
    deadline = Deadline(path, 300)                  # effective: 1200
    assert deadline.value == 1200.0 and not deadline.passed()
    clock["wall"] = 1200.0
    assert deadline.passed()
    # An extension takes effect, but the file is read again only every thirty seconds.
    path.write_text(json.dumps({"deadline": 2000.0}))
    clock["steady"] = 79.9
    assert deadline.passed()
    clock["steady"] = 80.0
    assert not deadline.passed() and deadline.value == 1700.0
    # A failed re-read keeps the last valid deadline: broken JSON, a missing member, a missing file.
    for broken in ("{", "{}", None):
        path.write_text(broken) if broken is not None else path.unlink()
        clock["steady"] += 30.0
        assert not deadline.passed() and deadline.value == 1700.0
    clock["wall"] = 1700.0
    assert deadline.passed()
    # At the start an unreadable file is an error, and so is a deadline that has passed.
    with pytest.raises(OSError):
        Deadline(path, 300)
    path.write_text(json.dumps({"deadline": 1999.0}))
    with pytest.raises(RuntimeError, match="1999"):
        Deadline(path, 300)
    assert Deadline(path, 0).value == 1999.0


# --- runs on the synthetic recordings of the data tests ----------------------------------------------------------

BASE = dict(ON_RECORDINGS, style_names=[], voiceless_style_names=[])
RUN = ["--device", "cpu", "--frames-per-batch", "260", "--batch-rows-limit", "4", "--adversarial-from", "3",
       "--checkpoint-every", "2", "--milestone-every", "4", "--report-every", "1", "--excerpt-samples", "2048",
       "--warmup-steps", "4", "--recorded-only-steps", "1", "--recorded-fade-steps", "4", "--validation-rows", "3",
       "--loss-weights", '{"loudness_variation": 2}', "--max-parameters", "50000"]


class Project:
    """A place for runs on the annotated corpus: configuration files, side files, the trainer's flags."""

    def __init__(self, folder, corpus, annotations):
        self.folder, self.annotations = folder, annotations
        self.base = {**corpus.config.to_dict(), **BASE, "frame_limit": corpus.config.frame_limit}
        self.side = write_side_files(folder, annotations, Config(**{**self.base, "style_names": ["happy", "whispers"]}))

    def config(self, name="base", **changes):
        path = self.folder / f"{name}.json"
        path.write_text(json.dumps({**self.base, **changes}))
        return str(path)

    def flags(self, output, *more, config=None):
        return ["train", "--train", str(self.annotations / "train.jsonl"), "--validation",
                str(self.annotations / "validation.jsonl"), "--config", config or self.config(),
                "--focus", str(self.side["focus"]), "--output", str(self.folder / output), *RUN, *more]

    def run(self, output, *more, config=None):
        assert cli.main(self.flags(output, *more, config=config)) == 0
        return self.folder / output


def lines(run):
    return [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]


def stored(path):
    return torch.load(path, map_location="cpu", weights_only=True)


@pytest.fixture(scope="module")
def project(corpus, annotations, tmp_path_factory):
    return Project(tmp_path_factory.mktemp("runs"), corpus, annotations)


@pytest.fixture(scope="module")
def whole_run(project):
    """Six updates in one invocation: three before the adversarial start, three after."""
    return project.run("whole", "--steps", "6")


def test_a_run_from_recordings_to_speech(project, whole_run, capsys, tmp_path):
    run = whole_run
    assert sorted(path.name for path in run.iterdir()) == [
        "config.json", "inference.pt", "last.pt", "metrics.jsonl", "recipe.json", "step-00000003.pt",
        "step-00000004.pt"]
    config = json.loads((run / "config.json").read_text())
    assert config == Config.from_dict(json.loads(Path(project.config()).read_text())).to_dict()
    assert "waveform_method" not in config and "style_names" not in config and config["has_focus_word"] is True
    assert (run / "config.json").read_text().startswith('{\n  "sampling_rate_hz": 24000,') \
        and (run / "config.json").read_text().endswith("\n}\n")

    recipe = json.loads((run / "recipe.json").read_text())
    data = open_training_data(Config.from_dict(config), project.annotations / "train.jsonl",
                              project.annotations / "validation.jsonl", focus=project.side["focus"], preload=False)
    assert list(recipe) == RECIPE_KEYS + ["focus", "loss_weights", "started_from", "annotation", "frontend",
                                           "train_utterances", "datasets"]
    assert recipe["focus"] == file_hash(project.side["focus"]) and recipe["adversarial_from"] == 3
    assert recipe["annotation"] == data.train.annotation_fingerprint and recipe["frontend"] == frontend_fingerprint()
    assert recipe["train_utterances"] == len(data.train) == 8
    assert recipe["datasets"] == [data.train.dataset_fingerprint, data.validation.dataset_fingerprint]
    assert recipe["loss_weights"]["loudness_variation"] == 2.0 and (run / "recipe.json").read_text().endswith("\n}\n")

    # One record per update here; saves at 2, 3 (the adversarial start, kept), 4 (kept) and 6 (the end).
    records = lines(run)
    assert [record["step"] for record in records] == [1, 2, 3, 4, 5, 6]
    assert ["validation_timing" in record for record in records] == [False, True, True, True, False, True]
    timing = ["step", "elapsed_seconds", "steps_per_second", "audio_seconds_per_second", "learning_rate"]
    tail = ["loss", "gradient_norm", "frames_seen", "rows_seen"]
    assert list(records[0]) == TERMS + MONITORS + tail + timing
    assert list(records[1]) == TERMS + MONITORS + tail + timing + VALIDATION
    assert list(records[4]) == TERMS + MONITORS + ADVERSARIAL + tail + timing
    assert all(math.isfinite(value) for record in records for value in record.values())
    rates = [learning_rate(step, 3e-4, 4, 100000) for step in range(6)]
    assert [record["learning_rate"] for record in records] == rates
    assert [record["recorded_share"] for record in records[:2]] == [1.0, 1.0]
    assert all(type(record["frames_seen"]) is float and record["frames_seen"] == int(record["frames_seen"])
               for record in records)
    assert all(1 <= record["rows_seen"] <= 4 and record["frames_seen"] <= 260 for record in records)
    assert records[2]["loss"] == pytest.approx(records[2]["base_loss"])
    assert records[3]["loss"] != records[3]["base_loss"]
    assert all(record["steps_per_second"] > 0 and record["audio_seconds_per_second"] > 0 for record in records)
    assert records[0]["audio_seconds_per_second"] == pytest.approx(
        records[0]["frames_seen"] * 256 / 24000 * records[0]["steps_per_second"])

    # Checkpoints: the layout, readable in the restricted mode, and which step each holds.
    last = stored(run / "last.pt")
    assert list(last) == ["format_version", "config", "frontend", "annotation", "step", "datasets", "recipe",
                          "model_side_tensors", "critic_tensors", "model_side_optimizer_state",
                          "critic_optimizer_state", "batch_sampler_state", "cpu_random_state", "cuda_random_states"]
    assert last["format_version"] == 5 and last["step"] == 6 and last["frontend"] == frontend_fingerprint()
    assert last["config"] == config and last["annotation"] == recipe["annotation"]
    assert last["datasets"] == recipe["datasets"]
    assert last["recipe"] == {key: recipe[key] for key in RECIPE_KEYS + ["focus", "loss_weights", "started_from"]}
    assert len(last["critic_tensors"]) == 129 and len(last["critic_optimizer_state"]["state"]) == 129
    assert set(last["batch_sampler_state"]) == {"generator_state", "pending_batches"}
    assert last["cpu_random_state"].dtype == torch.uint8 and last["cuda_random_states"] is None
    assert float(last["critic_optimizer_state"]["state"][0]["step"]) == 3.0
    kept = stored(run / "step-00000003.pt")
    assert kept["step"] == 3 and kept["critic_optimizer_state"]["state"] == {} and list(kept) == list(last)
    assert stored(run / "step-00000004.pt")["step"] == 4
    assert not list(run.glob("*.tmp"))

    # The inference container: the acoustic model alone, under its inference names, at the last saved step.
    container = stored(run / "inference.pt")
    assert list(container) == ["format_version", "config", "step", "frontend", "annotation", "model"]
    assert container["step"] == 6
    assert container["frontend"] == dict(FRONTEND_IDENTITY, fingerprint=frontend_fingerprint())
    names = {name[len("model."):] for name in last["model_side_tensors"] if name.startswith("model.")}
    assert set(container["model"]) == names and len(names) == len(last["model_side_tensors"]) - 2
    assert all(torch.equal(tensor, last["model_side_tensors"]["model." + name])
               for name, tensor in container["model"].items())
    capsys.readouterr()
    assert cli.main(["container", "--checkpoint", str(run / "step-00000004.pt"), "--output",
                     str(tmp_path / "four.pt")]) == 0
    four = stored(tmp_path / "four.pt")
    assert four["step"] == 4 and four["annotation"] == recipe["annotation"] and "step 4" in capsys.readouterr().out
    table = "text_stage.symbol_table.weight"
    assert not torch.equal(four["model"][table], container["model"][table])
    with pytest.raises(ValueError):
        read_training_checkpoint(run / "inference.pt")
    with pytest.raises(ValueError, match="front end"):
        inference_container(dict(last, frontend="0" * 64))

    # The exported model speaks.
    soundfile = pytest.importorskip("soundfile")
    assert cli.main(["speak", "--checkpoint", str(run / "inference.pt"), "--text", "так, так.", "--voice", "Borys",
                     "--output", str(tmp_path / "said.wav")]) == 0
    samples, rate = soundfile.read(str(tmp_path / "said.wav"))
    assert rate == 24000 and len(samples) % 256 == 0 and len(samples) >= 6 * 256 and np.isfinite(samples).all()
    assert np.abs(samples).max() > 1e-4
    model = load_checkpoint(run / "inference.pt")
    assert model.step == 6 and model.config.source_filter and not model.training

    # ... also for the evaluation report, which speaks dataset sentences and compares them with the recordings.
    pytest.importorskip("librosa")
    capsys.readouterr()
    assert cli.main(["evaluate", "--checkpoint", str(run / "inference.pt"), "--annotations", str(project.annotations),
                     "--output", str(tmp_path / "report"), "--label", "trial", "--no-recogniser", "--device", "cpu",
                     "--rows-per-voice", "1", "--new-sentences", "0", "--splits", "validation"]) == 0
    report = json.loads((tmp_path / "report" / "report.json").read_text())
    assert report["step"] == 6 and len(report["samples"]) == 2 and report["inference_parameters"] == 12932
    assert all(sample["generated_seconds"] > 0 and sample["peak"] > 0 for sample in report["samples"])
    assert report["samples"][0]["mel_dtw"] > 0


def test_printed_lines(project, capsys):
    capsys.readouterr()
    run = project.run("printed", "--steps", "2", "--oversample", '{"train-Borys": 3}', "--report-every", "2")
    printed = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert printed[0] == {"oversample": {"train-Borys": 3}, "rows": 8, "added draws": 8}
    assert list(printed[1]) == ["inference_parameters", "training_only_parameters", "train_utterances", "start_step",
                                "branched", "resumed"]
    assert printed[1]["train_utterances"] == 16 and printed[1]["start_step"] == 0
    assert printed[1]["branched"] is False and printed[1]["resumed"] is False
    assert printed[1]["training_only_parameters"] == (16 + 1) * 80 + 2_675_312
    assert printed[1]["inference_parameters"] < 50000
    # Every record is printed as it is written; a window of two updates sums frames and averages the rest.
    assert printed[2:] == lines(run) and len(printed) == 3 and printed[2]["step"] == 2
    assert 2 <= printed[2]["rows_seen"] <= 8 and json.loads((run / "recipe.json").read_text())["oversample"] == {
        "train-Borys": 3}
    assert json.loads((run / "recipe.json").read_text())["train_utterances"] == 16


def test_resumed_run_equals_the_uninterrupted_one(project, whole_run):
    run = project.run("halves", "--steps", "3")
    assert [record["step"] for record in lines(run)] == [1, 2, 3] and stored(run / "last.pt")["step"] == 3
    assert (run / "step-00000003.pt").exists()
    recipe = (run / "recipe.json").read_text()
    # Other limits and intervals are no part of the recipe; these give the saves of the whole run (2, 3, 4, 6).
    again = project.flags("halves", "--steps", "6", "--resume", str(run / "last.pt"), "--time-limit", "99")
    assert cli.main(again) == 0
    assert (run / "recipe.json").read_text() == recipe
    whole, halves = stored(whole_run / "last.pt"), stored(run / "last.pt")
    assert halves["step"] == 6
    for part in ("model_side_tensors", "critic_tensors"):
        assert all(torch.equal(tensor, halves[part][name]) for name, tensor in whole[part].items())
    for part in ("model_side_optimizer_state", "critic_optimizer_state"):
        for position, record in whole[part]["state"].items():
            assert all(torch.equal(value, halves[part]["state"][position][key]) for key, value in record.items())
    assert torch.equal(whole["cpu_random_state"], halves["cpu_random_state"])
    assert whole["batch_sampler_state"]["pending_batches"] == halves["batch_sampler_state"]["pending_batches"]
    assert torch.equal(whole["batch_sampler_state"]["generator_state"],
                       halves["batch_sampler_state"]["generator_state"])
    steady = [key for key in lines(whole_run)[5] if "second" not in key]
    for ours, theirs in zip(lines(run), lines(whole_run)):          # the log continues the same file
        assert {key: ours.get(key) for key in steady} == {key: theirs.get(key) for key in steady}
    assert all(torch.equal(tensor, stored(whole_run / "inference.pt")["model"][name])
               for name, tensor in stored(run / "inference.pt")["model"].items())


def test_what_a_resumed_run_must_keep(project, whole_run, tmp_path):
    last = str(whole_run / "last.pt")

    def refused(*more, error=ValueError, match=None, **changes):
        with pytest.raises(error, match=match):
            cli.main(project.flags("whole", "--steps", "9", "--resume", last, *more, **changes))

    refused("--adversarial-share", "0.5", match="adversarial_share")
    refused("--loss-weights", '{"loudness_variation": 1}', match="loss_weights")
    refused("--seed", "7", match="seed")
    refused("--keep-recorded-voicing", match="vowels_forced_voiced")
    refused("--oversample", '{"train": 2}', match="oversample")
    refused(config=project.config("wider", timing_width=14), match="configuration")
    with pytest.raises(ValueError, match="leaves nothing"):
        cli.main(project.flags("whole", "--steps", "6", "--resume", last))
    with pytest.raises(FileExistsError):
        cli.main(project.flags("whole", "--steps", "9"))
    with pytest.raises(ValueError, match="training checkpoint"):
        cli.main(project.flags("whole", "--steps", "9", "--resume", str(whole_run / "inference.pt")))

    # Other data, another annotation, another front end: by their fingerprints.
    checkpoint = stored(last)
    config = Config.from_dict(checkpoint["config"])
    data = open_training_data(config, project.annotations / "train.jsonl", project.annotations / "validation.jsonl",
                              focus=project.side["focus"], preload=False)

    def trainer():
        return Trainer(config, dict(checkpoint["recipe"]))

    for change, match in ((dict(datasets=["0" * 64, checkpoint["datasets"][1]]), "data or the recipe"),
                          (dict(annotation="other"), "--other-data"), (dict(frontend="1" * 64), "--other-data")):
        with pytest.raises(ValueError, match=match):
            resume(trainer(), data, {**checkpoint, **change})
    earlier = "62832b0f83e6fc0da311bb152a930384ac4d8ac1092c98910fa406d771c3465a"   # the other known fingerprint
    resumed = trainer()
    resume(resumed, data, {**checkpoint, "frontend": earlier})
    assert resumed.step == 6 and data.sampler.pending == checkpoint["batch_sampler_state"]["pending_batches"]
    assert torch.equal(torch.get_rng_state(), checkpoint["cpu_random_state"])
    assert training_checkpoint(resumed, data)["batch_sampler_state"]["pending_batches"] == data.sampler.pending
    assert list((whole_run).glob("*.tmp")) == [] and stored(last)["step"] == 6     # nothing was touched


def test_time_limits(project, tmp_path):
    # The wall-time cap: the update that crosses it is saved, and the command ends without an error.
    run = project.run("capped", "--steps", "50", "--time-limit", "1e-9", "--checkpoint-every", "40")
    assert [record["step"] for record in lines(run)] == [1] and "validation_timing" in lines(run)[0]
    assert stored(run / "last.pt")["step"] == 1 and not list(run.glob("step-*"))
    # The stop file is looked at after every update, by existence alone.
    stop = tmp_path / "stop"
    stop.write_text("")
    assert cli.main(project.flags("capped", "--steps", "50", "--resume", str(run / "last.pt"), "--halt-file",
                                  str(stop), "--lazy-read", "--lazy-checks", "--compile")) == 0
    assert [record["step"] for record in lines(run)] == [1, 2] and stored(run / "last.pt")["step"] == 2
    # A deadline: one that has passed refuses to start, one that passes during the run ends it like the cap.
    deadline = tmp_path / "deadline.json"
    deadline.write_text(json.dumps({"deadline": 1000.0}))
    with pytest.raises(RuntimeError, match="deadline"):
        cli.main(project.flags("late", "--steps", "5", "--budget-file", str(deadline)))
    assert not (project.folder / "late").exists()
    import time
    deadline.write_text(json.dumps({"deadline": time.time() + 3601.5}))       # a second and a half from now
    run = project.run("deadline", "--steps", "5000", "--budget-file", str(deadline), "--budget-margin", "3600",
                      "--time-limit", "60", "--report-every", "5000")
    assert lines(run)[-1]["elapsed_seconds"] < 30         # long before the cap and the last step
    assert stored(run / "last.pt")["step"] == lines(run)[-1]["step"] < 100


def test_start_up_refusals(project, tmp_path):
    def refused(output, *more, error=ValueError, match=None, **changes):
        with pytest.raises(error, match=match):
            cli.main(project.flags(output, "--steps", "2", *more, **changes))
        assert not (project.folder / output).exists()          # nothing is written before the run is sound

    refused("no", config=project.config("neural", waveform_method="neural"), match="source-filter")
    refused("no", "--max-parameters", "1000", match="max-parameters")
    refused("no", "--styles", str(project.side["styles"]), match="--styles")
    refused("no", config=project.config("styled", style_names=["happy", "whispers"]), match="--styles")
    refused("no", config=project.config("odd", source_filter_harmonic_fft=500), match="source_filter")
    refused("no", "--start-from", str(tmp_path / "absent.pt"), error=FileNotFoundError)
    flags = project.flags("no", "--steps", "2")
    flags[flags.index("--validation") + 1] = flags[flags.index("--train") + 1]
    with pytest.raises(ValueError, match="also occur"):
        cli.main(flags)


def test_validation_pass(project, whole_run):
    checkpoint = stored(whole_run / "last.pt")
    config = Config.from_dict(checkpoint["config"])
    data = open_training_data(config, project.annotations / "train.jsonl", project.annotations / "validation.jsonl",
                              focus=project.side["focus"], preload=False)
    trainer = Trainer(config, checkpoint["recipe"])
    trainer.restore(checkpoint)
    side, weights = trainer.side, checkpoint["recipe"]["loss_weights"]
    rows = [3, 0, 2, 1]
    data.validation.warm_up(rows)       # as the trainer does: later reads are the cached, half-precision ones
    torch.manual_seed(1)
    values = validate(side, data.validation, rows, weights, group=3)
    assert list(values) == VALIDATION and side.training         # back in training mode afterwards

    # The same by hand: shortest first, groups of three, each group twice, weighted by its size.
    from liltts.batching import assemble
    from liltts.objective import training_losses

    order = sorted(rows, key=data.validation.frames.__getitem__)
    assert [data.validation.frames[index] for index in order] == sorted(data.validation.frames)
    torch.manual_seed(1)
    side.eval()
    sums = dict.fromkeys(VALIDATION, 0.0)
    with torch.no_grad():
        for group in (order[:3], order[3:]):
            batch = assemble([data.validation[index] for index in group])
            forced = training_losses(side, batch, 1.0, weights, random_phase=False).values
            free = training_losses(side, batch, 0.0, weights, random_phase=False).values
            assert float(forced["recorded_share"]) == 1.0 and float(free["recorded_share"]) == 0.0
            taken = {"given_prosody_mel_bands": forced["mel_bands"], "given_prosody_spectrum": forced["spectrum"],
                     "predicted_mel_bands": free["mel_bands"], "predicted_spectrum": free["spectrum"],
                     "timing": free["timing"]}
            for key in VALIDATION:
                name = key[len("validation_"):]
                sums[key] += float(taken[name] if name in taken else free[name]) * len(group)
    assert values == pytest.approx({key: value / 4 for key, value in sums.items()}, rel=1e-6)

    # The noise of the waveform stage is drawn anew: spectral numbers move, the others do not.
    side.train()
    again = validate(side, data.validation, rows, weights, group=3)
    spectral = [key for key in VALIDATION if key.endswith(("mel_bands", "spectrum"))]
    assert all(again[key] != values[key] for key in spectral)
    assert all(again[key] == values[key] for key in VALIDATION if key not in spectral)
    # Other groups give close, not equal, numbers; a model without the focus stage has no focus accuracy.
    single = validate(side, data.validation, rows, weights, group=1)
    assert single["validation_timing"] == pytest.approx(values["validation_timing"], rel=0.5)
    assert single["validation_timing"] != values["validation_timing"]
    # In the log the pass used the trainer's fixed subset of three rows.
    assert len(data.validation) == 4 and lines(whole_run)[-1]["validation_timing"] > 0


def test_new_run_from_a_checkpoint_with_a_new_voice_and_new_style_tables(project, whole_run, capsys):
    grown = project.config("grown", voice_names=["Anna", "Borys", "Vira"], style_names=["happy", "whispers"],
                           voiceless_style_names=["whispers"])
    more = ["--styles", str(project.side["styles"]), "--strengths", str(project.side["strengths"])]
    capsys.readouterr()
    # From the kept checkpoint of the adversarial start: step 3 is not beyond it, so the critics start fresh.
    run = project.run("branched", "--steps", "5", "--start-from", str(whole_run / "step-00000003.pt"),
                      "--new-voices-from", " Borys ", "--adversarial-share", "0.5", *more, config=grown)
    start = json.loads(capsys.readouterr().out.splitlines()[0])
    assert start["start_step"] == 3 and start["branched"] is True and start["resumed"] is False
    origin = stored(whole_run / "step-00000003.pt")
    recipe = json.loads((run / "recipe.json").read_text())
    record = recipe["started_from"]
    assert list(record) == ["step", "recipe", "datasets", "loaded"] and record["step"] == 3
    assert record["recipe"] == origin["recipe"] and record["datasets"] == origin["datasets"]
    assert record["loaded"] == {
        "grown": ["model.text_stage.voice_table.weight", "model.frame_stage.voice_table.weight"],
        "new": ["model.text_stage.style_table.weight", "model.frame_stage.style_table.weight"],
        "dropped": [], "new_voices": {"names": ["Vira"], "from": " Borys "}, "critics": False, "optimizer": False}
    assert recipe["adversarial_share"] == 0.5 and record["recipe"]["adversarial_share"] == 0.7 and "styles" in recipe

    # The run starts exactly at the adversarial start, so its first state is kept before any update: the old
    # voices and everything else as they were, the new voice a copy of its donor, the style tables empty.
    first = stored(run / "step-00000003.pt")
    assert first["step"] == 3 and first["recipe"] == {key: recipe[key] for key in first["recipe"]}
    assert first["model_side_optimizer_state"]["state"] == {} and first["critic_optimizer_state"]["state"] == {}
    old, new = origin["model_side_tensors"], first["model_side_tensors"]
    for name in record["loaded"]["grown"]:
        assert torch.equal(new[name][:2], old[name]) and torch.equal(new[name][2], old[name][1])
    assert all(not new[name].any() and new[name].shape == (3, 16) for name in record["loaded"]["new"])
    assert all(torch.equal(tensor, new[name]) for name, tensor in old.items() if "voice_table" not in name)
    assert not all(torch.equal(tensor, origin["critic_tensors"][name])
                   for name, tensor in first["critic_tensors"].items())

    # The step counter goes on, the warm-up restarts there, the other schedules do not.
    records = lines(run)
    assert [record["step"] for record in records] == [4, 5]
    rates = [learning_rate(step, 3e-4, 4, 100000, 3) for step in (3, 4)]
    assert [record["learning_rate"] for record in records] == rates
    assert records[0]["learning_rate"] == pytest.approx(3e-4 / 4, rel=1e-4) and "adversarial_factor" in records[0]
    last = stored(run / "last.pt")
    assert last["step"] == 5 and last["recipe"]["started_from"] == record
    assert bool(last["model_side_tensors"]["model.text_stage.style_table.weight"][1:].any())
    assert not last["model_side_tensors"]["model.text_stage.style_table.weight"][0].any()

    # Continuing the new run needs none of the three flags: the history comes from its checkpoint.
    assert cli.main(project.flags("branched", "--steps", "6", "--resume", str(run / "last.pt"),
                                  "--adversarial-share", "0.5", *more, config=grown)) == 0
    assert json.loads((run / "recipe.json").read_text())["started_from"] == record
    assert lines(run)[-1]["learning_rate"] == learning_rate(5, 3e-4, 4, 100000, 3)
    # ... and a second generation records the chain.
    capsys.readouterr()
    again = project.run("again", "--steps", "7", "--start-from", str(run / "last.pt"), *more, config=grown)
    chain = json.loads((again / "recipe.json").read_text())["started_from"]
    assert chain["step"] == 6 and chain["recipe"]["started_from"] == record
    # Same model, trained critics (step 6 is beyond the old start 3): everything is carried over.
    assert chain["loaded"] == {"grown": [], "new": [], "dropped": [], "critics": True, "optimizer": True}
    assert not (again / "step-00000006.pt").exists()


def test_branching_rules(project, whole_run):
    checkpoint = stored(whole_run / "last.pt")
    old = checkpoint["config"]

    def attempt(other_data=False, donors=None, checkpoint=checkpoint, focus=True, **changes):
        config = Config.from_dict({**old, **changes})
        files = dict(focus=project.side["focus"]) if focus else {}
        if config.style_names:
            files["styles"] = project.side["styles"]
        data = open_training_data(config, project.annotations / "train.jsonl",
                                  project.annotations / "validation.jsonl", preload=False, **files)
        torch.manual_seed(0)
        trainer = Trainer(config, recipe_for("--adversarial-from", "3"))
        branch(trainer, data, checkpoint, other_data, donors)
        return trainer

    # The same model: tensors, both optimiser states and the step, but a fresh recipe that records the origin.
    same = attempt()
    record = same.recipe["started_from"]
    assert same.step == 6 and same.started_at == 6 and record["loaded"] == {
        "grown": [], "new": [], "dropped": [], "critics": True, "optimizer": True}
    assert all(torch.equal(tensor, checkpoint["model_side_tensors"][name]) for name, tensor in same.side.ordered())
    assert all(torch.equal(tensor, checkpoint["critic_tensors"][name])
               for name, tensor in same.critics.named_parameters())
    assert float(same.optimizer.state_dict()["state"][0]["step"]) == 6.0
    assert float(same.critic_optimizer.state_dict()["state"][0]["step"]) == 3.0
    assert same.rates() == (learning_rate(6, 3e-4, 1000, 100000, 6), learning_rate(6, 3e-4, 1, 100000))

    # Two new voices: no donor is the mean of the old voices, one donor serves all, two are taken in turn.
    names = ["Anna", "Borys", "Vira", "Hanna"]
    tables = [name for name in checkpoint["model_side_tensors"] if "voice_table" in name]
    assert len(tables) == 2
    cases = ((None, None, "average"), ("Anna", (0, 0), "Anna"), ("Borys,Anna", (1, 0), "Borys,Anna"))
    for donors, rows, label in cases:
        trainer = attempt(donors=donors, voice_names=names)
        loaded = trainer.recipe["started_from"]["loaded"]
        assert loaded["new_voices"] == {"names": ["Vira", "Hanna"], "from": label} and loaded["grown"] == tables
        assert loaded["optimizer"] is False and loaded["critics"] is True
        assert list(loaded) == ["grown", "new", "dropped", "new_voices", "critics", "optimizer"]
        now = dict(trainer.side.ordered())
        for name in tables:
            former = checkpoint["model_side_tensors"][name]
            expected = [former.mean(0)] * 2 if rows is None else [former[row] for row in rows]
            assert torch.equal(now[name][:2], former)
            assert torch.allclose(now[name][2], expected[0], atol=1e-7)
            assert torch.allclose(now[name][3], expected[1], atol=1e-7)
        assert trainer.optimizer.state_dict()["state"] == {}
    for donors in ("Vira", "Anna,Borys,Anna", "Anna,", ""):
        with pytest.raises(ValueError, match="new-voices-from"):
            attempt(donors=donors, voice_names=names)
    assert "new_voices" not in attempt(donors="nobody").recipe["started_from"]["loaded"]     # no voice was added

    # What a new run may not change.
    for changes in (dict(voice_names=["Borys", "Anna"]), dict(voice_names=["Anna", "Vira", "Borys"]),
                    dict(timing_width=14), dict(voice_names=["Vira", "Anna", "Borys"]), dict(dropout_rate=0.2)):
        with pytest.raises(ValueError, match="may only add"):
            attempt(**changes)
    with pytest.raises(ValueError, match="may only add"):
        attempt(has_focus_word=False, focus=False)
    styled = dict(checkpoint, config={**old, "style_names": ["happy"]})
    with pytest.raises(ValueError, match="may only add"):
        attempt(checkpoint=styled, style_names=["whispers", "happy"])
    # Styles after the old ones are fine, and the voiceless ones may differ freely.
    tables = {name: torch.zeros(2, 16) for name in ("model.text_stage.style_table.weight",
                                                    "model.frame_stage.style_table.weight")}
    styled["model_side_tensors"] = {**checkpoint["model_side_tensors"], **tables}
    loaded = attempt(checkpoint=styled, style_names=["happy", "whispers"], voiceless_style_names=["whispers"]) \
        .recipe["started_from"]["loaded"]
    assert loaded["grown"] == list(tables) and loaded["new"] == [] and loaded["optimizer"] is False

    # Other annotations or another front end need --other-data, which records where the checkpoint came from.
    foreign = dict(checkpoint, annotation="another", frontend="f" * 64)
    with pytest.raises(ValueError, match="--other-data"):
        attempt(checkpoint=foreign)
    record = attempt(other_data=True, checkpoint=foreign).recipe["started_from"]
    assert list(record) == ["step", "recipe", "datasets", "loaded", "frontend", "annotation"]
    assert record["frontend"] == "f" * 64 and record["annotation"] == "another"
    # Critics that were never trained are not carried: the step must lie beyond the old adversarial start.
    untrained = attempt(checkpoint=dict(checkpoint, recipe=dict(checkpoint["recipe"], adversarial_from=6)))
    assert untrained.recipe["started_from"]["loaded"]["critics"] is False
    assert untrained.critic_optimizer.state_dict()["state"] == {}
    assert not torch.equal(next(untrained.critics.parameters()), next(iter(checkpoint["critic_tensors"].values())))
    with pytest.raises(ValueError):
        read_training_checkpoint(whole_run / "inference.pt")
