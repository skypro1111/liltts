import math

import pytest
import torch

from conftest import ids_of
from trainkit import SENTENCES, lively, model_side, small_config, synthetic_batch, words_of
from liltts.config import Config
from liltts.network import TooManyFrames, frame_counts
from liltts.objective import (DEFAULT_WEIGHTS, TERMS, Draws, ModelSide, focus_word_loss, row_spread, training_losses,
                             weighted_mean, windowed_spread)
from liltts.text import CLOSING_IDS, SOUNDING_IDS

FROZEN = ("model.text_stage.symbol_table.weight", "model.text_stage.style_table.weight",
          "model.frame_stage.style_table.weight", "model.focus_stage.mark_table.weight")
MONITORS = ["base_loss", "recorded_share", "focus_accuracy", "pitch_miss_semitones", "pitch_variation_ratio",
            "loudness_variation_ratio", "voiced_flag_accuracy", "pause_presence_accuracy", "pause_frames_ratio",
            "total_frames_ratio", "total_frames_miss"]


def bce(logit, target):
    return max(logit, 0.0) - logit * target + math.log1p(math.exp(-abs(logit)))


# --- the pieces, on numbers small enough to check by hand ---------------------------------------------

def test_weighted_mean():
    values, weights = torch.tensor([[1.0, 2.0], [3.0, 10.0]]), torch.tensor([[1.0, 1.0], [0.5, 0.0]])
    assert float(weighted_mean(values, weights)) == pytest.approx((1 + 2 + 1.5) / 2.5)
    # The sum of the weights is floored at 1: an empty selection gives 0, a light one is not blown up.
    assert float(weighted_mean(values, torch.zeros(2, 2))) == 0.0
    assert float(weighted_mean(values, torch.tensor([[0.0, 0.25], [0.0, 0.0]]))) == pytest.approx(0.5)


def test_row_spread():
    values = torch.tensor([[1.0, 3.0, 100.0, 5.0], [2.0, 2.0, 2.0, 2.0], [7.0, 8.0, 9.0, 1.0]])
    chosen = torch.tensor([[1.0, 1.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]])
    spread = row_spread(values, chosen)
    assert float(spread[0]) == pytest.approx(math.sqrt(8 / 3 + 1e-8))      # mean 3, squares 4 + 0 + 4
    assert float(spread[1]) == pytest.approx(1e-4) and float(spread[2]) == pytest.approx(1e-4)


def test_windowed_spread():
    torch.manual_seed(0)
    predicted, recorded = torch.randn(2, 30), torch.randn(2, 30)
    frame_mask = torch.arange(30).unsqueeze(0) < torch.tensor([[30], [14]])
    error, ratio = windowed_spread(predicted, recorded, frame_mask)

    def deviations(values, row, length, real):
        return [math.sqrt(float(values[row, a:a + length].var(unbiased=False)) + 1e-4)
                for a in range(30 - length + 1) if a + length <= real]

    errors, ratios = [], []
    for length in (11, 25):
        ours = deviations(predicted, 0, length, 30) + deviations(predicted, 1, length, 14)
        theirs = deviations(recorded, 0, length, 30) + deviations(recorded, 1, length, 14)
        assert len(ours) == {11: 20 + 4, 25: 6}[length]        # only windows that lie wholly inside a row
        errors.append(sum(abs(a - b) for a, b in zip(ours, theirs)) / len(ours))
        ratios.append((sum(ours) / len(ours)) / (sum(theirs) / len(theirs)))
    assert float(error) == pytest.approx(sum(errors) / 2, rel=1e-5)
    assert float(ratio) == pytest.approx(sum(ratios) / 2, rel=1e-5)

    # A batch shorter than a window leaves that window out; shorter than both gives zeros.
    short_error, _ = windowed_spread(predicted[:, :20], recorded[:, :20], frame_mask[:, :20])
    ours, theirs = deviations(predicted[:, :20], 0, 11, 20), deviations(recorded[:, :20], 0, 11, 20)
    more = deviations(predicted[:, :20], 1, 11, 14), deviations(recorded[:, :20], 1, 11, 14)
    pairs = list(zip(ours[:10] + more[0], theirs[:10] + more[1]))
    assert float(short_error) == pytest.approx(sum(abs(a - b) for a, b in pairs) / len(pairs), rel=1e-5)
    nothing = windowed_spread(predicted[:, :10], recorded[:, :10], frame_mask[:, :10])
    assert float(nothing[0]) == 0.0 and float(nothing[1]) == 0.0
    # A constant against a constant: equal deviations, ratio 1 (the floor under the root keeps both finite).
    flat = windowed_spread(torch.ones(1, 12), torch.zeros(1, 12), torch.ones(1, 12, dtype=torch.bool))
    assert float(flat[0]) == 0.0 and float(flat[1]) == pytest.approx(1.0)


def focus_by_hand(scores, marks, ids, length):
    """The focus-word loss of one row with explicit loops: (cross-entropies, hits)."""
    _, sentences = words_of(ids[:length])
    entropies, hits = [], []
    for words in sentences:
        marked = [number for number, (first, _) in enumerate(words) if marks[first]]
        if len(words) < 2 or len(marked) != 1:
            continue
        values = [sum(scores[first:stop]) / (stop - first) for first, stop in words]
        entropies.append(math.log(sum(math.exp(value) for value in values)) - values[marked[0]])
        hits.append(values[marked[0]] >= max(values) - 1e-6)
    return entropies, hits


def test_focus_word_loss():
    torch.manual_seed(0)
    rows = [ids_of(sentence) for sentence in SENTENCES] + [
        ids_of("<bos> t ɑ k . . <sp> n u <sp> t ɑ k ! t ɑ <unk> <eos> p r ɪ"),      # the tail is padding
        ids_of("<bos> , <eos>")]
    lengths = [len(row) for row in rows]
    lengths[3] -= 3
    longest = max(len(row) for row in rows)
    ids = torch.tensor([row + [0] * (longest - len(row)) for row in rows])
    mask = torch.arange(longest).unsqueeze(0) < torch.tensor(lengths).unsqueeze(1)
    sounding = torch.tensor([[n in SOUNDING_IDS for n in row] for row in ids.tolist()])
    closing = torch.tensor([[n in CLOSING_IDS for n in row] for row in ids.tolist()])
    scores = torch.randn(len(rows), longest, requires_grad=True)

    marks = torch.zeros_like(ids)
    marks[0, 1:7] = 1           # row 0, first sentence (two words up to the "!"): its first word
    marks[0, 19:21] = 1         # row 0, second sentence: its second word ("t ɪ")
    marks[1, 1:4] = 1           # a one-word sentence never counts
    marks[2, 10:16] = 1         # row 2, first sentence: its third word
    marks[2, 18:24] = marks[2, 25:28] = 1      # two marked words: the sentence does not count
    marks[3, 7] = 1             # a mark on a word's first symbol is what makes it marked ("n u")
    marks[3, 18] = 5            # a mark in the padding is not seen, nor is the word there
    words, sentences = words_of(rows[0])
    assert sentences == [[(1, 7), (9, 13)], [(15, 18), (19, 21)]] and words == sentences[0] + sentences[1]
    # A closing mark with no word before it closes nothing; words left at the end form a last sentence.
    assert words_of(rows[3][:lengths[3]])[1] == [[(1, 4)], [(7, 9), (10, 13)], [(14, 17)]]

    loss, accuracy = focus_word_loss(scores, marks, sounding, closing, mask)
    entropies, hits = [], []
    for row in range(len(rows)):
        got = focus_by_hand(scores[row].tolist(), marks[row].tolist(), ids[row].tolist(), lengths[row])
        entropies += got[0]
        hits += got[1]
    assert len(entropies) == 4          # both sentences of row 0, the first of row 2, the second of row 3
    assert float(loss.detach()) == pytest.approx(sum(entropies) / 4, rel=1e-5)
    assert float(accuracy) == pytest.approx(sum(hits) / 4)

    # The gradient is that of a cross-entropy over the words: softmax minus the target, spread over each
    # word's symbols, and the batch value is the mean over the four sentences.
    loss.backward()
    values = [float(scores.detach()[0, a:b].mean()) for a, b in ((15, 18), (19, 21))]
    chosen = math.exp(values[0]) / (math.exp(values[0]) + math.exp(values[1]))
    assert torch.allclose(scores.grad[0, 15:18], torch.full((3,), chosen / 3 / 4), atol=1e-6)
    assert torch.allclose(scores.grad[0, 19:21], torch.full((2,), -chosen / 2 / 4), atol=1e-6)
    assert not scores.grad[0, [0, 7, 8, 13, 14, 18, 21, 22]].any()      # symbols outside words
    assert not scores.grad[1].any() and not scores.grad[4].any() and not scores.grad[3, 14:].any()
    assert not scores.grad[2, 17:].any()                                # the sentence with two marked words

    # Hand numbers: two words with means 0 and ln 3, the second one marked.
    sounding = torch.tensor([[True, False, True, True]])
    simple = torch.tensor([[0.0, 9.0, math.log(3.0) + 1.0, math.log(3.0) - 1.0]])
    everything = torch.ones(1, 4, dtype=torch.bool)
    loss, accuracy = focus_word_loss(simple, torch.tensor([[0, 0, 1, 0]]), sounding, ~everything, everything)
    assert float(loss) == pytest.approx(math.log(4.0) - math.log(3.0)) and float(accuracy) == 1.0
    loss, accuracy = focus_word_loss(simple, torch.tensor([[1, 0, 0, 0]]), sounding, ~everything, everything)
    assert float(loss) == pytest.approx(math.log(4.0)) and float(accuracy) == 0.0
    # Nothing counts: zero, with a zero gradient.
    lonely = simple.clone().requires_grad_()
    loss, accuracy = focus_word_loss(lonely, torch.tensor([[0, 0, 0, 0]]), sounding, ~everything, everything)
    loss.backward()
    assert float(loss) == 0.0 and float(accuracy) == 0.0 and not lonely.grad.any()
    huge = focus_word_loss(1000.0 * simple, torch.tensor([[0, 0, 1, 0]]), sounding, ~everything, everything)[0]
    assert bool(torch.isfinite(huge))


# --- the whole forward pass ---------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def side():
    return model_side()


@pytest.fixture(scope="module")
def batch(side):
    return synthetic_batch(side.model.config, frames=[38, 21, 30])


def test_terms_follow_their_formulas(side, batch):
    weights = {**DEFAULT_WEIGHTS, "loudness_variation": 2.0}
    reliable = batch["pitch_reliable"].clone()
    reliable[1, 8:] = 0.0       # the second row keeps too few trusted frames for the pitch spread
    batch = {**batch, "pitch_reliable": reliable}
    torch.manual_seed(5)
    outcome = training_losses(side, batch, 0.5, weights)
    values, states, config = outcome.values, outcome.states, side.model.config
    assert list(values) == list(TERMS) + MONITORS
    assert outcome.waveform.shape == (3, 38 * 64) and outcome.waveform.requires_grad
    assert not outcome.waveform[1, 21 * 64:].any() and states.frames.tolist() == [38, 21, 30]

    timing, prosody = states.timing.detach(), states.prosody.detach()
    ids, counts, recorded = batch["symbol_ids"], batch["frame_counts"], batch["prosody_frames"]
    lengths = batch["symbols_per_row"].tolist()
    frames = batch["frames_per_row"].tolist()

    # Timing and pause: over the symbols of all rows together.
    squares, pauses, pause_hits = [], [], []
    for row in range(3):
        for n in range(lengths[row]):
            count = int(counts[row, n])
            if count > 0:
                squares.append((float(timing[row, n, 0]) - math.log(1 + count)) ** 2)
            if int(ids[row, n]) not in SOUNDING_IDS:
                pauses.append(bce(float(timing[row, n, 1]), float(count > 0)))
                pause_hits.append((float(timing[row, n, 1]) > 0) == (count > 0))
    assert float(values["timing"]) == pytest.approx(sum(squares) / len(squares), rel=1e-5)
    assert float(values["pause_presence"]) == pytest.approx(sum(pauses) / len(pauses), rel=1e-5)
    assert float(values["pause_presence_accuracy"]) == pytest.approx(sum(pause_hits) / len(pause_hits))

    # Prosody: over the real frames; unreliable pitch weighs a tenth, and the weights are the denominator.
    pitch, pitch_weight, voicing, energy, agree, trusted_error, trusted = 0.0, 0.0, [], [], [], 0.0, 0.0
    for row in range(3):
        for f in range(frames[row]):
            weight = 1.0 if reliable[row, f] else 0.1
            error = abs(float(prosody[row, f, 0]) - float(recorded[row, f, 0]))
            pitch, pitch_weight = pitch + weight * error, pitch_weight + weight
            voicing.append(bce(float(prosody[row, f, 1]), float(recorded[row, f, 1])))
            energy.append(abs(float(prosody[row, f, 2]) - float(recorded[row, f, 2])))
            agree.append((float(prosody[row, f, 1]) > 0) == (float(recorded[row, f, 1]) != 0))
            if recorded[row, f, 1] and reliable[row, f]:
                trusted_error, trusted = trusted_error + error, trusted + 1
    assert float(values["pitch_contour"]) == pytest.approx(pitch / pitch_weight, rel=1e-5)
    assert float(values["voiced_flag"]) == pytest.approx(sum(voicing) / len(voicing), rel=1e-5)
    assert float(values["loudness"]) == pytest.approx(sum(energy) / len(energy), rel=1e-5)
    assert float(values["voiced_flag_accuracy"]) == pytest.approx(sum(agree) / len(agree))
    assert float(values["pitch_miss_semitones"]) == pytest.approx(12 / math.log(2) * trusted_error / trusted, rel=1e-5)

    # Pitch spread: per row over its voiced reliable frames, rows with fewer than ten such frames left out.
    differences, ratios = [], []
    for row in range(3):
        chosen = [f for f in range(frames[row]) if recorded[row, f, 1] and reliable[row, f]]
        if len(chosen) < 10:
            continue
        ours, theirs = (math.sqrt(float(values_[row, chosen, 0].var(unbiased=False)) + 1e-8)
                        for values_ in (prosody, recorded))
        differences.append(abs(ours - theirs))
        ratios.append(ours / max(theirs, 1e-3))
    assert len(differences) == 2
    assert float(values["pitch_variation"]) == pytest.approx(sum(differences) / len(differences), rel=1e-4)
    assert float(values["pitch_variation_ratio"]) == pytest.approx(sum(ratios) / len(ratios), rel=1e-4)

    # The read-out of mel frames against the scaled recording, bands first, then real frames.
    target = (batch["mel_frames"] - config.training_mel_offset) / config.training_mel_divisor
    auxiliary = side.auxiliary_mel_readout(states.acoustic_states).detach()
    per_frame = [float((auxiliary[row, f] - target[row, f]).abs().mean())
                 for row in range(3) for f in range(frames[row])]
    assert float(values["auxiliary_mel"]) == pytest.approx(sum(per_frame) / len(per_frame), rel=1e-5)
    assert float(values["spectrum"]) == pytest.approx(float(sum(outcome.spectrum_by_resolution)) / 3, rel=1e-6)

    # The total, the reconstruction part, and the monitors that look at whole rows.
    total = sum(weights.get(key, 1.0) * float(values[key]) for key in TERMS)
    assert float(outcome.loss) == pytest.approx(total, rel=1e-5) == pytest.approx(float(values["base_loss"]), rel=1e-5)
    part = 2 * float(values["spectrum"]) + 10 * float(values["mel_bands"])
    assert float(outcome.reconstruction) == pytest.approx(part, rel=1e-5)
    assert float(values["recorded_share"]) == pytest.approx(float(states.recorded.float().mean()))
    free = frame_counts(side.model.timing_stage(states.symbol_states, states.mask), side.model.sounding[ids], 1.0,
                        states.mask)       # the inference prediction, since this is evaluation mode
    pause_capable = states.mask & ~side.model.sounding[ids]
    assert float(values["pause_frames_ratio"]) == pytest.approx(
        float(free[pause_capable].sum()) / max(float(counts[pause_capable].sum()), 1.0))
    rows = [float(free[row].sum()) / frames[row] for row in range(3)]
    assert float(values["total_frames_ratio"]) == pytest.approx(sum(rows) / 3, rel=1e-5)
    assert float(values["total_frames_miss"]) == pytest.approx(sum(abs(row - 1) for row in rows) / 3, rel=1e-4)


def test_conditioning_is_chosen_per_row(side, batch):
    recorded, weights = batch["prosody_frames"], DEFAULT_WEIGHTS
    mixed = training_losses(side, batch, 0.5, weights, draws=Draws(recorded=torch.tensor([True, False, True])))
    states = mixed.states
    assert torch.equal(states.condition[0], recorded[0]) and torch.equal(states.condition[2], recorded[2])
    prediction = states.prosody[1].detach()
    assert torch.equal(states.condition[1, :, 0], prediction[:, 0].clamp(-2.0, 1.5))
    assert torch.equal(states.condition[1, :, 1], (prediction[:, 1] > 0).float())
    assert torch.equal(states.condition[1, :, 2], prediction[:, 2].clamp(-4.5, 3.0))
    assert float(mixed.values["recorded_share"]) == pytest.approx(2 / 3)

    # The share is a probability per row: 1 and 0 leave no choice, and what is before the choice does not depend on it.
    always, never = (training_losses(side, batch, share, weights, random_phase=False) for share in (1.0, 0.0))
    assert always.states.recorded.all() and not never.states.recorded.any()
    for key in ("timing", "pause_presence", "pitch_contour", "pitch_variation", "voiced_flag", "loudness",
                "loudness_variation", "focus", "pause_frames_ratio", "total_frames_miss"):
        assert float(always.values[key]) == float(never.values[key])
    assert float(always.values["auxiliary_mel"]) != float(never.values["auxiliary_mel"])

    # Given draws make the pass repeatable; without them the phase and the noise are drawn.
    draws = Draws(torch.tensor([False, True, False]), torch.tensor([0.1, 0.2, 0.3]), torch.randn(3, 38 * 64))
    first, second = (training_losses(side, batch, 0.5, weights, draws=draws) for _ in range(2))
    assert torch.equal(first.waveform, second.waveform) and float(first.loss) == float(second.loss)
    other = training_losses(side, batch, 0.5, weights, draws=Draws(draws.recorded, None, draws.noise))
    assert not torch.equal(other.waveform, first.waveform)
    silent_phase = [training_losses(side, batch, 0.5, weights, random_phase=False,
                                    draws=Draws(draws.recorded, None, draws.noise)).waveform for _ in range(2)]
    assert torch.equal(*silent_phase)


def gradients(side, loss):
    side.zero_grad(set_to_none=True)
    loss.backward()
    return {name: None if tensor.grad is None else tensor.grad.clone() for name, tensor in side.named_parameters()}


def test_gradient_paths_and_frozen_rows(side, batch):
    def run(weights, share=0.0):
        torch.manual_seed(3)
        weights = {**dict.fromkeys(DEFAULT_WEIGHTS, 0.0), **weights}
        return gradients(side, training_losses(side, batch, share, weights).loss)

    def reached(grads, prefix):
        return any(grad is not None and bool(grad.any()) for name, grad in grads.items() if name.startswith(prefix))

    everything = run(dict(DEFAULT_WEIGHTS, loudness_variation=2.0))
    assert all(grad is not None and bool(torch.isfinite(grad).all()) for grad in everything.values())
    for name in FROZEN:         # "padding", "no style", "not marked": never a gradient, whatever the loss
        assert not everything[name][0].any() and bool(everything[name][1:].any())
    assert bool(everything["model.text_stage.stress_table.weight"][0].any())       # other tables have no such row
    assert bool(everything["model.text_stage.voice_table.weight"].any(dim=1).all())

    # The focus-word loss reaches the scorer and nothing else.
    focus = run({"focus": 1.0})
    assert reached(focus, "model.focus_stage.scorer") and not reached(focus, "model.focus_stage.mark_table")
    assert not any(reached(focus, prefix) for prefix in ("model.text_stage", "model.timing_stage",
                                                        "model.prosody_stage", "model.acoustic_stage"))
    without_focus = run({"timing": 1.0, "focus": 0.0})
    assert not reached(without_focus, "model.focus_stage.scorer")
    assert reached(without_focus, "model.focus_stage.mark_table")

    # Timing terms stop before the frames; prosody terms before the acoustic stage.
    timing = run({"timing": 1.0, "pause_presence": 1.0, "focus": 0.0})
    assert reached(timing, "model.timing_stage") and reached(timing, "model.text_stage")
    assert not any(reached(timing, prefix) for prefix in ("model.frame_stage", "model.prosody_stage",
                                                         "model.acoustic_stage", "auxiliary_mel_readout"))
    prosody = run({"pitch_contour": 1.0, "pitch_variation": 1.0, "voiced_flag": 1.0, "loudness": 1.0,
                   "loudness_variation": 1.0, "focus": 0.0})
    assert reached(prosody, "model.prosody_stage.readout") and reached(prosody, "model.frame_stage")
    assert reached(prosody, "model.text_stage") and reached(prosody, "model.focus_stage.mark_table")
    assert not any(reached(prosody, prefix) for prefix in ("model.timing_stage", "model.acoustic_stage",
                                                          "model.source_filter_stage"))

    # Acoustic terms run back through the prosody states, but never through the conditioning triple:
    # with the model's own triple the prosody read-out gets nothing from them.
    for term in ("auxiliary_mel", "spectrum", "mel_bands"):
        acoustic = run({term: 1.0, "focus": 0.0})
        assert reached(acoustic, "model.acoustic_stage") and reached(acoustic, "model.prosody_stage.transformer")
        assert reached(acoustic, "model.text_stage") and not reached(acoustic, "model.prosody_stage.readout")
        assert reached(acoustic, "auxiliary_mel_readout") == (term == "auxiliary_mel")
        assert reached(acoustic, "model.source_filter_stage") == (term != "auxiliary_mel")
        assert not reached(acoustic, "model.timing_stage")


def test_batch_checks(side, batch):
    weights = DEFAULT_WEIGHTS

    def refused(change, error=ValueError, tests=True):
        with pytest.raises(error):
            training_losses(side, {**batch, **change}, 1.0, weights, tests=tests)

    counts = batch["frame_counts"]
    negative, on_padding = counts.clone(), counts.clone()
    negative[0, 3], negative[0, 4] = -1, counts[0, 4] + counts[0, 3] + 1
    on_padding[1, -1] = 2
    refused({"frame_counts": negative})
    refused({"frame_counts": on_padding})
    refused({"frame_counts": counts[:, :-1]})
    refused({"frames_per_row": batch["frames_per_row"] + 1})
    refused({"symbols_per_row": torch.tensor([0, 5, 5])})
    refused({"style_ids": torch.tensor([0, 1, 3])})
    refused({"style_strengths": torch.ones(3, 1)})
    refused({"focus_marks": None})
    empty = counts.clone()
    empty[1] = 0
    refused({"frame_counts": empty})
    tight = ModelSide(small_config(frame_limit=30))
    with pytest.raises(TooManyFrames):
        training_losses(tight, batch, 1.0, weights)
    # Without the tests nothing that needs a value back from the device is looked at.
    assert bool(torch.isfinite(training_losses(tight, batch, 1.0, weights, tests=False).loss))
    refused({"frame_counts": counts[:, :-1]}, tests=False)                 # shapes are still checked

    with pytest.raises(ValueError, match="source-filter"):
        ModelSide(Config(voice_names=("a",), waveform_method="neural"))


def test_model_side_and_optional_parts():
    side = ModelSide(small_config())
    names = [name for name, _ in side.ordered()]
    assert names[-2:] == ["auxiliary_mel_readout.weight", "auxiliary_mel_readout.bias"]
    assert all(name.startswith("model.") for name in names[:-2]) and len(names) == len(list(side.parameters()))
    assert side.auxiliary_mel_readout.weight.shape == (20, 16)
    # The order in which optimiser states are stored: tables, text transformer, timing (both convolutions
    # before both normalisations), frame stage, prosody, acoustic, then styles, focus, waveform, read-out.
    layer = ["pre_attention_norm.weight", "pre_attention_norm.bias", "attention.joint_projection.weight",
             "attention.joint_projection.bias", "attention.output_projection.weight",
             "attention.output_projection.bias", "pre_conv_norm.weight", "pre_conv_norm.bias", "time_conv.weight",
             "time_conv.bias", "feed_in.weight", "feed_in.bias", "feed_out.weight", "feed_out.bias"]
    expected = ["model.text_stage.symbol_table.weight", "model.text_stage.stress_table.weight",
                "model.text_stage.voice_table.weight"]
    expected += [f"model.text_stage.transformer.layers.0.{name}" for name in layer]
    expected += [f"model.text_stage.transformer.output_norm.{kind}" for kind in ("weight", "bias")]
    expected += [f"model.timing_stage.{part}.{kind}"
                 for part in ("first_conv", "second_conv", "first_norm", "second_norm", "readout")
                 for kind in ("weight", "bias")]
    expected += ["model.frame_stage.voice_table.weight", "model.frame_stage.position_projection.weight",
                 "model.frame_stage.position_projection.bias"]
    expected += [f"model.prosody_stage.transformer.layers.0.{name}" for name in layer]
    expected += [f"model.prosody_stage.{part}.{kind}" for part in ("transformer.output_norm", "readout")
                 for kind in ("weight", "bias")]
    expected += [f"model.acoustic_stage.condition_projection.{kind}" for kind in ("weight", "bias")]
    expected += [f"model.acoustic_stage.transformer.layers.0.{name}" for name in layer]
    expected += [f"model.acoustic_stage.transformer.output_norm.{kind}" for kind in ("weight", "bias")]
    expected += ["model.text_stage.style_table.weight", "model.frame_stage.style_table.weight",
                 "model.focus_stage.mark_table.weight"]
    expected += [f"model.focus_stage.{part}.{kind}" for part in ("scorer_hidden", "scorer_output")
                 for kind in ("weight", "bias")]
    expected += [f"model.source_filter_stage.{part}.{kind}" for part in ("harmonic_readout", "noise_readout")
                 for kind in ("weight", "bias")]
    assert names == expected + ["auxiliary_mel_readout.weight", "auxiliary_mel_readout.bias"]
    # A fresh model: empty style and mark tables, a zero padding row, a quiet waveform stage.
    tensors = dict(side.named_parameters())
    assert not tensors["model.text_stage.style_table.weight"].any()
    assert not tensors["model.focus_stage.mark_table.weight"].any()
    assert not tensors["model.text_stage.symbol_table.weight"][0].any()
    assert bool(tensors["model.text_stage.symbol_table.weight"][1:].any(dim=1).all())

    # Without styles and without the focus stage: no such tensors, no focus term, no focus monitor.
    plain = lively(ModelSide(small_config(style_names=[], voiceless_style_names=[], has_focus_word=False))).eval()
    assert len(list(plain.parameters())) == len(names) - 7
    batch = synthetic_batch(plain.model.config, styles=False, focus=False)
    values = training_losses(plain, batch, 1.0, DEFAULT_WEIGHTS).values
    assert "focus" not in values and "focus_accuracy" not in values and len(values) == 10 + 10

    # In training mode dropout acts: two passes with the same draws differ, in evaluation mode they do not.
    side = model_side()
    batch = synthetic_batch(side.model.config)
    draws = Draws(torch.tensor([True, False, True]), torch.zeros(3), torch.zeros(3, batch["waveform"].shape[1]))
    side.train()
    first, second = (float(training_losses(side, batch, 0.5, DEFAULT_WEIGHTS, draws=draws).values["timing"])
                     for _ in range(2))
    assert first != second
    side.eval()
    first, second = (float(training_losses(side, batch, 0.5, DEFAULT_WEIGHTS, draws=draws).values["timing"])
                     for _ in range(2))
    assert first == second
