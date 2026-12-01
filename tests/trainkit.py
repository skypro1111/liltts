"""Small models and synthetic batches for the tests of training."""

import json

import torch

from liltts.config import Config
from liltts.objective import ModelSide
from liltts.text import CLOSING_IDS, SOUNDING_IDS, SYMBOL_ID, VOWEL_IDS

# A source-filter model small enough to train on a CPU in a test, with short frames.
SMALL = dict(voice_names=["Anna", "Borys"], style_names=["happy", "whispers"], voiceless_style_names=["whispers"],
             has_focus_word=True, model_width=16, attention_heads=2, block_inner_width=32, text_blocks=1,
             prosody_blocks=1, acoustic_blocks=1, timing_width=12, analysis_mel_bands=20, frame_shift_samples=64,
             source_filter_harmonic_fft=128, source_filter_harmonic_shift=32, source_filter_noise_fft=64,
             source_filter_noise_shift=16, source_filter_causal_order=10, source_filter_anticausal_order=4,
             source_filter_noise_order=6)
# The same model for recordings prepared with the default analysis (frames of 256 samples, 80 bands).
ON_RECORDINGS = {key: value for key, value in SMALL.items()
                 if not key.startswith(("source_filter", "frame_shift", "analysis"))}
SENTENCES = ("<bos> p r ɪ ʋʲ i t , <sp> s ʋʲ i t ! <sp> j ɑ k <sp> t ɪ ? <eos>",
             "<bos> t ɑ k . <eos>",
             "<bos> d ɔ b r ɛ <sp> n u <sp> ɦ ɑ r ɑ z d . <sp> x ɔ dʲ i m ɔ <sp> t ɑ m … <eos>")


def small_config(**changes):
    return Config(**{**SMALL, **changes})


def lively(side, seed=0):
    """Fill what a fresh model side leaves at zero, so that no gradient is trivially zero."""
    generator = torch.Generator().manual_seed(seed)

    def noise(tensor, scale):
        return torch.randn(tensor.shape, generator=generator) * scale

    model = side.model
    with torch.no_grad():
        for readout in (model.source_filter_stage.harmonic_readout, model.source_filter_stage.noise_readout):
            readout.weight.copy_(noise(readout.weight, 0.05))
        tables = [model.focus_stage.mark_table] if model.has_focus else []
        tables += [model.text_stage.style_table, model.frame_stage.style_table] if model.has_styles else []
        for table in tables:
            table.weight[1:] = noise(table.weight[1:], 0.3)
        model.timing_stage.readout.bias.copy_(torch.tensor([1.2, 0.0]))
        model.prosody_stage.readout.weight.mul_(3.0)
    return side


def model_side(seed=0, **changes):
    torch.manual_seed(seed)
    return lively(ModelSide(small_config(**changes)), seed).eval()


def words_of(ids):
    """(first, stop) of every word and the sentences they form, by the rules of the focus stage."""
    words, sentences, current, start = [], [], [], None
    for n, symbol in enumerate(list(ids) + [None]):
        if symbol in SOUNDING_IDS:
            start = n if start is None else start
            continue
        if start is not None:
            words.append((start, n))
            current.append((start, n))
            start = None
        if symbol is None or (symbol in CLOSING_IDS and current):
            if current:
                sentences.append(current)
            current = []
    return words, sentences


def synthetic_batch(config, sentences=SENTENCES, seed=0, frames=None, styles=True, focus=True):
    """A padded batch in the layout the data layer delivers; ``frames`` fixes the frames of each row."""
    generator = torch.Generator().manual_seed(seed)

    def integers(low, high, count):
        return torch.randint(low, high + 1, (count,), generator=generator)

    pad = torch.nn.utils.rnn.pad_sequence
    shift, examples = config.frame_shift_samples, []
    for row, sentence in enumerate(sentences):
        ids = torch.tensor([SYMBOL_ID[symbol] for symbol in sentence.split()])
        sounding = torch.tensor([int(n) in SOUNDING_IDS for n in ids])
        vowel = torch.tensor([int(n) in VOWEL_IDS for n in ids])
        counts = torch.where(sounding, integers(1, 4, len(ids)), integers(0, 5, len(ids)) * integers(0, 1, len(ids)))
        if frames is not None:      # stretch or cut symbols until the row has the wanted total
            while int(counts.sum()) != frames[row]:
                position = int(integers(0, len(ids) - 1, 1))
                step = 1 if counts.sum() < frames[row] else -1
                if counts[position] + step >= int(sounding[position]):      # a sound keeps a frame
                    counts[position] += step
        total = int(counts.sum())
        voiced = (torch.rand(total, generator=generator) < 0.7).float()
        marks = torch.zeros(len(ids), dtype=torch.int64)
        _, groups = words_of(ids.tolist())
        for group in groups:
            first, stop = group[int(integers(0, len(group) - 1, 1))]
            marks[first:stop] = 1
        examples.append({
            "symbol_ids": ids, "stress_ids": (vowel & (torch.rand(len(ids), generator=generator) < 0.4)).long(),
            "frame_counts": counts, "focus_marks": marks,
            "mel_frames": torch.randn(total, config.analysis_mel_bands, generator=generator) - 5.0,
            "prosody_frames": torch.stack((0.3 * torch.randn(total, generator=generator), voiced,
                                           0.8 * torch.randn(total, generator=generator)), dim=1),
            "pitch_reliable": voiced * (torch.rand(total, generator=generator) < 0.9).float(),
            "waveform": 0.1 * torch.randn(total * shift, generator=generator)})
    padded = ("symbol_ids", "stress_ids", "frame_counts", "mel_frames", "prosody_frames", "pitch_reliable",
              "waveform") + (("focus_marks",) if focus else ())
    batch = {name: pad([example[name] for example in examples], batch_first=True) for name in padded}
    batch["symbols_per_row"] = torch.tensor([len(example["symbol_ids"]) for example in examples])
    batch["frames_per_row"] = torch.tensor([len(example["mel_frames"]) for example in examples])
    batch["voice_ids"] = torch.arange(len(examples)) % len(config.voice_names)
    if styles:
        batch["style_ids"] = torch.arange(len(examples)) % (len(config.style_names) + 1)
        batch["style_strengths"] = torch.linspace(0.6, 1.6, len(examples))
    return batch


def write_side_files(folder, annotations, config):
    """Style, strength and focus side files for the annotated corpus of the tests -> their paths by flag."""
    from liltts.records import read_records

    rows = [row for split in ("train", "validation") for row in read_records(annotations / f"{split}.jsonl")]
    styles = {row["id"]: config.style_names[number % len(config.style_names)]
              for number, row in enumerate(rows) if number % 3}
    strengths = {name: 0.7 + 0.3 * (number % 3) for number, name in enumerate(styles)}
    focus = {}
    for row in rows:
        _, sentences = words_of(row["tokens"])
        focus[row["id"]] = [list(sentence[-1]) for sentence in sentences if len(sentence) >= 2]
    paths = {}
    for name, value in (("styles", styles), ("strengths", strengths), ("focus", focus)):
        paths[name] = folder / f"{name}.json"
        paths[name].write_text(json.dumps(value), encoding="utf-8")
    return paths
