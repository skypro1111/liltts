"""Batches for the trainer: padding, the seeded length-grouped sampler, the pool it draws from,
and the checks and flags with which a trainer opens its data."""

import json
from dataclasses import dataclass, field

import torch

from .dataset import SpeechDataset
from .records import file_hash

DRAW = 256
DEFAULT_SEED = 20261113
VALIDATION_GROUP = 8

_PADDED = ("symbol_ids", "stress_ids", "frame_counts", "mel_frames", "prosody_frames", "pitch_reliable", "waveform")
_OPTIONAL = (("style_id", "style_ids", torch.int64), ("strength_of_style", "style_strengths", torch.float32))


def assemble(examples, device=None):
    """Examples, in the order given, as one padded batch (zeros to the longest row).

    Masks are not part of a batch: ``symbols_per_row`` and ``frames_per_row`` say what is real.
    """
    first = examples[0]
    names = _PADDED + (("focus_marks",) if "focus_marks" in first else ())
    batch = {name: torch.nn.utils.rnn.pad_sequence([example[name] for example in examples], batch_first=True)
             for name in names}
    batch["symbols_per_row"] = torch.tensor([len(example["symbol_ids"]) for example in examples], dtype=torch.int64)
    batch["frames_per_row"] = torch.tensor([len(example["mel_frames"]) for example in examples], dtype=torch.int64)
    batch["voice_ids"] = torch.tensor([example["voice_id"] for example in examples], dtype=torch.int64)
    for single, plural, kind in _OPTIONAL:
        if single in first:
            batch[plural] = torch.tensor([example[single] for example in examples], dtype=kind)
    return batch if device is None else {name: tensor.to(device) for name, tensor in batch.items()}


class LengthGroupedSampler:
    """Endless batches of pool positions with similar lengths under a frame budget.

    The calls on the generator are part of the format of a training run: they decide which
    examples are trained on at which step.
    """

    def __init__(self, lengths, frame_budget=9000, largest_batch=32, seed=DEFAULT_SEED, draw=DRAW):
        self.lengths, self.frame_budget = list(lengths), frame_budget
        self.largest_batch, self.draw = largest_batch, draw
        self.generator = torch.Generator().manual_seed(seed)
        self.pending = []

    def _refill(self):
        drawn = torch.randint(len(self.lengths), (self.draw,), generator=self.generator).tolist()
        drawn.sort(key=self.lengths.__getitem__)       # stable: equal lengths stay in draw order
        batches, current = [], []
        for position in drawn:
            # The rows are sorted, so this one is the longest of its batch and sets the padded size.
            if current and (len(current) == self.largest_batch
                            or (len(current) + 1) * self.lengths[position] > self.frame_budget):
                batches.append(current)
                current = []
            current.append(position)
        batches.append(current)
        order = torch.randperm(len(batches), generator=self.generator).tolist()
        self.pending = [batches[n] for n in order]

    def __next__(self):
        if not self.pending:
            self._refill()
        return self.pending.pop()

    def __iter__(self):
        return self

    def state(self):
        """What a training checkpoint keeps so that the sequence of batches continues exactly."""
        return {"generator": self.generator.get_state(), "pending": [list(batch) for batch in self.pending]}

    def restore(self, state):
        self.generator.set_state(state["generator"])
        self.pending = [list(batch) for batch in state["pending"]]


def round_robin(voices, limit):
    """``limit`` positions into ``voices`` (a voice name per row) such that the voices alternate,
    however the rows are ordered."""
    groups = {}
    for position, voice in enumerate(voices):
        groups.setdefault(voice, []).append(position)
    limit = min(max(limit, len(groups)), len(voices))
    chosen, turn = [], 0
    while len(chosen) < limit:
        for voice in sorted(groups):
            if turn < len(groups[voice]) and len(chosen) < limit:
                chosen.append(groups[voice][turn])
        turn += 1
    return chosen


def oversampled(pool, ids, times_by_prefix):
    """The pool followed by further copies of the rows whose id starts with a listed prefix."""
    copies = []
    for index in pool:
        for prefix, times in times_by_prefix.items():
            if ids[index].startswith(prefix):
                copies.extend([index] * (int(times) - 1))
    return list(pool) + copies


def training_pool(dataset, balanced_rows=None, oversample=None):
    voices = [row["speaker"] for row in dataset.rows]
    pool = list(range(len(dataset))) if balanced_rows is None else round_robin(voices, balanced_rows)
    return oversampled(pool, dataset.ids, oversample) if oversample else pool


# --- the hand-over to a trainer -------------------------------------------------------------------

def add_data_flags(parser):
    """The trainer's flags that concern the data layer."""
    parser.add_argument("--train", required=True, help="annotation manifest to train on")
    parser.add_argument("--validation", required=True, help="annotation manifest held out")
    parser.add_argument("--config", help="configuration file")
    parser.add_argument("--styles", help="side file: row id -> style name")
    parser.add_argument("--focus", help="side file: row id -> focus words")
    parser.add_argument("--strengths", help="side file: row id -> style strength")
    parser.add_argument("--balanced-rows", type=int, help="train on a voice-balanced selection of this many rows")
    parser.add_argument("--oversample", type=json.loads, help='JSON object {"id prefix": times}')
    parser.add_argument("--frames-per-batch", type=int, default=9000, help="padded frames per batch")
    parser.add_argument("--batch-rows-limit", type=int, default=32)
    parser.add_argument("--validation-rows", type=int, default=32)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--keep-recorded-voicing", action="store_true",
                        help="keep the recorded voiced flag on vowels instead of forcing it on")
    parser.add_argument("--lazy-read", action="store_true", help="do not read the examples into memory first")


@dataclass
class TrainingData:
    train: SpeechDataset
    validation: SpeechDataset
    pool: list                      # example indices the sampler's positions point into
    sampler: LengthGroupedSampler
    validation_subset: list
    record: dict = field(default_factory=dict)      # what a resumed run compares to know it sees the same data

    def next_examples(self):
        return [self.train[self.pool[position]] for position in next(self.sampler)]

    def next_batch(self, device=None):
        return assemble(self.next_examples(), device)

    def validation_batches(self, device=None):
        """The fixed validation subset, shortest first, in groups of eight."""
        order = sorted(self.validation_subset, key=self.validation.frames.__getitem__)
        for start in range(0, len(order), VALIDATION_GROUP):
            yield assemble([self.validation[index] for index in order[start:start + VALIDATION_GROUP]], device)


def open_training_data(config, train, validation, styles=None, focus=None, strengths=None, balanced_rows=None,
                       oversample=None, frames_per_batch=9000, batch_rows_limit=32, validation_rows=32,
                       seed=DEFAULT_SEED, keep_recorded_voicing=False, preload=True):
    """Open both datasets the way a trainer must, refusing data that does not fit the configuration."""
    if bool(config.style_names) != (styles is not None):
        raise ValueError("a configuration with style_names needs --styles, and --styles needs such a configuration")
    if bool(config.has_focus_word) != (focus is not None):
        raise ValueError("a configuration with has_focus_word needs --focus, and --focus needs such a configuration")
    if strengths is not None and styles is None:
        raise ValueError("--strengths needs --styles")
    options = dict(force_vowel_voicing=not keep_recorded_voicing, style_file=styles, strength_file=strengths,
                   focus_file=focus)
    training, held_out = SpeechDataset(train, config, **options), SpeechDataset(validation, config, **options)
    if training.annotation_fingerprint != held_out.annotation_fingerprint:
        raise ValueError("the training and the validation manifest belong to different annotations")
    known_ids, known_texts = set(training.ids), {row.get("text_hash") for row in training.rows}
    leaked = [row["id"] for row in held_out.rows if row["id"] in known_ids or row.get("text_hash") in known_texts]
    if leaked:
        raise ValueError(f"{len(leaked)} validation rows also occur in the training manifest (by id or by text), "
                         f"for instance: {', '.join(leaked[:5])}")
    pool = training_pool(training, balanced_rows, oversample)
    sampler = LengthGroupedSampler([training.frames[index] for index in pool], frames_per_batch, batch_rows_limit,
                                   seed)
    validation_subset = round_robin([row["speaker"] for row in held_out.rows], validation_rows)
    if preload:
        training.warm_up(pool)
        held_out.warm_up(validation_subset)
    record = {"train": training.dataset_fingerprint, "validation": held_out.dataset_fingerprint,
              "side_files": {name: None if path is None else file_hash(path)
                             for name, path in (("styles", styles), ("strengths", strengths), ("focus", focus))},
              "oversample": oversample, "balanced_rows": balanced_rows,
              "sampler": {"frames_per_batch": frames_per_batch, "batch_rows_limit": batch_rows_limit, "seed": seed,
                          "draw": DRAW},
              "force_vowel_voicing": not keep_recorded_voicing}
    return TrainingData(training, held_out, pool, sampler, validation_subset, record)
