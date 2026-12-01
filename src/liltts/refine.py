"""Refinement of frame counts: boundaries move a few frames towards where a small frame
classifier, trained on the other half of the recordings, hears one sound turn into the next.

Which symbols own frames, and in which order, never changes.
"""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .text import SOUNDING_IDS, SYMBOL_ID, UNKNOWN

FIRST_SOUND_ID = 17
SILENCE_CLASS, UNKNOWN_CLASS, CLASSES = 99, 100, 101
WIDTH, FOLDS = 256, 2
SEED = 20261113
STEPS, WINDOWS, WINDOW_FRAMES = 3000, 256, 128
LEARNING_RATE, WEIGHT_DECAY, LABEL_SMOOTHING = 2e-3, 1e-2, 0.05
PRIOR_WEIGHT = 0.5
LOSS_REPORT_EVERY = 1000


def symbol_class(n):
    if n == SYMBOL_ID[UNKNOWN]:
        return UNKNOWN_CLASS
    return n - FIRST_SOUND_ID if n in SOUNDING_IDS else SILENCE_CLASS


def fold_of(text_hash):
    """Every reading of a sentence, whoever speaks it, falls into the same half."""
    return int(text_hash[:8], 16) % FOLDS


class FrameClassifier(nn.Module):
    """Scaled mel frames [B, T, bands] and a voice id per frame -> class logits; sees 11 frames."""

    def __init__(self, bands, voices):
        super().__init__()
        self.input_conv = nn.Conv1d(bands, WIDTH, 5, padding=2)
        self.voice_table = nn.Embedding(voices, WIDTH)
        self.convs = nn.ModuleList(nn.Conv1d(WIDTH, WIDTH, 3, padding=1) for _ in range(3))
        self.output_conv = nn.Conv1d(WIDTH, CLASSES, 1)

    def forward(self, mel, voice):
        y = self.input_conv(mel.transpose(1, 2)) + self.voice_table(voice).transpose(1, 2)
        for conv in self.convs:
            y = y + conv(F.gelu(y))
        return self.output_conv(F.gelu(y)).transpose(1, 2)


def retime(scores, classes, intervals, band):
    """New frame counts of the symbols that own frames.

    ``scores`` [frames, classes] is what each frame says for each class, ``classes`` the class
    of every such symbol and ``intervals`` their first [begin, end) frames; a symbol stays
    within ``band`` frames of its first interval. Leaving a symbol needs a strictly better
    score than staying in it.
    """
    scores = np.asarray(scores, dtype=np.float64)
    frames, count = len(scores), len(classes)
    lowest = np.array([max(begin - band, 0) for begin, _ in intervals])
    highest = np.array([min(end + band, frames) for _, end in intervals])
    lowest[0], highest[-1] = 0, frames
    gain = scores[:, classes]                                           # [frames, symbols]
    allowed = (np.arange(frames)[:, None] >= lowest) & (np.arange(frames)[:, None] < highest)
    gain = np.where(allowed, gain, -np.inf)

    best = np.full(count, -np.inf)
    best[0] = gain[0, 0]
    moved = np.zeros((frames, count), dtype=bool)
    for frame in range(1, frames):
        arriving = np.concatenate([[-np.inf], best[:-1]])
        moved[frame] = arriving > best
        best = np.where(moved[frame], arriving, best) + gain[frame]
    if best[-1] == -np.inf:
        raise ValueError("no assignment of the frames keeps every symbol near its first place")
    counts, symbol = [0] * count, count - 1
    for frame in range(frames - 1, -1, -1):
        counts[symbol] += 1
        symbol -= moved[frame, symbol]
    if min(counts) < 1:
        raise ValueError("a symbol lost all its frames in refinement")
    return counts


def refine_counts(rows, config, passes, band, device="cpu", log=print, steps=None, windows=None,
                  window_frames=None):
    """Frame counts after each pass: a list (per pass) of lists (per row, in the order given).

    A row is a mapping with ``ids``, ``counts`` (of the first alignment), ``mel`` [frames, bands],
    ``voice`` and ``text_hash``.
    """
    steps, windows = steps or STEPS, windows or WINDOWS
    window_frames = window_frames or WINDOW_FRAMES
    device = torch.device(device)
    order = sorted(range(len(rows)), key=lambda i: fold_of(rows[i]["text_hash"]))      # stable: fold 0 first
    folds = [fold_of(rows[i]["text_hash"]) for i in order]
    mel = torch.cat([torch.as_tensor(rows[i]["mel"], dtype=torch.float32) for i in order])
    mel = ((mel - config.training_mel_offset) / config.training_mel_divisor).to(device)
    lengths = [len(rows[i]["mel"]) for i in order]
    voice = torch.cat([torch.full((length,), rows[i]["voice"]) for i, length in zip(order, lengths)]).to(device)
    starts = np.concatenate([[0], np.cumsum(lengths)])
    divide = int(starts[folds.count(0)])
    ranges = ((0, divide), (divide, int(starts[-1])))
    if min(stop - start for start, stop in ranges) <= 2 * window_frames:
        raise ValueError("too few frames to refine: each half of the recordings needs more than two windows")
    classes = [[symbol_class(n) for n in rows[i]["ids"]] for i in order]
    first = [list(rows[i]["counts"]) for i in order]

    generator = torch.Generator().manual_seed(SEED)     # window positions
    torch.manual_seed(SEED)                             # weights
    offsets = torch.arange(window_frames, device=device)
    current, results = first, []
    for number in range(1, passes + 1):
        labels = torch.tensor(np.concatenate([np.repeat(c, n) for c, n in zip(classes, current)]), device=device)
        updated, correct = list(current), 0
        for held_out in range(FOLDS):
            low, high = ranges[1 - held_out]
            model = FrameClassifier(mel.shape[1], len(config.voice_names)).to(device)
            optimiser = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
            schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=LEARNING_RATE, total_steps=steps)
            for step in range(1, steps + 1):
                begin = torch.randint(low, high - window_frames, (windows,), generator=generator).to(device)
                index = begin.unsqueeze(1) + offsets        # a window may run across recordings
                loss = F.cross_entropy(model(mel[index], voice[index]).flatten(0, 1), labels[index].flatten(),
                                       label_smoothing=LABEL_SMOOTHING)
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()
                schedule.step()
                if step % LOSS_REPORT_EVERY == 1 or step == steps:
                    log(f"refinement pass {number}, held-out half {held_out}: step {step}, loss {loss.item():.4f}")
            prior = torch.bincount(labels[low:high], minlength=CLASSES).clamp(min=1).double()
            prior = (prior / prior.sum()).log()
            model.eval()
            for row in (i for i, fold in enumerate(folds) if fold == held_out):
                span = slice(int(starts[row]), int(starts[row + 1]))
                with torch.no_grad():
                    logits = model(mel[span].unsqueeze(0), voice[span].unsqueeze(0))[0]
                correct += int((logits.argmax(-1) == labels[span]).sum())
                scores = torch.log_softmax(logits.double(), -1) - PRIOR_WEIGHT * prior
                owning = [position for position, count in enumerate(first[row]) if count > 0]
                ends = np.cumsum(first[row])
                counts = retime(scores.cpu().numpy(), [classes[row][position] for position in owning],
                                [(int(ends[p] - first[row][p]), int(ends[p])) for p in owning], band)
                updated[row] = [0] * len(first[row])
                for position, count in zip(owning, counts):
                    updated[row][position] = count
        # Boundaries between symbols that own frames; a symbol without frames has none of its own.
        shifts = np.concatenate([np.abs(np.cumsum([n for n in new if n])[:-1] - np.cumsum([n for n in old if n])[:-1])
                                 for new, old in zip(updated, current)])
        log(f"refinement pass {number}: held-out frame accuracy {correct / int(starts[-1]):.4f}, "
            f"mean boundary shift {shifts.mean():.3f} frames, unmoved {np.mean(shifts == 0):.4f}, "
            f"largest shift {int(shifts.max())}")
        current = updated
        by_row = [None] * len(rows)
        for position, i in enumerate(order):
            by_row[i] = current[position]
        results.append(by_row)
    return results
