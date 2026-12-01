"""Acoustic states of a frozen acoustic model, computed once for every recording instead of at every training step.

The head (scripts/train_mel_head.py) and the joint fine-tune (scripts/finetune_generator.py) read the same states of the
same frozen model at every step. With --cache-states they are computed once, in batches of recordings of similar length,
and kept in memory. A recording's states then come from another batch than the one it is trained in, so they can differ
from the step-by-step way by rounding; ``compare`` measures that difference.
"""
import torch


def frame_mask(batch):
    """[B, T] bool: the frames of every recording of the batch, T as the trainers use it (the padded spectrogram)."""
    return torch.arange(batch["mel_frames"].shape[1], device=batch["mel_frames"].device)[None] < batch["frames_per_row"][:, None]


def cache_states(states, model, data, collate, device, frames=9000, most=32):
    """-> one tensor [frames, channels] per recording of ``data`` (on the CPU)."""
    kept, group = [None] * len(data), []

    def flush():
        batch = collate([data[i] for i in group], device)
        acoustic, _ = states(model, batch)
        for row, i in enumerate(group):
            kept[i] = acoustic[row, :data.frames[i]].float().cpu().clone()
        group.clear()

    with torch.no_grad():
        for i in sorted(range(len(data)), key=lambda i: data.frames[i]):
            if group and (len(group) == most or (len(group) + 1) * data.frames[i] > frames):
                flush()
            group.append(i)
        if group:
            flush()
    return kept


def batch_states(kept, indices, mask):
    """The cached states of a training batch, zero beyond each recording's last frame."""
    out = torch.zeros(len(indices), mask.shape[1], kept[indices[0]].shape[-1])
    for row, i in enumerate(indices):
        out[row, :kept[i].shape[0]] = kept[i]
    return out.to(mask.device)


def compare(states, model, kept, data, collate, batches, device):
    """Largest difference between cached and step-by-step states on some training batches: inside the recordings, and
    the largest step-by-step value beyond their ends (the cache has zeros there)."""
    inside = outside = scale = 0.0
    with torch.no_grad():
        for indices in batches:
            batch = collate([data[i] for i in indices], device)
            acoustic, mask = states(model, batch)
            cached = batch_states(kept, indices, mask)
            inside = max(inside, float(((acoustic.float() - cached).abs() * mask[..., None]).max()))
            outside = max(outside, float((acoustic.float().abs() * ~mask[..., None]).max()))
            scale = max(scale, float(acoustic.float().abs().max()))
    return {"largest_difference": inside, "largest_value_beyond_the_end": outside, "largest_state": scale}
