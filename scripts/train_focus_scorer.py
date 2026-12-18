"""Train only the text-side logical focus scorer (``focus_stage.scorer_*``) on clean
text-labelled Ukrainian sentences (``*word*`` markup in JSONL) while keeping the rest
of the acoustic model frozen.

    python scripts/train_focus_scorer.py runs/NAME/acoustic/inference.pt data/text_focus_uk.jsonl \
        --output runs/NAME/acoustic/inference-focus.pt --epochs 15 --device cuda

Each JSONL line holds ``{"text": "Я *вчора* купила нову машину."}`` (one or more
starred words per sentence). Only ``focus_stage.scorer_hidden`` and
``focus_stage.scorer_output`` are updated, so voice timbre and acoustics stay unchanged.
"""
import argparse
import json
import random
from pathlib import Path

import torch
import torch.nn as nn

from liltts.checkpoint import load_checkpoint, read_container
from liltts.text import phonemize_with_focus, sentence_words


def focus_cross_entropy(scores, ids, lengths, marks):
    """Cross-entropy of picking the starred word among all words of each multi-word sentence."""
    rows, starts, words, sentences, targets, counted = [], [], [], [], [], 0
    marked = marks.tolist()
    for row, n in enumerate(lengths.tolist()):
        for found in sentence_words(ids[row, :n].tolist()):
            target = [i for i, (a, _) in enumerate(found) if marked[row][a]]
            if len(found) < 2 or len(target) != 1:
                continue
            for i, (a, b) in enumerate(found):
                rows += [row] * (b - a)
                starts += list(range(a, b))
                words += [len(targets)] * (b - a)
                sentences.append(counted)
                targets.append(float(i == target[0]))
            counted += 1
    if not counted:
        return scores.sum() * 0, scores.new_zeros(())
    device = scores.device
    idx = lambda v: torch.tensor(v, device=device)
    token = scores.float()[idx(rows), idx(starts)]
    word = idx(words)
    size = torch.zeros(len(targets), device=device).index_add_(0, word, torch.ones_like(token))
    value = torch.zeros(len(targets), device=device).index_add_(0, word, token) / size
    sentence, target = idx(sentences), idx(targets).bool()
    top = torch.full((counted,), -1e9, device=device).scatter_reduce_(0, sentence, value.detach(), "amax")
    total = torch.zeros(counted, device=device).index_add_(0, sentence, torch.exp(value - top[sentence]))
    chosen = torch.zeros(counted, device=device).index_add_(0, sentence[target], value[target])
    loss = (torch.log(total) + top - chosen).mean()
    return loss, (chosen.detach() >= top - 1e-6).float().mean()


def load_rows(path: Path, limit_symbols: int):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        text = obj.get("text", "")
        if "*" not in text:
            continue
        try:
            phones, focus = phonemize_with_focus(text)
        except ValueError:
            continue
        if focus is None or len(phones) > limit_symbols:
            continue
        rows.append((phones.ids, phones.stress, focus))
    return rows


def collate(batch, device):
    n = max(len(ids) for ids, _, _ in batch)
    b = len(batch)
    ids = torch.zeros(b, n, dtype=torch.long, device=device)
    stress = torch.zeros(b, n, dtype=torch.long, device=device)
    marks = torch.zeros(b, n, dtype=torch.long, device=device)
    lengths = torch.zeros(b, dtype=torch.long, device=device)
    for i, (t, s, f) in enumerate(batch):
        ids[i, :len(t)] = torch.tensor(t, dtype=torch.long)
        stress[i, :len(s)] = torch.tensor(s, dtype=torch.long)
        marks[i, :len(f)] = torch.tensor(f, dtype=torch.long)
        lengths[i] = len(t)
    return ids, stress, marks, lengths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = args.device

    container = read_container(args.checkpoint)
    model = load_checkpoint(args.checkpoint, device)
    if not model.has_focus:
        raise SystemExit("checkpoint has no focus_stage")
    for p in model.parameters():
        p.requires_grad_(False)
    scorer_params = list(model.focus_stage.scorer_hidden.parameters()) + list(model.focus_stage.scorer_output.parameters())
    for p in scorer_params:
        p.requires_grad_(True)

    rows = load_rows(args.dataset, model.config.symbol_limit)
    random.shuffle(rows)
    n_val = max(1, int(len(rows) * args.val_fraction))
    val_rows, train_rows = rows[:n_val], rows[n_val:]
    print(f"Loaded {len(train_rows):,} train / {len(val_rows):,} val focus sentences", flush=True)

    optimizer = torch.optim.AdamW(scorer_params, args.lr, weight_decay=0.01)
    best_loss, best_state = float("inf"), None
    n_voices = len(model.config.voice_names)

    def run_epoch(items, training):
        model.focus_stage.train(training)
        if training:
            random.shuffle(items)
        tot_loss, tot_acc, steps = 0.0, 0.0, 0
        for start in range(0, len(items), args.batch_size):
            ids, stress, marks, lengths = collate(items[start:start + args.batch_size], device)
            voice = torch.randint(0, n_voices, (ids.shape[0],), device=device) if training else torch.zeros(ids.shape[0], dtype=torch.long, device=device)
            mask = torch.arange(ids.shape[1], device=device).unsqueeze(0) < lengths.unsqueeze(1)
            with torch.no_grad():
                hidden = model.text_stage(ids, stress, voice, None, 1.0, mask)
            with torch.set_grad_enabled(training):
                scores = model.focus_stage.scores(hidden)
                loss, acc = focus_cross_entropy(scores, ids, lengths, marks)
                if training:
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(scorer_params, 5.0)
                    optimizer.step()
            tot_loss += float(loss)
            tot_acc += float(acc)
            steps += 1
        return tot_loss / max(1, steps), tot_acc / max(1, steps)

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = run_epoch(train_rows, True)
        va_loss, va_acc = run_epoch(val_rows, False)
        print(f"epoch {epoch}/{args.epochs} | train loss={tr_loss:.4f} acc={tr_acc:.3f} | val loss={va_loss:.4f} acc={va_acc:.3f}", flush=True)
        if va_loss < best_loss:
            best_loss = va_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    container["model"] = best_state
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(container, args.output)
    print(f"Saved updated checkpoint with best focus_stage scorer (val_loss={best_loss:.4f}) -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
