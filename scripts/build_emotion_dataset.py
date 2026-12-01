"""Input manifests for a voice recorded with style tags (a folder of recordings with manifest.jsonl) -> prepare/annotate/train.

    python scripts/build_emotion_dataset.py --audio data/emotion-audio --texts texts/emotion.tsv \
        --voice Siren --base-config runs/base/config.json --output data/emotion

Writes ``manifests/{train,validation,test}.jsonl`` for ``liltts prepare`` (text with stress marks, as the corpus
has them), ``styles.json`` {utterance id: tag} for ``liltts train --styles`` (lines of the plain tags are left
out: they are trained without a tag), and ``config.json``: the base configuration with the voice added AFTER its
voices and the tags as styles, so that a run can be branched from the base checkpoint.

Clips whose audio cannot match the text (word count of the alignment, letters per second, length) are dropped and
counted per tag. The held-out splits take the same number of lines from every tag, in turns, so the first rows of
a split already cover all tags.
"""

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--audio", type=Path, required=True, help="folder of the recordings: audio/, meta/, manifest.jsonl")
    p.add_argument("--texts", type=Path, required=True, help="table id, tag, text, stressed text")
    p.add_argument("--voice", required=True)
    p.add_argument("--voices", help="comma-separated new voices of the configuration, in its order, when the model gets several "
                   "(each is built on its own with the same list); default: --voice alone")
    p.add_argument("--split-by-table", action="store_true", help="choose the held-out lines from the table of texts instead of from "
                   "the recordings that were kept: every voice of the same table then holds out the same texts. Writes split.json")
    p.add_argument("--tag-order", help="comma-separated tags, the plain ones too: their order in the configuration and in the "
                   "held-out split (default: as they first occur in the service's manifest, which depends on the order of voicing)")
    p.add_argument("--base-config", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--plain-tags", default="neutral")
    p.add_argument("--heldout-per-tag", type=int, default=4, help="validation and test lines per tag")
    p.add_argument("--twin-tags", default="", help="comma-separated tags whose lines repeat the texts of another tag (the same text "
                   "in another delivery): each line goes to the split its text is already in")
    p.add_argument("--unvoiced-tags", default="", help="comma-separated tags spoken without voice (a whisper)")
    p.add_argument("--focus", action="store_true", help="configuration with a focus word")
    p.add_argument("--min-seconds", type=float, default=0.8)
    p.add_argument("--longest-seconds", type=float, default=30.0)
    p.add_argument("--min-rate", type=float, default=5.0, help="letters per second")
    p.add_argument("--max-rate", type=float, default=24.0)
    p.add_argument("--seed", type=int, default=20261125)
    args = p.parse_args()
    plain = {t.strip() for t in args.plain_tags.split(",") if t.strip()}
    with open(args.texts, encoding="utf-8", newline="") as source:
        listed = [r for r in csv.reader(source, delimiter="\t", quoting=csv.QUOTE_NONE) if len(r) >= 4 and r[0] != "id"]
    stressed = {r[0]: r[3] for r in listed}
    voiced = [json.loads(line) for line in (args.audio / "manifest.jsonl").read_text(encoding="utf-8").split("\n") if line.strip()]
    kept, dropped, tags = defaultdict(list), Counter(), []
    for row in voiced:
        tag, seconds = row["tag"], row.get("seconds")
        if tag not in tags:
            tags.append(tag)
        letters = sum(c.isalpha() for c in row["text"])
        reason = ("no stressed text" if row["id"] not in stressed else
                  "no audio length" if not seconds else
                  "length" if not args.min_seconds <= seconds <= args.longest_seconds else
                  "word count" if row.get("words") is not None and row["words"] != row["words_in_text"] else
                  "rate" if not args.min_rate <= letters / seconds <= args.max_rate else None)
        if reason:
            dropped[tag, reason] += 1
            continue
        kept[tag].append({"id": row["id"], "text": stressed[row["id"]], "voice_id": args.voice,
                          "audio": str((args.audio / row["audio_file"]).resolve()), "seconds": seconds, "style": tag})
    if args.tag_order:                                             # the styles of another voice's data, in its order
        order = [t.strip() for t in args.tag_order.split(",") if t.strip()]
        if sorted(order) != sorted(tags):
            raise SystemExit(f"--tag-order names {sorted(order)}, the recordings have {sorted(tags)}")
        tags = order
    args.output.mkdir(parents=True, exist_ok=True)
    generator = random.Random(args.seed)
    splits = {"train": [], "validation": [], "test": []}
    held = {}
    twins = {t.strip() for t in args.twin_tags.split(",") if t.strip()}
    table_home = {}                                                # id -> "validation" / "test", from the table of texts
    for tag in [t for t in tags if t not in twins]:
        n = args.heldout_per_tag
        if args.split_by_table:
            ids = sorted(r[0] for r in listed if r[1] == tag)
            generator.shuffle(ids)
            table_home.update({i: "validation" for i in ids[:n]}, **{i: "test" for i in ids[n:2 * n]})
            mine = {r["id"]: r for r in kept[tag]}
            held[tag] = tuple([mine[i] for i in part if i in mine] for part in (ids[:n], ids[n:2 * n]))
            splits["train"] += sorted((r for r in kept[tag] if r["id"] not in table_home), key=lambda r: r["id"])
            continue
        rows = sorted(kept[tag], key=lambda r: r["id"])
        generator.shuffle(rows)
        held[tag] = (rows[:n], rows[n:2 * n])
        splits["train"] += sorted(rows[2 * n:], key=lambda r: r["id"])
    for turn in range(args.heldout_per_tag):                       # the tags take turns
        for tag in [t for t in tags if t not in twins]:
            for name, part in zip(("validation", "test"), held[tag]):
                if turn < len(part):
                    splits[name].append(part[turn])
    texts = Counter(r["text"] for rows in splits.values() for r in rows)
    if any(n > 1 for n in texts.values()):
        raise SystemExit("the same text occurs twice: held-out lines would leak into training")
    home = {r["text"]: name for name, rows in splits.items() for r in rows}
    if args.split_by_table:                                        # a twin goes where the table puts its text, whatever was kept
        home = {stressed[i]: name for i, name in table_home.items()}
        (args.output / "split.json").write_text(json.dumps(table_home, ensure_ascii=False, indent=0), encoding="utf-8")
    for tag in tags:
        if tag in twins:
            for row in sorted(kept[tag], key=lambda r: r["id"]):
                splits[home.get(row["text"], "train")].append(row)
    (args.output / "manifests").mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        with open(args.output / "manifests" / f"{name}.jsonl", "w", encoding="utf-8") as out:
            for row in rows:
                out.write(json.dumps({**row, "split": name}, ensure_ascii=False) + "\n")
    styles = [t for t in tags if t not in plain]
    names = {r["id"]: r["style"] for rows in splits.values() for r in rows if r["style"] not in plain}
    (args.output / "styles.json").write_text(json.dumps(names, ensure_ascii=False, indent=0), encoding="utf-8")
    base = json.loads(args.base_config.read_text())
    voices = [v.strip() for v in (args.voices or args.voice).split(",") if v.strip()]
    if args.voice not in voices or set(voices) & set(base["voice_names"]) or base.get("style_names"):
        raise SystemExit("--voices must name --voice, and the base configuration must have neither these voices nor style tags")
    config = {**base, "voice_names": list(base["voice_names"]) + voices, "style_names": styles}
    unvoiced = [t.strip() for t in args.unvoiced_tags.split(",") if t.strip()]
    if unvoiced:
        config["voiceless_style_names"] = unvoiced
    if args.focus:
        config["has_focus_word"] = True
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    summary = {"voice": args.voice, "styles": styles, "plain_tags": sorted(plain),
               "clips": {name: len(rows) for name, rows in splits.items()},
               "hours": {name: round(sum(r["seconds"] for r in rows) / 3600, 3) for name, rows in splits.items()},
               "train_per_tag": dict(Counter(r["style"] for r in splits["train"])),
               "train_hours_per_tag": {t: round(sum(r["seconds"] for r in splits["train"] if r["style"] == t) / 3600, 3) for t in tags},
               "dropped": {f"{tag}: {reason}": n for (tag, reason), n in sorted(dropped.items())}}
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
