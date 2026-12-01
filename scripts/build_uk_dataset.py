"""Build the input manifests of ``liltts prepare`` from a Ukrainian reader corpus.

Source: ``<root>/reader_ds_with_stress_and_wavs.txt``, pipe-separated
``path|speaker_number|plain_text|duration|stressed_text``. The stressed column
carries ``ˈ`` after the stressed vowel. Its known defects are repaired here:

* apostrophes were stripped from the source text (``пять``, ``імя``,
  ``зявляється``). They are restored, keeping the stress marks, from the
  scripts the voices read (``<root>/../read_scripts/<voice>/<voice>.txt``, which
  still have them), then from the ``ukrainian-word-stress`` lexicon;
* the corpus was stressed by looking up whitespace tokens in its own
  dictionary (``scripts/stressified_words_from_ds.txt``), so every word with
  punctuation attached (``спокій.``) or a hyphen (``коли-небудь``) stayed
  unmarked: a quarter of all polysyllables. They are looked up again in the
  same dictionary; all other marks are kept as they are (in a word with two
  marks the phonemizer uses the first).

Clips whose text cannot match the audio (characters per second out of range)
are dropped; the aligner gates the rest. Splits are made by sentence.

    python scripts/build_uk_dataset.py --root <corpus root> --output DIR
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from liltts import ukrainian  # noqa: E402

STRESS = ukrainian.STRESS
VOWELS = set("аеєиіїоуюяАЕЄИІЇОУЮЯ")
WORD = re.compile(r"[А-Яа-яІіЇїЄєҐґ'ˈ]+")


APOSTROPHES = re.compile(r"[`’ʼ'ʹ′]")


def source_apostrophes(directory):
    """``{word without apostrophe: apostrophe index}`` from the read scripts."""
    forms = defaultdict(Counter)
    for path in sorted(directory.glob("*/*.txt")):
        for word in re.findall(r"[А-Яа-яІіЇїЄєҐґ`’ʼ'ʹ′]+", path.read_text(encoding="utf-8", errors="replace")):
            word = APOSTROPHES.sub("'", word).strip("'").lower()
            if "'" in word and word.count("'") == 1:
                forms[word.replace("'", "")][word.index("'")] += 1
    return {key: counts.most_common(1)[0][0] for key, counts in forms.items()}


def restore_from_source(token, table, stats):
    letters = token.replace(STRESS, "")
    key = letters.lower()
    if "'" in key or key not in table:
        return token
    index = [j for j, c in enumerate(token) if c != STRESS][table[key]]
    stats["apostrophe_from_scripts"] += 1
    return token[:index] + "'" + token[index:]


def stress_dictionary(directory):
    """The corpus' own ``word|stressed`` dictionaries (``scripts/stressified_words_from_ds*.txt``)."""
    table = {}
    for name in ("stressified_words_from_ds_2.txt", "stressified_words_from_ds.txt"):   # the second wins
        path = directory / name
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split("|")
                if len(parts) == 2 and STRESS in parts[1] and parts[1].replace(STRESS, "") == parts[0]:
                    table[parts[0]] = parts[1]
    return table


def stress_from_dictionary(token, table, stats):
    """The corpus was stressed by a lookup of whitespace tokens, so a word with
    punctuation attached (``спокій.``) or a hyphen (``коли-небудь``) never got
    its mark. Look such words up again without the punctuation. A marked word
    is kept as it is; in ``колиˈ-небудь`` only the unmarked half is looked up."""
    def part(match):
        word = match.group(0)
        if STRESS in word:
            return word
        found = table.get(word) or table.get(word.lower())
        if found is None and word[:1].isupper():
            lower = table.get(word[:1].lower() + word[1:])
            found = lower[:1].upper() + lower[1:] if lower else None
        if found is None or found.replace(STRESS, "").lower() != word.lower():
            return word
        stats["stress_from_dictionary"] += 1
        return "".join(w if w != STRESS else STRESS for w in _merge_case(word, found))
    return re.sub(r"[А-Яа-яІіЇїЄєҐґˈ]+", part, token)


def _merge_case(word, stressed):
    """``stressed`` with the letter case of ``word``."""
    out, i = [], 0
    for char in stressed:
        if char == STRESS:
            out.append(char)
        else:
            out.append(word[i])
            i += 1
    return out


def repair_text(text, stats, table, stresses):
    text = " ".join(stress_from_dictionary(token, stresses, stats) for token in text.split(" "))
    text = APOSTROPHES.sub("'", text)
    text = WORD.sub(lambda m: restore_from_source(m.group(0), table, stats), text)
    before = text.count("'")
    text = ukrainian.restore_apostrophes(text)
    stats["apostrophe_from_lexicon"] += text.count("'") - before
    stats["apostrophes"] += text.count("'")
    stats["words_with_two_marks"] += len(re.findall(r"\S*ˈ\S*ˈ\S*", text))
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source", default="reader_ds_with_stress_and_wavs.txt")
    parser.add_argument("--scripts", type=Path, help="Directory of <voice>/<voice>.txt read scripts (default: <root>/../read_scripts)")
    parser.add_argument("--stress-scripts", type=Path, help="Directory of the corpus' stress dictionaries (default: <root>/scripts)")
    parser.add_argument("--voices", nargs="*", help="Keep only these voices (default: all)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-seconds", type=float, default=1.0)
    parser.add_argument("--longest-seconds", type=float, default=20.0)
    parser.add_argument("--min-rate", type=float, default=9.0, help="Letters per second")
    parser.add_argument("--max-rate", type=float, default=21.0)
    parser.add_argument("--train-per-speaker", type=int, default=0, help="Cap of train clips per voice (0: all)")
    parser.add_argument("--heldout-per-speaker", type=int, default=8, help="Validation and test clips per voice")
    parser.add_argument("--seed", type=int, default=20261117)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    stats = Counter()
    table = source_apostrophes(args.scripts or args.root.parent / "read_scripts")
    stresses = stress_dictionary(args.stress_scripts or args.root / "scripts")
    stats["stress_dictionary_words"] = len(stresses)
    stats["apostrophe_words_in_scripts"] = len(table)
    rows = []
    for line in (args.root / args.source).read_text(encoding="utf-8").splitlines():
        parts = line.split("|")
        if len(parts) != 5:
            stats["bad_line"] += 1
            continue
        path, _, plain, seconds, stressed = parts
        # ``wavs/<voice>_segment_<n>.wav`` in the assembled corpus, ``<voice>/segment_<n>.wav`` in the segmenter's output
        name = Path(path).stem
        speaker = name.split("_segment_")[0] if "_segment_" in name else Path(path).parent.name
        if "_segment_" not in name:
            name = f"{speaker.replace(' ', '_')}_r2_{name.split('_')[-1]}"
        if args.voices and speaker not in args.voices:
            continue
        seconds = float(seconds)
        letters = sum(c.isalpha() for c in plain)
        if not args.min_seconds <= seconds <= args.longest_seconds:
            stats["drop_duration"] += 1
            continue
        if not args.min_rate <= letters / seconds <= args.max_rate:
            stats["drop_rate"] += 1
            continue
        if (args.root / path).stat().st_size <= 44:      # 22% of the wavs are empty files
            stats["drop_empty_wav"] += 1
            continue
        if any(c.isdigit() for c in plain):
            stats["has_digits"] += 1
        text = repair_text(stressed.strip(), stats, table, stresses)
        key = hashlib.sha256(re.sub(r"[^\w]", "", plain.lower()).encode()).hexdigest()
        rows.append({"id": name, "text": text, "voice_id": speaker, "audio": str(args.root / path),
                     "text_key": key, "seconds": round(seconds, 3)})
    # Split by sentence: a held-out sentence is in no other split, whoever reads it.
    keys = sorted({r["text_key"] for r in rows})
    by_key = {k: int(k[:8], 16) % 1000 for k in keys}
    pools = {"validation": defaultdict(list), "test": defaultdict(list), "train": defaultdict(list)}
    for row in rows:
        bucket = by_key[row["text_key"]]
        split = "validation" if bucket < 10 else "test" if bucket < 20 else "train"
        pools[split][row["voice_id"]].append(row)
    generator = random.Random(args.seed)
    speakers = sorted({r["voice_id"] for r in rows})
    summary = {"speakers": speakers, "repairs": dict(stats), "splits": {}}
    for split, pool in pools.items():
        cap = args.heldout_per_speaker if split != "train" else args.train_per_speaker
        chosen = []
        for speaker in speakers:
            items = sorted(pool[speaker], key=lambda r: r["id"])
            generator.shuffle(items)
            chosen += items[:cap] if cap else items
        if split != "train":
            # never let a held-out sentence leak: drop train rows sharing its text
            held = {r["text_key"] for r in chosen}
            for speaker in speakers:
                pools["train"][speaker] = [r for r in pools["train"][speaker] if r["text_key"] not in held]
        with (args.output / f"{split}.jsonl").open("w", encoding="utf-8") as stream:
            for row in chosen:
                stream.write(json.dumps({**{k: v for k, v in row.items() if k != "text_key"}, "split": split}, ensure_ascii=False) + "\n")
        summary["splits"][split] = {"clips": len(chosen), "hours": round(sum(r["seconds"] for r in chosen) / 3600, 2)}
    from liltts.config import Config
    config = Config(voice_names=tuple(speakers))
    (args.output / "config.json").write_text(json.dumps(config.to_dict(), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
