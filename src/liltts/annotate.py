"""Annotation: feature manifests -> symbols, frames per symbol and quality measures; accepted and refused rows.

The feature directory is only read. Alignments are journalled row by row, so an interrupted
run continues where it stopped, and a run with other acceptance limits re-applies the rules
to the journal without aligning anything again.
"""

import time
from pathlib import Path

import numpy as np

from . import recogniser as recogniser_module
from .alignment import FRICATIVE_IDS, MIN_PAUSE_FRAMES, VOICELESS_IDS, align, method_record
from .config import data_config
from .features import FEATURE_SPLITS, acoustic_fingerprint, earlier_fingerprint, read_feature_file
from .records import (append_record, dec, escaped_json, file_hash, raw_json, read_record, read_records,
                      record_hash, recover_records, text_hash, write_lines, write_record)
from .text import FRONTEND_IDENTITY, SOUNDING_IDS, SYMBOL_ID, VOWEL_IDS, frontend_fingerprint, phonemize

ANNOTATION_VERSION = 3
# The same inventory and rules under two fingerprints: the hashed record of annotation
# directories made before this package existed carried another module name.
EARLIER_FRONTEND = "62832b0f83e6fc0da311bb152a930384ac4d8ac1092c98910fa406d771c3465a"
KNOWN_FRONTENDS = frozenset({frontend_fingerprint(), EARLIER_FRONTEND})

DEFAULT_LIMITS = {"max_weak_phone_fraction": 0.25, "min_token_probability": 0.5, "max_phone_frames": 70,
                  "min_vowel_voiced": 0.5, "min_phones_per_second": 4.0, "max_phones_per_second": 30.0}
# Stored member of each limit -> the argument of the command that sets it.
LIMIT_ARGUMENTS = {"max_weak_phone_fraction": "weak_sound_share_limit",
                   "min_token_probability": "lowest_symbol_probability", "max_phone_frames": "longest_sound_frames",
                   "min_vowel_voiced": "lowest_vowel_voicing", "min_phones_per_second": "slowest_sounds_per_second",
                   "max_phones_per_second": "fastest_sounds_per_second"}
QUANTILE_MEMBERS = ("token_probability_mean", "weak_phone_fraction", "max_phone_frames", "one_frame_phone_fraction",
                    "phones_per_second", "vowel_voiced", "voiceless_voiced", "pause_voiced", "leading_frames",
                    "trailing_frames", "pause_level_db")
QUANTILES = (0, 1, 5, 25, 50, 75, 95, 99, 100)
FIRST_STAGE = "ctc"
PROBE_KINDS = ("vowel_to_voiceless", "fricative_to_vowel")
PROBE_REACH = 6
JOURNAL_SYNC_EVERY, ALIGNED_REPORT_EVERY = 200, 500


def stage_name(number):
    return f"refined-{number}"


# --- acceptance ---------------------------------------------------------------------------

def rejection_codes(qc, unknown, limits):
    """Why an aligned row is refused; empty for a row that is kept. A value equal to its limit passes."""
    rules = (
        ("unknown_phoneme", bool(unknown)),
        ("weak_alignment", qc["weak_phone_fraction"] > limits["max_weak_phone_fraction"]),
        ("low_confidence", qc["token_probability_mean"] < limits["min_token_probability"]),
        ("overlong_phone", qc["max_phone_frames"] > limits["max_phone_frames"]),
        ("vowels_not_voiced", qc["vowel_voiced"] is not None and qc["vowel_voiced"] < limits["min_vowel_voiced"]),
        ("implausible_rate", qc["phones_per_second"] < limits["min_phones_per_second"]
         or qc["phones_per_second"] > limits["max_phones_per_second"]),
    )
    return [code for code, fires in rules if fires]


# --- voicing-flip probe ------------------------------------------------------------------------

def voicing_flips(ids, counts, voiced):
    """(kind, shift or None) for every boundary where voicing must switch: how far the nearest
    switch of the pitch tracker's flag lies from the aligned boundary, in frames."""
    results, frames = [], len(voiced)
    ends = np.cumsum(counts)
    owning = [(n, int(end)) for n, count, end in zip(ids, counts, ends) if count > 0]
    for (before, boundary), (after, _) in zip(owning, owning[1:]):
        if before in VOWEL_IDS and after in VOICELESS_IDS:
            kind, expected = PROBE_KINDS[0], (True, False)
        elif before in FRICATIVE_IDS and after in VOWEL_IDS:
            kind, expected = PROBE_KINDS[1], (False, True)
        else:
            continue
        found = None
        for shift in sorted(range(-PROBE_REACH, PROBE_REACH + 1), key=lambda d: (abs(d), d)):
            frame = boundary + shift
            if 0 < frame < frames and (bool(voiced[frame - 1]), bool(voiced[frame])) == expected:
                found = shift
                break
        results.append((kind, found))
    return results


def probe_summary(results):
    """The probe of one voice in one stage; a voice without rows passes ``None``."""
    if results is None:
        return {}
    summary = {}
    for kind in PROBE_KINDS:
        values = [shift for found_kind, shift in results if found_kind == kind]
        found = np.array([shift for shift in values if shift is not None])
        entry = {"boundaries": len(values), "flip_found": dec(len(found) / max(len(values), 1), 4)}
        if len(found):
            entry.update(mean_offset_frames=dec(found.mean(), 3), mean_abs_frames=dec(np.abs(found).mean(), 3),
                         within_1_frame=dec(np.mean(np.abs(found) <= 1), 4),
                         within_2_frames=dec(np.mean(np.abs(found) <= 2), 4))
        summary[kind] = entry
    return summary


# --- statistics --------------------------------------------------------------------------------

def quantiles(values):
    if not values:
        return None
    return {str(q): dec(np.percentile(values, q), 4) for q in QUANTILES}


def split_summary(accepted, rejected, aligned_qc, config):
    reasons = {}
    for row in rejected:
        for reason in row["reasons"]:
            kind = reason.split(":")[0]     # every alignment failure counts under its error type
            reasons[kind] = reasons.get(kind, 0) + 1
    frames = sum(row["frames"] for row in accepted)
    return {
        "accepted": len(accepted), "rejected": len(rejected),
        "accepted_by_voice": {voice: sum(row["speaker"] == voice for row in accepted) for voice in config.voice_names},
        "accepted_hours": dec(frames * config.frame_shift_samples / config.sampling_rate_hz / 3600, 3),
        "rejection_reasons": reasons,
        "qc_quantiles": {member: quantiles([qc[member] for qc in aligned_qc if qc[member] is not None])
                         for member in QUANTILE_MEMBERS},
    }


def duration_statistics(accepted, config):
    """(frames per sounding symbol by voice, how often pause-capable symbols own frames) over the accepted rows."""
    by_voice, pauses = {voice: {} for voice in config.voice_names}, {}
    for row in accepted:
        for symbol, n, count in zip(row["symbols"].split(" "), row["tokens"], row["durations"]):
            if n in SOUNDING_IDS:
                by_voice[row["speaker"]].setdefault(symbol, []).append(count)
            else:
                entry = pauses.setdefault(symbol, [0, 0])
                entry[0] += 1
                entry[1] += count > 0
    phones = {}
    for voice, symbols in by_voice.items():
        # A stable sort: symbols seen equally often keep the order of their first occurrence.
        ordered = sorted(symbols.items(), key=lambda item: -len(item[1]))
        phones[voice] = {symbol: {"count": len(counts), "mean": dec(np.mean(counts), 2),
                                  "median": float(np.median(counts)),
                                  "one_frame": dec(np.mean(np.array(counts) == 1), 3)}
                         for symbol, counts in ordered}
    return phones, {symbol: {"count": seen, "with_frames": dec(owning / seen, 4)}
                    for symbol, (seen, owning) in pauses.items()}


# --- the command ---------------------------------------------------------------------------------

def _same_identity(stored, new):
    if stored == new:
        return True
    if not isinstance(stored, dict) or not {stored.get("frontend"), new["frontend"]} <= KNOWN_FRONTENDS:
        return False
    return {**stored, "frontend": new["frontend"]} == new


def annotate(features, output, source_revision, config=None, device="cuda", splits=FEATURE_SPLITS, limit=None,
             resume=False, retime=0, retime_band=4, stage=FIRST_STAGE, shortest_pause_frames=MIN_PAUSE_FRAMES,
             limits=None, out=None):
    """Write or re-evaluate an annotation directory; returns its completion record."""
    config = data_config() if config is None else config
    features, output, splits = Path(features), Path(output), list(splits)
    limits = {**DEFAULT_LIMITS, **(limits or {})}
    started = time.monotonic()

    def log(message):
        print(escaped_json({"elapsed": dec(time.monotonic() - started, 1), "message": message}), file=out, flush=True)

    stages = [FIRST_STAGE] + [stage_name(p) for p in range(1, retime + 1)]
    if stage not in stages:
        raise ValueError(f"unknown stage {stage!r}; this run has: {', '.join(stages)}")

    # Feature manifests.
    fingerprint = acoustic_fingerprint(config)
    rows = {}
    for split in splits:
        status = features / f"{split}.preparation.json"
        if not status.exists() or read_record(status).get("complete") is not True:
            raise ValueError(f"{features}: the preparation of {split} is not complete")
        rows[split] = read_records(features / f"{split}.jsonl")
        for row in rows[split]:
            compatible = row["acoustic"] == fingerprint if "acoustic" in row \
                else row.get("features") == earlier_fingerprint(config)
            if not compatible:
                raise ValueError(f"{features}: row {row['id']} of {split} was made with other acoustic settings")
            if row["speaker"] not in config.voice_names:
                raise ValueError(f"{features}: row {row['id']} of {split} has the unknown voice {row['speaker']!r}")
        if limit:
            rows[split] = rows[split][:limit]

    # Identity. The recogniser comes first: its revision is part of it.
    recogniser = recogniser_module.load(device)
    label_of = recogniser_module.label_ids(recogniser.vocabulary)
    identity = {"annotation_version": ANNOTATION_VERSION, "acoustic": fingerprint, "frontend": frontend_fingerprint(),
                "phonemizer": FRONTEND_IDENTITY["frontend_version"],
                "aligner": {"model": recogniser_module.NAME, "revision": recogniser.revision},
                "alignment": method_record(shortest_pause_frames), "dataset_revision": source_revision, "limit": limit,
                "sources": {split: file_hash(features / f"{split}.jsonl") for split in splits}}
    annotation = record_hash(identity)
    status_path = output / "annotations.json"
    if status_path.exists():
        if not resume:
            raise ValueError(f"{status_path} exists; re-evaluate or continue it with --resume")
        stored = read_record(status_path)
        if not _same_identity(stored.get("identity"), identity):
            raise ValueError(f"{status_path}: these annotations are stale (features, front end, aligner or flags "
                             "changed); a new directory is needed")
        # A directory keeps the front-end value and the fingerprint it was created with.
        identity, annotation = stored["identity"], stored["fingerprint"]
    output.mkdir(parents=True, exist_ok=True)
    write_record(status_path, {"identity": identity, "fingerprint": annotation, "complete": False})
    (output / "raw").mkdir(exist_ok=True)

    # Symbols of every different transcript.
    phonemes = {}
    for record in recover_records(output / "phonemes.jsonl"):
        phonemes[record["text_hash"]] = {**record, "ids": [SYMBOL_ID[symbol] for symbol in record["symbols"]]}
    new_texts = {}
    for split in splits:
        for row in rows[split]:
            if row["text_hash"] != text_hash(row["text"]):
                raise ValueError(f"{features}: the text hash of row {row['id']} does not belong to its text")
            if row["text_hash"] not in phonemes:
                new_texts.setdefault(row["text_hash"], row["text"])
    if new_texts:
        log(f"{len(new_texts)} transcripts go through the front end")
        with open(output / "phonemes.jsonl", "a", encoding="utf-8") as handle:
            for key, text in new_texts.items():
                # Training transcripts carry their own stress marks: automatic stress stays off.
                spoken = phonemize(text, auto_stress=False)
                record = {"text_hash": key, "symbols": spoken.symbols, "stress": spoken.stress,
                          "unknown": spoken.unknown}
                append_record(handle, record, durable=False)
                phonemes[key] = {**record, "ids": spoken.ids}
    seen = {}
    for split in splits:
        for row in rows[split]:
            if seen.setdefault(row["text_hash"], split) != split:
                raise ValueError(f"a sentence occurs in both {seen[row['text_hash']]} and {split}: {row['text']!r}")

    # Alignment journal.
    journal, voiced = {}, {}

    def stored_voicing(row):
        if row["id"] not in voiced:
            voiced[row["id"]] = (read_feature_file(features / row["path"])["prosody"][:, 1] > 0.5).numpy()
        return voiced[row["id"]]

    for split in splits:
        path = output / "raw" / f"{split}.jsonl"
        records = journal[split] = {record["id"]: record for record in recover_records(path)}
        pending = [row for row in rows[split] if row["id"] not in records]
        log(f"{split}: {len(pending)} rows to align, {len(rows[split]) - len(pending)} in the journal")
        with open(path, "a", encoding="utf-8") as handle:
            for number, row in enumerate(pending, 1):
                stored = read_feature_file(features / row["path"])
                try:
                    if len(stored["mel"]) != row["frames"]:
                        raise ValueError("frame count differs from the manifest")
                    voiced[row["id"]] = (stored["prosody"][:, 1] > 0.5).numpy()
                    counts, qc = align(recogniser, label_of, phonemes[row["text_hash"]]["ids"], row["frames"],
                                       stored["wave"].numpy(), stored["prosody"][:, 1].numpy(), config,
                                       shortest_pause_frames)
                    record = {"id": row["id"], "ok": True, "durations": counts, "qc": qc}
                except (ValueError, RuntimeError) as error:
                    # Also a failure of the device: journalled, and not tried again on resume.
                    record = {"id": row["id"], "ok": False, "reason": f"{type(error).__name__}: {error}"}
                append_record(handle, record, durable=number % JOURNAL_SYNC_EVERY == 0 or number == len(pending))
                records[row["id"]] = record
                if number % ALIGNED_REPORT_EVERY == 0:
                    log(f"{split}: {number} of {len(pending)} rows aligned")
    recogniser.release()

    # Stages: named sets of frame counts for the aligned rows.
    aligned = {split: [row for row in rows[split] if journal[split][row["id"]]["ok"]] for split in splits}
    counts_of = {FIRST_STAGE: {row["id"]: journal[split][row["id"]]["durations"]
                               for split in splits for row in aligned[split]}}
    if retime:
        files = {p: {split: output / stage_name(p) / f"{split}.jsonl" for split in splits}
                 for p in range(1, retime + 1)}
        if all(path.exists() for passes in files.values() for path in passes.values()):
            for p, passes in files.items():
                counts_of[stage_name(p)] = {record["id"]: record["durations"]
                                            for path in passes.values() for record in recover_records(path)}
        else:
            from .refine import refine_counts

            log("refinement starts")
            ordered = [row for split in splits for row in aligned[split]]
            refined = refine_counts(
                [{"ids": phonemes[row["text_hash"]]["ids"], "counts": counts_of[FIRST_STAGE][row["id"]],
                  "mel": read_feature_file(features / row["path"])["mel"],
                  "voice": config.voice_names.index(row["speaker"]), "text_hash": row["text_hash"]}
                 for row in ordered], config, retime, retime_band, device, log)
            for p, passes in files.items():
                counts_of[stage_name(p)] = {row["id"]: counts for row, counts in zip(ordered, refined[p - 1])}
                for split, path in passes.items():
                    path.parent.mkdir(exist_ok=True)
                    write_lines(path, [escaped_json({"id": row["id"], "durations": counts_of[stage_name(p)][row["id"]]})
                                       for row in aligned[split]])

    # Timing probe: per stage and voice, over every aligned row.
    probe = {}
    for name in stages:
        results = {}
        for split in splits:
            for row in aligned[split]:
                results.setdefault(row["speaker"], []).extend(voicing_flips(
                    phonemes[row["text_hash"]]["ids"], counts_of[name][row["id"]], stored_voicing(row)))
        probe[name] = {voice: probe_summary(results.get(voice)) for voice in config.voice_names}
        log({"timing_probe": name, **probe[name]})

    # Acceptance and the final manifests.
    accepted, summaries = {}, {}
    for split in splits:
        accepted[split], rejected = [], []
        for row in rows[split]:
            record, spoken = journal[split][row["id"]], phonemes[row["text_hash"]]
            refused = {"id": row["id"], "speaker": row["speaker"], "text": row["text"]}
            if not record["ok"]:
                rejected.append({**refused, "reasons": [record["reason"]]})
                continue
            counts = counts_of[stage][row["id"]]
            if sum(counts) != row["frames"] or len(counts) != len(spoken["ids"]):
                raise ValueError(f"the frame counts of row {row['id']} do not fit its frames or its symbols")
            codes = rejection_codes(record["qc"], spoken["unknown"], limits)
            if codes:
                rejected.append({**refused, "reasons": codes, "qc": record["qc"]})
                continue
            accepted[split].append({
                "id": row["id"], "split": split, "speaker": row["speaker"], "text": row["text"],
                "text_hash": row["text_hash"], "path": row["path"], "frames": row["frames"],
                "symbols": " ".join(spoken["symbols"]), "tokens": spoken["ids"], "stress": spoken["stress"],
                "durations": counts, "unknown": spoken["unknown"], "qc": record["qc"],
                "provenance": {**row.get("provenance", {}), "dataset_revision": source_revision},
                "acoustic": fingerprint, "frontend": identity["frontend"], "annotation": annotation})
        write_lines(output / f"{split}.jsonl", map(raw_json, accepted[split]))
        write_lines(output / f"{split}.rejected.jsonl", map(raw_json, rejected))
        summaries[split] = split_summary(accepted[split], rejected,
                                         [journal[split][row["id"]]["qc"] for row in aligned[split]], config)

    phones, pauses = duration_statistics([row for split in splits for row in accepted[split]], config)
    write_record(output / "summary.json", {"limits": limits, "stage": stage, "timing_probe": probe,
                                           "splits": summaries, "phone_duration_frames": phones,
                                           "pause_tokens": pauses})
    # A trial run or a run over some of the splits is never complete: the dataset refuses it.
    complete = not limit and set(splits) == set(FEATURE_SPLITS)
    result = {"identity": identity, "fingerprint": annotation, "complete": complete, "stage": stage,
              "acoustic_root": str(features.resolve()), "limits": limits,
              "counts": {split: len(accepted[split]) for split in splits}}
    write_record(status_path, result)
    log({"complete": complete, **{split: {member: value for member, value in summaries[split].items()
                                          if member != "qc_quantiles"} for split in splits}})
    return result


def main(args):
    limits = {member: getattr(args, argument) for member, argument in LIMIT_ARGUMENTS.items()}
    annotate(args.features, args.output, args.source_revision, data_config(args.config), args.device, args.splits,
             args.limit, args.resume, args.retime, args.retime_band, args.stage, args.shortest_pause_frames, limits)
    return 0
