"""Feature preparation: recordings with transcripts -> one feature file per recording and a manifest per split.

Symbols are not looked at here; they are a separate layer (annotate.py), so the costly
signal analysis survives any change of the front end or of the aligner.
"""

import fcntl
import io
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from .config import data_config
from .features import acoustic_fingerprint, acoustic_record, analyse, frame_count, write_feature_file
from .records import (append_record, escaped_json, file_hash, raw_json, read_record, recover_records, sha256,
                      storable, synchronise, text_hash, write_record)

PROVENANCE = ("text_id", "origin", "source_id", "source_license", "source_url", "teacher_model", "reference_audio")
SHORTEST_FRAMES = 32
LOUDEST_PEAK, QUIETEST_RMS = 1.01, 1e-5
GROUP_PER_WORKER = 8
SYNC_EVERY, REPORT_EVERY = 500, 2000
PARQUET_BATCH = 16


def reason_of(error):
    return f"{type(error).__name__}: {error}"


# --- input rows ------------------------------------------------------------------------

def input_rows(path):
    """(row, parse error) for every row of an input file; exactly one of the two is None."""
    path = Path(path)
    if path.suffix == ".jsonl":
        with open(path, "rb") as handle:
            for line in handle.read().decode("utf-8").split("\n"):
                if not line.strip():
                    continue
                try:
                    yield json.loads(line + "\n"), None
                except ValueError as error:
                    yield None, error
    else:
        import pyarrow.parquet

        for batch in pyarrow.parquet.ParquetFile(path).iter_batches(batch_size=PARQUET_BATCH):
            for row in batch.to_pylist():
                yield row, None


def audio_source(audio, folder):
    """Bytes of a sound file, or the path of one (relative paths start at the input file's folder)."""
    if isinstance(audio, dict):
        if audio["bytes"] is not None:
            return bytes(audio["bytes"])
        audio = audio["path"]
    return str(folder / audio)


# --- one recording (runs in a worker process) ---------------------------------------------

def read_audio(source, config):
    """The admissible mono samples of a sound file; a ValueError names why it is refused."""
    import soundfile

    samples, rate = soundfile.read(io.BytesIO(source) if isinstance(source, bytes) else source, dtype="float32")
    if samples.ndim == 2:
        samples = samples.mean(axis=1)
    if rate != config.sampling_rate_hz:
        raise ValueError(f"expected {config.sampling_rate_hz} Hz; got {rate}. Resample explicitly before preparation")
    if not SHORTEST_FRAMES <= frame_count(len(samples), config) <= config.frame_limit:
        raise ValueError("audio duration outside admission limits")
    if not np.isfinite(samples).all():
        raise ValueError("expected finite mono audio")
    peak, rms = np.abs(samples).max(), np.sqrt(np.mean(samples * samples))
    if peak > LOUDEST_PEAK or rms < QUIETEST_RMS:
        raise ValueError("audio is clipped/out of range or effectively silent")
    return samples


def compute(task):
    """(audio source, feature file, voice id, configuration) -> number of frames, or the reason of a refusal."""
    source, target, voice_id, config = task
    try:
        wave, mel, prosody = analyse(read_audio(source, config), config)
    except Exception as error:      # whatever the decoder or the analysis raises refuses this row only
        return reason_of(error)
    write_feature_file(target, wave, mel, prosody, voice_id)    # a full disk must stop the run, not refuse rows
    return len(mel)


# --- the command ----------------------------------------------------------------------

@contextmanager
def split_lock(path):
    """Two preparations of one split must not run at once; different splits may."""
    with open(path, "a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise RuntimeError(f"{path}: another preparation of this split is running") from None
        yield


def prepare(inputs, output, split, transcript_column="text", voice_column="voice_id", config=None, resume=False,
            workers=1, out=None):
    """Prepare one split; returns (accepted, rejected) counted over this and earlier runs."""
    config = data_config() if config is None else config
    inputs, output = [str(path) for path in inputs], Path(output)
    for path in inputs:
        if Path(path).suffix not in (".jsonl", ".parquet"):
            raise ValueError(f"{path}: input files are .jsonl or .parquet")
    output.mkdir(parents=True, exist_ok=True)
    with split_lock(output / f"{split}.lock"):
        return _prepare(inputs, output, split, transcript_column, voice_column, config, resume, workers, out)


def _prepare(inputs, output, split, transcript_column, voice_column, config, resume, workers, out):
    voices, fingerprint = config.voice_names, acoustic_fingerprint(config)
    identity = {"acoustic": fingerprint,
                "sources": [{"path": str(Path(path).resolve()), "sha256": file_hash(path)} for path in inputs],
                "text_column": transcript_column, "speaker_column": voice_column, "speakers": list(voices),
                "admission": {"max_frames": config.frame_limit, "min_frames": SHORTEST_FRAMES}}
    status_path, accepted_path = output / f"{split}.preparation.json", output / f"{split}.jsonl"
    rejected_path = output / f"{split}.rejected.jsonl"
    if status_path.exists():
        if not resume:
            raise ValueError(f"{status_path}: this split is already prepared; continue it with --resume")
        if read_record(status_path).get("identity") != identity:
            raise ValueError(f"{status_path}: inputs, settings or limits changed since this split was started")
    elif accepted_path.exists() or rejected_path.exists():
        raise ValueError(f"{output}: rows of {split} exist without {status_path.name}")
    settings_path = output / "features.json"
    if settings_path.exists() and read_record(settings_path).get("fingerprint") != fingerprint:
        raise ValueError(f"{settings_path}: this directory holds features made with other acoustic settings")
    write_record(settings_path, {"fingerprint": fingerprint, "fields": acoustic_record(config)})
    write_record(status_path, {"identity": identity, "complete": False})

    (output / split).mkdir(exist_ok=True)
    earlier_accepted, earlier_rejected = recover_records(accepted_path), recover_records(rejected_path)
    for row in earlier_accepted:
        if not (output / row["path"]).is_file():
            raise ValueError(f"{output / row['path']}: the feature file of an accepted row is missing")
    done = {row["record_key"] for row in earlier_accepted + earlier_rejected}
    taken = {row["id"] for row in earlier_accepted}
    counts = {"processed": 0, "accepted": len(earlier_accepted), "rejected": len(earlier_rejected)}

    def admit(row, parse_error, key, source, folder):
        """The manifest entry (still without its frame count) and the task of a row that passes the cheap checks."""
        if not isinstance(row, dict):
            if parse_error is not None:
                raise ValueError(str(parse_error))
            raise ValueError("row must be an object")
        name = row.get("id")
        if not isinstance(name, str) or not name:
            raise ValueError("row must have a stable nonempty string id")
        if name in taken:
            raise ValueError("duplicate id")
        if "split" in row and row["split"] != split:
            raise ValueError("row split differs from --split")
        text, voice = row[transcript_column], row[voice_column]
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a nonempty string")
        if voice not in voices:
            raise ValueError(f"unknown speaker {voice!r}; expected {tuple(voices)!r}")
        provenance = {member: storable(row[member]) for member in PROVENANCE if member in row}
        audio = audio_source(row["audio"], folder)
        path = f"{split}/{sha256(name)}.pt"
        entry = {"record_key": key, "id": name, "path": path, "acoustic": fingerprint, "text_hash": text_hash(text),
                 "text": text, "speaker": voice, "source_file": source, "provenance": provenance}
        raw_json(entry, strict=True).encode("utf-8")
        return entry, (audio, str(output / path), voices.index(voice), config)

    with open(accepted_path, "a", encoding="utf-8") as accepted, \
            open(rejected_path, "a", encoding="utf-8") as rejected:

        def finish(entry, outcome):
            counts["processed"] += 1
            if isinstance(outcome, str):
                counts["rejected"] += 1
                append_record(rejected, {"record_key": entry["record_key"], "id": str(entry["id"]),
                                         "source": entry["source_file"], "reason": outcome})
            else:
                counts["accepted"] += 1
                # A lost tail of accepted rows is recomputed on resume, so most of them skip the costly sync.
                append_record(accepted, {**entry, "frames": outcome},
                              durable=counts["processed"] % SYNC_EVERY == 0)
            if counts["processed"] % REPORT_EVERY == 0:
                print(escaped_json(counts), file=out, flush=True)

        pool = ProcessPoolExecutor(workers, mp_context=get_context("spawn")) if workers > 1 else None
        group = []

        def flush_group():
            outcomes = pool.map(compute, [task for _, task in group])
            for (entry, _), outcome in zip(group, outcomes):
                finish(entry, outcome)
            group.clear()

        try:
            for file_number, source in enumerate(inputs):
                folder = Path(source).parent
                for row_number, (row, parse_error) in enumerate(input_rows(source)):
                    key = f"{file_number}:{row_number}"
                    if key in done:
                        continue
                    try:
                        entry, task = admit(row, parse_error, key, source, folder)
                    except Exception as error:
                        found = row.get("id") if isinstance(row, dict) else None
                        finish({"record_key": key, "id": found, "source_file": source}, reason_of(error))
                        continue
                    taken.add(entry["id"])      # also when the audio is refused later: a second row stays a duplicate
                    if pool is None:
                        finish(entry, compute(task))
                    else:
                        group.append((entry, task))
                        if len(group) == GROUP_PER_WORKER * workers:
                            flush_group()
            if group:
                flush_group()
        finally:
            if pool is not None:
                pool.shutdown()
        synchronise(accepted)
        synchronise(rejected)

    write_record(status_path, {"identity": identity, "complete": True, "accepted": counts["accepted"],
                               "rejected": counts["rejected"]})
    print(escaped_json({"accepted": counts["accepted"], "rejected": counts["rejected"],
                        "manifest": str(accepted_path)}), file=out, flush=True)
    return counts["accepted"], counts["rejected"]


def main(args):
    accepted, _ = prepare(args.inputs, args.output, args.split, args.transcript_column, args.voice_column,
                          data_config(args.config), args.resume, args.workers)
    if not accepted:
        print("no row was accepted", file=sys.stderr)
        return 1
    return 0
