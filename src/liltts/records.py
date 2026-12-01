"""JSON text forms, hashes and record files that survive an interrupted run."""

import hashlib
import json
import os
from pathlib import Path


def raw_json(value, strict=False, indent=None):
    """Characters outside ASCII written as themselves."""
    return json.dumps(value, ensure_ascii=False, allow_nan=not strict, indent=indent)


def escaped_json(value, indent=None):
    return json.dumps(value, ensure_ascii=True, indent=indent)


def sha256(data):
    return hashlib.sha256(data.encode("utf-8") if isinstance(data, str) else data).hexdigest()


def record_hash(value):
    """The fingerprint of a record: members sorted by key, non-ASCII escaped."""
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=True))


def text_hash(text):
    return sha256(text.strip())


def file_hash(path, piece=1 << 20):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(piece):
            digest.update(block)
    return digest.hexdigest()


def dec(value, places):
    """Decimal rounding of the exact binary value. A numpy scalar would round its own way
    (scaled, rounded, scaled back), so the value is made a plain float first."""
    return round(float(value), places)


def synchronise(handle):
    handle.flush()
    os.fsync(handle.fileno())


def append_record(handle, value, durable=True):
    handle.write(raw_json(value, strict=True) + "\n")
    handle.flush()
    if durable:
        os.fsync(handle.fileno())


def write_record(path, value):
    """One record under ``path``, complete or not there at all."""
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w", encoding="utf-8") as handle:
        append_record(handle, value)
    os.replace(temporary, path)


def write_lines(path, lines):
    """A file of text lines written anew under a temporary name and renamed."""
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w", encoding="utf-8") as handle:
        handle.writelines(line + "\n" for line in lines)
    os.replace(temporary, path)


def read_record(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def read_records(path):
    """The records of a finished file: cut at line feeds only (other Unicode line
    separators are data inside strings); pieces of white space are no records."""
    pieces = Path(path).read_bytes().split(b"\n")
    return [json.loads(piece) for piece in pieces if piece.strip()]


def recover_records(path):
    """The records of a file that an interrupted run may have left with half a line.

    The half line is cut off the file. Only the single writer of the file may call this.
    """
    path = Path(path)
    if not path.exists():
        return []
    data = path.read_bytes()
    complete = data.rfind(b"\n") + 1
    if complete < len(data):
        with open(path, "r+b") as handle:
            handle.truncate(complete)
            synchronise(handle)
    records = []
    for number, line in enumerate(data[:complete].split(b"\n")[:-1], 1):
        try:
            records.append(json.loads(line))
        except ValueError as error:
            raise ValueError(f"{path}: line {number} is damaged ({error})") from None
    return records


def storable(value):
    """A provenance value as something JSON can hold."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if value == value and abs(value) != float("inf") else str(value)
    if isinstance(value, (bytes, bytearray, memoryview)):
        return {"binary_bytes": len(value), "sha256": sha256(bytes(value))}
    if isinstance(value, dict):
        return {str(key): storable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [storable(item) for item in value]
    raise TypeError(f"unsupported provenance type: {type(value).__name__}")
