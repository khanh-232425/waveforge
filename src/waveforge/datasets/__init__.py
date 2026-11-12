"""Dataset imports, identities, and connected-component split assignment."""

import csv
import hashlib
import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from waveforge.audio import content_hash
from waveforge.config import integer

SPLITS = ("train", "validation", "test")


@dataclass(frozen=True)
class DatasetRecord:
    path: str
    source_id: str
    content_sha256: str
    group_id: str | None = None
    label_json: str = "null"
    transcript: str | None = None
    split: str | None = None
    track: int = 0

    def __post_init__(self) -> None:
        if not self.source_id or not self.content_sha256:
            raise ValueError("Dataset records require source ID and content hash")
        if self.split is not None and self.split not in SPLITS:
            raise ValueError(f"Unknown split {self.split}; use {SPLITS}")
        if type(self.track) is not int or self.track < 0:
            raise ValueError("track must be a nonnegative integer")
        if self.transcript is not None and not isinstance(self.transcript, str):
            raise ValueError("Only untimed text transcripts are supported")
        json.dumps(json.loads(self.label_json), allow_nan=False)

    @classmethod
    def from_row(cls, row: dict[str, Any], base: Path) -> "DatasetRecord":
        allowed = {"path", "source_id", "group_id", "label", "transcript", "split", "track"}
        if set(row) - allowed:
            raise ValueError(
                f"Unsupported manifest fields {set(row) - allowed}; "
                "timestamped annotations are not supported"
            )
        if not isinstance(row.get("path"), str) or not row["path"]:
            raise ValueError("Every manifest row requires an explicit path")
        path = (base / row["path"]).resolve()
        if not path.is_file():
            raise ValueError(f"Missing source: {path}")
        digest = content_hash(path)
        # Content alone does not identify distinct manifest rows; default path IDs are stable
        # under input reordering, while duplicate content still joins leakage groups.
        source_id = row.get("source_id") or hashlib.sha256(str(path).encode()).hexdigest()
        if not isinstance(source_id, str) or not isinstance(row.get("group_id") or "", str):
            raise ValueError("source_id and group_id must be strings")
        raw_track = row.get("track")
        if raw_track in (None, ""):
            track = 0
        elif type(raw_track) is int or (isinstance(raw_track, str) and raw_track.isdecimal()):
            track = int(raw_track)
        else:
            raise ValueError("track must be a nonnegative integer, not a fractional value")
        return cls(
            str(path),
            source_id,
            digest,
            row.get("group_id") or None,
            json.dumps(row.get("label"), sort_keys=True, allow_nan=False),
            row.get("transcript") or None,
            row.get("split") or None,
            track,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_records(records: list[DatasetRecord] | tuple[DatasetRecord, ...]) -> None:
    if not records:
        raise ValueError("Dataset contains no sources")
    ids: set[str] = set()
    annotations: dict[tuple[str, int], tuple[str, str | None]] = {}
    for r in records:
        if r.source_id in ids:
            raise ValueError(f"Duplicate source_id: {r.source_id}")
        ids.add(r.source_id)
        key = (r.content_sha256, r.track)
        value = (r.label_json, r.transcript)
        if key in annotations and annotations[key] != value:
            raise ValueError("Exact duplicate content has conflicting labels/transcripts")
        annotations[key] = value


def import_manifest(path: str | Path) -> list[DatasetRecord]:
    path = Path(path).resolve()
    records = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = (
            csv.DictReader(stream)
            if path.suffix.lower() == ".csv"
            else (json.loads(line) for line in stream if line.strip())
        )
        for i, row in enumerate(rows, start=1):
            try:
                records.append(DatasetRecord.from_row(row, path.parent))
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Manifest row {i}: {exc}") from exc
    validate_records(records)
    return records


def import_paths(paths: list[str | Path]) -> list[DatasetRecord]:
    records = [DatasetRecord.from_row({"path": str(Path(p).resolve())}, Path.cwd()) for p in paths]
    validate_records(records)
    return records


def import_directory(path: str | Path) -> list[DatasetRecord]:
    directory = Path(path)
    if not directory.is_dir():
        raise ValueError(f"Not a directory: {directory}")
    extensions = {".wav", ".mp3", ".flac", ".m4a", ".mp4", ".ogg", ".aiff", ".aif", ".opus"}
    return import_paths(
        sorted(p for p in directory.rglob("*") if p.suffix.lower() in extensions and p.is_file())
    )


def assign_splits(
    records: list[DatasetRecord] | tuple[DatasetRecord, ...],
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 0,
) -> tuple[DatasetRecord, ...]:
    """Union exact content and supplied groups; deterministic weighted deficit allocation."""
    validate_records(records)
    if (
        len(ratios) != 3
        or any(not math.isfinite(x) or x < 0 for x in ratios)
        or not math.isclose(sum(ratios), 1, abs_tol=1e-9)
    ):
        raise ValueError("Three split ratios must be finite, nonnegative and sum to one")
    integer(seed, "split seed", zero=True)
    ordered = sorted(records, key=lambda r: r.source_id)
    parent = list(range(len(ordered)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    identities: dict[tuple[str, str], int] = {}
    for i, r in enumerate(ordered):
        keys = [("content", r.content_sha256)]
        if r.group_id:
            keys.append(("group", r.group_id))
        for key in keys:
            if key in identities:
                parent[root(i)] = root(identities[key])
            else:
                identities[key] = i
    groups: dict[int, list[DatasetRecord]] = {}
    for i, r in enumerate(ordered):
        groups.setdefault(root(i), []).append(r)
    counts = dict.fromkeys(SPLITS, 0)
    result: dict[str, DatasetRecord] = {}
    free: list[list[DatasetRecord]] = []
    for group in groups.values():
        supplied = {r.split for r in group if r.split}
        if len(supplied) > 1:
            raise ValueError("Conflicting supplied splits in content/group equivalence component")
        if supplied:
            split = supplied.pop()
            assert split is not None
            counts[split] += len(group)
            result.update({r.source_id: replace(r, split=split) for r in group})
        else:
            free.append(group)
    free.sort(
        key=lambda group: hashlib.sha256(
            json.dumps(["split-v1", seed, [r.source_id for r in group]]).encode()
        ).hexdigest()
    )
    active = [s for s, ratio in zip(SPLITS, ratios, strict=True) if ratio > 0]
    missing = [s for s in active if counts[s] == 0]
    if len(free) < len(missing):
        raise ValueError(
            "Too few independent groups for requested nonempty splits; set unused ratios to zero"
        )
    targets = dict(zip(SPLITS, (r * len(ordered) for r in ratios), strict=True))
    for i, group in enumerate(free):
        missing = [s for s in active if counts[s] == 0]
        candidates = missing if len(free) - i == len(missing) else active
        split = max(candidates, key=lambda s: targets[s] - counts[s])
        counts[split] += len(group)
        result.update({r.source_id: replace(r, split=split) for r in group})
    return tuple(result[r.source_id] for r in records)
