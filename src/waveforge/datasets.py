"""Manifest ingestion, equivalence-group splits, and explicit length policies."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Literal

import numpy as np

from waveforge.audio import AudioBuffer, FloatArray, content_hash
from waveforge.config import Model, Output
from waveforge.pipeline import seed_for

SPLITS = ("train", "validation", "test")


class DatasetRecord(Model):
    path: str
    source_id: str
    content_hash: str
    track: int = 0
    group_id: str | None = None
    label: Any = None
    transcript: str | None = None
    split: Literal["train", "validation", "test"] | None = None


def record(path: Path, **metadata: Any) -> DatasetRecord:
    digest = content_hash(path)
    return DatasetRecord(
        path=str(path.resolve()),
        content_hash=digest,
        source_id=metadata.pop("source_id", None) or f"{digest[:20]}-{metadata.get('track', 0)}",
        **metadata,
    )


def import_manifest(path: Path) -> list[DatasetRecord]:
    with path.open() as file:
        rows = (
            list(csv.DictReader(file))
            if path.suffix.lower() == ".csv"
            else [json.loads(line) for line in file if line.strip()]
        )
    result = []
    for row in rows:
        if any(key in row for key in ("timestamps", "segments", "alignment")):
            raise ValueError("Timestamped annotations and transcript segments are not supported")
        fields = {k: v for k, v in row.items() if v != ""}
        source = Path(fields.pop("path"))
        fields["track"] = int(fields.get("track", 0))
        result.append(record(source if source.is_absolute() else path.parent / source, **fields))
    validate_records(result)
    return result


def validate_records(records: list[DatasetRecord] | tuple[DatasetRecord, ...]) -> None:
    ids: set[str] = set()
    annotations: dict[tuple[str, int], tuple[Any, str | None]] = {}
    if not records:
        raise ValueError("Select at least one eligible source")
    for item in records:
        if item.source_id in ids:
            raise ValueError(f"Duplicate source ID: {item.source_id}")
        ids.add(item.source_id)
        key = (item.content_hash, item.track)
        annotation = (item.label, item.transcript)
        if key in annotations and annotations[key] != annotation:
            raise ValueError("Exact duplicate recordings have conflicting annotations")
        annotations[key] = annotation


def assign_splits(
    records: list[DatasetRecord] | tuple[DatasetRecord, ...], output: Output
) -> dict[str, str]:
    validate_records(records)
    parent = {r.source_id: r.source_id for r in records}

    def root(key: str) -> str:
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    seen: dict[tuple[str, str], str] = {}
    for item in sorted(records, key=lambda r: r.source_id):
        keys = [("content", item.content_hash)]
        if item.group_id:
            keys.append(("group", item.group_id))
        for key in keys:
            if key in seen:
                a, b = root(item.source_id), root(seen[key])
                parent[max(a, b)] = min(a, b)
            seen[key] = item.source_id
    groups: dict[str, list[DatasetRecord]] = defaultdict(list)
    for item in records:
        groups[root(item.source_id)].append(item)
    assigned: dict[str, str] = {}
    counts = dict.fromkeys(SPLITS, 0)
    waiting = []
    split: str
    for group, members in groups.items():
        supplied = {m.split for m in members if m.split is not None}
        if len(supplied) > 1:
            raise ValueError("Content/group equivalence links conflicting supplied splits")
        if supplied:
            split = next(iter(supplied))
            for member in members:
                assigned[member.source_id] = split
            counts[split] += len(members)
        else:
            waiting.append((group, members))
    requested = [s for s, ratio in zip(SPLITS, output.split_ratios, strict=True) if ratio > 0]
    empty = [s for s in requested if counts[s] == 0]
    if len(waiting) < len(empty):
        raise ValueError(
            "Too few independent groups for nonempty requested splits; use zero for unused splits"
        )
    waiting.sort(key=lambda pair: seed_for(output.split_seed, pair[0], 0, 0, "split", "assignment"))
    for index, (_, members) in enumerate(waiting):
        empty = [s for s in requested if counts[s] == 0]
        if len(waiting) - index == len(empty):
            split = empty[0]
        else:
            split = max(
                requested,
                key=lambda s: output.split_ratios[SPLITS.index(s)] * len(records) - counts[s],
            )
        for member in members:
            assigned[member.source_id] = split
        counts[split] += len(members)
    return assigned


def segments(audio: AudioBuffer, output: Output, transcript: str | None):
    if output.length_policy != "segment":
        yield 0, audio
        return
    if transcript:
        raise ValueError(
            "Cannot segment an utterance transcript without aligned segment annotations"
        )
    for index, start in enumerate(range(0, audio.samples.shape[-1], output.length)):
        yield (
            index,
            AudioBuffer(
                audio.samples[:, start : start + output.length].copy(),
                audio.sample_rate,
                audio.offset + start / audio.sample_rate,
            ),
        )


def length_policy(
    array: FloatArray, output: Output, transcript: str | None
) -> tuple[FloatArray, dict]:
    before = array.shape[-1]
    if output.length_policy == "pad":
        if before > output.length:
            raise ValueError("Output exceeds pad length; padding never truncates")
        pads = [(0, 0)] * array.ndim
        pads[-1] = (0, output.length - before)
        array = np.pad(array, pads)
    elif output.length_policy == "crop" and before > output.length:
        if transcript:
            raise ValueError("Cannot crop an utterance transcript without aligned annotations")
        array = array[..., : output.length].copy()
    return array, {
        "pre_policy_length": before,
        "valid_length": min(before, array.shape[-1]),
        "stored_length": array.shape[-1],
        "policy": output.length_policy,
        "padding_value": 0,
        "axis": array.ndim - 1,
    }
