import json
from dataclasses import replace

import numpy as np
import pytest
import soundfile as sf

from waveforge.config import FeatureConfig, PipelineConfig, StageConfig
from waveforge.contracts import AudioBuffer
from waveforge.datasets import (
    assign_splits,
    import_directory,
    import_manifest,
    import_paths,
)
from waveforge.datasets.jobs import JobOptions, cancel, prepare_job, read_status
from waveforge.datasets.lengths import LengthPolicy, apply_length, segments
from waveforge.datasets.worker import execute


def sources(tmp_path, count=4):
    directory = tmp_path / "sources"
    directory.mkdir()
    paths = []
    for i in range(count):
        path = directory / f"{i}.wav"
        sf.write(
            path, np.full(1600 + i * 10, 0.1 * (i + 1), dtype=np.float32), 16000, subtype="FLOAT"
        )
        paths.append(path)
    return import_paths(paths)


def test_imports_annotations_and_invalid(tmp_path):
    records = sources(tmp_path)
    assert len(import_directory(tmp_path / "sources")) == 4
    manifest = tmp_path / "manifest.jsonl"
    row = {
        "path": "sources/0.wav",
        "source_id": "id",
        "label": {"emotion": "happy"},
        "transcript": "hello",
        "group_id": "speaker",
    }
    manifest.write_text(json.dumps(row) + "\n")
    record = import_manifest(manifest)[0]
    assert json.loads(record.label_json) == {"emotion": "happy"} and record.transcript == "hello"
    csv_path = tmp_path / "manifest.csv"
    csv_path.write_text("path,source_id,label,transcript\nsources/0.wav,id,class,hello\n")
    assert import_manifest(csv_path)[0].label_json == '"class"'
    for bad in [{**row, "path": "missing.wav"}, {**row, "timestamps": [1, 2]}]:
        manifest.write_text(json.dumps(bad) + "\n")
        with pytest.raises(ValueError):
            import_manifest(manifest)
    with pytest.raises(ValueError, match="Duplicate source_id"):
        assign_splits([records[0], records[0]])
    duplicate = replace(records[0], source_id="duplicate", label_json='"conflict"')
    with pytest.raises(ValueError, match="conflicting labels"):
        assign_splits(records + [duplicate])


def test_transitive_group_splits_and_reordering(tmp_path):
    records = sources(tmp_path, 6)
    records[0] = replace(records[0], group_id="speaker", split="test")
    records[1] = replace(records[1], group_id="speaker")
    duplicate = replace(records[1], source_id="copy", group_id="session")
    records[2] = replace(records[2], group_id="session")
    records.append(duplicate)
    split = assign_splits(records)
    mapping = {r.source_id: r.split for r in split}
    assert all(
        mapping[r.source_id] == "test" for r in [records[0], records[1], records[2], duplicate]
    )
    assert mapping == {r.source_id: r.split for r in assign_splits(list(reversed(records)))}
    with pytest.raises(ValueError, match="Conflicting supplied"):
        assign_splits([records[0], replace(records[1], split="train")])
    with pytest.raises(ValueError, match="Too few"):
        assign_splits(records[:2])
    assert all(
        r.split == "train" for r in assign_splits([replace(records[0], split=None)], (1, 0, 0))
    )


def test_lengths_offsets_and_annotation_rejection():
    x = np.arange(10, dtype=np.float32)[None, :]
    audio = AudioBuffer(x, 10, "a", 0.2)
    pieces = list(segments(audio, LengthPolicy(segment_samples=4), None))
    assert [p.samples.shape[-1] for _, p in pieces] == [4, 4, 2]
    assert [p.offset_seconds for _, p in pieces] == pytest.approx([0.2, 0.6, 1.0])
    with pytest.raises(ValueError, match="transcript"):
        list(segments(audio, LengthPolicy(segment_samples=4), "hello"))
    y, meta = apply_length(x, LengthPolicy("pad", 12), None, 1000)
    assert y.shape == (1, 12) and meta["valid_interval"] == [0, 10]
    np.testing.assert_array_equal(y[0, 10:], 0)
    y, meta = apply_length(x, LengthPolicy("crop", 4), None, 1000)
    np.testing.assert_array_equal(y, x[:, :4])
    assert meta["pre_policy_length"] == 10
    with pytest.raises(ValueError, match="transcript"):
        apply_length(x, LengthPolicy("crop", 4), "hello", 1000)
    with pytest.raises(ValueError, match="Padding target"):
        apply_length(x, LengthPolicy("pad", 2), None, 1000)


class RecordingWriter:
    def __init__(self, callback=None):
        self.ids = []
        self.metadata = []
        self.callback = callback

    def write(self, record):
        self.ids.append(record.sample_id)
        self.metadata.append(record.metadata)
        if self.callback:
            self.callback(record)
        return {"test_writer": "no persistent tensor"}


def test_worker_variants_partial_failure_and_cancel(tmp_path):
    records = sources(tmp_path)
    cfg = PipelineConfig(features=FeatureConfig(n_mels=20), stages=(StageConfig("fade", "fade"),))
    records = [replace(r, split="train" if i < 2 else "test") for i, r in enumerate(records)]
    root = prepare_job(tmp_path / "job", records, cfg, JobOptions(variants=2), ratios=(1, 0, 0))
    writer = RecordingWriter()
    report = execute(root, writer)
    assert report["state"] == "completed" and report["items_completed"] == 8
    assert len(set(writer.ids)) == 8
    assert sum(m["variant"] == 0 for m in writer.metadata) == 4
    assert all(
        not m["provenance"]["augmentation_enabled"] for m in writer.metadata if m["variant"] == 0
    )
    root = prepare_job(tmp_path / "partial", records, cfg, JobOptions(), ratios=(1, 0, 0))
    # In-flight source edits are detected, not silently read under an old hash.
    Path = type(tmp_path)
    Path(records[0].path).write_bytes(b"changed")
    report = execute(root, RecordingWriter())
    assert report["state"] == "completed_with_errors" and report["failed"] == 1
    root = prepare_job(tmp_path / "cancel", records[1:], cfg, JobOptions(), ratios=(1, 0, 0))
    writer = RecordingWriter(lambda _: cancel(root))
    report = execute(root, writer)
    assert report["state"] == "cancelled" and report["items_completed"] == 1
    assert len((root / "manifest.jsonl").read_text().splitlines()) == 1


def test_worker_storage_failure_and_interruption(tmp_path):
    records = sources(tmp_path, 1)
    root = prepare_job(tmp_path / "job", records, PipelineConfig(), JobOptions(), ratios=(1, 0, 0))

    def fail(_):
        raise OSError("simulated full disk")

    report = execute(root, RecordingWriter(fail))
    assert report["state"] == "failed" and report["items_completed"] == 0
    assert not (root / "manifest.jsonl").exists()
    root = prepare_job(tmp_path / "dead", records, PipelineConfig(), JobOptions(), ratios=(1, 0, 0))
    (root / "process.json").write_text('{"pid":999999999}')
    assert read_status(root)["state"] == "interrupted"
