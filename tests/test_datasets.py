import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from waveforge.audio import decode
from waveforge.config import Fade, Features, Output, PipelineConfig
from waveforge.datasets import (
    assign_splits,
    import_manifest,
    length_policy,
    record,
    segments,
    validate_records,
)
from waveforge.exports import export_tensor, load_tensor
from waveforge.jobs import prepare_request, run_job, status
from waveforge.persistence import PipelineStore, atomic_json
from waveforge.pipeline import execute
from waveforge.state import Editor


def fixture_record(tmp_path, index=0, **fields):
    path = tmp_path / f"source-{index}.wav"
    wave = np.sin(np.arange(4000) * (index + 1) * 0.03).astype(np.float32) * 0.2
    sf.write(path, wave, 16000, subtype="FLOAT")
    return record(path, **fields)


def test_editor_separate_states_and_confirmation(tmp_path):
    store = PipelineStore(tmp_path)
    editor = Editor()
    assert editor.dirty and not editor.pending
    editor.edits = {**editor.draft.stages[0].model_dump(mode="json"), "enabled": True}
    assert editor.pending
    with pytest.raises(ValueError):
        editor.select("fade")
    with pytest.raises(ValueError):
        editor.confirmation()
    assert not list(tmp_path.iterdir())
    editor.apply()
    assert not editor.pending and editor.dirty
    token = editor.confirmation()
    assert not list(tmp_path.iterdir())  # opening a confirmation does not persist anything
    snapshot = editor.snapshot(token)
    editor.save(store, token)
    assert not editor.dirty and store.load(editor.identifier) == editor.draft
    editor.draft = editor.draft.model_copy(update={"name": "Renamed"})
    assert snapshot.name == "Untitled pipeline"
    with pytest.raises(ValueError):
        editor.save(store, token)
    with pytest.raises(ValueError):
        editor.snapshot(token)
    editor.save(store, editor.confirmation())
    assert store.load(editor.identifier).name == "Renamed"
    with pytest.raises(ValueError):
        store.load("../escape")
    with pytest.raises(ValueError):
        store.save(editor.draft, editor.identifier)
    store.delete(editor.identifier, editor.draft.identity())
    assert not store.listing()


def test_invalid_stage_edits_do_not_apply():
    editor = Editor()
    original = editor.draft
    editor.edits = {**original.stages[0].model_dump(mode="json"), "rate": {"value": -2}}
    with pytest.raises(ValueError):
        editor.apply()
    assert editor.draft == original and editor.pending


def test_group_transitivity_and_supplied_conflicts(tmp_path):
    a = fixture_record(tmp_path, 0, group_id="speaker-a")
    b = fixture_record(tmp_path, 1, group_id="speaker-a")
    c = b.model_copy(update={"source_id": "copy-b", "group_id": "speaker-b"})
    d = fixture_record(tmp_path, 2, group_id="speaker-b")
    e = fixture_record(tmp_path, 3)
    f = fixture_record(tmp_path, 4)
    records = [a, b, c, d, e, f]
    splits = assign_splits(records, Output())
    assert len({splits[r.source_id] for r in [a, b, c, d]}) == 1
    assert set(splits.values()) == {"train", "validation", "test"}
    assert assign_splits(list(reversed(records)), Output()) == splits
    conflict = [a.model_copy(update={"split": "train"}), b.model_copy(update={"split": "test"})]
    with pytest.raises(ValueError, match="conflicting"):
        assign_splits(conflict, Output(split_ratios=(1, 0, 0)))
    with pytest.raises(ValueError, match="Too few"):
        assign_splits([a], Output())
    with pytest.raises(ValueError, match="Duplicate source"):
        validate_records([a, a])
    with pytest.raises(ValueError, match="conflicting annotations"):
        validate_records(
            [a, a.model_copy(update={"source_id": "duplicate", "transcript": "different"})]
        )


def test_manifest_annotations_and_timestamp_rejection(tmp_path):
    source = fixture_record(tmp_path)
    path = tmp_path / "manifest.jsonl"
    row = {
        "path": Path(source.path).name,
        "label": {"speaker": 7},
        "transcript": "hello",
        "group_id": "seven",
    }
    path.write_text(json.dumps(row) + "\n")
    imported = import_manifest(path)
    assert imported[0].label == {"speaker": 7}
    assert imported[0].transcript == "hello"
    path.write_text(json.dumps({**row, "timestamps": []}))
    with pytest.raises(ValueError, match="Timestamp"):
        import_manifest(path)


def test_lengths_and_annotations(tmp_path):
    x = np.ones((2, 7), np.float32)
    padded, info = length_policy(x, Output(length_policy="pad", length=10), None)
    assert padded.shape == (2, 10) and info["valid_length"] == 7
    assert not padded[:, 7:].any()
    with pytest.raises(ValueError):
        length_policy(x, Output(length_policy="pad", length=3), None)
    with pytest.raises(ValueError):
        length_policy(x, Output(length_policy="crop", length=3), "whole utterance")
    cropped, meta = length_policy(x, Output(length_policy="crop", length=3), None)
    assert cropped.shape == (2, 3) and meta["pre_policy_length"] == 7
    source = fixture_record(tmp_path)
    audio, _ = decode(Path(source.path))
    parts = list(segments(audio, Output(length_policy="segment", length=1500), None))
    assert [p.samples.shape[-1] for _, p in parts] == [1500, 1500, 1000]
    assert [p.offset for _, p in parts] == [0, 1500 / 16000, 3000 / 16000]
    with pytest.raises(ValueError):
        list(segments(audio, Output(length_policy="segment"), "transcript"))


@pytest.mark.parametrize("format", ["npy", "npz", "pt"])
@pytest.mark.parametrize("shape", [(2, 4, 9), (2, 37)])
def test_export_independent_roundtrip(tmp_path, format, shape):
    x = np.arange(np.prod(shape), dtype=np.float32).reshape(shape) / 17
    path = tmp_path / f"tensor.{format}"
    export_tensor(path, x, format)
    if format == "pt":
        import torch

        loaded = torch.load(path, map_location="cpu", weights_only=True).numpy()
    elif format == "npz":
        with np.load(path, allow_pickle=False) as archive:
            assert archive.files == ["tensor"]
            loaded = archive["tensor"]
    else:
        loaded = np.load(path, allow_pickle=False)
    np.testing.assert_array_equal(loaded, x)
    assert loaded.dtype == np.float32
    with pytest.raises(FileExistsError):
        export_tensor(path, x, format)


def test_failed_publication_has_no_artifact(tmp_path, monkeypatch):
    import waveforge.exports as exports

    def fail(*args):
        raise OSError("Simulated full disk")

    monkeypatch.setattr(exports.os, "link", fail)
    with pytest.raises(OSError):
        export_tensor(tmp_path / "tensor.npy", np.ones((1, 9), np.float32), "npy")
    assert not list(tmp_path.iterdir())


def make_job(tmp_path, config, records):
    destination = tmp_path / "run"
    destination.mkdir()
    request = prepare_request(config, records)
    atomic_json(destination / "request.json", request.model_dump(mode="json"))
    return destination


@pytest.mark.parametrize("format", ["npy", "npz", "pt"])
def test_batch_preview_parity_and_manifest(tmp_path, format):
    source = fixture_record(tmp_path, label="speech", transcript="hello")
    config = PipelineConfig(
        stages=(Fade(enabled=True), Features()),
        output=Output(format=format, split_ratios=(1, 0, 0)),
    )
    destination = make_job(tmp_path, config, [source])
    report = run_job(destination)
    assert report["state"] == "completed" and report["successful_items"] == 2
    rows = [json.loads(line) for line in (destination / "manifest.jsonl").read_text().splitlines()]
    assert all(row["source"]["transcript"] == "hello" for row in rows)
    audio, _ = decode(Path(source.path))
    for row in rows:
        expected = execute(audio, config, source.source_id, baseline=row["variant"] == -1)
        np.testing.assert_array_equal(
            load_tensor(destination / row["artifact"]), expected.features.values
        )
        assert (destination / row["artifact"]).exists()
    moved = tmp_path / "moved"
    destination.rename(moved)
    assert all(load_tensor(moved / row["artifact"]).shape == tuple(row["shape"]) for row in rows)


def test_cancel_partial_failure_and_interruption(tmp_path):
    source = fixture_record(tmp_path)
    config = PipelineConfig(output=Output(split_ratios=(1, 0, 0)))
    destination = make_job(tmp_path, config, [source])
    (destination / "cancel.request").touch()
    report = run_job(destination)
    assert report["state"] == "cancelled" and report["successful_items"] == 0
    (destination / "cancel.request").unlink()
    Path(source.path).write_bytes(b"changed since validation")
    report = run_job(destination)
    assert report["state"] == "completed_with_errors" and report["failed_sources"] == 1
    assert not (destination / "manifest.jsonl").exists()
    atomic_json(destination / "status.json", {"state": "running"})
    atomic_json(destination / "process.json", {"pid": 999999999})
    assert status(destination)["state"] == "interrupted"


def test_cancel_after_published_item_retains_accurate_partial_manifest(tmp_path, monkeypatch):
    from waveforge import jobs

    source = fixture_record(tmp_path)
    config = PipelineConfig(output=Output(split_ratios=(1, 0, 0), variants=3))
    destination = make_job(tmp_path, config, [source])
    real_export = jobs.export_tensor

    def publish_then_cancel(path, array, format):
        real_export(path, array, format)
        (destination / "cancel.request").touch()

    monkeypatch.setattr(jobs, "export_tensor", publish_then_cancel)
    report = run_job(destination)
    rows = [json.loads(line) for line in (destination / "manifest.jsonl").read_text().splitlines()]
    assert report["state"] == "cancelled"
    assert report["successful_items"] == len(rows) == 1
    assert report["completed_sources"] == 0
    assert (destination / rows[0]["artifact"]).is_file()


def test_worker_publication_failure_never_claims_success(tmp_path, monkeypatch):
    from waveforge import jobs

    source = fixture_record(tmp_path)
    destination = make_job(
        tmp_path, PipelineConfig(output=Output(split_ratios=(1, 0, 0))), [source]
    )

    def fail_write(*args):
        raise OSError("Simulated storage failure")

    monkeypatch.setattr(jobs, "export_tensor", fail_write)
    report = run_job(destination)
    assert report["state"] == "failed"
    assert report["successful_items"] == 0
    assert not (destination / "manifest.jsonl").exists()
    assert "storage failure" in report["error"]


def test_missing_source_isolated_and_training_only_counts(tmp_path):
    records = [
        fixture_record(tmp_path, i, split=split)
        for i, split in enumerate(("train", "validation", "test"))
    ]
    config = PipelineConfig(output=Output(variants=2))
    destination = make_job(tmp_path, config, records)
    Path(records[1].path).unlink()
    report = run_job(destination)
    assert report["state"] == "completed_with_errors"
    assert report["successful_items"] == 4  # train baseline + two variants, test baseline
    assert report["failed_sources"] == 1 and report["completed_sources"] == 2
    rows = [json.loads(line) for line in (destination / "manifest.jsonl").read_text().splitlines()]
    assert all(row["variant"] == -1 for row in rows if row["split"] != "train")
