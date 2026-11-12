import json
import shutil
import subprocess
import sys
import time
from dataclasses import replace

import numpy as np
import pytest
import soundfile as sf
import torch

from waveforge.audio import decode
from waveforge.config import FeatureConfig, PipelineConfig, StageConfig
from waveforge.datasets import import_manifest
from waveforge.datasets.contracts import ExportRecord
from waveforge.datasets.jobs import JobOptions, prepare_job, read_status, submit
from waveforge.datasets.lengths import LengthPolicy
from waveforge.datasets.worker import execute
from waveforge.exports import TensorWriter, export_preview
from waveforge.pipeline import RunContext, run


def dataset(tmp_path, count=3):
    rows = []
    for i in range(count):
        path = tmp_path / f"source {i}.wav"
        t = np.arange(2400 + 100 * i) / 16000
        x = (0.3 * np.sin(2 * np.pi * (300 + i * 100) * t)).astype(np.float32)
        sf.write(path, np.stack([x, x * 0.5], axis=1), 16000, subtype="FLOAT")
        rows.append(
            {
                "path": path.name,
                "source_id": f"source-{i}",
                "group_id": f"speaker-{i}",
                "label": {"class": i},
                "transcript": f"utterance {i}",
            }
        )
    manifest = tmp_path / "input.jsonl"
    manifest.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return import_manifest(manifest)


def load_artifacts(root, row):
    result = {}
    for artifact in row["artifacts"].values():
        path = root / artifact["path"]
        if artifact["format"] == "npy":
            result[artifact["members"][0]] = np.load(path, allow_pickle=False)
        elif artifact["format"] == "npz":
            with np.load(path, allow_pickle=False) as data:
                result.update({k: data[k] for k in data.files})
        else:
            data = torch.load(path, weights_only=True, map_location="cpu")
            if isinstance(data, dict):
                result.update({k: v.numpy() for k, v in data.items()})
            else:
                result[artifact["members"][0]] = data.numpy()
    return result


@pytest.mark.parametrize("format_name", ["npy", "npz", "pt"])
def test_labeled_dataset_roundtrip_preview_parity_and_portability(tmp_path, format_name):
    records = dataset(tmp_path)
    cfg = PipelineConfig(
        features=FeatureConfig(n_mels=20),
        stages=(
            StageConfig("noise", "noise"),
            StageConfig("fade", "fade"),
            StageConfig("mask", "specaugment"),
        ),
    )
    root = prepare_job(
        tmp_path / "output", records, cfg, JobOptions(variants=2, output="both", format=format_name)
    )
    report = execute(root, TensorWriter(root, format_name))
    assert report["state"] == "completed" and report["items_completed"] == 5
    rows = [json.loads(line) for line in (root / "manifest.jsonl").read_text().splitlines()]
    for row in rows:
        record = next(r for r in records if r.source_id == row["source_id"])
        a = decode(record.path, source_id=record.source_id)
        preview = run(
            a,
            cfg,
            RunContext(record.source_id, record.content_sha256, variant=row["variant"]),
            augment=row["variant"] != 0,
        )
        actual = load_artifacts(root, row)
        np.testing.assert_array_equal(actual["waveform"], preview.waveform.samples)
        np.testing.assert_array_equal(actual["features"], preview.features.values)
        assert row["label"] == json.loads(record.label_json)
        assert row["transcript"] == record.transcript
        assert row["arrays"]["features"]["layout"] == "C,F,K"
        assert row["provenance"]["config_sha256"] == cfg.identity
    moved = tmp_path / "moved"
    shutil.move(root, moved)
    assert load_artifacts(moved, rows[0])
    with pytest.raises(FileExistsError):
        TensorWriter(moved, format_name).write(
            ExportRecord(
                rows[0]["sample_id"], rows[0]["split"], load_artifacts(moved, rows[0]), rows[0]
            )
        )


@pytest.mark.parametrize("format_name", ["npy", "npz", "pt"])
def test_preview_export_single_tensor(tmp_path, format_name):
    record = dataset(tmp_path, 1)[0]
    cfg = PipelineConfig(features=FeatureConfig(n_mels=20))
    result = run(decode(record.path, source_id=record.source_id), cfg)
    root = export_preview(tmp_path / "preview", result, cfg, format_name, "features")
    row = json.loads((root / "manifest.jsonl").read_text())
    np.testing.assert_array_equal(load_artifacts(root, row)["features"], result.features.values)
    assert (root / "environment.json").exists()
    with pytest.raises(FileExistsError):
        export_preview(root, result, cfg, format_name, "features")


def test_atomic_partial_write_never_publishes_manifest(tmp_path, monkeypatch):
    records = dataset(tmp_path, 1)
    root = prepare_job(
        tmp_path / "failure", records, PipelineConfig(), JobOptions(), ratios=(1, 0, 0)
    )
    import waveforge.exports as exports

    def fail(stream, arrays, format_name):
        stream.write(b"partial")
        raise OSError("full disk")

    monkeypatch.setattr(exports, "serialize", fail)
    report = execute(root, TensorWriter(root, "npz"))
    assert report["state"] == "failed" and report["items_completed"] == 0
    assert not (root / "manifest.jsonl").exists()
    assert not list(root.rglob("*.npz"))
    assert not list(root.rglob(".tensor-*"))


def test_optional_torch_capability_error(tmp_path, monkeypatch):
    import io

    from waveforge.exports import serialize

    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(ValueError, match="uv sync --extra torch"):
        serialize(io.BytesIO(), {"waveform": np.zeros((1, 10), dtype=np.float32)}, "pt")


def test_unwritable_destination_is_global_failure(tmp_path, monkeypatch):
    records = dataset(tmp_path, 1)
    root = prepare_job(
        tmp_path / "denied", records, PipelineConfig(), JobOptions(), ratios=(1, 0, 0)
    )
    writer = TensorWriter(root, "npz")

    def denied(*args, **kwargs):
        raise PermissionError("simulated read-only destination")

    monkeypatch.setattr(writer, "_publish", denied)
    report = execute(root, writer)
    assert report["state"] == "failed" and report["items_completed"] == 0
    assert not (root / "manifest.jsonl").exists()


def test_real_subprocess_job_and_safe_external_load(tmp_path):
    records = dataset(tmp_path, 1)
    root = prepare_job(
        tmp_path / "worker",
        records,
        PipelineConfig(features=FeatureConfig(n_mels=20)),
        JobOptions(format="pt"),
        ratios=(1, 0, 0),
    )
    pid = submit(root)
    with pytest.raises((ValueError, FileExistsError)):
        submit(root)
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        status = read_status(root)
        if status["state"] not in {"pending", "running"}:
            break
        time.sleep(0.1)
    assert status["state"] == "completed", (status, (root / "worker.log").read_text())
    assert pid > 0 and status["items_completed"] == 2
    row = json.loads((root / "manifest.jsonl").read_text().splitlines()[0])
    path = root / row["artifacts"]["tensors"]["path"]
    check = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "import torch,sys; "
            "x=torch.load(sys.argv[1],weights_only=True,map_location='cpu'); "
            "assert x.ndim==3 and x.dtype==torch.float32",
            str(path),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert check.returncode == 0, check.stderr
    assert json.loads((root / "environment.json").read_text())["packages"]["torch"]


def test_segmentation_inherits_split_and_padding_metadata(tmp_path):
    records = [replace(r, transcript=None) for r in dataset(tmp_path, 1)]
    cfg = PipelineConfig(features=FeatureConfig(n_mels=20), stages=(StageConfig("noise", "noise"),))
    options = JobOptions(output="waveform", length=LengthPolicy("pad", 1000, 1000))
    root = prepare_job(tmp_path / "segments", records, cfg, options, ratios=(1, 0, 0))
    report = execute(root, TensorWriter(root, "npz"))
    assert report["state"] == "completed" and report["items_completed"] == 6
    rows = [json.loads(line) for line in (root / "manifest.jsonl").read_text().splitlines()]
    assert {r["split"] for r in rows} == {"train"}
    assert [r["arrays"]["waveform"]["valid_length"] for r in rows] == [
        1000,
        1000,
        1000,
        1000,
        400,
        400,
    ]
    assert rows[-1]["source_offset_seconds"] == 2000 / 16000
