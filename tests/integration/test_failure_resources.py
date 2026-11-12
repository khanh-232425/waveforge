import gc
import json
import os
import signal
import time
import weakref
from dataclasses import replace

import numpy as np
import pytest
import soundfile as sf

from waveforge.audio import decode, preprocess
from waveforge.config import FeatureConfig, PipelineConfig, PreprocessConfig, StageConfig
from waveforge.datasets import import_paths
from waveforge.datasets.jobs import JobOptions, cancel, prepare_job, read_status, submit
from waveforge.datasets.lengths import LengthPolicy
from waveforge.datasets.worker import execute
from waveforge.exports import TensorWriter
from waveforge.pipeline import RunContext, run


def records(tmp_path, count=10):
    paths = []
    for i in range(count):
        path = tmp_path / f"{i}.wav"
        sf.write(path, np.full(3200, 0.01 * (i + 1), dtype=np.float32), 16000, subtype="FLOAT")
        paths.append(path)
    return import_paths(paths)


def test_incremental_tensor_lifetime(tmp_path):
    inputs = records(tmp_path)
    root = prepare_job(
        tmp_path / "job",
        inputs,
        PipelineConfig(stages=(StageConfig("noise", "noise"),)),
        JobOptions(output="both"),
        ratios=(1, 0, 0),
    )
    previous = []

    class LifetimeWriter:
        def write(self, record):
            gc.collect()
            assert all(ref() is None for ref in previous), "Previous variant tensor retained"
            # The source segment intentionally stays alive through its variants;
            # baseline waveform aliases that source. Derived arrays must be released.
            previous[:] = [weakref.ref(record.arrays["features"])]
            if record.metadata["variant"]:
                previous.append(weakref.ref(record.arrays["waveform"]))
            return {}

    assert execute(root, LifetimeWriter())["items_completed"] == 20


def test_segment_preview_batch_context_parity(tmp_path):
    inputs = records(tmp_path, 1)
    cfg = PipelineConfig(
        preprocess=PreprocessConfig(sample_rate=8000),
        features=FeatureConfig(n_mels=20),
        stages=(StageConfig("noise", "noise"),),
    )
    options = JobOptions(output="waveform", length=LengthPolicy(segment_samples=500))
    root = prepare_job(tmp_path / "job", inputs, cfg, options, ratios=(1, 0, 0))
    assert execute(root, TensorWriter(root, "npz"))["state"] == "completed"
    source = inputs[0]
    baseline = preprocess(decode(source.path, source_id=source.source_id), cfg.preprocess)
    rows = [json.loads(line) for line in (root / "manifest.jsonl").read_text().splitlines()]
    for row in rows:
        index = row["segment_id"]
        segment = replace(
            baseline,
            samples=baseline.samples[:, index * 500 : (index + 1) * 500].copy(),
            offset_seconds=index * 500 / 8000,
        )
        preview = run(
            segment,
            cfg,
            RunContext(source.source_id, source.content_sha256, index, row["variant"]),
            preprocessed=True,
            augment=row["variant"] != 0,
        )
        with np.load(root / row["artifacts"]["tensors"]["path"]) as data:
            np.testing.assert_array_equal(data["waveform"], preview.waveform.samples)


def test_job_cancel_before_start_and_guard(tmp_path):
    inputs = records(tmp_path, 1)
    cfg = PipelineConfig(max_array_bytes=100)
    root = prepare_job(tmp_path / "guard", inputs, cfg, JobOptions(), ratios=(1, 0, 0))
    status = execute(root, TensorWriter(root, "npz"))
    assert status["state"] == "completed_with_errors" and status["items_completed"] == 0
    assert "limit" in (root / "errors.jsonl").read_text()
    root = prepare_job(
        tmp_path / "cancel", inputs, PipelineConfig(), JobOptions(), ratios=(1, 0, 0)
    )
    cancel(root)
    status = execute(root, TensorWriter(root, "npz"))
    assert status["state"] == "cancelled" and status["pending"] == 1


def test_actual_worker_interruption(tmp_path):
    inputs = records(tmp_path, 1)
    root = prepare_job(
        tmp_path / "interrupted",
        inputs,
        PipelineConfig(),
        JobOptions(variants=10000),
        ratios=(1, 0, 0),
    )
    pid = submit(root)
    deadline = time.monotonic() + 30
    while read_status(root)["state"] == "pending" and time.monotonic() < deadline:
        time.sleep(0.05)
    os.kill(pid, signal.SIGTERM)
    deadline = time.monotonic() + 10
    while read_status(root)["state"] in {"pending", "running"} and time.monotonic() < deadline:
        time.sleep(0.05)
    assert read_status(root)["state"] == "interrupted"
    manifest = root / "manifest.jsonl"
    if manifest.exists():
        for line in manifest.read_text().splitlines():
            row = json.loads(line)
            assert all((root / a["path"]).exists() for a in row["artifacts"].values())


def test_annotation_trim_and_specaugment_waveform_rejected(tmp_path):
    inputs = [replace(r, transcript="hello") for r in records(tmp_path, 1)]
    with pytest.raises(ValueError, match="transcripts"):
        prepare_job(
            tmp_path / "bad",
            inputs,
            PipelineConfig(preprocess=PreprocessConfig(trim_start=0.01)),
            JobOptions(),
            ratios=(1, 0, 0),
        )
    with pytest.raises(ValueError, match="SpecAugment"):
        prepare_job(
            tmp_path / "bad2",
            inputs,
            PipelineConfig(stages=(StageConfig("mask", "specaugment"),)),
            JobOptions(output="waveform"),
            ratios=(1, 0, 0),
        )
