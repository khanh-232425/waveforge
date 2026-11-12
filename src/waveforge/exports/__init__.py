"""Portable numerical serialization with atomic no-overwrite publication."""

import importlib.metadata
import json
import os
import platform
import tempfile
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

from waveforge.audio import binary_version, content_hash
from waveforge.config import PipelineConfig, choice
from waveforge.contracts import FloatArray, validate_array
from waveforge.datasets.contracts import ExportRecord
from waveforge.datasets.jobs import append_json, atomic_json
from waveforge.pipeline import PipelineResult


def environment() -> dict[str, Any]:
    packages: dict[str, str | None] = {}
    for name in (
        "waveforge",
        "numpy",
        "scipy",
        "librosa",
        "soundfile",
        "soxr",
        "numba",
        "torch",
        "streamlit",
        "plotly",
    ):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "schema_version": 1,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": packages,
        "ffmpeg": binary_version("ffmpeg"),
        "ffprobe": binary_version("ffprobe"),
        "reproducibility": (
            "Exact random replay within this environment; "
            "FFT/decoder/resampler results are tolerance-based across platforms."
        ),
    }


def serialize(stream: BinaryIO, arrays: dict[str, FloatArray], format_name: str) -> None:
    if format_name == "npy":
        if len(arrays) != 1:
            raise ValueError("Each .npy file contains one plain array")
        np.save(stream, next(iter(arrays.values())), allow_pickle=False)
    elif format_name == "npz":
        np.savez_compressed(stream, allow_pickle=False, **arrays)
    elif format_name == "pt":
        try:
            import torch
        except ImportError as exc:
            raise ValueError("PyTorch export requires `uv sync --extra torch`") from exc
        tensors = {
            name: torch.from_numpy(np.ascontiguousarray(array)) for name, array in arrays.items()
        }
        torch.save(next(iter(tensors.values())) if len(tensors) == 1 else tensors, stream)
    else:
        raise ValueError("Unsupported tensor format")


class TensorWriter:
    def __init__(self, root: Path, format_name: str) -> None:
        choice(format_name, ("npy", "npz", "pt"), "format")
        self.root = root
        self.format = format_name

    def _publish(self, destination: Path, arrays: dict[str, FloatArray]) -> None:
        fd, temporary = tempfile.mkstemp(prefix=".tensor-", dir=destination.parent)
        try:
            with os.fdopen(fd, "wb") as stream:
                serialize(stream, arrays, self.format)
                stream.flush()
                os.fsync(stream.fileno())
            # Hard linking within the destination filesystem atomically publishes and fails
            # if the path already exists. os.replace would silently overwrite in a race.
            os.link(temporary, destination)
        finally:
            Path(temporary).unlink(missing_ok=True)

    def write(self, record: ExportRecord) -> dict[str, Any]:
        if record.split not in {"train", "validation", "test", "preview"}:
            raise ValueError("Invalid export split")
        if not record.sample_id or any(c not in "0123456789abcdef" for c in record.sample_id):
            raise ValueError("sample_id must be a hexadecimal digest")
        if not record.arrays or set(record.arrays) - {"waveform", "features"}:
            raise ValueError("Select waveform and/or features")
        for name, array in record.arrays.items():
            validate_array(array, 2 if name == "waveform" else 3)
        # Fail metadata serialization before publishing any tensor.
        json.dumps(record.metadata, allow_nan=False)
        directory = self.root / record.split
        directory.mkdir(exist_ok=True)
        groups = (
            [{name: array} for name, array in record.arrays.items()]
            if self.format == "npy"
            else [record.arrays]
        )
        result = {}
        for arrays in groups:
            name = next(iter(arrays)) if self.format == "npy" else "tensors"
            path = directory / f"{record.sample_id}-{name}.{self.format}"
            self._publish(path, arrays)
            result[name] = {
                "path": path.relative_to(self.root).as_posix(),
                "sha256": content_hash(path),
                "members": list(arrays),
                "format": self.format,
            }
        return result


def export_preview(
    root: Path, result: PipelineResult, config: PipelineConfig, format_name: str, output: str
) -> Path:
    choice(output, ("waveform", "features", "both"), "output")
    if output == "waveform" and any(s.kind == "specaugment" and s.enabled for s in config.stages):
        raise ValueError(
            "SpecAugment has no transformed waveform; export features/both or disable it"
        )
    if result.provenance["config_sha256"] != config.identity:
        raise ValueError("Visible result does not match export configuration")
    writer = TensorWriter(root, format_name)
    arrays = {"waveform": result.waveform.samples, "features": result.features.values}
    if output != "both":
        arrays = {output: arrays[output]}
    metadata = {
        "schema_version": 1,
        "source_id": result.waveform.source_id,
        "filename": result.waveform.metadata.get("filename"),
        "content_sha256": result.provenance["content_sha256"],
        "source_offset_seconds": result.waveform.offset_seconds,
        "sample_rate": result.waveform.sample_rate,
        "audio": result.waveform.metadata,
        "features": result.features.metadata,
        "frequency_hz": result.features.frequencies.tolist(),
        "frame_time_origin_seconds": float(result.features.times[0]),
        "frame_hop_seconds": config.features.hop_length / result.waveform.sample_rate,
        "provenance": result.provenance,
        "label": None,
        "transcript": None,
        "arrays": {
            name: {
                "layout": "C,T" if name == "waveform" else "C,F,K",
                "shape": list(x.shape),
                "dtype": str(x.dtype),
                "valid_length": x.shape[-1],
                "stored_length": x.shape[-1],
                "valid_interval": [0, x.shape[-1]],
                "offset": 0,
            }
            for name, x in arrays.items()
        },
    }
    root.mkdir(parents=True, exist_ok=False)
    atomic_json(root / "config.json", json.loads(config.to_json()))
    atomic_json(root / "environment.json", environment())
    try:
        artifacts = writer.write(ExportRecord(config.identity, "preview", arrays, metadata))
        append_json(
            root / "manifest.jsonl", {**metadata, "split": "preview", "artifacts": artifacts}
        )
        atomic_json(root / "report.json", {"state": "completed", "items_completed": 1})
    except Exception as exc:
        atomic_json(
            root / "report.json", {"state": "failed", "items_completed": 0, "error": str(exc)}
        )
        raise
    return root
