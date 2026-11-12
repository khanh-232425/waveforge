"""One local subprocess, immutable disk snapshot, atomic status and append-only events."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from waveforge.audio import content_hash
from waveforge.config import PipelineConfig, choice, integer
from waveforge.datasets import DatasetRecord, assign_splits
from waveforge.datasets.lengths import LengthPolicy

_ACTIVE: subprocess.Popen[bytes] | None = None


def atomic_json(path: Path, data: Any) -> None:
    """Atomic replacement is only used for owned job status/configuration files."""
    payload = json.dumps(data, indent=2, sort_keys=True, allow_nan=False).encode()
    fd, temp = tempfile.mkstemp(prefix=f".{path.name}-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


def append_json(path: Path, data: Any) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(data, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


@dataclass(frozen=True)
class JobOptions:
    variants: int = 1
    baseline: bool = True
    training_only: bool = True
    format: str = "npz"
    output: str = "features"
    length: LengthPolicy = LengthPolicy()
    max_file_bytes: int = 1024 * 1024 * 1024

    def __post_init__(self) -> None:
        integer(self.variants, "variants", zero=True)
        integer(self.max_file_bytes, "max_file_bytes")
        if type(self.baseline) is not bool or type(self.training_only) is not bool:
            raise ValueError("Job flags must be boolean")
        if not self.baseline and self.variants == 0:
            raise ValueError("Select a baseline or at least one variant")
        choice(self.format, ("npy", "npz", "pt"), "format")
        choice(self.output, ("waveform", "features", "both"), "output")
        if self.output == "both" and self.length.mode != "variable":
            raise ValueError(
                "Fixed length has different units for waveform/features; select one output"
            )


def variant_indices(record: DatasetRecord, options: JobOptions) -> tuple[int, ...]:
    variants = options.variants if record.split == "train" or not options.training_only else 0
    return ((0,) if options.baseline else ()) + tuple(range(1, variants + 1))


def prepare_job(
    destination: str | Path,
    records: list[DatasetRecord],
    config: PipelineConfig,
    options: JobOptions,
    *,
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
    split_seed: int = 0,
) -> Path:
    assigned = assign_splits(records, ratios, split_seed)
    if any(r.transcript for r in assigned) and (
        config.preprocess.trim_start > 0 or config.preprocess.trim_end is not None
    ):
        raise ValueError(
            "Trim with untimed transcripts is unsupported; "
            "supply whole utterances or externally aligned segments"
        )
    if options.output == "waveform" and any(
        s.kind == "specaugment" and s.enabled for s in config.stages
    ):
        raise ValueError("SpecAugment changes features only; select features/both or disable it")
    if options.format == "pt":
        try:
            import torch  # noqa: F401
        except ImportError as exc:
            raise ValueError("PyTorch export requires `uv sync --extra torch`") from exc
    assets = {
        str(Path(s.rir_path).resolve()): content_hash(Path(s.rir_path))
        for s in config.stages
        if s.kind == "rir" and s.enabled
    }
    root = Path(destination).resolve()
    root.mkdir(parents=True, exist_ok=False)
    snapshot = {
        "schema_version": 1,
        "pipeline": json.loads(config.to_json()),
        "records": [r.to_dict() for r in assigned],
        "options": asdict(options),
        "split_ratios": ratios,
        "split_seed": split_seed,
        "rir_assets": assets,
    }
    atomic_json(root / "job.json", snapshot)
    atomic_json(root / "config.json", json.loads(config.to_json()))
    status = {
        "state": "pending",
        "sources_total": len(records),
        "pending": len(records),
        "running": 0,
        "completed": 0,
        "failed": 0,
        "items_completed": 0,
        "items_failed": 0,
        "known_items_pending": 0,
        "pid": None,
        "split_sources": {
            s: sum(r.split == s for r in assigned) for s in ("train", "validation", "test")
        },
    }
    atomic_json(root / "status.json", status)
    return root


def submit(root: Path) -> int:
    global _ACTIVE
    if _ACTIVE is not None and _ACTIVE.poll() is None:
        raise ValueError(
            "A local worker is already active; finish or cancel it before submitting another"
        )
    # An exclusive launch marker prevents double-clicks/reruns from starting duplicate jobs.
    with (root / "launched").open("x"):
        pass
    with (root / "worker.log").open("ab") as log:
        try:
            _ACTIVE = subprocess.Popen(
                [sys.executable, "-m", "waveforge.datasets.worker", str(root)],
                stdout=log,
                stderr=log,
                start_new_session=True,
            )
        except OSError as exc:
            status = read_status(root)
            status.update(state="failed", error=f"Worker launch failed: {exc}")
            atomic_json(root / "status.json", status)
            atomic_json(root / "report.json", status)
            raise
    atomic_json(root / "process.json", {"pid": _ACTIVE.pid})
    return _ACTIVE.pid


def cancel(root: Path) -> None:
    (root / "cancel.request").touch(exist_ok=True)


def read_status(root: Path) -> dict[str, Any]:
    status: dict[str, Any] = json.loads((root / "status.json").read_text())
    if status["state"] not in {"pending", "running"} or not (root / "process.json").exists():
        return status
    pid = json.loads((root / "process.json").read_text())["pid"]
    alive = True
    if _ACTIVE is not None and _ACTIVE.pid == pid:
        alive = _ACTIVE.poll() is None
    else:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            alive = False
        except PermissionError:
            pass
    if not alive:
        # A terminal status may have been written between our first read and liveness check.
        status = json.loads((root / "status.json").read_text())
        if status["state"] in {"pending", "running"}:
            status.update(
                state="interrupted", running=0, error="Worker exited without a terminal report"
            )
            atomic_json(root / "status.json", status)
            atomic_json(root / "report.json", status)
    return status


def sample_identity(record: DatasetRecord, segment: int, variant: int) -> str:
    return hashlib.sha256(
        json.dumps(
            [record.source_id, record.content_sha256, record.track, segment, variant]
        ).encode()
    ).hexdigest()
