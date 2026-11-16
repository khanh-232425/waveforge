"""Disk-backed single-process jobs. This module never imports Streamlit."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from waveforge.audio import content_hash, decode, preprocess
from waveforge.config import RIR, Model, PipelineConfig
from waveforge.datasets import DatasetRecord, assign_splits, length_policy, segments
from waveforge.exports import append_json, export_tensor
from waveforge.persistence import atomic_json
from waveforge.pipeline import environment, execute

PROCESSES: dict[str, subprocess.Popen] = {}


class JobRequest(Model):
    config: PipelineConfig
    records: tuple[DatasetRecord, ...]
    splits: dict[str, str]
    rir_hashes: dict[str, str]


def prepare_request(config: PipelineConfig, records: list[DatasetRecord]) -> JobRequest:
    splits = assign_splits(records, config.output)
    for item in records:
        if item.transcript and (
            config.output.length_policy == "segment"
            or config.preprocessing.trim_start != 0
            or config.preprocessing.trim_end is not None
        ):
            raise ValueError(
                "Trimming/segmentation with utterance transcripts requires aligned annotations"
            )
    hashes = {
        s.path: content_hash(Path(s.path))
        for s in config.stages
        if isinstance(s, RIR) and s.enabled
    }
    return JobRequest(config=config, records=tuple(records), splits=splits, rir_hashes=hashes)


def submit(destination: Path, request: JobRequest) -> Path:
    # A fresh directory is mandatory, even if an existing one appears empty.
    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=False)
    atomic_json(destination / "request.json", request.model_dump(mode="json"))
    atomic_json(
        destination / "status.json",
        {
            "state": "pending",
            "completed_sources": 0,
            "failed_sources": 0,
            "successful_items": 0,
            "failed_items": 0,
            "total_sources": len(request.records),
            "current": None,
        },
    )
    try:
        with (destination / "worker.log").open("w") as log:
            process = subprocess.Popen(
                [sys.executable, "-m", "waveforge.jobs", str(destination)],
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        PROCESSES[str(destination)] = process
        atomic_json(destination / "process.json", {"pid": process.pid, "submitted": time.time()})
    except Exception as error:
        atomic_json(destination / "status.json", {"state": "failed", "error": str(error)})
        raise
    return destination


def status(destination: Path) -> dict:
    current = json.loads((destination / "status.json").read_text())
    process = PROCESSES.get(str(destination))
    if current["state"] in ("pending", "running"):
        dead = process is not None and process.poll() is not None
        if process is None and (destination / "process.json").exists():
            try:
                os.kill(json.loads((destination / "process.json").read_text())["pid"], 0)
            except ProcessLookupError:
                dead = True
        if dead:
            current.update(state="interrupted", error="Worker exited before finalizing the run")
            atomic_json(destination / "status.json", current)
            atomic_json(destination / "report.json", current)
    return current


def cancel(destination: Path) -> None:
    (destination / "cancel.request").touch()


def run_job(destination: Path) -> dict:
    request = JobRequest.model_validate_json((destination / "request.json").read_text())
    config = request.config
    current: dict[str, Any] = {
        "state": "running",
        "completed_sources": 0,
        "failed_sources": 0,
        "successful_items": 0,
        "failed_items": 0,
        "total_sources": len(request.records),
        "current": None,
        "started": time.time(),
    }

    def update() -> None:
        atomic_json(destination / "status.json", current)

    try:
        atomic_json(destination / "config.json", config.model_dump(mode="json"))
        atomic_json(destination / "environment.json", environment())
        if config.output.format == "pt":
            import torch  # noqa: F401 -- fail globally before processing if capability is absent
        update()
        for item in request.records:
            if (destination / "cancel.request").exists():
                current["state"] = "cancelled"
                break
            current["current"] = item.source_id
            update()
            failed = False
            try:
                try:
                    if content_hash(Path(item.path)) != item.content_hash:
                        raise ValueError("Source changed since validation; re-import it")
                    original, source_meta = decode(Path(item.path), item.track, config.max_samples)
                except OSError as error:
                    raise ValueError(f"Cannot read source: {error}") from error
                base, prep_meta = preprocess(original, config.preprocessing, config.max_samples)
                del original
                split = request.splits[item.source_id]
                variants = ([-1] if config.output.baseline else []) + (
                    list(range(config.output.variants))
                    if split == "train" or not config.output.training_only
                    else []
                )
                if not variants:
                    raise ValueError("This source has no output under the selected variant policy")
                for segment_id, segment_audio in segments(base, config.output, item.transcript):
                    for variant in variants:
                        if (destination / "cancel.request").exists():
                            current["state"] = "cancelled"
                            break
                        try:
                            for path, expected in request.rir_hashes.items():
                                if content_hash(Path(path)) != expected:
                                    raise ValueError("RIR changed after run confirmation")
                            result = execute(
                                segment_audio,
                                config,
                                item.source_id,
                                max(variant, 0),
                                segment_id,
                                baseline=variant == -1,
                                preprocessed=True,
                            )
                            array = (
                                result.waveform.samples
                                if config.output.representation == "waveform"
                                else result.features.values
                            )
                            array, lengths = length_policy(array, config.output, item.transcript)
                            artifact = Path(split) / f"{uuid.uuid4().hex}.{config.output.format}"
                            export_tensor(destination / artifact, array, config.output.format)
                            entry = {
                                "artifact": artifact.as_posix(),
                                "source": item.model_dump(mode="json"),
                                "split": split,
                                "segment": segment_id,
                                "variant": variant,
                                "shape": list(array.shape),
                                "dtype": str(array.dtype),
                                "layout": "C,T" if array.ndim == 2 else "C,F,K",
                                "representation": config.output.representation,
                                "lengths": lengths,
                                "decoder": source_meta,
                                "preprocessing": prep_meta,
                                "processing": result.metadata,
                            }
                            append_json(destination / "manifest.jsonl", entry)
                            current["successful_items"] += 1
                            del array, result
                        except (OSError, MemoryError):
                            raise  # storage/resource failures are global, not thousands of item retries
                        except Exception as error:
                            failed = True
                            current["failed_items"] += 1
                            append_json(
                                destination / "errors.jsonl",
                                {
                                    "source_id": item.source_id,
                                    "segment": segment_id,
                                    "variant": variant,
                                    "error": str(error),
                                },
                            )
                        update()
                    if current["state"] == "cancelled":
                        break
                del base
            except (OSError, MemoryError):
                raise
            except Exception as error:
                failed = True
                current["failed_items"] += 1
                append_json(
                    destination / "errors.jsonl", {"source_id": item.source_id, "error": str(error)}
                )
            if current["state"] == "cancelled":
                break
            current["failed_sources" if failed else "completed_sources"] += 1
            update()
        if current["state"] == "running":
            current["state"] = "completed_with_errors" if current["failed_items"] else "completed"
    except Exception as error:
        current.update(state="failed", error=str(error))
    finally:
        current["finished"] = time.time()
        current["current"] = None
        atomic_json(destination / "report.json", current)
        update()
    return current


if __name__ == "__main__":
    run_job(Path(sys.argv[1]))
