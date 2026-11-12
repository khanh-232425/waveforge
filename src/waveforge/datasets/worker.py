"""Worker uses no Streamlit APIs and retains only the active source/variant tensors."""

import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from waveforge.audio import content_hash, decode, preprocess
from waveforge.config import PipelineConfig
from waveforge.datasets import DatasetRecord
from waveforge.datasets.contracts import ExportRecord, Writer
from waveforge.datasets.jobs import (
    JobOptions,
    append_json,
    atomic_json,
    sample_identity,
    variant_indices,
)
from waveforge.datasets.lengths import LengthPolicy, apply_length, segments
from waveforge.pipeline import RunContext, run


def execute(root: Path, writer: Writer) -> dict[str, Any]:
    """Run a prepared snapshot. Writer failures never become successful manifest rows."""
    status: dict[str, Any] = json.loads((root / "status.json").read_text())
    started = time.monotonic()
    status.update(state="running", pid=os.getpid())

    def publish() -> None:
        status["elapsed_seconds"] = time.monotonic() - started
        status["unfinished_sources"] = (
            status["sources_total"] - status["completed"] - status["failed"]
        )
        atomic_json(root / "status.json", status)

    def cancelled() -> bool:
        if (root / "cancel.request").exists():
            status.update(state="cancelled", running=0)
            return True
        return False

    try:
        from waveforge.exports import environment

        atomic_json(root / "environment.json", environment())
        snapshot = json.loads((root / "job.json").read_text())
        if snapshot.get("schema_version") != 1:
            raise ValueError("Unsupported job schema_version; expected 1")
        config = PipelineConfig.from_json(json.dumps(snapshot["pipeline"]))
        raw_options = dict(snapshot["options"])
        raw_options["length"] = LengthPolicy(**raw_options["length"])
        options = JobOptions(**raw_options)
        records = tuple(DatasetRecord(**r) for r in snapshot["records"])
        publish()
        for record in records:
            if cancelled():
                break
            status.update(pending=status["pending"] - 1, running=1, current_source=record.source_id)
            publish()
            source_failed = False
            try:
                path = Path(record.path)
                if path.stat().st_size > options.max_file_bytes:
                    raise ValueError("Input file exceeds configured file-size guard")
                if content_hash(path) != record.content_sha256:
                    raise ValueError("Source content changed since validation/submission")
                audio = decode(
                    path,
                    track=record.track,
                    source_id=record.source_id,
                    max_bytes=config.max_array_bytes,
                )
                if audio.metadata["content_sha256"] != record.content_sha256:
                    raise ValueError("Source content changed during decoding")
                baseline = preprocess(audio, config.preprocess, max_bytes=config.max_array_bytes)
                # Release decoded original once preprocessing owns its new buffer.
                del audio
                indices = variant_indices(record, options)
                count = (
                    baseline.samples.shape[-1]
                    + (options.length.segment_samples or baseline.samples.shape[-1])
                    - 1
                ) // (options.length.segment_samples or baseline.samples.shape[-1])
                status["known_items_pending"] = count * len(indices)
                for segment_id, segment in segments(baseline, options.length, record.transcript):
                    for variant in indices:
                        if cancelled():
                            break
                        try:
                            for asset, digest in snapshot["rir_assets"].items():
                                if content_hash(Path(asset)) != digest:
                                    raise ValueError("RIR content changed since job submission")
                            context = RunContext(
                                record.source_id, record.content_sha256, segment_id, variant
                            )
                            result = run(
                                segment, config, context, augment=variant != 0, preprocessed=True
                            )
                            candidates = {
                                "waveform": result.waveform.samples,
                                "features": result.features.values,
                            }
                            names = (
                                list(candidates) if options.output == "both" else [options.output]
                            )
                            arrays, layouts = {}, {}
                            for name in names:
                                array, length_info = apply_length(
                                    candidates[name],
                                    options.length,
                                    record.transcript,
                                    config.max_array_bytes,
                                )
                                arrays[name] = array
                                layouts[name] = {
                                    "shape": list(array.shape),
                                    "dtype": str(array.dtype),
                                    "layout": "C,T" if name == "waveform" else "C,F,K",
                                    **length_info,
                                }
                            metadata = {
                                "schema_version": 1,
                                "source_id": record.source_id,
                                "filename": Path(record.path).name,
                                "content_sha256": record.content_sha256,
                                "group_id": record.group_id,
                                "label": json.loads(record.label_json),
                                "transcript": record.transcript,
                                "track": record.track,
                                "segment_id": segment_id,
                                "variant": variant,
                                "source_offset_seconds": segment.offset_seconds,
                                "segment_input_samples": segment.samples.shape[-1],
                                "sample_rate": result.waveform.sample_rate,
                                "audio": result.waveform.metadata,
                                "arrays": layouts,
                                "features": result.features.metadata,
                                "frequency_hz": result.features.frequencies.tolist(),
                                "frame_time_origin_seconds": float(result.features.times[0]),
                                "frame_hop_seconds": config.features.hop_length
                                / result.waveform.sample_rate,
                                "provenance": result.provenance,
                            }
                            export_record = ExportRecord(
                                sample_identity(record, segment_id, variant),
                                record.split or "train",
                                arrays,
                                metadata,
                            )
                            artifacts = writer.write(export_record)
                            append_json(
                                root / "manifest.jsonl",
                                {
                                    **metadata,
                                    "sample_id": export_record.sample_id,
                                    "split": export_record.split,
                                    "artifacts": artifacts,
                                },
                            )
                            status["items_completed"] += 1
                            del export_record, arrays, candidates, result, array
                        except OSError:
                            # Storage failures are global; continuing would misrepresent job health.
                            raise
                        except (ValueError, RuntimeError) as exc:
                            source_failed = True
                            status["items_failed"] += 1
                            append_json(
                                root / "errors.jsonl",
                                {
                                    "source_id": record.source_id,
                                    "segment_id": segment_id,
                                    "variant": variant,
                                    "error": str(exc),
                                },
                            )
                        status["known_items_pending"] -= 1
                        publish()
                    if status["state"] == "cancelled":
                        break
                del baseline
            except (ValueError, RuntimeError, FileNotFoundError) as exc:
                source_failed = True
                append_json(
                    root / "errors.jsonl", {"source_id": record.source_id, "error": str(exc)}
                )
            if status["state"] == "cancelled":
                break
            status["failed" if source_failed else "completed"] += 1
            status.update(running=0, known_items_pending=0)
            append_json(
                root / "events.jsonl",
                {
                    "source_id": record.source_id,
                    "status": "failed" if source_failed else "completed",
                },
            )
            publish()
        if status["state"] == "running":
            status["state"] = "completed_with_errors" if status["failed"] else "completed"
    except Exception as exc:
        status.update(state="failed", running=0, error=f"{type(exc).__name__}: {exc}")
        append_json(root / "errors.jsonl", {"scope": "job", "error": status["error"]})
    publish()
    atomic_json(root / "report.json", status)
    return status


def main() -> None:
    import fcntl

    from waveforge.exports import TensorWriter

    root = Path(sys.argv[1])
    try:
        # Process-scoped OS lock also prevents concurrent workers from separate UI sessions.
        lock_path = Path(tempfile.gettempdir()) / f"waveforge-worker-{os.getuid()}.lock"
        with lock_path.open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError("Another WaveForge worker is active for this user") from exc
            snapshot = json.loads((root / "job.json").read_text())
            execute(root, TensorWriter(root, snapshot["options"]["format"]))
    except Exception as exc:
        status = json.loads((root / "status.json").read_text())
        status.update(state="failed", running=0, error=str(exc))
        atomic_json(root / "status.json", status)
        atomic_json(root / "report.json", status)
        raise


if __name__ == "__main__":
    main()
