"""Generate a tiny licensed-by-this-project signal and export actual tensors.

Run: uv run python examples/synthetic_workflow.py /tmp/waveforge-demo
The destination must not exist. No private recordings or models are needed.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from waveforge.config import FeatureConfig, PipelineConfig, StageConfig
from waveforge.datasets import import_manifest
from waveforge.datasets.jobs import JobOptions, prepare_job
from waveforge.datasets.worker import execute
from waveforge.exports import TensorWriter


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=False)
    rows = []
    for index, frequency in enumerate((300, 500, 700)):
        t = np.arange(16000, dtype=np.float64) / 16000
        waveform = (0.3 * np.sin(2 * np.pi * frequency * t)).astype(np.float32)
        path = args.destination / f"tone-{index}.wav"
        sf.write(path, np.stack([waveform, waveform * 0.5], axis=-1), 16000, subtype="FLOAT")
        rows.append(
            {
                "path": path.name,
                "source_id": f"tone-{index}",
                "group_id": f"source-{index}",
                "label": {"frequency_hz": frequency},
                "transcript": None,
            }
        )
    manifest = args.destination / "sources.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    config = PipelineConfig(
        features=FeatureConfig(n_mels=40),
        stages=(
            StageConfig("fade", "fade"),
            StageConfig("noise", "noise", noise_db=25),
            StageConfig("mask", "specaugment"),
        ),
    )
    root = prepare_job(
        args.destination / "export", import_manifest(manifest), config, JobOptions(output="both")
    )
    report = execute(root, TensorWriter(root, "npz"))
    assert report["state"] == "completed", report
    for line in (root / "manifest.jsonl").read_text().splitlines():
        row = json.loads(line)
        with np.load(root / row["artifacts"]["tensors"]["path"], allow_pickle=False) as tensors:
            assert tensors["waveform"].ndim == 2 and tensors["features"].ndim == 3
            assert all(np.isfinite(tensors[name]).all() for name in tensors.files)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
