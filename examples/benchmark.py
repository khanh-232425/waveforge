"""Fresh-process RSS evidence; fixed source size, increasing corpus count.

Run: uv run python examples/benchmark.py --count 10 --seconds 2
macOS ru_maxrss is bytes; Linux reports KiB. Results print as JSON.
"""

import argparse
import json
import platform
import resource
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from waveforge.config import FeatureConfig, PipelineConfig, StageConfig
from waveforge.datasets import import_paths
from waveforge.datasets.jobs import JobOptions, prepare_job
from waveforge.datasets.worker import execute
from waveforge.exports import TensorWriter


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--seconds", type=int, default=2)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="waveforge-benchmark-") as directory:
        base = Path(directory)
        paths = []
        for i in range(args.count):
            path = base / f"{i}.wav"
            t = np.arange(16000 * args.seconds) / 16000
            x = (0.3 * np.sin(2 * np.pi * (300 + i) * t)).astype(np.float32)
            sf.write(path, np.stack([x, x * 0.5], axis=-1), 16000, subtype="FLOAT")
            paths.append(path)
        del x, t
        cfg = PipelineConfig(
            features=FeatureConfig(n_mels=40),
            stages=(StageConfig("noise", "noise"), StageConfig("fade", "fade")),
        )
        root = prepare_job(
            base / "output", import_paths(paths), cfg, JobOptions(output="both"), ratios=(1, 0, 0)
        )
        start = time.monotonic()
        report = execute(root, TensorWriter(root, "npz"))
        elapsed = time.monotonic() - start
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_mib = rss / (1024**2 if platform.system() == "Darwin" else 1024)
        hardware = platform.machine()
        if platform.system() == "Darwin":
            hardware = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip()
        print(
            json.dumps(
                {
                    "hardware": hardware,
                    "platform": platform.platform(),
                    "python": platform.python_version(),
                    "sources": args.count,
                    "seconds_per_source": args.seconds,
                    "channels": 2,
                    "sample_rate": 16000,
                    "variants": 1,
                    "baseline": True,
                    "peak_rss_mib": peak_mib,
                    "elapsed_seconds": elapsed,
                    "report": report,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
