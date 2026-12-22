"""Small generated-corpus RSS experiment; outputs evidence, not a throughput promise."""

import json
import platform
import tempfile
import time
from pathlib import Path

import numpy as np
import psutil
import soundfile as sf

from waveforge.config import Fade, Features, Output, PipelineConfig
from waveforge.datasets import record
from waveforge.jobs import PROCESSES, prepare_request, status, submit
from waveforge.pipeline import environment


def benchmark(count: int, root: Path) -> dict:
    corpus = root / f"corpus-{count}"
    corpus.mkdir()
    records = []
    for index in range(count):
        samples = (
            np.sin(2 * np.pi * (200 + index) * np.arange(160000) / 16000).astype(np.float32) * 0.2
        )
        path = corpus / f"{index}.wav"
        sf.write(path, np.stack((samples, samples * 0.5), axis=1), 16000, subtype="FLOAT")
        records.append(record(path))
    config = PipelineConfig(
        stages=(Fade(enabled=True), Features()), output=Output(split_ratios=(1, 0, 0))
    )
    started = time.monotonic()
    job = submit(root / f"run-{count}", prepare_request(config, records))
    process = PROCESSES[str(job)]
    monitor = psutil.Process(process.pid)
    rss = []
    while process.poll() is None:
        try:
            rss.append(monitor.memory_info().rss)
        except psutil.NoSuchProcess:
            break
        time.sleep(0.05)
    report = status(job)
    if report["state"] != "completed":
        raise RuntimeError(report)
    return {
        "sources": count,
        "duration_seconds_per_source": 10,
        "channels": 2,
        "sample_rate": 16000,
        "variants": 1,
        "baseline": True,
        "peak_worker_rss_mib": max(rss) / (1024**2),
        "elapsed_seconds": time.monotonic() - started,
        "items": report["successful_items"],
    }


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="waveforge-benchmark-") as temporary:
        root = Path(temporary)
        measurements = [benchmark(count, root) for count in (5, 30)]
    print(
        json.dumps(
            {
                "environment": environment(),
                "machine": platform.machine(),
                "logical_cpus": psutil.cpu_count(),
                "ram_gib": psutil.virtual_memory().total / (1024**3),
                "measurements": measurements,
            },
            indent=2,
        )
    )
