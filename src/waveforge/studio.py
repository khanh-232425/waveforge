"""Batch editor processing and file output."""

import base64
import json
import re
from pathlib import Path

import numpy as np

from waveforge.audio import AudioBuffer, decode
from waveforge.config import (
    RIR,
    Fade,
    Features,
    Noise,
    Parameter,
    PipelineConfig,
    Preprocess,
    SpecAugment,
    Speed,
    Stage,
    Stretch,
)
from waveforge.media import room_impulse, wav_bytes
from waveforge.pipeline import PipelineResult, execute


def read_clip(path: Path) -> AudioBuffer:
    audio, _ = decode(path)
    n = audio.samples.shape[1]
    if n != 10 * audio.sample_rate:
        raise ValueError(
            f"Expected 10 s, decoded {n} samples at {audio.sample_rate} Hz ({n / audio.sample_rate:.6f} s)"
        )
    return audio


def render(
    audio: AudioBuffer, key: str, chain: dict, fixed: bool = False, seed: int = 42
) -> PipelineResult:
    prep = Preprocess(
        **{
            k: v
            for kind in ("trim", "channels", "rate", "normalize")
            for k, v in chain.get(kind, {}).items()
        }
    )
    stages: list[Stage] = []
    for kind, p in chain.items():
        if kind in ("speed", "stretch"):
            stages.append(
                (Speed if kind == "speed" else Stretch)(
                    enabled=True, rate=Parameter(value=p["rate"])
                )
            )
        elif kind == "noise":
            stages.append(Noise(enabled=True, level=Parameter(value=p["level"])))
        elif kind == "rir":
            stages.append(
                RIR(
                    enabled=True,
                    path=room_impulse(p["room"], prep.sample_rate or audio.sample_rate),
                    wet=Parameter(value=p["wet"]),
                    tail=p["tail"],
                )
            )
        elif kind == "fade":
            stages.append(
                Fade(enabled=True, segments=p["segments"], ratio=Parameter(value=p["ratio"] / 100))
            )
    stages.append(Features(n_fft=1024, win_length=1024, hop=256, n_mels=96))
    if "spec" in chain:
        stages.append(SpecAugment(enabled=True, fill="minimum", **chain["spec"]))
    config = PipelineConfig(
        seed=seed,
        preprocessing=prep,
        stages=tuple(stages),
        max_samples=32000000,
        max_feature_elements=40000000,
    )
    return execute(audio, config, key, fixed_seconds=10 if fixed else None)


def preview(result: PipelineResult) -> dict:
    a, f = result.waveform, result.features
    return dict(
        peak=result.metadata["peak_above_one"],
        skipped=[
            v["actual"]["skip_reason"]
            for v in result.metadata["stages"]
            if v["stage"] == "fade" and v["actual"].get("skip_reason")
        ],
        wav=base64.b64encode(wav_bytes(a)).decode(),
        seconds=a.samples.shape[1] / a.sample_rate,
        rate=a.sample_rate,
        channels=len(a.samples),
        hz=f.frequencies.tolist(),
        pixels=np.round(f.values.mean(axis=0), 2).tolist(),
    )


def save(folder: Path, name: str, result: PipelineResult, settings: dict) -> str:
    stem = re.sub(r"[^\w.-]", "_", Path(name).stem)[:48] + "-edited"

    def output(ext: str) -> Path:
        return folder / (stem + ext)

    a, f = result.waveform, result.features
    with output(".json").open("x") as file:
        json.dump(
            dict(settings=settings, rate=a.sample_rate, samples=a.samples.shape[1]), file, indent=2
        )
    with output(".wav").open("xb") as wav:
        wav.write(wav_bytes(a))
    if "spec" in settings["chain"]:
        with output(".npz").open("xb") as archive:
            np.savez(archive, logmel=f.values, seconds=f.times, hz=f.frequencies)
    return str(folder)
