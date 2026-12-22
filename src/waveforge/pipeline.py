"""One engine for previews and batch items, with isolated versioned RNG streams."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import shutil
import subprocess
from dataclasses import dataclass, replace

import numpy as np
import soundfile as sf

from waveforge.audio import AudioBuffer, FloatArray, preprocess
from waveforge.augmentations import mask_features, waveform
from waveforge.config import Features, PipelineConfig, SpecAugment
from waveforge.features import FeatureTensor, extract


def seed_for(root: int, source: str, segment: int, variant: int, stage: str, purpose: str) -> int:
    payload = json.dumps(
        ["waveforge-rng-v1", root, source, segment, variant, stage, purpose], separators=(",", ":")
    ).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:16], "big")


def environment() -> dict:
    versions: dict[str, str | None] = {}
    for package in (
        "waveforge",
        "numpy",
        "scipy",
        "librosa",
        "soundfile",
        "soxr",
        "torch",
        "pydantic",
    ):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    for binary in ("ffmpeg", "ffprobe"):
        versions[binary] = (
            subprocess.check_output([binary, "-version"], text=True).splitlines()[0]
            if shutil.which(binary)
            else None
        )
    versions["libsndfile"] = sf.__libsndfile_version__
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "libraries": versions,
    }


@dataclass(frozen=True)
class PipelineResult:
    waveform: AudioBuffer
    features: FeatureTensor
    intermediates: dict[str, FloatArray]
    metadata: dict


def execute(
    audio: AudioBuffer,
    config: PipelineConfig,
    source: str,
    variant: int = 0,
    segment: int = 0,
    baseline: bool = False,
    retain: bool = False,
    preprocessed: bool = False,
    fixed_seconds: int | None = None,
) -> PipelineResult:
    """Call with the same source/segment/variant context for preview/export parity."""
    config = PipelineConfig.model_validate_json(config.model_dump_json())
    if audio.samples.size > config.max_samples:
        raise ValueError("Input exceeds sample resource limit")
    current, prep = (
        (audio, {"already_preprocessed": True})
        if preprocessed
        else preprocess(audio, config.preprocessing, config.max_samples)
    )
    input_name = "preprocessed_segment" if preprocessed else "decoded"
    intermediates = (
        {input_name: audio.samples.copy(), "preprocessed": current.samples.copy()} if retain else {}
    )
    feature: FeatureTensor | None = None
    provenance = []
    for stage in config.stages:
        entry: dict = {"stage": stage.kind, "configured": stage.model_dump(mode="json")}
        if isinstance(stage, Features):
            if fixed_seconds is not None:
                size = current.sample_rate * fixed_seconds
                if size <= 0 or size * len(current.samples) > config.max_samples:
                    raise ValueError("Invalid fixed output size")
                delta = size - current.samples.shape[1]
                entry["end_adjustment_samples"] = delta
                samples = (
                    np.pad(current.samples, ((0, 0), (0, delta)))
                    if delta > 0
                    else current.samples[:, :size]
                )
                current = replace(current, samples=samples)
            feature = extract(current, stage, config.max_feature_elements, retain_complex=retain)
            entry.update(status="applied", actual=feature.metadata)
        else:
            gate_seed = seed_for(config.seed, source, segment, variant, stage.kind, "gate")
            parameter_seed = seed_for(
                config.seed, source, segment, variant, stage.kind, "parameters"
            )
            gate = float(np.random.Generator(np.random.PCG64(gate_seed)).random())
            applied = stage.enabled and not baseline and gate < stage.probability
            entry.update(
                gate_seed=gate_seed,
                parameter_seed=parameter_seed,
                gate_draw=gate,
                status="applied" if applied else "skipped",
                reason="baseline"
                if baseline
                else "disabled"
                if not stage.enabled
                else "probability"
                if not applied
                else None,
            )
            if applied:
                rng = np.random.Generator(np.random.PCG64(parameter_seed))
                if isinstance(stage, SpecAugment):
                    if feature is None:
                        raise ValueError("SpecAugment has no feature input")
                    values, actual = mask_features(feature.values, stage, rng)
                    feature = replace(feature, values=values)
                else:
                    current, actual = waveform(
                        current, stage, rng, config.max_samples, config.max_feature_elements
                    )
                entry["actual"] = actual
        provenance.append(entry)
        if retain:
            value = current.samples if feature is None else feature.values
            if sum(a.nbytes for a in intermediates.values()) + value.nbytes > 256 * 1024**2:
                raise ValueError("Preview intermediates exceed 256 MiB; shorten the preview input")
            intermediates[stage.kind] = value.copy()
    if feature is None:
        raise ValueError("Missing feature extraction")
    metadata = {
        "schema_version": 1,
        "configuration_hash": config.identity(),
        "source_id": source,
        "segment": segment,
        "variant": variant,
        "baseline": baseline,
        "root_seed": config.seed,
        "rng": "waveforge-rng-v1 / SHA256 first 128 bits / PCG64",
        "preprocessing": prep,
        "stages": provenance,
        "sample_rate": current.sample_rate,
        "source_offset_seconds": current.offset,
        "waveform_samples": current.samples.shape[-1],
        "features": feature.metadata,
        "peak_above_one": bool(np.abs(current.samples).max() > 1),
    }
    return PipelineResult(current, feature, intermediates, metadata)
