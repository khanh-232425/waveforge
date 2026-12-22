"""Independent numerical transforms; stochastic choices are explicit returned metadata."""

from __future__ import annotations

import math
from pathlib import Path

import librosa
import numpy as np
from scipy.signal import fftconvolve

from waveforge.audio import AudioBuffer, FloatArray, checked, decode, resample
from waveforge.config import RIR, Fade, Noise, SpecAugment, Speed, Stretch


def fade_envelope(length: int) -> FloatArray:
    if length < 4:
        raise ValueError("Fade interval needs at least four samples")
    half = length // 2
    return np.concatenate((np.linspace(1, 0, half), np.linspace(0, 1, length - half))).astype(
        np.float32
    )


def waveform(
    audio: AudioBuffer,
    stage: Speed | Stretch | Noise | RIR | Fade,
    rng: np.random.Generator,
    max_samples: int,
    max_transform_elements: int = 16_000_000,
) -> tuple[AudioBuffer, dict]:
    x, sr = audio.samples, audio.sample_rate
    y: np.ndarray
    realized: dict = {}
    if isinstance(stage, (Speed, Stretch)):
        rate = stage.rate.sample(rng)
        target = round(x.shape[-1] / rate)
        if target < 1 or target * x.shape[0] > max_samples:
            raise ValueError("Rate produces an empty or oversized waveform")
        realized = {"rate": rate, "target_samples": target}
        if rate == 1:
            y = x.copy()
        elif isinstance(stage, Speed):
            y = resample(x, sr * rate, sr)
        else:
            estimate = (
                x.shape[0] * (stage.n_fft // 2 + 1) * (2 + max(x.shape[-1], target) // stage.hop)
            )
            if estimate > max_transform_elements:
                raise ValueError(
                    "Time-stretch STFT exceeds feature resource limit; increase hop or shorten input"
                )
            spectrum = librosa.stft(
                x,
                n_fft=stage.n_fft,
                hop_length=stage.hop,
                win_length=stage.n_fft,
                window="hann",
                center=True,
                pad_mode="constant",
            )
            stretched = librosa.phase_vocoder(
                spectrum, rate=rate, hop_length=stage.hop, n_fft=stage.n_fft
            )
            y = librosa.istft(
                stretched,
                hop_length=stage.hop,
                win_length=stage.n_fft,
                n_fft=stage.n_fft,
                window="hann",
                center=True,
                dtype=np.float32,
                length=target,
            )
        realized["algorithm"] = "soxr_hq" if isinstance(stage, Speed) else "librosa phase vocoder"
    elif isinstance(stage, Noise):
        level = stage.level.sample(rng)
        noise = rng.normal(size=x.shape)
        measured = np.sqrt(np.mean(noise**2, axis=-1, keepdims=True))
        signal_rms = np.sqrt(np.mean(x.astype(np.float64) ** 2, axis=-1, keepdims=True))
        target_rms = (
            signal_rms * 10 ** (-level / 20)
            if stage.mode == "snr"
            else np.full_like(signal_rms, 10 ** (level / 20))
        )
        y = x + noise * target_rms / np.maximum(measured, np.finfo(float).tiny)
        realized = {
            "level_db": level,
            "mode": stage.mode,
            "noise_rms": target_rms[:, 0].tolist(),
            "silent_channels_skipped": np.flatnonzero(signal_rms[:, 0] == 0).tolist()
            if stage.mode == "snr"
            else [],
        }
    elif isinstance(stage, RIR):
        impulse, metadata = decode(Path(stage.path), max_samples=max_samples)
        if (
            round(impulse.samples.shape[-1] * sr / impulse.sample_rate) * impulse.samples.shape[0]
            > max_samples
        ):
            raise ValueError("Resampled RIR exceeds sample resource limit")
        h = resample(impulse.samples, impulse.sample_rate, sr)
        if h.shape[0] not in (1, x.shape[0]):
            raise ValueError("RIR must be mono or match the waveform channel count")
        energy = np.sqrt(np.sum(h.astype(np.float64) ** 2, axis=-1, keepdims=True))
        if np.any(energy == 0):
            raise ValueError("RIR contains a zero-energy channel")
        if stage.normalize:
            h = (h / energy).astype(np.float32)
        extent = x.shape[-1] + h.shape[-1] - 1
        if extent * x.shape[0] > max_samples:
            raise ValueError("RIR convolution exceeds sample resource limit")
        wet = stage.wet.sample(rng)
        convolved = np.stack(
            [
                fftconvolve(x[c], h[0 if h.shape[0] == 1 else c], mode="full")
                for c in range(x.shape[0])
            ]
        )
        dry = np.pad(x, ((0, 0), (0, h.shape[-1] - 1)))
        y = wet * convolved + (1 - wet) * dry
        if stage.tail == "trim":
            y = y[:, : x.shape[-1]]
        realized = {
            "wet": wet,
            "rir": metadata,
            "rir_samples": h.shape[-1],
            "normalized": stage.normalize,
            "tail": stage.tail,
        }
    elif isinstance(stage, Fade):
        ratio = stage.ratio.sample(rng)
        length = math.floor(ratio * x.shape[-1])
        y = x.copy()
        starts = []
        if length >= 4 and stage.segments:
            envelope = fade_envelope(length)
            starts = rng.integers(0, x.shape[-1] - length + 1, size=stage.segments).tolist()
            for start in starts:
                y[:, start : start + length] *= envelope
        realized = {
            "ratio": ratio,
            "length": length,
            "starts": starts,
            "skip_reason": "interval shorter than four samples"
            if length < 4
            else ("zero segments" if stage.segments == 0 else None),
        }
    else:
        raise ValueError("Unknown waveform stage")
    return AudioBuffer(checked(y.astype(np.float32)), sr, audio.offset), realized


def mask_features(
    x: FloatArray, stage: SpecAugment, rng: np.random.Generator
) -> tuple[FloatArray, dict]:
    checked(x, 3)
    y = x.copy()
    fill = (
        float(x.min())
        if stage.fill == "minimum"
        else stage.constant
        if stage.fill == "constant"
        else 0.0
    )
    masks = []
    for axis, count, maximum in (
        (1, stage.frequency_masks, stage.frequency_width),
        (2, stage.time_masks, stage.time_width),
    ):
        for _ in range(count):
            width = int(rng.integers(0, min(maximum, x.shape[axis]) + 1))
            start = int(rng.integers(0, x.shape[axis] - width + 1))
            slices = [slice(None)] * 3
            slices[axis] = slice(start, start + width)
            y[tuple(slices)] = fill
            masks.append({"axis": axis, "start": start, "width": width})
    return checked(y, 3), {"masks": masks, "fill": fill, "channels": "shared"}
