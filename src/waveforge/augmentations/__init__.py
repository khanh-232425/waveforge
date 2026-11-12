"""Six numerical augmentations. No module-global random state or UI dependencies."""

import math
from dataclasses import replace
from typing import Any

import librosa
import numpy as np
from scipy.signal import fftconvolve

from waveforge.audio import decode, guard_size, resample
from waveforge.config import StageConfig
from waveforge.contracts import AudioBuffer, FeatureTensor, FloatArray


def fade_envelope(length: int) -> FloatArray:
    if length < 4:
        raise ValueError("Fade envelope requires at least four samples")
    half = length // 2
    return np.concatenate([np.linspace(1, 0, half), np.linspace(0, 1, length - half)]).astype(
        np.float32
    )


def fade(samples: FloatArray, starts: list[int], length: int) -> FloatArray:
    """Replay explicit intervals; overlaps multiply, including repeated starts."""
    out = samples.copy()
    envelope = fade_envelope(length)
    for start in starts:
        if not 0 <= start <= samples.shape[-1] - length:
            raise ValueError("Fade interval outside waveform")
        out[:, start : start + length] *= envelope
    return out


def sampled_rate(cfg: StageConfig, rng: np.random.Generator) -> float:
    if cfg.rates:
        return float(rng.choice(cfg.rates))
    if cfg.rate_range:
        return float(rng.uniform(cfg.rate_range[0], cfg.rate_range[1]))
    return cfg.rate


def waveform(
    audio: AudioBuffer, cfg: StageConfig, rng: np.random.Generator, max_bytes: int
) -> tuple[AudioBuffer, dict[str, Any]]:
    x, sr = audio.samples, audio.sample_rate
    params: dict[str, Any] = {}
    if cfg.kind in {"speed", "stretch"}:
        rate = sampled_rate(cfg, rng)
        length = round(x.shape[-1] / rate)
        guard_size(x.shape[0], length, max_bytes)
        params = {"rate": rate, "target_samples": length, "rounding": "nearest ties-to-even"}
        if rate == 1:
            y = x.copy()
        elif cfg.kind == "speed":
            y = resample(x, sr * rate, sr, length=length)
            params["algorithm"] = "soxr_hq"
        else:
            frames = 2 + math.ceil(max(x.shape[-1], length) / cfg.hop_length)
            guard_size(x.shape[0] * (cfg.n_fft // 2 + 1), frames, max_bytes, bytes_per_value=8)
            spectrum = librosa.stft(
                x,
                n_fft=cfg.n_fft,
                win_length=cfg.win_length,
                hop_length=cfg.hop_length,
                window=cfg.window,
                center=True,
                pad_mode="constant",
                dtype=np.complex64,
            )
            stretched = librosa.phase_vocoder(
                spectrum, rate=rate, hop_length=cfg.hop_length, n_fft=cfg.n_fft
            )
            y = librosa.istft(
                stretched,
                n_fft=cfg.n_fft,
                win_length=cfg.win_length,
                hop_length=cfg.hop_length,
                window=cfg.window,
                center=True,
                dtype=np.float32,
                length=length,
            )
            params["algorithm"] = "librosa phase vocoder; centered constant padding"
    elif cfg.kind == "noise":
        noise = rng.standard_normal(x.shape)
        rms = np.sqrt(np.mean(x.astype(np.float64) ** 2, axis=-1, keepdims=True))
        target = (
            rms * 10 ** (-cfg.noise_db / 20)
            if cfg.noise_mode == "snr"
            else np.full_like(rms, 10 ** (cfg.noise_db / 20))
        )
        noise *= target / np.sqrt(np.mean(noise**2, axis=-1, keepdims=True))
        y = (x + noise).astype(np.float32)
        params = {
            "mode": cfg.noise_mode,
            "db": cfg.noise_db,
            "noise_rms": target[:, 0].tolist(),
            "silent_snr_channels": np.where(rms[:, 0] == 0)[0].tolist()
            if cfg.noise_mode == "snr"
            else [],
        }
    elif cfg.kind == "rir":
        rir = decode(cfg.rir_path, max_bytes=max_bytes)
        guard_size(
            rir.samples.shape[0], math.ceil(rir.samples.shape[-1] * sr / rir.sample_rate), max_bytes
        )
        h = resample(rir.samples, rir.sample_rate, sr)
        if h.shape[0] not in (1, x.shape[0]):
            raise ValueError("RIR channels must be mono or match input channels")
        energy = np.sum(h.astype(np.float64) ** 2, axis=-1, keepdims=True)
        if np.any(energy == 0):
            raise ValueError("RIR has a zero-energy channel")
        if cfg.rir_normalize:
            h = (h / np.sqrt(energy)).astype(np.float32)
        full_length = x.shape[-1] + h.shape[-1] - 1
        guard_size(x.shape[0], full_length, max_bytes)
        y = np.stack(
            [
                fftconvolve(x[c], h[0 if h.shape[0] == 1 else c], mode="full")
                for c in range(x.shape[0])
            ]
        )
        if cfg.tail == "trim":
            y = y[:, : x.shape[-1]]
        dry = np.pad(x, ((0, 0), (0, y.shape[-1] - x.shape[-1])))
        y = (cfg.wet * y + (1 - cfg.wet) * dry).astype(np.float32)
        params = {
            "rir_sha256": rir.metadata["content_sha256"],
            "rir_filename": rir.metadata["filename"],
            "rir_original_rate": rir.sample_rate,
            "rir_samples": h.shape[-1],
            "rir_decoder": rir.metadata,
            "normalization": "unit_energy" if cfg.rir_normalize else "none",
            "wet": cfg.wet,
            "tail": cfg.tail,
            "delay_alignment": "none",
        }
    elif cfg.kind == "fade":
        length = math.floor(cfg.ratio * x.shape[-1])
        if length < 4 or cfg.segments == 0:
            y = x.copy()
            params = {
                "starts": [],
                "length": length,
                "skip_reason": "short_segment" if length < 4 else "zero_segments",
            }
        else:
            starts = rng.integers(0, x.shape[-1] - length + 1, size=cfg.segments).tolist()
            y = fade(x, starts, length)
            params = {"starts": starts, "length": length, "curve": "linear", "minimum_gain": 0}
    else:
        raise ValueError(f"{cfg.kind} is not a waveform augmentation")
    return replace(audio, samples=y.astype(np.float32)), params


def specaugment(
    features: FeatureTensor, cfg: StageConfig, rng: np.random.Generator
) -> tuple[FeatureTensor, dict[str, Any]]:
    if features.metadata["representation"] not in {"mel", "logmel"}:
        raise ValueError("SpecAugment requires Mel or Log-Mel")
    y = features.values.copy()
    value = (
        0.0 if cfg.fill == "zero" else float(y.min()) if cfg.fill == "minimum" else cfg.fill_value
    )
    masks: list[dict[str, Any]] = []
    groups = [None] if cfg.shared_masks else list(range(y.shape[0]))
    for channel in groups:
        for axis, count, maximum in [
            (1, cfg.frequency_masks, cfg.frequency_width),
            (2, cfg.time_masks, cfg.time_width),
        ]:
            for _ in range(count):
                width = int(rng.integers(0, min(maximum, y.shape[axis]) + 1))
                start = int(rng.integers(0, y.shape[axis] - width + 1))
                selection = [slice(None), slice(None), slice(None)]
                if channel is not None:
                    selection[0] = slice(channel, channel + 1)
                selection[axis] = slice(start, start + width)
                y[tuple(selection)] = value
                masks.append({"axis": axis, "channel": channel, "start": start, "width": width})
    return replace(features, values=y), {
        "masks": masks,
        "fill_value": value,
        "fill_units": features.metadata["units"],
    }
