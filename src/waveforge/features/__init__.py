"""Unnormalized windowed DFT, explicit Mel weights, and numerical logarithms."""

from dataclasses import asdict
from typing import Any

import librosa
import numpy as np
from numpy.typing import NDArray

from waveforge.audio import guard_size
from waveforge.config import FeatureConfig
from waveforge.contracts import AudioBuffer, FeatureTensor, FloatArray


def stft(
    audio: AudioBuffer, cfg: FeatureConfig, max_bytes: int = 256 * 1024 * 1024
) -> NDArray[np.complex64]:
    x = audio.samples
    if not cfg.center and x.shape[-1] < cfg.n_fft:
        if cfg.short_policy == "reject":
            raise ValueError(
                "Noncentered STFT requires n_fft samples; select explicit short padding"
            )
        guard_size(x.shape[0], cfg.n_fft, max_bytes)
        x = np.pad(x, ((0, 0), (0, cfg.n_fft - x.shape[-1])))
    frames = (
        1
        + (x.shape[-1] + (2 * (cfg.n_fft // 2) if cfg.center else 0) - cfg.n_fft) // cfg.hop_length
    )
    guard_size(x.shape[0] * (1 + cfg.n_fft // 2), frames, max_bytes, bytes_per_value=8)
    return librosa.stft(
        x,
        n_fft=cfg.n_fft,
        win_length=cfg.win_length,
        hop_length=cfg.hop_length,
        window=cfg.window,
        center=cfg.center,
        pad_mode=cfg.pad_mode,
        dtype=np.complex64,
    )


def mel_bank(sr: int, cfg: FeatureConfig) -> tuple[FloatArray, NDArray[np.float64]]:
    fmax = sr / 2 if cfg.fmax is None else cfg.fmax
    if not 0 <= cfg.fmin < fmax <= sr / 2:
        raise ValueError("Require 0 <= fmin < fmax <= Nyquist (sample_rate/2)")
    weights = librosa.filters.mel(
        sr=sr,
        n_fft=cfg.n_fft,
        n_mels=cfg.n_mels,
        fmin=cfg.fmin,
        fmax=fmax,
        htk=cfg.mel_scale == "htk",
        norm="slaney" if cfg.mel_norm == "slaney" else None,
        dtype=np.float32,
    )
    if np.any(np.sum(weights, axis=1) == 0):
        raise ValueError(
            "Empty Mel filter: reduce n_mels, increase n_fft, or widen frequency range"
        )
    centers = librosa.mel_frequencies(
        n_mels=cfg.n_mels + 2, fmin=cfg.fmin, fmax=fmax, htk=cfg.mel_scale == "htk"
    )[1:-1]
    return weights, centers.astype(np.float64)


def logarithm(values: FloatArray, cfg: FeatureConfig) -> tuple[FloatArray, float]:
    ref = max(float(np.max(values)), cfg.floor) if cfg.reference == "peak" else cfg.reference
    safe = np.maximum(values.astype(np.float64), cfg.floor)
    if cfg.log == "ln":
        result = np.log(safe)
    else:
        result = (10 if cfg.scaling == "power" else 20) * np.log10(safe / ref)
        if cfg.top_db is not None:
            result = np.maximum(result, np.max(result) - cfg.top_db)
    return result.astype(np.float32), float(ref)


def extract(
    audio: AudioBuffer, cfg: FeatureConfig, max_bytes: int = 256 * 1024 * 1024
) -> FeatureTensor:
    spectrum = stft(audio, cfg, max_bytes)
    values = np.abs(spectrum).astype(np.float32)
    if cfg.scaling == "power":
        values = np.square(values)
    del spectrum
    frequencies = np.fft.rfftfreq(cfg.n_fft, 1 / audio.sample_rate)
    metadata: dict[str, Any] = {
        "settings": asdict(cfg),
        "representation": cfg.representation,
        "layout": "C,F,K",
        "sample_rate": audio.sample_rate,
        "source_offset_seconds": audio.offset_seconds,
        "input_samples": audio.samples.shape[-1],
        "units": f"DFT {cfg.scaling}",
        "window_convention": "periodic (fftbins=True), centered within FFT support",
    }
    if cfg.representation != "stft":
        guard_size(cfg.n_mels, 1 + cfg.n_fft // 2, max_bytes)
        bank, frequencies = mel_bank(audio.sample_rate, cfg)
        guard_size(values.shape[0] * cfg.n_mels, values.shape[-1], max_bytes)
        values = np.einsum("mf,cfk->cmk", bank, values, optimize=True)
        metadata["units"] = f"Mel-weighted {cfg.scaling}"
        metadata["resolved_fmax"] = audio.sample_rate / 2 if cfg.fmax is None else cfg.fmax
    if cfg.representation == "logmel":
        values, reference = logarithm(values, cfg)
        metadata["resolved_reference"] = reference
        metadata["units"] = (
            f"dB re {reference:g} ({cfg.scaling})" if cfg.log == "db" else f"ln(Mel {cfg.scaling})"
        )
        metadata["top_db_applies_to_export"] = cfg.log == "db" and cfg.top_db is not None
    if cfg.normalization != "none":
        axes = (-2, -1) if cfg.normalization == "per_channel" else (-1,)
        mean = np.mean(values, axis=axes, keepdims=True, dtype=np.float64)
        std = np.std(values, axis=axes, keepdims=True, dtype=np.float64)
        denominator = np.maximum(std, cfg.norm_epsilon)
        values = ((values - mean) / denominator).astype(np.float32)
        metadata["normalization_statistics"] = {
            "mean": mean.tolist(),
            "denominator": denominator.tolist(),
        }
        metadata["units"] = "normalized units"
    # Noncentered timestamps use the midpoint of actual window sample support.
    midpoint = (cfg.n_fft - cfg.win_length) // 2 + (cfg.win_length - 1) / 2
    times = (
        np.arange(values.shape[-1], dtype=np.float64) * cfg.hop_length
        + (0 if cfg.center else midpoint)
    ) / audio.sample_rate
    metadata["time_origin"] = "stage-local frame center; source offset stored separately"
    metadata["valid_frames"] = values.shape[-1]
    return FeatureTensor(values.astype(np.float32), times, frequencies, metadata)
