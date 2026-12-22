"""Explicit STFT/Mel conventions and reconstructible scientific coordinates."""

from dataclasses import dataclass

import librosa
import numpy as np
from numpy.typing import NDArray

from waveforge.audio import AudioBuffer, FloatArray, checked
from waveforge.config import Features


@dataclass(frozen=True)
class FeatureTensor:
    values: FloatArray
    times: NDArray
    frequencies: NDArray
    metadata: dict
    complex_stft: NDArray | None = None


def extract(
    audio: AudioBuffer, settings: Features, max_elements: int, retain_complex: bool = False
) -> FeatureTensor:
    x, sr = audio.samples, audio.sample_rate
    fmax = settings.fmax if settings.fmax is not None else sr / 2
    if not 0 <= settings.fmin < fmax <= sr / 2:
        raise ValueError("Frequency bounds must satisfy 0 ≤ fmin < fmax ≤ Nyquist")
    if not settings.center and x.shape[-1] < settings.n_fft:
        if not settings.pad_short:
            raise ValueError(
                "Audio shorter than FFT; enable centering or explicit short-input padding"
            )
        x = np.pad(x, ((0, 0), (0, settings.n_fft - x.shape[-1])))
    frames_bound = 2 + x.shape[-1] // settings.hop
    if x.shape[0] * (settings.n_fft // 2 + 1) * frames_bound > max_elements:
        raise ValueError("STFT exceeds feature resource limit")
    z = librosa.stft(
        x,
        n_fft=settings.n_fft,
        hop_length=settings.hop,
        win_length=settings.win_length,
        window=settings.window,
        center=settings.center,
        pad_mode=settings.pad_mode,
        dtype=np.complex64,
    )
    exponent = {"magnitude": 1, "power": 2}.get(settings.representation, settings.exponent)
    values = np.abs(z) ** exponent
    frequencies = np.fft.rfftfreq(settings.n_fft, 1 / sr)
    units = "DFT magnitude" if exponent == 1 else "DFT power"
    if settings.representation in ("mel", "logmel"):
        bank = librosa.filters.mel(
            sr=sr,
            n_fft=settings.n_fft,
            n_mels=settings.n_mels,
            fmin=settings.fmin,
            fmax=fmax,
            htk=settings.mel_scale == "htk",
            norm="slaney" if settings.mel_norm == "slaney" else None,
            dtype=np.float32,
        )
        if np.any(bank.max(axis=1) == 0):
            raise ValueError("Empty Mel filters: reduce Mel bins or increase FFT size")
        if x.shape[0] * settings.n_mels * z.shape[-1] > max_elements:
            raise ValueError("Mel tensor exceeds feature resource limit")
        values = np.einsum("mf,cft->cmt", bank, values)
        frequencies = librosa.mel_frequencies(
            n_mels=settings.n_mels + 2,
            fmin=settings.fmin,
            fmax=fmax,
            htk=settings.mel_scale == "htk",
        )[1:-1]
        units = "Mel " + units
    if settings.representation == "logmel":
        if settings.logarithm == "ln":
            values = np.log(np.maximum(values, settings.floor))
            units = f"ln(Mel), floor={settings.floor:g}"
        else:
            factor = 10 if exponent == 2 else 20
            values = factor * np.log10(np.maximum(values, settings.floor) / settings.reference)
            if settings.top_db is not None:
                values = np.maximum(values, values.max() - settings.top_db)
            units = f"Mel dB, ref={settings.reference:g}, floor={settings.floor:g}"
    stats = None
    if settings.normalization == "per_bin":
        mean = values.mean(axis=-1, keepdims=True, dtype=np.float64)
        std = values.std(axis=-1, keepdims=True, dtype=np.float64)
        values = (values - mean) / np.maximum(std, 1e-8)
        stats = {"mean": mean.tolist(), "std": std.tolist(), "epsilon": 1e-8}
        units = "per-bin standardized (dimensionless)"
    values = checked(values.astype(np.float32), 3)
    offset = 0 if settings.center else settings.n_fft / 2
    times = (np.arange(values.shape[-1]) * settings.hop + offset) / sr
    meta = {
        "settings": settings.model_dump(mode="json"),
        "resolved_fmax": fmax,
        "units": units,
        "normalization_statistics": stats,
        "times_seconds": times.tolist(),
        "frequencies_hz": frequencies.tolist(),
        "source_offset_seconds": audio.offset,
        "valid_frames": values.shape[-1],
    }
    return FeatureTensor(values, times, frequencies, meta, z if retain_complex else None)
