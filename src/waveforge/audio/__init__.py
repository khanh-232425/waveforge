"""Decoding and deterministic preprocessing with explicit channel axes."""

import hashlib
import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf

from waveforge.config import PreprocessConfig
from waveforge.contracts import AudioBuffer, FloatArray


def content_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def decoder_command(arguments: list[str], *, timeout: int) -> subprocess.CompletedProcess[bytes]:
    try:
        return subprocess.run(arguments, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise ValueError(f"{arguments[0]} exceeded its {timeout}s timeout") from exc
    except FileNotFoundError as exc:
        raise ValueError(f"Required decoder executable is missing: {arguments[0]}") from exc


def binary_version(name: str) -> str | None:
    if not shutil.which(name):
        return None
    result = decoder_command([name, "-version"], timeout=10)
    return (
        result.stdout.decode(errors="replace").splitlines()[0] if result.returncode == 0 else None
    )


def probe(path: Path) -> list[dict[str, Any]]:
    """Return audio streams in audio-track order (not container stream order)."""
    if not path.is_file():
        raise ValueError(f"Input does not exist: {path}")
    if not shutil.which("ffprobe"):
        try:
            info = sf.info(path)
            return [
                {
                    "index": 0,
                    "sample_rate": info.samplerate,
                    "channels": info.channels,
                    "duration": info.duration,
                    "frames": info.frames,
                    "probe": "soundfile",
                }
            ]
        except (sf.LibsndfileError, RuntimeError) as exc:
            raise ValueError("Install FFmpeg and ffprobe to probe this container") from exc
    result = decoder_command(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_streams",
            "-of",
            "json",
            str(path),
        ],
        timeout=30,
    )
    if result.returncode:
        message = result.stderr.decode(errors="replace")[-2000:]
        raise ValueError(f"Cannot probe {path.name}: {message}")
    streams: list[dict[str, Any]] = json.loads(result.stdout)["streams"]
    if not streams:
        raise ValueError(f"No audio tracks in {path.name}")
    return streams


def guard_size(channels: int, samples: int, limit: int, *, bytes_per_value: int = 4) -> None:
    if channels <= 0 or samples <= 0:
        raise ValueError("Empty audio is not supported")
    if channels * samples * bytes_per_value > limit:
        raise ValueError(
            f"Array exceeds {limit} byte limit; shorten input or explicitly raise the guard"
        )


def decode(
    path: str | Path,
    *,
    track: int = 0,
    source_id: str | None = None,
    max_bytes: int = 256 * 1024 * 1024,
) -> AudioBuffer:
    path = Path(path).resolve()
    streams = probe(path)
    if type(track) is not int or not 0 <= track < len(streams):
        raise ValueError(f"Audio track must be in [0, {len(streams) - 1}]")
    info = streams[track]
    channels, sr = int(info["channels"]), int(info["sample_rate"])
    duration = float(info.get("duration", 0) or 0)
    if duration > 0:
        guard_size(channels, max(1, math.ceil(duration * sr)), max_bytes)
    # SoundFile has no multi-track selector. Use it only for a single audio stream.
    data: FloatArray | None = None
    backend = "soundfile"
    if len(streams) == 1:
        try:
            with sf.SoundFile(path) as stream:
                guard_size(stream.channels, len(stream), max_bytes)
                sr = stream.samplerate
                data = stream.read(dtype="float32", always_2d=True).T.copy()
        except (sf.LibsndfileError, RuntimeError):
            pass
    if data is None:
        if not shutil.which("ffmpeg"):
            raise ValueError("This format/track requires FFmpeg; install ffmpeg and ffprobe")
        # Bound decoded samples even for containers with missing or misleading duration.
        # Decode to a temporary file, never collect an unbounded subprocess stdout buffer.
        limit_samples = max_bytes // (channels * 4)
        with tempfile.TemporaryDirectory(prefix="waveforge-decode-") as directory:
            raw = Path(directory) / "audio.f32"
            result = decoder_command(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-v",
                    "error",
                    "-i",
                    str(path),
                    "-map",
                    f"0:a:{track}",
                    "-t",
                    str((limit_samples + 1) / sr),
                    "-f",
                    "f32le",
                    "-acodec",
                    "pcm_f32le",
                    "-ar",
                    str(sr),
                    "-ac",
                    str(channels),
                    str(raw),
                ],
                timeout=120,
            )
            if result.returncode:
                raise ValueError(
                    f"FFmpeg decode failed: {result.stderr.decode(errors='replace')[-2000:]}"
                )
            guard_size(channels, raw.stat().st_size // (channels * 4), max_bytes)
            data = np.fromfile(raw, dtype="<f4").reshape(-1, channels).T.copy()
        backend = "ffmpeg"
    digest = content_hash(path)
    return AudioBuffer(
        data,
        sr,
        source_id or digest,
        metadata={
            "filename": path.name,
            "content_sha256": digest,
            "audio_track": track,
            "container": info,
            "decoder": backend,
            "decoder_version": sf.__libsndfile_version__
            if backend == "soundfile"
            else binary_version("ffmpeg"),
            "original_sample_rate": sr,
            "original_channels": data.shape[0],
            "decoded_samples": data.shape[1],
            "decoded_duration_seconds": data.shape[1] / sr,
        },
    )


def resample(
    samples: FloatArray, original_rate: float, target_rate: float, *, length: int | None = None
) -> FloatArray:
    """soxr_hq; resampling uses ceil(T * target/original), speed supplies round(T/r)."""
    if original_rate == target_rate:
        return samples.copy()
    size = (
        length if length is not None else math.ceil(samples.shape[-1] * target_rate / original_rate)
    )
    if size < 1:
        raise ValueError("Rate produces empty output")
    result = librosa.resample(
        samples,
        orig_sr=original_rate,
        target_sr=target_rate,
        res_type="soxr_hq",
        fix=True,
        scale=False,
        axis=-1,
    )
    return librosa.util.fix_length(result, size=size, axis=-1).astype(np.float32)


def preprocess(
    audio: AudioBuffer, config: PreprocessConfig, *, max_bytes: int = 256 * 1024 * 1024
) -> AudioBuffer:
    end = audio.duration if config.trim_end is None else config.trim_end
    if not 0 <= config.trim_start < end <= audio.duration:
        raise ValueError(f"Trim must lie inside decoded duration {audio.duration:.6f} seconds")
    start_sample = math.floor(config.trim_start * audio.sample_rate)
    end_sample = (
        audio.samples.shape[-1] if config.trim_end is None else math.floor(end * audio.sample_rate)
    )
    x = audio.samples[:, start_sample:end_sample].copy()
    if not x.shape[-1]:
        raise ValueError("Trim selects no samples")
    if config.channels == "mono":
        x = np.mean(x, axis=0, keepdims=True, dtype=np.float64).astype(np.float32)
    elif config.channels == "select":
        if config.channel_index >= x.shape[0]:
            raise ValueError("Selected channel index is outside the recording")
        x = x[config.channel_index : config.channel_index + 1].copy()
    sr = config.sample_rate or audio.sample_rate
    guard_size(x.shape[0], math.ceil(x.shape[-1] * sr / audio.sample_rate), max_bytes)
    x = resample(x, audio.sample_rate, sr)
    gain, warning = 1.0, None
    if config.normalization != "none":
        level = (
            float(np.max(np.abs(x)))
            if config.normalization == "peak"
            else float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
        )
        if level == 0:
            warning = "Silence: normalization is an identity"
        else:
            gain = config.target / level
            x = (x * gain).astype(np.float32)
    metadata = {
        **audio.metadata,
        "preprocessing": {
            "order": ["trim", "channels", "resample", "normalize"],
            "trim_samples": [start_sample, end_sample],
            "channels": config.channels,
            "channel_index": config.channel_index,
            "resampler": "soxr_hq",
            "length_rounding": "ceil",
            "normalization_gain": gain,
            "warning": warning,
        },
    }
    return AudioBuffer(
        x, sr, audio.source_id, audio.offset_seconds + start_sample / audio.sample_rate, metadata
    )
