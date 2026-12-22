"""Decode without modifying sources; all arrays keep [channel, sample] axes."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf
from numpy.typing import NDArray

from waveforge.config import Preprocess

FloatArray = NDArray[np.float32]


def checked(x: NDArray, dimensions: int = 2) -> FloatArray:
    if x.dtype != np.float32 or x.ndim != dimensions or any(s == 0 for s in x.shape):
        raise ValueError(
            f"Expected nonempty float32 array with {dimensions} axes, got {x.shape}/{x.dtype}"
        )
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite audio/tensor values are not supported")
    return x


@dataclass(frozen=True)
class AudioBuffer:
    samples: FloatArray
    sample_rate: int
    offset: float = 0

    def __post_init__(self) -> None:
        checked(self.samples)
        if self.sample_rate <= 0 or not math.isfinite(self.offset):
            raise ValueError("Invalid sample rate or source offset")


def content_hash(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def probe(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise ValueError(f"File does not exist: {path}")
    if shutil.which("ffprobe"):
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)],
            capture_output=True,
            timeout=30,
            check=False,
        )
        if result.returncode:
            raise ValueError(
                f"Cannot probe {path.name}: {result.stderr.decode(errors='replace')[-1000:]}"
            )
        streams = [
            s for s in json.loads(result.stdout)["streams"] if s.get("codec_type") == "audio"
        ]
        if not streams:
            raise ValueError("Container has no audio track")
        return streams
    try:
        info = sf.info(path)
    except sf.LibsndfileError as error:
        raise ValueError(
            f"Install FFmpeg/ffprobe for container probing; SoundFile cannot read this file: {error}"
        ) from error
    return [
        {
            "index": 0,
            "sample_rate": info.samplerate,
            "channels": info.channels,
            "duration": info.duration,
            "codec_name": info.subtype,
        }
    ]


def decode(path: Path, track: int = 0, max_samples: int = 8_000_000) -> tuple[AudioBuffer, dict]:
    """Track is an audio-stream ordinal, not the container's absolute stream index.

    FFmpeg writes bounded float WAV to temporary disk. The limit includes all channels;
    decode a sentinel frame beyond the cap and reject instead of silently truncating.
    """
    path = path.resolve()
    streams = probe(path)
    if not 0 <= track < len(streams):
        raise ValueError(f"Audio track {track} does not exist; choose 0..{len(streams) - 1}")
    stream = streams[track]
    channels, rate = int(stream["channels"]), int(stream["sample_rate"])
    if channels <= 0 or rate <= 0:
        raise ValueError("Invalid decoder channel count/sample rate")
    frames_limit = max_samples // channels
    backend = "soundfile"
    try:
        if track != 0 or len(streams) != 1:
            raise sf.LibsndfileError(1, "Explicit track selection requires FFmpeg")
        with sf.SoundFile(path) as f:
            if f.frames > frames_limit:
                raise ValueError("Decoded audio exceeds sample resource limit")
            samples = f.read(frames=frames_limit + 1, dtype="float32", always_2d=True).T.copy()
            rate = f.samplerate
    except sf.LibsndfileError:
        if not shutil.which("ffmpeg"):
            raise ValueError(
                "Install FFmpeg/ffprobe to decode this format or select tracks"
            ) from None
        backend = "ffmpeg"
        with tempfile.TemporaryDirectory(prefix="waveforge-decode-") as tmp:
            target = Path(tmp) / "decoded.wav"
            duration = (frames_limit + 2) / rate
            command = [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-xerror",
                "-i",
                str(path),
                "-map",
                f"0:a:{track}",
                "-t",
                str(duration),
                "-c:a",
                "pcm_f32le",
                str(target),
            ]
            result = subprocess.run(command, capture_output=True, timeout=120, check=False)
            if result.returncode:
                raise ValueError(
                    f"Decoding failed: {result.stderr.decode(errors='replace')[-1500:]}"
                ) from None
            samples, rate = sf.read(target, dtype="float32", always_2d=True)
            samples = samples.T.copy()
    if samples.size > max_samples:
        raise ValueError(
            "Decoded audio exceeds sample resource limit; no truncated result was accepted"
        )
    audio = AudioBuffer(checked(samples), rate)
    metadata = {
        "filename": path.name,
        "content_hash": content_hash(path),
        "track": track,
        "container_stream": stream,
        "decoder": backend,
        "sample_rate": rate,
        "channels": samples.shape[0],
        "samples": samples.shape[1],
        "duration": samples.shape[1] / rate,
    }
    return audio, metadata


def resample(x: FloatArray, source_rate: float, target_rate: float) -> FloatArray:
    if source_rate == target_rate:
        return x.copy()
    target = round(x.shape[-1] * target_rate / source_rate)
    if target < 1:
        raise ValueError("Requested rate produces empty audio")
    y = librosa.resample(
        x,
        orig_sr=source_rate,
        target_sr=target_rate,
        res_type="soxr_hq",
        fix=True,
        scale=False,
        axis=-1,
    )
    return checked(librosa.util.fix_length(y, size=target, axis=-1).astype(np.float32))


def preprocess(
    audio: AudioBuffer, config: Preprocess, max_samples: int
) -> tuple[AudioBuffer, dict]:
    x, sr = audio.samples, audio.sample_rate
    end = x.shape[-1] / sr if config.trim_end is None else config.trim_end
    if end > x.shape[-1] / sr or config.trim_start >= end:
        raise ValueError("Trim interval must lie inside the decoded recording")
    start_index = math.floor(config.trim_start * sr)
    end_index = x.shape[-1] if config.trim_end is None else math.floor(end * sr)
    x = x[:, start_index:end_index].copy()
    checked(x)
    if config.channels == "mono":
        x = x.mean(axis=0, keepdims=True, dtype=np.float64).astype(np.float32)
    elif config.channels == "select":
        if config.channel_index >= x.shape[0]:
            raise ValueError("Selected channel does not exist")
        x = x[config.channel_index : config.channel_index + 1].copy()
    target_rate = config.sample_rate or sr
    if round(x.shape[-1] * target_rate / sr) * x.shape[0] > max_samples:
        raise ValueError("Resampling exceeds sample resource limit")
    x = resample(x, sr, target_rate)
    gain, diagnostic = 1.0, None
    if config.normalization != "none":
        level = (
            float(np.max(np.abs(x)))
            if config.normalization == "peak"
            else float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
        )
        if level > 0:
            gain = config.target / level
            x = (x * gain).astype(np.float32)
        else:
            diagnostic = "Silence: normalization skipped"
    return AudioBuffer(checked(x), target_rate, start_index / sr), {
        "gain": gain,
        "diagnostic": diagnostic,
        "trim_samples": [start_index, end_index],
        "resampler": "soxr_hq",
        "length_rounding": "round ties-to-even",
        "peak_above_one": bool(np.max(np.abs(x)) > 1),
    }
