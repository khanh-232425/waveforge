import io
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from waveforge.audio import AudioBuffer

ROOT = Path.cwd() / ".cache" / "waveforge"


def room_impulse(preset: str, sample_rate: int) -> str:
    """Create a deterministic synthetic room impulse, then use the v1 RIR stage."""
    if preset not in ("Small Room", "Large Room"):
        raise ValueError("Choose a room preset or upload an impulse file")
    seconds = 0.18 if preset == "Small Room" else 0.55
    length = max(8, round(sample_rate * seconds))
    impulse = np.zeros(length, dtype=np.float32)
    impulse[0] = 1
    taps = (
        ((0.016, 0.35), (0.037, 0.23), (0.074, 0.12))
        if preset == "Small Room"
        else ((0.043, 0.5), (0.097, 0.36), (0.19, 0.22), (0.33, 0.1))
    )
    for delay, gain in taps:
        impulse[min(length - 1, round(delay * sample_rate))] += gain
    path = ROOT / "rooms" / f"{preset.replace(' ', '-').lower()}-{sample_rate}.wav"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        wavfile.write(path, sample_rate, impulse)
    return str(path)


def wav_bytes(audio: AudioBuffer) -> bytes:
    buffer = io.BytesIO()
    wavfile.write(buffer, audio.sample_rate, audio.samples.T)
    return buffer.getvalue()
