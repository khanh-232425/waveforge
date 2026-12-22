"""Generate small, clearly synthetic recordings for manual UI verification."""

from pathlib import Path

import numpy as np
import soundfile as sf

destination = Path(".cache/demo-inputs")
destination.mkdir(parents=True, exist_ok=True)
rate = 16000
time = np.arange(10 * rate) / rate
for frequency in (220, 440, 880):
    path = destination / f"synthetic-stereo-{frequency}Hz.wav"
    if path.exists():
        raise FileExistsError(path)
    envelope = np.minimum(time * 8, 1) * np.minimum((10 - time) * 8, 1)
    left = 0.3 * np.sin(2 * np.pi * frequency * time) * envelope
    right = 0.15 * np.sin(2 * np.pi * frequency * time) * envelope
    sf.write(path, np.stack((left, right), axis=1), rate, subtype="FLOAT")
print(destination.resolve())
