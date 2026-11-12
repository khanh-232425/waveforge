"""Segmentation precedes augmentation; output padding/cropping follows it."""

from collections.abc import Iterator
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from waveforge.audio import guard_size
from waveforge.config import choice, integer
from waveforge.contracts import AudioBuffer, FloatArray


@dataclass(frozen=True)
class LengthPolicy:
    mode: str = "variable"
    length: int = 0
    segment_samples: int = 0

    def __post_init__(self) -> None:
        choice(self.mode, ("variable", "pad", "crop"), "length policy")
        integer(self.length, "output length", zero=self.mode == "variable")
        integer(self.segment_samples, "segment_samples", zero=True)


def segments(
    audio: AudioBuffer, policy: LengthPolicy, transcript: str | None
) -> Iterator[tuple[int, AudioBuffer]]:
    size = policy.segment_samples or audio.samples.shape[-1]
    if transcript and size < audio.samples.shape[-1]:
        raise ValueError(
            "Cannot segment an untimed utterance transcript; provide segment annotations externally"
        )
    for index, start in enumerate(range(0, audio.samples.shape[-1], size)):
        yield (
            index,
            replace(
                audio,
                samples=audio.samples[:, start : start + size].copy(),
                offset_seconds=audio.offset_seconds + start / audio.sample_rate,
            ),
        )


def apply_length(
    array: FloatArray, policy: LengthPolicy, transcript: str | None, max_bytes: int
) -> tuple[FloatArray, dict[str, Any]]:
    before = array.shape[-1]
    metadata = {
        "pre_policy_length": before,
        "valid_length": before,
        "stored_length": before,
        "offset": 0,
        "policy": policy.mode,
        "valid_interval": [0, before],
    }
    if policy.mode == "variable":
        return array, metadata
    target = policy.length
    if policy.mode == "pad":
        if before > target:
            raise ValueError(
                "Padding target is shorter than tensor; choose explicit crop or larger target"
            )
        guard_size(int(np.prod(array.shape[:-1])), target, max_bytes)
        widths = [(0, 0)] * (array.ndim - 1) + [(0, target - before)]
        result = np.pad(array, widths)
        metadata["stored_length"] = target
    else:
        if transcript and target < before:
            raise ValueError(
                "Cannot crop untimed transcript; compatible segment annotations are required"
            )
        result = array[..., :target].copy()
        metadata.update(
            valid_length=result.shape[-1],
            stored_length=result.shape[-1],
            valid_interval=[0, result.shape[-1]],
        )
    return result, metadata
