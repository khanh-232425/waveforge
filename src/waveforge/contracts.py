"""Validated numeric boundaries; metadata never replaces numerical arrays."""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float32]


def validate_array(x: FloatArray, ndim: int) -> None:
    if x.dtype != np.float32 or x.ndim != ndim or any(n == 0 for n in x.shape):
        raise ValueError(
            f"Expected nonempty float32 array with {ndim} axes; got {x.shape}/{x.dtype}"
        )
    if not np.isfinite(x).all():
        raise ValueError("NaN/Inf samples are not supported")


@dataclass(frozen=True)
class AudioBuffer:
    samples: FloatArray
    sample_rate: int
    source_id: str
    offset_seconds: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        validate_array(self.samples, 2)
        if type(self.sample_rate) is not int or self.sample_rate <= 0:
            raise ValueError("sample_rate must be a positive integer in Hz")
        if not np.isfinite(self.offset_seconds) or self.offset_seconds < 0:
            raise ValueError("offset_seconds must be finite and nonnegative")

    @property
    def duration(self) -> float:
        return self.samples.shape[-1] / self.sample_rate


@dataclass(frozen=True)
class FeatureTensor:
    values: FloatArray
    times: NDArray[np.float64]
    frequencies: NDArray[np.float64]
    metadata: dict[str, Any]

    def __post_init__(self) -> None:
        validate_array(self.values, 3)
        if self.times.shape != (self.values.shape[-1],):
            raise ValueError("Time coordinates must match frames")
        if self.frequencies.shape != (self.values.shape[-2],):
            raise ValueError("Frequency coordinates must match bins")
        if not np.isfinite(self.times).all() or not np.isfinite(self.frequencies).all():
            raise ValueError("Coordinates must be finite")
