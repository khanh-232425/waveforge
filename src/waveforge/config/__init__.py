"""Immutable JSON configuration; unknown fields and schema versions are errors."""

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Literal


def positive(value: float, name: str, *, zero: bool = False) -> None:
    if isinstance(value, bool) or not math.isfinite(value) or (value < 0 if zero else value <= 0):
        raise ValueError(f"{name} must be finite and {'nonnegative' if zero else 'positive'}")


def integer(value: int, name: str, *, zero: bool = False) -> None:
    if type(value) is not int:
        raise ValueError(f"{name} must be an integer")
    positive(value, name, zero=zero)


def choice(value: str, choices: tuple[str, ...], name: str) -> None:
    if value not in choices:
        raise ValueError(f"{name} must be one of {choices}")


@dataclass(frozen=True)
class PreprocessConfig:
    sample_rate: int | None = None
    trim_start: float = 0.0
    trim_end: float | None = None
    channels: str = "preserve"
    channel_index: int = 0
    normalization: str = "none"
    target: float = 0.95

    def __post_init__(self) -> None:
        if self.sample_rate is not None:
            integer(self.sample_rate, "sample_rate")
        positive(self.trim_start, "trim_start", zero=True)
        if self.trim_end is not None:
            positive(self.trim_end, "trim_end")
            if self.trim_end <= self.trim_start:
                raise ValueError("trim_end must exceed trim_start")
        choice(self.channels, ("preserve", "mono", "select"), "channels")
        integer(self.channel_index, "channel_index", zero=True)
        choice(self.normalization, ("none", "peak", "rms"), "normalization")
        positive(self.target, "normalization target")


@dataclass(frozen=True)
class FeatureConfig:
    representation: str = "logmel"
    n_fft: int = 512
    win_length: int = 400
    hop_length: int = 160
    window: str = "hann"
    center: bool = True
    pad_mode: Literal["constant", "reflect", "edge"] = "constant"
    short_policy: str = "reject"
    scaling: str = "power"
    n_mels: int = 80
    fmin: float = 0.0
    fmax: float | None = None
    mel_scale: str = "slaney"
    mel_norm: str = "slaney"
    log: str = "db"
    reference: float | Literal["peak"] = 1.0
    floor: float = 1e-10
    top_db: float | None = 80.0
    normalization: str = "none"
    norm_epsilon: float = 1e-8

    def __post_init__(self) -> None:
        choice(self.representation, ("stft", "mel", "logmel"), "representation")
        for name in ("n_fft", "win_length", "hop_length", "n_mels"):
            integer(getattr(self, name), name)
        if self.win_length > self.n_fft:
            raise ValueError("win_length must not exceed n_fft")
        choice(self.window, ("hann", "hamming", "boxcar", "blackman"), "window")
        if type(self.center) is not bool:
            raise ValueError("center must be boolean")
        choice(self.pad_mode, ("constant", "reflect", "edge"), "pad_mode")
        choice(self.short_policy, ("reject", "pad"), "short_policy")
        choice(self.scaling, ("magnitude", "power"), "scaling")
        positive(self.fmin, "fmin", zero=True)
        if self.fmax is not None:
            positive(self.fmax, "fmax")
            if self.fmax <= self.fmin:
                raise ValueError("fmax must exceed fmin")
        choice(self.mel_scale, ("slaney", "htk"), "mel_scale")
        choice(self.mel_norm, ("slaney", "none"), "mel_norm")
        choice(self.log, ("db", "ln"), "log")
        if self.reference != "peak":
            positive(self.reference, "reference")
        positive(self.floor, "floor")
        if self.top_db is not None:
            positive(self.top_db, "top_db", zero=True)
        choice(self.normalization, ("none", "per_channel", "per_bin"), "feature normalization")
        positive(self.norm_epsilon, "norm_epsilon")


@dataclass(frozen=True)
class StageConfig:
    id: str
    kind: str
    enabled: bool = True
    probability: float = 1.0
    rate: float = 1.0
    rates: tuple[float, ...] = ()
    rate_range: tuple[float, ...] = ()
    n_fft: int = 512
    win_length: int = 400
    hop_length: int = 160
    window: str = "hann"
    noise_mode: str = "snr"
    noise_db: float = 20.0
    rir_path: str = ""
    rir_normalize: bool = True
    wet: float = 1.0
    tail: str = "full"
    segments: int = 16
    ratio: float = 0.02
    time_masks: int = 2
    frequency_masks: int = 2
    time_width: int = 20
    frequency_width: int = 10
    fill: str = "zero"
    fill_value: float = 0.0
    shared_masks: bool = True

    def __post_init__(self) -> None:
        if (
            not self.id
            or not isinstance(self.id, str)
            or self.id in {"decoded", "baseline", "features"}
        ):
            raise ValueError("Stage ID must be nonempty and not reserved")
        choice(self.kind, ("speed", "stretch", "noise", "rir", "fade", "specaugment"), "stage kind")
        if (
            type(self.enabled) is not bool
            or type(self.shared_masks) is not bool
            or type(self.rir_normalize) is not bool
        ):
            raise ValueError("Stage flags must be boolean")
        if not math.isfinite(self.probability) or not 0 <= self.probability <= 1:
            raise ValueError("probability must be in [0, 1]")
        positive(self.rate, "rate")
        if not isinstance(self.rates, tuple) or not isinstance(self.rate_range, tuple):
            raise ValueError("Rate collections must be immutable tuples")
        for r in (*self.rates, *self.rate_range):
            positive(r, "sampled rate")
        if self.rates and self.rate_range:
            raise ValueError("Choose discrete rates or a range, not both")
        if self.rate_range and (
            len(self.rate_range) != 2 or self.rate_range[0] > self.rate_range[1]
        ):
            raise ValueError("rate_range requires [minimum, maximum]")
        for name in ("n_fft", "win_length", "hop_length"):
            integer(getattr(self, name), name)
        if self.win_length > self.n_fft:
            raise ValueError("Stretch window exceeds FFT")
        choice(self.window, ("hann", "hamming", "boxcar", "blackman"), "window")
        choice(self.noise_mode, ("snr", "dbfs"), "noise_mode")
        if not math.isfinite(self.noise_db) or not -200 <= self.noise_db <= 200:
            raise ValueError("noise_db must be finite in [-200, 200]")
        if not math.isfinite(self.wet) or not 0 <= self.wet <= 1:
            raise ValueError("wet must be in [0, 1]")
        choice(self.tail, ("full", "trim"), "tail")
        for name in ("segments", "time_masks", "frequency_masks", "time_width", "frequency_width"):
            integer(getattr(self, name), name, zero=True)
        if not math.isfinite(self.ratio) or not 0 < self.ratio <= 1:
            raise ValueError("fade ratio must be in (0, 1]")
        choice(self.fill, ("zero", "minimum", "constant"), "fill")
        if not math.isfinite(self.fill_value):
            raise ValueError("fill_value must be finite")
        if self.kind == "rir" and self.enabled and not self.rir_path:
            raise ValueError("RIR stage requires a user-supplied rir_path")


@dataclass(frozen=True)
class PipelineConfig:
    schema_version: int = 1
    seed: int = 0
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    stages: tuple[StageConfig, ...] = ()
    max_array_bytes: int = 256 * 1024 * 1024

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise ValueError("Unsupported pipeline schema_version; expected 1")
        integer(self.seed, "seed", zero=True)
        integer(self.max_array_bytes, "max_array_bytes")
        if not isinstance(self.stages, tuple):
            raise ValueError("stages must be an immutable tuple")
        ids = [s.id for s in self.stages]
        if len(ids) != len(set(ids)):
            raise ValueError("Stage IDs must be unique")
        feature_domain = False
        for stage in self.stages:
            if stage.kind == "specaugment":
                feature_domain = True
                if self.features.representation == "stft":
                    raise ValueError("SpecAugment requires Mel or Log-Mel features")
            elif feature_domain:
                raise ValueError("Waveform stages cannot follow SpecAugment; reorder explicitly")

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, indent=2, allow_nan=False)

    @property
    def identity(self) -> str:
        return hashlib.sha256(self.to_json().encode()).hexdigest()

    @classmethod
    def from_json(cls, text: str) -> "PipelineConfig":
        try:
            data: dict[str, Any] = json.loads(text)
            data["preprocess"] = PreprocessConfig(**data.get("preprocess", {}))
            data["features"] = FeatureConfig(**data.get("features", {}))
            stages = []
            for raw in data.get("stages", []):
                raw = dict(raw)
                for key in ("rates", "rate_range"):
                    if key in raw:
                        raw[key] = tuple(raw[key])
                stages.append(StageConfig(**raw))
            data["stages"] = tuple(stages)
            return cls(**data)
        except (TypeError, KeyError, AttributeError) as exc:
            raise ValueError(f"Invalid pipeline configuration: {exc}") from exc
