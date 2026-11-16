"""Versioned immutable JSON contracts. No array data or UI state belongs here."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Annotated, Literal, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class Parameter(Model):
    mode: Literal["fixed", "uniform", "choices"] = "fixed"
    value: float = 1.0
    minimum: float = 0.9
    maximum: float = 1.1
    choices: tuple[float, ...] = (0.9, 1.0, 1.1)

    @model_validator(mode="after")
    def bounds(self) -> Self:
        if self.minimum > self.maximum or not self.choices:
            raise ValueError("Minimum must not exceed maximum; choices cannot be empty")
        return self

    def possible(self) -> tuple[float, ...]:
        if self.mode == "fixed":
            return (self.value,)
        return self.choices if self.mode == "choices" else (self.minimum, self.maximum)

    def sample(self, rng: np.random.Generator) -> float:
        if self.mode == "fixed":
            return self.value
        if self.mode == "choices":
            return float(rng.choice(self.choices))
        return float(rng.uniform(self.minimum, self.maximum))


class Preprocess(Model):
    sample_rate: int | None = Field(None, ge=1000, le=384000)
    channels: Literal["preserve", "mono", "select"] = "preserve"
    channel_index: int = Field(0, ge=0)
    trim_start: float = Field(0, ge=0)
    trim_end: float | None = Field(None, gt=0)
    normalization: Literal["none", "peak", "rms"] = "none"
    target: float = Field(0.9, gt=0, le=1)

    @model_validator(mode="after")
    def interval(self) -> Self:
        if self.trim_end is not None and self.trim_end <= self.trim_start:
            raise ValueError("Trim end must be after trim start (seconds)")
        return self


class StageBase(Model):
    enabled: bool = False
    probability: float = Field(1, ge=0, le=1)


class Speed(StageBase):
    kind: Literal["speed"] = "speed"
    rate: Parameter = Parameter()

    @model_validator(mode="after")
    def positive_rate(self) -> Self:
        if min(self.rate.possible()) < 0.1 or max(self.rate.possible()) > 10:
            raise ValueError("Rates must be within [0.1, 10] (resource guard)")
        return self


class Stretch(StageBase):
    kind: Literal["stretch"] = "stretch"
    rate: Parameter = Parameter()
    n_fft: int = Field(1024, ge=16, le=8192)
    hop: int = Field(256, gt=0)

    @model_validator(mode="after")
    def valid(self) -> Self:
        if min(self.rate.possible()) < 0.1 or max(self.rate.possible()) > 10:
            raise ValueError("Rates must be within [0.1, 10]")
        if self.hop > self.n_fft:
            raise ValueError("Stretch hop cannot exceed FFT size")
        return self


class Noise(StageBase):
    kind: Literal["noise"] = "noise"
    mode: Literal["snr", "dbfs"] = "snr"
    level: Parameter = Parameter(value=20, minimum=10, maximum=30, choices=(10, 20, 30))

    @model_validator(mode="after")
    def bounded(self) -> Self:
        if min(self.level.possible()) < -120 or max(self.level.possible()) > 120:
            raise ValueError("Noise level must be within [-120, 120] dB")
        return self


class RIR(StageBase):
    kind: Literal["rir"] = "rir"
    path: str = ""
    wet: Parameter = Parameter(value=1, minimum=0.5, maximum=1, choices=(0.5, 1))
    normalize: bool = True
    tail: Literal["full", "trim"] = "full"

    @model_validator(mode="after")
    def valid(self) -> Self:
        if min(self.wet.possible()) < 0 or max(self.wet.possible()) > 1:
            raise ValueError("Wet mix must be in [0, 1]")
        if self.enabled and not self.path.strip():
            raise ValueError("Enabled RIR requires a user-provided impulse-response file")
        return self


class Fade(StageBase):
    kind: Literal["fade"] = "fade"
    segments: int = Field(16, ge=0, le=10000)
    ratio: Parameter = Parameter(value=0.02, minimum=0.01, maximum=0.04, choices=(0.02,))

    @model_validator(mode="after")
    def valid(self) -> Self:
        if min(self.ratio.possible()) <= 0 or max(self.ratio.possible()) > 1:
            raise ValueError("FadeOutIn ratio must be in (0, 1]")
        return self


class Features(Model):
    kind: Literal["features"] = "features"
    enabled: Literal[True] = True
    representation: Literal["magnitude", "power", "mel", "logmel"] = "logmel"
    n_fft: int = Field(512, ge=16, le=8192)
    win_length: int = Field(400, gt=0)
    hop: int = Field(160, gt=0)
    window: Literal["hann", "hamming", "boxcar"] = "hann"
    center: bool = True
    pad_mode: Literal["constant", "reflect"] = "constant"
    pad_short: bool = False
    n_mels: int = Field(64, ge=1, le=512)
    fmin: float = Field(0, ge=0)
    fmax: float | None = Field(None, gt=0)
    mel_scale: Literal["slaney", "htk"] = "slaney"
    mel_norm: Literal["slaney", "none"] = "slaney"
    exponent: Literal[1, 2] = 2
    logarithm: Literal["db", "ln"] = "db"
    reference: float = Field(1, gt=0)
    floor: float = Field(1e-10, gt=0)
    top_db: float | None = Field(None, ge=0)
    normalization: Literal["none", "per_bin"] = "none"

    @model_validator(mode="after")
    def valid(self) -> Self:
        if self.win_length > self.n_fft or self.hop > self.n_fft:
            raise ValueError("Window and hop must not exceed FFT size")
        if self.fmax is not None and self.fmax <= self.fmin:
            raise ValueError("Maximum frequency must exceed minimum frequency")
        return self


class SpecAugment(StageBase):
    kind: Literal["specaugment"] = "specaugment"
    time_masks: int = Field(2, ge=0, le=100)
    frequency_masks: int = Field(2, ge=0, le=100)
    time_width: int = Field(20, ge=0)
    frequency_width: int = Field(8, ge=0)
    fill: Literal["zero", "minimum", "constant"] = "zero"
    constant: float = 0


Stage = Annotated[
    Speed | Stretch | Noise | RIR | Fade | Features | SpecAugment, Field(discriminator="kind")
]


class Output(Model):
    format: Literal["npy", "npz", "pt"] = "npz"
    representation: Literal["features", "waveform"] = "features"
    variants: int = Field(1, ge=0, le=100)
    baseline: bool = True
    training_only: bool = True
    split_ratios: tuple[float, float, float] = (0.8, 0.1, 0.1)
    split_seed: int = Field(0, ge=0)
    length_policy: Literal["variable", "pad", "crop", "segment"] = "variable"
    length: int = Field(16000, gt=0)

    @model_validator(mode="after")
    def valid(self) -> Self:
        if any(v < 0 or not math.isfinite(v) for v in self.split_ratios):
            raise ValueError("Split fractions must be finite and nonnegative")
        if not math.isclose(sum(self.split_ratios), 1, abs_tol=1e-8):
            raise ValueError("Train/validation/test fractions must sum to 1")
        if not self.baseline and self.variants == 0:
            raise ValueError("Choose a baseline or at least one augmented variant")
        if self.training_only and not self.baseline and any(self.split_ratios[1:]):
            raise ValueError("Validation/test need baseline output with training-only augmentation")
        return self


class PipelineConfig(Model):
    schema_version: Literal[1] = 1
    name: str = Field("Untitled pipeline", min_length=1, max_length=100)
    description: str = Field("", max_length=2000)
    seed: int = Field(0, ge=0, le=2**63 - 1)
    preprocessing: Preprocess = Preprocess()
    stages: tuple[Stage, ...] = (
        Speed(),
        Stretch(),
        Noise(),
        RIR(),
        Fade(),
        Features(),
        SpecAugment(),
    )
    output: Output = Output()
    max_samples: int = Field(8_000_000, ge=1000, le=100_000_000)
    max_feature_elements: int = Field(16_000_000, ge=1000, le=100_000_000)

    @model_validator(mode="after")
    def domain_order(self) -> Self:
        kinds = [s.kind for s in self.stages]
        if len(set(kinds)) != len(kinds) or kinds.count("features") != 1:
            raise ValueError("Use unique stages and exactly one feature extraction stage")
        boundary = kinds.index("features")
        for i, stage in enumerate(self.stages):
            if stage.kind == "specaugment":
                feature = self.stages[boundary]
                if i < boundary:
                    raise ValueError("SpecAugment must follow feature extraction")
                if stage.enabled and isinstance(feature, Features):
                    if feature.representation not in ("mel", "logmel"):
                        raise ValueError("SpecAugment requires Mel or Log-Mel features")
                    if self.output.representation == "waveform":
                        raise ValueError("SpecAugment cannot produce an augmented waveform export")
            elif stage.kind != "features" and i > boundary:
                raise ValueError("Waveform operations must precede feature extraction")
        return self

    def identity(self) -> str:
        return hashlib.sha256(self.canonical().encode()).hexdigest()

    def canonical(self) -> str:
        return json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))


def replace_stage(config: PipelineConfig, stage: Stage) -> PipelineConfig:
    data = config.model_dump(mode="json")
    data["stages"] = [
        stage.model_dump(mode="json") if s.kind == stage.kind else s.model_dump(mode="json")
        for s in config.stages
    ]
    return PipelineConfig.model_validate(data)
